"""Saved Kaggle screen for structured pruning with local MLP reconstruction."""

import gc
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from datasets import load_dataset
from huggingface_hub import HfApi, snapshot_download
from math_verify import LatexExtractionConfig, parse, verify
from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer


PARENT = "Qwen/Qwen2.5-Math-7B-Instruct"
NATIVE = "Qwen/Qwen3.5-4B"
LIMIT = 4_990_000_000
TOKEN_CAP = 768
BATCH_SIZE = 8
OUTPUT = Path("/kaggle/working/qwen25-math-reconstruction")


def load(repo, revision):
    local = snapshot_download(repo, revision=revision,
                              allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.txt"])
    factory = AutoModelForCausalLM if repo == PARENT else AutoModelForImageTextToText
    model = factory.from_pretrained(local, dtype=torch.float16, device_map="balanced",
                                   max_memory={0: "13GiB", 1: "13GiB"}).eval()
    tokenizer = AutoTokenizer.from_pretrained(local, padding_side="left")
    return model, tokenizer


def width_budget(model):
    original = model.config.intermediate_size
    units = sum(layer.mlp.gate_proj.in_features * 3 for layer in model.model.layers)
    size = sum(parameter.numel() for parameter in model.parameters())
    width = ((LIMIT - size + original * units) // (64 * units)) * 64
    assert 0 < width < original
    return width, size - (original - width) * units


def capture(model, tokenizer, rows):
    samples = [[] for _ in model.model.layers]

    def hook(slot):
        def collect(_module, args):
            slot.append(args[0].flatten(0, 1)[::4].cpu())
        return collect

    handles = [layer.mlp.down_proj.register_forward_pre_hook(hook(slot))
               for layer, slot in zip(model.model.layers, samples, strict=True)]
    try:
        device = model.get_input_embeddings().weight.device
        ids = tokenizer("\n\n".join(f"{row['question']}\n{row['answer']}" for row in rows),
                        add_special_tokens=False).input_ids
        assert len(ids) >= 2048
        windows = torch.tensor(ids[:2048], device=device).reshape(16, 128)
        for block in windows.split(2):
            model(input_ids=block, use_cache=False, logits_to_keep=1)
    finally:
        for handle in handles:
            handle.remove()
    return [torch.cat(slot) for slot in samples]


def ridge_repair(full, kept, samples, keep):
    """Approximate the removed contribution as a linear map of retained activations."""
    inputs = samples.to(device=full.device, dtype=torch.float32)
    features = inputs.index_select(1, keep)
    train_x, validation_x = features.split([384, 128])
    removed = F.linear(inputs, full.float()) - F.linear(features, kept.float())
    train_y, validation_y = removed.split([384, 128])
    gram = train_x @ train_x.T
    penalty = 0.1 * gram.diagonal().mean().clamp_min(1e-8)
    gram.diagonal().add_(penalty)
    dual = torch.linalg.solve(gram, train_y)
    correction = dual.T @ train_x
    repaired = (kept.float() + correction).to(kept.dtype)
    # Check the actual FP16 rounded update on held-out calibration windows.
    base_error = validation_y.square().mean().item()
    applied = (repaired.float() - kept.float())
    new_error = (validation_y - F.linear(validation_x, applied)).square().mean().item()
    return (repaired if new_error < base_error else kept), base_error, new_error


def slice_model(model, samples, width, repair):
    checks = []
    for layer, hidden in zip(model.model.layers, samples, strict=True):
        mlp = layer.mlp
        full = mlp.down_proj.weight.detach()
        energy = hidden[:384].float().square().mean(0).to(full.device)
        keep = (energy * full.float().square().sum(0)).topk(width).indices.sort().values
        reduced = full.index_select(1, keep)
        if repair:
            reduced, old_error, new_error = ridge_repair(full, reduced, hidden, keep)
            checks.append(dict(before=old_error, after=new_error, accepted=new_error < old_error))
        for proj in (mlp.gate_proj, mlp.up_proj):
            assert proj.bias is None
            proj.weight = torch.nn.Parameter(proj.weight.index_select(0, keep), requires_grad=False)
            proj.out_features = width
        assert mlp.down_proj.bias is None
        mlp.down_proj.weight = torch.nn.Parameter(reduced, requires_grad=False)
        mlp.down_proj.in_features = width
        mlp.intermediate_size = width
    model.config.intermediate_size = width
    return checks


def periodic_tail(completion):
    tail = completion.rstrip()[-384:]
    return len(tail) == 384 and any(tail[p:] == tail[:-p] for p in range(1, 65))


def score(arm, model, tokenizer, questions, revision):
    device = model.get_input_embeddings().weight.device
    eos = model.generation_config.eos_token_id
    eos_ids = {eos} if isinstance(eos, int) else set(eos)
    extraction = [LatexExtractionConfig()]
    rows = []
    for start in range(0, len(questions), BATCH_SIZE):
        block = questions[start:start + BATCH_SIZE]
        prompts = [tokenizer.apply_chat_template(
            [{"role": "user", "content": q["question"] + "\nPut your final answer in \\boxed{}."}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False) for q in block]
        tokens = tokenizer(prompts, add_special_tokens=False, padding=True, return_tensors="pt").to(device)
        sequences = model.generate(**tokens, max_new_tokens=TOKEN_CAP, do_sample=False,
                                   pad_token_id=tokenizer.pad_token_id)
        for q, ids in zip(block, sequences[:, tokens.input_ids.shape[1]:].tolist(), strict=True):
            stop = next((i + 1 for i, token in enumerate(ids) if token in eos_ids), None)
            ids = ids[:stop]
            completion = tokenizer.decode(ids, skip_special_tokens=True)
            gold = parse(r"\boxed{" + q["answer"].rsplit("####", 1)[1].strip() + "}", extraction_config=extraction)
            assert gold, q["index"]
            answer = parse(completion, extraction_config=extraction)
            correct = bool(answer and verify(gold, answer))
            rows.append(dict(index=q["index"], correct=correct, capped=stop is None,
                             periodic=periodic_tail(completion), tokens=len(ids), completion=completion))
        print(arm, len(rows), "/", len(questions), flush=True)
    summary = dict(items=len(rows), correct=sum(row["correct"] for row in rows),
                   correct_with_eos=sum(row["correct"] and not row["capped"] for row in rows),
                   capped=sum(row["capped"] for row in rows), periodic=sum(row["periodic"] for row in rows),
                   parameters=sum(parameter.numel() for parameter in model.parameters()), revision=revision)
    print(arm, summary, flush=True)
    (OUTPUT / f"{arm}.json").write_text(json.dumps(dict(summary=summary, rows=rows)), encoding="utf-8")


@torch.inference_mode()
def main():
    assert torch.cuda.device_count() >= 2, "Select GPU T4 x2."
    OUTPUT.mkdir(parents=True, exist_ok=True)
    data = load_dataset("openai/gsm8k", "main")
    calibration = data["train"].shuffle(seed=7123).select(range(96))
    test = data["test"].add_column("index", list(range(len(data["test"]))))
    questions = list(test.shuffle(seed=8435).select(range(64)))
    revisions = {repo: HfApi().model_info(repo).sha for repo in (PARENT, NATIVE)}
    for arm, repo in (("ridge", PARENT), ("activation", PARENT), ("parent", PARENT), ("native-4b", NATIVE)):
        model, tokenizer = load(repo, revisions[repo])
        if arm in {"ridge", "activation"}:
            width, expected = width_budget(model)
            original = model.config.intermediate_size
            samples = capture(model, tokenizer, calibration)
            checks = slice_model(model, samples, width, repair=arm == "ridge")
            del samples
            params = sum(parameter.numel() for parameter in model.parameters())
            assert params == expected and params < 5_000_000_000
            report = dict(width=width, original_width=original, parameters=params, reconstruction=checks)
            print(arm, report, flush=True)
            (OUTPUT / f"{arm}-pruning.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        score(arm, model, tokenizer, questions, revisions[repo])
        del model, tokenizer
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
