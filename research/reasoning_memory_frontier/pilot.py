"""Paired record edits and physical Qwen2 MLP pruning. Development only."""
import argparse
import json
import random
import tempfile
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer


def records(n, seed):
    rng = random.Random(seed)
    for i in range(n):
        left, right = rng.sample(range(10, 100), 2)
        a, b = rng.sample(range(10), 2)
        table = [f"Box {left} contains {a}.", f"Box {right} contains {b}."]
        rng.shuffle(table)
        for box, gold, foil in [(left, a, b), (right, b, a)]:
            prompt = f"{' '.join(table)} The selected box is {box}. It contains"
            yield dict(pair=i, prompt=prompt, gold=str(gold), foil=str(foil))


def inputs(tokenizer, rows, device):
    # Qwen tokenizes the space before a digit separately.
    texts = [row["prompt"] + " " for row in rows]
    tokens = tokenizer(texts, padding=True, return_tensors="pt", add_special_tokens=False)
    for text, row in zip(texts, rows):
        prefix = tokenizer.encode(text, add_special_tokens=False)
        for label in ("gold", "foil"):
            ids = tokenizer.encode(text + row[label], add_special_tokens=False)
            assert ids[:-1] == prefix
            row[label + "_id"] = ids[-1]
    return tokens.to(device)


def forward(model, tokens, batch):
    outputs = []
    for start in range(0, len(tokens.input_ids), batch):
        part = {k: v[start:start + batch] for k, v in tokens.items()}
        outputs.append(model(**part, use_cache=False, num_logits_to_keep=1).logits[:, -1].float().cpu())
    return torch.cat(outputs)


def calibrate(model, tokens, batch):
    scores = []
    hooks = []
    for layer in model.model.layers:
        proj = layer.mlp.down_proj
        score = torch.zeros(proj.in_features, device=proj.weight.device)
        scores.append(score)

        def accumulate(module, args, total=score):
            total.add_(args[0].float().square().sum((0, 1)))

        hooks.append(proj.register_forward_pre_hook(accumulate))
    try:
        assert tokens.attention_mask.all(), "Use equal-length calibration prompts"
        forward(model, tokens, batch)
    finally:
        for hook in hooks:
            hook.remove()
    return [score * layer.mlp.down_proj.weight.float().square().sum(0)
            for score, layer in zip(scores, model.model.layers)]


def shrink(model, indices):
    for layer, keep in zip(model.model.layers, indices):
        for name in ("gate_proj", "up_proj", "down_proj"):
            proj = getattr(layer.mlp, name)
            assert proj.bias is None
            axis = int(name == "down_proj")
            proj.weight = torch.nn.Parameter(proj.weight.index_select(axis, keep), requires_grad=False)
            proj.out_features, proj.in_features = proj.weight.shape
        layer.mlp.intermediate_size = len(keep)
    model.config.intermediate_size = len(indices[0])


def evaluate(logits, rows, tokenizer):
    ids = logits.argmax(1).tolist()
    results = []
    for row, pred, scores in zip(rows, ids, logits):
        margin = float(scores[row["gold_id"]] - scores[row["foil_id"]])
        results.append(dict(**row, prediction=tokenizer.decode([pred]), margin=margin,
                            correct=pred == row["gold_id"]))
    return dict(top1=sum(r["correct"] for r in results),
                forced=sum(r["margin"] > 0 for r in results),
                pairs=sum(a["correct"] and b["correct"] for a, b in zip(results[::2], results[1::2])),
                rows=results)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="../../../models/qwen2.5-0.5b")
    parser.add_argument("--pairs", type=int, default=24)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--cut", type=float, default=.25)
    parser.add_argument("--seed", type=int, default=541)
    parser.add_argument("--sgf", type=Path)
    parser.add_argument("--conflict-only", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("pilot.json"))
    args = parser.parse_args()
    if args.out.exists() or args.pairs < 1 or args.batch < 1:
        parser.error("Use a fresh output path and positive counts")
    torch.set_num_threads(4)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(args.model, padding_side="left")

    def load(path):
        return AutoModelForCausalLM.from_pretrained(path, torch_dtype=dtype).to(device).eval()

    rows = list(records(args.pairs, 933))
    if args.sgf:
        from memory import snapshots
        selected = (r for r in snapshots(args.sgf, args.pairs, 933)
                    if (r["method"] == "conflict") == args.conflict_only)
        rows = sorted(selected,
                      key=lambda r: (r["method"], r["pair"], r["version"]))
    calibration = list(records(16, args.seed))
    assert not {r["prompt"] for r in rows} & {r["prompt"] for r in calibration}
    tokens = inputs(tokenizer, rows, device)
    report = dict(model=Path(args.model).name, torch=torch.__version__, transformers=transformers.__version__,
                  device=device, dtype=str(dtype), seed=args.seed, eval_seed=933, pairs=args.pairs,
                  batch=args.batch, requested_cut=args.cut, arms={})
    model = load(args.model)
    width = model.config.intermediate_size
    size = round(width * (1 - args.cut) / 64) * 64
    assert 0 < size < width and model.config.model_type == "qwen2"
    report.update(width=width, retained=size)
    scores = calibrate(model, inputs(tokenizer, calibration, device), args.batch)
    torch.manual_seed(args.seed)
    for arm in ("parent", "energy", "random"):
        checks = {}
        if arm != "parent":
            model = load(args.model)
            ranks = scores if arm == "energy" else [torch.rand_like(s) for s in scores]
            indices = [s.topk(size).indices.sort().values for s in ranks]
            hooks = []
            for layer, keep in zip(model.model.layers, indices):
                mask = torch.zeros(width, dtype=dtype, device=device)
                mask[keep] = 1
                hooks.append(layer.mlp.down_proj.register_forward_pre_hook(
                    lambda module, x, m=mask: (x[0] * m,)))
            probe = {k: v[:2] for k, v in tokens.items()}
            masked = model(**probe, use_cache=False, num_logits_to_keep=1).logits
            for hook in hooks:
                hook.remove()
            shrink(model, indices)
            sliced = model(**probe, use_cache=False, num_logits_to_keep=1).logits
            checks["mask_max_error"] = float((masked - sliced).abs().max())
            torch.testing.assert_close(masked, sliced, atol=.1 if device == "cuda" else .001, rtol=.002)
            with tempfile.TemporaryDirectory(dir=".") as folder:
                model.save_pretrained(folder)
                tokenizer.save_pretrained(folder)
                checks["weight_bytes"] = sum(p.stat().st_size for p in Path(folder).glob("*.safetensors"))
                del model
                model = load(folder)
                reload_logits = model(**probe, use_cache=False, num_logits_to_keep=1).logits
                torch.testing.assert_close(sliced, reload_logits)
                checks["reload_max_error"] = float((sliced - reload_logits).abs().max())
                result = evaluate(forward(model, tokens, args.batch), rows, tokenizer)
                count = model.num_parameters()
                del model
        else:
            result = evaluate(forward(model, tokens, args.batch), rows, tokenizer)
            count = model.num_parameters()
            del model
        result.update(parameters=count, **checks)
        if args.sgf:
            result["methods"] = {}
            for method in sorted({r["method"] for r in rows}):
                subset = [r for r in result["rows"] if r["method"] == method]
                result["methods"][method] = dict(
                    complete=sum(r["complete"] for r in subset),
                    top1=sum(r["correct"] for r in subset),
                    pairs=sum(a["correct"] and b["correct"]
                              for a, b in zip(subset[::2], subset[1::2])))
        report["arms"][arm] = result
        print(arm, {k:v for k,v in result.items() if k != "rows"}, flush=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
