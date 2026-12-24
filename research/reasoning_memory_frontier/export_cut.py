"""Materialize a full-layer pruning result and verify it against its mask."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from causal import masked
from pilot import shrink


@torch.inference_mode()
def export(args):
    result = json.loads(args.report.read_text(encoding="utf8"))
    model_id = args.model or result["model_id"]
    revision = result["revision"]
    arm = result["arms"][f"{args.selector}-{args.removed}"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" and not args.fp32 else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision,
                                               torch_dtype=dtype).to(device).eval()
    layers = model.model.layers
    order = result["rankings"][args.selector]
    width = model.config.intermediate_size
    if result["width"] != width or len(order) != len(layers) or not 0 < args.removed < width:
        raise ValueError("The result must contain an evaluated width cut for every layer")
    drops, kept = [], []
    for i in range(len(layers)):
        rank = order[str(i)]
        if len(rank) < args.removed or len(set(rank)) != len(rank) or any(
                channel < 0 or channel >= width for channel in rank):
            raise ValueError(f"Invalid channel ordering in layer {i}")
        removed = set(rank[:args.removed])
        drops.append((i, torch.tensor(sorted(removed), device=device)))
        kept.append(torch.tensor([j for j in range(width) if j not in removed], device=device))

    queries = [pair[1] for pair in result["dev"][:3]]
    tokenizer.padding_side = "left"
    messages = [tokenizer.apply_chat_template([{"role": "user", "content": q}],
                tokenize=False, add_generation_prompt=True) for q in queries]
    batch = tokenizer(messages, padding=True, add_special_tokens=False,
                      return_tensors="pt").to(device)

    def logits():
        return model.lm_head(model.model(**batch, use_cache=False).last_hidden_state[:, -1]).float()

    with masked(layers, drops):
        reference = logits()
    shrink(model, kept)
    sliced = logits()
    if model.num_parameters() != arm["equivalent_parameters"]:
        raise ValueError("Parameter count disagrees with the experiment artifact")
    torch.testing.assert_close(sliced, reference, atol=.25 if dtype == torch.float16 else .002,
                               rtol=.005)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as scratch:
        checkpoint = Path(scratch) / "model"
        model.save_pretrained(checkpoint)
        tokenizer.save_pretrained(checkpoint)
        del model
        model = AutoModelForCausalLM.from_pretrained(checkpoint, torch_dtype=dtype).to(device).eval()
        torch.testing.assert_close(sliced, logits(), atol=0, rtol=0)
        fingerprint = dict(source=str(args.report), selector=args.selector, removed=args.removed,
                           parameters=model.num_parameters(), dtype=str(dtype),
                           mask_slice_max_error=float((reference - sliced).abs().max()))
        (checkpoint / "pruning.json").write_text(json.dumps(fingerprint, indent=2), encoding="utf8")
        checkpoint.rename(args.output)
    print(fingerprint)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("report", type=Path)
    parser.add_argument("selector")
    parser.add_argument("removed", type=int)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", help="Model ID or local path. Required for early reports")
    parser.add_argument("--fp32", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a fresh checkpoint directory")
    export(args)
