"""Sweep structured cuts on the frozen SGF evidence-copying control."""
import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from causal import masked
from pilot import calibrate, evaluate, forward, inputs, records, shrink


@torch.inference_mode()
def run(args):
    torch.set_num_threads(4)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(args.model, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype).to(device).eval()
    source = json.loads(Path(__file__).with_name("combined.json").read_text(encoding="utf8"))
    rows = [{key: row[key] for key in ("pair", "prompt", "gold", "foil")}
            for row in source["arms"]["parent"]["rows"] if row["method"] == "linked"]
    tokens = inputs(tok, rows, device)
    score = calibrate(model, inputs(tok, list(records(16, 541)), device), 8)
    order = [values.argsort(stable=True) for values in score]
    width = model.config.intermediate_size
    parent_count = model.num_parameters()
    report = dict(width=width, parent_parameters=parent_count, seed=541, arms=[])
    qualified = None
    for cut in (0, *args.cuts):
        removed = round(cut * width / 64) * 64
        drops = [(i, channels[:removed]) for i, channels in enumerate(order)] if removed else []
        with masked(model.model.layers, drops):
            logits = forward(model, tokens, 8)
        result = evaluate(logits, rows, tok)
        remaining = parent_count - 3 * model.config.hidden_size * len(drops) * removed
        result.update(removed=removed, equivalent_parameters=remaining)
        report["arms"].append(result)
        print(f"cut={removed/width:.1%} equivalent_params={remaining:,} "
              f"pairs={result['pairs']}/{len(rows)//2}", flush=True)
        if removed and result["pairs"] >= .9*report["arms"][0]["pairs"]:
            qualified = (removed, remaining, logits)
    if qualified is not None:
        removed, remaining, masked_logits = qualified
        shrink(model, [channels[removed:].sort().values for channels in order])
        assert model.num_parameters() == remaining
        sliced = forward(model, tokens, 8)
        torch.testing.assert_close(sliced, masked_logits,
                                   atol=.2 if device == "cuda" else .002, rtol=.003)
        report["sliced"] = dict(removed=removed, parameters=remaining,
                                logit_max_error=float((sliced-masked_logits).abs().max()))
    with args.output.open("x", encoding="utf8") as f:
        json.dump(report, f, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="../../../models/qwen2.5-0.5b")
    parser.add_argument("--output", type=Path, default=Path("easy-sweep.json"))
    parser.add_argument("--cuts", nargs="+", type=float, default=[.10, .25, .40, .55, .70, .85])
    args = parser.parse_args()
    if args.output.exists() or any(not 0 < cut < 1 for cut in args.cuts):
        parser.error("Use a fresh output path and cuts between zero and one")
    args.cuts = sorted(set(args.cuts))
    run(args)
