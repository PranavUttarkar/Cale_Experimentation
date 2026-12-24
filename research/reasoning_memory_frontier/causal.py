"""Development-only matched ablations on Qwen2. No training or external labels."""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import random
import time

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer


def worlds(n, seed, calibration=False, matched_ids=False):
    rng = random.Random(seed)
    for i in range(n):
        a, b = rng.sample(range(10), 2)
        if matched_ids:
            left, right, absent = rng.sample(range(1000, 9999), 3)
        else:
            left, right = rng.sample(range(100, 999), 2)
            absent = 1000 + i
        first = rng.randrange(2)
        for change in range(2):
            target = first ^ change
            if calibration:
                text = (f"Unit {left} has label {a}. Unit {right} has label {b}. "
                        f"Report the label of unit {(left, right)[target]}.")
                yield "novel", text, str((a, b)[target]), str((b, a)[target])
                continue
            table = f"Locker {left}: code {a}. Locker {right}: code {b}."
            query = " What is the assigned locker's code? If missing, answer X."
            for family in ("edit", "stable", "missing"):
                selected = target if family == "edit" else first
                assigned = absent if family == "missing" else (left, right)[selected]
                noise = i + 2000 + (change if family != "edit" else 0)
                prompt = f"Assignment: locker {assigned}. Ticket {noise}. {table}" + query
                answer = "X" if family == "missing" else str((a, b)[selected])
                yield family, prompt, answer, str((b, a)[selected])


def calibration_rows(seed):
    rows = []
    facts = [("France", "Paris", "Rome"), ("Japan", "Tokyo", "Lima"),
             ("Canada", "Ottawa", "Madrid"), ("Egypt", "Cairo", "Paris"),
             ("Italy", "Rome", "London"), ("China", "Beijing", "Berlin"),
             ("Spain", "Madrid", "Tokyo"), ("Germany", "Berlin", "Lima")]
    random.Random(seed).shuffle(facts)
    for i, (country, city, other) in enumerate(facts):
        choices = (city, other) if i % 2 == 0 else (other, city)
        q = f"Capital of {country}? 1 = {choices[0]}, 2 = {choices[1]}. Answer 1 or 2."
        gold, foil = ("1", "2") if i % 2 == 0 else ("2", "1")
        rows.append(("closed", q, gold, foil))
        for family, value, answer, rival in [("supplied", city, gold, foil),
                                              ("override", other, foil, gold)]:
            text = f"Use this fictional atlas. {country}'s capital is {value}. " + q
            rows.append((family, text, answer, rival))
    rows.extend(worlds(4, seed, True))
    for i in range(4):
        rows.append(("rule", f"Add 2 to {i}.", str(i+2), str(i+1)))
        rows.append(("absent", f"Record {i} is empty. Return X if no value is recorded.", "X", str(i)))
    return rows


def calibration_rows_v2(seed):
    """Add independent, matched-ID evidence and missing-record calibration worlds."""
    rows = calibration_rows(seed)
    for family, prompt, gold, foil in worlds(12, seed + 100000, matched_ids=True):
        if family == "edit":
            rows.append(("novel", prompt, gold, foil))
        elif family == "missing":
            rows.append(("absent", prompt, gold, foil))
    return rows


def selector_cost(damage, weight):
    # damage columns are closed, supplied, override, novel, rule, absent
    protected = damage[:, 1:].clamp_min(0).amax(1)
    restored = (damage[:, 0] - damage[:, 1].clamp_min(0)).clamp_min(0)
    return protected - weight * restored


@contextmanager
def masked(layers, drops):
    handles = []
    try:
        for layer, channels in drops:
            def intervene(module, args, idx=channels):
                return (args[0].index_fill(-1, idx, 0),)
            handles.append(layers[layer].mlp.down_proj.register_forward_pre_hook(intervene))
        yield
    finally:
        for handle in handles:
            handle.remove()


def summarize(rows, predictions):
    result = {}
    for family in sorted(set(r[0] for r in rows)):
        outcomes = [(r[2], pred) for r, pred in zip(rows, predictions, strict=True) if r[0] == family]
        correct = [gold == pred for gold, pred in outcomes]
        result[family] = dict(correct=sum(correct), total=len(correct),
                              both=sum(a and b for a, b in zip(correct[::2], correct[1::2])),
                              same=sum(a[1] == b[1] for a, b in zip(outcomes[::2], outcomes[1::2])))
    return result


@torch.inference_mode()
def run(model_id, n, seed, smoke, output, cuts, baseline_only, format_check, matched_ids=False,
        replay=None, calibration_v2=False, eval_seed_override=None, model_revision=None):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        torch.set_num_threads(4)
    dtype = torch.float32 if device == "cpu" else torch.float16
    revision = replay.get("revision") if replay else model_revision
    tok = AutoTokenizer.from_pretrained(model_id, revision=revision, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision,
                                               torch_dtype=dtype).to(device).eval()
    layers = model.model.layers
    width = model.config.intermediate_size
    assert model.config.model_type == "qwen2" and width % 64 == 0
    cal = calibration_rows_v2(seed) if calibration_v2 else calibration_rows(seed)
    eval_seed = eval_seed_override if eval_seed_override is not None else (
        91279 if matched_ids else (91278 if format_check else 91277))
    if calibration_v2 and eval_seed == seed + 100000:
        raise ValueError("Calibration and evaluation world seeds must differ")
    if format_check and (eval_seed == 71301 or calibration_v2 and seed + 100000 == 71301):
        raise ValueError("Format-selection worlds must differ from calibration and evaluation")
    dev = list(worlds(n, eval_seed, matched_ids=matched_ids))
    report = dict(model=Path(model_id).name, model_id=model_id,
                  revision=revision or getattr(model.config, "_commit_hash", None),
                  torch=torch.__version__, transformers=transformers.__version__, seed=seed,
                  device=torch.cuda.get_device_name() if device == "cuda" else device,
                  smoke=smoke, baseline_only=baseline_only, width=width, n=n,
                  parent_parameters=model.num_parameters(), arms={}, interventions=[], dev=dev,
                  calibration=cal, eval_seed=eval_seed, matched_ids=matched_ids,
                  calibration_version=2 if calibration_v2 else 1)

    def save():
        temp = output.with_suffix(".tmp")
        temp.write_text(json.dumps(report), encoding="utf8")
        temp.replace(output)

    examples = ("Examples:\nAssignment: locker 701. Locker 701: code 8. Locker 702: code 4."
                " The assigned locker's code is 8.\n"
                "Assignment: locker 703. Locker 701: code 8. Locker 702: code 4."
                " The assigned locker's code is X.\n\n")
    def encode(rows, style):
        prompts = []
        for family, question, _, _ in rows:
            content = question + " Return one character only."
            if style == "plain":
                prompt = content + "\nAnswer:\n"
            else:
                if style == "examples" and (family in {"edit", "stable", "missing"} or
                                            calibration_v2 and family in {"novel", "absent"}):
                    content = examples + content
                prompt = tok.apply_chat_template([{"role": "user", "content": content}],
                                                  tokenize=False, add_generation_prompt=True)
                if style != "legacy":
                    prompt += "Answer:\n"
            prompts.append(prompt)
        return tok(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to(device)

    def token(s):
        ids = tok.encode(s, add_special_tokens=False)
        assert len(ids) == 1
        return ids[0]

    def logits(batch):
        hidden = model.model(**batch, use_cache=False).last_hidden_state[:, -1]
        return model.lm_head(hidden).float()

    def predict(rows, style):
        guesses = []
        for start in range(0, len(rows), 16):
            batch = encode(rows[start:start+16], style)
            guesses.extend(logits(batch).argmax(1).tolist())
        return [tok.decode([x]).strip() for x in guesses]

    style = replay["prompt_style"] if replay else "legacy"
    if format_check and not replay:
        format_rows = list(worlds(8 if smoke else 24, 71301, matched_ids=matched_ids))
        results = {}
        for candidate in ("legacy", "plain", "prefill", "examples"):
            results[candidate] = summarize(format_rows, predict(format_rows, candidate))
        def score(candidate):
            result = results[candidate]
            rates = [result[f]["both"] / (result[f]["total"] // 2)
                     for f in ("edit", "stable", "missing")]
            return min(rates), rates[0], sum(rates)
        style = max(results, key=score)
        report["format_check"] = dict(seed=71301, stats=results)
        print("format study", style, results, flush=True)
    report["prompt_style"] = style
    batches = [encode(dev[i:i+16], style) for i in range(0, len(dev), 16)]

    def evaluate(name):
        guesses = torch.cat([logits(batch).argmax(1) for batch in batches]).tolist()
        predictions = [tok.decode([x]).strip() for x in guesses]
        stats = summarize(dev, predictions)
        report["arms"][name] = dict(stats=stats, predictions=predictions)
        print(name, stats, flush=True)
        save()
        return stats

    parent = evaluate("parent")
    competent = parent["edit"]["both"] >= .7*n and parent["stable"]["correct"] >= 1.6*n
    if format_check:
        competent = competent and parent["missing"]["correct"] >= 1.6*n
    report["competent"] = competent
    save()
    if not (competent or smoke or baseline_only or replay):
        return False

    if replay:
        if replay["width"] != width or replay["parent_parameters"] != model.num_parameters():
            raise ValueError("Replay model does not match the calibration checkpoint")
        report["rankings"] = replay["rankings"]
        report["replay_revision"] = revision
        report["tile_size"] = replay["tile_size"]
        for name, arm in replay["arms"].items():
            if name == "parent":
                continue
            method = name.rsplit("-", 1)[0]
            removed = arm["removed_per_layer"]
            ordering = replay["rankings"][method]
            if len(ordering) != len(layers) or arm["affected_layers"] != len(layers):
                raise ValueError("Replay requires a completed cut on every layer")
            if any(len(order) < removed or len(set(order)) != len(order) or
                   min(order) < 0 or max(order) >= width for order in ordering.values()):
                raise ValueError("Invalid replay channel order")
            drops = [(i, torch.tensor(ordering[str(i)][:removed], device=device))
                     for i in range(len(layers))]
            with masked(layers, drops):
                evaluate(name)
            report["arms"][name].update({k: arm[k] for k in
                                          ("removed_per_layer", "equivalent_parameters", "affected_layers")})
            save()
        return True

    batch = encode(cal, style)
    energy = []
    handles = []
    for layer in layers:
        def collect(module, args):
            x = args[0].float().masked_fill(~batch.attention_mask.bool().unsqueeze(-1), 0)
            energy.append(x.square().sum((0, 1)) * module.weight.float().square().sum(0))
        handles.append(layer.mlp.down_proj.register_forward_pre_hook(collect))
    try:
        base = logits(batch)
    finally:
        for handle in handles:
            handle.remove()
    gold = torch.tensor([token(r[2]) for r in cal], device=device)
    foil = torch.tensor([token(r[3]) for r in cal], device=device)
    pos = torch.arange(len(cal), device=device)

    def margins(values):
        return values[pos, gold] - values[pos, foil]

    before = margins(base)
    known = base.argmax(1)[:24:3] == gold[:24:3]
    report["known"] = known.tolist()
    if known.sum().item() < 4 and not (smoke or baseline_only):
        report["stop"] = "fewer than four known facts"
        save()
        return False
    families = ["closed", "supplied", "override", "novel", "rule", "absent"]
    report["families"] = families
    groups = torch.tensor([[r[0] == f for r in cal] for f in families], device=device)
    groups[:2, :24] &= known.repeat_interleave(3)
    means = groups.float() / groups.sum(1, keepdim=True).clamp_min(1)
    scale = ((means @ before.square()) - (means @ before).square()).clamp_min(.01).sqrt()
    tile_size = 64 if smoke else 128
    assert width % tile_size == 0
    total_tiles = width // tile_size
    counts = [1] if smoke else sorted({min(total_tiles - 1, max(1, round(cut * total_tiles)))
                                     for cut in cuts})
    report["tile_size"] = tile_size
    rankings = {"energy": [], "random": []}
    if not baseline_only:
        rankings.update(protected=[], causal025=[], causal1=[])
    rng = torch.Generator().manual_seed(seed)
    started = time.perf_counter()
    for i, values in enumerate(energy):
        if smoke and i != len(layers)//2:
            continue
        tiles = values.argsort(stable=True).reshape(-1, tile_size)
        rankings["energy"].append((i, tiles.flatten()))
        random_ids = torch.randperm(width, generator=rng).to(device)
        rankings["random"].append((i, random_ids))
        if baseline_only:
            continue
        tiles = tiles[:min(2*max(counts), total_tiles)]
        changes = []
        for tile in tiles:
            with masked(layers, [(i, tile)]):
                changes.append((means @ (before - margins(logits(batch)))) / scale)
        damage = torch.stack(changes)
        assert torch.isfinite(damage).all()
        report["interventions"].append(dict(layer=i, damage=damage.tolist(), candidates=tiles.tolist()))
        for name, weight in [("protected", 0), ("causal025", .25), ("causal1", 1)]:
            order = selector_cost(damage, weight).argsort(stable=True)
            rankings[name].append((i, tiles[order].flatten()))
        print("layer", i, "tiles tested", len(tiles), flush=True)
        save()
    report["ranking_seconds"] = time.perf_counter() - started
    report["rankings"] = {method: {i: ids.tolist() for i, ids in order}
                          for method, order in rankings.items()}
    for count in counts:
        removed = count * tile_size
        for method, order in rankings.items():
            name = f"{method}-{removed}"
            drops = [(i, channels[:removed]) for i, channels in order]
            with masked(layers, drops):
                evaluate(name)
            report["arms"][name].update(
                removed_per_layer=removed, affected_layers=len(drops),
                equivalent_parameters=model.num_parameters() - len(drops)*removed*3*model.config.hidden_size)
            save()
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-3B-Instruct"])
    parser.add_argument("--model-revision", help="Pin the model and tokenizer Hub revision")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--seed", type=int, default=541)
    parser.add_argument("--worlds", type=int, default=100)
    parser.add_argument("--cuts", nargs="+", type=float, default=[.10, .25, .40, .55, .70, .85])
    parser.add_argument("--baseline-only", action="store_true")
    parser.add_argument("--format-check", action="store_true")
    parser.add_argument("--matched-ids", action="store_true",
                        help="Use the same ID distribution for present and absent records")
    parser.add_argument("--calibration-v2", action="store_true",
                        help="Add matched-ID open-book and missing-evidence calibration worlds")
    parser.add_argument("--eval-seed", type=int, help="Use fresh development worlds")
    parser.add_argument("--replay", type=Path, help="Score the frozen masks of a completed sweep")
    args = parser.parse_args()
    if args.worlds < 1 or any(not 0 < cut < 1 for cut in args.cuts):
        parser.error("Use positive world counts and cut fractions between zero and one")
    replay = json.loads(args.replay.read_text(encoding="utf8")) if args.replay else None
    if replay and (args.smoke or args.baseline_only or args.calibration_v2 or args.model_revision or
                   not args.matched_ids or not args.format_check):
        parser.error("Replay requires --matched-ids and --format-check with full evaluation")
    if replay and (not replay.get("competent") or "rankings" not in replay or len(replay["arms"]) < 2):
        parser.error("Replay requires a competent source run with evaluated masks")
    models = [replay["model_id"]] if replay else args.models
    for model_id in models:
        suffix = "-format" if args.format_check else ""
        if args.matched_ids:
            suffix += "-matched"
        if args.calibration_v2:
            suffix += "-calv2"
        if args.eval_seed is not None:
            suffix += f"-eval{args.eval_seed}"
        path = Path(f"study-{Path(model_id).name}-{args.seed}{suffix}.json")
        if path.exists():
            raise FileExistsError(path)
        if run(model_id, 2 if args.smoke else args.worlds, args.seed, args.smoke, path,
               args.cuts, args.baseline_only, args.format_check, args.matched_ids, replay,
               args.calibration_v2, args.eval_seed, args.model_revision):
            break
