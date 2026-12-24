"""Audit and summarize mask sweeps on the paired synthetic reasoning workload."""
import argparse
import json
from math import comb
from pathlib import Path


def paired_edits(rows, predictions):
    gold = [row[2] for row in rows if row[0] == "edit"]
    actual = [pred for row, pred in zip(rows, predictions, strict=True) if row[0] == "edit"]
    assert len(gold) % 2 == 0
    assert all(a != b for a, b in zip(gold[::2], gold[1::2]))
    correct = [pred == expected for pred, expected in zip(actual, gold, strict=True)]
    return [a and b for a, b in zip(correct[::2], correct[1::2])]


def compare(a, b):
    wins = sum(x and not y for x, y in zip(a, b, strict=True))
    losses = sum(y and not x for x, y in zip(a, b, strict=True))
    n = wins + losses
    p = min(1., 2 * sum(comb(n, k) for k in range(min(wins, losses)+1)) / (2**n))
    return f"{wins}/{losses}, p={p:.3g}"


def summarize(path):
    data = json.loads(path.read_text(encoding="utf8"))
    parent = data["arms"]["parent"]
    gold = paired_edits(data["dev"], parent["predictions"])
    assert sum(gold) == parent["stats"]["edit"]["both"] and len(gold) == data["n"]
    print(f"{data['model']}  format={data.get('prompt_style', 'legacy')} "
          f"competent={data.get('competent')}  parent edit={sum(gold)}/{len(gold)}")
    print("selector             MLP removed  parameters    edit      stable   missing  vs energy (wins/losses)")
    for name, arm in data["arms"].items():
        edits = paired_edits(data["dev"], arm["predictions"])
        stats = arm["stats"]
        assert sum(edits) == stats["edit"]["both"]
        others = [f"{stats[k]['correct']}/{stats[k]['total']}" for k in ("stable", "missing")]
        removed = arm.get("removed_per_layer", 0)
        fraction = removed / data["width"]
        count = arm.get("equivalent_parameters", data.get("parent_parameters", 0))
        baseline = data["arms"].get(f"energy-{removed}")
        advantage = compare(edits, paired_edits(data["dev"], baseline["predictions"])) if baseline else "—"
        print(f"{name:21} {fraction:8.1%}  {count:11,}  "
              f"{sum(edits):3}/{len(gold):<4} {others[0]:>8} {others[1]:>9}  {advantage}")
    if data.get("competent"):
        for name in dict.fromkeys(key.rsplit("-", 1)[0] for key in data["arms"] if "-" in key):
            rungs = [arm for key, arm in data["arms"].items() if key.rsplit("-", 1)[0] == name]
            failures = [arm["removed_per_layer"] / data["width"] for arm in rungs
                        if arm["stats"]["edit"]["both"] < .9*sum(gold)
                        or arm["stats"]["stable"]["correct"] < .9*parent["stats"]["stable"]["correct"]
                        or arm["stats"]["missing"]["correct"] < .9*parent["stats"]["missing"]["correct"]]
            print(name, "first tested rung below 90% retention on any metric:",
                  f"{min(failures):.1%}" if failures else "none observed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("reports", type=Path, nargs="+")
    for report in parser.parse_args().reports:
        summarize(report)
