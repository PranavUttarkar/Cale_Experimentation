"""Recompute the tracker counts from committed evidence, with no model dependencies."""
import json
from pathlib import Path


def read(name):
    return json.loads(Path(__file__).with_name(name + ".json").read_text(encoding="utf8"))


def audit(name):
    report = read(name)
    arms = report["arms"]
    parent = arms["parent"]
    assert arms["random"]["parameters"] == arms["energy"]["parameters"] < parent["parameters"]
    for arm, run in arms.items():
        if arm != "parent":
            assert run["mask_max_error"] < .001 and run["reload_max_error"] == 0
        rows = run["rows"]
        assert len(rows) == len(parent["rows"])
        totals = {}
        for row, ref in zip(rows, parent["rows"]):
            assert (row["prompt"], row["gold"]) == (ref["prompt"], ref["gold"])
            assert row["correct"] == (row["prediction"] == row["gold"])
        for a, b in zip(rows[::2], rows[1::2]):
            assert a["pair"] == b["pair"] and a["gold"] == b["foil"] and b["gold"] == a["foil"]
            method = a.get("method", "boxes")
            assert method == b.get("method", "boxes")
            if method == "conflict":
                assert a["titles"] == b["titles"] and len(a["titles"]) == 3
                assert a["prompt"].splitlines()[2:] == b["prompt"].splitlines()[2:]
            counts = totals.setdefault(method, [0, 0])
            counts[0] += int(a["correct"] and b["correct"])
            counts[1] += 1
        assert sum(x[0] for x in totals.values()) == run["pairs"]
        assert sum(r["correct"] for r in rows) == run["top1"]
        assert all(n == report["pairs"] for _, n in totals.values())
        print(name, arm, "both correct / pairs", totals)


if __name__ == "__main__":
    data = read("rerank")
    assert len({r["id"] for r in data["rows"]}) == 400
    for method, score in data["scores"].items():
        counts = [sum(r[method][i] for r in data["rows"]) for i in (0, 1)]
        assert counts == score["complete_at_4_and_6"]
        print(method, "complete @4, @6", counts)
    for experiment in ("pilot", "combined", "conflict"):
        audit(experiment)
    for experiment in ("easy-sweep", "easy-refine"):
        path = Path(__file__).with_name(experiment + ".json")
        if not path.exists():
            continue
        sweep = read(experiment)
        for arm in sweep["arms"]:
            rows = arm["rows"]
            correct = [r["gold"] == r["prediction"] for r in rows]
            pairs = sum(a and b for a, b in zip(correct[::2], correct[1::2]))
            assert sum(correct) == arm["top1"] and pairs == arm["pairs"]
            assert arm["equivalent_parameters"] == sweep["parent_parameters"] - 3*896*24*arm["removed"]
            print(experiment, "MLP removed", arm["removed"], "pairs", pairs)
        if "sliced" in sweep:
            sliced = sweep["sliced"]
            arm = next(a for a in sweep["arms"] if a["removed"] == sliced["removed"])
            assert arm["equivalent_parameters"] == sliced["parameters"]

