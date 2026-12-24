"""Compare two already-scored readers on identical frozen evidence."""
import argparse
import json
from pathlib import Path
import random
from statistics import mean


def compare(reference, candidate, draws=20000, seed=1201):
    if reference["bundle"] != candidate["bundle"]:
        raise ValueError("Evidence bundle hashes differ")
    a, b = reference["scores"], candidate["scores"]
    keys_a = [(r["id"], r["method"]) for r in a]
    keys_b = [(r["id"], r["method"]) for r in b]
    if not keys_a or keys_a != keys_b or len(set(keys_a)) != len(keys_a):
        raise ValueError("Score rows must have identical, unique, ordered IDs")
    methods = sorted({method for _, method in keys_a})
    id_sets = [{i for i, m in keys_a if m == method} for method in methods]
    if any(ids != id_sets[0] for ids in id_sets):
        raise ValueError("Retrieval arms do not share question IDs")
    rng = random.Random(seed)
    out = {"bundle": reference["bundle"], "reference": reference["model"],
           "candidate": candidate["model"], "bootstrap_draws": draws, "seed": seed,
           "methods": {}}
    for method in methods:
        pairs = [(x, y) for x, y in zip(a, b, strict=True) if x["method"] == method]
        if any(row["em"] not in (0, 1) or not 0 <= row["f1"] <= 1
               for pair in pairs for row in pair):
            raise ValueError("Invalid score values")
        differences = [y["em"] - x["em"] for x, y in pairs]
        n = len(pairs)
        samples = sorted(sum(differences[rng.randrange(n)] for _ in range(n)) / n
                         for _ in range(draws))
        out["methods"][method] = {
            "n": n, "reference_em": mean(x["em"] for x, _ in pairs),
            "candidate_em": mean(y["em"] for _, y in pairs),
            "reference_f1": mean(x["f1"] for x, _ in pairs),
            "candidate_f1": mean(y["f1"] for _, y in pairs),
            "candidate_wins": differences.count(1), "candidate_losses": differences.count(-1),
            "em_difference": mean(differences),
            "bootstrap_95_percentile": [samples[int(.025 * (draws - 1))],
                                        samples[int(.975 * (draws - 1))]],
        }
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--draws", type=int, default=20000)
    args = parser.parse_args()
    if args.draws < 100:
        parser.error("Use at least 100 bootstrap draws")
    report = compare(json.loads(args.reference.read_text(encoding="utf8")),
                     json.loads(args.candidate.read_text(encoding="utf8")), args.draws)
    with args.output.open("x", encoding="utf8") as stream:
        json.dump(report, stream, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
