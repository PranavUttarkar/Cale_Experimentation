"""Derive exploratory masks by reranking low-energy tiles with saved interventions.

No calibration or model inference occurs here. Output is a replay-compatible report;
all selectors use the original, independently generated evaluation worlds.
"""
import argparse
import copy
import json
import math
from pathlib import Path


def make_report(source, cuts=(1152, 2816), pools=(2,)):
    result = copy.deepcopy(source)
    if not source.get("competent"):
        raise ValueError("Source parent did not pass its competency gate")
    tile_size = source["tile_size"]
    interventions = {str(item["layer"]): item for item in source["interventions"]}
    energy = source["rankings"]["energy"]
    if set(interventions) != set(energy):
        raise ValueError("Interventions and energy rankings cover different layers")
    result["rankings"] = {"energy": energy}
    result["arms"] = {"parent": source["arms"]["parent"]}
    result["derived_masks"] = {"method": "low-energy candidate pool then saved causal reranking",
                               "source_revision": source["revision"], "cuts": list(cuts),
                               "pool_multipliers": list(pools),
                               "selection_is_exploratory": True}
    for cut in cuts:
        if cut % tile_size:
            raise ValueError("Cuts must align to intervention tiles")
        energy_arm = source["arms"][f"energy-{cut}"]
        result["arms"][f"energy-{cut}"] = energy_arm
        for multiplier in pools:
            if multiplier < 1:
                raise ValueError("Candidate pool must fit the cut")
            for weight, label in ((0, "protected"), (.25, "causal025"), (1, "causal1")):
                name = f"pool{multiplier}cut{cut}{label}"
                rankings = {}
                for layer, ordering in energy.items():
                    item = interventions[layer]
                    candidates, damages = item["candidates"], item["damage"]
                    if len(candidates) != len(damages):
                        raise ValueError("Missing intervention results")
                    by_tile = {}
                    for ids, damage in zip(candidates, damages, strict=True):
                        if len(ids) != tile_size or len(damage) != 6 or not all(map(math.isfinite, damage)):
                            raise ValueError("Invalid intervention tile")
                        key = tuple(ids)
                        if key in by_tile:
                            raise ValueError("Duplicate intervention tile")
                        protected = max(0., *damage[1:])
                        restored = max(0., damage[0] - max(0., damage[1]))
                        by_tile[key] = protected - weight * restored
                    pool_size = min(len(ordering) // tile_size, multiplier * cut // tile_size)
                    tiles = [tuple(ordering[i*tile_size:(i+1)*tile_size]) for i in range(pool_size)]
                    if any(t not in by_tile for t in tiles):
                        raise ValueError("Candidate pool exceeds the measured interventions")
                    ranked = sorted(tiles, key=by_tile.__getitem__)
                    rankings[layer] = [channel for tile in ranked for channel in tile]
                result["rankings"][name] = rankings
                result["arms"][f"{name}-{cut}"] = dict(energy_arm)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cuts", type=int, nargs="+", default=[1152, 2816])
    parser.add_argument("--pools", type=int, nargs="+", default=[2])
    args = parser.parse_args()
    report = make_report(json.loads(args.source.read_text(encoding="utf8")), args.cuts, args.pools)
    with args.output.open("x", encoding="utf8") as stream:
        json.dump(report, stream)
    print("Derived", len(report["arms"]) - 1, "equal-cut arms")


if __name__ == "__main__":
    main()
