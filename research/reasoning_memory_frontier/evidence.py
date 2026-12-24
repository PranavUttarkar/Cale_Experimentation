"""Validate the SGF development export before a matched reader run."""
import argparse
import hashlib
import json
from pathlib import Path

SOURCE = "a01342761e8748695ca923b13e50f4c107c788344bd62fab009d485269eb96fd"


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def load_bundle(sgf):
    raw = (sgf / "runs/joint_evidence.jsonl").read_text(encoding="utf8").splitlines()
    manifest = (sgf / "results/joint_manifest.jsonl").read_text(encoding="utf8").splitlines()
    if len(raw) != 240 or len(manifest) != 240:
        raise ValueError("Expected the complete 120-question, two-retriever export")
    allowed = {"id", "question_hash", "source", "actual", "method", "ordered_passages",
               "excerpt_hashes", "gemma_evidence_tokens", "lookup_ms"}
    seen = {}
    records = []
    for line, entry in zip(raw, manifest, strict=True):
        row, meta = json.loads(line), json.loads(entry)
        if set(meta) != allowed or set(row) != allowed | {"question", "excerpts"}:
            raise ValueError("Unexpected fields in reader input")
        if any(row[k] != v for k, v in meta.items()) or row["source"] != SOURCE:
            raise ValueError("Manifest or source mismatch")
        if digest(row["question"]) != row["question_hash"]:
            raise ValueError("Question has changed")
        if [digest(s) for s in row["excerpts"]] != row["excerpt_hashes"]:
            raise ValueError("Evidence has changed")
        if not 0 < len(row["excerpts"]) == len(row["ordered_passages"]) <= 4:
            raise ValueError("Passage budget mismatch")
        key = row["id"], row["method"]
        if key in seen or row["method"] not in ("graph", "linked"):
            raise ValueError("Invalid arm or duplicate question")
        seen[key] = row["question_hash"]
        records.append(row)
    questions = {i for i, method in seen}
    archived = json.loads((sgf / "results/musique_gpu_compact.json").read_text())
    if questions != {row[0] for row in archived["rows"]}:
        raise ValueError("Only previously evaluated development IDs are allowed")
    if len(questions) != 120 or any(seen[i, "graph"] != seen[i, "linked"] for i in questions):
        raise ValueError("Unpaired evidence")
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("sgf", type=Path)
    records = load_bundle(parser.parse_args().sgf)
    evidence = [(r["id"], r["method"], r["question_hash"], r["excerpt_hashes"]) for r in records]
    print(len(records), "inputs, ordered content SHA256", digest(json.dumps(evidence)))

