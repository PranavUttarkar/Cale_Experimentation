"""Generate and score matched reader outputs on the frozen SGF development evidence."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
from statistics import mean
import string
import time

from evidence import digest, load_bundle

INSTRUCTION = "Use the passages to answer the question. Give only the shortest answer."


def bundle_id(rows):
    return digest(json.dumps([(r["id"], r["method"], r["question_hash"], r["excerpt_hashes"])
                              for r in rows]))


def load_oracle(path, frozen):
    """Validate SGF's capped/full gold-support diagnostics against frozen IDs."""
    rows = [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]
    questions = {r["id"]: (r["question"], r["question_hash"], r["source"], r["actual"])
                 for r in frozen}
    expected = {(i, method) for i in questions for method in ("oracle_capped", "oracle_full")}
    keys = [(r["id"], r["method"]) for r in rows]
    if len(keys) != len(set(keys)) or set(keys) != expected:
        raise ValueError("Oracle rows do not match the frozen question cohort")
    for row in rows:
        if ((row["question"], row["question_hash"], row["source"], row["actual"])
                != questions[row["id"]] or digest(row["question"]) != row["question_hash"]):
            raise ValueError("Oracle question or source mismatch")
        if (not 0 < len(row["excerpts"]) == len(row["ordered_passages"]) <= 4 or
                [digest(s) for s in row["excerpts"]] != row["excerpt_hashes"]):
            raise ValueError("Oracle passage count or excerpt hash mismatch")
    return rows


def generate(args, rows):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(4)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(args.model, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype).to(device).eval()
    if args.limit:
        ids = list(dict.fromkeys(r["id"] for r in rows))[:args.limit]
        rows = [r for r in rows if r["id"] in ids]
    if not rows:
        raise ValueError("Reader run has no rows")
    result = dict(model=args.model, revision=getattr(model.config, "_commit_hash", None),
                  parameters=model.num_parameters(), device=device, dtype=str(dtype),
                  instruction=INSTRUCTION, bundle=bundle_id(rows), max_new_tokens=24, answers=[])
    with torch.inference_mode():
        for start in range(0, len(rows), 8):
            group = rows[start:start+8]
            prompts = []
            for row in group:
                evidence = "\n\n".join(row["excerpts"])
                content = f"{INSTRUCTION}\n\n{evidence}\n\nQuestion: {row['question']}"
                prompts.append(tokenizer.apply_chat_template([{"role": "user", "content": content}],
                                                              tokenize=False, add_generation_prompt=True))
            batch = tokenizer(prompts, padding=True, add_special_tokens=False,
                              return_tensors="pt").to(device)
            start_time = time.perf_counter()
            generated = model.generate(**batch, do_sample=False, max_new_tokens=24,
                                       pad_token_id=tokenizer.pad_token_id)
            elapsed = time.perf_counter() - start_time
            lengths = batch.attention_mask.sum(1).tolist()
            answers = tokenizer.batch_decode(generated[:, batch.input_ids.shape[1]:],
                                             skip_special_tokens=True)
            for row, answer, length in zip(group, answers, lengths, strict=True):
                result["answers"].append(dict(id=row["id"], method=row["method"],
                    answer=answer.strip(), input_tokens=length, batch_seconds=elapsed))
    with args.output.open("x", encoding="utf8") as stream:
        json.dump(result, stream, indent=2)


def normalized(text):
    text = text.lower().translate(str.maketrans("", "", string.punctuation))
    return re.sub(r"\b(a|an|the)\b", " ", text).split()


def score(args, rows):
    report = json.loads(args.predictions.read_text(encoding="utf8"))
    answers = report["answers"]
    keys = [(r["id"], r["method"]) for r in answers]
    wanted = set(keys)
    matched = [r for r in rows if (r["id"], r["method"]) in wanted]
    if not keys or len(wanted) != len(keys) or keys != [(r["id"], r["method"]) for r in matched]:
        raise ValueError("Predictions must match the ordered development bundle")
    methods = {r["method"] for r in rows}
    if report["bundle"] != bundle_id(matched) or not all((i, method) in wanted
                                                          for i, _ in keys for method in methods):
        raise ValueError("Evidence mismatch or missing paired retrieval method")
    ids = {i for i, _ in keys}
    refs = {}
    with (args.sgf / "runs/musique_dev.jsonl").open(encoding="utf8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["id"] in ids:
                refs[row["id"]] = [normalized(s) for s in [row["answer"], *row["answer_aliases"]]]
    scores = []
    for row in answers:
        actual = normalized(row["answer"])
        expected = refs[row["id"]]
        f1 = max(2 * sum((Counter(actual) & Counter(gold)).values()) / max(1, len(actual)+len(gold))
                 for gold in expected)
        scores.append(dict(id=row["id"], method=row["method"], em=int(actual in expected), f1=f1))
    for method in sorted(methods):
        subset = [r for r in scores if r["method"] == method]
        print(method, "n", len(subset), "EM", mean(r["em"] for r in subset),
              "F1", mean(r["f1"] for r in subset))
    with args.output.open("x", encoding="utf8") as stream:
        json.dump(dict(bundle=report["bundle"], model=report["model"], scores=scores), stream, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("sgf", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--predictions", type=Path, help="Score an existing reader output offline")
    parser.add_argument("--oracle", type=Path, help="Use verified capped and full gold-support diagnostics")
    parser.add_argument("--model", default="../../../models/qwen2.5-0.5b")
    parser.add_argument("--limit", type=int, default=0, help="Optional paired development smoke limit")
    args = parser.parse_args()
    if args.output.exists() or args.limit < 0:
        parser.error("Choose a fresh output path and a nonnegative sample limit")
    rows = load_bundle(args.sgf)
    if args.oracle:
        rows = load_oracle(args.oracle, rows)
    if args.predictions:
        score(args, rows)
    else:
        generate(args, rows)
