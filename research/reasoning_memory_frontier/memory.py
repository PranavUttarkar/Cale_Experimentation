"""Freeze paired snapshots for read-only SGF integration tests."""
import random
import sys
from contextlib import closing
from pathlib import Path


def snapshots(sgf, n, seed):
    sys.path.insert(0, str(Path(sgf).resolve()))
    from learned_pages import LearnedPages
    from doc_memory import BM25

    rng = random.Random(seed)
    # Two documents must be joined. Both possible codes exist in both worlds.
    names = [f"Depot{seed}x{i}" for i in range(max(n, 64))]
    codes = [rng.sample(range(10), 2) for _ in names]
    for version in range(2):
        docs = []
        for i, name in enumerate(names):
            for side in (0, 1):
                docs.append(f"Locker{seed}x{i}y{side}\nThe access code is {codes[i][side]}.")
            docs.append(f"{name}\nThe assigned locker is Locker{seed}x{i}y{(i + version) % 2}.")
        random.Random(42).shuffle(docs)
        body = "\n\n".join(docs) + "\n\n"
        lookup = {d.splitlines()[0]: d for d in docs}
        with closing(LearnedPages(body)) as index, closing(BM25(body)) as bm25:
            for i, name in enumerate(names[:n]):
                side = (i + version) % 2
                question = f"What is the access code for {name}?"
                needed = [name, f"Locker{seed}x{i}y{side}"]
                alternatives = [lookup[f"Locker{seed}x{i}y{j}"] for j in (0, 1)]
                if i % 2:
                    alternatives.reverse()
                evidence = {"linked": [d for d, _ in index.select(question)[:3]],
                            "bm25": bm25.rank(question),
                            "conflict": [lookup[name], *alternatives],
                            "oracle": [lookup[key] for key in needed]}
                for method, hits in evidence.items():
                    titles = [d.splitlines()[0] for d in hits]
                    prompt = "\n".join(hits) + f"\n{question}\nThe access code is"
                    yield dict(pair=i, version=version, method=method, titles=titles,
                               complete=set(needed).issubset(titles), prompt=prompt,
                               gold=str(codes[i][side]), foil=str(codes[i][1-side]))

