"""Compare question-grouped ranking against SGF's pointwise graph classifier."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import xgboost as xgb


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('sgf', type=Path)
    parser.add_argument('--out', type=Path, default=Path('rerank.json'))
    args = parser.parse_args()
    raw = (args.sgf / 'runs/musique_graph.jsonl').read_bytes()
    rows = [json.loads(line) for line in raw.splitlines()]
    assert len(rows) == len({r['id'] for r in rows}) == 800
    train, test = rows[:400], rows[400:]
    refs = [json.loads(line) for line in (args.sgf / 'results/musique_graph.jsonl').read_bytes().splitlines()]
    assert [r['id'] for r in refs] == [r['id'] for r in test]
    features = np.concatenate([r['x'] for r in train])
    labels = np.concatenate([r['y'] for r in train])
    groups = [len(r['y']) for r in train]
    options = dict(n_estimators=100, max_depth=3, learning_rate=.1,
                   n_jobs=3, reg_lambda=3, random_state=1)
    output = dict(sha256=hashlib.sha256(raw).hexdigest(), xgboost=xgb.__version__,
                  numpy=np.__version__, scores={}, rows=[])
    for ref in refs:
        output['rows'].append(dict(id=ref['id'], required=ref['required'],
                                   graph=[ref[f'graph_{k}'][1] for k in (4, 6)]))
    for objective in ['rank:pairwise', 'rank:ndcg']:
        ranker = xgb.XGBRanker(**options, objective=objective)
        ranker.fit(features, labels, group=groups)
        for row, out in zip(test, output['rows'], strict=True):
            order = np.argsort(-ranker.predict(np.asarray(row['x'])), kind='stable')
            hits = np.asarray(row['y'])[order].cumsum()
            out[objective] = [int(hits[min(k, len(hits))-1] == row['required']) for k in (4, 6)]
    for name in ['graph', 'rank:pairwise', 'rank:ndcg']:
        values = np.array([r[name] for r in output['rows']])
        delta = values[:, 1] - np.array([r['graph'][1] for r in output['rows']])
        rng = np.random.default_rng(541)
        draws = rng.choice(delta, (10000, len(delta))).mean(axis=1)
        output['scores'][name] = dict(complete_at_4_and_6=values.sum(0).tolist(),
            wins6=int((delta > 0).sum()), losses6=int((delta < 0).sum()),
            delta6_pp_ci95=np.percentile(100*draws, [2.5, 97.5]).round(3).tolist())
    print(output['scores'])
    with args.out.open('x') as stream:
        json.dump(output, stream, indent=2)


if __name__ == '__main__':
    main()
