"""Diversity re-ranking (MMR) on the content recommender: what does it cost in NDCG?

Lambda is the smallest value whose validation NDCG@10 stays within 5% of no re-ranking.

    python diversity.py --data DIR --out diversity.json
"""
import argparse, json
from pathlib import Path

import numpy as np

from recsys import DAY, K, Split, content, embed, load, metrics

LAMBDAS = (1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3)


def rerank(split, score_fn, emb, pool):
    """For every lambda: top-K picked from the 50 best by maximal marginal relevance."""
    out = {l: [] for l in LAMBDAS}
    for s in range(0, len(split.users), 512):
        users = split.users[s:s + 512]
        sc = np.array(score_fn(users), np.float32)
        sc[:, ~pool] = -np.inf
        for r, a in enumerate(users):
            sc[r, split.history[a]] = -np.inf
        cand = np.argpartition(-sc, 50, axis=1)[:, :50]
        cand = np.take_along_axis(cand, np.argsort(-np.take_along_axis(sc, cand, 1), axis=1), 1)
        rel = np.take_along_axis(sc, cand, 1)
        rel = (rel - rel[:, -1:]) / np.maximum(rel[:, :1] - rel[:, -1:], 1e-9)
        v = emb[cand]
        sim = v @ v.transpose(0, 2, 1)
        # e5 similarities crowd around 0.9: stretch them over the candidates so they can weigh against relevance
        off = np.where(np.eye(50, dtype=bool), np.nan, sim)
        low, high = np.nanmin(off, (1, 2), keepdims=True), np.nanmax(off, (1, 2), keepdims=True)
        sim = (sim - low) / np.maximum(high - low, 1e-9)
        rows = np.arange(len(users))
        for l in LAMBDAS:
            near, taken = np.zeros((len(users), 50), np.float32), np.zeros((len(users), 50), bool)
            picked = np.zeros((len(users), K), int)
            for k in range(K):
                value = np.where(taken, -np.inf, l * rel - (1 - l) * near)
                best = value.argmax(1)
                picked[:, k] = cand[rows, best]
                taken[rows, best] = True
                near = sim[rows, best] if k == 0 else np.maximum(near, sim[rows, best])
            out[l].append(picked)
    return {l: np.vstack(v) for l, v in out.items()}


def alike(top, emb):
    """Mean cosine between two products on the same shelf (1 = all the same)."""
    v = emb[top]
    return round(float(((v @ v.transpose(0, 2, 1)).sum((1, 2)) - K).mean() / (K * (K - 1))), 4)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--data", type=Path, required=True)
    a.add_argument("--out", type=Path, required=True)
    args = a.parse_args()
    u, i, t, title, nu, ni = load(args.data)
    emb = embed(args.data, title)
    t1, t2 = np.quantile(t, [0.8, 0.9])
    val = Split(u, i, t, nu, ni, t1, t2)
    tops = rerank(val, content(val, emb, 0.5), emb, val.live)
    res = {"val": {str(l): {"ndcg": metrics(val, v)["ndcg"][0], "alike": alike(v, emb)} for l, v in tops.items()}}
    floor = 0.95 * res["val"]["1.0"]["ndcg"]
    chosen = min(l for l in LAMBDAS if res["val"][str(l)]["ndcg"] >= floor)
    res["lambda"] = chosen
    test = Split(u, i, t, nu, ni, t2, t[-1] + 1)
    for name, which, pool in (("all", "all", test.live), ("new_shelf", "new", test.new)):
        tops = rerank(test, content(test, emb, 0.5), emb, pool)
        res[name] = {tag: metrics(test, tops[l], which) | {"alike": alike(tops[l], emb)} for tag, l in (("before", 1.0), ("after", chosen))}
    args.out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res))


if __name__ == "__main__":
    main()
