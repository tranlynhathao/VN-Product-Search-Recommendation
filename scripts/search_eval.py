"""Search quality on the Vietnamese queries and on photo queries. Fusion weights come from dev only."""
import itertools, json
from pathlib import Path

import numpy as np
from PIL import Image

from embed import doc
from lexical import BM25, fold, translate, words
from models import D, Text, unit

ROOT = Path(__file__).parent.parent
K = (1, 5, 10)


def quantize(v):
    """The int8 vectors the page ships."""
    return unit(np.round(v * (127 / np.abs(v).max(1, keepdims=True))).astype(np.float32))


def dhash(path):
    g = np.asarray(Image.open(path).convert("L").resize((9, 8)), np.int16)
    return (g[:, 1:] > g[:, :-1]).ravel()


def standard(s):
    return (s - s.mean(1, keepdims=True)) / (s.std(1, keepdims=True) + 1e-9)


def per_query(scores, relevant):
    order = np.argsort(-scores, axis=1, kind="stable")[:, :10]
    out = {f"recall@{k}": [] for k in K} | {"ndcg@10": []}
    disc = 1 / np.log2(np.arange(2, 12))
    for row, rel in zip(order, relevant):
        hit = np.array([i in rel for i in row], float)
        for k in K:
            out[f"recall@{k}"].append(hit[:k].sum() / min(len(rel), k))
        out["ndcg@10"].append((hit * disc).sum() / disc[:min(len(rel), 10)].sum())
    return {k: np.array(v) for k, v in out.items()}


def summary(m):
    rng = np.random.default_rng(0)
    out = {}
    for k, v in m.items():
        boot = v[rng.integers(0, len(v), (2000, len(v)))].mean(1)
        out[k] = [round(float(x), 4) for x in (v.mean(), *np.percentile(boot, [2.5, 97.5]))]
    return out


def difference(a, b, key="ndcg@10"):
    d = a[key] - b[key]
    rng = np.random.default_rng(0)
    boot = d[rng.integers(0, len(d), (2000, len(d)))].mean(1)
    return [round(float(x), 4) for x in (d.mean(), *np.percentile(boot, [2.5, 97.5]))]


def main():
    cat = json.loads((D / "catalog.json").read_text())
    pick = json.loads((D / "sheets/pick.json").read_text())
    queries = (ROOT / "eval/queries.txt").read_text().strip().split("\n")
    assert len(queries) == len(pick) == 100
    hashes = np.array([dhash(D / "img" / it["img"]) for it in cat])
    # a product and its near-identical images (size or listing variants) all count as correct
    relevant = [set(np.flatnonzero((hashes != hashes[i]).sum(1) <= 3).tolist()) | {i} for i in pick]
    e5, clip = quantize(np.load(D / "emb/e5.npy")), quantize(np.load(D / "emb/clip_vision.npy"))
    bm = BM25([doc(it) for it in cat])
    s = {
        "bm25_raw": np.array([bm.scores(words(q)) for q in queries]),
        "bm25_glossary": np.array([bm.scores(translate(q)) for q in queries]),
        "vector_text": Text("e5")(["query: " + q for q in queries]) @ e5.T,
        "vector_image": Text("mclip")(queries) @ clip.T,
    }
    parts = ["bm25_glossary", "vector_text", "vector_image"]
    z = {p: standard(s[p]) for p in parts}
    dev = np.arange(100) % 3 == 0
    steps = [x / 10 for x in range(11)]
    grid = [w for w in itertools.product(steps, repeat=3) if abs(sum(w) - 1) < 1e-9]

    def fused(w, rows):
        return sum(wi * z[p][rows] for wi, p in zip(w, parts))

    rel = lambda rows: [relevant[i] for i in np.flatnonzero(rows)]
    best = max(grid, key=lambda w: per_query(fused(w, dev), rel(dev))["ndcg@10"].mean())
    best2 = max((w for w in grid if w[0] == 0), key=lambda w: per_query(fused(w, dev), rel(dev))["ndcg@10"].mean())
    s["vector_both"] = fused(best2, slice(None))
    s["hybrid"] = fused(best, slice(None))
    m = {name: per_query(v[~dev], rel(~dev)) for name, v in s.items()}
    res = {
        "catalogue": len(cat), "dev_queries": int(dev.sum()), "test_queries": int((~dev).sum()),
        "weights": dict(zip(parts, best)), "weights_vector_both": dict(zip(parts, best2)),
        "text": {n: summary(v) for n, v in m.items()},
        "hybrid_minus": {n: difference(m["hybrid"], m[n]) for n in m if n != "hybrid"},
    }
    # the same test queries typed without diacritics, same weights
    plain = [fold(q) for q, d in zip(queries, dev) if not d]
    p = {"bm25_glossary": np.array([bm.scores(translate(q)) for q in plain]),
         "vector_text": Text("e5")(["query: " + q for q in plain]) @ e5.T,
         "vector_image": Text("mclip")(plain) @ clip.T}
    both = sum(w * standard(p[n]) for w, n in zip(best, parts))
    res["no_diacritics"] = {"hybrid": summary(per_query(both, rel(~dev))),
                            "vector_image": summary(per_query(p["vector_image"], rel(~dev)))}
    photo = [i for i, it in enumerate(cat) if "photo" in it]
    pv = np.load(D / "emb/clip_vision_photo.npy")
    same = [set(np.flatnonzero((hashes != hashes[i]).sum(1) <= 3).tolist()) | {i} for i in photo]
    res["photo"] = summary(per_query(pv @ clip.T, same)) | {"queries": len(photo)}
    (ROOT / "eval/search.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res))


if __name__ == "__main__":
    main()
