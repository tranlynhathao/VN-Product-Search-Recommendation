"""Graded relevance by pooling: score every method, pool their top 10, judge blind, then measure.

    python judge.py score    # encode the queries once, cache every method's scores
    python judge.py sheets   # sheets of pooled products that are not judged yet
    python judge.py report   # read eval/judged.txt, pick settings on dev, score test once

Rule for a relevant product: eval/judging_rule.md. Sheets show no method name and no score.
"""
import itertools, json, random, sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from embed import doc
from lexical import BM25, fold, translate, words
from models import D, Text
from search_eval import dhash, difference, per_query, quantize, standard, summary

ROOT = Path(__file__).parent.parent
CACHE = D / "judge"
PARTS = ("bm25_glossary", "vector_text", "mclip", "siglip")
# typed: as written. plain: without diacritics. plain_en: plain plus its glossary translation. en: the translation alone.
VARIANTS = ("typed", "plain", "plain_en", "en")
DEV = np.arange(100) % 3 == 0


def inputs():
    cat = json.loads((D / "catalog.json").read_text())
    queries = (ROOT / "eval/queries.txt").read_text().strip().split("\n")
    return cat, queries


def score():
    cat, queries = inputs()
    CACHE.mkdir(exist_ok=True)
    bm = BM25([doc(it) for it in cat])
    # catalogue images are encoded once, so they use the full-precision vision models
    e5, clip, sig = (quantize(np.load(D / f"emb/{n}.npy")) for n in ("e5", "clip_vision_fp32", "siglip_vision"))
    enc_e5, enc_clip, enc_sig = Text("e5"), Text("mclip"), Text("siglip_text")
    for name in sys.argv[2:] or VARIANTS:
        typed = queries if name == "typed" else [fold(q) for q in queries]
        english = [" ".join(translate(q)) for q in typed]
        text = {"plain_en": [f"{q} {e}" for q, e in zip(typed, english)],
                "en": [e or q for q, e in zip(typed, english)]}.get(name, typed)
        out = {
            "bm25_raw": np.array([bm.scores(words(q)) for q in typed], np.float32),
            "bm25_glossary": np.array([bm.scores(translate(q)) for q in typed], np.float32),
            "vector_text": enc_e5(["query: " + q for q in text]) @ e5.T,
            "mclip": enc_clip(text) @ clip.T,
            "siglip": enc_sig(text) @ sig.T,
        }
        np.savez(CACHE / f"{name}.npz", **out)
        print(name, flush=True)


def load(name):
    z = np.load(CACHE / f"{name}.npz")
    return {k: z[k] for k in z.files}


def fuse(scores, weights):
    return sum(w * standard(scores[p]) for p, w in weights.items() if w)


def top(s, k=10):
    return np.argsort(-s, axis=1, kind="stable")[:, :k]


# fusions that are pooled before any judging; the old page setting is one of them
POOLED = [
    {"bm25_glossary": .3, "vector_text": .3, "mclip": .4},
    {"bm25_glossary": .3, "vector_text": .3, "siglip": .4},
    {"bm25_glossary": .3, "siglip": .7},
    {"vector_text": .3, "siglip": .7},
    {"bm25_glossary": .25, "vector_text": .25, "mclip": .25, "siglip": .25},
]


def pool():
    out = [set() for _ in range(100)]
    s = load("typed")  # every method on the queries as written; other variants join through chosen.json
    ranked = [top(v) for v in s.values()] + [top(fuse(s, w)) for w in POOLED]
    for q in range(100):
        for r in ranked:
            out[q].update(r[q].tolist())
    chosen = CACHE / "chosen.json"
    if chosen.exists():  # second round: whatever the settings picked on dev put in their top 10
        for name, w, part in json.loads(chosen.read_text()):
            for q, r in enumerate(top(fuse(load(name), w))):
                if part == "all" or DEV[q]:
                    out[q].update(r.tolist())
    return out


def judged():
    """eval/judged.txt: one line per sheet, `query: relevant numbers`."""
    f = ROOT / "eval/judged.txt"
    seen, rel = [set() for _ in range(100)], [set() for _ in range(100)]
    index = CACHE / "sheets.json"
    sheets = json.loads(index.read_text()) if index.exists() else {}
    for line in f.read_text().split("\n") if f.exists() else []:
        if ":" in line:
            key, numbers = line.split(":", 1)
            sheet = sheets[key.strip()]
            q, ids = sheet["query"], sheet["ids"]
            seen[q].update(ids)
            rel[q].update(ids[int(n)] for n in numbers.split())
    return seen, rel


def block(cat, key, query, ids, q):
    """One query's products in rows of eight, numbered from zero."""
    im = Image.new("RGB", (1200, 30 + 170 * ((len(ids) + 7) // 8)), "white")
    draw = ImageDraw.Draw(im)
    font, big = (ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", s) for s in (11, 18))
    draw.line((0, 0, 1200, 0), fill="black", width=3)
    draw.text((6, 6), f"{key}  {query}", fill="black", font=big)
    for n, i in enumerate(ids):
        x, y = n % 8 * 150, 30 + n // 8 * 170
        thumb = Image.open(D / "img" / cat[i]["img"]).convert("RGB")
        thumb.thumbnail((146, 128))
        im.paste(thumb, (x + 2, y + 2))
        name = cat[i]["name"].replace("Amazon Brand - ", "")
        draw.text((x + 2, y + 132), f"{n}. {name[:22]}\n{name[22:47]}\n{name[47:72]}", fill="black", font=font, spacing=1)
    return im


def make_sheets():
    cat, queries = inputs()
    index = CACHE / "sheets.json"
    sheets = json.loads(index.read_text()) if index.exists() else {}
    seen, _ = judged()
    new = []
    for q, ids in enumerate(pool()):
        ids = sorted(ids - seen[q])
        random.Random(q + len(sheets)).shuffle(ids)
        for start in range(0, len(ids), 48):
            part = ids[start:start + 48]
            key = f"s{len(sheets):03d}"
            sheets[key] = {"query": q, "ids": part}
            new.append((key, block(cat, key, queries[q], part, q)))
    # several queries share one picture, up to about 1,100 pixels high
    pages = []
    for key, im in new:
        if not pages or sum(i.height for _, i in pages[-1]) + im.height > 1100:
            pages.append([])
        pages[-1].append((key, im))
    for page in pages:
        out = Image.new("RGB", (1200, sum(i.height for _, i in page)), "white")
        y = 0
        for _, im in page:
            out.paste(im, (0, y))
            y += im.height
        out.save(CACHE / f"{page[0][0]}.jpg", quality=82)
    index.write_text(json.dumps(sheets))
    print(len(new), "new blocks in", len(pages), "pictures:", " ".join(p[0][0] for p in pages))


def metrics(s, rel, rows):
    disc = 1 / np.log2(np.arange(2, 12))
    p5, ndcg = [], []
    for row, q in zip(top(s[rows]), np.flatnonzero(rows)):
        hit = np.array([i in rel[q] for i in row], float)
        p5.append(hit[:5].mean())
        ideal = disc[:min(len(rel[q]), 10)].sum()
        ndcg.append((hit * disc).sum() / ideal if ideal else 0.0)
    return {"precision@5": np.array(p5), "ndcg@10": np.array(ndcg)}


def photo(cat):
    """Another picture of a catalogue product as the query (int8 encoder, as in the browser)."""
    query = np.load(D / "emb/clip_vision_photo.npy")
    items = [i for i, it in enumerate(cat) if "photo" in it]
    hashes = np.array([dhash(D / "img" / it["img"]) for it in cat])
    same = [set(np.flatnonzero((hashes != hashes[i]).sum(1) <= 3).tolist()) | {i} for i in items]
    out = {n: summary(per_query(query @ quantize(np.load(D / f"emb/{n}.npy")).T, same)) for n in ("clip_vision", "clip_vision_fp32")}
    # both sides full precision: what each image model could do, not what the page loads
    for n, q in (("clip_vision_fp32", "clip_vision_photo_fp32"), ("siglip_vision", "siglip_vision_photo")):
        out[f"both_fp32_{n}"] = summary(per_query(np.load(D / f"emb/{q}.npy") @ quantize(np.load(D / f"emb/{n}.npy")).T, same))
    return out


def report():
    seen, rel = judged()
    steps = [x / 10 for x in range(11)]
    grid = [dict(zip(PARTS, w)) for w in itertools.product(steps, repeat=4) if abs(sum(w) - 1) < 1e-9]
    typed, plain, plain_en, en = (load(n) for n in VARIANTS)
    dev_score = lambda s, w: metrics(fuse(s, w), rel, DEV)["ndcg@10"].mean()
    # page candidates: without SigLIP (lighter) and free choice
    light = max((w for w in grid if not w["siglip"]), key=lambda w: dev_score(typed, w))
    best = max(grid, key=lambda w: dev_score(typed, w))
    # no diacritics: a few settings compared on dev only, all of them judged there
    fixes = [(v, {"bm25_glossary": b, "siglip": 1 - b}) for v in ("plain_en", "en") for b in (.2, .3)]
    fixes = [(v, w) for v, w in fixes] + [("plain", {"bm25_glossary": .3, "siglip": .7}), ("plain", best)]
    scores = {"plain": plain, "plain_en": plain_en, "en": en}
    want = [["typed", light, "all"], ["typed", best, "all"]] + [[v, w, "dev"] for v, w in fixes]
    fix_name, fix = max(fixes, key=lambda f: dev_score(scores[f[0]], f[1]))
    want += [[fix_name, fix, "all"], ["plain", best, "all"]]
    (CACHE / "chosen.json").write_text(json.dumps(want))
    missing = 0
    for v, w, part in want:
        for q, r in enumerate(top(fuse(load(v), w))):
            if part == "all" or DEV[q]:
                missing += len(set(r.tolist()) - seen[q])
    if missing:
        sys.exit(f"{missing} products in a top 10 are not judged yet: run `judge.py sheets`")
    test = ~DEV
    # secondary: the one product each query was written from (and its near-identical pictures)
    cat = json.loads((D / "catalog.json").read_text())
    pick = json.loads((D / "sheets/pick.json").read_text())
    hashes = np.array([dhash(D / "img" / it["img"]) for it in cat])
    exact = [set(np.flatnonzero((hashes != hashes[i]).sum(1) <= 3).tolist()) | {i} for i in pick]
    exact = [exact[q] for q in np.flatnonzero(test)]
    known = {n: summary(per_query(v[test], exact)) for n, v in (
        ("siglip", typed["siglip"]), ("hybrid_without_siglip", fuse(typed, light)), ("hybrid_best", fuse(typed, best)),
        ("no_diacritics", fuse(scores[fix_name], fix)))}
    counts = [len(rel[q]) for q in np.flatnonzero(test)]
    m = {p: metrics(typed[p], rel, test) for p in ("bm25_raw", *PARTS)}
    m["hybrid_without_siglip"] = metrics(fuse(typed, light), rel, test)
    m["hybrid_best"] = metrics(fuse(typed, best), rel, test)
    res = {
        "dev_queries": int(DEV.sum()), "test_queries": int(test.sum()),
        "judged": sum(map(len, seen)), "relevant": sum(map(len, rel)),
        "weights_without_siglip": light, "weights_best": best, "weights_no_diacritics": fix, "no_diacritics_variant": fix_name,
        "dev_ndcg": {"without_siglip": dev_score(typed, light), "best": dev_score(typed, best)},
        "dev_ndcg_no_diacritics": [[v, w, dev_score(scores[v], w)] for v, w in fixes],
        "known_item_test": known, "relevant_per_test_query": {"mean": float(np.mean(counts)), "median": float(np.median(counts)), "none": counts.count(0)},
        "test": {k: summary(v) for k, v in m.items()},
        "best_minus": {k: difference(m["hybrid_best"], v) for k, v in m.items() if k != "hybrid_best"},
        "no_diacritics": {"before": summary(metrics(fuse(plain, best), rel, test)), "after": summary(metrics(fuse(scores[fix_name], fix), rel, test))},
        "no_diacritics_gain": difference(metrics(fuse(scores[fix_name], fix), rel, test), metrics(fuse(plain, best), rel, test)),
    }
    (ROOT / "eval/relevance.json").write_text(json.dumps(res, indent=1))
    cat = inputs()[0]
    res["photo"] = photo(cat)
    (ROOT / "eval/relevance.json").write_text(json.dumps(res, indent=1))
    names = [it["id"] for it in inputs()[0]]
    (ROOT / "eval/judgments.json").write_text(json.dumps(
        {"rule": "eval/judging_rule.md", "judge": "an AI model looking at the image and name, not real users",
         "queries": [{"query": q, "judged": sorted(names[i] for i in seen[k]), "relevant": sorted(names[i] for i in rel[k])}
                     for k, q in enumerate(inputs()[1])]}, ensure_ascii=False, indent=0))
    print(json.dumps(res))


if __name__ == "__main__":
    {"score": score, "sheets": make_sheets, "report": report}[sys.argv[1]]()
