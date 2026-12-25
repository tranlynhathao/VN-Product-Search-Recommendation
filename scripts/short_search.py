"""Does the page find what the shop has, and does it say so when the shop has not got it?

eval/short_queries.tsv holds 369 short questions, each with a word pattern for the names of the right products, or "no"
when the shop sells no such thing. The 248 `choose` questions set the rule and the numbers in web/lib/search.js. The 121
`final` ones were labelled by searching all product names, before any model saw them, and scored once with the rule
already fixed: they are the result to quote.
A result counts as right when its name matches the pattern. The 100 long sentences of eval/queries_en.txt each describe
one product; there a result counts when it is that product or a near-identical picture of it.
    DATA_DIR=... python scripts/short_search.py
"""
import csv, json, re
from pathlib import Path

import numpy as np

from fit import FIT_NAME, FITS, FITS_VI, NAME, fitting
from models import D, Text
from search_eval import dhash, quantize

ROOT = Path(__file__).parent.parent


def hidden(cat):
    """Fabric samples and pictures that show a notice instead of a product."""
    notice = set(json.loads((ROOT / "eval/not_products.json").read_text()))
    return np.array([bool(re.search(r"swatch|fabric sample|colou?r sample", it["name"], re.I)) or it["id"] in notice for it in cat])


def nouns():
    """Names of kinds of product: the leaves of Google's product taxonomy (not redistributed here)."""
    lines = (D / "judge/google_product_taxonomy.txt").read_text().splitlines()
    return sorted({x.strip().split(" > ")[-1] for x in lines if x.strip() and x[0] != "#"})


def vectors(sets):
    path = D / "judge/short_vectors.npz"
    if not path.exists():
        siglip, e5 = Text("siglip_text"), Text("e5")
        out = {f"sig_{k}": siglip(v) for k, v in sets.items()} | {f"e5_{k}": e5(["query: " + q for q in v]) for k, v in sets.items()}
        np.savez(path, nouns=siglip(nouns()), **out)
    return np.load(path)


def share(x):
    """Part of the questions, with a 95% interval: Wilson for yes or no, bootstrap for a mean of parts."""
    x = np.asarray(x, float)
    p, n, z = x.mean(), len(x), 1.96
    if set(np.unique(x)) <= {0.0, 1.0}:
        middle, half = (p + z * z / 2 / n) / (1 + z * z / n), z * np.sqrt(p * (1 - p) / n + z * z / 4 / n / n) / (1 + z * z / n)
        low, high = middle - half, middle + half
    else:
        low, high = np.percentile(x[np.random.default_rng(0).integers(0, n, (4000, n))].mean(1), [2.5, 97.5])
    return [round(float(v), 3) for v in (p, low, high)]


def main():
    cat = json.loads((D / "catalog.json").read_text())
    keep = ~hidden(cat)
    rows = list(csv.DictReader(open(ROOT / "eval/short_queries.tsv"), delimiter="\t", quoting=csv.QUOTE_NONE))
    lines = lambda name: (ROOT / "eval" / name).read_text().strip().split("\n")
    v = vectors({"short_en": [r["query"] for r in rows], "short_vi": [r["vietnamese"] for r in rows],
                 "long_en": lines("queries_en.txt"), "long_vi": lines("queries.txt")})
    image, name = quantize(np.load(D / "emb/siglip_vision.npy")), quantize(np.load(D / "emb/e5.npy"))
    stored = np.round((image @ v["nouns"].astype(np.float32).T).max(1) * 32767).astype("<i2")
    stored.tofile(ROOT / "web/data/noun.bin")
    image, name, noun = image[keep], name[keep], stored[keep] / 32767
    has, part = np.array([r["in_shop"] == "yes" for r in rows]), np.array([r["part"] for r in rows])
    names = [it["name"] for it, k in zip(cat, keep) if k]
    right = np.array([[bool(re.search(r["name_pattern"], n, re.I)) for n in names] if h else [False] * len(names) for r, h in zip(rows, has)])
    hashes = np.array([dhash(D / "img" / it["img"]) for it in cat])
    target = np.array([((hashes != hashes[i]).sum(1) <= 3)[keep] for i in json.loads((D / "sheets/pick.json").read_text())])
    long_test = np.arange(100) % 3 != 0
    report = {"products": int(keep.sum()), "left_out": int((~keep).sum()), "names_compared": len(v["nouns"]),
              "questions": {p: {"in_shop": int((has & (part == p)).sum()), "not_in_shop": int((~has & (part == p)).sum())} for p in ("choose", "final")},
              "numbers": {"NAME": NAME, "FIT_NAME": FIT_NAME, "FITS": FITS, "FITS_VI": FITS_VI}, "verdicts": {}}
    for lang in ("en", "vi"):
        (score, fit, says), (long_score, _, long_says) = (
            fitting(v[f"sig_{k}_{lang}"] @ image.T, v[f"e5_{k}_{lang}"] @ name.T, noun, lang == "en") for k in ("short", "long"))
        order, long_order = (np.argsort(-x, 1, kind="stable")[:, :10] for x in (score, long_score))
        if lang == "en":        # the page puts the products that fit before the rest
            order = np.argsort(-(score + 10 * (fit >= FITS)), 1, kind="stable")[:, :10]
        report["verdicts"][lang] = {r["query"]: bool(s) for r, s in zip(rows, says)}
        for p in ("choose", "final"):
            yes, no = np.flatnonzero(has & (part == p)), np.flatnonzero(~has & (part == p))
            found = [right[i][order[i]][: min(10, right[i].sum())].mean() for i in yes]
            report.setdefault(lang, {})[p] = {
                "first_result_right": share([right[i][order[i][0]] for i in yes]),
                "right_kind_in_first_10": share(found),
                "says_it_has_it_when_it_has": share(says[yes]), "says_it_has_not_when_it_has_not": share(~says[no]),
                "missed": [rows[i]["query"] for i in yes if not says[i]], "wrongly_claimed": [rows[i]["query"] for i in no if says[i]],
            }
            if lang == "en":
                shown = [(i, fit[i] >= FITS) for i in yes if says[i]]
                report[lang][p] |= {"kept_in_colour_and_right": share([right[i][m].mean() for i, m in shown if m.any()]), "median_kept_in_colour": float(np.median([m.sum() for _, m in shown]))}
        report[lang]["long"] = {"questions": int(long_test.sum()), "target_in_first_10": share([target[q][long_order[q]].any() for q in np.flatnonzero(long_test)]),
                                "says_it_has_it": share(long_says[long_test])}
    (ROOT / "eval/short_search.json").write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n")
    page = {"products": report["products"], "questions": report["questions"]["final"]} | {k: report[k]["final"] | {"long": report[k]["long"]["target_in_first_10"]} for k in ("en", "vi")}
    for k in ("en", "vi"):
        page[k] = {a: b for a, b in page[k].items() if a not in ("missed", "wrongly_claimed")}
    (ROOT / "web/data/measured.json").write_text(json.dumps(page, indent=1) + "\n")
    print(json.dumps({k: x for k, x in report.items() if k != "verdicts"}))


if __name__ == "__main__":
    main()
