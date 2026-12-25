"""The page and the offline study must judge by the same rules."""
import json, re, shutil, subprocess, sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from fit import fitting  # noqa: E402
from lexical import BM25, translate  # noqa: E402

DOCS = ["grey fabric sofa couch with wood legs", "black leather wallet", "red folding umbrella", "sofa cushion grey"]
QUERY = "ghế sofa vải xám"
SEARCH = (ROOT / "web/lib/search.js").as_uri()


def node(code):
    return json.loads(subprocess.run(["node", "--input-type=module", "-e", code], capture_output=True, text=True, check=True).stdout)


def test_glossary_prefers_longest_match():
    assert translate("ghế sofa da") == ["sofa", "couch", "leather"]


def test_keyword_ranks_the_sofa_first():
    s = BM25(DOCS).scores(translate(QUERY))
    assert max(range(len(DOCS)), key=s.__getitem__) == 0
    assert s[2] == 0


def test_query_without_diacritics_still_finds_the_sofa():
    s = BM25(DOCS).scores(translate("ghe sofa vai xam"))
    assert max(range(len(DOCS)), key=s.__getitem__) == 0


@pytest.mark.skipif(not shutil.which("node"), reason="needs node")
@pytest.mark.parametrize("english", [True, False])
def test_javascript_judges_the_same(english):
    rng = np.random.default_rng(1)
    for shift in (-0.03, 0.0, 0.03):
        image, name, noun = rng.uniform(0, 0.2, 40) + shift, rng.uniform(0.7, 0.9, 40), rng.uniform(0.08, 0.2, 40)
        out = node(f"import {{fitting}} from '{SEARCH}'; const f = (x) => Float32Array.from(x);"
                   f"const r = fitting(f({image.tolist()}), f({name.tolist()}), f({noun.tolist()}), {str(english).lower()});"
                   "console.log(JSON.stringify([[...r.score], [...r.fit], r.has]))")
        score, fit, has = fitting(image, name, noun, english)
        assert out[0] == pytest.approx(score, abs=1e-6) and out[1] == pytest.approx(fit, abs=1e-6) and out[2] == bool(has)


@pytest.mark.skipif(not shutil.which("node"), reason="needs node")
def test_products_left_out_do_not_count():
    # the only product that fits is one the shop hides
    out = node(f"import {{fitting}} from '{SEARCH}'; const f = (x) => Float32Array.from(x);"
               "const a = [f([0.3, 0, 0, 0]), f([0.8, 0.8, 0.8, 0.8]), f([0.1, 0.1, 0.1, 0.1])];"
               "console.log(JSON.stringify([fitting(...a).fit.map((x) => x > 0)[0], fitting(...a, true, new Set([0])).has]))")
    assert out == [1, False]


@pytest.mark.skipif(not shutil.which("node"), reason="needs node")
def test_vietnamese_is_noticed():
    words = ["quần jean", "giày", "ghế sofa", "jeans", "rosé wine", "a café table"]
    out = node(f"import {{fromEnglish}} from '{SEARCH}'; console.log(JSON.stringify({json.dumps(words)}.map(fromEnglish)))")
    assert out == [False, False, False, True, True, True]


def test_every_question_marked_as_sold_names_a_product():
    items = json.loads((ROOT / "web/data/catalog.json").read_text())
    names = [x[1] for i, x in enumerate(items["items"]) if i not in set(items["hidden"])]
    rows = [r.split("\t") for r in (ROOT / "eval/short_queries.tsv").read_text().strip().split("\n")[1:]]
    assert len({r[0] for r in rows}) == len(rows)
    for query, _, in_shop, pattern, part in rows:
        assert part in ("choose", "final")
        assert (in_shop == "yes") == any(pattern and re.search(pattern, n, re.I) for n in names), query


@pytest.mark.skipif(not shutil.which("node"), reason="needs node")
def test_diverse_shelf_drops_the_twin():
    # items 0 and 1 are identical; with diversity the second pick is the different item 2
    code = f"""import {{diverse}} from '{(ROOT / "web/lib/search.js").as_uri()}';
    const rows = new Float32Array([1, 0, 1, 0, 0, 1]), score = new Float32Array([1, 0.99, 0.8]);
    console.log(JSON.stringify([diverse(rows, 2, score, 2, 1), diverse(rows, 2, score, 2, 0.5)]));"""
    out = subprocess.run(["node", "--input-type=module", "-e", code], capture_output=True, text=True, check=True)
    assert json.loads(out.stdout) == [[0, 1], [0, 2]]
