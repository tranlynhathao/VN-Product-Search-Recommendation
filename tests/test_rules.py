"""The page and the offline study must rank by the same rules."""
import json, shutil, subprocess, sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from lexical import BM25, translate  # noqa: E402

DOCS = ["grey fabric sofa couch with wood legs", "black leather wallet", "red folding umbrella", "sofa cushion grey"]
QUERY = "ghế sofa vải xám"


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
@pytest.mark.parametrize("query", [QUERY, "ghe sofa da mau den"])
def test_javascript_gives_the_same_scores(query):
    code = f"""import {{bm25, translate}} from '{(ROOT / "web/lib/search.js").as_uri()}';
    import fs from 'node:fs';
    const g = JSON.parse(fs.readFileSync({json.dumps(str(ROOT / "web/lib/glossary.json"))}));
    console.log(JSON.stringify(Array.from(bm25({json.dumps(DOCS)})(translate({json.dumps(query)}, g)))));"""
    out = subprocess.run(["node", "--input-type=module", "-e", code], capture_output=True, text=True, check=True)
    assert json.loads(out.stdout) == pytest.approx(BM25(DOCS).scores(translate(query)), rel=1e-5)


@pytest.mark.skipif(not shutil.which("node"), reason="needs node")
def test_diverse_shelf_drops_the_twin():
    # items 0 and 1 are identical; with diversity the second pick is the different item 2
    code = f"""import {{diverse}} from '{(ROOT / "web/lib/search.js").as_uri()}';
    const rows = new Float32Array([1, 0, 1, 0, 0, 1]), score = new Float32Array([1, 0.99, 0.8]);
    console.log(JSON.stringify([diverse(rows, 2, score, 2, 1), diverse(rows, 2, score, 2, 0.5)]));"""
    out = subprocess.run(["node", "--input-type=module", "-e", code], capture_output=True, text=True, check=True)
    assert json.loads(out.stdout) == [[0, 1], [0, 2]]
