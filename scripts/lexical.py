"""BM25 and the Vietnamese-to-English glossary, for the study of Vietnamese sentences. The page does not use them."""
import collections, json, math, re, unicodedata
from pathlib import Path

GLOSSARY = json.loads((Path(__file__).parent.parent / "eval/glossary.json").read_text())
WORD = re.compile(r"[^\W_]+")


def words(s):
    return WORD.findall(s.lower())


def fold(s):
    """Drop Vietnamese diacritics."""
    return "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn").replace("đ", "d").replace("Đ", "D")


FOLDED = {}
for _key, _value in GLOSSARY.items():
    FOLDED[fold(_key)] = f"{FOLDED[fold(_key)]} {_value}" if fold(_key) in FOLDED else _value


def translate(query):
    """Longest-match glossary lookup; other words pass through. A query typed without diacritics
    is matched against the glossary without them (colliding entries are all kept)."""
    table = FOLDED if fold(query) == query else GLOSSARY
    w, out, i = words(query), [], 0
    while i < len(w):
        for n in (3, 2, 1):
            key = " ".join(w[i:i + n])
            if len(w[i:i + n]) == n and key in table:
                out += table[key].split()
                i += n
                break
        else:
            out.append(w[i])
            i += 1
    return out


class BM25:
    def __init__(self, docs, k1=1.2, b=0.75):
        self.n = len(docs)
        lens = [0] * self.n
        self.post = collections.defaultdict(list)
        for d, text in enumerate(docs):
            tf = collections.Counter(words(text))
            lens[d] = sum(tf.values())
            for t, f in tf.items():
                self.post[t].append((d, f))
        avg = sum(lens) / self.n
        self.norm = [k1 * (1 - b + b * x / avg) for x in lens]
        self.k1 = k1

    def scores(self, terms):
        out = [0.0] * self.n
        for t in set(terms):
            post = self.post.get(t, [])
            idf = math.log(1 + (self.n - len(post) + 0.5) / (len(post) + 0.5))
            for d, f in post:
                out[d] += idf * f * (self.k1 + 1) / (f + self.norm[d])
        return out
