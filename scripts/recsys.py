"""Offline recommendation study on Amazon Reviews 2023 (research use only, never shipped).

Time split: models are fitted on everything before a cut, hyper-parameters are chosen on the
validation window, and the test window is scored once. Runs on a plain CPU.

    python recsys.py --data DIR --out results.json
"""
import argparse, json, time, urllib.request
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F

HF = "https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/2b6d039ed471f2ba5fd2acb718bf33b0a7e5598e/"
ENCODER = "intfloat/multilingual-e5-small"
REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
K, HIST, DAY = 10, 20, 86_400_000


def fetch(d, name, url):
    p = d / name
    if not p.exists():
        urllib.request.urlretrieve(HF + url, p)
    return p


def load(d):
    rows = [l.rstrip("\n").split(",") for l in open(fetch(d, "vg.csv", "benchmark/5core/rating_only/Video_Games.csv"))][1:]
    users, items = {}, {}
    u = np.array([users.setdefault(r[0], len(users)) for r in rows])
    i = np.array([items.setdefault(r[1], len(items)) for r in rows])
    t = np.array([int(r[3]) for r in rows])
    order = np.argsort(t, kind="stable")
    title = [""] * len(items)
    for line in open(fetch(d, "meta.jsonl", "raw/meta_categories/meta_Video_Games.jsonl")):
        x = json.loads(line)
        k = items.get(x.get("parent_asin"))
        if k is not None:
            title[k] = f"{x.get('title') or ''}. {' '.join(x.get('categories') or [])}"
    return u[order], i[order], t[order], title, len(users), len(items)


def embed(d, title):
    p = d / "item_text.npy"
    if p.exists():
        return np.load(p)
    from transformers import AutoModel, AutoTokenizer
    tok, net = AutoTokenizer.from_pretrained(ENCODER, revision=REVISION), AutoModel.from_pretrained(ENCODER, revision=REVISION).eval()
    order = np.argsort([len(s) for s in title])
    out = np.zeros((len(title), net.config.hidden_size), np.float32)
    with torch.no_grad():
        for s in range(0, len(order), 64):
            idx = order[s:s + 64]
            b = tok(["passage: " + title[j] for j in idx], padding=True, truncation=True, max_length=48, return_tensors="pt")
            h, m = net(**b).last_hidden_state, b["attention_mask"][..., None]
            out[idx] = F.normalize((h * m).sum(1) / m.sum(1), dim=1).numpy()
    np.save(p, out)
    return out


class Split:
    """Everything known before `start`, and what each returning user did in [start, end)."""

    def __init__(self, u, i, t, nu, ni, start, end):
        past, window = t < start, (t >= start) & (t < end)
        self.u, self.i, self.t, self.start, self.ni, self.nu = u[past], i[past], t[past], start, ni, nu
        self.history = [[] for _ in range(nu)]
        for a, b in zip(self.u, self.i):
            self.history[a].append(b)
        truth = {}
        for a, b in zip(u[window], i[window]):
            if self.history[a] and b not in self.history[a]:
                truth.setdefault(a, set()).add(b)
        self.users = np.array(sorted(truth))
        self.truth = [truth[a] for a in self.users]
        self.count = np.bincount(self.i, minlength=ni)
        live = np.zeros(ni, bool)
        live[i[t < end]] = True  # items listed by the end of the window
        self.live, self.new = live, live & (self.count == 0)

    def recent(self, users, n=HIST):
        """(users x n) item ids, newest last, padded with ni."""
        out = np.full((len(users), n), self.ni)
        for r, a in enumerate(users):
            h = self.history[a][-n:]
            out[r, n - len(h):] = h
        return out


def rank(split, score_fn, pool=None):
    """Top-K per test user; seen and not-yet-listed items are removed."""
    pool = split.live if pool is None else pool
    top = []
    for s in range(0, len(split.users), 512):
        users = split.users[s:s + 512]
        sc = np.array(score_fn(users), np.float32)
        sc[:, ~pool] = -np.inf
        for r, a in enumerate(users):
            sc[r, split.history[a]] = -np.inf
        part = np.argpartition(-sc, K, axis=1)[:, :K]
        o = np.argsort(-np.take_along_axis(sc, part, 1), axis=1)
        top.append(np.take_along_axis(part, o, 1))
    return np.vstack(top)


def metrics(split, top, which="all"):
    keep = {"all": split.live, "warm": split.count > 0, "new": split.new}[which]
    rec, ndcg = [], []
    disc = 1 / np.log2(np.arange(2, K + 2))
    for row, truth in zip(top, split.truth):
        t = {x for x in truth if keep[x]}
        if t:
            hit = np.array([x in t for x in row], float)
            rec.append(hit.sum() / min(len(t), K))
            ndcg.append((hit * disc).sum() / disc[:min(len(t), K)].sum())
    rng = np.random.default_rng(0)
    out = {"users": len(rec)}
    for name, v in (("recall", np.array(rec)), ("ndcg", np.array(ndcg))):
        boot = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(1000)]
        out[name] = [round(float(x), 5) for x in (v.mean(), *np.percentile(boot, [2.5, 97.5]))]
    return out


# ---- models: each fit returns score_fn(users) -> (len(users), ni) ----

def popular(sp_, days):
    c = np.bincount(sp_.i[sp_.t >= sp_.start - days * DAY], minlength=sp_.ni).astype(np.float32)
    return lambda users: np.tile(c, (len(users), 1))


def item_knn(s, neighbours, decay):
    x = sp.csr_matrix((np.ones(len(s.i)), (s.u, s.i)), (s.nu, s.ni))
    norm = np.sqrt(np.asarray(x.sum(0)).ravel()) + 1e-9
    sim = (sp.diags(1 / norm) @ (x.T @ x) @ sp.diags(1 / norm)).tocsr()
    sim.setdiag(0)
    sim.eliminate_zeros()
    for r in range(s.ni):
        v = sim.data[sim.indptr[r]:sim.indptr[r + 1]]
        if len(v) > neighbours:
            v[v < np.partition(v, -neighbours)[-neighbours]] = 0

    def score(users):
        h = s.recent(users)
        w = decay ** np.arange(h.shape[1])[::-1]
        r, c = np.nonzero(h < s.ni)
        q = sp.csr_matrix((w[c], (r, h[r, c])), (len(users), s.ni))
        return (q @ sim).toarray()

    return score


def als(s, dim, alpha, reg=0.05, sweeps=8):
    x = sp.csr_matrix((np.ones(len(s.i)), (s.u, s.i)), (s.nu, s.ni), dtype=np.float64)
    rng = np.random.default_rng(0)
    p, q = rng.normal(0, 0.05, (s.nu, dim)), rng.normal(0, 0.05, (s.ni, dim))

    def solve(m, other, target):
        gram = other.T @ other + reg * np.eye(dim)
        for r in range(m.shape[0]):
            idx = m.indices[m.indptr[r]:m.indptr[r + 1]]
            if len(idx):
                v = other[idx]
                target[r] = np.linalg.solve(gram + alpha * v.T @ v, (1 + alpha) * v.sum(0))
            else:
                target[r] = 0

    xt = x.T.tocsr()
    for _ in range(sweeps):
        solve(x, q, p)
        solve(xt, p, q)
    return lambda users: p[users] @ q.T


def content(s, emb, decay):
    pad = np.vstack([emb, np.zeros(emb.shape[1], np.float32)])

    def score(users):
        h = s.recent(users)
        w = (decay ** np.arange(h.shape[1])[::-1]).astype(np.float32)
        return np.einsum("bnd,n->bd", pad[h], w) @ emb.T

    return score


def sequences(s, n):
    """One (input, target) pair of length n per user with at least two past items."""
    seq = [h[-(n + 1):] for h in s.history if len(h) > 1]
    out = np.full((len(seq), n + 1), s.ni)
    for r, h in enumerate(seq):
        out[r, n + 1 - len(h):] = h
    return torch.tensor(out[:, :-1]), torch.tensor(out[:, 1:])


class Seq(torch.nn.Module):
    """SASRec (ids) or a two-tower model whose item tower only sees text, so it scores unseen items."""

    def __init__(self, ni, dim, text=None):
        super().__init__()
        self.ni = ni
        if text is None:
            self.table = torch.nn.Embedding(ni + 1, dim, padding_idx=ni)
            torch.nn.init.normal_(self.table.weight, 0, 0.02)
            self.text = None
        else:
            self.text = torch.tensor(np.vstack([text, np.zeros(text.shape[1], np.float32)]))
            self.proj = torch.nn.Sequential(torch.nn.Linear(text.shape[1], 2 * dim), torch.nn.GELU(), torch.nn.Linear(2 * dim, dim))
        self.pos = torch.nn.Parameter(torch.randn(HIST, dim) * 0.02)
        layer = torch.nn.TransformerEncoderLayer(dim, 2, 2 * dim, 0.3, "gelu", batch_first=True, norm_first=True)
        self.enc = torch.nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)

    def items(self, idx):
        v = self.table(idx) if self.text is None else F.normalize(self.proj(self.text[idx]), dim=-1) * 8
        return v

    def forward(self, x):
        mask = torch.triu(torch.ones(x.shape[1], x.shape[1], dtype=torch.bool), 1)
        h = self.items(x) * (x != self.ni)[..., None] + self.pos[-x.shape[1]:]
        return self.enc(h, mask=mask)


def neural(s, dim, epochs, text=None, negatives=512):
    torch.manual_seed(0)
    net = Seq(s.ni, dim, text)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=0.01)
    x, y = sequences(s, HIST)
    seen = torch.tensor(np.flatnonzero(s.count))
    for ep in range(epochs):
        net.train()
        total, n = 0.0, 0
        for b in torch.randperm(len(x)).split(256):
            h, t = net(x[b]), y[b]
            mask = t != s.ni
            h, t = h[mask], t[mask]
            neg = seen[torch.randint(len(seen), (negatives,))]
            pos = (h * net.items(t)).sum(-1, keepdim=True)
            logits = torch.cat([pos, h @ net.items(neg).T], 1)
            loss = F.cross_entropy(logits, torch.zeros(len(h), dtype=torch.long))
            opt.zero_grad()
            loss.backward()
            opt.step()
            total, n = total + loss.item(), n + 1
        print(f"  epoch {ep + 1}/{epochs} loss {total / n:.3f}", flush=True)
    net.eval()
    with torch.no_grad():
        table = torch.cat([net.items(c) for c in torch.arange(s.ni).split(4096)])
        if net.text is None:
            table[torch.tensor(s.count == 0)] = 0

    @torch.no_grad()
    def score(users):
        return (net(torch.tensor(s.recent(users)))[:, -1] @ table.T).numpy()

    return score


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--data", type=Path, required=True)
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--epochs", type=int, default=15)
    args = a.parse_args()
    u, i, t, title, nu, ni = load(args.data)
    emb = embed(args.data, title)
    t1, t2 = np.quantile(t, [0.8, 0.9])
    val = Split(u, i, t, nu, ni, t1, t2)
    grid = {
        "popular": (popular, [{"days": d} for d in (30, 180, 3650)]),
        "item_knn": (item_knn, [{"neighbours": k, "decay": d} for k in (50, 200) for d in (0.8, 1.0)]),
        "als": (als, [{"dim": k, "alpha": al} for k in (32, 64) for al in (5, 40)]),
        "content": (lambda s, **kw: content(s, emb, **kw), [{"decay": d} for d in (0.5, 0.8, 1.0)]),
        "sasrec": (neural, [{"dim": 64, "epochs": args.epochs}]),
        "two_tower": (lambda s, **kw: neural(s, text=emb, **kw), [{"dim": 64, "epochs": args.epochs}]),
    }
    res = {"data": {"users": nu, "items": ni, "interactions": len(t), "cuts_ms": [int(t1), int(t2)]}, "val": {}, "test": {}}
    best = {}
    for name, (fit, params) in grid.items():
        for p in params:
            t0 = time.time()
            m = metrics(val, rank(val, fit(val, **p)))
            print(name, p, m["ndcg"][0], f"{time.time() - t0:.0f}s", flush=True)
            if name not in best or m["ndcg"][0] > best[name][0]:
                best[name] = (m["ndcg"][0], p)
        res["val"][name] = {"params": best[name][1], "ndcg": best[name][0]}
    test = Split(u, i, t, nu, ni, t2, t[-1] + 1)
    res["data"].update(test_users=len(test.users), new_items=int(test.new.sum()))
    for name, (fit, _) in grid.items():
        score = fit(test, **best[name][1])
        top = rank(test, score)
        res["test"][name] = {w: metrics(test, top, w) for w in ("all", "warm", "new")}
        # new items only compete with each other: what a "new arrivals" shelf needs
        res["test"][name]["new_shelf"] = metrics(test, rank(test, score, test.new), "new")
        print(name, json.dumps(res["test"][name]), flush=True)
        args.out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
