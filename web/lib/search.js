// Ranking rules shared with scripts/lexical.py and scripts/search_eval.py.
export const words = (s) => s.toLowerCase().match(/[\p{L}\p{N}]+/gu) ?? [];

export const fold = (s) => s.normalize("NFD").replace(/\p{Mn}/gu, "").replace(/đ/g, "d").replace(/Đ/g, "D");

export function translate(query, glossary) {
  let table = glossary;
  if (fold(query) === query.normalize("NFD")) {
    table = {};
    for (const [key, value] of Object.entries(glossary)) {
      const k = fold(key);
      table[k] = Object.hasOwn(table, k) ? `${table[k]} ${value}` : value;
    }
  }
  const w = words(query.normalize("NFC")), out = [];
  for (let i = 0; i < w.length;) {
    let n = 3;
    while (n && !(i + n <= w.length && Object.hasOwn(table, w.slice(i, i + n).join(" ")))) n--;
    if (n) out.push(...table[w.slice(i, i + n).join(" ")].split(" "));
    else out.push(w[i]);
    i += n || 1;
  }
  return out;
}

export function bm25(docs, k1 = 1.2, b = 0.75) {
  const post = new Map(), len = new Float32Array(docs.length);
  docs.forEach((text, d) => {
    const tf = new Map();
    for (const t of words(text)) tf.set(t, (tf.get(t) ?? 0) + 1), len[d]++;
    for (const [t, f] of tf) (post.get(t) ?? post.set(t, []).get(t)).push(d, f);
  });
  const avg = len.reduce((a, x) => a + x, 0) / docs.length;
  return (terms) => {
    const out = new Float32Array(docs.length);
    for (const t of new Set(terms)) {
      const p = post.get(t) ?? [], n = p.length / 2;
      const idf = Math.log(1 + (docs.length - n + 0.5) / (n + 0.5));
      for (let j = 0; j < p.length; j += 2)
        out[p[j]] += (idf * p[j + 1] * (k1 + 1)) / (p[j + 1] + k1 * (1 - b + (b * len[p[j]]) / avg));
    }
    return out;
  };
}

/** int8 rows scaled to unit length, as Float32. */
export function unitRows(int8, dim) {
  const out = new Float32Array(int8.length);
  for (let r = 0; r < int8.length; r += dim) {
    let s = 0;
    for (let j = 0; j < dim; j++) s += int8[r + j] ** 2;
    const k = 1 / (Math.sqrt(s) || 1);
    for (let j = 0; j < dim; j++) out[r + j] = int8[r + j] * k;
  }
  return out;
}

export function dot(rows, q) {
  const dim = q.length, out = new Float32Array(rows.length / dim);
  for (let i = 0; i < out.length; i++) {
    let s = 0;
    for (let j = 0, o = i * dim; j < dim; j++) s += rows[o + j] * q[j];
    out[i] = s;
  }
  return out;
}

export function standard(s) {
  const mean = s.reduce((a, x) => a + x, 0) / s.length;
  const sd = Math.sqrt(s.reduce((a, x) => a + (x - mean) ** 2, 0) / s.length);
  return s.map((x) => (x - mean) / (sd + 1e-9));
}

export const top = (s, k, skip = new Set()) =>
  Array.from(s.keys()).filter((i) => !skip.has(i)).sort((a, b) => s[b] - s[a]).slice(0, k);

/** Maximal marginal relevance: re-pick k of the 50 best so that the shelf is not one item twelve times. */
export function diverse(rows, dim, score, k, lambda, skip = new Set()) {
  const pool = top(score, 50, skip), picked = [], near = new Float32Array(pool.length).fill(-1);
  const hi = score[pool[0]], lo = score[pool.at(-1)];
  const sim = pool.map((a) => pool.map((b) => { let s = 0; for (let j = 0; j < dim; j++) s += rows[a * dim + j] * rows[b * dim + j]; return s; }));
  const off = sim.flatMap((r, a) => r.filter((_, b) => a !== b));
  const low = Math.min(...off), span = Math.max(...off) - low || 1;
  while (picked.length < k && picked.length < pool.length) {
    let best = -1, value = -Infinity;
    for (let c = 0; c < pool.length; c++) {
      if (picked.includes(pool[c])) continue;
      const v = lambda * ((score[pool[c]] - lo) / (hi - lo || 1)) - (1 - lambda) * (picked.length ? near[c] : 0);
      if (v > value) (value = v), (best = c);
    }
    picked.push(pool[best]);
    for (let c = 0; c < pool.length; c++) near[c] = Math.max(near[c], (sim[best][c] - low) / span);
  }
  return picked;
}
