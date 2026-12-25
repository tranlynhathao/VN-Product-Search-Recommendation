// Ranking rules shared with scripts/fit.py.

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

// Chosen on the 248 "choose" questions of eval/short_queries.tsv.
export const NAME = 0.5, FIT_NAME = 0.5, FITS = 0.015, FITS_VI = -0.027;

/** False for a sentence with Vietnamese letters; é alone is left to café and rosé. */
export const fromEnglish = (s) => !/[ăâđêôơưàáãèìíòóõùúýạ-ỹ]/i.test(s.normalize("NFC"));

/**
 * image, name: how well the question matches each picture and each name. noun: how well the best other product name matches the picture.
 * A product fits when the question describes its picture better than that name does, with help from its own name. The shop has the thing when any product fits.
 */
export function fitting(image, name, noun, english = true, skip = new Set()) {
  const score = image.map((x, i) => x + NAME * name[i]), fit = image.map((x, i) => x - noun[i] + FIT_NAME * (name[i] - 0.8));
  return { score, fit, has: fit.some((x, i) => !skip.has(i) && x >= (english ? FITS : FITS_VI)) };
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
