import assert from "node:assert/strict";
import { test } from "node:test";
import { between, rings, shelves } from "../web/lib/wall.js";

const cells = (flat) => Array.from({ length: flat.length / 4 }, (_, i) => flat.slice(4 * i, 4 * i + 4));
const clear = (p, q) => Math.abs(p[0] - q[0]) >= (p[2] + q[2]) / 2 - 0.02 || Math.abs(p[1] - q[1]) >= (p[3] + q[3]) / 2 - 0.02;

test("no two products share a place, whatever the shape of the window", () => {
  for (const [w, h, ratio] of [[374, 288, 2.2], [240, 200, 0.8], [200, 200, 1]]) {
    const all = cells(rings(900, w, h, ratio));
    assert.equal(all.length, 900);
    for (let i = 0; i < all.length; i += 1) for (let j = i + 1; j < all.length; j += 1) assert.ok(clear(all[i], all[j]), `${i} and ${j} at ${w}x${h}`);
  }
});

test("the best stands largest in the middle, and what follows is never larger than what came a ring before", () => {
  const all = cells(rings(12000, 374, 288, 2.2)), area = ([, , w, h]) => w * h;
  assert.deepEqual([...all[0]], [0, 0, 374, 288]);
  assert.ok(area(all[1]) < area(all[0]) && area(all[60]) < area(all[1]) && area(all[2000]) < area(all[60]));
  const right = Math.max(...all.map(([x, , w]) => x + w / 2)), low = Math.max(...all.map(([, y, , h]) => y + h / 2));
  assert.ok(Math.abs(right / low - 2.2) < 0.1, `the wall is ${right / low} wide`);
});

test("a product starts and ends exactly at its places and goes around the middle", () => {
  const a = [100, 0, 20, 20], b = [-100, 1, 40, 40];
  between(a, b, 0).forEach((v, i) => assert.ok(Math.abs(v - a[i]) < 1e-9));
  between(a, b, 1).forEach((v, i) => assert.ok(Math.abs(v - b[i]) < 1e-9));
  const [x, y] = between(a, b, 0.5);
  assert.ok(Math.hypot(x, y) > 99);
  assert.deepEqual(between([0, 0, 1, 1], [0, 0, 2, 2], 1), [0, 0, 2, 2]);
});

test("the shelves hold everything, one square each", () => {
  const all = cells(shelves(1000, 2));
  assert.equal(new Set(all.map(([x, y]) => `${x},${y}`)).size, 1000);
});
