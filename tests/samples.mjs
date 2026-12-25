// The sample sentences and photos must answer without any model.
//   node tests/samples.mjs           no request leaves the local server
//   node tests/samples.mjs --live    also: same top 10, same order, as running the models (downloads about 640 MB)
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { chromium, clickSamples, serve, WEB } from "./page.mjs";

const sha = (x) => createHash("sha256").update(x).digest("hex");
const saved = JSON.parse(readFileSync(join(WEB, "data/examples.json"), "utf8"));
const app = readFileSync(join(WEB, "app.js"), "utf8");
for (const m of Object.values(saved.models)) assert.ok(app.includes(`["${m.repo}", "${m.revision}"]`), `stale vectors: ${m.repo}`);
for (const q of saved.queries) assert.equal(sha(q.query), q.sha256);
for (const p of saved.photos) assert.equal(sha(readFileSync(join(WEB, "data/photos", p.file))), p.sha256);

const { server, base } = await serve();
const browser = await chromium.launch({ args: process.env.CHROME_ARGS?.split(" ") ?? [] }); // without a graphics card by default
const page = await browser.newPage();
const outside = [], errors = [];
await page.route("**/*", (route) => {
  const url = route.request().url();
  if (url.startsWith(base) && !url.includes(".onnx")) return route.continue();
  outside.push(url);
  return route.abort();
});
page.on("pageerror", (e) => errors.push(e.message));
page.on("console", (m) => m.type() === "error" && errors.push(m.text()));
const stored = await clickSamples(page, base);
assert.deepEqual(outside, [], "a sample asked for something outside the page");
assert.deepEqual(errors, []);
assert.equal(Object.keys(stored).length, saved.queries.length + saved.photos.length);
for (const [key, v] of Object.entries(stored)) {
  if (key === "jeans") assert.deepEqual([v.has, v.cards, v.sign], [false, 0, "jeans"], "the shop sells no jeans and has to say so");
  else if (key.endsWith(".jpg")) assert.equal(v.cards, 30, key);
  else assert.deepEqual([v.has, v.cards, v.sign], [true, Math.min(30, v.fits), undefined], key);
}
console.log(`${Object.keys(stored).length} samples answered, ${outside.length} requests outside the page`);

// a click on a product shows it, with twelve different products like it; the results stay as they were
const shelf = await page.locator("#list .card").count();
await page.locator("#list .card").nth(3).click();
await page.waitForFunction(() => window.lastView);
const looked = await page.evaluate(() => ({ ...window.lastView, first: document.querySelector("#detail .big").getAttribute("src"), cards: document.querySelectorAll("#list .card").length, similar: document.querySelectorAll("#detail .similar button").length, seen: document.querySelectorAll("#recs li").length }));
assert.equal(looked.first, `data/img/${looked.item}.webp`);
assert.equal(new Set([looked.item, ...looked.next]).size, 13);
assert.deepEqual([looked.cards, looked.similar, looked.seen], [shelf, 12, 1]);
assert.deepEqual(outside, []);
assert.deepEqual(errors, []);
const phone = await browser.newPage({ viewport: { width: 390, height: 844 } });
await phone.goto(base);
await phone.waitForSelector("#list .card");
assert.equal(await phone.evaluate(() => document.documentElement.scrollWidth), 390);
await phone.close();
console.log("a product opens beside the results; no sideways scroll on a phone");

// an edited sample is a new sentence: it has to go to the model
await page.fill("#q", saved.queries[0].query + " x");
await page.click("#ask button");
await page.waitForTimeout(1500);
assert.ok(outside.length > 0, "an edited sample did not ask for the model");
console.log("edited sample asks for:", new URL(outside[0]).host);

if (process.argv.includes("--live")) {
  const real = await clickSamples(await browser.newPage(), `${base}/?live`);
  for (const [key, v] of Object.entries(stored)) {
    assert.deepEqual(v.found.slice(0, 10), real[key].found.slice(0, 10), key);
    console.log("same top 10:", key);
  }
}
await browser.close();
server.close();
