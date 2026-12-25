// Type every short question into the page and compare its verdict with the study in eval/short_search.json.
//   node tests/live.mjs [URL]        downloads the text models once, about 450 MB
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { ask, chromium, serve } from "./page.mjs";

const rows = readFileSync(new URL("../eval/short_queries.tsv", import.meta.url), "utf8").trim().split("\n").slice(1).map((r) => r.split("\t"));
const study = JSON.parse(readFileSync(new URL("../eval/short_search.json", import.meta.url), "utf8"));
const url = process.argv[2], { server, base } = url ? { base: url } : await serve();
const browser = await chromium.launch(), page = await browser.newPage(), errors = [];
page.on("pageerror", (e) => errors.push(e.message));
await page.goto(base);
await page.waitForFunction(() => document.querySelectorAll("#list .card").length === 30, null, { timeout: 120000 });
const differ = [], times = [];
let sold = 0, absent = 0;
for (const [query, vietnamese, inShop, , part] of rows) {
  const r = await ask(page, query);
  assert.equal(r.cards, r.has ? Math.min(30, r.fits) : 0, query);
  assert.equal(r.sign, r.has ? undefined : query);
  if (r.has !== study.verdicts.en[query]) differ.push(query);
  if (part === "final" && (inShop === "yes") === r.has) inShop === "yes" ? (sold += 1) : (absent += 1);
  times.push(r.total);
  if (vietnamese === "quần jean" || vietnamese === "thắt lưng") assert.equal((await ask(page, vietnamese)).has, study.verdicts.vi[query], vietnamese);
}
const fresh = (kind) => rows.filter((r) => r[4] === "final" && r[2] === kind).length, median = times.sort((a, b) => a - b)[times.length >> 1];
console.log(`${rows.length} questions typed, ${differ.length} verdicts differ from the study${differ.length ? `: ${differ.join(", ")}` : ""}`);
console.log(`final questions: ${sold} of ${fresh("yes")} sold things found, ${absent} of ${fresh("no")} absent things refused; median ${Math.round(median)} ms`);
assert.ok(differ.length <= rows.length * 0.03, "the page and the study disagree");
assert.deepEqual(errors, []);
await browser.close();
server?.close();
