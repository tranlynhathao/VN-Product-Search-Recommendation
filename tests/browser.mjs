// Drive the page in headless Chromium at 1440 and 390 px.
//   node tests/browser.mjs http://127.0.0.1:8812 SHOTS_DIR [--no-model]
import { execSync } from "node:child_process";
import { createRequire } from "node:module";

const require = createRequire(execSync("npm root -g").toString().trim() + "/");
const { chromium } = require("playwright");
const [base, shots, flag] = process.argv.slice(2);
const report = { errors: [], widths: {} };
const browser = await chromium.launch();
const context = await browser.newContext(); // shared, so the models are downloaded once

for (const width of [1440, 390]) {
  const page = await context.newPage();
  await page.setViewportSize({ width, height: 900 });
  page.on("console", (m) => m.type() === "error" && report.errors.push(m.text()));
  page.on("pageerror", (e) => report.errors.push(e.message));
  await page.goto(base);
  await page.waitForFunction(() => document.querySelectorAll("#list .card").length === 30, null, { timeout: 120000 });
  const out = (report.widths[width] = {});
  const shot = (name) => page.screenshot({ path: `${shots}/${name}-${width}.png` });
  await page.waitForLoadState("networkidle");
  await shot("home");

  if (flag !== "--no-model") {
    const ask = async (q) => {
      await page.evaluate(() => (window.lastSearch = null));
      await page.fill("#q", q);
      await page.click("#ask button");
      await page.waitForFunction(() => window.lastSearch, null, { timeout: 900000 });
      return page.evaluate(() => window.lastSearch);
    };
    out.first = await ask("brown leather sofa");
    await page.waitForLoadState("networkidle");
    await shot("search");
    out.absent = await ask("jeans");
    await shot("absent");
    // warm timings: the models are loaded now
    const times = [], rank = [];
    for (const q of ["red folding umbrella", "black leather dress shoes", "table lamp", "living room rug", "wireless headphones", "phone case with flowers", "ceramic vase", "wooden bookshelf", "silver necklace", "desk"]) {
      const r = await ask(q);
      times.push(r.total);
      rank.push(r.rank);
    }
    const median = (a) => a.sort((x, y) => x - y)[a.length >> 1];
    out.warm = { median_ms: median(times), max_ms: times.at(-1), rank_median_ms: median(rank) };
    await page.evaluate(() => (window.lastSearch = null));
    const photo = await page.locator("#list .card img").first().evaluate(async (img) => {
      const blob = await (await fetch(img.src)).blob();
      return { src: img.getAttribute("src"), bytes: Array.from(new Uint8Array(await blob.arrayBuffer())) };
    });
    await page.setInputFiles("#file", { name: "q.webp", mimeType: "image/webp", buffer: Buffer.from(photo.bytes) });
    await page.waitForFunction(() => window.lastSearch, null, { timeout: 900000 });
    out.photo = { source: photo.src, ...(await page.evaluate(() => window.lastSearch)) };
    await shot("photo");
  }

  await page.locator("#list .card").first().click();
  await page.waitForFunction(() => window.lastView?.next.length === 12);
  await page.waitForLoadState("networkidle");
  await shot("recommend");
  await page.locator(".study").screenshot({ path: `${shots}/study-${width}.png` });
  out.overflow_px = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth);
  await page.close();
}
await browser.close();
console.log(JSON.stringify(report));
