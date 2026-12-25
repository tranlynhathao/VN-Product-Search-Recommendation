// Shared by the sample test and the precompute script: a static server for web/ and the sample buttons.
import { execSync } from "node:child_process";
import { createReadStream, existsSync, statSync } from "node:fs";
import { createServer } from "node:http";
import { createRequire } from "node:module";
import { extname, join, normalize } from "node:path";
import { fileURLToPath } from "node:url";

const require = createRequire(execSync("npm root -g").toString().trim() + "/");
export const { chromium } = require("playwright");
export const WEB = fileURLToPath(new URL("../web", import.meta.url));
const TYPES = { ".html": "text/html; charset=utf-8", ".js": "text/javascript", ".css": "text/css", ".json": "application/json", ".webp": "image/webp", ".jpg": "image/jpeg" };

export async function serve() {
  const server = createServer((req, res) => {
    let file = join(WEB, normalize(decodeURIComponent(new URL(req.url, "http://x").pathname)));
    if (existsSync(file) && statSync(file).isDirectory()) file = join(file, "index.html");
    if (!existsSync(file)) return res.writeHead(404).end();
    res.writeHead(200, { "content-type": TYPES[extname(file)] ?? "application/octet-stream" });
    createReadStream(file).pipe(res);
  });
  await new Promise((r) => server.listen(0, "127.0.0.1", r));
  return { server, base: `http://127.0.0.1:${server.address().port}` };
}

/** Open the page and wait until it has answered its opening question, or waits for one (?live). */
export async function open(page, url) {
  await page.goto(url);
  await page.waitForFunction(() => window.lastSearch || document.querySelector("#status").textContent.startsWith("Type something"), null, { timeout: 120000 });
}

/** Type a sentence and press Find; the first one waits for the models. */
export async function ask(page, query) {
  await page.evaluate(() => (window.lastSearch = null));
  await page.fill("#q", query);
  await page.click("#ask button");
  await page.waitForFunction(() => window.lastSearch, null, { timeout: 900000 });
  return page.evaluate(() => ({ ...window.lastSearch, vectors: null, cards: document.querySelectorAll("#list .card").length, sign: document.querySelector("#more .sign q")?.textContent, says: document.querySelector("#head").textContent }));
}

/** Click every sample sentence and photo; return what each one found, keyed by sentence or file name. */
export async function clickSamples(page, url) {
  await open(page, url);
  const out = {};
  for (const selector of [".queries button", ".photos button"]) {
    for (const button of await page.locator(selector).all()) {
      const key = (await button.getAttribute("data-photo")) ?? (await button.textContent());
      await page.evaluate(() => (window.lastSearch = null));
      await button.click();
      await page.waitForFunction(() => window.lastSearch, null, { timeout: 900000 });
      out[key] = await page.evaluate(() => {
        const b64 = (v) => v && btoa(String.fromCharCode(...new Uint8Array(v.buffer)));
        const { found, vectors, has, fits } = window.lastSearch;
        return { found, has, fits, sign: document.querySelector("#more .sign q")?.textContent, cards: document.querySelectorAll("#list .card").length, e5: b64(vectors.e5) || undefined, siglip: b64(vectors.siglip) };
      });
    }
  }
  return out;
}
