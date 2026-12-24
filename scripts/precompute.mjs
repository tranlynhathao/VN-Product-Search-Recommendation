// Write web/data/examples.json: the vectors of the sample sentences and photos, computed by the page itself.
//   node scripts/precompute.mjs        (downloads the models, about 640 MB)
import { createHash } from "node:crypto";
import { readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { chromium, clickSamples, serve, WEB } from "../tests/page.mjs";

const { server, base } = await serve();
const browser = await chromium.launch();
const found = await clickSamples(await browser.newPage(), `${base}/?live`);
await browser.close();
server.close();

const sha = (x) => createHash("sha256").update(x).digest("hex");
const source = readFileSync(join(WEB, "app.js"), "utf8");
const model = (name, dtypes) => {
  const [, repo, revision] = source.match(new RegExp(`${name}: \\["([^"]+)", "([0-9a-f]{40})"\\]`));
  return { repo, revision, ...dtypes };
};
const entries = Object.entries(found);
const out = {
  command: "node scripts/precompute.mjs",
  runtime: "@huggingface/transformers@3.8.1, WASM, headless Chromium",
  format: "base64 of Float32 unit vectors",
  models: { e5: model("e5", { dtype: "q8" }), siglip: model("siglip", { text_dtype: "q8", vision_dtype: "fp16" }) },
  queries: entries.filter(([k]) => !k.endsWith(".jpg")).map(([query, v]) => ({ query, sha256: sha(query), e5: v.e5, siglip: v.siglip })),
  photos: entries.filter(([k]) => k.endsWith(".jpg")).map(([file, v]) => ({ file, sha256: sha(readFileSync(join(WEB, "data/photos", file))), siglip: v.siglip })),
};
writeFileSync(join(WEB, "data/examples.json"), JSON.stringify(out, null, 1) + "\n");
console.log(out.queries.length, "sentences,", out.photos.length, "photos");
