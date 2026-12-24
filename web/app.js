import { bm25, diverse, dot, fold, standard, top, translate, unitRows } from "./lib/search.js";

// the model library is fetched only when a sentence or a photo has no precomputed vector
const LIBRARY = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1";
const live = new URLSearchParams(location.search).has("live"); // ignore the precomputed vectors (tests)
const $ = (id) => document.getElementById(id);
const say = (text) => ($("status").textContent = text);
const bin = async (url) => (await fetch(url)).arrayBuffer();
const once = (load) => { let p; return () => (p ??= load().catch((e) => { p = undefined; throw e; })); };

const [types, shop, glossary, e5Bin, siglipBin] = await Promise.all([
  fetch("lib/types.json").then((r) => r.json()),
  fetch("data/catalog.json").then((r) => r.json()), fetch("lib/glossary.json").then((r) => r.json()),
  bin("data/e5.bin"), bin("data/siglip.bin"),
]);
const ready = live ? { queries: [], photos: [] } : await (await fetch("data/examples.json")).json();
const decode = (b64) => new Float32Array(Uint8Array.from(atob(b64), (c) => c.charCodeAt(0)).buffer);
const items = shop.items, e5 = unitRows(new Int8Array(e5Bin), 384), siglip = unitRows(new Int8Array(siglipBin), 768);
const keyword = bm25(items.map((it) => it[3]));
const seen = [];
const LAMBDA = 0.5; // chosen on the validation window: scripts/diversity.py

function card(i) {
  const li = document.createElement("li"), b = document.createElement("button"), img = new Image(), name = document.createElement("span");
  b.type = "button"; b.className = "card"; img.src = `data/img/${i}.webp`; img.alt = ""; img.loading = "lazy";
  name.textContent = items[i][1]; name.lang = "en"; b.title = items[i][1];
  b.append(img, name);
  const kind = types[items[i][2]];
  if (kind) b.append(Object.assign(document.createElement("small"), { textContent: kind }));
  b.onclick = () => view(i); li.append(b);
  return li;
}
const show = (id, list) => $(id).replaceChildren(...list.map(card));

function view(i) {
  if (seen.at(-1) !== i) seen.push(i);
  // recent clicks count more: 0.5 is the decay chosen on the validation window of the offline study
  const q = new Float32Array(384);
  seen.slice(-20).reverse().forEach((s, age) => { for (let j = 0; j < 384; j++) q[j] += e5[s * 384 + j] * 0.5 ** age; });
  show("recs", diverse(e5, 384, dot(e5, q), 12, LAMBDA, new Set(seen)));
  $("rec").hidden = false;
  say(`Đã xem ${seen.length} món. Gợi ý ở ngay dưới.`);
}
$("clear").onclick = () => { seen.length = 0; $("rec").hidden = true; };

const repo = {
  e5: ["Xenova/multilingual-e5-small", "761b726dd34fb83930e26aab4e9ac3899aa1fa78"],
  siglip: ["onnx-community/siglip2-base-patch16-224-ONNX", "dedd1e35000301332db9d8d769b3c0f9d5af72ad"],
};
const progress = (p) => p.status === "progress" && say(`Đang tải mô hình (một lần): ${p.file.split("/").pop()} ${Math.round(p.progress)}%`);
const library = once(async () => {
  const tf = await import(LIBRARY);
  tf.env.allowLocalModels = false;
  return tf;
});
const load = async (kind, [id, revision], opts) => {
  const tf = await library();
  return [await tf.AutoTokenizer.from_pretrained(id, { revision }), await tf[kind].from_pretrained(id, { revision, progress_callback: progress, ...opts })];
};
const e5Model = once(() => load("AutoModel", repo.e5, { dtype: "q8" }));
const textModel = once(() => load("SiglipTextModel", repo.siglip, { dtype: "q8" }));
const visionModel = once(async () => {
  const tf = await library(), [id, revision] = repo.siglip;
  return [await tf.AutoProcessor.from_pretrained(id, { revision }),
    await tf.SiglipVisionModel.from_pretrained(id, { revision, dtype: "fp16", progress_callback: progress }), tf.RawImage];
});

/** Mean of the token vectors of one sentence (no padding with a single input). */
async function encode([tokenizer, model], text) {
  const out = (await model(await tokenizer(text, { truncation: true, max_length: 128 })));
  const h = out.last_hidden_state ?? out.token_embeddings, [, n, d] = h.dims, v = new Float32Array(d);
  for (let t = 0; t < n; t++) for (let j = 0; j < d; j++) v[j] += h.data[t * d + j] / n;
  return v;
}
const unit = (v) => { const k = 1 / Math.hypot(...v); return v.map((x) => x * k); };

async function textVectors(query, english, plain, needE5) {
  const [e5m, [tokenizer, model]] = await Promise.all([needE5 ? e5Model() : null, textModel()]);
  const said = (plain ? english.join(" ") || query : query).toLowerCase();
  const { pooler_output } = await model(await tokenizer(said, { padding: "max_length", max_length: 64, truncation: true }));
  return { siglip: unit(Float32Array.from(pooler_output.data)), e5: e5m && unit(await encode(e5m, "query: " + query)) };
}

async function search(query) {
  // without diacritics the models read badly, so they get the glossary's English instead
  const plain = fold(query) === query.normalize("NFD");
  const english = translate(query, glossary);
  const w = shop.weights[plain ? "plain" : "typed"];
  const known = ready.queries.find((q) => q.query === query);
  const t0 = performance.now();
  const v = known ? { siglip: decode(known.siglip), e5: known.e5 && decode(known.e5) }
    : await textVectors(query, english, plain, !!w.vector_text);
  const t1 = performance.now();
  const score = new Float32Array(items.length);
  const parts = [[w.bm25_glossary, () => keyword(english)], [w.vector_text, () => dot(e5, v.e5)], [w.siglip, () => dot(siglip, v.siglip)]];
  for (const [weight, part] of parts) if (weight) standard(part()).forEach((x, i) => (score[i] += weight * x));
  const found = top(score, 30), t2 = performance.now();
  show("list", found);
  $("head").textContent = `Kết quả cho “${query}”`;
  say(known ? `Xong trong ${Math.round(t2 - t0)} ms. Câu mẫu đã tính sẵn nên không tải mô hình.`
    : `Xong trong ${Math.round(t2 - t0)} ms (mô hình ${Math.round(t1 - t0)} ms, xếp hạng ${items.length.toLocaleString("vi")} món ${Math.round(t2 - t1)} ms).`);
  window.lastSearch = { total: t2 - t0, rank: t2 - t1, found, vectors: v };
}

/** `name` is set for a sample photo, whose vector may be precomputed. */
async function searchPhoto(file, name) {
  const known = ready.photos.find((p) => p.file === name);
  let t0 = performance.now(), vector;
  if (known) vector = decode(known.siglip);
  else {
    const [processor, model, RawImage] = await visionModel();
    t0 = performance.now();
    const url = URL.createObjectURL(file);
    const image = (await RawImage.read(url)).rgb();
    URL.revokeObjectURL(url);
    const { pooler_output } = await model(await processor(image));
    vector = unit(Float32Array.from(pooler_output.data));
  }
  const found = top(dot(siglip, vector), 30);
  show("list", found);
  $("head").textContent = name ? "Món giống ảnh mẫu" : "Món giống ảnh của bạn";
  say(known ? `Xong trong ${Math.round(performance.now() - t0)} ms. Ảnh mẫu đã tính sẵn nên không tải mô hình.`
    : `Xong trong ${Math.round(performance.now() - t0)} ms.`);
  window.lastSearch = { total: performance.now() - t0, found, vectors: { siglip: vector } };
}

const guard = (work) => work.catch((e) => { console.error(e); say("Không tải được mô hình. Kiểm tra mạng rồi thử lại."); });
$("ask").onsubmit = (e) => { e.preventDefault(); const q = $("q").value.trim(); if (q) { say("Đang tìm…"); guard(search(q)); } };
$("file").onchange = (e) => { const f = e.target.files[0]; if (f) { say("Đang xem ảnh…"); guard(searchPhoto(f)); } };

// a fixed spread across the catalogue for the first screen, one product of each type
document.querySelectorAll(".photos button").forEach((b) => (b.onclick = () => {
  const name = b.dataset.photo;
  say("Đang xem ảnh…");
  guard((async () => searchPhoto(await (await fetch(`data/photos/${name}`)).blob(), name))());
}));

const first = [], kinds = new Set();
for (let k = 0; first.length < 30 && k < items.length; k++) {
  const i = (k * 397) % items.length;
  if (!kinds.has(items[i][2])) kinds.add(items[i][2]), first.push(i);
}
show("list", first);
document.querySelectorAll(".queries button").forEach((b) => (b.onclick = () => { $("q").value = b.textContent; $("ask").requestSubmit(); }));
say(`${items.length.toLocaleString("vi")} món trên kệ. Câu mẫu và ảnh mẫu bấm là ra ngay. Câu bạn tự gõ cần tải mô hình một lần (khoảng 450 MB), ảnh của bạn cần 190 MB.`);
