import { createWall } from "./lib/wall.js";
import { diverse, dot, fitting, FITS, fromEnglish, unitRows } from "./lib/search.js";

// the model library is fetched only when a sentence or a photo has no precomputed vector
const LIBRARY = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1";
const live = new URLSearchParams(location.search).has("live"); // ignore the precomputed vectors (tests)
const $ = (id) => document.getElementById(id);
const say = (text) => ($("status").textContent = text);
const bin = async (url) => (await fetch(url)).arrayBuffer();
const once = (load) => { let p; return () => (p ??= load().catch((e) => { p = undefined; throw e; })); };

const [types, shop, measured, nounBin, e5Bin, siglipBin, picture] = await Promise.all([
  fetch("lib/types.json").then((r) => r.json()),
  fetch("data/catalog.json").then((r) => r.json()), fetch("data/measured.json").then((r) => r.json()),
  bin("data/noun.bin"), bin("data/e5.bin"), bin("data/siglip.bin"),
  fetch("data/wall.webp").then((r) => r.blob()).then((b) => createImageBitmap(b, { colorSpaceConversion: "none" })),
]);
const ready = live ? { queries: [], photos: [] } : await (await fetch("data/examples.json")).json();
const decode = (b64) => new Float32Array(Uint8Array.from(atob(b64), (c) => c.charCodeAt(0)).buffer);
const items = shop.items, e5 = unitRows(new Int8Array(e5Bin), 384), siglip = unitRows(new Int8Array(siglipBin), 768);
// how well the best of 5,595 other product names describes each picture: scripts/short_search.py
const noun = Float32Array.from(new Int16Array(nounBin), (x) => x / 32767);
const out = new Set(shop.hidden); // fabric samples and pictures without a product
const many = (n) => n.toLocaleString("en-GB"), stock = items.length - out.size;
const seen = [];
const LAMBDA = 0.5; // chosen on the validation window: scripts/diversity.py

const kindOf = (i) => types[items[i][2]] ?? "";
function card(i, first) {
  const li = document.createElement("li"), b = document.createElement("button"), img = new Image(), name = document.createElement("span"), kind = document.createElement("small");
  b.type = "button"; b.className = first ? "card first" : "card"; img.src = `data/img/${i}.webp`; img.alt = "";
  name.textContent = items[i][1]; name.lang = "en"; kind.textContent = kindOf(i);
  b.append(img, kind, name);
  b.onclick = () => view(i); li.append(b);
  return li;
}
const wall = createWall($("wall"), {
  canvas: $("paint"), list: $("list"), more: $("more"), count: items.length, picture, card, onPick: view,
  onHover(i, x, y) {
    const tag = $("tag");
    tag.hidden = i < 0;
    if (i < 0) return;
    tag.replaceChildren(Object.assign(document.createElement("b"), { textContent: kindOf(i) }), items[i][1]);
    tag.classList.toggle("left", x > 0);
    tag.classList.toggle("up", y > 0);
    tag.style.left = `calc(50% + ${x}px)`;
    tag.style.top = `calc(50% + ${y}px)`;
  },
});
$("whole").onclick = (e) => (e.target.textContent = wall.whole() ? "Closer" : "Whole shop");
$("in").onclick = () => wall.zoom(1.5);
$("out").onclick = () => wall.zoom(1 / 1.5);

/** Every product, the best first. */
const ranked = (score) => Array.from(score.keys()).filter((i) => !out.has(i)).sort((a, b) => score[b] - score[a]);
function show(order, title, hub, fit) {
  $("opening").hidden = true;
  $("whole").textContent = "Whole shop";
  $("tag").hidden = true;
  $("head").textContent = title;
  wall.arrange(order, hub, fit);
}

function view(i) {
  if (seen.at(-1) !== i) seen.push(i);
  // recent clicks count more: 0.5 is the decay chosen on the validation window of the offline study
  const q = new Float32Array(384);
  seen.slice(-20).reverse().forEach((s, age) => { for (let j = 0; j < 384; j++) q[j] += e5[s * 384 + j] * 0.5 ** age; });
  const score = dot(e5, q), known = new Set(seen), next = diverse(e5, 384, score, 12, LAMBDA, new Set([...known, ...out])), placed = new Set([...known, ...next]);
  show([i, ...next, ...ranked(score).filter((x) => !placed.has(x)), ...[...known].filter((x) => x !== i).reverse()], `Suggestions around ${kindOf(i) || items[i][1]}`);
  $("recs").replaceChildren(...[...new Set(seen.slice().reverse())].slice(0, 6).map((s) => {
    const li = document.createElement("li"), b = document.createElement("button"), img = new Image();
    b.type = "button"; b.setAttribute("aria-label", `Back to ${items[s][1]}`); img.src = `data/img/${s}.webp`; img.alt = "";
    b.onclick = () => view(s); b.append(img); li.append(b);
    return li;
  }));
  $("rec").hidden = false;
  $("q").value = "";
  mark();
  say(seen.length > 1 ? `Arranged by the last ${Math.min(20, seen.length)} things you clicked; the newest count most.` : "Arranged around the thing you clicked.");
  window.lastView = { item: i, next };
}
$("clear").onclick = () => { seen.length = 0; $("rec").hidden = true; };
/** Which sample the wall answers now. */
const mark = (photo) => {
  document.querySelectorAll(".queries button").forEach((b) => b.setAttribute("aria-pressed", String(b.textContent === $("q").value)));
  document.querySelectorAll(".photos button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.photo === photo)));
};

const repo = {
  e5: ["Xenova/multilingual-e5-small", "761b726dd34fb83930e26aab4e9ac3899aa1fa78"],
  siglip: ["onnx-community/siglip2-base-patch16-224-ONNX", "dedd1e35000301332db9d8d769b3c0f9d5af72ad"],
};
const progress = (p) => p.status === "progress" && say(`Downloading the model (once): ${p.file.split("/").pop()} ${Math.round(p.progress)}%`);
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

async function textVectors(query) {
  const [e5m, [tokenizer, model]] = await Promise.all([e5Model(), textModel()]);
  const { pooler_output } = await model(await tokenizer(query.toLowerCase(), { padding: "max_length", max_length: 64, truncation: true }));
  return { siglip: unit(Float32Array.from(pooler_output.data)), e5: unit(await encode(e5m, "query: " + query)) };
}

/** What stands in the middle when the shop has nothing that fits. */
function sign(query) {
  const board = document.createElement("div"), asked = document.createElement("q");
  board.className = "hub sign";
  asked.textContent = query.length > 60 ? `${query.slice(0, 58)}…` : query;
  board.append(Object.assign(document.createElement("strong"), { textContent: "Not in this shop" }), asked);
  return board;
}

async function search(query) {
  const known = ready.queries.find((q) => q.query === query), english = fromEnglish(query);
  const t0 = performance.now();
  const v = known ? { siglip: decode(known.siglip), e5: decode(known.e5) } : await textVectors(query);
  const t1 = performance.now();
  const { score, fit, has } = fitting(dot(siglip, v.siglip), dot(e5, v.e5), noun, english, out);
  const order = ranked(score), found = order.filter((i) => fit[i] >= FITS), rest = order.filter((i) => fit[i] < FITS), t2 = performance.now();
  // a question in Vietnamese is read less well, so its results are shown as guesses, without a verdict on each
  const list = !has || !english ? order : [...found, ...rest], count = !has ? 0 : english ? found.length : 30;
  show(list, has ? `Results for “${query}”` : `Nothing fits “${query}”`, has ? null : sign(query), count);
  mark();
  const cost = known ? "Your own words need a model that downloads once, about 450 MB." : `Took ${Math.round(t2 - t0)} ms, ${Math.round(t1 - t0)} ms of it in the models.`;
  const tongue = english ? "" : ` These are guesses: the shop is built for English. Asked in Vietnamese, only ${Math.round(measured.vi.right_kind_in_first_10[0] * 100)}% of the first ten are the right kind of thing.`;
  say(!has ? `Nothing in the shop fits “${query}”. The pale things around the sign are only the closest.${english ? "" : " It may still be here: ask in English to be sure."} ${cost}`
    : english ? `${found.length === 1 ? "One thing fits" : `${many(found.length)} things fit`}, out of ${many(stock)}. ${cost}` : `${tongue.trim()} ${cost}`);
  window.lastSearch = { total: t2 - t0, rank: t2 - t1, found: list.slice(0, 30), has, fits: count, vectors: v };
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
  const order = ranked(dot(siglip, vector)), found = order.slice(0, 30), hub = new Image();
  hub.className = "hub";
  hub.alt = "";
  hub.src = name ? `data/photos/${name}` : await new Promise((r) => { const f = new FileReader(); f.onload = () => r(f.result); f.readAsDataURL(file); });
  show(order, name ? "Closest to the sample photo" : "Closest to your photo", hub);
  $("q").value = "";
  mark(name);
  say(known ? `The photo is in the middle, the closest looks around it. A photo always gets an answer, even if the shop has nothing like it.`
    : `Your photo is in the middle, the closest looks around it (${Math.round(performance.now() - t0)} ms). A photo always gets an answer, even if the shop has nothing like it.`);
  window.lastSearch = { total: performance.now() - t0, found, vectors: { siglip: vector } };
}

const guard = (work) => work.catch((e) => { console.error(e); say("The model did not load. Check the connection and try again."); });
$("ask").onsubmit = (e) => { e.preventDefault(); const q = $("q").value.trim(); if (q) { say("Looking…"); guard(search(q)); } };
$("file").onchange = (e) => { const f = e.target.files[0]; if (f) { say("Looking at the photo…"); guard(searchPhoto(f)); } };

document.querySelectorAll(".photos button").forEach((b) => (b.onclick = () => {
  const name = b.dataset.photo;
  say("Looking at the photo…");
  guard((async () => searchPhoto(await (await fetch(`data/photos/${name}`)).blob(), name))());
}));

document.querySelectorAll(".queries button").forEach((b) => (b.onclick = () => { $("q").value = b.textContent; $("ask").requestSubmit(); }));

const rate = ([x, low, high]) => `<td>${Math.round(x * 100)}%<small>${Math.round(low * 100)} to ${Math.round(high * 100)}%</small></td>`;
$("found").innerHTML = [["The first thing shown is the right kind", "first_result_right"], ["Right kind among the first ten", "right_kind_in_first_10"], ["Says it has it, when it has", "says_it_has_it_when_it_has"],
  ["Says it has not, when it has not", "says_it_has_not_when_it_has_not"], ["A long description finds the very product, in the first ten", "long"]]
  .map(([label, key]) => `<tr><th scope="row">${label}</th>${rate(measured.en[key])}${rate(measured.vi[key])}</tr>`).join("");
$("found-note").textContent = `${measured.questions.in_shop} kinds of thing the shop has (“belt”), ${measured.questions.not_in_shop} it has not (“jeans”) and 66 long descriptions written from product photos. Of the things kept in colour, ${Math.round(measured.en.kept_in_colour_and_right[0] * 100)}% are the right kind. The questions were made up for this test; no shoppers were asked.`;

// The shelves as they stand, by kind; then the first sentence moves everything.
wall.shelve(Array.from(items.keys()).filter((i) => !out.has(i)).sort((a, b) => kindOf(a).localeCompare(kindOf(b), "en") || a - b));
$("opening").hidden = true;
const opening = document.querySelector(".queries button").textContent;
setTimeout(() => {
  if ($("q").value || seen.length || document.querySelector("#list .card")) return;
  $("q").value = opening;
  if (live) return say("Type something to begin.");
  guard(search(opening));
}, matchMedia("(prefers-reduced-motion: reduce)").matches ? 0 : 900);
