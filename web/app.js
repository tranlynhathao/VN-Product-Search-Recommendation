import { diverse, dot, fitting, FITS, fromEnglish, unitRows } from "./lib/search.js";

// the model library is fetched only when a sentence or a photo has no precomputed vector
const LIBRARY = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1";
const live = new URLSearchParams(location.search).has("live"); // ignore the precomputed vectors (tests)
const $ = (id) => document.getElementById(id);
const say = (text, wrong = false) => (($("status").textContent = text), $("status").classList.toggle("wrong", wrong));
const bin = async (url) => (await fetch(url)).arrayBuffer();
const once = (load) => { let p; return () => (p ??= load().catch((e) => { p = undefined; throw e; })); };

let types, shop, measured, nounBin, e5Bin, siglipBin;
try {
  [types, shop, measured, nounBin, e5Bin, siglipBin] = await Promise.all([
    fetch("lib/types.json").then((r) => r.json()),
    fetch("data/catalog.json").then((r) => r.json()), fetch("data/measured.json").then((r) => r.json()),
    bin("data/noun.bin"), bin("data/e5.bin"), bin("data/siglip.bin"),
  ]);
} catch (e) {
  say("The shop did not load. Check the connection and reload the page.", true);
  throw e;
}
const ready = live ? { queries: [], photos: [] } : await (await fetch("data/examples.json")).json();
const decode = (b64) => new Float32Array(Uint8Array.from(atob(b64), (c) => c.charCodeAt(0)).buffer);
const items = shop.items, e5 = unitRows(new Int8Array(e5Bin), 384), siglip = unitRows(new Int8Array(siglipBin), 768);
// how well the best of 5,595 other product names describes each picture: scripts/short_search.py
const noun = Float32Array.from(new Int16Array(nounBin), (x) => x / 32767);
const out = new Set(shop.hidden); // fabric samples and pictures without a product
const many = (n) => n.toLocaleString("en-GB"), stock = items.length - out.size;
const seen = [];
const LAMBDA = 0.5; // chosen on the validation window: scripts/diversity.py
const PAGE = 30, KINDS_FROM = 100;
const kindOf = (i) => types[items[i][2]] ?? "";
const el = (tag, props = {}, ...children) => { const node = Object.assign(document.createElement(tag), props); node.append(...children); return node; };
const picture = (i, props = {}) => el("img", { src: `data/img/${i}.webp`, alt: "", loading: "lazy", ...props });

/**
 * What is on the shelf now. main: products that match (or the answers, when no verdict is given per product);
 * near: the closest ones that do not. state: the words the detail panel uses for each group.
 */
let view_ = { main: [], near: [], state: ["", ""], kind: "", shown: [PAGE, PAGE] };
let selected = -1;

function card(i, cls, group) {
  const b = el("button", { type: "button", className: cls }, picture(i), el("small", { textContent: kindOf(i) }), el("span", { textContent: items[i][1], lang: "en" }));
  b.setAttribute("aria-pressed", String(i === selected));
  b.title = items[i][1];
  b.dataset.item = i;
  b.onclick = () => open(i, group);
  return el("li", {}, b);
}

const arranged = (list) => {
  const own = view_.kind ? list.filter((i) => kindOf(i) === view_.kind) : list;
  return $("sort").value === "name" ? own.slice().sort((a, b) => items[a][1].localeCompare(items[b][1], "en")) : own;
};

function draw() {
  const main = arranged(view_.main), near = arranged(view_.near);
  $("list").replaceChildren(...main.slice(0, view_.shown[0]).map((i) => card(i, "card", 0)));
  // when some match, the others wait behind them; when none does, they are all there is to look at
  $("near").replaceChildren(...near.slice(0, view_.shown[1]).map((i) => card(i, "tile", 1)));
  $("near-head").hidden = !near.length;
  $("near-head").textContent = view_.main.length ? "Below this line: close, but not a match" : "Closest products, none of them a match";
  $("empty").hidden = !(view_.kind && view_.main.length && !main.length);
  $("empty").textContent = `No ${view_.kind.toLowerCase()} among the matches. Choose “All kinds” to see them again.`;
  $("next").hidden = main.length <= view_.shown[0] && near.length <= view_.shown[1];
}

function kinds() {
  const pool = [...view_.main, ...view_.near].slice(0, KINDS_FROM), count = new Map();
  for (const i of pool) if (kindOf(i)) count.set(kindOf(i), (count.get(kindOf(i)) ?? 0) + 1);
  const row = (name, n, value) => {
    const b = el("button", { type: "button" }, el("span", { textContent: name }), el("span", { textContent: n }));
    b.setAttribute("aria-pressed", String(view_.kind === value));
    b.onclick = () => { view_.kind = value; view_.shown = [PAGE, PAGE]; kinds(); draw(); $("scroll").scrollTop = 0; };
    return el("li", {}, b);
  };
  $("kinds").replaceChildren(row("All kinds", "", ""), ...[...count].sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0])).slice(0, 20).map(([k, n]) => row(k, n, k)));
}

/** Put an answer on the shelf. */
function show(title, main, near, state, notice = null) {
  view_ = { main, near, state, kind: "", shown: [PAGE, PAGE] };
  selected = main[0] ?? -1;
  $("head").textContent = title;
  $("more").replaceChildren(...(notice ? [notice] : []));
  kinds();
  draw();
  $("scroll").scrollTop = 0;
  detail(selected, 0);
}

/** Products like the ones in the query vector, without the ones left out. */
const similar = (q, skip) => diverse(e5, 384, dot(e5, q), 12, LAMBDA, new Set([...skip, ...out]));

function detail(i, group, opened = false, next = null) {
  const panel = $("detail");
  const near = view_.near.length && !view_.main.length;
  if (i < 0) return panel.replaceChildren(el("p", { className: "waiting", textContent: near ? "Nothing matches. Choose one of the closest products to look at it." : "Choose a product to see it here." }));
  const close = el("button", { type: "button", className: "button close-detail", textContent: "Close" });
  close.onclick = () => panel.classList.remove("open");
  const state = el("p", { className: group ? "state no" : "state", textContent: view_.state[group] });
  state.hidden = !view_.state[group];
  next ??= similar(e5.slice(i * 384, i * 384 + 384), [i]);
  const list = el("ul", { className: "similar" }, ...next.map((j) => {
    const b = el("button", { type: "button", title: items[j][1] }, picture(j, { loading: "eager" }));
    b.setAttribute("aria-label", items[j][1]);
    b.onclick = () => open(j, -1);
    return el("li", {}, b);
  }));
  panel.replaceChildren(close, picture(i, { className: "big", loading: "eager" }), el("h2", { textContent: items[i][1], lang: "en" }),
    el("p", { className: "kind", textContent: kindOf(i) }), state,
    el("h3", { textContent: opened && seen.length > 1 ? "Similar to what you opened" : "Similar products" }), list);
  panel.scrollTop = 0;
}

/** A click: show the product, remember it, and suggest from everything opened so far. group -1: it came from the suggestions. */
function open(i, group) {
  if (seen.at(-1) !== i) seen.push(i);
  // recent clicks count more: 0.5 is the decay chosen on the validation window of the offline study
  const q = new Float32Array(384);
  seen.slice(-20).reverse().forEach((s, age) => { for (let j = 0; j < 384; j++) q[j] += e5[s * 384 + j] * 0.5 ** age; });
  const next = similar(q, seen);
  const at = group >= 0 ? group : view_.main.includes(i) ? 0 : view_.near.includes(i) ? 1 : -1;
  selected = i;
  document.querySelectorAll(".grid button").forEach((b) => b.setAttribute("aria-pressed", String(Number(b.dataset.item) === i)));
  detail(i, Math.max(0, at), true, next);
  if (at < 0) $("detail").querySelector(".state").hidden = true; // a suggestion that the search did not rank has no verdict
  $("detail").classList.add("open");
  $("recs").replaceChildren(...[...new Set(seen.slice().reverse())].slice(0, 6).map((s) => {
    const b = el("button", { type: "button" }, picture(s));
    b.setAttribute("aria-label", `Back to ${items[s][1]}`);
    b.onclick = () => open(s, -1);
    return el("li", {}, b);
  }));
  $("rec").hidden = false;
  window.lastView = { item: i, next };
}
$("clear").onclick = () => { seen.length = 0; $("rec").hidden = true; };
$("sort").onchange = draw;
$("next").onclick = () => { view_.shown = view_.shown.map((n) => n + PAGE); draw(); };
$("how-open").onclick = () => $("how").showModal();
$("how-close").onclick = () => $("how").close();
addEventListener("keydown", (e) => e.key === "Escape" && $("detail").classList.remove("open"));

/** Which sample is answered now. */
const mark = (photo) => {
  document.querySelectorAll(".queries button").forEach((b) => b.setAttribute("aria-pressed", String(b.textContent === $("q").value)));
  document.querySelectorAll(".photos button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.photo === photo)));
};

/** Every product, the best first. */
const ranked = (score) => Array.from(score.keys()).filter((i) => !out.has(i)).sort((a, b) => score[b] - score[a]);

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

/** What is said when the shop has nothing that fits. */
function sign(query) {
  const asked = el("q", { textContent: query.length > 60 ? `${query.slice(0, 58)}…` : query });
  return el("div", { className: "sign" }, el("strong", { textContent: "Not in this shop" }), asked);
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
  mark();
  if (!has) show(`Nothing fits “${query}”`, [], order, ["", "Not a match for your words"], sign(query));
  else if (!english) show(`Guesses for “${query}”`, order.slice(0, 30), [], ["A guess: the shop is built for English", ""]);
  else show(`Results for “${query}”`, found, rest, ["✓ Matches your words", "Not a match for your words"]);
  const cost = known ? "Your own words need a model that downloads once, about 450 MB." : `Took ${Math.round(t2 - t0)} ms, ${Math.round(t1 - t0)} ms of it in the models.`;
  const tongue = english ? "" : `These are guesses: the shop is built for English. Asked in Vietnamese, only ${Math.round(measured.vi.right_kind_in_first_10[0] * 100)}% of the first ten are the right kind of thing.`;
  say(!has ? `The shop does not sell it.${english ? "" : " It may still be here: ask in English to be sure."} ${cost}`
    : english ? `${found.length === 1 ? "One product matches" : `${many(found.length)} products match`}, out of ${many(stock)}. ${cost}` : `${tongue} ${cost}`);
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
  const order = ranked(dot(siglip, vector)), found = order.slice(0, 30);
  const src = name ? `data/photos/${name}` : await new Promise((r) => { const f = new FileReader(); f.onload = () => r(f.result); f.readAsDataURL(file); });
  $("q").value = "";
  mark(name);
  show(name ? "Closest to the sample photo" : "Closest to your photo", found, [], ["Looks close to the photo", ""], el("img", { className: "asked-photo", src, alt: "The photo searched for" }));
  say(`${known ? "" : `Took ${Math.round(performance.now() - t0)} ms. `}A photo always gets an answer, even if the shop has nothing like it.`);
  window.lastSearch = { total: performance.now() - t0, found, vectors: { siglip: vector } };
}

const guard = (work) => work.catch((e) => { console.error(e); say("The model did not load. Check the connection and try again.", true); }).finally(() => $("scroll").setAttribute("aria-busy", "false"));
const busy = (text) => { say(text); $("scroll").setAttribute("aria-busy", "true"); $("detail").classList.remove("open"); };
$("ask").onsubmit = (e) => { e.preventDefault(); const q = $("q").value.trim(); if (q) { busy("Looking…"); guard(search(q)); } else shelves(); };
// the × of the search box, or clearing it and pressing Enter, goes back to the shelves
$("q").addEventListener("search", () => $("q").value.trim() || shelves());
$("file").onchange = (e) => { const f = e.target.files[0]; if (f) { busy("Looking at the photo…"); guard(searchPhoto(f)); } e.target.value = ""; };

document.querySelectorAll(".photos button").forEach((b) => (b.onclick = () => {
  const name = b.dataset.photo;
  busy("Looking at the photo…");
  guard((async () => searchPhoto(await (await fetch(`data/photos/${name}`)).blob(), name))());
}));

document.querySelectorAll(".queries button").forEach((b) => { b.title = b.textContent; b.onclick = () => { $("q").value = b.textContent; $("ask").requestSubmit(); }; });

const rate = ([x, low, high]) => `<td>${Math.round(x * 100)}%<small>${Math.round(low * 100)} to ${Math.round(high * 100)}%</small></td>`;
$("found").innerHTML = [["The first thing shown is the right kind", "first_result_right"], ["Right kind among the first ten", "right_kind_in_first_10"], ["Says it has it, when it has", "says_it_has_it_when_it_has"],
  ["Says it has not, when it has not", "says_it_has_not_when_it_has_not"], ["A long description finds the very product, in the first ten", "long"]]
  .map(([label, key]) => `<tr><th scope="row">${label}</th>${rate(measured.en[key])}${rate(measured.vi[key])}</tr>`).join("");
$("found-note").textContent = `${measured.questions.in_shop} kinds of thing the shop has (“belt”), ${measured.questions.not_in_shop} it has not (“jeans”) and 66 long descriptions written from product photos. Of the products marked as a match, ${Math.round(measured.en.kept_in_colour_and_right[0] * 100)}% are the right kind. The questions were made up for this test; no shoppers were asked.`;


/** Without a question: every product, by kind. */
function shelves() {
  show("All products", Array.from(items.keys()).filter((i) => !out.has(i)).sort((a, b) => kindOf(a).localeCompare(kindOf(b), "en") || a - b), [], ["", ""]);
  say(`${many(stock)} products.`);
  mark();
}
// The shelves first, then the first sample answers, so the page opens on a result.
shelves();
if (!$("q").value) {
  $("q").value = document.querySelector(".queries button").textContent;
  if (live) { $("q").value = ""; say("Type something to begin."); }
  else guard(search($("q").value));
}
