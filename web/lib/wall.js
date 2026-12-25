// The shop as one wall: every product has a place, and a question moves them all. Places are in pixels around the middle.
const SIDE = 32, ROW = 110; // data/wall.webp: a square per product, squares in a row (scripts/wall.py)
const PALE = 0.82; // how far a product that does not fit fades into the paper
const LONG = 1.15, LATE = 0.45; // seconds: one move, and how much later the farthest product starts

/**
 * Places for `count` ranks: one large cell in the middle, then ring after ring of smaller ones without a gap. After the
 * first ring the wall grows only on the sides that are short, until it has the shape of the window (`ratio`).
 * Inside a ring the cells nearest to the middle come first. Returns [x, y, width, height, ...], x and y of the cell's middle.
 */
export function rings(count, width, height, ratio = 1, least = 26) {
  const out = new Float32Array(count * 4);
  let a = width / 2, b = height / 2, n = 0, size = Math.min(width, height) / 2;
  const put = ([x, y, w, h]) => n < count && out.set([x, y, w, h], 4 * n++);
  put([0, 0, width, height]);
  while (n < count) {
    const first = n === 1, sides = first || a / b <= ratio, ends = first || a / b >= ratio, ring = [];
    const p = Math.max(1, Math.round((2 * a) / size)), q = Math.max(1, Math.round((2 * b) / size)), w = (2 * a) / p, h = (2 * b) / q;
    for (const s of [-1, 1]) {
      if (ends) for (let i = 0; i < p; i += 1) ring.push([-a + w * (i + 0.5), s * (b + size / 2), w, size]);
      if (sides) for (let i = 0; i < q; i += 1) ring.push([s * (a + size / 2), -b + h * (i + 0.5), size, h]);
      if (sides && ends) for (const t of [-1, 1]) ring.push([s * (a + size / 2), t * (b + size / 2), size, size]);
    }
    ring.sort((u, v) => Math.hypot(u[0], u[1]) - Math.hypot(v[0], v[1])).forEach(put);
    if (sides) a += size;
    if (ends) b += size;
    size = Math.max(least, size * 0.86);
  }
  return out;
}

/** Shelves: equal cells, row by row, in the shape of the window. */
export function shelves(count, ratio, size = 34) {
  const across = Math.ceil(Math.sqrt(count * ratio)), down = Math.ceil(count / across), out = new Float32Array(count * 4);
  for (let n = 0; n < count; n += 1) out.set([((n % across) - (across - 1) / 2) * size, (Math.floor(n / across) - (down - 1) / 2) * size, size, size], 4 * n);
  return out;
}

const ease = (t) => (t < 0.5 ? 4 * t ** 3 : 1 - (2 - 2 * t) ** 3 / 2);
/** Where a product is between two places: it travels around the middle, not through it. Same rule as in the shader. */
export function between(from, to, t) {
  const e = ease(Math.max(0, Math.min(1, t))), ra = Math.hypot(from[0], from[1]), rb = Math.hypot(to[0], to[1]);
  const wa = ra < 1 ? Math.atan2(to[1], to[0]) : Math.atan2(from[1], from[0]), wb = rb < 1 ? wa : Math.atan2(to[1], to[0]);
  let turn = wb - wa;
  if (turn > Math.PI) turn -= 2 * Math.PI;
  if (turn < -Math.PI) turn += 2 * Math.PI;
  const r = ra + (rb - ra) * e, w = wa + turn * e;
  return [r * Math.cos(w), r * Math.sin(w), from[2] + (to[2] - from[2]) * e, from[3] + (to[3] - from[3]) * e];
}

const VERTEX = `#version 300 es
in vec2 corner; in vec4 a; in vec4 b; in vec3 slot; in float hide; in vec2 soft;
uniform float now; uniform vec3 view; uniform vec2 half_; uniform vec2 cells; out vec2 uv; out float pale;
void main() {
  float t = clamp((now - slot.z) / ${LONG.toFixed(3)}, 0., 1.), e = t < .5 ? 4. * t * t * t : 1. - pow(2. - 2. * t, 3.) / 2.;
  float ra = length(a.xy), rb = length(b.xy), wa = ra < 1. ? atan(b.y, b.x + 1e-5) : atan(a.y, a.x), wb = rb < 1. ? wa : atan(b.y, b.x + 1e-5), turn = wb - wa;
  turn -= 6.2831853 * floor(turn / 6.2831853 + .5);
  float r = mix(ra, rb, e), w = wa + turn * e;
  vec2 size = mix(a.zw, b.zw, e);
  vec2 at = vec2(r * cos(w), r * sin(w)) + corner * min(size.x, size.y) * .94;
  gl_Position = vec4((at * view.z + view.xy) / half_ * vec2(1., -1.), 0., 1.);
  if (hide > .5) gl_Position = vec4(2., 2., 0., 1.);
  uv = (slot.xy + corner + .5) / cells;
  pale = mix(soft.x, soft.y, e);
}`;
const FRAGMENT = `#version 300 es
precision mediump float; in vec2 uv; in float pale; uniform sampler2D wall; out vec4 colour;
void main() { colour = vec4(mix(texture(wall, uv).rgb, vec3(1.), pale * ${PALE.toFixed(2)}), 1.); }`;

export function createWall(root, { canvas, list, more, count, picture, card, onPick, onHover }) {
  const still = matchMedia("(prefers-reduced-motion: reduce)");
  const from = new Float32Array(count * 4), to = new Float32Array(count * 4), slot = new Float32Array(count * 3), hide = new Float32Array(count), soft = new Float32Array(count * 2);
  const view = { x: 0, y: 0, k: 1 }, aim = { x: 0, y: 0, k: 1 };
  let began = -10, wide = 1, high = 1, asked = 0, top = [], extra = new Map(), order = null, hub = null, fits = Infinity, sharpen = 0, gl = null, flat = null, late = 0, buffers;

  for (let i = 0; i < count; i += 1) slot[3 * i] = i % ROW, slot[3 * i + 1] = Math.floor(i / ROW);

  function setup() {
    // A computer that would have to imitate a graphics card gets the plain canvas instead, which draws only what is in view.
    gl = canvas.getContext("webgl2", { alpha: false, antialias: false, failIfMajorPerformanceCaveat: true });
    if (!gl) return void (flat = canvas.getContext("2d", { alpha: false, willReadFrequently: true }));
    const program = gl.createProgram();
    for (const [kind, source] of [[gl.VERTEX_SHADER, VERTEX], [gl.FRAGMENT_SHADER, FRAGMENT]]) {
      const shader = gl.createShader(kind);
      gl.shaderSource(shader, source);
      gl.compileShader(shader);
      if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(shader));
      gl.attachShader(program, shader);
    }
    gl.linkProgram(program);
    gl.useProgram(program);
    const attribute = (name, data, size, each = 1) => {
      const buffer = gl.createBuffer(), at = gl.getAttribLocation(program, name);
      gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
      gl.bufferData(gl.ARRAY_BUFFER, data, gl.DYNAMIC_DRAW);
      gl.enableVertexAttribArray(at);
      gl.vertexAttribPointer(at, size, gl.FLOAT, false, 0, 0);
      gl.vertexAttribDivisor(at, each);
      return () => (gl.bindBuffer(gl.ARRAY_BUFFER, buffer), gl.bufferSubData(gl.ARRAY_BUFFER, 0, data));
    };
    attribute("corner", new Float32Array([-0.5, -0.5, 0.5, -0.5, -0.5, 0.5, 0.5, 0.5]), 2, 0);
    const a = attribute("a", from, 4), b = attribute("b", to, 4), s = attribute("slot", slot, 3), h = attribute("hide", hide, 1), p = attribute("soft", soft, 2);
    buffers = { places: () => (a(), b(), s(), h(), p()), hide: h, uniform: Object.fromEntries(["now", "view", "half_", "cells"].map((n) => [n, gl.getUniformLocation(program, n)])) };
    gl.bindTexture(gl.TEXTURE_2D, gl.createTexture());
    gl.pixelStorei(gl.UNPACK_COLORSPACE_CONVERSION_WEBGL, gl.NONE);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGB, gl.RGB, gl.UNSIGNED_BYTE, picture);
    gl.generateMipmap(gl.TEXTURE_2D);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
    gl.uniform2f(buffers.uniform.cells, picture.width / SIDE, picture.height / SIDE);
    // White paper around a product must not cover its neighbour while they pass each other.
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.DST_COLOR, gl.ZERO);
  }

  const clock = () => performance.now() / 1000 - began;
  const at = (i, now = clock()) => between(from.subarray(4 * i, 4 * i + 4), to.subarray(4 * i, 4 * i + 4), (now - slot[3 * i + 2]) / LONG);
  const cell = (i) => to.subarray(4 * i, 4 * i + 4);

  function plain(now, moving) {
    const scale = canvas.width / wide;
    flat.setTransform(1, 0, 0, 1, 0, 0);
    flat.globalCompositeOperation = "source-over";
    flat.fillStyle = "#fff";
    flat.fillRect(0, 0, canvas.width, canvas.height);
    flat.globalCompositeOperation = "multiply";
    flat.setTransform(scale * view.k, 0, 0, scale * view.k, scale * (wide / 2 + view.x), scale * (high / 2 + view.y));
    for (let i = 0; i < count; i += 1) {
      if (hide[i]) continue;
      const [x, y, w, h] = moving ? at(i, now) : cell(i), size = Math.min(w, h) * 0.94;
      if (Math.abs(x * view.k + view.x) > wide / 2 + size * view.k || Math.abs(y * view.k + view.y) > high / 2 + size * view.k) continue;
      flat.globalAlpha = 1 - PALE * soft[2 * i + 1];
      flat.drawImage(picture, slot[3 * i] * SIDE, slot[3 * i + 1] * SIDE, SIDE, SIDE, x - size / 2, y - size / 2, size, size);
    }
    flat.globalAlpha = 1;
  }

  let last = 0;
  function frame(time) {
    asked = 0;
    // Three slow pictures in a row: this computer cannot keep up, so everything goes straight to its place.
    late = time - last > 90 && time - last < 2000 ? late + 1 : 0;
    last = time;
    if (late >= 3) began = -10, late = 0, Object.assign(view, aim);
    const now = clock(), pull = still.matches ? 1 : 0.16;
    for (const key of ["x", "y", "k"]) view[key] = Math.abs(aim[key] - view[key]) < (key === "k" ? 0.0005 : 0.2) ? aim[key] : view[key] + (aim[key] - view[key]) * pull;
    const moving = now < LONG + LATE;
    root.classList.toggle("flying", !!gl && moving);
    if (gl) {
      gl.viewport(0, 0, canvas.width, canvas.height);
      gl.clearColor(1, 1, 1, 1);
      gl.clear(gl.COLOR_BUFFER_BIT);
      gl.uniform1f(buffers.uniform.now, now);
      gl.uniform3f(buffers.uniform.view, view.x, view.y, view.k);
      gl.uniform2f(buffers.uniform.half_, wide / 2, high / 2);
      gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, count);
    } else if (flat) plain(now, moving);
    list.style.transform = more.style.transform = `translate(${wide / 2 + view.x}px, ${high / 2 + view.y}px) scale(${view.k})`;
    for (const { i, node } of top) {
      const [x, y, w] = moving ? at(i, now) : cell(i), full = cell(i);
      node.style.transform = `translate(${x - full[2] / 2}px, ${y - full[3] / 2}px) scale(${w / full[2]})`;
    }
    if (moving || view.x !== aim.x || view.y !== aim.y || view.k !== aim.k) draw();
    else if (sharpen !== 2) sharpen = 2, sharp();
  }
  const draw = () => (asked ||= requestAnimationFrame(frame));
  const touch = () => ((sharpen = 1), draw());

  /** Once everything rests, the products that are large enough on the screen get their own picture. */
  function sharp() {
    const near = [], have = new Set(top.map((t) => t.i));
    for (let i = 0; i < count && near.length < 5000; i += 1) {
      const [x, y, w, h] = cell(i), size = Math.min(w, h) * view.k;
      if (size < 40 || have.has(i) || Math.abs(x * view.k + view.x) > wide / 2 + size || Math.abs(y * view.k + view.y) > high / 2 + size) continue;
      near.push([size, i]);
    }
    const want = new Set(near.sort((a, b) => b[0] - a[0]).slice(0, 220).map(([, i]) => i));
    for (const [i, img] of extra) if (!want.has(i)) img.remove(), extra.delete(i), (hide[i] = 0);
    for (const i of want) {
      if (extra.has(i)) continue;
      const img = new Image(), [x, y, w, h] = cell(i);
      img.alt = "";
      img.src = `data/img/${i}.webp`;
      img.classList.toggle("pale", soft[2 * i + 1] > 0);
      img.style.cssText = `left:${x - w / 2}px;top:${y - h / 2}px;width:${w}px;height:${h}px`;
      extra.set(i, img);
      more.append(img);
      ready(img, i, () => extra.get(i) === img);
    }
    buffers?.hide();
    draw();
  }
  const ready = (img, i, wanted) => img.decode().then(() => {
    if (!wanted()) return;
    img.classList.add("in");
    hide[i] = 1;
    buffers?.hide();
    draw();
  }, () => {});

  function resize() {
    const scale = Math.min(2, devicePixelRatio || 1);
    wide = root.clientWidth;
    high = root.clientHeight;
    canvas.width = Math.round(wide * scale);
    canvas.height = Math.round(high * scale);
  }

  /** Give every product a new place. `places` is in the order of the ranks. */
  function send(ranks, places, jump, fit = Infinity) {
    const now = clock();
    for (let i = 0; i < count; i += 1) from.set(at(i, now), 4 * i);
    ranks.forEach((i, rank) => {
      to.set(places.subarray(4 * rank, 4 * rank + 4), 4 * i);
      soft[2 * i] = soft[2 * i + 1];
      soft[2 * i + 1] = rank < fit ? 0 : 1;
      slot[3 * i + 2] = jump || still.matches ? -LONG : Math.sqrt(rank / count) * LATE;
    });
    if (jump) from.set(to);
    began = performance.now() / 1000;
    for (const img of extra.values()) img.remove();
    extra = new Map();
    hide.fill(0);
    Object.assign(aim, { x: 0, y: 0, k: 1 });
  }

  /**
   * order: every product, the best first. centre: an element for the middle instead of the first product.
   * fit: how many of the first products really fit; all others stay pale and get no card.
   */
  function arrange(ranks, centre = null, fit = Infinity, jump = false) {
    order = ranks;
    hub = centre;
    fits = fit;
    const size = Math.max(150, Math.min(320, Math.min(wide * 0.52, high * 0.42)));
    const places = rings(count + 1, Math.min(size * 1.3, wide * 0.62), size, wide / high);
    send(ranks, hub ? places.subarray(4) : places, jump, fit);
    top = ranks.slice(0, Math.min(30, fit)).map((i, rank) => {
      const node = card(i, !hub && rank === 0), [, , w, h] = cell(i), img = node.querySelector("img");
      node.style.width = `${w}px`;
      node.style.height = `${h}px`;
      ready(img, i, () => top.some((t) => t.node === node));
      return { i, node };
    });
    list.replaceChildren(...top.map((t) => t.node));
    more.replaceChildren();
    if (hub) {
      hub.style.cssText = `left:${-places[2] / 2}px;top:${-places[3] / 2}px;width:${places[2]}px;height:${places[3]}px`;
      more.append(hub);
    }
    buffers?.places();
    touch();
  }

  function shelve(ranks) {
    send(ranks, shelves(count, wide / high), true);
    buffers?.places();
    touch();
  }

  const whole = () => {
    let x = 1, y = 1;
    for (let i = 0; i < count; i += 1) (x = Math.max(x, Math.abs(to[4 * i]) + to[4 * i + 2] / 2)), (y = Math.max(y, Math.abs(to[4 * i + 1]) + to[4 * i + 3] / 2));
    return Math.min(wide / 2 / x, high / 2 / y, 1) * 0.97;
  };
  function zoom(by, x = 0, y = 0) {
    const k = Math.max(whole() * 0.9, Math.min(5, aim.k * by)), f = k / aim.k;
    Object.assign(aim, { x: x - (x - aim.x) * f, y: y - (y - aim.y) * f, k });
    touch();
  }

  // ---- hands

  const inside = (e) => {
    const r = root.getBoundingClientRect();
    return [e.clientX - r.left - wide / 2, e.clientY - r.top - high / 2];
  };
  function hit(e) {
    const [px, py] = inside(e), x = (px - view.x) / view.k, y = (py - view.y) / view.k;
    for (let i = 0; i < count; i += 1) if (Math.abs(x - to[4 * i]) < to[4 * i + 2] / 2 && Math.abs(y - to[4 * i + 1]) < to[4 * i + 3] / 2) return i;
    return -1;
  }
  const fingers = new Map();
  let far = 0;
  root.addEventListener("pointerdown", (e) => {
    if (e.target.closest(".tools") || e.button) return;
    if (!fingers.size) far = 0;
    fingers.set(e.pointerId, inside(e));
  });
  addEventListener("pointermove", (e) => {
    const old = fingers.get(e.pointerId);
    if (!old) return;
    const now = inside(e), other = [...fingers].find(([id]) => id !== e.pointerId)?.[1];
    far += Math.hypot(now[0] - old[0], now[1] - old[1]);
    if (far > 5) root.classList.add("held"), onHover(-1);
    if (other) {
      const before = Math.hypot(old[0] - other[0], old[1] - other[1]), after = Math.hypot(now[0] - other[0], now[1] - other[1]);
      if (before > 10) zoom(after / before, (now[0] + other[0]) / 2, (now[1] + other[1]) / 2);
    } else if (far > 5) Object.assign(aim, { x: aim.x + now[0] - old[0], y: aim.y + now[1] - old[1] }), Object.assign(view, still.matches ? aim : {});
    fingers.set(e.pointerId, now);
    touch();
  });
  const lift = (e) => (fingers.delete(e.pointerId), fingers.size || root.classList.remove("held"));
  addEventListener("pointerup", lift);
  addEventListener("pointercancel", lift);
  root.addEventListener("click", (e) => {
    if (far > 5) return e.preventDefault(), e.stopPropagation();
    if (e.target.closest(".card, .tools") || clock() < LONG * 0.6) return;
    const i = hit(e);
    if (i >= 0) onPick(i);
  }, true);
  root.addEventListener("pointermove", (e) => e.pointerType === "mouse" && !fingers.size && onHover(clock() < LONG || e.target.closest(".tools") ? -1 : hit(e), ...inside(e)));
  root.addEventListener("pointerleave", () => onHover(-1));
  root.addEventListener("wheel", (e) => {
    if (!e.ctrlKey) return; // a plain wheel scrolls the page
    e.preventDefault();
    zoom(Math.exp(-e.deltaY * 0.01), ...inside(e));
  }, { passive: false });
  root.addEventListener("scroll", () => ((root.scrollLeft = 0), (root.scrollTop = 0)));
  list.addEventListener("focusin", (e) => {
    if (!e.target.matches(":focus-visible")) return;
    const found = top.find((t) => t.node.contains(e.target));
    if (!found) return;
    const [x, y, w, h] = cell(found.i), out = Math.abs(x * aim.k + aim.x) + (w * aim.k) / 2 > wide / 2 || Math.abs(y * aim.k + aim.y) + (h * aim.k) / 2 > high / 2;
    if (out) Object.assign(aim, { x: -x * aim.k, y: -y * aim.k }), touch();
  });

  resize();
  setup();
  new ResizeObserver(() => {
    if (wide === root.clientWidth && high === root.clientHeight) return;
    resize();
    if (order) arrange(order, hub, fits, true);
    else draw();
  }).observe(root);

  return { arrange, shelve, zoom, whole: () => (Object.assign(aim, aim.k < 0.99 ? { x: 0, y: 0, k: 1 } : { x: 0, y: 0, k: whole() }), touch(), aim.k < 0.99) };
}
