// Exploratory widget C5: Monte Carlo of hard disks, with an optional short-ranged stickiness.
//
// Disks of diameter 1 in a periodic box, no overlap allowed. Two disks closer than 1.2 attract with energy -e (in k_B T),
// a square well; e = 0 is the hard-disk fluid, whose only variable is the packing fraction eta = N pi / (4 area).
// One move shifts one disk by a random vector in a square of half-width delta. It is rejected if it makes an overlap and
// otherwise accepted with min(1, exp(-dE)). One sweep is N attempted moves.
// To compress, the box shrinks toward the wanted density after each sweep as far as the closest pair allows.
//
// anywidget shape, export default { render({ model, el }) }, reading only model.get. No dependencies.
// Model keys, optional: fontSize, eta, delta, e, N, view ("gr", "move"), start ("fluid", "crystal"), running.

// ---------- lab kit: synced from scripts/lab_kit.js by scripts/sync_lab_kit.py, edit it there ----------

const PAL = { teal: "#107895", red: "#C8102E", orange: "#e07b00", purple: "#6a3d9a" };
const PAL_DARK = { teal: "#45a9c6", red: "#f05d6f", orange: "#f59f3a", purple: "#b08ad8" };
const SVGNS = "http://www.w3.org/2000/svg";

// small seeded generator (mulberry32), so that tests are reproducible
function seeded(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6D2B79F5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// standard normal number from two uniform ones (Box-Muller)
function gaussian(rand) {
  let u = 0;
  while (u < 1e-12) u = rand();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * rand());
}

const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));

const KIT_CSS = `
.lab-root { --lab-fg: #212529; --lab-soft: #495057; --lab-border: #ced4da; --lab-btn: #f8f9fa; --lab-card: #ffffff;
  --lab-on: #e7f1f4; --lab-grid: #e3e7ea; --lab-box: #f8fafb; --lab-pale: #dfe5e8;
  --lab-teal: ${PAL.teal}; --lab-red: ${PAL.red}; --lab-orange: ${PAL.orange}; --lab-purple: ${PAL.purple};
  color: var(--lab-fg); background: var(--lab-card); border: 1px solid var(--lab-border); border-radius: 10px;
  padding: 0.8em 1em; text-align: left; line-height: 1.4; letter-spacing: normal; font-family: inherit;
  box-sizing: border-box; max-width: 100%; margin: 0.8em 0 1.4em; }
.lab-root.lab-dark { --lab-fg: #e9ecef; --lab-soft: #ced4da; --lab-border: #495057; --lab-btn: #2b3035; --lab-card: #1e2125;
  --lab-on: #1f3a44; --lab-grid: #343a40; --lab-box: #16181b; --lab-pale: #343b41;
  --lab-teal: ${PAL_DARK.teal}; --lab-red: ${PAL_DARK.red}; --lab-orange: ${PAL_DARK.orange}; --lab-purple: ${PAL_DARK.purple}; }
.lab-line { display: flex; flex-wrap: wrap; align-items: center; gap: 0.35em; margin: 0 0 0.6em; }
.lab-run { display: inline-flex; gap: 0.35em; margin-left: auto; }
.lab-btn { font: inherit; color: var(--lab-fg); background: var(--lab-btn); border: 1px solid var(--lab-border);
  border-radius: 999px; padding: 0.12em 0.7em; cursor: pointer; line-height: 1.5; margin: 0; }
.lab-btn:hover { border-color: var(--lab-teal); }
.lab-btn:focus-visible { outline: 2px solid var(--lab-teal); outline-offset: 1px; }
.lab-btn.lab-active { border-color: var(--lab-teal); background: var(--lab-on); font-weight: 600; }
.lab-knobs { display: grid; grid-template-columns: repeat(auto-fit, minmax(10.5em, 1fr)); gap: 0.45em 1.4em; margin: 0 0 0.8em; }
.lab-knob { display: grid; grid-template-columns: 1fr auto; align-items: baseline; min-width: 0; }
.lab-knob input { grid-column: 1 / 3; width: 100%; margin: 0.15em 0 0; accent-color: var(--lab-teal); }
.lab-val { font-variant-numeric: tabular-nums; font-weight: 600; }
.lab-pick { display: flex; flex-wrap: wrap; align-items: center; gap: 0.3em; }
.lab-pick > span { margin-right: 0.3em; }
.lab-seg { display: inline-flex; border: 1px solid var(--lab-border); border-radius: 8px; overflow: hidden; }
.lab-seg button { font: inherit; color: var(--lab-fg); background: var(--lab-btn); border: 0; border-left: 1px solid var(--lab-border);
  padding: 0.1em 0.7em; line-height: 1.5; margin: 0; cursor: pointer; }
.lab-seg button:first-child { border-left: 0; }
.lab-seg button:focus-visible { outline: 2px solid var(--lab-teal); outline-offset: -2px; }
.lab-seg button.lab-active { background: var(--lab-on); color: var(--lab-fg); font-weight: 600; box-shadow: inset 0 -2px 0 var(--lab-teal); }
.lab-body { display: flex; flex-wrap: wrap; gap: 0.6em 1.2em; align-items: flex-start; }
.lab-cell { flex: 1 1 17em; min-width: min(17em, 100%); }
.lab-name { font-weight: 600; margin: 0 0 0.2em; }
.lab-canvas { display: block; width: 100%; height: auto; border: 1px solid var(--lab-border); border-radius: 6px;
  box-sizing: border-box; background: var(--lab-box); }
.lab-plot { display: block; width: 100%; height: auto; margin: 0 0 0.3em; }
.lab-plot text { font-family: inherit; fill: var(--lab-fg); }
.lab-cap { margin: 0.6em 0 0; min-height: 2.8em; font-variant-numeric: tabular-nums; }
.lab-cap b { font-weight: 600; }
`;

function svg(tag, attrs, parent) {
  const e = document.createElementNS(SVGNS, tag);
  for (const k in attrs) e.setAttribute(k, attrs[k]);
  if (parent) parent.appendChild(e);
  return e;
}
function html(tag, cls, parent, inner) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (inner !== undefined) e.innerHTML = inner;
  if (parent) parent.appendChild(e);
  return e;
}

// tick positions at round numbers inside [lo, hi]; powers of ten on a logarithmic axis
function ticks(lo, hi, log, want = 5) {
  const out = [];
  if (log) {
    for (let p = Math.ceil(Math.log10(lo) - 1e-9); p <= Math.log10(hi) + 1e-9; p++) out.push(Math.pow(10, p));
    return out;
  }
  const raw = (hi - lo) / want, mag = Math.pow(10, Math.floor(Math.log10(raw)));
  const stp = [1, 2, 5, 10].map((m) => m * mag).find((s) => s >= raw * 0.999);
  for (let k = Math.ceil(lo / stp - 1e-9); k * stp <= hi + 1e-9 * stp; k++) out.push(Math.abs(k) < 1e-12 ? 0 : +(k * stp).toPrecision(10));
  return out;
}
function tickText(v, log) {
  if (log && (v >= 1e4 || v < 1e-2)) return "10" + String(Math.round(Math.log10(v))).split("").map((c) => "⁰¹²³⁴⁵⁶⁷⁸⁹"[c] || "⁻").join("");
  return String(v).replace("-", "−");
}

// one set of axes with curves and dots, drawn as SVG
class Plot {
  constructor(parent, { x, y, xlabel, ylabel, height = 230, xlog = false, ylog = false, aria = "" }) {
    Object.assign(this, { H: height, xlog, ylog, L: 50, R: 432, T: 32, B: height - 44, series: [] });
    this.root = svg("svg", { viewBox: `0 0 450 ${height}`, class: "lab-plot", role: "img", "aria-label": aria || `${ylabel} against ${xlabel}` }, parent);
    this.id = "lab-clip-" + Math.random().toString(36).slice(2);
    svg("rect", { x: this.L, y: this.T, width: this.R - this.L, height: this.B - this.T },
      svg("clipPath", { id: this.id }, svg("defs", {}, this.root)));
    this.gAxes = svg("g", {}, this.root);
    this.gData = svg("g", { "clip-path": `url(#${this.id})` }, this.root);
    svg("rect", { x: this.L, y: this.T, width: this.R - this.L, height: this.B - this.T, fill: "none", stroke: "var(--lab-border)" }, this.root);
    this.xl = svg("text", { x: this.R, y: this.H - 4, "font-size": 16, "text-anchor": "end" }, this.root);
    this.yl = svg("text", { x: 2, y: 18, "font-size": 16 }, this.root);
    this.gKey = svg("g", {}, this.root);
    this.labels(xlabel, ylabel); this.range(x, y);
  }
  labels(xlabel, ylabel) { this.xl.textContent = xlabel; this.yl.textContent = ylabel; }
  X(v) { const f = this.xlog ? Math.log(v / this.x[0]) / Math.log(this.x[1] / this.x[0]) : (v - this.x[0]) / (this.x[1] - this.x[0]); return this.L + f * (this.R - this.L); }
  Y(v) { const f = this.ylog ? Math.log(v / this.y[0]) / Math.log(this.y[1] / this.y[0]) : (v - this.y[0]) / (this.y[1] - this.y[0]); return this.B - f * (this.B - this.T); }
  range(x, y) {
    const key = [...x, ...y, this.xlog, this.ylog].join();
    if (key === this.key) return;
    this.key = key; this.x = x; this.y = y; this.gAxes.textContent = "";
    for (const v of ticks(x[0], x[1], this.xlog, 5)) {
      const p = this.X(v).toFixed(1);
      svg("line", { x1: p, x2: p, y1: this.T, y2: this.B, stroke: "var(--lab-grid)" }, this.gAxes);
      if (this.X(v) < this.R - 8 || !this.xlog) svg("text", { x: p, y: this.B + 18, "font-size": 15, "text-anchor": "middle" }, this.gAxes).textContent = tickText(v, this.xlog);
    }
    for (const v of ticks(y[0], y[1], this.ylog, 4)) {
      const p = this.Y(v).toFixed(1);
      svg("line", { x1: this.L, x2: this.R, y1: p, y2: p, stroke: "var(--lab-grid)" }, this.gAxes);
      svg("text", { x: this.L - 7, y: +p + 5, "font-size": 15, "text-anchor": "end" }, this.gAxes).textContent = tickText(v, this.ylog);
    }
  }
  // a curve; set(xs, ys) draws it, set([], []) hides it
  line({ color = "teal", width = 2.6, dash = "", opacity = 1, fill = false } = {}) {
    const p = svg("path", { fill: fill ? `var(--lab-${color})` : "none", "fill-opacity": 0.22, stroke: `var(--lab-${color})`, "stroke-width": width,
      "stroke-linejoin": "round", "stroke-opacity": opacity, "stroke-dasharray": dash }, this.gData);
    return { set: (xs, ys) => {
      let d = "", pen = false;
      for (let i = 0; i < xs.length; i++) {
        const X = this.X(xs[i]), Y = this.Y(ys[i]);
        if (!Number.isFinite(X) || !Number.isFinite(Y)) { pen = false; continue; }
        d += (pen ? "L" : "M") + X.toFixed(1) + "," + clamp(Y, -2000, 3000).toFixed(1); pen = true;
      }
      if (fill && d) d += `L${this.X(xs[xs.length - 1]).toFixed(1)},${this.B}L${this.X(xs[0]).toFixed(1)},${this.B}Z`;
      p.setAttribute("d", d);
    } };
  }
  dots({ color = "teal", r = 6, hollow = false } = {}) {
    const g = svg("g", hollow ? { fill: "var(--lab-card)", stroke: `var(--lab-${color})`, "stroke-width": 3 } : { fill: `var(--lab-${color})` }, this.gData);
    return { set: (xs, ys) => {
      while (g.childNodes.length > xs.length) g.removeChild(g.lastChild);
      while (g.childNodes.length < xs.length) svg("circle", { r }, g);
      for (let i = 0; i < xs.length; i++) {
        const c = g.childNodes[i], X = this.X(xs[i]), Y = this.Y(ys[i]), ok = Number.isFinite(X) && Number.isFinite(Y);
        c.setAttribute("cx", ok ? X.toFixed(1) : -99); c.setAttribute("cy", ok ? Y.toFixed(1) : -99);
      }
    } };
  }
  // the key above the axes: [[text, color], ...], the words in the color of the curve
  legend(items) {
    const key = JSON.stringify(items);
    if (key === this.legendKey) return;
    this.legendKey = key; this.gKey.textContent = "";
    const t = svg("text", { x: this.R, y: 18, "font-size": 15, "text-anchor": "end", "font-weight": 600 }, this.gKey);
    items.forEach(([text, color], i) => {
      const s = svg("tspan", { dx: i ? 12 : 0 }, t);
      s.textContent = text; s.style.fill = `var(--lab-${color})`;
    });
  }
}

// a rolling record of the last `max` values of several quantities
class Trace {
  constructor(max = 300) { this.max = max; this.clear(); }
  clear() { this.t = []; this.v = []; }
  push(t, ...vals) { this.t.push(t); this.v.push(vals); if (this.t.length > this.max) { this.t.shift(); this.v.shift(); } }
  col(k) { return this.v.map((r) => r[k]); }
  span(min) { const a = this.t.length ? this.t[0] : 0, b = this.t.length ? this.t[this.t.length - 1] : 0; return [a, Math.max(b, a + min)]; }
}

// the frame every lab shares: buttons, knobs, pictures, plots, one caption, and the loop that runs while it is on screen
function createLab({ model, el }) {
  const get = (k, d) => { try { const v = model.get(k); return v === undefined || v === null ? d : v; } catch (e) { return d; } };
  html("style", null, el).textContent = KIT_CSS;
  const root = html("div", "lab-root", el);
  root.setAttribute("data-prevent-swipe", "");
  root.style.fontSize = get("fontSize", "15px");
  const top = html("div", "lab-line", root), knobs = html("div", "lab-knobs", root), picks = html("div", "lab-line", root);
  picks.style.gap = "0.4em 1.4em"; picks.style.display = "none";
  const body = html("div", "lab-body", root), cap = html("div", "lab-cap", root);
  cap.setAttribute("aria-live", "off");
  const lab = { root, get, dark: false };

  lab.button = (text, fn, parent = top) => {
    const b = html("button", "lab-btn", parent, text); b.type = "button";
    b.addEventListener("click", () => { b.blur(); fn(b); });
    return b;
  };
  // a slider; log: true makes equal distances equal ratios
  lab.knob = ({ label, min, max, step, value, digits = 2, log = false, show, on }) => {
    const box = html("label", "lab-knob", knobs);
    html("span", null, box, label);
    const val = html("span", "lab-val", box), input = html("input", null, box);
    input.type = "range";
    const fwd = (v) => (log ? Math.log(v) : v), back = (u) => (log ? +Math.exp(u).toPrecision(2) : u);
    input.min = fwd(min); input.max = fwd(max); input.step = log ? (fwd(max) - fwd(min)) / 200 : step;
    const k = { value, input, box };
    const print = () => { val.textContent = show ? show(k.value) : k.value.toFixed(digits); };
    k.set = (v) => { k.value = clamp(v, min, max); input.value = fwd(k.value); print(); };
    k.set(value);
    input.addEventListener("input", () => { k.value = clamp(back(+input.value), min, max); print(); if (on) on(k.value); lab.redraw(); });
    input.addEventListener("change", () => input.blur());
    return k;
  };
  // a row of alternatives, one of them on
  lab.choice = ({ label, options, value, on, parent }) => {
    if (!parent) picks.style.display = "";
    const box = html("div", "lab-pick", parent || picks);
    if (label) html("span", null, box, label);
    const seg = html("div", "lab-seg", box), c = { value, box };
    const bs = options.map(([v, text]) => {
      const b = html("button", null, seg, text); b.type = "button";
      b.addEventListener("click", () => { b.blur(); c.set(v); if (on) on(v); lab.redraw(); });
      return [v, b];
    });
    c.set = (v) => { c.value = v; for (const [w, b] of bs) { b.classList.toggle("lab-active", w === v); b.setAttribute("aria-pressed", w === v); } };
    c.set(value);
    return c;
  };
  lab.cell = (grow = 1) => { const c = html("div", "lab-cell", body); c.style.flexGrow = grow; return c; };
  lab.canvas = (parent, w, h, aria, name) => {
    if (name) html("div", "lab-name", parent, name);
    const canvas = html("canvas", "lab-canvas", parent);
    canvas.width = w; canvas.height = h; canvas.setAttribute("role", "img"); canvas.setAttribute("aria-label", aria);
    return canvas;
  };
  lab.caption = (text) => { if (cap.innerHTML !== text) cap.innerHTML = text; };
  lab.color = (name) => (lab.dark ? PAL_DARK : PAL)[name] || getComputedStyle(root).getPropertyValue("--lab-" + name).trim() || "#888888";
  // mix two hex colors, t from 0 to 1
  lab.mix = (a, b, t) => {
    const p = (c) => [1, 3, 5].map((i) => parseInt(c.slice(i, i + 2), 16)), A = p(a), B = p(b);
    return "rgb(" + A.map((v, i) => Math.round(v + (B[i] - v) * clamp(t, 0, 1))).join() + ")";
  };

  let running = get("running", true) !== false, visible = true, alive = true, raf = 0, draw = () => {};
  let bRun = null;
  lab.redraw = () => draw(true);
  lab.setRun = (on) => { running = on; if (bRun) { bRun.textContent = on ? "pause" : "run"; bRun.classList.toggle("lab-active", !on); } };
  // repeat fn up to n times, or until this frame has used its share of time
  lab.repeat = (n, fn, ms = 11) => { const t0 = performance.now(); let k = 0; while (k < n) { fn(); k++; if ((k & 3) === 0 && performance.now() - t0 > ms) break; } return k; };

  // start the loop: advance() once per frame while running and on screen, then drawAll(forced)
  lab.start = ({ advance, drawAll, restart }) => {
    draw = drawAll;
    const run = html("span", "lab-run", top);
    bRun = lab.button("pause", () => lab.setRun(!running), run);
    lab.button("restart", () => { restart(); lab.setRun(true); draw(true); }, run);
    lab.setRun(running);
    const io = typeof IntersectionObserver !== "undefined"
      ? new IntersectionObserver((es) => { visible = es[es.length - 1].isIntersecting; }) : null;
    if (io) io.observe(root);
    const page = document.documentElement;
    const sync = () => { lab.dark = page.classList.contains("dark"); root.classList.toggle("lab-dark", lab.dark); draw(true); };
    const obs = new MutationObserver(sync);
    obs.observe(page, { attributes: true, attributeFilter: ["class"] });
    sync();
    const tick = () => { if (!alive) return; if (running && visible) { advance(); draw(false); } raf = requestAnimationFrame(tick); };
    raf = requestAnimationFrame(tick);
    return () => { alive = false; cancelAnimationFrame(raf); obs.disconnect(); if (io) io.disconnect(); };
  };
  return lab;
}

// ---------- end of the lab kit ----------

// ---------- the simulation, with no DOM ----------

const WELL = 1.2;

class Disks {
  constructor(N, eta, rand) {
    let best = null;
    for (let ny = 2; ny <= 40; ny += 2) { const nx = Math.max(2, Math.round(N / ny)), c = 10 * Math.abs(nx * ny - N) + Math.abs(Math.log(ny * Math.sqrt(3) / 2 / nx)); if (!best || c < best.c) best = { nx, ny, c }; }
    const { nx, ny } = best;
    Object.assign(this, { N: nx * ny, nx, ny, rand, e: 0, tried: 0, accepted: 0 });
    for (const k of ["x", "y", "ux", "uy"]) this[k] = new Float64Array(this.N);   // ux, uy: total displacement
    this.setBox(eta);
    const a = this.Lx / nx;
    for (let j = 0, k = 0; j < ny; j++) for (let i = 0; i < nx; i++, k++) { this.x[k] = (i + 0.5 * (j % 2) + 0.25) * a; this.y[k] = (j + 0.5) * a * Math.sqrt(3) / 2; }
  }
  setBox(eta) { const a = Math.sqrt(Math.PI / (2 * Math.sqrt(3) * eta)); this.eta = eta; this.Lx = this.nx * a; this.Ly = this.ny * a * Math.sqrt(3) / 2; }
  d2(i, X, Y) {
    let dx = Math.abs(X - this.x[i]), dy = Math.abs(Y - this.y[i]);
    if (dx > 0.5 * this.Lx) dx = this.Lx - dx; if (dy > 0.5 * this.Ly) dy = this.Ly - dy;
    return dx * dx + dy * dy;
  }
  // neighbors in the well around (X, Y), or -1 for an overlap
  around(k, X, Y) {
    const w = WELL * WELL, sticky = this.e > 0; let n = 0;
    for (let i = 0; i < this.N; i++) { if (i === k) continue; const r = this.d2(i, X, Y); if (r < 1) return -1; if (sticky && r < w) n++; }
    return n;
  }
  sweep(delta) {
    const { N, x, y, rand, Lx, Ly } = this;
    for (let a = 0; a < N; a++) {
      const k = Math.floor(rand() * N), dx = delta * (2 * rand() - 1), dy = delta * (2 * rand() - 1);
      let X = x[k] + dx, Y = y[k] + dy; X -= Lx * Math.floor(X / Lx); Y -= Ly * Math.floor(Y / Ly);
      this.tried++;
      const n = this.around(k, X, Y);
      if (n < 0) continue;
      if (this.e > 0) { const d = this.e * (this.around(k, x[k], y[k]) - n); if (d > 0 && rand() >= Math.exp(-d)) continue; }
      x[k] = X; y[k] = Y; this.ux[k] += dx; this.uy[k] += dy; this.accepted++;
    }
  }
  scale(eta) { const Lx = this.Lx, Ly = this.Ly; this.setBox(eta); for (let i = 0; i < this.N; i++) { this.x[i] *= this.Lx / Lx; this.y[i] *= this.Ly / Ly; } }
  // one step toward the packing fraction eta: expanding always works, compressing stops at contact
  toward(eta) {
    if (eta <= this.eta) { if (eta < this.eta) this.scale(eta); return; }
    let m = Infinity; this.pairs(3, (i, j, r) => { if (r < m) m = r; });
    this.scale(Math.min(eta, this.eta * Math.max(1, m * m * (1 - 1e-9))));
  }
  pairs(rmax, f) { const R = rmax * rmax; for (let i = 0; i < this.N - 1; i++) for (let j = i + 1; j < this.N; j++) { const r = this.d2(j, this.x[i], this.y[i]); if (r < R) f(i, j, Math.sqrt(r)); } }
  // sixfold order around each disk: |mean of exp(6 i angle)| over the neighbors within 1.5, and the average over disks
  order() {
    const { N } = this, re = new Float64Array(N), im = new Float64Array(N), n = new Uint8Array(N), out = new Float64Array(N); let R = 0, I = 0;
    this.pairs(1.5, (i, j) => {
      let dx = this.x[i] - this.x[j], dy = this.y[i] - this.y[j]; dx -= this.Lx * Math.round(dx / this.Lx); dy -= this.Ly * Math.round(dy / this.Ly);
      const a = 6 * Math.atan2(dy, dx), c = Math.cos(a), s = Math.sin(a);
      for (const k of [i, j]) { re[k] += c; im[k] += s; n[k]++; }
    });
    for (let k = 0; k < N; k++) if (n[k] > 2) { out[k] = Math.hypot(re[k], im[k]) / n[k]; R += re[k] / n[k]; I += im[k] / n[k]; }
    return { local: out, global: Math.hypot(R, I) / N };
  }
}

// ---------- the widget ----------

function render({ model, el }) {
  const lab = createLab({ model, el }), { get } = lab, NB = 100, RM = 4, LAG = 40;
  let sim, hist, frames, settle, sweeps, marks = [], cur, mem = null, ord, scan = null;

  lab.button("dilute", () => preset(0.1, 0.8, 0));
  lab.button("dense fluid", () => preset(0.62, 0.15, 0));
  lab.button("crystal", () => preset(0.76, 0.08, 0, true));
  lab.button("melt it", () => { kp.set(0.62); kd.set(0.15); reset(); lab.setRun(true); lab.redraw(); });
  lab.button("scan δ", () => startScan());
  lab.button("sticky gel", () => preset(0.25, 0.15, 4));
  const kp = lab.knob({ label: "packing fraction η", min: 0.02, max: 0.86, step: 0.01, value: get("eta", 0.62), on: reset });
  const kd = lab.knob({ label: "largest move δ", min: 0.01, max: 3, log: true, value: get("delta", 0.15), show: (v) => String(v), on: () => { scan = null; newMove(); } });
  const ke = lab.knob({ label: "stickiness ε / k<sub>B</sub>T", min: 0, max: 5, step: 0.1, value: get("e", 0), digits: 1, on: (v) => { sim.e = v; reset(); } });
  const ks = lab.knob({ label: "sweeps per frame", min: 1, max: 30, log: true, value: get("sweeps", 3), show: (v) => String(Math.round(v)) });
  const cN = lab.choice({ label: "disks", options: [[64, "64"], [144, "144"], [256, "256"]], value: get("N", 144), on: () => restart() });
  const cV = lab.choice({ label: "plot", options: [["gr", "structure g(r)"], ["move", "which move is best?"]], value: get("view", "gr"), on: chooseView });
  const left = lab.cell(1), right = lab.cell(1.1);
  const canvas = lab.canvas(left, 600, 600, "hard disks in a periodic box"), ctx = canvas.getContext("2d");
  const pA = new Plot(right, { x: [0, 4], y: [0, 3], xlabel: "distance r / σ", ylabel: "g(r)", height: 230 });
  const gr = pA.line({ color: "teal", width: 3 }), old = pA.dots({ color: "teal" }), now = pA.dots({ color: "teal", r: 8, hollow: true });
  const pB = new Plot(right, { x: [0, 300], y: [0, 1], xlabel: "sweeps", ylabel: "sixfold order", height: 190 });
  const lO = pB.line({ color: "purple" }), trace = new Trace(300);

  function newMove() {
    if (cur && cur.n > 3) { marks = marks.filter((m) => Math.abs(Math.log(m[0] / cur.d)) > 0.02); marks.push([cur.d, cur.s / cur.n]); }
    cur = { d: kd.value, s: 0, n: 0 }; mem = null; sim.tried = sim.accepted = 0;
  }
  // measure how far the disks get for a range of move sizes, one dot for each
  function startScan() { scan = [0.02, 0.04, 0.08, 0.15, 0.3, 0.5, 0.8, 1.4, 2.5]; if (cV.value !== "move") { cV.set("move"); chooseView(); } if (ks.value < 10) ks.set(10); kd.set(scan[0]); newMove(); lab.setRun(true); lab.redraw(); }
  function reset() { scan = null; hist = new Float64Array(NB); frames = 0; settle = 100; marks = []; cur = null; newMove(); }
  function restart(crystal = false) {
    // the lattice is the start; for a fluid it is first melted at low density and then compressed
    sim = new Disks(cN.value, crystal ? kp.value : Math.min(kp.value, 0.45), Math.random); sim.e = 0;
    if (!crystal) for (let i = 0; i < 40; i++) sim.sweep(0.5);
    sim.e = ke.value; canvas.height = Math.round(600 * sim.Ly / sim.Lx); sweeps = 0; trace.clear(); reset(); ord = sim.order();
  }
  function preset(eta, d, e, crystal = false) { kp.set(eta); kd.set(d); ke.set(e); restart(crystal); lab.setRun(true); lab.redraw(); }
  function chooseView() {
    const m = cV.value === "move"; pA.key = null; pA.xlog = pA.ylog = m; pA.legendKey = null;
    if (m) { pA.labels("largest move δ", `⟨Δr²⟩ after ${LAG} sweeps`); pA.range([0.01, 3], [1e-3, 100]); pA.legend([["your runs", "teal"]]); }
    else { pA.labels("distance r / σ", "g(r)"); pA.legend([["measured", "teal"]]); }
  }
  function advance() {
    lab.repeat(Math.round(ks.value), () => {
      if (Math.abs(sim.eta - kp.value) > 1e-9) { sim.toward(kp.value); if (Math.abs(sim.eta - kp.value) > 1e-9) { settle = 100; mem = null; } }
      sim.sweep(kd.value); sweeps++; if (settle > 0) { settle--; return; }
      if (!mem) mem = { at: sweeps, ux: sim.ux.slice(), uy: sim.uy.slice() };
      else if (sweeps - mem.at === LAG) {
        let s = 0; for (let i = 0; i < sim.N; i++) s += (sim.ux[i] - mem.ux[i]) ** 2 + (sim.uy[i] - mem.uy[i]) ** 2;
        cur.s += s / sim.N; cur.n++; mem = null;
      }
    });
    if (scan && cur.n >= 6) { scan.shift(); if (scan.length) kd.set(scan[0]); else scan = null; newMove(); }
    ord = sim.order(); trace.push(sweeps, ord.global);
    if (settle > 0) return;
    sim.pairs(Math.min(RM, sim.Lx / 2, sim.Ly / 2), (i, j, r) => { hist[Math.floor(r / RM * NB)]++; }); frames++;
  }
  function rho() { return sim.N / (sim.Lx * sim.Ly); }
  function g(b) { const dr = RM / NB, r0 = b * dr, r1 = r0 + dr; return frames ? 2 * hist[b] / (frames * sim.N * rho() * Math.PI * (r1 * r1 - r0 * r0)) : NaN; }
  function drawBox() {
    const w = canvas.width, h = canvas.height, s = w / sim.Lx, R = 0.5 * s, purple = lab.color("purple"), pale = lab.dark ? "#33424a" : "#d5e3e8";
    ctx.fillStyle = lab.color("box"); ctx.fillRect(0, 0, w, h); ctx.strokeStyle = lab.color("card"); ctx.lineWidth = Math.max(0.8, R * 0.08);
    for (let i = 0; i < sim.N; i++) {
      const x = sim.x[i] * s, y = h - sim.y[i] * s; ctx.fillStyle = lab.mix(pale, purple, (ord.local[i] - 0.35) / 0.6);
      for (const ox of [0, x < R ? w : x > w - R ? -w : 0]) for (const oy of [0, y < R ? h : y > h - R ? -h : 0]) { ctx.beginPath(); ctx.arc(x + ox, y + oy, R, 0, 2 * Math.PI); ctx.fill(); ctx.stroke(); }
    }
  }
  function drawPlots() {
    if (cV.value === "gr") {
      old.set([], []); now.set([], []);
      const xs = [], ys = [], rm = Math.min(RM, sim.Lx / 2, sim.Ly / 2); for (let b = 0; (b + 1) * RM / NB <= rm; b++) { xs.push((b + 0.5) * RM / NB); ys.push(g(b)); }
      pA.range([0, RM], [0, frames > 10 ? clamp(Math.ceil(Math.max(...ys) + 0.2), 2, 30) : 3]); gr.set(xs, ys);
    } else { gr.set([], []); old.set(marks.map((m) => m[0]), marks.map((m) => m[1])); now.set(cur.n ? [cur.d] : [], cur.n ? [cur.s / cur.n] : []); }
    pB.range(trace.span(300), [0, 1]); lO.set(trace.t, trace.col(0));
  }
  function caption() {
    const acc = sim.tried ? 100 * sim.accepted / sim.tried : 0;
    let s = `${acc.toFixed(acc < 1 ? 1 : 0)}% of the moves are accepted. `;
    if (Math.abs(sim.eta - kp.value) > 1e-3) s += `Compressing: η = ${sim.eta.toFixed(3)} so far, held up by the closest pair. `;
    else if (cV.value === "move") s += cur.n ? `With δ = ${cur.d} a disk moves √⟨Δr²⟩ = ${Math.sqrt(cur.s / cur.n).toFixed(2)} in ${LAG} sweeps. ${scan ? "Scanning. " : "Change δ to add a dot. "}` : "Measuring how far the disks get. ";
    else if (ke.value === 0 && frames > 20) { const c = 1.5 * g(25) - 0.5 * g(26); s += `Pressure from the contact value: p / nk<sub>B</sub>T = 1 + 2η g(σ) = ${(1 + 2 * sim.eta * c).toFixed(1)}. `; }
    lab.caption(s + "Purple disks have neighbors in a hexagon.");
  }
  let tick = 0;
  chooseView(); restart(get("start", "fluid") === "crystal");
  return lab.start({ advance, restart: () => restart(false), drawAll: (force) => { drawBox(); if (force || tick++ % 5 === 0) { drawPlots(); caption(); } } });
}

export default { render };
export { Disks, seeded };
