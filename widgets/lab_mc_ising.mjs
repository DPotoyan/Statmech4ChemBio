// Exploratory widget C4: Monte Carlo of the two-dimensional Ising model with four kinds of moves.
//
// H = -J sum_<ij> s_i s_j - h sum_i s_i on an L x L lattice with periodic boundaries, |J| = k_B = 1. J = +1 favors equal
// neighbors, J = -1 opposite ones. The moves, all of which keep the Boltzmann distribution:
//   metropolis  flip one spin with probability min(1, exp(-dE / T))
//   heat        heat bath: redraw one spin from its distribution given its neighbors
//   swap        Kawasaki: exchange two neighboring spins, accepted as in Metropolis; the magnetization never changes
//   cluster     Wolff: grow a cluster with bond probability 1 - exp(-2 / T) and flip it, accepting the field part with
//               min(1, exp(-dE_h / T))
// One sweep is L^2 attempted single moves, or the number of clusters that touches L^2 spins on average.
//
// anywidget shape, export default { render({ model, el }) }, reading only model.get. No dependencies.
// Model keys, optional: fontSize, L, T, h, J, move, view ("order", "energy", "loop"), running.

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

const TC = 2 / Math.log(1 + Math.SQRT2);

// exact magnetization of the infinite lattice at h = 0 (Onsager, Yang)
function exactM(T) { return T >= TC ? 0 : Math.pow(1 - Math.pow(Math.sinh(2 / T), -4), 1 / 8); }
// exact energy per spin of the infinite lattice at h = 0 (Onsager); K1 from the arithmetic-geometric mean
function exactE(T) {
  const k = 2 * Math.sinh(2 / T) / Math.cosh(2 / T) ** 2; let a = 1, b = Math.sqrt(Math.max(1e-14, 1 - k * k));
  for (let i = 0; i < 40 && Math.abs(a - b) > 1e-14; i++) [a, b] = [(a + b) / 2, Math.sqrt(a * b)];
  return -(1 / Math.tanh(2 / T)) * (1 + (2 * Math.tanh(2 / T) ** 2 - 1) * (1 / a));   // (2/pi) K1 = 1 / agm
}

class Ising {
  constructor(L, J, h, up, rand) {
    Object.assign(this, { L, N: L * L, J, h, rand, tried: 0, accepted: 0 });
    this.s = new Int8Array(this.N); this.fill(up);
  }
  fill(up) {
    const { N, s, rand } = this, k = Math.round(up * N);
    for (let i = 0; i < N; i++) s[i] = i < k ? 1 : -1;
    for (let i = N - 1; i > 0; i--) { const j = Math.floor(rand() * (i + 1)), t = s[i]; s[i] = s[j]; s[j] = t; }
    this.measure();
  }
  nb(k, d) {                                                          // neighbor of site k: right, left, down, up
    const { L, N } = this;
    if (d === 0) return (k + 1) % L ? k + 1 : k + 1 - L;
    if (d === 1) return k % L ? k - 1 : k - 1 + L;
    if (d === 2) return k + L < N ? k + L : k + L - N;
    return k >= L ? k - L : k - L + N;
  }
  field(k) { const { s } = this; return s[this.nb(k, 0)] + s[this.nb(k, 1)] + s[this.nb(k, 2)] + s[this.nb(k, 3)]; }
  measure() {
    const { L, N, s, J } = this; let E = 0, M = 0, A = 0;
    for (let k = 0; k < N; k++) { E -= J * s[k] * (s[this.nb(k, 0)] + s[this.nb(k, 2)]); M += s[k]; A += ((k % L + Math.floor(k / L)) % 2 ? -1 : 1) * s[k]; }
    this.E = E - this.h * M; this.M = M; this.A = A;                  // A: staggered magnetization, the order for J = -1
  }
  flip(k) {
    const v = this.s[k], sg = (k % this.L + Math.floor(k / this.L)) % 2 ? -1 : 1;
    this.E += 2 * v * (this.J * this.field(k) + this.h); this.s[k] = -v; this.M -= 2 * v; this.A -= 2 * v * sg;
  }
  sweep(move, T) {
    const { N, s, J, h, rand } = this;
    if (move === "cluster") {
      // the number of clusters in a sweep is fixed beforehand: stopping when N spins are reached would favor large clusters
      if (!this.plan || this.plan.T !== T || this.plan.left === 0) { const q = this.plan && this.plan.T === T ? this.plan : null; this.plan = { T, k: q ? Math.max(1, Math.round(N * q.n / q.size)) : 5, left: q ? 200 : 20, n: 0, size: 0 }; }
      const q = this.plan; for (let i = 0; i < q.k; i++) { q.size += this.cluster(T); q.n++; } q.left--;
      return;
    }
    for (let a = 0; a < N; a++) {
      const k = Math.floor(rand() * N); this.tried++;
      if (move === "swap") {
        const q = this.nb(k, Math.floor(rand() * 4));
        if (s[k] === s[q]) continue;
        const E0 = this.E; this.flip(k); this.flip(q);
        if (this.E <= E0 || rand() < Math.exp(-(this.E - E0) / T)) this.accepted++; else { this.flip(k); this.flip(q); }
        continue;
      }
      const d = 2 * s[k] * (J * this.field(k) + h);
      if (move === "heat" ? rand() < 1 / (1 + Math.exp(d / T)) : d <= 0 || rand() < Math.exp(-d / T)) { this.flip(k); this.accepted++; }
    }
  }
  cluster(T) {
    const { N, s, J, h, rand } = this, p = 1 - Math.exp(-2 / T), k0 = Math.floor(rand() * N);
    if (!this.mark || this.mark.length !== N) { this.mark = new Uint32Array(N); this.stamp = 0; }
    const mark = this.mark, id = ++this.stamp, list = [k0]; mark[k0] = id; let sum = 0;
    for (let i = 0; i < list.length; i++) {
      const k = list[i]; sum += s[k];
      for (let d = 0; d < 4; d++) { const q = this.nb(k, d); if (mark[q] !== id && J * s[k] * s[q] > 0 && rand() < p) { mark[q] = id; list.push(q); } }
    }
    this.tried++;
    const dE = 2 * h * sum;
    if (dE <= 0 || rand() < Math.exp(-dE / T)) { this.accepted++; for (const k of list) this.flip(k); }
    return list.length;
  }
}

// ---------- the widget ----------

function render({ model, el }) {
  const lab = createLab({ model, el }), { get } = lab;
  let sim, sweeps, stat, img, trace = new Trace(300), pts = [], loop = null, scan = null, path = [];

  lab.button("critical point", () => preset({ T: +TC.toFixed(3), move: "cluster" }));
  lab.button("quench", () => { preset({ T: 1.2, move: "metropolis" }); });
  lab.button("oil and water", () => preset({ T: 1.3, move: "swap", up: 0.35 }));
  lab.button("antiferromagnet", () => preset({ T: 1.5, J: -1, move: "metropolis" }));
  lab.button("sweep the field", () => startLoop());
  lab.button("scan T", () => startScan());
  const kT = lab.knob({ label: "temperature T", min: 0.5, max: 5, step: 0.01, value: get("T", 2.27), on: () => { scan = null; settle(); } });
  const kh = lab.knob({ label: "field h", min: -2, max: 2, step: 0.02, value: get("h", 0), on: (v) => { loop = scan = null; sim.h = v; sim.measure(); settle(); } });
  const ku = lab.knob({ label: "spins up at the start", min: 0, max: 1, step: 0.05, value: get("up", 0.5), show: (v) => Math.round(100 * v) + "%", on: restart });
  const ks = lab.knob({ label: "sweeps per frame", min: 1, max: 50, log: true, value: get("sweeps", 2), show: (v) => String(Math.round(v)) });
  const cM = lab.choice({ label: "move", options: [["metropolis", "Metropolis"], ["heat", "heat bath"], ["cluster", "cluster"], ["swap", "swap"]], value: get("move", "metropolis"), on: settle });
  const cJ = lab.choice({ label: "coupling", options: [[1, "J = +1"], [-1, "J = −1"]], value: get("J", 1), on: restart });
  const cL = lab.choice({ label: "side L", options: [[32, "32"], [64, "64"], [128, "128"]], value: get("L", 64), on: restart });
  const cV = lab.choice({ label: "plot", options: [["order", "order"], ["energy", "energy"], ["loop", "against h"]], value: get("view", "order"), on: chooseView });

  const left = lab.cell(1), right = lab.cell(1.1);
  const canvas = lab.canvas(left, 64, 64, "the lattice of spins"), ctx = canvas.getContext("2d");
  canvas.style.imageRendering = "pixelated"; canvas.style.aspectRatio = "1";
  const pA = new Plot(right, { x: [0, 300], y: [-1, 1], xlabel: "sweeps", ylabel: "per spin", height: 200 });
  const lE = pA.line({ color: "orange", width: 2 }), lM = pA.line({ color: "teal", width: 2.4 });
  const pB = new Plot(right, { x: [0.5, 5], y: [0, 1.05], xlabel: "temperature T", ylabel: "" });
  const exact = pB.line({ color: "red", dash: "8 6", width: 2.2 }), track = pB.line({ color: "teal", width: 2.4 });
  const old = pB.dots({ color: "teal", r: 6 }), now = pB.dots({ color: "teal", r: 8, hollow: true });

  const order = () => (cJ.value > 0 ? sim.M : sim.A) / sim.N;
  // keep the finished measurement as a dot, then start a new one after 50 sweeps
  function settle() {
    if (stat && stat.n > 100 && stat.h === 0 && stat.J === cJ.value && stat.move !== "swap") { pts.push([stat.T, stat.m / stat.n, stat.e / stat.n]); if (pts.length > 80) pts.shift(); }
    stat = { T: kT.value, h: kh.value, J: cJ.value, move: cM.value, wait: 50, n: 0, m: 0, e: 0 };
    if (sim) { sim.tried = sim.accepted = 0; }
  }
  function restart() {
    if (sim && (sim.L !== cL.value || sim.J !== cJ.value)) { pts = []; stat = null; }
    sim = new Ising(cL.value, cJ.value, kh.value, ku.value, Math.random);
    canvas.width = canvas.height = sim.L; img = ctx.createImageData(sim.L, sim.L);
    sweeps = 0; trace.clear(); path = []; loop = scan = null; settle();
    pA.legendKey = null; pA.legend([[cJ.value > 0 ? "magnetization" : "staggered magnetization", "teal"], ["energy", "orange"]]);
    chooseView();
  }
  function preset({ T, J = 1, move, up = 0.5 }) {
    kT.set(T); kh.set(0); ku.set(up); cJ.set(J); cM.set(move); if (cV.value === "loop") cV.set("order");
    restart(); lab.setRun(true); lab.redraw();
  }
  function startLoop() {
    cJ.set(1); if (cM.value === "swap" || cM.value === "cluster") cM.set("metropolis");
    if (kT.value > 3 || kT.value < 1.2) kT.set(1.7);
    cV.set("loop"); kh.set(1.5); restart(); sim.fill(1); loop = { h: 1.5, dir: -1, turns: 0 }; lab.setRun(true); lab.redraw();
  }
  // run through the temperatures from high to low, one dot for each
  function startScan() {
    const T = []; for (let t = 4; t > 1.2; t -= t < 2.75 && t > 1.95 ? 0.08 : 0.25) T.push(+t.toFixed(2));
    kh.set(0); if (cM.value === "swap") cM.set("metropolis"); if (cV.value === "loop") cV.set("order"); if (ks.value < 10) ks.set(10);
    kT.set(T[0]); restart(); scan = T; lab.setRun(true); lab.redraw();
  }
  function chooseView() {
    pB.legendKey = null;
    const v = cV.value;
    if (v === "loop") { pB.labels("field h", "magnetization"); pB.range([-1.6, 1.6], [-1.05, 1.05]); pB.legend([["path of the last sweep", "teal"]]); }
    else {
      pB.labels("temperature T", v === "order" ? (cJ.value > 0 ? "⟨|m|⟩" : "staggered ⟨|m|⟩") : "⟨E⟩ / N"); pB.range([0.5, 5], v === "order" ? [0, 1.05] : [-2.05, 0]);
      pB.legend([["your runs", "teal"], ["exact, infinite L", "red"]]);
    }
  }

  function advance() {
    lab.repeat(loop ? 1 : Math.round(ks.value), () => {
      sim.sweep(cM.value, kT.value); sweeps++;
      if (stat.wait > 0) stat.wait--; else { stat.n++; stat.m += Math.abs(order()); stat.e += sim.E / sim.N; }
      trace.push(sweeps, order(), sim.E / sim.N);
    });
    if (scan && stat.n >= 300) { scan.shift(); if (scan.length) kT.set(scan[0]); else scan = null; settle(); }
    if (loop) {
      path.push([loop.h, sim.M / sim.N]);
      loop.h += 0.01 * loop.dir;
      if (Math.abs(loop.h) >= 1.5) { loop.dir = -loop.dir; if (++loop.turns === 2) { loop = null; kh.set(0); sim.h = 0; sim.measure(); settle(); lab.setRun(false); return; } }
      sim.h = loop.h; sim.measure(); kh.set(loop.h);
    } else if (cV.value === "loop") { path.push([kh.value, sim.M / sim.N]); if (path.length > 800) path.shift(); }
  }
  function drawSpins() {
    const up = lab.dark ? [69, 169, 198] : [16, 120, 149], dn = lab.dark ? [43, 48, 53] : [228, 233, 236], d = img.data, s = sim.s;
    for (let k = 0; k < s.length; k++) { const c = s[k] > 0 ? up : dn; d[4 * k] = c[0]; d[4 * k + 1] = c[1]; d[4 * k + 2] = c[2]; d[4 * k + 3] = 255; }
    ctx.putImageData(img, 0, 0);
  }
  function drawPlots() {
    const e = trace.col(1), lo = Math.min(-2, ...e);
    pA.range(trace.span(300), [Math.floor(lo * 2) / 2, 1]);
    lM.set(trace.t, trace.col(0)); lE.set(trace.t, e);
    const xs = [], ys = [], v = cV.value;
    if (v === "loop") { exact.set([], []); old.set([], []); now.set([sim.h], [sim.M / sim.N]); track.set(path.map((p) => p[0]), path.map((p) => p[1])); return; }
    track.set([], []);
    for (let T = 0.5; T <= 5; T += T > 2.1 && T < 2.4 ? 0.004 : 0.03) { xs.push(T); ys.push(v === "order" ? exactM(T) : exactE(T)); }
    exact.set(xs, ys); const c = v === "order" ? 1 : 2;
    old.set(pts.map((p) => p[0]), pts.map((p) => p[c]));
    now.set(stat.n && stat.h === 0 && stat.move !== "swap" ? [stat.T] : [], stat.n ? [(v === "order" ? stat.m : stat.e) / stat.n] : []);
  }
  function caption() {
    const acc = sim.tried ? 100 * sim.accepted / sim.tried : 0;
    let s = `Sweep ${sweeps}. `;
    if (cM.value === "cluster") s += "Each move flips a whole cluster, so none is wasted. "; else s += `${acc.toFixed(acc < 1 ? 1 : 0)}% of the moves are accepted. `;
    if (stat.n > 0) s += `Averages over ${stat.n} sweeps: ⟨|m|⟩ = ${(stat.m / stat.n).toFixed(3)}, ⟨E⟩/N = ${(stat.e / stat.n).toFixed(3).replace("-", "−")}. `;
    if (loop) s += "The field goes down and comes back; the magnetization lags behind. ";
    else if (scan) s += `Scanning T, ${scan.length} to go. `;
    else if (cM.value === "swap") s += "Swaps keep the number of up spins fixed: the two phases can only separate. ";
    else if (cV.value !== "loop") s += "Move T and the last run stays on the plot as a dot. ";
    lab.caption(s);
  }
  let tick = 0;
  restart();
  return lab.start({ advance, restart, drawAll: (force) => { drawSpins(); if (force || tick++ % 5 === 0) { drawPlots(); caption(); } } });
}

export default { render };
export { Ising, exactM, exactE, TC, seeded };
