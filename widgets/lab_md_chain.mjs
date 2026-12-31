// Exploratory widget C2: Langevin dynamics of one bead-spring chain in three dimensions.
//
// Units: k_B T = 1, bead diameter and bond length 1, mass 1. The energy has four terms:
//   bonds       100 (r - 1)^2 between neighbors along the chain
//   bending     kappa (1 - cos theta) at each inner bead, so the persistence length is about kappa bonds
//   pairs       beads two or more bonds apart: a repulsive Lennard-Jones core of height 1 (or e, if larger) and a tail of
//               depth e (in k_B T), cut at 2.5. With "ghost" beads there is no pair term, and the chain is ideal
//   pulling     a force f on the last bead along x, and -f on the first
// Integrator: BAOAB Langevin splitting with friction 0.5 and time step 0.01.
//
// anywidget shape, export default { render({ model, el }) }, reading only model.get. No dependencies.
// Model keys, optional: fontSize, N, e, kappa, f, beads ("solid" or "ghost"), running.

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

const KB = 100, DT = 0.01, GAM = 0.5, CUT2 = 6.25, CORE2 = Math.pow(2, 1 / 3);

class Chain {
  constructor(N, rand) {
    Object.assign(this, { N, rand, e: 0, kappa: 0, f: 0, ghost: false });
    for (const k of ["x", "v", "F"]) this[k] = new Float64Array(3 * N);
    // start as a gently winding line with no overlaps
    for (let i = 0; i < N; i++) { const a = i * 0.5; this.x[3 * i] = i * 0.6; this.x[3 * i + 1] = 1.6 * Math.cos(a); this.x[3 * i + 2] = 1.6 * Math.sin(a); }
    for (let k = 0; k < 3 * N; k++) this.v[k] = gaussian(rand);
    this.forces();
  }
  forces() {
    const { N, x, F, e, kappa, f, ghost } = this;
    F.fill(0);
    for (let i = 0; i < N - 1; i++) {
      const a = 3 * i, b = a + 3, dx = x[b] - x[a], dy = x[b + 1] - x[a + 1], dz = x[b + 2] - x[a + 2];
      const r = Math.sqrt(dx * dx + dy * dy + dz * dz), g = 2 * KB * (r - 1) / r;
      F[a] += g * dx; F[a + 1] += g * dy; F[a + 2] += g * dz; F[b] -= g * dx; F[b + 1] -= g * dy; F[b + 2] -= g * dz;
    }
    if (kappa > 0) for (let i = 1; i < N - 1; i++) {
      const p = 3 * i - 3, q = 3 * i, s = 3 * i + 3;
      const ux = x[q] - x[p], uy = x[q + 1] - x[p + 1], uz = x[q + 2] - x[p + 2], wx = x[s] - x[q], wy = x[s + 1] - x[q + 1], wz = x[s + 2] - x[q + 2];
      const u = 1 / Math.sqrt(ux * ux + uy * uy + uz * uz), w = 1 / Math.sqrt(wx * wx + wy * wy + wz * wz), c = (ux * wx + uy * wy + uz * wz) * u * w;
      // F = kappa grad(cos theta)
      const d = [[ux, wx], [uy, wy], [uz, wz]];
      for (let k = 0; k < 3; k++) {
        const du = kappa * u * (d[k][1] * w - c * d[k][0] * u), dw = kappa * w * (d[k][0] * u - c * d[k][1] * w);
        F[p + k] -= du; F[q + k] += du - dw; F[s + k] += dw;
      }
    }
    if (!ghost) for (let i = 0; i < N - 2; i++) for (let j = i + 2; j < N; j++) {
      const a = 3 * i, b = 3 * j, dx = x[a] - x[b], dy = x[a + 1] - x[b + 1], dz = x[a + 2] - x[b + 2], r2 = dx * dx + dy * dy + dz * dz;
      if (r2 >= CUT2 || (e === 0 && r2 >= CORE2)) continue;
      // the core has height 1, the tail depth e: the force of the core is that of depth 1 inside the minimum
      const i2 = 1 / r2, i6 = i2 * i2 * i2, g = 24 * (r2 < CORE2 ? Math.max(1, e) : e) * i6 * (2 * i6 - 1) * i2;
      F[a] += g * dx; F[a + 1] += g * dy; F[a + 2] += g * dz; F[b] -= g * dx; F[b + 1] -= g * dy; F[b + 2] -= g * dz;
    }
    F[3 * N - 3] += f; F[0] -= f;
  }
  step() {
    const { N, x, v, F, rand } = this, h = 0.5 * DT, c = Math.exp(-GAM * DT), amp = Math.sqrt(1 - c * c);
    for (let k = 0; k < 3 * N; k++) { v[k] += h * F[k]; x[k] += h * v[k]; v[k] = c * v[k] + amp * gaussian(rand); x[k] += h * v[k]; }
    this.forces();
    for (let k = 0; k < 3 * N; k++) v[k] += h * F[k];
  }
  size() {                                                            // squared radius of gyration and end-to-end distance
    const { N, x } = this, m = [0, 0, 0]; let s = 0, r = 0;
    for (let i = 0; i < 3 * N; i++) m[i % 3] += x[i] / N;
    for (let i = 0; i < 3 * N; i++) s += (x[i] - m[i % 3]) ** 2 / N;
    for (let k = 0; k < 3; k++) r += (x[3 * N - 3 + k] - x[k]) ** 2;
    return { rg2: s, r2: r, ext: x[3 * N - 3] - x[0], mean: m };
  }
  contacts() {                                                        // pairs three or more bonds apart and closer than 1.5
    const { N, x } = this; let c = 0;
    for (let i = 0; i < N - 3; i++) for (let j = i + 3; j < N; j++) if ((x[3 * i] - x[3 * j]) ** 2 + (x[3 * i + 1] - x[3 * j + 1]) ** 2 + (x[3 * i + 2] - x[3 * j + 2]) ** 2 < 2.25) c++;
    return c;
  }
  addSeparations(sum) {                                               // squared distance between beads s bonds apart
    const { N, x } = this;
    for (let i = 0; i < N - 1; i++) for (let j = i + 1; j < N; j++) sum[j - i] += ((x[3 * i] - x[3 * j]) ** 2 + (x[3 * i + 1] - x[3 * j + 1]) ** 2 + (x[3 * i + 2] - x[3 * j + 2]) ** 2) / (N - j + i);
  }
}

// mean squared distance across s bonds of an ideal chain with bending energy kappa (1 - cos theta), no force
function idealR2(s, kappa) {
  const c = kappa > 1e-3 ? 1 / Math.tanh(kappa) - 1 / kappa : kappa / 3;   // <cos theta> at one bead
  let z = 0, b1 = 0, b2 = 0;                                          // moments of the bond length, weight r^2 exp(-KB (r-1)^2)
  for (let r = 0.5; r < 1.5; r += 0.002) { const w = r * r * Math.exp(-KB * (r - 1) * (r - 1)); z += w; b1 += w * r; b2 += w * r * r; }
  b1 /= z; b2 /= z;
  let sum = s * b2;
  for (let m = 1; m < s; m++) sum += 2 * (s - m) * b1 * b1 * Math.pow(c, m);
  return sum;
}

// ---------- the widget ----------

function render({ model, el }) {
  const lab = createLab({ model, el }), { get } = lab;
  let ch, sums, count, time, settle, trace = new Trace(300), spin = 0.4, tilt = 0.25, half = 6;

  lab.button("ideal chain", () => preset("ghost", 0, 0, 0));
  lab.button("good solvent", () => preset("solid", 0, 0, 0));
  lab.button("poor solvent", () => preset("solid", 1.5, 0, 0));
  lab.button("stiff, like DNA", () => preset("solid", 0, 20, 0));
  lab.button("pull a globule", () => {                                // collapse it out of sight, then switch the force on
    preset("solid", 1.5, 0, 0); for (let i = 0; i < 9000; i++) ch.step();
    kf.set(6); apply(); lab.redraw();
  });
  const kN = lab.knob({ label: "beads N", min: 10, max: 100, step: 1, value: get("N", 60), digits: 0, on: restart });
  const ke = lab.knob({ label: "attraction ε / k<sub>B</sub>T", min: 0, max: 2.5, step: 0.05, value: get("e", 0), on: apply });
  const kk = lab.knob({ label: "stiffness κ / k<sub>B</sub>T", min: 0, max: 30, step: 0.5, value: get("kappa", 0), digits: 1, on: apply });
  const kf = lab.knob({ label: "pulling force f", min: 0, max: 10, step: 0.1, value: get("f", 0), digits: 1, on: apply });
  const cB = lab.choice({ label: "beads", options: [["solid", "solid"], ["ghost", "pass through each other"]], value: get("beads", "solid"),
    on: (v) => { if (v === "solid") restart(); else apply(); } });

  const left = lab.cell(1), right = lab.cell(1.1);
  const canvas = lab.canvas(left, 600, 560, "a chain of beads in three dimensions"), ctx = canvas.getContext("2d");
  canvas.style.cursor = "grab"; canvas.style.touchAction = "pan-y";
  canvas.addEventListener("pointerdown", (e) => canvas.setPointerCapture(e.pointerId));
  canvas.addEventListener("pointermove", (e) => { if (e.buttons) { spin += e.movementX * 0.01; tilt = clamp(tilt + e.movementY * 0.01, -1.5, 1.5); drawChain(); } });
  const pA = new Plot(right, { x: [0, 100], y: [0, 20], xlabel: "time t", ylabel: "size", height: 200 });
  const lR = pA.line({ color: "orange", width: 2 }), lG = pA.line({ color: "teal", width: 3 });
  pA.legend([["end to end", "orange"], ["radius of gyration", "teal"]]);
  const pB = new Plot(right, { x: [1, 100], y: [0.8, 100], xlabel: "bonds between two beads, s", ylabel: "distance", xlog: true, ylog: true });
  const lI = pB.line({ color: "red", dash: "8 6", width: 2.2 }), lS = pB.line({ color: "teal", width: 3 });
  pB.legend([["measured", "teal"], ["ideal chain, no force", "red"]]);

  function clear() { sums = new Float64Array(ch.N); count = 0; settle = 40; }
  function apply() { ch.e = ke.value; ch.kappa = kk.value; ch.f = kf.value; ch.ghost = cB.value === "ghost"; ch.forces(); clear(); }
  function restart() { ch = new Chain(kN.value, Math.random); time = 0; trace.clear(); half = Math.max(6, 0.3 * ch.N); apply(); }
  function preset(b, e, k, f) { cB.set(b); ke.set(e); kk.set(k); kf.set(f); restart(); lab.setRun(true); lab.redraw(); }

  function advance() {
    const k = lab.repeat(120, () => ch.step());
    time += k * DT; if (settle > 0) settle -= k * DT;
    const s = ch.size();
    if (!Number.isFinite(s.rg2)) return restart();
    trace.push(time, Math.sqrt(s.rg2), Math.sqrt(s.r2));
    if (settle <= 0) { ch.addSeparations(sums); count++; }
    spin += 0.002;
  }
  function drawChain() {
    const { N, x } = ch, w = canvas.width, h = canvas.height, { mean } = ch.size(), P = [];
    const cs = Math.cos(spin), sn = Math.sin(spin), ct = Math.cos(tilt), st = Math.sin(tilt); let reach = 3;
    for (let i = 0; i < N; i++) {
      const a = x[3 * i] - mean[0], b = x[3 * i + 1] - mean[1], c = x[3 * i + 2] - mean[2], X = cs * a + sn * c, Z = -sn * a + cs * c;
      P.push([X, ct * b - st * Z, st * b + ct * Z, i]); reach = Math.max(reach, Math.abs(P[i][0]), Math.abs(P[i][1]) * w / h);
    }
    half += 0.06 * (reach + 1 - half); half = Math.max(half, reach + 0.6);
    const s = w / 2 / half, R = Math.max(2.5, 0.5 * s), teal = lab.color("teal"), orange = lab.color("orange"), card = lab.color("card");
    const T = (p) => [w / 2 + p[0] * s, h / 2 - p[1] * s], far = lab.dark ? "#1e2125" : "#ffffff";
    ctx.fillStyle = lab.color("box"); ctx.fillRect(0, 0, w, h);
    const items = P.map((p) => [p[2], 0, p]); for (let i = 0; i < N - 1; i++) items.push([(P[i][2] + P[i + 1][2]) / 2 - 0.3, 1, P[i], P[i + 1]]);
    items.sort((a, b) => a[0] - b[0]);
    const hex = (i) => { const p = (c) => [1, 3, 5].map((k) => parseInt(c.slice(k, k + 2), 16)), A = p(teal), B = p(orange), t = i / (N - 1); return "#" + A.map((v, k) => Math.round(v + (B[k] - v) * t).toString(16).padStart(2, "0")).join(""); };
    for (const [z, bond, p, q] of items) {
      const col = lab.mix(far, hex(p[3]), 0.72 + 0.28 * clamp(z / (half * 0.7), -1, 1));
      if (bond) { ctx.strokeStyle = col; ctx.lineWidth = Math.max(2, 0.4 * s); ctx.beginPath(); ctx.moveTo(...T(p)); ctx.lineTo(...T(q)); ctx.stroke(); continue; }
      ctx.beginPath(); ctx.arc(...T(p), R, 0, 2 * Math.PI); ctx.fillStyle = col; ctx.fill(); ctx.lineWidth = Math.max(0.8, 0.07 * s); ctx.strokeStyle = card; ctx.stroke();
    }
  }
  function drawPlots() {
    const g = trace.col(0), r = trace.col(1);
    pA.range(trace.span(300).map((v) => Math.round(v)), [0, Math.ceil(Math.max(6, ...r) / 5) * 5]);
    lG.set(trace.t, g); lR.set(trace.t, r);
    const S = [], M = [], I = [];
    for (let s = 1; s < ch.N; s++) { S.push(s); M.push(count ? Math.sqrt(sums[s] / count) : NaN); I.push(Math.sqrt(idealR2(s, ch.kappa))); }
    lS.set(S, M); lI.set(S, I);
  }
  function caption() {
    const s = ch.size(), n = ch.N;
    let t = `R<sub>g</sub> = ${Math.sqrt(s.rg2).toFixed(1)}, against ${Math.sqrt(meanRg2(n, ch.kappa)).toFixed(1)} for the ideal chain. Contacts between distant beads: ${ch.contacts()}.`;
    if (ch.f > 0) t += ` Extension along the force: ${(100 * s.ext / (n - 1)).toFixed(0)}% of the full length.`;
    else if (settle > 0) t += " Relaxing before the averages start.";
    lab.caption(t + " Drag the picture to turn it.");
  }
  let memo = "", rgI = 0;
  function meanRg2(n, k) { if (memo !== n + "," + k) { memo = n + "," + k; rgI = 0; for (let s = 1; s < n; s++) rgI += (n - s) * idealR2(s, k) / (n * n); } return rgI; }
  let tick = 0;
  restart();
  return lab.start({ advance, restart, drawAll: (force) => { drawChain(); if (force || tick++ % 6 === 0) { drawPlots(); caption(); } } });
}

export default { render };
export { Chain, idealR2, seeded };
