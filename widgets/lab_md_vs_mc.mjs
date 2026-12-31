// Exploratory widget C3: molecular dynamics and Metropolis Monte Carlo on the same two-dimensional energy landscape.
//
// Energies are in units of the landscape (barriers of order 1), k_B = 1, mass 1. Four landscapes:
//   wells      (x^2 - 1)^2 + 1.5 y^2, two equal wells and a barrier of 1
//   three      the Mueller-Brown surface divided by 100: three basins and a curved path between them
//   rough      a shallow bowl with egg-box bumps
//   neck       two open regions joined by a narrow neck: no energy barrier along the axis, only an entropic one
// Dynamics: BAOAB Langevin steps with friction gamma. Monte Carlo: uniform trial moves in a square of half-width delta,
// accepted with min(1, exp(-dU / T)). Each frame gives both the same number of steps, so the same number of energy or
// force evaluations. The exact distribution is computed on a grid.
//
// anywidget shape, export default { render({ model, el }) }, reading only model.get. No dependencies.
// Model keys, optional: fontSize, land, T, gamma, delta, walkers (1 or 100), running.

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

const MB = [[-2, -1, 0, -10, 1, 0], [-1, -1, 0, -10, 0, 0.5], [-1.7, -6.5, 11, -6.5, -0.5, 1.5], [0.15, 0.7, 0.6, 0.7, -1, 1]];
const neckK = (x) => 0.6 + 60 * Math.exp(-(x * x) / 0.09);
// each landscape: energy, gradient, the window drawn, the start, the time step, and the x that divides left from right
const LANDS = {
  wells: { box: [-1.9, 1.9, -1.9, 1.9], start: [-1, 0], dt: 0.05, split: 0,
    U: (x, y) => (x * x - 1) ** 2 + 1.5 * y * y, G: (x, y) => [4 * x * (x * x - 1), 3 * y] },
  three: { box: [-1.7, 1.3, -0.6, 2.2], start: [-0.56, 1.44], dt: 0.02, split: -0.35,
    U: (x, y) => { let s = 0; for (const [A, a, b, c, X, Y] of MB) s += A * Math.exp(a * (x - X) ** 2 + b * (x - X) * (y - Y) + c * (y - Y) ** 2); return s; },
    G: (x, y) => { let g = 0, h = 0; for (const [A, a, b, c, X, Y] of MB) { const e = A * Math.exp(a * (x - X) ** 2 + b * (x - X) * (y - Y) + c * (y - Y) ** 2); g += e * (2 * a * (x - X) + b * (y - Y)); h += e * (b * (x - X) + 2 * c * (y - Y)); } return [g, h]; } },
  rough: { box: [-2.6, 2.6, -2.6, 2.6], start: [-1.5, 1.5], dt: 0.03, split: 0,
    U: (x, y) => 0.25 * (x * x + y * y) + 0.5 * (2 - Math.cos(5 * x) - Math.cos(5 * y)),
    G: (x, y) => [0.5 * x + 2.5 * Math.sin(5 * x), 0.5 * y + 2.5 * Math.sin(5 * y)] },
  neck: { box: [-2.4, 2.4, -2.4, 2.4], start: [-1.2, 0], dt: 0.03, split: 0,
    U: (x, y) => 0.02 * x ** 6 + 0.5 * neckK(x) * y * y,
    G: (x, y) => [0.12 * x ** 5 - 0.5 * y * y * 60 * Math.exp(-(x * x) / 0.09) * 2 * x / 0.09, neckK(x) * y] },
};

// walkers that move by Langevin dynamics or by Metropolis Monte Carlo
class Walkers {
  constructor(kind, land, M, T, rand) {
    Object.assign(this, { kind, L: LANDS[land], M, rand, tried: 0, accepted: 0, cross: 0 });
    this.x = new Float64Array(M); this.y = new Float64Array(M); this.vx = new Float64Array(M); this.vy = new Float64Array(M);
    this.side = new Int8Array(M); this.U = new Float64Array(M); this.g = [];
    for (let i = 0; i < M; i++) {
      [this.x[i], this.y[i]] = this.L.start; this.vx[i] = Math.sqrt(T) * gaussian(rand); this.vy[i] = Math.sqrt(T) * gaussian(rand);
      this.side[i] = this.x[i] > this.L.split ? 1 : -1; this.U[i] = this.L.U(this.x[i], this.y[i]); this.g.push(this.L.G(this.x[i], this.y[i]));
    }
  }
  step(T, gamma, delta) {
    const { L, M, x, y, vx, vy, rand } = this;
    if (this.kind === "md") {
      const dt = L.dt, h = dt / 2, c = Math.exp(-gamma * dt), amp = Math.sqrt(T * (1 - c * c));
      for (let i = 0; i < M; i++) {
        let g = this.g[i];
        vx[i] -= h * g[0]; vy[i] -= h * g[1]; x[i] += h * vx[i]; y[i] += h * vy[i];
        vx[i] = c * vx[i] + amp * gaussian(rand); vy[i] = c * vy[i] + amp * gaussian(rand);
        x[i] += h * vx[i]; y[i] += h * vy[i];
        g = this.g[i] = L.G(x[i], y[i]); vx[i] -= h * g[0]; vy[i] -= h * g[1];
      }
    } else for (let i = 0; i < M; i++) {
      const X = x[i] + delta * (2 * rand() - 1), Y = y[i] + delta * (2 * rand() - 1), u = L.U(X, Y), d = u - this.U[i];
      this.tried++;
      if (d <= 0 || rand() < Math.exp(-d / T)) { x[i] = X; y[i] = Y; this.U[i] = u; this.accepted++; }
    }
    // a crossing counts when a walker is clearly on the other side, 0.3 past the dividing line
    for (let i = 0; i < M; i++) { const s = x[i] - L.split; if (s * this.side[i] < -0.3) { this.side[i] = -this.side[i]; this.cross++; } }
  }
}

// exact density of x and the exact share left of the dividing line, from a grid
function exactX(land, T, nx = 280, ny = 240) {
  const L = LANDS[land], [x0, x1, y0, y1] = L.box, px = 1.5, p = [], xs = []; let z = 0, left = 0;
  const a = x0 - px, b = x1 + px, dx = (b - a) / nx, dy = (y1 - y0 + 2 * px) / ny; let umin = Infinity; const rows = [];
  for (let i = 0; i < nx; i++) { const X = a + (i + 0.5) * dx, r = []; for (let j = 0; j < ny; j++) { const u = L.U(X, y0 - px + (j + 0.5) * dy); r.push(u); if (u < umin) umin = u; } rows.push(r); xs.push(X); }
  for (let i = 0; i < nx; i++) { let s = 0; for (const u of rows[i]) s += Math.exp(-(u - umin) / T); p.push(s); z += s; if (xs[i] < L.split) left += s; }
  return { xs, p: p.map((v) => v / z / dx), left: left / z };
}

// ---------- the widget ----------

function render({ model, el }) {
  const lab = createLab({ model, el }), { get } = lab, NB = 50;
  let md, mc, hMD, hMC, count, steps, exact, bg = null, bgKey = "", trace = new Trace(300);

  lab.button("trapped", () => preset("wells", 0.12, 1, 0.3));
  lab.button("heavy friction", () => preset("wells", 0.3, 20, 0.3));
  lab.button("timid moves", () => preset("wells", 0.3, 1, 0.05));
  lab.button("bold moves", () => preset("wells", 0.12, 1, 2.2));
  lab.button("narrow neck", () => preset("neck", 0.3, 1, 0.4));
  const kT = lab.knob({ label: "temperature T", min: 0.05, max: 1.5, step: 0.01, value: get("T", 0.3), on: clear });
  const kg = lab.knob({ label: "MD: friction γ", min: 0.05, max: 30, log: true, value: get("gamma", 1), show: (v) => String(v), on: clear });
  const kd = lab.knob({ label: "MC: largest move δ", min: 0.02, max: 4, log: true, value: get("delta", 0.4), show: (v) => String(v), on: clear });
  const ks = lab.knob({ label: "steps per frame", min: 1, max: 200, log: true, value: get("steps", 20), show: (v) => String(Math.round(v)) });
  const cL = lab.choice({ label: "landscape", options: [["wells", "two wells"], ["three", "three basins"], ["rough", "rough bowl"], ["neck", "narrow neck"]], value: get("land", "wells"), on: restart });
  const cW = lab.choice({ label: "walkers", options: [[1, "1"], [100, "100"]], value: get("walkers", 1), on: restart });

  const a = lab.cell(), b = lab.cell();
  const cA = lab.canvas(a, 560, 440, "a particle moving by molecular dynamics on the landscape", "Molecular dynamics");
  const cC = lab.canvas(b, 560, 440, "a particle moving by Monte Carlo on the landscape", "Monte Carlo");
  const pH = new Plot(a, { x: [-2, 2], y: [0, 1], xlabel: "x", ylabel: "p(x)" });
  const lH = pH.line({ color: "teal" }), lK = pH.line({ color: "orange" }), lX = pH.line({ color: "red", dash: "8 6", width: 2.2 });
  pH.legend([["MD", "teal"], ["MC", "orange"], ["exact", "red"]]);
  const pT = new Plot(b, { x: [0, 1000], y: [-2, 2], xlabel: "steps", ylabel: "x of one walker" });
  const lA = pT.line({ color: "teal", width: 2 }), lB = pT.line({ color: "orange", width: 1.8 });
  pT.legend([["MD", "teal"], ["MC", "orange"]]);

  function clear() {
    hMD = new Float64Array(NB); hMC = new Float64Array(NB); count = 0; exact = exactX(cL.value, kT.value);
    md.cross = mc.cross = mc.tried = mc.accepted = 0;
  }
  function restart() {
    md = new Walkers("md", cL.value, cW.value, kT.value, Math.random); mc = new Walkers("mc", cL.value, cW.value, kT.value, Math.random);
    steps = 0; trace.clear(); clear();
  }
  function preset(l, T, g, d) { cL.set(l); kT.set(T); kg.set(g); kd.set(d); restart(); lab.setRun(true); lab.redraw(); }
  function advance() {
    const [x0, x1] = LANDS[cL.value].box, put = (w, h) => { for (let i = 0; i < w.M; i++) { const k = Math.floor((w.x[i] - x0) / (x1 - x0) * NB); if (k >= 0 && k < NB) h[k]++; } };
    steps += lab.repeat(Math.round(ks.value), () => { md.step(kT.value, kg.value, kd.value); mc.step(kT.value, kg.value, kd.value); put(md, hMD); put(mc, hMC); count += md.M; });
    trace.push(steps, md.x[0], mc.x[0]);
  }

  function landscape(w, h) {
    const key = cL.value + lab.dark;
    if (key === bgKey) return bg;
    bgKey = key; bg = document.createElement("canvas"); bg.width = w; bg.height = h;
    const c = bg.getContext("2d"), im = c.createImageData(w, h), L = LANDS[cL.value], [x0, x1, y0, y1] = L.box, u = new Float64Array(w * h); let lo = Infinity;
    for (let j = 0; j < h; j++) for (let i = 0; i < w; i++) { const v = L.U(x0 + (i + 0.5) / w * (x1 - x0), y1 - (j + 0.5) / h * (y1 - y0)); u[j * w + i] = v; if (v < lo) lo = v; }
    const near = lab.dark ? [70, 82, 92] : [255, 255, 255], far = lab.dark ? [22, 24, 27] : [176, 190, 198], step = 0.25;
    for (let j = 0; j < h; j++) for (let i = 0; i < w; i++) {
      const k = j * w + i, e = u[k] - lo, t = Math.min(1, e / 2.5), band = Math.floor(e / step);
      const edge = e < 2.6 && ((i + 1 < w && Math.floor((u[k + 1] - lo) / step) !== band) || (j + 1 < h && Math.floor((u[k + w] - lo) / step) !== band));
      for (let q = 0; q < 3; q++) im.data[4 * k + q] = (near[q] + (far[q] - near[q]) * t) * (edge ? (lab.dark ? 1.45 : 0.8) : 1);
      im.data[4 * k + 3] = 255;
    }
    c.putImageData(im, 0, 0);
    return bg;
  }
  const tails = new Map();
  function drawLand(canvas, w, color) {
    const c = canvas.getContext("2d"), W = canvas.width, H = canvas.height, [x0, x1, y0, y1] = w.L.box;
    c.drawImage(landscape(W, H), 0, 0);
    const P = (x, y) => [(x - x0) / (x1 - x0) * W, (y1 - y) / (y1 - y0) * H];
    c.fillStyle = lab.color(color); c.strokeStyle = lab.color(color);
    if (w.M === 1) {
      let t = tails.get(canvas); if (!t || t.w !== w) tails.set(canvas, t = { w, p: [] });
      t.p.push([w.x[0], w.y[0]]); if (t.p.length > 60) t.p.shift();
      c.globalAlpha = 0.45; c.lineWidth = 2; c.beginPath(); t.p.forEach((p, i) => c[i ? "lineTo" : "moveTo"](...P(...p))); c.stroke();
    }
    c.globalAlpha = w.M === 1 ? 1 : 0.7;
    for (let i = 0; i < w.M; i++) { c.beginPath(); c.arc(...P(w.x[i], w.y[i]), w.M === 1 ? 10 : 5, 0, 2 * Math.PI); c.fill(); }
    c.globalAlpha = 1;
  }
  function drawPlots() {
    const [x0, x1] = LANDS[cL.value].box, dx = (x1 - x0) / NB, xs = Array.from({ length: NB }, (_, i) => x0 + (i + 0.5) * dx);
    pH.range([x0, x1], [0, Math.ceil(Math.max(...exact.p) * 1.35 * 5) / 5]);
    lH.set(xs, Array.from(hMD, (v) => (count ? v / count / dx : NaN))); lK.set(xs, Array.from(hMC, (v) => (count ? v / count / dx : NaN))); lX.set(exact.xs, exact.p);
    pT.range(trace.span(300 * Math.max(1, Math.round(ks.value))), [x0, x1]);
    lA.set(trace.t, trace.col(0)); lB.set(trace.t, trace.col(1));
  }
  function caption() {
    const L = LANDS[cL.value], [x0, x1] = L.box, share = (h) => { let l = 0, t = 0; h.forEach((v, i) => { t += v; if (x0 + (i + 0.5) * (x1 - x0) / NB < L.split) l += v; }); return t ? (100 * l / t).toFixed(0) + "%" : "–"; };
    lab.caption(`Share of the time on the left: MD <b>${share(hMD)}</b>, MC <b>${share(hMC)}</b>, exact <b>${(100 * exact.left).toFixed(0)}%</b>. ` +
      `Crossings: MD ${md.cross}, MC ${mc.cross}. MC accepts ${mc.tried ? Math.round(100 * mc.accepted / mc.tried) : 0}% of its moves.`);
  }
  let tick = 0;
  restart();
  return lab.start({ advance, restart, drawAll: (force) => { drawLand(cA, md, "teal"); drawLand(cC, mc, "orange"); if (force || tick++ % 6 === 0) { drawPlots(); caption(); } } });
}

export default { render };
export { Walkers, LANDS, exactX, seeded };
