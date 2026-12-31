// Exploratory widget C6: folding a lattice protein with Monte Carlo, the HP model of Lau and Dill (1989).
//
// A chain of hydrophobic (H) and polar (P) beads walks on the square lattice without crossing itself. Each pair of H beads
// on neighboring sites that are not neighbors along the chain lowers the energy by 1. k_B = 1.
// Moves: turning an end, flipping a corner, turning a crankshaft, and pivoting one side of the chain about a bead (one move
// in five). Each proposal is as likely as its reverse, and is accepted with min(1, exp(-dE / T)) if no site is used twice.
// The benchmark sequences and their lowest energies are those of Unger and Moult, J. Mol. Biol. 231, 75 (1993).
//
// anywidget shape, export default { render({ model, el }) }, reading only model.get. No dependencies.
// Model keys, optional: fontSize, T, seq ("20", "24", "25", "36"), view ("visits", "melt"), running.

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

const SEQS = { 20: ["HPHPPHHPHPPHPHHPPHPH", -9], 24: ["HHPPHPPHPPHPPHPPHPPHPPHH", -9], 25: ["PPHPPHHPPPPHHPPPPHHPPPPHH", -8],
  36: ["PPPHHPPHHPPPPPHHHHHHHPPHHPPPPHHPPHPP", -14] };
const DIR = [[1, 0], [0, 1], [-1, 0], [0, -1]], G = 512;              // sites live on a G x G torus, much larger than the chain

class Protein {
  constructor(seq, rand) {
    this.h = Uint8Array.from(seq, (c) => (c === "H" ? 1 : 0)); this.N = seq.length; this.rand = rand; this.grid = new Int16Array(G * G);
    this.x = new Int32Array(this.N); this.y = new Int32Array(this.N); this.nx = new Int32Array(this.N); this.ny = new Int32Array(this.N);
    this.tried = this.accepted = 0; this.line();
  }
  at(x, y) { return (x & (G - 1)) * G + (y & (G - 1)); }
  line() { this.grid.fill(0); for (let i = 0; i < this.N; i++) { this.x[i] = i; this.y[i] = 0; this.grid[this.at(i, 0)] = i + 1; } this.E = this.energy(); }
  energy() {
    let c = 0;
    for (let i = 0; i < this.N; i++) if (this.h[i]) for (const [a, b] of DIR) { const j = this.grid[this.at(this.x[i] + a, this.y[i] + b)] - 1; if (j > i + 1 && this.h[j]) c++; }
    return -c;
  }
  contacts() { const out = []; for (let i = 0; i < this.N; i++) if (this.h[i]) for (const [a, b] of DIR) { const j = this.grid[this.at(this.x[i] + a, this.y[i] + b)] - 1; if (j > i + 1 && this.h[j]) out.push([i, j]); } return out; }
  // put beads lo..hi at nx, ny; undone if a site is taken or the move is rejected
  attempt(lo, hi, T) {
    const { x, y, nx, ny, grid } = this, E0 = this.E; let ok = true, k = lo;
    for (let i = lo; i <= hi; i++) grid[this.at(x[i], y[i])] = 0;
    for (; k <= hi; k++) { const g = this.at(nx[k], ny[k]); if (grid[g]) { ok = false; break; } grid[g] = k + 1; }
    if (ok) {
      for (let i = lo; i <= hi; i++) { let t = x[i]; x[i] = nx[i]; nx[i] = t; t = y[i]; y[i] = ny[i]; ny[i] = t; }
      const E = this.energy();
      if (E <= E0 || this.rand() < Math.exp(-(E - E0) / T)) { this.E = E; this.accepted++; return true; }
      for (let i = lo; i <= hi; i++) grid[this.at(x[i], y[i])] = 0;
      for (let i = lo; i <= hi; i++) { x[i] = nx[i]; y[i] = ny[i]; }
    } else for (let i = lo; i < k; i++) grid[this.at(nx[i], ny[i])] = 0;
    for (let i = lo; i <= hi; i++) grid[this.at(x[i], y[i])] = i + 1;
    return false;
  }
  move(T) {
    const { N, x, y, nx, ny, rand } = this; this.tried++;
    if (rand() < 0.2) {                                               // pivot: one side of the chain turns or is reflected
      const p = 1 + Math.floor(rand() * (N - 2)), op = Math.floor(rand() * 4), head = rand() < 0.5, lo = head ? 0 : p + 1, hi = head ? p - 1 : N - 1;
      for (let i = lo; i <= hi; i++) { const a = x[i] - x[p], b = y[i] - y[p]; const q = op === 0 ? [-b, a] : op === 1 ? [b, -a] : op === 2 ? [-a, -b] : [a, -b]; nx[i] = x[p] + q[0]; ny[i] = y[p] + q[1]; }
      return this.attempt(lo, hi, T);
    }
    const i = Math.floor(rand() * N);
    if (i === 0 || i === N - 1) {                                     // end: any of the four sites around the next bead
      const j = i ? N - 2 : 1, [a, b] = DIR[Math.floor(rand() * 4)]; nx[i] = x[j] + a; ny[i] = y[j] + b;
      return this.attempt(i, i, T);
    }
    if (rand() < 0.5 || i > N - 3) {                                  // corner: the bead jumps across the diagonal
      if (x[i - 1] === x[i + 1] || y[i - 1] === y[i + 1]) return false;
      nx[i] = x[i - 1] + x[i + 1] - x[i]; ny[i] = y[i - 1] + y[i + 1] - y[i];
      return this.attempt(i, i, T);
    }
    const j = i + 1;                                                  // crankshaft: beads i, i + 1 of a U turn over
    if (Math.abs(x[i - 1] - x[j + 1]) + Math.abs(y[i - 1] - y[j + 1]) !== 1) return false;
    nx[i] = 2 * x[i - 1] - x[i]; ny[i] = 2 * y[i - 1] - y[i]; nx[j] = 2 * x[j + 1] - x[j]; ny[j] = 2 * y[j + 1] - y[j];
    return this.attempt(i, j, T);
  }
  rg() { const { N, x, y } = this; let a = 0, b = 0, s = 0; for (let i = 0; i < N; i++) { a += x[i] / N; b += y[i] / N; } for (let i = 0; i < N; i++) s += ((x[i] - a) ** 2 + (y[i] - b) ** 2) / N; return Math.sqrt(s); }
}

// ---------- the widget ----------

function render({ model, el }) {
  const lab = createLab({ model, el }), { get } = lab;
  let p, mutated, best, bestT, moves, visits, stat, melt = [], anneal = null, view = null, trace = new Trace(400);

  lab.button("unfolded", () => { kT.set(2); anneal = null; settle(); lab.setRun(true); lab.redraw(); });
  lab.button("quench", () => { view = null; p.line(); kT.set(0.15); anneal = null; fresh(); lab.setRun(true); lab.redraw(); });
  lab.button("anneal", () => { kT.set(1.2); fresh(); anneal = { hold: 0 }; lab.setRun(true); lab.redraw(); });
  const kT = lab.knob({ label: "temperature T", min: 0.1, max: 2, step: 0.01, value: get("T", 0.5), on: () => { anneal = null; settle(); } });
  const ks = lab.knob({ label: "moves per frame", min: 10, max: 10000, log: true, value: get("moves", 1000), show: (v) => String(Math.round(v)) });
  const cS = lab.choice({ label: "chain", options: [["20", "20 beads"], ["24", "24"], ["25", "25"], ["36", "36"]], value: String(get("seq", "20")), on: restart });
  const cV = lab.choice({ label: "plot", options: [["visits", "energies visited"], ["melt", "melting curve"]], value: get("view", "visits"), on: chooseView });
  const left = lab.cell(1), right = lab.cell(1.1);
  const canvas = lab.canvas(left, 600, 560, "a chain of beads on the square lattice; click a bead to change its kind"), ctx = canvas.getContext("2d");
  canvas.style.cursor = "pointer";
  canvas.addEventListener("click", (ev) => {
    const r = canvas.getBoundingClientRect(), X = (ev.clientX - r.left) / r.width * canvas.width, Y = (ev.clientY - r.top) / r.height * canvas.height;
    for (let i = 0; i < p.N; i++) { const [a, b] = place(i); if (Math.hypot(a - X, b - Y) < view.s * 0.5) { p.h[i] ^= 1; p.E = p.energy(); mutated = true; melt = []; stat = null; fresh(); lab.redraw(); return; } }
  });
  const pA = new Plot(right, { x: [0, 1], y: [-10, 0], xlabel: "thousand moves", ylabel: "energy", height: 200 });
  const lB = pA.line({ color: "red", dash: "8 6", width: 2.2 }), lE = pA.line({ color: "teal", width: 2 });
  const pB = new Plot(right, { x: [-10, 0], y: [0, 1], xlabel: "energy", ylabel: "share of the time" });
  const bars = pB.line({ color: "teal", fill: true, width: 2 }), old = pB.dots({ color: "teal" }), now = pB.dots({ color: "teal", r: 8, hollow: true });

  const floor = () => (mutated ? Math.min(best, -1) : SEQS[cS.value][1]) - 1;
  function settle() {
    if (stat && stat.n > 200) { melt.push([stat.T, stat.e / stat.n]); if (melt.length > 80) melt.shift(); }
    stat = { T: kT.value, n: 0, e: 0, wait: 500 }; visits = new Float64Array(60); p.tried = p.accepted = 0;
  }
  function fresh() { best = p.E; bestT = 0; moves = 0; trace.clear(); settle(); }
  function restart() { p = new Protein(SEQS[cS.value][0], Math.random); mutated = false; melt = []; stat = null; anneal = null; view = null; fresh(); chooseView(); }
  function chooseView() {
    pB.key = null; pB.legendKey = null;
    if (cV.value === "melt") { pB.labels("temperature T", "⟨E⟩"); pB.legend([["your runs", "teal"]]); } else { pB.labels("energy", "share of the time"); pB.legend([["at this temperature", "teal"]]); }
  }
  function advance() {
    const n = Math.round(ks.value), T = kT.value;
    lab.repeat(Math.ceil(n / 10), () => {
      for (let k = 0; k < 10; k++) { p.move(T); visits[-p.E]++; if (p.E < best) { best = p.E; bestT = moves + k + 1; } }
      moves += 10;
      if (stat.wait > 0) { if (--stat.wait === 0) visits.fill(0); } else { stat.n++; stat.e += p.E; }
    });
    trace.push(moves / 1000, p.E);
    if (anneal && ++anneal.hold === 30) { anneal.hold = 0; if (T <= 0.151) anneal = null; else { kT.set(+Math.max(0.15, T * 0.93).toFixed(2)); settle(); } }
  }
  const place = (i) => [300 + (p.x[i] - view.x) * view.s, 280 - (p.y[i] - view.y) * view.s];
  function drawChain() {
    let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
    for (let i = 0; i < p.N; i++) { x0 = Math.min(x0, p.x[i]); x1 = Math.max(x1, p.x[i]); y0 = Math.min(y0, p.y[i]); y1 = Math.max(y1, p.y[i]); }
    const w = { x: (x0 + x1) / 2, y: (y0 + y1) / 2, s: Math.min(62, 600 / (x1 - x0 + 2), 560 / (y1 - y0 + 2)) };
    if (!view || !p.accepted) view = w; else { const f = 0.12; view.x = w.x; view.y = w.y; view.s = Math.min(view.s + f * (w.s - view.s), w.s * 1.15); }
    ctx.fillStyle = lab.color("box"); ctx.fillRect(0, 0, 600, 560);
    const s = view.s, fg = lab.color("fg"), red = lab.color("red");
    ctx.strokeStyle = lab.color("orange"); ctx.lineWidth = Math.max(2, s * 0.1); ctx.setLineDash([s * 0.12, s * 0.1]);
    for (const [i, j] of p.contacts()) { ctx.beginPath(); ctx.moveTo(...place(i)); ctx.lineTo(...place(j)); ctx.stroke(); }
    ctx.setLineDash([]); ctx.strokeStyle = fg; ctx.lineWidth = Math.max(2, s * 0.12); ctx.lineJoin = "round";
    ctx.beginPath(); for (let i = 0; i < p.N; i++) ctx[i ? "lineTo" : "moveTo"](...place(i)); ctx.stroke();
    for (let i = 0; i < p.N; i++) {
      ctx.beginPath(); ctx.arc(...place(i), s * 0.32, 0, 2 * Math.PI); ctx.fillStyle = p.h[i] ? red : lab.color("card"); ctx.fill(); ctx.lineWidth = Math.max(1.5, s * 0.06); ctx.strokeStyle = p.h[i] ? red : fg; ctx.stroke();
    }
  }
  function drawPlots() {
    const lo = floor(), sp = trace.span(400 * Math.round(ks.value) / 1000);
    pA.range(sp, [lo, 0.5]); lE.set(trace.t, trace.col(0)); lB.set(mutated ? [] : sp, mutated ? [] : [lo + 1, lo + 1]);
    pA.legend(mutated ? [["energy", "teal"]] : [["energy", "teal"], ["lowest possible", "red"]]);
    if (cV.value === "melt") {
      pB.range([0, 2], [lo, 0]); bars.set([], []); old.set(melt.map((m) => m[0]), melt.map((m) => m[1])); now.set(stat.n ? [stat.T] : [], stat.n ? [stat.e / stat.n] : []);
    } else {
      const xs = [], ys = [], t = visits.reduce((a, b) => a + b, 0); let top = 0;
      for (let e = lo; e <= 0; e++) { const v = t ? (visits[-e] || 0) / t : 0; xs.push(e - 0.4, e - 0.4, e + 0.4, e + 0.4); ys.push(0, v, v, 0); top = Math.max(top, v); }
      pB.range([lo - 0.5, 0.5], [0, clamp(Math.ceil(top * 5.5) / 5, 0.2, 1)]); bars.set(xs, ys); old.set([], []); now.set([], []);
    }
  }
  function caption() {
    const neg = (v) => String(v).replace("-", "−");
    let s = `E = ${neg(p.E)}, R<sub>g</sub> = ${p.rg().toFixed(1)}. Best so far ${neg(best)}` + (bestT ? `, first reached after ${bestT.toLocaleString("en-US")} moves` : "") + ". ";
    if (!mutated) s += best === SEQS[cS.value][1] ? "That is a native state. " : `The native state has ${neg(SEQS[cS.value][1])}. `;
    s += anneal ? "Cooling slowly." : "Red beads are hydrophobic; click a bead to change its kind.";
    lab.caption(s);
  }
  let tick = 0;
  restart();
  return lab.start({ advance, restart, drawAll: (force) => { drawChain(); if (force || tick++ % 5 === 0) { drawPlots(); caption(); } } });
}

export default { render };
export { Protein, SEQS, seeded };
