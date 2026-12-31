// Exploratory widget C1: molecular dynamics of particles in a two-dimensional periodic box.
//
// Reduced units: lengths in sigma, energies in epsilon, temperature in epsilon / k_B, mass 1. The pair potential is the
// Lennard-Jones one with its attraction scaled by a factor a between 0 and 1 (Weeks, Chandler and Andersen):
//   u(r) = 4 (r^-12 - r^-6) + 1 - a   for r < 2^(1/6),      u(r) = 4 a (r^-12 - r^-6)   beyond,
// cut and shifted to zero at r_c = 2.5. a = 1 is Lennard-Jones, a = 0 leaves the repulsive core alone.
// Integrator: BAOAB Langevin splitting. With friction gamma = 0 it is velocity Verlet at constant energy.
//
// anywidget shape, export default { render({ model, el }) }, reading only model.get. No dependencies.
// Model keys, optional: fontSize, T, n (density), a (attraction), gamma, dt, N, plot ("gr", "speed", "msd"), running.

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

const RCUT = 2.5, RMIN2 = Math.pow(2, 1 / 3);

// rows and columns of the triangular lattice closest to N particles in a box closest to square (ny even)
function latticeShape(N) {
  let best = null;
  for (let ny = 2; ny <= 40; ny += 2) {
    const nx = Math.max(2, Math.round(N / ny)), score = 10 * Math.abs(nx * ny - N) + Math.abs(Math.log(ny * Math.sqrt(3) / 2 / nx));
    if (!best || score < best.score) best = { nx, ny, score };
  }
  return best;
}

class Fluid {
  constructor(N, n, T, a, rand) {
    const { nx, ny } = latticeShape(N);
    Object.assign(this, { nx, ny, N: nx * ny, a, rand, U: 0, W: 0, Fmax: 0 });
    for (const k of ["pos", "vel", "F", "shift"]) this[k] = new Float64Array(2 * this.N);   // shift: boxes crossed, times the box
    this.lattice(n); this.velocities(T);
  }
  box(n) {
    const d = Math.sqrt(2 / (Math.sqrt(3) * n));
    this.n = n; this.Lx = this.nx * d; this.Ly = this.ny * d * Math.sqrt(3) / 2; this.rc = Math.min(RCUT, this.Lx / 2, this.Ly / 2);
    return d;
  }
  lattice(n) {
    const d = this.box(n);
    for (let j = 0, k = 0; j < this.ny; j++) for (let i = 0; i < this.nx; i++, k++) {
      this.pos[2 * k] = (i + 0.5 * (j % 2) + 0.25) * d; this.pos[2 * k + 1] = (j + 0.5) * d * Math.sqrt(3) / 2;
    }
    this.shift.fill(0); this.forces();
  }
  velocities(T) {
    const { vel, N } = this; let mx = 0, my = 0;
    for (let i = 0; i < 2 * N; i++) { vel[i] = Math.sqrt(T) * gaussian(this.rand); if (i % 2) my += vel[i]; else mx += vel[i]; }
    for (let i = 0; i < N; i++) { vel[2 * i] -= mx / N; vel[2 * i + 1] -= my / N; }
  }
  forces() {
    const { N, pos, F, Lx, Ly, a } = this, rc2 = this.rc * this.rc, c6 = 1 / (rc2 * rc2 * rc2), cut = 4 * a * (c6 * c6 - c6);
    F.fill(0); let U = 0, W = 0;
    for (let i = 0; i < N - 1; i++) {
      const xi = pos[2 * i], yi = pos[2 * i + 1]; let fx = 0, fy = 0;
      for (let j = i + 1; j < N; j++) {
        let dx = xi - pos[2 * j], dy = yi - pos[2 * j + 1];
        if (dx > 0.5 * Lx) dx -= Lx; else if (dx < -0.5 * Lx) dx += Lx;
        if (dy > 0.5 * Ly) dy -= Ly; else if (dy < -0.5 * Ly) dy += Ly;
        const r2 = dx * dx + dy * dy;
        if (r2 >= rc2) continue;
        const i2 = 1 / r2, i6 = i2 * i2 * i2, core = r2 < RMIN2, s = core ? 1 : a, f = 24 * s * i6 * (2 * i6 - 1) * i2;
        fx += f * dx; fy += f * dy; F[2 * j] -= f * dx; F[2 * j + 1] -= f * dy;
        U += 4 * s * i6 * (i6 - 1) + (core ? 1 - a : 0) - cut; W += f * r2;
      }
      F[2 * i] += fx; F[2 * i + 1] += fy;
    }
    let m = 0;
    for (let k = 0; k < 2 * N; k++) { const f = Math.abs(F[k]); if (!(f <= m)) m = f; }
    this.U = U; this.W = W; this.Fmax = m;
  }
  wrap() {
    const { N, pos, shift, Lx, Ly } = this;
    for (let i = 0; i < N; i++) {
      const cx = Lx * Math.floor(pos[2 * i] / Lx), cy = Ly * Math.floor(pos[2 * i + 1] / Ly);
      pos[2 * i] -= cx; pos[2 * i + 1] -= cy; shift[2 * i] += cx; shift[2 * i + 1] += cy;
    }
  }
  step(dt, T, gamma) {
    const { N, pos, vel, F, rand } = this, h = 0.5 * dt, c = Math.exp(-gamma * dt), amp = Math.sqrt(T * (1 - c * c));
    for (let k = 0; k < 2 * N; k++) { vel[k] += h * F[k]; pos[k] += h * vel[k]; }
    if (gamma > 0) for (let k = 0; k < 2 * N; k++) vel[k] = c * vel[k] + amp * gaussian(rand);
    for (let k = 0; k < 2 * N; k++) pos[k] += h * vel[k];
    this.wrap(); this.forces();
    for (let k = 0; k < 2 * N; k++) vel[k] += h * F[k];
  }
  kinetic() { let k = 0; for (const v of this.vel) k += v * v; return 0.5 * k; }
  temperature() { return this.kinetic() / this.N; }                   // two dimensions: K = N k_B T
  pressure() { return (this.kinetic() + 0.5 * this.W) / (this.Lx * this.Ly); }
  // scale the box to density n, then push overlapping particles apart; false when that does not work out
  resize(n) {
    const Lx = this.Lx, Ly = this.Ly; this.box(n);
    for (let i = 0; i < this.N; i++) { this.pos[2 * i] *= this.Lx / Lx; this.pos[2 * i + 1] *= this.Ly / Ly; }
    this.shift.fill(0); this.forces();
    for (let it = 0; it < 400 && this.Fmax > 60; it++) {
      const g = 0.02 / this.Fmax;
      for (let k = 0; k < 2 * this.N; k++) this.pos[k] += g * this.F[k];
      this.wrap(); this.forces();
    }
    return this.Fmax <= 60;
  }
  // call f(i, j, r) for every pair closer than rmax
  pairs(rmax, f) {
    const { N, pos, Lx, Ly } = this, r2m = rmax * rmax;
    for (let i = 0; i < N - 1; i++) for (let j = i + 1; j < N; j++) {
      let dx = pos[2 * i] - pos[2 * j], dy = pos[2 * i + 1] - pos[2 * j + 1];
      if (dx > 0.5 * Lx) dx -= Lx; else if (dx < -0.5 * Lx) dx += Lx;
      if (dy > 0.5 * Ly) dy -= Ly; else if (dy < -0.5 * Ly) dy += Ly;
      const r2 = dx * dx + dy * dy;
      if (r2 < r2m) f(i, j, Math.sqrt(r2));
    }
  }
}

// mean squared displacement: frames of unwrapped positions a time `every` apart, each compared with all earlier ones kept
class Displacement {
  constructor(N, lags = 120) { Object.assign(this, { N, lags }); this.clear(); }
  clear() { this.frames = []; this.sum = new Float64Array(this.lags + 1); this.cnt = new Float64Array(this.lags + 1); }
  add(pos, shift) {
    const f = Float64Array.from(pos, (p, k) => p + shift[k]), m = this.frames.length;
    for (let l = 1; l <= m; l++) {
      const g = this.frames[m - l]; let s = 0;
      for (let k = 0; k < f.length; k++) s += (f[k] - g[k]) * (f[k] - g[k]);
      this.sum[l] += s / this.N; this.cnt[l]++;
    }
    this.frames.push(f); if (this.frames.length > this.lags) this.frames.shift();
  }
  at(l) { return this.cnt[l] ? this.sum[l] / this.cnt[l] : NaN; }
}

// ---------- the widget ----------

function render({ model, el }) {
  const lab = createLab({ model, el }), { get } = lab;
  const NB = 90, NS = 40, EVERY = 0.05, SETTLE = 2;
  let sim, msd, hist, speeds, frames, settle, time, sinceFrame, blown, e0, trail = [], trace = new Trace(260);

  lab.button("gas", () => preset(1, 0.08, 1, 1));
  lab.button("liquid", () => preset(0.5, 0.74, 1, 1));
  lab.button("droplet", () => preset(0.4, 0.3, 1, 1));
  lab.button("crystal", () => preset(0.3, 0.88, 1, 1));
  lab.button("isolated", () => preset(0.5, 0.74, 1, 0));
  const kT = lab.knob({ label: "temperature T", min: 0.1, max: 3, step: 0.01, value: get("T", 0.4), on: clear });
  const kn = lab.knob({ label: "density n", min: 0.02, max: 0.95, step: 0.01, value: get("n", 0.3), on: density });
  const ka = lab.knob({ label: "attraction a", min: 0, max: 1, step: 0.01, value: get("a", 1), on: (v) => { sim.a = v; sim.forces(); clear(); } });
  const kg = lab.knob({ label: "friction γ", min: 0, max: 10, step: 0.1, value: get("gamma", 1), digits: 1, on: clear });
  const kd = lab.knob({ label: "time step Δt", min: 0.001, max: 0.04, step: 0.001, value: get("dt", 0.005), digits: 3, on: clear });
  const cN = lab.choice({ label: "particles", options: [[64, "64"], [144, "144"], [324, "324"]], value: get("N", 144), on: restart });
  const cP = lab.choice({ label: "plot", options: [["gr", "structure g(r)"], ["speed", "speeds"], ["msd", "displacement"]], value: get("plot", "gr"), on: choosePlot });

  const left = lab.cell(1), right = lab.cell(1.1);
  const canvas = lab.canvas(left, 600, 600, "particles moving in a periodic box"), ctx = canvas.getContext("2d");
  const pA = new Plot(right, { x: [0, 4], y: [0, 3], xlabel: "distance r / σ", ylabel: "g(r)" });
  const theory = pA.line({ color: "red", dash: "8 6", width: 2.2 }), data = pA.line({ color: "teal", width: 3 });
  const pB = new Plot(right, { x: [0, 10], y: [-3, 3], xlabel: "time t / τ", ylabel: "", height: 200 });
  const lT = pB.line({ color: "red" }), lE = pB.line({ color: "teal" });
  pB.legend([["temperature", "red"], ["total energy per particle", "teal"]]);

  function clear() {
    hist = new Float64Array(NB); speeds = new Float64Array(NS); frames = 0; settle = SETTLE; sinceFrame = 0;
    msd = new Displacement(sim.N); e0 = null;
  }
  function restart() {
    sim = new Fluid(cN.value, kn.value, kT.value, ka.value, Math.random);
    canvas.height = Math.round(600 * sim.Ly / sim.Lx);
    blown = false; time = 0; trace.clear(); trail = []; clear();
  }
  function density(v) {
    if (blown) return restart();
    trail = [];
    if (Math.abs(v - sim.n) > 0.12 || !sim.resize(v)) { sim.lattice(v); sim.velocities(kT.value); }
    clear();
  }
  function preset(T, n, a, g) { kT.set(T); kn.set(n); ka.set(a); kg.set(g); kd.set(0.005); restart(); lab.setRun(true); lab.redraw(); }

  const TAG = () => Math.floor(sim.N / 2 + sim.nx / 2);               // the tagged particle, near the middle at the start
  const rmax = () => Math.min(4, sim.Lx / 2, sim.Ly / 2);
  function choosePlot(k) {
    pA.legendKey = null; pA.xlog = pA.ylog = k === "msd"; pA.key = null;
    if (k === "gr") { pA.labels("distance r / σ", "g(r)"); pA.range([0, 4], [0, 3]); pA.legend([["measured", "teal"], ["dilute gas", "red"]]); }
    if (k === "speed") { pA.labels("speed v", "probability density"); pA.legend([["measured", "teal"], ["Maxwell-Boltzmann", "red"]]); }
    if (k === "msd") { pA.labels("time t / τ", "⟨Δr²⟩ / σ²"); pA.range([0.05, 6], [1e-3, 1e2]); pA.legend([["measured", "teal"], ["free flight 2Tt²", "red"]]); }
  }

  function advance() {
    if (blown) return;
    const dt = kd.value;
    lab.repeat(8, () => {
      sim.step(dt, kT.value, kg.value); time += dt; sinceFrame += dt;
      if (settle > 0) { settle -= dt; if (settle > 0) return; sinceFrame = 0; e0 = (sim.kinetic() + sim.U) / sim.N; }
      if (sinceFrame >= EVERY - 1e-9) { sinceFrame = 0; msd.add(sim.pos, sim.shift); }
    });
    const T = sim.temperature();
    if (!Number.isFinite(sim.U) || !(T < 60)) { blown = true; return; }
    trace.push(time, T, T + sim.U / sim.N);
    trail.push([sim.pos[2 * TAG()], sim.pos[2 * TAG() + 1]]); if (trail.length > 160) trail.shift();
    if (settle > 0) return;
    const rm = rmax(), vm = vmax();
    sim.pairs(rm, (i, j, r) => { hist[Math.floor(r / 4 * NB)]++; });
    for (let i = 0; i < sim.N; i++) { const b = Math.floor(Math.hypot(sim.vel[2 * i], sim.vel[2 * i + 1]) / vm * NS); if (b < NS) speeds[b]++; }
    frames++;
  }
  const Tnow = () => (kg.value > 0 ? kT.value : (trace.t.length ? trace.col(0).reduce((a, b) => a + b, 0) / trace.t.length : kT.value));
  function vmax() { return 4.5 * Math.sqrt(kT.value); }

  function drawBox() {
    const w = canvas.width, h = canvas.height, s = w / sim.Lx, R = 0.5 * s, nb = new Uint8Array(sim.N);
    sim.pairs(1.5, (i, j) => { nb[i]++; nb[j]++; });
    ctx.fillStyle = lab.color("box"); ctx.fillRect(0, 0, w, h);
    const teal = lab.color("teal"), pale = lab.dark ? "#2c4650" : "#c3dbe2", red = lab.color("red"), edge = lab.color("card");
    const fills = [0, 1, 2, 3, 4, 5, 6].map((k) => lab.mix(pale, teal, k / 6));
    for (let i = sim.N - 1; i >= 0; i--) {
      const x = sim.pos[2 * i] * s, y = h - sim.pos[2 * i + 1] * s;
      if (!Number.isFinite(x + y)) continue;
      ctx.fillStyle = i !== TAG() ? fills[Math.min(6, nb[i])] : red; ctx.strokeStyle = edge; ctx.lineWidth = Math.max(1, R * 0.12);
      for (const ox of [0, x < R ? w : x > w - R ? -w : 0]) for (const oy of [0, y < R ? h : y > h - R ? -h : 0]) {
        ctx.beginPath(); ctx.arc(x + ox, y + oy, R, 0, 2 * Math.PI); ctx.fill(); ctx.stroke();
      }
    }
    ctx.strokeStyle = red; ctx.lineWidth = 2.5; ctx.beginPath();
    trail.forEach(([x, y], k) => {
      const jump = !k || Math.abs(x - trail[k - 1][0]) > sim.Lx / 2 || Math.abs(y - trail[k - 1][1]) > sim.Ly / 2;
      ctx[jump ? "moveTo" : "lineTo"](x * s, h - y * s);
    });
    ctx.stroke();
  }
  function drawPlots() {
    const xs = [], ys = [], tx = [], ty = [], T = Tnow();
    if (cP.value === "gr") {
      const dr = 4 / NB, rm = rmax(); let top = 3;
      for (let b = 0; b < NB && (b + 1) * dr <= rm; b++) {
        const r = (b + 0.5) * dr; xs.push(r); ys.push(frames ? 2 * hist[b] / (frames * sim.N * sim.n * 2 * Math.PI * r * dr) : NaN);
        if (frames > 10) top = Math.max(top, Math.ceil(ys[b] + 0.2));
      }
      for (let r = 0.7; r <= 4; r += 0.02) {
        const i6 = Math.pow(r, -6), u = r * r < RMIN2 ? 4 * i6 * (i6 - 1) + 1 - sim.a : 4 * sim.a * i6 * (i6 - 1);
        tx.push(r); ty.push(Math.exp(-u / T));
      }
      pA.range([0, 4], [0, Math.min(top, 10)]);
    } else if (cP.value === "speed") {
      const vm = vmax(), dv = vm / NS;
      for (let b = 0; b < NS; b++) { const v = (b + 0.5) * dv; xs.push(v); ys.push(frames ? speeds[b] / (frames * sim.N * dv) : NaN); tx.push(v); ty.push(v / T * Math.exp(-v * v / (2 * T))); }
      pA.range([0, +vm.toFixed(1)], [0, +(0.8 / Math.sqrt(kT.value)).toPrecision(1)]);
    } else {
      for (let l = 1; l <= msd.lags; l++) { const t = l * EVERY; xs.push(t); ys.push(msd.at(l)); tx.push(t); ty.push(2 * T * t * t); }
    }
    data.set(xs, ys); theory.set(tx, ty);
    const a = trace.col(0), b = trace.col(1), lo = Math.min(0, ...b), hi = Math.max(0.5, ...a, ...b);
    pB.range(trace.span(260 * 8 * kd.value).map((v) => +v.toFixed(2)), [Math.floor(lo * 2) / 2, Math.ceil(hi * 2) / 2]);
    lT.set(trace.t, a); lE.set(trace.t, b);
  }
  function caption() {
    if (blown) return lab.caption("<b>The run blew up.</b> With this time step the particles jump into each other between two force evaluations. Shorten Δt and restart.");
    const T = sim.temperature(), last = trace.v.length ? trace.v[trace.v.length - 1][1] : 0;
    let s = kg.value > 0 ? `Heat bath at T = ${kT.value.toFixed(2)}; now T = ${T.toFixed(2)}.`
      : `Isolated: T = ${Tnow().toFixed(2)} is a result, not a setting. The energy has moved by ${e0 === null ? "0.000" : (last - e0).toFixed(3).replace(/^-/, "−").replace("−0.000", "0.000")} ε per particle.`;
    if (cP.value === "msd" && msd.cnt[100] > 5) s += ` Diffusion coefficient D = ${((msd.at(100) - msd.at(60)) / (4 * 40 * EVERY)).toFixed(3)} σ²/τ.`;
    else s += " Dark particles have six neighbors, pale ones none; the red one leaves its track.";
    lab.caption(s);
  }
  let tick = 0;
  choosePlot(cP.value); restart();
  return lab.start({ advance, restart, drawAll: (force) => { drawBox(); if (force || tick++ % 5 === 0) { drawPlots(); caption(); } } });
}

export default { render };
export { Fluid, Displacement, seeded, ticks };
