// A diffusion generative model in two dimensions with the exact score: data to noise, and noise back to data.
//
// The data distribution is a mixture of round Gaussians (two blobs, a ring, or three clusters), so the density of the
// noised data is known in closed form at every time. Units: m*gamma = 1 and k_B T = 1 in a harmonic trap U = x^2 / 2,
// so D = 1 and the relaxation time is 1.
// Forward ("noise"): every point follows the Ornstein-Uhlenbeck process dx/dt = -x + sqrt(2) eta(t). After a time t
//   x_t = x_0 exp(-t) + sigma_t * (standard normal),  sigma_t^2 = 1 - exp(-2t),
// and a mixture component N(mu, s^2) has become N(mu exp(-t), s^2 exp(-2t) + sigma_t^2).
// Reverse ("generate"): fresh Gaussian noise at t = T is carried back to t = 0 with the score S = grad ln p_t(x),
//   stochastic:        dx = [x + 2 S(x, t)] du + sqrt(2 du) * (standard normal)
//   probability flow:  dx = [x +   S(x, t)] du                       (u = T - t runs forward while t runs back).
// Left: the cloud of points, with the two-sigma outline of the exact density p_t. Middle: the score field at the
// time shown. Right: how much signal, exp(-t), and noise, sigma_t, a point carries at that time.
// Every frame of a run is kept, so the time slider scrubs through the movie of the last run.
//
// anywidget shape, export default { render({ model, el }) }, reading only model.get. No dependencies.
// Model keys, optional: fontSize (CSS size), data ("blobs", "ring" or "clusters", default "blobs"),
// status and note (false hides the verdict or the description).

const TEAL = "#107895", CARDINAL = "#C8102E", ORANGE = "#e07b00", PURPLE = "#6f42c1";
const SVGNS = "http://www.w3.org/2000/svg";
const TMAX = 3, NFRAME = 240, NPART = 600;

function ringComps(n, radius, s) {
  const comps = [];
  for (let i = 0; i < n; i++) {
    const a = 2 * Math.PI * (i + 0.5) / n;
    comps.push({ w: 1 / n, m: [radius * Math.cos(a), radius * Math.sin(a)], s, g: Math.floor(3 * i / n) });
  }
  return comps;
}

// each component: weight w, mean m, standard deviation s (round), colour group g
const SHAPES = {
  blobs: { label: "two blobs", stat: { kind: "comp", index: 0, name: "nearest the left blob" },
    comps: [{ w: 0.3, m: [-1.3, -0.5], s: 0.32, g: 0 }, { w: 0.7, m: [1.3, 0.5], s: 0.32, g: 1 }] },
  ring: { label: "ring", stat: { kind: "radius", name: "mean radius" }, annulus: { radius: 1.6, s: 0.22 }, comps: ringComps(12, 1.6, 0.22) },
  clusters: { label: "three clusters", stat: { kind: "comp", index: 0, name: "nearest the top cluster" },
    comps: [{ w: 0.5, m: [0, 1.4], s: 0.3, g: 0 }, { w: 0.3, m: [-1.4, -0.9], s: 0.3, g: 1 }, { w: 0.2, m: [1.4, -0.9], s: 0.3, g: 2 }] },
};

// a small seeded generator (mulberry32), so that tests are reproducible
function seeded(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// standard normal numbers from a uniform generator (Box-Muller, both numbers of each pair are used)
function gaussian(rand = Math.random) {
  let spare = null;
  return () => {
    if (spare !== null) { const s = spare; spare = null; return s; }
    const r = Math.sqrt(-2 * Math.log(1 - rand())), a = 2 * Math.PI * rand();
    spare = r * Math.sin(a);
    return r * Math.cos(a);
  };
}

// signal and noise carried by a point after a time t of the forward process
function schedule(t) {
  const a = Math.exp(-t);
  return { alpha: a, sigma2: 1 - a * a };
}

// frame times: finer near t = 0, where the data has structure
function timeGrid(T = TMAX, K = NFRAME) {
  const ts = new Float64Array(K + 1);
  for (let k = 0; k <= K; k++) ts[k] = T * (k / K) * (k / K);
  return ts;
}

// n points from the data distribution: { xs: [x0, y0, x1, y1, ...], group: colour group of each point }
function sampleData(shape, n, rand, gauss) {
  const xs = new Float64Array(2 * n), group = new Uint8Array(n), comps = shape.comps;
  for (let i = 0; i < n; i++) {
    let u = rand(), k = 0;
    while (k < comps.length - 1 && u > comps[k].w) { u -= comps[k].w; k++; }
    xs[2 * i] = comps[k].m[0] + comps[k].s * gauss();
    xs[2 * i + 1] = comps[k].m[1] + comps[k].s * gauss();
    group[i] = comps[k].g;
  }
  return { xs, group };
}

// density p_t(x, y) of the noised data
function density(shape, x, y, t) {
  const { alpha, sigma2 } = schedule(t);
  let p = 0;
  for (const c of shape.comps) {
    const v = c.s * c.s * alpha * alpha + sigma2, dx = x - alpha * c.m[0], dy = y - alpha * c.m[1];
    p += c.w * Math.exp(-(dx * dx + dy * dy) / (2 * v)) / (2 * Math.PI * v);
  }
  return p;
}

// score grad ln p_t at (x, y), written into out = [sx, sy]
function score(shape, x, y, t, out = [0, 0]) {
  const { alpha, sigma2 } = schedule(t), comps = shape.comps;
  // responsibilities with the largest exponent taken out, so that far-away points do not give 0 / 0
  let best = -Infinity;
  const e = new Array(comps.length);
  for (let k = 0; k < comps.length; k++) {
    const c = comps[k], v = c.s * c.s * alpha * alpha + sigma2, dx = x - alpha * c.m[0], dy = y - alpha * c.m[1];
    e[k] = Math.log(c.w / v) - (dx * dx + dy * dy) / (2 * v);
    if (e[k] > best) best = e[k];
  }
  let z = 0, sx = 0, sy = 0;
  for (let k = 0; k < comps.length; k++) {
    const c = comps[k], v = c.s * c.s * alpha * alpha + sigma2, r = Math.exp(e[k] - best);
    z += r; sx += r * (alpha * c.m[0] - x) / v; sy += r * (alpha * c.m[1] - y) / v;
  }
  out[0] = sx / z; out[1] = sy / z;
  return out;
}

// forward process over a time h, with the exact Ornstein-Uhlenbeck transition (no time-step error)
function forwardStep(xs, h, gauss) {
  const a = Math.exp(-h), s = Math.sqrt(1 - a * a);
  for (let i = 0; i < xs.length; i++) xs[i] = a * xs[i] + s * gauss();
  return xs;
}

// reverse process from time t to t - h (Euler-Maruyama); ode = true gives the probability-flow equation
function reverseStep(shape, xs, t, h, gauss, ode = false) {
  const sc = [0, 0], c = ode ? 1 : 2, noise = ode ? 0 : Math.sqrt(2 * h);
  for (let i = 0; i < xs.length; i += 2) {
    score(shape, xs[i], xs[i + 1], t, sc);
    xs[i] += (xs[i] + c * sc[0]) * h + (ode ? 0 : noise * gauss());
    xs[i + 1] += (xs[i + 1] + c * sc[1]) * h + (ode ? 0 : noise * gauss());
  }
  return xs;
}

// what the cloud looks like at time t, as one number: the fraction of points that are nearest to the (shrunken) centre
// of one component, or the mean distance from the origin
function readout(shape, xs, t) {
  const n = xs.length / 2, { alpha } = schedule(t), comps = shape.comps;
  if (shape.stat.kind === "radius") {
    let r = 0;
    for (let i = 0; i < n; i++) r += Math.hypot(xs[2 * i], xs[2 * i + 1]);
    return r / n;
  }
  let count = 0;
  for (let i = 0; i < n; i++) {
    let best = Infinity, arg = 0;
    for (let k = 0; k < comps.length; k++) {
      const d = Math.hypot(xs[2 * i] - alpha * comps[k].m[0], xs[2 * i + 1] - alpha * comps[k].m[1]);
      if (d < best) { best = d; arg = k; }
    }
    if (arg === shape.stat.index) count++;
  }
  return count / n;
}

// the same number for the data distribution itself (t = 0): a weight, or the mean radius by sampling
function readoutData(shape) {
  if (shape.stat.kind === "comp") return shape.comps[shape.stat.index].w;
  const rand = seeded(7), g = gaussian(rand);
  return readout(shape, sampleData(shape, 20000, rand, g).xs, 0);
}

const W = 1000, H = 420, AL = 50, AT = 44, S = 330, BL = 440, CL = 838, CR = 985, CT = 60, CB = 190;
const XR = 3.3, NARROW = 11;

const CSS = `
.dm-root { --dm-fg: #212529; --dm-muted: #6c757d; --dm-border: #ced4da; --dm-btn: #f8f9fa; --dm-card: #ffffff;
  --dm-teal: ${TEAL}; --dm-orange: ${ORANGE}; --dm-red: ${CARDINAL}; --dm-purple: ${PURPLE}; --dm-grid: #e9ecef; --dm-on: #e7f1f4;
  color: var(--dm-fg); background: var(--dm-card); border: 1px solid var(--dm-border); border-radius: 10px;
  padding: 0.7em 1em; text-align: left; line-height: 1.4; letter-spacing: normal; font-family: inherit;
  box-sizing: border-box; max-width: 100%; margin: 0.6em 0 1.2em; }
.dm-root.dm-dark { --dm-fg: #e9ecef; --dm-muted: #adb5bd; --dm-border: #495057; --dm-btn: #2b3035; --dm-card: #1e2125;
  --dm-teal: #45a9c6; --dm-orange: #f59f3a; --dm-red: #f05d6f; --dm-purple: #b197fc; --dm-grid: #343a40; --dm-on: #1f3a44; }
.dm-controls { display: flex; flex-wrap: wrap; align-items: center; gap: 0.4em 1.2em; margin: 0 0 0.3em; }
.dm-btns { display: flex; flex-wrap: wrap; gap: 0.35em; }
.dm-btn { font: inherit; color: var(--dm-fg); background: var(--dm-btn); border: 1px solid var(--dm-border);
  border-radius: 999px; padding: 0.12em 0.75em; cursor: pointer; line-height: 1.5; margin: 0; }
.dm-btn:hover { border-color: ${TEAL}; }
.dm-btn.dm-active { border-color: var(--dm-teal); background: var(--dm-on); font-weight: 600; }
.dm-slider { display: flex; align-items: center; gap: 0.5em; }
.dm-slider input { width: 11em; accent-color: ${TEAL}; }
.dm-val { font-variant-numeric: tabular-nums; min-width: 2.6em; color: var(--dm-muted); }
.dm-plot { display: block; width: 100%; height: auto; }
.dm-plot text { font-family: inherit; fill: var(--dm-fg); }
.dm-status { font-weight: 600; margin: 0.2em 0 0; min-height: 2.8em; font-variant-numeric: tabular-nums; }
.dm-note { color: var(--dm-muted); }
`;

function svg(tag, attrs, parent) {
  const e = document.createElementNS(SVGNS, tag);
  for (const k in attrs) e.setAttribute(k, attrs[k]);
  if (parent) parent.appendChild(e);
  return e;
}
function html(tag, cls, parent, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  if (parent) parent.appendChild(e);
  return e;
}

let uid = 0;

function render({ model, el }) {
  const get = (k, d) => { try { const v = model.get(k); return v === undefined || v === null ? d : v; } catch (e) { return d; } };

  const style = html("style", null, el); style.textContent = CSS;
  const root = html("div", "dm-root", el);
  root.setAttribute("data-prevent-swipe", "");
  root.style.fontSize = get("fontSize", "15px");

  let name = SHAPES[get("data", "blobs")] ? get("data", "blobs") : "blobs";
  const ts = timeGrid(), gauss = gaussian();
  let shape, dataStat, frames, group, start, mode, front, k, running = true, ode = false, hold = 0;

  // controls
  const controls = html("div", "dm-controls", root);
  const btnsD = html("div", "dm-btns", controls);
  const dataBtns = {};
  for (const key in SHAPES) {
    const b = html("button", "dm-btn", btnsD, SHAPES[key].label); b.type = "button";
    b.addEventListener("click", () => { b.blur(); name = key; setShape(); startForward(); draw(); });
    dataBtns[key] = b;
  }
  const btns = html("div", "dm-btns", controls);
  const button = (text, fn, parent = btns) => {
    const b = html("button", "dm-btn", parent, text); b.type = "button";
    b.addEventListener("click", () => { b.blur(); fn(); });
    return b;
  };
  const bNoise = button("noise", () => { startForward(); draw(); });
  const bGen = button("generate", () => { startReverse(true); draw(); });
  const setRun = (on) => { running = on; bRun.textContent = running ? "pause" : "run"; bRun.classList.toggle("dm-active", !running); };
  const bRun = button("pause", () => setRun(!running));
  const sliderBox = html("label", "dm-slider", controls);
  html("span", null, sliderBox).textContent = "time t";
  const slider = html("input", null, sliderBox); slider.type = "range"; slider.min = 0; slider.max = NFRAME; slider.step = 1; slider.value = 0;
  const sliderVal = html("span", "dm-val", sliderBox);
  slider.addEventListener("change", () => slider.blur());
  const btnsM = html("div", "dm-btns", controls);
  const bSde = button("reverse: with noise", () => setOde(false), btnsM);
  const bOde = button("probability flow", () => setOde(true), btnsM);

  // plot: the cloud on the left, the score field in the middle, signal and noise against time on the right
  const plot = svg("svg", { viewBox: `0 0 ${W} ${H}`, class: "dm-plot", role: "img",
    "aria-label": "A cloud of points diffusing between a data distribution and Gaussian noise, the score field at the current time, and the signal and noise levels against time" }, root);
  const lab = (x, y, str, o = {}) => { const e = svg("text", Object.assign({ x, y, "font-size": 16 }, o), plot); e.textContent = str; return e; };
  const muted = "fill: var(--dm-muted)";
  const PX = (left, x) => left + (x + XR) / (2 * XR) * S;
  const PY = (y) => AT + (XR - y) / (2 * XR) * S;
  const id = "dm-clip-" + (uid++);
  const defs = svg("defs", {}, plot);
  svg("rect", { x: AL, y: AT, width: S, height: S }, svg("clipPath", { id: id + "a" }, defs));
  svg("rect", { x: BL, y: AT, width: S, height: S }, svg("clipPath", { id: id + "b" }, defs));

  const titleA = lab(AL, AT - 12, "", { "font-weight": 600 });
  lab(BL, AT - 12, "score ∇ln p(x, t): where the reverse drift points", { "font-weight": 600 });
  for (const left of [AL, BL]) {
    svg("rect", { x: left, y: AT, width: S, height: S, fill: "none", stroke: "var(--dm-grid)" }, plot);
    for (const x of [-2, 0, 2]) {
      svg("line", { x1: PX(left, x), x2: PX(left, x), y1: AT + S, y2: AT + S + 5, stroke: "var(--dm-muted)" }, plot);
      lab(PX(left, x), AT + S + 20, x, { "text-anchor": "middle", style: muted, "font-size": 14 });
    }
  }
  for (const y of [-2, 0, 2]) lab(AL - 8, PY(y) + 5, y, { "text-anchor": "end", style: muted, "font-size": 14 });

  const gA = svg("g", { "clip-path": `url(#${id}a)` }, plot), gB = svg("g", { "clip-path": `url(#${id}b)` }, plot);
  const ringsA = [], ringsB = [];
  for (let i = 0; i < 12; i++) {
    ringsA.push(svg("circle", { fill: "none", stroke: "var(--dm-fg)", "stroke-opacity": 0.45, "stroke-width": 1.3, "stroke-dasharray": "5 4" }, gA));
    ringsB.push(svg("circle", { fill: "none", stroke: "var(--dm-fg)", "stroke-opacity": 0.3, "stroke-width": 1.3, "stroke-dasharray": "5 4" }, gB));
  }
  const COLORS = ["var(--dm-teal)", "var(--dm-orange)", "var(--dm-purple)", "var(--dm-red)"];
  const dotPaths = COLORS.map((c) => svg("path", { fill: "none", stroke: c, "stroke-width": 5.4, "stroke-linecap": "round", "stroke-opacity": 0.6 }, gA));
  const arrows = svg("path", { fill: "none", stroke: "var(--dm-teal)", "stroke-width": 1.9, "stroke-linecap": "round", "stroke-linejoin": "round" }, gB);

  // signal and noise against time
  lab(CL, AT - 12, "signal and noise", { "font-weight": 600 });
  svg("line", { x1: CL, x2: CR, y1: CB, y2: CB, stroke: "var(--dm-muted)" }, plot);
  svg("line", { x1: CL, x2: CL, y1: CT, y2: CB, stroke: "var(--dm-muted)" }, plot);
  const TX = (t) => CL + t / TMAX * (CR - CL), TY = (v) => CB - v * (CB - CT);
  for (const t of [0, 1, 2, 3]) lab(TX(t), CB + 18, t, { "text-anchor": "middle", style: muted, "font-size": 14 });
  lab((CL + CR) / 2, CB + 38, "time t", { "text-anchor": "middle", style: muted, "font-size": 15 });
  lab(CL - 6, TY(1) + 5, "1", { "text-anchor": "end", style: muted, "font-size": 14 });
  lab(CL - 6, TY(0) + 5, "0", { "text-anchor": "end", style: muted, "font-size": 14 });
  let dSig = "", dNoise = "";
  for (let i = 0; i <= 60; i++) {
    const t = TMAX * i / 60, { alpha, sigma2 } = schedule(t);
    dSig += (i ? "L" : "M") + TX(t).toFixed(1) + "," + TY(alpha).toFixed(1);
    dNoise += (i ? "L" : "M") + TX(t).toFixed(1) + "," + TY(Math.sqrt(sigma2)).toFixed(1);
  }
  svg("path", { d: dSig, fill: "none", stroke: "var(--dm-teal)", "stroke-width": 2.4 }, plot);
  svg("path", { d: dNoise, fill: "none", stroke: "var(--dm-red)", "stroke-width": 2.4 }, plot);
  const sigLab = lab(TX(1.0), TY(0.45), "", { style: "fill: var(--dm-teal)", "font-size": 14, "font-weight": 600 });
  svg("tspan", {}, sigLab).textContent = "signal e";
  svg("tspan", { dy: "-0.5em", "font-size": "75%" }, sigLab).textContent = "−t";
  lab(CR, TY(0.80), "noise σ", { "text-anchor": "end", style: "fill: var(--dm-red)", "font-size": 14, "font-weight": 600 });
  const tMark = svg("line", { y1: CT - 6, y2: CB, stroke: "var(--dm-fg)", "stroke-width": 1.5, "stroke-dasharray": "4 3" }, plot);
  const tDotS = svg("circle", { r: 5, fill: "var(--dm-teal)" }, plot), tDotN = svg("circle", { r: 5, fill: "var(--dm-red)" }, plot);

  // legend
  const legend = [];
  for (let i = 0; i < 4; i++) {
    const y = CB + 76 + 26 * i;
    const dot = svg("circle", { cx: CL + 8, cy: y - 5, r: 5.5, "fill-opacity": 0.7 }, plot);
    legend.push({ dot, text: lab(CL + 22, y, "", { "font-size": 14 }) });
  }
  svg("circle", { cx: CL + 8, cy: CB + 76 + 26 * 4 - 5, r: 7, fill: "none", stroke: "var(--dm-fg)", "stroke-opacity": 0.6, "stroke-width": 1.3, "stroke-dasharray": "4 3" }, plot);
  lab(CL + 22, CB + 76 + 26 * 4, "exact p(x, t), 2σ", { "font-size": 14 });

  const status = html("div", "dm-status", root);
  if (get("status", true) === false) status.style.display = "none";
  const note = html("div", "dm-note", root);
  if (get("note", true) === false) note.style.display = "none";
  note.innerHTML = `${NPART} points. <b>noise</b> runs the Ornstein–Uhlenbeck process of a harmonic trap (mγ = 1, k<sub>B</sub>T = 1) on fresh data. ` +
    "<b>generate</b> starts from fresh Gaussian noise and runs time backward with the exact score, which is known because the data distribution is a mixture of Gaussians. " +
    "The slider scrubs through the last run.";

  function setShape() {
    shape = SHAPES[name]; dataStat = readoutData(shape);
    for (const key in dataBtns) dataBtns[key].classList.toggle("dm-active", key === name);
  }
  function setOde(on) {
    ode = on;
    bSde.classList.toggle("dm-active", !ode); bOde.classList.toggle("dm-active", ode);
    if (mode === "reverse") { startReverse(false); draw(); }      // same starting noise, the other equation
  }
  function startForward() {
    const d = sampleData(shape, NPART, Math.random, gauss);
    group = d.group; frames = new Array(NFRAME + 1); frames[0] = Float32Array.from(d.xs);
    mode = "forward"; front = 0; k = 0; hold = 30; setRun(true);
  }
  function startReverse(fresh) {
    if (fresh || !start) { start = new Float32Array(2 * NPART); for (let i = 0; i < start.length; i++) start[i] = gauss(); }
    frames = new Array(NFRAME + 1); frames[NFRAME] = Float32Array.from(start);
    mode = "reverse"; front = NFRAME; k = NFRAME; hold = 30; setRun(true);
  }
  // simulate one more frame of the current run; false when the run has reached its end
  function extend() {
    if (mode === "forward") {
      if (front >= NFRAME) return false;
      const xs = Float64Array.from(frames[front]);
      forwardStep(xs, ts[front + 1] - ts[front], gauss);
      frames[++front] = Float32Array.from(xs);
    } else {
      if (front <= 0) return false;
      const xs = Float64Array.from(frames[front]), h = (ts[front] - ts[front - 1]) / 2;
      reverseStep(shape, xs, ts[front], h, gauss, ode);
      reverseStep(shape, xs, ts[front] - h, h, gauss, ode);
      frames[--front] = Float32Array.from(xs);
    }
    return true;
  }
  const finished = () => (mode === "forward" ? front >= NFRAME : front <= 0);
  function advance() {
    if (k !== front) { k += mode === "forward" ? 1 : -1; return; }       // replay up to the frontier after scrubbing
    if (!extend()) { setRun(false); return; }
    k = front;
  }
  function scrub(target) {
    setRun(false);
    while ((mode === "forward" ? front < target : front > target) && extend());
    k = target;
  }

  function draw() {
    const t = ts[k], xs = frames[k], { alpha, sigma2 } = schedule(t);
    slider.value = k; sliderVal.textContent = t.toFixed(2);
    bNoise.classList.toggle("dm-active", mode === "forward"); bGen.classList.toggle("dm-active", mode === "reverse");
    titleA.textContent = mode === "forward" ? "data → noise (time runs forward)" : "noise → data (time runs backward)";

    const d = ["", "", "", ""];
    for (let i = 0; i < NPART; i++) {
      const x = xs[2 * i], y = xs[2 * i + 1];
      if (Math.abs(x) > XR + 0.2 || Math.abs(y) > XR + 0.2) continue;
      d[mode === "forward" ? group[i] : 3] += `M${PX(AL, x).toFixed(1)},${PY(y).toFixed(1)}h0`;
    }
    for (let g = 0; g < 4; g++) dotPaths[g].setAttribute("d", d[g]);

    // two-sigma outline of the exact density: one circle per component, or the two edges of the ring
    const px = S / (2 * XR), ann = shape.annulus;
    for (let i = 0; i < 12; i++) {
      const c = ann ? null : shape.comps[i];
      let cx = 0, cy = 0, r = -1;
      if (c) { cx = alpha * c.m[0]; cy = alpha * c.m[1]; r = 2 * Math.sqrt(c.s * c.s * alpha * alpha + sigma2); }
      else if (ann && i < 2) r = alpha * ann.radius + (i ? -2 : 2) * Math.sqrt(ann.s * ann.s * alpha * alpha + sigma2);
      for (const [rings, left] of [[ringsA, AL], [ringsB, BL]]) {
        rings[i].setAttribute("visibility", r > 0 ? "visible" : "hidden");
        if (r <= 0) continue;
        rings[i].setAttribute("cx", PX(left, cx).toFixed(1)); rings[i].setAttribute("cy", PY(cy).toFixed(1)); rings[i].setAttribute("r", (r * px).toFixed(1));
      }
    }

    // arrows of the score, with a length that saturates so that the steep field near t = 0 stays readable
    let a = "";
    const sc = [0, 0], cell = S / NARROW, lmax = 0.46 * cell;
    for (let i = 0; i < NARROW; i++) for (let j = 0; j < NARROW; j++) {
      const x = -XR + (i + 0.5) * 2 * XR / NARROW, y = -XR + (j + 0.5) * 2 * XR / NARROW;
      score(shape, x, y, Math.max(t, 1e-4), sc);
      const mag = Math.hypot(sc[0], sc[1]);
      if (mag < 1e-9) continue;
      const len = lmax * Math.tanh(mag / 4), ux = sc[0] / mag, uy = -sc[1] / mag;
      const x0 = PX(BL, x) - ux * len / 2, y0 = PY(y) - uy * len / 2, x1 = x0 + ux * len, y1 = y0 + uy * len, hd = Math.min(5, len * 0.45);
      a += `M${x0.toFixed(1)},${y0.toFixed(1)}L${x1.toFixed(1)},${y1.toFixed(1)}` +
        `M${(x1 - hd * (ux + 0.6 * uy)).toFixed(1)},${(y1 - hd * (uy - 0.6 * ux)).toFixed(1)}L${x1.toFixed(1)},${y1.toFixed(1)}` +
        `L${(x1 - hd * (ux - 0.6 * uy)).toFixed(1)},${(y1 - hd * (uy + 0.6 * ux)).toFixed(1)}`;
    }
    arrows.setAttribute("d", a);

    tMark.setAttribute("x1", TX(t)); tMark.setAttribute("x2", TX(t));
    tDotS.setAttribute("cx", TX(t)); tDotS.setAttribute("cy", TY(alpha));
    tDotN.setAttribute("cx", TX(t)); tDotN.setAttribute("cy", TY(Math.sqrt(sigma2)));

    const names = mode === "forward"
      ? (name === "blobs" ? ["from the left blob", "from the right blob"] : name === "clusters" ? ["from the top", "from the left", "from the right"] : ["from the first third", "second third", "last third"])
      : [ode ? "generated, no noise" : "generated"];
    for (let i = 0; i < 4; i++) {
      const on = i < names.length;
      legend[i].dot.setAttribute("visibility", on ? "visible" : "hidden"); legend[i].text.textContent = on ? names[i] : "";
      if (on) legend[i].dot.setAttribute("fill", mode === "forward" ? COLORS[i] : COLORS[3]);
    }

    const r = readout(shape, xs, t);
    const stat = shape.stat.kind === "radius"
      ? `${shape.stat.name} ${r.toFixed(2)} (data ${dataStat.toFixed(2)})`
      : `${shape.stat.name}: ${(100 * r).toFixed(0)}% (data ${(100 * dataStat).toFixed(0)}%)`;
    let v;
    if (mode === "forward") {
      v = k === 0 ? "The data. Every point remembers which part of the distribution it came from."
        : k < NFRAME ? "Noising: each point relaxes in the trap and forgets where it started. The score turns toward the origin."
        : "Noise: a round Gaussian with the colours mixed. Nothing about the data is left in the positions. Press generate.";
    } else {
      v = k === NFRAME ? "Fresh Gaussian noise. None of these points has ever been near the data."
        : k > 0 ? (ode ? "Probability flow: no noise is added, and each point follows a smooth path set by the score alone."
          : "Generating: the score pulls the cloud apart, and the noise keeps it as wide as the exact density.")
        : (ode ? "Generated without noise: the same starting points always end at the same samples."
          : "Generated: new samples with the shape and the populations of the data, made from noise and the score.");
    }
    status.innerHTML = `t = ${t.toFixed(2)} &nbsp; signal e<sup>−t</sup> = ${alpha.toFixed(2)} &nbsp; noise σ = ${Math.sqrt(sigma2).toFixed(2)} &nbsp; ${stat}<br>${v}`;
  }

  slider.addEventListener("input", () => { scrub(Math.max(0, Math.min(NFRAME, Math.round(+slider.value)))); draw(); });

  // run only while on screen: a page can hold several widgets, and a deck keeps hidden slides in the DOM
  let visible = true, raf = 0, alive = true;
  const io = typeof IntersectionObserver !== "undefined"
    ? new IntersectionObserver((entries) => { visible = entries[entries.length - 1].isIntersecting; }) : null;
  if (io) io.observe(root);
  function tick() {
    if (!alive) return;
    if (running && visible) {
      if (hold > 0) hold--;                                        // let the starting frame be seen before it moves
      else { advance(); draw(); }
    }
    raf = requestAnimationFrame(tick);
  }

  const html0 = typeof document !== "undefined" ? document.documentElement : null;
  const syncDark = () => {
    const dark = !!html0 && html0.classList.contains("dark");
    if (dark !== root.classList.contains("dm-dark")) root.classList.toggle("dm-dark", dark);
  };
  const obs = html0 && typeof MutationObserver !== "undefined" ? new MutationObserver(syncDark) : null;
  if (obs) obs.observe(html0, { attributes: true, attributeFilter: ["class"] });

  syncDark();
  setShape(); setOde(false); startForward(); draw();
  raf = requestAnimationFrame(tick);
  return () => { alive = false; cancelAnimationFrame(raf); if (obs) obs.disconnect(); if (io) io.disconnect(); };
}

export default { render };
export { SHAPES, schedule, timeGrid, sampleData, density, score, forwardStep, reverseStep, readout, readoutData, gaussian, seeded };
