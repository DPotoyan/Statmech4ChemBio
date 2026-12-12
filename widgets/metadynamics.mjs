// Metadynamics of a Brownian particle in a double well: Gaussian hills fill the well until the particle crosses.
//
// Overdamped Langevin dynamics, m gamma dx/dt = -dU/dx - dV/dx + R(t), in reduced units: friction coefficient
// m gamma = 1, so the diffusion constant is D = k_B T. The potential is U(x) = (x^2 - 1)^2, with minima at x = -1
// and x = +1 and a barrier of height 1 at x = 0; k_B T is set by a slider, so the barrier is 1 / k_B T thermal
// energies. In one dimension the free-energy profile along x is the potential itself, F(x) = U(x): the exact answer.
// With the bias on, a Gaussian hill of height h and width sigma is added to the bias V(x, t) at the particle's
// position every TAU_G time units. Ordinary metadynamics keeps h fixed, and -V follows F up to a constant.
// Well-tempered metadynamics shrinks the hills, h exp(-V / k_B DeltaT), with a fixed bias factor (T + DeltaT) / T = 8;
// then V converges to -(DeltaT / (T + DeltaT)) F, and the estimate of F is -(8 / 7) V.
// Left: U(x), the filled landscape U + V and the particle. Right: the estimate of F from the bias against the exact F.
//
// anywidget shape, export default { render({ model, el }) }, reading only model.get. No dependencies.
// Model keys, optional: fontSize (CSS size), kT (0.08 to 0.4, default 0.15), height (hill height, 0.005 to 0.1,
// default 0.03), width (hill width sigma, 0.04 to 0.3, default 0.1), status and note (false hides the verdict
// or the description).

const TEAL = "#107895", CARDINAL = "#C8102E", ORANGE = "#e07b00";
const SVGNS = "http://www.w3.org/2000/svg";

const DT = 0.002, TAU_G = 0.2, BIAS_FACTOR = 8, GLO = -2.5, GHI = 2.5, NGRID = 501, SIDE = 0.5;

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

// the double well and its slope
const U = (x) => (x * x - 1) ** 2;
const dU = (x) => 4 * x * (x * x - 1);

// the bias V(x, t), stored on a grid from lo to hi
function makeBias(n = NGRID, lo = GLO, hi = GHI) {
  return { V: new Float64Array(n), lo, hi, dx: (hi - lo) / (n - 1), hills: 0 };
}
const cell = (b, x) => Math.max(0, Math.min(b.V.length - 2, Math.floor((x - b.lo) / b.dx)));
// value and slope of the bias at x, by linear interpolation between grid points
function biasAt(b, x) {
  const j = cell(b, x), f = Math.max(0, Math.min(1, (x - b.lo) / b.dx - j));
  return b.V[j] * (1 - f) + b.V[j + 1] * f;
}
function biasSlope(b, x) {
  const j = cell(b, x);
  return (b.V[j + 1] - b.V[j]) / b.dx;
}
// add one Gaussian hill of height w and width sigma, centred at x
function addHill(b, x, w, sigma) {
  const j0 = Math.max(0, Math.floor((x - 6 * sigma - b.lo) / b.dx)), j1 = Math.min(b.V.length - 1, Math.ceil((x + 6 * sigma - b.lo) / b.dx));
  for (let j = j0; j <= j1; j++) { const d = (b.lo + j * b.dx - x) / sigma; b.V[j] += w * Math.exp(-0.5 * d * d); }
  b.hills++;
}
// height of the next hill: fixed for ordinary metadynamics, shrinking with the bias already present for well-tempered
function hillHeight(h, Vx, kT, tempered, biasFactor = BIAS_FACTOR) {
  return tempered ? h * Math.exp(-Vx / ((biasFactor - 1) * kT)) : h;
}
// factor that turns -V into the estimate of F
const estimateScale = (tempered, biasFactor = BIAS_FACTOR) => (tempered ? biasFactor / (biasFactor - 1) : 1);

// one Euler step of overdamped Langevin dynamics in U + V (V may be null), with reflecting walls at the grid edges
function step(x, b, kT, dt, gauss) {
  const slope = dU(x) + (b ? biasSlope(b, x) : 0);
  let y = x - slope * dt + Math.sqrt(2 * kT * dt) * gauss();
  if (y < GLO) y = 2 * GLO - y;
  if (y > GHI) y = 2 * GHI - y;
  return y;
}

// which well the particle is in, with a dead zone |x| < SIDE so that recrossings of the top are not counted
const sideOf = (x, side) => (x > SIDE ? 1 : x < -SIDE ? -1 : side);

// barrier of the estimated profile: its value at x = 0 above the mean of the two minima; and the profile itself
function profile(b, scale, lo = -1.6, hi = 1.6, n = 161) {
  const xs = [], F = [];
  for (let i = 0; i < n; i++) { const x = lo + (hi - lo) * i / (n - 1); xs.push(x); F.push(-scale * biasAt(b, x)); }
  return { xs, F };
}
function barrierEstimate(b, scale) {
  let left = Infinity, right = Infinity;
  for (let x = -1.5; x <= -0.5 + 1e-9; x += 0.01) left = Math.min(left, -scale * biasAt(b, x));
  for (let x = 0.5; x <= 1.5 + 1e-9; x += 0.01) right = Math.min(right, -scale * biasAt(b, x));
  return -scale * biasAt(b, 0) - 0.5 * (left + right);
}

// Kramers' estimate of the mean waiting time for one crossing without bias (overdamped, m gamma = 1):
// tau = 2 pi / (omega_0 omega_b) exp(barrier / kT), with omega_0^2 = U''(1) = 8 and omega_b^2 = -U''(0) = 4
const kramersTime = (kT) => 2 * Math.PI / Math.sqrt(32) * Math.exp(1 / kT);

// a whole run, for tests: returns the bias, the number of crossings and the time of the first one
function simulate({ kT = 0.15, height = 0.03, width = 0.1, tempered = false, bias = true, time = 100, seed = 1, x0 = -1 } = {}) {
  const gauss = gaussian(seeded(seed)), b = makeBias(), per = Math.round(TAU_G / DT), n = Math.round(time / DT);
  let x = x0, side = -1, crossings = 0, first = null, sum2 = 0;
  for (let i = 1; i <= n; i++) {
    x = step(x, bias ? b : null, kT, DT, gauss);
    sum2 += (x + 1) * (x + 1);
    const s = sideOf(x, side);
    if (s !== side) { side = s; crossings++; if (first === null) first = i * DT; }
    if (bias && i % per === 0) addHill(b, x, hillHeight(height, biasAt(b, x), kT, tempered), width);
  }
  return { bias: b, crossings, first, x, meanSq: sum2 / n };
}

const W = 1000, H = 400, PL = 62, PR = 560, PT = 26, PB = 345, QL = 650, QR = 975, QT = 26, QB = 345;
const XLO = -1.9, XHI = 1.9, QXLO = -1.6, QXHI = 1.6, FLO = -0.15, FHI = 1.75;
const KMIN = 0.08, KMAX = 0.4, HMIN = 0.005, HMAX = 0.1, SMIN = 0.04, SMAX = 0.3, SPEEDS = [40, 160, 640];

const CSS = `
.md-root { --md-fg: #212529; --md-muted: #6c757d; --md-border: #ced4da; --md-btn: #f8f9fa; --md-card: #ffffff;
  --md-teal: ${TEAL}; --md-orange: ${ORANGE}; --md-red: ${CARDINAL}; --md-grid: #e9ecef; --md-on: #e7f1f4;
  --md-fill: rgba(224,123,0,0.30);
  color: var(--md-fg); background: var(--md-card); border: 1px solid var(--md-border); border-radius: 10px;
  padding: 0.7em 1em; text-align: left; line-height: 1.4; letter-spacing: normal; font-family: inherit;
  box-sizing: border-box; max-width: 100%; margin: 0.6em 0 1.2em; }
.md-root.md-dark { --md-fg: #e9ecef; --md-muted: #adb5bd; --md-border: #495057; --md-btn: #2b3035; --md-card: #1e2125;
  --md-teal: #45a9c6; --md-orange: #f59f3a; --md-red: #f05d6f; --md-grid: #343a40; --md-on: #1f3a44;
  --md-fill: rgba(245,159,58,0.32); }
.md-controls { display: flex; flex-wrap: wrap; align-items: center; gap: 0.4em 1.2em; margin: 0 0 0.3em; }
.md-btns { display: flex; flex-wrap: wrap; gap: 0.35em; }
.md-btn { font: inherit; color: var(--md-fg); background: var(--md-btn); border: 1px solid var(--md-border);
  border-radius: 999px; padding: 0.12em 0.75em; cursor: pointer; line-height: 1.5; margin: 0; }
.md-btn:hover { border-color: ${TEAL}; }
.md-btn.md-active { border-color: var(--md-teal); background: var(--md-on); font-weight: 600; }
.md-slider { display: flex; align-items: center; gap: 0.5em; }
.md-slider input { width: 7em; accent-color: ${TEAL}; }
.md-val { font-variant-numeric: tabular-nums; min-width: 2.6em; color: var(--md-muted); }
.md-plot { display: block; width: 100%; height: auto; }
.md-plot text { font-family: inherit; fill: var(--md-fg); }
.md-status { font-weight: 600; margin: 0.2em 0 0; min-height: 2.8em; font-variant-numeric: tabular-nums; }
.md-note { color: var(--md-muted); }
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
  const clamp = (v, lo, hi, d) => Math.max(lo, Math.min(hi, Number.isFinite(+v) ? +v : d));

  const style = html("style", null, el); style.textContent = CSS;
  const root = html("div", "md-root", el);
  root.setAttribute("data-prevent-swipe", "");
  root.style.fontSize = get("fontSize", "15px");

  let kT = clamp(get("kT", 0.15), KMIN, KMAX, 0.15);
  let height = clamp(get("height", 0.03), HMIN, HMAX, 0.03);
  let sigma = clamp(get("width", 0.1), SMIN, SMAX, 0.1);
  let biasOn = false, tempered = false, running = true, speed = SPEEDS[0];
  const gauss = gaussian();
  const per = Math.round(TAU_G / DT);
  let b, x, t, steps, side, crossings, first, top;

  // controls
  const controls = html("div", "md-controls", root);
  const button = (parent, text, fn) => {
    const e = html("button", "md-btn", parent, text); e.type = "button";
    e.addEventListener("click", () => { e.blur(); fn(); });
    return e;
  };
  const slider = (label, min, max, stepSize, value) => {
    const box = html("label", "md-slider", controls);
    html("span", null, box).innerHTML = label;
    const input = html("input", null, box); input.type = "range"; input.min = min; input.max = max; input.step = stepSize; input.value = value;
    const val = html("span", "md-val", box);
    input.addEventListener("change", () => input.blur());
    return { input, val };
  };
  const btnsB = html("div", "md-btns", controls);
  const bBias = button(btnsB, "bias off", () => { biasOn = !biasOn; sync(); draw(); });
  const bWT = button(btnsB, "well-tempered", () => { tempered = !tempered; reset(); draw(); });
  const sH = slider("hill height", HMIN, HMAX, 0.005, height);
  const sS = slider("hill width", SMIN, SMAX, 0.01, sigma);
  const sK = slider("temperature k<sub>B</sub>T", KMIN, KMAX, 0.01, kT);
  const btns = html("div", "md-btns", controls);
  button(btns, "reset", () => { reset(); draw(); });
  const bRun = button(btns, "pause", () => { running = !running; sync(); });
  const bSpeed = button(btns, "speed ×1", () => { speed = SPEEDS[(SPEEDS.indexOf(speed) + 1) % SPEEDS.length]; sync(); });
  function sync() {
    bBias.textContent = biasOn ? "bias on" : "bias off"; bBias.classList.toggle("md-active", biasOn);
    bWT.classList.toggle("md-active", tempered);
    bRun.textContent = running ? "pause" : "run"; bRun.classList.toggle("md-active", !running);
    bSpeed.textContent = "speed ×" + speed / SPEEDS[0]; bSpeed.classList.toggle("md-active", speed !== SPEEDS[0]);
  }

  // plot: the landscape with the particle on the left, the estimate of the profile on the right
  const plot = svg("svg", { viewBox: `0 0 ${W} ${H}`, class: "md-plot", role: "img",
    "aria-label": "a particle in a double well that is filled by the Gaussian hills of metadynamics, and the free-energy profile estimated from the bias against the exact one" }, root);
  const lab = (px, py, str, o = {}) => { const e = svg("text", Object.assign({ x: px, y: py, "font-size": 16 }, o), plot); e.textContent = str; return e; };
  const muted = "fill: var(--md-muted)";
  const X = (v) => PL + (v - XLO) / (XHI - XLO) * (PR - PL);
  const Y = (u) => PB - (u + 0.12 * top) / (1.12 * top) * (PB - PT);
  const QX = (v) => QL + (v - QXLO) / (QXHI - QXLO) * (QR - QL);
  const QY = (f) => QB - (f - FLO) / (FHI - FLO) * (QB - QT);

  const id = "md-clip-" + (uid++);
  const defs = svg("defs", {}, plot);
  svg("rect", { x: PL, y: PT, width: PR - PL, height: PB - PT }, svg("clipPath", { id: id + "a" }, defs));
  svg("rect", { x: QL, y: QT, width: QR - QL, height: QB - QT }, svg("clipPath", { id: id + "b" }, defs));

  // left panel
  svg("line", { x1: PL, x2: PR, y1: PB, y2: PB, stroke: "var(--md-muted)" }, plot);
  svg("line", { x1: PL, x2: PL, y1: PT, y2: PB, stroke: "var(--md-muted)" }, plot);
  lab(18, (PT + PB) / 2, "energy", { "text-anchor": "middle", style: muted, transform: `rotate(-90 18 ${(PT + PB) / 2})` });
  const yTicks = svg("g", {}, plot);
  for (const v of [-1, 0, 1]) {
    svg("line", { x1: X(v), x2: X(v), y1: PB, y2: PB + 5, stroke: "var(--md-muted)" }, plot);
    lab(X(v), PB + 21, v === 0 ? "0" : v > 0 ? "1" : "−1", { "text-anchor": "middle", style: muted, "font-size": 14 });
  }
  lab(PR, PB + 21, "x", { "text-anchor": "end", style: muted, "font-size": 14 });
  const gP = svg("g", { "clip-path": `url(#${id}a)` }, plot);
  const fillPath = svg("path", { fill: "var(--md-fill)", stroke: "none" }, gP);
  const biasPath = svg("path", { fill: "none", stroke: "var(--md-orange)", "stroke-width": 2, "stroke-linejoin": "round" }, gP);
  const uPath = svg("path", { fill: "none", stroke: "var(--md-fg)", "stroke-width": 2.6, "stroke-linejoin": "round" }, gP);
  const dot = svg("circle", { r: 9, fill: "var(--md-red)" }, gP);
  lab(PL + 10, PT - 9, "U(x)", { "font-size": 15, "font-weight": 600 });
  lab(PL + 62, PT - 9, "U(x) + bias V(x, t)", { "font-size": 15, "font-weight": 600, style: "fill: var(--md-orange)" });

  // right panel
  svg("line", { x1: QL, x2: QR, y1: QB, y2: QB, stroke: "var(--md-muted)" }, plot);
  svg("line", { x1: QL, x2: QL, y1: QT, y2: QB, stroke: "var(--md-muted)" }, plot);
  for (const v of [-1, 0, 1]) {
    svg("line", { x1: QX(v), x2: QX(v), y1: QB, y2: QB + 5, stroke: "var(--md-muted)" }, plot);
    lab(QX(v), QB + 21, v === 0 ? "0" : v > 0 ? "1" : "−1", { "text-anchor": "middle", style: muted, "font-size": 14 });
  }
  for (const v of [0, 0.5, 1, 1.5]) {
    svg("line", { x1: QL - 5, x2: QL, y1: QY(v), y2: QY(v), stroke: "var(--md-muted)" }, plot);
    lab(QL - 9, QY(v) + 5, String(v), { "text-anchor": "end", style: muted, "font-size": 14 });
  }
  lab(QR, QB + 21, "x", { "text-anchor": "end", style: muted, "font-size": 14 });
  const gQ = svg("g", { "clip-path": `url(#${id}b)` }, plot);
  const exactPath = svg("path", { fill: "none", stroke: "var(--md-fg)", "stroke-width": 2, "stroke-dasharray": "7 5" }, gQ);
  const estPath = svg("path", { fill: "none", stroke: "var(--md-teal)", "stroke-width": 2.8, "stroke-linejoin": "round" }, gQ);
  lab(QL + 10, QT - 9, "exact F(x)", { "font-size": 15, "font-weight": 600 });
  const estLab = lab(QL + 105, QT - 9, "", { "font-size": 15, "font-weight": 600, style: "fill: var(--md-teal)" });
  {
    let d = "";
    for (let i = 0; i <= 160; i++) { const v = QXLO + (QXHI - QXLO) * i / 160; d += (i ? "L" : "M") + QX(v).toFixed(1) + "," + QY(U(v)).toFixed(1); }
    exactPath.setAttribute("d", d);
  }

  const status = html("div", "md-status", root);
  if (get("status", true) === false) status.style.display = "none";
  const note = html("div", "md-note", root);
  if (get("note", true) === false) note.style.display = "none";
  note.innerHTML = "An overdamped particle in U(x) = (x² − 1)², barrier height 1. With the bias on, a Gaussian hill is added under the particle " +
    `every ${TAU_G} time units. Ordinary metadynamics keeps the hills at full height; well-tempered metadynamics shrinks them as the bias grows ` +
    `(bias factor ${BIAS_FACTOR}), and the estimate is then −(${BIAS_FACTOR}/${BIAS_FACTOR - 1}) V. Changing a slider or the well-tempered switch starts a new run.`;

  function reset() {
    b = makeBias(); x = -1; t = 0; steps = 0; side = -1; crossings = 0; first = null; top = 1.6;
    sync();
  }

  function advance() {
    for (let i = 0; i < speed; i++) {
      x = step(x, biasOn ? b : null, kT, DT, gauss);
      steps++;
      const s = sideOf(x, side);
      if (s !== side) { side = s; crossings++; if (first === null) first = steps * DT; }
      if (biasOn && steps % per === 0) addHill(b, x, hillHeight(height, biasAt(b, x), kT, tempered), sigma);
    }
    t = steps * DT;
  }

  function draw() {
    sH.val.textContent = height.toFixed(3); sS.val.textContent = sigma.toFixed(2); sK.val.textContent = kT.toFixed(2);

    // vertical range follows the filled level, slowly
    let level = 0;
    for (let v = -1.3; v <= 1.3; v += 0.05) level = Math.max(level, U(v) + biasAt(b, v));
    const want = Math.max(1.6, 1.3 * level);
    top += (want - top) * (want > top ? 0.2 : 0.02);

    let du = "", dv = "", back = "";
    for (let i = 0; i <= 190; i++) {
      const v = XLO + (XHI - XLO) * i / 190, u = Math.min(U(v), 3 * top), w = Math.min(U(v) + biasAt(b, v), 3 * top);
      du += (i ? "L" : "M") + X(v).toFixed(1) + "," + Y(u).toFixed(1);
      dv += (i ? "L" : "M") + X(v).toFixed(1) + "," + Y(w).toFixed(1);
      back = "L" + X(v).toFixed(1) + "," + Y(u).toFixed(1) + back;
    }
    uPath.setAttribute("d", du); biasPath.setAttribute("d", b.hills ? dv : ""); fillPath.setAttribute("d", b.hills ? dv + back + "Z" : "");
    const xc = Math.max(XLO, Math.min(XHI, x));
    dot.setAttribute("cx", X(xc).toFixed(1)); dot.setAttribute("cy", (Y(Math.min(U(xc) + biasAt(b, xc), 3 * top)) - 10).toFixed(1));

    while (yTicks.firstChild) yTicks.removeChild(yTicks.firstChild);
    const stepY = top < 2.6 ? 0.5 : top < 5.2 ? 1 : top < 13 ? 2 : 5;
    for (let v = 0; v <= top + 1e-9; v += stepY) {
      svg("line", { x1: PL - 5, x2: PL, y1: Y(v), y2: Y(v), stroke: "var(--md-muted)" }, yTicks);
      const e = svg("text", { x: PL - 9, y: Y(v) + 5, "font-size": 14, "text-anchor": "end", style: muted }, yTicks); e.textContent = String(v);
    }

    // the estimate of F from the bias, shifted so that its lower minimum is at zero
    const scale = estimateScale(tempered);
    estLab.textContent = b.hills ? (tempered ? `estimate −(${BIAS_FACTOR}/${BIAS_FACTOR - 1}) V` : "estimate −V") : "";
    let dq = "";
    if (b.hills) {
      const p = profile(b, scale, QXLO, QXHI, 161);
      let lo = Infinity;
      for (const f of p.F) lo = Math.min(lo, f);
      dq = p.xs.map((v, i) => (i ? "L" : "M") + QX(v).toFixed(1) + "," + QY(Math.min(2 * FHI, p.F[i] - lo)).toFixed(1)).join("");
    }
    estPath.setAttribute("d", dq);

    const est = barrierEstimate(b, scale), err = (est - 1) / kT;
    const head = `barrier ${(1 / kT).toFixed(1)} k<sub>B</sub>T &nbsp; t = ${t.toFixed(0)} &nbsp; hills: ${b.hills} &nbsp; crossings: ${crossings} &nbsp; ` +
      `barrier from the bias: ${crossings >= 2 ? (est / kT).toFixed(1) + " k<sub>B</sub>T" : "–"} &nbsp; error: ${crossings >= 2 ? (err >= 0 ? "+" : "−") + Math.abs(err).toFixed(1) + " k<sub>B</sub>T" : "–"}`;
    let v;
    const wait = kramersTime(kT), waitStr = wait < 1e4 ? String(Math.round(wait / 10) * 10) : `10<sup>${Math.round(Math.log10(wait))}</sup>`;
    if (!biasOn && !b.hills) v = crossings
      ? `No bias: ${crossings} crossing${crossings > 1 ? "s" : ""} so far; the expected wait for each is about ${waitStr} time units.`
      : `No bias: the particle stays in its well. The expected wait for one crossing is about ${waitStr} time units.`;
    else if (!biasOn) v = "The bias is frozen: the particle now moves in the filled landscape U + V.";
    else if (crossings === 0) v = "Hills pile up under the particle and push it out of the places it has already visited.";
    else if (crossings < 2) v = `First crossing at t = ${first.toFixed(0)}. The second well is filling now; the estimate is not yet meaningful.`;
    else if (tempered) v = "Both wells are full. The hills are shrinking, and the estimate settles onto the exact profile.";
    else v = "Both wells are full. The estimate follows the exact profile, and the hills that keep arriving make it fluctuate.";
    status.innerHTML = head + "<br>" + v;
  }

  sH.input.addEventListener("input", () => { height = +sH.input.value; reset(); draw(); });
  sS.input.addEventListener("input", () => { sigma = +sS.input.value; reset(); draw(); });
  sK.input.addEventListener("input", () => { kT = +sK.input.value; reset(); draw(); });

  // run only while on screen: a page can hold several widgets, and a deck keeps hidden slides in the DOM
  let visible = true, raf = 0, alive = true;
  const io = typeof IntersectionObserver !== "undefined"
    ? new IntersectionObserver((entries) => { visible = entries[entries.length - 1].isIntersecting; }) : null;
  if (io) io.observe(root);
  function tick() {
    if (!alive) return;
    if (running && visible) { advance(); draw(); }
    raf = requestAnimationFrame(tick);
  }

  const html0 = typeof document !== "undefined" ? document.documentElement : null;
  const syncDark = () => {
    const dark = !!html0 && html0.classList.contains("dark");
    if (dark !== root.classList.contains("md-dark")) root.classList.toggle("md-dark", dark);
  };
  const obs = html0 && typeof MutationObserver !== "undefined" ? new MutationObserver(syncDark) : null;
  if (obs) obs.observe(html0, { attributes: true, attributeFilter: ["class"] });

  syncDark();
  reset(); draw();
  raf = requestAnimationFrame(tick);
  return () => { alive = false; cancelAnimationFrame(raf); if (obs) obs.disconnect(); if (io) io.disconnect(); };
}

export default { render };
export { U, dU, makeBias, biasAt, biasSlope, addHill, hillHeight, estimateScale, step, sideOf, profile, barrierEstimate,
  kramersTime, simulate, gaussian, seeded, DT, TAU_G, BIAS_FACTOR };
