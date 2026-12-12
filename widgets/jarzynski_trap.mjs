// Work distribution of a Brownian bead in a harmonic trap that is switched in a finite time, and the Jarzynski equality.
//
// Overdamped Langevin dynamics, m gamma dx/dt = -dU/dx + R(t), in reduced units: friction coefficient m gamma = 1,
// trap stiffness 1, so the relaxation time of the bead in the trap is tau_r = 1; k_B T is set by a slider.
// Two protocols, both starting from equilibrium:
//   drag    : U(x, lam) = (x - lam)^2 / 2, the centre lam goes from 0 to L = 3 at constant speed; Delta F = 0.
//   tighten : U(x, lam) = lam x^2 / 2, the stiffness lam goes from 1 to 4; Delta F = (k_B T / 2) ln 4 = k_B T ln 2.
// The switching time is tau = 3 / speed. One step of the protocol is a work step (lam changes, x frozen, the energy
// change is work) followed by a heat step (x relaxes in the fixed potential, solved exactly for a harmonic trap).
// With this splitting the Jarzynski and Crooks relations hold exactly for any number of steps.
// Left: the trap with the bead, above the work accumulated along the current trajectory.
// Right: the histogram of the work of all trajectories, with three markers: Delta F, the mean work, and the
// Jarzynski estimate -k_B T ln < exp(-W / k_B T) >.
//
// anywidget shape, export default { render({ model, el }) }, reading only model.get. No dependencies.
// Model keys, optional: fontSize (CSS size), speed (0.1 to 30, default 1), kT (0.3 to 2, default 1),
// protocol ("drag" or "tighten"), status and note (false hides the verdict or the description).

const TEAL = "#107895", CARDINAL = "#C8102E", ORANGE = "#e07b00";
const SVGNS = "http://www.w3.org/2000/svg";

const LDRAG = 3, K0 = 1, K1 = 4, ZETA = 1;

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

// the two protocols: the control parameter lam runs from lam0 to lam1; the trap has centre(lam) and stiffness(lam)
const PROTOCOLS = {
  drag: { lam0: 0, lam1: LDRAG, center: (lam) => lam, stiffness: () => 1, dF: () => 0 },
  tighten: { lam0: K0, lam1: K1, center: () => 0, stiffness: (lam) => lam, dF: (kT) => 0.5 * kT * Math.log(K1 / K0) },
};
const energy = (p, x, lam) => { const d = x - p.center(lam); return 0.5 * p.stiffness(lam) * d * d; };

// exact overdamped Langevin step of length dt in the potential k (x - center)^2 / 2
function ouStep(x, center, k, dt, kT, gauss) {
  const c = Math.exp(-k * dt / ZETA);
  return center + (x - center) * c + Math.sqrt(kT / k * (1 - c * c)) * gauss();
}

// one step of the protocol for the state s = { x, W }: work step lamOld -> lamNew at fixed x, then a heat step
function protocolStep(p, s, lamOld, lamNew, dt, kT, gauss) {
  const W = s.W + energy(p, s.x, lamNew) - energy(p, s.x, lamOld);
  return { x: ouStep(s.x, p.center(lamNew), p.stiffness(lamNew), dt, kT, gauss), W };
}

// a starting position drawn from equilibrium at lam0
const equilibrium = (p, kT, gauss) => p.center(p.lam0) + Math.sqrt(kT / p.stiffness(p.lam0)) * gauss();

// work of one whole trajectory: n steps over a switching time tau
function workOfTrajectory(p, tau, n, kT, gauss) {
  let s = { x: equilibrium(p, kT, gauss), W: 0 };
  const dl = (p.lam1 - p.lam0) / n, dt = tau / n;
  for (let j = 0; j < n; j++) s = protocolStep(p, s, p.lam0 + j * dl, p.lam0 + (j + 1) * dl, dt, kT, gauss);
  return s.W;
}

// mean work for the dragged trap in continuous time; the work is Gaussian with variance 2 kT times the mean
function meanWorkDrag(L, tau) {
  return ZETA * L * L / tau * (1 - (1 - Math.exp(-tau)) / tau);
}

// the same for the discrete protocol with n steps (exact for the scheme used here)
function meanWorkDragDiscrete(L, tau, n) {
  const d = L / n, c = Math.exp(-tau / n / ZETA);
  let m = 0, W = 0;                                  // m is the mean of x - lam
  for (let j = 0; j < n; j++) { W += -d * m + 0.5 * d * d; m = (m - d) * c; }
  return W;
}

// Jarzynski estimate -kT ln < exp(-W / kT) >, computed without overflow
function jarzynski(works, kT) {
  let lo = Infinity;
  for (const w of works) if (w < lo) lo = w;
  let sum = 0;
  for (const w of works) sum += Math.exp(-(w - lo) / kT);
  return lo - kT * Math.log(sum / works.length);
}

// number of protocol steps for a switching time tau
const stepsFor = (tau) => Math.max(20, Math.min(1500, Math.round(tau / 0.02)));

const W = 1000, H = 400, PL = 70, PR = 400, UT = 22, UB = 200, HT = 238, HB = 350, QL = 520, QR = 975, QT = 22, QB = 350;
const UMAX = 4.5, NBIN = 44, SMIN = -1, SMAX = Math.log10(30), KMIN = 0.3, KMAX = 2, BATCH = [0, 20, 200], KEEP = 10;

const CSS = `
.jz-root { --jz-fg: #212529; --jz-muted: #6c757d; --jz-border: #ced4da; --jz-btn: #f8f9fa; --jz-card: #ffffff;
  --jz-teal: ${TEAL}; --jz-orange: ${ORANGE}; --jz-red: ${CARDINAL}; --jz-grid: #e9ecef; --jz-on: #e7f1f4;
  --jz-fill: rgba(16,120,149,0.28); --jz-shade: rgba(108,117,125,0.14);
  color: var(--jz-fg); background: var(--jz-card); border: 1px solid var(--jz-border); border-radius: 10px;
  padding: 0.7em 1em; text-align: left; line-height: 1.4; letter-spacing: normal; font-family: inherit;
  box-sizing: border-box; max-width: 100%; margin: 0.6em 0 1.2em; }
.jz-root.jz-dark { --jz-fg: #e9ecef; --jz-muted: #adb5bd; --jz-border: #495057; --jz-btn: #2b3035; --jz-card: #1e2125;
  --jz-teal: #45a9c6; --jz-orange: #f59f3a; --jz-red: #f05d6f; --jz-grid: #343a40; --jz-on: #1f3a44;
  --jz-fill: rgba(69,169,198,0.32); --jz-shade: rgba(173,181,189,0.14); }
.jz-controls { display: flex; flex-wrap: wrap; align-items: center; gap: 0.4em 1.2em; margin: 0 0 0.3em; }
.jz-btns { display: flex; flex-wrap: wrap; gap: 0.35em; }
.jz-btn { font: inherit; color: var(--jz-fg); background: var(--jz-btn); border: 1px solid var(--jz-border);
  border-radius: 999px; padding: 0.12em 0.75em; cursor: pointer; line-height: 1.5; margin: 0; }
.jz-btn:hover { border-color: ${TEAL}; }
.jz-btn.jz-active { border-color: var(--jz-teal); background: var(--jz-on); font-weight: 600; }
.jz-slider { display: flex; align-items: center; gap: 0.5em; }
.jz-slider input { width: 8.5em; accent-color: ${TEAL}; }
.jz-val { font-variant-numeric: tabular-nums; min-width: 2.8em; color: var(--jz-muted); }
.jz-plot { display: block; width: 100%; height: auto; }
.jz-plot text { font-family: inherit; fill: var(--jz-fg); }
.jz-status { font-weight: 600; margin: 0.2em 0 0; min-height: 2.8em; font-variant-numeric: tabular-nums; }
.jz-note { color: var(--jz-muted); }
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

// round tick positions for an axis from lo to hi
function ticks(lo, hi, target = 6) {
  const raw = (hi - lo) / target, mag = 10 ** Math.floor(Math.log10(raw)), r = raw / mag;
  const step = (r < 1.5 ? 1 : r < 3.5 ? 2 : r < 7.5 ? 5 : 10) * mag;
  const out = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) out.push(Math.abs(v) < 1e-9 ? 0 : +v.toFixed(6));
  return out;
}

let uid = 0;

function render({ model, el }) {
  const get = (k, d) => { try { const v = model.get(k); return v === undefined || v === null ? d : v; } catch (e) { return d; } };

  const style = html("style", null, el); style.textContent = CSS;
  const root = html("div", "jz-root", el);
  root.setAttribute("data-prevent-swipe", "");
  root.style.fontSize = get("fontSize", "15px");

  let kT = Math.max(KMIN, Math.min(KMAX, +get("kT", 1) || 1));
  let speed = Math.max(10 ** SMIN, Math.min(10 ** SMAX, +get("speed", 1) || 1));
  let name = get("protocol", "drag") === "tighten" ? "tighten" : "drag";
  let running = true, batch = BATCH[0];
  const gauss = gaussian();
  let p, tau, n, dF, lo, hi, exact;                    // protocol, switching time, steps, Delta F / kT, axis range, exact mean / kT
  let hist, N, sumW, lse, below, cur, traces, xLo, xHi;

  // controls
  const controls = html("div", "jz-controls", root);
  const btnsP = html("div", "jz-btns", controls);
  const slider = (label, min, max, stepSize, value) => {
    const box = html("label", "jz-slider", controls);
    html("span", null, box).innerHTML = label;
    const input = html("input", null, box); input.type = "range"; input.min = min; input.max = max; input.step = stepSize; input.value = value;
    const val = html("span", "jz-val", box);
    input.addEventListener("change", () => input.blur());
    return { input, val };
  };
  const button = (parent, text, fn) => {
    const b = html("button", "jz-btn", parent, text); b.type = "button";
    b.addEventListener("click", () => { b.blur(); fn(); });
    return b;
  };
  const bDrag = button(btnsP, "drag the trap", () => { name = "drag"; setup(); draw(); });
  const bTight = button(btnsP, "tighten the trap", () => { name = "tighten"; setup(); draw(); });
  const sS = slider("switching speed", SMIN, SMAX, 0.01, Math.log10(speed));
  const sK = slider("temperature k<sub>B</sub>T", KMIN, KMAX, 0.01, kT);
  const btns = html("div", "jz-btns", controls);
  button(btns, "reset", () => { setup(); draw(); });
  const setRun = (on) => { running = on; bRun.textContent = running ? "pause" : "run"; bRun.classList.toggle("jz-active", !running); };
  const bRun = button(btns, "pause", () => setRun(!running));
  const batchLabel = () => batch ? `+${batch} per frame` : "one at a time";
  const bBatch = button(btns, batchLabel(), () => { batch = BATCH[(BATCH.indexOf(batch) + 1) % BATCH.length]; bBatch.textContent = batchLabel(); bBatch.classList.toggle("jz-active", batch > 0); });

  // plot: the trap above the work trace on the left, the work histogram on the right
  const plot = svg("svg", { viewBox: `0 0 ${W} ${H}`, class: "jz-plot", role: "img",
    "aria-label": "a Brownian bead in a harmonic trap that is switched in a finite time, the work accumulated along the trajectory, and the histogram of the work of many trajectories" }, root);
  const lab = (x, y, str, o = {}) => { const e = svg("text", Object.assign({ x, y, "font-size": 16 }, o), plot); e.textContent = str; return e; };
  const muted = "fill: var(--jz-muted)";
  const X = (x) => PL + (x - xLo) / (xHi - xLo) * (PR - PL);
  const UY = (u) => UB - u / UMAX * (UB - UT);
  const WY = (w) => HB - (w - lo) / (hi - lo) * (HB - HT);
  const WX = (w) => QL + (w - lo) / (hi - lo) * (QR - QL);

  const id = "jz-clip-" + (uid++);
  const defs = svg("defs", {}, plot);
  svg("rect", { x: PL, y: UT, width: PR - PL, height: UB - UT }, svg("clipPath", { id: id + "a" }, defs));
  svg("rect", { x: PL, y: HT, width: PR - PL, height: HB - HT }, svg("clipPath", { id: id + "b" }, defs));
  svg("rect", { x: QL, y: QT, width: QR - QL, height: QB - QT }, svg("clipPath", { id: id + "c" }, defs));

  // trap panel
  svg("rect", { x: PL, y: UT, width: PR - PL, height: UB - UT, fill: "none", stroke: "var(--jz-grid)" }, plot);
  lab(20, (UT + UB) / 2, "U(x)", { "text-anchor": "middle", style: muted, transform: `rotate(-90 20 ${(UT + UB) / 2})` });
  const gU = svg("g", { "clip-path": `url(#${id}a)` }, plot);
  const startPath = svg("path", { fill: "none", stroke: "var(--jz-muted)", "stroke-width": 1.6, "stroke-dasharray": "6 5" }, gU);
  const endPath = svg("path", { fill: "none", stroke: "var(--jz-muted)", "stroke-width": 1.6, "stroke-dasharray": "6 5" }, gU);
  const trapPath = svg("path", { fill: "none", stroke: "var(--jz-fg)", "stroke-width": 2.6, "stroke-linejoin": "round" }, gU);
  const dot = svg("circle", { r: 9, fill: "var(--jz-red)" }, gU);
  const trapLab = lab(PL, UT - 7, "", { style: muted, "font-size": 14 });
  const xTicks = svg("g", {}, plot);
  lab(PR, UB + 20, "x", { "text-anchor": "end", style: muted, "font-size": 14 });

  // work trace panel
  svg("line", { x1: PL, x2: PR, y1: HB, y2: HB, stroke: "var(--jz-muted)" }, plot);
  svg("line", { x1: PL, x2: PL, y1: HT, y2: HB, stroke: "var(--jz-muted)" }, plot);
  lab(20, (HT + HB) / 2, "work so far", { "text-anchor": "middle", style: muted, "font-size": 14, transform: `rotate(-90 20 ${(HT + HB) / 2})` });
  lab(PL, HB + 20, "start", { style: muted, "font-size": 14 });
  lab(PR, HB + 20, "end of protocol", { "text-anchor": "end", style: muted, "font-size": 14 });
  const gW = svg("g", { "clip-path": `url(#${id}b)` }, plot);
  const dFLineW = svg("line", { x1: PL, x2: PR, stroke: "var(--jz-fg)", "stroke-width": 1.5 }, gW);
  const oldTraces = svg("path", { fill: "none", stroke: "var(--jz-teal)", "stroke-width": 1.2, opacity: 0.45, "stroke-linejoin": "round" }, gW);
  const curTrace = svg("path", { fill: "none", stroke: "var(--jz-red)", "stroke-width": 2.2, "stroke-linejoin": "round" }, gW);
  const yTicksW = svg("g", {}, plot);

  // histogram panel
  svg("line", { x1: QL, x2: QR, y1: QB, y2: QB, stroke: "var(--jz-muted)" }, plot);
  const gQ = svg("g", { "clip-path": `url(#${id}c)` }, plot);
  const shade = svg("rect", { y: QT, height: QB - QT, fill: "var(--jz-shade)" }, gQ);
  const histPath = svg("path", { fill: "var(--jz-fill)", stroke: "var(--jz-teal)", "stroke-width": 1.5, "stroke-linejoin": "round" }, gQ);
  const exactPath = svg("path", { fill: "none", stroke: "var(--jz-fg)", "stroke-width": 1.6, "stroke-linejoin": "round", opacity: 0.7 }, gQ);
  const mark = (color, dash) => svg("line", { y1: QT + 62, y2: QB, stroke: color, "stroke-width": 3, "stroke-dasharray": dash || "none" }, gQ);
  const mF = mark("var(--jz-fg)"), mW = mark("var(--jz-orange)", "9 5"), mJ = mark("var(--jz-red)");
  const tag = (row, color) => lab(0, QT + 16 + 20 * row, "", { style: `fill: ${color}`, "font-size": 15, "font-weight": 600 });
  const tF = tag(0, "var(--jz-fg)"), tW = tag(1, "var(--jz-orange)"), tJ = tag(2, "var(--jz-red)");
  const xTicksQ = svg("g", {}, plot);
  const wLab = lab((QL + QR) / 2, QB + 42, "", { "text-anchor": "middle", style: muted });
  svg("tspan", {}, wLab).textContent = "work W / k";
  svg("tspan", { dy: "0.3em", "font-size": "75%" }, wLab).textContent = "B";
  svg("tspan", { dy: "-0.225em" }, wLab).textContent = "T";
  const shadeLab = lab(0, QT + 84, "W < ΔF", { style: muted, "font-size": 14 });

  const status = html("div", "jz-status", root);
  if (get("status", true) === false) status.style.display = "none";
  const note = html("div", "jz-note", root);
  if (get("note", true) === false) note.style.display = "none";
  note.innerHTML = "An overdamped bead in a harmonic trap, started in equilibrium and switched in a time τ = 3 τ<sub>r</sub> / speed, " +
    "with τ<sub>r</sub> the relaxation time of the bead in the trap. Each repetition adds one work value to the histogram. " +
    "The Jarzynski estimate is −k<sub>B</sub>T ln⟨e<sup>−W/k<sub>B</sub>T</sup>⟩ over the trajectories collected so far.";

  const parabola = (lam) => {
    let d = "";
    for (let i = 0; i <= 120; i++) { const x = xLo + (xHi - xLo) * i / 120; d += (i ? "L" : "M") + X(x).toFixed(1) + "," + UY(Math.min(2 * UMAX, energy(p, x, lam))).toFixed(1); }
    return d;
  };

  function newTrajectory() { cur = { x: equilibrium(p, kT, gauss), W: 0, j: 0, trace: [[0, 0]] }; }

  function record(w) {                                  // w in units of kT
    const b = Math.max(0, Math.min(NBIN - 1, Math.floor((w - lo) / (hi - lo) * NBIN)));
    hist[b]++; N++; sumW += w;
    lse = N === 1 ? -w : Math.max(lse, -w) + Math.log1p(Math.exp(-Math.abs(lse + w)));
    if (w < dF) below++;
  }

  function setup() {
    p = PROTOCOLS[name];
    tau = 3 / speed; n = stepsFor(tau); dF = p.dF(kT) / kT;
    [xLo, xHi] = name === "drag" ? [-2.6, 5.6] : [-4.1, 4.1];
    exact = name === "drag" ? meanWorkDragDiscrete(LDRAG, tau, n) / kT : null;
    // axis range from a pilot run with a fixed seed (not added to the histogram)
    const g0 = gaussian(seeded(12345)), pilot = [];
    for (let i = 0; i < 400; i++) pilot.push(workOfTrajectory(p, tau, Math.min(n, 200), kT, g0) / kT);
    pilot.sort((a, b) => a - b);
    const a = Math.min(pilot[2], dF), b = Math.max(pilot[397], dF), pad = Math.max(0.25, 0.18 * (b - a));
    lo = name === "tighten" ? Math.min(0, a) - 0.04 * (b + pad) : a - pad; hi = b + pad;
    hist = new Float64Array(NBIN); N = 0; sumW = 0; lse = 0; below = 0; traces = [];
    newTrajectory();

    bDrag.classList.toggle("jz-active", name === "drag"); bTight.classList.toggle("jz-active", name === "tighten");
    startPath.setAttribute("d", parabola(p.lam0)); endPath.setAttribute("d", parabola(p.lam1));
    trapLab.textContent = name === "drag" ? "dashed: the trap at the start and at the end" : "dashed: the trap at the start (wide) and at the end";
    while (xTicks.firstChild) xTicks.removeChild(xTicks.firstChild);
    for (const x of name === "drag" ? [0, 3] : [-2, 0, 2]) {
      svg("line", { x1: X(x), x2: X(x), y1: UB, y2: UB + 5, stroke: "var(--jz-muted)" }, xTicks);
      const t = svg("text", { x: X(x), y: UB + 20, "font-size": 14, "text-anchor": "middle", style: muted }, xTicks); t.textContent = x;
    }
    while (yTicksW.firstChild) yTicksW.removeChild(yTicksW.firstChild);
    for (const w of ticks(lo, hi, 3)) {
      const t = svg("text", { x: PL - 8, y: WY(w) + 5, "font-size": 14, "text-anchor": "end", style: muted }, yTicksW); t.textContent = w;
    }
    while (xTicksQ.firstChild) xTicksQ.removeChild(xTicksQ.firstChild);
    for (const w of ticks(lo, hi, 7)) {
      svg("line", { x1: WX(w), x2: WX(w), y1: QB, y2: QB + 5, stroke: "var(--jz-muted)" }, xTicksQ);
      const t = svg("text", { x: WX(w), y: QB + 20, "font-size": 14, "text-anchor": "middle", style: muted }, xTicksQ); t.textContent = w;
    }
    dFLineW.setAttribute("y1", WY(dF)); dFLineW.setAttribute("y2", WY(dF));
    shade.setAttribute("x", QL); shade.setAttribute("width", Math.max(0, WX(dF) - QL));
    shadeLab.setAttribute("x", QL + 6); shadeLab.style.display = WX(dF) - QL > 70 ? "" : "none";
  }

  function advance() {
    // the visible trajectory: a fixed number of frames per repetition, whatever the number of steps
    const spf = Math.max(1, Math.round(n / 70)), dl = (p.lam1 - p.lam0) / n, dt = tau / n;
    for (let i = 0; i < spf; i++) {
      const s = protocolStep(p, cur, p.lam0 + cur.j * dl, p.lam0 + (cur.j + 1) * dl, dt, kT, gauss);
      cur.x = s.x; cur.W = s.W; cur.j++;
      cur.trace.push([cur.j / n, cur.W / kT]);
      if (cur.j >= n) {
        record(cur.W / kT);
        traces.push(cur.trace.filter((q, k, arr) => k % Math.ceil(arr.length / 80) === 0 || k === arr.length - 1));
        if (traces.length > KEEP) traces.shift();
        newTrajectory();
        break;
      }
    }
    // hidden repetitions that only fill the histogram
    const m = Math.min(batch, Math.floor(200000 / n));
    for (let i = 0; i < m; i++) record(workOfTrajectory(p, tau, n, kT, gauss) / kT);
  }

  const place = (line, text, w, str) => {
    const x = Math.max(QL + 2, Math.min(QR - 2, WX(w)));
    line.setAttribute("x1", x); line.setAttribute("x2", x);
    const right = x < QL + 0.62 * (QR - QL);
    text.setAttribute("x", right ? x + 8 : x - 8); text.setAttribute("text-anchor", right ? "start" : "end");
    text.textContent = str;
  };

  function draw() {
    sS.val.textContent = speed < 1 ? speed.toFixed(2) : speed.toFixed(1); sK.val.textContent = kT.toFixed(2);
    const lam = p.lam0 + (p.lam1 - p.lam0) * cur.j / n;
    trapPath.setAttribute("d", parabola(lam));
    const xc = Math.max(xLo, Math.min(xHi, cur.x));
    dot.setAttribute("cx", X(xc)); dot.setAttribute("cy", UY(Math.min(UMAX, energy(p, xc, lam))) - 9);

    const path = (tr) => tr.map((q, i) => (i ? "L" : "M") + (PL + q[0] * (PR - PL)).toFixed(1) + "," + WY(q[1]).toFixed(1)).join("");
    oldTraces.setAttribute("d", traces.map(path).join(""));
    curTrace.setAttribute("d", path(cur.trace));

    const bw = (hi - lo) / NBIN;
    let top = 0;
    for (let b = 0; b < NBIN; b++) top = Math.max(top, N ? hist[b] / (N * bw) : 0);
    let ex = null;
    if (exact !== null) {
      const sd = Math.sqrt(2 * exact);
      ex = [];
      for (let i = 0; i <= 160; i++) { const w = lo + (hi - lo) * i / 160; ex.push([w, Math.exp(-((w - exact) ** 2) / (2 * sd * sd)) / (sd * Math.sqrt(2 * Math.PI))]); }
      top = Math.max(top, 1 / (sd * Math.sqrt(2 * Math.PI)));
    }
    const PY = (d) => QB - d / (1.15 * (top || 1)) * (QB - QT - 70);
    let h = `M${QL},${QB}`;
    for (let b = 0; b < NBIN; b++) {
      const y = PY(N ? hist[b] / (N * bw) : 0).toFixed(1);
      h += `L${WX(lo + b * bw).toFixed(1)},${y}L${WX(lo + (b + 1) * bw).toFixed(1)},${y}`;
    }
    histPath.setAttribute("d", h + `L${QR},${QB}Z`);
    exactPath.setAttribute("d", ex ? ex.map((q, i) => (i ? "L" : "M") + WX(q[0]).toFixed(1) + "," + PY(q[1]).toFixed(1)).join("") : "");

    const mean = N ? sumW / N : NaN, jar = N ? -(lse - Math.log(N)) : NaN;
    place(mF, tF, dF, `ΔF = ${dF.toFixed(2)}`);
    place(mW, tW, N ? mean : dF, N ? `mean work ${mean.toFixed(2)}` : "mean work");
    place(mJ, tJ, N ? jar : dF, N ? `Jarzynski ${jar.toFixed(2)}` : "Jarzynski");
    mW.style.display = mJ.style.display = N ? "" : "none";

    const diss = exact !== null ? exact - dF : mean - dF;
    const need = Math.exp(diss), needStr = need < 1e4 ? String(Math.round(need)) : `10<sup>${Math.round(Math.log10(need))}</sup>`;
    let v;
    if (N < 20) v = "Collecting trajectories: every repetition of the same protocol gives a different amount of work.";
    else if (name === "tighten") v = `The mean work is ${Math.max(0, diss).toFixed(2)} k<sub>B</sub>T above ΔF, and about half of the trajectories fall below ΔF. The exponential average returns ΔF = k<sub>B</sub>T ln 2.`;
    else if (diss < 1) v = "Gentle dragging: the work stays close to ΔF, and a large share of the trajectories falls below it.";
    else if (N < 3 * need) v = `About ${diss.toFixed(1)} k<sub>B</sub>T is dissipated. The Jarzynski average needs well over e<sup>${diss.toFixed(1)}</sup> ≈ ${needStr} trajectories; until then it jumps with each rare low-work trajectory.`;
    else v = `The mean work overshoots ΔF by ${diss.toFixed(1)} k<sub>B</sub>T, yet the exponential average of the same data returns ΔF.`;
    const f = (u) => (N ? u.toFixed(2) : "–");
    status.innerHTML = `τ = ${tau < 1 ? tau.toFixed(2) : tau.toFixed(1)} τ<sub>r</sub> &nbsp; trajectories: ${N} &nbsp; ⟨W⟩ = ${f(mean)} &nbsp; ` +
      `Jarzynski: ${f(jar)} &nbsp; ΔF = ${dF.toFixed(2)} &nbsp; W &lt; ΔF: ${below}${N ? ` (${(100 * below / N).toFixed(0)}%)` : ""}<br>${v}`;
  }

  sS.input.addEventListener("input", () => { speed = 10 ** (+sS.input.value); setup(); draw(); });
  sK.input.addEventListener("input", () => { kT = +sK.input.value; setup(); draw(); });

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
    if (dark !== root.classList.contains("jz-dark")) root.classList.toggle("jz-dark", dark);
  };
  const obs = html0 && typeof MutationObserver !== "undefined" ? new MutationObserver(syncDark) : null;
  if (obs) obs.observe(html0, { attributes: true, attributeFilter: ["class"] });

  syncDark();
  setup(); draw();
  raf = requestAnimationFrame(tick);
  return () => { alive = false; cancelAnimationFrame(raf); if (obs) obs.disconnect(); if (io) io.disconnect(); };
}

export default { render };
export { PROTOCOLS, energy, ouStep, protocolStep, equilibrium, workOfTrajectory, meanWorkDrag, meanWorkDragDiscrete,
  jarzynski, stepsFor, gaussian, seeded, ticks };
