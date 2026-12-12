// An ensemble of overdamped Brownian particles relaxing to the Boltzmann distribution: the Fokker-Planck equation, live.
//
// Reduced units: the friction coefficient m*gamma is 1, so the mobility is 1 and D = k_B T. Each particle follows
// dx/dt = F(x) + sqrt(2 k_B T) eta(t), integrated with the Euler-Maruyama scheme. All particles are released from the
// same point x0 in one of three potentials: a harmonic trap U = 2 x^2, the double well U = (x^2 - 1)^2 (barrier 1),
// or the tilted double well U = (x^2 - 1)^2 + 0.25 x, whose left well is the deeper one.
// Left: the potential with a sample of the particles on it, above the histogram of all particles against the
// Boltzmann density exp(-U / k_B T) / Z. Right: the free energy above its equilibrium value,
// (F[p] - F_eq) / k_B T = D_KL(p || p_eq), estimated from the histogram, against time on logarithmic axes. A histogram
// of N particles cannot resolve a divergence below about (bins - 1) / 2N, which is drawn as a shaded noise floor.
//
// anywidget shape, export default { render({ model, el }) }, reading only model.get. No dependencies.
// Model keys, optional: fontSize (CSS size), kT (default 0.3), potential ("harmonic", "double" or "tilted", default
// "double"), x0 (release point, default 1.2), status and note (false hides the verdict or the description).

const TEAL = "#107895", CARDINAL = "#C8102E", ORANGE = "#e07b00";
const SVGNS = "http://www.w3.org/2000/svg";

const POTENTIALS = {
  harmonic: { label: "harmonic", U: (x) => 2 * x * x, F: (x) => -4 * x },
  double: { label: "double well", U: (x) => (x * x - 1) * (x * x - 1), F: (x) => -4 * x * (x * x - 1) },
  tilted: { label: "tilted double well", U: (x) => (x * x - 1) * (x * x - 1) + 0.25 * x, F: (x) => -4 * x * (x * x - 1) - 0.25 },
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

// one Euler-Maruyama step of size dt for all particles in the array xs (changed in place); m*gamma = 1
function emStep(xs, dt, kT, force, gauss) {
  const s = Math.sqrt(2 * kT * dt);
  for (let i = 0; i < xs.length; i++) xs[i] += force(xs[i]) * dt + s * gauss();
  return xs;
}

// probabilities of nbin equal bins over [a, b] under the Boltzmann density exp(-U / kT) / Z (midpoint rule, sub points per bin)
function boltzmannBins(U, kT, a, b, nbin, sub = 24) {
  const q = new Float64Array(nbin), w = (b - a) / nbin;
  let z = 0;
  for (let i = 0; i < nbin; i++) {
    for (let j = 0; j < sub; j++) q[i] += Math.exp(-U(a + (i + (j + 0.5) / sub) * w) / kT);
    z += q[i];
  }
  for (let i = 0; i < nbin; i++) q[i] /= z;
  return q;
}

// histogram of the positions xs over nbin equal bins on [a, b]; particles outside are counted in the end bins
function histogram(xs, a, b, nbin) {
  const c = new Float64Array(nbin), s = nbin / (b - a);
  for (let i = 0; i < xs.length; i++) c[Math.max(0, Math.min(nbin - 1, Math.floor((xs[i] - a) * s)))]++;
  return c;
}

// Kullback-Leibler divergence sum f ln(f / q) of the counts from the bin probabilities q, in nats.
// A histogram of N samples overestimates it by about (occupied bins - 1) / (2 N); correct = true subtracts that bias.
function klDivergence(counts, q, correct = true) {
  let n = 0, kl = 0, occupied = 0;
  for (let i = 0; i < counts.length; i++) n += counts[i];
  for (let i = 0; i < counts.length; i++) {
    if (counts[i] > 0) { const f = counts[i] / n; kl += f * Math.log(f / q[i]); occupied++; }
  }
  return correct ? kl - (occupied - 1) / (2 * n) : kl;
}

// minima and barrier of a potential on [a, b]: { minima: [x...], barrier: x or null }
function landscape(U, a = -1.9, b = 1.9, n = 760) {
  const minima = [], maxima = [], h = (b - a) / n;
  for (let i = 1; i < n; i++) {
    const u0 = U(a + (i - 1) * h), u1 = U(a + i * h), u2 = U(a + (i + 1) * h);
    if (u1 < u0 && u1 <= u2) minima.push(a + i * h);
    if (u1 > u0 && u1 >= u2) maxima.push(a + i * h);
  }
  return { minima, barrier: minima.length === 2 && maxima.length ? maxima[0] : null };
}

const W = 1000, H = 400, PL = 70, PR = 545, UT = 22, UB = 185, HT = 215, HB = 350, QL = 650, QR = 975, QT = 22, QB = 350;
const XR = 1.9, UMIN = -0.5, UMAX = 2.4, DT = 0.004, NPART = 2000, NSHOW = 220, NBIN = 57, CAPS = [20, 60, 180];
const KMIN = 0.1, KMAX = 0.8, TMIN = 0.01, TMAX = 300, YMIN = 0.003, YMAX = 30, FLOOR = 0.03;

const CSS = `
.fk-root { --fk-fg: #212529; --fk-muted: #6c757d; --fk-border: #ced4da; --fk-btn: #f8f9fa; --fk-card: #ffffff;
  --fk-teal: ${TEAL}; --fk-orange: ${ORANGE}; --fk-red: ${CARDINAL}; --fk-grid: #e9ecef; --fk-on: #e7f1f4;
  --fk-fill: rgba(16,120,149,0.28); --fk-floor: rgba(108,117,125,0.14);
  color: var(--fk-fg); background: var(--fk-card); border: 1px solid var(--fk-border); border-radius: 10px;
  padding: 0.7em 1em; text-align: left; line-height: 1.4; letter-spacing: normal; font-family: inherit;
  box-sizing: border-box; max-width: 100%; margin: 0.6em 0 1.2em; }
.fk-root.fk-dark { --fk-fg: #e9ecef; --fk-muted: #adb5bd; --fk-border: #495057; --fk-btn: #2b3035; --fk-card: #1e2125;
  --fk-teal: #45a9c6; --fk-orange: #f59f3a; --fk-red: #f05d6f; --fk-grid: #343a40; --fk-on: #1f3a44;
  --fk-fill: rgba(69,169,198,0.32); --fk-floor: rgba(173,181,189,0.14); }
.fk-controls { display: flex; flex-wrap: wrap; align-items: center; gap: 0.4em 1.2em; margin: 0 0 0.3em; }
.fk-btns { display: flex; flex-wrap: wrap; gap: 0.35em; }
.fk-btn { font: inherit; color: var(--fk-fg); background: var(--fk-btn); border: 1px solid var(--fk-border);
  border-radius: 999px; padding: 0.12em 0.75em; cursor: pointer; line-height: 1.5; margin: 0; }
.fk-btn:hover { border-color: ${TEAL}; }
.fk-btn.fk-active { border-color: var(--fk-teal); background: var(--fk-on); font-weight: 600; }
.fk-slider { display: flex; align-items: center; gap: 0.5em; }
.fk-slider input { width: 7em; accent-color: ${TEAL}; }
.fk-val { font-variant-numeric: tabular-nums; min-width: 2.6em; color: var(--fk-muted); }
.fk-plot { display: block; width: 100%; height: auto; }
.fk-plot text { font-family: inherit; fill: var(--fk-fg); }
.fk-status { font-weight: 600; margin: 0.2em 0 0; min-height: 2.8em; font-variant-numeric: tabular-nums; }
.fk-note { color: var(--fk-muted); }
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
  const root = html("div", "fk-root", el);
  root.setAttribute("data-prevent-swipe", "");
  root.style.fontSize = get("fontSize", "15px");

  let kT = Math.max(KMIN, Math.min(KMAX, +get("kT", 0.3) || 0.3));
  let name = POTENTIALS[get("potential", "double")] ? get("potential", "double") : "double";
  let x0 = Math.max(-1.6, Math.min(1.6, +get("x0", 1.2)));
  if (!isFinite(x0)) x0 = 1.2;
  let running = true, cap = CAPS[1];
  const gauss = gaussian();
  let pot, land, xs, t, q, counts, kl, klRaw, trace, plateau, pRight, pmax;
  const jitter = new Float64Array(NSHOW);
  for (let i = 0; i < NSHOW; i++) jitter[i] = Math.random();

  // controls
  const controls = html("div", "fk-controls", root);
  const btnsP = html("div", "fk-btns", controls);
  const potBtns = {};
  for (const key in POTENTIALS) {
    const b = html("button", "fk-btn", btnsP, POTENTIALS[key].label); b.type = "button";
    b.addEventListener("click", () => { b.blur(); name = key; reset(); draw(); });
    potBtns[key] = b;
  }
  const slider = (label, min, max, stepSize, value) => {
    const box = html("label", "fk-slider", controls);
    html("span", null, box).innerHTML = label;
    const input = html("input", null, box); input.type = "range"; input.min = min; input.max = max; input.step = stepSize; input.value = value;
    const val = html("span", "fk-val", box);
    input.addEventListener("change", () => input.blur());
    return { input, val };
  };
  const sK = slider("temperature k<sub>B</sub>T", KMIN, KMAX, 0.01, kT);
  const sX = slider("release at x<sub>0</sub>", -1.6, 1.6, 0.05, x0);
  const btns = html("div", "fk-btns", controls);
  const button = (text, fn) => {
    const b = html("button", "fk-btn", btns, text); b.type = "button";
    b.addEventListener("click", () => { b.blur(); fn(); });
    return b;
  };
  button("release", () => { reset(); setRun(true); draw(); });
  const setRun = (on) => { running = on; bRun.textContent = running ? "pause" : "run"; bRun.classList.toggle("fk-active", !running); };
  const bRun = button("pause", () => setRun(!running));
  const speedLabel = () => `speed ×${Math.round(cap / CAPS[0])}`;
  const bSpeed = button(speedLabel(), () => { cap = CAPS[(CAPS.indexOf(cap) + 1) % CAPS.length]; bSpeed.textContent = speedLabel(); });

  // plot: potential with particles above the histogram on the left, the free energy trace on the right
  const plot = svg("svg", { viewBox: `0 0 ${W} ${H}`, class: "fk-plot", role: "img",
    "aria-label": "Brownian particles in a potential, the histogram of their positions against the Boltzmann density, and the free energy above equilibrium against time" }, root);
  const lab = (x, y, str, o = {}) => { const e = svg("text", Object.assign({ x, y, "font-size": 16 }, o), plot); e.textContent = str; return e; };
  const muted = "fill: var(--fk-muted)";
  const X = (x) => PL + (x + XR) / (2 * XR) * (PR - PL);
  const UY = (u) => UB - (u - UMIN) / (UMAX - UMIN) * (UB - UT);
  const LT = (tt) => QL + Math.log(tt / TMIN) / Math.log(TMAX / TMIN) * (QR - QL);
  const LY = (y) => QB - Math.log(Math.max(YMIN, Math.min(YMAX, y)) / YMIN) / Math.log(YMAX / YMIN) * (QB - QT);

  const id = "fk-clip-" + (uid++);
  const defs = svg("defs", {}, plot);
  svg("rect", { x: PL, y: UT, width: PR - PL, height: UB - UT }, svg("clipPath", { id: id + "a" }, defs));
  svg("rect", { x: PL, y: HT, width: PR - PL, height: HB - HT }, svg("clipPath", { id: id + "b" }, defs));
  svg("rect", { x: QL, y: QT, width: QR - QL, height: QB - QT }, svg("clipPath", { id: id + "c" }, defs));

  // potential panel
  svg("rect", { x: PL, y: UT, width: PR - PL, height: UB - UT, fill: "none", stroke: "var(--fk-grid)" }, plot);
  lab(20, (UT + UB) / 2, "U(x)", { "text-anchor": "middle", style: muted, transform: `rotate(-90 20 ${(UT + UB) / 2})` });
  for (const u of [0, 1, 2]) lab(PL - 8, UY(u) + 5, u, { "text-anchor": "end", style: muted, "font-size": 14 });
  const gU = svg("g", { "clip-path": `url(#${id}a)` }, plot);
  const potPath = svg("path", { fill: "none", stroke: "var(--fk-fg)", "stroke-width": 2.6, "stroke-linejoin": "round" }, gU);
  const dots = [];
  for (let i = 0; i < NSHOW; i++) dots.push(svg("circle", { r: 3.2, fill: "var(--fk-red)", "fill-opacity": 0.55 }, gU));
  const x0Mark = svg("line", { y1: UT, y2: UB, stroke: "var(--fk-orange)", "stroke-width": 1.5, "stroke-dasharray": "5 4" }, gU);
  const x0Lab = lab(0, UT + 15, "release", { style: "fill: var(--fk-orange)", "font-size": 14, "font-weight": 600 });

  // histogram panel
  svg("line", { x1: PL, x2: PR, y1: HB, y2: HB, stroke: "var(--fk-muted)" }, plot);
  svg("line", { x1: PL, x2: PL, y1: HT, y2: HB, stroke: "var(--fk-muted)" }, plot);
  lab(20, (HT + HB) / 2, "p(x, t)", { "text-anchor": "middle", style: muted, transform: `rotate(-90 20 ${(HT + HB) / 2})` });
  for (const x of [-1, 0, 1]) {
    svg("line", { x1: X(x), x2: X(x), y1: HB, y2: HB + 5, stroke: "var(--fk-muted)" }, plot);
    lab(X(x), HB + 20, x, { "text-anchor": "middle", style: muted, "font-size": 14 });
  }
  lab((PL + PR) / 2, HB + 40, "position x", { "text-anchor": "middle", style: muted });
  const gH = svg("g", { "clip-path": `url(#${id}b)` }, plot);
  const histPath = svg("path", { fill: "var(--fk-fill)", stroke: "var(--fk-teal)", "stroke-width": 1.5, "stroke-linejoin": "round" }, gH);
  const bzPath = svg("path", { fill: "none", stroke: "var(--fk-fg)", "stroke-width": 2.2, "stroke-linejoin": "round" }, gH);
  // both labels sit in the gap between the panels, so neither covers a peak
  lab(PL + 4, HT - 8, "histogram", { style: "fill: var(--fk-teal)", "font-size": 14, "font-weight": 600 });
  lab(PR - 4, HT - 8, "line: Boltzmann", { "text-anchor": "end", "font-size": 14, "font-weight": 600 });

  // free energy panel, logarithmic in both directions
  svg("rect", { x: QL, y: QT, width: QR - QL, height: QB - QT, fill: "none", stroke: "var(--fk-grid)" }, plot);
  const floorY = LY(FLOOR);
  svg("rect", { x: QL, y: floorY, width: QR - QL, height: QB - floorY, fill: "var(--fk-floor)" }, plot);
  lab(QL + 8, QB - 8, `noise floor of ${NPART} particles`, { style: muted, "font-size": 13 });
  for (const y of [0.01, 0.1, 1, 10]) {
    svg("line", { x1: QL, x2: QR, y1: LY(y), y2: LY(y), stroke: "var(--fk-grid)" }, plot);
    lab(QL - 8, LY(y) + 5, y, { "text-anchor": "end", style: muted, "font-size": 14 });
  }
  for (const tt of [0.01, 0.1, 1, 10, 100]) {
    svg("line", { x1: LT(tt), x2: LT(tt), y1: QB, y2: QB + 5, stroke: "var(--fk-muted)" }, plot);
    lab(LT(tt), QB + 20, tt, { "text-anchor": "middle", style: muted, "font-size": 14 });
  }
  lab((QL + QR) / 2, QB + 40, "time t (logarithmic)", { "text-anchor": "middle", style: muted });
  const fLab = lab(QL - 52, (QT + QB) / 2, "", { "text-anchor": "middle", style: muted, transform: `rotate(-90 ${QL - 52} ${(QT + QB) / 2})` });
  svg("tspan", {}, fLab).textContent = "(F − F";
  svg("tspan", { dy: "0.3em", "font-size": "75%" }, fLab).textContent = "eq";
  svg("tspan", { dy: "-0.225em" }, fLab).textContent = ") / k";
  svg("tspan", { dy: "0.3em", "font-size": "75%" }, fLab).textContent = "B";
  svg("tspan", { dy: "-0.225em" }, fLab).textContent = "T";
  const gT = svg("g", { "clip-path": `url(#${id}c)` }, plot);
  const platLine = svg("line", { x1: QL, x2: QR, stroke: "var(--fk-orange)", "stroke-width": 1.5, "stroke-dasharray": "6 5" }, gT);
  const platLab = lab(QR - 6, 0, "one well filled", { "text-anchor": "end", style: "fill: var(--fk-orange)", "font-size": 14, "font-weight": 600 });
  const tracePath = svg("path", { fill: "none", stroke: "var(--fk-red)", "stroke-width": 2.4, "stroke-linejoin": "round" }, gT);
  const traceDot = svg("circle", { r: 5.5, fill: "var(--fk-red)" }, gT);

  const status = html("div", "fk-status", root);
  if (get("status", true) === false) status.style.display = "none";
  const note = html("div", "fk-note", root);
  if (get("note", true) === false) note.style.display = "none";
  note.innerHTML = `${NPART} overdamped Brownian particles (${NSHOW} are drawn), all released from x<sub>0</sub>. Units: mγ = 1, so D = k<sub>B</sub>T. ` +
    "The red trace is the relative entropy of the histogram from the Boltzmann distribution, which is the free energy still to be lost.";

  function measure() {
    counts = histogram(xs, -XR, XR, NBIN);
    klRaw = klDivergence(counts, q, false);                          // drawn: never negative, levels off at the noise floor
    kl = klDivergence(counts, q);                                    // reported: corrected for the bias of a histogram
  }

  function reset() {
    pot = POTENTIALS[name]; land = landscape(pot.U, -XR, XR);
    for (const key in potBtns) potBtns[key].classList.toggle("fk-active", key === name);
    xs = new Float64Array(NPART).fill(x0); t = 0;
    q = boltzmannBins(pot.U, kT, -XR, XR, NBIN);
    const w = 2 * XR / NBIN;
    pmax = 1.3 * Math.max(...q) / w;

    let d = "", p = "";
    for (let i = 0; i <= 240; i++) { const x = -XR + 2 * XR * i / 240; d += (i ? "L" : "M") + X(x).toFixed(1) + "," + UY(pot.U(x)).toFixed(1); }
    potPath.setAttribute("d", d);
    const fine = boltzmannBins(pot.U, kT, -XR, XR, 240, 4), wf = 2 * XR / 240;
    for (let i = 0; i < 240; i++) p += (i ? "L" : "M") + X(-XR + (i + 0.5) * wf).toFixed(1) + "," + (HB - fine[i] / wf / pmax * (HB - HT)).toFixed(1);
    bzPath.setAttribute("d", p);
    x0Mark.setAttribute("x1", X(x0)); x0Mark.setAttribute("x2", X(x0));
    x0Lab.setAttribute("x", X(x0) + (x0 > 0.9 ? -6 : 6)); x0Lab.setAttribute("text-anchor", x0 > 0.9 ? "end" : "start");

    // equilibrium probability of the side of the barrier where the particles start, and the plateau it implies
    pRight = null; plateau = null;
    if (land.barrier !== null) {
      pRight = 0;
      for (let i = 0; i < NBIN; i++) if (-XR + (i + 0.5) * w > land.barrier) pRight += q[i];
      plateau = -Math.log(x0 > land.barrier ? pRight : 1 - pRight);
    }
    const show = plateau !== null && plateau > 0.03;
    platLine.setAttribute("visibility", show ? "visible" : "hidden"); platLab.setAttribute("visibility", show ? "visible" : "hidden");
    if (show) { platLine.setAttribute("y1", LY(plateau)); platLine.setAttribute("y2", LY(plateau)); platLab.setAttribute("y", LY(plateau) - 7); }

    measure();
    trace = [];
  }

  function advance() {
    // equal wall-clock time for each decade of simulated time, up to a cap on the work per frame
    const n = Math.max(1, Math.min(cap, Math.floor(0.03 * t / DT)));
    for (let i = 0; i < n; i++) emStep(xs, DT, kT, pot.F, gauss);
    t += n * DT;
    measure();
    // one point per half pixel of the logarithmic time axis is enough
    if (t >= TMIN && t <= TMAX && (!trace.length || LT(t) - LT(trace[trace.length - 1][0]) > 0.5)) trace.push([t, klRaw]);
  }

  function draw() {
    sK.val.textContent = kT.toFixed(2); sX.val.textContent = (x0 < 0 ? "−" : "") + Math.abs(x0).toFixed(2);
    for (let i = 0; i < NSHOW; i++) {
      const x = Math.max(-XR, Math.min(XR, xs[i]));
      dots[i].setAttribute("cx", X(x).toFixed(1));
      dots[i].setAttribute("cy", (UY(Math.min(UMAX, pot.U(x))) - 5 - 16 * jitter[i]).toFixed(1));
    }

    const w = 2 * XR / NBIN;
    let p = `M${X(-XR)},${HB}`;
    for (let b = 0; b < NBIN; b++) {
      const y = (HB - counts[b] / (NPART * w) / pmax * (HB - HT)).toFixed(1);
      p += `L${X(-XR + b * w).toFixed(1)},${y}L${X(-XR + (b + 1) * w).toFixed(1)},${y}`;
    }
    histPath.setAttribute("d", p + `L${X(XR)},${HB}Z`);

    let d = "";
    for (let i = 0; i < trace.length; i++) d += (d ? "L" : "M") + LT(trace[i][0]).toFixed(1) + "," + LY(trace[i][1]).toFixed(1);
    tracePath.setAttribute("d", d);
    const tc = Math.max(TMIN, Math.min(TMAX, t));
    traceDot.setAttribute("cx", LT(tc)); traceDot.setAttribute("cy", LY(klRaw));

    let mean = 0, right = 0;
    const xb = land.barrier === null ? 0 : land.barrier;
    for (let i = 0; i < NPART; i++) { mean += xs[i]; if (xs[i] > xb) right++; }
    mean /= NPART;
    let v;
    if (klRaw < FLOOR) v = "Equilibrium, within the noise: the histogram is the Boltzmann curve, and no free energy is left to lose.";
    else if (plateau !== null && plateau > 0.03 && klRaw < 1.3 * plateau + 0.1) {
      const side = x0 > xb ? land.minima[1] : land.minima[0];
      const dU = (pot.U(xb) - pot.U(side)) / kT;
      v = `Each well is at local equilibrium. The free energy that is left is lost only by crossing the barrier, ${dU.toFixed(1)} k<sub>B</sub>T high.`;
    } else v = "The cloud slides downhill and spreads: drift and diffusion both lower the free energy.";
    const eq = pRight === null ? "" : ` (equilibrium ${(100 * pRight).toFixed(0)}%)`;
    status.innerHTML = `t = ${t < 10 ? t.toFixed(2) : t.toFixed(0)} &nbsp; ⟨x⟩ = ${(mean < 0 ? "−" : "") + Math.abs(mean).toFixed(2)} &nbsp; ` +
      `right of the ${land.barrier === null ? "center" : "barrier"}: ${(100 * right / NPART).toFixed(0)}%${eq} &nbsp; ` +
      `(F − F<sub>eq</sub>)/k<sub>B</sub>T = ${Math.max(0, kl).toFixed(kl < 0.1 ? 3 : 2)}<br>${v}`;
  }

  sK.input.addEventListener("input", () => { kT = +sK.input.value; reset(); draw(); });
  sX.input.addEventListener("input", () => { x0 = +sX.input.value; reset(); draw(); });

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
    if (dark !== root.classList.contains("fk-dark")) root.classList.toggle("fk-dark", dark);
  };
  const obs = html0 && typeof MutationObserver !== "undefined" ? new MutationObserver(syncDark) : null;
  if (obs) obs.observe(html0, { attributes: true, attributeFilter: ["class"] });

  syncDark();
  reset(); draw();
  raf = requestAnimationFrame(tick);
  return () => { alive = false; cancelAnimationFrame(raf); if (obs) obs.disconnect(); if (io) io.disconnect(); };
}

export default { render };
export { POTENTIALS, emStep, boltzmannBins, histogram, klDivergence, landscape, gaussian, seeded };
