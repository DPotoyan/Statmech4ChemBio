// A particle in a double well, coupled to a heat bath by Langevin dynamics and integrated with BAOAB.
//
// Reduced units: U(x) = (x^2 - 1)^2, so the minima sit at x = -1 and x = +1 and the barrier at x = 0 has height 1;
// the mass is 1 and k_B T is measured in units of the barrier. The equation of motion is
// m dv/dt = F(x) - m gamma v + R(t), with gamma the friction rate (1/time) and <R(t) R(t')> = 2 m gamma k_B T delta(t - t').
// One BAOAB step: half kick (B), half drift (A), exact friction-and-noise update of the velocity (O), half drift (A),
// half kick (B). With gamma = 0 it is velocity Verlet.
// Left: the potential with the particle on it, above the running histogram of x against the Boltzmann density
// exp(-U / k_B T) / Z. Right: the trace x(t), which shows the hops between the wells.
//
// anywidget shape, export default { render({ model, el }) }, reading only model.get. No dependencies.
// Model keys, optional: fontSize (CSS size), kT (in units of the barrier, default 0.4), gamma (friction rate, default 1),
// status and note (false hides the verdict or the description).

const TEAL = "#107895", CARDINAL = "#C8102E", ORANGE = "#e07b00";
const SVGNS = "http://www.w3.org/2000/svg";

const potential = (x) => (x * x - 1) * (x * x - 1);
const force = (x) => -4 * x * (x * x - 1);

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

// one BAOAB step of size dt for the state s = { x, v }; f(x) is the force, gamma the friction rate, gauss() a standard normal
function baoabStep(s, dt, kT, gamma, f, gauss, m = 1) {
  let { x, v } = s;
  v += 0.5 * dt * f(x) / m;                                          // B: half kick
  x += 0.5 * dt * v;                                                 // A: half drift
  const c = Math.exp(-gamma * dt);
  v = c * v + Math.sqrt(kT / m * (1 - c * c)) * gauss();             // O: friction and noise, solved exactly
  x += 0.5 * dt * v;                                                 // A: half drift
  v += 0.5 * dt * f(x) / m;                                          // B: half kick
  return { x, v };
}

// Boltzmann density exp(-U / kT) / Z on a grid of n + 1 points over [a, b]
function boltzmann(kT, a = -2.5, b = 2.5, n = 1000, U = potential) {
  const xs = [], ps = [], h = (b - a) / n;
  let z = 0;
  for (let i = 0; i <= n; i++) { const x = a + i * h, p = Math.exp(-U(x) / kT); xs.push(x); ps.push(p); z += p * h; }
  return { x: xs, p: ps.map((p) => p / z) };
}

const W = 1000, H = 400, PL = 70, PR = 400, UT = 22, UB = 185, HT = 215, HB = 350, QL = 520, QR = 975, QT = 22, QB = 350;
const XR = 1.8, UMIN = -0.15, UMAX = 2.1, DT = 0.02, TWIN = 150, NBIN = 72, EVERY = 5, SPEEDS = [3, 15, 75];
const KMIN = 0.05, KMAX = 1, GLMIN = -2, GLMAX = 1.5;

const CSS = `
.lw-root { --lw-fg: #212529; --lw-muted: #6c757d; --lw-border: #ced4da; --lw-btn: #f8f9fa; --lw-card: #ffffff;
  --lw-teal: ${TEAL}; --lw-orange: ${ORANGE}; --lw-red: ${CARDINAL}; --lw-grid: #e9ecef; --lw-on: #e7f1f4;
  --lw-fill: rgba(16,120,149,0.28);
  color: var(--lw-fg); background: var(--lw-card); border: 1px solid var(--lw-border); border-radius: 10px;
  padding: 0.7em 1em; text-align: left; line-height: 1.4; letter-spacing: normal; font-family: inherit;
  box-sizing: border-box; max-width: 100%; margin: 0.6em 0 1.2em; }
.lw-root.lw-dark { --lw-fg: #e9ecef; --lw-muted: #adb5bd; --lw-border: #495057; --lw-btn: #2b3035; --lw-card: #1e2125;
  --lw-teal: #45a9c6; --lw-orange: #f59f3a; --lw-red: #f05d6f; --lw-grid: #343a40; --lw-on: #1f3a44;
  --lw-fill: rgba(69,169,198,0.32); }
.lw-controls { display: flex; flex-wrap: wrap; align-items: center; gap: 0.4em 1.2em; margin: 0 0 0.3em; }
.lw-btns { display: flex; flex-wrap: wrap; gap: 0.35em; }
.lw-btn { font: inherit; color: var(--lw-fg); background: var(--lw-btn); border: 1px solid var(--lw-border);
  border-radius: 999px; padding: 0.12em 0.75em; cursor: pointer; line-height: 1.5; margin: 0; }
.lw-btn:hover { border-color: ${TEAL}; }
.lw-btn.lw-active { border-color: var(--lw-teal); background: var(--lw-on); font-weight: 600; }
.lw-slider { display: flex; align-items: center; gap: 0.5em; }
.lw-slider input { width: 8.5em; accent-color: ${TEAL}; }
.lw-val { font-variant-numeric: tabular-nums; min-width: 2.8em; color: var(--lw-muted); }
.lw-plot { display: block; width: 100%; height: auto; }
.lw-plot text { font-family: inherit; fill: var(--lw-fg); }
.lw-status { font-weight: 600; margin: 0.2em 0 0; min-height: 2.8em; font-variant-numeric: tabular-nums; }
.lw-note { color: var(--lw-muted); }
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
  const root = html("div", "lw-root", el);
  root.setAttribute("data-prevent-swipe", "");
  root.style.fontSize = get("fontSize", "15px");

  let kT = Math.max(KMIN, Math.min(KMAX, +get("kT", 0.4) || 0.4));
  let gamma = Math.max(10 ** GLMIN, Math.min(10 ** GLMAX, +get("gamma", 1) || 1));
  let running = true, speed = SPEEDS[1];
  const gauss = gaussian();
  let s, t, step, hist, nHist, trace, well, hops, tHops, bz, pmax;

  // controls
  const controls = html("div", "lw-controls", root);
  const slider = (label, min, max, stepSize, value) => {
    const box = html("label", "lw-slider", controls);
    html("span", null, box).innerHTML = label;
    const input = html("input", null, box); input.type = "range"; input.min = min; input.max = max; input.step = stepSize; input.value = value;
    const val = html("span", "lw-val", box);
    input.addEventListener("change", () => input.blur());
    return { input, val };
  };
  const sK = slider("temperature k<sub>B</sub>T", KMIN, KMAX, 0.01, kT);
  const sG = slider("friction γ", GLMIN, GLMAX, 0.05, Math.log10(gamma));
  const btns = html("div", "lw-btns", controls);
  const button = (text, fn) => {
    const b = html("button", "lw-btn", btns, text); b.type = "button";
    b.addEventListener("click", () => { b.blur(); fn(); });
    return b;
  };
  button("reset", () => { reset(); draw(); });
  const setRun = (on) => { running = on; bRun.textContent = running ? "pause" : "run"; bRun.classList.toggle("lw-active", !running); };
  const bRun = button("pause", () => setRun(!running));
  const speedLabel = () => `speed ×${Math.round(speed / SPEEDS[0])}`;
  const bSpeed = button(speedLabel(), () => { speed = SPEEDS[(SPEEDS.indexOf(speed) + 1) % SPEEDS.length]; bSpeed.textContent = speedLabel(); });

  // plot: potential above the histogram on the left, the trace x(t) on the right
  const plot = svg("svg", { viewBox: `0 0 ${W} ${H}`, class: "lw-plot", role: "img",
    "aria-label": "a particle in a double-well potential, the histogram of its position against the Boltzmann density, and its position against time" }, root);
  const lab = (x, y, str, o = {}) => { const e = svg("text", Object.assign({ x, y, "font-size": 16 }, o), plot); e.textContent = str; return e; };
  const muted = "fill: var(--lw-muted)";
  const X = (x) => PL + (x + XR) / (2 * XR) * (PR - PL);
  const UY = (u) => UB - (u - UMIN) / (UMAX - UMIN) * (UB - UT);
  const TY = (x) => QB - (x + XR) / (2 * XR) * (QB - QT);

  const id = "lw-clip-" + (uid++);
  const defs = svg("defs", {}, plot);
  svg("rect", { x: PL, y: UT, width: PR - PL, height: UB - UT }, svg("clipPath", { id: id + "a" }, defs));
  svg("rect", { x: PL, y: HT, width: PR - PL, height: HB - HT }, svg("clipPath", { id: id + "b" }, defs));
  svg("rect", { x: QL, y: QT, width: QR - QL, height: QB - QT }, svg("clipPath", { id: id + "c" }, defs));

  // potential panel
  svg("rect", { x: PL, y: UT, width: PR - PL, height: UB - UT, fill: "none", stroke: "var(--lw-grid)" }, plot);
  lab(20, (UT + UB) / 2, "U(x)", { "text-anchor": "middle", style: muted, transform: `rotate(-90 20 ${(UT + UB) / 2})` });
  for (const u of [0, 1, 2]) lab(PL - 8, UY(u) + 5, u, { "text-anchor": "end", style: muted, "font-size": 14 });
  const gU = svg("g", { "clip-path": `url(#${id}a)` }, plot);
  svg("line", { x1: PL, x2: PR, y1: UY(1), y2: UY(1), stroke: "var(--lw-muted)", "stroke-dasharray": "6 5" }, gU);
  const kTLine = svg("line", { x1: PL, x2: PR, stroke: "var(--lw-orange)", "stroke-width": 2 }, gU);
  let d = "";
  for (let i = 0; i <= 200; i++) { const x = -XR + 2 * XR * i / 200; d += (i ? "L" : "M") + X(x).toFixed(1) + "," + UY(potential(x)).toFixed(1); }
  svg("path", { d, fill: "none", stroke: "var(--lw-fg)", "stroke-width": 2.6, "stroke-linejoin": "round" }, gU);
  const dot = svg("circle", { r: 9, fill: "var(--lw-red)" }, gU);
  lab(X(0), UY(1) - 7, "barrier", { "text-anchor": "middle", style: muted, "font-size": 14 });
  const kTLab = lab(PR - 6, 0, "k_BT", { "text-anchor": "end", style: "fill: var(--lw-orange)", "font-size": 14, "font-weight": 600 });
  kTLab.textContent = ""; svg("tspan", {}, kTLab).textContent = "k";
  const sub = svg("tspan", { dy: "0.3em", "font-size": "75%" }, kTLab); sub.textContent = "B";
  svg("tspan", { dy: "-0.225em" }, kTLab).textContent = "T";

  // histogram panel
  svg("line", { x1: PL, x2: PR, y1: HB, y2: HB, stroke: "var(--lw-muted)" }, plot);
  svg("line", { x1: PL, x2: PL, y1: HT, y2: HB, stroke: "var(--lw-muted)" }, plot);
  lab(20, (HT + HB) / 2, "P(x)", { "text-anchor": "middle", style: muted, transform: `rotate(-90 20 ${(HT + HB) / 2})` });
  for (const x of [-1, 0, 1]) {
    svg("line", { x1: X(x), x2: X(x), y1: HB, y2: HB + 5, stroke: "var(--lw-muted)" }, plot);
    lab(X(x), HB + 20, x, { "text-anchor": "middle", style: muted, "font-size": 14 });
  }
  lab((PL + PR) / 2, HB + 40, "position x", { "text-anchor": "middle", style: muted });
  const gH = svg("g", { "clip-path": `url(#${id}b)` }, plot);
  const histPath = svg("path", { fill: "var(--lw-fill)", stroke: "var(--lw-teal)", "stroke-width": 1.5, "stroke-linejoin": "round" }, gH);
  const bzPath = svg("path", { fill: "none", stroke: "var(--lw-fg)", "stroke-width": 2.2, "stroke-linejoin": "round" }, gH);
  // both labels sit over the barrier, where the density is lowest, so neither covers a peak
  lab((PL + PR) / 2 - 6, HT + 12, "histogram", { "text-anchor": "end", style: "fill: var(--lw-teal)", "font-size": 14, "font-weight": 600 });
  lab((PL + PR) / 2 + 6, HT + 12, "line: Boltzmann", { "font-size": 14, "font-weight": 600 });

  // trace panel
  svg("rect", { x: QL, y: QT, width: QR - QL, height: QB - QT, fill: "none", stroke: "var(--lw-grid)" }, plot);
  for (const x of [-1, 0, 1]) {
    svg("line", { x1: QL, x2: QR, y1: TY(x), y2: TY(x), stroke: x ? "var(--lw-muted)" : "var(--lw-grid)", "stroke-dasharray": x ? "6 5" : "none" }, plot);
    lab(QL - 8, TY(x) + 5, x, { "text-anchor": "end", style: muted, "font-size": 14 });
  }
  lab(QL - 44, (QT + QB) / 2, "position x(t)", { "text-anchor": "middle", style: muted, transform: `rotate(-90 ${QL - 44} ${(QT + QB) / 2})` });
  lab(QR, QB + 22, "time →", { "text-anchor": "end", style: muted });
  const tLab = lab(QL, QB + 22, "", { style: muted, "font-size": 14 });
  const gT = svg("g", { "clip-path": `url(#${id}c)` }, plot);
  const tracePath = svg("path", { fill: "none", stroke: "var(--lw-teal)", "stroke-width": 1.8, "stroke-linejoin": "round" }, gT);
  const traceDot = svg("circle", { r: 6, fill: "var(--lw-red)" }, gT);

  const status = html("div", "lw-status", root);
  if (get("status", true) === false) status.style.display = "none";
  const note = html("div", "lw-note", root);
  if (get("note", true) === false) note.style.display = "none";
  note.innerHTML = "Langevin dynamics in U(x) = (x² − 1)², integrated with BAOAB. Units: barrier height 1, mass 1, " +
    "γ is the friction rate. Temperature sets which states are visited; friction only sets how fast.";

  function setTemperature() {
    bz = boltzmann(kT, -XR, XR, 240);
    pmax = 1.25 * Math.max(...bz.p);
    let p = "";
    for (let i = 0; i < bz.x.length; i++) p += (i ? "L" : "M") + X(bz.x[i]).toFixed(1) + "," + (HB - bz.p[i] / pmax * (HB - HT)).toFixed(1);
    bzPath.setAttribute("d", p);
    kTLine.setAttribute("y1", UY(kT)); kTLine.setAttribute("y2", UY(kT));
    kTLab.setAttribute("y", UY(kT) - 6);
    hist = new Float64Array(NBIN); nHist = 0;
  }
  function resetHops() { well = s.x < 0 ? -1 : 1; hops = 0; tHops = 0; }
  function reset() {
    s = { x: -1, v: 0 }; t = 0; step = 0; trace = [[0, -1]];
    setTemperature(); resetHops();
  }

  function advance(n) {
    for (let i = 0; i < n; i++) {
      s = baoabStep(s, DT, kT, gamma, force, gauss);
      step++; t = step * DT; tHops += DT;
      const b = Math.floor((s.x + XR) / (2 * XR) * NBIN);
      if (b >= 0 && b < NBIN) hist[b]++;
      nHist++;
      if (s.x * well < -0.6) { well = -well; hops++; }                // counted once the particle is well inside the other well
      if (step % EVERY === 0) { trace.push([t, s.x]); if (trace.length > TWIN / (DT * EVERY) + 1) trace.shift(); }
    }
  }

  function draw() {
    sK.val.textContent = kT.toFixed(2); sG.val.textContent = gamma < 0.1 ? gamma.toFixed(3) : gamma < 10 ? gamma.toFixed(2) : gamma.toFixed(1);
    const xc = Math.max(-XR, Math.min(XR, s.x));
    dot.setAttribute("cx", X(xc)); dot.setAttribute("cy", UY(Math.min(UMAX, potential(xc))) - 9);

    const bw = 2 * XR / NBIN;
    let p = `M${X(-XR)},${HB}`;
    for (let b = 0; b < NBIN; b++) {
      const y = (HB - (nHist ? hist[b] / (nHist * bw) : 0) / pmax * (HB - HT)).toFixed(1);
      p += `L${X(-XR + b * bw).toFixed(1)},${y}L${X(-XR + (b + 1) * bw).toFixed(1)},${y}`;
    }
    histPath.setAttribute("d", p + `L${X(XR)},${HB}Z`);

    const t1 = Math.max(TWIN, t), t0 = t1 - TWIN, TX = (tt) => QL + (tt - t0) / TWIN * (QR - QL);
    let q = "";
    for (let i = 0; i < trace.length; i++) q += (i ? "L" : "M") + TX(trace[i][0]).toFixed(1) + "," + TY(Math.max(-2.2, Math.min(2.2, trace[i][1]))).toFixed(1);
    tracePath.setAttribute("d", q);
    traceDot.setAttribute("cx", TX(t)); traceDot.setAttribute("cy", TY(Math.max(-2.2, Math.min(2.2, s.x))));
    tLab.textContent = `window: last ${TWIN} time units`;

    const ratio = 1 / kT;
    let v;
    if (ratio > 8) v = `The barrier is ${ratio.toFixed(0)} k<sub>B</sub>T high: a hop is a rare event, and a short run samples one well only.`;
    else if (gamma < 0.2) v = "Weak friction: the energy changes slowly, so the particle keeps orbiting until the bath intervenes.";
    else if (gamma > 6) v = "Strong friction: the motion is overdamped, a slow random walk that creeps over the barrier.";
    else v = "The histogram fills in the Boltzmann curve. Change the friction: the hop rate changes, the curve does not.";
    const per = hops ? `one per ${(tHops / hops).toFixed(0)} time units` : "none yet";
    status.innerHTML = `k<sub>B</sub>T = ${kT.toFixed(2)} (barrier = ${ratio.toFixed(1)} k<sub>B</sub>T) &nbsp; γ = ${sG.val.textContent} &nbsp; ` +
      `t = ${t.toFixed(0)} &nbsp; hops: ${hops} (${per})<br>${v}`;
  }

  sK.input.addEventListener("input", () => { kT = +sK.input.value; setTemperature(); resetHops(); draw(); });
  sG.input.addEventListener("input", () => { gamma = 10 ** (+sG.input.value); resetHops(); draw(); });

  // run only while on screen: a page can hold several widgets, and a deck keeps hidden slides in the DOM
  let visible = true, raf = 0, alive = true;
  const io = typeof IntersectionObserver !== "undefined"
    ? new IntersectionObserver((entries) => { visible = entries[entries.length - 1].isIntersecting; }) : null;
  if (io) io.observe(root);
  function tick() {
    if (!alive) return;
    if (running && visible) { advance(speed); draw(); }
    raf = requestAnimationFrame(tick);
  }

  const html0 = typeof document !== "undefined" ? document.documentElement : null;
  const syncDark = () => {
    const dark = !!html0 && html0.classList.contains("dark");
    if (dark !== root.classList.contains("lw-dark")) root.classList.toggle("lw-dark", dark);
  };
  const obs = html0 && typeof MutationObserver !== "undefined" ? new MutationObserver(syncDark) : null;
  if (obs) obs.observe(html0, { attributes: true, attributeFilter: ["class"] });

  syncDark();
  reset(); draw();
  raf = requestAnimationFrame(tick);
  return () => { alive = false; cancelAnimationFrame(raf); if (obs) obs.disconnect(); if (io) io.disconnect(); };
}

export default { render };
export { baoabStep, potential, force, boltzmann, gaussian, seeded };
