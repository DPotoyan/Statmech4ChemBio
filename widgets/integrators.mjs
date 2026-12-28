// Forward Euler against velocity Verlet on a harmonic oscillator, with the same time step.
//
// Reduced units: m = 1 and omega = 1, so the period is 2 pi and the exact trajectory from (x, v) = (1, 0) is the unit
// circle in phase space, with energy E0 = 1/2. The time step is set as a fraction of the period, dt = 2 pi * fraction.
// Forward Euler multiplies the energy by exactly 1 + (omega dt)^2 at every step, so the point spirals outward for
// any time step. Velocity Verlet conserves the shadow energy v^2/2 + omega^2 x^2 (1 - (omega dt)^2 / 4) / 2 exactly,
// so the true energy only oscillates, within (omega dt)^2 / 4 of E0, as long as omega dt < 2.
// Left: phase portrait with the exact circle (dashed) and both trajectories. Right: E / E0 against time on a log axis.
//
// anywidget shape, export default { render({ model, el }) }, reading only model.get. No dependencies.
// Model keys, optional: fontSize (CSS size), dt (time step as a fraction of the period, default 0.05),
// status and note (false hides the verdict or the description).

const TEAL = "#107895", CARDINAL = "#C8102E", ORANGE = "#e07b00";
const SVGNS = "http://www.w3.org/2000/svg";

// one forward Euler step for x'' = -w2 x: both updates use the old state
function eulerStep(s, dt, w2 = 1) {
  return { x: s.x + dt * s.v, v: s.v - dt * w2 * s.x };
}

// one velocity Verlet step: half kick, drift, half kick with the force at the new position
function verletStep(s, dt, w2 = 1) {
  const vh = s.v - 0.5 * dt * w2 * s.x;
  const x = s.x + dt * vh;
  return { x, v: vh - 0.5 * dt * w2 * x };
}

const energy = (s, w2 = 1) => 0.5 * s.v * s.v + 0.5 * w2 * s.x * s.x;
// the quantity velocity Verlet conserves exactly for the harmonic oscillator
const shadowEnergy = (s, dt, w2 = 1) => 0.5 * s.v * s.v + 0.5 * w2 * s.x * s.x * (1 - w2 * dt * dt / 4);

const W = 1000, H = 400, PL = 70, PR = 400, PT = 30, PB = 360, QL = 530, QR = 975, QT = 30, QB = 350;
const XR = 2.6, LMIN = -0.5, LMAX = 3, NPER = 10, FMIN = 0.005, FMAX = 0.35, SPEEDS = [1, 4, 16];

const CSS = `
.ig-root { --ig-fg: #212529; --ig-muted: #6c757d; --ig-border: #ced4da; --ig-btn: #f8f9fa; --ig-card: #ffffff;
  --ig-teal: ${TEAL}; --ig-orange: ${ORANGE}; --ig-red: ${CARDINAL}; --ig-grid: #e9ecef; --ig-on: #e7f1f4;
  color: var(--ig-fg); background: var(--ig-card); border: 1px solid var(--ig-border); border-radius: 10px;
  padding: 0.7em 1em; text-align: left; line-height: 1.4; letter-spacing: normal; font-family: inherit;
  box-sizing: border-box; max-width: 100%; margin: 0.6em 0 1.2em; }
.ig-root.ig-dark { --ig-fg: #e9ecef; --ig-muted: #adb5bd; --ig-border: #495057; --ig-btn: #2b3035; --ig-card: #1e2125;
  --ig-teal: #45a9c6; --ig-orange: #f59f3a; --ig-red: #f05d6f; --ig-grid: #343a40; --ig-on: #1f3a44; }
.ig-controls { display: flex; flex-wrap: wrap; align-items: center; gap: 0.4em 1.2em; margin: 0 0 0.3em; }
.ig-btns { display: flex; flex-wrap: wrap; gap: 0.35em; }
.ig-btn { font: inherit; color: var(--ig-fg); background: var(--ig-btn); border: 1px solid var(--ig-border);
  border-radius: 999px; padding: 0.12em 0.75em; cursor: pointer; line-height: 1.5; margin: 0; }
.ig-btn:hover { border-color: ${TEAL}; }
.ig-btn.ig-active { border-color: var(--ig-teal); background: var(--ig-on); font-weight: 600; }
.ig-slider { display: flex; align-items: center; gap: 0.5em; }
.ig-slider input { width: 11em; accent-color: ${TEAL}; }
.ig-val { font-variant-numeric: tabular-nums; min-width: 3.2em; color: var(--ig-muted); }
.ig-plot { display: block; width: 100%; height: auto; }
.ig-plot text { font-family: inherit; fill: var(--ig-fg); }
.ig-status { font-weight: 600; margin: 0.2em 0 0; min-height: 2.8em; font-variant-numeric: tabular-nums; }
.ig-note { color: var(--ig-muted); }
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
  const root = html("div", "ig-root", el);
  root.setAttribute("data-prevent-swipe", "");
  root.style.fontSize = get("fontSize", "15px");

  let frac = Math.max(FMIN, Math.min(FMAX, +get("dt", 0.05) || 0.05));
  let running = true, speed = SPEEDS[0];
  let dt, tSim, tDone, nSteps, eu, vv, euPts, vvPts, euE, vvE, euOut, vvMin, vvMax;

  // controls
  const controls = html("div", "ig-controls", root);
  const box = html("label", "ig-slider", controls);
  html("span", null, box).innerHTML = "time step &Delta;t / period";
  const input = html("input", null, box); input.type = "range"; input.min = FMIN; input.max = FMAX; input.step = 0.005; input.value = frac;
  const val = html("span", "ig-val", box);
  input.addEventListener("change", () => input.blur());
  const btns = html("div", "ig-btns", controls);
  const button = (text, fn) => {
    const b = html("button", "ig-btn", btns, text); b.type = "button";
    b.addEventListener("click", () => { b.blur(); fn(); });
    return b;
  };
  button("restart", () => { restart(); setRun(true); });
  const setRun = (on) => { running = on; bRun.textContent = running ? "pause" : "run"; bRun.classList.toggle("ig-active", !running); };
  const bRun = button("pause", () => { if (!running && tDone >= NPER) restart(); setRun(!running); });
  const bSpeed = button(`speed ×${speed}`, () => { speed = SPEEDS[(SPEEDS.indexOf(speed) + 1) % SPEEDS.length]; bSpeed.textContent = `speed ×${speed}`; });

  // plot: phase portrait on the left, energy against time on the right
  const plot = svg("svg", { viewBox: `0 0 ${W} ${H}`, class: "ig-plot", role: "img",
    "aria-label": "phase portrait of a harmonic oscillator integrated by forward Euler and by velocity Verlet, beside the energy of both against time" }, root);
  const lab = (x, y, s, o = {}) => { const t = svg("text", Object.assign({ x, y, "font-size": 16 }, o), plot); t.textContent = s; return t; };
  const muted = "fill: var(--ig-muted)";
  const X = (x) => PL + (x + XR) / (2 * XR) * (PR - PL), Y = (v) => PB - (v + XR) / (2 * XR) * (PB - PT);
  const TX = (t) => QL + t / NPER * (QR - QL);
  const EY = (r) => QB - (Math.max(LMIN, Math.min(LMAX + 0.2, Math.log10(r))) - LMIN) / (LMAX - LMIN) * (QB - QT);

  const id = "ig-clip-" + (uid++);
  const defs = svg("defs", {}, plot);
  svg("rect", { x: PL, y: PT, width: PR - PL, height: PB - PT }, svg("clipPath", { id: id + "a" }, defs));
  svg("rect", { x: QL, y: QT, width: QR - QL, height: QB - QT }, svg("clipPath", { id: id + "b" }, defs));

  svg("rect", { x: PL, y: PT, width: PR - PL, height: PB - PT, fill: "none", stroke: "var(--ig-grid)" }, plot);
  svg("line", { x1: PL, x2: PR, y1: Y(0), y2: Y(0), stroke: "var(--ig-grid)" }, plot);
  svg("line", { x1: X(0), x2: X(0), y1: PT, y2: PB, stroke: "var(--ig-grid)" }, plot);
  for (const t of [-2, -1, 0, 1, 2]) {
    lab(X(t), PB + 20, t, { "text-anchor": "middle", style: muted, "font-size": 14 });
    lab(PL - 8, Y(t) + 5, t, { "text-anchor": "end", style: muted, "font-size": 14 });
  }
  lab((PL + PR) / 2, PB + 38, "position x", { "text-anchor": "middle", style: muted });
  lab(20, (PT + PB) / 2, "velocity v", { "text-anchor": "middle", style: muted, transform: `rotate(-90 20 ${(PT + PB) / 2})` });
  svg("circle", { cx: X(0), cy: Y(0), r: X(1) - X(0), fill: "none", stroke: "var(--ig-muted)", "stroke-width": 1.5, "stroke-dasharray": "6 5" }, plot);
  const gA = svg("g", { "clip-path": `url(#${id}a)` }, plot);
  const euPath = svg("path", { fill: "none", stroke: "var(--ig-orange)", "stroke-width": 1.8, "stroke-linejoin": "round", opacity: 0.85 }, gA);
  const vvPath = svg("path", { fill: "none", stroke: "var(--ig-teal)", "stroke-width": 2.4, "stroke-linejoin": "round" }, gA);
  const euDot = svg("circle", { r: 7, fill: "var(--ig-orange)" }, gA);
  const vvDot = svg("circle", { r: 7, fill: "var(--ig-teal)" }, gA);
  lab(PL + 10, PT + 20, "forward Euler", { style: "fill: var(--ig-orange)", "font-weight": 600 });
  lab(PL + 10, PT + 41, "velocity Verlet", { style: "fill: var(--ig-teal)", "font-weight": 600 });
  lab(PR - 8, PB - 10, "dashed: exact", { "text-anchor": "end", style: muted, "font-size": 14 });

  svg("rect", { x: QL, y: QT, width: QR - QL, height: QB - QT, fill: "none", stroke: "var(--ig-grid)" }, plot);
  for (let k = 0; k <= LMAX; k++) {
    svg("line", { x1: QL, x2: QR, y1: EY(10 ** k), y2: EY(10 ** k), stroke: k === 0 ? "var(--ig-muted)" : "var(--ig-grid)", "stroke-dasharray": k === 0 ? "6 5" : "none" }, plot);
    lab(QL - 8, EY(10 ** k) + 5, 10 ** k, { "text-anchor": "end", style: muted, "font-size": 14 });
  }
  for (let p = 0; p <= NPER; p += 2) {
    svg("line", { x1: TX(p), x2: TX(p), y1: QB, y2: QB + 5, stroke: "var(--ig-muted)" }, plot);
    lab(TX(p), QB + 20, p, { "text-anchor": "middle", style: muted, "font-size": 14 });
  }
  lab((QL + QR) / 2, QB + 40, "time, in periods", { "text-anchor": "middle", style: muted });
  lab(QL - 52, (QT + QB) / 2, "energy E / E₀  (log scale)", { "text-anchor": "middle", style: muted, transform: `rotate(-90 ${QL - 52} ${(QT + QB) / 2})` });
  const gB = svg("g", { "clip-path": `url(#${id}b)` }, plot);
  const euEPath = svg("path", { fill: "none", stroke: "var(--ig-orange)", "stroke-width": 2.2, "stroke-linejoin": "round" }, gB);
  const vvEPath = svg("path", { fill: "none", stroke: "var(--ig-teal)", "stroke-width": 2.6, "stroke-linejoin": "round" }, gB);

  const status = html("div", "ig-status", root);
  if (get("status", true) === false) status.style.display = "none";
  const note = html("div", "ig-note", root);
  if (get("note", true) === false) note.style.display = "none";
  note.innerHTML = "A harmonic oscillator with m = 1 and ω = 1, started at x = 1, v = 0. Both integrators take the same " +
    "steps of size Δt. The exact trajectory is the dashed circle, and the exact energy is the dashed line E / E₀ = 1.";

  const E0 = 0.5;
  function restart() {
    dt = 2 * Math.PI * frac; tSim = 0; tDone = 0; nSteps = 0;
    eu = { x: 1, v: 0 }; vv = { x: 1, v: 0 };
    euPts = [[1, 0]]; vvPts = [[1, 0]]; euE = [[0, 1]]; vvE = [[0, 1]];
    euOut = false; vvMin = 1; vvMax = 1;
    val.textContent = frac.toFixed(3);
    draw();
  }

  function advance(periods) {
    tSim = Math.min(NPER, tSim + periods);
    while ((nSteps + 1) * frac <= tSim + 1e-12) {
      nSteps++; tDone = nSteps * frac;
      if (!euOut) {
        eu = eulerStep(eu, dt);
        euPts.push([eu.x, eu.v]); euE.push([tDone, energy(eu) / E0]);
        if (Math.abs(eu.x) > 40 || Math.abs(eu.v) > 40) euOut = true;      // far outside the frame: stop following it
      }
      if (Math.abs(vv.x) < 1e6) {
        vv = verletStep(vv, dt);
        const r = energy(vv) / E0;
        vvPts.push([vv.x, vv.v]); vvE.push([tDone, r]);
        if (r < vvMin) vvMin = r; if (r > vvMax) vvMax = r;
      }
    }
    if (tSim >= NPER) { tDone = NPER; setRun(false); }
  }

  const pathOf = (pts, fx, fy) => {
    let d = "";
    for (let i = 0; i < pts.length; i++) d += (i ? "L" : "M") + fx(pts[i][0]).toFixed(1) + "," + fy(pts[i][1]).toFixed(1);
    return d;
  };
  const clampX = (x) => X(Math.max(-60, Math.min(60, x))), clampY = (v) => Y(Math.max(-60, Math.min(60, v)));
  const fmtE = (r) => (r >= 1000 ? r.toExponential(1).replace("e+", " × 10^") : r >= 10 ? r.toFixed(1) : r.toFixed(3));

  function draw() {
    euPath.setAttribute("d", pathOf(euPts, clampX, clampY)); vvPath.setAttribute("d", pathOf(vvPts, clampX, clampY));
    euEPath.setAttribute("d", pathOf(euE, TX, EY)); vvEPath.setAttribute("d", pathOf(vvE, TX, EY));
    euDot.setAttribute("cx", clampX(eu.x)); euDot.setAttribute("cy", clampY(eu.v));
    vvDot.setAttribute("cx", clampX(vv.x)); vvDot.setAttribute("cy", clampY(vv.v));

    const h = dt, growth = 1 + h * h, rE = euE[euE.length - 1][1], rV = vvE[vvE.length - 1][1];
    let v;
    if (h >= 2) v = "ωΔt ≥ 2: velocity Verlet is unstable too. The step is longer than the motion it has to resolve.";
    else if (h > 1) v = "Verlet is still bounded, but with so few steps per period its energy error is tens of percent.";
    else v = `Euler: energy × ${growth.toFixed(4)} at every step. Verlet: energy stays within (ωΔt)²/4 = ` +
      `${(100 * h * h / 4).toFixed(h < 0.2 ? 2 : 1)}% of E₀.`;
    status.innerHTML = `Δt = ${frac.toFixed(3)} period (ωΔt = ${h.toFixed(2)}) &nbsp; ` +
      `t = ${tDone.toFixed(1)} periods &nbsp; Euler E/E₀ = ${fmtE(rE)} &nbsp; Verlet E/E₀ = ${fmtE(rV)}<br>${v}`;
  }

  input.addEventListener("input", () => { frac = +input.value; restart(); setRun(true); });

  // run only while on screen: a page can hold several widgets, and a deck keeps hidden slides in the DOM
  let visible = true, raf = 0, alive = true;
  const io = typeof IntersectionObserver !== "undefined"
    ? new IntersectionObserver((entries) => { visible = entries[entries.length - 1].isIntersecting; }) : null;
  if (io) io.observe(root);
  function tick() {
    if (!alive) return;
    if (running && visible && tSim < NPER) { advance(speed / 120); draw(); }   // 0.5 period per second at speed 1
    raf = requestAnimationFrame(tick);
  }

  const html0 = typeof document !== "undefined" ? document.documentElement : null;
  const syncDark = () => {
    const dark = !!html0 && html0.classList.contains("dark");
    if (dark !== root.classList.contains("ig-dark")) root.classList.toggle("ig-dark", dark);
  };
  const obs = html0 && typeof MutationObserver !== "undefined" ? new MutationObserver(syncDark) : null;
  if (obs) obs.observe(html0, { attributes: true, attributeFilter: ["class"] });

  syncDark();
  restart();
  raf = requestAnimationFrame(tick);
  return () => { alive = false; cancelAnimationFrame(raf); if (obs) obs.disconnect(); if (io) io.disconnect(); };
}

export default { render };
export { eulerStep, verletStep, energy, shadowEnergy };
