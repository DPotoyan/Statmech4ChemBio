// Onsager's regression hypothesis, running live in the browser.
//
// Two ensembles of Langevin particles (m = 1, kT = 1) move in the same well, U(x) = x^2/2 + k4 x^4/4.
//   teal: at equilibrium, never disturbed. Its fluctuations give the correlation function C(t) = <x(0) x(t)>.
//   red:  held off center by a constant force f, which is switched off at t = 0. Its mean position relaxes.
// The hypothesis says that for a weak force  <x(t)>_released / (beta f) = C(t).
// Both ensembles start from the same random numbers (the same quantile of their Boltzmann distributions and the
// same velocity) and receive the same random kicks, so the difference of their means shows the effect of the
// force alone. In the harmonic well the result holds for any force. In the anharmonic well (k4 = 1) it fails
// when f times the size of a fluctuation is no longer small compared with kT.
//
// anywidget shape, export default { render({ model, el }) }, reading only model.get. No dependencies.
// Model keys, optional: fontSize (CSS size), N (particles per ensemble, default 6000), gamma (friction rate,
// default 0.5), force (default 0.5), well ("harmonic" or "anharmonic"), status and note (false hides them).

const TEAL = "#107895", CARDINAL = "#C8102E";
const SVGNS = "http://www.w3.org/2000/svg";

// quantile function of the density proportional to exp(-U(x) + f x), tabulated on a grid
function makeQuantile(k4, f) {
  const M = 4001, lo = -6, hi = 8, h = (hi - lo) / (M - 1);
  const cdf = new Float64Array(M);
  let prev = 0;
  for (let i = 0; i < M; i++) {
    const x = lo + i * h, w = Math.exp(-(0.5 * x * x + 0.25 * k4 * x ** 4) + f * x);
    if (i) cdf[i] = cdf[i - 1] + 0.5 * (prev + w) * h;
    prev = w;
  }
  const Z = cdf[M - 1];
  return (u) => {
    const target = u * Z;
    let a = 0, b = M - 1;
    while (b - a > 1) { const c = (a + b) >> 1; if (cdf[c] < target) a = c; else b = c; }
    const span = cdf[b] - cdf[a];
    return lo + (a + (span > 0 ? (target - cdf[a]) / span : 0.5)) * h;
  };
}

function createEnsembles(N, rand = Math.random) {
  const xa = new Float64Array(N), xb = new Float64Array(N), va = new Float64Array(N), vb = new Float64Array(N);
  const x0 = new Float64Array(N);
  const st = { N, xa, xb, va, vb, x0, t: 0, steps: 0, k4: 0, f: 0.5 };
  const gauss = () => {
    let u = 0;
    while (u === 0) u = rand();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * rand());
  };
  st.reset = (k4, f) => {
    st.k4 = k4; st.f = f;
    const q0 = makeQuantile(k4, 0), qf = makeQuantile(k4, f);
    for (let i = 0; i < N; i++) {
      const u = (i + rand()) / N;                                     // stratified: one sample in each slice
      xa[i] = q0(u); xb[i] = qf(u); x0[i] = xa[i];
      va[i] = vb[i] = gauss();
    }
    st.t = 0; st.steps = 0;
  };
  // one BAOAB step for both ensembles, with the same random kick for partners; the force f is off
  st.step = (dt, gamma) => {
    const k4 = st.k4, c = Math.exp(-gamma * dt), s = Math.sqrt(1 - c * c), hdt = 0.5 * dt;
    for (let i = 0; i < N; i++) {
      const g = s * gauss();
      let x = xa[i], v = va[i];
      v -= hdt * (x + k4 * x * x * x); x += hdt * v; v = c * v + g; x += hdt * v; v -= hdt * (x + k4 * x * x * x);
      xa[i] = x; va[i] = v;
      x = xb[i]; v = vb[i];
      v -= hdt * (x + k4 * x * x * x); x += hdt * v; v = c * v + g; x += hdt * v; v -= hdt * (x + k4 * x * x * x);
      xb[i] = x; vb[i] = v;
    }
    st.t += dt; st.steps++;
  };
  // C(t) = <x(0) x(t)> - <x(0)><x(t)> of the equilibrium ensemble, and the response <x_b - x_a> / f
  st.measure = () => {
    let s0 = 0, sa = 0, sb = 0, s0a = 0;
    for (let i = 0; i < N; i++) { s0 += x0[i]; sa += xa[i]; sb += xb[i]; s0a += x0[i] * xa[i]; }
    return { C: s0a / N - (s0 / N) * (sa / N), R: (sb - sa) / N / st.f, meanB: sb / N, meanA: sa / N };
  };
  return st;
}

const DT = 0.02, TMAX = 16, HOLD = 50, PER_FRAME = 3;
const W = 460, H = 400, PL = 30, PR = 448, BASE = 332, XLO = -4, XHI = 6.5, NB = 60, DSCALE = 400;   // left plot
const W2 = 520, QL = 62, QR = 505, QT = 20, QB = 352, YLO = -0.6, YHI = 1.15;                          // right plot

const CSS = `
.rg-root { --rg-fg: #212529; --rg-muted: #6c757d; --rg-border: #ced4da; --rg-btn: #f8f9fa; --rg-card: #ffffff;
  --rg-teal: ${TEAL}; --rg-red: ${CARDINAL}; --rg-on: #e7f1f4; --rg-grid: #e9ecef;
  color: var(--rg-fg); background: var(--rg-card); border: 1px solid var(--rg-border); border-radius: 10px;
  padding: 0.7em 1em; text-align: left; line-height: 1.4; letter-spacing: normal; font-family: inherit;
  box-sizing: border-box; max-width: 100%; margin: 0.6em 0 1.2em; }
.rg-root.rg-dark { --rg-fg: #e9ecef; --rg-muted: #adb5bd; --rg-border: #495057; --rg-btn: #2b3035; --rg-card: #1e2125;
  --rg-teal: #45a9c6; --rg-red: #f05d6f; --rg-on: #1f3a44; --rg-grid: #343a40; }
.rg-controls { display: flex; flex-wrap: wrap; align-items: center; gap: 0.4em 1.2em; margin: 0 0 0.5em; }
.rg-btns { display: flex; flex-wrap: wrap; gap: 0.35em; }
.rg-btn { font: inherit; color: var(--rg-fg); background: var(--rg-btn); border: 1px solid var(--rg-border);
  border-radius: 999px; padding: 0.12em 0.75em; cursor: pointer; line-height: 1.5; margin: 0; }
.rg-btn:hover { border-color: ${TEAL}; }
.rg-btn.rg-active { border-color: var(--rg-teal); background: var(--rg-on); font-weight: 600; }
.rg-slider { display: flex; align-items: center; gap: 0.5em; }
.rg-slider input { width: 7em; accent-color: ${TEAL}; }
.rg-val { font-variant-numeric: tabular-nums; min-width: 2.4em; color: var(--rg-muted); }
.rg-body { display: flex; flex-wrap: wrap; gap: 0.6em 1.2em; align-items: flex-start; }
.rg-left { flex: 1 1 15em; min-width: 12em; }
.rg-right { flex: 1.15 1 18em; min-width: 14em; }
.rg-plot { display: block; width: 100%; height: auto; }
.rg-legend { display: flex; flex-wrap: wrap; justify-content: space-between; gap: 0 1em; padding: 0 0.4em; font-size: 0.85em; font-weight: 600; }
.rg-key-a { color: var(--rg-teal); }
.rg-key-b { color: var(--rg-red); }
.rg-plot text { font-family: inherit; fill: var(--rg-fg); }
.rg-status { font-weight: 600; margin: 0.4em 0 0; min-height: 2.8em; font-variant-numeric: tabular-nums; }
.rg-note { color: var(--rg-muted); }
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
  const root = html("div", "rg-root", el);
  root.setAttribute("data-prevent-swipe", "");
  root.style.fontSize = get("fontSize", "15px");

  const N = Math.max(500, Math.min(20000, Math.round(+get("N", 6000)) || 6000));
  const clamp = (v, lo, hi, d) => (Number.isFinite(+v) ? Math.max(lo, Math.min(hi, +v)) : d);
  let gamma = clamp(get("gamma", 0.5), 0.25, 8, 0.5), force = clamp(get("force", 0.5), 0.25, 3, 0.5);
  let k4 = get("well", "harmonic") === "anharmonic" ? 1 : 0;
  const ens = createEnsembles(N);

  const controls = html("div", "rg-controls", root);
  const btns = html("div", "rg-btns", controls);
  const button = (text, fn, parent = btns) => {
    const b = html("button", "rg-btn", parent, text); b.type = "button";
    b.addEventListener("click", () => { b.blur(); fn(); });
    return b;
  };
  const bHarm = button("harmonic", () => { k4 = 0; restart(); });
  const bAnh = button("anharmonic", () => { k4 = 1; restart(); });
  const slider = (label, min, max, step, value) => {
    const box = html("label", "rg-slider", controls);
    html("span", null, box, label);
    const s = html("input", null, box); s.type = "range"; s.min = min; s.max = max; s.step = step; s.value = value;
    const v = html("span", "rg-val", box);
    s.addEventListener("change", () => s.blur());
    return [s, v];
  };
  const [sF, vF] = slider("force f", 0.25, 3, 0.25, force);
  const [sG, vG] = slider("friction γ", -2, 3, 0.5, Math.log2(gamma));
  const btns2 = html("div", "rg-btns", controls);
  button("release again", () => restart(), btns2);
  let running = true;
  const bRun = button("pause", () => { running = !running; bRun.textContent = running ? "pause" : "run"; bRun.classList.toggle("rg-active", !running); }, btns2);

  const body = html("div", "rg-body", root);
  const lab = (p, x, y, s, o = {}) => { const t = svg("text", Object.assign({ x, y, "font-size": 16 }, o), p); t.textContent = s; return t; };
  const muted = "fill: var(--rg-muted)";

  // left plot: the well and the histograms of the two ensembles
  const left = html("div", "rg-left", body);
  const legend = html("div", "rg-legend", left);
  html("span", "rg-key-a", legend).textContent = "at equilibrium";
  const labB = html("span", "rg-key-b", legend);
  const plot = svg("svg", { viewBox: `0 0 ${W} ${H}`, class: "rg-plot", role: "img",
    "aria-label": "histograms of the equilibrium ensemble and of the released ensemble in the well" }, left);
  const PX = (x) => PL + (x - XLO) / (XHI - XLO) * (PR - PL);
  const clipId = `rg-clip-${uid++}`;
  svg("rect", { x: PL, y: 14, width: PR - PL, height: BASE - 14 }, svg("clipPath", { id: clipId }, svg("defs", {}, plot)));
  const g = svg("g", { "clip-path": `url(#${clipId})` }, plot);
  const pU = svg("path", { fill: "none", stroke: "var(--rg-muted)", "stroke-width": 1.4 }, g);
  const hA = svg("path", { fill: "var(--rg-teal)", "fill-opacity": 0.35, stroke: "var(--rg-teal)", "stroke-width": 1.4 }, g);
  const hB = svg("path", { fill: "var(--rg-red)", "fill-opacity": 0.3, stroke: "var(--rg-red)", "stroke-width": 1.4 }, g);
  svg("line", { x1: PL, x2: PR, y1: BASE, y2: BASE, stroke: "var(--rg-muted)" }, plot);
  for (const x of [-4, -2, 0, 2, 4, 6]) {
    svg("line", { x1: PX(x), x2: PX(x), y1: BASE, y2: BASE + 5, stroke: "var(--rg-muted)" }, plot);
    lab(plot, PX(x), BASE + 22, String(x).replace("-", "−"), { "text-anchor": "middle", style: muted });
  }
  lab(plot, (PL + PR) / 2, BASE + 44, "position x", { "text-anchor": "middle", style: muted });
  const markB = svg("path", { fill: "var(--rg-red)" }, plot);
  const labU = lab(plot, PX(4.75), 70, "U(x)", { style: muted, "font-size": 14 });

  // right plot: the two curves against time
  const right = html("div", "rg-right", body);
  const legend2 = html("div", "rg-legend", right);
  html("span", "rg-key-a", legend2).textContent = "line: ⟨x(0) x(t)⟩ at equilibrium";
  html("span", "rg-key-b", legend2).textContent = "points: ⟨Δx(t)⟩ / βf after release";
  const plot2 = svg("svg", { viewBox: `0 0 ${W2} ${H}`, class: "rg-plot", role: "img",
    "aria-label": "equilibrium correlation function and relaxation after release, against time" }, right);
  const TX = (t) => QL + t / TMAX * (QR - QL);
  const CY = (c) => QB - (Math.max(YLO, Math.min(YHI, c)) - YLO) / (YHI - YLO) * (QB - QT);
  svg("line", { x1: QL, x2: QR, y1: QB, y2: QB, stroke: "var(--rg-muted)" }, plot2);
  svg("line", { x1: QL, x2: QL, y1: QT, y2: QB, stroke: "var(--rg-muted)" }, plot2);
  svg("line", { x1: QL, x2: QR, y1: CY(0), y2: CY(0), stroke: "var(--rg-grid)", "stroke-width": 1.5 }, plot2);
  for (const t of [0, 4, 8, 12, 16]) {
    svg("line", { x1: TX(t), x2: TX(t), y1: QB, y2: QB + 5, stroke: "var(--rg-muted)" }, plot2);
    lab(plot2, TX(t), QB + 22, String(t), { "text-anchor": "middle", style: muted });
  }
  for (const c of [-0.5, 0, 0.5, 1]) {
    svg("line", { x1: QL - 5, x2: QL, y1: CY(c), y2: CY(c), stroke: "var(--rg-muted)" }, plot2);
    lab(plot2, QL - 8, CY(c) + 5, String(c).replace("-", "−"), { "text-anchor": "end", style: muted });
  }
  lab(plot2, (QL + QR) / 2, QB + 42, "time t after the force is switched off", { "text-anchor": "middle", style: muted });
  const pC = svg("path", { fill: "none", stroke: "var(--rg-teal)", "stroke-width": 2.4, "stroke-linejoin": "round" }, plot2);
  const dotsG = svg("g", {}, plot2);

  const status = html("div", "rg-status", root);
  if (get("status", true) === false) status.style.display = "none";
  const note = html("div", "rg-note", root);
  if (get("note", true) === false) note.style.display = "none";
  note.innerHTML = `Two ensembles of ${N} Langevin particles with m = 1 and k<sub>B</sub>T = 1. Teal: at equilibrium, never disturbed. ` +
    "Red: held off center by the force f, which is switched off at t = 0. Right: the correlation function of the equilibrium " +
    "fluctuations (line) and the mean displacement of the released ensemble divided by βf (points). The two ensembles receive " +
    "the same random kicks, so their difference shows the effect of the force alone. The anharmonic well is U = x²/2 + x⁴/4.";

  let hold = 0, dC = "", C0 = 1, R0 = 1, last = { C: 1, R: 1, meanB: 0, meanA: 0 };
  function restart() {
    ens.reset(k4, force);
    hold = HOLD; dC = "";
    while (dotsG.firstChild) dotsG.removeChild(dotsG.firstChild);
    last = ens.measure(); C0 = last.C; R0 = last.R;
    record();
    drawStatic(); draw();
  }

  function drawStatic() {
    bHarm.classList.toggle("rg-active", k4 === 0); bAnh.classList.toggle("rg-active", k4 === 1);
    vF.textContent = force.toFixed(2);
    vG.textContent = gamma < 1 ? gamma.toFixed(2) : gamma.toFixed(gamma % 1 ? 1 : 0);
    let d = "";
    for (let i = 0; i <= 120; i++) {
      const x = XLO + (XHI - XLO) * i / 120, U = 0.5 * x * x + 0.25 * k4 * x ** 4;
      d += (i ? "L" : "M") + PX(x).toFixed(1) + "," + (BASE - 26 * U).toFixed(1);
    }
    pU.setAttribute("d", d);
    labU.setAttribute("x", PX(k4 ? 2.55 : 4.75));
  }

  function histPath(x) {
    const cnt = new Float64Array(NB), bw = (XHI - XLO) / NB;
    for (let i = 0; i < N; i++) { const b = Math.floor((x[i] - XLO) / bw); if (b >= 0 && b < NB) cnt[b]++; }
    let d = `M${PX(XLO).toFixed(1)},${BASE}`;
    for (let b = 0; b < NB; b++) {
      const y = (BASE - DSCALE * cnt[b] / (N * bw)).toFixed(1);
      d += `L${PX(XLO + b * bw).toFixed(1)},${y}L${PX(XLO + (b + 1) * bw).toFixed(1)},${y}`;
    }
    return d + `L${PX(XHI).toFixed(1)},${BASE}Z`;
  }

  function record() {
    last = ens.measure();
    dC += (dC ? "L" : "M") + TX(ens.t).toFixed(1) + "," + CY(last.C).toFixed(1);
    if (ens.steps % 12 === 0) svg("circle", { cx: TX(ens.t).toFixed(1), cy: CY(last.R).toFixed(1), r: 3.4, fill: "var(--rg-red)" }, dotsG);
  }

  function draw() {
    hA.setAttribute("d", histPath(ens.xa)); hB.setAttribute("d", histPath(ens.xb));
    const mx = PX(last.meanB);
    markB.setAttribute("d", `M${mx.toFixed(1)},${BASE - 1}l-7,-12h14Z`);
    labB.textContent = hold > 0 ? "held by the force f" : "released";
    pC.setAttribute("d", dC);
    const dev = (R0 - C0) / C0;
    let v;
    if (Math.abs(dev) < 0.06) v = "Linear response: the released ensemble relaxes along the equilibrium correlation function.";
    else v = `Beyond linear response: the displacement per unit force is ${Math.abs(100 * dev).toFixed(0)}% ${dev < 0 ? "smaller" : "larger"} than β⟨x²⟩, and the decay is different.`;
    if (hold > 0) v = "The force holds the red ensemble off center. It is about to be switched off.";
    status.innerHTML = `t = ${ens.t.toFixed(1)} &nbsp; ⟨x(0)x(t)⟩ = ${last.C.toFixed(3)} &nbsp; ⟨Δx(t)⟩/βf = ${last.R.toFixed(3)}` +
      ` &nbsp; at t = 0: ${C0.toFixed(3)} and ${R0.toFixed(3)}<br>${v}`;
  }

  function advance() {
    if (hold > 0) { hold--; return; }
    for (let s = 0; s < PER_FRAME && ens.t < TMAX - 1e-9; s++) {
      ens.step(DT, gamma);
      if (ens.steps % 3 === 0) record();
    }
  }

  sF.addEventListener("input", () => { force = +sF.value; restart(); });
  sG.addEventListener("input", () => { gamma = 2 ** +sG.value; restart(); });

  // run only while on screen: a page can hold several widgets, and a deck keeps hidden slides in the DOM
  let visible = true, raf = 0, alive = true;
  const io = typeof IntersectionObserver !== "undefined"
    ? new IntersectionObserver((entries) => { visible = entries[entries.length - 1].isIntersecting; }) : null;
  if (io) io.observe(root);
  function tick() {
    if (!alive) return;
    if (running && visible && (hold > 0 || ens.t < TMAX - 1e-9)) { advance(); draw(); }
    raf = requestAnimationFrame(tick);
  }

  const html0 = typeof document !== "undefined" ? document.documentElement : null;
  const syncDark = () => {
    const dark = !!html0 && html0.classList.contains("dark");
    if (dark !== root.classList.contains("rg-dark")) root.classList.toggle("rg-dark", dark);
  };
  const obs = html0 && typeof MutationObserver !== "undefined" ? new MutationObserver(syncDark) : null;
  if (obs) obs.observe(html0, { attributes: true, attributeFilter: ["class"] });

  syncDark();
  restart();
  raf = requestAnimationFrame(tick);
  return () => { alive = false; cancelAnimationFrame(raf); if (obs) obs.disconnect(); if (io) io.disconnect(); };
}

export default { render };
export { createEnsembles, makeQuantile };
