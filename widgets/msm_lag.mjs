// A Markov state model of diffusion in a three-well potential: states, lag time and the slowest relaxation time.
//
// A particle diffuses in U(x) = -2.5 cos(pi x) + 0.05 x^4 + 0.15 x with k_BT = 1 and D = 1. The data are 2000
// trajectories of overdamped Langevin dynamics of length 10, started from the Boltzmann distribution, with a frame
// every 0.02. The states are n intervals of equal width that divide -2.8 < x < 2.8, and the two outer ones extend to
// infinity. Transitions between states are counted at the lag time tau. Because the data are at equilibrium the
// counts of the two directions are added, which gives a transition matrix with detailed balance. Its second
// eigenvalue mu_1 gives the slowest relaxation time t_1 = -tau / ln(mu_1), and its second left eigenvector is the
// slow function of the model, a step function of x.
// The exact slow function and relaxation time come from the grid master equation of the same potential (640 points,
// hop rates exp(-(U_j - U_i) / 2) / h^2), by inverse iteration.
// Left: the potential with the state boundaries (orange), and below it the slow function, exact and from the model.
// Right: t_1 of the model against the lag time, with the exact value.
//
// anywidget shape, export default { render({ model, el }) }, reading only model.get. No dependencies.
// Model keys, optional: fontSize (CSS size), states (2 to 30, default 3), lag (lag time, the nearest of 0.02, 0.04,
// 0.1, 0.2, 0.5, 1, 2, 4, default 0.5), note (false hides the caption).

const TEAL = "#107895", CARDINAL = "#C8102E", ORANGE = "#e07b00";
const SVGNS = "http://www.w3.org/2000/svg";
const LAGS = [1, 2, 5, 10, 25, 50, 100, 200], FRAME = 0.02, DT = 0.002, STRIDE = 10, NFRAMES = 500, NTRAJ = 2000;
const XLO = -2.8, XHI = 2.8, NG = 640, GLO = -3.2, GHI = 3.2;

const potential = (x) => -2.5 * Math.cos(Math.PI * x) + 0.05 * x ** 4 + 0.15 * x;
const slope = (x) => 2.5 * Math.PI * Math.sin(Math.PI * x) + 0.2 * x ** 3 + 0.15;

// seeded uniform numbers
function uniform(seed) {
  let a = seed >>> 0;
  return () => { a = (a + 0x6D2B79F5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}

// exact slowest relaxation time and slow function from the grid master equation, by inverse iteration
function exactSlow() {
  const n = NG, h = (GHI - GLO) / (n - 1), x = new Float64Array(n), u = new Float64Array(n), sp = new Float64Array(n);
  let norm = 0, umin = Infinity;
  for (let i = 0; i < n; i++) { x[i] = GLO + i * h; u[i] = potential(x[i]); if (u[i] < umin) umin = u[i]; }
  for (let i = 0; i < n; i++) { sp[i] = Math.exp(-(u[i] - umin) / 2); norm += sp[i] * sp[i]; }
  for (let i = 0; i < n; i++) sp[i] /= Math.sqrt(norm);                 // square root of the Boltzmann distribution
  // symmetric form of the rate matrix: off-diagonal 1 / h^2, diagonal minus the sum of the rates that leave a point
  const diag = new Float64Array(n), off = 1 / (h * h), shift = -0.03;
  for (let i = 0; i < n; i++) {
    let out = 0;
    if (i > 0) out += Math.exp(-(u[i - 1] - u[i]) / 2) * off;
    if (i < n - 1) out += Math.exp(-(u[i + 1] - u[i]) / 2) * off;
    diag[i] = -out - shift;
  }
  let v = new Float64Array(n); for (let i = 0; i < n; i++) v[i] = x[i] * sp[i];
  const c = new Float64Array(n), d = new Float64Array(n);
  let lambda = 0;
  for (let it = 0; it < 80; it++) {
    let dot = 0; for (let i = 0; i < n; i++) dot += v[i] * sp[i];
    let len = 0; for (let i = 0; i < n; i++) { v[i] -= dot * sp[i]; len += v[i] * v[i]; }
    len = Math.sqrt(len); for (let i = 0; i < n; i++) v[i] /= len;
    c[0] = off / diag[0]; d[0] = v[0] / diag[0];                        // solve the tridiagonal system
    for (let i = 1; i < n; i++) { const m = diag[i] - off * c[i - 1]; c[i] = off / m; d[i] = (v[i] - off * d[i - 1]) / m; }
    const w = new Float64Array(n); w[n - 1] = d[n - 1];
    for (let i = n - 2; i >= 0; i--) w[i] = d[i] - c[i] * w[i + 1];
    let num = 0, den = 0; for (let i = 0; i < n; i++) { num += v[i] * w[i]; den += w[i] * w[i]; }
    lambda = shift + num / den; v = w;
  }
  let dot = 0; for (let i = 0; i < n; i++) dot += v[i] * sp[i];
  let len = 0; for (let i = 0; i < n; i++) { v[i] -= dot * sp[i]; len += v[i] * v[i]; }
  const psi = new Float64Array(n); len = Math.sqrt(len);
  for (let i = 0; i < n; i++) psi[i] = v[i] / len / sp[i];             // normalized so that its mean square is 1
  const sign = psi[Math.round(n * 0.2)] > 0 ? 1 : -1;
  for (let i = 0; i < n; i++) psi[i] *= sign;                           // positive in the left well
  return { x, psi, sp, time: -1 / lambda };
}

// trajectories of overdamped Langevin dynamics from the Boltzmann distribution; frames in rows of length NTRAJ
function simulate(seed, nTraj = NTRAJ) {
  const uni = uniform(seed), E = exactSlow.cache || (exactSlow.cache = exactSlow());
  const cdf = new Float64Array(NG); let s = 0;
  for (let i = 0; i < NG; i++) { s += E.sp[i] * E.sp[i]; cdf[i] = s; }
  const x = new Float64Array(nTraj), frames = new Float32Array((NFRAMES + 1) * nTraj), amp = Math.sqrt(2 * DT);
  for (let j = 0; j < nTraj; j++) {
    const r = uni() * s; let lo = 0, hi = NG - 1;
    while (hi - lo > 1) { const m = (lo + hi) >> 1; if (cdf[m] < r) lo = m; else hi = m; }
    x[j] = E.x[hi]; frames[j] = x[j];
  }
  for (let f = 1; f <= NFRAMES; f++) {
    for (let st = 0; st < STRIDE; st++) {
      for (let j = 0; j < nTraj; j += 2) {                              // two normal numbers from two uniform ones
        const rad = Math.sqrt(-2 * Math.log(uni() + 1e-300)), ang = 2 * Math.PI * uni();
        x[j] += -slope(x[j]) * DT + amp * rad * Math.cos(ang);
        if (j + 1 < nTraj) x[j + 1] += -slope(x[j + 1]) * DT + amp * rad * Math.sin(ang);
      }
    }
    frames.set(x, f * nTraj);
  }
  return { frames, nTraj };
}

// eigenvalues and eigenvectors of a symmetric matrix by Jacobi rotations
function jacobi(A) {
  const n = A.length, V = Array.from({ length: n }, (_, i) => { const r = new Float64Array(n); r[i] = 1; return r; });
  for (let sweep = 0; sweep < 60; sweep++) {
    let offsum = 0; for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) offsum += A[p][q] * A[p][q];
    if (offsum < 1e-22) break;
    for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) {
      if (Math.abs(A[p][q]) < 1e-300) continue;
      const theta = (A[q][q] - A[p][p]) / (2 * A[p][q]);
      const t = Math.sign(theta || 1) / (Math.abs(theta) + Math.sqrt(theta * theta + 1)), cs = 1 / Math.sqrt(t * t + 1), sn = t * cs;
      for (let k = 0; k < n; k++) { const akp = A[k][p], akq = A[k][q]; A[k][p] = cs * akp - sn * akq; A[k][q] = sn * akp + cs * akq; }
      for (let k = 0; k < n; k++) { const apk = A[p][k], aqk = A[q][k]; A[p][k] = cs * apk - sn * aqk; A[q][k] = sn * apk + cs * aqk; }
      for (let k = 0; k < n; k++) { const vkp = V[k][p], vkq = V[k][q]; V[k][p] = cs * vkp - sn * vkq; V[k][q] = sn * vkp + cs * vkq; }
    }
  }
  return { values: A.map((row, i) => row[i]), vectors: V };
}

// Markov state model with n states at a lag of `lag` frames: populations, slowest relaxation time, slow function
function msm(data, n, lag) {
  const { frames, nTraj } = data, total = frames.length, state = new Uint8Array(total), scale = n / (XHI - XLO);
  for (let i = 0; i < total; i++) { const k = Math.floor((frames[i] - XLO) * scale); state[i] = k < 0 ? 0 : k >= n ? n - 1 : k; }
  const C = Array.from({ length: n }, () => new Float64Array(n)), shift = lag * nTraj;
  for (let i = 0; i + shift < total; i++) C[state[i + shift]][state[i]] += 1;
  const sum = new Float64Array(n); let all = 0;
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) { sum[i] += C[i][j] + C[j][i]; all += C[i][j] + C[j][i]; }
  const keep = []; for (let i = 0; i < n; i++) if (sum[i] > 0) keep.push(i);
  const S = keep.map((i) => Float64Array.from(keep, (j) => (C[i][j] + C[j][i]) / Math.sqrt(sum[i] * sum[j])));
  const eig = jacobi(S), order = eig.values.map((v, i) => i).sort((a, b) => eig.values[b] - eig.values[a]);
  const mu = keep.length > 1 ? eig.values[order[1]] : NaN;
  const pi = new Float64Array(n), psi = new Float64Array(n).fill(NaN);
  for (let i = 0; i < n; i++) pi[i] = sum[i] / all;
  if (keep.length > 1) {
    let left = 0;
    keep.forEach((i, k) => { psi[i] = eig.vectors[k][order[1]] / Math.sqrt(pi[i]); if (i < n * 0.36) left += pi[i] * psi[i]; });
    if (left < 0) for (let i = 0; i < n; i++) psi[i] = -psi[i];        // positive in the left well
  }
  return { pi, psi, mu, time: mu > 0 && mu < 1 ? -lag * FRAME / Math.log(mu) : NaN };
}

const W = 1000, H = 400, PT = 24, PB = 338, PM = 150, PG = 172;
const A0 = 30, A1 = 455, B0 = 580, B1 = 985;
const XA = 3.0, TMAX = 25;

const CSS = `
.ml-root { --ml-fg: #212529; --ml-muted: #6c757d; --ml-border: #ced4da; --ml-btn: #f8f9fa; --ml-card: #ffffff;
  --ml-teal: ${TEAL}; --ml-orange: ${ORANGE}; --ml-red: ${CARDINAL};
  color: var(--ml-fg); background: var(--ml-card); border: 1px solid var(--ml-border); border-radius: 10px;
  padding: 0.7em 1em; text-align: left; line-height: 1.4; letter-spacing: normal; font-family: inherit;
  box-sizing: border-box; max-width: 100%; margin: 0.6em 0 1.2em; }
.ml-root.ml-dark { --ml-fg: #e9ecef; --ml-muted: #adb5bd; --ml-border: #495057; --ml-btn: #2b3035; --ml-card: #1e2125;
  --ml-teal: #45a9c6; --ml-orange: #f59f3a; --ml-red: #f05d6f; }
.ml-controls { display: flex; flex-wrap: wrap; align-items: center; gap: 0.4em 1.1em; margin: 0 0 0.4em; }
.ml-btn { font: inherit; color: var(--ml-fg); background: var(--ml-btn); border: 1px solid var(--ml-border);
  border-radius: 999px; padding: 0.12em 0.75em; cursor: pointer; line-height: 1.5; margin: 0; }
.ml-btn:hover { border-color: ${TEAL}; }
.ml-slider { display: flex; align-items: center; gap: 0.4em; }
.ml-slider input { width: 6em; accent-color: ${TEAL}; }
.ml-slider .ml-val { min-width: 2em; font-variant-numeric: tabular-nums; }
.ml-plot { display: block; width: 100%; height: auto; }
.ml-plot text { font-family: inherit; fill: var(--ml-fg); }
.ml-status { font-weight: 600; margin: 0.2em 0 0; min-height: 2.9em; font-variant-numeric: tabular-nums; }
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
const fm = (v, d = 2) => v.toFixed(d).replace("-", "−");

function render({ model, el }) {
  const get = (k, d) => { try { const v = model.get(k); return v === undefined || v === null ? d : v; } catch (e) { return d; } };
  const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));

  const style = html("style", null, el); style.textContent = CSS;
  const root = html("div", "ml-root", el);
  root.setAttribute("data-prevent-swipe", "");
  root.style.fontSize = get("fontSize", "15px");

  let n = Math.round(clamp(+get("states", 3), 2, 30));
  const lag0 = clamp(+get("lag", 0.5), 0.02, 4) / FRAME;
  let li = LAGS.reduce((best, v, i) => (Math.abs(Math.log(v / lag0)) < Math.abs(Math.log(LAGS[best] / lag0)) ? i : best), 0);
  let seed = 11;
  const E = exactSlow.cache || (exactSlow.cache = exactSlow());
  let data = simulate(seed);

  const controls = html("div", "ml-controls", root);
  const slider = (label, min, max, step, value, fn) => {
    const wrap = html("label", "ml-slider", controls);
    html("span", null, wrap).innerHTML = label;
    const s = html("input", null, wrap); s.type = "range"; s.min = min; s.max = max; s.step = step; s.value = value;
    const v = html("span", "ml-val", wrap);
    s.addEventListener("input", () => { fn(+s.value); draw(); });
    return { s, v };
  };
  const sN = slider("states", 2, 30, 1, n, (v) => { n = v; });
  const sL = slider("lag time", 0, LAGS.length - 1, 1, li, (v) => { li = v; });
  const again = html("button", "ml-btn", controls, "new trajectories"); again.type = "button";
  again.addEventListener("click", () => { again.blur(); seed += 1; data = simulate(seed); draw(); });

  const plot = svg("svg", { viewBox: `0 0 ${W} ${H}`, class: "ml-plot", role: "img",
    "aria-label": "A three-well potential divided into states, the slow function of the Markov state model, and its slowest relaxation time against the lag time" }, root);
  const muted = "fill: var(--ml-muted)";

  // left: the potential with the state boundaries (top) and the slow function (bottom)
  const xa = (x) => A0 + (x + XA) / (2 * XA) * (A1 - A0);
  const yu = (u) => PM - 8 - (u + 2.8) / 8.8 * (PM - PT - 16), ys = (p) => (PG + PB) / 2 - p / 2.0 * (PB - PG) / 2;
  svg("line", { x1: A0, x2: A1, y1: PB, y2: PB, stroke: "var(--ml-muted)" }, plot);
  for (let v = -2; v <= 2; v += 1) {
    svg("line", { x1: xa(v), x2: xa(v), y1: PB, y2: PB + 6, stroke: "var(--ml-muted)" }, plot);
    svg("text", { x: xa(v), y: PB + 25, "font-size": 18, "text-anchor": "middle", style: muted }, plot).textContent = fm(v, 0);
  }
  svg("text", { x: (A0 + A1) / 2, y: H - 6, "font-size": 18, "text-anchor": "middle", style: muted }, plot).textContent = "x";
  svg("line", { x1: A0, x2: A1, y1: ys(0), y2: ys(0), stroke: "var(--ml-muted)", "stroke-dasharray": "3 5" }, plot);
  const gBounds = svg("g", {}, plot);
  let d = "";
  for (let i = 0; i < NG; i += 2) { const x = E.x[i]; if (Math.abs(x) > XA) continue; d += (d ? "L" : "M") + xa(x).toFixed(1) + "," + yu(Math.min(potential(x), 6)).toFixed(1); }
  svg("path", { d, fill: "none", stroke: "var(--ml-fg)", "stroke-width": 2.4 }, plot);
  d = "";
  for (let i = 0; i < NG; i += 2) { const x = E.x[i]; if (Math.abs(x) > XA) continue; d += (d ? "L" : "M") + xa(x).toFixed(1) + "," + ys(E.psi[i]).toFixed(1); }
  svg("path", { d, fill: "none", stroke: "var(--ml-fg)", "stroke-width": 2.4 }, plot);
  const steps = svg("path", { fill: "none", stroke: "var(--ml-teal)", "stroke-width": 3.2 }, plot);
  svg("text", { x: xa(0), y: PT + 6, "font-size": 17, "font-weight": 600, "text-anchor": "middle" }, plot).textContent = "potential and state boundaries";
  svg("text", { x: xa(0.15), y: PG + 18, "font-size": 17, "font-weight": 600, "text-anchor": "start" }, plot).textContent = "slow function: exact,";
  svg("text", { x: xa(0.15), y: PG + 40, "font-size": 17, "font-weight": 600, "text-anchor": "start", style: "fill: var(--ml-teal)" }, plot).textContent = "model (steps)";

  // right: the slowest relaxation time against the lag time
  const l0 = Math.log(0.015), l1 = Math.log(5.5);
  const xb = (tau) => B0 + (Math.log(tau) - l0) / (l1 - l0) * (B1 - B0), yb = (t) => PB - t / TMAX * (PB - PT);
  svg("line", { x1: B0, x2: B1, y1: PB, y2: PB, stroke: "var(--ml-muted)" }, plot);
  svg("line", { x1: B0, x2: B0, y1: PT, y2: PB, stroke: "var(--ml-muted)" }, plot);
  for (const v of [0.02, 0.1, 0.5, 2]) {
    svg("line", { x1: xb(v), x2: xb(v), y1: PB, y2: PB + 6, stroke: "var(--ml-muted)" }, plot);
    svg("text", { x: xb(v), y: PB + 25, "font-size": 18, "text-anchor": "middle", style: muted }, plot).textContent = String(v);
  }
  for (let t = 0; t <= TMAX; t += 5) {
    svg("line", { x1: B0 - 6, x2: B0, y1: yb(t), y2: yb(t), stroke: "var(--ml-muted)" }, plot);
    svg("text", { x: B0 - 10, y: yb(t) + 6, "font-size": 18, "text-anchor": "end", style: muted }, plot).textContent = String(t);
  }
  svg("text", { x: (B0 + B1) / 2, y: H - 6, "font-size": 18, "text-anchor": "middle", style: muted }, plot).textContent = "lag time";
  svg("text", { x: B0 - 50, y: (PT + PB) / 2, "font-size": 18, "text-anchor": "middle", style: muted,
    transform: `rotate(-90 ${B0 - 50} ${(PT + PB) / 2})` }, plot).textContent = "slowest relaxation time";
  svg("line", { x1: B0, x2: B1, y1: yb(E.time), y2: yb(E.time), stroke: "var(--ml-fg)", "stroke-width": 2, "stroke-dasharray": "7 5" }, plot);
  svg("text", { x: B1 - 4, y: yb(E.time) - 9, "font-size": 17, "font-weight": 600, "text-anchor": "end" }, plot).textContent = "exact";
  const curve = svg("path", { fill: "none", stroke: "var(--ml-teal)", "stroke-width": 2.6 }, plot);
  const gDots = svg("g", {}, plot);

  const status = html("div", "ml-status", root);
  if (get("note", true) === false) status.style.display = "none";

  function draw() {
    sN.v.textContent = String(n); sL.v.textContent = String(LAGS[li] * FRAME);
    const models = LAGS.map((lag) => msm(data, n, lag)), M = models[li];

    gBounds.textContent = "";
    const edge = (k) => XLO + (XHI - XLO) * k / n;
    for (let k = 1; k < n; k++) svg("line", { x1: xa(edge(k)), x2: xa(edge(k)), y1: PT + 14, y2: PM + 4, stroke: "var(--ml-orange)", "stroke-width": 1.6 }, gBounds);
    let p = "";
    for (let k = 0; k < n; k++) {
      if (!isFinite(M.psi[k])) continue;
      const a = k === 0 ? -XA : edge(k), b = k === n - 1 ? XA : edge(k + 1), y = ys(clamp(M.psi[k], -2.2, 2.2)).toFixed(1);
      p += `M${xa(a).toFixed(1)},${y}L${xa(b).toFixed(1)},${y}`;
    }
    steps.setAttribute("d", p);

    let c = ""; gDots.textContent = "";
    models.forEach((m, i) => {
      if (!isFinite(m.time)) return;
      const x = xb(LAGS[i] * FRAME).toFixed(1), y = yb(Math.min(m.time, TMAX)).toFixed(1);
      c += (c ? "L" : "M") + x + "," + y;
      svg("circle", { cx: x, cy: y, r: i === li ? 9 : 5.5, fill: i === li ? "var(--ml-red)" : "var(--ml-teal)" }, gDots);
    });
    curve.setAttribute("d", c);

    status.textContent = isFinite(M.time)
      ? `With ${n} states and a lag time of ${LAGS[li] * FRAME} the slowest relaxation time of the model is ${M.time.toFixed(1)}, which is ${100 * M.time / E.time < 1 ? "less than 1" : (100 * M.time / E.time).toFixed(0)}% of the exact ${E.time.toFixed(1)}.`
      : `With ${n} states and a lag time of ${LAGS[li] * FRAME} the model has no slow process.`;
  }

  const html0 = typeof document !== "undefined" ? document.documentElement : null;
  const syncDark = () => {
    const dark = !!html0 && html0.classList.contains("dark");
    if (dark !== root.classList.contains("ml-dark")) root.classList.toggle("ml-dark", dark);
  };
  const obs = html0 && typeof MutationObserver !== "undefined" ? new MutationObserver(syncDark) : null;
  if (obs) obs.observe(html0, { attributes: true, attributeFilter: ["class"] });

  syncDark();
  draw();
  return () => { if (obs) obs.disconnect(); };
}

export default { render };
export { potential, exactSlow, simulate, msm, LAGS, FRAME };
