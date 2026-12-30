// Coarse-graining a channel: the potential of mean force and force matching.
//
// A particle moves in the plane with the energy
//   u(x, y) = (x^2 - 1)^2 + k(x) y^2 / 2,   k(x) = k0 exp(-2 a x),   exp(2 a) = width ratio
// so the two wells at x = -1 and x = +1 have the same energy and the channel is wider on the right.
// The coordinate y is removed. The potential of mean force of x is
//   W(x) = (x^2 - 1)^2 - a kT x + const
// and the force along x in one configuration is
//   f = -4 x (x^2 - 1) + a k(x) y^2,   with the mean -dW/dx and the variance 2 (a kT)^2 at fixed x.
// Force matching fits a force that is piecewise linear between 19 knots to the forces of n configurations by least
// squares, and integrates it. Knots without configurations are left out: where no configuration is near the barrier
// the fit comes in two pieces, and the forces do not determine their relative height.
// Left: the channel (regions with u < 1 and u < 0.3) and the configurations. Right: the bare double well, the exact
// potential of mean force and the force-matched potential.
//
// anywidget shape, export default { render({ model, el }) }, reading only model.get. No dependencies.
// Model keys, optional: fontSize (CSS size), kT (0.1 to 1, default 0.3), ratio (width ratio, 1 to 8, default 4),
// n (number of configurations N, the nearest of 100, 200, 500, ..., 20000, default 2000), note (false hides the caption).

const TEAL = "#107895", CARDINAL = "#C8102E", ORANGE = "#e07b00";
const SVGNS = "http://www.w3.org/2000/svg";
const NS = [100, 200, 500, 1000, 2000, 5000, 10000, 20000], NMAX = 20000, K0 = 20, NG = 1401, XLO = -2.2, XHI = 2.2, NK = 19, KLO = -1.8, KHI = 1.8;

// seeded uniform and standard normal numbers
function randoms(count, seed) {
  let a = seed >>> 0;
  const uni = () => { a = (a + 0x6D2B79F5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  const u = new Float64Array(count), z = new Float64Array(count);
  for (let i = 0; i < count; i++) {
    u[i] = uni();
    z[i] = Math.sqrt(-2 * Math.log(uni() + 1e-300)) * Math.cos(2 * Math.PI * uni());
  }
  return { u, z };
}
const u0 = (x) => (x * x - 1) ** 2;
const stiff = (x, a) => K0 * Math.exp(-2 * a * x);

// exact potential of mean force on a grid, with its minimum at zero, and the cumulative distribution of x
function pmf(kT, ratio) {
  const a = 0.5 * Math.log(ratio);
  const x = new Float64Array(NG), W = new Float64Array(NG), cdf = new Float64Array(NG);
  let wmin = Infinity;
  for (let i = 0; i < NG; i++) { x[i] = XLO + (XHI - XLO) * i / (NG - 1); W[i] = u0(x[i]) - a * kT * x[i]; if (W[i] < wmin) wmin = W[i]; }
  let s = 0, right = 0, left = Infinity, rmin = Infinity;
  for (let i = 0; i < NG; i++) {
    W[i] -= wmin; const p = Math.exp(-W[i] / kT); s += p; cdf[i] = s;
    if (x[i] > 0) { right += p; if (W[i] < rmin) rmin = W[i]; } else if (W[i] < left) left = W[i];
  }
  for (let i = 0; i < NG; i++) cdf[i] /= s;
  return { a, x, W, cdf, right: right / s, tilt: left - rmin };
}
// n configurations (x, y) from the Boltzmann distribution, from stored uniform and normal numbers
function sampleChannel(P, kT, n, rnd) {
  const xs = new Float64Array(n), ys = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    let lo = 0, hi = NG - 1; const u = rnd.u[i];
    while (hi - lo > 1) { const m = (lo + hi) >> 1; if (P.cdf[m] < u) lo = m; else hi = m; }
    const c0 = P.cdf[lo], c1 = P.cdf[hi], t = c1 > c0 ? (u - c0) / (c1 - c0) : 0;
    xs[i] = P.x[lo] + Math.max(0, Math.min(1, t)) * (P.x[hi] - P.x[lo]);
    ys[i] = Math.sqrt(kT / stiff(xs[i], P.a)) * rnd.z[i];
  }
  return { xs, ys };
}
// least-squares fit of a piecewise linear force to the forces of the configurations; returns the knots, the fitted
// potential on each knot (aligned with the exact one, piece by piece), which knots have data, and the largest error
function forceMatch(P, kT, S) {
  const n = S.xs.length, dk = (KHI - KLO) / (NK - 1);
  const A = Array.from({ length: NK }, () => new Float64Array(NK)), b = new Float64Array(NK), wt = new Float64Array(NK);
  for (let i = 0; i < n; i++) {
    const x = S.xs[i]; if (x <= KLO || x >= KHI) continue;
    const f = -4 * x * (x * x - 1) + P.a * stiff(x, P.a) * S.ys[i] ** 2;
    const k = Math.min(NK - 2, Math.floor((x - KLO) / dk)), t = (x - KLO) / dk - k;
    A[k][k] += (1 - t) * (1 - t); A[k][k + 1] += t * (1 - t); A[k + 1][k] += t * (1 - t); A[k + 1][k + 1] += t * t;
    b[k] += (1 - t) * f; b[k + 1] += t * f; wt[k] += 1 - t; wt[k + 1] += t;
  }
  const M = A.map((row, k) => { const r = Array.from(row); r[k] += 1e-6; r.push(b[k]); return r; });
  for (let c = 0; c < NK; c++) {                                       // Gaussian elimination with pivoting
    let p = c; for (let r = c + 1; r < NK; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
    [M[c], M[p]] = [M[p], M[c]];
    for (let r = c + 1; r < NK; r++) { const g = M[r][c] / M[c][c]; for (let j = c; j <= NK; j++) M[r][j] -= g * M[c][j]; }
  }
  const theta = new Float64Array(NK);
  for (let c = NK - 1; c >= 0; c--) { let s = M[c][NK]; for (let j = c + 1; j < NK; j++) s -= M[c][j] * theta[j]; theta[c] = s / M[c][c]; }
  const knots = new Float64Array(NK), U = new Float64Array(NK), used = [], exact = new Float64Array(NK);
  for (let k = 0; k < NK; k++) {
    knots[k] = KLO + k * dk; used.push(wt[k] >= 3);
    exact[k] = P.W[Math.round((knots[k] - XLO) / (XHI - XLO) * (NG - 1))];
  }
  let pieces = 0, worst = 0, k = 0;
  while (k < NK) {
    if (!used[k]) { k++; continue; }
    let e = k; U[k] = 0;
    while (e + 1 < NK && used[e + 1]) { U[e + 1] = U[e] - 0.5 * (theta[e] + theta[e + 1]) * dk; e++; }
    let shift = 0; for (let j = k; j <= e; j++) shift += exact[j] - U[j];
    shift /= e - k + 1;
    for (let j = k; j <= e; j++) { U[j] += shift; worst = Math.max(worst, Math.abs(U[j] - exact[j])); }
    pieces++; k = e + 1;
  }
  return { knots, U, used, pieces, worst, theta };
}

const W = 1000, H = 400, PT = 24, PB = 338;
const A0 = 58, A1 = 470, B0 = 575, B1 = 985;
const XA = 1.9, YA = 1.0, XB = 1.8, EMAX = 2.0;

const CSS = `
.cg-root { --cg-fg: #212529; --cg-muted: #6c757d; --cg-border: #ced4da; --cg-btn: #f8f9fa; --cg-card: #ffffff;
  --cg-teal: ${TEAL}; --cg-orange: ${ORANGE}; --cg-red: ${CARDINAL};
  color: var(--cg-fg); background: var(--cg-card); border: 1px solid var(--cg-border); border-radius: 10px;
  padding: 0.7em 1em; text-align: left; line-height: 1.4; letter-spacing: normal; font-family: inherit;
  box-sizing: border-box; max-width: 100%; margin: 0.6em 0 1.2em; }
.cg-root.cg-dark { --cg-fg: #e9ecef; --cg-muted: #adb5bd; --cg-border: #495057; --cg-btn: #2b3035; --cg-card: #1e2125;
  --cg-teal: #45a9c6; --cg-orange: #f59f3a; --cg-red: #f05d6f; }
.cg-controls { display: flex; flex-wrap: wrap; align-items: center; gap: 0.4em 0.9em; margin: 0 0 0.4em; }
.cg-btn { font: inherit; color: var(--cg-fg); background: var(--cg-btn); border: 1px solid var(--cg-border);
  border-radius: 999px; padding: 0.12em 0.75em; cursor: pointer; line-height: 1.5; margin: 0; }
.cg-btn:hover { border-color: ${TEAL}; }
.cg-slider { display: flex; align-items: center; gap: 0.4em; }
.cg-slider input { width: 4.4em; accent-color: ${TEAL}; }
.cg-slider .cg-val { min-width: 2em; font-variant-numeric: tabular-nums; }
.cg-plot { display: block; width: 100%; height: auto; }
.cg-plot text { font-family: inherit; fill: var(--cg-fg); }
.cg-status { font-weight: 600; margin: 0.2em 0 0; min-height: 2.9em; font-variant-numeric: tabular-nums; }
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
  const root = html("div", "cg-root", el);
  root.setAttribute("data-prevent-swipe", "");
  root.style.fontSize = get("fontSize", "15px");

  let kT = clamp(+get("kT", 0.3), 0.1, 1);
  let ratio = clamp(+get("ratio", 4), 1, 8);
  const n0 = clamp(+get("n", 2000), 100, NMAX);
  let ni = NS.reduce((best, v, i) => (Math.abs(Math.log(v / n0)) < Math.abs(Math.log(NS[best] / n0)) ? i : best), 0);
  let seed = 7;
  let rnd = randoms(NMAX, seed);

  const controls = html("div", "cg-controls", root);
  const slider = (label, min, max, step, value, fn) => {
    const wrap = html("label", "cg-slider", controls);
    html("span", null, wrap).innerHTML = label;
    const s = html("input", null, wrap); s.type = "range"; s.min = min; s.max = max; s.step = step; s.value = value;
    const v = html("span", "cg-val", wrap);
    s.addEventListener("input", () => { fn(+s.value); draw(); });
    return { s, v };
  };
  const sT = slider("k<sub>B</sub>T", 0.1, 1, 0.01, kT, (v) => { kT = v; });
  const sR = slider("width ratio", 1, 8, 0.1, ratio, (v) => { ratio = v; });
  const sN = slider("N", 0, NS.length - 1, 1, ni, (v) => { ni = v; });
  const again = html("button", "cg-btn", controls, "new sample"); again.type = "button";
  again.addEventListener("click", () => { again.blur(); seed += 1; rnd = randoms(NMAX, seed); draw(); });

  const plot = svg("svg", { viewBox: `0 0 ${W} ${H}`, class: "cg-plot", role: "img",
    "aria-label": "Configurations in a channel that widens to the right, and the potential of mean force along the channel" }, root);
  const id = "cg-" + Math.random().toString(36).slice(2, 8);
  const defs = svg("defs", {}, plot);
  svg("rect", { x: A0, y: PT, width: A1 - A0, height: PB - PT }, svg("clipPath", { id: id + "a" }, defs));
  svg("rect", { x: B0, y: PT, width: B1 - B0, height: PB - PT }, svg("clipPath", { id: id + "b" }, defs));
  const muted = "fill: var(--cg-muted)";

  // left: the channel in the plane
  const xa = (x) => A0 + (x + XA) / (2 * XA) * (A1 - A0), ya = (y) => (PT + PB) / 2 - y / YA * (PB - PT) / 2;
  svg("rect", { x: A0, y: PT, width: A1 - A0, height: PB - PT, fill: "none", stroke: "var(--cg-muted)" }, plot);
  for (let v = -1; v <= 1; v += 1) {
    svg("line", { x1: xa(v), x2: xa(v), y1: PB, y2: PB + 6, stroke: "var(--cg-muted)" }, plot);
    svg("text", { x: xa(v), y: PB + 25, "font-size": 18, "text-anchor": "middle", style: muted }, plot).textContent = fm(v, 0);
  }
  svg("text", { x: (A0 + A1) / 2, y: H - 6, "font-size": 18, "text-anchor": "middle", style: muted }, plot).textContent = "x, kept";
  svg("text", { x: A0 - 30, y: (PT + PB) / 2, "font-size": 18, "text-anchor": "middle", style: muted,
    transform: `rotate(-90 ${A0 - 30} ${(PT + PB) / 2})` }, plot).textContent = "y, removed";
  const gA = svg("g", { "clip-path": `url(#${id}a)` }, plot);
  const region1 = svg("path", { fill: "var(--cg-teal)", "fill-opacity": 0.16, stroke: "none" }, gA);
  const region2 = svg("path", { fill: "var(--cg-teal)", "fill-opacity": 0.24, stroke: "none" }, gA);
  const pts = svg("path", { fill: "none", stroke: "var(--cg-red)", "stroke-width": 3.2, "stroke-linecap": "round", "stroke-opacity": 0.8 }, gA);

  // right: potentials along the channel
  const xb = (x) => B0 + (x + XB) / (2 * XB) * (B1 - B0), yb = (e) => PB - e / EMAX * (PB - PT);
  svg("line", { x1: B0, x2: B1, y1: PB, y2: PB, stroke: "var(--cg-muted)" }, plot);
  svg("line", { x1: B0, x2: B0, y1: PT, y2: PB, stroke: "var(--cg-muted)" }, plot);
  for (let v = -1; v <= 1; v += 1) {
    svg("line", { x1: xb(v), x2: xb(v), y1: PB, y2: PB + 6, stroke: "var(--cg-muted)" }, plot);
    svg("text", { x: xb(v), y: PB + 25, "font-size": 18, "text-anchor": "middle", style: muted }, plot).textContent = fm(v, 0);
  }
  for (let e = 0; e <= EMAX; e += 0.5) {
    svg("line", { x1: B0 - 6, x2: B0, y1: yb(e), y2: yb(e), stroke: "var(--cg-muted)" }, plot);
    svg("text", { x: B0 - 10, y: yb(e) + 6, "font-size": 18, "text-anchor": "end", style: muted }, plot).textContent = e.toFixed(1);
  }
  svg("text", { x: (B0 + B1) / 2, y: H - 6, "font-size": 18, "text-anchor": "middle", style: muted }, plot).textContent = "x";
  svg("text", { x: B0 - 52, y: (PT + PB) / 2, "font-size": 18, "text-anchor": "middle", style: muted,
    transform: `rotate(-90 ${B0 - 52} ${(PT + PB) / 2})` }, plot).textContent = "potential";
  const gB = svg("g", { "clip-path": `url(#${id}b)` }, plot);
  const bare = svg("path", { fill: "none", stroke: "var(--cg-orange)", "stroke-width": 2.4, "stroke-dasharray": "7 5" }, gB);
  const exact = svg("path", { fill: "none", stroke: "var(--cg-fg)", "stroke-width": 2.6 }, gB);
  const gDots = svg("g", {}, gB);
  const leg = (y, color, text) => svg("text", { x: (B0 + B1) / 2, y, "font-size": 17, "font-weight": 600, "text-anchor": "middle",
    style: `fill: ${color}` }, plot).textContent = text;
  leg(PT + 14, "var(--cg-orange)", "bare energy (dashed)");
  leg(PT + 36, "var(--cg-fg)", "potential of mean force");
  leg(PT + 58, "var(--cg-teal)", "force matching (dots)");

  const status = html("div", "cg-status", root);
  if (get("note", true) === false) status.style.display = "none";

  function draw() {
    const n = NS[ni];
    sT.v.textContent = kT.toFixed(2); sR.v.textContent = ratio.toFixed(1); sN.v.textContent = n.toLocaleString("en-US");
    const P = pmf(kT, ratio), S = sampleChannel(P, kT, n, rnd), fit = forceMatch(P, kT, S);

    // regions of the plane with an energy below 1 and below 0.3
    const region = (level) => {
      let d = "", open = false; const up = [], steps = 400;
      const flush = () => { if (!up.length) return;
        d += "M" + up.map((p) => `${xa(p[0]).toFixed(1)},${ya(p[1]).toFixed(1)}`).join("L");
        for (let i = up.length - 1; i >= 0; i--) d += `L${xa(up[i][0]).toFixed(1)},${ya(-up[i][1]).toFixed(1)}`;
        d += "Z"; up.length = 0; };
      for (let i = 0; i <= steps; i++) {
        const x = -XA + 2 * XA * i / steps, room = level - u0(x);
        if (room > 0) { up.push([x, Math.sqrt(2 * room / stiff(x, P.a))]); open = true; } else if (open) { flush(); open = false; }
      }
      flush(); return d;
    };
    region1.setAttribute("d", region(1)); region2.setAttribute("d", region(0.3));
    let p = "";
    for (let i = 0; i < Math.min(n, 700); i++) p += `M${xa(S.xs[i]).toFixed(1)},${ya(S.ys[i]).toFixed(1)}h0`;
    pts.setAttribute("d", p);

    let sb = "", se = "";
    for (let i = 0; i < NG; i += 4) {
      const x = P.x[i]; if (x < -XB || x > XB) continue;
      sb += (sb ? "L" : "M") + xb(x).toFixed(1) + "," + yb(Math.min(u0(x), 3)).toFixed(1);
      se += (se ? "L" : "M") + xb(x).toFixed(1) + "," + yb(Math.min(P.W[i], 3)).toFixed(1);
    }
    bare.setAttribute("d", sb); exact.setAttribute("d", se);
    gDots.textContent = "";
    for (let k = 0; k < NK; k++) {
      if (!fit.used[k]) continue;
      svg("circle", { cx: xb(fit.knots[k]).toFixed(1), cy: yb(fit.U[k]).toFixed(1), r: 6.5, fill: "var(--cg-teal)" }, gDots);
    }

    const wide = ratio > 1.005
      ? `the wide well holds ${(100 * P.right).toFixed(0)}% of the configurations and lies ${fm(P.tilt)} (${fm(P.tilt / kT)} k<sub>B</sub>T) below the narrow one`
      : "the channel has the same width everywhere and the two wells are equally probable";
    const fitText = fit.pieces > 1
      ? "with no configuration near the barrier the forces do not determine the relative height of the two pieces of the fit"
      : `the force-matched potential is within ${fm(fit.worst)} of the exact one`;
    status.innerHTML = `At k<sub>B</sub>T = ${kT.toFixed(2)} ${wide}, and ${fitText}.`;
  }

  const html0 = typeof document !== "undefined" ? document.documentElement : null;
  const syncDark = () => {
    const dark = !!html0 && html0.classList.contains("dark");
    if (dark !== root.classList.contains("cg-dark")) root.classList.toggle("cg-dark", dark);
  };
  const obs = html0 && typeof MutationObserver !== "undefined" ? new MutationObserver(syncDark) : null;
  if (obs) obs.observe(html0, { attributes: true, attributeFilter: ["class"] });

  syncDark();
  draw();
  return () => { if (obs) obs.disconnect(); };
}

export default { render };
export { pmf, sampleChannel, forceMatch, randoms };
