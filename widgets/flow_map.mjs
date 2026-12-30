// A normalizing flow with one step, trained by hand: the map from Gaussian noise to a double well.
//
// The target is the Boltzmann distribution of U(x) = (x^2 - 1)^2 + 0.06 x at k_BT = 0.1, with 76% of the
// probability in the left well and 24% in the right one. The generator draws noise z from the standard normal
// density N(z) and maps it to x = g(z) = a + b z + c tanh((z - d) / 0.04): a shift a, a slope b that sets the
// width of the peaks, and a smooth step of height 2c at the position d. Its density follows from the change of
// variables, q(x) = N(z) / g'(z).
// Three numbers judge the generator, all from sums over a grid of noise values:
//   the fraction of the samples in the right well, x > 0;
//   the excess free energy F[q] - F = k_BT <ln q - ln p>_q, the relative entropy D(q || p) in units of k_BT;
//   the effective sample size N_eff / N = <w>^2 / <w^2> with the weights w = p / q, summed over |z| < 4.5,
//   the range of noise that a sample of 200 000 covers.
// Main panel: the map, teal where the noise lands in the left well and orange where it lands in the right one.
// Below it: the noise density with the same colors. Right: the generated density q(x) against the target (gray),
// on the same x axis as the map.
//
// anywidget shape, export default { render({ model, el }) }, reading only model.get. No dependencies.
// Model keys, optional: fontSize (CSS size), shift (a, -1.5 to 1.5, default 0), width (b, 0.04 to 0.4, default 0.3),
// step (c, 0 to 1.5, default 0.6), position (d, -2 to 2, default 0), note (false hides the caption).

const TEAL = "#107895", CARDINAL = "#C8102E", ORANGE = "#e07b00";
const SVGNS = "http://www.w3.org/2000/svg";
const KBT = 0.1, TILT = 0.06, SHARP = 0.04, ZMAX = 6, NZ = 6001, ZSAMPLE = 4.5;

const potential = (x) => (x * x - 1) ** 2 + TILT * x;
const normal = (z) => Math.exp(-z * z / 2) / Math.sqrt(2 * Math.PI);

// partition function and population of the right well by the trapezoid rule
function target() {
  const n = 4001, lo = -2.5, hi = 2.5, h = (hi - lo) / (n - 1);
  let Z = 0, right = 0;
  for (let i = 0; i < n; i++) {
    const x = lo + i * h, w = (i === 0 || i === n - 1 ? 0.5 : 1) * Math.exp(-potential(x) / KBT) * h;
    Z += w; if (x > 0) right += w;
  }
  return { Z, lnZ: Math.log(Z), right: right / Z };
}

// the map and its slope at one noise value
function flow(z, a, b, c, d) {
  const t = Math.tanh((z - d) / SHARP);
  return { x: a + b * z + c * t, slope: b + c / SHARP * (1 - t * t) };
}

// right-well fraction, fraction on the barrier, excess free energy (in k_BT) and effective sample size of the flow
function judge(a, b, c, d) {
  const T = target.cache || (target.cache = target()), h = 2 * ZMAX / (NZ - 1);
  let norm = 0, right = 0, barrier = 0, excess = 0, s0 = 0, s1 = 0, s2 = 0;
  for (let i = 0; i < NZ; i++) {
    const z = -ZMAX + i * h, pz = normal(z) * h, f = flow(z, a, b, c, d);
    const lnw = -potential(f.x) / KBT - T.lnZ + Math.log(f.slope) + z * z / 2 + 0.5 * Math.log(2 * Math.PI);   // ln(p / q)
    norm += pz; excess -= pz * lnw;
    if (f.x > 0) right += pz;
    if (Math.abs(f.x) < 0.5) barrier += pz;
    if (Math.abs(z) <= ZSAMPLE) { const w = Math.exp(lnw); s0 += pz; s1 += pz * w; s2 += pz * w * w; }
  }
  return { right: right / norm, barrier: barrier / norm, excess: excess / norm, ess: s1 * s1 / (s0 * s2), meanWeight: s1 / s0 };
}

const W = 1000, H = 436, PT = 22, PM = 292, NT = 312, NB = 384;
const A0 = 82, A1 = 560, B0 = 612, B1 = 985;
const ZA = 3.5, XR = 1.8, DMAX = 5;

const CSS = `
.fm-root { --fm-fg: #212529; --fm-muted: #6c757d; --fm-border: #ced4da; --fm-card: #ffffff;
  --fm-teal: ${TEAL}; --fm-orange: ${ORANGE}; --fm-red: ${CARDINAL};
  color: var(--fm-fg); background: var(--fm-card); border: 1px solid var(--fm-border); border-radius: 10px;
  padding: 0.7em 0.9em; text-align: left; line-height: 1.4; letter-spacing: normal; font-family: inherit;
  box-sizing: border-box; max-width: 100%; margin: 0.6em 0 1.2em; }
.fm-root.fm-dark { --fm-fg: #e9ecef; --fm-muted: #adb5bd; --fm-border: #495057; --fm-card: #1e2125;
  --fm-teal: #45a9c6; --fm-orange: #f59f3a; --fm-red: #f05d6f; }
.fm-controls { display: flex; flex-wrap: wrap; align-items: center; gap: 0.3em 0.8em; margin: 0 0 0.4em; font-size: 0.9em; }
.fm-slider { display: flex; align-items: center; gap: 0.3em; }
.fm-slider input { width: 3.4em; accent-color: ${TEAL}; margin: 0; }
.fm-slider .fm-val { min-width: 2.5em; font-variant-numeric: tabular-nums; }
.fm-plot { display: block; width: 100%; height: auto; }
.fm-plot text { font-family: inherit; fill: var(--fm-fg); }
.fm-status { font-weight: 600; margin: 0.2em 0 0; min-height: 2.9em; font-variant-numeric: tabular-nums; }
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
  const root = html("div", "fm-root", el);
  root.setAttribute("data-prevent-swipe", "");
  root.style.fontSize = get("fontSize", "15px");

  const T = target.cache || (target.cache = target());
  let a = clamp(+get("shift", 0), -1.5, 1.5), b = clamp(+get("width", 0.3), 0.04, 0.4);
  let c = clamp(+get("step", 0.6), 0, 1.5), d = clamp(+get("position", 0), -2, 2);

  const controls = html("div", "fm-controls", root);
  const slider = (label, min, max, step, value, fn) => {
    const wrap = html("label", "fm-slider", controls);
    html("span", null, wrap).textContent = label;
    const s = html("input", null, wrap); s.type = "range"; s.min = min; s.max = max; s.step = step; s.value = value;
    const v = html("span", "fm-val", wrap);
    s.addEventListener("input", () => { fn(+s.value); draw(); });
    return { s, v };
  };
  const sA = slider("shift", -1.5, 1.5, 0.02, a, (v) => { a = v; });
  const sB = slider("width", 0.04, 0.4, 0.01, b, (v) => { b = v; });
  const sC = slider("step", 0, 1.5, 0.02, c, (v) => { c = v; });
  const sD = slider("position", -2, 2, 0.05, d, (v) => { d = v; });

  const plot = svg("svg", { viewBox: `0 0 ${W} ${H}`, class: "fm-plot", role: "img",
    "aria-label": "The map from noise to position, the noise density below it, and the generated density against the target beside it" }, root);
  const muted = "fill: var(--fm-muted)";

  const xz = (z) => A0 + (z + ZA) / (2 * ZA) * (A1 - A0);
  const yx = (x) => PM - (x + XR) / (2 * XR) * (PM - PT);
  const yn = (p) => NB - p / 0.42 * (NB - NT);
  const xd = (q) => B0 + q / DMAX * (B1 - B0);

  // axes of the map and of the noise strip
  svg("line", { x1: A0, x2: A0, y1: PT, y2: PM, stroke: "var(--fm-muted)" }, plot);
  svg("line", { x1: A0, x2: A1, y1: PM, y2: PM, stroke: "var(--fm-muted)" }, plot);
  svg("line", { x1: A0, x2: A1, y1: NB, y2: NB, stroke: "var(--fm-muted)" }, plot);
  for (const v of [-1, 0, 1]) {
    svg("line", { x1: A0 - 6, x2: A0, y1: yx(v), y2: yx(v), stroke: "var(--fm-muted)" }, plot);
    svg("text", { x: A0 - 10, y: yx(v) + 6, "font-size": 18, "text-anchor": "end", style: muted }, plot).textContent = fm(v, 0);
  }
  for (const v of [-3, -2, -1, 0, 1, 2, 3]) {
    svg("line", { x1: xz(v), x2: xz(v), y1: NB, y2: NB + 6, stroke: "var(--fm-muted)" }, plot);
    svg("text", { x: xz(v), y: NB + 25, "font-size": 18, "text-anchor": "middle", style: muted }, plot).textContent = fm(v, 0);
  }
  svg("text", { x: (A0 + A1) / 2, y: H - 4, "font-size": 18, "text-anchor": "middle", style: muted }, plot).textContent = "noise z";
  svg("text", { x: A0 - 52, y: (PT + PM) / 2, "font-size": 18, "text-anchor": "middle", style: muted,
    transform: `rotate(-90 ${A0 - 52} ${(PT + PM) / 2})` }, plot).textContent = "x = g(z)";
  svg("line", { x1: A0, x2: B1, y1: yx(0), y2: yx(0), stroke: "var(--fm-muted)", "stroke-dasharray": "3 5" }, plot);

  // axes of the density panel, and the target
  svg("line", { x1: B0, x2: B0, y1: PT, y2: PM, stroke: "var(--fm-muted)" }, plot);
  svg("line", { x1: B0, x2: B1, y1: PM, y2: PM, stroke: "var(--fm-muted)" }, plot);
  for (const v of [0, 2, 4]) {
    svg("line", { x1: xd(v), x2: xd(v), y1: PM, y2: PM + 6, stroke: "var(--fm-muted)" }, plot);
    svg("text", { x: xd(v), y: PM + 25, "font-size": 18, "text-anchor": "middle", style: muted }, plot).textContent = String(v);
  }
  svg("text", { x: (B0 + B1) / 2, y: PM + 50, "font-size": 18, "text-anchor": "middle", style: muted }, plot).textContent = "density of x";
  let p = `M${B0},${yx(-XR).toFixed(1)}`;
  for (let i = 0; i <= 720; i++) {
    const x = -XR + 2 * XR * i / 720;
    p += `L${xd(Math.exp(-potential(x) / KBT) / T.Z).toFixed(1)},${yx(x).toFixed(1)}`;
  }
  svg("path", { d: p + `L${B0},${yx(XR).toFixed(1)}Z`, fill: "var(--fm-muted)", "fill-opacity": 0.4, stroke: "none" }, plot);
  svg("rect", { x: B0 + 30, y: NB - 34, width: 26, height: 14, fill: "var(--fm-muted)", "fill-opacity": 0.4 }, plot);
  svg("text", { x: B0 + 64, y: NB - 21, "font-size": 17, "font-weight": 600 }, plot).textContent = "target";
  svg("line", { x1: B0 + 30, x2: B0 + 43, y1: NB, y2: NB, stroke: "var(--fm-teal)", "stroke-width": 3 }, plot);
  svg("line", { x1: B0 + 43, x2: B0 + 56, y1: NB, y2: NB, stroke: "var(--fm-orange)", "stroke-width": 3 }, plot);
  svg("text", { x: B0 + 64, y: NB + 6, "font-size": 17, "font-weight": 600 }, plot).textContent = "generator";

  const noiseL = svg("path", { fill: "var(--fm-teal)", "fill-opacity": 0.45, stroke: "none" }, plot);
  const noiseR = svg("path", { fill: "var(--fm-orange)", "fill-opacity": 0.55, stroke: "none" }, plot);
  const mapL = svg("path", { fill: "none", stroke: "var(--fm-teal)", "stroke-width": 3 }, plot);
  const mapR = svg("path", { fill: "none", stroke: "var(--fm-orange)", "stroke-width": 3 }, plot);
  const densL = svg("path", { fill: "none", stroke: "var(--fm-teal)", "stroke-width": 2.6 }, plot);
  const densR = svg("path", { fill: "none", stroke: "var(--fm-orange)", "stroke-width": 2.6 }, plot);

  const status = html("div", "fm-status", root);
  if (get("note", true) === false) status.style.display = "none";

  function draw() {
    sA.v.textContent = fm(a); sB.v.textContent = fm(b); sC.v.textContent = fm(c); sD.v.textContent = fm(d);

    // the map and the noise, split where the map crosses the top of the barrier
    const n = 1400, h = 2 * ZA / n;
    let mL = "", mR = "", nL = "", nR = "", zCross = null;
    for (let i = 0; i <= n; i++) {
      const z = -ZA + i * h, f = flow(z, a, b, c, d), left = f.x <= 0;
      if (!left && zCross === null) zCross = z;
      const X = xz(z).toFixed(1), Y = yx(clamp(f.x, -XR, XR)).toFixed(1), N = yn(normal(z)).toFixed(1);
      if (left) { mL += (mL ? "L" : "M") + X + "," + Y; nL += (nL ? "L" : `M${X},${NB}L`) + X + "," + N; }
      else { mR += (mR ? "L" : "M") + X + "," + Y; nR += (nR ? "L" : `M${X},${NB}L`) + X + "," + N; }
    }
    const zc = zCross === null ? ZA : zCross;
    mapL.setAttribute("d", mL); mapR.setAttribute("d", mR);
    noiseL.setAttribute("d", nL ? nL + `L${xz(Math.min(zc, ZA)).toFixed(1)},${NB}Z` : "");
    noiseR.setAttribute("d", nR ? nR + `L${A1},${NB}Z` : "");

    // the generated density along the x axis of the map, from the change of variables
    let qL = "", qR = "";
    const m = 6000, hz = 2 * ZMAX / m;
    for (let i = 0; i <= m; i++) {
      const z = -ZMAX + i * hz, f = flow(z, a, b, c, d);
      if (Math.abs(f.x) > XR) continue;
      const pt = xd(Math.min(normal(z) / f.slope, DMAX)).toFixed(1) + "," + yx(f.x).toFixed(1);
      if (f.x <= 0) qL += (qL ? "L" : "M") + pt; else qR += (qR ? "L" : "M") + pt;
    }
    densL.setAttribute("d", qL); densR.setAttribute("d", qR);

    const J = judge(a, b, c, d), pct = (v) => (v > 0 && v < 0.01 ? "less than 1%" : (100 * v).toFixed(0) + "%");
    status.innerHTML = `The generator puts ${pct(J.right)} of its samples in the right well (target ${(100 * T.right).toFixed(0)}%), ` +
      `its free energy is ${J.excess.toFixed(J.excess < 10 ? 2 : 0)} k<sub>B</sub>T above the exact one, and ${pct(J.ess)} of its samples count after reweighting.`;
  }

  const html0 = typeof document !== "undefined" ? document.documentElement : null;
  const syncDark = () => {
    const dark = !!html0 && html0.classList.contains("dark");
    if (dark !== root.classList.contains("fm-dark")) root.classList.toggle("fm-dark", dark);
  };
  const obs = html0 && typeof MutationObserver !== "undefined" ? new MutationObserver(syncDark) : null;
  if (obs) obs.observe(html0, { attributes: true, attributeFilter: ["class"] });

  syncDark();
  draw();
  return () => { if (obs) obs.disconnect(); };
}

export default { render };
export { potential, target, flow, judge };
