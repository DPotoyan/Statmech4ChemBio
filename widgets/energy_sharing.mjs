// Two systems sharing energy: why the most probable split is the one with equal temperatures.
//
// Two Einstein solids, A with N_A oscillators and B with N_B, share q quanta of size epsilon. A solid with N oscillators
// and q quanta has Omega(N, q) = (q + N - 1)! / (q! (N - 1)!) microstates. Every microstate of the pair is equally
// likely, so the macrostate "A holds q_A" has probability Omega_A(q_A) Omega_B(q - q_A) / Omega_total.
// Left: P(q_A). Right: ln Omega_A, ln Omega_B and their sum against q_A; the sum peaks where the two slopes cancel,
// d ln Omega_A / dE_A = d ln Omega_B / dE_B, which is 1/kT_A = 1/kT_B. Dashed: the equal-temperature split
// q N_A / (N_A + N_B). Red: the live state, moved by random hops of one quantum between two randomly chosen
// oscillators (a move set that visits every microstate equally often).
// Temperatures are shown in units of epsilon / k_B, from 1/T = ln(1 + N/q).
//
// anywidget shape, export default { render({ model, el }) }, reading only model.get. No dependencies.
// Model keys, optional: fontSize (CSS size), NA, NB (oscillators, defaults 30 and 60), q (quanta, default 90),
// status and note (false hides the verdict or the description).

const TEAL = "#107895", CARDINAL = "#C8102E", ORANGE = "#e07b00";
const SVGNS = "http://www.w3.org/2000/svg";

// ln Gamma(x) for x > 0 (Lanczos, g = 7): accurate to about 1e-13
const LG = [0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313, -176.61502916214059,
  12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7];
function lnGamma(x) {
  if (x < 0.5) return Math.log(Math.PI / Math.sin(Math.PI * x)) - lnGamma(1 - x);
  x -= 1;
  let a = LG[0];
  const t = x + 7.5;
  for (let i = 1; i < 9; i++) a += LG[i] / (x + i);
  return 0.5 * Math.log(2 * Math.PI) + (x + 0.5) * Math.log(t) - t + Math.log(a);
}

// ln of the number of microstates of an Einstein solid with N oscillators and q quanta
function lnMultiplicity(N, q) {
  if (q < 0 || N < 1) return -Infinity;
  return lnGamma(q + N) - lnGamma(q + 1) - lnGamma(N);
}

// the same count as an exact integer (a BigInt), for small systems and for tests
function multiplicity(N, q) {
  let w = 1n;
  for (let k = 1; k <= q; k++) w = w * BigInt(N - 1 + k) / BigInt(k);
  return w;
}

// temperature of a solid in units of epsilon / k_B, from 1/T = d ln Omega / dq = ln(1 + N/q)
function temperature(N, q) {
  return q <= 0 ? 0 : 1 / Math.log(1 + N / q);
}

// everything about the sharing of q quanta between solids of NA and NB oscillators
function sharing(NA, NB, q) {
  const lnA = new Float64Array(q + 1), lnB = new Float64Array(q + 1), p = new Float64Array(q + 1);
  let top = -Infinity;
  for (let k = 0; k <= q; k++) {
    lnA[k] = lnMultiplicity(NA, k); lnB[k] = lnMultiplicity(NB, q - k);
    if (lnA[k] + lnB[k] > top) top = lnA[k] + lnB[k];
  }
  let sum = 0, mode = 0;
  for (let k = 0; k <= q; k++) { p[k] = Math.exp(lnA[k] + lnB[k] - top); sum += p[k]; if (p[k] > p[mode]) mode = k; }
  let mean = 0, var_ = 0;
  for (let k = 0; k <= q; k++) { p[k] /= sum; mean += k * p[k]; }
  for (let k = 0; k <= q; k++) var_ += (k - mean) * (k - mean) * p[k];
  return { lnA, lnB, p, mode, mean, sd: Math.sqrt(var_), lnTotal: top + Math.log(sum), equal: q * NA / (NA + NB) };
}

// the live pair: quanta sit on individual oscillators and hop one at a time
function createSolids(NA, NB, q, rand = Math.random) {
  const N = NA + NB, occ = new Int32Array(N);
  const st = { NA, NB, q, occ, qA: 0 };
  st.fill = (side) => {                                              // all the energy in A or in B, spread at random
    occ.fill(0);
    const lo = side === "B" ? NA : 0, n = side === "B" ? NB : NA;
    for (let k = 0; k < q; k++) occ[lo + ((rand() * n) | 0)]++;
    st.qA = side === "B" ? 0 : q;
  };
  st.hops = (n) => {
    for (let it = 0; it < n; it++) {
      const i = (rand() * N) | 0, j = (rand() * N) | 0;
      if (occ[i] === 0) continue;                                    // nothing to move: the state counts again
      occ[i]--; occ[j]++;
      if (i < NA && j >= NA) st.qA--; else if (i >= NA && j < NA) st.qA++;
    }
  };
  st.fill("A");
  return st;
}

const W = 1000, H = 400, PL = 62, PR = 560, PT = 30, PB = 340, QL = 650, QR = 985;

const CSS = `
.es-root { --es-fg: #212529; --es-muted: #6c757d; --es-border: #ced4da; --es-btn: #f8f9fa; --es-card: #ffffff;
  --es-teal: ${TEAL}; --es-orange: ${ORANGE}; --es-red: ${CARDINAL}; --es-on: #e7f1f4; --es-grid: #e9ecef;
  color: var(--es-fg); background: var(--es-card); border: 1px solid var(--es-border); border-radius: 10px;
  padding: 0.7em 1em; text-align: left; line-height: 1.4; letter-spacing: normal; font-family: inherit;
  box-sizing: border-box; max-width: 100%; margin: 0.6em 0 1.2em; }
.es-root.es-dark { --es-fg: #e9ecef; --es-muted: #adb5bd; --es-border: #495057; --es-btn: #2b3035; --es-card: #1e2125;
  --es-teal: #45a9c6; --es-orange: #f59f3a; --es-red: #f05d6f; --es-on: #1f3a44; --es-grid: #343a40; }
.es-controls { display: flex; flex-wrap: wrap; align-items: center; gap: 0.4em 1.2em; margin: 0 0 0.3em; }
.es-btns { display: flex; flex-wrap: wrap; gap: 0.35em; }
.es-btn { font: inherit; color: var(--es-fg); background: var(--es-btn); border: 1px solid var(--es-border);
  border-radius: 999px; padding: 0.12em 0.75em; cursor: pointer; line-height: 1.5; margin: 0; }
.es-btn:hover { border-color: ${TEAL}; }
.es-btn.es-active { border-color: var(--es-teal); background: var(--es-on); font-weight: 600; }
.es-slider { display: flex; align-items: center; gap: 0.5em; }
.es-slider input { width: 7em; accent-color: ${TEAL}; }
.es-val { font-variant-numeric: tabular-nums; min-width: 2.2em; color: var(--es-muted); }
.es-plot { display: block; width: 100%; height: auto; }
.es-plot text { font-family: inherit; fill: var(--es-fg); }
.es-status { font-weight: 600; margin: 0.2em 0 0; min-height: 2.8em; font-variant-numeric: tabular-nums; }
.es-note { color: var(--es-muted); }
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

function render({ model, el }) {
  const get = (k, d) => { try { const v = model.get(k); return v === undefined || v === null ? d : v; } catch (e) { return d; } };
  const clamp = (v, lo, hi, d) => { v = Math.round(+v); return Number.isFinite(v) ? Math.max(lo, Math.min(hi, v)) : d; };

  const style = html("style", null, el); style.textContent = CSS;
  const root = html("div", "es-root", el);
  root.setAttribute("data-prevent-swipe", "");
  root.style.fontSize = get("fontSize", "15px");

  let NA = clamp(get("NA", 30), 1, 300, 30), NB = clamp(get("NB", 60), 1, 300, 60), q = clamp(get("q", 90), 1, 600, 90);
  let sh = sharing(NA, NB, q), solids = createSolids(NA, NB, q);

  // controls
  const controls = html("div", "es-controls", root);
  const slider = (label, min, max, value) => {
    const box = html("label", "es-slider", controls);
    html("span", null, box).innerHTML = label;
    const input = html("input", null, box); input.type = "range"; input.min = min; input.max = max; input.step = 1; input.value = value;
    const val = html("span", "es-val", box);
    input.addEventListener("change", () => input.blur());
    return { input, val };
  };
  const sA = slider("oscillators N<sub>A</sub>", 1, 300, NA), sB = slider("N<sub>B</sub>", 1, 300, NB), sQ = slider("quanta q", 1, 600, q);
  const btns = html("div", "es-btns", controls);
  const button = (text, fn) => {
    const b = html("button", "es-btn", btns, text); b.type = "button";
    b.addEventListener("click", () => { b.blur(); fn(); });
    return b;
  };
  let running = true;
  button("all energy in A", () => { solids.fill("A"); draw(); });
  button("all energy in B", () => { solids.fill("B"); draw(); });
  const bRun = button("pause", () => { running = !running; bRun.textContent = running ? "pause" : "run"; bRun.classList.toggle("es-active", !running); });

  // plot: P(q_A) on the left, the entropies on the right
  const plot = svg("svg", { viewBox: `0 0 ${W} ${H}`, class: "es-plot", role: "img",
    "aria-label": "probability of each sharing of the energy, beside the entropies of the two systems and their sum" }, root);
  const lab = (x, y, s, o = {}) => { const t = svg("text", Object.assign({ x, y, "font-size": 16 }, o), plot); t.textContent = s; return t; };
  const muted = "fill: var(--es-muted)";
  const axes = (x0, x1) => {
    svg("line", { x1: x0, x2: x1, y1: PB, y2: PB, stroke: "var(--es-muted)" }, plot);
    svg("line", { x1: x0, x2: x0, y1: PT, y2: PB, stroke: "var(--es-muted)" }, plot);
  };
  axes(PL, PR); axes(QL, QR);
  lab(PL + 6, PT - 10, "probability of the split, P(q_A)", { "font-weight": 600 }).innerHTML = "probability of the split, P(q<tspan dy=\"0.3em\" font-size=\"75%\">A</tspan><tspan dy=\"-0.225em\">)</tspan>";
  lab(QL + 6, PT - 10, "entropy / k_B = ln Ω", { "font-weight": 600 }).innerHTML = "entropy / k<tspan dy=\"0.3em\" font-size=\"75%\">B</tspan><tspan dy=\"-0.225em\"> = ln Ω</tspan>";
  lab(PR, PB + 38, "quanta in A →", { "text-anchor": "end", style: muted });
  lab(QR, PB + 38, "quanta in A →", { "text-anchor": "end", style: muted });
  lab(PL, PB + 19, "0", { "text-anchor": "middle", style: muted });
  lab(QL, PB + 19, "0", { "text-anchor": "middle", style: muted });
  const tP = lab(PR, PB + 19, "", { "text-anchor": "end", style: muted }), tQ = lab(QR, PB + 19, "", { "text-anchor": "end", style: muted });
  const area = svg("path", { fill: "var(--es-teal)", "fill-opacity": 0.35, stroke: "var(--es-teal)", "stroke-width": 1.6, "stroke-linejoin": "round" }, plot);
  const eqL = svg("line", { y1: PT, y2: PB, stroke: "var(--es-muted)", "stroke-width": 1.6, "stroke-dasharray": "6 5" }, plot);
  const eqR = svg("line", { y1: PT, y2: PB, stroke: "var(--es-muted)", "stroke-width": 1.6, "stroke-dasharray": "6 5" }, plot);
  const eqLab = lab(0, PT + 14, "equal T", { style: muted, "font-size": 14 });
  const cA = svg("path", { fill: "none", stroke: "var(--es-teal)", "stroke-width": 2 }, plot);
  const cB = svg("path", { fill: "none", stroke: "var(--es-orange)", "stroke-width": 2 }, plot);
  const cT = svg("path", { fill: "none", stroke: "var(--es-fg)", "stroke-width": 2.8 }, plot);
  lab(QL + 8, PB - 10, "A", { style: "fill: var(--es-teal)", "font-weight": 600 });
  lab(QR - 8, PB - 10, "B", { "text-anchor": "end", style: "fill: var(--es-orange)", "font-weight": 600 });
  const sumLab = lab(0, 0, "A + B", { "text-anchor": "middle", "font-weight": 600 });
  const nowL = svg("line", { y1: PT, y2: PB, stroke: "var(--es-red)", "stroke-width": 2 }, plot);
  const dotL = svg("circle", { r: 6, fill: "var(--es-red)" }, plot);
  const dotR = svg("circle", { r: 6, fill: "var(--es-red)" }, plot);

  const status = html("div", "es-status", root);
  if (get("status", true) === false) status.style.display = "none";
  const note = html("div", "es-note", root);
  if (get("note", true) === false) note.style.display = "none";
  note.innerHTML = "Two Einstein solids share q quanta; every microstate of the pair is equally likely. Teal area: the " +
    "probability that A holds q<sub>A</sub>. Right: ln Ω of each solid and their sum, which peaks where the slopes cancel, " +
    "that is where the temperatures are equal (dashed). Red: the live state, changed by random hops of single quanta. " +
    "Temperatures in units of ε/k<sub>B</sub>.";

  const XL = (k) => PL + k / q * (PR - PL), XR = (k) => QL + k / q * (QR - QL);

  function drawCurves() {                                            // whatever depends only on N_A, N_B and q
    sA.val.textContent = NA; sB.val.textContent = NB; sQ.val.textContent = q;
    tP.textContent = q; tQ.textContent = q;
    let pmax = 0, smax = 0, kTop = 0;
    for (let k = 0; k <= q; k++) {
      if (sh.p[k] > pmax) pmax = sh.p[k];
      if (sh.lnA[k] + sh.lnB[k] > smax) { smax = sh.lnA[k] + sh.lnB[k]; kTop = k; }
    }
    smax = Math.max(smax, 1e-9);
    const YP = (v) => PB - v / pmax * (PB - PT) * 0.94, YS = (v) => PB - v / smax * (PB - PT) * 0.9;
    const half = 0.5 * (PR - PL) / q;                                // bars as one stepped outline
    let d = `M${(XL(0) - Math.min(half, 6)).toFixed(1)},${PB}`;
    for (let k = 0; k <= q; k++) {
      const x0 = Math.max(PL, XL(k) - half), x1 = Math.min(PR, XL(k) + half), y = YP(sh.p[k]).toFixed(1);
      d += `L${x0.toFixed(1)},${y}L${x1.toFixed(1)},${y}`;
    }
    area.setAttribute("d", d + `L${PR},${PB}Z`);
    let dA = "", dB = "", dT = "";
    for (let k = 0; k <= q; k++) {
      const c = k ? "L" : "M", x = XR(k).toFixed(1);
      dA += c + x + "," + YS(sh.lnA[k]).toFixed(1); dB += c + x + "," + YS(sh.lnB[k]).toFixed(1);
      dT += c + x + "," + YS(sh.lnA[k] + sh.lnB[k]).toFixed(1);
    }
    cA.setAttribute("d", dA); cB.setAttribute("d", dB); cT.setAttribute("d", dT);
    eqL.setAttribute("x1", XL(sh.equal)); eqL.setAttribute("x2", XL(sh.equal));
    eqR.setAttribute("x1", XR(sh.equal)); eqR.setAttribute("x2", XR(sh.equal));
    const right = XL(sh.equal) < (PL + PR) / 2;
    eqLab.setAttribute("x", XL(sh.equal) + (right ? 6 : -6)); eqLab.setAttribute("text-anchor", right ? "start" : "end");
    sumLab.setAttribute("x", Math.max(QL + 40, Math.min(QR - 40, XR(kTop)))); sumLab.setAttribute("y", YS(smax) - 9);
    drawCurves.YP = YP; drawCurves.YS = YS;
  }

  function draw() {                                                  // the live state
    const k = solids.qA, TA = temperature(NA, k), TB = temperature(NB, q - k);
    nowL.setAttribute("x1", XL(k)); nowL.setAttribute("x2", XL(k));
    dotL.setAttribute("cx", XL(k)); dotL.setAttribute("cy", drawCurves.YP(sh.p[k]));
    dotR.setAttribute("cx", XR(k)); dotR.setAttribute("cy", drawCurves.YS(sh.lnA[k] + sh.lnB[k]));
    let v;
    if (Math.abs(k - sh.mean) <= Math.max(1, 1.5 * sh.sd)) v = "Within the peak: the temperatures agree and the energy only fluctuates.";
    else if (TA > TB) v = "A is hotter: on average energy flows from A to B, and the total entropy rises.";
    else v = "B is hotter: on average energy flows from B to A, and the total entropy rises.";
    status.innerHTML = `q<sub>A</sub> = ${k} of ${q} &nbsp; T<sub>A</sub> = ${TA.toFixed(2)}, T<sub>B</sub> = ${TB.toFixed(2)} &nbsp; ` +
      `equilibrium q<sub>A</sub> = ${sh.mean.toFixed(1)} ± ${sh.sd.toFixed(1)} (${(100 * sh.sd / q).toFixed(1)}% of q)<br>${v}`;
  }

  function rebuild() {
    sh = sharing(NA, NB, q); solids = createSolids(NA, NB, q);
    drawCurves(); draw();
  }
  sA.input.addEventListener("input", () => { NA = +sA.input.value; rebuild(); });
  sB.input.addEventListener("input", () => { NB = +sB.input.value; rebuild(); });
  sQ.input.addEventListener("input", () => { q = +sQ.input.value; rebuild(); });

  // run only while on screen: a page can hold several widgets, and a deck keeps hidden slides in the DOM
  let visible = true, raf = 0, alive = true;
  const io = typeof IntersectionObserver !== "undefined"
    ? new IntersectionObserver((entries) => { visible = entries[entries.length - 1].isIntersecting; }) : null;
  if (io) io.observe(root);
  function step() {
    if (!alive) return;
    if (running && visible) { solids.hops(Math.max(1, Math.ceil((q + NA + NB) / 80))); draw(); }
    raf = requestAnimationFrame(step);
  }

  const html0 = typeof document !== "undefined" ? document.documentElement : null;
  const syncDark = () => {
    const dark = !!html0 && html0.classList.contains("dark");
    if (dark !== root.classList.contains("es-dark")) root.classList.toggle("es-dark", dark);
  };
  const obs = html0 && typeof MutationObserver !== "undefined" ? new MutationObserver(syncDark) : null;
  if (obs) obs.observe(html0, { attributes: true, attributeFilter: ["class"] });

  syncDark();
  drawCurves(); draw();
  raf = requestAnimationFrame(step);
  return () => { alive = false; cancelAnimationFrame(raf); if (obs) obs.disconnect(); if (io) io.disconnect(); };
}

export default { render };
export { lnGamma, lnMultiplicity, multiplicity, temperature, sharing, createSolids };
