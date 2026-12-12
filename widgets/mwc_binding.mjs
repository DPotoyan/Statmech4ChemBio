// The Monod-Wyman-Changeux model of cooperative binding: one molecule, two conformations, n binding sites.
//
// The molecule is either T (tense, weak binding) or R (relaxed, strong binding), and all n sites switch together.
// Without ligand T is favoured by the allosteric constant L = [T0]/[R0]. A site binds with dissociation constant K_R
// in R and K_T = K_R / c in T (c <= 1). With alpha = [X] / K_R the binding polynomial, the grand partition function of
// one molecule, is
//     Xi = (1 + alpha)^n + L (1 + c alpha)^n ,
// and every curve drawn here is a derivative or a term of it.
// Top left: the saturation Y = <N>/n against ligand concentration, the fraction of molecules in R, and the hyperbola of
// a non-cooperative binder with the same midpoint. Top right: the Hill plot, log[Y/(1-Y)] against log alpha, with its two
// unit-slope asymptotes and the tangent of maximum slope, the Hill coefficient. The slope equals the variance of the
// number bound divided by the binomial variance n Y (1 - Y). Bottom: the 2(n+1) species, T as squares and R as circles,
// each drawn with an area proportional to its probability at the chosen ligand concentration.
//
// anywidget shape, export default { render({ model, el }) }, reading only model.get. No dependencies.
// Model keys, optional: fontSize (CSS size), n (sites, 1 to 6, default 4), L (1 to 1e5, default 1e4), c (0.001 to 1,
// default 0.01), alpha ([X]/K_R at the start, default the half-saturation point), status and note (false hides the
// verdict or the description).

const TEAL = "#107895", CARDINAL = "#C8102E", ORANGE = "#e07b00";
const SVGNS = "http://www.w3.org/2000/svg";

function binomial(n, k) {
  let b = 1;
  for (let i = 1; i <= k; i++) b = b * (n - k + i) / i;
  return b;
}

// the two halves of the binding polynomial: { R: (1 + alpha)^n, T: L (1 + c alpha)^n, total }
function polynomial(alpha, n, L, c) {
  const R = Math.pow(1 + alpha, n), T = L * Math.pow(1 + c * alpha, n);
  return { R, T, total: R + T };
}

// probabilities of the 2(n+1) species: { T: [p_0 ... p_n], R: [p_0 ... p_n] }, index = number of ligands bound
function species(alpha, n, L, c) {
  const xi = polynomial(alpha, n, L, c).total, T = new Float64Array(n + 1), R = new Float64Array(n + 1);
  for (let i = 0; i <= n; i++) {
    const b = binomial(n, i);
    R[i] = b * Math.pow(alpha, i) / xi;
    T[i] = L * b * Math.pow(c * alpha, i) / xi;
  }
  return { T, R };
}

// saturation Y = <N>/n, in closed form
function saturation(alpha, n, L, c) {
  const xi = polynomial(alpha, n, L, c).total;
  return (alpha * Math.pow(1 + alpha, n - 1) + L * c * alpha * Math.pow(1 + c * alpha, n - 1)) / xi;
}

// fraction of molecules in the R conformation
function rFraction(alpha, n, L, c) {
  const p = polynomial(alpha, n, L, c);
  return p.R / p.total;
}

// mean and variance of the number bound, from the species probabilities
function moments(alpha, n, L, c) {
  const s = species(alpha, n, L, c);
  let m1 = 0, m2 = 0;
  for (let i = 0; i <= n; i++) { const p = s.T[i] + s.R[i]; m1 += i * p; m2 += i * i * p; }
  return { mean: m1, variance: m2 - m1 * m1, Y: m1 / n };
}

// Hill slope d ln[Y/(1-Y)] / d ln alpha = variance of N / (n Y (1 - Y)): fluctuations relative to independent sites
function hillSlope(alpha, n, L, c) {
  const m = moments(alpha, n, L, c);
  return m.variance / (n * m.Y * (1 - m.Y));
}

// log10 of Y/(1-Y), from the exact ratio Y/(1-Y) = alpha [(1+a)^(n-1) + L c (1+c a)^(n-1)] / [(1+a)^(n-1) + L (1+c a)^(n-1)]
function logOdds(alpha, n, L, c) {
  const r = Math.pow(1 + alpha, n - 1), t = L * Math.pow(1 + c * alpha, n - 1);
  return Math.log10(alpha * (r + c * t) / (r + t));
}

// ligand concentration (in units of K_R) at which half of the sites are filled, by bisection in log alpha
function halfSaturation(n, L, c) {
  let lo = -8, hi = 10;
  for (let i = 0; i < 80; i++) {
    const mid = 0.5 * (lo + hi);
    if (saturation(Math.pow(10, mid), n, L, c) < 0.5) lo = mid; else hi = mid;
  }
  return Math.pow(10, 0.5 * (lo + hi));
}

// the largest Hill slope and where it occurs: { slope, alpha }
function maxHill(n, L, c) {
  let best = { slope: 0, alpha: 1 };
  for (let i = 0; i <= 1400; i++) {
    const a = Math.pow(10, -4 + 10 * i / 1400), h = hillSlope(a, n, L, c);
    if (h > best.slope) best = { slope: h, alpha: a };
  }
  return best;
}

const W = 1000, H = 412, AL = 66, AR = 455, BL = 566, BR = 975, PT = 26, PB = 205, SY = 334;
const XMIN = -3, XMAX = 4, HMIN = -4, HMAX = 4, NMAX = 6, LMAX = 5, CMIN = -3, RMAX = 27;

const CSS = `
.mw-root { --mw-fg: #212529; --mw-muted: #6c757d; --mw-border: #ced4da; --mw-btn: #f8f9fa; --mw-card: #ffffff;
  --mw-teal: ${TEAL}; --mw-orange: ${ORANGE}; --mw-red: ${CARDINAL}; --mw-grid: #e9ecef; --mw-on: #e7f1f4;
  --mw-fillr: rgba(16,120,149,0.75); --mw-fillt: rgba(224,123,0,0.75);
  color: var(--mw-fg); background: var(--mw-card); border: 1px solid var(--mw-border); border-radius: 10px;
  padding: 0.7em 1em; text-align: left; line-height: 1.4; letter-spacing: normal; font-family: inherit;
  box-sizing: border-box; max-width: 100%; margin: 0.6em 0 1.2em; }
.mw-root.mw-dark { --mw-fg: #e9ecef; --mw-muted: #adb5bd; --mw-border: #495057; --mw-btn: #2b3035; --mw-card: #1e2125;
  --mw-teal: #45a9c6; --mw-orange: #f59f3a; --mw-red: #f05d6f; --mw-grid: #343a40; --mw-on: #1f3a44;
  --mw-fillr: rgba(69,169,198,0.8); --mw-fillt: rgba(245,159,58,0.8); }
.mw-controls { display: flex; flex-wrap: wrap; align-items: center; gap: 0.4em 1.2em; margin: 0 0 0.3em; }
.mw-btns { display: flex; flex-wrap: wrap; gap: 0.35em; }
.mw-btn { font: inherit; color: var(--mw-fg); background: var(--mw-btn); border: 1px solid var(--mw-border);
  border-radius: 999px; padding: 0.12em 0.75em; cursor: pointer; line-height: 1.5; margin: 0; }
.mw-btn:hover { border-color: ${TEAL}; }
.mw-btn.mw-active { border-color: var(--mw-teal); background: var(--mw-on); font-weight: 600; }
.mw-slider { display: flex; align-items: center; gap: 0.5em; }
.mw-slider input { width: 6.5em; accent-color: ${TEAL}; }
.mw-val { font-variant-numeric: tabular-nums; min-width: 3.2em; color: var(--mw-muted); }
.mw-plot { display: block; width: 100%; height: auto; }
.mw-plot text { font-family: inherit; fill: var(--mw-fg); }
.mw-status { font-weight: 600; margin: 0.2em 0 0; min-height: 2.8em; font-variant-numeric: tabular-nums; }
.mw-note { color: var(--mw-muted); }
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

const SUP = { "-": "⁻", 0: "⁰", 1: "¹", 2: "²", 3: "³", 4: "⁴", 5: "⁵", 6: "⁶", 7: "⁷", 8: "⁸", 9: "⁹" };
// a positive number in a compact form: 0.012, 3.4, 250, 1.2×10⁴
function compact(v) {
  if (v >= 0.001 && v < 10000) return v >= 100 ? v.toFixed(0) : v >= 10 ? v.toFixed(1) : v >= 0.1 ? v.toFixed(2) : v.toFixed(3);
  const e = Math.floor(Math.log10(v)), m = v / Math.pow(10, e);
  const sup = String(e).split("").map((ch) => SUP[ch]).join("");
  return (Math.abs(m - 1) < 0.05 ? "" : m.toFixed(1) + "×") + "10" + sup;
}

let uid = 0;

function render({ model, el }) {
  const get = (k, d) => { try { const v = model.get(k); return v === undefined || v === null ? d : v; } catch (e) { return d; } };
  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));

  const style = html("style", null, el); style.textContent = CSS;
  const root = html("div", "mw-root", el);
  root.setAttribute("data-prevent-swipe", "");
  root.style.fontSize = get("fontSize", "15px");

  let n = clamp(Math.round(+get("n", 4)) || 4, 1, NMAX);
  let logL = clamp(Math.log10(Math.max(1, +get("L", 1e4) || 1e4)), 0, LMAX);
  let logC = clamp(Math.log10(Math.max(1e-9, +get("c", 0.01) || 0.01)), CMIN, 0);
  const a0 = +get("alpha", 0);
  let logA = a0 > 0 ? clamp(Math.log10(a0), XMIN, XMAX) : null;      // null: follow the half-saturation point
  let sweeping = false, dir = 1;

  // controls
  const controls = html("div", "mw-controls", root);
  const slider = (label, min, max, stepSize, value) => {
    const box = html("label", "mw-slider", controls);
    html("span", null, box).innerHTML = label;
    const input = html("input", null, box); input.type = "range"; input.min = min; input.max = max; input.step = stepSize; input.value = value;
    const val = html("span", "mw-val", box);
    input.addEventListener("change", () => input.blur());
    return { input, val };
  };
  const sN = slider("sites n", 1, NMAX, 1, n);
  const sL = slider("T/R without ligand, L", 0, LMAX, 0.05, logL);
  const sC = slider("affinity ratio c = K<sub>R</sub>/K<sub>T</sub>", CMIN, 0, 0.05, logC);
  const sA = slider("ligand [X]/K<sub>R</sub>", XMIN, XMAX, 0.02, 0);
  const btns = html("div", "mw-btns", controls);
  const button = (text, fn) => {
    const b = html("button", "mw-btn", btns, text); b.type = "button";
    b.addEventListener("click", () => { b.blur(); fn(); });
    return b;
  };
  const setSweep = (on) => { sweeping = on; bSweep.textContent = sweeping ? "stop" : "sweep ligand"; bSweep.classList.toggle("mw-active", sweeping); };
  const bSweep = button("sweep ligand", () => { if (!sweeping && logA === null) logA = XMIN; setSweep(!sweeping); });
  const preset = (nn, lL, lC) => () => { n = nn; logL = lL; logC = lC; logA = null; setSweep(false); sync(); draw(); };
  button("hemoglobin-like", preset(4, 4, -2));
  button("one site", preset(1, 4, -2));
  button("c = 1", preset(4, 4, 0));

  // plot
  const plot = svg("svg", { viewBox: `0 0 ${W} ${H}`, class: "mw-plot", role: "img",
    "aria-label": "Binding curve and Hill plot of the Monod-Wyman-Changeux model, and the probabilities of its species" }, root);
  const lab = (x, y, str, o = {}) => { const e = svg("text", Object.assign({ x, y, "font-size": 15 }, o), plot); e.textContent = str; return e; };
  const muted = "fill: var(--mw-muted)";
  const XA = (lx) => AL + (lx - XMIN) / (XMAX - XMIN) * (AR - AL);
  const XB = (lx) => BL + (lx - XMIN) / (XMAX - XMIN) * (BR - BL);
  const YA = (y) => PB - y * (PB - PT);
  const YB = (h) => PB - (h - HMIN) / (HMAX - HMIN) * (PB - PT);

  const id = "mw-clip-" + (uid++);
  const defs = svg("defs", {}, plot);
  svg("rect", { x: AL, y: PT - 2, width: AR - AL, height: PB - PT + 4 }, svg("clipPath", { id: id + "a" }, defs));
  svg("rect", { x: BL, y: PT, width: BR - BL, height: PB - PT }, svg("clipPath", { id: id + "b" }, defs));

  const ticks = [[-2, "0.01"], [0, "1"], [2, "100"], [4, "10⁴"]];
  // binding curve panel
  svg("rect", { x: AL, y: PT, width: AR - AL, height: PB - PT, fill: "none", stroke: "var(--mw-grid)" }, plot);
  svg("line", { x1: AL, x2: AR, y1: YA(0.5), y2: YA(0.5), stroke: "var(--mw-grid)" }, plot);
  for (const y of [0, 0.5, 1]) lab(AL - 8, YA(y) + 5, y, { "text-anchor": "end", style: muted, "font-size": 14 });
  for (const [lx, s] of ticks) {
    svg("line", { x1: XA(lx), x2: XA(lx), y1: PB, y2: PB + 5, stroke: "var(--mw-muted)" }, plot);
    lab(XA(lx), PB + 20, s, { "text-anchor": "middle", style: muted, "font-size": 14 });
  }
  const xl = lab((AL + AR) / 2, PB + 40, "", { "text-anchor": "middle", style: muted });
  svg("tspan", {}, xl).textContent = "ligand concentration [X] / K";
  svg("tspan", { dy: "0.3em", "font-size": "75%" }, xl).textContent = "R";
  svg("tspan", { dy: "-0.3em" }, xl).textContent = " (logarithmic)";
  lab(20, (PT + PB) / 2, "fraction", { "text-anchor": "middle", style: muted, transform: `rotate(-90 20 ${(PT + PB) / 2})` });
  lab(AL + 6, PT + 17, "sites filled, Y", { "font-size": 14, "font-weight": 600 });
  lab(AL + 6, PT + 35, "molecules in R", { style: "fill: var(--mw-teal)", "font-size": 14, "font-weight": 600 });
  lab(AL + 6, PT + 53, "dashed: no cooperativity", { style: muted, "font-size": 14 });
  const gA = svg("g", { "clip-path": `url(#${id}a)` }, plot);
  const refPath = svg("path", { fill: "none", stroke: "var(--mw-muted)", "stroke-width": 1.6, "stroke-dasharray": "6 5" }, gA);
  const rPath = svg("path", { fill: "none", stroke: "var(--mw-teal)", "stroke-width": 2, "stroke-linejoin": "round" }, gA);
  const yPath = svg("path", { fill: "none", stroke: "var(--mw-fg)", "stroke-width": 2.8, "stroke-linejoin": "round" }, gA);
  const aLine = svg("line", { y1: PT, y2: PB, stroke: "var(--mw-red)", "stroke-width": 1.4, "stroke-dasharray": "4 4" }, gA);
  const aDot = svg("circle", { r: 6, fill: "var(--mw-red)" }, gA);

  // Hill plot panel
  svg("rect", { x: BL, y: PT, width: BR - BL, height: PB - PT, fill: "none", stroke: "var(--mw-grid)" }, plot);
  svg("line", { x1: BL, x2: BR, y1: YB(0), y2: YB(0), stroke: "var(--mw-grid)" }, plot);
  for (const h of [-4, -2, 0, 2, 4]) lab(BL - 8, YB(h) + 5, h < 0 ? "−" + (-h) : h, { "text-anchor": "end", style: muted, "font-size": 14 });
  for (const [lx, s] of ticks) {
    svg("line", { x1: XB(lx), x2: XB(lx), y1: PB, y2: PB + 5, stroke: "var(--mw-muted)" }, plot);
    lab(XB(lx), PB + 20, s, { "text-anchor": "middle", style: muted, "font-size": 14 });
  }
  const xl2 = lab((BL + BR) / 2, PB + 40, "", { "text-anchor": "middle", style: muted });
  svg("tspan", {}, xl2).textContent = "[X] / K";
  svg("tspan", { dy: "0.3em", "font-size": "75%" }, xl2).textContent = "R";
  svg("tspan", { dy: "-0.3em" }, xl2).textContent = " (logarithmic)";
  const yl2 = lab(BL - 46, (PT + PB) / 2, "", { "text-anchor": "middle", style: muted, transform: `rotate(-90 ${BL - 46} ${(PT + PB) / 2})` });
  svg("tspan", {}, yl2).textContent = "log";
  svg("tspan", { dy: "0.3em", "font-size": "75%" }, yl2).textContent = "10";
  svg("tspan", { dy: "-0.3em" }, yl2).textContent = " [Y / (1 − Y)]";
  lab(BL + 6, PT + 17, "Hill plot", { "font-size": 14, "font-weight": 600 });
  lab(BR - 6, PB - 8, "dotted: T alone, R alone (slope 1)", { "text-anchor": "end", style: muted, "font-size": 13 });
  const gB = svg("g", { "clip-path": `url(#${id}b)` }, plot);
  const asymT = svg("line", { stroke: "var(--mw-orange)", "stroke-width": 1.5, "stroke-dasharray": "2 5" }, gB);
  const asymR = svg("line", { stroke: "var(--mw-teal)", "stroke-width": 1.5, "stroke-dasharray": "2 5" }, gB);
  const tangent = svg("line", { stroke: "var(--mw-red)", "stroke-width": 1.6 }, gB);
  const hPath = svg("path", { fill: "none", stroke: "var(--mw-fg)", "stroke-width": 2.8, "stroke-linejoin": "round" }, gB);
  const hDot = svg("circle", { r: 6, fill: "var(--mw-red)" }, gB);
  const hLab = lab(BL + 6, PT + 35, "", { style: "fill: var(--mw-red)", "font-size": 14, "font-weight": 600 });

  // species strip: built for the largest n, the unused shapes are hidden
  const tHead = lab(AL, 273, "", { "font-size": 15, "font-weight": 600, style: "fill: var(--mw-orange)" });
  const rHead = lab(BL, 273, "", { "font-size": 15, "font-weight": 600, style: "fill: var(--mw-teal)" });
  const shapes = { T: [], R: [] };
  for (const kind of ["T", "R"]) {
    for (let i = 0; i <= NMAX; i++) {
      const ghost = kind === "T"
        ? svg("rect", { fill: "none", stroke: "var(--mw-grid)", "stroke-width": 1.2, rx: 5 }, plot)
        : svg("circle", { fill: "none", stroke: "var(--mw-grid)", "stroke-width": 1.2 }, plot);
      const body = kind === "T"
        ? svg("rect", { fill: "var(--mw-fillt)", rx: 4 }, plot)
        : svg("circle", { fill: "var(--mw-fillr)" }, plot);
      const count = lab(0, SY + RMAX + 20, i, { "text-anchor": "middle", style: muted, "font-size": 14 });
      const pct = lab(0, SY + RMAX + 39, "", { "text-anchor": "middle", "font-size": 13, "font-weight": 600 });
      shapes[kind].push({ ghost, body, count, pct });
    }
  }
  const boundLab = lab((AR + BL) / 2, SY + RMAX + 20, "ligands bound", { "text-anchor": "middle", style: muted, "font-size": 14 });
  lab((AR + BL) / 2, SY + 5, "area ∝ probability", { "text-anchor": "middle", style: muted, "font-size": 13 });

  const status = html("div", "mw-status", root);
  if (get("status", true) === false) status.style.display = "none";
  const note = html("div", "mw-note", root);
  if (get("note", true) === false) note.style.display = "none";
  note.innerHTML = "Monod–Wyman–Changeux model: all n sites switch together between a weak-binding T and a strong-binding R conformation. " +
    "Every curve is a term or a derivative of the binding polynomial Ξ = (1 + α)<sup>n</sup> + L(1 + cα)<sup>n</sup>, with α = [X]/K<sub>R</sub>.";

  function sync() {
    sN.input.value = n; sL.input.value = logL; sC.input.value = logC;
  }

  function draw() {
    const L = Math.pow(10, logL), c = Math.pow(10, logC);
    const a50 = halfSaturation(n, L, c);
    const la = logA === null ? clamp(Math.log10(a50), XMIN, XMAX) : logA, alpha = Math.pow(10, la);
    sA.input.value = la;
    sN.val.textContent = n; sL.val.textContent = compact(L); sC.val.textContent = compact(c); sA.val.textContent = compact(alpha);

    // curves
    let dy = "", dr = "", df = "", dh = "";
    const M = 280;
    for (let i = 0; i <= M; i++) {
      const lx = XMIN + (XMAX - XMIN) * i / M, a = Math.pow(10, lx), cmd = i ? "L" : "M";
      dy += cmd + XA(lx).toFixed(1) + "," + YA(saturation(a, n, L, c)).toFixed(1);
      dr += cmd + XA(lx).toFixed(1) + "," + YA(rFraction(a, n, L, c)).toFixed(1);
      df += cmd + XA(lx).toFixed(1) + "," + YA(a / (a50 + a)).toFixed(1);
      dh += cmd + XB(lx).toFixed(1) + "," + YB(clamp(logOdds(a, n, L, c), HMIN - 2, HMAX + 2)).toFixed(1);
    }
    yPath.setAttribute("d", dy); rPath.setAttribute("d", dr); refPath.setAttribute("d", df); hPath.setAttribute("d", dh);

    const Y = saturation(alpha, n, L, c), fr = rFraction(alpha, n, L, c), here = hillSlope(alpha, n, L, c), top = maxHill(n, L, c);
    aLine.setAttribute("x1", XA(la)); aLine.setAttribute("x2", XA(la));
    aDot.setAttribute("cx", XA(la)); aDot.setAttribute("cy", YA(Y));
    hDot.setAttribute("cx", XB(la)); hDot.setAttribute("cy", YB(clamp(logOdds(alpha, n, L, c), HMIN, HMAX)));

    // unit-slope asymptotes: log odds -> log alpha + offset, for the molecule held in T (low ligand) and in R (high ligand)
    const offT = Math.log10((1 + L * c) / (1 + L)), offR = Math.log10((1 + L * Math.pow(c, n)) / (1 + L * Math.pow(c, n - 1)));
    for (const [line, off] of [[asymT, offT], [asymR, offR]]) {
      line.setAttribute("x1", XB(XMIN)); line.setAttribute("y1", YB(XMIN + off));
      line.setAttribute("x2", XB(XMAX)); line.setAttribute("y2", YB(XMAX + off));
    }
    const lt = Math.log10(top.alpha), ht = logOdds(top.alpha, n, L, c), span = 1.1;
    tangent.setAttribute("x1", XB(lt - span)); tangent.setAttribute("y1", YB(ht - span * top.slope));
    tangent.setAttribute("x2", XB(lt + span)); tangent.setAttribute("y2", YB(ht + span * top.slope));
    hLab.textContent = `largest slope ${top.slope.toFixed(2)}`;

    // species
    const sp = species(alpha, n, L, c);
    const groups = [["T", AL, AR], ["R", BL, BR]];
    for (const [kind, x0, x1] of groups) {
      const step = (x1 - x0) / (n + 1), rmax = Math.min(RMAX, step / 2 - 4);
      for (let i = 0; i <= NMAX; i++) {
        const s = shapes[kind][i], show = i <= n;
        for (const e of [s.ghost, s.body, s.count, s.pct]) e.setAttribute("visibility", show ? "visible" : "hidden");
        if (!show) continue;
        // a circle of radius r and a square of half-side r sqrt(pi)/2 have the same area, pi r^2 = probability x pi rmax^2
        const cx = x0 + (i + 0.5) * step, p = sp[kind][i], r = rmax * Math.sqrt(p), q = Math.sqrt(Math.PI) / 2;
        if (kind === "T") {
          s.ghost.setAttribute("x", cx - q * rmax); s.ghost.setAttribute("y", SY - q * rmax); s.ghost.setAttribute("width", 2 * q * rmax); s.ghost.setAttribute("height", 2 * q * rmax);
          s.body.setAttribute("x", (cx - q * r).toFixed(1)); s.body.setAttribute("y", (SY - q * r).toFixed(1)); s.body.setAttribute("width", (2 * q * r).toFixed(1)); s.body.setAttribute("height", (2 * q * r).toFixed(1));
        } else {
          s.ghost.setAttribute("cx", cx); s.ghost.setAttribute("cy", SY); s.ghost.setAttribute("r", rmax);
          s.body.setAttribute("cx", cx); s.body.setAttribute("cy", SY); s.body.setAttribute("r", r.toFixed(1));
        }
        s.count.setAttribute("x", cx); s.pct.setAttribute("x", cx);
        s.pct.textContent = p >= 0.005 ? (100 * p).toFixed(0) + "%" : "";
      }
    }
    boundLab.setAttribute("visibility", "visible");
    tHead.textContent = `T, weak binding: ${(100 * (1 - fr)).toFixed(fr > 0.99 ? 1 : 0)}% of molecules`;
    rHead.textContent = `R, strong binding: ${(100 * fr).toFixed(fr < 0.01 ? 1 : 0)}% of molecules`;

    const m = moments(alpha, n, L, c);
    let v;
    if (n === 1) v = "One site has nothing to cooperate with: the curve is a hyperbola and the Hill slope is 1, whatever L and c are.";
    else if (c > 0.9) v = "c = 1: both conformations bind equally well, so ligand cannot shift the T–R balance and the sites are independent.";
    else if (top.slope < 1.2) {
      if (L * Math.pow(c, n) > 1) v = "Almost no cooperativity: L is so large that even the full molecule stays T. It binds as n independent weak sites.";
      else if (L < 3) v = "Almost no cooperativity: without ligand much of the population is already R, so there is little left to switch.";
      else v = "Almost no cooperativity: the two conformations bind too similarly for ligand to switch the molecule.";
    } else if (Y > 0.25 && Y < 0.75) {
      v = `Cooperative: molecules are mostly empty T or mostly full R, and few are half filled. The number bound fluctuates ${here.toFixed(1)} times more than for independent sites.`;
    } else v = "Cooperative: the first ligands bind weakly to T, but each one tips the balance toward R, where the remaining sites bind strongly.";
    status.innerHTML = `[X]/K<sub>R</sub> = ${compact(alpha)} &nbsp; Y = ${Y.toFixed(2)} &nbsp; ⟨N⟩ = ${m.mean.toFixed(2)} ± ${Math.sqrt(m.variance).toFixed(2)} &nbsp; ` +
      `Hill slope here ${here.toFixed(2)}, largest ${top.slope.toFixed(2)} (limit n = ${n}) &nbsp; half saturation at ${compact(a50)}<br>${v}`;
  }

  sN.input.addEventListener("input", () => { n = +sN.input.value; draw(); });
  sL.input.addEventListener("input", () => { logL = +sL.input.value; draw(); });
  sC.input.addEventListener("input", () => { logC = +sC.input.value; draw(); });
  sA.input.addEventListener("input", () => { logA = +sA.input.value; setSweep(false); draw(); });

  // the sweep runs only while on screen: a page can hold several widgets, and a deck keeps hidden slides in the DOM
  let visible = true, raf = 0, alive = true, last = null;
  const io = typeof IntersectionObserver !== "undefined"
    ? new IntersectionObserver((entries) => { visible = entries[entries.length - 1].isIntersecting; }) : null;
  if (io) io.observe(root);
  function tick(now) {
    if (!alive) return;
    if (sweeping && visible) {
      const dt = last === null ? 0.016 : Math.min(0.1, (now - last) / 1000);
      logA += dir * 0.9 * dt;                                         // 0.9 decades per second
      if (logA >= XMAX) { logA = XMAX; dir = -1; }
      if (logA <= XMIN) { logA = XMIN; dir = 1; }
      draw();
    }
    last = now;
    raf = requestAnimationFrame(tick);
  }

  const html0 = typeof document !== "undefined" ? document.documentElement : null;
  const syncDark = () => {
    const dark = !!html0 && html0.classList.contains("dark");
    if (dark !== root.classList.contains("mw-dark")) root.classList.toggle("mw-dark", dark);
  };
  const obs = html0 && typeof MutationObserver !== "undefined" ? new MutationObserver(syncDark) : null;
  if (obs) obs.observe(html0, { attributes: true, attributeFilter: ["class"] });

  syncDark();
  sync(); draw();
  raf = requestAnimationFrame(tick);
  return () => { alive = false; cancelAnimationFrame(raf); if (obs) obs.disconnect(); if (io) io.disconnect(); };
}

export default { render };
export { binomial, polynomial, species, saturation, rFraction, moments, hillSlope, logOdds, halfSaturation, maxHill, compact };
