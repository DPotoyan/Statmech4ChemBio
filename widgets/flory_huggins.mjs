// Flory-Huggins theory of a polymer solution: free energy, phase diagram and what is in the test tube.
//
// Lattice model, one site per solvent molecule or per monomer, chains of N monomers at volume fraction phi.
// Free energy of mixing per site, in units of k_B T:
//   f(phi) = (phi / N) ln phi + (1 - phi) ln(1 - phi) + chi phi (1 - phi).
// Slope (exchange chemical potential):  f'(phi) = (ln phi + 1) / N - ln(1 - phi) - 1 + chi (1 - 2 phi).
// Intercept of the tangent at phi (minus the osmotic pressure):  f - phi f' = ln(1 - phi) + phi (1 - 1/N) + chi phi^2.
// Curvature:  f''(phi) = 1 / (N phi) + 1 / (1 - phi) - 2 chi.  Spinodal: f'' = 0.  Critical point: f'' = f''' = 0, giving
//   phi_c = 1 / (1 + sqrt N),   chi_c = (1 + 1 / sqrt N)^2 / 2.
// Binodal: the two points with a common tangent, equal slope and equal intercept. The dilute branch becomes
// exponentially small for long chains, so it is solved in u = ln phi.
// Left: f minus its common tangent. Middle: the (phi, chi) phase diagram. Right: the two phases, volumes from the lever rule.
//
// anywidget shape, export default { render({ model, el }) }, reading only model.get. No dependencies.
// Model keys, optional: fontSize (CSS size), N (chain length 1 to 1000, default 100), chi (0.3 to 3, default 0.8),
// phi (overall polymer volume fraction, default 0.1), status and note (false hides the verdict or the description).

const TEAL = "#107895", CARDINAL = "#C8102E", ORANGE = "#e07b00";
const SVGNS = "http://www.w3.org/2000/svg";

const log1p = Math.log1p || ((x) => Math.log(1 + x));

// free energy of mixing per site, in k_B T
function freeEnergy(phi, chi, N) {
  const a = phi > 0 ? phi / N * Math.log(phi) : 0, b = phi < 1 ? (1 - phi) * log1p(-phi) : 0;
  return a + b + chi * phi * (1 - phi);
}

// slope f'(phi) as a function of u = ln phi, safe for volume fractions far below machine precision
function slopeLog(u, chi, N) {
  const phi = Math.exp(u);
  return (u + 1) / N - log1p(-phi) - 1 + chi * (1 - 2 * phi);
}
function slope(phi, chi, N) { return slopeLog(Math.log(phi), chi, N); }

// intercept of the tangent line at phi: f - phi f'
function intercept(phi, chi, N) { return log1p(-phi) + phi * (1 - 1 / N) + chi * phi * phi; }

function curvature(phi, chi, N) { return 1 / (N * phi) + 1 / (1 - phi) - 2 * chi; }

function criticalPoint(N) {
  const r = Math.sqrt(N);
  return { phi: 1 / (1 + r), chi: 0.5 * (1 + 1 / r) * (1 + 1 / r) };
}

// the two volume fractions where f'' = 0 at this chi, or null above the critical point
function spinodal(chi, N) {
  const b = 2 * chi * N + 1 - N, disc = b * b - 8 * chi * N;
  if (disc < 0 || chi <= 0) return null;
  const s = Math.sqrt(disc);
  return [(b - s) / (4 * chi * N), (b + s) / (4 * chi * N)];
}

// chi on the spinodal at a given volume fraction
function spinodalChi(phi, N) { return 0.5 * (1 / (N * phi) + 1 / (1 - phi)); }

function bisect(fn, a, b, iters = 200) {
  let fa = fn(a);
  for (let i = 0; i < iters; i++) {
    const m = 0.5 * (a + b), fm = fn(m);
    if ((fa <= 0) === (fm <= 0)) { a = m; fa = fm; } else b = m;
    if (b - a <= 1e-15 * Math.max(1, Math.abs(a))) break;
  }
  return 0.5 * (a + b);
}

// coexisting volume fractions from the common tangent: { phi1, phi2, lnphi1 }, or null in the one-phase region.
// For a trial dense composition phi2 beyond the spinodal, the dilute partner with the same slope is found in ln phi;
// the difference of intercepts is monotonic in phi2, so one bisection finds the common tangent.
function binodal(chi, N) {
  const c = criticalPoint(N);
  if (!(chi > c.chi * (1 + 1e-7))) return null;
  const sp = spinodal(chi, N);
  if (!sp) return null;
  const [s1, s2] = sp, uLow = -(40 * N + 60), us1 = Math.log(s1);
  const partner = (p2) => { const target = slope(p2, chi, N); return bisect((u) => slopeLog(u, chi, N) - target, uLow, us1); };
  const top = bisect((p) => slope(p, chi, N) - slope(s1, chi, N), s2, 1 - 1e-15);      // dense side with the slope of s1
  const g = (p2) => intercept(Math.exp(partner(p2)), chi, N) - intercept(p2, chi, N);
  const phi2 = bisect(g, s2, top), u1 = partner(phi2);
  return { phi1: Math.exp(u1), phi2, lnphi1: u1 };
}

// volume fraction of the sample occupied by the dense phase
function leverRule(phi, phi1, phi2) { return Math.max(0, Math.min(1, (phi - phi1) / (phi2 - phi1))); }

// "one phase", "metastable" (between binodal and spinodal) or "unstable" (inside the spinodal)
function classify(phi, chi, N) {
  const b = binodal(chi, N);
  if (!b || phi <= b.phi1 || phi >= b.phi2) return "one phase";
  const sp = spinodal(chi, N);
  return sp && phi > sp[0] && phi < sp[1] ? "unstable" : "metastable";
}

const W = 1000, H = 400, PT = 40, PB = 340;
const AL = 70, AR = 360;           // free energy panel
const BL = 440, BR = 740;          // phase diagram
const CL = 820, CR = 950;          // test tube
const CHIMIN = 0.3, CHIMAX = 3, NMAX = 1000;

const CSS = `
.fh-root { --fh-fg: #212529; --fh-muted: #6c757d; --fh-border: #ced4da; --fh-btn: #f8f9fa; --fh-card: #ffffff;
  --fh-teal: ${TEAL}; --fh-orange: ${ORANGE}; --fh-red: ${CARDINAL}; --fh-grid: #e9ecef;
  --fh-meta: rgba(224, 123, 0, 0.16); --fh-unst: rgba(200, 16, 46, 0.16);
  color: var(--fh-fg); background: var(--fh-card); border: 1px solid var(--fh-border); border-radius: 10px;
  padding: 0.7em 1em; text-align: left; line-height: 1.4; letter-spacing: normal; font-family: inherit;
  box-sizing: border-box; max-width: 100%; margin: 0.6em 0 1.2em; }
.fh-root.fh-dark { --fh-fg: #e9ecef; --fh-muted: #adb5bd; --fh-border: #495057; --fh-btn: #2b3035; --fh-card: #1e2125;
  --fh-teal: #45a9c6; --fh-orange: #f59f3a; --fh-red: #f05d6f; --fh-grid: #343a40;
  --fh-meta: rgba(245, 159, 58, 0.22); --fh-unst: rgba(240, 93, 111, 0.24); }
.fh-controls { display: flex; flex-wrap: wrap; align-items: center; gap: 0.4em 1.2em; margin: 0 0 0.3em; }
.fh-btns { display: flex; flex-wrap: wrap; gap: 0.35em; }
.fh-btn { font: inherit; color: var(--fh-fg); background: var(--fh-btn); border: 1px solid var(--fh-border);
  border-radius: 999px; padding: 0.12em 0.75em; cursor: pointer; line-height: 1.5; margin: 0; }
.fh-btn:hover { border-color: ${TEAL}; }
.fh-slider { display: flex; align-items: center; gap: 0.5em; }
.fh-slider input { width: 8em; accent-color: ${TEAL}; }
.fh-val { font-variant-numeric: tabular-nums; min-width: 2.8em; color: var(--fh-muted); }
.fh-plot { display: block; width: 100%; height: auto; }
.fh-plot text { font-family: inherit; fill: var(--fh-fg); }
.fh-status { font-weight: 600; margin: 0.2em 0 0; min-height: 2.8em; font-variant-numeric: tabular-nums; }
.fh-note { color: var(--fh-muted); }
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

// text with subscripts _{...} and superscripts ^{...}: SVG has no <sub> or <sup>
function rich(t, str) {
  t.textContent = "";
  let shift = 0;
  str.split(/([_^]\{[^}]*\})/).forEach((part) => {
    if (!part) return;
    const ts = document.createElementNS(SVGNS, "tspan"), sub = part.startsWith("_{"), sup = part.startsWith("^{");
    ts.textContent = sub || sup ? part.slice(2, -1) : part;
    const want = sub ? 0.3 : sup ? -0.45 : 0;
    if (sub || sup) ts.setAttribute("font-size", "75%");
    const dy = sub || sup ? want - shift * 0.75 : -shift * 0.75;
    if (Math.abs(dy) > 1e-9) ts.setAttribute("dy", dy.toFixed(3) + "em");
    shift = want;
    t.appendChild(ts);
  });
}

// a small volume fraction as text: 0.012, or 3.9 x 10^-8 written for SVG (^{}) or HTML (<sup>)
function small(lnphi, mode) {
  const phi = Math.exp(lnphi);
  if (phi >= 0.001) return phi.toFixed(phi >= 0.1 ? 2 : 3);
  let e = Math.floor(lnphi / Math.LN10), m = Math.exp(lnphi - e * Math.LN10);
  if (m >= 9.95) { m = 1; e += 1; }
  const ee = "−" + Math.abs(e);
  return mode === "html" ? `${m.toFixed(1)}×10<sup>${ee}</sup>` : `${m.toFixed(1)}×10^{${ee}}`;
}

function render({ model, el }) {
  const get = (k, d) => { try { const v = model.get(k); return v === undefined || v === null ? d : v; } catch (e) { return d; } };

  const style = html("style", null, el); style.textContent = CSS;
  const root = html("div", "fh-root", el);
  root.setAttribute("data-prevent-swipe", "");
  root.style.fontSize = get("fontSize", "15px");

  const clamp = (x, a, b) => Math.max(a, Math.min(b, x));
  let N = clamp(Math.round(+get("N", 100) || 100), 1, NMAX);
  let chi = clamp(+get("chi", 0.8) || 0.8, CHIMIN, CHIMAX);
  let phi = clamp(+get("phi", 0.1) || 0.1, 0.005, 0.995);

  // controls
  const controls = html("div", "fh-controls", root);
  const slider = (label, min, max, step, value) => {
    const box = html("label", "fh-slider", controls);
    html("span", null, box).innerHTML = label;
    const input = html("input", null, box); input.type = "range"; input.min = min; input.max = max; input.step = step; input.value = value;
    const val = html("span", "fh-val", box);
    input.addEventListener("change", () => input.blur());
    return { input, val };
  };
  const sN = slider("chain length N", 0, 3, 0.01, Math.log10(N));
  const sC = slider("interaction χ", CHIMIN, CHIMAX, 0.005, chi);
  const sP = slider("composition φ", 0.005, 0.995, 0.005, phi);
  const btns = html("div", "fh-btns", controls);
  const button = (label, fn) => {
    const b = html("button", "fh-btn", btns); b.type = "button"; b.innerHTML = label;
    b.addEventListener("click", () => { b.blur(); fn(); sync(); curves(); update(); });
  };
  button("critical point", () => { const c = criticalPoint(N); chi = clamp(c.chi, CHIMIN, CHIMAX); phi = clamp(c.phi, 0.005, 0.995); });
  button("N = 1", () => { N = 1; });
  button("N = 100", () => { N = 100; });
  const sync = () => { sN.input.value = Math.log10(N); sC.input.value = chi; sP.input.value = phi; };

  const plot = svg("svg", { viewBox: `0 0 ${W} ${H}`, class: "fh-plot", role: "img",
    "aria-label": "Flory-Huggins free energy with its common tangent, the phase diagram, and a sample with its two phases" }, root);
  const lab = (x, y, s, o = {}, parent = plot) => { const e = svg("text", Object.assign({ x, y, "font-size": 15 }, o), parent); rich(e, String(s)); return e; };
  const muted = "fill: var(--fh-muted)";

  // panel A: free energy minus the tangent line
  const XA = (p) => AL + p * (AR - AL);
  svg("rect", { x: AL, y: PT, width: AR - AL, height: PB - PT, fill: "none", stroke: "var(--fh-grid)" }, plot);
  for (const v of [0, 0.5, 1]) lab(XA(v), PB + 20, v, { "text-anchor": "middle", style: muted });
  lab((AL + AR) / 2, PB + 42, "polymer volume fraction φ", { "text-anchor": "middle", style: muted });
  const titleA = lab(AL, PT - 12, "", { "font-weight": 600 });
  const zeroA = svg("line", { x1: AL, x2: AR, stroke: "var(--fh-muted)", "stroke-dasharray": "5 4" }, plot);
  const fCurve = svg("path", { fill: "none", stroke: "var(--fh-fg)", "stroke-width": 2.6, "stroke-linejoin": "round", "clip-path": "url(#fh-clipA)" }, plot);
  const defs = svg("defs", {}, plot);
  const clipA = svg("clipPath", { id: "fh-clipA" }, defs);
  svg("rect", { x: AL, y: PT, width: AR - AL, height: PB - PT }, clipA);
  const marksA = svg("g", {}, plot);

  // panel B: phase diagram, chi upward
  const XB = (p) => BL + p * (BR - BL), YB = (c) => PB - (c - CHIMIN) / (CHIMAX - CHIMIN) * (PB - PT);
  const unstArea = svg("path", { fill: "var(--fh-unst)", stroke: "none" }, plot);
  const metaArea = svg("path", { fill: "var(--fh-meta)", stroke: "none", "fill-rule": "evenodd" }, plot);
  svg("rect", { x: BL, y: PT, width: BR - BL, height: PB - PT, fill: "none", stroke: "var(--fh-grid)" }, plot);
  for (const v of [0, 0.5, 1]) lab(XB(v), PB + 20, v, { "text-anchor": "middle", style: muted });
  for (const v of [0.5, 1, 2, 3]) {
    lab(BL - 8, YB(v) + 5, v, { "text-anchor": "end", style: muted });
    svg("line", { x1: BL, x2: BL + 5, y1: YB(v), y2: YB(v), stroke: "var(--fh-muted)" }, plot);
  }
  lab((BL + BR) / 2, PB + 42, "polymer volume fraction φ", { "text-anchor": "middle", style: muted });
  lab(BL, PT - 12, "phase diagram: χ against φ", { "font-weight": 600 });
  const e0 = lab(BL - 44, (PT + PB) / 2, "χ", { "text-anchor": "middle", style: muted });
  e0.setAttribute("transform", `rotate(-90 ${BL - 44} ${(PT + PB) / 2})`);
  const spinCurve = svg("path", { fill: "none", stroke: "var(--fh-red)", "stroke-width": 2, "stroke-dasharray": "6 4" }, plot);
  const binCurve = svg("path", { fill: "none", stroke: "var(--fh-teal)", "stroke-width": 2.8, "stroke-linejoin": "round" }, plot);
  lab(XB(0.42), PT + 22, "two phases", { "text-anchor": "middle", style: muted, "font-size": 14 });
  lab(BR - 6, PB - 10, "one phase", { "text-anchor": "end", style: muted, "font-size": 14 });
  const marksB = svg("g", {}, plot);

  // panel C: the sample
  lab((CL + CR) / 2, PT - 12, "in the tube", { "text-anchor": "middle", "font-weight": 600 });
  const tube = svg("g", {}, plot);

  const status = html("div", "fh-status", root);
  if (get("status", true) === false) status.style.display = "none";
  const note = html("div", "fh-note", root);
  if (get("note", true) === false) note.style.display = "none";
  note.innerHTML = "Left: the free energy of mixing with a straight line subtracted, so that the common tangent is horizontal. " +
    "Middle: binodal (solid), spinodal (dashed) and critical point; the dot is the sample. Right: the coexisting phases, " +
    "with volumes from the lever rule. χ grows as the solvent gets poorer, which for most polymers means colder.";

  // binodal and spinodal curves depend on N only
  function curves() {
    const c = criticalPoint(N), K = 70, left = [], right = [];
    for (let k = 1; k <= K; k++) {
      const x = c.chi + (CHIMAX - c.chi) * (k / K) * (k / K), b = binodal(x, N);
      if (b) { left.push([Math.max(b.phi1, 0), x]); right.push([b.phi2, x]); }
    }
    const pt = (p) => XB(p[0]).toFixed(1) + "," + YB(p[1]).toFixed(1);
    const bin = [...left.slice().reverse(), [c.phi, c.chi], ...right];
    binCurve.setAttribute("d", "M" + bin.map(pt).join("L"));
    const sl = [], sr = [];
    for (let k = 1; k <= K; k++) {
      const x = c.chi + (CHIMAX - c.chi) * (k / K) * (k / K), s = spinodal(x, N);
      if (s) { sl.push([s[0], x]); sr.push([s[1], x]); }
    }
    const spin = [...sl.slice().reverse(), [c.phi, c.chi], ...sr];
    spinCurve.setAttribute("d", "M" + spin.map(pt).join("L"));
    unstArea.setAttribute("d", "M" + spin.map(pt).join("L") + "Z");
    metaArea.setAttribute("d", "M" + bin.map(pt).join("L") + "Z M" + spin.map(pt).join("L") + "Z");
  }

  function update() {
    sN.val.textContent = N; sC.val.textContent = chi.toFixed(2); sP.val.textContent = phi.toFixed(3);
    const c = criticalPoint(N), b = binodal(chi, N), sp = b ? spinodal(chi, N) : null;
    const region = !b || phi <= b.phi1 || phi >= b.phi2 ? "one phase" : sp && phi > sp[0] && phi < sp[1] ? "unstable" : "metastable";

    // panel A: subtract the common tangent (two phases possible) or the tangent at the critical composition
    const p0 = b ? b.phi2 : c.phi, m0 = slope(p0, chi, N), f0 = freeEnergy(p0, chi, N);
    const g = (p) => freeEnergy(p, chi, N) - f0 - m0 * (p - p0);
    let top;
    if (b) { top = 0; for (let i = 1; i < 200; i++) { const p = b.phi1 + (b.phi2 - b.phi1) * i / 200; top = Math.max(top, g(p)); } top *= 2.6; }
    else top = Math.max(g(0.5 * (c.phi + 1)), g(0.5 * c.phi)) * 1.6;
    top = Math.max(top, 1e-6);
    const bottom = -0.12 * top, YA = (v) => PB - (v - bottom) / (top - bottom) * (PB - PT);
    let d = "";
    for (let i = 0; i <= 400; i++) {
      const p = Math.min(1 - 1e-9, Math.max(1e-9, i / 400));
      d += (i ? "L" : "M") + XA(p).toFixed(1) + "," + Math.max(-2000, Math.min(2000, YA(g(p)))).toFixed(1);
    }
    fCurve.setAttribute("d", d);
    zeroA.setAttribute("y1", YA(0)); zeroA.setAttribute("y2", YA(0));
    rich(titleA, b ? "f(φ) minus the common tangent, in k_{B}T" : "f(φ) minus its tangent at φ_{c}, in k_{B}T");
    marksA.textContent = "";
    if (b) {
      svg("line", { x1: XA(b.phi1), x2: XA(b.phi2), y1: YA(0), y2: YA(0), stroke: "var(--fh-teal)", "stroke-width": 2.6 }, marksA);
      for (const p of [b.phi1, b.phi2]) svg("circle", { cx: XA(p), cy: YA(0), r: 6.5, fill: "var(--fh-teal)" }, marksA);
      for (const p of sp) svg("rect", { x: XA(p) - 5, y: YA(g(p)) - 5, width: 10, height: 10, fill: "var(--fh-card)", stroke: "var(--fh-red)", "stroke-width": 2.2 }, marksA);
    }
    const gy = Math.min(g(phi), top);
    if (region !== "one phase") {
      svg("line", { x1: XA(phi), x2: XA(phi), y1: YA(gy), y2: YA(0) - 8, stroke: "var(--fh-orange)", "stroke-width": 2.4 }, marksA);
      svg("path", { d: `M${XA(phi) - 6},${YA(0) - 10}L${XA(phi) + 6},${YA(0) - 10}L${XA(phi)},${YA(0) - 1}Z`, fill: "var(--fh-orange)" }, marksA);
      lab(XA(phi) + 9, (YA(gy) + YA(0)) / 2 + 5, "gain", { style: "fill: var(--fh-orange)", "font-weight": 600, "font-size": 14 }, marksA);
    }
    svg("circle", { cx: XA(phi), cy: YA(gy), r: 7, fill: "var(--fh-red)", stroke: "var(--fh-card)", "stroke-width": 1.5 }, marksA);

    // panel B
    marksB.textContent = "";
    if (b) svg("line", { x1: XB(b.phi1), x2: XB(b.phi2), y1: YB(chi), y2: YB(chi), stroke: "var(--fh-teal)", "stroke-width": 1.8 }, marksB);
    if (b) for (const p of [b.phi1, b.phi2]) svg("circle", { cx: XB(p), cy: YB(chi), r: 5.5, fill: "var(--fh-teal)" }, marksB);
    svg("circle", { cx: XB(c.phi), cy: YB(c.chi), r: 5, fill: "var(--fh-fg)" }, marksB);
    svg("circle", { cx: XB(phi), cy: YB(chi), r: 7, fill: "var(--fh-red)", stroke: "var(--fh-card)", "stroke-width": 1.5 }, marksB);

    // panel C: the tube
    tube.textContent = "";
    const x = b && region !== "one phase" ? leverRule(phi, b.phi1, b.phi2) : 0, hTube = PB - PT;
    const shade = (p) => (0.06 + 0.9 * p).toFixed(3);
    if (region === "one phase") {
      svg("rect", { x: CL, y: PT, width: CR - CL, height: hTube, fill: "var(--fh-teal)", "fill-opacity": shade(phi) }, tube);
      lab((CL + CR) / 2, (PT + PB) / 2 + 5, "φ = " + phi.toFixed(3), { "text-anchor": "middle", "font-weight": 600, "font-size": 14 }, tube);
    } else {
      const yd = PB - Math.max(x * hTube, 3);
      svg("rect", { x: CL, y: PT, width: CR - CL, height: yd - PT, fill: "var(--fh-teal)", "fill-opacity": shade(b.phi1) }, tube);
      svg("rect", { x: CL, y: yd, width: CR - CL, height: PB - yd, fill: "var(--fh-teal)", "fill-opacity": shade(b.phi2) }, tube);
      svg("line", { x1: CL, x2: CR, y1: yd, y2: yd, stroke: "var(--fh-fg)", "stroke-width": 1.2 }, tube);
      lab((CL + CR) / 2, Math.min((PT + yd) / 2 + 5, yd - 8), "dilute " + small(b.lnphi1, "svg"), { "text-anchor": "middle", "font-size": 14, "font-weight": 600 }, tube);
      const inside = PB - yd > 26;
      lab((CL + CR) / 2, inside ? (yd + PB) / 2 + 5 : yd - 26, "dense " + b.phi2.toFixed(2), { "text-anchor": "middle", "font-size": 14, "font-weight": 600 }, tube);
    }
    svg("rect", { x: CL, y: PT, width: CR - CL, height: hTube, fill: "none", stroke: "var(--fh-fg)", "stroke-width": 1.6 }, tube);
    lab((CL + CR) / 2, PB + 20, region === "one phase" ? "one phase" : region, { "text-anchor": "middle", "font-weight": 600,
      style: region === "one phase" ? muted : `fill: var(--fh-${region === "unstable" ? "red" : "orange"})` }, tube);
    lab((CL + CR) / 2, PB + 42, region === "one phase" ? "" : region === "unstable" ? "spinodal decomposition" : "needs nucleation",
      { "text-anchor": "middle", style: muted, "font-size": 13 }, tube);

    // verdict
    let v;
    if (!b) v = `χ is below χ<sub>c</sub>: the free energy is convex and every composition is a single phase.`;
    else if (region === "one phase") v = `Outside the binodal: one phase. Two phases would coexist between φ = ${small(b.lnphi1, "html")} and ${b.phi2.toFixed(2)}.`;
    else v = `${region === "unstable" ? "Inside the spinodal: unstable." : "Between binodal and spinodal: metastable."} At equilibrium a dense phase, φ = ${b.phi2.toFixed(2)}, fills ${(100 * x).toFixed(x < 0.1 ? 1 : 0)}% of the volume; the dilute phase has φ = ${small(b.lnphi1, "html")}.`;
    status.innerHTML = `N = ${N} &nbsp; χ = ${chi.toFixed(2)} (χ<sub>c</sub> = ${c.chi.toFixed(3)}) &nbsp; φ = ${phi.toFixed(3)} (φ<sub>c</sub> = ${c.phi.toFixed(3)})<br>${v}`;
  }

  sN.input.addEventListener("input", () => { N = clamp(Math.round(Math.pow(10, +sN.input.value)), 1, NMAX); curves(); update(); });
  sC.input.addEventListener("input", () => { chi = +sC.input.value; update(); });
  sP.input.addEventListener("input", () => { phi = +sP.input.value; update(); });

  const html0 = typeof document !== "undefined" ? document.documentElement : null;
  const syncDark = () => {
    const dark = !!html0 && html0.classList.contains("dark");
    if (dark !== root.classList.contains("fh-dark")) root.classList.toggle("fh-dark", dark);
  };
  const obs = html0 && typeof MutationObserver !== "undefined" ? new MutationObserver(syncDark) : null;
  if (obs) obs.observe(html0, { attributes: true, attributeFilter: ["class"] });

  syncDark();
  curves();
  update();
  return () => { if (obs) obs.disconnect(); };
}

export default { render };
export { freeEnergy, slope, slopeLog, intercept, curvature, criticalPoint, spinodal, spinodalChi, binodal, leverRule, classify };
