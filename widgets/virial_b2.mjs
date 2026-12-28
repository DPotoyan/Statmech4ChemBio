// The second virial coefficient as the difference of two areas: the repulsive core against the attractive well.
//
//   B_2(T) = -2 pi int_0^inf [exp(-u(r)/k_B T) - 1] r^2 dr,   in units of b = 2 pi sigma^3 / 3:
//   B_2/b  = int_0^inf g(x) dx,   g(x) = -3 [exp(-u(x)/T*) - 1] x^2,   x = r/sigma,   T* = k_B T / epsilon
// Two potentials:
//   sw : hard core of diameter sigma, square well of depth epsilon from sigma to alpha sigma.
//        B_2/b = 1 - (alpha^3 - 1)(exp(1/T*) - 1); Boyle temperature T* = 1/ln[alpha^3/(alpha^3 - 1)].
//   lj : Lennard-Jones, u = 4 epsilon (x^-12 - x^-6), integrated numerically; Boyle temperature T* = 3.418.
// Left: the integrand g(x). The area above zero (orange) is the core and raises B_2; the area below zero (teal) is
// the well and lowers it. Right: B_2/b against T* (teal), the high-temperature form 1 - a/(b k_B T) of van der
// Waals (red dashed), the Boyle temperature (black point) and the current temperature (orange point).
//
// anywidget shape, export default { render({ model, el }) }, reading only model.get. No dependencies.
// Model keys, optional: fontSize (CSS size), potential ("lj" or "sw", default "lj"), T (k_B T/epsilon, 0.6 to 8,
// default 1.5), range (alpha of the square well, 1.1 to 2, default 1.5), note (false hides the caption).

const TEAL = "#107895", CARDINAL = "#C8102E", ORANGE = "#e07b00";
const SVGNS = "http://www.w3.org/2000/svg";
const TMIN = 0.6, TMAX = 8, XMAX = 3;

const uLJ = (x) => { const s = 1 / (x * x * x), s2 = s * s; return 4 * (s2 * s2 - s2); };

// integrand of B_2/b at x = r/sigma
function integrand(pot, x, T, alpha) {
  if (pot === "sw") return x < 1 ? 3 * x * x : x < alpha ? -3 * Math.expm1(1 / T) * x * x : 0;
  return x < 0.3 ? 3 * x * x : -3 * Math.expm1(-uLJ(x) / T) * x * x;
}
// core (positive) and well (negative) parts of B_2/b
function areas(pot, T, alpha) {
  if (pot === "sw") return { core: 1, well: -(alpha ** 3 - 1) * Math.expm1(1 / T) };
  let core = 0, well = 0;
  const n = 4000, x1 = 14, h = x1 / n;
  for (let i = 0; i < n; i++) {
    const g = integrand("lj", (i + 0.5) * h, T, alpha) * h;
    if (g > 0) core += g; else well += g;
  }
  well += -4 / (T * x1 ** 3);                                       // tail beyond x1, where f ~ 4/(T x^6)
  return { core, well };
}
const b2 = (pot, T, alpha) => { const a = areas(pot, T, alpha); return a.core + a.well; };
// a/(b epsilon) of the high-temperature form B_2 = b - a/k_B T
const aOverB = (pot, alpha) => (pot === "sw" ? alpha ** 3 - 1 : 8 / 3);
function boyle(pot, alpha) {
  if (pot === "sw") return 1 / Math.log(alpha ** 3 / (alpha ** 3 - 1));
  let lo = 2, hi = 5;
  for (let i = 0; i < 40; i++) { const m = 0.5 * (lo + hi); if (b2("lj", m, alpha) < 0) lo = m; else hi = m; }
  return 0.5 * (lo + hi);
}

const W = 1000, H = 390, L0 = 78, L1 = 480, R0 = 588, R1 = 975, PT = 20, PB = 330;

const CSS = `
.vb-root { --vb-fg: #212529; --vb-muted: #6c757d; --vb-border: #ced4da; --vb-btn: #f8f9fa; --vb-card: #ffffff;
  --vb-teal: ${TEAL}; --vb-orange: ${ORANGE}; --vb-red: ${CARDINAL}; --vb-on: #e7f1f4;
  color: var(--vb-fg); background: var(--vb-card); border: 1px solid var(--vb-border); border-radius: 10px;
  padding: 0.7em 1em; text-align: left; line-height: 1.4; letter-spacing: normal; font-family: inherit;
  box-sizing: border-box; max-width: 100%; margin: 0.6em 0 1.2em; }
.vb-root.vb-dark { --vb-fg: #e9ecef; --vb-muted: #adb5bd; --vb-border: #495057; --vb-btn: #2b3035; --vb-card: #1e2125;
  --vb-teal: #45a9c6; --vb-orange: #f59f3a; --vb-red: #f05d6f; --vb-on: #1f3a44; }
.vb-controls { display: flex; flex-wrap: wrap; align-items: center; gap: 0.4em 1.4em; margin: 0 0 0.4em; }
.vb-btns { display: flex; flex-wrap: wrap; align-items: center; gap: 0.35em; }
.vb-btn { font: inherit; color: var(--vb-fg); background: var(--vb-btn); border: 1px solid var(--vb-border);
  border-radius: 999px; padding: 0.12em 0.75em; cursor: pointer; line-height: 1.5; margin: 0; }
.vb-btn:hover { border-color: ${TEAL}; }
.vb-btn.vb-active { border-color: var(--vb-teal); background: var(--vb-on); font-weight: 600; }
.vb-slider { display: flex; align-items: center; gap: 0.5em; }
.vb-slider input { width: 10em; accent-color: ${TEAL}; }
.vb-slider .vb-val { min-width: 3.4em; font-variant-numeric: tabular-nums; }
.vb-plot { display: block; width: 100%; height: auto; }
.vb-plot text { font-family: inherit; fill: var(--vb-fg); }
.vb-status { font-weight: 600; margin: 0.2em 0 0; min-height: 2.9em; font-variant-numeric: tabular-nums; }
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
const signed = (x, d = 2) => (x < 0 ? "−" : "+") + Math.abs(x).toFixed(d);

function render({ model, el }) {
  const get = (k, d) => { try { const v = model.get(k); return v === undefined || v === null ? d : v; } catch (e) { return d; } };

  const style = html("style", null, el); style.textContent = CSS;
  const root = html("div", "vb-root", el);
  root.setAttribute("data-prevent-swipe", "");
  root.style.fontSize = get("fontSize", "15px");

  let pot = get("potential", "lj") === "sw" ? "sw" : "lj";
  let T = Math.max(TMIN, Math.min(TMAX, +get("T", 1.5)));
  let alpha = Math.max(1.1, Math.min(2, +get("range", 1.5)));

  // controls
  const controls = html("div", "vb-controls", root);
  const gP = html("div", "vb-btns", controls), bP = {};
  const button = (parent, text, fn) => { const b = html("button", "vb-btn", parent, text); b.type = "button"; b.addEventListener("click", () => { b.blur(); fn(); }); return b; };
  bP.lj = button(gP, "Lennard-Jones", () => { pot = "lj"; curveKey = ""; draw(); });
  bP.sw = button(gP, "square well", () => { pot = "sw"; curveKey = ""; draw(); });
  const slider = (label, min, max, step, value, fn) => {
    const wrap = html("label", "vb-slider", controls);
    html("span", null, wrap, label);
    const s = html("input", null, wrap); s.type = "range"; s.min = min; s.max = max; s.step = step; s.value = value;
    const v = html("span", "vb-val", wrap);
    s.addEventListener("input", () => { fn(+s.value); draw(); });
    return { wrap, s, v };
  };
  const sT = slider("temperature kT/ε", TMIN, TMAX, 0.02, T, (x) => { T = x; });
  const sA = slider("well range α", 1.1, 2, 0.01, alpha, (x) => { alpha = x; curveKey = ""; });

  // plots
  const plot = svg("svg", { viewBox: `0 0 ${W} ${H}`, class: "vb-plot", role: "img",
    "aria-label": "Integrand of the second virial coefficient, and the second virial coefficient against temperature" }, root);
  const clipL = "vb-cl-" + Math.random().toString(36).slice(2, 8), clipR = clipL + "r";
  const defs = svg("defs", {}, plot);
  svg("rect", { x: L0, y: PT, width: L1 - L0, height: PB - PT }, svg("clipPath", { id: clipL }, defs));
  svg("rect", { x: R0, y: PT, width: R1 - R0, height: PB - PT }, svg("clipPath", { id: clipR }, defs));
  const xL = (x) => L0 + (x / XMAX) * (L1 - L0);
  const xR = (t) => R0 + ((t - 0) / TMAX) * (R1 - R0);
  const B0 = -5, B1 = 1.6, yR = (b) => PB - ((b - B0) / (B1 - B0)) * (PB - PT);

  for (const [a, b] of [[L0, L1], [R0, R1]]) {
    svg("line", { x1: a, x2: b, y1: PB, y2: PB, stroke: "var(--vb-muted)" }, plot);
    svg("line", { x1: a, x2: a, y1: PT, y2: PB, stroke: "var(--vb-muted)" }, plot);
  }
  [0, 1, 2, 3].forEach((x) => {
    svg("line", { x1: xL(x), x2: xL(x), y1: PB, y2: PB + 6, stroke: "var(--vb-muted)" }, plot);
    svg("text", { x: xL(x), y: PB + 25, "font-size": 18, "text-anchor": "middle", style: "fill: var(--vb-muted)" }, plot).textContent = x;
  });
  [0, 2, 4, 6, 8].forEach((t) => {
    svg("line", { x1: xR(t), x2: xR(t), y1: PB, y2: PB + 6, stroke: "var(--vb-muted)" }, plot);
    svg("text", { x: xR(t), y: PB + 25, "font-size": 18, "text-anchor": "middle", style: "fill: var(--vb-muted)" }, plot).textContent = t;
  });
  [-4, -2, 0, 1].forEach((b) => {
    svg("line", { x1: R0 - 6, x2: R0, y1: yR(b), y2: yR(b), stroke: "var(--vb-muted)" }, plot);
    svg("text", { x: R0 - 10, y: yR(b) + 6, "font-size": 18, "text-anchor": "end", style: "fill: var(--vb-muted)" }, plot).textContent = b < 0 ? "−" + -b : b;
  });
  svg("text", { x: (L0 + L1) / 2, y: H - 6, "font-size": 18, "text-anchor": "middle", style: "fill: var(--vb-muted)" }, plot).textContent = "distance r/σ";
  svg("text", { x: (R0 + R1) / 2, y: H - 6, "font-size": 18, "text-anchor": "middle", style: "fill: var(--vb-muted)" }, plot).textContent = "temperature kT/ε";
  svg("text", { x: 22, y: (PT + PB) / 2, "font-size": 18, "text-anchor": "middle", style: "fill: var(--vb-muted)",
    transform: `rotate(-90 22 ${(PT + PB) / 2})` }, plot).textContent = "integrand of B₂/b";
  svg("text", { x: R0 - 52, y: (PT + PB) / 2, "font-size": 18, "text-anchor": "middle", style: "fill: var(--vb-muted)",
    transform: `rotate(-90 ${R0 - 52} ${(PT + PB) / 2})` }, plot).textContent = "B₂/b";

  const gL = svg("g", { "clip-path": `url(#${clipL})` }, plot), gR = svg("g", { "clip-path": `url(#${clipR})` }, plot);
  const zeroL = svg("line", { x1: L0, x2: L1, stroke: "var(--vb-muted)", "stroke-dasharray": "3 4" }, gL);
  const coreArea = svg("path", { fill: "var(--vb-orange)", "fill-opacity": 0.35, stroke: "none" }, gL);
  const wellArea = svg("path", { fill: "var(--vb-teal)", "fill-opacity": 0.35, stroke: "none" }, gL);
  const gCurve = svg("path", { fill: "none", stroke: "var(--vb-fg)", "stroke-width": 2.4 }, gL);
  const coreLab = svg("text", { "font-size": 18, "text-anchor": "middle", "font-weight": 600, style: "fill: var(--vb-orange)" }, plot);
  const wellLab = svg("text", { "font-size": 18, "text-anchor": "middle", "font-weight": 600, style: "fill: var(--vb-teal)" }, plot);

  svg("line", { x1: R0, x2: R1, y1: yR(0), y2: yR(0), stroke: "var(--vb-muted)", "stroke-dasharray": "3 4" }, gR);
  const vdw = svg("path", { fill: "none", stroke: "var(--vb-red)", "stroke-width": 2, "stroke-dasharray": "7 5" }, gR);
  const bCurve = svg("path", { fill: "none", stroke: "var(--vb-teal)", "stroke-width": 3 }, gR);
  const boyleDot = svg("circle", { r: 6, fill: "var(--vb-fg)" }, gR);
  const curDot = svg("circle", { r: 8, fill: "var(--vb-orange)", stroke: "var(--vb-card)", "stroke-width": 2 }, gR);
  const boyleLab = svg("text", { "font-size": 17, "text-anchor": "middle" }, plot);
  const vdwLab = svg("text", { x: xR(4.6), y: yR(-2.2), "font-size": 17, "text-anchor": "start", style: "fill: var(--vb-red)" }, plot);
  vdwLab.textContent = "1 − a/bkT";

  const status = html("div", "vb-status", root);
  if (get("note", true) === false) status.style.display = "none";

  let curveKey = "", TB = 0;
  function drawCurve() {
    const key = pot + alpha.toFixed(2);
    if (key === curveKey) return;
    curveKey = key;
    const n = 110, pts = [], vd = [], ab = aOverB(pot, alpha);
    for (let i = 0; i <= n; i++) {
      const t = TMIN + (TMAX - TMIN) * i / n;
      pts.push((i ? "L" : "M") + xR(t).toFixed(1) + "," + yR(Math.max(B0 - 2, b2(pot, t, alpha))).toFixed(1));
      vd.push((i ? "L" : "M") + xR(t).toFixed(1) + "," + yR(Math.max(B0 - 2, 1 - ab / t)).toFixed(1));
    }
    bCurve.setAttribute("d", pts.join("")); vdw.setAttribute("d", vd.join(""));
    TB = boyle(pot, alpha);
    const shown = TB <= TMAX;
    boyleDot.style.display = shown ? "" : "none"; boyleLab.style.display = shown ? "" : "none";
    boyleDot.setAttribute("cx", xR(TB).toFixed(1)); boyleDot.setAttribute("cy", yR(0).toFixed(1));
    boyleLab.setAttribute("x", Math.min(R1 - 70, xR(TB) + 14).toFixed(1)); boyleLab.setAttribute("y", (yR(0) + 26).toFixed(1));
    boyleLab.textContent = `Boyle: ${TB.toFixed(2)}`;
  }

  function draw() {
    bP.lj.classList.toggle("vb-active", pot === "lj"); bP.sw.classList.toggle("vb-active", pot === "sw");
    sA.wrap.style.opacity = pot === "sw" ? 1 : 0.4; sA.s.disabled = pot !== "sw";
    sT.v.textContent = T.toFixed(2); sA.v.textContent = pot === "sw" ? alpha.toFixed(2) : "none";
    drawCurve();

    // left: the integrand and its two areas; y range fixed by the coldest temperature shown for this potential
    const n = 600, xs = [], gs = [];
    for (let i = 0; i <= n; i++) { const x = XMAX * i / n; xs.push(x); gs.push(integrand(pot, x, T, alpha)); }
    const lo = Math.min(-1.5, ...gs) * 1.08, hi = 3.4;
    const yL = (g) => PB - ((g - lo) / (hi - lo)) * (PB - PT);
    zeroL.setAttribute("y1", yL(0)); zeroL.setAttribute("y2", yL(0));
    let d = "", dc = `M${xL(0)},${yL(0)}`, dw = "";
    let wStarted = false, xc1 = 0;
    for (let i = 0; i <= n; i++) {
      const X = xL(xs[i]).toFixed(1), Y = yL(gs[i]).toFixed(1);
      // a vertical step where the square well switches on or off
      if (i && Math.abs(gs[i] - gs[i - 1]) > 0.5 && pot === "sw") d += `L${X},${yL(gs[i - 1]).toFixed(1)}`;
      d += (i ? "L" : "M") + X + "," + Y;
      if (gs[i] > 0) { dc += `L${X},${Y}`; xc1 = xs[i]; }
      if (gs[i] < 0) {
        if (!wStarted) { dw += `M${X},${yL(0)}`; wStarted = true; }
        dw += `L${X},${Y}`;
      }
    }
    dc += `L${xL(xc1).toFixed(1)},${yL(0)}Z`;
    if (wStarted) dw += `L${xL(XMAX)},${yL(0)}Z`;
    gCurve.setAttribute("d", d); coreArea.setAttribute("d", dc); wellArea.setAttribute("d", dw);

    const a = areas(pot, T, alpha), B = a.core + a.well;
    coreLab.setAttribute("x", xL(0.45)); coreLab.setAttribute("y", yL(2.55));
    coreLab.textContent = `core ${signed(a.core)}`;
    wellLab.setAttribute("x", xL(2.2)); wellLab.setAttribute("y", yL(1.1));
    wellLab.textContent = `well ${signed(a.well)}`;

    curDot.setAttribute("cx", xR(T).toFixed(1)); curDot.setAttribute("cy", yR(Math.max(B0, B)).toFixed(1));
    const near = Math.abs(B) < 0.04;
    const what = near ? "The two areas cancel: this is the Boyle temperature, and the gas is ideal to second order."
      : B < 0 ? "The well outweighs the core: the pressure is below that of an ideal gas."
        : "The core outweighs the well: the pressure is above that of an ideal gas.";
    status.innerHTML = `B<sub>2</sub>/b = ${signed(a.core)} ${signed(a.well).replace("−", "− ").replace("+", "+ ")} = ${signed(B)} at kT = ${T.toFixed(2)} ε. ${what}`;
  }

  const html0 = typeof document !== "undefined" ? document.documentElement : null;
  const syncDark = () => {
    const dark = !!html0 && html0.classList.contains("dark");
    if (dark !== root.classList.contains("vb-dark")) root.classList.toggle("vb-dark", dark);
  };
  const obs = html0 && typeof MutationObserver !== "undefined" ? new MutationObserver(syncDark) : null;
  if (obs) obs.observe(html0, { attributes: true, attributeFilter: ["class"] });

  syncDark();
  draw();
  return () => { if (obs) obs.disconnect(); };
}

export default { render };
export { b2, boyle, areas };
