// The Legendre transform as a sliding tangent line.
//
// A convex curve f(x) can be stored as points (x, f) or as the family of its tangent lines, each fixed by a slope
// p = f'(x) and an intercept f - p x. Convention used here and on the page: g(p) = p x - f(x), taken at the point
// where f'(x) = p, so the intercept of the tangent is -g(p). Thermodynamic potentials are the intercept itself:
// F(T) = E - T S = -g(T).
// Left: the curve, the tangent at the chosen point and its intercept on the vertical axis. Right: g against the slope,
// with the part already visited drawn solid, so the transform is traced out as the point moves.
// Four curves: x^2/2 (its own transform), e^x and x ln x - x (each other's transform), and the entropy dependence of
// the energy of a photon gas, E(S) = (3/4) S^(4/3), whose slope is T and whose intercept is F = -T^4/4.
//
// anywidget shape, export default { render({ model, el }) }, reading only model.get. No dependencies.
// Model keys, optional: fontSize (CSS size), fn ("quad", "exp", "xlnx" or "photon"), x (the starting point),
// status and note (false hides the verdict or the description).

const TEAL = "#107895", CARDINAL = "#C8102E", ORANGE = "#e07b00";
const SVGNS = "http://www.w3.org/2000/svg";

const FUNCS = {
  quad: { label: "x²/2", formula: "f(x) = x²/2", gFormula: "g(p) = p²/2", f: (x) => 0.5 * x * x, df: (x) => x,
    g: (p) => 0.5 * p * p, dom: [-2.5, 2.5], view: { x: [-2.7, 2.7], y: [-3.3, 3.5], p: [-2.7, 2.7], g: [-0.3, 3.4] },
    start: 1.2, xName: "x", pName: "p", fName: "f" },
  exp: { label: "e<sup>x</sup>", formula: "f(x) = e<sup>x</sup>", gFormula: "g(p) = p ln p − p", f: (x) => Math.exp(x),
    df: (x) => Math.exp(x), g: (p) => p * Math.log(p) - p, dom: [-2, 1.6],
    view: { x: [-2.2, 1.8], y: [-3.3, 5.3], p: [-0.3, 5.2], g: [-1.3, 3.2] }, start: 0.5, xName: "x", pName: "p", fName: "f" },
  xlnx: { label: "x ln x − x", formula: "f(x) = x ln x − x", gFormula: "g(p) = e<sup>p</sup>", f: (x) => x * Math.log(x) - x,
    df: (x) => Math.log(x), g: (p) => Math.exp(p), dom: [0.05, 4],
    view: { x: [-0.3, 4.2], y: [-4.3, 1.9], p: [-3.2, 1.6], g: [-0.3, 4.3] }, start: 2, xName: "x", pName: "p", fName: "f" },
  photon: { label: "photon gas E(S)", formula: "E(S) = ¾ S<sup>4/3</sup>", gFormula: "g(T) = T<sup>4</sup>/4, so F(T) = −T<sup>4</sup>/4",
    f: (x) => 0.75 * Math.pow(x, 4 / 3), df: (x) => Math.cbrt(x), g: (p) => 0.25 * p ** 4, dom: [0.02, 4],
    view: { x: [-0.3, 4.2], y: [-1.9, 5.1], p: [-0.1, 1.7], g: [-0.15, 1.75] }, start: 1.5, xName: "S", pName: "T", fName: "E" },
};
const ORDER = ["quad", "exp", "xlnx", "photon"];

// the tangent to F at x: slope, intercept and the transform g = p x - f = -intercept
function tangent(F, x) {
  const p = F.df(x), fx = F.f(x), intercept = fx - p * x;
  return { x, p, f: fx, intercept, g: -intercept };
}

// the transform by brute force, g(p) = max over x in [lo, hi] of p x - f(x); needs no derivative
function legendreNumeric(f, lo, hi, p, n = 4000) {
  let best = -Infinity;
  for (let i = 0; i <= n; i++) {
    const x = lo + (hi - lo) * i / n, v = p * x - f(x);
    if (v > best) best = v;
  }
  return best;
}

const W = 1000, H = 400, PL = 58, PR = 560, QL = 668, QR = 982, PT = 24, PB = 356;

const CSS = `
.lt-root { --lt-fg: #212529; --lt-muted: #6c757d; --lt-border: #ced4da; --lt-btn: #f8f9fa; --lt-card: #ffffff;
  --lt-teal: ${TEAL}; --lt-orange: ${ORANGE}; --lt-red: ${CARDINAL}; --lt-on: #e7f1f4; --lt-grid: #e9ecef;
  color: var(--lt-fg); background: var(--lt-card); border: 1px solid var(--lt-border); border-radius: 10px;
  padding: 0.7em 1em; text-align: left; line-height: 1.4; letter-spacing: normal; font-family: inherit;
  box-sizing: border-box; max-width: 100%; margin: 0.6em 0 1.2em; }
.lt-root.lt-dark { --lt-fg: #e9ecef; --lt-muted: #adb5bd; --lt-border: #495057; --lt-btn: #2b3035; --lt-card: #1e2125;
  --lt-teal: #45a9c6; --lt-orange: #f59f3a; --lt-red: #f05d6f; --lt-on: #1f3a44; --lt-grid: #343a40; }
.lt-controls { display: flex; flex-wrap: wrap; align-items: center; gap: 0.4em 1.2em; margin: 0 0 0.3em; }
.lt-btns { display: flex; flex-wrap: wrap; gap: 0.35em; }
.lt-btn { font: inherit; color: var(--lt-fg); background: var(--lt-btn); border: 1px solid var(--lt-border);
  border-radius: 999px; padding: 0.12em 0.75em; cursor: pointer; line-height: 1.5; margin: 0; }
.lt-btn:hover { border-color: ${TEAL}; }
.lt-btn.lt-active { border-color: var(--lt-teal); background: var(--lt-on); font-weight: 600; }
.lt-btn sup { font-size: 70%; }
.lt-slider { display: flex; align-items: center; gap: 0.5em; }
.lt-slider input { width: 11em; accent-color: ${TEAL}; }
.lt-val { font-variant-numeric: tabular-nums; min-width: 2.8em; color: var(--lt-muted); }
.lt-plot { display: block; width: 100%; height: auto; touch-action: none; }
.lt-plot text { font-family: inherit; fill: var(--lt-fg); }
.lt-handle { cursor: grab; }
.lt-status { font-weight: 600; margin: 0.2em 0 0; min-height: 2.8em; font-variant-numeric: tabular-nums; }
.lt-note { color: var(--lt-muted); }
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
const num = (v, d = 2) => (Math.abs(v) < 0.5 * Math.pow(10, -d) ? 0 : v).toFixed(d).replace("-", "−");

let uid = 0;

function render({ model, el }) {
  const get = (k, d) => { try { const v = model.get(k); return v === undefined || v === null ? d : v; } catch (e) { return d; } };

  const style = html("style", null, el); style.textContent = CSS;
  const root = html("div", "lt-root", el);
  root.setAttribute("data-prevent-swipe", "");
  root.style.fontSize = get("fontSize", "15px");

  // controls
  const controls = html("div", "lt-controls", root);
  const btns = html("div", "lt-btns", controls);
  const buttons = {};
  ORDER.forEach((key) => {
    const b = html("button", "lt-btn", btns); b.type = "button"; b.innerHTML = FUNCS[key].label;
    b.addEventListener("click", () => { b.blur(); choose(key); });
    buttons[key] = b;
  });
  const box = html("label", "lt-slider", controls);
  const sLabel = html("span", null, box);
  const input = html("input", null, box); input.type = "range";
  const val = html("span", "lt-val", box);
  input.addEventListener("change", () => input.blur());
  let sweeping = false, dir = 1;
  const bSweep = html("button", "lt-btn", controls, "sweep"); bSweep.type = "button";
  bSweep.addEventListener("click", () => { bSweep.blur(); setSweep(!sweeping); });

  // plot: the curve and its tangent on the left, the transform on the right
  const plot = svg("svg", { viewBox: `0 0 ${W} ${H}`, class: "lt-plot", role: "img",
    "aria-label": "a convex curve with a tangent line and its intercept, beside the Legendre transform against the slope" }, root);
  const idL = `lt-clip-l-${uid}`, idR = `lt-clip-r-${uid++}`;
  const defs = svg("defs", {}, plot);
  svg("rect", { x: PL, y: PT, width: PR - PL, height: PB - PT }, svg("clipPath", { id: idL }, defs));
  svg("rect", { x: QL, y: PT, width: QR - QL, height: PB - PT }, svg("clipPath", { id: idR }, defs));
  const muted = "fill: var(--lt-muted)";
  const lab = (parent, x, y, s, o = {}) => { const t = svg("text", Object.assign({ x, y, "font-size": 16 }, o), parent); t.textContent = s; return t; };
  svg("rect", { x: PL, y: PT, width: PR - PL, height: PB - PT, fill: "none", stroke: "var(--lt-grid)" }, plot);
  svg("rect", { x: QL, y: PT, width: QR - QL, height: PB - PT, fill: "none", stroke: "var(--lt-grid)" }, plot);
  const axes = svg("g", {}, plot);                                    // ticks and zero lines, rebuilt for each curve
  const gl = svg("g", { "clip-path": `url(#${idL})` }, plot);
  const curve = svg("path", { fill: "none", stroke: "var(--lt-fg)", "stroke-width": 2.6, "stroke-linejoin": "round" }, gl);
  const tline = svg("line", { stroke: "var(--lt-teal)", "stroke-width": 2.2 }, gl);
  const drop = svg("line", { stroke: "var(--lt-orange)", "stroke-width": 3 }, gl);        // from the origin to the intercept
  const idot = svg("circle", { r: 6, fill: "var(--lt-orange)" }, gl);
  const pdot = svg("circle", { r: 8, fill: "var(--lt-red)", class: "lt-handle" }, gl);
  const halo = "paint-order: stroke; stroke: var(--lt-card); stroke-width: 5px; stroke-linejoin: round; ";
  const iLab = lab(plot, 0, 0, "", { style: halo + "fill: var(--lt-orange)", "font-weight": 600 });
  const pLab = lab(plot, 0, 0, "", { style: halo + "fill: var(--lt-teal)", "font-weight": 600 });
  const gr = svg("g", { "clip-path": `url(#${idR})` }, plot);
  const gAll = svg("path", { fill: "none", stroke: "var(--lt-muted)", "stroke-width": 1.4, "stroke-dasharray": "5 5" }, gr);
  const gSeen = svg("path", { fill: "none", stroke: "var(--lt-teal)", "stroke-width": 3, "stroke-linejoin": "round" }, gr);
  const gdot = svg("circle", { r: 7, fill: "var(--lt-red)" }, gr);
  const titleL = lab(plot, PL, PT - 8, "", { "font-weight": 600 });      // titles sit above the frames, clear of the axes
  const titleR = lab(plot, QL, PT - 8, "", { "font-weight": 600 });
  const xLab = lab(plot, PR, PB + 38, "", { "text-anchor": "end", style: muted });
  const prLab = lab(plot, QR, PB + 38, "", { "text-anchor": "end", style: muted });

  const status = html("div", "lt-status", root);
  if (get("status", true) === false) status.style.display = "none";
  const note = html("div", "lt-note", root);
  if (get("note", true) === false) note.style.display = "none";

  const state = {};
  ORDER.forEach((k) => { state[k] = { x: FUNCS[k].start, lo: FUNCS[k].start, hi: FUNCS[k].start }; });
  let current = FUNCS[get("fn", "quad")] ? get("fn", "quad") : "quad";
  const x0 = +get("x", NaN);
  if (Number.isFinite(x0)) {
    const c = Math.max(FUNCS[current].dom[0], Math.min(FUNCS[current].dom[1], x0));
    state[current] = { x: c, lo: c, hi: c };
  }
  let X, Y, PX, GY;

  function step(lo, hi) { const r = hi - lo; return r > 7 ? 2 : r > 3.2 ? 1 : 0.5; }
  function buildAxes(F) {
    while (axes.firstChild) axes.removeChild(axes.firstChild);
    const v = F.view;
    X = (x) => PL + (x - v.x[0]) / (v.x[1] - v.x[0]) * (PR - PL);
    Y = (y) => PB - (y - v.y[0]) / (v.y[1] - v.y[0]) * (PB - PT);
    PX = (p) => QL + (p - v.p[0]) / (v.p[1] - v.p[0]) * (QR - QL);
    GY = (g) => PB - (g - v.g[0]) / (v.g[1] - v.g[0]) * (PB - PT);
    const ticks = (lo, hi) => { const s = step(lo, hi), out = []; for (let t = Math.ceil(lo / s) * s; t <= hi + 1e-9; t += s) out.push(Math.round(t * 100) / 100); return out; };
    const zero = { stroke: "var(--lt-muted)", "stroke-width": 1.2 };
    svg("line", Object.assign({ x1: X(0), x2: X(0), y1: PT, y2: PB }, zero), axes);
    svg("line", Object.assign({ x1: PL, x2: PR, y1: Y(0), y2: Y(0) }, zero), axes);
    if (v.p[0] < 0 && v.p[1] > 0) svg("line", Object.assign({ x1: PX(0), x2: PX(0), y1: PT, y2: PB }, zero), axes);
    svg("line", Object.assign({ x1: QL, x2: QR, y1: GY(0), y2: GY(0) }, zero), axes);
    for (const t of ticks(v.x[0], v.x[1])) lab(axes, X(t), PB + 19, num(t, t % 1 ? 1 : 0), { "text-anchor": "middle", style: muted });
    for (const t of ticks(v.y[0], v.y[1])) lab(axes, PL - 8, Y(t) + 5, num(t, t % 1 ? 1 : 0), { "text-anchor": "end", style: muted });
    for (const t of ticks(v.p[0], v.p[1])) lab(axes, PX(t), PB + 19, num(t, t % 1 ? 1 : 0), { "text-anchor": "middle", style: muted });
    for (const t of ticks(v.g[0], v.g[1])) lab(axes, QL - 8, GY(t) + 5, num(t, t % 1 ? 1 : 0), { "text-anchor": "end", style: muted });
    let d = "";
    for (let i = 0; i <= 300; i++) {
      const x = F.dom[0] + (F.dom[1] - F.dom[0]) * i / 300;
      d += (i ? "L" : "M") + X(x).toFixed(1) + "," + Y(F.f(x)).toFixed(1);
    }
    curve.setAttribute("d", d);
    titleL.textContent = `${F.fName}(${F.xName}) and its tangent`;
    titleR.textContent = `g(${F.pName}) = ${F.pName}·${F.xName} − ${F.fName}`;
    xLab.textContent = `${F.xName} →`; prLab.textContent = `slope ${F.pName} →`;
  }
  const gPath = (F, a, b) => {
    let d = "";
    for (let i = 0; i <= 200; i++) {
      const t = tangent(F, a + (b - a) * i / 200);
      d += (i ? "L" : "M") + PX(t.p).toFixed(1) + "," + GY(t.g).toFixed(1);
    }
    return d;
  };

  function update() {
    const F = FUNCS[current], st = state[current], t = tangent(F, st.x), v = F.view;
    st.lo = Math.min(st.lo, st.x); st.hi = Math.max(st.hi, st.x);
    input.value = st.x; val.textContent = num(st.x);
    for (const [k, w] of [["x1", X(v.x[0])], ["x2", X(v.x[1])], ["y1", Y(t.intercept + t.p * v.x[0])], ["y2", Y(t.intercept + t.p * v.x[1])]]) tline.setAttribute(k, w);
    for (const [k, w] of [["x1", X(0)], ["x2", X(0)], ["y1", Y(0)], ["y2", Y(t.intercept)]]) drop.setAttribute(k, w);
    idot.setAttribute("cx", X(0)); idot.setAttribute("cy", Y(t.intercept));
    pdot.setAttribute("cx", X(t.x)); pdot.setAttribute("cy", Y(t.f));
    const iy = Math.max(PT + 40, Math.min(PB - 8, Y(t.intercept) + 5));
    iLab.setAttribute("x", X(0) + 12); iLab.setAttribute("y", iy); iLab.textContent = `intercept ${num(t.intercept)}`;
    const right = X(t.x) < PR - 150;
    pLab.setAttribute("x", X(t.x) + (right ? 14 : -14)); pLab.setAttribute("text-anchor", right ? "start" : "end");
    pLab.setAttribute("y", Math.max(PT + 40, Math.min(PB - 8, Y(t.f) - 12))); pLab.textContent = `slope ${num(t.p)}`;
    gAll.setAttribute("d", gPath(F, F.dom[0], F.dom[1]));
    gSeen.setAttribute("d", st.hi > st.lo ? gPath(F, st.lo, st.hi) : "");
    gdot.setAttribute("cx", PX(t.p)); gdot.setAttribute("cy", GY(t.g));
    const verdict = current === "photon"
      ? "The slope is the temperature, T = dE/dS, and the intercept is the Helmholtz free energy, F = E − TS = −g(T)."
      : "Slope and intercept fix the tangent line, and the intercept is −g(p): the pairs (p, g) are the same curve, written in its slope.";
    status.innerHTML = `${F.xName} = ${num(t.x)} &nbsp; slope ${F.pName} = ${num(t.p)} &nbsp; intercept ${F.fName} − ${F.pName}·${F.xName} = ${num(t.intercept)} ` +
      `&nbsp; g(${F.pName}) = ${num(t.g)}<br>${verdict}`;
    note.innerHTML = `${F.formula}, with transform ${F.gFormula}. Convention: g = slope × point − curve, taken where the slope of the ` +
      "curve equals p. Drag the red point or use the slider; the solid part on the right is what the tangent has traced so far. " +
      "e<sup>x</sup> and x ln x − x are each other's transform.";
  }

  function choose(key) {
    current = key;
    const F = FUNCS[key];
    ORDER.forEach((k) => buttons[k].classList.toggle("lt-active", k === key));
    sLabel.textContent = `tangent point ${F.xName}`;
    input.min = F.dom[0]; input.max = F.dom[1]; input.step = (F.dom[1] - F.dom[0]) / 400;
    buildAxes(F);
    update();
  }
  const setX = (x) => { const F = FUNCS[current]; state[current].x = Math.max(F.dom[0], Math.min(F.dom[1], x)); update(); };
  input.addEventListener("input", () => { setSweep(false); setX(+input.value); });

  // drag the point: pointer position in the coordinates of the viewBox
  let dragging = false;
  const toX = (ev) => {
    const r = plot.getBoundingClientRect(), sx = (ev.clientX - r.left) * W / r.width, v = FUNCS[current].view;
    return v.x[0] + (sx - PL) / (PR - PL) * (v.x[1] - v.x[0]);
  };
  const down = (ev) => {
    const r = plot.getBoundingClientRect(), sx = (ev.clientX - r.left) * W / r.width;
    if (sx < PL || sx > PR) return;
    dragging = true; setSweep(false);
    try { plot.setPointerCapture(ev.pointerId); } catch (e) { /* synthetic events have no capture */ }
    setX(toX(ev)); ev.preventDefault();
  };
  const move = (ev) => { if (dragging) setX(toX(ev)); };
  const up = () => { dragging = false; };
  plot.addEventListener("pointerdown", down);
  plot.addEventListener("pointermove", move);
  plot.addEventListener("pointerup", up);
  plot.addEventListener("pointercancel", up);

  // sweep the point back and forth, only while on screen
  let visible = true, raf = 0, alive = true, last = 0;
  const io = typeof IntersectionObserver !== "undefined"
    ? new IntersectionObserver((entries) => { visible = entries[entries.length - 1].isIntersecting; }) : null;
  if (io) io.observe(root);
  function tick(now) {
    if (!alive || !sweeping) { raf = 0; return; }
    const dt = Math.min(0.1, last ? (now - last) / 1000 : 0); last = now;
    if (visible) {
      const F = FUNCS[current], st = state[current];
      let x = st.x + dir * dt * (F.dom[1] - F.dom[0]) / 5;
      if (x >= F.dom[1]) { x = F.dom[1]; dir = -1; }
      if (x <= F.dom[0]) { x = F.dom[0]; dir = 1; }
      setX(x);
    }
    raf = requestAnimationFrame(tick);
  }
  function setSweep(on) {
    if (on === sweeping) return;
    sweeping = on; bSweep.textContent = on ? "stop" : "sweep"; bSweep.classList.toggle("lt-active", on);
    if (on && !raf) { last = 0; raf = requestAnimationFrame(tick); }
  }

  const html0 = typeof document !== "undefined" ? document.documentElement : null;
  const syncDark = () => {
    const dark = !!html0 && html0.classList.contains("dark");
    if (dark !== root.classList.contains("lt-dark")) root.classList.toggle("lt-dark", dark);
  };
  const obs = html0 && typeof MutationObserver !== "undefined" ? new MutationObserver(syncDark) : null;
  if (obs) obs.observe(html0, { attributes: true, attributeFilter: ["class"] });

  choose(current);
  syncDark();
  return () => { alive = false; sweeping = false; if (raf) cancelAnimationFrame(raf); if (obs) obs.disconnect(); if (io) io.disconnect(); };
}

export default { render };
export { FUNCS, tangent, legendreNumeric };
