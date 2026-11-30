// The mean-field Ising model, solved graphically and through its free energy.
//
// Reduced units: t = T / T_c with k_B T_c = q J, and the field h in units of k_B T_c. The self-consistency equation
// m = tanh((T_c/T) m + h / k_B T) reads m = tanh((m + h) / t), and the free energy per spin, in units of k_B T_c, is
// f(m) = -m^2/2 - h m - t s(m), with s(m) = -[(1+m)/2 ln((1+m)/2) + (1-m)/2 ln((1-m)/2)] the mixing entropy per spin.
// Stationary points of f are exactly the solutions of the self-consistency equation: f'(m) = -m - h + t atanh(m).
// A solution is a minimum (stable or metastable) when f''(m) = t / (1 - m^2) - 1 >= 0, and a maximum (unstable) otherwise.
// Left: the line y = m against the tanh curve, crossings marked. Right: f(m) - f_min with the same points marked.
//
// anywidget shape, export default { render({ model, el }) }, reading only model.get. No dependencies.
// Model keys, optional: fontSize (CSS size), T (T / T_c, default 0.8), h (field / k_B T_c, default 0),
// status and note (false hides the verdict or the description).

const TEAL = "#107895", CARDINAL = "#C8102E", ORANGE = "#e07b00";
const SVGNS = "http://www.w3.org/2000/svg";

// mixing entropy per spin, in units of k_B
function entropy(m) {
  const a = (1 + m) / 2, b = (1 - m) / 2;
  return -(a > 0 ? a * Math.log(a) : 0) - (b > 0 ? b * Math.log(b) : 0);
}

// mean-field free energy per spin, in units of k_B T_c
function freeEnergy(m, t, h) {
  return -0.5 * m * m - h * m - t * entropy(m);
}

// every solution of m = tanh((m + h) / t) in (-1, 1), in increasing order, each tagged as a minimum of f or not
function solutions(t, h) {
  const g = (m) => m - Math.tanh((m + h) / t);
  const n = 4000, lo = -1 + 1e-9, hi = 1 - 1e-9, roots = [];
  let a = lo, ga = g(a);
  for (let i = 1; i <= n; i++) {                                     // n even: m = 0 is never a grid point
    const b = lo + (hi - lo) * i / n, gb = g(b);
    if (ga === 0) roots.push(a);
    else if (ga * gb < 0) {
      let x0 = a, x1 = b, g0 = ga;
      for (let it = 0; it < 70; it++) {
        const xm = 0.5 * (x0 + x1), gm = g(xm);
        if (g0 * gm <= 0) x1 = xm; else { x0 = xm; g0 = gm; }
      }
      roots.push(0.5 * (x0 + x1));
    }
    a = b; ga = gb;
  }
  return roots.map((m) => {
    const mm = Math.abs(m) < 1e-9 ? 0 : m;
    return { m: mm, f: freeEnergy(mm, t, h), minimum: t / (1 - mm * mm) - 1 > -1e-12 };   // flat at T_c counts as a minimum
  });
}

// the solutions with their roles: "stable" (lowest free energy), "metastable" (another minimum), "unstable" (a maximum)
function classify(t, h) {
  const sols = solutions(t, h), mins = sols.filter((s) => s.minimum);
  const fmin = Math.min(...mins.map((s) => s.f));
  return sols.map((s) => ({ ...s, role: !s.minimum ? "unstable" : s.f - fmin < 1e-9 ? "stable" : "metastable" }));
}

// equilibrium magnetization: the minimum of lowest free energy (the positive one when two are degenerate at h = 0)
function equilibrium(t, h) {
  const st = classify(t, h).filter((s) => s.role === "stable");
  return st.length ? st[st.length - 1].m : 0;
}

const W = 1000, H = 400, PL = 110, PR = 450, PT = 30, PB = 350, QL = 640, QR = 975, YR = 1.15;

const CSS = `
.mi-root { --mi-fg: #212529; --mi-muted: #6c757d; --mi-border: #ced4da; --mi-btn: #f8f9fa; --mi-card: #ffffff;
  --mi-teal: ${TEAL}; --mi-orange: ${ORANGE}; --mi-red: ${CARDINAL}; --mi-grid: #e9ecef; --mi-on: #e7f1f4;
  color: var(--mi-fg); background: var(--mi-card); border: 1px solid var(--mi-border); border-radius: 10px;
  padding: 0.7em 1em; text-align: left; line-height: 1.4; letter-spacing: normal; font-family: inherit;
  box-sizing: border-box; max-width: 100%; margin: 0.6em 0 1.2em; }
.mi-root.mi-dark { --mi-fg: #e9ecef; --mi-muted: #adb5bd; --mi-border: #495057; --mi-btn: #2b3035; --mi-card: #1e2125;
  --mi-teal: #45a9c6; --mi-orange: #f59f3a; --mi-red: #f05d6f; --mi-grid: #343a40; --mi-on: #1f3a44; }
.mi-controls { display: flex; flex-wrap: wrap; align-items: center; gap: 0.4em 1.2em; margin: 0 0 0.3em; }
.mi-btns { display: flex; flex-wrap: wrap; gap: 0.35em; }
.mi-btn { font: inherit; color: var(--mi-fg); background: var(--mi-btn); border: 1px solid var(--mi-border);
  border-radius: 999px; padding: 0.12em 0.75em; cursor: pointer; line-height: 1.5; margin: 0; }
.mi-btn:hover { border-color: ${TEAL}; }
.mi-slider { display: flex; align-items: center; gap: 0.5em; }
.mi-slider input { width: 10em; accent-color: ${TEAL}; }
.mi-val { font-variant-numeric: tabular-nums; min-width: 3em; color: var(--mi-muted); }
.mi-plot { display: block; width: 100%; height: auto; }
.mi-plot text { font-family: inherit; fill: var(--mi-fg); }
.mi-status { font-weight: 600; margin: 0.2em 0 0; min-height: 2.8em; font-variant-numeric: tabular-nums; }
.mi-note { color: var(--mi-muted); }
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

// text with subscripts written as _{...}: SVG has no <sub>, and Unicode subscript glyphs render badly in some fonts
function rich(t, str) {
  t.textContent = "";
  str.split(/(_\{[^}]*\})/).forEach((part) => {
    if (!part) return;
    const ts = document.createElementNS(SVGNS, "tspan"), isSub = part.startsWith("_{");
    ts.textContent = isSub ? part.slice(2, -1) : part;
    if (isSub) { ts.setAttribute("dy", "0.3em"); ts.setAttribute("font-size", "75%"); }
    else if (t.lastChild && t.lastChild.getAttribute("dy") === "0.3em") ts.setAttribute("dy", "-0.225em");
    t.appendChild(ts);
  });
}

function render({ model, el }) {
  const get = (k, d) => { try { const v = model.get(k); return v === undefined || v === null ? d : v; } catch (e) { return d; } };

  const style = html("style", null, el); style.textContent = CSS;
  const root = html("div", "mi-root", el);
  root.setAttribute("data-prevent-swipe", "");
  root.style.fontSize = get("fontSize", "15px");

  const TMIN = 0.3, TMAX = 1.8, HMAX = 0.3;
  let t = Math.max(TMIN, Math.min(TMAX, +get("T", 0.8) || 0.8)), h = Math.max(-HMAX, Math.min(HMAX, +get("h", 0) || 0));

  // controls
  const controls = html("div", "mi-controls", root);
  const slider = (label, min, max, step, value) => {
    const box = html("label", "mi-slider", controls);
    html("span", null, box).innerHTML = label;
    const input = html("input", null, box); input.type = "range"; input.min = min; input.max = max; input.step = step; input.value = value;
    const val = html("span", "mi-val", box);
    input.addEventListener("change", () => input.blur());
    return { input, val };
  };
  const sT = slider("temperature T / T<sub>c</sub>", TMIN, TMAX, 0.01, t);
  const sH = slider("field h / k<sub>B</sub>T<sub>c</sub>", -HMAX, HMAX, 0.005, h);
  const btns = html("div", "mi-btns", controls);
  const button = (label, fn) => {
    const b = html("button", "mi-btn", btns); b.type = "button"; b.innerHTML = label;
    b.addEventListener("click", () => { b.blur(); fn(); update(); });
  };
  button("T = T<sub>c</sub>", () => { t = 1; sT.input.value = t; });
  button("h = 0", () => { h = 0; sH.input.value = h; });

  // plot: the graphical solution on the left, the free energy on the right
  const plot = svg("svg", { viewBox: `0 0 ${W} ${H}`, class: "mi-plot", role: "img",
    "aria-label": "the line y = m against the tanh curve, beside the mean-field free energy as a function of magnetization" }, root);
  const lab = (x, y, s, o = {}) => { const e = svg("text", Object.assign({ x, y, "font-size": 16 }, o), plot); rich(e, String(s)); return e; };
  const muted = "fill: var(--mi-muted)";
  const halo = "paint-order: stroke; stroke: var(--mi-card); stroke-width: 5px; stroke-linejoin: round; ";
  const X = (m) => PL + (m + 1) / 2 * (PR - PL), Y = (y) => PB - (y + YR) / (2 * YR) * (PB - PT);
  const XQ = (m) => QL + (m + 1) / 2 * (QR - QL);

  svg("rect", { x: PL, y: PT, width: PR - PL, height: PB - PT, fill: "none", stroke: "var(--mi-grid)" }, plot);
  svg("line", { x1: PL, x2: PR, y1: Y(0), y2: Y(0), stroke: "var(--mi-grid)" }, plot);
  svg("line", { x1: X(0), x2: X(0), y1: PT, y2: PB, stroke: "var(--mi-grid)" }, plot);
  for (const v of [-1, 0, 1]) {
    lab(X(v), PB + 21, v, { "text-anchor": "middle", style: muted });
    lab(PL - 10, Y(v) + 5, v, { "text-anchor": "end", style: muted });
  }
  lab((PL + PR) / 2, PB + 43, "magnetization m", { "text-anchor": "middle", style: muted });
  lab(PL + 10, PT + 20, "y = m", { "font-weight": 600 });
  lab(PL + 10, PT + 42, "y = tanh((T_{c}/T) m + h/k_{B}T)", { style: "fill: var(--mi-teal)", "font-weight": 600 });
  svg("line", { x1: X(-1), y1: Y(-1), x2: X(1), y2: Y(1), stroke: "var(--mi-fg)", "stroke-width": 2 }, plot);
  const tanhCurve = svg("path", { fill: "none", stroke: "var(--mi-teal)", "stroke-width": 2.8, "stroke-linejoin": "round" }, plot);

  svg("line", { x1: QL, x2: QR, y1: PB, y2: PB, stroke: "var(--mi-muted)" }, plot);
  svg("line", { x1: QL, x2: QL, y1: PT, y2: PB, stroke: "var(--mi-muted)" }, plot);
  svg("line", { x1: XQ(0), x2: XQ(0), y1: PT, y2: PB, stroke: "var(--mi-grid)" }, plot);
  for (const v of [-1, 0, 1]) lab(XQ(v), PB + 21, v, { "text-anchor": "middle", style: muted });
  lab((QL + QR) / 2, PB + 43, "magnetization m", { "text-anchor": "middle", style: muted });
  lab(QL + 10, PT + 2, "free energy per spin, f(m) − f_{min}, in k_{B}T_{c}", { "font-weight": 600, "font-size": 15 });
  lab(QL - 10, PB + 5, "0", { "text-anchor": "end", style: muted });
  const fTop = lab(QL - 10, PT + 26, "", { "text-anchor": "end", style: muted });
  const fCurve = svg("path", { fill: "none", stroke: "var(--mi-fg)", "stroke-width": 2.6, "stroke-linejoin": "round" }, plot);

  const marks = svg("g", {}, plot);
  const status = html("div", "mi-status", root);
  if (get("status", true) === false) status.style.display = "none";
  const note = html("div", "mi-note", root);
  if (get("note", true) === false) note.style.display = "none";
  note.innerHTML = "Left: the crossings of the line and the tanh curve solve the self-consistency equation. Right: the same points " +
    "are the minima (filled) and the maximum (open) of the free energy. Field in units of k<sub>B</sub>T<sub>c</sub> = qJ.";

  const dotStyle = {
    stable: { r: 8, fill: "var(--mi-red)", stroke: "var(--mi-red)", "stroke-width": 2 },
    metastable: { r: 7, fill: "var(--mi-orange)", stroke: "var(--mi-orange)", "stroke-width": 2 },
    unstable: { r: 7, fill: "var(--mi-card)", stroke: "var(--mi-muted)", "stroke-width": 2.5 },
  };
  const fmt = (m) => (m > 0 ? "+" : m < 0 ? "−" : "") + Math.abs(m).toFixed(3);

  function update() {
    sT.val.textContent = t.toFixed(2); sH.val.textContent = (h < 0 ? "−" : "") + Math.abs(h).toFixed(3);

    // tanh curve
    let d = "";
    for (let i = 0; i <= 240; i++) {
      const m = -1 + 2 * i / 240;
      d += (i ? "L" : "M") + X(m).toFixed(1) + "," + Y(Math.tanh((m + h) / t)).toFixed(1);
    }
    tanhCurve.setAttribute("d", d);

    // free energy, shifted so that its lowest point is zero
    const sols = classify(t, h), N = 400, fs = [];
    let fmin = Infinity, fmax = -Infinity;
    for (let i = 0; i <= N; i++) { const f = freeEnergy(-1 + 2 * i / N, t, h); fs.push(f); if (f < fmin) fmin = f; if (f > fmax) fmax = f; }
    for (const s of sols) if (s.f < fmin) fmin = s.f;
    const span = Math.max(fmax - fmin, 1e-4), YF = (f) => PB - (f - fmin) / (1.06 * span) * (PB - PT - 34);
    d = "";
    for (let i = 0; i <= N; i++) d += (i ? "L" : "M") + XQ(-1 + 2 * i / N).toFixed(1) + "," + YF(fs[i]).toFixed(1);
    fCurve.setAttribute("d", d);
    fTop.setAttribute("y", YF(fmax) + 5);
    fTop.textContent = span < 0.01 ? span.toFixed(4) : span.toFixed(3);

    // the solutions, on both panels
    marks.textContent = "";
    for (const s of sols) {
      svg("circle", Object.assign({ cx: X(s.m), cy: Y(s.m) }, dotStyle[s.role]), marks);
      svg("circle", Object.assign({ cx: XQ(s.m), cy: YF(s.f) }, dotStyle[s.role]), marks);
      const left = s.m < -0.02 && s.role !== "unstable";
      const e = svg("text", { x: X(s.m) + (left ? -12 : 12), y: Y(s.m) + (left ? -12 : 24), "font-size": 15,
        "text-anchor": left ? "end" : "start", style: halo + (s.role === "unstable" ? muted : `fill: var(--mi-${s.role === "stable" ? "red" : "orange"})`),
        "font-weight": 600 }, marks);
      e.textContent = s.role;
    }

    // verdict
    const stable = sols.filter((s) => s.role === "stable"), meta = sols.filter((s) => s.role === "metastable");
    let v;
    if (stable.length === 2) {
      v = `Below T<sub>c</sub> at zero field: two equal minima, m = ±${Math.abs(stable[1].m).toFixed(3)}. The symmetric state m = 0 is unstable, so the system must choose a side.`;
    } else if (meta.length) {
      v = `The field tilts the double well: equilibrium m = ${fmt(stable[0].m)}, and a metastable minimum survives at m = ${fmt(meta[0].m)}.`;
    } else if (sols.length === 1 && Math.abs(h) < 1e-9) {
      v = t > 1.005 ? "Above T<sub>c</sub> at zero field: one crossing, m = 0. Entropy wins and the magnet is disordered."
        : "At T<sub>c</sub> the tanh curve is tangent to the line at m = 0, and the bottom of the free energy is flat.";
    } else {
      v = `One crossing: m = ${fmt(sols[0].m)}, in the direction of the field${t < 1 ? "; the field is strong enough to remove the other minimum" : ""}.`;
    }
    status.innerHTML = `T / T<sub>c</sub> = ${t.toFixed(2)} &nbsp; h = ${(h < 0 ? "−" : "") + Math.abs(h).toFixed(3)} &nbsp; solutions: ${sols.length}<br>${v}`;
  }

  sT.input.addEventListener("input", () => { t = +sT.input.value; update(); });
  sH.input.addEventListener("input", () => { h = +sH.input.value; update(); });

  const html0 = typeof document !== "undefined" ? document.documentElement : null;
  const syncDark = () => {
    const dark = !!html0 && html0.classList.contains("dark");
    if (dark !== root.classList.contains("mi-dark")) root.classList.toggle("mi-dark", dark);
  };
  const obs = html0 && typeof MutationObserver !== "undefined" ? new MutationObserver(syncDark) : null;
  if (obs) obs.observe(html0, { attributes: true, attributeFilter: ["class"] });

  syncDark();
  update();
  return () => { if (obs) obs.disconnect(); };
}

export default { render };
export { entropy, freeEnergy, solutions, classify, equilibrium };
