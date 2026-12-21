// The Gibbs free energy of a reacting mixture against the extent of reaction, and why reactions stop short.
//
// Ideal dilute solution at T = 298.15 K, standard state c° = 1 M. Each solute has mu_i = mu_i° + RT ln(c_i/c°), and the
// solvent's share (Gibbs–Duhem) adds -RT per mole of solute, so per mole of starting A
//   G(xi) = sum_i n_i [mu_i° + RT ln(c_i/c°) - RT],   dG/dxi = sum_i nu_i mu_i = Delta G° + RT ln Q.
// Two reactions:
//   iso   : A <-> B,           n_A = 1 - xi, n_B = xi;                        K = xi/(1 - xi) at equilibrium
//   assoc : A + B <-> C,       n_A = n_B = 1 - xi, n_C = xi, all at c0 at the start; K = [C]/([A][B]) (in 1/M)
// with mu_A° = mu_B° = 0 and mu_C° (or mu_B° for iso) = Delta G°. For iso the concentration cancels; for assoc it does not.
// Left: G(xi) (teal), the straight line of reactants and products kept apart (gray dashed), the minimum (red) and the
// tangent at the chosen composition (orange). Right: the slope Delta G = RT ln(Q/K), which crosses zero at equilibrium.
//
// anywidget shape, export default { render({ model, el }) }, reading only model.get. No dependencies.
// Model keys, optional: fontSize (CSS size), reaction ("iso" or "assoc", default "iso"), dG0 (kJ/mol, -40 to 20,
// default -5), logc (log10 of c0 in M, -6 to 0, default -3), xi (starting composition, default 0.15), status and
// note (false hides the readout or the description).

const TEAL = "#107895", CARDINAL = "#C8102E", ORANGE = "#e07b00";
const SVGNS = "http://www.w3.org/2000/svg";
const R = 8.314e-3, T = 298.15, RT = R * T;                         // kJ/mol

// G per mole of starting A (kJ/mol), its slope, and the equilibrium extent
function amounts(rx, xi) { return rx === "iso" ? [1 - xi, xi] : [1 - xi, 1 - xi, xi]; }
function gibbs(rx, xi, dG0, c0) {
  const n = amounts(rx, xi), mu0 = rx === "iso" ? [0, dG0] : [0, 0, dG0];
  let g = 0;
  for (let i = 0; i < n.length; i++) if (n[i] > 0) g += n[i] * (mu0[i] + RT * (Math.log(c0 * n[i]) - 1));
  return g;
}
function slope(rx, xi, dG0, c0) {                                   // Delta G = Delta G° + RT ln Q
  const Q = rx === "iso" ? xi / (1 - xi) : (c0 * xi) / (c0 * (1 - xi)) ** 2;
  return dG0 + RT * Math.log(Q);
}
function equilibrium(rx, dG0, c0) {
  const K = Math.exp(-dG0 / RT);
  if (rx === "iso") return { K, xi: K / (1 + K) };
  // K c0 (1 - xi)^2 = xi  ->  K c0 xi^2 - (2 K c0 + 1) xi + K c0 = 0, the root below 1
  const a = K * c0, b = -(2 * a + 1);
  const xi = a > 1e-12 ? (-b - Math.sqrt(b * b - 4 * a * a)) / (2 * a) : a;
  return { K, xi };
}

const W = 1000, H = 380, L0 = 74, L1 = 560, R0 = 650, R1 = 980, PT = 18, PB = 330;
const XI0 = 0.002, XI1 = 0.998;

const CSS = `
.rg-root { --rg-fg: #212529; --rg-muted: #6c757d; --rg-border: #ced4da; --rg-btn: #f8f9fa; --rg-card: #ffffff;
  --rg-teal: ${TEAL}; --rg-orange: ${ORANGE}; --rg-red: ${CARDINAL}; --rg-on: #e7f1f4;
  color: var(--rg-fg); background: var(--rg-card); border: 1px solid var(--rg-border); border-radius: 10px;
  padding: 0.7em 1em; text-align: left; line-height: 1.4; letter-spacing: normal; font-family: inherit;
  box-sizing: border-box; max-width: 100%; margin: 0.6em 0 1.2em; }
.rg-root.rg-dark { --rg-fg: #e9ecef; --rg-muted: #adb5bd; --rg-border: #495057; --rg-btn: #2b3035; --rg-card: #1e2125;
  --rg-teal: #45a9c6; --rg-orange: #f59f3a; --rg-red: #f05d6f; --rg-on: #1f3a44; }
.rg-controls { display: flex; flex-wrap: wrap; align-items: center; gap: 0.4em 1.4em; margin: 0 0 0.4em; }
.rg-btns { display: flex; flex-wrap: wrap; align-items: center; gap: 0.35em; }
.rg-btn { font: inherit; color: var(--rg-fg); background: var(--rg-btn); border: 1px solid var(--rg-border);
  border-radius: 999px; padding: 0.12em 0.75em; cursor: pointer; line-height: 1.5; margin: 0; }
.rg-btn:hover { border-color: ${TEAL}; }
.rg-btn.rg-active { border-color: var(--rg-teal); background: var(--rg-on); font-weight: 600; }
.rg-slider { display: flex; align-items: center; gap: 0.5em; }
.rg-slider input { width: 9em; accent-color: ${TEAL}; }
.rg-slider .rg-val { min-width: 5.2em; font-variant-numeric: tabular-nums; }
.rg-plot { display: block; width: 100%; height: auto; }
.rg-plot text { font-family: inherit; fill: var(--rg-fg); }
.rg-status { font-weight: 600; margin: 0.2em 0 0; min-height: 4.2em; font-variant-numeric: tabular-nums; }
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
const sci = (x) => {
  if (x === 0 || !isFinite(x)) return String(x);
  const e = Math.floor(Math.log10(Math.abs(x)));
  if (e >= -2 && e <= 3) return x.toPrecision(3);
  return `${(x / 10 ** e).toFixed(2)}×10<sup>${e}</sup>`;
};
const concText = (c) => (c >= 1 ? `${c.toFixed(0)} M` : c >= 1e-3 ? `${(c * 1e3).toPrecision(2)} mM` : `${(c * 1e6).toPrecision(2)} µM`);

function render({ model, el }) {
  const get = (k, d) => { try { const v = model.get(k); return v === undefined || v === null ? d : v; } catch (e) { return d; } };

  const style = html("style", null, el); style.textContent = CSS;
  const root = html("div", "rg-root", el);
  root.setAttribute("data-prevent-swipe", "");
  root.style.fontSize = get("fontSize", "15px");

  let rx = get("reaction", "iso") === "assoc" ? "assoc" : "iso";
  let dG0 = Math.max(-40, Math.min(20, +get("dG0", -5)));
  let logc = Math.max(-6, Math.min(0, +get("logc", -3)));
  let xi = Math.max(0.01, Math.min(0.99, +get("xi", 0.15)));

  // controls
  const controls = html("div", "rg-controls", root);
  const gRx = html("div", "rg-btns", controls), bRx = {};
  const button = (parent, text, fn) => { const b = html("button", "rg-btn", parent, text); b.type = "button"; b.addEventListener("click", () => { b.blur(); fn(); }); return b; };
  bRx.iso = button(gRx, "A ⇌ B", () => { rx = "iso"; draw(); });
  bRx.assoc = button(gRx, "A + B ⇌ C", () => { rx = "assoc"; draw(); });
  const slider = (label, min, max, step, value, fn) => {
    const wrap = html("label", "rg-slider", controls);
    html("span", null, wrap, label);
    const s = html("input", null, wrap); s.type = "range"; s.min = min; s.max = max; s.step = step; s.value = value;
    const v = html("span", "rg-val", wrap);
    s.addEventListener("input", () => { fn(+s.value); draw(); });
    return { wrap, s, v };
  };
  const sG = slider("ΔG°", -40, 20, 0.5, dG0, (x) => { dG0 = x; });
  const sC = slider("start conc.", -6, 0, 0.1, logc, (x) => { logc = x; });
  const sX = slider("extent ξ", 0.01, 0.99, 0.01, xi, (x) => { xi = x; });
  const bEq = button(html("div", "rg-btns", controls), "let it react", () => relax());

  // plots
  const plot = svg("svg", { viewBox: `0 0 ${W} ${H}`, class: "rg-plot", role: "img",
    "aria-label": "Gibbs free energy of the reacting mixture against the extent of reaction, and its slope" }, root);
  const clipL = "rg-cl-" + Math.random().toString(36).slice(2, 8), clipR = clipL + "r";
  const defs = svg("defs", {}, plot);
  svg("rect", { x: L0, y: PT, width: L1 - L0, height: PB - PT }, svg("clipPath", { id: clipL }, defs));
  svg("rect", { x: R0, y: PT, width: R1 - R0, height: PB - PT }, svg("clipPath", { id: clipR }, defs));
  for (const [a, b] of [[L0, L1], [R0, R1]]) {
    svg("line", { x1: a, x2: b, y1: PB, y2: PB, stroke: "var(--rg-muted)" }, plot);
    svg("line", { x1: a, x2: a, y1: PT, y2: PB, stroke: "var(--rg-muted)" }, plot);
    [0, 0.5, 1].forEach((v) => {
      const x = a + v * (b - a);
      svg("line", { x1: x, x2: x, y1: PB, y2: PB + 6, stroke: "var(--rg-muted)" }, plot);
      svg("text", { x, y: PB + 25, "font-size": 18, "text-anchor": "middle", style: "fill: var(--rg-muted)" }, plot).textContent = v;
    });
  }
  svg("text", { x: L1, y: H - 4, "font-size": 18, "text-anchor": "end", style: "fill: var(--rg-muted)" }, plot).textContent = "extent of reaction ξ →";
  svg("text", { x: R1, y: H - 4, "font-size": 18, "text-anchor": "end", style: "fill: var(--rg-muted)" }, plot).textContent = "ξ →";
  svg("text", { x: 20, y: (PT + PB) / 2, "font-size": 18, "text-anchor": "middle", style: "fill: var(--rg-muted)",
    transform: `rotate(-90 20 ${(PT + PB) / 2})` }, plot).textContent = "G (kJ per mol of A)";
  svg("text", { x: R0 - 40, y: (PT + PB) / 2, "font-size": 18, "text-anchor": "middle", style: "fill: var(--rg-muted)",
    transform: `rotate(-90 ${R0 - 40} ${(PT + PB) / 2})` }, plot).textContent = "ΔG = dG/dξ (kJ/mol)";

  const gL = svg("g", { "clip-path": `url(#${clipL})` }, plot), gR = svg("g", { "clip-path": `url(#${clipR})` }, plot);
  const nomix = svg("path", { fill: "none", stroke: "var(--rg-muted)", "stroke-width": 1.6, "stroke-dasharray": "6 5" }, gL);
  const curve = svg("path", { fill: "none", stroke: "var(--rg-teal)", "stroke-width": 3 }, gL);
  const tangent = svg("path", { fill: "none", stroke: "var(--rg-orange)", "stroke-width": 2 }, gL);
  const minDot = svg("circle", { r: 7, fill: "var(--rg-red)" }, gL);
  const curDot = svg("circle", { r: 8, fill: "var(--rg-orange)", stroke: "var(--rg-card)", "stroke-width": 2 }, gL);
  const zero = svg("line", { x1: R0, x2: R1, stroke: "var(--rg-muted)", "stroke-dasharray": "3 4" }, gR);
  const dcurve = svg("path", { fill: "none", stroke: "var(--rg-teal)", "stroke-width": 3 }, gR);
  const dMin = svg("circle", { r: 7, fill: "var(--rg-red)" }, gR);
  const dCur = svg("circle", { r: 8, fill: "var(--rg-orange)", stroke: "var(--rg-card)", "stroke-width": 2 }, gR);
  const gTicks = svg("g", {}, plot);
  const nomixLab = svg("text", { "font-size": 16, style: "fill: var(--rg-muted)" }, plot);
  nomixLab.textContent = "kept apart";
  const zeroLab = svg("text", { x: R0 + 8, "font-size": 16, "text-anchor": "start", style: "fill: var(--rg-muted)" }, plot);
  zeroLab.textContent = "equilibrium: ΔG = 0";

  const status = html("div", "rg-status", root);
  if (get("status", true) === false) status.style.display = "none";
  const note = html("div", "rg-note", root);
  if (get("note", true) === false) note.style.display = "none";
  note.innerHTML = "Teal: G of the mixture per mole of A at the start. Gray dashed: reactants and products kept in separate " +
    "containers, a straight line from ξ = 0 to ξ = 1. Mixing lowers G, so the minimum (red) always lies inside. " +
    "The slope at the orange point is ΔG = ΔG° + RT ln Q, the driving force at that composition. 298 K, c° = 1 M.";

  function draw() {
    const c0 = 10 ** logc, eq = equilibrium(rx, dG0, c0);
    bRx.iso.classList.toggle("rg-active", rx === "iso"); bRx.assoc.classList.toggle("rg-active", rx === "assoc");
    sC.wrap.style.opacity = rx === "iso" ? 0.4 : 1; sC.s.disabled = rx === "iso";
    sG.v.textContent = `${dG0 >= 0 ? "+" : "−"}${Math.abs(dG0).toFixed(1)} kJ/mol`;
    sC.v.textContent = rx === "iso" ? "cancels" : concText(c0);
    sX.v.textContent = xi.toFixed(2);

    // left: G(xi), shifted so that its minimum is 0; y range from the data
    const N = 240, xs = [], gs = [];
    for (let i = 0; i <= N; i++) { const x = XI0 + (XI1 - XI0) * i / N; xs.push(x); gs.push(gibbs(rx, x, dG0, c0)); }
    const g0 = gibbs(rx, 0, dG0, c0), g1 = gibbs(rx, 1, dG0, c0), gmin = gibbs(rx, eq.xi, dG0, c0);
    const lo = gmin, hi = Math.max(g0, g1, ...gs);
    const pad = 0.08 * (hi - lo || 1);
    const yL = (g) => PB - (g - lo + pad) / (hi - lo + 2 * pad) * (PB - PT);
    const xL = (x) => L0 + x * (L1 - L0);
    curve.setAttribute("d", xs.map((x, i) => (i ? "L" : "M") + xL(x).toFixed(1) + "," + yL(gs[i]).toFixed(1)).join(""));
    nomix.setAttribute("d", `M${xL(0)},${yL(g0).toFixed(1)}L${xL(1)},${yL(g1).toFixed(1)}`);
    nomixLab.setAttribute("x", xL(0.62)); nomixLab.setAttribute("y", (yL(g0 + 0.62 * (g1 - g0)) - 8).toFixed(1));
    minDot.setAttribute("cx", xL(eq.xi).toFixed(1)); minDot.setAttribute("cy", yL(gmin).toFixed(1));
    const gc = gibbs(rx, xi, dG0, c0), sc = slope(rx, xi, dG0, c0), dx = 0.16;
    tangent.setAttribute("d", `M${xL(xi - dx).toFixed(1)},${yL(gc - sc * dx).toFixed(1)}L${xL(xi + dx).toFixed(1)},${yL(gc + sc * dx).toFixed(1)}`);
    curDot.setAttribute("cx", xL(xi).toFixed(1)); curDot.setAttribute("cy", yL(gc).toFixed(1));

    // right: Delta G(xi), clipped to +-40 kJ/mol
    const YM = 40, yR = (d) => PB - (Math.max(-YM * 1.2, Math.min(YM * 1.2, d)) + YM) / (2 * YM) * (PB - PT), xR = (x) => R0 + x * (R1 - R0);
    dcurve.setAttribute("d", xs.map((x, i) => (i ? "L" : "M") + xR(x).toFixed(1) + "," + yR(slope(rx, x, dG0, c0)).toFixed(1)).join(""));
    zero.setAttribute("y1", yR(0)); zero.setAttribute("y2", yR(0)); zeroLab.setAttribute("y", yR(0) - 8);
    dMin.setAttribute("cx", xR(eq.xi).toFixed(1)); dMin.setAttribute("cy", yR(0).toFixed(1));
    dCur.setAttribute("cx", xR(xi).toFixed(1)); dCur.setAttribute("cy", yR(sc).toFixed(1));
    while (gTicks.firstChild) gTicks.removeChild(gTicks.firstChild);
    [-40, -20, 0, 20, 40].forEach((d) => {
      svg("line", { x1: R0 - 6, x2: R0, y1: yR(d), y2: yR(d), stroke: "var(--rg-muted)" }, gTicks);
      svg("text", { x: R0 - 10, y: yR(d) + 6, "font-size": 16, "text-anchor": "end", style: "fill: var(--rg-muted)" }, gTicks).textContent = d;
    });

    const Q = rx === "iso" ? xi / (1 - xi) : xi / (c0 * (1 - xi) ** 2);
    const dir = Math.abs(sc) < 0.05 ? "at equilibrium: no net reaction" : sc < 0 ? "ΔG < 0: the reaction runs forward, toward the red point" : "ΔG > 0: the reaction runs backward, toward the red point";
    const Kunit = rx === "iso" ? "" : " M<sup>−1</sup>";
    const extra = rx === "assoc" ? ` &nbsp; K<sub>d</sub> = 1/K = ${concText(1 / eq.K)}` : "";
    status.innerHTML = `K = exp(−ΔG°/RT) = ${sci(eq.K)}${Kunit}${extra} &nbsp; equilibrium extent ξ<sub>eq</sub> = ${eq.xi.toFixed(3)}<br>` +
      `at ξ = ${xi.toFixed(2)}: Q = ${sci(Q)}${Kunit}, ΔG = ΔG° + RT ln Q = ${Math.abs(sc) < 0.05 ? "0.0" : (sc > 0 ? "+" : "−") + Math.abs(sc).toFixed(1)} kJ/mol<br>${dir}`;
  }

  // slide xi down the curve to the minimum
  let raf = 0, alive = true;
  function relax() {
    cancelAnimationFrame(raf);
    const target = equilibrium(rx, dG0, 10 ** logc).xi, start = xi, t0 = performance.now(), dur = 900;
    const step = (t) => {
      if (!alive) return;
      const u = Math.min(1, (t - t0) / dur), w = 1 - (1 - u) ** 3;
      xi = start + (target - start) * w; sX.s.value = xi.toFixed(2); draw();
      if (u < 1) raf = requestAnimationFrame(step); else { xi = target; draw(); }
    };
    raf = requestAnimationFrame(step);
  }

  const html0 = typeof document !== "undefined" ? document.documentElement : null;
  const syncDark = () => {
    const dark = !!html0 && html0.classList.contains("dark");
    if (dark !== root.classList.contains("rg-dark")) root.classList.toggle("rg-dark", dark);
  };
  const obs = html0 && typeof MutationObserver !== "undefined" ? new MutationObserver(syncDark) : null;
  if (obs) obs.observe(html0, { attributes: true, attributeFilter: ["class"] });

  syncDark();
  draw();
  return () => { alive = false; cancelAnimationFrame(raf); if (obs) obs.disconnect(); };
}

export default { render };
export { gibbs, slope, equilibrium };
