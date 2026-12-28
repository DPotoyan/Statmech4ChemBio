// Debye-Hückel screening: the cloud of counter-charge around an ion, and the potential it leaves behind.
//
// A salt of cations z+ and anions z- at concentration c (mol/L) in a solvent of dielectric constant eps at 298 K.
//   Bjerrum length   l_B = e^2 / (4 pi eps0 eps k_B T) = 56.03 nm / eps        (0.715 nm in water)
//   ionic strength   I   = (c/2) (nu+ z+^2 + nu- z-^2)
//   Debye length     1/kappa,  kappa^2 = 8 pi l_B N_A I                         (0.304 nm / sqrt(I) in water)
//   potential energy of a unit test charge at distance r from the cation, ions of diameter a:
//     no salt    z+ l_B / r
//     with salt  z+ l_B exp(-kappa (r - a)) / ((1 + kappa a) r)
//   excess number density of counter-charge in the cloud: z+ kappa^2 exp(-kappa (r - a)) / (4 pi (1 + kappa a) r)
//   mean activity coefficient (extended law): ln gamma = -z+ z- l_B kappa / (2 (1 + kappa a))
// Left: the cloud around the central cation, shaded by its charge density, with the Debye and Bjerrum lengths.
// Right: the bare Coulomb energy (dashed) and the screened one (red) on the same distance scale.
//
// anywidget shape, export default { render({ model, el }) }, reading only model.get. No dependencies.
// Model keys, optional: fontSize (CSS size), salt ("11", "21" or "22", default "11"), logc (log10 of c in mol/L,
// -4 to 0.3, default -1), eps (dielectric constant, 10 to 80, default 78.4), note (false hides the caption).

const TEAL = "#107895", CARDINAL = "#C8102E", ORANGE = "#e07b00";
const SVGNS = "http://www.w3.org/2000/svg";
const A_ION = 0.4;                                                 // ion diameter, nm
const SALTS = {
  "11": { label: "1:1, NaCl", zp: 1, zm: 1, nup: 1, num: 1 },
  "21": { label: "2:1, CaCl₂", zp: 2, zm: 1, nup: 1, num: 2 },
  "22": { label: "2:2, MgSO₄", zp: 2, zm: 2, nup: 1, num: 1 },
};

const bjerrum = (eps) => 56.03 / eps;                              // nm, at 298.15 K
const ionicStrength = (c, s) => 0.5 * c * (s.nup * s.zp * s.zp + s.num * s.zm * s.zm);
const kappa = (c, s, eps) => Math.sqrt(8 * Math.PI * bjerrum(eps) * 0.6022 * ionicStrength(c, s));   // 1/nm
const lnGamma = (c, s, eps) => { const k = kappa(c, s, eps); return -s.zp * s.zm * bjerrum(eps) * k / (2 * (1 + k * A_ION)); };
// state of the solution: every length in nm
function solution(c, key, eps) {
  const s = SALTS[key], lb = bjerrum(eps), k = kappa(c, s, eps), lam = 1 / k;
  const nIons = 0.6022 * c * (s.nup + s.num);
  return { s, lb, k, lam, I: ionicStrength(c, s), nD: 4 * Math.PI / 3 * lam ** 3 * nIons,
    gamma: Math.exp(lnGamma(c, s, eps)), coupling: s.zp * s.zm * lb / A_ION };
}

const W = 1000, H = 400, PT = 22, PB = 342, P0 = 30, P1 = 350, R0 = 470, R1 = 975;
const RW = 4, RMAX = 4, EMAX = 4;                                  // half-width of the picture and plot ranges

const CSS = `
.ds-root { --ds-fg: #212529; --ds-muted: #6c757d; --ds-border: #ced4da; --ds-btn: #f8f9fa; --ds-card: #ffffff;
  --ds-teal: ${TEAL}; --ds-orange: ${ORANGE}; --ds-red: ${CARDINAL}; --ds-on: #e7f1f4; --ds-box: #f4f6f8;
  color: var(--ds-fg); background: var(--ds-card); border: 1px solid var(--ds-border); border-radius: 10px;
  padding: 0.7em 1em; text-align: left; line-height: 1.4; letter-spacing: normal; font-family: inherit;
  box-sizing: border-box; max-width: 100%; margin: 0.6em 0 1.2em; }
.ds-root.ds-dark { --ds-fg: #e9ecef; --ds-muted: #adb5bd; --ds-border: #495057; --ds-btn: #2b3035; --ds-card: #1e2125;
  --ds-teal: #45a9c6; --ds-orange: #f59f3a; --ds-red: #f05d6f; --ds-on: #1f3a44; --ds-box: #16191c; }
.ds-controls { display: flex; flex-wrap: wrap; align-items: center; gap: 0.4em 1.4em; margin: 0 0 0.4em; }
.ds-btns { display: flex; flex-wrap: wrap; align-items: center; gap: 0.35em; }
.ds-btn { font: inherit; color: var(--ds-fg); background: var(--ds-btn); border: 1px solid var(--ds-border);
  border-radius: 999px; padding: 0.12em 0.75em; cursor: pointer; line-height: 1.5; margin: 0; }
.ds-btn:hover { border-color: ${TEAL}; }
.ds-btn.ds-active { border-color: var(--ds-teal); background: var(--ds-on); font-weight: 600; }
.ds-slider { display: flex; align-items: center; gap: 0.5em; }
.ds-slider input { width: 9em; accent-color: ${TEAL}; }
.ds-slider .ds-val { min-width: 4.6em; font-variant-numeric: tabular-nums; }
.ds-plot { display: block; width: 100%; height: auto; }
.ds-plot text { font-family: inherit; fill: var(--ds-fg); }
.ds-status { font-weight: 600; margin: 0.2em 0 0; min-height: 4.3em; font-variant-numeric: tabular-nums; }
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
const fmtC = (c) => (c >= 0.1 ? c.toFixed(2) + " M" : c >= 0.001 ? (1000 * c).toFixed(c >= 0.01 ? 0 : 1) + " mM" : (1000 * c).toFixed(2) + " mM");
const fmtL = (x) => (x >= 10 ? x.toFixed(0) : x >= 1 ? x.toFixed(1) : x.toFixed(2)) + " nm";

function render({ model, el }) {
  const get = (k, d) => { try { const v = model.get(k); return v === undefined || v === null ? d : v; } catch (e) { return d; } };
  const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));

  const style = html("style", null, el); style.textContent = CSS;
  const root = html("div", "ds-root", el);
  root.setAttribute("data-prevent-swipe", "");
  root.style.fontSize = get("fontSize", "15px");

  let key = SALTS[get("salt", "11")] ? String(get("salt", "11")) : "11";
  let logc = clamp(+get("logc", -1), -4, 0.3);
  let eps = clamp(+get("eps", 78.4), 10, 80);

  // controls
  const controls = html("div", "ds-controls", root);
  const gS = html("div", "ds-btns", controls), bS = {};
  for (const k of Object.keys(SALTS)) {
    const b = html("button", "ds-btn", gS, SALTS[k].label); b.type = "button";
    b.addEventListener("click", () => { b.blur(); key = k; draw(); });
    bS[k] = b;
  }
  const slider = (label, min, max, step, value, fn) => {
    const wrap = html("label", "ds-slider", controls);
    html("span", null, wrap, label);
    const s = html("input", null, wrap); s.type = "range"; s.min = min; s.max = max; s.step = step; s.value = value;
    const v = html("span", "ds-val", wrap);
    s.addEventListener("input", () => { fn(+s.value); draw(); });
    return { s, v };
  };
  const sC = slider("salt", -4, 0.3, 0.01, logc, (x) => { logc = x; });
  const sE = slider("dielectric constant", 10, 80, 0.2, eps, (x) => { eps = x; });

  // picture and plot
  const plot = svg("svg", { viewBox: `0 0 ${W} ${H}`, class: "ds-plot", role: "img",
    "aria-label": "Cloud of counter-charge around an ion, and the Coulomb energy with and without salt" }, root);
  const id = "ds-" + Math.random().toString(36).slice(2, 8);
  const defs = svg("defs", {}, plot);
  svg("rect", { x: P0, y: PT, width: P1 - P0, height: PB - PT }, svg("clipPath", { id: id + "p" }, defs));
  svg("rect", { x: R0, y: PT, width: R1 - R0, height: PB - PT }, svg("clipPath", { id: id + "r" }, defs));
  const grad = svg("radialGradient", { id: id + "g", gradientUnits: "userSpaceOnUse" }, defs);
  const muted = "fill: var(--ds-muted)";

  // left: the cloud
  const cx = (P0 + P1) / 2, cy = (PT + PB) / 2, sc = (P1 - P0) / (2 * RW);     // pixels per nm
  grad.setAttribute("cx", cx); grad.setAttribute("cy", cy); grad.setAttribute("r", RW * Math.SQRT2 * sc);
  svg("rect", { x: P0, y: PT, width: P1 - P0, height: PB - PT, fill: "var(--ds-box)" }, plot);
  const gP = svg("g", { "clip-path": `url(#${id}p)` }, plot);
  svg("rect", { x: P0, y: PT, width: P1 - P0, height: PB - PT, fill: `url(#${id}g)` }, gP);
  const cLB = svg("circle", { cx, cy, fill: "none", stroke: "var(--ds-muted)", "stroke-width": 1.6, "stroke-dasharray": "2 5" }, gP);
  const cLD = svg("circle", { cx, cy, fill: "none", stroke: "var(--ds-red)", "stroke-width": 2.4, "stroke-dasharray": "9 6" }, gP);
  svg("circle", { cx, cy, r: 0.5 * A_ION * sc, fill: "var(--ds-orange)" }, gP);
  const ionLab = svg("text", { x: cx, y: cy + 5, "font-size": 13, "text-anchor": "middle", "font-weight": 700, style: "fill: #fff" }, gP);
  svg("rect", { x: P0, y: PT, width: P1 - P0, height: PB - PT, fill: "none", stroke: "var(--ds-border)" }, plot);
  svg("line", { x1: P0 + 14, x2: P0 + 14 + sc, y1: PB - 14, y2: PB - 14, stroke: "var(--ds-fg)", "stroke-width": 2.5 }, plot);
  svg("text", { x: P0 + 14 + sc / 2, y: PB - 22, "font-size": 16, "text-anchor": "middle" }, plot).textContent = "1 nm";
  svg("line", { x1: P0 + 12, x2: P0 + 46, y1: PT + 20, y2: PT + 20, stroke: "var(--ds-red)", "stroke-width": 2.4, "stroke-dasharray": "9 6" }, plot);
  svg("line", { x1: P0 + 12, x2: P0 + 46, y1: PT + 44, y2: PT + 44, stroke: "var(--ds-muted)", "stroke-width": 1.6, "stroke-dasharray": "2 5" }, plot);
  const ldLab = svg("text", { x: P0 + 54, y: PT + 26, "font-size": 17, "font-weight": 600, style: "fill: var(--ds-red)" }, plot);
  const lbLab = svg("text", { x: P0 + 54, y: PT + 50, "font-size": 17 }, plot);
  svg("text", { x: cx, y: H - 6, "font-size": 18, "text-anchor": "middle", style: muted }, plot).textContent = "counter-charge around a cation";

  // right: the potential
  const xR = (r) => R0 + (r / RMAX) * (R1 - R0), yR = (e) => PB - (e / EMAX) * (PB - PT);
  svg("line", { x1: R0, x2: R1, y1: PB, y2: PB, stroke: "var(--ds-muted)" }, plot);
  svg("line", { x1: R0, x2: R0, y1: PT, y2: PB, stroke: "var(--ds-muted)" }, plot);
  for (let r = 0; r <= RMAX; r++) {
    svg("line", { x1: xR(r), x2: xR(r), y1: PB, y2: PB + 6, stroke: "var(--ds-muted)" }, plot);
    svg("text", { x: xR(r), y: PB + 25, "font-size": 18, "text-anchor": "middle", style: muted }, plot).textContent = r;
  }
  for (let e = 0; e <= EMAX; e++) {
    svg("line", { x1: R0 - 6, x2: R0, y1: yR(e), y2: yR(e), stroke: "var(--ds-muted)" }, plot);
    svg("text", { x: R0 - 10, y: yR(e) + 6, "font-size": 18, "text-anchor": "end", style: muted }, plot).textContent = e;
  }
  svg("text", { x: (R0 + R1) / 2, y: H - 6, "font-size": 18, "text-anchor": "middle", style: muted }, plot).textContent = "distance from the ion r (nm)";
  svg("text", { x: R0 - 42, y: (PT + PB) / 2, "font-size": 18, "text-anchor": "middle", style: muted,
    transform: `rotate(-90 ${R0 - 42} ${(PT + PB) / 2})` }, plot).textContent = "energy of a unit charge / kT";
  const gR = svg("g", { "clip-path": `url(#${id}r)` }, plot);
  svg("rect", { x: R0, y: PT, width: xR(A_ION) - R0, height: PB - PT, fill: "var(--ds-orange)", "fill-opacity": 0.22 }, gR);
  svg("line", { x1: R0, x2: R1, y1: yR(1), y2: yR(1), stroke: "var(--ds-muted)", "stroke-dasharray": "3 4" }, gR);
  const vLD = svg("line", { y1: PT, y2: PB, stroke: "var(--ds-red)", "stroke-width": 1.6, "stroke-dasharray": "9 6" }, gR);
  const bare = svg("path", { fill: "none", stroke: "var(--ds-muted)", "stroke-width": 2.2, "stroke-dasharray": "7 5" }, gR);
  const scr = svg("path", { fill: "none", stroke: "var(--ds-red)", "stroke-width": 3.2 }, gR);
  svg("text", { x: R1 - 6, y: yR(1) - 8, "font-size": 16, "text-anchor": "end", style: muted }, plot).textContent = "thermal energy";
  svg("line", { x1: R1 - 150, x2: R1 - 112, y1: PT + 16, y2: PT + 16, stroke: "var(--ds-muted)", "stroke-width": 2.2, "stroke-dasharray": "7 5" }, plot);
  svg("text", { x: R1 - 104, y: PT + 22, "font-size": 17, style: muted }, plot).textContent = "no salt";
  svg("line", { x1: R1 - 150, x2: R1 - 112, y1: PT + 40, y2: PT + 40, stroke: "var(--ds-red)", "stroke-width": 3.2 }, plot);
  svg("text", { x: R1 - 104, y: PT + 46, "font-size": 17, "font-weight": 600, style: "fill: var(--ds-red)" }, plot).textContent = "with salt";
  svg("text", { x: (R0 + xR(A_ION)) / 2, y: PB - 8, "font-size": 15, "text-anchor": "middle", style: "fill: var(--ds-orange)" }, plot).textContent = "ion";

  const status = html("div", "ds-status", root);
  if (get("note", true) === false) status.style.display = "none";

  function draw() {
    const c = 10 ** logc, q = solution(c, key, eps), { s, lb, k, lam } = q;
    for (const kk of Object.keys(bS)) bS[kk].classList.toggle("ds-active", kk === key);
    sC.v.textContent = fmtC(c); sE.v.textContent = eps.toFixed(1);

    // the cloud: opacity follows the square root of the charge density, so that thin clouds stay visible
    const dens = (r) => s.zp * k * k * Math.exp(-k * (r - A_ION)) / (4 * Math.PI * (1 + k * A_ION) * r);
    grad.textContent = "";
    const rOut = RW * Math.SQRT2, nStop = 28;
    for (let i = 0; i <= nStop; i++) {
      const r = Math.max(0.5 * A_ION, rOut * (i / nStop) ** 1.6);
      svg("stop", { offset: (r / rOut).toFixed(4), "stop-color": "var(--ds-teal)",
        "stop-opacity": Math.min(0.92, 0.9 * (dens(Math.max(r, A_ION)) / 0.6) ** 0.4).toFixed(3) }, grad);
    }
    cLB.setAttribute("r", (lb * sc).toFixed(1)); cLD.setAttribute("r", (lam * sc).toFixed(1));
    ionLab.textContent = s.zp === 1 ? "+" : "2+";
    ldLab.textContent = "Debye length " + fmtL(lam);
    lbLab.textContent = "Bjerrum length " + fmtL(lb);

    // the two potentials, from the surface of the ion outward
    let d0 = "", d1 = "";
    const n = 240;
    for (let i = 0; i <= n; i++) {
      const r = A_ION + (RMAX - A_ION) * i / n;
      const e0 = s.zp * lb / r, e1 = e0 * Math.exp(-k * (r - A_ION)) / (1 + k * A_ION);
      d0 += (i ? "L" : "M") + xR(r).toFixed(1) + "," + yR(Math.min(e0, 3 * EMAX)).toFixed(1);
      d1 += (i ? "L" : "M") + xR(r).toFixed(1) + "," + yR(Math.min(e1, 3 * EMAX)).toFixed(1);
    }
    bare.setAttribute("d", d0); scr.setAttribute("d", d1);
    vLD.style.display = lam <= RMAX ? "" : "none";
    vLD.setAttribute("x1", xR(lam).toFixed(1)); vLD.setAttribute("x2", xR(lam).toFixed(1));

    const ka = k * A_ION;
    const verdict = q.coupling > 4 ? "Opposite ions bind at contact with several kT and form pairs: the theory underestimates the attraction."
      : ka > 1 ? "The Debye length is shorter than an ion: the theory is beyond its range."
        : q.nD < 1 ? "The cloud holds less than one ion at a time: it is an average over time, and the size of the ions matters."
          : "A wide cloud that holds many ions: the limiting law is reliable here.";
    status.innerHTML = `Ionic strength ${fmtC(q.I)}, &nbsp; Debye length ${fmtL(lam)}, &nbsp; Bjerrum length ${fmtL(lb)}, &nbsp; ` +
      `mean activity coefficient γ<sub>±</sub> = ${q.gamma.toFixed(q.gamma < 0.1 ? 3 : 2)}.<br>${verdict}`;
  }

  const html0 = typeof document !== "undefined" ? document.documentElement : null;
  const syncDark = () => {
    const dark = !!html0 && html0.classList.contains("dark");
    if (dark !== root.classList.contains("ds-dark")) root.classList.toggle("ds-dark", dark);
  };
  const obs = html0 && typeof MutationObserver !== "undefined" ? new MutationObserver(syncDark) : null;
  if (obs) obs.observe(html0, { attributes: true, attributeFilter: ["class"] });

  syncDark();
  draw();
  return () => { if (obs) obs.disconnect(); };
}

export default { render };
export { bjerrum, ionicStrength, kappa, lnGamma, solution };
