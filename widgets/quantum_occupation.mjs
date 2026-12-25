// Mean occupation of the levels of a ladder for bosons, fermions and classical particles.
//
// N particles share a ladder of equally spaced, nondegenerate levels, eps_k = k eps (k = 0, 1, 2, ...), at temperature T.
// The mean occupation of level k is
//   bosons      n_k = 1 / (exp((eps_k - mu) / kT) - 1)
//   fermions    n_k = 1 / (exp((eps_k - mu) / kT) + 1)
//   classical   n_k = exp(-(eps_k - mu) / kT)
// and the chemical potential mu is found by bisection so that the occupations add up to N.
// At high temperature every level holds much less than one particle and the three laws agree. At low temperature
// fermions fill the lowest N levels one each (the Fermi sea) and bosons collect in the ground level.
// Left: the lowest levels as a ladder with a bar for the mean occupation under the chosen statistics.
// Right: the occupation against the level energy for all three statistics, on a logarithmic scale.
//
// anywidget shape, export default { render({ model, el }) }, reading only model.get. No dependencies.
// Model keys, optional: fontSize (CSS size), stat ("bose", "fermi" or "classical"), N (number of particles, 1 to 12),
// T (starting temperature in units of eps / k_B), status and note (false hides the verdict or the description).

const TEAL = "#107895", CARDINAL = "#C8102E", ORANGE = "#e07b00";
const SVGNS = "http://www.w3.org/2000/svg";

const STATS = {
  bose: { name: "bosons", color: "var(--qo-red)" },
  fermi: { name: "fermions", color: "var(--qo-teal)" },
  classical: { name: "classical", color: "var(--qo-orange)" },
};
const ORDER = ["bose", "fermi", "classical"];
const TMIN = 0.05, TMAX = 30, NMAX = 12, K = 900, SHOWN = 12, EMAX = 15;

// chemical potential (units of eps) and mean occupations of the levels for N particles at temperature T
function occupations(stat, N, T) {
  const n = new Float64Array(K);
  if (stat === "classical") {
    let z = 0;
    for (let k = 0; k < K; k++) { n[k] = Math.exp(-k / T); z += n[k]; }
    for (let k = 0; k < K; k++) n[k] *= N / z;
    return { mu: T * Math.log(N / z), n };
  }
  const sign = stat === "bose" ? -1 : 1;
  const occ = (k, mu) => {
    const x = (k - mu) / T;
    if (x > 700) return 0;
    return sign < 0 ? 1 / Math.expm1(x) : 1 / (Math.exp(x) + 1);
  };
  const total = (mu) => { let s = 0; for (let k = 0; k < K; k++) s += occ(k, mu); return s; };
  let lo = -60 * T - 20, hi = stat === "bose" ? -1e-13 : K;
  for (let i = 0; i < 90; i++) {
    const mid = 0.5 * (lo + hi);
    if (total(mid) < N) lo = mid; else hi = mid;
  }
  const mu = 0.5 * (lo + hi);
  for (let k = 0; k < K; k++) n[k] = occ(k, mu);
  return { mu, n };
}

const W = 1000, H = 420, PT = 40, PB = 384, LX0 = 96, LX1 = 180, BX0 = 194, BX1 = 520;
const QL = 650, QR = 980, QT = 40, QB = 360, LOGMIN = -3, LOGMAX = Math.log10(30);

const CSS = `
.qo-root { --qo-fg: #212529; --qo-muted: #6c757d; --qo-border: #ced4da; --qo-btn: #f8f9fa; --qo-card: #ffffff;
  --qo-teal: ${TEAL}; --qo-orange: ${ORANGE}; --qo-red: ${CARDINAL}; --qo-on: #e7f1f4;
  color: var(--qo-fg); background: var(--qo-card); border: 1px solid var(--qo-border); border-radius: 10px;
  padding: 0.7em 1em; text-align: left; line-height: 1.4; letter-spacing: normal; font-family: inherit;
  box-sizing: border-box; max-width: 100%; margin: 0.6em 0 1.2em; }
.qo-root.qo-dark { --qo-fg: #e9ecef; --qo-muted: #adb5bd; --qo-border: #495057; --qo-btn: #2b3035; --qo-card: #1e2125;
  --qo-teal: #45a9c6; --qo-orange: #f59f3a; --qo-red: #f05d6f; --qo-on: #1f3a44; }
.qo-controls { display: flex; flex-wrap: wrap; align-items: center; gap: 0.4em 1.2em; margin: 0 0 0.3em; }
.qo-btns { display: flex; flex-wrap: wrap; gap: 0.35em; }
.qo-btn { font: inherit; color: var(--qo-fg); background: var(--qo-btn); border: 1px solid var(--qo-border);
  border-radius: 999px; padding: 0.12em 0.75em; cursor: pointer; line-height: 1.5; margin: 0; }
.qo-btn:hover { border-color: ${TEAL}; }
.qo-btn.qo-active { border-color: var(--qo-teal); background: var(--qo-on); font-weight: 600; }
.qo-slider { display: flex; align-items: center; gap: 0.5em; }
.qo-slider input { width: 9em; max-width: 40vw; accent-color: ${TEAL}; }
.qo-val { font-variant-numeric: tabular-nums; min-width: 2.6em; color: var(--qo-muted); }
.qo-plot { display: block; width: 100%; height: auto; }
.qo-plot text { font-family: inherit; fill: var(--qo-fg); }
.qo-status { font-weight: 600; margin: 0.2em 0 0; min-height: 2.8em; font-variant-numeric: tabular-nums; }
.qo-note { color: var(--qo-muted); }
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
const fmt = (v) => (Math.abs(v) >= 100 ? v.toFixed(0) : Math.abs(v) >= 10 ? v.toFixed(1) : v.toFixed(2));

function render({ model, el }) {
  const get = (k, d) => { try { const v = model.get(k); return v === undefined || v === null ? d : v; } catch (e) { return d; } };

  const style = html("style", null, el); style.textContent = CSS;
  const root = html("div", "qo-root", el);
  root.setAttribute("data-prevent-swipe", "");
  root.style.fontSize = get("fontSize", "15px");

  let current = STATS[get("stat", "fermi")] ? get("stat", "fermi") : "fermi";
  let N = Math.max(1, Math.min(NMAX, Math.round(+get("N", 6) || 6)));
  let T = Math.max(TMIN, Math.min(TMAX, +get("T", 1) || 1));
  const LMIN = Math.log10(TMIN), LMAX = Math.log10(TMAX);

  // controls: the statistics, the number of particles and the temperature (logarithmic slider)
  const controls = html("div", "qo-controls", root);
  const btns = html("div", "qo-btns", controls);
  const buttons = {};
  ORDER.forEach((key) => {
    const b = html("button", "qo-btn", btns, STATS[key].name); b.type = "button";
    b.addEventListener("click", () => { b.blur(); current = key; update(); });
    buttons[key] = b;
  });
  const boxN = html("label", "qo-slider", controls);
  html("span", null, boxN, "particles N");
  const inN = html("input", null, boxN); inN.type = "range"; inN.min = 1; inN.max = NMAX; inN.step = 1; inN.value = N;
  const valN = html("span", "qo-val", boxN);
  const boxT = html("label", "qo-slider", controls);
  html("span", null, boxT).innerHTML = "temperature k<sub>B</sub>T / ε";
  const inT = html("input", null, boxT); inT.type = "range"; inT.min = LMIN; inT.max = LMAX; inT.step = 0.005; inT.value = Math.log10(T);
  const valT = html("span", "qo-val", boxT);
  for (const i of [inN, inT]) i.addEventListener("change", () => i.blur());

  const plot = svg("svg", { viewBox: `0 0 ${W} ${H}`, class: "qo-plot", role: "img",
    "aria-label": "an energy ladder with the mean occupation of each level, beside the occupation against energy for bosons, fermions and classical particles" }, root);
  const lab = (x, y, s, o = {}) => { const t = svg("text", Object.assign({ x, y, "font-size": 16 }, o), plot); t.textContent = s; return t; };
  const muted = "fill: var(--qo-muted)";

  // left: the ladder
  lab(16, (PT + PB) / 2, "energy →", { "text-anchor": "middle", transform: `rotate(-90 16 ${(PT + PB) / 2})`, style: muted });
  lab(BX0, PT - 16, "mean occupation of each level", { style: muted });
  const YL = (k) => PB - 12 - k / (SHOWN - 1) * (PB - PT - 26);
  const rows = [];
  for (let k = 0; k < SHOWN; k++) {
    const y = YL(k);
    svg("line", { x1: LX0, x2: LX1, y1: y, y2: y, stroke: "var(--qo-fg)", "stroke-width": 2.2 }, plot);
    lab(LX0 - 10, y + 5, k === 0 ? "ε = 0" : `${k}`, { "text-anchor": "end", "font-size": 15 });
    const bar = svg("rect", { x: BX0, y: y - 7, height: 14, rx: 3 }, plot);
    const num = svg("text", { y: y + 5, "font-size": 14, style: muted }, plot);
    rows.push({ bar, num });
  }
  const muLine = svg("line", { x1: LX0 - 6, x2: LX1 + 6, stroke: "var(--qo-fg)", "stroke-width": 1.4, "stroke-dasharray": "5 4" }, plot);
  const muLab = lab(LX1 + 4, 0, "μ", { "font-size": 15 });

  // right: occupation against energy, logarithmic scale
  const X = (e) => QL + e / EMAX * (QR - QL);
  const Y = (n) => QB - (Math.max(LOGMIN, Math.min(LOGMAX, Math.log10(Math.max(n, 1e-300)))) - LOGMIN) / (LOGMAX - LOGMIN) * (QB - QT);
  svg("line", { x1: QL, x2: QL, y1: QT, y2: QB, stroke: "var(--qo-muted)" }, plot);
  svg("line", { x1: QL, x2: QR, y1: QB, y2: QB, stroke: "var(--qo-muted)" }, plot);
  for (const [v, s] of [[0.001, "0.001"], [0.01, "0.01"], [0.1, "0.1"], [1, "1"], [10, "10"]]) {
    svg("line", { x1: QL - 5, x2: QL, y1: Y(v), y2: Y(v), stroke: "var(--qo-muted)" }, plot);
    lab(QL - 8, Y(v) + 5, s, { "text-anchor": "end", style: muted, "font-size": 14 });
  }
  for (const e of [0, 5, 10, 15]) {
    svg("line", { x1: X(e), x2: X(e), y1: QB, y2: QB + 5, stroke: "var(--qo-muted)" }, plot);
    lab(X(e), QB + 20, e, { "text-anchor": "middle", style: muted, "font-size": 14 });
  }
  lab(QR, QB + 40, "level energy / ε →", { "text-anchor": "end", style: muted, "font-size": 14 });
  lab(QL + 8, QT - 16, "mean occupation (log scale)", { style: muted });
  svg("line", { x1: QL, x2: QR, y1: Y(1), y2: Y(1), stroke: "var(--qo-muted)", "stroke-width": 1.2, "stroke-dasharray": "3 4" }, plot);
  lab(QR, Y(1) - 6, "one per level", { "text-anchor": "end", style: muted, "font-size": 14 });
  const curves = {}, legend = {};
  ORDER.forEach((key, i) => {
    curves[key] = svg("path", { fill: "none", stroke: STATS[key].color, "stroke-linejoin": "round" }, plot);
    legend[key] = lab(QR, QT + 12 + 20 * i, STATS[key].name, { "text-anchor": "end", "font-size": 15, style: `fill: ${STATS[key].color}` });
  });
  const dots = svg("g", {}, plot);

  const status = html("div", "qo-status", root);
  if (get("status", true) === false) status.style.display = "none";
  const note = html("div", "qo-note", root);
  if (get("note", true) === false) note.style.display = "none";
  note.innerHTML = "Levels ε<sub>k</sub> = kε, one state each, shared by N particles. The chemical potential μ is set so that the " +
    "occupations add up to N. Left: the chosen statistics. Right: all three at the same N and T, with the chosen one drawn thick.";

  function update() {
    valN.textContent = N; valT.textContent = fmt(T);
    ORDER.forEach((k) => buttons[k].classList.toggle("qo-active", k === current));
    const all = {};
    ORDER.forEach((key) => { all[key] = occupations(key, N, T); });
    const res = all[current], n = res.n;

    let nMax = 1;
    for (let k = 0; k < SHOWN; k++) nMax = Math.max(nMax, n[k]);
    let shown = 0;
    rows.forEach((r, k) => {
      const w = Math.max(1.5, n[k] / nMax * (BX1 - BX0 - 70));
      r.bar.setAttribute("width", w.toFixed(1));
      r.bar.setAttribute("fill", STATS[current].color);
      r.num.setAttribute("x", (BX0 + w + 8).toFixed(1));
      r.num.textContent = n[k] >= 0.0005 ? (n[k] >= 10 ? n[k].toFixed(1) : n[k].toFixed(3)) : "0";
      shown += n[k];
    });
    const muIn = res.mu >= -0.6 && res.mu <= SHOWN - 0.5;
    muLine.style.display = muIn ? "" : "none"; muLab.style.display = muIn ? "" : "none";
    if (muIn) {
      const y = YL(res.mu);
      muLine.setAttribute("y1", y); muLine.setAttribute("y2", y); muLab.setAttribute("y", y - 5);
    }

    ORDER.forEach((key) => {
      let d = "";
      for (let k = 0; k <= EMAX; k++) d += (k ? "L" : "M") + X(k).toFixed(1) + "," + Y(all[key].n[k]).toFixed(1);
      curves[key].setAttribute("d", d);
      curves[key].setAttribute("stroke-width", key === current ? 3.4 : 1.6);
      curves[key].setAttribute("stroke-dasharray", key === current ? "" : "6 4");
      legend[key].setAttribute("font-weight", key === current ? 700 : 400);
    });
    while (dots.firstChild) dots.removeChild(dots.firstChild);
    for (let k = 0; k <= EMAX; k++) {
      if (n[k] >= 1e-3) svg("circle", { cx: X(k), cy: Y(n[k]), r: 4.5, fill: STATS[current].color }, dots);
    }

    const n0 = n[0], dilute = all.classical.n[0] < 0.15;
    let v;
    if (dilute) {
      v = "Classical regime: every level holds much less than one particle, and the three statistics agree.";
    } else if (current === "fermi") {
      v = T < 0.3 ? `Fermi sea: the lowest ${N} level${N > 1 ? "s are" : " is"} full and the rest empty. Only the levels near μ can change.`
        : "Degenerate fermions: no level holds more than one particle, so the particles are pushed up the ladder.";
    } else if (current === "bose") {
      v = n0 / N > 0.5 ? `Condensing: ${(100 * n0 / N).toFixed(0)}% of the particles sit in the ground level, and μ is just below it.`
        : "Degenerate bosons: the low levels hold more particles than the classical law allows.";
    } else {
      v = "The classical law puts more than one particle in the low levels, where real particles must be bosons or fermions.";
    }
    status.innerHTML = `N = ${N} &nbsp; k<sub>B</sub>T = ${fmt(T)} ε &nbsp; μ = ${fmt(res.mu)} ε &nbsp; ` +
      `ground level: ${n0 >= 10 ? n0.toFixed(1) : n0.toFixed(2)}<br>${v}`;
  }

  inN.addEventListener("input", () => { N = +inN.value; update(); });
  inT.addEventListener("input", () => { T = Math.pow(10, +inT.value); update(); });

  const html0 = typeof document !== "undefined" ? document.documentElement : null;
  const syncDark = () => {
    const dark = !!html0 && html0.classList.contains("dark");
    if (dark !== root.classList.contains("qo-dark")) root.classList.toggle("qo-dark", dark);
  };
  const obs = html0 && typeof MutationObserver !== "undefined" ? new MutationObserver(syncDark) : null;
  if (obs) obs.observe(html0, { attributes: true, attributeFilter: ["class"] });

  update();
  syncDark();
  return () => { if (obs) obs.disconnect(); };
}

export default { render };
export { occupations };
