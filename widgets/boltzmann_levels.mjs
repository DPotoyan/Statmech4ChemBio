// Boltzmann populations of an energy ladder against temperature.
//
// Levels E_i with degeneracies g_i are populated as p_i = g_i exp(-E_i / kT) / Z, Z = sum_i g_i exp(-E_i / kT).
// Four ladders, each in units of its own level constant eps and measured from its ground state:
//   two      two levels, E = 0, 1 (eps = the gap)
//   ho       harmonic oscillator, E_n = n (eps = hbar omega)
//   rotor    rigid rotor, E_J = J(J + 1), g_J = 2J + 1 (eps = hbar^2 / 2I = k theta_rot)
//   box      particle in a 1D box, E_n = n^2 - 1 (eps = h^2 / 8mL^2)
// Temperature is in units of eps / k_B. Z, the average energy and the heat capacity C = (<E^2> - <E>^2) / kT^2 come
// from the direct sum over levels, so the Schottky peak of the two-level system, the Einstein freeze-out of the
// oscillator and the most populated J of the rotor all appear as the slider moves.
// Left: the lowest levels as a ladder, each with a bar for its population. Right: C and <E> against T (log scale),
// with the present temperature marked.
//
// anywidget shape, export default { render({ model, el }) }, reading only model.get. No dependencies.
// Model keys, optional: fontSize (CSS size), system ("two", "ho", "rotor" or "box"), T (starting temperature),
// status and note (false hides the verdict or the description).

const TEAL = "#107895", CARDINAL = "#C8102E", ORANGE = "#e07b00";
const SVGNS = "http://www.w3.org/2000/svg";

const SYSTEMS = {
  two: { name: "two-level", unit: "the gap ε", count: 2, shown: 2, E: (i) => i, g: () => 1, label: (i) => (i ? "excited" : "ground"), limit: 0 },
  ho: { name: "harmonic oscillator", unit: "ħω", count: 1500, shown: 12, E: (i) => i, g: () => 1, label: (i) => `n = ${i}`, limit: 1 },
  rotor: { name: "rigid rotor", unit: "ħ²/2I", count: 200, shown: 7, E: (i) => i * (i + 1), g: (i) => 2 * i + 1,
    label: (i) => `J = ${i}  (g = ${2 * i + 1})`, limit: 1 },
  box: { name: "particle in a box", unit: "h²/8mL²", count: 400, shown: 7, E: (i) => (i + 1) * (i + 1) - 1, g: () => 1,
    label: (i) => `n = ${i + 1}`, limit: 0.5 },
};
const ORDER = ["two", "ho", "rotor", "box"];
const TMIN = 0.05, TMAX = 30;

// energies and degeneracies of a ladder, lowest level first
function levels(system) {
  const s = SYSTEMS[system], E = new Float64Array(s.count), g = new Float64Array(s.count);
  for (let i = 0; i < s.count; i++) { E[i] = s.E(i); g[i] = s.g(i); }
  return { E, g };
}

// partition function, populations, average energy (units of eps) and heat capacity (units of k_B) at temperature T
function thermo(system, T, lv = levels(system)) {
  const { E, g } = lv, n = E.length, p = new Float64Array(n);
  let Z = 0;
  for (let i = 0; i < n; i++) { p[i] = g[i] * Math.exp(-E[i] / T); Z += p[i]; }
  let U = 0, U2 = 0;
  for (let i = 0; i < n; i++) { p[i] /= Z; U += p[i] * E[i]; U2 += p[i] * E[i] * E[i]; }
  return { T, Z, p, U, C: (U2 - U * U) / (T * T) };
}

const W = 1000, H = 420, PT = 34, PB = 384, LX0 = 178, LX1 = 262, BX0 = 276, BX1 = 580;
const QL = 690, QR = 980, CT = 34, CB = 184, UT = 234, UB = 384, NPTS = 140;

const CSS = `
.bl-root { --bl-fg: #212529; --bl-muted: #6c757d; --bl-border: #ced4da; --bl-btn: #f8f9fa; --bl-card: #ffffff;
  --bl-teal: ${TEAL}; --bl-orange: ${ORANGE}; --bl-red: ${CARDINAL}; --bl-on: #e7f1f4; --bl-grid: #e9ecef;
  color: var(--bl-fg); background: var(--bl-card); border: 1px solid var(--bl-border); border-radius: 10px;
  padding: 0.7em 1em; text-align: left; line-height: 1.4; letter-spacing: normal; font-family: inherit;
  box-sizing: border-box; max-width: 100%; margin: 0.6em 0 1.2em; }
.bl-root.bl-dark { --bl-fg: #e9ecef; --bl-muted: #adb5bd; --bl-border: #495057; --bl-btn: #2b3035; --bl-card: #1e2125;
  --bl-teal: #45a9c6; --bl-orange: #f59f3a; --bl-red: #f05d6f; --bl-on: #1f3a44; --bl-grid: #343a40; }
.bl-controls { display: flex; flex-wrap: wrap; align-items: center; gap: 0.4em 1.2em; margin: 0 0 0.3em; }
.bl-btns { display: flex; flex-wrap: wrap; gap: 0.35em; }
.bl-btn { font: inherit; color: var(--bl-fg); background: var(--bl-btn); border: 1px solid var(--bl-border);
  border-radius: 999px; padding: 0.12em 0.75em; cursor: pointer; line-height: 1.5; margin: 0; }
.bl-btn:hover { border-color: ${TEAL}; }
.bl-btn.bl-active { border-color: var(--bl-teal); background: var(--bl-on); font-weight: 600; }
.bl-slider { display: flex; align-items: center; gap: 0.5em; }
.bl-slider input { width: 13em; max-width: 50vw; accent-color: ${TEAL}; }
.bl-val { font-variant-numeric: tabular-nums; min-width: 3.2em; color: var(--bl-muted); }
.bl-plot { display: block; width: 100%; height: auto; }
.bl-plot text { font-family: inherit; fill: var(--bl-fg); }
.bl-status { font-weight: 600; margin: 0.2em 0 0; min-height: 2.8em; font-variant-numeric: tabular-nums; }
.bl-note { color: var(--bl-muted); }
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
  const root = html("div", "bl-root", el);
  root.setAttribute("data-prevent-swipe", "");
  root.style.fontSize = get("fontSize", "15px");

  let current = SYSTEMS[get("system", "ho")] ? get("system", "ho") : "ho";
  let T = Math.max(TMIN, Math.min(TMAX, +get("T", 1) || 1));
  const LMIN = Math.log10(TMIN), LMAX = Math.log10(TMAX);

  // controls: the ladder and the temperature (logarithmic slider)
  const controls = html("div", "bl-controls", root);
  const btns = html("div", "bl-btns", controls);
  const buttons = {};
  ORDER.forEach((key) => {
    const b = html("button", "bl-btn", btns, SYSTEMS[key].name); b.type = "button";
    b.addEventListener("click", () => { b.blur(); choose(key); });
    buttons[key] = b;
  });
  const box = html("label", "bl-slider", controls);
  html("span", null, box).innerHTML = "temperature k<sub>B</sub>T / ε";
  const input = html("input", null, box); input.type = "range"; input.min = LMIN; input.max = LMAX; input.step = 0.005; input.value = Math.log10(T);
  const val = html("span", "bl-val", box);
  input.addEventListener("change", () => input.blur());

  // plot: the ladder on the left, heat capacity and energy against temperature on the right
  const plot = svg("svg", { viewBox: `0 0 ${W} ${H}`, class: "bl-plot", role: "img",
    "aria-label": "an energy ladder with the population of each level, beside the heat capacity and average energy against temperature" }, root);
  const lab = (x, y, s, o = {}) => { const t = svg("text", Object.assign({ x, y, "font-size": 16 }, o), plot); t.textContent = s; return t; };
  const muted = "fill: var(--bl-muted)";
  lab(16, (PT + PB) / 2, "energy →", { "text-anchor": "middle", transform: `rotate(-90 16 ${(PT + PB) / 2})`, style: muted });
  lab(BX0, PT - 12, "population of each level", { style: muted });
  const ladder = svg("g", {}, plot);
  const more = lab(BX1, PT - 12, "", { "text-anchor": "end", style: muted });

  const X = (t) => QL + (Math.log10(t) - LMIN) / (LMAX - LMIN) * (QR - QL);
  for (const [top, bot] of [[CT, CB], [UT, UB]]) {
    svg("line", { x1: QL, x2: QL, y1: top, y2: bot, stroke: "var(--bl-muted)" }, plot);
    svg("line", { x1: QL, x2: QR, y1: bot, y2: bot, stroke: "var(--bl-muted)" }, plot);
    for (const t of [0.1, 1, 10]) {
      svg("line", { x1: X(t), x2: X(t), y1: bot, y2: bot + 5, stroke: "var(--bl-muted)" }, plot);
      lab(X(t), bot + 20, t, { "text-anchor": "middle", style: muted, "font-size": 14 });
    }
  }
  lab(QR, UB + 34, "temperature (log scale) →", { "text-anchor": "end", style: muted, "font-size": 14 });
  const titleC = svg("text", { x: QL + 8, y: CT + 4, "font-size": 16 }, plot);
  titleC.innerHTML = 'heat capacity C / k<tspan dy="0.3em" font-size="75%">B</tspan>';
  lab(QL + 8, UT + 4, "average energy ⟨E⟩ / ε");
  const CMAX = 1.25, YC = (c) => CB - Math.max(0, Math.min(CMAX, c)) / CMAX * (CB - CT);
  const cTick = lab(QL - 8, YC(1) + 5, "1", { "text-anchor": "end", style: muted, "font-size": 14 });
  svg("line", { x1: QL - 5, x2: QL, y1: YC(1), y2: YC(1), stroke: "var(--bl-muted)" }, plot);
  lab(QL - 8, CB + 5, "0", { "text-anchor": "end", style: muted, "font-size": 14 });
  lab(QL - 8, UB + 5, "0", { "text-anchor": "end", style: muted, "font-size": 14 });
  const uTick = lab(QL - 8, UT + 16, "", { "text-anchor": "end", style: muted, "font-size": 14 });
  const limit = svg("line", { x1: QL, x2: QR, stroke: "var(--bl-muted)", "stroke-width": 1.4, "stroke-dasharray": "6 5" }, plot);
  const limitLab = lab(QR, 0, "equipartition", { "text-anchor": "end", style: muted, "font-size": 14 });
  const pC = svg("path", { fill: "none", stroke: "var(--bl-orange)", "stroke-width": 2.4, "stroke-linejoin": "round" }, plot);
  const pU = svg("path", { fill: "none", stroke: "var(--bl-teal)", "stroke-width": 2.4, "stroke-linejoin": "round" }, plot);
  const guides = [[CT, CB], [UT, UB]].map(([top, bot]) =>
    svg("line", { y1: top, y2: bot, stroke: "var(--bl-muted)", "stroke-width": 1.2, "stroke-dasharray": "3 4" }, plot));
  const dotC = svg("circle", { r: 6.5, fill: "var(--bl-red)" }, plot), dotU = svg("circle", { r: 6.5, fill: "var(--bl-red)" }, plot);

  const status = html("div", "bl-status", root);
  if (get("status", true) === false) status.style.display = "none";
  const note = html("div", "bl-note", root);
  if (get("note", true) === false) note.style.display = "none";

  const cache = {};                                                  // per ladder: levels, curves, drawn rows
  let rows = [], uMax = 1;

  function build() {
    const s = SYSTEMS[current];
    if (!cache[current]) {
      const lv = levels(current), curve = [];
      for (let i = 0; i < NPTS; i++) {
        const t = Math.pow(10, LMIN + (LMAX - LMIN) * i / (NPTS - 1)), th = thermo(current, t, lv);
        curve.push({ t, C: th.C, U: th.U });
      }
      cache[current] = { lv, curve };
    }
    const { lv, curve } = cache[current];
    while (ladder.firstChild) ladder.removeChild(ladder.firstChild);
    const eTop = lv.E[s.shown - 1] || 1, Y = (e) => PB - 14 - e / eTop * (PB - PT - 34);
    rows = [];
    for (let i = 0; i < s.shown; i++) {
      const y = Y(lv.E[i]);
      svg("line", { x1: LX0, x2: LX1, y1: y, y2: y, stroke: "var(--bl-fg)", "stroke-width": 2.2 }, ladder);
      const t = svg("text", { x: LX0 - 10, y: y + 5, "text-anchor": "end", "font-size": 15 }, ladder); t.textContent = s.label(i);
      const bar = svg("rect", { x: BX0, y: y - 6, height: 12, rx: 3, fill: "var(--bl-teal)" }, ladder);
      const num = svg("text", { y: y + 5, "font-size": 14, style: muted }, ladder);
      rows.push({ bar, num });
    }
    uMax = curve[NPTS - 1].U || 1;
    const YU = (u) => UB - Math.max(0, Math.min(uMax, u)) / uMax * (UB - UT - 22);
    let dC = "", dU = "";
    curve.forEach((q, i) => {
      const c = i ? "L" : "M", x = X(q.t).toFixed(1);
      dC += c + x + "," + YC(q.C).toFixed(1); dU += c + x + "," + YU(q.U).toFixed(1);
    });
    pC.setAttribute("d", dC); pU.setAttribute("d", dU);
    uTick.textContent = fmt(uMax); uTick.setAttribute("y", YU(uMax) + 5);
    limit.style.display = s.limit > 0 ? "" : "none"; limitLab.style.display = s.limit > 0 ? "" : "none";
    limit.setAttribute("y1", YC(s.limit)); limit.setAttribute("y2", YC(s.limit));
    limitLab.setAttribute("y", YC(s.limit) - 6);
    limitLab.textContent = s.limit === 1 ? "equipartition: 1" : "equipartition: ½";
    cTick.style.display = s.limit === 1 ? "none" : "";
    note.innerHTML = `Energies in units of ε = ${s.unit}, measured from the ground state; temperature in ε / k<sub>B</sub>. ` +
      "Bars: p<sub>i</sub> = g<sub>i</sub> e<sup>−E<sub>i</sub>/k<sub>B</sub>T</sup> / Z for the lowest levels. " +
      "Orange: heat capacity. Teal curve: average energy. Both come from the sum over levels.";
    return YU;
  }

  let YU = null;
  function update() {
    const s = SYSTEMS[current], { lv } = cache[current], th = thermo(current, T, lv);
    val.textContent = fmt(T);
    let shownSum = 0, pMax = 0, iMax = 0;
    for (let i = 0; i < s.shown; i++) { shownSum += th.p[i]; if (th.p[i] > pMax) { pMax = th.p[i]; iMax = i; } }
    rows.forEach((r, i) => {
      const w = Math.max(1.5, th.p[i] / pMax * (BX1 - BX0 - 60));
      r.bar.setAttribute("width", w.toFixed(1));
      r.bar.setAttribute("fill", i === iMax ? "var(--bl-red)" : "var(--bl-teal)");
      r.num.setAttribute("x", (BX0 + w + 8).toFixed(1));
      r.num.textContent = th.p[i] >= 0.0005 ? th.p[i].toFixed(3) : "0";
    });
    more.textContent = shownSum < 0.995 ? `${(100 * (1 - shownSum)).toFixed(0)}% in higher levels` : "";
    const x = X(T);
    guides.forEach((gd) => { gd.setAttribute("x1", x); gd.setAttribute("x2", x); });
    dotC.setAttribute("cx", x); dotC.setAttribute("cy", YC(th.C));
    dotU.setAttribute("cx", x); dotU.setAttribute("cy", YU(th.U));

    let v;
    if (current === "two") {
      v = T < 0.2 ? "Frozen: k<sub>B</sub>T is far below the gap, so everything sits in the ground level."
        : T < 0.8 ? "Schottky peak: k<sub>B</sub>T is comparable to the gap, where the populations change fastest."
          : "Saturating: the two levels approach equal populations, there is nothing left to absorb, and C falls back to zero.";
    } else if (current === "ho") {
      v = T < 0.2 ? "Frozen out: k<sub>B</sub>T ≪ ħω, the oscillator sits in its ground state and C → 0 (Einstein)."
        : T < 2 ? "Thawing: the first excited levels fill, and C climbs toward its classical value."
          : "Classical: many levels are populated and C → k<sub>B</sub>, as equipartition says.";
    } else if (current === "rotor") {
      v = `Most populated level: J = ${iMax}. The degeneracy 2J + 1 grows with J while the Boltzmann factor falls.` +
        (T > 3 ? " C → k<sub>B</sub>: two rotational degrees of freedom." : "");
    } else {
      v = T < 0.6 ? "Frozen: k<sub>B</sub>T is below the first gap of 3ε, so the particle stays in n = 1."
        : T < 8 ? "The spacing grows with n, so the levels thaw slowly."
          : "Classical: C → k<sub>B</sub>/2, one quadratic degree of freedom.";
    }
    status.innerHTML = `k<sub>B</sub>T = ${fmt(T)} ε &nbsp; Z = ${fmt(th.Z)} &nbsp; ⟨E⟩ = ${fmt(th.U)} ε &nbsp; ` +
      `C = ${th.C.toFixed(3)} k<sub>B</sub><br>${v}`;
  }

  function choose(key) {
    current = key;
    ORDER.forEach((k) => buttons[k].classList.toggle("bl-active", k === key));
    YU = build();
    update();
  }
  input.addEventListener("input", () => { T = Math.pow(10, +input.value); update(); });

  const html0 = typeof document !== "undefined" ? document.documentElement : null;
  const syncDark = () => {
    const dark = !!html0 && html0.classList.contains("dark");
    if (dark !== root.classList.contains("bl-dark")) root.classList.toggle("bl-dark", dark);
  };
  const obs = html0 && typeof MutationObserver !== "undefined" ? new MutationObserver(syncDark) : null;
  if (obs) obs.observe(html0, { attributes: true, attributeFilter: ["class"] });

  choose(current);
  syncDark();
  return () => { if (obs) obs.disconnect(); };
}

export default { render };
export { levels, thermo, SYSTEMS };
