// A gas in a piston, live: heat, work, energy and entropy of the basic processes, with their signs.
//
// One mole of a monatomic ideal gas, E = (3/2) R T and p V = R T, starts at 298 K in 12.4 L (2 bar). The piston has
// two positions, 12.4 L and 24.8 L, and the walls are either insulating or in contact with a bath at 298 K. Moves:
//   slow, insulated  : quasistatic adiabatic expansion or compression. Q = 0, W = dE = C_V (T2 - T1), with
//                      T V^(2/3) constant; dS = 0
//   slow, in the bath: quasistatic isothermal expansion or compression at 298 K. dE = 0, W = -R T ln(V2/V1), Q = -W,
//                      dS_gas = R ln(V2/V1), dS_bath = -Q/T_bath; total 0
//   free expansion   : the piston is drawn back behind a divider, leaving vacuum, and the divider is removed.
//                      Q = W = dE = 0, dS_gas = R ln 2 with nothing else changed
//   contact with bath: thermal contact at fixed V when the gas is not at 298 K. W = 0, Q = dE = C_V (T_bath - T),
//                      dS_gas = C_V ln(T_bath/T), dS_bath = -Q/T_bath; total > 0
// Signs follow the first law as written in the course, dE = Q + W: positive when energy enters the gas (red),
// negative when it leaves (teal). The ledger on the right lists Q, W, dE and the entropy changes for the step under
// way and summed since the start, so a cycle that restores the gas shows at once whether the surroundings are
// restored too. The dots are a cartoon of the molecules: their speed follows sqrt(T), they do not collide.
//
// anywidget shape, export default { render({ model, el }) }, reading only model.get. No dependencies.
// Model keys, optional: fontSize (CSS size), entropy (false hides the entropy rows and the sentences about
// entropy), task, status and note (false hides the task at the top, the readout or the description).

const TEAL = "#107895", CARDINAL = "#C8102E", ORANGE = "#e07b00", PURPLE = "#6a3d9a";
const SVGNS = "http://www.w3.org/2000/svg";

// the gas: 1 mol, SI units except V in liters
const R = 8.314, CV = 1.5 * R, TB = 298, V0 = 12.4, V1 = 2 * V0, TMAX = 800;
const pressureBar = (V, T) => (R * T) / (V * 1e-3) / 1e5;
const atBath = (T) => Math.abs(T - TB) < 0.5;

// the step of a given kind from the state (V, T), with its bookkeeping in J and J/K; null when it is not allowed
function move(kind, V, T) {
  const out = V > 1.5 * V0;
  let V2 = V, T2 = T, Q = 0, W = 0, dSg = 0, dSb = 0, type = "qs";
  if (kind === "adiabatic") {
    V2 = out ? V0 : V1; T2 = T * (V / V2) ** (2 / 3); W = CV * (T2 - T);
    if (T2 > TMAX) return null;
  } else if (kind === "isothermal") {
    if (!atBath(T)) return null;
    V2 = out ? V0 : V1; W = -R * T * Math.log(V2 / V); Q = -W; dSg = R * Math.log(V2 / V); dSb = -Q / TB;
  } else if (kind === "free") {
    if (out) return null;
    V2 = V1; dSg = R * Math.log(V2 / V); type = "irr";
  } else if (kind === "contact") {
    if (atBath(T)) return null;
    T2 = TB; Q = CV * (T2 - T); dSg = CV * Math.log(T2 / T); dSb = -Q / TB; type = "irr";
  } else return null;
  return { kind, type, V, T, V2, T2, Q, W, dE: Q + W, dSg, dSb, expand: V2 > V };
}

// the same bookkeeping part of the way through a step, at volume Vc and temperature Tc
function partial(m, Vc, Tc, done) {
  if (done) return m;
  if (m.kind === "adiabatic") { const W = CV * (Tc - m.T); return { Q: 0, W, dE: W, dSg: 0, dSb: 0 }; }
  if (m.kind === "isothermal") {
    const W = -R * m.T * Math.log(Vc / m.V);
    return { Q: -W, W, dE: 0, dSg: R * Math.log(Vc / m.V), dSb: W / TB };
  }
  if (m.kind === "contact") { const Q = CV * (Tc - m.T); return { Q, W: 0, dE: Q, dSg: CV * Math.log(Tc / m.T), dSb: -Q / TB }; }
  return { Q: 0, W: 0, dE: 0, dSg: 0, dSb: 0 };                           // free expansion: no equilibrium states on the way
}

const W = 1000, H = 392;
const CX0 = 70, CX1 = 560, CY0 = 112, CY1 = 292, JK = 16;                // cylinder interior and wall jacket
const XP = (V) => CX0 + (V / V1) * 440;                                  // inner face of the piston
const LX = 655, C1 = 868, C2 = 985;                                      // ledger: labels, "this step", "since start"
const NP = 64, RAD = 4.2, SPEED = 150;

const CSS = `
.pg-root { --pg-fg: #212529; --pg-muted: #6c757d; --pg-border: #ced4da; --pg-btn: #f8f9fa; --pg-card: #ffffff;
  --pg-teal: ${TEAL}; --pg-orange: ${ORANGE}; --pg-red: ${CARDINAL}; --pg-purple: ${PURPLE}; --pg-wall: #495057;
  --pg-piston: #adb5bd; --pg-bath: rgba(224, 123, 0, 0.30); --pg-rule: #dee2e6; --pg-on: #e7f1f4;
  color: var(--pg-fg); background: var(--pg-card); border: 1px solid var(--pg-border); border-radius: 10px;
  padding: 0.7em 1em; text-align: left; line-height: 1.4; letter-spacing: normal; font-family: inherit;
  box-sizing: border-box; max-width: 100%; margin: 0.6em 0 1.2em; }
.pg-root.pg-dark { --pg-fg: #e9ecef; --pg-muted: #adb5bd; --pg-border: #495057; --pg-btn: #2b3035; --pg-card: #1e2125;
  --pg-teal: #45a9c6; --pg-orange: #f59f3a; --pg-red: #f05d6f; --pg-purple: #b18be0; --pg-wall: #ced4da;
  --pg-piston: #6c757d; --pg-bath: rgba(245, 159, 58, 0.34); --pg-rule: #495057; --pg-on: #1f3a44; }
.pg-task { background: var(--pg-on); border-left: 4px solid var(--pg-teal); border-radius: 4px; padding: 0.2em 0.7em;
  margin: 0 0 0.5em; }
.pg-task b { color: var(--pg-teal); }
.pg-controls { display: flex; flex-wrap: wrap; align-items: center; gap: 0.4em 1.2em; margin: 0 0 0.3em; }
.pg-btns { display: flex; flex-wrap: wrap; align-items: center; gap: 0.35em; }
.pg-btn { font: inherit; color: var(--pg-fg); background: var(--pg-btn); border: 1px solid var(--pg-border);
  border-radius: 999px; padding: 0.12em 0.75em; cursor: pointer; line-height: 1.5; margin: 0; }
.pg-btn:hover:not(:disabled) { border-color: ${TEAL}; }
.pg-btn:disabled { opacity: 0.4; cursor: default; }
.pg-btn.pg-qs { border-color: var(--pg-teal); }
.pg-btn.pg-irr { border-color: var(--pg-orange); }
.pg-plot { display: block; width: 100%; height: auto; }
.pg-plot text { font-family: inherit; fill: var(--pg-fg); font-variant-numeric: tabular-nums; }
.pg-status { font-weight: 600; margin: 0.2em 0 0; min-height: 4.2em; font-variant-numeric: tabular-nums; }
.pg-note { color: var(--pg-muted); }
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

const fmt = (x, d = 2) => (Math.abs(x) < 0.5 * 10 ** -d ? (0).toFixed(d) : (x > 0 ? "+" : "−") + Math.abs(x).toFixed(d));
const kJ = (x) => fmt(x / 1000) + " kJ", JK_ = (x) => fmt(x) + " J/K";
const signOf = (x, eps) => (Math.abs(x) < eps ? 0 : x > 0 ? 1 : -1);
const smooth = (u) => u * u * (3 - 2 * u);

// color of the molecules: blue when colder than the bath, teal at 298 K, red when hotter
const mix = (a, b, t) => "rgb(" + a.map((x, i) => Math.round(x + (b[i] - x) * Math.max(0, Math.min(1, t)))).join(",") + ")";
const C_COLD = [59, 91, 219], C_MID = [16, 120, 149], C_HOT = [200, 16, 46];
const gasColor = (T) => (T <= TB ? mix(C_COLD, C_MID, (T - 180) / (TB - 180)) : mix(C_MID, C_HOT, (T - TB) / 180));

function gauss() {
  let u = 0, v = 0;
  while (u === 0) u = Math.random();
  while (v === 0) v = Math.random();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

function render({ model, el }) {
  const get = (k, d) => { try { const v = model.get(k); return v === undefined || v === null ? d : v; } catch (e) { return d; } };
  const showS = get("entropy", true) !== false;

  const style = html("style", null, el); style.textContent = CSS;
  const root = html("div", "pg-root", el);
  root.setAttribute("data-prevent-swipe", "");
  root.style.fontSize = get("fontSize", "15px");

  // state
  let V = V0, T = TB, walls = "ins", last = null, anim = null;
  let tot = { Q: 0, W: 0, dE: 0, dSg: 0, dSb: 0 }, nsteps = 0;
  let Vc = V, Tc = T, divider = false;                                   // what is drawn right now

  const task = html("div", "pg-task", root);
  if (get("task", true) === false) task.style.display = "none";
  task.innerHTML = "<b>Task.</b> &nbsp;1. Double the volume in each of the three ways and compare " +
    (showS ? "Q, W, ΔE and ΔS" : "Q, W and ΔE") + ". &nbsp;2. After each, bring the gas back to 12.4 L and 298 K. " +
    "&nbsp;3. After which expansion can everything, gas and surroundings, be put back?";

  // controls
  const controls = html("div", "pg-controls", root);
  const buttons = {};
  const group = (label) => { const g = html("div", "pg-btns", controls); html("span", null, g, label); return g; };
  const button = (parent, text, kind, cls) => {
    const b = html("button", "pg-btn " + (cls || ""), parent, text); b.type = "button";
    b.addEventListener("click", () => { b.blur(); kind === "reset" ? reset() : step(kind); });
    if (kind !== "reset") buttons[kind] = b;
    return b;
  };
  const gSlow = group("slow:");
  button(gSlow, "expand, insulated", "adiabatic", "pg-qs"); button(gSlow, "expand, in bath", "isothermal", "pg-qs");
  const gFast = group("sudden:");
  button(gFast, "free expansion", "free", "pg-irr"); button(gFast, "contact with bath", "contact", "pg-irr");
  button(html("div", "pg-btns", controls), "reset", "reset");

  // picture
  const plot = svg("svg", { viewBox: `0 0 ${W} ${H}`, class: "pg-plot", role: "img",
    "aria-label": "a gas in a cylinder with a piston, and a table of the heat, work, energy change and entropy changes of each process" }, root);
  const uid = Math.random().toString(36).slice(2, 8), hatchId = "pg-hatch-" + uid, clipId = "pg-clip-" + uid;
  const defs = svg("defs", {}, plot);
  const hatch = svg("pattern", { id: hatchId, width: 7, height: 7, patternUnits: "userSpaceOnUse", patternTransform: "rotate(45)" }, defs);
  svg("line", { x1: 0, y1: 0, x2: 0, y2: 7, stroke: "var(--pg-muted)", "stroke-width": 2.6 }, hatch);
  const clipRect = svg("rect", { x: CX0, y: CY0, height: CY1 - CY0 }, svg("clipPath", { id: clipId }, defs));

  const gauge = svg("text", { x: CX0 - JK, y: 40, "font-size": 21, "font-weight": 600, "xml:space": "preserve" }, plot);
  const jacket = svg("path", { d: `M${CX0 - JK},${CY0 - JK}H${CX1}V${CY0}H${CX0}V${CY1}H${CX1}V${CY1 + JK}H${CX0 - JK}Z` }, plot);
  const tint = svg("rect", { x: CX0, y: CY0, height: CY1 - CY0, "fill-opacity": 0.1 }, plot);
  const gDots = svg("g", { "clip-path": `url(#${clipId})` }, plot);
  svg("path", { d: `M${CX1},${CY0}H${CX0}V${CY1}H${CX1}`, fill: "none", stroke: "var(--pg-wall)", "stroke-width": 2.6 }, plot);
  const vac = svg("text", { y: (CY0 + CY1) / 2 + 6, "font-size": 18, "text-anchor": "middle", style: "fill: var(--pg-muted)" }, plot);
  vac.textContent = "vacuum";
  const div = svg("line", { x1: XP(V0), x2: XP(V0), y1: CY0, y2: CY1, stroke: "var(--pg-red)", "stroke-width": 3, "stroke-dasharray": "7 5" }, plot);
  const divLab = svg("text", { x: XP(V0) + 8, y: CY1 + JK + 22, "font-size": 17, "text-anchor": "middle", style: "fill: var(--pg-red)" }, plot);
  divLab.textContent = "divider";
  const piston = svg("g", {}, plot);
  svg("rect", { x: 0, y: CY0 + 1.5, width: 14, height: CY1 - CY0 - 3, fill: "var(--pg-piston)", stroke: "var(--pg-wall)", "stroke-width": 1.5 }, piston);
  svg("rect", { x: 14, y: (CY0 + CY1) / 2 - 5, width: 62, height: 10, fill: "var(--pg-piston)", stroke: "var(--pg-wall)", "stroke-width": 1.5 }, piston);
  svg("rect", { x: 76, y: (CY0 + CY1) / 2 - 22, width: 9, height: 44, rx: 2, fill: "var(--pg-piston)", stroke: "var(--pg-wall)", "stroke-width": 1.5 }, piston);
  const wallLab = svg("text", { x: CX0 - JK, y: CY0 - JK - 10, "font-size": 18, "font-weight": 600 }, plot);

  // arrows for work (at the piston rod) and heat (through the bottom wall)
  const arrow = (parent) => ({ line: svg("line", { "stroke-width": 5, "stroke-linecap": "round" }, parent), head: svg("path", {}, parent) });
  const gW = svg("g", {}, plot), aW = arrow(gW);
  const wLab = svg("text", { "font-size": 19, "font-weight": 600 }, gW);
  const gQ = svg("g", {}, plot), aQ = arrow(gQ);
  const qLab = svg("text", { "font-size": 19, "font-weight": 600 }, gQ);
  function setArrow(a, x1, y1, x2, y2, color) {                           // from (x1, y1) to (x2, y2), head at the end
    const L = Math.hypot(x2 - x1, y2 - y1), ux = (x2 - x1) / L, uy = (y2 - y1) / L, h = 15, w = 9;
    const bx = x2 - ux * h, by = y2 - uy * h;
    a.line.setAttribute("x1", x1); a.line.setAttribute("y1", y1); a.line.setAttribute("x2", bx); a.line.setAttribute("y2", by);
    a.line.setAttribute("stroke", color);
    a.head.setAttribute("d", `M${x2},${y2}L${bx - uy * w},${by + ux * w}L${bx + uy * w},${by - ux * w}Z`);
    a.head.setAttribute("fill", color);
  }

  // ledger
  const rows = [["Q", "Q"], ["W", "W"], ["ΔE", "dE"]];
  if (showS) rows.push(["ΔS gas", "dSg"], ["ΔS bath", "dSb"], ["ΔS total", "dSt"]);
  const head = (x, text) => { svg("text", { x, y: 62, "font-size": 17, "text-anchor": "end", style: "fill: var(--pg-muted)" }, plot).textContent = text; };
  head(C1, "this step"); head(C2, "since start");
  svg("line", { x1: LX, x2: C2, y1: 74, y2: 74, stroke: "var(--pg-rule)", "stroke-width": 1.5 }, plot);
  const cells = {};
  rows.forEach(([label, key], i) => {
    const y = 106 + 37 * i + (i > 2 ? 16 : 0);
    if (i === 3) svg("line", { x1: LX, x2: C2, y1: y - 34, y2: y - 34, stroke: "var(--pg-rule)", "stroke-width": 1.5 }, plot);
    svg("text", { x: LX, y, "font-size": 20, "font-weight": key === "dE" || key === "dSt" ? 700 : 400 }, plot).textContent = label;
    cells[key] = [C1, C2].map((x) => svg("text", { x, y, "font-size": 20, "text-anchor": "end", "font-weight": 600 }, plot));
  });
  const yKey = showS ? 356 : 250;
  svg("line", { x1: LX, x2: C2, y1: yKey - 24, y2: yKey - 24, stroke: "var(--pg-rule)", "stroke-width": 1.5 }, plot);
  svg("text", { x: LX, y: yKey, "font-size": 17, style: "fill: var(--pg-red)" }, plot).textContent = "+  enters the gas";
  svg("text", { x: LX, y: yKey + 26, "font-size": 17, style: "fill: var(--pg-teal)" }, plot).textContent = "−  leaves the gas";

  const status = html("div", "pg-status", root);
  if (get("status", true) === false) status.style.display = "none";
  const note = html("div", "pg-note", root);
  if (get("note", true) === false) note.style.display = "none";
  note.innerHTML = "One mole of a monatomic ideal gas, starting at 298 K and 12.4 L. Slow steps pass through equilibrium " +
    "states; the sudden ones do not. The table follows the first law, ΔE = Q + W, counted as received by the gas." +
    (showS ? " The bath is the only part of the surroundings whose entropy changes." : "");

  // molecules
  const parts = [];
  for (let i = 0; i < NP; i++) {
    parts.push({ x: CX0 + RAD + Math.random() * (XP(V0) - CX0 - 2 * RAD), y: CY0 + RAD + Math.random() * (CY1 - CY0 - 2 * RAD),
      ux: gauss(), uy: gauss(), node: svg("circle", { r: RAD }, gDots) });
  }
  function moveParts(dt) {
    const s = SPEED * Math.sqrt(Tc / TB), xr = (divider ? XP(V0) : XP(Vc)) - RAD, xl = CX0 + RAD, yt = CY0 + RAD, yb = CY1 - RAD;
    for (const p of parts) {
      p.x += p.ux * s * dt; p.y += p.uy * s * dt;
      if (p.x < xl) { p.x = 2 * xl - p.x; p.ux = Math.abs(p.ux); }
      if (p.x > xr) { p.x = Math.max(xl, Math.min(xr, 2 * xr - p.x)); p.ux = -Math.abs(p.ux); }
      if (p.y < yt) { p.y = 2 * yt - p.y; p.uy = Math.abs(p.uy); }
      if (p.y > yb) { p.y = 2 * yb - p.y; p.uy = -Math.abs(p.uy); }
      if (p.y < yt || p.y > yb) p.y = Math.max(yt, Math.min(yb, p.y));
      p.node.setAttribute("cx", p.x.toFixed(1)); p.node.setAttribute("cy", p.y.toFixed(1));
    }
  }

  const tone = (x, eps) => (signOf(x, eps) > 0 ? "var(--pg-red)" : signOf(x, eps) < 0 ? "var(--pg-teal)" : "var(--pg-muted)");

  function stepText(m) {
    if (!m) return "Pick a process and watch the signs: + means energy enters the gas, − means it leaves.";
    const t1 = Math.round(m.T), t2 = Math.round(m.T2);
    if (m.kind === "adiabatic") {
      return (m.expand
        ? `Slow expansion, insulated: Q = 0. The gas pushes the piston out, W = ΔE = ${kJ(m.W)}, and cools from ${t1} K to ${t2} K.`
        : `Slow compression, insulated: Q = 0. The piston pushes the gas in, W = ΔE = ${kJ(m.W)}, and it warms from ${t1} K to ${t2} K.`) +
        (showS ? " ΔS = 0: reversible." : "");
    }
    if (m.kind === "isothermal") {
      return (m.expand
        ? `Slow expansion in the bath: T stays at ${t1} K, so ΔE = 0. The gas does work, W = ${kJ(m.W)}, and takes in the same amount as heat, Q = ${kJ(m.Q)}.`
        : `Slow compression in the bath: T stays at ${t1} K, so ΔE = 0. Work goes in, W = ${kJ(m.W)}, and the same amount leaves as heat, Q = ${kJ(m.Q)}.`) +
        (showS ? ` ΔS<sub>gas</sub> = ${JK_(m.dSg)}, ΔS<sub>bath</sub> = ${JK_(m.dSb)}: total 0, reversible.` : "");
    }
    if (m.kind === "free") {
      return "Free expansion: the piston is drawn back behind a divider, then the divider is removed and the gas fills the vacuum. " +
        "Nothing pushes back and the walls are insulated: " +
        `W = 0, Q = 0, ΔE = 0, and T stays at ${t1} K.` +
        (showS ? ` Yet ΔS<sub>gas</sub> = ${JK_(m.dSg)} while nothing else changed: irreversible.` : "");
    }
    return `Contact with the bath at fixed V: W = 0. Heat ${m.Q > 0 ? "enters" : "leaves"} across a temperature gap, ` +
      `Q = ΔE = ${kJ(m.Q)}, until the gas is at ${t2} K.` +
      (showS ? ` ΔS<sub>gas</sub> + ΔS<sub>bath</sub> = ${JK_(m.dSg + m.dSb)} > 0: irreversible.` : "");
  }

  function whereText() {
    if (!nsteps) return "";
    const home = V < 1.5 * V0 && atBath(T), dSt = tot.dSg + tot.dSb;
    if (home) {
      if (Math.abs(tot.W) < 1 && Math.abs(dSt) < 1e-6) return "The gas is back at its start and so are the surroundings: every step was reversible.";
      return `The gas is back at its start, but the surroundings are not: ${kJ(tot.W)} of work went in and came out as heat` +
        (showS ? `, and the bath gained ${JK_(tot.dSb)}.` : ".") + " Something on the way was irreversible.";
    }
    if (!atBath(T)) {
      return `The gas is at ${Math.round(T)} K and the bath at ${TB} K: a slow step in the bath needs them equal. ` +
        "Compress or expand insulated, or put the two in contact.";
    }
    return "Now bring the gas back to 12.4 L and 298 K. Are the surroundings back as well?";
  }

  function draw(cur) {                                                   // cur: bookkeeping of the step shown, or null
    const xp = XP(Vc);
    piston.setAttribute("transform", `translate(${xp.toFixed(1)} 0)`);
    tint.setAttribute("width", Math.max(0, (divider ? XP(V0) : xp) - CX0).toFixed(1));
    clipRect.setAttribute("width", Math.max(0, xp - CX0).toFixed(1));
    const col = gasColor(Tc);
    tint.setAttribute("fill", col); gDots.setAttribute("fill", col);
    jacket.setAttribute("fill", walls === "bath" ? "var(--pg-bath)" : `url(#${hatchId})`);
    wallLab.textContent = walls === "bath" ? `walls in a bath at ${TB} K` : "insulated walls: Q = 0";
    wallLab.setAttribute("style", `fill: var(${walls === "bath" ? "--pg-orange" : "--pg-muted"})`);
    gauge.textContent = `V = ${Vc.toFixed(1)} L  ·  T = ${Math.round(Tc)} K  ·  p = ${pressureBar(Vc, Tc).toFixed(2)} bar`;
    const showDiv = divider ? "" : "none";
    div.style.display = showDiv; divLab.style.display = showDiv; vac.style.display = showDiv;
    vac.setAttribute("x", ((XP(V0) + xp) / 2).toFixed(1));
    vac.style.display = divider && xp - XP(V0) > 90 ? "" : "none";

    // arrows of the step shown
    const m = last, yRod = (CY0 + CY1) / 2;
    if (m && signOf(m.W, 1)) {
      const outward = m.W < 0, x1 = xp + 24, x2 = xp + 84, color = outward ? "var(--pg-teal)" : "var(--pg-red)";
      setArrow(aW, outward ? x1 : x2, yRod - 30, outward ? x2 : x1, yRod - 30, color);
      wLab.setAttribute("x", xp + 24); wLab.setAttribute("y", yRod - 50);
      wLab.setAttribute("style", `fill: ${color}`); wLab.textContent = `W = ${kJ(cur ? cur.W : m.W)}`;
      gW.style.display = "";
    } else if (m) {
      gW.style.display = ""; aW.line.setAttribute("stroke", "none"); aW.head.setAttribute("fill", "none");
      wLab.setAttribute("x", xp + 24); wLab.setAttribute("y", yRod - 50);
      wLab.setAttribute("style", "fill: var(--pg-muted)"); wLab.textContent = "W = 0";
    } else gW.style.display = "none";
    if (m && signOf(m.Q, 1)) {
      const into = m.Q > 0, x = 250, y1 = CY1 + JK + 46, y2 = CY1 - 26, color = into ? "var(--pg-red)" : "var(--pg-teal)";
      setArrow(aQ, x, into ? y1 : y2, x, into ? y2 : y1, color);
      qLab.setAttribute("x", x + 16); qLab.setAttribute("y", CY1 + JK + 46);
      qLab.setAttribute("style", `fill: ${color}`); qLab.textContent = `Q = ${kJ(cur ? cur.Q : m.Q)}`;
      gQ.style.display = "";
    } else gQ.style.display = "none";

    // ledger
    const c = cur || { Q: 0, W: 0, dE: 0, dSg: 0, dSb: 0 }, running = anim ? c : { Q: 0, W: 0, dE: 0, dSg: 0, dSb: 0 };
    const now = anim ? c : (last || c);
    const put = (key, a, b, f, eps) => {
      if (!cells[key]) return;
      cells[key][0].textContent = f(a); cells[key][0].setAttribute("style", `fill: ${tone(a, eps)}`);
      cells[key][1].textContent = f(b); cells[key][1].setAttribute("style", `fill: ${tone(b, eps)}`);
    };
    put("Q", now.Q, tot.Q + running.Q, kJ, 5); put("W", now.W, tot.W + running.W, kJ, 5); put("dE", now.dE, tot.dE + running.dE, kJ, 5);
    put("dSg", now.dSg, tot.dSg + running.dSg, JK_, 0.005); put("dSb", now.dSb, tot.dSb + running.dSb, JK_, 0.005);
    put("dSt", now.dSg + now.dSb, tot.dSg + tot.dSb + running.dSg + running.dSb, JK_, 0.005);
  }

  function refresh() {                                                   // buttons and status, between steps
    const out = V > 1.5 * V0, verb = out ? "compress" : "expand";
    buttons.adiabatic.textContent = `${verb}, insulated`; buttons.isothermal.textContent = `${verb}, in bath`;
    for (const k in buttons) buttons[k].disabled = !!anim || !move(k, V, T);
    const where = anim ? "" : whereText();
    status.innerHTML = stepText(last) + (where ? "<br>" + where : "");
  }

  function finish() {                                                    // commit the step under way
    const m = anim.m;
    V = m.V2; T = m.T2; Vc = V; Tc = T; divider = false;
    for (const k in tot) tot[k] += m[k];
    nsteps++; anim = null;
    draw(m); refresh();
  }

  function step(kind) {
    if (anim) return;
    const m = move(kind, V, T);
    if (!m) return;
    last = m;
    walls = kind === "isothermal" || kind === "contact" ? "bath" : "ins";
    anim = { m, t0: performance.now(), dur: kind === "free" ? 2200 : kind === "contact" ? 1600 : 2800 };
    refresh();
  }

  function reset() {
    anim = null; V = V0; T = TB; Vc = V; Tc = T; divider = false; walls = "ins"; last = null; nsteps = 0;
    tot = { Q: 0, W: 0, dE: 0, dSg: 0, dSb: 0 };
    for (const p of parts) if (p.x > XP(V0) - RAD) p.x = CX0 + RAD + Math.random() * (XP(V0) - CX0 - 2 * RAD);
    draw(null); refresh();
  }

  // dark mode, off-screen pause, animation loop
  const html0 = typeof document !== "undefined" ? document.documentElement : null;
  const syncDark = () => {
    const dark = !!html0 && html0.classList.contains("dark");
    if (dark !== root.classList.contains("pg-dark")) root.classList.toggle("pg-dark", dark);
  };
  const obs = html0 && typeof MutationObserver !== "undefined" ? new MutationObserver(syncDark) : null;
  if (obs) obs.observe(html0, { attributes: true, attributeFilter: ["class"] });
  let visible = true, raf = 0, alive = true, tPrev = 0;
  const io = typeof IntersectionObserver !== "undefined"
    ? new IntersectionObserver((entries) => { visible = entries[entries.length - 1].isIntersecting; }) : null;
  if (io) io.observe(root);

  function tick(t) {
    if (!alive) return;
    const dt = Math.min(0.05, Math.max(0, (t - tPrev) / 1000)); tPrev = t;
    if (visible) {
      if (anim) {
        const m = anim.m, u = Math.min(1, (t - anim.t0) / anim.dur);
        if (u >= 1) finish();
        else {
          if (m.kind === "free") {                                       // piston back behind the divider, then the divider goes
            const a = Math.min(1, u / 0.32);
            Vc = m.V + (m.V2 - m.V) * smooth(a); divider = u < 0.45; Tc = m.T;
          } else if (m.kind === "contact") {
            Tc = m.T + (m.T2 - m.T) * smooth(u);
          } else {
            Vc = m.V + (m.V2 - m.V) * smooth(u);
            Tc = m.kind === "adiabatic" ? m.T * (m.V / Vc) ** (2 / 3) : m.T;
          }
          draw(partial(m, Vc, Tc, false));
        }
      }
      moveParts(dt);
    }
    raf = requestAnimationFrame(tick);
  }

  syncDark();
  reset();
  raf = requestAnimationFrame(tick);
  return () => { alive = false; cancelAnimationFrame(raf); if (obs) obs.disconnect(); if (io) io.disconnect(); };
}

export default { render };
export { move, partial, pressureBar, R, CV, TB, V0 };
