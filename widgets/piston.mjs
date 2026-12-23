// A gas in a piston, live: three ways to double the volume, with the heat, work, energy and entropy of each.
//
// One mole of a monatomic ideal gas, E = (3/2) R T and p V = R T, starts at 298 K in 12.4 L. Each button plays one
// expansion to 24.8 L from that same starting state:
//   slow, insulated : quasistatic adiabatic. Q = 0, W = dE = C_V (T2 - T1) with T V^(2/3) constant; dS = 0
//   slow, in bath   : quasistatic isothermal at 298 K. dE = 0, W = -R T ln 2, Q = -W, dS_gas = R ln 2,
//                     dS_bath = -Q/T_bath; total 0
//   free expansion  : the piston is drawn back behind a divider, leaving vacuum, and the divider is removed.
//                     Q = W = dE = 0, dS_gas = R ln 2 with nothing else changed
// Signs follow the first law as written in the course, dE = Q + W: positive when energy enters the gas (red),
// negative when it leaves (teal). The dots are a cartoon of the molecules: their speed follows sqrt(T), they do not
// collide.
//
// Layout: one row of buttons, the picture on the left with no text but the letters Q and W on the arrows, and on the
// right the one place to read: a one-sentence caption and a table of numbers.
//
// anywidget shape, export default { render({ model, el }) }, reading only model.get. No dependencies.
// Model keys, optional: fontSize (CSS size), entropy (false hides the entropy rows and the word reversible).

const TEAL = "#107895", CARDINAL = "#C8102E", ORANGE = "#e07b00";
const SVGNS = "http://www.w3.org/2000/svg";

// the gas: 1 mol, SI units except V in liters
const R = 8.314, CV = 1.5 * R, TB = 298, V0 = 12.4, V1 = 2 * V0;

// the expansion of a given kind from (V0, TB) to V1, with its bookkeeping in J and J/K; null for an unknown kind
function move(kind) {
  const V = V0, T = TB, V2 = V1;
  let T2 = T, Q = 0, W = 0, dSg = 0, dSb = 0;
  if (kind === "adiabatic") { T2 = T * (V / V2) ** (2 / 3); W = CV * (T2 - T); }
  else if (kind === "isothermal") { W = -R * T * Math.log(V2 / V); Q = -W; dSg = R * Math.log(V2 / V); dSb = -Q / TB; }
  else if (kind === "free") { dSg = R * Math.log(V2 / V); }
  else return null;
  return { kind, V, T, V2, T2, Q, W, dE: Q + W, dSg, dSb };
}

// the same bookkeeping part of the way through, at volume Vc and temperature Tc
function partial(m, Vc, Tc) {
  if (m.kind === "adiabatic") { const W = CV * (Tc - m.T); return { Q: 0, W, dE: W, dSg: 0, dSb: 0 }; }
  if (m.kind === "isothermal") {
    const W = -R * m.T * Math.log(Vc / m.V);
    return { Q: -W, W, dE: 0, dSg: R * Math.log(Vc / m.V), dSb: W / TB };
  }
  return { Q: 0, W: 0, dE: 0, dSg: 0, dSb: 0 };                           // free expansion: no equilibrium states on the way
}

const W = 640, H = 300;
const CX0 = 36, CX1 = 540, CY0 = 36, CY1 = 216, JK = 16;                 // cylinder interior and wall jacket
const XP = (V) => CX0 + (V / V1) * 440;                                  // inner face of the piston
const NP = 64, RAD = 4.2, SPEED = 150;

const CSS = `
.pg-root { --pg-fg: #212529; --pg-muted: #6c757d; --pg-border: #ced4da; --pg-btn: #f8f9fa; --pg-card: #ffffff;
  --pg-teal: ${TEAL}; --pg-orange: ${ORANGE}; --pg-red: ${CARDINAL}; --pg-wall: #495057;
  --pg-piston: #adb5bd; --pg-bath: rgba(224, 123, 0, 0.30); --pg-rule: #dee2e6; --pg-on: #e7f1f4;
  color: var(--pg-fg); background: var(--pg-card); border: 1px solid var(--pg-border); border-radius: 10px;
  padding: 0.8em 1.1em; text-align: left; line-height: 1.4; letter-spacing: normal; font-family: inherit;
  box-sizing: border-box; max-width: 100%; margin: 0.6em 0 1.2em; }
.pg-root.pg-dark { --pg-fg: #e9ecef; --pg-muted: #adb5bd; --pg-border: #495057; --pg-btn: #2b3035; --pg-card: #1e2125;
  --pg-teal: #45a9c6; --pg-orange: #f59f3a; --pg-red: #f05d6f; --pg-wall: #ced4da;
  --pg-piston: #6c757d; --pg-bath: rgba(245, 159, 58, 0.34); --pg-rule: #495057; --pg-on: #1f3a44; }
.pg-btns { display: flex; flex-wrap: wrap; align-items: center; gap: 0.5em; margin: 0 0 0.6em; }
.pg-btn { font: inherit; color: var(--pg-fg); background: var(--pg-btn); border: 1.5px solid var(--pg-border);
  border-radius: 999px; padding: 0.15em 0.95em; cursor: pointer; line-height: 1.5; margin: 0; }
.pg-btn:hover { border-color: var(--pg-teal); }
.pg-btn.pg-active { background: var(--pg-on); border-color: var(--pg-teal); font-weight: 600; }
.pg-body { display: flex; flex-wrap: wrap; align-items: center; gap: 0.6em 1.6em; }
.pg-plot { display: block; flex: 3 1 20em; min-width: 0; height: auto; }
.pg-plot text { font-family: inherit; font-weight: 700; }
.pg-panel { flex: 2 1 13em; min-width: 0; }
.pg-caption { font-weight: 600; min-height: 2.8em; margin: 0 0 0.5em; }
.pg-table { display: grid; grid-template-columns: auto 1fr; column-gap: 1.2em; row-gap: 0.14em;
  font-size: 1.12em; font-variant-numeric: tabular-nums; }
.pg-table .pg-val { text-align: right; font-weight: 600; }
.pg-table .pg-strong { font-weight: 700; }
.pg-table .pg-rule { grid-column: 1 / -1; border-top: 1.5px solid var(--pg-rule); margin: 0.22em 0; }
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

// color of the molecules: blue when colder than the bath, teal at 298 K
const mix = (a, b, t) => "rgb(" + a.map((x, i) => Math.round(x + (b[i] - x) * Math.max(0, Math.min(1, t)))).join(",") + ")";
const gasColor = (T) => mix([59, 91, 219], [16, 120, 149], (T - 180) / (TB - 180));

function gauss() {
  let u = 0, v = 0;
  while (u === 0) u = Math.random();
  while (v === 0) v = Math.random();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

const KINDS = [["adiabatic", "slow, insulated"], ["isothermal", "slow, in bath"], ["free", "free expansion"]];

function render({ model, el }) {
  const get = (k, d) => { try { const v = model.get(k); return v === undefined || v === null ? d : v; } catch (e) { return d; } };
  const showS = get("entropy", true) !== false;

  const style = html("style", null, el); style.textContent = CSS;
  const root = html("div", "pg-root", el);
  root.setAttribute("data-prevent-swipe", "");
  root.style.fontSize = get("fontSize", "15px");

  // state: the expansion shown (null before the first click), the animation under way, and what is drawn right now
  let shown = null, anim = null, Vc = V0, Tc = TB, divider = false;

  // buttons
  const btns = html("div", "pg-btns", root), buttons = {};
  for (const [kind, text] of KINDS) {
    const b = html("button", "pg-btn", btns, text); b.type = "button";
    b.addEventListener("click", () => { b.blur(); play(kind); });
    buttons[kind] = b;
  }

  // picture
  const body = html("div", "pg-body", root);
  const plot = svg("svg", { viewBox: `0 0 ${W} ${H}`, class: "pg-plot", role: "img",
    "aria-label": "a gas in a cylinder with a piston; arrows show the work at the piston and the heat through the wall" }, body);
  const uid = Math.random().toString(36).slice(2, 8), hatchId = "pg-hatch-" + uid, clipId = "pg-clip-" + uid;
  const defs = svg("defs", {}, plot);
  const hatch = svg("pattern", { id: hatchId, width: 7, height: 7, patternUnits: "userSpaceOnUse", patternTransform: "rotate(45)" }, defs);
  svg("line", { x1: 0, y1: 0, x2: 0, y2: 7, stroke: "var(--pg-muted)", "stroke-width": 2.6 }, hatch);
  const clipRect = svg("rect", { x: CX0, y: CY0, height: CY1 - CY0 }, svg("clipPath", { id: clipId }, defs));

  const jacket = svg("path", { d: `M${CX0 - JK},${CY0 - JK}H${CX1}V${CY0}H${CX0}V${CY1}H${CX1}V${CY1 + JK}H${CX0 - JK}Z` }, plot);
  const tint = svg("rect", { x: CX0, y: CY0, height: CY1 - CY0, "fill-opacity": 0.1 }, plot);
  const gDots = svg("g", { "clip-path": `url(#${clipId})` }, plot);
  svg("path", { d: `M${CX1},${CY0}H${CX0}V${CY1}H${CX1}`, fill: "none", stroke: "var(--pg-wall)", "stroke-width": 2.6 }, plot);
  const div = svg("line", { x1: XP(V0), x2: XP(V0), y1: CY0, y2: CY1, stroke: "var(--pg-red)", "stroke-width": 3, "stroke-dasharray": "7 5" }, plot);
  const piston = svg("g", {}, plot);
  svg("rect", { x: 0, y: CY0 + 1.5, width: 14, height: CY1 - CY0 - 3, fill: "var(--pg-piston)", stroke: "var(--pg-wall)", "stroke-width": 1.5 }, piston);
  svg("rect", { x: 14, y: (CY0 + CY1) / 2 - 5, width: 62, height: 10, fill: "var(--pg-piston)", stroke: "var(--pg-wall)", "stroke-width": 1.5 }, piston);
  svg("rect", { x: 76, y: (CY0 + CY1) / 2 - 22, width: 9, height: 44, rx: 2, fill: "var(--pg-piston)", stroke: "var(--pg-wall)", "stroke-width": 1.5 }, piston);

  // arrows for work (at the piston rod) and heat (through the bottom wall), each with its letter
  const arrow = (parent) => ({ line: svg("line", { "stroke-width": 5, "stroke-linecap": "round" }, parent), head: svg("path", {}, parent) });
  const gW = svg("g", {}, plot), aW = arrow(gW);
  const wLab = svg("text", { "font-size": 22, "text-anchor": "middle" }, gW); wLab.textContent = "W";
  const gQ = svg("g", {}, plot), aQ = arrow(gQ);
  const qLab = svg("text", { "font-size": 22 }, gQ); qLab.textContent = "Q";
  function setArrow(a, x1, y1, x2, y2, color) {                           // from (x1, y1) to (x2, y2), head at the end
    const L = Math.hypot(x2 - x1, y2 - y1), ux = (x2 - x1) / L, uy = (y2 - y1) / L, h = 15, w = 9;
    const bx = x2 - ux * h, by = y2 - uy * h;
    a.line.setAttribute("x1", x1); a.line.setAttribute("y1", y1); a.line.setAttribute("x2", bx); a.line.setAttribute("y2", by);
    a.line.setAttribute("stroke", color);
    a.head.setAttribute("d", `M${x2},${y2}L${bx - uy * w},${by + ux * w}L${bx + uy * w},${by - ux * w}Z`);
    a.head.setAttribute("fill", color);
  }

  // the one place to read: a caption and the numbers
  const panel = html("div", "pg-panel", body);
  const caption = html("div", "pg-caption", panel);
  const table = html("div", "pg-table", panel), cells = {};
  const row = (label, key, strong) => {
    html("div", strong ? "pg-strong" : null, table).innerHTML = label;
    cells[key] = html("div", "pg-val", table);
  };
  const rule = () => html("div", "pg-rule", table);
  row("V", "V"); row("T", "T"); rule();
  row("Q", "Q"); row("W", "W"); row("ΔE", "dE", true);
  if (showS) { rule(); row("ΔS<sub>gas</sub>", "dSg"); row("ΔS<sub>bath</sub>", "dSb"); row("ΔS<sub>total</sub>", "dSt", true); }

  const CAPTION = {
    adiabatic: ["Slow, insulated: the gas does work and cools.", " Reversible."],
    isothermal: ["Slow, in a 298 K bath: heat in replaces the work done.", " Reversible."],
    free: ["Free expansion into vacuum: no heat, no work.", " Irreversible."],
  };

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

  const tone = (x, eps) => (signOf(x, eps) > 0 ? "var(--pg-red)" : signOf(x, eps) < 0 ? "var(--pg-teal)" : "var(--pg-fg)");

  function draw(cur) {                                                   // cur: bookkeeping so far of the expansion shown
    const xp = XP(Vc), m = shown, bath = m && m.kind === "isothermal";
    piston.setAttribute("transform", `translate(${xp.toFixed(1)} 0)`);
    tint.setAttribute("width", Math.max(0, (divider ? XP(V0) : xp) - CX0).toFixed(1));
    clipRect.setAttribute("width", Math.max(0, xp - CX0).toFixed(1));
    const col = gasColor(Tc);
    tint.setAttribute("fill", col); gDots.setAttribute("fill", col);
    jacket.setAttribute("fill", bath ? "var(--pg-bath)" : `url(#${hatchId})`);
    div.style.display = divider ? "" : "none";

    // arrows of the expansion shown: work leaves at the piston, heat enters through the wall
    const yRod = (CY0 + CY1) / 2;
    if (m && signOf(m.W, 1)) {
      setArrow(aW, xp + 24, yRod - 30, xp + 84, yRod - 30, "var(--pg-teal)");
      wLab.setAttribute("x", xp + 54); wLab.setAttribute("y", yRod - 46); wLab.setAttribute("fill", "var(--pg-teal)");
      gW.style.display = "";
    } else gW.style.display = "none";
    if (m && signOf(m.Q, 1)) {
      setArrow(aQ, 150, CY1 + JK + 46, 150, CY1 - 26, "var(--pg-red)");
      qLab.setAttribute("x", 166); qLab.setAttribute("y", CY1 + JK + 46); qLab.setAttribute("fill", "var(--pg-red)");
      gQ.style.display = "";
    } else gQ.style.display = "none";

    // numbers
    const c = cur || { Q: 0, W: 0, dE: 0, dSg: 0, dSb: 0 };
    const put = (key, x, f, eps) => { if (cells[key]) { cells[key].textContent = f(x); cells[key].style.color = tone(x, eps); } };
    cells.V.textContent = Vc.toFixed(1) + " L"; cells.T.textContent = Math.round(Tc) + " K";
    put("Q", c.Q, kJ, 5); put("W", c.W, kJ, 5); put("dE", c.dE, kJ, 5);
    put("dSg", c.dSg, JK_, 0.005); put("dSb", c.dSb, JK_, 0.005); put("dSt", c.dSg + c.dSb, JK_, 0.005);

    // caption and buttons
    caption.textContent = m ? CAPTION[m.kind][0] + (showS ? CAPTION[m.kind][1] : "")
      : "One mole of ideal gas at 298 K. Double its volume in three ways.";
    for (const k in buttons) buttons[k].classList.toggle("pg-active", !!m && m.kind === k);
  }

  function play(kind) {                                                  // every expansion starts from the same state
    const m = move(kind);
    if (!m) return;
    shown = m; Vc = V0; Tc = TB; divider = false;
    for (const p of parts) if (p.x > XP(V0) - RAD) p.x = CX0 + RAD + Math.random() * (XP(V0) - CX0 - 2 * RAD);
    anim = { m, t0: performance.now(), dur: kind === "free" ? 2200 : 2800 };
    draw(null);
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
        if (u >= 1) {
          Vc = m.V2; Tc = m.T2; divider = false; anim = null; draw(m);
        } else {
          if (m.kind === "free") {                                       // piston back behind the divider, then the divider goes
            Vc = m.V + (m.V2 - m.V) * smooth(Math.min(1, u / 0.32)); divider = u < 0.45; Tc = m.T;
          } else {
            Vc = m.V + (m.V2 - m.V) * smooth(u);
            Tc = m.kind === "adiabatic" ? m.T * (m.V / Vc) ** (2 / 3) : m.T;
          }
          draw(partial(m, Vc, Tc));
        }
      }
      moveParts(dt);
    }
    raf = requestAnimationFrame(tick);
  }

  syncDark();
  draw(null);
  raf = requestAnimationFrame(tick);
  return () => { alive = false; cancelAnimationFrame(raf); if (obs) obs.disconnect(); if (io) io.disconnect(); };
}

export default { render };
export { move, partial, R, CV, TB, V0 };
