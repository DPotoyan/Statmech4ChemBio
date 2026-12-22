// Adiabatic accessibility, live: which equilibrium states of a gas can be reached without heat?
//
// The plane is the thermodynamic space of a monatomic ideal gas at fixed N: volume V across, energy E up, in units
// with N k_B = 1, so that T = 2E/3, p = 2E/(3V) and the entropy is S = ln V + (3/2) ln E + const. The quasistatic
// adiabats are the curves E V^(2/3) = const (gray), one for each value of S. Through the current state the adiabat is
// drawn in teal: everything above it can be reached adiabatically, everything below it cannot (red shading). This is
// Planck's principle turned into a picture: adiabatic processes never lower S.
// Moves:
//   adiabatic, slow : compress or expand quasistatically, along the adiabat (Q = 0, W = -integral p dV, dS = 0)
//   adiabatic, fast : stir at fixed V (paddle work, E up), free expansion into vacuum (V up at fixed E), or a hard
//                     push (compression against a constant external pressure 1.3 times the final adiabatic pressure);
//                     all have Q = 0 and land on a higher adiabat, dS > 0
//   with heat       : heat or cool at fixed V (Q = dE), the only way to move to a lower adiabat
// The trail keeps the path: teal for quasistatic adiabatic steps, orange dashed for irreversible ones, purple for heat.
// Right: an entropy meter, S - S_start.
//
// anywidget shape, export default { render({ model, el }) }, reading only model.get. No dependencies.
// Model keys, optional: fontSize (CSS size), V and E (the starting state, defaults 1.2 and 1.2), task, status and
// note (false hides the three-step task at the top, the readout or the description).

const TEAL = "#107895", CARDINAL = "#C8102E", ORANGE = "#e07b00", PURPLE = "#6a3d9a";
const SVGNS = "http://www.w3.org/2000/svg";

// the gas, in units N k_B = 1
const entropy = (V, E) => Math.log(V) + 1.5 * Math.log(E);              // up to a constant
const adiabatE = (S, V) => Math.exp((S - Math.log(V)) / 1.5);           // E on the adiabat S at volume V
const pressure = (V, E) => (2 * E) / (3 * V);
const temperature = (E) => (2 * E) / 3;

const VMIN = 0.5, VMAX = 4.0, EMIN = 0.15, EMAX = 4.4;                  // where states may go
const XV = [0.35, 4.25], YE = [0, 4.6];                                  // what the plot shows
const DV_SLOW = 0.3, DE_STIR = 0.35, DV_FREE = 0.6, DV_PUSH = 0.3, DQ = 0.35, PUSH = 1.3;

// the state after a move, with its bookkeeping; null if it leaves the allowed box
function move(kind, V, E) {
  const S = entropy(V, E);
  let V2 = V, E2 = E, Q = 0, W = 0, type = "irr";
  if (kind === "compress" || kind === "expand") {
    V2 = V + (kind === "compress" ? -DV_SLOW : DV_SLOW); E2 = adiabatE(S, V2); W = E2 - E; type = "qs";
  } else if (kind === "stir") {
    E2 = E + DE_STIR; W = DE_STIR;
  } else if (kind === "free") {
    V2 = V + DV_FREE;
  } else if (kind === "push") {
    V2 = V - DV_PUSH;
    const pext = PUSH * pressure(V2, adiabatE(S, V2));                   // enough to reach V2, and more
    W = pext * DV_PUSH; E2 = E + W;
  } else if (kind === "heat" || kind === "cool") {
    Q = kind === "heat" ? DQ : -DQ; E2 = E + Q; type = "heat";
  }
  if (V2 < VMIN - 1e-9 || V2 > VMAX + 1e-9 || E2 < EMIN || E2 > EMAX) return null;
  return { kind, type, V: V, E: E, V2, E2, Q, W, dS: entropy(V2, E2) - S };
}

const W = 1000, H = 430, PL = 72, PR = 770, PT = 16, PB = 372, ML = 860, MR = 920;
const SMIN = -1.6, SMAX = 2.6;                                           // range of the entropy meter

const CSS = `
.ad-root { --ad-fg: #212529; --ad-muted: #6c757d; --ad-border: #ced4da; --ad-btn: #f8f9fa; --ad-card: #ffffff;
  --ad-teal: ${TEAL}; --ad-orange: ${ORANGE}; --ad-red: ${CARDINAL}; --ad-purple: ${PURPLE}; --ad-on: #e7f1f4;
  --ad-grid: #ced4da; --ad-up: rgba(16, 120, 149, 0.08); --ad-down: rgba(200, 16, 46, 0.09);
  color: var(--ad-fg); background: var(--ad-card); border: 1px solid var(--ad-border); border-radius: 10px;
  padding: 0.7em 1em; text-align: left; line-height: 1.4; letter-spacing: normal; font-family: inherit;
  box-sizing: border-box; max-width: 100%; margin: 0.6em 0 1.2em; }
.ad-root.ad-dark { --ad-fg: #e9ecef; --ad-muted: #adb5bd; --ad-border: #495057; --ad-btn: #2b3035; --ad-card: #1e2125;
  --ad-teal: #45a9c6; --ad-orange: #f59f3a; --ad-red: #f05d6f; --ad-purple: #b18be0; --ad-on: #1f3a44;
  --ad-grid: #495057; --ad-up: rgba(69, 169, 198, 0.12); --ad-down: rgba(240, 93, 111, 0.13); }
.ad-task { background: var(--ad-on); border-left: 4px solid var(--ad-teal); border-radius: 4px; padding: 0.2em 0.7em;
  margin: 0 0 0.5em; }
.ad-task b { color: var(--ad-teal); }
.ad-controls { display: flex; flex-wrap: wrap; align-items: center; gap: 0.4em 1.2em; margin: 0 0 0.4em; }
.ad-btns { display: flex; flex-wrap: wrap; align-items: center; gap: 0.35em; }
.ad-btn { font: inherit; color: var(--ad-fg); background: var(--ad-btn); border: 1px solid var(--ad-border);
  border-radius: 999px; padding: 0.12em 0.75em; cursor: pointer; line-height: 1.5; margin: 0; }
.ad-btn:hover:not(:disabled) { border-color: ${TEAL}; }
.ad-btn:disabled { opacity: 0.4; cursor: default; }
.ad-btn.ad-qs { border-color: var(--ad-teal); }
.ad-btn.ad-irr { border-color: var(--ad-orange); }
.ad-btn.ad-heat { border-color: var(--ad-purple); }
.ad-plot { display: block; width: 100%; height: auto; }
.ad-plot text { font-family: inherit; fill: var(--ad-fg); }
.ad-status { font-weight: 600; margin: 0.2em 0 0; min-height: 4.2em; font-variant-numeric: tabular-nums; }
.ad-note { color: var(--ad-muted); }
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
const X = (V) => PL + (V - XV[0]) / (XV[1] - XV[0]) * (PR - PL);
const Y = (E) => PB - (E - YE[0]) / (YE[1] - YE[0]) * (PB - PT);
const MY = (s) => PB - (Math.max(SMIN, Math.min(SMAX, s)) - SMIN) / (SMAX - SMIN) * (PB - PT);

// points of the adiabat S across the plot, as an SVG path fragment (no leading M/L)
function adiabatPts(S, v0 = XV[0], v1 = XV[1], n = 90) {
  const pts = [];
  for (let i = 0; i <= n; i++) {
    const V = v0 + (v1 - v0) * i / n;
    pts.push([X(V), Y(Math.min(YE[1] + 0.5, adiabatE(S, V)))]);
  }
  return pts;
}
const pathOf = (pts) => pts.map((p, i) => (i ? "L" : "M") + p[0].toFixed(1) + "," + p[1].toFixed(1)).join("");

function render({ model, el }) {
  const get = (k, d) => { try { const v = model.get(k); return v === undefined || v === null ? d : v; } catch (e) { return d; } };

  const style = html("style", null, el); style.textContent = CSS;
  const root = html("div", "ad-root", el);
  root.setAttribute("data-prevent-swipe", "");
  root.style.fontSize = get("fontSize", "15px");

  const clampV = (v) => Math.min(VMAX, Math.max(VMIN, v)), clampE = (e) => Math.min(EMAX - 0.4, Math.max(EMIN + 0.3, e));
  const V0 = clampV(+get("V", 1.2) || 1.2), E0 = clampE(+get("E", 1.2) || 1.2), S0 = entropy(V0, E0);
  let V = V0, E = E0, trail = [], last = null, busy = false;

  const task = html("div", "ad-task", root);
  if (get("task", true) === false) task.style.display = "none";
  task.innerHTML = "<b>Task.</b> &nbsp;1. Press <i>stir</i> once: the red dot leaves the dashed starting adiabat. &nbsp;" +
    "2. Try to bring it back to <i>start</i> with the teal and orange buttons only (all adiabatic). &nbsp;" +
    "3. Then find the one button that can take it back down.";

  // controls
  const controls = html("div", "ad-controls", root);
  const buttons = {};
  const group = (label) => { const g = html("div", "ad-btns", controls); html("span", null, g, label); return g; };
  const button = (parent, text, kind, cls) => {
    const b = html("button", "ad-btn " + (cls || ""), parent, text); b.type = "button";
    b.addEventListener("click", () => { b.blur(); kind === "reset" ? reset() : step(kind); });
    if (kind !== "reset") buttons[kind] = b;
    return b;
  };
  const gSlow = group("adiabatic, slow:");
  button(gSlow, "compress", "compress", "ad-qs"); button(gSlow, "expand", "expand", "ad-qs");
  const gFast = group("adiabatic, fast:");
  button(gFast, "stir", "stir", "ad-irr"); button(gFast, "free expansion", "free", "ad-irr"); button(gFast, "push hard", "push", "ad-irr");
  const gHeat = group("with heat:");
  button(gHeat, "heat", "heat", "ad-heat"); button(gHeat, "cool", "cool", "ad-heat");
  button(html("div", "ad-btns", controls), "reset", "reset");

  // plot
  const plot = svg("svg", { viewBox: `0 0 ${W} ${H}`, class: "ad-plot", role: "img",
    "aria-label": "thermodynamic space of an ideal gas, volume across and energy up, with the adiabats, the current state and the region it can reach without heat" }, root);
  const clipId = "ad-clip-" + Math.random().toString(36).slice(2, 8);
  const defs = svg("defs", {}, plot);
  svg("rect", { x: PL, y: PT, width: PR - PL, height: PB - PT }, svg("clipPath", { id: clipId }, defs));
  const clipped = svg("g", { "clip-path": `url(#${clipId})` }, plot);
  const up = svg("path", { fill: "var(--ad-up)", stroke: "none" }, clipped);
  const down = svg("path", { fill: "var(--ad-down)", stroke: "none" }, clipped);
  const gFamily = svg("g", {}, clipped);
  for (let c = 0.3; c <= 6.01; c += 0.45) {                              // a family of adiabats, E V^(2/3) = c
    svg("path", { d: pathOf(adiabatPts(entropy(1, c))), fill: "none", stroke: "var(--ad-grid)", "stroke-width": 1.3 }, gFamily);
  }
  const startAd = svg("path", { fill: "none", stroke: "var(--ad-muted)", "stroke-width": 1.6, "stroke-dasharray": "3 4" }, clipped);
  const curAd = svg("path", { fill: "none", stroke: "var(--ad-teal)", "stroke-width": 3 }, clipped);
  const gTrail = svg("g", {}, clipped);
  const upLab = svg("text", { "font-size": 18, "font-weight": 600, style: "fill: var(--ad-teal)" }, clipped);
  upLab.textContent = "reachable without heat";
  const downLab = svg("text", { "font-size": 18, "font-weight": 600, style: "fill: var(--ad-red)" }, clipped);
  downLab.textContent = "adiabatically inaccessible";
  svg("circle", { cx: X(V0), cy: Y(E0), r: 7, fill: "var(--ad-card)", stroke: "var(--ad-fg)", "stroke-width": 2 }, plot);
  svg("text", { x: X(V0) - 12, y: Y(E0) + 24, "font-size": 17, "text-anchor": "end", style: "fill: var(--ad-muted)" }, plot).textContent = "start";
  const dot = svg("circle", { r: 9, fill: "var(--ad-red)", stroke: "var(--ad-card)", "stroke-width": 2 }, plot);

  // axes
  svg("line", { x1: PL, x2: PR, y1: PB, y2: PB, stroke: "var(--ad-muted)" }, plot);
  svg("line", { x1: PL, x2: PL, y1: PT, y2: PB, stroke: "var(--ad-muted)" }, plot);
  [1, 2, 3, 4].forEach((v) => {
    svg("line", { x1: X(v), x2: X(v), y1: PB, y2: PB + 6, stroke: "var(--ad-muted)" }, plot);
    svg("text", { x: X(v), y: PB + 26, "font-size": 18, "text-anchor": "middle", style: "fill: var(--ad-muted)" }, plot).textContent = v;
  });
  [0, 1, 2, 3, 4].forEach((e) => {
    svg("line", { x1: PL - 6, x2: PL, y1: Y(e), y2: Y(e), stroke: "var(--ad-muted)" }, plot);
    svg("text", { x: PL - 10, y: Y(e) + 6, "font-size": 18, "text-anchor": "end", style: "fill: var(--ad-muted)" }, plot).textContent = e;
  });
  svg("text", { x: PR, y: H - 8, "font-size": 18, "text-anchor": "end", style: "fill: var(--ad-muted)" }, plot).textContent = "volume V →";
  svg("text", { x: 18, y: (PT + PB) / 2, "font-size": 18, "text-anchor": "middle", style: "fill: var(--ad-muted)",
    transform: `rotate(-90 18 ${(PT + PB) / 2})` }, plot).textContent = "energy E →";

  // entropy meter
  svg("line", { x1: ML, x2: MR, y1: MY(0), y2: MY(0), stroke: "var(--ad-muted)", "stroke-width": 1.5, "stroke-dasharray": "3 4" }, plot);
  svg("rect", { x: ML, y: PT, width: MR - ML, height: PB - PT, fill: "none", stroke: "var(--ad-border)" }, plot);
  const bar = svg("rect", { x: ML + 6, width: MR - ML - 12, fill: "var(--ad-teal)", "fill-opacity": 0.75 }, plot);
  svg("text", { x: (ML + MR) / 2, y: PB + 26, "font-size": 18, "text-anchor": "middle", style: "fill: var(--ad-muted)" }, plot).textContent = "S − S_start";
  svg("text", { x: MR + 8, y: MY(0) + 6, "font-size": 16, style: "fill: var(--ad-muted)" }, plot).textContent = "0";
  const barLab = svg("text", { x: (ML + MR) / 2, "font-size": 17, "text-anchor": "middle", "font-weight": 600 }, plot);

  const status = html("div", "ad-status", root);
  if (get("status", true) === false) status.style.display = "none";
  const note = html("div", "ad-note", root);
  if (get("note", true) === false) note.style.display = "none";
  note.innerHTML = "Each point is an equilibrium state of a monatomic ideal gas. Gray curves: quasistatic adiabats, " +
    "E V<sup>2/3</sup> = const, one for each value of the entropy. Slow adiabatic moves slide along the teal adiabat; " +
    "stirring, free expansion and a hard push are adiabatic too, but land higher.";

  function stepText(m) {
    if (!m) return "Pick a move. Every button but heat and cool is adiabatic: Q = 0.";
    const dS = `ΔS = ${fmt(m.dS)}`;
    switch (m.kind) {
      case "compress": return `Slow compression: Q = 0, W = ΔE = ${fmt(m.W)} done on the gas, ${dS}. Reversible: expand slowly to undo it.`;
      case "expand": return `Slow expansion: Q = 0, W = ΔE = ${fmt(m.W)} (the gas does work), ${dS}. Reversible: compress slowly to undo it.`;
      case "stir": return `Stirring at fixed V: Q = 0, W = ${fmt(m.W)} of paddle work, ${dS} > 0. Work coordinates unchanged and E went up: Planck's principle.`;
      case "free": return `Free expansion into vacuum: Q = 0, W = 0, ΔE = 0, ${dS} = ln(V₂/V₁) > 0. Irreversible.`;
      case "push": {
        const Wqs = adiabatE(entropy(m.V, m.E), m.V2) - m.E;
        return `Hard push: Q = 0, W = ${fmt(m.W)}, more than the ${fmt(Wqs)} a slow push needs, so the gas ends hotter: ${dS} > 0.`;
      }
      case "heat": return `Heating at fixed V: W = 0, Q = ${fmt(m.Q)}, ${dS} > 0. Heat moves the gas to a higher adiabat.`;
      case "cool": return `Cooling at fixed V: W = 0, Q = ${fmt(m.Q)}, ${dS} < 0. Removing heat is the only way to a lower adiabat.`;
    }
    return "";
  }

  function draw(Vd = V, Ed = E) {
    const S = entropy(V, E), pts = adiabatPts(S);
    curAd.setAttribute("d", pathOf(pts));
    startAd.setAttribute("d", pathOf(adiabatPts(S0)));
    up.setAttribute("d", pathOf(pts) + `L${PR},${PT - 5}L${PL},${PT - 5}Z`);
    down.setAttribute("d", pathOf(pts) + `L${PR},${PB + 5}L${PL},${PB + 5}Z`);
    const vLab = 2.45;                                                   // label positions follow the adiabat
    upLab.setAttribute("x", X(vLab)); upLab.setAttribute("y", Math.max(PT + 22, Y(adiabatE(S, vLab)) - 18));
    downLab.setAttribute("x", X(vLab)); downLab.setAttribute("y", Math.min(PB - 12, Y(adiabatE(S, vLab)) + 32));
    dot.setAttribute("cx", X(Vd).toFixed(1)); dot.setAttribute("cy", Y(Ed).toFixed(1));

    const s = S - S0, y0 = MY(0), y1 = MY(s);
    bar.setAttribute("y", Math.min(y0, y1).toFixed(1)); bar.setAttribute("height", Math.max(1, Math.abs(y1 - y0)).toFixed(1));
    bar.setAttribute("fill", s < -1e-9 ? "var(--ad-purple)" : s > 1e-9 ? "var(--ad-orange)" : "var(--ad-teal)");
    barLab.setAttribute("y", (s >= 0 ? Math.min(y0, y1) - 8 : Math.max(y0, y1) + 22).toFixed(1));
    barLab.textContent = fmt(s);

    for (const k in buttons) buttons[k].disabled = !busy && !move(k, V, E);

    let where;
    if (Math.abs(s) < 1e-9) where = "On the starting adiabat: the start can be reached again by slow adiabatic moves alone.";
    else if (s > 0) where = "Above the starting adiabat: no adiabatic process leads back to the start. Only cooling can.";
    else where = "Below the starting adiabat: this state can be reached from the start only by removing heat.";
    status.innerHTML = `V = ${V.toFixed(2)}, E = ${E.toFixed(2)}, T = ${temperature(E).toFixed(2)}, p = ${pressure(V, E).toFixed(2)} ` +
      `&nbsp; (units with N k<sub>B</sub> = 1) &nbsp; S − S<sub>start</sub> = ${fmt(s)}<br>${stepText(last)}<br>${where}`;
  }

  function addTrail(m) {
    let d;
    if (m.type === "qs") {
      d = pathOf(adiabatPts(entropy(m.V, m.E), Math.min(m.V, m.V2), Math.max(m.V, m.V2), 30));
    } else {
      d = `M${X(m.V).toFixed(1)},${Y(m.E).toFixed(1)}L${X(m.V2).toFixed(1)},${Y(m.E2).toFixed(1)}`;
    }
    const color = m.type === "qs" ? "var(--ad-teal)" : m.type === "heat" ? "var(--ad-purple)" : "var(--ad-orange)";
    const seg = svg("path", { d, fill: "none", stroke: color, "stroke-width": 3.2, "stroke-linecap": "round" }, gTrail);
    if (m.type === "irr") seg.setAttribute("stroke-dasharray", "8 6");
    trail.push(seg);
  }

  // animate the dot along the move, then commit it
  let raf = 0, alive = true, pending = null;
  function commit() {                                                    // finish the move under way at once
    cancelAnimationFrame(raf);
    if (pending) { V = pending.V2; E = pending.E2; pending = null; }
    busy = false;
  }
  function step(kind) {
    if (busy) commit();                                                  // a click during an animation, or a hidden tab
    const m = move(kind, V, E);
    if (!m) { draw(); return; }
    busy = true; last = m; pending = m;
    addTrail(m);
    const t0 = performance.now(), dur = 380, S = entropy(m.V, m.E);
    const frame = (t) => {
      if (!alive) return;
      const u = Math.min(1, (t - t0) / dur), w = u * u * (3 - 2 * u);
      const Vd = m.V + (m.V2 - m.V) * w, Ed = m.type === "qs" ? adiabatE(S, Vd) : m.E + (m.E2 - m.E) * w;
      if (u < 1) { dot.setAttribute("cx", X(Vd).toFixed(1)); dot.setAttribute("cy", Y(Ed).toFixed(1)); raf = requestAnimationFrame(frame); }
      else { commit(); draw(); }
    };
    draw(m.V, m.E);
    raf = requestAnimationFrame(frame);
  }

  function reset() {
    cancelAnimationFrame(raf); busy = false; pending = null;
    V = V0; E = E0; last = null;
    trail.forEach((t) => t.remove()); trail = [];
    draw();
  }

  const html0 = typeof document !== "undefined" ? document.documentElement : null;
  const syncDark = () => {
    const dark = !!html0 && html0.classList.contains("dark");
    if (dark !== root.classList.contains("ad-dark")) root.classList.toggle("ad-dark", dark);
  };
  const obs = html0 && typeof MutationObserver !== "undefined" ? new MutationObserver(syncDark) : null;
  if (obs) obs.observe(html0, { attributes: true, attributeFilter: ["class"] });

  syncDark();
  reset();
  return () => { alive = false; cancelAnimationFrame(raf); if (obs) obs.disconnect(); };
}

export default { render };
export { entropy, adiabatE, pressure, temperature, move };
