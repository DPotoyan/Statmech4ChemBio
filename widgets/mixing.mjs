// A constraint and its release, live: two ideal gases kept apart by a partition, then left to mix.
//
// A box has two equal halves. Gas A starts in the left half and gas B in the right half, N molecules in all, half
// of each, at the same temperature and pressure. The molecules do not interact: each one flies in a straight line
// and bounces off the walls, and off the partition while it is closed. The internal variable is the fraction that
// has crossed,
//   xi = (A on the right + B on the left) / N.
// Each half then holds a mixture with mole fractions xi and 1 - xi, so the entropy of mixing,
// Delta S = -N k_B (x_A ln x_A + x_B ln x_B), gives for the box
//   S(xi) - S(0) = -N k_B [ xi ln xi + (1 - xi) ln(1 - xi) ],
// largest at xi = 1/2, where it is N k_B ln 2. The closed partition holds xi fixed, at 0 to begin with. Opened,
// xi climbs to 1/2 and then only fluctuates about it. Closed again, xi is held at whatever value it has.
//
// Layout: one row of buttons; the box above the curve S(xi) with a dot at the current xi, with no sentences in the
// picture; and on the right the one place to read: a one-sentence caption and the numbers.
//
// anywidget shape, export default { render({ model, el }) }, reading only model.get. No dependencies.
// Model keys, optional: fontSize (CSS size); compact (true puts the numbers in one row under the picture and leaves
// out the caption, for a slide where the widget shares the space with a derivation).

const TEAL = "#107895", CARDINAL = "#C8102E", ORANGE = "#e07b00", PURPLE = "#6a3d9a";
const SVGNS = "http://www.w3.org/2000/svg";

const EACH = 80;                                 // molecules of each gas, so N = 160 in all
const SMAX = Math.LN2;                           // the largest entropy of mixing, in units of N k_B
const SPEED = 0.6;                               // spread of each velocity component, half-box widths per second

// the entropy of mixing in units of N k_B, at the fraction xi that has crossed
const xlnx = (x) => (x > 0 ? x * Math.log(x) : 0);
const entropy = (xi) => -(xlnx(xi) + xlnx(1 - xi)) + 0;

// a small seeded generator (mulberry32), so that every reset and every test starts from the same gas
function seeded(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// the gas: lengths in half-box widths, so the box is 2 wide and h high, and r is the radius of a molecule.
// kind 0 is gas A, which starts on the left; kind 1 is gas B, which starts on the right.
function makeGas(h, r, seed = 11, n = EACH) {
  const rand = seeded(seed), gauss = () => Math.sqrt(-2 * Math.log(1 - rand())) * Math.cos(2 * Math.PI * rand());
  const gas = [];
  for (let kind = 0; kind < 2; kind++)
    for (let i = 0; i < n; i++)
      gas.push({ kind, x: kind + r + (1 - 2 * r) * rand(), y: r + (h - 2 * r) * rand(), vx: SPEED * gauss(), vy: SPEED * gauss() });
  return gas;
}

// free flight for a time dt, with reflection off the walls and, if it is closed, off the partition at x = 1
function step(gas, dt, open, h, r) {
  for (const p of gas) {
    const left = p.x < 1;
    p.x += p.vx * dt; p.y += p.vy * dt;
    if (p.x < r) { p.x = 2 * r - p.x; p.vx = Math.abs(p.vx); }
    if (p.x > 2 - r) { p.x = 2 * (2 - r) - p.x; p.vx = -Math.abs(p.vx); }
    if (p.y < r) { p.y = 2 * r - p.y; p.vy = Math.abs(p.vy); }
    if (p.y > h - r) { p.y = 2 * (h - r) - p.y; p.vy = -Math.abs(p.vy); }
    if (!open) {
      if (left && p.x > 1 - r) { p.x = Math.min(1 - r, 2 * (1 - r) - p.x); p.vx = -Math.abs(p.vx); }
      if (!left && p.x < 1 + r) { p.x = Math.max(1 + r, 2 * (1 + r) - p.x); p.vx = Math.abs(p.vx); }
    }
  }
  return gas;
}

// the fraction that has crossed: A on the right and B on the left, out of all the molecules
const crossed = (gas) => gas.reduce((c, p) => c + ((p.x >= 1) === (p.kind === 0) ? 1 : 0), 0) / gas.length;

const W = 640, H = 420, BX0 = 40, BX1 = 600, BY0 = 40, BY1 = 220, UNIT = (BX1 - BX0) / 2, RAD = 5;
const HBOX = (BY1 - BY0) / UNIT, RBOX = RAD / UNIT, XMID = (BX0 + BX1) / 2;
const PL = 90, PR = 600, PT = 262, PB = 368, YMAX = 0.81;
const X = (xi) => PL + xi * (PR - PL), Y = (s) => PB - s / YMAX * (PB - PT);

const TEXT = {
  start: "A partition keeps the two gases apart, ξ = 0: open it.",
  open: "Open: molecules cross until ξ reaches 1/2, where the entropy is largest.",
  close: "Closed: ξ is held where it is, a new constraint.",
};

const CSS = `
.mx-root { --mx-fg: #212529; --mx-muted: #6c757d; --mx-border: #ced4da; --mx-btn: #f8f9fa; --mx-card: #ffffff;
  --mx-teal: ${TEAL}; --mx-red: ${CARDINAL}; --mx-a: ${PURPLE}; --mx-b: ${ORANGE}; --mx-rule: #dee2e6; --mx-on: #e7f1f4;
  color: var(--mx-fg); background: var(--mx-card); border: 1px solid var(--mx-border); border-radius: 10px;
  padding: 0.8em 1.1em; text-align: left; line-height: 1.4; letter-spacing: normal; font-family: inherit;
  box-sizing: border-box; max-width: 100%; margin: 0.6em 0 1.2em; }
.mx-root.mx-dark { --mx-fg: #e9ecef; --mx-muted: #adb5bd; --mx-border: #495057; --mx-btn: #2b3035; --mx-card: #1e2125;
  --mx-teal: #45a9c6; --mx-red: #f05d6f; --mx-a: #b08fd8; --mx-b: #f59f3a; --mx-rule: #495057; --mx-on: #1f3a44; }
.mx-btns { display: flex; flex-wrap: wrap; align-items: center; gap: 0.5em; margin: 0 0 0.5em; }
.mx-btn { font: inherit; color: var(--mx-fg); background: var(--mx-btn); border: 1.5px solid var(--mx-border);
  border-radius: 999px; padding: 0.15em 0.95em; cursor: pointer; line-height: 1.5; margin: 0; }
.mx-btn:hover { border-color: var(--mx-teal); }
.mx-btn.mx-active { background: var(--mx-on); border-color: var(--mx-teal); font-weight: 600; }
.mx-body { display: flex; flex-wrap: wrap; align-items: center; gap: 0.6em 1.6em; }
.mx-plot { display: block; flex: 3 1 20em; min-width: 0; height: auto; }
.mx-plot text { font-family: inherit; fill: var(--mx-fg); }
.mx-panel { flex: 2 1 13em; min-width: 0; }
.mx-caption { font-weight: 600; min-height: 4.2em; margin: 0 0 0.5em; }
.mx-table { font-size: 1.08em; font-variant-numeric: tabular-nums; border-top: 1.5px solid var(--mx-rule); padding-top: 0.3em; }
.mx-pair { display: flex; justify-content: space-between; gap: 1em; }
.mx-pair .mx-num { font-weight: 600; }
.mx-pair.mx-max { color: var(--mx-teal); font-weight: 600; }
.mx-compact { padding: 0.55em 0.8em; margin: 0; }
.mx-compact .mx-body { display: block; }
.mx-compact .mx-caption { display: none; }
.mx-compact .mx-table { display: flex; justify-content: space-between; gap: 1em; border-top: none; padding-top: 0; margin-top: 0.1em; }
.mx-compact .mx-pair { gap: 0.45em; }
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

function render({ model, el }) {
  const get = (k, d) => { try { const v = model.get(k); return v === undefined || v === null ? d : v; } catch (e) { return d; } };

  const style = html("style", null, el); style.textContent = CSS;
  const root = html("div", "mx-root", el);
  root.setAttribute("data-prevent-swipe", "");
  root.style.fontSize = get("fontSize", "15px");
  if (get("compact", false) === true) root.classList.add("mx-compact");

  // state: the gas, whether the partition is open, and the last button pressed
  let gas = makeGas(HBOX, RBOX), open = false, last = "start";

  // buttons
  const btns = html("div", "mx-btns", root), buttons = {};
  for (const key of ["open", "close", "reset"]) {
    const b = html("button", "mx-btn", btns, key); b.type = "button";
    b.addEventListener("click", () => { b.blur(); press(key); });
    buttons[key] = b;
  }

  // picture: the box of gas above the entropy as a function of the fraction that has crossed
  const body = html("div", "mx-body", root);
  const plot = svg("svg", { viewBox: `0 0 ${W} ${H}`, class: "mx-plot", role: "img",
    "aria-label": "a box with gas A on the left and gas B on the right of a partition, above a plot of the entropy against the fraction of molecules that has crossed" }, body);
  const lab = (x, y, str, o = {}) => { const e = svg("text", Object.assign({ x, y, "font-size": 20 }, o), plot); e.textContent = str; return e; };

  // box: a colour key above it, the molecules, the walls, and the partition
  svg("circle", { cx: BX0 + 8, cy: 22, r: RAD + 1, fill: "var(--mx-a)" }, plot);
  lab(BX0 + 22, 29, "gas A", { style: "fill: var(--mx-a)", "font-weight": 600 });
  svg("circle", { cx: BX1 - 8, cy: 22, r: RAD + 1, fill: "var(--mx-b)" }, plot);
  lab(BX1 - 22, 29, "gas B", { style: "fill: var(--mx-b)", "font-weight": 600, "text-anchor": "end" });
  const dots = gas.map((p) => svg("circle", { r: RAD, fill: p.kind ? "var(--mx-b)" : "var(--mx-a)" }, plot));
  svg("rect", { x: BX0, y: BY0, width: BX1 - BX0, height: BY1 - BY0, fill: "none", stroke: "var(--mx-fg)", "stroke-width": 3 }, plot);
  const wall = svg("line", { x1: XMID, x2: XMID, y1: BY0, y2: BY1, stroke: "var(--mx-fg)", "stroke-width": 7 }, plot);
  const stubs = svg("path", { d: `M${XMID},${BY0}v14M${XMID},${BY1}v-14`, stroke: "var(--mx-fg)", "stroke-width": 7, fill: "none" }, plot);

  // plot: axes, the entropy curve, its maximum, and a dot at the fraction the box has now
  svg("line", { x1: PL, x2: PR, y1: PB, y2: PB, stroke: "var(--mx-muted)" }, plot);
  svg("line", { x1: PL, x2: PL, y1: PT, y2: PB, stroke: "var(--mx-muted)" }, plot);
  for (const [xi, str] of [[0, "0"], [0.5, "1/2"], [1, "1"]]) {
    svg("line", { x1: X(xi), x2: X(xi), y1: PB, y2: PB + 6, stroke: "var(--mx-muted)" }, plot);
    lab(X(xi), PB + 25, str, { "text-anchor": "middle" });
  }
  for (const [s, str] of [[0, "0"], [SMAX, "ln 2"]]) {
    svg("line", { x1: PL - 6, x2: PL, y1: Y(s), y2: Y(s), stroke: "var(--mx-muted)" }, plot);
    lab(PL - 10, Y(s) + 7, str, { "text-anchor": "end" });
  }
  svg("line", { x1: PL, x2: X(0.5), y1: Y(SMAX), y2: Y(SMAX), stroke: "var(--mx-muted)", "stroke-width": 1.2, "stroke-dasharray": "2 4" }, plot);
  lab(X(0.75), PB + 25, "fraction crossed, ξ", { "text-anchor": "middle" });
  const yLab = lab(20, (PT + PB) / 2, "", { "text-anchor": "middle", transform: `rotate(-90 20 ${(PT + PB) / 2})` });
  svg("tspan", {}, yLab).textContent = "ΔS / Nk";
  svg("tspan", { dy: "0.3em", "font-size": "75%" }, yLab).textContent = "B";
  let d = "";
  for (let i = 0; i <= 200; i++) d += (i ? "L" : "M") + X(i / 200).toFixed(1) + "," + Y(entropy(i / 200)).toFixed(1);
  svg("path", { d, fill: "none", stroke: "var(--mx-teal)", "stroke-width": 3 }, plot);
  const guide = svg("line", { stroke: "var(--mx-red)", "stroke-width": 1.4, "stroke-dasharray": "3 4" }, plot);
  const point = svg("circle", { r: 8, fill: "var(--mx-red)", stroke: "var(--mx-card)", "stroke-width": 2 }, plot);

  // the one place to read: a caption and the numbers
  const panel = html("div", "mx-panel", body);
  const caption = html("div", "mx-caption", panel);
  const table = html("div", "mx-table", panel);
  const pair = (labelHtml, cls) => {
    const row = html("div", "mx-pair" + (cls ? " " + cls : ""), table);
    html("span", null, row).innerHTML = labelHtml;
    return html("span", "mx-num", row);
  };
  const xiCell = pair("ξ"), sCell = pair("ΔS / Nk<sub>B</sub>");
  pair("largest", "mx-max").textContent = "ln 2 = " + SMAX.toFixed(2);

  function draw() {
    for (let i = 0; i < gas.length; i++) {
      dots[i].setAttribute("cx", (BX0 + gas[i].x * UNIT).toFixed(1));
      dots[i].setAttribute("cy", (BY0 + gas[i].y * UNIT).toFixed(1));
    }
    wall.setAttribute("visibility", open ? "hidden" : "visible");
    stubs.setAttribute("visibility", open ? "visible" : "hidden");
    const xi = crossed(gas), s = entropy(xi);
    point.setAttribute("cx", X(xi)); point.setAttribute("cy", Y(s));
    guide.setAttribute("x1", X(xi)); guide.setAttribute("x2", X(xi)); guide.setAttribute("y1", Y(s)); guide.setAttribute("y2", PB);
    xiCell.textContent = xi.toFixed(2); sCell.textContent = s.toFixed(2);
    caption.textContent = TEXT[last];
    buttons.open.classList.toggle("mx-active", open);
    buttons.close.classList.toggle("mx-active", !open && last === "close");
  }

  function press(key) {
    if (key === "reset") { gas = makeGas(HBOX, RBOX); open = false; last = "start"; }
    else if (key === "open") { open = true; last = "open"; }
    else if (open) { open = false; last = "close"; }                     // closing a partition that is already closed changes nothing
    draw();
  }

  // dark mode, off-screen pause, animation loop
  const html0 = typeof document !== "undefined" ? document.documentElement : null;
  const syncDark = () => {
    const dark = !!html0 && html0.classList.contains("dark");
    if (dark !== root.classList.contains("mx-dark")) root.classList.toggle("mx-dark", dark);
  };
  const obs = html0 && typeof MutationObserver !== "undefined" ? new MutationObserver(syncDark) : null;
  if (obs) obs.observe(html0, { attributes: true, attributeFilter: ["class"] });
  let visible = true, raf = 0, alive = true, tPrev = 0;
  const io = typeof IntersectionObserver !== "undefined"
    ? new IntersectionObserver((entries) => { visible = entries[entries.length - 1].isIntersecting; }) : null;
  if (io) io.observe(root);

  function tick(t) {
    if (!alive) return;
    if (visible) {
      const dt = tPrev ? Math.min(0.05, (t - tPrev) / 1000) : 0;
      tPrev = t;
      if (dt > 0) { step(gas, dt, open, HBOX, RBOX); draw(); }
    } else tPrev = 0;
    raf = requestAnimationFrame(tick);
  }

  syncDark();
  draw();
  raf = requestAnimationFrame(tick);
  return () => { alive = false; cancelAnimationFrame(raf); if (obs) obs.disconnect(); if (io) io.disconnect(); };
}

export default { render };
export { EACH, SMAX, entropy, seeded, makeGas, step, crossed };
