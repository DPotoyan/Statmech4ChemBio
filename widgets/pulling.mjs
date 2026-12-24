// Stretching a chain in a bath, slowly and fast: the reversible work theorem, W >= Delta F, live.
//
// A chain molecule with a linear equilibrium force-extension curve, f_eq(l) = k l with k = 0.1 pN/nm, is stretched
// from l1 = 5 nm to l2 = 20 nm in a viscous bath. Its extension follows the applied force with a delay,
//   zeta dl/dt = f(t) - k l,        relaxation time tau_r = zeta / k,
// and the applied force rises linearly from k l1 to k l2 in a time tau, then stays there:
//   slow   : tau = 30 tau_r, the force stays just ahead of the chain
//   faster : tau = 3 tau_r
//   sudden : tau = 0, the full final force from the start
// The work is the area under the applied force, W = integral of f dl. The part under the equilibrium curve is the
// free energy stored in the chain, Delta F = k (l2^2 - l1^2) / 2 = 18.75 pN nm whatever the protocol (teal). The rest,
// W - Delta F = integral of zeta (dl/dt)^2 dt >= 0, is dissipated as heat into the bath (orange).
// The slow run is shown at a faster clock than the other two, so that all three take a few seconds.
//
// Layout: one row of buttons; the chain above its force-extension plot, sharing the horizontal axis, with no
// sentences in the picture; and on the right the one place to read: a one-sentence caption and a table of numbers.
//
// anywidget shape, export default { render({ model, el }) }, reading only model.get. No dependencies.
// Model keys, optional: fontSize (CSS size); compact (true puts the numbers in a short table under the picture and
// leaves out the caption, for a slide where the widget shares the space with a derivation).

const TEAL = "#107895", CARDINAL = "#C8102E", ORANGE = "#e07b00";
const SVGNS = "http://www.w3.org/2000/svg";

const K = 0.1, L1 = 5, L2 = 20, DF = 0.5 * K * (L2 * L2 - L1 * L1);     // pN/nm, nm, pN nm
const TAIL = 5;                                                          // relaxation times allowed after the ramp
// ramp time in units of tau_r, and seconds of animation per tau_r
const PROTOCOLS = {
  slow: { label: "slow", tau: 30, rate: 0.3, text: "Slow: the force stays just ahead of the chain. Almost all the work is stored." },
  faster: { label: "faster", tau: 3, rate: 0.7, text: "Faster: the force runs ahead of the chain. The orange part is lost as heat." },
  sudden: { label: "sudden", tau: 0, rate: 0.7, text: "Sudden: the full force from the start. Over a third of the work is lost as heat." },
};

const force = (tau, t) => (tau <= 0 || t >= tau ? K * L2 : K * (L1 + (L2 - L1) * t / tau));

// advance the state s = { t, l, W } by dt (in units of tau_r) under the protocol with ramp time tau
function advance(s, tau, dt) {
  const f = force(tau, s.t + dt / 2), dl = (f / K - s.l) * dt;
  s.t += dt; s.l += dl; s.W += f * dl;
  return s;
}

// the whole protocol at once: the work done, in pN nm
function work(tau, dt = 0.002) {
  const s = { t: 0, l: L1, W: 0 };
  while (s.t < tau + TAIL) advance(s, tau, dt);
  return s.W + K * L2 * (L2 - s.l);                                      // the last sliver, at the final force
}

const W = 640, H = 404, PL = 66, PR = 600, PT = 132, PB = 340, CY = 62, LMAX = 23, FMAX = 2.6;
const X = (l) => PL + l / LMAX * (PR - PL), Y = (f) => PB - f / FMAX * (PB - PT);
const NSEG = 14, SEG = 24 / LMAX * (PR - PL) / NSEG;                     // chain: 14 links, contour length 24 nm

const CSS = `
.pl-root { --pl-fg: #212529; --pl-muted: #6c757d; --pl-border: #ced4da; --pl-btn: #f8f9fa; --pl-card: #ffffff;
  --pl-teal: ${TEAL}; --pl-orange: ${ORANGE}; --pl-red: ${CARDINAL}; --pl-rule: #dee2e6; --pl-on: #e7f1f4;
  --pl-stored: rgba(16, 120, 149, 0.28); --pl-heat: rgba(224, 123, 0, 0.42);
  color: var(--pl-fg); background: var(--pl-card); border: 1px solid var(--pl-border); border-radius: 10px;
  padding: 0.8em 1.1em; text-align: left; line-height: 1.4; letter-spacing: normal; font-family: inherit;
  box-sizing: border-box; max-width: 100%; margin: 0.6em 0 1.2em; }
.pl-root.pl-dark { --pl-fg: #e9ecef; --pl-muted: #adb5bd; --pl-border: #495057; --pl-btn: #2b3035; --pl-card: #1e2125;
  --pl-teal: #45a9c6; --pl-orange: #f59f3a; --pl-red: #f05d6f; --pl-rule: #495057; --pl-on: #1f3a44;
  --pl-stored: rgba(69, 169, 198, 0.34); --pl-heat: rgba(245, 159, 58, 0.48); }
.pl-btns { display: flex; flex-wrap: wrap; align-items: center; gap: 0.5em; margin: 0 0 0.5em; }
.pl-btn { font: inherit; color: var(--pl-fg); background: var(--pl-btn); border: 1.5px solid var(--pl-border);
  border-radius: 999px; padding: 0.15em 0.95em; cursor: pointer; line-height: 1.5; margin: 0; }
.pl-btn:hover { border-color: var(--pl-teal); }
.pl-btn.pl-active { background: var(--pl-on); border-color: var(--pl-teal); font-weight: 600; }
.pl-body { display: flex; flex-wrap: wrap; align-items: center; gap: 0.6em 1.6em; }
.pl-plot { display: block; flex: 3 1 20em; min-width: 0; height: auto; }
.pl-plot text { font-family: inherit; fill: var(--pl-fg); }
.pl-panel { flex: 2 1 13em; min-width: 0; }
.pl-caption { font-weight: 600; min-height: 4.2em; margin: 0 0 0.5em; }
.pl-table { display: grid; grid-template-columns: auto 1fr 1fr; column-gap: 1.1em; row-gap: 0.14em;
  font-size: 1.08em; font-variant-numeric: tabular-nums; }
.pl-table .pl-num { text-align: right; font-weight: 600; }
.pl-table .pl-head { text-align: right; }
.pl-table .pl-heat { color: var(--pl-orange); }
.pl-table .pl-rule { grid-column: 1 / -1; border-top: 1.5px solid var(--pl-rule); margin: 0.22em 0; }
.pl-table .pl-foot { grid-column: 1 / -1; color: var(--pl-teal); font-weight: 600; }
.pl-compact { padding: 0.55em 0.8em; margin: 0; }
.pl-compact .pl-body { display: block; }
.pl-compact .pl-caption { display: none; }
.pl-compact .pl-table { grid-template-columns: auto 1fr 1fr 1fr; row-gap: 0.05em; margin-top: 0.2em; }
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
  const root = html("div", "pl-root", el);
  root.setAttribute("data-prevent-swipe", "");
  root.style.fontSize = get("fontSize", "15px");
  const compact = get("compact", false) === true;
  if (compact) root.classList.add("pl-compact");

  // state: the protocol shown, the run under way, the trace of (l, f) drawn so far, and the finished results
  let shown = null, run = null, trace = [[L1, K * L1]], lNow = L1, fNow = K * L1, wNow = 0;
  const done = {};

  // buttons
  const btns = html("div", "pl-btns", root), buttons = {};
  for (const key in PROTOCOLS) {
    const b = html("button", "pl-btn", btns, PROTOCOLS[key].label); b.type = "button";
    b.addEventListener("click", () => { b.blur(); play(key); });
    buttons[key] = b;
  }

  // picture: the chain above the force-extension plot, on the same horizontal axis
  const body = html("div", "pl-body", root);
  const plot = svg("svg", { viewBox: `0 0 ${W} ${H}`, class: "pl-plot", role: "img",
    "aria-label": "a chain pulled by a force, above a plot of the applied force against the extension; the area under the force is the work" }, body);
  const hatchId = "pl-hatch-" + Math.random().toString(36).slice(2, 8);
  const hatch = svg("pattern", { id: hatchId, width: 7, height: 7, patternUnits: "userSpaceOnUse", patternTransform: "rotate(45)" }, svg("defs", {}, plot));
  svg("line", { x1: 0, y1: 0, x2: 0, y2: 7, stroke: "var(--pl-muted)", "stroke-width": 2.6 }, hatch);
  const lab = (x, y, str, o = {}) => { const e = svg("text", Object.assign({ x, y, "font-size": 20 }, o), plot); e.textContent = str; return e; };

  // plot: axes, the equilibrium curve, the stored and dissipated areas, the applied force
  svg("line", { x1: PL, x2: PR, y1: PB, y2: PB, stroke: "var(--pl-muted)" }, plot);
  svg("line", { x1: PL, x2: PL, y1: PT, y2: PB, stroke: "var(--pl-muted)" }, plot);
  for (const l of [L1, L2]) {
    svg("line", { x1: X(l), x2: X(l), y1: PB, y2: PB + 6, stroke: "var(--pl-muted)" }, plot);
    lab(X(l), PB + 26, l, { "text-anchor": "middle" });
  }
  for (const f of [0, 1, 2]) {
    svg("line", { x1: PL - 6, x2: PL, y1: Y(f), y2: Y(f), stroke: "var(--pl-muted)" }, plot);
    lab(PL - 10, Y(f) + 6, f, { "text-anchor": "end" });
  }
  lab((PL + PR) / 2, H - 8, "extension (nm)", { "text-anchor": "middle" });
  lab(18, (PT + PB) / 2, "force (pN)", { "text-anchor": "middle", transform: `rotate(-90 18 ${(PT + PB) / 2})` });
  const stored = svg("path", { fill: "var(--pl-stored)", stroke: "none" }, plot);
  const heat = svg("path", { fill: "var(--pl-heat)", stroke: "none" }, plot);
  svg("line", { x1: X(0), y1: Y(0), x2: X(LMAX), y2: Y(K * LMAX), stroke: "var(--pl-red)", "stroke-width": 2, "stroke-dasharray": "7 5" }, plot);
  const eqLab = lab(X(LMAX) + 4, Y(K * LMAX) + 4, "", { style: "fill: var(--pl-red)", "font-style": "italic" });
  svg("tspan", {}, eqLab).textContent = "f";
  svg("tspan", { dy: "0.3em", "font-size": "75%" }, eqLab).textContent = "eq";
  const guide = svg("line", { stroke: "var(--pl-muted)", "stroke-width": 1.2, "stroke-dasharray": "2 4" }, plot);
  const applied = svg("path", { fill: "none", stroke: "var(--pl-fg)", "stroke-width": 3, "stroke-linejoin": "round" }, plot);
  const point = svg("circle", { r: 6, fill: "var(--pl-fg)" }, plot);

  // chain: a wall, links that straighten as the chain is stretched, and the applied force as an arrow on its end
  svg("rect", { x: X(0) - 14, y: CY - 36, width: 14, height: 72, fill: `url(#${hatchId})` }, plot);
  svg("line", { x1: X(0), x2: X(0), y1: CY - 36, y2: CY + 36, stroke: "var(--pl-fg)", "stroke-width": 2.4 }, plot);
  const links = svg("path", { fill: "none", stroke: "var(--pl-teal)", "stroke-width": 3, "stroke-linejoin": "round" }, plot);
  const beads = [];
  for (let i = 1; i < NSEG; i++) beads.push(svg("circle", { r: 5, fill: "var(--pl-teal)" }, plot));
  const arrowLine = svg("line", { stroke: "var(--pl-fg)", "stroke-width": 5, "stroke-linecap": "round" }, plot);
  const arrowHead = svg("path", { fill: "var(--pl-fg)" }, plot);
  const handle = svg("circle", { r: 9, fill: "var(--pl-fg)" }, plot);
  const fLab = lab(0, CY - 16, "f", { "font-size": 24, "font-style": "italic", "font-weight": 700, "text-anchor": "middle" });

  // the one place to read: a caption and the numbers
  const panel = html("div", "pl-panel", body);
  const caption = html("div", "pl-caption", panel);
  const table = html("div", "pl-table", panel), cells = {};
  if (compact) {                                                         // one column per pull, rows work and heat
    html("div", null, table);
    for (const key in PROTOCOLS) { html("div", "pl-head", table, PROTOCOLS[key].label); cells[key] = []; }
    html("div", null, table, "work");
    for (const key in PROTOCOLS) cells[key][0] = html("div", "pl-num", table);
    html("div", "pl-heat", table, "heat");
    for (const key in PROTOCOLS) cells[key][1] = html("div", "pl-num pl-heat", table);
  } else {                                                               // one row per pull, columns work and heat
    html("div", null, table); html("div", "pl-head", table, "work"); html("div", "pl-head pl-heat", table, "heat");
    html("div", "pl-rule", table);
    for (const key in PROTOCOLS) {
      html("div", null, table, PROTOCOLS[key].label);
      cells[key] = [html("div", "pl-num", table), html("div", "pl-num pl-heat", table)];
    }
  }
  html("div", "pl-rule", table);
  html("div", "pl-foot", table).innerHTML = `stored every time: ΔF = ${DF.toFixed(2)} pN nm`;

  function draw() {
    // chain
    const dx = (X(lNow) - X(0)) / NSEG, amp = Math.sqrt(Math.max(0, SEG * SEG - dx * dx)) / 2;
    let d = `M${X(0)},${CY}`;
    for (let i = 1; i <= NSEG; i++) {
      const x = X(0) + i * dx, y = i === NSEG ? CY : CY + (i % 2 ? -amp : amp);
      d += `L${x.toFixed(1)},${y.toFixed(1)}`;
      if (i < NSEG) { beads[i - 1].setAttribute("cx", x.toFixed(1)); beads[i - 1].setAttribute("cy", y.toFixed(1)); }
    }
    links.setAttribute("d", d);
    const xh = X(lNow), len = 14 + fNow / (K * L2) * 62;
    handle.setAttribute("cx", xh); handle.setAttribute("cy", CY);
    arrowLine.setAttribute("x1", xh + 12); arrowLine.setAttribute("x2", xh + len - 12); arrowLine.setAttribute("y1", CY); arrowLine.setAttribute("y2", CY);
    arrowHead.setAttribute("d", `M${xh + len},${CY}L${xh + len - 15},${CY - 9}L${xh + len - 15},${CY + 9}Z`);
    fLab.setAttribute("x", xh + len / 2 + 6);

    // plot
    const P = (q) => X(q[0]).toFixed(1) + "," + Y(q[1]).toFixed(1);
    applied.setAttribute("d", trace.map((q, i) => (i ? "L" : "M") + P(q)).join(""));
    stored.setAttribute("d", `M${X(L1)},${Y(0)}L${X(L1)},${Y(K * L1)}L${X(lNow)},${Y(K * lNow)}L${X(lNow)},${Y(0)}Z`);
    heat.setAttribute("d", "M" + trace.map(P).join("L") + `L${X(lNow)},${Y(K * lNow)}L${X(L1)},${Y(K * L1)}Z`);
    point.setAttribute("cx", X(lNow)); point.setAttribute("cy", Y(fNow));
    guide.setAttribute("x1", X(lNow)); guide.setAttribute("x2", X(lNow)); guide.setAttribute("y1", CY + 12); guide.setAttribute("y2", Y(fNow));

    // numbers, caption, buttons
    for (const key in PROTOCOLS) {
      const live = key === shown && run, w = live ? wNow : done[key];
      cells[key][0].textContent = w === undefined ? "–" : w.toFixed(1);
      const storedNow = live ? 0.5 * K * (lNow * lNow - L1 * L1) : DF;
      cells[key][1].textContent = w === undefined ? "–" : Math.max(0, w - storedNow).toFixed(1);
      buttons[key].classList.toggle("pl-active", key === shown);
    }
    caption.textContent = shown ? PROTOCOLS[shown].text : "Stretch a chain from 5 to 20 nm in a bath, slowly or fast. How much work does it take?";
  }

  function play(key) {                                                   // every pull starts from the same state
    const p = PROTOCOLS[key];
    shown = key; lNow = L1; fNow = force(p.tau, 0); wNow = 0;
    trace = p.tau <= 0 ? [[L1, K * L1], [L1, fNow]] : [[L1, fNow]];
    run = { p, s: { t: 0, l: L1, W: 0 }, tPrev: 0 };
    draw();
  }

  // dark mode, off-screen pause, animation loop
  const html0 = typeof document !== "undefined" ? document.documentElement : null;
  const syncDark = () => {
    const dark = !!html0 && html0.classList.contains("dark");
    if (dark !== root.classList.contains("pl-dark")) root.classList.toggle("pl-dark", dark);
  };
  const obs = html0 && typeof MutationObserver !== "undefined" ? new MutationObserver(syncDark) : null;
  if (obs) obs.observe(html0, { attributes: true, attributeFilter: ["class"] });
  let visible = true, raf = 0, alive = true;
  const io = typeof IntersectionObserver !== "undefined"
    ? new IntersectionObserver((entries) => { visible = entries[entries.length - 1].isIntersecting; }) : null;
  if (io) io.observe(root);

  function tick(t) {
    if (!alive) return;
    if (run && visible) {
      const { p, s } = run, dtReal = run.tPrev ? Math.min(0.05, (t - run.tPrev) / 1000) : 0;
      run.tPrev = t;
      const n = Math.max(1, Math.ceil(dtReal / p.rate / 0.002)), dt = dtReal / p.rate / n;
      for (let i = 0; i < n && dt > 0; i++) advance(s, p.tau, dt);
      if (s.t >= p.tau + TAIL) {                                         // finished: the last sliver, at the final force
        s.W += K * L2 * (L2 - s.l); s.l = L2;
        done[shown] = s.W; run = null;
      }
      lNow = s.l; fNow = force(p.tau, s.t); wNow = s.W;
      trace.push([lNow, fNow]);
      draw();
    } else if (run) run.tPrev = 0;
    raf = requestAnimationFrame(tick);
  }

  syncDark();
  draw();
  raf = requestAnimationFrame(tick);
  return () => { alive = false; cancelAnimationFrame(raf); if (obs) obs.disconnect(); if (io) io.disconnect(); };
}

export default { render };
export { PROTOCOLS, force, advance, work, K, L1, L2, DF };
