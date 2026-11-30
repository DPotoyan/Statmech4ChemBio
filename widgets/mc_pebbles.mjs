// Monte Carlo by throwing pebbles: an area estimated from the fraction of random points that land inside a shape.
//
// Pebbles land uniformly in the square [-1, 1] x [-1, 1] of area 4. The estimate of the area of the shape is
// 4 * (hits / N); for the unit circle that is an estimate of pi. Each pebble is a yes/no trial with probability
// p = area / 4, so the standard error of the estimate is 4 * sqrt(p (1 - p) / N): it shrinks as 1 / sqrt(N).
// Left: the pebbles (teal inside, orange outside) and the outline of the shape. Right: the running estimate against
// N on a log axis with the exact area (dashed), and the absolute error against N on log-log axes with the
// standard-error line.
//
// anywidget shape, export default { render({ model, el }) }, reading only model.get. No dependencies.
// Model keys, optional: fontSize (CSS size), shape ("circle", "ring" or "curve"), rate (pebbles per frame: 1, 10,
// 100 or 1000), status and note (false hides the verdict or the description).

const TEAL = "#107895", CARDINAL = "#C8102E", ORANGE = "#e07b00";
const SVGNS = "http://www.w3.org/2000/svg";
const AREA = 4;                                                      // area of the square the pebbles land in

function simpson(f, a, b, n = 2000) {
  const h = (b - a) / n;
  let s = f(a) + f(b);
  for (let i = 1; i < n; i++) s += (i % 2 ? 4 : 2) * f(a + i * h);
  return s * h / 3;
}

const bump = (x) => 2 * Math.exp(-4 * x * x) - 1;                    // a curve that stays inside the square

const SHAPES = {
  circle: { name: "circle", inside: (x, y) => x * x + y * y < 1, exact: Math.PI, symbol: "π" },
  ring: { name: "ring", inside: (x, y) => { const r2 = x * x + y * y; return r2 < 1 && r2 > 0.25; },
    exact: 0.75 * Math.PI, symbol: "3π/4" },
  curve: { name: "under a curve", inside: (x, y) => y < bump(x), exact: simpson((x) => bump(x) + 1, -1, 1), symbol: "area" },
};
const ORDER = ["circle", "ring", "curve"];

// a small seeded generator (mulberry32), so that tests are reproducible
function seeded(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// throw n pebbles at a shape and return how many land inside; each(x, y, hit) is called for every pebble
function throwPebbles(shape, n, rand = Math.random, each) {
  let hits = 0;
  for (let i = 0; i < n; i++) {
    const x = 2 * rand() - 1, y = 2 * rand() - 1, hit = shape.inside(x, y);
    if (hit) hits++;
    if (each) each(x, y, hit);
  }
  return hits;
}
const estimate = (hits, n) => AREA * hits / n;                       // area of the shape from the fraction inside
const stdError = (p, n) => AREA * Math.sqrt(p * (1 - p) / n);        // standard error for hit probability p

const W = 600, H = 400, PL = 66, PR = 590, T1 = 24, B1 = 170, T2 = 214, B2 = 360, CP = 440;
const EMIN = -4, EMAX = 0.7, NMAX = 1e7, MAXBUF = 30000, RATES = [1, 10, 100, 1000];

const CSS = `
.mp-root { --mp-fg: #212529; --mp-muted: #6c757d; --mp-border: #ced4da; --mp-btn: #f8f9fa; --mp-card: #ffffff;
  --mp-teal: ${TEAL}; --mp-orange: ${ORANGE}; --mp-red: ${CARDINAL}; --mp-on: #e7f1f4; --mp-grid: #e9ecef;
  color: var(--mp-fg); background: var(--mp-card); border: 1px solid var(--mp-border); border-radius: 10px;
  padding: 0.7em 1em; text-align: left; line-height: 1.4; letter-spacing: normal; font-family: inherit;
  box-sizing: border-box; max-width: 100%; margin: 0.6em 0 1.2em; }
.mp-root.mp-dark { --mp-fg: #e9ecef; --mp-muted: #adb5bd; --mp-border: #495057; --mp-btn: #2b3035; --mp-card: #1e2125;
  --mp-teal: #45a9c6; --mp-orange: #f59f3a; --mp-red: #f05d6f; --mp-on: #1f3a44; --mp-grid: #343a40; }
.mp-controls { display: flex; flex-wrap: wrap; align-items: center; gap: 0.4em 1.2em; margin: 0 0 0.5em; }
.mp-btns { display: flex; flex-wrap: wrap; gap: 0.35em; }
.mp-btn { font: inherit; color: var(--mp-fg); background: var(--mp-btn); border: 1px solid var(--mp-border);
  border-radius: 999px; padding: 0.12em 0.75em; cursor: pointer; line-height: 1.5; margin: 0; }
.mp-btn:hover { border-color: ${TEAL}; }
.mp-btn.mp-active { border-color: var(--mp-teal); background: var(--mp-on); font-weight: 600; }
.mp-body { display: flex; flex-wrap: wrap; gap: 0.6em 1.2em; align-items: flex-start; }
.mp-left { flex: 0 1 19em; min-width: 11em; }
.mp-right { flex: 1 1 22em; min-width: 15em; }
.mp-sand { display: block; width: 100%; aspect-ratio: 1; border: 1px solid var(--mp-border); border-radius: 6px; }
.mp-plot { display: block; width: 100%; height: auto; }
.mp-plot text { font-family: inherit; fill: var(--mp-fg); }
.mp-status { font-weight: 600; margin: 0.4em 0 0; min-height: 2.8em; font-variant-numeric: tabular-nums; }
.mp-note { color: var(--mp-muted); }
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
  const root = html("div", "mp-root", el);
  root.setAttribute("data-prevent-swipe", "");
  root.style.fontSize = get("fontSize", "15px");

  let current = SHAPES[get("shape", "circle")] ? get("shape", "circle") : "circle";
  let rate = RATES.includes(+get("rate", 10)) ? +get("rate", 10) : 10, running = true;
  let n = 0, hits = 0, next = 1, dec = 3;
  const trace = [];                                                  // [N, estimate] at roughly log-spaced N
  const buf = new Float32Array(3 * MAXBUF);                          // the most recent pebbles, for redrawing
  let bufN = 0, bufAt = 0;

  // controls
  const controls = html("div", "mp-controls", root);
  const shapeBtns = html("div", "mp-btns", controls), buttons = {};
  ORDER.forEach((key) => {
    const b = html("button", "mp-btn", shapeBtns, SHAPES[key].name); b.type = "button";
    b.addEventListener("click", () => { b.blur(); choose(key); });
    buttons[key] = b;
  });
  const btns = html("div", "mp-btns", controls);
  const button = (text, fn) => {
    const b = html("button", "mp-btn", btns, text); b.type = "button";
    b.addEventListener("click", () => { b.blur(); fn(); });
    return b;
  };
  const bRate = button(`rate ×${rate}`, () => { rate = RATES[(RATES.indexOf(rate) + 1) % RATES.length]; bRate.textContent = `rate ×${rate}`; });
  button("restart", () => restart());
  const setRun = (on) => { running = on; bRun.textContent = running ? "pause" : "run"; bRun.classList.toggle("mp-active", !running); };
  const bRun = button("pause", () => { if (!running && n >= NMAX) restart(); setRun(!running); });

  // the sand box and the plots
  const body = html("div", "mp-body", root);
  const canvas = html("canvas", "mp-sand", html("div", "mp-left", body));
  canvas.width = CP; canvas.height = CP;
  canvas.setAttribute("role", "img"); canvas.setAttribute("aria-label", "pebbles thrown at random into a square that contains the shape");
  const ctx = canvas.getContext("2d");
  const px = (v) => (v + 1) / 2 * CP, py = (v) => (1 - v) / 2 * CP;

  const plot = svg("svg", { viewBox: `0 0 ${W} ${H}`, class: "mp-plot", role: "img",
    "aria-label": "the running estimate of the area and its error, against the number of pebbles" }, html("div", "mp-right", body));
  const lab = (x, y, s, o = {}, parent = plot) => { const t = svg("text", Object.assign({ x, y, "font-size": 16 }, o), parent); t.textContent = s; return t; };
  const muted = "fill: var(--mp-muted)";
  svg("rect", { x: PL, y: T1, width: PR - PL, height: B1 - T1, fill: "none", stroke: "var(--mp-grid)" }, plot);
  svg("rect", { x: PL, y: T2, width: PR - PL, height: B2 - T2, fill: "none", stroke: "var(--mp-grid)" }, plot);
  lab(16, (T1 + B1) / 2, "estimate", { "text-anchor": "middle", transform: `rotate(-90 16 ${(T1 + B1) / 2})` });
  lab(16, (T2 + B2) / 2, "|error|", { "text-anchor": "middle", transform: `rotate(-90 16 ${(T2 + B2) / 2})` });
  lab(PR, B2 + 36, "number of pebbles, N →", { "text-anchor": "end", style: muted });
  const Y2 = (e) => B2 - (Math.max(EMIN, Math.min(EMAX, Math.log10(e))) - EMIN) / (EMAX - EMIN) * (B2 - T2);
  for (const k of [0, -1, -2, -3]) {
    svg("line", { x1: PL, x2: PR, y1: Y2(10 ** k), y2: Y2(10 ** k), stroke: "var(--mp-grid)" }, plot);
    lab(PL - 8, Y2(10 ** k) + 5, k === 0 ? "1" : (10 ** k).toFixed(-k), { "text-anchor": "end", style: muted });
  }
  const eHi = lab(PL - 8, T1 + 5, "", { "text-anchor": "end", style: muted });
  const eMid = lab(PL - 8, (T1 + B1) / 2 + 5, "", { "text-anchor": "end", style: muted });
  const eLo = lab(PL - 8, B1 + 5, "", { "text-anchor": "end", style: muted });
  svg("line", { x1: PL, x2: PR, y1: (T1 + B1) / 2, y2: (T1 + B1) / 2, stroke: "var(--mp-muted)", "stroke-width": 1.5, "stroke-dasharray": "6 5" }, plot);
  const exactLab = lab(PR - 6, (T1 + B1) / 2 - 7, "", { "text-anchor": "end", style: muted, "font-size": 14 });
  const ticks = svg("g", {}, plot);
  const seLine = svg("line", { stroke: "var(--mp-muted)", "stroke-width": 1.5, "stroke-dasharray": "6 5" }, plot);
  const seLab = lab(0, 0, "standard error ∝ 1/√N", { style: muted, "font-size": 14 });
  const pEst = svg("path", { fill: "none", stroke: "var(--mp-teal)", "stroke-width": 2, "stroke-linejoin": "round" }, plot);
  const pErr = svg("path", { fill: "none", stroke: "var(--mp-orange)", "stroke-width": 2, "stroke-linejoin": "round" }, plot);

  const status = html("div", "mp-status", root);
  if (get("status", true) === false) status.style.display = "none";
  const note = html("div", "mp-note", root);
  if (get("note", true) === false) note.style.display = "none";
  note.innerHTML = "Pebbles land uniformly in a square of area 4: teal inside the shape, orange outside. The estimate is " +
    "4 × (fraction inside). Dashed: the exact area, and the standard error 4√(p(1 − p)/N) of the estimate.";

  const X = (N) => PL + Math.log10(N) / dec * (PR - PL);
  function drawTicks() {
    while (ticks.firstChild) ticks.removeChild(ticks.firstChild);
    for (let k = 0; k <= dec; k++) {
      const x = PL + k / dec * (PR - PL);
      svg("line", { x1: x, x2: x, y1: B2, y2: B2 + 5, stroke: "var(--mp-muted)" }, ticks);
      if (k > 0 && k < dec) svg("line", { x1: x, x2: x, y1: T2, y2: B2, stroke: "var(--mp-grid)" }, ticks);
      const t = lab(x, B2 + 19, "10", { "text-anchor": "middle", style: muted, "font-size": 14 }, ticks);
      const sup = svg("tspan", { dy: "-0.5em", "font-size": "75%" }, t); sup.textContent = k;
    }
  }

  function colors() {
    const dark = root.classList.contains("mp-dark");
    return { hit: dark ? "rgba(69,169,198,0.75)" : "rgba(16,120,149,0.7)", miss: dark ? "rgba(245,159,58,0.6)" : "rgba(224,123,0,0.5)",
      line: dark ? "#e9ecef" : "#212529" };
  }
  function outline(c) {
    ctx.strokeStyle = c.line; ctx.lineWidth = 2.5; ctx.beginPath();
    if (current === "curve") {
      for (let i = 0; i <= 200; i++) { const x = -1 + 2 * i / 200; ctx[i ? "lineTo" : "moveTo"](px(x), py(bump(x))); }
    } else {
      ctx.arc(px(0), py(0), CP / 2, 0, 2 * Math.PI);
      if (current === "ring") { ctx.moveTo(px(0.5), py(0)); ctx.arc(px(0), py(0), CP / 4, 0, 2 * Math.PI); }
    }
    ctx.stroke();
  }
  function redrawSand() {                                              // after a theme change: repaint the stored pebbles
    const c = colors();
    ctx.clearRect(0, 0, CP, CP);
    for (let i = 0; i < bufN; i++) {
      ctx.fillStyle = buf[3 * i + 2] ? c.hit : c.miss;
      ctx.fillRect(px(buf[3 * i]) - 3.5, py(buf[3 * i + 1]) - 3.5, 7, 7);
    }
    outline(c);
  }

  function draw() {
    const sh = SHAPES[current], p0 = sh.exact / AREA, half = 0.25 * sh.exact;
    const Y1 = (v) => B1 - (Math.max(sh.exact - half, Math.min(sh.exact + half, v)) - (sh.exact - half)) / (2 * half) * (B1 - T1);
    eHi.textContent = (sh.exact + half).toFixed(2); eMid.textContent = sh.exact.toFixed(2); eLo.textContent = (sh.exact - half).toFixed(2);
    exactLab.textContent = `exact ${sh.symbol === "area" ? "area" : sh.symbol} = ${sh.exact.toFixed(4)}`;
    let de = "", dr = "", first = true;
    for (let i = 0; i < trace.length; i++) {
      const [N, est] = trace[i], x = X(N).toFixed(1);
      de += (i ? "L" : "M") + x + "," + Y1(est).toFixed(1);
      const err = Math.abs(est - sh.exact);
      if (err > 0) { dr += (first ? "M" : "L") + x + "," + Y2(err).toFixed(1); first = false; }
    }
    pEst.setAttribute("d", de); pErr.setAttribute("d", dr);
    const top = 10 ** dec;
    for (const [k, v] of [["x1", X(1)], ["x2", X(top)], ["y1", Y2(stdError(p0, 1))], ["y2", Y2(stdError(p0, top))]]) seLine.setAttribute(k, v);
    seLab.setAttribute("x", X(top ** 0.42)); seLab.setAttribute("y", Y2(stdError(p0, top ** 0.42)) - 9);

    if (!n) { status.textContent = "No pebbles yet."; return; }
    const est = estimate(hits, n), err = Math.abs(est - sh.exact), se = stdError(p0, n);
    let v;
    if (n >= NMAX) v = "Ten million pebbles thrown: press run to start again.";
    else if (n < 100) v = "A handful of pebbles: the estimate still jumps around.";
    else v = "One more correct digit costs 100 times more pebbles: the error shrinks as 1/√N.";
    status.innerHTML = `N = ${n.toLocaleString("en-US")} pebbles, ${hits.toLocaleString("en-US")} inside &nbsp; estimate 4 × ` +
      `${(hits / n).toFixed(4)} = ${est.toFixed(4)} &nbsp; error ${err.toFixed(4)} (expected ±${se.toFixed(4)})<br>${v}`;
  }

  function addPebbles(k) {
    const sh = SHAPES[current], c = colors();
    let left = Math.min(k, NMAX - n);
    while (left > 0) {
      const step = Math.min(left, Math.max(1, next - n));
      hits += throwPebbles(sh, step, Math.random, (x, y, hit) => {
        ctx.fillStyle = hit ? c.hit : c.miss;
        ctx.fillRect(px(x) - 3.5, py(y) - 3.5, 7, 7);
        buf[3 * bufAt] = x; buf[3 * bufAt + 1] = y; buf[3 * bufAt + 2] = hit ? 1 : 0;
        bufAt = (bufAt + 1) % MAXBUF; if (bufN < MAXBUF) bufN++;
      });
      n += step; left -= step;
      if (n >= next) { trace.push([n, estimate(hits, n)]); next = Math.max(n + 1, Math.ceil(n * 1.06)); }
    }
    outline(c);
    if (n > 10 ** dec && dec < 7) { dec++; drawTicks(); }
    if (n >= NMAX) setRun(false);
  }

  function restart() {
    n = 0; hits = 0; next = 1; dec = 3; trace.length = 0; bufN = 0; bufAt = 0;
    ctx.clearRect(0, 0, CP, CP); outline(colors());
    drawTicks(); draw();
  }
  function choose(key) {
    current = key;
    ORDER.forEach((k) => buttons[k].classList.toggle("mp-active", k === key));
    restart();
    if (!running) setRun(true);
  }

  // run only while on screen: a page can hold several widgets, and a deck keeps hidden slides in the DOM
  let visible = true, raf = 0, alive = true;
  const io = typeof IntersectionObserver !== "undefined"
    ? new IntersectionObserver((entries) => { visible = entries[entries.length - 1].isIntersecting; }) : null;
  if (io) io.observe(root);
  function tick() {
    if (!alive) return;
    if (running && visible && n < NMAX) { addPebbles(rate); draw(); }
    raf = requestAnimationFrame(tick);
  }

  const html0 = typeof document !== "undefined" ? document.documentElement : null;
  const syncDark = () => {
    const dark = !!html0 && html0.classList.contains("dark");
    if (dark !== root.classList.contains("mp-dark")) { root.classList.toggle("mp-dark", dark); redrawSand(); }
  };
  const obs = html0 && typeof MutationObserver !== "undefined" ? new MutationObserver(syncDark) : null;
  if (obs) obs.observe(html0, { attributes: true, attributeFilter: ["class"] });

  syncDark();
  choose(current);
  raf = requestAnimationFrame(tick);
  return () => { alive = false; cancelAnimationFrame(raf); if (obs) obs.disconnect(); if (io) io.disconnect(); };
}

export default { render };
export { SHAPES, AREA, throwPebbles, estimate, stdError, seeded };
