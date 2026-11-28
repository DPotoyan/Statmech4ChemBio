// Random walkers becoming diffusion, running live in the browser.
//
// N independent 1D walkers start at the origin. Every time step tau = 1 each one takes a random step of mean 0 and
// variance ell^2, drawn by one of three rules: a coin flip (+ell or -ell), a uniform step, or a Gaussian step.
// The diffusion coefficient is the same for all three, D = ell^2 / (2 tau).
// Left: the walkers as dots (a sample of them), the histogram of all positions, and the solution of the diffusion
// equation at the same time, P(x, t) = exp(-x^2 / 4Dt) / sqrt(4 pi D t). Right: the mean squared displacement against
// the line 2Dt.
//
// anywidget shape, export default { render({ model, el }) }, reading only model.get. No dependencies.
// Model keys, optional: fontSize (CSS size), N (walkers, default 3000), ell (step length, default 1),
// rule ("coin", "uniform" or "gauss"), status and note (false hides the verdict or the description).

const TEAL = "#107895", CARDINAL = "#C8102E", ORANGE = "#e07b00";
const SVGNS = "http://www.w3.org/2000/svg";
const SQRT3 = Math.sqrt(3);

function gaussRandom(rand = Math.random) {                           // Box-Muller
  let u = 0;
  while (u === 0) u = rand();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * rand());
}

// one step of mean 0 and variance ell^2, for each rule
const STEPS = {
  coin: (ell, rand) => (rand() < 0.5 ? -ell : ell),
  uniform: (ell, rand) => (2 * rand() - 1) * SQRT3 * ell,
  gauss: (ell, rand) => ell * gaussRandom(rand),
};
const RULES = [["coin", "coin flip ±ℓ"], ["uniform", "uniform"], ["gauss", "Gaussian"]];

function createWalkers(N, rand = Math.random) {
  const x = new Float64Array(N);
  const st = { N, x, t: 0 };
  st.reset = () => { x.fill(0); st.t = 0; };
  st.step = (rule, ell) => {
    const f = STEPS[rule] || STEPS.coin;
    for (let i = 0; i < N; i++) x[i] += f(ell, rand);
    st.t++;
  };
  st.msd = () => { let s = 0; for (let i = 0; i < N; i++) s += x[i] * x[i]; return s / N; };
  st.mean = () => { let s = 0; for (let i = 0; i < N; i++) s += x[i]; return s / N; };
  return st;
}

// solution of the diffusion equation for a point source at the origin
function gaussianPdf(x, D, t) {
  return Math.exp(-x * x / (4 * D * t)) / Math.sqrt(4 * Math.PI * D * t);
}

// histogram of positions as a probability density on nbins bins of the given width starting at lo
function density(x, lo, width, nbins) {
  const h = new Float64Array(nbins);
  for (let i = 0; i < x.length; i++) {
    const b = Math.floor((x[i] - lo) / width);
    if (b >= 0 && b < nbins) h[b] += 1;
  }
  for (let b = 0; b < nbins; b++) h[b] /= x.length * width;
  return h;
}

const TMAX = 400, XV = 60, NDOTS = 300;
const W = 640, H = 400, PL = 50, PR = 630, ST = 18, SB = 84, HT = 118, HB = 360;       // left plot: strip and histogram
const W2 = 360, QL = 66, QR = 350, QT = 22, QB = 360;                                 // right plot: MSD

const CSS = `
.dw-root { --dw-fg: #212529; --dw-muted: #6c757d; --dw-border: #ced4da; --dw-btn: #f8f9fa; --dw-card: #ffffff;
  --dw-teal: ${TEAL}; --dw-orange: ${ORANGE}; --dw-red: ${CARDINAL}; --dw-on: #e7f1f4; --dw-grid: #e9ecef;
  color: var(--dw-fg); background: var(--dw-card); border: 1px solid var(--dw-border); border-radius: 10px;
  padding: 0.7em 1em; text-align: left; line-height: 1.4; letter-spacing: normal; font-family: inherit;
  box-sizing: border-box; max-width: 100%; margin: 0.6em 0 1.2em; }
.dw-root.dw-dark { --dw-fg: #e9ecef; --dw-muted: #adb5bd; --dw-border: #495057; --dw-btn: #2b3035; --dw-card: #1e2125;
  --dw-teal: #45a9c6; --dw-orange: #f59f3a; --dw-red: #f05d6f; --dw-on: #1f3a44; --dw-grid: #343a40; }
.dw-controls { display: flex; flex-wrap: wrap; align-items: center; gap: 0.4em 1.2em; margin: 0 0 0.5em; }
.dw-btns { display: flex; flex-wrap: wrap; gap: 0.35em; }
.dw-btn { font: inherit; color: var(--dw-fg); background: var(--dw-btn); border: 1px solid var(--dw-border);
  border-radius: 999px; padding: 0.12em 0.75em; cursor: pointer; line-height: 1.5; margin: 0; }
.dw-btn:hover { border-color: ${TEAL}; }
.dw-btn.dw-active { border-color: var(--dw-teal); background: var(--dw-on); font-weight: 600; }
.dw-slider { display: flex; align-items: center; gap: 0.5em; }
.dw-slider input { width: 8em; accent-color: ${TEAL}; }
.dw-val { font-variant-numeric: tabular-nums; min-width: 2.2em; color: var(--dw-muted); }
.dw-body { display: flex; flex-wrap: wrap; gap: 0.6em 1.2em; align-items: flex-start; }
.dw-left { flex: 1.7 1 24em; min-width: 15em; }
.dw-right { flex: 1 1 14em; min-width: 11em; }
.dw-plot { display: block; width: 100%; height: auto; }
.dw-plot text { font-family: inherit; fill: var(--dw-fg); }
.dw-status { font-weight: 600; margin: 0.4em 0 0; min-height: 2.8em; font-variant-numeric: tabular-nums; }
.dw-note { color: var(--dw-muted); }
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

let uid = 0;

function render({ model, el }) {
  const get = (k, d) => { try { const v = model.get(k); return v === undefined || v === null ? d : v; } catch (e) { return d; } };

  const style = html("style", null, el); style.textContent = CSS;
  const root = html("div", "dw-root", el);
  root.setAttribute("data-prevent-swipe", "");
  root.style.fontSize = get("fontSize", "15px");

  const N = Math.max(200, Math.min(20000, Math.round(+get("N", 3000)) || 3000));
  let ell = Math.max(0.5, Math.min(2, +get("ell", 1) || 1));
  let rule = STEPS[get("rule", "coin")] ? get("rule", "coin") : "coin";
  const walkers = createWalkers(N);
  const jitter = new Float64Array(NDOTS);
  for (let i = 0; i < NDOTS; i++) jitter[i] = Math.random();

  // controls
  const controls = html("div", "dw-controls", root);
  const box = html("label", "dw-slider", controls);
  html("span", null, box, "step length ℓ");
  const sL = html("input", null, box); sL.type = "range"; sL.min = 0.5; sL.max = 2; sL.step = 0.1; sL.value = ell;
  const vL = html("span", "dw-val", box);
  sL.addEventListener("change", () => sL.blur());
  const ruleBtns = html("div", "dw-btns", controls), ruleBtn = {};
  RULES.forEach(([key, label]) => {
    const b = html("button", "dw-btn", ruleBtns, label); b.type = "button";
    b.addEventListener("click", () => { b.blur(); rule = key; restart(); });
    ruleBtn[key] = b;
  });
  const btns = html("div", "dw-btns", controls);
  const button = (text, fn) => {
    const b = html("button", "dw-btn", btns, text); b.type = "button";
    b.addEventListener("click", () => { b.blur(); fn(); });
    return b;
  };
  button("restart", () => restart());
  const SPEEDS = [0.25, 1, 4];
  let speed = 0.25, running = true, acc = 0;
  const bSpeed = button("speed ×1", () => {
    speed = SPEEDS[(SPEEDS.indexOf(speed) + 1) % SPEEDS.length];
    bSpeed.textContent = `speed ×${speed * 4}`;
  });
  const bRun = button("pause", () => { running = !running; bRun.textContent = running ? "pause" : "run"; bRun.classList.toggle("dw-active", !running); });

  // left plot: walkers as dots above the histogram of their positions
  const body = html("div", "dw-body", root);
  const plot = svg("svg", { viewBox: `0 0 ${W} ${H}`, class: "dw-plot", role: "img",
    "aria-label": "random walkers spreading from the origin, and the histogram of their positions against a Gaussian" }, html("div", "dw-left", body));
  const lab = (p, x, y, s, o = {}) => { const t = svg("text", Object.assign({ x, y, "font-size": 16 }, o), p); t.textContent = s; return t; };
  const muted = "fill: var(--dw-muted)";
  const X = (x) => PL + (x + XV) / (2 * XV) * (PR - PL);
  const clipId = `dw-clip-${uid++}`;
  const clip = svg("clipPath", { id: clipId }, svg("defs", {}, plot));
  svg("rect", { x: PL, y: 0, width: PR - PL, height: HB }, clip);
  svg("rect", { x: PL, y: ST, width: PR - PL, height: SB - ST, fill: "none", stroke: "var(--dw-grid)" }, plot);
  svg("line", { x1: PL, x2: PR, y1: HB, y2: HB, stroke: "var(--dw-muted)" }, plot);
  svg("line", { x1: PL, x2: PL, y1: HT, y2: HB, stroke: "var(--dw-muted)" }, plot);
  svg("line", { x1: X(0), x2: X(0), y1: ST, y2: HB, stroke: "var(--dw-grid)" }, plot);
  for (const x of [-40, -20, 0, 20, 40]) {
    svg("line", { x1: X(x), x2: X(x), y1: HB, y2: HB + 5, stroke: "var(--dw-muted)" }, plot);
    lab(plot, X(x), HB + 22, x, { "text-anchor": "middle", style: muted });
  }
  lab(plot, PR, HB + 38, "position x →", { "text-anchor": "end", style: muted });
  lab(plot, 16, (HT + HB) / 2, "P(x, t)", { "text-anchor": "middle", transform: `rotate(-90 16 ${(HT + HB) / 2})` });
  const yTick = svg("line", { x1: PL - 5, x2: PL, stroke: "var(--dw-muted)" }, plot);
  const yTickLab = lab(plot, PL - 8, 0, "", { "text-anchor": "end", style: muted, "font-size": 14 });
  const g = svg("g", { "clip-path": `url(#${clipId})` }, plot);
  const dots = [];
  for (let i = 0; i < NDOTS; i++) dots.push(svg("circle", { r: 2.4, cy: (ST + 6 + jitter[i] * (SB - ST - 12)).toFixed(1), fill: "var(--dw-teal)", "fill-opacity": 0.55 }, g));
  const bars = svg("path", { fill: "var(--dw-teal)", "fill-opacity": 0.3, stroke: "var(--dw-teal)", "stroke-width": 1.2 }, g);
  const curve = svg("path", { fill: "none", stroke: "var(--dw-red)", "stroke-width": 2.6 }, g);
  const sigmaLine = svg("line", { y1: SB + 14, y2: SB + 14, stroke: "var(--dw-red)", "stroke-width": 3, "stroke-linecap": "round" }, g);
  const sigmaLab = lab(plot, X(0), SB + 30, "", { "text-anchor": "middle", style: "fill: var(--dw-red)", "font-size": 14 });

  // right plot: mean squared displacement against 2Dt
  const plot2 = svg("svg", { viewBox: `0 0 ${W2} ${H}`, class: "dw-plot", role: "img",
    "aria-label": "mean squared displacement against time, with the line 2Dt" }, html("div", "dw-right", body));
  svg("line", { x1: QL, x2: QR, y1: QB, y2: QB, stroke: "var(--dw-muted)" }, plot2);
  svg("line", { x1: QL, x2: QL, y1: QT, y2: QB, stroke: "var(--dw-muted)" }, plot2);
  const TX = (t) => QL + t / TMAX * (QR - QL);
  lab(plot2, QL, QB + 22, "0", { "text-anchor": "middle", style: muted });
  lab(plot2, QR, QB + 22, TMAX, { "text-anchor": "end", style: muted });
  lab(plot2, (QL + QR) / 2, QB + 38, "steps t", { "text-anchor": "middle", style: muted });
  lab(plot2, 16, (QT + QB) / 2, "⟨x²⟩", { "text-anchor": "middle", transform: `rotate(-90 16 ${(QT + QB) / 2})` });
  const mTop = lab(plot2, QL - 8, 0, "", { "text-anchor": "end", style: muted, "font-size": 14 });
  const mTopTick = svg("line", { x1: QL - 5, x2: QL, stroke: "var(--dw-muted)" }, plot2);
  const theory = svg("line", { stroke: "var(--dw-muted)", "stroke-width": 1.8, "stroke-dasharray": "6 5" }, plot2);
  const pMsd = svg("path", { fill: "none", stroke: "var(--dw-teal)", "stroke-width": 2.4, "stroke-linejoin": "round" }, plot2);
  lab(plot2, QL + 10, QT + 14, "2Dt", { style: muted });
  svg("line", { x1: QL + 44, x2: QL + 74, y1: QT + 9, y2: QT + 9, stroke: "var(--dw-muted)", "stroke-width": 1.8, "stroke-dasharray": "6 5" }, plot2);
  lab(plot2, QL + 10, QT + 36, "walkers", { style: "fill: var(--dw-teal)" });

  const status = html("div", "dw-status", root);
  if (get("status", true) === false) status.style.display = "none";
  const note = html("div", "dw-note", root);
  if (get("note", true) === false) note.style.display = "none";
  note.innerHTML = `${N} independent walkers; every step has mean 0 and variance ℓ². Dots: ${NDOTS} of them. Bars: histogram of all ` +
    "positions. Red curve: the solution of the diffusion equation, e<sup>−x²/4Dt</sup>/√(4πDt), with D = ℓ²/2τ. " +
    "Red bar: its width ±√(2Dt). Right: mean squared displacement against 2Dt (dashed).";

  const msdBuf = [];
  function restart() { walkers.reset(); msdBuf.length = 0; msdBuf.push(0); acc = 0; draw(); }

  function draw() {
    const D = ell * ell / 2, t = walkers.t;
    vL.textContent = ell.toFixed(1);
    RULES.forEach(([key]) => ruleBtn[key].classList.toggle("dw-active", key === rule));

    // dots
    const x = walkers.x;
    for (let i = 0; i < NDOTS; i++) dots[i].setAttribute("cx", X(x[i]).toFixed(1));

    // histogram: bins two lattice sites wide (or a multiple), offset by half a site so that coin-flip walkers,
    // which sit on every other site, fill every bin evenly
    const width = 2 * ell * Math.max(1, Math.round(1 / ell)), nb = Math.ceil(2 * XV / width) + 2;
    const lo = -0.5 * ell - Math.ceil(XV / width) * width;
    const h = density(x, lo, width, nb);
    const yMax = 1.15 * gaussianPdf(0, D, 6);
    const Y = (p) => HB - Math.min(p / yMax, 1.3) * (HB - HT);
    let d = `M${X(lo).toFixed(1)},${HB}`;
    for (let b = 0; b < nb; b++) d += `L${X(lo + b * width).toFixed(1)},${Y(h[b]).toFixed(1)}L${X(lo + (b + 1) * width).toFixed(1)},${Y(h[b]).toFixed(1)}`;
    bars.setAttribute("d", d + `L${X(lo + nb * width).toFixed(1)},${HB}Z`);
    let dc = "";
    if (t > 0) {
      for (let i = 0; i <= 240; i++) {
        const xx = -XV + 2 * XV * i / 240;
        dc += (i ? "L" : "M") + X(xx).toFixed(1) + "," + Y(gaussianPdf(xx, D, t)).toFixed(1);
      }
    }
    curve.setAttribute("d", dc);
    const tickVal = +(0.8 * yMax).toPrecision(1);
    yTick.setAttribute("y1", Y(tickVal)); yTick.setAttribute("y2", Y(tickVal));
    yTickLab.setAttribute("y", Y(tickVal) + 5); yTickLab.textContent = tickVal;
    const sig = Math.sqrt(2 * D * t);
    sigmaLine.setAttribute("x1", X(-sig)); sigmaLine.setAttribute("x2", X(sig));
    sigmaLab.textContent = t > 0 ? `±√(2Dt) = ±${sig.toFixed(1)}` : "";

    // mean squared displacement
    const mMax = 2 * D * TMAX * 1.12, MY = (m) => QB - Math.min(m / mMax, 1.05) * (QB - QT);
    let dm = "";
    for (let i = 0; i < msdBuf.length; i++) dm += (i ? "L" : "M") + TX(i).toFixed(1) + "," + MY(msdBuf[i]).toFixed(1);
    pMsd.setAttribute("d", dm);
    for (const [k, v] of [["x1", TX(0)], ["y1", MY(0)], ["x2", TX(TMAX)], ["y2", MY(2 * D * TMAX)]]) theory.setAttribute(k, v);
    mTop.setAttribute("y", MY(2 * D * TMAX) + 5); mTop.textContent = (2 * D * TMAX).toFixed(0);
    mTopTick.setAttribute("y1", MY(2 * D * TMAX)); mTopTick.setAttribute("y2", MY(2 * D * TMAX));

    const msd = msdBuf[msdBuf.length - 1];
    let v;
    if (t === 0) v = "All walkers start at the origin.";
    else if (t >= TMAX) v = "Run complete: press restart, or change the step rule and compare.";
    else v = "Any step rule with the same variance ℓ² gives the same Gaussian and the same slope 2D.";
    status.innerHTML = `t = ${t} steps &nbsp; ⟨x²⟩ = ${msd.toFixed(1)} &nbsp; 2Dt = ${(2 * D * t).toFixed(1)} &nbsp; D = ℓ²/2τ = ${D.toFixed(2)}<br>${v}`;
  }

  sL.addEventListener("input", () => { ell = +sL.value; restart(); });

  // run only while on screen: a page can hold several widgets, and a deck keeps hidden slides in the DOM
  let visible = true, raf = 0, alive = true;
  const io = typeof IntersectionObserver !== "undefined"
    ? new IntersectionObserver((entries) => { visible = entries[entries.length - 1].isIntersecting; }) : null;
  if (io) io.observe(root);
  function tick() {
    if (!alive) return;
    if (running && visible && walkers.t < TMAX) {
      acc += speed;
      let stepped = false;
      while (acc >= 1 && walkers.t < TMAX) { walkers.step(rule, ell); msdBuf.push(walkers.msd()); acc -= 1; stepped = true; }
      if (stepped) draw();
    }
    raf = requestAnimationFrame(tick);
  }

  const html0 = typeof document !== "undefined" ? document.documentElement : null;
  const syncDark = () => {
    const dark = !!html0 && html0.classList.contains("dark");
    if (dark !== root.classList.contains("dw-dark")) root.classList.toggle("dw-dark", dark);
  };
  const obs = html0 && typeof MutationObserver !== "undefined" ? new MutationObserver(syncDark) : null;
  if (obs) obs.observe(html0, { attributes: true, attributeFilter: ["class"] });

  syncDark();
  restart();
  raf = requestAnimationFrame(tick);
  return () => { alive = false; cancelAnimationFrame(raf); if (obs) obs.disconnect(); if (io) io.disconnect(); };
}

export default { render };
export { createWalkers, gaussianPdf, density, STEPS };
