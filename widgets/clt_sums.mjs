// The central limit theorem, live: the histogram of the sum (or mean) of N independent draws from a parent distribution.
//
// Pick a parent (a die, a coin, a uniform or an exponential random number), slide N, and samples of S_N = X_1 + ... + X_N
// pour into a histogram. The curve is the Gaussian the theorem predicts, N(N mu, N sigma^2). In "sum" mode the window
// follows the sum, so only the shape is seen to change (CLT). In "mean" mode the window is the fixed range of one draw,
// so the histogram of S_N / N is seen to narrow as 1 / sqrt(N) (law of large numbers).
// The readout compares the sample mean and variance with N mu and N sigma^2, and reports the distance from the Gaussian:
// half the summed difference between the bin probabilities of the histogram and of the Gaussian (0 is a perfect match).
//
// anywidget shape, export default { render({ model, el }) }, reading only model.get. No dependencies.
// Model keys, optional: fontSize (CSS size), parent ("die", "coin", "uniform" or "exponential"), N (1 to 50, default 2),
// mode ("sum" or "mean"), status and note (false hides the readout or the description).

const TEAL = "#107895", CARDINAL = "#C8102E", ORANGE = "#e07b00";
const SVGNS = "http://www.w3.org/2000/svg";
const NMAX = 50, CAP = 200000, MAXBINS = 80;

// parent distributions: exact mean and variance, the support [lo, hi], and the range shown in "mean" mode
const PARENTS = {
  die: { name: "die", label: "a fair die, 1 to 6", discrete: true, lo: 1, hi: 6, view: [1, 6], mean: 3.5, variance: 35 / 12,
    sample: (rand) => 1 + Math.floor(6 * rand()) },
  coin: { name: "coin", label: "a fair coin, 0 or 1", discrete: true, lo: 0, hi: 1, view: [0, 1], mean: 0.5, variance: 0.25,
    sample: (rand) => (rand() < 0.5 ? 1 : 0) },
  uniform: { name: "uniform", label: "uniform on [0, 1]", discrete: false, lo: 0, hi: 1, view: [0, 1], mean: 0.5, variance: 1 / 12,
    sample: (rand) => rand() },
  exponential: { name: "exponential", label: "exponential with rate 1", discrete: false, lo: 0, hi: Infinity, view: [0, 5], mean: 1,
    variance: 1, sample: (rand) => -Math.log(1 - rand()) },
};
const ORDER = ["die", "coin", "uniform", "exponential"];

// one sample of the sum of n independent draws
function sampleSum(parent, n, rand = Math.random) {
  let s = 0;
  for (let i = 0; i < n; i++) s += parent.sample(rand);
  return s;
}

// error function (Abramowitz and Stegun 7.1.26, absolute error below 1.5e-7) and the normal distribution built on it
function erf(x) {
  const t = 1 / (1 + 0.3275911 * Math.abs(x));
  const y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x);
  return x >= 0 ? y : -y;
}
const normalCdf = (x, mean, sd) => 0.5 * (1 + erf((x - mean) / (sd * Math.SQRT2)));
const normalPdf = (x, mean, sd) => Math.exp(-0.5 * ((x - mean) / sd) ** 2) / (sd * Math.sqrt(2 * Math.PI));

// histogram bins for the sum of n draws: { x0, width, count }, in units of the sum.
// Discrete parents get bins centered on the integers (merged in groups when there are too many).
function makeBins(parent, n, mode) {
  const m = n * parent.mean, s = Math.sqrt(n * parent.variance);
  let lo, hi;
  if (mode === "mean") { lo = n * parent.view[0]; hi = n * parent.view[1]; }
  else { lo = Math.max(n * parent.lo, m - 4.5 * s); hi = Math.min(n * parent.hi, m + 4.5 * s); }
  if (parent.discrete) {
    const iLo = Math.ceil(lo - 1e-9), iHi = Math.floor(hi + 1e-9), nvals = iHi - iLo + 1, k = Math.ceil(nvals / MAXBINS);
    return { x0: iLo - 0.5, width: k, count: Math.ceil(nvals / k) };
  }
  const count = 60;
  return { x0: lo, width: (hi - lo) / count, count };
}

// half the summed difference between histogram and Gaussian bin probabilities, the mass outside the window included
function gaussianDistance(counts, total, bins, mean, sd) {
  if (!total) return 1;
  let d = 0, inHist = 0, inGauss = 0;
  for (let i = 0; i < bins.count; i++) {
    const a = bins.x0 + i * bins.width, g = normalCdf(a + bins.width, mean, sd) - normalCdf(a, mean, sd), h = counts[i] / total;
    d += Math.abs(h - g); inHist += h; inGauss += g;
  }
  return 0.5 * (d + Math.abs(inHist - inGauss));
}

const W = 1000, H = 360, PL = 30, PR = 985, PT = 18, PB = 312;

const CSS = `
.cs-root { --cs-fg: #212529; --cs-muted: #6c757d; --cs-border: #ced4da; --cs-btn: #f8f9fa; --cs-card: #ffffff;
  --cs-teal: ${TEAL}; --cs-orange: ${ORANGE}; --cs-red: ${CARDINAL}; --cs-on: #e7f1f4; --cs-grid: #e9ecef;
  color: var(--cs-fg); background: var(--cs-card); border: 1px solid var(--cs-border); border-radius: 10px;
  padding: 0.7em 1em; text-align: left; line-height: 1.4; letter-spacing: normal; font-family: inherit;
  box-sizing: border-box; max-width: 100%; margin: 0.6em 0 1.2em; }
.cs-root.cs-dark { --cs-fg: #e9ecef; --cs-muted: #adb5bd; --cs-border: #495057; --cs-btn: #2b3035; --cs-card: #1e2125;
  --cs-teal: #45a9c6; --cs-orange: #f59f3a; --cs-red: #f05d6f; --cs-on: #1f3a44; --cs-grid: #343a40; }
.cs-controls { display: flex; flex-wrap: wrap; align-items: center; gap: 0.4em 1.2em; margin: 0 0 0.4em; }
.cs-btns { display: flex; flex-wrap: wrap; gap: 0.35em; }
.cs-btn { font: inherit; color: var(--cs-fg); background: var(--cs-btn); border: 1px solid var(--cs-border);
  border-radius: 999px; padding: 0.12em 0.75em; cursor: pointer; line-height: 1.5; margin: 0; }
.cs-btn:hover { border-color: ${TEAL}; }
.cs-btn.cs-active { border-color: var(--cs-teal); background: var(--cs-on); font-weight: 600; }
.cs-slider { display: flex; align-items: center; gap: 0.5em; }
.cs-slider input { width: 11em; accent-color: ${TEAL}; }
.cs-val { font-variant-numeric: tabular-nums; min-width: 1.6em; font-weight: 600; }
.cs-plot { display: block; width: 100%; height: auto; }
.cs-plot text { font-family: inherit; fill: var(--cs-fg); }
.cs-status { font-weight: 600; margin: 0.2em 0 0; min-height: 4.2em; font-variant-numeric: tabular-nums; }
.cs-note { color: var(--cs-muted); }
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
const fmt = (x) => (Math.abs(x) >= 100 ? x.toFixed(1) : Math.abs(x) >= 10 ? x.toFixed(2) : x.toFixed(3));

function render({ model, el }) {
  const get = (k, d) => { try { const v = model.get(k); return v === undefined || v === null ? d : v; } catch (e) { return d; } };

  const style = html("style", null, el); style.textContent = CSS;
  const root = html("div", "cs-root", el);
  root.setAttribute("data-prevent-swipe", "");
  root.style.fontSize = get("fontSize", "15px");

  let current = PARENTS[get("parent", "die")] ? get("parent", "die") : "die";
  let n = Math.max(1, Math.min(NMAX, Math.round(+get("N", 2)) || 2));
  let mode = get("mode", "sum") === "mean" ? "mean" : "sum";
  let running = true;

  // controls
  const controls = html("div", "cs-controls", root);
  const group = () => html("div", "cs-btns", controls);
  const button = (parent, text, fn) => {
    const b = html("button", "cs-btn", parent, text); b.type = "button";
    b.addEventListener("click", () => { b.blur(); fn(); });
    return b;
  };
  const gParents = group(), bParents = {};
  ORDER.forEach((key) => { bParents[key] = button(gParents, PARENTS[key].name, () => { current = key; restart(); }); });
  const box = html("label", "cs-slider", controls);
  html("span", null, box, "draws added, N");
  const sN = html("input", null, box); sN.type = "range"; sN.min = 1; sN.max = NMAX; sN.step = 1; sN.value = n;
  const vN = html("span", "cs-val", box);
  sN.addEventListener("input", () => { n = +sN.value; restart(); });
  sN.addEventListener("change", () => sN.blur());
  const gMode = group(), bModes = {};
  ["sum", "mean"].forEach((key) => { bModes[key] = button(gMode, key, () => { mode = key; restart(); }); });
  const gRun = group();
  button(gRun, "restart", () => restart());
  const bRun = button(gRun, "pause", () => { running = !running; bRun.textContent = running ? "pause" : "run"; bRun.classList.toggle("cs-active", !running); });

  // plot
  const plot = svg("svg", { viewBox: `0 0 ${W} ${H}`, class: "cs-plot", role: "img",
    "aria-label": "histogram of the sum of N draws with the Gaussian predicted by the central limit theorem" }, root);
  svg("line", { x1: PL, x2: PR, y1: PB, y2: PB, stroke: "var(--cs-muted)" }, plot);
  const gBars = svg("g", {}, plot);
  const meanLine = svg("line", { y1: PT, y2: PB, stroke: "var(--cs-muted)", "stroke-width": 1.5, "stroke-dasharray": "6 5" }, plot);
  const curve = svg("path", { fill: "none", stroke: "var(--cs-red)", "stroke-width": 3, "stroke-linejoin": "round" }, plot);
  const ticks = [];
  for (let i = 0; i < 6; i++) {
    ticks.push({ mark: svg("line", { y1: PB, y2: PB + 6, stroke: "var(--cs-muted)" }, plot),
      text: svg("text", { y: PB + 24, "font-size": 16, "text-anchor": "middle", style: "fill: var(--cs-muted)" }, plot) });
  }
  const xLab = svg("text", { x: PR, y: H - 6, "font-size": 16, "text-anchor": "end", style: "fill: var(--cs-muted)" }, plot);
  const legend = svg("text", { x: PL + 6, y: PT + 14, "font-size": 16, style: "fill: var(--cs-red)", "font-weight": 600 }, plot);
  const meanLab = svg("text", { y: PT + 14, "font-size": 16, style: "fill: var(--cs-muted)" }, plot);

  const status = html("div", "cs-status", root);
  if (get("status", true) === false) status.style.display = "none";
  const note = html("div", "cs-note", root);
  if (get("note", true) === false) note.style.display = "none";
  note.innerHTML = "Bars: the samples so far. Red: the Gaussian with the predicted mean and variance. <b>sum</b> follows the sum, " +
    "so only its shape changes with N; <b>mean</b> keeps the range of a single draw fixed, so the histogram is seen to narrow. " +
    "Distance from the Gaussian: half the summed difference of the bin probabilities, 0 for a perfect match.";

  let bins, counts, bars = [], total = 0, sum1 = 0, sum2 = 0;

  function restart() {
    const p = PARENTS[current];
    bins = makeBins(p, n, mode);
    counts = new Float64Array(bins.count);
    total = 0; sum1 = 0; sum2 = 0;
    while (gBars.firstChild) gBars.removeChild(gBars.firstChild);
    bars = [];
    for (let i = 0; i < bins.count; i++) bars.push(svg("rect", { fill: "var(--cs-teal)", "fill-opacity": 0.55 }, gBars));
    ORDER.forEach((k) => bParents[k].classList.toggle("cs-active", k === current));
    ["sum", "mean"].forEach((k) => bModes[k].classList.toggle("cs-active", k === mode));
    sN.value = n; vN.textContent = n;
    draw();
  }

  function addSamples(k) {
    const p = PARENTS[current];
    for (let j = 0; j < k; j++) {
      const s = sampleSum(p, n);
      total++; sum1 += s; sum2 += s * s;
      const i = Math.floor((s - bins.x0) / bins.width);
      if (i >= 0 && i < bins.count) counts[i]++;
    }
  }

  function draw() {
    const p = PARENTS[current], m = n * p.mean, sd = Math.sqrt(n * p.variance), scale = mode === "mean" ? 1 / n : 1;
    const xLo = bins.x0, xHi = bins.x0 + bins.count * bins.width, X = (v) => PL + (v - xLo) / (xHi - xLo) * (PR - PL);
    let top = normalPdf(m, m, sd);
    if (total) for (let i = 0; i < bins.count; i++) top = Math.max(top, counts[i] / (total * bins.width));
    top *= 1.12;
    const Y = (d) => PB - d / top * (PB - PT);
    const gap = bins.count > 40 ? 0 : 1;
    for (let i = 0; i < bins.count; i++) {
      const d = total ? counts[i] / (total * bins.width) : 0, x = X(xLo + i * bins.width), w = (PR - PL) / bins.count;
      bars[i].setAttribute("x", (x + gap).toFixed(1)); bars[i].setAttribute("width", Math.max(1, w - 2 * gap).toFixed(1));
      bars[i].setAttribute("y", Y(d).toFixed(1)); bars[i].setAttribute("height", (PB - Y(d)).toFixed(1));
    }
    let dc = "";
    for (let i = 0; i <= 240; i++) {
      const v = xLo + (xHi - xLo) * i / 240;
      dc += (i ? "L" : "M") + X(v).toFixed(1) + "," + Y(normalPdf(v, m, sd)).toFixed(1);
    }
    curve.setAttribute("d", dc);
    meanLine.setAttribute("x1", X(m)); meanLine.setAttribute("x2", X(m));
    meanLab.setAttribute("x", X(m) + 8); meanLab.textContent = mode === "mean" ? "μ" : "Nμ";
    const span = (xHi - xLo) * scale, dec = span >= 20 ? 0 : span >= 2 ? 1 : 2;
    ticks.forEach((t, i) => {
      const v = xLo + (xHi - xLo) * i / (ticks.length - 1);
      t.mark.setAttribute("x1", X(v)); t.mark.setAttribute("x2", X(v));
      t.text.setAttribute("x", Math.max(PL + 14, Math.min(PR - 14, X(v)))); t.text.textContent = (v * scale).toFixed(dec);
    });
    xLab.textContent = mode === "mean" ? `mean of ${n} draw${n > 1 ? "s" : ""} →` : `sum of ${n} draw${n > 1 ? "s" : ""} →`;
    legend.textContent = mode === "mean" ? "Gaussian N(μ, σ²/N)" : "Gaussian N(Nμ, Nσ²)";

    // readout: sample statistics against the prediction, in the units of the chosen mode
    const k1 = scale, k2 = scale * scale, mean = total ? sum1 / total : 0, vari = total > 1 ? (sum2 / total - mean * mean) : 0;
    const dist = gaussianDistance(counts, total, bins, m, sd);
    let verdict;
    if (total < 2000) verdict = "Collecting samples…";
    else if (n === 1) verdict = "N = 1: this is the parent distribution itself.";
    else if (dist > 0.1) verdict = "Not Gaussian yet: the shape of the parent still shows.";
    else if (dist > 0.03) verdict = "Close to the Gaussian; the tails and the skew still differ.";
    else verdict = "Indistinguishable from the Gaussian at this resolution.";
    status.innerHTML = `${total.toLocaleString("en-US")} samples of the ${mode} of N = ${n} draws from ${p.label}<br>` +
      `mean ${fmt(mean * k1)} (predicted ${fmt(m * k1)}) &nbsp; variance ${fmt(vari * k2)} (predicted ${fmt(sd * sd * k2)})` +
      ` &nbsp; distance from the Gaussian ${total >= 2000 ? dist.toFixed(2) : "…"}<br>${verdict}`;
  }

  // run only while on screen: a page can hold several widgets, and a deck keeps hidden slides in the DOM
  let visible = true, raf = 0, alive = true;
  const io = typeof IntersectionObserver !== "undefined"
    ? new IntersectionObserver((entries) => { visible = entries[entries.length - 1].isIntersecting; }) : null;
  if (io) io.observe(root);
  function tick() {
    if (!alive) return;
    if (running && visible && total < CAP) {
      // start slowly so the histogram is seen to build up, then speed up; at most about 20,000 parent draws per frame
      const batch = Math.min(CAP - total, Math.max(5, Math.floor(20000 / n)), Math.ceil(total * 0.08) + 5);
      addSamples(batch);
      draw();
    }
    raf = requestAnimationFrame(tick);
  }

  const html0 = typeof document !== "undefined" ? document.documentElement : null;
  const syncDark = () => {
    const dark = !!html0 && html0.classList.contains("dark");
    if (dark !== root.classList.contains("cs-dark")) root.classList.toggle("cs-dark", dark);
  };
  const obs = html0 && typeof MutationObserver !== "undefined" ? new MutationObserver(syncDark) : null;
  if (obs) obs.observe(html0, { attributes: true, attributeFilter: ["class"] });

  syncDark();
  restart();
  raf = requestAnimationFrame(tick);
  return () => { alive = false; cancelAnimationFrame(raf); if (obs) obs.disconnect(); if (io) io.disconnect(); };
}

export default { render };
export { PARENTS, sampleSum, makeBins, gaussianDistance, erf, normalCdf, normalPdf };
