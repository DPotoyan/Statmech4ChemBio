// Microstates and macrostates, live: N atoms placed at random in a box, counted in the left half.
//
// Each snapshot is one microstate: every atom independently lands anywhere in the box, so it is on the left with
// probability 1/2. The macrostate is the number n of atoms on the left. Left: the latest snapshot (teal atoms on the
// left, orange on the right). Right: the histogram of the fraction n/N over all snapshots so far, against the
// prediction from counting, P(n) = W(N, n) / 2^N with W(N, n) = N! / (n! (N - n)!) (red). The x axis is the fraction
// n/N, so changing N shows the peak sharpen as 1 / (2 sqrt(N)).
// The readout compares the sample mean and spread of n/N with 1/2 and 1 / (2 sqrt(N)), and counts how often all the
// atoms were on the left against P = 2^-N.
//
// anywidget shape, export default { render({ model, el }) }, reading only model.get. No dependencies.
// Model keys, optional: fontSize (CSS size), N (4, 10, 100 or 1000, default 10), status and note (false hides the
// readout or the description).

const TEAL = "#107895", CARDINAL = "#C8102E", ORANGE = "#e07b00";
const SVGNS = "http://www.w3.org/2000/svg";
const SIZES = [4, 10, 100, 1000], CAP = 400000, MAXBINS = 101;

const LG = [0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313, -176.61502916214059,
  12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7];
function lnGamma(x) {
  if (x < 0.5) return Math.log(Math.PI / Math.sin(Math.PI * x)) - lnGamma(1 - x);
  x -= 1;
  let a = LG[0];
  const t = x + 7.5;
  for (let i = 1; i < 9; i++) a += LG[i] / (x + i);
  return 0.5 * Math.log(2 * Math.PI) + (x + 0.5) * Math.log(t) - t + Math.log(a);
}
// probability of n atoms on the left out of N: W(N, n) / 2^N, computed in logs so N = 1000 does not overflow
const binomialP = (N, n) => Math.exp(lnGamma(N + 1) - lnGamma(n + 1) - lnGamma(N - n + 1) - N * Math.LN2);

// bins over n = 0..N: one per value of n while there are few, merged in equal groups when there are many
function makeBins(N) {
  const k = Math.ceil((N + 1) / MAXBINS), count = Math.ceil((N + 1) / k), pred = new Float64Array(count);
  for (let n = 0; n <= N; n++) pred[Math.floor(n / k)] += binomialP(N, n);
  return { k, count, pred };
}

// number of atoms on the left in one snapshot
function countLeft(N, rand = Math.random) {
  let n = 0;
  for (let i = 0; i < N; i++) if (rand() < 0.5) n++;
  return n;
}

const log10Pow2 = (N) => N * Math.LOG10E * Math.LN2;
const fmtPow2 = (N) => {                                             // 2^-N, also when it underflows a double
  const l = -log10Pow2(N), e = Math.floor(l), m = 10 ** (l - e);
  return N <= 9 ? (2 ** -N).toPrecision(2) : `${m.toFixed(1)}×10<sup>${e}</sup>`;
};

const W = 1000, H = 360, BX0 = 16, BX1 = 340, BY0 = 22, BY1 = 314, PL = 395, PR = 985, PT = 22, PB = 314;

const CSS = `
.gh-root { --gh-fg: #212529; --gh-muted: #6c757d; --gh-border: #ced4da; --gh-btn: #f8f9fa; --gh-card: #ffffff;
  --gh-teal: ${TEAL}; --gh-orange: ${ORANGE}; --gh-red: ${CARDINAL}; --gh-on: #e7f1f4; --gh-box: #f8f9fa;
  color: var(--gh-fg); background: var(--gh-card); border: 1px solid var(--gh-border); border-radius: 10px;
  padding: 0.7em 1em; text-align: left; line-height: 1.4; letter-spacing: normal; font-family: inherit;
  box-sizing: border-box; max-width: 100%; margin: 0.6em 0 1.2em; }
.gh-root.gh-dark { --gh-fg: #e9ecef; --gh-muted: #adb5bd; --gh-border: #495057; --gh-btn: #2b3035; --gh-card: #1e2125;
  --gh-teal: #45a9c6; --gh-orange: #f59f3a; --gh-red: #f05d6f; --gh-on: #1f3a44; --gh-box: #25292e; }
.gh-controls { display: flex; flex-wrap: wrap; align-items: center; gap: 0.4em 1.2em; margin: 0 0 0.4em; }
.gh-btns { display: flex; flex-wrap: wrap; align-items: center; gap: 0.35em; }
.gh-btn { font: inherit; color: var(--gh-fg); background: var(--gh-btn); border: 1px solid var(--gh-border);
  border-radius: 999px; padding: 0.12em 0.75em; cursor: pointer; line-height: 1.5; margin: 0; }
.gh-btn:hover { border-color: ${TEAL}; }
.gh-btn.gh-active { border-color: var(--gh-teal); background: var(--gh-on); font-weight: 600; }
.gh-plot { display: block; width: 100%; height: auto; }
.gh-plot text { font-family: inherit; fill: var(--gh-fg); }
.gh-status { font-weight: 600; margin: 0.2em 0 0; min-height: 4.2em; font-variant-numeric: tabular-nums; }
.gh-note { color: var(--gh-muted); }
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
  const root = html("div", "gh-root", el);
  root.setAttribute("data-prevent-swipe", "");
  root.style.fontSize = get("fontSize", "15px");

  let N = SIZES.includes(+get("N", 10)) ? +get("N", 10) : 10;
  let running = true;

  // controls
  const controls = html("div", "gh-controls", root);
  const button = (parent, text, fn) => {
    const b = html("button", "gh-btn", parent, text); b.type = "button";
    b.addEventListener("click", () => { b.blur(); fn(); });
    return b;
  };
  const gN = html("div", "gh-btns", controls), bN = {};
  html("span", null, gN, "atoms, N");
  SIZES.forEach((s) => { bN[s] = button(gN, String(s), () => { N = s; restart(); }); });
  const gRun = html("div", "gh-btns", controls);
  button(gRun, "restart", () => restart());
  const bRun = button(gRun, "pause", () => { running = !running; bRun.textContent = running ? "pause" : "run"; bRun.classList.toggle("gh-active", !running); });

  // plot: the box on the left, the histogram on the right
  const plot = svg("svg", { viewBox: `0 0 ${W} ${H}`, class: "gh-plot", role: "img",
    "aria-label": "a box of randomly placed atoms and the histogram of the fraction on the left with the binomial prediction" }, root);
  svg("rect", { x: BX0, y: BY0, width: BX1 - BX0, height: BY1 - BY0, rx: 6, fill: "var(--gh-box)", stroke: "var(--gh-muted)", "stroke-width": 1.5 }, plot);
  svg("line", { x1: (BX0 + BX1) / 2, x2: (BX0 + BX1) / 2, y1: BY0, y2: BY1, stroke: "var(--gh-muted)", "stroke-width": 1.5, "stroke-dasharray": "6 5" }, plot);
  const gDots = svg("g", {}, plot);
  const boxLab = svg("text", { x: (BX0 + BX1) / 2, y: H - 14, "font-size": 20, "text-anchor": "middle", "font-weight": 600 }, plot);

  svg("line", { x1: PL, x2: PR, y1: PB, y2: PB, stroke: "var(--gh-muted)" }, plot);
  const gBars = svg("g", {}, plot);
  const curve = svg("path", { fill: "none", stroke: "var(--gh-red)", "stroke-width": 3, "stroke-linejoin": "round" }, plot);
  const gMarks = svg("g", {}, plot);
  [0, 0.25, 0.5, 0.75, 1].forEach((v) => {
    const x = PL + v * (PR - PL);
    svg("line", { x1: x, x2: x, y1: PB, y2: PB + 6, stroke: "var(--gh-muted)" }, plot);
    svg("text", { x: Math.max(PL + 8, Math.min(PR - 8, x)), y: PB + 26, "font-size": 19, "text-anchor": "middle",
      style: "fill: var(--gh-muted)" }, plot).textContent = v;
  });
  svg("text", { x: PR, y: H - 4, "font-size": 19, "text-anchor": "end", style: "fill: var(--gh-muted)" }, plot).textContent = "fraction on the left, n/N →";
  const legend = svg("text", { x: PL + 6, y: PT + 8, "font-size": 19, style: "fill: var(--gh-red)", "font-weight": 600 }, plot);
  legend.textContent = "counting: W(N, n) / 2ᴺ";
  const legend2 = svg("text", { x: PL + 6, y: PT + 34, "font-size": 19, style: "fill: var(--gh-teal)", "font-weight": 600 }, plot);
  legend2.textContent = "snapshots";

  const status = html("div", "gh-status", root);
  if (get("status", true) === false) status.style.display = "none";
  const note = html("div", "gh-note", root);
  if (get("note", true) === false) note.style.display = "none";
  note.innerHTML = "Every snapshot is one <b>microstate</b>: each atom is on the left with probability 1/2. The number on the left, n, " +
    "is the <b>macrostate</b>. Bars: how often each n has been seen. Red: the prediction from counting microstates. " +
    "Switch N and watch the peak narrow around the even split.";

  let bins, counts, bars = [], total = 0, sum1 = 0, sum2 = 0, allLeft = 0, frame = 0;
  let dots = [];

  function newDots() {
    while (gDots.firstChild) gDots.removeChild(gDots.firstChild);
    const r = Math.max(2.2, Math.min(11, 70 / Math.sqrt(N)));
    dots = [];
    for (let i = 0; i < N; i++) dots.push(svg("circle", { r: r.toFixed(1) }, gDots));
  }

  function showSnapshot() {
    const pad = Math.max(2.2, Math.min(11, 70 / Math.sqrt(N))) + 2, mid = (BX0 + BX1) / 2;
    let n = 0;
    for (const d of dots) {
      const x = BX0 + pad + Math.random() * (BX1 - BX0 - 2 * pad), y = BY0 + pad + Math.random() * (BY1 - BY0 - 2 * pad);
      const left = x < mid;
      if (left) n++;
      d.setAttribute("cx", x.toFixed(1)); d.setAttribute("cy", y.toFixed(1));
      d.setAttribute("fill", left ? "var(--gh-teal)" : "var(--gh-orange)");
    }
    boxLab.textContent = `n = ${n} left, ${N - n} right`;
    return n;
  }

  function record(n) {
    const f = n / N;
    total++; sum1 += f; sum2 += f * f;
    if (n === N) allLeft++;
    counts[Math.floor(n / bins.k)]++;
  }

  function restart() {
    bins = makeBins(N);
    counts = new Float64Array(bins.count);
    total = 0; sum1 = 0; sum2 = 0; allLeft = 0; frame = 0;
    while (gBars.firstChild) gBars.removeChild(gBars.firstChild);
    while (gMarks.firstChild) gMarks.removeChild(gMarks.firstChild);
    bars = [];
    for (let i = 0; i < bins.count; i++) bars.push(svg("rect", { fill: "var(--gh-teal)", "fill-opacity": 0.55 }, gBars));
    SIZES.forEach((s) => bN[s].classList.toggle("gh-active", s === N));
    newDots();
    record(showSnapshot());
    draw();
  }

  function draw() {
    const w = (PR - PL) / bins.count, X = (i) => PL + i * w;
    let top = 0;
    for (let i = 0; i < bins.count; i++) top = Math.max(top, bins.pred[i], total ? counts[i] / total : 0);
    top *= 1.15;
    const Y = (p) => PB - p / top * (PB - PT - 40);
    const gap = bins.count > 40 ? 0 : Math.min(6, w * 0.15);
    for (let i = 0; i < bins.count; i++) {
      const p = total ? counts[i] / total : 0;
      bars[i].setAttribute("x", (X(i) + gap).toFixed(1)); bars[i].setAttribute("width", Math.max(1, w - 2 * gap).toFixed(1));
      bars[i].setAttribute("y", Y(p).toFixed(1)); bars[i].setAttribute("height", (PB - Y(p)).toFixed(1));
    }
    let d = "";
    for (let i = 0; i < bins.count; i++) d += (i ? "L" : "M") + (X(i) + w / 2).toFixed(1) + "," + Y(bins.pred[i]).toFixed(1);
    curve.setAttribute("d", d);
    if (bins.count <= 20 && !gMarks.firstChild) {
      for (let i = 0; i < bins.count; i++) svg("circle", { r: 5, fill: "var(--gh-red)" }, gMarks);
    }
    Array.from(gMarks.children).forEach((c, i) => { c.setAttribute("cx", (X(i) + w / 2).toFixed(1)); c.setAttribute("cy", Y(bins.pred[i]).toFixed(1)); });

    const mean = total ? sum1 / total : 0, sd = total > 1 ? Math.sqrt(Math.max(0, sum2 / total - mean * mean)) : 0;
    const pAll = fmtPow2(N), wait = N <= 30 ? Math.round(2 ** N).toLocaleString("en-US") : `10<sup>${Math.round(log10Pow2(N))}</sup>`;
    status.innerHTML = `${total.toLocaleString("en-US")} snapshots of N = ${N} atoms<br>` +
      `fraction on the left: mean ${mean.toFixed(3)} (predicted 0.500) &nbsp; spread ${sd.toFixed(3)} (predicted 1/(2√N) = ${(0.5 / Math.sqrt(N)).toFixed(3)})<br>` +
      `all ${N} on the left: seen ${allLeft.toLocaleString("en-US")} times; P = 2<sup>−N</sup> = ${pAll}, about once in ${wait} snapshots`;
  }

  // run only while on screen: a page can hold several widgets, and a deck keeps hidden slides in the DOM
  let visible = true, raf = 0, alive = true;
  const io = typeof IntersectionObserver !== "undefined"
    ? new IntersectionObserver((entries) => { visible = entries[entries.length - 1].isIntersecting; }) : null;
  if (io) io.observe(root);
  function tick() {
    if (!alive) return;
    if (running && visible) {
      frame++;
      // the box shows a new snapshot a few times a second, also once the histogram is full; between them the
      // histogram fills from unseen snapshots, slowly at first so it is seen to build up, then faster
      // (at most about 200,000 atoms placed per frame)
      if (frame % 8 === 0) { const n = showSnapshot(); if (total < CAP) record(n); }
      if (total < CAP) {
        const batch = Math.min(CAP - total, Math.max(1, Math.floor(200000 / N)), Math.ceil(total * 0.02) + 1);
        for (let j = 0; j < batch; j++) record(countLeft(N));
      }
      draw();
    }
    raf = requestAnimationFrame(tick);
  }

  const html0 = typeof document !== "undefined" ? document.documentElement : null;
  const syncDark = () => {
    const dark = !!html0 && html0.classList.contains("dark");
    if (dark !== root.classList.contains("gh-dark")) root.classList.toggle("gh-dark", dark);
  };
  const obs = html0 && typeof MutationObserver !== "undefined" ? new MutationObserver(syncDark) : null;
  if (obs) obs.observe(html0, { attributes: true, attributeFilter: ["class"] });

  syncDark();
  restart();
  raf = requestAnimationFrame(tick);
  return () => { alive = false; cancelAnimationFrame(raf); if (obs) obs.disconnect(); if (io) io.disconnect(); };
}

export default { render };
export { lnGamma, binomialP, makeBins, countLeft };
