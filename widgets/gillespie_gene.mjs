// Noise in gene expression: the Gillespie algorithm for a gene, running live in the browser.
//
// Two-stage model, time in units of the protein lifetime (g_p = 1):
//   gene -> mRNA     at the rate k_m            mRNA -> nothing      at the rate g_m = 20 for each mRNA
//   mRNA -> protein  at the rate k_p per mRNA   protein -> nothing   at the rate 1 for each protein
// Each mRNA makes b = k_p / g_m proteins on average, a burst. The mean protein number is (k_m / g_p) b.
// The two sliders set the mean and the burst size independently: k_p = b g_m and k_m = mean / b.
// With b = 0 the protein is made one molecule at a time at the rate `mean`, a plain birth and death process.
//
// The simulation is exact: the waiting time to the next event is exponential with the total rate, and the event
// is chosen in proportion to its rate. Left: the protein number in time, with a tick for each new mRNA.
// Right: the fraction of time spent at each protein number, with the Poisson distribution of the same mean and,
// for b > 0, the negative binomial distribution that holds when the mRNA is short-lived.
//
// anywidget shape, export default { render({ model, el }) }, reading only model.get. No dependencies.
// Model keys, optional: fontSize (CSS size), mean (default 50), burst (default 10), status and note (false hides them).

const TEAL = "#107895", CARDINAL = "#C8102E";
const SVGNS = "http://www.w3.org/2000/svg";
const G_M = 20;                                   // mRNA degradation rate, in units of the protein loss rate
const B_VALUES = [0, 1, 2, 5, 10, 20, 50];
const HMAX = 2000;                                // largest protein number kept in the histogram

function createGene(mean, burst, rand = Math.random) {
  const km = burst > 0 ? mean / burst : 0, kp = burst * G_M;
  const st = { t: 0, n: Math.round(mean), m: 0, sumT: 0, sumN: 0, sumN2: 0, hist: new Float64Array(HMAX + 1), births: [] };
  const dwell = (dt) => {
    st.sumT += dt; st.sumN += st.n * dt; st.sumN2 += st.n * st.n * dt;
    st.hist[Math.min(st.n, HMAX)] += dt;
  };
  // advance to the time tEnd. Stopping at tEnd and drawing a new waiting time is exact, because
  // exponential waiting times have no memory.
  st.advance = (tEnd) => {
    for (;;) {
      const aMake = burst > 0 ? km : mean;                    // a new mRNA, or a new protein if there are no bursts
      const aDeg = burst > 0 ? G_M * st.m : 0, aTrans = burst > 0 ? kp * st.m : 0, aLoss = st.n;
      const a0 = aMake + aDeg + aTrans + aLoss;
      const tau = -Math.log(1 - rand()) / a0;
      if (st.t + tau > tEnd) { dwell(tEnd - st.t); st.t = tEnd; return; }
      dwell(tau); st.t += tau;
      let u = rand() * a0;
      if (u < aMake) { if (burst > 0) { st.m++; st.births.push(st.t); } else st.n++; }
      else if ((u -= aMake) < aDeg) st.m--;
      else if ((u -= aDeg) < aTrans) st.n++;
      else st.n--;
    }
  };
  st.stats = () => {
    const mu = st.sumT > 0 ? st.sumN / st.sumT : st.n;
    const v = st.sumT > 0 ? st.sumN2 / st.sumT - mu * mu : 0;
    return { mean: mu, fano: mu > 0 ? v / mu : 0 };
  };
  return st;
}

function lgamma(x) {                               // Lanczos approximation
  const c = [76.18009172947146, -86.50532032941677, 24.01409824083091, -1.231739572450155, 0.1208650973866179e-2, -0.5395239384953e-5];
  let y = x, t = x + 5.5, s = 1.000000000190015;
  t -= (x + 0.5) * Math.log(t);
  for (let j = 0; j < 6; j++) s += c[j] / ++y;
  return -t + Math.log(2.5066282746310005 * s / x);
}
const poissonPmf = (n, mean) => Math.exp(n * Math.log(mean) - mean - lgamma(n + 1));
// negative binomial with the mean r b: the number of proteins when bursts of geometric size arrive at random
const negBinPmf = (n, r, b) => Math.exp(lgamma(n + r) - lgamma(r) - lgamma(n + 1) - r * Math.log(1 + b) + n * Math.log(b / (1 + b)));
const fanoTheory = (b) => 1 + b / (1 + 1 / G_M);

const T_WIN = 12, DT_S = 0.01, NS = Math.round(T_WIN / DT_S);
const W = 820, H = 340, TOP = 14, BASE = 284, XL = 54, XR = 556, HL = 590, HR = 806;

const CSS = `
.gg-root { --gg-fg: #212529; --gg-muted: #6c757d; --gg-border: #ced4da; --gg-btn: #f8f9fa; --gg-card: #ffffff;
  --gg-teal: ${TEAL}; --gg-red: ${CARDINAL}; --gg-on: #e7f1f4; --gg-grid: #e9ecef;
  color: var(--gg-fg); background: var(--gg-card); border: 1px solid var(--gg-border); border-radius: 10px;
  padding: 0.7em 1em; text-align: left; line-height: 1.4; letter-spacing: normal; font-family: inherit;
  box-sizing: border-box; max-width: 100%; margin: 0.6em 0 1.2em; }
.gg-root.gg-dark { --gg-fg: #e9ecef; --gg-muted: #adb5bd; --gg-border: #495057; --gg-btn: #2b3035; --gg-card: #1e2125;
  --gg-teal: #45a9c6; --gg-red: #f05d6f; --gg-on: #1f3a44; --gg-grid: #343a40; }
.gg-controls { display: flex; flex-wrap: wrap; align-items: center; gap: 0.4em 1.2em; margin: 0 0 0.4em; }
.gg-btns { display: flex; flex-wrap: wrap; gap: 0.35em; }
.gg-btn { font: inherit; color: var(--gg-fg); background: var(--gg-btn); border: 1px solid var(--gg-border);
  border-radius: 999px; padding: 0.12em 0.75em; cursor: pointer; line-height: 1.5; margin: 0; }
.gg-btn:hover { border-color: ${TEAL}; }
.gg-btn.gg-active { border-color: var(--gg-teal); background: var(--gg-on); font-weight: 600; }
.gg-slider { display: flex; align-items: center; gap: 0.5em; }
.gg-slider input { width: 7em; accent-color: ${TEAL}; }
.gg-val { font-variant-numeric: tabular-nums; min-width: 2.2em; color: var(--gg-muted); }
.gg-legend { display: flex; flex-wrap: wrap; gap: 0 1.4em; font-size: 0.85em; font-weight: 600; }
.gg-key-n { color: var(--gg-teal); }
.gg-key-m { color: var(--gg-red); }
.gg-key-p { color: var(--gg-muted); }
.gg-plot { display: block; width: 100%; height: auto; }
.gg-plot text { font-family: inherit; fill: var(--gg-fg); }
.gg-status { font-weight: 600; margin: 0.3em 0 0; min-height: 2.8em; font-variant-numeric: tabular-nums; }
.gg-note { color: var(--gg-muted); }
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

// the top of the axis and its tick step, for copy numbers up to about `raw`
function niceAxis(raw) {
  for (const step of [1, 2, 5, 10, 20, 25, 50, 100, 200, 250, 500]) {
    if (raw / step <= 6) return { top: Math.ceil(raw / step) * step, step };
  }
  return { top: Math.ceil(raw / 500) * 500, step: 500 };
}

let uid = 0;

function render({ model, el }) {
  const get = (k, d) => { try { const v = model.get(k); return v === undefined || v === null ? d : v; } catch (e) { return d; } };

  const style = html("style", null, el); style.textContent = CSS;
  const root = html("div", "gg-root", el);
  root.setAttribute("data-prevent-swipe", "");
  root.style.fontSize = get("fontSize", "15px");

  const clamp = (v, lo, hi, d) => (Number.isFinite(+v) ? Math.max(lo, Math.min(hi, +v)) : d);
  let mean = Math.round(clamp(get("mean", 50), 10, 200, 50) / 10) * 10;
  let bIdx = B_VALUES.indexOf(+get("burst", 10)); if (bIdx < 0) bIdx = 4;
  let gene = null, axis = null, buf = [], scaleP = 1, speed = 1, running = true;

  const controls = html("div", "gg-controls", root);
  const slider = (label, min, max, step, value) => {
    const box = html("label", "gg-slider", controls);
    html("span", null, box, label);
    const s = html("input", null, box); s.type = "range"; s.min = min; s.max = max; s.step = step; s.value = value;
    const v = html("span", "gg-val", box);
    s.addEventListener("change", () => s.blur());
    return [s, v];
  };
  const [sM, vM] = slider("mean number", 10, 200, 10, mean);
  const [sB, vB] = slider("burst size b", 0, B_VALUES.length - 1, 1, bIdx);
  const btns = html("div", "gg-btns", controls);
  const button = (text, fn) => {
    const b = html("button", "gg-btn", btns, text); b.type = "button";
    b.addEventListener("click", () => { b.blur(); fn(); });
    return b;
  };
  const bFast = button("fast", () => { speed = speed === 1 ? 10 : 1; bFast.classList.toggle("gg-active", speed > 1); });
  const bRun = button("pause", () => { running = !running; bRun.textContent = running ? "pause" : "run"; bRun.classList.toggle("gg-active", !running); });
  button("restart", () => restart());

  const legend = html("div", "gg-legend", root);
  html("span", "gg-key-n", legend).textContent = "protein number";
  const keyM = html("span", "gg-key-m", legend); keyM.textContent = "| a new mRNA";
  const keyNB = html("span", "gg-key-n", legend); keyNB.textContent = "teal line: negative binomial";
  html("span", "gg-key-p", legend).textContent = "gray line: Poisson";

  const plot = svg("svg", { viewBox: `0 0 ${W} ${H}`, class: "gg-plot", role: "img",
    "aria-label": "protein number against time, and the histogram of the protein number" }, root);
  const lab = (x, y, s, o = {}) => { const t = svg("text", Object.assign({ x, y, "font-size": 15 }, o), plot); t.textContent = s; return t; };
  const muted = "fill: var(--gg-muted)";
  const clipId = `gg-clip-${uid++}`, clipH = `gg-clip-${uid++}`;
  const defs = svg("defs", {}, plot);
  svg("rect", { x: XL, y: TOP, width: XR - XL, height: BASE - TOP }, svg("clipPath", { id: clipId }, defs));
  svg("rect", { x: HL, y: TOP, width: HR - HL, height: BASE - TOP }, svg("clipPath", { id: clipH }, defs));
  const gridG = svg("g", {}, plot);
  const g = svg("g", { "clip-path": `url(#${clipId})` }, plot);
  const pM = svg("path", { fill: "none", stroke: "var(--gg-red)", "stroke-width": 2 }, g);
  const pN = svg("path", { fill: "none", stroke: "var(--gg-teal)", "stroke-width": 1.6, "stroke-linejoin": "round" }, g);
  const gh = svg("g", { "clip-path": `url(#${clipH})` }, plot);
  const pH = svg("path", { fill: "var(--gg-teal)", "fill-opacity": 0.4, stroke: "none" }, gh);
  const pNB = svg("path", { fill: "none", stroke: "var(--gg-teal)", "stroke-width": 2 }, gh);
  const pP = svg("path", { fill: "none", stroke: "var(--gg-muted)", "stroke-width": 2 }, gh);
  svg("line", { x1: XL, x2: XR, y1: BASE, y2: BASE, stroke: "var(--gg-muted)" }, plot);
  svg("line", { x1: XL, x2: XL, y1: TOP, y2: BASE, stroke: "var(--gg-muted)" }, plot);
  svg("line", { x1: HL, x2: HR, y1: BASE, y2: BASE, stroke: "var(--gg-muted)" }, plot);
  svg("line", { x1: HL, x2: HL, y1: TOP, y2: BASE, stroke: "var(--gg-muted)" }, plot);
  lab((XL + XR) / 2, BASE + 44, "time, in protein lifetimes", { "text-anchor": "middle", style: muted });
  lab((HL + HR) / 2, BASE + 44, "fraction of time", { "text-anchor": "middle", style: muted });
  const yTicks = svg("g", {}, plot);
  const tTicks = [];
  for (let i = 0; i < 8; i++) {
    tTicks.push([svg("line", { y1: BASE, y2: BASE + 5, stroke: "var(--gg-muted)" }, plot), lab(0, BASE + 22, "", { "text-anchor": "middle", style: muted })]);
  }

  const status = html("div", "gg-status", root);
  if (get("status", true) === false) status.style.display = "none";
  const note = html("div", "gg-note", root);
  if (get("note", true) === false) note.style.display = "none";
  note.innerHTML = "The Gillespie algorithm for one gene. Time is counted in protein lifetimes, and an mRNA lives for 1/20 of a " +
    "protein lifetime. Each mRNA makes b proteins on average, and the number of mRNAs made is chosen to keep the mean. " +
    "With b = 0 the protein is made one molecule at a time. Right: the fraction of time spent at each protein number " +
    "(filled), the negative binomial distribution (teal line) and the Poisson distribution of the same mean (gray line).";

  const NY = (n) => BASE - n / axis.top * (BASE - TOP);

  function restart() {
    const b = B_VALUES[bIdx];
    gene = createGene(mean, b);
    buf = [gene.n];
    axis = niceAxis(mean + 4 * Math.sqrt(mean * fanoTheory(b)));
    vM.textContent = String(mean); vB.textContent = String(b);
    keyM.style.display = keyNB.style.display = b > 0 ? "" : "none";

    while (yTicks.firstChild) yTicks.removeChild(yTicks.firstChild);
    while (gridG.firstChild) gridG.removeChild(gridG.firstChild);
    for (let v = 0; v <= axis.top + 1e-9; v += axis.step) {
      svg("line", { x1: XL - 5, x2: XL, y1: NY(v), y2: NY(v), stroke: "var(--gg-muted)" }, yTicks);
      const t = svg("text", { x: XL - 8, y: NY(v) + 5, "font-size": 15, "text-anchor": "end", style: muted }, yTicks); t.textContent = String(v);
      if (v > 0) {
        svg("line", { x1: XL, x2: XR, y1: NY(v), y2: NY(v), stroke: "var(--gg-grid)" }, gridG);
        svg("line", { x1: HL, x2: HR, y1: NY(v), y2: NY(v), stroke: "var(--gg-grid)" }, gridG);
      }
    }
    // theory curves, on a common horizontal scale
    let peak = 0, dP = "", dNB = "";
    const nTop = Math.min(HMAX, Math.ceil(axis.top));
    const pois = [], nb = [];
    for (let n = 0; n <= nTop; n++) {
      pois.push(poissonPmf(n, mean)); if (pois[n] > peak) peak = pois[n];
      if (b > 0) { nb.push(negBinPmf(n, mean / b, b)); if (nb[n] > peak) peak = nb[n]; }
    }
    scaleP = (HR - HL - 6) / (1.08 * peak);
    for (let n = 0; n <= nTop; n++) {
      dP += (n ? "L" : "M") + (HL + scaleP * pois[n]).toFixed(1) + "," + NY(n).toFixed(1);
      if (b > 0) dNB += (n ? "L" : "M") + (HL + scaleP * nb[n]).toFixed(1) + "," + NY(n).toFixed(1);
    }
    pP.setAttribute("d", dP); pNB.setAttribute("d", dNB);
    draw();
  }

  function draw() {
    const t1 = Math.max(gene.t, T_WIN), t0 = t1 - T_WIN;
    const TX = (t) => XL + (t - t0) / T_WIN * (XR - XL);
    // the protein number, sampled every DT_S
    const tFirst = gene.t - (buf.length - 1) * DT_S;
    let d = "";
    for (let i = 0; i < buf.length; i++) {
      const x = TX(tFirst + i * DT_S).toFixed(1), y = NY(buf[i]).toFixed(1);
      d += i ? `H${x}V${y}` : `M${x},${y}`;
    }
    pN.setAttribute("d", d);
    // the times at which an mRNA was made
    while (gene.births.length && gene.births[0] < t0) gene.births.shift();
    let dm = "";
    for (const tb of gene.births) dm += `M${TX(tb).toFixed(1)},${BASE}v-13`;
    pM.setAttribute("d", dm);
    // time ticks, every two lifetimes, moving with the trace
    const first = Math.ceil(t0 / 2 - 1e-9) * 2;
    tTicks.forEach(([ln, tx], i) => {
      const tt = first + 2 * i, on = tt <= t1 + 1e-9;
      ln.setAttribute("visibility", on ? "visible" : "hidden"); tx.setAttribute("visibility", on ? "visible" : "hidden");
      if (on) { const x = TX(tt).toFixed(1); ln.setAttribute("x1", x); ln.setAttribute("x2", x); tx.setAttribute("x", x); tx.textContent = String(tt); }
    });
    // histogram of the time spent at each number
    let dh = `M${HL},${NY(-0.5).toFixed(1)}`;
    const nTop = Math.min(HMAX, Math.ceil(axis.top));
    if (gene.sumT > 0) {
      for (let n = 0; n <= nTop; n++) {
        const x = (HL + scaleP * gene.hist[n] / gene.sumT).toFixed(1);
        dh += `H${x}V${NY(n + 0.5).toFixed(1)}`;
      }
    }
    pH.setAttribute("d", dh + `H${HL}Z`);

    const b = B_VALUES[bIdx], s = gene.stats();
    const verdict = b === 0
      ? "No bursts: each protein is made on its own, and the histogram follows the Poisson distribution."
      : `Bursts of ${b}, ${(mean / b).toFixed(mean / b < 10 ? 1 : 0)} in one protein lifetime. The spread is ${Math.sqrt(fanoTheory(b)).toFixed(1)} times that of a Poisson distribution.`;
    status.innerHTML = `t = ${gene.t.toFixed(0)} &nbsp; mean = ${s.mean.toFixed(1)} &nbsp; variance / mean = ${s.fano.toFixed(2)}` +
      ` &nbsp; (theory ${fanoTheory(b).toFixed(2)}, Poisson 1)<br>${verdict}`;
  }

  function advance() {
    const nSub = Math.round(3 * speed);
    for (let k = 0; k < nSub; k++) {
      gene.advance(gene.t + DT_S);
      buf.push(gene.n);
    }
    if (buf.length > NS + 1) buf.splice(0, buf.length - NS - 1);
  }

  sM.addEventListener("input", () => { mean = +sM.value; restart(); });
  sB.addEventListener("input", () => { bIdx = +sB.value; restart(); });

  // run only while on screen: a page can hold several widgets, and a deck keeps hidden slides in the DOM
  let visible = true, raf = 0, alive = true;
  const io = typeof IntersectionObserver !== "undefined"
    ? new IntersectionObserver((entries) => { visible = entries[entries.length - 1].isIntersecting; }) : null;
  if (io) io.observe(root);
  function tick() {
    if (!alive) return;
    if (running && visible) { advance(); draw(); }
    raf = requestAnimationFrame(tick);
  }

  const html0 = typeof document !== "undefined" ? document.documentElement : null;
  const syncDark = () => {
    const dark = !!html0 && html0.classList.contains("dark");
    if (dark !== root.classList.contains("gg-dark")) root.classList.toggle("gg-dark", dark);
  };
  const obs = html0 && typeof MutationObserver !== "undefined" ? new MutationObserver(syncDark) : null;
  if (obs) obs.observe(html0, { attributes: true, attributeFilter: ["class"] });

  syncDark();
  restart();
  raf = requestAnimationFrame(tick);
  return () => { alive = false; cancelAnimationFrame(raf); if (obs) obs.disconnect(); if (io) io.disconnect(); };
}

export default { render };
export { createGene, poissonPmf, negBinPmf, fanoTheory };
