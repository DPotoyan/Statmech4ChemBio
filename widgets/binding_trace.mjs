// Random variables from one experiment, live: receptors that bind and release a ligand at random.
//
// Each receptor is a two-state molecule. A bound ligand leaves with rate k_off = 1 per second, whatever the time it
// has already been bound, and a free receptor binds one with rate k_on = k_off p / (1 - p), so that it is bound a
// fraction p of the time. The receptors are independent. Three random variables are read off the same simulation:
//   the state of one receptor, 1 (bound) with probability p and 0 (free) with probability 1 - p;
//   the time a ligand stays bound, with the exponential density k_off exp(-k_off t), mean and spread both 1 / k_off;
//   the number n of bound receptors among N, binomial, with mean N p and spread sqrt(N p (1 - p)).
// The picture: the state of one receptor against time, the number bound among N against time (dashed: N p), and
// two histograms, of the times bound and of the number bound, with the predictions in red. The histograms collect
// a pool of 400 receptors, cut into groups of N, so that they fill quickly; the traces show the first group.
// A restart begins with 20 s of history already run, so the traces are full and the bars already representative.
//
// Layout: one row of buttons; the picture, with no sentences in it; and on the right the one place to read: a
// one-sentence caption that changes with the last button pressed, and the numbers.
//
// anywidget shape, export default { render({ model, el }) }, reading only model.get. No dependencies.
// Model keys, optional: fontSize (CSS size); p (0.1, 0.25 or 0.5, default 0.25); N (4, 20 or 100, default 20);
// compact (true puts the numbers in rows under the picture and leaves out the caption, for a slide).

const TEAL = "#107895", CARDINAL = "#C8102E";
const SVGNS = "http://www.w3.org/2000/svg";

const POOL = 400, KOFF = 1;                      // receptors simulated, and the rate at which a ligand leaves, 1/s
const PS = [0.1, 0.25, 0.5], NS = [4, 20, 100];  // the choices on the buttons
const SPEED = 5, WINDOW = 20, SAMPLE = 0.5;      // simulated s per real s, s of trace shown, s between counts of n
const TBIN = 0.25, TMAX = 5, NTB = TMAX / TBIN;  // histogram of the times bound: bin width and range, s
const CAP = 500000;                              // samples after which the histograms stop growing

// a small seeded generator (mulberry32), for tests; the widget itself runs on Math.random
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

// a waiting time for an event of constant rate: exponential, by inverting its cumulative distribution
const waiting = (rate, rand) => -Math.log(1 - rand()) / rate;

// m independent receptors in their steady state: each is bound with probability p
function makePool(p, rand = Math.random, m = POOL) {
  const kon = KOFF * p / (1 - p);
  const pool = { p, kon, t: 0, state: new Uint8Array(m), since: new Float64Array(m), next: new Float64Array(m) };
  for (let i = 0; i < m; i++) {
    pool.state[i] = rand() < p ? 1 : 0;
    pool.next[i] = waiting(pool.state[i] ? KOFF : kon, rand);
  }
  return pool;
}

// run the pool to the time t1; onLeave(time bound) is called each time a ligand leaves
function advance(pool, t1, rand = Math.random, onLeave = null) {
  const { state, since, next, kon } = pool;
  for (let i = 0; i < state.length; i++) {
    while (next[i] <= t1) {
      const t = next[i];
      if (state[i] && onLeave) onLeave(t - since[i]);
      state[i] ^= 1; since[i] = t;
      next[i] = t + waiting(state[i] ? KOFF : kon, rand);
    }
  }
  pool.t = t1;
  return pool;
}

// the number bound in group g of n receptors
function countBound(pool, g, n) {
  let c = 0;
  for (let i = g * n; i < (g + 1) * n; i++) c += pool.state[i];
  return c;
}

// the binomial distribution P(n) for n = 0..N, by the recurrence P(n+1) / P(n) = (N - n) / (n + 1) * p / (1 - p)
function binomial(N, p) {
  const P = new Float64Array(N + 1);
  P[0] = Math.exp(N * Math.log(1 - p));
  for (let n = 0; n < N; n++) P[n + 1] = P[n] * (N - n) / (n + 1) * p / (1 - p);
  return P;
}

const W = 640, H = 444, TX0 = 96, TX1 = 624;
const S1B = 30, S1F = 64;                        // strip 1: the y of the bound and of the free level
const S2T = 112, S2B = 196;                      // strip 2: top and bottom of the plot of n
const HT = 262, HB = 388, HL0 = 96, HL1 = 330, HR0 = 400, HR1 = 624, HEAD = 30;

const TEXT = {
  start: "Receptors bind and release a ligand at random: compare the bars with the red predictions.",
  p: "The occupancy p sets how often a receptor is bound, not how long a ligand stays.",
  N: "More receptors: the same binomial law, with a relative spread that shrinks as 1/√N.",
  pause: "Paused: every bar is a count of what has happened so far.",
};

const CSS = `
.bt-root { --bt-fg: #212529; --bt-muted: #6c757d; --bt-border: #ced4da; --bt-btn: #f8f9fa; --bt-card: #ffffff;
  --bt-teal: ${TEAL}; --bt-red: ${CARDINAL}; --bt-rule: #dee2e6; --bt-on: #e7f1f4;
  color: var(--bt-fg); background: var(--bt-card); border: 1px solid var(--bt-border); border-radius: 10px;
  padding: 0.8em 1.1em; text-align: left; line-height: 1.4; letter-spacing: normal; font-family: inherit;
  box-sizing: border-box; max-width: 100%; margin: 0.6em 0 1.2em; }
.bt-root.bt-dark { --bt-fg: #e9ecef; --bt-muted: #adb5bd; --bt-border: #495057; --bt-btn: #2b3035; --bt-card: #1e2125;
  --bt-teal: #45a9c6; --bt-red: #f05d6f; --bt-rule: #495057; --bt-on: #1f3a44; }
.bt-btns { display: flex; flex-wrap: wrap; align-items: center; gap: 0.4em; margin: 0 0 0.5em; }
.bt-btn { font: inherit; color: var(--bt-fg); background: var(--bt-btn); border: 1.5px solid var(--bt-border);
  border-radius: 999px; padding: 0.15em 0.8em; cursor: pointer; line-height: 1.5; margin: 0; }
.bt-btn:hover { border-color: var(--bt-teal); }
.bt-btn.bt-active { background: var(--bt-on); border-color: var(--bt-teal); font-weight: 600; }
.bt-gap { width: 0.7em; }
.bt-body { display: flex; flex-wrap: wrap; align-items: center; gap: 0.6em 1.6em; }
.bt-plot { display: block; flex: 3 1 20em; min-width: 0; height: auto; }
.bt-plot text { font-family: inherit; fill: var(--bt-fg); }
.bt-panel { flex: 2 1 13em; min-width: 0; }
.bt-caption { font-weight: 600; min-height: 4.2em; margin: 0 0 0.5em; }
.bt-table { font-variant-numeric: tabular-nums; border-top: 1.5px solid var(--bt-rule); padding-top: 0.3em; }
.bt-table + .bt-table { margin-top: 0.5em; }
.bt-pair { display: flex; justify-content: space-between; gap: 1em; }
.bt-pair .bt-num { font-weight: 600; white-space: nowrap; }
.bt-pair.bt-pred { color: var(--bt-red); font-weight: 600; }
.bt-compact { padding: 0.55em 0.8em; margin: 0; }
.bt-compact .bt-body { display: block; }
.bt-compact .bt-caption { display: none; }
.bt-compact .bt-plot { max-width: 36em; margin: 0 auto; }
.bt-compact .bt-panel { display: flex; gap: 2.5em; }
.bt-compact .bt-table { flex: 1; margin-top: 0.1em; }
.bt-compact .bt-table + .bt-table { margin-top: 0.1em; }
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
  const root = html("div", "bt-root", el);
  root.setAttribute("data-prevent-swipe", "");
  root.style.fontSize = get("fontSize", "15px");
  if (get("compact", false) === true) root.classList.add("bt-compact");

  // state: the choices, the pool of receptors, the traces of the first group, and the two histograms
  let p = PS.includes(+get("p", 0.25)) ? +get("p", 0.25) : 0.25;
  let N = NS.includes(+get("N", 20)) ? +get("N", 20) : 20;
  let running = true, last = "start";
  let pool, trace, tSample, tHist, tCount, tSum, tSum2, nHist, nCount, nSum, nSum2, pred;

  // buttons: the occupancy, the number of receptors, and pause
  const btns = html("div", "bt-btns", root), bP = {}, bN = {};
  const button = (text, fn) => {
    const b = html("button", "bt-btn", btns, text); b.type = "button";
    b.addEventListener("click", () => { b.blur(); fn(); });
    return b;
  };
  PS.forEach((v) => { bP[v] = button("p = " + v, () => { p = v; last = "p"; restart(); }); });
  html("span", "bt-gap", btns);
  NS.forEach((v) => { bN[v] = button("N = " + v, () => { N = v; last = "N"; restart(); }); });
  html("span", "bt-gap", btns);
  const bRun = button("pause", () => {
    running = !running; last = running ? "start" : "pause";
    bRun.textContent = running ? "pause" : "run"; bRun.classList.toggle("bt-active", !running); draw();
  });

  // picture
  const body = html("div", "bt-body", root);
  const plot = svg("svg", { viewBox: `0 0 ${W} ${H}`, class: "bt-plot", role: "img",
    "aria-label": "the state of one receptor against time, the number of bound receptors against time, and histograms of the times bound and of the number bound with their predictions" }, body);
  const lab = (x, y, str, o = {}) => { const e = svg("text", Object.assign({ x, y, "font-size": 19 }, o), plot); e.textContent = str; return e; };
  const muted = { style: "fill: var(--bt-muted)" }, red = { style: "fill: var(--bt-red)", "font-weight": 600 };

  // strip 1: one receptor, bound or free
  lab(TX0 - 10, S1B + 6, "bound", { "text-anchor": "end" });
  lab(TX0 - 10, S1F + 6, "free", { "text-anchor": "end" });
  const path1 = svg("path", { fill: "none", stroke: "var(--bt-teal)", "stroke-width": 2.6, "stroke-linejoin": "round" }, plot);

  // strip 2: the number bound among N, with the mean N p
  svg("line", { x1: TX0, x2: TX0, y1: S2T, y2: S2B, stroke: "var(--bt-muted)" }, plot);
  svg("line", { x1: TX0, x2: TX1, y1: S2B, y2: S2B, stroke: "var(--bt-muted)" }, plot);
  lab(TX0 - 10, S2B + 6, "0", { "text-anchor": "end" });
  const topN = lab(TX0 - 10, S2T + 8, "", { "text-anchor": "end" });
  const yLab = lab(26, (S2T + S2B) / 2, "bound, n", { "text-anchor": "middle", transform: `rotate(-90 26 ${(S2T + S2B) / 2})` });
  const meanLine = svg("line", { x1: TX0, x2: TX1, stroke: "var(--bt-red)", "stroke-width": 2, "stroke-dasharray": "6 5" }, plot);
  const path2 = svg("path", { fill: "none", stroke: "var(--bt-teal)", "stroke-width": 2.6, "stroke-linejoin": "round" }, plot);
  const meanLab = lab(TX1, S2T - 8, "Np", Object.assign({ "text-anchor": "end" }, red));
  lab(TX1, S2B + 24, "time, 20 s shown →", Object.assign({ "text-anchor": "end" }, muted));

  // histogram of the times bound, with k exp(-k t)
  svg("line", { x1: HL0, x2: HL1, y1: HB, y2: HB, stroke: "var(--bt-muted)" }, plot);
  const gT = svg("g", {}, plot), barsT = [];
  for (let i = 0; i < NTB; i++) barsT.push(svg("rect", { fill: "var(--bt-teal)", "fill-opacity": 0.55 }, gT));
  const XT = (t) => HL0 + t / TMAX * (HL1 - HL0), YT = (d) => HB - d / (1.08 * KOFF) * (HB - HT - HEAD);
  let dExp = "";
  for (let i = 0; i <= 100; i++) { const t = TMAX * i / 100; dExp += (i ? "L" : "M") + XT(t).toFixed(1) + "," + YT(KOFF * Math.exp(-KOFF * t)).toFixed(1); }
  svg("path", { d: dExp, fill: "none", stroke: "var(--bt-red)", "stroke-width": 3 }, plot);
  [0, 2, 4].forEach((t) => {
    svg("line", { x1: XT(t), x2: XT(t), y1: HB, y2: HB + 6, stroke: "var(--bt-muted)" }, plot);
    lab(XT(t), HB + 25, String(t), { "text-anchor": "middle" });
  });
  lab((HL0 + HL1) / 2, H - 6, "time bound, s", { "text-anchor": "middle" });
  lab(HL1, HT + 14, "k e⁻ᵏᵗ", Object.assign({ "text-anchor": "end" }, red));

  // histogram of the number bound, with the binomial distribution
  svg("line", { x1: HR0, x2: HR1, y1: HB, y2: HB, stroke: "var(--bt-muted)" }, plot);
  const gN = svg("g", {}, plot), gPred = svg("g", {}, plot);
  const predLine = svg("path", { fill: "none", stroke: "var(--bt-red)", "stroke-width": 3, "stroke-linejoin": "round" }, plot);
  const gTicks = svg("g", {}, plot);
  lab((HR0 + HR1) / 2, H - 6, "number bound, n", { "text-anchor": "middle" });
  lab(HR1, HT + 14, "binomial", Object.assign({ "text-anchor": "end" }, red));
  let barsN = [];

  // the one place to read: a caption and the numbers
  const panel = html("div", "bt-panel", body);
  const caption = html("div", "bt-caption", panel);
  const pair = (table, labelHtml, cls) => {
    const row = html("div", "bt-pair" + (cls ? " " + cls : ""), table);
    html("span", null, row).innerHTML = labelHtml;
    return html("span", "bt-num", row);
  };
  const tabT = html("div", "bt-table", panel);
  const cTm = pair(tabT, "time bound, mean"), cTs = pair(tabT, "its spread");
  pair(tabT, "predicted, both", "bt-pred").textContent = "1/k = " + (1 / KOFF).toFixed(2) + " s";
  const tabN = html("div", "bt-table", panel);
  const cNm = pair(tabN, "number bound, mean"), cNs = pair(tabN, "its spread");
  const cNp = pair(tabN, "predicted", "bt-pred");

  function restart() {
    pool = makePool(p);
    trace = []; tSample = 0;
    tHist = new Float64Array(NTB); tCount = 0; tSum = 0; tSum2 = 0;
    nHist = new Float64Array(N + 1); nCount = 0; nSum = 0; nSum2 = 0;
    pred = binomial(N, p);
    while (gN.firstChild) gN.removeChild(gN.firstChild);
    while (gPred.firstChild) gPred.removeChild(gPred.firstChild);
    while (gTicks.firstChild) gTicks.removeChild(gTicks.firstChild);
    barsN = [];
    for (let n = 0; n <= N; n++) barsN.push(svg("rect", { fill: "var(--bt-teal)", "fill-opacity": 0.55 }, gN));
    if (N <= 20) for (let n = 0; n <= N; n++) svg("circle", { r: 4.5, fill: "var(--bt-red)" }, gPred);
    [0, N / 2, N].forEach((n) => {
      const x = HR0 + (n + 0.5) / (N + 1) * (HR1 - HR0);
      svg("line", { x1: x, x2: x, y1: HB, y2: HB + 6, stroke: "var(--bt-muted)" }, gTicks);
      const e = svg("text", { x, y: HB + 25, "font-size": 19, "text-anchor": "middle" }, gTicks); e.textContent = String(n);
    });
    topN.textContent = String(N);
    PS.forEach((v) => bP[v].classList.toggle("bt-active", v === p));
    NS.forEach((v) => bN[v].classList.toggle("bt-active", v === N));
    cNp.textContent = `${(N * p).toFixed(2)}, ${Math.sqrt(N * p * (1 - p)).toFixed(2)}`;
    // start with one window of history, so that the traces are full and the first bars are not only the short times
    record();
    for (let k = 1; k <= WINDOW * 10; k++) { advance(pool, k * 0.1, Math.random, onLeave); record(); }
    draw();
  }

  const onLeave = (dwell) => {
    if (tCount >= CAP) return;
    tCount++; tSum += dwell; tSum2 += dwell * dwell;
    if (dwell < TMAX) tHist[Math.floor(dwell / TBIN)]++;
  };

  // one point of the two traces, and every SAMPLE seconds one count of n from each group of N receptors
  function record() {
    trace.push([pool.t, pool.state[0], countBound(pool, 0, N)]);
    while (trace.length > 2 && trace[1][0] < pool.t - WINDOW) trace.shift();
    if (pool.t >= tSample && nCount < CAP) {
      tSample = pool.t + SAMPLE;
      for (let g = 0; g < Math.floor(POOL / N); g++) {
        const n = countBound(pool, g, N);
        nHist[n]++; nCount++; nSum += n; nSum2 += n * n;
      }
    }
  }

  function draw() {
    // traces: steps against time, the window ending at the present
    const t0 = Math.max(0, pool.t - WINDOW), X = (t) => TX0 + (Math.max(t, t0) - t0) / WINDOW * (TX1 - TX0);
    const Y1 = (s) => (s ? S1B : S1F), Y2 = (n) => S2B - n / N * (S2B - S2T);
    let d1 = "", d2 = "";
    trace.forEach(([t, s, n], j) => {
      const x = X(t).toFixed(1);
      d1 += j ? `H${x}V${Y1(s)}` : `M${x},${Y1(s)}`;
      d2 += j ? `H${x}V${Y2(n).toFixed(1)}` : `M${x},${Y2(n).toFixed(1)}`;
    });
    path1.setAttribute("d", d1); path2.setAttribute("d", d2);
    meanLine.setAttribute("y1", Y2(N * p)); meanLine.setAttribute("y2", Y2(N * p));

    // times bound: bars are densities, counts / (total * bin width)
    const wT = (HL1 - HL0) / NTB;
    for (let i = 0; i < NTB; i++) {
      const dens = tCount ? tHist[i] / (tCount * TBIN) : 0, y = Math.max(HT, YT(dens));
      barsT[i].setAttribute("x", (HL0 + i * wT + 1).toFixed(1)); barsT[i].setAttribute("width", (wT - 2).toFixed(1));
      barsT[i].setAttribute("y", y.toFixed(1)); barsT[i].setAttribute("height", (HB - y).toFixed(1));
    }

    // number bound: bars are probabilities, against the binomial distribution
    let top = 0;
    for (let n = 0; n <= N; n++) top = Math.max(top, pred[n], nCount ? nHist[n] / nCount : 0);
    const wN = (HR1 - HR0) / (N + 1), YN = (q) => HB - q / (1.08 * top) * (HB - HT - HEAD);
    const gap = N > 20 ? 0 : Math.min(5, wN * 0.12);
    let dP = "";
    for (let n = 0; n <= N; n++) {
      const q = nCount ? nHist[n] / nCount : 0, xc = HR0 + (n + 0.5) * wN;
      barsN[n].setAttribute("x", (xc - wN / 2 + gap).toFixed(1)); barsN[n].setAttribute("width", Math.max(1, wN - 2 * gap).toFixed(1));
      barsN[n].setAttribute("y", YN(q).toFixed(1)); barsN[n].setAttribute("height", (HB - YN(q)).toFixed(1));
      if (N <= 20) { gPred.children[n].setAttribute("cx", xc.toFixed(1)); gPred.children[n].setAttribute("cy", YN(pred[n]).toFixed(1)); }
      dP += (n ? "L" : "M") + xc.toFixed(1) + "," + YN(pred[n]).toFixed(1);
    }
    predLine.setAttribute("d", N > 20 ? dP : "");

    // numbers
    const tm = tCount ? tSum / tCount : 0, ts = tCount > 1 ? Math.sqrt(Math.max(0, tSum2 / tCount - tm * tm)) : 0;
    const nm = nCount ? nSum / nCount : 0, ns = nCount > 1 ? Math.sqrt(Math.max(0, nSum2 / nCount - nm * nm)) : 0;
    cTm.textContent = tCount ? tm.toFixed(2) + " s" : ""; cTs.textContent = tCount > 1 ? ts.toFixed(2) + " s" : "";
    cNm.textContent = nm.toFixed(2); cNs.textContent = ns.toFixed(2);
    caption.textContent = TEXT[last];
  }

  // dark mode, off-screen pause, animation loop
  const html0 = typeof document !== "undefined" ? document.documentElement : null;
  const syncDark = () => {
    const dark = !!html0 && html0.classList.contains("dark");
    if (dark !== root.classList.contains("bt-dark")) root.classList.toggle("bt-dark", dark);
  };
  const obs = html0 && typeof MutationObserver !== "undefined" ? new MutationObserver(syncDark) : null;
  if (obs) obs.observe(html0, { attributes: true, attributeFilter: ["class"] });
  let visible = true, raf = 0, alive = true, tPrev = 0;
  const io = typeof IntersectionObserver !== "undefined"
    ? new IntersectionObserver((entries) => { visible = entries[entries.length - 1].isIntersecting; }) : null;
  if (io) io.observe(root);

  function tick(t) {
    if (!alive) return;
    if (visible && running) {
      const dt = tPrev ? Math.min(0.05, (t - tPrev) / 1000) : 0;
      tPrev = t;
      if (dt > 0) { advance(pool, pool.t + SPEED * dt, Math.random, onLeave); record(); draw(); }
    } else tPrev = 0;
    raf = requestAnimationFrame(tick);
  }

  syncDark();
  restart();
  raf = requestAnimationFrame(tick);
  return () => { alive = false; cancelAnimationFrame(raf); if (obs) obs.disconnect(); if (io) io.disconnect(); };
}

export default { render };
export { POOL, KOFF, seeded, waiting, makePool, advance, countBound, binomial };
