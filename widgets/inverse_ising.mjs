// The inverse Ising problem: learn the couplings of a small Ising model from samples of its configurations.
//
// Eight spins s_i = +1 or -1 with the energy E = -sum_{i<j} J_ij s_i s_j - sum_i h_i s_i at beta = 1. The true model is
// a ring with J = 0.6 between neighbors and two chords, J = -0.8 between spins 0 and 4 and J = 0.5 between spins 2 and
// 6, with a field h = 0.1 on every spin. M configurations are drawn from its Boltzmann distribution (exactly, by
// enumeration of the 256 states). A Boltzmann machine then learns couplings and fields by gradient ascent on the
// log-likelihood: Delta J_ij = eta (<s_i s_j>_data - <s_i s_j>_model), Delta h_i = eta (<s_i>_data - <s_i>_model),
// with the model averages computed exactly.
// Left: the true couplings. Middle: the connected correlations of the samples, <s_i s_j> - <s_i><s_j>. Right: the
// learned couplings. A line is red for a positive value and blue for a negative one, and its width is the magnitude.
//
// anywidget shape, export default { render({ model, el }) }, reading only model.get. No dependencies.
// Model keys, optional: fontSize (CSS size), samples (number of configurations, 30 to 30000, default 1000).

const TEAL = "#107895", CARDINAL = "#C8102E";
const SVGNS = "http://www.w3.org/2000/svg";
const N = 8, NS = 1 << N, ETA = 0.15, STEPS_PER_FRAME = 3;
const MS = [30, 100, 300, 1000, 3000, 10000, 30000];

// a small seeded generator (mulberry32), so that the samples and the tests are reproducible
function seeded(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6D2B79F5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// all 2^N configurations as rows of +1 and -1, and the list of pairs i < j
const STATES = [];
for (let k = 0; k < NS; k++) { const s = new Int8Array(N); for (let i = 0; i < N; i++) s[i] = (k >> i) & 1 ? 1 : -1; STATES.push(s); }
const PAIRS = [];
for (let i = 0; i < N; i++) for (let j = i + 1; j < N; j++) PAIRS.push([i, j]);
const NP = PAIRS.length;

// the true model: a ring with two chords
function trueModel() {
  const J = new Float64Array(NP), h = new Float64Array(N).fill(0.1);
  PAIRS.forEach(([i, j], p) => {
    if (j - i === 1 || (i === 0 && j === N - 1)) J[p] = 0.6;
    if (i === 0 && j === 4) J[p] = -0.8;
    if (i === 2 && j === 6) J[p] = 0.5;
  });
  return { J, h };
}

// Boltzmann probabilities of all configurations for couplings J (one per pair) and fields h
function boltzmann(J, h) {
  const p = new Float64Array(NS);
  let max = -Infinity;
  for (let k = 0; k < NS; k++) {
    const s = STATES[k];
    let e = 0;
    for (let i = 0; i < N; i++) e += h[i] * s[i];
    for (let q = 0; q < NP; q++) e += J[q] * s[PAIRS[q][0]] * s[PAIRS[q][1]];
    p[k] = e; if (e > max) max = e;
  }
  let Z = 0;
  for (let k = 0; k < NS; k++) { p[k] = Math.exp(p[k] - max); Z += p[k]; }
  for (let k = 0; k < NS; k++) p[k] /= Z;
  return p;
}

// means <s_i> and pair averages <s_i s_j> under weights w over the configurations (w sums to one)
function averages(w) {
  const m = new Float64Array(N), c = new Float64Array(NP);
  for (let k = 0; k < NS; k++) {
    if (w[k] === 0) continue;
    const s = STATES[k];
    for (let i = 0; i < N; i++) m[i] += w[k] * s[i];
    for (let q = 0; q < NP; q++) c[q] += w[k] * s[PAIRS[q][0]] * s[PAIRS[q][1]];
  }
  return { m, c };
}

// the frequencies of the configurations in M samples drawn from the probabilities p
function drawSamples(p, M, rand) {
  const cdf = new Float64Array(NS);
  let acc = 0;
  for (let k = 0; k < NS; k++) { acc += p[k]; cdf[k] = acc; }
  const w = new Float64Array(NS);
  for (let a = 0; a < M; a++) {
    const u = rand() * acc;
    let lo = 0, hi = NS - 1;
    while (lo < hi) { const mid = (lo + hi) >> 1; if (cdf[mid] < u) lo = mid + 1; else hi = mid; }
    w[lo] += 1 / M;
  }
  return w;
}

// one step of Boltzmann machine learning, in place: data average minus model average
function learnStep(J, h, data, eta = ETA) {
  const mod = averages(boltzmann(J, h));
  for (let q = 0; q < NP; q++) J[q] += eta * (data.c[q] - mod.c[q]);
  for (let i = 0; i < N; i++) h[i] += eta * (data.m[i] - mod.m[i]);
}

function rms(a, b) { let s = 0; for (let q = 0; q < a.length; q++) s += (a[q] - b[q]) ** 2; return Math.sqrt(s / a.length); }

const W = 1000, H = 330, R = 112, CY = 150, CX = [170, 500, 830];

const CSS = `
.ii-root { --ii-fg: #212529; --ii-muted: #6c757d; --ii-border: #ced4da; --ii-btn: #f8f9fa; --ii-card: #ffffff;
  --ii-teal: ${TEAL}; --ii-red: ${CARDINAL}; --ii-node: #dee2e6;
  color: var(--ii-fg); background: var(--ii-card); border: 1px solid var(--ii-border); border-radius: 10px;
  padding: 0.7em 1em; text-align: left; line-height: 1.4; letter-spacing: normal; font-family: inherit;
  box-sizing: border-box; max-width: 100%; margin: 0.6em 0 1.2em; }
.ii-root.ii-dark { --ii-fg: #e9ecef; --ii-muted: #adb5bd; --ii-border: #495057; --ii-btn: #2b3035; --ii-card: #1e2125;
  --ii-teal: #45a9c6; --ii-red: #f05d6f; --ii-node: #495057; }
.ii-controls { display: flex; flex-wrap: wrap; align-items: center; gap: 0.4em 1em; margin: 0 0 0.3em; }
.ii-btn { font: inherit; color: var(--ii-fg); background: var(--ii-btn); border: 1px solid var(--ii-border);
  border-radius: 999px; padding: 0.12em 0.75em; cursor: pointer; line-height: 1.5; margin: 0; }
.ii-btn:hover { border-color: ${TEAL}; }
.ii-slider { display: flex; align-items: center; gap: 0.5em; }
.ii-slider input { width: 9em; max-width: 40vw; accent-color: ${TEAL}; }
.ii-val { font-variant-numeric: tabular-nums; min-width: 3.2em; }
.ii-plot { display: block; width: 100%; height: auto; }
.ii-plot text { font-family: inherit; fill: var(--ii-fg); }
.ii-caption { margin: 0.1em 0 0; min-height: 1.5em; font-variant-numeric: tabular-nums; }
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
  const root = html("div", "ii-root", el);
  root.setAttribute("data-prevent-swipe", "");
  root.style.fontSize = get("fontSize", "15px");

  const truth = trueModel(), pTrue = boltzmann(truth.J, truth.h);
  const rand = seeded(7);
  let iM = MS.reduce((best, M, i) => Math.abs(Math.log(M / (+get("samples", 1000) || 1000))) < Math.abs(Math.log(MS[best] / (+get("samples", 1000) || 1000))) ? i : best, 0);
  let data, J, h, step = 0, running = false, last = "start";

  // controls: one row
  const controls = html("div", "ii-controls", root);
  const box = html("label", "ii-slider", controls);
  html("span", null, box).textContent = "samples";
  const input = html("input", null, box); input.type = "range"; input.min = 0; input.max = MS.length - 1; input.step = 1; input.value = iM;
  const val = html("span", "ii-val", box);
  input.addEventListener("change", () => input.blur());
  const button = (text, fn) => { const b = html("button", "ii-btn", controls, text); b.type = "button"; b.addEventListener("click", () => { b.blur(); fn(); }); return b; };
  const bRun = button("learn", () => { running = !running; last = "learn"; sync(); });
  button("new samples", () => { resample(); last = "new"; sync(); });
  button("reset", () => { reset(); running = false; last = "reset"; sync(); });

  // picture: three copies of the eight spins on a circle
  const plot = svg("svg", { viewBox: `0 0 ${W} ${H}`, class: "ii-plot", role: "img",
    "aria-label": "true couplings, correlations of the samples and learned couplings of eight spins" }, root);
  const pos = (g, i) => { const a = -Math.PI / 2 + 2 * Math.PI * i / N; return [CX[g] + R * Math.cos(a), CY + R * Math.sin(a)]; };
  const edges = [0, 1, 2].map((g) => PAIRS.map(([i, j]) => {
    const [x1, y1] = pos(g, i), [x2, y2] = pos(g, j);
    return svg("line", { x1, y1, x2, y2, "stroke-linecap": "round", visibility: "hidden" }, plot);
  }));
  for (let g = 0; g < 3; g++) for (let i = 0; i < N; i++) {
    const [x, y] = pos(g, i);
    svg("circle", { cx: x, cy: y, r: 11, fill: "var(--ii-node)", stroke: "var(--ii-fg)", "stroke-width": 1.2 }, plot);
  }
  const titles = ["true couplings", "correlations of the samples", "learned couplings"].map((s, g) => {
    const t = svg("text", { x: CX[g], y: H - 22, "text-anchor": "middle", "font-size": 18 }, plot); t.textContent = s; return t;
  });
  // key: positive and negative
  svg("line", { x1: 300, x2: 336, y1: 18, y2: 18, stroke: "var(--ii-red)", "stroke-width": 5, "stroke-linecap": "round" }, plot);
  svg("text", { x: 344, y: 24, "font-size": 16 }, plot).textContent = "positive";
  svg("line", { x1: 590, x2: 626, y1: 18, y2: 18, stroke: "var(--ii-teal)", "stroke-width": 5, "stroke-linecap": "round" }, plot);
  svg("text", { x: 634, y: 24, "font-size": 16 }, plot).textContent = "negative";

  const caption = html("div", "ii-caption", root);

  function setEdges(g, v) {
    for (let q = 0; q < NP; q++) {
      const a = Math.abs(v[q]), e = edges[g][q];
      if (a < 0.03) { e.setAttribute("visibility", "hidden"); continue; }
      e.setAttribute("visibility", "visible");
      e.setAttribute("stroke", v[q] > 0 ? "var(--ii-red)" : "var(--ii-teal)");
      e.setAttribute("stroke-width", Math.min(13, 11 * a).toFixed(2));
      e.setAttribute("stroke-opacity", Math.min(1, 0.35 + a).toFixed(2));
    }
  }
  function reset() { J = new Float64Array(NP); h = new Float64Array(N); step = 0; }
  function resample() {
    data = averages(drawSamples(pTrue, MS[iM], rand));
    const cc = new Float64Array(NP);
    PAIRS.forEach(([i, j], q) => { cc[q] = data.c[q] - data.m[i] * data.m[j]; });
    setEdges(1, cc);
    reset(); running = false;
  }
  function draw() {
    setEdges(2, J);
    const err = rms(J, truth.J).toFixed(3), M = MS[iM];
    let text;
    if (last === "start") text = `Press learn: the couplings start at zero and climb the likelihood of the ${M} samples.`;
    else if (last === "new") text = `New set of ${M} samples: the correlations change a little, and learning starts over.`;
    else if (last === "reset") text = `The learned couplings are back at zero, with the same ${M} samples.`;
    else if (last === "samples") text = `${M} samples drawn from the true model. Press learn.`;
    else text = `Step ${step}: the learned couplings differ from the true ones by ${err} (rms), with ${M} samples.`;
    caption.textContent = text;
  }
  function sync() {
    val.textContent = MS[iM];
    bRun.textContent = running ? "pause" : "learn";
    draw();
  }

  input.addEventListener("input", () => { iM = +input.value; resample(); last = "samples"; sync(); });

  setEdges(0, truth.J);
  resample();
  sync();

  let visible = true, raf = 0, alive = true;
  const io = typeof IntersectionObserver !== "undefined"
    ? new IntersectionObserver((entries) => { visible = entries[entries.length - 1].isIntersecting; }) : null;
  if (io) io.observe(root);
  const tick = () => {
    if (!alive) return;
    if (running && visible) {
      for (let k = 0; k < STEPS_PER_FRAME; k++) { learnStep(J, h, data); step++; }
      draw();
    }
    raf = requestAnimationFrame(tick);
  };

  const html0 = typeof document !== "undefined" ? document.documentElement : null;
  const syncDark = () => {
    const dark = !!html0 && html0.classList.contains("dark");
    if (dark !== root.classList.contains("ii-dark")) root.classList.toggle("ii-dark", dark);
  };
  const obs = html0 && typeof MutationObserver !== "undefined" ? new MutationObserver(syncDark) : null;
  if (obs) obs.observe(html0, { attributes: true, attributeFilter: ["class"] });
  syncDark();

  raf = requestAnimationFrame(tick);
  return () => { alive = false; cancelAnimationFrame(raf); if (obs) obs.disconnect(); if (io) io.disconnect(); };
}

export default { render };
export { trueModel, boltzmann, averages, drawSamples, learnStep, seeded, rms, PAIRS, N };
