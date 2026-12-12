// A Hopfield network of 100 neurons: stored patterns as energy minima, and recall as a descent in energy.
//
// The neurons are the pixels of a 10 x 10 picture, s_i = +1 (ink) or -1. P patterns are stored with the Hebb rule,
// J_ij = (1/N) sum_mu xi_i^mu xi_j^mu and J_ii = 0. The first four patterns are pictures (C, X, T, +); any further
// ones are random. The dynamics is asynchronous: a few randomly chosen neurons per frame are aligned with their local
// field h_i = sum_j J_ij s_j (T = 0), or set to +1 with the Glauber probability 1 / (1 + exp(-2 h_i / T)) (T > 0).
// Left: the state of the network; clicking a pixel flips it. Middle: the stored patterns with their overlaps
// m_mu = (1/N) sum_i xi_i^mu s_i; clicking one loads it and makes it the target. Right: the overlaps with all stored
// patterns and the energy per neuron, E/N = -(1/2N) sum_ij J_ij s_i s_j, against time in sweeps (N updates).
// For random patterns in a large network, retrieval is lost above the load P/N = 0.138 and above T = 1.
//
// anywidget shape, export default { render({ model, el }) }, reading only model.get. No dependencies.
// Model keys, optional: fontSize (CSS size), patterns (number of stored patterns, 1 to 30, default 4), T (temperature,
// default 0), status and note (false hides the verdict or the description).

const TEAL = "#107895", CARDINAL = "#C8102E", ORANGE = "#e07b00";
const SVGNS = "http://www.w3.org/2000/svg";
const L = 10, N = L * L, PMAX = 30, NPIC = 4;

const PICTURES = {
  C: ["..########", ".#########", "###.......", "###.......", "###.......", "###.......", "###.......", "###.......", ".#########", "..########"],
  X: ["###....###", "####..####", ".########.", "..######..", "...####...", "...####...", "..######..", ".########.", "####..####", "###....###"],
  T: ["##########", "##########", "##########", "...####...", "...####...", "...####...", "...####...", "...####...", "...####...", "...####..."],
  "+": ["...####...", "...####...", "...####...", "##########", "##########", "##########", "##########", "...####...", "...####...", "...####..."],
};
const NAMES = Object.keys(PICTURES);

// a small seeded generator (mulberry32), so that the random patterns and the tests are reproducible
function seeded(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// the four pictures as arrays of +1 and -1, row by row
function pictures() {
  return NAMES.map((k) => {
    const s = new Int8Array(N);
    PICTURES[k].forEach((row, r) => { for (let c = 0; c < L; c++) s[r * L + c] = row[c] === "#" ? 1 : -1; });
    return s;
  });
}

// P patterns of n neurons: the pictures first (only if n is 100), then random ones drawn from rand
function makePatterns(P, rand = Math.random, n = N) {
  const out = n === N ? pictures().slice(0, P) : [];
  while (out.length < P) {
    const s = new Int8Array(n);
    for (let i = 0; i < n; i++) s[i] = rand() < 0.5 ? 1 : -1;
    out.push(s);
  }
  return out;
}

// Hebbian couplings J_ij = (1/n) sum_mu xi_i xi_j with a zero diagonal, as a flat n x n array
function hebb(patterns) {
  const n = patterns[0].length, J = new Float64Array(n * n);
  for (const xi of patterns) for (let i = 0; i < n; i++) { const a = xi[i] / n, row = i * n; for (let j = 0; j < n; j++) J[row + j] += a * xi[j]; }
  for (let i = 0; i < n; i++) J[i * n + i] = 0;
  return J;
}

// local field on neuron i
function localField(J, s, i) {
  const n = s.length, row = i * n;
  let h = 0;
  for (let j = 0; j < n; j++) h += J[row + j] * s[j];
  return h;
}

// energy E = -(1/2) sum_ij J_ij s_i s_j
function energy(J, s) {
  let e = 0;
  for (let i = 0; i < s.length; i++) e -= 0.5 * s[i] * localField(J, s, i);
  return e;
}

// overlaps m_mu = (1/n) sum_i xi_i^mu s_i with every pattern
function overlaps(patterns, s) {
  return patterns.map((xi) => { let m = 0; for (let i = 0; i < s.length; i++) m += xi[i] * s[i]; return m / s.length; });
}

// update neuron i at temperature T (changes s in place); returns true if the neuron flipped.
// At T = 0 a neuron in zero field is left alone; ZERO absorbs the rounding error of the sum (fields are multiples of 1/n).
const ZERO = 1e-9;
function update(J, s, i, T, rand = Math.random) {
  const h = localField(J, s, i);
  let v;
  if (T > 0) v = rand() < 1 / (1 + Math.exp(-2 * h / T)) ? 1 : -1;
  else v = Math.abs(h) < ZERO ? s[i] : h > 0 ? 1 : -1;
  if (v === s[i]) return false;
  s[i] = v;
  return true;
}

// n asynchronous updates of randomly chosen neurons; returns the number of flips
function relax(J, s, T, n, rand = Math.random) {
  let flips = 0;
  for (let k = 0; k < n; k++) if (update(J, s, Math.floor(rand() * s.length), T, rand)) flips++;
  return flips;
}

// flip a fraction of the neurons, chosen at random without repetition (changes s in place)
function corrupt(s, fraction, rand = Math.random) {
  const idx = Array.from(s, (_, i) => i);
  const k = Math.round(fraction * s.length);
  for (let a = 0; a < k; a++) {
    const b = a + Math.floor(rand() * (idx.length - a));
    [idx[a], idx[b]] = [idx[b], idx[a]];
    s[idx[a]] = -s[idx[a]];
  }
  return s;
}

// true if every neuron agrees with its local field (a minimum of the energy with respect to single flips)
function isFixedPoint(J, s) {
  for (let i = 0; i < s.length; i++) if (s[i] * localField(J, s, i) < -ZERO) return false;
  return true;
}

const W = 1000, H = 380;
const GX = 24, GY = 44, CELL = 28;                                // the network state
const TX = 332, TY = 44, TS = 60, TDX = 140, TDY = 73, NTHUMB = 8; // thumbnails, 2 columns of 4
const QL = 652, QR = 980, MT = 44, MB = 190, ET = 240, EB = 334;  // traces: overlaps above, energy below
const SWEEPS = 12, PER_FRAME = 5, EMIN = -0.8, EMAX = 0.1, TMAXT = 1.5;

const CSS = `
.hf-root { --hf-fg: #212529; --hf-muted: #6c757d; --hf-border: #ced4da; --hf-btn: #f8f9fa; --hf-card: #ffffff;
  --hf-teal: ${TEAL}; --hf-orange: ${ORANGE}; --hf-red: ${CARDINAL}; --hf-grid: #e9ecef; --hf-on: #e7f1f4;
  --hf-ink: #212529; --hf-paper: #ffffff; --hf-other: rgba(108,117,125,0.55);
  color: var(--hf-fg); background: var(--hf-card); border: 1px solid var(--hf-border); border-radius: 10px;
  padding: 0.7em 1em; text-align: left; line-height: 1.4; letter-spacing: normal; font-family: inherit;
  box-sizing: border-box; max-width: 100%; margin: 0.6em 0 1.2em; }
.hf-root.hf-dark { --hf-fg: #e9ecef; --hf-muted: #adb5bd; --hf-border: #495057; --hf-btn: #2b3035; --hf-card: #1e2125;
  --hf-teal: #45a9c6; --hf-orange: #f59f3a; --hf-red: #f05d6f; --hf-grid: #343a40; --hf-on: #1f3a44;
  --hf-ink: #e9ecef; --hf-paper: #1e2125; --hf-other: rgba(173,181,189,0.55); }
.hf-controls { display: flex; flex-wrap: wrap; align-items: center; gap: 0.4em 1.2em; margin: 0 0 0.3em; }
.hf-btns { display: flex; flex-wrap: wrap; gap: 0.35em; }
.hf-btn { font: inherit; color: var(--hf-fg); background: var(--hf-btn); border: 1px solid var(--hf-border);
  border-radius: 999px; padding: 0.12em 0.75em; cursor: pointer; line-height: 1.5; margin: 0; }
.hf-btn:hover { border-color: ${TEAL}; }
.hf-btn.hf-active { border-color: var(--hf-teal); background: var(--hf-on); font-weight: 600; }
.hf-slider { display: flex; align-items: center; gap: 0.5em; }
.hf-slider input { width: 7em; accent-color: ${TEAL}; }
.hf-val { font-variant-numeric: tabular-nums; min-width: 2.2em; color: var(--hf-muted); }
.hf-plot { display: block; width: 100%; height: auto; }
.hf-plot text { font-family: inherit; fill: var(--hf-fg); }
.hf-click { cursor: pointer; }
.hf-status { font-weight: 600; margin: 0.2em 0 0; min-height: 2.8em; font-variant-numeric: tabular-nums; }
.hf-note { color: var(--hf-muted); }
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
  const root = html("div", "hf-root", el);
  root.setAttribute("data-prevent-swipe", "");
  root.style.fontSize = get("fontSize", "15px");

  let P = Math.max(1, Math.min(PMAX, Math.round(+get("patterns", 4)) || 4));
  let T = Math.max(0, Math.min(TMAXT, +get("T", 0) || 0));
  let running = true, target = Math.min(1, P - 1), time = 0;
  const all = makePatterns(PMAX, seeded(20240607));              // the same patterns every time: pictures, then random
  let patterns, J, s, m, e, trace;

  // controls
  const controls = html("div", "hf-controls", root);
  const slider = (label, min, max, stepSize, value) => {
    const box = html("label", "hf-slider", controls);
    html("span", null, box).innerHTML = label;
    const input = html("input", null, box); input.type = "range"; input.min = min; input.max = max; input.step = stepSize; input.value = value;
    const val = html("span", "hf-val", box);
    input.addEventListener("change", () => input.blur());
    return { input, val };
  };
  const sP = slider("stored patterns P", 1, PMAX, 1, P);
  const sT = slider("temperature T", 0, TMAXT, 0.05, T);
  const btns = html("div", "hf-btns", controls);
  const button = (text, fn) => {
    const b = html("button", "hf-btn", btns, text); b.type = "button";
    b.addEventListener("click", () => { b.blur(); fn(); });
    return b;
  };
  button("add noise", () => { corrupt(s, 0.25); mark(); measure(); draw(); });
  button("scramble", () => { for (let i = 0; i < N; i++) s[i] = Math.random() < 0.5 ? 1 : -1; mark(); measure(); draw(); });
  const setRun = (on) => { running = on; bRun.textContent = running ? "pause" : "run"; bRun.classList.toggle("hf-active", !running); };
  const bRun = button("pause", () => setRun(!running));

  // plot
  const plot = svg("svg", { viewBox: `0 0 ${W} ${H}`, class: "hf-plot", role: "img",
    "aria-label": "The state of a Hopfield network of 100 neurons, its stored patterns with their overlaps, and traces of the overlaps and the energy" }, root);
  const lab = (x, y, str, o = {}) => { const t = svg("text", Object.assign({ x, y, "font-size": 16 }, o), plot); t.textContent = str; return t; };
  const muted = "fill: var(--hf-muted)";

  // the state of the network
  lab(GX, GY - 14, "network state (click a pixel to flip it)", { style: muted, "font-size": 15 });
  svg("rect", { x: GX - 1, y: GY - 1, width: L * CELL + 2, height: L * CELL + 2, fill: "var(--hf-paper)", stroke: "var(--hf-muted)" }, plot);
  const cells = [];
  for (let i = 0; i < N; i++) {
    const c = svg("rect", { x: GX + (i % L) * CELL, y: GY + Math.floor(i / L) * CELL, width: CELL, height: CELL, class: "hf-click",
      stroke: "var(--hf-grid)", "stroke-width": 0.5 }, plot);
    c.addEventListener("click", () => { s[i] = -s[i]; mark(); measure(); draw(); });
    cells.push(c);
  }

  // thumbnails of the stored patterns, each with its overlap
  lab(TX, GY - 14, "stored patterns (click to load)", { style: muted, "font-size": 15 });
  const thumbs = [];
  for (let k = 0; k < NTHUMB; k++) {
    const x0 = TX + Math.floor(k / 4) * TDX, y0 = TY + (k % 4) * TDY;
    const g = svg("g", { class: "hf-click" }, plot);
    svg("rect", { x: x0, y: y0, width: TS, height: TS, fill: "var(--hf-paper)" }, g);
    let d = "";
    for (let i = 0; i < N; i++) if (all[k][i] > 0) d += `M${x0 + (i % L) * TS / L},${y0 + Math.floor(i / L) * TS / L}h${TS / L}v${TS / L}h${-TS / L}z`;
    svg("path", { d, fill: "var(--hf-ink)" }, g);
    const frame = svg("rect", { x: x0 - 1, y: y0 - 1, width: TS + 2, height: TS + 2, fill: "none", stroke: "var(--hf-muted)" }, g);
    const name = lab(x0 + TS + 8, y0 + 22, k < NPIC ? NAMES[k] : "random", { "font-size": 14, "font-weight": 600 });
    const val = lab(x0 + TS + 8, y0 + 44, "", { "font-size": 14, style: muted });
    g.addEventListener("click", () => { if (k < P) { target = k; s.set(patterns[k]); mark(); measure(); draw(); } });
    thumbs.push({ g, frame, name, val });
  }
  const moreLab = lab(TX, TY + 4 * TDY + 12, "", { style: muted, "font-size": 14 });

  // traces
  const id = "hf-clip-" + (uid++);
  const defs = svg("defs", {}, plot);
  svg("rect", { x: QL, y: MT - 4, width: QR - QL, height: MB - MT + 8 }, svg("clipPath", { id: id + "a" }, defs));
  svg("rect", { x: QL, y: ET - 4, width: QR - QL, height: EB - ET + 8 }, svg("clipPath", { id: id + "b" }, defs));
  const MY = (v) => MB - (v + 0.5) / 1.5 * (MB - MT);
  const EY = (v) => EB - (Math.max(EMIN, Math.min(EMAX, v)) - EMIN) / (EMAX - EMIN) * (EB - ET);
  const QX = (t, t0) => QL + (t - t0) / SWEEPS * (QR - QL);
  const overlapLab = lab(QL, GY - 14, "", { style: muted, "font-size": 15 });
  for (const v of [-0.5, 0, 0.5, 1]) {
    svg("line", { x1: QL, x2: QR, y1: MY(v), y2: MY(v), stroke: "var(--hf-grid)" }, plot);
    lab(QL - 8, MY(v) + 5, v === 0 ? "0" : v.toFixed(1).replace("-", "−"), { "text-anchor": "end", style: muted, "font-size": 14 });
  }
  lab(QL, ET - 14, "energy per neuron E / N", { style: muted, "font-size": 15 });
  for (const v of [-0.8, -0.4, 0]) {
    svg("line", { x1: QL, x2: QR, y1: EY(v), y2: EY(v), stroke: "var(--hf-grid)" }, plot);
    lab(QL - 8, EY(v) + 5, v === 0 ? "0" : v.toFixed(1).replace("-", "−"), { "text-anchor": "end", style: muted, "font-size": 14 });
  }
  lab((QL + QR) / 2, EB + 24, `time, the last ${SWEEPS} sweeps (one sweep = ${N} updates)`, { "text-anchor": "middle", style: muted, "font-size": 14 });
  const gM = svg("g", { "clip-path": `url(#${id}a)` }, plot);
  const otherPath = svg("path", { fill: "none", stroke: "var(--hf-other)", "stroke-width": 1.2, "stroke-linejoin": "round" }, gM);
  const targetPath = svg("path", { fill: "none", stroke: "var(--hf-red)", "stroke-width": 2.6, "stroke-linejoin": "round" }, gM);
  const gE = svg("g", { "clip-path": `url(#${id}b)` }, plot);
  const energyPath = svg("path", { fill: "none", stroke: "var(--hf-teal)", "stroke-width": 2.4, "stroke-linejoin": "round" }, gE);
  const marks = svg("path", { fill: "none", stroke: "var(--hf-orange)", "stroke-width": 1.2, "stroke-dasharray": "4 4" }, plot);

  const status = html("div", "hf-status", root);
  if (get("status", true) === false) status.style.display = "none";
  const note = html("div", "hf-note", root);
  if (get("note", true) === false) note.style.display = "none";
  note.innerHTML = `${N} neurons with Hebbian couplings; the first ${NPIC} patterns are pictures and the others are random. ` +
    "Randomly chosen neurons align with their local field (T = 0) or follow the Glauber rule (T &gt; 0). The red trace is the overlap " +
    "with the pattern loaded last, the gray traces are the overlaps with the others. Dashed lines mark the moments when you changed the state.";

  const name = (k) => (k < NPIC ? NAMES[k] : `random pattern ${k + 1}`);
  let events = [];
  function mark() { events.push(time); }                           // the user changed the state: mark it on the traces

  function measure() {
    m = overlaps(patterns, s);
    e = energy(J, s) / N;
  }

  function store() {
    patterns = all.slice(0, P);
    J = hebb(patterns);
    if (target >= P) target = P - 1;
  }

  function restart() {
    store();
    s = Int8Array.from(patterns[target]);
    time = 0; trace = []; events = [];
    measure();
  }

  function advance() {
    relax(J, s, T, PER_FRAME);
    time += PER_FRAME / N;
    measure();
    trace.push([time, e, m.slice()]);
    while (trace.length && trace[0][0] < time - SWEEPS) trace.shift();
    while (events.length && events[0] < time - SWEEPS) events.shift();
  }

  function draw() {
    sP.val.textContent = P; sT.val.textContent = T.toFixed(2);
    for (let i = 0; i < N; i++) cells[i].setAttribute("fill", s[i] > 0 ? "var(--hf-ink)" : "var(--hf-paper)");
    for (let k = 0; k < NTHUMB; k++) {
      const th = thumbs[k], on = k < P;
      th.g.setAttribute("visibility", on ? "visible" : "hidden");
      th.name.setAttribute("visibility", on ? "visible" : "hidden"); th.val.setAttribute("visibility", on ? "visible" : "hidden");
      if (!on) continue;
      th.frame.setAttribute("stroke", k === target ? "var(--hf-red)" : "var(--hf-muted)");
      th.frame.setAttribute("stroke-width", k === target ? 3 : 1);
      th.val.textContent = "m = " + (m[k] < 0 ? "−" : "") + Math.abs(m[k]).toFixed(2);
    }
    moreLab.textContent = P > NTHUMB ? `and ${P - NTHUMB} more random patterns` : "";

    const t0 = Math.max(0, time - SWEEPS);
    let dT = "", dO = "", dE = "";
    for (let j = 0; j < trace.length; j++) {
      const x = QX(trace[j][0], t0).toFixed(1);
      dT += (j ? "L" : "M") + x + "," + MY(trace[j][2][target] === undefined ? 0 : trace[j][2][target]).toFixed(1);
      dE += (j ? "L" : "M") + x + "," + EY(trace[j][1]).toFixed(1);
    }
    for (let k = 0; k < P; k++) {
      if (k === target) continue;
      for (let j = 0; j < trace.length; j++) {
        const v = trace[j][2][k];
        if (v === undefined) continue;                              // this pattern was not stored yet at that time
        dO += (dO && j && trace[j - 1][2][k] !== undefined ? "L" : "M") + QX(trace[j][0], t0).toFixed(1) + "," + MY(v).toFixed(1);
      }
    }
    targetPath.setAttribute("d", dT); otherPath.setAttribute("d", dO); energyPath.setAttribute("d", dE);
    overlapLab.textContent = `overlap with each stored pattern (red: ${name(target)})`;
    let dM = "";
    for (const t of events) { const x = QX(t, t0).toFixed(1); dM += `M${x},${MT}V${MB}M${x},${ET}V${EB}`; }
    marks.setAttribute("d", dM);

    // verdict
    const mt = m[target];
    let best = 0;
    for (let k = 1; k < P; k++) if (Math.abs(m[k]) > Math.abs(m[best])) best = k;
    let v;
    if (T >= 1) v = "Above T = 1 no memory survives: thermal noise beats the couplings, and every overlap fluctuates around zero.";
    else if (mt > 0.95) v = T > 0 ? "Retrieved, with a few neurons flipped by thermal noise at any moment." : "Retrieved: the network sits in the energy minimum of the pattern.";
    else if (T === 0 && isFixedPoint(J, s)) {
      if (Math.abs(m[best]) > 0.95) v = m[best] > 0 ? `It fell into another memory, ${name(best)}.` : `It fell into the negative of ${name(best)}, which is an energy minimum too.`;
      else if (mt > 0.8) v = "Close to the pattern, with errors that will not heal: crosstalk from the other patterns holds them in place.";
      else v = "Stuck in a spurious minimum, a state that was never stored. Too many patterns, or too much damage.";
    } else v = T > 0 ? "Thermal noise: flips can raise the energy, and the overlap fluctuates." : "Relaxing: every flip lowers the energy.";
    const f = (x) => (x < 0 ? "−" : "") + Math.abs(x).toFixed(2);
    status.innerHTML = `P = ${P} patterns in N = ${N} neurons: load α = ${(P / N).toFixed(2)} &nbsp; T = ${T.toFixed(2)} &nbsp; ` +
      `overlap with ${name(target)}: ${f(mt)} &nbsp; E/N = ${f(e)}<br>${v}`;
  }

  sP.input.addEventListener("input", () => { P = +sP.input.value; store(); measure(); mark(); draw(); });
  sT.input.addEventListener("input", () => { T = +sT.input.value; draw(); });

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
    if (dark !== root.classList.contains("hf-dark")) root.classList.toggle("hf-dark", dark);
  };
  const obs = html0 && typeof MutationObserver !== "undefined" ? new MutationObserver(syncDark) : null;
  if (obs) obs.observe(html0, { attributes: true, attributeFilter: ["class"] });

  syncDark();
  restart(); draw();
  raf = requestAnimationFrame(tick);
  return () => { alive = false; cancelAnimationFrame(raf); if (obs) obs.disconnect(); if (io) io.disconnect(); };
}

export default { render };
export { N, PICTURES, pictures, makePatterns, hebb, localField, energy, overlaps, update, relax, corrupt, isFixedPoint, seeded };
