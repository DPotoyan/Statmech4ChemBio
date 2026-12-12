// Kadanoff block spins on a live 2D Ising simulation: the renormalization-group flow, seen by zooming out.
//
// Units J = k_B = 1, periodic boundaries, H = -sum_<ij> s_i s_j. A 729 x 729 lattice (729 = 3^6) is updated with Wolff
// cluster flips, which do not slow down at T_c the way single-spin flips do. Each frame the lattice is blocked twice
// by the majority rule on 3 x 3 blocks: 729 -> 243 -> 81. Three panels show an 81 x 81 window of the spins,
// of the lattice blocked once and of the lattice blocked twice, all at the same pixel size, so that each panel is the
// previous one seen from three times farther away. The plot gives the nearest-neighbor correlation at every level,
// a stand-in for the effective coupling: it rises under blocking below T_c, falls above, and stays put at T_c.
//
// anywidget shape, export default { render({ model, el }) }, reading only model.get. No dependencies.
// Model keys, optional: fontSize (CSS size), T (temperature in J/k_B, default T_c = 2.269),
// status and note (false hides the verdict or the description).

const TEAL = "#107895", CARDINAL = "#C8102E", ORANGE = "#e07b00";
const SVGNS = "http://www.w3.org/2000/svg";
const TC = 2 / Math.log(1 + Math.SQRT2);                             // Onsager: 2.269...
const B = 3, SIDE = 729, VIEW = 81, LEVELS = 3;                      // scale factor, lattice side, panel side, levels 0..2

// a small seeded generator (mulberry32), for reproducible tests
function seeded(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// the lattice and its Wolff kernel; M is kept up to date incrementally
function createLattice(L, rand = Math.random) {
  const N = L * L, s = new Int8Array(N).fill(1), stack = new Int32Array(N);
  const st = { L, N, s, M: N, flipped: 0 };
  st.fill = (mode) => {
    let M = 0;
    for (let k = 0; k < N; k++) { s[k] = mode === "random" ? (rand() < 0.5 ? 1 : -1) : 1; M += s[k]; }
    st.M = M; st.flipped = 0;
  };
  // grow one cluster from a random seed and flip it; aligned neighbors join with probability 1 - exp(-2K)
  st.cluster = (K) => {
    const p = 1 - Math.exp(-2 * K), k0 = (rand() * N) | 0, s0 = s[k0];
    s[k0] = -s0; stack[0] = k0;                                      // flip on the way: a flipped spin cannot join twice
    let top = 1, size = 1;
    while (top > 0) {
      const k = stack[--top], j = k % L;
      const r = j + 1 < L ? k + 1 : k + 1 - L, l = j > 0 ? k - 1 : k - 1 + L;
      const d = k + L < N ? k + L : k + L - N, u = k >= L ? k - L : k - L + N;
      if (s[r] === s0 && rand() < p) { s[r] = -s0; stack[top++] = r; size++; }
      if (s[l] === s0 && rand() < p) { s[l] = -s0; stack[top++] = l; size++; }
      if (s[d] === s0 && rand() < p) { s[d] = -s0; stack[top++] = d; size++; }
      if (s[u] === s0 && rand() < p) { s[u] = -s0; stack[top++] = u; size++; }
    }
    st.M -= 2 * s0 * size; st.flipped += size;
    return size;
  };
  // flip clusters until n spins have been flipped (n = N is one lattice sweep's worth)
  st.sweep = (K, n = N) => { let f = 0; while (f < n) f += st.cluster(K); return f; };
  return st;
}

// majority-rule block spins: one spin for each b x b block of an L x L lattice (b odd, so there are no ties)
function blockSpins(s, L, b = B, out) {
  const Lb = L / b;
  if (!Number.isInteger(Lb) || b % 2 === 0) throw new Error("block size must be odd and divide the lattice side");
  if (!out) out = new Int8Array(Lb * Lb);
  for (let I = 0; I < Lb; I++) for (let J = 0; J < Lb; J++) {
    let sum = 0;
    for (let a = 0; a < b; a++) { const row = (I * b + a) * L + J * b; for (let c = 0; c < b; c++) sum += s[row + c]; }
    out[I * Lb + J] = sum > 0 ? 1 : -1;
  }
  return out;
}

// nearest-neighbor correlation <s_i s_j>, averaged over all 2 L^2 bonds of a periodic L x L lattice
function nnCorrelation(s, L) {
  const N = L * L;
  let sum = 0;
  for (let k = 0; k < N; k++) {
    const r = (k + 1) % L ? k + 1 : k + 1 - L, d = k + L < N ? k + L : k + L - N;
    sum += s[k] * (s[r] + s[d]);
  }
  return sum / (2 * N);
}

// complete elliptic integral of the first kind K(k), by the arithmetic-geometric mean
function ellipK(k) {
  let a = 1, b = Math.sqrt(1 - k * k);
  for (let i = 0; i < 60 && Math.abs(a - b) > 1e-15 * a; i++) { const m = (a + b) / 2; b = Math.sqrt(a * b); a = m; }
  return Math.PI / (2 * a);
}

// exact nearest-neighbor correlation of the infinite square lattice: minus half of Onsager's energy per spin
function nnExact(T) {
  const K = 1 / T, th = Math.tanh(2 * K);
  const k = Math.min(2 * Math.sinh(2 * K) / Math.cosh(2 * K) ** 2, 1 - 1e-13);
  return 0.5 / th * (1 + 2 / Math.PI * (2 * th * th - 1) * ellipK(k));
}

// exact correlation length of the infinite square lattice above T_c, in lattice spacings: 1 / xi = ln coth K - 2K
function xiAbove(T) {
  if (T <= TC) return Infinity;
  const K = 1 / T;
  return 1 / (Math.log(1 / Math.tanh(K)) - 2 * K);
}

// which way does the flow run? d is the correlation after two blockings minus that of the spins. On this lattice
// d = 0.03 +- 0.02 at T_c, 0.09 at 0.995 T_c and -0.06 at 1.005 T_c (measured), so the window below separates them
function flowVerdict(d) { return d > 0.065 ? "ordered" : d < -0.02 ? "disordered" : "critical"; }

const W = 330, H = 292, PL = 56, PR = 322, PT = 34, PB = 226;

const CSS = `
.bs-root { --bs-fg: #212529; --bs-muted: #6c757d; --bs-border: #ced4da; --bs-btn: #f8f9fa; --bs-card: #ffffff;
  --bs-teal: ${TEAL}; --bs-orange: ${ORANGE}; --bs-red: ${CARDINAL}; --bs-on: #e7f1f4; --bs-grid: #e9ecef;
  color: var(--bs-fg); background: var(--bs-card); border: 1px solid var(--bs-border); border-radius: 10px;
  padding: 0.7em 1em; text-align: left; line-height: 1.4; letter-spacing: normal; font-family: inherit;
  box-sizing: border-box; max-width: 100%; margin: 0.6em 0 1.2em; }
.bs-root.bs-dark { --bs-fg: #e9ecef; --bs-muted: #adb5bd; --bs-border: #495057; --bs-btn: #2b3035; --bs-card: #1e2125;
  --bs-teal: #45a9c6; --bs-orange: #f59f3a; --bs-red: #f05d6f; --bs-on: #1f3a44; --bs-grid: #343a40; }
.bs-controls { display: flex; flex-wrap: wrap; align-items: center; gap: 0.4em 1.2em; margin: 0 0 0.5em; }
.bs-btns { display: flex; flex-wrap: wrap; gap: 0.35em; }
.bs-btn { font: inherit; color: var(--bs-fg); background: var(--bs-btn); border: 1px solid var(--bs-border);
  border-radius: 999px; padding: 0.12em 0.75em; cursor: pointer; line-height: 1.5; margin: 0; }
.bs-btn:hover { border-color: ${TEAL}; }
.bs-btn.bs-active { border-color: var(--bs-teal); background: var(--bs-on); font-weight: 600; }
.bs-slider { display: flex; align-items: center; gap: 0.5em; }
.bs-slider input { width: 12em; accent-color: ${TEAL}; }
.bs-val { font-variant-numeric: tabular-nums; min-width: 9.5em; color: var(--bs-muted); }
.bs-body { display: flex; flex-wrap: wrap; gap: 0.6em 0.9em; align-items: flex-start; }
.bs-panel { flex: 1 1 8.5em; min-width: 7.5em; max-width: 21em; }
.bs-chart { flex: 1.3 1 12em; min-width: 11em; max-width: 26em; }
.bs-frame { position: relative; line-height: 0; }
.bs-lat { display: block; width: 100%; aspect-ratio: 1; image-rendering: pixelated; border: 1px solid var(--bs-border);
  border-radius: 4px; box-sizing: border-box; }
.bs-prev { position: absolute; left: 0; top: 0; width: 33.333%; height: 33.333%; border: 2px solid var(--bs-red);
  border-radius: 4px 0 0 0; box-sizing: border-box; pointer-events: none; }
.bs-cap { font-size: 0.82em; color: var(--bs-muted); margin: 0.25em 0 0; line-height: 1.3; }
.bs-cap b { color: var(--bs-fg); font-weight: 600; }
.bs-plot { display: block; width: 100%; height: auto; }
.bs-plot text { font-family: inherit; fill: var(--bs-fg); }
.bs-status { font-weight: 600; margin: 0.4em 0 0; min-height: 2.8em; font-variant-numeric: tabular-nums; }
.bs-note { color: var(--bs-muted); }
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
  const now = () => (typeof performance !== "undefined" ? performance.now() : Date.now());

  const style = html("style", null, el); style.textContent = CSS;
  const root = html("div", "bs-root", el);
  root.setAttribute("data-prevent-swipe", "");
  root.style.fontSize = get("fontSize", "15px");

  const RMIN = 0.8, RMAX = 1.25;                                     // slider range of T / T_c
  let ratio = Math.max(RMIN, Math.min(RMAX, (+get("T", TC) || TC) / TC));
  const lat = createLattice(SIDE);
  const sides = [SIDE, SIDE / B, SIDE / B / B];                      // 729, 243, 81
  const lev = [lat.s, new Int8Array(sides[1] ** 2), new Int8Array(sides[2] ** 2)];

  // controls
  const controls = html("div", "bs-controls", root);
  const box = html("label", "bs-slider", controls);
  html("span", null, box).innerHTML = "T / T<sub>c</sub>";
  const input = html("input", null, box);
  input.type = "range"; input.min = RMIN; input.max = RMAX; input.step = 0.005; input.value = ratio;
  const ticksId = "bs-ticks-" + Math.random().toString(36).slice(2, 8);
  const ticks = html("datalist", null, box); ticks.id = ticksId;
  html("option", null, ticks).value = 1;                             // a tick on the slider at T_c
  input.setAttribute("list", ticksId);
  const val = html("span", "bs-val", box);
  input.addEventListener("change", () => input.blur());
  const btns = html("div", "bs-btns", controls);
  const button = (label, fn) => {
    const b = html("button", "bs-btn", btns); b.type = "button"; b.innerHTML = label;
    b.addEventListener("click", () => { b.blur(); fn(); });
    return b;
  };
  const setRatio = (r) => { ratio = r; input.value = r; if (!running) draw(); };
  let running = true;
  button("0.97 T<sub>c</sub>", () => setRatio(0.97));
  button("T<sub>c</sub>", () => setRatio(1));
  button("1.03 T<sub>c</sub>", () => setRatio(1.03));
  button("restart", () => { lat.fill("up"); smooth = null; gauge = 1; measure(); draw(); });
  const bRun = button("pause", () => { running = !running; bRun.textContent = running ? "pause" : "run"; bRun.classList.toggle("bs-active", !running); });

  // three panels at the same pixel size, and the plot
  const body = html("div", "bs-body", root);
  const caps = [`<b>spins</b><br>${VIEW} × ${VIEW} of ${SIDE} × ${SIDE}`, "<b>blocked once</b><br>1 pixel = 3 × 3 spins",
    "<b>blocked twice</b><br>1 pixel = 9 × 9 spins"];
  const panels = caps.map((cap, n) => {
    const panel = html("div", "bs-panel", body), frame = html("div", "bs-frame", panel);
    const canvas = html("canvas", "bs-lat", frame);
    canvas.width = VIEW; canvas.height = VIEW;
    canvas.setAttribute("role", "img");
    canvas.setAttribute("aria-label", n ? `the lattice after ${n} block-spin step${n > 1 ? "s" : ""}` : "a window of the spin lattice");
    if (n) html("div", "bs-prev", frame).title = "the area shown in the panel to the left";
    html("div", "bs-cap", panel).innerHTML = cap;
    const ctx = canvas.getContext("2d");
    return { ctx, img: ctx.createImageData(VIEW, VIEW) };
  });

  const plot = svg("svg", { viewBox: `0 0 ${W} ${H}`, class: "bs-plot", role: "img",
    "aria-label": "nearest-neighbor correlation of the spins and of the block spins against block size" }, html("div", "bs-chart", body));
  const lab = (x, y, s, o = {}) => { const t = svg("text", Object.assign({ x, y, "font-size": 16 }, o), plot); t.textContent = s; return t; };
  const muted = "fill: var(--bs-muted)";
  const X = (n) => PL + 30 + n * (PR - PL - 60) / (LEVELS - 1), Y = (u) => PB - Math.max(0, Math.min(1, u)) * (PB - PT);
  svg("rect", { x: PL, y: PT, width: PR - PL, height: PB - PT, fill: "none", stroke: "var(--bs-grid)" }, plot);
  svg("line", { x1: PL, x2: PR, y1: Y(0.5), y2: Y(0.5), stroke: "var(--bs-grid)" }, plot);
  for (const u of [0, 0.5, 1]) lab(PL - 8, Y(u) + 5, u, { "text-anchor": "end", style: muted });
  for (let n = 0; n < LEVELS; n++) lab(X(n), PB + 21, B ** n, { "text-anchor": "middle", style: muted });
  lab((PL + PR) / 2, PB + 48, "block size (spins per side)", { "text-anchor": "middle" });
  lab(18, (PT + PB) / 2, "correlation ⟨S S′⟩", { "text-anchor": "middle", transform: `rotate(-90 18 ${(PT + PB) / 2})` });
  const diamond = (x, y, r) => `M${x - r},${y}L${x},${y - r}L${x + r},${y}L${x},${y + r}Z`;
  svg("path", { d: diamond(PL + 8, PT - 14, 6), fill: "none", stroke: "var(--bs-orange)", "stroke-width": 2 }, plot);
  lab(PL + 20, PT - 9, "exact for the spins (Onsager)", { style: muted, "font-size": 15 });
  const line = svg("path", { fill: "none", stroke: "var(--bs-teal)", "stroke-width": 2.5, "stroke-linejoin": "round" }, plot);
  const dots = [];
  for (let n = 0; n < LEVELS; n++) dots.push(svg("circle", { r: 5.5, cx: X(n), cy: Y(0), fill: "var(--bs-teal)" }, plot));
  const exact = svg("path", { fill: "none", stroke: "var(--bs-orange)", "stroke-width": 2.5 }, plot);

  const status = html("div", "bs-status", root);
  if (get("status", true) === false) status.style.display = "none";
  const note = html("div", "bs-note", root);
  if (get("note", true) === false) note.style.display = "none";
  note.innerHTML = `A ${SIDE} × ${SIDE} Ising lattice with periodic boundaries, J = k<sub>B</sub> = 1, updated by Wolff cluster flips. ` +
    "A block spin is the majority of its 3 × 3 block. Every panel shows 81 × 81 cells, and the red square marks the area of the " +
    "panel to its left. The plot is the nearest-neighbor correlation at each level, averaged over recent frames. " +
    "The majority spin is always drawn in teal.";

  let smooth = null, gauge = 1;                                      // running averages; which spin value is drawn in teal
  function measure() {
    for (let n = 1; n < LEVELS; n++) blockSpins(lev[n - 1], sides[n - 1], B, lev[n]);
    const u = lev.map((s, n) => nnCorrelation(s, sides[n]));
    if (!smooth) smooth = u; else for (let n = 0; n < LEVELS; n++) smooth[n] += 0.05 * (u[n] - smooth[n]);
    const m = lat.M / lat.N;                                         // follow the majority, with hysteresis so nothing flashes
    if (Math.abs(m) > 0.05) gauge = m > 0 ? 1 : -1;
  }

  function draw() {
    const dark = root.classList.contains("bs-dark");
    const up = dark ? [69, 169, 198] : [16, 120, 149], dn = dark ? [43, 48, 53] : [233, 236, 239];
    panels.forEach(({ ctx, img }, n) => {
      const d = img.data, s = lev[n], Ln = sides[n];
      for (let i = 0; i < VIEW; i++) for (let j = 0; j < VIEW; j++) {
        const c = s[i * Ln + j] * gauge > 0 ? up : dn, q = 4 * (i * VIEW + j);
        d[q] = c[0]; d[q + 1] = c[1]; d[q + 2] = c[2]; d[q + 3] = 255;
      }
      ctx.putImageData(img, 0, 0);
    });

    const T = ratio * TC, u = smooth || [1, 1, 1];
    let dpath = "";
    for (let n = 0; n < LEVELS; n++) {
      dpath += (n ? "L" : "M") + X(n).toFixed(1) + "," + Y(u[n]).toFixed(1);
      dots[n].setAttribute("cy", Y(u[n]).toFixed(1));
    }
    line.setAttribute("d", dpath);
    exact.setAttribute("d", diamond(X(0), +Y(nnExact(T)).toFixed(1), 8));

    val.textContent = `${ratio.toFixed(3)}  (T = ${T.toFixed(3)})`;
    const kind = flowVerdict(u[LEVELS - 1] - u[0]);
    let v;
    if (kind === "ordered") v = "The correlation rises with each blocking: from farther away the system looks colder. Flow to the ordered fixed point.";
    else if (kind === "disordered") v = "The correlation falls with each blocking: from farther away the system looks hotter. Flow to the disordered fixed point.";
    else v = "The correlation barely changes from level to level: the picture is scale invariant. This is the critical fixed point.";
    const xi = xiAbove(T);
    const xiText = !isFinite(xi) ? "" : ` &nbsp; ξ = ${xi < 100 ? xi.toFixed(1) : xi.toFixed(0)} spins`;
    status.innerHTML = `sweep ${(lat.flipped / lat.N).toFixed(0)} &nbsp; ⟨S S′⟩ by level: ${u.map((x) => x.toFixed(3)).join(" → ")}${xiText}<br>${v}`;
  }

  input.addEventListener("input", () => { ratio = +input.value; if (!running) draw(); });

  // run only while on screen: a page can hold several widgets, and a deck keeps hidden slides in the DOM
  let visible = true, raf = 0, alive = true;
  const io = typeof IntersectionObserver !== "undefined"
    ? new IntersectionObserver((entries) => { visible = entries[entries.length - 1].isIntersecting; }) : null;
  if (io) io.observe(root);
  function tick() {
    if (!alive) return;
    if (running && visible) {
      const K = 1 / (ratio * TC), t0 = now(), budget = lat.N / 3;    // a third of a sweep per frame, or 10 ms
      let f = 0;
      do { f += lat.cluster(K); } while (f < budget && now() - t0 < 10);
      measure();
      draw();
    }
    raf = requestAnimationFrame(tick);
  }

  const html0 = typeof document !== "undefined" ? document.documentElement : null;
  const syncDark = () => {
    const dark = !!html0 && html0.classList.contains("dark");
    if (dark !== root.classList.contains("bs-dark")) { root.classList.toggle("bs-dark", dark); draw(); }
  };
  const obs = html0 && typeof MutationObserver !== "undefined" ? new MutationObserver(syncDark) : null;
  if (obs) obs.observe(html0, { attributes: true, attributeFilter: ["class"] });

  syncDark();
  measure();
  draw();
  raf = requestAnimationFrame(tick);
  return () => { alive = false; cancelAnimationFrame(raf); if (obs) obs.disconnect(); if (io) io.disconnect(); };
}

export default { render };
export { createLattice, blockSpins, nnCorrelation, nnExact, ellipK, xiAbove, flowVerdict, seeded, TC };
