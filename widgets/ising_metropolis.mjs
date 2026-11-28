// The 2D Ising model under single-spin-flip Metropolis dynamics, running live in the browser.
//
// Units J = k_B = 1, periodic boundaries, H = -sum_<ij> s_i s_j - h sum_i s_i. One sweep is L*L attempted flips:
// pick a spin at random, compute dE = 2 s (nn + h) from its four neighbors, accept with min(1, exp(-dE / T)).
// Left: the lattice (teal up, pale down). Right: magnetization and energy per spin against sweeps, with Onsager's exact
// spontaneous magnetization (dashed) for T < T_c at h = 0.
//
// anywidget shape, export default { render({ model, el }) }, reading only model.get. No dependencies.
// Model keys, optional: fontSize (CSS size), L (lattice side, default 64), T (default 2.27), h (default 0),
// start ("random" or "up"), status and note (false hides the verdict or the description).

const TEAL = "#107895", CARDINAL = "#C8102E", ORANGE = "#e07b00";
const SVGNS = "http://www.w3.org/2000/svg";
const TC = 2 / Math.log(1 + Math.SQRT2);                             // Onsager: 2.269...

// exact spontaneous magnetization per spin at h = 0 (Onsager, Yang); zero above T_c
function onsager(T) {
  if (T >= TC) return 0;
  return Math.pow(1 - Math.pow(Math.sinh(2 / T), -4), 1 / 8);
}

// the lattice and its Metropolis kernel; E and M are kept up to date incrementally
function createIsing(L, rand = Math.random) {
  const N = L * L, s = new Int8Array(N);
  const st = { L, N, s, E: 0, M: 0, tried: 0, accepted: 0 };
  st.measure = (h) => {
    let E = 0, M = 0;
    for (let i = 0; i < L; i++) for (let j = 0; j < L; j++) {
      const v = s[i * L + j];
      E -= v * (s[i * L + (j + 1) % L] + s[((i + 1) % L) * L + j]) + h * v;   // right and down: each bond once
      M += v;
    }
    st.E = E; st.M = M;
  };
  st.fill = (mode, h) => {
    for (let k = 0; k < N; k++) s[k] = mode === "up" ? 1 : (rand() < 0.5 ? 1 : -1);
    st.measure(h);
  };
  st.flips = (n, T, h) => {
    const acc = new Float64Array(10);                                // min(1, exp(-dE/T)) for each (spin, neighbor sum)
    for (let a = 0; a < 2; a++) for (let b = 0; b < 5; b++) {
      const dE = 2 * (a ? 1 : -1) * (2 * b - 4 + h);
      acc[a * 5 + b] = dE <= 0 ? 1 : Math.exp(-dE / T);
    }
    for (let it = 0; it < n; it++) {
      const i = (rand() * L) | 0, j = (rand() * L) | 0, k = i * L + j, v = s[k];
      const nn = s[((i + 1) % L) * L + j] + s[((i + L - 1) % L) * L + j] + s[i * L + (j + 1) % L] + s[i * L + (j + L - 1) % L];
      const p = acc[(v > 0 ? 5 : 0) + (nn + 4) / 2];
      if (p >= 1 || rand() < p) { s[k] = -v; st.E += 2 * v * (nn + h); st.M -= 2 * v; st.accepted++; }
      st.tried++;
    }
  };
  return st;
}

const W = 600, H = 380, PL = 62, PR = 590, MT = 22, MB = 168, ET = 212, EB = 358, MAXP = 300;

const CSS = `
.im-root { --im-fg: #212529; --im-muted: #6c757d; --im-border: #ced4da; --im-btn: #f8f9fa; --im-card: #ffffff;
  --im-teal: ${TEAL}; --im-orange: ${ORANGE}; --im-red: ${CARDINAL}; --im-on: #e7f1f4; --im-grid: #e9ecef;
  color: var(--im-fg); background: var(--im-card); border: 1px solid var(--im-border); border-radius: 10px;
  padding: 0.7em 1em; text-align: left; line-height: 1.4; letter-spacing: normal; font-family: inherit;
  box-sizing: border-box; max-width: 100%; margin: 0.6em 0 1.2em; }
.im-root.im-dark { --im-fg: #e9ecef; --im-muted: #adb5bd; --im-border: #495057; --im-btn: #2b3035; --im-card: #1e2125;
  --im-teal: #45a9c6; --im-orange: #f59f3a; --im-red: #f05d6f; --im-on: #1f3a44; --im-grid: #343a40; }
.im-controls { display: flex; flex-wrap: wrap; align-items: center; gap: 0.4em 1.2em; margin: 0 0 0.5em; }
.im-btns { display: flex; flex-wrap: wrap; gap: 0.35em; }
.im-btn { font: inherit; color: var(--im-fg); background: var(--im-btn); border: 1px solid var(--im-border);
  border-radius: 999px; padding: 0.12em 0.75em; cursor: pointer; line-height: 1.5; margin: 0; }
.im-btn:hover { border-color: ${TEAL}; }
.im-btn.im-active { border-color: var(--im-teal); background: var(--im-on); font-weight: 600; }
.im-slider { display: flex; align-items: center; gap: 0.5em; }
.im-slider input { width: 9em; accent-color: ${TEAL}; }
.im-val { font-variant-numeric: tabular-nums; min-width: 2.6em; color: var(--im-muted); }
.im-body { display: flex; flex-wrap: wrap; gap: 0.6em 1.2em; align-items: flex-start; }
.im-left { flex: 0 1 19em; min-width: 11em; }
.im-right { flex: 1 1 22em; min-width: 15em; }
.im-lat { display: block; width: 100%; aspect-ratio: 1; image-rendering: pixelated; border: 1px solid var(--im-border);
  border-radius: 6px; }
.im-plot { display: block; width: 100%; height: auto; }
.im-plot text { font-family: inherit; fill: var(--im-fg); }
.im-status { font-weight: 600; margin: 0.4em 0 0; min-height: 2.8em; font-variant-numeric: tabular-nums; }
.im-note { color: var(--im-muted); }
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
  const root = html("div", "im-root", el);
  root.setAttribute("data-prevent-swipe", "");
  root.style.fontSize = get("fontSize", "15px");

  const L = Math.max(8, Math.min(160, Math.round(+get("L", 64)) || 64));
  let T = Math.max(0.5, Math.min(5, +get("T", 2.27) || 2.27)), h = Math.max(-1, Math.min(1, +get("h", 0) || 0));
  const ising = createIsing(L);
  ising.fill(get("start", "random") === "up" ? "up" : "random", h);

  // controls
  const controls = html("div", "im-controls", root);
  const slider = (label, min, max, step, value) => {
    const box = html("label", "im-slider", controls);
    html("span", null, box).innerHTML = label;
    const input = html("input", null, box); input.type = "range"; input.min = min; input.max = max; input.step = step; input.value = value;
    const val = html("span", "im-val", box);
    input.addEventListener("change", () => input.blur());
    return { input, val };
  };
  const sT = slider("temperature T", 0.5, 5, 0.01, T), sH = slider("field h", -1, 1, 0.02, h);
  const btns = html("div", "im-btns", controls);
  const button = (text, fn) => {
    const b = html("button", "im-btn", btns, text); b.type = "button";
    b.addEventListener("click", () => { b.blur(); fn(); });
    return b;
  };
  button("T_c", () => { T = +TC.toFixed(2); sT.input.value = T; resetStats(); }).innerHTML = "T<sub>c</sub>";
  button("random", () => { ising.fill("random", h); clearTrace(); });
  button("all up", () => { ising.fill("up", h); clearTrace(); });
  const SPEEDS = [1, 4, 16];
  let speed = 1, running = true;
  const bSpeed = button("speed ×1", () => { speed = SPEEDS[(SPEEDS.indexOf(speed) + 1) % SPEEDS.length]; bSpeed.textContent = `speed ×${speed}`; });
  const bRun = button("pause", () => { running = !running; bRun.textContent = running ? "pause" : "run"; bRun.classList.toggle("im-active", !running); });

  // lattice and traces
  const body = html("div", "im-body", root);
  const canvas = html("canvas", "im-lat", html("div", "im-left", body));
  canvas.width = L; canvas.height = L;
  canvas.setAttribute("role", "img"); canvas.setAttribute("aria-label", "the spin lattice: one square per spin");
  const ctx = canvas.getContext("2d"), img = ctx.createImageData(L, L);

  const plot = svg("svg", { viewBox: `0 0 ${W} ${H}`, class: "im-plot", role: "img",
    "aria-label": "magnetization per spin and energy per spin against Monte Carlo sweeps" }, html("div", "im-right", body));
  const lab = (x, y, s, o = {}) => { const t = svg("text", Object.assign({ x, y, "font-size": 16 }, o), plot); t.textContent = s; return t; };
  const muted = "fill: var(--im-muted)";
  const frame = (top, bot) => {
    svg("rect", { x: PL, y: top, width: PR - PL, height: bot - top, fill: "none", stroke: "var(--im-grid)" }, plot);
  };
  frame(MT, MB); frame(ET, EB);
  const YM = (m) => MB - (m + 1) / 2 * (MB - MT);
  svg("line", { x1: PL, x2: PR, y1: YM(0), y2: YM(0), stroke: "var(--im-grid)" }, plot);
  for (const m of [-1, 0, 1]) lab(PL - 8, YM(m) + 5, m, { "text-anchor": "end", style: muted });
  lab(16, (MT + MB) / 2, "m = M / N", { "text-anchor": "middle", transform: `rotate(-90 16 ${(MT + MB) / 2})` });
  lab(16, (ET + EB) / 2, "E / N", { "text-anchor": "middle", transform: `rotate(-90 16 ${(ET + EB) / 2})` });
  lab(PR, EB + 19, "Monte Carlo sweeps →", { "text-anchor": "end", style: muted });
  const eTop = lab(PL - 8, ET + 5, "0", { "text-anchor": "end", style: muted });
  const eBot = lab(PL - 8, EB + 5, "", { "text-anchor": "end", style: muted });
  const exact = [1, -1].map(() => svg("line", { x1: PL, x2: PR, stroke: "var(--im-muted)", "stroke-width": 1.5, "stroke-dasharray": "6 5" }, plot));
  const exactLab = lab(PR - 6, 0, "Onsager", { "text-anchor": "end", style: muted, "font-size": 14 });
  const pM = svg("path", { fill: "none", stroke: "var(--im-teal)", "stroke-width": 2, "stroke-linejoin": "round" }, plot);
  const pE = svg("path", { fill: "none", stroke: "var(--im-orange)", "stroke-width": 2, "stroke-linejoin": "round" }, plot);

  const status = html("div", "im-status", root);
  if (get("status", true) === false) status.style.display = "none";
  const note = html("div", "im-note", root);
  if (get("note", true) === false) note.style.display = "none";
  note.innerHTML = `${L} × ${L} spins, periodic boundaries, J = k<sub>B</sub> = 1. One sweep is ${L * L} attempted flips, each accepted ` +
    "with probability min(1, e<sup>−ΔE/T</sup>). Dashed: Onsager's exact magnetization of the infinite lattice.";

  const mBuf = [], eBuf = [];
  let sweeps = 0, absSum = 0, nAvg = 0;
  function resetStats() { ising.tried = 0; ising.accepted = 0; absSum = 0; nAvg = 0; }
  function clearTrace() { mBuf.length = 0; eBuf.length = 0; sweeps = 0; resetStats(); }

  function draw() {
    // lattice
    const dark = root.classList.contains("im-dark");
    const up = dark ? [69, 169, 198] : [16, 120, 149], dn = dark ? [43, 48, 53] : [233, 236, 239];
    const d = img.data, s = ising.s;
    for (let k = 0; k < s.length; k++) {
      const c = s[k] > 0 ? up : dn;
      d[4 * k] = c[0]; d[4 * k + 1] = c[1]; d[4 * k + 2] = c[2]; d[4 * k + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);

    // traces
    const eMin = -(2 + Math.abs(h)) - 0.1, YE = (e) => EB - (Math.max(eMin, Math.min(0, e)) - eMin) / (0 - eMin) * (EB - ET);
    eBot.textContent = (eMin + 0.1).toFixed(Math.abs(h) > 0 ? 1 : 0);
    eTop.textContent = "0";
    let dm = "", de = "";
    for (let i = 0; i < mBuf.length; i++) {
      const x = (PL + i / (MAXP - 1) * (PR - PL)).toFixed(1), c = i ? "L" : "M";
      dm += c + x + "," + YM(mBuf[i]).toFixed(1); de += c + x + "," + YE(eBuf[i]).toFixed(1);
    }
    pM.setAttribute("d", dm); pE.setAttribute("d", de);
    const m0 = h === 0 ? onsager(T) : 0;
    exact.forEach((ln, i) => {
      ln.style.display = m0 > 0 ? "" : "none";
      const y = YM(i ? -m0 : m0); ln.setAttribute("y1", y); ln.setAttribute("y2", y);
    });
    exactLab.style.display = m0 > 0 && m0 < 0.93 ? "" : "none";
    exactLab.setAttribute("y", YM(m0) - 6);

    // readouts and verdict
    sT.val.textContent = T.toFixed(2); sH.val.textContent = h.toFixed(2);
    const acc = ising.tried ? 100 * ising.accepted / ising.tried : 0, am = nAvg ? absSum / nAvg : Math.abs(ising.M / ising.N);
    let v;
    if (h !== 0) v = `The field favors ${h > 0 ? "up" : "down"} spins: no sharp transition, m follows the field.`;
    else if (T < TC - 0.15) v = `Below T<sub>c</sub>: domains grow until one sign wins. Onsager: |m| = ${m0.toFixed(3)}.`;
    else if (T <= TC + 0.15) v = "Near T<sub>c</sub> ≈ 2.27: clusters of every size, and m drifts slowly (critical slowing down).";
    else v = "Above T<sub>c</sub>: only short-range order, and m fluctuates around zero.";
    status.innerHTML = `sweep ${sweeps} &nbsp; ⟨|m|⟩ = ${am.toFixed(3)} &nbsp; accepted ${acc.toFixed(0)}%<br>${v}`;
  }

  sT.input.addEventListener("input", () => { T = +sT.input.value; resetStats(); if (!running) draw(); });
  sH.input.addEventListener("input", () => { h = +sH.input.value; ising.measure(h); resetStats(); if (!running) draw(); });

  // run only while on screen: a page can hold several widgets, and a deck keeps hidden slides in the DOM
  let visible = true, raf = 0, alive = true;
  const io = typeof IntersectionObserver !== "undefined"
    ? new IntersectionObserver((entries) => { visible = entries[entries.length - 1].isIntersecting; }) : null;
  if (io) io.observe(root);
  function tick() {
    if (!alive) return;
    if (running && visible) {
      for (let k = 0; k < speed; k++) {
        ising.flips(ising.N, T, h);
        sweeps++;
        const m = ising.M / ising.N;
        mBuf.push(m); eBuf.push(ising.E / ising.N); absSum += Math.abs(m); nAvg++;
        if (mBuf.length > MAXP) { mBuf.shift(); eBuf.shift(); }
      }
      draw();
    }
    raf = requestAnimationFrame(tick);
  }

  const html0 = typeof document !== "undefined" ? document.documentElement : null;
  const syncDark = () => {
    const dark = !!html0 && html0.classList.contains("dark");
    if (dark !== root.classList.contains("im-dark")) { root.classList.toggle("im-dark", dark); draw(); }
  };
  const obs = html0 && typeof MutationObserver !== "undefined" ? new MutationObserver(syncDark) : null;
  if (obs) obs.observe(html0, { attributes: true, attributeFilter: ["class"] });

  syncDark();
  draw();
  raf = requestAnimationFrame(tick);
  return () => { alive = false; cancelAnimationFrame(raf); if (obs) obs.disconnect(); if (io) io.disconnect(); };
}

export default { render };
export { createIsing, onsager, TC };
