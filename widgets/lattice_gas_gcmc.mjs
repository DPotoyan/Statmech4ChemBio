// Grand canonical Monte Carlo of a lattice gas on an adsorbing surface, running live in the browser.
//
// Each of the M = L*L sites is empty or holds one molecule. Units of k_B T: bmu = (mu - eps) / kT is the chemical
// potential of the gas measured from the binding energy of a site, and bw = w / kT is an optional attraction between
// molecules on neighboring sites (energy -w per occupied pair, periodic boundaries). One move picks a site at random:
// an empty site is filled with probability min(1, e^{g}) and an occupied one emptied with probability min(1, e^{-g}),
// where g = bmu + bw * (occupied neighbors). One sweep is M attempted moves.
// Left: the surface (teal occupied, pale empty). Right, top: the coverage against the chemical potential, with the
// Langmuir isotherm 1 / (1 + e^{-bmu}) of independent sites and the points measured so far. Right, bottom: the running
// histogram of the particle number N, with the binomial prediction of independent sites (mean M theta, variance
// M theta (1 - theta)).
//
// anywidget shape, export default { render({ model, el }) }, reading only model.get. No dependencies.
// Model keys, optional: fontSize (CSS size), L (lattice side, default 40), mu (starting (mu - eps)/kT, default -1),
// w (starting attraction w/kT, default 0), status and note (false hides the verdict or the description).

const TEAL = "#107895", CARDINAL = "#C8102E", ORANGE = "#e07b00";
const SVGNS = "http://www.w3.org/2000/svg";

// Langmuir coverage of independent sites
function langmuir(bmu) {
  return 1 / (1 + Math.exp(-bmu));
}

// the lattice and its grand canonical Metropolis kernel; N is kept up to date incrementally
function createLatticeGas(L, rand = Math.random) {
  const M = L * L, s = new Uint8Array(M);
  const st = { L, M, s, N: 0, tried: 0, accepted: 0 };
  st.fill = (mode) => {
    s.fill(mode === "full" ? 1 : 0);
    st.N = mode === "full" ? M : 0;
  };
  st.moves = (n, bmu, bw = 0) => {
    const acc = new Float64Array(10);                                // acceptance for each (occupied?, occupied neighbors)
    for (let nn = 0; nn < 5; nn++) {
      const g = bmu + bw * nn;                                       // gain, in kT, from filling this site
      acc[nn] = g >= 0 ? 1 : Math.exp(g);                            // insertion
      acc[5 + nn] = g <= 0 ? 1 : Math.exp(-g);                       // deletion
    }
    for (let it = 0; it < n; it++) {
      const i = (rand() * L) | 0, j = (rand() * L) | 0, k = i * L + j, o = s[k];
      let nn = 0;
      if (bw !== 0) nn = s[((i + 1) % L) * L + j] + s[((i + L - 1) % L) * L + j] + s[i * L + (j + 1) % L] + s[i * L + (j + L - 1) % L];
      const p = acc[o * 5 + nn];
      if (p >= 1 || rand() < p) { s[k] = 1 - o; st.N += o ? -1 : 1; st.accepted++; }
      st.tried++;
    }
  };
  return st;
}

const W = 600, H = 400, PL = 62, PR = 590, IT = 20, IB = 168, HT = 226, HB = 352;
const MUMIN = -6, MUMAX = 6, NBIN = 41, NKEEP = 4000, BURN = 12;

const CSS = `
.lg-root { --lg-fg: #212529; --lg-muted: #6c757d; --lg-border: #ced4da; --lg-btn: #f8f9fa; --lg-card: #ffffff;
  --lg-teal: ${TEAL}; --lg-orange: ${ORANGE}; --lg-red: ${CARDINAL}; --lg-on: #e7f1f4; --lg-grid: #e9ecef;
  color: var(--lg-fg); background: var(--lg-card); border: 1px solid var(--lg-border); border-radius: 10px;
  padding: 0.7em 1em; text-align: left; line-height: 1.4; letter-spacing: normal; font-family: inherit;
  box-sizing: border-box; max-width: 100%; margin: 0.6em 0 1.2em; }
.lg-root.lg-dark { --lg-fg: #e9ecef; --lg-muted: #adb5bd; --lg-border: #495057; --lg-btn: #2b3035; --lg-card: #1e2125;
  --lg-teal: #45a9c6; --lg-orange: #f59f3a; --lg-red: #f05d6f; --lg-on: #1f3a44; --lg-grid: #343a40; }
.lg-controls { display: flex; flex-wrap: wrap; align-items: center; gap: 0.4em 1.2em; margin: 0 0 0.5em; }
.lg-btns { display: flex; flex-wrap: wrap; gap: 0.35em; }
.lg-btn { font: inherit; color: var(--lg-fg); background: var(--lg-btn); border: 1px solid var(--lg-border);
  border-radius: 999px; padding: 0.12em 0.75em; cursor: pointer; line-height: 1.5; margin: 0; }
.lg-btn:hover { border-color: ${TEAL}; }
.lg-btn.lg-active { border-color: var(--lg-teal); background: var(--lg-on); font-weight: 600; }
.lg-slider { display: flex; align-items: center; gap: 0.5em; }
.lg-slider input { width: 9em; accent-color: ${TEAL}; }
.lg-val { font-variant-numeric: tabular-nums; min-width: 2.8em; color: var(--lg-muted); }
.lg-body { display: flex; flex-wrap: wrap; gap: 0.6em 1.2em; align-items: flex-start; }
.lg-left { flex: 0 1 19em; min-width: 11em; }
.lg-right { flex: 1 1 22em; min-width: 15em; }
.lg-lat { display: block; width: 100%; aspect-ratio: 1; image-rendering: pixelated; border: 1px solid var(--lg-border);
  border-radius: 6px; }
.lg-plot { display: block; width: 100%; height: auto; }
.lg-plot text { font-family: inherit; fill: var(--lg-fg); }
.lg-status { font-weight: 600; margin: 0.4em 0 0; min-height: 2.8em; font-variant-numeric: tabular-nums; }
.lg-note { color: var(--lg-muted); }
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
  const num = (k, d, lo, hi) => { const v = +get(k, d); return Math.max(lo, Math.min(hi, Number.isFinite(v) ? v : d)); };

  const style = html("style", null, el); style.textContent = CSS;
  const root = html("div", "lg-root", el);
  root.setAttribute("data-prevent-swipe", "");
  root.style.fontSize = get("fontSize", "15px");

  const L = Math.round(num("L", 40, 8, 120));
  let bmu = num("mu", -1, MUMIN, MUMAX), bw = num("w", 0, 0, 2.5);
  const gas = createLatticeGas(L), M = gas.M;

  // controls
  const controls = html("div", "lg-controls", root);
  const slider = (label, min, max, step, value) => {
    const box = html("label", "lg-slider", controls);
    html("span", null, box).innerHTML = label;
    const input = html("input", null, box); input.type = "range"; input.min = min; input.max = max; input.step = step; input.value = value;
    const val = html("span", "lg-val", box);
    input.addEventListener("change", () => input.blur());
    return { input, val };
  };
  const sMu = slider("chemical potential (μ − ε)/k<sub>B</sub>T", MUMIN, MUMAX, 0.05, bmu);
  const sW = slider("attraction w/k<sub>B</sub>T", 0, 2.5, 0.05, bw);
  const btns = html("div", "lg-btns", controls);
  const button = (text, fn) => {
    const b = html("button", "lg-btn", btns, text); b.type = "button";
    b.addEventListener("click", () => { b.blur(); fn(); });
    return b;
  };
  button("empty", () => { gas.fill("empty"); resetStats(); });
  button("full", () => { gas.fill("full"); resetStats(); });
  button("clear points", () => { points.length = 0; if (!running) draw(); });
  const SPEEDS = [1, 4, 16];
  let speed = 1, running = true;
  const bSpeed = button("speed ×1", () => { speed = SPEEDS[(SPEEDS.indexOf(speed) + 1) % SPEEDS.length]; bSpeed.textContent = `speed ×${speed}`; });
  const bRun = button("pause", () => { running = !running; bRun.textContent = running ? "pause" : "run"; bRun.classList.toggle("lg-active", !running); });

  // surface and plots
  const body = html("div", "lg-body", root);
  const canvas = html("canvas", "lg-lat", html("div", "lg-left", body));
  canvas.width = L; canvas.height = L;
  canvas.setAttribute("role", "img"); canvas.setAttribute("aria-label", "the surface: one square per adsorption site");
  const ctx = canvas.getContext("2d"), img = ctx.createImageData(L, L);

  const plot = svg("svg", { viewBox: `0 0 ${W} ${H}`, class: "lg-plot", role: "img",
    "aria-label": "coverage against chemical potential with the Langmuir isotherm, above the histogram of the particle number" },
    html("div", "lg-right", body));
  const lab = (x, y, s, o = {}) => { const t = svg("text", Object.assign({ x, y, "font-size": 16 }, o), plot); t.textContent = s; return t; };
  const muted = "fill: var(--lg-muted)";
  svg("rect", { x: PL, y: IT, width: PR - PL, height: IB - IT, fill: "none", stroke: "var(--lg-grid)" }, plot);
  const XM = (m) => PL + (m - MUMIN) / (MUMAX - MUMIN) * (PR - PL), YT = (t) => IB - t * (IB - IT);
  for (const t of [0, 0.5, 1]) lab(PL - 8, YT(t) + 5, t, { "text-anchor": "end", style: muted });
  for (const m of [-6, -3, 0, 3, 6]) lab(XM(m), IB + 18, m, { "text-anchor": "middle", style: muted });
  svg("line", { x1: PL, x2: PR, y1: YT(0.5), y2: YT(0.5), stroke: "var(--lg-grid)" }, plot);
  lab(16, (IT + IB) / 2, "coverage θ", { "text-anchor": "middle", transform: `rotate(-90 16 ${(IT + IB) / 2})` });
  lab(PR, IB + 36, "(μ − ε)/kT →", { "text-anchor": "end", style: muted });
  let dL = "";
  for (let i = 0; i <= 120; i++) { const m = MUMIN + (MUMAX - MUMIN) * i / 120; dL += (i ? "L" : "M") + XM(m).toFixed(1) + "," + YT(langmuir(m)).toFixed(1); }
  svg("path", { d: dL, fill: "none", stroke: "var(--lg-muted)", "stroke-width": 2, "stroke-dasharray": "6 5" }, plot);
  lab(PL + 8, IT + 18, "dashed: Langmuir, independent sites", { style: muted, "font-size": 14 });
  const gPts = svg("g", {}, plot);
  const cursor = svg("line", { y1: IT, y2: IB, stroke: "var(--lg-grid)", "stroke-width": 1.5 }, plot);
  const dot = svg("circle", { r: 7, fill: "var(--lg-red)" }, plot);

  svg("line", { x1: PL, x2: PR, y1: HB, y2: HB, stroke: "var(--lg-muted)" }, plot);
  lab(16, (HT + HB) / 2, "P(N)", { "text-anchor": "middle", transform: `rotate(-90 16 ${(HT + HB) / 2})` });
  const hAxis = [0, 0.5, 1].map((f) => lab(PL + f * (PR - PL), HB + 18, "", { "text-anchor": f === 0 ? "start" : f === 1 ? "end" : "middle", style: muted }));
  lab(PR, HB + 38, "particles on the surface, N →", { "text-anchor": "end", style: muted });
  const gBars = svg("g", {}, plot);
  const bars = [];
  for (let b = 0; b < NBIN; b++) bars.push(svg("rect", { fill: "var(--lg-teal)", "fill-opacity": 0.55 }, gBars));
  const pred = svg("path", { fill: "none", stroke: "var(--lg-orange)", "stroke-width": 2.2 }, plot);
  const predLab = lab(PL, HT - 6, "orange: binomial, independent sites", { style: "fill: var(--lg-orange)", "font-size": 14 });

  const status = html("div", "lg-status", root);
  if (get("status", true) === false) status.style.display = "none";
  const note = html("div", "lg-note", root);
  if (get("note", true) === false) note.style.display = "none";
  note.innerHTML = `${L} × ${L} sites, periodic boundaries. A move picks a site: an empty one is filled with probability ` +
    "min(1, e<sup>g</sup>), an occupied one emptied with probability min(1, e<sup>−g</sup>), where g = (μ − ε)/kT + (w/kT) × " +
    "(occupied neighbors). Move the chemical potential slowly to trace the isotherm; the red point is the running average.";

  const samples = [], points = [];
  let sweeps = 0, skip = BURN, sum = 0, sum2 = 0, nAvg = 0;
  function record() {                                                // keep the point measured at the previous setting
    if (nAvg >= 40) { points.push({ m: bmu, t: sum / nAvg / M, w: bw }); if (points.length > 80) points.shift(); }
  }
  function resetStats() { samples.length = 0; skip = BURN; sum = 0; sum2 = 0; nAvg = 0; gas.tried = 0; gas.accepted = 0; }

  function draw() {
    // surface
    const dark = root.classList.contains("lg-dark");
    const on = dark ? [69, 169, 198] : [16, 120, 149], off = dark ? [43, 48, 53] : [233, 236, 239];
    const d = img.data, s = gas.s;
    for (let k = 0; k < s.length; k++) {
      const c = s[k] ? on : off;
      d[4 * k] = c[0]; d[4 * k + 1] = c[1]; d[4 * k + 2] = c[2]; d[4 * k + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);

    // isotherm panel
    const mean = nAvg ? sum / nAvg : gas.N, theta = mean / M, thL = langmuir(bmu);
    const variance = nAvg > 1 ? Math.max(0, sum2 / nAvg - mean * mean) : 0;
    while (gPts.firstChild) gPts.removeChild(gPts.firstChild);
    for (const p of points) svg("circle", { cx: XM(p.m), cy: YT(p.t), r: 4, fill: p.w > 0 ? "var(--lg-orange)" : "var(--lg-teal)", "fill-opacity": 0.8 }, gPts);
    cursor.setAttribute("x1", XM(bmu)); cursor.setAttribute("x2", XM(bmu));
    dot.setAttribute("cx", XM(bmu)); dot.setAttribute("cy", YT(theta));

    // histogram of N over a window that follows the distribution
    const sdPred = Math.sqrt(M * thL * (1 - thL)), sd = Math.max(Math.sqrt(variance), bw === 0 ? sdPred : 0, 1.5);
    let lo = Math.floor(mean - 4.5 * sd), hi = Math.ceil(mean + 4.5 * sd);
    lo = Math.max(0, lo); hi = Math.min(M, hi);
    const per = Math.max(1, Math.ceil((hi - lo + 1) / NBIN)), nb = Math.min(NBIN, Math.ceil((hi - lo + 1) / per));
    const counts = new Float64Array(NBIN);
    for (const n of samples) { const b = Math.floor((n - lo) / per); if (b >= 0 && b < nb) counts[b]++; }
    const total = Math.max(1, samples.length), bwid = (PR - PL) / nb;
    // predicted probability per bin: Gaussian with the binomial mean and variance
    const g = (n) => Math.exp(-0.5 * (n - M * thL) ** 2 / (sdPred * sdPred)) / (sdPred * Math.sqrt(2 * Math.PI));
    let top = 1e-9;
    for (let b = 0; b < nb; b++) top = Math.max(top, counts[b] / total);
    if (bw === 0 && sdPred > 0.3) top = Math.max(top, g(M * thL) * per);
    const YH = (p) => HB - Math.min(1, p / (1.08 * top)) * (HB - HT);
    for (let b = 0; b < NBIN; b++) {
      const r = bars[b];
      if (b >= nb) { r.setAttribute("height", 0); continue; }
      const y = YH(counts[b] / total);
      r.setAttribute("x", PL + b * bwid + 0.5); r.setAttribute("width", Math.max(0.5, bwid - 1));
      r.setAttribute("y", y); r.setAttribute("height", HB - y);
    }
    const showPred = bw === 0 && sdPred > 0.3;
    pred.style.display = showPred ? "" : "none"; predLab.style.display = showPred ? "" : "none";
    if (showPred) {
      let dp = "";
      for (let i = 0; i <= 100; i++) {
        const n = lo + (nb * per) * i / 100;
        dp += (i ? "L" : "M") + (PL + (PR - PL) * i / 100).toFixed(1) + "," + YH(g(n) * per).toFixed(1);
      }
      pred.setAttribute("d", dp);
    }
    hAxis[0].textContent = lo; hAxis[1].textContent = Math.round(lo + nb * per / 2); hAxis[2].textContent = lo + nb * per;

    // readouts and verdict
    sMu.val.textContent = bmu.toFixed(2); sW.val.textContent = bw.toFixed(2);
    let v;
    if (bw === 0) {
      v = `Independent sites: Langmuir gives θ = ${thL.toFixed(3)}, and N is binomial with variance Mθ(1 − θ) = ${(M * thL * (1 - thL)).toFixed(0)}.`;
    } else if (theta > thL + 0.02) {
      v = `Attraction: neighbors help adsorption, so the coverage is above Langmuir's ${thL.toFixed(3)} and molecules cluster.`;
    } else {
      v = "Attraction is on, but the surface is too empty for neighbors to matter yet.";
    }
    status.innerHTML = `sweep ${sweeps} &nbsp; θ = ${theta.toFixed(3)} &nbsp; ⟨N⟩ = ${mean.toFixed(1)} &nbsp; σ<sub>N</sub>² = ${variance.toFixed(0)}<br>${v}`;
  }

  sMu.input.addEventListener("input", () => { record(); bmu = +sMu.input.value; resetStats(); if (!running) draw(); });
  sW.input.addEventListener("input", () => { record(); bw = +sW.input.value; resetStats(); if (!running) draw(); });

  // run only while on screen: a page can hold several widgets, and a deck keeps hidden slides in the DOM
  let visible = true, raf = 0, alive = true;
  const io = typeof IntersectionObserver !== "undefined"
    ? new IntersectionObserver((entries) => { visible = entries[entries.length - 1].isIntersecting; }) : null;
  if (io) io.observe(root);
  function tick() {
    if (!alive) return;
    if (running && visible) {
      for (let k = 0; k < speed; k++) {
        gas.moves(M, bmu, bw);
        sweeps++;
        if (skip > 0) { skip--; continue; }                           // let the surface relax after a change
        samples.push(gas.N); if (samples.length > NKEEP) samples.shift();
        sum += gas.N; sum2 += gas.N * gas.N; nAvg++;
      }
      draw();
    }
    raf = requestAnimationFrame(tick);
  }

  const html0 = typeof document !== "undefined" ? document.documentElement : null;
  const syncDark = () => {
    const dark = !!html0 && html0.classList.contains("dark");
    if (dark !== root.classList.contains("lg-dark")) { root.classList.toggle("lg-dark", dark); draw(); }
  };
  const obs = html0 && typeof MutationObserver !== "undefined" ? new MutationObserver(syncDark) : null;
  if (obs) obs.observe(html0, { attributes: true, attributeFilter: ["class"] });

  syncDark();
  draw();
  raf = requestAnimationFrame(tick);
  return () => { alive = false; cancelAnimationFrame(raf); if (obs) obs.disconnect(); if (io) io.disconnect(); };
}

export default { render };
export { createLatticeGas, langmuir };
