// A free Langevin particle, from ballistic to diffusive motion, running live in the browser.
//
// N independent particles of mass m = 1 start at the origin of a plane with velocities from the Maxwell-Boltzmann
// distribution and obey the Langevin equation  dv/dt = -gamma v + R(t)/m,  <R(t)R(t')> = 2 m gamma kT delta(t - t').
// Left: the paths of a few particles. The window zooms out as they spread; the dashed circle has the radius
// sqrt(kT/m)/gamma, the distance a particle travels before it forgets its velocity. Right: the mean squared
// displacement along one axis on logarithmic scales, against the exact result
//     <dx^2> = (2 kT / m gamma^2) (gamma t - 1 + exp(-gamma t)),
// with its two limits: ballistic, (kT/m) t^2, and diffusive, 2Dt with D = kT / (m gamma).
//
// anywidget shape, export default { render({ model, el }) }, reading only model.get. No dependencies.
// Model keys, optional: fontSize (CSS size), N (particles, default 600), gamma (friction rate, default 1),
// kT (temperature, default 1), status and note (false hides the readout or the description).

const TEAL = "#107895", CARDINAL = "#C8102E", ORANGE = "#e07b00", PURPLE = "#6a3d9a";
const SVGNS = "http://www.w3.org/2000/svg";
const TRACE_COLORS = [TEAL, CARDINAL, ORANGE, PURPLE];

// exact mean squared displacement along one axis of a free Langevin particle (m = 1)
function msdExact(t, gamma, kT) {
  const g = gamma * t;
  if (g < 1e-3) return kT * t * t * (1 - g / 3);                     // series, to avoid cancellation
  return 2 * kT / (gamma * gamma) * (g - 1 + Math.exp(-g));
}

function createParticles(N, rand = Math.random) {
  const x = new Float64Array(N), y = new Float64Array(N), vx = new Float64Array(N), vy = new Float64Array(N);
  const st = { N, x, y, vx, vy, t: 0, steps: 0 };
  const gauss2 = () => {                                              // two Gaussian numbers by Box-Muller
    let u = 0;
    while (u === 0) u = rand();
    const r = Math.sqrt(-2 * Math.log(u)), a = 2 * Math.PI * rand();
    return [r * Math.cos(a), r * Math.sin(a)];
  };
  st.reset = (kT) => {
    const s = Math.sqrt(kT);
    for (let i = 0; i < N; i++) { const [a, b] = gauss2(); x[i] = 0; y[i] = 0; vx[i] = s * a; vy[i] = s * b; }
    st.t = 0; st.steps = 0;
  };
  // one step: friction and noise act on the velocity exactly, the position moves with the mean of old and new velocity
  st.step = (dt, gamma, kT) => {
    const c = Math.exp(-gamma * dt), s = Math.sqrt(kT * (1 - c * c));
    for (let i = 0; i < N; i++) {
      const [a, b] = gauss2();
      const wx = c * vx[i] + s * a, wy = c * vy[i] + s * b;
      x[i] += 0.5 * (vx[i] + wx) * dt; y[i] += 0.5 * (vy[i] + wy) * dt;
      vx[i] = wx; vy[i] = wy;
    }
    st.t += dt; st.steps++;
  };
  st.msd = () => { let s = 0; for (let i = 0; i < N; i++) s += x[i] * x[i] + y[i] * y[i]; return s / (2 * N); };
  return st;
}

const DT = 0.01, TMAX = 200, NTRACE = 4, TRAIL = 500;
const W = 420, H = 400, CX = 210, CY = 196, RV = 176;                                  // left plot: paths
const W2 = 520, QL = 70, QR = 505, QT = 20, QB = 352;                                  // right plot: MSD
const TLO = -2, THI = Math.log10(TMAX * 1.5), MLO = -5, MHI = 4;                        // decades shown

const CSS = `
.bm-root { --bm-fg: #212529; --bm-muted: #6c757d; --bm-border: #ced4da; --bm-btn: #f8f9fa; --bm-card: #ffffff;
  --bm-teal: ${TEAL}; --bm-red: ${CARDINAL}; --bm-on: #e7f1f4; --bm-grid: #e9ecef;
  color: var(--bm-fg); background: var(--bm-card); border: 1px solid var(--bm-border); border-radius: 10px;
  padding: 0.7em 1em; text-align: left; line-height: 1.4; letter-spacing: normal; font-family: inherit;
  box-sizing: border-box; max-width: 100%; margin: 0.6em 0 1.2em; }
.bm-root.bm-dark { --bm-fg: #e9ecef; --bm-muted: #adb5bd; --bm-border: #495057; --bm-btn: #2b3035; --bm-card: #1e2125;
  --bm-teal: #45a9c6; --bm-red: #f05d6f; --bm-on: #1f3a44; --bm-grid: #343a40; }
.bm-controls { display: flex; flex-wrap: wrap; align-items: center; gap: 0.4em 1.2em; margin: 0 0 0.5em; }
.bm-btns { display: flex; flex-wrap: wrap; gap: 0.35em; }
.bm-btn { font: inherit; color: var(--bm-fg); background: var(--bm-btn); border: 1px solid var(--bm-border);
  border-radius: 999px; padding: 0.12em 0.75em; cursor: pointer; line-height: 1.5; margin: 0; }
.bm-btn:hover { border-color: ${TEAL}; }
.bm-btn.bm-active { border-color: var(--bm-teal); background: var(--bm-on); font-weight: 600; }
.bm-slider { display: flex; align-items: center; gap: 0.5em; }
.bm-slider input { width: 8em; accent-color: ${TEAL}; }
.bm-val { font-variant-numeric: tabular-nums; min-width: 2.6em; color: var(--bm-muted); }
.bm-body { display: flex; flex-wrap: wrap; gap: 0.6em 1.2em; align-items: flex-start; }
.bm-left { flex: 1 1 15em; min-width: 12em; }
.bm-right { flex: 1.25 1 19em; min-width: 14em; }
.bm-plot { display: block; width: 100%; height: auto; }
.bm-plot text { font-family: inherit; fill: var(--bm-fg); }
.bm-status { font-weight: 600; margin: 0.4em 0 0; min-height: 2.8em; font-variant-numeric: tabular-nums; }
.bm-note { color: var(--bm-muted); }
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
  const root = html("div", "bm-root", el);
  root.setAttribute("data-prevent-swipe", "");
  root.style.fontSize = get("fontSize", "15px");

  const N = Math.max(100, Math.min(5000, Math.round(+get("N", 600)) || 600));
  const clamp = (v, lo, hi, d) => (Number.isFinite(+v) ? Math.max(lo, Math.min(hi, +v)) : d);
  let gamma = clamp(get("gamma", 1), 0.25, 8, 1), kT = clamp(get("kT", 1), 0.25, 2, 1);
  const parts = createParticles(N);

  // controls: the friction slider is logarithmic, gamma = 2^s
  const controls = html("div", "bm-controls", root);
  const slider = (label, min, max, step, value) => {
    const box = html("label", "bm-slider", controls);
    html("span", null, box, label);
    const s = html("input", null, box); s.type = "range"; s.min = min; s.max = max; s.step = step; s.value = value;
    const v = html("span", "bm-val", box);
    s.addEventListener("change", () => s.blur());
    return [s, v];
  };
  const [sG, vG] = slider("friction γ", -2, 3, 0.25, Math.log2(gamma));
  const [sT, vT] = slider("temperature kT", 0.25, 2, 0.25, kT);
  const btns = html("div", "bm-btns", controls);
  const button = (text, fn) => {
    const b = html("button", "bm-btn", btns, text); b.type = "button";
    b.addEventListener("click", () => { b.blur(); fn(); });
    return b;
  };
  button("restart", () => restart());
  let running = true;
  const bRun = button("pause", () => { running = !running; bRun.textContent = running ? "pause" : "run"; bRun.classList.toggle("bm-active", !running); });

  const body = html("div", "bm-body", root);
  const lab = (p, x, y, s, o = {}) => { const t = svg("text", Object.assign({ x, y, "font-size": 16 }, o), p); t.textContent = s; return t; };
  const muted = "fill: var(--bm-muted)";

  // left plot: paths of a few particles in a window that zooms out
  const plot = svg("svg", { viewBox: `0 0 ${W} ${H}`, class: "bm-plot", role: "img",
    "aria-label": "paths of a few Brownian particles released at the origin" }, html("div", "bm-left", body));
  const clipId = `bm-clip-${uid++}`;
  svg("rect", { x: CX - RV, y: CY - RV, width: 2 * RV, height: 2 * RV }, svg("clipPath", { id: clipId }, svg("defs", {}, plot)));
  svg("rect", { x: CX - RV, y: CY - RV, width: 2 * RV, height: 2 * RV, fill: "none", stroke: "var(--bm-grid)" }, plot);
  const g = svg("g", { "clip-path": `url(#${clipId})` }, plot);
  const circle = svg("circle", { cx: CX, cy: CY, fill: "none", stroke: "var(--bm-muted)", "stroke-width": 1.4, "stroke-dasharray": "6 5" }, g);
  const paths = [], heads = [], trail = [];
  for (let k = 0; k < NTRACE; k++) {
    paths.push(svg("path", { fill: "none", stroke: TRACE_COLORS[k], "stroke-width": 1.6, "stroke-linejoin": "round" }, g));
    heads.push(svg("circle", { r: 4, fill: TRACE_COLORS[k] }, g));
    trail.push({ x: [], y: [] });
  }
  const scaleLab = lab(plot, CX, H - 8, "", { "text-anchor": "middle", style: muted, "font-size": 14 });

  // right plot: mean squared displacement on logarithmic axes
  const plot2 = svg("svg", { viewBox: `0 0 ${W2} ${H}`, class: "bm-plot", role: "img",
    "aria-label": "mean squared displacement against time on logarithmic axes, with the exact result" }, html("div", "bm-right", body));
  const TX = (lt) => QL + (lt - TLO) / (THI - TLO) * (QR - QL);
  const MY = (lm) => QB - (Math.max(MLO, Math.min(MHI, lm)) - MLO) / (MHI - MLO) * (QB - QT);
  svg("line", { x1: QL, x2: QR, y1: QB, y2: QB, stroke: "var(--bm-muted)" }, plot2);
  svg("line", { x1: QL, x2: QL, y1: QT, y2: QB, stroke: "var(--bm-muted)" }, plot2);
  for (const [lt, s] of [[-2, "0.01"], [-1, "0.1"], [0, "1"], [1, "10"], [2, "100"]]) {
    svg("line", { x1: TX(lt), x2: TX(lt), y1: QB, y2: QB + 5, stroke: "var(--bm-muted)" }, plot2);
    lab(plot2, TX(lt), QB + 22, s, { "text-anchor": "middle", style: muted });
  }
  for (const [lm, s] of [[-4, "10⁻⁴"], [-2, "10⁻²"], [0, "1"], [2, "10²"], [4, "10⁴"]]) {
    svg("line", { x1: QL - 5, x2: QL, y1: MY(lm), y2: MY(lm), stroke: "var(--bm-muted)" }, plot2);
    lab(plot2, QL - 8, MY(lm) + 5, s, { "text-anchor": "end", style: muted, "font-size": 14 });
  }
  lab(plot2, (QL + QR) / 2, QB + 40, "time t", { "text-anchor": "middle", style: muted });
  lab(plot2, 16, (QT + QB) / 2, "⟨Δx²⟩", { "text-anchor": "middle", transform: `rotate(-90 16 ${(QT + QB) / 2})` });
  const clip2 = `bm-clip-${uid++}`;
  svg("rect", { x: QL, y: QT, width: QR - QL, height: QB - QT }, svg("clipPath", { id: clip2 }, svg("defs", {}, plot2)));
  const g2 = svg("g", { "clip-path": `url(#${clip2})` }, plot2);
  const cross = svg("line", { y1: QT, y2: QB, stroke: "var(--bm-grid)", "stroke-width": 2 }, g2);
  const crossLab = lab(plot2, 0, QT + 14, "1/γ", { "text-anchor": "middle", style: muted, "font-size": 14 });
  const pBall = svg("line", { stroke: "var(--bm-muted)", "stroke-width": 1.6, "stroke-dasharray": "6 5" }, g2);
  const pDiff = svg("line", { stroke: "var(--bm-muted)", "stroke-width": 1.6, "stroke-dasharray": "6 5" }, g2);
  const pExact = svg("path", { fill: "none", stroke: "var(--bm-red)", "stroke-width": 2.2 }, g2);
  const dotsG = svg("g", {}, g2);
  const ballLab = lab(plot2, 0, 0, "ballistic, (kT/m)t²", { style: muted, "font-size": 14 });
  const diffLab = lab(plot2, 0, 0, "diffusive, 2Dt", { "text-anchor": "end", style: muted, "font-size": 14 });
  lab(plot2, QL + 12, QT + 16, "exact", { style: "fill: var(--bm-red)" });
  lab(plot2, QL + 12, QT + 38, "particles", { style: "fill: var(--bm-teal)" });

  const status = html("div", "bm-status", root);
  if (get("status", true) === false) status.style.display = "none";
  const note = html("div", "bm-note", root);
  if (get("note", true) === false) note.style.display = "none";
  note.innerHTML = `${N} free Langevin particles of mass 1, released at the origin with thermal velocities. Left: the paths of ` +
    `${NTRACE} of them; the window zooms out, and the dashed circle has the radius √(kT/m)/γ, the distance covered before the ` +
    "velocity is forgotten. Right: the mean squared displacement along one axis (points) against the exact result (red) " +
    "and its ballistic and diffusive limits (dashed).";

  let record = [], nextRec = 1, stride = 1, view = 1;
  function restart() {
    parts.reset(kT);
    record = []; nextRec = 1; stride = 1;
    for (const tr of trail) { tr.x = [0]; tr.y = [0]; }
    while (dotsG.firstChild) dotsG.removeChild(dotsG.firstChild);
    view = 0.4 * Math.sqrt(kT) / gamma;
    drawStatic(); draw();
  }

  // the curves that depend only on the sliders
  function drawStatic() {
    vG.textContent = gamma < 1 ? gamma.toFixed(2) : gamma.toFixed(gamma < 10 && gamma % 1 ? 1 : 0);
    vT.textContent = kT.toFixed(2);
    const D = kT / gamma;
    let d = "";
    for (let i = 0; i <= 160; i++) {
      const lt = TLO + (THI - TLO) * i / 160;
      d += (i ? "L" : "M") + TX(lt).toFixed(1) + "," + MY(Math.log10(msdExact(10 ** lt, gamma, kT))).toFixed(1);
    }
    pExact.setAttribute("d", d);
    const lc = -Math.log10(gamma);                                    // crossover time 1/gamma
    const set = (ln, lt1, lm1, lt2, lm2) => { ln.setAttribute("x1", TX(lt1)); ln.setAttribute("y1", MY(lm1)); ln.setAttribute("x2", TX(lt2)); ln.setAttribute("y2", MY(lm2)); };
    const lb = Math.min(THI, lc + 0.9), ld = Math.max(TLO, lc - 0.9);
    set(pBall, TLO, Math.log10(kT) + 2 * TLO, lb, Math.log10(kT) + 2 * lb);
    set(pDiff, ld, Math.log10(2 * D) + ld, THI, Math.log10(2 * D) + THI);
    cross.setAttribute("x1", TX(lc)); cross.setAttribute("x2", TX(lc));
    crossLab.setAttribute("x", Math.max(QL + 16, Math.min(QR - 16, TX(lc))));
    ballLab.setAttribute("x", TX(TLO) + 60); ballLab.setAttribute("y", MY(Math.log10(kT) + 2 * TLO) - 6);
    diffLab.setAttribute("x", QR - 6); diffLab.setAttribute("y", MY(Math.log10(2 * D) + THI) + 30);
  }

  function draw() {
    // paths
    let far = 0;
    for (let k = 0; k < NTRACE; k++) far = Math.max(far, Math.abs(parts.x[k]), Math.abs(parts.y[k]));
    for (const tr of trail) for (let i = 0; i < tr.x.length; i += 8) far = Math.max(far, Math.abs(tr.x[i]), Math.abs(tr.y[i]));
    view = Math.max(view, 1.15 * far);
    const sc = RV / view;
    for (let k = 0; k < NTRACE; k++) {
      const tr = trail[k];
      let d = "";
      for (let i = 0; i < tr.x.length; i++) d += (i ? "L" : "M") + (CX + sc * tr.x[i]).toFixed(1) + "," + (CY - sc * tr.y[i]).toFixed(1);
      d += "L" + (CX + sc * parts.x[k]).toFixed(1) + "," + (CY - sc * parts.y[k]).toFixed(1);
      paths[k].setAttribute("d", d);
      heads[k].setAttribute("cx", CX + sc * parts.x[k]); heads[k].setAttribute("cy", CY - sc * parts.y[k]);
    }
    const ell = Math.sqrt(kT) / gamma;
    circle.setAttribute("r", Math.min(4 * RV, sc * ell));
    scaleLab.textContent = `window ±${view < 10 ? view.toPrecision(2) : view.toFixed(0)}    circle √(kT/m)/γ = ${ell.toPrecision(2)}`;

    const t = parts.t, D = kT / gamma;
    const msd = record.length ? record[record.length - 1][1] : 0;
    let v;
    if (t === 0) v = "All particles start at the origin with thermal velocities.";
    else if (gamma * t < 0.3) v = "Ballistic: each particle still moves in a straight line with its first velocity.";
    else if (gamma * t < 5) v = "Crossover: the velocities are being forgotten.";
    else if (t >= TMAX) v = "Run complete: change the friction or the temperature and compare.";
    else v = "Diffusive: the paths are random walks, and the displacement grows as 2Dt.";
    status.innerHTML = `t = ${t < 10 ? t.toFixed(2) : t.toFixed(0)} &nbsp; ⟨Δx²⟩ = ${msd.toPrecision(3)} &nbsp; exact ${t > 0 ? msdExact(t, gamma, kT).toPrecision(3) : 0}` +
      ` &nbsp; D = kT/mγ = ${D.toPrecision(3)}<br>${v}`;
  }

  function advance() {
    // the number of steps per frame grows with the time, so that the run moves evenly along the logarithmic axis
    const n = Math.max(1, Math.min(200, Math.floor(0.03 * parts.steps)));
    for (let s = 0; s < n && parts.t < TMAX; s++) {
      parts.step(DT, gamma, kT);
      if (parts.steps % stride === 0) {
        for (let k = 0; k < NTRACE; k++) { trail[k].x.push(parts.x[k]); trail[k].y.push(parts.y[k]); }
        if (trail[0].x.length > TRAIL) {                              // thin the stored path and store less often
          for (const tr of trail) { tr.x = tr.x.filter((_, i) => i % 2 === 0); tr.y = tr.y.filter((_, i) => i % 2 === 0); }
          stride *= 2;
        }
      }
      if (parts.steps >= nextRec) {
        const m = parts.msd();
        record.push([parts.t, m]);
        svg("circle", { cx: TX(Math.log10(parts.t)).toFixed(1), cy: MY(Math.log10(m)).toFixed(1), r: 3.2, fill: "var(--bm-teal)" }, dotsG);
        nextRec = Math.max(nextRec + 1, Math.ceil(nextRec * 1.2));
      }
    }
  }

  sG.addEventListener("input", () => { gamma = 2 ** +sG.value; restart(); });
  sT.addEventListener("input", () => { kT = +sT.value; restart(); });

  // run only while on screen: a page can hold several widgets, and a deck keeps hidden slides in the DOM
  let visible = true, raf = 0, alive = true;
  const io = typeof IntersectionObserver !== "undefined"
    ? new IntersectionObserver((entries) => { visible = entries[entries.length - 1].isIntersecting; }) : null;
  if (io) io.observe(root);
  function tick() {
    if (!alive) return;
    if (running && visible && parts.t < TMAX) { advance(); draw(); }
    raf = requestAnimationFrame(tick);
  }

  const html0 = typeof document !== "undefined" ? document.documentElement : null;
  const syncDark = () => {
    const dark = !!html0 && html0.classList.contains("dark");
    if (dark !== root.classList.contains("bm-dark")) root.classList.toggle("bm-dark", dark);
  };
  const obs = html0 && typeof MutationObserver !== "undefined" ? new MutationObserver(syncDark) : null;
  if (obs) obs.observe(html0, { attributes: true, attributeFilter: ["class"] });

  syncDark();
  restart();
  raf = requestAnimationFrame(tick);
  return () => { alive = false; cancelAnimationFrame(raf); if (obs) obs.disconnect(); if (io) io.disconnect(); };
}

export default { render };
export { createParticles, msdExact };
