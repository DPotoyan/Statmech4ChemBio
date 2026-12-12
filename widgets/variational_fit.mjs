// A Gaussian trial distribution fitted to the Boltzmann distribution of a double well: the Gibbs-Bogoliubov inequality, live.
//
// Reduced units: the potential is U = (x^2 - 1)^2, with minima at x = +-1 and a barrier of height 1; temperature k_B T
// is in units of the barrier. The target is p(x) = exp(-U / k_B T) / Z, computed by quadrature. The trial is the Gaussian
// q(x) = N(mu, sigma^2), for which everything is in closed form:
//   <U>_q = mu^4 + 6 mu^2 sigma^2 + 3 sigma^4 - 2 (mu^2 + sigma^2) + 1,   S[q] / k_B = ln(2 pi e sigma^2) / 2,
//   F[q]  = <U>_q - T S[q] = F + k_B T D_KL(q || p)  >=  F = -k_B T ln Z.
// Left: p (grey) and q (teal) with the potential. Middle: a map of the objective over (mu, sigma), which can be clicked
// or dragged; "descend" follows its gradient to the nearest minimum. Right: the ladder <U>_q, then -T S[q], ending at
// F[q], above the exact free energy drawn as a floor; the gap between them is k_B T D_KL(q || p).
// The objective is either D_KL(q || p) (the variational free energy, mode-seeking) or D_KL(p || q) (what maximum
// likelihood minimises, mass-covering; its minimum is the Gaussian with the mean and variance of p).
//
// anywidget shape, export default { render({ model, el }) }, reading only model.get. No dependencies.
// Model keys, optional: fontSize (CSS size), kT (default 0.3), mu (default 0.35), sigma (default 0.75),
// direction ("qp" or "pq", default "qp"), status and note (false hides the verdict or the description).

const TEAL = "#107895", CARDINAL = "#C8102E", ORANGE = "#e07b00";
const SVGNS = "http://www.w3.org/2000/svg";

const U = (x) => (x * x - 1) * (x * x - 1);

// the Boltzmann target at temperature kT by the trapezoid rule on [-L, L]: free energy, entropy and moments
function target(kT, n = 2400, L = 4) {
  const h = 2 * L / n;
  let Z = 0, m2 = 0, mU = 0;
  for (let i = 0; i <= n; i++) {
    const x = -L + i * h, w = Math.exp(-U(x) / kT) * (i === 0 || i === n ? 0.5 : 1);
    Z += w; m2 += w * x * x; mU += w * U(x);
  }
  Z *= h; m2 = m2 * h / Z; mU = mU * h / Z;
  const lnZ = Math.log(Z);
  return { kT, Z, lnZ, F: -kT * lnZ, m2, meanU: mU, entropy: mU / kT + lnZ, density: (x) => Math.exp(-U(x) / kT) / Z };
}

// average energy, entropy (in k_B) and variational free energy of the Gaussian trial N(mu, sigma^2)
const trialEnergy = (mu, sigma) => mu ** 4 + 6 * mu * mu * sigma * sigma + 3 * sigma ** 4 - 2 * (mu * mu + sigma * sigma) + 1;
const trialEntropy = (sigma) => 0.5 * Math.log(2 * Math.PI * Math.E * sigma * sigma);
const freeEnergy = (mu, sigma, kT) => trialEnergy(mu, sigma) - kT * trialEntropy(sigma);

// D_KL(q || p) = (F[q] - F) / kT, and D_KL(p || q) = -S[p] - <ln q>_p, both in nats
const klReverse = (mu, sigma, tgt) => (freeEnergy(mu, sigma, tgt.kT) - tgt.F) / tgt.kT;
const klForward = (mu, sigma, tgt) => -tgt.entropy + 0.5 * Math.log(2 * Math.PI * sigma * sigma) + (tgt.m2 + mu * mu) / (2 * sigma * sigma);
const objective = (mu, sigma, tgt, direction) => direction === "pq" ? klForward(mu, sigma, tgt) : klReverse(mu, sigma, tgt);

// gradient of the objective with respect to (mu, ln sigma)
function gradient(mu, sigma, tgt, direction) {
  const s2 = sigma * sigma;
  if (direction === "pq") return [mu / s2, 1 - (tgt.m2 + mu * mu) / s2];
  return [(4 * mu ** 3 + 12 * mu * s2 - 4 * mu) / tgt.kT, (12 * mu * mu * s2 + 12 * s2 * s2 - 4 * s2) / tgt.kT - 1];
}

const MU_MAX = 1.7, SIG_MIN = 0.08, SIG_MAX = 1.2;
const clampMu = (m) => Math.max(-MU_MAX, Math.min(MU_MAX, m));
const clampSig = (s) => Math.max(SIG_MIN, Math.min(SIG_MAX, s));

// one step of gradient descent in (mu, ln sigma), no longer than maxStep, halved until the objective goes down.
// Returns the new point and whether it moved; a point that cannot move is a minimum to the accuracy of the search.
function descendStep(mu, sigma, tgt, direction, maxStep = 0.06) {
  const g = gradient(mu, sigma, tgt, direction), norm = Math.hypot(g[0], g[1]);
  const f0 = objective(mu, sigma, tgt, direction);
  if (norm < 1e-7) return { mu, sigma, moved: false, grad: norm };
  let step = Math.min(maxStep, 0.25 * norm);
  for (let k = 0; k < 40; k++) {
    const m = clampMu(mu - step * g[0] / norm), s = clampSig(sigma * Math.exp(-step * g[1] / norm));
    if (objective(m, s, tgt, direction) < f0 - 1e-14) return { mu: m, sigma: s, moved: true, grad: norm };
    step /= 2;
  }
  return { mu, sigma, moved: false, grad: norm };
}

// follow the gradient to the nearest minimum; the path is returned for drawing
function descend(mu, sigma, tgt, direction, maxIter = 20000) {
  const path = [[mu, sigma]];
  let steps = 0, moved = true;
  while (moved && steps < maxIter) {
    const r = descendStep(mu, sigma, tgt, direction);
    moved = r.moved;
    if (moved) { mu = r.mu; sigma = r.sigma; path.push([mu, sigma]); steps++; }
  }
  return { mu, sigma, path, steps, converged: !moved };
}

// minima of F[q] in closed form: the broad Gaussian over both wells, and below kT = 2/3 one Gaussian in each well
function stationary(kT) {
  const out = [[0, Math.sqrt((4 + Math.sqrt(16 + 48 * kT)) / 24)]];
  if (kT < 2 / 3) {
    const s2 = (8 - Math.sqrt(64 - 96 * kT)) / 48, m = Math.sqrt(1 - 3 * s2);
    out.push([m, Math.sqrt(s2)], [-m, Math.sqrt(s2)]);
  }
  return out;
}

const W = 1000, H = 400, PL = 58, PR = 410, PT = 26, PB = 350, ML = 492, MR = 770, MT = 26, MB = 350, GL = 850, GR = 985, GT = 26, GB = 350;
const XR = 2.2, PMAX = 2.6, NX = 36, NY = 28, FMIN = -0.9, FMAX = 1.5, KMIN = 0.1, KMAX = 1.0, DCLIP = 5;

const CSS = `
.vf-root { --vf-fg: #212529; --vf-muted: #6c757d; --vf-border: #ced4da; --vf-btn: #f8f9fa; --vf-card: #ffffff;
  --vf-teal: ${TEAL}; --vf-orange: ${ORANGE}; --vf-red: ${CARDINAL}; --vf-grid: #e9ecef; --vf-on: #e7f1f4;
  --vf-fill: rgba(16,120,149,0.30); --vf-target: rgba(108,117,125,0.30); --vf-floor: rgba(108,117,125,0.20);
  color: var(--vf-fg); background: var(--vf-card); border: 1px solid var(--vf-border); border-radius: 10px;
  padding: 0.7em 1em; text-align: left; line-height: 1.4; letter-spacing: normal; font-family: inherit;
  box-sizing: border-box; max-width: 100%; margin: 0.6em 0 1.2em; }
.vf-root.vf-dark { --vf-fg: #e9ecef; --vf-muted: #adb5bd; --vf-border: #495057; --vf-btn: #2b3035; --vf-card: #1e2125;
  --vf-teal: #45a9c6; --vf-orange: #f59f3a; --vf-red: #f05d6f; --vf-grid: #343a40; --vf-on: #1f3a44;
  --vf-fill: rgba(69,169,198,0.34); --vf-target: rgba(173,181,189,0.28); --vf-floor: rgba(173,181,189,0.18); }
.vf-controls { display: flex; flex-wrap: wrap; align-items: center; gap: 0.4em 1.2em; margin: 0 0 0.3em; }
.vf-btns { display: flex; flex-wrap: wrap; gap: 0.35em; }
.vf-btn { font: inherit; color: var(--vf-fg); background: var(--vf-btn); border: 1px solid var(--vf-border);
  border-radius: 999px; padding: 0.12em 0.75em; cursor: pointer; line-height: 1.5; margin: 0; }
.vf-btn:hover { border-color: ${TEAL}; }
.vf-btn.vf-active { border-color: var(--vf-teal); background: var(--vf-on); font-weight: 600; }
.vf-slider { display: flex; align-items: center; gap: 0.5em; }
.vf-slider input { width: 6.5em; accent-color: ${TEAL}; }
.vf-val { font-variant-numeric: tabular-nums; min-width: 2.6em; color: var(--vf-muted); }
.vf-plot { display: block; width: 100%; height: auto; touch-action: none; }
.vf-plot text { font-family: inherit; fill: var(--vf-fg); }
.vf-map { cursor: crosshair; }
.vf-status { font-weight: 600; margin: 0.2em 0 0; min-height: 2.8em; font-variant-numeric: tabular-nums; }
.vf-note { color: var(--vf-muted); }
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
  const num = (k, d) => { const v = +get(k, d); return isFinite(v) ? v : d; };

  const style = html("style", null, el); style.textContent = CSS;
  const root = html("div", "vf-root", el);
  root.setAttribute("data-prevent-swipe", "");
  root.style.fontSize = get("fontSize", "15px");

  let kT = Math.max(KMIN, Math.min(KMAX, num("kT", 0.3)));
  let mu = clampMu(num("mu", 0.35)), sigma = clampSig(num("sigma", 0.75));
  let direction = get("direction", "qp") === "pq" ? "pq" : "qp";
  const start = { mu, sigma };
  let tgt = target(kT), path = [], running = false, raf = 0, alive = true;

  // controls
  const controls = html("div", "vf-controls", root);
  const btnsD = html("div", "vf-btns", controls);
  const dirBtns = {};
  const dirLabels = { qp: "minimise D(q‖p): free energy", pq: "minimise D(p‖q): likelihood" };
  for (const key of ["qp", "pq"]) {
    const b = html("button", "vf-btn", btnsD, dirLabels[key]); b.type = "button";
    b.addEventListener("click", () => { b.blur(); stop(); direction = key; path = []; drawMap(); draw(); });
    dirBtns[key] = b;
  }
  const slider = (label, min, max, stepSize, value) => {
    const box = html("label", "vf-slider", controls);
    html("span", null, box).innerHTML = label;
    const input = html("input", null, box); input.type = "range"; input.min = min; input.max = max; input.step = stepSize; input.value = value;
    const val = html("span", "vf-val", box);
    input.addEventListener("change", () => input.blur());
    return { input, val };
  };
  const sK = slider("temperature k<sub>B</sub>T", KMIN, KMAX, 0.01, kT);
  const sM = slider("mean μ", -MU_MAX, MU_MAX, 0.01, mu);
  const sS = slider("width σ", SIG_MIN, SIG_MAX, 0.01, sigma);
  const btns = html("div", "vf-btns", controls);
  const button = (text, fn) => {
    const b = html("button", "vf-btn", btns, text); b.type = "button";
    b.addEventListener("click", () => { b.blur(); fn(); });
    return b;
  };
  const bRun = button("descend", () => { if (running) stop(); else go(); });
  button("reset", () => { stop(); mu = start.mu; sigma = start.sigma; path = []; draw(); });

  // plot
  const plot = svg("svg", { viewBox: `0 0 ${W} ${H}`, class: "vf-plot", role: "img",
    "aria-label": "A Gaussian trial distribution over the Boltzmann distribution of a double well, a map of the objective over its mean and width, and its energy, entropy and free energy above the exact free energy" }, root);
  const lab = (x, y, str, o = {}) => { const e = svg("text", Object.assign({ x, y, "font-size": 16 }, o), plot); e.textContent = str; return e; };
  const muted = "fill: var(--vf-muted)";
  const X = (x) => PL + (x + XR) / (2 * XR) * (PR - PL);
  const PY = (p) => PB - Math.min(PMAX, p) / PMAX * (PB - PT);
  const MX = (m) => ML + (m + MU_MAX) / (2 * MU_MAX) * (MR - ML);
  const MY = (s) => MB - (s - SIG_MIN) / (SIG_MAX - SIG_MIN) * (MB - MT);
  const GY = (f) => GB - (Math.max(FMIN, Math.min(FMAX, f)) - FMIN) / (FMAX - FMIN) * (GB - GT);

  const id = "vf-clip-" + (uid++);
  const defs = svg("defs", {}, plot);
  svg("rect", { x: PL, y: PT, width: PR - PL, height: PB - PT }, svg("clipPath", { id: id + "a" }, defs));
  svg("rect", { x: ML, y: MT, width: MR - ML, height: MB - MT }, svg("clipPath", { id: id + "b" }, defs));
  const mk = (name, color) => svg("path", { d: "M0,0L8,4L0,8Z", fill: color },
    svg("marker", { id: id + name, markerWidth: 8, markerHeight: 8, refX: 7, refY: 4, orient: "auto", markerUnits: "userSpaceOnUse" }, defs));
  mk("o", "var(--vf-orange)"); mk("t", "var(--vf-teal)");

  // left panel: densities and the potential
  svg("line", { x1: PL, x2: PR, y1: PB, y2: PB, stroke: "var(--vf-muted)" }, plot);
  svg("line", { x1: PL, x2: PL, y1: PT, y2: PB, stroke: "var(--vf-muted)" }, plot);
  lab(18, (PT + PB) / 2, "probability density", { "text-anchor": "middle", style: muted, transform: `rotate(-90 18 ${(PT + PB) / 2})` });
  for (const x of [-2, -1, 0, 1, 2]) {
    svg("line", { x1: X(x), x2: X(x), y1: PB, y2: PB + 5, stroke: "var(--vf-muted)" }, plot);
    lab(X(x), PB + 20, x, { "text-anchor": "middle", style: muted, "font-size": 14 });
  }
  for (const p of [1, 2]) lab(PL - 8, PY(p) + 5, p, { "text-anchor": "end", style: muted, "font-size": 14 });
  lab((PL + PR) / 2, PB + 40, "position x", { "text-anchor": "middle", style: muted });
  const gP = svg("g", { "clip-path": `url(#${id}a)` }, plot);
  const potPath = svg("path", { fill: "none", stroke: "var(--vf-muted)", "stroke-width": 1.4, "stroke-dasharray": "5 4" }, gP);
  const tgtPath = svg("path", { fill: "var(--vf-target)", stroke: "var(--vf-fg)", "stroke-width": 1.8, "stroke-linejoin": "round" }, gP);
  const qPath = svg("path", { fill: "var(--vf-fill)", stroke: "var(--vf-teal)", "stroke-width": 2.4, "stroke-linejoin": "round" }, gP);
  lab(PL + 6, PT - 8, "target p(x)", { "font-size": 14, "font-weight": 600 });
  lab((PL + PR) / 2, PT - 8, "trial q(x)", { "text-anchor": "middle", style: "fill: var(--vf-teal)", "font-size": 14, "font-weight": 600 });
  lab(PR - 4, PT - 8, "dashed: U(x)", { "text-anchor": "end", style: muted, "font-size": 14 });
  { // the potential, on a scale of its own: the barrier (U = 1) is drawn at 30% of the panel height
    let d = "";
    for (let i = 0; i <= 220; i++) { const x = -XR + 2 * XR * i / 220; d += (i ? "L" : "M") + X(x).toFixed(1) + "," + (PB - 0.3 * U(x) * (PB - PT)).toFixed(1); }
    potPath.setAttribute("d", d);
  }

  // middle panel: the objective over (mu, sigma)
  const gM = svg("g", { "clip-path": `url(#${id}b)` }, plot);
  const cells = [];
  const cw = (MR - ML) / NX, ch = (MB - MT) / NY;
  for (let j = 0; j < NY; j++) for (let i = 0; i < NX; i++) {
    cells.push(svg("rect", { x: (ML + i * cw).toFixed(2), y: (MT + j * ch).toFixed(2), width: (cw + 0.6).toFixed(2), height: (ch + 0.6).toFixed(2), fill: "var(--vf-teal)" }, gM));
  }
  const minMarks = [];
  for (let i = 0; i < 3; i++) minMarks.push(svg("circle", { r: 6, fill: "none", stroke: "var(--vf-fg)", "stroke-width": 1.6, "stroke-dasharray": "3 2" }, gM));
  const pathLine = svg("path", { fill: "none", stroke: "var(--vf-red)", "stroke-width": 2, "stroke-linejoin": "round" }, gM);
  const dot = svg("circle", { r: 7, fill: "var(--vf-red)", stroke: "var(--vf-card)", "stroke-width": 2 }, gM);
  const mapRect = svg("rect", { x: ML, y: MT, width: MR - ML, height: MB - MT, fill: "transparent", stroke: "var(--vf-muted)", class: "vf-map" }, plot);
  for (const m of [-1, 0, 1]) {
    svg("line", { x1: MX(m), x2: MX(m), y1: MB, y2: MB + 5, stroke: "var(--vf-muted)" }, plot);
    lab(MX(m), MB + 20, m, { "text-anchor": "middle", style: muted, "font-size": 14 });
  }
  for (const s of [0.2, 0.6, 1.0]) {
    svg("line", { x1: ML - 5, x2: ML, y1: MY(s), y2: MY(s), stroke: "var(--vf-muted)" }, plot);
    lab(ML - 8, MY(s) + 5, s.toFixed(1), { "text-anchor": "end", style: muted, "font-size": 14 });
  }
  lab((ML + MR) / 2, MB + 40, "mean μ", { "text-anchor": "middle", style: muted });
  lab(ML - 44, (MT + MB) / 2, "width σ", { "text-anchor": "middle", style: muted, transform: `rotate(-90 ${ML - 44} ${(MT + MB) / 2})` });
  const mapTitle = lab((ML + MR) / 2, MT - 8, "", { "text-anchor": "middle", "font-size": 14, "font-weight": 600 });

  // right panel: the free-energy ladder above the floor
  const gx1 = GL + 28, gx2 = GL + 62, gx3 = GL + 100;
  svg("line", { x1: GL, x2: GL, y1: GT, y2: GB, stroke: "var(--vf-muted)" }, plot);
  for (const f of [-0.5, 0, 0.5, 1, 1.5]) {
    svg("line", { x1: GL - 5, x2: GL, y1: GY(f), y2: GY(f), stroke: "var(--vf-muted)" }, plot);
    lab(GL - 8, GY(f) + 5, f, { "text-anchor": "end", style: muted, "font-size": 14 });
  }
  svg("line", { x1: GL, x2: GR, y1: GY(0), y2: GY(0), stroke: "var(--vf-grid)" }, plot);
  lab((GL + GR) / 2, GT - 8, "free energy", { "text-anchor": "middle", "font-size": 14, "font-weight": 600 });
  const floorRect = svg("rect", { x: GL, width: GR - GL, fill: "var(--vf-floor)" }, plot);
  const floorLine = svg("line", { x1: GL, x2: GR, stroke: "var(--vf-fg)", "stroke-width": 2.6 }, plot);
  const floorLab = lab(GR - 3, 0, "floor: exact F", { "text-anchor": "end", "font-size": 13, "font-weight": 600 });
  const eArrow = svg("line", { x1: gx1, x2: gx1, stroke: "var(--vf-orange)", "stroke-width": 4, "marker-end": `url(#${id}o)` }, plot);
  const sArrow = svg("line", { x1: gx2, x2: gx2, stroke: "var(--vf-teal)", "stroke-width": 4, "marker-end": `url(#${id}t)` }, plot);
  const link = svg("line", { x1: gx1, x2: gx2, stroke: "var(--vf-muted)", "stroke-dasharray": "3 3" }, plot);
  const fLine = svg("line", { x1: gx2 - 12, x2: GR, stroke: "var(--vf-red)", "stroke-width": 2.6 }, plot);
  const gapLine = svg("line", { x1: gx3, x2: gx3, stroke: "var(--vf-red)", "stroke-width": 1.6, "stroke-dasharray": "4 3" }, plot);
  const fLab = lab(GR - 3, 0, "F[q]", { "text-anchor": "end", style: "fill: var(--vf-red)", "font-size": 13, "font-weight": 600 });
  const gapLab = lab(gx3 + 5, 0, "", { style: "fill: var(--vf-red)", "font-size": 13, "font-weight": 600 });
  lab(gx1, GB + 20, "⟨U⟩", { "text-anchor": "middle", style: "fill: var(--vf-orange)", "font-size": 14, "font-weight": 600 });
  lab(gx2, GB + 20, "−TS", { "text-anchor": "middle", style: "fill: var(--vf-teal)", "font-size": 14, "font-weight": 600 });
  lab(gx3 + 8, GB + 20, "gap", { "text-anchor": "middle", style: "fill: var(--vf-red)", "font-size": 14, "font-weight": 600 });
  const offLab = lab(gx1 + 17, GT + 14, "off scale", { "text-anchor": "middle", style: muted, "font-size": 12 });

  const status = html("div", "vf-status", root);
  if (get("status", true) === false) status.style.display = "none";
  const note = html("div", "vf-note", root);
  if (get("note", true) === false) note.style.display = "none";
  note.innerHTML = "The trial is a Gaussian; the target is the Boltzmann distribution of the double well U = (x² − 1)², with temperature in units of the barrier. " +
    "Click or drag on the map to move the trial. Dashed circles mark the minima of the objective that is shown.";

  function drawMap() {
    for (const key in dirBtns) dirBtns[key].classList.toggle("vf-active", key === direction);
    mapTitle.textContent = direction === "qp" ? "map of D(q‖p) = (F[q] − F) / kT" : "map of D(p‖q)";
    for (let j = 0; j < NY; j++) for (let i = 0; i < NX; i++) {
      const m = -MU_MAX + (i + 0.5) / NX * 2 * MU_MAX, s = SIG_MAX - (j + 0.5) / NY * (SIG_MAX - SIG_MIN);
      const v = objective(m, s, tgt, direction);
      cells[j * NX + i].setAttribute("fill-opacity", Math.pow(Math.max(0, Math.min(1, v / DCLIP)), 0.7).toFixed(3));
    }
    const mins = direction === "qp" ? stationary(kT) : [[0, Math.sqrt(tgt.m2)]];
    for (let i = 0; i < 3; i++) {
      const on = i < mins.length;
      minMarks[i].setAttribute("visibility", on ? "visible" : "hidden");
      if (on) { minMarks[i].setAttribute("cx", MX(mins[i][0])); minMarks[i].setAttribute("cy", MY(mins[i][1])); }
    }
    let d = `M${X(-XR)},${PB}`;
    for (let i = 0; i <= 220; i++) { const x = -XR + 2 * XR * i / 220; d += "L" + X(x).toFixed(1) + "," + PY(tgt.density(x)).toFixed(1); }
    tgtPath.setAttribute("d", d + `L${X(XR)},${PB}Z`);
    const yf = GY(tgt.F);
    floorRect.setAttribute("y", yf); floorRect.setAttribute("height", Math.max(0, GB - yf));
    floorLine.setAttribute("y1", yf); floorLine.setAttribute("y2", yf);
    floorLab.setAttribute("y", Math.min(GB - 5, yf + 17));
  }

  function draw() {
    sK.val.textContent = kT.toFixed(2); sM.val.textContent = (mu < 0 ? "−" : "") + Math.abs(mu).toFixed(2); sS.val.textContent = sigma.toFixed(2);
    sK.input.value = kT; sM.input.value = mu; sS.input.value = sigma;
    bRun.textContent = running ? "stop" : "descend"; bRun.classList.toggle("vf-active", running);

    let d = `M${X(-XR)},${PB}`;
    for (let i = 0; i <= 220; i++) {
      const x = -XR + 2 * XR * i / 220, q = Math.exp(-(x - mu) * (x - mu) / (2 * sigma * sigma)) / Math.sqrt(2 * Math.PI * sigma * sigma);
      d += "L" + X(x).toFixed(1) + "," + PY(q).toFixed(1);
    }
    qPath.setAttribute("d", d + `L${X(XR)},${PB}Z`);

    dot.setAttribute("cx", MX(mu)); dot.setAttribute("cy", MY(sigma));
    let pd = "";
    for (let i = 0; i < path.length; i++) pd += (i ? "L" : "M") + MX(path[i][0]).toFixed(1) + "," + MY(path[i][1]).toFixed(1);
    pathLine.setAttribute("d", pd);

    const E = trialEnergy(mu, sigma), TS = kT * trialEntropy(sigma), Fq = E - TS;
    const dqp = klReverse(mu, sigma, tgt), dpq = klForward(mu, sigma, tgt);
    eArrow.setAttribute("y1", GY(0)); eArrow.setAttribute("y2", GY(E));
    sArrow.setAttribute("y1", GY(E)); sArrow.setAttribute("y2", GY(Fq));
    sArrow.setAttribute("visibility", Math.abs(GY(E) - GY(Fq)) < 3 ? "hidden" : "visible");
    link.setAttribute("y1", GY(E)); link.setAttribute("y2", GY(E));
    fLine.setAttribute("y1", GY(Fq)); fLine.setAttribute("y2", GY(Fq));
    gapLine.setAttribute("y1", GY(Fq)); gapLine.setAttribute("y2", GY(tgt.F));
    fLab.setAttribute("y", GY(Fq) - 6);
    gapLab.setAttribute("y", (GY(Fq) + GY(tgt.F)) / 2 + 5);
    gapLab.textContent = GY(tgt.F) - GY(Fq) > 26 ? "kT·D" : "";
    offLab.setAttribute("visibility", E > FMAX ? "visible" : "hidden");

    const g = gradient(mu, sigma, tgt, direction), atMin = Math.hypot(g[0], g[1]) < 0.02;
    let v;
    if (running) v = "Descending the gradient of the objective.";
    else if (!atMin) v = direction === "qp"
      ? "Not a minimum. Every Gaussian is above the floor; press descend to find the nearest best one."
      : "Not a minimum of D(p‖q). Press descend.";
    else if (direction === "pq") v = "Minimum of D(p‖q): the Gaussian has the mean and variance of p. It covers both wells, and its peak sits where p is small.";
    else if (Math.abs(mu) > 0.3) v = "A minimum of F[q]: the Gaussian sits in one well and ignores the other. The missing well costs about kT ln 2 = " + (kT * Math.LN2).toFixed(2) + ".";
    else v = "A minimum of F[q]: one Gaussian over both wells. It pays in energy for the probability it puts on the barrier.";
    const f2 = (y) => (y < 0 ? "−" : "") + Math.abs(y).toFixed(2);
    status.innerHTML = `⟨U⟩ = ${f2(E)} &nbsp; −TS = ${f2(-TS)} &nbsp; F[q] = ${f2(Fq)} &nbsp; exact F = ${f2(tgt.F)} &nbsp; ` +
      `gap = ${dqp.toFixed(2)} k<sub>B</sub>T &nbsp; D(q‖p) = ${dqp.toFixed(2)} &nbsp; D(p‖q) = ${dpq < 100 ? dpq.toFixed(2) : "> 100"}<br>${v}`;
  }

  function stop() { running = false; cancelAnimationFrame(raf); }
  function go() {
    running = true; path = [[mu, sigma]];
    const tick = () => {
      if (!alive || !running) return;
      for (let k = 0; k < 2 && running; k++) {
        const r = descendStep(mu, sigma, tgt, direction);
        if (!r.moved) { running = false; break; }
        mu = r.mu; sigma = r.sigma; path.push([mu, sigma]);
      }
      draw();
      if (running) raf = requestAnimationFrame(tick);
    };
    draw();
    raf = requestAnimationFrame(tick);
  }

  sK.input.addEventListener("input", () => { stop(); kT = +sK.input.value; tgt = target(kT); path = []; drawMap(); draw(); });
  sM.input.addEventListener("input", () => { stop(); mu = clampMu(+sM.input.value); path = []; draw(); });
  sS.input.addEventListener("input", () => { stop(); sigma = clampSig(+sS.input.value); path = []; draw(); });

  // click or drag on the map to place the trial
  let dragging = false;
  const place = (ev) => {
    const r = plot.getBoundingClientRect();
    if (!r.width || !r.height) return;
    const px = (ev.clientX - r.left) / r.width * W, py = (ev.clientY - r.top) / r.height * H;
    stop(); path = [];
    mu = clampMu(-MU_MAX + (px - ML) / (MR - ML) * 2 * MU_MAX);
    sigma = clampSig(SIG_MIN + (MB - py) / (MB - MT) * (SIG_MAX - SIG_MIN));
    draw();
  };
  mapRect.addEventListener("pointerdown", (ev) => { dragging = true; if (mapRect.setPointerCapture) mapRect.setPointerCapture(ev.pointerId); place(ev); });
  mapRect.addEventListener("pointermove", (ev) => { if (dragging) place(ev); });
  const endDrag = () => { dragging = false; };
  mapRect.addEventListener("pointerup", endDrag);
  mapRect.addEventListener("pointercancel", endDrag);

  const html0 = typeof document !== "undefined" ? document.documentElement : null;
  const syncDark = () => {
    const dark = !!html0 && html0.classList.contains("dark");
    if (dark !== root.classList.contains("vf-dark")) root.classList.toggle("vf-dark", dark);
  };
  const obs = html0 && typeof MutationObserver !== "undefined" ? new MutationObserver(syncDark) : null;
  if (obs) obs.observe(html0, { attributes: true, attributeFilter: ["class"] });

  syncDark();
  drawMap(); draw();
  return () => { alive = false; stop(); if (obs) obs.disconnect(); };
}

export default { render };
export { U, target, trialEnergy, trialEntropy, freeEnergy, klReverse, klForward, objective, gradient, descendStep, descend, stationary };
