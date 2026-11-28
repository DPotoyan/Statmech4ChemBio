// The maximum-entropy die: fix the average roll and see the least biased probabilities that give it.
//
// Maximizing S = -sum p_k ln p_k with sum p_k = 1 and sum k p_k = <x> gives p_k = exp(-B k) / Z, Z = sum_k exp(-B k).
// The multiplier B is found from the constraint by bisection (the mean falls monotonically as B rises). B = 0 is the
// fair die, the maximum of the entropy; B < 0 favors high faces, B > 0 suppresses them, as 1/T does for high energies.
// Left: the probabilities of the faces (dashed: the fair die). Right: the entropy against the average, with the
// present setting marked.
//
// anywidget shape, export default { render({ model, el }) }, reading only model.get. No dependencies.
// Model keys, optional: fontSize (CSS size), sides (2 to 12, default 6), mean (the starting average, default the fair
// one), status and note (false hides the verdict or the description).

const TEAL = "#107895", CARDINAL = "#C8102E", ORANGE = "#e07b00";
const SVGNS = "http://www.w3.org/2000/svg";

// the die p_k = exp(-B k) / Z for k = 1..n, with its mean, entropy (nats) and ln Z
function dieFromB(B, n = 6) {
  const shift = Math.max(-B, -B * n);                                // largest exponent, subtracted for stability
  const p = new Array(n);
  let Z = 0;
  for (let k = 1; k <= n; k++) { p[k - 1] = Math.exp(-B * k - shift); Z += p[k - 1]; }
  let mean = 0, S = 0;
  for (let k = 1; k <= n; k++) {
    p[k - 1] /= Z;
    mean += k * p[k - 1];
    if (p[k - 1] > 0) S -= p[k - 1] * Math.log(p[k - 1]);
  }
  return { B, p, mean, S, logZ: Math.log(Z) + shift };
}

// the multiplier B that gives the target average: bisection, since the mean decreases as B increases
function solveB(target, n = 6) {
  let lo = -60, hi = 60;
  for (let it = 0; it < 90; it++) {
    const mid = 0.5 * (lo + hi);
    if (dieFromB(mid, n).mean > target) lo = mid; else hi = mid;
  }
  return 0.5 * (lo + hi);
}

function maxentDie(target, n = 6) {
  const t = Math.max(1 + 1e-6, Math.min(n - 1e-6, target));
  return dieFromB(solveB(t, n), n);
}

const W = 1000, H = 380, PL = 62, PR = 590, PT = 24, PB = 330, QL = 690, QR = 980;

const CSS = `
.md-root { --md-fg: #212529; --md-muted: #6c757d; --md-border: #ced4da; --md-btn: #f8f9fa; --md-card: #ffffff;
  --md-teal: ${TEAL}; --md-orange: ${ORANGE}; --md-red: ${CARDINAL}; --md-on: #e7f1f4; --md-grid: #e9ecef;
  color: var(--md-fg); background: var(--md-card); border: 1px solid var(--md-border); border-radius: 10px;
  padding: 0.7em 1em; text-align: left; line-height: 1.4; letter-spacing: normal; font-family: inherit;
  box-sizing: border-box; max-width: 100%; margin: 0.6em 0 1.2em; }
.md-root.md-dark { --md-fg: #e9ecef; --md-muted: #adb5bd; --md-border: #495057; --md-btn: #2b3035; --md-card: #1e2125;
  --md-teal: #45a9c6; --md-orange: #f59f3a; --md-red: #f05d6f; --md-on: #1f3a44; --md-grid: #343a40; }
.md-controls { display: flex; flex-wrap: wrap; align-items: center; gap: 0.4em 1.2em; margin: 0 0 0.3em; }
.md-btn { font: inherit; color: var(--md-fg); background: var(--md-btn); border: 1px solid var(--md-border);
  border-radius: 999px; padding: 0.12em 0.75em; cursor: pointer; line-height: 1.5; margin: 0; }
.md-btn:hover { border-color: ${TEAL}; }
.md-slider { display: flex; align-items: center; gap: 0.5em; }
.md-slider input { width: 14em; max-width: 50vw; accent-color: ${TEAL}; }
.md-val { font-variant-numeric: tabular-nums; min-width: 2.6em; color: var(--md-muted); }
.md-plot { display: block; width: 100%; height: auto; }
.md-plot text { font-family: inherit; fill: var(--md-fg); }
.md-status { font-weight: 600; margin: 0.2em 0 0; min-height: 2.8em; font-variant-numeric: tabular-nums; }
.md-note { color: var(--md-muted); }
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
  const root = html("div", "md-root", el);
  root.setAttribute("data-prevent-swipe", "");
  root.style.fontSize = get("fontSize", "15px");

  const n = Math.max(2, Math.min(12, Math.round(+get("sides", 6)) || 6));
  const fair = (n + 1) / 2, MIN = 1.05, MAX = n - 0.05, SMAX = Math.log(n);
  let mean = Math.max(MIN, Math.min(MAX, +get("mean", fair) || fair));

  // controls
  const controls = html("div", "md-controls", root);
  const box = html("label", "md-slider", controls);
  html("span", null, box).textContent = "average roll ⟨x⟩";
  const input = html("input", null, box); input.type = "range"; input.min = MIN; input.max = MAX; input.step = 0.05; input.value = mean;
  const val = html("span", "md-val", box);
  input.addEventListener("change", () => input.blur());
  const bFair = html("button", "md-btn", controls, "fair die"); bFair.type = "button";

  // plot: bars on the left, entropy against the average on the right
  const plot = svg("svg", { viewBox: `0 0 ${W} ${H}`, class: "md-plot", role: "img",
    "aria-label": "probabilities of the faces of the die, beside the entropy against the average roll" }, root);
  const lab = (x, y, s, o = {}) => { const t = svg("text", Object.assign({ x, y, "font-size": 17 }, o), plot); t.textContent = s; return t; };
  const muted = "fill: var(--md-muted)";
  const Y = (p) => PB - p * (PB - PT);                                // probability 0..1
  for (const p of [0, 0.25, 0.5, 0.75, 1]) {
    svg("line", { x1: PL, x2: PR, y1: Y(p), y2: Y(p), stroke: "var(--md-grid)" }, plot);
    lab(PL - 10, Y(p) + 6, p, { "text-anchor": "end", style: muted });
  }
  lab(16, (PT + PB) / 2, "probability", { "text-anchor": "middle", transform: `rotate(-90 16 ${(PT + PB) / 2})`, style: muted });
  lab((PL + PR) / 2, PB + 44, "face of the die", { "text-anchor": "middle", style: muted });
  const slot = (PR - PL) / n, bw = Math.min(64, slot * 0.66);
  const bars = [], nums = [];
  for (let k = 1; k <= n; k++) {
    const cx = PL + (k - 0.5) * slot;
    bars.push(svg("rect", { x: cx - bw / 2, width: bw, fill: "var(--md-teal)", rx: 3 }, plot));
    nums.push(lab(cx, 0, "", { "text-anchor": "middle", "font-size": 15 }));
    lab(cx, PB + 21, k, { "text-anchor": "middle" });
  }
  svg("line", { x1: PL, x2: PR, y1: Y(1 / n), y2: Y(1 / n), stroke: "var(--md-muted)", "stroke-width": 1.6, "stroke-dasharray": "6 5" }, plot);
  // legend at the top center: the middle faces never get tall enough to reach it
  lab((PL + PR) / 2, PT + 16, `dashed: the fair die, 1/${n}`, { "text-anchor": "middle", style: muted, "font-size": 15 });

  const SX = (m) => QL + (m - 1) / (n - 1) * (QR - QL), SY = (s) => PB - (s / (SMAX * 1.08)) * (PB - PT);
  svg("line", { x1: QL, x2: QR, y1: PB, y2: PB, stroke: "var(--md-muted)" }, plot);
  svg("line", { x1: QL, x2: QL, y1: PT, y2: PB, stroke: "var(--md-muted)" }, plot);
  svg("line", { x1: QL, x2: QR, y1: SY(SMAX), y2: SY(SMAX), stroke: "var(--md-muted)", "stroke-width": 1.4, "stroke-dasharray": "6 5" }, plot);
  lab(QR, SY(SMAX) - 7, `ln ${n} = ${SMAX.toFixed(2)}`, { "text-anchor": "end", style: muted, "font-size": 15 });
  lab(QL - 8, PB + 6, "0", { "text-anchor": "end", style: muted });
  lab(QL, PB + 21, "1", { "text-anchor": "middle", style: muted });
  lab(QR, PB + 21, n, { "text-anchor": "middle", style: muted });
  lab((QL + QR) / 2, PB + 44, "average roll ⟨x⟩", { "text-anchor": "middle", style: muted });
  lab(QL + 10, PT + 16, "entropy S (nats)", { style: muted });
  let dS = "";
  for (let i = 0; i <= 160; i++) {
    const m = 1 + (n - 1) * i / 160, s = i === 0 || i === 160 ? 0 : maxentDie(m, n).S;
    dS += (i ? "L" : "M") + SX(m).toFixed(1) + "," + SY(s).toFixed(1);
  }
  svg("path", { d: dS, fill: "none", stroke: "var(--md-fg)", "stroke-width": 2.6 }, plot);
  const drop = svg("line", { stroke: "var(--md-red)", "stroke-width": 1.4, "stroke-dasharray": "4 4" }, plot);
  const dot = svg("circle", { r: 7, fill: "var(--md-red)" }, plot);

  const status = html("div", "md-status", root);
  if (get("status", true) === false) status.style.display = "none";
  const note = html("div", "md-note", root);
  if (get("note", true) === false) note.style.display = "none";
  note.innerHTML = `Least biased ${n}-sided die with the chosen average: p<sub>k</sub> = e<sup>−Bk</sup>/Z, the maximum of ` +
    "S = −Σ p<sub>k</sub> ln p<sub>k</sub> under the constraint. Dashed: the fair die and its entropy.";

  function update() {
    const d = maxentDie(mean, n), isFair = Math.abs(mean - fair) < 0.026;
    val.textContent = mean.toFixed(2);
    d.p.forEach((p, i) => {
      bars[i].setAttribute("y", Y(p)); bars[i].setAttribute("height", Math.max(0, PB - Y(p)));
      nums[i].setAttribute("y", Y(p) - 7); nums[i].textContent = p < 0.0005 ? "0" : p.toFixed(p < 0.01 ? 3 : 2);
    });
    dot.setAttribute("cx", SX(mean)); dot.setAttribute("cy", SY(d.S));
    for (const [k, v] of [["x1", SX(mean)], ["x2", SX(mean)], ["y1", PB], ["y2", SY(d.S)]]) drop.setAttribute(k, v);
    const B = isFair ? 0 : d.B;
    let v;
    if (isFair) v = "No tilt is needed: B = 0, every face is equally likely, and the entropy is at its maximum.";
    else if (B < 0) v = `Average above ${fair}: B is negative, so high faces are exponentially favored.`;
    else v = `Average below ${fair}: B is positive, so high faces are exponentially suppressed, as high energies are at temperature 1/B.`;
    status.innerHTML = `B = ${B.toFixed(3)} &nbsp; Z = ${Math.exp(d.logZ).toPrecision(4)} &nbsp; S = ${d.S.toFixed(3)} nats ` +
      `(${(d.S / Math.LN2).toFixed(2)} bits)<br>${v}`;
  }

  input.addEventListener("input", () => { mean = +input.value; update(); });
  bFair.addEventListener("click", () => { bFair.blur(); mean = Math.max(MIN, Math.min(MAX, fair)); input.value = mean; update(); });

  const html0 = typeof document !== "undefined" ? document.documentElement : null;
  const syncDark = () => {
    const dark = !!html0 && html0.classList.contains("dark");
    if (dark !== root.classList.contains("md-dark")) root.classList.toggle("md-dark", dark);
  };
  const obs = html0 && typeof MutationObserver !== "undefined" ? new MutationObserver(syncDark) : null;
  if (obs) obs.observe(html0, { attributes: true, attributeFilter: ["class"] });

  update();
  syncDark();
  return () => { if (obs) obs.disconnect(); };
}

export default { render };
export { dieFromB, solveB, maxentDie };
