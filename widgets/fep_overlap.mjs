// Free-energy perturbation and the overlap problem, on two harmonic wells.
//
// State 0 is the well U0 = x^2 / 2 and state 1 the same well moved by d: U1 = (x - d)^2 / 2, in units of kT and of
// the thermal width. The free-energy difference is exactly zero. Samples x of state 0 are Gaussian random numbers.
//   energy difference of a sample     dU = U1 - U0 = d^2 / 2 - d x
//   perturbation estimate             dF = -ln < exp(-dU) >_0
//   distribution of dU in state 0     Gaussian, mean +d^2 / 2, standard deviation d
//   integrand P0(dU) exp(-dU)         Gaussian, mean -d^2 / 2, standard deviation d   (the distribution in state 1)
//   samples needed                    about exp(d^2)
// Left: the two Boltzmann distributions and the samples of state 0. Middle: the histogram of dU against the
// integrand of the average. Right: the estimate from 30 independent sets of samples.
//
// anywidget shape, export default { render({ model, el }) }, reading only model.get. No dependencies.
// Model keys, optional: fontSize (CSS size), d (displacement, 0 to 5, default 2), n (number of samples, 10 to 10000,
// default 1000), note (false hides the caption).

const TEAL = "#107895", CARDINAL = "#C8102E", ORANGE = "#e07b00";
const SVGNS = "http://www.w3.org/2000/svg";
const NMAX = 10000, REPEATS = 30;

// seeded generator of standard normal numbers
function normals(count, seed) {
  let a = seed >>> 0;
  const uni = () => { a = (a + 0x6D2B79F5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  const out = new Float64Array(count);
  for (let i = 0; i < count; i += 2) {
    const r = Math.sqrt(-2 * Math.log(uni() + 1e-300)), p = 2 * Math.PI * uni();
    out[i] = r * Math.cos(p); if (i + 1 < count) out[i + 1] = r * Math.sin(p);
  }
  return out;
}
// perturbation estimate of dF from the first n samples x of state 0, and the share of the largest term
function fep(x, n, d, offset = 0) {
  let m = -Infinity;
  for (let i = 0; i < n; i++) { const e = d * x[offset + i] - 0.5 * d * d; if (e > m) m = e; }
  let s = 0;
  for (let i = 0; i < n; i++) s += Math.exp(d * x[offset + i] - 0.5 * d * d - m);
  return { dF: -(m + Math.log(s / n)), top: 1 / s };
}
const gauss = (u, mu, s) => Math.exp(-0.5 * ((u - mu) / s) ** 2) / (s * Math.sqrt(2 * Math.PI));

const W = 1000, H = 400, PT = 24, PB = 338;
const A0 = 30, A1 = 340, B0 = 400, B1 = 730, C0 = 815, C1 = 975;

const CSS = `
.fo-root { --fo-fg: #212529; --fo-muted: #6c757d; --fo-border: #ced4da; --fo-btn: #f8f9fa; --fo-card: #ffffff;
  --fo-teal: ${TEAL}; --fo-orange: ${ORANGE}; --fo-red: ${CARDINAL};
  color: var(--fo-fg); background: var(--fo-card); border: 1px solid var(--fo-border); border-radius: 10px;
  padding: 0.7em 1em; text-align: left; line-height: 1.4; letter-spacing: normal; font-family: inherit;
  box-sizing: border-box; max-width: 100%; margin: 0.6em 0 1.2em; }
.fo-root.fo-dark { --fo-fg: #e9ecef; --fo-muted: #adb5bd; --fo-border: #495057; --fo-btn: #2b3035; --fo-card: #1e2125;
  --fo-teal: #45a9c6; --fo-orange: #f59f3a; --fo-red: #f05d6f; }
.fo-controls { display: flex; flex-wrap: wrap; align-items: center; gap: 0.4em 1.4em; margin: 0 0 0.4em; }
.fo-btn { font: inherit; color: var(--fo-fg); background: var(--fo-btn); border: 1px solid var(--fo-border);
  border-radius: 999px; padding: 0.12em 0.75em; cursor: pointer; line-height: 1.5; margin: 0; }
.fo-btn:hover { border-color: ${TEAL}; }
.fo-slider { display: flex; align-items: center; gap: 0.5em; }
.fo-slider input { width: 9em; accent-color: ${TEAL}; }
.fo-slider .fo-val { min-width: 3.4em; font-variant-numeric: tabular-nums; }
.fo-plot { display: block; width: 100%; height: auto; }
.fo-plot text { font-family: inherit; fill: var(--fo-fg); }
.fo-status { font-weight: 600; margin: 0.2em 0 0; min-height: 4.3em; font-variant-numeric: tabular-nums; }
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
const fm = (v) => v.toFixed(2).replace("-", "−");
const fmtN = (v) => (v < 1e4 ? Math.round(v).toLocaleString("en-US") : v.toExponential(0).replace("e+", " × 10^"));

function render({ model, el }) {
  const get = (k, d) => { try { const v = model.get(k); return v === undefined || v === null ? d : v; } catch (e) { return d; } };
  const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));

  const style = html("style", null, el); style.textContent = CSS;
  const root = html("div", "fo-root", el);
  root.setAttribute("data-prevent-swipe", "");
  root.style.fontSize = get("fontSize", "15px");

  let d = clamp(+get("d", 2), 0, 5);
  let logn = Math.log10(clamp(+get("n", 1000), 10, NMAX));
  let seed = 11;
  let x = normals(NMAX * REPEATS, seed);

  // controls
  const controls = html("div", "fo-controls", root);
  const slider = (label, min, max, step, value, fn) => {
    const wrap = html("label", "fo-slider", controls);
    html("span", null, wrap, label);
    const s = html("input", null, wrap); s.type = "range"; s.min = min; s.max = max; s.step = step; s.value = value;
    const v = html("span", "fo-val", wrap);
    s.addEventListener("input", () => { fn(+s.value); draw(); });
    return { s, v };
  };
  const sD = slider("displacement d", 0, 5, 0.05, d, (v) => { d = v; });
  const sN = slider("samples N", 1, 4, 0.01, logn, (v) => { logn = v; });
  const again = html("button", "fo-btn", controls, "new samples"); again.type = "button";
  again.addEventListener("click", () => { again.blur(); seed += 1; x = normals(NMAX * REPEATS, seed); draw(); });

  const plot = svg("svg", { viewBox: `0 0 ${W} ${H}`, class: "fo-plot", role: "img",
    "aria-label": "Two displaced wells, the distribution of the energy difference, and the scatter of the estimate" }, root);
  const id = "fo-" + Math.random().toString(36).slice(2, 8);
  const defs = svg("defs", {}, plot);
  svg("rect", { x: A0, y: PT, width: A1 - A0, height: PB - PT }, svg("clipPath", { id: id + "a" }, defs));
  svg("rect", { x: B0, y: PT, width: B1 - B0, height: PB - PT }, svg("clipPath", { id: id + "b" }, defs));
  svg("rect", { x: C0, y: PT - 6, width: C1 - C0, height: PB - PT + 12 }, svg("clipPath", { id: id + "c" }, defs));
  const muted = "fill: var(--fo-muted)";
  const axis = (x0, x1) => svg("line", { x1: x0, x2: x1, y1: PB, y2: PB, stroke: "var(--fo-muted)" }, plot);

  // left: the two distributions in x, from -3.5 to 8.5
  const XA0 = -3.5, XA1 = 8.5, PMAX = 0.46;
  const xa = (v) => A0 + (v - XA0) / (XA1 - XA0) * (A1 - A0), ya = (p) => PB - (p / PMAX) * (PB - PT);
  axis(A0, A1);
  for (let v = -2; v <= 8; v += 2) {
    svg("line", { x1: xa(v), x2: xa(v), y1: PB, y2: PB + 6, stroke: "var(--fo-muted)" }, plot);
    svg("text", { x: xa(v), y: PB + 25, "font-size": 18, "text-anchor": "middle", style: muted }, plot).textContent = v;
  }
  svg("text", { x: (A0 + A1) / 2, y: H - 6, "font-size": 18, "text-anchor": "middle", style: muted }, plot).textContent = "position x";
  const gA = svg("g", { "clip-path": `url(#${id}a)` }, plot);
  const p0 = svg("path", { fill: "var(--fo-teal)", "fill-opacity": 0.25, stroke: "var(--fo-teal)", "stroke-width": 2.6 }, gA);
  const p1 = svg("path", { fill: "var(--fo-red)", "fill-opacity": 0.18, stroke: "var(--fo-red)", "stroke-width": 2.6 }, gA);
  const rug = svg("path", { fill: "none", stroke: "var(--fo-teal)", "stroke-width": 1.2, "stroke-opacity": 0.55 }, gA);
  svg("text", { x: A0 + 6, y: PT + 16, "font-size": 17, "font-weight": 600, style: "fill: var(--fo-teal)" }, plot).textContent = "state 0, sampled";
  const lab1 = svg("text", { y: PT + 16, "font-size": 17, "font-weight": 600, "text-anchor": "end", style: "fill: var(--fo-red)" }, plot);
  lab1.textContent = "state 1"; lab1.setAttribute("x", A1 - 4);

  // middle: the distribution of dU
  axis(B0, B1);
  svg("text", { x: (B0 + B1) / 2, y: H - 6, "font-size": 18, "text-anchor": "middle", style: muted }, plot).textContent = "energy difference ΔU / kT";
  const gB = svg("g", { "clip-path": `url(#${id}b)` }, plot);
  const hist = svg("path", { fill: "var(--fo-teal)", "fill-opacity": 0.4, stroke: "none" }, gB);
  const c0 = svg("path", { fill: "none", stroke: "var(--fo-teal)", "stroke-width": 2.6 }, gB);
  const c1 = svg("path", { fill: "var(--fo-red)", "fill-opacity": 0.18, stroke: "var(--fo-red)", "stroke-width": 2.6 }, gB);
  const ticksB = svg("g", {}, plot);
  svg("text", { x: B1 - 4, y: PT + 16, "font-size": 17, "font-weight": 600, "text-anchor": "end", style: "fill: var(--fo-teal)" }, plot).textContent = "samples";
  svg("text", { x: B0 + 6, y: PT + 16, "font-size": 17, "font-weight": 600, style: "fill: var(--fo-red)" }, plot).textContent = "what the average needs";

  // right: the estimates of 30 sets of samples
  const FLO = -3, FHI = 8;
  const yc = (f) => PB - (clamp(f, FLO - 0.3, FHI + 0.3) - FLO) / (FHI - FLO) * (PB - PT);
  svg("line", { x1: C0, x2: C0, y1: PT, y2: PB, stroke: "var(--fo-muted)" }, plot);
  for (let f = -2; f <= FHI; f += 2) {
    svg("line", { x1: C0 - 6, x2: C0, y1: yc(f), y2: yc(f), stroke: "var(--fo-muted)" }, plot);
    svg("text", { x: C0 - 10, y: yc(f) + 6, "font-size": 18, "text-anchor": "end", style: muted }, plot).textContent = f;
  }
  svg("line", { x1: C0, x2: C1, y1: yc(0), y2: yc(0), stroke: "var(--fo-fg)", "stroke-width": 1.6 }, plot);
  svg("text", { x: C1, y: yc(0) + 20, "font-size": 16, "text-anchor": "end", style: muted }, plot).textContent = "exact";
  svg("text", { x: (C0 + C1) / 2, y: H - 6, "font-size": 18, "text-anchor": "middle", style: muted }, plot).textContent = "30 estimates";
  svg("text", { x: C0 - 44, y: (PT + PB) / 2, "font-size": 18, "text-anchor": "middle", style: muted,
    transform: `rotate(-90 ${C0 - 44} ${(PT + PB) / 2})` }, plot).textContent = "estimate of ΔF / kT";
  const gC = svg("g", { "clip-path": `url(#${id}c)` }, plot);
  const dots = [];
  for (let r = 0; r < REPEATS; r++) {
    dots.push(svg("circle", { cx: C0 + 14 + (C1 - C0 - 28) * ((r * 0.618034) % 1), r: r === 0 ? 7 : 5,
      fill: r === 0 ? "var(--fo-orange)" : "var(--fo-teal)", "fill-opacity": r === 0 ? 1 : 0.55 }, gC));
  }

  const status = html("div", "fo-status", root);
  if (get("note", true) === false) status.style.display = "none";

  function curve(fn, lo, hi, xs, ys, close) {
    let s = "";
    const n = 160;
    for (let i = 0; i <= n; i++) { const u = lo + (hi - lo) * i / n; s += (i ? "L" : "M") + xs(u).toFixed(1) + "," + ys(fn(u)).toFixed(1); }
    return close ? s + `L${xs(hi).toFixed(1)},${PB}L${xs(lo).toFixed(1)},${PB}Z` : s;
  }

  function draw() {
    const n = Math.round(10 ** logn);
    sD.v.textContent = d.toFixed(2); sN.v.textContent = n.toLocaleString("en-US");

    // left
    p0.setAttribute("d", curve((u) => gauss(u, 0, 1), XA0, XA1, xa, ya, true));
    p1.setAttribute("d", curve((u) => gauss(u, d, 1), XA0, XA1, xa, ya, true));
    let r = "";
    for (let i = 0; i < Math.min(n, 400); i++) r += `M${xa(x[i]).toFixed(1)},${PB}v-14`;
    rug.setAttribute("d", r);
    lab1.setAttribute("x", Math.max(xa(d) + 60, A0 + 250) > A1 - 4 ? A1 - 4 : Math.max(xa(d) + 60, A0 + 250));

    // middle: a window that holds both Gaussians
    const s = Math.max(d, 0.25), lo = -0.5 * d * d - 3.4 * s, hi = 0.5 * d * d + 3.4 * s;
    const xb = (u) => B0 + (u - lo) / (hi - lo) * (B1 - B0);
    const top = 1.25 * gauss(0, 0, s), yb = (p) => PB - (p / top) * (PB - PT);
    const nb = 44, counts = new Float64Array(nb), bw = (hi - lo) / nb;
    for (let i = 0; i < n; i++) { const k = Math.floor((0.5 * d * d - d * x[i] - lo) / bw); if (k >= 0 && k < nb) counts[k] += 1; }
    let h = "";
    for (let k = 0; k < nb; k++) {
      if (!counts[k]) continue;
      const y = yb(counts[k] / (n * bw));
      h += `M${xb(lo + k * bw).toFixed(1)},${PB}V${y.toFixed(1)}H${xb(lo + (k + 1) * bw).toFixed(1)}V${PB}Z`;
    }
    hist.setAttribute("d", d > 0.02 ? h : "");
    c0.setAttribute("d", curve((u) => gauss(u, 0.5 * d * d, s), lo, hi, xb, yb, false));
    c1.setAttribute("d", curve((u) => gauss(u, -0.5 * d * d, s), lo, hi, xb, yb, true));
    ticksB.textContent = "";
    const span = hi - lo, step = span > 40 ? 10 : span > 16 ? 5 : span > 8 ? 2 : 1;
    for (let v = Math.ceil(lo / step) * step; v <= hi; v += step) {
      svg("line", { x1: xb(v), x2: xb(v), y1: PB, y2: PB + 6, stroke: "var(--fo-muted)" }, ticksB);
      svg("text", { x: xb(v), y: PB + 25, "font-size": 18, "text-anchor": "middle", style: muted }, ticksB).textContent = v;
    }

    // right: one estimate per set of samples
    let lowest = Infinity, highest = -Infinity;
    const first = fep(x, n, d, 0);
    for (let k = 0; k < REPEATS; k++) {
      const f = fep(x, n, d, k * NMAX).dF;
      dots[k].setAttribute("cy", yc(f).toFixed(1));
      if (f < lowest) lowest = f; if (f > highest) highest = f;
    }
    const need = Math.exp(d * d);
    const spread = Math.sqrt((need - 1) / n);      // expected error of one estimate, in kT
    const verdict = spread < 0.15 ? "The samples cover what the average needs, and every set gives the right answer."
      : n >= need ? "The samples just reach what the average needs. The estimates scatter by a few tenths of kT."
        : "The samples do not reach what the average needs. Most estimates are too high, a few are far too low, and one sample decides each of them.";
    status.innerHTML = `This set of samples (orange): ΔF = ${fm(first.dF)} kT, and its largest term carries ` +
      `${(100 * first.top).toFixed(first.top < 0.1 ? 1 : 0)}% of the average. &nbsp; The 30 sets range from ` +
      `${fm(lowest)} to ${fm(highest)} kT. &nbsp; Samples needed: about ${fmtN(need)}.<br>${verdict}`;
  }

  const html0 = typeof document !== "undefined" ? document.documentElement : null;
  const syncDark = () => {
    const dark = !!html0 && html0.classList.contains("dark");
    if (dark !== root.classList.contains("fo-dark")) root.classList.toggle("fo-dark", dark);
  };
  const obs = html0 && typeof MutationObserver !== "undefined" ? new MutationObserver(syncDark) : null;
  if (obs) obs.observe(html0, { attributes: true, attributeFilter: ["class"] });

  syncDark();
  draw();
  return () => { if (obs) obs.disconnect(); };
}

export default { render };
export { normals, fep, gauss };
