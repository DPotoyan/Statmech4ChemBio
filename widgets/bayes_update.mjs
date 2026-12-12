// Bayesian updating, live: a rate constant inferred from lifetimes that arrive one at a time.
//
// A molecule leaves a state with a hidden rate constant k, so its lifetimes are exponential, p(t | k) = k exp(-k t).
// After N lifetimes with sum S the likelihood is k^N exp(-k S), and with a prior proportional to k^(a0 - 1) exp(-b0 k)
// the posterior is a Gamma density proportional to k^(a - 1) exp(-b k), with a = a0 + N and b = b0 + S.
// Three priors, all restricted to 0 < k <= 4: flat (a0 = 1, b0 = 0), Jeffreys 1/k (a0 = 0, b0 = 0), and a strong
// prior centred on k = 3 (a0 = 12, b0 = 4).
// Left: the lifetimes (histogram and the last few as ticks) with the exponential density of the maximum-likelihood
// rate. Middle: the posterior density with its central 95% interval shaded, the prior, the maximum-likelihood value
// and the posterior mean. Right: the same posterior as an energy, E(k) = -ln posterior, above its minimum, with the
// parabola of the Laplace approximation. The energy grows in proportion to N, so the well narrows as 1/sqrt(N).
//
// anywidget shape, export default { render({ model, el }) }, reading only model.get. No dependencies.
// Model keys, optional: fontSize (CSS size), truth (the hidden rate, 0.4 to 2.5, default 1), prior ("flat",
// "jeffreys" or "strong", default "flat"), reveal (true shows the hidden rate from the start), status and note
// (false hides the verdict or the description).

const TEAL = "#107895", CARDINAL = "#C8102E", ORANGE = "#e07b00";
const SVGNS = "http://www.w3.org/2000/svg";

const PRIORS = {
  flat: { label: "flat prior", a: 1, b: 0 },
  jeffreys: { label: "Jeffreys prior 1/k", a: 0, b: 0 },
  strong: { label: "strong prior near k = 3", a: 12, b: 4 },
};

// a small seeded generator (mulberry32), so that tests are reproducible
function seeded(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// one exponential lifetime with rate k
function drawLifetime(k, rand = Math.random) {
  return -Math.log(1 - rand()) / k;
}

// Gamma parameters of the posterior after n lifetimes with sum sumT: density proportional to k^(a - 1) exp(-b k)
function posteriorParams(prior, n, sumT) {
  return { a: prior.a + n, b: prior.b + sumT };
}

// equally spaced grid of rates on [lo, hi]
function rateGrid(lo = 0.005, hi = 4, n = 800) {
  const g = new Float64Array(n);
  for (let i = 0; i < n; i++) g[i] = lo + (hi - lo) * i / (n - 1);
  return g;
}

// The Gamma(a, b) density restricted to the grid and normalized there (trapezoid rule), with its summaries:
// p (density), energy (-ln p above its minimum), mean, sd, mode, and the central interval [lo, hi] of the given mass.
function gridPosterior(a, b, grid, mass = 0.95) {
  const n = grid.length, h = grid[1] - grid[0];
  const lnp = new Float64Array(n), p = new Float64Array(n), energy = new Float64Array(n);
  let top = -Infinity, imax = 0;
  for (let i = 0; i < n; i++) {
    lnp[i] = (a - 1) * Math.log(grid[i]) - b * grid[i];
    if (lnp[i] > top) { top = lnp[i]; imax = i; }
  }
  let z = 0;
  for (let i = 0; i < n; i++) { p[i] = Math.exp(lnp[i] - top); z += (i === 0 || i === n - 1 ? 0.5 : 1) * p[i]; }
  z *= h;
  let mean = 0, m2 = 0;
  for (let i = 0; i < n; i++) {
    p[i] /= z; energy[i] = top - lnp[i];
    const w = (i === 0 || i === n - 1 ? 0.5 : 1) * p[i] * h;
    mean += w * grid[i]; m2 += w * grid[i] * grid[i];
  }
  // central interval from the cumulative distribution, by linear interpolation
  const tail = (1 - mass) / 2;
  let c = 0, lo = grid[0], hi = grid[n - 1], gotLo = false, gotHi = false;
  for (let i = 1; i < n; i++) {
    const dc = 0.5 * (p[i - 1] + p[i]) * h;
    if (!gotLo && c + dc >= tail) { lo = grid[i - 1] + h * (tail - c) / dc; gotLo = true; }
    if (!gotHi && c + dc >= 1 - tail) { hi = grid[i - 1] + h * (1 - tail - c) / dc; gotHi = true; }
    c += dc;
  }
  return { p, energy, mean, sd: Math.sqrt(Math.max(0, m2 - mean * mean)), mode: grid[imax], lo, hi };
}

// Laplace approximation of the Gamma(a, b) posterior, for a > 1: a Gaussian at the mode with the curvature of -ln p
function laplace(a, b) {
  if (!(a > 1) || !(b > 0)) return null;
  const mode = (a - 1) / b;
  return { mode, sd: mode / Math.sqrt(a - 1), curvature: (a - 1) / (mode * mode) };
}

const W = 1000, H = 408, T = 34, B = 330;
const AL = 55, AR = 300, BL = 375, BR = 650, CL = 735, CR = 975;
const TMAX = 6, KMAX = 4, EMAX = 8, NBIN = 18, NTICK = 60, NMAX = 500, NG = 800;
const KTMIN = 0.4, KTMAX = 2.5;

const CSS = `
.by-root { --by-fg: #212529; --by-muted: #6c757d; --by-border: #ced4da; --by-btn: #f8f9fa; --by-card: #ffffff;
  --by-teal: ${TEAL}; --by-orange: ${ORANGE}; --by-red: ${CARDINAL}; --by-grid: #e9ecef; --by-on: #e7f1f4;
  --by-fill: rgba(16,120,149,0.28); --by-bar: rgba(108,117,125,0.30);
  color: var(--by-fg); background: var(--by-card); border: 1px solid var(--by-border); border-radius: 10px;
  padding: 0.7em 1em; text-align: left; line-height: 1.4; letter-spacing: normal; font-family: inherit;
  box-sizing: border-box; max-width: 100%; margin: 0.6em 0 1.2em; }
.by-root.by-dark { --by-fg: #e9ecef; --by-muted: #adb5bd; --by-border: #495057; --by-btn: #2b3035; --by-card: #1e2125;
  --by-teal: #45a9c6; --by-orange: #f59f3a; --by-red: #f05d6f; --by-grid: #343a40; --by-on: #1f3a44;
  --by-fill: rgba(69,169,198,0.32); --by-bar: rgba(173,181,189,0.30); }
.by-controls { display: flex; flex-wrap: wrap; align-items: center; gap: 0.4em 1.2em; margin: 0 0 0.3em; }
.by-btns { display: flex; flex-wrap: wrap; gap: 0.35em; }
.by-btn { font: inherit; color: var(--by-fg); background: var(--by-btn); border: 1px solid var(--by-border);
  border-radius: 999px; padding: 0.12em 0.75em; cursor: pointer; line-height: 1.5; margin: 0; }
.by-btn:hover { border-color: ${TEAL}; }
.by-btn.by-active { border-color: var(--by-teal); background: var(--by-on); font-weight: 600; }
.by-plot { display: block; width: 100%; height: auto; }
.by-plot text { font-family: inherit; fill: var(--by-fg); }
.by-status { font-weight: 600; margin: 0.2em 0 0; min-height: 2.8em; font-variant-numeric: tabular-nums; }
.by-note { color: var(--by-muted); }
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
  const root = html("div", "by-root", el);
  root.setAttribute("data-prevent-swipe", "");
  root.style.fontSize = get("fontSize", "15px");

  let truth = +get("truth", 1);
  if (!isFinite(truth)) truth = 1;
  truth = Math.max(KTMIN, Math.min(KTMAX, truth));
  let prior = PRIORS[get("prior", "flat")] ? get("prior", "flat") : "flat";
  let revealed = get("reveal", false) === true;
  let running = true, data = [], sumT = 0, post, last = 0;
  const grid = rateGrid(0.005, KMAX, NG);

  // controls
  const controls = html("div", "by-controls", root);
  const btnsP = html("div", "by-btns", controls);
  const priorBtns = {};
  for (const key in PRIORS) {
    const b = html("button", "by-btn", btnsP, PRIORS[key].label); b.type = "button";
    b.addEventListener("click", () => { b.blur(); prior = key; update(); draw(); });
    priorBtns[key] = b;
  }
  const btns = html("div", "by-btns", controls);
  const button = (text, fn) => {
    const b = html("button", "by-btn", btns, text); b.type = "button";
    b.addEventListener("click", () => { b.blur(); fn(); });
    return b;
  };
  const add = (m) => {
    for (let i = 0; i < m && data.length < NMAX; i++) { const t = drawLifetime(truth); data.push(t); sumT += t; }
    update();
  };
  button("+1", () => { add(1); draw(); });
  button("+10", () => { add(10); draw(); });
  button("+100", () => { add(100); draw(); });
  const setRun = (on) => { running = on; bRun.textContent = running ? "pause" : "auto"; bRun.classList.toggle("by-active", running); };
  const bRun = button("pause", () => setRun(!running));
  const clear = () => { data = []; sumT = 0; update(); };
  button("clear data", () => { clear(); draw(); });
  button("new molecule", () => {
    truth = KTMIN + (KTMAX - KTMIN) * Math.random(); revealed = false; bRev.classList.toggle("by-active", false);
    clear(); setRun(true); draw();
  });
  const bRev = button("reveal k", () => { revealed = !revealed; bRev.classList.toggle("by-active", revealed); draw(); });
  bRev.classList.toggle("by-active", revealed);

  // plot: data on the left, posterior density in the middle, posterior energy on the right
  const plot = svg("svg", { viewBox: `0 0 ${W} ${H}`, class: "by-plot", role: "img",
    "aria-label": "Observed lifetimes, the posterior density of the rate constant, and the same posterior drawn as an energy" }, root);
  const lab = (x, y, str, o = {}) => { const e = svg("text", Object.assign({ x, y, "font-size": 16 }, o), plot); e.textContent = str; return e; };
  const muted = "fill: var(--by-muted)";
  const XT = (t) => AL + Math.min(t, TMAX) / TMAX * (AR - AL);
  const XK = (k) => BL + k / KMAX * (BR - BL);
  const XE = (k) => CL + k / KMAX * (CR - CL);
  const YE = (e) => B - Math.min(e, EMAX) / EMAX * (B - T);

  const id = "by-clip-" + (uid++);
  const defs = svg("defs", {}, plot);
  svg("rect", { x: AL, y: T, width: AR - AL, height: B - T }, svg("clipPath", { id: id + "a" }, defs));
  svg("rect", { x: BL, y: T, width: BR - BL, height: B - T }, svg("clipPath", { id: id + "b" }, defs));
  svg("rect", { x: CL, y: T, width: CR - CL, height: B - T }, svg("clipPath", { id: id + "c" }, defs));

  const axes = (l, r, ticks, X, xlabel, title) => {
    svg("line", { x1: l, x2: r, y1: B, y2: B, stroke: "var(--by-muted)" }, plot);
    svg("line", { x1: l, x2: l, y1: T, y2: B, stroke: "var(--by-muted)" }, plot);
    for (const v of ticks) {
      svg("line", { x1: X(v), x2: X(v), y1: B, y2: B + 5, stroke: "var(--by-muted)" }, plot);
      lab(X(v), B + 21, v, { "text-anchor": "middle", style: muted, "font-size": 14 });
    }
    lab((l + r) / 2, B + 44, xlabel, { "text-anchor": "middle", style: muted });
    lab(l, T - 12, title, { "font-size": 15, "font-weight": 600 });
  };

  // data panel
  axes(AL, AR, [0, 2, 4, 6], XT, "lifetime t", "data: lifetimes");
  const gA = svg("g", { "clip-path": `url(#${id}a)` }, plot);
  const barPath = svg("path", { fill: "var(--by-bar)", stroke: "none" }, gA);
  const ticks = [];
  for (let i = 0; i < NTICK; i++) ticks.push(svg("line", { y1: B - 14, y2: B, stroke: "var(--by-red)", "stroke-width": 1.6, "stroke-opacity": 0.7 }, gA));
  const truePath = svg("path", { fill: "none", stroke: "var(--by-orange)", "stroke-width": 2, "stroke-dasharray": "6 5" }, gA);
  const mlPath = svg("path", { fill: "none", stroke: "var(--by-teal)", "stroke-width": 2.4 }, gA);
  const mlLab = lab(AR - 4, T + 16, "", { "text-anchor": "end", style: "fill: var(--by-teal)", "font-size": 14, "font-weight": 600 });

  // posterior panel
  axes(BL, BR, [0, 1, 2, 3, 4], XK, "rate constant k", "posterior p(k | data)");
  const gB = svg("g", { "clip-path": `url(#${id}b)` }, plot);
  const ciPath = svg("path", { fill: "var(--by-fill)", stroke: "none" }, gB);
  const priorPath = svg("path", { fill: "none", stroke: "var(--by-muted)", "stroke-width": 1.6, "stroke-dasharray": "3 4" }, gB);
  const postPath = svg("path", { fill: "none", stroke: "var(--by-fg)", "stroke-width": 2.4, "stroke-linejoin": "round" }, gB);
  const mlLine = svg("line", { y1: T, y2: B, stroke: "var(--by-teal)", "stroke-width": 1.8, "stroke-dasharray": "6 5" }, gB);
  const meanLine = svg("line", { y1: T, y2: B, stroke: "var(--by-red)", "stroke-width": 1.8 }, gB);
  const trueLineB = svg("line", { y1: T, y2: B, stroke: "var(--by-orange)", "stroke-width": 2, "stroke-dasharray": "2 4" }, gB);
  // legend on one line under the panel, each entry in the color of its line
  const legend = svg("text", { x: (BL + BR) / 2, y: B + 66, "text-anchor": "middle", "font-size": 13.5, "font-weight": 600 }, plot);
  svg("tspan", { style: "fill: var(--by-teal)" }, legend).textContent = "dashed: max. likelihood";
  svg("tspan", { style: "fill: var(--by-red)", dx: 14 }, legend).textContent = "solid: posterior mean";
  const trueLeg = svg("tspan", { style: "fill: var(--by-orange)", dx: 14 }, legend);

  // energy panel
  axes(CL, CR, [0, 1, 2, 3, 4], XE, "rate constant k", "energy −ln p · dashed: Laplace");
  for (const e of [0, 2, 4, 6, 8]) lab(CL - 8, YE(e) + 5, e, { "text-anchor": "end", style: muted, "font-size": 14 });
  const gC = svg("g", { "clip-path": `url(#${id}c)` }, plot);
  svg("line", { x1: CL, x2: CR, y1: YE(2), y2: YE(2), stroke: "var(--by-grid)", "stroke-width": 1.5 }, gC);
  const lapPath = svg("path", { fill: "none", stroke: "var(--by-teal)", "stroke-width": 2, "stroke-dasharray": "6 5" }, gC);
  const enPath = svg("path", { fill: "none", stroke: "var(--by-fg)", "stroke-width": 2.4, "stroke-linejoin": "round" }, gC);
  const trueLineC = svg("line", { y1: T, y2: B, stroke: "var(--by-orange)", "stroke-width": 2, "stroke-dasharray": "2 4" }, gC);

  const status = html("div", "by-status", root);
  if (get("status", true) === false) status.style.display = "none";
  const note = html("div", "by-note", root);
  if (get("note", true) === false) note.style.display = "none";
  note.innerHTML = "A molecule leaves a state with a hidden rate constant k, and its lifetimes arrive one at a time. " +
    "The shaded band is the central 95% of the posterior, and the dotted grey curve is the prior. " +
    "On the right the same posterior is an energy, −ln p: every lifetime adds to it, so the well narrows as 1/√N.";

  function update() {
    for (const key in priorBtns) priorBtns[key].classList.toggle("by-active", key === prior);
    const { a, b } = posteriorParams(PRIORS[prior], data.length, sumT);
    post = gridPosterior(a, b, grid);
    post.a = a; post.b = b;
  }

  function draw() {
    const n = data.length, khat = n ? n / sumT : null;

    // data: histogram as a density, the last lifetimes as ticks, and the exponential of the maximum-likelihood rate
    const counts = new Float64Array(NBIN), bw = TMAX / NBIN;
    for (let i = 0; i < n; i++) counts[Math.min(NBIN - 1, Math.floor(data[i] / bw))]++;
    const dmax = Math.max(1.2, khat || 0, revealed ? truth : 0) * 1.08;
    const YD = (d) => B - Math.min(d, dmax) / dmax * (B - T);
    let p = "";
    for (let i = 0; i < NBIN; i++) {
      if (!counts[i]) continue;
      const y = YD(counts[i] / (n * bw)).toFixed(1);
      p += `M${XT(i * bw).toFixed(1)},${B}V${y}H${XT((i + 1) * bw).toFixed(1)}V${B}Z`;
    }
    barPath.setAttribute("d", p);
    for (let i = 0; i < NTICK; i++) {
      const j = n - 1 - i;
      ticks[i].setAttribute("visibility", j >= 0 ? "visible" : "hidden");
      if (j >= 0) { ticks[i].setAttribute("x1", XT(data[j]).toFixed(1)); ticks[i].setAttribute("x2", XT(data[j]).toFixed(1)); }
    }
    const expPath = (k) => {
      let d = "";
      for (let i = 0; i <= 120; i++) { const t = TMAX * i / 120; d += (i ? "L" : "M") + XT(t).toFixed(1) + "," + YD(k * Math.exp(-k * t)).toFixed(1); }
      return d;
    };
    mlPath.setAttribute("d", khat ? expPath(khat) : "");
    mlLab.textContent = khat ? "line: k̂ exp(−k̂ t)" : "";
    truePath.setAttribute("d", revealed ? expPath(truth) : "");

    // posterior density, prior, interval and markers
    const pri = gridPosterior(PRIORS[prior].a, PRIORS[prior].b, grid);
    let pmax = 0;
    for (let i = 0; i < NG; i++) if (post.p[i] > pmax) pmax = post.p[i];
    pmax = Math.max(pmax, 0.6) * 1.08;
    const YP = (v) => B - Math.min(v, pmax) / pmax * (B - T);
    let d = "", dp = "", dc = "";
    for (let i = 0; i < NG; i += 2) {
      const x = XK(grid[i]).toFixed(1);
      d += (d ? "L" : "M") + x + "," + YP(post.p[i]).toFixed(1);
      dp += (dp ? "L" : "M") + x + "," + YP(pri.p[i]).toFixed(1);
      if (grid[i] >= post.lo && grid[i] <= post.hi) dc += (dc ? "L" : `M${x},${B}L`) + x + "," + YP(post.p[i]).toFixed(1);
    }
    postPath.setAttribute("d", d);
    priorPath.setAttribute("d", dp);
    ciPath.setAttribute("d", dc ? dc + `L${XK(post.hi).toFixed(1)},${B}Z` : "");
    const vline = (e, X, k, show) => {
      e.setAttribute("visibility", show ? "visible" : "hidden");
      if (show) { e.setAttribute("x1", X(Math.min(k, KMAX)).toFixed(1)); e.setAttribute("x2", X(Math.min(k, KMAX)).toFixed(1)); }
    };
    vline(mlLine, XK, khat, !!khat);
    vline(meanLine, XK, post.mean, true);
    vline(trueLineB, XK, truth, revealed);
    vline(trueLineC, XE, truth, revealed);
    trueLeg.textContent = revealed ? "dotted: hidden k" : "";

    // energy above its minimum, and the Laplace parabola; points far above the frame are skipped
    const gaps = (pts) => {
      let d = "", pen = false;
      for (const pt of pts) {
        if (!pt) { pen = false; continue; }
        d += (pen ? "L" : "M") + pt[0].toFixed(1) + "," + pt[1].toFixed(1); pen = true;
      }
      return d;
    };
    const EY = (e) => (e > EMAX * 1.5 ? null : B - e / EMAX * (B - T));
    const pe = [];
    for (let i = 0; i < NG; i += 2) { const y = EY(post.energy[i]); pe.push(y === null ? null : [XE(grid[i]), y]); }
    enPath.setAttribute("d", gaps(pe));
    const lap = laplace(post.a, post.b), pl = [];
    if (lap && lap.mode < KMAX) {
      for (let i = 0; i <= 160; i++) {
        const k = KMAX * i / 160, y = EY(0.5 * lap.curvature * (k - lap.mode) * (k - lap.mode));
        pl.push(y === null ? null : [XE(k), y]);
      }
    }
    lapPath.setAttribute("d", gaps(pl));

    // status
    const f = (x) => x.toFixed(2);
    let line1, v;
    if (!n) {
      line1 = "N = 0 &nbsp; no data yet";
      v = "The posterior is the prior. Add lifetimes one at a time and watch which values of k survive.";
    } else {
      line1 = `N = ${n} &nbsp; mean lifetime ${f(sumT / n)} &nbsp; maximum likelihood k̂ = ${f(khat)} &nbsp; ` +
        `posterior ${f(post.mean)} ± ${f(post.sd)} &nbsp; 95% interval ${f(post.lo)} to ${f(post.hi)}`;
      const shift = Math.abs(post.mean - khat) / post.sd;
      if (revealed) {
        const inside = truth >= post.lo && truth <= post.hi;
        v = `The hidden rate is k = ${f(truth)}: ${inside ? "inside" : "outside"} the 95% interval` +
          (inside ? "." : ", as it should be for about one data set in twenty, or when the prior is wrong.");
      } else if (shift > 0.5) {
        v = `The prior still matters: it holds the posterior mean ${shift.toFixed(1)} standard deviations away from the maximum-likelihood value.`;
      } else {
        v = `The data dominate. The relative width, ${f(post.sd / post.mean)}, is close to 1/√N = ${f(1 / Math.sqrt(n))}.`;
      }
    }
    status.innerHTML = line1 + "<br>" + v;
  }

  // one lifetime every 300 ms while running and on screen; stops by itself when the data set is full
  let visible = true, raf = 0, alive = true;
  const io = typeof IntersectionObserver !== "undefined"
    ? new IntersectionObserver((entries) => { visible = entries[entries.length - 1].isIntersecting; }) : null;
  if (io) io.observe(root);
  const now = () => (typeof performance !== "undefined" ? performance.now() : Date.now());
  function tick() {
    if (!alive) return;
    if (running && visible) {
      const t = now();
      if (t - last >= 300) {
        last = t;
        if (data.length >= NMAX) setRun(false); else { add(1); draw(); }
      }
    }
    raf = requestAnimationFrame(tick);
  }

  const html0 = typeof document !== "undefined" ? document.documentElement : null;
  const syncDark = () => {
    const dark = !!html0 && html0.classList.contains("dark");
    if (dark !== root.classList.contains("by-dark")) root.classList.toggle("by-dark", dark);
  };
  const obs = html0 && typeof MutationObserver !== "undefined" ? new MutationObserver(syncDark) : null;
  if (obs) obs.observe(html0, { attributes: true, attributeFilter: ["class"] });

  syncDark();
  setRun(true);
  update(); draw();
  raf = requestAnimationFrame(tick);
  return () => { alive = false; cancelAnimationFrame(raf); if (obs) obs.disconnect(); if (io) io.disconnect(); };
}

export default { render };
export { PRIORS, seeded, drawLifetime, posteriorParams, rateGrid, gridPosterior, laplace };
