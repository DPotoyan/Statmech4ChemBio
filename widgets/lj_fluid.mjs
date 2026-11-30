// A live two-dimensional Lennard-Jones fluid and its radial distribution function g(r).
//
// Reduced units: lengths in sigma, energies in epsilon, temperature in epsilon / k_B, mass 1. N particles in a periodic
// rectangular box of area N / rho, shaped to hold a perfect triangular lattice, so the crystal fits without strain.
// The pair potential is u(r) = 4 (r^-12 - r^-6), truncated and shifted to zero at r_c = 2.5 (or half the short box side).
// Molecular dynamics with a Langevin thermostat, integrated by the BAOAB splitting: with friction gamma = 0 one step is
// exactly a velocity Verlet step, and with gamma > 0 the velocities are pulled to the temperature on the slider.
// Left: the particles, drawn with diameter sigma; one is tagged, with a dashed ring of radius 1.5 sigma around it.
// Right: g(r) averaged over the frames since the last change, against the dilute limit exp(-u(r) / k_B T).
// g(r) = 2 <pairs in [r, r + dr]> / (N rho 2 pi r dr): an ideal gas gives 1 - 1/N.
//
// anywidget shape, export default { render({ model, el }) }, reading only model.get. No dependencies.
// Model keys, optional: fontSize (CSS size), T (temperature, default 1.0), rho (density, default 0.6),
// N (number of particles, default 64, rounded to fill a lattice), status and note (false hides the readout or the description).

const TEAL = "#107895", CARDINAL = "#C8102E", ORANGE = "#e07b00";
const SVGNS = "http://www.w3.org/2000/svg";
const RC = 2.5, RMAX = 3.5, NBINS = 70, SHELL = 1.5, DT = 0.005, GAMMA = 1.0;

// ---------- pure functions: the simulation, with no DOM ----------

// small seeded generator (mulberry32), so that tests are reproducible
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

// standard normal number from two uniform ones (Box-Muller)
function gaussian(rand) {
  let u = 0;
  while (u < 1e-12) u = rand();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * rand());
}

// rows and columns of the triangular lattice closest to N particles in a box closest to square (ny even, for periodicity)
function latticeShape(N) {
  let best = null;
  for (let ny = 2; ny <= 40; ny += 2) {
    const nx = Math.max(2, Math.round(N / ny));
    const score = 10 * Math.abs(nx * ny - N) + Math.abs(Math.log(ny * Math.sqrt(3) / 2 / nx));
    if (!best || score < best.score) best = { nx, ny, score };
  }
  return { nx: best.nx, ny: best.ny };
}

// box sides for nx by ny lattice sites at number density rho
function boxFor(nx, ny, rho) {
  const a = Math.sqrt(2 / (Math.sqrt(3) * rho));
  return { a, Lx: nx * a, Ly: ny * a * Math.sqrt(3) / 2 };
}

// put the particles on the triangular lattice at density rho, and set the box and the cutoff to match
function setLattice(s, rho) {
  const { a, Lx, Ly } = boxFor(s.nx, s.ny, rho);
  s.rho = rho; s.Lx = Lx; s.Ly = Ly; s.rc = Math.min(RC, Lx / 2, Ly / 2);
  let k = 0;
  for (let j = 0; j < s.ny; j++) for (let i = 0; i < s.nx; i++) {
    s.pos[2 * k] = (i + 0.5 * (j % 2) + 0.25) * a;
    s.pos[2 * k + 1] = (j + 0.5) * a * Math.sqrt(3) / 2;
    k++;
  }
}

// Maxwell-Boltzmann velocities at temperature T, with the drift of the center of mass removed
function setVelocities(s, T, rand) {
  let mx = 0, my = 0;
  for (let i = 0; i < s.N; i++) {
    s.vel[2 * i] = Math.sqrt(T) * gaussian(rand); s.vel[2 * i + 1] = Math.sqrt(T) * gaussian(rand);
    mx += s.vel[2 * i]; my += s.vel[2 * i + 1];
  }
  for (let i = 0; i < s.N; i++) { s.vel[2 * i] -= mx / s.N; s.vel[2 * i + 1] -= my / s.N; }
}

// forces on every particle; also sets s.U (potential energy), s.W (virial, the sum over pairs of r . F) and s.Fmax
function computeForces(s) {
  const { N, pos, F, Lx, Ly } = s, rc2 = s.rc * s.rc, irc6 = 1 / (rc2 * rc2 * rc2), shift = 4 * (irc6 * irc6 - irc6);
  F.fill(0);
  let U = 0, W = 0;
  for (let i = 0; i < N - 1; i++) {
    const xi = pos[2 * i], yi = pos[2 * i + 1];
    for (let j = i + 1; j < N; j++) {
      let dx = xi - pos[2 * j], dy = yi - pos[2 * j + 1];
      dx -= Lx * Math.round(dx / Lx); dy -= Ly * Math.round(dy / Ly);        // minimum image
      const r2 = dx * dx + dy * dy;
      if (r2 < rc2) {
        const i2 = 1 / r2, i6 = i2 * i2 * i2, f = 24 * i6 * (2 * i6 - 1) * i2;   // f = -(1/r) du/dr
        F[2 * i] += f * dx; F[2 * i + 1] += f * dy; F[2 * j] -= f * dx; F[2 * j + 1] -= f * dy;
        U += 4 * i6 * (i6 - 1) - shift; W += f * r2;
      }
    }
  }
  let fm = 0;
  for (let k = 0; k < 2 * N; k++) { const a = Math.abs(F[k]); if (a > fm) fm = a; }
  s.U = U; s.W = W; s.Fmax = fm;
  return s;
}

// a system of about N particles on the lattice at density rho, with velocities drawn at temperature T
function makeState(N, rho, T, rand) {
  const { nx, ny } = latticeShape(N), n = nx * ny;
  const s = { N: n, nx, ny, rho, Lx: 0, Ly: 0, rc: 0, U: 0, W: 0, Fmax: 0,
    pos: new Float64Array(2 * n), vel: new Float64Array(2 * n), F: new Float64Array(2 * n) };
  setLattice(s, rho); setVelocities(s, T, rand); computeForces(s);
  return s;
}

// one BAOAB step of Langevin dynamics: kick, drift, friction and noise, drift, kick. gamma = 0 is velocity Verlet.
function step(s, dt, T, gamma, rand) {
  const { N, pos, vel, F, Lx, Ly } = s, h = 0.5 * dt;
  const c = gamma > 0 ? Math.exp(-gamma * dt) : 1, amp = gamma > 0 ? Math.sqrt(T * (1 - c * c)) : 0;
  for (let k = 0; k < 2 * N; k++) { vel[k] += h * F[k]; pos[k] += h * vel[k]; }
  if (gamma > 0) for (let k = 0; k < 2 * N; k++) vel[k] = c * vel[k] + amp * gaussian(rand);
  for (let i = 0; i < N; i++) {
    let x = pos[2 * i] + h * vel[2 * i], y = pos[2 * i + 1] + h * vel[2 * i + 1];
    x -= Lx * Math.floor(x / Lx); y -= Ly * Math.floor(y / Ly);              // back into the box
    pos[2 * i] = x; pos[2 * i + 1] = y;
  }
  computeForces(s);
  for (let k = 0; k < 2 * N; k++) vel[k] += h * F[k];
  return s;
}

// instantaneous temperature from equipartition in two dimensions: sum of v^2 / 2 = N k_B T
function temperature(s) {
  let k = 0;
  for (let i = 0; i < 2 * s.N; i++) k += s.vel[i] * s.vel[i];
  return k / (2 * s.N);
}

// total energy, kinetic plus potential
function energy(s) { return s.N * temperature(s) + s.U; }

// change the density by scaling the box and every position with it
function scaleDensity(s, rho) {
  const { Lx, Ly } = boxFor(s.nx, s.ny, rho), fx = Lx / s.Lx, fy = Ly / s.Ly;
  for (let i = 0; i < s.N; i++) { s.pos[2 * i] *= fx; s.pos[2 * i + 1] *= fy; }
  s.rho = rho; s.Lx = Lx; s.Ly = Ly; s.rc = Math.min(RC, Lx / 2, Ly / 2);
  computeForces(s);
  return s;
}

// push overlapping particles apart by steepest descent with small capped moves; true when the largest force is below fTol
function relax(s, fTol = 60, maxIter = 400, maxMove = 0.02) {
  for (let it = 0; it < maxIter && s.Fmax > fTol; it++) {
    const g = maxMove / s.Fmax;
    for (let i = 0; i < s.N; i++) {
      let x = s.pos[2 * i] + g * s.F[2 * i], y = s.pos[2 * i + 1] + g * s.F[2 * i + 1];
      x -= s.Lx * Math.floor(x / s.Lx); y -= s.Ly * Math.floor(y / s.Ly);
      s.pos[2 * i] = x; s.pos[2 * i + 1] = y;
    }
    computeForces(s);
  }
  return s.Fmax <= fTol;
}

// add one frame of pair distances below rmax to the histogram (each pair counted once)
function addPairHistogram(pos, N, Lx, Ly, rmax, hist) {
  const nb = hist.length, r2max = rmax * rmax;
  for (let i = 0; i < N - 1; i++) {
    const xi = pos[2 * i], yi = pos[2 * i + 1];
    for (let j = i + 1; j < N; j++) {
      let dx = xi - pos[2 * j], dy = yi - pos[2 * j + 1];
      dx -= Lx * Math.round(dx / Lx); dy -= Ly * Math.round(dy / Ly);
      const r2 = dx * dx + dy * dy;
      if (r2 < r2max) hist[Math.min(nb - 1, Math.floor(Math.sqrt(r2) / rmax * nb))] += 1;
    }
  }
  return hist;
}

// g(r) in two dimensions from the accumulated histogram: 2 <pairs in the ring> / (N rho 2 pi r dr)
function grFromHist(hist, nSamples, N, rho, rmax) {
  const nb = hist.length, dr = rmax / nb, r = new Float64Array(nb), g = new Float64Array(nb);
  for (let b = 0; b < nb; b++) {
    r[b] = (b + 0.5) * dr;
    g[b] = nSamples > 0 ? 2 * hist[b] / (nSamples * N * rho * 2 * Math.PI * r[b] * dr) : 0;
  }
  return { r, g };
}

// average number of neighbors closer than rshell, from the same histogram
function coordination(hist, nSamples, N, rmax, rshell) {
  const nb = hist.length, last = Math.round(rshell / rmax * nb);
  let c = 0;
  for (let b = 0; b < Math.min(nb, last); b++) c += hist[b];
  return nSamples > 0 ? 2 * c / (nSamples * N) : 0;
}

// the Lennard-Jones pair potential
function ulj(r) { const i6 = 1 / (r * r * r * r * r * r); return 4 * i6 * (i6 - 1); }

// ---------- the widget ----------

const CW = 600, W = 600, H = 340, PL = 56, PR = 585, PT = 16, PB = 304;

const CSS = `
.lf-root { --lf-fg: #212529; --lf-muted: #6c757d; --lf-border: #ced4da; --lf-btn: #f8f9fa; --lf-card: #ffffff;
  --lf-teal: ${TEAL}; --lf-orange: ${ORANGE}; --lf-red: ${CARDINAL}; --lf-on: #e7f1f4; --lf-grid: #e9ecef; --lf-box: #f8fafb;
  color: var(--lf-fg); background: var(--lf-card); border: 1px solid var(--lf-border); border-radius: 10px;
  padding: 0.7em 1em; text-align: left; line-height: 1.4; letter-spacing: normal; font-family: inherit;
  box-sizing: border-box; max-width: 100%; margin: 0.6em 0 1.2em; }
.lf-root.lf-dark { --lf-fg: #e9ecef; --lf-muted: #adb5bd; --lf-border: #495057; --lf-btn: #2b3035; --lf-card: #1e2125;
  --lf-teal: #45a9c6; --lf-orange: #f59f3a; --lf-red: #f05d6f; --lf-on: #1f3a44; --lf-grid: #343a40; --lf-box: #16181b; }
.lf-controls { display: flex; flex-wrap: wrap; align-items: center; gap: 0.4em 1.2em; margin: 0 0 0.5em; }
.lf-btns { display: flex; flex-wrap: wrap; gap: 0.35em; }
.lf-btn { font: inherit; color: var(--lf-fg); background: var(--lf-btn); border: 1px solid var(--lf-border);
  border-radius: 999px; padding: 0.12em 0.75em; cursor: pointer; line-height: 1.5; margin: 0; }
.lf-btn:hover { border-color: ${TEAL}; }
.lf-btn.lf-active { border-color: var(--lf-teal); background: var(--lf-on); font-weight: 600; }
.lf-slider { display: flex; align-items: center; gap: 0.5em; }
.lf-slider input { width: 7em; accent-color: ${TEAL}; }
.lf-val { font-variant-numeric: tabular-nums; min-width: 2.6em; color: var(--lf-muted); }
.lf-body { display: flex; flex-wrap: wrap; gap: 0.6em 1.2em; align-items: flex-start; }
.lf-left { flex: 0 1 21em; min-width: 11em; }
.lf-right { flex: 1 1 20em; min-width: 14em; }
.lf-box { display: block; width: 100%; height: auto; border: 1px solid var(--lf-border); border-radius: 6px; }
.lf-plot { display: block; width: 100%; height: auto; }
.lf-plot text { font-family: inherit; fill: var(--lf-fg); }
.lf-status { font-weight: 600; margin: 0.4em 0 0; min-height: 2.8em; font-variant-numeric: tabular-nums; }
.lf-note { color: var(--lf-muted); }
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
  const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));

  const style = html("style", null, el); style.textContent = CSS;
  const root = html("div", "lf-root", el);
  root.setAttribute("data-prevent-swipe", "");
  root.style.fontSize = get("fontSize", "15px");

  const TMIN = 0.2, TMAX = 3, RHOMIN = 0.05, RHOMAX = 0.9, STEPS = 6, SETTLE = 2.0;
  let T = clamp(+get("T", 1.0) || 1.0, TMIN, TMAX), rho = clamp(+get("rho", 0.6) || 0.6, RHOMIN, RHOMAX);
  const rand = Math.random;
  const s = makeState(clamp(Math.round(+get("N", 64) || 64), 16, 196), rho, T, rand);
  const hist = new Float64Array(NBINS);
  let rmax = RMAX, nSamples = 0, settle = SETTLE, sumU = 0, sumW = 0, running = true, frame = 0;

  // controls
  const controls = html("div", "lf-controls", root);
  const slider = (label, min, max, stp, value) => {
    const box = html("label", "lf-slider", controls);
    html("span", null, box).innerHTML = label;
    const input = html("input", null, box); input.type = "range"; input.min = min; input.max = max; input.step = stp; input.value = value;
    const val = html("span", "lf-val", box);
    input.addEventListener("change", () => input.blur());
    return { input, val };
  };
  const sT = slider("temperature T", TMIN, TMAX, 0.05, T);
  const sR = slider("density ρ", RHOMIN, RHOMAX, 0.01, rho);
  const btns = html("div", "lf-btns", controls);
  const button = (text, fn) => {
    const b = html("button", "lf-btn", btns, text); b.type = "button";
    b.addEventListener("click", () => { b.blur(); fn(); });
    return b;
  };
  button("gas", () => preset(1.0, 0.1));
  button("dense fluid", () => preset(1.0, 0.75));
  button("crystal", () => preset(0.4, 0.9));
  button("reset", () => { restart(); draw(); });
  const setRun = (on) => { running = on; bRun.textContent = running ? "pause" : "run"; bRun.classList.toggle("lf-active", !running); };
  const bRun = button("pause", () => setRun(!running));

  // the box of particles and the plot of g(r)
  const body = html("div", "lf-body", root);
  const canvas = html("canvas", "lf-box", html("div", "lf-left", body));
  canvas.setAttribute("role", "img"); canvas.setAttribute("aria-label", "particles of a two-dimensional Lennard-Jones fluid in a periodic box");
  const ctx = canvas.getContext("2d");

  const plot = svg("svg", { viewBox: `0 0 ${W} ${H}`, class: "lf-plot", role: "img",
    "aria-label": "the radial distribution function g of r, averaged over the simulation" }, html("div", "lf-right", body));
  const lab = (x, y, t, o = {}) => { const e = svg("text", Object.assign({ x, y, "font-size": 19 }, o), plot); e.textContent = t; return e; };
  const muted = "fill: var(--lf-muted)";
  const X = (r) => PL + r / RMAX * (PR - PL);
  let ymax = 3;
  const Y = (g) => PB - g / ymax * (PB - PT);
  const clipId = "lf-clip-" + Math.random().toString(36).slice(2);
  const clip = svg("clipPath", { id: clipId }, svg("defs", {}, plot));
  svg("rect", { x: PL, y: PT, width: PR - PL, height: PB - PT }, clip);
  svg("rect", { x: PL, y: PT, width: PR - PL, height: PB - PT, fill: "none", stroke: "var(--lf-grid)" }, plot);
  for (let r = 0; r <= 3; r++) lab(X(r), PB + 25, r, { "text-anchor": "middle", style: muted });
  lab(PR, PB + 25, "r / σ", { "text-anchor": "end", style: muted });
  lab(PL + 10, PT + 26, "g(r)", { "font-weight": 600, style: "fill: var(--lf-teal)" });
  lab(PR - 10, PT + 26, "dashed: exp(−βu(r)), the dilute limit", { "text-anchor": "end", style: muted, "font-size": 16 });
  const yLabs = svg("g", {}, plot);
  const oneLine = svg("line", { x1: PL, x2: PR, stroke: "var(--lf-muted)", "stroke-width": 1.5 }, plot);
  const curves = svg("g", { "clip-path": `url(#${clipId})` }, plot);
  const dilute = svg("path", { fill: "none", stroke: "var(--lf-muted)", "stroke-width": 2, "stroke-dasharray": "7 5" }, curves);
  const gPath = svg("path", { fill: "none", stroke: "var(--lf-teal)", "stroke-width": 3, "stroke-linejoin": "round" }, curves);
  const waiting = lab((PL + PR) / 2, (PT + PB) / 2 + 30, "equilibrating…", { "text-anchor": "middle", style: muted });

  const status = html("div", "lf-status", root);
  if (get("status", true) === false) status.style.display = "none";
  const note = html("div", "lf-note", root);
  if (get("note", true) === false) note.style.display = "none";
  note.innerHTML = "Molecular dynamics of Lennard-Jones particles in a periodic box, held at the temperature on the slider by a " +
    "Langevin thermostat. g(r) is averaged over the frames since the last change. The dashed ring, of radius 1.5σ, marks the " +
    "first shell of neighbors around the tagged particle. Units: σ, ε and ε/k<sub>B</sub>.";

  function clearAverages() { hist.fill(0); nSamples = 0; sumU = 0; sumW = 0; settle = SETTLE; }
  function restart() { setLattice(s, rho); setVelocities(s, T, rand); computeForces(s); sizeBox(); clearAverages(); }
  function sizeBox() {
    rmax = Math.min(RMAX, s.Lx / 2, s.Ly / 2);
    const h = Math.round(CW * s.Ly / s.Lx);
    if (canvas.width !== CW || canvas.height !== h) { canvas.width = CW; canvas.height = h; }
  }
  function setDensity(v) {
    const old = rho; rho = v;
    if (Math.abs(rho - old) > 0.06) { restart(); return; }               // a large jump: start again from the lattice
    scaleDensity(s, rho);
    if (!relax(s)) { restart(); return; }
    sizeBox(); clearAverages();
  }
  function preset(t, r) {
    T = t; sT.input.value = T; sR.input.value = r; rho = r;
    restart(); if (!running) setRun(true); draw();
  }

  function advance() {
    for (let k = 0; k < STEPS; k++) step(s, DT, T, GAMMA, rand);
    const Tinst = temperature(s);
    if (!Number.isFinite(s.U) || !Number.isFinite(Tinst) || Tinst > 40 * TMAX) { restart(); return; }   // never show a blow-up
    if (settle > 0) { settle -= STEPS * DT; return; }
    addPairHistogram(s.pos, s.N, s.Lx, s.Ly, rmax, hist);
    nSamples++; sumU += s.U; sumW += s.W;
  }

  function drawBox() {
    const dark = root.classList.contains("lf-dark"), cs = getComputedStyle(root);
    const col = (name, d) => (cs.getPropertyValue(name) || d).trim() || d;
    const w = canvas.width, h = canvas.height, sc = w / s.Lx, R = 0.5 * sc;
    ctx.fillStyle = col("--lf-box", dark ? "#16181b" : "#f8fafb"); ctx.fillRect(0, 0, w, h);
    const disc = (x, y, fill, edge) => {
      ctx.beginPath(); ctx.arc(x, y, R, 0, 2 * Math.PI); ctx.fillStyle = fill; ctx.fill();
      ctx.lineWidth = Math.max(1, R * 0.12); ctx.strokeStyle = edge; ctx.stroke();
    };
    const teal = col("--lf-teal", TEAL), red = col("--lf-red", CARDINAL), edge = col("--lf-card", "#fff");
    for (let i = s.N - 1; i >= 0; i--) {
      const x = s.pos[2 * i] * sc, y = h - s.pos[2 * i + 1] * sc, fill = i === 0 ? red : teal;
      for (const ox of [0, x < R ? w : x > w - R ? -w : null]) {            // copies across the periodic edges
        if (ox === null) continue;
        for (const oy of [0, y < R ? h : y > h - R ? -h : null]) if (oy !== null) disc(x + ox, y + oy, fill, edge);
      }
    }
    // the first shell around the tagged particle, with its periodic copies
    const x0 = s.pos[0] * sc, y0 = h - s.pos[1] * sc, rs = SHELL * sc;
    ctx.setLineDash([8, 6]); ctx.lineWidth = 2; ctx.strokeStyle = red;
    for (const ox of [-w, 0, w]) for (const oy of [-h, 0, h]) {
      if (x0 + ox < -rs || x0 + ox > w + rs || y0 + oy < -rs || y0 + oy > h + rs) continue;
      ctx.beginPath(); ctx.arc(x0 + ox, y0 + oy, rs, 0, 2 * Math.PI); ctx.stroke();
    }
    ctx.setLineDash([]);
  }

  function drawPlot() {
    const { r, g } = grFromHist(hist, nSamples, s.N, rho, rmax);
    let gm = 0;
    for (let b = 0; b < NBINS; b++) if (g[b] > gm) gm = g[b];
    const want = clamp(Math.ceil(gm + 0.3), 3, 8);
    if (nSamples > 20 && want !== ymax) ymax = want;
    oneLine.setAttribute("y1", Y(1)); oneLine.setAttribute("y2", Y(1));
    yLabs.textContent = "";
    for (let v = 0; v <= ymax; v += ymax > 5 ? 2 : 1) {
      const e = svg("text", { x: PL - 8, y: Y(v) + 7, "font-size": 19, "text-anchor": "end", style: muted }, yLabs); e.textContent = v;
    }
    let d = "";
    for (let i = 0; i <= 260; i++) {
      const rr = 0.7 + (RMAX - 0.7) * i / 260, y = Math.min(3 * ymax, Math.exp(-ulj(rr) / T));
      d += (i ? "L" : "M") + X(rr).toFixed(1) + "," + Y(y).toFixed(1);
    }
    dilute.setAttribute("d", d);
    d = "";
    if (nSamples > 0) for (let b = 0; b < NBINS; b++) {
      if (r[b] > rmax) break;
      d += (d ? "L" : "M") + X(r[b]).toFixed(1) + "," + Y(Math.min(g[b], 3 * ymax)).toFixed(1);
    }
    gPath.setAttribute("d", d);
    waiting.style.display = nSamples > 0 ? "none" : "";
  }

  function drawStatus() {
    sT.val.textContent = T.toFixed(2); sR.val.textContent = rho.toFixed(2);
    const Tinst = temperature(s);
    let line2 = "Equilibrating before averaging…";
    if (nSamples > 0) {
      const z = 1 + sumW / nSamples / (2 * s.N * T), nc = coordination(hist, nSamples, s.N, rmax, SHELL);
      line2 = `Averages over ${nSamples} frames: ⟨U⟩/N = ${(sumU / nSamples / s.N).toFixed(2)}ε, &nbsp; p/ρk<sub>B</sub>T = ${z.toFixed(2)}, ` +
        `&nbsp; neighbors within 1.5σ: ${nc.toFixed(1)}`;
    }
    status.innerHTML = `N = ${s.N} &nbsp; instantaneous T = ${Tinst.toFixed(2)} &nbsp; U/N = ${(s.U / s.N).toFixed(2)}ε<br>${line2}`;
  }

  function draw() { drawBox(); if (frame % 6 === 0 || nSamples < 2) { drawPlot(); drawStatus(); } }

  sT.input.addEventListener("input", () => { T = +sT.input.value; clearAverages(); draw(); drawStatus(); });
  sR.input.addEventListener("input", () => { setDensity(+sR.input.value); drawBox(); drawPlot(); drawStatus(); });

  // run only while on screen: a page can hold several widgets, and a deck keeps hidden slides in the DOM
  let visible = true, raf = 0, alive = true;
  const io = typeof IntersectionObserver !== "undefined"
    ? new IntersectionObserver((entries) => { visible = entries[entries.length - 1].isIntersecting; }) : null;
  if (io) io.observe(root);
  function tick() {
    if (!alive) return;
    if (running && visible) { advance(); frame++; draw(); }
    raf = requestAnimationFrame(tick);
  }

  const html0 = typeof document !== "undefined" ? document.documentElement : null;
  const syncDark = () => {
    const dark = !!html0 && html0.classList.contains("dark");
    if (dark !== root.classList.contains("lf-dark")) { root.classList.toggle("lf-dark", dark); drawBox(); }
  };
  const obs = html0 && typeof MutationObserver !== "undefined" ? new MutationObserver(syncDark) : null;
  if (obs) obs.observe(html0, { attributes: true, attributeFilter: ["class"] });

  sizeBox();
  syncDark();
  drawBox(); drawPlot(); drawStatus();
  raf = requestAnimationFrame(tick);
  return () => { alive = false; cancelAnimationFrame(raf); if (obs) obs.disconnect(); if (io) io.disconnect(); };
}

export default { render };
export { seeded, gaussian, latticeShape, boxFor, makeState, setLattice, setVelocities, computeForces, step, temperature, energy,
  scaleDensity, relax, addPairHistogram, grFromHist, coordination, ulj };
