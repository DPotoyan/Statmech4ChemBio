// Bayes' theorem as counting: a screening test applied to 1000 people.
//
// Three sliders set the prevalence P(X), the sensitivity P(+|X) and the specificity P(-|not X). The grid shows 1000
// people sorted into four groups (column by column): sick and positive (red), sick and missed (red outline), healthy
// but positive (orange, the false positives) and healthy and negative (gray). The bar on the right stacks only the
// people who tested positive: the red share is the posterior
//     P(X|+) = P(+|X) P(X) / [P(+|X) P(X) + P(+|not X) P(not X)].
// The grid rounds to whole people; the readout gives the exact posterior. "test the positives again" makes the
// posterior the new prior, the way a second, independent test updates the first.
//
// anywidget shape, export default { render({ model, el }) }, reading only model.get. No dependencies.
// Model keys, optional: fontSize (CSS size), prevalence (0.001 to 0.5, default 0.01), sensitivity and specificity
// (0.5 to 0.999, default 0.9), status and note (false hides the readout or the description).

const CARDINAL = "#C8102E", ORANGE = "#e07b00", TEAL = "#107895";
const SVGNS = "http://www.w3.org/2000/svg";
const COLS = 50, ROWS = 20, PEOPLE = COLS * ROWS;

// posterior P(X|+) from the prior and the two accuracies
const posterior = (prev, sens, spec) => (sens * prev) / (sens * prev + (1 - spec) * (1 - prev));

// whole-people counts for the grid: true positives, missed, false positives, true negatives
function groups(prev, sens, spec) {
  const sick = Math.round(PEOPLE * prev), tp = Math.round(sick * sens), fp = Math.round((PEOPLE - sick) * (1 - spec));
  return { tp, fn: sick - tp, fp, tn: PEOPLE - sick - fp };
}

const W = 1000, H = 345, C = 14, GX = 8, GY = 30, BX = 790, BW = 70, BT = 30, BB = 310;

const CSS = `
.bt-root { --bt-fg: #212529; --bt-muted: #6c757d; --bt-border: #ced4da; --bt-btn: #f8f9fa; --bt-card: #ffffff;
  --bt-red: ${CARDINAL}; --bt-orange: ${ORANGE}; --bt-gray: #dee2e6; --bt-on: #e7f1f4;
  color: var(--bt-fg); background: var(--bt-card); border: 1px solid var(--bt-border); border-radius: 10px;
  padding: 0.7em 1em; text-align: left; line-height: 1.4; letter-spacing: normal; font-family: inherit;
  box-sizing: border-box; max-width: 100%; margin: 0.6em 0 1.2em; }
.bt-root.bt-dark { --bt-fg: #e9ecef; --bt-muted: #adb5bd; --bt-border: #495057; --bt-btn: #2b3035; --bt-card: #1e2125;
  --bt-red: #f05d6f; --bt-orange: #f59f3a; --bt-gray: #3a3f45; --bt-on: #1f3a44; }
.bt-controls { display: flex; flex-wrap: wrap; align-items: center; gap: 0.4em 1.4em; margin: 0 0 0.4em; }
.bt-slider { display: flex; align-items: center; gap: 0.5em; }
.bt-slider input { width: 9em; accent-color: ${TEAL}; }
.bt-val { font-variant-numeric: tabular-nums; min-width: 3.4em; font-weight: 600; }
.bt-btns { display: flex; flex-wrap: wrap; gap: 0.35em; }
.bt-btn { font: inherit; color: var(--bt-fg); background: var(--bt-btn); border: 1px solid var(--bt-border);
  border-radius: 999px; padding: 0.12em 0.75em; cursor: pointer; line-height: 1.5; margin: 0; }
.bt-btn:hover { border-color: ${TEAL}; }
.bt-plot { display: block; width: 100%; height: auto; }
.bt-plot text { font-family: inherit; fill: var(--bt-fg); }
.bt-status { font-weight: 600; margin: 0.2em 0 0; min-height: 3em; font-variant-numeric: tabular-nums; }
.bt-note { color: var(--bt-muted); }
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
const pct = (x) => (x >= 0.1 ? (100 * x).toFixed(0) : x >= 0.01 ? (100 * x).toFixed(1) : (100 * x).toFixed(2)) + "%";

function render({ model, el }) {
  const get = (k, d) => { try { const v = model.get(k); return v === undefined || v === null ? d : v; } catch (e) { return d; } };
  const clamp = (v, lo, hi, d) => (Number.isFinite(+v) ? Math.min(hi, Math.max(lo, +v)) : d);

  const style = html("style", null, el); style.textContent = CSS;
  const root = html("div", "bt-root", el);
  root.setAttribute("data-prevent-swipe", "");
  root.style.fontSize = get("fontSize", "15px");

  const start = { prev: clamp(get("prevalence", 0.01), 0.001, 0.5, 0.01), sens: clamp(get("sensitivity", 0.9), 0.5, 0.999, 0.9),
    spec: clamp(get("specificity", 0.9), 0.5, 0.999, 0.9) };
  let prev = start.prev, sens = start.sens, spec = start.spec, round = 1;

  // controls: prevalence on a log slider, the two accuracies on linear ones
  const controls = html("div", "bt-controls", root);
  const slider = (label, min, max, step) => {
    const box = html("label", "bt-slider", controls);
    html("span", null, box, label);
    const s = html("input", null, box); s.type = "range"; s.min = min; s.max = max; s.step = step;
    const v = html("span", "bt-val", box);
    s.addEventListener("change", () => s.blur());
    return { s, v };
  };
  const sPrev = slider("prevalence", Math.log10(0.001), Math.log10(0.5), 0.01);
  const sSens = slider("sensitivity", 0.5, 0.999, 0.001);
  const sSpec = slider("specificity", 0.5, 0.999, 0.001);
  sPrev.s.addEventListener("input", () => { prev = 10 ** +sPrev.s.value; round = 1; draw(); });
  sSens.s.addEventListener("input", () => { sens = +sSens.s.value; draw(); });
  sSpec.s.addEventListener("input", () => { spec = +sSpec.s.value; draw(); });
  const gBtn = html("div", "bt-btns", controls);
  const button = (text, fn) => { const b = html("button", "bt-btn", gBtn, text); b.type = "button"; b.addEventListener("click", () => { b.blur(); fn(); }); };
  button("test the positives again", () => { prev = Math.min(0.999, posterior(prev, sens, spec)); round++; draw(); });
  button("reset", () => { prev = start.prev; sens = start.sens; spec = start.spec; round = 1; draw(); });

  // plot: 1000 people on the left, the positives stacked on the right
  const plot = svg("svg", { viewBox: `0 0 ${W} ${H}`, class: "bt-plot", role: "img",
    "aria-label": "1000 people sorted by disease and test result, and the share of the sick among those who test positive" }, root);
  const title = svg("text", { x: GX, y: 19, "font-size": 19, "font-weight": 600 }, plot);
  const cells = [];
  for (let i = 0; i < PEOPLE; i++) {
    const col = Math.floor(i / ROWS), row = i % ROWS;
    cells.push(svg("rect", { x: GX + col * C + 1.5, y: GY + row * C + 1.5, width: C - 3, height: C - 3, rx: 2 }, plot));
  }
  const keys = [["sick, positive", "var(--bt-red)", ""], ["sick, missed", "none", "var(--bt-red)"],
    ["healthy, positive", "var(--bt-orange)", ""], ["healthy, negative", "var(--bt-gray)", ""]];
  const keyY = GY + ROWS * C + 18;
  keys.forEach(([t, f, s], j) => {
    const x = GX + j * 175;
    svg("rect", { x, y: keyY - 11, width: 12, height: 12, rx: 2, fill: f, stroke: s || "none", "stroke-width": 1.6 }, plot);
    svg("text", { x: x + 18, y: keyY, "font-size": 17, style: "fill: var(--bt-muted)" }, plot).textContent = t;
  });
  svg("text", { x: BX + BW / 2, y: 18, "font-size": 16, "text-anchor": "middle", "font-weight": 600 }, plot).textContent = "the positives";
  svg("rect", { x: BX, y: BT, width: BW, height: BB - BT, fill: "none", stroke: "var(--bt-muted)" }, plot);
  const barTP = svg("rect", { x: BX, width: BW, fill: "var(--bt-red)" }, plot);
  const barFP = svg("rect", { x: BX, width: BW, fill: "var(--bt-orange)" }, plot);
  const labTP = svg("text", { x: BX + BW + 10, "font-size": 16, style: "fill: var(--bt-red)", "font-weight": 600 }, plot);
  const labFP = svg("text", { x: BX + BW + 10, "font-size": 16, style: "fill: var(--bt-orange)", "font-weight": 600 }, plot);

  const status = html("div", "bt-status", root);
  if (get("status", true) === false) status.style.display = "none";
  const note = html("div", "bt-note", root);
  if (get("note", true) === false) note.style.display = "none";
  note.innerHTML = "Count, do not guess: of everyone who tests positive (red plus orange), what fraction is sick? " +
    "When the disease is rare, the few errors among the many healthy outnumber the sick. " +
    "<b>test the positives again</b> uses the answer as the new prior.";

  function draw() {
    sPrev.s.value = Math.log10(prev); sPrev.v.textContent = pct(prev);
    sSens.s.value = sens; sSens.v.textContent = pct(sens);
    sSpec.s.value = spec; sSpec.v.textContent = pct(spec);
    const g = groups(prev, sens, spec), post = posterior(prev, sens, spec);
    const fill = ["var(--bt-red)", "none", "var(--bt-orange)", "var(--bt-gray)"], edge = ["none", "var(--bt-red)", "none", "none"];
    const ends = [g.tp, g.tp + g.fn, g.tp + g.fn + g.fp, PEOPLE];
    let k = 0;
    cells.forEach((c, i) => {
      while (i >= ends[k]) k++;
      c.setAttribute("fill", fill[k]); c.setAttribute("stroke", edge[k]); c.setAttribute("stroke-width", 1.6);
    });
    title.textContent = round === 1 ? "1000 people, tested once" : `1000 people with the prior from test ${round - 1}, tested again`;
    const yMid = BB - post * (BB - BT);
    barTP.setAttribute("y", yMid.toFixed(1)); barTP.setAttribute("height", (BB - yMid).toFixed(1));
    barFP.setAttribute("y", BT); barFP.setAttribute("height", (yMid - BT).toFixed(1));
    labTP.setAttribute("y", Math.min(BB - 4, Math.max(BT + 36, (yMid + BB) / 2 + 6)).toFixed(1)); labTP.textContent = `sick ${pct(post)}`;
    labFP.setAttribute("y", Math.max(BT + 14, Math.min(BB - 30, (BT + yMid) / 2 + 6)).toFixed(1)); labFP.textContent = `healthy ${pct(1 - post)}`;
    status.innerHTML = `${g.tp + g.fp} of 1000 test positive: ${g.tp} sick, ${g.fp} healthy` +
      `<br>P(X | +) = P(+|X) P(X) / P(+) = ${pct(post)} &nbsp; (prior P(X) = ${pct(prev)})`;
  }

  const html0 = typeof document !== "undefined" ? document.documentElement : null;
  const syncDark = () => {
    const dark = !!html0 && html0.classList.contains("dark");
    if (dark !== root.classList.contains("bt-dark")) root.classList.toggle("bt-dark", dark);
  };
  const obs = html0 && typeof MutationObserver !== "undefined" ? new MutationObserver(syncDark) : null;
  if (obs) obs.observe(html0, { attributes: true, attributeFilter: ["class"] });

  syncDark();
  draw();
  return () => { if (obs) obs.disconnect(); };
}

export default { render };
export { posterior, groups };
