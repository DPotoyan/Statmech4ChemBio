// Predicted contacts of a protein family: which pairs of positions does the alignment say are in contact?
//
// The family is the Kunitz domain (Pfam PF00014), 30 602 aligned sequences of 53 positions, and the structure is bovine
// pancreatic trypsin inhibitor (PDB entry 5PTI), residues 4 to 55. Three scores rank the pairs of positions that are
// at least five residues apart, as computed in Appendix B4:
//   mutual information of the two columns of the alignment,
//   mean-field DCA, with couplings from the inverse of the correlation matrix,
//   pseudolikelihood DCA, with couplings from predicting each residue from all the others.
// For the two DCA scores the size of the coupling table of a pair is used, with the average product correction.
// Left: the contact map of the crystal structure (gray: heavy atoms within 8 A) with the n highest-ranked pairs above
// the diagonal. Right: the chain through the alpha carbons, turning slowly, with the same pairs drawn as lines.
// Teal: the pair is a contact. Red: it is not.
//
// anywidget shape, export default { render({ model, el }) }, reading only model.get. No dependencies.
// Model keys, optional: fontSize (CSS size), pairs (number of predicted pairs, 1 to 150, default 53),
// score ("mutual information", "mean field" or "pseudolikelihood", default "pseudolikelihood").

const TEAL = "#107895", CARDINAL = "#C8102E";
const SVGNS = "http://www.w3.org/2000/svg";
const NRES = 52, FIRST = 4, NMAX = 150;

// alpha carbons of residues 4 to 55 in the frame of the principal axes of the molecule (A): x, y, z for each residue
const CA = [
  4.8, 7.1, 5.9, 6.8, 5.2, 3.3, 6.8, 8.4, 1.2, 3.0, 8.7, 1.2, 1.1, 7.8, -2.0, -1.1, 4.7, -1.8, -4.6, 5.3, -0.5,
  -7.6, 3.3, -1.9, -10.0, 5.0, 0.5, -13.8, 5.4, 0.2, -14.9, 1.7, 0.3, -15.7, -0.2, -2.9, -14.0, -3.5, -2.3, -11.1,
  -4.5, -4.7, -8.3, -5.9, -2.3, -4.8, -6.1, -3.8, -2.3, -4.7, -1.4, 1.4, -3.6, -1.5, 2.6, -0.1, -1.1, 6.2, 1.3,
  -1.1, 6.7, 3.4, -4.2, 9.6, 5.7, -3.1, 10.1, 7.1, -6.6, 10.9, 3.6, -7.9, 12.4, 2.2, -4.6, 10.2, -0.9, -4.8, 7.0,
  -2.2, -3.3, 4.2, -2.4, -5.9, 0.5, -3.5, -5.8, -2.5, -1.2, -5.6, -6.2, -1.7, -5.1, -7.4, -1.0, -1.5, -11.1, -0.3,
  -1.1, -11.5, -2.1, 2.2, -11.8, 0.5, 4.9, -9.7, 3.3, 6.4, -6.3, 2.0, 5.4, -3.3, 4.2, 5.9, 0.2, 3.0, 7.0, 1.8,
  2.5, 3.5, -0.5, -0.5, 2.9, 0.9, -4.0, 3.4, -0.3, -7.5, 2.9, 3.0, -8.9, 1.7, 5.9, -7.6, -0.3, 8.3, -8.8, 2.4,
  6.7, -6.7, 5.1, 6.6, -3.8, 2.8, 10.3, -4.1, 1.9, 11.3, -4.8, 5.5, 9.5, -1.6, 6.7, 10.3, 0.8, 3.9,
];
// pairs of residues with heavy atoms within 8 A, as indices i < j into the list of residues: i, j, i, j, ...
const CONTACT_PAIRS = [
  0, 1, 0, 2, 0, 3, 0, 4, 0, 5, 0, 18, 0, 19, 0, 21, 0, 37, 0, 38, 0, 39, 0, 40, 0, 41, 0, 46, 0, 47, 0, 50, 0,
  51, 1, 2, 1, 3, 1, 4, 1, 5, 1, 18, 1, 19, 1, 20, 1, 21, 1, 22, 1, 25, 1, 38, 1, 39, 1, 40, 1, 41, 1, 47, 1, 48,
  1, 49, 1, 50, 1, 51, 2, 3, 2, 4, 2, 5, 2, 18, 2, 19, 2, 20, 2, 21, 2, 22, 2, 39, 2, 51, 3, 4, 3, 5, 3, 6, 3, 18,
  3, 19, 3, 20, 3, 21, 3, 36, 3, 37, 3, 38, 3, 39, 3, 40, 3, 41, 3, 51, 4, 5, 4, 6, 4, 7, 4, 18, 4, 19, 4, 20, 4,
  21, 4, 29, 4, 37, 4, 38, 4, 39, 4, 40, 5, 6, 5, 7, 5, 8, 5, 16, 5, 17, 5, 18, 5, 19, 5, 20, 5, 21, 5, 27, 5, 28,
  5, 29, 5, 30, 5, 31, 5, 37, 5, 39, 5, 40, 6, 7, 6, 8, 6, 9, 6, 10, 6, 16, 6, 18, 6, 29, 6, 30, 6, 31, 6, 32, 6,
  33, 6, 34, 6, 35, 6, 36, 6, 37, 6, 38, 6, 39, 6, 40, 7, 8, 7, 9, 7, 10, 7, 11, 7, 12, 7, 13, 7, 14, 7, 29, 7,
  30, 7, 31, 7, 32, 7, 33, 7, 34, 7, 35, 7, 36, 7, 37, 7, 39, 7, 40, 8, 9, 8, 10, 8, 11, 8, 12, 8, 29, 8, 30, 8,
  31, 8, 32, 8, 33, 8, 34, 8, 35, 8, 36, 8, 37, 8, 40, 9, 10, 9, 11, 9, 12, 9, 31, 9, 32, 9, 33, 9, 34, 9, 35, 9,
  36, 10, 11, 10, 12, 10, 13, 10, 14, 10, 30, 10, 31, 10, 32, 10, 33, 10, 34, 10, 35, 11, 12, 11, 13, 11, 14, 11,
  30, 11, 31, 11, 32, 11, 33, 11, 34, 12, 13, 12, 14, 12, 15, 12, 30, 12, 31, 12, 32, 12, 33, 12, 34, 13, 14, 13,
  15, 13, 16, 13, 29, 13, 30, 13, 31, 13, 32, 13, 33, 14, 15, 14, 16, 14, 17, 14, 28, 14, 29, 14, 30, 14, 31, 14,
  32, 14, 33, 14, 34, 14, 40, 14, 41, 14, 42, 15, 16, 15, 17, 15, 18, 15, 27, 15, 28, 15, 29, 15, 30, 15, 31, 15,
  32, 15, 40, 15, 41, 15, 42, 15, 43, 16, 17, 16, 18, 16, 19, 16, 26, 16, 27, 16, 28, 16, 29, 16, 30, 16, 31, 16,
  32, 16, 33, 16, 34, 16, 36, 16, 37, 16, 39, 16, 40, 16, 41, 16, 42, 16, 43, 16, 44, 16, 47, 17, 18, 17, 19, 17,
  20, 17, 25, 17, 26, 17, 27, 17, 28, 17, 29, 17, 30, 17, 31, 17, 37, 17, 38, 17, 39, 17, 40, 17, 41, 17, 42, 17,
  43, 17, 44, 17, 45, 17, 46, 17, 47, 17, 48, 18, 19, 18, 20, 18, 21, 18, 22, 18, 23, 18, 24, 18, 25, 18, 26, 18,
  27, 18, 28, 18, 29, 18, 30, 18, 38, 18, 39, 18, 40, 18, 41, 18, 42, 18, 43, 18, 44, 18, 47, 18, 48, 18, 51, 19,
  20, 19, 21, 19, 22, 19, 23, 19, 24, 19, 25, 19, 26, 19, 27, 19, 28, 19, 29, 19, 38, 19, 39, 19, 40, 19, 41, 19,
  44, 19, 47, 19, 48, 19, 49, 19, 50, 19, 51, 20, 21, 20, 22, 20, 23, 20, 24, 20, 25, 20, 26, 20, 27, 20, 28, 20,
  39, 20, 41, 20, 47, 20, 48, 20, 51, 21, 22, 21, 23, 21, 24, 21, 25, 21, 26, 21, 27, 21, 39, 21, 51, 22, 23, 22,
  24, 22, 25, 22, 27, 23, 24, 23, 25, 23, 26, 23, 27, 24, 25, 24, 26, 24, 27, 24, 48, 24, 51, 25, 26, 25, 27, 25,
  28, 25, 39, 25, 44, 25, 47, 25, 48, 25, 51, 26, 27, 26, 28, 26, 29, 26, 39, 26, 41, 26, 43, 26, 44, 26, 45, 26,
  46, 26, 47, 26, 48, 26, 49, 26, 50, 26, 51, 27, 28, 27, 29, 27, 30, 27, 39, 27, 40, 27, 41, 27, 43, 27, 44, 27,
  47, 27, 48, 28, 29, 28, 30, 28, 31, 28, 41, 28, 44, 28, 47, 29, 30, 29, 31, 29, 32, 29, 33, 29, 36, 29, 37, 29,
  38, 29, 39, 29, 40, 29, 41, 29, 42, 30, 31, 30, 32, 30, 33, 30, 40, 31, 32, 31, 33, 31, 34, 31, 35, 31, 36, 31,
  37, 31, 39, 31, 40, 31, 41, 31, 42, 32, 33, 32, 34, 32, 35, 32, 36, 32, 40, 33, 34, 33, 35, 33, 36, 33, 40, 34,
  35, 34, 36, 34, 37, 34, 40, 35, 36, 35, 37, 35, 38, 35, 40, 36, 37, 36, 38, 36, 39, 36, 40, 36, 41, 37, 38, 37,
  39, 37, 40, 37, 41, 38, 39, 38, 40, 38, 41, 38, 46, 38, 47, 38, 50, 38, 51, 39, 40, 39, 41, 39, 42, 39, 47, 39,
  50, 39, 51, 40, 41, 40, 42, 40, 43, 40, 46, 40, 47, 40, 51, 41, 42, 41, 43, 41, 44, 41, 45, 41, 46, 41, 47, 41,
  48, 41, 49, 41, 50, 41, 51, 42, 43, 42, 44, 42, 45, 42, 46, 42, 47, 43, 44, 43, 45, 43, 46, 43, 47, 43, 48, 43,
  49, 43, 50, 44, 45, 44, 46, 44, 47, 44, 48, 44, 49, 44, 50, 44, 51, 45, 46, 45, 47, 45, 48, 45, 49, 45, 50, 45,
  51, 46, 47, 46, 48, 46, 49, 46, 50, 46, 51, 47, 48, 47, 49, 47, 50, 47, 51, 48, 49, 48, 50, 48, 51, 49, 50, 49,
  51, 50, 51,
];
// the 150 highest-ranked pairs of each score, best first: i, j, i, j, ...
const RANKED = {
  "mutual information": [
  10, 34, 16, 40, 20, 27, 9, 32, 5, 18, 16, 42, 13, 30, 11, 32, 12, 32, 14, 30, 15, 30, 10, 32, 18, 27, 14, 32,
  13, 32, 9, 35, 1, 6, 12, 30, 2, 7, 3, 38, 17, 44, 7, 32, 31, 36, 8, 36, 15, 28, 3, 8, 9, 34, 2, 21, 5, 32, 6,
  32, 6, 36, 31, 40, 2, 8, 0, 5, 3, 37, 1, 7, 8, 37, 6, 40, 29, 37, 30, 40, 29, 40, 8, 40, 5, 27, 31, 37, 34, 42,
  9, 14, 15, 32, 5, 40, 29, 36, 14, 34, 3, 40, 13, 28, 7, 30, 5, 30, 7, 14, 14, 42, 35, 40, 6, 14, 0, 50, 7, 12,
  11, 30, 8, 31, 10, 42, 13, 40, 32, 42, 6, 35, 3, 36, 16, 30, 32, 40, 14, 35, 3, 41, 25, 44, 7, 13, 1, 8, 8, 33,
  6, 37, 5, 37, 35, 42, 6, 12, 15, 27, 5, 14, 12, 35, 16, 29, 11, 34, 7, 15, 12, 40, 32, 37, 0, 6, 0, 38, 30, 50,
  33, 40, 12, 28, 6, 11, 14, 28, 8, 32, 6, 30, 14, 40, 27, 32, 5, 13, 38, 50, 27, 44, 32, 50, 3, 9, 23, 30, 11,
  35, 25, 48, 5, 34, 18, 40, 5, 28, 32, 38, 2, 40, 13, 27, 10, 38, 4, 21, 14, 33, 13, 35, 3, 13, 5, 21, 7, 40, 7,
  28, 12, 34, 40, 50, 28, 44, 17, 28, 4, 40, 9, 30, 13, 42, 8, 29, 14, 27, 42, 50, 6, 13, 12, 27, 16, 31, 32, 44,
  5, 42, 44, 50, 30, 42, 3, 32, 30, 37, 5, 38, 3, 42, 4, 9, 9, 15, 16, 36, 6, 42, 2, 32, 2, 9, 5, 10, 14, 38, 28,
  50,
],
  "mean field": [
  10, 34, 5, 18, 26, 47, 16, 40, 20, 27, 1, 26, 16, 42, 26, 51, 1, 47, 26, 39, 13, 30, 26, 41, 18, 27, 39, 47, 1,
  51, 2, 21, 41, 47, 9, 32, 39, 51, 3, 38, 3, 41, 15, 30, 9, 35, 1, 39, 8, 36, 15, 28, 19, 26, 1, 41, 41, 51, 8,
  33, 19, 51, 17, 44, 31, 36, 17, 26, 6, 36, 0, 50, 19, 47, 0, 38, 29, 37, 25, 44, 4, 21, 1, 19, 29, 40, 17, 47,
  7, 32, 14, 30, 10, 26, 16, 29, 31, 40, 13, 32, 25, 48, 8, 37, 1, 17, 10, 32, 8, 31, 17, 39, 10, 47, 14, 32, 19,
  39, 1, 10, 8, 29, 17, 51, 29, 42, 29, 36, 6, 35, 3, 37, 19, 41, 11, 32, 20, 26, 17, 41, 12, 30, 31, 37, 8, 40,
  1, 20, 19, 37, 10, 51, 26, 43, 29, 51, 19, 29, 12, 32, 5, 27, 7, 28, 13, 28, 20, 47, 7, 30, 18, 40, 7, 15, 17,
  28, 2, 24, 14, 33, 17, 50, 4, 22, 35, 42, 42, 50, 2, 22, 6, 37, 16, 31, 38, 50, 3, 21, 15, 27, 18, 29, 3, 36,
  28, 49, 16, 33, 7, 13, 0, 5, 10, 41, 31, 39, 2, 25, 24, 50, 29, 39, 6, 32, 5, 30, 10, 33, 2, 49, 15, 23, 2, 50,
  25, 30, 23, 30, 26, 33, 19, 24, 29, 41, 15, 45, 13, 35, 7, 14, 14, 42, 8, 26, 20, 51, 28, 44, 10, 39, 1, 8, 11,
  35, 33, 49, 4, 11, 33, 47, 0, 48, 8, 35, 0, 41, 3, 42, 43, 51, 6, 11, 18, 37, 27, 44, 7, 12, 23, 28, 14, 35, 33,
  39, 22, 45, 9, 34, 42, 49,
],
  "pseudolikelihood": [
  10, 34, 20, 27, 16, 40, 5, 18, 16, 42, 9, 32, 17, 44, 9, 35, 13, 30, 18, 27, 3, 38, 3, 41, 15, 30, 15, 28, 2,
  21, 31, 36, 8, 36, 0, 38, 14, 30, 13, 32, 6, 36, 0, 50, 29, 37, 25, 44, 3, 37, 11, 32, 8, 33, 12, 32, 19, 24,
  25, 48, 10, 32, 4, 21, 26, 47, 7, 32, 12, 30, 29, 36, 26, 51, 17, 28, 8, 37, 1, 26, 26, 41, 39, 51, 14, 32, 26,
  39, 29, 40, 1, 47, 16, 29, 41, 47, 39, 47, 8, 31, 19, 51, 31, 40, 41, 51, 5, 27, 1, 51, 0, 41, 31, 37, 8, 29, 7,
  15, 19, 26, 6, 35, 1, 39, 1, 41, 7, 30, 19, 47, 35, 42, 13, 28, 8, 40, 29, 51, 9, 34, 5, 21, 7, 13, 29, 39, 31,
  39, 1, 8, 19, 29, 19, 37, 1, 19, 19, 39, 17, 26, 2, 50, 26, 33, 6, 32, 2, 49, 26, 43, 17, 39, 10, 26, 20, 26, 3,
  36, 1, 20, 33, 39, 7, 12, 2, 24, 33, 47, 2, 22, 10, 47, 22, 45, 17, 47, 8, 26, 19, 41, 38, 50, 29, 41, 18, 29,
  24, 45, 0, 5, 1, 10, 20, 47, 17, 23, 42, 50, 5, 30, 25, 30, 11, 35, 4, 22, 4, 39, 26, 34, 17, 43, 28, 50, 7, 14,
  11, 30, 6, 11, 31, 38, 43, 51, 8, 35, 16, 46, 18, 37, 34, 47, 1, 17, 17, 51, 6, 37, 0, 48, 7, 28, 1, 33, 10, 33,
  18, 24, 28, 44, 29, 47, 8, 47, 2, 38, 10, 51, 24, 50, 23, 28, 0, 49, 17, 24, 10, 42, 37, 51, 2, 45, 20, 51, 15,
  50, 24, 49, 36, 51,
],
};
const SCORES = Object.keys(RANKED);
const SHORT = { "mutual information": "MI", "mean field": "mean field", "pseudolikelihood": "pseudolikelihood" };

const CONTACT = new Uint8Array(NRES * NRES);
for (let k = 0; k < CONTACT_PAIRS.length; k += 2) {
  CONTACT[CONTACT_PAIRS[k] * NRES + CONTACT_PAIRS[k + 1]] = 1;
  CONTACT[CONTACT_PAIRS[k + 1] * NRES + CONTACT_PAIRS[k]] = 1;
}

// the n best pairs of a score as [i, j, isContact]
function topPairs(score, n) {
  const r = RANKED[score], out = [];
  for (let k = 0; k < Math.min(n, NMAX); k++) out.push([r[2 * k], r[2 * k + 1], CONTACT[r[2 * k] * NRES + r[2 * k + 1]] === 1]);
  return out;
}
function countContacts(score, n) { return topPairs(score, n).filter((p) => p[2]).length; }

// distance between two alpha carbons (A)
function caDistance(i, j) {
  return Math.hypot(CA[3 * i] - CA[3 * j], CA[3 * i + 1] - CA[3 * j + 1], CA[3 * i + 2] - CA[3 * j + 2]);
}

const W = 1000, H = 470;
const MX = 62, MY = 22, MS = 400, CELL = MS / NRES;          // contact map: origin and size
const SX = 750, SY = 218, SCALE = 14;                        // structure: center and pixels per A

const CSS = `
.dc-root { --dc-fg: #212529; --dc-muted: #6c757d; --dc-border: #ced4da; --dc-btn: #f8f9fa; --dc-card: #ffffff;
  --dc-teal: ${TEAL}; --dc-red: ${CARDINAL}; --dc-contact: #dee2e6; --dc-chain: #868e96;
  color: var(--dc-fg); background: var(--dc-card); border: 1px solid var(--dc-border); border-radius: 10px;
  padding: 0.7em 1em; text-align: left; line-height: 1.4; letter-spacing: normal; font-family: inherit;
  box-sizing: border-box; max-width: 100%; margin: 0.6em 0 1.2em; }
.dc-root.dc-dark { --dc-fg: #e9ecef; --dc-muted: #adb5bd; --dc-border: #495057; --dc-btn: #2b3035; --dc-card: #1e2125;
  --dc-teal: #45a9c6; --dc-red: #f05d6f; --dc-contact: #3d444b; --dc-chain: #adb5bd; }
.dc-controls { display: flex; flex-wrap: wrap; align-items: center; gap: 0.4em 0.6em; margin: 0 0 0.3em; }
.dc-btn { font: inherit; color: var(--dc-fg); background: var(--dc-btn); border: 1px solid var(--dc-border);
  border-radius: 999px; padding: 0.12em 0.6em; cursor: pointer; line-height: 1.5; margin: 0; white-space: nowrap; }
.dc-btn:hover { border-color: ${TEAL}; }
.dc-btn.dc-on { border-color: var(--dc-teal); box-shadow: inset 0 0 0 1px var(--dc-teal); }
.dc-slider { display: flex; align-items: center; gap: 0.5em; }
.dc-slider input { width: 6em; max-width: 40vw; accent-color: ${TEAL}; }
.dc-val { font-variant-numeric: tabular-nums; min-width: 2em; }
.dc-plot { display: block; width: 100%; height: auto; }
.dc-plot text { font-family: inherit; fill: var(--dc-fg); }
.dc-caption { margin: 0.1em 0 0; min-height: 1.5em; font-variant-numeric: tabular-nums; }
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
  const root = html("div", "dc-root", el);
  root.setAttribute("data-prevent-swipe", "");
  root.style.fontSize = get("fontSize", "15px");

  let n = Math.max(1, Math.min(NMAX, Math.round(+get("pairs", 53) || 53)));
  let score = SCORES.includes(get("score", "")) ? get("score", "") : "pseudolikelihood";
  let turning = true, angle = 0;

  // controls: one row
  const controls = html("div", "dc-controls", root);
  const box = html("label", "dc-slider", controls);
  html("span", null, box).textContent = "pairs";
  const input = html("input", null, box); input.type = "range"; input.min = 1; input.max = NMAX; input.step = 1; input.value = n;
  const val = html("span", "dc-val", box);
  input.addEventListener("change", () => input.blur());
  const button = (text, fn) => { const b = html("button", "dc-btn", controls, text); b.type = "button"; b.addEventListener("click", () => { b.blur(); fn(); }); return b; };
  const scoreButtons = SCORES.map((s) => { const b = button(SHORT[s], () => { score = s; sync(); }); b.title = s; return b; });
  const bTurn = button("pause", () => { turning = !turning; sync(); });

  const plot = svg("svg", { viewBox: `0 0 ${W} ${H}`, class: "dc-plot", role: "img",
    "aria-label": "contact map of a protein with predicted contacts, and the chain of the protein with the same pairs drawn as lines" }, root);

  // contact map: gray cells for the contacts of the crystal structure, y axis pointing up
  const cellX = (i) => MX + i * CELL, cellY = (j) => MY + MS - (j + 1) * CELL;
  let d = "";
  for (let i = 0; i < NRES; i++) for (let j = 0; j < NRES; j++) {
    if (i === j || CONTACT[i * NRES + j]) d += `M${cellX(i).toFixed(1)} ${cellY(j).toFixed(1)}h${CELL.toFixed(2)}v${CELL.toFixed(2)}h${(-CELL).toFixed(2)}z`;
  }
  svg("path", { d, fill: "var(--dc-contact)" }, plot);
  svg("rect", { x: MX, y: MY, width: MS, height: MS, fill: "none", stroke: "var(--dc-muted)", "stroke-width": 1.2 }, plot);
  for (let r = 10; r <= 50; r += 10) {
    const c = (r - FIRST + 0.5) * CELL;
    svg("line", { x1: MX + c, x2: MX + c, y1: MY + MS, y2: MY + MS + 6, stroke: "var(--dc-muted)" }, plot);
    svg("text", { x: MX + c, y: MY + MS + 24, "text-anchor": "middle", "font-size": 17 }, plot).textContent = r;
    svg("line", { x1: MX - 6, x2: MX, y1: MY + MS - c, y2: MY + MS - c, stroke: "var(--dc-muted)" }, plot);
    svg("text", { x: MX - 10, y: MY + MS - c + 6, "text-anchor": "end", "font-size": 17 }, plot).textContent = r;
  }
  svg("text", { x: MX + MS / 2, y: H - 6, "text-anchor": "middle", "font-size": 18 }, plot).textContent = "residue";
  svg("text", { x: 18, y: MY + MS / 2, "text-anchor": "middle", "font-size": 18, transform: `rotate(-90 18 ${MY + MS / 2})` }, plot).textContent = "residue";
  const dots = [];
  for (let k = 0; k < NMAX; k++) dots.push(svg("circle", { r: 4.2, visibility: "hidden" }, plot));

  // structure: chain segments and one line per predicted pair
  const segments = [];
  for (let i = 0; i < NRES - 1; i++) segments.push(svg("line", { stroke: "var(--dc-chain)", "stroke-width": 5, "stroke-linecap": "round" }, plot));
  const links = [];
  for (let k = 0; k < NMAX; k++) links.push(svg("line", { "stroke-width": 2.2, "stroke-linecap": "round", visibility: "hidden" }, plot));
  const ends = [svg("text", { "font-size": 17, "text-anchor": "middle" }, plot), svg("text", { "font-size": 17, "text-anchor": "middle" }, plot)];
  ends[0].textContent = FIRST; ends[1].textContent = FIRST + NRES - 1;
  // key
  svg("line", { x1: 560, x2: 592, y1: H - 12, y2: H - 12, stroke: "var(--dc-teal)", "stroke-width": 4, "stroke-linecap": "round" }, plot);
  svg("text", { x: 600, y: H - 6, "font-size": 17 }, plot).textContent = "contact";
  svg("line", { x1: 720, x2: 752, y1: H - 12, y2: H - 12, stroke: "var(--dc-red)", "stroke-width": 4, "stroke-linecap": "round" }, plot);
  svg("text", { x: 760, y: H - 6, "font-size": 17 }, plot).textContent = "not a contact";

  const caption = html("div", "dc-caption", root);

  const px = new Float64Array(NRES), py = new Float64Array(NRES), pz = new Float64Array(NRES);
  let pairs = [];
  function project() {
    const c = Math.cos(angle), s = Math.sin(angle);
    for (let i = 0; i < NRES; i++) {
      const x = CA[3 * i], y = CA[3 * i + 1], z = CA[3 * i + 2];
      px[i] = SX + SCALE * (c * x + s * z); py[i] = SY - SCALE * y; pz[i] = -s * x + c * z;
    }
  }
  function drawStructure() {
    project();
    for (let i = 0; i < NRES - 1; i++) {
      const e = segments[i], depth = (pz[i] + pz[i + 1]) / 2;
      e.setAttribute("x1", px[i].toFixed(1)); e.setAttribute("y1", py[i].toFixed(1));
      e.setAttribute("x2", px[i + 1].toFixed(1)); e.setAttribute("y2", py[i + 1].toFixed(1));
      e.setAttribute("stroke-opacity", Math.max(0.35, Math.min(1, 0.7 + depth / 30)).toFixed(2));
    }
    pairs.forEach(([i, j], k) => {
      const e = links[k];
      e.setAttribute("x1", px[i].toFixed(1)); e.setAttribute("y1", py[i].toFixed(1));
      e.setAttribute("x2", px[j].toFixed(1)); e.setAttribute("y2", py[j].toFixed(1));
    });
    [0, NRES - 1].forEach((i, k) => {
      const dx = px[i] - SX, dy = py[i] - SY, r = Math.hypot(dx, dy) || 1;
      ends[k].setAttribute("x", (px[i] + 20 * dx / r).toFixed(1)); ends[k].setAttribute("y", (py[i] + 20 * dy / r + 6).toFixed(1));
    });
  }
  function sync() {
    pairs = topPairs(score, n);
    val.textContent = n;
    scoreButtons.forEach((b, k) => b.classList.toggle("dc-on", SCORES[k] === score));
    bTurn.textContent = turning ? "pause" : "turn";
    for (let k = 0; k < NMAX; k++) {
      const on = k < pairs.length;
      dots[k].setAttribute("visibility", on ? "visible" : "hidden");
      links[k].setAttribute("visibility", on ? "visible" : "hidden");
      if (!on) continue;
      const [i, j, hit] = pairs[k], color = hit ? "var(--dc-teal)" : "var(--dc-red)";
      dots[k].setAttribute("cx", (cellX(i) + CELL / 2).toFixed(1)); dots[k].setAttribute("cy", (cellY(j) + CELL / 2).toFixed(1));
      dots[k].setAttribute("fill", color);
      links[k].setAttribute("stroke", color);
    }
    // false predictions on top, so that they are not hidden by the true ones
    pairs.forEach(([, , hit], k) => { if (!hit) { plot.appendChild(dots[k]); plot.appendChild(links[k]); } });
    drawStructure();
    const hits = pairs.filter((p) => p[2]).length, miss = n - hits;
    caption.textContent = n === 1
      ? `The strongest pair by ${score} is ${hits ? "a contact" : "not a contact"} in the crystal structure.`
      : `Of the ${n} strongest pairs by ${score}, ${hits} are contacts in the crystal structure and ${miss} ${miss === 1 ? "is" : "are"} not.`;
  }

  input.addEventListener("input", () => { n = +input.value; sync(); });
  sync();

  let visible = true, raf = 0, alive = true;
  const io = typeof IntersectionObserver !== "undefined"
    ? new IntersectionObserver((entries) => { visible = entries[entries.length - 1].isIntersecting; }) : null;
  if (io) io.observe(root);
  const tick = () => {
    if (!alive) return;
    if (turning && visible) { angle += 0.006; drawStructure(); }
    raf = requestAnimationFrame(tick);
  };

  const html0 = typeof document !== "undefined" ? document.documentElement : null;
  const syncDark = () => {
    const dark = !!html0 && html0.classList.contains("dark");
    if (dark !== root.classList.contains("dc-dark")) root.classList.toggle("dc-dark", dark);
  };
  const obs = html0 && typeof MutationObserver !== "undefined" ? new MutationObserver(syncDark) : null;
  if (obs) obs.observe(html0, { attributes: true, attributeFilter: ["class"] });
  syncDark();

  raf = requestAnimationFrame(tick);
  return () => { alive = false; cancelAnimationFrame(raf); if (obs) obs.disconnect(); if (io) io.disconnect(); };
}

export default { render };
export { topPairs, countContacts, caDistance, SCORES, RANKED, CA, NRES };
