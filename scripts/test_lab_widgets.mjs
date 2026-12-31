// Checks of the simulations inside the exploratory widgets of Appendix C, against exact results and known equations of state.
//
// Usage: node scripts/test_lab_widgets.mjs            all of them, about a minute
//        node scripts/test_lab_widgets.mjs ising      one of: fluid chain landscape ising disks protein
import { Fluid } from "../widgets/lab_md_fluid.mjs";
import { Chain, idealR2 } from "../widgets/lab_md_chain.mjs";
import { Walkers, exactX, LANDS } from "../widgets/lab_md_vs_mc.mjs";
import { Ising, exactE, exactM, TC } from "../widgets/lab_mc_ising.mjs";
import { Disks } from "../widgets/lab_mc_disks.mjs";
import { Protein, SEQS, seeded } from "../widgets/lab_mc_protein.mjs";

let failed = 0;
function check(name, got, want, tol) {
  const ok = Math.abs(got - want) <= tol; if (!ok) failed++;
  console.log(`${ok ? "ok  " : "FAIL"} ${name}: ${got.toFixed(4)}, expected ${want.toFixed(4)} within ${tol}`);
}
// largest difference between a force array and the numerical gradient of an energy function
function gradientError(x, F, energy, n = 12) {
  let worst = 0;
  for (let q = 0; q < n; q++) { const k = Math.floor(q * x.length / n), h = 1e-5, v = x[k]; x[k] = v + h; const a = energy(); x[k] = v - h; const b = energy(); x[k] = v; worst = Math.max(worst, Math.abs(F[k] + (a - b) / (2 * h))); }
  return worst;
}

const tests = {
  fluid() {
    const f = new Fluid(64, 0.6, 1, 0.5, seeded(1));
    for (let i = 0; i < 400; i++) f.step(0.005, 1, 1);
    const F = f.F.slice();
    check("fluid, a = 0.5: force against the gradient", gradientError(f.pos, F, () => { f.forces(); return f.U; }), 0, 2e-3);
    f.forces();
    const e0 = f.kinetic() + f.U; for (let i = 0; i < 4000; i++) f.step(0.004, 1, 0);
    check("fluid, isolated: energy per particle after 4000 steps", (f.kinetic() + f.U) / f.N, e0 / f.N, 0.01);
    // dilute gas: p / nT = 1 + B2 n + ..., B2 = -pi int (exp(-u/T) - 1) r dr for the cut and shifted potential
    for (const a of [1, 0]) {
      const T = 1, n = 0.05, g = new Fluid(64, n, T, a, seeded(2)); let B = 0, p = 0, m = 0, k = 0;
      const cut = 4 * a * (2.5 ** -12 - 2.5 ** -6);
      for (let r = 0.0005; r < 2.5; r += 0.001) { const i6 = r ** -6, u = (r * r < 2 ** (1 / 3) ? 4 * i6 * (i6 - 1) + 1 - a : 4 * a * i6 * (i6 - 1)) - cut; B -= Math.PI * (Math.exp(-u / T) - 1) * r * 0.001; }
      for (let i = 0; i < 80000; i++) { g.step(0.005, T, 1); if (i > 5000 && i % 10 === 0) { p += g.pressure() / (n * T); k += g.temperature(); m++; } }
      check(`fluid, a = ${a}: temperature of the bath`, k / m, T, 0.02);
      check(`fluid, a = ${a}: p / nT of the gas at n = 0.05`, p / m, 1 + B * n, 0.03);
    }
  },
  chain() {
    const c = new Chain(20, seeded(3)); Object.assign(c, { e: 1.5, kappa: 4, f: 2 }); c.forces(); for (let i = 0; i < 3000; i++) c.step();
    const x = c.x, E = () => {
      let u = -c.f * (x[57] - x[0]); const d = (i, j) => Math.hypot(x[3 * i] - x[3 * j], x[3 * i + 1] - x[3 * j + 1], x[3 * i + 2] - x[3 * j + 2]);
      for (let i = 0; i < 19; i++) u += 100 * (d(i, i + 1) - 1) ** 2;
      for (let i = 1; i < 19; i++) { let s = 0; for (let k = 0; k < 3; k++) s += (x[3 * i + k] - x[3 * i - 3 + k]) * (x[3 * i + 3 + k] - x[3 * i + k]); u += c.kappa * (1 - s / d(i, i - 1) / d(i, i + 1)); }
      for (let i = 0; i < 18; i++) for (let j = i + 2; j < 20; j++) { const r = d(i, j), v = 4 * (r ** -12 - r ** -6); if (r < 2.5) u += r < 2 ** (1 / 6) ? 1.5 * v : 1.5 * v; }
      return u;
    };
    check("chain, e = 1.5: force against the gradient", gradientError(x, c.F.slice(), E, 60), 0, 5e-3);
    for (const [N, kappa] of [[20, 0], [20, 5]]) {
      const g = new Chain(N, seeded(4)); g.ghost = true; g.kappa = kappa; g.forces(); let s = 0, n = 0; const sum = new Float64Array(N);
      for (let i = 0; i < 700000; i++) { g.step(); if (i > 20000 && i % 50 === 0) { g.addSeparations(sum); s += g.size().r2; n++; } }
      check(`ghost chain, N = ${N}, kappa = ${kappa}: <R^2> over the exact value`, s / n / idealR2(N - 1, kappa), 1, 0.06);
      check(`ghost chain, N = ${N}, kappa = ${kappa}: distance over 5 bonds over the exact value`, sum[5] / n / idealR2(5, kappa), 1, 0.03);
    }
  },
  landscape() {
    for (const [land, T] of [["wells", 0.4], ["three", 0.4], ["rough", 0.6], ["neck", 0.5]]) {
      const ex = exactX(land, T), L = LANDS[land], x = [L.start[0] + 0.21, L.start[1] - 0.13], h = 1e-5;
      check(`${land}: dU/dx`, L.G(...x)[0], (L.U(x[0] + h, x[1]) - L.U(x[0] - h, x[1])) / 2 / h, 1e-4);
      check(`${land}: dU/dy`, L.G(...x)[1], (L.U(x[0], x[1] + h) - L.U(x[0], x[1] - h)) / 2 / h, 1e-4);
      let m2 = 0, m1 = 0; ex.xs.forEach((v, i) => { const w = ex.p[i] * (ex.xs[1] - ex.xs[0]); m1 += w * v; m2 += w * v * v; });
      for (const kind of ["md", "mc"]) {
        const w = new Walkers(kind, land, 200, T, seeded(5)); let left = 0, s2 = 0, n = 0;
        for (let i = 0; i < 40000; i++) { w.step(T, 1, 0.7); if (i > 15000 && i % 5 === 0) for (let k = 0; k < 200; k++) { n++; if (w.x[k] < L.split) left++; s2 += w.x[k] ** 2; } }
        check(`${land}, ${kind}: share on the left`, left / n, ex.left, 0.025);
        check(`${land}, ${kind}: <x^2>`, s2 / n, m2, 0.03 * m2 + 0.005);
      }
    }
  },
  ising() {
    const L = 3, T = 2.6;                                             // all 512 states of a 3 x 3 lattice
    for (const J of [1, -1]) for (const h of [0, 0.4]) for (const move of ["metropolis", "heat", "cluster", "swap"]) {
      const s = new Ising(L, J, h, 0.56, seeded(6)), M0 = s.M; let Z = 0, E = 0, M = 0;
      const r = new Ising(L, J, h, 0.5, seeded(1));
      for (let b = 0; b < 512; b++) { for (let k = 0; k < 9; k++) r.s[k] = b >> k & 1 ? 1 : -1; r.measure(); if (move === "swap" && r.M !== M0) continue; const w = Math.exp(-r.E / T); Z += w; E += w * r.E; M += w * Math.abs(r.M); }
      let e = 0, m = 0; const n = 600000;
      for (let i = 0; i < n; i++) { s.sweep(move, T); e += s.E; m += Math.abs(s.M); }
      check(`3 x 3, J = ${J}, h = ${h}, ${move}: <E>`, e / n, E / Z, 0.06); check(`3 x 3, J = ${J}, h = ${h}, ${move}: <|M|>`, m / n, M / Z, 0.03);
      const keep = [s.E, s.M]; s.measure(); check("   running energy and magnetization stay exact", Math.abs(keep[0] - s.E) + Math.abs(keep[1] - s.M), 0, 1e-6);
    }
    check("Onsager energy at Tc", exactE(TC), -Math.SQRT2, 1e-3);
    const s = new Ising(64, 1, 0, 1, seeded(7)); let e = 0, m = 0, n = 0;
    for (let i = 0; i < 2500; i++) { s.sweep("cluster", 2.1); if (i > 200) { e += s.E / s.N; m += Math.abs(s.M) / s.N; n++; } }
    check("64 x 64, T = 2.1: energy against Onsager", e / n, exactE(2.1), 0.005); check("64 x 64, T = 2.1: magnetization against Yang", m / n, exactM(2.1), 0.01);
  },
  disks() {
    const contact = (d, sweeps, delta) => { let c = 0, n = 0; const dr = 0.04; for (let i = 0; i < sweeps; i++) { d.sweep(delta); if (i > sweeps / 10 && i % 5 === 0) { const h = [0, 0]; d.pairs(1 + 2 * dr, (a, b, r) => { h[r < 1 + dr ? 0 : 1]++; }); const g = [0, 1].map((k) => 2 * h[k] / (d.N * d.N / (d.Lx * d.Ly) * Math.PI * ((1 + (k + 1) * dr) ** 2 - (1 + k * dr) ** 2))); c += 1.5 * g[0] - 0.5 * g[1]; n++; } } return c / n; };
    for (const eta of [0.2, 0.45]) { const d = new Disks(64, eta, seeded(8)); check(`hard disks, eta = ${eta}: pressure against Henderson's equation`, 1 + 2 * eta * contact(d, 12000, 0.4), (1 + eta * eta / 8) / (1 - eta) ** 2, 0.03 * (1 + eta * eta / 8) / (1 - eta) ** 2 * 1.5); }
    const d = new Disks(64, 0.01, seeded(9)); d.e = 1.5; let c = 0, n = 0;
    for (let i = 0; i < 60000; i++) { d.sweep(4); if (i > 1000) { d.pairs(1.2, () => { c++; }); n++; } }
    check("sticky disks, dilute: g in the well over exp(1.5)", 2 * c / n / (64 * 64 / (d.Lx * d.Ly) * Math.PI * 0.44) / Math.exp(1.5), 1, 0.08);
    const q = new Disks(144, 0.45, seeded(10)); for (let i = 0; i < 1500; i++) { q.toward(0.62); q.sweep(0.15); }
    let m = 9; q.pairs(1.3, (i, j, r) => { m = Math.min(m, r); }); check("compression reaches eta = 0.62", q.eta, 0.62, 1e-9); check("   with no overlap", m >= 1 ? 0 : 1, 0, 0);
  },
  protein() {
    // all self-avoiding walks of a 10-mer
    const seq = "HPHHPPHHPH", T = 0.7, H = [...seq].map((c) => c === "H"), pts = [[0, 0]], on = new Map([["0,0", 0]]); let Z = 0, E = 0, R = 0;
    (function grow() {
      const n = pts.length;
      if (n === seq.length) {
        let c = 0, a = 0, b = 0, s = 0; for (let i = 0; i < n; i++) { a += pts[i][0] / n; b += pts[i][1] / n; if (H[i]) for (const [u, v] of [[1, 0], [0, 1], [-1, 0], [0, -1]]) { const j = on.get((pts[i][0] + u) + "," + (pts[i][1] + v)); if (j > i + 1 && H[j]) c++; } }
        for (const p of pts) s += ((p[0] - a) ** 2 + (p[1] - b) ** 2) / n; const w = Math.exp(c / T); Z += w; E -= w * c; R += w * Math.sqrt(s); return;
      }
      for (const [u, v] of [[1, 0], [0, 1], [-1, 0], [0, -1]]) { const q = [pts[n - 1][0] + u, pts[n - 1][1] + v], k = q.join(); if (on.has(k)) continue; on.set(k, n); pts.push(q); grow(); pts.pop(); on.delete(k); }
    })();
    const p = new Protein(seq, seeded(11)); let e = 0, r = 0; const n = 6e6; for (let i = 0; i < n; i++) { p.move(T); e += p.E; if (i % 10 === 0) r += p.rg(); }
    check("10-mer: <E> against all walks", e / n, E / Z, 0.02); check("10-mer: <Rg> against all walks", r / (n / 10), R / Z, 0.01);
    for (const k in SEQS) {
      let best = 0, tot = 0; const rand = seeded(12);
      for (let t = 0; t < 14 && best > SEQS[k][1]; t++) { const q = new Protein(SEQS[k][0], rand); for (let T = 1; T > 0.18; T *= k === "36" ? 0.999995 : 0.99997) { q.move(T); q.move(T); q.move(T); q.move(T); q.move(T); q.move(T); tot += 6; if (q.E < best) best = q.E; } }
      check(`benchmark chain of ${k}: lowest energy found (${(tot / 1e6).toFixed(1)} million moves)`, best, SEQS[k][1], 0);
    }
  },
};
const pick = process.argv.slice(2);
for (const name of pick.length ? pick : Object.keys(tests)) { const t0 = Date.now(); tests[name](); console.log(`---- ${name}: ${((Date.now() - t0) / 1000).toFixed(1)} s`); }
process.exit(failed ? 1 : 0);
