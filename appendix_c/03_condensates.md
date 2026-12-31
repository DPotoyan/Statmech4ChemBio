---
kernelspec:
  name: python3
  display_name: Python 3
---

# C3. Chains and Biomolecular Condensates

[Slides for this lecture](https://dpotoyan.github.io/Statmech4ChemBio/slides/appendix_c/03_condensates.html)

```{code-cell} python
:tags: [remove-cell]
# synced: style
import numpy as np
import matplotlib.pyplot as plt

TEAL, CARDINAL, GRAY, PURPLE, ORANGE = "#107895", "#C8102E", "#6c757d", "#6a3d9a", "#e07b00"
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight", "savefig.facecolor": "white",
    "font.size": 13, "axes.labelsize": 13, "axes.titlesize": 13, "xtick.labelsize": 12, "ytick.labelsize": 12,
    "legend.fontsize": 12, "legend.frameon": False, "legend.handlelength": 1.8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 1.0, "axes.edgecolor": "#495057",
    "axes.prop_cycle": plt.cycler(color=[TEAL, CARDINAL, ORANGE, PURPLE, GRAY]),
    "lines.linewidth": 2.4, "lines.markersize": 6, "axes.grid": False,
    "xtick.direction": "out", "ytick.direction": "out", "mathtext.fontset": "dejavusans",
})
try:                                                   # crisp 2x PNGs on the website
    from matplotlib_inline.backend_inline import set_matplotlib_formats
    set_matplotlib_formats("retina")
except Exception:
    pass
```


This lecture is optional and can be read after Module 4. It continues [Lecture 4.5](../4_ising/04_polymers.md) in two directions: down to a single chain, and out to the liquid droplets that proteins and RNA form in cells.

:::{note} **What you need to know**

- A flexible chain is a **random walk**: its size is $R = bN^{1/2}$ and its end-to-end vector is Gaussian. Stretching it costs entropy, which makes the chain a spring of stiffness $3k_BT/Nb^2$.
- **Excluded volume** swells a real chain to $R \sim N^{\nu}$ with $\nu = 0.588$. Flory's balance of elastic entropy against repulsion gives $\nu = 3/(d + 2)$.
- **Solvent quality** takes a chain from a swollen coil through the **theta point**, where it is ideal, to a dense **globule**, $R \sim N^{1/3}$.
- **One chain and many chains obey the same free energy.** The theta point of the chain is the critical point of the solution of long chains, $\chi = \tfrac12$, and a globule has the density of the dense phase.
- **Biomolecular condensates** are, to a first approximation, the dense phase of flexible proteins and RNA with many weak contacts. Stickers, charge and the temperature dependence of $\chi$ supply the chemistry.
- **Droplets coarsen.** Small droplets dissolve and large ones grow, $\langle R\rangle \propto t^{1/3}$. A lattice-gas simulation shows this, and shows how far mean-field theory is from the exact coexistence curve.

:::

### One chain, three shapes

Lecture 4.5 treated a polymer solution as a lattice filled with segments at a uniform volume fraction $\phi$. A single chain is the opposite limit: $N$ connected segments alone in the solvent. The figure shows one chain, simulated on a cubic lattice, in three solvents.

```{code-cell} python
:tags: [hide-input]
# fig: cd_shapes
import itertools
from numba import njit
from scipy.optimize import brentq

def lattice_symmetries():
    """The 47 rotations and reflections of the cubic lattice (signed permutation matrices), identity left out."""
    ops = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product([1, -1], repeat=3):
            S = np.zeros((3, 3), dtype=np.int64)
            S[np.arange(3), perm] = signs
            if not np.array_equal(S, np.eye(3, dtype=np.int64)):
                ops.append(S)
    return np.array(ops)

@njit
def occupied_neighbors(occ, p, L):
    x, y, z = p[0] % L, p[1] % L, p[2] % L
    return (occ[(x + 1) % L, y, z] + occ[(x - 1) % L, y, z] + occ[x, (y + 1) % L, z]
            + occ[x, (y - 1) % L, z] + occ[x, y, (z + 1) % L] + occ[x, y, (z - 1) % L])

@njit
def pivot_mc(N, ops, beps, n_steps, seed):
    """Self-avoiding walk of N bonds on the cubic lattice with energy -eps per contact, beps = eps / k_B T.
    Pivot move: rotate or reflect the tail beyond a random site. Returns R^2 and R_g^2 every 10 steps."""
    np.random.seed(seed)
    L = N + 2                                        # table of occupied sites, too large for the chain to meet its image
    occ = np.zeros((L, L, L), dtype=np.int64)
    x = np.zeros((N + 1, 3), dtype=np.int64)
    x[:, 0] = np.arange(N + 1)                       # start from a straight rod
    new = x.copy()
    for i in range(N + 1):
        occ[x[i, 0] % L, x[i, 1] % L, x[i, 2] % L] = 1
    R2, Rg2, accepted = np.zeros(n_steps // 10), np.zeros(n_steps // 10), 0
    for step in range(n_steps):
        k = np.random.randint(1, N)                  # pivot site
        S = ops[np.random.randint(ops.shape[0])]     # symmetry operation for the tail k+1 ... N
        for i in range(k + 1, N + 1):                # lift the tail off the lattice
            occ[x[i, 0] % L, x[i, 1] % L, x[i, 2] % L] = 0
        ok, n_old, n_new = True, 0, 0
        for i in range(k + 1, N + 1):
            for a in range(3):
                new[i, a] = (x[k, a] + S[a, 0] * (x[i, 0] - x[k, 0]) + S[a, 1] * (x[i, 1] - x[k, 1])
                             + S[a, 2] * (x[i, 2] - x[k, 2]))
            if occ[new[i, 0] % L, new[i, 1] % L, new[i, 2] % L] == 1:
                ok = False                           # the rotated tail would overlap the head: reject
                break
            n_new += occupied_neighbors(occ, new[i], L)       # contacts between head and tail, after and before
            n_old += occupied_neighbors(occ, x[i], L)         # contacts inside the rigid tail do not change
        if ok and np.random.random() < np.exp(beps * (n_new - n_old)):       # Metropolis on the contact energy
            x[k + 1:] = new[k + 1:]
            accepted += 1
        for i in range(k + 1, N + 1):                # put the tail back, old or new
            occ[x[i, 0] % L, x[i, 1] % L, x[i, 2] % L] = 1
        if step % 10 == 0:
            for a in range(3):
                R2[step // 10] += (x[N, a] - x[0, a])**2
                Rg2[step // 10] += np.var(x[:, a])
    return R2, Rg2, x, accepted / n_steps

ops = lattice_symmetries()
shapes = [(0.0, "good solvent: coil", TEAL), (0.3, "theta solvent: ideal", PURPLE), (0.6, "poor solvent: globule", CARDINAL)]
fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.6), gridspec_kw={"wspace": 0.06})
for ax, (be, label, col) in zip(axes, shapes):
    R2, Rg2, x, acc = pivot_mc(128, ops, be, 200_000, seed=2)
    conf = x - x.mean(axis=0)
    ax.plot(conf[:, 0], conf[:, 1], "-", lw=1.1, color=col)
    ax.plot(conf[:, 0], conf[:, 1], "o", ms=2.6, color=col)
    ax.set_xlim(-17, 17); ax.set_ylim(-17, 17); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    ax.set_xlabel(label, labelpad=6); ax.xaxis.set_label_position("top")
    ax.text(0, 13.5, f"$R_g = {np.sqrt(Rg2[4000:].mean()):.1f}\\,b$", ha="center", fontsize=11.5)
    for side in ax.spines.values():
        side.set_visible(False)
plt.show()
```

Fig. One chain of $N = 128$ bonds on a cubic lattice, projected on a plane, at three strengths of the attraction between its segments. Left: no attraction. Middle: $\varepsilon = 0.3\,k_BT$ per contact. Right: $\varepsilon = 0.6\,k_BT$. $R_g$: the radius of gyration, averaged over the simulation.

- **The same molecule has three sizes.** Nothing changed but the solvent, or the temperature.
- **The globule is a droplet made of one chain.** It has an inside of uniform density and a surface.

The questions of this lecture:

- **How large is a chain**, and why does its size grow as a power of its length?
- **What does the solvent do** to one chain, and how is that related to the phase separation of many?
- **Why do cells build droplets out of disordered proteins and RNA**, and what does polymer physics predict about them?
- **How do droplets grow** once they exist?

### The ideal chain is a random walk

The simplest model of a flexible polymer is the **freely jointed chain**: $N$ bonds of length $b$, each pointing in a random direction, independent of the others. The end-to-end vector is the sum of the bond vectors, $\mathbf R = \sum_i\mathbf r_i$. This is the random walk of [Lecture 1.3](../1_stats/RandomWalk.md), with the bond number in the role of time.

:::{important} **Ideal chain**

$$
\langle R^2\rangle = Nb^2, \qquad P(\mathbf R) = \Big(\frac{3}{2\pi Nb^2}\Big)^{3/2}\exp\Big(-\frac{3R^2}{2Nb^2}\Big)
$$

- $N$: number of bonds. $b$: bond length. $\mathbf R$: vector from one end to the other.
- **The size grows as the square root of the length**, $R = bN^{1/2}$. A chain of $10^4$ bonds has a contour length of $10^4\,b$ and a size of $100\,b$.
- **The distribution is Gaussian** by the central limit theorem, with variance $Nb^2/3$ for each component.
- **A coil is mostly empty.** It spans a volume $\sim N^{3/2}b^3$, so its own segments fill a fraction $\sim N^{-1/2}$ of it.
:::

:::{tip} **Going further: size and distribution of the ideal chain**
:class: dropdown

**Mean square size.** Different bonds are independent, $\langle\mathbf r_i\cdot\mathbf r_j\rangle = b^2\delta_{ij}$, so only the $N$ diagonal terms of the double sum survive:

$$
\langle R^2\rangle = \sum_{i,j}\langle\mathbf r_i\cdot\mathbf r_j\rangle = Nb^2
$$

**One component.** $R_x$ is a sum of $N$ independent terms, each with mean zero and variance $b^2/3$, since the three directions share $b^2$ equally. By the central limit theorem ([Appendix A1](../appendix_a/a1_gaussian.md)):

$$
P(R_x) = \Big(\frac{3}{2\pi Nb^2}\Big)^{1/2}\exp\Big(-\frac{3R_x^2}{2Nb^2}\Big)
$$

**Three components.** For large $N$ the components are independent, and $P(\mathbf R)$ is the product of three such factors.

**Real chains.** Fixed bond angles and hindered rotations correlate neighboring bonds. The correlations decay along the chain, and on longer scales the chain is again a random walk with $b$ replaced by an effective segment length, the Kuhn length. The exponent $\tfrac12$ does not depend on the chemistry.
:::

```{code-cell} python
:tags: [hide-input]
# fig: cd_ideal
rng = np.random.default_rng(0)

def freely_jointed(N, n_chains, rng):
    """positions[c, n-1] is the end of the first n bonds of chain c, for bond length b = 1."""
    u = rng.normal(size=(n_chains, N, 3))
    u /= np.linalg.norm(u, axis=2, keepdims=True)          # random unit vectors
    return np.cumsum(u, axis=1)

N_ideal = 100
pos = freely_jointed(N_ideal, 20_000, rng)
R2_ideal = (pos**2).sum(axis=2).mean(axis=0)               # <R^2> for chains of 1, 2, ..., N bonds

fig, (ax, bx, cx) = plt.subplots(1, 3, figsize=(12, 3.5), gridspec_kw={"wspace": 0.36})
for c, col in zip((0, 1, 2), (TEAL, ORANGE, PURPLE)):
    chain = np.vstack([np.zeros(3), pos[c]])
    ax.plot(chain[:, 0], chain[:, 1], lw=1.0, color=col)
    ax.plot(chain[-1, 0], chain[-1, 1], "o", ms=5, color=col)
ax.plot(0, 0, "o", color="black", ms=5)
ax.add_patch(plt.Circle((0, 0), np.sqrt(N_ideal), fill=False, ls="--", color=GRAY))
ax.text(0, np.sqrt(N_ideal) + 0.8, "$bN^{1/2}$", ha="center", color=GRAY, fontsize=11.5)
ax.set_xlim(-14, 14); ax.set_ylim(-14, 14); ax.set_aspect("equal")
ax.set_xlabel("$x/b$"); ax.set_ylabel("$y/b$")
n = np.arange(1, N_ideal + 1)
bx.loglog(n, n, color="black", lw=1.2)
bx.loglog(n[::3], R2_ideal[::3], "o", ms=3.5, color=TEAL)
bx.text(3, 30, "$Nb^2$", fontsize=12)
bx.set_xlabel("number of bonds, $N$"); bx.set_ylabel("mean square size, $\\langle R^2\\rangle/b^2$")
hist, edges = np.histogram(pos[:, -1, 0], bins=40, range=(-16, 16), density=True)
xc = 0.5 * (edges[1:] + edges[:-1])
keep = hist > 0
F = -np.log(hist[keep])
xx = np.linspace(-16, 16, 200)
cx.plot(xx, 3 * xx**2 / (2 * N_ideal), color="black", lw=1.2)
cx.plot(xc[keep], F - F.min(), "o", ms=4, color=TEAL)
cx.text(0, 3.3, "$\\dfrac{3R_x^2}{2Nb^2}$", ha="center", fontsize=12)
cx.set_xlabel("extension, $R_x/b$"); cx.set_ylabel("free energy, $F/k_BT$")
plt.show()
print("<R^2>/b^2 at N = 10, 30, 100: " + ", ".join(f"{R2_ideal[k]:.2f}" for k in (9, 29, 99)))
```

Fig. Freely jointed chains. Left: three chains of 100 bonds, projected on a plane, all starting at the black dot. Dashed circle: radius $bN^{1/2}$. Middle: the mean square end-to-end distance of 20 000 chains (dots) against $Nb^2$ (line). Right: minus the logarithm of the measured distribution of one component of $\mathbf R$ (dots) against a parabola (line).

- **Each chain is different, and the average is simple.** The dots in the middle panel lie on $Nb^2$.
- **The right panel is a free energy.** It is the subject of the next section.

### The entropic spring

All conformations of the ideal chain have the same energy. The free energy of a chain held at end-to-end vector $\mathbf R$ is therefore all entropy. The number of conformations with a given $\mathbf R$ is proportional to $P(\mathbf R)$, so $S(\mathbf R) = k_B\ln P(\mathbf R)$ up to a constant.

:::{important} **Entropic spring**

$$
F(\mathbf R) = -TS(\mathbf R) = \frac{3k_BT}{2Nb^2}\,R^2 + \text{const}
$$

- A flexible chain is a Hookean spring of stiffness $3k_BT/Nb^2$.
- **The stiffness is proportional to $T$.** A stretched rubber band pulls harder when heated.
- **The stiffness falls as $1/N$.** A longer chain is a softer spring.
- No bond is stretched and no energy is stored. Pulling the ends apart only reduces the number of conformations.
:::

$F(\mathbf R)$ is minus $k_BT$ times the logarithm of a probability: a rate function in the sense of [Appendix A6](../appendix_a/a6_large_deviations.md), here in its Gaussian form. It is the origin of rubber elasticity and the first term in every free energy of this lecture.

:::{note} **Example: a protein as a spring**

A disordered protein behaves as a chain of $N = 300$ segments of length $b = 0.8$ nm. What force holds its ends 20 nm apart at 300 K?

**Solution.** With $k_BT = 4.14$ pN nm, the stiffness is

$$
\frac{3k_BT}{Nb^2} = \frac{3\times 4.14}{300\times 0.64} = 0.065 \text{ pN/nm}
$$

and the force is $0.065\times 20 = 1.3$ pN. Molecular motors pull with a few piconewtons, so a single motor can stretch such a chain well beyond its resting size of $bN^{1/2} = 14$ nm.
:::

:::{tip} **Going further: pulling with a constant force**
:class: dropdown

**The ensemble.** Pull the ends apart with a force $f$ along $z$. Each bond gains the energy $-fb\cos\theta$, with $\theta$ its angle to the force. The bonds are independent, so the partition function is a product, $Z = z_1^N$.

**One bond.** Integrate over its directions, with $x = fb/k_BT$:

$$
z_1 = \int_0^{2\pi}d\varphi\int_{-1}^{1}d(\cos\theta)\,e^{x\cos\theta} = \frac{4\pi\sinh x}{x}
$$

**Mean extension.** Differentiate $\ln Z$ with respect to the force:

$$
\frac{\langle z\rangle}{Nb} = \frac{\partial\ln z_1}{\partial x} = \coth x - \frac1x
$$

This is the Langevin function, the same function that gives the magnetization of a classical paramagnet.

**Small force.** For $x \ll 1$, $\coth x - 1/x \approx x/3$:

$$
\langle z\rangle = \frac{Nb^2}{3k_BT}\,f
$$

the entropic spring again. For $x \gg 1$ the extension approaches the contour length $Nb$ as $1 - 1/x$: the Gaussian approximation fails when the chain runs out of conformations, and the spring stiffens.
:::

### Real chains: excluded volume

The ideal chain lets two segments sit at the same point. Real segments cannot. A walk that never visits a site twice is a **self-avoiding walk**. It is larger than a random walk, because the compact conformations in which the chain would cross itself are removed.

Flory estimated how much larger with a free energy of two terms for a chain swollen to size $R$ in $d$ dimensions.

- **Stretching** costs entropy: $F_{\rm el}/k_BT \sim R^2/Nb^2$.
- **Repulsion.** The concentration of segments inside the coil is $c \sim N/R^d$. Each segment meets another with probability $vc$, where $v$ is the **excluded volume** of a pair, and each overlap costs about $k_BT$: $F_{\rm rep}/k_BT \sim vN^2/R^d$.

:::{important} **Flory exponent**

$$
\frac{F(R)}{k_BT} \sim \frac{R^2}{Nb^2} + \frac{vN^2}{R^d} \qquad\Longrightarrow\qquad R \sim N^{\nu}, \quad \nu = \frac{3}{d + 2}
$$

- The first term favors a small coil and the second a large one. The minimum is the compromise.
- In three dimensions $\nu = \tfrac35$, against $\tfrac12$ for the ideal chain.
:::

:::{list-table}
:header-rows: 1
:widths: 20 30 50

* - dimension $d$
  - Flory, $3/(d + 2)$
  - accepted value
* - 1
  - 1
  - 1, exact: a chain on a line is a rod
* - 2
  - $3/4$
  - $3/4$, exact
* - 3
  - $3/5$
  - 0.588, from simulation and the renormalization group
* - 4
  - $1/2$
  - $1/2$: from four dimensions up the chain is ideal
:::

:::{tip} **Going further: minimizing Flory's free energy**
:class: dropdown

**Set the derivative to zero:**

$$
\frac{\partial}{\partial R}\Big[\frac{R^2}{Nb^2} + \frac{vN^2}{R^d}\Big] = \frac{2R}{Nb^2} - \frac{d\,vN^2}{R^{d+1}} = 0
$$

**Solve for $R$:**

$$
R^{d+2} = \frac{d}{2}\,vb^2N^3 \qquad\Longrightarrow\qquad R \sim (vb^2)^{1/(d+2)}\,N^{3/(d+2)}
$$

**Why it works so well.** Both terms are overestimated. Counting overlaps as $vc$ ignores the correlations between segments, and the elastic term ignores that a swollen chain is not Gaussian. The two errors nearly cancel.

**The exact treatment.** The self-avoiding walk is a critical system, with $1/N$ in the role of the distance from the critical point and $\nu$ the correlation-length exponent. This is the subject of [Appendix C2](02_RG.md).
:::

The exponent can be measured. The **pivot algorithm** is a Monte Carlo method made for this problem: pick a random site of the chain, apply a random rotation or reflection of the lattice to the part of the chain beyond it, and accept the new conformation if it does not overlap. One accepted pivot changes the whole shape of the chain, so few moves are needed.

```{code-cell} python
:tags: [hide-input]
# fig: cd_saw
N_saw = np.array([25, 50, 100, 200, 400])
R2_saw, R2_err, chains = [], [], {}
for N in N_saw:
    R2, Rg2, x, acc = pivot_mc(N, ops, 0.0, 30 * N + 100_000, seed=1)
    R2 = R2[3 * N:]                                                    # discard the first 30 N pivots
    R2_saw.append(R2.mean())
    R2_err.append(np.std([blk.mean() for blk in np.array_split(R2, 10)]) / np.sqrt(10))     # error from 10 blocks
    chains[N] = x
slope_fit, intercept_fit = np.polyfit(np.log(N_saw), np.log(R2_saw), 1)
nu_fit = slope_fit / 2

fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.9), gridspec_kw={"wspace": 0.3})
steps = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]])
walk = np.vstack([np.zeros(3, dtype=int), np.cumsum(steps[np.random.default_rng(4).integers(6, size=400)], axis=0)])
for conf, col, shift in ((walk, GRAY, -17), (chains[400], TEAL, 17)):
    conf = conf - conf.mean(axis=0)
    ax.plot(conf[:, 0] + shift, conf[:, 1], lw=0.9, color=col)
ax.text(-17, 24, "random walk", color=GRAY, ha="center", fontsize=11.5)
ax.text(17, 24, "self-avoiding walk", color=TEAL, ha="center", fontsize=11.5)
ax.set_xlim(-40, 42); ax.set_ylim(-28, 28); ax.set_aspect("equal"); ax.axis("off")
nn = np.array([20, 500])
bx.plot(nn, nn, color="black", lw=1.2)
bx.plot(nn, R2_saw[0] * (nn / N_saw[0])**1.2, "--", color=CARDINAL, lw=1.3)
bx.plot(nn, np.exp(intercept_fit) * nn**slope_fit, color=TEAL, lw=1.3)
bx.errorbar(N_saw, R2_saw, yerr=R2_err, fmt="o", ms=5, color=TEAL, capsize=3)
bx.text(150, 85, "ideal chain, $N$", fontsize=11.5); bx.text(22, 1100, "self-avoiding walk", color=TEAL, fontsize=11.5)
bx.text(22, 620, "Flory, $N^{6/5}$", color=CARDINAL, fontsize=11.5)
bx.set_xscale("log"); bx.set_yscale("log")
bx.set_xticks(N_saw, labels=[str(N) for N in N_saw]); bx.minorticks_off()
bx.set_xlabel("number of bonds, $N$"); bx.set_ylabel("mean square size, $\\langle R^2\\rangle/b^2$")
plt.show()
for N, r2, err in zip(N_saw, R2_saw, R2_err):
    print(f"N = {N:3d}   <R^2> = {r2:7.1f} +- {err:4.1f}")
print(f"fitted nu = {nu_fit:.3f}   Flory 0.600   accepted 0.588   ideal 0.500")
```

Fig. Left: a random walk and a self-avoiding walk of 400 steps on the cubic lattice, projected on a plane and drawn to the same scale. Right: the mean square end-to-end distance of self-avoiding walks from the pivot algorithm (dots with error bars) with a power-law fit (teal), Flory's $N^{6/5}$ (red dashed) and the ideal chain (black).

- **The fitted exponent lies between Flory's $\tfrac35$ and the accepted 0.588.** Chains of a few hundred bonds are still short enough for corrections to matter in the second decimal.
- **The swelling is not small.** At $N = 400$ the self-avoiding walk has more than three times the $\langle R^2\rangle$ of the random walk, and the ratio grows without bound as $N^{0.18}$.

### Solvent quality and the theta point

The excluded volume $v$ is not a bare molecular volume. Two segments in a solvent interact through an effective potential $u(r)$ that includes the solvent, and what enters the free energy is

$$
v(T) = \int\big[1 - e^{-u(r)/k_BT}\big]\,d^3r
$$

the same integral that gives the second virial coefficient of a gas. The hard core, where $u = \infty$, contributes a positive volume. An attractive well, where $u < 0$, contributes a negative one that grows on cooling.

:::{important} **Three regimes of one chain**

$$
R \sim \begin{cases} N^{0.588} & \text{good solvent, } v > 0 \\ N^{1/2} & \text{theta solvent, } v = 0 \\ N^{1/3} & \text{poor solvent, } v < 0 \end{cases}
$$

- **Good solvent:** segments prefer solvent to each other. The chain is a swollen coil.
- **Theta solvent:** attraction cancels the hard core at the **theta temperature** $T_\theta$. The chain is nearly ideal.
- **Poor solvent:** segments prefer each other. The chain collapses to a **globule** of uniform density, stopped by the repulsion among three segments.
:::

:::{tip} **Going further: the density of a globule**
:class: dropdown

**The free energy in a poor solvent.** The two-body term is now negative and pulls the chain inward. What stops the collapse is the three-body repulsion, with a coefficient $w > 0$:

$$
\frac{F(R)}{k_BT} \sim -\frac{|v|N^2}{R^3} + \frac{wN^3}{R^6}
$$

**Minimize:**

$$
\frac{3|v|N^2}{R^4} - \frac{6wN^3}{R^7} = 0 \qquad\Longrightarrow\qquad \frac{N}{R^3} = \frac{|v|}{2w}
$$

**Read the result.** The density of segments does not depend on $N$. It is set by the interactions alone, as the density of a liquid is. The size follows from the density, $R \sim (wN/|v|)^{1/3}$.

**The elastic term** $R^2/Nb^2 \sim N^{-1/3}$ is negligible against the other two, which are of order $N$.
:::

The simulation of the first figure contains all three. Each pair of segments on neighboring sites that are not bonded has the energy $-\varepsilon$, and the solvent is the empty sites. Raising $\varepsilon/k_BT$ is the same as cooling, or as making the solvent poorer.

```{code-cell} python
:tags: [hide-input]
# fig: cd_collapse
beps_grid = np.array([0.0, 0.1, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6])
N_collapse = (32, 64, 128)
Rg2 = {}
for N in N_collapse:
    Rg2[N] = np.array([pivot_mc(N, ops, be, 200_000, seed=2)[1][4000:].mean() for be in beps_grid])

fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.9), gridspec_kw={"wspace": 0.3})
for N, col in zip(N_collapse, (TEAL, ORANGE, CARDINAL)):
    ax.plot(beps_grid, Rg2[N] / N, "o-", color=col, lw=1.5, ms=4.5, label=f"$N = {N}$")
ax.axvspan(0.26, 0.32, color=GRAY, alpha=0.18)
ax.text(0.29, 0.455, "$\\theta$", ha="center", fontsize=13)
ax.text(0.09, 0.08, "good solvent", fontsize=11.5, ha="center"); ax.text(0.5, 0.30, "poor solvent", fontsize=11.5, ha="center")
ax.set_xlabel("attraction, $\\varepsilon/k_BT$"); ax.set_ylabel("$\\langle R_g^2\\rangle/Nb^2$"); ax.set_ylim(0, 0.5)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.2), ncol=3, frameon=False, columnspacing=1.0, handlelength=1.2, fontsize=11)
Ns = np.array(N_collapse)
for be, col, label, expo in ((0.0, TEAL, "good, $N^{1.18}$", 1.176), (0.3, PURPLE, "theta, $N^{1}$", 1.0), (0.6, CARDINAL, "poor, $N^{2/3}$", 2 / 3)):
    y = np.array([Rg2[N][list(beps_grid).index(be)] for N in N_collapse])
    bx.loglog(Ns, y, "o", color=col, ms=6)
    bx.loglog(Ns, y[0] * (Ns / Ns[0])**expo, color=col, lw=1.2)
    bx.text(143, y[-1], label, color=col, fontsize=11.5, va="center")
bx.set_xticks(Ns, labels=[str(N) for N in Ns]); bx.minorticks_off(); bx.set_xlim(27, 330)
bx.set_xlabel("number of bonds, $N$"); bx.set_ylabel("$\\langle R_g^2\\rangle/b^2$")
plt.show()
for N in N_collapse:
    print(f"N = {N:3d}  <Rg^2>/N = " + " ".join(f"{v:.3f}" for v in Rg2[N] / N))
```

Fig. The collapse of one chain. Left: $\langle R_g^2\rangle/N$ against the attraction for three chain lengths. Shaded: where the three curves cross. Right: $\langle R_g^2\rangle$ against $N$ at $\varepsilon/k_BT = 0$, 0.3 and 0.6 (dots), with lines of the slope expected in each regime drawn through the first point.

- **$\langle R_g^2\rangle/N$ sorts the regimes.** It grows with $N$ for a coil, does not depend on $N$ for an ideal chain and falls with $N$ for a globule. The curves cross where the chain is ideal: the theta point, near $\varepsilon = 0.3\,k_BT$ for these short chains.
- **The collapse sharpens with chain length.** For $N \to \infty$ it becomes a true phase transition at $T_\theta$.
- **The globules do not yet follow $N^{2/3}$.** A globule of 32 to 128 segments is mostly surface, and the smaller it is the looser it is. The coil and the ideal chain follow their lines.
- **The points at the largest attraction are the least accurate.** A pivot of a dense globule almost always produces an overlap and is rejected.

:::{note} **Example: one protein, three sizes**

A disordered protein has $N = 300$ segments of length $b = 0.6$ nm. Estimate its size in a good solvent, at the theta point and in a poor solvent, taking all prefactors as 1.

**Solution.**

$$
bN^{0.588} = 17 \text{ nm}, \qquad bN^{1/2} = 10 \text{ nm}, \qquad bN^{1/3} = 4.0 \text{ nm}
$$

The volume the chain spans changes by a factor of $(17/4)^3 \approx 80$ between the first and the last. The globule is close to the size of a folded protein of the same length. Scattering and single-molecule fluorescence measure such sizes, and the exponent tells which regime a sequence is in.
:::

### One chain and many chains

The interactions that collapse one chain are the interactions that separate a solution of many. The Flory-Huggins free energy of [Lecture 4.5](../4_ising/04_polymers.md) contains both.

:::{important} **The same free energy for one chain and for many**

$$
\frac{f(\phi)}{k_BT} = \frac{\phi}{N}\ln\phi + \Big(\frac12 - \chi\Big)\phi^2 + \frac{\phi^3}{6} + \dots
$$

- $\phi$: volume fraction of segments. $\chi$: the interaction parameter. Terms linear in $\phi$ are left out, since they do not affect coexistence.
- **The coefficient of $\phi^2$ is the excluded volume,** $v = v_0(1 - 2\chi)$, with $v_0$ the volume of a site.
- **The theta point is $\chi = \tfrac12$.** Below it the solvent is good, above it poor.
- **The critical point of long chains is the theta point:** $\chi_c = \tfrac12(1 + 1/\sqrt N)^2 \to \tfrac12$.
- **A globule has the density of the dense phase.** Both are fixed by zero osmotic pressure, $\phi f' - f = 0$.
:::

:::{tip} **Going further: why the globule and the dense phase have one density**
:class: dropdown

**Expand the Flory-Huggins free energy** for small $\phi$, with $(1 - \phi)\ln(1 - \phi) = -\phi + \phi^2/2 + \phi^3/6 + \dots$:

$$
\frac{f}{k_BT} = \frac{\phi}{N}\ln\phi + (\chi - 1)\phi + \Big(\frac12 - \chi\Big)\phi^2 + \frac{\phi^3}{6} + \dots
$$

The coefficient of $\phi^2$ is the two-body term, so $v = v_0(1 - 2\chi)$. The three-body term is positive.

**One chain.** Inside a globule the segments have a volume fraction $\phi$, and the chain has no translational entropy worth counting. Its free energy is $N$ times the free energy per segment, $f/\phi$. The globule chooses the $\phi$ that minimizes it:

$$
\frac{d}{d\phi}\Big(\frac{f}{\phi}\Big) = \frac{\phi f' - f}{\phi^2} = 0
$$

**Many chains.** In [Lecture 4.5](../4_ising/04_polymers.md), $\phi f' - f = \Pi v_0$ is the osmotic pressure. A dense phase of very long chains coexists with almost pure solvent, whose osmotic pressure is zero. Equal pressures give the same condition, $\phi f' - f = 0$.

**The number.** With the full free energy and $N \to \infty$ the condition reads

$$
\ln(1 - \phi) + \phi + \chi\phi^2 = 0
$$

Close to the theta point its solution is $\phi \approx 3(\chi - \tfrac12)$. At $\chi = 0.8$ it is $\phi = 0.53$: a globule, and a dense phase, that is half solvent.
:::

This is useful in practice. The size of one chain is far cheaper to measure, or to simulate, than a phase diagram. A sequence whose single chain is more compact than an ideal chain at some temperature is a sequence that separates readily at that temperature.

- **It is a correlation with known exceptions, not a law.** It holds best for sequences that resemble homopolymers, with the attractive groups spread evenly along the chain.
- **It fails when one chain cannot do what two can.** A chain with a strong net charge cannot neutralize itself, and stays expanded. Mixed with a partner of opposite charge it condenses.

### Biomolecular condensates

A cell is organized into compartments. Some, such as the nucleus and the mitochondria, are wrapped in membranes. Many others are not: the nucleolus, stress granules, P granules and dozens more are bodies about a micrometer across that concentrate particular proteins and RNA with no membrane around them. They are called **biomolecular condensates**.

Many of them behave as liquids. They are round, two of them fuse into one, they wet surfaces, and their molecules exchange with the surroundings within seconds to minutes. The simplest physical description is that of Lecture 4.5: the cytoplasm is a solution that is past its saturation concentration for a set of macromolecules, and the condensate is the coexisting dense phase. That description makes predictions that can be tested.

- **A saturation concentration.** Below $c_{\rm sat}$ the solution is uniform. Above it droplets appear.
- **Buffering.** In a solution of two components, adding protein above $c_{\rm sat}$ changes the volume of the dense phase and not the concentration of either phase. This is the lever rule.
- **Reversibility.** Droplets dissolve and form again when temperature, salt or pH carry the solution across the phase boundary.

The widget of Lecture 4.5 shows the first two. Read $\phi$ as the amount of a protein that a cell makes. The chains here have 30 segments, so that the dilute branch of the binodal, at $\phi = 0.036$, can be reached with the slider. For 300 segments it lies below $10^{-6}$.

```{anywidget} ../widgets/flory_huggins.mjs
{"N": 30, "chi": 0.75, "phi": 0.01}
```

- **Raise $\phi$ from zero.** Nothing happens until the dilute branch of the binodal is crossed: that composition is $c_{\rm sat}$.
- **Keep raising it.** The dilute phase stays at $c_{\rm sat}$ and the dense phase, at $\phi = 0.36$, grows. The condensate buffers the concentration outside it.
- **Lower $\chi$ at fixed $\phi$**, as a change of temperature or salt would. The droplets dissolve.

The second prediction needs care. A cell has thousands of components, and in a mixture of many components the compositions of the coexisting phases do depend on the overall composition. Dilute concentrations measured in cells are often not fixed. That does not contradict phase separation. It shows that more than one component matters.

### Stickers and spacers

The proteins that drive condensation are a recognizable class. Many contain long **intrinsically disordered regions** built from a few kinds of amino acids. Others are strings of folded binding domains joined by flexible linkers. RNA, a long flexible chain of charges, is a frequent partner. The polymer physics of Lecture 4.5 and of this lecture says why.

:::{important} **Why chains with many weak contacts condense**

$$
\chi_c = \frac12\Big(1 + \frac{1}{\sqrt N}\Big)^2, \qquad \phi_{\rm dilute} \approx \frac{\phi_{\rm dense}}{e}\,e^{-N\Delta}
$$

- $\Delta$: the free energy gained per segment in the dense phase, in units of $k_BT$. Both results are from [Lecture 4.5](../4_ising/04_polymers.md).
- **Connectivity lowers the entropy cost.** Interactions of a fraction of $k_BT$ per residue, far too weak to hold two small molecules together, are enough.
- **Valence acts in the exponent.** Adding binding modules to an engineered protein lowers the concentration needed for droplets, as this predicts.
- **Flexibility keeps the dense phase liquid.** A disordered chain reaches many partners, and each contact is weak and short-lived. Dense phases near the theta point are mostly solvent, and measured condensates are too.
:::

A homopolymer with one $\chi$ is a caricature of a protein. A more useful one, borrowed from the theory of associative polymers, divides the chain into two kinds of groups.

- **Stickers** attract each other: aromatic residues and arginine in many disordered regions, short binding motifs, whole folded domains in modular proteins, bases in RNA. They form reversible crosslinks.
- **Spacers** are the stretches between them. They do not bind. They set the solubility and the flexibility of the chain, and with it how easily stickers find each other.

In this language the valence is the number of stickers, and $\Delta$ is the strength of a sticker diluted over the length of the chain. The picture adds something Flory-Huggins lacks. Reversible crosslinks connect the chains of the dense phase into a network, so a condensate is a viscoelastic fluid and not a simple liquid. Whether it is runny or nearly solid depends on the lifetime of the crosslinks.

**Charge.** Many condensates are held together by charge. A solution of positive chains mixed with a solution of negative chains separates into a dense phase rich in both and a dilute phase. This is **complex coacervation**, and positively charged disordered proteins with RNA are a common pair in cells.

- **The driving force is largely the entropy of the small ions.** Each charged chain holds a cloud of counterions. When two opposite chains pair, they release their counterions into the solution. The chains lose entropy and the many small ions gain more.
- **Salt dissolves the condensate.** Added salt screens the attraction and reduces what is gained by releasing counterions. Sensitivity to salt is a standard test for condensation driven by charge.

### Temperature: two kinds of phase diagram

The parameter $\chi$ is a free energy of contact divided by $k_BT$, and a free energy has an energy part and an entropy part.

:::{important} **Temperature dependence of the interaction parameter**

$$
\chi(T) = \frac{\Delta h - T\Delta s}{k_BT} = A + \frac{B}{T}, \qquad B = \frac{\Delta h}{k_B}, \quad A = -\frac{\Delta s}{k_B}
$$

- $\Delta h$, $\Delta s$: the enthalpy and entropy of exchanging contacts, per segment.
- **$B > 0$:** $\chi$ grows on cooling. The solution separates **below** an upper critical solution temperature, UCST. Many disordered proteins rich in polar and aromatic residues do this.
- **$B < 0$ with $A > \chi_c$:** $\chi$ grows on heating. The solution separates **above** a lower critical solution temperature, LCST. The entropy comes from water released when hydrophobic groups meet. Elastin-like peptides are the classic case.
:::

```{code-cell} python
:tags: [hide-input]
# fig: cd_ucst_lcst
def slope(u, chi, N):
    """f'(phi) of Flory-Huggins, the exchange chemical potential, as a function of u = ln(phi)."""
    phi = np.exp(u)
    return (u + 1) / N - np.log1p(-phi) - 1 + chi * (1 - 2 * phi)

def intercept(u, chi, N):
    """f - phi f', minus the osmotic pressure, as a function of u = ln(phi)."""
    phi = np.exp(u)
    return np.log1p(-phi) + phi * (1 - 1 / N) + chi * phi**2

def critical_point(N):
    return 1 / (1 + np.sqrt(N)), 0.5 * (1 + 1 / np.sqrt(N))**2

def spinodal(chi, N):
    """The two roots of f'' = 1/(N phi) + 1/(1 - phi) - 2 chi = 0."""
    b = 2 * chi * N + 1 - N
    root = np.sqrt(b * b - 8 * chi * N)
    return (b - root) / (4 * chi * N), (b + root) / (4 * chi * N)

def binodal(chi, N):
    """Common tangent above the critical chi: returns ln(phi_dilute) and phi_dense (Lecture 4.5)."""
    s1, s2 = spinodal(chi, N)
    def partner(p2):                       # the dilute composition with the same slope as p2
        target = slope(np.log(p2), chi, N)
        low = N * (target + 1 - chi + np.log1p(-s1)) - 2
        g = lambda u: slope(u, chi, N) - target
        return brentq(g, low, np.log(s1), maxiter=500) if g(np.log(s1)) > 0 else np.log(s1)
    top = brentq(lambda p: slope(np.log(p), chi, N) - slope(np.log(s1), chi, N), s2, 1 - 1e-13)
    p2 = brentq(lambda p: intercept(np.log(p), chi, N) - intercept(partner(p), chi, N),
                s2 * (1 + 1e-12), top * (1 - 1e-12))
    return partner(p2), p2

N = 100
phi_c, chi_c = critical_point(N)
models = {"UCST": (0.20, 125.6, TEAL), "LCST": (1.20, -184.0, CARDINAL)}       # A, and B in kelvin, for illustration
T = np.linspace(262, 358, 200)
chi_grid = chi_c * (1 + np.geomspace(1e-4, 0.14, 70))
coex = np.array([binodal(chi, N) for chi in chi_grid])
spin = np.array([spinodal(chi, N) for chi in chi_grid])

fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), gridspec_kw={"wspace": 0.36})
ax = axes[0]
for name, (A, B, col) in models.items():
    ax.plot(T - 273.15, A + B / T, color=col)
ax.axhline(chi_c, color=GRAY, lw=1.2, ls="--")
ax.text(84, chi_c + 0.004, "$\\chi_c$", color=GRAY, fontsize=12, ha="right")
ax.text(8, 0.668, "$0.2 + 126/T$", color=TEAL, fontsize=11.5); ax.text(36, 0.52, "$1.2 - 184/T$", color=CARDINAL, fontsize=11.5)
ax.set_xlabel("temperature (°C)"); ax.set_ylabel("interaction parameter, $\\chi$"); ax.set_ylim(0.5, 0.7)
for ax, (name, (A, B, col)) in zip(axes[1:], models.items()):
    Tb = B / (chi_grid - A) - 273.15
    Tcrit = B / (chi_c - A) - 273.15
    ax.plot(np.r_[np.exp(coex[::-1, 0]), phi_c, coex[:, 1]], np.r_[Tb[::-1], Tcrit, Tb], color=col)
    ax.plot(np.r_[spin[::-1, 0], phi_c, spin[:, 1]], np.r_[Tb[::-1], Tcrit, Tb], "--", color=col, lw=1.2)
    ax.plot(phi_c, Tcrit, "o", color="black", ms=5)
    inside, outside = (Tcrit - 31, Tcrit + 14) if name == "UCST" else (Tcrit + 31, Tcrit - 14)
    ax.text(0.12, inside, "two\nphases", ha="center", va="center", fontsize=11.5)
    ax.text(0.33, outside, "one phase", ha="center", fontsize=11.5)
    ax.text(0.44, 74 if name == "UCST" else 0, name, ha="right", color=col, fontsize=12)
    ax.set_xlabel("volume fraction, $\\phi$"); ax.set_ylabel("temperature (°C)"); ax.set_xlim(0, 0.45); ax.set_ylim(-5, 80)
plt.show()
```

Fig. One Flory-Huggins binodal for $N = 100$, read through two functions $\chi(T)$. Left: the two functions and the critical value (dashed). Middle: $B > 0$, separation on cooling. Right: $B < 0$, separation on heating. Solid: binodal. Dashed: spinodal. Dot: critical point. The values of $A$ and $B$ are chosen for illustration, to put both critical temperatures near body temperature.

- **The two phase diagrams are mirror images of one curve.** What differs is the direction in which temperature moves $\chi$.
- **Real sequences have both contributions**, and some systems show both a UCST and an LCST.

:::{note} **Example: chain length and the critical temperature**

A protein solution has $\chi = 0.20 + 125.6\text{ K}/T$. Find the critical temperature for chains of $N = 100$ and of $N = 400$ segments.

**Solution.** The critical point is where $\chi(T_c) = \chi_c = \tfrac12(1 + 1/\sqrt N)^2$, so $T_c = B/(\chi_c - A)$.

$$
N = 100:\quad \chi_c = 0.605, \quad T_c = \frac{125.6}{0.405} = 310 \text{ K}
$$

$$
N = 400:\quad \chi_c = 0.551, \quad T_c = \frac{125.6}{0.351} = 358 \text{ K}
$$

Chains four times as long stay separated up to a temperature 48 K higher. For the LCST system of the figure the same change lowers $T_c$, from 309 K to 284 K: in both cases longer chains have the larger two-phase region.
:::

### How droplets grow: coarsening

Lecture 4.5 described how a mixture starts to separate: by spinodal decomposition where the uniform state is unstable, and by nucleation over a barrier $\Delta G^* = 16\pi\gamma^3/3\Delta g^2$ where it is metastable. Three consequences of that barrier matter for condensates.

- **A solution can stay supersaturated.** Just past $c_{\rm sat}$ the barrier is very high. The concentration at which droplets first appear is an upper bound on $c_{\rm sat}$.
- **Surfaces and seeds help.** A droplet that forms on a surface it wets needs less new interface. Cells can use this to decide where a condensate forms, for example at a site where RNA is being made.
- **Low surface tension means low barriers.** The interfacial tensions of condensates are orders of magnitude below that of water against air.

Once droplets exist and the solution outside them has fallen to nearly $c_{\rm sat}$, the amount of dense phase is fixed. The system can still lower its free energy by reducing the area of interface, which means fewer and larger droplets.

:::{important} **Coarsening**

$$
\langle R\rangle^3 = \tfrac49\,D\,\ell_c\,\phi_{\rm sat}\,t, \qquad \ell_c = \frac{2\gamma v_m}{k_BT}
$$

- $\gamma$: interfacial tension. $v_m$: volume of a molecule in the dense phase. $D$: diffusion coefficient in the dilute phase. $\phi_{\rm sat} = c_{\rm sat}v_m$. $\ell_c$: the capillary length.
- **Gibbs-Thomson relation:** $c_{\rm eq}(R) = c_{\rm sat}(1 + \ell_c/R)$. The solution in equilibrium with a small droplet is more concentrated than that with a large one.
- **Ostwald ripening:** material diffuses from small droplets to large ones. Small droplets dissolve.
- **Growth slows down steadily**, $\langle R\rangle \propto t^{1/3}$: ten times the size takes a thousand times as long. Droplets that diffuse, meet and fuse follow the same power law.
:::

:::{tip} **Going further: where the cube root comes from**
:class: dropdown

**Gibbs-Thomson.** A molecule in a droplet of radius $R$ has a chemical potential raised by the Laplace pressure $2\gamma/R$ times its volume, $\Delta\mu = 2\gamma v_m/R$. The dilute solution in equilibrium with it has $c_{\rm eq} = c_{\rm sat}\,e^{\Delta\mu/k_BT}$, and for $R \gg \ell_c$:

$$
c_{\rm eq}(R) = c_{\rm sat}\Big(1 + \frac{\ell_c}{R}\Big)
$$

**Growth by diffusion.** Far from the droplets the concentration is $\bar c$, which is in equilibrium with droplets of some radius $R_c$. The diffusive flux onto a sphere of radius $R$ is $4\pi RD\,[\bar c - c_{\rm eq}(R)]$, and each molecule adds the volume $v_m$:

$$
\frac{dR}{dt} = \frac{Dv_m}{R}\big[\bar c - c_{\rm eq}(R)\big] = \frac{D\,\ell_c\,\phi_{\rm sat}}{R}\Big(\frac{1}{R_c} - \frac1R\Big)
$$

**Read it.** Droplets larger than $R_c$ grow and smaller ones shrink. As the small ones vanish, $\bar c$ falls and $R_c$ rises with the mean.

**Scaling.** With one length in the problem, $R \sim R_c \sim \langle R\rangle$:

$$
\frac{d\langle R\rangle}{dt} \sim \frac{D\,\ell_c\,\phi_{\rm sat}}{\langle R\rangle^2} \qquad\Longrightarrow\qquad \langle R\rangle^3 \sim D\,\ell_c\,\phi_{\rm sat}\,t
$$

The factor $\tfrac49$ is the result of Lifshitz, Slyozov and Wagner, who solved for the whole distribution of sizes.
:::

In cells, coarsening is often slower than this or absent, with many droplets of similar size that persist. An elastic environment, slow fusion of viscoelastic droplets and chemical reactions that consume energy have all been proposed as reasons. It is an active area of research.

### A simulation: droplets in a lattice gas

To watch coarsening we need dynamics that conserve the number of molecules. Take the **lattice gas**, the Flory-Huggins lattice with $N = 1$ and without the mean-field approximation. Each site of a square lattice holds a particle or solvent, and neighboring particles attract with energy $-\varepsilon$.

- **Kawasaki dynamics:** a Monte Carlo move exchanges a particle with a neighboring empty site and is accepted by the Metropolis rule of [Lecture 4.3](../4_ising/02_MCMC.md). Particles diffuse, and their number never changes.
- **The model is the Ising model in other variables**, with $J = \varepsilon/4$. Its critical temperature is known exactly, $k_BT_c = \varepsilon/[2\ln(1 + \sqrt2)] = 0.567\,\varepsilon$.

```{code-cell} python
:tags: [hide-input]
# fig: cd_coarsening
from matplotlib.colors import ListedColormap
T_c = 0.5 / np.log(1 + np.sqrt(2))                     # exact critical temperature, in units of eps / k_B

@njit
def occupied_nn(n, i, j):
    Lx, Ly = n.shape
    return n[(i + 1) % Lx, j] + n[i - 1, j] + n[i, (j + 1) % Ly] + n[i, j - 1]

@njit
def kawasaki(n, T, n_sweeps, seed, local=True):
    """Exchange a particle with an empty site, Metropolis acceptance. local=True: nearest neighbors only."""
    np.random.seed(seed)
    Lx, Ly = n.shape
    for attempt in range(n_sweeps * Lx * Ly):
        i, j = np.random.randint(Lx), np.random.randint(Ly)
        if local:                                      # partner: a random nearest neighbor (diffusion)
            step = np.random.randint(4)
            i2 = (i + (step == 0) - (step == 1)) % Lx
            j2 = (j + (step == 2) - (step == 3)) % Ly
        else:                                          # partner: any site (same equilibrium, no diffusion)
            i2, j2 = np.random.randint(Lx), np.random.randint(Ly)
        if n[i, j] == n[i2, j2]:
            continue
        if n[i, j] == 0:                               # call (i, j) the particle and (i2, j2) the empty site
            i, j, i2, j2 = i2, j2, i, j
        adjacent = ((abs(i - i2) + abs(j - j2) == 1) or (i == i2 and abs(j - j2) == Ly - 1)
                    or (j == j2 and abs(i - i2) == Lx - 1))
        dE = occupied_nn(n, i, j) - (occupied_nn(n, i2, j2) - adjacent)       # bonds lost minus gained, in eps
        if dE <= 0 or np.random.random() < np.exp(-dE / T):
            n[i, j], n[i2, j2] = 0, 1
    return n

def interface_length(n):                               # number of particle-solvent neighbor pairs
    return np.sum(n != np.roll(n, 1, axis=0)) + np.sum(n != np.roll(n, 1, axis=1))

L, T_quench = 96, 0.75 * T_c
n = (np.random.default_rng(3).random((L, L)) < 0.25).astype(np.int64)        # uniform solution, 25% particles
times, frames, lengths, t = (0, 30, 300, 3000), [], [], 0
for t_next in times:
    kawasaki(n, T_quench, t_next - t, seed=10 + t_next)
    t = t_next
    frames.append(n.copy()); lengths.append(interface_length(n))

cmap = ListedColormap(["#e9ecef", TEAL])
fig, axes = plt.subplots(1, 4, figsize=(12, 3.2), gridspec_kw={"wspace": 0.06})
for ax, frame, t in zip(axes, frames, times):
    ax.imshow(frame.T, cmap=cmap, vmin=0, vmax=1, origin="lower", interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_xlabel(f"$t = {t}$ sweeps", labelpad=6); ax.xaxis.set_label_position("top")
    for side in ax.spines.values():
        side.set_visible(False)
plt.show()
for t, frame, ell in zip(times, frames, lengths):
    print(f"t = {t:4d} sweeps   particles: {frame.sum()}   interface length: {ell}")
```

Fig. A lattice gas of $96\times 96$ sites with 25% particles, started as a uniform solution and held at $T = 0.75\,T_c$, with dynamics that conserve the number of particles. Teal: particles. One sweep is one attempted exchange per site.

- **The number of particles is the same in every frame.** Only their arrangement changes.
- **Droplets appear quickly, and then the pattern coarsens.** Small droplets vanish while their neighbors grow, and droplets that touch merge. The length of interface falls throughout.
- **The run is too short and too small to test the $t^{1/3}$ law**, and we do not try. Simulations approach that exponent slowly.

### Coexistence: simulation, exact result and mean field

The same model tests Flory-Huggins theory against an exact result. Put a slab of dense phase in a box that is longer than it is wide, let it come to equilibrium with the dilute phase around it, and measure the density on both sides of the interface. For equilibrium averages the dynamics need not be physical, so particles are allowed to jump to any empty site, which is much faster than diffusion and samples the same Boltzmann distribution. Two predictions are available for the coexisting densities $\rho_\pm$.

- **Exact.** $\rho_\pm = \tfrac12(1 \pm m)$ with the spontaneous magnetization of the Ising plane, $m = [1 - \sinh^{-4}(\varepsilon/2k_BT)]^{1/8}$.
- **Mean field.** Flory-Huggins with $N = 1$ and $\chi = q\varepsilon/2k_BT = 2\varepsilon/k_BT$ on the square lattice. Its binodal solves $m = \tanh(m\,\varepsilon/k_BT)$, and its critical point $\chi_c = 2$ is at $k_BT_c = \varepsilon$.

```{code-cell} python
:tags: [hide-input]
# fig: cd_coexistence
def m_exact(T):                                        # Onsager-Yang spontaneous magnetization, T in eps / k_B
    s = np.sinh(1 / (2 * T))
    return (1 - s**-4.0)**0.125 if s > 1 else 0.0

def m_meanfield(T):                                    # nonzero solution of m = tanh(m / T), for T < 1
    return brentq(lambda m: np.tanh(m / T) - m, 1e-9, 1.0) if T < 1 else 0.0

def slab_coexistence(T, Lx=64, Ly=32, n_equil=1000, n_samples=800, seed=1):
    n = np.zeros((Lx, Ly), dtype=np.int64)
    n[Lx // 4: 3 * Lx // 4] = 1                        # dense slab in the middle, solvent on both sides
    kawasaki(n, T, n_equil, seed, local=False)
    angle = 2 * np.pi * np.arange(Lx) / Lx
    profile = np.zeros(Lx)
    for s in range(n_samples):
        kawasaki(n, T, 5, seed + 1 + s, local=False)
        p = n.mean(axis=1)                             # density profile across the slab
        center = np.angle(np.sum(p * np.exp(1j * angle))) / (2 * np.pi) * Lx
        profile += np.roll(p, int(round(Lx / 2 - center)))        # the slab wanders: recenter before averaging
    profile /= n_samples
    return profile, n, np.r_[profile[:6], profile[-6:]].mean(), profile[Lx // 2 - 6: Lx // 2 + 6].mean()

T_fractions = np.array([0.6, 0.7, 0.8, 0.9, 0.95])
slab = {f: slab_coexistence(f * T_c) for f in T_fractions}
f_show = 0.9
profile, n_final = slab[f_show][0], slab[f_show][1]

fig, (ax, bx, cx) = plt.subplots(1, 3, figsize=(12, 3.5), gridspec_kw={"wspace": 0.36})
ax.imshow(n_final.T, cmap=cmap, vmin=0, vmax=1, origin="lower", interpolation="nearest", aspect="equal")
ax.set_xticks([]); ax.set_yticks([]); ax.set_xlabel("one configuration, $T = 0.9\\,T_c$")
for side in ax.spines.values():
    side.set_visible(False)
me = m_exact(f_show * T_c)
for y in ((1 + me) / 2, (1 - me) / 2):
    bx.axhline(y, color="black", lw=1.1, ls="--")
for lo, hi in ((0, 5.5), (len(profile) - 6.5, len(profile) - 1), (len(profile) // 2 - 6.5, len(profile) // 2 + 5.5)):
    bx.axvspan(lo, hi, color=GRAY, alpha=0.15)
bx.plot(np.arange(len(profile)), profile, "o-", color=TEAL, ms=3, lw=1.2)
bx.text(32, 0.5, "exact", ha="center", fontsize=11.5)
bx.set_xlabel("position across the slab (sites)"); bx.set_ylabel("density, $\\rho$"); bx.set_ylim(-0.03, 1.03)
TT = np.linspace(0.15, T_c, 400)
mm = np.array([m_exact(t) for t in TT])
cx.plot(np.r_[(1 - mm) / 2, ((1 + mm) / 2)[::-1]], np.r_[TT, TT[::-1]], color="black", lw=1.4)
m_grid = np.linspace(1e-4, 0.999999, 400)
T_mf = m_grid / np.arctanh(m_grid)
cx.plot(np.r_[(1 - m_grid[::-1]) / 2, (1 + m_grid) / 2], np.r_[T_mf[::-1], T_mf], "--", color=CARDINAL, lw=1.4)
for f in T_fractions:
    cx.plot([slab[f][2], slab[f][3]], [f * T_c, f * T_c], "o", color=TEAL, ms=5)
cx.text(0.5, 0.86, "mean field", color=CARDINAL, ha="center", fontsize=11.5); cx.text(0.5, 0.42, "exact", ha="center", fontsize=11.5)
cx.set_xlabel("density, $\\rho$"); cx.set_ylabel("temperature, $k_BT/\\varepsilon$"); cx.set_xlim(0, 1); cx.set_ylim(0.15, 1.08)
plt.show()
print("T/T_c   simulation       exact            mean field")
for f in T_fractions:
    me, mf = m_exact(f * T_c), m_meanfield(f * T_c)
    print(f"{f:4.2f}    {slab[f][2]:.4f} {slab[f][3]:.4f}    {(1 - me) / 2:.4f} {(1 + me) / 2:.4f}"
          f"    {(1 - mf) / 2:.4f} {(1 + mf) / 2:.4f}")
```

Fig. Coexisting densities of the lattice gas on the square lattice. Left: one configuration of the slab at $0.9\,T_c$. Middle: the density profile averaged over 800 configurations (teal), with the exact densities (dashed). Shaded: where the two densities are measured. Right: the coexistence curve. Black: exact. Red dashed: mean field. Dots: simulation.

- **The simulation reproduces the exact curve** to within 0.005 in density up to $0.9\,T_c$ and to within 0.01 at $0.95\,T_c$, where the interface is broad and the box is small.
- **The mean-field critical temperature is too high**, $k_BT_c = \varepsilon$ against the exact $0.567\,\varepsilon$. Mean field ignores the fluctuations that break up the ordered phase.
- **The mean-field curve has the wrong shape near the top.** It is a parabola, $\rho_+ - \rho_- \propto (T_c - T)^{1/2}$. The exact curve is much flatter, with the exponent $\tfrac18$ of [Appendix C2](02_RG.md).

The printed table compares the three at the same absolute temperature, as one must when $\varepsilon$ is known.

### What the simple theories leave out

Flory-Huggins is the right first theory of polymer phase separation, and what it says about how $N$ and $\chi$ move the phase boundary holds up. Its limits are well understood.

- **The dilute phase is not uniform.** The theory spreads the segments evenly over the lattice. In a dilute solution they sit in separate coils or globules with empty solvent between them. The theory is at its worst on the dilute branch, which is the branch that sets $c_{\rm sat}$.
- **Sequence.** One number $\chi$ cannot tell apart two proteins with the same composition and different sequences. Gathering opposite charges into blocks, or clustering the stickers, changes both the size of the single chain and the phase boundary.
- **Many components.** With more than two components the dilute concentration of one depends on the amounts of the others, and adding a component such as RNA can first promote and then dissolve a condensate.
- **The dense phase.** The theory gives a density and nothing else. Whether the dense phase is a liquid, a gel or a glass, and whether it ages, are outside its scope.
- **Activity.** A living cell is not at equilibrium. Reactions that consume energy modify proteins and RNA all the time and can control the number, size and position of condensates.

**Where simulations take over.** The standard tool for the sequence problem is a coarse-grained simulation: each amino acid is one bead, neighboring beads are joined by springs, and beads interact through short-ranged potentials that depend on the two residue types, with screened electrostatics between the charged ones. A few hundred chains are placed in a slab, exactly as in the lattice-gas calculation above, and the two densities are read from the profile. The model is a fluid of chains, simulated with the [molecular dynamics](../5_fluids/04_MD.md) of Module 5.

### Summary

:::{list-table}
:header-rows: 1
:widths: 22 38 40

* - Idea
  - Formula
  - Meaning
* - Ideal chain
  - $\langle R^2\rangle = Nb^2$
  - A flexible chain is a random walk with a Gaussian end-to-end vector.
* - Entropic spring
  - $F = 3k_BTR^2/2Nb^2$
  - Stretching costs conformations. Stiffness grows with $T$ and falls with $N$.
* - Flory exponent
  - $\nu = 3/(d + 2)$
  - Excluded volume swells the chain: $R \sim N^{0.588}$ in three dimensions.
* - Solvent quality
  - $v = v_0(1 - 2\chi)$
  - Coil for $v > 0$, ideal at the theta point, globule for $v < 0$.
* - Chain and solution
  - $\phi f' - f = 0$
  - A globule has the density of the dense phase. Theta point and critical point meet at $\chi = \tfrac12$.
* - Temperature
  - $\chi = A + B/T$
  - $B > 0$: separation on cooling. $B < 0$: on heating.
* - Coarsening
  - $\langle R\rangle^3 = \tfrac49D\ell_c\phi_{\rm sat}t$
  - Small droplets dissolve, large ones grow, ever more slowly.
* - Mean field against exact
  - $k_BT_c = \varepsilon$ against $0.567\,\varepsilon$
  - Right shape, wrong numbers, wrong exponent near the critical point.
:::

For more, read de Gennes, *Scaling Concepts in Polymer Physics*, Rubinstein and Colby, *Polymer Physics*, and Brangwynne, Tompa and Pappu, *Polymer physics of intracellular phase transitions*, Nature Physics **11**, 899 (2015). The simulations that take over from here use the methods of Module 5, where particles move in continuous space.

### Problems

#### Problem 1: Pulling on a chain

A freely jointed chain of $N$ bonds of length $b$ is pulled at its ends with a constant force $f$.

1. Use the result $\langle z\rangle/Nb = \coth x - 1/x$, with $x = fb/k_BT$, to find the force that stretches the chain to half its contour length. Take $b = 0.8$ nm at 300 K.
2. What extension would the entropic spring predict at that force? Why is the true extension smaller?
3. Find the fluctuation $\langle z^2\rangle - \langle z\rangle^2$ at zero force from the same partition function.

:::{admonition} **Solution**
:class: dropdown solution

**Half extension.** Solve $\coth x - 1/x = 0.5$ numerically: $x = 1.80$. Then

$$
f = 1.80\,\frac{k_BT}{b} = 1.80\times\frac{4.14 \text{ pN nm}}{0.8 \text{ nm}} = 9.3 \text{ pN}
$$

**The Gaussian spring** predicts $\langle z\rangle/Nb = x/3 = 0.60$, more than the true 0.50. The Gaussian distribution allows extensions beyond the contour length. The real chain runs out of conformations as it straightens, so it resists more than Hooke's law says.

**Fluctuation.** A second derivative of $\ln Z$ with respect to the force gives the variance, as for any pair of conjugate variables:

$$
\langle z^2\rangle - \langle z\rangle^2 = Nb^2\,\frac{\partial^2\ln z_1}{\partial x^2} = Nb^2\Big(\frac{1}{x^2} - \frac{1}{\sinh^2x}\Big)
$$

As $x \to 0$ this tends to $Nb^2/3$, the variance of one component of $\mathbf R$ for the ideal chain. It equals $k_BT$ divided by the spring stiffness.
:::

#### Problem 2: Flory's argument in other settings

1. For $d > 4$ Flory's formula gives $\nu < \tfrac12$. Evaluate the repulsive term for an ideal chain and explain what really happens above four dimensions.
2. At the theta point $v = 0$ and the leading repulsion is the three-body term $wN^3/R^{2d}$. Find $\nu_\theta(d)$ from the Flory balance.
3. Show that $d = 3$ is the dimension in which the three-body term is marginal for an ideal chain.

:::{admonition} **Solution**
:class: dropdown solution

**Above four dimensions.** For an ideal chain $R = bN^{1/2}$, and the repulsive term is

$$
\frac{vN^2}{R^d} \sim v\,N^{2 - d/2}
$$

For $d > 4$ it vanishes as $N$ grows: a long random walk in more than four dimensions almost never meets itself. The repulsion does not swell the chain, and $\nu = \tfrac12$. The formula $3/(d + 2)$ assumed the repulsion matters and does not apply. $d = 4$ is the upper critical dimension of the chain, the same as for the Ising model in Appendix C2.

**Theta point.** Balance $R^2/Nb^2$ against $wN^3/R^{2d}$:

$$
R^{2d + 2} \sim N^4 \qquad\Longrightarrow\qquad \nu_\theta = \frac{2}{d + 1}
$$

In three dimensions $\nu_\theta = \tfrac12$.

**Marginal dimension.** For an ideal chain the three-body term is $wN^3/R^{2d} \sim wN^{3 - d}$. It grows with $N$ for $d < 3$, vanishes for $d > 3$ and does not depend on $N$ at $d = 3$. In three dimensions a chain at the theta point is ideal up to logarithmic corrections.
:::

#### Problem 3: The globule and the dense phase

For very long chains the density of the globule and of the dense phase solves $\ln(1 - \phi) + \phi + \chi\phi^2 = 0$.

1. Expand for small $\phi$ and show that $\phi \approx 3(\chi - \tfrac12)$ just past the theta point.
2. Compare with the exact solutions $\phi = 0.135$ at $\chi = 0.55$ and $\phi = 0.529$ at $\chi = 0.8$.
3. How does the size of a globule of $N$ segments depend on $\chi - \tfrac12$ close to the theta point?

:::{admonition} **Solution**
:class: dropdown solution

**Expansion.** With $\ln(1 - \phi) = -\phi - \phi^2/2 - \phi^3/3 - \dots$ the condition becomes

$$
\Big(\chi - \frac12\Big)\phi^2 - \frac{\phi^3}{3} = 0 \qquad\Longrightarrow\qquad \phi = 3\Big(\chi - \frac12\Big)
$$

**Comparison.** At $\chi = 0.55$ the estimate is 0.150 against 0.135, about 10% off. At $\chi = 0.8$ it is 0.90 against 0.529: the expansion has failed, because $\phi$ is no longer small. The estimate is good only near the theta point.

**Size.** The globule holds $N$ segments of volume $v_0$ at volume fraction $\phi$, so $R^3 \sim Nv_0/\phi$:

$$
R \sim \Big(\frac{Nv_0}{3(\chi - \frac12)}\Big)^{1/3}
$$

The globule shrinks as the solvent gets poorer, and its density, not its size, is what the interactions fix.
:::

#### Problem 4: Two kinds of critical temperature

An elastin-like peptide has $\chi = 1.20 - 184\text{ K}/T$.

1. Does its solution separate on heating or on cooling? Why?
2. Find the critical temperature for $N = 100$ and for $N = 400$.
3. A cell wants this peptide to condense when the temperature rises from 25 °C to 37 °C. Which of the two chain lengths does that?

:::{admonition} **Solution**
:class: dropdown solution

**Direction.** $B = -184$ K is negative, so $\chi$ rises with temperature. The solution separates on heating, above a lower critical solution temperature.

**Critical temperatures.** From $\chi(T_c) = \chi_c$, $T_c = B/(\chi_c - A)$:

$$
N = 100:\quad T_c = \frac{-184}{0.605 - 1.20} = 309 \text{ K}
$$

$$
N = 400:\quad T_c = \frac{-184}{0.551 - 1.20} = 284 \text{ K}
$$

**The switch.** Two phases exist only above $T_c$. For $N = 400$, $T_c = 11$ °C: a solution at the critical composition is already separated at 25 °C. For $N = 100$, $T_c = 36$ °C: uniform at 25 °C and separated at 37 °C. The shorter chain makes the switch. Away from the critical composition the transition temperature is higher still, so the concentration has to be chosen as well.
:::

#### Problem 5: How long does ripening take?

A condensate has interfacial tension $\gamma = 1\ \mu$N/m, molecules of volume $v_m = (5\text{ nm})^3$, a dilute phase with $\phi_{\rm sat} = 10^{-3}$ and $D = 10\ \mu\text{m}^2/\text{s}$, at 300 K.

1. Find the capillary length $\ell_c$.
2. How long does Ostwald ripening take to reach a mean radius of 100 nm? Of 1 $\mu$m?
3. What do the two times say about droplets in a cell?

:::{admonition} **Solution**
:class: dropdown solution

**Capillary length.**

$$
\ell_c = \frac{2\gamma v_m}{k_BT} = \frac{2\times 10^{-6}\times 1.25\times 10^{-25}}{4.14\times 10^{-21}} = 6.0\times 10^{-11} \text{ m}
$$

**Rate.**

$$
\tfrac49\,D\,\ell_c\,\phi_{\rm sat} = \tfrac49\times 10^{-11}\times 6.0\times 10^{-11}\times 10^{-3} = 2.7\times 10^{-25} \text{ m}^3/\text{s}
$$

**Times.** $t = \langle R\rangle^3$ divided by the rate:

$$
100 \text{ nm}:\quad \frac{10^{-21}}{2.7\times 10^{-25}} = 3.7\times 10^{3} \text{ s} \approx 1 \text{ hour}
$$

$$
1\ \mu\text{m}:\quad \frac{10^{-18}}{2.7\times 10^{-25}} = 3.7\times 10^{6} \text{ s} \approx 43 \text{ days}
$$

**In a cell.** Ripening makes droplets of 100 nm within an hour and needs weeks to reach a micrometer, longer than most cells live. Micrometer droplets seen in cells within minutes grew by another route, such as fusion or growth from a supersaturated solution. And many small droplets can persist for the life of the cell without any special mechanism to stabilize them. The low interfacial tension of condensates is the reason: it makes $\ell_c$ smaller than an atom.
:::

#### Problem 6: Nucleation barriers

Use the results of Lecture 4.5 in the form $R^*/a = 2g/\ln S$ and $\Delta G^*/k_BT = (16\pi/3)\,g^3/(\ln S)^2$, where $a = v_m^{1/3}$, $g = \gamma a^2/k_BT$ and $S = c/c_{\rm sat}$.

1. Show that $\Delta G^* = \tfrac12n^*\Delta\mu$, where $n^*$ is the number of molecules in the critical nucleus and $\Delta\mu = k_BT\ln S$.
2. For $g = 1.0$ compute $R^*/a$, $n^*$ and $\Delta G^*/k_BT$ at $S = 1.5$, 3 and 6. By what factor does the rate $\propto e^{-\Delta G^*/k_BT}$ change between $S = 3$ and $S = 6$?
3. Repeat for $g = 0.3$. Where does the critical nucleus hold fewer than ten molecules, and what does that say about the theory?
4. A droplet that forms on a flat surface with contact angle $\theta$ has its barrier reduced by the factor $(2 + \cos\theta)(1 - \cos\theta)^2/4$. Evaluate it at 30°, 90° and 150° and interpret the two limits.

#### Problem 7: The theta point of the lattice chain

The first figure used a single run for each solvent.

1. Run the pivot simulation of this page for $N = 64$, 128 and 256 on a fine grid of $\varepsilon/k_BT$ between 0.2 and 0.4, with error bars from blocks.
2. Locate the crossing of the curves $\langle R_g^2\rangle/N$ for each pair of lengths. Does it move with $N$? Compare with the value for long chains, near 0.27.
3. Plot the acceptance rate of the pivot move against $\varepsilon/k_BT$. Why does the algorithm fail for globules, and what move would you add?
4. Compare the crossing with the mean-field estimate $\chi = \tfrac12$, using $\chi = (q - 2)\varepsilon/2k_BT$ for a chain on the cubic lattice. Which way is mean field off, and why?

#### Problem 8: Project: coarsening, measured

Write a Kawasaki simulation of the lattice gas on the square lattice that measures a domain size $\ell(t)$ during a quench, for example from the inverse of the interface length per site.

1. Verify the simulation before trusting any growth law: the number of particles is conserved exactly, and with a slab as the initial condition the coexisting densities at $0.7\,T_c$ and $0.9\,T_c$ agree with the exact formula of this page within error bars.
2. Check that at $1.5\,T_c$ the energy per site is the same, within error bars, whether particles exchange with neighboring sites only or with any site.
3. Quench a system of at least $256^2$ sites at 50% particles to $0.6\,T_c$, average over several seeds and plot $\ell(t)$ on logarithmic axes. Report the effective exponent over your time window and say whether the data support $\tfrac13$.
4. Repeat at 10% particles, where the pattern is droplets and not a connected network, and compare.
