---
kernelspec:
  name: python3
  display_name: Python 3
---

# Polymers and Biomolecular Condensates

[Slides for this lecture](https://dpotoyan.github.io/Statmech4ChemBio/slides/4_ising/05_condensates.html)

:::{admonition} **What you will learn**

- A flexible polymer is a **random walk**: its size grows as $R \sim N^{1/2}$, its end-to-end vector is Gaussian, and stretching it costs entropy (the **entropic spring**).
- **Excluded volume** swells a real chain to $R \sim N^{\nu}$ with $\nu \approx 0.588$; **Flory's argument** gives $\nu = 3/(d+2)$. Solvent quality moves a chain from swollen coil through the **theta point** to a collapsed globule.
- **Flory–Huggins theory** for chains of length $N$: the mixing entropy of the polymer is divided by $N$, the critical point moves to $\phi_c = 1/(1+\sqrt{N})$, $\chi_c = \tfrac{1}{2}(1 + 1/\sqrt{N})^2$, and the dilute phase empties exponentially with $N$.
- **Biomolecular condensates** as phase separation of multivalent, flexible proteins and RNA: stickers and spacers, electrostatics, and temperature dependence (UCST and LCST).
- How droplets appear and grow: **nucleation**, **spinodal decomposition** and **coarsening**, and a simulation in which a dense phase coexists with a dilute one.
- What mean-field theory leaves out, and where simulations take over.

:::

## From magnets to polymers

The [mean-field lecture](03_MF.md) ended with the Flory–Huggins free energy of a binary mixture, the same mathematics as the mean-field Ising model with the composition $\phi$ in place of the magnetization. There, both components were small molecules that occupy one lattice site each. This lecture makes one of them a **polymer**, a chain of $N$ connected segments.

The change looks small and has large consequences. A chain of $N$ segments has only one centre of mass to place, so its translational entropy per segment is $N$ times smaller than that of $N$ free molecules, while its interactions with the solvent are just as numerous. Long chains therefore phase separate under interactions far too weak to demix small molecules. This is the physical reason that cells can build liquid compartments, called **biomolecular condensates**, out of proteins and RNA with weak, transient contacts.

We start with a single chain, because the same balance of entropy and interaction that decides the size of one chain decides the phase behaviour of many.

## A single chain

### The ideal chain is a random walk

Take the simplest model of a flexible polymer, the **freely jointed chain**: $N$ bonds of length $b$, each pointing in a random direction, independent of all the others. The vector from one end to the other is the sum of the bond vectors,

$$
\mathbf{R} = \sum_{i=1}^{N} \mathbf{r}_i , \qquad \langle \mathbf{r}_i \cdot \mathbf{r}_j \rangle = b^2\, \delta_{ij} .
$$

This is the random walk of the [first module](../1_stats/RandomWalk.md) with the step number playing the role of time. Its mean is zero, and its mean square is

$$
\langle R^2 \rangle = \sum_{i,j} \langle \mathbf{r}_i \cdot \mathbf{r}_j \rangle = N b^2 , \qquad R \equiv \sqrt{\langle R^2 \rangle} = b\, N^{1/2} .
$$

A chain of $10^4$ bonds has a contour length of $10^4\, b$ and a size of only $100\, b$. A polymer coil is mostly empty: the volume it spans grows as $N^{3/2}$, so the fraction of that volume filled by its own segments falls as $N^{-1/2}$.

Because $\mathbf{R}$ is a sum of many independent vectors, the central limit theorem gives its distribution. Each Cartesian component has variance $N b^2 / 3$, and

$$
P(\mathbf{R}) = \left( \frac{3}{2\pi N b^2} \right)^{3/2} \exp\!\left( -\frac{3 R^2}{2 N b^2} \right) .
$$

Real chains have fixed bond angles and hindered rotations, so neighbouring bonds are correlated. The correlations decay along the chain, and on scales longer than the decay length the chain is again a random walk, with $b$ replaced by an effective segment length (the Kuhn length). The exponent $1/2$ does not depend on these chemical details.

```{code-cell} python
import itertools
import numpy as np
import matplotlib.pyplot as plt
from numba import njit
from scipy.optimize import brentq, minimize_scalar

rng = np.random.default_rng(0)

def freely_jointed(N, n_chains, rng):
    """positions[c, n-1] is the end of the first n bonds of chain c (bond length b = 1)."""
    u = rng.normal(size=(n_chains, N, 3))
    u /= np.linalg.norm(u, axis=2, keepdims=True)          # random unit vectors
    return np.cumsum(u, axis=1)

N_ideal = 100
pos = freely_jointed(N_ideal, 20_000, rng)
R2_ideal = (pos**2).sum(axis=2).mean(axis=0)               # <R^2> for chains of 1, 2, ..., N bonds
R_end = np.linalg.norm(pos[:, -1], axis=1)                 # end-to-end distance at N = 100
print(f'<R^2> at N = 10, 30, 100:  {R2_ideal[9]:.2f}, {R2_ideal[29]:.2f}, {R2_ideal[99]:.2f}    (ideal chain: N b^2)')
```

```{code-cell} python
:tags: [hide-input]
# fig: cd_ideal
# Freely jointed chains: three conformations, <R^2> = N b^2, the Gaussian end-to-end distribution and the entropic spring
fig, axes = plt.subplots(1, 4, figsize=(15, 3.7))

ax = axes[0]
for c, col in zip((0, 1, 2), ('steelblue', 'darkorange', 'seagreen')):
    chain = np.vstack([np.zeros(3), pos[c]])
    ax.plot(chain[:, 0], chain[:, 1], lw=1.0, color=col)
    ax.plot(chain[-1, 0], chain[-1, 1], 'o', ms=5, color=col)
ax.plot(0, 0, 'ko', ms=5)
ax.add_patch(plt.Circle((0, 0), np.sqrt(N_ideal), fill=False, ls='--', color='gray'))
ax.text(0, np.sqrt(N_ideal) + 0.6, r'$b N^{1/2}$', ha='center', color='gray')
ax.set(xlim=(-14, 14), ylim=(-14, 14), xlabel='$x / b$', ylabel='$y / b$', title='three chains, $N = 100$')
ax.set_aspect('equal')

ax = axes[1]
n = np.arange(1, N_ideal + 1)
ax.loglog(n[::3], R2_ideal[::3], 'o', ms=3.5, color='steelblue', label='20 000 chains')
ax.loglog(n, n, 'k-', lw=1, label='$N b^2$')
ax.set(xlabel='number of bonds $N$', ylabel=r'$\langle R^2 \rangle / b^2$', title='size')
ax.legend(fontsize=9)

ax = axes[2]
r = np.linspace(0, 30, 300)
ax.hist(R_end, bins=50, density=True, color='steelblue', alpha=0.55, label='simulation')
ax.plot(r, 4 * np.pi * r**2 * (3 / (2 * np.pi * N_ideal))**1.5 * np.exp(-3 * r**2 / (2 * N_ideal)), 'k-', lw=1.6, label=r'$4\pi R^2 P(\mathbf{R})$')
ax.set(xlabel='end-to-end distance $R / b$', ylabel='probability density', title='Gaussian distribution')
ax.legend(fontsize=9)

ax = axes[3]
hist, edges = np.histogram(pos[:, -1, 0], bins=40, range=(-16, 16), density=True)
xc = 0.5 * (edges[1:] + edges[:-1])
ok = hist > 0
F = -np.log(hist[ok])
ax.plot(xc[ok], F - F.min(), 'o', ms=4, color='steelblue', label=r'$-\ln P(R_x)$')
xx = np.linspace(-16, 16, 200)
ax.plot(xx, 3 * xx**2 / (2 * N_ideal), 'k-', lw=1.6, label=r'$3 R_x^2 / 2 N b^2$')
ax.set(xlabel='extension $R_x / b$', ylabel='$F / k_B T$', title='entropic spring')
ax.legend(fontsize=9)

for ax in axes[1:]:
    ax.grid(True, ls=':', alpha=0.5)
fig.tight_layout()
plt.show()
```

### The entropic spring

All conformations of the ideal chain have the same energy, so the free energy of a chain held at end-to-end vector $\mathbf{R}$ is entirely entropic. The number of conformations with a given $\mathbf{R}$ is proportional to $P(\mathbf{R})$, hence $S(\mathbf{R}) = k_B \ln P(\mathbf{R}) + \text{const}$ and

:::{important} **Entropic spring**

$$
F(\mathbf{R}) = -T S(\mathbf{R}) = \frac{3 k_B T}{2 N b^2}\, R^2 + \text{const} .
$$

A flexible chain is a Hookean spring of stiffness $3 k_B T / N b^2$.
:::

The last panel of the figure checks it: minus the logarithm of the measured distribution of one component of $\mathbf{R}$ is the parabola. Two features are unlike an ordinary spring. The stiffness is proportional to $T$, so a stretched rubber band pulls harder when heated. And the stiffness falls as $1/N$: a longer chain is a softer spring. No bond is stretched and no energy is stored; pulling the ends apart only reduces the number of conformations available. This is the origin of rubber elasticity, and the first term in every free energy of this lecture.

### Real chains: excluded volume

The ideal chain lets two segments sit at the same point. Real segments cannot. A walk that never visits a site twice is a **self-avoiding walk**, and it is larger than a random walk because the compact conformations, where the chain would cross itself, are removed.

Flory estimated how much larger with a two-term free energy for a chain swollen to size $R$ in $d$ dimensions.

- **Stretching** costs entropy, as above: $F_{\rm el} / k_B T \sim R^2 / N b^2$.
- **Repulsion.** The segment concentration inside the coil is $c \sim N / R^d$. Each segment overlaps with others with probability $v c$, where $v$ is the **excluded volume** of a pair, and each overlap costs about $k_B T$. Summed over $N$ segments, $F_{\rm rep} / k_B T \sim v N^2 / R^d$.

$$
\frac{F(R)}{k_B T} \sim \frac{R^2}{N b^2} + \frac{v N^2}{R^d} .
$$

The first term favours a small coil and the second a large one. Setting $\partial F / \partial R = 0$ gives $R^{d+2} \sim v b^2 N^3$:

:::{important} **Flory exponent**

$$
R \sim N^{\nu}, \qquad \nu = \frac{3}{d + 2} .
$$
:::

| dimension $d$ | Flory $\nu = 3/(d+2)$ | accepted value |
|---|---|---|
| 1 | 1 | 1 (exact: a chain on a line is a rod) |
| 2 | 3/4 | 3/4 (exact) |
| 3 | 3/5 | 0.588 (simulation and renormalization group) |
| 4 | 1/2 | 1/2 (from four dimensions up the chain is ideal) |

The argument is right in one, two and four dimensions and off by 2% in three. It is better than it deserves to be: both terms are overestimated, because the mean-field counting of overlaps ignores the correlations between segments and the elastic term ignores the non-Gaussian statistics of a swollen chain, and the two errors nearly cancel. The exact treatment of the exponent uses the [renormalization group](04_RG.md). The self-avoiding walk is a critical system, with $1/N$ in the role of the distance from the critical point and $\nu$ the correlation-length exponent.

We can measure $\nu$ directly. The **pivot algorithm** is a Monte Carlo method made for this problem: pick a random site of the chain, apply a random symmetry operation of the lattice (a rotation or reflection) to the part of the chain beyond it, and accept the new conformation if it does not overlap. One accepted pivot changes the whole shape of the chain, so few moves are needed. The function below also carries an attractive energy $-\varepsilon$ for every pair of segments on neighbouring sites, switched off for now ($\beta\varepsilon = 0$) and used in the next section. The same move drives the [lattice protein folding tutorial](../labs/lab5/hp_lattice_folding.ipynb).

```{code-cell} python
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
def occupied_neighbours(occ, p, L):
    x, y, z = p[0] % L, p[1] % L, p[2] % L
    return (occ[(x + 1) % L, y, z] + occ[(x - 1) % L, y, z] + occ[x, (y + 1) % L, z]
            + occ[x, (y - 1) % L, z] + occ[x, y, (z + 1) % L] + occ[x, y, (z - 1) % L])

@njit
def pivot_mc(N, ops, beps, n_steps, seed):
    """Self-avoiding walk of N bonds on the cubic lattice, energy -eps per contact, beps = eps / kT."""
    np.random.seed(seed)
    L = N + 2                                        # lookup table of occupied sites; too large for the chain to meet its own image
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
                new[i, a] = x[k, a] + S[a, 0] * (x[i, 0] - x[k, 0]) + S[a, 1] * (x[i, 1] - x[k, 1]) + S[a, 2] * (x[i, 2] - x[k, 2])
            if occ[new[i, 0] % L, new[i, 1] % L, new[i, 2] % L] == 1:
                ok = False                           # the rotated tail would overlap the head: reject
                break
            n_new += occupied_neighbours(occ, new[i], L)      # head-tail contacts after and before;
            n_old += occupied_neighbours(occ, x[i], L)        # contacts inside the rigid tail do not change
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
N_saw = np.array([25, 50, 100, 200, 400])
R2_saw, R2_err, chains = [], [], {}
for N in N_saw:
    R2, Rg2, x, acc = pivot_mc(N, ops, 0.0, 30 * N + 100_000, seed=1)
    R2 = R2[3 * N:]                                                    # discard the first 30 N pivots
    R2_saw.append(R2.mean())
    R2_err.append(np.std([b.mean() for b in np.array_split(R2, 10)]) / np.sqrt(10))     # error from 10 blocks
    chains[N] = x
    print(f'N = {N:3d}   <R^2> = {R2_saw[-1]:7.1f} +- {R2_err[-1]:4.1f}   pivots accepted: {acc:.2f}')

slope_fit, intercept_fit = np.polyfit(np.log(N_saw), np.log(R2_saw), 1)
nu_fit = slope_fit / 2
print(f'fitted exponent nu = {nu_fit:.3f}     Flory: 0.600     accepted: 0.588     ideal chain: 0.500')
```

```{code-cell} python
:tags: [hide-input]
# fig: cd_saw
# A random walk and a self-avoiding walk of the same length, and the scaling of <R^2> with N for both
fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))

steps = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]])
walk = np.vstack([np.zeros(3, dtype=int), np.cumsum(steps[np.random.default_rng(4).integers(6, size=400)], axis=0)])
for ax, conf, title, col in ((axes[0], walk, 'random walk, $N = 400$', 'gray'), (axes[1], chains[400], 'self-avoiding walk, $N = 400$', 'steelblue')):
    conf = conf - conf.mean(axis=0)
    ax.plot(conf[:, 0], conf[:, 1], lw=0.9, color=col)
    ax.set(xlim=(-32, 32), ylim=(-32, 32), title=title, xlabel='$x / b$', ylabel='$y / b$')
    ax.set_aspect('equal')
    ax.grid(True, ls=':', alpha=0.5)

ax = axes[2]
nn = np.array([20, 500])
ax.errorbar(N_saw, R2_saw, yerr=R2_err, fmt='o', ms=6, color='steelblue', capsize=3, label='self-avoiding walk (pivot MC)')
ax.plot(nn, np.exp(intercept_fit) * nn**slope_fit, '-', color='steelblue', lw=1.4, label=rf'fit: $\nu = {nu_fit:.3f}$')
ax.plot(nn, R2_saw[0] * (nn / N_saw[0])**1.2, '--', color='crimson', lw=1.4, label=r'Flory: $N^{6/5}$')
ax.plot(nn, nn, 'k-', lw=1, label=r'ideal chain: $N b^2$')
ax.set(xscale='log', yscale='log', xlabel='number of bonds $N$', ylabel=r'$\langle R^2 \rangle / b^2$', title='swelling')
ax.set_xticks(N_saw, labels=[str(N) for N in N_saw])
ax.minorticks_off()
ax.legend(fontsize=9)
ax.grid(True, ls=':', alpha=0.5)
fig.tight_layout()
plt.show()
```

The fitted exponent sits between Flory's $3/5$ and the accepted $0.588$; chains of a few hundred bonds are still short enough for corrections to scaling to matter at the level of the second decimal. The difference from the ideal chain is not small. At $N = 400$ the self-avoiding walk has more than three times the $\langle R^2 \rangle$ of the random walk, and the ratio grows without bound as $N^{0.18}$.

### Solvent quality and the theta point

The excluded volume $v$ is not a bare molecular volume. Two segments in a solvent interact through an effective potential $u(r)$ that includes the solvent, and what enters the free energy is

$$
v(T) = \int \left[ 1 - e^{-u(r)/k_B T} \right] d^3 r ,
$$

the same integral that gives the second virial coefficient of a gas. The hard core, where $u = \infty$, contributes a positive volume. An attractive well, where $u < 0$, contributes a negative one that grows as the temperature falls. Three regimes follow.

- **Good solvent**, $v > 0$. Segments prefer solvent to each other. The chain is a swollen coil, $R \sim N^{0.588}$.
- **Theta solvent**, $v = 0$. Attraction cancels the hard core exactly at the **theta temperature** $T_\theta$. The chain is nearly ideal, $R \sim N^{1/2}$.
- **Poor solvent**, $v < 0$. Segments prefer each other. The two-body term now pulls the chain inward, and the collapse is stopped by three-body repulsion, $w N^3 / R^6$ with $w > 0$. Balancing the two gives a **globule** of uniform density $N / R^3 \sim |v| / w$ and size $R \sim N^{1/3}$.

The simulation shows all three. Give each pair of non-bonded segments on neighbouring lattice sites an energy $-\varepsilon$; the solvent is the empty sites. Raising $\beta\varepsilon = \varepsilon / k_B T$ is the same as cooling or as making the solvent poorer.

```{code-cell} python
beps_grid = np.array([0.0, 0.1, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6])
N_collapse = (32, 64, 128)
Rg2_over_N, snapshots = {}, {}
for N in N_collapse:
    row = []
    for be in beps_grid:
        R2, Rg2, x, acc = pivot_mc(N, ops, be, 200_000, seed=2)
        row.append(Rg2[4000:].mean() / N)                       # discard the first 40 000 pivots
        snapshots[(N, be)] = (x, acc)
    Rg2_over_N[N] = np.array(row)
    print(f'N = {N:3d}   <Rg^2>/N =', np.round(row, 3))
print('pivots accepted at N = 128:', '  '.join(f'{snapshots[(128, be)][1]:.3f}' for be in beps_grid))
```

```{code-cell} python
:tags: [hide-input]
# fig: cd_collapse
# Coil-globule transition of one chain: Rg^2 / N against the attraction for three chain lengths, with a coil and a globule
fig = plt.figure(figsize=(13.5, 4.2))
ax = fig.add_axes([0.06, 0.14, 0.42, 0.78])
for N, col in zip(N_collapse, ('steelblue', 'darkorange', 'crimson')):
    ax.plot(beps_grid, Rg2_over_N[N], 'o-', color=col, lw=1.6, ms=5, label=f'$N = {N}$')
ax.axvspan(0.26, 0.32, color='gray', alpha=0.18)
ax.text(0.29, 0.42, r'$\theta$', ha='center', fontsize=14)
ax.text(0.07, 0.07, 'good solvent\nswollen coil', fontsize=10, ha='center')
ax.text(0.52, 0.30, 'poor solvent\nglobule', fontsize=10, ha='center')
ax.set(xlabel=r'attraction $\beta\varepsilon = \varepsilon / k_B T$', ylabel=r'$\langle R_g^2 \rangle / N b^2$', ylim=(0, 0.47))
ax.legend(fontsize=10, loc='upper right')
ax.grid(True, ls=':', alpha=0.5)

for k, (be, title) in enumerate(((0.0, r'coil, $\beta\varepsilon = 0$'), (0.6, r'globule, $\beta\varepsilon = 0.6$'))):
    ax = fig.add_axes([0.54 + 0.23 * k, 0.14, 0.21, 0.78])
    conf = snapshots[(128, be)][0].astype(float)
    conf -= conf.mean(axis=0)
    ax.plot(conf[:, 0], conf[:, 1], '-', lw=1.2, color='steelblue')
    ax.scatter(conf[:, 0], conf[:, 1], s=14, c=np.arange(len(conf)), cmap='viridis', zorder=3)
    ax.set(xlim=(-16, 16), ylim=(-16, 16), xticks=[], yticks=[], title=title + ', $N = 128$')
    ax.set_aspect('equal')
plt.show()
```

The quantity $\langle R_g^2 \rangle / N$, with $R_g$ the radius of gyration, sorts the regimes. It grows with $N$ for a swollen coil ($N^{0.18}$), is independent of $N$ for an ideal chain, and falls with $N$ for a globule ($N^{-1/3}$). The three curves therefore cross where the chain is ideal, and the crossing locates the theta point: $\beta\varepsilon_\theta \approx 0.3$ for these short chains. For long chains on this lattice the literature value is close to 0.27. The points at the largest $\beta\varepsilon$ are the least accurate, because a pivot of a dense globule almost always produces an overlap (see the acceptance rates printed above).

Two things about this transition matter for the rest of the lecture.

- **It sharpens with chain length.** The curve for $N = 128$ drops faster than the one for $N = 32$. In the limit $N \to \infty$ the collapse becomes a true phase transition at $T_\theta$.
- **A globule is a droplet made of one chain.** It has a uniform density set by the interactions, $|v|/w$, and a surface. The collapse of one chain is phase separation in the smallest possible system, and the next section shows that the density of the globule and the density of the macroscopic dense phase are the same number.

A [tutorial of the simulation module](../labs/lab6/lj_ab_polymer.ipynb) repeats the experiment off-lattice, with a copolymer whose sequence decides how it collapses.

## Flory–Huggins theory for chains

### Free energy of mixing

Now fill a lattice of $M$ sites with many chains. Each chain occupies $N$ connected sites, the chains together fill a fraction $\phi$ of the lattice, and solvent molecules occupy the rest. This is the lattice of the [mean-field lecture](03_MF.md) with one change, and the free energy of mixing per site changes in one place:

:::{important} **Flory–Huggins free energy**

$$
\frac{f(\phi)}{k_B T} = \frac{\phi}{N} \ln \phi + (1 - \phi) \ln (1 - \phi) + \chi\, \phi (1 - \phi) .
$$
:::

- **Solvent entropy**, $(1 - \phi) \ln(1 - \phi)$: unchanged. There are $M(1 - \phi)$ solvent molecules, each free to be anywhere.
- **Polymer entropy**, $(\phi / N) \ln \phi$: divided by $N$. There are only $M \phi / N$ chains. Once the first segment of a chain is placed, the others must follow it; they contribute conformational entropy, which is the same in the mixture and in the pure polymer to this level of approximation and drops out of the free energy of mixing.
- **Interaction energy**, $\chi \phi (1 - \phi)$: unchanged. Contacts are counted by random mixing, exactly as before, with $\chi = q\, \Delta\epsilon / k_B T$ the cost of a segment–solvent contact in units of $k_B T$. A segment in a chain makes as many contacts as a free monomer (up to the two neighbours it is bonded to).

Expanding for small $\phi$ connects this formula to the single chain:

$$
\frac{f}{k_B T} \approx \frac{\phi}{N} \ln \phi + (\chi - 1)\, \phi + \left( \tfrac{1}{2} - \chi \right) \phi^2 + \tfrac{1}{6} \phi^3 + \dots
$$

The coefficient of $\phi^2$ is the two-body interaction, so the excluded volume of a lattice segment is $v = b^3 (1 - 2\chi)$, and the three-body term is positive. **The theta point is $\chi = 1/2$**: below it the solvent is good, above it poor.

```{code-cell} python
def f_fh(phi, chi, N):
    return phi / N * np.log(phi) + (1 - phi) * np.log1p(-phi) + chi * phi * (1 - phi)

def slope(u, chi, N):                    # f'(phi), written in u = ln(phi) so that phi = 1e-300 is no problem
    phi = np.exp(u)
    return (u + 1) / N - np.log1p(-phi) - 1 + chi * (1 - 2 * phi)

def intercept(u, chi, N):                # f - phi f': where the tangent at phi meets the axis phi = 0
    phi = np.exp(u)
    return np.log1p(-phi) + phi * (1 - 1 / N) + chi * phi**2

def critical_point(N):
    return 1 / (1 + np.sqrt(N)), 0.5 * (1 + 1 / np.sqrt(N))**2

def spinodal(chi, N):                    # the two roots of f'' = 1/(N phi) + 1/(1 - phi) - 2 chi = 0
    b = 2 * chi * N + 1 - N
    root = np.sqrt(b * b - 8 * chi * N)
    return (b - root) / (4 * chi * N), (b + root) / (4 * chi * N)

def binodal(chi, N):
    """Common tangent for chi above the critical value: returns ln(phi_dilute) and phi_dense."""
    s1, s2 = spinodal(chi, N)
    def partner(p2):                     # the composition on the dilute side with the same slope as p2
        target = slope(np.log(p2), chi, N)
        low = N * (target + 1 - chi + np.log1p(-s1)) - 2             # slope(low) < target, because phi < s1 there
        g = lambda u: slope(u, chi, N) - target
        return brentq(g, low, np.log(s1), maxiter=500) if g(np.log(s1)) > 0 else np.log(s1)
    top = brentq(lambda p: slope(np.log(p), chi, N) - slope(np.log(s1), chi, N), s2, 1 - 1e-13)
    p2 = brentq(lambda p: intercept(np.log(p), chi, N) - intercept(partner(p), chi, N), s2 * (1 + 1e-12), top * (1 - 1e-12))
    return partner(p2), p2

u1, p2 = binodal(0.8, 100)
print(f'N = 100, chi = 0.8:   phi_dilute = {np.exp(u1):.2e}   phi_dense = {p2:.4f}')
print(f'equal slopes:     {slope(u1, 0.8, 100):.8f}  {slope(np.log(p2), 0.8, 100):.8f}')
print(f'equal intercepts: {intercept(u1, 0.8, 100):.8f}  {intercept(np.log(p2), 0.8, 100):.8f}')
```

The function `binodal` is the common-tangent construction of the [mean-field lecture](03_MF.md) without the symmetry shortcut. Two phases coexist when the free energy curve has the same slope at both compositions (equal exchange chemical potential) and the same tangent intercept (equal osmotic pressure). The code solves the two equations by nested root finding, and it works in $\ln \phi$ on the dilute side because, as the output shows, the dilute phase can be very dilute indeed.

```{code-cell} python
:tags: [hide-input]
# fig: cd_fh_free_energy
# Flory-Huggins with chains: the mixing entropy shrinks with N, and the free energy becomes lopsided
fig, axes = plt.subplots(1, 3, figsize=(14, 4.0))
phi = np.linspace(1e-4, 1 - 1e-4, 800)

ax = axes[0]
for N, col in zip((1, 10, 100), ('steelblue', 'darkorange', 'crimson')):
    ax.plot(phi, -f_fh(phi, 0.0, N), color=col, lw=2, label=f'$N = {N}$')
    ax.plot(critical_point(N)[0], -f_fh(critical_point(N)[0], 0.0, N), 'o', color=col, ms=5)
ax.plot([], [], 'o', color='gray', ms=5, label=r'critical composition $\phi_c$')
ax.set(xlabel=r'polymer volume fraction $\phi$', ylabel=r'mixing entropy per site, $s / k_B$', title='entropy: less for longer chains')
ax.legend(fontsize=10)

ax = axes[1]
N = 100
for chi, col in zip((0.4, 0.605, 0.8), ('steelblue', 'gray', 'crimson')):
    ax.plot(phi, f_fh(phi, chi, N), color=col, lw=2, label=rf'$\chi = {chi}$')
u1, p2 = binodal(0.8, N)
tangent = lambda p: intercept(u1, 0.8, N) + slope(u1, 0.8, N) * p
ax.plot([0, 0.75], [tangent(0), tangent(0.75)], 'k--', lw=1.1)
ax.plot([np.exp(u1), p2], [f_fh(np.exp(u1), 0.8, N), f_fh(p2, 0.8, N)], 'ko', ms=5)
ax.set(xlabel=r'$\phi$', ylabel='$f / k_B T$', title='free energy, $N = 100$')
ax.legend(fontsize=10)

ax = axes[2]
ax.plot(phi, f_fh(phi, 0.8, N) - tangent(phi), color='crimson', lw=2)
ax.axhline(0, color='k', lw=0.8, ls='--')
s1, s2 = spinodal(0.8, N)
ax.axvspan(s1, s2, color='crimson', alpha=0.10)
ax.plot([np.exp(u1), p2], [0, 0], 'ko', ms=5)
ax.annotate(rf'dilute phase, $\phi = {np.exp(u1) * 1e5:.1f} \times 10^{{-5}}$', xy=(0, 0), xytext=(0.04, 0.0125), fontsize=9, arrowprops=dict(arrowstyle='->', lw=0.8))
ax.annotate(rf'dense phase, $\phi = {p2:.2f}$', xy=(p2, 0), xytext=(0.36, 0.0095), fontsize=9, arrowprops=dict(arrowstyle='->', lw=0.8))
ax.text(0.5 * (s1 + s2), 0.0035, 'unstable', ha='center', fontsize=9, color='crimson')
ax.set(xlabel=r'$\phi$', ylabel=r'$f - $ common tangent', title=r'$\chi = 0.8$ with the tilt removed', xlim=(0, 0.75), ylim=(-0.002, 0.018))
for ax in axes:
    ax.grid(True, ls=':', alpha=0.5)
fig.tight_layout()
plt.show()
```

The left panel is the reason for everything that follows. Per lattice site, a solution of chains with $N = 100$ gains far less entropy on mixing than a solution of monomers, and what remains comes almost entirely from the solvent. The maximum also moves: the curve is lopsided, and so is everything derived from it.

### The critical point

The mixture is unstable where the free energy curves downward, $f'' < 0$. The boundary $f'' = 0$ is the **spinodal**:

$$
\frac{f''(\phi)}{k_B T} = \frac{1}{N \phi} + \frac{1}{1 - \phi} - 2\chi = 0 \quad\Longrightarrow\quad \chi_s(\phi) = \frac{1}{2} \left[ \frac{1}{N \phi} + \frac{1}{1 - \phi} \right] .
$$

The critical point is the lowest point of this curve, the smallest $\chi$ at which an instability exists. Setting $d\chi_s / d\phi = 0$, which is the same as $f''' = 0$:

$$
-\frac{1}{N \phi^2} + \frac{1}{(1 - \phi)^2} = 0 \quad\Longrightarrow\quad \frac{1 - \phi_c}{\phi_c} = \sqrt{N} .
$$

Substituting $1/(N \phi_c) = (1 + \sqrt{N})/N$ and $1/(1 - \phi_c) = (1 + \sqrt{N})/\sqrt{N}$ back into $\chi_s$:

:::{important} **Critical point of a polymer solution**

$$
\phi_c = \frac{1}{1 + \sqrt{N}} , \qquad \chi_c = \frac{1}{2} \left( 1 + \frac{1}{\sqrt{N}} \right)^{2} .
$$
:::

For $N = 1$ this is the symmetric mixture, $\phi_c = 1/2$ and $\chi_c = 2$. As $N$ grows, two things happen.

- **$\chi_c \to 1/2$.** A long chain demixes as soon as the solvent is slightly worse than a theta solvent. The critical point of the solution approaches the theta point of the single chain: in the limit $N \to \infty$ the collapse of one chain and the phase separation of many are the same transition.
- **$\phi_c \to 0$ as $N^{-1/2}$.** The critical composition is nearly pure solvent, and the phase diagram is strongly asymmetric. For $N = 100$ the critical solution is 9% polymer.

The figure computes binodals and spinodals for four chain lengths and puts the formula on top. As a check that is independent of the algebra, the last panel finds the minimum of $\chi_s(\phi)$ numerically.

```{code-cell} python
N_list = (1, 10, 100, 1000)
curves = {}
for N in N_list:
    phi_c, chi_c = critical_point(N)
    chi_grid = chi_c * (1 + np.geomspace(2e-4, 3.2 / chi_c - 1, 90))
    coex = np.array([binodal(chi, N) for chi in chi_grid])
    spin = np.array([spinodal(chi, N) for chi in chi_grid])
    curves[N] = (chi_grid, coex[:, 0], coex[:, 1], spin[:, 0], spin[:, 1])

N_check = np.array([1, 3, 10, 30, 100, 300, 1000])
numeric = [minimize_scalar(lambda p: 0.5 * (1 / (N * p) + 1 / (1 - p)), bounds=(1e-6, 1 - 1e-6), method='bounded', options={'xatol': 1e-12}) for N in N_check]
for N, res in zip(N_check, numeric):
    print(f'N = {N:4d}   numerical minimum of the spinodal: phi_c = {res.x:.5f}, chi_c = {res.fun:.5f}    formula: {critical_point(N)[0]:.5f}, {critical_point(N)[1]:.5f}')
```

```{code-cell} python
:tags: [hide-input]
# fig: cd_binodals
# Phase diagrams of polymer solutions: binodals (solid) and spinodals (dashed) for four chain lengths, with the analytic critical points
fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4))
colors = dict(zip(N_list, ('steelblue', 'seagreen', 'darkorange', 'crimson')))

for ax, logx in ((axes[0], False), (axes[1], True)):
    for N in N_list:
        chi_grid, u1, p2, s1, s2 = curves[N]
        phi_c, chi_c = critical_point(N)
        ax.plot(np.r_[np.exp(u1[::-1]), phi_c, p2], np.r_[chi_grid[::-1], chi_c, chi_grid], '-', color=colors[N], lw=2, label=f'$N = {N}$')
        ax.plot(np.r_[s1[::-1], phi_c, s2], np.r_[chi_grid[::-1], chi_c, chi_grid], '--', color=colors[N], lw=1.1)
        ax.plot(phi_c, chi_c, 'o', color='k', ms=5, zorder=5)
    ax.axhline(0.5, color='gray', lw=0.8, ls=':')
    ax.set(xlabel=r'polymer volume fraction $\phi$', ylabel=r'$\chi$', ylim=(0.3, 3.0))
    ax.grid(True, ls=':', alpha=0.5)
axes[0].set(xlim=(0, 1), title='binodal (solid), spinodal (dashed)')
axes[0].text(0.5, 2.65, 'two phases', ha='center', fontsize=11)
axes[0].text(0.72, 0.36, r'one phase      $\theta$: $\chi = 1/2$', ha='center', fontsize=9, color='gray')
axes[0].legend(fontsize=9, loc='center right')
axes[1].set(xscale='log', xlim=(1e-12, 1.5), title='the same, on a logarithmic axis')

ax = axes[2]
NN = np.geomspace(1, 1000, 200)
ax.plot(NN, critical_point(NN)[1], '-', color='crimson', lw=1.6, label=r'$\chi_c = \frac{1}{2}(1 + N^{-1/2})^2$')
ax.plot(NN, critical_point(NN)[0], '-', color='steelblue', lw=1.6, label=r'$\phi_c = 1/(1 + N^{1/2})$')
ax.plot(N_check, [r.fun for r in numeric], 'o', color='crimson', ms=6, mfc='none', label='numerical minimum of $\\chi_s(\\phi)$')
ax.plot(N_check, [r.x for r in numeric], 's', color='steelblue', ms=6, mfc='none')
ax.axhline(0.5, color='gray', lw=0.8, ls=':')
ax.set(xscale='log', xlabel='chain length $N$', ylabel=r'$\phi_c$,  $\chi_c$', title='critical point', ylim=(0, 2.1))
ax.legend(fontsize=9)
ax.grid(True, ls=':', alpha=0.5)
fig.tight_layout()
plt.show()
```

Read the diagram as you would a temperature–composition diagram turned upside down: for ordinary interactions $\chi \propto 1/T$, so moving up is cooling. Inside the binodal a mixture splits into a dilute and a dense phase whose compositions are read off the two branches at the same $\chi$. Between the binodal and the spinodal the mixture is metastable; inside the spinodal it is unstable.

### The dilute phase empties exponentially

On a linear axis the left branch of the binodal for $N = 100$ and $N = 1000$ hugs the axis $\phi = 0$. The logarithmic axis shows how extreme this is, and the equal-slope condition explains it. For a long chain the dense phase coexists with almost pure solvent, so its composition $\phi_{\rm dense}$ follows from zero osmotic pressure, $\ln(1 - \phi) + \phi + \chi \phi^2 = 0$, which does not contain $N$ at all. Close to the theta point its solution is $\phi_{\rm dense} \approx 3(\chi - \tfrac{1}{2})$, the globule density $|v|/w$ of the single chain. Equating the slopes of $f$ in the two phases then gives the dilute branch:

:::{important} **Saturation concentration of long chains**

$$
\phi_{\rm dilute} \simeq \frac{\phi_{\rm dense}}{e}\; e^{-N\, \Delta} , \qquad \Delta = \ln(1 - \phi_{\rm dense}) + 2 \chi\, \phi_{\rm dense} > 0 .
$$

$\Delta$ is the free energy, in units of $k_B T$ **per segment**, gained when a chain moves from the dilute phase into the dense phase.
:::

A chain is transferred as one object. Its translational entropy, which favours the dilute phase, is that of one particle, $\ln \phi$. Its gain from the dense phase is $N$ times the gain of one segment. This is Boltzmann's factor with an energy proportional to $N$, and it makes the **saturation concentration** $c_{\rm sat}$, the concentration of the dilute phase, exponentially sensitive to chain length at fixed chemistry.

```{code-cell} python
chi_demo = 0.8
N_grid = np.array([25, 35, 50, 70, 100, 140, 200, 280, 400])
coex_N = np.array([binodal(chi_demo, N) for N in N_grid])                     # ln(phi_dilute), phi_dense

phi_inf = brentq(lambda p: np.log1p(-p) + p + chi_demo * p**2, 1e-6, 1 - 1e-9)        # dense phase for N -> infinity
Delta = np.log1p(-phi_inf) + 2 * chi_demo * phi_inf
print(f'chi = {chi_demo}:  phi_dense(N -> infinity) = {phi_inf:.4f},   gain per segment Delta = {Delta:.4f} kT')
for N, (u1, p2) in zip(N_grid, coex_N):
    print(f'N = {N:3d}   phi_dense = {p2:.4f}   ln(phi_dilute) = {u1:8.3f}   asymptote: {np.log(phi_inf) - 1 - N * Delta:8.3f}')
```

```{code-cell} python
:tags: [hide-input]
# fig: cd_csat
# Saturation concentration against chain length at fixed chi: exponential in N
fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.0))
ax.semilogy(N_grid, np.exp(coex_N[:, 0]), 'o', color='steelblue', ms=7, label='dilute phase (common tangent)')
NN = np.linspace(20, 410, 100)
ax.semilogy(NN, phi_inf / np.e * np.exp(-NN * Delta), 'k-', lw=1.3, label=r'$(\phi_{\rm dense}/e)\, e^{-N\Delta}$')
ax.semilogy(N_grid, coex_N[:, 1], 's', color='crimson', ms=6, label='dense phase')
ax.axhline(phi_inf, color='crimson', lw=1, ls='--')
ax.set(xlabel='chain length $N$', ylabel=r'volume fraction $\phi$', title=rf'coexisting phases at $\chi = {chi_demo}$', ylim=(1e-18, 3))
ax.legend(fontsize=9, loc='lower left')
ax.grid(True, ls=':', alpha=0.5)

for N, col in zip((10, 30, 100, 300), ('seagreen', 'darkorange', 'crimson', 'purple')):
    chi_c = critical_point(N)[1]
    chis = np.linspace(chi_c * 1.002, 1.5, 60)
    ax2.semilogy(chis, [np.exp(binodal(c, N)[0]) for c in chis], '-', color=col, lw=2, label=f'$N = {N}$')
ax2.set(xlabel=r'$\chi$', ylabel=r'saturation concentration $\phi_{\rm dilute}$', title='saturation concentration', ylim=(1e-12, 1))
ax2.legend(fontsize=9)
ax2.grid(True, ls=':', alpha=0.5)
fig.tight_layout()
plt.show()
```

At $\chi = 0.8$ each segment gains less than a tenth of $k_B T$ in the dense phase. For a monomer that is nothing: the critical value is $\chi_c = 2$ and the mixture stays uniform. For a chain of 100 segments the same interaction leaves less than two parts in $10^5$ of polymer in the dilute phase, and doubling the chain length lowers the saturation concentration by another factor of $10^4$. Weak interactions, many of them, on one connected object: this is the principle behind multivalency in the next section.

### Run it live

The widget draws the three views of the same state: the free energy with its common tangent, the phase diagram in the $(\phi, \chi)$ plane, and a test tube with the two phases in the proportions given by the lever rule. Start at $N = 100$, $\chi = 0.8$ and move $\phi$ across the diagram: the composition of the two phases does not change, only their volumes. Then press "N = 1" and watch the two-phase region retreat to $\chi > 2$. Find a state that is metastable, and ask what it would take for a droplet to appear there.

```{anywidget} ../widgets/flory_huggins.mjs
{"N": 100, "chi": 0.8, "phi": 0.1}
```

## Biomolecular condensates

### Liquid compartments without membranes

A cell is organized into compartments. Some, such as the nucleus and mitochondria, are wrapped in membranes. Many others are not: the nucleolus, stress granules, P granules and dozens more are micrometre-sized bodies that concentrate particular proteins and RNA with no membrane around them. They are called **biomolecular condensates**.

Many of them behave as liquids. They are round, two of them fuse into one and relax back to a sphere, they wet surfaces and drip, and their molecules exchange with the surroundings within seconds to minutes. The first clear demonstration came from P granules in the embryo of the worm *C. elegans*, which were seen to dissolve and condense as liquid droplets. The simplest physical description is the one of this lecture: the cytoplasm is a solution that is locally past its saturation concentration for a set of macromolecules, and the condensate is the coexisting dense phase.

Phase separation makes specific, testable predictions.

- There is a **saturation concentration** $c_{\rm sat}$. Below it the solution is uniform; above it droplets appear.
- In a two-component solution, adding more protein above $c_{\rm sat}$ changes the *volume* of the dense phase and not the concentrations of either phase. This is the lever rule, and it means that a condensate buffers the dilute concentration.
- Droplets respond to temperature, salt and pH as a phase boundary does: they dissolve and re-form reversibly when the boundary is crossed.

The second prediction needs care. The cell is a solution of thousands of components, and in a multicomponent mixture the compositions of the coexisting phases do depend on the overall composition. Measured dilute-phase concentrations in cells are often not fixed. This does not contradict phase separation; it shows that more than one component matters.

### Why these molecules: multivalency and flexibility

The proteins that drive condensation are a recognizable class. Many contain long **intrinsically disordered regions**, often of low sequence complexity, built from a few kinds of amino acids. Others are chains of folded binding domains joined by flexible linkers. RNA, a long flexible polyelectrolyte, is a frequent partner. The polymer physics of the previous section says why.

- **Connectivity lowers the entropy cost.** The mixing entropy of the polymer is divided by $N$, so $\chi_c$ falls from 2 for monomers to $\tfrac{1}{2}(1 + 1/\sqrt{N})^2$. Interactions of a fraction of $k_B T$ per residue, far too weak to hold two small molecules together, are enough.
- **Valence acts in the exponent.** The saturation concentration falls as $e^{-N\Delta}$. In experiments with engineered multivalent proteins, increasing the number of binding modules per molecule lowers the concentration needed for droplets, as this predicts.
- **Flexibility keeps the dense phase liquid.** A disordered chain can reach many partners without the geometric constraints of a folded surface, and each contact is weak and short-lived. The result is a dense phase that is held together and still flows, with a polymer volume fraction well below 1: Flory–Huggins dense phases near the theta point are mostly solvent, and measured condensates are too.

### Stickers and spacers

A homopolymer with one $\chi$ is a caricature of a protein. A more useful one, borrowed from the theory of associative polymers, divides the chain into **stickers** and **spacers**.

- **Stickers** are the groups that attract each other: aromatic residues (tyrosine, phenylalanine) and arginine in many disordered regions, short linear motifs, whole folded domains in modular proteins, or bases in RNA. Stickers form reversible physical crosslinks.
- **Spacers** are the stretches between them. They do not bind, and they set the solubility and the flexibility of the chain, and therefore how easily stickers find each other.

In this language the valence is the number of stickers and $\Delta$ is the sticker strength, diluted over the length of the chain. The picture also adds something Flory–Huggins lacks. Reversible crosslinks connect the chains of the dense phase into a network that spans the droplet, so a condensate is a viscoelastic network fluid and not a simple liquid. Its material properties, from runny to nearly solid, depend on the lifetime of the crosslinks.

### Electrostatics and complex coacervation

Many condensates are held together by charge. Mix a solution of polycations with a solution of polyanions and it separates into a dense phase rich in both polymers and a dilute phase: this is **complex coacervation**, known in colloid science long before it was found in cells. Positively charged disordered proteins and RNA are a common biological pair.

Two features distinguish it from the neutral case.

- **The driving force is largely the entropy of the small ions.** Each polyelectrolyte in solution holds a cloud of counterions near it. When two oppositely charged chains pair, they neutralize each other and release their counterions into the solution. The polymers lose entropy and the many small ions gain more.
- **Salt dissolves the condensate.** Added salt screens the attraction and reduces the entropy gained by releasing counterions, so coacervates dissolve at high ionic strength. Sensitivity to salt is a standard experimental test for electrostatically driven condensation.

The mean-field theory of this process adds an electrostatic free energy to the Flory–Huggins entropy; we will not derive it. The qualitative lesson is that the effective $\chi$ of a charged system depends on the salt concentration, the pH and the stoichiometry of the charges.

### Temperature: UCST and LCST

The parameter $\chi$ is a free energy of contact divided by $k_B T$, and a free energy has an enthalpic and an entropic part:

$$
\chi(T) = \frac{\Delta h - T \Delta s}{k_B T} = A + \frac{B}{T} , \qquad B = \frac{\Delta h}{k_B} , \quad A = -\frac{\Delta s}{k_B} .
$$

The sign of $B$ decides how the solution responds to temperature.

- **$B > 0$**: contacts between like segments lower the energy. $\chi$ grows on cooling, and the solution demixes **below** a critical temperature, an **upper critical solution temperature (UCST)**. This is the behaviour of simple mixtures and of many disordered proteins rich in polar and aromatic residues: droplets form in the cold and dissolve on warming.
- **$B < 0$ with $A > \chi_c$**: demixing is driven by entropy. $\chi$ grows on heating, and the solution demixes **above** a **lower critical solution temperature (LCST)**. The entropy comes from the solvent: water ordered around hydrophobic groups is released when the groups come together. Elastin-like polypeptides, rich in hydrophobic residues, are the classic example: they are soluble in the cold and condense on warming.

```{code-cell} python
:tags: [hide-input]
# fig: cd_ucst_lcst
# The same Flory-Huggins binodal mapped onto temperature with chi = A + B / T: UCST for B > 0, LCST for B < 0
N = 100
phi_c, chi_c = critical_point(N)
models = {'UCST': (0.20, 125.6, 'steelblue'), 'LCST': (1.20, -184.0, 'crimson')}       # illustrative A and B (in kelvin)
T = np.linspace(262, 358, 200)
chi_grid = chi_c * (1 + np.geomspace(1e-4, 0.14, 70))
coex = np.array([binodal(chi, N) for chi in chi_grid])
spin = np.array([spinodal(chi, N) for chi in chi_grid])

fig, axes = plt.subplots(1, 3, figsize=(14, 4.0))
ax = axes[0]
for name, (A, B, col) in models.items():
    ax.plot(T - 273.15, A + B / T, color=col, lw=2, label=rf'{name}: $\chi = {A:.1f} {"+" if B > 0 else "-"} {abs(B):.0f}/T$')
ax.axhline(chi_c, color='k', lw=1, ls='--')
ax.text(-9, chi_c + 0.004, rf'$\chi_c = {chi_c:.3f}$ for $N = 100$', fontsize=9)
ax.text(40, chi_c + 0.045, 'two phases possible', fontsize=9, ha='center')
ax.text(40, chi_c - 0.055, 'one phase', fontsize=9, ha='center')
ax.set(xlabel='temperature (°C)', ylabel=r'$\chi(T)$', title='two temperature dependences', ylim=(0.5, 0.7))
ax.legend(fontsize=9, loc='lower center')

for ax, (name, (A, B, col)) in zip(axes[1:], models.items()):
    Tb = B / (chi_grid - A) - 273.15
    Tc = B / (chi_c - A) - 273.15
    ax.plot(np.r_[np.exp(coex[::-1, 0]), phi_c, coex[:, 1]], np.r_[Tb[::-1], Tc, Tb], '-', color=col, lw=2, label='binodal')
    ax.plot(np.r_[spin[::-1, 0], phi_c, spin[:, 1]], np.r_[Tb[::-1], Tc, Tb], '--', color=col, lw=1.1, label='spinodal')
    ax.plot(phi_c, Tc, 'ko', ms=5)
    inside, outside = (Tc - 30, Tc + 14) if name == 'UCST' else (Tc + 30, Tc - 14)
    ax.text(0.13, inside, 'two phases', ha='center', fontsize=10, bbox=dict(fc='white', ec='none', alpha=0.8, pad=1.5))
    ax.text(0.33, outside, 'one phase', ha='center', fontsize=10)
    ax.set(xlabel=r'polymer volume fraction $\phi$', ylabel='temperature (°C)', xlim=(0, 0.45), ylim=(-5, 80),
           title=f'{name}: demixes on {"cooling" if name == "UCST" else "heating"}')
    ax.legend(fontsize=9, loc='upper right' if name == 'UCST' else 'lower right')
for ax in axes:
    ax.grid(True, ls=':', alpha=0.5)
fig.tight_layout()
plt.show()
```

The two phase diagrams are one binodal, the Flory–Huggins curve for $N = 100$, read through two different functions $\chi(T)$. The numbers $A$ and $B$ here are chosen for illustration, to put both critical temperatures near body temperature. Real sequences can have both kinds of contributions, and some systems show both a UCST and an LCST.

### One chain and many chains

The interactions that make chains condense are the interactions that make a single chain compact. Flory–Huggins makes the link exact for long homopolymers: the theta point of one chain and the critical point of the solution are both at $\chi = 1/2$, and the density of the globule equals the density of the dense phase. A sequence whose isolated chain is more compact than an ideal chain, at a given temperature, is therefore a sequence that phase separates readily at that temperature, and the temperature at which the single chain passes through its theta point tracks the critical temperature of the solution.

This is useful in practice, because the size of one chain is far cheaper to measure, by scattering or single-molecule fluorescence, or to simulate, than a phase diagram. It is a correlation with known exceptions and not a law. It holds best for sequences that resemble homopolymers, with stickers spread evenly along the chain. It can fail when the interactions that compact one chain differ from those available between chains, for example in a sequence with a strong net charge, where a single chain cannot neutralize itself and a mixture with a partner of opposite charge can.

## How droplets form and grow

Thermodynamics says which phases coexist at equilibrium. It does not say how a uniform solution gets there, and the route depends on where the solution sits in the phase diagram.

### Two routes: spinodal decomposition and nucleation

- **Inside the spinodal** the uniform state is unstable, $f'' < 0$. Any small ripple in concentration lowers the free energy and grows, everywhere at once. This is **spinodal decomposition**, and the [Cahn–Hilliard equation of the mean-field lecture](03_MF.md) describes it: uphill diffusion, a fastest-growing wavelength, and an interconnected pattern that coarsens.
- **Between the binodal and the spinodal** the uniform state is metastable, $f'' > 0$. Small ripples decay. Only a large enough fluctuation, a droplet of the dense phase bigger than a critical size, can grow. This is **nucleation**, and it is a rare event. The [nucleation tutorial](../labs/lab5/nucleation.ipynb) watches it happen in the Ising model.

For long chains the dilute branch of the binodal lies many decades in concentration below the spinodal (look again at the logarithmic panel of the phase diagrams). A dilute solution brought just past $c_{\rm sat}$ is therefore metastable, and it has to nucleate.

### Classical nucleation theory

Consider a spherical droplet of the dense phase, of radius $R$, in a supersaturated solution. Two terms compete.

- **Bulk.** Each molecule that joins the droplet lowers the free energy by the supersaturation $\Delta\mu = k_B T \ln S$, where $S = c / c_{\rm sat}$. With $v_m$ the volume per molecule in the dense phase, the gain per unit volume is $\Delta g = \Delta\mu / v_m$.
- **Surface.** The interface between the phases costs $\gamma$ per unit area.

$$
\Delta G(R) = 4\pi R^2\, \gamma - \frac{4\pi}{3} R^3\, \Delta g .
$$

The surface term wins for small droplets and the bulk term for large ones. The maximum is at

:::{important} **Critical nucleus and nucleation barrier**

$$
R^* = \frac{2\gamma}{\Delta g} , \qquad \Delta G^* = \frac{16\pi}{3} \frac{\gamma^3}{\Delta g^2} , \qquad \text{rate} \propto e^{-\Delta G^* / k_B T} .
$$
:::

Droplets smaller than $R^*$ shrink, and larger ones grow. In units of the molecular size $a = v_m^{1/3}$, with the dimensionless surface tension $g = \gamma a^2 / k_B T$ (the surface free energy of one molecular area), the results read $R^*/a = 2g / \ln S$ and $\Delta G^* / k_B T = (16\pi/3)\, g^3 / (\ln S)^2$.

```{code-cell} python
:tags: [hide-input]
# fig: cd_nucleation
# Classical nucleation theory: free energy of a droplet against its radius, and the barrier against supersaturation
def dG(R, g, S):                       # in kT, R in units of the molecular size a
    return 4 * np.pi * R**2 * g - 4 * np.pi / 3 * R**3 * np.log(S)

fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12, 4.1))
R = np.linspace(0, 6, 3000)
g = 1.0
for S, col in zip((2, 3, 5), ('steelblue', 'darkorange', 'crimson')):
    ax.plot(R, dG(R, g, S), color=col, lw=2, label=f'$S = {S}$')
    i = np.argmax(dG(R, g, S))                                                       # numerical maximum
    ax.plot(2 * g / np.log(S), 16 * np.pi / 3 * g**3 / np.log(S)**2, 'ko', ms=6, mfc='none', zorder=5)   # formula
    ax.plot(R[i], dG(R[i], g, S), '.', color=col, ms=7, zorder=6)
    print(f'S = {S}:  maximum of the curve at R = {R[i]:.3f} a, {dG(R[i], g, S):6.2f} kT     formula: R* = {2 * g / np.log(S):.3f} a, {16 * np.pi / 3 * g**3 / np.log(S)**2:6.2f} kT')
ax.plot(R, 4 * np.pi * R**2 * g, 'k:', lw=1)
ax.text(0.72, 17, 'surface term', fontsize=9, rotation=58)
ax.axhline(0, color='k', lw=0.6)
ax.set(xlabel='droplet radius $R / a$', ylabel=r'$\Delta G / k_B T$', ylim=(-20, 60), xlim=(0, 6),
       title=r'droplet free energy, $\gamma a^2 = k_B T$  (circles: $R^*$, $\Delta G^*$)')
ax.legend(fontsize=10, loc='lower left')

SS = np.linspace(1.15, 10, 300)
for g, col in zip((0.3, 0.6, 1.0, 1.5), ('seagreen', 'steelblue', 'darkorange', 'crimson')):
    ax2.semilogy(SS, 16 * np.pi / 3 * g**3 / np.log(SS)**2, color=col, lw=2, label=rf'$\gamma a^2 / k_B T = {g}$')
ax2.axhspan(1e-2, 20, color='gray', alpha=0.12)
ax2.text(9.8, 0.02, 'crossed readily', fontsize=9, ha='right')
ax2.set(xlabel=r'supersaturation $S = c / c_{\rm sat}$', ylabel=r'barrier $\Delta G^* / k_B T$', ylim=(1e-2, 1e4), title='nucleation barrier')
ax2.legend(fontsize=9)
for a in (ax, ax2):
    a.grid(True, ls=':', alpha=0.5)
fig.tight_layout()
plt.show()
```

The barrier diverges at the binodal, $S \to 1$, and it depends on the cube of the surface tension. Three consequences are worth remembering.

- **A solution can stay supersaturated.** Just past $c_{\rm sat}$ the barrier is enormous, and no droplets form on any reasonable time scale. The measured onset of condensation is therefore an upper bound on $c_{\rm sat}$.
- **Surfaces and seeds help.** A droplet that forms on a surface it wets needs less new interface, so the barrier is lower (heterogeneous nucleation). Cells can use this to decide *where* a condensate forms, for example at a site where RNA is being made.
- **Low surface tension means low barriers.** The interfacial tensions measured for condensates are orders of magnitude below that of water against air. With $\gamma a^2$ below $k_B T$ the barrier is a few $k_B T$ already at modest supersaturation. The capillary picture is also at its limit there: when the critical nucleus contains only a few molecules, a sharp interface with a bulk interior is a rough description.

How a barrier of height $\Delta G^*$ turns into a rate is the subject of a later lecture on [reaction rates](../6_kinetics/03_rates.md).

### Coarsening

Once droplets exist and the solution outside them has dropped to nearly $c_{\rm sat}$, the amount of dense phase is fixed. The system can still lower its free energy by reducing the total area of interface, which means fewer, larger droplets. Two mechanisms do this.

- **Ostwald ripening.** The concentration in equilibrium with a droplet depends on its curvature (the Gibbs–Thomson relation): $c_{\rm eq}(R) = c_{\rm sat}\, e^{2\gamma v_m / R k_B T}$. The solution next to a small droplet is more concentrated than next to a large one, so material diffuses from small droplets to large ones. Small droplets evaporate and large ones grow.
- **Coalescence.** Droplets diffuse, meet and fuse.

For both mechanisms in a simple liquid, theory gives the same growth law for the mean droplet radius at late times, $\langle R \rangle \propto t^{1/3}$. Growth slows down steadily: every tenfold increase in size takes a thousand times longer. In cells, coarsening is often slower still or absent, with many droplets of similar size persisting. An elastic environment, slow fusion of viscoelastic droplets and chemical reactions that consume energy have all been proposed as reasons. This is an active research area.

### A simulation: droplets in a lattice gas

To watch this, we need dynamics that conserve the number of molecules. Take the **lattice gas**, the Flory–Huggins lattice with $N = 1$ and without the mean-field approximation: each site of a square lattice holds a particle or solvent, and neighbouring particles attract with energy $-\varepsilon$. A Monte Carlo move exchanges a particle with a neighbouring empty site and is accepted by the Metropolis rule (**Kawasaki dynamics**). Particles diffuse, and their number never changes. The model is the [Ising model](02_MCMC.md) in other variables, with $J = \varepsilon / 4$, so its critical temperature is known exactly, $k_B T_c = \varepsilon / [2 \ln(1 + \sqrt{2})] = 0.567\, \varepsilon$.

```{code-cell} python
T_c = 0.5 / np.log(1 + np.sqrt(2))                     # exact critical temperature, in units of eps / k_B

@njit
def occupied_nn(n, i, j):
    Lx, Ly = n.shape
    return n[(i + 1) % Lx, j] + n[i - 1, j] + n[i, (j + 1) % Ly] + n[i, j - 1]

@njit
def kawasaki(n, T, n_sweeps, seed, local=True):
    """Exchange a particle with an empty site, Metropolis acceptance. local=True: nearest neighbours only (diffusion)."""
    np.random.seed(seed)
    Lx, Ly = n.shape
    for attempt in range(n_sweeps * Lx * Ly):
        i, j = np.random.randint(Lx), np.random.randint(Ly)
        if local:                                      # partner: a random nearest neighbour
            step = np.random.randint(4)
            i2 = (i + (step == 0) - (step == 1)) % Lx
            j2 = (j + (step == 2) - (step == 3)) % Ly
        else:                                          # partner: any site (same equilibrium, no diffusion)
            i2, j2 = np.random.randint(Lx), np.random.randint(Ly)
        if n[i, j] == n[i2, j2]:
            continue
        if n[i, j] == 0:                               # call (i, j) the particle and (i2, j2) the empty site
            i, j, i2, j2 = i2, j2, i, j
        adjacent = (abs(i - i2) + abs(j - j2) == 1) or (i == i2 and abs(j - j2) == Ly - 1) or (j == j2 and abs(i - i2) == Lx - 1)
        dE = occupied_nn(n, i, j) - (occupied_nn(n, i2, j2) - adjacent)       # bonds lost minus bonds gained, units of eps
        if dE <= 0 or np.random.random() < np.exp(-dE / T):
            n[i, j], n[i2, j2] = 0, 1
    return n

def interface_length(n):                               # number of particle-solvent neighbour pairs
    return np.sum(n != np.roll(n, 1, axis=0)) + np.sum(n != np.roll(n, 1, axis=1))

L, T_quench = 96, 0.75 * T_c
n = (np.random.default_rng(3).random((L, L)) < 0.25).astype(np.int64)        # uniform solution, 25% particles
times, frames, t = (0, 30, 300, 3000), [], 0
for t_next in times:
    kawasaki(n, T_quench, t_next - t, seed=10 + t_next)
    t = t_next
    frames.append(n.copy())
    print(f't = {t:4d} sweeps   particles: {n.sum()}   interface length: {interface_length(n)}')
```

```{code-cell} python
:tags: [hide-input]
# fig: cd_coarsening
# Quench of a lattice gas into the two-phase region with particle-conserving (Kawasaki) dynamics
fig, axes = plt.subplots(1, 4, figsize=(14, 3.7))
for ax, frame, t in zip(axes, frames, times):
    ax.imshow(frame.T, cmap='Blues', vmin=0, vmax=1.25, origin='lower', interpolation='nearest')
    ax.set(xticks=[], yticks=[], title=f'$t = {t}$ sweeps')
fig.suptitle(r'lattice gas, 25% particles, quenched to $T = 0.75\, T_c$', y=1.02, fontsize=12)
fig.tight_layout()
plt.show()
```

The number of particles is the same in every frame; only their arrangement changes. Droplets appear quickly, and then the pattern coarsens by the two mechanisms above: small droplets vanish while their neighbours grow, and droplets that touch merge. The length of interface, printed above, falls throughout. The run is far too short and too small to test the $t^{1/3}$ law, and we do not try; simulations approach the asymptotic exponent slowly.

### Coexistence: simulation against exact result and mean field

The same model tests Flory–Huggins quantitatively. Put a slab of dense phase in a box that is longer than it is wide, let it equilibrate with the dilute phase around it, and measure the density on both sides of the interface. For equilibrium averages the dynamics need not be physical, so we let particles jump to any empty site (`local=False`), which equilibrates the two phases much faster than diffusion and samples the same Boltzmann distribution.

Two predictions are available for the coexisting densities $\rho_\pm$.

- **Exact.** For the two-dimensional Ising model the spontaneous magnetization is known in closed form (Onsager and Yang). In lattice-gas variables, $\rho_\pm = \tfrac{1}{2}(1 \pm m)$ with $m = \left[ 1 - \sinh^{-4}(\varepsilon / 2 k_B T) \right]^{1/8}$.
- **Mean field.** Flory–Huggins with $N = 1$ and $\chi = q \varepsilon / 2 k_B T = 2 \varepsilon / k_B T$ on the square lattice, whose binodal is the solution of $m = \tanh(m\, \varepsilon / k_B T)$ and whose critical point, $\chi_c = 2$, is at $k_B T_c = \varepsilon$.

```{code-cell} python
def m_exact(T):                                        # Onsager-Yang spontaneous magnetization, T in eps / k_B
    s = np.sinh(1 / (2 * T))
    return (1 - s**-4.0)**0.125 if s > 1 else 0.0

def m_meanfield(T):                                    # nonzero solution of m = tanh(m / T), which exists for T < 1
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
        centre = np.angle(np.sum(p * np.exp(1j * angle))) / (2 * np.pi) * Lx
        profile += np.roll(p, int(round(Lx / 2 - centre)))        # the slab wanders: recentre before averaging
    profile /= n_samples
    return profile, n, np.r_[profile[:6], profile[-6:]].mean(), profile[Lx // 2 - 6: Lx // 2 + 6].mean()

T_fractions = np.array([0.6, 0.7, 0.8, 0.9, 0.95])
slab = {f: slab_coexistence(f * T_c) for f in T_fractions}
print('T / T_c    simulation            exact                 mean field at the same T')
for f in T_fractions:
    me, mm = m_exact(f * T_c), m_meanfield(f * T_c)
    print(f'{f:5.2f}    {slab[f][2]:.4f}  {slab[f][3]:.4f}      {(1 - me) / 2:.4f}  {(1 + me) / 2:.4f}      {(1 - mm) / 2:.4f}  {(1 + mm) / 2:.4f}')
```

```{code-cell} python
:tags: [hide-input]
# fig: cd_coexistence
# Coexisting densities of the 2D lattice gas: slab simulation against the exact result and against mean field
fig = plt.figure(figsize=(14, 4.3))
f_show = 0.9
profile, n_final = slab[f_show][0], slab[f_show][1]

ax = fig.add_axes([0.04, 0.16, 0.25, 0.72])
ax.imshow(n_final.T, cmap='Blues', vmin=0, vmax=1.25, origin='lower', interpolation='nearest', aspect='equal')
ax.set(xticks=[], yticks=[], title=rf'one configuration, $T = {f_show}\, T_c$')
ax.text(0.5, -0.12, 'dilute  |  dense  |  dilute (wherever the slab has wandered)', transform=ax.transAxes, ha='center', fontsize=9)

ax = fig.add_axes([0.35, 0.16, 0.25, 0.72])
ax.plot(np.arange(len(profile)), profile, 'o-', color='steelblue', ms=3.5, lw=1.2, label='average profile')
me = m_exact(f_show * T_c)
ax.axhline((1 + me) / 2, color='k', lw=1, ls='--', label='exact')
ax.axhline((1 - me) / 2, color='k', lw=1, ls='--')
ax.axvspan(0, 5.5, color='gray', alpha=0.15)
ax.axvspan(len(profile) - 6.5, len(profile) - 1, color='gray', alpha=0.15)
ax.axvspan(len(profile) // 2 - 6.5, len(profile) // 2 + 5.5, color='gray', alpha=0.15)
ax.set(xlabel='position across the slab (lattice sites)', ylabel=r'density $\rho$', title='density profile (shaded: measured)', ylim=(-0.03, 1.03))
ax.legend(fontsize=9, loc='center')
ax.grid(True, ls=':', alpha=0.5)

ax = fig.add_axes([0.67, 0.16, 0.31, 0.72])
TT = np.linspace(0.15, T_c, 400)
mm = np.array([m_exact(t) for t in TT])
ax.plot(np.r_[(1 - mm) / 2, ((1 + mm) / 2)[::-1]], np.r_[TT, TT[::-1]], 'k-', lw=1.6, label='exact (Onsager–Yang)')
m_grid = np.linspace(1e-4, 0.999999, 400)
T_mf = m_grid / np.arctanh(m_grid)
ax.plot(np.r_[(1 - m_grid[::-1]) / 2, (1 + m_grid) / 2], np.r_[T_mf[::-1], T_mf], '--', color='crimson', lw=1.6, label='mean field (Flory–Huggins, $N = 1$)')
for f in T_fractions:
    ax.plot([slab[f][2], slab[f][3]], [f * T_c, f * T_c], 'o', color='steelblue', ms=6, label='simulation' if f == T_fractions[0] else None)
ax.set(xlabel=r'density $\rho$', ylabel=r'temperature $k_B T / \varepsilon$', xlim=(0, 1), ylim=(0.15, 1.08), title='coexistence curve')
ax.legend(fontsize=9, loc='center')
ax.grid(True, ls=':', alpha=0.5)
plt.show()
```

The simulation reproduces the exact coexistence curve to within about 0.005 in density up to $0.9\, T_c$ and to within 0.01 at $0.95\, T_c$, where the interface is broad and the box is small. Mean field gets the shape of the answer and is wrong in the numbers.

- **The critical temperature is too high**, $k_B T_c = \varepsilon$ against the exact $0.567\, \varepsilon$. Mean field ignores the fluctuations that break up the ordered phase.
- **The curve has the wrong shape near the top.** Mean field gives a parabola, $\rho_+ - \rho_- \propto (T_c - T)^{1/2}$. The exact curve is much flatter, with exponent $1/8$.

Comparing each theory at the same $T / T_c$ hides the first error and leaves the second. The table above compares at the same absolute temperature, as one must when $\varepsilon$ is known.

## What mean field leaves out

Flory–Huggins is the right first theory of polymer phase separation, and its predictions for how $N$ and $\chi$ move the phase boundary are qualitatively robust. Its limits are well understood.

- **Critical fluctuations.** Close to the critical point, concentration fluctuations of all sizes matter, and the shape of the coexistence curve is governed by the **Ising universality class**: $\phi_{\rm dense} - \phi_{\rm dilute} \propto (T_c - T)^{\beta}$ with $\beta \approx 0.326$ in three dimensions and not the mean-field $1/2$. The [renormalization group lecture](04_RG.md) explains why a polymer solution, a magnet and a simple fluid share this number. Mean field also overestimates $T_c$, as the lattice gas just showed.
- **The dilute phase is not uniform.** Flory–Huggins spreads the segments evenly over the lattice. In a dilute solution they are not spread evenly: they sit in isolated coils or globules with empty solvent between them. The theory is at its worst on the dilute branch, which is the branch that sets $c_{\rm sat}$.
- **Sequence.** One number $\chi$ cannot distinguish two proteins with the same composition and different sequences. Experiments and simulations show that the *arrangement* matters: segregating opposite charges into blocks, or clustering the stickers, changes both the size of the single chain and the phase boundary.
- **Many components.** Cells contain thousands of species. With more than two components the tie lines are no longer horizontal, the dilute concentration of one component depends on the amounts of the others, and adding a component (RNA, for example) can first promote and then dissolve a condensate.
- **Structure and dynamics of the dense phase.** The theory gives a density and nothing else. Whether the dense phase is a liquid, a gel or a glass, how fast molecules move in it, and whether it ages are outside its scope.
- **Activity.** A living cell is not at equilibrium. Reactions that consume energy modify proteins and RNA continuously, and can control the number, size and position of condensates in ways that an equilibrium phase diagram cannot.

### Where simulations take over

The standard tool for the sequence problem is a **coarse-grained simulation**: each amino acid is one bead, neighbouring beads are joined by springs, and non-bonded beads interact through short-ranged pair potentials whose strength depends on the two residue types, plus screened electrostatics between the charged ones. A few hundred such chains are placed in a slab, exactly as in the lattice-gas calculation above, and the two densities are read from the profile. The model is a fluid of chains, and it is simulated with the [molecular dynamics](../5_fluids/Intro2MD.md) of the next module. Everything in this lecture carries over as the language for reading the results: saturation concentration, binodal, critical temperature, surface tension, and the comparison between the size of one chain and the phase behaviour of many.

## Takeaways

- **A flexible chain is a random walk**, $R = b N^{1/2}$, with a Gaussian end-to-end distribution and an entropic spring constant $3 k_B T / N b^2$.
- **Excluded volume swells it** to $R \sim N^{\nu}$. Flory's balance of elastic entropy against two-body repulsion gives $\nu = 3/(d+2)$, close to the accepted 0.588 in three dimensions. Solvent quality tunes the chain from swollen coil through the theta point ($v = 0$, $\chi = 1/2$) to a globule.
- **Flory–Huggins for chains** divides the polymer's mixing entropy by $N$. The critical point moves to $\phi_c = 1/(1 + \sqrt{N})$, $\chi_c = \tfrac{1}{2}(1 + 1/\sqrt{N})^2$, and the saturation concentration falls as $e^{-N\Delta}$.
- **Biomolecular condensates** are, to a first approximation, the dense phase of multivalent, flexible proteins and RNA. Many weak contacts on one connected molecule are enough; stickers, spacers, charge and the temperature dependence of $\chi$ supply the chemistry.
- **Droplets form by nucleation or spinodal decomposition and then coarsen.** The nucleation barrier is $16\pi\gamma^3 / 3\Delta g^2$, and late-stage growth follows $\langle R \rangle \propto t^{1/3}$ in simple liquids.
- **Mean field is a first approximation.** It misplaces the critical point, has the wrong critical exponents, and has no sequence. Simulations of coarse-grained chains fill the gap.

## Problems

1. **Pulling on a chain (with an AI agent).** A freely jointed chain of $N$ bonds of length $b$ is pulled at its ends with a constant force $f$ along $z$, so that each bond has energy $-f b \cos\theta$. (a) Show that the bonds are independent and that the mean extension is $\langle z \rangle / N b = \coth x - 1/x$ with $x = f b / k_B T$ (the Langevin function). (b) Expand for small $x$ and show that you recover the entropic spring, $\langle z \rangle = f N b^2 / 3 k_B T$. Why does the spring get stiffer than Hooke's law at large extension? (c) Have an AI agent write a Metropolis Monte Carlo simulation of the chain under force, with moves that rotate one bond at a time. Verify it against the Langevin function for $x$ between 0.1 and 10 with error bars, and against $\langle z^2 \rangle - \langle z \rangle^2$, which you should derive from the same partition function. (d) Taking $b = 0.8$ nm at 300 K, what force stretches the chain to half its contour length? Compare with $k_B T / b$.

2. **Flory's argument in other settings.** (a) Repeat the argument in $d$ dimensions and confirm the entries of the table. For $d > 4$ the formula gives $\nu < 1/2$. Evaluate the repulsive term for an ideal chain, $v N^2 / R^d$ with $R = b N^{1/2}$, and explain what actually happens above four dimensions. (b) At the theta point $v = 0$ and the leading repulsion is the three-body term $w N^3 / R^{2d}$. Find the exponent $\nu_\theta(d)$ from the Flory balance, and show that $d = 3$ is the dimension in which this term is marginal for an ideal chain. (c) In a poor solvent, $v < 0$, balance the two-body attraction against the three-body repulsion in three dimensions. Find the density of the globule and its radius, and show that the elastic term is negligible for large $N$. (d) Estimate the width of the coil–globule transition in $\chi$ for a chain of length $N$ by asking when $|v| N^2 / R^3$ is of order one for an ideal coil.

3. **Why polymers do not mix.** For a blend of two polymers with $N_A$ and $N_B$ segments the Flory–Huggins free energy is $f / k_B T = (\phi / N_A) \ln \phi + [(1 - \phi)/N_B] \ln(1 - \phi) + \chi \phi (1 - \phi)$. (a) Derive the spinodal and show that the critical point is at $\phi_c = \sqrt{N_B} / (\sqrt{N_A} + \sqrt{N_B})$ and $\chi_c = \tfrac{1}{2} (1/\sqrt{N_A} + 1/\sqrt{N_B})^2$. Check the limits $N_B = 1$ and $N_A = N_B = 1$. (b) For $N_A = N_B = N$, what is $\chi_c$? Two polymers differ by a contact energy of $0.01\, k_B T$ per segment; above what chain length do they demix? (c) Modify the `binodal` function of this page for the blend and verify numerically that the two branches meet at your critical point for $(N_A, N_B) = (100, 100)$ and $(1000, 10)$. (d) A condensate contains two long disordered proteins that are both poorly soluble in water. Use (b) to argue about whether they will share one dense phase or form two.

4. **Nucleation barriers.** (a) Derive $R^*$ and $\Delta G^*$ from $\Delta G(R)$, and show that $\Delta G^* = \tfrac{1}{2} n^* \Delta\mu$, where $n^*$ is the number of molecules in the critical nucleus. (b) For $\gamma a^2 = 1.0\, k_B T$ compute $R^*/a$, $n^*$ and $\Delta G^* / k_B T$ at $S = 1.5$, 3 and 6. If the nucleation rate per unit volume is $J = J_0\, e^{-\Delta G^* / k_B T}$, by what factor does it change between $S = 3$ and $S = 6$? (c) Repeat for $\gamma a^2 = 0.3\, k_B T$. At which of these supersaturations does the critical nucleus contain fewer than ten molecules, and what does that say about the theory? (d) A droplet forms on a flat surface with contact angle $\theta$, as a spherical cap. The barrier is reduced by the factor $(2 + \cos\theta)(1 - \cos\theta)^2 / 4$. Evaluate it at $\theta = 30°$, $90°$ and $150°$ and interpret the two limits.

5. **Coarsening, measured (with an AI agent).** Have an AI agent write a Kawasaki simulation of the two-dimensional lattice gas that measures a domain size $\ell(t)$ during a quench, for example from the first zero of the density correlation function or from the inverse of the interface length per site. Before trusting any growth law, verify the code: (a) the particle number is conserved exactly; (b) with a slab initial condition, the coexisting densities at $T = 0.7\, T_c$ and $0.9\, T_c$ agree with the Onsager–Yang formula of this page within error bars; (c) at $T = 1.5\, T_c$ the energy per site is the same, within error bars, whether particles exchange with neighbouring sites only or with any site of the lattice. Then quench a system of at least $256^2$ sites at 50% particles to $0.6\, T_c$, average over several seeds, and plot $\ell(t)$ on logarithmic axes. (d) Report the effective exponent over your time window and state honestly whether your data support $1/3$. (e) Repeat at 10% particles, where the pattern is droplets and not a bicontinuous network, and compare.

## References

- P. J. Flory, *Principles of Polymer Chemistry* (Cornell University Press, 1953).
- P.-G. de Gennes, *Scaling Concepts in Polymer Physics* (Cornell University Press, 1979).
- M. Rubinstein and R. H. Colby, *Polymer Physics* (Oxford University Press, 2003).
- M. Doi, *Soft Matter Physics* (Oxford University Press, 2013).
- N. Madras and A. D. Sokal, *The pivot algorithm: a highly efficient Monte Carlo method for the self-avoiding walk*, J. Stat. Phys. **50**, 109 (1988).
- I. M. Lifshitz and V. V. Slyozov, *The kinetics of precipitation from supersaturated solid solutions*, J. Phys. Chem. Solids **19**, 35 (1961).
- C. P. Brangwynne et al., *Germline P granules are liquid droplets that localize by controlled dissolution/condensation*, Science **324**, 1729 (2009).
- P. Li et al., *Phase transitions in the assembly of multivalent signalling proteins*, Nature **483**, 336 (2012).
- A. A. Hyman, C. A. Weber and F. Jülicher, *Liquid–liquid phase separation in biology*, Annu. Rev. Cell Dev. Biol. **30**, 39 (2014).
- C. P. Brangwynne, P. Tompa and R. V. Pappu, *Polymer physics of intracellular phase transitions*, Nature Physics **11**, 899 (2015).
- S. F. Banani, H. O. Lee, A. A. Hyman and M. K. Rosen, *Biomolecular condensates: organizers of cellular biochemistry*, Nat. Rev. Mol. Cell Biol. **18**, 285 (2017).
- G. L. Dignon, W. Zheng, R. B. Best, Y. C. Kim and J. Mittal, *Relation between single-molecule properties and phase behavior of intrinsically disordered proteins*, Proc. Natl. Acad. Sci. USA **115**, 9929 (2018).
