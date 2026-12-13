---
kernelspec:
  name: python3
  display_name: Python 3
---

# Hopfield Networks and Boltzmann Machines

[Slides for this lecture](https://dpotoyan.github.io/Statmech4ChemBio/slides/7_inference/02_energy_models.html)

:::{admonition} **What you will learn**

- How the Ising model becomes a **model of data** when the question is turned around: the configurations are given and the couplings are unknown.
- **Hopfield networks**: Hebbian couplings turn stored patterns into energy minima, and recall is a descent in energy. Why the capacity is limited, and what temperature does to a memory.
- **Boltzmann machines**: learning couplings by maximum likelihood, where the gradient is a data average minus a model average, and why the model average makes learning hard.
- **Restricted Boltzmann machines**: hidden units generate higher-order interactions, and the bipartite structure makes sampling and **contrastive divergence** cheap.
- Where these models are used in chemistry and biology, most directly in the prediction of residue contacts from protein sequences.

:::

## The Ising model turned around

In the [lectures on phase transitions](../4_ising/00_phase_transitions.md) the Ising model was a model of matter. The couplings were given, one number $J$ for every pair of neighbors, and the work was to find out which configurations they produce: by [Monte Carlo sampling](../4_ising/02_MCMC.md) or by [mean-field theory](../4_ising/03_MF.md).

This lecture asks the opposite question. Suppose the configurations are given. They may be black-and-white images, the firing patterns of neurons, or aligned protein sequences. Which couplings would make an Ising model produce them? The model is the same, with one coupling for every pair of spins and one field for every spin,

$$
E(\mathbf{s}) = -\frac{1}{2} \sum_{i \neq j} J_{ij}\, s_i s_j - \sum_i h_i s_i ,
\qquad
p(\mathbf{s}) = \frac{e^{-\beta E(\mathbf{s})}}{Z} ,
\qquad s_i = \pm 1 ,
$$

where $J_{ij} = J_{ji}$ and the factor $\tfrac{1}{2}$ compensates for counting every pair twice. The nearest-neighbor model of the earlier lectures is the special case $J_{ij} = J$ for neighbors and zero otherwise.

| | Statistical mechanics | Learning |
|:--|:--|:--|
| Given | couplings $J_{ij}$, fields $h_i$ | configurations (data) |
| Wanted | configurations and their averages | couplings $J_{ij}$, fields $h_i$ |
| Hard part | sampling $e^{-\beta E}/Z$ | the same sampling, repeated at every step of learning |

Two answers to the inverse question made history, and both are Ising models.

- A **Hopfield network** writes the couplings down by hand, with a rule that turns a chosen set of configurations into energy minima. It is a model of memory.
- A **Boltzmann machine** finds the couplings by maximum likelihood, so that $p(\mathbf{s})$ is as close as possible to the distribution of the data. It is a model of a probability distribution.

```{code-cell} python
:tags: [hide-input]
import itertools
import numpy as np
import matplotlib.pyplot as plt
from numba import njit
from scipy.special import erfc, expit, logsumexp
from scipy.optimize import brentq

rng = np.random.default_rng(1)
```

```{code-cell} python
:tags: [hide-input]
# fig: eb_architectures
# Three networks of binary units: nearest-neighbor Ising model, fully connected network, restricted Boltzmann machine
fig, ax = plt.subplots(1, 3, figsize=(11, 3.3))

# (a) nearest-neighbor lattice
for i in range(4):
    for j in range(4):
        if i < 3: ax[0].plot([i, i + 1], [j, j], color='0.55', lw=1.4, zorder=1)
        if j < 3: ax[0].plot([i, i], [j, j + 1], color='0.55', lw=1.4, zorder=1)
gx, gy = np.meshgrid(range(4), range(4))
ax[0].scatter(gx, gy, s=260, color='steelblue', edgecolor='k', zorder=2)
ax[0].set_title('Ising model of a magnet\none $J$, neighbors only', fontsize=11)

# (b) fully connected network
ang = np.linspace(0, 2 * np.pi, 9)[:-1] + np.pi / 8
px, py = np.cos(ang), np.sin(ang)
for i in range(8):
    for j in range(i):
        ax[1].plot([px[i], px[j]], [py[i], py[j]], color='0.55', lw=1.0, zorder=1)
ax[1].scatter(px, py, s=260, color='steelblue', edgecolor='k', zorder=2)
ax[1].set_title('Hopfield network, Boltzmann machine\na coupling $J_{ij}$ for every pair', fontsize=11)

# (c) restricted Boltzmann machine
vx, hx = np.linspace(0, 5, 6), np.linspace(0.75, 4.25, 4)
for xv in vx:
    for xh in hx:
        ax[2].plot([xv, xh], [0, 1.6], color='0.55', lw=1.0, zorder=1)
ax[2].scatter(vx, 0 * vx, s=260, color='steelblue', edgecolor='k', zorder=2)
ax[2].scatter(hx, 0 * hx + 1.6, s=260, color='darkorange', edgecolor='k', zorder=2)
ax[2].text(5.45, 0, 'visible $v_i$\n(data)', va='center', fontsize=10)
ax[2].text(4.7, 1.6, r'hidden $h_\mu$', va='center', fontsize=10)
ax[2].set_xlim(-0.6, 7.2)
ax[2].set_ylim(-1.6, 3.2)
ax[2].set_title('Restricted Boltzmann machine\ncouplings $W_{i\\mu}$ between layers only', fontsize=11)

for a in ax:
    a.axis('off')
ax[0].set_aspect('equal')
ax[1].set_aspect('equal')
fig.tight_layout()
plt.show()
```

The three networks of this lecture differ only in which pairs of units are coupled. The restricted Boltzmann machine on the right adds units that are not part of the data; they come at the end of the lecture.

## Hopfield networks: memories as energy minima

A memory, as Hopfield posed the problem in 1982, should be **content-addressable**: given a part of a pattern, or a damaged copy, the system should return the whole. A hard disk does not do this, because it needs an address. A physical system with many stable states does it naturally: started near one of them, it relaxes into it. The task is then to build an energy function whose minima are the patterns we want to remember.

### Hebbian couplings

Let the patterns be $P$ configurations $\boldsymbol{\xi}^1, \dots, \boldsymbol{\xi}^P$ of $N$ spins, $\xi_i^\mu = \pm 1$. The Hopfield couplings are

$$
J_{ij} = \frac{1}{N} \sum_{\mu = 1}^{P} \xi_i^\mu\, \xi_j^\mu \quad (i \neq j), \qquad J_{ii} = 0, \qquad h_i = 0 .
$$

Two spins are coupled ferromagnetically if they agree in most patterns and antiferromagnetically if they disagree. This is the **Hebb rule** of neuroscience, "neurons that fire together wire together", and it is local: the coupling between $i$ and $j$ depends only on what $i$ and $j$ do.

The rule is easier to understand through the **overlap** of a configuration with each pattern,

$$
m_\mu(\mathbf{s}) = \frac{1}{N} \sum_i \xi_i^\mu\, s_i ,
$$

which is $+1$ when $\mathbf{s}$ is the pattern, $-1$ when it is its negative and close to zero when the two are unrelated. Inserting the couplings into the energy gives

$$
E(\mathbf{s}) = -\frac{N}{2} \sum_{\mu} m_\mu^2(\mathbf{s}) + \frac{P}{2} .
$$

The energy is low when the configuration has a large overlap with some pattern. With a single pattern this is a familiar model. Changing variables to $\sigma_i = \xi_i s_i$ turns the energy into $-\tfrac{1}{2N} \sum_{i \neq j} \sigma_i \sigma_j$, a ferromagnet in which every spin is coupled equally to every other. The stored pattern is the "all up" state of that ferromagnet, seen in a different gauge, and $m$ is its magnetization.

The patterns used on this page are four $10 \times 10$ pictures, so $N = 100$.

```{code-cell} python
:tags: [hide-input]
PICTURES = {
    'C': ["..########", ".#########", "###.......", "###.......", "###.......",
          "###.......", "###.......", "###.......", ".#########", "..########"],
    'X': ["###....###", "####..####", ".########.", "..######..", "...####...",
          "...####...", "..######..", ".########.", "####..####", "###....###"],
    'T': ["##########", "##########", "##########", "...####...", "...####...",
          "...####...", "...####...", "...####...", "...####...", "...####..."],
    '+': ["...####...", "...####...", "...####...", "##########", "##########",
          "##########", "##########", "...####...", "...####...", "...####..."],
}
pictures = np.array([[1.0 if ch == '#' else -1.0 for row in rows for ch in row] for rows in PICTURES.values()])
```

```{code-cell} python
:tags: [hide-input]
def hebb(xi):
    '''Hopfield couplings J_ij = (1/N) sum_mu xi_i xi_j for the patterns in the rows of xi.'''
    P, N = xi.shape
    J = xi.T @ xi / N
    np.fill_diagonal(J, 0.0)
    return J

def energy(J, s):
    return -0.5 * s @ J @ s

J = hebb(pictures)
print('overlaps between the four pictures:')
print(np.round(pictures @ pictures.T / 100, 2))
```

The pictures are not orthogonal, with overlaps of up to 0.3 between them. This will matter below.

### Dynamics that can only go downhill

The network recalls a pattern by a simple dynamics. Pick a spin at random and align it with its **local field**, the field that all the other spins exert on it:

$$
s_i \leftarrow \operatorname{sign}(h_i), \qquad h_i = \sum_{j} J_{ij}\, s_j .
$$

A spin whose local field is exactly zero is left alone. Each such update can only lower the energy. All terms of $E$ that contain $s_i$ add up to $-s_i h_i$ (the factor $\tfrac{1}{2}$ is cancelled because the pair $ij$ appears twice in the sum, which requires $J_{ij} = J_{ji}$, and $h_i$ does not contain $s_i$, which requires $J_{ii} = 0$). If the update changes $s_i$ to $s_i'$, then

$$
\Delta E = -(s_i' - s_i)\, h_i =
\begin{cases}
0 & \text{if the spin was already aligned,} \\
-2\,|h_i| < 0 & \text{if the spin flips.}
\end{cases}
$$

The energy is bounded from below and there are finitely many configurations, so the dynamics must stop. It stops in a configuration where every spin is aligned with its local field, which is a local minimum of the energy with respect to single spin flips. This is [Metropolis or Glauber dynamics](../4_ising/02_MCMC.md) at zero temperature: only downhill moves are accepted.

```{code-cell} python
:tags: [hide-input]
@njit
def run_network(J, s, T, n_sweeps, seed):
    '''Asynchronous dynamics of N spins with couplings J at temperature T (T = 0: align with the local field).
    One sweep is N single-spin updates. Returns the final configuration.'''
    np.random.seed(seed)
    N = len(s)
    s = s.copy()
    h = J @ s                                          # local fields, kept up to date after every flip
    for sweep in range(n_sweeps):
        for k in range(N):
            i = np.random.randint(N)
            if T == 0.0:
                new = s[i] if abs(h[i]) < 1e-9 else np.sign(h[i])      # zero field: leave the spin alone
            else:                                      # Glauber (heat-bath) rule
                new = 1.0 if np.random.random() < 1.0 / (1.0 + np.exp(-2.0 * h[i] / T)) else -1.0
            if new != s[i]:
                h += (new - s[i]) * J[:, i]
                s[i] = new
    return s
```

Start the network from the letter X with 30 of its 100 pixels flipped and follow the energy and the four overlaps, one update at a time.

```{code-cell} python
:tags: [hide-input]
def recall_trace(J, xi, s0, n_updates, rng):
    '''Zero-temperature recall, one random spin at a time, recording the energy and the overlaps.'''
    s = s0.copy()
    N = len(s)
    E, m, snaps = [energy(J, s)], [xi @ s / N], {0: s.copy()}
    for n in range(1, n_updates + 1):
        i = rng.integers(N)
        h = J[i] @ s
        if abs(h) > 1e-9:                                # zero field: leave the spin alone
            s[i] = np.sign(h)
        E.append(energy(J, s))
        m.append(xi @ s / N)
        if n in (50, 100, 300):
            snaps[n] = s.copy()
    return np.array(E), np.array(m), snaps

rng_demo = np.random.default_rng(5)
target = 1                                               # the X
s0 = pictures[target].copy()
s0[rng_demo.choice(100, 30, replace=False)] *= -1        # flip 30 of the 100 pixels
E_tr, m_tr, snaps = recall_trace(J, pictures, s0, 300, rng_demo)

print(f'overlap with X: {m_tr[0, target]:.2f} at the start, {m_tr[-1, target]:.2f} after 3 sweeps')
print(f'energy: {E_tr[0]:.2f} at the start, {E_tr[-1]:.2f} at the end, largest increase in one update: {np.diff(E_tr).max():.2f}')
```

```{code-cell} python
:tags: [hide-input]
# fig: eb_recall
# Recall of a stored picture from a corrupted copy: snapshots, energy and overlaps against the number of updates
fig = plt.figure(figsize=(13, 4.3), layout='constrained')
gs = fig.add_gridspec(2, 7, width_ratios=[1, 1, 1, 1, 0.05, 1.9, 1.9])
kw = dict(cmap='Greys', vmin=-1, vmax=1)
for k, name in enumerate(PICTURES):
    a = fig.add_subplot(gs[0, k])
    a.imshow(pictures[k].reshape(10, 10), **kw)
    a.set_title(f'stored: {name}', fontsize=10)
    a.set_xticks([]); a.set_yticks([])
for k, n in enumerate(snaps):
    a = fig.add_subplot(gs[1, k])
    a.imshow(snaps[n].reshape(10, 10), **kw)
    a.set_title('start: 30 pixels flipped' if n == 0 else f'after {n} updates', fontsize=10)
    a.set_xticks([]); a.set_yticks([])

a = fig.add_subplot(gs[:, 5])
a.step(np.arange(len(E_tr)), E_tr, where='post', color='crimson', lw=1.8)
a.set(xlabel='single-spin updates', ylabel='energy $E$', title='energy: never increases')
a.grid(True, ls=':', alpha=0.5)

a = fig.add_subplot(gs[:, 6])
colors = ['0.6', 'steelblue', '0.4', '0.75']
for k, name in enumerate(PICTURES):
    a.plot(m_tr[:, k], lw=2.4 if k == target else 1.3, color=colors[k], label=name)
a.set(xlabel='single-spin updates', ylabel=r'overlap $m_\mu$', ylim=(-0.6, 1.05), title='overlap with each picture')
a.legend(fontsize=9, ncol=2, loc='center right', bbox_to_anchor=(1.0, 0.62))
a.grid(True, ls=':', alpha=0.5)
plt.show()
```

The network restores the picture in about three sweeps. It was never told which picture to restore: the corrupted copy lies in the basin of attraction of X, and the dynamics slides to the bottom. This is **pattern completion**, the same computation as an error-correcting code.

Recall is not guaranteed. With 30 of 100 pixels flipped the starting point sometimes lies in the basin of a different minimum, and how often depends on the picture:

```{code-cell} python
:tags: [hide-input]
rng_recall = np.random.default_rng(6)
for name, picture in zip(PICTURES, pictures):
    restored = 0
    for trial in range(300):
        damaged = picture.copy()
        damaged[rng_recall.choice(100, 30, replace=False)] *= -1
        restored += np.array_equal(run_network(J, damaged, 0.0, 20, trial), picture)
    print(f'{name}: restored exactly in {restored / 300:4.0%} of 300 trials')
```

### Why there is a limit: crosstalk

How many patterns can be stored? Put the network exactly in pattern 1 and ask whether spin $i$ is stable. Its local field, multiplied by the value it should keep, is

$$
\xi_i^1 h_i = \underbrace{\frac{N - 1}{N}}_{\text{signal} \,\approx\, 1} \; + \; \underbrace{\frac{1}{N} \sum_{\mu \neq 1} \sum_{j \neq i} \xi_i^1 \xi_i^\mu\, \xi_j^\mu \xi_j^1}_{\text{crosstalk } C_i} .
$$

The first term comes from pattern 1 itself and holds the spin in place. The second is the **crosstalk** from all the other patterns. The spin is stable as long as $C_i > -1$.

For random, independent patterns the crosstalk is a sum of $(P - 1)(N - 1)$ independent terms $\pm 1/N$. By the [central limit theorem](../1_stats/RandomWalk.md) it is Gaussian with mean zero and variance

$$
\langle C_i^2 \rangle = \frac{(P - 1)(N - 1)}{N^2} \approx \frac{P}{N} \equiv \alpha .
$$

Only the ratio $\alpha = P/N$, the **load**, matters. The probability that a given bit of a stored pattern is unstable is the weight of the Gaussian tail below $-1$:

$$
P_{\rm error} = \frac{1}{2} \operatorname{erfc}\!\left( \frac{1}{\sqrt{2 \alpha}} \right) .
$$

```{code-cell} python
:tags: [hide-input]
N = 1000
crosstalk, measured = {}, {}
loads = np.array([0.08, 0.1, 0.12, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5])
for alpha in loads:
    xi = rng.choice([-1.0, 1.0], size=(int(alpha * N), N))
    aligned = (hebb(xi) @ xi.T).T * xi                    # xi_i^mu h_i for every bit of every pattern
    crosstalk[alpha] = (aligned - (N - 1) / N).ravel()
    measured[alpha] = np.mean(aligned < 0)

p_error = lambda alpha: 0.5 * erfc(1 / np.sqrt(2 * alpha))
for alpha in (0.1, 0.3):
    print(f'alpha = {alpha}: variance of the crosstalk {crosstalk[alpha].var():.3f},  '
          f'unstable bits {measured[alpha]:.4f} (Gaussian tail {p_error(alpha):.4f})')
```

```{code-cell} python
:tags: [hide-input]
# fig: eb_crosstalk
# Crosstalk from the other patterns is Gaussian with variance alpha = P/N; a bit is unstable when it is below -1
fig, ax = plt.subplots(1, 2, figsize=(11, 3.9))
c = np.linspace(-2.2, 2.2, 400)
for alpha, col in [(0.1, 'steelblue'), (0.3, 'darkorange')]:
    ax[0].hist(crosstalk[alpha], bins=80, range=(-2.2, 2.2), density=True, color=col, alpha=0.45,
               label=rf'$\alpha = {alpha}$, $N = {N}$')
    ax[0].plot(c, np.exp(-c**2 / (2 * alpha)) / np.sqrt(2 * np.pi * alpha), color=col, lw=1.8)
ax[0].axvspan(-2.2, -1, color='crimson', alpha=0.12)
ax[0].axvline(-1, color='crimson', lw=1.2)
ax[0].text(-2.1, 0.75, 'bit\nflips', color='crimson', fontsize=10)
ax[0].set(xlabel='crosstalk $C_i$', ylabel='probability density', xlim=(-2.2, 2.2),
          title=r'lines: Gaussian of variance $\alpha$')
ax[0].legend(fontsize=9)

a_grid = np.linspace(0.06, 0.52, 200)
ax[1].semilogy(a_grid, p_error(a_grid), 'k-', lw=1.8, label=r'$\frac{1}{2}\,\mathrm{erfc}\,(1/\sqrt{2\alpha})$')
ax[1].semilogy(loads, [measured[a] for a in loads], 'o', color='steelblue', ms=6, label='unstable bits, measured')
ax[1].axvline(0.138, color='crimson', ls='--', lw=1.2)
ax[1].text(0.145, 2e-4, r'$\alpha_c \approx 0.138$', color='crimson', fontsize=10)
ax[1].set(xlabel=r'load $\alpha = P/N$', ylabel='fraction of unstable bits', ylim=(5e-5, 0.3),
          title='stability of a stored pattern, bit by bit')
ax[1].legend(fontsize=9, loc='lower right')
for a in ax:
    a.grid(True, ls=':', alpha=0.5)
fig.tight_layout()
plt.show()
```

The estimate is right for the first step, and it understates what follows. Once a few bits flip, the overlap with the pattern drops, the signal weakens and more bits become unstable. Below a critical load the avalanche stops after a few percent of the bits and the network settles next to the pattern. Above it the avalanche does not stop. The full calculation treats the crosstalk as the quenched disorder of a spin glass; it was done by Amit, Gutfreund and Sompolinsky in 1985 and gives

$$
\alpha_c \approx 0.138 .
$$

A network of $N$ neurons stores about $0.14\,N$ random patterns, and it fails abruptly: just below $\alpha_c$ a recalled pattern has about 1.5% of its bits wrong, and just above it the memory is gone.

The simulation below starts the network exactly in a stored pattern, lets it relax and records the overlap that is left.

```{code-cell} python
:tags: [hide-input]
alphas = np.array([0.02, 0.05, 0.08, 0.10, 0.12, 0.13, 0.14, 0.15, 0.16, 0.18, 0.20, 0.25])
final_overlap = {}
for N in (500, 1000, 2000):
    means = []
    for alpha in alphas:
        m = []
        for trial in range(16 if N < 2000 else 8):
            xi = rng.choice([-1.0, 1.0], size=(int(round(alpha * N)), N))
            Jr = hebb(xi)
            for mu in range(3):
                s = run_network(Jr, xi[mu], 0.0, 40, trial)
                m.append(s @ xi[mu] / N)
        means.append(np.mean(m))
    final_overlap[N] = np.array(means)

for a_, m_ in zip(alphas, final_overlap[2000]):
    print(f'alpha = {a_:.2f}:  overlap after relaxation = {m_:.3f}')
```

```{code-cell} python
:tags: [hide-input]
# fig: eb_capacity
# Overlap with a stored pattern after relaxation, against the load: retrieval is lost near alpha_c = 0.138
fig, ax = plt.subplots(figsize=(7.2, 4.1))
for N, col in [(500, 'lightskyblue'), (1000, 'steelblue'), (2000, 'navy')]:
    ax.plot(alphas, final_overlap[N], 'o-', color=col, lw=1.6, ms=5, label=f'simulation, $N = {N}$')
a_grid = np.linspace(0.02, 0.25, 200)
ax.plot(a_grid, 1 - 2 * p_error(a_grid), 'k:', lw=1.6, label='first step only: $1 - 2 P_{\\rm error}$')
ax.axvline(0.138, color='crimson', ls='--', lw=1.2)
ax.text(0.141, 0.08, r'$\alpha_c \approx 0.138$', color='crimson', fontsize=10)
ax.set(xlabel=r'load $\alpha = P/N$', ylabel='overlap with the stored pattern', ylim=(0, 1.05),
       title='a stored pattern as the starting point')
ax.legend(fontsize=9, loc='lower left', bbox_to_anchor=(0.0, 0.18))
ax.grid(True, ls=':', alpha=0.5)
fig.tight_layout()
plt.show()
```

The dotted line is what the overlap would be if only the bits that are unstable at the first step flipped. The network follows it up to $\alpha \approx 0.12$ and then falls away from it, more steeply the larger the network. That collapse is a collective effect, a phase transition in the space of patterns, and the signal-to-noise argument alone does not give it.

Two practical remarks follow from the crosstalk formula. The capacity is proportional to $N$ while the number of couplings is proportional to $N^2$, so the network stores about 0.14 bits per coupling. And correlated patterns interfere more than random ones, because their crosstalk terms do not average out. The four pictures above overlap by up to 0.3; they are recalled well when stored alone, and the widget below shows how quickly that degrades when more patterns are added.

### Spurious states

The stored patterns are not the only minima. The energy $-\tfrac{N}{2} \sum_\mu m_\mu^2$ is unchanged when all spins are flipped, so the negative of every pattern is a minimum too. More interesting are the **mixture states**, such as the majority vote of three patterns,

$$
s_i = \operatorname{sign}\!\left( \xi_i^1 + \xi_i^2 + \xi_i^3 \right) ,
$$

which has an overlap of $\tfrac{1}{2}$ with each of the three (a spin agrees with a given pattern unless the other two both disagree with it, so it agrees with probability $\tfrac{3}{4}$). It is a memory that was never stored.

```{code-cell} python
:tags: [hide-input]
N = 2000
xi = rng.choice([-1.0, 1.0], size=(5, N))                      # five random patterns, alpha = 0.0025
J5 = hebb(xi)
mixture = np.sign(xi[0] + xi[1] + xi[2])

relaxed = run_network(J5, mixture, 0.0, 30, 0)
print('overlaps of the mixture with the five patterns:', np.round(mixture @ xi.T / N, 2))
print(f'spins changed by the T = 0 dynamics: {int(np.sum(relaxed != mixture))} of {N}')
print(f'energy per spin:  stored pattern {energy(J5, xi[0]) / N:.3f},  mixture {energy(J5, mixture) / N:.3f}')
```

The mixture is a fixed point of the dynamics. Its energy per spin, close to $-\tfrac{3}{2} \cdot \tfrac{1}{4} = -0.375$, is higher than the $-0.5$ of a stored pattern, so it is a shallower minimum. That difference is what temperature exploits.

### Temperature

At finite temperature the spins follow Glauber dynamics, the heat-bath rule: spin $i$ is set to $+1$ with probability

$$
P(s_i = +1) = \frac{1}{1 + e^{-2 \beta h_i}} ,
$$

which becomes the sign rule as $T \to 0$ and samples the Boltzmann distribution $e^{-\beta E}/Z$ at any $T$. Temperature is measured in units of the coupling scale, so that $\beta = 1/T$.

For a network near pattern 1 the local field is $h_i = \xi_i^1 m$ up to terms of order $1/N$, and the average of spin $i$ in that field is $\tanh(\beta \xi_i^1 m)$. The overlap must reproduce itself:

$$
m = \frac{1}{N} \sum_i \xi_i^1 \tanh\!\left( \beta\, \xi_i^1 m \right) = \tanh(\beta m) .
$$

This is the self-consistency equation of [mean-field theory](../4_ising/03_MF.md), $m = \tanh(\beta J q m)$ with $J q = 1$: every spin has $q = N - 1$ neighbors and a coupling of strength $1/N$ to each. Mean-field theory was an approximation for the lattice magnet. Here every spin interacts with every other, each local field is a sum over $N$ spins, and the theory is exact as $N \to \infty$ as long as $P$ stays finite. A memory is a ferromagnetic phase, recall is spontaneous symmetry breaking, and the memory melts at $T_c = 1$.

```{code-cell} python
:tags: [hide-input]
def overlap_vs_T(P, N, temperatures, seed=0):
    '''Largest overlap |m_mu| in equilibrium at each temperature, starting from pattern 0.'''
    xi = np.random.default_rng(seed).choice([-1.0, 1.0], size=(P, N))
    Jr = hebb(xi)
    out = []
    for T in temperatures:
        s = run_network(Jr, xi[0], T, 40, 1)                   # equilibrate
        m = []
        for k in range(20):
            s = run_network(Jr, s, T, 2, k + 2)
            m.append(np.abs(xi @ s / N).max())
        out.append(np.mean(m))
    return np.array(out)

temperatures = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3])
m_sim = {(1, 500): overlap_vs_T(1, 500, temperatures), (1, 2000): overlap_vs_T(1, 2000, temperatures),
         (10, 2000): overlap_vs_T(10, 2000, temperatures)}

def m_mean_field(T):
    return brentq(lambda m: m - np.tanh(m / T), 1e-9, 1.0) if T < 1 else 0.0

# a three-pattern mixture at two temperatures: overlaps with the three patterns, sweep by sweep
mix_trace = {}
for T in (0.2, 0.4):
    s, tr = mixture.copy(), []
    for sweep in range(400):
        s = run_network(J5, s, T, 1, sweep)
        tr.append(s @ xi[:3].T / N)
    mix_trace[T] = np.array(tr)
    print(f'T = {T}: overlaps with the three patterns after 400 sweeps: {np.round(mix_trace[T][-1], 2)}')
```

```{code-cell} python
:tags: [hide-input]
# fig: eb_temperature
# Left: retrieval overlap against temperature and the mean-field equation m = tanh(m/T). Right: a mixture state melts first.
fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.0))
T_grid = np.linspace(0.02, 1.3, 300)
ax[0].plot(T_grid, [m_mean_field(T) for T in T_grid], 'k-', lw=1.8, label=r'mean field: $m = \tanh(m/T)$')
ax[0].plot(temperatures, m_sim[(1, 500)], 's', color='lightskyblue', ms=6, label='$P = 1$, $N = 500$')
ax[0].plot(temperatures, m_sim[(1, 2000)], 'o', color='steelblue', ms=6, label='$P = 1$, $N = 2000$')
ax[0].plot(temperatures, m_sim[(10, 2000)], '^', color='darkorange', ms=6, label='$P = 10$, $N = 2000$')
ax[0].axvline(1.0, color='crimson', ls='--', lw=1.1)
ax[0].text(1.02, 0.85, '$T_c = 1$', color='crimson', fontsize=10)
ax[0].set(xlabel='temperature $T$', ylabel='overlap with the retrieved pattern', ylim=(0, 1.05),
          title='a memory is a ferromagnetic phase')
ax[0].legend(fontsize=9, loc='lower left')

styles = {0.2: '-', 0.4: '--'}
cols = ['steelblue', 'darkorange', 'seagreen']
for T in (0.2, 0.4):
    for k in range(3):
        ax[1].plot(mix_trace[T][:, k], styles[T], color=cols[k], lw=1.5,
                   label=f'$T = {T}$' if k == 0 else None)
ax[1].set(xlabel='sweeps', ylabel=r'overlaps $m_1, m_2, m_3$', ylim=(-0.2, 1.05),
          title='started in the mixture of three patterns')
ax[1].legend(fontsize=9, loc='upper right', bbox_to_anchor=(1.0, 0.9))
for a in ax:
    a.grid(True, ls=':', alpha=0.5)
fig.tight_layout()
plt.show()
```

The simulation follows the mean-field curve, with the rounding near $T_c$ that any finite system shows; the points with ten stored patterns fall below it near $T_c$, where the crosstalk from the other nine is no longer negligible against a weak signal. The right panel shows why a little noise is useful. At $T = 0.2$ the mixture state survives. At $T = 0.4$ the network leaves it and falls into one of the three stored patterns, which stay stable up to $T = 1$. The shallow spurious minima melt before the memories do. In the mean-field theory the three-pattern mixtures lose their stability at $T \approx 0.46$; a finite network leaves them a little earlier.

### Run it live

The widget stores pictures in a network of 100 neurons. Pick a picture, press **add noise** and watch the recall. Then raise the number of stored patterns (the ones beyond the four pictures are random) until recall fails, which happens gradually in so small a network, around 12 to 16 patterns. Reset to a few patterns and raise the temperature instead: the picture flickers, then dissolves near $T = 1$. Clicking a pixel flips it.

```{anywidget} ../widgets/hopfield.mjs
{"patterns": 4, "T": 0}
```

## Boltzmann machines: learning the couplings from data

The Hebb rule is a guess, and it is tuned to one task. A Boltzmann machine asks a more general question: given a set of configurations $\mathbf{s}^{(1)}, \dots, \mathbf{s}^{(M)}$, which couplings and fields make the Ising distribution most likely to have produced them? From here on the temperature is absorbed into the parameters, $\beta = 1$, since only the products $\beta J_{ij}$ and $\beta h_i$ enter $p(\mathbf{s})$.

### Maximum likelihood is moment matching

The log-likelihood per data point is

$$
\mathcal{L}(J, h) = \frac{1}{M} \sum_{a = 1}^{M} \ln p\big(\mathbf{s}^{(a)}\big)
= \sum_{i < j} J_{ij}\, \langle s_i s_j \rangle_{\rm data} + \sum_i h_i\, \langle s_i \rangle_{\rm data} - \ln Z(J, h) .
$$

The data enter only through their means and pair correlations. The derivative of $\ln Z$ with respect to a coupling is the average of the quantity it multiplies, the identity used throughout the course to get averages from partition functions. So

$$
\frac{\partial \mathcal{L}}{\partial J_{ij}} = \langle s_i s_j \rangle_{\rm data} - \langle s_i s_j \rangle_{\rm model},
\qquad
\frac{\partial \mathcal{L}}{\partial h_i} = \langle s_i \rangle_{\rm data} - \langle s_i \rangle_{\rm model} .
$$

This is the general result for exponential families derived in the [lecture on Bayesian inference and maximum entropy](01_bayes_maxent.md): the likelihood is maximal when the model reproduces the measured averages. It can be read in both directions. The Ising model with these parameters is the maximum-entropy distribution that has the means and pair correlations of the data, and nothing else.

Gradient ascent on $\mathcal{L}$ is the **Boltzmann machine learning rule**:

$$
\Delta J_{ij} = \eta \left( \langle s_i s_j \rangle_{\rm data} - \langle s_i s_j \rangle_{\rm model} \right) .
$$

- The first term is Hebbian: strengthen the coupling between spins that agree in the data.
- The second term weakens the coupling between spins that agree in the model's own samples. It removes what the model already produces by itself, including the spurious minima that pure Hebbian learning leaves behind.
- The second derivative of $\mathcal{L}$ is minus the covariance matrix of the quantities $s_i s_j$ and $s_i$ in the model, so $\mathcal{L}$ is concave. There are no local maxima, and gradient ascent finds the answer.

The difficulty lies elsewhere. The model average requires either the partition function, a sum over $2^N$ configurations, or a Monte Carlo simulation run to equilibrium, and it is needed again after every change of the parameters. Learning an energy-based model means solving the forward problem of statistical mechanics thousands of times. Every practical method for these models is a way to cut this cost.

### The inverse Ising problem, solved exactly

With $N = 10$ spins there are only 1024 configurations, the model average can be computed exactly, and learning can be watched without any approximation. The true model is a ring of ten spins with $J = 0.6$ between neighbors, two additional bonds across the ring ($J_{0,5} = -0.8$ and $J_{2,7} = 0.5$) and a small field $h = 0.1$ on every spin. We draw $M$ configurations from it and learn the 45 couplings and 10 fields back.

```{code-cell} python
:tags: [hide-input]
N = 10
states = np.array(list(itertools.product([-1.0, 1.0], repeat=N)))        # all 2^N configurations
iu = np.triu_indices(N, 1)
pairs = states[:, iu[0]] * states[:, iu[1]]                                # s_i s_j for the 45 pairs

def boltzmann(Jv, h):
    '''Exact probabilities of all configurations for couplings Jv (45 pairs) and fields h.'''
    logp = pairs @ Jv + states @ h
    return np.exp(logp - logsumexp(logp))

def learn(c_data, m_data, n_steps=3000, eta=0.2):
    '''Boltzmann machine learning with exact model averages.'''
    Jv, h = np.zeros(pairs.shape[1]), np.zeros(N)
    for step in range(n_steps):
        p = boltzmann(Jv, h)
        Jv += eta * (c_data - p @ pairs)                   # data average minus model average
        h += eta * (m_data - p @ states)
    return Jv, h

J_true = np.zeros((N, N))
for i in range(N):
    J_true[i, (i + 1) % N] = J_true[(i + 1) % N, i] = 0.6
J_true[0, 5] = J_true[5, 0] = -0.8
J_true[2, 7] = J_true[7, 2] = 0.5
Jv_true, h_true = J_true[iu], np.full(N, 0.1)
p_true = boltzmann(Jv_true, h_true)

rng_ising = np.random.default_rng(3)
learned = {}
for M in (300, 10_000):
    sample = rng_ising.choice(len(states), size=M, p=p_true)
    learned[M] = learn(pairs[sample].mean(0), states[sample].mean(0))[0]
    print(f'M = {M:6d} samples: rms error of the learned couplings = {np.sqrt(np.mean((learned[M] - Jv_true)**2)):.3f}')
```

How accurate should the answer be? Near its maximum the log-likelihood is a paraboloid whose curvature is the covariance matrix $F$ of the quantities $s_i s_j$ and $s_i$ in the model (the **Fisher information**). The statistical error of the learned parameters is therefore Gaussian with covariance $F^{-1}/M$ for large $M$, which can be computed exactly here and compared with repeated experiments.

```{code-cell} python
:tags: [hide-input]
phi = np.hstack([pairs, states])                               # the 55 quantities whose averages are matched
mean_phi = p_true @ phi
fisher = (phi * p_true[:, None]).T @ phi - np.outer(mean_phi, mean_phi)
rms_predicted = np.sqrt(np.mean(np.diag(np.linalg.inv(fisher))[:45]))    # times 1 / sqrt(M)

sample_sizes = np.array([100, 300, 1000, 3000, 10_000, 30_000, 100_000])
rms_measured = []
for M in sample_sizes:
    err = []
    for rep in range(4):
        sample = rng_ising.choice(len(states), size=M, p=p_true)
        Jv = learn(pairs[sample].mean(0), states[sample].mean(0), n_steps=6000 if M < 1000 else 2000)[0]
        err.append(np.sqrt(np.mean((Jv - Jv_true)**2)))
    rms_measured.append(np.mean(err))
rms_measured = np.array(rms_measured)

# connected correlations of the true model, for comparison with its couplings
m_true = p_true @ states
corr_true = p_true @ pairs - m_true[iu[0]] * m_true[iu[1]]
print(f'largest correlation between two spins that are not coupled: {np.abs(corr_true[Jv_true == 0]).max():.2f}')
```

```{code-cell} python
:tags: [hide-input]
# fig: eb_inverse
# Inverse Ising problem for 10 spins: correlations are dense, the learned couplings recover the sparse true ones
def as_matrix(v):
    A = np.zeros((N, N))
    A[iu] = v
    return A + A.T

fig, ax = plt.subplots(1, 4, figsize=(13.5, 3.4), gridspec_kw=dict(width_ratios=[1, 1, 1, 1.3]), layout='constrained')
kw = dict(cmap='RdBu_r', vmin=-0.9, vmax=0.9)
for a, (mat, title) in zip(ax[:3], [(as_matrix(Jv_true), 'true couplings $J_{ij}$'),
                                    (as_matrix(corr_true), 'correlations $\\langle s_i s_j \\rangle_c$'),
                                    (as_matrix(learned[10_000]), 'learned $J_{ij}$, $M = 10^4$')]):
    im = a.imshow(mat, **kw)
    a.set_title(title, fontsize=11)
    a.set_xticks(range(0, N, 3)); a.set_yticks(range(0, N, 3))
    a.set_xlabel('spin $j$')
ax[0].set_ylabel('spin $i$')
fig.colorbar(im, ax=ax[:3], shrink=0.8, pad=0.02)

ax[3].loglog(sample_sizes, rms_predicted / np.sqrt(sample_sizes), 'k-', lw=1.8, label=r'Fisher information: $\propto 1/\sqrt{M}$')
ax[3].loglog(sample_sizes, rms_measured, 'o', color='steelblue', ms=7, label='learned from $M$ samples')
ax[3].set(xlabel='number of samples $M$', ylabel='rms error of $J_{ij}$', title='accuracy of the learned couplings')
ax[3].legend(fontsize=9)
ax[3].grid(True, which='both', ls=':', alpha=0.5)
plt.show()
```

Three things are worth reading off.

- **The couplings come back**, including the two long bonds and the sign of the antiferromagnetic one, and the pairs that are not coupled get values near zero.
- **Correlations are not couplings.** The middle panel is dense: spins two or three sites apart on the ring are correlated because their neighbors carry the correlation along, and the largest correlation between two uncoupled spins is 0.27. Reading interactions from the correlation matrix would invent bonds that do not exist. Learning the model separates direct from indirect effects.
- **The error falls as $1/\sqrt{M}$**, with the prefactor that the Fisher information predicts. The same matrix that gives the fluctuations and response functions of the model gives the error bars of its parameters: directions in which the model's averages respond weakly to a parameter are directions in which the data constrain that parameter poorly. At $M = 100$ the points lie above the line, because the Gaussian approximation is not yet accurate.

## Hidden units: the restricted Boltzmann machine

A model with pairwise couplings can match means and pair correlations and nothing more. Bars and stripes, the data set used below, shows the limit: every pixel is on half of the time and the structure is in the joint state of whole rows and columns. Adding three-body and four-body couplings by hand is hopeless, since their number grows as $N^3$ and $N^4$.

The alternative is to add spins that are not part of the data. A **restricted Boltzmann machine** (RBM) has visible units $v_i = \pm 1$, which represent the data, and hidden units $h_\mu = \pm 1$, coupled only across the two layers:

$$
E(\mathbf{v}, \mathbf{h}) = -\sum_i a_i v_i - \sum_\mu b_\mu h_\mu - \sum_{i, \mu} v_i\, W_{i\mu}\, h_\mu .
$$

It is an Ising model on a bipartite graph. What we care about is the distribution of the visible units alone, obtained by summing over the hidden ones. Each hidden unit sees a field $x_\mu = b_\mu + \sum_i W_{i\mu} v_i$ and contributes a factor $e^{x_\mu} + e^{-x_\mu}$:

$$
p(\mathbf{v}) = \frac{1}{Z} \sum_{\mathbf{h}} e^{-E(\mathbf{v}, \mathbf{h})}
= \frac{1}{Z} \exp\!\Big[ \sum_i a_i v_i + \sum_\mu \ln 2 \cosh\Big( b_\mu + \sum_i W_{i\mu} v_i \Big) \Big] .
$$

The exponent is minus an **effective energy** of the visible units, the same construction as the potential of mean force of the [lecture on fluids](../5_fluids/Intro2Fluids.md): degrees of freedom that are integrated out leave an effective interaction among those that remain. Expanding $\ln \cosh x = \tfrac{1}{2} x^2 - \tfrac{1}{12} x^4 + \dots$ for $b_\mu = 0$ shows what kind:

$$
E_{\rm eff}(\mathbf{v}) = -\sum_i a_i v_i - \frac{1}{2} \sum_{i, j} \Big( \sum_\mu W_{i\mu} W_{j\mu} \Big) v_i v_j + \frac{1}{12} \sum_\mu \Big( \sum_i W_{i\mu} v_i \Big)^4 - \dots
$$

- At second order the visible units are coupled by $J_{ij} = \sum_\mu W_{i\mu} W_{j\mu}$. This is the Hebb rule: a Hopfield network is what remains of an RBM whose hidden units are integrated out, with the weights of each hidden unit playing the role of a stored pattern.
- The higher orders are interactions among four, six and more visible units, all generated by pair couplings to the hidden layer. A hidden unit is a **feature**: it responds to a pattern across many visible units, and it couples all of them to each other.

### Sampling in blocks, and contrastive divergence

The bipartite structure pays off in sampling. With the visible units fixed, the hidden units do not interact with each other, so each is an independent two-state system in its field $x_\mu$, and the same holds with the roles exchanged:

$$
P(h_\mu = +1 \mid \mathbf{v}) = \frac{1}{1 + e^{-2 (b_\mu + \sum_i W_{i\mu} v_i)}},
\qquad
P(v_i = +1 \mid \mathbf{h}) = \frac{1}{1 + e^{-2 (a_i + \sum_\mu W_{i\mu} h_\mu)}} .
$$

A whole layer can be redrawn in one step, exactly, from its conditional distribution. Alternating between the layers is a Markov chain with $p(\mathbf{v}, \mathbf{h})$ as its stationary distribution (**block Gibbs sampling**), the heat-bath rule applied to half of the spins at once.

The learning rule has the same form as before,

$$
\Delta W_{i\mu} = \eta \left( \langle v_i h_\mu \rangle_{\rm data} - \langle v_i h_\mu \rangle_{\rm model} \right) ,
$$

where in the first average $\mathbf{v}$ is a data point and $h_\mu$ is drawn from $P(h_\mu \mid \mathbf{v})$, which costs nothing. The model average still needs equilibrium samples. **Contrastive divergence** (CD-$k$), introduced by Hinton in 2002, replaces them with the result of only $k$ block Gibbs steps started from the data. The chain does not reach equilibrium; it moves a little way from the data toward what the model prefers, and that displacement is used as the direction of the update. It is an approximation, and how good it is can be measured here.

```{code-cell} python
:tags: [hide-input]
def bars_and_stripes(L=4):
    '''All L x L images made of full columns (bars) or full rows (stripes), as rows of +-1.'''
    images = set()
    for bits in itertools.product([-1.0, 1.0], repeat=L):
        b = np.array(bits)
        images.add(tuple(np.tile(b, (L, 1)).ravel()))               # bars
        images.add(tuple(np.tile(b[:, None], (1, L)).ravel()))      # stripes
    return np.array(sorted(images))

data = bars_and_stripes(4)                                            # 30 images of 16 pixels
n_v, n_h = 16, 8
all_v = np.array(list(itertools.product([-1.0, 1.0], repeat=n_v)))  # all 65536 visible configurations
is_data = np.isin(all_v @ 2.0**np.arange(n_v), data @ 2.0**np.arange(n_v))

def log_p_unnormalized(v, a, b, W):
    '''ln of sum_h exp(-E(v, h)): minus the effective energy of the visible units.'''
    x = b + v @ W
    return v @ a + np.logaddexp(x, -x).sum(axis=1)

def exact_summary(a, b, W):
    '''Exact log-likelihood per image, probability of all v, and the total probability of the 30 valid images.'''
    f = log_p_unnormalized(all_v, a, b, W)
    lnZ = logsumexp(f)
    return log_p_unnormalized(data, a, b, W).mean() - lnZ, np.exp(f - lnZ), np.exp(logsumexp(f[is_data]) - lnZ)

def gibbs_step(v, a, b, W, rng):
    '''One block Gibbs step: redraw all hidden units given v, then all visible units given h.'''
    h = np.where(rng.random((len(v), len(b))) < expit(2 * (b + v @ W)), 1.0, -1.0)
    return np.where(rng.random(v.shape) < expit(2 * (a + h @ W.T)), 1.0, -1.0)

def train_rbm(k, n_epochs, eta, seed=0, every=50):
    '''Train an RBM on the bars-and-stripes images. k > 0: contrastive divergence with k Gibbs steps.
    k = 0: the exact gradient, with the model average computed by enumeration.'''
    rng = np.random.default_rng(seed)
    a, b, W = np.zeros(n_v), np.zeros(n_h), 0.05 * rng.standard_normal((n_v, n_h))
    history = []
    for epoch in range(n_epochs + 1):
        if epoch % every == 0:
            history.append((epoch, exact_summary(a, b, W)[0]))
        h_data = np.tanh(b + data @ W)                               # <h | v> for every data image
        if k == 0:                                                   # exact model average over all 65536 v
            f = log_p_unnormalized(all_v, a, b, W)
            pv = (np.exp(f - logsumexp(f))[:, None] * all_v).T
            h_all = np.tanh(b + all_v @ W)
            vh_model, v_model, h_model = pv @ h_all, pv.sum(axis=1), np.exp(f - logsumexp(f)) @ h_all
        else:                                                        # k block Gibbs steps away from the data
            v = data
            for step in range(k):
                v = gibbs_step(v, a, b, W, rng)
            h_k = np.tanh(b + v @ W)
            vh_model, v_model, h_model = v.T @ h_k / len(v), v.mean(0), h_k.mean(0)
        W += eta * (data.T @ h_data / len(data) - vh_model)          # data average minus model average
        a += eta * (data.mean(0) - v_model)
        b += eta * (h_data.mean(0) - h_model)
    return (a, b, W), np.array(history)

rbm = {'CD-1': train_rbm(1, 3000, 0.05), 'CD-10': train_rbm(10, 3000, 0.05), 'exact gradient': train_rbm(0, 600, 0.1, every=20)}
print(f'best possible log-likelihood per image: {-np.log(30):.2f}')
for name, (params, history) in rbm.items():
    ll, p_v, mass = exact_summary(*params)
    print(f'{name:15s}: log-likelihood {ll:6.2f},  probability on the 30 valid images {mass:.2f},  '
          f'least likely valid image {30 * p_v[is_data].min():.3f} x 1/30')
```

The data are the 30 bars-and-stripes images of $4 \times 4$ pixels. A model that learned them perfectly would give each a probability of $1/30$ and a log-likelihood of $-\ln 30 = -3.40$ per image. Because 16 visible units have only 65 536 configurations, the partition function, and with it the exact log-likelihood, can be computed at any moment of the training. For a model of realistic size this number is not available, which is one reason why training such models is delicate.

```{code-cell} python
:tags: [hide-input]
# fig: eb_rbm_training
# Exact log-likelihood of an RBM during training with CD-1, CD-10 and the exact gradient, and the learned features
fig = plt.figure(figsize=(12.5, 4.0))
gs = fig.add_gridspec(2, 6, width_ratios=[4.2, 0.5, 1, 1, 1, 1])
a0 = fig.add_subplot(gs[:, 0])
for name, col in [('CD-1', 'darkorange'), ('CD-10', 'steelblue'), ('exact gradient', 'k')]:
    hist = rbm[name][1]
    a0.semilogx(hist[1:, 0], hist[1:, 1], '-', color=col, lw=1.9, label=name)
a0.axhline(-np.log(30), color='crimson', ls='--', lw=1.2)
a0.text(22, -np.log(30) + 0.12, r'best possible: $-\ln 30$', color='crimson', fontsize=10)
a0.set(xlabel='training step', ylabel='exact log-likelihood per image', ylim=(-8, -3), xlim=(20, 3000),
       title='learning bars and stripes, 8 hidden units')
a0.legend(fontsize=9, loc='lower center')
a0.grid(True, which='both', ls=':', alpha=0.5)

W_show = rbm['CD-10'][0][2]
wmax = np.abs(W_show).max()
for mu in range(n_h):
    a = fig.add_subplot(gs[mu // 4, 2 + mu % 4])
    a.imshow(W_show[:, mu].reshape(4, 4), cmap='RdBu_r', vmin=-wmax, vmax=wmax)
    a.set_xticks([]); a.set_yticks([])
    a.set_title(rf'$W_{{i\mu}}$, $\mu = {mu + 1}$', fontsize=9)
fig.tight_layout()
plt.show()
```

- **The exact gradient** (600 steps, with twice the step size of the other two) climbs steadily toward the bound. It is affordable only because the system is tiny.
- **CD-10** stays close to it at a small fraction of the cost per step.
- **CD-1** learns at first, and then its log-likelihood falls while training continues. A single Gibbs step stays close to the data, so the model is corrected near the data and left unchecked elsewhere. It ends up with 95% of its probability on valid images, as CD-10 does, but distributed very unequally among them: the least likely valid image has almost no probability at all. Samples from this model look fine, and only the exact likelihood exposes the failure.
- **The weights** of the hidden units, on the right, are largest along single rows and columns. Each hidden unit has learned a feature of the images, and none of them was told what a bar or a stripe is.

A trained model can generate. Start block Gibbs chains from random noise, run them, and look at what they produce.

```{code-cell} python
:tags: [hide-input]
a, b, W = rbm['CD-10'][0]
rng_gen = np.random.default_rng(11)
v = rng_gen.choice([-1.0, 1.0], size=(2000, n_v))                   # 2000 chains started from noise
for step in range(3000):
    v = gibbs_step(v, a, b, W, rng_gen)

codes = data @ 2.0**np.arange(n_v)
valid = np.isin(v @ 2.0**np.arange(n_v), codes)
print(f'valid bars-and-stripes images among the generated samples: {valid.mean():.3f}')
print(f'exact probability of the valid images in the model:        {exact_summary(a, b, W)[2]:.3f}')
print(f'the same for uniformly random pixels:                      {30 / 2**16:.4f}')
```

```{code-cell} python
:tags: [hide-input]
# fig: eb_rbm_samples
# Training images (top) and images generated by block Gibbs sampling from the trained RBM (bottom)
fig, ax = plt.subplots(2, 12, figsize=(12, 2.6))
show = np.random.default_rng(2).choice(len(data), 12, replace=False)
for k in range(12):
    ax[0, k].imshow(data[show[k]].reshape(4, 4), cmap='Greys', vmin=-1, vmax=1)
    ax[1, k].imshow(v[k].reshape(4, 4), cmap='Greys', vmin=-1, vmax=1)
    for a_ in ax[:, k]:
        a_.set_xticks([]); a_.set_yticks([])
    for side in ax[1, k].spines.values():
        side.set_color('seagreen' if valid[k] else 'crimson')
        side.set_linewidth(2.5)
ax[0, 0].set_ylabel('data', fontsize=10)
ax[1, 0].set_ylabel('generated', fontsize=10)
fig.suptitle('generated images: green frame = a valid bars-and-stripes image, red frame = not', fontsize=10)
fig.tight_layout()
plt.show()
```

The fraction of valid images among the samples agrees with the exact probability of the valid images in the model to within the sampling error of 2000 chains, which checks the sampler against enumeration. A uniformly random image is valid less than once in two thousand tries.

## What these models are used for

- **The 2024 Nobel Prize in Physics** was awarded to John Hopfield and Geoffrey Hinton for the work described in this lecture, the associative memory of 1982 and the Boltzmann machine of 1985. Both came directly out of the statistical mechanics of spin systems.
- **Protein sequences.** The members of a protein family are thousands of sequences that fold into the same structure. Two residues in contact must stay compatible, so a mutation at one position is often compensated at the other, and the columns of the sequence alignment are correlated. But correlations are not contacts, for the reason seen in the ring of ten spins. **Direct coupling analysis** solves the inverse problem for a Potts model, the generalization of the Ising model in which each position takes one of 21 states (20 amino acids and a gap), and the pairs with the strongest inferred couplings are, to a large extent, pairs in spatial contact. This made it possible to predict residue contacts from sequences alone with useful accuracy. The same inverse Ising approach has been applied to the firing patterns of neurons and to the flight directions in flocks of birds.
- **Generative models.** An RBM is a generative model: it assigns a probability to every configuration and can produce new ones. Stacks of RBMs were used to pretrain deep networks in the mid-2000s, at the start of the current wave of deep learning. Modern generative models avoid the partition function by other means, and they are the subject of the [last lecture](04_generative.md). The approximate treatment of hidden variables returns in the [lecture on variational inference](03_variational.md).
- **Modern associative memories.** Replacing the quadratic energy of the Hopfield network by a steeper function of the overlaps raises the capacity far above $0.14\,N$, and the update rule of the continuous version of such a network has the same form as the attention operation of transformer networks.

## Takeaways

- **An Ising model can be a model of data.** The energy function $E(\mathbf{s}) = -\tfrac{1}{2}\sum J_{ij} s_i s_j - \sum h_i s_i$ is the same as for a magnet. The direction of the question is reversed: configurations are given, couplings are wanted.
- **A Hopfield network stores memories as energy minima.** With Hebbian couplings the energy is $-\tfrac{N}{2} \sum_\mu m_\mu^2$, asynchronous updates can only lower it, and recall is a descent into the nearest minimum.
- **Capacity is limited by crosstalk.** The other patterns act as Gaussian noise of variance $\alpha = P/N$ on every spin, and retrieval breaks down collectively at $\alpha_c \approx 0.138$. Mixtures of patterns are spurious minima.
- **A memory is a ferromagnetic phase.** The overlap obeys $m = \tanh(\beta m)$, mean-field theory is exact, and the memory melts at $T_c = 1$; shallow spurious states melt earlier.
- **Learning is moment matching.** The gradient of the log-likelihood is a data average minus a model average. The log-likelihood is concave, and its curvature, the Fisher information, gives the error bars. The model average is the expensive part.
- **Hidden units buy expressive power.** Summing over them generates interactions of all orders among the visible units. In an RBM each layer can be sampled exactly given the other, and contrastive divergence trades accuracy for speed.

## Problems

1. **Order of the updates matters.** (a) For a network of two neurons with $J_{12} = J_{21} = 1$, list the four configurations, their energies and the fixed points of the asynchronous dynamics. (b) Now update both neurons at the same time, each using the old value of the other. Show that the network started in $(+1, -1)$ never settles, and say which step of the proof that the energy cannot increase fails. (c) Repeat the proof for asynchronous updates with a nonzero diagonal, $J_{ii} = w$, and show that the energy can increase when $w < 0$. (d) Give an example of couplings with $J_{12} \neq J_{21}$ for which asynchronous updates cycle forever.

2. **Capacity without errors.** The capacity $\alpha_c \approx 0.138$ allows a few percent of wrong bits. Demand instead that a stored pattern be exactly stable. (a) Use the asymptotic form $\tfrac{1}{2} \operatorname{erfc}(z) \approx e^{-z^2} / (2 z \sqrt{\pi})$ and the condition $N P_{\rm error} < 1$ to show that a given pattern is stable in all of its bits only if $P \lesssim N / (2 \ln N)$, to leading order. (b) Show that requiring all $P$ patterns to be stable gives $P \lesssim N / (4 \ln N)$. (c) Evaluate both bounds for $N = 100$ and $N = 10^4$ and compare with $0.138\,N$. (d) Explain in two sentences why a memory that tolerates a small fraction of errors can store so many more patterns.

3. **One pattern is a ferromagnet.** (a) Show with the change of variables $\sigma_i = \xi_i s_i$ that the partition function of a Hopfield network with one stored pattern does not depend on the pattern. (b) Expand $m = \tanh(m / T)$ just below $T_c = 1$ and show that $m \approx \sqrt{3 (1 - T)}$. Which critical exponent is this, and where did it appear before in the course? (c) Write a Glauber simulation of the network with one stored pattern for $N = 250$, $1000$ and $4000$, and plot $\langle |m| \rangle$ against $T$ together with the solution of $m = \tanh(m/T)$. Verify the code yourself in two ways: at $T = 0.5$ the result must agree with the mean-field value to within its statistical error for the largest $N$, and at $T = 1.5$ the value of $\langle m^2 \rangle$ must be close to $1 / [N (1 - 1/T)]$, the Gaussian fluctuation of the high-temperature phase. Derive that last formula from the mean-field free energy.

4. **Correlations are not couplings.** (a) For two spins with coupling $J$ and no fields, show that $\langle s_1 s_2 \rangle = \tanh J$, so that the inverse problem is solved by $J = \operatorname{artanh} \langle s_1 s_2 \rangle$. (b) For an open chain of three spins with couplings $J_{12}$ and $J_{23}$ and $J_{13} = 0$, show that $\langle s_1 s_3 \rangle = \tanh J_{12} \tanh J_{23}$. A naive reading of the correlations would report a bond between 1 and 3. (c) Replace the exact model averages in the ten-spin example of this page by Metropolis sampling, and learn the couplings from $M = 10^4$ samples. Verify the result against the exact learner of this page, using the same data. Then find out how long the Monte Carlo runs must be for the difference between the two answers to drop below the statistical error predicted by the Fisher information, and explain what limits the accuracy when the runs are too short.

5. **One hidden unit.** Consider an RBM with $n$ visible units, one hidden unit, $a_i = 0$ and $b = 0$. (a) Sum over the hidden unit and write the effective energy of the visible units. (b) For small weights show that it is a Hopfield network storing a single pattern, and identify the pattern and the temperature in terms of $W_i$. (c) Verify the block Gibbs conditional $P(h = +1 \mid \mathbf{v})$ directly from the joint distribution. (d) Train an RBM with 6 hidden units on the 14 bars-and-stripes images of $3 \times 3$ pixels with CD-1 and CD-10. Check the code against exact results: the log-likelihood computed by enumerating the 512 visible configurations can never exceed $-\ln 14$, the probabilities of all 512 configurations must sum to one, and the frequencies of the images generated by long Gibbs chains must agree with their exact probabilities within sampling error.

## References

- J. J. Hopfield, *Neural networks and physical systems with emergent collective computational abilities*, Proc. Natl. Acad. Sci. USA **79**, 2554 (1982).
- D. J. Amit, H. Gutfreund and H. Sompolinsky, *Storing infinite numbers of patterns in a spin-glass model of neural networks*, Phys. Rev. Lett. **55**, 1530 (1985).
- D. H. Ackley, G. E. Hinton and T. J. Sejnowski, *A learning algorithm for Boltzmann machines*, Cognitive Science **9**, 147 (1985).
- G. E. Hinton, *Training products of experts by minimizing contrastive divergence*, Neural Computation **14**, 1771 (2002).
- M. Weigt, R. A. White, H. Szurmant, J. A. Hoch and T. Hwa, *Identification of direct residue contacts in protein–protein interaction by message passing*, Proc. Natl. Acad. Sci. USA **106**, 67 (2009).
- J. Hertz, A. Krogh and R. G. Palmer, *Introduction to the Theory of Neural Computation* (Addison-Wesley, 1991).
- D. J. C. MacKay, *Information Theory, Inference, and Learning Algorithms* (Cambridge University Press, 2003), chapters 42 and 43.
- P. Mehta et al., *A high-bias, low-variance introduction to machine learning for physicists*, Phys. Rep. **810**, 1 (2019).
