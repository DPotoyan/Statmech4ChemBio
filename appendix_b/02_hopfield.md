---
kernelspec:
  name: python3
  display_name: Python 3
---

# B2. Hopfield Networks: Memories as Energy Minima

[Slides for this lecture](https://dpotoyan.github.io/Statmech4ChemBio/slides/appendix_b/02_hopfield.html)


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

:::{note} **What you need to know**

- A **Hopfield network** is an Ising model in which every spin is coupled to every other. Its couplings are written down from a set of patterns by the **Hebb rule**, so that each pattern becomes a minimum of the energy.
- Recall is a descent in energy. Aligning one spin at a time with its local field can only lower the energy, so a damaged pattern relaxes to the stored one. The memory is **content-addressable**.
- The other patterns act on each spin as Gaussian noise, the **crosstalk**, of variance $\alpha = P/N$. A network of $N$ neurons stores about $0.138\,N$ random patterns and fails abruptly above that **capacity**.
- A memory is a ferromagnetic phase. The overlap with a pattern obeys the mean-field equation $m = \tanh(\beta m)$, which is exact here, and the memory melts at $T_c = 1$. The free energy of the overlap is its large deviation rate function.
- Mixtures of patterns are **spurious** minima, shallower than the memories. A little thermal noise removes them first.
- **Dense associative memories** replace the quadratic energy by a steeper one and store exponentially many patterns. Their update rule is the **attention** operation of transformer networks.

:::

### A memory that needs no address

A hard disk returns a file when it is given the address of the file. A brain works differently. A few notes recall a whole song, and a blurred face is still recognized. Such a memory is **content-addressable**: given a part of a pattern, or a damaged copy, it returns the whole.

In 1982 John Hopfield pointed out that a physical system with many stable states does this without any design. Started near one of its stable states, it relaxes into it. The task is then to build an energy function whose minima are the patterns to be remembered. The figure shows the result for a network of 100 spins that stores four pictures.

```{code-cell} python
:tags: [hide-input]
from numba import njit
from scipy.special import erfc
from scipy.optimize import brentq

rng = np.random.default_rng(1)

PICTURES = {
    "C": ["..########", ".#########", "###.......", "###.......", "###.......",
          "###.......", "###.......", "###.......", ".#########", "..########"],
    "X": ["###....###", "####..####", ".########.", "..######..", "...####...",
          "...####...", "..######..", ".########.", "####..####", "###....###"],
    "T": ["##########", "##########", "##########", "...####...", "...####...",
          "...####...", "...####...", "...####...", "...####...", "...####..."],
    "+": ["...####...", "...####...", "...####...", "##########", "##########",
          "##########", "##########", "...####...", "...####...", "...####..."],
}
pictures = np.array([[1.0 if ch == "#" else -1.0 for row in rows for ch in row] for rows in PICTURES.values()])

def hebb(xi):
    """Hopfield couplings J_ij = (1/N) sum_mu xi_i xi_j for the patterns in the rows of xi."""
    P, N = xi.shape
    J = xi.T @ xi / N
    np.fill_diagonal(J, 0.0)
    return J

def energy(J, s):
    return -0.5 * s @ J @ s

def recall_trace(J, xi, s0, n_updates, rng):
    """Zero-temperature recall, one random spin at a time, recording the energy and the overlaps."""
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

J = hebb(pictures)
rng_demo = np.random.default_rng(5)
target = 1                                               # the X
s0 = pictures[target].copy()
s0[rng_demo.choice(100, 30, replace=False)] *= -1        # flip 30 of the 100 pixels
E_tr, m_tr, snaps = recall_trace(J, pictures, s0, 300, rng_demo)

print(f"overlap with X: {m_tr[0, target]:.2f} at the start, {m_tr[-1, target]:.2f} after 3 sweeps")
print(f"energy: {E_tr[0]:.2f} at the start, {E_tr[-1]:.2f} at the end, largest increase in one update: {np.diff(E_tr).max():.2f}")
```

```{code-cell} python
:tags: [hide-input]
# fig: eb_recall
# Recall of a stored picture from a corrupted copy: snapshots, energy and overlaps against the number of updates
fig = plt.figure(figsize=(13, 4.3), layout="constrained")
gs = fig.add_gridspec(2, 7, width_ratios=[1, 1, 1, 1, 0.05, 1.9, 1.9])
kw = dict(cmap="Greys", vmin=-1, vmax=1)
for k, name in enumerate(PICTURES):
    a = fig.add_subplot(gs[0, k])
    a.imshow(pictures[k].reshape(10, 10), **kw)
    a.set_title(f"stored: {name}", fontsize=11)
    a.set_xticks([]); a.set_yticks([])
    for sp in a.spines.values(): sp.set_visible(True)
for k, n in enumerate(snaps):
    a = fig.add_subplot(gs[1, k])
    a.imshow(snaps[n].reshape(10, 10), **kw)
    a.set_title("30 pixels flipped" if n == 0 else f"{n} updates", fontsize=11)
    a.set_xticks([]); a.set_yticks([])
    for sp in a.spines.values(): sp.set_visible(True)

a = fig.add_subplot(gs[:, 5])
a.step(np.arange(len(E_tr)), E_tr, where="post", color=TEAL)
a.set(xlabel="single-spin updates", ylabel="energy $E$")

a = fig.add_subplot(gs[:, 6])
for k, name in enumerate(PICTURES):
    if k != target:
        a.plot(m_tr[:, k], lw=1.4, color=GRAY)
a.plot(m_tr[:, target], color=CARDINAL)
a.text(60, 0.86, "X", color=CARDINAL, ha="center")
a.text(150, 0.45, "C, T, +", color="k", ha="center")
a.set(xlabel="single-spin updates", ylabel=r"overlap $m_\mu$", ylim=(-0.6, 1.05))
plt.show()
```

Fig. Top row: the four stored pictures of $10 \times 10$ pixels. Bottom row: the network started from the letter X with 30 of its 100 pixels flipped, and after 50, 100 and 300 single-spin updates. Right: the energy (teal) and the overlap with X (red) and with the other three pictures (gray) during the recall.

- **The network restores the picture in about three sweeps.** It was never told which picture to restore.
- **The energy never increases.** The damaged copy lies in the basin of attraction of X, and the dynamics slides to the bottom.
- **This is pattern completion**, the same computation as an error-correcting code.

The lecture answers three questions.

- **How are patterns turned into energy minima?** By a rule for the couplings that uses only pairs of spins.
- **How many patterns fit?** The patterns disturb each other, and beyond a sharp limit the memory is lost.
- **What does temperature do to a memory?** The answer is the mean-field theory of Lecture 4.4, which is exact here.

### The Ising model turned around

In [Lecture 4.1](../4_ising/00_phase_transitions.md) the Ising model was a model of matter. The couplings were given, one number $J$ for every pair of neighbors, and the work was to find which configurations they produce. This lecture and the next ask the opposite question. The configurations are given. They may be black-and-white pictures, the firing patterns of neurons or aligned protein sequences. Which couplings would make an Ising model produce them? The model has one coupling for every pair of spins and one field for every spin:

$$
E(\mathbf{s}) = -\frac{1}{2} \sum_{i \neq j} J_{ij}\, s_i s_j - \sum_i h_i s_i
\qquad
p(\mathbf{s}) = \frac{e^{-\beta E(\mathbf{s})}}{Z}
\qquad s_i = \pm 1
$$

Here $J_{ij} = J_{ji}$, and the factor $\tfrac{1}{2}$ compensates for counting every pair twice. The lattice model of Lecture 4.1 is the special case $J_{ij} = J$ for neighbors and zero otherwise.

| | Statistical mechanics | Learning |
|:--|:--|:--|
| Given | couplings $J_{ij}$, fields $h_i$ | configurations, the data |
| Wanted | configurations and their averages | couplings $J_{ij}$, fields $h_i$ |
| Hard part | sampling $e^{-\beta E}/Z$ | the same sampling, repeated at every step of learning |

```{code-cell} python
:tags: [hide-input]
# fig: eb_networks
# Two Ising models: a lattice with one coupling between neighbors, and a network with a coupling for every pair
fig, ax = plt.subplots(1, 2, figsize=(8.4, 3.4))
for i in range(4):
    for j in range(4):
        if i < 3: ax[0].plot([i, i + 1], [j, j], color=GRAY, lw=1.4, zorder=1)
        if j < 3: ax[0].plot([i, i], [j, j + 1], color=GRAY, lw=1.4, zorder=1)
gx, gy = np.meshgrid(range(4), range(4))
ax[0].scatter(gx, gy, s=260, color=TEAL, edgecolor="k", zorder=2)
ax[0].text(1.5, -0.9, "magnet: one $J$, neighbors only", ha="center")

ang = np.linspace(0, 2 * np.pi, 9)[:-1] + np.pi / 8
px, py = 1.5 * np.cos(ang) + 1.5, 1.5 * np.sin(ang) + 1.5
for i in range(8):
    for j in range(i):
        ax[1].plot([px[i], px[j]], [py[i], py[j]], color=GRAY, lw=1.0, zorder=1)
ax[1].scatter(px, py, s=260, color=TEAL, edgecolor="k", zorder=2)
ax[1].text(1.5, -0.9, "network: a $J_{ij}$ for every pair", ha="center")
for a in ax:
    a.axis("off")
    a.set_aspect("equal")
    a.set(xlim=(-0.6, 3.6), ylim=(-1.2, 3.5))
fig.tight_layout()
plt.show()
```

Fig. Left: the Ising model of a magnet, with one coupling between neighbors on a lattice. Right: a network of binary units with a separate coupling for every pair.

- **A Hopfield network writes the couplings down by hand**, with a rule that turns a chosen set of configurations into energy minima. It is a model of memory, and the subject of this lecture.
- **A Boltzmann machine finds the couplings by maximum likelihood**, so that $p(\mathbf{s})$ is as close as possible to the distribution of the data. It is a model of a probability distribution, and the subject of [Appendix B3](03_boltzmann_machines.md).

### Hebbian couplings

Let the patterns be $P$ configurations $\boldsymbol{\xi}^1, \dots, \boldsymbol{\xi}^P$ of $N$ spins, $\xi_i^\mu = \pm 1$. The **overlap** of a configuration with pattern $\mu$ is $m_\mu = \tfrac1N\sum_i\xi_i^\mu s_i$. It is $+1$ when $\mathbf{s}$ is the pattern, $-1$ when it is its negative and close to zero when the two are unrelated.

:::{important} **The Hopfield network**

$$
J_{ij} = \frac{1}{N} \sum_{\mu = 1}^{P} \xi_i^\mu\, \xi_j^\mu
\qquad\Longrightarrow\qquad
E(\mathbf{s}) = -\frac{N}{2} \sum_{\mu} m_\mu^2(\mathbf{s}) + \frac{P}{2}
$$

- $J_{ij}$: the **Hebb rule**, for $i \ne j$, with $J_{ii} = 0$ and no fields. Two spins are coupled ferromagnetically if they agree in most patterns and antiferromagnetically if they disagree.
- $m_\mu(\mathbf{s}) = \tfrac1N\sum_i\xi_i^\mu s_i$: the overlap of the configuration with pattern $\mu$.
- The energy is low when the configuration has a large overlap with some pattern.

:::

- **The rule is local.** The coupling between $i$ and $j$ depends only on what $i$ and $j$ do. In neuroscience this is Hebb's hypothesis that neurons that fire together wire together.
- **One pattern is a ferromagnet.** Changing variables to $\sigma_i = \xi_i s_i$ turns the energy into $-\tfrac{1}{2N} \sum_{i \neq j} \sigma_i \sigma_j$, a ferromagnet in which every spin is coupled equally to every other. The stored pattern is the state with all spins up, seen in a different gauge, and $m$ is its magnetization.
- **The energy does not change when all spins are flipped**, so the negative of every pattern is a minimum too.

:::{tip} **Going further: the energy in terms of overlaps**
:class: dropdown

**Step 1: insert the couplings.** With no fields and $J_{ii} = 0$,

$$
E = -\frac12\sum_{i\ne j}J_{ij}s_is_j = -\frac{1}{2N}\sum_\mu\sum_{i\ne j}\xi_i^\mu s_i\,\xi_j^\mu s_j
$$

**Step 2: complete the double sum.** Add and subtract the terms with $i = j$. Each of them is $(\xi_i^\mu s_i)^2 = 1$:

$$
\sum_{i\ne j}\xi_i^\mu s_i\,\xi_j^\mu s_j = \Big(\sum_i\xi_i^\mu s_i\Big)^2 - N = N^2m_\mu^2 - N
$$

**Step 3: collect.**

$$
E = -\frac{1}{2N}\sum_\mu\big(N^2m_\mu^2 - N\big) = -\frac N2\sum_\mu m_\mu^2 + \frac P2
$$

- The energy depends on the $2^N$ configurations only through the $P$ overlaps. The overlaps are the order parameters of the network, as the magnetization is for a magnet.
- A stored pattern has $m_\mu = 1$ for itself. If the patterns are random, its overlaps with the others are of order $1/\sqrt N$, so its energy is close to $-N/2$.
:::

:::{note} **Example: two patterns in four neurons**

A network of four neurons stores $\boldsymbol\xi^1 = (+,+,+,+)$ and $\boldsymbol\xi^2 = (+,+,-,-)$. Find the couplings, the energy of the two patterns, and what the network does when it is started in $(+,+,+,-)$.

**Solution.** Each coupling is $J_{ij} = \tfrac14(\xi_i^1\xi_j^1 + \xi_i^2\xi_j^2)$. Neurons 1 and 2 agree in both patterns, and so do 3 and 4. Every other pair agrees in one pattern and disagrees in the other:

$$
J_{12} = J_{34} = \tfrac12 \qquad J_{13} = J_{14} = J_{23} = J_{24} = 0
$$

$$
E = -\tfrac12\,(s_1s_2 + s_3s_4)
$$

Both patterns have $E = -1$, the lowest value there is, and so do their negatives. The start $(+,+,+,-)$ has $E = 0$ and lies at the same distance from both patterns. If neuron 4 is updated first, its local field $J_{43}s_3 = +\tfrac12$ turns it up and the network recalls $\boldsymbol\xi^1$. If neuron 3 is updated first, its field $J_{34}s_4 = -\tfrac12$ turns it down and the network recalls $\boldsymbol\xi^2$.
:::

### Dynamics that can only go downhill

The network recalls a pattern by a simple dynamics. Pick a spin at random and align it with its **local field**, the field that all the other spins exert on it.

:::{important} **Recall is a descent in energy**

$$
s_i \leftarrow \operatorname{sign}(h_i)
\qquad h_i = \sum_{j} J_{ij}\, s_j
$$

$$
\Delta E = -2\,|h_i| < 0 \quad \text{if the spin flips}
$$

- $h_i$: the local field on spin $i$. A spin whose local field is zero is left alone.
- An update leaves the energy unchanged if the spin was already aligned and lowers it if the spin flips.
- The dynamics stops in a configuration in which every spin is aligned with its local field. This is a local minimum of the energy with respect to single spin flips.

:::

This is the Metropolis or Glauber dynamics of [Lecture 4.3](../4_ising/02_MCMC.md) at zero temperature: only downhill moves are accepted.

:::{tip} **Going further: why the energy cannot increase**
:class: dropdown

**Step 1: collect the terms that contain $s_i$.** The pair $(i, j)$ appears twice in the double sum, as $J_{ij}s_is_j$ and as $J_{ji}s_js_i$. With symmetric couplings the two are equal and cancel the factor $\tfrac12$:

$$
E = -s_i\sum_{j\ne i}J_{ij}s_j + (\text{terms without } s_i) = -s_ih_i + \dots
$$

**Step 2: the local field does not contain $s_i$.** This needs $J_{ii} = 0$. So when the update changes $s_i$ to $s_i'$, the field $h_i$ stays the same and

$$
\Delta E = -(s_i' - s_i)\,h_i
$$

**Step 3: insert the rule.** If the spin was aligned, $s_i' = s_i$ and $\Delta E = 0$. If it flips, $s_i' = \operatorname{sign}(h_i) = -s_i$, so $s_i' - s_i = 2\operatorname{sign}(h_i)$ and

$$
\Delta E = -2\operatorname{sign}(h_i)\,h_i = -2\,|h_i|
$$

**Step 4: the descent must end.** The energy is bounded from below and there are finitely many configurations, so only finitely many flips can occur.

- The energy is a **Lyapunov function** of the dynamics. The proof used two properties of the couplings: $J_{ij} = J_{ji}$ and $J_{ii} = 0$.
- With asymmetric couplings there is no energy function, and the network can cycle forever. Problem 1 gives an example in which the spins are updated at the same time.
:::

Recall is not guaranteed. With 30 of 100 pixels flipped the starting point sometimes lies in the basin of a different minimum, and how often depends on the picture.

```{code-cell} python
:tags: [hide-input]
@njit
def run_network(J, s, T, n_sweeps, seed):
    """Asynchronous dynamics of N spins with couplings J at temperature T (T = 0: align with the local field).
    One sweep is N single-spin updates. Returns the final configuration."""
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

print("overlaps between the four pictures:")
print(np.round(pictures @ pictures.T / 100, 2))
rng_recall = np.random.default_rng(6)
for name, picture in zip(PICTURES, pictures):
    restored = 0
    for trial in range(300):
        damaged = picture.copy()
        damaged[rng_recall.choice(100, 30, replace=False)] *= -1
        restored += np.array_equal(run_network(J, damaged, 0.0, 20, trial), picture)
    print(f"{name}: restored exactly in {restored / 300:4.0%} of 300 trials")
```

The pictures are not orthogonal. Their overlaps reach 0.3, and the pictures that overlap most with the others are restored least often. The next section explains why.

### Capacity: the crosstalk between patterns

How many patterns can be stored? Put the network exactly in pattern 1 and ask whether spin $i$ is stable. Its local field, multiplied by the value that the spin should keep, splits into two parts.

:::{important} **Signal, crosstalk and capacity**

$$
\xi_i^1 h_i = 1 + C_i
\qquad
\langle C_i^2\rangle = \frac PN \equiv \alpha
$$

$$
P_{\rm error} = \frac{1}{2} \operatorname{erfc}\!\left( \frac{1}{\sqrt{2 \alpha}} \right)
\qquad
\alpha_c \approx 0.138
$$

- The **signal** 1 comes from pattern 1 itself and holds the spin in place.
- $C_i$: the **crosstalk** from all the other patterns. For random patterns it is Gaussian with the mean zero and the variance $\alpha$. The spin is stable as long as $C_i > -1$.
- $\alpha = P/N$: the **load**, the number of patterns per neuron. Only this ratio matters.
- $P_{\rm error}$: the probability that a given bit of a stored pattern is unstable.
- $\alpha_c$: the **capacity**. Above it the stored patterns are no longer close to any minimum.

:::

:::{tip} **Going further: the crosstalk and its statistics**
:class: dropdown

**Step 1: the local field in pattern 1.** Set $s_j = \xi_j^1$ and insert the Hebb rule:

$$
h_i = \sum_{j\ne i}J_{ij}\xi_j^1 = \frac1N\sum_{j\ne i}\sum_\mu\xi_i^\mu\xi_j^\mu\xi_j^1
$$

**Step 2: separate pattern 1 from the others.** In the term with $\mu = 1$ every $\xi_j^1\xi_j^1$ equals 1. Multiply by $\xi_i^1$:

$$
\xi_i^1h_i = \frac{N - 1}{N} + \frac1N\sum_{\mu\ne1}\sum_{j\ne i}\xi_i^1\xi_i^\mu\,\xi_j^\mu\xi_j^1 = 1 + C_i
$$

up to a correction of order $1/N$.

**Step 3: count the terms.** For random, independent patterns each term of $C_i$ is $\pm1/N$ with equal probability, and the terms are independent. There are $(P - 1)(N - 1)$ of them, so by the central limit theorem of [Lecture 1.3](../1_stats/RandomWalk.md) the crosstalk is Gaussian with

$$
\langle C_i\rangle = 0
\qquad
\langle C_i^2\rangle = \frac{(P - 1)(N - 1)}{N^2} \approx \frac PN = \alpha
$$

**Step 4: the weight of the tail.** The bit is unstable when $C_i < -1$:

$$
P_{\rm error} = \int_{-\infty}^{-1}\frac{e^{-C^2/2\alpha}}{\sqrt{2\pi\alpha}}\,dC = \frac12\operatorname{erfc}\Big(\frac{1}{\sqrt{2\alpha}}\Big)
$$

- **This is a signal-to-noise argument for the first step.** Once a few bits flip, the overlap drops, the signal weakens and more bits become unstable. Below $\alpha_c$ the avalanche stops after a few percent of the bits. Above it the avalanche does not stop.
- **The value of $\alpha_c$ needs more than this argument.** The crosstalk is frozen disorder, as in a spin glass. Amit, Gutfreund and Sompolinsky computed the free energy with the replica method in 1985 and found $\alpha_c \approx 0.138$.
- **Correlated patterns interfere more than random ones**, because their crosstalk terms do not average to zero.
:::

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
    print(f"alpha = {alpha}: variance of the crosstalk {crosstalk[alpha].var():.3f},  "
          f"unstable bits {measured[alpha]:.4f} (Gaussian tail {p_error(alpha):.4f})")
```

```{code-cell} python
:tags: [hide-input]
# fig: eb_crosstalk
# Crosstalk from the other patterns is Gaussian with variance alpha = P/N; a bit is unstable when it is below -1
fig, ax = plt.subplots(1, 2, figsize=(11, 3.9))
c = np.linspace(-2.2, 2.2, 400)
for alpha, col, xy in [(0.1, TEAL, (0.38, 1.0)), (0.3, ORANGE, (0.95, 0.3))]:
    ax[0].hist(crosstalk[alpha], bins=80, range=(-2.2, 2.2), density=True, color=col, alpha=0.4)
    ax[0].plot(c, np.exp(-c**2 / (2 * alpha)) / np.sqrt(2 * np.pi * alpha), color=col, lw=1.8)
    ax[0].text(*xy, rf"$\alpha = {alpha}$", color=col)
ax[0].axvspan(-2.2, -1, color=CARDINAL, alpha=0.12, lw=0)
ax[0].axvline(-1, color=CARDINAL, lw=1.2)
ax[0].text(-2.1, 0.75, "bit\nflips", color=CARDINAL)
ax[0].set(xlabel="crosstalk $C_i$", ylabel="density", xlim=(-2.2, 2.2))

a_grid = np.linspace(0.06, 0.52, 200)
ax[1].semilogy(a_grid, p_error(a_grid), color=CARDINAL, label=r"$\frac{1}{2}\,\mathrm{erfc}\,(1/\sqrt{2\alpha})$")
ax[1].semilogy(loads, [measured[a] for a in loads], "o", color=TEAL, ms=6, label="measured")
ax[1].axvline(0.138, color=GRAY, ls="--", lw=1.2)
ax[1].text(0.145, 1.2e-4, r"$\alpha_c \approx 0.138$", color="k")
ax[1].set(xlabel=r"load $\alpha = P/N$", ylabel="fraction of unstable bits", ylim=(5e-5, 0.3))
ax[1].legend(loc="lower right")
fig.tight_layout()
plt.show()
```

Fig. Left: histograms of the crosstalk on every bit of every stored pattern in a network of 1000 neurons, at two loads, with Gaussians of the variance $\alpha$ (lines). Bits in the shaded region flip. Right: the fraction of unstable bits against the load, measured (dots) and from the Gaussian tail (red).

- **The crosstalk is Gaussian with the variance $\alpha$**, as the central limit theorem predicts.
- **The fraction of unstable bits rises steeply with the load**, from $8\times10^{-4}$ at $\alpha = 0.1$ to 3% at $\alpha = 0.3$.

The simulation below starts the network exactly in a stored pattern, lets it relax, and records the overlap that is left.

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
    print(f"alpha = {a_:.2f}:  overlap after relaxation = {m_:.3f}")
```

```{code-cell} python
:tags: [hide-input]
# fig: eb_capacity
# Overlap with a stored pattern after relaxation, against the load: retrieval is lost near alpha_c = 0.138
fig, ax = plt.subplots(figsize=(7.2, 4.1))
for N, col in [(500, "#9fd0dd"), (1000, "#2a90ac"), (2000, "#0a4f63")]:
    ax.plot(alphas, final_overlap[N], "o-", color=col, lw=1.6, ms=5, label=f"$N = {N}$")
a_grid = np.linspace(0.02, 0.25, 200)
ax.plot(a_grid, 1 - 2 * p_error(a_grid), ":", color=CARDINAL, lw=2, label=r"first step only, $1 - 2P_{\rm error}$")
ax.axvline(0.138, color=GRAY, ls="--", lw=1.2)
ax.text(0.141, 0.08, r"$\alpha_c \approx 0.138$", color="k")
ax.set(xlabel=r"load $\alpha = P/N$", ylabel="overlap after relaxation", ylim=(0, 1.05))
ax.legend(loc="lower left", bbox_to_anchor=(0.0, 0.18))
fig.tight_layout()
plt.show()
```

Fig. The overlap with a stored pattern after the network, started in that pattern, has relaxed at zero temperature, for three network sizes (light to dark). The dotted line is the overlap if only the bits that are unstable at the first step flipped.

- **The network follows the dotted line up to $\alpha \approx 0.12$** and then falls away from it, more steeply the larger the network.
- **The collapse is collective**, a phase transition in the space of patterns. The signal-to-noise argument alone does not give it.
- **The memory fails abruptly.** Just below $\alpha_c$ a recalled pattern has about 1.5% of its bits wrong. Just above it the memory is gone.

:::{note} **Example: how many pictures fit in 100 neurons?**

A network of 100 neurons stores random patterns. Estimate its capacity, and the number of unstable bits per pattern when it stores 10 and 30 patterns.

**Solution.** The capacity is $\alpha_cN = 0.138\times100 \approx 14$ patterns. With 10 patterns $\alpha = 0.1$, and with 30 patterns $\alpha = 0.3$:

$$
P_{\rm error}(0.1) = \tfrac12\operatorname{erfc}(2.24) = 7.8\times10^{-4}
$$

$$
P_{\rm error}(0.3) = \tfrac12\operatorname{erfc}(1.29) = 0.034
$$

With 10 patterns a stored pattern has $100\times7.8\times10^{-4} = 0.08$ unstable bits on average, so most patterns are exact fixed points. With 30 patterns it has 3.4 unstable bits at the first step, and each bit that flips weakens the signal for the rest. The network holds about 0.14 bits per coupling, since the capacity grows as $N$ and the number of couplings as $N^2$.
:::

### Temperature: a memory is a ferromagnetic phase

At a finite temperature the spins follow the Glauber rule of Lecture 4.3: spin $i$ is set to $+1$ with the probability $1/(1 + e^{-2\beta h_i})$. This becomes the sign rule as $T \to 0$, and it samples the Boltzmann distribution $e^{-\beta E}/Z$ at any $T$. Temperature is measured in units of the coupling, so that $\beta = 1/T$.

For a network near pattern 1 the local field is $h_i = \xi_i^1 m$, and the average of spin $i$ in that field is $\tanh(\beta \xi_i^1 m)$. The overlap must reproduce itself.

:::{important} **The overlap obeys the mean-field equation**

$$
m = \tanh(\beta m)
\qquad
T_c = 1
$$

$$
P(m) \approx e^{-N[f(m) - f_{\min}]/T}
\qquad
f(m) = -\frac{m^2}{2} - T\,s(m)
$$

- $m$: the overlap with the retrieved pattern. It is nonzero below $T_c = 1$, and the memory melts at $T_c$.
- $f(m)$: the free energy per spin at a fixed overlap, in units of the coupling. $s(m) = -\tfrac{1+m}{2}\ln\tfrac{1+m}{2} - \tfrac{1-m}{2}\ln\tfrac{1-m}{2}$ is the entropy per spin.
- The mean-field equation is the condition for a minimum of $f$. The probability of any other overlap is exponentially small in $N$: $f$ is the rate function of the overlap.
- The results hold for a finite number of patterns in a large network, $P/N \to 0$.

:::

This is the equation of [Lecture 4.4](../4_ising/03_MF.md), $m = \tanh(\beta Jqm)$ with $Jq = 1$: every spin has $q = N - 1$ neighbors and a coupling of the strength $1/N$ to each. Mean-field theory was an approximation for the lattice magnet. Here every spin interacts with every other, each local field is a sum over $N$ spins, and the theory is exact as $N \to \infty$.

- **A memory is a ferromagnetic phase**, and recall is spontaneous symmetry breaking.
- **The network chooses among $2P$ equivalent phases**, the patterns and their negatives, as a magnet chooses between up and down.

:::{tip} **Going further: the mean-field equation from counting, and the overlap as a large deviation**
:class: dropdown

**Step 1: the energy depends only on the overlap.** For one pattern, in the gauge $\sigma_i = \xi_is_i$, the overlap is the magnetization of the $\sigma$ spins, $m = (N_+ - N_-)/N$, and for large $N$

$$
E = -\frac N2\,m^2
$$

**Step 2: count the configurations with the overlap $m$.** There are $N_+ = N(1 + m)/2$ spins up among $N$. Stirling's formula turns the binomial coefficient into an entropy, as in Lecture 1.4:

$$
\Omega(m) = \binom{N}{N_+} \approx e^{Ns(m)}
$$

$$
s(m) = -\frac{1+m}{2}\ln\frac{1+m}{2} - \frac{1-m}{2}\ln\frac{1-m}{2}
$$

**Step 3: the partition function is a sum over overlaps.**

$$
Z = \sum_m\Omega(m)\,e^{\beta Nm^2/2} = \sum_m e^{-N\beta f(m)}
\qquad
f(m) = -\frac{m^2}{2} - T\,s(m)
$$

**Step 4: the largest term.** By Laplace's method ([Appendix A2](../appendix_a/a2_laplace.md)) the sum is dominated by the minimum of $f$. With $ds/dm = -\operatorname{artanh}m$,

$$
\frac{df}{dm} = -m + T\operatorname{artanh}m = 0
\quad\Longrightarrow\quad
m = \tanh(\beta m)
$$

**Step 5: the probability of an overlap.** Each term of the sum, divided by $Z$, is the probability of its overlap:

$$
P(m) = \frac{e^{-N\beta f(m)}}{Z} \approx e^{-N\beta[f(m) - f_{\min}]}
$$

- **The free energy at a fixed order parameter is a rate function** ([Appendix A6](../appendix_a/a6_large_deviations.md)). This is the statement of Lecture 2.2 that the free energy is the cost of a fluctuation, with the partition function as the normalization.
- **Two patterns give two independent magnets.** The spins on which the patterns agree and those on which they disagree each form a ferromagnet of $N/2$ spins. With their magnetizations $a = m_1 + m_2$ and $b = m_1 - m_2$,

$$
f(m_1, m_2) = -\frac{m_1^2 + m_2^2}{2} - \frac T2\big[s(m_1 + m_2) + s(m_1 - m_2)\big]
$$

- **For a number of patterns that grows with $N$** the crosstalk becomes a random field of the variance $\alpha$, and the free energy has to be averaged over the patterns. That calculation gives $\alpha_c = 0.138$ at $T = 0$ and a spin-glass phase above it.
:::

```{code-cell} python
:tags: [hide-input]
def s_bin(m):
    """Entropy per spin of N spins with the magnetization m."""
    m = np.clip(m, -1 + 1e-12, 1 - 1e-12)
    return -(1 + m) / 2 * np.log((1 + m) / 2) - (1 - m) / 2 * np.log((1 - m) / 2)

def f_one(m, T):
    """Free energy per spin at the overlap m, one pattern."""
    return -m**2 / 2 - T * s_bin(m)

def m_mean_field(T):
    return brentq(lambda m: m - np.tanh(m / T), 1e-9, 1.0) if T < 1 else 0.0

@njit
def overlap_samples(xi0, J, T, n_sweeps, seed):
    """Overlap with the pattern xi0 after every sweep of Glauber dynamics, started in the pattern."""
    np.random.seed(seed)
    N = len(xi0)
    s = xi0.copy()
    h = J @ s
    out = np.empty(n_sweeps)
    for sweep in range(n_sweeps):
        for k in range(N):
            i = np.random.randint(N)
            new = 1.0 if np.random.random() < 1.0 / (1.0 + np.exp(-2.0 * h[i] / T)) else -1.0
            if new != s[i]:
                h += (new - s[i]) * J[:, i]
                s[i] = new
        out[sweep] = s @ xi0 / N
    return out

# the histogram of the overlap in a small network, to compare with the rate function
N_small, T_hist = 60, 0.8
xi_small = np.random.default_rng(3).choice([-1.0, 1.0], size=(1, N_small))
m_hist = overlap_samples(xi_small[0], hebb(xi_small), T_hist, 400000, 4)[2000:]
vals, counts = np.unique(np.round(m_hist * N_small).astype(np.int64), return_counts=True)
m_vals, logp = vals / N_small, np.log(counts / counts.sum())
print(f"T = {T_hist}: mean-field overlap {m_mean_field(T_hist):.3f}, most probable |overlap| in the simulation {abs(m_vals[np.argmax(logp)]):.3f}")
```

```{code-cell} python
:tags: [hide-input]
# fig: eb_landscape
# Free energy of the overlap for one pattern at four temperatures, and the landscape of two overlaps for two patterns
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1.15, 1]})
mm = np.linspace(-0.999, 0.999, 600)
for T, col in [(1.2, GRAY), (1.0, PURPLE), (0.8, TEAL), (0.5, ORANGE)]:
    ax[0].plot(mm, f_one(mm, T) - f_one(0.0, T), color=col, label=f"$T = {T}$")
keep = logp > logp.max() - 6
ref = -T_hist * (logp[keep] - logp[keep].max()) / N_small + (f_one(m_mean_field(T_hist), T_hist) - f_one(0.0, T_hist))
ax[0].plot(m_vals[keep], ref, "o", color=TEAL, ms=4, mfc="white")
ax[0].set(xlabel="overlap $m$", ylabel="$f(m) - f(0)$", xlim=(-1, 1), ylim=(-0.2, 0.3))
ax[0].legend(loc="upper center", ncol=2)

T2 = 0.5
g = np.linspace(-0.999, 0.999, 401)
M1, M2 = np.meshgrid(g, g)
inside = np.abs(M1) + np.abs(M2) < 0.999
F2 = np.full(M1.shape, np.nan)
F2[inside] = (-(M1[inside]**2 + M2[inside]**2) / 2
              - T2 / 2 * (s_bin(M1[inside] + M2[inside]) + s_bin(M1[inside] - M2[inside])))
F2 -= np.nanmin(F2)
cs = ax[1].contourf(M1, M2, F2, levels=np.linspace(0, 0.3, 13), cmap="GnBu_r", extend="max")
ax[1].contour(M1, M2, F2, levels=np.linspace(0, 0.3, 13), colors="k", linewidths=0.4, alpha=0.5)
m_star = m_mean_field(T2)
for (x, y), lab in [((m_star, 0), r"$\xi^1$"), ((-m_star, 0), r"$-\xi^1$"), ((0, m_star), r"$\xi^2$"), ((0, -m_star), r"$-\xi^2$")]:
    ax[1].plot(x, y, "o", color=CARDINAL, ms=7)
    ax[1].text(x * 0.62, y * 0.62 + (0.0 if y else 0.09), lab, color="k", ha="center", va="center")
ax[1].set(xlabel="overlap $m_1$", ylabel="overlap $m_2$", aspect="equal")
fig.colorbar(cs, ax=ax[1], label="$f - f_{\\min}$", ticks=[0, 0.1, 0.2, 0.3])
fig.tight_layout()
plt.show()
```

Fig. Left: the free energy per spin against the overlap with one stored pattern, at four temperatures. The open circles are $-(T/N)\ln P(m)$ from the histogram of the overlap in a simulation of 60 spins at $T = 0.8$, shifted to the minimum of the curve. Right: the free energy against the overlaps with two stored patterns at $T = 0.5$. The red dots are its four minima.

- **Above $T_c = 1$ the only minimum is $m = 0$**: the network remembers nothing. Below it two minima appear, the pattern and its negative.
- **The histogram of a small network follows the curve.** The free energy is the rate function of the overlap, and 60 spins are enough to see it.
- **With two patterns the landscape has four valleys**, one for each pattern and each negative. The symmetric mixtures on the diagonals are saddle points.

#### Spurious states

The stored patterns and their negatives are not the only minima. A **mixture state** is the majority vote of an odd number of patterns, such as

$$
s_i = \operatorname{sign}\!\left( \xi_i^1 + \xi_i^2 + \xi_i^3 \right)
$$

A spin of this state agrees with a given pattern unless the other two both disagree with it, which happens with the probability $\tfrac14$. So the mixture has the overlap $\tfrac34 - \tfrac14 = \tfrac12$ with each of the three patterns. It is a memory that was never stored.

```{code-cell} python
:tags: [hide-input]
N = 2000
xi = rng.choice([-1.0, 1.0], size=(5, N))                      # five random patterns, alpha = 0.0025
J5 = hebb(xi)
mixture = np.sign(xi[0] + xi[1] + xi[2])

relaxed = run_network(J5, mixture, 0.0, 30, 0)
print("overlaps of the mixture with the five patterns:", np.round(mixture @ xi.T / N, 2))
print(f"spins changed by the T = 0 dynamics: {int(np.sum(relaxed != mixture))} of {N}")
print(f"energy per spin:  stored pattern {energy(J5, xi[0]) / N:.3f},  mixture {energy(J5, mixture) / N:.3f}")

def overlap_vs_T(P, N, temperatures, seed=0):
    """Largest overlap |m_mu| in equilibrium at each temperature, starting from pattern 0."""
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

# a three-pattern mixture at two temperatures: overlaps with the three patterns, sweep by sweep
mix_trace = {}
for T in (0.2, 0.4):
    s, tr = mixture.copy(), []
    for sweep in range(400):
        s = run_network(J5, s, T, 1, sweep)
        tr.append(s @ xi[:3].T / N)
    mix_trace[T] = np.array(tr)
    print(f"T = {T}: overlaps with the three patterns after 400 sweeps: {np.round(mix_trace[T][-1], 2)}")
```

```{code-cell} python
:tags: [hide-input]
# fig: eb_temperature
# Left: retrieval overlap against temperature and the mean-field equation m = tanh(m/T). Right: a mixture state melts first.
fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.0))
T_grid = np.linspace(0.02, 1.3, 300)
ax[0].plot(T_grid, [m_mean_field(T) for T in T_grid], color=CARDINAL, label=r"$m = \tanh(m/T)$")
ax[0].plot(temperatures, m_sim[(1, 500)], "s", color="#58aec6", ms=6, label="$P = 1$, $N = 500$")
ax[0].plot(temperatures, m_sim[(1, 2000)], "o", color=TEAL, ms=6, label="$P = 1$, $N = 2000$")
ax[0].plot(temperatures, m_sim[(10, 2000)], "^", color=ORANGE, ms=6, label="$P = 10$, $N = 2000$")
ax[0].axvline(1.0, color=GRAY, ls="--", lw=1.1)
ax[0].text(1.02, 0.85, "$T_c = 1$", color="k")
ax[0].set(xlabel="temperature $T$", ylabel="overlap with the pattern", ylim=(0, 1.05))
ax[0].legend(loc="lower left")

for T, ls, col in [(0.2, "-", TEAL), (0.4, "-", ORANGE)]:
    for k in range(3):
        ax[1].plot(mix_trace[T][:, k], ls, color=col, lw=1.5)
ax[1].text(250, 0.58, "$T = 0.2$", color=TEAL)
ax[1].text(250, 0.80, "$T = 0.4$", color=ORANGE)
ax[1].set(xlabel="sweeps", ylabel=r"overlaps $m_1, m_2, m_3$", ylim=(-0.2, 1.05))
fig.tight_layout()
plt.show()
```

Fig. Left: the overlap with the retrieved pattern against temperature, from simulations (symbols) and from the mean-field equation (red). Right: the overlaps with three patterns of a network started in their mixture, at $T = 0.2$ (teal) and at $T = 0.4$ (orange).

- **The simulation follows the mean-field curve**, with the rounding near $T_c$ that any finite system shows. Above $T_c$ the symbols stay above zero because the largest $|m_\mu|$ is plotted, a positive number of the order of $1/\sqrt N$.
- **With ten stored patterns the points fall below the curve near $T_c$**, where the crosstalk from the other nine is no longer small against a weak signal.
- **The mixture is a fixed point at zero temperature.** Its energy per spin is $-\tfrac32\times\tfrac14 = -0.375$ in a large network, and $-0.36$ in this sample, higher than the $-0.5$ of a stored pattern. It is a shallower minimum.
- **A little noise is useful.** At $T = 0.2$ the mixture survives. At $T = 0.4$ the network leaves it and falls into one of the three stored patterns, which stay stable up to $T = 1$. In mean-field theory the mixtures of three patterns lose their stability at $T \approx 0.46$.

The widget stores pictures in a network of 100 neurons. Choose a picture, press **add noise** and watch the recall.

```{anywidget} ../widgets/hopfield.mjs
{"patterns": 4, "T": 0}
```

- **Raise the number of stored patterns.** The patterns beyond the four pictures are random. Recall fails gradually in so small a network, at about 12 to 16 patterns.
- **Return to a few patterns and raise the temperature.** The picture flickers and then dissolves near $T = 1$.
- **Press scramble at zero temperature.** The network often ends in a state that is none of the pictures, a spurious minimum.

### Dense associative memories and attention

The capacity of $0.138\,N$ is set by the quadratic form of the energy. Each pattern digs a broad, shallow well, and the wells of many patterns overlap. In 2016 Krotov and Hopfield replaced the square of the overlap by a steeper function $F$.

:::{important} **Dense associative memory**

$$
E(\mathbf s) = -\sum_{\mu = 1}^PF\big(\boldsymbol\xi^\mu\!\cdot\mathbf s\big)
$$

$$
F(x) = x^n:\ \ P_{\max}\sim N^{n-1}
\qquad
F(x) = e^x:\ \ P_{\max}\sim 2^{N/2}
$$

- $\boldsymbol\xi^\mu\!\cdot\mathbf s = Nm_\mu$: the overlap, not divided by $N$. With $F(x) = x^2$ this is the Hopfield network.
- A steeper $F$ makes the nearest pattern dominate the energy, so the crosstalk from the others matters less.
- The energy now contains interactions among $n$ spins at a time. The couplings are no longer pairwise.
- For continuous states the energy and its update rule are

$$
E(\mathbf x) = -\frac1\beta\ln\sum_\mu e^{\beta\,\boldsymbol\xi^\mu\cdot\mathbf x} + \frac12|\mathbf x|^2
$$

$$
\mathbf x \leftarrow \sum_\mu p_\mu\,\boldsymbol\xi^\mu
\qquad
p_\mu = \frac{e^{\beta\,\boldsymbol\xi^\mu\cdot\mathbf x}}{\sum_\nu e^{\beta\,\boldsymbol\xi^\nu\cdot\mathbf x}}
$$

:::

- **The first term of the continuous energy is a free energy**, $-\tfrac1\beta\ln Z$ with a partition function that sums over the stored patterns. The weights $p_\mu$ are a Boltzmann distribution over the memories.
- **The update replaces the state by a thermal average of the patterns.** At large $\beta$ the nearest pattern takes all the weight, and one update completes the recall.
- **This is the attention operation of a transformer network.** There the state $\mathbf x$ is called the query, the patterns are the keys and values, and the weights $p_\mu$ are the attention weights.

:::{tip} **Going further: the update rule of the continuous network, and attention**
:class: dropdown

**Step 1: the gradient of the energy.** The derivative of the logarithm of a sum of exponentials is a weighted average with the weights $p_\mu$, as for any free energy:

$$
\frac{\partial E}{\partial\mathbf x} = \mathbf x - \sum_\mu p_\mu(\mathbf x)\,\boldsymbol\xi^\mu
$$

**Step 2: the stationary points.** The gradient vanishes when the state is the weighted average of the patterns that it selects:

$$
\mathbf x = \sum_\mu p_\mu(\mathbf x)\,\boldsymbol\xi^\mu
$$

**Step 3: iterate.** Use the right side as the new state. The energy is a convex function, $\tfrac12|\mathbf x|^2$, minus another convex function, the logarithm of the sum of exponentials. Replacing the second by its tangent at the present state gives a parabola that lies above the energy and touches it. Its minimum is the new state, so the energy cannot increase.

**Step 4: the limits.** For large $\beta$ the weights concentrate on the pattern with the largest $\boldsymbol\xi^\mu\!\cdot\mathbf x$, and the update returns that pattern in one step. For small $\beta$ all weights are equal, and the only fixed point is the average of all patterns. In between, groups of similar patterns share a fixed point at their average.

**Step 5: compare with attention.** Collect the patterns as the columns of a matrix $\boldsymbol\Xi$. The update is

$$
\mathbf x^{\rm new} = \boldsymbol\Xi\;\operatorname{softmax}\big(\beta\,\boldsymbol\Xi^{\mathsf T}\mathbf x\big)
$$

An attention head of a transformer computes $\mathbf V\operatorname{softmax}(\mathbf K^{\mathsf T}\mathbf q/\sqrt d)$ for a query $\mathbf q$, with the keys $\mathbf K$ and the values $\mathbf V$. With $\mathbf K = \mathbf V = \boldsymbol\Xi$ and $\beta = 1/\sqrt d$ the two are the same.

- **The inverse temperature decides what is recalled**: one memory at large $\beta$, a blend of similar memories at intermediate $\beta$.
- **The pairwise network is the lowest order.** Expanding $F$ to second order in the overlaps returns the Hebb rule.
- The identification with attention is due to Ramsauer and coworkers (2020), and the exponential capacity to Demircigil and coworkers (2017).
:::

The figure repeats the test of the capacity figure for three choices of $F$ in a network of 100 spins. The network is started from a stored pattern with 10 bits flipped.

```{code-cell} python
:tags: [hide-input]
@njit
def F_dense(x, kind):
    """The function F of the overlap: kind 2 is x^2, kind 3 is x^3 for x > 0, kind 0 is exp(x)."""
    if kind == 2:
        return x * x
    if kind == 3:
        return x * x * x if x > 0 else 0.0
    return np.exp(x)

@njit
def dense_relax(xi, s0, kind, n_sweeps, seed):
    """Zero-temperature dynamics of the energy E = -sum_mu F(xi_mu . s). Returns the final configuration."""
    np.random.seed(seed)
    P, N = xi.shape
    s = s0.copy()
    x = xi @ s                                         # overlaps, not divided by N, kept up to date
    for sweep in range(n_sweeps):
        for k in range(N):
            i = np.random.randint(N)
            d = 0.0                                    # energy of s_i = -1 minus energy of s_i = +1
            for mu in range(P):
                base = x[mu] - xi[mu, i] * s[i]
                d += F_dense(base + xi[mu, i], kind) - F_dense(base - xi[mu, i], kind)
            new = s[i] if d == 0.0 else np.sign(d)
            if new != s[i]:
                for mu in range(P):
                    x[mu] += xi[mu, i] * (new - s[i])
                s[i] = new
    return s

rng_d = np.random.default_rng(0)
N = 100
dense = {}
for kind, Ps in [(2, [3, 6, 10, 14, 20, 30, 50, 100]),
                 (3, [30, 100, 200, 400, 600, 800, 1200, 1600, 3200]),
                 (0, [30, 100, 1000, 10000, 30000])]:
    out = []
    for P in Ps:
        m = []
        for trial in range(4):
            xi_d = rng_d.choice(np.array([-1.0, 1.0]), size=(P, N))
            for mu in range(min(4, P)):
                start = xi_d[mu].copy()
                start[rng_d.choice(N, 10, replace=False)] *= -1          # 10 of 100 bits flipped
                m.append(dense_relax(xi_d, start, kind, 5, trial) @ xi_d[mu] / N)
        out.append(np.mean(m))
    dense[kind] = (np.array(Ps), np.array(out))
    print({2: "quadratic", 3: "cubic", 0: "exponential"}[kind], ", ".join(f"P = {P}: {m:.2f}" for P, m in zip(Ps, out)))
```

```{code-cell} python
:tags: [hide-input]
# fig: eb_dense
# Overlap after recall against the number of stored patterns for three energy functions, N = 100
fig, ax = plt.subplots(figsize=(7.6, 4.0))
for kind, col, lab, xy in [(2, TEAL, r"$F = x^2$", (4.2, 0.62)), (3, ORANGE, r"$F = x^3$", (330, 0.62)),
                           (0, PURPLE, r"$F = e^x$", (6000, 0.9))]:
    Ps, mv = dense[kind]
    ax.semilogx(Ps, mv, "o-", color=col, ms=5)
    ax.text(*xy, lab, color=col)
ax.axvline(0.138 * N, color=GRAY, ls="--", lw=1.2)
ax.text(0.138 * N * 1.12, 0.06, r"$0.138\,N$", color="k")
ax.set(xlabel="number of stored patterns $P$", ylabel="overlap after recall", ylim=(0, 1.05))
fig.tight_layout()
plt.show()
```

Fig. The overlap with a stored pattern after recall from a copy with 10 of 100 bits flipped, against the number of stored random patterns, for the quadratic energy of the Hopfield network (teal), a cubic energy (orange) and an exponential energy (purple).

- **The quadratic network fails near 14 patterns**, the capacity $0.138\,N$.
- **The cubic network recalls several hundred patterns.** Its capacity grows as $N^2$, not as $N$.
- **The exponential network recalls every one of 30 000 patterns** in 100 spins. Its limit, of the order of $2^{N/2} \approx 10^{15}$, is out of reach of any test.

### Memories, funnels and glasses

- **The 2024 Nobel Prize in Physics** went to John Hopfield and Geoffrey Hinton, for the associative memory of this lecture and the Boltzmann machine of the next. Both came out of the statistical mechanics of spin systems.
- **A protein as an associative memory.** In 1989 Friedrichs and Wolynes built energy functions for proteins in the same way: the pair interactions between residues are written down from a set of known structures, so that those structures become minima. Such **associative memory Hamiltonians** are part of coarse-grained protein force fields in use today.
- **A funnel is a single deep memory.** A sequence that folds has one basin that is much deeper than all others, like a network far below its capacity. A random sequence is a network far above it: many shallow minima, none preferred, and slow, glassy dynamics. In the theory of protein folding this contrast is the principle of minimal frustration.
- **Above the capacity the network is a spin glass.** Its minima are no longer related to any pattern. The methods that describe this phase, replicas and the statistics of random energy landscapes, were developed for disordered magnets.

### Summary

```{list-table}
:header-rows: 1
:widths: 22 38 40

* - Idea
  - Key equation
  - What it says
* - Hopfield network
  - $J_{ij} = \dfrac1N\sum_\mu\xi_i^\mu\xi_j^\mu$, $\;E = -\dfrac N2\sum_\mu m_\mu^2$
  - The Hebb rule makes every stored pattern an energy minimum.
* - Recall
  - $s_i \leftarrow \operatorname{sign}(h_i)$, $\;\Delta E = -2|h_i|$
  - Updates can only lower the energy. A damaged pattern relaxes to the stored one.
* - Capacity
  - $P_{\rm error} = \tfrac12\operatorname{erfc}\big(1/\sqrt{2\alpha}\big)$, $\;\alpha_c \approx 0.138$
  - The other patterns are Gaussian noise of the variance $P/N$.
* - Temperature
  - $m = \tanh(\beta m)$, $\;P(m) \approx e^{-N[f(m) - f_{\min}]/T}$
  - A memory is a ferromagnetic phase that melts at $T_c = 1$.
* - Dense associative memory
  - $E = -\sum_\mu F(\boldsymbol\xi^\mu\!\cdot\mathbf s)$, $\;\mathbf x \leftarrow \sum_\mu p_\mu\boldsymbol\xi^\mu$
  - A steeper energy stores far more patterns. Its update is attention.
```

Further reading: J. J. Hopfield, Proc. Natl. Acad. Sci. USA **79**, 2554 (1982); D. J. Amit, H. Gutfreund and H. Sompolinsky, Phys. Rev. Lett. **55**, 1530 (1985); J. Hertz, A. Krogh and R. G. Palmer, *Introduction to the Theory of Neural Computation*, chapters 2 and 3; D. J. C. MacKay, *Information Theory, Inference, and Learning Algorithms*, chapter 42; D. Krotov and J. J. Hopfield, Adv. Neural Inf. Process. Syst. **29** (2016); M. Demircigil et al., J. Stat. Phys. **168**, 288 (2017); H. Ramsauer et al., *Hopfield networks is all you need*, arXiv:2008.02217 (2020); M. S. Friedrichs and P. G. Wolynes, Science **246**, 371 (1989); J. D. Bryngelson and P. G. Wolynes, Proc. Natl. Acad. Sci. USA **84**, 7524 (1987).

A Hopfield network is given its couplings. They are written down from the patterns in one step, and the patterns become minima of the energy. [Appendix B3](03_boltzmann_machines.md) asks for more: couplings for which the Boltzmann distribution of the network reproduces the statistics of a data set. Those couplings have to be learned, with the rule of Appendix B1.

### Problems

Problems 1 to 5 come with worked solutions. Problems 6 to 8 are for class and homework, without solutions.

#### Problem 1: The order of the updates matters

(a) For a network of two neurons with $J_{12} = J_{21} = 1$, list the four configurations, their energies and the fixed points of the dynamics that updates one neuron at a time. (b) Now update both neurons at the same time, each using the old value of the other. Show that the network started in $(+1, -1)$ never settles, and say which step of the proof that the energy cannot increase fails. (c) Repeat the proof for updates of one neuron at a time with a nonzero diagonal, $J_{ii} = w$, and show that the energy still cannot increase if $w \ge 0$.

:::{admonition} **Solution**
:class: dropdown solution

(a) The energy is $E = -s_1s_2$. The aligned configurations $(+,+)$ and $(-,-)$ have $E = -1$, and $(+,-)$ and $(-,+)$ have $E = +1$. The local fields are $h_1 = s_2$ and $h_2 = s_1$, so each neuron copies the other. The aligned configurations are fixed points. From $(+,-)$ one update of either neuron reaches an aligned configuration.

(b) With simultaneous updates $s_1' = s_2$ and $s_2' = s_1$: the configuration $(+,-)$ becomes $(-,+)$, which becomes $(+,-)$ again. The network cycles with the period 2 and the energy stays at $+1$. The proof fails at Step 2. It assumed that the local field of a neuron does not change during its update. Here $h_1 = s_2$ changes at the same moment as $s_1$, and the change of the energy is no longer $-(s_1' - s_1)h_1$.

(c) With a diagonal term the energy contains $-\tfrac12w\,s_i^2 = -\tfrac12w$, a constant, since $s_i^2 = 1$. The local field becomes $h_i = \sum_{j\ne i}J_{ij}s_j + w\,s_i = g_i + w\,s_i$, with $g_i$ the field from the other neurons. A flip from $s_i$ to $-s_i$ happens when $\operatorname{sign}(h_i) = -s_i$, which means $s_ih_i < 0$, or $s_ig_i < -w$. The change of the energy is

$$
\Delta E = 2s_ig_i < -2w \le 0 \quad\text{for } w \ge 0
$$

So the energy still decreases with every flip. A positive diagonal makes each neuron harder to flip, but it cannot make the energy rise. A negative diagonal can.
:::

#### Problem 2: Capacity without errors

The capacity $\alpha_c \approx 0.138$ allows a few percent of wrong bits. Demand that a stored pattern be exactly stable. (a) Use $\tfrac{1}{2} \operatorname{erfc}(z) \approx e^{-z^2} / (2 z \sqrt{\pi})$ for large $z$ and the condition $N P_{\rm error} < 1$ to show that a given pattern is stable in all of its bits only if $P \lesssim N / (2 \ln N)$, to leading order. (b) Show that requiring all $P$ patterns to be stable gives $P \lesssim N / (4 \ln N)$. (c) Evaluate both for $N = 1000$ and compare with $0.138\,N$.

:::{admonition} **Solution**
:class: dropdown solution

(a) With $z = 1/\sqrt{2\alpha}$ the tail is

$$
P_{\rm error} \approx \sqrt{\frac{\alpha}{2\pi}}\;e^{-1/2\alpha}
$$

A pattern has $N$ bits, so the expected number of unstable bits is $NP_{\rm error}$. It is below one when $\ln N - 1/2\alpha + \tfrac12\ln(\alpha/2\pi) < 0$. The last term grows only as the logarithm of a logarithm and is dropped to leading order:

$$
\frac{1}{2\alpha} > \ln N
\quad\Longrightarrow\quad
P < \frac{N}{2\ln N}
$$

(b) Now all $NP$ bits of all patterns must be stable: $NP\,P_{\rm error} < 1$, so $1/2\alpha > \ln(NP)$. With $P$ of the order of $N$ up to logarithms, $\ln(NP) \approx 2\ln N$:

$$
P < \frac{N}{4\ln N}
$$

(c) For $N = 1000$, $\ln N = 6.9$: one given pattern is exactly stable up to $P \approx 72$, and all patterns up to $P \approx 36$. The capacity with a few wrong bits is $0.138\,N = 138$. Tolerating 1.5% of errors buys a factor of two to four, and it changes the scaling from $N/\ln N$ to $N$.
:::

#### Problem 3: One pattern is a ferromagnet

(a) Show with the change of variables $\sigma_i = \xi_i s_i$ that the partition function of a Hopfield network with one stored pattern does not depend on the pattern. (b) Expand $m = \tanh(m / T)$ just below $T_c = 1$ and show that $m \approx \sqrt{3 (1 - T)}$. Which critical exponent is this, and where did it appear before? (c) Compare the approximation with the exact solution of the mean-field equation at $T = 0.9$.

:::{admonition} **Solution**
:class: dropdown solution

(a) The energy is $E = -\tfrac{1}{2N}\sum_{i\ne j}\xi_i\xi_js_is_j = -\tfrac{1}{2N}\sum_{i\ne j}\sigma_i\sigma_j$. For a fixed pattern the map from $\mathbf s$ to $\boldsymbol\sigma$ is one to one: each $\sigma_i$ is $s_i$ or $-s_i$. A sum over all $\mathbf s$ is therefore a sum over all $\boldsymbol\sigma$:

$$
Z = \sum_{\mathbf s}e^{-\beta E(\mathbf s)} = \sum_{\boldsymbol\sigma}\exp\Big[\frac{\beta}{2N}\sum_{i\ne j}\sigma_i\sigma_j\Big]
$$

The pattern has disappeared. Every thermodynamic property of the network with one pattern is that of the infinite-range ferromagnet.

(b) For small $m$, $\tanh x \approx x - x^3/3$ with $x = m/T$:

$$
m = \frac mT - \frac{m^3}{3T^3}
\quad\Longrightarrow\quad
m^2 = 3T^2(1 - T) \approx 3(1 - T)
$$

So $m \approx \sqrt{3(1 - T)}$: the order parameter grows as the square root of the distance from $T_c$. This is the exponent $\beta = \tfrac12$ of mean-field and Landau theory in Lecture 4.4.

(c) At $T = 0.9$ the approximation gives $m = \sqrt{0.3} = 0.548$. Solving $m = \tanh(m/0.9)$ numerically gives $m = 0.525$. The approximation is 4% too high, because $T = 0.9$ is not very close to $T_c$ and the next term of the expansion is negative.
:::

#### Problem 4: A memory that was never stored

Three random patterns are stored in a large network, and the network is put in their majority vote, $s_i = \operatorname{sign}(\xi_i^1 + \xi_i^2 + \xi_i^3)$. (a) Show that the overlap with each of the three patterns is $\tfrac12$ and find the energy per spin. (b) Find the local field on a spin and show that the mixture is a fixed point at zero temperature. (c) Compare the smallest local field with that of a stored pattern. What does this suggest about the stability of the two kinds of states against thermal noise? (d) Is the majority vote of two patterns a fixed point?

:::{admonition} **Solution**
:class: dropdown solution

(a) Fix the value of $\xi_i^1$. The spin $s_i$ differs from it only if $\xi_i^2$ and $\xi_i^3$ both differ from it, which has the probability $\tfrac12\times\tfrac12 = \tfrac14$. So $\langle\xi_i^1s_i\rangle = \tfrac34 - \tfrac14 = \tfrac12$, and the same holds for the other two patterns: $m_1 = m_2 = m_3 = \tfrac12$. The energy per spin is

$$
\frac EN = -\frac12\sum_\mu m_\mu^2 = -\frac12\times3\times\frac14 = -\frac38
$$

(b) For a large network the local field is $h_i = \sum_\mu\xi_i^\mu m_\mu = \tfrac12(\xi_i^1 + \xi_i^2 + \xi_i^3)$. Its sign is the sign of the majority, which is $s_i$. Every spin is aligned with its local field, so the state is a fixed point.

(c) The sum $\xi_i^1 + \xi_i^2 + \xi_i^3$ is $\pm3$ when the three patterns agree at site $i$, which happens with the probability $\tfrac14$, and $\pm1$ otherwise. So a quarter of the spins feel $|h_i| = \tfrac32$ and three quarters feel $|h_i| = \tfrac12$. In a stored pattern every spin feels $|h_i| = 1$. Most spins of the mixture are held by half the field, and its energy is higher, so thermal noise destroys the mixture at a lower temperature than the memories. Mean-field theory gives $T \approx 0.46$ against $T_c = 1$.

(d) No. Where the two patterns agree, $s_i$ is their common value. Where they disagree, on half of the sites, the sum $\xi_i^1 + \xi_i^2$ is zero and the vote is undecided. On those sites the local field $h_i = \tfrac12(\xi_i^1 + \xi_i^2)$ is zero as well, so nothing holds the spins. The state is marginal and not a minimum: this is the saddle point on the diagonals of the landscape figure. Mixtures of an even number of patterns are not stable.
:::

#### Problem 5: The capacity of a dense memory

A dense associative memory has the energy $E = -\sum_\mu(\boldsymbol\xi^\mu\!\cdot\mathbf s)^n$ with $n \ge 2$. The network is in pattern 1, and the other $P - 1$ patterns are random. (a) Find the change of the energy when spin $i$ is flipped, to leading order in $N$, from pattern 1 alone. This is the signal. (b) Find the variance of the contribution of the other patterns, the noise, using $\langle x^{2k}\rangle = (2k - 1)!!\,N^k$ for a Gaussian overlap $x$ of the variance $N$. (c) Show that the signal exceeds the noise as long as $P \lesssim N^{n-1}/(2n - 3)!!$, and recover the result for the Hopfield network.

:::{admonition} **Solution**
:class: dropdown solution

(a) In pattern 1 the overlap is $\boldsymbol\xi^1\!\cdot\mathbf s = N$. Flipping one spin lowers it to $N - 2$, so the contribution of pattern 1 to the energy rises by

$$
\Delta E_{\rm signal} = N^n - (N - 2)^n \approx 2n\,N^{n-1}
$$

It is positive: pattern 1 holds the spin in place.

(b) For $\mu \ne 1$ the overlap $x_\mu = \boldsymbol\xi^\mu\!\cdot\boldsymbol\xi^1$ is a sum of $N$ random signs, a Gaussian variable with the variance $N$. Flipping spin $i$ changes it by $\mp2$, with the sign of $\xi_i^\mu\xi_i^1$, so

$$
\Delta E_\mu = x_\mu^n - (x_\mu \mp 2)^n \approx \pm2n\,x_\mu^{n-1}
$$

The terms have random signs and are independent, so their variances add:

$$
\langle\Delta E_{\rm noise}^2\rangle = (P - 1)\,4n^2\,\langle x^{2n-2}\rangle \approx 4n^2\,P\,(2n - 3)!!\,N^{n-1}
$$

(c) The spin is stable when the signal is larger than the typical noise:

$$
4n^2N^{2n-2} \gtrsim 4n^2\,P\,(2n - 3)!!\,N^{n-1}
\quad\Longrightarrow\quad
P \lesssim \frac{N^{n-1}}{(2n - 3)!!}
$$

For $n = 2$ this is $P \lesssim N$, the linear capacity of the Hopfield network, with the same ratio of signal to noise, $N/P = 1/\alpha$, as in the crosstalk box. For $n = 3$ the capacity grows as $N^2/3$. Demanding that no bit of a pattern is unstable adds the factor $1/(2\ln N)$ of Problem 2, which gives 360 patterns for $N = 100$ and $n = 3$, in line with the figure.
:::

#### Problem 6: Project, the melting of a memory

Write a Glauber simulation of a Hopfield network with one stored pattern. (a) For $N = 250$, 1000 and 4000 measure the average of $|m|$ against temperature between 0.5 and 1.5, and compare with the solution of $m = \tanh(m/T)$. Why is the average of $|m|$ used and not that of $m$? (b) At $T = 0.8$ collect the histogram of $m$ for $N = 50$ and $N = 100$. Plot $-(T/N)\ln P(m)$ for both sizes on one graph and compare with $f(m)$. (c) Estimate from the histograms how the time between spontaneous reversals of the overlap, from $+m$ to $-m$, grows with $N$. Which quantity of the landscape sets the exponent? (d) Store 10 patterns in the network with $N = 1000$ and repeat (a). Explain the direction in which the curve moves.

#### Problem 7: Correlated patterns

Real pictures are not random. Let each bit of each pattern be $+1$ with the probability $(1 + a)/2$, independently, so that two different patterns have the average overlap $a^2$. (a) Show that the crosstalk on a bit of pattern 1 now has a mean that is not zero, and find how it grows with the number of patterns. (b) For which bits is this mean harmful, and for which helpful? (c) Estimate the number of patterns at which the mean crosstalk alone destabilizes a bit, for $a = 0.2$. Does it depend on $N$? (d) Propose a change of the Hebb rule that removes the mean, and test it in a simulation with $N = 500$.

#### Problem 8: Recall, live

Use the widget of this lecture. (a) With four patterns at zero temperature, load the picture X and press add noise several times before letting the network run. How much noise can the network remove? Does the answer depend on the picture? (b) Raise the number of patterns one at a time and find where the picture is no longer a fixed point. Compare with the estimate of the example in this lecture, and explain why the four pictures fail earlier than random patterns would. (c) With six patterns, press scramble ten times at zero temperature and record how often the network ends in a stored picture, its negative, or neither. (d) Repeat (c) at $T = 0.3$. What has changed, and why?
