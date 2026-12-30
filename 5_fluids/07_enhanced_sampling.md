---
kernelspec:
  name: python3
  display_name: Python 3
---

# Free-Energy Profiles and Enhanced Sampling

[Slides for this lecture](https://dpotoyan.github.io/Statmech4ChemBio/slides/5_fluids/07_enhanced_sampling.html)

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

- A **free-energy profile** $F(\xi) = -k_BT\ln P(\xi)$ is the free energy of the system with one coordinate held at the value $\xi$. Its minima are the states, and its maxima are the barriers between them.
- A barrier many $k_BT$ high is crossed rarely, and an ordinary simulation never samples its top. This is the **rare-event problem**. It is the overlap problem of Lecture 5.6 again.
- A simulation with an added **bias potential** samples a different, known distribution, and the bias can be removed exactly afterward. **Umbrella sampling** uses harmonic restraints in a series of windows, and the **weighted histogram analysis method** joins the windows into one profile.
- **Metadynamics** builds the bias during the run from Gaussian hills. When the hills have filled the wells, the bias is the negative of the profile.
- **Replica exchange** needs no coordinate. Copies of the system at a ladder of temperatures swap configurations, and the cold copy inherits the barrier crossings of the hot ones.
- A bias helps only along the coordinate that is biased. A poor **collective variable** hides the barrier, and it shows up as hysteresis.

:::

### A trajectory that never crosses

[Lecture 5.6](06_free_energy.md) compared two potentials. The other kind of free energy is a profile along a coordinate: the distance between two ions, a dihedral angle, the number of native contacts of a protein. [Lecture 5.2](02_liquids.md) met the first example, the potential of mean force $w(r) = -k_BT\ln g(r)$.

In principle a profile needs no new method. Run a simulation, make a histogram of the coordinate, and take the logarithm. The test case is the double well of [Lecture 5.4](04_MD.md),

$$
U(x) = U_b\,(x^2 - 1)^2, \qquad U_b = 8\,k_BT
$$

sampled by Langevin dynamics with $m = 1$ and a friction rate $\gamma = 5$, in units where $k_BT = 1$. In one dimension there is nothing to average out, so the exact profile is the potential itself. That makes it a test with a known answer.

```{code-cell} python
:tags: [hide-input]
from numba import njit
from scipy import integrate

UB = 8.0                                   # barrier height in units of kT

def U(x):
    return UB * (x**2 - 1)**2

@njit
def force(x):
    return -4.0 * UB * x * (x * x - 1.0)

@njit
def langevin(x, n_steps, kappa, center, seed, kT=1.0, dt=0.01, gamma=5.0, stride=10):
    """Langevin dynamics (m = 1) in U(x) + (kappa / 2)(x - center)^2.
    Returns x every `stride` steps."""
    np.random.seed(seed)
    c1 = np.exp(-gamma * dt); c2 = np.sqrt(kT * (1 - c1 * c1))
    v = np.sqrt(kT) * np.random.randn()
    f = force(x) - kappa * (x - center)
    out = np.empty(n_steps // stride)
    for i in range(n_steps):
        v += 0.5 * dt * f                               # half kick
        x += 0.5 * dt * v                               # half drift
        v = c1 * v + c2 * np.random.randn()             # friction and noise
        x += 0.5 * dt * v                               # half drift
        f = force(x) - kappa * (x - center)
        v += 0.5 * dt * f                               # half kick
        if i % stride == 0:
            out[i // stride] = x
    return out

def count_hops(x):
    """Number of passages from deep in one well to deep in the other."""
    s = np.sign(x[np.abs(x) > 0.6])
    return int(np.sum(s[1:] != s[:-1]))

x_free = langevin(-1.0, 100_000, 0.0, 0.0, seed=3)        # 1000 time units, no restraint
x_long = langevin(-1.0, 20_000_000, 0.0, 0.0, seed=4)     # 200 000 time units
n_long = count_hops(x_long)
print(f"run of 1000 time units:    {count_hops(x_free)} hops, largest x = {x_free.max():.2f}")
print(f"run of 200000 time units:  {n_long} hops, one per {2e5 / n_long:.0f} time units")
```

```{code-cell} python
:tags: [hide-input]
# fig: fe_unbiased
edges = np.linspace(-1.7, 1.7, 86)
xb = 0.5 * (edges[1:] + edges[:-1])
h_free = np.histogram(x_free, edges)[0]
seen = h_free > 0
xg = np.linspace(-1.6, 1.6, 400)

fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.8),
                             gridspec_kw={"wspace": 0.3, "width_ratios": [1.3, 1]})
ax.plot(np.arange(len(x_free)) * 0.1, x_free, lw=0.5, color=TEAL)
ax.axhline(0, color=GRAY, lw=1, ls="--")
ax.text(990, 0.1, "top of the barrier", color=GRAY, ha="right")
ax.set_xlim(0, 1000); ax.set_ylim(-1.7, 1.7)
ax.set_xlabel("time"); ax.set_ylabel("position $x$")

bx.plot(xg, U(xg), color=GRAY, lw=1.6)
bx.plot(xb[seen], -np.log(h_free[seen] / h_free.max()), "o", ms=4, color=TEAL)
bx.text(0.95, 10.8, "exact", color=GRAY, ha="center")
bx.text(-0.62, 10.8, "from the run", color=TEAL, ha="center")
bx.set_ylim(-0.5, 12)
bx.set_xlabel("position $x$"); bx.set_ylabel(r"free energy $F/k_BT$")
plt.show()
```

Fig. An ordinary simulation of the double well. Left: the position during 100 000 steps, started in the left well. Right: the profile $-k_BT\ln P(x)$ from the histogram of this run (points) and the exact profile (gray line).

- **The trajectory never leaves the left well.** In this run nothing says that a second well exists.
- **The histogram gives the left well up to about $7\,k_BT$**, and nothing about the top of the barrier or the other state.
- **A run 200 times longer crosses only a few dozen times**, once in several thousand time units. A histogram of the top would need thousands of crossings.

Three questions follow.

- How can a simulation be made to visit configurations that it avoids, and still give the right probabilities?
- How are pieces of a profile from separate simulations joined into one?
- What can be done when the barriers are not known in advance, or when no good coordinate is known at all?

### Free-energy profiles

A coordinate $\xi(x)$ is a function of the configuration $x$. At equilibrium it has a probability density $P(\xi)$, and the logarithm of that density is a free energy.

:::{important} **Free-energy profile**

$$
F(\xi) = -k_BT\ln P(\xi), \qquad P(\xi) = \big\langle\delta\big(\xi - \xi(x)\big)\big\rangle
$$

- $\xi(x)$: the coordinate, also called a **collective variable**. $P(\xi)$: its probability density at equilibrium.
- The delta function ([Appendix A3](../appendix_a/a3_delta_fourier.md)) selects the configurations with one value of the coordinate. $e^{-\beta F(\xi)}$ is their partition function, with every other degree of freedom integrated out.
- Only differences of $F$ matter. Minima are the stable states, and the height of a maximum above a minimum sets how rarely it is crossed.
- For the distance $r$ between two molecules, $P(r) \propto 4\pi r^2g(r)$. Then $F(r) = w(r) - 2k_BT\ln r$: the profile contains the entropy of the larger shells, which the potential of mean force of Lecture 5.2 leaves out.

:::

The top of the barrier in the figure has a probability density $e^{-8} = 3\times10^{-4}$ of that at the bottom. A simulation that samples the equilibrium distribution faithfully almost never goes there, and the wait for a crossing grows as $e^{\beta U_b}$ (Lecture 6.4 derives it). This is the **rare-event problem**. It is the overlap problem of Lecture 5.6 in another form: the run does not visit the configurations that decide the answer.

:::{note} **Example: populations from a profile**

A profile has two minima. State A is at $F = 0$. State B is $1\,k_BT$ higher, and its basin is three times as wide. Which state is more populated?

**Solution.** The population of a state is the integral of $P(\xi) \propto e^{-\beta F(\xi)}$ over its basin. For a parabolic basin of curvature $k$, the integral is a Gaussian one ([Appendix A1](../appendix_a/a1_gaussian.md)):

$$
p \propto e^{-\beta F_{\min}}\sqrt{2\pi k_BT/k}
$$

The width of the basin is $\sqrt{k_BT/k}$, so

$$
\frac{p_B}{p_A} = 3\,e^{-1} = 1.10
$$

State B is slightly more populated, although its minimum is higher. The depth of a minimum is not the free energy of the state: the width counts as well.
:::

### Umbrella sampling

If the simulation will not go to the barrier, hold it there. Add to the potential a **bias** $w(\xi)$ that depends on the configuration only through the coordinate, and simulate $U + w$. The run now samples the wrong distribution, but it is wrong by a known factor.

:::{important} **Removing a bias**

$$
F(\xi) = -k_BT\ln P^{b}(\xi) - w(\xi) + f, \qquad f = -k_BT\ln\big\langle e^{-\beta w}\big\rangle
$$

- $w(\xi)$: the bias potential. $P^{b}(\xi)$: the distribution of the coordinate in the biased simulation.
- $f$: a constant, the free energy of switching the bias on. It is a free-energy perturbation average ([Lecture 5.6](06_free_energy.md)).
- The result is exact for any bias. The bias only decides where the samples fall.
- This is importance sampling ([Lecture 4.2](../4_ising/01_MC.md)): sample a convenient distribution, and reweight. Torrie and Valleau introduced it in 1977 as **umbrella sampling**.

:::

:::{tip} **Going further: removing the bias**
:class: dropdown

**Step 1: the biased simulation** samples configurations with the Boltzmann weight of $U + w$:

$$
\rho^{b}(x) = \frac{e^{-\beta[U(x) + w(\xi(x))]}}{Z^{b}}
$$

**Step 2: project on the coordinate.** The delta function fixes $\xi(x) = \xi$, so the bias leaves the integral as a constant:

$$
P^{b}(\xi) = \int dx\,\delta\big(\xi - \xi(x)\big)\,\rho^{b}(x) = \frac{Z}{Z^{b}}\,e^{-\beta w(\xi)}\,P(\xi)
$$

**Step 3: the ratio of partition functions** is an average in the unbiased system, as in free-energy perturbation:

$$
\frac{Z^{b}}{Z} = \big\langle e^{-\beta w}\big\rangle = e^{-\beta f}
$$

**Step 4: solve for the unbiased distribution** and take the logarithm:

$$
P(\xi) = P^{b}(\xi)\,e^{\beta[w(\xi) - f]} \quad\Longrightarrow\quad F(\xi) = -k_BT\ln P^{b}(\xi) - w(\xi) + f
$$

- The ideal bias is $w = -F$. Then $P^{b}$ is flat, and every value of the coordinate is visited equally often. But $F$ is the unknown.
- Any average can be recovered in the same way: $\langle A\rangle = \langle A\,e^{\beta w}\rangle_b/\langle e^{\beta w}\rangle_b$.
:::

The practical scheme uses many simulations, called **windows**. Each has a harmonic restraint that holds the coordinate near a center $\xi_k$:

$$
w_k(\xi) = \tfrac12\kappa\,(\xi - \xi_k)^2, \qquad k = 1, \dots, K
$$

Each window samples a narrow stretch of the coordinate well, and some of the stretches lie on top of the barrier.

:::{note} **Example: placing the windows**

For the double well with $U_b = 8\,k_BT$, how stiff must the spring be to hold the particle on top of the barrier? With $\kappa = 50\,k_BT$, how far apart can the centers be?

**Solution.** At the top the potential curves downward, $U''(0) = -4U_b = -32\,k_BT$. The restrained potential has the curvature $\kappa - 32\,k_BT$ there, which must be positive: $\kappa > 32\,k_BT$.

With $\kappa = 50\,k_BT$ the curvature at the top is $18\,k_BT$, and the window has the width $\sqrt{1/18} = 0.24$. At the bottom of a well $U''(\pm1) = 8U_b = 64\,k_BT$, the total curvature is $114\,k_BT$, and the width is $\sqrt{1/114} = 0.094$.

Neighboring histograms must overlap where they are narrowest, so the spacing should be close to 0.1. The runs below use 23 windows with a spacing of 0.125.
:::

```{code-cell} python
:tags: [hide-input]
centers = np.linspace(-1.375, 1.375, 23)
kappa = 50.0
windows = [langevin(c, 22_000, kappa, c, seed=10 + k)[200:]     # 200 time units each
           for k, c in enumerate(centers)]
print(f"{len(centers)} windows of {len(windows[0])} samples, spring constant {kappa:.0f}")
print(f"window at the top:   width of the histogram {windows[11].std():.3f}")
print(f"window at x = 0.5:   mean position {windows[15].mean():.3f}")
```

Each window gives a piece of the profile, $-k_BT\ln P^{b}_k(\xi) - w_k(\xi)$, with its own unknown constant $f_k$. The pieces have the right shape and the wrong heights (middle panel of the figure below).

### Joining the windows

One could slide the pieces by eye until they join. The **weighted histogram analysis method** (WHAM) does it in the best way, using every sample.

:::{important} **Weighted histogram analysis**

$$
P(\xi) = \frac{\sum_k n_k(\xi)}{\sum_k N_k\,e^{-\beta[w_k(\xi) - f_k]}}, \qquad e^{-\beta f_k} = \sum_{\xi}P(\xi)\,e^{-\beta w_k(\xi)}
$$

- $n_k(\xi)$: the number of samples of window $k$ in the histogram bin at $\xi$. $N_k$: the number of samples of window $k$.
- $f_k$: the offset of window $k$, the free energy of switching on its bias.
- The two equations are solved by iteration: start from $f_k = 0$, compute $P$, compute new offsets, and repeat until they stop changing.
- In each bin a window counts in proportion to the samples that it is expected to have there (Kumar and coworkers, 1992).

:::

:::{tip} **Going further: where the equations of the histogram method come from**
:class: dropdown

**Step 1: what one window expects.** By the formula for removing a bias, window $k$ puts into the bin at $\xi$ a fraction $c_k(\xi)P(\xi)$ of its samples:

$$
\langle n_k(\xi)\rangle = N_k\,c_k(\xi)\,P(\xi), \qquad c_k(\xi) = e^{-\beta[w_k(\xi) - f_k]}
$$

**Step 2: the likelihood.** Every window makes this statement about the same $P(\xi)$. The probability of the observed histograms, as a function of $P$, has the logarithm

$$
\ln L = \sum_k\sum_\xi n_k(\xi)\,\ln\big[c_k(\xi)\,P(\xi)\big]
$$

**Step 3: the offsets depend on $P$.** Each biased distribution is normalized, $\sum_\xi c_k(\xi)P(\xi) = 1$, which fixes the offset and its derivative:

$$
e^{-\beta f_k} = \sum_\xi P(\xi)\,e^{-\beta w_k(\xi)}, \qquad \frac{\partial(\beta f_k)}{\partial P(\xi)} = -c_k(\xi)
$$

**Step 4: maximize the likelihood** over the value of $P$ in each bin:

$$
\frac{\partial\ln L}{\partial P(\xi)} = \frac{\sum_k n_k(\xi)}{P(\xi)} - \sum_k N_k\,c_k(\xi) = 0
$$

- Solving for $P(\xi)$ gives the first equation of the box, and Step 3 is the second.
- The estimate is the most probable profile, given all the histograms. In each bin a window has the weight $N_kc_k(\xi)$, large where the window sampled well.
- With bins of zero width and two windows, the equations become the Bennett acceptance ratio of Lecture 5.6. Both are maximum-likelihood estimates of a free energy from samples of several states.
:::

```{code-cell} python
:tags: [hide-input]
def wham(samples, centers, kappa, edges, tol=1e-10):
    """Weighted histogram analysis: the unbiased probability P of each bin
    and the offsets f_k / kT of the windows."""
    xb = 0.5 * (edges[1:] + edges[:-1])
    n = np.array([np.histogram(s, edges)[0] for s in samples])          # counts n_k(xi)
    N = n.sum(1)[:, None]                                               # samples per window
    w = 0.5 * kappa * (xb[None, :] - np.asarray(centers)[:, None])**2   # bias in each bin
    f = np.zeros(len(centers))
    for it in range(20000):
        P = n.sum(0) / (N * np.exp(f[:, None] - w)).sum(0)
        f_new = -np.log((P[None, :] * np.exp(-w)).sum(1))
        if np.max(np.abs(f_new - f)) < tol:
            break
        f = f_new
    return P / P.sum(), f

P_wham, f_wham = wham(windows, centers, kappa, edges)
F_wham = -np.log(np.where(P_wham > 0, P_wham, np.nan))      # empty bins stay undefined
F_wham -= F_wham[np.abs(xb + 1) < 0.2].min()
i_top = np.argmin(np.abs(xb))
inner = np.abs(xb) < 1.3
print(f"barrier from the windows: {F_wham[i_top]:.2f} kT   exact: {UB:.2f} kT")
print(f"largest error for |x| < 1.3: {np.max(np.abs(F_wham - U(xb))[inner]):.2f} kT")
```

```{code-cell} python
:tags: [hide-input]
# fig: fe_umbrella
fig, (ax, bx, cx) = plt.subplots(1, 3, figsize=(11.5, 3.6), gridspec_kw={"wspace": 0.3})
for k, (s, c) in enumerate(zip(windows, centers)):
    color = TEAL if k % 2 == 0 else ORANGE
    hk = np.histogram(s, edges)[0]
    ax.hist(s, bins=edges, color=color, alpha=0.7)
    ok = hk > 20
    piece = -np.log(hk[ok] / hk.sum()) - 0.5 * kappa * (xb[ok] - c)**2
    bx.plot(xb[ok], piece - piece.min(), color=color, lw=1.8)
ax.set_xlabel("position $x$"); ax.set_ylabel("counts")
bx.set_xlabel("position $x$"); bx.set_ylabel(r"pieces of the profile $/k_BT$")

cx.plot(xg, U(xg), color=GRAY, lw=1.6)
cx.plot(xb[seen], -np.log(h_free[seen] / h_free.max()), "s", ms=3, color=TEAL, alpha=0.7)
cx.plot(xb, F_wham, "o", ms=3.5, color=CARDINAL)
cx.text(0.0, 10.6, "windows joined", color=CARDINAL, ha="center")
cx.text(0.0, 9.4, "ordinary run", color=TEAL, ha="center")
cx.set_ylim(-0.5, 12)
cx.set_xlabel("position $x$"); cx.set_ylabel(r"free energy $F/k_BT$")
plt.show()
```

Fig. Umbrella sampling of the double well. Left: the histograms of the 23 windows, in alternating colors. Middle: the piece of the profile from each window, each shifted to start at zero. Right: the profile after the offsets are solved (red points), the exact profile (gray line), and the ordinary run of the first figure (teal squares).

- **Neighboring histograms overlap**, and together they cover the whole coordinate, including the top of the barrier.
- **Each piece has the right slope and an arbitrary height.** The overlap between neighbors is what fixes the heights.
- **The joined profile follows the exact one to a few tenths of $k_BT$**, barrier included. The 23 windows together used as many steps as five of the ordinary runs.
- **Each window is an ordinary equilibrium simulation.** The gain comes from never waiting for a rare event.

### Metadynamics

Umbrella sampling needs the windows placed in advance, which requires knowing roughly where the profile goes. **Metadynamics** lets the simulation find out. It builds the bias while it runs: at regular intervals a small Gaussian hill is added at the current value of the coordinate.

:::{important} **Metadynamics**

$$
\begin{gathered}
V(\xi, t) = \sum_{t' < t}h\,\exp\!\Big[-\frac{\big(\xi - \xi(t')\big)^2}{2s^2}\Big] \\[1ex]
V(\xi, t\to\infty) \simeq -F(\xi) + \text{const}
\end{gathered}
$$

- $V(\xi, t)$: the bias at time $t$. $h$ and $s$: the height and the width of a hill. $\xi(t')$: where the coordinate was when the hill was added.
- The hills push the system away from where it has already been. A well fills up, the system spills over the lowest barrier, and the next well fills.
- When every well is full, $F + V$ is flat and the coordinate diffuses freely. The bias is then a negative image of the profile.
- Nothing about the profile is needed in advance, only the coordinate (Laio and Parrinello, 2002).

:::

Hills of fixed height never stop arriving. The estimate therefore keeps fluctuating around the right answer, by an amount that grows with the height of a hill.

### Well-tempered metadynamics

The remedy is to let the hills shrink where the bias is already high.

:::{important} **Well-tempered metadynamics**

$$
\begin{gathered}
h(t') = h_0\,e^{-V(\xi(t'),\,t')/k_B\Delta T} \\[1ex]
V(\xi, t\to\infty) = -\frac{\Delta T}{T + \Delta T}\,F(\xi) + \text{const}
\end{gathered}
$$

- $\Delta T$: a parameter with the units of temperature. $h_0$: the height of the first hill.
- The bias converges, to a fixed fraction of the profile. The profile is recovered as $F = -\frac{T + \Delta T}{\Delta T}V$.
- The coordinate is sampled as if it were at the temperature $T + \Delta T$, while every other degree of freedom stays at $T$.
- $\Delta T \to \infty$ is ordinary metadynamics, and $\Delta T = 0$ is no bias at all (Barducci, Bussi and Parrinello, 2008).

:::

:::{tip} **Going further: what the well-tempered bias converges to**
:class: dropdown

**Step 1: how fast the bias grows.** Hills arrive at $\xi$ in proportion to the time spent there, which is the distribution under the current bias, $e^{-\beta[F + V]}$. Each arrives with the reduced height:

$$
\frac{\partial V(\xi, t)}{\partial t} \propto e^{-V(\xi)/k_B\Delta T}\;e^{-[F(\xi) + V(\xi)]/k_BT}
$$

**Step 2: a shape that no longer changes.** The bias keeps its shape when it grows at the same rate at every $\xi$. The exponent must then be independent of $\xi$:

$$
\frac{V(\xi)}{k_B\Delta T} + \frac{F(\xi) + V(\xi)}{k_BT} = \text{const}
$$

**Step 3: solve for the bias:**

$$
V(\xi) = -\frac{\Delta T}{T + \Delta T}\,F(\xi) + \text{const}
$$

**Step 4: the distribution that is sampled** follows from $F + V = F\,T/(T + \Delta T)$:

$$
P_V(\xi) \propto e^{-[F(\xi) + V(\xi)]/k_BT} = e^{-F(\xi)/k_B(T + \Delta T)}
$$

- Every barrier along the coordinate is lowered by the factor $T/(T + \Delta T)$. Nothing else in the system is heated.
- For $\Delta T \to \infty$ the first factor of Step 1 is 1, and the growth is uniform only when $F + V$ is flat. That is ordinary metadynamics.
- The bias keeps growing as a whole, as $k_B\Delta T\ln t$, while its shape stays fixed. The hills become smaller and smaller, and the noise of the estimate dies out.
:::

:::{note} **Example: choosing $\Delta T$**

A conformational change at 300 K has a barrier of $12\,k_BT$. Which $\Delta T$ lowers the barrier that the coordinate feels to $3\,k_BT$?

**Solution.** The effective barrier is the true one times $T/(T + \Delta T)$:

$$
\frac{T}{T + \Delta T} = \frac{3}{12} \quad\Longrightarrow\quad \Delta T = 3T = 900\ \mathrm{K}
$$

The coordinate is sampled as if at 1200 K, and the crossings are $e^{9} = 8000$ times more frequent. The solvent and the rest of the molecule stay at 300 K.
:::

```{code-cell} python
:tags: [hide-input]
@njit
def metadynamics(x, n_steps, height, width, dT, seed, grid, n_snap=40, pace=50,
                 kT=1.0, dt=0.01, gamma=5.0):
    """Langevin dynamics with a bias V(x, t) of Gaussian hills, stored on a grid.
    dT = 0: hills of fixed height. dT > 0: well-tempered."""
    np.random.seed(seed)
    V = np.zeros(len(grid)); dx = grid[1] - grid[0]
    c1 = np.exp(-gamma * dt); c2 = np.sqrt(kT * (1 - c1 * c1))
    v = np.sqrt(kT) * np.random.randn()
    j = min(max(int((x - grid[0]) / dx), 0), len(grid) - 2)
    f = force(x) - (V[j + 1] - V[j]) / dx
    traj = np.empty(n_steps // pace); snaps = np.empty((n_snap, len(grid)))
    every = (n_steps // pace) // n_snap
    for i in range(n_steps):
        v += 0.5 * dt * f
        x += 0.5 * dt * v
        v = c1 * v + c2 * np.random.randn()
        x += 0.5 * dt * v
        j = min(max(int((x - grid[0]) / dx), 0), len(grid) - 2)
        f = force(x) - (V[j + 1] - V[j]) / dx              # potential plus bias
        v += 0.5 * dt * f
        if (i + 1) % pace == 0:                            # add a hill where the particle is
            k = (i + 1) // pace - 1
            w = height
            if dT > 0:
                w = height * np.exp(-V[j] / dT)
            V += w * np.exp(-0.5 * ((grid - x) / width)**2)
            traj[k] = x
            if (k + 1) % every == 0:
                snaps[(k + 1) // every - 1] = V
    return traj, snaps

grid = np.linspace(-2.2, 2.2, 441)
dT = 9.0                                                   # the coordinate feels T + dT = 10 T
x_meta, V_meta = metadynamics(-1.0, 400_000, 0.2, 0.1, 0.0, 1, grid)
x_wt, V_wt = metadynamics(-1.0, 400_000, 0.2, 0.1, dT, 1, grid)

def barrier(F):
    """Barrier of a profile on the grid: its value at 0 above the mean of the two minima."""
    return F[len(grid) // 2] - 0.5 * (F[grid < 0].min() + F[grid > 0].min())

b_meta = [barrier(-V) for V in V_meta[-10:]]
b_wt = [barrier(-(1 + dT) / dT * V) for V in V_wt[-10:]]
print(f"first crossing after {np.argmax(x_meta > 0.6) * 0.5:.0f} time units, "
      f"{count_hops(x_meta)} hops in 4000")
print(f"barrier, fixed hills:   {np.mean(b_meta):.2f} +- {np.std(b_meta):.2f} kT")
print(f"barrier, well-tempered: {np.mean(b_wt):.2f} +- {np.std(b_wt):.2f} kT   (exact {UB:.0f})")
```

```{code-cell} python
:tags: [hide-input]
# fig: fe_metad
fig, (ax, bx, cx) = plt.subplots(1, 3, figsize=(11.5, 3.6), gridspec_kw={"wspace": 0.3})
_, V_early = metadynamics(-1.0, 12_000, 0.2, 0.1, 0.0, 1, grid, n_snap=12)   # the first 120 time units
for k, shade in zip([11, 5, 2, 0], plt.cm.Oranges(np.linspace(0.9, 0.35, 4))):
    ax.fill_between(grid, U(grid), U(grid) + V_early[k], color=shade, alpha=0.6, lw=0)
    ax.plot(grid, U(grid) + V_early[k], color=shade, lw=1.4, label=f"$t = {10 * (k + 1)}$")
ax.plot(grid, U(grid), color="0.2", lw=1.8)
ax.set_xlim(-1.8, 1.8); ax.set_ylim(-0.5, 15)
ax.set_xlabel("position $x$"); ax.set_ylabel(r"$(U + V)/k_BT$")
handles, labels = ax.get_legend_handles_labels()
ax.legend(handles[::-1], labels[::-1], loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4,
          frameon=False, handlelength=1.0, columnspacing=1.0, fontsize=10)

t_meta = (np.arange(len(x_meta)) + 1) * 0.5
bx.plot(t_meta[:1600], x_meta[:1600], lw=0.6, color=TEAL)
bx.axhline(0, color=GRAY, lw=1, ls="--")
bx.set_xlim(0, 800); bx.set_ylim(-2, 2)
bx.set_xlabel("time"); bx.set_ylabel("position $x$")

inside = np.abs(grid) < 1.45
for V, scale, color, label in [(V_meta[-1], 1.0, ORANGE, "fixed hills"),
                               (V_wt[-1], (1 + dT) / dT, CARDINAL, "well-tempered")]:
    F_est = -scale * V
    F_est = F_est - 0.5 * (F_est[grid < 0].min() + F_est[grid > 0].min())
    cx.plot(grid[inside], F_est[inside], color=color, lw=1.8, label=label)
cx.plot(grid[inside], U(grid[inside]), color=GRAY, lw=1.4, ls="--", label="exact")
cx.set_ylim(-0.8, 12)
cx.set_xlabel("position $x$"); cx.set_ylabel(r"free energy $F/k_BT$")
cx.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False,
          handlelength=1.0, columnspacing=1.0, fontsize=10)
plt.show()
```

Fig. Metadynamics of the double well, with a hill of height $0.2\,k_BT$ and width 0.1 every 50 steps. Left: the potential (dark line) and the potential plus the bias at four times. Middle: the position during the first 800 time units. Right: the estimates of the profile after 4000 time units, from hills of fixed height and from well-tempered hills with $\Delta T = 9T$, against the exact profile (dashed).

- **The hills fill the left well from the bottom up**, and the particle leaves it when a few $k_BT$ are left to climb.
- **The particle that needed thousands of time units for one crossing now crosses after a few tens**, and then goes back and forth freely.
- **Fixed hills give an estimate with a ripple** of a fraction of $k_BT$, which never dies out. Averaging the bias over time removes most of it.
- **The well-tempered estimate is smooth**, and its barrier settles close to the exact one.

The widget runs metadynamics on the same double well, with overdamped dynamics. Start with the bias off, then switch it on and watch the well fill.

```{anywidget} ../widgets/metadynamics.mjs
{"kT": 0.15, "height": 0.03, "width": 0.1}
```

- **With the bias off the particle stays in its well.** The barrier is nearly $7\,k_BT$ at this temperature.
- **Large hills fill the well quickly and leave a rough estimate.** Small hills are slow and smooth.
- **The well-tempered switch makes the hills shrink as they pile up**, and the error of the barrier settles down.

### Replica exchange

Both methods need a coordinate to bias. **Replica exchange**, also called parallel tempering, needs none. It uses the one variable that helps with every barrier at once, the temperature.

Run $R$ copies of the system, the **replicas**, at temperatures $T_1 < T_2 < \dots < T_R$. $T_1$ is the temperature of interest, and $T_R$ is high enough for barriers to be crossed easily. At intervals, two neighboring replicas propose to swap their configurations.

:::{important} **Replica exchange**

$$
p_{\rm acc} = \min\Big\{1,\ e^{(\beta_i - \beta_j)\,[U(x_i) - U(x_j)]}\Big\}
$$

- $x_i$, $x_j$: the configurations that are now at the temperatures $T_i$ and $T_j$. $\beta_i = 1/k_BT_i$.
- If the colder replica holds the configuration of higher energy, the swap is always accepted. Otherwise it is accepted with a Boltzmann factor.
- Each temperature keeps sampling its own canonical distribution, exactly.
- A configuration wanders up and down the ladder of temperatures. It crosses barriers while it is hot and brings the new state down when it cools (Swendsen and Wang, 1986; Sugita and Okamoto, 1999).

:::

:::{tip} **Going further: the swap rule from detailed balance**
:class: dropdown

**Step 1: the joint distribution.** The replicas do not interact, so the probability of finding $x_i$ at $T_i$ and $x_j$ at $T_j$ is a product:

$$
\rho(x_i, x_j) \propto e^{-\beta_iU(x_i)}\,e^{-\beta_jU(x_j)}
$$

**Step 2: the state after the swap** has $x_j$ at $T_i$ and $x_i$ at $T_j$:

$$
\rho(x_j, x_i) \propto e^{-\beta_iU(x_j)}\,e^{-\beta_jU(x_i)}
$$

**Step 3: the Metropolis rule** ([Lecture 4.3](../4_ising/02_MCMC.md)) accepts a move with the probability $\min\{1, \rho_{\rm new}/\rho_{\rm old}\}$. The ratio is

$$
\frac{\rho(x_j, x_i)}{\rho(x_i, x_j)} = e^{(\beta_i - \beta_j)\,[U(x_i) - U(x_j)]}
$$

- The swap is a Monte Carlo move in the joint system of all replicas, and detailed balance keeps the product distribution stationary.
- Only the potential energies enter. After a swap the velocities are drawn again, or rescaled, for the new temperature.
- Nothing in the argument is special to temperature. Replicas can differ in any parameter of the potential, with $\beta_iU$ replaced by $\beta U_i$.
:::

:::{note} **Example: will the swap be accepted?**

Two replicas run at $k_BT_i = 1.0$ and $k_BT_j = 1.5$, in the same units as the energy. The cold one has the potential energy $U(x_i) = 2$ and the hot one $U(x_j) = 5$. What is the probability that a swap is accepted? What if the energies were the other way around?

**Solution.** The exponent is

$$
(\beta_i - \beta_j)\,[U(x_i) - U(x_j)] = \Big(1 - \frac{1}{1.5}\Big)(2 - 5) = -1.0
$$

so the swap is accepted with the probability $e^{-1} = 0.37$. With the energies exchanged the exponent is $+1.0$, and the swap is always accepted: the cold replica is glad to give away a configuration of high energy.
:::

```{code-cell} python
:tags: [hide-input]
@njit
def replica_exchange(kTs, n_blocks, seed, block=50, dt=0.01, gamma=5.0):
    """Langevin replicas at the temperatures kTs. Every `block` steps
    neighbors try to swap their configurations."""
    np.random.seed(seed)
    R = len(kTs)
    x = -np.ones(R); v = np.sqrt(kTs) * np.random.randn(R)
    walker = np.arange(R)                                  # which walker is at each temperature
    xs = np.empty((n_blocks, R)); who = np.empty((n_blocks, R), dtype=np.int64)
    accepted = np.zeros(R - 1)
    for b in range(n_blocks):
        for r in range(R):                                 # ordinary dynamics at each temperature
            c1 = np.exp(-gamma * dt); c2 = np.sqrt(kTs[r] * (1 - c1 * c1))
            xr = x[r]; vr = v[r]; f = force(xr)
            for i in range(block):
                vr += 0.5 * dt * f; xr += 0.5 * dt * vr
                vr = c1 * vr + c2 * np.random.randn()
                xr += 0.5 * dt * vr; f = force(xr); vr += 0.5 * dt * f
            x[r] = xr; v[r] = vr
        for r in range(b % 2, R - 1, 2):                   # swap attempts between neighbors
            dbeta = 1 / kTs[r] - 1 / kTs[r + 1]
            dU = UB * (x[r]**2 - 1)**2 - UB * (x[r + 1]**2 - 1)**2
            if np.random.rand() < np.exp(dbeta * dU):
                x[r], x[r + 1] = x[r + 1], x[r]
                walker[r], walker[r + 1] = walker[r + 1], walker[r]
                v[r] = np.sqrt(kTs[r]) * np.random.randn()         # new velocities
                v[r + 1] = np.sqrt(kTs[r + 1]) * np.random.randn()
                accepted[r] += 1
        xs[b] = x; who[b] = walker
    return xs, who, accepted / (n_blocks / 2)

kTs = 8.0 ** (np.arange(6) / 5)                            # a geometric ladder from kT = 1 to 8
xs, who, acc = replica_exchange(kTs, 2000, seed=1)         # 1000 time units for each replica
print("temperatures kT:", np.round(kTs, 2))
print("swap acceptance:", np.round(acc, 2))
print(f"hops of the cold replica in 1000 time units: {count_hops(xs[:, 0])}")
print(f"hops of a single run of the same length:     {count_hops(x_free)}")
print(f"fraction of the cold replica on the right:   {np.mean(xs[:, 0] > 0):.2f}")
```

```{code-cell} python
:tags: [hide-input]
# fig: fe_remd
t_blocks = (np.arange(len(xs)) + 1) * 0.5
level = np.argmax(who == 0, axis=1)                        # temperature index of walker 0
fig, (ax, bx, cx) = plt.subplots(1, 3, figsize=(11.5, 3.6), gridspec_kw={"wspace": 0.32})
ax.step(t_blocks[:400], kTs[level[:400]], where="post", color=ORANGE, lw=1)
ax.set_yscale("log"); ax.set_yticks(kTs); ax.set_yticklabels([f"{t:.1f}" for t in kTs])
ax.minorticks_off()
ax.set_xlabel("time"); ax.set_ylabel(r"$k_BT$ of one configuration")

bx.plot(t_blocks, xs[:, 0], ".", ms=2, color=TEAL)
bx.axhline(0, color=GRAY, lw=1, ls="--")
bx.set_ylim(-1.8, 1.8)
bx.set_xlabel("time"); bx.set_ylabel(r"position $x$ at $k_BT = 1$")

Z_x = integrate.quad(lambda x: np.exp(-U(x)), -3, 3)[0]
cx.hist(xs[:, 0], bins=np.linspace(-1.6, 1.6, 41), density=True, color=TEAL, alpha=0.45)
cx.plot(xg, np.exp(-U(xg)) / Z_x, color=CARDINAL, lw=1.6)
cx.text(0.0, 2.75, "Boltzmann", color=CARDINAL, ha="center")
cx.text(0.0, 2.35, "replica at $k_BT = 1$", color=TEAL, ha="center")
cx.set_ylim(0, 3.2)
cx.set_xlabel("position $x$"); cx.set_ylabel("probability density")
plt.show()
```

Fig. Replica exchange of the double well with six temperatures from $k_BT = 1$ to 8. Left: the temperature of one configuration during the first 200 time units. Middle: the position in the replica at $k_BT = 1$. Right: the histogram of that replica (teal) against the Boltzmann distribution (red).

- **A configuration performs a random walk in temperature.** It visits the top of the ladder, where the barrier is $1\,k_BT$, and comes back.
- **The cold replica changes wells hundreds of times** in a run where the single trajectory did not change once.
- **Its histogram is the Boltzmann distribution at $k_BT = 1$**, with both wells equally filled. No coordinate was specified anywhere.

The price is the number of replicas. A swap is accepted only if the energy distributions of neighboring temperatures overlap, and those distributions become narrow, relative to their separation, as the system grows. The spacing of the temperatures must shrink as $1/\sqrt N$ for $N$ atoms (Problem 4). A solvated protein needs dozens of replicas where this model needed six.

Temperature also does nothing for an entropic barrier, a narrow passage that is as hard to find hot as cold. And exchanges can be made in other parameters: swapping between the windows of an umbrella calculation, or between the $\lambda$ values of an alchemical one, is common practice.

### The coordinate decides

Umbrella sampling and metadynamics speed up the motion along the coordinate that is biased, and only along it. If the slow motion of the system lies in another direction, the bias does not help, and the profile can mislead. Choosing the collective variable is the hardest part of the calculation.

A model in two dimensions shows what goes wrong. Two valleys, A and B, run parallel to the $x$ axis. They are far apart in $x$ and close in $y$, so $x$ tells the states apart best and looks like the natural choice. But the valleys overlap in $x$, and the ridge between them must be crossed in $y$.

```{code-cell} python
:tags: [hide-input]
KX, KY, XC, YC = 0.5, 30.0, 1.5, 0.5       # valley A around (-1.5, -0.5), valley B around (1.5, 0.5)

@njit
def U2(x, y):
    a = KX * (x + XC)**2 + KY * (y + YC)**2
    b = KX * (x - XC)**2 + KY * (y - YC)**2
    m = min(a, b)
    return m - np.log(np.exp(m - a) + np.exp(m - b))        # -ln(exp(-a) + exp(-b))

@njit
def force2(x, y):
    a = KX * (x + XC)**2 + KY * (y + YC)**2
    b = KX * (x - XC)**2 + KY * (y - YC)**2
    m = min(a, b); wa = np.exp(m - a); wb = np.exp(m - b)
    fx = -2 * KX * (wa * (x + XC) + wb * (x - XC)) / (wa + wb)
    fy = -2 * KY * (wa * (y + YC) + wb * (y - YC)) / (wa + wb)
    return fx, fy

@njit
def sweep(centers, along_x, kappa, x, y, seed, n_steps=20_000, dt=0.01, gamma=5.0):
    """Umbrella windows along x or along y, visited in order.
    Each window starts where the previous one ended."""
    np.random.seed(seed)
    c1 = np.exp(-gamma * dt); c2 = np.sqrt(1 - c1 * c1)
    vx = np.random.randn(); vy = np.random.randn()
    out = np.empty((len(centers), n_steps // 10, 2))
    for k in range(len(centers)):
        for i in range(n_steps):
            for half in range(2):                           # kick, drift, noise, drift, kick
                fx, fy = force2(x, y)
                if along_x: fx -= kappa * (x - centers[k])
                else: fy -= kappa * (y - centers[k])
                vx += 0.5 * dt * fx; vy += 0.5 * dt * fy
                if half == 0:
                    x += 0.5 * dt * vx; y += 0.5 * dt * vy
                    vx = c1 * vx + c2 * np.random.randn(); vy = c1 * vy + c2 * np.random.randn()
                    x += 0.5 * dt * vx; y += 0.5 * dt * vy
            if i % 10 == 0:
                out[k, i // 10, 0] = x; out[k, i // 10, 1] = y
    return out

print(f"minima: {U2(-XC, -YC):.2f} and {U2(XC, YC):.2f} kT, saddle between them: {U2(0.0, 0.0):.2f} kT")
```

The exact profile along $x$ follows from integrating out $y$, and the one along $y$ from integrating out $x$. Umbrella sampling is then run along each coordinate twice: once with the windows visited from A to B, and once from B to A. Each window starts from the last configuration of the one before.

```{code-cell} python
:tags: [hide-input]
cx_, kx_ = np.linspace(-2.5, 2.5, 21), 8.0
cy_, ky_ = np.linspace(-0.8, 0.8, 21), 150.0
ex, ey = np.linspace(-3.2, 3.2, 81), np.linspace(-1.0, 1.0, 81)
xm, ym = 0.5 * (ex[1:] + ex[:-1]), 0.5 * (ey[1:] + ey[:-1])

runs = {"x, A to B": sweep(cx_, True, kx_, -XC, -YC, 1),
        "x, B to A": sweep(cx_[::-1].copy(), True, kx_, XC, YC, 2),
        "y, A to B": sweep(cy_, False, ky_, -XC, -YC, 3, 200_000),
        "y, B to A": sweep(cy_[::-1].copy(), False, ky_, XC, YC, 4, 200_000)}
prof = {}
with np.errstate(divide="ignore"):
    for name, r in runs.items():
        col = 0 if name[0] == "x" else 1
        c, k, e = (cx_, kx_, ex) if col == 0 else (cy_, ky_, ey)
        c = c if "A to B" in name else c[::-1]
        prof[name] = -np.log(wham([w[200:, col] for w in r], c, k, e)[0])

def two_valleys(u, K, c):
    """Exact profile along one coordinate, with the other one integrated out."""
    return -np.log(np.exp(-K * (u + c)**2) + np.exp(-K * (u - c)**2))

F_x, F_y = two_valleys(xm, KX, XC), two_valleys(ym, KY, YC)
print(f"exact barrier along x: {two_valleys(0.0, KX, XC) - two_valleys(XC, KX, XC):.2f} kT, "
      f"along y: {two_valleys(0.0, KY, YC) - two_valleys(YC, KY, YC):.2f} kT")
for cv, grid_cv, pos in [("x", xm, XC), ("y", ym, YC)]:
    ia, ib = np.argmin(np.abs(grid_cv + pos)), np.argmin(np.abs(grid_cv - pos))
    d = [prof[f"{cv}, {way}"][ib] - prof[f"{cv}, {way}"][ia] for way in ("A to B", "B to A")]
    print(f"F(B) - F(A) along {cv}: {d[0]:+.2f} kT (A to B), {d[1]:+.2f} kT (B to A), exact 0")
```

```{code-cell} python
:tags: [hide-input]
# fig: fe_cv
X, Y = np.meshgrid(np.linspace(-3.4, 3.4, 220), np.linspace(-1.15, 1.15, 160))
Z = -np.log(np.exp(-(KX * (X + XC)**2 + KY * (Y + YC)**2))
            + np.exp(-(KX * (X - XC)**2 + KY * (Y - YC)**2)))

def shifted(F):
    return F - F[np.isfinite(F)].min()

fig, (ax, bx, cx) = plt.subplots(1, 3, figsize=(11.5, 3.6), gridspec_kw={"wspace": 0.3})
ax.contourf(X, Y, np.minimum(Z, 14), levels=np.arange(0, 14.1, 1), cmap="Greys_r", alpha=0.75)
for name, color in [("x, A to B", ORANGE), ("x, B to A", PURPLE)]:
    ax.plot(runs[name][:, 200:, 0].mean(1), runs[name][:, 200:, 1].mean(1), "o-",
            color=color, ms=3.5, lw=1.2)
ax.text(-XC, -YC - 0.42, "A", ha="center"); ax.text(XC, YC + 0.28, "B", ha="center")
ax.set_xlabel("$x$"); ax.set_ylabel("$y$")

for panel, grid_cv, exact, cv in [(bx, xm, F_x, "x"), (cx, ym, F_y, "y")]:
    panel.plot(grid_cv, shifted(exact), color=GRAY, lw=1.6, label="exact")
    panel.plot(grid_cv, shifted(prof[f"{cv}, A to B"]), "o", ms=3.5, color=ORANGE, label="A to B")
    panel.plot(grid_cv, shifted(prof[f"{cv}, B to A"]), "s", ms=3.5, color=PURPLE, label="B to A")
    panel.set_ylim(-0.5, 9)
    panel.set_xlabel(f"${cv}$"); panel.set_ylabel(rf"$F({cv})/k_BT$")
bx.set_xlim(-3, 3)
bx.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False,
          handlelength=1.0, columnspacing=1.0, fontsize=10)
plt.show()
```

Fig. A poor and a good collective variable. Left: the energy landscape (darker is lower, contours every $k_BT$) with the mean position in each window of the two sweeps along $x$. Middle: the profile along $x$, exact (gray line) and from umbrella sampling in the two directions. Right: the same along $y$.

- **The exact profile along $x$ hides the barrier.** It has a bump of less than half a $k_BT$, although every path from A to B climbs about $8\,k_BT$. Near the middle both valleys are populated at the same $x$, and the integral over $y$ averages over them.
- **The calculation along $x$ does not even reproduce that profile.** The windows pull the system along its own valley, uphill, until it happens to fall across the ridge. That happens at a different place on the way out and on the way back.
- **The two sweeps disagree: this is hysteresis.** It means that the windows did not equilibrate in the direction that was not biased.
- **Along $y$ the profile shows the barrier**, and the two sweeps agree with each other and with the exact curve.

A profile is a projection, and a projection on the wrong coordinate can make two states with a wall between them look like neighbors. A good collective variable tells the states apart, and the barrier lies along it, so that everything else relaxes quickly at each of its values. Even along $y$ the other coordinate is not free: in the windows on the ridge the system must still diffuse in $x$ from one valley to the other, which is why those windows were run ten times longer. In a real system the choice comes from chemical insight, from trial and error, and more and more from methods that learn the coordinate from data.

### Checking a free-energy calculation

A free-energy calculation always returns a number. Whether the number means anything has to be checked, and the examples of this lecture and of Lecture 5.6 suggest how.

- **Overlap.** Plot the histograms of neighboring windows, or the distributions of $\Delta U$ from the two ends of a stage. If they do not overlap, add intermediates.
- **Both directions.** Compute each stage forward and backward, and each profile by sweeping both ways. Agreement does not prove convergence, but disagreement proves the lack of it.
- **Time.** Split the run into blocks, as in [Lecture 5.5](05_lj_fluid.md), and estimate the free energy from each. A drift from block to block means that something slow has not relaxed.
- **Independent estimators.** Perturbation in each direction, the acceptance ratio and thermodynamic integration use the same data differently. When the sampling is adequate they agree.
- **Closure.** The free-energy changes around a closed cycle must add up to zero.

The methods of the two lectures answer different questions.

```{list-table}
:header-rows: 1
:widths: 28 24 24 24

* - Question
  - Method
  - What it needs
  - Where it fails
* - $\Delta F$ between two similar potentials
  - perturbation in stages, acceptance ratio
  - samples at both ends of each stage
  - poor overlap between neighbors
* - $\Delta F$ along a smooth path
  - thermodynamic integration
  - $\langle\partial U/\partial\lambda\rangle$ at several $\lambda$
  - steep integrand, too few points
* - Binding, solvation, mutation
  - alchemical cycle
  - a path with a flat integrand
  - slow rearrangements at fixed $\lambda$
* - Profile along a known coordinate
  - umbrella sampling
  - overlapping windows
  - slow motion in other directions
* - Profile on an unexplored landscape
  - metadynamics
  - one to three good coordinates
  - hidden barriers, many coordinates
* - No good coordinate known
  - replica exchange
  - a ladder of temperatures
  - large systems, entropic barriers
```

None of these methods gives a rate. A profile gives the exponential factor of a rate constant, and Lecture 6.4 supplies the rest. Lecture 6.6 shows that the system need not even stay at equilibrium: the Jarzynski equality gives $\Delta F$ from the work of switching $\lambda$ at any speed.

### Summary

```{list-table}
:header-rows: 1
:widths: 22 38 40

* - Idea
  - Key equation
  - What it says
* - Free-energy profile
  - $F(\xi) = -k_BT\ln P(\xi)$
  - The free energy at one value of a coordinate, with everything else averaged out.
* - Removing a bias
  - $F = -k_BT\ln P^{b} - w + f$
  - A biased run samples a known distribution, and the bias is subtracted afterward.
* - Weighted histograms
  - $P = \sum_k n_k\big/\sum_k N_k\,e^{-\beta(w_k - f_k)}$
  - Windows are joined by solving for their offsets, using every sample.
* - Metadynamics
  - $V(\xi, t\to\infty) \simeq -F(\xi)$
  - Hills fill the wells until the bias is the negative of the profile.
* - Well-tempered metadynamics
  - $V \to -\frac{\Delta T}{T + \Delta T}F$
  - Shrinking hills converge, and the coordinate feels $T + \Delta T$.
* - Replica exchange
  - $p_{\rm acc} = \min\{1, e^{\Delta\beta\,\Delta U}\}$
  - Swaps along a ladder of temperatures carry barrier crossings down to the cold replica.
```

Further reading: D. Frenkel and B. Smit, *Understanding Molecular Simulation*, chapter 7; G. M. Torrie and J. P. Valleau, J. Comput. Phys. **23**, 187 (1977); S. Kumar and coworkers, J. Comput. Chem. **13**, 1011 (1992); A. Laio and M. Parrinello, Proc. Natl. Acad. Sci. USA **99**, 12562 (2002); A. Barducci, G. Bussi and M. Parrinello, Phys. Rev. Lett. **100**, 020603 (2008); Y. Sugita and Y. Okamoto, Chem. Phys. Lett. **314**, 141 (1999).

Module 5 ends here. Everything so far was about equilibrium, where time enters only as a way to take averages. Module 6 turns to time itself, and [Lecture 6.1](../6_kinetics/01_langevin.md) starts with the Langevin equation that served here as a thermostat.

### Problems

Problems 1 to 5 come with worked solutions. Problems 6 to 8 are for class and homework, without solutions.

#### Problem 1: The curvature of a profile from one window

In the window at the top of the barrier, with $\xi_k = 0$ and $\kappa = 50\,k_BT$, the histogram of positions is close to a Gaussian with the standard deviation $s = 0.21$. What is the curvature of the free-energy profile at the top?

:::{admonition} **Solution**
:class: dropdown solution

A Gaussian histogram of width $s$ centered at $\xi_k$ means that $-k_BT\ln P^{b}_k = k_BT(\xi - \xi_k)^2/2s^2$ up to a constant. Removing the bias gives

$$
F(\xi) = \frac{k_BT}{2s^2}(\xi - \xi_k)^2 - \frac{\kappa}{2}(\xi - \xi_k)^2 + \text{const}
$$

The curvature of the profile is the difference of two curvatures:

$$
F'' = \frac{k_BT}{s^2} - \kappa = \frac{k_BT}{(0.21)^2} - 50\,k_BT = -27\,k_BT
$$

The exact value is $U''(0) = -4U_b = -32\,k_BT$. The window is wider than the spring alone would make it, $\sqrt{1/50} = 0.14$, because the profile pushes the particle away from the top. The extra width measures the negative curvature. The estimate falls short by 15% because the histogram is not exactly Gaussian: away from the top the potential turns upward again, which narrows it.
:::

#### Problem 2: The spring measures the mean force

(a) Show that in each window the slope of the profile, averaged over the window, is $\langle F'\rangle_k = \kappa(\xi_k - \bar\xi_k)$, where $\bar\xi_k$ is the mean position. (b) The window centered at $\xi_k = 0.5$ with $\kappa = 50\,k_BT$ has the mean position 0.70. Find the mean slope and compare with the exact slope at the mean position.

:::{admonition} **Solution**
:class: dropdown solution

(a) The biased distribution is $P^{b}_k \propto e^{-\beta[F(\xi) + w_k(\xi)]}$. It vanishes far from the window, so the integral of its derivative is zero:

$$
0 = \int d\xi\,\frac{dP^{b}_k}{d\xi} = -\beta\,\big\langle F'(\xi) + \kappa(\xi - \xi_k)\big\rangle_k
$$

The mean force of the system, $-\langle F'\rangle_k$, is balanced by the mean force of the spring, $\kappa(\xi_k - \bar\xi_k)$. The result is exact.

(b) The mean slope is

$$
\langle F'\rangle_k = 50\,k_BT\times(0.5 - 0.70) = -10\,k_BT
$$

The exact slope at the mean position is $U'(x) = 4U_bx(x^2 - 1) = 32\times0.70\times(-0.51)\,k_BT = -11.4\,k_BT$. The two differ by 10% because the profile is curved across the window. A stiffer spring makes the window narrower and the difference smaller.

The particle sits 0.20 beyond the center of its window, pulled toward the well. Each window therefore measures one value of the mean force, and the profile is the integral of these values over the coordinate. This is thermodynamic integration (Lecture 5.6) with the coordinate in the role of $\lambda$, and it is called umbrella integration. It needs no overlap of histograms, only centers close enough for the integral.
:::

#### Problem 3: How long does it take to fill a well?

The metadynamics run of this page adds a hill of height $h = 0.2\,k_BT$ and width $s = 0.1$ every 0.5 time units. (a) The area between the potential and the level of the barrier top, in one well, is $0.754\,U_b$. How long does it take to fill the well? (b) The area below a level $3\,k_BT$ under the top is 2.79 $k_BT$. Compare both times with the first crossing in the run. (c) What changes if the hills are half as high?

:::{admonition} **Solution**
:class: dropdown solution

(a) One hill has the area $hs\sqrt{2\pi} = 0.2\times0.1\times2.51 = 0.050\,k_BT$. The well has the area $0.754\times8 = 6.0\,k_BT$, so it takes 120 hills, which is 60 time units.

(b) Filling the well to within $3\,k_BT$ of the top takes $2.79/0.050 = 56$ hills, or 28 time units. The first crossing in the run comes at about that time. The particle does not wait for the well to be full: once only a few $k_BT$ are left, thermal motion carries it over.

(c) The filling takes twice as long, and the ripple of the final estimate is smaller. The height of the hills trades speed against accuracy. Well-tempered hills start high and end low, which gives both.
:::

#### Problem 4: How many replicas?

(a) The energy of a system at the temperature $T$ fluctuates with the variance $k_BT^2C_V$ ([Lecture 3.2](../3_ensembles/nvt.md)). Argue that two replicas exchange well only if their temperatures differ by $\Delta T \lesssim T\sqrt{k_B/C_V}$. (b) How many replicas does a geometric ladder from $T_1$ to $T_R$ need? (c) Estimate the number for a solvated protein of 30 000 atoms between 300 and 450 K.

:::{admonition} **Solution**
:class: dropdown solution

(a) Raising the temperature by $\Delta T$ shifts the mean energy by $C_V\Delta T$. The distributions of the energy at the two temperatures overlap if this shift is not larger than their width, $\sqrt{k_BT^2C_V}$:

$$
C_V\,\Delta T \lesssim T\sqrt{k_BC_V} \quad\Longrightarrow\quad \frac{\Delta T}{T} \lesssim \sqrt{\frac{k_B}{C_V}}
$$

Without overlap the cold replica always has the lower energy by many $k_BT$, and the swap is refused.

(b) With the ratio $T_{i+1}/T_i = 1 + \epsilon$ and $\epsilon = \sqrt{k_B/C_V}$,

$$
R \simeq \frac{\ln(T_R/T_1)}{\ln(1 + \epsilon)} \simeq \sqrt{\frac{C_V}{k_B}}\;\ln\frac{T_R}{T_1}
$$

(c) Taking $C_V \approx 3Nk_B$ gives $\sqrt{C_V/k_B} = \sqrt{90\,000} = 300$, and

$$
R \simeq 300\times\ln1.5 = 120
$$

In practice a somewhat wider spacing is tolerated, and several dozen to a hundred replicas are used. The number grows as $\sqrt N$, and almost all of the heat capacity belongs to the water. This is why variants of the method heat only the solute. The double well has a heat capacity of about $k_B$, so its ladder could use ratios near 1.5 and needed six replicas.
:::

#### Problem 5: A projection that hides a barrier

The two valleys of this page are $e^{-\beta U(x, y)} = e^{-a} + e^{-b}$ with $a = K_x(x + x_c)^2 + K_y(y + y_c)^2$, $b = K_x(x - x_c)^2 + K_y(y - y_c)^2$, and $K_x = 0.5$, $K_y = 30$, $x_c = 1.5$, $y_c = 0.5$ in units of $k_BT$. (a) Find the profile $F(x)$. (b) How high is its barrier? (c) Compare with the energy of the saddle point at the origin, and with the barrier of $F(y)$.

:::{admonition} **Solution**
:class: dropdown solution

(a) The integral over $y$ of each term is the same Gaussian integral, $\sqrt{\pi/K_y}$, wherever the valley is centered. It drops out as a constant:

$$
F(x) = -k_BT\ln\Big[e^{-K_x(x + x_c)^2} + e^{-K_x(x - x_c)^2}\Big]
$$

(b) At $x = 0$ both terms are $e^{-K_xx_c^2} = e^{-1.125}$, and at $x = x_c$ the bracket is $1 + e^{-4.5}$:

$$
F(0) - F(x_c) = \big(1.125 - \ln2 + 0.011\big)\,k_BT = 0.44\,k_BT
$$

(c) At the origin $a = b = K_xx_c^2 + K_yy_c^2 = 8.625$, so the saddle is at $U = (8.625 - \ln2)\,k_BT = 7.9\,k_BT$ above the minima. The profile along $y$ is found in the same way as $F(x)$, and its barrier is $(K_yy_c^2 - \ln2)\,k_BT = 6.8\,k_BT$.

The profile along $x$ is exact, and it is useless for the question of how A turns into B: it reports $0.44\,k_BT$ where the system must climb almost 8. At $x = 0$ the system is not on the ridge. It sits in the tail of one valley or of the other, and the profile cannot tell which.
:::

#### Problem 6: Umbrella integration

(a) Run umbrella windows on the double well of this page with the `langevin` function. From the mean position of each window compute the mean force $\kappa(\xi_k - \bar\xi_k)$, and integrate it over $\bar\xi_k$ with the trapezoid rule. (b) Compare the barrier with $8\,k_BT$ and the whole curve with $U(x)$ and with the result of the histogram method. (c) Repeat with half as many windows. Which of the two methods suffers more, and why?

#### Problem 7: Hills, large and small

Use the widget of this page at $k_BT = 0.15$. (a) With hills of fixed height, record the error of the barrier after ten crossings for the hill heights 0.01, 0.03 and 0.1. (b) Repeat with the well-tempered switch on. (c) Explain both trends with the result of Problem 3 and with the dropdown on the well-tempered bias. (d) Raise the temperature to $k_BT = 0.4$. Is a bias still needed?

#### Problem 8: Project, the potential of mean force between two atoms

Lecture 5.2 defined the potential of mean force $w(r) = -k_BT\ln g(r)$, and Lecture 5.5 measured $g(r)$ in a Lennard-Jones liquid. Compute $w(r)$ a second way, by umbrella sampling.

(a) Take the Monte Carlo code of Lecture 5.5 at $T^* = 0.71$ and $n^* = 0.84$. Add a harmonic restraint $\tfrac12\kappa(r_{12} - r_k)^2$ on the distance between atoms 1 and 2, and run windows with centers from $1.0\,\sigma$ to $2.5\,\sigma$. Choose $\kappa$ and the spacing from the widths of the histograms.

(b) Join the windows with the `wham` function of this page to obtain $F(r)$. Convert it to $w(r) = F(r) + 2k_BT\ln r$, and explain the extra term.

(c) Compare with $-k_BT\ln g(r)$ from an ordinary run. Where do the two agree, and where is the umbrella result better? How high is the barrier between the first and the second shell?

(d) Estimate from $w(r)$ the fraction of time that two given atoms spend as nearest neighbors in a box of 500 atoms.
