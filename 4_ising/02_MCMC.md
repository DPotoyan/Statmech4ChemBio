---
kernelspec:
  name: python3
  display_name: Python 3
---

# The Metropolis Algorithm and the Ising Model

[Slides for this lecture](https://dpotoyan.github.io/Statmech4ChemBio/slides/4_ising/02_MCMC.html)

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

- A **Markov chain** makes each state from the one before it, with a fixed transition probability. If the transitions obey **detailed balance** with the Boltzmann distribution and every state can be reached, the chain ends up sampling that distribution.
- The **Metropolis algorithm** proposes a small change and accepts it with probability $\min(1, e^{-\beta\Delta E})$. It needs energy differences only, never the partition function.
- For the Ising model the change is one spin flip, and $\Delta E = 2s_i\big(J\sum_{j}s_j + h\big)$ involves the four neighbors of the spin and nothing else.
- Averages along the chain estimate $\langle E\rangle$ and $m$. Their fluctuations give the heat capacity $C$ and the susceptibility $\chi_T$.
- Successive states are **correlated**. The error of an average over $n$ states is $\sigma\sqrt{2\tau/n}$, where $\tau$ is the autocorrelation time.
- At the critical point $\tau \sim L^z$ with $z \approx 2.2$ for single flips: **critical slowing down**. Cluster moves flip whole correlated regions and nearly remove it.

:::

### A walk that finds the important states

[Lecture 4.2](01_MC.md) ended at a wall. A thermal average needs microstates drawn from the Boltzmann distribution, and independent draws are out of reach, because the normalization $Z$ is unknown and random states miss the ones that count. The way through is to give up independence. Start from any state and change it a little at a time, with a rule that favors low energy by the right amount.

```{code-cell} python
:tags: [hide-input]
from numba import njit
from scipy.special import ellipk

@njit
def seed_numba(n):
    np.random.seed(n)

@njit
def metropolis(s, T, h, n_sweeps):
    """Single-spin Metropolis for the Ising model (J = k_B = 1, periodic). Returns E and M after every sweep."""
    L = s.shape[0]; N = L * L
    E = np.empty(n_sweeps); M = np.empty(n_sweeps)
    e = 0.0
    for i in range(L):
        for j in range(L):
            e -= s[i, j] * (s[(i + 1) % L, j] + s[i, (j + 1) % L]) + h * s[i, j]
    m = s.sum()
    for t in range(n_sweeps):
        for _ in range(N):                                               # one sweep: N attempted flips
            i = np.random.randint(L); j = np.random.randint(L)           # propose: pick a spin
            nn = s[(i + 1) % L, j] + s[(i - 1) % L, j] + s[i, (j + 1) % L] + s[i, (j - 1) % L]
            dE = 2.0 * s[i, j] * (nn + h)                                # energy change if it is flipped
            if dE <= 0.0 or np.random.random() < np.exp(-dE / T):        # accept
                s[i, j] = -s[i, j]; e += dE; m += 2 * s[i, j]
        E[t] = e; M[t] = m                                               # a rejected flip leaves the state as it is
    return E, M

Tc = 2 / np.log(1 + np.sqrt(2))

def onsager_energy(T):
    """Exact energy per spin of the infinite square lattice (J = k_B = 1, h = 0)."""
    K = 1 / T
    k = 2 * np.sinh(2 * K) / np.cosh(2 * K)**2
    return -(1 + 2 / np.pi * (2 * np.tanh(2 * K)**2 - 1) * ellipk(k**2)) / np.tanh(2 * K)

def onsager_m(T):
    return np.where(T < Tc, np.abs(1 - np.sinh(2 / np.minimum(T, Tc))**-4)**0.125, 0.0)
```

```{code-cell} python
:tags: [hide-input]
# fig: mcmc_ising_run
from matplotlib.colors import ListedColormap

seed_numba(3); rng = np.random.default_rng(3)
L, T, n_total = 64, 2.0, 3000
s = rng.choice(np.array([-1, 1]), size=(L, L))                 # hot start: a random state
times, snaps, E_hot, done = [1, 30, 1000], [], [], 0
for t in times + [n_total]:
    E, _ = metropolis(s, T, 0.0, t - done); E_hot.append(E); done = t
    snaps.append(s.copy())
E_hot = np.concatenate(E_hot) / L**2
E_cold, _ = metropolis(np.ones((L, L), dtype=np.int64), T, 0.0, n_total); E_cold = E_cold / L**2   # cold start: all up

fig, axes = plt.subplots(1, 4, figsize=(12, 3.1), gridspec_kw={"width_ratios": [1, 1, 1, 1.75], "wspace": 0.12})
for ax, snap, t in zip(axes[:3], snaps, times):
    ax.imshow(snap, cmap=ListedColormap(["#e9f1f4", TEAL]), interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_xlabel(f"{t} sweep" + ("s" if t > 1 else ""))
bx = axes[3]
sweeps = np.arange(1, n_total + 1)
bx.semilogx(sweeps, E_hot, color=ORANGE, lw=1.6); bx.semilogx(sweeps, E_cold, color=TEAL, lw=1.6)
bx.axhline(onsager_energy(T), color=GRAY, lw=1.2, ls="--")
bx.text(9, -0.95, "random start", color=ORANGE, fontsize=12.5); bx.text(3, -2.0, "ordered start", color=TEAL, fontsize=12.5)
bx.set_ylim(-2.08, -0.6); bx.set_xlabel("sweeps"); bx.set_ylabel("energy per spin, $E/NJ$")
pos = bx.get_position(); bx.set_position([pos.x0 + 0.055, pos.y0, pos.width - 0.055, pos.height])
plt.show()
print(f"exact energy per spin at k_BT = 2J: {onsager_energy(T):.4f}")
print(f"last 1000 sweeps: random start {E_hot[-1000:].mean():.4f}, ordered start {E_cold[-1000:].mean():.4f}")
```

Fig. Metropolis sampling of a $64\times 64$ Ising lattice at $k_BT = 2J$, below $T_c$. Left: the lattice after 1, 30 and 1000 sweeps from a random state. One sweep is one attempted flip per spin. Teal: spin up. Right: the energy per spin from a random start (orange) and from an ordered start (teal), and the exact value of the infinite lattice (dashed gray).

- **The chain walks to the thermal states by itself.** Nothing told it where they are. It was only told how to accept or reject one flip.
- **Two opposite starts arrive at the same energy.** After that the chain has forgotten where it began.
- **The approach can be slow.** From a random start the domains must grow to the size of the lattice.

The questions of this lecture:

- **Why does a chain of small changes sample the Boltzmann distribution**, and what must the acceptance rule satisfy?
- **How are averages and error bars read from a chain** whose states are correlated?
- **Why does the method slow down near $T_c$**, and what can be done about it?

### Markov chains and detailed balance

A **Markov chain** is a sequence of states in which the next state depends on the present one only. It is defined by its transition probabilities $T_{ij}$, the probability to be in state $i$ at the next step given state $j$ now, with $\sum_iT_{ij} = 1$. If $p_j(t)$ is the probability to find the chain in state $j$ at step $t$, one step gives

$$
p_i(t + 1) = \sum_jT_{ij}\,p_j(t)
$$

This is the **master equation** in discrete time. Subtracting $p_i(t)$ writes it as a balance of probability flowing in and out of state $i$. The continuous version returns in the lectures on kinetics. We want a chain that leaves the Boltzmann distribution $\pi_i = e^{-\beta E_i}/Z$ unchanged, and that goes to it from any start.

:::{important} **Detailed balance**

$$
T_{ij}\,\pi_j = T_{ji}\,\pi_i \qquad\Longrightarrow\qquad \frac{T_{ij}}{T_{ji}} = \frac{\pi_i}{\pi_j} = e^{-\beta(E_i - E_j)}
$$

- $T_{ij}\pi_j$: the flow of probability from $j$ to $i$ in one step, when the chain is distributed as $\pi$.
- **Detailed balance:** the flow between every pair of states is the same in both directions. Then $\pi$ is **stationary**: $\sum_jT_{ij}\pi_j = \pi_i$.
- **Ergodicity:** if every state can be reached from every other, the chain converges to $\pi$ from any start.
- Only the ratio $\pi_i/\pi_j$ enters. The partition function cancels.
:::

:::{tip} **Going further: why detailed balance is enough**
:class: dropdown

**Stationarity.** Sum the detailed balance condition over $j$ and use $\sum_jT_{ji} = 1$:

$$
\sum_jT_{ij}\,\pi_j = \sum_jT_{ji}\,\pi_i = \pi_i
$$

One step of the chain maps $\pi$ to itself.

**Convergence.** Stationarity alone does not say that the chain gets there. Detailed balance makes the matrix $\pi_i^{-1/2}\,T_{ij}\,\pi_j^{1/2}$ symmetric, so $T$ has real eigenvalues $\lambda_1 \geq \lambda_2 \geq \dots$ and a complete set of eigenvectors. Probability is conserved, which gives $\lambda_1 = 1$ with eigenvector $\pi$, and no eigenvalue is larger than 1 in size. If the chain is ergodic and does not cycle, all other eigenvalues are smaller than 1 in size. Expanding the starting distribution in eigenvectors,

$$
p(t) = \pi + \sum_{k \geq 2}c_k\,\lambda_k^{\,t}\,v_k \;\longrightarrow\; \pi
$$

**The rate.** The slowest term decays as $\lambda_2^{\,t} = e^{-t/\tau_{\rm relax}}$, with $\tau_{\rm relax} = -1/\ln\lambda_2$. This is the time the chain needs to forget its start. A gap $1 - \lambda_2$ close to zero means a slow chain.

Detailed balance is sufficient and not necessary. A chain may carry a steady circulation of probability and still have $\pi$ as its stationary distribution. Sweeping through the spins in a fixed order is an example.
:::

```{code-cell} python
:tags: [hide-input]
# fig: mcmc_relaxation
x = np.linspace(-1.8, 1.8, 73)
E_well = (x**2 - 1)**2                                         # double well with a barrier of height 1

def hopping_chain(beta):
    """Transition matrix of a walker that tries a hop left or right, each with probability 1/4, with the Metropolis rule."""
    n = len(x); Tm = np.zeros((n, n))
    for j in range(n):
        for i in (j - 1, j + 1):
            if 0 <= i < n:
                Tm[i, j] = 0.25 * min(1.0, np.exp(-beta * (E_well[i] - E_well[j])))
        Tm[j, j] = 1 - Tm[:, j].sum()                          # a rejected or impossible hop: stay
    pi = np.exp(-beta * E_well); pi /= pi.sum()
    lam, V = np.linalg.eigh(Tm * np.sqrt(pi)[None, :] / np.sqrt(pi)[:, None])    # symmetric by detailed balance
    return pi, lam, V

def evolve(beta, p0, t):
    pi, lam, V = hopping_chain(beta)
    return np.sqrt(pi) * (V @ (lam**t * (V.T @ (p0 / np.sqrt(pi))))), pi

p0 = np.zeros(len(x)); p0[np.argmin(np.abs(x + 1))] = 1.0      # start at the bottom of the left well
fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"wspace": 0.3})
for t, col in zip([10, 100, 1000, 20_000], [GRAY, ORANGE, PURPLE, TEAL]):
    p, pi = evolve(4.0, p0, t)
    ax.plot(x, p, color=col, lw=1.8, label=f"$t = {t:,}$".replace(",", "{,}"))
ax.fill_between(x, pi, color=CARDINAL, alpha=0.18, lw=0)
ax.text(1.0, 0.085, "Boltzmann", color=CARDINAL, ha="center", fontsize=12.5)
ax.set_xlabel("position, $x$"); ax.set_ylabel("probability, $p_i(t)$"); ax.set_ylim(0, 0.2); ax.set_yticks([0, 0.05, 0.1, 0.15, 0.2])
ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.18), ncol=4, columnspacing=1.0, handlelength=1.2, fontsize=11)
ts = np.unique(np.logspace(0, 7, 300).astype(int))
for beta, col in zip([2.0, 4.0, 6.0], [TEAL, ORANGE, CARDINAL]):
    pi, lam, V = hopping_chain(beta)
    dist = [0.5 * np.abs(evolve(beta, p0, t)[0] - pi).sum() for t in ts]
    bx.loglog(ts, dist, color=col, label=f"${beta:.0f}\\,k_BT$")
    print(f"barrier {beta:.0f} k_BT: relaxation time {-1 / np.log(lam[-2]):,.0f} steps")
bx.legend(loc="upper center", bbox_to_anchor=(0.5, 1.18), ncol=3, columnspacing=1.2, handlelength=1.2, fontsize=11, title=None)
bx.set_ylim(1e-3, 1.5); bx.set_xlabel("steps, $t$"); bx.set_ylabel("distance from equilibrium")
plt.show()
```

Fig. A walker hopping between neighboring sites of a double well, $E(x) = (x^2 - 1)^2$, with transition probabilities that obey detailed balance. The master equation is iterated exactly, with no sampling. Left: the distribution after 10 to 20,000 steps from a start in the left well, with a barrier of $4\,k_BT$. Shaded red: the Boltzmann distribution. Right: the distance $\frac12\sum_i|p_i(t) - \pi_i|$ from equilibrium for barriers of 2, 4 and 6 $k_BT$.

- **The distribution relaxes in two stages.** It fills the left well quickly, and leaks over the barrier slowly.
- **The end point is the Boltzmann distribution**, whatever the start.
- **The relaxation time grows steeply with the barrier**, nearly as $e^{\beta\Delta E}$: from 3,700 steps at $2\,k_BT$ to 70,000 at $6\,k_BT$. A chain can be correct in principle and useless in practice.

### The Metropolis algorithm

Detailed balance leaves a great deal of freedom. Metropolis, the Rosenbluths and the Tellers made the simplest choice in 1953. Split a transition into two steps: **propose** a new state $i$ from the present state $j$ with probability $\alpha_{ij}$, then **accept** it with probability $A_{ij}$. If the proposal is symmetric, $\alpha_{ij} = \alpha_{ji}$, it drops out of detailed balance, and only the acceptance has to carry the Boltzmann ratio.

:::{important} **The Metropolis rule**

$$
A(\text{old}\to\text{new}) = \min\big(1,\;e^{-\beta\Delta E}\big), \qquad \Delta E = E_{\rm new} - E_{\rm old}
$$

- A move that lowers the energy is always accepted. A move that raises it is accepted with probability $e^{-\beta\Delta E}$.
- **To accept with probability $A$:** draw $r$ uniformly in $[0, 1]$ and accept if $r < A$, as in rejection sampling.
- **A rejected move counts.** The old state is recorded again as the next state of the chain.
- The proposal must be symmetric and must be able to reach every state. Its size is free, and it sets the efficiency.
:::

The algorithm is a loop of three lines. Propose a small change of the present state. Compute $\Delta E$. Accept or reject, and record the state that results. An average over the Boltzmann distribution is then a plain average over the recorded states, after an initial stretch in which the chain forgets its start:

$$
\langle A\rangle \approx \frac1n\sum_{t=1}^{n}A(X_t)
$$

:::{tip} **Going further: the Metropolis rule obeys detailed balance**
:class: dropdown

**Take two states with $E_i \geq E_j$**, so that $\Delta E = E_i - E_j \geq 0$ for the move from $j$ to $i$.

**Uphill, from $j$ to $i$:** $T_{ij} = \alpha_{ij}\,e^{-\beta\Delta E}$.

**Downhill, from $i$ to $j$:** $T_{ji} = \alpha_{ji}\cdot 1$.

**Take the ratio,** with $\alpha_{ij} = \alpha_{ji}$:

$$
\frac{T_{ij}}{T_{ji}} = e^{-\beta(E_i - E_j)} = \frac{\pi_i}{\pi_j}
$$

which is detailed balance.

**Other rules work too.** Any acceptance with $A(\Delta E)/A(-\Delta E) = e^{-\beta\Delta E}$ will do. The **heat bath** or Glauber rule, $A = 1/(1 + e^{\beta\Delta E})$, is one. Metropolis accepts more often than any other such rule, since one of the two directions is accepted with certainty.

**Asymmetric proposals.** If $\alpha_{ij} \neq \alpha_{ji}$, the proposal ratio is put into the acceptance, as Hastings did in 1970:

$$
A_{ij} = \min\Big(1,\;\frac{\alpha_{ji}\,\pi_i}{\alpha_{ij}\,\pi_j}\Big)
$$

This is the form used when moves are biased toward promising states, and it is the rule behind the cluster move at the end of this lecture.
:::

Nothing in the rule is special to spins. A particle on an energy surface is moved by a small random displacement, and the same three lines apply.

```{code-cell} python
:tags: [hide-input]
# fig: mcmc_mb_temperatures
A_mb = np.array([-200.0, -100.0, -170.0, 15.0]); a_mb = np.array([-1.0, -1.0, -6.5, 0.7])
b_mb = np.array([0.0, 0.0, 11.0, 0.6]);          c_mb = np.array([-10.0, -10.0, -6.5, 0.7])
x0_mb = np.array([1.0, 0.0, -0.5, -1.0]);        y0_mb = np.array([0.0, 0.5, 1.5, 1.0])

@njit
def muller_brown(x, y):
    """The Muller-Brown surface: three minima separated by two saddles."""
    v = 0.0 * x
    for k in range(4):
        v = v + A_mb[k] * np.exp(a_mb[k] * (x - x0_mb[k])**2 + b_mb[k] * (x - x0_mb[k]) * (y - y0_mb[k]) + c_mb[k] * (y - y0_mb[k])**2)
    return v

@njit
def metropolis_2d(n, kT, delta, x, y):
    """Metropolis walk of one particle: uniform displacements of size delta."""
    out = np.empty((n, 2)); v = muller_brown(x, y); accepted = 0
    for t in range(n):
        xn = x + delta * (2 * np.random.random() - 1); yn = y + delta * (2 * np.random.random() - 1)
        vn = muller_brown(xn, yn)
        if vn <= v or np.random.random() < np.exp(-(vn - v) / kT):
            x = xn; y = yn; v = vn; accepted += 1
        out[t, 0] = x; out[t, 1] = y
    return out, accepted / n

seed_numba(7)
X, Y = np.meshgrid(np.linspace(-1.7, 1.2, 240), np.linspace(-0.5, 2.1, 240))
V = np.minimum(muller_brown(X, Y), 100.0)
fig, axes = plt.subplots(1, 3, figsize=(11, 3.5), gridspec_kw={"wspace": 0.08})
for ax, kT in zip(axes, [10.0, 25.0, 60.0]):
    walk, acc = metropolis_2d(200_000, kT, 0.15, -0.558, 1.442)
    ax.contour(X, Y, V, levels=np.arange(-140, 101, 30), colors=GRAY, linewidths=0.7, alpha=0.7)
    ax.plot(walk[::40, 0], walk[::40, 1], ".", color=TEAL, ms=1.6, alpha=0.6)
    ax.plot(-0.558, 1.442, "o", color=CARDINAL, ms=5)
    ax.text(0.97, 0.93, f"$k_BT = {kT:.0f}$", transform=ax.transAxes, ha="right", fontsize=12.5)
    ax.set_xlim(-1.7, 1.2); ax.set_ylim(-0.5, 2.1)
    ax.set_xlabel("$x$"); ax.set_xticks([-1, 0, 1]); ax.set_yticks([0, 1, 2] if ax is axes[0] else [])
    print(f"k_BT = {kT:.0f}: {100 * acc:.0f}% of the moves accepted")
axes[0].set_ylabel("$y$")
plt.show()
```

Fig. Metropolis walks of 200,000 steps on the Müller-Brown surface, a standard test surface with three minima, at three temperatures. Gray: contours of the energy, 30 units apart. Teal: every 40th state of the walk. Red: the start, in the deepest minimum. The barrier out of that minimum is 106 units.

- **At $k_BT = 10$ the walk never leaves the first minimum.** The barrier is ten $k_BT$, and 200,000 steps are too few to cross it. The walk samples one basin correctly and reports nothing about the others.
- **At $k_BT = 25$ it visits all three minima**, in proportion to their Boltzmann weights.
- **At $k_BT = 60$ it wanders over the whole surface.** The minima are still favored, but no longer by much.

A walk that is trapped gives no warning. Its averages are steady and its error bars are small. Methods that cross barriers on purpose begin with umbrella sampling in [Lecture 5.6](../5_fluids/06_free_energy.md) and are the subject of [Theoretical Biophysics 1.3](https://dpotoyan.github.io/TheoBiophys/enhanced-sampling/).

### Metropolis for the Ising model

For the Ising model of [Lecture 4.1](00_phase_transitions.md) the natural small change is the flip of one spin. Only the bonds of that spin change, so the energy difference is local.

:::{important} **Energy change of a spin flip**

$$
\Delta E = 2\,s_i\Big(J\sum_{j\,\in\,{\rm nn}(i)}s_j + h\Big)
$$

- $s_i$: the spin before the flip. The sum runs over its $q$ nearest neighbors.
- **Square lattice at $h = 0$:** $\Delta E$ takes only the five values $-8J, -4J, 0, 4J, 8J$.
- The cost of one attempted flip does not depend on the size of the lattice. A **sweep** is $N$ attempted flips.
- **Periodic boundaries:** the last column is a neighbor of the first, so that every spin has four neighbors and there are no edges.
:::

:::{note} **Example: accepting a spin flip**

A spin on a square lattice points up, like all four of its neighbors, at the critical temperature $k_BT_c = 2.269\,J$ and $h = 0$. With what probability is its flip accepted? What if one of the neighbors points down?

**Solution.** With four parallel neighbors $\Delta E = 2\times 1\times 4J = 8J$, and the flip is accepted with probability

$$
e^{-8/2.269} = e^{-3.53} = 0.029
$$

With three neighbors up and one down the sum is $2$, so $\Delta E = 4J$ and the probability is $e^{-1.76} = 0.17$. A spin at the edge of a domain, with two neighbors of each kind, has $\Delta E = 0$ and always flips. The edges of domains move freely, and their interiors are stable.
:::

The whole sampler is the function `metropolis` in the first cell of this page, a dozen lines. Run it yourself: change the temperature and the field, and watch the acceptance rate.

```{anywidget} ../widgets/ising_metropolis.mjs
{"L": 64, "T": 2.27}
```

- **Cool from $k_BT = 4J$ to $1.5J$.** The acceptance rate drops, and domains grow until one of them takes over.
- **Hold at $k_BT = 2.27J$.** Patches of every size form and dissolve, slowly.
- **Below $T_c$, reverse a small field.** The magnetization follows only after a delay: the lattice is trapped in the wrong phase.

[Appendix C4](../appendix_c/04_mc_ising.md) has a version with more knobs, including cluster moves and a scan over the temperature.

### Measuring: averages and fluctuations

Each state of the chain has an energy $E$ and a magnetization $M = \sum_is_i$. Discard the first part of the run, the **equilibration**, and average the rest. The response functions come from the fluctuations, by the relations of Lecture 4.1.

:::{important} **Observables from a chain**

$$
C = \frac{\langle E^2\rangle - \langle E\rangle^2}{k_BT^2}, \qquad \chi_T = \frac{\langle M^2\rangle - \langle|M|\rangle^2}{Nk_BT}
$$

- $\langle\cdot\rangle$: an average over the recorded states, after equilibration.
- **Equilibration:** judge it from two runs with opposite starts. They must agree before the averages begin.
- $\langle|M|\rangle$ stands in for the spontaneous magnetization. At $h = 0$ a finite lattice has $\langle M\rangle = 0$ by symmetry.
- One run gives all of these at one temperature. A curve takes one run per temperature.
:::

```{code-cell} python
:tags: [hide-input]
# fig: mcmc_ising_sweep
def temperature_sweep(L, Ts, n_eq, n_run):
    """E, |m|, C and chi_T per spin at each temperature, heating from the ordered state."""
    s = np.ones((L, L), dtype=np.int64); N = L * L; rows = []
    for T in Ts:                                               # each run starts from the last state of the one before
        metropolis(s, T, 0.0, n_eq)                            # equilibrate
        E, M = metropolis(s, T, 0.0, n_run)                    # measure
        rows.append((E.mean() / N, np.abs(M).mean() / N, E.var() / (N * T**2),
                     (np.mean(M**2) - np.abs(M).mean()**2) / (N * T)))
    return np.array(rows).T

seed_numba(11)
Ts = np.linspace(1.5, 3.5, 17)
Tf = np.concatenate([np.linspace(1.5, Tc - 1e-4, 400), np.linspace(Tc + 1e-4, 3.5, 400)])
u_exact = onsager_energy(Tf); c_exact = np.gradient(u_exact, Tf); c_exact[399:401] = np.nan
fig, axes = plt.subplots(1, 4, figsize=(13, 3.2), gridspec_kw={"wspace": 0.42})
for L, col in [(8, ORANGE), (16, PURPLE), (32, TEAL)]:
    for ax, vals in zip(axes, temperature_sweep(L, Ts, 500, 4000)):
        ax.plot(Ts, vals, "o-", color=col, ms=3.5, lw=1.2, label=f"$L = {L}$")
for ax, exact in zip(axes[:3], [u_exact, onsager_m(Tf), c_exact]):
    ax.plot(Tf, exact, color=GRAY, lw=1.4, ls="--", zorder=0)
for ax, label in zip(axes, ["energy, $E/NJ$", "magnetization, $\\langle|m|\\rangle$", "heat capacity, $C/Nk_B$",
                            "susceptibility, $\\chi_TJ$"]):
    ax.axvline(Tc, color=GRAY, lw=0.9, ls=":"); ax.set_xlabel("$k_BT/J$"); ax.set_ylabel(label)
axes[2].set_ylim(0, 2.6)
axes[0].legend(loc="upper center", bbox_to_anchor=(2.45, 1.2), ncol=3, columnspacing=1.6)
plt.show()
```

Fig. Metropolis results for $L\times L$ lattices with $L = 8$, 16 and 32, from 4000 sweeps at each temperature. Dashed gray: Onsager's exact results for the infinite lattice. Dotted: $T_c$.

- **The energy is on the exact curve already at $L = 16$.** It is a sum of local terms and feels the size of the lattice least.
- **The magnetization of a finite lattice is rounded** above $T_c$, where the exact one is zero. The rounding shrinks as $L$ grows.
- **The peaks of $C$ and $\chi_T$ sharpen and grow with $L$.** $\chi_T$ at its peak grows roughly as $L^{7/4}$: the correlation length cannot exceed $L$, and $\chi_T \sim \xi^{\gamma/\nu}$.
- **The points are noisiest near $T_c$**, for the reason of the next section.

### Correlated samples

A new state differs from the old one by at most one spin. States that follow each other are nearly the same, and they do not count as independent samples. The memory of the chain is measured by the **autocorrelation function** of the observable $A$,

$$
\rho(t) = \frac{\langle A_sA_{s+t}\rangle - \langle A\rangle^2}{\langle A^2\rangle - \langle A\rangle^2}
$$

which starts at 1 and falls to zero as the chain forgets.

:::{important} **Error of an average over a chain**

$$
\varepsilon = \sigma\sqrt{\frac{2\tau}{n}}, \qquad \tau = \frac12 + \sum_{t=1}^{\infty}\rho(t)
$$

- $\sigma$: the standard deviation of $A$. $n$: the number of recorded states.
- $\tau$: the **autocorrelation time**, in the units in which states are recorded. If $\rho(t) = e^{-t/\tau}$ with $\tau \gg 1$, the sum gives this $\tau$.
- $n_{\rm eff} = n/2\tau$: the number of independent samples the run is worth.
- Independent samples have $\tau = 1/2$, which gives back $\sigma/\sqrt n$ of Lecture 4.2.
:::

:::{tip} **Going further: the error of a correlated average**
:class: dropdown

**Write the variance of the mean** $\bar A = \frac1n\sum_tA_t$ as a double sum over pairs of states:

$$
\mathrm{var}(\bar A) = \frac{1}{n^2}\sum_{s=1}^{n}\sum_{t=1}^{n}\big(\langle A_sA_t\rangle - \langle A\rangle^2\big) = \frac{\sigma^2}{n^2}\sum_{s,t}\rho(|s - t|)
$$

For independent samples only the $n$ terms with $s = t$ survive, and the result is $\sigma^2/n$.

**Count the pairs at each separation.** There are $n$ pairs with $s = t$ and $2(n - t)$ pairs a distance $t$ apart:

$$
\mathrm{var}(\bar A) = \frac{\sigma^2}{n}\Big[1 + 2\sum_{t=1}^{n-1}\Big(1 - \frac tn\Big)\rho(t)\Big]
$$

**Take a run much longer than the memory.** For $n \gg \tau$ the factor $1 - t/n$ is 1 wherever $\rho(t)$ is not negligible:

$$
\mathrm{var}(\bar A) = \frac{\sigma^2}{n}\Big[1 + 2\sum_{t=1}^{\infty}\rho(t)\Big] = \frac{\sigma^2}{n}\,2\tau
$$

**In practice** the sum is cut off at a lag of a few $\tau$, since $\rho(t)$ measured from a finite run is noise beyond that. A run shorter than about $100\,\tau$ does not give a reliable $\tau$, nor a reliable error bar.
:::

```{code-cell} python
:tags: [hide-input]
# fig: mcmc_acf
def autocorrelation(a):
    """Normalized autocorrelation function rho(t) of a series, by fast Fourier transform."""
    a = np.asarray(a, dtype=float) - np.mean(a); n = len(a)
    f = np.fft.rfft(a, 2 * n)                                  # padded with zeros, so that lags do not wrap around
    c = np.fft.irfft(f * np.conj(f))[:n]
    return c / c[0]

def autocorrelation_time(a, window=6.0):
    """tau = 1/2 + sum of rho(t), with the sum cut off at the first lag t > window * tau."""
    rho = autocorrelation(a); tau = 0.5
    for t in range(1, len(rho)):
        tau += rho[t]
        if t >= window * tau:
            break
    return tau

seed_numba(5)
L = 32; runs = {}
for T, n in [(3.0, 20_000), (Tc, 80_000)]:
    s = np.ones((L, L), dtype=np.int64)
    metropolis(s, T, 0.0, n // 10)                             # equilibrate
    _, M = metropolis(s, T, 0.0, n)
    runs[T] = np.abs(M) / L**2
fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.5, 3.5), gridspec_kw={"wspace": 0.28})
for T, col, name in [(3.0, TEAL, "$k_BT = 3J$"), (Tc, CARDINAL, "$T_c$")]:
    a = runs[T]; tau = autocorrelation_time(a)
    ax.plot(a[:4000], color=col, lw=0.9)
    bx.plot(autocorrelation(a)[:600], color=col, label=name)
    naive = a.std() / np.sqrt(len(a))
    print(f"{'T_c' if T == Tc else 'k_BT = 3J'}: <|m|> = {a.mean():.3f}, sigma = {a.std():.3f}, tau = {tau:.1f} sweeps, n = {len(a):,}")
    print(f"    error {naive:.4f} if independent, {naive * np.sqrt(2 * tau):.4f} with tau")
ax.set_xlabel("sweeps"); ax.set_ylabel("$|m|$"); ax.set_ylim(0, 1)
bx.axhline(0, color=GRAY, lw=0.8); bx.set_xlabel("lag, $t$ (sweeps)"); bx.set_ylabel("autocorrelation, $\\rho(t)$")
bx.legend(loc="upper center", bbox_to_anchor=(-0.18, 1.2), ncol=2, columnspacing=2)
plt.show()
```

Fig. The magnetization $|m|$ of a $32\times 32$ lattice along a Metropolis run. Left: the first 4000 sweeps at $k_BT = 3J$ (teal) and at $T_c$ (red). Right: the autocorrelation functions of the two runs.

- **Above $T_c$ the memory lasts a few sweeps.** Each sweep is nearly a new sample.
- **At $T_c$ the magnetization drifts** over hundreds of sweeps, and $\rho(t)$ decays as slowly.
- **The fluctuations are also largest at $T_c$.** A large $\sigma$ and a long $\tau$ together make the critical point the most expensive place to simulate.

:::{note} **Example: an honest error bar**

The run at $T_c$ recorded $|m|$ for $n = 80{,}000$ sweeps and found, in round numbers, $\sigma = 0.19$ and $\tau = 220$ sweeps. What is the error of $\langle|m|\rangle$, and what would it be if the sweeps were taken as independent?

**Solution.** Taken as independent, the error would be $\sigma/\sqrt n = 0.0007$. With the memory of the chain,

$$
\varepsilon = \sigma\sqrt{\frac{2\tau}{n}} = 0.19\sqrt{\frac{440}{80{,}000}} = 0.014, \qquad n_{\rm eff} = \frac{n}{2\tau} = 180
$$

The run is worth 180 independent samples and not 80,000. The naive error bar is too small by a factor of $\sqrt{2\tau} = 21$.
:::

### Critical slowing down and cluster moves

Near $T_c$ the lattice holds correlated patches of size $\xi$. A single flip changes a patch at its edge only, so a patch is rearranged by a slow diffusion of its boundary, and the time needed grows with its size. On a finite lattice at $T_c$ the patches are as large as the lattice.

:::{important} **Critical slowing down**

$$
\tau \sim \xi^{\,z} \qquad\text{and at } T_c\text{:}\qquad \tau \sim L^{z}
$$

- $z$: the **dynamic exponent**. It belongs to the algorithm as well as to the model.
- **Single flips, square lattice:** $z \approx 2.17$, close to the 2 of diffusion.
- **Cost of one independent sample:** $L^2$ flips per sweep times $\tau$ sweeps, or $L^{2 + z} \approx L^{4.2}$. Doubling $L$ costs 18 times more.
- **Wolff cluster moves:** $z \approx 0.25$.
:::

The cure is a move that matches the patches. The **Wolff algorithm** grows a cluster of parallel spins and flips it as a whole:

1. Pick a spin at random. It is the seed of the cluster.
2. Look at each neighbor of a spin in the cluster. If it is parallel to the seed and not yet in the cluster, add it with probability $p = 1 - e^{-2J/k_BT}$.
3. Repeat step 2 for every spin that was added, until no new spins are added.
4. Flip the whole cluster. The move is always accepted.

```{code-cell} python
:tags: [hide-input]
@njit
def wolff(s, T, n_clusters):
    """Wolff cluster moves for the Ising model at h = 0. Returns M and the cluster size after every move."""
    L = s.shape[0]; N = L * L
    p = 1.0 - np.exp(-2.0 / T)                                 # probability to add a parallel neighbor
    si = np.empty(N, dtype=np.int64); sj = np.empty(N, dtype=np.int64)
    M = np.empty(n_clusters); size = np.empty(n_clusters)
    m = s.sum()
    for t in range(n_clusters):
        i = np.random.randint(L); j = np.random.randint(L)
        s0 = s[i, j]; s[i, j] = -s0                            # flip on the way: a flipped spin cannot be added twice
        si[0] = i; sj[0] = j; top = 1; c = 1
        while top > 0:                                         # grow the cluster from a stack of its newest spins
            top -= 1; a = si[top]; b = sj[top]
            for d in range(4):
                if d == 0: x = (a + 1) % L; y = b
                elif d == 1: x = (a - 1) % L; y = b
                elif d == 2: x = a; y = (b + 1) % L
                else: x = a; y = (b - 1) % L
                if s[x, y] == s0 and np.random.random() < p:
                    s[x, y] = -s0; si[top] = x; sj[top] = y; top += 1; c += 1
        m -= 2 * s0 * c
        M[t] = m; size[t] = c
    return M, size
```

```{code-cell} python
:tags: [hide-input]
# fig: mcmc_wolff
seed_numba(9)
s = np.ones((64, 64), dtype=np.int64)
wolff(s, Tc, 3000)
before = s.copy()
for _ in range(50):                                            # take a cluster of typical size for the picture
    before = s.copy(); _, size = wolff(s, Tc, 1)
    if 0.2 < size[0] / s.size < 0.5:
        break
cluster = before != s

sizes = [8, 12, 16, 24, 32]
n_sweeps = {8: 40_000, 12: 40_000, 16: 50_000, 24: 70_000}
tau_metro, tau_wolff = [], []
for L in sizes:
    if L == 32:
        tau_metro.append(autocorrelation_time(runs[Tc]))        # the run of the previous figure
    else:
        s = np.ones((L, L), dtype=np.int64)
        metropolis(s, Tc, 0.0, n_sweeps[L] // 10)
        _, M = metropolis(s, Tc, 0.0, n_sweeps[L]); tau_metro.append(autocorrelation_time(np.abs(M)))
    s = np.ones((L, L), dtype=np.int64)
    wolff(s, Tc, 2000)
    M, size = wolff(s, Tc, 20_000)
    tau_wolff.append(autocorrelation_time(np.abs(M)) * size.mean() / L**2)       # in sweeps: N flipped spins
z_metro, z_wolff = 2.17, 0.25                                  # the accepted exponents; only the prefactors are fitted
a_metro = np.exp(np.mean(np.log(tau_metro) - z_metro * np.log(sizes)))
a_wolff = np.exp(np.mean(np.log(tau_wolff) - z_wolff * np.log(sizes)))

fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.4), gridspec_kw={"width_ratios": [1, 1, 1.45], "wspace": 0.1})
axes[0].imshow(before, cmap=ListedColormap(["#e9f1f4", TEAL]), interpolation="nearest")
shown = np.where(cluster, 2, (before + 1) // 2)
axes[1].imshow(shown, cmap=ListedColormap(["#e9f1f4", TEAL, ORANGE]), interpolation="nearest", vmin=0, vmax=2)
for ax, label in zip(axes[:2], ["a state at $T_c$", "one Wolff cluster"]):
    ax.set_xticks([]); ax.set_yticks([]); ax.set_xlabel(label)
cx = axes[2]
Lf = np.array([7, 37])
cx.loglog(sizes, tau_metro, "o", color=CARDINAL); cx.loglog(Lf, a_metro * Lf**z_metro, color=CARDINAL, lw=1.4)
cx.loglog(sizes, tau_wolff, "o", color=TEAL); cx.loglog(Lf, a_wolff * Lf**z_wolff, color=TEAL, lw=1.4)
cx.text(7.4, 120, "single flips, $L^{2.17}$", color=CARDINAL, fontsize=12.5); cx.text(13, 2.3, "Wolff clusters, $L^{0.25}$", color=TEAL, fontsize=12.5)
cx.set_xticks(sizes); cx.set_xticklabels([str(L) for L in sizes]); cx.minorticks_off()
cx.set_xlabel("side of the lattice, $L$"); cx.set_ylabel("$\\tau$ (sweeps)")
pos = cx.get_position(); cx.set_position([pos.x0 + 0.06, pos.y0, pos.width - 0.06, pos.height])
plt.show()
print("L:            " + "  ".join(f"{L:6d}" for L in sizes))
print("single flips: " + "  ".join(f"{t:6.1f}" for t in tau_metro) + "  sweeps")
print("Wolff:        " + "  ".join(f"{t:6.2f}" for t in tau_wolff) + "  sweeps")
print(f"lines: {a_metro:.2f} L^2.17 and {a_wolff:.2f} L^0.25")
```

Fig. Left: a state of a $64\times 64$ lattice at $T_c$. Middle: the cluster that the next Wolff move flips (orange). Right: the autocorrelation time of $|m|$ at $T_c$ against the size of the lattice, for single flips (red) and Wolff moves (teal). The lines have the accepted exponents, $z = 2.17$ and $z = 0.25$. For Wolff moves a sweep is counted as $N$ flipped spins.

- **A Wolff cluster is a correlated patch.** At $T_c$ it has every size, up to a large part of the lattice.
- **Single flips slow down steeply**, from about 10 sweeps at $L = 8$ to about 200 at $L = 32$, along the line $L^{2.17}$.
- **Wolff moves stay near one sweep** at every size. At $L = 32$ they are already more than a hundred times faster.

:::{tip} **Going further: why the Wolff move is always accepted**
:class: dropdown

The Wolff move is a Metropolis-Hastings move whose proposal is so well chosen that the acceptance is 1.

**Two states.** Let state $\mu$ and state $\nu$ differ by the flip of one cluster. Look at the bonds that cross the boundary of the cluster. In $\mu$, $m$ of them join the cluster to parallel spins outside. In $\nu$, after the flip, the other $n$ boundary bonds are the parallel ones.

**Proposal ratio.** Growing this cluster from $\mu$ requires that none of the $m$ parallel boundary bonds was used, which has probability $(1 - p)^m$. Growing it from $\nu$ requires the same of $n$ bonds. Everything inside the cluster is the same in the two directions, so

$$
\frac{\alpha(\mu\to\nu)}{\alpha(\nu\to\mu)} = (1 - p)^{m - n}
$$

**Energy.** The flip breaks $m$ parallel bonds and makes $n$ new ones: $E_\nu - E_\mu = 2J(m - n)$.

**Detailed balance** with the Hastings rule asks for

$$
\frac{A(\mu\to\nu)}{A(\nu\to\mu)} = \frac{\alpha(\nu\to\mu)}{\alpha(\mu\to\nu)}\,e^{-\beta(E_\nu - E_\mu)} = \big[(1 - p)\,e^{2\beta J}\big]^{\,n - m}
$$

**Choose $p$.** With $1 - p = e^{-2\beta J}$ the bracket is 1 for every cluster, and both moves can be accepted with probability 1. The bias of the proposal exactly pays for the energy of the boundary.

At high temperature $p \to 0$ and the clusters are single spins. At low temperature $p \to 1$ and a cluster is nearly a whole domain. At $T_c$ the clusters are the critical patches themselves.
:::

Cluster moves exist for a few models only. For molecules with continuous coordinates there is in general no such move, and slow relaxation is fought by other means: larger and smarter moves, several temperatures at once, or a bias along a slow coordinate. One slowness cannot be removed by any local move. Below $T_c$ in zero field, a large lattice stays in one of its two phases, since reversing the magnetization takes a wall across the whole lattice and a time of order $e^{2JL/k_BT}$. This is spontaneous symmetry breaking as a simulation sees it, and it is why $\langle|M|\rangle$ is measured in place of $\langle M\rangle$.

### Summary

:::{list-table}
:header-rows: 1
:widths: 22 38 40

* - idea
  - key equation
  - what it says
* - Markov chain
  - $p_i(t + 1) = \sum_jT_{ij}\,p_j(t)$
  - the next state depends on the present one only
* - detailed balance
  - $T_{ij}\,\pi_j = T_{ji}\,\pi_i$
  - equal flow in both directions makes $\pi$ stationary
* - Metropolis rule
  - $A = \min(1, e^{-\beta\Delta E})$
  - only energy differences, never $Z$
* - spin flip
  - $\Delta E = 2s_i\big(J\sum_js_j + h\big)$
  - local: four neighbors
* - response
  - $\chi_T = \dfrac{\langle M^2\rangle - \langle|M|\rangle^2}{Nk_BT}$
  - fluctuations along the chain
* - correlated samples
  - $\varepsilon = \sigma\sqrt{2\tau/n}$
  - a run is worth $n/2\tau$ samples
* - critical slowing down
  - $\tau \sim L^z$
  - $z \approx 2.2$ for single flips, $0.25$ for clusters
:::

Simulation gives numbers and pictures. [Lecture 4.4](03_MF.md) returns to pencil and paper: mean-field theory replaces the neighbors of a spin by their average and gives a first theory of the transition.

### Problems

Problems 1 to 5 come with worked solutions. Problems 6 to 8 are for class and homework, without solutions.

#### Problem 1: A chain with two states

A system has two states, 1 with energy 0 and 2 with energy $\Delta > 0$. A Metropolis chain always proposes the other state. (a) Write the transition matrix, with $a = e^{-\beta\Delta}$. (b) Check that the Boltzmann distribution is stationary. (c) The chain starts in state 1. Find the probability of state 2 after $t$ steps. (d) For $\beta\Delta = 1$, after how many steps is it within 1% of its limit?

:::{admonition} **Solution**
:class: dropdown solution

(a) From state 1 the move to 2 is uphill and accepted with probability $a$. From 2 the move to 1 is downhill and always accepted. With $T_{ij}$ the probability of $i$ given $j$,

$$
T = \begin{pmatrix}1 - a & 1\\ a & 0\end{pmatrix}
$$

(b) The Boltzmann distribution is $\pi = (1, a)/(1 + a)$. Then $(T\pi)_1 = [(1 - a) + a]/(1 + a) = \pi_1$ and $(T\pi)_2 = a/(1 + a) = \pi_2$.

(c) The master equation for state 2 is $p_2(t + 1) = a\,p_1(t) = a\,[1 - p_2(t)]$. Writing $p_2 = \pi_2 + \delta$ gives $\delta(t + 1) = -a\,\delta(t)$, so with $p_2(0) = 0$

$$
p_2(t) = \frac{a}{1 + a}\big[1 - (-a)^t\big]
$$

The second eigenvalue of $T$ is $-a$. The chain approaches the Boltzmann distribution from alternating sides.

(d) $a = e^{-1} = 0.368$, and $a^t < 0.01$ for $t \geq 5$. The memory of the start is lost in five steps.
:::

#### Problem 2: Flips in an ordered lattice

A $32\times 32$ Ising lattice at $k_BT = J$ and $h = 0$ starts with all spins up. (a) With what probability is one attempted flip accepted? (b) How many flips are accepted in one sweep, on average? (c) A spin has just flipped. With what probability is the flip of one of its neighbors accepted, and of the spin itself, back? (d) Estimate the magnetization per spin and compare with Onsager's $m = (1 - \sinh^{-4}2K)^{1/8}$.

:::{admonition} **Solution**
:class: dropdown solution

(a) All four neighbors are parallel, so $\Delta E = 8J$ and the probability is $e^{-8} = 3.4\times 10^{-4}$.

(b) A sweep is 1024 attempts: $1024\times 3.4\times 10^{-4} = 0.34$ accepted flips. One flip is accepted every three sweeps.

(c) A neighbor of the flipped spin has three parallel neighbors and one antiparallel: $\Delta E = 4J$, probability $e^{-4} = 0.018$. The flipped spin itself has $\Delta E = -8J$ and flips back with certainty the next time it is chosen. Down spins are isolated and short-lived.

(d) A spin is down with probability about $e^{-8} = 3.4\times 10^{-4}$, the Boltzmann factor of an isolated flip. So $m \approx 1 - 2e^{-8} = 0.9993$. Onsager: $\sinh 2 = 3.63$, $\sinh^{-4}2 = 0.0058$, and $m = 0.9942^{1/8} = 0.9993$.
:::

#### Problem 3: Which rules sample the Boltzmann distribution?

Single flips are proposed at random, and accepted with one of four rules. For each, decide whether the chain samples the Boltzmann distribution at temperature $T$, and say what it does if not. (a) $A = 1/(1 + e^{\beta\Delta E})$. (b) $A = \tfrac12\min(1, e^{-\beta\Delta E})$. (c) $A = 1$ if $\Delta E \leq 0$, and 0 otherwise. (d) $A = 1$ if $\Delta E \leq 0$, and $e^{-\beta\Delta E/2}$ otherwise.

:::{admonition} **Solution**
:class: dropdown solution

The test is $A(\Delta E)/A(-\Delta E) = e^{-\beta\Delta E}$.

(a) Yes. $A(\Delta E)/A(-\Delta E) = (1 + e^{-\beta\Delta E})/(1 + e^{\beta\Delta E}) = e^{-\beta\Delta E}$. This is the heat bath rule.

(b) Yes. The factor $\tfrac12$ cancels in the ratio. The chain is correct and twice as slow, since half of the acceptable moves are thrown away.

(c) No. The ratio is zero for every uphill move. The chain only goes downhill and stops in a state where no flip lowers the energy. This is a quench to zero temperature, and it does not even find the ground state: it can stop with frozen stripes.

(d) No. The ratio is $e^{-\beta\Delta E/2}$, which is detailed balance for $\beta/2$. The chain samples the Boltzmann distribution at twice the temperature.
:::

#### Problem 4: How long a run?

A Metropolis run of a lattice near $T_c$ records $|m|$ once per sweep for $10^5$ sweeps. The standard deviation of $|m|$ is 0.20 and its autocorrelation time is 250 sweeps. (a) Find the error of $\langle|m|\rangle$. (b) How many independent samples is the run worth? (c) How long a run gives an error of 0.001? (d) Would recording $|m|$ ten times per sweep help?

:::{admonition} **Solution**
:class: dropdown solution

(a) $\varepsilon = \sigma\sqrt{2\tau/n} = 0.20\sqrt{500/10^5} = 0.014$. Taken as independent, the samples would give $0.20/\sqrt{10^5} = 0.0006$, too small by a factor of 22.

(b) $n_{\rm eff} = n/2\tau = 200$.

(c) An error of 0.001 needs $n_{\rm eff} = (0.20/0.001)^2 = 4\times 10^4$ independent samples, or $n = 2\tau n_{\rm eff} = 2\times 10^7$ sweeps.

(d) No. In units of the new recording interval $\tau$ is ten times larger and $n$ is ten times larger, so $n/2\tau$ is the same. The run is worth what its length in autocorrelation times says, however often it is recorded.
:::

#### Problem 5: The price of a larger lattice

At $T_c$ the autocorrelation time of single-flip Metropolis is $\tau = 0.1\,L^{2.17}$ sweeps, and that of Wolff moves is $\tau = 0.6\,L^{0.25}$ sweeps. (a) Find the number of spin flips attempted for 1000 independent samples of a $32\times 32$ lattice with Metropolis. (b) Repeat for $256\times 256$. (c) By what factor does the cost grow, and how does it scale with $L$? (d) What does Wolff need at $L = 256$?

:::{admonition} **Solution**
:class: dropdown solution

(a) $\tau = 0.1\times 32^{2.17} = 184$ sweeps. A thousand independent samples take $2\tau\times 1000 = 3.7\times 10^{5}$ sweeps of 1024 spins: $3.8\times 10^{8}$ attempted flips.

(b) $\tau = 0.1\times 256^{2.17} = 1.7\times 10^{4}$ sweeps. The run is $3.4\times 10^{7}$ sweeps of 65,536 spins: $2.2\times 10^{12}$ attempted flips.

(c) The cost grew by a factor of 5800 for a lattice 8 times larger: $8^{2 + 2.17} = 5800$. The cost of an independent sample scales as $L^{d + z}$.

(d) $\tau = 0.6\times 256^{0.25} = 2.4$ sweeps, so 4800 sweeps or $3.1\times 10^{8}$ flips. That is 7000 times fewer than Metropolis at this size, and about what Metropolis needed at $L = 32$.
:::

#### Problem 6: Correlations in space

Simulate a $64\times 64$ lattice at $k_BT/J = 3.5$, 3.0, 2.6 and 2.4. (a) Measure the correlation function $G(r) = \langle s_is_{i+r}\rangle - \langle s_i\rangle\langle s_{i+r}\rangle$ along a row, averaging over all spins and over the run. Mind the periodic boundaries: the largest distance is $L/2$. (b) Fit $G(r) \sim e^{-r/\xi}$ and plot $\xi$ against temperature. (c) Compare with $\xi \sim |t|^{-\nu}$ and $\nu = 1$. (d) What limits $\xi$ as $T \to T_c$, and what happens to the autocorrelation time of the run on the way?

#### Problem 7: Hysteresis

Take a $32\times 32$ lattice at $k_BT = 1.8J$. (a) Equilibrate at $h = +1$, then lower the field to $-1$ in 40 steps, running 50 sweeps at each step and starting each from the last state of the one before. Raise the field back in the same way and plot $m$ against $h$. (b) Repeat with 500 and with 5000 sweeps per step. How does the loop change? (c) Repeat at $k_BT = 3J$. (d) What would the loop be for an infinitely slow sweep? Relate what you see to the trapped walk on the Müller-Brown surface.

#### Problem 8: Project: finite-size scaling and critical slowing down

(a) Simulate lattices with $L = 8$, 16, 32 and 64 at 30 temperatures around $T_c$, and plot $\chi_T$ against $T$. (b) Plot the height of the peak of $\chi_T$ against $L$ on logarithmic axes and find $\gamma/\nu$. The exact value is $7/4$. (c) Plot $\chi_TL^{-7/4}$ against $(T - T_c)L$ for all sizes on one graph. What do you see, and what does it say about the role of $\xi/L$? (d) Measure the autocorrelation time of $|m|$ at $T_c$ for each size with single flips and with the Wolff algorithm, and find the two dynamic exponents. (e) Estimate the computer time for 1000 independent samples of a $512\times 512$ lattice at $T_c$ with each algorithm.
