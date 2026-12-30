---
kernelspec:
  name: python3
  display_name: Python 3
---

# B7. Markov State Models and Maximum Caliber

[Slides for this lecture](https://dpotoyan.github.io/Statmech4ChemBio/slides/appendix_b/07_markov_models.html)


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

- A **Markov state model** is a master equation estimated from trajectories. Configuration space is divided into states, transitions between them are counted at a **lag time** $\tau$, and the transition matrix is the matrix of maximum likelihood.
- Its eigenvalues give the **relaxation times** of the slow processes, and its stationary eigenvector gives the equilibrium populations. Both come from many short trajectories, none of which has to reach equilibrium.
- The model is valid when its time scales do not depend on the lag time. A coarse or badly placed division into states makes the model **too fast**, never too slow. This is a variational principle for slow processes.
- From the transition matrix follow the quantities of rate theory: mean first-passage times and the **committor**, the probability to reach the product before the reactant.
- **Maximum caliber** is the maximum entropy principle for trajectories. The least biased distribution of paths with given averages is an exponential family over paths, with a partition function of its own.
- With the equilibrium populations and one dynamical average as constraints, maximum caliber gives rate constants proportional to $\sqrt{\pi_i/\pi_j}$, and it predicts how the kinetics change when the populations do.

:::

### Many short trajectories and one slow process

[Lecture 6.4](../6_kinetics/04_rates.md) ended with a problem. A molecular dynamics trajectory spends nearly all of its time inside one well, and a rate is known only after many crossings. A trajectory long enough for that is often out of reach. Many short trajectories are not: they run in parallel, on thousands of processors, from different starting points. No single one of them shows the slow process. The question of this lecture is how to combine them.

The test case is a particle that diffuses in a potential with three wells, with $k_BT = 1$ and $D = 1$ as units. Its relaxation times and equilibrium populations are known exactly from the grid master equation of [Lecture 6.2](../6_kinetics/02_fokker_planck.md). The data are 4000 trajectories of the Langevin dynamics of [Lecture 6.1](../6_kinetics/01_langevin.md), each of length 10 and each started at a random position.

```{code-cell} python
:tags: [hide-input]
U = lambda x: -2.5 * np.cos(np.pi * x) + 0.05 * x**4 + 0.15 * x          # three wells; units k_BT = 1, D = 1
dU = lambda x: 2.5 * np.pi * np.sin(np.pi * x) + 0.2 * x**3 + 0.15

def exact(extra=None, n=640, lo=-3.2, hi=3.2):
    """Grid master equation of Lecture 6.2 for U(x), or for U(x) + extra(x).
    Returns the grid, the Boltzmann distribution, the relaxation times, the slow functions and the rate matrix."""
    x = np.linspace(lo, hi, n); h = x[1] - x[0]
    u = U(x) if extra is None else U(x) + extra(x)
    L = np.zeros((n, n))
    L[np.arange(1, n), np.arange(n - 1)] = np.exp(-(u[1:] - u[:-1]) / 2) / h**2       # hop to the right
    L[np.arange(n - 1), np.arange(1, n)] = np.exp(-(u[:-1] - u[1:]) / 2) / h**2       # hop to the left
    L -= np.diag(L.sum(0))
    p = np.exp(-(u - u.min())); p /= p.sum()
    S = L * np.sqrt(p)[None, :] / np.sqrt(p)[:, None]                                # symmetric by detailed balance
    w, v = np.linalg.eigh(0.5 * (S + S.T))
    order = np.argsort(-w)
    return x, p, -1 / w[order][1:4], (v[:, order] / np.sqrt(p)[:, None])[:, :3], L

def brownian(x0, n_steps, dt, rng, stride=10):
    """Overdamped Langevin dynamics of independent particles. Returns the positions every stride steps."""
    out = np.empty((n_steps // stride, len(x0))); x = x0.copy()
    for s in range(n_steps):
        x += -dU(x) * dt + np.sqrt(2 * dt) * rng.normal(size=x.shape)
        if (s + 1) % stride == 0: out[(s + 1) // stride - 1] = x
    return out

xg, p_eq, t_exact, psi_exact, L_exact = exact()
left, right = (xg > -1.5) & (xg < -0.5), (xg > 0.5) & (xg < 1.5)
tops = np.array([xg[left][np.argmax(U(xg[left]))], xg[right][np.argmax(U(xg[right]))]])   # the two barrier tops
well = lambda x: np.digitize(x, tops)                                                     # 0, 1, 2: left, center, right
pop_exact = np.array([p_eq[well(xg) == k].sum() for k in range(3)])

rng = np.random.default_rng(0)
dt, stride = 0.002, 10; frame = dt * stride                    # time between saved frames
traj = brownian(rng.uniform(-2.6, 2.6, 4000), 5000, dt, rng)   # 4000 trajectories of length 10, frames in rows
moved = (well(traj[-1]) != well(traj[49])).mean()               # the well at the end against the well at t = 1
print(f"exact relaxation times: {t_exact[0]:.1f} and {t_exact[1]:.1f}, then {t_exact[2]:.2f}")
print("exact populations of the left, center and right well:", np.round(pop_exact, 3))
print(f"barrier tops at {tops[0]:.2f} and {tops[1]:.2f}, heights above the center well {U(tops[0]) - U(xg).min():.1f} and {U(tops[1]) - U(xg).min():.1f}")
print(f"{traj.shape[1]} trajectories of length {traj.shape[0] * frame:.0f}; {100 * moved:.0f}% of them end in another well than the one they are in at t = 1")
```

```{code-cell} python
:tags: [hide-input]
# fig: msm_trajectories
# A potential with three wells, and twelve of the 4000 short trajectories that are the data of the lecture
fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.9), gridspec_kw={"width_ratios": [1, 1.25]})
ax[0].plot(xg, U(xg), color="k")
for k, (xc, name) in enumerate(((-1.95, "left"), (0.0, "center"), (1.95, "right"))):
    ax[0].text(xc, U(xc) - 0.95, f"{name}\n{pop_exact[k]:.2f}", ha="center", va="center", fontsize=11, color=TEAL)
ax[0].set(xlabel="$x$", ylabel=r"$U(x)\,/\,k_BT$", xlim=(-3.0, 3.0), ylim=(-4.2, 4.5))

time_axis = (np.arange(traj.shape[0]) + 1) * frame
colors = [TEAL, CARDINAL, ORANGE, PURPLE]
for k, j in enumerate([3, 11, 20, 34, 41, 56, 62, 77, 85, 93, 104, 118]):
    ax[1].plot(time_axis, traj[:, j], color=colors[k % 4], lw=0.8)
for top in tops: ax[1].axhline(top, color=GRAY, lw=0.8, ls=":")
ax[1].set(xlabel="time", ylabel="$x$", xlim=(0, 10), ylim=(-3.0, 3.0))
fig.tight_layout()
plt.show()
```

Fig. Left: the potential, with the equilibrium populations of its three wells. Right: 12 of the 4000 trajectories. The dotted lines are the barrier tops.

- **Most trajectories stay in the well where they settle.** Seven in ten are in the same well at the end as at $t = 1$. None is long enough to show a relaxation: a trajectory has the length 10, and the slowest relaxation time is 20.5.
- **The starting points are not drawn from the Boltzmann distribution.** They are spread evenly over the three wells, so the data as a whole are not at equilibrium.
- **Inside a well each trajectory equilibrates quickly,** in a time of about 0.06. This separation of time scales is what the method uses.

The lecture answers three questions.

- **How are kinetics and equilibrium estimated from trajectories that are shorter than the slowest process?** By counting transitions between states, and solving the master equation that the counts define.
- **When is a model of jumps between states valid?** When the states are fine enough and the lag time long enough that the jumps have no memory.
- **What is the least biased model of dynamics when only a few averages are known?** The one of maximum entropy over paths, which is called maximum caliber.

### From trajectories to a transition matrix

A Markov state model is built in three steps.

- **Divide configuration space into states.** Here the states are intervals of $x$. For a protein they are clusters of similar conformations.
- **Choose a lag time $\tau$,** the time step of the model. It can be much longer than the time step of the simulation.
- **Count.** For every pair of states, count how often a trajectory that is in state $j$ is found in state $i$ a time $\tau$ later.

:::{important} **Markov state model**

$$
T_{ij}(\tau) = \frac{c_{ij}(\tau)}{\sum_kc_{kj}(\tau)}
\qquad\qquad
P_i(t + \tau) = \sum_jT_{ij}(\tau)\,P_j(t)
$$

- $c_{ij}(\tau)$: the number of times a trajectory is in state $j$ at some time $t$ and in state $i$ at $t + \tau$, over all times and all trajectories.
- $T_{ij}(\tau)$: the **transition probability** from $j$ to $i$ in the time $\tau$, in the convention of [Lecture 4.3](../4_ising/02_MCMC.md). The columns of the matrix sum to one.
- It is the transition matrix of maximum likelihood for the observed jumps.
- The second equation is the master equation of [Lecture 6.5](../6_kinetics/05_master_equations.md) in steps of $\tau$, with $\mathbf T(\tau) = e^{\mathbf L\tau}$.
- **The assumption:** the next state depends on the present state only, and not on the path that led to it.
:::

:::{tip} **Going further: the transition matrix of maximum likelihood**
:class: dropdown

**Step 1: the likelihood of the data.** For a Markov chain the probability of a trajectory is a product of transition probabilities, one for each step. Collecting equal factors:

$$
p(\text{data}\mid\mathbf T) \propto \prod_{i,j}T_{ij}^{\,c_{ij}}
\qquad\qquad
\ln p = \sum_{i,j}c_{ij}\ln T_{ij} + \text{const}
$$

**Step 2: maximize with normalized columns.** Add a Lagrange multiplier $\alpha_j$ for each constraint $\sum_iT_{ij} = 1$:

$$
\frac{\partial}{\partial T_{ij}}\Big[\sum_{i,j}c_{ij}\ln T_{ij} - \sum_j\alpha_j\Big(\sum_iT_{ij} - 1\Big)\Big] = \frac{c_{ij}}{T_{ij}} - \alpha_j = 0
$$

**Step 3: fix the multiplier.** Summing $T_{ij} = c_{ij}/\alpha_j$ over $i$ gives $\alpha_j = \sum_ic_{ij}$, the number of times state $j$ was left or kept:

$$
T_{ij} = \frac{c_{ij}}{\sum_kc_{kj}}
$$

- The estimate is conditional on the starting state $j$. How often the data visit each state does not enter. This is why the trajectories do not have to be distributed as at equilibrium.
- With a uniform prior the posterior of each column is a Dirichlet distribution ([Appendix B1](01_bayes_maxent.md)). The relative error of $T_{ij}$ is about $1/\sqrt{c_{ij}}$, so the rare transitions between wells carry the largest errors.
- Successive frames are correlated, so the counts overstate the number of independent observations. Honest error bars count transitions that are a lag time apart, or resample whole trajectories.
:::

:::{note} **Example: counting transitions**

A trajectory is saved every nanosecond and visits the states A A A B B A A A A B A A. Estimate the transition matrix for a lag time of 1 ns.

**Solution.** There are 11 pairs of successive frames. Of the 8 pairs that start in A, 6 stay in A and 2 go to B. Of the 3 pairs that start in B, 1 stays and 2 go to A:

$$
T_{\rm BA} = \frac{2}{8} = 0.25 \quad\ T_{\rm AA} = 0.75 \qquad\quad T_{\rm AB} = \frac{2}{3} = 0.67 \quad\ T_{\rm BB} = 0.33
$$

Here $T_{\rm BA}$ is the probability of the jump from A to B. With 2 counts for each jump the relative error of the two jump probabilities is about $1/\sqrt2$, or 70%. A real model rests on hundreds of counts for each transition that matters.
:::

The cell counts the transitions of the 4000 trajectories between the three wells, at a lag time of 0.5.

```{code-cell} python
:tags: [hide-input]
def count(traj, edges, lag):
    """Count matrix: C[i, j] is the number of transitions from state j to state i in lag frames."""
    s = np.digitize(traj, edges); n = len(edges) + 1
    C = np.zeros((n, n))
    np.add.at(C, (s[lag:].ravel(), s[:-lag].ravel()), 1)
    return C

def spectrum(T, tau, k=3):
    """Stationary distribution, relaxation times and slow functions of a transition matrix with columns that sum to one."""
    w, v = np.linalg.eig(T)
    order = np.argsort(-w.real); w, v = w.real[order], v.real[:, order]
    pi = v[:, 0] / v[:, 0].sum()
    psi = v[:, :k] / pi[:, None]                                # left eigenvectors: functions of the state
    psi /= np.sqrt((pi[:, None] * psi**2).sum(0))
    return pi, -tau / np.log(np.clip(w[1:k], 1e-12, 1 - 1e-12)), psi

lag = 25; tau = lag * frame
C3 = count(traj, tops, lag); T3 = C3 / C3.sum(0)
pi3, t3, _ = spectrum(T3, tau)
np.set_printoptions(suppress=True)
print(f"lag time {tau}: counts from the well of the column to the well of the row (left, center, right)")
print(C3.astype(int))
print("transition matrix"); print(np.round(T3, 4))
print("stationary populations:", np.round(pi3, 3), "  exact:", np.round(pop_exact, 3))
print("fraction of all frames in each well:", np.round([(well(traj) == k).mean() for k in range(3)], 3))
print(f"relaxation times: {t3[0]:.1f} and {t3[1]:.1f}   exact: {t_exact[0]:.1f} and {t_exact[1]:.1f}")
```

About 2% of the frames change their well during a lag time, and direct jumps between the two outer wells are almost absent: a few dozen counts in two million. The last three lines of the output are the subject of the next section: the model returns the equilibrium populations and both relaxation times, although the data were neither at equilibrium nor long enough to show a relaxation.

### Time scales from eigenvalues

The transition matrix is used as the rate matrix was in [Lecture 6.2](../6_kinetics/02_fokker_planck.md): through its eigenvalues and eigenvectors.

:::{important} **Implied time scales**

$$
\sum_jT_{ij}(\tau)\,\phi_{k,j} = \mu_k(\tau)\,\phi_{k,i}
\qquad\qquad
t_k = -\frac{\tau}{\ln\mu_k(\tau)}
$$

- The eigenvalues are ordered, $1 = \mu_0 > \mu_1 \ge \mu_2 \ge \dots$ The first belongs to the **stationary distribution** $\pi_i = \phi_{0,i}$, the equilibrium populations of the states.
- $t_k$: the **relaxation times** of the model, the inverse of the relaxation rates $\lambda_k$ of Lecture 6.2. They are called implied time scales.
- For a Markov process $\mu_k(\tau) = e^{-\tau/t_k}$, so $t_k$ does not depend on the lag time. This is the test of the model.
- $\phi_k$: the redistribution of probability in process $k$. Its sign tells which states empty and which fill.
- $\psi_{k,i} = \phi_{k,i}/\pi_i$: the **slow functions**. They are nearly constant inside a metastable state and change across a barrier.
- A gap in the spectrum after $m - 1$ slow processes means $m$ metastable states.
:::

:::{tip} **Going further: why the eigenvalues are exponentials of the lag time**
:class: dropdown

**Step 1: Chapman-Kolmogorov.** For a Markov process, going from $j$ to $i$ in the time $2\tau$ means going to some state $l$ in the first half and from there to $i$ in the second:

$$
T_{ij}(2\tau) = \sum_lT_{il}(\tau)\,T_{lj}(\tau) \qquad\Longrightarrow\qquad \mathbf T(n\tau) = \mathbf T(\tau)^n
$$

**Step 2: powers of a matrix have powers of its eigenvalues,** with the same eigenvectors:

$$
\mu_k(n\tau) = \mu_k(\tau)^n \qquad\Longrightarrow\qquad \mu_k(\tau) = e^{-\tau/t_k}
$$

**Step 3: detailed balance makes the eigenvalues real.** With $T_{ij}\pi_j = T_{ji}\pi_i$ the matrix $\pi_i^{-1/2}\,T_{ij}\,\pi_j^{1/2}$ is symmetric and has the eigenvalues of $\mathbf T$.

- With $\mathbf T = e^{\mathbf L\tau}$ the eigenvectors are those of the rate matrix, and $1/t_k = \lambda_k$.
- Relaxation is then a sum of decaying exponentials without oscillations, as in Lecture 6.2.
- If $t_k$ computed from the data changes with $\tau$, the jumps between the chosen states are not a Markov process at that lag time.
:::

:::{note} **Example: a model with two states**

A model with the states A and B and a lag time of 1 ns has the jump probabilities $a = 0.02$ from A to B and $b = 0.08$ from B to A. Find the equilibrium populations, the relaxation time and the two rate constants.

**Solution.** The stationary state has equal flows, $a\,\pi_{\rm A} = b\,\pi_{\rm B}$:

$$
\pi_{\rm A} = \frac{b}{a + b} = 0.8 \qquad \pi_{\rm B} = 0.2
$$

The trace of the matrix is $(1 - a) + (1 - b) = 1 + \mu_1$, so $\mu_1 = 1 - a - b = 0.90$ and

$$
t_1 = -\frac{1\ \text{ns}}{\ln0.90} = 9.5\ \text{ns}
$$

For two states $1/t_1 = k_f + k_b$ ([Lecture 6.4](../6_kinetics/04_rates.md)), with $k_f/k_b = \pi_{\rm B}/\pi_{\rm A} = 1/4$. Then $k_f = 0.021\ \text{ns}^{-1}$ and $k_b = 0.084\ \text{ns}^{-1}$. They are close to $a/\tau$ and $b/\tau$, because few jumps happen in one lag time.
:::

The three-state model above has two relaxation times and no room for anything faster. The cell repeats the analysis with 28 states.

```{code-cell} python
:tags: [hide-input]
edges = np.linspace(-2.6, 2.6, 27)                             # 28 states: 26 bins and the two ends
centers = np.concatenate([[edges[0] - 0.1], 0.5 * (edges[1:] + edges[:-1]), [edges[-1] + 0.1]])
widths = np.concatenate([[np.nan], np.diff(edges), [np.nan]])
C = count(traj, edges, lag); T = C / C.sum(0)
pi, t_msm, psi = spectrum(T, tau)
raw = np.bincount(np.digitize(traj, edges).ravel(), minlength=len(centers)) / traj.size
group = well(centers)
print(f"{len(centers)} states, lag time {tau}")
print(f"relaxation times: {t_msm[0]:.1f} and {t_msm[1]:.1f}   exact: {t_exact[0]:.1f} and {t_exact[1]:.1f}")
print("populations of the wells:", np.round([pi[group == k].sum() for k in range(3)], 3), "  exact:", np.round(pop_exact, 3))
```

```{code-cell} python
:tags: [hide-input]
# fig: msm_modes
# Stationary distribution and the two slow functions of a Markov state model with 28 states, against the exact ones
fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.9))
h = xg[1] - xg[0]
ax[0].plot(xg, p_eq / h, color="k", lw=1.6)
ax[0].step(centers[1:-1], (raw / widths)[1:-1], where="mid", color=ORANGE, lw=1.6)
ax[0].plot(centers[1:-1], (pi / widths)[1:-1], "o", color=TEAL, ms=5)
ax[0].text(-2.9, 1.42, "Boltzmann (line) and\nstationary vector (dots)", color=TEAL, ha="left", fontsize=11)
ax[0].text(0.75, 0.95, "histogram of\nall frames", color=ORANGE, ha="left", fontsize=11)
ax[0].set(xlabel="$x$", ylabel="probability density", xlim=(-3.0, 3.0), ylim=(0, 1.7))

for k, col in ((1, TEAL), (2, PURPLE)):
    sign = np.sign(np.sum(psi[:, k] * np.interp(centers, xg, psi_exact[:, k])))
    scale = np.sqrt(np.sum(p_eq * psi_exact[:, k]**2))
    ax[1].plot(xg, psi_exact[:, k] / scale, color=col, lw=1.6)
    ax[1].plot(centers[1:-1], sign * psi[1:-1, k], "o", color=col, ms=5)
ax[1].axhline(0, color=GRAY, lw=0.8)
ax[1].text(-2.9, -1.45, f"$\\psi_1$, $t_1 = {t_msm[0]:.1f}$", color=TEAL, ha="left", fontsize=11)
ax[1].text(-0.55, 1.75, f"$\\psi_2$, $t_2 = {t_msm[1]:.1f}$", color=PURPLE, ha="left", fontsize=11)
ax[1].set(xlabel="$x$", ylabel="slow function", xlim=(-3.0, 3.0), ylim=(-2.4, 2.4))
fig.tight_layout()
plt.show()
```

Fig. A Markov state model with 28 states and a lag time of 0.5. Left: its stationary distribution (teal dots), the Boltzmann distribution (black) and the histogram of all frames of the data (orange). Right: its two slow functions (dots) and the exact ones from the grid master equation (lines).

- **The histogram of the data is wrong, and the stationary vector is right.** The data keep the memory of their starting points, with too much weight in the right well. The model only uses what happens after a frame, given where the frame is.
- **The slow functions are steps.** They are flat inside each well and jump at a barrier, so each one marks an exchange between groups of wells.
- **The slowest process** moves probability between the left well and the right one, the two that are farthest apart. **The second** exchanges the center with the two outer wells.
- **Both relaxation times are within a few percent of the exact ones,** from trajectories half as long as the slower of them.


### The lag time and the choice of states

The jumps between states are not a Markov process at short times. A state holds many configurations, and the name of the state does not say where in it the system is. A particle that has just crossed a barrier top is still next to it and is likely to cross back, while a particle deep in the well is not. This memory lasts as long as the equilibration inside a state. A model with a lag time longer than that is Markovian, and a model with a shorter one is not.

The cell estimates the slowest relaxation time for a range of lag times and three divisions into states: two states with the boundary in the middle of the center well, three states with the boundaries on the barrier tops, and the 28 states of the last figure. It also tests the three-state model as the Chapman-Kolmogorov equation asks: a model estimated at the lag time $\tau$ predicts the transition probabilities at $n\tau$, and these can be counted directly.

```{code-cell} python
:tags: [hide-input]
lags = np.array([1, 2, 5, 10, 25, 50, 100, 200])
models = {"2 states": np.array([0.0]), "3 states": tops, "28 states": edges}
t_lag = {}
for name, e in models.items():
    t_lag[name] = np.array([spectrum(count(traj, e, l) / count(traj, e, l).sum(0), l * frame, k=2)[1][0] for l in lags])
print("lag time:  ", lags * frame)
for name in models: print(f"{name:9s}:", np.round(t_lag[name], 1))
print(f"exact    : {t_exact[0]:.1f}")

T_of = lambda l: count(traj, tops, l) / count(traj, tops, l).sum(0)
direct_lags = np.arange(10, 301, 10)
stay_direct = np.array([T_of(l)[1, 1] for l in direct_lags])                 # center to center, counted at each lag
stay_short = np.array([np.linalg.matrix_power(T_of(1), l)[1, 1] for l in direct_lags])
stay_long = np.array([np.linalg.matrix_power(T_of(25), l // 25)[1, 1] for l in direct_lags[direct_lags % 25 == 0]])
```

```{code-cell} python
:tags: [hide-input]
# fig: msm_lag
# The slowest implied time scale against the lag time for three discretizations, and a Chapman-Kolmogorov test
fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.9))
ax[0].axhline(t_exact[0], color="k", lw=1.2, ls="--")
for name, col in (("2 states", ORANGE), ("3 states", CARDINAL), ("28 states", TEAL)):
    ax[0].semilogx(lags * frame, t_lag[name], "o-", color=col)
ax[0].text(0.021, 21.3, "exact", fontsize=11, ha="left")
ax[0].text(0.5, 22.6, "28 states", color=TEAL, fontsize=11, ha="left")
ax[0].text(0.25, 12.2, "3 states, boundaries\non the barrier tops", color=CARDINAL, fontsize=11, ha="left")
ax[0].text(0.021, 3.0, "2 states, boundary\nin the center well", color=ORANGE, fontsize=11, ha="left")
ax[0].set(xlabel=r"lag time $\tau$", ylabel="slowest relaxation time $t_1$", ylim=(0, 25))

ax[1].plot(direct_lags * frame, stay_direct, "o", color="k", ms=4)
ax[1].plot(direct_lags * frame, stay_short, color=ORANGE)
ax[1].plot(direct_lags[direct_lags % 25 == 0] * frame, stay_long, "s-", color=TEAL, ms=5)
ax[1].text(3.1, 0.955, "counted directly (dots)", fontsize=11, ha="left")
ax[1].text(3.1, 0.935, r"model with $\tau = 0.5$", color=TEAL, fontsize=11, ha="left")
ax[1].text(1.2, 0.815, r"model with $\tau = 0.02$", color=ORANGE, fontsize=11, ha="left")
ax[1].set(xlabel="time", ylabel="probability to be in the center well", xlim=(0, 6.2), ylim=(0.78, 1.0))
fig.tight_layout()
plt.show()
```

Fig. Left: the slowest relaxation time of three Markov state models against the lag time, with the exact value (dashed). Right: the probability that a trajectory that starts in the center well is in the center well a time $t$ later, counted directly (black dots) and predicted by three-state models estimated at $\tau = 0.02$ (orange) and at $\tau = 0.5$ (teal).

- **Every estimate lies below the exact value or within a few percent of it,** which is the statistical error. A poor model is too fast, never too slow.
- **The estimates rise with the lag time and level off.** The level part is where the model is Markovian. The lag time is chosen at its beginning: there the systematic error is gone and the number of independent counts is still large.
- **Better states need a shorter lag time.** With 28 states the estimate has converged at $\tau = 0.1$. With boundaries on the barrier tops it takes $\tau \approx 0.5$ to 1. With a boundary in the middle of the center well the estimate is 0.1 at the shortest lag time and 5.6 at $\tau = 4$: this model sees the diffusion across its boundary and little of the slow process.
- **The short-lag model fails the Chapman-Kolmogorov test.** It counts the recrossings at a barrier top as transitions, and empties the well too fast. The model with $\tau = 0.5$ stays within 0.02 of the direct counts up to twelve times its lag time.

The left panel shows a rule that holds in general.

:::{important} **A variational principle for slow processes**

$$
\frac{\langle f(x_t)\,f(x_{t+\tau})\rangle}{\langle f^2\rangle} \;\le\; \mu_1(\tau) = e^{-\tau/t_1}
\qquad\text{for any } f \text{ with } \langle f\rangle = 0
$$

- The averages are over equilibrium trajectories of a dynamics with detailed balance.
- The equality holds only for the exact slow function, $f = \psi_1$.
- A Markov state model searches among the functions that are constant on each state. Its $t_1$ is therefore never above the exact one, apart from statistical error.
- Of two divisions into states, the one with the longer time scales is the better one. Splitting a state never shortens them.
:::

:::{tip} **Going further: the autocorrelation of any function is bounded by the slowest mode**
:class: dropdown

**Step 1: expand in the slow functions.** With detailed balance the functions $\psi_k$ are orthonormal in the equilibrium average, $\langle\psi_k\psi_l\rangle = \delta_{kl}$, and $\psi_0 = 1$. A function with zero mean has no component along $\psi_0$:

$$
f(x) = \sum_{k\ge1}a_k\,\psi_k(x) \qquad\qquad \langle f^2\rangle = \sum_{k\ge1}a_k^2
$$

**Step 2: propagate.** The average of $\psi_k$ a time $\tau$ later, given the present configuration, is $\mu_k(\tau)$ times its present value. This is what it means to be an eigenfunction of the dynamics:

$$
\big\langle f(x_{t+\tau})\big\rangle_{x_t} = \sum_{k\ge1}a_k\,\mu_k(\tau)\,\psi_k(x_t)
$$

**Step 3: average over the present configuration,** using the orthonormality again:

$$
\langle f(x_t)\,f(x_{t+\tau})\rangle = \sum_{k\ge1}a_k^2\,\mu_k(\tau) \;\le\; \mu_1(\tau)\sum_{k\ge1}a_k^2
$$

- This is the Rayleigh-Ritz principle of quantum mechanics with the sign reversed: the slowest mode has the largest eigenvalue. It is one more bound that turns an estimate into an optimization, like the free energy of [Appendix B5](05_variational.md).
- With step functions as the basis, the best coefficients solve the eigenvalue problem of the Markov state model. A boundary placed where $\psi_1$ jumps, on the barrier top, loses the least.
- Other bases give other methods. Linear combinations of coordinates give time-lagged independent component analysis. A neural network that outputs the functions, trained to maximize the same bound, gives the VAMPnets.
- The slow functions are also the best collective variables for the enhanced sampling of [Lecture 5.7](../5_fluids/07_enhanced_sampling.md).
:::

:::{note} **Example: is the model Markovian?**

A three-state model has the second eigenvalue $\mu_1 = 0.9936$ at the lag time 0.1 and $\mu_1 = 0.9524$ at the lag time 1.0. Find the implied time scales. Is the model Markovian at the shorter lag time?

**Solution.**

$$
t_1(0.1) = -\frac{0.1}{\ln0.9936} = 15.6 \qquad\qquad t_1(1.0) = -\frac{1.0}{\ln0.9524} = 20.5
$$

A Markov model at $\tau = 0.1$ predicts $\mu_1(1.0) = 0.9936^{10} = 0.938$. The data give 0.952, a slower decay. The model at the lag time 0.1 is not Markovian: some of the jumps that it counts are recrossings, which are undone within the next few steps.
:::

The widget builds the model for the same potential.

```{anywidget} ../widgets/msm_lag.mjs
{"states": 3, "lag": 0.5}
```

- **Change the number of states at a short lag time.** The states are intervals of equal width, so the boundaries move. Three states put them near the barrier tops. Two or four states put one in the middle of the center well, and the time scale drops.
- **Raise the lag time.** Every model approaches the exact value from below, the poor ones slowly.
- **Draw new trajectories** to see the statistical error, which grows with the lag time.

### Equilibrium and rates from short trajectories

Two results of the model have appeared already: the equilibrium populations and the relaxation times, from trajectories that neither started at equilibrium nor ran long enough to reach it. The reason is that the model needs local information only. Each trajectory has to be longer than the lag time and has to equilibrate inside the states it visits. The global balance between the wells is then computed, not simulated.

A transition matrix also answers the questions of [Lecture 6.4](../6_kinetics/04_rates.md) without a reaction coordinate chosen in advance. Call a set of states A the reactant and another set B the product.

:::{important} **Committor**

$$
q_i = \sum_jT_{ji}(\tau)\,q_j
\qquad\qquad
q_i = 0 \text{ in A} \qquad q_i = 1 \text{ in B}
$$

- $q_i$: the **committor**, the probability that a trajectory that leaves state $i$ reaches B before A.
- The first equation holds for the states outside A and B. It is linear, with one unknown for each of them.
- The states with $q = \tfrac12$ are the **transition states**: from there the two outcomes are equally likely. This is the dividing surface of Lecture 6.4, found from the dynamics.
- Committor and stationary distribution together give the flux of reactive trajectories through every state, and with it the rate constant and the pathways. This is transition path theory.
:::

:::{tip} **Going further: first-step analysis**
:class: dropdown

**Step 1: condition on the first step.** A trajectory that leaves state $i$ is in state $j$ after one lag time with the probability $T_{ji}$, and from there it reaches B first with the probability $q_j$:

$$
q_i = \sum_jT_{ji}\,q_j
$$

In A the trajectory has already lost, $q = 0$, and in B it has already won, $q = 1$.

**Step 2: the mean first-passage time by the same argument.** Let $m_i$ be the mean time to reach B from state $i$. One step takes the time $\tau$, and then the clock starts again in state $j$:

$$
m_i = \tau + \sum_jT_{ji}\,m_j \qquad\qquad m_i = 0 \text{ in B}
$$

**Step 3: the continuous limit.** For diffusion in one dimension the two equations become the backward equations of Lecture 6.4. The committor between $a$ and $b$ is

$$
q(x) = \frac{\int_a^xe^{\beta U(y)}\,dy}{\int_a^be^{\beta U(y)}\,dy}
$$

- The integrand is largest on the barrier tops, so $q(x)$ rises there and is flat in the wells.
- The mean first-passage time is the inverse of a rate constant when the starting state is metastable. Unlike a relaxation time it depends on the definition of the target.
- First-step analysis is the discrete form of the backward equation. The master equation for the probabilities is the forward one.
:::

```{code-cell} python
:tags: [hide-input]
A, B = centers < -1.7, centers > 1.7                           # reactant: the left well; product: the right well
mid = ~(A | B)
q = np.zeros(len(centers)); q[B] = 1
q[mid] = np.linalg.solve(np.eye(mid.sum()) - T.T[np.ix_(mid, mid)], T.T[np.ix_(mid, B)].sum(1))
inner = (xg >= -1.7) & (xg <= 1.7)
q_exact = np.cumsum(np.exp(U(xg[inner]))); q_exact /= q_exact[-1]

m = np.zeros(len(centers))                                     # mean first-passage time to B
m[~B] = np.linalg.solve(np.eye((~B).sum()) - T.T[np.ix_(~B, ~B)], tau * np.ones((~B).sum()))
free = xg <= 1.7
m_exact = np.linalg.solve(L_exact.T[np.ix_(free, free)], -np.ones(free.sum()))
i_c, i_l = np.argmin(np.abs(centers)), np.argmin(np.abs(centers + 1.9))
print(f"committor in the center well: {q[i_c]:.3f}   exact: {np.interp(0.0, xg[inner], q_exact):.3f}")
print(f"mean first-passage time to the right well from the center: {m[i_c]:.0f}   exact: {np.interp(0.0, xg[free], m_exact):.0f}")
print(f"mean first-passage time to the right well from the left:   {m[i_l]:.0f}   exact: {np.interp(-1.9, xg[free], m_exact):.0f}")
```

```{code-cell} python
:tags: [hide-input]
# fig: msm_committor
# Committor from the left to the right well and mean first-passage time to the right well, from the model and exact
fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.9))
ax[0].plot(xg[inner], q_exact, color="k", lw=1.6)
ax[0].plot(centers[1:-1], q[1:-1], "o", color=TEAL, ms=5)
ax[0].axhline(0.5, color=GRAY, lw=0.8, ls=":")
for top in tops: ax[0].axvline(top, color=GRAY, lw=0.8, ls=":")
ax[0].text(-2.85, 0.9, "model (dots)\nexact (line)", color=TEAL, fontsize=11, ha="left")
ax[0].text(-0.75, 0.33, "center well", fontsize=11, ha="left")
ax[0].set(xlabel="$x$", ylabel="committor to the right well", xlim=(-3.0, 3.0), ylim=(-0.03, 1.03))

ax[1].plot(xg[free], m_exact, color="k", lw=1.6)
ax[1].plot(centers[1:-1][~B[1:-1]], m[1:-1][~B[1:-1]], "o", color=TEAL, ms=5)
for top in tops: ax[1].axvline(top, color=GRAY, lw=0.8, ls=":")
ax[1].set(xlabel="starting position $x$", ylabel="mean time to reach the right well", xlim=(-3.0, 3.0), ylim=(0, None))
fig.tight_layout()
plt.show()
```

Fig. Left: the committor from the left well (A) to the right well (B) from the 28-state model (dots) and exactly (line). Right: the mean first-passage time to the right well against the starting position. The dotted vertical lines are the barrier tops.

- **The committor is a staircase.** It is flat in a well, where the particle forgets its position before it leaves, and it rises on the barrier tops.
- **From the center well the particle reaches the right well first 43 times out of 100.** The barrier to the right is higher by $0.3\,k_BT$, and $1/(1 + e^{0.3}) = 0.43$.
- **The mean first-passage time is a staircase too.** A start in the center well waits for one escape to the right, and may go left first. A start in the left well waits for two.
- **These times are about ten times the length of a trajectory.** They are computed from the steps between neighboring states, each of which the data show many times.


### Maximum caliber

A Markov state model is estimated from trajectories. Often there are no trajectories, or too few: an experiment gives the populations of a few states and one relaxation time, or a simulation was run for one sequence and the question is about a mutant. What is the least biased model of the dynamics then?

For equilibrium the answer of [Lecture 1.4](../1_stats/Entropy.md) was the distribution of maximum entropy that has the known averages. In 1980 Jaynes gave the same answer for dynamics, with one change: the objects that carry the probability are not states. They are paths.

:::{important} **Maximum caliber**

$$
P[\Gamma] = \frac{Q[\Gamma]\,e^{-\sum_a\gamma_aA_a[\Gamma]}}{Z_d}
\qquad\qquad
\frac{\partial\ln Z_d}{\partial\gamma_a} = -\langle A_a\rangle
$$

- $\Gamma$: a **path**, the sequence of states $s_0, s_1, \dots, s_N$ at the times $0, \tau, \dots, N\tau$.
- $Q[\Gamma]$: the probability of the path in a **reference process**, which holds what is known before the constraints. Without prior knowledge all paths are equally likely.
- $A_a[\Gamma]$: the path observables with known averages, for example the number of jumps, the time spent in a state or a net current.
- $\gamma_a$: one multiplier for each average. $Z_d = \sum_\Gamma Q[\Gamma]\,e^{-\sum_a\gamma_aA_a[\Gamma]}$ is the **dynamical partition function**.
- $P$ has the largest **caliber**, the path entropy $-\sum_\Gamma P\ln(P/Q)$, of all path distributions with these averages.
:::

:::{tip} **Going further: maximum entropy over paths**
:class: dropdown

**Step 1: the caliber.** It is the entropy of [Lecture 1.4](../1_stats/Entropy.md) with paths in the place of states, measured from the reference process:

$$
\mathcal C[P] = -\sum_\Gamma P[\Gamma]\ln\frac{P[\Gamma]}{Q[\Gamma]} = -D(P\,\|\,Q)
$$

**Step 2: maximize with the constraints** $\sum_\Gamma P[\Gamma]A_a[\Gamma] = \bar A_a$ and $\sum_\Gamma P[\Gamma] = 1$, with the multipliers $\gamma_a$ and $\nu$:

$$
-\ln\frac{P[\Gamma]}{Q[\Gamma]} - 1 - \sum_a\gamma_aA_a[\Gamma] - \nu = 0
$$

Solving for $P$, with the constant $e^{-1-\nu}$ written as $1/Z_d$:

$$
P[\Gamma] = \frac{Q[\Gamma]\,e^{-\sum_a\gamma_aA_a[\Gamma]}}{Z_d}
$$

**Step 3: the partition function generates the averages and the fluctuations:**

$$
-\frac{\partial\ln Z_d}{\partial\gamma_a} = \langle A_a\rangle
\qquad\qquad
\frac{\partial^2\ln Z_d}{\partial\gamma_a\,\partial\gamma_b} = \langle A_aA_b\rangle - \langle A_a\rangle\langle A_b\rangle
$$

- This is the exponential family of [Appendix B1](01_bayes_maxent.md), over paths. Every relation of that lecture holds, including the learning rule: adjust $\gamma_a$ until the model average of $A_a$ equals the measured one.
- A path that consists of one state gives back equilibrium statistical mechanics. With the energy as the observable, $\gamma$ is $\beta$ and $Z_d$ is $Z$.
- **Currents.** A net current changes sign when the path is run backward, $A[\tilde\Gamma] = -A[\Gamma]$. With a reference process that does not tell the two directions apart, $P[\Gamma]/P[\tilde\Gamma] = e^{-2\gamma A[\Gamma]}$. This is the form of the fluctuation theorems of [Lecture 6.6](../6_kinetics/06_fluctuation_theorems.md): the multiplier of a current is the force that drives it.
- The reweighting of a simulation in Appendix B1 tilted the weights of configurations to match an experiment. Maximum caliber tilts the weights of trajectories.
:::

:::{note} **Example: a multiplier for the number of jumps**

A system has two states. In the reference process it jumps or stays with equal probability at every step. The measured jump frequency is one jump in ten steps. Find the multiplier of the number of jumps and the least biased process.

**Solution.** The path observable is the number of jumps, a sum over steps, so the path weight is a product over steps. A step with a jump has the weight $\tfrac12e^{-\gamma}$ and a step without one has $\tfrac12$:

$$
P(\text{jump}) = \frac{e^{-\gamma}}{1 + e^{-\gamma}} = 0.1
\quad\Longrightarrow\quad
e^{-\gamma} = \tfrac19 \qquad \gamma = \ln9 = 2.2
$$

The least biased process is a Markov chain with the jump probability 0.1. Its dynamical partition function is $Z_d = \big[\tfrac12(1 + e^{-\gamma})\big]^N$ for $N$ steps, and $-\partial\ln Z_d/\partial\gamma = 0.1\,N$, the mean number of jumps.
:::

In the example the constraint is a sum over the steps of the path, and the result is a Markov chain. This is general, and the mathematics is that of the Ising chain.

:::{tip} **Going further: the transfer matrix of a path**
:class: dropdown

**Step 1: an observable that adds up over the steps.** Let the reference process be a Markov chain with the transition matrix $\mathbf Q$ and the starting distribution $\mathbf p_0$, and let

$$
A[\Gamma] = \sum_{t=0}^{N-1}a_{s_{t+1}s_t}
$$

For the number of jumps, $a_{ij} = 1 - \delta_{ij}$.

**Step 2: the partition function is a matrix product.** Every step contributes one factor:

$$
Z_d = \sum_{s_0,\dots,s_N}\Big[\prod_{t=0}^{N-1}W_{s_{t+1}s_t}\Big]p_{0,s_0} = \mathbf 1^{\sf T}\,\mathbf W^N\,\mathbf p_0
\qquad
W_{ij} = Q_{ij}\,e^{-\gamma a_{ij}}
$$

$\mathbf W$ is the **tilted matrix**. It is the transfer matrix of [Lecture 4.1](../4_ising/00_phase_transitions.md), with time in the place of the position along the chain.

**Step 3: long paths.** The largest eigenvalue $\rho(\gamma)$ of $\mathbf W$ dominates:

$$
\ln Z_d \approx N\ln\rho(\gamma)
\qquad\qquad
-\frac{\partial\ln\rho}{\partial\gamma} = \frac{\langle A\rangle}{N}
$$

**Step 4: the least biased process is a Markov chain.** With the left eigenvector of the tilted matrix, $\sum_il_iW_{ij} = \rho\,l_j$,

$$
T_{ij} = \frac{l_i\,W_{ij}}{\rho\,l_j}
$$

Its columns sum to one by the eigenvalue equation.

- $-\ln\rho(\gamma)$ is a **dynamical free energy** per step. The caliber is extensive in time as the entropy is extensive in size.
- $\ln\rho(\gamma) = \lim\frac1N\ln\langle e^{-\gamma A}\rangle_Q$ is the cumulant generating function of $A$ in the reference process. By the Gärtner-Ellis theorem of [Appendix A6](../appendix_a/a6_large_deviations.md), its Legendre transform is the rate function for the fluctuations of $A/N$.
- So maximum caliber and large deviations are one calculation, read in two ways. The tilted process is the least unlikely way in which the reference process produces a rare value of $A/N$.
- A singularity of $\rho(\gamma)$ is a phase transition in the space of trajectories. Such transitions between active and inactive trajectories are one picture of the glass transition.
:::

### Rates from populations

The most used result of maximum caliber takes the equilibrium populations as constraints, together with one dynamical average.

:::{important} **The square-root rule**

$$
k_{i\to j} = \alpha\sqrt{\frac{\pi_j}{\pi_i}}
\qquad\qquad
k'_{i\to j} = k_{i\to j}\sqrt{\frac{\pi'_j\,\pi_i}{\pi'_i\,\pi_j}}
$$

- **First equation:** the least biased rate constants for given populations $\pi_i$ and a given mean number of jumps per unit time, which fixes the frequency $\alpha$.
- **Second equation:** the least biased change of known rate constants $k_{i\to j}$ when the populations change from $\pi_i$ to $\pi'_i$.
- Both obey detailed balance. Both hold when a jump during one lag time is rare.
- If the free energy of state $i$ changes by $\delta F_i$, then $k'_{i\to j} = k_{i\to j}\,e^{-\beta(\delta F_j - \delta F_i)/2}$. **Half of the change in the reaction free energy goes to the forward barrier and half to the backward one.**
- It is the hop rule of the grid in [Lecture 6.2](../6_kinetics/02_fokker_planck.md), $k_{i\to j} = (D/h^2)\,e^{-\beta(U_j - U_i)/2}$.
:::

:::{tip} **Going further: the least biased rate constants**
:class: dropdown

**Step 1: the caliber of a stationary Markov chain.** The probability of a path is a product of transition probabilities, so the caliber of a long path is $N$ times an average over one step:

$$
\frac{\mathcal C}{N} = -\sum_{i,j}T_{ij}\,\pi_j\ln\frac{T_{ij}}{Q_{ij}}
$$

**Step 2: maximize** over $T_{ij}$ with three sets of constraints: the columns sum to one, the populations are stationary, $\sum_jT_{ij}\pi_j = \pi_i$, and the mean number of jumps per step, $\sum_{i\ne j}T_{ij}\pi_j$, is given. With a multiplier for each column, for each row, and $\gamma$ for the jumps:

$$
T_{ij} = Q_{ij}\,\sigma_i\,\rho_j\,e^{-\gamma} \quad (i \ne j)
\qquad\qquad
T_{jj} = Q_{jj}\,\sigma_j\,\rho_j
$$

**Step 3: a short lag time.** Jumps are then rare, $T_{jj} \approx Q_{jj} \approx 1$, so $\rho_j = 1/\sigma_j$.

**Step 4: stationarity.** With a reference process that has no preferred direction, $Q_{ij} = Q_{ji}$, the choice $\sigma_i = \sqrt{\pi_i}$ gives equal flows in the two directions of every pair, and with them stationary populations:

$$
T_{ij}\,\pi_j = Q_{ij}\,e^{-\gamma}\sqrt{\pi_i\,\pi_j} = T_{ji}\,\pi_i
$$

Dividing by $\pi_j$ and by the lag time gives $k_{j\to i} = \alpha\sqrt{\pi_i/\pi_j}$ for every pair of states that the reference process connects.

- Detailed balance was not imposed. It follows from a reference process without a direction.
- **A known model as the reference.** With $Q_{ij} = T_{ij}$ of a model with the populations $\pi_i$, and new populations $\pi'_i$ as the constraint, the same steps give $\sigma_i = \sqrt{\pi'_i/\pi_i}$, the second equation of the box.
- **Longer lag times.** In general the joint probability $T_{ij}\pi_j$ of two successive states is multiplied by one factor for each row and one for each column. The factors are found by rescaling the columns and the rows in turn until both have the new sums. This is iterative proportional fitting.
:::

:::{note} **Example: six rate constants from three numbers**

A molecule has three states with the populations 0.5, 0.3 and 0.2. It jumps 3.8 times per millisecond on average. Find the least biased rate constants.

**Solution.** The mean jump frequency is the sum of the flows over all ordered pairs:

$$
\sum_{i\ne j}\pi_i\,k_{i\to j} = 2\alpha\big(\sqrt{0.15} + \sqrt{0.10} + \sqrt{0.06}\big) = 1.90\,\alpha
$$

Setting this equal to $3.8\ \text{ms}^{-1}$ gives $\alpha = 2.0\ \text{ms}^{-1}$. The six rate constants, in $\text{ms}^{-1}$, are

$$
\begin{aligned}
k_{1\to2} &= 2.0\sqrt{0.3/0.5} = 1.5 & k_{1\to3} &= 1.3 & k_{2\to3} &= 1.6 \\
k_{2\to1} &= 2.0\sqrt{0.5/0.3} = 2.6 & k_{3\to1} &= 3.2 & k_{3\to2} &= 2.4
\end{aligned}
$$

Each pair obeys detailed balance, for example $0.5 \times 1.55 = 0.3 \times 2.58$. A measured relaxation time or a known barrier would be a further constraint and would change the rates.
:::

The cell tests the second equation of the box. A constant force $f$ is added to the particle in the three-well potential, which tilts the potential to $U(x) - fx$. The new populations need no new simulation. They are the old ones times a Boltzmann factor, as in the free-energy perturbation of [Lecture 5.6](../5_fluids/06_free_energy.md). Maximum caliber turns the Markov state model without the force into a model with the force, and the exact answer comes from the grid master equation.

```{code-cell} python
:tags: [hide-input]
def reweight(T, pi, pi_new, n_iter=3000):
    """Maximum caliber: the transition matrix closest to T that has the stationary distribution pi_new."""
    X = T * pi[None, :]                          # joint probability of state j now and state i one lag time later
    for _ in range(n_iter):
        X *= (pi_new / X.sum(0))[None, :]        # the present state has the new populations
        X *= (pi_new / X.sum(1))[:, None]        # and so has the next one
    return X / X.sum(0)

f_line = np.linspace(-1, 1, 41)
t_force_exact = np.array([exact(lambda x, f=f: -f * x)[2][:2] for f in f_line])
f_dots = np.linspace(-1, 1, 9)
t_force_mc = []
for f in f_dots:
    pi_new = pi * np.exp(f * centers); pi_new /= pi_new.sum()
    t_force_mc.append(spectrum(reweight(T, pi, pi_new), tau)[1])
t_force_mc = np.array(t_force_mc)
print("force:                 ", f_dots)
print("exact t_1:             ", np.round(np.interp(f_dots, f_line, t_force_exact[:, 0]), 1))
print("maximum caliber t_1:   ", np.round(t_force_mc[:, 0], 1))
print("exact t_2:             ", np.round(np.interp(f_dots, f_line, t_force_exact[:, 1]), 1))
print("maximum caliber t_2:   ", np.round(t_force_mc[:, 1], 1))

bump = lambda x: np.exp(-(x - tops[1])**2 / (2 * 0.25**2))      # raises the right barrier by 1 k_BT, leaves the wells alone
xb, pb, tb, _, _ = exact(bump)
pi_bump = pi * np.exp(-bump(centers)); pi_bump /= pi_bump.sum()
pi3_bump = np.array([pb[well(xb) == k].sum() for k in range(3)])
print(f"\nright barrier raised by 1 k_BT: exact t_1 = {tb[0]:.1f}")
print(f"maximum caliber with 28 states: {spectrum(reweight(T, pi, pi_bump), tau)[1][0]:.1f}   without the change: {t_msm[0]:.1f}")
print(f"maximum caliber with 3 states:  {spectrum(reweight(T3, pi3, pi3_bump), tau)[1][0]:.1f}   without the change: {t3[0]:.1f}")
```

```{code-cell} python
:tags: [hide-input]
# fig: mc_tilt
# Relaxation times of the three-well model under a constant force: exact against the maximum-caliber prediction
fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.9))
for f, col, name in ((-1.0, ORANGE, "$f = -1$"), (0.0, "k", "$f = 0$"), (1.0, TEAL, "$f = 1$")):
    ax[0].plot(xg, U(xg) - f * xg, color=col, lw=1.6)
ax[0].text(1.97, -4.4, "$f = 1$", color=TEAL, fontsize=11, ha="center")
ax[0].text(-1.97, -5.0, "$f = -1$", color=ORANGE, fontsize=11, ha="center")
ax[0].text(-0.33, -3.6, "$f = 0$", fontsize=11, ha="left")
ax[0].set(xlabel="$x$", ylabel="$U(x) - fx$", xlim=(-3.0, 3.0), ylim=(-5.5, 6))

for k, col in ((0, TEAL), (1, PURPLE)):
    ax[1].plot(f_line, t_force_exact[:, k], color=col, lw=1.6)
    ax[1].plot(f_dots, t_force_mc[:, k], "o", color=col, ms=6)
    ax[1].axhline(t_msm[k], color=col, lw=0.9, ls="--")
ax[1].text(-0.98, 22.6, "model without the force (dashed)", fontsize=11, ha="left")
ax[1].text(-0.3, 16.3, "$t_1$: exact (line),\nmaximum caliber (dots)", color=TEAL, fontsize=11, ha="left")
ax[1].text(-0.2, 5.3, "$t_2$", color=PURPLE, fontsize=11, ha="left")
ax[1].set(xlabel="force $f$", ylabel="relaxation time", ylim=(0, 25))
fig.tight_layout()
plt.show()
```

Fig. Left: the three-well potential without a force and with the forces $f = \pm1$. Right: the two relaxation times against the force, exactly (lines) and from the Markov state model at $f = 0$ after reweighting by maximum caliber (dots). The dashed lines are the relaxation times of the model before reweighting.

- **One simulation predicts the kinetics at every force.** The dots follow the lines within the error that the model has at $f = 0$.
- **A strong force of either sign speeds up the relaxation.** A tilt makes one outer well deep and the other shallow, and the shallow one empties fast.
- **The tilt is a favorable case.** A barrier top lies midway between two wells, so its energy changes by the mean of theirs. This is what the square-root rule assumes.
- **A change on a barrier top is the unfavorable case.** Raising the right barrier by $1\,k_BT$ slows the exact relaxation from 20.5 to 34.5. Maximum caliber predicts 22.3 with 28 states, because at this lag time most crossings pass the barrier region within one step. With three states it predicts no slowing at all, because the populations of the wells have not changed.

Populations do not determine barriers. Maximum caliber gives the least biased guess, and it is right to the extent that nothing else is going on. When a measurement disagrees with the guess, the difference is information about the transition state. Protein folding experiments use this: the ratio of the change in the activation free energy to the change in the folding free energy on mutation, the $\Phi$ value, is $\tfrac12$ by the square-root rule, and measured values between 0 and 1 show which parts of the protein are already folded at the barrier top.

### Summary

```{list-table}
:header-rows: 1
:widths: 22 38 40

* - Idea
  - Equation
  - Meaning
* - Markov state model
  - $T_{ij}(\tau) = c_{ij}/\sum_kc_{kj}$
  - a master equation estimated from counts of transitions between states at a lag time $\tau$
* - Implied time scales
  - $t_k = -\tau/\ln\mu_k(\tau)$
  - relaxation times from the eigenvalues; independent of $\tau$ if the model is Markovian
* - Stationary distribution
  - $\sum_jT_{ij}\pi_j = \pi_i$
  - equilibrium populations from short trajectories that are not at equilibrium
* - Variational principle
  - $\langle f(x_t)f(x_{t+\tau})\rangle/\langle f^2\rangle \le e^{-\tau/t_1}$
  - a poor choice of states makes the model too fast; longer time scales mean better states
* - Committor
  - $q_i = \sum_jT_{ji}\,q_j$
  - probability to reach the product first; $q = \tfrac12$ marks the transition states
* - Maximum caliber
  - $P[\Gamma] = Q[\Gamma]\,e^{-\sum_a\gamma_aA_a[\Gamma]}/Z_d$
  - maximum entropy over paths; the least biased dynamics with given averages
* - Square-root rule
  - $k_{i\to j} = \alpha\sqrt{\pi_j/\pi_i}$
  - least biased rate constants from populations; half of a free energy change goes to each barrier
```

Further reading: J.-H. Prinz and coworkers, J. Chem. Phys. **134**, 174105 (2011); J. D. Chodera and F. Noé, Curr. Opin. Struct. Biol. **25**, 135 (2014); B. E. Husic and V. S. Pande, J. Am. Chem. Soc. **140**, 2386 (2018); G. R. Bowman, V. S. Pande and F. Noé (eds.), *An Introduction to Markov State Models and Their Application to Long Timescale Molecular Simulation* (Springer, 2014); C. Schütte, A. Fischer, W. Huisinga and P. Deuflhard, J. Comput. Phys. **151**, 146 (1999); F. Noé and coworkers, Proc. Natl. Acad. Sci. USA **106**, 19011 (2009); F. Noé and F. Nüske, Multiscale Model. Simul. **11**, 635 (2013); G. Pérez-Hernández and coworkers, J. Chem. Phys. **139**, 015102 (2013); A. Mardt, L. Pasquali, H. Wu and F. Noé, Nat. Commun. **9**, 5 (2018); W. E and E. Vanden-Eijnden, Annu. Rev. Phys. Chem. **61**, 391 (2010); E. T. Jaynes, Annu. Rev. Phys. Chem. **31**, 579 (1980); S. Pressé, K. Ghosh, J. Lee and K. A. Dill, Rev. Mod. Phys. **85**, 1115 (2013); P. D. Dixit, A. Jain, G. Stock and K. A. Dill, J. Chem. Theory Comput. **11**, 5464 (2015); H. Wan, G. Zhou and V. A. Voelz, J. Chem. Theory Comput. **12**, 5768 (2016); P. D. Dixit and coworkers, J. Chem. Phys. **148**, 010901 (2018); H. Touchette, Phys. Rep. **478**, 1 (2009); J. P. Garrahan and coworkers, Phys. Rev. Lett. **98**, 195702 (2007); A. R. Fersht, A. Matouschek and L. Serrano, J. Mol. Biol. **224**, 771 (1992).

The Markov state model needs samples from every state, and a simulation gets them only by waiting. [Appendix B8](08_normalizing_flows.md) removes the wait for the equilibrium distribution: a neural network learns an invertible map from a simple distribution to the Boltzmann distribution and draws independent samples from it.

### Problems

Problems 1 to 5 come with worked solutions. Problems 6 to 8 are for class and homework, without solutions.

#### Problem 1: A transition matrix from counts

Trajectories of a molecule with three states give the following counts at a lag time of 1 ns. The column is the state at the start and the row is the state 1 ns later.

$$
\mathbf c = \begin{pmatrix} 900 & 40 & 0 \\ 100 & 920 & 30 \\ 0 & 40 & 270 \end{pmatrix}
$$

(a) Find the transition matrix. (b) Find the stationary populations. (c) Compare them with the fraction of frames in each state. Why do the two differ?

:::{admonition} **Solution**
:class: dropdown solution

**(a)** The columns sum to 1000, 1000 and 300. Dividing each column by its sum:

$$
\mathbf T = \begin{pmatrix} 0.90 & 0.04 & 0 \\ 0.10 & 0.92 & 0.10 \\ 0 & 0.04 & 0.90 \end{pmatrix}
$$

**(b)** States 1 and 3 are connected only through state 2, so the stationary flows balance pair by pair:

$$
0.10\,\pi_1 = 0.04\,\pi_2 \qquad\qquad 0.04\,\pi_2 = 0.10\,\pi_3
$$

So $\pi_2 = 2.5\,\pi_1$ and $\pi_3 = \pi_1$, and with the sum equal to one

$$
\pi = \frac{(1,\ 2.5,\ 1)}{4.5} = (0.22,\ 0.56,\ 0.22)
$$

**(c)** The fractions of frames are $(1000, 1000, 300)/2300 = (0.43, 0.43, 0.13)$. They depend on where the trajectories were started: here too many in state 1 and too few in state 3. The transition matrix is conditioned on the starting state of each step, so the starting points drop out. Its stationary vector is the equilibrium distribution, which the data never reached.
:::

#### Problem 2: How much data?

A protein folds with the rate constant $k_f = 0.1\ \mu\text{s}^{-1}$. A simulation campaign starts 100 trajectories of 100 ns each from the unfolded state.

(a) How many folding events are expected? What is the probability to see none?
(b) How much total simulation time gives the folding rate constant to 10%?
(c) Why can a Markov state model do with less?

:::{admonition} **Solution**
:class: dropdown solution

**(a)** The total time in the unfolded state is at most $100 \times 0.1\ \mu\text{s} = 10\ \mu\text{s}$, so the expected number of events is

$$
\bar n = k_f \times 10\ \mu\text{s} = 1
$$

Rare events at a constant rate are Poisson distributed, so the probability of no event is $e^{-1} = 0.37$.

**(b)** A count of $n$ events has the relative error $1/\sqrt n$. An error of 10% needs $n = 100$ events, which is $1000\ \mu\text{s} = 1$ ms of simulation in the unfolded state.

**(c)** A direct count needs trajectories that go all the way. A Markov state model needs each step between neighboring states to be seen often, and it multiplies the steps. If folding passes through intermediates, with every step much faster than the whole, short trajectories started in the intermediates sample each step many times. Starting new trajectories from states with few counts is called adaptive sampling. A single high barrier with nothing in between is not helped by any division into states: its one step is as rare as the whole.
:::

#### Problem 3: The price of a misplaced boundary

A system has two wells with equal populations and the slow function $\psi_1 = +1$ in the left well and $-1$ in the right one. Motion inside a well is fast. A two-state model puts its boundary inside the right well, so that its first state holds the left well and a fraction $\epsilon$ of the population of the right well.

(a) Use the variational principle to find the second eigenvalue of the model at a lag time that is long compared with the motion inside a well.
(b) Find the implied time scale for $\epsilon = 0.1$ and $t_1 = 20$ at the lag times 1 and 10.
(c) How does the error decay with the lag time?

:::{admonition} **Solution**
:class: dropdown solution

**(a)** Let $\chi$ be 1 in the first state and 0 in the second, and $f = \chi - \langle\chi\rangle$ with $\langle\chi\rangle = \tfrac12(1 + \epsilon)$. Then

$$
\langle f^2\rangle = \langle\chi\rangle\big(1 - \langle\chi\rangle\big) = \tfrac14(1 + \epsilon)(1 - \epsilon)
\qquad
a_1 = \langle f\,\psi_1\rangle = \tfrac12(1 - \epsilon)
$$

After a lag time that is long compared with the motion inside a well, only the slow component of $f$ is left, and the expansion of the variational principle gives

$$
\hat\mu_1 = \frac{\langle f(x_t)f(x_{t+\tau})\rangle}{\langle f^2\rangle} = \frac{a_1^2\,\mu_1}{\langle f^2\rangle} = \frac{1 - \epsilon}{1 + \epsilon}\,e^{-\tau/t_1}
$$

**(b)** The implied time scale is

$$
\hat t_1 = -\frac{\tau}{\ln\hat\mu_1} = \frac{\tau}{\tau/t_1 + \ln\frac{1 + \epsilon}{1 - \epsilon}}
$$

With $\ln(1.1/0.9) = 0.20$: $\hat t_1 = 1/(0.05 + 0.20) = 4.0$ at $\tau = 1$ and $\hat t_1 = 10/(0.50 + 0.20) = 14.3$ at $\tau = 10$, against the exact value 20.

**(c)** For long lag times $\hat t_1 \approx t_1\big[1 - (t_1/\tau)\ln\frac{1+\epsilon}{1-\epsilon}\big]$. The error decays as $1/\tau$, not exponentially. A boundary that cuts off a tenth of a well costs 80% of the time scale at a short lag time, and a lag time comparable to $t_1$ itself is needed to repair it. Moving the boundary to the barrier top repairs it at once. The lowest curve of the figure in the section on the lag time shows the same slow approach.
:::

#### Problem 4: The committor of a chain

A reaction passes through two intermediates, A ⇌ 1 ⇌ 2 ⇌ B. In one lag time, state 1 goes to A with the probability 0.02 and to state 2 with 0.01. State 2 goes to state 1 with 0.03 and to B with 0.01.

(a) Find the committors of the two intermediates. (b) Where is the transition state?

:::{admonition} **Solution**
:class: dropdown solution

**(a)** The committor equations with $q_{\rm A} = 0$ and $q_{\rm B} = 1$ are

$$
q_1 = 0.97\,q_1 + 0.01\,q_2
\qquad\qquad
q_2 = 0.96\,q_2 + 0.03\,q_1 + 0.01
$$

The first gives $q_2 = 3\,q_1$. In the second, $0.04 \times 3\,q_1 = 0.03\,q_1 + 0.01$, so

$$
q_1 = \tfrac19 = 0.11 \qquad\qquad q_2 = \tfrac13 = 0.33
$$

**(b)** Both intermediates are on the reactant side, $q < \tfrac12$. Even from state 2, the last one before the product, two out of three trajectories return to A. The committor jumps from 0.33 to 1 in the last step, so the transition state lies between state 2 and B. The states of the model do not resolve it: a state with $q = \tfrac12$ would need a finer division there.
:::

#### Problem 5: A mutation and the square-root rule

A protein folds through an intermediate, U ⇌ I ⇌ N, with $k_{\rm I\to N} = 2.0\ \text{ms}^{-1}$ and $k_{\rm N\to I} = 0.10\ \text{ms}^{-1}$. A mutation raises the free energy of the native state N by $1.4\,k_BT$ and leaves U and I unchanged.

(a) Predict the two rate constants of the mutant by maximum caliber. (b) Check the equilibrium constant. (c) What is the $\Phi$ value, and what would a measured $\Phi = 1$ mean?

:::{admonition} **Solution**
:class: dropdown solution

**(a)** With $\delta F_{\rm N} = 1.4\,k_BT$ and $\delta F_{\rm I} = 0$, the rule $k' = k\,e^{-\beta(\delta F_j - \delta F_i)/2}$ gives

$$
k'_{\rm I\to N} = 2.0\,e^{-0.7} = 0.99\ \text{ms}^{-1}
\qquad
k'_{\rm N\to I} = 0.10\,e^{+0.7} = 0.20\ \text{ms}^{-1}
$$

The rate constants between U and I do not change.

**(b)** The equilibrium constant between I and N falls from $2.0/0.10 = 20$ to $0.99/0.20 = 4.9$. The ratio is $e^{-1.4} = 0.25$, as it has to be.

**(c)** The activation free energy of folding rises by $0.7\,k_BT$ and the folding free energy by $1.4\,k_BT$, so $\Phi = \tfrac12$. Maximum caliber gives this value for every mutation, because it knows the populations and nothing about the barrier. A measured $\Phi = 1$ means that the folding rate takes the whole change and the unfolding rate none. The mutated residue then has its native contacts already at the barrier top. A measured $\Phi = 0$ means that it is still unfolded there.
:::

#### Problem 6: States and lag time

Use the widget of this lecture.

(a) At the lag time 0.1, record the slowest relaxation time for 2 to 12 states. Explain the pattern with the positions of the state boundaries and the barrier tops at $x = \pm1$.
(b) For 2 states and for 3 states, find the lag time at which the estimate comes within 10% of the exact value, if there is one.
(c) Draw new trajectories several times at the longest lag time with 20 states. How large is the scatter, and why does it grow with the lag time?
(d) A colleague proposes to pick the number of states that gives the longest time scale at a fixed lag time. Give one argument for and one against.

#### Problem 7: A Markov state model in two dimensions

Take the particle in the channel of [Appendix B6](06_coarse_graining.md), with $u(x, y) = (x^2 - 1)^2 + \tfrac12k(x)\,y^2$.

(a) Run 500 short trajectories of overdamped Langevin dynamics from random starting points at $k_BT = 0.3$.
(b) Divide the plane into 50 states with the $k$-means algorithm and build a Markov state model. Plot the slowest implied time scale against the lag time and choose a lag time.
(c) Compare the stationary populations of the two wells with the exact ones from the potential of mean force of Appendix B6.
(d) Compute the committor between the wells and plot it over the plane. Is the line $q = \tfrac12$ at $x = 0$? Compare with the maximum of the potential of mean force.
(e) Repeat (b) with states that are intervals of $y$ only. What do the implied time scales show?

#### Problem 8: Counting jumps

A system with two states jumps from A to B with the probability $a$ per step and from B to A with the probability $b$.

(a) Write the tilted matrix for the number of jumps and find its largest eigenvalue $\rho(\gamma)$.
(b) From $-\partial\ln\rho/\partial\gamma$ at $\gamma = 0$, find the mean number of jumps per step. Check it against the stationary flows.
(c) For $a = b$, show that the number of jumps in $N$ steps is binomial, and find the rate function for the fraction of steps with a jump. Compare with the rate function of [Lecture 1.3](../1_stats/RandomWalk.md).
(d) For $a = 0.1$ and $b = 0.4$, find numerically the multiplier $\gamma$ that halves the mean number of jumps, and the transition matrix of the least biased process. Are its populations those of the reference process?
