---
kernelspec:
  name: python3
  display_name: Python 3
---

# Master Equations and Chemical Kinetics

[Slides for this lecture](https://dpotoyan.github.io/Statmech4ChemBio/slides/6_kinetics/05_master_equations.html)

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

- The rate constants of Lecture 6.4 connect states into a network. The probabilities of the states obey the **master equation**, a balance of gain and loss: $\dot{P}_i = \sum_j[k_{j\to i}P_j - k_{i\to j}P_i]$.
- At equilibrium every link is balanced on its own. This **detailed balance** fixes the ratio of each pair of rates by a free-energy difference, and it forces the product of the rates around any cycle to be the same in both directions.
- A cell breaks this rule on purpose. A cycle coupled to ATP hydrolysis has rate products that differ by $e^{\Delta\mu/k_BT}$. It carries a **current** and dissipates free energy. Motors, pumps and **kinetic proofreading** work this way.
- When the state is a number of molecules, the same equation is the **chemical master equation**. Synthesis and degradation give a Poisson distribution, with relative fluctuations $1/\sqrt{\bar n}$. Rate equations are its law of large numbers.
- The **Gillespie algorithm** draws exact trajectories: wait an exponential time set by the total rate, then pick a reaction in proportion to its rate.
- Proteins are made in **bursts**, one burst for each short-lived mRNA. This makes the noise of gene expression larger than Poisson by the factor $1 + b$, with $b$ the mean burst size.

:::

### Molecules come in whole numbers

A chemical rate equation such as $dn/dt = k - g\,n$ treats the amount $n$ as a smooth quantity. In a test tube with $10^{18}$ molecules this is safe. A bacterium has a volume of about one femtoliter, where a concentration of 1 nM is less than one molecule. Many of its mRNAs and regulatory proteins are present in a few copies to a few hundred copies. Each of these molecules is made and destroyed in single random events, the barrier crossings of [Lecture 6.4](04_rates.md).

The figure simulates the simplest case. A molecule is made at a constant rate $k$, and each copy is degraded with the rate constant $g$, so that the rate equation predicts the amount $\bar n = k/g$ at long times.

```{code-cell} python
:tags: [hide-input]
from numba import njit
from scipy import linalg, stats

@njit
def birth_death(k, g, n0, t_max, seed):
    """Synthesis at the rate k, degradation at the rate g per molecule. Jump times and copy numbers."""
    np.random.seed(seed)
    t, n = 0.0, n0
    ts, ns = [0.0], [n0]
    while t < t_max:
        a0 = k + g * n                                  # total rate of leaving the present state
        t += -np.log(1.0 - np.random.random()) / a0     # exponential waiting time
        if np.random.random() * a0 < k:                 # which event: in proportion to its rate
            n += 1
        else:
            n -= 1
        ts.append(t); ns.append(n)
    return np.array(ts), np.array(ns)

def time_average(ts, ns, t0=5.0):
    """Mean and variance of a piecewise-constant trajectory, weighted by the time spent in each state."""
    keep = ts[:-1] >= t0
    w, x = np.diff(ts)[keep], ns[:-1][keep]
    mean = np.sum(w * x) / w.sum()
    return mean, np.sum(w * (x - mean)**2) / w.sum()

for nbar in (10, 1000):
    mean, var = time_average(*birth_death(float(nbar), 1.0, 0, 400.0, 3))
    print(f"k/g = {nbar:4d}: mean {mean:6.1f}, standard deviation {np.sqrt(var):5.1f}"
          f" ({100 * np.sqrt(var) / mean:.0f}% of the mean)")
```

```{code-cell} python
:tags: [hide-input]
# fig: me_counts
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"wspace": 0.3})
t = np.linspace(0, 8, 300)
for ax, nbar, seed in zip(axes, (10, 1000), (5, 6)):
    ts, ns = birth_death(float(nbar), 1.0, 0, 8.0, seed)
    ax.step(ts, ns, where="post", color=TEAL, lw=1.3)
    ax.plot(t, nbar * (1 - np.exp(-t)), color=CARDINAL, lw=2.0)
    ax.set_xlim(0, 8); ax.set_ylim(0, 1.9 * nbar if nbar == 10 else 1.25 * nbar)
    ax.set_xlabel("time $g\\,t$"); ax.set_ylabel("copy number $n$")
axes[0].set_yticks([0, 5, 10, 15])
axes[0].text(4.6, 2.2, "rate equation", color=CARDINAL)
axes[0].text(0.3, 17, r"$k/g = 10$", color=GRAY)
axes[1].text(4.6, 700, "rate equation", color=CARDINAL)
axes[1].text(0.3, 1130, r"$k/g = 1000$", color=GRAY)
plt.show()
```

Fig. The number of copies of a molecule that is made at the rate $k$ and degraded at the rate $g$ per copy, starting from none. Teal: one simulated history. Red: the solution of the rate equation, $n(t) = (k/g)(1 - e^{-gt})$. Left: $k/g = 10$. Right: $k/g = 1000$.

- **With ten copies the rate equation describes no single cell.** After the rise the number wanders between 6 and 17, and the fluctuations are a third of the mean.
- **With a thousand copies the history follows the rate equation** to within a few percent.
- **The rate equation is right about the average in both panels.** What it leaves out is the spread.

Three questions organize the lecture.

- What equation replaces the rate equation when the state is discrete, whether it is a number of molecules or a conformation of one molecule?
- What does equilibrium demand of the rate constants, and what can a system do when a supply of free energy breaks that demand?
- How large is the noise, and how are such histories simulated?

### The master equation

A **state** can be a conformation of one molecule, such as the wells of Lecture 6.4, a chemical state of an enzyme, or the number of molecules in a cell. Number the states by $i$. The system jumps from state $i$ to state $j$ with the **rate constant** $k_{i\to j}$, the probability of that jump per unit time. A rate constant in this sense exists when the system stays in a state long enough to forget how it arrived, which is the separation of time scales of Lecture 6.4. The jumps then form a Markov process, the continuous-time version of the Markov chain of [Lecture 4.3](../4_ising/02_MCMC.md).

Let $P_i(t)$ be the probability of state $i$, or the fraction of a large number of independent copies found in state $i$.

:::{important} **The master equation**

$$
\frac{dP_i}{dt} = \sum_{j\ne i}\big[\,k_{j\to i}\,P_j - k_{i\to j}\,P_i\,\big]
$$

- $k_{j\to i}P_j$: the **gain** of state $i$, the flow of probability from state $j$ into it.
- $k_{i\to j}P_i$: the **loss** of state $i$ to state $j$. Every loss of one state is the gain of another, so $\sum_iP_i = 1$ at all times.
- In matrix form $d\mathbf{P}/dt = \mathbf{L}\mathbf{P}$, with the **rate matrix** $L_{ij} = k_{j\to i}$ for $i\ne j$ and $L_{ii} = -\sum_jk_{i\to j}$. Its columns sum to zero.
- The solution is $\mathbf{P}(t) = e^{\mathbf{L}t}\,\mathbf{P}(0)$, a sum of decaying exponentials. One eigenvalue is zero and belongs to the stationary state. The others are the relaxation rates.

:::

This is the equation of [Lecture 6.2](02_fokker_planck.md), where the states were the points of a grid and the jumps went to the nearest neighbors. Everything said there about relaxation modes holds here. The new freedom is the shape of the network: any state can be linked to any other.

:::{tip} **Going further: from jump probabilities to the master equation**
:class: dropdown

**Step 1: a rate constant is a probability per unit time.** A system in state $i$ jumps to state $j$ during a short time $dt$ with the probability $k_{i\to j}\,dt$. The probability of any jump is $k_i\,dt$, with the total rate of leaving

$$
k_i = \sum_{j\ne i}k_{i\to j}
$$

**Step 2: the time spent in a state is exponential.** Let $S(t)$ be the probability that the system has not left state $i$ a time $t$ after it entered. Surviving to $t + dt$ means surviving to $t$ and then not jumping:

$$
S(t + dt) = S(t)\,(1 - k_i\,dt) \quad\Longrightarrow\quad S(t) = e^{-k_it}
$$

The mean time spent in the state is $1/k_i$.

**Step 3: the destination is chosen in proportion to the rates.** When the jump comes, it goes to state $j$ with the probability

$$
\frac{k_{i\to j}\,dt}{k_i\,dt} = \frac{k_{i\to j}}{k_i}
$$

**Step 4: balance the probability over one time step.** The system is in state $i$ at $t + dt$ if it was there and did not leave, or if it was elsewhere and jumped in:

$$
P_i(t + dt) = P_i(t)\,(1 - k_i\,dt) + \sum_{j\ne i}P_j(t)\,k_{j\to i}\,dt
$$

Subtracting $P_i(t)$ and dividing by $dt$ gives the master equation.

- Steps 2 and 3 are all that is needed to simulate one history. They return as the Gillespie algorithm.
- Step 4 is the Markov chain of Lecture 4.3 with the transition probabilities $T_{ij} = \delta_{ij} + L_{ij}\,dt$.
:::

The figure solves a network of three states in a row, a protein with an unfolded state U, an intermediate I and a native state N.

```{code-cell} python
:tags: [hide-input]
def rate_matrix(rates, n):
    """Rate matrix L from a dictionary {(i, j): rate constant of the jump i -> j}."""
    L = np.zeros((n, n))
    for (i, j), k in rates.items():
        L[j, i] += k                      # gain of j
        L[i, i] -= k                      # loss of i
    return L

def stationary(L):
    """The stationary probabilities: the eigenvector of L with the eigenvalue zero."""
    p = linalg.null_space(L)[:, 0]
    return p / p.sum()

@njit
def pick(a):
    """An index r chosen with the probability a[r] / sum(a)."""
    u, r = np.random.random() * a.sum(), 0
    while u >= a[r] and r < a.size - 1:
        u -= a[r]; r += 1
    return r

@njit
def jump_history(K, i0, t_max, seed):
    """One molecule on a network. K[i, j] is the rate constant of the jump i -> j."""
    np.random.seed(seed)
    t, i = 0.0, i0
    ts, states = [0.0], [i0]
    while True:
        t += -np.log(1.0 - np.random.random()) / K[i].sum()
        if t > t_max:
            break
        i = pick(K[i])
        ts.append(t); states.append(i)
    ts.append(t_max); states.append(i)
    return np.array(ts), np.array(states)

@njit
def occupancy(K, i0, t_grid, n_mol, seed):
    """The fraction of n_mol independent molecules found in each state at the times t_grid."""
    np.random.seed(seed)
    counts = np.zeros((K.shape[0], t_grid.size))
    for _ in range(n_mol):
        t, i, q = 0.0, i0, 0
        while q < t_grid.size:
            t += -np.log(1.0 - np.random.random()) / K[i].sum()     # the molecule stays in i until t
            while q < t_grid.size and t_grid[q] < t:
                counts[i, q] += 1; q += 1
            i = pick(K[i])
    return counts / n_mol

# U <-> I <-> N, rate constants in 1/ms
fold = {(0, 1): 1.0, (1, 0): 0.5, (1, 2): 0.3, (2, 1): 0.03}
L_fold = rate_matrix(fold, 3)
K_fold = L_fold.T - np.diag(np.diag(L_fold))                # K[i, j] = rate constant of i -> j
rates_fold = np.sort(-np.linalg.eigvals(L_fold).real)
print("relaxation rates (1/ms):", " ".join(f"{r:.3f}" for r in rates_fold[1:]))
print("stationary probabilities of U, I, N:", " ".join(f"{p:.3f}" for p in stationary(L_fold)))
```

```{code-cell} python
:tags: [hide-input]
# fig: me_network
fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"wspace": 0.3})
ts, ss = jump_history(K_fold, 0, 60.0, 4)
ax.step(ts, ss, where="post", color=TEAL, lw=1.6)
ax.set_yticks([0, 1, 2]); ax.set_yticklabels(["U", "I", "N"])
ax.set_xlim(0, 60); ax.set_ylim(-0.3, 2.4)
ax.set_xlabel("time (ms)"); ax.set_ylabel("state of one molecule")

t = np.linspace(0, 25, 251)
P_t = np.array([linalg.expm(L_fold * ti) @ np.array([1.0, 0, 0]) for ti in t])
t_pts = np.linspace(0.5, 24.5, 17)
occ = occupancy(K_fold, 0, t_pts, 2000, 1)
for i, (name, c) in enumerate(zip("UIN", (GRAY, ORANGE, TEAL))):
    bx.plot(t, P_t[:, i], color=c)
    bx.plot(t_pts, occ[i], "o", color=c, ms=4.5, mfc="white", mew=1.4)
bx.text(1.6, 0.86, "U", color=GRAY); bx.text(8.6, 0.25, "I", color=ORANGE); bx.text(19, 0.72, "N", color=TEAL)
bx.set_xlim(0, 25); bx.set_ylim(0, 1.02)
bx.set_xlabel("time (ms)"); bx.set_ylabel("probability $P_i(t)$")
plt.show()
```

Fig. A protein with three states in a row, U $\rightleftharpoons$ I $\rightleftharpoons$ N, started in U. Left: the history of one molecule. Right: the probabilities of the three states. Lines are $e^{\mathbf{L}t}\mathbf{P}(0)$, points are the fractions of 2000 simulated molecules.

- **One molecule jumps, the ensemble relaxes smoothly.** The master equation is about the right panel. The left panel is one sample of it.
- **The intermediate rises and then decays.** No single exponential does this. Two relaxation rates are at work, 1.6 and 0.21 per millisecond.
- **The molecule keeps jumping after the probabilities have stopped changing.** A stationary state is a balance of flows.

:::{note} **Example: a lifetime and a yield**

An excited dye molecule returns to the ground state by emitting a photon, with the rate constant $k_r = 2.0\times10^{8}\ \text{s}^{-1}$, or without one, with $k_{nr} = 0.5\times10^{8}\ \text{s}^{-1}$. Find the lifetime of the excited state and the fraction of excitations that produce a photon.

**Solution.** The excited state has two exits. The total rate of leaving sets the lifetime:

$$
\tau = \frac{1}{k_r + k_{nr}} = \frac{1}{2.5\times10^{8}\ \text{s}^{-1}} = 4.0\ \text{ns}
$$

The exit is chosen in proportion to the rate constants:

$$
\Phi = \frac{k_r}{k_r + k_{nr}} = \frac{2.0}{2.5} = 0.80
$$

Adding a quencher adds a third exit. It shortens the lifetime and lowers the yield by the same factor, which is how quenching is measured. The lifetime is shorter than either $1/k_r$ or $1/k_{nr}$: exits add as rates, not as times.
:::

### Detailed balance

At equilibrium the probabilities are known without any kinetics. A state is a basin that holds many microstates, with its own partition function $Z_i$ and free energy $G_i = -k_BT\ln Z_i$, and $P_i^{\rm eq} \propto e^{-\beta G_i}$. For the master equation to be stationary it is enough that the flows into each state add up to the flows out. Equilibrium asks for more. A movie of a system at equilibrium looks the same run backward, so the jump $i \to j$ must be seen as often as the jump $j \to i$. Lecture 6.4 met this as the path up a barrier that is the path down, reversed.

:::{important} **Detailed balance**

$$
k_{i\to j}\,P_i^{\rm eq} = k_{j\to i}\,P_j^{\rm eq}
\qquad\Longrightarrow\qquad
\frac{k_{i\to j}}{k_{j\to i}} = e^{-\beta(G_j - G_i)}
$$

- Thermodynamics fixes the **ratio** of the two rate constants of a link. Their size is set by the barrier between the states.
- **Cycle condition.** Around any closed loop of states, the product of the rate constants in one direction equals the product in the other direction.
- No link carries a net flow, so no loop carries a current.

:::

:::{tip} **Going further: the cycle condition**
:class: dropdown

**Step 1: multiply the ratios around a loop.** For three states joined in a triangle,

$$
\frac{k_{1\to2}}{k_{2\to1}}\cdot\frac{k_{2\to3}}{k_{3\to2}}\cdot\frac{k_{3\to1}}{k_{1\to3}}
= e^{-\beta[(G_2 - G_1) + (G_3 - G_2) + (G_1 - G_3)]} = 1
$$

The free energy is a function of state, so its changes around a closed loop add to zero.

**Step 2: the condition is also sufficient.** Suppose the products agree for every loop. Fix $G_1 = 0$ and define the free energy of any other state by a path of links that leads to it:

$$
G_n = -k_BT\sum_{\text{links } i\to j \text{ of the path}}\ln\frac{k_{i\to j}}{k_{j\to i}}
$$

Two paths to the same state form a loop, so they give the same $G_n$. The distribution $P_n \propto e^{-\beta G_n}$ then balances every link and is stationary.

**Step 3: count the conditions.** A connected network with $N$ states and $M$ links has $M - N + 1$ independent loops:

$$
\text{free ratios} = M - (M - N + 1) = N - 1
$$

These are the $N - 1$ free-energy differences.

- A chain or a tree has no loops, and any choice of rate constants obeys detailed balance.
- Chemists know the cycle condition as the thermodynamic box, and as Wegscheider's condition for reaction networks.
:::

:::{note} **Example: the fourth constant of a thermodynamic box**

A receptor switches between an inactive form R and an active form R*. Without ligand the active form is rare, $[\text{R*}]/[\text{R}] = 0.01$. A ligand binds R with the dissociation constant 10 μM and R* with 0.1 μM. What is the ratio of active to inactive receptors when the ligand is bound?

**Solution.** The four states R, R*, RL and R*L form a loop. Detailed balance on its four links gives four equilibrium ratios, and the cycle condition leaves three of them free. Going around the loop,

$$
\frac{[\text{R*L}]}{[\text{RL}]} = \frac{[\text{R*}]}{[\text{R}]}\times\frac{K_d}{K_d^*} = 0.01\times\frac{10\ \mu\text{M}}{0.1\ \mu\text{M}} = 1
$$

The ligand binds the active form a hundred times more tightly, so binding raises the active fraction a hundredfold. This is the linkage of the allosteric model of [Lecture 3.5](../3_ensembles/binding.md), read as a statement about rate constants. If a measured set of rate constants violates the box, an energy source is hidden in the cycle.
:::

### Driven cycles

A cell does not sit at equilibrium, and it breaks the cycle condition on purpose. Take an enzyme with three states in a loop. In one step it binds ATP from the solution, and in the other steps it releases ADP and phosphate. The rate constant of a binding step is proportional to the concentration of what binds, which is the kinetic form of $\mu = \mu^\circ + k_BT\ln c$. Metabolism holds the three concentrations far from their equilibrium ratio, so one turn of the loop takes the free energy

$$
\Delta\mu = \mu_{\rm ATP} - \mu_{\rm ADP} - \mu_{\rm P_i}
$$

from the solution. In a cell $\Delta\mu$ is about $20\,k_BT$, or 50 kJ/mol.

:::{important} **A driven cycle**

$$
\frac{k_{1\to2}\,k_{2\to3}\,k_{3\to1}}{k_{2\to1}\,k_{3\to2}\,k_{1\to3}} = e^{\Delta\mu/k_BT}
$$

- $\Delta\mu$: the free energy that the surroundings give up in one forward turn. If the turn also does the work $fd$ against a load $f$, replace $\Delta\mu$ by $\Delta\mu - fd$.
- The stationary state carries a **current** $J$, the net number of turns per unit time. It has the sign of $\Delta\mu$.
- Each turn dissipates $\Delta\mu$ as heat. The **entropy production** is $J\,\Delta\mu/T$ per unit time, and it is never negative.
- $\Delta\mu = 0$ gives back the cycle condition and $J = 0$.

:::

:::{tip} **Going further: the current of a three-state cycle**
:class: dropdown

**Step 1: each link balances against its own reservoir.** A jump that takes a molecule of chemical potential $\mu$ out of the solution has the rate ratio

$$
\frac{k_{i\to j}}{k_{j\to i}} = e^{-\beta(G_j - G_i - \mu)}
$$

Multiplying the ratios around the loop cancels the $G_i$ and leaves the chemical potentials, which gives the box above.

**Step 2: in the stationary state every link carries the same current.** Probability cannot pile up in a state:

$$
J = k_{1\to2}P_1 - k_{2\to1}P_2 = k_{2\to3}P_2 - k_{3\to2}P_3 = k_{3\to1}P_3 - k_{1\to3}P_1
$$

**Step 3: solve the three linear equations** together with $P_1 + P_2 + P_3 = 1$. The stationary probabilities are $P_i = w_i/\Sigma$ with $\Sigma = w_1 + w_2 + w_3$ and

$$
\begin{aligned}
w_1 &= k_{2\to1}k_{3\to1} + k_{2\to3}k_{3\to1} + k_{3\to2}k_{2\to1} \\
w_2 &= k_{1\to2}k_{3\to2} + k_{3\to1}k_{1\to2} + k_{1\to3}k_{3\to2} \\
w_3 &= k_{1\to3}k_{2\to3} + k_{1\to2}k_{2\to3} + k_{2\to1}k_{1\to3}
\end{aligned}
$$

Each term of $w_i$ is a pair of jumps that leads from the other two states into state $i$.

**Step 4: the current.** Insert the probabilities into the first form of $J$. Four of the six terms cancel:

$$
J = \frac{k_{1\to2}k_{2\to3}k_{3\to1} - k_{2\to1}k_{3\to2}k_{1\to3}}{\Sigma}
$$

**Step 5: an example.** Let every rate constant be $k$ except $k_{1\to2} = k\,e^{\Delta\mu/k_BT}$, the step that binds ATP. With $x = e^{\Delta\mu/k_BT}$,

$$
J = k\,\frac{x - 1}{6 + 3x}
$$

- **Near equilibrium** $J \approx k\,\Delta\mu/9k_BT$. The current is proportional to the force, the linear response of [Lecture 6.3](03_linear_response.md).
- **Far from equilibrium** $J \to k/3$. The other steps limit the turnover, as in the Michaelis-Menten law.
- **Forward and backward.** The current is the difference of a forward and a backward flux, $J = J_+ - J_-$, with $J_+/J_- = e^{\Delta\mu/k_BT}$. [Lecture 6.6](06_fluctuation_theorems.md) turns this ratio into a theorem.
:::

```{code-cell} python
:tags: [hide-input]
@njit
def cycle_walk(K, t_max, seed):
    """One molecule on a three-state cycle. Jump times and the net number of turns completed."""
    np.random.seed(seed)
    t, i, steps = 0.0, 0, 0
    ts, turns = [0.0], [0.0]
    while True:
        t += -np.log(1.0 - np.random.random()) / K[i].sum()
        if t > t_max:
            break
        j = pick(K[i])
        if j == (i + 1) % 3:
            steps += 1
        else:
            steps -= 1
        i = j
        ts.append(t); turns.append(steps / 3)
    return np.array(ts), np.array(turns)

def cycle_K(dmu):
    """Three-state cycle with all rate constants 1, except k(1 -> 2) = exp(dmu / kT)."""
    K = np.ones((3, 3)) - np.eye(3)
    K[0, 1] = np.exp(dmu)
    return K

def cycle_current(dmu):
    x = np.exp(dmu)
    return (x - 1) / (6 + 3 * x)

dmu_sim = np.array([-3.0, -1.0, 1.0, 2.0, 4.0, 6.0, 9.0])
J_sim = np.array([cycle_walk(cycle_K(d), 4e4, 7)[1][-1] / 4e4 for d in dmu_sim])
print("Delta mu / kT   :", " ".join(f"{d:6.0f}" for d in dmu_sim))
print("J, simulation   :", " ".join(f"{J:6.3f}" for J in J_sim))
print("J, formula      :", " ".join(f"{J:6.3f}" for J in cycle_current(dmu_sim)))
```

```{code-cell} python
:tags: [hide-input]
# fig: me_cycle
fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"wspace": 0.3})
for dmu, c, seed in ((0.0, GRAY, 2), (2.0, TEAL, 3), (6.0, CARDINAL, 4)):
    ts, turns = cycle_walk(cycle_K(dmu), 300.0, seed)
    ax.step(ts, turns, where="post", color=c, lw=1.5)
ax.text(195, 88, r"$\Delta\mu = 6\,k_BT$", color=CARDINAL, ha="right")
ax.text(292, 36, r"$2\,k_BT$", color=TEAL, ha="right")
ax.text(292, 10, r"$0$", color=GRAY, ha="right")
ax.set_xlim(0, 300); ax.set_ylim(-12, 112)
ax.set_xlabel("time $k\\,t$"); ax.set_ylabel("net turns completed")

d = np.linspace(-4, 10, 300)
bx.axhline(0, color="#ced4da", lw=1); bx.axvline(0, color="#ced4da", lw=1)
bx.plot(d, cycle_current(d), color=TEAL)
bx.plot(d[(d > -2.2) & (d < 3.6)], d[(d > -2.2) & (d < 3.6)] / 9, "--", color=GRAY, lw=1.6)
bx.plot(dmu_sim, J_sim, "o", color=TEAL, mfc="white", mew=1.6)
bx.axhline(1 / 3, color=GRAY, lw=1, ls=":")
bx.text(-3.8, 0.35, r"$k/3$", color=GRAY)
bx.text(3.8, 0.42, "linear\nresponse", color=GRAY, va="center")
bx.set_xlim(-4, 10); bx.set_ylim(-0.22, 0.48); bx.set_xticks([-4, -2, 0, 2, 4, 6, 8, 10])
bx.set_xlabel(r"driving $\Delta\mu / k_BT$"); bx.set_ylabel("current $J / k$")
plt.show()
```

Fig. A three-state cycle in which one step is driven. Left: the net number of turns completed by one molecule, for three values of the driving. Right: the mean current against the driving. Line: the formula of the dropdown. Points: simulation. Dashed: the linear response $J = k\,\Delta\mu/9k_BT$.

- **Without driving the molecule turns as often backward as forward.** The net count is a random walk with no drift.
- **With driving the count is a random walk with a drift.** This is the stepping record of a molecular motor, with one step of fixed length for each turn.
- **The current is linear in the driving only within about one $k_BT$ of equilibrium.** At $20\,k_BT$ a cell is far outside this range, and the current is set by the slowest step.

:::{note} **Example: the stall force of kinesin**

The motor protein kinesin walks along a microtubule in steps of 8 nm and hydrolyzes one ATP for each step. Take $\Delta\mu = 20\,k_BT$ at 300 K. What is the largest load against which it can walk, and how efficient is it at the measured stall force of about 7 pN?

**Solution.** At 300 K, $k_BT = 4.14\ \text{pN nm}$, so one ATP supplies $\Delta\mu = 83\ \text{pN nm}$. With a load $f$ and a step $d$ the ratio of the rate products is $e^{(\Delta\mu - fd)/k_BT}$. The current changes sign where the exponent does:

$$
f_{\rm max} = \frac{\Delta\mu}{d} = \frac{83\ \text{pN nm}}{8\ \text{nm}} = 10\ \text{pN}
$$

At 7 pN the work done in one step is $7 \times 8 = 56\ \text{pN nm}$, and the efficiency is

$$
\frac{fd}{\Delta\mu} = \frac{56}{83} = 0.67
$$

The motor stalls below the thermodynamic limit because not every step is coupled tightly to one ATP. Near stall the remaining 27 pN nm, about $7\,k_BT$ for each step, is dissipated as heat.
:::

### Kinetic proofreading

A ribosome has to choose the right tRNA among similar wrong ones, and a polymerase the right nucleotide. Let the wrong substrate bind more weakly than the right one, by the free energy $\Delta$. At equilibrium the wrong complex is $e^{-\Delta/k_BT}$ times as likely as the right one, and no arrangement of states can change that, because equilibrium probabilities depend on free energies alone. For a single mismatched base pair this factor is about 1/100. Measured error rates are far lower, near $10^{-4}$ for each amino acid in translation and near $10^{-9}$ for each base in DNA replication.

Hopfield and Ninio found the way out in 1974 and 1975. Let the enzyme E bind a substrate S, then pass to an activated complex ES* in a step driven by the hydrolysis of GTP, and let ES* either make product slowly or fall apart:

$$
\text{E} + \text{S} \;\rightleftharpoons\; \text{ES} \;\xrightarrow{\ \text{GTP}\ }\; \text{ES*} \;\longrightarrow\; \text{product},
\qquad \text{ES*} \;\longrightarrow\; \text{E} + \text{S}
$$

The three states E, ES and ES* form a driven cycle. A substrate that reaches ES* has been checked once in the binding step, and it is checked a second time before product is made.

:::{important} **Kinetic proofreading**

$$
f_{\rm eq} = e^{-\Delta/k_BT}
\qquad\longrightarrow\qquad
f = e^{-2\Delta/k_BT} = f_{\rm eq}^{\,2}
$$

- $f$: the error, the ratio of wrong to right products at equal concentrations of the two substrates.
- $\Delta$: the difference of binding free energy between the wrong and the right substrate.
- The driven step lets the enzyme use the same free-energy difference twice. A chain of $n$ such steps gives $f_{\rm eq}^{\,n+1}$.
- The price is GTP, spent on right substrates that are discarded, and time.

:::

:::{tip} **Going further: the error of a proofreading cycle**
:class: dropdown

**Step 1: the rate constants.** Both substrates bind at the rate $k_{\rm on}$. The right one leaves ES at the rate $k_{\rm off}$ and leaves ES* at the rate $\ell$. The wrong one leaves faster by the same factor in both places:

$$
k_{\rm off}^{\rm w} = k_{\rm off}\,e^{\Delta/k_BT} \qquad \ell^{\rm w} = \ell\,e^{\Delta/k_BT}
$$

The activation ES $\to$ ES* has the rate $m$ and product is made at the rate $w$, the same for both substrates.

**Step 2: at equilibrium nothing helps.** Without driving, detailed balance gives every complex its Boltzmann weight. The ratio of wrong to right is $e^{-\Delta/k_BT}$ for ES and for ES*, and the error is $f_{\rm eq}$ for any values of the rate constants.

**Step 3: the first check.** With strong driving the reverse steps ES* $\to$ ES and E + S $\to$ ES* are negligible. The stationary state of ES balances binding against leaving and activation:

$$
\frac{P_{\rm ES}}{P_{\rm E}} = \frac{k_{\rm on}}{k_{\rm off} + m}
\quad\Longrightarrow\quad
\frac{P_{\rm ES}^{\rm w}}{P_{\rm ES}^{\rm r}} = \frac{k_{\rm off} + m}{k_{\rm off}\,e^{\Delta/k_BT} + m}
$$

**Step 4: the second check.** ES* is fed from ES alone and is emptied by discarding and by product formation:

$$
\frac{P_{\rm ES*}}{P_{\rm ES}} = \frac{m}{\ell + w}
\quad\Longrightarrow\quad
\frac{P_{\rm ES*}^{\rm w}/P_{\rm ES}^{\rm w}}{P_{\rm ES*}^{\rm r}/P_{\rm ES}^{\rm r}} = \frac{\ell + w}{\ell\,e^{\Delta/k_BT} + w}
$$

**Step 5: the error** is the ratio of the two rates of product formation, $w\,P_{\rm ES*}^{\rm w}/w\,P_{\rm ES*}^{\rm r}$:

$$
f = \frac{k_{\rm off} + m}{k_{\rm off}\,e^{\Delta/k_BT} + m}\times\frac{\ell + w}{\ell\,e^{\Delta/k_BT} + w}
\;\longrightarrow\; e^{-2\Delta/k_BT}
$$

The limit holds for $m \ll k_{\rm off}$ and $w \ll \ell$.

- **Each check works only if the forward step is slow** compared with the escape of the right substrate. Accuracy is paid for with speed.
- **The right substrate is discarded too.** Of the right complexes that reach ES*, the fraction $w/(\ell + w)$ makes product. The enzyme spends $(\ell + w)/w$ GTP for each product.
- **Without driving the second check is lost.** ES* then fills directly from E + S at its equilibrium weight.
:::

```{code-cell} python
:tags: [hide-input]
def proofreading(dmu, w=0.1, delta=np.log(100), eps=14.0, k_on=1.0, k_off=1.0, m=0.01, ell=1.0):
    """Stationary state of the proofreading network with both substrates present.
    States: E, ES and ES* with the right substrate, ES and ES* with the wrong one.
    Returns the error and the number of GTP spent for each product."""
    m_back = m * np.exp(eps - dmu)                    # ES* -> ES, switched off by the driving
    ell_back = k_on * ell * np.exp(-eps) / k_off      # E + S -> ES*, fixed by the free energy of ES*
    rates = {}
    for s, d in ((0, 0.0), (1, delta)):               # s = 0: right substrate, s = 1: wrong substrate
        ES, ESs = 1 + 2 * s, 2 + 2 * s
        rates[(0, ES)], rates[(ES, 0)] = k_on, k_off * np.exp(d)
        rates[(ES, ESs)], rates[(ESs, ES)] = m, m_back
        rates[(ESs, 0)], rates[(0, ESs)] = ell * np.exp(d) + w, ell_back
    p = stationary(rate_matrix(rates, 5))
    gtp = m * (p[1] + p[3]) - m_back * (p[2] + p[4])  # net rate of the driven step
    return p[4] / p[2], gtp / (w * (p[2] + p[4]))

dmus = np.linspace(0, 25, 126)
err = np.array([proofreading(d)[0] for d in dmus])
ws = np.logspace(-2.3, 2, 60)
err_w, cost_w = np.array([proofreading(20.0, w=w) for w in ws]).T
print("Delta mu / kT :", " ".join(f"{d:8.0f}" for d in (0, 5, 10, 15, 20)))
print("error         :", " ".join(f"{proofreading(d)[0]:8.1e}" for d in (0, 5, 10, 15, 20)))
print(f"at 20 kT: {proofreading(20.0)[1]:.1f} GTP for each product")
```

```{code-cell} python
:tags: [hide-input]
# fig: me_proofreading
fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"wspace": 0.3})
for a in (ax, bx):
    a.axhline(1e-2, color=GRAY, lw=1, ls=":"); a.axhline(1e-4, color=GRAY, lw=1, ls=":")
    a.set_yscale("log"); a.set_ylim(4e-5, 3e-2); a.set_ylabel("error $f$")
ax.plot(dmus, err, color=TEAL)
ax.text(19.2, 1.25e-2, r"equilibrium, $f_{\rm eq}$", color=GRAY, ha="right")
ax.text(0.5, 5.5e-5, r"$f_{\rm eq}^{\,2}$", color=GRAY)
ax.axvline(20, color=CARDINAL, lw=1.2, ls="--"); ax.text(19.4, 1.5e-3, "ATP, GTP\nin a cell", color=CARDINAL, ha="right")
ax.set_xlim(0, 25); ax.set_xlabel(r"driving $\Delta\mu / k_BT$")
bx.plot(cost_w, err_w, color=TEAL)
bx.set_xscale("log"); bx.set_xlim(1, 200)
bx.text(190, 1.25e-2, r"$f_{\rm eq}$", color=GRAY, ha="right"); bx.text(1.15, 5.5e-5, r"$f_{\rm eq}^{\,2}$", color=GRAY)
bx.set_xlabel("GTP spent for each product")
plt.show()
```

Fig. The error of the proofreading cycle for a substrate pair with $e^{-\Delta/k_BT} = 1/100$, from the stationary state of the master equation with both substrates present. Left: against the driving, with ten discards for each product. Right: at $\Delta\mu = 20\,k_BT$, against the number of GTP spent for each product, varied through the rate $w$ of product formation.

- **At $\Delta\mu = 0$ the error is the equilibrium value**, whatever the rate constants.
- **Driving lowers the error a hundredfold.** In this model the gain is complete beyond about $12\,k_BT$, well inside what one GTP supplies.
- **Accuracy is bought with discards.** One GTP for each product means no proofreading. Two already bring the error to within a factor of two of the limit.

### Counting molecules

Now let the state be the number $n$ of copies of a molecule, as in the opening figure. Synthesis takes $n$ to $n + 1$ at the rate $k$. Each copy is degraded with the rate constant $g$, so degradation takes $n$ to $n - 1$ at the rate $g\,n$. The states form a chain, and the master equation has two gain terms and two loss terms.

:::{important} **Birth and death**

$$
\frac{dP_n}{dt} = k\,P_{n-1} + g\,(n+1)\,P_{n+1} - (k + g\,n)\,P_n
$$

$$
P_n^{\rm ss} = \frac{\bar n^{\,n}}{n!}\,e^{-\bar n} \qquad \bar n = \frac{k}{g}
$$

- The stationary state is the **Poisson distribution**. Its variance equals its mean, $\sigma_n^2 = \bar n$.
- The relative size of the fluctuations is $\sigma_n/\bar n = 1/\sqrt{\bar n}$: 32% for 10 copies, 3% for 1000.
- The mean obeys the rate equation, $d\langle n\rangle/dt = k - g\langle n\rangle$.

:::

:::{tip} **Going further: the Poisson distribution, and the grand canonical ensemble again**
:class: dropdown

**Step 1: a chain has no loops, so every link is balanced.** In the stationary state the flow from $n - 1$ to $n$ equals the flow back:

$$
k\,P_{n-1} = g\,n\,P_n
$$

**Step 2: iterate from $n = 0$.**

$$
P_n = \frac{\bar n}{n}\,P_{n-1} = \frac{\bar n^{\,n}}{n!}\,P_0 \qquad \bar n = \frac{k}{g}
$$

**Step 3: normalize.** The sum $\sum_n\bar n^{\,n}/n! = e^{\bar n}$ gives $P_0 = e^{-\bar n}$ and the Poisson distribution.

**Step 4: compare with an open system.** In the grand canonical ensemble of [Lecture 3.4](../3_ensembles/npt.md), ideal molecules with the one-molecule partition function $q$ and the chemical potential $\mu$ have

$$
P_n = \frac{1}{\Xi}\,\frac{(q\,e^{\beta\mu})^n}{n!} \qquad \Xi = \exp(q\,e^{\beta\mu})
$$

This is the same distribution, with $\bar n = q\,e^{\beta\mu}$. Synthesis and degradation act as a reservoir of molecules, and the ratio $k/g$ plays the role of the fugacity.

**Step 5: the large-number limit.** With Stirling's formula ([Appendix A1](../appendix_a/a1_gaussian.md)) and $c = n/\bar n$,

$$
P_n \asymp e^{-\bar n\,I(c)} \qquad I(c) = c\ln c - c + 1
$$

- $I(c)$ is the rate function of Lecture 3.4 and of [Appendix A6](../appendix_a/a6_large_deviations.md). It is zero at $c = 1$, the solution of the rate equation.
- The rate equation is the law of large numbers of the master equation. A fluctuation of fixed relative size becomes exponentially rare as $\bar n$ grows.
- A network that is driven, or that has loops, has no such shortcut. Its stationary state must be found from the master equation.
:::

:::{tip} **Going further: moment equations, rate equations and the noise**
:class: dropdown

**Step 1: the equation for the mean.** Multiply the master equation by $n$ and sum over $n$. Shifting the summation index in the two gain terms gives

$$
\frac{d\langle n\rangle}{dt} = k\,\big\langle (n+1) - n\big\rangle + g\,\big\langle n(n-1) - n^2\big\rangle = k - g\,\langle n\rangle
$$

For rates that are linear in $n$ the rate equation is exact for the mean.

**Step 2: the equation for the variance.** The same steps with $n^2$, and $\sigma_n^2 = \langle n^2\rangle - \langle n\rangle^2$, give

$$
\frac{d\sigma_n^2}{dt} = k + g\,\langle n\rangle - 2g\,\sigma_n^2
$$

Each event, a birth or a death, adds to the variance. Degradation pulls $n$ back to the mean and removes variance at the rate $2g$.

**Step 3: the stationary state.** With $\langle n\rangle = \bar n$ the source is $k + g\bar n = 2k$:

$$
\sigma_n^2 = \frac{2k}{2g} = \bar n
$$

**Step 4: the same result as a Langevin equation.** For large $\bar n$ treat $n$ as continuous. The deviation $\delta n = n - \bar n$ relaxes at the rate $g$ and is kicked by the random timing of the events:

$$
\frac{d\,\delta n}{dt} = -g\,\delta n + \xi(t) \qquad \langle\xi(t)\xi(t')\rangle = 2k\,\delta(t - t')
$$

This is the Ornstein-Uhlenbeck process of [Lecture 6.1](01_langevin.md), with the variance $2k/2g = \bar n$ and the correlation time $1/g$.

**Step 5: where rate equations fail.** For a reaction between two copies of the same molecule, $2\text{X} \to \text{X}_2$, the rate is proportional to the number of pairs:

$$
\text{rate} = c\,\big\langle n(n-1)\big\rangle = c\,\big[\langle n\rangle^2 + \sigma_n^2 - \langle n\rangle\big]
$$

- The equation for the mean now contains the variance. The rate equation, which keeps $c\langle n\rangle^2$ alone, is an approximation.
- The correction is of relative size $1/\langle n\rangle$. It is negligible in a test tube and of order one in a cell with a few copies.
:::

```{code-cell} python
:tags: [hide-input]
# fig: me_poisson
fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"wspace": 0.3})
ts, ns = birth_death(10.0, 1.0, 10, 4000.0, 11)
dwell = np.bincount(ns[:-1], weights=np.diff(ts))
n_axis = np.arange(dwell.size)
ax.bar(n_axis, dwell / dwell.sum(), width=0.8, color=TEAL, alpha=0.45)
ax.plot(n_axis, stats.poisson.pmf(n_axis, 10), "o-", color=CARDINAL, ms=4.5, lw=1.4)
ax.text(14.5, 0.085, "Poisson", color=CARDINAL); ax.text(16.6, 0.045, "simulation", color=TEAL)
ax.set_xlim(-0.6, 25); ax.set_xlabel("copy number $n$"); ax.set_ylabel("probability $P_n$")

nbars = np.array([1, 3, 10, 30, 100, 300, 1000, 3000])
noise = []
for nbar in nbars:
    mean, var = time_average(*birth_death(float(nbar), 1.0, int(nbar), 1000.0, 5))
    noise.append(np.sqrt(var) / mean)
grid = np.logspace(-0.2, 3.7, 50)
bx.loglog(grid, 1 / np.sqrt(grid), color=CARDINAL, lw=1.8)
bx.loglog(nbars, noise, "o", color=TEAL, mfc="white", mew=1.6)
bx.text(40, 0.32, r"$1/\sqrt{\bar n}$", color=CARDINAL)
bx.set_xlim(0.6, 6e3); bx.set_ylim(1e-2, 1.6)
bx.set_xlabel(r"mean copy number $\bar n$"); bx.set_ylabel(r"relative noise $\sigma_n / \bar n$")
plt.show()
print("relative noise, simulation :", " ".join(f"{x:.3f}" for x in noise[::2]))
print("1 / sqrt(mean)             :", " ".join(f"{x:.3f}" for x in 1 / np.sqrt(nbars[::2])))
```

Fig. Synthesis and degradation in the stationary state. Left: the fraction of time spent at each copy number for $\bar n = 10$, from one long simulation, with the Poisson distribution. Right: the relative noise against the mean, for means from 1 to 3000.

- **The histogram is the Poisson distribution.** It is the grand canonical distribution of an ideal gas, reached here by kinetics.
- **The noise falls as $1/\sqrt{\bar n}$**, over more than three decades. A hundred times more molecules buy ten times less noise.
- **At one copy on average the cell has none 37% of the time**, since $P_0 = e^{-1}$.

:::{note} **Example: one nanomolar in a bacterium**

An *E. coli* cell has a volume of about $1\ \mu\text{m}^3$. How many molecules correspond to 1 nM? A repressor is present at 20 nM. How large are the Poisson fluctuations of its number?

**Solution.** One cubic micrometer is $10^{-15}$ L, so

$$
n = (10^{-9}\ \text{mol/L})(6.02\times10^{23}\ \text{mol}^{-1})(10^{-15}\ \text{L}) = 0.6
$$

One nanomolar is less than one molecule in each cell. At 20 nM the mean is $\bar n = 12$, and

$$
\frac{\sigma_n}{\bar n} = \frac{1}{\sqrt{12}} = 0.29
$$

Two genetically identical cells in the same medium differ in their repressor number by about 30%, from this source alone. The cell with fewer repressors expresses the repressed gene more strongly.
:::

### The Gillespie algorithm

The histories in this lecture were not made with a time step. Between two events nothing happens, and the dropdown of the master-equation section says all there is to know about the next event: the waiting time is exponential with the total rate, and the event is chosen in proportion to its rate. For a set of reactions, let $a_r$ be the rate of reaction $r$ in the present state. For synthesis $a = k$, for the degradation of one of $n$ copies $a = g\,n$, and for a reaction between an A and a B molecule $a = c\,n_An_B$.

:::{important} **The Gillespie algorithm**

$$
\text{when:}\quad \tau = -\frac{\ln u_1}{a_0}
\qquad
\text{which:}\quad \text{reaction } r \text{ with probability } \frac{a_r}{a_0}
$$

- $a_0 = \sum_ra_r$: the total rate of leaving the present state. $u_1$: a random number, uniform between 0 and 1.
- Advance the time by $\tau$, change the copy numbers as reaction $r$ prescribes, compute the rates again, and repeat.
- The histories have exactly the statistics of the master equation. There is no time step and no discretization error.
- Every single event is simulated, so the cost is proportional to the number of events.

:::

:::{tip} **Going further: why the two rules are exact**
:class: dropdown

**Step 1: the probability that nothing happens.** The rates do not change until the next event. Each reaction fires in a short time $dt$ with the probability $a_r\,dt$, so the probability that none has fired after a time $\tau$ is

$$
S(\tau) = \prod_re^{-a_r\tau} = e^{-a_0\tau}
$$

**Step 2: the joint density of the next event.** The probability that the next event comes between $\tau$ and $\tau + d\tau$ and is reaction $r$:

$$
p(\tau, r)\,d\tau = e^{-a_0\tau}\,a_r\,d\tau
$$

**Step 3: factor it.**

$$
p(\tau, r) = \underbrace{a_0\,e^{-a_0\tau}}_{\text{when}}\times\underbrace{\frac{a_r}{a_0}}_{\text{which}}
$$

The time and the identity of the next event are independent. The time is exponential with the rate $a_0$, and the identity has the probability $a_r/a_0$.

**Step 4: draw the time from a uniform number.** If $u_1$ is uniform, then $\tau = -\ln(u_1)/a_0$ has the density $a_0e^{-a_0\tau}$, because

$$
\text{Prob}(\tau > t) = \text{Prob}\big(u_1 < e^{-a_0t}\big) = e^{-a_0t}
$$

- The time is drawn by inverting its cumulative distribution, the change of variables of [Lecture 1.2](../1_stats/Random_Variables.md).
- The Metropolis algorithm of Lecture 4.3 proposes moves and rejects some of them. The Gillespie algorithm rejects nothing, and its clock is the physical time.
:::

The whole algorithm fits in a dozen lines:

```python
def gillespie(n, changes, rates, t_max, rng):
    """n: copy numbers. changes[r]: what reaction r adds to n.
    rates(n): the array of the rates a_r in the state n."""
    t, history = 0.0, [(0.0, n.copy())]
    while True:
        a = rates(n)
        a0 = a.sum()
        t += rng.exponential(1 / a0)          # when
        if t > t_max:
            return history
        r = rng.choice(len(a), p=a / a0)      # which
        n = n + changes[r]
        history.append((t, n.copy()))
```

:::{note} **Example: one step by hand**

An mRNA is made at the rate $k = 2\ \text{min}^{-1}$ and each copy is degraded with $g = 0.5\ \text{min}^{-1}$. The cell has 4 copies. The random numbers are $u_1 = 0.30$ and $u_2 = 0.80$. What happens next, and when?

**Solution.** The two rates are $a_1 = k = 2\ \text{min}^{-1}$ for synthesis and $a_2 = g\,n = 2\ \text{min}^{-1}$ for degradation, so $a_0 = 4\ \text{min}^{-1}$. The waiting time is

$$
\tau = -\frac{\ln 0.30}{4\ \text{min}^{-1}} = 0.30\ \text{min}
$$

Synthesis is chosen if $u_2 < a_1/a_0 = 0.5$. Here $u_2 = 0.80$, so one copy is degraded. The new state is $n = 3$ at $t = 0.30$ min, with the new rates $a_1 = 2$ and $a_2 = 1.5\ \text{min}^{-1}$.
:::

The algorithm is exact, and it can be slow for the opposite reason to Lecture 6.4. There the interesting event was rare. Here a fast reversible reaction, such as the binding and unbinding of a ligand, fires millions of times between two events of a slow reaction, and each firing costs one step.

### Noise in gene expression

A protein is not made directly. The gene is transcribed into mRNA at the rate $k_m$, and each mRNA lives for a short time $1/g_m$. While it lives, it is translated at the rate $k_p$. Each protein is lost at the rate $g_p$, by degradation or by dilution when the cell divides. In bacteria an mRNA lives for a few minutes and a protein for an hour or more. The protein therefore arrives in **bursts**: each mRNA makes on average

$$
b = \frac{k_p}{g_m}
$$

proteins within a few minutes and is gone.

:::{important} **Bursts**

$$
\bar n = \frac{k_m}{g_p}\,b
\qquad\qquad
\frac{\sigma_n^2}{\bar n} = 1 + \frac{b}{1 + g_p/g_m} \approx 1 + b
$$

- $\bar n$: the mean number of proteins. $k_m/g_p$: the number of bursts in one protein lifetime. $b$: the mean number of proteins in a burst.
- The ratio $\sigma_n^2/\bar n$ is called the **Fano factor**. It is 1 for the Poisson distribution.
- The relative noise is $\sigma_n^2/\bar n^2 = (1 + b)/\bar n$. For the same mean, a gene that makes few mRNAs and many proteins from each is noisier than one that makes many mRNAs and few proteins from each.

:::

:::{tip} **Going further: the noise of the two-stage model from moment equations**
:class: dropdown

**Step 1: the means.** Let $m$ be the number of mRNAs and $n$ the number of proteins. The four reactions have rates that are linear in $m$ and $n$, so the moment equations close:

$$
\frac{d\langle m\rangle}{dt} = k_m - g_m\langle m\rangle
\qquad
\frac{d\langle n\rangle}{dt} = k_p\langle m\rangle - g_p\langle n\rangle
$$

The stationary means are $\bar m = k_m/g_m$ and $\bar n = k_p\bar m/g_p = (k_m/g_p)\,b$.

**Step 2: the mRNA** is a birth and death process of its own. Its variance is $\sigma_m^2 = \bar m$.

**Step 3: the covariance.** More mRNA than average is followed by more protein than average. Multiplying the master equation by $mn$ and summing gives

$$
\frac{d\langle\delta m\,\delta n\rangle}{dt} = k_p\,\sigma_m^2 - (g_m + g_p)\,\langle\delta m\,\delta n\rangle
$$

In the stationary state $\langle\delta m\,\delta n\rangle = k_p\,\bar m/(g_m + g_p)$.

**Step 4: the protein variance.** Its sources are the protein's own births and deaths, as in the birth and death process, and the fluctuating number of templates:

$$
\frac{d\sigma_n^2}{dt} = k_p\bar m + g_p\bar n + 2k_p\,\langle\delta m\,\delta n\rangle - 2g_p\,\sigma_n^2
$$

**Step 5: the stationary state.** With $k_p\bar m = g_p\bar n$,

$$
\sigma_n^2 = \bar n + \frac{k_p}{g_p}\,\langle\delta m\,\delta n\rangle = \bar n\left[1 + \frac{k_p}{g_m + g_p}\right]
$$

which is the box, since $k_p/(g_m + g_p) = b/(1 + g_p/g_m)$.

- Written as a relative noise, $\sigma_n^2/\bar n^2 = 1/\bar n + (1/\bar m)\,g_p/(g_m + g_p)$. The first term is the protein's own Poisson noise. The second is the Poisson noise of the mRNA, reduced because the protein averages over many mRNA lifetimes.
- For $g_m \gg g_p$ the full distribution is known. The number of proteins from one mRNA has a geometric distribution, and the stationary protein number has a negative binomial distribution.
:::

```{code-cell} python
:tags: [hide-input]
@njit
def two_stage(k_m, g_m, k_p, g_p, t_max, seed):
    """Gene -> mRNA -> protein. Jump times, mRNA numbers and protein numbers."""
    np.random.seed(seed)
    t, m, n = 0.0, 0, 0
    ts, ms, ns = [0.0], [0], [0]
    a = np.zeros(4)
    while t < t_max:
        a[0], a[1], a[2], a[3] = k_m, g_m * m, k_p * m, g_p * n
        t += -np.log(1.0 - np.random.random()) / a.sum()
        r = pick(a)
        if r == 0:
            m += 1                        # transcription
        elif r == 1:
            m -= 1                        # mRNA degradation
        elif r == 2:
            n += 1                        # translation
        else:
            n -= 1                        # protein loss
        ts.append(t); ms.append(m); ns.append(n)
    return np.array(ts), np.array(ms), np.array(ns)

k_m, g_m, k_p, g_p = 5.0, 20.0, 200.0, 1.0            # time in units of the protein lifetime
b = k_p / g_m
ts, ms, ns = two_stage(k_m, g_m, k_p, g_p, 30000.0, 2)
mean_n, var_n = time_average(ts, ns)
mean_m, var_m = time_average(ts, ms)
print(f"burst size b = {b:.0f}, bursts in one protein lifetime = {k_m / g_p:.0f}")
print(f"mRNA   : mean {mean_m:5.2f}, variance / mean {var_m / mean_m:5.2f}")
print(f"protein: mean {mean_n:5.1f}, variance / mean {var_n / mean_n:5.2f}")
print(f"box    : mean {k_m * b / g_p:5.1f}, variance / mean {1 + b / (1 + g_p / g_m):5.2f}")
```

```{code-cell} python
:tags: [hide-input]
# fig: me_bursts
fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.5, 3.6), gridspec_kw={"width_ratios": [2.1, 1], "wspace": 0.22})
t0, t1 = 20.0, 32.0
sel = (ts >= t0) & (ts <= t1)
ax.step(ts[sel] - t0, ns[sel], where="post", color=TEAL, lw=1.3)
tp, npp = birth_death(50.0, 1.0, 50, 6000.0, 8)
selp = (tp >= t0) & (tp <= t1)
ax.step(tp[selp] - t0, npp[selp], where="post", color=GRAY, lw=1.1, alpha=0.85)
births = ts[1:][(np.diff(ms) == 1) & sel[1:]] - t0     # the times at which an mRNA is made
ax.plot(births, np.full(births.size, 3.0), "|", color=CARDINAL, ms=11, mew=1.6)
ax.text(11.9, 124, "protein, made in bursts", color=TEAL, ha="right")
ax.text(11.9, 111, "same mean, no bursts", color=GRAY, ha="right")
ax.text(0.15, 11, "an mRNA is made", color=CARDINAL)
ax.set_xlim(0, 12); ax.set_ylim(0, 135)
ax.set_xlabel("time in protein lifetimes, $g_p\\,t$"); ax.set_ylabel("protein number $n$")

dwell = np.bincount(ns[:-1], weights=np.diff(ts))
n_axis = np.arange(dwell.size)
bx.barh(n_axis, dwell / dwell.sum(), height=1.0, color=TEAL, alpha=0.45)
r_nb = k_m / g_p
bx.plot(stats.nbinom.pmf(n_axis, r_nb, 1 / (1 + b)), n_axis, color=TEAL, lw=1.8)
bx.plot(stats.poisson.pmf(n_axis, 50), n_axis, color=GRAY, lw=1.8)
bx.text(0.03, 66, "Poisson", color=GRAY); bx.text(0.012, 104, "negative\nbinomial", color=TEAL, va="center")
bx.set_ylim(0, 135); bx.set_xlim(0, 0.062); bx.set_yticklabels([])
bx.set_xlabel("probability $P_n$")
plt.show()
```

Fig. A gene whose protein is made in bursts of 10 on average, 5 bursts in one protein lifetime, and a gene with the same mean of 50 proteins and no bursts. Left: the protein number in time. Red ticks: the times at which an mRNA is made. Right: the fraction of time spent at each protein number, with the negative binomial distribution, and the Poisson distribution of the same mean.

- **Each mRNA is followed by a jump in the protein number**, and the protein is then lost slowly until the next burst.
- **The mean is 50 in both cases. The spread is not.** The standard deviation is 23 with bursts and 7 without.
- **The distribution has a long tail toward large numbers.** A few percent of the time the cell holds more than twice the mean, which a Poisson distribution of this mean never does in practice.

Such bursts have been seen directly. Experiments that count single protein molecules in living bacteria as they are made find that the molecules appear in groups, with a geometric distribution of the group size. The noise discussed here comes from the randomness of the reactions themselves and is called intrinsic. Cells also differ in their numbers of ribosomes and polymerases, which adds an extrinsic noise that is shared by all genes of a cell.

:::{note} **Example: reading the burst size from a histogram**

In a population of cells a protein has the mean number 500 and the variance $10\,500$. The protein is stable, and the cells divide every 50 minutes. Estimate the burst size and the time between bursts. Take the protein lifetime to be the division time.

**Solution.** The Fano factor is

$$
\frac{\sigma_n^2}{\bar n} = \frac{10\,500}{500} = 21 = 1 + b \quad\Longrightarrow\quad b = 20
$$

The number of bursts in one protein lifetime is

$$
\frac{k_m}{g_p} = \frac{\bar n}{b} = \frac{500}{20} = 25
$$

With a lifetime of 50 minutes this is one burst, and so one mRNA, every 2 minutes. Two numbers from a histogram of cells give two kinetic parameters, without a time series. The estimate assumes that all of the noise is intrinsic.
:::

The widget runs the Gillespie algorithm for this gene. The mean number of proteins and the burst size are set independently.

```{anywidget} ../widgets/gillespie_gene.mjs
{"mean": 50, "burst": 10}
```

- **Set the burst size to zero.** The protein is then made one molecule at a time, and the histogram is the Poisson distribution.
- **Raise the burst size at a fixed mean.** The bursts become rarer and larger. The histogram widens, and the measured variance over mean follows $1 + b$.
- **Raise the mean at a fixed burst size.** The histogram narrows relative to its mean, as $\sqrt{(1 + b)/\bar n}$.

### Summary

```{list-table}
:header-rows: 1
:widths: 22 38 40

* - Idea
  - Key equation
  - What it says
* - Master equation
  - $\dot{P}_i = \sum_j[k_{j\to i}P_j - k_{i\to j}P_i]$
  - Gain minus loss. The solution is a sum of exponentials.
* - Detailed balance
  - $\dfrac{k_{i\to j}}{k_{j\to i}} = e^{-\beta(G_j - G_i)}$
  - Equilibrium balances every link. Rate products around a loop agree.
* - Driven cycle
  - $\dfrac{\Pi_+}{\Pi_-} = e^{\Delta\mu/k_BT}$
  - A supply of free energy gives a current and produces entropy.
* - Kinetic proofreading
  - $f = f_{\rm eq}^{\,2}$
  - A driven step uses the same free-energy difference twice.
* - Birth and death
  - $P_n = \dfrac{\bar n^{\,n}}{n!}e^{-\bar n}$, $\;\dfrac{\sigma_n}{\bar n} = \dfrac{1}{\sqrt{\bar n}}$
  - Poisson noise. Rate equations are the limit of large numbers.
* - Gillespie algorithm
  - $\tau = -\ln u_1/a_0$, $\;r$ with $a_r/a_0$
  - Exact histories: when is the next event, and which.
* - Bursts
  - $\dfrac{\sigma_n^2}{\bar n} = 1 + b$
  - Few mRNAs, many proteins from each: noise above Poisson.
```

Further reading: D. T. Gillespie, J. Phys. Chem. **81**, 2340 (1977); J. J. Hopfield, Proc. Natl. Acad. Sci. USA **71**, 4135 (1974); T. L. Hill, *Free Energy Transduction and Biochemical Cycle Kinetics*; N. G. van Kampen, *Stochastic Processes in Physics and Chemistry*, chapters 5 and 6; R. Phillips, J. Kondev, J. Theriot and H. Garcia, *Physical Biology of the Cell*, chapters 15, 16 and 19; M. Thattai and A. van Oudenaarden, Proc. Natl. Acad. Sci. USA **98**, 8614 (2001).

A driven cycle turns free energy into a current, and it produces entropy at the rate $J\Delta\mu/T$. The forward and backward turns of such a cycle differ in number by the factor $e^{\Delta\mu/k_BT}$. [Lecture 6.6](06_fluctuation_theorems.md) shows that statements of this kind hold for single histories of any system driven away from equilibrium, and that the second law is what they say about averages.

### Problems

Problems 1 to 5 come with worked solutions. Problems 6 to 8 are for class and homework, without solutions.

#### Problem 1: A channel that inactivates

An ion channel has a closed state C, an open state O and an inactivated state I, in a row: C $\rightleftharpoons$ O $\rightleftharpoons$ I. The rate constants are $k_{\rm C\to O} = 100$, $k_{\rm O\to C} = 400$, $k_{\rm O\to I} = 100$ and $k_{\rm I\to O} = 1$, all in $\text{s}^{-1}$. (a) Find the stationary probabilities. (b) Find the mean duration of one opening and the probability that an opening ends in inactivation. (c) A channel starts in C. How many times does it open, on average, before it inactivates? (d) Estimate the slowest relaxation rate.

:::{admonition} **Solution**
:class: dropdown solution

(a) A row of states has no loops, so each link is balanced:

$$
\frac{P_{\rm O}}{P_{\rm C}} = \frac{100}{400} = 0.25 \qquad \frac{P_{\rm I}}{P_{\rm O}} = \frac{100}{1} = 100
$$

The weights are $1 : 0.25 : 25$, with the sum 26.25, so $P_{\rm C} = 0.038$, $P_{\rm O} = 0.0095$ and $P_{\rm I} = 0.952$. At long times the channel is almost always inactivated.

(b) The open state has two exits with the total rate $400 + 100 = 500\ \text{s}^{-1}$. The mean duration of an opening is $1/500\ \text{s} = 2$ ms. The opening ends in inactivation with the probability

$$
\frac{k_{\rm O\to I}}{k_{\rm O\to C} + k_{\rm O\to I}} = \frac{100}{500} = 0.2
$$

(c) Each opening is an independent trial that ends in inactivation with the probability $p = 0.2$. The number of openings up to and including the last one has a geometric distribution with the mean $1/p = 5$.

(d) The pair C and O exchange in a few milliseconds, with the relaxation rate $100 + 400 = 500\ \text{s}^{-1}$. Within the pair the channel is open for the fraction $100/500 = 0.2$ of the time, so the pair leaks into I at the rate $0.2\times100 = 20\ \text{s}^{-1}$. The return has the rate $1\ \text{s}^{-1}$. For two lumped states the relaxation rate is the sum,

$$
\lambda \approx 20 + 1 = 21\ \text{s}^{-1}
$$

The eigenvalues of the rate matrix are 0, 18.0 and $583\ \text{s}^{-1}$. The estimate is 17% too high, because the two time scales are separated by a factor of 30 and not by infinity.
:::

#### Problem 2: Is this enzyme at equilibrium?

The rate constants of a three-state cycle of an enzyme are measured in the presence of its substrates: $k_{1\to2} = 50$, $k_{2\to3} = 20$, $k_{3\to1} = 10$, $k_{2\to1} = 5$, $k_{3\to2} = 2$ and $k_{1\to3} = 0.1$, all in $\text{s}^{-1}$. (a) Is the cycle at equilibrium? If not, find the free energy that drives it. (b) Find the current. (c) Find the heat dissipated per second at 300 K.

:::{admonition} **Solution**
:class: dropdown solution

(a) The products of the rate constants in the two directions are

$$
\Pi_+ = 50\times20\times10 = 10^{4}\ \text{s}^{-3} \qquad \Pi_- = 5\times2\times0.1 = 1\ \text{s}^{-3}
$$

They differ, so the cycle is driven, with

$$
\Delta\mu = k_BT\ln\frac{\Pi_+}{\Pi_-} = k_BT\ln10^{4} = 9.2\,k_BT
$$

(b) The weights of the three states are

$$
\begin{aligned}
w_1 &= (5)(10) + (20)(10) + (2)(5) = 260 \\
w_2 &= (50)(2) + (10)(50) + (0.1)(2) = 600.2 \\
w_3 &= (0.1)(20) + (50)(20) + (5)(0.1) = 1002.5
\end{aligned}
$$

with the sum $\Sigma = 1862.7\ \text{s}^{-2}$. The current is

$$
J = \frac{\Pi_+ - \Pi_-}{\Sigma} = \frac{9999}{1862.7} = 5.4\ \text{s}^{-1}
$$

The enzyme spends more than half of its time in state 3, $P_3 = 1002.5/1862.7 = 0.54$, which is the state before the slowest forward step.

(c) Each turn dissipates $\Delta\mu$:

$$
J\,\Delta\mu = 5.4\ \text{s}^{-1}\times9.2\,k_BT = 49\,k_BT\ \text{s}^{-1} = 2.0\times10^{-19}\ \text{W}
$$

with $k_BT = 4.14\times10^{-21}$ J. If the enzyme does work against a load, part of this leaves as work and the rest as heat.
:::

#### Problem 3: The Michaelis-Menten law for one enzyme

One enzyme molecule binds a substrate with the rate $k_1[\text{S}]$, releases it unchanged with the rate $k_{-1}$, or turns it into product with the rate $k_2$ and is free again. (a) Find the mean time for one turnover and show that its inverse is the Michaelis-Menten law. (b) Evaluate it for $k_2 = 100\ \text{s}^{-1}$, $K_M = 50$ μM and $[\text{S}] = 10$ μM. (c) Is the time between two turnovers exponentially distributed?

:::{admonition} **Solution**
:class: dropdown solution

(a) A turnover is a sequence of visits to the complex ES. Each visit ends in product with the probability $p = k_2/(k_{-1} + k_2)$, so the mean number of visits is $1/p$. One visit costs the mean time to bind, $1/k_1[\text{S}]$, plus the mean time spent in the complex, $1/(k_{-1} + k_2)$:

$$
\langle t\rangle = \frac{k_{-1} + k_2}{k_2}\left[\frac{1}{k_1[\text{S}]} + \frac{1}{k_{-1} + k_2}\right] = \frac{K_M + [\text{S}]}{k_2\,[\text{S}]}
$$

with $K_M = (k_{-1} + k_2)/k_1$.

The turnover rate $v = 1/\langle t\rangle = k_2[\text{S}]/(K_M + [\text{S}])$ is the Michaelis-Menten law. It is the current of a cycle with two states, in which the product step has no reverse. That is the limit of a very large $\Delta\mu$.

(b)

$$
v = \frac{100\ \text{s}^{-1}\times10}{50 + 10} = 16.7\ \text{s}^{-1}
$$

One turnover takes 60 ms on average.

(c) No. A turnover needs at least two steps, binding and catalysis, and the probability that both happen within a very short time $t$ is proportional to $t^2$. The density of the turnover time therefore starts from zero, rises to a maximum and then decays. It becomes exponential only when one of the two steps is much slower than the other, at very low or at very high substrate concentration. Experiments on single enzyme molecules see the rise at short times.
:::

#### Problem 4: Isomers in a small closed system

$N = 100$ molecules interconvert between the forms A and B, with $k_{\rm A\to B} = 3\ \text{s}^{-1}$ and $k_{\rm B\to A} = 1\ \text{s}^{-1}$ for each molecule. Let $n$ be the number of B molecules. (a) Write the master equation for $P_n$. (b) Find the stationary distribution, its mean and its standard deviation. (c) Compare the standard deviation with that of a Poisson distribution of the same mean, and explain the difference.

:::{admonition} **Solution**
:class: dropdown solution

(a) The step $n \to n + 1$ has the rate $3(N - n)$, since any of the $N - n$ molecules of A can convert. The step $n \to n - 1$ has the rate $n$. In $\text{s}^{-1}$,

$$
\frac{dP_n}{dt} = 3(N - n + 1)\,P_{n-1} + (n + 1)\,P_{n+1} - \big[3(N - n) + n\big]P_n
$$

(b) The states form a chain, so each link is balanced, $3(N - n + 1)P_{n-1} = n\,P_n$. Iterating from $n = 0$ gives

$$
P_n \propto 3^n\binom{N}{n} \quad\Longrightarrow\quad P_n = \binom{N}{n}\,p^n(1 - p)^{N-n}
$$

with $p = 3/(3 + 1) = 0.75$.

Each molecule is in form B with the probability $p$, independently of the others. The mean is $Np = 75$ and the standard deviation is

$$
\sigma_n = \sqrt{Np(1 - p)} = \sqrt{100\times0.75\times0.25} = 4.3
$$

(c) A Poisson distribution with the mean 75 has $\sigma = \sqrt{75} = 8.7$, twice as much. The total number of molecules is fixed here, and a fluctuation of B must be paid for with A. With synthesis and degradation the number is free. This is the difference between the canonical and the grand canonical ensemble of Lecture 3.4. If B is rare, $p \ll 1$, the binomial distribution becomes the Poisson distribution and the difference disappears.
:::

#### Problem 5: The price of precision

A cell needs the number of a regulatory protein to be reproducible to within 5%, as a standard deviation relative to the mean. (a) How many copies does it need if the protein is made without bursts? (b) How many if it is made in bursts of 10? (c) Express both numbers as concentrations in a cell of volume $1\ \mu\text{m}^3$. (d) A cell can lower the noise at a fixed mean by changing two rate constants. Which, and what does it cost?

:::{admonition} **Solution**
:class: dropdown solution

(a) Without bursts the noise is Poisson:

$$
\frac{\sigma_n}{\bar n} = \frac{1}{\sqrt{\bar n}} = 0.05 \quad\Longrightarrow\quad \bar n = 400
$$

(b) With bursts the relative variance is $(1 + b)/\bar n$:

$$
\frac{1 + b}{\bar n} = 0.05^2 \quad\Longrightarrow\quad \bar n = \frac{11}{0.0025} = 4400
$$

(c) In one cubic micrometer one molecule is 1.66 nM, so 400 copies are 0.66 μM and 4400 copies are 7.3 μM.

(d) The mean is $\bar n = (k_m/g_p)(k_p/g_m)$. Raising the transcription rate $k_m$ and lowering the translation rate $k_p$ by the same factor keeps the mean and lowers the burst size. The cell then makes more mRNA for the same amount of protein, and each mRNA costs nucleotides and the time of a polymerase. Precision is paid for in molecules: every factor of two in the noise costs a factor of four in copies, of the protein or of its mRNA.
:::

#### Problem 6: Project, a gene that switches itself on

A protein activates its own gene. Let the synthesis rate depend on the present number $n$ of proteins as

$$
k(n) = \Omega\left[0.15 + \frac{(n/\Omega)^4}{1 + (n/\Omega)^4}\right]
$$

with the degradation rate $g\,n$, $g = 0.6$, and a system size $\Omega$ that sets the scale of the copy numbers. (a) Find the stationary states of the rate equation $dn/dt = k(n) - g\,n$ and decide which are stable. (b) Simulate the system with the Gillespie algorithm for $\Omega = 10$ and plot a long history and the histogram of $n$. (c) The states form a chain, so the stationary distribution follows from the balance of each link, as for the Poisson distribution. Compute it and compare it with the histogram. (d) Measure the mean time between switches for $\Omega = 5$, 10, 15 and 20, and plot its logarithm against $\Omega$. (e) Explain the result of (d) with the Arrhenius law of Lecture 6.4, and say what plays the role of the barrier and of the temperature.

#### Problem 7: Speed, accuracy and cost

Use the function `proofreading` of this page, or the formula of the dropdown. (a) Plot the error against the activation rate $m$, from $10^{-3}$ to $10^{2}$ in units of $k_{\rm off}$, at $\Delta\mu = 20\,k_BT$. Explain the two limits. (b) The rate of product formation is proportional to $m\,w/(\ell + w)$ when $m \ll k_{\rm off}$. Plot the error against this rate for several pairs of $m$ and $w$. Is there a best way to be fast at a given error? (c) Add a second proofreading step to the network, with its own driven activation and its own discard. Compute the error and the number of GTP spent for each product. (d) An error of $10^{-9}$ is needed with $e^{-\Delta/k_BT} = 10^{-2}$. How many proofreading steps does this take at least?

#### Problem 8: Bursts, live

Use the widget of this page. (a) Set the burst size to zero and the mean to 20. Compare the measured variance over mean with the Poisson value. How long must the widget run before the first two digits are stable, and why? (b) Keep the mean at 20 and raise the burst size in steps to 20. Record the variance over mean and plot it against $b$. Explain why the measured value lies slightly below $1 + b$. (c) At a burst size of 20 and a mean of 20 the cell makes one burst in a protein lifetime. Describe the history, and estimate from the Poisson distribution the fraction of time for which the cell holds almost no protein. (d) Set the mean to 200 and find the burst size at which the histogram has the same relative width as a Poisson distribution of mean 20.
