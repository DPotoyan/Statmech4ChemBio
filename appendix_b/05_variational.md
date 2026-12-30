---
kernelspec:
  name: python3
  display_name: Python 3
---

# B5. Variational Free Energy and Variational Inference

[Slides for this lecture](https://dpotoyan.github.io/Statmech4ChemBio/slides/appendix_b/05_variational.html)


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

- Any trial distribution $q$ gives an upper bound on the free energy, $F[q] = \langle E\rangle_q - TS[q] \geq F$. This is the **Gibbs-Bogoliubov inequality**. The gap is $k_BT$ times the relative entropy $D(q\,\|\,p)$ between the trial and the Boltzmann distribution.
- The bound turns a sum over states into an **optimization**. Choose a family of distributions that is easy to handle and minimize $F[q]$ over it. The partition function is never computed.
- **Mean-field theory** is the best product distribution. Its free energy is a rigorous upper bound, and it becomes exact when every unit interacts with many others, by Sanov's theorem and Laplace's method.
- A reference system used as the trial gives first-order perturbation theory, and two such bounds bracket a free energy difference: $\langle\Delta U\rangle_1 \leq \Delta F \leq \langle\Delta U\rangle_0$.
- In inference the likelihood of the data is a partition function over hidden variables, and the bound is the **evidence lower bound**. The **EM algorithm** and **variational autoencoders** minimize the same free energy.
- The direction of the relative entropy matters. $D(q\,\|\,p)$ is **mode-seeking** and underestimates fluctuations. $D(p\,\|\,q)$ is **mass-covering** and matches moments.

:::

### A partition function as an optimization problem

Almost every hard problem in this course was hard for the same reason. The Boltzmann distribution $p(x) = e^{-\beta E(x)}/Z$ is easy to write down, and its normalization $Z$ is a sum over more states than can ever be visited: $2^N$ for $N$ spins, an integral over $3N$ coordinates for a fluid. Monte Carlo and molecular dynamics avoid $Z$ by sampling. This lecture takes the other route, which is to approximate.

The idea is to give up on $p$ and to work with a simpler distribution $q$ that can be handled: a Gaussian, or a product of independent factors. The figure shows the smallest case. A particle sits in the double well $U(x) = (x^2 - 1)^2$ of [Lecture 6.2](../6_kinetics/02_fokker_planck.md) at $k_BT = 0.3$, and three Gaussians try to describe its Boltzmann distribution.

```{code-cell} python
:tags: [hide-input]
from scipy import optimize, special

U = lambda x: (x**2 - 1)**2                        # double well with a barrier of height 1
x = np.linspace(-6, 6, 12001); dx = x[1] - x[0]

def exact(kT):
    """Exact free energy F = -kT ln Z and the logarithm of the Boltzmann density on the grid."""
    F = -kT * np.log(np.sum(np.exp(-U(x) / kT)) * dx)
    return F, (F - U(x)) / kT

def F_gauss(mu, sigma, kT):
    """Variational free energy of a Gaussian trial N(mu, sigma^2): <U>_q - T S[q]."""
    energy = mu**4 + 6 * mu**2 * sigma**2 + 3 * sigma**4 - 2 * (mu**2 + sigma**2) + 1
    entropy = 0.5 * np.log(2 * np.pi * np.e * sigma**2)          # in units of k_B
    return energy - kT * entropy

ln_gauss = lambda mu, sigma: -(x - mu)**2 / (2 * sigma**2) - 0.5 * np.log(2 * np.pi * sigma**2)
gauss = lambda mu, sigma: np.exp(ln_gauss(mu, sigma))

def kl(ln_a, ln_b):
    """Relative entropy D(a || b) by quadrature, from the logarithms of the two densities on the grid."""
    return np.sum(np.exp(ln_a) * (ln_a - ln_b)) * dx

def stationary(kT):
    """Minima of F[q] over Gaussians: the broad one on the barrier, then the two in one well each."""
    s2b = (4 + np.sqrt(16 + 48 * kT)) / 24                      # branch with mu = 0
    out = [(0.0, np.sqrt(s2b))]
    if kT < 2 / 3:
        s2 = (8 - np.sqrt(64 - 96 * kT)) / 48                   # branch with mu^2 = 1 - 3 sigma^2
        out += [(np.sqrt(1 - 3 * s2), np.sqrt(s2)), (-np.sqrt(1 - 3 * s2), np.sqrt(s2))]
    return out
```

```{code-cell} python
:tags: [hide-input]
# fig: vi_trials
# Three Gaussian trial distributions for a particle in a double well, and their free energies above the exact one
kT = 0.3
F, ln_p = exact(kT)
p = np.exp(ln_p)
sols = stationary(kT)
trials = [("a broad guess", 0.0, 1.0, ORANGE), ("the best on the barrier", *sols[0], PURPLE),
          ("the best in one well", *sols[1], CARDINAL)]
gaps = [(F_gauss(mu, s, kT) - F) / kT for _, mu, s, _ in trials]

fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.9), gridspec_kw={"width_ratios": [1.5, 1]})
ax[0].fill_between(x, p, color="#dee2e6")
for _, mu, s, c in trials:
    ax[0].plot(x, gauss(mu, s), color=c)
ax[0].text(-1.0, 1.12, "exact $p(x)$", ha="center")
ax[0].text(1.22, 1.75, "one well", color=CARDINAL, ha="left")
ax[0].text(-0.05, 0.72, "barrier", color=PURPLE, ha="center")
ax[0].text(-2.0, 0.25, "broad", color=ORANGE, ha="center")
ax[0].set(xlim=(-2.7, 2.7), ylim=(0, 2.1), xlabel="position $x$", ylabel="probability density")

ax[1].bar(range(3), gaps, color=[c for *_, c in trials], width=0.55)
for i, g in enumerate(gaps):
    ax[1].text(i, g + 0.08, f"{g:.2f}", ha="center")
ax[1].axhline(0, color="k", lw=1.2)
ax[1].set_xticks(range(3))
ax[1].set_xticklabels(["broad", "barrier", "one well"])
ax[1].set(ylabel=r"$(F[q] - F)\,/\,k_BT$", ylim=(0, max(gaps) + 0.5))
fig.tight_layout()
plt.show()
print("gaps in k_BT:", ", ".join(f"{name}: {g:.2f}" for (name, *_), g in zip(trials, gaps)))
```

Fig. Left: the Boltzmann distribution of a particle in a double well at $k_BT = 0.3$ (gray), and three Gaussian trial distributions. Right: the free energy $F[q] = \langle U\rangle_q - TS[q]$ of each trial, measured from the exact free energy in units of $k_BT$.

- **Every trial lies above the exact free energy.** No distribution can go below it.
- **A better description has a lower free energy.** The broad guess puts probability where the potential is high and pays for it in energy.
- **The best Gaussian sits in one well.** The exact distribution is symmetric, and its best approximation in this family is not.

The lecture answers three questions.

- **How wrong is a trial distribution?** By $k_BT$ times its relative entropy to the Boltzmann distribution.
- **What does mean-field theory approximate?** It is the best distribution in which the units are independent, and its free energy is a bound.
- **Why does the same inequality train machine learning models?** A model with hidden variables has a likelihood that is a partition function.

### The Gibbs-Bogoliubov inequality

Take any normalized distribution $q(x)$ over the states of a system with the energy $E(x)$. Give it an average energy and an entropy, as if it were an equilibrium distribution, and form the free energy of the two.

:::{important} **Gibbs-Bogoliubov inequality**

$$
F[q] \equiv \langle E\rangle_q - TS[q] = F + k_BT\,D(q\,\|\,p) \;\geq\; F
$$

- $q$: the **trial distribution**. $p = e^{-\beta E}/Z$: the Boltzmann distribution. $F = -k_BT\ln Z$: the exact free energy.
- $F[q]$: the **variational free energy**, with $S[q] = -k_B\sum_xq\ln q$.
- $D(q\,\|\,p) = \sum_xq\ln(q/p) \geq 0$: the relative entropy of [Lecture 1.4](../1_stats/Entropy.md). It is zero only for $q = p$.
- **A bound and its error.** Every trial gives a free energy that is too high, by $k_BT$ times its distance from $p$.
- **An optimization.** Lowering $F[q]$ and moving $q$ toward $p$ are the same thing, and neither needs $Z$.
:::

The functional is not new. In [Lecture 6.2](../6_kinetics/02_fokker_planck.md) the same $F[p]$ decreased in time as an ensemble relaxed. There the dynamics chose the distribution, and here we choose it. In [Lecture 4.4](../4_ising/03_MF.md) the trial was the Boltzmann distribution of a Hamiltonian $H_0$ that can be solved, and the bound read $F \leq F_0 + \langle H - H_0\rangle_0$. The dropdown shows that the two forms agree.

:::{tip} **Going further: the inequality from the relative entropy**
:class: dropdown

**Step 1: the relative entropy is never negative.** This is the Gibbs inequality of [Lecture 1.4](../1_stats/Entropy.md):

$$
D(q\,\|\,p) = \sum_xq(x)\ln\frac{q(x)}{p(x)} \;\geq\; 0
$$

**Step 2: insert the Boltzmann distribution**, $\ln p(x) = -\beta E(x) - \ln Z$:

$$
D(q\,\|\,p) = \sum_xq\ln q + \beta\sum_xq\,E + \ln Z
= -\frac{S[q]}{k_B} + \beta\langle E\rangle_q - \beta F
$$

**Step 3: multiply by $k_BT$** and move $F$ to the left:

$$
\langle E\rangle_q - TS[q] = F + k_BT\,D(q\,\|\,p)
$$

**Step 4: the form of Lecture 4.4.** Let the trial be the Boltzmann distribution of another Hamiltonian, $q = e^{-\beta H_0}/Z_0$. Its entropy follows from $F_0 = \langle H_0\rangle_0 - TS_0$:

$$
F[q] = \langle H\rangle_0 - \big(\langle H_0\rangle_0 - F_0\big) = F_0 + \langle H - H_0\rangle_0
$$

- The proof needs nothing about $q$ except that it is normalized. It can be a formula, a simulation of another system, or the output of a neural network.
- The relative entropy has the trial in its first slot. The average is over $q$, so only samples of $q$ and the energy $E$ are needed.
- For a continuous variable the sums are integrals and $S[q]$ is the differential entropy. The inequality is unchanged, since the relative entropy does not depend on the units of $x$.
:::

To use the bound, two things are needed: the average energy under $q$ and the entropy of $q$. The art is to pick a family for which both are easy.

:::{note} **Example: a Gaussian for a quartic well**

A particle moves in the purely quartic well $U(x) = \lambda x^4$, which has no harmonic approximation. Find the best Gaussian trial centered at the origin, and compare its free energy with the exact one, $Z = 2\,\Gamma(\tfrac54)\,(k_BT/\lambda)^{1/4}$.

**Solution.** For a Gaussian of width $\sigma$, $\langle x^4\rangle = 3\sigma^4$ ([Appendix A1](../appendix_a/a1_gaussian.md)) and $S[q] = \tfrac12k_B\ln(2\pi e\sigma^2)$:

$$
F[q] = 3\lambda\sigma^4 - \frac{k_BT}{2}\ln\big(2\pi e\,\sigma^2\big)
\qquad
\frac{\partial F[q]}{\partial\sigma} = 0 \;\Longrightarrow\; \sigma^4 = \frac{k_BT}{12\lambda}
$$

At the minimum $\langle U\rangle_q = k_BT/4$, which is also the exact average, since $\langle x\,dU/dx\rangle = k_BT$ in any confining potential. Both free energies depend on $\lambda$ and $T$ through the same term $-\tfrac14k_BT\ln(k_BT/\lambda)$, and the difference is a pure number:

$$
\frac{F[q] - F}{k_BT} = \frac14 - \frac12\ln(2\pi e) + \frac14\ln12 + \ln\big(2\,\Gamma(\tfrac54)\big) = 0.047
$$

The best Gaussian misses the free energy by 5% of $k_BT$ at every temperature, although $e^{-\beta\lambda x^4}$ is far from a Gaussian.
:::

The small error of the example is not luck. An error in the distribution enters the free energy only at second order.

:::{tip} **Going further: why a free energy is forgiving**
:class: dropdown

**Step 1: a trial close to the truth.** Write $q(x) = p(x)\,[1 + \epsilon\,\phi(x)]$ with a small number $\epsilon$. Normalization requires $\langle\phi\rangle_p = 0$.

**Step 2: expand the relative entropy.** With $\ln(1 + u) = u - u^2/2 + \dots$,

$$
D(q\,\|\,p) = \big\langle(1 + \epsilon\phi)\ln(1 + \epsilon\phi)\big\rangle_p
= \epsilon\langle\phi\rangle_p + \frac{\epsilon^2}{2}\langle\phi^2\rangle_p + O(\epsilon^3)
$$

**Step 3: the first-order term vanishes**, and the gap is quadratic:

$$
F[q] - F = \frac{k_BT}{2}\,\epsilon^2\,\langle\phi^2\rangle_p
$$

**Step 4: any other average is wrong at first order.** For an observable $A$,

$$
\langle A\rangle_q - \langle A\rangle_p = \epsilon\,\langle A\phi\rangle_p
$$

- The free energy is stationary at $q = p$. An error of order $\epsilon$ in the distribution costs only $\epsilon^2$ in the free energy.
- Other averages have no such protection. A variational calculation gives good free energies and poorer structure, like the variational principle of quantum mechanics, which gives good energies and poorer wavefunctions.
- Near $p$ the relative entropy is a quadratic form, the Gaussian regime of Sanov's theorem in [Appendix B1](01_bayes_maxent.md).
:::

The inequality is also more than a trick with logarithms. For a system of many units it is what Laplace's method makes of a partition function.

:::{tip} **Going further: the variational principle from large deviations**
:class: dropdown

Take $N$ units, each with states $a = 1, \dots, K$, and an energy that depends on the configuration only through the fractions $\hat q(a)$ of units in each state, $E = N\,e(\hat q)$. The ideal gas in an external field is of this kind, and so is the Ising model in which every spin interacts with every other.

**Step 1: write $Z$ as an average.** Draw each unit independently and uniformly from its $K$ states. The $K^N$ configurations are then equally likely:

$$
Z = \sum_{\rm configurations}e^{-\beta N e(\hat q)} = K^N\,\big\langle e^{-\beta N e(\hat q)}\big\rangle_{\rm uniform}
$$

**Step 2: count the configurations with a given histogram.** This is Sanov's theorem of [Appendix B1](01_bayes_maxent.md) and [Appendix A6](../appendix_a/a6_large_deviations.md), with the uniform distribution $u$ as the source:

$$
P(\hat q \approx q) \asymp e^{-N D(q\,\|\,u)} \qquad D(q\,\|\,u) = \ln K - \frac{s(q)}{k_B}
$$

Here $s(q) = -k_B\sum_aq(a)\ln q(a)$ is the entropy per unit.

**Step 3: the sum over configurations becomes an integral over histograms**:

$$
Z \asymp \int dq\;\exp\Big\{-N\Big[\beta\,e(q) - \frac{s(q)}{k_B}\Big]\Big\}
$$

**Step 4: Laplace's method** ([Appendix A2](../appendix_a/a2_laplace.md)). For large $N$ the integral is its largest term:

$$
\frac FN = -\frac{k_BT}{N}\ln Z \;\longrightarrow\; \min_q\,\big[e(q) - T\,s(q)\big]
$$

- The right side is the variational free energy of a product distribution in which every unit has the distribution $q$. For these systems the bound becomes an equality as $N \to \infty$.
- The steps are those of [Lecture 3.1](../3_ensembles/nve.md): the most probable macrostate dominates. The entropy $s(q)$ is the rate function of the count, and the minimum of the free energy is the saddle point.
- When the energy depends on which units are neighbors, the histogram of single units is not enough. A product distribution then gives a bound and no more.
- The general statement is a Legendre transform ([Appendix A5](../appendix_a/a5_legendre.md)): $\ln\langle e^{f}\rangle_p = \max_q\,[\langle f\rangle_q - D(q\,\|\,p)]$. The cumulant generating function and the relative entropy are a conjugate pair.
:::

#### A Gaussian trial for a double well

The double well of the opening figure can be solved by a one-dimensional integral, so every statement can be checked. For a Gaussian trial with mean $\mu$ and width $\sigma$ the moments $\langle x^2\rangle = \mu^2 + \sigma^2$ and $\langle x^4\rangle = \mu^4 + 6\mu^2\sigma^2 + 3\sigma^4$ give the free energy in closed form:

$$
F[q] = \mu^4 + 6\mu^2\sigma^2 + 3\sigma^4 - 2(\mu^2 + \sigma^2) + 1 - \frac{k_BT}{2}\ln\big(2\pi e\,\sigma^2\big)
$$

The first five terms are $\langle U\rangle_q$ and the last is $-TS[q]$.

```{code-cell} python
:tags: [hide-input]
kT = 0.5
F, ln_p = exact(kT)
print("  mu   sigma     F[q]    F[q] - F   kT * D(q||p)")
for mu, sigma in [(0.0, 1.0), (0.5, 0.5), (1.0, 0.3), (0.87, 0.29)]:
    print(f"{mu:5.2f} {sigma:6.2f} {F_gauss(mu, sigma, kT):9.4f} {F_gauss(mu, sigma, kT) - F:10.4f}"
          f" {kT * kl(ln_gauss(mu, sigma), ln_p):12.4f}")
print(f"exact F = {F:.4f}")
```

The last two columns agree for every trial. The gap is the relative entropy, computed here by direct integration, and no trial falls below the exact value. Now minimize. The map shows the gap over all Gaussians at $k_BT = 0.3$, where the barrier is $3.3\,k_BT$.

```{code-cell} python
:tags: [hide-input]
# fig: vi_gaussian_trial
# The gap F[q] - F of a Gaussian trial for the double well, over its mean and width, with its three minima
kT = 0.3
F, ln_p = exact(kT)
mu_g = np.linspace(-1.6, 1.6, 321); sg_g = np.linspace(0.08, 1.0, 231)
MU, SG = np.meshgrid(mu_g, sg_g)
gap = (F_gauss(MU, SG, kT) - F) / kT
sols = stationary(kT)
gap_min = [(F_gauss(m, s, kT) - F) / kT for m, s in sols]

fig, ax = plt.subplots(figsize=(6.8, 4.2))
cs = ax.contourf(MU, SG, gap, levels=np.linspace(0, 6, 25), cmap="viridis_r", extend="max")
ax.contour(MU, SG, gap, levels=[0.8, 1.0, 1.4, 2, 3, 4, 5], colors="k", linewidths=0.5, alpha=0.5)
fig.colorbar(cs, ax=ax, label=r"$(F[q] - F)/k_BT = D(q\,\|\,p)$", ticks=range(7))
for (m, s), c in zip(sols, [PURPLE, CARDINAL, CARDINAL]):
    ax.plot(m, s, "o", ms=10, color=c, mec="white", mew=1.6)
ax.annotate(f"one well\n{gap_min[1]:.2f}", sols[1], xytext=(0.6, 0.5), ha="center",
            arrowprops=dict(arrowstyle="-", color="k", lw=0.8))
ax.annotate(f"both wells\n{gap_min[0]:.2f}", sols[0], xytext=(0.0, 0.88), ha="center",
            arrowprops=dict(arrowstyle="-", color="k", lw=0.8))
ax.set(xlabel=r"mean $\mu$", ylabel=r"width $\sigma$")
fig.tight_layout()
plt.show()
print("minima (mu, sigma, gap in kT):", ", ".join(f"({m:.2f}, {s:.2f}, {g:.2f})" for (m, s), g in zip(sols, gap_min)))
```

Fig. The gap $(F[q] - F)/k_BT$ of a Gaussian trial for the double well at $k_BT = 0.3$, against the mean and the width of the Gaussian. The dots are the three minima, labeled with their gaps.

- **No Gaussian reaches zero.** The exact distribution has two peaks and a Gaussian has one.
- **Two equivalent minima sit in one well each.** The Gaussian matches one peak of $p$ and ignores the other. Its gap is $0.74\,k_BT$, close to $k_BT\ln2 = 0.69\,k_BT$: the trial has lost the entropy of choosing between two wells, and little else.
- **A third minimum is centered on the barrier and covers both wells.** It puts probability where $p$ has almost none, and its gap is larger, $1.36\,k_BT$.

The next figure follows the two kinds of minimum as the temperature changes.

```{code-cell} python
:tags: [hide-input]
# fig: vi_branches
# Free energy of the two kinds of Gaussian minimum against temperature, above the exact free energy, and the gap of each
kT_grid = np.linspace(0.05, 1.2, 231)
F_exact = np.array([exact(t)[0] for t in kT_grid])
F_broad = np.array([F_gauss(*stationary(t)[0], t) for t in kT_grid])
F_one = np.array([F_gauss(*stationary(t)[1], t) if t < 2 / 3 else np.nan for t in kT_grid])
kT_star = optimize.brentq(lambda t: F_gauss(*stationary(t)[0], t) - F_gauss(*stationary(t)[1], t), 0.2, 0.66)

fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.9))
ax[0].fill_between(kT_grid, F_exact, -1.2, color="#e9ecef")
ax[0].plot(kT_grid, F_exact, "k-")
ax[0].plot(kT_grid, F_one, color=CARDINAL)
ax[0].plot(kT_grid, F_broad, color=PURPLE)
ax[0].text(0.60, -0.66, "exact $F$", ha="left")
ax[0].text(0.22, 0.09, "one well", color=CARDINAL, ha="left")
ax[0].text(0.80, -0.02, "both wells", color=PURPLE, ha="left")
ax[0].axvline(kT_star, color=GRAY, ls=":", lw=1.4)
ax[0].text(kT_star + 0.02, 0.55, rf"$k_BT^* = {kT_star:.2f}$")
ax[0].text(0.12, -1.0, "no trial reaches here", ha="left")
ax[0].set(xlabel=r"temperature $k_BT$", ylabel="free energy", ylim=(-1.2, 0.7), xlim=(0.05, 1.2))

ax[1].plot(kT_grid, (F_one - F_exact) / kT_grid, color=CARDINAL)
ax[1].plot(kT_grid, (F_broad - F_exact) / kT_grid, color=PURPLE)
ax[1].axhline(np.log(2), color="k", ls="--", lw=1.2)
ax[1].text(1.18, np.log(2) + 0.05, r"$\ln 2$", ha="right")
ax[1].axvline(kT_star, color=GRAY, ls=":", lw=1.4)
ax[1].text(0.2, 0.35, "one well", color=CARDINAL)
ax[1].text(0.53, 1.6, "both wells", color=PURPLE)
ax[1].set(xlabel=r"temperature $k_BT$", ylabel=r"gap $(F[q] - F)/k_BT$", ylim=(0, 2), xlim=(0.05, 1.2))
fig.tight_layout()
plt.show()
print(f"the two branches cross at kT* = {kT_star:.3f}; the one-well branch ends at kT = 2/3")
```

Fig. Left: the free energy of the best Gaussian in one well (red) and of the best Gaussian over both wells (purple) against the temperature, with the exact free energy (black). Right: the gap of each branch in units of $k_BT$.

- **Both branches stay above the exact free energy** at every temperature.
- **Below $k_BT^* = 0.49$ the Gaussian in one well is the better trial.** Its error tends to $k_BT\ln2$ as the wells sharpen.
- **Above it the broad Gaussian wins**, and above $k_BT = 2/3$ the one-well solution no longer exists.
- **The best trial switches from one branch to the other with a kink**, while the exact free energy is smooth.

This is a warning that returns with mean-field theory. **A phase transition in a variational free energy can be a property of the trial family, and not of the system.** One particle in a double well has no phase transition.

The widget shows the same double well and the same family of Gaussians.

```{anywidget} ../widgets/variational_fit.mjs
{"kT": 0.3}
```

- **Drag the dot on the map** to change the mean and the width. The energy and the entropy term add up to $F[q]$, which never drops below the exact free energy. The gap is $k_BT\,D(q\,\|\,p)$.
- **Press descend from different starting points** to find each of the three minima. From the default start the descent ends on the broad Gaussian, which at this temperature is not the lowest.
- **Switch the objective to $D(p\,\|\,q)$** and descend again. The fit that comes out is the subject of a later section.

### Mean-field theory is the best product distribution

For $N$ interacting spins the natural simple family is the **product distribution**, in which every spin is independent of the others:

$$
q(s_1, \dots, s_N) = \prod_{i=1}^Nq_i(s_i) \qquad q_i(s_i) = \frac{1 + m\,s_i}{2} \qquad s_i = \pm1
$$

Each spin points up with the probability $(1 + m)/2$, so $\langle s_i\rangle_q = m$. Take the Ising energy $E = -J\sum_{\langle ij\rangle}s_is_j - h\sum_is_i$ on a lattice where every spin has $c$ neighbors. Lecture 4.4 called this number $q$, a letter that now stands for the trial distribution. Since the spins are independent under $q$, both parts of $F[q]$ are immediate: $\langle s_is_j\rangle_q = m^2$ for each of the $Nc/2$ bonds, and the entropy is $N$ times that of one spin.

:::{important} **Variational free energy of independent spins**

$$
\frac{F[q]}{N} = -\frac{Jc}{2}\,m^2 - hm - T\,s(m) \;\geq\; \frac FN
$$

- $m$: the magnetization per spin, the one parameter of the trial. $c$: the number of neighbors.
- $s(m) = -k_B\big[\tfrac{1+m}{2}\ln\tfrac{1+m}{2} + \tfrac{1-m}{2}\ln\tfrac{1-m}{2}\big]$: the entropy of one spin.
- The minimum is at $m = \tanh\beta(Jcm + h)$, the self-consistent equation of [Lecture 4.4](../4_ising/03_MF.md).
- Nothing is approximated in evaluating $F[q]$. The one approximation is the choice of the family.
:::

In Lecture 4.4 this free energy came from replacing fluctuating spins by their average. The variational reading says what that replacement means. The mean-field free energy is a rigorous upper bound for every $m$ and every temperature, and the self-consistent equation is the condition for the best product distribution. The dropdown derives it for any energy and any number of states per unit.

:::{tip} **Going further: the best factor of a product distribution**
:class: dropdown

Let $q(x_1, \dots, x_N) = \prod_iq_i(x_i)$ for units with any number of states, and any energy $E(x_1, \dots, x_N)$.

**Step 1: single out one factor.** Hold all factors except $q_i$ fixed. The entropy of a product is a sum, and the average energy is linear in $q_i$:

$$
F[q] = \sum_{x_i}q_i(x_i)\,\bar E_i(x_i) + k_BT\sum_{x_i}q_i(x_i)\ln q_i(x_i) + \dots
$$

Here $\bar E_i(x_i) = \langle E\rangle_{j\neq i}$ is the energy averaged over all other units with $x_i$ held fixed, and the dots stand for terms without $q_i$.

**Step 2: this is the free energy of one unit** with the energy levels $\bar E_i(x_i)$. By the Gibbs-Bogoliubov inequality for that single unit, its minimum is the Boltzmann distribution:

$$
q_i(x_i) = \frac{e^{-\beta\bar E_i(x_i)}}{\sum_{x'}e^{-\beta\bar E_i(x')}}
$$

**Step 3: the Ising model.** The terms of the energy that contain $s_i$ are $-s_i\,(J\sum_{j\in{\rm nn}(i)}s_j + h)$. Averaged over the neighbors, with $\langle s_j\rangle = m_j$:

$$
\bar E_i(s_i) = -s_i\Big(J\sum_{j\in{\rm nn}(i)}m_j + h\Big)
$$

A spin in a field has the magnetization

$$
m_i = \tanh\beta\Big(J\sum_{j\in{\rm nn}(i)}m_j + h\Big)
$$

- Every unit has a Boltzmann distribution in the average energy made by the others. This is the mean field.
- Updating one factor at a time can only lower $F[q]$, so the iteration converges. In machine learning it is called coordinate ascent variational inference.
- With the same $m$ on every site the equation is $m = \tanh\beta(Jcm + h)$.
- For the 21 states of a protein position, the same step gives the mean-field equations that [Appendix B4](04_potts_dca.md) inverted to obtain couplings from correlations.
:::

:::{note} **Example: the best product distribution for two spins**

Two spins with the energy $E = -Js_1s_2$ are at the temperature $k_BT = 2J$. Find the best product distribution, its gap, and the correlation $\langle s_1s_2\rangle$ in the exact and in the trial distribution.

**Solution.** Each spin has one neighbor, $c = 1$, and $\beta J = 0.5$. The equation $m = \tanh(0.5\,m)$ has only the solution $m = 0$, so the best product is the uniform distribution over the four states:

$$
\frac{F[q]}{k_BT} = -\ln4 = -1.386
\qquad
\frac{F}{k_BT} = -\ln\big(2e^{0.5} + 2e^{-0.5}\big) = -1.507
$$

The gap is $0.120\,k_BT$. The exact correlation is $\langle s_1s_2\rangle = \tanh0.5 = 0.46$, and the product distribution has none. The free energy is off by 8% and the correlation is missed entirely, as the dropdown on forgiving free energies predicts. Below $k_BT = J$ the equation has solutions with $m \neq 0$: the best product for two spins is magnetized, although the exact distribution never is.
:::

#### How good is the bound?

The inequality says that mean field is never below the exact free energy. It does not say how far above. That is checked against cases with known answers: the infinite chain ($c = 2$) by the transfer matrix of [Lecture 4.1](../4_ising/00_phase_transitions.md), a $4\times4$ periodic square lattice ($c = 4$) by enumerating its $2^{16}$ states, and the complete graph, in which every spin interacts with every other with the strength $J/N$.

```{code-cell} python
:tags: [hide-input]
def s_mix(m):
    """Entropy of one spin with magnetization m, in units of k_B."""
    m = np.clip(m, -1 + 1e-12, 1 - 1e-12)
    return -((1 + m) / 2 * np.log((1 + m) / 2) + (1 - m) / 2 * np.log((1 - m) / 2))

m_grid = np.linspace(0, 1, 4001)[:, None]

def f_meanfield(T, c, J=1.0):
    """Best product distribution on a lattice with c neighbors: minimum over m of F[q]/N, and the minimizer."""
    f = -0.5 * J * c * m_grid**2 - T * s_mix(m_grid)
    return f.min(0), m_grid[f.argmin(0), 0]

def f_chain(T, J=1.0):
    """Exact free energy per spin of the infinite Ising chain at h = 0: -kT ln(2 cosh(J/kT))."""
    return -T * np.log(2 * np.cosh(J / T))

def enumerate_square(L):
    """Energies of all 2^(L*L) states of an L x L periodic Ising lattice (J = 1), and the spins."""
    N = L * L
    s = (((np.arange(2**N)[:, None] >> np.arange(N)) & 1) * 2 - 1).astype(np.int8).reshape(-1, L, L)
    E = -(s * np.roll(s, 1, 1)).sum((1, 2)) - (s * np.roll(s, 1, 2)).sum((1, 2))
    return E.astype(float), s.reshape(-1, N)

E16, s16 = enumerate_square(4)
f_square = lambda T: np.array([-t * special.logsumexp(-E16 / t) / 16 for t in np.atleast_1d(T)])

def f_complete(T, N, J=1.0):
    """Complete graph, E = -(J / 2N) M^2: exact free energy per spin, and the best product distribution."""
    n = np.arange(N + 1); M = 2 * n - N
    lnW = special.gammaln(N + 1) - special.gammaln(n + 1) - special.gammaln(N - n + 1)
    exact_f = np.array([-t * special.logsumexp(lnW + J * M**2 / (2 * N * t)) / N for t in np.atleast_1d(T)])
    trial_f = (-(J / (2 * N)) * (1 + (N - 1) * m_grid**2) - T * s_mix(m_grid)).min(0)
    return exact_f, trial_f

T_grid = np.linspace(0.2, 8, 157)
gap_chain = f_meanfield(T_grid, 2)[0] - f_chain(T_grid)
gap_square = f_meanfield(T_grid, 4)[0] - f_square(T_grid)
print(f"chain:        smallest gap per spin {gap_chain.min():.1e}, largest {gap_chain.max():.3f} J at kT = {T_grid[gap_chain.argmax()]:.2f} J")
print(f"4x4 lattice:  smallest gap per spin {gap_square.min():.1e}, largest {gap_square.max():.3f} J at kT = {T_grid[gap_square.argmax()]:.2f} J")

# the gap is k_B T times the relative entropy: check it state by state on the 4x4 lattice
T0 = 3.0
m0 = f_meanfield(np.array([T0]), 4)[1][0]
ln_p16 = -E16 / T0 - special.logsumexp(-E16 / T0)
n_up = (s16 == 1).sum(1)
ln_q16 = n_up * np.log((1 + m0) / 2) + (16 - n_up) * np.log((1 - m0) / 2)
print(f"4x4 at kT = 3 J, m = {m0:.3f}:  F[q] - F = {16 * (f_meanfield(np.array([T0]), 4)[0][0] - f_square(T0)[0]):.4f} J,"
      f"  kT * D(q||p) = {T0 * np.sum(np.exp(ln_q16) * (ln_q16 - ln_p16)):.4f} J")
for N in (16, 100, 1000):
    ex, tr = f_complete(np.array([1.0]), N)
    print(f"complete graph, N = {N:4d}, at the mean-field T_c: gap per spin {tr[0] - ex[0]:.4f} J")
```

```{code-cell} python
:tags: [hide-input]
# fig: vi_meanfield_bound
# Mean-field free energy against exact results for the Ising chain and a 4 x 4 lattice, and the gap per spin
fig, ax = plt.subplots(1, 2, figsize=(9.6, 4.0))
ax[0].plot(T_grid, f_chain(T_grid), color=TEAL, label="chain, exact")
ax[0].plot(T_grid, f_meanfield(T_grid, 2)[0], "--", color=TEAL, lw=2, label="chain, mean field")
ax[0].plot(T_grid, f_square(T_grid), color=CARDINAL, label=r"$4\times4$, exact")
ax[0].plot(T_grid, f_meanfield(T_grid, 4)[0], "--", color=CARDINAL, lw=2, label=r"$4\times4$, mean field")
ax[0].set(xlabel=r"temperature $k_BT/J$", ylabel=r"free energy per spin $F/NJ$", xlim=(0.2, 8), ylim=(-6, -0.8))
ax[0].legend(loc="lower left")

ax[1].plot(T_grid / 2, gap_chain, color=TEAL)
ax[1].plot(T_grid / 4, gap_square, color=CARDINAL)
ax[1].text(1.22, 0.25, r"$4\times4$ lattice", color=CARDINAL, ha="left")
ax[1].text(1.32, 0.125, "chain", color=TEAL, ha="left")
Tc_grid = np.linspace(0.05, 2, 157)
for N, ls in [(16, "-"), (100, "--"), (1000, ":")]:
    ex, tr = f_complete(Tc_grid, N)
    ax[1].plot(Tc_grid, tr - ex, color="k", ls=ls, lw=1.6, label=f"$N = {N}$")
ax[1].axvline(1, color=GRAY, lw=1)
ax[1].set(xlabel=r"temperature $T/T_c^{\rm MF}$", ylabel=r"gap per spin $(F[q] - F)/NJ$", xlim=(0.05, 2), ylim=(0, 0.42))
ax[1].legend(loc="upper right", fontsize=11, title="complete graph", title_fontsize=11)
fig.tight_layout()
plt.show()
```

Fig. Left: the exact free energy per spin (solid) and the mean-field bound (dashed) for the infinite chain and for a $4\times4$ periodic lattice. Right: the gap per spin against the temperature in units of the mean-field critical temperature $k_BT_c^{\rm MF} = Jc$, for the same two systems and for the complete graph with 16, 100 and 1000 spins.

- **The dashed curves lie above the solid ones everywhere.** The printed check confirms that the gap of the $4\times4$ lattice is $k_BT\,D(q\,\|\,p)$ summed over all 65 536 states.
- **The bound is tight at high temperature**, where the spins are nearly independent, **and at low temperature**, where they are aligned and nothing is left to correlate.
- **It is worst near the mean-field critical temperature**, where correlations between neighbors matter most. The chain has no transition, and the infinite square lattice orders at $2.27\,J$ and not at $4\,J$. The kink that mean field puts at $Jc$ is the trial family changing branch, like the two Gaussians in the double well.
- **It is exact for many neighbors.** On the complete graph each spin feels the sum of $N - 1$ others, and the gap per spin goes to zero as $N$ grows. This is the large deviation result of the dropdown above.

#### The same idea under other names

- **Flory-Huggins theory** ([Lecture 4.5](../4_ising/04_polymers.md)) is the product distribution for a lattice mixture. Each site is occupied independently with the probability $\phi$, and the free energy of mixing is $F[q]$ of that trial.
- **Poisson-Boltzmann theory** ([Lecture 5.3](../5_fluids/03_electrolytes.md)) gives every ion a Boltzmann distribution in the average potential of the others.
- **Hartree-Fock theory** is the quantum relative at zero temperature. The trial wavefunction is one antisymmetrized product of orbitals, the energy is an upper bound, and each electron moves in the average field of the others.
- **Classical density functional theory** of liquids writes the free energy as a functional of the one-particle density and minimizes it.

### Bounding a free energy difference

A trial distribution does not have to be a formula. It can be the Boltzmann distribution of another system that we know how to simulate or solve. Take a reference potential $U_0$ with the free energy $F_0$, and use $p_0 = e^{-\beta U_0}/Z_0$ as the trial for a target potential $U_1$.

:::{important} **A reference system as the trial distribution**

$$
F_1 \;\leq\; F_0 + \langle U_1 - U_0\rangle_0
\qquad\qquad
\langle\Delta U\rangle_1 \;\leq\; \Delta F \;\leq\; \langle\Delta U\rangle_0
$$

- $\Delta U = U_1 - U_0$ and $\Delta F = F_1 - F_0$. The averages are taken in the ensemble of state 0 or of state 1.
- The first inequality is **first-order perturbation theory**, with the added knowledge that it errs on the high side.
- The second follows by exchanging the roles of the two systems. It is the box of [Lecture 5.6](../5_fluids/06_free_energy.md).
- The gaps are $k_BT\,D(p_0\,\|\,p_1)$ above and $k_BT\,D(p_1\,\|\,p_0)$ below.
:::

:::{tip} **Going further: the two gaps, and the second order**
:class: dropdown

**Step 1: state 0 as the trial for state 1.** By step 4 of the first dropdown, with $H = U_1$ and $H_0 = U_0$:

$$
F_0 + \langle\Delta U\rangle_0 = F_1 + k_BT\,D(p_0\,\|\,p_1)
$$

**Step 2: state 1 as the trial for state 0.** Exchange the labels:

$$
F_1 - \langle\Delta U\rangle_1 = F_0 + k_BT\,D(p_1\,\|\,p_0)
$$

**Step 3: the two together.**

$$
\langle\Delta U\rangle_0 - \Delta F = k_BT\,D(p_0\,\|\,p_1)
\qquad
\Delta F - \langle\Delta U\rangle_1 = k_BT\,D(p_1\,\|\,p_0)
$$

**Step 4: the size of the gap.** Zwanzig's formula of Lecture 5.6 is exact, $e^{-\beta\Delta F} = \langle e^{-\beta\Delta U}\rangle_0$. Its expansion in cumulants ([Lecture 1.3](../1_stats/RandomWalk.md)) begins

$$
\Delta F = \langle\Delta U\rangle_0 - \frac{\beta}{2}\Big[\langle\Delta U^2\rangle_0 - \langle\Delta U\rangle_0^2\Big] + \dots
$$

- To second order the upper gap is half the variance of $\Delta U$ in the reference ensemble, divided by $k_BT$. A good reference is one in which the energy difference fluctuates little.
- The bound is what remains of Zwanzig's formula after Jensen's inequality, $\langle e^{y}\rangle \geq e^{\langle y\rangle}$.
- If the potential is switched from $U_0$ to $U_1$ instantaneously, the work on a configuration is $\Delta U(x)$. The upper bound is then $\langle W\rangle \geq \Delta F$ of [Lecture 6.6](../6_kinetics/06_fluctuation_theorems.md) for the fastest possible process, and Zwanzig's formula is the Jarzynski equality for it.
:::

:::{note} **Example: moving a harmonic well**

A particle in the well $U_0 = \tfrac12kx^2$ has the thermal width $\sigma = \sqrt{k_BT/k}$. The well is moved by the distance $a$, $U_1 = \tfrac12k(x - a)^2$. Find the two bounds on $\Delta F$ for $a = 2\sigma$ and $a = 4\sigma$.

**Solution.** Moving a well does not change its partition function, so $\Delta F = 0$. The energy difference is $\Delta U = \tfrac12ka^2 - kax$. With $\langle x\rangle_0 = 0$ and $\langle x\rangle_1 = a$:

$$
\langle\Delta U\rangle_0 = +\frac12ka^2
\qquad
\langle\Delta U\rangle_1 = -\frac12ka^2
\qquad
\frac{ka^2}{2k_BT} = \frac{a^2}{2\sigma^2}
$$

For $a = 2\sigma$ the bounds are $-2\,k_BT \leq \Delta F \leq 2\,k_BT$, and for $a = 4\sigma$ they are $\pm8\,k_BT$. Both gaps equal the relative entropy of two Gaussians of equal width whose centers are $a$ apart. The bounds are useful only while the two ensembles overlap.
:::

A harmonic oscillator with a quartic perturbation tests the bounds on a case without a formula: $U_0 = \tfrac12x^2$ and $U_1 = \tfrac12x^2 + \lambda x^4$ at $k_BT = 1$. The upper bound is $\langle\lambda x^4\rangle_0 = 3\lambda$, a straight line in $\lambda$.

```{code-cell} python
:tags: [hide-input]
kT = 1.0
xs = np.linspace(-8, 8, 16001); dxs = xs[1] - xs[0]
rng = np.random.default_rng(3)

def bounds(lam, n_samples=2000):
    """Exact free energy difference, the two bounds by quadrature, and the same bounds from samples."""
    U0, U1 = 0.5 * xs**2, 0.5 * xs**2 + lam * xs**4
    p0 = np.exp(-U0 / kT); Z0 = p0.sum() * dxs; p0 /= Z0
    p1 = np.exp(-U1 / kT); Z1 = p1.sum() * dxs; p1 /= Z1
    dF = -kT * np.log(Z1 / Z0)
    upper = (p0 * (U1 - U0)).sum() * dxs                        # <dU>_0
    lower = (p1 * (U1 - U0)).sum() * dxs                        # <dU>_1
    x0 = rng.normal(0, np.sqrt(kT), n_samples)
    x1 = rng.choice(xs, n_samples, p=p1 * dxs / (p1.sum() * dxs))
    return dF, lower, upper, lam * np.mean(x1**4), lam * np.mean(x0**4)

def best_gaussian(lam):
    """Optimized reference: minimize F[q] over the width of a Gaussian trial, relative to F_0."""
    F_q = lambda s: 0.5 * s**2 + 3 * lam * s**4 - 0.5 * kT * np.log(2 * np.pi * np.e * s**2)
    s = optimize.minimize_scalar(F_q, bounds=(0.05, 3), method="bounded").x
    return F_q(s) + 0.5 * kT * np.log(2 * np.pi * kT)

lams = np.linspace(0, 1, 41)
res = np.array([bounds(l) for l in lams])
best = np.array([best_gaussian(l) for l in lams])
print("lambda   <dU>_1     dF     <dU>_0   best Gaussian")
for l in [0.05, 0.2, 0.5, 1.0]:
    dF, lo, up, _, _ = bounds(l)
    print(f"{l:5.2f} {lo:8.4f} {dF:8.4f} {up:8.4f} {best_gaussian(l):10.4f}")
print(f"largest error of the optimized Gaussian for lambda up to 1: {np.max(best - res[:, 0]):.3f} kT")
```

```{code-cell} python
:tags: [hide-input]
# fig: vi_perturbation
# Two bounds on the free energy of a quartic perturbation of a harmonic well, and the bound from an optimized Gaussian reference
fig, ax = plt.subplots(figsize=(6.8, 4.2))
ax.fill_between(lams, res[:, 1], np.minimum(res[:, 2], 1.5), color="#e9ecef")
ax.plot(lams, res[:, 2], color=CARDINAL)
ax.plot(lams, best, color=ORANGE)
ax.plot(lams, res[:, 0], "k-")
ax.plot(lams, res[:, 1], color=TEAL)
ax.plot(lams[2::4], res[2::4, 4], "o", color=CARDINAL, mfc="white")
ax.plot(lams[2::4], res[2::4, 3], "o", color=TEAL, mfc="white")
ax.text(0.33, 1.3, r"$\langle\Delta U\rangle_0 = 3\lambda$", color=CARDINAL, ha="right")
ax.text(0.98, 0.57, "optimized Gaussian", color=ORANGE, ha="right")
ax.text(0.50, 0.255, r"exact $\Delta F$", ha="center")
ax.text(0.98, 0.27, r"$\langle\Delta U\rangle_1$", color=TEAL, ha="right")
ax.set(xlabel=r"strength of the perturbation $\lambda$", ylabel=r"free energy difference $/\,k_BT$", xlim=(0, 1), ylim=(0, 1.5))
fig.tight_layout()
plt.show()
```

Fig. The free energy difference between a harmonic well and the same well with the added term $\lambda x^4$ (black), the upper bound from the harmonic ensemble (red) and the lower bound from the perturbed ensemble (teal). Circles: the same two averages from 2000 samples of each ensemble. Orange: the upper bound from a Gaussian reference whose width is optimized.

- **The exact $\Delta F$ lies between the two averages** at every $\lambda$. Two short simulations bracket the answer.
- **For a weak perturbation the bounds are close**, and first-order perturbation theory works.
- **As $\lambda$ grows the fixed reference becomes a poor trial.** The harmonic ensemble visits large $|x|$, where the quartic term is enormous, and the upper bound runs away. Its estimate from samples becomes noisy, since a few rare configurations dominate the average.
- **The remedy is to optimize the reference.** Letting the width of the Gaussian adjust to the perturbed well brings the bound to within $0.03\,k_BT$ of the exact answer over the whole range.

This is how the perturbation theories of liquids work. In [Lecture 5.2](../5_fluids/02_liquids.md) the free energy of a liquid was that of a hard-sphere fluid plus the average attraction in it, an upper bound of this kind. The better theories choose the diameter of the hard spheres by minimizing the bound.

### The same inequality in inference

Change the vocabulary, and the Gibbs-Bogoliubov inequality becomes the central tool of probabilistic machine learning.

Suppose we have observed data $x$, and a model explains them through **hidden variables** $z$ that were not observed: which conformational state a molecule was in when it was measured, or which cluster a data point belongs to. The model specifies a joint probability $p(x, z\mid\theta)$ with parameters $\theta$. The probability of the data alone is a sum over everything hidden,

$$
p(x\mid\theta) = \sum_zp(x, z\mid\theta)
$$

and this sum is a partition function. Hold the data fixed, define an energy over the hidden variables, and set $k_BT = 1$.

| Statistical mechanics | Inference with hidden variables |
|:---|:---|
| microstate $x$ | hidden variables $z$ |
| energy $E(x)$ | $-\ln p(x, z\mid\theta)$ |
| partition function $Z$ | likelihood of the data $p(x\mid\theta)$ |
| free energy $-k_BT\ln Z$ | $-\ln p(x\mid\theta)$ |
| Boltzmann distribution | posterior $p(z\mid x, \theta)$ |
| trial distribution $q$ | approximate posterior $q(z)$ |

Fitting $\theta$ by maximum likelihood ([Appendix B1](01_bayes_maxent.md)) means minimizing a free energy, and for most models of interest that free energy is as hard to compute as any other. The inequality applies unchanged.

:::{important} **Evidence lower bound**

$$
\ln p(x\mid\theta) \;\geq\; \big\langle\ln p(x, z\mid\theta)\big\rangle_q + S[q] \;=\; -F[q, \theta]
$$

- $x$: the data. $z$: the hidden variables. $\theta$: the parameters. $q(z)$: any trial distribution over the hidden variables.
- The right side is the **evidence lower bound**, or ELBO. It is minus the variational free energy, with $S[q] = -\sum_zq\ln q$.
- The gap is $D\big(q(z)\,\|\,p(z\mid x, \theta)\big)$, the distance of the trial from the posterior.
- Machine learning maximizes the ELBO, and a physicist minimizes $F[q, \theta] = \langle E\rangle_q - S[q]$. It is one function with two signs.
:::

**Variational inference** is the practice of choosing a family for $q$ that can be handled and minimizing $F$ over it. An intractable sum is replaced by an optimization.

#### The EM algorithm as coordinate descent

The free energy $F[q, \theta]$ depends on two things, the trial distribution and the parameters. The **expectation-maximization** algorithm, or EM, lowers it by alternating between them.

- **E-step:** with $\theta$ fixed, minimize over $q$. If the posterior can be computed, set $q(z) = p(z\mid x, \theta)$. The gap closes, and $F$ touches the floor $-\ln p(x\mid\theta)$.
- **M-step:** with $q$ fixed, minimize over $\theta$. Only the energy term $\langle-\ln p(x, z\mid\theta)\rangle_q$ depends on $\theta$, and for many models its minimum is a formula. The floor itself moves, and a gap reopens.

Neither step can raise $F$. The standard example is a **Gaussian mixture**: each of $M$ data points $x_i$ was drawn from one of $K$ Gaussians, and the hidden variable $z_i$ says which. In physical terms each data point is a unit with $K$ states, and the energy $-\ln[\pi_k\,\mathcal N(x_i\mid\mu_k, \sigma_k)]$ in state $k$. The units do not interact, so the posterior is a product of Boltzmann distributions of single units, the **responsibilities** $r_{ik}$, and the E-step is exact.

:::{tip} **Going further: the two steps for a Gaussian mixture**
:class: dropdown

The parameters are the fractions $\pi_k$, the means $\mu_k$ and the widths $\sigma_k$ of the $K$ components.

**Step 1: the energy.** For one data point in component $k$,

$$
E_{ik} = -\ln\pi_k + \ln\big(\sqrt{2\pi}\,\sigma_k\big) + \frac{(x_i - \mu_k)^2}{2\sigma_k^2}
$$

**Step 2: the E-step.** The data points are independent units, and the Boltzmann distribution of each at $k_BT = 1$ is

$$
r_{ik} = \frac{e^{-E_{ik}}}{\sum_{k'}e^{-E_{ik'}}} = \frac{\pi_k\,\mathcal N(x_i\mid\mu_k, \sigma_k)}{\sum_{k'}\pi_{k'}\,\mathcal N(x_i\mid\mu_{k'}, \sigma_{k'})}
$$

**Step 3: the M-step.** With the $r_{ik}$ fixed, minimize $\sum_{ik}r_{ik}E_{ik}$. The derivative with respect to $\mu_k$ is $-\sum_ir_{ik}(x_i - \mu_k)/\sigma_k^2$, and it vanishes at the weighted mean. The width follows in the same way:

$$
\mu_k = \frac{\sum_ir_{ik}\,x_i}{\sum_ir_{ik}}
\qquad
\sigma_k^2 = \frac{\sum_ir_{ik}\,(x_i - \mu_k)^2}{\sum_ir_{ik}}
$$

**Step 4: the fractions** must add up to one. With a Lagrange multiplier for the constraint,

$$
\pi_k = \frac1M\sum_ir_{ik}
$$

- Each formula is the maximum likelihood estimate of Appendix B1 for one Gaussian, with every data point counted by the fraction $r_{ik}$ that belongs to the component.
- The entropy of $q$ does not depend on $\theta$, so the M-step sees the energy alone.
- After the E-step, $F = -\sum_i\ln\sum_k\pi_k\,\mathcal N(x_i\mid\mu_k, \sigma_k)$, minus the log-likelihood of the mixture.
:::

:::{note} **Example: the responsibility of one data point**

A mixture has two components of equal weight and unit width, centered at $\mu = -1$ and $\mu = +1$. Find the responsibility of the right component for a data point at $x = 0.5$, and the position at which it reaches 0.95.

**Solution.** The weights and the widths cancel in the ratio, and the energies differ by

$$
E_- - E_+ = \frac{(x + 1)^2 - (x - 1)^2}{2} = 2x
\qquad
r_+ = \frac{1}{1 + e^{-2x}}
$$

The data point is a two-level system of [Lecture 3.2](../3_ensembles/nvt.md) with the level spacing $2x$ at $k_BT = 1$. At $x = 0.5$, $r_+ = 1/(1 + e^{-1}) = 0.73$: the point belongs to the right component by 73% and to the left by 27%. For $r_+ = 0.95$, $2x = \ln19$ and $x = 1.47$. Points between the centers are shared, and each center is pulled toward them in the M-step.
:::

```{code-cell} python
:tags: [hide-input]
from scipy.special import logsumexp

def log_joint(data, pi, mu, sig):
    """ln[pi_k N(x_i | mu_k, sig_k)]: minus the energy of 'point i belongs to component k', shape (M, K)."""
    return np.log(pi) - 0.5 * np.log(2 * np.pi * sig**2) - (data[:, None] - mu)**2 / (2 * sig**2)

def free_energy(r, lj):
    """F[q, theta] = <E>_q - S[q] with kT = 1; r are the trial probabilities q(z_i = k)."""
    return -(r * lj).sum() + (r * np.log(r + 1e-300)).sum()

def e_step(lj):
    """q = posterior: the Boltzmann populations of the K states of each data point."""
    return np.exp(lj - logsumexp(lj, axis=1, keepdims=True))

def m_step(data, r):
    """Minimize <E>_q over the parameters with q fixed: weighted fractions, means and widths."""
    n = r.sum(0)
    mu = (r * data[:, None]).sum(0) / n
    sig = np.sqrt((r * (data[:, None] - mu)**2).sum(0) / n)
    return n / len(data), mu, sig

# data: 500 points from three Gaussians
rng = np.random.default_rng(11)
true = dict(pi=np.array([0.30, 0.45, 0.25]), mu=np.array([-3.0, 0.0, 3.5]), sig=np.array([0.5, 0.7, 0.6]))
comp = rng.choice(3, 500, p=true["pi"])
data = rng.normal(true["mu"][comp], true["sig"][comp])

theta = (np.ones(3) / 3, np.array([-1.5, 0.2, 1.0]), np.ones(3))          # a poor starting guess
history, floor, snapshots = [], [], {}
for it in range(60):
    lj = log_joint(data, *theta)
    r = e_step(lj)                                                         # E-step
    history.append(free_energy(r, lj)); floor.append(-logsumexp(lj, axis=1).sum())
    if it in (0, 3): snapshots[it] = theta
    theta = m_step(data, r)                                                # M-step
    history.append(free_energy(r, log_joint(data, *theta)))
history, floor = np.array(history) / len(data), np.array(floor) / len(data)

print("after each E-step F equals -ln p(x):", np.allclose(history[0::2], floor))
print("F never increases:                  ", np.all(np.diff(history) <= 1e-12))
print(f"free energy per data point: start {history[0]:.3f}, converged {floor[-1]:.3f}")
print("fitted fractions:", np.round(theta[0], 3), " means:", np.round(theta[1], 2), " widths:", np.round(theta[2], 2))
```

```{code-cell} python
:tags: [hide-input]
# fig: vi_em
# EM for a mixture of three Gaussians: the fit at three stages, and the free energy after every half step
fig, ax = plt.subplots(1, 2, figsize=(9.6, 4.0))
xx = np.linspace(-5.5, 6, 500)
ax[0].hist(data, bins=45, density=True, color="#dee2e6")
for th, c, lab in [(snapshots[0], ORANGE, "start"), (snapshots[3], TEAL, "3 iterations"), (theta, CARDINAL, "converged")]:
    pi_, mu_, sig_ = th
    dens = (pi_ * np.exp(-(xx[:, None] - mu_)**2 / (2 * sig_**2)) / np.sqrt(2 * np.pi * sig_**2)).sum(1)
    ax[0].plot(xx, dens, color=c, label=lab)
ax[0].set(xlabel="$x$", ylabel="probability density", ylim=(0, 0.42))
ax[0].legend(loc="upper left", fontsize=11)

n_show = 13
half = np.arange(2 * n_show) / 2
ax[1].step(half, history[:2 * n_show], where="post", color=CARDINAL, lw=2)
ax[1].plot(np.arange(n_show), floor[:n_show], "ko", label="after an E-step")
ax[1].plot(np.arange(n_show) + 0.5, history[1:2 * n_show:2], "o", mfc="white", color=CARDINAL, label="after an M-step")
ax[1].axhline(floor[-1], color=GRAY, ls=":", lw=1.4)
ax[1].text(0.75, history[1] + 0.075, f"from {history[0]:.2f}", ha="left")
ax[1].set(xlabel="EM iteration", ylabel="free energy per data point", ylim=(floor[-1] - 0.03, history[1] + 0.1), xlim=(-0.4, n_show))
ax[1].legend(loc="upper right", fontsize=11)
fig.tight_layout()
plt.show()
```

Fig. EM for 500 data points drawn from three Gaussians. Left: the histogram of the data and the fitted mixture at the start, after three iterations and at convergence. Right: the free energy per data point after every half step. Filled circles are on the floor $-\ln p(x\mid\theta)$, and the dotted line is its converged value.

- **The staircase is the algorithm.** Each M-step lowers $F$ along the parameters (open circles). Each E-step lowers it along $q$ until it rests on the floor (filled circles), and the floor has moved down because the parameters improved.
- **The likelihood of the data never gets worse.** That is the reason for the popularity of EM: no step size, and no step in the wrong direction.
- **The responsibilities are soft assignments**, Boltzmann populations at $k_BT = 1$. In the limit of zero temperature each point goes entirely to its nearest component, and EM turns into the $k$-means clustering algorithm.
- **The E-step was exact because the hidden variables do not interact.** When they do, as in a Boltzmann machine with couplings among its hidden units, the posterior is as hard as an Ising model. The restricted machine of [Appendix B3](03_boltzmann_machines.md) left those couplings out for this reason. The E-step is then a minimization over product distributions: mean-field theory used as an algorithm.

### Two directions of the relative entropy

The relative entropy is not symmetric ([Lecture 1.4](../1_stats/Entropy.md)), and a trial distribution can stand in either slot. The two choices lead to different fits.

:::{important} **Two ways to fit a distribution**

$$
\min_q\,D(q\,\|\,p) = \min_q\Big\langle\ln\frac qp\Big\rangle_q
\qquad\qquad
\min_q\,D(p\,\|\,q) = \min_q\Big\langle\ln\frac pq\Big\rangle_p
$$

- **Left: the variational free energy.** The average is over the trial. It needs samples of $q$ and the energy of $p$, and not its normalization.
- It is infinite if $q$ puts probability where $p$ has none. The fit stays out of such regions: it is **mode-seeking**, and too narrow.
- **Right: maximum likelihood.** The average is over the target. It needs samples of $p$, which are the data.
- It is infinite if $q$ misses a region where $p$ has probability. The fit covers everything: it is **mass-covering**, and too broad.
:::

The right side is what every fit of Appendices B1 to B4 minimized, with the histogram of the data in the first slot. Its minimum can be stated in general.

:::{tip} **Going further: the mass-covering fit matches moments**
:class: dropdown

Let the trial belong to an exponential family, $q_\theta(x) = e^{\theta\cdot\phi(x)}/Z(\theta)$, with quantities $\phi_a(x)$ in the exponent. Gaussians, product distributions and the Ising and Potts models are of this form.

**Step 1: only one term depends on $\theta$.**

$$
D(p\,\|\,q_\theta) = -S[p] - \theta\cdot\langle\phi\rangle_p + \ln Z(\theta)
$$

in units of $k_B$ for the entropy.

**Step 2: differentiate.** The derivative of $\ln Z$ is an average over the trial:

$$
\frac{\partial D}{\partial\theta_a} = \langle\phi_a\rangle_{q_\theta} - \langle\phi_a\rangle_p
$$

**Step 3: the minimum** is where the trial has the averages of the target:

$$
\langle\phi_a\rangle_{q_\theta} = \langle\phi_a\rangle_p
$$

- For a Gaussian the quantities are $x$ and $x^2$. The best Gaussian has the mean and the variance of $p$, whatever the shape of $p$.
- For a product distribution the quantities belong to single units. The best product has the exact marginals of $p$.
- This is the learning rule of [Appendix B3](03_boltzmann_machines.md), data average minus model average, and the maximum entropy principle of [Appendix B1](01_bayes_maxent.md) read backward.
- The second derivative is the covariance matrix of $\phi$, so this direction has one minimum. The other direction can have several, as the double well showed.
:::

Back to the double well at $k_BT = 0.3$, with the fits of both directions side by side.

```{code-cell} python
:tags: [hide-input]
kT = 0.3
F, ln_p = exact(kT)
p = np.exp(ln_p)
both_wells, one_well = stationary(kT)[:2]                       # the two kinds of minimum of D(q || p)

# the other direction: the Gaussian with the mean and the variance of p
moments = (np.sum(x * p) * dx, np.sqrt(np.sum(x**2 * p) * dx))

print("fit                          mu    sigma   D(q||p)   D(p||q)")
for name, (mu, s) in [("D(q||p), one well  ", one_well), ("D(q||p), both wells", both_wells), ("D(p||q), moments   ", moments)]:
    print(f"{name}       {mu:6.3f} {s:6.3f} {kl(ln_gauss(mu, s), ln_p):8.3f} {kl(ln_p, ln_gauss(mu, s)):9.3f}")
```

```{code-cell} python
:tags: [hide-input]
# fig: vi_two_kl
# Gaussian fits to the Boltzmann distribution of the double well in the two directions of the relative entropy
fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.8), sharey=True)
for a in ax:
    a.fill_between(x, p, color="#dee2e6")
    a.set(xlim=(-2.6, 2.6), ylim=(0, 2.3), xlabel="position $x$")
ax[0].plot(x, gauss(*one_well), color=CARDINAL)
ax[0].plot(x, gauss(*both_wells), color=PURPLE, ls="--", lw=1.8)
ax[0].text(-2.5, 2.1, r"minimize $D(q\,\|\,p)$", ha="left")
ax[0].text(1.25, 1.75, "best", color=CARDINAL, ha="left")
ax[0].text(0.0, 0.75, "second\nminimum", color=PURPLE, ha="center", fontsize=11)
ax[0].set(ylabel="probability density")
ax[1].plot(x, gauss(*moments), color=TEAL)
ax[1].text(-2.5, 2.1, r"minimize $D(p\,\|\,q)$", ha="left")
ax[1].text(0.0, 0.55, "mean and variance of $p$", color=TEAL, ha="center", fontsize=11)
fig.tight_layout()
plt.show()
```

Fig. The Boltzmann distribution of the double well at $k_BT = 0.3$ (gray) and its Gaussian fits. Left: the two kinds of minimum of $D(q\,\|\,p)$. Right: the minimum of $D(p\,\|\,q)$.

- **The one-well Gaussian describes half of $p$ very well** and gives almost no probability to the other half. Its $D(p\,\|\,q)$ is enormous.
- **The moment-matched Gaussian has the right mean and variance** and puts its maximum on the barrier top, the least likely place between the wells.
- **Neither is wrong, and they answer different questions.** A sampler built on the first never visits the second well. A model built on the second generates configurations that the system almost never adopts.

#### Product distributions underestimate fluctuations

The mode-seeking direction has a second consequence, which matters for mean-field theory. Fit a product of two independent Gaussians to a correlated Gaussian with unit variances and the correlation coefficient $\rho$. Both minimizations can be done by hand (Problem 4).

- Minimizing $D(q\,\|\,p)$ gives each factor the **conditional** variance, $1 - \rho^2$: the spread of one variable when the other is held fixed.
- Minimizing $D(p\,\|\,q)$ gives each factor the **marginal** variance, 1: the true spread of each variable.

```{code-cell} python
:tags: [hide-input]
rho = 0.9
Sigma = np.array([[1, rho], [rho, 1]])

def kl_gauss2(S_a, S_b):
    """D(N(0, S_a) || N(0, S_b)) for two-dimensional Gaussians."""
    return 0.5 * (np.trace(np.linalg.solve(S_b, S_a)) - 2 + np.log(np.linalg.det(S_b) / np.linalg.det(S_a)))

rev = optimize.minimize(lambda v: kl_gauss2(np.diag(np.exp(v)), Sigma), [0.0, 0.0])
fwd = optimize.minimize(lambda v: kl_gauss2(Sigma, np.diag(np.exp(v))), [0.0, 0.0])
print(f"minimize D(q||p): variances {np.round(np.exp(rev.x), 4)}   (1 - rho^2 = {1 - rho**2:.4f}),  D = {rev.fun:.3f}")
print(f"minimize D(p||q): variances {np.round(np.exp(fwd.x), 4)}   (marginal variance = 1),  D = {fwd.fun:.3f}")
print(f"mutual information of the two variables: {-0.5 * np.log(1 - rho**2):.3f}")
```

```{code-cell} python
:tags: [hide-input]
# fig: vi_factorized
# A product of two Gaussians fitted to a correlated Gaussian in the two directions of the relative entropy
from matplotlib.patches import Ellipse

def ellipse(ax, S, **kw):
    """Contours of a Gaussian with covariance S at one and two standard deviations."""
    vals, vecs = np.linalg.eigh(S)
    ang = np.degrees(np.arctan2(vecs[1, 1], vecs[0, 1]))
    for n in (1, 2):
        ax.add_patch(Ellipse((0, 0), 2 * n * np.sqrt(vals[1]), 2 * n * np.sqrt(vals[0]), angle=ang, fill=False, **kw))

fig, ax = plt.subplots(1, 2, figsize=(8.4, 4.2), sharey=True)
labels = [r"minimize $D(q\,\|\,p)$", r"minimize $D(p\,\|\,q)$"]
for a, v, c, lab in zip(ax, [rev.x, fwd.x], [CARDINAL, TEAL], labels):
    ellipse(a, Sigma, color="k", lw=1.4)
    ellipse(a, np.diag(np.exp(v)), color=c, lw=2.4)
    a.text(-2.65, 2.35, lab, ha="left")
    a.set(xlim=(-2.8, 2.8), ylim=(-2.8, 2.8), aspect="equal", xlabel="$x_1$")
ax[0].set_ylabel("$x_2$")
fig.tight_layout()
plt.show()
```

Fig. A correlated Gaussian with $\rho = 0.9$ (black) and the best product of two Gaussians (color), with contours at one and two standard deviations. Left: the variational fit. Right: the maximum likelihood fit.

- **The variational fit sits inside the target.** It reports a spread of $\sqrt{1 - \rho^2} = 0.44$ where the truth is 1.
- **The maximum likelihood fit has the right widths** and covers regions that the target never visits.
- **Both miss by the same amount**, 0.83, which is the mutual information of the two variables: what is lost by treating them as independent.

This is the general weakness of mean-field methods, in physics and in machine learning. By dropping correlations they **underestimate fluctuations** and report too much certainty. It is the defect that makes mean-field theory overestimate the tendency of spins to order.

### Variational autoencoders

The EM algorithm computes a trial distribution for every data point, and it needs the posterior as a formula. Modern generative models keep the free energy and replace both ingredients by neural networks. A **variational autoencoder**, or VAE, has two parts.

- A **decoder** $p_\theta(x\mid z)$: a network that turns a hidden vector $z$ of few dimensions, drawn from a simple prior $p(z)$ such as a unit Gaussian, into a distribution over data.
- An **encoder** $q_\phi(z\mid x)$: a second network that takes a data point and returns the mean and the width of a Gaussian trial distribution over $z$.

One encoder serves all data points. This is called **amortized** inference: instead of solving a minimization for each $x$, the encoder learns to return its solution. Both networks are trained by minimizing one variational free energy, averaged over the data.

:::{important} **The free energy of a variational autoencoder**

$$
-F[\phi, \theta] = \big\langle\ln p_\theta(x\mid z)\big\rangle_{q_\phi(z\mid x)} - D\big(q_\phi(z\mid x)\,\|\,p(z)\big) \;\leq\; \ln p_\theta(x)
$$

- $\theta$: the parameters of the decoder. $\phi$: the parameters of the encoder.
- First term, the **reconstruction**: a hidden vector drawn from the encoder should decode back to the data point.
- Second term, the **cost of encoding**: the encoder should stay close to the prior. It is zero if the encoder ignores the data.
- The gap is $D\big(q_\phi(z\mid x)\,\|\,p_\theta(z\mid x)\big)$, the distance of the encoder from the true posterior.
:::

:::{tip} **Going further: the two terms, and the reparameterization trick**
:class: dropdown

**Step 1: split the joint probability** in the evidence lower bound, $\ln p_\theta(x, z) = \ln p_\theta(x\mid z) + \ln p(z)$:

$$
\begin{aligned}
-F &= \big\langle\ln p_\theta(x\mid z)\big\rangle_q + \big\langle\ln p(z)\big\rangle_q + S[q] \\
&= \big\langle\ln p_\theta(x\mid z)\big\rangle_q - D\big(q\,\|\,p(z)\big)
\end{aligned}
$$

**Step 2: the cost of encoding is a formula** for a Gaussian encoder $\mathcal N(\mu, s^2)$ and a unit Gaussian prior, in each dimension of $z$:

$$
D\big(\mathcal N(\mu, s^2)\,\|\,\mathcal N(0, 1)\big) = \frac12\big(\mu^2 + s^2 - 1 - \ln s^2\big)
$$

**Step 3: the reconstruction is an average over $q_\phi$**, and its gradient with respect to $\phi$ is the difficulty, since $\phi$ sits in the distribution that is averaged over. Write a sample as

$$
z = \mu_\phi(x) + s_\phi(x)\,\epsilon \qquad \epsilon \sim \mathcal N(0, 1)
$$

**Step 4: the randomness no longer depends on the parameters**, and the derivative passes through the sample:

$$
\frac{\partial}{\partial\phi}\big\langle f(z)\big\rangle_{q_\phi} = \Big\langle\frac{\partial f}{\partial z}\,\frac{\partial(\mu_\phi + s_\phi\epsilon)}{\partial\phi}\Big\rangle_\epsilon
$$

- One sample of $\epsilon$ per data point gives an unbiased estimate of the gradient. The noise of the estimate is part of the training.
- This is the $D(q\,\|\,p)$ direction for the encoder, with samples drawn from the trial. For the decoder it is maximum likelihood, the other direction.
- The same change of variables, a sample written as a function of noise, is the basis of the normalizing flows of [Appendix B8](08_normalizing_flows.md).
:::

The smallest example has a formula for every step. The data are points in a plane that lie near a line. The decoder is linear, $p_\theta(x\mid z) = \mathcal N(x\mid\mathbf w z + \mathbf b, \sigma^2)$ with one hidden coordinate $z$, and the encoder is linear as well, $q_\phi(z\mid x) = \mathcal N(z\mid\mathbf a\cdot x + c, s^2)$. For this model the exact $\ln p_\theta(x)$ is known, so the bound can be watched during training.

```{code-cell} python
:tags: [hide-input]
rng = np.random.default_rng(5)
M = 500
w_true, b_true, sig_true = np.array([1.6, 0.9]), np.array([1.0, -0.5]), 0.4
X = rng.normal(size=M)[:, None] * w_true + b_true + sig_true * rng.normal(size=(M, 2))

def log_evidence(w, b, s2):
    """Exact ln p(x) per data point: with a linear decoder x is a Gaussian with covariance w w^T + s2."""
    S = np.outer(w, w) + s2 * np.eye(2); d = X - b
    return -0.5 * (np.einsum("ni,ij,nj->n", d, np.linalg.inv(S), d) + np.log(np.linalg.det(S)) + 2 * np.log(2 * np.pi)).mean()

def free_energy_vae(th):
    """Variational free energy per data point, with the average over the encoder done exactly."""
    w, b, s2 = th["w"], th["b"], np.exp(2 * th["ln_sigma"])
    mu, t2 = X @ th["a"] + th["c"], np.exp(2 * th["ln_s"])
    r = X - b - mu[:, None] * w
    reconstruction = -np.log(2 * np.pi * s2) - ((r**2).sum(1) + t2 * (w @ w)) / (2 * s2)
    encoding = 0.5 * (mu**2 + t2 - 1 - np.log(t2))
    return -(reconstruction - encoding).mean()

def gradients(th, eps):
    """Gradient of -F from one sample z = mu + s eps per data point: the reparameterization trick."""
    w, b, s2 = th["w"], th["b"], np.exp(2 * th["ln_sigma"])
    mu, s = X @ th["a"] + th["c"], np.exp(th["ln_s"])
    z = mu + s * eps
    r = X - b - z[:, None] * w                                   # error of the reconstruction
    dz = (r @ w) / s2                                            # derivative of ln p(x | z) with respect to z
    dmu = dz - mu
    return dict(w=(r * z[:, None]).mean(0) / s2, b=r.mean(0) / s2, ln_sigma=(-2 + (r**2).sum(1) / s2).mean(),
                a=(dmu[:, None] * X).mean(0), c=dmu.mean(), ln_s=(dz * s * eps - s**2 + 1).mean())

th = dict(w=np.array([0.3, -0.3]), b=np.zeros(2), ln_sigma=0.0, a=np.array([-0.4, 0.4]), c=0.0, ln_s=-1.0)
start = {k: np.copy(v) for k, v in th.items()}
m1 = {k: 0.0 for k in th}; m2 = {k: 0.0 for k in th}
steps, F_hist, floor_hist = [], [], []
for it in range(1, 4001):                                        # Adam, with a step size that decays
    g = gradients(th, rng.normal(size=M))
    lr = 0.03 / (1 + it / 300)
    for k in th:
        m1[k] = 0.9 * m1[k] + 0.1 * g[k]; m2[k] = 0.999 * m2[k] + 0.001 * g[k]**2
        th[k] = th[k] + lr * (m1[k] / (1 - 0.9**it)) / (np.sqrt(m2[k] / (1 - 0.999**it)) + 1e-8)
    if it < 20 or it % 10 == 0:
        steps.append(it); F_hist.append(free_energy_vae(th))
        floor_hist.append(-log_evidence(th["w"], th["b"], np.exp(2 * th["ln_sigma"])))

# maximum likelihood for this model in closed form: the principal axis of the data
lam_c, V_c = np.linalg.eigh(np.cov(X.T, bias=True))
w_ml, b_ml, s2_ml = V_c[:, 1] * np.sqrt(lam_c[1] - lam_c[0]), X.mean(0), lam_c[0]
w, s2 = th["w"], np.exp(2 * th["ln_sigma"])
print(f"free energy per point: start {free_energy_vae(start):.3f}, end {F_hist[-1]:.4f};"
      f"  -ln p(x) at the end {floor_hist[-1]:.4f};  best possible {-log_evidence(w_ml, b_ml, s2_ml):.4f}")
print("decoder  w =", np.round(w, 3), " sigma =", round(float(np.sqrt(s2)), 3),
      "   maximum likelihood: w =", np.round(w_ml * np.sign(w_ml @ w), 3), " sigma =", round(float(np.sqrt(s2_ml)), 3))
print("encoder  a =", np.round(th["a"], 3), " s^2 =", round(float(np.exp(2 * th["ln_s"])), 4),
      "   exact posterior: a =", np.round(w / (w @ w + s2), 3), " s^2 =", round(float(s2 / (w @ w + s2)), 4))
```

```{code-cell} python
:tags: [hide-input]
# fig: vi_vae
# A linear variational autoencoder: the data with the decoder before and after training, and the free energy against the training step
fig, ax = plt.subplots(1, 2, figsize=(9.6, 4.0))
zz = np.linspace(-2.6, 2.6, 2)
ax[0].plot(X[:, 0], X[:, 1], ".", color=GRAY, ms=4, alpha=0.6)
ax[0].plot(*(zz[:, None] * start["w"] + start["b"]).T, color=ORANGE, ls="--", lw=2)
ax[0].plot(*(zz[:, None] * th["w"] + th["b"]).T, color=TEAL)
for i in range(0, M, 25):                                        # a data point and its reconstruction
    rec = (X[i] @ th["a"] + th["c"]) * th["w"] + th["b"]
    ax[0].plot([X[i, 0], rec[0]], [X[i, 1], rec[1]], color=CARDINAL, lw=1.2)
ax[0].text(-2.4, 1.5, "decoder\nat the start", color=ORANGE, ha="left", fontsize=11)
ax[0].text(2.7, -1.7, "trained\ndecoder", color=TEAL, ha="left", fontsize=11)
ax[0].set(xlabel="$x_1$", ylabel="$x_2$", aspect="equal")

ax[1].semilogx(steps, F_hist, color=CARDINAL, label=r"free energy $F[\phi, \theta]$")
ax[1].semilogx(steps, floor_hist, color="k", lw=1.8, label=r"exact $-\ln p_\theta(x)$")
ax[1].axhline(-log_evidence(w_ml, b_ml, s2_ml), color=GRAY, ls=":", lw=1.4)
ax[1].set(xlabel="training step", ylabel="per data point", xlim=(1, 4000))
ax[1].legend(loc="upper right", fontsize=11)
fig.tight_layout()
plt.show()
```

Fig. A variational autoencoder with a linear decoder and a linear encoder, trained on 500 points in a plane. Left: the data (gray), the line of decoded hidden coordinates before training (orange, dashed) and after (teal), and for twenty data points the line to their reconstruction (red). Right: the variational free energy per data point during training (red), the exact $-\ln p_\theta(x)$ of the decoder at the same step (black), and the best value that any decoder of this form can reach (dotted).

- **The free energy stays above the exact value** at every step, and the two come down together. The gap is the distance of the encoder from the posterior.
- **The decoder finds the line through the data**, the direction of largest variance. For a linear model this is principal component analysis with a noise term.
- **The encoder learns the posterior.** It assigns each point a position on the line, as the red segments show, and its coefficients agree with the exact posterior. Here the posterior is a Gaussian, so the gap can close.
- **With neural networks in place of the two linear maps** the line becomes a curved surface, the gap no longer closes, and nothing else changes.

The same construction is used across chemistry and biology.

- **Protein families.** A VAE trained on the alignment of a family replaces the Potts model of [Appendix B4](04_potts_dca.md). Its hidden variables generate couplings among any number of positions, and the change of the bound on mutation predicts the effect of the mutation.
- **Molecules.** A VAE trained on the structures of drug-like molecules gives them continuous coordinates, in which properties can be optimized.
- **Collective variables.** Autoencoders trained on molecular dynamics trajectories look for the few slow coordinates among thousands of fast ones.
- **Sampling.** [Appendix B8](08_normalizing_flows.md) trains an exactly normalized trial distribution by minimizing $F[q] = \langle U\rangle_q - TS[q]$ itself, and removes the remaining gap by reweighting. The diffusion models of [Appendix B9](09_diffusion_models.md) are trained on a bound of the same kind.

### Summary

```{list-table}
:header-rows: 1
:widths: 22 38 40

* - Idea
  - Key equation
  - What it says
* - Gibbs-Bogoliubov inequality
  - $F[q] = \langle E\rangle_q - TS[q] = F + k_BT\,D(q\,\|\,p)$
  - Every trial distribution bounds the free energy from above. The gap measures its error.
* - Mean-field theory
  - $q_i(x_i) \propto e^{-\beta\bar E_i(x_i)}$, $\;m = \tanh\beta(Jcm + h)$
  - The best product distribution. Exact when every unit feels many others.
* - Free energy difference
  - $\langle\Delta U\rangle_1 \leq \Delta F \leq \langle\Delta U\rangle_0$
  - A reference system as the trial. The reference can be optimized.
* - Evidence lower bound
  - $\ln p(x\mid\theta) \geq \langle\ln p(x, z\mid\theta)\rangle_q + S[q]$
  - The likelihood is a partition function over hidden variables.
* - EM algorithm
  - $q \leftarrow p(z\mid x, \theta)$, $\;\theta \leftarrow \arg\min_\theta\langle E\rangle_q$
  - Coordinate descent on the free energy. No step can raise it.
* - Two directions
  - $D(q\,\|\,p)$ and $D(p\,\|\,q)$
  - Mode-seeking and too narrow, or mass-covering and matching moments.
* - Variational autoencoder
  - $-F = \langle\ln p_\theta(x\mid z)\rangle_{q_\phi} - D\big(q_\phi\,\|\,p(z)\big)$
  - An encoder and a decoder trained on one free energy.
```

Further reading: R. P. Feynman, *Statistical Mechanics: A Set of Lectures* (Benjamin, 1972); D. Chandler, *Introduction to Modern Statistical Mechanics* (Oxford, 1987), chapter 5; R. W. Zwanzig, J. Chem. Phys. **22**, 1420 (1954); D. J. C. MacKay, *Information Theory, Inference, and Learning Algorithms* (Cambridge, 2003), chapter 33; C. M. Bishop, *Pattern Recognition and Machine Learning* (Springer, 2006), chapters 9 and 10; A. P. Dempster, N. M. Laird and D. B. Rubin, J. R. Stat. Soc. B **39**, 1 (1977); R. M. Neal and G. E. Hinton, in *Learning in Graphical Models* (Kluwer, 1998), p. 355; M. I. Jordan, Z. Ghahramani, T. S. Jaakkola and L. K. Saul, Machine Learning **37**, 183 (1999); D. M. Blei, A. Kucukelbir and J. D. McAuliffe, J. Am. Stat. Assoc. **112**, 859 (2017); D. P. Kingma and M. Welling, *Auto-encoding variational Bayes*, arXiv:1312.6114 (2013); A. J. Riesselman, J. B. Ingraham and D. S. Marks, Nat. Methods **15**, 816 (2018); R. Gómez-Bombarelli and coworkers, ACS Cent. Sci. **4**, 268 (2018); C. Wehmeyer and F. Noé, J. Chem. Phys. **148**, 241703 (2018).

Every fit of this lecture had a trial distribution and a target, and the choice of the slot decided what was needed: samples of the trial, or samples of the target. [Appendix B6](06_coarse_graining.md) applies both choices to the energy functions of molecular models. A coarse-grained model is fitted to an atomistic simulation, and a neural network is fitted to quantum chemical energies and forces.

### Problems

Problems 1 to 5 come with worked solutions. Problems 6 to 8 are for class and homework, without solutions.

#### Problem 1: The bound from Jensen's inequality, and the size of the gap

(a) Write the partition function as an average over a trial distribution, $Z = \langle e^{y}\rangle_q$ with $y(x) = -\beta E(x) - \ln q(x)$, and use $\langle e^{y}\rangle \geq e^{\langle y\rangle}$ to obtain $F \leq F[q]$. (b) State the condition for equality. (c) Expand $\ln\langle e^{y}\rangle_q$ to second order in the fluctuations of $y$, and show that the gap is approximately $\tfrac12k_BT\,{\rm var}_q(y)$. (d) Evaluate this estimate for the best Gaussian in the quartic well of the example, and compare it with the exact gap, $0.047\,k_BT$. (e) How can a good trial distribution be recognized from samples of $q$ alone?

:::{admonition} **Solution**
:class: dropdown solution

(a) Multiply and divide by $q$ under the sum:

$$
Z = \sum_xq(x)\,\frac{e^{-\beta E(x)}}{q(x)} = \big\langle e^{y}\big\rangle_q \;\geq\; e^{\langle y\rangle_q}
\qquad
\langle y\rangle_q = -\beta\langle E\rangle_q + \frac{S[q]}{k_B}
$$

Taking the logarithm and multiplying by $-k_BT$ reverses the inequality: $F = -k_BT\ln Z \leq \langle E\rangle_q - TS[q]$.

(b) Jensen's inequality is an equality only if $y$ has the same value in every state. Then $\ln q(x) = -\beta E(x) + \text{const}$, which is the Boltzmann distribution, $q = p$.

(c) The logarithm of $\langle e^{y}\rangle$ is the cumulant generating function of $y$ at the argument one ([Lecture 1.3](../1_stats/RandomWalk.md)):

$$
\ln\big\langle e^{y}\big\rangle_q = \langle y\rangle_q + \frac12{\rm var}_q(y) + \dots
$$

The left side is $\ln Z$, so

$$
\frac{F[q] - F}{k_BT} = \ln Z - \langle y\rangle_q \approx \frac12{\rm var}_q(y)
$$

(d) With $u = x/\sigma$ a standard normal variable and $\beta\lambda\sigma^4 = 1/12$, $y = u^2/2 - u^4/12$ up to a constant. The moments $\langle u^4\rangle = 3$, $\langle u^6\rangle = 15$ and $\langle u^8\rangle = 105$ give ${\rm var}(u^2) = 2$, ${\rm var}(u^4) = 96$ and ${\rm cov}(u^2, u^4) = 12$:

$$
{\rm var}_q(y) = \frac24 + \frac{96}{144} - \frac{2\times12}{24} = \frac16
\qquad
\frac12{\rm var}_q(y) = 0.083
$$

The estimate has the right size and is too large by a factor of 1.8. The distribution of $y$ is skewed, and the third cumulant is not small.

(e) The quantity $y = \ln[e^{-\beta E}/q]$ is the logarithm of the weight that reweights a sample of $q$ to the Boltzmann distribution. For a good trial it is nearly the same for every sample. Its variance over samples of $q$ can be measured without knowing $Z$, and it estimates the gap in units of $k_BT$.
:::

#### Problem 2: Mean field for an antiferromagnet

On a square lattice with $J < 0$ neighboring spins prefer to be antiparallel. Divide the lattice into two sublattices A and B, so that every neighbor of an A site is a B site, and use a product distribution with the magnetization $m_A$ on one sublattice and $m_B$ on the other. (a) Write $F[q]/N$ in terms of $m_A$ and $m_B$ at $h = 0$. (b) Derive the two coupled self-consistent equations. (c) Show that below the Néel temperature $k_BT_N = |J|c$ they have a solution with $m_A = -m_B \neq 0$, and that the uniform trial $m_A = m_B$ misses the ordered phase. (d) What does this say about the role of the trial family?

:::{admonition} **Solution**
:class: dropdown solution

(a) Each of the $Nc/2$ bonds joins an A site to a B site, so $\langle s_is_j\rangle_q = m_Am_B$. Each sublattice holds $N/2$ spins:

$$
\frac{F[q]}{N} = -\frac{Jc}{2}\,m_Am_B - \frac T2\big[s(m_A) + s(m_B)\big]
$$

(b) The derivative of the entropy of one spin is $ds/dm = -k_B\,{\rm artanh}\,m$. Setting the derivatives with respect to $m_A$ and $m_B$ to zero:

$$
m_A = \tanh(\beta Jc\,m_B) \qquad m_B = \tanh(\beta Jc\,m_A)
$$

Each sublattice responds to the field made by the other.

(c) With $J = -|J|$ and $m_A = -m_B = m$ both equations become $m = \tanh(\beta|J|c\,m)$. This has a solution $m \neq 0$ when the slope at the origin exceeds one, $\beta|J|c > 1$, which is $T < T_N$. The uniform trial gives $m = \tanh(-\beta|J|c\,m)$. The two sides have opposite signs for every $m \neq 0$, so $m = 0$ is the only solution at every temperature, with $F[q]/N = -k_BT\ln2$.

(d) The bound holds for both families, and below $T_N$ the staggered trial gives the lower one. A variational calculation can only find what its family contains. The uniform family has no member with staggered order, so it reports a paramagnet at all temperatures. Choosing the family is where the physics enters.
:::

#### Problem 3: Two bounds for a stiffer spring

Two harmonic potentials, $U_0 = \tfrac12k_0x^2$ and $U_1 = \tfrac12k_1x^2$, have $\Delta F = \tfrac12k_BT\ln r$ with $r = k_1/k_0$. (a) Compute $\langle\Delta U\rangle_0$ and $\langle\Delta U\rangle_1$, and show that the two bounds reduce to $1 - 1/r \leq \ln r \leq r - 1$. (b) The relative entropy of two Gaussians with zero mean and the variances $\sigma_a^2$ and $\sigma_b^2$ is $D(a\,\|\,b) = \tfrac12[\sigma_a^2/\sigma_b^2 - 1 - \ln(\sigma_a^2/\sigma_b^2)]$. Verify that the two gaps are the two relative entropies. (c) For $r = 4$, which bound is tighter, and why? (d) Lecture 5.6 found that free energy perturbation converges from the soft state to the stiff one and not in reverse. Reconcile this with the answer to (c).

:::{admonition} **Solution**
:class: dropdown solution

(a) By equipartition $\langle x^2\rangle_0 = k_BT/k_0$ and $\langle x^2\rangle_1 = k_BT/k_1$. With $\Delta U = \tfrac12(k_1 - k_0)x^2$:

$$
\langle\Delta U\rangle_0 = \frac{k_BT}{2}(r - 1)
\qquad
\langle\Delta U\rangle_1 = \frac{k_BT}{2}\Big(1 - \frac1r\Big)
$$

Dividing $\langle\Delta U\rangle_1 \leq \Delta F \leq \langle\Delta U\rangle_0$ by $k_BT/2$ gives $1 - 1/r \leq \ln r \leq r - 1$, two standard inequalities for the logarithm.

(b) The variances are $\sigma_0^2 = k_BT/k_0$ and $\sigma_1^2 = k_BT/k_1$, so $\sigma_0^2/\sigma_1^2 = r$:

$$
D(p_0\,\|\,p_1) = \frac12\big[r - 1 - \ln r\big]
\qquad
D(p_1\,\|\,p_0) = \frac12\Big[\frac1r - 1 + \ln r\Big]
$$

These are $(\langle\Delta U\rangle_0 - \Delta F)/k_BT$ and $(\Delta F - \langle\Delta U\rangle_1)/k_BT$.

(c) For $r = 4$ the bounds are $0.375 \leq 0.693 \leq 1.5$ in units of $k_BT$. The gaps are 0.32 below and 0.81 above, so the lower bound is tighter. It is the average in the stiff state. Every configuration of the narrow distribution is also probable in the broad one, so $D(p_1\,\|\,p_0)$ is small. The broad distribution visits large displacements that the narrow one almost never does, so $D(p_0\,\|\,p_1)$ is large.

(d) The two statements are about different averages. A bound uses the mean of $\Delta U$, which is set by typical configurations, and it is close when the trial lies inside the target. Free energy perturbation uses the average of $e^{-\beta\Delta U}$, which is set by the configurations that are important in the other state. It converges when the sampled state contains the other one. The stiff state gives the better bound and the worse exponential average.
:::

#### Problem 4: A product of Gaussians for a correlated Gaussian

Two variables have a Gaussian distribution $p$ with zero means, unit variances and the correlation coefficient $\rho$. The trial $q$ is a product of two Gaussians with zero means and the variances $v_1$ and $v_2$. For two Gaussians with zero mean and the covariance matrices $A$ and $B$ in two dimensions, $D(A\,\|\,B) = \tfrac12[{\rm tr}(B^{-1}A) - 2 + \ln(\det B/\det A)]$. (a) Minimize $D(q\,\|\,p)$ over $v_1$ and $v_2$. (b) Minimize $D(p\,\|\,q)$. (c) Show that the variance found in (a) is that of $x_1$ at a fixed value of $x_2$. (d) Evaluate both minima of the relative entropy for $\rho = 0.9$, and interpret their common value.

:::{admonition} **Solution**
:class: dropdown solution

The covariance matrix of $p$ and its inverse are

$$
\Sigma = \begin{pmatrix}1 & \rho\\ \rho & 1\end{pmatrix}
\qquad
\Sigma^{-1} = \frac{1}{1 - \rho^2}\begin{pmatrix}1 & -\rho\\ -\rho & 1\end{pmatrix}
\qquad
\det\Sigma = 1 - \rho^2
$$

(a) With $A = {\rm diag}(v_1, v_2)$ and $B = \Sigma$:

$$
D(q\,\|\,p) = \frac12\Big[\frac{v_1 + v_2}{1 - \rho^2} - 2 + \ln(1 - \rho^2) - \ln v_1 - \ln v_2\Big]
$$

The derivative with respect to $v_1$ vanishes at $1/(1 - \rho^2) = 1/v_1$, so $v_1 = v_2 = 1 - \rho^2$.

(b) With $A = \Sigma$ and $B = {\rm diag}(v_1, v_2)$:

$$
D(p\,\|\,q) = \frac12\Big[\frac1{v_1} + \frac1{v_2} - 2 + \ln v_1 + \ln v_2 - \ln(1 - \rho^2)\Big]
$$

The derivative vanishes at $1/v_1^2 = 1/v_1$, so $v_1 = v_2 = 1$, the marginal variances.

(c) The exponent of $p$ is $-(x_1^2 - 2\rho x_1x_2 + x_2^2)/[2(1 - \rho^2)]$. At fixed $x_2$ it is a Gaussian in $x_1$ centered at $\rho x_2$ with the variance $1 - \rho^2$. The variational fit reports the width of one variable when the other is frozen.

(d) Inserting the minima, both relative entropies equal

$$
D_{\min} = -\frac12\ln(1 - \rho^2) = 0.83 \quad\text{for } \rho = 0.9
$$

This is the mutual information of $x_1$ and $x_2$ ([Lecture 1.4](../1_stats/Entropy.md)), the relative entropy between $p$ and the product of its marginals. A product distribution cannot represent the information that the variables carry about each other, and both fits lose exactly that. They differ in where they put the error: one in the widths, the other in the region between the axes of the ellipse.
:::

#### Problem 5: EM for two rate constants

A single-molecule experiment records $M$ waiting times $t_i$. They come from two populations of molecules: a fraction $\pi$ reacts with the rate constant $k_a$ and the rest with $k_b$, so each waiting time is drawn from $\pi\,k_ae^{-k_at} + (1 - \pi)\,k_be^{-k_bt}$ (the exponential waiting times of [Lecture 6.4](../6_kinetics/04_rates.md)). (a) Write the E-step. (b) Derive the M-step. (c) For $\pi = 0.3$, $k_a = 5$ and $k_b = 0.5$, find the responsibility of the fast population for waiting times of 0.1 and of 1, and the time at which it is one half. (d) Why can the iteration not diverge?

:::{admonition} **Solution**
:class: dropdown solution

(a) The hidden variable of each waiting time is its population. The responsibility of the fast population is its share of the mixture density at $t_i$:

$$
r_i = \frac{\pi\,k_ae^{-k_at_i}}{\pi\,k_ae^{-k_at_i} + (1 - \pi)\,k_be^{-k_bt_i}}
$$

(b) The energy term of the free energy is

$$
\begin{aligned}
\langle E\rangle_q = &-\sum_ir_i\big(\ln\pi + \ln k_a - k_at_i\big) \\
&-\sum_i(1 - r_i)\big(\ln(1 - \pi) + \ln k_b - k_bt_i\big)
\end{aligned}
$$

Setting its derivatives with respect to $\pi$, $k_a$ and $k_b$ to zero:

$$
\pi = \frac1M\sum_ir_i
\qquad
k_a = \frac{\sum_ir_i}{\sum_ir_it_i}
\qquad
k_b = \frac{\sum_i(1 - r_i)}{\sum_i(1 - r_i)\,t_i}
$$

Each rate constant is one over the mean waiting time of its population, the maximum likelihood estimate of [Appendix B1](01_bayes_maxent.md), with every waiting time counted by its responsibility.

(c) At $t = 0.1$ the two terms are $1.5\,e^{-0.5} = 0.910$ and $0.35\,e^{-0.05} = 0.333$, so $r = 0.73$. At $t = 1$ they are $1.5\,e^{-5} = 0.010$ and $0.35\,e^{-0.5} = 0.212$, so $r = 0.045$. The two terms are equal when $e^{4.5t} = 1.5/0.35$, at $t = 0.32$. Short waiting times belong to the fast population and long ones to the slow one, with a soft boundary.

(d) The E-step sets $q$ to the posterior, which is the minimum of $F$ over $q$. The M-step is the minimum over the parameters. Neither can raise $F$, and $F$ is bounded below by $-\ln p(x\mid\theta)$ at the best parameters. A sequence that never increases and is bounded below converges.
:::

#### Problem 6: Project, EM for single-molecule waiting times

Generate 2000 waiting times from the mixture of Problem 5 with $\pi = 0.3$, $k_a = 5$ and $k_b = 0.5$, and write the EM iteration. Verify that (a) the free energy never increases at either half step, (b) after every E-step it equals $-\ln p(x\mid\theta)$ computed directly, and (c) the fitted parameters agree with the true ones within the scatter found by repeating the fit on fresh data. (d) Repeat with $k_a = 1$ and $k_b = 0.5$. What happens to the number of iterations and to the scatter, and why? Relate the answer to the Fisher information of Appendix B1.

#### Problem 7: Project, mean field without translational symmetry

Take a $4\times4$ Ising lattice with free boundaries, so that corner spins have two neighbors, edge spins three and inner spins four, in a small field $h = 0.05\,J$. (a) Enumerate all $2^{16}$ states to get the exact free energy and the exact $\langle s_i\rangle$. (b) Minimize the variational free energy of a product distribution with its own $m_i$ on every site, by iterating the update of the dropdown on the best factor. Verify that $F[q]$ decreases at every update and that $F[q] \geq F$ at every temperature between $0.5\,J$ and $6\,J$. (c) Verify that the gap equals $k_BT\,D(q\,\|\,p)$ computed state by state. (d) Compare $m_i$ at a corner, an edge and an inner site with the exact $\langle s_i\rangle$ at $k_BT = 3\,J$, and explain the sign of the error.

#### Problem 8: The three minima, with the widget

Use the widget of this page at $k_BT = 0.3$. (a) Find the three minima of $D(q\,\|\,p)$ by descending from different starting points, and record the mean, the width and the gap of each. (b) Raise the temperature. At what temperature do the one-well minima disappear, and at what temperature do the two kinds of minimum have the same gap? Compare with the figure of the branches. (c) Switch the objective to $D(p\,\|\,q)$ and descend from several starting points. How many minima are there, and why? (d) A Gaussian is to be used as the proposal distribution for importance sampling of the double well ([Lecture 4.2](../4_ising/01_MC.md)). Which of the fits would you choose, and what goes wrong with the others?
