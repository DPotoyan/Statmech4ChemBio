---
kernelspec:
  name: python3
  display_name: Python 3
---

# A6. Large deviations

[Slides for this page](https://dpotoyan.github.io/Statmech4ChemBio/slides/appendix_a/a6_large_deviations.html)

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

- The probability that an average of $N$ variables is far from its mean falls exponentially with $N$: $P(\bar{x}_N \approx a) \approx e^{-NI(a)}$. The exponent $I(a)$ is the **rate function**.
- The law of large numbers says that $I$ has a single zero, at the mean. The central limit theorem is the quadratic bottom of $I$. The tails need all of it.
- **Cramér's theorem**: the rate function is the Legendre transform of the logarithm of the generating function, $I(a) = \max_k\,[ka - \ln M(k)]$.
- A rare value of the average comes about in the **least unlikely way**: every variable is drawn from a **tilted distribution**, $p(x)\,e^{kx}/M(k)$. The Boltzmann distribution is one.
- **Statistical mechanics is a theory of large deviations.** Entropy and free energy are rate functions, $\ln Z$ is the generating function, and a change of ensemble is a Legendre transform.
:::

### Three statements about an average

Take $N$ independent variables with mean $\mu$ and variance $\sigma^2$, and their average $\bar{x}_N$. [Lecture 1.3](../1_stats/RandomWalk.md) made three statements about it, each sharper than the one before.

- **Law of large numbers**: $\bar{x}_N \to \mu$. It says where the average ends up.
- **Central limit theorem**: deviations of order $\sigma/\sqrt{N}$ are Gaussian. It describes the typical fluctuations.
- **Large deviation principle**: deviations of order one have a probability that is exponentially small in $N$. It describes the rare fluctuations.

:::{important} **The large deviation principle**

$$
P(\bar{x}_N \approx a) \approx e^{-N\,I(a)},
\quad\text{meaning}\quad
I(a) = -\lim_{N\to\infty}\frac{1}{N}\ln P(\bar{x}_N \approx a)
$$

- $I(a)$: the **rate function**. It is never negative, and it is zero only at $a = \mu$.
- The approximation is in the exponent. Factors that grow slower than exponentially, such as $1/\sqrt{N}$, are dropped.
- Near the mean, $I(a) \approx (a - \mu)^2/2\sigma^2$: the Gaussian of the central limit theorem.
:::

```{code-cell} python
:tags: [hide-input]
# fig: a6_three
from scipy.stats import binom
p = 0.2
I = lambda f: f * np.log(f / p) + (1 - f) * np.log((1 - f) / (1 - p))
fig, axes = plt.subplots(1, 2, figsize=(10.8, 3.9))
ax = axes[0]
N = 100; n = np.arange(1, 70); f = n / N
ax.semilogy(f, np.exp(-N * (f - p)**2 / (2 * p * (1 - p))) / np.sqrt(2 * np.pi * N * p * (1 - p)), color=GRAY, lw=1.5, ls="--")
ax.semilogy(f, np.exp(-N * I(f)) / np.sqrt(2 * np.pi * N * f * (1 - f)), color=CARDINAL, lw=1.6)
ax.semilogy(f[::2], binom.pmf(n, N, p)[::2], "o", color=TEAL, ms=4.5)
ax.text(0.33, 3e-3, "exact", color=TEAL, fontsize=12)
ax.text(0.50, 1e-10, r"$e^{-NI(f)}$", color=CARDINAL, fontsize=13)
ax.text(0.27, 1e-19, "Gaussian", color="black", fontsize=12)
ax.set_xlabel(r"fraction $f$"); ax.set_ylabel(r"$P(f)$, $N = 100$"); ax.set_ylim(1e-24, 1); ax.set_xlim(0, 0.7)
ax = axes[1]
fs = np.linspace(0.005, 0.7, 300)
for N, col in [(10, TEAL), (50, ORANGE), (250, PURPLE)]:
    n = np.arange(1, int(0.7 * N) + 1)
    ax.plot(n / N, -binom.logpmf(n, N, p) / N, "o-", color=col, ms=3, lw=1.0)
ax.plot(fs, I(fs), color=CARDINAL)
ax.text(0.03, 0.33, r"$N = 10$", color=TEAL, fontsize=12)
ax.text(0.28, 0.115, r"50", color=ORANGE, fontsize=12)
ax.text(0.57, 0.21, r"$I(f)$", color=CARDINAL, fontsize=13)
ax.set_xlabel(r"fraction $f$"); ax.set_ylabel(r"$-\frac{1}{N}\ln P(f)$"); ax.set_ylim(0, 0.6); ax.set_xlim(0, 0.7)
plt.tight_layout(); plt.show()
```

Fig. A coin that lands heads with probability 0.2. Left: the probability of a fraction $f$ of heads in 100 flips. Dots: exact. Red: the large deviation form. Gray dashes: the Gaussian of the central limit theorem. Right: $-\frac{1}{N}\ln P$ for $N = 10$, 50 and 250 (teal, orange, purple) and the rate function (red).

- **The Gaussian is right near the peak and wrong in the tails**, by five orders of magnitude at $f = 0.6$. The rate function is not a parabola.
- **Scaled by $N$, the logarithms of the probabilities fall on one curve.** That curve is the rate function.

### Cramér's theorem

The rate function can be computed without knowing the distribution of the average. All it takes is the generating function of a single variable.

:::{important} **Cramér's theorem**

$$
I(a) = \max_k\,\big[\,k\,a - \lambda(k)\,\big],
\qquad
\lambda(k) = \ln M(k) = \ln\langle e^{kx}\rangle
$$

- $\lambda(k)$: the **cumulant generating function** of one variable. $\lambda'(0) = \mu$ and $\lambda''(0) = \sigma^2$.
- The maximum is at the $k$ for which $\lambda'(k) = a$.
- $I$ and $\lambda$ are a Legendre pair ([A5](a5_legendre.md)), so $\lambda(k) = \max_a\,[ka - I(a)]$ as well.
:::

The proof is on the slides of [Lecture 1.3](../1_stats/RandomWalk.md): an inequality gives the upper bound, and the tilted distribution below gives the matching lower bound.

| variable | $\lambda(k)$ | $I(a)$ |
|:--|:--|:--|
| Gaussian, $\mu$ and $\sigma^2$ | $\mu k + \tfrac{1}{2}\sigma^2k^2$ | $\dfrac{(a - \mu)^2}{2\sigma^2}$ |
| coin, heads with probability $p$ | $\ln(1 - p + pe^k)$ | $a\ln\dfrac{a}{p} + (1 - a)\ln\dfrac{1 - a}{1 - p}$ |
| Poisson, mean $\nu$ | $\nu(e^k - 1)$ | $a\ln\dfrac{a}{\nu} - a + \nu$ |
| exponential, mean $\tau$ | $-\ln(1 - k\tau)$ | $\dfrac{a}{\tau} - 1 - \ln\dfrac{a}{\tau}$ |

```{code-cell} python
:tags: [hide-input]
# fig: a6_rates
a = np.linspace(0.02, 4, 400)
fig, ax = plt.subplots(figsize=(6.4, 3.9))
ax.plot(a, (a - 1)**2 / 2, color=GRAY, ls="--", lw=1.6)
ax.plot(a, a - 1 - np.log(a), color=TEAL)
ax.plot(a, a * np.log(a) - a + 1, color=ORANGE)
ax.text(3.15, 2.75, "Gaussian", color="black", fontsize=12, ha="right")
ax.text(4.07, 1.61, "exponential", color=TEAL, fontsize=12, va="center")
ax.text(4.07, 2.55, "Poisson", color=ORANGE, fontsize=12, va="center")
ax.set_xlabel(r"$a$"); ax.set_ylabel(r"$I(a)$"); ax.set_ylim(0, 3); ax.set_xlim(0, 5.3)
plt.show()
```

Fig. The rate functions of three variables with the same mean, 1, and the same variance, 1.

- **The three curves share their bottom**: the same minimum and the same curvature. Typical fluctuations do not tell them apart. That is the central limit theorem.
- **The tails keep the identity of the variable.** A large average is far more likely for exponential variables than for Gaussian ones.

:::{note} **Example: a rare excess of bound receptors**

A cell has 1000 receptors, each bound with probability 0.2. What is the probability that 30% or more are bound? Compare with the Gaussian estimate.

**Solution.** The rate function of the coin at $a = 0.3$ is

$$
I(0.3) = 0.3\ln\frac{0.3}{0.2} + 0.7\ln\frac{0.7}{0.8} = 0.1216 - 0.0935 = 0.0282
$$

so $P \approx e^{-1000\times 0.0282} = e^{-28.2} = 6\times 10^{-13}$. The Gaussian exponent is $(0.1)^2/(2\times 0.16)\times 1000 = 31.3$, which gives $3\times 10^{-14}$. Eight standard deviations from the mean, the central limit theorem is wrong by a factor of 20.
:::

### The least unlikely way

When the average does take a rare value $a$, how did the individual variables behave? Not by a few of them taking extreme values. All of them shift a little, in the way that costs the least probability.

:::{important} **The tilted distribution**

$$
p_k(x) = \frac{p(x)\,e^{kx}}{M(k)},
\qquad
\langle x\rangle_k = \lambda'(k) = a,
\qquad
I(a) = D(p_k\,\|\,p)
$$

- $p_k$: the distribution of one variable, given that the average is $a$. The parameter $k$ is fixed by the mean.
- $D(p_k\|p)$: the relative entropy of [Lecture 1.4](../1_stats/Entropy.md). The rate function is the cost of pretending that the variables come from $p_k$.
- Among all distributions with mean $a$, the tilted one is the closest to $p$. With a uniform $p$ it is the distribution of **maximum entropy**.
:::

This is why the maximum entropy principle works. Of all the ways $N$ molecules can share a given total energy, the overwhelming majority have the populations $e^{-\beta E_i}/Z$. The Boltzmann distribution is the prior counting of states, tilted by $e^{-\beta E}$, with $\beta$ set by the mean energy ([Summary of ensembles](../3_ensembles/ensemble_overview.md)).

### Averages of exponentials

The reverse question also arises: what is the average of a quantity that grows exponentially with $N$?

:::{important} **Varadhan's lemma**

$$
\big\langle e^{N g(\bar{x}_N)}\big\rangle \;\approx\; e^{N\max_a\,[\,g(a) - I(a)\,]}
$$

- Laplace's method ([A2](a2_laplace.md)) applied to $\int e^{Ng(a)}e^{-NI(a)}da$.
- **The average is not set by the typical value** $a = \mu$. It is set by the value where growth of $e^{Ng}$ and rarity balance.
- With $g(a) = ka$ this is the inverse of Cramér's theorem.
:::

Exponential averages are everywhere in free energy calculations. $e^{-\beta\Delta F} = \langle e^{-\beta\Delta U}\rangle$ in free energy perturbation and $e^{-\beta\Delta F} = \langle e^{-\beta W}\rangle$ in the Jarzynski equality are dominated by rare configurations and rare trajectories ([Lecture 5.6](../5_fluids/06_free_energy.md), [Lecture 6.6](../6_kinetics/06_fluctuation_theorems.md)). Umbrella sampling and other biasing methods sample from a tilted distribution on purpose and correct for the tilt afterwards ([Theoretical Biophysics 1.3](https://dpotoyan.github.io/TheoBiophys/enhanced-sampling/)).

### The dictionary

Read with $N$ as the number of molecules, the theory above is equilibrium statistical mechanics.

| large deviations | statistical mechanics |
|:--|:--|
| number of variables $N$ | number of molecules |
| prior distribution $p(x)$ | equal weight for every microstate |
| rate function $I$ | entropy deficit per molecule, in units of $k_B$; free energy excess, in units of $k_BT$ |
| cumulant generating function $\lambda(k)$ | $\ln Z$ per molecule |
| tilting parameter $k$ | $-\beta$, $\beta\mu$, $-\beta p$ |
| tilted distribution | canonical, grand canonical, constant pressure distributions |
| Legendre transform | change of ensemble |
| zero of $I$ | equilibrium state |
| curvature of $I$ at its zero | inverse of a response function: $C_V$, $\kappa_T$ |
| kink of $\lambda$, flat part of $I$ | first order phase transition |

:::{important} **Entropy and free energy are rate functions**

$$
\Omega(E) \approx e^{N s(e)/k_B},
\quad
p(e) \approx e^{-N\beta\,[\,e - Ts(e) - f\,]},
\quad
p(x) = e^{-\beta\,[F(x) - F]}
$$

- $e$, $s$, $f$: energy, entropy and free energy per molecule.
- Left: the number of microstates at a given energy. The entropy is the exponent.
- Middle: the distribution of the energy at fixed temperature. Its rate function is a free energy difference in units of $k_BT$, zero at the equilibrium energy.
- Right: the same for any coordinate $x$. A **free energy profile** is $-k_BT$ times the logarithm of a probability ([Lecture 3.2](../3_ensembles/nvt.md)).
:::

The "Going further" boxes of Module 3 work this out ensemble by ensemble: [3.1](../3_ensembles/nve.md) for the energy, [3.3](../3_ensembles/gases.md) for the ideal gas, [3.4](../3_ensembles/npt.md) for the density, [3.5](../3_ensembles/binding.md) for binding and for the helix.

### Correlated variables, and time

Molecules interact, so their energies are not independent variables. The theory survives.

- **Gärtner-Ellis theorem.** If $\lambda(k) = \lim\frac{1}{N}\ln\langle e^{kN\bar{x}_N}\rangle$ exists and is differentiable, then $I$ is its Legendre transform, as for independent variables. For a chain with nearest-neighbor interactions $\lambda$ is the logarithm of the largest eigenvalue of a transfer matrix ([Lecture 3.5](../3_ensembles/binding.md)).
- **Phase transitions.** Where $\lambda$ has a kink, the Legendre transform returns only the convex envelope of $I$ ([A5](a5_legendre.md)): a flat part, along which two phases coexist.
- **Time as the large parameter.** For a system driven out of equilibrium, the average of a current over a long time $t$ obeys $P(j) \approx e^{-tI(j)}$. The fluctuation theorems of [Lecture 6.6](../6_kinetics/06_fluctuation_theorems.md) are symmetries of such rate functions.

::::{tip} **Going further: the lower bound, and why tilting works**
:class: dropdown

Write the probability of the event $\bar{x}_N \approx a$ as an integral over the region $R$ where it holds, and multiply and divide every factor by $e^{kx_i}/M(k)$:

$$
\begin{aligned}
P(\bar{x}_N \approx a) = \int_R\prod_i p(x_i)\,dx_i &= M(k)^N\int_R e^{-k\sum_ix_i}\prod_i p_k(x_i)\,dx_i \\[12pt]
&\approx e^{-N[ka - \lambda(k)]}\;P_k(\bar{x}_N \approx a)
\end{aligned}
$$

In the region $R$ the sum is $Na$, which gave the first factor. The second factor is the probability of the same event when the variables are drawn from the tilted distribution. Now choose $k$ so that the tilted mean is $a$. Under $p_k$ the event is typical, so $P_k$ does not fall exponentially, and

$$
P(\bar{x}_N \approx a) \approx e^{-N[ka - \lambda(k)]} \quad\text{with}\quad \lambda'(k) = a
$$

which is the maximum of Cramér's theorem. The same change of measure is the idea of importance sampling: simulate the tilted system, in which the rare event is common, and reweight.
::::

::::{tip} **Going further: Sanov's theorem and the contraction principle**
:class: dropdown

A finer question than the average: what is the probability that the whole histogram of $N$ samples looks like a distribution $q$ when the samples come from $p$? Counting sequences with the multinomial coefficient and Stirling's formula, as for the entropy of a macrostate in [Lecture 1.4](../1_stats/Entropy.md), gives **Sanov's theorem**:

$$
P(\text{histogram} \approx q) \approx e^{-N D(q\|p)}
$$

The relative entropy is the rate function of the histogram. Any quantity that is a function of the histogram, such as the average $a = \sum_ix_iq_i$, then has the rate function

$$
I(a) = \min_{q\,:\,\sum_ix_iq_i = a} D(q\,\|\,p)
$$

This is the **contraction principle**: a rare value happens through the least unlikely histogram that produces it. The minimization is done with a Lagrange multiplier, and the minimizer is the tilted distribution. Cramér's theorem, the maximum entropy principle and the Boltzmann distribution are three readings of this one line.
::::

### Where it is used

| lecture | what it does there |
|:--|:--|
| [1.3 Limit theorems](../1_stats/RandomWalk.md) | the rate function of an average, Cramér's theorem |
| [1.4 Entropy](../1_stats/Entropy.md) | relative entropy, the entropy of a macrostate |
| [3.1 to 3.5 Ensembles](../3_ensembles/nve.md) | entropies and free energies as rate functions |
| [Summary of ensembles](../3_ensembles/ensemble_overview.md) | the Boltzmann distribution as a tilted distribution |
| [5.6 Free energy calculations](../5_fluids/06_free_energy.md) | exponential averages and biased sampling |
| [6.6 Fluctuation theorems](../6_kinetics/06_fluctuation_theorems.md) | rare trajectories and their symmetries |
| [Theoretical Biophysics 2.1 Bayesian inference](https://dpotoyan.github.io/TheoBiophys/bayes-maxent/) | how fast data rule out a wrong model |

### Summary

:::{list-table}
:header-rows: 1
:widths: 22 38 40

* - idea
  - key equation
  - what it says
* - large deviation principle
  - $P(\bar{x}_N \approx a) \approx e^{-NI(a)}$
  - rare averages are exponentially rare
* - Cramér's theorem
  - $I(a) = \max_k\,[ka - \ln M(k)]$
  - the rate function from one variable
* - tilted distribution
  - $p_k(x) = p(x)\,e^{kx}/M(k)$
  - how a rare average comes about
* - Varadhan's lemma
  - $\langle e^{Ng}\rangle \approx e^{N\max[g - I]}$
  - exponential averages are set by rare values
* - statistical mechanics
  - $p(x) = e^{-\beta[F(x) - F]}$
  - a free energy profile is a rate function
:::

### Problems

All four problems come with worked solutions.

#### Problem 1: Waiting times

Events arrive with independent exponential waiting times of mean $\tau$. (a) Derive the rate function of the average waiting time from $\lambda(k) = -\ln(1 - k\tau)$. (b) For $N = 50$ events, estimate the probability that the average is above $2\tau$, and the probability that it is below $\tau/2$. Which is more likely?

:::{admonition} **Solution**
:class: dropdown solution

(a) Maximize $ka + \ln(1 - k\tau)$: $a = \tau/(1 - k\tau)$, so $k = 1/\tau - 1/a$ and $I(a) = a/\tau - 1 - \ln(a/\tau)$.

(b) $I(2\tau) = 2 - 1 - \ln 2 = 0.307$, so $P \approx e^{-15.3} = 2\times 10^{-7}$. $I(\tau/2) = 0.5 - 1 + \ln 2 = 0.193$, so $P \approx e^{-9.7} = 6\times 10^{-5}$. An average that is too short by a factor of two is far more likely than one that is too long by the same factor, although single long waits are common. The rate function is not symmetric.
:::

#### Problem 2: A die that averages 4.5

A fair die is rolled 100 times. (a) Write the tilted distribution of one roll. (b) With the tilt $k = 0.371$ the mean is 4.5 and the probabilities are 0.054, 0.079, 0.114, 0.165, 0.240 and 0.347. Its entropy is 1.614. Find the rate function at 4.5. (c) Estimate the probability that the average of the 100 rolls is 4.5 or more.

:::{admonition} **Solution**
:class: dropdown solution

(a) $p_k(j) = e^{kj}/\sum_{j=1}^{6}e^{kj}$: each face is weighted by an exponential of its value. This is the maximum entropy die of [Lecture 1.4](../1_stats/Entropy.md).

(b) For a uniform prior, $D(p_k\|p) = \ln 6 - S(p_k) = 1.792 - 1.614 = 0.178$.

(c) $P \approx e^{-100\times 0.178} = e^{-17.8} = 2\times 10^{-8}$. If it does happen, the histogram of the rolls looks like the tilted distribution, with sixes six times as frequent as ones.
:::

#### Problem 3: A free energy profile for a few molecules

Each of $N$ molecules is in an excited conformation with probability 0.2 at equilibrium. Let $x$ be the fraction excited. (a) Write the free energy $F(x) - F_{\min}$ in units of $k_BT$. (b) Find the probability, to exponential accuracy, that half the molecules are excited, for $N = 10$, 100 and $10^{20}$.

:::{admonition} **Solution**
:class: dropdown solution

(a) $F(x) - F_{\min} = Nk_BT\,I(x)$ with the rate function of the coin, $I(x) = x\ln(x/0.2) + (1 - x)\ln[(1 - x)/0.8]$.

(b) $I(0.5) = 0.5\ln 2.5 + 0.5\ln 0.625 = 0.223$. For $N = 10$: $e^{-2.2} = 0.11$, a common sight. For $N = 100$: $e^{-22} = 2\times 10^{-10}$. For $N = 10^{20}$: $e^{-2\times 10^{19}}$, which never happens. The free energy cost per molecule is the same in all three cases, $0.22\,k_BT$. What makes thermodynamics deterministic is the factor $N$ in front.
:::

#### Problem 4: A kink and what it hides

Let all $N$ variables be copies of one coin that is $+1$ or $-1$ with equal probability, so that $\bar{x}_N = \pm 1$. (a) Find $\lambda(k) = \lim\frac{1}{N}\ln\langle e^{kN\bar{x}_N}\rangle$. (b) Take its Legendre transform. (c) Compare with the true probabilities and explain the difference.

:::{admonition} **Solution**
:class: dropdown solution

(a) $\langle e^{kN\bar{x}_N}\rangle = \cosh(Nk)$, so $\lambda(k) = |k|$: a kink at $k = 0$.

(b) $\max_k\,[ka - |k|]$ is zero for $|a| \le 1$ and infinite beyond.

(c) The truth is that $\bar{x}_N$ is $\pm 1$ with probability one half each and never in between, so the true rate function is zero at $\pm 1$ and infinite everywhere else. The Legendre transform returned its convex envelope, a flat segment joining the two states. This is the general rule: a kink of $\lambda$ signals two coexisting states, and the transform cannot see what lies between them. In a fluid the states between are mixtures of the two phases, and the flat segment is the tie line.
:::
