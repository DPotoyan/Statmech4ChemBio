---
kernelspec:
  name: python3
  display_name: Python 3
---

# B1. Bayesian Inference and Maximum Entropy

[Slides for this lecture](https://dpotoyan.github.io/Statmech4ChemBio/slides/appendix_b/01_bayes_maxent.html)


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

- Statistical mechanics solves a forward problem, from an energy function to data. **Inference** is the inverse problem, from data to a model. Its only rule is **Bayes' theorem**: posterior $\propto$ likelihood $\times$ prior.
- The **posterior** is a Boltzmann distribution over the parameters. Its energy is minus the logarithm of likelihood times prior, its partition function is the **evidence**, and the number of data points is its system size.
- Data rule out a wrong parameter value exponentially fast, $P(\theta\mid\mathcal D) \propto e^{-N D(\hat q\,\|\,p_\theta)}$. The rate is a relative entropy, by the counting argument of **Sanov's theorem**.
- Near the best fit the posterior is a Gaussian, the **Laplace approximation**. Its width is the error bar, $1/\sqrt{N\mathcal I}$, with $\mathcal I$ the **Fisher information**.
- Models are compared by their evidence, which is a free energy. It charges each parameter about $\tfrac12\ln N$ for the prior volume that the data rule out. This is **Occam's razor**.
- **Maximum entropy** distributions are exponential families, and the ensembles are among them. Fitting one to data is **moment matching**, and reweighting a simulation to agree with an experiment is the same calculation.

:::

### Statistical mechanics, run backward

Every lecture so far solved a **forward problem**. A model was given, an energy function and a temperature, and we computed what would be observed: averages, fluctuations, distributions, rates. An experimentalist faces the opposite situation. The observations are given, and the model that produced them is the unknown. This is the **inverse problem**, or **inference**.

| | Given | Wanted |
|:--|:--|:--|
| Forward (statistical mechanics) | energy function $E(x)$, temperature | data: $\langle A \rangle$, $g(r)$, lifetimes, melting curves |
| Inverse (inference) | data | the parameters of $E(x)$, or the choice between two models |

The figure shows the example that runs through this lecture. A single molecule hops between two conformations, and an experiment records how long it stays in one of them before it leaves. These **lifetimes** $t_1, \dots, t_N$ are the data.

```{code-cell} python
:tags: [hide-input]
from numba import njit
from scipy import stats, special, optimize

rng = np.random.default_rng(7)
k_true = 1.0
t_all = rng.exponential(1 / k_true, size=100)          # 100 lifetimes of one molecule

def posterior(k, t, a0=1.0, b0=0.0):
    """Posterior density of the rate k given the lifetimes t. Prior ~ k^(a0-1) exp(-b0 k); the default is flat."""
    return stats.gamma.pdf(k, a=a0 + len(t), scale=1 / (b0 + np.sum(t)))

def energy(k, t):
    """E(k) = -ln likelihood of the lifetimes t."""
    return -len(t) * np.log(k) + k * np.sum(t)
```

```{code-cell} python
:tags: [hide-input]
# fig: bi_data
# A two-state trace with its lifetimes, and the histogram of 100 lifetimes with three candidate exponentials
fig, ax = plt.subplots(ncols=2, figsize=(11, 3.6), gridspec_kw={"width_ratios": [1.3, 1]})
rng_tr = np.random.default_rng(11)
up, down = t_all[:8], rng_tr.exponential(0.7, size=8)   # time in the watched state, time in the other state
edges = np.cumsum(np.column_stack([down, up]).ravel())
times, states = np.r_[0, edges], np.arange(len(edges) + 1) % 2
tg = np.linspace(0, edges[-1], 2500)[:-1]
sig = states[np.searchsorted(times, tg, side="right") - 1] + 0.11 * rng_tr.normal(size=tg.size)
ax[0].plot(tg, sig, color=TEAL, lw=0.7, alpha=0.55)
ax[0].step(times[:-1], states[:-1], where="post", color="k", lw=1.6)
for i in range(3):                                     # mark the first three lifetimes
    a, b = edges[2 * i], edges[2 * i + 1]
    ax[0].annotate("", xy=(a, 1.42), xytext=(b, 1.42), arrowprops=dict(arrowstyle="<->", color=CARDINAL, lw=1.4))
    ax[0].text((a + b) / 2, 1.5, f"$t_{i + 1}$", color=CARDINAL, ha="center", va="bottom")
ax[0].set(xlabel="time", ylabel="signal", ylim=(-0.45, 1.95), yticks=[0, 1], xlim=(0, edges[-1]))
ax[0].set_yticklabels(["A", "B"])

tt = np.linspace(0, 5.5, 300)
ax[1].hist(t_all, bins=np.linspace(0, 5.5, 23), density=True, color="#dee2e6", edgecolor="white")
for kk, c, xy in [(0.5, ORANGE, (3.2, 0.19)), (1.0, CARDINAL, (1.25, 0.42)), (2.0, PURPLE, (0.42, 1.25))]:
    ax[1].plot(tt, kk * np.exp(-kk * tt), color=c)
    ax[1].text(*xy, f"$k = {kk:g}$", color=c)
ax[1].set(xlabel="lifetime $t$", ylabel="density", xlim=(0, 5.5), ylim=(0, 1.6))
fig.tight_layout()
plt.show()
```

Fig. Left: a noisy signal (teal) from one molecule that hops between the states A and B, the idealized trace (black) and the first three lifetimes of state B (red). Right: the histogram of 100 such lifetimes with the exponential densities $k\,e^{-kt}$ of three rate constants.

- **One curve fits best, and the others are not excluded.** The forward problem has one answer. The inverse problem does not: a finite, noisy data set is compatible with many models, some more plausible than others.
- **The answer is a distribution.** The result of an inference is a probability for every value of the rate constant, and the rule that computes it is Bayes' theorem.

The lecture answers three questions about these data.

- **Which rate constant, and how sure are we?** The best value and its error bar, as a function of the number of lifetimes.
- **One state or two?** A model with more parameters always fits at least as well. When is the extra parameter justified?
- **Where does the model come from?** When no mechanism is known, which distribution should stand in for it?

### Bayes' theorem

[Lecture 1.1](../1_stats/Probabilities_Counting.md) introduced Bayes' theorem for two events. Here the two events are a model with the parameters $\theta$ and the data $\mathcal D$.

:::{important} **Bayes' theorem for a model**

$$
P(\theta \mid \mathcal D) = \frac{P(\mathcal D \mid \theta)\, P(\theta)}{P(\mathcal D)}
\qquad
P(\mathcal D) = \int P(\mathcal D \mid \theta)\, P(\theta)\, d\theta
$$

- **Likelihood** $P(\mathcal D \mid \theta)$: the forward problem, the probability of the data if the parameters were $\theta$. As a function of $\theta$ for fixed data it is written $L(\theta)$.
- **Prior** $P(\theta)$: what is known about $\theta$ before the experiment, such as its sign, its order of magnitude or the result of an earlier measurement.
- **Posterior** $P(\theta \mid \mathcal D)$: what is known afterward. It is the answer to the inverse problem.
- **Evidence** $P(\mathcal D)$: the normalization of the posterior. It is also the quantity that compares models.

:::

#### A rate constant from lifetimes

[Lecture 6.4](../6_kinetics/04_rates.md) showed that the lifetimes of a state are exponentially distributed when barrier crossing is a rare event, $p(t \mid k) = k\,e^{-kt}$, with $k$ the rate constant. The lifetimes are independent, so the likelihood of the whole data set is a product:

$$
L(k) = \prod_{i=1}^{N} k\, e^{-k t_i} = k^{N} e^{-k N \bar t}
\qquad
\bar t = \frac{1}{N} \sum_i t_i
$$

The data enter only through $N$ and the mean lifetime $\bar t$. The likelihood is largest at the **maximum-likelihood estimate** $\hat k = 1/\bar t$. Bayes' theorem gives more than this one number. With a flat prior the posterior is the likelihood, normalized:

$$
P(k \mid \mathcal D) = \frac{(N \bar t)^{N+1}}{N!}\; k^{N} e^{-k N \bar t}
$$

:::{tip} **Going further: the posterior of a rate constant, and priors that cost nothing**
:class: dropdown

**Step 1: normalize the likelihood.** With a flat prior the posterior is $k^Ne^{-kS}/Z$, with $S = N\bar t$ the total time. The normalization is a Gamma function integral:

$$
Z = \int_0^\infty k^{N} e^{-kS}\,dk = \frac{N!}{S^{N+1}}
$$

**Step 2: name the result.** A density proportional to $k^{a-1}e^{-bk}$ is a **Gamma distribution** with the shape $a$ and the rate $b$. Its mean is $a/b$, its mode is $(a-1)/b$ and its variance is $a/b^2$. The posterior has $a = N + 1$ and $b = S$:

$$
\langle k \rangle = \frac{N+1}{N\bar t}
\qquad
k_{\rm mode} = \frac{1}{\bar t}
\qquad
\sigma_k = \frac{\sqrt{N+1}}{N\bar t}
$$

**Step 3: use a prior of the same form.** Take the prior $P(k) \propto k^{a_0 - 1}e^{-b_0k}$. Multiplying by the likelihood only shifts the two exponents:

$$
P(k\mid\mathcal D) \propto k^{a_0 - 1 + N}\,e^{-(b_0 + S)k}
$$

- A prior that keeps the posterior in its own family is called **conjugate**. This one acts as $a_0 - 1$ lifetimes with the total time $b_0$, collected before the experiment began.
- The flat prior is $a_0 = 1$, $b_0 = 0$. The prior $P(k) \propto 1/k$, which is flat in $\ln k$, is $a_0 = 0$, $b_0 = 0$.
- The posterior of one experiment is the prior of the next. Two data sets analyzed one after the other give the same result as the two analyzed together.
:::

The figure draws 100 lifetimes from a molecule with $k = 1$ and shows the posterior after the first 3, 10, 30 and 100 of them.

```{code-cell} python
:tags: [hide-input]
# fig: bi_posterior
# The posterior of the rate constant after 3, 10, 30 and 100 lifetimes, as a density and as an energy
k = np.linspace(0.02, 3.2, 600)
shades = ["#9fd0dd", "#58aec6", "#1f8aa8", "#0a4f63"]
fig, ax = plt.subplots(ncols=2, figsize=(11, 3.9))
for N, c in zip([3, 10, 30, 100], shades):
    t = t_all[:N]
    k_hat = 1 / t.mean()
    ax[0].plot(k, posterior(k, t), color=c, label=f"$N = {N}$")
    ax[1].plot(k, energy(k, t) - energy(k_hat, t), color=c)
    kk = k[12::28]                                        # check: the energy is N times a relative entropy
    ax[1].plot(kk, N * (np.log(k_hat / kk) + kk / k_hat - 1), "o", color=CARDINAL, ms=3.5)
for a in ax:
    a.axvline(k_true, color=GRAY, ls="--", lw=1.3)
ax[0].set(xlabel="rate constant $k$", ylabel=r"posterior $P(k \mid \mathcal{D})$", xlim=(0, 3.2), ylim=(0, 4.4))
ax[0].legend(loc="upper right")
ax[0].text(1.03, 4.05, "true $k$", color="k")
ax[1].plot([], [], "o", color=CARDINAL, ms=3.5, label=r"$N\,D(p_{\hat k}\,\|\,p_k)$")
ax[1].set(xlabel="rate constant $k$", ylabel=r"energy $E(k) - E(\hat k)$", xlim=(0, 3.2), ylim=(0, 12))
ax[1].legend(loc="lower center", bbox_to_anchor=(0.5, 1.0))
fig.tight_layout()
plt.show()
```

Fig. Left: the posterior of the rate constant after 3, 10, 30 and 100 lifetimes, from light to dark. The dashed line is the true value. Right: the same four posteriors as energies, $E(k) = -\ln P(k\mid\mathcal D)$, measured from their minima. The red dots are a formula derived below.

- **After three lifetimes almost any rate between 0.3 and 3 is plausible.** After a hundred the posterior is a narrow peak near the true value.
- **Nothing was fitted along the way.** Every curve is the same formula with more data in it.
- **The posterior of few data is skewed.** A rate constant cannot be negative, and large values are hard to exclude with three lifetimes.

:::{note} **Example: three lifetimes**

A molecule stays in a state for 0.8 s, 2.1 s and 0.4 s. Find the most probable rate constant, its posterior mean and its standard deviation, with a flat prior.

**Solution.** The data are $N = 3$ and $S = N\bar t = 3.3$ s. The posterior is a Gamma distribution with the shape $N + 1 = 4$ and the rate 3.3 s:

$$
\hat k = \frac{3}{3.3\ \text{s}} = 0.91\ \text{s}^{-1}
\qquad
\langle k\rangle = \frac{4}{3.3\ \text{s}} = 1.21\ \text{s}^{-1}
$$

$$
\sigma_k = \frac{\sqrt 4}{3.3\ \text{s}} = 0.61\ \text{s}^{-1}
$$

The mean lies above the most probable value because the posterior has a long tail toward fast rates. Its central 95% interval runs from 0.33 to $2.66\ \text{s}^{-1}$, a factor of eight. Three events fix the order of magnitude of a rate constant and little more.
:::

### The posterior is a Boltzmann distribution

Write the posterior as an exponential.

:::{important} **The posterior as a Boltzmann distribution**

$$
P(\theta \mid \mathcal D) = \frac{e^{-E(\theta)}}{Z}
\qquad
E(\theta) = -\ln P(\mathcal D \mid \theta) - \ln P(\theta)
$$

- $E(\theta)$: the **energy** of a parameter value, in units of $k_BT$. It is low when $\theta$ explains the data well and agrees with the prior.
- $Z = \int e^{-E(\theta)}\,d\theta = P(\mathcal D)$: the **evidence** is the partition function.
- For $N$ independent data points $E(\theta) = N\,e(\theta) - \ln P(\theta)$, with $e(\theta)$ the energy per data point. The energy is **extensive** in the data.

:::

The right panel of the figure above is the energy landscape of the rate constant: one well, which deepens with every lifetime that arrives. For the lifetimes $e(k) = k\bar t - \ln k$. Every concept of the earlier modules has a counterpart.

| Statistical mechanics | Inference |
|:--|:--|
| configuration $x$ | parameters $\theta$ |
| energy $\beta E(x)$ | $E(\theta) = -\ln \text{likelihood} - \ln \text{prior}$ |
| Boltzmann distribution $e^{-\beta E}/Z$ | posterior $P(\theta \mid \mathcal D)$ |
| partition function $Z$ | evidence $P(\mathcal D)$ |
| free energy $\beta F = -\ln Z$ | $-\ln P(\mathcal D)$ |
| ground state | best fit: the maximum of the posterior |
| system size $N$, or inverse temperature | number of data points $N$ |
| thermal fluctuations, $\propto 1/\sqrt{N}$ | error bars, $\propto 1/\sqrt{N}$ |
| most probable macrostate, saddle point | Laplace approximation |
| sampling by Metropolis Monte Carlo | sampling the posterior by Metropolis Monte Carlo |

- **The number of data points is the system size.** One can equally read $N$ as an inverse temperature that multiplies $e(\theta)$. Collecting data cools the system, and in the limit $N \to \infty$ the posterior freezes into its ground state, the maximum-likelihood estimate.
- **The prior is a field that does not grow.** It adds the fixed term $-\ln P(\theta)$ to the energy, while the likelihood term grows with $N$. A prior matters when data are scarce and is overruled when they are plentiful, unless it gives zero probability, an infinite energy, to the truth.
- **A good prior encodes real knowledge.** The conclusions should be checked against a second reasonable prior. If they change, the data have not yet decided.

The widget draws lifetimes from a molecule with a hidden rate constant and updates the posterior as each one arrives. Press **+1** a few times, then **+100**.

```{anywidget} ../widgets/bayes_update.mjs
{"truth": 1.0, "prior": "flat"}
```

- **The well on the right narrows as $1/\sqrt{N}$.** A hundred times more lifetimes give an error bar ten times smaller.
- **The parabola is a poor fit at first and a good one later.** It is the Laplace approximation of the next section.
- **Choose the strong prior near $k = 3$ and clear the data.** Count the lifetimes that it takes for the data to overrule a prior that is wrong.

### Data concentrate the posterior

How fast does the posterior narrow, and what sets the rate? Let the data take discrete values $x$, and let $n_x$ be the number of data points with the value $x$. The **histogram** of the data is $\hat q(x) = n_x/N$. For independent data the logarithm of the likelihood is a sum over the data points, and collecting equal terms turns it into a sum over the values:

$$
\ln L(\theta) = \sum_x n_x \ln p(x\mid\theta) = -N\Big[\,S(\hat q) + D\big(\hat q\,\|\,p_\theta\big)\Big]
$$

Here $S(\hat q) = -\sum_x \hat q\ln\hat q$ is the entropy of the histogram and $D(\hat q\|p_\theta) = \sum_x \hat q\ln(\hat q/p_\theta)$ is the relative entropy of [Lecture 1.4](../1_stats/Entropy.md), from the histogram to the model.

:::{important} **Concentration of the posterior**

$$
P(\theta \mid \mathcal D) \;\propto\; P(\theta)\; e^{-N\,D(\hat q\,\|\,p_\theta)}
$$

- $\hat q$: the histogram of the data. $p_\theta$: the distribution that the model with the parameters $\theta$ predicts.
- The relation is exact. The entropy of the histogram does not depend on $\theta$ and drops out.
- A parameter value is suppressed exponentially in $N$ times the relative entropy from the data to its model.
- **The best fit is the closest model.** Maximum likelihood minimizes $D(\hat q\,\|\,p_\theta)$.

:::

For continuous data the histogram has no entropy, and only differences are used: $E(\theta) - E(\hat\theta) = N\,\big\langle \ln[\,p(x\mid\hat\theta)/p(x\mid\theta)\,]\big\rangle_{\rm data}$. For the lifetimes this average can be done in closed form,

$$
E(k) - E(\hat k) = N \left[ \frac{k}{\hat k} - 1 - \ln \frac{k}{\hat k} \right] = N\, D\big(p_{\hat k}\, \|\, p_k\big)
$$

the relative entropy between the best-fitting exponential distribution and the one with the rate constant $k$. The red dots in the figure above are this formula, on top of the energy computed from the data.

This is the large deviation form $e^{-NI}$ of [Lecture 1.3](../1_stats/RandomWalk.md) ([Appendix A6](../appendix_a/a6_large_deviations.md)), with the roles exchanged. There the model was fixed, and the question was how unlikely an atypical data set is. The answer is **Sanov's theorem**: the probability that $N$ samples from $p$ have the histogram $q$ is $e^{-ND(q\|p)}$. Here the data are fixed, and the question is how unlikely a model is. The rate function is a relative entropy in both cases.

:::{tip} **Going further: Sanov's theorem, and the posterior from the same count**
:class: dropdown

**Step 1: the probability of one sequence.** Draw $N$ independent samples from a distribution $p(x)$ over $K$ values. A particular sequence in which the value $x$ appears $n_x$ times has the probability

$$
\prod_x p(x)^{n_x} = \exp\Big[N\sum_x q(x)\ln p(x)\Big]
\qquad q(x) = \frac{n_x}{N}
$$

**Step 2: the number of sequences with the same histogram.** This is the multiplicity of a macrostate of Lecture 1.4, a multinomial coefficient. Stirling's formula turns it into an entropy:

$$
\frac{N!}{\prod_x n_x!} \approx e^{N S(q)}
\qquad S(q) = -\sum_x q(x)\ln q(x)
$$

**Step 3: multiply.** The probability of the histogram is the number of sequences times the probability of each:

$$
P(\text{histogram} = q) \approx \exp\Big[-N\sum_x q(x)\ln\frac{q(x)}{p(x)}\Big] = e^{-N D(q\,\|\,p)}
$$

This is Sanov's theorem. The factors left out by Stirling's formula are powers of $N$, and they do not change the exponent.

**Step 4: read the same count backward.** In inference the histogram $\hat q$ is known and the distribution is not. The likelihood of a model $p_\theta$ is the probability of the observed sequence, which is Step 1 alone:

$$
L(\theta) = \exp\Big[N\sum_x \hat q\ln p_\theta\Big] = e^{-N S(\hat q)}\;e^{-N D(\hat q\,\|\,p_\theta)}
$$

Multiplying by the prior and normalizing gives the box above.

- **The two statements use the two slots of the relative entropy.** In Sanov's theorem the histogram varies in the first slot and the model is fixed in the second. In the posterior the histogram is fixed in the first slot and the model varies in the second.
- **The multiplicity $e^{NS(\hat q)}$ is missing from the likelihood.** The data are one particular sequence. The order of independent data carries no information about $\theta$, so this factor would cancel in any case.
- **With unlimited data the histogram becomes the true distribution**, $\hat q \to p_{\rm true}$. The posterior then concentrates on the parameter that minimizes $D(p_{\rm true}\|p_\theta)$. If the model family contains the truth, that is the true parameter. If not, it is the member of the family closest to the truth.
:::

The figure shows the two readings for a molecule with two states, where the model has one parameter, the probability $p$ of state B, and the histogram is one number, the observed fraction $f$.

```{code-cell} python
:tags: [hide-input]
# fig: bi_sanov
# Forward: probability of an observed fraction f for a fixed model. Inverse: posterior of the model for a fixed fraction
def D2(f, p):
    """Relative entropy between two-state distributions with the probabilities f and p of state B."""
    return f * np.log(f / p) + (1 - f) * np.log((1 - f) / (1 - p))

fig, ax = plt.subplots(ncols=2, figsize=(11, 3.9), sharey=True)
u = np.linspace(0.005, 0.995, 500)
ax[0].plot(u, D2(u, 0.3), color=CARDINAL)
ax[1].plot(u, D2(0.3, u), color=CARDINAL)
for N, c, m in [(20, ORANGE, "o"), (100, TEAL, "s")]:
    n = np.arange(1, N)
    ax[0].plot(n / N, -stats.binom.logpmf(n, N, 0.3) / N, m, color=c, ms=4, label=f"$N = {N}$")
    pp = np.linspace(0.03, 0.97, 32)[(0 if N == 100 else 1)::2]
    lp = stats.beta.logpdf(pp, 0.3 * N + 1, 0.7 * N + 1) - stats.beta.logpdf(0.3, 0.3 * N + 1, 0.7 * N + 1)
    ax[1].plot(pp, -lp / N, m, color=c, ms=4)
ax[0].set(xlabel="observed fraction $f$", ylabel=r"$-\ln(\mathrm{probability})\,/\,N$", xlim=(0, 1), ylim=(0, 0.62))
ax[1].set(xlabel="model parameter $p$", xlim=(0, 1))
ax[0].text(0.5, 0.56, r"model fixed, $p = 0.3$", ha="center")
ax[1].text(0.5, 0.56, r"data fixed, $f = 0.3$", ha="center")
ax[0].text(0.63, 0.19, r"$D(f\,\|\,0.3)$", color=CARDINAL)
ax[1].text(0.60, 0.14, r"$D(0.3\,\|\,p)$", color=CARDINAL)
ax[0].legend(loc="upper center", bbox_to_anchor=(0.5, 0.9))
fig.tight_layout()
plt.show()
```

Fig. Left: the probability that $N$ molecules show the fraction $f$ in state B when each is there with the probability 0.3, as $-\ln P/N$, for $N = 20$ (orange) and $N = 100$ (teal). Right: the posterior of $p$ with a flat prior when the observed fraction is 0.3, as $-\ln[P(p\mid\mathcal D)/P(0.3\mid\mathcal D)]/N$. The red curves are the two relative entropies.

- **Left, the forward problem.** The points approach the rate function from above as $N$ grows. The gap is the factor that Stirling's formula leaves out, of order $\ln N/N$.
- **Right, the inverse problem.** The points lie on the curve for every $N$, because the relation in the box is exact.
- **The two curves are different functions.** The relative entropy is not symmetric. Data far from a model are judged by $D(f\|p)$ as a function of $f$, and models far from the data by the same function of $p$.

### The Laplace approximation

Near its minimum any smooth energy is a parabola. This is the starting point of Laplace's method ([Appendix A2](../appendix_a/a2_laplace.md)), and it turns the posterior into a Gaussian.

:::{important} **Laplace approximation**

$$
P(\theta \mid \mathcal D) \approx \mathcal{N}\big(\hat\theta,\; \sigma^2\big)
\qquad
\sigma = \frac{1}{\sqrt{N\, \mathcal I(\hat\theta)}}
$$

$$
\mathcal I(\theta) = -\left\langle \frac{\partial^2 \ln p(x \mid \theta)}{\partial \theta^2} \right\rangle
$$

- $\hat\theta$: the best fit, the minimum of the energy.
- $\mathcal I(\theta)$: the **Fisher information**, the curvature of the energy per data point. It is the stiffness of the well.
- $\sigma$: the error bar on the parameter. It shrinks as $1/\sqrt{N}$.
- For $d$ parameters $\mathcal I$ is a $d \times d$ matrix, and the covariance matrix of the posterior is $(N\mathcal I)^{-1}$.

:::

:::{tip} **Going further: Laplace's method for a posterior**
:class: dropdown

**Step 1: the energy is extensive.** For independent data and a smooth prior

$$
E(\theta) = -\sum_{i=1}^N \ln p(x_i\mid\theta) - \ln P(\theta) = N\,e(\theta) - \ln P(\theta)
$$

The first term grows with $N$ and the second does not. For large $N$ the minimum $\hat\theta$ is the minimum of $e(\theta)$.

**Step 2: expand around the minimum.** The first derivative vanishes at $\hat\theta$:

$$
E(\theta) \approx E(\hat\theta) + \frac{N}{2}\,e''(\hat\theta)\,(\theta - \hat\theta)^2
$$

**Step 3: the curvature is an average over the data.** By the law of large numbers the average over $N$ data points becomes the average over the distribution that produced them:

$$
e''(\hat\theta) = -\frac1N\sum_{i=1}^N\frac{\partial^2\ln p(x_i\mid\theta)}{\partial\theta^2}\bigg|_{\hat\theta}
\;\longrightarrow\; \mathcal I(\hat\theta)
$$

**Step 4: exponentiate.** The posterior is $e^{-E}/Z$:

$$
P(\theta\mid\mathcal D) \approx \sqrt{\frac{N\mathcal I}{2\pi}}\;\exp\Big[-\frac{N\mathcal I}{2}(\theta - \hat\theta)^2\Big]
$$

- **The cubic term of the expansion gives the skewness.** Its relative size is $1/\sqrt{N}$, so the Gaussian is the leading term of an expansion in powers of $1/\sqrt N$.
- **This is the argument of Lecture 1.4** that made the most probable macrostate dominate a sum over macrostates, and the $1/\sqrt{N}$ of the energy fluctuations of [Lecture 3.1](../3_ensembles/nve.md).
- **A flat direction is a soft mode.** Where $\mathcal I$ is small the data do not constrain the parameter, and its error bar is large.
- **The same curvature measures distance between models.** For a small change of the parameter $D(p_\theta\,\|\,p_{\theta + d\theta}) = \tfrac12\mathcal I(\theta)\,d\theta^2$. The Gaussian is the concentration formula of the last section close to the best fit.
:::

For the lifetimes $\ln p = \ln k - kt$, so $\mathcal I(k) = 1/k^2$ and

$$
\sigma_k = \frac{\hat k}{\sqrt{N}}
$$

The relative uncertainty of a rate constant measured from $N$ events is $1/\sqrt{N}$, whatever the rate.

```{code-cell} python
:tags: [hide-input]
def laplace(t):
    """Gaussian approximation to the posterior: center at the maximum, variance 1 / (N * Fisher information)."""
    N, k_hat = len(t), 1 / np.mean(t)
    return k_hat, k_hat / np.sqrt(N)

print("  N    exact posterior sd   Laplace sd   exact 95% interval   Laplace 95% interval")
for N in [5, 20, 100]:
    t = t_all[:N]
    exact = stats.gamma(a=N + 1, scale=1 / t.sum())
    k_hat, sig = laplace(t)
    lo, hi = exact.ppf([0.025, 0.975])
    print(f"{N:4d}   {exact.std():12.3f}   {sig:14.3f}      [{lo:.2f}, {hi:.2f}]         [{k_hat - 1.96 * sig:.2f}, {k_hat + 1.96 * sig:.2f}]")
```

```{code-cell} python
:tags: [hide-input]
# fig: bi_laplace
# Exact posterior of the rate constant against its Laplace approximation for 5, 20 and 100 lifetimes
fig, ax = plt.subplots(ncols=3, figsize=(11.5, 3.5))
for a, N in zip(ax, [5, 20, 100]):
    t = t_all[:N]
    k_hat, sig = laplace(t)
    k = np.linspace(max(1e-3, k_hat - 4.5 * sig), k_hat + 5.5 * sig, 400)
    a.fill_between(k, posterior(k, t), color=TEAL, alpha=0.2, lw=0)
    a.plot(k, posterior(k, t), color=TEAL, label="exact")
    a.plot(k, stats.norm.pdf(k, k_hat, sig), "--", color=CARDINAL, lw=1.8, label="Laplace")
    a.axvline(k_true, color=GRAY, ls="--", lw=1.2)
    a.set(xlabel="rate constant $k$", ylim=(0, None))
    a.text(0.97, 0.9, f"$N = {N}$", transform=a.transAxes, ha="right")
ax[0].set_ylabel(r"$P(k \mid \mathcal{D})$")
ax[1].legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
fig.tight_layout()
plt.show()
```

Fig. The exact posterior of the rate constant (teal) and its Laplace approximation (red, dashed) after 5, 20 and 100 lifetimes. The gray line is the true value.

- **With five lifetimes the exact posterior is skewed**, and the Gaussian misses that. It even gives weight to negative rate constants.
- **With a hundred the two curves coincide.** The approximation is the leading term of an expansion in $1/\sqrt N$, like every saddle-point result in this course.

:::{note} **Example: twenty dwell times**

A single-molecule trace gives $N = 20$ dwell times with the mean $\bar t = 0.50$ s. Find the rate constant with its error bar.

**Solution.** The best fit and the Laplace error bar are

$$
\hat k = \frac{1}{\bar t} = 2.0\ \text{s}^{-1}
\qquad
\sigma_k = \frac{\hat k}{\sqrt N} = \frac{2.0\ \text{s}^{-1}}{\sqrt{20}} = 0.45\ \text{s}^{-1}
$$

so $k = 2.0 \pm 0.45\ \text{s}^{-1}$, and a 95% interval of $\hat k \pm 1.96\,\sigma_k$ runs from 1.1 to $2.9\ \text{s}^{-1}$. The exact posterior with a flat prior is a Gamma distribution with the shape 21 and the rate 10 s. Its central 95% interval runs from 1.30 to $3.09\ \text{s}^{-1}$. It is shifted upward because the exact posterior is skewed. To halve the error bar the experiment needs four times as many events.
:::

### Model comparison: Occam's razor

So far the model was taken for granted. Often it is the question. Do the lifetimes come from **one state** with a single rate constant, or from **two states** that the experiment cannot tell apart, each with its own rate constant?

$$
M_1:\ \ p(t) = k\, e^{-kt}
\qquad\qquad
M_2:\ \ p(t) = w\, k_1 e^{-k_1 t} + (1 - w)\, k_2 e^{-k_2 t}
$$

Fitting cannot decide. $M_1$ is the special case $w = 1$ of $M_2$, so the best fit of $M_2$ is never worse. A model with more parameters always reaches a lower energy. If the best fit were the criterion, the most complicated model on offer would always win.

Bayes' theorem, applied to the models themselves, gives a different criterion. The probability of the data given a model is its evidence, $P(\mathcal D\mid M) = \int L(\theta)\,P(\theta\mid M)\,d\theta = Z_M$, the partition function of its posterior.

:::{important} **Comparing models by their evidence**

$$
\frac{P(M_2 \mid \mathcal D)}{P(M_1 \mid \mathcal D)} = \frac{Z_2}{Z_1}\,\frac{P(M_2)}{P(M_1)}
\qquad
\ln Z_M \approx \ln L_M(\hat\theta) - \frac{d_M}{2} \ln N
$$

- $Z_M$: the evidence of the model $M$. Models are compared by their free energies $-\ln Z_M$, and not by their ground-state energies $-\ln L_M(\hat\theta)$.
- $d_M$: the number of parameters that the data determine. Each costs about $\tfrac12\ln N$.
- The approximation keeps the terms that grow with $N$. Multiplied by $-2$ it is the **Bayesian information criterion**, $\text{BIC} = -2\ln L(\hat\theta) + d\ln N$.

:::

The difference between the free energy and the ground-state energy is an entropy. For one parameter with a prior that is flat over a range $\Lambda$, the saddle point gives

$$
Z \approx L(\hat\theta) \times \frac{\sqrt{2\pi}\, \sigma}{\Lambda}
$$

The second factor is the **Occam factor**. It is the volume of parameter space that fits the data, $\sqrt{2\pi}\,\sigma$, divided by the volume that was allowed before, $\Lambda$. It is smaller than one, and its logarithm is the entropy lost when the data pin the parameter down. Each additional parameter contributes a factor of this kind, and $\sigma \propto 1/\sqrt{N}$ gives the $\tfrac12\ln N$ of the box.

- **A flexible model spreads its prior probability** over a large volume of possible data sets, and so it assigns less to the one that occurred.
- **It wins only if its better fit pays for its lost entropy.** This is **Occam's razor**, and nobody had to put it in. It follows from normalizing probabilities.

:::{tip} **Going further: the evidence by Laplace's method, and the BIC**
:class: dropdown

**Step 1: the evidence is a partition function.** For a model with $d$ parameters

$$
Z = \int e^{-E(\theta)}\,d^d\theta
\qquad E(\theta) = -\ln L(\theta) - \ln P(\theta)
$$

**Step 2: expand the energy around its minimum.** With the matrix of second derivatives $H_{ab} = \partial^2E/\partial\theta_a\partial\theta_b$ at $\hat\theta$,

$$
E(\theta) \approx E(\hat\theta) + \frac12\sum_{a,b}H_{ab}\,(\theta_a - \hat\theta_a)(\theta_b - \hat\theta_b)
$$

**Step 3: do the Gaussian integral** ([Appendix A1](../appendix_a/a1_gaussian.md)):

$$
Z \approx e^{-E(\hat\theta)}\,\frac{(2\pi)^{d/2}}{\sqrt{\det H}}
$$

**Step 4: count the powers of $N$.** The curvature is extensive, $H = N\mathcal I$, so $\det H = N^d\det\mathcal I$:

$$
\ln Z \approx \ln L(\hat\theta) + \ln P(\hat\theta) + \frac d2\ln 2\pi - \frac12\ln\det\mathcal I - \frac d2\ln N
$$

**Step 5: keep what grows.** The first term is of order $N$ and the last of order $\ln N$. The three in the middle do not grow:

$$
\ln Z \approx \ln L(\hat\theta) - \frac d2\ln N
$$

- **Energy against entropy.** The fit is an energy, extensive in the data. The penalty is the entropy of the Gaussian fluctuations around the ground state, the correction to the saddle point of Appendix A2.
- **The prior enters at order one.** A wider prior lowers $\ln P(\hat\theta)$ and with it the evidence. The BIC drops this term, so it is safe only when $\ln N$ is large.
- **A parameter that the data leave undetermined** has no Gaussian peak and does not cost $\tfrac12\ln N$. It costs what its prior range wastes, which the full evidence keeps track of.
- **A check.** For the lifetimes with the prior $P(k) = 1/(k\ln 400)$ the evidence is exact, $Z_1 = (N-1)!/(S^N\ln 400)$. Laplace's method applied to it returns Stirling's formula for $(N-1)!$.
:::

The two evidences are computed here by brute force. The priors are uniform in $\ln k$ between $k = 0.05$ and $k = 20$, since a rate constant is a scale whose order of magnitude is known to within a factor of 400, and uniform in $w$. With $k_1 < k_2$ the two-state model has three parameters, and its likelihood is tabulated on a grid of $5050 \times 33$ points.

```{code-cell} python
:tags: [hide-input]
LNK = np.linspace(np.log(0.05), np.log(20.0), 101)     # grid in ln k
KG, WG = np.exp(LNK), np.linspace(0.0, 1.0, 33)
trap = lambda n: np.r_[0.5, np.ones(n - 2), 0.5]        # trapezoid weights
W1 = trap(101)                                          # prior weights of model 1
W2 = np.triu(np.ones((101, 101)), 1)[:, :, None] * trap(33)   # model 2: k1 < k2, any w

@njit
def loglike_two(dens, wg):
    """ln L of the two-state model on the grid (k1, k2, w). dens[a, i] = k_a exp(-k_a t_i)."""
    nk, n = dens.shape
    out = np.full((nk, nk, len(wg)), -np.inf)
    for a in range(nk):
        for b in range(a + 1, nk):
            for c in range(len(wg)):
                s = 0.0
                for i in range(n):
                    s += np.log(wg[c] * dens[a, i] + (1 - wg[c]) * dens[b, i])
                out[a, b, c] = s
    return out

def log_evidence(ll, w):
    """ln Z: the logarithm of the prior-weighted average of the likelihood over the grid."""
    return special.logsumexp(ll, b=w / w.sum())

def compare(t):
    """Returns ln Z1, max ln L1, ln Z2, max ln L2 for the lifetimes t."""
    dens = KG[:, None] * np.exp(-KG[:, None] * t[None, :])
    ll1, ll2 = np.log(dens).sum(axis=1), loglike_two(dens, WG)
    return log_evidence(ll1, W1), ll1.max(), log_evidence(ll2, W2), ll2.max()
```

Two kinds of synthetic data test the method: lifetimes from a single state with $k = 1$, and lifetimes from two equally populated states with $k_1 = 0.3$ and $k_2 = 3$. Six independent data sets of each kind are analyzed as they grow from 5 to 200 lifetimes.

```{code-cell} python
:tags: [hide-input]
rng_m = np.random.default_rng(3)
Ns = np.array([5, 10, 20, 50, 100, 200])

def one_state(n):
    return rng_m.exponential(1.0, n)

def two_state(n):
    slow = rng_m.random(n) < 0.5
    return np.where(slow, rng_m.exponential(1 / 0.3, n), rng_m.exponential(1 / 3.0, n))

results = {}
for name, draw in [("one state", one_state), ("two states", two_state)]:
    sets = [draw(Ns[-1]) for _ in range(6)]
    results[name] = np.array([[compare(t[:N]) for N in Ns] for t in sets])     # shape (6 sets, 6 sizes, 4)

# check of the quadrature: for model 1 the evidence is known in closed form, Z1 = Gamma(N) / (S^N ln 400)
t = sets[0]
exact = special.gammaln(len(t)) - len(t) * np.log(t.sum()) - np.log(np.log(400.0))
print(f"ln Z1 on the grid {results['two states'][0, -1, 0]:.4f},  exact {exact:.4f}")

r = results["one state"][0, -1]
print("\nOne data set of 200 lifetimes from a single state:")
print("                 best fit ln L    ln(Occam factor)    ln Z")
print(f"  one state    {r[1]:12.2f} {r[0] - r[1]:16.2f} {r[0]:12.2f}")
print(f"  two states   {r[3]:12.2f} {r[2] - r[3]:16.2f} {r[2]:12.2f}")

print("\nTwo-state minus one-state at N = 200, mean of six data sets:")
for name in results:
    r = results[name][:, -1]
    print(f"  data from {name:10s}:  best fit {np.mean(r[:, 3] - r[:, 1]):+6.2f}    ln Z {np.mean(r[:, 2] - r[:, 0]):+6.2f}")
```

```{code-cell} python
:tags: [hide-input]
# fig: bi_occam
# Two-state against one-state model: gain in best-fit log-likelihood and in log-evidence as data accumulate
fig, ax = plt.subplots(ncols=2, figsize=(11, 3.9))
for a, name in zip(ax, ["one state", "two states"]):
    r = results[name]
    dL, dZ = r[:, :, 3] - r[:, :, 1], r[:, :, 2] - r[:, :, 0]
    for i in range(len(r)):
        a.plot(Ns, dL[i], color=ORANGE, lw=0.8, alpha=0.45)
        a.plot(Ns, dZ[i], color=TEAL, lw=0.8, alpha=0.45)
    a.plot(Ns, dL.mean(axis=0), "o-", color=ORANGE, label=r"best fit, $\ln L_2(\hat\theta) - \ln L_1(\hat\theta)$")
    a.plot(Ns, dZ.mean(axis=0), "s-", color=TEAL, label=r"evidence, $\ln Z_2 - \ln Z_1$")
    a.axhline(0, color=GRAY, lw=1.0)
    a.set(xscale="log", xlabel="number of lifetimes $N$")
    a.text(0.04, 0.9, f"data from {name}", transform=a.transAxes)
ax[0].set_ylabel("two-state minus one-state")
ax[0].set_ylim(-2.6, 2.6)
fig.legend(*ax[0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.5, 0.98), ncol=2)
fig.tight_layout()
plt.show()
```

Fig. The two-state model compared with the one-state model as data accumulate: the gain in the best fit (orange) and in the evidence (teal). Thick lines are means of six data sets, thin lines the single sets. Above zero the two-state model is favored. Left: data from one state. Right: data from two states.

- **Data from one state.** The two-state model always fits at least as well, as it must, and the evidence still turns against it, more firmly as data accumulate.
- **Data from two states.** The better fit grows in proportion to $N$, and the entropy cost only as $\ln N$. The evidence for the second state becomes overwhelming. A difference of 3 in $\ln Z$ already means odds of 20 to 1.
- **Twenty lifetimes cannot tell one state from two.** The thin lines scatter on both sides of zero, and the evidence says so.

The table printed above the figure shows where the penalty comes from. For that data set the two-state model gains nothing in the best fit and loses 1.6 in the Occam factor, because two of its three parameters are left undetermined by the data and their prior volume is wasted.

:::{note} **Example: is a second rate constant worth two parameters?**

A two-state model raises the best-fit log-likelihood of 200 lifetimes by 4.0 over a one-state model, with two more parameters. Which model does the evidence favor? What if the gain were 12?

**Solution.** The two extra parameters cost $\tfrac{2}{2}\ln 200 = 5.3$:

$$
\ln\frac{Z_2}{Z_1} \approx 4.0 - 5.3 = -1.3
\qquad
\frac{Z_1}{Z_2} \approx e^{1.3} = 3.7
$$

The one-state model is favored, with odds of about 4 to 1. That is a preference and not a proof. With a gain of 12 the difference is $12 - 5.3 = +6.7$, and the odds are $e^{6.7} \approx 800$ to 1 for two states. The gain in the fit grows in proportion to the number of lifetimes if the second state is real, so collecting three times more data would settle the first case as well.
:::

### Maximum entropy and exponential families

Where do likelihoods and priors come from? Sometimes from a mechanism, as with the exponential lifetimes. When no mechanism is known, the maximum entropy principle of [Lecture 1.4](../1_stats/Entropy.md) supplies the least committal choice: among all distributions that reproduce a set of known averages $\langle f_a \rangle$, take the one with the largest entropy. That lecture carried out the maximization with Lagrange multipliers ([Appendix A5](../appendix_a/a5_legendre.md)).

:::{important} **Exponential family**

$$
p(x \mid \theta) = \frac{1}{Z(\theta)} \exp\Big[ \sum_a \theta_a f_a(x) \Big]
\qquad
\frac{\partial \ln Z}{\partial \theta_a} = \langle f_a \rangle_\theta
$$

- $f_a(x)$: the quantities whose averages are known. $\theta_a$: their conjugate parameters, minus the Lagrange multipliers.
- It is a Boltzmann distribution with the energy $E(x) = -\sum_a \theta_a f_a(x)$, each constrained quantity multiplied by its own field.
- $\ln Z(\theta)$ generates the averages, and its second derivatives are the covariances, $\partial^2\ln Z/\partial\theta_a\partial\theta_b = \langle f_af_b\rangle_\theta - \langle f_a\rangle_\theta\langle f_b\rangle_\theta$.

:::

Every ensemble of module 3 is a member.

| Constrained average | Conjugate parameter $\theta$ | Distribution |
|:--|:--|:--|
| energy $\langle E \rangle$ | $-\beta$ | canonical, $e^{-\beta E}/Z$ ([Lecture 3.1](../3_ensembles/nve.md)) |
| energy and particle number $\langle N \rangle$ | $-\beta$, $\beta\mu$ | grand canonical ([Lecture 3.4](../3_ensembles/npt.md)) |
| energy and volume $\langle V \rangle$ | $-\beta$, $-\beta p$ | isothermal-isobaric |
| energy and magnetization $\langle M \rangle$ | $-\beta$, $\beta h$ | Ising model in a field |
| mean and variance of $x$ | $\mu/\sigma^2$, $-1/2\sigma^2$ | Gaussian |

- **This is Jaynes's reading of statistical mechanics.** The canonical ensemble is the least biased guess about the microstate of a system when all that is known is its average energy. Temperature is the Lagrange multiplier that enforces what is known.
- **The generating relation is an old one.** For the canonical ensemble it is $\langle E \rangle = -\partial \ln Z / \partial \beta$, and the second derivative is the fluctuation formula for the heat capacity.
- **Mechanics enters through the choice of what to constrain.** Maximum entropy does not say which averages matter.

:::{note} **Example: a spring constant from a variance**

A bead in an optical trap at 298 K has the mean position zero and the variance $\langle x^2\rangle = 400\ \text{nm}^2$. Nothing else is known. What is the least biased distribution of its position, and which potential does it correspond to?

**Solution.** With the mean and the variance fixed, maximum entropy gives a Gaussian, $p(x) \propto e^{\theta_2x^2}$ with $\theta_2 = -1/2\sigma^2$. Read as a Boltzmann distribution $e^{-U/k_BT}$, it is a harmonic potential $U = \tfrac12\kappa x^2$ with

$$
\kappa = \frac{k_BT}{\langle x^2\rangle} = \frac{4.11\ \text{pN nm}}{400\ \text{nm}^2} = 0.010\ \text{pN/nm}
$$

This is the equipartition calibration of an optical trap. The principle did not know that the trap is harmonic. It returned the harmonic potential because a variance is all it was told.
:::

### Maximum likelihood is moment matching

Now turn the problem around. Given the samples $x_1, \dots, x_N$, which parameters $\theta$ of an exponential family describe them best? The log-likelihood per sample is

$$
\ell(\theta) = \frac{1}{N} \sum_{i=1}^N \ln p(x_i \mid \theta) = \sum_a \theta_a\, \langle f_a \rangle_{\rm data} - \ln Z(\theta)
$$

with $\langle f_a \rangle_{\rm data} = \tfrac{1}{N} \sum_i f_a(x_i)$. Differentiating with the generating relation of the last box gives the rule.

:::{important} **The learning rule of an exponential family**

$$
\frac{\partial \ell}{\partial \theta_a} = \langle f_a \rangle_{\rm data} - \langle f_a \rangle_{\theta}
$$

- The gradient of the log-likelihood is the **data average minus the model average**.
- At the maximum the two agree, $\langle f_a \rangle_{\hat\theta} = \langle f_a \rangle_{\rm data}$ for every constrained quantity. This is **moment matching**.
- The data enter only through the averages $\langle f_a \rangle_{\rm data}$, the **sufficient statistics**. For the lifetimes that was $\bar t$.

:::

- **Maximum likelihood and maximum entropy are the same calculation.** Fitting an exponential family to data means matching its averages to the data averages, which is the constraint equation of maximum entropy.
- **The problem has a single solution.** The second derivative of $\ell$ is minus the covariance matrix of the $f_a$, which is never positive. So $\ell$ is concave: it has no local maxima, and any uphill method finds the answer.
- **Learning needs a forward calculation.** Each step requires the model averages $\langle f_a \rangle_\theta$. For a small system that is a sum. For a large one it requires Monte Carlo sampling, and this is the whole difficulty of training the Boltzmann machines of [Appendix B3](03_boltzmann_machines.md), whose learning rule is the box above with $f = s_i s_j$.

:::{tip} **Going further: maximum likelihood is minimum relative entropy**
:class: dropdown

**Step 1: the relative entropy from the data to the model.** Insert the exponential family into the definition, with $\hat q$ the histogram of the data:

$$
D\big(\hat q\,\|\,p_\theta\big) = -S(\hat q) - \sum_a\theta_a\langle f_a\rangle_{\rm data} + \ln Z(\theta) = -S(\hat q) - \ell(\theta)
$$

Maximizing $\ell$ and minimizing $D$ are the same problem, as in the concentration box.

**Step 2: the gradient.** Since $\partial\ln Z/\partial\theta_a = \langle f_a\rangle_\theta$,

$$
\frac{\partial D}{\partial\theta_a} = \langle f_a\rangle_\theta - \langle f_a\rangle_{\rm data}
$$

It vanishes when the moments match.

**Step 3: the curvature.** The second derivative is the covariance matrix of the constrained quantities,

$$
\frac{\partial^2D}{\partial\theta_a\partial\theta_b} = \langle f_af_b\rangle_\theta - \langle f_a\rangle_\theta\langle f_b\rangle_\theta
$$

A covariance matrix has no negative eigenvalues, so $D$ is convex in $\theta$ and has one minimum. This matrix is also the Fisher information of the family.

**Step 4: the distance from the best fit.** Subtract the value at the best fit $\hat\theta$, and use $\langle f_a\rangle_{\rm data} = \langle f_a\rangle_{\hat\theta}$:

$$
D\big(\hat q\,\|\,p_\theta\big) - D\big(\hat q\,\|\,p_{\hat\theta}\big)
= \sum_a(\hat\theta_a - \theta_a)\langle f_a\rangle_{\hat\theta} + \ln\frac{Z(\theta)}{Z(\hat\theta)}
= D\big(p_{\hat\theta}\,\|\,p_\theta\big)
$$

- **The data can be replaced by the best-fitting model.** For an exponential family the posterior is $P(\theta\mid\mathcal D) \propto P(\theta)\,e^{-ND(p_{\hat\theta}\|p_\theta)}$. This is the formula found for the lifetimes, and the reason it held exactly.
- **Step 4 is a Pythagorean relation.** The relative entropy from the data to any model of the family is the relative entropy to the best fit plus the one from the best fit to the model.
- **The thermodynamic reading.** $-\ln Z(\theta)$ is a free energy and $\theta$ a set of fields. Step 3 is the statement that a free energy is concave in its fields, the stability condition of Lecture 2.2.
:::

A concrete case: 2000 positions of a particle are recorded, and the potential it moves in is wanted. Take the model $p(x) \propto \exp(\theta_1 x + \theta_2 x^2 + \dots)$, so that the learned energy function is the polynomial $E(x) = -\sum_a \theta_a x^a$ in units of $k_B T$. The moments $\langle x^a \rangle$ are the sufficient statistics. Newton's method climbs the likelihood: the gradient is data minus model, and the curvature is the covariance matrix.

```{code-cell} python
:tags: [hide-input]
def fit_maxent(f_data, F, x, n_iter=30):
    """Find theta so that p(x) ~ exp(theta . f(x)) on the grid x has the averages f_data. F[a] = f_a(x)."""
    dx = x[1] - x[0]
    theta = np.zeros(len(f_data))
    theta[-1] = -0.1                                               # a normalizable starting guess
    for it in range(n_iter):
        p = np.exp(theta @ F - np.max(theta @ F))
        p /= p.sum() * dx
        f_model = F @ p * dx                                       # model averages: the forward problem
        cov = (F * p) @ F.T * dx - np.outer(f_model, f_model)      # their covariance matrix
        theta = theta + np.linalg.solve(cov, f_data - f_model)     # Newton step: data minus model
    return theta, p

# the data: positions in a tilted double well U(x) = (x^2 - 1)^2 + 0.25 x at k_B T = 0.4
kT = 0.4
xg = np.linspace(-2.4, 2.4, 1201)
dxg = xg[1] - xg[0]
U_true = (xg**2 - 1)**2 + 0.25 * xg
p_true = np.exp(-U_true / kT)
p_true /= p_true.sum() * dxg
rng_x = np.random.default_rng(1)
x_data = np.interp(rng_x.random(2000), np.cumsum(p_true) * dxg, xg)

fits = {}
for n_mom in [2, 4]:
    powers = np.arange(1, n_mom + 1)
    theta, p = fit_maxent(np.array([np.mean(x_data**a) for a in powers]), xg[None, :]**powers[:, None], xg)
    fits[n_mom] = (theta, p)
    print(f"{n_mom} moments: theta =", np.round(theta, 2))
print("true potential: -U(x)/kT has theta =", np.round(-np.array([0.25, -2.0, 0.0, 1.0]) / kT, 2))
```

```{code-cell} python
:tags: [hide-input]
# fig: bi_maxent
# Maximum-entropy models of positions in a double well with two and four moments, and the learned potential
fig, ax = plt.subplots(ncols=2, figsize=(11, 3.9))
ax[0].hist(x_data, bins=50, density=True, color="#dee2e6", edgecolor="white", label="2000 samples")
ax[0].plot(xg, fits[2][1], color=ORANGE, label="2 moments")
ax[0].plot(xg, fits[4][1], color=TEAL, label="4 moments")
ax[0].set(xlabel="$x$", ylabel="$p(x)$", xlim=(-2.2, 2.2))
for n_mom, c in [(2, ORANGE), (4, TEAL)]:
    E = -fits[n_mom][0] @ xg[None, :]**np.arange(1, n_mom + 1)[:, None]
    ax[1].plot(xg, E - E.min(), color=c)
ax[1].plot(xg, (U_true - U_true.min()) / kT, "--", color=CARDINAL, lw=1.8, label=r"true $U(x)/k_BT$")
ax[1].set(xlabel="$x$", ylabel=r"energy $/\, k_BT$", xlim=(-2.2, 2.2), ylim=(-0.3, 9))
h0, l0 = ax[0].get_legend_handles_labels()
h1, l1 = ax[1].get_legend_handles_labels()
fig.legend(h0 + h1, l0 + l1, loc="lower center", bbox_to_anchor=(0.5, 0.98), ncol=4)
fig.tight_layout()
plt.show()
```

Fig. Left: 2000 positions of a particle in a tilted double well (gray) and the maximum-entropy models that match two moments (orange) and four moments (teal). Right: the energy functions of the two models and the true potential (red, dashed).

- **Two moments give a Gaussian**, a harmonic potential. It reproduces the mean and the variance exactly and misses the two wells, because nothing it was told distinguishes one broad well from two narrow ones.
- **Four moments give the double well.** The coefficients agree with those of the true potential to within the sampling error of 2000 points. The method was not told the coefficients. It found them by matching averages.
- **A maximum-entropy model is as good as the choice of constraints.** Choosing them is where the physics goes.

### Sampling a posterior

A posterior in one parameter can be plotted. In more dimensions we need what we needed for configurations: samples. The posterior is a Boltzmann distribution with the energy $E(\theta)$, and the Metropolis algorithm of [Lecture 4.3](../4_ising/02_MCMC.md) samples a Boltzmann distribution without knowing its normalization.

:::{important} **Metropolis sampling of a posterior**

$$
P_{\rm acc}(\theta \to \theta') = \min\Big(1,\; e^{-[E(\theta') - E(\theta)]}\Big)
$$

- $\theta'$: a trial value, drawn symmetrically around the present $\theta$. $P_{\rm acc}$: the probability of accepting it.
- $E(\theta) = -\ln L(\theta) - \ln P(\theta)$. The evidence cancels in the ratio, as $Z$ did.
- The average of any function of the parameters over the chain is its posterior average.

:::

The example is a melting curve. A protein unfolds on heating, and a spectroscopic signal reports the fraction of unfolded molecules. For a two-state transition with an enthalpy that does not depend on temperature,

$$
f_U(T) = \frac{1}{1 + e^{\Delta G / RT}}
\qquad
\frac{\Delta G(T)}{RT} = \frac{\Delta H}{R} \left( \frac{1}{T} - \frac{1}{T_m} \right)
$$

The two parameters are the unfolding enthalpy $\Delta H$ and the melting temperature $T_m$, at which $\Delta G = 0$. The data are 16 measurements of $f_U$ between 300 K and 360 K, with Gaussian noise of the standard deviation $\sigma = 0.03$. With flat priors the energy is

$$
E(\Delta H, T_m) = \frac{1}{2 \sigma^2} \sum_i \big[ y_i - f_U(T_i; \Delta H, T_m) \big]^2
$$

which is $\chi^2/2$. A least-squares fit finds the minimum of this energy, the ground state. The posterior is the whole thermal distribution around it.

```{code-cell} python
:tags: [hide-input]
R = 8.314e-3                                             # kJ / (mol K)

def f_unfolded(T, dH, Tm):
    return 1 / (1 + np.exp(dH / R * (1 / T - 1 / Tm)))

rng_d = np.random.default_rng(1)
T_data = np.arange(300.0, 361.0, 4.0)
sigma = 0.03
y_data = f_unfolded(T_data, 300.0, 330.0) + sigma * rng_d.normal(size=T_data.size)      # truth: 300 kJ/mol, 330 K

def E_melt(theta):
    """Energy of the parameters theta = (dH, Tm): minus the log posterior, up to a constant."""
    return 0.5 * np.sum((y_data - f_unfolded(T_data, theta[0], theta[1]))**2) / sigma**2

def metropolis(E, theta0, step, n_steps, rng):
    """Metropolis sampling of exp(-E(theta)) with Gaussian trial moves of size `step` in each parameter."""
    theta = np.array(theta0, dtype=float)
    E_old, chain, accepted = E(theta), np.empty((n_steps, len(theta))), 0
    for i in range(n_steps):
        trial = theta + step * rng.normal(size=theta.size)
        E_new = E(trial)
        if rng.random() < np.exp(E_old - E_new):          # the evidence cancels, as Z did
            theta, E_old, accepted = trial, E_new, accepted + 1
        chain[i] = theta
    return chain, accepted / n_steps

chain, acc = metropolis(E_melt, [250.0, 328.0], np.array([25.0, 0.35]), 60000, np.random.default_rng(2))
chain = chain[5000:]                                      # discard the approach to equilibrium
dH_s, Tm_s = chain.T
dS_s = 1000 * dH_s / Tm_s                                 # unfolding entropy in J / (mol K), from dG(Tm) = 0

# exact reference: the posterior on a grid
H_grid, Tm_grid = np.linspace(200, 480, 281), np.linspace(328.8, 331.2, 241)
P_grid = np.exp(-np.array([[E_melt((h, tm)) for tm in Tm_grid] for h in H_grid]))
P_grid /= P_grid.sum()
gm = lambda p, x: (np.sum(p * x), np.sqrt(np.sum(p * x**2) - np.sum(p * x)**2))

print(f"acceptance {acc:.2f}")
print("                     Metropolis            grid")
print("dH (kJ/mol)   %8.1f +- %5.1f   %8.1f +- %5.1f" % (dH_s.mean(), dH_s.std(), *gm(P_grid.sum(1), H_grid)))
print("Tm (K)        %8.2f +- %5.2f   %8.2f +- %5.2f" % (Tm_s.mean(), Tm_s.std(), *gm(P_grid.sum(0), Tm_grid)))
print("95%% interval of dH: %.0f to %.0f kJ/mol" % tuple(np.percentile(dH_s, [2.5, 97.5])))
print("correlation of dH with Tm: %.2f,  of dH with dS: %.4f" % (np.corrcoef(dH_s, Tm_s)[0, 1], np.corrcoef(dH_s, dS_s)[0, 1]))
```

```{code-cell} python
:tags: [hide-input]
# fig: bi_melting
# Melting curve with posterior samples, the joint posterior of (dH, Tm) against the exact grid, and the same samples as (dH, dS)
fig, ax = plt.subplots(ncols=3, figsize=(12.5, 3.9))
Tf = np.linspace(296, 364, 200)
for i in np.random.default_rng(0).choice(len(chain), 60, replace=False):
    ax[0].plot(Tf, f_unfolded(Tf, *chain[i]), color=TEAL, lw=0.6, alpha=0.3)
ax[0].errorbar(T_data, y_data, yerr=sigma, fmt="o", color="k", ms=4, capsize=2)
ax[0].set(xlabel="temperature (K)", ylabel="fraction unfolded")

ax[1].plot(Tm_s[::20], dH_s[::20], ".", color=TEAL, ms=2.5, alpha=0.5)
order = np.sort(P_grid.ravel())[::-1]                    # density levels that enclose 68% and 95% of the grid posterior
levels = [order[np.searchsorted(np.cumsum(order), q)] for q in (0.95, 0.68)]
ax[1].contour(Tm_grid, H_grid, P_grid, levels=levels, colors=CARDINAL, linewidths=1.5)
ax[1].plot(330.0, 300.0, "*", color=ORANGE, ms=15, mec="k", mew=0.6)
ax[1].set(xlabel="$T_m$ (K)", ylabel=r"$\Delta H$ (kJ/mol)", xlim=(329.0, 331.0), ylim=(240, 440))

ax[2].plot(dS_s[::20], dH_s[::20], ".", color=PURPLE, ms=2.5, alpha=0.5)
ax[2].plot(1000 * 300.0 / 330.0, 300.0, "*", color=ORANGE, ms=15, mec="k", mew=0.6)
ax[2].set(xlabel=r"$\Delta S = \Delta H / T_m$ (J/mol K)", ylabel=r"$\Delta H$ (kJ/mol)", ylim=(240, 440))
fig.tight_layout()
plt.show()
```

Fig. Left: the 16 measurements with their error bars and 60 melting curves drawn from the posterior (teal). Middle: the samples of the chain in the plane of $T_m$ and $\Delta H$, with the contours that enclose 68% and 95% of the exact posterior (red) and the true values (star). Right: the same samples in the plane of $\Delta S$ and $\Delta H$.

- **Error bars with their shape.** $T_m$ is known to a quarter of a kelvin and $\Delta H$ only to about 8%, with a tail toward large values. The melting temperature is set by where the curve crosses one half and the enthalpy by its slope there, and a slope is harder to measure.
- **The uncertainty of anything computed from the parameters.** The unfolding entropy $\Delta S = \Delta H / T_m$ was not a parameter. Its posterior comes for free: evaluate it on every sample.
- **Correlations.** $\Delta H$ and $T_m$ are nearly uncorrelated. $\Delta H$ and $\Delta S$ lie on a line, with a correlation coefficient above 0.999. A set of such fits for related proteins shows a striking **enthalpy-entropy compensation** that is produced by the statistics of fitting and says nothing about the molecules.

The chain agrees with the grid, which is feasible here only because there are two parameters. In the language of the dictionary, the ridge in the right panel is a soft mode of the energy $E(\Delta H, \Delta S)$: moving along it changes the fit very little.

### Reweighting a simulation to match experiment

The last example joins the two halves of the lecture, and it is a method in everyday use in biomolecular simulation. A simulation with an imperfect force field has produced the configurations $x_1, \dots, x_n$, each with the weight $w_i^0 = 1/n$. An experiment measures an ensemble average $\langle f \rangle_{\rm exp}$, and the simulation gets it wrong. Rerunning with a corrected force field is expensive, and it is not obvious how to correct it. Instead, **reweight**: look for new weights $w_i$ that reproduce the experiment and change the ensemble as little as possible, as measured by the relative entropy $D(w\|w^0) = \sum_i w_i \ln (w_i/w_i^0)$.

:::{important} **Maximum-entropy reweighting**

$$
w_i = \frac{w_i^0\, e^{-\lambda f(x_i)}}{\sum_j w_j^0\, e^{-\lambda f(x_j)}}
\qquad
\sum_i w_i\, f(x_i) = \langle f \rangle_{\rm exp}
\qquad
n_{\rm eff} = \frac{1}{\sum_i w_i^2}
$$

- The smallest change of the ensemble is an **exponential tilt** of the weights, with one multiplier $\lambda$ for each measured average, fixed by matching that average.
- It is a change of the potential energy by $\Delta U(x) = k_BT\,\lambda\,f(x)$, linear in what was measured.
- $n_{\rm eff}$: the **effective sample size**, the number of equally weighted configurations that would give the same statistical error.

:::

:::{tip} **Going further: the exponential tilt, and what it costs**
:class: dropdown

**Step 1: the constrained minimum.** Minimize the relative entropy with one multiplier $\lambda$ for the measured average and one, $\alpha$, for the normalization:

$$
\frac{\partial}{\partial w_i}\Big[\sum_jw_j\ln\frac{w_j}{w_j^0} + \lambda\sum_jw_jf(x_j) + \alpha\sum_jw_j\Big] = 0
$$

**Step 2: solve for the weights.**

$$
\ln\frac{w_i}{w_i^0} + 1 + \lambda f(x_i) + \alpha = 0
\quad\Longrightarrow\quad
w_i = \frac{w_i^0\,e^{-\lambda f(x_i)}}{Z(\lambda)}
$$

The normalization is $Z(\lambda) = \big\langle e^{-\lambda f}\big\rangle_0$, an average over the simulated ensemble.

**Step 3: fix the multiplier.** $\ln Z(\lambda)$ generates the average, as a partition function does:

$$
-\frac{\partial\ln Z}{\partial\lambda} = \langle f\rangle_\lambda = \langle f\rangle_{\rm exp}
$$

The left side falls steadily with $\lambda$, because its derivative is minus the variance of $f$. So there is one solution.

**Step 4: read it as a potential.** The configurations were sampled with the weight $e^{-\beta U_0}$. The new weights are those of the potential $U_0 + \Delta U$ with $\Delta U = k_BT\lambda f$, and

$$
\Delta F = -k_BT\ln\big\langle e^{-\beta\Delta U}\big\rangle_0 = -k_BT\ln Z(\lambda)
$$

is the free-energy perturbation formula of [Lecture 5.6](../5_fluids/06_free_energy.md).

- **It is maximum entropy with a reference.** With equal starting weights, minimizing $D(w\|w^0)$ is maximizing the entropy of the weights. The solution is an exponential family with the single constrained quantity $f$, and Step 3 is moment matching.
- **The price is the overlap.** For large $n$ the effective fraction is $n_{\rm eff}/n = 1/\langle (w/w^0)^2\rangle_0$. It falls exponentially with the relative entropy between the two ensembles, which is the overlap problem of free-energy perturbation.
- **Real measurements have error bars.** The Bayesian form of the method does not enforce the average exactly. It minimizes $\tfrac12\chi^2 + \vartheta\,D(w\|w^0)$, a misfit against a relative entropy, with $\vartheta$ the confidence in the force field. This is an energy against an entropy once more.
:::

The test below uses a double well. The force field is the symmetric potential $U_0 = (x^2 - 1)^2$. The true system has an additional tilt, $U = U_0 - 0.2\,x$, which favors the right-hand well, and the experiment reports its exact average position.

```{code-cell} python
:tags: [hide-input]
def tilt(lam, f):
    """Maximum-entropy weights w_i ~ exp(-lam * f_i), normalized."""
    a = -lam * f
    w = np.exp(a - a.max())
    return w / w.sum()

c_true = -0.2                                             # the term the force field is missing: U = U0 + c x
p0 = np.exp(-(xg**2 - 1)**2 / kT)
p0 /= p0.sum() * dxg
p_exp = np.exp(-((xg**2 - 1)**2 + c_true * xg) / kT)
p_exp /= p_exp.sum() * dxg
x_exp = np.sum(xg * p_exp) * dxg                          # the "experimental" average of x

rng_s = np.random.default_rng(5)
x_sim = np.interp(rng_s.random(5000), np.cumsum(p0) * dxg, xg)     # the simulated ensemble, from U0

lam = optimize.brentq(lambda l: tilt(l, x_sim) @ x_sim - x_exp, -10, 10)
w = tilt(lam, x_sim)
print(f"average x: simulation {x_sim.mean():.3f}, experiment {x_exp:.3f}, reweighted {w @ x_sim:.3f}")
print(f"multiplier lambda = {lam:.3f}, so the correction to the potential is {kT * lam:.3f} x   (missing term: {c_true} x)")
print(f"right-well population: simulation {np.mean(x_sim > 0):.3f}, reweighted {w[x_sim > 0].sum():.3f}, true {p_exp[xg > 0].sum() * dxg:.3f}")
print(f"effective sample size: {1 / np.sum(w**2):.0f} of {len(w)}")
```

```{code-cell} python
:tags: [hide-input]
# fig: bi_reweight
# Maximum-entropy reweighting of a double-well ensemble, and the effective sample size against the target average
fig, ax = plt.subplots(ncols=2, figsize=(11, 3.9))
bins = np.linspace(-2, 2, 51)
ax[0].hist(x_sim, bins=bins, density=True, color="#dee2e6", edgecolor="white", label="simulated")
ax[0].hist(x_sim, bins=bins, weights=w, density=True, histtype="step", color=TEAL, lw=2.2, label="reweighted")
ax[0].plot(xg, p_exp, "--", color=CARDINAL, lw=1.8, label="true")
ax[0].set(xlabel="$x$", ylabel="$p(x)$", xlim=(-2, 2))
ax[0].legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)

targets = np.linspace(-1.3, 1.3, 105)
n_eff = []
for xt in targets:
    l = optimize.brentq(lambda l: tilt(l, x_sim) @ x_sim - xt, -300, 300)
    n_eff.append(1 / np.sum(tilt(l, x_sim)**2) / len(x_sim))
ax[1].plot(targets, n_eff, color=TEAL)
ax[1].axvline(x_exp, color=GRAY, ls="--", lw=1.3)
ax[1].axvspan(-1.3, -1.0, color=ORANGE, alpha=0.15, lw=0)
ax[1].axvspan(1.0, 1.3, color=ORANGE, alpha=0.15, lw=0)
ax[1].text(x_exp + 0.03, 0.08, "this\nexperiment", color="k", fontsize=11)
ax[1].set(xlabel=r"target average $\langle x \rangle_{\rm exp}$", ylabel=r"$n_{\rm eff}\,/\,n$", xlim=(-1.3, 1.3), ylim=(0, 1.05))
fig.tight_layout()
plt.show()
```

Fig. Left: the simulated ensemble (gray), the same configurations with the maximum-entropy weights (teal) and the true distribution (red, dashed). Right: the effective fraction of the sample against the target average. The shaded bands are targets beyond the two wells.

- **One measured number recovered the whole distribution**, and the multiplier returned the missing term of the potential. This is partly luck: the true correction was linear in the measured quantity. In general reweighting gives the least biased ensemble that agrees with the measurement, which need not be the truth.
- **The weights become uneven as the target moves away from what was simulated.** A target that only shifts population between the wells costs at most about 60% of the sample.
- **Reweighting cannot create configurations that were not sampled.** A target beyond the wells needs configurations high on the outer walls, which the simulation visited a handful of times, and the effective sample size collapses. This is the overlap problem of importance sampling ([Lecture 4.2](../4_ising/01_MC.md)) seen from another side.

:::{note} **Example: how many configurations are left?**

A simulation of 5000 configurations finds a protein in its compact state 10% of the time. An experiment shows that the compact state is populated 40% of the time, and the ensemble is reweighted to agree. Find the effective sample size.

**Solution.** The observable is the indicator of the compact state, so all compact configurations receive one weight and all others another. Relative to the equal weights $w^0 = 1/n$,

$$
\frac{w}{w^0} = \frac{0.40}{0.10} = 4 \ \ \text{(compact)}
\qquad
\frac{w}{w^0} = \frac{0.60}{0.90} = 0.667 \ \ \text{(other)}
$$

The effective fraction is the inverse of the mean square of these ratios:

$$
\frac{n_{\rm eff}}{n} = \frac{1}{0.10\times 4^2 + 0.90\times 0.667^2} = \frac{1}{1.6 + 0.4} = 0.50
$$

The reweighted ensemble is worth 2500 configurations. Half of the sample was spent to learn that the force field underestimates the compact state by a factor of four.
:::

### Summary

```{list-table}
:header-rows: 1
:widths: 22 38 40

* - Idea
  - Key equation
  - What it says
* - Bayes' theorem
  - $P(\theta\mid\mathcal D) = \dfrac{P(\mathcal D\mid\theta)\,P(\theta)}{P(\mathcal D)}$
  - Posterior is likelihood times prior, normalized by the evidence.
* - Posterior as a Boltzmann distribution
  - $P(\theta\mid\mathcal D) = e^{-E(\theta)}/Z$, $\;E = -\ln L - \ln P(\theta)$
  - The evidence is a partition function. The data are the system size.
* - Concentration
  - $P(\theta\mid\mathcal D) \propto P(\theta)\,e^{-ND(\hat q\|p_\theta)}$
  - A wrong model is ruled out exponentially fast. The rate is a relative entropy.
* - Laplace approximation
  - $\sigma = 1/\sqrt{N\mathcal I(\hat\theta)}$
  - Error bars from the curvature of the energy. They shrink as $1/\sqrt N$.
* - Model comparison
  - $\ln Z_M \approx \ln L_M(\hat\theta) - \dfrac{d_M}{2}\ln N$
  - Models are compared by free energy. Each parameter costs entropy.
* - Exponential family
  - $p(x\mid\theta) = e^{\sum_a\theta_af_a(x)}/Z(\theta)$
  - Maximum entropy with known averages. The ensembles are members.
* - Learning rule
  - $\partial\ell/\partial\theta_a = \langle f_a\rangle_{\rm data} - \langle f_a\rangle_\theta$
  - Fitting is moment matching: data average minus model average.
* - Metropolis for a posterior
  - $P_{\rm acc} = \min\big(1, e^{-[E(\theta') - E(\theta)]}\big)$
  - Samples of the parameters without the evidence.
* - Reweighting
  - $w_i \propto w_i^0\,e^{-\lambda f(x_i)}$, $\;n_{\rm eff} = 1/\sum_iw_i^2$
  - The smallest change of an ensemble that matches an experiment.
```

Further reading: E. T. Jaynes, Phys. Rev. **106**, 620 (1957); D. J. C. MacKay, *Information Theory, Inference, and Learning Algorithms*, chapters 3, 27 and 28; D. S. Sivia and J. Skilling, *Data Analysis: A Bayesian Tutorial*; S. Pressé, K. Ghosh, J. Lee and K. A. Dill, Rev. Mod. Phys. **85**, 1115 (2013); J. W. Pitera and J. D. Chodera, J. Chem. Theory Comput. **8**, 3445 (2012); G. Hummer and J. Köfinger, J. Chem. Phys. **143**, 243150 (2015).

The learning rule, data average minus model average, was applied here to a particle in one dimension, where the model average is an integral on a grid. [Appendix B2](02_hopfield.md) turns to the Ising model, with couplings written down so that chosen patterns become energy minima, the memories of a network. [Appendix B3](03_boltzmann_machines.md) then learns the couplings from data with this rule, and the model average needs Monte Carlo sampling.

### Problems

Problems 1 to 5 come with worked solutions. Problems 6 to 8 are for class and homework, without solutions.

#### Problem 1: Counting photons

A detector records the numbers of photons $n_1, \dots, n_N$ that arrive in $N$ time bins of equal length. The counts are independent and Poisson distributed, $P(n \mid \mu) = \mu^n e^{-\mu} / n!$. (a) Write the likelihood, show that the data enter only through $N$ and the mean count $\bar n$, and find the maximum-likelihood estimate $\hat\mu$. (b) Show that the energy above its minimum is $N$ times the relative entropy between two Poisson distributions, $D(P_a \| P_b) = a \ln(a/b) - a + b$. (c) Find the Fisher information and the Laplace error bar on $\mu$. With $\mu \approx 4$ photons per bin, how many bins are needed to know $\mu$ to 1%?

:::{admonition} **Solution**
:class: dropdown solution

(a) The likelihood is a product over the bins:

$$
L(\mu) = \prod_{i=1}^N\frac{\mu^{n_i}e^{-\mu}}{n_i!} = \frac{\mu^{N\bar n}\,e^{-N\mu}}{\prod_in_i!}
$$

The denominator does not depend on $\mu$. The energy is $E(\mu) = N\mu - N\bar n\ln\mu$ up to a constant, and $dE/d\mu = N - N\bar n/\mu = 0$ gives $\hat\mu = \bar n$.

(b) Subtract the energy at the minimum:

$$
\begin{aligned}
E(\mu) - E(\hat\mu) &= N\Big[\mu - \bar n - \bar n\ln\frac{\mu}{\bar n}\Big] \\
&= N\Big[\bar n\ln\frac{\bar n}{\mu} - \bar n + \mu\Big] = N\,D\big(P_{\bar n}\,\|\,P_\mu\big)
\end{aligned}
$$

The Poisson distributions are an exponential family with the single constrained quantity $n$, so the data can be replaced by the best-fitting model.

(c) For one bin $\ln P = n\ln\mu - \mu - \ln n!$, and $-\partial^2\ln P/\partial\mu^2 = n/\mu^2$. Its average is the Fisher information,

$$
\mathcal I(\mu) = \frac{\langle n\rangle}{\mu^2} = \frac1\mu
\qquad
\sigma_\mu = \frac{1}{\sqrt{N\mathcal I}} = \sqrt{\frac{\hat\mu}{N}}
\qquad
\frac{\sigma_\mu}{\hat\mu} = \frac{1}{\sqrt{N\hat\mu}}
$$

The relative error is one over the square root of the total number of photons, $N\hat\mu$. For 1% that number is $10^4$, which is 2500 bins at 4 photons per bin. Only the total count matters: one long bin with $10^4$ photons would do as well. This is shot noise.
:::

#### Problem 2: Is the coin fair?

A coin is tossed $N$ times and lands heads $n$ times. Compare $M_0$, a fair coin with $\theta = \tfrac12$ and no free parameter, with $M_1$, a coin of unknown bias with a uniform prior on $\theta$. (a) Show that $Z_0 = 2^{-N}$ and $Z_1 = n!\,(N - n)!/(N + 1)!$ for a given sequence of tosses. (b) For $N = 20$ find $Z_1/Z_0$ for $n = 10$, 14 and 17. (c) For $n = N/2$ and large $N$ show that $Z_1/Z_0 \approx \sqrt{\pi/2N}$, and identify this number as an Occam factor.

:::{admonition} **Solution**
:class: dropdown solution

(a) A given sequence with $n$ heads has the likelihood $\theta^n(1 - \theta)^{N - n}$. For the fair coin this is $2^{-N}$, and with no parameter the evidence is the likelihood. For $M_1$ the evidence is the average of the likelihood over the prior, a Beta function integral:

$$
Z_1 = \int_0^1\theta^n(1 - \theta)^{N - n}\,d\theta = \frac{n!\,(N - n)!}{(N + 1)!}
$$

(b) The ratio is $Z_1/Z_0 = 2^N/[(N + 1)\binom{N}{n}]$. With $2^{20} = 1\,048\,576$:

| $n$ | $\binom{20}{n}$ | $Z_1/Z_0$ |
|:--|:--|:--|
| 10 | 184 756 | 0.27 |
| 14 | 38 760 | 1.3 |
| 17 | 1140 | 44 |

Ten heads favor the fair coin by about 4 to 1. Fourteen heads leave the question open, although the best-fitting bias is 0.7. Seventeen heads favor the biased coin by 44 to 1.

(c) Stirling's formula gives $\binom{N}{N/2} \approx 2^N\sqrt{2/\pi N}$, so

$$
\frac{Z_1}{Z_0} \approx \frac{1}{N + 1}\sqrt{\frac{\pi N}{2}} \approx \sqrt{\frac{\pi}{2N}}
$$

At $n = N/2$ the two models fit equally well, $L_1(\hat\theta) = L_0 = 2^{-N}$, so the ratio is the Occam factor of $M_1$ alone. The posterior of $\theta$ has the width $\sigma = \sqrt{\hat\theta(1 - \hat\theta)/N} = 1/(2\sqrt N)$ and the prior has the range $\Lambda = 1$:

$$
\frac{\sqrt{2\pi}\,\sigma}{\Lambda} = \frac{\sqrt{2\pi}}{2\sqrt N} = \sqrt{\frac{\pi}{2N}}
$$

The more data agree with the fair coin, the more firmly the model with a free parameter is rejected, although it fits just as well.
:::

#### Problem 3: Families from constraints

(a) Use maximum entropy to find the distribution of a positive variable $x$ when only $\langle x \rangle$ is known, and when $\langle x \rangle$ and $\langle \ln x \rangle$ are both known. Name the two families. (b) For a real variable with known $\langle x \rangle$ and $\langle x^2 \rangle$ the result is $p(x) = e^{\theta_1 x + \theta_2 x^2}/Z$ with $\theta_2 < 0$. Find $\ln Z(\theta_1, \theta_2)$, express the mean $\mu$ and the variance $\sigma^2$ through $\theta_1$ and $\theta_2$, and verify the generating relations. (c) Show that the maximum-likelihood fit of this family to $N$ samples reproduces the sample mean and the sample variance. (d) Which ensemble follows from constraining $\langle E \rangle$ and $\langle N \rangle$, and what are its two conjugate parameters?

:::{admonition} **Solution**
:class: dropdown solution

(a) With $f = x$ the family is $p(x) = e^{\theta x}/Z$ on $x > 0$, which needs $\theta < 0$. Normalizing and matching the mean gives the **exponential distribution**, $p(x) = e^{-x/\langle x\rangle}/\langle x\rangle$. It is the lifetime distribution of this lecture with $k = 1/\langle x\rangle$. With $f_1 = x$ and $f_2 = \ln x$,

$$
p(x) = \frac{e^{\theta_1x + \theta_2\ln x}}{Z} = \frac{x^{\theta_2}\,e^{\theta_1x}}{Z}
$$

which is the **Gamma distribution** with the shape $\theta_2 + 1$ and the rate $-\theta_1$.

(b) Completing the square, $\theta_1x + \theta_2x^2 = \theta_2(x + \theta_1/2\theta_2)^2 - \theta_1^2/4\theta_2$, and the Gaussian integral gives

$$
\ln Z = \frac12\ln\frac{\pi}{-\theta_2} - \frac{\theta_1^2}{4\theta_2}
$$

The density is a Gaussian centered at $\mu = -\theta_1/2\theta_2$ with $\sigma^2 = -1/2\theta_2$. The generating relations hold:

$$
\frac{\partial\ln Z}{\partial\theta_1} = -\frac{\theta_1}{2\theta_2} = \mu
\qquad
\frac{\partial^2\ln Z}{\partial\theta_1^2} = -\frac{1}{2\theta_2} = \sigma^2
$$

(c) The learning rule vanishes when $\langle x\rangle_\theta = \tfrac1N\sum_ix_i$ and $\langle x^2\rangle_\theta = \tfrac1N\sum_ix_i^2$. The first is $\mu = \bar x$, and the two together give $\sigma^2 = \tfrac1N\sum_i(x_i - \bar x)^2$, the sample variance with the divisor $N$. A model that is told two moments has two parameters to match them, and this family contains only Gaussians. That is why the two-moment curve in the figure of this lecture had to be a Gaussian.

(d) The grand canonical ensemble of Lecture 3.4, $p \propto e^{-\beta E + \beta\mu N}$. The conjugate parameters are $-\beta$ for the energy and $\beta\mu$ for the particle number.
:::

#### Problem 4: Do 95% intervals contain the truth 95% of the time?

An experiment draws $N$ exponential lifetimes with $k = 1$ and reports the central 95% interval of the posterior of $k$. The experiment is repeated many times. (a) With the prior $P(k) \propto 1/k$ the posterior is a Gamma distribution with the shape $N$ and the rate $S = N\bar t$. Show that the interval contains the true value in exactly 95% of the repetitions, for every $N$. (b) With a flat prior the posterior has the shape $N + 1$. Find the fraction of intervals that contain the truth for $N = 3$ and $N = 30$. (c) Why does the difference between the two priors fade as $N$ grows?

:::{admonition} **Solution**
:class: dropdown solution

(a) Look at the product $u = kS$ in two ways. Under the posterior the data are fixed and $k$ is random: $k$ has a Gamma distribution with the shape $N$ and the rate $S$, so $u$ has a Gamma distribution with the shape $N$ and the rate 1. Under repeated sampling $k$ is fixed and the data are random: $S$ is a sum of $N$ exponential lifetimes with the rate $k$, so $S$ has a Gamma distribution with the shape $N$ and the rate $k$, and $u = kS$ again has the shape $N$ and the rate 1. The two distributions of $u$ are the same.

The interval is $q_{0.025}/S \le k \le q_{0.975}/S$, with $q$ the quantiles of the Gamma distribution of shape $N$. It contains the true $k$ when $q_{0.025} \le kS \le q_{0.975}$, and $kS$ has that very distribution under repeated sampling. The probability is 0.95 exactly.

(b) With the flat prior the quantiles are those of the shape $N + 1$, while $kS$ still has the shape $N$ under repeated sampling. With $F_N$ the cumulative distribution of the shape $N$, the coverage is $F_N(q^{(N+1)}_{0.975}) - F_N(q^{(N+1)}_{0.025})$:

| $N$ | coverage, prior $1/k$ | coverage, flat prior |
|:--|:--|:--|
| 3 | 0.950 | 0.895 |
| 30 | 0.950 | 0.945 |

A simulation of 20 000 repetitions gives 0.951 and 0.892 for $N = 3$, and 0.948 and 0.940 for $N = 30$. With the flat prior and three lifetimes the interval lies too high: it misses the truth from above in 9.8% of the repetitions and from below in 0.8%.

(c) The flat prior differs from $1/k$ by one factor of $k$, which acts as one more lifetime with no duration. Its effect on the shape is $N + 1$ against $N$, a relative change of $1/N$. The likelihood term of the energy grows with $N$ and the prior term does not.
:::

#### Problem 5: A loaded die, or a fluke?

A die is rolled 120 times and shows a six 35 times, where 20 are expected. (a) Use Sanov's theorem to estimate the probability that a fair die shows this fraction of sixes, and compare with the exact binomial probability. (b) Take the probability $p$ of a six as unknown, with a flat prior. Find the posterior probability that $p \le 1/6$, and compare it with the answer to (a). (c) Compare the evidence of the fair die with that of a die with unknown $p$, and split the result into a gain in fit and an Occam factor.

:::{admonition} **Solution**
:class: dropdown solution

(a) Only two outcomes matter, a six or not. The observed fraction is $f = 35/120 = 0.292$ and the model has $p = 1/6$:

$$
\begin{aligned}
D(f\,\|\,p) &= 0.292\ln\frac{0.292}{0.167} + 0.708\ln\frac{0.708}{0.833} \\
&= 0.1632 - 0.1151 = 0.0481
\end{aligned}
$$

Sanov's theorem gives $e^{-ND} = e^{-5.77} = 3.1\times10^{-3}$. The exact binomial probability of 35 sixes is $2.5\times10^{-4}$, twelve times smaller. The difference is the factor that Stirling's formula leaves out, $1/\sqrt{2\pi Nf(1 - f)} = 0.080$. The exponent is right and the prefactor is a power of $N$. The probability of 35 sixes or more is $4.6\times10^{-4}$.

(b) With a flat prior the posterior of $p$ is proportional to $p^{35}(1 - p)^{85}$, a Beta distribution. The probability that $p \le 1/6$ is its cumulative distribution at $1/6$, which is $2.5\times10^{-4}$. Both answers are governed by the same exponent, $e^{-ND(f\|1/6)}$: in (a) as the probability of the data given the model, in (b) as the weight of the model given the data.

(c) The evidences are $Z_0 = (1/6)^{35}(5/6)^{85}$ for the fair die and $Z_1 = 35!\,85!/121!$ for the die with unknown $p$, as in Problem 2. Their ratio is

$$
\frac{Z_1}{Z_0} = 33
$$

The gain in fit is $L_1(\hat p)/L_0 = e^{ND} = e^{5.77} = 321$. The Occam factor is the width of the posterior over the range of the prior, with $\sigma = \sqrt{f(1 - f)/N} = 0.041$:

$$
\sqrt{2\pi}\,\sigma = 0.104
\qquad
321\times0.104 = 33
$$

The die is loaded, with odds of 33 to 1. That is far less dramatic than the probability of $2.5\times10^{-4}$ in part (a) suggests, because the alternative model has to pay for its free parameter.
:::

#### Problem 6: Project, reweighting a simulation

Write a Metropolis simulation of a particle in the double well $U_0(x) = (x^2 - 1)^2$ at $k_B T = 0.4$, and a function that finds the maximum-entropy weights that reproduce the target average $\langle x \rangle = 0.3$. (a) Verify the multiplier: find by numerical integration the tilt $c$ for which the potential $U_0 + c\,x$ has $\langle x \rangle = 0.3$ exactly, and check that $k_B T\, \lambda = c$ within the statistical error. (b) Verify the free energy: compare $-k_B T \ln \langle e^{-\lambda x} \rangle_0$ from the simulation with $-k_B T \ln (Z_c/Z_0)$ from numerical integration. (c) Plot the effective sample size against the target average. Beyond which target has the simulation lost 90% of its sample? The configurations of a Metropolis chain are correlated. How does this change the effective sample size, and how would you account for it? (d) Now constrain $\langle x^2 \rangle$ in place of $\langle x \rangle$. To which change of the potential does this correspond, and which property of the double well does it adjust?

#### Problem 7: The evidence in closed form

For the one-state model with the prior $P(k) = 1/(k\ln 400)$ on $0.05 \le k \le 20$, the evidence of $N$ lifetimes with the total time $S$ is $Z_1 = (N - 1)!/(S^N\ln 400)$, when the posterior lies well inside the range of the prior. (a) Derive this result. (b) Apply Laplace's method to the same integral in the variable $\ln k$, and show that the result is $Z_1$ with the factorial replaced by Stirling's formula. (c) For $N = 200$ and $\bar t = 1$, compare the exact $\ln Z_1$ with the two-term approximation $\ln L(\hat k) - \tfrac12\ln N$. Which term of Step 4 of the derivation accounts for most of the difference? (d) The Akaike criterion uses the penalty $d$ in place of $\tfrac{d}{2}\ln N$. For which $N$ do the two criteria charge the same, and which one is more willing to accept an extra parameter for large data sets?

#### Problem 8: A wrong prior, live

Use the widget of this lecture. (a) With the flat prior, add lifetimes one at a time and record the width of the 95% interval after 4, 16, 64 and 256 lifetimes. Plot it against $N$ on logarithmic axes and read off the exponent. (b) Choose the strong prior near $k = 3$ and clear the data. This prior is $k^{11}e^{-4k}$. Using the dropdown on conjugate priors, how many lifetimes with which total time is it equivalent to? (c) Predict the number of lifetimes after which the posterior mean lies closer to the true value than to 3, and test the prediction with the widget. (d) A prior that is zero above $k = 2$ is applied to a molecule with $k = 2.5$. Describe the posterior after a very large number of lifetimes, using the concentration formula.
