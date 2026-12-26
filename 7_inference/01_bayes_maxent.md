---
kernelspec:
  name: python3
  display_name: Python 3
---

# Bayesian Inference and Maximum Entropy

[Slides for this lecture](https://dpotoyan.github.io/Statmech4ChemBio/slides/7_inference/01_bayes_maxent.html)

:::{admonition} **What you will learn**

- Inference is statistical mechanics run backward: from data to a model, with **Bayes' theorem** as the only rule.
- A **posterior** is a Boltzmann distribution over parameters. Its energy is minus the log of likelihood times prior, its partition function is the **evidence**, and the number of data points plays the role of system size.
- With many data the posterior concentrates as $e^{-N D_{\rm KL}}$, and the **Laplace approximation** (a saddle point) gives error bars from the **Fisher information**.
- The evidence compares models and penalizes flexible ones automatically: **Occam's razor** as an energy–entropy trade-off.
- **Maximum entropy** distributions are exponential families, and fitting one by maximum likelihood is **moment matching**: data average minus model average.
- How to sample a posterior with the **Metropolis** algorithm, and how to **reweight** a simulated ensemble so that it agrees with an experiment.

:::

## Statistical mechanics, run backward

Every lecture so far solved a **forward problem**. A model was given (an energy function, a temperature) and we computed what would be observed: averages, fluctuations, distributions, rates. An experimentalist faces the opposite situation. The observations are given, and the model that produced them is the unknown. This is the **inverse problem**, or **inference**.

| | Given | Wanted |
|:--|:--|:--|
| Forward (statistical mechanics) | energy function $E(x)$, temperature | data: $\langle A \rangle$, $g(r)$, lifetimes, melting curves |
| Inverse (inference) | data | parameters of $E(x)$, or the choice between two models |

The forward problem has one answer. The inverse problem does not: a finite, noisy data set is compatible with many models, some more plausible than others. The honest answer is therefore a probability distribution over models, and the rule for computing it is Bayes' theorem.

### Bayes' theorem

The [probability lecture](../1_stats/Probabilities_Counting.md) introduced Bayes' theorem for two events. For a model with parameters $\theta$ and data $D$ it reads

$$
P(\theta \mid D) = \frac{P(D \mid \theta)\, P(\theta)}{P(D)}, \qquad P(D) = \int P(D \mid \theta)\, P(\theta)\, d\theta .
$$

- The **likelihood** $P(D \mid \theta)$ is the forward problem: the probability of the data if the parameters were $\theta$. As a function of $\theta$ for fixed data it is written $L(\theta)$.
- The **prior** $P(\theta)$ is what we know about $\theta$ before the experiment: its sign, its order of magnitude, the result of an earlier measurement.
- The **posterior** $P(\theta \mid D)$ is what we know afterward. It is the answer to the inverse problem.
- The **evidence** $P(D)$ normalizes the posterior. It looks like a nuisance, and it will turn out to be the quantity that compares models.

The standard first example is the bias of a coin. Here we use an example from the previous module.

### A rate constant from lifetimes

A single molecule hops between two conformations, and an experiment records how long it stays in one of them before leaving: the **lifetimes** (or dwell times) $t_1, \dots, t_N$. The [reaction rates lecture](../6_kinetics/03_rates.md) showed that when barrier crossing is a rare event the lifetimes are exponentially distributed,

$$
p(t \mid k) = k\, e^{-k t},
$$

with $k$ the rate constant. The lifetimes are independent, so the likelihood of the whole data set is a product:

$$
L(k) = \prod_{i=1}^{N} k\, e^{-k t_i} = k^{N} e^{-k N \bar t}, \qquad \bar t = \frac{1}{N} \sum_i t_i .
$$

The data enter only through $N$ and the mean lifetime $\bar t$. The likelihood is largest at the **maximum-likelihood estimate**

$$
\hat k = \frac{1}{\bar t},
$$

which is what anyone would have guessed. Bayes' theorem gives more: the whole distribution of rate constants compatible with the data. With a flat prior the posterior is proportional to the likelihood, and normalizing it gives a Gamma distribution,

$$
P(k \mid D) = \frac{(N \bar t)^{N+1}}{N!}\; k^{N} e^{-k N \bar t} .
$$

A prior of the form $k^{a_0 - 1} e^{-b_0 k}$ only shifts the two exponents, to $k^{a_0 - 1 + N} e^{-(b_0 + N \bar t) k}$, so a conjugate prior costs nothing extra. We draw 100 lifetimes from a molecule with $k = 1$ and look at the posterior after the first 3, 10, 30 and 100 of them.

```{code-cell} python
:tags: [hide-input]
import numpy as np
import matplotlib.pyplot as plt
from numba import njit
from scipy import stats, special, optimize

rng = np.random.default_rng(7)
k_true = 1.0
t_all = rng.exponential(1 / k_true, size=100)          # 100 lifetimes of one molecule

def posterior(k, t, a0=1.0, b0=0.0):
    '''Posterior density of the rate k given the lifetimes t. Prior ~ k^(a0-1) exp(-b0 k); the default is flat.'''
    return stats.gamma.pdf(k, a=a0 + len(t), scale=1 / (b0 + np.sum(t)))

def energy(k, t):
    '''E(k) = -ln likelihood of the lifetimes t.'''
    return -len(t) * np.log(k) + k * np.sum(t)
```

```{code-cell} python
:tags: [hide-input]
# fig: bi_posterior
# The posterior of the rate constant after 3, 10, 30 and 100 lifetimes, as a density and as an energy
k = np.linspace(0.02, 3.2, 600)
colors = ['#9ecae1', '#4292c6', '#2171b5', '#08306b']
fig, ax = plt.subplots(ncols=2, figsize=(11, 3.9))
for N, c in zip([3, 10, 30, 100], colors):
    t = t_all[:N]
    k_hat = 1 / t.mean()
    ax[0].plot(k, posterior(k, t), color=c, lw=2.2, label=f'$N = {N}$')
    ax[1].plot(k, energy(k, t) - energy(k_hat, t), color=c, lw=2.2)
    kk = k[::25]                                         # check: the energy is N times a relative entropy
    ax[1].plot(kk, N * (np.log(k_hat / kk) + kk / k_hat - 1), 'o', color=c, ms=3.5)
ax[0].axvline(k_true, color='darkorange', ls='--', lw=1.5, label='true $k$')
ax[0].set(xlabel='rate constant $k$', ylabel=r'posterior $P(k \mid D)$', xlim=(0, 3.2))
ax[0].legend(fontsize=9)
ax[1].axvline(k_true, color='darkorange', ls='--', lw=1.5)
ax[1].plot([], [], 'o', color='gray', ms=3.5, label=r'$N\, D_{\rm KL}(p_{\hat k}\, \| \, p_k)$')
ax[1].set(xlabel='rate constant $k$', ylabel=r'energy $E(k) - E(\hat k)$', xlim=(0, 3.2), ylim=(0, 12))
ax[1].legend(fontsize=9, loc='upper center')
for a in ax:
    a.grid(True, ls=':', alpha=0.5)
fig.tight_layout()
plt.show()
```

After three lifetimes almost any rate between 0.3 and 3 is plausible. After a hundred the posterior is a narrow peak near the true value. Nothing was fitted along the way: every curve is the same formula with more data in it.

## A dictionary between inference and statistical mechanics

Write the posterior as an exponential:

$$
P(\theta \mid D) = \frac{e^{-E(\theta)}}{Z}, \qquad
E(\theta) = -\ln P(D \mid \theta) - \ln P(\theta), \qquad
Z = \int e^{-E(\theta)}\, d\theta = P(D) .
$$

This is a **Boltzmann distribution** over the parameters, at $k_B T = 1$. The energy of a parameter value is low when it explains the data well and agrees with the prior. The evidence is the partition function. The right panel of the figure above shows the energy landscape of the rate constant: one well, which deepens with every lifetime that arrives.

Every concept of the earlier modules has a counterpart.

| Statistical mechanics | Inference |
|:--|:--|
| configuration $x$ | parameters $\theta$ |
| energy $\beta E(x)$ | $E(\theta) = -\ln \text{likelihood} - \ln \text{prior}$ |
| Boltzmann distribution $e^{-\beta E}/Z$ | posterior $P(\theta \mid D)$ |
| partition function $Z$ | evidence $P(D)$ |
| free energy $\beta F = -\ln Z$ | $-\ln P(D)$ |
| ground state | best fit: maximum of the posterior (maximum likelihood for a flat prior) |
| system size $N$, or inverse temperature | number of data points $N$ |
| thermal fluctuations, $\propto 1/\sqrt{N}$ | error bars, $\propto 1/\sqrt{N}$ |
| most probable macrostate, saddle point | Laplace approximation |
| sampling by Metropolis Monte Carlo | sampling the posterior by Metropolis Monte Carlo |

Two rows deserve a comment.

**The number of data points is the system size.** For independent data the log-likelihood is a sum of $N$ terms, so the energy is extensive: $E(\theta) = N\, e(\theta) - \ln P(\theta)$, with $e(\theta)$ the energy per data point. For the lifetimes, $e(k) = k \bar t - \ln k$. One can equally read $N$ as an inverse temperature multiplying $e(\theta)$: collecting data cools the system, and in the limit $N \to \infty$ the posterior freezes into its ground state, the maximum-likelihood estimate.

**The prior is a field that does not grow.** It contributes a fixed term $-\ln P(\theta)$ to the energy, while the likelihood term grows with $N$. A prior matters when data are scarce and is overwhelmed when they are plentiful, unless it assigns zero probability (infinite energy) to the truth. Common sense about priors follows from the energy picture: use them to encode real knowledge, and check that the conclusions do not hinge on them. The widget at the end of the page lets you watch a wrong prior lose.

## Large data: concentration and the Laplace approximation

### The energy is a relative entropy

How fast does the posterior narrow? Subtract the energy at its minimum. For the lifetimes,

$$
E(k) - E(\hat k) = N \left[ \frac{k}{\hat k} - 1 - \ln \frac{k}{\hat k} \right] = N\, D_{\rm KL}\big(p_{\hat k}\, \|\, p_k\big),
$$

where $D_{\rm KL}(p_{\hat k} \| p_k) = \int p(t \mid \hat k) \ln \dfrac{p(t \mid \hat k)}{p(t \mid k)}\, dt$ is the [relative entropy](../1_stats/Entropy.md) between the best-fitting exponential distribution and the one with rate $k$. The dots in the figure above are this formula, on top of the energy computed from the data. With a flat prior,

$$
P(k \mid D) \propto e^{-N\, D_{\rm KL}(p_{\hat k} \| p_k)} .
$$

The statement is general. For any model, $-\tfrac{1}{N} \ln L(\theta)$ is the average of $-\ln p(x \mid \theta)$ over the data, and its excess over the best fit, $\big\langle \ln [\, p(x \mid \hat\theta) / p(x \mid \theta) ]\big\rangle_{\rm data}$, measures how much worse $\theta$ describes the data than $\hat\theta$ does. A parameter value is suppressed exponentially in $N$ times that distance.

This is the [large deviation](../1_stats/RandomWalk.md) form $e^{-N I}$ ([Appendix A6](../appendix/a6_large_deviations.md)) with the roles exchanged. There the model was fixed and we asked how unlikely an atypical data set is. Here the data are fixed and we ask how unlikely a model is. The rate function is a relative entropy in both cases.

### Saddle point: the Laplace approximation

Near its minimum any smooth energy is a parabola, the starting point of Laplace's method ([Appendix A2](../appendix/a2_laplace.md)). Expanding to second order,

$$
E(\theta) \approx E(\hat\theta) + \frac{N}{2}\, I(\hat\theta)\, (\theta - \hat\theta)^2,
\qquad
I(\theta) = -\left\langle \frac{\partial^2 \ln p(x \mid \theta)}{\partial \theta^2} \right\rangle ,
$$

where $I(\theta)$ is the **Fisher information**: the curvature of the energy per data point, or the stiffness of the well. The posterior is then a Gaussian.

:::{important} **Laplace approximation**

For $N$ independent data points and a smooth prior,

$$
P(\theta \mid D) \approx \mathcal{N}\!\left(\hat\theta,\; \sigma^2\right), \qquad \sigma = \frac{1}{\sqrt{N\, I(\hat\theta)}} .
$$

The error bar on a parameter is set by the curvature of the log-likelihood and shrinks as $1/\sqrt{N}$.
:::

This is the same saddle-point argument that made the [most probable macrostate](../1_stats/Entropy.md) dominate a sum over macrostates, and the same $1/\sqrt{N}$ that makes [energy fluctuations](../3_ensembles/nvt.md) negligible in a large system. A flat direction in parameter space (small $I$) is a soft mode: the data do not constrain it, and the error bar is large.

For the lifetimes, $\ln p = \ln k - k t$, so $I(k) = 1/k^2$ and

$$
\sigma_k = \frac{\hat k}{\sqrt{N}} .
$$

The relative uncertainty of a rate constant measured from $N$ events is $1/\sqrt{N}$, whatever the rate.

```{code-cell} python
:tags: [hide-input]
def laplace(t):
    '''Gaussian approximation to the posterior: centre at the maximum, variance 1 / (N * Fisher information).'''
    N, k_hat = len(t), 1 / np.mean(t)
    return k_hat, k_hat / np.sqrt(N)

print('  N    exact posterior sd   Laplace sd   exact 95% interval   Laplace 95% interval')
for N in [5, 20, 100]:
    t = t_all[:N]
    exact = stats.gamma(a=N + 1, scale=1 / t.sum())
    k_hat, sig = laplace(t)
    lo, hi = exact.ppf([0.025, 0.975])
    print(f'{N:4d}   {exact.std():12.3f}   {sig:14.3f}      [{lo:.2f}, {hi:.2f}]         [{k_hat - 1.96 * sig:.2f}, {k_hat + 1.96 * sig:.2f}]')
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
    a.fill_between(k, posterior(k, t), color='steelblue', alpha=0.25)
    a.plot(k, posterior(k, t), color='steelblue', lw=2.4, label='exact')
    a.plot(k, stats.norm.pdf(k, k_hat, sig), 'k--', lw=1.6, label='Laplace')
    a.axvline(k_true, color='darkorange', ls='--', lw=1.3)
    a.set(xlabel='rate constant $k$', title=f'$N = {N}$', ylim=(0, None))
    a.grid(True, ls=':', alpha=0.5)
ax[0].set_ylabel(r'$P(k \mid D)$')
ax[0].legend(fontsize=9)
fig.tight_layout()
plt.show()
```

With five lifetimes the exact posterior is skewed (a rate cannot be negative, and large rates are hard to exclude) and the Gaussian misses that. With a hundred the two curves coincide. The approximation is the leading term of an expansion in $1/N$, like every saddle-point result in this course.

:::{admonition} **Example: twenty dwell times**
:class: dropdown

A single-molecule trace gives $N = 20$ dwell times with mean $\bar t = 0.50$ s. What is the rate constant, with an error bar?

- Maximum likelihood: $\hat k = 1/\bar t = 2.0\ \mathrm{s^{-1}}$.
- Laplace: $\sigma = \hat k/\sqrt{N} = 2.0/\sqrt{20} = 0.45\ \mathrm{s^{-1}}$, so $k = 2.0 \pm 0.45\ \mathrm{s^{-1}}$ and a 95% interval of roughly $1.1$ to $2.9\ \mathrm{s^{-1}}$.
- Exact (flat prior): the posterior is a Gamma distribution with shape $N + 1 = 21$ and rate $N \bar t = 10$ s. The cell below gives its 95% interval, $1.30$ to $3.09\ \mathrm{s^{-1}}$: shifted upward, because the exact posterior is skewed.

To halve the error bar you need four times as many events.
:::

```{code-cell} python
:tags: [hide-input]
exact = stats.gamma(a=21, scale=1 / 10.0)
print('exact posterior: mean %.2f, sd %.2f, 95%% interval %.2f to %.2f per second' % (exact.mean(), exact.std(), *exact.ppf([0.025, 0.975])))
```

## Model comparison: Occam's razor

So far the model was taken for granted. Often it is the question. Do the lifetimes come from **one state** with a single rate, or from **two states** that the experiment cannot tell apart, each with its own rate?

$$
M_1:\ \ p(t) = k\, e^{-kt}
\qquad\qquad
M_2:\ \ p(t) = w\, k_1 e^{-k_1 t} + (1 - w)\, k_2 e^{-k_2 t}
$$

Fitting cannot decide. $M_1$ is the special case $w = 1$ of $M_2$, so the best fit of $M_2$ is never worse. A model with more parameters always reaches a lower energy. If the best fit were the criterion we would always choose the most complicated model on offer.

Bayes' theorem, applied to the models themselves, gives a different criterion:

$$
\frac{P(M_2 \mid D)}{P(M_1 \mid D)} = \frac{P(D \mid M_2)}{P(D \mid M_1)} \times \frac{P(M_2)}{P(M_1)},
\qquad
P(D \mid M) = \int L(\theta)\, P(\theta \mid M)\, d\theta = Z_M .
$$

The probability of the data given a model is its **evidence**, the partition function of its posterior. Models are compared by their free energies $-\ln Z_M$, not by their ground-state energies.

### Energy against entropy

The difference between the two is an entropy. Evaluate $Z$ for a one-parameter model by the saddle point, with a prior that is flat over a range $\Lambda$:

$$
Z \approx L(\hat\theta) \times \frac{\sqrt{2\pi}\, \sigma}{\Lambda},
\qquad
-\ln Z \approx \underbrace{-\ln L(\hat\theta)}_{\text{energy of the best fit}} \; - \; \underbrace{\ln \frac{\sqrt{2\pi}\, \sigma}{\Lambda}}_{\text{entropy}} .
$$

The second factor, the **Occam factor**, is the fraction of the prior range that survives the data: the volume of parameter space that fits, $\sqrt{2\pi}\,\sigma$, divided by the volume that was allowed, $\Lambda$. It is smaller than one, and its logarithm is the entropy lost when the data pin the parameters down. Every additional parameter contributes a factor of this kind. With $\sigma \propto 1/\sqrt{N}$, a model with $d$ well-determined parameters has

$$
\ln Z \approx \ln L(\hat\theta) - \frac{d}{2} \ln N + \text{terms that do not grow with } N .
$$

A flexible model spreads its prior probability over a large volume of possible data sets, and so assigns less to the one that occurred. It wins only if its better fit pays for its lost entropy. That is **Occam's razor**, and nobody had to put it in: it is a consequence of normalizing probabilities.

### One state or two?

We compute both evidences by brute force. The priors are uniform in $\ln k$ between $k = 0.05$ and $k = 20$ (a rate is a scale: we know its order of magnitude to within a factor of 400), and uniform in $w$. With $k_1 < k_2$, the two-state model has three parameters, and its likelihood is tabulated on a grid of $5050 \times 33$ points.

```{code-cell} python
:tags: [hide-input]
LNK = np.linspace(np.log(0.05), np.log(20.0), 101)     # grid in ln k
KG, WG = np.exp(LNK), np.linspace(0.0, 1.0, 33)
trap = lambda n: np.r_[0.5, np.ones(n - 2), 0.5]        # trapezoid weights
W1 = trap(101)                                          # prior weights of model 1
W2 = np.triu(np.ones((101, 101)), 1)[:, :, None] * trap(33)   # model 2: k1 < k2, any w

@njit
def loglike_two(dens, wg):
    '''ln L of the two-state model on the grid (k1, k2, w). dens[a, i] = k_a exp(-k_a t_i).'''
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
    '''ln Z: the logarithm of the prior-weighted average of the likelihood over the grid.'''
    return special.logsumexp(ll, b=w / w.sum())

def compare(t):
    '''Returns ln Z1, max ln L1, ln Z2, max ln L2 for the lifetimes t.'''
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
for name, draw in [('one state', one_state), ('two states', two_state)]:
    sets = [draw(Ns[-1]) for _ in range(6)]
    results[name] = np.array([[compare(t[:N]) for N in Ns] for t in sets])     # shape (6 sets, 6 sizes, 4)

# check of the quadrature: for model 1 the evidence is known in closed form, Z1 = Gamma(N) / (S^N ln 400)
t = sets[0]
exact = special.gammaln(len(t)) - len(t) * np.log(t.sum()) - np.log(np.log(400.0))
print(f'ln Z1 on the grid {results["two states"][0, -1, 0]:.4f},  exact {exact:.4f}')

r = results['one state'][0, -1]
print('\nOne data set of 200 lifetimes from a single state:')
print('                 best fit ln L    ln(Occam factor)    ln Z')
print(f'  one state    {r[1]:12.2f} {r[0] - r[1]:16.2f} {r[0]:12.2f}')
print(f'  two states   {r[3]:12.2f} {r[2] - r[3]:16.2f} {r[2]:12.2f}')

print('\nTwo-state minus one-state at N = 200, mean of six data sets:')
for name in results:
    r = results[name][:, -1]
    print(f'  data from {name:10s}:  best fit {np.mean(r[:, 3] - r[:, 1]):+6.2f}    ln Z {np.mean(r[:, 2] - r[:, 0]):+6.2f}')
```

```{code-cell} python
:tags: [hide-input]
# fig: bi_occam
# Two-state against one-state model: gain in best-fit log-likelihood and in log-evidence as data accumulate
fig, ax = plt.subplots(ncols=2, figsize=(11, 3.9))
for a, name in zip(ax, ['one state', 'two states']):
    r = results[name]
    dL, dZ = r[:, :, 3] - r[:, :, 1], r[:, :, 2] - r[:, :, 0]
    for i in range(len(r)):
        a.plot(Ns, dL[i], color='darkorange', lw=0.8, alpha=0.45)
        a.plot(Ns, dZ[i], color='steelblue', lw=0.8, alpha=0.45)
    a.plot(Ns, dL.mean(axis=0), 'o-', color='darkorange', lw=2.2, label=r'best fit: $\ln L_2(\hat\theta) - \ln L_1(\hat\theta)$')
    a.plot(Ns, dZ.mean(axis=0), 's-', color='steelblue', lw=2.2, label=r'evidence: $\ln Z_2 - \ln Z_1$')
    a.axhline(0, color='k', lw=0.8)
    a.set(xscale='log', xlabel='number of lifetimes $N$', title=f'data from {name}')
    a.grid(True, ls=':', alpha=0.5)
ax[0].set_ylabel('two-state minus one-state')
ax[0].set_ylim(-2.6, 2.6)
ax[0].legend(fontsize=9, loc='upper left')
ax[0].text(0.97, 0.06, 'two-state model favoured above 0', transform=ax[0].transAxes, ha='right', fontsize=9)
fig.tight_layout()
plt.show()
```

When the data come from one state (left) the two-state model always fits at least as well, as it must, and the evidence still turns against it, more firmly as data accumulate. The table shows where the penalty comes from: for this data set the two-state model gains nothing in the best fit and loses 1.6 in the Occam factor, because two of its three parameters are left undetermined by the data and their prior volume is wasted. When there really are two states (right) the better fit grows in proportion to $N$, the entropy cost grows only as $\ln N$, and the evidence for the second state becomes overwhelming. A difference of 3 in $\ln Z$ already means odds of 20 to 1.

The thin lines are the six individual data sets. With few lifetimes they scatter on both sides of zero: twenty lifetimes cannot tell one state from two, and the evidence says so.

## Maximum entropy and exponential families

Where do likelihoods and priors come from? Sometimes from a mechanism, as with the exponential lifetimes. When no mechanism is known, the [maximum entropy principle](../1_stats/Entropy.md) supplies the least committal choice: among all distributions that reproduce a set of known averages $\langle f_a \rangle$, take the one with the largest entropy. The entropy lecture carried out the maximization with Lagrange multipliers. In the notation of this lecture the result is

$$
p(x \mid \theta) = \frac{1}{Z(\theta)} \exp\Big[ \sum_a \theta_a f_a(x) \Big],
\qquad
Z(\theta) = \sum_x \exp\Big[ \sum_a \theta_a f_a(x) \Big],
$$

where the parameters $\theta_a$ are minus the Lagrange multipliers ([Appendix A5](../appendix/a5_legendre.md)). A distribution of this form is called an **exponential family**. It is a Boltzmann distribution with the energy $E(x) = -\sum_a \theta_a f_a(x)$: a sum of the constrained quantities, each multiplied by its own conjugate field.

### The ensembles are inferences

Every ensemble of [module 3](../3_ensembles/nve.md) is a member.

| Constrained average | Conjugate parameter $\theta$ | Distribution |
|:--|:--|:--|
| energy $\langle E \rangle$ | $-\beta$ | canonical, $e^{-\beta E}/Z$ |
| energy and particle number $\langle N \rangle$ | $-\beta$, $\beta\mu$ | grand canonical |
| energy and volume $\langle V \rangle$ | $-\beta$, $-\beta P$ | isothermal–isobaric |
| energy and magnetization $\langle M \rangle$ | $-\beta$, $\beta h$ | Ising model in a field |
| mean and variance of $x$ | $\mu/\sigma^2$, $-1/2\sigma^2$ | Gaussian |

This is Jaynes's reading of statistical mechanics: the canonical ensemble is the least biased guess about the microstate of a system when all that is known is its average energy, and temperature is the Lagrange multiplier that enforces what is known. The laws of mechanics enter through the choice of what to constrain.

The partition function generates the averages and the fluctuations, as it did for the canonical ensemble:

$$
\frac{\partial \ln Z}{\partial \theta_a} = \langle f_a \rangle_\theta,
\qquad
\frac{\partial^2 \ln Z}{\partial \theta_a\, \partial \theta_b} = \langle f_a f_b \rangle_\theta - \langle f_a \rangle_\theta \langle f_b \rangle_\theta .
$$

The first relation is $\langle E \rangle = -\partial \ln Z / \partial \beta$ in general dress, and the second is the fluctuation formula for the heat capacity.

### Maximum likelihood is moment matching

Now turn the problem around. We have samples $x_1, \dots, x_N$ and want the parameters $\theta$ of an exponential family that describe them best. The log-likelihood per sample is

$$
\ell(\theta) = \frac{1}{N} \sum_{i=1}^N \ln p(x_i \mid \theta) = \sum_a \theta_a\, \langle f_a \rangle_{\rm data} - \ln Z(\theta),
$$

where $\langle f_a \rangle_{\rm data} = \tfrac{1}{N} \sum_i f_a(x_i)$. Differentiate, using the first relation above:

:::{important} **The learning rule of an exponential family**

$$
\frac{\partial \ell}{\partial \theta_a} = \langle f_a \rangle_{\rm data} - \langle f_a \rangle_{\theta}
$$

The gradient of the log-likelihood is the **data average minus the model average**. At the maximum the two agree: $\langle f_a \rangle_{\hat\theta} = \langle f_a \rangle_{\rm data}$ for every constrained quantity.
:::

Three consequences follow.

- **Maximum likelihood and maximum entropy are the same calculation.** Fitting an exponential family to data means matching its averages to the data averages, which is the constraint equation of maximum entropy. The data enter only through the averages $\langle f_a \rangle_{\rm data}$, the **sufficient statistics**. For the lifetimes that was $\bar t$.
- **The problem has a single solution.** The second derivative of $\ell$ is minus the covariance matrix of the $f_a$, which is never positive, so $\ell$ is concave: no local maxima, and any uphill method finds the answer.
- **Learning needs a forward calculation.** Each step requires the model averages $\langle f_a \rangle_\theta$, which is the forward problem of statistical mechanics. For a small system it is a sum. For a large one it requires Monte Carlo sampling, and that is the whole difficulty of training the [Boltzmann machines](02_energy_models.md) of the next lecture, whose learning rule is the boxed equation with $f = s_i s_j$.

### Learning a potential from samples

A concrete case: 2000 positions of a particle are recorded, and we want the potential it moves in. Take the model $p(x) \propto \exp(\theta_1 x + \theta_2 x^2 + \dots)$, so that the learned energy function is the polynomial $E(x) = -\sum_a \theta_a x^a$ in units of $k_B T$. The moments $\langle x^a \rangle$ are the sufficient statistics. Newton's method climbs the likelihood: the gradient is data minus model, and the curvature is the covariance matrix.

```{code-cell} python
:tags: [hide-input]
def fit_maxent(f_data, F, x, n_iter=30):
    '''Find theta so that p(x) ~ exp(theta . f(x)) on the grid x has the averages f_data. F[a] = f_a(x).'''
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
    print(f'{n_mom} moments: theta =', np.round(theta, 2))
print('true potential: -U(x)/kT has theta =', np.round(-np.array([0.25, -2.0, 0.0, 1.0]) / kT, 2))
```

```{code-cell} python
:tags: [hide-input]
# fig: bi_maxent
# Maximum-entropy models of positions in a double well with two and four moments, and the learned potential
fig, ax = plt.subplots(ncols=2, figsize=(11, 3.9))
ax[0].hist(x_data, bins=50, density=True, color='lightgray', label='2000 samples')
ax[0].plot(xg, fits[2][1], color='darkorange', lw=2.2, label=r'2 moments: $\langle x \rangle, \langle x^2 \rangle$')
ax[0].plot(xg, fits[4][1], color='steelblue', lw=2.4, label=r'4 moments: $\langle x \rangle \dots \langle x^4 \rangle$')
ax[0].set(xlabel='$x$', ylabel='$p(x)$', xlim=(-2.2, 2.2))
ax[0].legend(fontsize=9, loc='upper left')
for n_mom, c in [(2, 'darkorange'), (4, 'steelblue')]:
    E = -fits[n_mom][0] @ xg[None, :]**np.arange(1, n_mom + 1)[:, None]
    ax[1].plot(xg, E - E.min(), color=c, lw=2.3, label=f'learned, {n_mom} moments')
ax[1].plot(xg, (U_true - U_true.min()) / kT, 'k--', lw=1.6, label=r'true $U(x)/k_BT$')
ax[1].set(xlabel='$x$', ylabel=r'energy $/\, k_BT$', xlim=(-2.2, 2.2), ylim=(-0.3, 9))
ax[1].legend(fontsize=9, loc='upper center')
for a in ax:
    a.grid(True, ls=':', alpha=0.5)
fig.tight_layout()
plt.show()
```

With the mean and the variance as the only constraints, maximum entropy returns a Gaussian, that is, a harmonic potential. It reproduces both averages exactly and misses the two wells, because nothing it was told distinguishes one broad well from two narrow ones. With four moments the learned energy is the double well, and its coefficients are those of the true potential to within the sampling error of 2000 points. The method did not know the potential was a quartic polynomial with those coefficients: it found the coefficients by matching averages.

A maximum-entropy model is exactly as good as the choice of constraints. Choosing them is where the physics goes.

## Sampling a posterior

A posterior in one parameter can be plotted. In more dimensions we need what we needed for configurations: samples. The posterior is a Boltzmann distribution with energy $E(\theta)$, and the [Metropolis algorithm](../4_ising/02_MCMC.md) samples a Boltzmann distribution without knowing its normalization. Nothing has to change except the meaning of the symbols. The walker moves in parameter space, and the evidence, which we do not know, cancels in the acceptance ratio just as $Z$ did.

### A melting curve

A protein unfolds on heating, and a spectroscopic signal reports the fraction of unfolded molecules. For a two-state transition with a temperature-independent enthalpy,

$$
f_U(T) = \frac{1}{1 + e^{\Delta G / RT}}, \qquad \frac{\Delta G(T)}{RT} = \frac{\Delta H}{R} \left( \frac{1}{T} - \frac{1}{T_m} \right),
$$

with two parameters: the unfolding enthalpy $\Delta H$ and the melting temperature $T_m$, where $\Delta G = 0$. The data are 16 measurements of $f_U$ between 300 K and 360 K with Gaussian noise of standard deviation $\sigma = 0.03$. With flat priors the energy is

$$
E(\Delta H, T_m) = \frac{1}{2 \sigma^2} \sum_i \big[ y_i - f_U(T_i; \Delta H, T_m) \big]^2 ,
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
    '''Energy of the parameters theta = (dH, Tm): minus the log posterior, up to a constant.'''
    return 0.5 * np.sum((y_data - f_unfolded(T_data, theta[0], theta[1]))**2) / sigma**2

def metropolis(E, theta0, step, n_steps, rng):
    '''Metropolis sampling of exp(-E(theta)) with Gaussian trial moves of size `step` in each parameter.'''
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

print(f'acceptance {acc:.2f}')
print('                     Metropolis            grid')
print('dH (kJ/mol)   %8.1f +- %5.1f   %8.1f +- %5.1f' % (dH_s.mean(), dH_s.std(), *gm(P_grid.sum(1), H_grid)))
print('Tm (K)        %8.2f +- %5.2f   %8.2f +- %5.2f' % (Tm_s.mean(), Tm_s.std(), *gm(P_grid.sum(0), Tm_grid)))
print('95%% interval of dH: %.0f to %.0f kJ/mol' % tuple(np.percentile(dH_s, [2.5, 97.5])))
print('correlation of dH with Tm: %.2f,  of dH with dS: %.4f' % (np.corrcoef(dH_s, Tm_s)[0, 1], np.corrcoef(dH_s, dS_s)[0, 1]))
```

```{code-cell} python
:tags: [hide-input]
# fig: bi_melting
# Melting curve with posterior samples, the joint posterior of (dH, Tm) against the exact grid, and the same samples as (dH, dS)
fig, ax = plt.subplots(ncols=3, figsize=(12.5, 3.9))
Tf = np.linspace(296, 364, 200)
for i in np.random.default_rng(0).choice(len(chain), 60, replace=False):
    ax[0].plot(Tf, f_unfolded(Tf, *chain[i]), color='steelblue', lw=0.6, alpha=0.3)
ax[0].errorbar(T_data, y_data, yerr=sigma, fmt='o', color='k', ms=4, capsize=2, label='data')
ax[0].plot([], [], color='steelblue', lw=1.5, label='60 posterior samples')
ax[0].set(xlabel='temperature (K)', ylabel='fraction unfolded')
ax[0].legend(fontsize=9, loc='upper left')

ax[1].plot(Tm_s[::20], dH_s[::20], '.', color='steelblue', ms=2.5, alpha=0.5)
order = np.sort(P_grid.ravel())[::-1]                    # density levels that enclose 68% and 95% of the grid posterior
levels = [order[np.searchsorted(np.cumsum(order), q)] for q in (0.95, 0.68)]
ax[1].contour(Tm_grid, H_grid, P_grid, levels=levels, colors='k', linewidths=1.3)
ax[1].plot(330.0, 300.0, '*', color='darkorange', ms=14, label='truth')
ax[1].plot([], [], 'k-', lw=1.3, label='exact: 68% and 95%')
ax[1].set(xlabel='$T_m$ (K)', ylabel=r'$\Delta H$ (kJ/mol)', xlim=(329.0, 331.0), ylim=(240, 440))
ax[1].legend(fontsize=9, loc='upper right')

ax[2].plot(dS_s[::20], dH_s[::20], '.', color='crimson', ms=2.5, alpha=0.5)
ax[2].plot(1000 * 300.0 / 330.0, 300.0, '*', color='darkorange', ms=14)
ax[2].set(xlabel=r'$\Delta S = \Delta H / T_m$ (J/mol K)', ylabel=r'$\Delta H$ (kJ/mol)', ylim=(240, 440))
for a in ax:
    a.grid(True, ls=':', alpha=0.5)
fig.tight_layout()
plt.show()
```

The chain agrees with the grid, which is feasible here only because there are two parameters. Three things can be read from the samples that a single best fit does not give.

- **Error bars with their shape.** $T_m$ is known to a quarter of a kelvin and $\Delta H$ only to about 8%, with a tail toward large values. The melting temperature is set by where the curve crosses one half, the enthalpy by its slope there, and a slope is harder to measure.
- **Uncertainty of anything computed from the parameters.** The unfolding entropy $\Delta S = \Delta H / T_m$ was not a parameter. Its posterior comes for free: evaluate it on every sample.
- **Correlations.** $\Delta H$ and $T_m$ are nearly uncorrelated. $\Delta H$ and $\Delta S$ lie on a line (right panel), with a correlation coefficient above 0.999. An analysis that reports the two with independent error bars throws that away, and a set of such fits for related proteins will show a striking **enthalpy–entropy compensation** that is produced by the statistics of fitting and says nothing about the molecules. Whether parameters look correlated depends on how the model is parametrized, and the posterior keeps track of it.

In the language of the dictionary, the ridge in the right panel is a soft mode of the energy $E(\Delta H, \Delta S)$: moving along it changes the fit very little.

## Application: reweighting a simulation to match experiment

The last example joins the two halves of the lecture, and it is a method in everyday use in biomolecular simulation.

A simulation with an imperfect force field has produced an ensemble of configurations $x_1, \dots, x_n$, each with weight $w_i^0 = 1/n$. An experiment measures an ensemble average, $\langle f \rangle_{\rm exp}$, and the simulation gets it wrong: $\tfrac{1}{n} \sum_i f(x_i) \neq \langle f \rangle_{\rm exp}$. Rerunning with a corrected force field is expensive, and it is not obvious how to correct it. Instead, **reweight**: look for new weights $w_i$ that reproduce the experiment while changing the ensemble as little as possible. The measure of change is the relative entropy:

$$
\text{minimize}\quad D_{\rm KL}(w \| w^0) = \sum_i w_i \ln \frac{w_i}{w_i^0}
\qquad \text{subject to} \qquad \sum_i w_i\, f(x_i) = \langle f \rangle_{\rm exp} .
$$

This is the maximum entropy problem again, with the simulated ensemble as the reference, and the solution has the same form:

$$
w_i = \frac{w_i^0\, e^{-\lambda f(x_i)}}{\sum_j w_j^0\, e^{-\lambda f(x_j)}} .
$$

The minimal correction is an **exponential tilt** of the weights, with one Lagrange multiplier $\lambda$ per measured average, fixed by the moment-matching condition of the previous section. Physically the tilt is a change of the potential energy by $\Delta U(x) = k_B T\, \lambda\, f(x)$: the smallest correction to the force field, in the sense of relative entropy, is linear in the observables that were measured. The normalization in the denominator is $\langle e^{-\beta \Delta U} \rangle_0$, so the free energy cost of the correction is the [free-energy perturbation](../6_kinetics/04_fluctuation_theorems.md) formula of Zwanzig, $\Delta F = -k_B T \ln \langle e^{-\beta \Delta U} \rangle_0$.

The test below uses a double well. The "force field" is the symmetric potential $U_0 = (x^2 - 1)^2$. The "true" system has an additional tilt, $U = U_0 - 0.2\,x$, which favors the right-hand well, and the "experiment" reports its exact average position.

```{code-cell} python
:tags: [hide-input]
def tilt(lam, f):
    '''Maximum-entropy weights w_i ~ exp(-lam * f_i), normalized.'''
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
print(f'average x: simulation {x_sim.mean():.3f}, experiment {x_exp:.3f}, reweighted {w @ x_sim:.3f}')
print(f'multiplier lambda = {lam:.3f}, so the correction to the potential is {kT * lam:.3f} x   (missing term: {c_true} x)')
print(f'right-well population: simulation {np.mean(x_sim > 0):.3f}, reweighted {w[x_sim > 0].sum():.3f}, true {p_exp[xg > 0].sum() * dxg:.3f}')
print(f'effective sample size: {1 / np.sum(w**2):.0f} of {len(w)}')
```

```{code-cell} python
:tags: [hide-input]
# fig: bi_reweight
# Maximum-entropy reweighting of a double-well ensemble, and the effective sample size against the target average
fig, ax = plt.subplots(ncols=2, figsize=(11, 3.9))
bins = np.linspace(-2, 2, 51)
ax[0].hist(x_sim, bins=bins, density=True, color='lightgray', label='simulated ensemble')
ax[0].hist(x_sim, bins=bins, weights=w, density=True, histtype='step', color='steelblue', lw=2.2, label='reweighted')
ax[0].plot(xg, p_exp, 'k--', lw=1.6, label='true distribution')
ax[0].set(xlabel='$x$', ylabel='$p(x)$', xlim=(-2, 2))
ax[0].legend(fontsize=9, loc='upper left')

targets = np.linspace(-1.3, 1.3, 105)
n_eff = []
for xt in targets:
    l = optimize.brentq(lambda l: tilt(l, x_sim) @ x_sim - xt, -300, 300)
    n_eff.append(1 / np.sum(tilt(l, x_sim)**2) / len(x_sim))
ax[1].plot(targets, n_eff, color='steelblue', lw=2.4)
ax[1].axvline(x_exp, color='k', ls='--', lw=1.3, label='this experiment')
ax[1].axvspan(-1.3, -1.0, color='crimson', alpha=0.1)
ax[1].axvspan(1.0, 1.3, color='crimson', alpha=0.1, label='beyond the wells')
ax[1].set(xlabel=r'target average $\langle x \rangle_{\rm exp}$', ylabel='effective fraction of the samples', xlim=(-1.3, 1.3), ylim=(0, 1.05))
ax[1].legend(fontsize=9, loc='lower left', bbox_to_anchor=(0.12, 0.02))
for a in ax:
    a.grid(True, ls=':', alpha=0.5)
fig.tight_layout()
plt.show()
```

One number from the experiment was enough to recover the whole distribution, and the multiplier returns the missing term of the potential. That success is partly luck: the true correction happened to be linear in the measured quantity. In general reweighting gives the least-biased ensemble compatible with the measurement, which is the best available answer and need not be the truth.

The right panel is the warning that comes with every reweighting method. The weights become uneven as the target moves away from what was simulated, and the **effective sample size** $n_{\rm eff} = 1/\sum_i w_i^2$ falls. A target that only shifts population between the two wells costs at most about 60% of the samples. A target beyond the wells, $|\langle x \rangle| > 1$, needs configurations high on the outer walls, which the simulation visited a handful of times, and the effective sample size collapses. Reweighting can redistribute the configurations that were sampled. It cannot create configurations that were not. This is the overlap problem of [importance sampling](../4_ising/01_MC.md) and of free-energy perturbation, seen from a third side.

Real measurements have error bars. The Bayesian version of the method does not enforce the experimental average exactly: it balances the misfit $\chi^2/2$ against the relative entropy, an energy against an entropy once more.

## Run it live

The widget draws lifetimes from a molecule with a hidden rate constant and updates the posterior as each one arrives. Watch the energy well on the right narrow, and check the status line against $1/\sqrt{N}$. Then switch to the strong prior centred on $k = 3$, clear the data, and count how many lifetimes it takes for the data to overrule it.

```{anywidget} ../widgets/bayes_update.mjs
{"truth": 1.0, "prior": "flat"}
```

## Takeaways

- **Inference is the inverse problem**, and Bayes' theorem solves it: posterior $\propto$ likelihood $\times$ prior. The answer is a distribution over parameters.
- **The posterior is a Boltzmann distribution** with energy $-\ln(\text{likelihood} \times \text{prior})$. The evidence is its partition function, the best fit is its ground state, and the number of data points is its system size.
- **Data concentrate the posterior** as $e^{-N D_{\rm KL}}$. Near the best fit it is a Gaussian of width $1/\sqrt{N I}$, where the Fisher information $I$ is the curvature of the energy per data point.
- **Models are compared by free energy**, not by ground-state energy. The evidence charges every parameter an entropy for the prior volume the data rule out, which is Occam's razor.
- **Maximum entropy gives exponential families**, the ensembles of statistical mechanics among them. Fitting one is moment matching, with gradient "data average minus model average".
- **The tools of the forward problem carry over.** Metropolis samples posteriors, and reweighting a simulated ensemble to match an experiment is an exponential tilt, limited by the overlap between what was simulated and what is true.

## Problems

1. **Counting photons.** A detector records the numbers of photons $n_1, \dots, n_N$ that arrive in $N$ time bins of equal length. The counts are independent and Poisson distributed, $P(n \mid \mu) = \mu^n e^{-\mu} / n!$. (a) Write the likelihood and show that the data enter only through $N$ and the mean count $\bar n$. Find the maximum-likelihood estimate $\hat\mu$. (b) Show that the energy above its minimum is $E(\mu) - E(\hat\mu) = N\, D_{\rm KL}(P_{\hat\mu} \| P_\mu)$, with $D_{\rm KL}(P_a \| P_b) = a \ln(a/b) - a + b$ for two Poisson distributions. (c) Compute the Fisher information and the Laplace error bar on $\mu$. If $\mu \approx 4$ photons per bin, how many bins are needed to know $\mu$ to 1%? Express the answer as a total number of photons and comment.

2. **Do 95% intervals contain the truth 95% of the time?** Write a program that repeats the following experiment 20,000 times: draw $N$ exponential lifetimes with $k = 1$, compute the central 95% interval of the posterior of $k$, and record whether it contains the true value. (a) With the prior $P(k) \propto 1/k$ the posterior is a Gamma distribution with shape $N$ and rate $N \bar t$. Show that $2 k N \bar t$ then has the same distribution under the posterior (data fixed, $k$ random) as under repeated sampling ($k$ fixed, data random), so that the coverage must be exactly 95% for every $N$. Verify this with the program for $N = 3$ and $N = 30$. (b) With a flat prior the posterior has shape $N + 1$. Compute the exact coverage, $F_N(q_{0.975}) - F_N(q_{0.025})$, where $q$ are quantiles of a Gamma distribution of shape $N + 1$ and $F_N$ is the cumulative distribution of one of shape $N$, and check that the program reproduces it for $N = 3$. (c) How does the difference between the two priors depend on $N$, and why?

3. **Is the coin fair?** A coin is tossed $N$ times and lands heads $n$ times. Compare $M_0$, a fair coin with $\theta = \tfrac12$ and no free parameter, with $M_1$, a coin of unknown bias with a uniform prior on $\theta$. (a) Show that $Z_0 = 2^{-N}$ and $Z_1 = n!\,(N - n)!/(N + 1)!$ for a given sequence of tosses. (b) For $N = 20$ compute the ratio $Z_1/Z_0$ for $n = 10$, $14$ and $17$. Which outcomes favor the biased coin, and how strongly? (c) For $n = N/2$ and large $N$ use Stirling's formula to show that $Z_1/Z_0 \approx \sqrt{\pi/2N}$, and identify this number as the Occam factor of the section on model comparison: the width of the posterior of $\theta$ divided by the width of its prior.

4. **Families from constraints.** (a) Use maximum entropy to find the distribution of a positive variable $x$ when only $\langle x \rangle$ is known, and when $\langle x \rangle$ and $\langle \ln x \rangle$ are both known. Name the two families. (b) For a real variable with known $\langle x \rangle$ and $\langle x^2 \rangle$ the result is $p(x) = e^{\theta_1 x + \theta_2 x^2}/Z$ with $\theta_2 < 0$. Compute $\ln Z(\theta_1, \theta_2)$, express the mean $\mu$ and variance $\sigma^2$ in terms of $\theta_1$ and $\theta_2$, and verify that $\partial \ln Z/\partial \theta_1 = \mu$ and $\partial^2 \ln Z/\partial \theta_1^2 = \sigma^2$. (c) Show that the maximum-likelihood fit of this family to $N$ samples reproduces the sample mean and the sample variance, and explain why the two-moment curve in the figure of this page had to be a Gaussian. (d) Which [ensemble](../3_ensembles/npt.md) follows from constraining $\langle E \rangle$ and $\langle N \rangle$, and what are its two conjugate parameters?

5. **Reweighting a simulation.** Write a Metropolis simulation of a particle in the double well $U_0(x) = (x^2 - 1)^2$ at $k_B T = 0.4$, and a function that finds the maximum-entropy weights reproducing a target average $\langle x \rangle = 0.3$. (a) Verify the multiplier: find by numerical quadrature the tilt $c$ for which the potential $U_0 + c\,x$ has $\langle x \rangle = 0.3$ exactly, and check that $k_B T\, \lambda = c$ within the statistical error. (b) Verify the free energy: compare $-k_B T \ln \langle e^{-\lambda x} \rangle_0$ from the simulation with $-k_B T \ln (Z_c/Z_0)$ from quadrature. (c) Plot the effective sample size against the target average. Beyond which target has the simulation lost 90% of its samples? Is the Metropolis chain's own correlation time a further reduction, and how would you account for it? (d) Now constrain $\langle x^2 \rangle$ instead of $\langle x \rangle$. To what change of the potential does this correspond, and which physical property of the double well does it adjust?

## References

- E. T. Jaynes, *Information theory and statistical mechanics*, Phys. Rev. **106**, 620 (1957).
- D. J. C. MacKay, *Information Theory, Inference, and Learning Algorithms* (Cambridge University Press, 2003), chapters 3, 27 and 28.
- D. S. Sivia and J. Skilling, *Data Analysis: A Bayesian Tutorial*, 2nd edition (Oxford University Press, 2006).
- S. Pressé, K. Ghosh, J. Lee and K. A. Dill, *Principles of maximum entropy and maximum caliber in statistical physics*, Rev. Mod. Phys. **85**, 1115 (2013).
- J. W. Pitera and J. D. Chodera, *On the use of experimental observations to bias simulated ensembles*, J. Chem. Theory Comput. **8**, 3445 (2012).
- G. Hummer and J. Köfinger, *Bayesian ensemble refinement by replica simulations and reweighting*, J. Chem. Phys. **143**, 243150 (2015).
