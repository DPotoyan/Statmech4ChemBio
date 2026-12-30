---
kernelspec:
  name: python3
  display_name: Python 3
---

# B3. Boltzmann Machines: Learning the Couplings from Data

[Slides for this lecture](https://dpotoyan.github.io/Statmech4ChemBio/slides/appendix_b/03_boltzmann_machines.html)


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

- A **Boltzmann machine** is an Ising model whose couplings and fields are fitted to data by maximum likelihood. It is the maximum entropy model that has the means and the pair correlations of the data.
- The **learning rule** is the data average minus the model average of $s_is_j$. The log-likelihood has a single maximum, so learning cannot get trapped.
- **Correlations are not couplings.** Two spins that do not interact are correlated through the spins between them. Learning the model separates direct from indirect effects.
- The error of a learned coupling falls as $1/\sqrt M$ with the number of samples. Its size is set by the **Fisher information**, the matrix of fluctuations of the model.
- The model average is the expensive part: every learning step is a sampling problem. **Mean-field inversion** and the **pseudolikelihood** avoid it.
- **Hidden units** generate the interactions among three and more spins that pair couplings cannot express. In a **restricted Boltzmann machine** each layer is sampled exactly given the other, and **contrastive divergence** trains it with short chains.

:::

### Correlations are not couplings

An experiment that records many units at once returns correlations: which neurons fire together, which positions of a protein sequence vary together, which birds of a flock turn together. An explanation needs interactions: which neurons are connected, which residues touch. The two are not the same.

The figure shows a model of ten spins. They sit on a ring with a ferromagnetic coupling between neighbors, and two pairs across the ring are coupled as well, one of them antiferromagnetically. On the right are the correlations that this model produces.

```{code-cell} python
:tags: [hide-input]
import itertools
from scipy.special import expit, logsumexp

N = 10
states = np.array(list(itertools.product([-1.0, 1.0], repeat=N)))        # all 2^N configurations
iu = np.triu_indices(N, 1)
pairs = states[:, iu[0]] * states[:, iu[1]]                                # s_i s_j for the 45 pairs

def boltzmann(Jv, h):
    """Exact probabilities of all configurations for couplings Jv (45 pairs) and fields h."""
    logp = pairs @ Jv + states @ h
    return np.exp(logp - logsumexp(logp))

def as_matrix(v):
    A = np.zeros((N, N))
    A[iu] = v
    return A + A.T

J_true = np.zeros((N, N))
for i in range(N):
    J_true[i, (i + 1) % N] = J_true[(i + 1) % N, i] = 0.6
J_true[0, 5] = J_true[5, 0] = -0.8
J_true[2, 7] = J_true[7, 2] = 0.5
Jv_true, h_true = J_true[iu], np.full(N, 0.1)
p_true = boltzmann(Jv_true, h_true)

m_true = p_true @ states
corr_true = p_true @ pairs - m_true[iu[0]] * m_true[iu[1]]                # connected correlations
uncoupled = Jv_true == 0
print(f"pairs with a coupling: {np.sum(~uncoupled)} of 45")
print(f"pairs with a correlation above 0.1 in magnitude: {np.sum(np.abs(corr_true) > 0.1)} of 45")
print(f"largest correlation between two spins that are not coupled: {np.abs(corr_true[uncoupled]).max():.2f}")
```

```{code-cell} python
:tags: [hide-input]
# fig: eb_ring
# Ten spins on a ring with two bonds across it, and the correlations that the model produces
fig, ax = plt.subplots(1, 2, figsize=(9.6, 4.0), gridspec_kw={"width_ratios": [1, 1.25]})
ang = np.pi / 2 - 2 * np.pi * np.arange(N) / N
px, py = np.cos(ang), np.sin(ang)
for i in range(N):
    for j in range(i):
        if J_true[i, j] != 0:
            ax[0].plot([px[i], px[j]], [py[i], py[j]], color=CARDINAL if J_true[i, j] > 0 else TEAL,
                       lw=6 * abs(J_true[i, j]), zorder=1, solid_capstyle="round")
ax[0].scatter(px, py, s=330, color="white", edgecolor="k", zorder=2)
for i in range(N):
    ax[0].text(px[i], py[i], str(i), ha="center", va="center", fontsize=11)
ax[0].plot([], [], color=CARDINAL, lw=3, label="$J > 0$")
ax[0].plot([], [], color=TEAL, lw=3, label="$J < 0$")
ax[0].legend(loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=2, frameon=False)
ax[0].set_aspect("equal"); ax[0].axis("off")
ax[0].set(xlim=(-1.25, 1.25), ylim=(-1.25, 1.25))

im = ax[1].imshow(as_matrix(corr_true), cmap="RdBu_r", vmin=-0.7, vmax=0.7)
ax[1].set(xlabel="spin $j$", ylabel="spin $i$", xticks=range(0, N, 3), yticks=range(0, N, 3))
for sp in ax[1].spines.values(): sp.set_visible(True)
fig.colorbar(im, ax=ax[1], shrink=0.85, label=r"correlation $\langle s_is_j\rangle - \langle s_i\rangle\langle s_j\rangle$")
fig.tight_layout()
plt.show()
```

Fig. Left: the couplings of a model of ten spins, 0.6 between neighbors on the ring, $-0.8$ between spins 0 and 5 and 0.5 between spins 2 and 7. Right: the connected correlations of all pairs in equilibrium.

- **The couplings are sparse and the correlations are dense.** Twelve pairs are coupled. Most of the 45 pairs are correlated.
- **Spins two and three sites apart are correlated** because the spins between them carry the correlation along. The largest correlation between two uncoupled spins is 0.27.
- **Reading interactions off the correlation matrix would invent bonds** that do not exist.

The lecture answers three questions.

- **How are the couplings found from data?** By maximum likelihood, with the learning rule of Appendix B1.
- **How well do the data determine them?** The answer is a matrix of fluctuations.
- **What if pair couplings are not enough?** Spins that are not part of the data can supply the rest.

### Maximum likelihood is moment matching

[Appendix B2](02_hopfield.md) turned the Ising model around and wrote its couplings down with the Hebb rule. A **Boltzmann machine** asks a more general question. Given $M$ configurations $\mathbf s^{(1)}, \dots, \mathbf s^{(M)}$, which couplings and fields make the model

$$
p(\mathbf s) = \frac{1}{Z}\exp\Big[\sum_{i<j}J_{ij}s_is_j + \sum_ih_is_i\Big]
$$

most likely to have produced them? The temperature is absorbed into the parameters, $\beta = 1$, since only the products $\beta J_{ij}$ and $\beta h_i$ enter. This is an exponential family in the sense of [Appendix B1](01_bayes_maxent.md), with the quantities $s_is_j$ and $s_i$ in the exponent, so the learning rule of that lecture applies.

:::{important} **The Boltzmann machine learning rule**

$$
\ell(J, h) = \sum_{i<j}J_{ij}\langle s_is_j\rangle_{\rm data} + \sum_ih_i\langle s_i\rangle_{\rm data} - \ln Z(J, h)
$$

$$
\Delta J_{ij} = \eta\,\big(\langle s_is_j\rangle_{\rm data} - \langle s_is_j\rangle_{\rm model}\big)
\qquad
\Delta h_i = \eta\,\big(\langle s_i\rangle_{\rm data} - \langle s_i\rangle_{\rm model}\big)
$$

- $\ell$: the log-likelihood per configuration, $\tfrac1M\sum_a\ln p(\mathbf s^{(a)})$.
- $\langle\cdot\rangle_{\rm data}$: an average over the $M$ configurations. $\langle\cdot\rangle_{\rm model}$: an average over the Boltzmann distribution with the present parameters.
- $\eta$: the learning rate, the size of a step up the gradient of $\ell$.
- Learning stops when the model reproduces the means and the pair correlations of the data.

:::

- **The data enter only through their means and pair correlations.** Two data sets with the same $\langle s_i\rangle$ and $\langle s_is_j\rangle$ give the same model.
- **The first term is Hebbian**: it strengthens the coupling between spins that agree in the data. The second term **unlearns** what the model already produces by itself.
- **This is the maximum entropy model.** Among all distributions with the measured means and pair correlations it is the one with the largest entropy. It assumes nothing about triplets.
- **There is one maximum.** The log-likelihood is a concave function of the parameters, so gradient ascent cannot get trapped.

:::{tip} **Going further: the gradient, and why there is only one maximum**
:class: dropdown

**Step 1: the log-likelihood.** Insert the model into $\ell = \tfrac1M\sum_a\ln p(\mathbf s^{(a)})$. The sum over the data turns each $s_is_j$ and $s_i$ into its data average:

$$
\ell = \sum_{i<j}J_{ij}\langle s_is_j\rangle_{\rm data} + \sum_ih_i\langle s_i\rangle_{\rm data} - \ln Z
$$

**Step 2: the derivative of $\ln Z$ is an average.** This is the identity used all through the course to get averages from partition functions:

$$
\frac{\partial\ln Z}{\partial J_{ij}} = \frac1Z\sum_{\mathbf s}s_is_j\,e^{\sum J s s + \sum h s} = \langle s_is_j\rangle_{\rm model}
$$

**Step 3: the gradient.**

$$
\frac{\partial\ell}{\partial J_{ij}} = \langle s_is_j\rangle_{\rm data} - \langle s_is_j\rangle_{\rm model}
\qquad
\frac{\partial\ell}{\partial h_i} = \langle s_i\rangle_{\rm data} - \langle s_i\rangle_{\rm model}
$$

**Step 4: the second derivative.** Collect the parameters in one list $\theta_a$ and the quantities they multiply in a list $\phi_a$. The second derivative of $\ln Z$ is a covariance, as the heat capacity is the variance of the energy:

$$
\frac{\partial^2\ell}{\partial\theta_a\partial\theta_b} = -\frac{\partial^2\ln Z}{\partial\theta_a\partial\theta_b} = -\big(\langle\phi_a\phi_b\rangle - \langle\phi_a\rangle\langle\phi_b\rangle\big)
$$

- A covariance matrix has no negative eigenvalues, so the matrix of second derivatives of $\ell$ has no positive ones. The log-likelihood is **concave**: it has one maximum and no other stationary point.
- The data do not appear in the second derivative. The shape of the likelihood surface is a property of the model.
- The maximum is at infinity if the data lack some outcome, for example if two spins never disagree. Problem 3 shows this and its cure.
:::

:::{note} **Example: a coupling from one correlation**

Two spins without fields are measured many times, and $\langle s_1s_2\rangle = 0.4$. Find the coupling.

**Solution.** The model has four configurations with the weights $e^{J}$ for the two aligned ones and $e^{-J}$ for the others, so

$$
\langle s_1s_2\rangle_{\rm model} = \frac{2e^{J} - 2e^{-J}}{2e^{J} + 2e^{-J}} = \tanh J
$$

Learning stops when this equals the data average: $J = \operatorname{artanh}(0.4) = 0.42$, in units of $k_BT$. The two spins prefer to be aligned by a free energy of $2J = 0.85\,k_BT$. For two spins the correlation does determine the coupling. For three it no longer does (Problem 1).
:::

### The inverse Ising problem, solved exactly

Ten spins have 1024 configurations, so the model averages can be computed by a sum, and the learning rule can be run without any sampling error. The data are $M$ configurations drawn from the model of the first figure. The learner knows nothing about the ring.

```{code-cell} python
:tags: [hide-input]
def learn(c_data, m_data, n_steps=3000, eta=0.2):
    """Boltzmann machine learning with exact model averages. Returns couplings, fields and the log-likelihood."""
    Jv, h = np.zeros(pairs.shape[1]), np.zeros(N)
    for step in range(n_steps):
        p = boltzmann(Jv, h)
        Jv += eta * (c_data - p @ pairs)                   # data average minus model average
        h += eta * (m_data - p @ states)
    ell = Jv @ c_data + h @ m_data - logsumexp(pairs @ Jv + states @ h)
    return Jv, h, ell

rng_ising = np.random.default_rng(3)
learned = {}
for M in (300, 10_000):
    sample = rng_ising.choice(len(states), size=M, p=p_true)
    c_data, m_data = pairs[sample].mean(0), states[sample].mean(0)
    learned[M] = learn(c_data, m_data)[0]
    p_fit = boltzmann(*learn(c_data, m_data)[:2])
    print(f"M = {M:6d}: rms error of the learned couplings {np.sqrt(np.mean((learned[M] - Jv_true)**2)):.3f}, "
          f"largest mismatch of a pair correlation after learning {np.abs(p_fit @ pairs - c_data).max():.1e}")
```

```{code-cell} python
:tags: [hide-input]
# fig: eb_inverse
# Inverse Ising problem for 10 spins: the true couplings and the couplings learned from 300 and from 10 000 samples
fig, ax = plt.subplots(1, 3, figsize=(11, 3.7), layout="constrained")
kw = dict(cmap="RdBu_r", vmin=-0.9, vmax=0.9)
for a, mat in zip(ax, [as_matrix(Jv_true), as_matrix(learned[300]), as_matrix(learned[10_000])]):
    im = a.imshow(mat, **kw)
    a.set(xticks=range(0, N, 3), yticks=range(0, N, 3), xlabel="spin $j$")
    for sp in a.spines.values(): sp.set_visible(True)
ax[0].set_ylabel("spin $i$")
fig.colorbar(im, ax=ax, shrink=0.85, pad=0.02, label="coupling $J_{ij}$")
plt.show()
```

Fig. The couplings of the ten spins. Left: the true model. Middle: learned from 300 configurations. Right: learned from 10 000 configurations.

- **The couplings come back**, with the two bonds across the ring and the sign of the antiferromagnetic one. The pairs that are not coupled get values near zero.
- **The indirect correlations are explained away.** The learned model reproduces every pair correlation of the data, and it does so with the sparse set of bonds.
- **With 300 configurations the picture is noisy.** The bonds are visible, and so is a scatter of about 0.1 on every pair.

In the widget the same calculation runs for eight spins. Press **learn**, then lower the number of samples and press **learn** again.

```{anywidget} ../widgets/inverse_ising.mjs
{"samples": 1000}
```

- **The middle picture is a dense web and the right one becomes sparse.** Learning removes the lines that the correlations alone would suggest.
- **With 10 000 samples the learned couplings settle** within about 0.03 of the true ones.
- **With 30 or 100 samples the couplings keep growing.** Some configurations never occur in so small a sample, and the likelihood is raised by making them impossible. This is overfitting, and it needs a prior on the couplings.

### How well do the data determine the couplings?

Appendix B1 showed that data concentrate a posterior around the best fit, with a width given by the curvature of the log-likelihood. For the Boltzmann machine that curvature is the covariance matrix of step 4 above.

:::{important} **Error bars from the Fisher information**

$$
\mathcal I_{ab} = \langle\phi_a\phi_b\rangle - \langle\phi_a\rangle\langle\phi_b\rangle = \frac{\partial\langle\phi_a\rangle}{\partial\theta_b}
\qquad
\operatorname{Cov}\big(\hat\theta_a, \hat\theta_b\big) \approx \frac{\big(\mathcal I^{-1}\big)_{ab}}{M}
$$

- $\theta_a$: the parameters, the 45 couplings and 10 fields of the ten spins. $\phi_a$: the quantity each multiplies, $s_is_j$ or $s_i$.
- $\mathcal I$: the **Fisher information**, the covariance matrix of the $\phi_a$ in the model. It is also the matrix of susceptibilities, the response of each average to each parameter.
- $\hat\theta$: the learned parameters. Their errors are Gaussian for large $M$ and fall as $1/\sqrt M$.

:::

- **Fluctuations of the model are error bars of its parameters.** A direction in parameter space along which the averages respond strongly is a direction that the data determine well.
- **The errors are correlated.** The inverse of $\mathcal I$ is not diagonal: an error in one coupling is partly compensated by errors in its neighbors.

:::{tip} **Going further: the errors of the learned parameters**
:class: dropdown

**Step 1: the posterior concentrates.** From [Appendix B1](01_bayes_maxent.md), with $M$ independent configurations and the histogram $\hat q$ of the data,

$$
P(\theta\mid\mathcal D) \propto P(\theta)\,e^{-M\,D(\hat q\,\|\,p_\theta)}
\qquad
D(\hat q\,\|\,p_\theta) = -\ell(\theta) - S[\hat q]
$$

**Step 2: expand around the best fit.** At $\hat\theta$ the gradient of $\ell$ vanishes, and the second derivatives are $-\mathcal I_{ab}$ from the last dropdown:

$$
D(\hat q\,\|\,p_\theta) \approx D(\hat q\,\|\,p_{\hat\theta}) + \frac12\sum_{ab}(\theta_a - \hat\theta_a)\,\mathcal I_{ab}\,(\theta_b - \hat\theta_b)
$$

**Step 3: a Gaussian.** This is the Laplace approximation in many dimensions ([Appendix A2](../appendix_a/a2_laplace.md)):

$$
P(\theta\mid\mathcal D) \propto \exp\Big[-\frac M2\,(\theta - \hat\theta)^{\mathsf T}\mathcal I\,(\theta - \hat\theta)\Big]
$$

The matrix in the exponent is the inverse of the covariance, so $\operatorname{Cov} = \mathcal I^{-1}/M$.

**Step 4: the Fisher information is a response function.** Differentiate an average with respect to a parameter:

$$
\frac{\partial\langle\phi_a\rangle}{\partial\theta_b} = \frac{\partial^2\ln Z}{\partial\theta_a\partial\theta_b} = \langle\phi_a\phi_b\rangle - \langle\phi_a\rangle\langle\phi_b\rangle
$$

- This is the fluctuation-response relation of [Lecture 6.3](../6_kinetics/03_linear_response.md) for static fields: $\partial\langle s_i\rangle/\partial h_j$ is the correlation of $s_i$ and $s_j$.
- The same Gaussian describes the scatter of $\hat\theta$ between repeated experiments, which is what the figure below tests.
- The relative entropy between two nearby models is $\tfrac12\,\delta\theta^{\mathsf T}\mathcal I\,\delta\theta$. The Fisher information is a metric on the space of models: it measures how distinguishable they are.
:::

```{code-cell} python
:tags: [hide-input]
phi = np.hstack([pairs, states])                               # the 55 quantities whose averages are matched
mean_phi = p_true @ phi
fisher = (phi * p_true[:, None]).T @ phi - np.outer(mean_phi, mean_phi)
cov_pred = np.linalg.inv(fisher)
rms_predicted = np.sqrt(np.mean(np.diag(cov_pred)[:45]))      # times 1 / sqrt(M)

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

# 150 repeated experiments with M = 1000: the scatter of one learned coupling, J_01
M_rep, bond = 1000, 0
J01 = np.array([learn(pairs[s].mean(0), states[s].mean(0), n_steps=2000)[0][bond]
                for s in (rng_ising.choice(len(states), size=M_rep, p=p_true) for rep in range(150))])
sigma_pred = np.sqrt(cov_pred[bond, bond] / M_rep)
print(f"rms error of a coupling: {rms_predicted:.2f}/sqrt(M) from the Fisher information")
print(f"J_01 in 150 experiments with M = {M_rep}: mean {J01.mean():.3f} (true 0.6), "
      f"standard deviation {J01.std():.3f} (Fisher {sigma_pred:.3f})")
```

```{code-cell} python
:tags: [hide-input]
# fig: eb_fisher
# Error of the learned couplings against the number of samples, and the scatter of one coupling between experiments
fig, ax = plt.subplots(1, 2, figsize=(11, 3.9))
ax[0].loglog(sample_sizes, rms_predicted / np.sqrt(sample_sizes), color=CARDINAL, label=r"Fisher information, $\propto 1/\sqrt{M}$")
ax[0].loglog(sample_sizes, rms_measured, "o", color=TEAL, ms=7, label="learned from $M$ samples")
ax[0].set(xlabel="number of samples $M$", ylabel="rms error of $J_{ij}$")
ax[0].legend()

x = np.linspace(0.6 - 4.5 * sigma_pred, 0.6 + 4.5 * sigma_pred, 300)
ax[1].hist(J01, bins=18, density=True, color=TEAL, alpha=0.45)
ax[1].plot(x, np.exp(-(x - 0.6)**2 / (2 * sigma_pred**2)) / np.sqrt(2 * np.pi * sigma_pred**2), color=CARDINAL)
ax[1].axvline(0.6, color=GRAY, ls="--", lw=1.2)
ax[1].set(xlabel="learned coupling $J_{01}$", ylabel="density")
fig.tight_layout()
plt.show()
```

Fig. Left: the root-mean-square error of the 45 learned couplings against the number of configurations (dots), and the prediction of the Fisher information (red). Right: the coupling between spins 0 and 1 learned in 150 independent experiments with 1000 configurations each (histogram), and the Gaussian with the predicted width, centered on the true value (dashed).

- **The error falls as $1/\sqrt M$**, with the prefactor that the Fisher information gives. No fitting is involved.
- **At $M = 100$ the points lie above the line**: the Gaussian approximation is not yet accurate.
- **Repeated experiments scatter as predicted**, with the standard deviation 0.063 against the predicted 0.062. The error bar of a coupling can be computed from the model itself, before any experiment is repeated.
- **The histogram is shifted a little to the right**, to the mean 0.62. Maximum likelihood has a small bias, which falls as $1/M$ and so faster than the error bar.

:::{note} **Example: the error bar of one coupling**

The correlation $\langle s_1s_2\rangle = 0.4$ of the last example came from 400 measurements. Find the error bar of the coupling.

**Solution.** There is one parameter, $J$, and it multiplies $\phi = s_1s_2$. Since $\phi^2 = 1$,

$$
\mathcal I = \langle\phi^2\rangle - \langle\phi\rangle^2 = 1 - \tanh^2J = 1 - 0.16 = 0.84
$$

$$
\sigma_J = \frac{1}{\sqrt{M\,\mathcal I}} = \frac{1}{\sqrt{400\times0.84}} = 0.055
$$

So $J = 0.42 \pm 0.05$. A strongly coupled pair has $\tanh^2J$ close to 1 and a small Fisher information: the two spins almost never disagree, and the few disagreements are all that determine how strong the coupling is.
:::

### The model average is the hard part

The data averages are computed once. The model averages must be computed again after every change of the parameters, and each is an equilibrium average of an Ising model.

- **An exact sum has $2^N$ terms.** Ten spins are easy, forty are a trillion terms, and a protein of 100 residues with 21 states each is beyond any sum.
- **Monte Carlo sampling** ([Lecture 4.3](../4_ising/02_MCMC.md)) replaces the sum. It must reach equilibrium at every step of learning, and its noise must be smaller than the mismatch that is being corrected.
- **A learned model can be hard to sample.** Strong couplings of both signs make a rugged energy landscape, as above the capacity of a Hopfield network.

Two approximations avoid the sampling altogether. Both will be used for protein sequences in [Appendix B4](04_potts_dca.md).

:::{important} **Two ways around the partition function**

$$
\text{mean field:}\qquad J_{ij} \approx -\big(C^{-1}\big)_{ij}\quad (i\ne j)
$$

$$
\text{pseudolikelihood:}\qquad P(s_i\mid\mathbf s_{\setminus i}) = \frac{1}{1 + e^{-2s_ix_i}}
$$

- **Mean-field inversion**: the couplings are minus the off-diagonal elements of the inverse of the correlation matrix of the data, $C_{ij} = \langle s_is_j\rangle - \langle s_i\rangle\langle s_j\rangle$. One matrix inversion, no iteration.
- **Pseudolikelihood**: the parameters are chosen to predict each spin from all the others, $\mathbf s_{\setminus i}$. The conditional probability of one spin has two outcomes, so its normalization is a sum of two terms and $Z$ never appears.
- $x_i = h_i + \sum_{j\ne i}J_{ij}s_j$: the local field on spin $i$ in a configuration of the data.

:::

:::{tip} **Going further: mean-field inversion from linear response**
:class: dropdown

**Step 1: the mean-field equations** of [Lecture 4.4](../4_ising/03_MF.md), for couplings and fields that differ from spin to spin, with $m_i = \langle s_i\rangle$:

$$
m_i = \tanh\Big(h_i + \sum_jJ_{ij}m_j\Big)
$$

Written with the inverse function, this is

$$
\operatorname{artanh}m_i = h_i + \sum_jJ_{ij}m_j
$$

**Step 2: differentiate with respect to a field** $h_k$. With $\chi_{ik} = \partial m_i/\partial h_k$ and $d\operatorname{artanh}m/dm = 1/(1 - m^2)$:

$$
\frac{\chi_{ik}}{1 - m_i^2} = \delta_{ik} + \sum_jJ_{ij}\chi_{jk}
$$

**Step 3: read it as a matrix equation** for the inverse of $\chi$:

$$
\big(\chi^{-1}\big)_{ik} = \frac{\delta_{ik}}{1 - m_i^2} - J_{ik}
$$

**Step 4: use the fluctuation-response relation.** The exact susceptibility is the correlation matrix, $\chi_{ik} = C_{ik}$, the result of step 4 of the last dropdown. Insert the measured correlations:

$$
J_{ik} = -\big(C^{-1}\big)_{ik} \qquad (i\ne k)
$$

- The mean-field equations by themselves give no correlations: in a product distribution $C_{ij} = 0$. The correlations come from asking how the mean-field magnetizations respond to a field.
- The inverse of the correlation matrix removes the indirect paths. In a Gaussian model the same matrix, the precision matrix, holds the direct couplings exactly.
- Mean-field theory is accurate when each spin feels many weak couplings. It overestimates strong ones, as Problem 4 shows for two spins.
:::

:::{tip} **Going further: the pseudolikelihood**
:class: dropdown

**Step 1: the conditional probability of one spin.** Fix all spins but $s_i$. The terms of the exponent that contain $s_i$ are $s_ix_i$, and the normalization is a sum over its two values:

$$
P(s_i\mid\mathbf s_{\setminus i}) = \frac{e^{s_ix_i}}{e^{x_i} + e^{-x_i}} = \frac{1}{1 + e^{-2s_ix_i}}
$$

This is the Glauber rule of Appendix B2, now used to fit and not to simulate.

**Step 2: the pseudolikelihood** is the sum of the logarithms of these conditional probabilities over all spins and all configurations of the data:

$$
\ell_{\rm PL}(J, h) = \sum_i\Big\langle s_ix_i - \ln\big(2\cosh x_i\big)\Big\rangle_{\rm data}
$$

**Step 3: its gradient** needs only data averages:

$$
\frac{\partial\ell_{\rm PL}}{\partial J_{ij}} = \big\langle(s_i - \tanh x_i)\,s_j\big\rangle_{\rm data} + \big\langle(s_j - \tanh x_j)\,s_i\big\rangle_{\rm data}
$$

**Step 4: what the maximum means.** The gradient vanishes when each spin, averaged over the data, equals the prediction $\tanh x_i$ made from its neighbors, in correlation with every neighbor.

- For each spin this is a logistic regression on all the others. The $N$ regressions are concave problems.
- With enough data the maximum of the pseudolikelihood is at the true parameters, as for the likelihood. Its statistical error is a little larger.
- The cost is one pass over the data per step, and no equilibrium average is taken. This is why the pseudolikelihood is the standard method for large inverse problems.
:::

```{code-cell} python
:tags: [hide-input]
def mean_field(S):
    """Mean-field inversion: minus the off-diagonal part of the inverse of the correlation matrix."""
    return -np.linalg.inv(np.cov(S.T, bias=True))[iu]

def pseudolikelihood(S, n_steps=400, eta=0.5):
    """Maximum pseudolikelihood: each spin is predicted from all the others."""
    J, h = np.zeros((N, N)), np.zeros(N)
    for step in range(n_steps):
        r = S - np.tanh(h + S @ J.T)                   # spin minus its prediction, for every configuration
        g = r.T @ S / len(S)
        np.fill_diagonal(g, 0.0)
        J += eta * (g + g.T) / 2                       # keeps J symmetric
        h += eta * r.mean(0)
    return J[iu]

rms = lambda v: np.sqrt(np.mean((v - Jv_true)**2))
method_sizes = np.array([300, 1000, 3000, 10_000, 30_000, 100_000])
errors = {"maximum likelihood": [], "pseudolikelihood": [], "mean field": []}
for M in method_sizes:
    sample = rng_ising.choice(len(states), size=M, p=p_true)
    S = states[sample]
    fits = {"maximum likelihood": learn(pairs[sample].mean(0), S.mean(0), n_steps=2000)[0],
            "pseudolikelihood": pseudolikelihood(S), "mean field": mean_field(S)}
    for name in errors:
        errors[name].append(rms(fits[name]))
    if M == 10_000:
        fits_shown = fits
print("rms error of the couplings, M = 100 000: " + ", ".join(f"{name} {err[-1]:.3f}" for name, err in errors.items()))
C_exact = (states * p_true[:, None]).T @ states - np.outer(m_true, m_true)
J_mf = -np.linalg.inv(C_exact)
print(f"mean field with exact correlations: ring bond {J_mf[3, 4]:.2f} (true 0.60), bond 0-5 {J_mf[0, 5]:.2f} (true -0.80), "
      f"largest value on an uncoupled pair {np.abs(J_mf[iu][uncoupled]).max():.2f}")
```

```{code-cell} python
:tags: [hide-input]
# fig: eb_methods
# Couplings inferred by mean-field inversion and by pseudolikelihood against the true ones, and the error against M
fig, ax = plt.subplots(1, 2, figsize=(11, 4.0))
ax[0].plot([-1.05, 0.95], [-1.05, 0.95], color=GRAY, lw=1.2)
ax[0].plot(Jv_true, fits_shown["mean field"], "s", color=ORANGE, ms=6, label="mean field")
ax[0].plot(Jv_true, fits_shown["pseudolikelihood"], "o", color=TEAL, ms=5, label="pseudolikelihood")
ax[0].set(xlabel="true coupling", ylabel="inferred coupling", xlim=(-1.05, 0.95), ylim=(-1.05, 0.95))
ax[0].legend(loc="upper left")

ax[1].loglog(method_sizes, rms_predicted / np.sqrt(method_sizes), color=CARDINAL, label="Fisher information")
ax[1].loglog(method_sizes, errors["maximum likelihood"], "o", color=PURPLE, ms=8, mfc="white", label="maximum likelihood")
ax[1].loglog(method_sizes, errors["pseudolikelihood"], "o", color=TEAL, ms=5, label="pseudolikelihood")
ax[1].loglog(method_sizes, errors["mean field"], "s", color=ORANGE, ms=6, label="mean field")
ax[1].set(xlabel="number of samples $M$", ylabel="rms error of $J_{ij}$")
ax[1].legend(loc="lower left")
fig.tight_layout()
plt.show()
```

Fig. Left: the 45 couplings inferred from 10 000 configurations by mean-field inversion (orange) and by pseudolikelihood (teal) against the true ones. Right: the root-mean-square error of the couplings against the number of configurations for the three methods, with the prediction of the Fisher information (red).

- **The pseudolikelihood is as accurate as the likelihood** here, at a fraction of the cost for a large system.
- **Mean-field inversion finds the right bonds and the wrong strengths.** The uncoupled pairs stay near zero, and the strong bonds are overestimated by 10 to 25%.
- **More data do not help mean field.** Its error levels off at 0.07, a bias of the approximation. For deciding which pairs interact that is good enough, and it is why the method works for protein contacts.

### Hidden units: the restricted Boltzmann machine

A model with pair couplings can match means and pair correlations and nothing more. The smallest data set on which that fails has three spins.

:::{note} **Example: what pair couplings cannot see**

Three spins are observed only in the four configurations with $s_1s_2s_3 = +1$, each with the probability $\tfrac14$. Which pair model does the learning rule find, and how good is it?

**Solution.** The four configurations are $(+,+,+)$, $(+,-,-)$, $(-,+,-)$ and $(-,-,+)$. Each spin is up in two of them, so $\langle s_i\rangle = 0$. For a pair, $s_1s_2 = s_3$ in every configuration, so $\langle s_1s_2\rangle = \langle s_3\rangle = 0$, and the same for the other pairs. The data have no means and no pair correlations.

The learning rule stops at the model with zero means and zero pair correlations, $J_{ij} = 0$ and $h_i = 0$: the uniform distribution over all eight configurations. Its log-likelihood is $-\ln8 = -2.08$ per configuration, against $-\ln4 = -1.39$ for the data distribution itself. The pair model misses $\ln2$, one bit: it cannot see the parity. A coupling among all three spins, $p \propto e^{Ks_1s_2s_3}$ with large $K$, describes the data exactly.
:::

Adding couplings among three and four spins by hand is hopeless, since their number grows as $N^3$ and $N^4$. The alternative is to add spins that are not part of the data. A **restricted Boltzmann machine** (RBM) has **visible units** $v_i = \pm1$, which represent the data, and **hidden units** $h_\mu = \pm1$. Couplings run only between the two layers.

```{code-cell} python
:tags: [hide-input]
# fig: eb_rbm
# A restricted Boltzmann machine: visible and hidden units, coupled only across the two layers
fig, ax = plt.subplots(figsize=(6.4, 2.9))
xv, xh = np.linspace(0, 5, 6), np.linspace(1, 4, 3)
for x1 in xv:
    for x2 in xh:
        ax.plot([x1, x2], [0, 1.5], color=GRAY, lw=1.0, zorder=1)
ax.scatter(xv, np.zeros(6), s=420, color=TEAL, edgecolor="k", zorder=2)
ax.scatter(xh, np.full(3, 1.5), s=420, color=ORANGE, edgecolor="k", zorder=2)
ax.text(5.5, 0, "visible $v_i$: the data", va="center")
ax.text(4.5, 1.5, r"hidden $h_\mu$", va="center")
ax.text(-0.35, 0.75, r"$W_{i\mu}$", ha="right", va="center")
ax.set(xlim=(-1.2, 8.3), ylim=(-0.45, 1.95))
ax.axis("off")
fig.tight_layout()
plt.show()
```

Fig. A restricted Boltzmann machine with six visible units (teal) and three hidden units (orange). There are no couplings within a layer.

:::{important} **The restricted Boltzmann machine**

$$
E(\mathbf v, \mathbf h) = -\sum_ia_iv_i - \sum_\mu b_\mu h_\mu - \sum_{i,\mu}v_iW_{i\mu}h_\mu
$$

$$
\begin{aligned}
p(\mathbf v) &= \frac1Z\sum_{\mathbf h}e^{-E(\mathbf v, \mathbf h)} \\
&= \frac1Z\exp\Big[\sum_ia_iv_i + \sum_\mu\ln2\cosh\Big(b_\mu + \sum_iW_{i\mu}v_i\Big)\Big]
\end{aligned}
$$

- $a_i$, $b_\mu$: the fields on the visible and on the hidden units. $W_{i\mu}$: the coupling between visible unit $i$ and hidden unit $\mu$.
- $p(\mathbf v)$: the distribution of the visible units alone, after the sum over the hidden ones. It is the model of the data.
- The exponent is minus an **effective energy** of the visible units. It contains interactions of every order.

:::

- **This is a potential of mean force.** As in [Lecture 5.2](../5_fluids/02_liquids.md), degrees of freedom that are summed over leave an effective interaction among those that remain.
- **A hidden unit is a feature.** It responds to a pattern across many visible units, and it couples all of them to each other.
- **At second order it is the Hebb rule.** The pair coupling between visible units is $J_{ij} = \sum_\mu W_{i\mu}W_{j\mu}$, with the weights of each hidden unit in the role of a stored pattern.
- **A hidden unit with a field makes a three-spin coupling**, the one that the parity example needs (Problem 5).

:::{tip} **Going further: summing out the hidden units**
:class: dropdown

**Step 1: the sum factorizes.** With the visible units fixed, hidden unit $\mu$ feels the field $x_\mu = b_\mu + \sum_iW_{i\mu}v_i$ and does not interact with the other hidden units:

$$
\sum_{\mathbf h}e^{\sum_\mu h_\mu x_\mu} = \prod_\mu\big(e^{x_\mu} + e^{-x_\mu}\big) = \prod_\mu2\cosh x_\mu
$$

**Step 2: the effective energy.**

$$
E_{\rm eff}(\mathbf v) = -\sum_ia_iv_i - \sum_\mu\ln2\cosh\Big(b_\mu + \sum_iW_{i\mu}v_i\Big)
$$

**Step 3: expand for small weights**, with $b_\mu = 0$ and $\ln\cosh x = \tfrac12x^2 - \tfrac1{12}x^4 + \dots$:

$$
\begin{aligned}
E_{\rm eff}(\mathbf v) = &-\sum_ia_iv_i - \frac12\sum_{i,j}\Big(\sum_\mu W_{i\mu}W_{j\mu}\Big)v_iv_j \\
&+ \frac1{12}\sum_\mu\Big(\sum_iW_{i\mu}v_i\Big)^4 - \dots
\end{aligned}
$$

- **Second order**: pair couplings $J_{ij} = \sum_\mu W_{i\mu}W_{j\mu}$. With $W_{i\mu} = \xi_i^\mu/\sqrt N$ this is the Hopfield network of Appendix B2 at $\beta = 1$.
- **Fourth order and beyond**: interactions among four, six and more visible units, all generated by pair couplings to the hidden layer. With $b_\mu \ne 0$ the odd orders appear as well (Problem 5).
- **Gaussian hidden units give pair couplings only.** If $h_\mu$ is a continuous variable with the weight $e^{-h_\mu^2/2}$, the integral over it gives $\exp[\tfrac12(\sum_iW_{i\mu}v_i)^2]$ exactly. The Hopfield network is an RBM with Gaussian hidden units, one for each stored pattern, and the hidden variable is the overlap.
:::

:::{note} **Example: one hidden unit is a Hopfield network**

An RBM has 16 visible units and one hidden unit, no fields, and weights of equal size, $W_i = w\,\xi_i$ with $\xi_i = \pm1$ and $w = 0.3$. Which model of the visible units is this, and are they ordered?

**Solution.** The effective energy is $-\ln2\cosh(w\sum_i\xi_iv_i)$. To second order in $w$ it is

$$
E_{\rm eff} = -\frac{w^2}{2}\Big(\sum_i\xi_iv_i\Big)^2 = -\frac{N^2w^2}{2}\,m^2
$$

with the overlap $m = \tfrac1N\sum_i\xi_iv_i$. A Hopfield network with one stored pattern $\boldsymbol\xi$ at the temperature $T$ has $\beta E = -\tfrac{N}{2T}m^2$. The two agree for

$$
T = \frac{1}{Nw^2} = \frac{1}{16\times0.09} = 0.69
$$

This is below $T_c = 1$, so the visible units are ordered along $\boldsymbol\xi$ or along $-\boldsymbol\xi$. The hidden unit is the order parameter: its average is $\tanh(Nwm)$, positive in one phase and negative in the other. Weights below $w = 1/\sqrt N = 0.25$ would leave the visible units disordered.
:::

### Sampling in blocks, and contrastive divergence

The two layers pay off in sampling. With the visible units fixed, the hidden units are independent two-state systems, and the same holds with the roles exchanged.

:::{important} **Block Gibbs sampling and contrastive divergence**

$$
P(h_\mu = +1\mid\mathbf v) = \frac{1}{1 + e^{-2(b_\mu + \sum_iW_{i\mu}v_i)}}
$$

$$
P(v_i = +1\mid\mathbf h) = \frac{1}{1 + e^{-2(a_i + \sum_\mu W_{i\mu}h_\mu)}}
$$

$$
\Delta W_{i\mu} = \eta\,\big(\langle v_ih_\mu\rangle_{\rm data} - \langle v_ih_\mu\rangle_{\rm model}\big)
$$

- **Block Gibbs sampling**: redraw all hidden units given the visible ones, then all visible units given the hidden ones. Each half step is exact, and the chain has $p(\mathbf v, \mathbf h)$ as its stationary distribution.
- $\langle v_ih_\mu\rangle_{\rm data}$: $\mathbf v$ is a configuration of the data and $h_\mu$ is replaced by its average $\tanh(b_\mu + \sum_iW_{i\mu}v_i)$. It costs no sampling.
- $\langle v_ih_\mu\rangle_{\rm model}$: an equilibrium average, as before.
- **Contrastive divergence** (CD-$k$): replace the model average by the result of $k$ block Gibbs steps started from the data.

:::

- **The learning rule has not changed.** It is the data average minus the model average of the quantity that the parameter multiplies.
- **Contrastive divergence does not reach equilibrium.** The chain moves a little way from the data toward what the model prefers, and that displacement is used as the direction of the update. It is an approximation.

:::{tip} **Going further: the gradient with hidden units**
:class: dropdown

**Step 1: the log-likelihood of the visible units.** With $F(\mathbf v) = -\ln\sum_{\mathbf h}e^{-E(\mathbf v, \mathbf h)}$, the free energy of the hidden units when the visible ones are clamped,

$$
\ell = -\langle F(\mathbf v)\rangle_{\rm data} - \ln Z
\qquad
Z = \sum_{\mathbf v}e^{-F(\mathbf v)}
$$

**Step 2: the derivative of a free energy is an average.** For the clamped free energy the average is over the hidden units at fixed $\mathbf v$:

$$
-\frac{\partial F(\mathbf v)}{\partial W_{i\mu}} = \langle v_ih_\mu\rangle_{\mathbf h\mid\mathbf v} = v_i\tanh\Big(b_\mu + \sum_jW_{j\mu}v_j\Big)
$$

**Step 3: the derivative of $\ln Z$** is the average over both layers in the free-running model, $\langle v_ih_\mu\rangle_{\rm model}$.

**Step 4: together.**

$$
\frac{\partial\ell}{\partial W_{i\mu}} = \Big\langle v_i\tanh\Big(b_\mu + \sum_jW_{j\mu}v_j\Big)\Big\rangle_{\rm data} - \langle v_ih_\mu\rangle_{\rm model}
$$

- The two terms are called the **clamped** and the **free** phase. Both are equilibrium averages of the same energy function.
- With hidden units the log-likelihood is no longer concave in the parameters. Exchanging two hidden units gives the same model, so maxima come in families, and training can depend on its start.
- The gradient is a difference of two free energy derivatives. This structure returns in the variational methods of Appendix B5.
:::

The test is a standard small one: pictures of $4\times4$ pixels that consist of whole columns or of whole rows, **bars and stripes**. There are 30 of them. A model that learned them perfectly would give each the probability $1/30$ and reach a log-likelihood of $-\ln30 = -3.40$ per picture. Sixteen visible units have 65 536 configurations, so the partition function, and with it the exact log-likelihood, can be computed at any moment of the training.

```{code-cell} python
:tags: [hide-input]
def bars_and_stripes(L=4):
    """All L x L pictures made of full columns (bars) or full rows (stripes), as rows of +-1."""
    images = set()
    for bits in itertools.product([-1.0, 1.0], repeat=L):
        b = np.array(bits)
        images.add(tuple(np.tile(b, (L, 1)).ravel()))               # bars
        images.add(tuple(np.tile(b[:, None], (1, L)).ravel()))      # stripes
    return np.array(sorted(images))

data = bars_and_stripes(4)                                            # 30 pictures of 16 pixels
n_v, n_h = 16, 8
all_v = np.array(list(itertools.product([-1.0, 1.0], repeat=n_v)))  # all 65536 visible configurations
is_data = np.isin(all_v @ 2.0**np.arange(n_v), data @ 2.0**np.arange(n_v))

def log_p_unnormalized(v, a, b, W):
    """ln of sum_h exp(-E(v, h)): minus the effective energy of the visible units."""
    x = b + v @ W
    return v @ a + np.logaddexp(x, -x).sum(axis=1)

def exact_summary(a, b, W):
    """Exact log-likelihood per picture, probability of all v, and the total probability of the 30 valid pictures."""
    f = log_p_unnormalized(all_v, a, b, W)
    lnZ = logsumexp(f)
    return log_p_unnormalized(data, a, b, W).mean() - lnZ, np.exp(f - lnZ), np.exp(logsumexp(f[is_data]) - lnZ)

def gibbs_step(v, a, b, W, rng):
    """One block Gibbs step: redraw all hidden units given v, then all visible units given h."""
    h = np.where(rng.random((len(v), len(b))) < expit(2 * (b + v @ W)), 1.0, -1.0)
    return np.where(rng.random(v.shape) < expit(2 * (a + h @ W.T)), 1.0, -1.0)

def train_rbm(k, n_epochs, eta, seed=0, every=50):
    """Train an RBM on the bars-and-stripes pictures. k > 0: contrastive divergence with k Gibbs steps.
    k = 0: the exact gradient, with the model average computed by enumeration."""
    rng = np.random.default_rng(seed)
    a, b, W = np.zeros(n_v), np.zeros(n_h), 0.05 * rng.standard_normal((n_v, n_h))
    history = []
    for epoch in range(n_epochs + 1):
        if epoch % every == 0:
            history.append((epoch, exact_summary(a, b, W)[0]))
        h_data = np.tanh(b + data @ W)                               # <h | v> for every picture of the data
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

rbm = {"CD-1": train_rbm(1, 3000, 0.05), "CD-10": train_rbm(10, 3000, 0.05), "exact gradient": train_rbm(0, 600, 0.1, every=20)}
print(f"best possible log-likelihood per picture: {-np.log(30):.2f}")
for name, (params, history) in rbm.items():
    ll, p_v, mass = exact_summary(*params)
    print(f"{name:15s}: log-likelihood {ll:6.2f},  probability on the 30 valid pictures {mass:.2f},  "
          f"least likely valid picture {30 * p_v[is_data].min():.3f} x 1/30")

# for comparison: a model of the 16 pixels with all 120 pair couplings and no hidden units, fitted with the exact learner
C_bs, J_bs, h_bs = data.T @ data / len(data), np.zeros((n_v, n_v)), np.zeros(n_v)
for step in range(1000):
    f = 0.5 * np.sum((all_v @ J_bs) * all_v, axis=1) + all_v @ h_bs
    p_bs = np.exp(f - logsumexp(f))
    g = C_bs - (all_v * p_bs[:, None]).T @ all_v
    np.fill_diagonal(g, 0.0)
    J_bs += 0.1 * g
    h_bs += 0.1 * (data.mean(0) - p_bs @ all_v)
ll_bs = (0.5 * np.sum((data @ J_bs) * data, axis=1) + data @ h_bs).mean() - logsumexp(f)
print(f"pair model     : log-likelihood {ll_bs:6.2f},  probability on the 30 valid pictures {p_bs[is_data].sum():.2f}")
```

```{code-cell} python
:tags: [hide-input]
# fig: eb_rbm_training
# Exact log-likelihood of an RBM during training with CD-1, CD-10 and the exact gradient, and the learned weights
fig = plt.figure(figsize=(12.5, 4.0))
gs = fig.add_gridspec(2, 6, width_ratios=[4.2, 0.5, 1, 1, 1, 1])
a0 = fig.add_subplot(gs[:, 0])
for name, col in [("CD-1", ORANGE), ("CD-10", TEAL), ("exact gradient", PURPLE)]:
    hist = rbm[name][1]
    a0.semilogx(hist[1:, 0], hist[1:, 1], "-", color=col, label=name)
a0.axhline(-np.log(30), color=CARDINAL, ls="--", lw=1.4)
a0.text(22, -np.log(30) + 0.14, r"best possible, $-\ln 30$", color=CARDINAL)
a0.set(xlabel="training step", ylabel="log-likelihood per picture", ylim=(-8, -3), xlim=(20, 3000))
a0.legend(loc="lower center")

W_show = rbm["CD-10"][0][2]
wmax = np.abs(W_show).max()
for mu in range(n_h):
    a = fig.add_subplot(gs[mu // 4, 2 + mu % 4])
    a.imshow(W_show[:, mu].reshape(4, 4), cmap="RdBu_r", vmin=-wmax, vmax=wmax)
    a.set_xticks([]); a.set_yticks([])
    for sp in a.spines.values(): sp.set_visible(True)
    a.set_title(rf"$\mu = {mu + 1}$", fontsize=11)
fig.tight_layout()
plt.show()
```

Fig. Left: the exact log-likelihood per picture of an RBM with 8 hidden units during training on bars and stripes, with the exact gradient (purple), with contrastive divergence of 10 steps (teal) and of 1 step (orange). Right: the weights $W_{i\mu}$ of the eight hidden units after training with CD-10, each drawn on the $4\times4$ grid of pixels, red for positive and blue for negative.

- **The exact gradient climbs steadily** toward the bound. It is affordable only because the system is tiny.
- **CD-10 stays close to it** at a small fraction of the cost per step.
- **CD-1 learns at first, and then its log-likelihood falls** while training continues. One Gibbs step stays close to the data, so the model is corrected near the data and left unchecked elsewhere. It puts 95% of its probability on valid pictures, as CD-10 does, but very unequally: the least likely valid picture has almost no probability.
- **The weights are largest along single rows and columns.** Each hidden unit has learned a feature of the pictures, and none was told what a bar or a stripe is.
- **These pictures do not need hidden units.** A model with all 120 pair couplings, fitted with the exact learner, reaches $-3.41$. The pictures serve as a test of training because the exact likelihood can be computed. What hidden units add is the features, the fast block sampling and the higher orders of the parity example.

A trained model can generate. Start block Gibbs chains from random noise, run them, and look at what they produce.

```{code-cell} python
:tags: [hide-input]
a, b, W = rbm["CD-10"][0]
rng_gen = np.random.default_rng(11)
v = rng_gen.choice([-1.0, 1.0], size=(2000, n_v))                   # 2000 chains started from noise
for step in range(3000):
    v = gibbs_step(v, a, b, W, rng_gen)

codes = data @ 2.0**np.arange(n_v)
valid = np.isin(v @ 2.0**np.arange(n_v), codes)
print(f"valid bars-and-stripes pictures among the generated samples: {valid.mean():.3f}")
print(f"exact probability of the valid pictures in the model:        {exact_summary(a, b, W)[2]:.3f}")
print(f"the same for uniformly random pixels:                        {30 / 2**16:.4f}")
```

```{code-cell} python
:tags: [hide-input]
# fig: eb_rbm_samples
# Pictures of the data (top) and pictures generated by block Gibbs sampling from the trained RBM (bottom)
fig, ax = plt.subplots(2, 12, figsize=(12, 2.5))
show = np.random.default_rng(2).choice(len(data), 12, replace=False)
for k in range(12):
    ax[0, k].imshow(data[show[k]].reshape(4, 4), cmap="Greys", vmin=-1, vmax=1)
    ax[1, k].imshow(v[k].reshape(4, 4), cmap="Greys", vmin=-1, vmax=1)
    for a_ in ax[:, k]:
        a_.set_xticks([]); a_.set_yticks([])
        for side in a_.spines.values(): side.set_visible(True)
    for side in ax[1, k].spines.values():
        side.set_color(TEAL if valid[k] else CARDINAL)
        side.set_linewidth(3)
ax[0, 0].set_ylabel("data")
ax[1, 0].set_ylabel("generated")
fig.tight_layout()
plt.show()
```

Fig. Top: twelve of the 30 bars-and-stripes pictures. Bottom: twelve pictures generated by block Gibbs chains started from random pixels. A teal frame marks a valid picture. A picture that is not valid would get a red frame.

- **Most generated pictures are valid.** A picture of random pixels is valid less than once in two thousand tries.
- **The fraction of valid samples agrees with the exact probability** of the valid pictures in the model, within the sampling error of 2000 chains. This checks the sampler against the enumeration.
- **For a model of realistic size the exact likelihood is not available**, and failures such as that of CD-1 are hard to detect. This is one reason why training such models is delicate.

### What Boltzmann machines are used for

- **Networks of neurons.** Pair models fitted to the firing patterns of retinal neurons reproduce the statistics of the whole population, with weak pair couplings adding up to strong collective effects (Schneidman and coworkers, 2006).
- **Flocks of birds.** The maximum entropy model with the measured correlations of flight directions between neighbors predicts the long-range order of the flock (Bialek and coworkers, 2012).
- **Protein sequences.** The members of a protein family are thousands of sequences with the same fold. Residues in contact must stay compatible, so the columns of the alignment are correlated. The inverse problem for a model with 21 states per position finds the pairs in contact, where correlations alone do not. This is direct coupling analysis, the subject of [Appendix B4](04_potts_dca.md).
- **Generative models.** An RBM assigns a probability to every configuration and produces new ones. Stacks of RBMs were used to pretrain deep networks in the mid-2000s. Later generative models avoid the partition function by other means, the subject of Appendices [B8](08_normalizing_flows.md) and [B9](09_diffusion_models.md).

### Summary

```{list-table}
:header-rows: 1
:widths: 22 38 40

* - Idea
  - Key equation
  - What it says
* - Learning rule
  - $\Delta J_{ij} = \eta\,\big(\langle s_is_j\rangle_{\rm data} - \langle s_is_j\rangle_{\rm model}\big)$
  - Learning matches the means and pair correlations of the data.
* - Error bars
  - $\operatorname{Cov}(\hat\theta) \approx \mathcal I^{-1}/M$
  - The fluctuations of the model give the errors of its parameters.
* - Without sampling
  - $J_{ij} \approx -(C^{-1})_{ij}$, $\;P(s_i\mid\text{rest}) = 1/(1 + e^{-2s_ix_i})$
  - Mean field inverts the correlation matrix. The pseudolikelihood predicts each spin from the others.
* - Hidden units
  - $p(\mathbf v) \propto \exp\big[\sum_ia_iv_i + \sum_\mu\ln2\cosh x_\mu\big]$
  - Summing over hidden units generates interactions of every order.
* - Contrastive divergence
  - $\Delta W_{i\mu} = \eta\,\big(\langle v_ih_\mu\rangle_{\rm data} - \langle v_ih_\mu\rangle_{k\ \rm steps}\big)$
  - Short block Gibbs chains stand in for equilibrium.
```

Further reading: D. H. Ackley, G. E. Hinton and T. J. Sejnowski, Cognitive Science **9**, 147 (1985); G. E. Hinton, Neural Computation **14**, 1771 (2002); D. J. C. MacKay, *Information Theory, Inference, and Learning Algorithms*, chapter 43; H. C. Nguyen, R. Zecchina and J. Berg, *Inverse statistical problems: from the inverse Ising problem to data science*, Adv. Phys. **66**, 197 (2017); E. Schneidman, M. J. Berry, R. Segev and W. Bialek, Nature **440**, 1007 (2006); W. Bialek et al., Proc. Natl. Acad. Sci. USA **109**, 4786 (2012); P. Mehta et al., *A high-bias, low-variance introduction to machine learning for physicists*, Phys. Rep. **810**, 1 (2019).

The ten spins of this lecture had two states each, and the learner was given clean samples of a known model. [Appendix B4](04_potts_dca.md) takes the same inverse problem to real data: aligned protein sequences, with 21 states at each position, too few sequences for the number of parameters, and a three-dimensional structure against which the inferred couplings can be checked.

### Problems

Problems 1 to 5 come with worked solutions. Problems 6 to 8 are for class and homework, without solutions.

#### Problem 1: A chain of three spins

Three spins form an open chain with the couplings $J_{12}$ and $J_{23}$, no coupling between spins 1 and 3 and no fields. (a) Show that $\langle s_1s_2\rangle = \tanh J_{12}$. (b) Show that $\langle s_1s_3\rangle = \tanh J_{12}\tanh J_{23}$. (c) Evaluate the three correlations for $J_{12} = J_{23} = 1$. What would a reader of the correlation matrix conclude? (d) For a long chain with equal couplings $J$, find the correlation of two spins $n$ bonds apart and the correlation length for $J = 1$.

:::{admonition} **Solution**
:class: dropdown solution

(a) Change variables to the bond variables $\tau_1 = s_1s_2$ and $\tau_2 = s_2s_3$. For an open chain every pair $(\tau_1, \tau_2)$ corresponds to two configurations, which differ by the sign of all spins. The weight is $e^{J_{12}\tau_1 + J_{23}\tau_2}$, a product, so the bonds are independent:

$$
\langle s_1s_2\rangle = \langle\tau_1\rangle = \frac{e^{J_{12}} - e^{-J_{12}}}{e^{J_{12}} + e^{-J_{12}}} = \tanh J_{12}
$$

(b) Since $s_2^2 = 1$, $s_1s_3 = (s_1s_2)(s_2s_3) = \tau_1\tau_2$. The bonds are independent:

$$
\langle s_1s_3\rangle = \langle\tau_1\rangle\langle\tau_2\rangle = \tanh J_{12}\tanh J_{23}
$$

(c) $\tanh1 = 0.76$, so $\langle s_1s_2\rangle = \langle s_2s_3\rangle = 0.76$ and $\langle s_1s_3\rangle = 0.58$. All three pairs are strongly correlated, and the correlation matrix alone suggests a triangle of bonds. The model with the two bonds reproduces all three correlations, and the learning rule finds $J_{13} = 0$.

(d) By the same argument the correlation of spins $n$ bonds apart is the product of $n$ independent bond averages:

$$
\langle s_is_{i+n}\rangle = \tanh^nJ = e^{-n/\xi}
\qquad
\xi = -\frac{1}{\ln\tanh J} = 3.7 \quad\text{for } J = 1
$$

The correlations reach over almost four spins, and the couplings over one.
:::

#### Problem 2: A field from a magnetization

A model of independent spins, $p(\mathbf s) \propto e^{\sum_ih_is_i}$, is fitted to data. (a) Show that the learning rule stops at $h_i = \operatorname{artanh}\langle s_i\rangle_{\rm data}$. (b) Find the Fisher information of one field and the error bar of $h_i$ from $M$ configurations. (c) Evaluate both for $\langle s_i\rangle_{\rm data} = 0.6$ and $M = 1000$. (d) What happens to the estimate and to its error bar if the spin is up in every configuration of the data?

:::{admonition} **Solution**
:class: dropdown solution

(a) Each spin is an independent two-state system with $\langle s_i\rangle_{\rm model} = \tanh h_i$. The learning rule $\Delta h_i = \eta(\langle s_i\rangle_{\rm data} - \tanh h_i)$ stops when the two agree:

$$
h_i = \operatorname{artanh}\langle s_i\rangle_{\rm data}
$$

(b) The parameter $h_i$ multiplies $\phi = s_i$, and $s_i^2 = 1$:

$$
\mathcal I = \langle s_i^2\rangle - \langle s_i\rangle^2 = 1 - m_i^2
\qquad
\sigma_h = \frac{1}{\sqrt{M(1 - m_i^2)}}
$$

(c) $h = \operatorname{artanh}(0.6) = 0.69$ and $\sigma_h = 1/\sqrt{1000\times0.64} = 0.040$. So $h = 0.69\pm0.04$.

(d) With $\langle s_i\rangle_{\rm data} = 1$ the estimate is $h_i = \operatorname{artanh}(1) = \infty$: the model that makes the data most likely forbids the spin from ever pointing down. The Fisher information $1 - m^2$ goes to zero, so the error bar diverges as well. The data say that the field is large and not how large. A prior, or a pseudocount that adds a fictitious observation of each state, keeps the estimate finite.
:::

#### Problem 3: Data that never disagree

Two spins without fields agree in every one of $M$ measured configurations, so $c = \langle s_1s_2\rangle_{\rm data} = 1$. (a) Write the log-likelihood per configuration, $\ell(J) = cJ - \ln(4\cosh J)$, for $c = 1$ and show that it has no maximum at finite $J$. (b) Add a Gaussian prior on the coupling with the standard deviation $\sigma$, and write the equation for the most probable $J$. (c) Solve it for $M = 100$ and $\sigma = 1$. (d) How does the answer change with $M$, and why is that reasonable?

:::{admonition} **Solution**
:class: dropdown solution

(a) For $c = 1$,

$$
\ell(J) = J - \ln(4\cosh J) = -\ln\big(2 + 2e^{-2J}\big)
$$

This increases with $J$ for every $J$ and approaches $-\ln2$ as $J \to \infty$. The slope $1 - \tanh J$ is positive everywhere. The likelihood is largest for an infinite coupling, which makes disagreement impossible.

(b) The posterior is proportional to $e^{M\ell(J)}e^{-J^2/2\sigma^2}$. Its logarithm is largest where

$$
M\,(c - \tanh J) = \frac{J}{\sigma^2}
$$

The left side is the pull of the data, and the right side is the pull of the prior toward zero.

(c) With $c = 1$, $M = 100$ and $\sigma = 1$: $1 - \tanh J = J/100$. At $J = 2.2$ the left side is 0.024 and the right side 0.022. At $J = 2.3$ they are 0.020 and 0.023. The solution is $J = 2.24$.

(d) For large $J$, $1 - \tanh J \approx 2e^{-2J}$, so the solution grows as $J \approx \tfrac12\ln(2M\sigma^2/J)$, the logarithm of the number of measurements. That is reasonable: $M$ agreements in a row show that the probability of a disagreement, $1/(1 + e^{2J})$, is smaller than about $1/M$, and they show nothing more.
:::

#### Problem 4: Mean-field inversion for two spins

Two spins without fields have the correlation $c = \langle s_1s_2\rangle$ and $\langle s_1\rangle = \langle s_2\rangle = 0$. (a) Write the correlation matrix $C$ and its inverse, and find the mean-field coupling $J_{\rm MF} = -(C^{-1})_{12}$. (b) Compare it with the exact coupling $J = \operatorname{artanh}c$ for small $c$. (c) Evaluate both for $c = 0.2$ and for $c = 0.6$. (d) In which limit is the mean-field result exact, and what does it do otherwise?

:::{admonition} **Solution**
:class: dropdown solution

(a)

$$
C = \begin{pmatrix}1 & c\\ c & 1\end{pmatrix}
\qquad
C^{-1} = \frac{1}{1 - c^2}\begin{pmatrix}1 & -c\\ -c & 1\end{pmatrix}
\qquad
J_{\rm MF} = \frac{c}{1 - c^2}
$$

(b) Expand both:

$$
J_{\rm MF} = c + c^3 + \dots
\qquad
\operatorname{artanh}c = c + \frac{c^3}{3} + \dots
$$

They agree to first order in $c$ and differ at third order.

(c) For $c = 0.2$: $J_{\rm MF} = 0.208$ against the exact 0.203, an error of 3%. For $c = 0.6$: $J_{\rm MF} = 0.94$ against 0.69, an error of 35%.

(d) Mean-field inversion is exact in the limit of weak correlations. For strong ones it overestimates the coupling, and it diverges as $c \to 1$ where the exact coupling grows only logarithmically. The same is seen for the ring of ten spins: the bonds of 0.6 come out between 0.7 and 0.8. The ranking of the pairs is not affected, which is what matters when the goal is to find which pairs interact.
:::

#### Problem 5: A hidden unit makes a three-spin coupling

A hidden unit with the field $b$ and the weights $W_1, W_2, W_3$ on three visible units contributes $\ln2\cosh(b + x)$ to the exponent of $p(\mathbf v)$, with $x = \sum_iW_iv_i$. (a) Show that without the field the hidden unit generates interactions among even numbers of visible units only. (b) Expand to third order in $x$ and find the coupling $K$ of the term $Kv_1v_2v_3$. (c) For which field is $|K|$ largest at fixed weights? (d) The parity example of this lecture needs $K > 0$. Give a choice of signs of $b$ and of the weights that achieves it.

:::{admonition} **Solution**
:class: dropdown solution

(a) With $b = 0$ the contribution is $\ln2\cosh x$, an even function of $x$. Its expansion contains only even powers, $\tfrac12x^2 - \tfrac1{12}x^4 + \dots$, and an even power of $x = \sum_iW_iv_i$ is a sum of products of even numbers of visible units. The model then has the symmetry $\mathbf v \to -\mathbf v$, which the parity data do not have.

(b) With $g(b) = \ln2\cosh b$: $g' = \tanh b$, $g'' = 1 - \tanh^2b$ and $g''' = -2\tanh b\,(1 - \tanh^2b)$. The third-order term of the expansion is $\tfrac16g'''(b)\,x^3$. The cube $x^3 = (W_1v_1 + W_2v_2 + W_3v_3)^3$ contains the product $v_1v_2v_3$ with the coefficient $6W_1W_2W_3$. Its other terms are linear in the $v_i$, because $v_i^2 = 1$, and only shift the fields. So

$$
K = -2\tanh b\,\big(1 - \tanh^2b\big)\,W_1W_2W_3
$$

(c) With $t = \tanh b$ the factor is $t(1 - t^2)$, which is largest where $1 - 3t^2 = 0$:

$$
\tanh b = \frac{1}{\sqrt3} \quad\Longrightarrow\quad b = 0.66
$$

$$
|K| = \frac{4}{3\sqrt3}\,|W_1W_2W_3| = 0.77\,|W_1W_2W_3|
$$

A very large field freezes the hidden unit, and it then generates nothing.

(d) $K > 0$ needs $\tanh b\,W_1W_2W_3 < 0$. For example a positive field with three negative weights, or a negative field with three positive weights. The hidden unit also shifts the fields and the pair couplings of the visible units, and the other parameters of the model have to compensate for that.
:::

#### Problem 6: Project, learning with Monte Carlo averages

Replace the exact model averages in the ten-spin example of this page by Metropolis or Glauber sampling. (a) Learn the couplings from $M = 10^4$ configurations with model averages from $n$ sweeps of 100 chains at each learning step, for $n = 1$, 10 and 100. Compare each result with the exact learner on the same data. (b) Find how long the runs must be for the difference to drop below the statistical error that the Fisher information predicts. (c) Keep the chains from one learning step to the next and do not restart them. How much shorter can the runs be, and why? (d) Multiply all true couplings by 3, draw new data and repeat (a). Explain what limits the accuracy now.

#### Problem 7: Project, bars and stripes of nine pixels

Train an RBM with 6 hidden units on the 14 bars-and-stripes pictures of $3\times3$ pixels with CD-1 and CD-10. (a) Compute the exact log-likelihood by enumerating the 512 visible configurations and plot it during training. It can never exceed $-\ln14$. (b) Check that the probabilities of all 512 configurations sum to one, and that the frequencies of the pictures generated by long Gibbs chains agree with their exact probabilities within the sampling error. (c) Fit a pair model to the same pictures with the exact learner. How much log-likelihood does it reach, and which pictures does it generate? (d) How many hidden units are needed to come within 0.1 of $-\ln14$?

#### Problem 8: Too few samples

Use the widget of this lecture. (a) With 30 000 samples, press learn and record the error after 500 steps. Repeat for 3000, 300 and 30 samples. Does the error follow $1/\sqrt M$? (b) With 30 samples, let the learning run for several thousand steps. Describe what happens to the learned couplings and to the error, and explain it with Problem 3. (c) Press new samples several times at 300 samples. Which features of the learned network are the same every time, and which change? (d) Propose a change of the learning rule that would stop the growth seen in (b), and say what it would cost at 30 000 samples.
