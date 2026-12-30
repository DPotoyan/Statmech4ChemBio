---
kernelspec:
  name: python3
  display_name: Python 3
---

# Diffusion Models and Boltzmann Generators

[Slides for this lecture](https://dpotoyan.github.io/Statmech4ChemBio/slides/7_inference/08_boltzmann_generators.html)

:::{admonition} **What you will learn**

- Why sampling in statistical mechanics and generative modelling in machine learning are **one problem read in two directions**.
- **Normalizing flows**: an invertible map from noise to data whose density is known exactly, by the change-of-variables formula.
- **Boltzmann generators**: training a flow *by energy* (the variational free energy), *by example* (maximum likelihood), why energy training suffers **mode collapse**, and how **importance weights** make an imperfect generator exact.
- **Diffusion models**: the forward process is the Ornstein–Uhlenbeck process, the **score** $\nabla \ln p_t$ is a force, and the **reverse-time equation** turns noise back into data.
- **Denoising score matching**: learning the score from samples is a regression problem, predict the noise that was added.
- How to read all of this thermodynamically, and what has to be checked before a generated molecular ensemble can be trusted.

:::

## Two versions of one problem

Every simulation method in this course answers the same request: here is an energy function $U(x)$, give me configurations distributed as $e^{-\beta U(x)}/Z$. Machine learning has spent a decade on a request that looks different: here are a million images, give me new ones of the same kind. Put side by side, the two are mirror images.

| | Statistical mechanics | Generative modelling |
|:---|:---|:---|
| **Given** | the energy $U(x)$, so $p(x) \propto e^{-\beta U(x)}$ is known up to $Z$ | samples $x_1, \dots, x_N$ from an unknown $p(x)$ |
| **Wanted** | samples from $p(x)$ | more samples from $p(x)$ |
| **Hard because** | barriers: a trajectory decorrelates in a time $\propto e^{\beta \Delta U}$ | no formula for $p(x)$, in thousands of dimensions |
| **Classical tool** | Metropolis Monte Carlo, molecular dynamics | fit a parametric density by maximum likelihood |

A **generative model** removes the trajectory altogether. Draw a vector $z$ of independent Gaussian numbers, which costs nothing, and pass it through a map,

$$
z \sim \mathcal{N}(0, 1) \quad \longrightarrow \quad x = g_\theta(z).
$$

Every sample is independent of the last one: there is no correlation time and no barrier to wait for. All the difficulty has moved into finding the map $g_\theta$, whose parameters $\theta$ are fitted by optimisation. This lecture builds the map in two ways. A **normalizing flow** is a single invertible function. A **diffusion model** is a map assembled from many small steps of a stochastic process, and that process is the Brownian motion of [lecture 6.1](../6_kinetics/01_langevin.md), run backward.

The test case throughout is a particle in a tilted double well at a temperature where the barrier is $10\, k_B T$.

```{code-cell} python
:tags: [hide-input]
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from scipy.stats import norm

kBT = 0.1

def U(x, tilt=0.06):
    '''Tilted double well: barrier 1 = 10 k_B T, left well deeper by 0.12 = 1.2 k_B T.'''
    return (x**2 - 1)**2 + tilt * x

# in one dimension quadrature gives everything about the target exactly
xq = np.linspace(-2, 2, 1601)
dxq = xq[1] - xq[0]
p_target = np.exp(-U(xq) / kBT)
Z = p_target.sum() * dxq
p_target /= Z
cdf_target = np.cumsum(p_target) * dxq                  # cumulative distribution, for drawing exact samples
P_R = p_target[xq > 0].sum() * dxq                      # population of the right well
dF_exact = -np.log(P_R / (1 - P_R))                     # (F_R - F_L) / k_B T

# how long would Langevin dynamics wait for one crossing? Kramers' formula of lecture 6.4 at gamma = 1
w0, wb, gamma = np.sqrt(8), 2.0, 1.0
k_kramers = (np.sqrt(gamma**2 / 4 + wb**2) - gamma / 2) / wb * w0 / (2 * np.pi) * np.exp(-1 / kBT)

print(f'free energy F / k_B T = -ln Z = {-np.log(Z):.4f}')
print(f'population of the right well P_R = {P_R:.4f}    (F_R - F_L) / k_B T = {dF_exact:.4f}')
print(f'Kramers: one barrier crossing per {1 / k_kramers:.0f} time units, or {w0 / (2 * np.pi) / k_kramers:.0f} vibrations in the well')
```

A [Langevin trajectory](../6_kinetics/04_rates.md) needs tens of thousands of vibrations to cross once, and many crossings to measure the two populations. The numbers printed above, obtained here by quadrature, are what a generator has to reproduce without ever crossing the barrier.

## Normalizing flows: a map with a known density

### The change of variables

Let $z$ be a standard normal number with density $\mathcal{N}(z)$, and let $x = g(z)$ with $g$ monotonically increasing. The probability in an interval is the same whether we label it by $z$ or by $x$, so $q(x)\,dx = \mathcal{N}(z)\,dz$:

:::{important} **Change of variables**

$$
q(x) = \frac{\mathcal{N}(z)}{g'(z)}, \qquad \ln q(x) = \ln \mathcal{N}(z) - \ln g'(z), \qquad z = g^{-1}(x)
$$

In $d$ dimensions $g'(z)$ becomes the Jacobian determinant $\left| \det \partial g / \partial z \right|$.

:::

This is the Jacobian rule of the [random variables page](../1_stats/Random_Variables.md). For maps that are too complicated to differentiate by hand, automatic differentiation computes the same factor. Where the map stretches ($g' > 1$) the density is diluted, and where it compresses ($g' < 1$) the density piles up.

A **normalizing flow** is a family of invertible maps $g_\theta$ flexible enough to bend a Gaussian into a complicated distribution, and built so that the Jacobian is cheap to compute. The model then has two properties that almost no other model of a high-dimensional distribution has at the same time: it can be **sampled** in one step, and its density $q_\theta(x)$ can be **evaluated** exactly, normalisation included.

### A flow for the double well

In one dimension a monotone map is easy to write down. Ours is a straight line plus $K = 3$ smooth steps,

$$
x = g_\theta(z) = a + b\, z + \sum_{k=1}^{K} c_k \tanh\!\left( \frac{z - d_k}{e_k} \right), \qquad b,\ c_k,\ e_k > 0,
$$

with $2 + 3K = 11$ parameters. Each step moves all the noise above $d_k$ to the right by $2 c_k$, and the slope $b$ sets how wide the pieces are.

```{code-cell} python
:tags: [hide-input]
K = 3                                                    # number of tanh steps

def flow(z, theta):
    '''The map x = g(z) and ln g'(z): a line plus K smooth steps. Positive parameters are stored as logarithms.'''
    a, b = theta[0], np.exp(theta[1])
    c, d, e = np.exp(theta[2:2 + K]), theta[2 + K:2 + 2 * K], np.exp(theta[2 + 2 * K:])
    steps = np.tanh((z[:, None] - d) / e)
    return a + b * z + steps @ c, np.log(b + (1 - steps**2) @ (c / e))

def start(center, width, step=0.01):
    '''Starting parameters: the Gaussian N(center, width^2) plus K steps of height `step` at z = -1, 0, 1.'''
    return np.concatenate([[center, np.log(width)], np.log([step] * K), [-1.0, 0.0, 1.0], np.log([0.5] * K)])

box = [(-5, 5)] * (2 + 3 * K)                            # limits for the optimiser: no absurdly sharp or tall steps

z_table = np.linspace(-8, 8, 4001)
def log_q(x, theta):
    '''ln q(x) of the flow: invert the monotone map by table lookup, then change variables.'''
    x_table, log_slope = flow(z_table, theta)
    return norm.logpdf(np.interp(x, x_table, z_table)) - np.interp(x, x_table, log_slope)
```

Before any training, one step set by hand already shows how a flow makes two peaks out of one. Put a sharp step at $d = \Phi^{-1}(1 - P_R)$, where $\Phi$ is the cumulative distribution of the standard normal: the fraction $1 - P_R$ of the noise below the step lands in the left well and the rest is thrown across the barrier.

```{code-cell} python
:tags: [hide-input]
# fig: gm_flow
# A flow built by hand: Gaussian noise, the map with one sharp step, and the density it produces
d_hand = norm.ppf(1 - P_R)
theta_hand = np.concatenate([[0.0, np.log(0.11)], np.log([1.0, 1e-6, 1e-6]), [d_hand, -3.0, 3.0], np.log([0.04, 0.5, 0.5])])
zz = np.linspace(-3.5, 3.5, 1401)
x_map, _ = flow(zz, theta_hand)
z_s = np.random.default_rng(0).standard_normal(40000)
x_s, _ = flow(z_s, theta_hand)

fig, ax = plt.subplots(ncols=3, figsize=(11.5, 3.5))
ax[0].plot(zz, norm.pdf(zz), 'k', lw=1.6)
ax[0].fill_between(zz, norm.pdf(zz), where=zz < d_hand, color='steelblue', alpha=0.45, label=f'below the step: {1 - P_R:.0%}')
ax[0].fill_between(zz, norm.pdf(zz), where=zz >= d_hand, color='darkorange', alpha=0.5, label=f'above the step: {P_R:.0%}')
ax[0].set(xlabel='noise $z$', ylabel=r'$\mathcal{N}(z)$', title='Draw noise', ylim=(0, 0.62))
ax[0].legend(fontsize=8.5, loc='upper left')

ax[1].plot(zz[zz < d_hand], x_map[zz < d_hand], color='steelblue', lw=2.2)
ax[1].plot(zz[zz >= d_hand], x_map[zz >= d_hand], color='darkorange', lw=2.2)
ax[1].axvline(d_hand, color='0.5', lw=0.8, ls='--')
ax[1].annotate('gentle slope:\ndensity piles up', (-1.6, -1.2), (-3.3, 0.2), fontsize=9, arrowprops=dict(arrowstyle='->', color='0.3'))
ax[1].annotate('steep step:\ndensity is diluted', (d_hand, 0.0), (1.0, -0.75), fontsize=9, arrowprops=dict(arrowstyle='->', color='0.3'))
ax[1].set(xlabel='noise $z$', ylabel=r'$x = g_\theta(z)$', title='Push it through the map')

xs = np.linspace(-1.8, 1.8, 721)
ax[2].fill_between(xq, p_target, color='0.82', lw=0, label=r'target $e^{-\beta U}/Z$')
ax[2].hist(x_s, bins=120, range=(-1.8, 1.8), density=True, histtype='step', color='crimson', lw=1.0, label='samples $g(z)$')
ax[2].plot(xs, np.exp(log_q(xs, theta_hand)), 'k', lw=1.4, label=r'$q(x) = \mathcal{N}(z)/g^\prime(z)$')
ax[2].set(xlabel='$x$', ylabel='density', title='A bimodal density, known exactly', xlim=(-1.8, 1.8))
ax[2].legend(fontsize=8.5, loc='upper center')
fig.tight_layout()
plt.show()
```

The black curve is the formula $\mathcal{N}(z)/g'(z)$ and the histogram is what comes out when noise is pushed through the map: they agree, as they must. The populations are already right, because we placed the step using the answer. The shapes of the peaks are not: each is a piece of a Gaussian, and the real wells are not. Training has to find the eleven parameters without being told the answer.

## Boltzmann generators

A **Boltzmann generator** (Noé, Olsson, Köhler and Wu, 2019) is a normalizing flow trained to turn Gaussian noise into the Boltzmann distribution of a given energy function. There are two ways to train it, and they are the two directions of the relative entropy of the [lecture on variational methods](05_variational.md).

### Training by energy: the variational free energy

The generator's density $q_\theta$ is a trial distribution, so the Gibbs–Bogoliubov inequality of the [lecture on variational methods](05_variational.md) applies to it:

$$
F[q_\theta] = \langle U \rangle_{q_\theta} - T\, S[q_\theta] = F + k_B T\, D_{\mathrm{KL}}(q_\theta \,\|\, p) \;\ge\; F .
$$

For a flow both terms are averages over the noise. The energy term is $U$ evaluated at the generated points. The entropy follows from the change of variables: $S[q]/k_B = -\langle \ln q \rangle = S[\mathcal{N}]/k_B + \langle \ln g'(z) \rangle$, the entropy of the noise plus the average logarithm of how much the map stretches it.

:::{important} **Variational free energy of a flow**

$$
\beta F[q_\theta] = \Big\langle\, \beta U\big(g_\theta(z)\big) - \ln g_\theta'(z) \,\Big\rangle_{z \sim \mathcal{N}} - \tfrac{1}{2} \ln (2 \pi e)
$$

:::

Minimising this over $\theta$ is **training by energy**. It needs no data at all: only the energy function, evaluated at the generator's own samples. The two terms compete in the usual way. The energy term wants every sample at the bottom of a well, and the entropy term, $-\langle \ln g' \rangle$, penalises the compression that would take.

```{code-cell} python
:tags: [hide-input]
z_batch = norm.ppf((np.arange(2000) + 0.5) / 2000)       # a fixed batch of noise, spread evenly over the Gaussian

def free_energy(theta, potential=U, kT=kBT):
    '''Variational free energy F[q] / k_B T of the flow: mean energy minus entropy.'''
    x, log_slope = flow(z_batch, theta)
    return np.mean(potential(x) / kT - log_slope) - 0.5 * np.log(2 * np.pi * np.e)

fit_right = minimize(free_energy, start(+1.0, 0.2), method='L-BFGS-B', bounds=box)    # start as a narrow Gaussian in the right well
fit_left = minimize(free_energy, start(-1.0, 0.2), method='L-BFGS-B', bounds=box)     # start in the left well

print(f'exact free energy                 F / k_B T = {-np.log(Z):.3f}')
for name, fit, P in [('right', fit_right, P_R), ('left', fit_left, 1 - P_R)]:
    in_right = np.mean(flow(z_batch, fit.x)[0] > 0)
    print(f'trained by energy, start {name:5s}:  F[q] / k_B T = {fit.fun:.3f}   excess = {fit.fun + np.log(Z):.3f}'
          f'   samples in the right well: {in_right:.0%}   -ln P_{name} = {-np.log(P):.3f}')
```

Neither run found the free energy. Each generator ended with all of its samples in one well, the one where it started, and the excess free energy is not a rough number: it equals $-\ln P_{\text{well}}$ to three decimal places. That is what the inequality gives for a generator that reproduces one well perfectly and ignores the other. The Boltzmann distribution restricted to a well is $p(x)/P_{\text{well}}$ inside it and zero outside, and its relative entropy to $p$ is $\ln (1/P_{\text{well}})$.

### Training by example: maximum likelihood

If samples from the target are available, the flow can be fitted to them as any density model is fitted to data, by maximising the log-likelihood $\langle \ln q_\theta(x) \rangle_{\text{data}}$. This is possible because a flow has an exact $\ln q_\theta(x)$, and it minimises the other relative entropy, $D_{\mathrm{KL}}(p \,\|\, q_\theta)$, the mass-covering direction.

There is an obvious objection: equilibrium samples from every well are the thing we could not get. What we can get are short simulations started in each known state. Each explores its own well thoroughly and never crosses, so together they show where the wells are and say nothing about their relative populations. We imitate that with 1000 examples from each well: a 50:50 data set for a system whose equilibrium populations are 76:24.

```{code-cell} python
:tags: [hide-input]
rng = np.random.default_rng(0)
u_left, u_right = rng.uniform(0, 1 - P_R, 1000), rng.uniform(1 - P_R, 1, 1000)
examples = np.interp(np.concatenate([u_left, u_right]), cdf_target, xq)    # two "short simulations", one per well

minus_log_likelihood = lambda theta: -np.mean(log_q(examples, theta))
fits = [minimize(minus_log_likelihood, start(0.0, width, step=0.3), method='L-BFGS-B', bounds=box) for width in (0.3, 0.5, 1.0)]
fit_example = min(fits, key=lambda fit: fit.fun)           # the optimiser finds local optima: keep the best of three starts
fit_both = minimize(free_energy, fit_example.x, method='L-BFGS-B', bounds=box)             # then train by energy from there

print('log-likelihood per example from the three starts:', np.round([-fit.fun for fit in fits], 3))
print(f'examples: {np.mean(examples > 0):.1%} in the right well    equilibrium: {P_R:.1%}')
for name, theta in [('by example', fit_example.x), ('by example, then energy', fit_both.x)]:
    print(f'trained {name:24s}: excess free energy = {free_energy(theta) + np.log(Z):.3f} k_B T'
          f'   samples in the right well: {np.mean(flow(z_batch, theta)[0] > 0):.1%}')
```

```{code-cell} python
:tags: [hide-input]
# fig: gm_training
# Four ways to train the same flow: by energy from either well, by example, and by example followed by energy
panels = [('by energy, started in the right well', fit_right.x, 'crimson'), ('by energy, started in the left well', fit_left.x, 'crimson'),
          ('by example (50:50 examples)', fit_example.x, 'steelblue'), ('by example, then by energy', fit_both.x, 'darkgreen')]
xs = np.linspace(-1.8, 1.8, 1441)
fig, ax = plt.subplots(ncols=4, figsize=(12.5, 3.1), sharey=True)
for a, (name, theta, color) in zip(ax, panels):
    a.fill_between(xq, p_target, color='0.82', lw=0, label='target')
    a.plot(xs, np.exp(log_q(xs, theta)), color=color, lw=1.5, label='generator $q(x)$')
    excess = free_energy(theta) + np.log(Z)
    a.set(xlabel='$x$', xlim=(-1.8, 1.8), ylim=(0, 5.2))
    a.set_title(name, fontsize=9.5)
    a.text(0.5, 0.95, fr'$F[q] - F = {excess:.2f}\ k_BT$', transform=a.transAxes, ha='center', va='top', fontsize=10)
ax[0].set_ylabel('density')
ax[0].legend(fontsize=8, loc='center')
fig.tight_layout()
plt.show()
```

Trained by example, the generator covers both wells and reproduces what it was shown, including the wrong 50:50 populations. Energy training started from there repairs them and brings the excess free energy down to about a hundredth of $k_B T$. This is the recipe of the original Boltzmann generators: examples tell the generator **where** the states are, and the energy tells it **how much** of each there should be.

Why could energy training move a quarter of the samples across the barrier now, when it could not move any before? Look at the hand-built flow above. Once both wells are populated, the populations are set by the position of the step, and sliding the step moves probability from one well to the other without putting more samples on the barrier.

One technical remark. The limits imposed on the parameters matter for training by example: without them the likelihood can be raised without bound by placing an infinitely sharp step on a single data point. This is overfitting, and the limits are the crudest form of the priors of [lecture 7.1](01_bayes_maxent.md).

### Mode collapse is the rare-event problem again

Why did energy training fail? A generator trained by energy learns about $U$ only where it already puts samples. To discover the second well it would have to move some probability there, and every intermediate map on the way puts samples on the barrier, where the energy term costs $e^{\beta \Delta U}$ more than anything gained. The signal that a second well exists is exponentially small, by the same factor that makes [barrier crossing rare](../6_kinetics/04_rates.md) in dynamics. This is the mode-seeking behaviour of $D_{\mathrm{KL}}(q \,\|\, p)$ from the [lecture on variational methods](05_variational.md), and for a multimodal target it is called **mode collapse**.

The barrier height decides whether it happens. Repeat the energy training at a series of temperatures, keeping the tilt at $1.2\, k_B T$ and starting from Gaussians of three different widths in the right well:

```{code-cell} python
:tags: [hide-input]
barriers = np.array([2, 3, 4, 5, 6, 7, 8, 9, 10, 12])                       # barrier height in units of k_B T
widths = (0.1, 0.2, 0.3)                                                     # three starting widths, all in the right well
excess, one_well = [], []
for b in barriers:
    kT = 1 / b
    potential = lambda x: U(x, tilt=0.6 * kT)
    boltz = np.exp(-potential(xq) / kT)
    fits = [minimize(free_energy, start(+1.0, w), args=(potential, kT), method='L-BFGS-B', bounds=box) for w in widths]
    excess.append([fit.fun + np.log(boltz.sum() * dxq) for fit in fits])     # F[q] - F
    P_right = boltz[xq > 0].sum() / boltz.sum()
    one_well.append([-np.log(P_right), -np.log(1 - P_right)])                # excess if all samples sit in the right or the left well
excess, one_well = np.array(excess), np.array(one_well)
print('barrier / k_B T :', barriers)
for w, row in zip(widths, excess.T):
    print(f'(F[q] - F)/k_B T, starting width {w}:', np.round(row, 2))
```

```{code-cell} python
:tags: [hide-input]
# fig: gm_collapse
# Energy training started in the right well, from three starting widths: the excess free energy against barrier height
fig, ax = plt.subplots(figsize=(6.6, 3.7))
ax.plot(barriers, one_well[:, 0], '--', color='crimson', lw=1.5, label=r'right well only: $-\ln P_R$')
ax.plot(barriers, one_well[:, 1], '--', color='steelblue', lw=1.5, label=r'left well only: $-\ln P_L$')
ax.axhline(0, color='0.4', lw=1.0, label='exact: both wells')
for i, (w, marker) in enumerate(zip(widths, 'osD')):
    ax.plot(barriers + 0.12 * (i - 1), excess[:, i], marker, color='k', ms=5.5, mfc='none' if i else 'k', label=f'trained flow, starting width {w}')
ax.set(xlabel=r'barrier height $\Delta U / k_B T$', ylabel=r'$(F[q] - F)\,/\,k_B T$', ylim=(-0.12, 1.75),
       title='Energy training started in the right well')
ax.legend(fontsize=8, loc='center left')
fig.tight_layout()
plt.show()
```

Every run ends close to one of three levels. Near zero, the generator has found both wells. On a dashed line, all of its samples are in one well: usually the one it started in, and sometimes the other, deeper one, when a long step of the optimiser carried the whole generator across. Over a low barrier the tail of the generator reaches the second well and most runs find both. Over a high one no run does. Which run lands where at intermediate barriers depends on details of the optimiser and of the start, and changes if either is touched; the trend does not. Chemical barriers are far above the threshold seen here.

### Importance weights make an imperfect generator exact

A trained generator is never perfect. Because its density is known, the error can be removed. Each sample gets a weight, the ratio of what it should have been to what it was:

:::{important} **Reweighting a generator**

$$
w(x) = \frac{e^{-\beta U(x)}}{q_\theta(x)}, \qquad \langle A \rangle_p = \frac{\langle w A \rangle_q}{\langle w \rangle_q}, \qquad Z = \langle w \rangle_q, \qquad N_{\text{eff}} = \frac{\big( \sum_i w_i \big)^2}{\sum_i w_i^2}
$$

:::

This is the [importance sampling](../4_ising/01_MC.md) of the Monte Carlo lecture with a learned proposal. The mean weight is the partition function itself, something neither Metropolis nor molecular dynamics gives. The **effective sample size** $N_{\text{eff}}$ says how many equally weighted samples the weighted set is worth: it equals $N$ when all weights are equal and drops toward 1 when a few samples carry everything.

```{code-cell} python
:tags: [hide-input]
def reweight(theta, n=200_000, seed=0):
    '''Samples of the generator and their log importance weights ln w = -U/kT - ln q.'''
    z = np.random.default_rng(seed).standard_normal(n)
    x, log_slope = flow(z, theta)
    return x, -U(x) / kBT - (norm.logpdf(z) - log_slope)

def free_energy_difference(x, w, n_blocks=20):
    '''(F_R - F_L)/k_B T from weighted counts in the two wells, with an error from blocks.'''
    right = x > 0
    if min(right.mean(), 1 - right.mean()) < 1e-3:                           # (almost) no samples in one well: no estimate
        return np.nan, np.nan
    blocks = [-np.log(wb[rb].sum() / wb[~rb].sum()) for wb, rb in zip(np.array_split(w, n_blocks), np.array_split(right, n_blocks))]
    return -np.log(w[right].sum() / w[~right].sum()), np.std(blocks) / np.sqrt(n_blocks)

print(f'exact:  ln Z = {np.log(Z):.4f}    (F_R - F_L)/k_B T = {dF_exact:.4f}\n')
print('generator                  N_eff / N    ln Z from <w>    F_R - F_L, raw counts    F_R - F_L, reweighted')
results = {}
for name, theta in [('energy, start right', fit_right.x), ('energy, start left', fit_left.x), ('example', fit_example.x), ('example, then energy', fit_both.x)]:
    x, log_w = reweight(theta)
    w = np.exp(log_w - log_w.max())
    ess = w.sum()**2 / (w**2).sum() / len(w)
    lnZ = np.log(np.mean(np.exp(log_w)))
    raw, raw_err = free_energy_difference(x, np.ones_like(w))
    rew, rew_err = free_energy_difference(x, w)
    results[name] = (ess, lnZ, raw, raw_err, rew, rew_err)
    fmt = lambda v, e: '        none        ' if np.isnan(v) else f'{v:8.3f} +- {e:.3f}    '
    print(f'{name:24s} {ess:9.3f} {lnZ:15.4f}      {fmt(raw, raw_err)}   {fmt(rew, rew_err)}')
```

```{code-cell} python
:tags: [hide-input]
# fig: gm_reweight
# Partition function and free-energy difference from four generators, before and after reweighting
names = list(results)
short = ['energy,\nstart right', 'energy,\nstart left', 'example', 'example,\nthen energy']
fig, ax = plt.subplots(ncols=3, figsize=(12, 3.5), gridspec_kw={'width_ratios': [1, 1, 1.15]})

ax[0].bar(range(4), [results[n][0] for n in names], color=['crimson', 'crimson', 'steelblue', 'darkgreen'], width=0.6)
ax[0].set(ylabel=r'$N_{\rm eff}/N$', ylim=(0, 1.12), title='Effective sample size')
ax[0].set_xticks(range(4), short, fontsize=8.5)

ax[1].bar(range(4), [results[n][1] - np.log(Z) for n in names], color=['crimson', 'crimson', 'steelblue', 'darkgreen'], width=0.6)
ax[1].axhline(0, color='k', lw=1.0)
ax[1].axhline(np.log(P_R), color='crimson', lw=1.0, ls='--')
ax[1].axhline(np.log(1 - P_R), color='crimson', lw=1.0, ls=':')
ax[1].text(3.45, np.log(P_R) + 0.04, r'$\ln P_R$', ha='right', fontsize=9, color='crimson')
ax[1].text(3.45, np.log(1 - P_R) - 0.13, r'$\ln P_L$', ha='right', fontsize=9, color='crimson')
ax[1].set(ylabel=r'$\ln \langle w \rangle - \ln Z$', ylim=(-1.7, 0.25), title='Error of the partition function')
ax[1].set_xticks(range(4), short, fontsize=8.5)

for i, n in enumerate(names[2:]):
    ess, lnZ, raw, raw_err, rew, rew_err = results[n]
    ax[2].errorbar(i - 0.12, raw, raw_err, fmt='s', color='0.45', capsize=3, label='raw counts' if i == 0 else None)
    ax[2].errorbar(i + 0.12, rew, rew_err, fmt='o', color='k', capsize=3, label='reweighted' if i == 0 else None)
ax[2].axhline(dF_exact, color='crimson', lw=1.2, label='exact (quadrature)')
ax[2].set(ylabel=r'$(F_R - F_L)\,/\,k_B T$', xlim=(-0.6, 1.6), title='Free-energy difference of the wells')
ax[2].set_xticks(range(2), short[2:], fontsize=8.5)
ax[2].legend(fontsize=8.5)
fig.tight_layout()
plt.show()
```

Three things are worth reading off.

- **Reweighting removes the bias of a generator that covers every state.** The generator trained on 50:50 examples puts half of its samples in each well, so its raw counts give a free-energy difference near zero. After reweighting it agrees with quadrature within the error bar, and so does $\ln Z$. The refined generator needs only a small correction.
- **The price is statistical.** The 50:50 generator keeps about three quarters of its samples as effective ones, and the refined one nearly all. In a system with many degrees of freedom the weights spread over many orders of magnitude and $N_{\text{eff}}/N$ falls quickly with dimension (Problem 2), which is the main obstacle to scaling this method up.
- **Reweighting cannot repair a generator that misses a state.** The two collapsed generators have $N_{\text{eff}}/N \approx 1$: nearly every weight is the same, which looks perfect. Their partition function is wrong by exactly the factor $P_{\text{well}}$, and they give no free-energy difference at all. A weight can only correct samples that exist. A high effective sample size is necessary, never sufficient.

The weights also connect this lecture to the [fluctuation theorems](../6_kinetics/06_fluctuation_theorems.md). Write the weight as $w = \sqrt{2\pi}\, e^{-\beta W}$ with

$$
\beta W(z) = \beta U\big(g_\theta(z)\big) - \ln g_\theta'(z) - \tfrac{1}{2} z^2 .
$$

Then $\langle e^{-\beta W} \rangle = Z/\sqrt{2\pi} = e^{-\beta \Delta F}$, where $\Delta F$ is the free-energy difference between the target and the Gaussian reference. This has the form of the Jarzynski equality for an instantaneous switch, that is, [free-energy perturbation](../6_kinetics/06_fluctuation_theorems.md), with one change: the configuration is moved by the map while the energy function is switched, and $W$ includes the entropy the map supplies. Training by energy minimises the average, $\langle \beta W \rangle \ge \beta \Delta F$, which is the second law. A Boltzmann generator is a free-energy perturbation whose endpoints have been made to overlap by a learned change of coordinates.

## Diffusion models

A flow has to do everything in one invertible step, and designing flexible invertible maps in thousands of dimensions is hard. A diffusion model avoids the problem by never writing the map down. It is defined by a process, and the process comes from [lecture 6.1](../6_kinetics/01_langevin.md).

### Forward: the data relaxes into noise

Take the data, here positions $x_0$ sampled from the double well, and treat every data point as the starting position of an overdamped Brownian particle in a harmonic trap $U_{\text{trap}} = \tfrac{1}{2} x^2$. The data set is the initial condition of an ensemble; the trap has nothing to do with the double well. In units with $m\gamma = 1$ and $k_B T = 1$ (so $D = 1$ and the relaxation time is $\tau = 1$), each point follows the **Ornstein–Uhlenbeck process**

$$
\dot{x} = -x + \sqrt{2}\, \eta(t).
$$

Its exact solution from lecture 6.1 says where a point is after a time $t$:

:::{important} **Forward (noising) process**

$$
x_t = \alpha_t\, x_0 + \sigma_t\, \varepsilon, \qquad \alpha_t = e^{-t}, \qquad \sigma_t^2 = 1 - e^{-2t}, \qquad \varepsilon \sim \mathcal{N}(0, 1)
$$

:::

The **signal** $\alpha_t$ decays and the **noise** $\sigma_t$ grows, and by $t \approx 3$ every point is a sample of the standard normal distribution, whatever the data were. The density of the ensemble, $p_t(x)$, obeys the Fokker–Planck equation of the trap and interpolates between the data distribution $p_0$ and the Gaussian. In one dimension we can compute it by brute force, summing over where each point may have come from:

$$
p_t(x) = \int p_0(x_0)\; \mathcal{N}\!\big(x;\ \alpha_t x_0,\ \sigma_t^2\big)\, dx_0 .
$$

```{code-cell} python
:tags: [hide-input]
def signal_noise(t):
    '''alpha_t and sigma_t of the Ornstein-Uhlenbeck process with relaxation time 1 and D = 1.'''
    alpha = np.exp(-t)
    return alpha, np.sqrt(1 - alpha**2)

xg = np.linspace(-5, 5, 501)
dxg = xg[1] - xg[0]

def noised(t):
    '''Density p_t and score d ln p_t / dx on the grid xg, by quadrature over the starting point x_0.'''
    alpha, sigma = signal_noise(t)
    kernel = np.exp(-(xg[:, None] - alpha * xq[None, :])**2 / (2 * sigma**2)) / np.sqrt(2 * np.pi * sigma**2)
    p = kernel @ (p_target * dxq)
    dp = (kernel * (alpha * xq[None, :] - xg[:, None]) / sigma**2) @ (p_target * dxq)
    return p, dp / np.maximum(p, 1e-300)

t_end, t_min, n_steps = 4.0, 1e-3, 400
ts = t_min + (t_end - t_min) * (np.arange(n_steps + 1) / n_steps)**2       # time grid, finer near the data
p_table, exact_score = map(np.array, zip(*[noised(t) for t in ts]))        # one row per time
```

The tables cover the times from $t_{\min} = 10^{-3}$ to $t_{\text{end}} = 4$ in 400 steps that shrink toward the data, where the density changes fastest.

```{code-cell} python
:tags: [hide-input]
# fig: gm_forward
# The forward process: density and trajectories in space-time, snapshots against the exact density, and the decay of the relative entropy
rng = np.random.default_rng(1)
x0_big = np.interp(rng.random(40000), cdf_target, xq)
paths = [x0_big[:14].copy()]
for k in range(1, n_steps + 1):                                             # exact Ornstein-Uhlenbeck transition from ts[k-1] to ts[k]
    a, s = signal_noise(ts[k] - ts[k - 1])
    paths.append(a * paths[-1] + s * rng.standard_normal(14))
paths = np.array(paths)

fig, ax = plt.subplots(ncols=3, figsize=(12.5, 3.7), gridspec_kw={'width_ratios': [1.35, 1.2, 0.95]})
ax[0].pcolormesh(ts, xg, np.sqrt(p_table.T), cmap='Blues', shading='gouraud', rasterized=True)
ax[0].plot(ts, paths, lw=0.6, color='k', alpha=0.75)
ax[0].set(xlabel='time $t$', ylabel='$x$', xlim=(0, 3), ylim=(-3.2, 3.2), title='Data dissolve into noise')
ax[0].annotate('', (2.6, -2.75), (0.4, -2.75), arrowprops=dict(arrowstyle='->', color='k'))
ax[0].text(1.5, -2.6, 'forward', ha='center', va='bottom', fontsize=9)

colors = plt.cm.viridis(np.linspace(0, 0.85, 4))
for t, c in zip([0.02, 0.2, 0.7, 3.0], colors):
    a, s = signal_noise(t)
    x_t = a * x0_big + s * rng.standard_normal(len(x0_big))
    ax[1].hist(x_t, bins=140, range=(-3.5, 3.5), density=True, color=c, alpha=0.28)
    ax[1].plot(xg, noised(t)[0], color=c, lw=1.5, label=f'$t = {t}$')
ax[1].plot(xg, norm.pdf(xg), 'k--', lw=1.0, label=r'$\mathcal{N}(0, 1)$')
ax[1].set(xlabel='$x$', ylabel='$p_t(x)$', xlim=(-3.5, 3.5), ylim=(0, 2.0), title='Samples against the exact $p_t$')
ax[1].legend(fontsize=8.5)

kl_t = np.sum(p_table * (np.log(np.maximum(p_table, 1e-300)) - norm.logpdf(xg)), axis=1) * dxg
ax[2].semilogy(ts, kl_t, 'k', lw=1.6)
ax[2].semilogy(ts, kl_t[-1] * np.exp(-2 * (ts - ts[-1])), '--', color='crimson', lw=1.0, label=r'$\propto e^{-2t}$')
ax[2].set(xlabel='time $t$', ylabel=r'$D_{\rm KL}(p_t \,\|\, \mathcal{N})$ in nats', xlim=(0, 4), ylim=(1e-4, 3), title='What is left of the data')
ax[2].legend(fontsize=8.5)
fig.tight_layout()
plt.show()
print(f'relative entropy from the Gaussian: {kl_t[0]:.3f} nats at t = {ts[0]:.3f}, {kl_t[-1]:.1e} nats at t = {ts[-1]:.0f}')
```

The right panel is the statement of lecture 6.2 that the [free energy of a relaxing ensemble](../6_kinetics/02_fokker_planck.md) can only decrease. Measured from the equilibrium of the trap it is the relative entropy $D_{\mathrm{KL}}(p_t \,\|\, \mathcal{N})$, in units of $k_B T$. It starts at about 1.5 nats, which is all that distinguishes this data set from noise, and decays as $e^{-2t}$ at late times. By $t = 4$ nothing measurable is left. Noising is ordinary relaxation to equilibrium, and it destroys the information in the data in the same way that any relaxation dissipates free energy.

### The score is a force

Define, for the ensemble at time $t$, the potential of mean force of its density, as on the [fluids page](../5_fluids/02_liquids.md) for $g(r)$:

$$
w_t(x) = -k_B T \ln p_t(x), \qquad \text{so that} \qquad \frac{\partial \ln p_t}{\partial x} = -\frac{1}{k_B T} \frac{\partial w_t}{\partial x} .
$$

The gradient of the logarithm of a density is called the **score** in statistics and machine learning. For us it is a force: the mean force of the noised ensemble in units of $k_B T$. At $t = 0$ it is the physical force of the double well, $-U'(x)/k_B T_{\text{phys}}$. At late times it is the force of the trap, $-x$.

Two properties make the score the right thing to learn. It does **not involve the normalisation**: $\nabla \ln (e^{-\beta U}/Z) = -\beta \nabla U$, and $Z$ has dropped out, so a model of the score never needs a partition function. And it is **local**: it says which way probability increases from where you stand, which is what a sampler needs.

```{code-cell} python
:tags: [hide-input]
# fig: gm_score
# The potential of mean force of the noised data, its score, and the potential in which the reversed process moves
times = [0.001, 0.02, 0.1, 0.3, 1.0, 4.0]
colors = plt.cm.viridis(np.linspace(0, 0.9, len(times)))
fig, ax = plt.subplots(ncols=3, figsize=(12.5, 4.0))
for t, c in zip(times, colors):
    p, s = noised(t)
    w = -np.log(np.maximum(p, 1e-300))
    ax[0].plot(xg, w - w.min(), color=c, lw=1.5, label=f'$t = {t}$')
    ax[1].plot(xg, s, color=c, lw=1.5)
    u_rev = 2 * w - 0.5 * xg**2
    ax[2].plot(xg, u_rev - u_rev[np.abs(xg) < 2.2].min(), color=c, lw=1.5)
ax[0].plot(xg, 0.5 * xg**2, 'k--', lw=1.0, label=r'trap, $x^2/2$')
ax[1].plot(xg, -xg, 'k--', lw=1.0)
ax[2].plot(xg, 0.5 * xg**2, 'k--', lw=1.0)
ax[0].set(xlabel='$x$', ylabel=r'$w_t(x)/k_BT = -\ln p_t(x)$', xlim=(-2.6, 2.6), ylim=(-0.3, 12), title='Potential of mean force')
ax[1].set(xlabel='$x$', ylabel=r'score $\partial_x \ln p_t$', xlim=(-2.6, 2.6), ylim=(-14, 14), title='Score: the mean force')
ax[2].set(xlabel='$x$', ylabel=r'$(2 w_t - U_{\rm trap})/k_BT$', xlim=(-2.6, 2.6), ylim=(-0.5, 22), title='Potential of the reversed process')
fig.legend(*ax[0].get_legend_handles_labels(), loc='lower center', ncol=7, fontsize=9, frameon=False)
fig.tight_layout(rect=(0, 0.07, 1, 1))
plt.show()
```

Read from late times to early ones (yellow to purple), the potential of mean force starts as the parabola of the trap, flattens at the bottom, and splits into two wells that deepen and sharpen into the double well of the data. The right panel is explained next.

### Reversing time

Suppose we film the forward process and play the film backward. Points start as featureless noise and assemble themselves into the data distribution. Is the reversed film the film of some other Brownian motion that we could simulate? It is, and the argument takes three lines with the probability current of lecture 6.2.

For an overdamped particle in the trap the current is $J = -\dfrac{U_{\text{trap}}'}{m\gamma}\, p_t - D\, \partial_x p_t$. In the reversed film the density runs through the same $p_t$ in the opposite order, so its current must be $-J$. A diffusion with the same noise strength $D$ and an unknown drift velocity $v_{\text{rev}}$ has the current $v_{\text{rev}}\, p_t - D\, \partial_x p_t$. Setting this equal to $-J$ gives $v_{\text{rev}} = U_{\text{trap}}'/(m\gamma) + 2D\, \partial_x \ln p_t$.

:::{important} **Reverse-time equation (Anderson, 1982)**

With the clock $u = t_{\text{end}} - t$ running forward while $t$ runs backward,

$$
\frac{dx}{du} = \underbrace{+\frac{1}{m\gamma} \frac{dU_{\text{trap}}}{dx}}_{\text{trap force, reversed}} \; + \; \underbrace{2D\, \frac{\partial \ln p_t(x)}{\partial x}}_{\text{twice the score}} \; + \; \sqrt{2D}\; \eta(u)
\qquad \xrightarrow{\ m\gamma = 1,\ D = 1,\ U_{\text{trap}} = x^2/2\ } \qquad
\frac{dx}{du} = x + 2\, \partial_x \ln p_t(x) + \sqrt{2}\, \eta(u)
$$

Started from $p_{t_{\text{end}}}$, this process has the density $p_t$ at every time, and it ends in the data distribution $p_0$.

:::

Three remarks.

- **Only the score is needed.** Everything else in the equation is known in advance. Whoever knows $\partial_x \ln p_t(x)$ for all $t$ can turn Gaussian noise into data.
- **It is Brownian motion in a moving potential.** With $D = k_B T/(m\gamma)$ the drift is $-\dfrac{1}{m\gamma} \dfrac{\partial}{\partial x} \big[ 2 w_t(x) - U_{\text{trap}}(x) \big]$: the reversed process is ordinary overdamped Langevin dynamics, at the same temperature, in the time-dependent potential $2 w_t - U_{\text{trap}}$ of the right panel above. It starts as the trap itself and ends as two steep wells.
- **At equilibrium nothing changes.** If the ensemble is already the Boltzmann distribution of the trap, $w_t = U_{\text{trap}}$ and the reversed process is the forward process: an equilibrium film looks the same in both directions. This is [detailed balance](../6_kinetics/02_fokker_planck.md), and it is why the two directions differ only when the ensemble is out of equilibrium, as noised data are.

:::{admonition} **Derivation: from the Fokker–Planck equation, and the equation without noise**
:class: dropdown

The forward density obeys the Smoluchowski equation of [lecture 6.2](../6_kinetics/02_fokker_planck.md). Write $v(x) = -U_{\text{trap}}'(x)/(m\gamma)$ for the drift velocity:

$$
\frac{\partial p_t}{\partial t} = -\frac{\partial}{\partial x}\big[ v\, p_t \big] + D\, \frac{\partial^2 p_t}{\partial x^2} .
$$

**The reversed diffusion.** In the clock $u = t_{\text{end}} - t$ the time derivative changes sign, $\partial_u p = \partial_x [v\, p] - D\, \partial_x^2 p$. We want to read the right side as the Fokker–Planck operator of a process with the same diffusion coefficient, which requires a term $+D\, \partial_x^2 p$. Add and subtract $2D\, \partial_x^2 p$ and use $\partial_x^2 p = \partial_x \big[ p\; \partial_x \ln p \big]$:

$$
\frac{\partial p}{\partial u} = -\frac{\partial}{\partial x}\Big[ \big( -v + 2D\, \partial_x \ln p \big)\, p \Big] + D\, \frac{\partial^2 p}{\partial x^2} .
$$

This is the Smoluchowski equation of a particle with drift velocity $-v + 2D\, \partial_x \ln p_t$ and noise strength $D$, which is the reverse-time equation. The argument shows that the two processes have the same density at every time. Anderson proved the stronger statement that they are the same process, trajectory by trajectory, when the film is played backward.

**The probability-flow equation.** The diffusion term can instead be absorbed entirely into the drift, again with $\partial_x^2 p = \partial_x [p\, \partial_x \ln p]$:

$$
\frac{\partial p_t}{\partial t} = -\frac{\partial}{\partial x}\Big[ \big( v - D\, \partial_x \ln p_t \big)\, p_t \Big] .
$$

This is a continuity equation with no diffusion at all: the same $p_t$ is produced by particles that move deterministically with the velocity $v - D\, \partial_x \ln p_t = J/p_t$, the mean velocity of the probability fluid. Reversing it gives

$$
\frac{dx}{du} = -v + D\, \partial_x \ln p_t(x) \qquad \longrightarrow \qquad \frac{dx}{du} = x + \partial_x \ln p_t(x),
$$

the **probability-flow ODE**. It contains half of the score term and no noise.

:::

The probability-flow equation deserves a second look, because it closes the circle with the first half of the lecture. Integrated from $t_{\text{end}}$ to 0 it is a deterministic, invertible map from a Gaussian sample to a data sample. It is a normalizing flow, built from infinitely many infinitesimal layers and defined by a vector field instead of by a formula.

:::{admonition} **Example: Gaussian data**
:class: tip

The data are Gaussian with mean zero and standard deviation $s_0 = 0.3$. What are the score and the reverse drift?

**Solution.** A Gaussian stays Gaussian under the Ornstein–Uhlenbeck process, with variance

$$
v_t = s_0^2\, e^{-2t} + 1 - e^{-2t},
$$

which grows from $s_0^2 = 0.09$ to 1. The score is linear, $\partial_x \ln p_t = -x/v_t$, and the reverse-time equation is

$$
\frac{dx}{du} = -\left( \frac{2}{v_t} - 1 \right) x + \sqrt{2}\, \eta(u) .
$$

Since $v_t \le 1$, the bracket is at least 1: the reversed particle sits in a harmonic trap that is always stiffer than the forward one, and stiffens to $2/s_0^2 - 1 = 21$ times the forward stiffness as $t \to 0$. A stiffer trap at the same temperature holds a narrower distribution. The variance of this linear equation obeys $dv/du = -2(2/v_t - 1)\, v + 2 = 2v_t - 2$, which is the forward equation $dv/dt = -2v + 2$ with the sign of time reversed, so the variance retraces its path back to $s_0^2$. The cell below checks this by simulation.

:::

```{code-cell} python
:tags: [hide-input]
def generate(score_table, n, seed, flow_only=False, keep=0):
    '''Run time backward from Gaussian noise at t_end to t_min with a score tabulated on (ts, xg).'''
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(n)
    path = [x[:keep].copy()]
    for k in range(n_steps, 0, -1):
        h = ts[k] - ts[k - 1]
        s = np.interp(x, xg, score_table[k])
        if flow_only:
            x = x + (x + s) * h                                             # probability-flow ODE
        else:
            x = x + (x + 2 * s) * h + np.sqrt(2 * h) * rng.standard_normal(n)   # reverse-time equation, Euler-Maruyama
        path.append(x[:keep].copy())
    return x, np.array(path)

# the worked example: Gaussian data of standard deviation 0.3
s0 = 0.3
gauss_score = np.array([-xg / (s0**2 * np.exp(-2 * t) + 1 - np.exp(-2 * t)) for t in ts])
for name, flow_only in [('reverse-time equation', False), ('probability flow', True)]:
    x_gauss, _ = generate(gauss_score, 50_000, seed=2, flow_only=flow_only)
    print(f'{name:22s}: variance of the generated sample = {x_gauss.var():.4f}'
          f'    exact variance at t_min: {s0**2 * np.exp(-2 * t_min) + 1 - np.exp(-2 * t_min):.4f}')
```

Both equations return the variance of the data, to within the error of the finite time step (between 1 and 2% with the 400 steps used here).

### Generating from noise with the exact score

Now the double well. The exact score is in the table computed above, so we can run the reversed process and see whether noise becomes data.

```{code-cell} python
:tags: [hide-input]
x_sde, path_sde = generate(exact_score, 100_000, seed=1, keep=14)
x_ode, path_ode = generate(exact_score, 100_000, seed=1, flow_only=True, keep=14)

err = np.sqrt(P_R * (1 - P_R) / len(x_sde))
print(f'population of the right well: exact {P_R:.4f}')
print(f'   reverse-time equation {np.mean(x_sde > 0):.4f}    probability flow {np.mean(x_ode > 0):.4f}    (statistical error {err:.4f})')
```

```{code-cell} python
:tags: [hide-input]
# fig: gm_reverse
# Generation with the exact score: trajectories of the reverse-time equation and of the probability flow, and the generated densities
fig, ax = plt.subplots(ncols=3, figsize=(12.5, 3.7), gridspec_kw={'width_ratios': [1.25, 1.25, 1.1]})
for a, path, name in [(ax[0], path_sde, 'Reverse-time equation: with noise'), (ax[1], path_ode, 'Probability flow: no noise')]:
    a.pcolormesh(ts, xg, np.sqrt(p_table.T), cmap='Blues', shading='gouraud', rasterized=True)
    a.plot(ts[::-1], path, lw=0.6, color='crimson', alpha=0.9)
    a.set(xlabel='time $t$', ylabel='$x$', xlim=(3, 0), ylim=(-3.2, 3.2), title=name)
    a.annotate('', (0.4, -2.75), (2.6, -2.75), arrowprops=dict(arrowstyle='->', color='k'))
    a.text(1.5, -2.6, 'generation', ha='center', va='bottom', fontsize=9)
ax[2].fill_between(xq, p_target, color='0.82', lw=0, label='data distribution')
ax[2].hist(x_sde, bins=150, range=(-1.8, 1.8), density=True, histtype='step', color='crimson', lw=1.1, label='with noise')
ax[2].hist(x_ode, bins=150, range=(-1.8, 1.8), density=True, histtype='step', color='k', lw=1.1, label='probability flow')
ax[2].set(xlabel='$x$', ylabel='density', xlim=(-1.8, 1.8), title='Generated against data')
ax[2].legend(fontsize=8.5, loc='upper center')
fig.tight_layout()
plt.show()
```

Both equations turn Gaussian noise into the double-well distribution, populations included, and no generated point ever crossed the barrier at low temperature: the wells separate while the noise level is still high and the "barrier" of the reversed potential is low, and each point is committed to a well before the barrier grows. The two sets of trajectories differ in an instructive way. With noise, paths wander and cross. Without it they are smooth and never cross, because a deterministic flow in one dimension preserves order: the leftmost 76% of the Gaussian becomes the left well. The probability flow has found the same kind of map as the hand-built flow at the top of this page.

## Learning the score from samples

In one dimension we computed the score by quadrature over the data distribution. For molecules that integral is over $3N$ coordinates and is as hard as the partition function. What we have instead is a finite set of samples. The step that made diffusion models practical is that the score can be learned from samples by regression.

### Denoising score matching

Pick a data point $x_0$, a time $t$ and a standard normal number $\varepsilon$, and form the noised point $x_t = \alpha_t x_0 + \sigma_t \varepsilon$. Now ask a model $\varepsilon_\theta(x_t, t)$ to guess, from $x_t$ alone, the noise that was added:

:::{important} **Denoising score matching**

$$
L(\theta) = \Big\langle \big( \varepsilon_\theta(x_t, t) - \varepsilon \big)^2 \Big\rangle_{x_0,\ \varepsilon,\ t}, \qquad \text{and at the minimum} \qquad \partial_x \ln p_t(x) = -\frac{\varepsilon_\theta(x, t)}{\sigma_t}
$$

:::

Why does guessing noise give the score? A least-squares fit converges to the conditional mean of its target, here $\langle \varepsilon \mid x_t = x \rangle$: many different pairs $(x_0, \varepsilon)$ lead to the same $x_t$, and the best guess is their average. On the other side, differentiate $p_t(x) = \int p_0(x_0)\, \mathcal{N}(x;\ \alpha_t x_0, \sigma_t^2)\, dx_0$ under the integral:

$$
\partial_x p_t(x) = \int p_0(x_0)\, \mathcal{N}(x;\ \alpha_t x_0, \sigma_t^2) \left[ -\frac{x - \alpha_t x_0}{\sigma_t^2} \right] dx_0
= -\frac{p_t(x)}{\sigma_t}\, \Big\langle \varepsilon \,\Big|\, x_t = x \Big\rangle ,
$$

because $(x - \alpha_t x_0)/\sigma_t$ is the noise $\varepsilon$ that carried $x_0$ to $x$. Dividing by $p_t$ gives the result. The minimum of the loss is not zero: the noise cannot be recovered exactly from $x_t$, and what remains is the variance of $\varepsilon$ around its conditional mean.

### A model that is linear in fixed features

Any function approximator can play the role of $\varepsilon_\theta$. To keep the regression transparent we use one that is linear in its parameters, so that the minimum of $L$ is found by solving one set of linear equations:

$$
\varepsilon_\theta(x, t) = \sigma_t\, x + \sum_j \theta_j\, \phi_j(x, \sigma_t), \qquad \phi_j = \text{a Gaussian bump in } x \ \times\ \text{a Gaussian bump in } \ln \sigma_t .
$$

The first term is the answer for pure noise, where the score is $-x$. The bumps, on a $59 \times 10$ grid, learn only the departure from it, which is the part of the reverse force that knows about the data.

```{code-cell} python
:tags: [hide-input]
centers_x = np.linspace(-4.4, 4.4, 59)                                       # bump centres in position ...
centers_s = np.linspace(np.log(signal_noise(t_min)[1]), 0.0, 10)             # ... and in ln(sigma)
width_x, width_s = centers_x[1] - centers_x[0], centers_s[1] - centers_s[0]

def features(x, sigma):
    fx = np.exp(-0.5 * ((x[:, None] - centers_x) / width_x)**2)
    fs = np.exp(-0.5 * ((np.log(sigma)[:, None] - centers_s) / width_s)**2)
    return (fx[:, :, None] * fs[:, None, :]).reshape(len(x), -1)

# training set: every data point is noised 20 times, at random times with more weight near the data
data = np.interp(np.random.default_rng(0).random(2000), cdf_target, xq)      # the data: 2000 equilibrium samples

rng = np.random.default_rng(3)
x0 = np.repeat(data, 20)
t_train = t_min + (t_end - t_min) * rng.random(len(x0))**3
eps = rng.standard_normal(len(x0))
alpha, sigma = signal_noise(t_train)
x_t = alpha * x0 + sigma * eps

# least squares: predict the noise, minus the part sigma * x that is known in advance
Phi = features(x_t, sigma)
theta = np.linalg.solve(Phi.T @ Phi + 1e-6 * len(x0) * np.eye(Phi.shape[1]), Phi.T @ (eps - sigma * x_t))

sigmas = signal_noise(ts)[1]
learned_score = np.array([-(features(xg, np.full_like(xg, s)) @ theta + s * xg) / s for s in sigmas])
print(f'{len(data)} data points, {len(x0)} noised copies, {len(theta)} parameters')
print(f'loss at the minimum: {np.mean((Phi @ theta + sigma * x_t - eps)**2):.3f}   (guessing zero would give 1.000)')
```

```{code-cell} python
:tags: [hide-input]
# fig: gm_dsm
# Denoising score matching as a regression, and the learned score against the exact one
fig, ax = plt.subplots(ncols=3, figsize=(12.5, 3.7), gridspec_kw={'width_ratios': [1.15, 1.15, 0.9]})

k_show = np.argmin(np.abs(ts - 0.1))
a_k, s_k = signal_noise(ts[k_show])
near = np.abs(np.log(sigma / s_k)) < 0.08
ax[0].plot(x_t[near], eps[near], '.', ms=2.5, color='0.6', alpha=0.6, label=r'training pairs $(x_t, \varepsilon)$')
ax[0].plot(xg, -s_k * exact_score[k_show], 'k', lw=1.8, label=r'exact $-\sigma_t\, \partial_x \ln p_t$')
ax[0].plot(xg, -s_k * learned_score[k_show], '--', color='crimson', lw=1.6, label=r'fit $\varepsilon_\theta(x, t)$')
ax[0].set(xlabel='noised position $x_t$', ylabel=r'noise $\varepsilon$', xlim=(-2.6, 2.6), ylim=(-3.6, 3.6),
          title=fr'The regression at $t = {ts[k_show]:.2f}$ ($\sigma_t = {s_k:.2f}$)')
ax[0].legend(fontsize=8, loc='upper left')

for t, c in zip([0.02, 0.1, 0.3, 1.0], plt.cm.viridis(np.linspace(0, 0.85, 4))):
    k = np.argmin(np.abs(ts - t))
    populated = p_table[k] > 1e-3
    ax[1].plot(xg[populated], exact_score[k][populated], color=c, lw=2.0, alpha=0.55)
    ax[1].plot(xg[populated], learned_score[k][populated], '--', color=c, lw=1.3, label=f'$t = {t}$')
ax[1].set(xlabel='$x$', ylabel=r'score $\partial_x \ln p_t$', xlim=(-2.6, 2.6), ylim=(-14, 14), title='Learned (dashed) against exact (solid)')
ax[1].legend(fontsize=8.5)

score_err = np.sum(p_table * (learned_score - exact_score)**2, axis=1) * dxg
ax[2].semilogy(ts, sigmas**2 * score_err, 'k', lw=1.5)
ax[2].set(xlabel='time $t$', ylabel=r'$\sigma_t^2\, \langle (s_\theta - s)^2 \rangle_{p_t}$', xlim=(0, 4), title='Error of the predicted noise')
fig.tight_layout()
plt.show()
```

The left panel is the whole method in one picture. The grey cloud is the training set at one noise level: pairs of a noised position and the noise that produced it. No single point reveals the score. The regression line through the cloud does, and it lands on the exact curve that we obtained by quadrature. The learned score follows the exact one wherever there are data (middle panel); the curves are drawn only where $p_t$ is appreciable, and outside that range the model has nothing to learn from.

### Generating with the learned score

```{code-cell} python
:tags: [hide-input]
x_learned, _ = generate(learned_score, 100_000, seed=1)
x_learned_ode, _ = generate(learned_score, 100_000, seed=1, flow_only=True)

def kl_from_target(x, n_bins=80):
    '''Relative entropy of a sample from the data distribution, by histogram, with the bias of a finite sample removed.'''
    counts, edges = np.histogram(x, bins=n_bins, range=(-2, 2))
    f = counts / counts.sum()
    cdf = np.interp(edges, xq, cdf_target)
    q = np.diff(cdf) / (cdf[-1] - cdf[0])
    ok = f > 0
    return np.sum(f[ok] * np.log(f[ok] / q[ok])) - (ok.sum() - 1) / (2 * len(x))

print(f'population of the right well: exact {P_R:.3f}, in the {len(data)} training points {np.mean(data > 0):.3f}')
print('score      equation          P_R     D_KL from the data distribution (nats)')
for name, x in [('exact      with noise', x_sde), ('exact      probability flow', x_ode),
                ('learned    with noise', x_learned), ('learned    probability flow', x_learned_ode)]:
    print(f'{name:28s} {np.mean(x > 0):.3f}   {kl_from_target(x):.4f}')
```

```{code-cell} python
:tags: [hide-input]
# fig: gm_generated
# Samples generated with the learned score against the data distribution, and the population of the right well
fig, ax = plt.subplots(ncols=2, figsize=(11, 3.6), gridspec_kw={'width_ratios': [1.6, 1]})
ax[0].fill_between(xq, p_target, color='0.82', lw=0, label='data distribution')
ax[0].hist(data, bins=60, range=(-1.8, 1.8), density=True, histtype='step', color='steelblue', lw=1.0, label=f'the {len(data)} training points')
ax[0].hist(x_learned, bins=150, range=(-1.8, 1.8), density=True, histtype='step', color='crimson', lw=1.2, label='generated, learned score')
ax[0].set(xlabel='$x$', ylabel='density', xlim=(-1.8, 1.8), title='New samples from a score learned by regression')
ax[0].legend(fontsize=8.5, loc='upper center')

labels = ['training\npoints', 'exact score', 'learned,\nwith noise', 'learned,\nflow']
values = [np.mean(data > 0), np.mean(x_sde > 0), np.mean(x_learned > 0), np.mean(x_learned_ode > 0)]
errors = [np.sqrt(v * (1 - v) / n) for v, n in zip(values, [len(data), len(x_sde), len(x_learned), len(x_learned_ode)])]
ax[1].errorbar(range(4), values, errors, fmt='o', color='k', capsize=4)
ax[1].axhline(P_R, color='crimson', lw=1.2, label='exact $P_R$')
ax[1].set(ylabel='population of the right well', xlim=(-0.5, 3.5), ylim=(0.19, 0.29), title='Does it get the populations?')
ax[1].set_xticks(range(4), labels, fontsize=8.5)
ax[1].legend(fontsize=8.5)
fig.tight_layout()
plt.show()
```

A model with 590 coefficients, fitted by one linear solve to 2000 data points, generates new samples of the double well: sharp peaks in the right places, an empty barrier, and populations within a couple of percentage points. The first two rows of the table are the floor set by the numerics: even with the exact score the relative entropy is not zero, because generation stops at $t_{\min}$, where the data still carry a little noise, and because the time step is finite. The learned score is less accurate than that, and its errors are of two kinds. The model cannot know the populations better than its training set does, and those 2000 points are themselves uncertain by about one percentage point. And the score has errors of its own, which the probability flow tolerates less well than the noisy equation in this example: its relative entropy from the data distribution is a few times larger, plausibly because with no noise nothing corrects a point that has been steered slightly wrong.

### How this toy differs from practice

The logic above is the logic of every diffusion model. The scale is not.

- **The model.** A grid of bumps needs a number of parameters that grows exponentially with dimension, the [curse of dimensionality](../4_ising/01_MC.md) of the Monte Carlo lecture. Real models use deep neural networks (convolutional networks, transformers, or for molecules networks that respect rotations and permutations) with $10^6$ to $10^9$ parameters, trained by stochastic gradient descent on the same loss.
- **The data.** We trained on 2000 numbers. Image models train on $10^8$ to $10^9$ images, structure models on the $\sim 10^5$ experimental structures of the Protein Data Bank and on millions of predicted or simulated ones.
- **The check.** We compared every result with an exact answer. In high dimension there is no quadrature and no exact score, and the quality of the samples has to be judged indirectly.
- **Generalisation.** In one dimension we could also have histogrammed the data. In high dimension the interesting question is why a network trained on a finite set produces *new* samples and not copies of its training set; with the exact score of a finite data set the reversed process returns the training points (Problem 4). The smoothness that the network imposes is what makes the model useful, and it is not fully understood.
- **Conditioning.** Useful models generate $x$ given something else: an image given a caption, a protein structure given a sequence. The score network takes the condition as an extra input.

## The thermodynamic reading

The first paper on diffusion models (Sohl-Dickstein and co-workers, 2015) was titled *Deep unsupervised learning using nonequilibrium thermodynamics*, and the connection is more than a metaphor.

**Noising is relaxation; generation is a driven process.** The forward process is the spontaneous relaxation of an ensemble in a trap, and the free energy it dissipates is the relative entropy plotted above. The reversed process restores that free energy. It can do so because it is not autonomous: its potential $2 w_t - U_{\text{trap}}$ changes in time along a prescribed protocol, like the moving trap of the [fluctuation-theorem lecture](../6_kinetics/06_fluctuation_theorems.md). The information needed to un-mix the data was not destroyed. It was stored in the protocol, which is what the network learns.

**The training loss is a relative entropy between films.** Lecture 6.6 showed that the dissipated work of a driven process is $k_B T$ times the relative entropy between the ensemble of forward trajectories and the ensemble of reversed ones, $\langle W \rangle - \Delta F = k_B T\, D_{\mathrm{KL}}(\mathcal{P}_F \,\|\, \mathcal{P}_R)$. The same quantity controls a diffusion model. Let $\mathcal{P}$ be the ensemble of trajectories of the noising process, and $\mathcal{P}_\theta$ that of the generating process run with a learned score $s_\theta$ from exact Gaussian noise. The two are diffusions with the same noise and drifts that differ by $2D(s_\theta - \partial_x \ln p_t)$, and their relative entropy is

$$
D_{\mathrm{KL}}(p_0 \,\|\, q_\theta) \;\le\; D_{\mathrm{KL}}(\mathcal{P} \,\|\, \mathcal{P}_\theta) = D_{\mathrm{KL}}(p_{t_{\text{end}}} \,\|\, \mathcal{N}) + D \int_0^{t_{\text{end}}} \Big\langle \big( s_\theta(x, t) - \partial_x \ln p_t(x) \big)^2 \Big\rangle_{p_t}\, dt .
$$

The inequality holds because looking only at the endpoints of trajectories can never make two ensembles easier to tell apart. On the right is the score-matching error, integrated over time. So training by denoising minimises a bound on the relative entropy between the data and what the model generates: it makes the generated film as hard as possible to distinguish from the noising film played backward. With a perfect score the two films are the same and nothing is dissipated in the comparison.

```{code-cell} python
:tags: [hide-input]
# both sides for the learned score, between t_min and t_end
bound = kl_t[-1] + np.sum(np.diff(ts) * score_err[1:])
counts, edges = np.histogram(x_learned, bins=60, range=(-1.8, 1.8))
g = counts / counts.sum()
cdf_min = np.interp(edges, xg, np.cumsum(p_table[0]) * dxg)
f = np.diff(cdf_min) / (cdf_min[-1] - cdf_min[0])
ok = (f > 1e-6) & (g > 0)
print(f'relative entropy of the data (noised to t_min) from the generated sample: {np.sum(f[ok] * np.log(f[ok] / g[ok])):.4f} nats')
print(f'bound from the integrated error of the score:                              {bound:.4f} nats')
```

The inequality holds with room to spare, as it should: a bound on whole trajectories is not tight for their endpoints.

**Annealed importance sampling is the Jarzynski equality.** A Boltzmann generator jumps from the Gaussian to the target in one step and corrects with a weight $e^{-\beta W}$. One can instead go in many small steps through intermediate distributions, letting the sample relax by a few Monte Carlo moves after each one, and accumulate the work of every switch exactly as in the discrete protocol of lecture 6.6. The average of $e^{-\beta W}$ over such runs is $Z_{\text{target}}/Z_{\text{reference}}$. Statisticians call this annealed importance sampling (Neal, 2001), and it is the Jarzynski equality, found independently at about the same time. Slower protocols dissipate less and give weights of lower variance, for the same reason as in the trap experiments. Current research combines the two ideas: flows and diffusions as the transport between distributions, and non-equilibrium work weights to make the result exact.

## Run it live

The widget is a diffusion model in two dimensions with the exact score, which is known because the data distribution is a mixture of Gaussians. Press **noise** to run the forward process on fresh data: watch the colours, which record where each point started, mix until nothing is left of them. Press **generate** to draw fresh Gaussian noise and run time backward. The middle panel shows the score field at the current time. At late times it points at the origin; as $t \to 0$ it develops the structure of the data. Switch to **probability flow** to generate from the same starting noise without any noise along the way, and use the slider to scrub through the last run.

```{anywidget} ../widgets/diffusion_model.mjs
{"data": "clusters"}
```

## Molecules: what works and what to check

Generative models are now part of molecular science, and the two halves of this lecture correspond to two different uses.

- **Structure prediction and design.** AlphaFold 3 (2024) generates the atomic coordinates of a biomolecular complex with a diffusion model conditioned on the sequences, and RFdiffusion (2023) designs new protein backbones by diffusion. These models are trained by example, on experimental structures. What they generate are plausible structures. Nothing in their training refers to a temperature or an energy function, so the spread of their samples is not a Boltzmann ensemble.
- **Sampling equilibrium ensembles.** Boltzmann generators (2019) and the methods that followed them aim at the Boltzmann distribution of a given energy function: flows and, more recently, continuous flows and diffusion models trained on simulation data, by energy, or both, with reweighting where the model density is available. A related line of work trains large models on molecular dynamics data to emulate the ensembles of many proteins at once. This is an active research field, and for systems beyond small peptides the reweighted effective sample sizes are still low.

The caveat that separates the two is the one from the double well. **Samples from a learned model are Boltzmann-distributed only if something made them so**: equilibrium training data, an energy-based training term, or importance weights computed from a known model density and the energy. When you read or use such a model, ask the questions of this lecture.

- Was it trained on equilibrium samples, and of which force field and temperature? The model inherits every error of its data, including states the simulations never reached.
- Can its density be evaluated, so that samples can be reweighted with $e^{-\beta U}/q$? What is the effective sample size?
- Are the populations of known states right, or only their locations? The collapsed generators above put every sample in a real minimum and were still wrong.
- Does it find states that were absent from its training set? A model trained by example alone has no reason to.

## The course in one page

This lecture used something from every module, which is a fair summary of the course.

| Module | Idea | Where it appeared today |
|:---|:---|:---|
| [1. Probability](../1_stats/Random_Variables.md) | change of variables; the Gaussian as the limit of many small kicks | the density of a flow; noise as the universal starting point |
| [1. Entropy](../1_stats/Entropy.md) | relative entropy and its asymmetry | training by energy against training by example |
| [2. Thermodynamics](../2_thermo/02_FreeEnergies.md) | free energy is minimised at equilibrium | the training objective $F[q]$ |
| [3. Ensembles](../3_ensembles/nve.md) | $p = e^{-\beta U}/Z$; $Z$ is the hard part | the target; the score never needs $Z$; $\langle w \rangle$ gives it |
| [4. Monte Carlo](../4_ising/01_MC.md) | importance sampling; the curse of dimensionality | reweighting a generator; why bumps on a grid do not scale |
| [4. Mean field](../4_ising/03_MF.md) | a tractable trial distribution | a flow is a far more flexible one |
| [5. Fluids](../5_fluids/02_liquids.md) | potential of mean force | the score is its force |
| [6.1 Langevin](../6_kinetics/01_langevin.md), [6.2 Fokker-Planck](../6_kinetics/02_fokker_planck.md) | Ornstein–Uhlenbeck process; probability current; $F[p]$ decreases | the forward process; the reverse-time equation |
| [6.4 Rates](../6_kinetics/04_rates.md) | crossing a barrier costs $e^{\beta \Delta U}$ | why we want generators; why energy training collapses |
| [6.6 Fluctuation theorems](../6_kinetics/06_fluctuation_theorems.md) | $\langle e^{-\beta W} \rangle = e^{-\beta \Delta F}$; dissipation is a relative entropy of paths | importance weights; the training loss of a diffusion model |
| [7.1 Inference](01_bayes_maxent.md) | fitting a model is maximising a likelihood | training by example |
| [7.3 Energy-based models](03_boltzmann_machines.md) | learn an energy, sample it by Monte Carlo | learn the force instead, and no sampling is needed to train |
| [7.5 Variational methods](05_variational.md) | $F[q] \ge F$ | training by energy |

## Takeaways

- **Sampling and generative modelling are the same problem.** Statistical mechanics has the energy and wants samples; machine learning has samples and wants the distribution. A generative model is a map from Gaussian noise to the target.
- **A normalizing flow** is an invertible map with the exact density $q(x) = \mathcal{N}(z)/|\det \partial g/\partial z|$. A **Boltzmann generator** trains it by energy, minimising the variational free energy $\langle \beta U - \ln g' \rangle$, or by example, maximising likelihood.
- **Energy training collapses onto one state** when barriers are high, for the reason that dynamics is slow. The excess free energy of a collapsed generator is $-k_B T \ln P_{\text{state}}$.
- **Importance weights** $w = e^{-\beta U}/q$ make an imperfect generator exact and give $Z$, at the cost of a reduced effective sample size. They cannot repair a missing state.
- **A diffusion model** noises data with the Ornstein–Uhlenbeck process and generates by running time backward: $dx/du = x + 2\, \partial_x \ln p_t + \sqrt{2}\, \eta$. The only unknown is the **score**, the mean force of the noised data, which needs no partition function.
- **The score is learned by regression**: predict the noise that was added. The loss bounds the relative entropy between data and model, and it is a relative entropy between forward and reversed films, as in the fluctuation theorems.
- **For molecules**, generated samples are Boltzmann-distributed only after reweighting or when the training data were. Check populations, not only structures.

## Problems

1. **Reversing a Gaussian.** The data are Gaussian with mean $\mu_0$ and variance $s_0^2$, and the forward process is $\dot{x} = -x + \sqrt{2}\, \eta$.
   (a) Find the mean $m_t$ and variance $v_t$ of $p_t$, and the score.
   (b) Write the reverse-time equation and derive the equations for the mean and the variance of the reversed process in the clock $u = t_{\text{end}} - t$. Show that both are the forward equations with the sign of time reversed.
   (c) Solve the probability-flow ODE exactly and show that it is the linear map $x_0 = \mu_0 + s_0\, (x_t - m_t)/\sqrt{v_t}$. Explain why this is a normalizing flow, and compute its Jacobian and the density it gives to $x_0$.
   (d) For $s_0 = 1$ and $\mu_0 = 0$ the data are already the equilibrium distribution of the trap. Show that the reverse-time equation is then identical to the forward equation, and that the probability flow does not move at all. Which property of equilibrium does each statement express?

2. **A one-parameter Boltzmann generator.** Use the affine flow $x = \mu + s\, z$ for a particle in the harmonic well $U = \tfrac{1}{2} \kappa (x - x^*)^2$.
   (a) Evaluate the variational free energy $\beta F[q]$ of the flow in closed form and minimise it over $\mu$ and $s$. Show that the minimum is the exact free energy $-k_B T \ln \sqrt{2\pi k_B T/\kappa}$.
   (b) Away from the minimum, show that $F[q] - F$ equals $k_B T$ times the relative entropy between two Gaussians, using the closed form on the [entropy page](../1_stats/Entropy.md).
   (c) Compute the importance weight $w(z)$ for a flow with the right $\mu$ and a width $s$ that is too small by a factor $\lambda < 1$. For a large sample $N_{\text{eff}}/N = \langle w \rangle_q^2 / \langle w^2 \rangle_q$. Show that this equals $\sqrt{2\lambda^2 - 1}\,/\lambda^2$ for one degree of freedom when $\lambda > 1/\sqrt{2}$, and therefore its $d$-th power for $d$ independent ones. How many independent degrees of freedom can a generator with $\lambda = 0.9$ handle before fewer than 1% of its samples count? What happens to $\langle w^2 \rangle_q$ when $\lambda \le 1/\sqrt{2}$, and why is a generator that is too narrow more dangerous than one that is too broad?

3. **Mode collapse, measured.** Reproduce the flow of this page and train it by energy for the symmetric double well $U = (x^2 - 1)^2$ at $k_B T = 0.08, 0.1, 0.15, 0.2, 0.3$, starting once from a narrow Gaussian in the right well and once from a broad Gaussian centred on the barrier. Before using the results, verify the calculation against three exact statements from this page: (i) the density of the trained flow integrates to 1; (ii) whenever all samples end in one well, $F[q] - F = k_B T \ln 2$ to three digits; (iii) the reweighted estimate of $\ln Z$ agrees with quadrature whenever both wells are populated, and is low by exactly $\ln 2$ when one is not. Then answer: below which barrier height does energy training find both wells from each start? Does adding more $\tanh$ steps change the answer? Propose one change to the training procedure that helps, and test it.

4. **The score of a finite data set.** Let the data consist of just two points, $x_0 = \pm a$, with equal weight.
   (a) Show that $p_t$ is a mixture of two Gaussians and that the score is $\partial_x \ln p_t(x) = \big[ -x + \alpha_t a \tanh(\alpha_t a\, x/\sigma_t^2) \big]/\sigma_t^2$.
   (b) Show that as $t \to 0$ the reversed process ends exactly at $+a$ or $-a$: with the exact score of a finite data set, a diffusion model returns its training points.
   (c) Train the bump model of this page on these two points with $a = 1$ and generate 50 000 samples. Verify the learned score against the formula of part (a) at $t = 0.05, 0.3, 1$. Are the generated samples exactly $\pm 1$? Measure their spread, and explain what limited capacity does to memorisation.
   (d) Estimate the time $t^*$ at which $p_t$ changes from one peak to two, by finding where the curvature of $\ln p_t$ at $x = 0$ changes sign. What is decided about a sample before $t^*$ and what after?

5. **Annealed importance sampling and the Jarzynski equality.** Define the intermediate distributions $p_\lambda(x) \propto \mathcal{N}(x)^{1 - \lambda}\, e^{-\lambda \beta U(x)}$ between the standard normal ($\lambda = 0$) and the double well of this page ($\lambda = 1$). Implement annealed importance sampling: start from Gaussian samples, raise $\lambda$ in $n$ equal steps, accumulate the work $\beta W = \sum_k (\lambda_{k+1} - \lambda_k) \big[ \beta U(x_k) + \ln \mathcal{N}(x_k) \big]$, and apply a few Metropolis moves that leave $p_{\lambda}$ invariant after each step.
   (a) Verify that $-\ln \langle e^{-\beta W} \rangle$ equals $-\ln Z$ from quadrature for $n = 1, 10, 100, 1000$ (the normalised $\mathcal{N}$ has partition function 1), and that $\langle \beta W \rangle$ is always larger, as the second law requires.
   (b) The case $n = 1$ is free-energy perturbation from the Gaussian. What is its effective sample size, and how does $N_{\text{eff}}$ grow with $n$?
   (c) Check the populations of the two wells in the weighted sample against $P_R$. At $10\, k_B T$ the Metropolis moves cannot cross the barrier at $\lambda = 1$. Why does the method work anyway, and for which protocols would it fail?
   (d) Which quantity in the [fluctuation-theorem lecture](../6_kinetics/06_fluctuation_theorems.md) plays the role of the number of steps $n$?

## References

- F. Noé, S. Olsson, J. Köhler and H. Wu, *Boltzmann generators: sampling equilibrium states of many-body systems with deep learning*, Science **365**, eaaw1147 (2019).
- D. J. Rezende and S. Mohamed, *Variational inference with normalizing flows*, Proceedings of the 32nd International Conference on Machine Learning (2015).
- J. Sohl-Dickstein, E. Weiss, N. Maheswaranathan and S. Ganguli, *Deep unsupervised learning using nonequilibrium thermodynamics*, Proceedings of the 32nd International Conference on Machine Learning (2015).
- J. Ho, A. Jain and P. Abbeel, *Denoising diffusion probabilistic models*, Advances in Neural Information Processing Systems **33** (2020).
- Y. Song, J. Sohl-Dickstein, D. P. Kingma, A. Kumar, S. Ermon and B. Poole, *Score-based generative modeling through stochastic differential equations*, International Conference on Learning Representations (2021).
- B. D. O. Anderson, *Reverse-time diffusion equation models*, Stochastic Processes and their Applications **12**, 313 (1982).
- P. Vincent, *A connection between score matching and denoising autoencoders*, Neural Computation **23**, 1661 (2011).
- R. M. Neal, *Annealed importance sampling*, Statistics and Computing **11**, 125 (2001).
- C. Jarzynski, *Targeted free energy perturbation*, Physical Review E **65**, 046122 (2002).
