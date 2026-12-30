---
kernelspec:
  name: python3
  display_name: Python 3
---

# Boltzmann Machines: Learning the Couplings from Data

[Slides for this lecture](https://dpotoyan.github.io/Statmech4ChemBio/slides/7_inference/03_boltzmann_machines.html)

:::{admonition} **What you will learn**

- **Boltzmann machines**: learning the couplings of an Ising model by maximum likelihood, where the gradient is a data average minus a model average, and why the model average makes learning hard.
- **Restricted Boltzmann machines**: hidden units generate higher-order interactions, and the bipartite structure makes sampling and **contrastive divergence** cheap.
- Where these models are used in chemistry and biology, most directly in the prediction of residue contacts from protein sequences.

:::

```{code-cell} python
:tags: [hide-input]
import itertools
import numpy as np
import matplotlib.pyplot as plt
from numba import njit
from scipy.special import erfc, expit, logsumexp
from scipy.optimize import brentq

rng = np.random.default_rng(1)
```


## Boltzmann machines: learning the couplings from data

[Lecture 7.2](02_hopfield.md) turned the Ising model around: the configurations are given and the couplings are wanted. The model has a coupling for every pair of spins and a field for every spin,

$$
E(\mathbf{s}) = -\frac{1}{2} \sum_{i \neq j} J_{ij}\, s_i s_j - \sum_i h_i s_i ,
\qquad
p(\mathbf{s}) = \frac{e^{-\beta E(\mathbf{s})}}{Z},
\qquad s_i = \pm 1 .
$$

A Hopfield network writes its couplings down with the Hebb rule.
That rule is a guess, and it is tuned to one task. A Boltzmann machine asks a more general question: given a set of configurations $\mathbf{s}^{(1)}, \dots, \mathbf{s}^{(M)}$, which couplings and fields make the Ising distribution most likely to have produced them? From here on the temperature is absorbed into the parameters, $\beta = 1$, since only the products $\beta J_{ij}$ and $\beta h_i$ enter $p(\mathbf{s})$.

### Maximum likelihood is moment matching

The log-likelihood per data point is

$$
\mathcal{L}(J, h) = \frac{1}{M} \sum_{a = 1}^{M} \ln p\big(\mathbf{s}^{(a)}\big)
= \sum_{i < j} J_{ij}\, \langle s_i s_j \rangle_{\rm data} + \sum_i h_i\, \langle s_i \rangle_{\rm data} - \ln Z(J, h) .
$$

The data enter only through their means and pair correlations. The derivative of $\ln Z$ with respect to a coupling is the average of the quantity it multiplies, the identity used throughout the course to get averages from partition functions. So

$$
\frac{\partial \mathcal{L}}{\partial J_{ij}} = \langle s_i s_j \rangle_{\rm data} - \langle s_i s_j \rangle_{\rm model},
\qquad
\frac{\partial \mathcal{L}}{\partial h_i} = \langle s_i \rangle_{\rm data} - \langle s_i \rangle_{\rm model} .
$$

This is the general result for exponential families derived in the [lecture on Bayesian inference and maximum entropy](01_bayes_maxent.md): the likelihood is maximal when the model reproduces the measured averages. It can be read in both directions. The Ising model with these parameters is the maximum-entropy distribution that has the means and pair correlations of the data, and nothing else.

Gradient ascent on $\mathcal{L}$ is the **Boltzmann machine learning rule**:

$$
\Delta J_{ij} = \eta \left( \langle s_i s_j \rangle_{\rm data} - \langle s_i s_j \rangle_{\rm model} \right) .
$$

- The first term is Hebbian: strengthen the coupling between spins that agree in the data.
- The second term weakens the coupling between spins that agree in the model's own samples. It removes what the model already produces by itself, including the spurious minima that pure Hebbian learning leaves behind.
- The second derivative of $\mathcal{L}$ is minus the covariance matrix of the quantities $s_i s_j$ and $s_i$ in the model, so $\mathcal{L}$ is concave. There are no local maxima, and gradient ascent finds the answer.

The difficulty lies elsewhere. The model average requires either the partition function, a sum over $2^N$ configurations, or a Monte Carlo simulation run to equilibrium, and it is needed again after every change of the parameters. Learning an energy-based model means solving the forward problem of statistical mechanics thousands of times. Every practical method for these models is a way to cut this cost.

### The inverse Ising problem, solved exactly

With $N = 10$ spins there are only 1024 configurations, the model average can be computed exactly, and learning can be watched without any approximation. The true model is a ring of ten spins with $J = 0.6$ between neighbors, two additional bonds across the ring ($J_{0,5} = -0.8$ and $J_{2,7} = 0.5$) and a small field $h = 0.1$ on every spin. We draw $M$ configurations from it and learn the 45 couplings and 10 fields back.

```{code-cell} python
:tags: [hide-input]
N = 10
states = np.array(list(itertools.product([-1.0, 1.0], repeat=N)))        # all 2^N configurations
iu = np.triu_indices(N, 1)
pairs = states[:, iu[0]] * states[:, iu[1]]                                # s_i s_j for the 45 pairs

def boltzmann(Jv, h):
    '''Exact probabilities of all configurations for couplings Jv (45 pairs) and fields h.'''
    logp = pairs @ Jv + states @ h
    return np.exp(logp - logsumexp(logp))

def learn(c_data, m_data, n_steps=3000, eta=0.2):
    '''Boltzmann machine learning with exact model averages.'''
    Jv, h = np.zeros(pairs.shape[1]), np.zeros(N)
    for step in range(n_steps):
        p = boltzmann(Jv, h)
        Jv += eta * (c_data - p @ pairs)                   # data average minus model average
        h += eta * (m_data - p @ states)
    return Jv, h

J_true = np.zeros((N, N))
for i in range(N):
    J_true[i, (i + 1) % N] = J_true[(i + 1) % N, i] = 0.6
J_true[0, 5] = J_true[5, 0] = -0.8
J_true[2, 7] = J_true[7, 2] = 0.5
Jv_true, h_true = J_true[iu], np.full(N, 0.1)
p_true = boltzmann(Jv_true, h_true)

rng_ising = np.random.default_rng(3)
learned = {}
for M in (300, 10_000):
    sample = rng_ising.choice(len(states), size=M, p=p_true)
    learned[M] = learn(pairs[sample].mean(0), states[sample].mean(0))[0]
    print(f'M = {M:6d} samples: rms error of the learned couplings = {np.sqrt(np.mean((learned[M] - Jv_true)**2)):.3f}')
```

How accurate should the answer be? Near its maximum the log-likelihood is a paraboloid whose curvature is the covariance matrix $F$ of the quantities $s_i s_j$ and $s_i$ in the model (the **Fisher information**). The statistical error of the learned parameters is therefore Gaussian with covariance $F^{-1}/M$ for large $M$, which can be computed exactly here and compared with repeated experiments.

```{code-cell} python
:tags: [hide-input]
phi = np.hstack([pairs, states])                               # the 55 quantities whose averages are matched
mean_phi = p_true @ phi
fisher = (phi * p_true[:, None]).T @ phi - np.outer(mean_phi, mean_phi)
rms_predicted = np.sqrt(np.mean(np.diag(np.linalg.inv(fisher))[:45]))    # times 1 / sqrt(M)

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

# connected correlations of the true model, for comparison with its couplings
m_true = p_true @ states
corr_true = p_true @ pairs - m_true[iu[0]] * m_true[iu[1]]
print(f'largest correlation between two spins that are not coupled: {np.abs(corr_true[Jv_true == 0]).max():.2f}')
```

```{code-cell} python
:tags: [hide-input]
# fig: eb_inverse
# Inverse Ising problem for 10 spins: correlations are dense, the learned couplings recover the sparse true ones
def as_matrix(v):
    A = np.zeros((N, N))
    A[iu] = v
    return A + A.T

fig, ax = plt.subplots(1, 4, figsize=(13.5, 3.4), gridspec_kw=dict(width_ratios=[1, 1, 1, 1.3]), layout='constrained')
kw = dict(cmap='RdBu_r', vmin=-0.9, vmax=0.9)
for a, (mat, title) in zip(ax[:3], [(as_matrix(Jv_true), 'true couplings $J_{ij}$'),
                                    (as_matrix(corr_true), 'correlations $\\langle s_i s_j \\rangle_c$'),
                                    (as_matrix(learned[10_000]), 'learned $J_{ij}$, $M = 10^4$')]):
    im = a.imshow(mat, **kw)
    a.set_title(title, fontsize=11)
    a.set_xticks(range(0, N, 3)); a.set_yticks(range(0, N, 3))
    a.set_xlabel('spin $j$')
ax[0].set_ylabel('spin $i$')
fig.colorbar(im, ax=ax[:3], shrink=0.8, pad=0.02)

ax[3].loglog(sample_sizes, rms_predicted / np.sqrt(sample_sizes), 'k-', lw=1.8, label=r'Fisher information: $\propto 1/\sqrt{M}$')
ax[3].loglog(sample_sizes, rms_measured, 'o', color='steelblue', ms=7, label='learned from $M$ samples')
ax[3].set(xlabel='number of samples $M$', ylabel='rms error of $J_{ij}$', title='accuracy of the learned couplings')
ax[3].legend(fontsize=9)
ax[3].grid(True, which='both', ls=':', alpha=0.5)
plt.show()
```

Three things are worth reading off.

- **The couplings come back**, including the two long bonds and the sign of the antiferromagnetic one, and the pairs that are not coupled get values near zero.
- **Correlations are not couplings.** The middle panel is dense: spins two or three sites apart on the ring are correlated because their neighbors carry the correlation along, and the largest correlation between two uncoupled spins is 0.27. Reading interactions from the correlation matrix would invent bonds that do not exist. Learning the model separates direct from indirect effects.
- **The error falls as $1/\sqrt{M}$**, with the prefactor that the Fisher information predicts. The same matrix that gives the fluctuations and response functions of the model gives the error bars of its parameters: directions in which the model's averages respond weakly to a parameter are directions in which the data constrain that parameter poorly. At $M = 100$ the points lie above the line, because the Gaussian approximation is not yet accurate.

## Hidden units: the restricted Boltzmann machine

A model with pairwise couplings can match means and pair correlations and nothing more. Bars and stripes, the data set used below, shows the limit: every pixel is on half of the time and the structure is in the joint state of whole rows and columns. Adding three-body and four-body couplings by hand is hopeless, since their number grows as $N^3$ and $N^4$.

The alternative is to add spins that are not part of the data. A **restricted Boltzmann machine** (RBM) has visible units $v_i = \pm 1$, which represent the data, and hidden units $h_\mu = \pm 1$, coupled only across the two layers:

$$
E(\mathbf{v}, \mathbf{h}) = -\sum_i a_i v_i - \sum_\mu b_\mu h_\mu - \sum_{i, \mu} v_i\, W_{i\mu}\, h_\mu .
$$

It is an Ising model on a bipartite graph. What we care about is the distribution of the visible units alone, obtained by summing over the hidden ones. Each hidden unit sees a field $x_\mu = b_\mu + \sum_i W_{i\mu} v_i$ and contributes a factor $e^{x_\mu} + e^{-x_\mu}$:

$$
p(\mathbf{v}) = \frac{1}{Z} \sum_{\mathbf{h}} e^{-E(\mathbf{v}, \mathbf{h})}
= \frac{1}{Z} \exp\!\Big[ \sum_i a_i v_i + \sum_\mu \ln 2 \cosh\Big( b_\mu + \sum_i W_{i\mu} v_i \Big) \Big] .
$$

The exponent is minus an **effective energy** of the visible units, the same construction as the potential of mean force of the [lecture on fluids](../5_fluids/02_liquids.md): degrees of freedom that are integrated out leave an effective interaction among those that remain. Expanding $\ln \cosh x = \tfrac{1}{2} x^2 - \tfrac{1}{12} x^4 + \dots$ for $b_\mu = 0$ shows what kind:

$$
E_{\rm eff}(\mathbf{v}) = -\sum_i a_i v_i - \frac{1}{2} \sum_{i, j} \Big( \sum_\mu W_{i\mu} W_{j\mu} \Big) v_i v_j + \frac{1}{12} \sum_\mu \Big( \sum_i W_{i\mu} v_i \Big)^4 - \dots
$$

- At second order the visible units are coupled by $J_{ij} = \sum_\mu W_{i\mu} W_{j\mu}$. This is the Hebb rule: a Hopfield network is what remains of an RBM whose hidden units are integrated out, with the weights of each hidden unit playing the role of a stored pattern.
- The higher orders are interactions among four, six and more visible units, all generated by pair couplings to the hidden layer. A hidden unit is a **feature**: it responds to a pattern across many visible units, and it couples all of them to each other.

### Sampling in blocks, and contrastive divergence

The bipartite structure pays off in sampling. With the visible units fixed, the hidden units do not interact with each other, so each is an independent two-state system in its field $x_\mu$, and the same holds with the roles exchanged:

$$
P(h_\mu = +1 \mid \mathbf{v}) = \frac{1}{1 + e^{-2 (b_\mu + \sum_i W_{i\mu} v_i)}},
\qquad
P(v_i = +1 \mid \mathbf{h}) = \frac{1}{1 + e^{-2 (a_i + \sum_\mu W_{i\mu} h_\mu)}} .
$$

A whole layer can be redrawn in one step, exactly, from its conditional distribution. Alternating between the layers is a Markov chain with $p(\mathbf{v}, \mathbf{h})$ as its stationary distribution (**block Gibbs sampling**), the heat-bath rule applied to half of the spins at once.

The learning rule has the same form as before,

$$
\Delta W_{i\mu} = \eta \left( \langle v_i h_\mu \rangle_{\rm data} - \langle v_i h_\mu \rangle_{\rm model} \right) ,
$$

where in the first average $\mathbf{v}$ is a data point and $h_\mu$ is drawn from $P(h_\mu \mid \mathbf{v})$, which costs nothing. The model average still needs equilibrium samples. **Contrastive divergence** (CD-$k$), introduced by Hinton in 2002, replaces them with the result of only $k$ block Gibbs steps started from the data. The chain does not reach equilibrium; it moves a little way from the data toward what the model prefers, and that displacement is used as the direction of the update. It is an approximation, and how good it is can be measured here.

```{code-cell} python
:tags: [hide-input]
def bars_and_stripes(L=4):
    '''All L x L images made of full columns (bars) or full rows (stripes), as rows of +-1.'''
    images = set()
    for bits in itertools.product([-1.0, 1.0], repeat=L):
        b = np.array(bits)
        images.add(tuple(np.tile(b, (L, 1)).ravel()))               # bars
        images.add(tuple(np.tile(b[:, None], (1, L)).ravel()))      # stripes
    return np.array(sorted(images))

data = bars_and_stripes(4)                                            # 30 images of 16 pixels
n_v, n_h = 16, 8
all_v = np.array(list(itertools.product([-1.0, 1.0], repeat=n_v)))  # all 65536 visible configurations
is_data = np.isin(all_v @ 2.0**np.arange(n_v), data @ 2.0**np.arange(n_v))

def log_p_unnormalized(v, a, b, W):
    '''ln of sum_h exp(-E(v, h)): minus the effective energy of the visible units.'''
    x = b + v @ W
    return v @ a + np.logaddexp(x, -x).sum(axis=1)

def exact_summary(a, b, W):
    '''Exact log-likelihood per image, probability of all v, and the total probability of the 30 valid images.'''
    f = log_p_unnormalized(all_v, a, b, W)
    lnZ = logsumexp(f)
    return log_p_unnormalized(data, a, b, W).mean() - lnZ, np.exp(f - lnZ), np.exp(logsumexp(f[is_data]) - lnZ)

def gibbs_step(v, a, b, W, rng):
    '''One block Gibbs step: redraw all hidden units given v, then all visible units given h.'''
    h = np.where(rng.random((len(v), len(b))) < expit(2 * (b + v @ W)), 1.0, -1.0)
    return np.where(rng.random(v.shape) < expit(2 * (a + h @ W.T)), 1.0, -1.0)

def train_rbm(k, n_epochs, eta, seed=0, every=50):
    '''Train an RBM on the bars-and-stripes images. k > 0: contrastive divergence with k Gibbs steps.
    k = 0: the exact gradient, with the model average computed by enumeration.'''
    rng = np.random.default_rng(seed)
    a, b, W = np.zeros(n_v), np.zeros(n_h), 0.05 * rng.standard_normal((n_v, n_h))
    history = []
    for epoch in range(n_epochs + 1):
        if epoch % every == 0:
            history.append((epoch, exact_summary(a, b, W)[0]))
        h_data = np.tanh(b + data @ W)                               # <h | v> for every data image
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

rbm = {'CD-1': train_rbm(1, 3000, 0.05), 'CD-10': train_rbm(10, 3000, 0.05), 'exact gradient': train_rbm(0, 600, 0.1, every=20)}
print(f'best possible log-likelihood per image: {-np.log(30):.2f}')
for name, (params, history) in rbm.items():
    ll, p_v, mass = exact_summary(*params)
    print(f'{name:15s}: log-likelihood {ll:6.2f},  probability on the 30 valid images {mass:.2f},  '
          f'least likely valid image {30 * p_v[is_data].min():.3f} x 1/30')
```

The data are the 30 bars-and-stripes images of $4 \times 4$ pixels. A model that learned them perfectly would give each a probability of $1/30$ and a log-likelihood of $-\ln 30 = -3.40$ per image. Because 16 visible units have only 65 536 configurations, the partition function, and with it the exact log-likelihood, can be computed at any moment of the training. For a model of realistic size this number is not available, which is one reason why training such models is delicate.

```{code-cell} python
:tags: [hide-input]
# fig: eb_rbm_training
# Exact log-likelihood of an RBM during training with CD-1, CD-10 and the exact gradient, and the learned features
fig = plt.figure(figsize=(12.5, 4.0))
gs = fig.add_gridspec(2, 6, width_ratios=[4.2, 0.5, 1, 1, 1, 1])
a0 = fig.add_subplot(gs[:, 0])
for name, col in [('CD-1', 'darkorange'), ('CD-10', 'steelblue'), ('exact gradient', 'k')]:
    hist = rbm[name][1]
    a0.semilogx(hist[1:, 0], hist[1:, 1], '-', color=col, lw=1.9, label=name)
a0.axhline(-np.log(30), color='crimson', ls='--', lw=1.2)
a0.text(22, -np.log(30) + 0.12, r'best possible: $-\ln 30$', color='crimson', fontsize=10)
a0.set(xlabel='training step', ylabel='exact log-likelihood per image', ylim=(-8, -3), xlim=(20, 3000),
       title='learning bars and stripes, 8 hidden units')
a0.legend(fontsize=9, loc='lower center')
a0.grid(True, which='both', ls=':', alpha=0.5)

W_show = rbm['CD-10'][0][2]
wmax = np.abs(W_show).max()
for mu in range(n_h):
    a = fig.add_subplot(gs[mu // 4, 2 + mu % 4])
    a.imshow(W_show[:, mu].reshape(4, 4), cmap='RdBu_r', vmin=-wmax, vmax=wmax)
    a.set_xticks([]); a.set_yticks([])
    a.set_title(rf'$W_{{i\mu}}$, $\mu = {mu + 1}$', fontsize=9)
fig.tight_layout()
plt.show()
```

- **The exact gradient** (600 steps, with twice the step size of the other two) climbs steadily toward the bound. It is affordable only because the system is tiny.
- **CD-10** stays close to it at a small fraction of the cost per step.
- **CD-1** learns at first, and then its log-likelihood falls while training continues. A single Gibbs step stays close to the data, so the model is corrected near the data and left unchecked elsewhere. It ends up with 95% of its probability on valid images, as CD-10 does, but distributed very unequally among them: the least likely valid image has almost no probability at all. Samples from this model look fine, and only the exact likelihood exposes the failure.
- **The weights** of the hidden units, on the right, are largest along single rows and columns. Each hidden unit has learned a feature of the images, and none of them was told what a bar or a stripe is.

A trained model can generate. Start block Gibbs chains from random noise, run them, and look at what they produce.

```{code-cell} python
:tags: [hide-input]
a, b, W = rbm['CD-10'][0]
rng_gen = np.random.default_rng(11)
v = rng_gen.choice([-1.0, 1.0], size=(2000, n_v))                   # 2000 chains started from noise
for step in range(3000):
    v = gibbs_step(v, a, b, W, rng_gen)

codes = data @ 2.0**np.arange(n_v)
valid = np.isin(v @ 2.0**np.arange(n_v), codes)
print(f'valid bars-and-stripes images among the generated samples: {valid.mean():.3f}')
print(f'exact probability of the valid images in the model:        {exact_summary(a, b, W)[2]:.3f}')
print(f'the same for uniformly random pixels:                      {30 / 2**16:.4f}')
```

```{code-cell} python
:tags: [hide-input]
# fig: eb_rbm_samples
# Training images (top) and images generated by block Gibbs sampling from the trained RBM (bottom)
fig, ax = plt.subplots(2, 12, figsize=(12, 2.6))
show = np.random.default_rng(2).choice(len(data), 12, replace=False)
for k in range(12):
    ax[0, k].imshow(data[show[k]].reshape(4, 4), cmap='Greys', vmin=-1, vmax=1)
    ax[1, k].imshow(v[k].reshape(4, 4), cmap='Greys', vmin=-1, vmax=1)
    for a_ in ax[:, k]:
        a_.set_xticks([]); a_.set_yticks([])
    for side in ax[1, k].spines.values():
        side.set_color('seagreen' if valid[k] else 'crimson')
        side.set_linewidth(2.5)
ax[0, 0].set_ylabel('data', fontsize=10)
ax[1, 0].set_ylabel('generated', fontsize=10)
fig.suptitle('generated images: green frame = a valid bars-and-stripes image, red frame = not', fontsize=10)
fig.tight_layout()
plt.show()
```

The fraction of valid images among the samples agrees with the exact probability of the valid images in the model to within the sampling error of 2000 chains, which checks the sampler against enumeration. A uniformly random image is valid less than once in two thousand tries.

## What these models are used for

- **The 2024 Nobel Prize in Physics** was awarded to John Hopfield and Geoffrey Hinton for the work described in this lecture, the associative memory of 1982 and the Boltzmann machine of 1985. Both came directly out of the statistical mechanics of spin systems.
- **Protein sequences.** The members of a protein family are thousands of sequences that fold into the same structure. Two residues in contact must stay compatible, so a mutation at one position is often compensated at the other, and the columns of the sequence alignment are correlated. But correlations are not contacts, for the reason seen in the ring of ten spins. **Direct coupling analysis** solves the inverse problem for a Potts model, the generalization of the Ising model in which each position takes one of 21 states (20 amino acids and a gap), and the pairs with the strongest inferred couplings are, to a large extent, pairs in spatial contact. This made it possible to predict residue contacts from sequences alone with useful accuracy. The same inverse Ising approach has been applied to the firing patterns of neurons and to the flight directions in flocks of birds.
- **Generative models.** An RBM is a generative model: it assigns a probability to every configuration and can produce new ones. Stacks of RBMs were used to pretrain deep networks in the mid-2000s, at the start of the current wave of deep learning. Modern generative models avoid the partition function by other means, and they are the subject of the [lecture on generative models](08_boltzmann_generators.md). The approximate treatment of hidden variables returns in the [lecture on variational inference](05_variational.md).

## Takeaways

- **An Ising model can be a model of data.** The energy function $E(\mathbf{s}) = -\tfrac{1}{2}\sum J_{ij} s_i s_j - \sum h_i s_i$ is the same as for a magnet. The direction of the question is reversed: configurations are given, couplings are wanted.
- **Learning is moment matching.** The gradient of the log-likelihood is a data average minus a model average. The log-likelihood is concave, and its curvature, the Fisher information, gives the error bars. The model average is the expensive part.
- **Hidden units buy expressive power.** Summing over them generates interactions of all orders among the visible units. In an RBM each layer can be sampled exactly given the other, and contrastive divergence trades accuracy for speed.

## Problems

1. **Correlations are not couplings.** (a) For two spins with coupling $J$ and no fields, show that $\langle s_1 s_2 \rangle = \tanh J$, so that the inverse problem is solved by $J = \operatorname{artanh} \langle s_1 s_2 \rangle$. (b) For an open chain of three spins with couplings $J_{12}$ and $J_{23}$ and $J_{13} = 0$, show that $\langle s_1 s_3 \rangle = \tanh J_{12} \tanh J_{23}$. A naive reading of the correlations would report a bond between 1 and 3. (c) Replace the exact model averages in the ten-spin example of this page by Metropolis sampling, and learn the couplings from $M = 10^4$ samples. Verify the result against the exact learner of this page, using the same data. Then find out how long the Monte Carlo runs must be for the difference between the two answers to drop below the statistical error predicted by the Fisher information, and explain what limits the accuracy when the runs are too short.

2. **One hidden unit.** Consider an RBM with $n$ visible units, one hidden unit, $a_i = 0$ and $b = 0$. (a) Sum over the hidden unit and write the effective energy of the visible units. (b) For small weights show that it is a Hopfield network storing a single pattern, and identify the pattern and the temperature in terms of $W_i$. (c) Verify the block Gibbs conditional $P(h = +1 \mid \mathbf{v})$ directly from the joint distribution. (d) Train an RBM with 6 hidden units on the 14 bars-and-stripes images of $3 \times 3$ pixels with CD-1 and CD-10. Check the code against exact results: the log-likelihood computed by enumerating the 512 visible configurations can never exceed $-\ln 14$, the probabilities of all 512 configurations must sum to one, and the frequencies of the images generated by long Gibbs chains must agree with their exact probabilities within sampling error.

## References

- D. H. Ackley, G. E. Hinton and T. J. Sejnowski, *A learning algorithm for Boltzmann machines*, Cognitive Science **9**, 147 (1985).
- G. E. Hinton, *Training products of experts by minimizing contrastive divergence*, Neural Computation **14**, 1771 (2002).
- M. Weigt, R. A. White, H. Szurmant, J. A. Hoch and T. Hwa, *Identification of direct residue contacts in protein–protein interaction by message passing*, Proc. Natl. Acad. Sci. USA **106**, 67 (2009).
- J. Hertz, A. Krogh and R. G. Palmer, *Introduction to the Theory of Neural Computation* (Addison-Wesley, 1991).
- D. J. C. MacKay, *Information Theory, Inference, and Learning Algorithms* (Cambridge University Press, 2003), chapters 42 and 43.
- P. Mehta et al., *A high-bias, low-variance introduction to machine learning for physicists*, Phys. Rep. **810**, 1 (2019).