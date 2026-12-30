---
kernelspec:
  name: python3
  display_name: Python 3
---

# Variational Free Energy and Variational Inference

[Slides for this lecture](https://dpotoyan.github.io/Statmech4ChemBio/slides/7_inference/05_variational.html)

:::{admonition} **What you will learn**

- The **Gibbs–Bogoliubov inequality**: any trial distribution $q$ gives an upper bound $F[q] = \langle E \rangle_q - T S[q]$ on the free energy, and the gap is $k_B T\, D_{\mathrm{KL}}(q \,\|\, p)$.
- Why this turns the computation of a partition function into an **optimisation** over a family of simple distributions.
- **Mean-field theory** as the best factorised trial distribution, and how far its free energy is from the exact one.
- The **two-sided bound** on a free-energy difference, $\langle \Delta U \rangle_1 \le \Delta F \le \langle \Delta U \rangle_0$, and its link to free-energy perturbation and to $\langle W \rangle \ge \Delta F$.
- The same inequality in machine learning: the **evidence lower bound (ELBO)**, the **EM algorithm** as coordinate descent on a free energy, and the idea behind **variational autoencoders**.
- Why minimising $D_{\mathrm{KL}}(q \,\|\, p)$ is **mode-seeking** and minimising $D_{\mathrm{KL}}(p \,\|\, q)$ is **mass-covering**.

:::

## A partition function as an optimisation problem

Almost every hard problem in this course was hard for the same reason. The Boltzmann distribution $p(x) = e^{-\beta E(x)}/Z$ is easy to write down, and its normalisation $Z$ is a sum over more states than can ever be visited: $2^N$ for $N$ spins, a $3N$-dimensional integral for a fluid. Monte Carlo and molecular dynamics avoid $Z$ by sampling. This lecture describes the other route, which is to **approximate**.

The idea is to give up on $p$ and work with a simpler distribution $q$ that we can handle: a Gaussian, or a product of independent factors. A single inequality tells us how to choose the best $q$ in a family and how far off the resulting free energy is. The same inequality, under other names, is the basis of mean-field theory, of first-order perturbation theory for liquids, and of a large part of modern machine learning.

## The Gibbs–Bogoliubov inequality

Take any normalised distribution $q(x)$ over the states of the system and measure how far it is from the Boltzmann distribution with the [relative entropy](../1_stats/Entropy.md), which is never negative:

$$
D_{\mathrm{KL}}(q \,\|\, p) = \sum_x q(x) \ln \frac{q(x)}{p(x)} \;\ge\; 0 .
$$

Insert $\ln p(x) = -\beta E(x) - \ln Z$:

$$
D_{\mathrm{KL}}(q \,\|\, p) = \underbrace{\sum_x q \ln q}_{-S[q]/k_B} \;+\; \beta \underbrace{\sum_x q\, E}_{\langle E \rangle_q} \;+\; \underbrace{\ln Z}_{-\beta F} .
$$

Multiply by $k_B T$ and rearrange.

:::{important} **Gibbs–Bogoliubov inequality**

$$
F[q] \;\equiv\; \langle E \rangle_q - T\, S[q] \;=\; F + k_B T\, D_{\mathrm{KL}}(q \,\|\, p) \;\;\ge\;\; F,
\qquad S[q] = -k_B \sum_x q(x) \ln q(x) .
$$

:::

$F[q]$ is the **variational free energy** of the trial distribution $q$, and $F = -k_B T \ln Z$ is the exact free energy. Three things follow.

- **A bound.** Every trial distribution gives a free energy that is too high. The exact free energy is a floor that no $q$ can go below.
- **A measure of the error.** The gap is $k_B T$ times the relative entropy from $q$ to $p$. It is zero only when $q = p$.
- **An optimisation problem.** Within any family of trial distributions, the best member is the one with the lowest $F[q]$. Lowering $F[q]$ and moving $q$ closer to $p$ are the same thing, and neither requires knowing $Z$.

The functional itself is not new. In the [Fokker-Planck lecture](../6_kinetics/02_fokker_planck.md) the same $F[p]$ decreased in time as an ensemble relaxed, with $F[p] - F_{\rm eq} = k_B T\, D_{\mathrm{KL}}(p \,\|\, p_{\rm eq})$. There the dynamics chose the distribution. Here we choose it.

To evaluate $F[q]$ we need two things: the average energy under $q$, and the entropy of $q$. The art is to pick a family for which both are easy.

### A Gaussian trial for a double well

Take one particle in the double well $U(x) = (x^2 - 1)^2$ used throughout the [last module](../6_kinetics/02_fokker_planck.md), with a barrier of height 1 between minima at $x = \pm 1$. The exact free energy needs a one-dimensional integral, so we can check everything. As a trial distribution take a Gaussian with mean $\mu$ and standard deviation $\sigma$. Its moments give the average energy in closed form, and its entropy is $\tfrac{1}{2} k_B \ln(2\pi e \sigma^2)$:

$$
F[q] = \underbrace{\mu^4 + 6\mu^2\sigma^2 + 3\sigma^4 - 2(\mu^2 + \sigma^2) + 1}_{\langle U \rangle_q} \;-\; \frac{k_B T}{2} \ln\!\big(2 \pi e\, \sigma^2\big) .
$$

```{code-cell} python
:tags: [hide-input]
import numpy as np
import matplotlib.pyplot as plt
from scipy import optimize, special

U = lambda x: (x**2 - 1)**2                        # double well, barrier 1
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

def kl(ln_a, ln_b):
    """D_KL(a || b) by quadrature, from the logarithms of the two densities on the grid."""
    return np.sum(np.exp(ln_a) * (ln_a - ln_b)) * dx

kT = 0.5
F, ln_p = exact(kT)
print("  mu   sigma    F[q]     F[q] - F   kT * D_KL(q||p)")
for mu, sigma in [(0.0, 1.0), (0.5, 0.5), (1.0, 0.3), (0.87, 0.29)]:
    print(f"{mu:5.2f} {sigma:6.2f} {F_gauss(mu, sigma, kT):8.4f} {F_gauss(mu, sigma, kT) - F:10.4f} {kT * kl(ln_gauss(mu, sigma), ln_p):12.4f}")
print(f"exact F = {F:.4f}")
```

The last two columns agree for every trial: the gap is the relative entropy, computed here by direct integration. No trial falls below the exact value.

Now minimise. The figure maps the gap $(F[q] - F)/k_B T$ over all Gaussians at $k_B T = 0.3$, where the barrier is $3.3\,k_B T$.

```{code-cell} python
:tags: [hide-input]
# fig: vi_gaussian_trial
# The variational free energy of a Gaussian trial over (mu, sigma), and the trial distributions at its minima
kT = 0.3
F, ln_p = exact(kT)
p = np.exp(ln_p)
mu_g = np.linspace(-1.6, 1.6, 321); sg_g = np.linspace(0.08, 1.0, 231)
MU, SG = np.meshgrid(mu_g, sg_g)
gap = (F_gauss(MU, SG, kT) - F) / kT

def stationary(kT):
    """Minima of F[q] for the Gaussian family: the two one-well solutions and the broad symmetric one."""
    s2b = (4 + np.sqrt(16 + 48 * kT)) / 24                      # mu = 0 branch
    out = [(0.0, np.sqrt(s2b))]
    if kT < 2 / 3:
        s2 = (8 - np.sqrt(64 - 96 * kT)) / 48                   # symmetry-broken branch, mu^2 = 1 - 3 sigma^2
        out += [(np.sqrt(1 - 3 * s2), np.sqrt(s2)), (-np.sqrt(1 - 3 * s2), np.sqrt(s2))]
    return out

sols = stationary(kT)
gauss = lambda mu, s: np.exp(ln_gauss(mu, s))

fig, ax = plt.subplots(1, 2, figsize=(11, 4.3))
cs = ax[0].contourf(MU, SG, gap, levels=np.linspace(0, 6, 25), cmap='viridis_r', extend='max')
ax[0].contour(MU, SG, gap, levels=[0.8, 1.0, 1.4, 2, 3, 4, 5], colors='k', linewidths=0.5, alpha=0.5)
fig.colorbar(cs, ax=ax[0], label=r'$(F[q] - F)\,/\,k_BT = D_{KL}(q\,\|\,p)$', ticks=[0, 1, 2, 3, 4, 5, 6])
cols = ['#e07b00', 'crimson', 'crimson']
for (m, s), c in zip(sols, cols):
    ax[0].plot(m, s, 'o', ms=9, color=c, mec='w', mew=1.5)
ax[0].annotate('one well', (sols[1][0], sols[1][1]), xytext=(0.55, 0.42), color='crimson', fontsize=11,
               arrowprops=dict(arrowstyle='-', color='crimson'))
ax[0].annotate('both wells', (0, sols[0][1]), xytext=(-0.45, 0.86), color='#e07b00', fontsize=11,
               arrowprops=dict(arrowstyle='-', color='#e07b00'))
ax[0].set(xlabel=r'mean $\mu$', ylabel=r'width $\sigma$', title=r'Every Gaussian lies above the floor ($k_BT = 0.3$)')

ax[1].fill_between(x, p, color='0.82', label=r'exact $p(x) = e^{-\beta U}/Z$')
ax[1].plot(x, gauss(*sols[1]), color='crimson', lw=2.2,
           label=rf'one well: gap $= {(F_gauss(*sols[1], kT) - F) / kT:.2f}\,k_BT$')
ax[1].plot(x, gauss(*sols[0]), color='#e07b00', lw=2.2,
           label=rf'both wells: gap $= {(F_gauss(*sols[0], kT) - F) / kT:.2f}\,k_BT$')
ax[1].set(xlim=(-2.2, 2.2), ylim=(0, 2.6), xlabel='position $x$', ylabel='probability density',
          title='The two kinds of minimum')
ax[1].legend(frameon=False, fontsize=10, loc='upper left')
plt.tight_layout()
plt.show()
```

The map has three minima, and none of them is the exact answer, because the exact $p$ has two peaks and a Gaussian has one.

- **Two equivalent minima sit in one well each.** The Gaussian matches one peak of $p$ closely and ignores the other. Its gap is $0.74\,k_B T$, close to $k_B T \ln 2 = 0.69\,k_B T$: the trial has lost the entropy of choosing between two wells, and little else.
- **A third minimum is centred on the barrier and covers both wells.** It pays an energy penalty for putting probability where $p$ has almost none, and its gap is larger, $1.36\,k_B T$.

The exact distribution is symmetric. The best approximation is not: it breaks the symmetry and commits to one well. The next figure follows the two kinds of minimum as the temperature changes.

```{code-cell} python
:tags: [hide-input]
# fig: vi_branches
# Free energy of the two variational branches against temperature, with the exact free energy as the floor
kT_grid = np.linspace(0.05, 1.2, 231)
F_exact = np.array([exact(t)[0] for t in kT_grid])
F_broad = np.array([F_gauss(*stationary(t)[0], t) for t in kT_grid])
F_one = np.array([F_gauss(*stationary(t)[1], t) if t < 2 / 3 else np.nan for t in kT_grid])
kT_star = optimize.brentq(lambda t: F_gauss(*stationary(t)[0], t) - F_gauss(*stationary(t)[1], t), 0.2, 0.66)

fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
ax[0].fill_between(kT_grid, F_exact, -1.2, color='0.9')
ax[0].plot(kT_grid, F_exact, 'k-', lw=2.2, label='exact $F$ (the floor)')
ax[0].plot(kT_grid, F_one, color='crimson', lw=2.2, label='Gaussian in one well')
ax[0].plot(kT_grid, F_broad, color='#e07b00', lw=2.2, label='Gaussian over both wells')
ax[0].axvline(kT_star, color='0.4', ls=':', lw=1.2)
ax[0].text(kT_star + 0.015, 0.52, rf'$k_BT^* = {kT_star:.2f}$', color='0.3')
ax[0].text(1.17, -1.1, 'forbidden', color='0.35', fontsize=10, ha='right')
ax[0].set(xlabel=r'temperature $k_BT$', ylabel='free energy', ylim=(-1.2, 0.7), xlim=(0.05, 1.2),
          title='Two variational branches above the exact free energy')
ax[0].legend(frameon=False, fontsize=10, loc='lower left')

ax[1].plot(kT_grid, (F_one - F_exact) / kT_grid, color='crimson', lw=2.2, label='one well')
ax[1].plot(kT_grid, (F_broad - F_exact) / kT_grid, color='#e07b00', lw=2.2, label='both wells')
ax[1].axhline(np.log(2), color='k', ls='--', lw=1.2)
ax[1].text(0.9, np.log(2) + 0.04, r'$\ln 2$', fontsize=11)
ax[1].axvline(kT_star, color='0.4', ls=':', lw=1.2)
ax[1].set(xlabel=r'temperature $k_BT$', ylabel=r'gap $(F[q] - F)/k_BT = D_{KL}(q\,\|\,p)$', ylim=(0, 2), xlim=(0.05, 1.2),
          title='The error of each branch')
ax[1].legend(frameon=False, fontsize=10)
plt.tight_layout()
plt.show()
print(f"the two branches cross at kT* = {kT_star:.3f}; the one-well branch ends at kT = 2/3")
```

Both branches stay above the exact free energy at every temperature, as they must. Below $k_B T^* \approx 0.49$ the one-well Gaussian is the better approximation, and its error tends to $k_B T \ln 2$ as the wells sharpen. Above it the broad Gaussian wins, and above $k_B T = 2/3$ the one-well solution no longer exists. The best trial distribution switches discontinuously from one branch to the other, while the exact free energy is perfectly smooth.

This is a warning that will return with mean-field theory. **A phase transition in a variational free energy can be a property of the trial family, not of the system.** One particle in a double well has no phase transition.

### Run it live

The widget shows the same double well and the same Gaussian family. Drag the mean and the width and watch the energy, the entropy term and their sum: the sum never drops below the floor, and the gap is always $k_B T\, D_{\mathrm{KL}}(q \,\|\, p)$. Press **descend** from different starting points to find each of the three minima. From the default start the descent ends on the broad Gaussian that straddles both wells, which at this temperature is not the lowest of the three: drag the dot into one well, descend again, and compare the gaps. Then switch the objective to the other direction of the relative entropy, $D_{\mathrm{KL}}(p \,\|\, q)$, and descend again. The fit that this produces is discussed [below](#two-directions-of-the-relative-entropy).

```{anywidget} ../widgets/variational_fit.mjs
{"kT": 0.3}
```

### Example: a Gaussian for a quartic well

A case that can be done by hand shows how good a simple trial can be. Take the purely quartic well $U(x) = \lambda x^4$, which has no harmonic approximation at all, and a Gaussian trial of width $\sigma$ centred at the origin:

$$
F[q] = 3 \lambda \sigma^4 - \frac{k_B T}{2} \ln\!\big(2 \pi e\, \sigma^2\big),
\qquad
\frac{\partial F[q]}{\partial \sigma} = 0 \;\;\Rightarrow\;\; \sigma^4 = \frac{k_B T}{12 \lambda} .
$$

The exact partition function is $Z = \int e^{-\beta \lambda x^4} dx = 2\,\Gamma(\tfrac{5}{4})\, (k_B T / \lambda)^{1/4}$. Both free energies depend on $\lambda$ and $T$ through the same term $-\tfrac{1}{4} k_B T \ln(k_B T/\lambda)$, so their difference is a pure number times $k_B T$:

```{code-cell} python
:tags: [hide-input]
gap_quartic = 0.25 - 0.5 * np.log(2 * np.pi * np.e) + 0.25 * np.log(12) + np.log(2 * special.gamma(1.25))
print(f"(F[q] - F) / kT = {gap_quartic:.4f} for the best Gaussian in a quartic well, at every temperature")
```

The best Gaussian misses the free energy of a quartic oscillator by $0.047\,k_B T$, even though the true distribution $e^{-\beta \lambda x^4}$ is not Gaussian. A free energy is forgiving: because the bound is stationary at its minimum, an error of order $\epsilon$ in the distribution gives an error of order $\epsilon^2$ in $F$.

## Mean-field theory is a variational bound

For $N$ interacting spins the natural simple family is the **product distribution**, in which every spin is independent of the others:

$$
q(s_1, \dots, s_N) = \prod_{i=1}^{N} q_i(s_i), \qquad q_i(s_i) = \frac{1 + m\, s_i}{2}, \qquad s_i = \pm 1 .
$$

Each spin points up with probability $(1+m)/2$, so that $\langle s_i \rangle_q = m$. The one parameter $m$ is the magnetisation per spin. Because the spins are independent under $q$, both ingredients of $F[q]$ are immediate. For the Ising energy $E = -J \sum_{\langle ij \rangle} s_i s_j - h \sum_i s_i$ on a lattice where every spin has $c$ neighbours:

$$
\langle s_i s_j \rangle_q = m^2
\;\;\Rightarrow\;\;
\langle E \rangle_q = -N \left[ \frac{J c}{2}\, m^2 + h\, m \right],
\qquad
\frac{S[q]}{N k_B} = s(m) = -\frac{1+m}{2} \ln \frac{1+m}{2} - \frac{1-m}{2} \ln \frac{1-m}{2} .
$$

:::{important} **Variational free energy of the product distribution**

$$
\frac{F[q]}{N} = -\frac{J c}{2}\, m^2 - h\, m - k_B T\, s(m) \;\;\ge\;\; \frac{F}{N}
$$

:::

This is exactly the free energy $f(m)$ of the [mean-field lecture](../4_ising/03_MF.md), where the coordination number was called $q$ (here $q$ is the trial distribution, so the coordination number is $c$). There it was obtained by "replacing fluctuating spins by their average". The variational derivation shows what that replacement means and adds three things.

- **Nothing was approximated in evaluating $F[q]$.** Under a product distribution $\langle s_i s_j \rangle = m^2$ is exact. The only approximation is the choice of family.
- **$f(m)$ is a rigorous upper bound** on the true free energy per spin, for every $m$ and every temperature.
- **The self-consistent equation is the condition for the best product distribution.** Setting the derivative to zero,

$$
\frac{\partial}{\partial m} \frac{F[q]}{N} = -J c\, m - h + \frac{k_B T}{2} \ln \frac{1+m}{1-m} = 0
\qquad \Longleftrightarrow \qquad
m = \tanh\!\big(\beta (J c\, m + h)\big) .
$$

If each spin is allowed its own $m_i$, the same minimisation gives $m_i = \tanh\!\big(\beta (J \sum_{j \in \mathrm{nn}(i)} m_j + h_i)\big)$: every spin responds to the average field of its neighbours.

### How good is the bound?

The inequality says mean field is never below the exact free energy. It does not say how far above. That has to be checked against cases we can solve: the infinite chain ($c = 2$) by the [transfer matrix](../4_ising/00_phase_transitions.md), a $4 \times 4$ periodic square lattice ($c = 4$) by enumerating its $2^{16}$ states, and the **complete graph**, in which every spin interacts with every other with strength $J/N$.

```{code-cell} python
:tags: [hide-input]
def s_mix(m):
    m = np.clip(m, -1 + 1e-12, 1 - 1e-12)
    return -((1 + m) / 2 * np.log((1 + m) / 2) + (1 - m) / 2 * np.log((1 - m) / 2))

m_grid = np.linspace(0, 1, 4001)[:, None]

def f_meanfield(T, c, J=1.0):
    """Best product distribution on a lattice with c neighbours: minimum over m of F[q]/N, and the minimiser."""
    f = -0.5 * J * c * m_grid**2 - T * s_mix(m_grid)
    return f.min(0), m_grid[f.argmin(0), 0]

def f_chain(T, J=1.0):
    """Exact free energy per spin of the infinite Ising chain at h = 0 (transfer matrix): -kT ln(2 cosh(J/kT))."""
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
ln_p = -E16 / T0 - special.logsumexp(-E16 / T0)
n_up = (s16 == 1).sum(1)
ln_q = n_up * np.log((1 + m0) / 2) + (16 - n_up) * np.log((1 - m0) / 2)
print(f"4x4 at kT = 3 J, m = {m0:.3f}:  F[q] - F = {16 * (f_meanfield(np.array([T0]), 4)[0][0] - f_square(T0)[0]):.4f} J,"
      f"  kT * D_KL(q||p) = {T0 * np.sum(np.exp(ln_q) * (ln_q - ln_p)):.4f} J")
```

```{code-cell} python
:tags: [hide-input]
# fig: vi_meanfield_bound
# Mean-field free energy against exact results: the bound, and where it is tight
fig, ax = plt.subplots(1, 2, figsize=(11, 4.3))
ax[0].plot(T_grid, f_chain(T_grid), color='#107895', lw=2.2, label='exact, infinite chain ($c = 2$)')
ax[0].plot(T_grid, f_meanfield(T_grid, 2)[0], '--', color='#107895', lw=2, label='mean field, $c = 2$')
ax[0].plot(T_grid, f_square(T_grid), color='crimson', lw=2.2, label=r'exact, $4 \times 4$ lattice ($c = 4$)')
ax[0].plot(T_grid, f_meanfield(T_grid, 4)[0], '--', color='crimson', lw=2, label='mean field, $c = 4$')
ax[0].set(xlabel=r'temperature $k_BT / J$', ylabel=r'free energy per spin $F / NJ$', xlim=(0.2, 8), ylim=(-6, -0.8),
          title='Mean field (dashed) is never below the exact curve')
ax[0].legend(frameon=False, fontsize=10)

ax[1].plot(T_grid / 2, gap_chain, color='#107895', lw=2.2, label='chain, $c = 2$')
ax[1].plot(T_grid / 4, gap_square, color='crimson', lw=2.2, label=r'$4 \times 4$ lattice, $c = 4$')
Tc_grid = np.linspace(0.05, 2, 157)
for N, ls in [(16, '-'), (100, '--'), (1000, ':')]:
    ex, tr = f_complete(Tc_grid, N)
    ax[1].plot(Tc_grid, tr - ex, color='k', ls=ls, lw=1.6, label=f'complete graph, $N = {N}$')
ax[1].axvline(1, color='0.5', lw=0.8)
ax[1].text(0.97, 0.39, 'mean-field $T_c$', color='0.35', fontsize=10, ha='right')
ax[1].set(xlabel=r'temperature $T / T_c^{\rm MF}$', ylabel=r'gap per spin $(F[q] - F)/NJ$', xlim=(0.05, 2), ylim=(0, 0.42),
          title=r'The gap $k_BT\, D_{KL}(q\,\|\,p)/N$')
ax[1].legend(frameon=False, fontsize=9.5, loc='upper right')
plt.tight_layout()
plt.show()
```

The dashed curves lie above the solid ones everywhere, and the printed check confirms that the gap on the $4 \times 4$ lattice is $k_B T\, D_{\mathrm{KL}}(q \,\|\, p)$ summed over all 65,536 states. The right panel shows where the product distribution is a good description and where it is not.

- **Tight at high temperature**, where the spins really are nearly independent, and **at low temperature**, where they are all aligned and there is nothing left to correlate. The small residue of the $4 \times 4$ lattice at low temperature is the $k_B T \ln 2$ of the double well again: the exact distribution keeps both the all-up and the all-down state, the product distribution keeps one, and 16 spins share the difference.
- **Worst near the mean-field critical temperature** $k_B T_c^{\rm MF} = Jc$. This is where correlations between neighbours matter most. The chain has no transition at all, and the infinite square lattice orders at $2.27\,J$, not at $4\,J$. The kink that mean field puts at $Jc$ is the trial family changing branch, like the switch between the two Gaussians in the double well.
- **Exact for many neighbours.** On the complete graph each spin feels the sum of $N - 1$ others, a field whose fluctuations vanish as $N$ grows, and the gap per spin goes to zero. Mean-field theory is the exact theory of a system in which everything interacts with everything.

### The same idea under other names

- **Flory–Huggins theory** is the product distribution for a lattice mixture: each site is occupied independently with probability $\phi$. The [random-mixing assumption](../4_ising/03_MF.md) is the trial family, and the free energy of mixing is its $F[q]$.
- **Hartree–Fock theory** is the quantum analogue at zero temperature. The trial wavefunction is a single antisymmetrised product of orbitals, the energy is an upper bound on the ground-state energy, and minimising it gives self-consistent equations in which each electron moves in the average field of the others.
- **Classical density functional theory** of liquids writes the free energy as a functional of the one-particle density and minimises it. Its simplest versions treat attractions exactly as above, through the average density of neighbours, and the site-dependent equation for $m_i$ is their lattice form.

## Bounding a free-energy difference

A trial distribution does not have to be a formula. It can be the Boltzmann distribution of another system that we know how to handle. Take a **reference** potential $U_0$ with free energy $F_0$ and use $q = p_0 = e^{-\beta U_0}/Z_0$ as the trial for a target potential $U_1$. Its entropy is $(\langle U_0 \rangle_0 - F_0)/T$, so the Gibbs–Bogoliubov inequality becomes

$$
F_1 \;\le\; F_0 + \langle U_1 - U_0 \rangle_0 .
$$

This is **first-order perturbation theory**, with the extra information that it errs on the high side. Now exchange the roles of the two systems, using $p_1$ as a trial for $U_0$, and combine the two results.

:::{important} **Two-sided bound on a free-energy difference**

$$
\langle \Delta U \rangle_1 \;\le\; \Delta F \;\le\; \langle \Delta U \rangle_0,
\qquad \Delta U = U_1 - U_0, \quad \Delta F = F_1 - F_0
$$

The two gaps are $k_B T\, D_{\mathrm{KL}}(p_0 \,\|\, p_1)$ above and $k_B T\, D_{\mathrm{KL}}(p_1 \,\|\, p_0)$ below.

:::

The average of the energy difference in the initial ensemble overestimates $\Delta F$, and the average in the final ensemble underestimates it. Two short simulations bracket the answer.

This is a result of the [last lecture](../6_kinetics/06_fluctuation_theorems.md) in another form. If the potential is switched from $U_0$ to $U_1$ instantaneously, the work done on a configuration $x$ is $\Delta U(x)$, so $\langle \Delta U \rangle_0$ is the mean work of the fastest possible protocol and the upper bound is $\langle W \rangle \ge \Delta F$. The lower bound is the same statement for the reverse switch. The exact relation that contains both is Zwanzig's free-energy perturbation formula, $e^{-\beta \Delta F} = \langle e^{-\beta \Delta U} \rangle_0$, which is the Jarzynski equality for an instantaneous switch; the bound is what remains after Jensen's inequality.

A harmonic oscillator with a quartic perturbation makes a simple test: $U_0 = \tfrac{1}{2} x^2$ and $U_1 = \tfrac{1}{2} x^2 + \lambda x^4$ at $k_B T = 1$. The upper bound is $\langle \lambda x^4 \rangle_0 = 3\lambda$, a straight line in $\lambda$.

```{code-cell} python
:tags: [hide-input]
kT = 1.0
xs = np.linspace(-8, 8, 16001); dxs = xs[1] - xs[0]
rng = np.random.default_rng(3)

def bounds(lam, n_samples=2000):
    U0, U1 = 0.5 * xs**2, 0.5 * xs**2 + lam * xs**4
    p0 = np.exp(-U0 / kT); Z0 = p0.sum() * dxs; p0 /= Z0
    p1 = np.exp(-U1 / kT); Z1 = p1.sum() * dxs; p1 /= Z1
    dF = -kT * np.log(Z1 / Z0)                                  # exact, by quadrature
    upper = (p0 * (U1 - U0)).sum() * dxs                        # <dU>_0
    lower = (p1 * (U1 - U0)).sum() * dxs                        # <dU>_1
    # the same two averages from samples of each ensemble
    x0 = rng.normal(0, np.sqrt(kT), n_samples)
    x1 = rng.choice(xs, n_samples, p=p1 * dxs / (p1.sum() * dxs))
    return dF, lower, upper, lam * np.mean(x1**4), lam * np.mean(x0**4)

def best_gaussian(lam):
    """Optimised reference: minimise F[q] over the width of a Gaussian trial, relative to F_0."""
    F_q = lambda s: 0.5 * s**2 + 3 * lam * s**4 - 0.5 * kT * np.log(2 * np.pi * np.e * s**2)
    s = optimize.minimize_scalar(F_q, bounds=(0.05, 3), method='bounded').x
    return F_q(s) + 0.5 * kT * np.log(2 * np.pi * kT)

lams = np.linspace(0, 1, 41)
res = np.array([bounds(l) for l in lams])
print("lambda   <dU>_1    dF     <dU>_0   best Gaussian")
for l in [0.05, 0.2, 0.5, 1.0]:
    dF, lo, up, _, _ = bounds(l)
    print(f"{l:5.2f} {lo:8.4f} {dF:8.4f} {up:8.4f} {best_gaussian(l):10.4f}")
```

```{code-cell} python
:tags: [hide-input]
# fig: vi_perturbation
# Two-sided bound on a free-energy difference, and the improvement from optimising the reference
fig, ax = plt.subplots(figsize=(7.4, 4.4))
ax.fill_between(lams, res[:, 1], np.minimum(res[:, 2], 1.5), color='0.92')
ax.plot(lams, res[:, 2], color='crimson', lw=2, label=r'upper bound $\langle \Delta U \rangle_0 = 3\lambda$ (fixed reference)')
ax.plot(lams, [best_gaussian(l) for l in lams], color='#e07b00', lw=2, label='upper bound, optimised Gaussian reference')
ax.plot(lams, res[:, 0], 'k-', lw=2.4, label=r'exact $\Delta F$')
ax.plot(lams, res[:, 1], color='#107895', lw=2, label=r'lower bound $\langle \Delta U \rangle_1$')
ax.plot(lams[2::4], res[2::4, 4], 'o', color='crimson', ms=5, mfc='w', label='from 2000 samples of each ensemble')
ax.plot(lams[2::4], res[2::4, 3], 'o', color='#107895', ms=5, mfc='w')
ax.set(xlabel=r'strength of the perturbation $\lambda$', ylabel=r'free-energy difference / $k_BT$', xlim=(0, 1), ylim=(0, 1.5),
       title=r'$U_0 = \frac{1}{2}x^2 \;\to\; U_1 = \frac{1}{2}x^2 + \lambda x^4$')
ax.legend(frameon=False, fontsize=9.5, loc='center right')
plt.tight_layout()
plt.show()
```

The exact $\Delta F$ lies between the two averages at every $\lambda$. For a weak perturbation the bounds are close and first-order perturbation theory works. As $\lambda$ grows the fixed reference becomes a poor trial distribution, because the harmonic ensemble visits large $|x|$ where the quartic term is enormous, and the upper bound runs away. Its estimate from samples (open red circles) also becomes noisy, since a few rare configurations dominate the average, the difficulty met with the Jarzynski estimator. The orange curve shows the remedy: do not fix the reference, **optimise it**. Letting the width of the Gaussian adjust to the perturbed well brings the bound to within $0.03\,k_B T$ of the exact answer over the whole range.

This is how the perturbation theories of liquids work. Van der Waals' equation of state can be read as the bound $F \le F_{\rm HS} + \langle U_{\rm att} \rangle_{\rm HS}$, with a hard-sphere fluid as the reference and the attractions as the perturbation, which gives the $-a\rho$ term of the [fluids lecture](../5_fluids/02_liquids.md). Better theories choose the hard-sphere diameter variationally.

## The same inequality in inference

Change the vocabulary and the Gibbs–Bogoliubov inequality becomes the central tool of probabilistic machine learning.

Suppose we have observed data $x$ and a model that explains them through **hidden variables** $z$ that we did not observe: which conformational state each molecule was in when it was measured, which cluster each data point belongs to. The model specifies a joint probability $p(x, z \mid \theta)$ with parameters $\theta$. The probability of the data alone is a sum over everything hidden,

$$
p(x \mid \theta) = \sum_z p(x, z \mid \theta),
$$

and this sum is a partition function. With the data held fixed, define an energy over the hidden variables and set $k_B T = 1$:

| Statistical mechanics | Inference with hidden variables |
|:---|:---|
| microstate $x$ | hidden variables $z$ |
| energy $E(x)$ | $-\ln p(x, z \mid \theta)$ |
| partition function $Z$ | likelihood of the data $p(x \mid \theta)$ |
| free energy $F = -k_B T \ln Z$ | $-\ln p(x \mid \theta)$ |
| Boltzmann distribution $p = e^{-\beta E}/Z$ | posterior $p(z \mid x, \theta)$ |
| trial distribution $q$ | approximate posterior $q(z)$ |

Maximum-likelihood fitting of $\theta$ means minimising a free energy, and for most interesting models that free energy is as intractable as any other. The inequality applies unchanged:

:::{important} **Evidence lower bound (ELBO)**

$$
\ln p(x \mid \theta) \;\ge\; \underbrace{\big\langle \ln p(x, z \mid \theta) \big\rangle_q + S[q]}_{\text{ELBO} \;=\; -F[q,\, \theta]},
\qquad
\ln p(x \mid \theta) - \text{ELBO} = D_{\mathrm{KL}}\big(q(z) \,\|\, p(z \mid x, \theta)\big)
$$

:::

The machine-learning literature maximises the ELBO; a physicist minimises the variational free energy $F[q, \theta] = \langle E \rangle_q - S[q]$. They are the same function with opposite signs. **Variational inference** is the practice of choosing a tractable family for $q$ and minimising $F$ over it, which replaces an intractable sum by an optimisation.

### The EM algorithm as coordinate descent

The free energy $F[q, \theta]$ depends on two things, the trial distribution and the parameters. The **expectation–maximisation (EM)** algorithm lowers it by alternating between them.

- **E-step:** with $\theta$ fixed, minimise over $q$. If the posterior can be computed, set $q(z) = p(z \mid x, \theta)$. The gap closes, and $F$ touches the floor $-\ln p(x \mid \theta)$.
- **M-step:** with $q$ fixed, minimise over $\theta$. Only the energy term $\langle -\ln p(x, z \mid \theta) \rangle_q$ depends on $\theta$, and for many models its minimum is a formula. The floor itself moves, and a gap reopens.

Neither step can raise $F$. The standard example is a **Gaussian mixture**: each data point $x_i$ was drawn from one of $K$ Gaussians, and the hidden variable $z_i$ says which. In physical terms each data point is a "spin" with $K$ states and energy $-\ln[\pi_k\, \mathcal{N}(x_i \mid \mu_k, \sigma_k)]$ in state $k$. The spins do not interact, so the posterior is a product of single-spin Boltzmann distributions, the **responsibilities** $r_{ik}$, and the E-step is exact.

```{code-cell} python
:tags: [hide-input]
from scipy.special import logsumexp

def log_joint(data, pi, mu, sig):
    """ln[pi_k N(x_i | mu_k, sig_k)]: minus the energy of 'point i belongs to component k', shape (N, K)."""
    return np.log(pi) - 0.5 * np.log(2 * np.pi * sig**2) - (data[:, None] - mu)**2 / (2 * sig**2)

def free_energy(r, lj):
    """F[q, theta] = <E>_q - S[q] with kT = 1; r are the trial probabilities q(z_i = k)."""
    return -(r * lj).sum() + (r * np.log(r + 1e-300)).sum()

def e_step(lj):
    """q = posterior: the Boltzmann populations of the K states of each data point."""
    return np.exp(lj - logsumexp(lj, axis=1, keepdims=True))

def m_step(data, r):
    """Minimise <E>_q over the parameters with q fixed: weighted fractions, means and widths."""
    n = r.sum(0)
    mu = (r * data[:, None]).sum(0) / n
    sig = np.sqrt((r * (data[:, None] - mu)**2).sum(0) / n)
    return n / len(data), mu, sig

# data: 500 points from three Gaussians
rng = np.random.default_rng(11)
true = dict(pi=np.array([0.30, 0.45, 0.25]), mu=np.array([-3.0, 0.0, 3.5]), sig=np.array([0.5, 0.7, 0.6]))
comp = rng.choice(3, 500, p=true['pi'])
data = rng.normal(true['mu'][comp], true['sig'][comp])

theta = (np.ones(3) / 3, np.array([-1.5, 0.2, 1.0]), np.ones(3))          # a poor starting guess
history, floor, snapshots = [], [], {}
for it in range(60):
    lj = log_joint(data, *theta)
    r = e_step(lj)                                                         # E-step
    history.append(free_energy(r, lj)); floor.append(-logsumexp(lj, axis=1).sum())
    if it in (0, 3, 59): snapshots[it] = theta
    theta = m_step(data, r)                                                # M-step
    history.append(free_energy(r, log_joint(data, *theta)))
history, floor = np.array(history) / len(data), np.array(floor) / len(data)

print("after each E-step F equals -ln p(x):", np.allclose(history[0::2], floor))
print("F never increases:                  ", np.all(np.diff(history) <= 1e-12))
print("fitted fractions:", np.round(theta[0], 3), " means:", np.round(theta[1], 2), " widths:", np.round(theta[2], 2))
```

```{code-cell} python
:tags: [hide-input]
# fig: vi_em
# EM on a Gaussian mixture: the fit at three stages, and the free energy after every half step
fig, ax = plt.subplots(1, 2, figsize=(11, 4.3))
xx = np.linspace(-5.5, 6, 500)
ax[0].hist(data, bins=45, density=True, color='0.85', label='data, 500 points')
for it, c, lab in [(0, '#e07b00', 'start'), (3, '#107895', 'after 3 iterations'), (59, 'crimson', 'converged')]:
    pi_, mu_, sig_ = snapshots[it] if it < 59 else theta
    dens = (pi_ * np.exp(-(xx[:, None] - mu_)**2 / (2 * sig_**2)) / np.sqrt(2 * np.pi * sig_**2)).sum(1)
    ax[0].plot(xx, dens, color=c, lw=2.2, label=lab)
ax[0].set(xlabel='$x$', ylabel='probability density', title='Mixture of three Gaussians fitted by EM')
ax[0].legend(frameon=False, fontsize=10)

n_show = 13
half = np.arange(2 * n_show) / 2
ax[1].step(half, history[:2 * n_show], where='post', color='crimson', lw=2, label=r'$F[q, \theta]$ per data point')
ax[1].plot(np.arange(n_show), floor[:n_show], 'ko', ms=6, label=r'floor $-\ln p(x\,|\,\theta)$, touched after each E-step')
ax[1].plot(np.arange(n_show) + 0.5, history[1:2 * n_show:2], 'o', ms=6, mfc='w', color='crimson', label='after each M-step')
ax[1].axhline(floor[-1], color='0.5', ls=':', lw=1)
ax[1].text(-0.2, floor[-1] + 0.006, 'converged', color='0.4', fontsize=9.5, ha='left')
ax[1].annotate(f'start: {history[0]:.2f}', (0.02, history[1] + 0.085), xytext=(1.2, history[1] + 0.07), color='0.3', fontsize=9.5,
               arrowprops=dict(arrowstyle='->', color='0.4'), va='center')
ax[1].set(xlabel='EM iteration', ylabel='free energy per data point', title='Coordinate descent on the free energy',
          ylim=(floor[-1] - 0.02, history[1] + 0.1), xlim=(-0.4, n_show))
ax[1].legend(frameon=False, fontsize=9.5, loc='upper right')
plt.tight_layout()
plt.show()
```

The staircase on the right is the algorithm. Each M-step lowers $F$ along the parameter direction (open circles). Each E-step then lowers it along the $q$ direction until it rests on the floor (filled circles), and the floor has itself moved down because the parameters improved. The likelihood of the data, which is what we care about, never gets worse.

Two remarks connect this to earlier lectures.

- The responsibilities are **soft assignments**, Boltzmann populations at $k_B T = 1$. Taking the zero-temperature limit, in which each point goes entirely to its lowest-energy component, turns EM into the $k$-means clustering algorithm.
- The E-step was exact only because the hidden variables did not interact. When they do, as for the hidden units of the [Boltzmann machines](03_boltzmann_machines.md) of Lecture 7.3, the posterior is as intractable as an Ising model, and the E-step is replaced by a minimisation over a restricted family, usually a product distribution. That is mean-field theory used as an algorithm.

(two-directions-of-the-relative-entropy)=
## Two directions of the relative entropy

The relative entropy is [not symmetric](../1_stats/Entropy.md), and the two orderings lead to different fits.

- **$D_{\mathrm{KL}}(q \,\|\, p)$** is what a variational free energy minimises. The average is over the trial distribution, so it needs only samples from $q$ and the energy of $p$, not its normalisation. It is infinite if $q$ puts probability where $p$ has none, so the fit avoids those regions at all costs. The result is **mode-seeking**: $q$ settles inside one region of high probability and is too narrow.
- **$D_{\mathrm{KL}}(p \,\|\, q)$** is what maximum likelihood minimises when a model $q$ is fitted to data drawn from $p$. The average is over $p$, so it needs samples from $p$. It is infinite if $q$ misses a region where $p$ has probability, so the fit covers everything. The result is **mass-covering**: $q$ spreads over all the modes and over the empty space between them. For a Gaussian $q$ the minimum is at the mean and variance of $p$.

Back to the double well at $k_B T = 0.3$, with all three fits side by side:

```{code-cell} python
:tags: [hide-input]
kT = 0.3
F, ln_p = exact(kT)
p = np.exp(ln_p)

# reverse direction: minimise F[q], that is D_KL(q || p), starting in one well and on the barrier
fit = lambda start: optimize.minimize(lambda v: F_gauss(v[0], np.exp(v[1]), kT), start, method='Nelder-Mead',
                                      options=dict(xatol=1e-8, fatol=1e-12)).x
one_well, both_wells = fit([0.8, np.log(0.3)]), fit([0.0, np.log(0.6)])
one_well[1], both_wells[1] = np.exp(one_well[1]), np.exp(both_wells[1])

# forward direction: minimise D_KL(p || q) over Gaussians, which matches the mean and variance of p
moments = np.array([np.sum(x * p) * dx, np.sqrt(np.sum(x**2 * p) * dx)])

print("fit                           mu    sigma   D(q||p)   D(p||q)")
for name, (mu, s) in [("D(q||p), one well  ", one_well), ("D(q||p), both wells", both_wells), ("D(p||q), moments   ", moments)]:
    print(f"{name}        {mu:6.3f} {s:6.3f} {kl(ln_gauss(mu, s), ln_p):8.3f} {kl(ln_p, ln_gauss(mu, s)):9.3f}")
```

```{code-cell} python
:tags: [hide-input]
# fig: vi_two_kl
# Mode-seeking against mass-covering: Gaussian fits to the double-well Boltzmann distribution
fig, ax = plt.subplots(1, 2, figsize=(11, 4.1), sharey=True)
for a in ax:
    a.fill_between(x, p, color='0.82', label=r'target $p(x)$')
    a.set(xlim=(-2.4, 2.4), ylim=(0, 2.4), xlabel='position $x$')
ax[0].plot(x, gauss(*one_well), color='crimson', lw=2.4, label=r'best Gaussian: one well')
ax[0].plot(x, gauss(*both_wells), color='crimson', lw=1.6, ls='--', label=r'a second, poorer minimum')
ax[0].set(ylabel='probability density', title=r'minimise $D_{KL}(q\,\|\,p)$: mode-seeking')
ax[1].plot(x, gauss(*moments), color='#107895', lw=2.4, label=r'best Gaussian: mean and variance of $p$')
ax[1].set(title=r'minimise $D_{KL}(p\,\|\,q)$: mass-covering')
for a in ax:
    a.legend(frameon=False, fontsize=10, loc='upper left')
plt.tight_layout()
plt.show()
```

The table shows the trade. The one-well Gaussian is an excellent description of half of $p$ and assigns essentially zero probability to the other half, which makes $D_{\mathrm{KL}}(p \,\|\, q)$ enormous. The moment-matched Gaussian has the right mean and variance and puts its maximum on the barrier top, the least likely place between the wells. Neither is wrong. They answer different questions, and which one is wanted depends on the use: a sampler built on the first will never visit the second well, and a model built on the second will generate configurations that the true system almost never adopts.

### Product distributions underestimate fluctuations

The mode-seeking direction has a second consequence that matters for mean-field theory. Fit a product of two independent Gaussians to a correlated Gaussian with unit variances and correlation coefficient $\rho$. Both minimisations can be done in closed form.

- Minimising $D_{\mathrm{KL}}(q \,\|\, p)$ gives each factor the **conditional** variance, $\sigma_i^2 = 1 - \rho^2$: the spread of one variable when the other is held fixed.
- Minimising $D_{\mathrm{KL}}(p \,\|\, q)$ gives each factor the **marginal** variance, $\sigma_i^2 = 1$: the true spread of each variable.

```{code-cell} python
:tags: [hide-input]
rho = 0.9
Sigma = np.array([[1, rho], [rho, 1]])

def kl_gauss2(S_a, S_b):
    """D_KL(N(0, S_a) || N(0, S_b)) for two-dimensional Gaussians."""
    return 0.5 * (np.trace(np.linalg.solve(S_b, S_a)) - 2 + np.log(np.linalg.det(S_b) / np.linalg.det(S_a)))

rev = optimize.minimize(lambda v: kl_gauss2(np.diag(np.exp(v)), Sigma), [0.0, 0.0]).x
fwd = optimize.minimize(lambda v: kl_gauss2(Sigma, np.diag(np.exp(v))), [0.0, 0.0]).x
print(f"minimise D(q||p): variances {np.round(np.exp(rev), 4)}   (1 - rho^2 = {1 - rho**2:.4f})")
print(f"minimise D(p||q): variances {np.round(np.exp(fwd), 4)}   (marginal variance = 1)")
```

```{code-cell} python
:tags: [hide-input]
# fig: vi_factorised
# A product of two Gaussians fitted to a correlated Gaussian in the two directions of the relative entropy
from matplotlib.patches import Ellipse

def ellipse(ax, S, **kw):
    vals, vecs = np.linalg.eigh(S)
    ang = np.degrees(np.arctan2(vecs[1, 1], vecs[0, 1]))
    for n in (1, 2):
        ax.add_patch(Ellipse((0, 0), 2 * n * np.sqrt(vals[1]), 2 * n * np.sqrt(vals[0]), angle=ang, fill=False, **kw))

fig, ax = plt.subplots(1, 2, figsize=(9, 4.3), sharey=True)
titles = [r'minimise $D_{KL}(q\,\|\,p)$: too narrow', r'minimise $D_{KL}(p\,\|\,q)$: no correlation']
for a, v, c, t in zip(ax, [rev, fwd], ['crimson', '#107895'], titles):
    ellipse(a, Sigma, color='0.35', lw=1.6)
    ellipse(a, np.diag(np.exp(v)), color=c, lw=2.2)
    a.plot([], [], color='0.35', lw=1.6, label=rf'target, $\rho = {rho}$')
    a.plot([], [], color=c, lw=2.2, label='product fit')
    a.set(xlim=(-2.8, 2.8), ylim=(-2.8, 2.8), aspect='equal', xlabel='$x_1$', title=t)
    a.legend(frameon=False, fontsize=10, loc='upper left')
ax[0].set_ylabel('$x_2$')
plt.tight_layout()
plt.show()
```

The contours are drawn at one and two standard deviations. The variational fit on the left sits inside the target and reports a spread of $\sqrt{1 - \rho^2} = 0.44$ where the truth is 1. This is the general weakness of mean-field methods, in physics and in machine learning alike: by discarding correlations they **underestimate fluctuations** and report too much certainty. It is the same defect that makes mean-field theory overestimate the tendency of spins to order.

## Variational autoencoders

The EM algorithm computes a separate trial distribution for every data point and needs the posterior in closed form. Modern generative models keep the free energy and replace both ingredients with neural networks. A **variational autoencoder (VAE)** has two parts.

- A **decoder** $p_\theta(x \mid z)$: a network that turns a low-dimensional hidden vector $z$, drawn from a simple prior $p(z)$ such as a unit Gaussian, into a distribution over data.
- An **encoder** $q_\phi(z \mid x)$: a second network that takes a data point and outputs the mean and width of a Gaussian trial distribution over $z$. One network serves all data points, which is called **amortised** inference: instead of solving a minimisation for each $x$, the encoder learns to output its solution.

Both networks are trained by minimising the same variational free energy, averaged over the data. For one data point it is usually written as

$$
-F[q_\phi, \theta] = \underbrace{\big\langle \ln p_\theta(x \mid z) \big\rangle_{q_\phi(z \mid x)}}_{\text{reconstruction}} \;-\; \underbrace{D_{\mathrm{KL}}\big(q_\phi(z \mid x) \,\|\, p(z)\big)}_{\text{cost of encoding}} ,
$$

which is the ELBO above with the prior split off. The first term asks that a hidden vector drawn from the encoder decodes back to the data point; the second keeps the encoder close to the prior. The gradient of an average over $q_\phi$ with respect to $\phi$ is obtained with the **reparameterisation trick**: write the sample as $z = \mu_\phi(x) + \sigma_\phi(x)\, \epsilon$ with $\epsilon$ a standard normal number, so that the randomness no longer depends on the parameters and the derivative passes through the sample.

Two uses of the same ideas are close to chemistry.

- **Coarse-graining.** A coarse-grained molecular model can be fitted by minimising the relative entropy between the atomistic ensemble, mapped onto the coarse coordinates, and the ensemble of the coarse model. Samples come from the atomistic simulation, so this is the mass-covering direction.
- **Boltzmann generators.** The [lecture on Boltzmann generators](08_boltzmann_generators.md) trains a flexible, exactly normalised trial distribution by minimising $F[q] = \langle U \rangle_q - T S[q]$ directly, the mode-seeking direction, and then removes the remaining gap by reweighting.

## Takeaways

- **Any trial distribution bounds the free energy from above:** $F[q] = \langle E \rangle_q - T S[q] = F + k_B T\, D_{\mathrm{KL}}(q \,\|\, p) \ge F$. Minimising $F[q]$ over a family finds its member closest to the Boltzmann distribution, without ever computing $Z$.
- **Mean-field theory is this bound for a product distribution.** Its free energy is a rigorous upper bound, the self-consistent equation is the condition for the best product, and the bound is tight when spins are nearly independent or have many neighbours. Flory–Huggins, Hartree–Fock and classical density functional theory are built the same way.
- **A transition in a variational free energy may belong to the trial family.** The best Gaussian for a double well and the best product distribution for a small lattice both switch branches where the exact free energy is smooth.
- **A free-energy difference is bracketed by two averages,** $\langle \Delta U \rangle_1 \le \Delta F \le \langle \Delta U \rangle_0$. The upper bound is first-order perturbation theory and the mean work of an instantaneous switch.
- **In inference the free energy is $-\ln p(x)$ and the bound is the ELBO.** EM is coordinate descent on $F[q, \theta]$; variational autoencoders minimise the same function with neural networks.
- **The direction of the relative entropy matters.** $D_{\mathrm{KL}}(q \,\|\, p)$ is mode-seeking and underestimates fluctuations; $D_{\mathrm{KL}}(p \,\|\, q)$ is mass-covering.

## Problems

1. **The bound from Jensen's inequality.** (a) Write the partition function as an average over a trial distribution, $Z = \big\langle e^{-\beta E(x)} / q(x) \big\rangle_q$, and use $\langle e^{y} \rangle \ge e^{\langle y \rangle}$ to obtain $F \le F[q]$ in one line. (b) State the condition for equality and show that it is $q = p$. (c) Define $y(x) = -\beta E(x) - \ln q(x)$. Expand $\ln \langle e^{y} \rangle_q$ to second order in the fluctuations of $y$ and show that the gap is approximately $\tfrac{1}{2} k_B T\, \mathrm{var}_q(y)$. What does this say about how to recognise a good trial distribution from samples of $q$ alone?

2. **Mean field for an antiferromagnet.** On a square lattice with $J < 0$ neighbouring spins prefer to be antiparallel. Divide the lattice into two sublattices A and B, so that every neighbour of an A site is a B site, and use a product distribution with magnetisation $m_A$ on one sublattice and $m_B$ on the other. (a) Write $F[q]/N$ in terms of $m_A$ and $m_B$ at $h = 0$. (b) Derive the two coupled self-consistent equations. (c) Show that below the Néel temperature $k_B T_N = |J| c$ they have a solution with $m_A = -m_B \ne 0$, and that the uniform trial of this page ($m_A = m_B$) would have missed the ordered phase entirely. (d) What does this tell you about the role of the trial family?

3. **Bracketing the free energy of a stiffer spring.** Two harmonic potentials, $U_0 = \tfrac{1}{2} k_0 x^2$ and $U_1 = \tfrac{1}{2} k_1 x^2$, are the two ends of the trap-tightening protocol of the [fluctuation theorems lecture](../6_kinetics/06_fluctuation_theorems.md), where $\Delta F = \tfrac{1}{2} k_B T \ln(k_1/k_0)$. (a) Compute $\langle \Delta U \rangle_0$ and $\langle \Delta U \rangle_1$ and show that the two-sided bound reduces to $1 - 1/r \le \ln r \le r - 1$ with $r = k_1/k_0$. (b) Compute both relative entropies between the two Gaussians with the formula of the [entropy lecture](../1_stats/Entropy.md) and verify that they equal the two gaps. (c) For $r = 4$, which bound is tighter? Explain the answer in terms of which ensemble visits configurations that are improbable in the other.

4. **EM for two rate constants.** A single-molecule experiment records 2000 waiting times. They come from two populations of molecules: a fraction $\pi$ reacts with rate constant $k_a$ and the rest with rate constant $k_b$, so each waiting time is drawn from $\pi\, k_a e^{-k_a t} + (1 - \pi)\, k_b e^{-k_b t}$ (the exponential waiting times of the [rates lecture](../6_kinetics/04_rates.md)). Generate such data with $\pi = 0.3$, $k_a = 5$ and $k_b = 0.5$. Derive the E-step and the M-step for this mixture yourself. Then write the EM code, and verify it against the properties shown on this page: (a) the free energy never increases, at either half step; (b) after every E-step it equals $-\ln p(x \mid \theta)$ computed directly; (c) the fitted parameters agree with the true ones within the scatter found by repeating the fit on fresh data. (d) Repeat with $k_a = 1$ and $k_b = 0.5$. What happens to the convergence and to the scatter, and why?

5. **Mean field without translational symmetry.** Take a $4 \times 4$ Ising lattice with **free** boundaries, so that corner spins have two neighbours, edge spins three and inner spins four. Numerically, (i) enumerate all $2^{16}$ states to get the exact free energy and the exact $\langle s_i s_j \rangle$ for neighbours, and (ii) minimise the variational free energy of a product distribution with a separate $m_i$ on every site, in a small field $h = 0.05\,J$. Verify that (a) $F[q] \ge F$ at every temperature between $0.5\,J$ and $6\,J$; (b) the minimiser satisfies $m_i = \tanh\!\big(\beta (J \sum_{j \in \mathrm{nn}(i)} m_j + h)\big)$ on every site to numerical precision; (c) the gap equals $k_B T\, D_{\mathrm{KL}}(q \,\|\, p)$ computed state by state. Then compare $m_i$ at a corner, an edge and an inner site with the exact $\langle s_i \rangle$ at $k_B T = 3\,J$, and explain the sign of the error.

## References

- R. P. Feynman, *Statistical Mechanics: A Set of Lectures* (Benjamin, 1972).
- D. Chandler, *Introduction to Modern Statistical Mechanics* (Oxford University Press, 1987), chapter 5.
- R. W. Zwanzig, *High-temperature equation of state by a perturbation method. I. Nonpolar gases*, J. Chem. Phys. **22**, 1420 (1954).
- D. J. C. MacKay, *Information Theory, Inference, and Learning Algorithms* (Cambridge University Press, 2003), chapter 33.
- C. M. Bishop, *Pattern Recognition and Machine Learning* (Springer, 2006), chapters 9 and 10.
- R. M. Neal and G. E. Hinton, *A view of the EM algorithm that justifies incremental, sparse, and other variants*, in *Learning in Graphical Models*, edited by M. I. Jordan (Kluwer, 1998).
- D. M. Blei, A. Kucukelbir and J. D. McAuliffe, *Variational inference: a review for statisticians*, J. Am. Stat. Assoc. **112**, 859 (2017).
- D. P. Kingma and M. Welling, *Auto-encoding variational Bayes*, arXiv:1312.6114 (2013).
- M. S. Shell, *The relative entropy is fundamental to multiscale and inverse thermodynamic problems*, J. Chem. Phys. **129**, 144108 (2008).
