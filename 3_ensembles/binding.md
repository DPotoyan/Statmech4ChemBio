---
kernelspec:
  name: python3
  display_name: Python 3
---

# Binding and Cooperativity

[Slides for this lecture](https://dpotoyan.github.io/Statmech4ChemBio/slides/3_ensembles/binding.html)

:::{admonition} **What you will learn**

- Why a macromolecule with binding sites is a small **open system**, and why its **binding polynomial** is a grand partition function.
- How the binding curve and the **fluctuations** in the number of bound ligands follow from the polynomial by differentiation.
- One site and many independent sites: the **dissociation constant** as a Boltzmann factor, statistical factors, and why independent sites never give a sigmoidal curve.
- **Cooperativity**: interacting sites, the **Hill coefficient** as a measure of fluctuations, and the **Monod–Wyman–Changeux** model of allostery.
- Cooperativity along a chain: the **helix–coil transition**, solved with a 2×2 transfer matrix.
- **Two-state folding** as the all-or-none limit, and what a melting curve and a heat capacity peak measure.

:::

## A macromolecule is a small open system

A protein with $n$ binding sites, sitting in a solution of ligand X, exchanges ligand molecules with that solution. This is the situation of the [open systems lecture](npt.md): the protein is the system, the solution is a reservoir of particles, and the reservoir fixes the temperature and the chemical potential $\mu$ of the ligand. The [adsorption model](npt.md) of that lecture had one site per patch of surface. Here the sites sit together on one molecule, and that will make all the difference once they start to influence each other.

The states of the system are its **ligation states**: which sites are occupied. A state $s$ with $N_s$ ligands bound and energy $E_s$ has the grand canonical weight $e^{-\beta (E_s - \mu N_s)}$. Collecting the states with the same number bound gives the grand partition function of one molecule,

$$
\Xi = \sum_{s} e^{-\beta (E_s - \mu N_s)} = \sum_{N=0}^{n} Z_N\, e^{\beta \mu N},
$$

where $Z_N$ is the canonical partition function of the molecule with exactly $N$ ligands on it. In a dilute solution the chemical potential of the ligand depends on its concentration $x = [\mathrm{X}]$ in the same way as for the ideal gas,

$$
\mu = \mu^\circ + k_B T \ln \frac{x}{c^\circ},
$$

with $c^\circ = 1$ M the standard concentration. So $e^{\beta\mu}$ is proportional to $x$, and $\Xi$ is a polynomial in the ligand concentration:

:::{important} **The binding polynomial**

$$
\Xi(x) = \sum_{N=0}^{n} w_N\, x^N, \qquad w_0 = 1, \qquad p_N = \frac{w_N\, x^N}{\Xi}
$$

$w_N x^N$ is the statistical weight of all states with $N$ ligands bound, relative to the empty molecule, and $p_N$ is the probability of finding $N$ bound.
:::

A model of binding is a list of $n$ numbers $w_1, \dots, w_n$. Everything that a binding experiment measures follows from them by differentiation, exactly as for the particle number in the grand canonical ensemble. Because $\partial / \partial(\beta\mu) = \partial / \partial \ln x$,

:::{important} **Binding curve and fluctuations**

$$
\langle N \rangle = \frac{\partial \ln \Xi}{\partial \ln x}, \qquad
\sigma_N^2 = \langle N^2 \rangle - \langle N \rangle^2 = \frac{\partial \langle N \rangle}{\partial \ln x}
$$

:::

The first relation is the **binding curve**, the average number bound against concentration. The second says that the slope of the binding curve on a logarithmic concentration axis *is* the variance of the number bound. It is the same fluctuation–response relation that tied number fluctuations to the compressibility. A titration measures fluctuations.

| Open systems lecture | This lecture |
|:--|:--|
| System: a volume of gas, or a surface site | One macromolecule |
| Reservoir sets $\mu$ | Free ligand at concentration $x$ sets $\mu = \mu^\circ + k_BT \ln (x/c^\circ)$ |
| Grand partition function $\Xi = \sum_N Z_N\, e^{\beta\mu N}$ | Binding polynomial $\Xi(x) = \sum_N w_N x^N$ |
| $\langle N \rangle = \partial \ln \Xi / \partial (\beta\mu)$ | Binding curve $\langle N \rangle = \partial \ln \Xi / \partial \ln x$ |
| $\sigma_N^2 = \partial \langle N \rangle / \partial (\beta\mu)$ | Slope of the binding curve on a log axis |

Treating one molecule as the whole system is legitimate as long as the macromolecules are dilute and do not interact with each other. $M$ of them then have $\Xi_{\rm total} = \Xi^M$, just as $N$ independent adsorption sites did.

The whole lecture uses one short function. It takes the list of weights and returns the mean, the variance and the probabilities of the ligation states.

```{code-cell} python
import numpy as np
import matplotlib.pyplot as plt
from math import comb
from itertools import product

def binding_stats(w, x):
    """Number bound to one molecule with binding polynomial Xi(x) = sum_N w[N] x**N.

    Returns the mean <N>, the variance of N, and the probabilities p[..., N] of the ligation states."""
    w, x = np.asarray(w, float), np.asarray(x, float)
    N = np.arange(len(w))
    terms = w * x[..., None] ** N                  # statistical weight of each ligation state
    p = terms / terms.sum(axis=-1, keepdims=True)
    mean = (p * N).sum(axis=-1)
    return mean, (p * N**2).sum(axis=-1) - mean**2, p
```

Before using it, check the two boxed relations on a polynomial with arbitrary weights, by differentiating numerically.

```{code-cell} python
w = np.array([1.0, 3.0, 0.5, 7.0, 2.0])            # any positive numbers will do
x = np.logspace(-2, 2, 9)
h = 1e-5                                           # step in ln x

lnXi = lambda x: np.log(np.polyval(w[::-1], x))
mean, var, _ = binding_stats(w, x)
mean_from_Xi = (lnXi(x * np.exp(h)) - lnXi(x * np.exp(-h))) / (2 * h)
slope = (binding_stats(w, x * np.exp(h))[0] - binding_stats(w, x * np.exp(-h))[0]) / (2 * h)

print("largest error in <N> = d ln Xi / d ln x :", np.abs(mean - mean_from_Xi).max())
print("largest error in var = d <N> / d ln x   :", np.abs(var - slope).max())
```

## One site

With a single site there are two states, empty and occupied, and one weight. Write it as $w_1 = 1/K_d$:

$$
\Xi = 1 + \frac{x}{K_d}, \qquad \theta = \langle N \rangle = \frac{x}{K_d + x} .
$$

This is the **Langmuir isotherm** of the [adsorption model](npt.md), with concentration in place of pressure. Biochemists call it a hyperbolic binding curve. $K_d$, the **dissociation constant**, is the ligand concentration at which the site is occupied half of the time.

### The dissociation constant is a Boltzmann factor

In the adsorption model the weight of the occupied state was $e^{-\beta(\epsilon - \mu)}$. With $\mu = \mu^\circ + k_BT \ln (x/c^\circ)$ this is $(x/c^\circ)\, e^{-\beta(\epsilon - \mu^\circ)}$, and comparing with $x / K_d$ gives

$$
K_d = c^\circ\, e^{\beta \Delta G^\circ}, \qquad \Delta G^\circ = \epsilon - \mu^\circ = k_B T \ln \frac{K_d}{c^\circ} .
$$

$\Delta G^\circ$ is the **standard free energy of binding**: the free energy change when one ligand is taken out of a 1 M solution and placed on the site. It is negative for any $K_d$ below 1 M. On the surface the same combination appeared as $p_0\, e^{\beta\epsilon}$. Here $\epsilon$ is itself a free energy, since it includes everything the ligand, the site and the solvent do when they meet.

```{code-cell} python
R, T = 8.314462618e-3, 298.15                      # kJ/(mol K), K
print(f"RT = {R * T:.3f} kJ/mol;  one factor of 10 in K_d is RT ln 10 = {R * T * np.log(10):.2f} kJ/mol")
for name, Kd in [("millimolar", 1e-3), ("micromolar", 1e-6), ("nanomolar", 1e-9), ("picomolar", 1e-12)]:
    print(f"K_d = 1 {name:10s}  dG = RT ln(K_d / 1 M) = {R * T * np.log(Kd):6.1f} kJ/mol = {np.log(Kd):6.1f} k_BT")
```

A tight, nanomolar complex is held together by about $20\,k_BT$, the strength of a handful of hydrogen bonds.

:::{admonition} **What the standard state does**
:class: note

$K_d$ has units of concentration, and a Boltzmann factor has none. The standard concentration $c^\circ$ makes up the difference, so the number $\Delta G^\circ$ depends on the convention $c^\circ = 1$ M. What does not depend on it is the free energy of binding at the actual concentration,

$$
\Delta G = \Delta G^\circ - k_B T \ln \frac{x}{c^\circ} = k_B T \ln \frac{K_d}{x} .
$$

The second term is the entropy the ligand gives up when it leaves a solution of concentration $x$. The more dilute the solution, the larger that loss, and at $x < K_d$ it wins: every complex falls apart on sufficient dilution.
:::

```{code-cell} python
:tags: [hide-input]
# fig: bd_isotherm
# One site: the same hyperbola on a linear and on a logarithmic concentration axis
fig, ax = plt.subplots(ncols=2, figsize=(10.5, 3.6))

x = np.linspace(0, 10, 400)
ax[0].plot(x, x / (1 + x), color='#107895', lw=2.4)
ax[0].plot([0, 1, 1], [0.5, 0.5, 0], color='gray', ls='--', lw=1)
ax[0].plot(x[:60], x[:60], color='crimson', ls=':', lw=1.4)
ax[0].text(1.25, 0.86, r'initial slope $1/K_d$', color='crimson', fontsize=10)
ax[0].text(1.15, 0.03, r'$x = K_d$', color='gray', fontsize=10)
ax[0].set(xlabel=r'ligand concentration $x / K_d$', ylabel=r'occupancy $\theta$', ylim=(0, 1.02), xlim=(0, 10),
          title='linear axis: a hyperbola')

x = np.logspace(-3, 3, 400)
ax[1].semilogx(x, x / (1 + x), color='#107895', lw=2.4)
for xx, th in [(1 / 9, 0.1), (9, 0.9)]:
    ax[1].plot([1e-3, xx, xx], [th, th, 0], color='gray', ls='--', lw=1)
ax[1].annotate('', xy=(9, 0.04), xytext=(1 / 9, 0.04), arrowprops=dict(arrowstyle='<->', color='crimson'))
ax[1].text(1, 0.07, '81-fold', color='crimson', ha='center', fontsize=10)
ax[1].set(xlabel=r'ligand concentration $x / K_d$', ylim=(0, 1.02), xlim=(1e-3, 1e3), title='logarithmic axis: 10% to 90% takes 81-fold')
for a in ax:
    a.grid(alpha=0.25)
plt.tight_layout()
plt.show()
```

Two features of this curve are the yardstick for everything that follows.

- On a linear axis it is **concave** everywhere: it starts with its largest slope and bends over.
- On a logarithmic axis it is a fixed S-shape. Going from 10% to 90% occupancy takes an **81-fold** increase in concentration, because $\theta / (1 - \theta) = x / K_d$ must go from $1/9$ to $9$. A single site cannot switch more sharply than that.

## Many independent sites

Give the molecule $n$ identical sites that do not influence each other. Each site has its own factor $1 + x/K$, and the factors multiply:

$$
\Xi = \left(1 + \frac{x}{K}\right)^{n} = \sum_{N=0}^{n} \binom{n}{N} \left(\frac{x}{K}\right)^{N} .
$$

The weights are $w_N = \binom{n}{N} K^{-N}$: there are $\binom{n}{N}$ ways to place $N$ ligands on $n$ sites. The fraction of sites filled is

$$
Y = \frac{\langle N \rangle}{n} = \frac{x}{K + x},
$$

the one-site curve again. More sites carry more ligand, and they do not switch any more sharply.

### Statistical factors

An experiment that counts ligands per molecule sees the **stepwise** constants for adding the $N$-th ligand, $K_N = [\mathrm{PX}_{N-1}][\mathrm{X}] / [\mathrm{PX}_N] = w_{N-1} / w_N$. For independent sites

$$
K_N = \frac{N}{n - N + 1}\, K .
$$

```{code-cell} python
n = 4
print("stepwise dissociation constants of four identical independent sites, in units of the site constant K:")
print("  ", ",  ".join(f"K_{N} = {comb(n, N - 1) / comb(n, N):.3f}" for N in range(1, n + 1)))
```

The first ligand appears to bind 16 times more tightly than the fourth. Nothing about the sites has changed. The first ligand has four empty sites to choose from and one way to leave, and the last has one site to choose and four ways to leave. These ratios are **statistical factors**, pure counting, and they must be divided out before any difference between stepwise constants is read as an interaction.

### Independent sites are never sigmoidal

Now let the sites be independent and different, with constants $K_1, \dots, K_n$. The polynomial is a product, $\Xi = \prod_j (1 + x/K_j)$, and the binding curve is a sum of one-site curves:

$$
\langle N \rangle = \sum_{j=1}^{n} \theta_j, \qquad \theta_j = \frac{x}{K_j + x}, \qquad \sigma_N^2 = \sum_{j=1}^{n} \theta_j (1 - \theta_j) .
$$

A sum of concave functions is concave. So **no arrangement of independent sites gives a curve that starts flat and then turns upward** on a linear concentration axis. Different sites make the transition broader than the 81-fold of a single site, never narrower. The variance says the same thing: independent sites fluctuate independently, and the variance of the number bound is at most that of $n$ fair coins, $n/4$.

```{code-cell} python
:tags: [hide-input]
# fig: bd_independent
# Independent sites: identical sites repeat the one-site curve, different sites broaden it
x = np.logspace(-3.5, 3.5, 500)
K_diff = np.array([0.03, 0.3, 3.0, 30.0])                     # four different sites, geometric mean 1
w_same = [comb(4, N) for N in range(5)]
w_diff = np.poly(-1 / K_diff)[::-1] / np.poly(-1 / K_diff)[-1]   # coefficients of prod_j (1 + x / K_j)

fig, ax = plt.subplots(ncols=2, figsize=(10.5, 3.7))
Y1 = x / (1 + x)
Ys = binding_stats(w_same, x)[0] / 4
Yd = binding_stats(w_diff, x)[0] / 4
ax[0].semilogx(x, Y1, color='k', lw=2.2, label='one site')
ax[0].semilogx(x[::18], Ys[::18], 'o', color='#107895', ms=5, label='four identical sites')
ax[0].semilogx(x, Yd, color='#e07b00', lw=2.2, label='four different sites')
ax[0].set(xlabel=r'ligand concentration $x / K$', ylabel=r'fraction of sites filled $Y$', xlim=(x[0], x[-1]), ylim=(0, 1.02),
          title=r'different sites: $K_j / K$ = 0.03, 0.3, 3, 30')
ax[0].legend(fontsize=9, loc='upper left')

for Y, c, lab in [(Y1, 'k', 'one site or four identical: slope 1'), (Yd, '#e07b00', 'four different sites: slope below 1')]:
    ax[1].plot(np.log10(x), np.log10(Y / (1 - Y)), color=c, lw=2.2, label=lab)
ax[1].set(xlabel=r'$\log_{10}(x / K)$', ylabel=r'$\log_{10}[Y / (1 - Y)]$', xlim=(-3.5, 3.5), ylim=(-3.5, 3.5),
          title='Hill plot')
ax[1].legend(fontsize=9, loc='upper left')
for a in ax:
    a.grid(alpha=0.25)
plt.tight_layout()
plt.show()
```

The right panel is a **Hill plot**, $\log[Y/(1-Y)]$ against $\log x$. For one site it is a straight line of slope 1, since $Y/(1-Y) = x/K$. The next section shows that its slope measures the fluctuations, and that only interacting sites can push it above 1.

## Cooperativity

Real binding curves are often steeper than the 81-fold rule allows. Hemoglobin goes from 10% to 90% oxygen saturation over roughly a 5-fold change in oxygen pressure. The sites must be influencing each other: binding at one site changes the free energy of binding at another. This is **cooperativity**.

### Two sites that talk to each other

The smallest model has two identical sites with constant $K$ and an **interaction free energy** $\Delta g$ that is gained only when both are occupied. With $y = x/K$ and $\omega = e^{-\beta \Delta g}$,

$$
\Xi = 1 + 2y + \omega\, y^2 .
$$

The three terms are the empty molecule, the two singly occupied states, and the doubly occupied state with its extra Boltzmann factor. $\omega = 1$ recovers independent sites, $(1 + y)^2$. $\omega > 1$ is **positive cooperativity** (the second ligand binds more tightly than the first) and $\omega < 1$ is negative cooperativity. Differentiating,

$$
Y = \frac{\langle N \rangle}{2} = \frac{y + \omega y^2}{1 + 2y + \omega y^2} .
$$

Half saturation is at $y = 1/\sqrt{\omega}$, where the empty and the full molecule have equal weight. At that point the three ligation states have probabilities

$$
p_0 = p_2 = \frac{1}{2}\,\frac{\sqrt{\omega}}{1 + \sqrt{\omega}}, \qquad p_1 = \frac{1}{1 + \sqrt{\omega}} .
$$

As $\omega$ grows the half-filled intermediate disappears. At half saturation the *average* molecule carries one ligand, and almost no molecule actually does: half of them are empty and half are full.

```{code-cell} python
:tags: [hide-input]
# fig: bd_two_site
# Two interacting sites: binding curves, the vanishing intermediate, and the Hill coefficient
omegas = [0.1, 1, 10, 100]
colors = ['#6c757d', 'k', '#107895', '#C8102E']
fig, ax = plt.subplots(ncols=3, figsize=(12.5, 3.7))

s = np.linspace(0, 4, 400)                                    # concentration in units of the half-saturation point
for om, c in zip(omegas, colors):
    Y = binding_stats([1, 2, om], s / np.sqrt(om))[0] / 2
    ax[0].plot(s, Y, color=c, lw=2.2, label=rf'$\omega$ = {om:g}')
ax[0].set(xlabel=r'ligand concentration $x / x_{1/2}$', ylabel=r'fraction of sites filled $Y$', xlim=(0, 4), ylim=(0, 1.02))
ax[0].legend(fontsize=9, title='interaction', title_fontsize=9)

y = np.logspace(-3.5, 2.5, 500)
for om, ls in [(1, '--'), (100, '-')]:
    p = binding_stats([1, 2, om], y)[2]
    for N, c in zip(range(3), ['#6c757d', '#e07b00', '#107895']):
        ax[1].semilogx(y, p[:, N], color=c, ls=ls, lw=2, label=f'{N} bound' if om == 100 else None)
ax[1].set(xlabel=r'ligand concentration $x / K$', ylabel='probability', xlim=(y[0], y[-1]), ylim=(0, 1.02),
          title=r'solid: $\omega = 100$, dashed: $\omega = 1$', )
ax[1].legend(fontsize=9, loc='center left')

lw = np.linspace(-4, 8, 200)
ax[2].plot(lw, 2 * np.exp(lw / 2) / (1 + np.exp(lw / 2)), color='k', lw=2.2, label=r'$2\sqrt{\omega}/(1 + \sqrt{\omega})$')
h = 1e-5
for lnw in np.arange(-4, 8.1, 1.5):                          # slope of the Hill plot at half saturation, by finite difference
    om = np.exp(lnw)
    lo = lambda yy: np.log(yy * (1 + om * yy) / (1 + yy))     # ln[Y / (1 - Y)] of the two-site model
    y0 = 1 / np.sqrt(om)
    ax[2].plot(lnw, (lo(y0 * np.exp(h)) - lo(y0 * np.exp(-h))) / (2 * h), 'o', color='#C8102E', ms=6)
ax[2].axhline(1, color='gray', ls='--', lw=1); ax[2].axhline(2, color='gray', ls=':', lw=1)
ax[2].set(xlabel=r'interaction $-\Delta g / k_B T = \ln \omega$', ylabel='Hill coefficient at half saturation', ylim=(0, 2.15))
ax[2].legend(fontsize=9, loc='lower right')
for a in ax:
    a.grid(alpha=0.25)
plt.tight_layout()
plt.show()
```

The left panel is drawn on a linear axis. The curves with $\omega > 2$ start flat and turn upward: they are **sigmoidal**, the shape that independent sites cannot produce. (Expanding at small concentration gives $Y \approx y + (\omega - 2)\, y^2$, so the curvature at the origin changes sign at $\omega = 2$. Between 1 and 2 the sites cooperate without an inflection point, which is why the Hill plot and not the eye is the test.)

### The Hill coefficient is a fluctuation

The **Hill coefficient** is the slope of the Hill plot,

$$
n_H = \frac{d \ln [Y/(1-Y)]}{d \ln x} = \frac{1}{Y(1-Y)}\,\frac{dY}{d \ln x} .
$$

Since $dY/d\ln x = \sigma_N^2 / n$ by the fluctuation relation, this is

:::{important} **Hill coefficient**

$$
n_H = \frac{\sigma_N^2}{n\, Y (1 - Y)}
$$

the variance of the number bound, divided by the variance $n\,Y(1-Y)$ that $n$ independent identical sites would have at the same saturation.
:::

Read this way the Hill coefficient needs no model.

- $n_H = 1$: the sites fluctuate as independent coins.
- $n_H > 1$: the sites fill and empty **together**, so the number bound fluctuates more than for independent sites. This is positive cooperativity.
- $n_H < 1$: the number bound fluctuates less. Either the sites oppose each other (negative cooperativity) or they are simply different, as in the figure above. A binding curve alone cannot tell these two apart.

For the two-site model at half saturation, $\sigma_N^2 = 1 - p_1$ and $n\,Y(1-Y) = 1/2$, so

$$
n_H = 2\,(1 - p_1) = \frac{2\sqrt{\omega}}{1 + \sqrt{\omega}},
$$

the curve in the right panel. It is twice the probability that the molecule is *not* in the intermediate state.

**The Hill coefficient cannot exceed the number of sites.** $N$ lies between 0 and $n$. Among all distributions on that interval with mean $nY$, the one with the largest variance puts all its weight on the two ends: $N = n$ with probability $Y$ and $N = 0$ otherwise. Its variance is $n^2\, Y(1-Y)$, so

$$
1 \le n_H \le n \quad \text{for positive cooperativity},
$$

with $n_H = n$ only if partly filled molecules never occur. That all-or-none molecule has the polynomial $\Xi = 1 + (x/K)^n$ and the binding curve

$$
Y = \frac{x^n}{K^n + x^n},
$$

the **Hill equation**. Hill proposed it in 1910 for hemoglobin as an empirical fit. Statistical mechanics identifies it as a limit: the interaction is so strong that the molecule has only two states.

```{code-cell} python
:tags: [hide-input]
# fig: bd_hill
# Four sites with increasing interaction between every pair of bound ligands, up to the all-or-none limit
n = 4
models = [(r'independent, $\omega = 1$', [comb(n, N) for N in range(n + 1)], 'k'),
          (r'pairwise $\omega = 3$', [comb(n, N) * 3.0 ** (N * (N - 1) / 2) for N in range(n + 1)], '#107895'),
          (r'pairwise $\omega = 30$', [comb(n, N) * 30.0 ** (N * (N - 1) / 2) for N in range(n + 1)], '#e07b00'),
          ('all or none (Hill equation)', [1, 0, 0, 0, 1], '#C8102E')]

fig, ax = plt.subplots(ncols=2, figsize=(10.8, 3.8))
u = np.logspace(-2.2, 2.2, 600)
for lab, w, c in models:
    w = np.asarray(w, float)
    x_half = w[-1] ** (-1 / n)                                # these polynomials are symmetric: half saturation where w_n x^n = 1
    mean, var, _ = binding_stats(w, u * x_half)
    Y = mean / n
    ax[0].plot(np.log10(u), np.log10(Y / (1 - Y)), color=c, lw=2.2, label=lab)
    ax[1].plot(Y, var / (n * Y * (1 - Y)), color=c, lw=2.2)
ax[0].set(xlabel=r'$\log_{10}(x / x_{1/2})$', ylabel=r'$\log_{10}[Y / (1 - Y)]$', xlim=(-2.2, 2.2), ylim=(-4, 4), title='Hill plot')
ax[0].legend(fontsize=9, loc='upper left')
ax[1].axhline(n, color='gray', ls=':', lw=1.2); ax[1].text(0.02, n + 0.12, 'limit: number of sites', color='gray', fontsize=9)
ax[1].axhline(1, color='gray', ls='--', lw=1)
ax[1].set(xlabel=r'fraction of sites filled $Y$', ylabel=r'$n_H = \sigma_N^2 / [\,n\,Y(1-Y)\,]$', xlim=(0, 1), ylim=(0, 4.6),
          title='Hill coefficient along the curve')
for a in ax:
    a.grid(alpha=0.25)
plt.tight_layout()
plt.show()
```

In the model drawn here every pair of bound ligands gains the same interaction, $w_N = \binom{4}{N}\, \omega^{N(N-1)/2} K^{-N}$. The Hill plot of an interacting molecule is not a straight line. At very low and very high concentration it has slope 1, because the first ligand to arrive and the last to leave have nobody to cooperate with. The slope is largest near half saturation, and that maximum is what is quoted as *the* Hill coefficient. It is an effective number of sites that switch as a unit.

## Allostery: the Monod–Wyman–Changeux model

Where does the interaction between sites come from? In hemoglobin the four oxygen sites are 25 to 40 Å apart, too far for the bound oxygens to feel each other. Monod, Wyman and Changeux proposed in 1965 that the sites communicate through the conformation of the whole protein. Their model needs only the ideas of this module.

1. The molecule has two conformations, **T** (tense) and **R** (relaxed), and all $n$ sites switch together.
2. Without ligand T is the more stable. The ratio of populations is the **allosteric constant** $L = p_{T_0} / p_{R_0} = e^{-\beta (G_T - G_R)} > 1$.
3. Within either conformation the sites are identical and independent. R binds ligand tightly, with dissociation constant $K_R$, and T binds weakly, with $K_T = K_R / c$ and $c < 1$.

The partition function is a sum over the two conformations, and within each it is the independent-site polynomial. With $\alpha = x / K_R$,

:::{important} **MWC binding polynomial**

$$
\Xi = \underbrace{(1 + \alpha)^n}_{\text{R}} \; + \; \underbrace{L\,(1 + c\,\alpha)^n}_{\text{T}}
$$

$$
Y = \frac{\alpha\,(1 + \alpha)^{n-1} + L\,c\,\alpha\,(1 + c\,\alpha)^{n-1}}{(1 + \alpha)^n + L\,(1 + c\,\alpha)^n},
\qquad
p_R = \frac{(1 + \alpha)^n}{(1 + \alpha)^n + L\,(1 + c\,\alpha)^n}
$$

:::

Neither conformation is cooperative on its own. The cooperativity is in the sum. A molecule with $N$ ligands bound is found in the two conformations with odds

$$
\frac{p(R, N)}{p(T, N)} = \frac{1}{L\, c^{N}} ,
$$

so **each ligand that binds multiplies the odds of R by $1/c$**, a free energy of $k_BT \ln(1/c)$ per ligand in favor of R. The first ligands bind to the weak T form, each one tips the balance, and once the molecule has switched the remaining sites are the strong ones. For the molecule to start in T and end in R the model needs

$$
L \gg 1 \qquad \text{and} \qquad L\, c^{n} \ll 1 .
$$

### Hemoglobin against myoglobin

Myoglobin stores oxygen in muscle and has one binding site. Hemoglobin carries oxygen in blood and has four. The code below compares a one-site curve with an MWC curve for $n = 4$, $L = 10^4$ and $c = 0.01$. These values are illustrative, of the size quoted for hemoglobin, and $K_R$ is set so that half saturation falls at 26 torr of oxygen. With $c = 0.01$ each oxygen favors R by $\ln 100 = 4.6\,k_BT$, and $L = 10^4 = e^{9.2}$ is paid off by exactly two of them.

```{code-cell} python
def mwc_weights(n, L, c):
    """Weights of the MWC binding polynomial in alpha = x / K_R: both conformations with N ligands bound."""
    return np.array([comb(n, N) * (1 + L * c**N) for N in range(n + 1)])

n, L, c = 4, 1e4, 0.01
w_hb = mwc_weights(n, L, c)

# half saturation in units of K_R, by bisection on a log scale; then fix K_R from P50 = 26 torr
lo, hi = -3.0, 6.0
for _ in range(60):
    mid = 0.5 * (lo + hi)
    lo, hi = (mid, hi) if binding_stats(w_hb, 10.0**mid)[0] < n / 2 else (lo, mid)
a50 = 10.0**lo
P50_hb, P50_mb = 26.0, 2.8                                    # torr
K_R = P50_hb / a50

pO2 = np.array([30.0, 100.0])                                 # working tissue and lungs, torr
Y_hb = binding_stats(w_hb, pO2 / K_R)[0] / n
Y_hyp = pO2 / (P50_hb + pO2)                                  # one site with the same P50 as hemoglobin
Y_mb = pO2 / (P50_mb + pO2)
mean, var, _ = binding_stats(w_hb, a50)
print(f"half saturation at alpha = {a50:.2f}, so K_R = {K_R:.2f} torr and K_T = {K_R / c:.0f} torr")
print(f"Hill coefficient at half saturation: {var / (n * 0.25):.2f}")
print(f"saturation at 30 and 100 torr, and the fraction delivered between them:")
for name, Y in [("MWC, four sites", Y_hb), ("one site, P50 = 26 torr", Y_hyp), ("one site, P50 = 2.8 torr", Y_mb)]:
    print(f"   {name:26s} {Y[0]:.2f}  {Y[1]:.2f}   delivered {Y[1] - Y[0]:.2f}")
```

```{code-cell} python
:tags: [hide-input]
# fig: bd_mwc
# Oxygen binding: a four-site MWC molecule against one-site binders, and the T to R switch behind it
p = np.linspace(0.01, 120, 600)
mean, var, prob = binding_stats(w_hb, p / K_R)
alpha = p / K_R
pR = (1 + alpha)**n / ((1 + alpha)**n + L * (1 + c * alpha)**n)

fig, ax = plt.subplots(ncols=2, figsize=(11, 3.9))
ax[0].axvspan(20, 40, color='#e07b00', alpha=0.12); ax[0].axvspan(90, 105, color='#107895', alpha=0.12)
ax[0].text(30, 1.04, 'tissue', ha='center', color='#e07b00', fontsize=10); ax[0].text(97.5, 1.04, 'lungs', ha='center', color='#107895', fontsize=10)
ax[0].plot(p, mean / n, color='#C8102E', lw=2.6, label='four sites, MWC (hemoglobin-like)')
ax[0].plot(p, p / (P50_mb + p), color='k', lw=2, label='one site, $P_{50}$ = 2.8 torr (myoglobin-like)')
ax[0].plot(p, p / (P50_hb + p), color='gray', lw=1.8, ls='--', label='one site, $P_{50}$ = 26 torr')
ax[0].set(xlabel='oxygen pressure (torr)', ylabel=r'fraction of sites filled $Y$', xlim=(0, 120), ylim=(0, 1.12))
ax[0].legend(fontsize=9, loc='lower right')

ax[1].plot(p, pR, color='#107895', lw=2.4, label='molecules in R')
for N, col in zip(range(n + 1), plt.cm.copper(np.linspace(0.05, 0.9, n + 1))):
    ax[1].plot(p, prob[:, N], color=col, lw=1.6, label=f'{N} bound')
ax[1].set(xlabel='oxygen pressure (torr)', ylabel='probability', xlim=(0, 120), ylim=(0, 1.02))
ax[1].legend(fontsize=9, loc='center right', ncol=2)
for a in ax:
    a.grid(alpha=0.25)
plt.tight_layout()
plt.show()
```

The sigmoidal curve is what makes hemoglobin a transport protein. It is nearly full in the lungs and gives up a third of its oxygen at the pressure of working tissue. A one-site binder with the same midpoint delivers less, and one as tight as myoglobin holds on to almost everything, which is right for a store. The right panel shows the mechanism. The population switches from T to R over the same narrow range of pressure, and the molecules with one, two or three oxygens are never more than a minority.

The MWC model is not the only one. In the sequential model of Koshland, Némethy and Filmer each subunit changes conformation as its own site fills, and neighbors interact, which is closer to the two-site model above. Both are binding polynomials, and both are tested the same way: against the full set of ligation-state populations.

### The fluctuations behind the Hill coefficient

The statement $n_H = \sigma_N^2 / [n\,Y(1-Y)]$ can be seen directly by looking at individual molecules. The cell below draws the number bound for 20 000 molecules from the exact probabilities, once for four independent sites and once for the MWC molecule, both at half saturation.

```{code-cell} python
rng = np.random.default_rng(3)
M = 20_000
w_ind = np.array([comb(n, N) for N in range(n + 1)], float)

def sample_bound(w, x, M):
    """Number of ligands on each of M molecules, drawn from the ligation-state probabilities."""
    p = binding_stats(w, x)[2]
    return rng.choice(len(w), size=M, p=p)

N_ind = sample_bound(w_ind, 1.0, M)                # independent sites are half filled at x = K
N_mwc = sample_bound(w_hb, a50, M)                 # the MWC molecule is half filled at alpha = a50
for name, N in [("independent", N_ind), ("MWC", N_mwc)]:
    print(f"{name:12s} mean {N.mean():.3f}   variance {N.var():.3f}   variance / (n/4) = {N.var() / (n / 4):.2f}")
```

```{code-cell} python
:tags: [hide-input]
# fig: bd_occupancy
# Sampled molecules: the distribution of the number bound at half saturation, and the variance along the binding curve
fig, ax = plt.subplots(ncols=2, figsize=(11, 3.8))
Ns = np.arange(n + 1)
for k, (name, Nsam, w, x0, col) in enumerate([('independent sites', N_ind, w_ind, 1.0, '#6c757d'), ('MWC', N_mwc, w_hb, a50, '#C8102E')]):
    counts = np.bincount(Nsam, minlength=n + 1) / M
    ax[0].bar(Ns + (k - 0.5) * 0.38, counts, width=0.36, color=col, alpha=0.75, label=f'{name}: sampled')
    ax[0].plot(Ns + (k - 0.5) * 0.38, binding_stats(w, x0)[2], 'k_', ms=14, mew=2)
ax[0].plot([], [], 'k_', ms=12, mew=2, label='exact probabilities')
ax[0].set(xlabel='ligands bound to one molecule, $N$', ylabel='fraction of molecules', title='at half saturation', xticks=Ns, ylim=(0, 0.62))
ax[0].legend(fontsize=9, loc='upper center')

u = np.logspace(-1.5, 1.5, 13)                     # concentration relative to the half-saturation point
grid = np.logspace(-1.7, 1.7, 300)
for name, w, x0, col in [('independent sites', w_ind, 1.0, '#6c757d'), ('MWC', w_hb, a50, '#C8102E')]:
    mean, var, _ = binding_stats(w, grid * x0)
    Yg = mean / n
    ax[1].semilogx(grid, var / (n * Yg * (1 - Yg)), color=col, lw=2.2, label=f'{name}: slope of the Hill plot')
    est = []
    for uu in u:
        Nsam = sample_bound(w, uu * x0, M)
        Ys = Nsam.mean() / n
        est.append(Nsam.var() / (n * Ys * (1 - Ys)))
    ax[1].semilogx(u, est, 'o', color=col, ms=6, mfc='white', mew=1.8)
ax[1].plot([], [], 'o', color='k', mfc='white', mew=1.8, label='variance of sampled molecules')
ax[1].set(xlabel=r'ligand concentration $x / x_{1/2}$', ylabel=r'$\sigma_N^2 / [\,n\,Y(1-Y)\,]$', ylim=(0, 4.6), xlim=(grid[0], grid[-1]))
ax[1].legend(fontsize=9, loc='upper left')
for a in ax:
    a.grid(alpha=0.25)
plt.tight_layout()
plt.show()
```

Both populations are half saturated, with two ligands per molecule on average. For independent sites two is also the most common number. For the MWC molecule two is the *least* common: the population is split between nearly empty and nearly full molecules, and the variance is three times the binomial value. In the right panel the open circles are variances of sampled molecules and the lines are slopes of the Hill plot computed from the polynomial. They are the same quantity.

### Allostery is linkage

An **allosteric effector** is a second ligand, A, that binds somewhere else on the molecule and changes its affinity for X. In the MWC picture it does so by preferring one conformation. Suppose A binds to one site that exists only in the T form, with dissociation constant $K_A$. The T term of the polynomial gains a factor,

$$
\Xi(x, a) = (1 + \alpha)^n + L \left(1 + \frac{a}{K_A}\right) (1 + c\,\alpha)^n ,
$$

so the effector acts as a larger allosteric constant, $L_{\rm app} = L\,(1 + a/K_A)$. It stabilizes T, and oxygen has to pay more to switch the molecule. Protons, carbon dioxide and 2,3-bisphosphoglycerate all lower the oxygen affinity of hemoglobin in this way, which helps it unload in tissue.

There are now two ligands and two binding curves, and both are derivatives of the same function:

$$
\langle N_X \rangle = \frac{\partial \ln \Xi}{\partial \ln x}, \qquad \langle N_A \rangle = \frac{\partial \ln \Xi}{\partial \ln a} .
$$

Differentiating once more, in the other variable, gives the same mixed second derivative from either side:

:::{important} **Linkage relation**

$$
\left(\frac{\partial \langle N_X \rangle}{\partial \ln a}\right)_{x} = \left(\frac{\partial \langle N_A \rangle}{\partial \ln x}\right)_{a} = \mathrm{cov}(N_X, N_A)
$$

:::

If A pushes X off the protein, then X pushes A off, by the same amount. The order of differentiation does not matter, the same fact that relates the second derivatives of the [thermodynamic potentials](../2_thermo/02_FreeEnergies.md) to each other, and it holds for any model. For hemoglobin it says that binding oxygen must release the effectors that inhibit oxygen binding.

```{code-cell} python
def linked(alpha, a, n=4, L=1e4, c=0.01):
    """MWC molecule with an effector that binds to one site of the T form only (a in units of K_A).

    Returns <N_X>, <N_A> and cov(N_X, N_A), from the weights of R, T without effector and T with effector."""
    wR, wT0 = (1 + alpha)**n, L * (1 + c * alpha)**n
    wT1 = wT0 * a
    Xi = wR + wT0 + wT1
    NX_R, NX_T = n * alpha / (1 + alpha), n * c * alpha / (1 + c * alpha)     # oxygen bound within each conformation
    NX = (wR * NX_R + (wT0 + wT1) * NX_T) / Xi
    NA = wT1 / Xi
    return NX, NA, wT1 * NX_T / Xi - NX * NA

def dlog(f, z, h=1e-4):
    """Derivative of f with respect to ln z, by central difference."""
    return (f(z * np.exp(h)) - f(z * np.exp(-h))) / (2 * h)

alpha_pts = np.logspace(-0.5, 2.5, 13)
a_eff = 10.0
dNX_dlna = dlog(lambda z: linked(alpha_pts, z)[0], a_eff)        # oxygen curve, differentiated in the effector
dNA_dlnx = dlog(lambda z: linked(z, a_eff)[1], alpha_pts)        # effector curve, differentiated in oxygen
cov = linked(alpha_pts, a_eff)[2]
print("largest difference between the two derivatives:", np.abs(dNX_dlna - dNA_dlnx).max())
print("largest difference between either and cov(N_X, N_A):", np.abs(dNX_dlna - cov).max())
print(f"most negative covariance: {cov.min():.3f}")
```

```{code-cell} python
:tags: [hide-input]
# fig: bd_linkage
# An effector that binds the T form shifts the oxygen curve; oxygen in turn expels the effector
p = np.linspace(0.01, 150, 600)
fig, ax = plt.subplots(ncols=2, figsize=(11, 3.8))
for a_val, col in zip([0, 3, 10, 30], ['k', '#107895', '#e07b00', '#C8102E']):
    ax[0].plot(p, linked(p / K_R, a_val)[0] / 4, color=col, lw=2.2, label=f'effector $a/K_A$ = {a_val}')
ax[0].set(xlabel='oxygen pressure (torr)', ylabel=r'fraction of oxygen sites filled $Y$', xlim=(0, 150), ylim=(0, 1.02))
ax[0].legend(fontsize=9, loc='lower right')

pg = np.logspace(-0.3, 2.6, 300) * K_R
ax[1].semilogx(pg, linked(pg / K_R, a_eff)[1], color='#e07b00', lw=2.2, label=r'effector bound, $\langle N_A \rangle$')
ax[1].semilogx(pg, linked(pg / K_R, a_eff)[2], color='k', lw=2, label=r'cov$(N_X, N_A)$ from the state probabilities')
ax[1].semilogx(alpha_pts * K_R, dNX_dlna, 'o', color='#C8102E', ms=7, mfc='white', mew=1.8, label=r'$\partial \langle N_X \rangle / \partial \ln a$')
ax[1].semilogx(alpha_pts * K_R, dNA_dlnx, 'x', color='#107895', ms=6, mew=1.8, label=r'$\partial \langle N_A \rangle / \partial \ln x$')
ax[1].axhline(0, color='gray', lw=0.8)
ax[1].set(xlabel='oxygen pressure (torr)', xlim=(pg[0], pg[-1]), ylim=(-0.85, 1.75), title=r'effector at $a / K_A = 10$')
ax[1].legend(fontsize=9, loc='upper center', ncol=2)
for a_ in ax:
    a_.grid(alpha=0.25)
plt.tight_layout()
plt.show()
```

The covariance is negative: molecules that carry the effector are T molecules, and T molecules carry less oxygen. The two derivatives, taken from two different binding curves, agree with it and with each other.

### Run it live

Set the number of sites, the allosteric constant $L$ and the affinity ratio $c$, then move the ligand concentration or press **sweep ligand**. The bottom row shows all $2(n+1)$ species, T as squares and R as circles, with areas proportional to their probabilities. Things to try: find the largest Hill slope you can for four sites; set $c = 1$; raise $L$ until the molecule can no longer switch; go to one site.

```{anywidget} ../widgets/mwc_binding.mjs
{"n": 4, "L": 10000, "c": 0.01}
```

## Cooperativity along a chain: the helix–coil transition

In the MWC model all sites talk to all others through one global switch. In a polymer the units are arranged in a line and each talks to its neighbors. The classic example is a polypeptide of $N$ residues, each of which is either in an **α-helix** (h) or in a disordered **coil** (c). Heat a helical peptide and it melts into a coil over a few degrees, far more sharply than $N$ independent residues would.

### The Zimm–Bragg model

Zimm and Bragg assigned a statistical weight to every sequence of h and c.

- A coil residue has weight 1. This is the reference.
- A helical residue has weight $s = e^{-\beta \Delta g}$, the **propagation** parameter: the free energy of adding one residue to an existing helix, where the hydrogen bond gained competes with the backbone entropy lost. $s > 1$ favors helix.
- Every uninterrupted helical stretch carries one extra factor $\sigma \ll 1$, the **nucleation** parameter. The first turn of a helix has to freeze several residues before the first hydrogen bond can form, so starting a helix costs entropy that extending it does not.

A configuration with $n_h$ helical residues in $n_{\rm seg}$ separate stretches has weight $s^{n_h} \sigma^{n_{\rm seg}}$. For example the chain `cchhhhcchhc` has weight $\sigma s^4 \cdot \sigma s^2$. The partition function is the sum over all $2^N$ sequences,

$$
Z_N = \sum_{\{h, c\}} s^{\,n_h}\, \sigma^{\,n_{\rm seg}}, \qquad \theta = \frac{\langle n_h \rangle}{N} = \frac{1}{N}\frac{\partial \ln Z_N}{\partial \ln s} .
$$

$\theta$ is the fraction of helix, the quantity that circular dichroism measures. $\ln s$ plays the role that $\ln x$ played for binding: it is the field that favors one state of each unit. With $\sigma = 1$ the residues are independent and $\theta = s/(1+s)$, the one-site isotherm once more. A small $\sigma$ couples each residue to its neighbor, because being helical is cheap only next to another helical residue.

### A 2×2 transfer matrix

The weight of a residue depends only on its own state and the state of the residue before it. So the sum over $2^N$ sequences can be built up one residue at a time. Collect the four possible weights for adding a residue in a matrix, with rows labeled by the previous residue and columns by the new one, in the order (h, c):

$$
\mathbf{M} = \begin{pmatrix} s & 1 \\ \sigma s & 1 \end{pmatrix}
\qquad
\begin{array}{ll}
\text{h after h: } s & \text{c after h: } 1 \\
\text{h after c: } \sigma s & \text{c after c: } 1
\end{array}
$$

Let the row vector $(a_h, a_c)$ hold the total weight of all chains of a given length that end in h and in c. Multiplying by $\mathbf{M}$ from the right appends one residue and updates both totals. Starting from $(0, 1)$, as if a coil residue preceded the chain, $N$ multiplications give

$$
Z_N = \begin{pmatrix} 0 & 1 \end{pmatrix} \mathbf{M}^{N} \begin{pmatrix} 1 \\ 1 \end{pmatrix} .
$$

For two residues this gives $1 + 2\sigma s + \sigma s^2$, which is the sum over cc, hc, ch and hh. For a long chain the largest eigenvalue takes over, $Z_N \approx \lambda_+^N$, with

$$
\lambda_\pm = \frac{1}{2}\left[\, 1 + s \pm \sqrt{(1 - s)^2 + 4 \sigma s}\, \right],
\qquad
\theta = \frac{\partial \ln \lambda_+}{\partial \ln s} \quad (N \to \infty) .
$$

```{code-cell} python
def zimm_bragg_Z(s, sigma, N):
    """Partition function of a chain of N residues from the transfer matrix."""
    M = np.array([[s, 1.0], [sigma * s, 1.0]])
    return np.array([0.0, 1.0]) @ np.linalg.matrix_power(M, N) @ np.array([1.0, 1.0])

def helix_fraction(s, sigma, N, h=1e-5):
    """Helix fraction (1/N) d ln Z / d ln s, by central difference."""
    return (np.log(zimm_bragg_Z(s * np.exp(h), sigma, N)) - np.log(zimm_bragg_Z(s * np.exp(-h), sigma, N))) / (2 * h * N)

def helix_fraction_long(s, sigma):
    """Helix fraction of the infinite chain, s (d lambda_+ / ds) / lambda_+."""
    D = np.sqrt((1 - s)**2 + 4 * sigma * s)
    return s * 0.5 * (1 + (s - 1 + 2 * sigma) / D) / (0.5 * (1 + s + D))

def helix_fraction_enumerated(s, sigma, N):
    """Helix fraction by summing over all 2^N sequences: 1 = helix, 0 = coil."""
    Z = nh_sum = 0.0
    for seq in product((0, 1), repeat=N):
        n_h = sum(seq)
        n_seg = sum(1 for i in range(N) if seq[i] == 1 and (i == 0 or seq[i - 1] == 0))
        wt = s**n_h * sigma**n_seg
        Z += wt; nh_sum += n_h * wt
    return nh_sum / (N * Z)

for sigma in [1.0, 1e-2]:
    for s in [0.8, 1.5]:
        print(f"sigma = {sigma:5.2f}, s = {s}:  enumeration of 2^12 sequences {helix_fraction_enumerated(s, sigma, 12):.6f}"
              f"   transfer matrix {helix_fraction(s, sigma, 12):.6f}")
```

The matrix reproduces the brute-force sum, and it works equally well for a thousand residues, where $2^{1000}$ sequences are out of reach.

```{code-cell} python
:tags: [hide-input]
# fig: bd_helix
# Helix-coil transition: the effect of the nucleation parameter, of the chain length, and the check against enumeration
s = np.logspace(-0.7, 0.7, 400)
fig, ax = plt.subplots(ncols=3, figsize=(13, 3.8))

for sigma, col in zip([1.0, 1e-2, 1e-4], ['k', '#107895', '#C8102E']):
    ax[0].semilogx(s, helix_fraction_long(s, sigma), color=col, lw=2.2, label=rf'$\sigma$ = {sigma:g}')
ax[0].set(xlabel='propagation parameter $s$', ylabel=r'helix fraction $\theta$', title=r'long chain, $N \to \infty$', xlim=(s[0], s[-1]), ylim=(0, 1.02))
ax[0].legend(fontsize=9, loc='upper left')

sigma = 1e-3
for N, col in zip([12, 30, 100, 300], plt.cm.viridis(np.linspace(0.85, 0.1, 4))):
    ax[1].semilogx(s, [helix_fraction(si, sigma, N) for si in s], color=col, lw=2, label=f'$N$ = {N}')
ax[1].semilogx(s, helix_fraction_long(s, sigma), color='k', lw=1.6, ls='--', label=r'$N \to \infty$')
ax[1].set(xlabel='propagation parameter $s$', title=r'chain length, $\sigma = 10^{-3}$', xlim=(s[0], s[-1]), ylim=(0, 1.02))
ax[1].legend(fontsize=9, loc='upper left')

s_pts = np.logspace(-0.6, 0.6, 9)
for sigma, col in zip([1.0, 1e-1, 1e-2], ['k', '#107895', '#e07b00']):
    ax[2].semilogx(s, [helix_fraction(si, sigma, 12) for si in s], color=col, lw=2, label=rf'$\sigma$ = {sigma:g}')
    ax[2].semilogx(s_pts, [helix_fraction_enumerated(si, sigma, 12) for si in s_pts], 'o', color=col, ms=6, mfc='white', mew=1.8)
ax[2].set(xlabel='propagation parameter $s$', title=r'$N = 12$: matrix (lines), all $2^{12}$ sequences (circles)', xlim=(s[0], s[-1]), ylim=(0, 1.02))
ax[2].legend(fontsize=9, loc='upper left')
for a in ax:
    a.grid(alpha=0.25)
    a.set_xticks([0.2, 0.5, 1, 2, 5]); a.set_xticklabels(['0.2', '0.5', '1', '2', '5']); a.minorticks_off()
plt.tight_layout()
plt.show()
```

### What the model says

**A small $\sigma$ sharpens the transition.** For the long chain the midpoint is at $s = 1$ for every $\sigma$, and the slope there is

$$
\left.\frac{d\theta}{d \ln s}\right|_{s = 1} = \frac{1}{4\sqrt{\sigma}} ,
$$

against $1/4$ for independent residues. The response is that of blocks of about $1/\sqrt{\sigma}$ residues switching together. The same number appears as a length: at the midpoint the average helical stretch is $1 + 1/\sqrt{\sigma}$ residues long. With $\sigma$ between $10^{-3}$ and $10^{-4}$, the range found for polypeptides, that is 30 to 100 residues.

```{code-cell} python
h = 1e-4
lam = lambda s, sigma: 0.5 * (1 + s + np.sqrt((1 - s)**2 + 4 * sigma * s))      # largest eigenvalue
for sigma in [1.0, 1e-2, 1e-3, 1e-4]:
    slope = (helix_fraction_long(np.exp(h), sigma) - helix_fraction_long(np.exp(-h), sigma)) / (2 * h)
    # helical stretches per residue, d ln lambda_+ / d ln sigma at s = 1, by central difference
    segs = (np.log(lam(1.0, sigma * np.exp(h))) - np.log(lam(1.0, sigma * np.exp(-h)))) / (2 * h)
    print(f"sigma = {sigma:7.4f}   slope at s = 1: {slope:7.3f}   1/(4 sqrt(sigma)) = {0.25 / np.sqrt(sigma):7.3f}"
          f"   mean helix length {0.5 / segs:6.1f}   1 + 1/sqrt(sigma) = {1 + 1 / np.sqrt(sigma):6.1f}")
```

**Short chains do not form helices.** A chain shorter than the cooperative length $1/\sqrt{\sigma}$ pays the nucleation penalty for a helix that is too short to earn it back. Its transition is broad and displaced to $s > 1$ (middle panel). This is why short peptides are mostly disordered in water even when the same sequence is helical inside a protein.

**There is still no phase transition.** Even for $N \to \infty$ the curve is smooth as long as $\sigma > 0$: $\lambda_+$ is a smooth function of $s$. The helix fraction jumps only in the limit $\sigma \to 0$, where the chain is all helix or all coil. The same $2 \times 2$ matrix returns as the one-dimensional Ising model in the lecture on [phase transitions](../4_ising/00_phase_transitions.md), with the same conclusion: a true phase transition needs an infinite system, and for short-range interactions it needs more than one dimension.

## Two-state folding: the cooperative limit

A small globular protein behaves as the limit that the helix–coil chain only approaches: to a good approximation the whole molecule is either folded (F) or unfolded (U), with no populated intermediates. That is the [two-state system](nve.md) of this module, with free energies in place of energies:

$$
K = \frac{p_U}{p_F} = e^{-\Delta G / RT}, \qquad \Delta G = \Delta H - T \Delta S, \qquad f_U = \frac{K}{1 + K} .
$$

$\Delta H$ and $\Delta S$ are the enthalpy and entropy of unfolding, both positive and both large. The unfolded state has higher enthalpy (broken contacts) and much higher entropy (many conformations). They cancel at the **melting temperature** $T_m = \Delta H / \Delta S$, where $f_U = 1/2$. Taking $\Delta H$ and $\Delta S$ as constants,

$$
\ln K = -\frac{\Delta H}{R} \left( \frac{1}{T} - \frac{1}{T_m} \right) .
$$

This is the same expression as $\ln s$ for a helical residue, and the same as $\ln (x/K_d)$ for a site: temperature is the field here, and $\Delta H$ sets how strongly the molecule responds to it.

**The slope gives the enthalpy.** Differentiating at the midpoint,

$$
\left.\frac{d f_U}{dT}\right|_{T_m} = \frac{\Delta H}{4 R T_m^2},
$$

so the width of the transition is about $4RT_m^2 / \Delta H$. Extracting $\Delta H$ from the temperature dependence of an equilibrium constant is the **van 't Hoff analysis**, and the result is called the van 't Hoff enthalpy. It is the enthalpy of whatever unit switches as a whole.

**The heat capacity peak is an energy fluctuation.** The mean enthalpy is $\langle H \rangle = f_U\, \Delta H$, and its temperature derivative is the excess heat capacity,

$$
C_{\rm ex} = \frac{d \langle H \rangle}{dT} = \frac{\Delta H^2\, f_U (1 - f_U)}{R T^2} = \frac{\sigma_H^2}{R T^2} .
$$

The last form is the [fluctuation formula for the heat capacity](nve.md): $f_U(1-f_U)\,\Delta H^2$ is the variance of the enthalpy of a molecule that is either at 0 or at $\Delta H$. The area under the peak is $\Delta H$ itself, measured directly as heat in a calorimeter.

```{code-cell} python
R = 8.314462618e-3                                 # kJ/(mol K)
Tm = 330.0

def two_state(T, dH, Tm):
    """Fraction unfolded and excess heat capacity (kJ/mol/K) of a two-state molecule with constant dH."""
    K = np.exp(-dH / R * (1 / T - 1 / Tm))
    f = K / (1 + K)
    return f, dH**2 * f * (1 - f) / (R * T**2)

T = np.linspace(290, 370, 1601)
for dH in [150.0, 300.0, 600.0]:
    f, C = two_state(T, dH, Tm)
    C_numeric = np.gradient(f * dH, T)             # d<H>/dT, to compare with the fluctuation formula
    area = np.sum(0.5 * (C[1:] + C[:-1]) * np.diff(T))
    print(f"dH = {dH:5.0f} kJ/mol: width 4RTm^2/dH = {4 * R * Tm**2 / dH:5.1f} K,  peak {C.max():5.1f} kJ/(mol K),"
          f"  area under the peak {area:5.1f} kJ/mol,  largest |C - d<H>/dT| = {np.abs(C - C_numeric)[5:-5].max():.1e}")
```

```{code-cell} python
:tags: [hide-input]
# fig: bd_folding
# Two-state unfolding: melting curves and heat capacity peaks for three enthalpies
fig, ax = plt.subplots(ncols=2, figsize=(11, 3.8))
for dH, col in zip([150.0, 300.0, 600.0], ['#6c757d', '#107895', '#C8102E']):
    f, C = two_state(T, dH, Tm)
    ax[0].plot(T, f, color=col, lw=2.2, label=rf'$\Delta H$ = {dH:.0f} kJ/mol')
    ax[1].plot(T, C, color=col, lw=2.2)
    ax[1].plot(T[::80], np.gradient(f * dH, T)[::80], 'o', color=col, ms=5, mfc='white', mew=1.5)
dH = 300.0
tt = np.array([Tm - 7, Tm + 7])
ax[0].plot(tt, 0.5 + dH / (4 * R * Tm**2) * (tt - Tm), color='k', ls='--', lw=1.4)
ax[0].text(Tm + 8, 0.42, r'slope $\Delta H / 4RT_m^2$', fontsize=10)
ax[0].set(xlabel='temperature (K)', ylabel=r'fraction unfolded $f_U$', xlim=(290, 370), ylim=(0, 1.02))
ax[0].legend(fontsize=9, loc='upper left')
ax[1].plot([], [], 'o', color='k', mfc='white', mew=1.5, label=r'$d\langle H \rangle / dT$')
ax[1].plot([], [], color='k', lw=2, label=r'$\sigma_H^2 / RT^2$')
ax[1].set(xlabel='temperature (K)', ylabel=r'excess heat capacity (kJ mol$^{-1}$ K$^{-1}$)', xlim=(290, 370))
ax[1].legend(fontsize=9, loc='upper left')
for a in ax:
    a.grid(alpha=0.25)
plt.tight_layout()
plt.show()
```

A protein with $\Delta H = 300$ kJ/mol melts over about 12 K. One with twice the enthalpy melts over half that range, with a peak four times as high. The enthalpy plays the role of the number of sites: it measures the size of the unit that switches.

**A test for two-state behavior.** The calorimeter gives $\Delta H$ twice: from the area of the peak (the heat actually absorbed) and from its shape through the van 't Hoff relation. For a two-state molecule the two agree. If the van 't Hoff enthalpy is smaller, the molecule melts in pieces, each smaller than the whole. This is the Hill coefficient again: $n_H \le n$ became $\Delta H_{\rm vH} \le \Delta H_{\rm cal}$. For the helix–coil chain the same analysis gives $\Delta H_{\rm vH} = \Delta h / \sqrt{\sigma}$ for a per-residue enthalpy $\Delta h$, the enthalpy of one cooperative block. Fitting a measured melting curve for $\Delta H$ and $T_m$, with honest error bars, is the worked example of the lecture on [Bayesian inference](../7_inference/01_bayes_maxent.md).

The tutorials for this lecture are the [two-state system](../labs/lab4/TwoState.ipynb) and the [mass action law](../labs/lab4/mass_action.ipynb), which computes an equilibrium constant from molecular partition functions.

## Takeaways

- **A macromolecule with binding sites is a small open system.** Its grand partition function is the binding polynomial $\Xi(x) = \sum_N w_N x^N$. The binding curve is $\partial \ln \Xi / \partial \ln x$, and the slope of the binding curve on a logarithmic axis is the variance of the number bound.
- **One site gives a hyperbola**, with $K_d = c^\circ e^{\beta \Delta G^\circ}$ and an 81-fold range from 10% to 90%. Independent sites, identical or not, can only make the transition broader. Statistical factors are counting, not interaction.
- **Cooperativity is excess fluctuation.** The Hill coefficient $n_H = \sigma_N^2 / [n\,Y(1-Y)]$ compares the variance of the number bound with that of independent sites. It is at most the number of sites, and reaches it only for an all-or-none molecule, the Hill equation.
- **The MWC model gets cooperativity from two conformations.** Each ligand multiplies the odds of the tight-binding conformation by $1/c$, so binding switches the whole molecule. Effectors shift the same balance, and linkage relations follow from the equality of mixed derivatives of $\ln \Xi$.
- **A chain with nearest-neighbor coupling** is solved by a $2 \times 2$ transfer matrix. In the helix–coil transition a small nucleation parameter $\sigma$ makes blocks of $1/\sqrt{\sigma}$ residues switch together. Two-state protein folding is the all-or-none limit, where the slope of the melting curve and the heat capacity peak both measure $\Delta H$.

## Problems

1. **Two different sites.** A protein has two independent sites with dissociation constants $K_1$ and $K_2 = r^2 K_1$. (a) Write the binding polynomial and show that half saturation is at $x = \sqrt{K_1 K_2}$. (b) Using $\sigma_N^2 = \sum_j \theta_j (1 - \theta_j)$, show that the Hill coefficient at half saturation is $n_H = 4r / (1 + r)^2$, and evaluate it for $K_2 / K_1 = 100$. (c) Find the interaction factor $\omega$ of the two-site model of this page that gives the same $n_H$. Can a binding curve distinguish two unequal independent sites from two equal sites with negative cooperativity? What additional measurement could?

2. **Three sites on a ring (with an AI agent).** Three identical sites sit at the corners of a triangle, and each pair of occupied neighbors contributes a factor $\omega$. (a) Show that $\Xi = 1 + 3y + 3\omega y^2 + \omega^3 y^3$ with $y = x/K$. (b) Have an AI agent write a program that enumerates the $2^3$ occupation states, samples 50 000 molecules from their probabilities at a series of concentrations, and plots the mean and the variance of the number bound. Verify the output against the exact results of this page: the mean must equal $\partial \ln \Xi / \partial \ln x$, the variance must equal the slope of the mean against $\ln x$, and $\omega = 1$ must give a Hill coefficient of exactly 1. (c) For $\omega = 10$ find the largest Hill coefficient and compare it with the limit 3. How large must $\omega$ be to reach 2.9?

3. **Counting ligands to the switch.** For the MWC model: (a) Derive $p(R, N) / p(T, N) = 1 / (L c^N)$ from the binding polynomial. (b) For $n = 4$, $L = 10^4$ and $c = 0.01$, how many ligands must bind before R is the more probable conformation? Express $L$ and $c$ as free energies in units of $k_BT$ and in kJ/mol at 310 K. (c) An effector multiplies $L$ by 100. Explain without calculation why the cooperativity drops, then check with the live widget: record the half-saturation point and the largest Hill slope before and after. (d) Show that for a single site ($n = 1$) the MWC model gives a hyperbola with $K_{\rm app} = K_R (1 + L)/(1 + Lc)$. Two conformations alone do not make a molecule cooperative. What else is needed?

4. **Helix length (with an AI agent).** (a) Show that the mean number of helical stretches is $\langle n_{\rm seg} \rangle = \partial \ln Z_N / \partial \ln \sigma$, and that for a long chain at $s = 1$ the average length of a helical stretch is $1 + 1/\sqrt{\sigma}$. (b) Have an AI agent write a program that generates random configurations of a chain of $N = 2000$ residues with the correct Zimm–Bragg probabilities, by growing the chain one residue at a time with conditional probabilities obtained from the transfer matrix. Verify it against this page: the helix fraction against $s$ must follow $\partial \ln \lambda_+ / \partial \ln s$, and the mean helix length at $s = 1$ must be $1 + 1/\sqrt{\sigma}$ for $\sigma = 10^{-2}$ and $10^{-3}$. (c) Plot the distribution of helix lengths at $s = 1$. What simple distribution is it, and why?

5. **Is it two-state? (with an AI agent)** (a) Starting from $\langle H \rangle = f_U \Delta H$, derive $C_{\rm ex} = \Delta H^2 f_U (1 - f_U) / RT^2$ and show that the area under the peak is $\Delta H$. (b) A protein unfolds through an intermediate, F ⇌ I ⇌ U, with $\Delta H = 150$ kJ/mol for each step and midpoints at 325 K and 335 K. Have an AI agent compute the heat capacity curve from the three-state partition function, and extract (i) the calorimetric enthalpy from the area and (ii) the van 't Hoff enthalpy from the peak height, using $\Delta H_{\rm vH} = \sqrt{4 R T_m^2\, C_{\rm ex}^{\max}}$. Verify the program first on a two-state molecule, where the two must agree. (c) Explain the ratio you find for the three-state protein in terms of the size of the cooperative unit, and state the analogy with $n_H \le n$.

## References

- J. Monod, J. Wyman and J.-P. Changeux, *On the nature of allosteric transitions: a plausible model*, J. Mol. Biol. **12**, 88 (1965).
- B. H. Zimm and J. K. Bragg, *Theory of the phase transition between helix and random coil in polypeptide chains*, J. Chem. Phys. **31**, 526 (1959).
- A. V. Hill, *The possible effects of the aggregation of the molecules of haemoglobin on its dissociation curves*, J. Physiol. **40**, iv (1910).
- D. E. Koshland, G. Némethy and D. Filmer, *Comparison of experimental binding data and theoretical models in proteins containing subunits*, Biochemistry **5**, 365 (1966).
- J. Wyman and S. J. Gill, *Binding and Linkage: Functional Chemistry of Biological Macromolecules* (University Science Books, 1990).
- K. A. Dill and S. Bromberg, *Molecular Driving Forces*, 2nd edition (Garland Science, 2010), the chapters on binding polynomials and on cooperativity.
- R. Phillips, J. Kondev, J. Theriot and H. Garcia, *Physical Biology of the Cell*, 2nd edition (Garland Science, 2012), the chapter on two-state systems and allostery.
