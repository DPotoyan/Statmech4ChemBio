---
kernelspec:
  name: python3
  display_name: Python 3
---

# Free Energy Calculations and Enhanced Sampling

[Slides for this lecture](https://dpotoyan.github.io/Statmech4ChemBio/slides/5_fluids/free_energy.html)

:::{admonition} **What you will learn**

- Why a **free energy** cannot be measured like an energy or a pressure, and why a free-energy **difference** can.
- Three estimators of the difference between two Hamiltonians: **free-energy perturbation**, **thermodynamic integration** and the **Bennett acceptance ratio**, and why all three depend on the **overlap** between ensembles.
- How **alchemical** paths and thermodynamic cycles turn binding and solvation free energies into such differences.
- How to compute a **free-energy profile** along a coordinate when a barrier keeps the simulation in one state: **umbrella sampling** with **WHAM**, **metadynamics** and **replica exchange**.
- Why the choice of **collective variable** decides whether any of this works, and how to diagnose a calculation that has not converged.

:::

## Why free energies are hard

Molecular dynamics and Monte Carlo are built to compute averages. An observable $A$ is averaged over the configurations the simulation visits,

$$
\langle A \rangle = \frac{\int A(x)\, e^{-\beta U(x)}\, dx}{\int e^{-\beta U(x)}\, dx},
$$

and neither method ever needs the denominator, the configurational integral $Z$. Metropolis uses ratios of Boltzmann factors, and Langevin dynamics uses forces. That is why both work.

The free energy is the denominator:

$$
F = -k_B T \ln Z .
$$

It is not the average of any quantity that a simulation visits. One can force it into that form, because $\langle e^{+\beta U} \rangle = \Omega / Z$ with $\Omega$ the volume of configuration space, so $F = k_B T \ln \langle e^{\beta U} \rangle$ up to a constant. But this average is dominated by the configurations of highest energy, which are exactly the ones a Boltzmann-weighted simulation never samples. The same holds for the entropy, $S = -k_B \langle \ln p \rangle$, which needs the normalised probability $p = e^{-\beta U}/Z$ and therefore $Z$ again.

Chemistry rarely needs $F$ itself. It needs **differences**: between a bound and an unbound ligand, between two conformations, between a reactant and a transition state. A difference is a ratio of two partition functions, and a ratio can be written as an average. There are two kinds of target.

- **A difference between two Hamiltonians**, $\Delta F = F_1 - F_0 = -k_B T \ln (Z_1 / Z_0)$. The two states have different potential energy functions $U_0$ and $U_1$: a ligand and its methylated analogue, a solute with and without its charges.
- **A profile along a coordinate**. For a chosen coordinate $\xi(x)$, a distance, an angle, a number of contacts, the probability density $P(\xi) = \langle \delta(\xi - \xi(x)) \rangle$ defines

$$
F(\xi) = -k_B T \ln P(\xi) .
$$

This is the **potential of mean force** of the [fluids lecture](Intro2Fluids.md), where the coordinate was the distance between two particles and $w(r) = -k_B T \ln g(r)$. Its wells are the stable states and its maxima are the barriers that set the rates.

Both targets run into the same obstacle. The configurations that decide the answer are ones the simulation rarely visits. Every method in this lecture is a way of making it visit them, and of correcting for having done so.

Throughout the page energies are in units of $k_B T$, and every example has an exact answer to compare with.

## Free-energy differences between two Hamiltonians

### Free-energy perturbation

Write the ratio of partition functions as an average over state 0 by multiplying and dividing by $e^{-\beta U_0}$:

$$
\frac{Z_1}{Z_0} = \frac{\int e^{-\beta (U_1 - U_0)}\, e^{-\beta U_0}\, dx}{\int e^{-\beta U_0}\, dx} = \big\langle e^{-\beta \Delta U} \big\rangle_0, \qquad \Delta U(x) = U_1(x) - U_0(x) .
$$

So

$$
\Delta F = -k_B T \ln \big\langle e^{-\beta \Delta U} \big\rangle_0 .
$$

This is **free-energy perturbation** (FEP), due to Zwanzig. It is exact for any two potentials, not only for small perturbations. The recipe is short: simulate state 0, evaluate for each saved configuration the energy it would have in state 1, and average the Boltzmann factor of the difference. It is the [importance sampling](../4_ising/01_MC.md) of the Monte Carlo lecture, with state 0 as the sampling distribution and state 1 as the target.

```{code-cell} python
import numpy as np
import matplotlib.pyplot as plt
from numba import njit
from scipy import integrate, optimize, special

def fep(dU):
    '''Free-energy perturbation, -ln < exp(-dU) >, for dU = (U1 - U0) / kT evaluated on samples of state 0.'''
    return -(special.logsumexp(-dU) - np.log(len(dU)))
```

### The overlap problem

Whether the recipe works depends on one thing. Take a harmonic well and the same well displaced by a distance $d$, measured in units of its thermal width $\sigma = \sqrt{k_B T / k}$:

$$
U_0 = \tfrac{1}{2} k x^2, \qquad U_1 = \tfrac{1}{2} k (x - d)^2, \qquad \Delta F = 0 .
$$

Moving a well does not change its free energy, so the exact answer is zero. The samples of state 0 can be drawn exactly, as Gaussian random numbers, which leaves the estimator as the only source of error.

```{code-cell} python
rng = np.random.default_rng(0)
N = 2000
for d in [1, 2, 4]:
    x = rng.standard_normal(N)                      # samples of state 0, in units of sigma
    dU = 0.5 * (x - d)**2 - 0.5 * x**2              # U1 - U0 for each sample
    print(f'd = {d} sigma:   <dU>_0 = {dU.mean():5.2f}    FEP estimate of dF = {fep(dU):6.3f}    (exact 0)')
```

For a small displacement the estimate is good. For $d = 4\sigma$ it is wrong by an amount that changes from one run to the next. The reason is visible in the distribution of $\Delta U$. Write the average as an integral over that distribution:

$$
\big\langle e^{-\beta \Delta U} \big\rangle_0 = \int P_0(\Delta U)\, e^{-\beta \Delta U}\, d\Delta U .
$$

The samples come from $P_0(\Delta U)$, but the integrand is $P_0(\Delta U)\, e^{-\beta \Delta U}$, and the exponential shifts it toward low $\Delta U$. For this example both are Gaussians: $P_0$ is centred at $+d^2/2$ and the integrand at $-d^2/2$, each with standard deviation $d$ (in units of $k_B T$ and $\sigma$). In fact the integrand is, up to the factor $e^{-\beta \Delta F}$, the distribution $P_1(\Delta U)$ that state 1 itself would produce. The average is decided by configurations typical of state 1, and FEP waits for state 0 to visit them by chance.

```{code-cell} python
:tags: [hide-input]
# fig: fe_overlap
# Distribution of dU sampled in state 0 against the integrand of the FEP average, and the scatter of the estimate
rng = np.random.default_rng(1)
gauss = lambda u, mu, s: np.exp(-0.5 * ((u - mu) / s)**2) / (s * np.sqrt(2 * np.pi))
fig, ax = plt.subplots(1, 3, figsize=(11.5, 3.5))
for a, d in zip(ax[:2], [1, 4]):
    x = rng.standard_normal(N)
    dU = 0.5 * (x - d)**2 - 0.5 * x**2
    u = np.linspace(-d * d / 2 - 4 * d, d * d / 2 + 4 * d, 400)
    a.hist(dU, bins=40, density=True, color='steelblue', alpha=0.45, label=f'{N} samples of state 0')
    a.plot(u, gauss(u, d * d / 2, d), color='steelblue', lw=2, label=r'$P_0(\Delta U)$')
    a.plot(u, gauss(u, -d * d / 2, d), color='crimson', lw=2, label=r'integrand $P_0\, e^{-\beta \Delta U}$')
    a.fill_between(u, gauss(u, -d * d / 2, d), color='crimson', alpha=0.12)
    a.set(xlabel=r'$\Delta U / k_BT$', title=rf'displacement $d = {d}\,\sigma$', yticks=[])
    a.legend(fontsize=8, loc='upper right' if d == 4 else 'upper left')
    a.set_ylim(0, a.get_ylim()[1] * (1.45 if d == 1 else 1.3))
ds = np.arange(0.5, 6.01, 0.5)
for d in ds:
    est = [fep(0.5 * ((x := rng.standard_normal(N)) - d)**2 - 0.5 * x**2) for _ in range(30)]
    ax[2].plot(np.full(30, d), est, 'o', ms=3.5, color='steelblue', alpha=0.5)
ax[2].axhline(0, color='k', lw=1.2, label='exact')
ax[2].axvline(np.sqrt(np.log(N)), color='crimson', ls='--', lw=1.3, label=r'$e^{(d/\sigma)^2} = N$')
ax[2].set(xlabel=r'displacement $d / \sigma$', ylabel=r'FEP estimate of $\Delta F / k_BT$', title='30 repeats at each displacement')
ax[2].legend(fontsize=8.5, loc='upper left')
ax[2].grid(True, ls=':', alpha=0.5)
fig.tight_layout()
plt.show()
```

At $d = \sigma$ the samples cover the integrand. At $d = 4\sigma$ they do not reach it: the histogram and the red curve hardly overlap, and the estimate is set by the one or two samples that happen to lie furthest into the tail. The right panel repeats the calculation thirty times at each displacement. The scatter is small while the two ensembles overlap. When they do not, it grows without limit and the estimates drift upward, away from the exact value.

The cost can be computed. The relative variance of the average of $N$ independent values of $e^{-\beta \Delta U}$ is $(e^{(d/\sigma)^2} - 1)/N$ for this example, so a useful estimate needs

$$
N \gtrsim e^{(d/\sigma)^2}
$$

samples: 3 at $d = \sigma$, 55 at $2\sigma$, and nine million at $4\sigma$. The dashed line marks where this number equals the $N = 2000$ used here, and it is where the scatter takes off. A cost that grows exponentially with the size of the change is the signature of an **overlap problem**. In a molecular system it is worse, because every degree of freedom that the perturbation touches multiplies the cost by its own factor.

### Direction matters

FEP can be run in either direction. Sampling state 1 and perturbing back to state 0 gives $\Delta F = +k_B T \ln \langle e^{+\beta \Delta U} \rangle_1$. The two directions are the same identity, and they can behave very differently.

Take a molecule with $n$ harmonic modes whose force constants all change from $k_0$ to $k_1 = 4 k_0$, so that every frequency doubles. Each mode contributes $k_B T \ln(\omega_1/\omega_0)$:

$$
\Delta F = n\, k_B T \ln \frac{\omega_1}{\omega_0} = \frac{n}{2}\, k_B T \ln \frac{k_1}{k_0} .
$$

```{code-cell} python
n, k0, k1 = 10, 1.0, 4.0
exact = 0.5 * n * np.log(k1 / k0)

def r2(k, N):
    '''Sum of the squared coordinates of the n modes, for N exact samples at force constant k.'''
    return (rng.standard_normal((N, n))**2).sum(1) / k

rng = np.random.default_rng(2)
Ns = [100, 300, 1000, 3000, 10000, 30000, 100000]
forward = np.array([[fep(0.5 * (k1 - k0) * r2(k0, N)) for _ in range(30)] for N in Ns])     # soft to stiff
reverse = np.array([[-fep(-0.5 * (k1 - k0) * r2(k1, N)) for _ in range(30)] for N in Ns])   # stiff to soft
print(f'exact dF = {exact:.3f} kT')
print(f'N = {Ns[-1]}:  forward {forward[-1].mean():.3f} +- {forward[-1].std():.3f}    reverse {reverse[-1].mean():.3f} +- {reverse[-1].std():.3f}')
```

With a hundred thousand samples the forward estimate, from the soft state to the stiff one, is accurate to a few hundredths of $k_B T$. The reverse estimate is still several tenths too low and its error has hardly shrunk. The broad distribution of the soft state contains the narrow one of the stiff state, so its samples include the configurations that matter. The reverse is not true: the stiff state almost never produces the large displacements that dominate the soft one. For this example the variance of the reverse estimator is infinite whenever $k_1 > 2 k_0$, so averaging longer does not help.

Two general facts are worth carrying away.

- **Sample the broader state.** Perturbing from a state that covers the other works, and the opposite direction does not. Inserting a particle is easier than deleting one for this reason.
- **The error is not symmetric.** A finite sample misses the rare configurations with the largest weights, so each direction errs on its own side: the forward estimate tends to be too high and the reverse too low. Lecture 7.3 will show why, with the bound $\langle \Delta U \rangle_1 \le \Delta F \le \langle \Delta U \rangle_0$ on the two plain averages, and lecture 6.4 will read $\Delta U$ as the work of an instantaneous switch between the two states.

### The Bennett acceptance ratio

If samples of both states are available, neither direction should be used alone. Bennett asked for the combination of the two sets with the smallest statistical error and found that $\Delta F$ is the solution of

$$
\sum_{i \in 0} f\big(\beta[\Delta U_i - \Delta F]\big) = \sum_{j \in 1} f\big(-\beta[\Delta U_j - \Delta F]\big), \qquad f(z) = \frac{1}{1 + e^{z}},
$$

for equal numbers of samples from the two states (for $n_0 \ne n_1$, replace $\Delta F$ by $\Delta F + k_B T \ln(n_1/n_0)$ inside both arguments). The Fermi function $f$ is bounded between 0 and 1, so no single sample can dominate either sum, which is what went wrong with the exponential. The equation has one unknown and is solved by a root finder. This is the **Bennett acceptance ratio** (BAR). Its extension to many states at once is MBAR, which the [enhanced sampling tutorial](../labs/lab5/enhance-sampling.ipynb) uses through the `pymbar` package.

```{code-cell} python
def bar(dU0, dU1):
    '''Bennett acceptance ratio. dU0 and dU1 are (U1 - U0) / kT on samples of state 0 and of state 1.'''
    M = np.log(len(dU1) / len(dU0))
    g = lambda dF: special.expit(M - (dU0 - dF)).sum() - special.expit((dU1 - dF) - M).sum()
    return optimize.brentq(g, -500, 500)

both = np.array([[bar(0.5 * (k1 - k0) * r2(k0, N), 0.5 * (k1 - k0) * r2(k1, N)) for _ in range(30)] for N in Ns])
print(f'N = {Ns[2]} from each state:  forward {forward[2].mean():.2f} +- {forward[2].std():.2f}    '
      f'reverse {reverse[2].mean():.2f} +- {reverse[2].std():.2f}    BAR {both[2].mean():.2f} +- {both[2].std():.2f}    exact {exact:.2f}')
```

```{code-cell} python
:tags: [hide-input]
# fig: fe_convergence
# Forward FEP, reverse FEP and BAR against the number of samples, and against the number of modes
fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.8))
for res, c, lab in [(forward, 'steelblue', 'FEP, soft to stiff'), (reverse, 'darkorange', 'FEP, stiff to soft'), (both, 'crimson', 'BAR, both states')]:
    ax[0].errorbar(Ns, res.mean(1), res.std(1), fmt='o-', color=c, ms=4, lw=1.5, capsize=3, label=lab)
ax[0].axhline(exact, color='k', lw=1.2, label=r'exact, $n \ln(\omega_1/\omega_0)$')
ax[0].set(xscale='log', xlabel='samples from each state', ylabel=r'estimate of $\Delta F / k_BT$', ylim=(4.9, 8.2),
          title=f'{n} modes, every frequency doubled')
ax[0].legend(fontsize=8.5, loc='lower right')
ax[0].grid(True, ls=':', alpha=0.5)

modes = np.arange(1, 25, 2)
err = np.zeros((3, len(modes)))
n_keep = n
for j, n in enumerate(modes):                       # r2 reads the number of modes n
    ex = 0.5 * n * np.log(k1 / k0)
    runs = np.array([[fep(0.5 * (k1 - k0) * (a := r2(k0, 2000))), -fep(-0.5 * (k1 - k0) * (b := r2(k1, 2000))),
                      bar(0.5 * (k1 - k0) * a, 0.5 * (k1 - k0) * b)] for _ in range(30)])
    err[:, j] = np.sqrt(((runs - ex)**2).mean(0))
n = n_keep
for e, c, lab in zip(err, ['steelblue', 'darkorange', 'crimson'], ['FEP, soft to stiff', 'FEP, stiff to soft', 'BAR']):
    ax[1].semilogy(modes, e, 'o-', color=c, ms=4, lw=1.5, label=lab)
ax[1].set(xlabel='number of modes $n$', ylabel=r'rms error of $\Delta F$ / $k_BT$', title='2000 samples from each state')
ax[1].legend(fontsize=8.5, loc='lower right')
ax[1].grid(True, which='both', ls=':', alpha=0.5)
fig.tight_layout()
plt.show()
```

On the left, BAR with a thousand samples from each state does as well as forward FEP with ten thousand, and the reverse estimate creeps toward the answer from below. On the right the number of modes grows at a fixed number of samples. All three errors grow, because each added mode shrinks the overlap by a constant factor: the error of an exponential average grows exponentially with the size of the system, and BAR only reduces the rate.

### Staging and thermodynamic integration

When two states do not overlap, connect them through intermediates that do. Introduce a **coupling parameter** $\lambda$ and a family of potentials $U(x; \lambda)$ with $U(x; 0) = U_0$ and $U(x; 1) = U_1$. The free energy is a state function, so the total difference is the sum over neighbouring pairs,

$$
\Delta F = \sum_{i=0}^{M-1} \big[ F(\lambda_{i+1}) - F(\lambda_i) \big],
$$

and each term is a small perturbation that FEP or BAR can handle. For the displaced wells, $M$ stages of displacement $d/M$ cost $M\, e^{(d/\sigma)^2/M^2}$ samples instead of $e^{(d/\sigma)^2}$: for $d = 4\sigma$, four stages need about three samples each where one stage needed nine million. Staging turns an exponential cost into a linear one.

Taking the stages to zero width gives a second method. Differentiate $F(\lambda) = -k_B T \ln \int e^{-\beta U(x; \lambda)}\, dx$:

$$
\frac{dF}{d\lambda} = \frac{\int \dfrac{\partial U}{\partial \lambda}\, e^{-\beta U}\, dx}{\int e^{-\beta U}\, dx} = \left\langle \frac{\partial U}{\partial \lambda} \right\rangle_\lambda
\qquad \Longrightarrow \qquad
\Delta F = \int_0^1 \left\langle \frac{\partial U}{\partial \lambda} \right\rangle_\lambda d\lambda .
$$

This is **thermodynamic integration** (TI), due to Kirkwood. The derivative of the free energy is an ordinary average, as easy to measure as the energy. One simulation at each of a few values of $\lambda$ gives the integrand, and a quadrature rule gives the integral. It is the simulation's version of the thermodynamic relation $dF = -p\, dV$: the free energy is the reversible work done by the generalised force $\langle \partial U / \partial \lambda \rangle$.

The path is ours to choose, and the choice matters. Take the $n = 10$ modes again with a larger change, $k_1 = 100\, k_0$, so that $\Delta F = 10 \ln 10 = 23\, k_B T$. Two paths connect the end states:

- a **linear** path in the force constant, $k(\lambda) = k_0 + \lambda (k_1 - k_0)$;
- a **geometric** path, $k(\lambda) = k_0 (k_1/k_0)^\lambda$, linear in $\ln k$.

```{code-cell} python
k1 = 100.0
exact = 0.5 * n * np.log(k1 / k0)

def staged(M, n_total, path):
    '''dF from M stages (M + 1 simulations sharing n_total samples): staged FEP, staged BAR and TI.'''
    lam = np.linspace(0, 1, M + 1)
    ks = k0 + lam * (k1 - k0) if path == 'linear' else k0 * (k1 / k0)**lam
    dk = np.full(M + 1, k1 - k0) if path == 'linear' else ks * np.log(k1 / k0)          # dk / dlambda
    R = [r2(k, n_total // (M + 1)) for k in ks]                                         # one simulation per lambda
    dF_fep = sum(fep(0.5 * (ks[i + 1] - ks[i]) * R[i]) for i in range(M))
    dF_bar = sum(bar(0.5 * (ks[i + 1] - ks[i]) * R[i], 0.5 * (ks[i + 1] - ks[i]) * R[i + 1]) for i in range(M))
    dU_dlam = np.array([0.5 * dk[i] * R[i].mean() for i in range(M + 1)])               # < dU / dlambda >
    return dF_fep, dF_bar, integrate.trapezoid(dU_dlam, lam), lam, dU_dlam

rng = np.random.default_rng(3)
Ms = [1, 2, 4, 8, 16, 32]
table = {path: np.array([[staged(M, 20000, path)[:3] for _ in range(20)] for M in Ms]) for path in ['linear', 'geometric']}
print(f'exact dF = {exact:.2f} kT.   Estimates with 8 stages, 20000 samples in total:')
for path in table:
    m, s = table[path][3].mean(0), table[path][3].std(0)
    print(f'  {path:9s} path:   FEP {m[0]:6.2f} +- {s[0]:.2f}    BAR {m[1]:6.2f} +- {s[1]:.2f}    TI {m[2]:6.2f} +- {s[2]:.2f}')
```

```{code-cell} python
:tags: [hide-input]
# fig: fe_windows
# The TI integrand along two paths, and the error of staged FEP, staged BAR and TI against the number of stages
fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.8))
lam_f = np.linspace(0, 1, 300)
ax[0].plot(lam_f, 0.5 * n * (k1 - k0) / (k0 + lam_f * (k1 - k0)), color='steelblue', lw=2, label='linear path (exact)')
ax[0].plot(lam_f, np.full(300, 0.5 * n * np.log(k1 / k0)), color='crimson', lw=2, label='geometric path (exact)')
for path, c in [('linear', 'steelblue'), ('geometric', 'crimson')]:
    _, _, _, lam, dU_dlam = staged(8, 20000, path)
    ax[0].plot(lam, dU_dlam, 'o', color=c, ms=5, mec='k', mew=0.6)
    if path == 'linear':
        ax[0].fill_between(lam, dU_dlam, color=c, alpha=0.12)
ax[0].set(yscale='log', xlabel=r'coupling parameter $\lambda$', ylabel=r'$\langle \partial U / \partial \lambda \rangle_\lambda\ /\ k_BT$',
          title='the TI integrand: 9 simulations on each path')
ax[0].text(0.13, 150, 'trapezoids\noverestimate\nthe area', fontsize=8.5, color='steelblue')
ax[0].legend(fontsize=8.5, loc='upper right')
ax[0].grid(True, which='both', ls=':', alpha=0.5)

styles = [('FEP', 'o-'), ('BAR', 's-'), ('TI', '^-')]
for path, c in [('linear', 'steelblue'), ('geometric', 'crimson')]:
    rms = np.sqrt(((table[path] - exact)**2).mean(1))
    for j, (name, fmt) in enumerate(styles):
        ax[1].loglog(Ms, rms[:, j], fmt, color=c, ms=5, lw=1.4, alpha=0.9, label=f'{name}, {path}')
ax[1].set(xlabel='number of stages $M$', ylabel=r'rms error of $\Delta F$ / $k_BT$', title='20000 samples in total', xticks=Ms, xticklabels=Ms)
ax[1].legend(fontsize=8, ncol=2, loc='upper right')
ax[1].grid(True, which='both', ls=':', alpha=0.5)
fig.tight_layout()
plt.show()
```

Along the linear path the integrand falls by a factor of a hundred across the interval, and nearly all of the free-energy change happens in the first few percent of $\lambda$. The trapezoid rule with nine points overestimates the area badly, and no amount of sampling at those nine points repairs a quadrature error. Staged FEP and BAR on the same path are also poor with few stages, because the first stage is far larger than the rest. Along the geometric path every stage is the same modest change, the integrand is flat, and all three estimators are accurate with four stages.

The statistical error at each $\lambda$ was the same on both paths. What differed was how the change was distributed along the path. This is the general experience with free-energy calculations: **the path matters more than the estimator**.

### Alchemical paths and thermodynamic cycles

The coupling parameter does not have to describe anything that can happen in a laboratory. Because $F$ is a state function, any path between the end states gives the same $\Delta F$, including one along which atoms change their identity, lose their charges or disappear. Such a path is called **alchemical**, and it is what makes binding and solvation free energies computable.

Consider two ligands, A and B, that bind the same protein. The physical binding process, a ligand finding its way from solution into a pocket, is slow and hard to sample. The alchemical transformation of A into B is a small local change, and it can be done twice: once for the ligand free in water and once for the ligand in the binding site.

```{code-cell} python
:tags: [hide-input]
# fig: fe_cycle
# The thermodynamic cycle for the relative binding free energy of two ligands
from matplotlib.patches import FancyBboxPatch, Circle, Wedge
fig, ax = plt.subplots(figsize=(8.6, 4.3))
ax.set(xlim=(0, 10), ylim=(0, 5.6)); ax.axis('off')

def ligand(x, y, c): ax.add_patch(Circle((x, y + 0.17), 0.22, color=c, zorder=3))
def protein(x, y): ax.add_patch(Wedge((x, y + 0.17), 0.62, 35, 325, width=0.39, color='0.6', zorder=2))
def box(x, y): ax.add_patch(FancyBboxPatch((x - 1.3, y - 0.95), 2.6, 1.9, boxstyle='round,pad=0.05', fc='#eef5f9', ec='0.5', lw=1))

for x, c, name in [(2.3, 'steelblue', 'A'), (7.7, 'crimson', 'B')]:
    box(x, 4.4); protein(x - 0.55, 4.4); ligand(x + 0.75, 4.4, c)
    ax.text(x, 3.6, f'protein + ligand {name}, apart', ha='center', fontsize=8.5)
    box(x, 1.2); protein(x - 0.1, 1.2); ligand(x + 0.02, 1.2, c)
    ax.text(x, 0.4, f'complex with {name}', ha='center', fontsize=8.5)
arrow = dict(arrowstyle='-|>', lw=1.8, mutation_scale=16)
ax.annotate('', xy=(2.3, 2.3), xytext=(2.3, 3.3), arrowprops=dict(color='0.35', **arrow))
ax.annotate('', xy=(7.7, 2.3), xytext=(7.7, 3.3), arrowprops=dict(color='0.35', **arrow))
ax.annotate('', xy=(6.2, 4.4), xytext=(3.8, 4.4), arrowprops=dict(color='darkorange', **arrow))
ax.annotate('', xy=(6.2, 1.2), xytext=(3.8, 1.2), arrowprops=dict(color='darkorange', **arrow))
ax.text(2.15, 2.8, r'$\Delta G_{\rm bind}(A)$', ha='right', va='center', fontsize=11, color='0.25')
ax.text(7.85, 2.8, r'$\Delta G_{\rm bind}(B)$', ha='left', va='center', fontsize=11, color='0.25')
ax.text(5, 4.62, r'$\Delta G^{\rm water}_{A \to B}$', ha='center', fontsize=11, color='darkorange')
ax.text(5, 1.42, r'$\Delta G^{\rm complex}_{A \to B}$', ha='center', fontsize=11, color='darkorange')
ax.text(5, 4.02, 'alchemical', ha='center', fontsize=8.5, color='darkorange')
ax.text(5, 0.82, 'alchemical', ha='center', fontsize=8.5, color='darkorange')
ax.text(5, 2.8, 'physical binding:\nslow, hard to sample', ha='center', va='center', fontsize=8.5, color='0.35')
fig.tight_layout()
plt.show()
```

Going around the cycle returns to the starting state, so the four free-energy changes sum to zero, and

$$
\Delta\Delta G_{\rm bind} = \Delta G_{\rm bind}(B) - \Delta G_{\rm bind}(A) = \Delta G^{\rm complex}_{A \to B} - \Delta G^{\rm water}_{A \to B} .
$$

The difference between two slow physical processes equals the difference between two fast unphysical ones. Each horizontal leg is a staged FEP, BAR or TI calculation of the kind above. A solvation free energy is obtained the same way, by switching off the interactions between a solute and the solvent, and an absolute binding free energy by switching off those between a ligand and everything else, once in the pocket and once in water.

The lesson about paths applies with full force. When atoms are made to appear or disappear, the repulsive $r^{-12}$ core of the [Lennard-Jones potential](md_lj.md) makes $\langle \partial U/\partial \lambda \rangle$ diverge at the end of a linear path, in the same way as the integrand above. Production codes therefore switch interactions along modified, "soft-core" paths, chosen to keep the integrand flat.

The oldest alchemical calculation is one line long. The excess chemical potential of a fluid is the free energy of adding one particle, and FEP with $\Delta U$ equal to the interaction energy of a test particle placed at a random position gives

$$
\mu_{\rm ex} = -k_B T \ln \big\langle e^{-\beta \Delta U_{\rm test}} \big\rangle_N .
$$

This is **Widom's particle insertion method**: the test particle is never actually added, so one simulation of $N$ particles gives the [chemical potential](../3_ensembles/npt.md). It fails in a dense liquid for the reason seen above. Almost every random position overlaps with a neighbour, so the average is carried by the rare insertions that find a cavity.

## Free-energy profiles and the rare-event problem

### A trajectory that never crosses

The second kind of target is the profile $F(\xi) = -k_B T \ln P(\xi)$ along a coordinate. In principle it needs no new method: run a simulation, make a histogram of $\xi$, take the logarithm. The test case is the double well of the [molecular dynamics lecture](Intro2MD.md),

$$
U(x) = \Delta U\, (x^2 - 1)^2, \qquad \Delta U = 8\, k_B T,
$$

sampled by the same Langevin dynamics with the BAOAB integrator ($m = 1$, friction rate $\gamma = 5$). In one dimension there is nothing to integrate out, so the exact profile is the potential itself, $F(x) = U(x)$ up to a constant. That makes it a test with a known answer. The function below also accepts a harmonic restraint, which is switched off for now.

```{code-cell} python
DU = 8.0                                   # barrier height in units of kT

def U(x):
    return DU * (x**2 - 1)**2

@njit
def force(x):
    return -4.0 * DU * x * (x * x - 1.0)

@njit
def langevin(x, n_steps, kappa, center, seed, kT=1.0, dt=0.01, gamma=5.0, stride=10):
    '''BAOAB Langevin dynamics (m = 1) in U(x) + (kappa / 2)(x - center)^2. Returns x every `stride` steps.'''
    np.random.seed(seed)
    c1 = np.exp(-gamma * dt); c2 = np.sqrt(kT * (1 - c1 * c1))
    v = np.sqrt(kT) * np.random.randn()
    f = force(x) - kappa * (x - center)
    out = np.empty(n_steps // stride)
    for i in range(n_steps):
        v += 0.5 * dt * f                               # B: half kick
        x += 0.5 * dt * v                               # A: half drift
        v = c1 * v + c2 * np.random.randn()             # O: friction and noise
        x += 0.5 * dt * v                               # A
        f = force(x) - kappa * (x - center)
        v += 0.5 * dt * f                               # B
        if i % stride == 0:
            out[i // stride] = x
    return out

def count_hops(x):
    '''Number of passages from deep in one well to deep in the other.'''
    s = np.sign(x[np.abs(x) > 0.6])
    return int(np.sum(s[1:] != s[:-1]))

x_free = langevin(-1.0, 100_000, 0.0, 0.0, seed=3)                  # 1000 time units, no restraint
x_long = langevin(-1.0, 20_000_000, 0.0, 0.0, seed=4)               # 200 000 time units
print(f'run of 1000 time units:    hops = {count_hops(x_free)},  largest x reached = {x_free.max():.2f}')
print(f'run of 200000 time units:  hops = {count_hops(x_long)},  one hop per {2e5 / count_hops(x_long):.0f} time units')
```

```{code-cell} python
:tags: [hide-input]
# fig: fe_unbiased
# An unbiased trajectory in the double well and the free-energy profile its histogram gives
edges = np.linspace(-1.7, 1.7, 86)
xb = 0.5 * (edges[1:] + edges[:-1])
h = np.histogram(x_free, edges)[0]
fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.6), gridspec_kw=dict(width_ratios=[1.35, 1]))
ax[0].plot(np.arange(len(x_free)) * 0.1, x_free, lw=0.5, color='steelblue')
ax[0].axhline(0, color='crimson', ls='--', lw=1.2)
ax[0].text(985, 0.08, 'barrier top', color='crimson', fontsize=9, ha='right')
ax[0].set(xlabel='time', ylabel='$x$', ylim=(-1.7, 1.7), xlim=(0, 1000), title='100 000 steps of Langevin dynamics')
xg = np.linspace(-1.6, 1.6, 400)
ax[1].plot(xg, U(xg), 'k-', lw=1.8, label='exact, $F(x) = U(x)$')
m = h > 0
ax[1].plot(xb[m], -np.log(h[m] / h.max()), 'o', color='steelblue', ms=4, label=r'$-\ln P(x)$ from the run')
ax[1].set(xlabel='$x$', ylabel='$F(x) / k_BT$', ylim=(-0.5, 12), title='free-energy profile')
ax[1].legend(fontsize=8.5, loc='upper center')
ax[1].grid(True, ls=':', alpha=0.5)
fig.tight_layout()
plt.show()
```

The trajectory never leaves the left well. Its histogram gives the left well up to about $7\,k_B T$, and nothing about the top of the barrier or the other state. The very long run shows why: a hop happens once in a few thousand time units, hundreds of thousands of steps. Lecture 6.3 will derive this waiting time from Kramers' theory; it grows as $e^{\beta \Delta U}$. To see the barrier top often enough for a histogram, a brute-force run would need to cross thousands of times.

This is the **rare-event problem**, and it is the overlap problem again. The equilibrium distribution has almost no weight at the top of the barrier, so a simulation that samples it faithfully almost never goes there.

### Umbrella sampling

If the simulation will not go to the barrier, hold it there. Add a **bias potential** $w(\xi)$ that depends only on the coordinate, and simulate $U + w$. The biased distribution of the coordinate is the unbiased one multiplied by $e^{-\beta w}$,

$$
P^{b}(\xi) = \frac{P(\xi)\, e^{-\beta w(\xi)}}{\langle e^{-\beta w} \rangle}
\qquad \Longrightarrow \qquad
F(\xi) = -k_B T \ln P^{b}(\xi) - w(\xi) + f, \qquad f = -k_B T \ln \langle e^{-\beta w} \rangle ,
$$

so the bias can be removed exactly afterward. The constant $f$ is the free energy of switching the bias on, an FEP average in its own right. This is **umbrella sampling**, due to Torrie and Valleau.

A single bias that flattens the whole landscape would be ideal, but it would have to be $-F(\xi)$, the unknown. The practical scheme uses many simulations, called **windows**, each with a harmonic restraint that holds the coordinate near a centre $\xi_k$:

$$
w_k(\xi) = \tfrac{1}{2} \kappa (\xi - \xi_k)^2, \qquad k = 1, \dots, K .
$$

Each window samples a narrow stretch of the coordinate well, including stretches at the top of the barrier. The spring must be stiff enough to hold the system on the barrier ($\kappa$ larger than the downward curvature, here 32) and the centres close enough for neighbouring histograms to overlap.

```{code-cell} python
centers = np.linspace(-1.375, 1.375, 23)
kappa = 50.0
windows = [langevin(c, 22_000, kappa, c, seed=10 + k)[200:] for k, c in enumerate(centers)]   # 200 time units each
print(f'{len(centers)} windows, {len(windows[0])} samples each, spring constant {kappa:.0f}')
```

Each window gives a piece of the profile, $-k_B T \ln P^b_k(\xi) - w_k(\xi)$, but with its own unknown offset $f_k$. The pieces have the right shape and the wrong heights (middle panel below). Sliding them by eye until they join is the idea; the **weighted histogram analysis method** (WHAM) does it optimally.

Let $n_k(\xi)$ be the number of samples of window $k$ in the histogram bin at $\xi$, out of $N_k$ in total. If $P(\xi)$ is the unbiased probability of the bin, the expected count is

$$
\langle n_k(\xi) \rangle = N_k\, P(\xi)\, e^{-\beta [w_k(\xi) - f_k]} .
$$

Every window makes this statement about the same $P(\xi)$. Summing it over the windows and solving for $P$ uses all the data in a bin at once, and each offset follows from the normalisation of its window:

$$
P(\xi) = \frac{\sum_k n_k(\xi)}{\sum_k N_k\, e^{-\beta [w_k(\xi) - f_k]}}, \qquad e^{-\beta f_k} = \sum_{\xi} P(\xi)\, e^{-\beta w_k(\xi)} .
$$

The two equations are solved by iterating them until the offsets stop changing. The same equations are the maximum-likelihood estimate of $P$ from the histograms.

```{code-cell} python
def wham(samples, centers, kappa, edges, tol=1e-10):
    '''Weighted histogram analysis: unbiased bin probabilities P and the offsets f_k / kT of the windows.'''
    xb = 0.5 * (edges[1:] + edges[:-1])
    n = np.array([np.histogram(s, edges)[0] for s in samples])              # counts n_k(xi)
    N = n.sum(1)[:, None]                                                   # samples per window
    w = 0.5 * kappa * (xb[None, :] - np.asarray(centers)[:, None])**2       # bias of window k in each bin
    f = np.zeros(len(centers))
    for it in range(20000):
        P = n.sum(0) / (N * np.exp(f[:, None] - w)).sum(0)
        f_new = -np.log((P[None, :] * np.exp(-w)).sum(1))
        if np.max(np.abs(f_new - f)) < tol:
            break
        f = f_new
    return P / P.sum(), f

P, f = wham(windows, centers, kappa, edges)
F_wham = -np.log(np.where(P > 0, P, np.nan))                # empty bins are left undefined
F_wham -= F_wham[np.abs(xb + 1) < 0.2].min()
i_top = np.argmin(np.abs(xb))
print(f'barrier from WHAM: {F_wham[i_top]:.2f} kT    exact: {U(xb[i_top]) - U(xb).min():.2f} kT')
print(f'largest error for |x| < 1.3: {np.max(np.abs(F_wham - U(xb))[np.abs(xb) < 1.3]):.2f} kT')
```

```{code-cell} python
:tags: [hide-input]
# fig: fe_umbrella
# Umbrella sampling: the biased histograms, the pieces with unknown offsets, and the WHAM profile
fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
cols = plt.cm.viridis(np.linspace(0.05, 0.92, len(centers)))
for s, c in zip(windows, cols):
    ax[0].hist(s, bins=edges, color=c, alpha=0.75)
ax[0].set(xlabel='$x$', ylabel='counts', title=f'{len(centers)} biased histograms')
for s, c, xc in zip(windows, cols, centers):
    hk = np.histogram(s, edges)[0]
    mk = hk > 20
    piece = -np.log(hk[mk] / hk.sum()) - 0.5 * kappa * (xb[mk] - xc)**2
    ax[1].plot(xb[mk], piece - piece.min(), '-', color=c, lw=1.8)
ax[1].set(xlabel='$x$', ylabel=r'$-\ln P^b_k - \beta w_k$ + unknown offset', title='each window: right shape, unknown height')
ax[2].plot(xg, U(xg), 'k-', lw=1.8, label='exact')
ax[2].plot(xb, F_wham, 'o', color='crimson', ms=4, label='WHAM')
ax[2].plot(xb[m], -np.log(h[m] / h.max()), 's', color='steelblue', ms=3, alpha=0.6, label='unbiased run')
ax[2].set(xlabel='$x$', ylabel='$F(x) / k_BT$', ylim=(-0.5, 12), title='offsets solved: the full profile')
ax[2].legend(fontsize=8.5, loc='upper center')
for a in ax[1:]:
    a.grid(True, ls=':', alpha=0.5)
fig.tight_layout()
plt.show()
```

The 23 windows together used about as many steps as five of the brute-force runs above, and they give the whole profile, barrier included, to within a few tenths of $k_B T$. Each window by itself is an ordinary equilibrium simulation; the gain comes from never waiting for a rare event.

The [tutorial](../labs/lab5/enhance-sampling.ipynb) applies the same procedure to the magnetisation of the Ising model below $T_c$, where the two wells are the two signs of the magnetisation.

### Metadynamics

Umbrella sampling needs the windows to be placed in advance, which requires knowing roughly where the profile goes. **Metadynamics**, due to Laio and Parrinello, lets the simulation find out. It builds the bias while it runs: at regular intervals a small Gaussian hill is added to the bias potential at the current value of the coordinate,

$$
V(\xi, t) = \sum_{t' < t} h\, \exp\!\left[-\frac{(\xi - \xi(t'))^2}{2 \sigma^2}\right] .
$$

The hills push the system away from where it has already been. A well fills up, the system spills over the lowest barrier into the next well, and that one fills in turn. Once every well is full the biased landscape $F + V$ is flat, the coordinate diffuses freely, and the bias is a negative image of the free energy:

$$
V(\xi, t \to \infty) \approx -F(\xi) + \text{const} .
$$

Hills of fixed height never stop arriving, so this estimate keeps fluctuating by about the height of a hill around the right answer. **Well-tempered metadynamics** fixes this by shrinking the hills as the bias grows,

$$
h(t') = h_0\, \exp\!\left[-\frac{V(\xi(t'), t')}{k_B \Delta T}\right],
$$

with a parameter $\Delta T$ that has units of temperature. The bias then converges, to a fraction of the free energy:

$$
V(\xi, t \to \infty) = -\frac{\Delta T}{T + \Delta T}\, F(\xi) + \text{const} .
$$

The coordinate ends up sampled as if it were at the higher temperature $T + \Delta T$, while everything else stays at $T$. The limit $\Delta T \to \infty$ is ordinary metadynamics and $\Delta T = 0$ is no bias at all.

```{code-cell} python
@njit
def metadynamics(x, n_steps, height, sigma, dT, seed, grid, n_snap=40, pace=50, kT=1.0, dt=0.01, gamma=5.0):
    '''Langevin dynamics with a bias V(x, t) of Gaussian hills, stored on a grid. dT = 0: ordinary; dT > 0: well-tempered.'''
    np.random.seed(seed)
    V = np.zeros(len(grid)); dx = grid[1] - grid[0]
    c1 = np.exp(-gamma * dt); c2 = np.sqrt(kT * (1 - c1 * c1))
    v = np.sqrt(kT) * np.random.randn()
    j = min(max(int((x - grid[0]) / dx), 0), len(grid) - 2)
    f = force(x) - (V[j + 1] - V[j]) / dx
    traj = np.empty(n_steps // pace); snaps = np.empty((n_snap, len(grid)))
    every = (n_steps // pace) // n_snap
    for i in range(n_steps):
        v += 0.5 * dt * f
        x += 0.5 * dt * v
        v = c1 * v + c2 * np.random.randn()
        x += 0.5 * dt * v
        j = min(max(int((x - grid[0]) / dx), 0), len(grid) - 2)
        f = force(x) - (V[j + 1] - V[j]) / dx                  # force of the potential plus force of the bias
        v += 0.5 * dt * f
        if (i + 1) % pace == 0:                                # deposit a hill at the current position
            k = (i + 1) // pace - 1
            w = height
            if dT > 0:
                w = height * np.exp(-V[j] / dT)
            V += w * np.exp(-0.5 * ((grid - x) / sigma)**2)
            traj[k] = x
            if (k + 1) % every == 0:
                snaps[(k + 1) // every - 1] = V
    return traj, snaps

grid = np.linspace(-2.2, 2.2, 441)
dT = 9.0                                                       # well-tempered: the coordinate feels T + dT = 10 T
x_meta, V_meta = metadynamics(-1.0, 400_000, 0.2, 0.1, 0.0, 1, grid)
x_wt, V_wt = metadynamics(-1.0, 400_000, 0.2, 0.1, dT, 1, grid)

def barrier(F):
    '''Barrier of a profile on the grid: its value at x = 0 above the mean of the two minima.'''
    return F[len(grid) // 2] - 0.5 * (F[grid < 0].min() + F[grid > 0].min())

print(f'first crossing after {np.argmax(x_meta > 0.6) * 0.5:.0f} time units;  hops in 4000 time units: {count_hops(x_meta)}')
print(f'barrier from the last 10 snapshots, ordinary:      {np.mean([barrier(-V) for V in V_meta[-10:]]):.2f} +- {np.std([barrier(-V) for V in V_meta[-10:]]):.2f} kT')
print(f'barrier from the last 10 snapshots, well-tempered: {np.mean([barrier(-(1 + dT) / dT * V) for V in V_wt[-10:]]):.2f} +- {np.std([barrier(-(1 + dT) / dT * V) for V in V_wt[-10:]]):.2f} kT    (exact {DU:.2f})')
```

```{code-cell} python
:tags: [hide-input]
# fig: fe_metad
# Metadynamics: the well filling, the trajectory, and the converged estimates against the exact profile
fig, ax = plt.subplots(1, 3, figsize=(12, 3.7))
_, V_early = metadynamics(-1.0, 12_000, 0.2, 0.1, 0.0, 1, grid, n_snap=12)      # the first 120 time units of the same run
ax[0].plot(grid, U(grid), 'k-', lw=2, label='$U(x)$')
for k, c in zip([11, 5, 2, 0], plt.cm.YlOrRd(np.linspace(0.9, 0.3, 4))):
    ax[0].fill_between(grid, U(grid), U(grid) + V_early[k], color=c, alpha=0.55, lw=0)
    ax[0].plot(grid, U(grid) + V_early[k], color=c, lw=1.4, label=f'$U + V$ at $t = {10 * (k + 1)}$')
ax[0].set(xlabel='$x$', ylabel='energy / $k_BT$', xlim=(-1.8, 1.8), ylim=(-0.5, 15), title='hills fill the wells')
ax[0].legend(fontsize=8, loc='upper center')
tt = (np.arange(len(x_meta)) + 1) * 0.5
ax[1].plot(tt[:1600], x_meta[:1600], lw=0.6, color='steelblue')
ax[1].axhline(0, color='crimson', ls='--', lw=1)
ax[1].set(xlabel='time', ylabel='$x$', title='the same run: crossing after crossing', xlim=(0, 800), ylim=(-2, 2))
sel = np.abs(grid) < 1.45
for V, scale, c, lab in [(V_meta[-1], 1.0, 'darkorange', 'ordinary, $-V$'), (V_wt[-1], (1 + dT) / dT, 'crimson', r'well-tempered, $-\frac{T + \Delta T}{\Delta T} V$')]:
    Fest = -scale * V
    ax[2].plot(grid[sel], Fest[sel] - 0.5 * (Fest[grid < 0].min() + Fest[grid > 0].min()), color=c, lw=1.8, label=lab)
ax[2].plot(grid[sel], U(grid[sel]), 'k--', lw=1.6, label='exact')
ax[2].set(xlabel='$x$', ylabel='$F(x) / k_BT$', ylim=(-0.8, 12), title='estimates at $t = 4000$')
ax[2].legend(fontsize=8, loc='upper center')
for a in ax:
    a.grid(True, ls=':', alpha=0.5)
fig.tight_layout()
plt.show()
```

The particle that needed thousands of time units to cross once now crosses after thirty, and then goes back and forth freely. The well-tempered estimate settles to within about a tenth of $k_B T$ of the exact barrier. The ordinary one fluctuates around it by about half a $k_B T$, and that ripple never dies out; averaging the bias over time removes most of it.

### Run it live

The widget runs metadynamics on the same double well, with overdamped dynamics. Start with the bias off and watch the particle stay in its well. Switch the bias on: the hills pile up under the particle, the well fills, and the particle crosses. The right panel compares the negative of the bias with the exact profile. Large hills fill the well quickly and leave a rough estimate; small hills are slow and smooth. The well-tempered switch makes the hills shrink as they accumulate, and the error in the barrier settles down.

```{anywidget} ../widgets/metadynamics.mjs
{"kT": 0.15, "height": 0.03, "width": 0.1}
```

### Replica exchange

Both methods above need a coordinate to bias. **Replica exchange**, also called parallel tempering, needs none. It uses the one variable that helps every barrier at once, the temperature.

Run $R$ copies of the system, the **replicas**, at temperatures $T_1 < T_2 < \dots < T_R$, with $T_1$ the temperature of interest and $T_R$ high enough that barriers are crossed easily. At intervals, propose to swap the configurations of two neighbouring replicas. The replicas are independent, so their joint distribution is the product $e^{-\beta_i U(x_i)}\, e^{-\beta_j U(x_j)}$, and the swap is a Monte Carlo move in the joint system. [Detailed balance](../4_ising/02_MCMC.md) with the Metropolis rule requires the acceptance probability

$$
p_{\rm acc} = \min\!\left\{1,\ \frac{e^{-\beta_i U(x_j)}\, e^{-\beta_j U(x_i)}}{e^{-\beta_i U(x_i)}\, e^{-\beta_j U(x_j)}}\right\} = \min\!\Big\{1,\ e^{(\beta_i - \beta_j)\,[U(x_i) - U(x_j)]}\Big\} .
$$

If the colder replica happens to hold the configuration of higher energy the swap is always accepted, and otherwise with a Boltzmann factor. Each temperature keeps sampling its own canonical distribution, exactly. But a given configuration now wanders up and down the ladder of temperatures: it crosses barriers while it is hot and brings the new state down when it cools.

```{code-cell} python
@njit
def replica_exchange(kTs, n_blocks, seed, block=50, dt=0.01, gamma=5.0):
    '''Langevin replicas at the temperatures kTs. Every `block` steps neighbours try to swap configurations.'''
    np.random.seed(seed)
    R = len(kTs)
    x = -np.ones(R); v = np.sqrt(kTs) * np.random.randn(R)
    walker = np.arange(R)                                      # which walker sits at each temperature
    xs = np.empty((n_blocks, R)); who = np.empty((n_blocks, R), dtype=np.int64)
    accepted = np.zeros(R - 1)
    for b in range(n_blocks):
        for r in range(R):                                     # ordinary dynamics at each temperature
            c1 = np.exp(-gamma * dt); c2 = np.sqrt(kTs[r] * (1 - c1 * c1))
            xr = x[r]; vr = v[r]; f = force(xr)
            for i in range(block):
                vr += 0.5 * dt * f; xr += 0.5 * dt * vr
                vr = c1 * vr + c2 * np.random.randn()
                xr += 0.5 * dt * vr; f = force(xr); vr += 0.5 * dt * f
            x[r] = xr; v[r] = vr
        for r in range(b % 2, R - 1, 2):                       # swap attempts between neighbours
            dbeta = 1 / kTs[r] - 1 / kTs[r + 1]
            dU = DU * (x[r]**2 - 1)**2 - DU * (x[r + 1]**2 - 1)**2
            if np.random.rand() < np.exp(dbeta * dU):
                x[r], x[r + 1] = x[r + 1], x[r]
                walker[r], walker[r + 1] = walker[r + 1], walker[r]
                v[r] = np.sqrt(kTs[r]) * np.random.randn()     # fresh velocities at the new temperatures
                v[r + 1] = np.sqrt(kTs[r + 1]) * np.random.randn()
                accepted[r] += 1
        xs[b] = x; who[b] = walker
    return xs, who, accepted / (n_blocks / 2)

kTs = 8.0 ** (np.arange(6) / 5)                                # geometric ladder from kT = 1 to kT = 8
xs, who, acc = replica_exchange(kTs, 2000, seed=1)             # 1000 time units for each replica
print('temperatures kT:', np.round(kTs, 2))
print('swap acceptance:', np.round(acc, 2))
print(f'hops at kT = 1 in 1000 time units: {count_hops(xs[:, 0])}   (a single run: {count_hops(x_free)});   fraction on the right: {np.mean(xs[:, 0] > 0):.2f}')
```

```{code-cell} python
:tags: [hide-input]
# fig: fe_remd
# Replica exchange: one walker's path through the temperatures, the coldest replica, and its histogram
tb = (np.arange(len(xs)) + 1) * 0.5
level = np.argmax(who == 0, axis=1)                             # temperature index of walker 0
fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
ax[0].step(tb[:400], kTs[level[:400]], where='post', color='darkorange', lw=1)
ax[0].set(yscale='log', xlabel='time', ylabel='$k_BT$ of one walker', yticks=kTs, yticklabels=[f'{t:.1f}' for t in kTs],
          title='a random walk in temperature')
ax[0].minorticks_off()
ax[1].plot(tb, xs[:, 0], '.', ms=2, color='steelblue')
ax[1].axhline(0, color='crimson', ls='--', lw=1)
ax[1].set(xlabel='time', ylabel='$x$ in the replica at $k_BT = 1$', ylim=(-1.8, 1.8), title='the cold replica visits both wells')
ax[2].hist(xs[:, 0], bins=np.linspace(-1.6, 1.6, 41), density=True, color='steelblue', alpha=0.5, label='replica at $k_BT = 1$')
Zx = integrate.quad(lambda x: np.exp(-U(x)), -3, 3)[0]
ax[2].plot(xg, np.exp(-U(xg)) / Zx, 'k-', lw=1.8, label='Boltzmann')
ax[2].set(xlabel='$x$', ylabel='$P(x)$', title='and samples the right distribution')
ax[2].legend(fontsize=8.5, loc='upper center')
for a in ax[:2]:
    a.grid(True, ls=':', alpha=0.5)
fig.tight_layout()
plt.show()
```

The cold replica changes wells hundreds of times in a run where the single trajectory did not change once, and its histogram is the Boltzmann distribution at $k_B T = 1$. No coordinate was specified anywhere.

The price is the number of replicas. A swap is accepted only if the potential-energy distributions of neighbouring temperatures overlap, and those distributions narrow, relative to their separation, as the system grows. The spacing must shrink as $1/\sqrt{N}$ for $N$ degrees of freedom, so a solvated protein needs dozens of replicas where this toy needed six. Temperature also does nothing for barriers that are entropic, narrow passages that are equally hard to find at any temperature. Exchanges can be made in other parameters as well: swapping between the windows of an umbrella calculation, or between the $\lambda$ values of an alchemical one, is common practice.

## Practice

### The coordinate decides

Umbrella sampling and metadynamics accelerate motion along the coordinate that is biased, and only along it. If the slow motion of the system lies in another direction, the bias does not help, and the profile it produces can be misleading. The coordinate is called a **collective variable**, and choosing it is the hardest part of the calculation.

A two-dimensional example shows what goes wrong. Two valleys, A and B, run parallel to the $x$ axis. They are far apart in $x$ and close in $y$, so $x$ is the coordinate that distinguishes the states best and looks like the natural choice. But the valleys overlap in $x$, and the ridge between them must be crossed in $y$.

```{code-cell} python
KX, KY, XC, YC = 0.5, 30.0, 1.5, 0.5       # valley A around (-1.5, -0.5), valley B around (+1.5, +0.5)

@njit
def U2(x, y):
    a = KX * (x + XC)**2 + KY * (y + YC)**2
    b = KX * (x - XC)**2 + KY * (y - YC)**2
    m = min(a, b)
    return m - np.log(np.exp(m - a) + np.exp(m - b))            # -ln(exp(-a) + exp(-b))

@njit
def force2(x, y):
    a = KX * (x + XC)**2 + KY * (y + YC)**2
    b = KX * (x - XC)**2 + KY * (y - YC)**2
    m = min(a, b); wa = np.exp(m - a); wb = np.exp(m - b)
    fx = -2 * KX * (wa * (x + XC) + wb * (x - XC)) / (wa + wb)
    fy = -2 * KY * (wa * (y + YC) + wb * (y - YC)) / (wa + wb)
    return fx, fy

@njit
def sweep(centers, along_x, kappa, x, y, seed, n_steps=20_000, dt=0.01, gamma=5.0):
    '''Umbrella windows along x or along y, visited in order, each started where the previous one ended.'''
    np.random.seed(seed)
    c1 = np.exp(-gamma * dt); c2 = np.sqrt(1 - c1 * c1)
    vx = np.random.randn(); vy = np.random.randn()
    out = np.empty((len(centers), n_steps // 10, 2))
    for k in range(len(centers)):
        for i in range(n_steps):
            for half in range(2):                               # two half steps: B A (O) A B
                fx, fy = force2(x, y)
                if along_x: fx -= kappa * (x - centers[k])
                else: fy -= kappa * (y - centers[k])
                vx += 0.5 * dt * fx; vy += 0.5 * dt * fy
                if half == 0:
                    x += 0.5 * dt * vx; y += 0.5 * dt * vy
                    vx = c1 * vx + c2 * np.random.randn(); vy = c1 * vy + c2 * np.random.randn()
                    x += 0.5 * dt * vx; y += 0.5 * dt * vy
            if i % 10 == 0:
                out[k, i // 10, 0] = x; out[k, i // 10, 1] = y
    return out

print(f'energy at the minima: {U2(-XC, -YC):.2f} and {U2(XC, YC):.2f} kT;   at the saddle between them: {U2(0.0, 0.0):.2f} kT')
```

The exact profile along $x$ follows from integrating out $y$. Along $y$ it is computed by quadrature. Umbrella sampling is then run along each coordinate twice: once with the windows visited from A to B, and once from B to A, each window starting from the last configuration of the one before. The windows along $y$ are run ten times longer than those along $x$, for a reason that will appear.

```{code-cell} python
cx, kx = np.linspace(-2.5, 2.5, 21), 8.0
cy, ky = np.linspace(-0.8, 0.8, 21), 150.0
ex, ey = np.linspace(-3.2, 3.2, 81), np.linspace(-1.0, 1.0, 81)
xm, ym = 0.5 * (ex[1:] + ex[:-1]), 0.5 * (ey[1:] + ey[:-1])

runs = {'x, A to B': sweep(cx, True, kx, -XC, -YC, 1), 'x, B to A': sweep(cx[::-1].copy(), True, kx, XC, YC, 2),
        'y, A to B': sweep(cy, False, ky, -XC, -YC, 3, 200_000), 'y, B to A': sweep(cy[::-1].copy(), False, ky, XC, YC, 4, 200_000)}
prof = {}
with np.errstate(divide='ignore'):
    for name, r in runs.items():
        if name[0] == 'x':
            c = cx if 'A to B' in name else cx[::-1]
            prof[name] = -np.log(wham([w[200:, 0] for w in r], c, kx, ex)[0])
        else:
            c = cy if 'A to B' in name else cy[::-1]
            prof[name] = -np.log(wham([w[200:, 1] for w in r], c, ky, ey)[0])

Fx = -np.log(np.exp(-KX * (xm + XC)**2) + np.exp(-KX * (xm - XC)**2))
Fy = np.array([-np.log(integrate.quad(lambda x: np.exp(-U2(x, y)), -9, 9)[0]) for y in ym])
ia, ib = np.argmin(np.abs(xm + XC)), np.argmin(np.abs(xm - XC))
print(f'exact profile along x: barrier {Fx[len(xm) // 2] - Fx.min():.2f} kT;   along y: barrier {Fy[len(ym) // 2] - Fy.min():.2f} kT')
ja, jb = np.argmin(np.abs(ym + YC)), np.argmin(np.abs(ym - YC))
for cv, i, j in [('x', ia, ib), ('y', ja, jb)]:
    d = [prof[f'{cv}, {way}'][j] - prof[f'{cv}, {way}'][i] for way in ['A to B', 'B to A']]
    print(f'F(B) - F(A) from umbrella sampling along {cv}:  A to B {d[0]:+.2f} kT,   B to A {d[1]:+.2f} kT   (exact 0)')
```

```{code-cell} python
:tags: [hide-input]
# fig: fe_cv
# A poor and a good collective variable: the landscape, and umbrella sampling along x and along y in both directions
X, Y = np.meshgrid(np.linspace(-3.4, 3.4, 220), np.linspace(-1.15, 1.15, 160))
Z = -np.log(np.exp(-(KX * (X + XC)**2 + KY * (Y + YC)**2)) + np.exp(-(KX * (X - XC)**2 + KY * (Y - YC)**2)))
fig, ax = plt.subplots(1, 3, figsize=(12.5, 3.7))
cs = ax[0].contourf(X, Y, np.minimum(Z, 14), levels=np.arange(0, 14.1, 1), cmap='Blues_r')
for name, c in [('x, A to B', 'darkorange'), ('x, B to A', 'crimson')]:
    ax[0].plot(runs[name][:, 200:, 0].mean(1), runs[name][:, 200:, 1].mean(1), 'o-', color=c, ms=3.5, lw=1.2, label=f'window means, {name[3:]}')
ax[0].text(-XC, -YC - 0.42, 'A', ha='center', fontsize=12); ax[0].text(XC, YC + 0.28, 'B', ha='center', fontsize=12)
ax[0].set(xlabel='$x$', ylabel='$y$', title=r'$U(x, y) / k_BT$ and the windows along $x$')
ax[0].legend(fontsize=7.5, loc='lower right')
fig.colorbar(cs, ax=ax[0], pad=0.02)

def shifted(F):
    return F - F[np.isfinite(F)].min()

ax[1].plot(xm, shifted(Fx), 'k-', lw=1.8, label='exact $F(x)$')
ax[1].plot(xm, shifted(prof['x, A to B']), 'o', color='darkorange', ms=3.5, label='umbrella, A to B')
ax[1].plot(xm, shifted(prof['x, B to A']), 's', color='crimson', ms=3.5, label='umbrella, B to A')
ax[1].set(xlabel='$x$', ylabel='$F / k_BT$', ylim=(-0.5, 9), xlim=(-3, 3), title='along $x$: no barrier, and hysteresis')
ax[2].plot(ym, shifted(Fy), 'k-', lw=1.8, label='exact $F(y)$')
ax[2].plot(ym, shifted(prof['y, A to B']), 'o', color='darkorange', ms=3.5, label='umbrella, A to B')
ax[2].plot(ym, shifted(prof['y, B to A']), 's', color='crimson', ms=3.5, label='umbrella, B to A')
ax[2].set(xlabel='$y$', ylabel='$F / k_BT$', ylim=(-0.5, 9), title='along $y$: the barrier, both ways')
for a in ax[1:]:
    a.legend(fontsize=8, loc='upper center'); a.grid(True, ls=':', alpha=0.5)
fig.tight_layout()
plt.show()
```

Two things are wrong with $x$.

- **The exact profile hides the barrier.** $F(x)$ has a bump of less than half a $k_B T$ between the states, although every path from A to B climbs about $8\,k_B T$. At a given $x$ near the middle both valleys are populated, and the integral over $y$ averages over them. A profile is a projection, and a projection onto the wrong coordinate can make two states separated by a wall look like neighbours.
- **The calculation does not reproduce it.** The windows pull the system along its own valley, uphill, until it happens to fall across the ridge, and that happens at a different place on the way out and on the way back. The two sweeps disagree with each other and with the exact curve. This is **hysteresis**, and it means that the windows did not equilibrate in the direction that was not biased.

Along $y$ the profile shows the barrier, and the two sweeps agree with each other and with the exact curve to within a few tenths of $k_B T$. Even here the other coordinate is not free of charge: in the windows on the ridge the system must still diffuse in $x$ from one valley to the other, which is why these windows were run longer. A good collective variable is one whose value tells the states apart **and** along which the barrier lies, so that everything else relaxes quickly at each value. In a real system that knowledge comes from chemical insight, from trial and error, and increasingly from methods that learn the coordinate from data.

### Errors and diagnostics

A free-energy calculation always returns a number. Whether the number means anything has to be checked, and the examples above suggest how.

- **Overlap.** Plot the histograms of neighbouring windows, or the distributions of $\Delta U$ from the two ends of a stage. If they do not overlap, add intermediates.
- **Both directions.** Compute each stage forward and backward, and each profile by sweeping both ways. Agreement does not prove convergence, but disagreement proves the lack of it.
- **Time.** Split the run into blocks, as in the [Lennard-Jones lecture](md_lj.md), and estimate the free energy from each. A drift from block to block means that something slow has not relaxed.
- **Independent estimators.** FEP in each direction, BAR and TI use the same data differently. When the sampling is adequate they agree.
- **Closure.** Free energies around a closed cycle must sum to zero.

### Which method for which question

| Question | Method | What it needs | Where it fails |
|:---|:---|:---|:---|
| $\Delta F$ between two similar Hamiltonians | FEP in stages, BAR | samples at both ends of each stage | poor overlap between neighbours |
| $\Delta F$ along a smooth path | thermodynamic integration | $\langle \partial U/\partial\lambda \rangle$ at several $\lambda$ | steep integrand, too few points |
| Binding, solvation, mutation | alchemical cycle with the above | a path with a flat integrand | slow rearrangements at fixed $\lambda$ |
| Profile along a known coordinate | umbrella sampling with WHAM | overlapping windows | slow motion in other directions |
| Profile on an unexplored landscape | metadynamics | one to three good coordinates | hidden barriers, many coordinates |
| No good coordinate known | replica exchange | a ladder of temperatures | large systems, entropic barriers |

None of these gives a rate. A profile gives the exponential factor of a rate constant, and lecture 6.3 will supply the rest.

### Looking ahead

Two later lectures return to this problem from other directions. Every method here keeps the system at equilibrium, at each $\lambda$ or in each window. Lecture 6.4 will show that this is not necessary: the Jarzynski equality gives $\Delta F$ from the work of switching $\lambda$ at any speed, with FEP and thermodynamic integration as its instantaneous and infinitely slow limits. Lecture 7.4 replaces the simulation by a learned generator that proposes configurations directly, and uses the reweighting formula of this lecture to make its free energies exact.

## Takeaways

- **A free energy is a partition function, and a simulation computes averages.** Differences are ratios of partition functions, and those can be written as averages: $\Delta F = -k_B T \ln \langle e^{-\beta \Delta U} \rangle_0$.
- **Everything depends on overlap.** The average is decided by configurations typical of the target state. If the sampled state rarely visits them the cost grows exponentially, here as $e^{(d/\sigma)^2}$. Sample the broader state, use both ends (BAR), and connect distant states through stages.
- **Thermodynamic integration** measures the slope, $dF/d\lambda = \langle \partial U/\partial \lambda \rangle_\lambda$, and integrates. The path is a choice, and a path with a flat integrand matters more than the estimator. Alchemical paths and thermodynamic cycles turn binding and solvation into such calculations.
- **A profile $F(\xi) = -k_B T \ln P(\xi)$ cannot be sampled across a barrier.** Umbrella sampling holds the system at each value of the coordinate and WHAM joins the pieces; metadynamics fills the wells with a bias that becomes $-F$; replica exchange borrows barrier crossings from high temperature.
- **The collective variable decides success.** A poor one hides barriers and shows up as hysteresis. Check overlap, both directions, blocks in time and closure before believing a number.

## Problems

1. **How many samples does free-energy perturbation need?** For the displaced harmonic wells of this page, $U_0 = \tfrac{1}{2} k x^2$ and $U_1 = \tfrac{1}{2} k (x - d)^2$. (a) Show that in state 0 the energy difference $\Delta U$ is Gaussian with mean $\tfrac{1}{2} k d^2$ and variance $k d^2\, k_B T$, and verify $\langle e^{-\beta \Delta U} \rangle_0 = 1$. (b) Compute $\langle e^{-2\beta \Delta U} \rangle_0$ and show that the relative variance of the mean of $N$ samples of $e^{-\beta \Delta U}$ is $(e^{(d/\sigma)^2} - 1)/N$, with $\sigma^2 = k_B T/k$. (c) With $M$ equal stages the total cost is about $M\, e^{(d/\sigma)^2/M^2}$. Find the number of stages that minimises it and the displacement per stage at the optimum. What does the result say about how much neighbouring ensembles should overlap?

2. **An anharmonic perturbation (with an AI agent).** Take $U_0 = \tfrac{1}{2} x^2$ and $U_1 = \tfrac{1}{2} x^2 + x^4$ at $k_B T = 1$. (a) Compute the exact $\Delta F$ by numerical quadrature of the two partition functions. (b) Have an AI agent estimate $\Delta F$ by thermodynamic integration along $U(x; \lambda) = \tfrac{1}{2} x^2 + \lambda x^4$, sampling each $\lambda$ with the Metropolis algorithm. Verify that the result agrees with (a) within its statistical error, and that the integrand $\langle x^4 \rangle_\lambda$ at $\lambda = 0$ equals 3. (c) Show that $d^2F/d\lambda^2 = -\beta\, \mathrm{var}(\partial U/\partial\lambda) \le 0$ whenever $U$ is linear in $\lambda$, so that the integrand can only decrease along such a path. If the integrand is also convex, as it is in the figure of this page, on which side of the exact answer does the trapezoid rule land?

3. **Deriving and testing the acceptance ratio (with an AI agent).** (a) Show that for any constant $C$ and $f(z) = 1/(1 + e^z)$,

   $$
   \frac{\big\langle f\big(\beta[\Delta U - C]\big) \big\rangle_0}{\big\langle f\big(-\beta[\Delta U - C]\big) \big\rangle_1} = e^{-\beta(\Delta F - C)} .
   $$

   (b) Setting $C = \Delta F$ gives the equation of this page for equal sample sizes. Why is an estimator built from $f$ better behaved than one built from $e^{-\beta \Delta U}$? (c) Have an AI agent apply forward FEP, reverse FEP and BAR to the stiffness change $k_0 = 1 \to k_1 = 3$ of a single harmonic mode. Verify all three against $\tfrac{1}{2} \ln 3$, and verify that the spread of the reverse estimate over repeated runs does not fall as $1/\sqrt{N}$, as this page predicts for $k_1 > 2k_0$.

4. **Umbrella integration (with an AI agent).** In a window with a stiff spring, $w_k = \tfrac{1}{2}\kappa(\xi - \xi_k)^2$, the profile is nearly linear across the window. (a) Show that the mean position then satisfies $F'(\bar{\xi}_k) \approx \kappa\,(\xi_k - \bar{\xi}_k)$: the spring measures the mean force. (b) Have an AI agent run umbrella windows on the double well of this page, compute the mean force in each window from this formula, and integrate it over $\xi$ with the trapezoid rule. Verify the barrier against $8\,k_B T$ and the whole curve against $U(x)$. (c) This is thermodynamic integration along the coordinate. Which quantity plays the role of $\lambda$, and which the role of $\langle \partial U/\partial\lambda \rangle$? What replaces the requirement that histograms overlap?

5. **What well-tempered metadynamics converges to.** In the long-time limit the bias grows at a rate proportional to the hill height times the probability of visiting each point, $\dot{V}(\xi) \propto e^{-V(\xi)/k_B \Delta T}\, P_V(\xi)$, where $P_V(\xi) \propto e^{-\beta[F(\xi) + V(\xi)]}$ is the distribution sampled under the current bias. (a) The bias keeps its shape only if $\dot{V}$ is the same at every $\xi$. Show that this requires $V(\xi) = -\frac{\Delta T}{T + \Delta T} F(\xi)$ up to a constant. (b) Show that the coordinate is then distributed as $e^{-F(\xi)/k_B(T + \Delta T)}$. (c) A barrier is $12\,k_B T$ high. Which $\Delta T$ reduces the effective barrier to $3\,k_B T$? (d) Use the widget above at $k_B T = 0.15$: record the error in the barrier after a fixed number of crossings with the well-tempered switch off and on, for two hill heights, and explain the trend.

## References

- R. W. Zwanzig, *High-temperature equation of state by a perturbation method. I. Nonpolar gases*, J. Chem. Phys. **22**, 1420 (1954).
- J. G. Kirkwood, *Statistical mechanics of fluid mixtures*, J. Chem. Phys. **3**, 300 (1935).
- C. H. Bennett, *Efficient estimation of free energy differences from Monte Carlo data*, J. Comput. Phys. **22**, 245 (1976).
- B. Widom, *Some topics in the theory of fluids*, J. Chem. Phys. **39**, 2808 (1963).
- G. M. Torrie and J. P. Valleau, *Nonphysical sampling distributions in Monte Carlo free-energy estimation: umbrella sampling*, J. Comput. Phys. **23**, 187 (1977).
- S. Kumar, J. M. Rosenberg, D. Bouzida, R. H. Swendsen and P. A. Kollman, *The weighted histogram analysis method for free-energy calculations on biomolecules. I. The method*, J. Comput. Chem. **13**, 1011 (1992).
- A. Laio and M. Parrinello, *Escaping free-energy minima*, Proc. Natl. Acad. Sci. USA **99**, 12562 (2002).
- A. Barducci, G. Bussi and M. Parrinello, *Well-tempered metadynamics: a smoothly converging and tunable free-energy method*, Phys. Rev. Lett. **100**, 020603 (2008).
- Y. Sugita and Y. Okamoto, *Replica-exchange molecular dynamics method for protein folding*, Chem. Phys. Lett. **314**, 141 (1999).
- D. Frenkel and B. Smit, *Understanding Molecular Simulation*, 2nd ed. (Academic Press, 2002), chapter 7.
