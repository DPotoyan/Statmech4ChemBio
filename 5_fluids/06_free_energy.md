---
kernelspec:
  name: python3
  display_name: Python 3
---

# Free-Energy Differences

[Slides for this lecture](https://dpotoyan.github.io/Statmech4ChemBio/slides/5_fluids/06_free_energy.html)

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

- A free energy is the logarithm of a partition function. It is not the average of anything a simulation visits. A **free-energy difference** is a ratio of partition functions, and a ratio can be written as an average.
- **Free-energy perturbation** gives the difference between two potentials from a simulation of one of them: $\Delta F = -k_BT\ln\langle e^{-\beta\Delta U}\rangle_0$. The formula is exact.
- It works only if the two states **overlap**. The average is decided by configurations typical of the target state, and the number of samples needed grows exponentially with the distance between the states.
- The averages $\langle\Delta U\rangle_0$ and $\langle\Delta U\rangle_1$ bound $\Delta F$ from above and below. The **Bennett acceptance ratio** combines samples of both states into the best estimate.
- States that do not overlap are connected through intermediates. In the limit of many stages this is **thermodynamic integration**: $dF/d\lambda = \langle\partial U/\partial\lambda\rangle_\lambda$.
- The path need not be physical. **Alchemical** paths and thermodynamic cycles give binding and solvation free energies, and inserting a test particle gives the chemical potential.
- A free energy can also be a **profile along a coordinate**. **Umbrella sampling** holds the simulation on top of a barrier with a known bias, and then removes the bias.

:::

### An average that never converges

[Lecture 5.5](05_lj_fluid.md) measured the energy, the pressure and the structure of a liquid. Each of them has a value in every configuration, and a simulation averages those values. The free energy is different. It is $F = -k_BT\ln Z$, a property of the whole distribution, and no configuration has a free energy.

One can still force $F$ into the form of an average. For a potential $U$ in a volume $\Omega$ of configuration space, $\langle e^{+\beta U}\rangle = \Omega/Z$, so that $F = k_BT\ln\langle e^{\beta U}\rangle$ up to a constant. The figure tries this for three harmonic oscillators.

```{code-cell} python
:tags: [hide-input]
# fig: fe_average
from scipy import integrate, optimize, special

rng = np.random.default_rng(0)
count = np.arange(1, 100001)

fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"wspace": 0.3})
for color in (TEAL, ORANGE, PURPLE):
    U = 0.5 * (rng.standard_normal((len(count), 3))**2).sum(axis=1)   # three modes, in units of kT
    ax.semilogx(count, np.cumsum(U) / count, color=color, lw=1.6)
    bx.semilogx(count, np.logaddexp.accumulate(U) - np.log(count), color=color, lw=1.6)
ax.axhline(1.5, color=GRAY, lw=1, ls="--")
ax.text(6e4, 1.36, "exact", color=GRAY, ha="right")
ax.set_ylim(0.5, 2.5); ax.set_xlim(1, 1e5); bx.set_xlim(1, 1e5)
ax.set_xlabel("number of samples"); ax.set_ylabel(r"running average of $U/k_BT$")
bx.set_xlabel("number of samples"); bx.set_ylabel(r"running $\ln\langle e^{\beta U}\rangle$")
plt.show()
```

Fig. Three independent sets of samples of three harmonic oscillators at equilibrium. Left: the running average of the potential energy. Right: the running estimate of $\ln\langle e^{\beta U}\rangle$, which would give the free energy.

- **The energy settles** at $\tfrac32k_BT$ after a few thousand samples, in all three runs.
- **The exponential average never settles.** It jumps each time a sample of record energy arrives, and the three runs disagree. The average is decided by configurations of high energy, which a simulation at equilibrium does not visit.
- **Chemistry rarely needs $F$ itself.** It needs differences: between a bound and a free ligand, between two conformations, between a solute in water and in vacuum. Can a difference be averaged?
- **Why does the same formula succeed for one pair of states and fail for another?**
- **How can a path that no molecule could follow give a binding free energy?**

### Differences are averages

Take two states of the same system with potentials $U_0$ and $U_1$: a ligand and its methylated analogue, a solute with and without its charges, a spring before and after it is stiffened. Their free-energy difference is $\Delta F = -k_BT\ln(Z_1/Z_0)$, and the ratio of the two configurational integrals is an average over one of the states.

:::{important} **Free-energy perturbation**

$$
\Delta F = F_1 - F_0 = -k_BT\ln\big\langle e^{-\beta\Delta U}\big\rangle_0, \qquad \Delta U = U_1 - U_0
$$

- $\langle\cdot\rangle_0$: an average over configurations sampled in state 0.
- $\Delta U$: the energy that a configuration would gain if the potential were switched from $U_0$ to $U_1$.
- The formula is exact for any two potentials, large changes included (Zwanzig, 1954).
- Recipe: simulate state 0, evaluate the energy of each saved configuration in state 1, average the Boltzmann factor of the difference.

:::

:::{tip} **Going further: the perturbation formula and its expansion**
:class: dropdown

**Step 1: a difference of free energies is a ratio.** With $F = -k_BT\ln Z$ for each state,

$$
e^{-\beta\Delta F} = \frac{Z_1}{Z_0} = \frac{\int e^{-\beta U_1}\,dx}{\int e^{-\beta U_0}\,dx}
$$

**Step 2: multiply and divide by $e^{-\beta U_0}$** inside the upper integral. The ratio becomes an average over state 0:

$$
\frac{Z_1}{Z_0} = \frac{\int e^{-\beta(U_1 - U_0)}\,e^{-\beta U_0}\,dx}{\int e^{-\beta U_0}\,dx} = \big\langle e^{-\beta\Delta U}\big\rangle_0
$$

**Step 3: expand the logarithm in cumulants** ([Appendix A1](../appendix_a/a1_gaussian.md)), for a small change:

$$
\Delta F = \langle\Delta U\rangle_0 - \frac{\beta}{2}\big\langle(\Delta U - \langle\Delta U\rangle_0)^2\big\rangle_0 + \dots
$$

- The first term is first-order perturbation theory: the new energy averaged over the old distribution.
- The second term is negative. The system relaxes in the new potential, and that lowers the free energy.
- If $\Delta U$ has a Gaussian distribution the series stops there, and the two terms are exact.
- $\ln\langle e^{-\beta\Delta U}\rangle_0$ is the cumulant generating function of $\Delta U$. The average is importance sampling ([Lecture 4.2](../4_ising/01_MC.md)) with state 0 as the proposal.

:::

:::{note} **Example: a Gaussian energy difference**

In a simulation of state 0 the energy difference $\Delta U$ has a Gaussian distribution with mean $5.0\,k_BT$ and standard deviation $2.0\,k_BT$. Find $\Delta F$. Which values of $\Delta U$ decide the average?

**Solution.** For a Gaussian the cumulant expansion stops at the second term:

$$
\Delta F = \langle\Delta U\rangle_0 - \frac{\beta s^2}{2} = 5.0\,k_BT - \frac{(2.0)^2}{2}\,k_BT = 3.0\,k_BT
$$

The integrand of the average is the Gaussian multiplied by $e^{-\beta\Delta U}$. That is a Gaussian of the same width, centered at $\langle\Delta U\rangle_0 - \beta s^2 = 1.0\,k_BT$, two standard deviations below the mean. One sample in forty lies beyond that point, so a few thousand samples are enough. With a standard deviation of $4\,k_BT$ the center would move four standard deviations down, where one sample in 30 000 falls.
:::

### The overlap problem

The example shows what the formula needs: samples of state 0 that look like state 1. A model with an exact answer shows what happens without them. Take a harmonic well and the same well moved by a distance $d$:

$$
U_0 = \tfrac12kx^2, \qquad U_1 = \tfrac12k(x - d)^2, \qquad \Delta F = 0
$$

Moving a well does not change its free energy. Lengths are measured in units of the thermal width $\sigma = \sqrt{k_BT/k}$, and the samples of state 0 are Gaussian random numbers, so the estimator is the only source of error.

```{code-cell} python
:tags: [hide-input]
def fep(dU):
    """Free-energy perturbation: -ln <exp(-dU)>, for dU = (U1 - U0)/kT on samples of state 0."""
    return -(special.logsumexp(-dU) - np.log(len(dU)))

rng = np.random.default_rng(0)
N = 2000
print("  d     <dU>_0    estimate of dF   (exact: 0)")
for d in (1, 2, 4):
    x = rng.standard_normal(N)                       # samples of state 0
    dU = 0.5 * (x - d)**2 - 0.5 * x**2               # U1 - U0 for each sample
    print(f"  {d}     {dU.mean():5.2f}      {fep(dU):6.3f}")
```

```{code-cell} python
:tags: [hide-input]
# fig: fe_overlap
rng = np.random.default_rng(1)
gauss = lambda u, mu, s: np.exp(-0.5 * ((u - mu) / s)**2) / (s * np.sqrt(2 * np.pi))

fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.6), gridspec_kw={"wspace": 0.28})
for a, d in zip(axes[:2], (1, 4)):
    x = rng.standard_normal(N)
    dU = 0.5 * (x - d)**2 - 0.5 * x**2
    u = np.linspace(-d * d / 2 - 3.6 * d, d * d / 2 + 3.6 * d, 400)
    a.hist(dU, bins=40, density=True, color=TEAL, alpha=0.4)
    a.plot(u, gauss(u, d * d / 2, d), color=TEAL)
    a.plot(u, gauss(u, -d * d / 2, d), color=CARDINAL)
    a.fill_between(u, gauss(u, -d * d / 2, d), color=CARDINAL, alpha=0.12)
    a.set_xlabel(r"energy difference $\Delta U/k_BT$"); a.set_yticks([])
    a.set_ylim(0, 1.3 * gauss(0, 0, d))
    a.text(0.5, 0.93, rf"$d = {d}\,\sigma$", transform=a.transAxes, ha="center")
axes[0].set_ylabel("probability density")
axes[1].text(0.68, 0.81, "samples", color=TEAL, transform=axes[1].transAxes, ha="center")
axes[1].text(0.32, 0.81, "integrand", color=CARDINAL, transform=axes[1].transAxes, ha="center")

cx = axes[2]
for d in np.arange(0.5, 6.01, 0.5):
    est = [fep(0.5 * ((x := rng.standard_normal(N)) - d)**2 - 0.5 * x**2) for _ in range(30)]
    cx.plot(np.full(30, d), est, "o", ms=3.5, color=TEAL, alpha=0.5)
cx.axhline(0, color=GRAY, lw=1)
cx.axvline(np.sqrt(np.log(N)), color=CARDINAL, lw=1.4, ls="--")
cx.text(np.sqrt(np.log(N)) - 0.15, 3.6, r"$e^{(d/\sigma)^2} = N$", color=CARDINAL, ha="right")
cx.set_xlabel(r"displacement $d/\sigma$"); cx.set_ylabel(r"estimate of $\Delta F/k_BT$")
plt.show()
```

Fig. Free-energy perturbation between two displaced wells, with 2000 samples of state 0. Left and middle: the histogram of $\Delta U$ in the samples (teal) and the integrand of the average, $P_0(\Delta U)\,e^{-\beta\Delta U}$ (red), for a small and a large displacement. Right: thirty independent estimates at each displacement. The exact answer is zero.

- **At $d = \sigma$ the samples cover the integrand**, and the estimate is right.
- **At $d = 4\,\sigma$ they do not reach it.** The estimate is set by the one or two samples that lie farthest into the tail.
- **The scatter takes off where $e^{(d/\sigma)^2}$ passes the number of samples** (dashed line). Most estimates are then too high, and the error changes from run to run.

The red curve has a meaning of its own. It is the distribution that $\Delta U$ would have in a simulation of state 1.

:::{important} **Overlap**

$$
P_1(\Delta U) = P_0(\Delta U)\,e^{-\beta(\Delta U - \Delta F)}
$$

- $P_0$, $P_1$: the distributions of the energy difference $\Delta U$ in simulations of state 0 and of state 1.
- The perturbation average is decided by the configurations that are typical of state 1.
- If state 0 almost never visits them, the two distributions do not **overlap**, and the estimate fails.
- For the displaced wells the number of samples needed is $N \gtrsim e^{(d/\sigma)^2}$.

:::

:::{tip} **Going further: the energy difference in the two states**
:class: dropdown

**Step 1: the distribution of $\Delta U$ in state 1** is an average of a delta function ([Appendix A3](../appendix_a/a3_delta_fourier.md)):

$$
P_1(u) = \frac{1}{Z_1}\int\delta\big(u - \Delta U(x)\big)\,e^{-\beta U_1(x)}\,dx
$$

**Step 2: write $U_1 = U_0 + \Delta U$.** The delta function sets $\Delta U = u$, so that factor leaves the integral:

$$
P_1(u) = \frac{e^{-\beta u}}{Z_1}\int\delta\big(u - \Delta U(x)\big)\,e^{-\beta U_0(x)}\,dx = e^{-\beta u}\,\frac{Z_0}{Z_1}\,P_0(u)
$$

**Step 3: insert $Z_0/Z_1 = e^{\beta\Delta F}$:**

$$
P_1(u) = P_0(u)\,e^{-\beta(u - \Delta F)}
$$

- Integrating both sides over $u$ gives back the perturbation formula.
- The two distributions cross at $u = \Delta F$, and $\ln(P_1/P_0)$ is a straight line of slope $-\beta$. Two histograms give $\Delta F$ by eye.
- $P_1$ is $P_0$ tilted by an exponential, the construction of large deviation theory ([Appendix A6](../appendix_a/a6_large_deviations.md)). The free energy is the cumulant generating function, and the tilted distribution shows which fluctuations dominate it.
- The same relation for the work done in a switch of finite duration is the Crooks theorem of Lecture 6.6.

:::

:::{tip} **Going further: how many samples perturbation needs**
:class: dropdown

**Step 1: the energy difference of the displaced wells.** In units of $k_BT$ and $\sigma$, with $x$ a standard Gaussian variable,

$$
\Delta U = \tfrac12(x - d)^2 - \tfrac12x^2 = \tfrac12d^2 - d\,x
$$

**Step 2: the first two moments of the Boltzmann factor.** With $\langle e^{ax}\rangle = e^{a^2/2}$ for a standard Gaussian,

$$
\big\langle e^{-\Delta U}\big\rangle_0 = e^{-d^2/2}\,e^{d^2/2} = 1, \qquad \big\langle e^{-2\Delta U}\big\rangle_0 = e^{-d^2}\,e^{2d^2} = e^{d^2}
$$

**Step 3: the error of the mean of $N$ samples**, relative to the mean:

$$
\frac{\sigma_{\rm mean}^2}{\rm mean^2} = \frac{e^{d^2} - 1}{N} \quad\Longrightarrow\quad N \gtrsim e^{d^2}
$$

- The first moment is $e^{-\beta\Delta F} = 1$, as it must be.
- The cost is exponential in the square of the distance between the states.
- For $n$ independent coordinates the exponents add. A change that is small for each atom is large for the molecule.

:::

:::{note} **Example: how many samples?**

(a) How many samples does perturbation need for wells displaced by $1\,\sigma$, $2\,\sigma$ and $4\,\sigma$? (b) A mutation shifts the equilibrium positions of 20 atoms by half a thermal width in each of their 60 coordinates. How many samples are needed?

**Solution.** (a) With $N \simeq e^{(d/\sigma)^2}$,

$$
e^{1} = 3, \qquad e^{4} = 55, \qquad e^{16} = 9\times10^{6}
$$

(b) The exponents of the 60 coordinates add:

$$
N \simeq e^{60\times(0.5)^2} = e^{15} = 3\times10^{6}
$$

No atom moves far, and still the calculation takes millions of independent samples. Overlap is lost in many dimensions long before it is lost in any single one.
:::

The widget draws the samples for you. Raise the displacement and watch the histogram leave the red curve.

```{anywidget} ../widgets/fep_overlap.mjs
{"d": 2, "n": 1000}
```

- **Thirty sets of samples give thirty estimates** (right). They agree while the histogram covers the red curve.
- **At $d = 3$ the largest single term carries a sixth of the average.** One sample decides the answer.
- **More samples help slowly.** Each unit of displacement beyond the reach of the samples costs another large factor.

### Direction matters

Perturbation can be run in either direction. Sampling state 1 and switching back gives $\Delta F = +k_BT\ln\langle e^{+\beta\Delta U}\rangle_1$. The two directions are the same identity and behave very differently.

Take a molecule with $n = 10$ harmonic modes whose force constants all change from $k_0$ to $k_1 = 4k_0$, so that every frequency doubles. The exact answer is $\Delta F = \tfrac{n}{2}k_BT\ln(k_1/k_0) = 6.93\,k_BT$.

```{code-cell} python
:tags: [hide-input]
n_modes, k0, k1 = 10, 1.0, 4.0
exact = 0.5 * n_modes * np.log(k1 / k0)

def r2(k, N, n=n_modes):
    """Sum of the squared coordinates of n modes, for N samples at force constant k."""
    return (rng.standard_normal((N, n))**2).sum(axis=1) / k

def bar(dU0, dU1):
    """Bennett acceptance ratio. dU0, dU1: (U1 - U0)/kT on samples of state 0 and of state 1."""
    M = np.log(len(dU1) / len(dU0))
    g = lambda dF: special.expit(M - (dU0 - dF)).sum() - special.expit((dU1 - dF) - M).sum()
    return optimize.brentq(g, -500, 500)

rng = np.random.default_rng(2)
Ns = [100, 300, 1000, 3000, 10000, 30000, 100000]
half = 0.5 * (k1 - k0)
forward = np.array([[fep(half * r2(k0, N)) for _ in range(30)] for N in Ns])      # soft to stiff
reverse = np.array([[-fep(-half * r2(k1, N)) for _ in range(30)] for N in Ns])    # stiff to soft
both = np.array([[bar(half * r2(k0, N), half * r2(k1, N)) for _ in range(30)] for N in Ns])
print(f"exact: {exact:.2f} kT        bounds: {half * n_modes / k1:.2f} and {half * n_modes / k0:.2f} kT")
print("samples   soft to stiff   stiff to soft   both (Bennett)")
for i in (2, 4, 6):
    print(f"{Ns[i]:7d}   {forward[i].mean():.2f} +- {forward[i].std():.2f}    "
          f"{reverse[i].mean():.2f} +- {reverse[i].std():.2f}    {both[i].mean():.2f} +- {both[i].std():.2f}")
```

```{code-cell} python
:tags: [hide-input]
# fig: fe_convergence
fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"wspace": 0.3})
series = ((forward, TEAL, "soft to stiff"), (reverse, ORANGE, "stiff to soft"), (both, CARDINAL, "both states (Bennett)"))
for res, color, label in series:
    ax.errorbar(Ns, res.mean(axis=1), res.std(axis=1), fmt="o-", color=color, ms=4, lw=1.6, capsize=3, label=label)
ax.axhline(exact, color=GRAY, lw=1)
ax.set_xscale("log"); ax.set_ylim(4.9, 8.2)
ax.set_xlabel("samples from each state"); ax.set_ylabel(r"estimate of $\Delta F/k_BT$")
fig.legend(loc="lower center", bbox_to_anchor=(0.5, 0.93), ncol=3)

modes = np.arange(1, 25, 2)
err = np.zeros((3, len(modes)))
for j, m in enumerate(modes):
    ex = 0.5 * m * np.log(k1 / k0)
    runs = np.array([[fep(half * (a := r2(k0, 2000, m))), -fep(-half * (b := r2(k1, 2000, m))),
                      bar(half * a, half * b)] for _ in range(30)])
    err[:, j] = np.sqrt(((runs - ex)**2).mean(axis=0))
for e, (_, color, _) in zip(err, series):
    bx.semilogy(modes, e, "o-", color=color, ms=4, lw=1.6)
bx.set_xlabel("number of modes $n$"); bx.set_ylabel(r"error of $\Delta F/k_BT$")
plt.show()
```

Fig. Stiffening every mode of a molecule by a factor of four. Left: three estimators against the number of samples, for ten modes, with the scatter over thirty repeats. The gray line is the exact answer. Right: the root mean squared error with 2000 samples from each state, against the number of modes.

- **From the soft state to the stiff one, perturbation converges.** The broad distribution of the soft state contains the narrow one.
- **From the stiff state to the soft one it does not.** After $10^5$ samples it is still $0.3\,k_BT$ too low, and its scatter has not shrunk. The stiff state never visits the large displacements that dominate the average.
- **Each direction errs on its own side**: forward too high, reverse too low.
- **Every added mode costs a constant factor**, since the overlap is a product over the modes. The error grows exponentially with the size of the molecule.

The two one-sided errors are not an accident. The mean energy differences in the two states bracket the answer.

:::{important} **Bounds from the two directions**

$$
\langle\Delta U\rangle_1 \;\le\; \Delta F \;\le\; \langle\Delta U\rangle_0
$$

- $\langle\Delta U\rangle_0$, $\langle\Delta U\rangle_1$: the mean of $U_1 - U_0$ in simulations of state 0 and of state 1.
- The upper bound is the Gibbs-Bogoliubov inequality of [Lecture 4.4](../4_ising/03_MF.md).
- The two bounds are close when the states overlap, and far apart when they do not.
- **Sample the broader state.** Inserting a particle is easier than deleting one for this reason.

:::

:::{tip} **Going further: the bounds from Jensen's inequality**
:class: dropdown

**Step 1: the exponential is convex**, so $\langle e^{y}\rangle \ge e^{\langle y\rangle}$ for any random variable $y$. With $y = -\beta\Delta U$ in state 0,

$$
e^{-\beta\Delta F} = \big\langle e^{-\beta\Delta U}\big\rangle_0 \ge e^{-\beta\langle\Delta U\rangle_0} \quad\Longrightarrow\quad \Delta F \le \langle\Delta U\rangle_0
$$

**Step 2: the reverse direction.** With $y = +\beta\Delta U$ in state 1,

$$
e^{+\beta\Delta F} = \big\langle e^{+\beta\Delta U}\big\rangle_1 \ge e^{+\beta\langle\Delta U\rangle_1} \quad\Longrightarrow\quad \Delta F \ge \langle\Delta U\rangle_1
$$

**Step 3: the gap is a relative entropy.** With $p_0 = e^{-\beta U_0}/Z_0$ and $p_1 = e^{-\beta U_1}/Z_1$, so that $\ln(p_0/p_1) = \beta(\Delta U - \Delta F)$,

$$
\langle\Delta U\rangle_0 - \Delta F = k_BT\int p_0\,\ln\frac{p_0}{p_1}\,dx \;\ge\; 0
$$

- The gap is $k_BT$ times the relative entropy of the two distributions, which is zero only if they are the same. It measures the lack of overlap in units of $k_BT$.
- A finite sample misses the rare configurations with the largest weights. The estimate is then pulled toward the bound of its own direction.
- Switching the potential suddenly costs the work $\langle\Delta U\rangle_0$ on average. The gap is the work dissipated, and the bound is the second law (Lecture 6.6).

:::

:::{note} **Example: bracketing the free energy of a stiffer spring**

One harmonic mode is stiffened from $k_0$ to $k_1 = 4k_0$. Evaluate the two bounds and compare with the exact $\Delta F$.

**Solution.** The energy difference is $\Delta U = \tfrac12(k_1 - k_0)x^2$, and by equipartition $\langle x^2\rangle = k_BT/k$ in each state:

$$
\begin{aligned}
\langle\Delta U\rangle_0 &= \frac{k_1 - k_0}{2k_0}\,k_BT = 1.5\,k_BT \\[1ex]
\langle\Delta U\rangle_1 &= \frac{k_1 - k_0}{2k_1}\,k_BT = 0.375\,k_BT
\end{aligned}
$$

The exact value is $\tfrac12k_BT\ln4 = 0.69\,k_BT$, inside the bracket. For ten modes all three numbers are ten times larger: 3.75, 6.93 and 15. The bracket is wide, which says that the two states overlap poorly.
:::

### The Bennett acceptance ratio

If samples of both states are available, neither direction should be used alone. Bennett asked which combination of the two sets has the smallest statistical error. The answer is an equation for $\Delta F$.

:::{important} **Bennett acceptance ratio**

$$
\sum_{i\,\in\,0} f\big(\beta[\Delta U_i - \Delta F]\big) = \sum_{j\,\in\,1} f\big(-\beta[\Delta U_j - \Delta F]\big)
$$

- The sums run over the samples of state 0 and of state 1, in equal numbers.
- $f(z) = 1/(1 + e^{z})$: the Fermi function. It lies between 0 and 1, so no single sample can dominate a sum.
- The equation has one unknown, $\Delta F$, and is solved numerically.
- It is the estimate of smallest variance from the two sets of samples (Bennett, 1976).

:::

In the figure above, the acceptance ratio with a thousand samples from each state does as well as forward perturbation with ten thousand. It still needs overlap: its error grows with the number of modes at the same rate, from a lower starting point.

:::{tip} **Going further: where the acceptance ratio comes from**
:class: dropdown

**Step 1: a property of the Fermi function.** From $f(z) = 1/(1 + e^{z})$,

$$
\frac{f(z)}{f(-z)} = \frac{1 + e^{-z}}{1 + e^{z}} = e^{-z}
$$

**Step 2: average $f$ in state 0**, with $z = \beta(\Delta U - C)$ and any constant $C$. Replace $f(z)$ by $f(-z)\,e^{-z}$ and absorb $e^{-\beta\Delta U}$ into the Boltzmann factor of state 1:

$$
\big\langle f(z)\big\rangle_0 = \frac{1}{Z_0}\int f(-z)\,e^{\beta C}\,e^{-\beta U_1}\,dx = \frac{Z_1}{Z_0}\,e^{\beta C}\,\big\langle f(-z)\big\rangle_1
$$

**Step 3: an identity for every $C$:**

$$
\frac{\big\langle f\big(\beta[\Delta U - C]\big)\big\rangle_0}{\big\langle f\big(-\beta[\Delta U - C]\big)\big\rangle_1} = e^{-\beta(\Delta F - C)}
$$

**Step 4: choose $C$.** Bennett showed that the variance of the estimate is smallest for $C = \Delta F$. The right side is then 1, and with equal numbers of samples the two averages become the two sums of the box.

- For $C \to -\infty$ the identity turns into forward perturbation, and for $C \to +\infty$ into reverse perturbation.
- $f$ is the probability of accepting a trial switch between the two potentials in a Monte Carlo move, which gave the method its name.
- With unequal numbers of samples, $\Delta F$ in the box is replaced by $\Delta F + k_BT\ln(n_1/n_0)$. For more than two states the same idea gives the multistate method MBAR.

:::

### Stages and thermodynamic integration

When two states do not overlap, connect them through intermediates that do. Introduce a **coupling parameter** $\lambda$ and a family of potentials $U(x;\lambda)$ with $U(x;0) = U_0$ and $U(x;1) = U_1$. The free energy is a state function, so $\Delta F$ is the sum of the differences between neighboring values of $\lambda$, and each of those is a small perturbation.

For the displaced wells, $M$ stages of displacement $d/M$ cost $M\,e^{(d/\sigma)^2/M^2}$ samples instead of $e^{(d/\sigma)^2}$. For $d = 4\,\sigma$, four stages need about three samples each where one stage needed nine million. Staging turns an exponential cost into a linear one. Taking the stages to zero width gives a second method.

:::{important} **Thermodynamic integration**

$$
\frac{dF}{d\lambda} = \Big\langle\frac{\partial U}{\partial\lambda}\Big\rangle_\lambda, \qquad \Delta F = \int_0^1\Big\langle\frac{\partial U}{\partial\lambda}\Big\rangle_\lambda\,d\lambda
$$

- $\lambda$: the coupling parameter that takes the potential from $U_0$ to $U_1$.
- $\langle\cdot\rangle_\lambda$: an average in a simulation with the potential $U(x;\lambda)$.
- The slope of the free energy is an ordinary average, as easy to measure as the energy (Kirkwood, 1935).
- A few simulations give the integrand, and a quadrature rule gives the integral.

:::

:::{tip} **Going further: the slope and the curvature of the free energy**
:class: dropdown

**Step 1: the free energy along the path:**

$$
F(\lambda) = -k_BT\ln\int e^{-\beta U(x;\lambda)}\,dx
$$

**Step 2: differentiate.** The derivative of the logarithm brings down $\partial U/\partial\lambda$ and divides by $Z$:

$$
\frac{dF}{d\lambda} = \frac{\int\dfrac{\partial U}{\partial\lambda}\,e^{-\beta U}\,dx}{\int e^{-\beta U}\,dx} = \Big\langle\frac{\partial U}{\partial\lambda}\Big\rangle_\lambda
$$

**Step 3: differentiate once more:**

$$
\frac{d^2F}{d\lambda^2} = \Big\langle\frac{\partial^2U}{\partial\lambda^2}\Big\rangle_\lambda - \beta\,\Big\langle\Big(\frac{\partial U}{\partial\lambda} - \Big\langle\frac{\partial U}{\partial\lambda}\Big\rangle_\lambda\Big)^2\Big\rangle_\lambda
$$

- This is the simulation's version of $dF = -S\,dT - p\,dV$: the derivative of a free energy with respect to a parameter is the average of the conjugate quantity.
- For a linear path, $U = U_0 + \lambda\,\Delta U$, the first term of step 3 vanishes. The integrand $\langle\Delta U\rangle_\lambda$ can then only fall along the path, from the upper bound $\langle\Delta U\rangle_0$ to the lower bound $\langle\Delta U\rangle_1$.
- The curvature is a variance, as the heat capacity is the variance of the energy ([Lecture 3.2](../3_ensembles/nvt.md)).

:::

:::{note} **Example: charging an ion**

A sodium ion in water is charged in proportion to $\lambda$. Simulations at $\lambda = 0$, 0.5 and 1 give $\langle\partial U/\partial\lambda\rangle = 0$, $-95$ and $-195$ kcal/mol (illustrative values). Estimate the free energy of charging.

**Solution.** With the trapezoid rule and a spacing of 0.5,

$$
\Delta F \simeq 0.5\Big[\frac{0}{2} - 95 - \frac{195}{2}\Big]\ \mathrm{kcal/mol} = -96\ \mathrm{kcal/mol}
$$

The integrand is nearly linear in $\lambda$: the water responds linearly to the charge. The free energy is then half the final value of the integrand, as for the charging of a capacitor, and three simulations are enough.
:::

The path is ours to choose, and the choice matters. Take the ten modes again with a larger change, $k_1 = 100\,k_0$, so that $\Delta F = 10\ln10 = 23\,k_BT$. Two paths connect the end states: a **linear** path in the force constant, $k(\lambda) = k_0 + \lambda(k_1 - k_0)$, and a **geometric** path, $k(\lambda) = k_0(k_1/k_0)^\lambda$.

```{code-cell} python
:tags: [hide-input]
k1 = 100.0
exact = 0.5 * n_modes * np.log(k1 / k0)

def staged(M, n_total, path):
    """dF from M stages (M + 1 simulations sharing n_total samples): perturbation, Bennett, integration."""
    lam = np.linspace(0, 1, M + 1)
    ks = k0 + lam * (k1 - k0) if path == "linear" else k0 * (k1 / k0)**lam
    dk = np.full(M + 1, k1 - k0) if path == "linear" else ks * np.log(k1 / k0)        # dk/dlambda
    R = [r2(k, n_total // (M + 1)) for k in ks]                                       # one simulation per lambda
    dF_fep = sum(fep(0.5 * (ks[i + 1] - ks[i]) * R[i]) for i in range(M))
    dF_bar = sum(bar(0.5 * (ks[i + 1] - ks[i]) * R[i], 0.5 * (ks[i + 1] - ks[i]) * R[i + 1]) for i in range(M))
    slope = np.array([0.5 * dk[i] * R[i].mean() for i in range(M + 1)])               # <dU/dlambda>
    return dF_fep, dF_bar, integrate.trapezoid(slope, lam), lam, slope

rng = np.random.default_rng(3)
Ms = [1, 2, 4, 8, 16, 32]
table = {path: np.array([[staged(M, 20000, path)[:3] for _ in range(20)] for M in Ms])
         for path in ("linear", "geometric")}
print(f"exact: {exact:.2f} kT.  8 stages, 20000 samples in all:")
print("path        perturbation     Bennett         integration")
for path in table:
    m, s = table[path][3].mean(axis=0), table[path][3].std(axis=0)
    print(f"{path:10s}  {m[0]:5.2f} +- {s[0]:.2f}   {m[1]:5.2f} +- {s[1]:.2f}   {m[2]:5.2f} +- {s[2]:.2f}")
```

```{code-cell} python
:tags: [hide-input]
# fig: fe_windows
fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"wspace": 0.3})
lam_f = np.linspace(0, 1, 300)
ax.plot(lam_f, 0.5 * n_modes * (k1 - k0) / (k0 + lam_f * (k1 - k0)), color=TEAL)
ax.plot(lam_f, np.full(300, 0.5 * n_modes * np.log(k1 / k0)), color=CARDINAL)
for path, color in (("linear", TEAL), ("geometric", CARDINAL)):
    _, _, _, lam, slope = staged(8, 20000, path)
    ax.plot(lam, slope, "o", color=color, ms=6, mec="white", mew=0.8)
    if path == "linear":
        ax.fill_between(lam, slope, color=color, alpha=0.12)
ax.set_yscale("log")
ax.set_xlabel(r"coupling parameter $\lambda$")
ax.set_ylabel(r"$\langle\partial U/\partial\lambda\rangle_\lambda\,/\,k_BT$")
ax.text(0.30, 150, "linear path", color=TEAL)
ax.text(0.45, 12, "geometric path", color=CARDINAL)

for path, color in (("linear", TEAL), ("geometric", CARDINAL)):
    rms = np.sqrt(((table[path] - exact)**2).mean(axis=1))
    for j, (name, fmt) in enumerate((("perturbation", "o-"), ("Bennett", "s--"), ("integration", "^:"))):
        bx.loglog(Ms, rms[:, j], fmt, color=color, ms=5, lw=1.5, label=name if path == "linear" else None)
bx.set_xticks(Ms); bx.set_xticklabels(Ms); bx.minorticks_off()
bx.set_xlabel("number of stages $M$"); bx.set_ylabel(r"error of $\Delta F/k_BT$")
leg = bx.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, columnspacing=1.0)
for h in leg.legend_handles:
    h.set_color("black")
plt.show()
```

Fig. Two paths between the same end states, ten modes stiffened a hundredfold. Left: the integrand of thermodynamic integration, exact (lines) and from nine simulations on each path (points). Right: the error of the three estimators against the number of stages, with 20 000 samples in all, on the linear path (teal) and on the geometric path (red).

- **On the linear path the integrand falls by a factor of a hundred**, and most of the free-energy change happens in the first few percent of $\lambda$. The trapezoid rule (shaded) overestimates the area, and no amount of sampling at those nine points repairs a quadrature error.
- **On the geometric path the integrand is flat**, and every stage has the same overlap. Four stages are enough for all three estimators.
- **The path matters more than the estimator.** The statistical error at each $\lambda$ was the same on both paths. What differed was how the change was spread along the path.

### Alchemical paths and thermodynamic cycles

The coupling parameter does not have to describe anything that can happen in a laboratory. Because $F$ is a state function ([Appendix A4](../appendix_a/a4_differentials.md)), any path between the end states gives the same $\Delta F$, including one along which atoms change their identity, lose their charges or disappear. Such a path is called **alchemical**.

Consider two ligands, A and B, that bind the same protein. The physical binding process, a ligand finding its way from solution into a pocket, is slow and hard to sample. The alchemical change of A into B is small and local, and it can be done twice: once for the ligand free in water and once for the ligand in the binding site.

```{code-cell} python
:tags: [hide-input]
# fig: fe_cycle
from matplotlib.patches import FancyBboxPatch, Circle, Wedge

fig, ax = plt.subplots(figsize=(8.6, 4.3))
ax.set_xlim(0, 10); ax.set_ylim(0, 5.6); ax.axis("off")

def ligand(x, y, color): ax.add_patch(Circle((x, y + 0.17), 0.22, color=color, zorder=3))
def protein(x, y): ax.add_patch(Wedge((x, y + 0.17), 0.62, 35, 325, width=0.39, color="0.6", zorder=2))
def box(x, y):
    ax.add_patch(FancyBboxPatch((x - 1.3, y - 0.95), 2.6, 1.9, boxstyle="round,pad=0.05", fc="#eef5f9", ec=GRAY, lw=1))

for x, color, name in ((2.3, TEAL, "A"), (7.7, CARDINAL, "B")):
    box(x, 4.4); protein(x - 0.55, 4.4); ligand(x + 0.75, 4.4, color)
    ax.text(x, 3.62, f"ligand {name}, unbound", ha="center", fontsize=11)
    box(x, 1.2); protein(x - 0.1, 1.2); ligand(x + 0.02, 1.2, color)
    ax.text(x, 0.42, f"ligand {name}, bound", ha="center", fontsize=11)
arrow = dict(arrowstyle="-|>", lw=1.8, mutation_scale=16)
for x in (2.3, 7.7):
    ax.annotate("", xy=(x, 2.3), xytext=(x, 3.3), arrowprops=dict(color="black", **arrow))
for y in (4.4, 1.2):
    ax.annotate("", xy=(6.2, y), xytext=(3.8, y), arrowprops=dict(color=ORANGE, **arrow))
ax.text(2.15, 2.8, r"$\Delta G_{\rm bind}(A)$", ha="right", va="center")
ax.text(7.85, 2.8, r"$\Delta G_{\rm bind}(B)$", ha="left", va="center")
ax.text(5, 4.62, r"$\Delta G^{\rm water}_{A\to B}$", ha="center", color=ORANGE)
ax.text(5, 1.42, r"$\Delta G^{\rm complex}_{A\to B}$", ha="center", color=ORANGE)
ax.text(5, 3.98, "alchemical", ha="center", fontsize=11, color=ORANGE)
ax.text(5, 0.78, "alchemical", ha="center", fontsize=11, color=ORANGE)
ax.text(5, 2.8, "physical binding:\nslow, hard to sample", ha="center", va="center", fontsize=11)
plt.show()
```

Fig. The thermodynamic cycle for the relative binding free energy of two ligands. The vertical legs are the physical binding processes. The horizontal legs (orange) change ligand A into ligand B, in water and in the complex.

- **Going around the cycle returns to the start**, so the four free-energy changes sum to zero.
- **The difference of the two slow vertical legs equals the difference of the two fast horizontal ones.**
- **Each horizontal leg is a staged calculation** of the kind above, by perturbation, by the acceptance ratio or by integration.

:::{important} **Thermodynamic cycle**

$$
\Delta\Delta G_{\rm bind} = \Delta G_{\rm bind}(B) - \Delta G_{\rm bind}(A) = \Delta G^{\rm complex}_{A\to B} - \Delta G^{\rm water}_{A\to B}
$$

- $\Delta G_{\rm bind}$: the binding free energy of a ligand. At constant pressure the methods above give Gibbs free energies.
- $\Delta G_{A\to B}$: the free energy of changing A into B alchemically, in the complex and free in water.
- A solvation free energy is obtained in the same way, by switching off the interactions of a solute with the solvent.
- This is the routine way of ranking candidate ligands in drug design.

:::

:::{note} **Example: which ligand binds better?**

Changing ligand A into ligand B costs $+3.2$ kcal/mol in water and $+1.8$ kcal/mol in the binding site, at 298 K. Which ligand binds more tightly, and by what factor do the binding constants differ?

**Solution.** From the cycle,

$$
\Delta\Delta G_{\rm bind} = 1.8 - 3.2 = -1.4\ \mathrm{kcal/mol}
$$

Ligand B binds more tightly. With $RT = 0.593$ kcal/mol,

$$
\frac{K_B}{K_A} = e^{-\Delta\Delta G_{\rm bind}/RT} = e^{1.4/0.593} = 11
$$

The change is unfavorable in both environments. It is less unfavorable in the protein, and that difference is all that binding cares about. An error of 1 kcal/mol in either leg changes the ratio by a factor of five, which sets the accuracy that such calculations must reach.
:::

The lesson about paths applies here in full. When an atom is made to disappear along a linear path, the repulsive core of the [Lennard-Jones potential](05_lj_fluid.md) makes $\langle\partial U/\partial\lambda\rangle$ diverge at the end, like the integrand of the linear path above. Production codes use **soft-core** potentials, which remove the singularity, and they switch charges off before sizes.

### The chemical potential by particle insertion

The oldest alchemical calculation adds one whole molecule. The chemical potential is the free energy of adding a particle ([Lecture 3.4](../3_ensembles/npt.md)). Its ideal part is known. The rest, the **excess chemical potential**, is the free energy of switching on the interactions of the new particle with all the others, and perturbation gives it from a simulation of the fluid without that particle.

:::{important} **Widom insertion**

$$
\mu_{\rm ex} = -k_BT\ln\big\langle e^{-\beta\Delta U_{\rm test}}\big\rangle_N
$$

- $\Delta U_{\rm test}$: the interaction energy of a test particle, placed at a random position, with the $N$ particles of the fluid.
- $\langle\cdot\rangle_N$: an average over the configurations of the fluid and over the positions of the test particle.
- The test particle is never added. One simulation gives the chemical potential at its density.
- $\mu = k_BT\ln(n\lambda_{\rm th}^3) + \mu_{\rm ex}$, with $\lambda_{\rm th}$ the thermal wavelength.

:::

:::{tip} **Going further: the chemical potential as a perturbation**
:class: dropdown

**Step 1: the chemical potential is a difference of free energies**, between $N + 1$ and $N$ particles:

$$
\mu = F_{N+1} - F_N = -k_BT\ln\frac{Q_{N+1}}{Q_N}
$$

**Step 2: insert the partition function of Lecture 5.1**, $Q_N = Z_N/(N!\,\lambda_{\rm th}^{3N})$:

$$
\frac{Q_{N+1}}{Q_N} = \frac{1}{(N+1)\,\lambda_{\rm th}^3}\,\frac{Z_{N+1}}{Z_N}
$$

**Step 3: split off the last particle.** Its energy with the others is $\Delta U_{\rm test}$, and its position is integrated over the volume:

$$
\frac{Z_{N+1}}{Z_N} = \frac{\int d\mathbf r_{N+1}\int d\mathbf r^N\,e^{-\beta\Delta U_{\rm test}}\,e^{-\beta U_N}}{\int d\mathbf r^N\,e^{-\beta U_N}} = V\,\big\langle e^{-\beta\Delta U_{\rm test}}\big\rangle_N
$$

**Step 4: collect**, with $(N+1)/V \simeq n$:

$$
\mu = k_BT\ln\big(n\lambda_{\rm th}^3\big) - k_BT\ln\big\langle e^{-\beta\Delta U_{\rm test}}\big\rangle_N
$$

- The first term is the chemical potential of the ideal gas ([Lecture 3.3](../3_ensembles/gases.md)).
- The thermal wavelength was written $\lambda$ in Lecture 5.1. It carries a subscript here to keep it apart from the coupling parameter.
- At low density the average is $1 - 2B_2n$, so $\mu_{\rm ex} = 2B_2\,n\,k_BT$, the first term of the virial series.

:::

The method is tested on the Lennard-Jones fluid of Lecture 5.5, at the supercritical temperature $T^* = 1.5$. A Monte Carlo run of 256 atoms at each density is followed by 500 trial insertions per sweep. The pressure measured in the same runs gives a second route to the same quantity, a thermodynamic integration along the density:

$$
\frac{\mu_{\rm ex}}{k_BT} = (z - 1) + \int_0^n\frac{z(n') - 1}{n'}\,dn', \qquad z = \frac{p}{nk_BT}
$$

```{code-cell} python
:tags: [hide-input]
from numba import njit

@njit
def energy_of(i, x, y, z, pos, L, rc):
    """Energy and virial of an atom at (x, y, z) with all atoms except atom i."""
    u = 0.0; w = 0.0
    for j in range(pos.shape[0]):
        if j != i:
            dx = x - pos[j, 0]; dy = y - pos[j, 1]; dz = z - pos[j, 2]
            dx -= L * np.round(dx / L); dy -= L * np.round(dy / L); dz -= L * np.round(dz / L)
            r2_ = dx * dx + dy * dy + dz * dz
            if r2_ < rc * rc:
                inv6 = 1.0 / (r2_ * r2_ * r2_)
                u += 4.0 * inv6 * (inv6 - 1.0); w += 24.0 * inv6 * (2.0 * inv6 - 1.0)
    return u, w

@njit
def widom_run(pos, L, rc, kT, delta, n_sweeps, n_equil, n_insert, seed):
    """Metropolis Monte Carlo of the fluid, with n_insert trial insertions after each sweep."""
    np.random.seed(seed)
    N = pos.shape[0]
    W = 0.0
    for i in range(N):
        u, w = energy_of(i, pos[i, 0], pos[i, 1], pos[i, 2], pos, L, rc)
        W += 0.5 * w
    n_meas = n_sweeps - n_equil
    boltz = np.empty(n_meas * n_insert); vir = np.empty(n_meas)
    for sweep in range(n_sweeps):
        for _ in range(N):
            i = np.random.randint(N)
            u0, w0 = energy_of(i, pos[i, 0], pos[i, 1], pos[i, 2], pos, L, rc)
            x = pos[i, 0] + delta * (2 * np.random.random() - 1)
            y = pos[i, 1] + delta * (2 * np.random.random() - 1)
            z = pos[i, 2] + delta * (2 * np.random.random() - 1)
            u1, w1 = energy_of(i, x, y, z, pos, L, rc)
            if np.random.random() < np.exp(-(u1 - u0) / kT):
                pos[i, 0] = x; pos[i, 1] = y; pos[i, 2] = z
                W += w1 - w0
        if sweep >= n_equil:
            k = sweep - n_equil
            vir[k] = W
            for m in range(n_insert):                 # the test particle: placed, measured, never kept
                u, w = energy_of(-1, L * np.random.random(), L * np.random.random(), L * np.random.random(),
                                 pos, L, rc)
                boltz[k * n_insert + m] = np.exp(-u / kT)
    return boltz, vir

def fcc(m, n):
    """4 m^3 atoms on a face-centered cubic lattice at number density n, and the side of the box."""
    L = (4 * m**3 / n) ** (1 / 3)
    base = np.array([[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]])
    cells = np.array([[i, j, k] for i in range(m) for j in range(m) for k in range(m)])
    return ((cells[:, None, :] + base[None]) * L / m).reshape(-1, 3), L

T_W, RC = 1.5, 2.5
densities = np.array([0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
mu_w, mu_err, p_w, useful = [], [], [], []
for n in densities:
    pos, L = fcc(4, n)
    delta = min(0.5 * L, 0.12 / n) if n < 0.3 else 0.15
    b, vir = widom_run(pos, L, RC, T_W, delta, 1500, 300, 500, 7)
    tail = 16 * np.pi * n / 3 * (1 / (3 * RC**9) - 1 / RC**3)             # the test particle beyond the cutoff
    blocks = np.array([c.mean() for c in np.array_split(b, 10)])
    mu_w.append(-T_W * np.log(b.mean()) + tail)
    mu_err.append(T_W * blocks.std(ddof=1) / np.sqrt(10) / b.mean())
    p_w.append(n * T_W + vir.mean() / (3 * L**3) + 16 * np.pi * n**2 / 3 * (2 / (3 * RC**9) - 1 / RC**3))
    useful.append(b.sum()**2 / (b**2).sum() / len(b))                     # effective fraction of the insertions
mu_w, mu_err, p_w, useful = map(np.array, (mu_w, mu_err, p_w, useful))

# second route: integrate (z - 1)/n over the density, with a polynomial through the measured pressures
fit = np.polyfit(densities, (p_w / (densities * T_W) - 1) / densities, 4)
mu_p = T_W * ((p_w / (densities * T_W) - 1) + np.polyval(np.polyint(fit), densities))
r = np.linspace(1e-4, 30, 300001)
B2 = -2 * np.pi * integrate.trapezoid((np.exp(-4 * (r**-12 - r**-6) / T_W) - 1) * r**2, r)

print("   n     insertion         pressure route   useful insertions")
for i in (0, 2, 4, 6, 8):
    print(f"  {densities[i]:.2f}   {mu_w[i]:6.2f} +- {mu_err[i]:.2f}      {mu_p[i]:6.2f}          {100 * useful[i]:6.2f}%")
```

```{code-cell} python
:tags: [hide-input]
# fig: fe_widom
fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"wspace": 0.3})
n_f = np.linspace(0, 0.8, 200)
ax.plot(n_f, T_W * ((np.polyval(fit, n_f) * n_f) + np.polyval(np.polyint(fit), n_f)), color=CARDINAL)
ax.plot(n_f[:60], 2 * B2 * n_f[:60] * T_W, color=GRAY, lw=1.2, ls="--")
ax.errorbar(densities, mu_w, mu_err, fmt="o", color=TEAL, capsize=3)
ax.axhline(0, color=GRAY, lw=0.8)
ax.text(0.76, 1.66, "insertion", color=TEAL, ha="right")
ax.text(0.40, -0.9, "from the pressure", color=CARDINAL)
ax.text(0.02, -2.4, r"$2B_2n\,k_BT$", color=GRAY)
ax.set_ylim(-3.2, 2.4)
ax.set_xlabel(r"density $n\sigma^3$"); ax.set_ylabel(r"$\mu_{\rm ex}/\varepsilon$")

bx.semilogy(densities, useful, "o-", color=TEAL)
bx.set_xlabel(r"density $n\sigma^3$"); bx.set_ylabel("useful fraction of the insertions")
plt.show()
```

Fig. The excess chemical potential of the Lennard-Jones fluid at $T^* = 1.5$. Left: from test-particle insertion (points, with error bars), from the measured pressures (red line) and from the second virial coefficient (dashed). Right: the fraction of the insertions that contribute to the average, measured as the effective number of samples divided by their number.

- **At low density the three agree.** The attraction lowers the chemical potential, by $2B_2n\,k_BT$ to first order.
- **The curve turns upward near $n^* = 0.5$**, where the repulsive cores take over. A particle is then harder to add.
- **The two routes agree to a few hundredths of $\varepsilon$ up to $n^* = 0.7$.** One is a perturbation and the other a thermodynamic integration, with nothing in common but the simulations.
- **At $n^* = 0.8$ insertion fails.** Almost every random position overlaps with a neighbor. Fewer than one insertion in a thousand counts. The estimate then misses the pressure route by several tenths of $\varepsilon$, usually on the high side, and its error bar is too small to show it. This is the overlap problem in a real fluid.

For denser liquids and larger molecules the particle is grown in stages, with a soft-core potential, which is the alchemical path again.

### Profiles along a coordinate: umbrella sampling

So far two potentials were compared. The other kind of free energy is a profile along a coordinate $\xi$, such as the distance between two molecules. It is the logarithm of a probability, $F(\xi) = -k_BT\ln P(\xi)$, and the potential of mean force of [Lecture 5.2](02_liquids.md) was the first example.

A profile needs no new formula, only a histogram of $\xi$. The difficulty is a barrier. The top of a barrier of $8\,k_BT$ is $e^{8} = 3000$ times less probable than the bottom, so an ordinary run stays in the well where it started. This is the overlap problem again: the run does not visit the configurations that decide the answer.

The remedy is to hold the simulation where it will not go. Add a **bias** $w(\xi)$ to the potential and simulate $U + w$. The run samples the wrong distribution, but it is wrong by a known factor.

:::{important} **Umbrella sampling**

$$
F(\xi) = -k_BT\ln P^{b}(\xi) - w(\xi) + f, \qquad f = -k_BT\ln\big\langle e^{-\beta w}\big\rangle
$$

- $w(\xi)$: the bias, usually a spring that holds the coordinate near a chosen center. $P^{b}(\xi)$: the distribution of the coordinate in the biased run.
- $f$: a constant, the free energy of switching the bias on. It is a free-energy perturbation average.
- The result is exact for any bias. The bias only decides where the samples fall.

:::

:::{tip} **Going further: removing the bias**
:class: dropdown

**Step 1: the biased run** samples configurations $x$ with the Boltzmann weight of $U + w$:

$$
\rho^{b}(x) = \frac{e^{-\beta[U(x) + w(\xi(x))]}}{Z^{b}}
$$

**Step 2: collect the configurations with one value of the coordinate.** All of them have the same bias, which comes out of the integral:

$$
P^{b}(\xi) = \frac{Z}{Z^{b}}\,e^{-\beta w(\xi)}\,P(\xi)
$$

**Step 3: the ratio of partition functions** is the perturbation average of this lecture:

$$
\frac{Z^{b}}{Z} = \big\langle e^{-\beta w}\big\rangle = e^{-\beta f}
$$

**Step 4: solve for $P(\xi)$** and take the logarithm, which gives the formula of the box.

- The ideal bias is $w = -F$. Then every value of the coordinate is visited equally often. But $F$ is the unknown.
:::

In practice many simulations are run, called **windows**, each held by a spring $w_k(\xi) = \tfrac12\kappa(\xi - \xi_k)^2$ near its own center $\xi_k$. Each window gives a piece of the profile with an unknown constant $f_k$. Neighboring windows must overlap, because the shared samples are what fixes the constants. The test below is the double well $U(x) = U_b(x^2 - 1)^2$ of [Lecture 5.4](04_MD.md) with $U_b = 8\,k_BT$, where the exact profile is the potential itself.

```{code-cell} python
:tags: [hide-input]
UB = 8.0                                   # barrier height in units of kT

@njit
def double_well_run(x, n_steps, kappa, center, seed, dt=0.01, gamma=5.0, stride=10):
    """Langevin dynamics (m = kT = 1) in UB (x^2 - 1)^2 + (kappa / 2)(x - center)^2."""
    np.random.seed(seed)
    c1 = np.exp(-gamma * dt); c2 = np.sqrt(1 - c1 * c1)
    v = np.random.randn()
    f = -4.0 * UB * x * (x * x - 1.0) - kappa * (x - center)
    out = np.empty(n_steps // stride)
    for i in range(n_steps):
        v += 0.5 * dt * f; x += 0.5 * dt * v            # half kick, half drift
        v = c1 * v + c2 * np.random.randn()             # friction and noise
        x += 0.5 * dt * v                               # half drift
        f = -4.0 * UB * x * (x * x - 1.0) - kappa * (x - center)
        v += 0.5 * dt * f                               # half kick
        if i % stride == 0:
            out[i // stride] = x
    return out

x_free = double_well_run(-1.0, 100_000, 0.0, 0.0, seed=3)    # an ordinary run, 1000 time units
centers, kappa = np.linspace(-1.375, 1.375, 23), 50.0
windows = [double_well_run(c, 22_000, kappa, c, seed=10 + k)[200:] for k, c in enumerate(centers)]

# join the windows: weighted histograms, iterated until the offsets f_k stop changing
edges = np.linspace(-1.7, 1.7, 86); xb = 0.5 * (edges[1:] + edges[:-1])
counts = np.array([np.histogram(s, edges)[0] for s in windows])
bias = 0.5 * kappa * (xb[None, :] - centers[:, None])**2
f_k = np.zeros(len(centers))
for _ in range(20000):
    P_x = counts.sum(0) / (counts.sum(1)[:, None] * np.exp(f_k[:, None] - bias)).sum(0)
    f_new = -np.log((P_x * np.exp(-bias)).sum(1))
    done = np.max(np.abs(f_new - f_k)) < 1e-10
    f_k = f_new
    if done:
        break
F_x = -np.log(np.where(P_x > 0, P_x, np.nan))
F_x -= F_x[np.abs(xb + 1) < 0.2].min()
inner = np.abs(xb) < 1.3
print(f"ordinary run: largest x = {x_free.max():.2f}, the barrier is at 0")
print(f"barrier from the windows: {F_x[np.argmin(np.abs(xb))]:.2f} kT   exact: {UB:.2f} kT")
print(f"largest error for |x| < 1.3: {np.max(np.abs(F_x - UB * (xb**2 - 1)**2)[inner]):.2f} kT")
```

```{code-cell} python
:tags: [hide-input]
# fig: fe_umbrella
fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"wspace": 0.3})
for k, s in enumerate(windows):
    ax.hist(s, bins=edges, color=TEAL if k % 2 == 0 else ORANGE, alpha=0.7)
ax.set_xlabel("position $x$"); ax.set_ylabel("counts")

xg = np.linspace(-1.6, 1.6, 400)
h_free = np.histogram(x_free, edges)[0]; seen = h_free > 0
bx.plot(xg, UB * (xg**2 - 1)**2, color=GRAY, lw=1.6)
bx.plot(xb[seen], -np.log(h_free[seen] / h_free.max()), "s", ms=4, color=TEAL)
bx.plot(xb, F_x, "o", ms=4, color=CARDINAL)
bx.text(0.0, 10.7, "windows joined", color=CARDINAL, ha="center")
bx.text(0.0, 9.5, "ordinary run", color=TEAL, ha="center")
bx.set_ylim(-0.5, 12)
bx.set_xlabel("position $x$"); bx.set_ylabel(r"free energy $F/k_BT$")
plt.show()
```

Fig. Umbrella sampling of a double well. Left: the histograms of 23 windows, in alternating colors. Right: the profile from the joined windows (red points), from an ordinary run started in the left well (teal squares), and the exact profile (gray line).

- **The ordinary run never leaves the left well.** Nothing in its data says that a second well exists.
- **Neighboring histograms overlap**, and together they cover the whole coordinate, including the top of the barrier.
- **The joined profile follows the exact one to a few tenths of $k_BT$**, barrier included.

### Summary

:::{list-table}
:header-rows: 1
:widths: 22 38 40

* - idea
  - key equation
  - what it says
* - free-energy perturbation
  - $\Delta F = -k_BT\ln\langle e^{-\beta\Delta U}\rangle_0$
  - a difference of free energies is an average
* - overlap
  - $P_1(\Delta U) = P_0(\Delta U)\,e^{-\beta(\Delta U - \Delta F)}$
  - the samples must reach the target state
* - bounds
  - $\langle\Delta U\rangle_1 \le \Delta F \le \langle\Delta U\rangle_0$
  - each direction errs on its own side
* - acceptance ratio
  - $\sum_0 f(z) = \sum_1 f(-z)$, $\ z = \beta(\Delta U - \Delta F)$
  - the best use of samples from both states
* - thermodynamic integration
  - $dF/d\lambda = \langle\partial U/\partial\lambda\rangle_\lambda$
  - the slope of a free energy is an average
* - thermodynamic cycle
  - $\Delta\Delta G = \Delta G^{\rm complex}_{A\to B} - \Delta G^{\rm water}_{A\to B}$
  - unphysical paths, physical differences
* - Widom insertion
  - $\mu_{\rm ex} = -k_BT\ln\langle e^{-\beta\Delta U_{\rm test}}\rangle_N$
  - the chemical potential from a test particle
* - umbrella sampling
  - $F(\xi) = -k_BT\ln P^{b}(\xi) - w(\xi) + f$
  - a biased run samples a known distribution
:::

Further reading: D. Frenkel and B. Smit, *Understanding Molecular Simulation*, chapter 7; C. Chipot and A. Pohorille (eds.), *Free Energy Calculations*; R. W. Zwanzig, J. Chem. Phys. **22**, 1420 (1954); C. H. Bennett, J. Comput. Phys. **22**, 245 (1976); B. Widom, J. Chem. Phys. **39**, 2808 (1963); G. M. Torrie and J. P. Valleau, J. Comput. Phys. **23**, 187 (1977).

Umbrella sampling needs a coordinate that is known in advance and centers placed by hand. [Theoretical Biophysics 1.3](https://dpotoyan.github.io/TheoBiophys/enhanced-sampling/) takes up what to do without them: metadynamics, replica exchange, and how a poor coordinate misleads.

### Problems

Problems 1 to 5 come with worked solutions. Problems 6 to 8 are for class and homework, without solutions.

#### Problem 1: Perturbation theory to second order

(a) For the displaced wells, evaluate the first two terms of the cumulant expansion of $\Delta F$. (b) Do the same for one spring stiffened from $k_0$ to $k_1 = rk_0$, and compare with the exact result for $r = 1.2$ and $r = 4$.

:::{admonition} **Solution**
:class: dropdown solution

(a) In units of $k_BT$ and $\sigma$, $\Delta U = \tfrac12d^2 - d\,x$ with $x$ a standard Gaussian. Its mean is $\tfrac12d^2$ and its variance is $d^2$:

$$
\Delta F \simeq \tfrac12d^2 - \tfrac12d^2 = 0
$$

The result is exact for every $d$, since $\Delta U$ is Gaussian. The expansion is exact where the sampling fails: the formula knows the tail of the Gaussian, and the samples do not reach it.

(b) Here $\Delta U = \tfrac12(r - 1)k_0x^2$. With $\langle x^2\rangle = 1/k_0$ and $\langle x^4\rangle = 3/k_0^2$, the mean is $\tfrac12(r - 1)$ and the variance is $\tfrac12(r - 1)^2$:

$$
\Delta F \simeq \frac{r - 1}{2} - \frac{(r - 1)^2}{4}
$$

For $r = 1.2$ this gives $0.100 - 0.010 = 0.090$, against the exact $\tfrac12\ln1.2 = 0.091$. For $r = 4$ it gives $1.5 - 2.25 = -0.75$, against $0.69$: not even the sign is right. The expansion is for small changes. The full exponential average is exact for any change.
:::

#### Problem 2: Why the reverse direction fails

One spring is stiffened from $k_0$ to $k_1$. The reverse estimator averages $e^{+\beta\Delta U}$ over samples of the stiff state. (a) Which values of $x$ dominate this average? (b) Show that its variance is infinite when $k_1 \ge 2k_0$.

:::{admonition} **Solution**
:class: dropdown solution

(a) In units of $k_BT$, the integrand is the Boltzmann factor of the stiff state times $e^{\Delta U}$:

$$
e^{+\frac12(k_1 - k_0)x^2}\,e^{-\frac12k_1x^2} = e^{-\frac12k_0x^2}
$$

It is the distribution of the soft state, of width $1/\sqrt{k_0}$. The samples come from the stiff state, of width $1/\sqrt{k_1}$. For $k_1 = 4k_0$ the average needs displacements up to two or three widths of the soft state, which are four to six widths of the stiff one.

(b) The variance needs the second moment,

$$
\big\langle e^{2\Delta U}\big\rangle_1 \propto \int e^{(k_1 - k_0)x^2}\,e^{-\frac12k_1x^2}\,dx = \int e^{-\frac12(2k_0 - k_1)x^2}\,dx
$$

The integral converges only for $k_1 < 2k_0$. Beyond that the variance of the estimator is infinite, and the error of the mean does not fall as $1/\sqrt N$. This is the stalled orange curve of the figure. The forward estimator averages $e^{-\Delta U}$, which is bounded by 1, and its variance is always finite.
:::

#### Problem 3: How many stages?

The displaced wells are connected by $M$ equal stages. (a) Find the number of stages that makes the total number of samples, $M\,e^{(d/\sigma)^2/M^2}$, smallest. (b) Evaluate it for $d = 4\,\sigma$ and for $d = 20\,\sigma$.

:::{admonition} **Solution**
:class: dropdown solution

(a) Setting the derivative with respect to $M$ to zero, with $a = (d/\sigma)^2$,

$$
\frac{d}{dM}\Big[M\,e^{a/M^2}\Big] = e^{a/M^2}\Big(1 - \frac{2a}{M^2}\Big) = 0 \quad\Longrightarrow\quad M = \sqrt2\,\frac{d}{\sigma}
$$

Each stage then moves the well by $\sigma/\sqrt2$ and costs $e^{1/2} = 1.6$ samples.

(b) For $d = 4\,\sigma$: 6 stages and about 10 samples, against $9\times10^6$ in one stage. For $d = 20\,\sigma$: 28 stages and 47 samples, against $e^{400}$. The cost of the staged calculation grows in proportion to the distance, and the cost of the single stage grows as the exponential of its square.
:::

#### Problem 4: Two paths for a spring

For one spring stiffened from $k_0$ to $k_1$, find the integrand of thermodynamic integration and carry out the integral, (a) on the linear path $k(\lambda) = k_0 + \lambda(k_1 - k_0)$, and (b) on the geometric path $k(\lambda) = k_0(k_1/k_0)^\lambda$.

:::{admonition} **Solution**
:class: dropdown solution

On both paths $U = \tfrac12k(\lambda)x^2$, so $\partial U/\partial\lambda = \tfrac12k'(\lambda)x^2$, and $\langle x^2\rangle_\lambda = k_BT/k(\lambda)$:

$$
\Big\langle\frac{\partial U}{\partial\lambda}\Big\rangle_\lambda = \frac{k_BT}{2}\,\frac{k'(\lambda)}{k(\lambda)} = \frac{k_BT}{2}\,\frac{d\ln k}{d\lambda}
$$

Its integral from 0 to 1 is $\tfrac12k_BT\ln(k_1/k_0)$ on any path, as it must be.

(a) On the linear path the integrand is $\tfrac12k_BT\,(k_1 - k_0)/[k_0 + \lambda(k_1 - k_0)]$. For $k_1 = 100\,k_0$ it falls from $49.5\,k_BT$ at $\lambda = 0$ to $0.5\,k_BT$ at $\lambda = 1$.

(b) On the geometric path $\ln k$ is linear in $\lambda$, and the integrand is the constant $\tfrac12k_BT\ln(k_1/k_0)$. One simulation at any $\lambda$ would give the exact answer. A good path spreads the change evenly, and the right variable here is $\ln k$.
:::

#### Problem 5: Inserting a hard sphere

For hard spheres of diameter $\sigma$ the Boltzmann factor of a test particle is 1 if it overlaps with no sphere and 0 otherwise. (a) At low density, find the probability that an insertion succeeds, and $\mu_{\rm ex}$. (b) The Carnahan-Starling equation gives $\mu_{\rm ex}/k_BT = (8\eta - 9\eta^2 + 3\eta^3)/(1 - \eta)^3$. Which fraction of the insertions succeeds at packing fractions $\eta = 0.05$ and $0.45$?

:::{admonition} **Solution**
:class: dropdown solution

(a) The center of the test sphere must stay outside a sphere of radius $\sigma$ around each of the $N$ centers. At low density these excluded spheres do not intersect, and the probability of success is

$$
\big\langle e^{-\beta\Delta U_{\rm test}}\big\rangle = 1 - \frac{N}{V}\,\frac{4\pi\sigma^3}{3} = 1 - 8\eta
$$

with $\eta = \pi n\sigma^3/6$. Then $\mu_{\rm ex} = -k_BT\ln(1 - 8\eta) \simeq 8\eta\,k_BT = 2B_2n\,k_BT$, since $B_2 = 2\pi\sigma^3/3$ for hard spheres (Lecture 5.1).

(b) The fraction of successful insertions is $e^{-\mu_{\rm ex}/k_BT}$. At $\eta = 0.05$,

$$
\frac{\mu_{\rm ex}}{k_BT} = \frac{0.400 - 0.023 + 0.000}{(0.95)^3} = 0.44, \qquad e^{-0.44} = 0.64
$$

At $\eta = 0.45$,

$$
\frac{\mu_{\rm ex}}{k_BT} = \frac{3.600 - 1.823 + 0.273}{(0.55)^3} = 12.3, \qquad e^{-12.3} = 4\times10^{-6}
$$

Near freezing, four insertions in a million find a hole. The chemical potential is the logarithm of the probability of finding a cavity large enough for a molecule.
:::

#### Problem 6: An anharmonic perturbation

Take $U_0 = \tfrac12x^2$ and $U_1 = \tfrac12x^2 + x^4$ at $k_BT = 1$. (a) Compute the exact $\Delta F$ by numerical quadrature of the two partition functions. (b) Estimate $\Delta F$ by perturbation in both directions with $10^4$ samples, and check the bounds. Samples of state 1 can be drawn by the Metropolis algorithm. (c) Which direction converges faster, and why? (d) Compute $\Delta F$ by thermodynamic integration along $U = \tfrac12x^2 + \lambda x^4$ with five values of $\lambda$.

#### Problem 7: Testing the acceptance ratio

For ten modes stiffened from $k_0 = 1$ to $k_1 = 4$, use the functions `fep`, `bar` and `r2` of this page. (a) Plot the histograms of $\Delta U$ in the two states and find where they cross. (b) Plot $\ln[P_1(\Delta U)/P_0(\Delta U)]$ against $\Delta U$ and read $\Delta F$ from the line. (c) Solve the acceptance-ratio identity for several values of the constant $C$ with 1000 samples from each state, and plot the scatter of the estimate over repeats against $C$. Where is it smallest?

#### Problem 8: Project: two routes to the chemical potential

Use the functions of this page.

(a) **The pressure route.** Starting from $F_{\rm ex}/N = k_BT\int_0^n(z - 1)\,dn'/n'$ and $\mu = \partial F/\partial N$, derive the formula for $\mu_{\rm ex}$ in terms of the compressibility factor $z$.

(b) **Another isotherm.** Repeat the calculation of the last figure at $T^* = 2.0$ and at $T^* = 1.2$. At which density does insertion fail in each case?

(c) **Convergence.** At $n^* = 0.8$, increase the number of insertions tenfold. Plot the running estimate of $\mu_{\rm ex}$ against the number of insertions. Does it approach the pressure route, and from which side?

(d) **Two stages.** Insert a particle that has only the repulsive part of the potential, and then switch on the attraction by perturbation, with the test particle sampled as part of the fluid. Compare the cost with direct insertion.
