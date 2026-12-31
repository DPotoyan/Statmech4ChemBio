---
kernelspec:
  name: python3
  display_name: Python 3
---

# Sums, random walks and limit theorems

[Slides for this lecture](https://dpotoyan.github.io/Statmech4ChemBio/slides/1_stats/RandomWalk.html)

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

- The **sum of $N$ independent random variables** has a mean that grows as $N$ and a spread that grows only as $\sqrt{N}$. Relative to the mean, the fluctuations of a sum shrink as $1/\sqrt{N}$. This is why macroscopic quantities have sharp values. The mean and the variance are the first two **cumulants**, and every cumulant of independent variables adds.
- **Law of large numbers**: the average of $N$ independent measurements converges to the mean $\mu$, and its error bar is the **standard error** $\sigma/\sqrt{N}$. One more digit costs a hundred times more data.
- **Central limit theorem**: the sum of many independent variables is Gaussian, whatever the distribution of the terms, as long as their variance is finite. Only the mean and the variance of a term survive.
- A **random walk** is such a sum: after $N$ steps of length $\ell$ the mean displacement is zero and the root mean square displacement is $\ell\sqrt{N}$. With one step every $\tau$ this is **diffusion**, $\langle x^2\rangle = 2Dt$ with $D = \ell^2/2\tau$, and the positions are Gaussian with variance $2Dt$.
- Distance grows as $\sqrt{t}$, so the time to diffuse a distance $L$ grows as $L^2$: milliseconds across a bacterium, centuries along a nerve.
- **Large deviations**: the probability of an average far from the mean falls exponentially with $N$, $P_N(f) \approx e^{-N I(f)}$. The minimum of the **rate function** $I(f)$ is the law of large numbers, its curvature is the central limit theorem, and its full shape gives the rare events that the Gaussian gets wrong.

:::

### How far does a molecule get?

A small protein in water moves at about 10 m/s between collisions. At that speed it would cross a bacterium, one micrometer, in a tenth of a microsecond. It actually takes about 50 milliseconds, half a million times longer, because it changes direction at every collision with the solvent. Its path is a **random walk**.

:::{figure} ./figs/walk_cloud.gif
:align: center
:width: 360px

Fig. 400 random walkers released from one point, with the path of one of them traced (orange). The dashed circle (red) is the root mean square distance predicted for the number of steps taken.
:::

Watch the cloud grow and three questions come up:

- **The cloud grows more and more slowly.** After 360 steps the typical walker is only about 27 step lengths from the start, not 360. Why the square root?
- **Every path is different, yet the cloud always has the same shape.** What is that shape, and why does it not depend on the details of a step?
- **A few walkers are far outside the circle.** How rare is a walker that gets twice as far as the typical one? One that never turns back?

The displacement of a walker is a sum of many independent steps. The answers to all three questions are statements about sums of random variables, and they apply as well to the energy of a gas, the number of bound receptors, and the average of repeated measurements.

### The sum of N independent variables

Let $x_1, x_2, \dots, x_N$ be independent random variables with the same distribution, of mean $\mu$ and variance $\sigma^2$. Lecture 1.2 gave the two rules needed for their sum: means always add, and variances add for independent variables.

:::{important} **Mean and variance of a sum**

$$
S_N = x_1 + x_2 + \dots + x_N \qquad\Longrightarrow\qquad \langle S_N\rangle = N\mu, \qquad \sigma_S^2 = N\sigma^2
$$

- $\mu$, $\sigma^2$: the mean and the variance of one term. $N$: the number of independent terms.
- The mean of the sum grows as $N$, its spread $\sigma_S = \sigma\sqrt{N}$ only as $\sqrt{N}$: independent fluctuations partly cancel.
- The relative fluctuation, $\sigma_S/\langle S_N\rangle = (\sigma/\mu)/\sqrt{N}$, falls as $1/\sqrt{N}$.
:::

The number of bound receptors in Lecture 1.2 was a sum of this kind, with $\mu = p$ and $\sigma^2 = p(1 - p)$. So is the energy of a dilute gas, a sum over molecules. For $N = 10^{20}$ molecules the relative fluctuation of the energy is of order $10^{-10}$: the energy of a macroscopic sample is, for every practical purpose, a fixed number. Thermodynamics works with such numbers.

#### Cumulants: everything that adds

The mean and the variance are the first two members of a family of numbers that all add when independent variables are summed. One function generates the whole family.

:::{important} **Cumulants**

$$
\ln M(k) = \ln\big\langle e^{kx}\big\rangle = \mu\,k + \frac{\sigma^2}{2!}\,k^2 + \frac{\kappa_3}{3!}\,k^3 + \dots
$$

$$
\ln M_S(k) = N\ln M(k) \qquad\Longrightarrow\qquad \kappa_n(S_N) = N\,\kappa_n
$$

- $M(k) = \langle e^{kx}\rangle$: the **generating function** of one term. The variable $k$ only keeps the books.
- $\kappa_n$: the $n$th **cumulant**, the $n$th derivative of $\ln M$ at $k = 0$. $\kappa_1 = \mu$ and $\kappa_2 = \sigma^2$. The third, $\kappa_3$, measures how lopsided the distribution is.
- The exponential of a sum is a product, and the average of a product of independent variables factorizes. So $M_S = M^N$: the logarithms add, and every cumulant with them.
- A Gaussian has $\ln M(k) = \mu k + \tfrac{1}{2}\sigma^2k^2$ and nothing more. All its cumulants beyond the second are zero.
:::

The box on the mean and the variance of a sum is the first two terms of this statement. The rest of the lecture follows the others. Measured against the spread, the higher cumulants of a sum die out as $N$ grows, which is the central limit theorem. The function $\ln M$ itself gives the probability of the rare events, which is the theory of large deviations. In Module 3 the logarithm of the partition function is a generating function of this kind: its first derivative is the mean energy and its second is the variance of the energy.

:::{note} **Example: every cumulant of a Poisson count**

Find the cumulants of a Poisson variable of mean $\lambda$. What is the distribution of the sum of two independent Poisson counts?

**Solution.** Average $e^{kn}$ over the Poisson distribution of Lecture 1.2. The sum is the series of an exponential:

$$
M(k) = \sum_{n=0}^{\infty} e^{kn}\,\frac{\lambda^n}{n!}\,e^{-\lambda} = e^{-\lambda}\exp\!\big(\lambda e^{k}\big)
$$

$$
\ln M(k) = \lambda\,(e^{k} - 1) = \lambda\Big(k + \frac{k^2}{2!} + \frac{k^3}{3!} + \dots\Big)
$$

Every cumulant equals $\lambda$. The first two are the mean and the variance of Lecture 1.2, found there with more work. For two counts with means $\lambda_1$ and $\lambda_2$ the logarithms add, $\ln M = (\lambda_1 + \lambda_2)(e^k - 1)$, which is again the function of a Poisson variable. The number of molecules in two neighboring volumes is Poisson with the sum of the means.
:::

### The law of large numbers

Dividing the sum by $N$ gives the **average** of the $N$ values, the quantity that every experiment and every simulation reports. Dividing by $N$ divides the mean by $N$ and the variance by $N^2$.

:::{important} **Law of large numbers and the standard error**

$$
\bar{x}_N = \frac{1}{N}\sum_{i=1}^{N} x_i \qquad\Longrightarrow\qquad \langle \bar{x}_N\rangle = \mu, \qquad \sigma_{\bar{x}} = \frac{\sigma}{\sqrt{N}}
$$

- $\bar{x}_N$: the average of $N$ independent measurements. It is itself a random variable: repeat the experiment and it comes out a little different.
- $\langle\bar{x}_N\rangle = \mu$: the average is centered on the true mean.
- $\sigma_{\bar{x}} = \sigma/\sqrt{N}$: the **standard error**, the error bar of the average. It vanishes as $N \to \infty$, which is the law of large numbers.
- Halving the error bar takes four times the data. One more digit takes a hundred times.
:::

```{code-cell} python
:tags: [hide-input]
# fig: rw_lln
rng = np.random.default_rng(1)
N = np.unique(np.logspace(0, 4, 160).astype(int))
times = rng.exponential(1.0, (400, N[-1]))                 # 400 experiments, each 10,000 times bound with k = 1 /s
running = np.cumsum(times, axis=1)[:, N - 1] / N           # the average of the first N times, for each experiment

fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"wspace": 0.3})
for r in running[:25]:
    ax.semilogx(N, r, color=TEAL, lw=1, alpha=0.55)
for sign in (1, -1):
    ax.semilogx(N, 1 + sign / np.sqrt(N), color=CARDINAL, ls="--", lw=2)
ax.text(60, 1.75, r"$\mu \pm \sigma/\sqrt{N}$", color=CARDINAL, fontsize=14)
ax.set_xlabel("number of times averaged, $N$"); ax.set_ylabel("average time bound (s)"); ax.set_ylim(0, 2.3)

bx.loglog(N[::6], running.std(axis=0)[::6], "o", color=TEAL, ms=5.5)
bx.loglog(N, 1 / np.sqrt(N), color=CARDINAL, lw=2)
bx.text(60, 0.2, r"$\sigma/\sqrt{N}$", color=CARDINAL, fontsize=14); bx.text(3, 0.03, "400 experiments", color=TEAL, fontsize=12.5)
bx.set_xlabel("number of times averaged, $N$"); bx.set_ylabel("spread of the average (s)")
plt.show()
```

Fig. Left: the running average of the times a ligand stays bound ($k = 1$ s$^{-1}$, so $\mu = \sigma = 1$ s) in 25 repeated experiments, with the band $\mu \pm \sigma/\sqrt{N}$ (red, dashed). Right: the spread of the average over 400 experiments (points) against $\sigma/\sqrt{N}$ (red).

- **Every experiment converges to the same number.** The first few averages are anywhere between 0 and 2 s; after 10,000 visits all 25 runs agree to within a few percent.
- **The convergence is slow.** A slope of $-1/2$ on the logarithmic plot: 100 visits give 10%, and 1% takes 10,000.

:::{note} **Example: the error bar of a lifetime**

A single-molecule experiment records 100 visits of a ligand to a receptor and finds an average time bound of 2.1 s. What is the error bar of this lifetime? How many visits are needed to know it to 1%?

**Solution.** For an exponential distribution the spread of a single time equals its mean (Lecture 1.2), so $\sigma \approx 2.1$ s. The standard error of the average of 100 times is

$$
\sigma_{\bar{t}} = \frac{\sigma}{\sqrt{N}} = \frac{2.1\ \text{s}}{\sqrt{100}} = 0.21\ \text{s} \qquad\Longrightarrow\qquad \tau = 2.1 \pm 0.2\ \text{s}
$$

The relative error is $1/\sqrt{N}$, so 1% needs $N = 10^4$ visits. An average quoted without its error bar and without $N$ cannot be judged.
:::

The standard error assumes **independent** measurements. Successive frames of a simulation or successive points of a slow drift are correlated, and $N$ correlated values hold less information than $N$ independent ones. Lecture 4.3 shows how to count the independent ones.

### The central limit theorem

The mean and the variance of a sum say where it is centered and how wide it is. The central limit theorem gives its whole distribution.

:::{important} **Central limit theorem**

$$
z = \frac{S_N - N\mu}{\sigma\sqrt{N}} \quad\xrightarrow[\;N \to \infty\;]{}\quad p(z) = \frac{1}{\sqrt{2\pi}}\,e^{-z^2/2}
$$

- $S_N$: the sum of $N$ independent variables with the same distribution, of mean $\mu$ and finite variance $\sigma^2$.
- $z$: the sum, shifted by its mean and scaled by its spread. It becomes a standard Gaussian.
- Said without scaling: for large $N$ the sum is Gaussian with mean $N\mu$ and variance $N\sigma^2$, and the average $\bar{x}_N$ is Gaussian with mean $\mu$ and variance $\sigma^2/N$.
- **Nothing about the distribution of a term matters except $\mu$ and $\sigma$.**
:::

```{code-cell} python
:tags: [hide-input]
# fig: rw_clt
from scipy.stats import gamma, norm, binom

fig, axes = plt.subplots(1, 4, figsize=(11, 2.9), sharey=True, gridspec_kw={"wspace": 0.08})
z = np.linspace(-3.5, 3.5, 700)
for ax, n in zip(axes, [1, 2, 5, 30]):
    dens = np.sqrt(n) * gamma.pdf(n + z * np.sqrt(n), n)   # exact density of the scaled sum of n exponential times
    ax.fill_between(z, dens, color=TEAL, alpha=0.35, lw=0); ax.plot(z, dens, color=TEAL, lw=2)
    ax.plot(z, norm.pdf(z), color=CARDINAL, lw=2, ls="--")
    ax.text(0.96, 0.9, f"$N = {n}$", transform=ax.transAxes, ha="right", fontsize=14)
    ax.set_xlabel("$z$"); ax.set_xticks([-2, 0, 2]); ax.set_ylim(0, 1.05)
axes[0].set_ylabel("$p(z)$")
plt.show()
```

Fig. The distribution of the scaled sum $z$ of $N$ times bound, each one exponentially distributed (teal), against the standard Gaussian (red, dashed).

- **One exponential is as far from a bell as a distribution gets**: lopsided, with its peak at the lowest value.
- **Five terms already make a hump, thirty make a Gaussian.** The lopsidedness fades as $1/\sqrt{N}$.
- **The convergence is fastest near the center.** The far tails are the last to agree, a point taken up at the end of this lecture.

The widget does the same experiment with other starting distributions. Choose one, slide $N$, and compare the histogram with the Gaussian. In *sum* mode the window follows the sum, so only the shape changes; in *mean* mode the window is fixed and the histogram narrows.

```{anywidget} ../widgets/clt_sums.mjs
{"parent": "exponential", "N": 2}
```

- **Symmetric distributions converge fastest.** A uniform variable is close to a Gaussian by $N = 3$; the exponential needs ten times more terms.
- **The mean mode is the law of large numbers.** The histogram of the average narrows as $1/\sqrt{N}$ around $\mu$.

:::{note} **Example: more than 2600 bound**

A cell has 10,000 receptors, each bound with probability $1/4$ independently of the others. How often are more than 2600 bound?

**Solution.** The number bound is a sum of 10,000 two-state variables, with mean $N p = 2500$ and spread $\sqrt{N p(1 - p)} = 43.3$ (Lecture 1.2). By the central limit theorem it is Gaussian, and 2600 is

$$
z = \frac{2600 - 2500}{43.3} = 2.3
$$

standard deviations above the mean. A Gaussian has 1.0% of its probability above $z = 2.3$. The exact binomial sum, with its 7400 terms, also gives 1.0%.
:::

:::{tip} **Going further: a proof of the central limit theorem**
:class: dropdown

The proof needs one new tool. The **characteristic function** of a random variable is the average

$$
G(k) = \big\langle e^{ikx}\big\rangle = \int p(x)\,e^{ikx}\,dx
$$

It is the Fourier transform of the density ([Appendix A3](../appendix_a/a3_delta_fourier.md)) and holds the same information: knowing $G(k)$ for every $k$ fixes $p(x)$. Expanding the exponential shows that its Taylor coefficients are the moments, $G(k) = 1 + ik\langle x\rangle - \tfrac{1}{2}k^2\langle x^2\rangle + \dots$

To keep the algebra short, measure every term from its mean in units of its spread, $y_i = (x_i - \mu)/\sigma$, so that $\langle y\rangle = 0$ and $\langle y^2\rangle = 1$. The scaled sum of the theorem is then $z = (y_1 + \dots + y_N)/\sqrt{N}$.

**Step 1: the average factorizes.** The exponential of a sum is a product, and the average of a product of independent variables is the product of their averages (Lecture 1.2). All $N$ factors are the same:

$$
G_z(k) = \Big\langle e^{ik(y_1 + \dots + y_N)/\sqrt{N}}\Big\rangle = \Big\langle e^{iky/\sqrt{N}}\Big\rangle^{N} = \left[G\!\left(\frac{k}{\sqrt{N}}\right)\right]^{N}
$$

**Step 2: for large $N$ only two moments are left.** The argument $k/\sqrt{N}$ is small, so expand $G$. The linear term vanishes because the mean of $y$ is zero, and the quadratic term has the coefficient $\tfrac{1}{2}$ because its variance is one:

$$
G\!\left(\frac{k}{\sqrt{N}}\right) = 1 - \frac{k^2}{2N} + \dots
$$

The terms left out are smaller than $1/N$. The first of them is $(ik)^3\langle y^3\rangle/(6N^{3/2})$.

**Step 3: take the limit**, with $(1 + a/N)^N \to e^{a}$:

$$
G_z(k) = \left[1 - \frac{k^2}{2N} + \dots\right]^{N} \;\xrightarrow[\;N \to \infty\;]{}\; e^{-k^2/2}
$$

**Step 4: recognize the answer.** The characteristic function of a standard Gaussian follows by completing the square ([Appendix A1](../appendix_a/a1_gaussian.md)), $-\tfrac{1}{2}z^2 + ikz = -\tfrac{1}{2}(z - ik)^2 - \tfrac{1}{2}k^2$:

$$
\int_{-\infty}^{\infty}\frac{1}{\sqrt{2\pi}}\,e^{-z^2/2}\,e^{ikz}\,dz = e^{-k^2/2}
$$

The two characteristic functions agree, so the densities agree: $z$ is a standard Gaussian. Every property of one term except $\mu$ and $\sigma$ was in the terms that step 2 left out.

**How fast? Cumulants.** Take the logarithm of step 1 for the unscaled sum: $\ln G_S(k) = N\ln G(k)$. The Taylor coefficients of $\ln G$ are the cumulants of the box on cumulants, with $k$ replaced by $ik$:

$$
\ln G(k) = i k\,\mu - \frac{k^2}{2}\,\sigma^2 + \frac{(ik)^3}{3!}\,\kappa_3 + \frac{(ik)^4}{4!}\,\kappa_4 + \dots
$$

So **every cumulant of a sum is $N$ times the cumulant of one term**. Scaling the sum by its spread $\sigma\sqrt{N}$ divides the $n$th cumulant by $(\sigma\sqrt{N})^n$:

$$
\frac{N\,\kappa_n}{(\sigma\sqrt{N})^n} \;\propto\; N^{1 - n/2}
$$

The second cumulant of $z$ stays equal to 1. The third, which measures lopsidedness, falls as $1/\sqrt{N}$, the fourth as $1/N$, and all the higher ones faster.

The proof needs the variance to exist. A distribution with tails so heavy that $\sigma^2$ is infinite does not obey the theorem: its sums are dominated by a few enormous terms. The logarithm of a characteristic function returns in Module 3, where $\ln Z$ generates the cumulants of the energy, and in Lecture 4.5. The four steps follow Y. Oono, *Perspectives on Statistical Thermodynamics* (Cambridge University Press, 2017), section 4.7.
:::

### The random walk

A walker on a line takes a step $s_i$ at every tick of a clock: $+\ell$ or $-\ell$ with equal probability, independently of the steps before. One step has mean $\mu = 0$ and variance $\sigma^2 = \ell^2$. The position after $N$ steps is the sum of the steps, so everything above applies with no further work.

:::{important} **Random walk**

$$
x_N = \sum_{i=1}^{N} s_i, \quad s_i = \pm\ell \qquad\Longrightarrow\qquad \langle x_N\rangle = 0, \qquad \langle x_N^2\rangle = N\ell^2
$$

$$
P(x) \approx \frac{1}{\sqrt{2\pi N\ell^2}}\,\exp\!\left[-\frac{x^2}{2N\ell^2}\right]
$$

- $\ell$: the length of a step. $N$: the number of steps.
- $\langle x_N\rangle = 0$: left and right are equally likely, so the cloud of walkers stays centered on the start.
- $\sqrt{\langle x_N^2\rangle} = \ell\sqrt{N}$: the **root mean square displacement**, the size of the cloud. The cross terms $\langle s_i s_j\rangle$ vanish because the steps are independent.
- The Gaussian is a density in $x$. The exact distribution is binomial: $n$ steps to the right, with $x = (2n - N)\ell$.
:::

```{code-cell} python
:tags: [hide-input]
# fig: rw_walks
rng = np.random.default_rng(3)
steps = rng.choice([-1, 1], (30, 1000))
x = np.concatenate([np.zeros((30, 1)), np.cumsum(steps, axis=1)], axis=1)
n = np.arange(1001)

fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"wspace": 0.28})
ax.plot(n, x.T, color=TEAL, lw=0.8, alpha=0.6)
for sign in (1, -1):
    ax.plot(n, sign * np.sqrt(n), color=CARDINAL, lw=2.2)
ax.text(40, 60, r"$\pm\,\ell\sqrt{N}$", color=CARDINAL, fontsize=14)
ax.set_xlabel("number of steps, $N$"); ax.set_ylabel(r"position, $x/\ell$"); ax.set_xlim(0, 1000); ax.set_ylim(-80, 80)

zz = np.linspace(-3.6, 3.6, 300)
bx.plot(zz, norm.pdf(zz), color=CARDINAL, lw=2.2, zorder=0)
for N_, col, ms in zip([10, 100, 1000], [ORANGE, PURPLE, TEAL], [8, 5.5, 3.5]):
    k = np.arange(N_ + 1)
    bx.plot((2 * k - N_) / np.sqrt(N_), binom.pmf(k, N_, 0.5) * np.sqrt(N_) / 2, "o", color=col, ms=ms)
for (tx, ty), lab, col in zip([(1.45, 0.36), (1.45, 0.315), (1.45, 0.27)], ["$N = 10$", "$N = 100$", "$N = 1000$"], [ORANGE, PURPLE, TEAL]):
    bx.text(tx, ty, lab, color=col, fontsize=13)
bx.set_xlabel(r"scaled position, $x/(\ell\sqrt{N})$"); bx.set_ylabel("density"); bx.set_xlim(-3.6, 3.6); bx.set_ylim(0, 0.44)
plt.show()
```

Fig. Left: thirty random walks of 1000 steps, with the root mean square displacement $\pm\ell\sqrt{N}$ (red). Right: the exact binomial distribution of the position after 10, 100 and 1000 steps (points), plotted against the scaled position, and the standard Gaussian (red).

- **The walks spread, but slowly.** After 1000 steps most walkers are within about 30 steps of the start. A walker that never turned back would be at 1000.
- **Scaled by $\sqrt{N}$, all the distributions are one curve.** Ten steps are already close to the Gaussian, and the points for 100 and 1000 steps lie on it.
- **The step could have been anything.** Uniform steps, Gaussian steps, or steps of two different lengths give the same cloud, as long as the variance of a step is $\ell^2$. The walk forgets everything about its steps except their variance.

:::{note} **Example: a polymer is a random walk**

A long flexible polymer is a chain of $N$ segments of length $b$ that point in independent random directions. The DNA of bacteriophage $\lambda$ is 16.5 $\mu$m long, and double-stranded DNA behaves as a chain of segments of $b = 100$ nm. How far apart are its two ends in solution?

**Solution.** The end-to-end vector is a sum of $N$ independent vectors of length $b$, $\mathbf{R} = \mathbf{r}_1 + \dots + \mathbf{r}_N$. The cross terms $\langle \mathbf{r}_i\cdot\mathbf{r}_j\rangle$ vanish as they do for the walk on a line, so

$$
\langle R^2\rangle = N b^2 \qquad\Longrightarrow\qquad \sqrt{\langle R^2\rangle} = b\sqrt{N}
$$

The chain has $N = 16{,}500/100 = 165$ segments, so its ends are $100\ \text{nm}\times\sqrt{165} = 1.3\ \mu$m apart: a coil thirteen times smaller than the stretched molecule. Here the number of segments plays the role of the number of steps. Lecture 4.5 and [Appendix C3](../appendix_c/03_condensates.md) build the theory of polymers on this picture.
:::

### From steps to time: diffusion

If the walker takes one step every $\tau$ seconds, the number of steps is $N = t/\tau$ and the mean square displacement grows in proportion to the time: $\langle x^2\rangle = \ell^2 t/\tau$. The step length and the step time enter only through the combination $D = \ell^2/2\tau$, the **diffusion coefficient**.

:::{important} **Diffusion**

$$
\langle x^2\rangle = 2Dt, \qquad D = \frac{\ell^2}{2\tau} \qquad\qquad p(x, t) = \frac{1}{\sqrt{4\pi D t}}\,\exp\!\left[-\frac{x^2}{4Dt}\right]
$$

- $D$: the diffusion coefficient, in m$^2$/s. It is all that remains of the microscopic steps.
- $p(x, t)$: the density of the position at time $t$ of a walker that started at $x = 0$. A Gaussian of variance $2Dt$.
- In $d$ dimensions each coordinate is an independent walk, so $\langle r^2\rangle = 2dDt$.
- The distance covered grows as $\sqrt{t}$. The time to cover a distance $L$ is about $L^2/2D$.
:::

```{code-cell} python
:tags: [hide-input]
# fig: rw_spreading
D = 10.0                                                   # a small protein inside a cell, um^2/s
fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"wspace": 0.3})
xs = np.linspace(-5, 5, 500)
for t, col, (tx, ty) in zip([0.01, 0.04, 0.16], [ORANGE, PURPLE, TEAL], [(0.55, 0.78), (1.15, 0.33), (2.4, 0.15)]):
    ax.plot(xs, norm.pdf(xs, 0, np.sqrt(2 * D * t)), color=col)
    ax.text(tx, ty, f"$t = {1000 * t:.0f}$ ms", color=col, fontsize=13)
ax.set_xlabel(r"position, $x$ ($\mu$m)"); ax.set_ylabel(r"$p(x, t)$ ($\mu$m$^{-1}$)"); ax.set_xlim(-5, 5); ax.set_ylim(0, 0.95)

L = np.logspace(-1.5, 6.5, 50)                             # um
bx.loglog(L, L**2 / (2 * D), color=CARDINAL, lw=2)
marks = [(1, "bacterium, 50 ms", "left", 2.5), (20, "animal cell, 20 s", "left", 2.5),
         (1e3, "1 mm, 14 hours", "right", 0.4), (1e6, "1 m of nerve, 1600 years", "right", 0.4)]
for Lm, lab, ha, shift in marks:
    bx.plot(Lm, Lm**2 / (2 * D), "o", color=TEAL, ms=8)
    bx.text(Lm * shift, Lm**2 / (2 * D), lab, ha=ha, va="center", fontsize=12)
bx.text(4e3, 3e2, r"$t = L^2/2D$", color=CARDINAL, fontsize=14, rotation=0)
bx.set_xlabel(r"distance, $L$ ($\mu$m)"); bx.set_ylabel("time to diffuse (s)"); bx.set_xlim(L[0], L[-1]); bx.set_ylim(1e-4, 1e13)
plt.show()
```

Fig. A small protein in a cell, $D = 10\ \mu$m$^2$/s. Left: the density of its position 10, 40 and 160 ms after release at $x = 0$. Right: the time needed to diffuse a distance $L$ (red), with four distances marked.

- **Four times the time, twice the width.** Each curve is twice as wide and half as high as the one before.
- **Diffusion is fast over small distances and hopeless over large ones.** The same protein that crosses a bacterium in 50 ms would need 1600 years to travel down a one-meter nerve. Large cells move their cargo with motors and flows.
- **This answers the opening question.** The protein moves at 10 m/s, but it reverses so often that only $\sqrt{N}$ of its $N$ steps add up.

The Gaussian $p(x, t)$ is also the solution of a differential equation, the diffusion equation $\partial p/\partial t = D\,\partial^2 p/\partial x^2$. The first dropdown below gets it from the walk in three lines, and Lectures 6.1 and 6.2 start from it and add forces. The second dropdown uses the same argument to find how long a walker takes to reach a boundary.

:::{tip} **Going further: the diffusion equation from the jump rule**
:class: dropdown

The spreading Gaussian describes the walk as a whole. The same result follows from asking how the density at one point changes in one step. Let the walker step $+\ell$ with probability $p_+$ and $-\ell$ with probability $p_- = 1 - p_+$, once every $\tau$. To be at $x$ after the step it was at $x - \ell$ and stepped right, or at $x + \ell$ and stepped left:

$$
p(x, t + \tau) = p_+\,p(x - \ell, t) + p_-\,p(x + \ell, t)
$$

Expand both sides for small $\tau$ and small $\ell$, with all derivatives taken at $(x, t)$:

$$
p + \tau\,\frac{\partial p}{\partial t} = p - (p_+ - p_-)\,\ell\,\frac{\partial p}{\partial x} + \frac{\ell^2}{2}\,\frac{\partial^2 p}{\partial x^2}
$$

The first terms cancel. Dividing by $\tau$ gives

$$
\frac{\partial p}{\partial t} = -v\,\frac{\partial p}{\partial x} + D\,\frac{\partial^2 p}{\partial x^2}, \qquad v = (p_+ - p_-)\,\frac{\ell}{\tau}, \qquad D = \frac{\ell^2}{2\tau}
$$

- **Without bias**, $p_+ = p_-$, this is the diffusion equation. Its solution for a walker released at $x = 0$ is the Gaussian of the box, as substitution shows.
- **With bias** the density also drifts at the velocity $v$ of Problem 4, and the solution is the same Gaussian centered at $vt$.
- **It is a conservation law.** Written as $\partial p/\partial t = -\partial J/\partial x$ with the current $J = v\,p - D\,\partial p/\partial x$, it says that probability is moved and never created or lost. The second part of $J$ is Fick's law: diffusion carries probability from where there is more to where there is less.

The limit is taken with $\ell$ and $\tau$ going to zero at fixed $D$ and $v$, which requires a small bias, $p_+ - p_- = v\ell/2D$. Lecture 6.2 lets the drift velocity depend on position through a force and obtains the Smoluchowski equation, of which this is the simplest case. The derivation follows U. Schwarz, *Theoretical Statistical Physics* (lecture notes, Heidelberg University).
:::

:::{tip} **Going further: how long until a walker reaches a boundary?**
:class: dropdown

A molecule diffuses on a segment between $x = 0$ and $x = b$ and is absorbed when it touches either end. How long does that take on average? Call the answer $T(x)$ for a walker that starts at $x$. It is the **mean first-passage time**.

One step takes a time $\tau$ and leaves the walker at $x + \ell$ or at $x - \ell$ with equal odds. From there the mean time still to go is $T$ at the new position:

$$
T(x) = \tau + \tfrac{1}{2}\big[\,T(x + \ell) + T(x - \ell)\,\big]
$$

Expand to second order in $\ell$. The terms $T(x)$ cancel, the first derivatives cancel, and what is left is

$$
D\,\frac{d^2T}{dx^2} = -1, \qquad D = \frac{\ell^2}{2\tau}
$$

This is an ordinary differential equation, and the boundary conditions say what the ends do. A walker that starts on an absorbing end is there already, so $T = 0$ at that end. At a reflecting end the slope vanishes, $dT/dx = 0$.

- **Two absorbing ends**, $T(0) = T(b) = 0$: $T(x) = x\,(b - x)/2D$. The wait is longest from the middle, $b^2/8D$. Averaged over a uniform choice of the starting point it is $b^2/12D$.
- **One reflecting end at $x = 0$ and one absorbing end at $x = b$**: $T(x) = (b^2 - x^2)/2D$. From the reflecting end the time is $b^2/2D$, which is the estimate $L^2/2D$ of the box, now exact.

Every answer is a number times $b^2/D$. The scaling follows from the units alone, and the number takes the calculation. For the protein of the figure, $D = 10\ \mu$m$^2$/s, in a bacterium with $b = 1\ \mu$m: 8 ms from a random start to either pole, and 50 ms from one pole to the other.

Lecture 6.4 adds a force to the same equation. The mean first-passage time over an energy barrier is then the inverse of the rate of a chemical reaction. The calculation follows U. Schwarz, *Theoretical Statistical Physics* (lecture notes, Heidelberg University).
:::

:::{tip} **Going further: the random walk by Fourier transform**
:class: dropdown

The distribution of the position can be computed directly, for steps of any kind. Let every step be drawn from a density $w(s)$ with mean zero and variance $\ell^2$.

**Step 1: a delta function selects the walks that end at $x$.** The Dirac delta function $\delta(y)$ ([Appendix A3](../appendix_a/a3_delta_fourier.md)) is zero everywhere except at $y = 0$ and integrates to one, so that $\int f(y)\,\delta(y - a)\,dy = f(a)$. The density of the position after $N$ steps is the sum over all sequences of steps, each weighted by its probability, that keeps only the sequences adding up to $x$:

$$
P_N(x) = \int ds_1 \cdots \int ds_N\, w(s_1)\cdots w(s_N)\,\delta\big(x - s_1 - \dots - s_N\big)
$$

For two steps the integral over $s_2$ can be done at once and gives $P_2(x) = \int w(s_1)\,w(x - s_1)\,ds_1$, the convolution of two step densities. For $N$ steps the delta function ties all the integrals together.

**Step 2: write the delta function as a sum of waves.**

$$
\delta(y) = \int_{-\infty}^{\infty}\frac{dk}{2\pi}\,e^{-iky}
$$

With $y = x - s_1 - \dots - s_N$ the exponential is a product, $e^{-ikx}\,e^{iks_1}\cdots e^{iks_N}$, with one factor for each step. The constraint is gone, and the $N$ integrals over the steps are separate and identical:

$$
P_N(x) = \int_{-\infty}^{\infty}\frac{dk}{2\pi}\,e^{-ikx}\left[\int w(s)\,e^{iks}\,ds\right]^{N} = \int_{-\infty}^{\infty}\frac{dk}{2\pi}\,e^{-ikx}\,\big[G(k)\big]^{N}
$$

Here $G(k) = \langle e^{iks}\rangle$ is the characteristic function of one step, the same function as in the proof of the central limit theorem. The result is exact for every $N$: **the Fourier transform of $P_N$ is the $N$th power of the Fourier transform of one step.** For the coin-flip walker $G(k) = \tfrac{1}{2}(e^{ik\ell} + e^{-ik\ell}) = \cos k\ell$. Expanding $\cos^N k\ell$ with the binomial theorem and transforming term by term returns the binomial distribution of the box above.

**Step 3: many steps.** $|G(k)| \le 1$, and $G = 1$ at $k = 0$, so the $N$th power is negligible except near $k = 0$. There $G(k) = 1 - \tfrac{1}{2}k^2\ell^2 + \dots$, which is the start of an exponential:

$$
\big[G(k)\big]^{N} \approx e^{-N\ell^2k^2/2}
$$

For the coin flip, $\cos^N k\ell$ returns to $\pm 1$ at $k\ell = \pi, 2\pi, \dots$ These extra peaks only record that the walker sits on a lattice. They do not change the smooth envelope.

**Step 4: transform back.** The integral over $k$ is Gaussian, and completing the square gives

$$
P_N(x) = \int_{-\infty}^{\infty}\frac{dk}{2\pi}\,e^{-ikx}\,e^{-N\ell^2k^2/2} = \frac{1}{\sqrt{2\pi N\ell^2}}\,\exp\!\left[-\frac{x^2}{2N\ell^2}\right]
$$

This is the Gaussian of the random walk box, now derived without choosing a step rule: only the variance $\ell^2$ of a step entered.

**What it says about diffusion.** With $N = t/\tau$ and $D = \ell^2/2\tau$ the exponent is $N\ell^2k^2/2 = Dk^2t$. The Fourier transform of the density is

$$
\tilde{p}(k, t) = e^{-Dk^2t} \qquad\Longrightarrow\qquad \frac{\partial\tilde{p}}{\partial t} = -Dk^2\,\tilde{p}
$$

A ripple of wavelength $2\pi/k$ in the density decays at the rate $Dk^2$. Fine ripples die first, which is how diffusion smooths a profile. Multiplying a Fourier transform by $-k^2$ is taking the second derivative with respect to $x$, so the equation on the right is the diffusion equation, $\partial p/\partial t = D\,\partial^2 p/\partial x^2$, reached here without a Taylor expansion in $x$.
:::

The widget releases a few thousand walkers and compares them with both predictions. Change the rule for a step (a coin flip, a uniform step, a Gaussian step): as long as the variance of a step is the same, so is everything else.

```{anywidget} ../widgets/diffusion_walkers.mjs
{"N": 3000, "ell": 1}
```

- **The histogram follows the Gaussian of variance $2Dt$** from the first few tens of steps on.
- **The mean square displacement follows the line $2Dt$**, for every step rule.

### Large deviations: the rare walkers

The central limit theorem describes fluctuations of the size of the spread, a few times $\sigma\sqrt{N}$ around the mean of the sum. It says nothing reliable about deviations that are a finite fraction of $N$: all the atoms of a gas in one half of the box, a walker that goes right 90% of the time. Lecture 1.1 found these to be extraordinarily improbable. How improbable can be computed.

Take $N$ independent two-state units, each "on" with probability $p$, and ask for the probability that a fraction $f = n/N$ of them is on. This is the binomial distribution, and for large $N$ Stirling's approximation turns its logarithm into $N$ times a function of $f$ alone:

$$
\begin{aligned}
\ln P_N(f) &= \ln\frac{N!}{n!\,(N - n)!} + n\ln p + (N - n)\ln(1 - p) \\
&\approx -N\left[f\ln\frac{f}{p} + (1 - f)\ln\frac{1 - f}{1 - p}\right]
\end{aligned}
$$

:::{important} **Large deviations**

$$
P_N(f) \approx e^{-N I(f)}, \qquad I(f) = f\ln\frac{f}{p} + (1 - f)\ln\frac{1 - f}{1 - p}
$$

- $f = n/N$: the observed fraction of units that are on. $p$: the probability that one unit is on.
- $I(f)$: the **rate function**. It does not depend on $N$. It is zero at $f = p$ and positive everywhere else.
- The $\approx$ means that the two sides agree in the exponent: $-\ln P_N(f)/N \to I(f)$ for large $N$.
- A deviation that is a fixed fraction of $N$ has a probability that falls **exponentially** with $N$.
:::

The same form holds for the average of $N$ independent variables of any kind, $P(\bar{x}) \approx e^{-N I(\bar{x})}$, with a rate function that depends on the distribution of one term. [Appendix A6](../appendix_a/a6_large_deviations.md) has the general theory and the rate functions of the common distributions.

:::{tip} **Going further: the rate function of any variable**
:class: dropdown

For the two-state unit the rate function came from Stirling's approximation. For the average of $N$ independent variables of any kind it comes from one inequality. A positive variable $Y$ exceeds a value $c$ with a probability of at most $\langle Y\rangle/c$, because the values above $c$ alone contribute at least $c\,P(Y \ge c)$ to the mean.

Take a value $a$ above the mean $\mu$ and any $k > 0$. The average is at least $a$ exactly when $e^{kS_N}$ is at least $e^{kNa}$. Apply the inequality to $Y = e^{kS_N}$, whose mean factorizes over the independent terms, and write $M(k) = \langle e^{kx}\rangle$ for the average of one factor:

$$
P(\bar{x}_N \ge a) \;\le\; e^{-kNa}\,\big\langle e^{kS_N}\big\rangle = e^{-kNa}\,M(k)^{N} = e^{-N[\,ka - \ln M(k)\,]}
$$

This holds for every $k > 0$, so the best bound has the largest exponent:

$$
I(a) = \max_k\big[\,k\,a - \ln M(k)\,\big]
$$

The bound is also the right exponent, $-\ln P/N \to I(a)$ for large $N$. This is **Cramér's theorem**. Two checks:

- **A two-state unit** has $M(k) = 1 - p + p\,e^{k}$. The maximum is at $e^{k} = a(1 - p)/[p(1 - a)]$, and substituting gives $I(a) = a\ln(a/p) + (1 - a)\ln[(1 - a)/(1 - p)]$, the rate function of the box.
- **A Gaussian variable** has $\ln M(k) = \mu k + \tfrac{1}{2}\sigma^2k^2$. The maximum is at $k = (a - \mu)/\sigma^2$ and $I(a) = (a - \mu)^2/2\sigma^2$, a parabola everywhere. Only for Gaussian terms is the central limit theorem right for deviations of every size.

$\ln M(k)$ is the cumulant generating function of this lecture, and $M(k) = G(-ik)$ is the characteristic function at an imaginary argument. The rate function is its **Legendre transform** ([Appendix A5](../appendix_a/a5_legendre.md)), the operation that Lecture 2.2 uses to pass from the energy to the free energies. In Module 3 the same pair returns under other names: $\ln Z$, a function of the temperature, and the entropy, a function of the energy.
:::

```{code-cell} python
:tags: [hide-input]
# fig: rw_rate
from scipy.special import gammaln

def rate(f, p):
    """Rate function of a two-state variable: I(f) = f ln(f/p) + (1-f) ln((1-f)/(1-p)), with 0 ln 0 = 0."""
    f = np.asarray(f, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        a = np.where(f > 0, f * np.log(f / p), 0.0)
        b = np.where(f < 1, (1 - f) * np.log((1 - f) / (1 - p)), 0.0)
    return a + b

f = np.linspace(0, 1, 401)
fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"wspace": 0.28})
ax.plot(f, rate(f, 0.5), color=CARDINAL)
ax.plot(f, (f - 0.5)**2 / (2 * 0.25), color=GRAY, ls="--", lw=1.8)
ax.plot(0.5, 0, "o", color="k", ms=7)
ax.annotate("law of large numbers:\nthe minimum, $f = p$", xy=(0.5, 0.012), xytext=(0.5, 0.23), ha="center", fontsize=12,
            arrowprops=dict(arrowstyle="-|>", color="k", lw=1.1))
ax.text(0.5, 0.47, "central limit theorem:\nthe dashed parabola", ha="center", fontsize=12)
ax.text(0.05, 0.64, "$I(f)$", color=CARDINAL, fontsize=14)
ax.set_xlabel("fraction, $f$"); ax.set_ylabel("rate function"); ax.set_xlim(0, 1); ax.set_ylim(0, 0.72)

bx.plot(f, rate(f, 0.5), color=CARDINAL, ls="--", lw=2, zorder=5)
for N_, col in zip([10, 100, 1000], [ORANGE, PURPLE, TEAL]):
    k = np.arange(N_ + 1)
    lnP = gammaln(N_ + 1) - gammaln(k + 1) - gammaln(N_ - k + 1) - N_ * np.log(2)
    bx.plot(k / N_, -lnP / N_, "o-" if N_ == 10 else "-", color=col, ms=5, lw=3.5 if N_ == 1000 else 1.8)
for ty, lab, col in zip([0.66, 0.6, 0.54, 0.48], ["$N = 10$", "$N = 100$", "$N = 1000$", "$I(f)$"], [ORANGE, PURPLE, TEAL, CARDINAL]):
    bx.text(0.5, ty, lab, color=col, fontsize=13, ha="center")
bx.set_xlabel("fraction, $f$"); bx.set_ylabel(r"$-\ln P_N(f)\,/\,N$"); bx.set_xlim(0, 1); bx.set_ylim(0, 0.72)
plt.show()
```

Fig. Left: the rate function for $p = 1/2$ (red) and its parabolic approximation around the minimum (gray, dashed). Right: the exact binomial probability for $N = 10$, 100 and 1000, plotted as $-\ln P_N(f)/N$, against the rate function (red, dashed).

- **Divided by $N$, the logarithms of very different distributions are one curve.** The probabilities themselves differ by hundreds of orders of magnitude; what they share is the rate function.
- **The minimum is the law of large numbers.** Every $f$ other than $p$ has a probability that vanishes as $N$ grows.
- **The parabola is the central limit theorem.** Near the minimum, $I(f) \approx (f - p)^2/2p(1 - p)$, a Gaussian in $f$ with the variance $p(1 - p)/N$ of Lecture 1.2.
- **Far from the minimum the parabola is too low.** There the Gaussian overestimates how often a rare event happens.

:::{note} **Example: the gas that stays to one side**

A box holds 1000 atoms, each equally likely to be in either half. Estimate the probability that (a) 60% or (b) 90% of the atoms are in the left half, and compare with what a Gaussian would give.

**Solution.** With $p = 1/2$ the rate function is $I(f) = f\ln 2f + (1 - f)\ln 2(1 - f)$.

(a) $I(0.6) = 0.6\ln 1.2 + 0.4\ln 0.8 = 0.0201$, so $P \approx e^{-20.1} \approx 10^{-9}$. The parabola gives $(0.1)^2/0.5 = 0.0200$: the Gaussian is still accurate.

(b) $I(0.9) = 0.9\ln 1.8 + 0.1\ln 0.2 = 0.368$, so $P \approx e^{-368} \approx 10^{-160}$. The parabola gives $(0.4)^2/0.5 = 0.320$ and a probability of $e^{-320} \approx 10^{-139}$, too large by 21 orders of magnitude.

At $f = 1$ the rate function is $\ln 2$ and $P = e^{-N\ln 2} = 2^{-N}$, the exact result of Lecture 1.1 for all the atoms on the left. The Gaussian is a good description of what is usually seen, and a poor one of what is almost never seen.
:::

The three theorems of this lecture describe the same distribution at three levels of detail:

| | what it describes | size of the deviation | statement |
| :-- | :-- | :-- | :-- |
| law of large numbers | the typical value | none | $\bar{x}_N \to \mu$ |
| central limit theorem | the usual fluctuations | of order $\sigma/\sqrt{N}$ | Gaussian around $\mu$ with variance $\sigma^2/N$ |
| large deviations | the rare events | of order 1 | $P(\bar{x}) \approx e^{-N I(\bar{x})}$ |

The rate function is the first appearance of a pattern that organizes the rest of the course: the probability of a macrostate is the exponential of $N$ times a function of the macrostate, and the most probable macrostate is found by minimizing that function. The next lecture identifies the function as an entropy.

### Summary

:::{list-table}
:header-rows: 1
:widths: 22 38 40

* - idea
  - key equation
  - what it says
* - sum of $N$ variables
  - $\langle S_N\rangle = N\mu$, $\;\sigma_S^2 = N\sigma^2$
  - the mean grows as $N$, the spread as $\sqrt{N}$: relative fluctuations fall as $1/\sqrt{N}$
* - cumulants
  - $\ln\langle e^{kx}\rangle = \mu k + \tfrac{1}{2}\sigma^2k^2 + \dots$
  - every cumulant of independent variables adds; a Gaussian has only the first two
* - law of large numbers
  - $\sigma_{\bar{x}} = \dfrac{\sigma}{\sqrt{N}}$
  - an average converges to the mean; its error bar halves for four times the data
* - central limit theorem
  - $\dfrac{S_N - N\mu}{\sigma\sqrt{N}} \to$ standard Gaussian
  - a sum of many independent terms is Gaussian; only $\mu$ and $\sigma$ of a term matter
* - random walk
  - $\langle x_N^2\rangle = N\ell^2$
  - $N$ steps of length $\ell$ cover a distance $\ell\sqrt{N}$
* - diffusion
  - $\langle x^2\rangle = 2Dt$, $\;D = \dfrac{\ell^2}{2\tau}$
  - positions are Gaussian with variance $2Dt$; a distance $L$ takes a time $L^2/2D$
* - large deviations
  - $P_N(f) \approx e^{-N I(f)}$
  - a deviation of order 1 is exponentially rare in $N$; the rate function gives the exponent
:::

The next lecture asks what the logarithm of a probability measures, and finds **entropy**.

### Problems

Problems 1 to 5 come with worked solutions. Problems 6 to 8 are for class and homework, without solutions.

#### Problem 1: Averaging calorimeter runs

One run of an isothermal titration calorimeter gives the enthalpy of binding of a ligand with a random error of $\sigma = 2.0$ kJ/mol. (a) What is the error bar of the average of 4 independent runs? (b) How many runs are needed for an error bar of 0.5 kJ/mol? Of 0.2 kJ/mol? (c) The instrument is miscalibrated and adds 1.5 kJ/mol to every run. What does averaging do to this error? (d) The four runs use the same stock solution, whose concentration error shifts all of them together, so that the errors of any two runs have a covariance of $c = 1.0$ (kJ/mol)$^2$. Find the error bar of the average of 4 runs, and of a very large number of runs.

:::{admonition} **Solution**
:class: dropdown solution

(a) $\sigma_{\bar{x}} = \sigma/\sqrt{N} = 2.0/\sqrt{4} = 1.0$ kJ/mol.

(b) $N = (\sigma/\sigma_{\bar{x}})^2$: 16 runs for 0.5 kJ/mol and 100 runs for 0.2 kJ/mol.

(c) Nothing. Every run is drawn from a distribution whose mean is the true value plus 1.5 kJ/mol, and the average converges to that mean. Averaging removes random error and leaves a systematic one untouched.

(d) The variance of the sum of $N$ runs is the $N$ single variances plus the covariances of all $N(N - 1)$ ordered pairs, and the average divides the sum by $N$:

$$
\sigma_{\bar{x}}^2 = \frac{N\sigma^2 + N(N - 1)\,c}{N^2} = \frac{\sigma^2}{N} + \left(1 - \frac{1}{N}\right)c
$$

For $N = 4$: $1.0 + 0.75 = 1.75$ (kJ/mol)$^2$, an error bar of 1.3 kJ/mol instead of 1.0. For $N \to \infty$ the variance tends to $c$, an error bar of 1.0 kJ/mol that no amount of repetition removes. The $1/\sqrt{N}$ law needs independent measurements.
:::

#### Problem 2: A clock made of many steps

A motor protein completes one cycle by passing through 50 chemical steps in a row. Each step takes an exponentially distributed time with a mean of 2 ms, independently of the others. (a) Find the mean and the standard deviation of the time of a full cycle. (b) Compare the relative spread of the cycle time with that of a process that has a single step of the same mean duration. (c) Estimate the probability that a cycle takes longer than 130 ms. (d) How does the relative spread of the cycle time depend on the number of steps, and what does this suggest about how a cell can build an accurate timer from unreliable parts?

:::{admonition} **Solution**
:class: dropdown solution

(a) One step has $\mu = 2$ ms and, being exponential, $\sigma = 2$ ms. The cycle time is the sum of 50 independent steps: $\langle T\rangle = 50 \times 2 = 100$ ms and $\sigma_T = 2\sqrt{50} = 14$ ms.

(b) The relative spread of the cycle is $14/100 = 14\%$. A single exponential step of mean 100 ms would have a relative spread of 100%.

(c) By the central limit theorem $T$ is close to Gaussian. $z = (130 - 100)/14.1 = 2.1$, and a Gaussian has 1.7% of its probability above $z = 2.1$.

(d) $\sigma_T/\langle T\rangle = 1/\sqrt{N}$ for $N$ equal steps. A single chemical step is the worst possible clock, but a chain of many steps is a good one. A histogram of cycle times that is narrow and peaked away from zero is therefore evidence of several hidden steps, and the measured relative spread gives a lower bound on their number.
:::

#### Problem 3: Diffusion across a synapse and through a tissue

(a) The neurotransmitter glutamate has $D = 500\ \mu$m$^2$/s and must cross a synaptic cleft of 20 nm. How long does it take? (b) Oxygen in tissue has $D = 2000\ \mu$m$^2$/s. How long does it take to diffuse 100 $\mu$m? To diffuse 1 cm? (c) A cell needs its oxygen within about one second of delivery. How far can it be from a blood vessel?

:::{admonition} **Solution**
:class: dropdown solution

(a) $t = L^2/2D = (0.02\ \mu\text{m})^2/(2\times 500\ \mu\text{m}^2/\text{s}) = 4\times 10^{-7}$ s, less than a microsecond. Diffusion is the fastest transport there is over molecular distances, which is why synapses use it.

(b) For 100 $\mu$m: $t = (100)^2/(2\times 2000) = 2.5$ s. For 1 cm $= 10^4\ \mu$m: $t = 10^8/4000 = 2.5\times 10^4$ s, about 7 hours. A hundred times the distance takes ten thousand times as long.

(c) $L = \sqrt{2Dt} = \sqrt{2\times 2000\times 1} = 63\ \mu$m. In animal tissues cells are rarely more than a few tens of micrometers from a capillary. An organism larger than a fraction of a millimeter cannot live on diffusion alone and needs a circulation.
:::

#### Problem 4: Drift against diffusion

A walker steps $+\ell$ with probability $p$ and $-\ell$ with probability $1 - p$, once every $\tau$. (a) Find the mean and the variance of its position after $N$ steps. (b) For $p = 0.51$, after how many steps does the mean displacement exceed the spread? (c) Write the mean displacement as $vt$ and the variance as $2Dt$, and find the time $t^*$ after which the drift dominates in terms of $v$ and $D$. (d) A protein with $D = 10\ \mu$m$^2$/s is carried by a flow of $v = 1\ \mu$m/s. Find $t^*$ and the distance traveled by then.

:::{admonition} **Solution**
:class: dropdown solution

(a) One step has mean $\mu = p\,\ell - (1 - p)\,\ell = (2p - 1)\,\ell$ and $\langle s^2\rangle = \ell^2$, so its variance is $\ell^2 - (2p - 1)^2\ell^2 = 4p(1 - p)\,\ell^2$. For the sum:

$$
\langle x_N\rangle = N(2p - 1)\,\ell, \qquad \sigma_x^2 = 4Np(1 - p)\,\ell^2
$$

(b) The mean grows as $N$ and the spread as $\sqrt{N}$, so the mean always wins in the end. They are equal when $N(2p - 1) = 2\sqrt{Np(1 - p)}$, that is $N^* = 4p(1 - p)/(2p - 1)^2 = 4(0.51)(0.49)/(0.02)^2 \approx 2500$ steps.

(c) With $N = t/\tau$: $v = (2p - 1)\,\ell/\tau$ and $D = 2p(1 - p)\,\ell^2/\tau$, which is $\ell^2/2\tau$ for a small bias. The drift $vt$ equals the spread $\sqrt{2Dt}$ at $t^* = 2D/v^2$.

(d) $t^* = 2(10)/1^2 = 20$ s, and the distance is $vt^* = 20\ \mu$m. Over shorter distances diffusion is faster than the flow; over longer ones the flow wins. This is roughly the size of an animal cell, and one reason why bacteria need no transport machinery while large cells do.
:::

#### Problem 5: Small and large fluctuations of a density

A box holds $N$ atoms of a gas, each equally likely to be in either half. (a) Evaluate the rate function and its parabolic approximation for a fraction $f = 0.51$ in the left half. (b) Estimate the probability of finding at least 51% of the atoms in the left half for $N = 10^6$ and for $N = 10^{20}$. (c) Repeat (a) for $f = 0.75$. By what factor does the Gaussian approximation misjudge the probability for $N = 1000$? (d) For which deviations is the central limit theorem enough?

:::{admonition} **Solution**
:class: dropdown solution

(a) $I(0.51) = 0.51\ln 1.02 + 0.49\ln 0.98 = 2.0\times 10^{-4}$. The parabola gives $(0.01)^2/0.5 = 2.0\times 10^{-4}$: the same to the digits shown.

(b) $P \approx e^{-N I}$: $e^{-200} \approx 10^{-87}$ for a million atoms, and $e^{-2\times 10^{16}}$ for $10^{20}$ atoms. A one percent excess of density in half of a macroscopic container never happens.

(c) $I(0.75) = 0.75\ln 1.5 + 0.25\ln 0.5 = 0.1308$, and the parabola gives $(0.25)^2/0.5 = 0.1250$. For $N = 1000$ the exponents are $-130.8$ and $-125.0$: the Gaussian probability is too large by a factor $e^{5.8} \approx 330$.

(d) The parabola is the first term of an expansion of $I(f)$ around $f = p$. It is accurate while $f - p$ is small compared with $p$ and $1 - p$, which covers every fluctuation of a few standard deviations when $N$ is large. Deviations that are a finite fraction of the whole need the full rate function.
:::

#### Problem 6: Signal averaging in NMR

An NMR spectrum is acquired by adding up $N$ repeated scans. The signal is the same in every scan. The noise is independent from scan to scan, with zero mean and standard deviation $\sigma$. (a) Show that the signal-to-noise ratio of the sum grows as $\sqrt{N}$. (b) A spectrum acquired in one hour has a signal-to-noise ratio of 5. How long does a ratio of 20 take? (c) A sample of half the concentration gives half the signal per scan. How much longer must it be measured for the same signal-to-noise ratio? (d) Why does a doubling of the magnetic field, which roughly triples the signal per scan, save so much instrument time?

#### Problem 7: The ideal chain

A polymer is modeled as $N$ segments of length $b$ pointing in independent random directions in three dimensions. (a) Show that $\langle R^2\rangle = Nb^2$ for the end-to-end vector $\mathbf{R}$, and that each of its components has the variance $Nb^2/3$. (b) Use the central limit theorem to write the density of $R_x$, and then of the vector $\mathbf{R}$, for large $N$. (c) The logarithm of this density is, up to a constant, the logarithm of the number of chain shapes with end-to-end vector $\mathbf{R}$. How does it change when the chain is stretched from $\mathbf{R} = 0$ to $R$? Compare its form with the energy of a spring. (d) Evaluate the Gaussian density at full extension, $R = Nb$, relative to its value at $R = 0$, for $N = 165$. What is the true probability of a chain longer than $Nb$? Which theorem of this lecture is needed to describe a strongly stretched chain?

#### Problem 8: Project: how fast does a sum become Gaussian?

Use the first widget of this lecture, which reports the distance of the histogram from the Gaussian. (a) For the exponential distribution, record the distance for $N = 1, 2, 5, 10, 20$ and 50 once the histogram has settled, and plot it against $N$ on logarithmic axes. With what power of $N$ does it fall? (b) Repeat for the uniform distribution. Is the power the same? (c) Explain the difference with the cumulants in the proof of the central limit theorem ("Going further" box): which cumulant controls the approach to the Gaussian for a lopsided distribution, and which for a symmetric one? (d) The coin and the die are discrete. What limits how close their histograms can come to the Gaussian curve at small $N$, and how does this show in your numbers?
