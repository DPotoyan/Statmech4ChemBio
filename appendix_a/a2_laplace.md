---
kernelspec:
  name: python3
  display_name: Python 3
---

# A2. Laplace's method and saddle points

[Slides for this page](https://dpotoyan.github.io/Statmech4ChemBio/slides/appendix_a/a2_laplace.html)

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

- An integral of $e^{Nf(x)}$ with large $N$ comes entirely from the neighborhood of the maximum of $f$. **Laplace's method** replaces the integrand there by a Gaussian.
- To the accuracy that thermodynamics needs, **a sum of exponentially many terms equals its largest term**: $\frac{1}{N}\ln\int e^{Nf}dx \to \max f$.
- Applied to the partition function, this turns a **Laplace transform into a Legendre transform**: $F = \min_E\,[E - TS(E)]$.
- The method fails where statistical mechanics becomes interesting: at **two maxima of equal height** (phase coexistence) and at a **flat maximum** (a critical point).
- In the complex plane the same idea is the **saddle point method**. It recovers the number of microstates $\Omega(E)$ from the partition function $Z(\beta)$.
:::

### A peak that sharpens

Statistical mechanics is full of integrals and sums whose exponent is proportional to the number of particles. The integrand $e^{Nf(x)}$ is then a peak around the maximum $x^*$ of $f$, and the peak narrows as $N$ grows. Expanding around the maximum, where $f'(x^*) = 0$ and $f''(x^*) < 0$,

$$
f(x) \approx f(x^*) - \tfrac{1}{2}\,|f''(x^*)|\,(x - x^*)^2
$$

leaves a Gaussian integral ([A1](a1_gaussian.md)).

:::{important} **Laplace's method**

$$
\int e^{Nf(x)}\,dx \;\approx\; e^{Nf(x^*)}\,\sqrt{\frac{2\pi}{N\,|f''(x^*)|}}
$$

- $x^*$: the maximum of $f$ inside the range of integration.
- $e^{Nf(x^*)}$: the height of the peak. $\sqrt{2\pi/N|f''|}$: its width.
- The relative error is of order $1/N$.
- In $n$ variables the width becomes $(2\pi/N)^{n/2}/\sqrt{\det(-\mathbf{H})}$, with $\mathbf{H}$ the matrix of second derivatives at the maximum.
:::

```{code-cell} python
:tags: [hide-input]
# fig: a2_peak
from scipy.special import gammaln
y = np.linspace(0.02, 3.2, 1200)
f = np.log(y) - y + 1                                   # f(y) - f(1) for the integrand of N!
fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.7))
ax = axes[0]
for N, col in [(1, TEAL), (10, ORANGE), (100, CARDINAL)]:
    ax.plot(y, np.exp(-N * (y - 1)**2 / 2), color=GRAY, lw=1.3, ls="--")
    ax.plot(y, np.exp(N * f), color=col)
ax.text(2.45, 0.96, r"$N = 1$", color=TEAL, fontsize=12)
ax.text(2.45, 0.85, r"$N = 10$", color=ORANGE, fontsize=12)
ax.text(2.45, 0.74, r"$N = 100$", color=CARDINAL, fontsize=12)
ax.set_xlabel(r"$y = x/N$"); ax.set_ylabel(r"$e^{N[f(y) - f(1)]}$"); ax.set_ylim(0, 1.08)
ax = axes[1]
N = np.arange(1, 301)
exact = np.exp(gammaln(N + 1) - (N + 1) * np.log(N) + N)        # integral of e^{N(ln y - y)}
lap = np.sqrt(2 * np.pi / N)
ax.loglog(N, exact / lap - 1, color=TEAL)
ax.loglog(N, 1 / (12 * N), color=CARDINAL, lw=1.3, ls="--")
ax.text(12, 2.2e-2, r"error of Laplace's method", color=TEAL, fontsize=12)
ax.text(2.2, 6e-4, r"$1/12N$", color=CARDINAL, fontsize=12)
ax.set_xlabel(r"$N$"); ax.set_ylabel("relative error")
plt.tight_layout(); plt.show()
```

Fig. Left: the integrand of $N! = N^{N+1}\int e^{N(\ln y - y)}dy$, scaled to a peak of one, for three values of $N$ (colors), with the Gaussian that replaces it (gray dashes). Right: the relative error of the result.

- **The peak narrows as $1/\sqrt{N}$** and becomes symmetric. At $N = 100$ the Gaussian cannot be told from the integrand.
- **The error falls as $1/N$.** For a mole it is beyond any measurement.

:::{note} **Example: Stirling's formula**

Find $N!$ for large $N$ from $N! = \int_0^\infty x^Ne^{-x}dx$.

**Solution.** With $x = Ny$ the integral is $N^{N+1}\int_0^\infty e^{N(\ln y - y)}dy$. The exponent $f(y) = \ln y - y$ has its maximum at $y^* = 1$, with $f(1) = -1$ and $f''(1) = -1$:

$$
N! \approx N^{N+1}e^{-N}\sqrt{\frac{2\pi}{N}} = \sqrt{2\pi N}\;N^Ne^{-N}
$$
:::

:::{note} **Example: a power of the sine**

Estimate $\int_0^\pi\sin^Nx\,dx$ and compare with the exact value for $N = 10$, which is $\pi\cdot\tfrac{945}{3840} = 0.7731$.

**Solution.** Write $\sin^Nx = e^{N\ln\sin x}$. The exponent has its maximum at $x^* = \pi/2$, with $f = 0$ and $f'' = -1$, so the integral is $\sqrt{2\pi/N}$. For $N = 10$ this is 0.7927, high by 2.5%. For $N = 100$ the error is 0.25%.
:::

### The largest term

Thermodynamics needs the logarithm of such an integral, divided by $N$. Then the width of the peak does not matter either.

:::{important} **A sum equals its largest term**

$$
\frac{1}{N}\ln\int e^{Nf(x)}\,dx \;\longrightarrow\; \max_x f(x) \qquad (N \to \infty)
$$

- The prefactor $\sqrt{2\pi/N|f''|}$ adds only $\ln N/N$, which vanishes.
- The same holds for a sum of many positive terms $e^{Nf_i}$, provided the number of terms grows no faster than a power of $N$.
- **Extensive quantities are found by maximizing, not by integrating.**
:::

:::{note} **Example: all sequences against the largest group**

$N$ coins have $2^N$ sequences, of which $\binom{N}{N/2} \approx 2^N\sqrt{2/\pi N}$ have equal numbers of heads and tails. Compare the logarithms for $N = 10^{20}$.

**Solution.** $\ln 2^N = N\ln 2 = 6.9\times 10^{19}$. The largest term has $\ln\binom{N}{N/2} = N\ln 2 - \tfrac{1}{2}\ln(\pi N/2)$, and the correction is $\tfrac{1}{2}\ln(1.6\times 10^{20}) = 23$. The two logarithms agree to 18 digits. Counting all the microstates and counting those of the most probable macrostate give the same entropy.
:::

### From Laplace to Legendre

The canonical partition function is a sum over energies of the number of microstates times the Boltzmann factor. With $\Omega(E) = e^{S(E)/k_B}$ this is a Laplace transform whose exponent is extensive.

:::{important} **The free energy is a minimum over the energy**

$$
\begin{gathered}
Z(\beta) = \int\Omega(E)\,e^{-\beta E}\,dE = \int e^{[S(E) - E/T]/k_B}\,dE \\[12pt]
F = -k_BT\ln Z = \min_E\,\big[\,E - TS(E)\,\big]
\end{gathered}
$$

- The maximum of the exponent is where $\partial S/\partial E = 1/T$: the bath sets the energy of the system.
- **The Laplace transform of $\Omega$ became the Legendre transform of $S$** ([A5](a5_legendre.md)).
- The Gaussian around the peak is the distribution of the energy, with variance $k_BT^2C_V$ ([Lecture 3.1](../3_ensembles/nve.md)).
:::

The same step gives every other ensemble: the grand potential from a sum over $N$, the Gibbs free energy from an integral over $V$. It is also the step from a generating function to a rate function in the theory of large deviations ([A6](a6_large_deviations.md)).

### When the method fails

The method assumes one maximum with a nonzero curvature and a large $N$. Each way of breaking this is a piece of physics.

```{code-cell} python
:tags: [hide-input]
# fig: a2_fails
x = np.linspace(-2.1, 2.1, 900)
cases = [(-(x**2), "one maximum", TEAL),
         (-(x**2 - 1)**2, "two equal maxima", CARDINAL),
         (-(x**4) / 2, "flat maximum", ORANGE)]
fig, axes = plt.subplots(1, 3, figsize=(11, 3.3), sharey=True)
for ax, (f, name, col) in zip(axes, cases):
    for N, a in [(2, 0.35), (10, 0.65), (50, 1.0)]:
        ax.plot(x, np.exp(N * (f - f.max())), color=col, alpha=a)
    ax.set_title(name, fontsize=13); ax.set_xlabel(r"$x$")
axes[0].set_ylabel(r"$e^{N[f(x) - f_{\max}]}$")
axes[0].text(-2.05, 0.82, "$N = 2$, 10, 50\nlight to dark", color=TEAL, fontsize=11)
plt.tight_layout(); plt.show()
```

Fig. The integrand $e^{Nf}$ for $N = 2$, 10 and 50 (light to dark) in three cases: a single quadratic maximum, two maxima of equal height, and a maximum with zero curvature.

- **Two maxima of equal height** contribute equally, and the system is found in either. This is the coexistence of two phases ([Lecture 2.3](../2_thermo/03_Potentials.md)). A difference in height of order $1/N$ is enough to select one.
- **A flat maximum**, $f'' = 0$, narrows only as $N^{-1/4}$ and not as $N^{-1/2}$. Fluctuations are anomalously large. This is a critical point ([Module 4](../4_ising/00_phase_transitions.md)).
- **A maximum at the edge** of the range, with a nonzero slope, gives $e^{Nf(a)}/N|f'(a)|$ in place of the Gaussian result.
- **A small $N$**: for a single molecule the peak is broad, the ensembles differ, and fluctuations are the observable.

::::{tip} **Going further: the first correction**
:class: dropdown

Keeping the cubic and quartic terms of the expansion of $f$ around the maximum, and writing $g_n = -f^{(n)}(x^*)$, gives

$$
\int e^{Nf(x)}dx \approx e^{Nf(x^*)}\sqrt{\frac{2\pi}{Ng_2}}\left[1 + \frac{1}{N}\left(\frac{5g_3^2}{24g_2^3} - \frac{g_4}{8g_2^2}\right) + \dots\right]
$$

For Stirling's integral $f = \ln y - y$, so $g_2 = 1$, $g_3 = -2$ and $g_4 = 6$. The bracket is $1 + \tfrac{1}{N}\left(\tfrac{20}{24} - \tfrac{6}{8}\right) = 1 + \tfrac{1}{12N}$, the red line of the figure. The cubic term measures the skewness of the peak and the quartic term its excess weight in the tails. Both are cumulants, and both are down by a factor $1/N$, which is the statement of the central limit theorem.
::::

::::{tip} **Going further: saddle points, and $\Omega(E)$ from $Z(\beta)$**
:class: dropdown

The step from $\Omega$ to $Z$ can be inverted. The inverse Laplace transform is an integral along a line parallel to the imaginary axis of the complex $\beta$ plane:

$$
\Omega(E) = \frac{1}{2\pi i}\int_{c - i\infty}^{c + i\infty}Z(\beta)\,e^{\beta E}\,d\beta = \frac{1}{2\pi i}\int e^{\ln Z(\beta) + \beta E}\,d\beta
$$

The exponent is extensive, so the integral is dominated by the point $\beta^*$ where its derivative vanishes, $-\partial\ln Z/\partial\beta = E$: the temperature at which the mean energy is $E$. Along the real axis the exponent has a **minimum** at $\beta^*$, because $\ln Z$ is convex. Along the imaginary direction it has a maximum. The point is a saddle, and the path of integration crosses it in the direction in which it is a maximum. The Gaussian integral across the saddle gives

$$
\Omega(E) \approx \frac{e^{\ln Z(\beta^*) + \beta^*E}}{\sqrt{2\pi\,\sigma_E^2}}
\qquad\Longrightarrow\qquad
\frac{S(E)}{k_B} = \min_\beta\,\big[\,\beta E + \ln Z(\beta)\,\big]
$$

The entropy is the Legendre transform of $\ln Z$, as $\ln Z$ was the Legendre transform of the entropy. The square root holds the variance of the energy, $\partial^2\ln Z/\partial\beta^2 = \sigma_E^2 = k_BT^2C_V$: the density of microstates at $E$ is the weight $Ze^{\beta E}$ of the canonical ensemble divided by the width of its energy distribution. This is how Darwin and Fowler derived statistical mechanics, and it is why the canonical route, which is far easier, gives the microcanonical answers.
::::

### Where it is used

| lecture | what Laplace's method does there |
|:--|:--|
| [1.1 Probability](../1_stats/Probabilities_Counting.md) | Stirling's formula and its $\sqrt{2\pi N}$ |
| [1.3 Limit theorems](../1_stats/RandomWalk.md) | the rate function as the exponent that survives |
| [3.1 Counting to Boltzmann](../3_ensembles/nve.md) | $\Omega$, $Z$ and $F$, and the Gaussian distribution of the energy |
| [3.2 Using the partition function](../3_ensembles/nvt.md) | the entropy of a well: a basin replaced by its harmonic approximation |
| [Summary of ensembles](../3_ensembles/ensemble_overview.md) | every change of ensemble |
| [6.4 Reaction rates](../6_kinetics/04_rates.md) | the integrals over the well and over the barrier top |
| [Theoretical Biophysics 2.1 Bayesian inference](https://dpotoyan.github.io/TheoBiophys/bayes-maxent/) | the Laplace approximation of a posterior and its error bars |

### Summary

:::{list-table}
:header-rows: 1
:widths: 22 38 40

* - idea
  - key equation
  - what it says
* - Laplace's method
  - $\int e^{Nf}dx \approx e^{Nf(x^*)}\sqrt{2\pi/N|f''(x^*)|}$
  - a sharp peak is a Gaussian
* - largest term
  - $\frac{1}{N}\ln\int e^{Nf}dx \to \max f$
  - maximize in place of integrating
* - Laplace to Legendre
  - $F = \min_E\,[E - TS(E)]$
  - a change of ensemble is a Legendre transform
* - failures
  - equal maxima, $f'' = 0$
  - coexistence and critical points
:::

### Problems

All four problems come with worked solutions.

#### Problem 1: A dipole in a field

A dipole $\mu$ in a field $\mathcal{E}$ has the energy $-\mu\mathcal{E}\cos\theta$. With $x = \beta\mu\mathcal{E}$ and $u = \cos\theta$ its orientational partition function is $z = \tfrac{1}{2}\int_{-1}^{1}e^{xu}du$. (a) Find $z$ exactly. (b) For large $x$ the maximum of the exponent is at the edge $u = 1$, with a nonzero slope. Apply the edge formula of the text and compare. (c) Find the mean $\langle\cos\theta\rangle$ for large $x$.

:::{admonition} **Solution**
:class: dropdown solution

(a) $z = \sinh x/x$.

(b) The edge formula gives $\tfrac{1}{2}e^{x}/x$, which is $\sinh x/x$ without the term $e^{-x}$. At $x = 5$ the two differ by $e^{-10}$, less than one part in $10^4$.

(c) $\langle\cos\theta\rangle = \partial\ln z/\partial x \approx 1 - 1/x$. The dipole points along the field, short of perfect alignment by $k_BT/\mu\mathcal{E}$. The exact result is the Langevin function $\coth x - 1/x$.
:::

#### Problem 2: A rotor in a plane

The partition function of a rotor in a plane, in the same field, is $z = \dfrac{1}{2\pi}\int_{-\pi}^{\pi}e^{x\cos\theta}d\theta$. (a) Apply Laplace's method for large $x$. (b) The exact answer is the Bessel function $I_0(x)$, with $I_0(10) = 2815.7$. How good is the estimate?

:::{admonition} **Solution**
:class: dropdown solution

(a) The exponent $x\cos\theta$ has its maximum at $\theta = 0$, inside the range, with second derivative $-x$. So $z \approx \dfrac{1}{2\pi}\,e^{x}\sqrt{2\pi/x} = e^{x}/\sqrt{2\pi x}$.

(b) $e^{10}/\sqrt{20\pi} = 22026/7.927 = 2778.7$, low by 1.3%. The first correction, $1 + 1/8x$, brings it to 2813.4.
:::

#### Problem 3: Two peaks and a small field

Let $f(x) = -(x^2 - 1)^2 + hx$. (a) For $h = 0$ find $\int e^{Nf}dx$ by Laplace's method. (b) For a small $h$ the two maxima stay near $x = \pm 1$ and their heights become $\pm h$. Find the ratio of the weights of the two peaks. (c) How small must $h$ be for both peaks to matter when $N = 10^{20}$?

:::{admonition} **Solution**
:class: dropdown solution

(a) $f'' = -12x^2 + 4 = -8$ at $x = \pm 1$, and $f = 0$ there. Each peak gives $\sqrt{2\pi/8N}$, so the integral is $2\sqrt{\pi/4N} = \sqrt{\pi/N}$.

(b) The weights are $e^{Nh}$ and $e^{-Nh}$ times the same width, so their ratio is $e^{2Nh}$.

(c) Both matter only if $2Nh$ is of order one, $h \sim 10^{-20}$. For any larger field one peak holds all the weight. A macroscopic system switches from one phase to the other over a range of the field that is too narrow to resolve: a first order transition is sharp because $N$ is large.
:::

#### Problem 4: The largest term for two-state molecules

$N$ molecules each have a ground state and an excited state of energy $\varepsilon$. With $n$ excited the multiplicity is $\binom{N}{n}$ and the energy is $n\varepsilon$. (a) Write the exponent of the term $\binom{N}{n}e^{-\beta n\varepsilon}$ with Stirling's formula, in terms of the fraction $f = n/N$. (b) Find the fraction that maximizes it. (c) Show that the largest term reproduces the exact $Z = (1 + e^{-\beta\varepsilon})^N$.

:::{admonition} **Solution**
:class: dropdown solution

(a) $\ln\left[\binom{N}{n}e^{-\beta n\varepsilon}\right] \approx N\,[-f\ln f - (1 - f)\ln(1 - f) - \beta\varepsilon f]$.

(b) The derivative with respect to $f$ is $\ln[(1 - f)/f] - \beta\varepsilon = 0$, so $f^* = 1/(1 + e^{\beta\varepsilon})$, the Boltzmann population.

(c) With $1 - f^* = 1/(1 + e^{-\beta\varepsilon})$ and $\ln[(1 - f^*)/f^*] = \beta\varepsilon$, the exponent at the maximum is $N[-\ln(1 - f^*) + f^*\ln((1 - f^*)/f^*) - \beta\varepsilon f^*] = -N\ln(1 - f^*) = N\ln(1 + e^{-\beta\varepsilon})$. This is $\ln Z$ exactly: the largest term carries the whole free energy.
:::
