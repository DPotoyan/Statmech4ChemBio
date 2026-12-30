---
kernelspec:
  name: python3
  display_name: Python 3
---

# A1. Gaussian integrals and Stirling's formula

[Slides for this page](https://dpotoyan.github.io/Statmech4ChemBio/slides/appendix_a/a1_gaussian.html)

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

- The **Gaussian integral** is $\int_{-\infty}^{\infty}e^{-ax^2}dx = \sqrt{\pi/a}$. Almost every integral of this course is this one in disguise.
- **Moments** follow by differentiating with respect to $a$. No new integral has to be done.
- **Completing the square** handles a linear term in the exponent, $\int e^{-ax^2 + bx}dx = \sqrt{\pi/a}\,e^{b^2/4a}$. It gives the generating function and the Fourier transform of a Gaussian.
- In **several variables** the number $a$ becomes a matrix $\mathbf{A}$: the integral is $(2\pi)^{n/2}/\sqrt{\det\mathbf{A}}$ and the covariances are the elements of $\mathbf{A}^{-1}$.
- The **Gamma function** extends the factorial, $\Gamma(n + 1) = n!$, and **Stirling's formula** $\ln N! \approx N\ln N - N$ turns counting into calculus.
:::

### The one integral

The Boltzmann factor of any energy that is quadratic in a coordinate or a momentum is a Gaussian. Kinetic energies, harmonic bonds, small fluctuations around any equilibrium and the limit of every sum of many independent terms lead here.

:::{important} **The Gaussian integral**

$$
\int_{-\infty}^{\infty}e^{-ax^2}\,dx = \sqrt{\frac{\pi}{a}}, \qquad a > 0
$$

- $a$: the stiffness. A large $a$ gives a narrow peak and a small area.
- **Normalized form**: $p(x) = \dfrac{1}{\sqrt{2\pi\sigma^2}}\,e^{-(x - \mu)^2/2\sigma^2}$, with mean $\mu$ and variance $\sigma^2 = 1/2a$.
- **Half range**: the integrand is even, so $\int_0^\infty e^{-ax^2}dx = \tfrac{1}{2}\sqrt{\pi/a}$.
:::

The proof squares the integral and changes to polar coordinates. It is done step by step in [Lecture 1.2](../1_stats/Random_Variables.md), in the box "where the $\sqrt{\pi}$ comes from".

```{code-cell} python
:tags: [hide-input]
# fig: a1_gauss
x = np.linspace(-4, 4, 600)
fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6))
ax = axes[0]
for a, col in [(0.5, TEAL), (2.0, CARDINAL)]:
    ax.plot(x, np.exp(-a * x**2), color=col)
    ax.fill_between(x, np.exp(-a * x**2), color=col, alpha=0.15)
ax.text(1.75, 0.42, r"$a = 0.5$" "\n" r"area 2.51", color=TEAL, fontsize=12)
ax.text(-3.9, 0.80, r"$a = 2$" "\n" r"area 1.25", color=CARDINAL, fontsize=12)
ax.set_xlabel(r"$x$"); ax.set_ylabel(r"$e^{-ax^2}$"); ax.set_ylim(0, 1.08)
ax = axes[1]
for n, col in [(0, TEAL), (2, ORANGE), (4, PURPLE)]:
    y = x**n * np.exp(-x**2 / 2)
    ax.plot(x, y / y.max(), color=col)
ax.text(-0.42, 1.03, r"$n = 0$", color=TEAL, fontsize=12)
ax.text(1.55, 1.03, r"$n = 2$", color=ORANGE, fontsize=12)
ax.text(2.75, 0.80, r"$n = 4$", color=PURPLE, fontsize=12)
ax.set_xlabel(r"$x/\sigma$"); ax.set_ylabel(r"$x^n e^{-x^2/2\sigma^2}$, scaled"); ax.set_ylim(0, 1.15)
plt.tight_layout(); plt.show()
```

Fig. Left: the function $e^{-ax^2}$ for two values of $a$, with its area $\sqrt{\pi/a}$. Right: the integrands of the moments of a Gaussian, each scaled to a peak of one.

- **Four times the stiffness, half the area.** The width goes as $1/\sqrt{a}$.
- **Higher moments come from farther out.** The integrand of $\langle x^4\rangle$ peaks at $2\sigma$, where the Gaussian itself has fallen to 14% of its peak. High moments are set by rare values.

### Moments by differentiation

Every derivative of the integral with respect to $a$ brings down a factor $-x^2$. So the moments are derivatives of $\sqrt{\pi/a}$, which is the trick of [Lecture 1.2](../1_stats/Random_Variables.md) once more.

:::{important} **Moments of a Gaussian**

$$
\begin{gathered}
\int_{-\infty}^{\infty}x^2e^{-ax^2}dx = -\frac{d}{da}\sqrt{\frac{\pi}{a}} = \frac{1}{2a}\sqrt{\frac{\pi}{a}} \\[12pt]
\langle x^2\rangle = \sigma^2, \quad \langle x^4\rangle = 3\sigma^4, \quad \langle x^{2n}\rangle = (2n - 1)!!\,\sigma^{2n}
\end{gathered}
$$

- $(2n - 1)!! = 1\cdot 3\cdot 5\cdots(2n - 1)$: the number of ways to group $2n$ objects in pairs.
- **Odd moments vanish** for a Gaussian centered at zero, by symmetry.
- **All cumulants beyond the second are zero.** The mean and the variance say everything about a Gaussian.
:::

For speeds and energies the integrals run from zero. With $I_n = \int_0^\infty x^ne^{-ax^2}dx$, the same differentiation gives the recursion $I_{n+2} = \dfrac{n + 1}{2a}\,I_n$, which builds the whole table from its first two entries.

| $n$ | 0 | 1 | 2 | 3 | 4 | 5 |
|:--|:--|:--|:--|:--|:--|:--|
| $I_n$ | $\dfrac{1}{2}\sqrt{\dfrac{\pi}{a}}$ | $\dfrac{1}{2a}$ | $\dfrac{1}{4}\sqrt{\dfrac{\pi}{a^3}}$ | $\dfrac{1}{2a^2}$ | $\dfrac{3}{8}\sqrt{\dfrac{\pi}{a^5}}$ | $\dfrac{1}{a^3}$ |

:::{note} **Example: the mean speed of a molecule**

The Maxwell-Boltzmann distribution of [Lecture 3.3](../3_ensembles/gases.md) is $f(v) = 4\pi v^2(a/\pi)^{3/2}e^{-av^2}$ with $a = m/2k_BT$. Find the mean speed, and its value for N$_2$ at 298 K.

**Solution.** The mean needs $I_3$ of the table:

$$
\langle v\rangle = 4\pi\left(\frac{a}{\pi}\right)^{3/2}\frac{1}{2a^2} = \frac{2}{\sqrt{\pi a}} = \sqrt{\frac{8k_BT}{\pi m}}
$$

Per mole, $\sqrt{8RT/\pi M} = \sqrt{8(8.314)(298)/\pi(0.0280)} = 475$ m/s.
:::

### Completing the square

A linear term in the exponent shifts the peak and leaves the shape alone. Write $-ax^2 + bx = -a(x - b/2a)^2 + b^2/4a$ and shift the variable of integration.

:::{important} **Gaussian with a linear term**

$$
\int_{-\infty}^{\infty}e^{-ax^2 + bx}\,dx = \sqrt{\frac{\pi}{a}}\;e^{b^2/4a}
$$

- **Generating function** of a Gaussian variable: $M(k) = \langle e^{kx}\rangle = e^{\mu k + \sigma^2k^2/2}$.
- **Characteristic function**, with $b = ik$: $G(k) = \langle e^{ikx}\rangle = e^{i\mu k - \sigma^2k^2/2}$. The Fourier transform of a Gaussian is a Gaussian ([A3](a3_delta_fourier.md)).
- **Read backwards**, the formula writes the exponential of a square as an integral over the exponential of a linear term. Theories of interacting spins and polymers use it to replace an interaction by a fluctuating field (the Hubbard-Stratonovich transformation).
:::

:::{note} **Example: the average of an exponential**

The work done in pulling a molecule apart is Gaussian with mean $\langle W\rangle$ and variance $\sigma_W^2$. The free energy change follows from the average $e^{-\beta\Delta F} = \langle e^{-\beta W}\rangle$ of [Lecture 6.6](../6_kinetics/06_fluctuation_theorems.md). Find $\Delta F$.

**Solution.** The average is the generating function at $k = -\beta$:

$$
\langle e^{-\beta W}\rangle = e^{-\beta\langle W\rangle + \beta^2\sigma_W^2/2}
\qquad\Longrightarrow\qquad
\Delta F = \langle W\rangle - \frac{\sigma_W^2}{2k_BT}
$$

The free energy change lies below the mean work, by an amount set by the fluctuations. The average of an exponential is not the exponential of the average: it is dominated by the values $W \approx \langle W\rangle - \beta\sigma_W^2$, far in the tail.
:::

### Several variables

Small fluctuations of many coupled coordinates have an energy that is a quadratic form, $\tfrac{1}{2}\sum_{ij}A_{ij}x_ix_j$. Rotating to the axes in which $\mathbf{A}$ is diagonal turns the integral into a product of one-dimensional Gaussian integrals, one for each eigenvalue.

:::{important} **The multivariate Gaussian integral**

$$
\int e^{-\frac{1}{2}\mathbf{x}^{\mathsf T}\mathbf{A}\,\mathbf{x} + \mathbf{b}^{\mathsf T}\mathbf{x}}\,d^nx = \frac{(2\pi)^{n/2}}{\sqrt{\det\mathbf{A}}}\;e^{\frac{1}{2}\mathbf{b}^{\mathsf T}\mathbf{A}^{-1}\mathbf{b}},
\qquad
\langle x_ix_j\rangle = \big(\mathbf{A}^{-1}\big)_{ij}
$$

- $\mathbf{A}$: a symmetric matrix with positive eigenvalues. $\det\mathbf{A}$ is their product.
- **The covariance matrix is the inverse of the stiffness matrix.** A soft direction fluctuates widely.
- **Higher moments are sums over pairings**: $\langle x_ix_jx_kx_l\rangle = \langle x_ix_j\rangle\langle x_kx_l\rangle + \langle x_ix_k\rangle\langle x_jx_l\rangle + \langle x_ix_l\rangle\langle x_jx_k\rangle$.
:::

:::{note} **Example: two coupled coordinates**

Two coordinates have the energy $\beta U = \tfrac{1}{2}a(x_1^2 + x_2^2) - c\,x_1x_2$ with $0 < c < a$. Find their variances and their correlation coefficient.

**Solution.** The matrix and its inverse are

$$
\mathbf{A} = \begin{pmatrix} a & -c \\ -c & a\end{pmatrix}, \qquad \mathbf{A}^{-1} = \frac{1}{a^2 - c^2}\begin{pmatrix} a & c \\ c & a\end{pmatrix}
$$

So $\langle x_1^2\rangle = \langle x_2^2\rangle = a/(a^2 - c^2)$ and $\langle x_1x_2\rangle = c/(a^2 - c^2)$. The correlation coefficient is $c/a$. As $c$ approaches $a$ the direction $x_1 = x_2$ becomes soft and both variances diverge.
:::

::::{tip} **Going further: the volume of a sphere in $n$ dimensions**
:class: dropdown

The Gaussian integral also measures spheres. Compute $\int e^{-r^2}d^nx$ in two ways. In Cartesian coordinates it is a product of $n$ Gaussian integrals, $\pi^{n/2}$. In spherical coordinates the integrand depends only on $r$, and a shell of radius $r$ has the area $S_nr^{n-1}$:

$$
\pi^{n/2} = S_n\int_0^\infty r^{n-1}e^{-r^2}dr = \tfrac{1}{2}\,S_n\,\Gamma(n/2)
$$

The area of the unit sphere is $S_n = 2\pi^{n/2}/\Gamma(n/2)$ and the volume of a ball of radius $R$ is

$$
V_n(R) = \frac{\pi^{n/2}}{\Gamma(n/2 + 1)}\,R^n
$$

For $n = 2$ and 3 this returns $\pi R^2$ and $\tfrac{4}{3}\pi R^3$. The states of $N$ atoms with an energy below $E$ fill a ball of radius $\sqrt{2mE}$ in the $3N$ momenta, which is how the microcanonical entropy of the ideal gas is counted directly.
::::

### The Gamma function and Stirling's formula

Counting produces factorials, and factorials of $10^{23}$ need an approximation. The bridge from counting to calculus is an integral.

:::{important} **Gamma function and Stirling's formula**

$$
\begin{gathered}
\Gamma(n + 1) = \int_0^\infty x^ne^{-x}\,dx = n! \\[12pt]
\ln N! \approx N\ln N - N + \tfrac{1}{2}\ln(2\pi N)
\end{gathered}
$$

- $\Gamma(x + 1) = x\,\Gamma(x)$ for any $x > 0$, and $\Gamma(\tfrac{1}{2}) = \sqrt{\pi}$. Half-integer values are Gaussian integrals.
- $N\ln N - N$: the part that grows with $N$. It is all that an entropy per particle needs.
- $\tfrac{1}{2}\ln(2\pi N)$: the Gaussian correction, from the width of the peak of $x^Ne^{-x}$. See [A2](a2_laplace.md).
:::

```{code-cell} python
:tags: [hide-input]
# fig: a1_stirling
from scipy.special import gammaln
N = np.arange(2, 1001)
exact = gammaln(N + 1)
s1 = N * np.log(N) - N
s2 = s1 + 0.5 * np.log(2 * np.pi * N)
fig, ax = plt.subplots(figsize=(6.4, 3.8))
ax.loglog(N, (exact - s1) / exact, color=TEAL)
ax.loglog(N, (exact - s2) / exact, color=CARDINAL)
ax.text(30, 1.1e-1, r"$N\ln N - N$", color=TEAL, fontsize=12)
ax.text(2.2, 1.2e-6, r"with $\frac{1}{2}\ln(2\pi N)$", color=CARDINAL, fontsize=12)
ax.set_xlabel(r"$N$"); ax.set_ylabel(r"relative error of $\ln N!$")
plt.show()
```

Fig. The relative error of the two forms of Stirling's formula for $\ln N!$.

- **The short form is good enough for thermodynamics.** Its error is 1% at $N = 100$ and falls as $\ln N/N$.
- **The Gaussian correction is needed for probabilities.** With it the error is below $10^{-3}$ already at $N = 10$. It gives the $1/\sqrt{N}$ prefactors of the binomial and the Gaussian.

### Where it is used

| lecture | what the Gaussian integral does there |
|:--|:--|
| [1.2 Random variables](../1_stats/Random_Variables.md) | normalization and moments of the Gaussian distribution |
| [1.3 Random walks](../1_stats/RandomWalk.md) | the central limit theorem and the spreading Gaussian of diffusion |
| [3.3 Gases and molecules](../3_ensembles/gases.md) | momentum integrals, the thermal wavelength, equipartition, Maxwell-Boltzmann |
| [3.1 Counting](../3_ensembles/nve.md), [1.1 Probability](../1_stats/Probabilities_Counting.md), [4.4 Mean field](../4_ising/03_MF.md), [4.5 Polymers](../4_ising/04_polymers.md) | Stirling's formula for multiplicities and entropies |
| [5.6 Free energy calculations](../5_fluids/06_free_energy.md), [6.6 Fluctuation theorems](../6_kinetics/06_fluctuation_theorems.md) | averages of exponentials of Gaussian variables |

### Summary

:::{list-table}
:header-rows: 1
:widths: 22 38 40

* - idea
  - key equation
  - what it says
* - Gaussian integral
  - $\int e^{-ax^2}dx = \sqrt{\pi/a}$
  - the area falls as the stiffness rises
* - moments
  - $\langle x^{2n}\rangle = (2n - 1)!!\,\sigma^{2n}$
  - differentiate with respect to $a$
* - linear term
  - $\int e^{-ax^2 + bx}dx = \sqrt{\pi/a}\,e^{b^2/4a}$
  - complete the square
* - several variables
  - $\langle x_ix_j\rangle = (\mathbf{A}^{-1})_{ij}$
  - covariance is the inverse stiffness
* - Stirling
  - $\ln N! \approx N\ln N - N$
  - factorials become smooth functions
:::

### Problems

All four problems come with worked solutions.

#### Problem 1: The fourth moment

(a) Differentiate $\sqrt{\pi/a}$ twice with respect to $a$ to find $\int x^4e^{-ax^2}dx$. (b) Show that $\langle x^4\rangle = 3\sigma^4$ for a Gaussian with mean zero. (c) A distribution with $\langle x^4\rangle > 3\sigma^4$ is said to have heavy tails. Why is the fourth moment a test for tails?

:::{admonition} **Solution**
:class: dropdown solution

(a) $\dfrac{d^2}{da^2}\sqrt{\pi}\,a^{-1/2} = \tfrac{3}{4}\sqrt{\pi}\,a^{-5/2}$, and two derivatives bring down $x^4$, so $\int x^4e^{-ax^2}dx = \tfrac{3}{4}\sqrt{\pi/a^5}$.

(b) Divide by the normalization $\sqrt{\pi/a}$: $\langle x^4\rangle = 3/4a^2$. With $a = 1/2\sigma^2$ this is $3\sigma^4$.

(c) The integrand $x^4p(x)$ peaks at $2\sigma$ for a Gaussian, as in the figure. The fourth moment weighs the region beyond $2\sigma$, so any excess of probability there raises it above the Gaussian value.
:::

#### Problem 2: The kinetic energy of a molecule

Use the table of half-range integrals to find $\langle v^2\rangle$ for the Maxwell-Boltzmann distribution, and from it the mean kinetic energy.

:::{admonition} **Solution**
:class: dropdown solution

$\langle v^2\rangle = 4\pi(a/\pi)^{3/2}I_4 = 4\pi(a/\pi)^{3/2}\,\tfrac{3}{8}\sqrt{\pi}\,a^{-5/2} = 3/2a$. With $a = m/2k_BT$ this is $3k_BT/m$, so $\tfrac{1}{2}m\langle v^2\rangle = \tfrac{3}{2}k_BT$: equipartition, $\tfrac{1}{2}k_BT$ for each of the three components.
:::

#### Problem 3: Which trajectories set the free energy?

In a pulling experiment the work is Gaussian with $\langle W\rangle = 12\,k_BT$ and $\sigma_W = 3\,k_BT$. (a) Find $\Delta F$. (b) What fraction of the trajectories has $W < \Delta F$? (c) Around which value of $W$ do the trajectories lie that dominate $\langle e^{-\beta W}\rangle$, and how rare are trajectories with less work than that?

:::{admonition} **Solution**
:class: dropdown solution

(a) $\Delta F = \langle W\rangle - \sigma_W^2/2k_BT = 12 - 4.5 = 7.5\,k_BT$.

(b) $\Delta F$ lies $1.5\,\sigma_W$ below the mean. The area of a Gaussian below $-1.5\sigma$ is 6.7%. These trajectories seem to violate the second law, $W < \Delta F$, and they must exist for the average to work out.

(c) The product $e^{-\beta W}p(W)$ is a Gaussian centered at $\langle W\rangle - \beta\sigma_W^2 = 3\,k_BT$, which is $3\sigma_W$ below the mean. Only 0.13% of the trajectories have less work. An estimate of $\Delta F$ from a few hundred pulls rests on a handful of them.
:::

#### Problem 4: Stirling at work

(a) Estimate the largest binomial coefficient, $\binom{N}{N/2}$, with Stirling's formula including the Gaussian correction. (b) Compare with the exact value $1.0089\times 10^{29}$ for $N = 100$. (c) What fraction of all $2^N$ sequences of 100 coin flips has exactly 50 heads?

:::{admonition} **Solution**
:class: dropdown solution

(a) $\ln\binom{N}{N/2} = \ln N! - 2\ln(N/2)!$. The terms $N\ln N - N$ leave $N\ln 2$, and the corrections leave $\tfrac{1}{2}\ln(2\pi N) - \ln(\pi N) = \tfrac{1}{2}\ln(2/\pi N)$. So $\binom{N}{N/2} \approx 2^N\sqrt{2/\pi N}$.

(b) $2^{100} = 1.2677\times 10^{30}$ and $\sqrt{2/100\pi} = 0.0798$, giving $1.0115\times 10^{29}$: high by 0.25%.

(c) $\sqrt{2/\pi N} = 8.0\%$. The most probable outcome is itself unlikely, and its probability falls as $1/\sqrt{N}$, the width of the peak.
:::
