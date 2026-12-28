---
kernelspec:
  name: python3
  display_name: Python 3
---

# A3. The delta function and Fourier transforms

[Slides for this page](https://dpotoyan.github.io/Statmech4ChemBio/slides/appendix/a3_delta_fourier.html)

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

- The **delta function** $\delta(x - a)$ is an infinitely narrow peak of unit area at $x = a$. Under an integral it picks out the value of a function there.
- It is the way to write a **constraint**: the density of a quantity $y = g(x)$ is the integral of $p(x)\,\delta(y - g(x))$.
- The **Fourier transform** writes a function as a sum of waves. The delta function is the sum of all waves with equal weight.
- **A derivative becomes a multiplication**, and a **convolution becomes a product**. This is why sums of independent variables and linear equations such as the diffusion equation are solved in Fourier space.
- **Narrow in $x$ means wide in $k$.** A Gaussian transforms into a Gaussian of the inverse width.
:::

### A peak of unit area

A density that is concentrated at one point, such as the charge of a point particle or the probability of a variable whose value is certain, is not a function in the usual sense. It is the limit of a sequence of peaks that narrow while their area stays one.

:::{important} **The delta function**

$$
\int_{-\infty}^{\infty}f(x)\,\delta(x - a)\,dx = f(a),
\qquad\qquad
\delta(x) = \lim_{\sigma\to 0}\frac{1}{\sqrt{2\pi\sigma^2}}\,e^{-x^2/2\sigma^2}
$$

- $\delta(x - a)$ is zero for $x \ne a$ and has unit area. It has the units of $1/x$.
- **Sifting**: under an integral it returns the value of $f$ at $a$.
- It is the derivative of the step function, $d\theta(x)/dx = \delta(x)$.
- In three dimensions $\delta(\mathbf{r}) = \delta(x)\,\delta(y)\,\delta(z)$, with units of 1/volume.
:::

```{code-cell} python
:tags: [hide-input]
# fig: a3_delta
x = np.linspace(-3, 3, 1200); k = np.linspace(-12, 12, 1200)
fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6))
for s, col in [(1.0, TEAL), (0.4, ORANGE), (0.15, CARDINAL)]:
    axes[0].plot(x, np.exp(-x**2 / (2 * s**2)) / np.sqrt(2 * np.pi * s**2), color=col)
    axes[1].plot(k, np.exp(-s**2 * k**2 / 2), color=col)
axes[0].text(1.25, 0.33, r"$\sigma = 1$", color=TEAL, fontsize=12)
axes[0].text(0.60, 0.80, r"0.4", color=ORANGE, fontsize=12)
axes[0].text(0.28, 2.1, r"0.15", color=CARDINAL, fontsize=12)
axes[0].set_xlabel(r"$x$"); axes[0].set_ylabel(r"$p(x)$")
axes[1].text(-1.7, 0.08, r"$\sigma = 1$", color=TEAL, fontsize=12)
axes[1].text(3.6, 0.42, r"0.4", color=ORANGE, fontsize=12)
axes[1].text(7.2, 0.72, r"0.15", color=CARDINAL, fontsize=12)
axes[1].set_xlabel(r"$k$"); axes[1].set_ylabel(r"$\tilde{p}(k)$"); axes[1].set_ylim(0, 1.08)
plt.tight_layout(); plt.show()
```

Fig. Left: Gaussians of unit area and decreasing width. Right: their Fourier transforms.

- **The peaks tend to a delta function.** The area stays one while the height grows as $1/\sigma$.
- **The transforms flatten.** In the limit the transform is one for every $k$: the delta function contains all wavelengths equally.

Three rules cover most uses.

:::{important} **Rules for the delta function**

$$
\begin{gathered}
\delta(ax) = \frac{\delta(x)}{|a|},
\qquad
\delta\big(g(x)\big) = \sum_i\frac{\delta(x - x_i)}{|g'(x_i)|} \\[12pt]
\int f(x)\,\delta'(x - a)\,dx = -f'(a)
\end{gathered}
$$

- $x_i$: the roots of $g$, where $g(x_i) = 0$. Each root contributes, weighted by the inverse slope.
- The first two rules are changes of variable. The third is an integration by parts.
:::

### The delta function as a constraint

A sum or an integral over all states that keeps only those with a given value of some quantity is an integral with a delta function. This is how a distribution is carried from one variable to another, and how microstates of a given energy are counted.

:::{important} **Density of a function of a random variable**

$$
\begin{gathered}
p_Y(y) = \int p_X(x)\,\delta\big(y - g(x)\big)\,dx \\[12pt]
\Omega(E) = \int\delta\big(E - H(\mathbf{p}, \mathbf{x})\big)\,\frac{d^{3N}p\,d^{3N}x}{N!\,h^{3N}}
\end{gathered}
$$

- Top: the density of $y = g(x)$. With the second rule it becomes $p_X(x)/|g'(x)|$ summed over the roots, the change of variables of [Lecture 1.2](../1_stats/Random_Variables.md).
- Bottom: the **density of states**, the number of microstates per unit energy at $E$. It is the microcanonical count of [Lecture 3.1](../3_ensembles/nve.md) for a classical system.
- For a sum, $y = x_1 + x_2$, the constraint gives the **convolution** $p_Y(y) = \int p_1(x)\,p_2(y - x)\,dx$.
:::

:::{note} **Example: the energy in one velocity component**

A velocity component has the Gaussian density $g(v) = \sqrt{m/2\pi k_BT}\,e^{-mv^2/2k_BT}$. Find the density of its kinetic energy $\varepsilon = \tfrac{1}{2}mv^2$.

**Solution.** The roots of $\varepsilon - \tfrac{1}{2}mv^2$ are $v = \pm\sqrt{2\varepsilon/m}$, and the slope there has the magnitude $m|v| = \sqrt{2m\varepsilon}$. Both roots give the same contribution:

$$
p(\varepsilon) = \int g(v)\,\delta\big(\varepsilon - \tfrac{1}{2}mv^2\big)\,dv = \frac{2\,g\big(\sqrt{2\varepsilon/m}\big)}{\sqrt{2m\varepsilon}} = \frac{1}{\sqrt{\pi k_BT\,\varepsilon}}\;e^{-\varepsilon/k_BT}
$$

The factor $1/\sqrt{\varepsilon}$ is a density of states: slow velocities are spread over a small range of energy. The mean is $\tfrac{1}{2}k_BT$.
:::

### Fourier transforms

A Fourier transform resolves a function into waves $e^{-ikx}$ of all wavelengths $2\pi/k$. This course uses the convention of the characteristic function of [Lecture 1.3](../1_stats/RandomWalk.md).

:::{important} **Fourier transform and the delta function**

$$
\begin{gathered}
\tilde{f}(k) = \int_{-\infty}^{\infty}f(x)\,e^{ikx}\,dx,
\qquad
f(x) = \int_{-\infty}^{\infty}\frac{dk}{2\pi}\,\tilde{f}(k)\,e^{-ikx} \\[12pt]
\delta(x) = \int_{-\infty}^{\infty}\frac{dk}{2\pi}\,e^{-ikx}
\end{gathered}
$$

- $\tilde{f}(k)$: the amplitude of the wave with wavevector $k$. For a probability density it is the characteristic function $\langle e^{ikx}\rangle$, and $\tilde{f}(0) = 1$.
- The last equation is the inverse transform for $f = \delta$, whose transform is 1: **all waves with equal weight add up to a point.**
- Other texts place the $2\pi$ and the sign of $i$ differently. Only the pair as a whole has a meaning.
:::

The transform is useful because of what it does to four operations.

| in $x$ | in $k$ | used for |
|:--|:--|:--|
| derivative $df/dx$ | multiplication, $-ik\,\tilde{f}(k)$ | differential equations become algebra |
| convolution $\int f(x')\,g(x - x')\,dx'$ | product $\tilde{f}(k)\,\tilde{g}(k)$ | sums of independent variables |
| shift $f(x - a)$ | phase $e^{ika}\tilde{f}(k)$ | the mean of a distribution |
| Gaussian of width $\sigma$ | Gaussian of width $1/\sigma$ | narrow in $x$, wide in $k$ |

:::{note} **Example: the diffusion equation**

Solve $\partial p/\partial t = D\,\partial^2p/\partial x^2$ for a particle released at the origin, $p(x, 0) = \delta(x)$.

**Solution.** Two derivatives in $x$ become $(-ik)^2 = -k^2$, so every wave obeys its own ordinary equation, $\partial\tilde{p}/\partial t = -Dk^2\tilde{p}$. The transform of the initial condition is $\tilde{p}(k, 0) = 1$:

$$
\tilde{p}(k, t) = e^{-Dk^2t}
\quad\Longrightarrow\quad
p(x, t) = \int\frac{dk}{2\pi}\,e^{-ikx - Dk^2t} = \frac{e^{-x^2/4Dt}}{\sqrt{4\pi Dt}}
$$

The last step is the Gaussian integral with a linear term of [A1](a1_gaussian.md). Short waves decay fastest, at the rate $Dk^2$.
:::

### Convolutions and sums of independent variables

The density of a sum of independent variables is the convolution of their densities. In Fourier space it is a product, and the logarithm of a product is a sum. That one line is the reason cumulants add and the reason for the central limit theorem.

```{code-cell} python
:tags: [hide-input]
# fig: a3_convolve
dx = 0.002
xs = np.arange(-0.5, 0.5 + dx / 2, dx)
p1 = np.ones_like(xs); p1 /= p1.sum() * dx
fig, ax = plt.subplots(figsize=(6.6, 3.7))
p = p1.copy(); n = 1
for target, col in [(1, TEAL), (2, ORANGE), (4, CARDINAL)]:
    while n < target:
        p = np.convolve(p, p1) * dx; n += 1
    grid = (np.arange(len(p)) - (len(p) - 1) / 2) * dx
    ax.plot(grid, p, color=col)
s2 = 4 / 12
g = np.linspace(-2, 2, 400)
ax.plot(g, np.exp(-g**2 / (2 * s2)) / np.sqrt(2 * np.pi * s2), color=GRAY, lw=1.3, ls="--")
ax.text(0.56, 0.93, r"$N = 1$", color=TEAL, fontsize=12)
ax.text(0.62, 0.52, r"2", color=ORANGE, fontsize=12)
ax.text(1.05, 0.22, r"4", color=CARDINAL, fontsize=12)
ax.set_xlabel(r"sum of $N$ variables"); ax.set_ylabel("density"); ax.set_xlim(-2, 2); ax.set_ylim(0, 1.1)
plt.show()
```

Fig. The density of the sum of $N$ variables, each uniform between $-\tfrac{1}{2}$ and $\tfrac{1}{2}$, found by repeated convolution. Gray dashes: the Gaussian with the variance of the sum of four.

- **One convolution turns a box into a triangle**, and three turn it into a curve that is close to a Gaussian.
- **In Fourier space each convolution is a multiplication** by the same function, $\tilde{p}(k) = \sin(k/2)/(k/2)$. Its $N$th power is sharply peaked at $k = 0$, and only the curvature there, the variance, survives.

:::{note} **Example: a reaction with two hidden steps**

An enzyme completes a cycle in two steps, each with an exponential waiting time of rate $k$. Find the density of the total time.

**Solution.** The constraint $t = t_1 + t_2$ gives the convolution

$$
p(t) = \int_0^t k\,e^{-kt_1}\;k\,e^{-k(t - t_1)}\,dt_1 = k^2\,t\,e^{-kt}
$$

A single step has its most probable waiting time at zero. Two steps give a density that starts from zero and peaks at $1/k$. A rise at short times in a measured distribution of dwell times shows that a hidden step exists.
:::

### Counting with integers, and noise in time

Two more places where the delta function appears.

- **Integer constraints.** For integers the constraint is the Kronecker delta, $\delta_{n,m} = \int_0^{2\pi}\frac{d\theta}{2\pi}\,e^{i(n - m)\theta}$. A sum over occupation numbers at fixed total $N$ is hard because of the constraint. Lifting it with a factor $e^{\beta\mu N}$ and summing over all $N$ is the step to the grand canonical ensemble of [Lecture 3.4](../3_ensembles/npt.md).
- **White noise.** The random force of the Langevin equation ([Lecture 6.1](../6_kinetics/01_langevin_fp.md)) has $\langle R(t)R(t')\rangle = 2m\gamma k_BT\,\delta(t - t')$: no memory from one instant to the next. Its Fourier transform is flat, with equal power at every frequency, which is why it is called white.

::::{tip} **Going further: why the waves add up to a delta function**
:class: dropdown

The integral $\int\frac{dk}{2\pi}e^{-ikx}$ does not converge as it stands. Give the short waves a slightly smaller weight, $e^{-\epsilon k^2}$, and let $\epsilon$ go to zero at the end. The integral is then the Gaussian integral with a linear term, with $a = \epsilon$ and $b = -ix$:

$$
\int_{-\infty}^{\infty}\frac{dk}{2\pi}\,e^{-ikx - \epsilon k^2} = \frac{1}{2\pi}\sqrt{\frac{\pi}{\epsilon}}\,e^{-x^2/4\epsilon} = \frac{1}{\sqrt{4\pi\epsilon}}\,e^{-x^2/4\epsilon}
$$

This is a Gaussian of unit area and variance $2\epsilon$. As $\epsilon \to 0$ it is the delta function of the first box. At any $x \ne 0$ the waves cancel one another, and at $x = 0$ they all add.

The inversion formula follows. Put the definition of $\tilde{f}$ into the integral over $k$ and exchange the order:

$$
\begin{aligned}
\int\frac{dk}{2\pi}\,e^{-ikx}\int f(x')\,e^{ikx'}dx' &= \int f(x')\left[\int\frac{dk}{2\pi}\,e^{-ik(x - x')}\right]dx' \\[12pt]
&= \int f(x')\,\delta(x - x')\,dx' = f(x)
\end{aligned}
$$
::::

::::{tip} **Going further: the density of a fluid is a sum of delta functions**
:class: dropdown

The microscopic number density of $N$ particles at positions $\mathbf{r}_i$ is

$$
\hat{\rho}(\mathbf{r}) = \sum_{i=1}^{N}\delta(\mathbf{r} - \mathbf{r}_i)
$$

Its integral over any region counts the particles inside. Its average is the density $\rho$, and the average of the product $\hat{\rho}(\mathbf{r})\hat{\rho}(\mathbf{r}')$ defines the pair distribution $g(r)$ of [Lecture 5.2](../5_fluids/02_liquids.md). Its Fourier transform is a sum of waves, one from each particle,

$$
\tilde{\rho}(\mathbf{k}) = \sum_{i=1}^{N}e^{i\mathbf{k}\cdot\mathbf{r}_i}
$$

and a scattering experiment measures $\langle|\tilde{\rho}(\mathbf{k})|^2\rangle/N$, the structure factor. A crystal, with its particles on a lattice, gives sharp peaks. A liquid gives broad ones at $k \approx 2\pi/d$, with $d$ the distance between neighbors.

For a quantity that depends only on the distance from a point, the delta function in three dimensions reduces to $\delta(r - r_0)/4\pi r_0^2$: a shell of unit weight.
::::

### Where it is used

| lecture | what it does there |
|:--|:--|
| [1.2 Random variables](../1_stats/Random_Variables.md) | change of variables in a density |
| [1.3 Limit theorems](../1_stats/RandomWalk.md) | characteristic functions, the random walk by Fourier transform |
| [3.1 Counting](../3_ensembles/nve.md), [3.6 Quantum statistics](../3_ensembles/quantum_stat.md) | densities of states |
| [5.2 Liquid structure](../5_fluids/02_liquids.md) | $g(r)$ and the structure factor |
| [5.4 Molecular dynamics](../5_fluids/04_MD.md), [6.1 Langevin](../6_kinetics/01_langevin_fp.md) | the white noise of a thermostat and of the Langevin equation |
| [6.2 Linear response](../6_kinetics/02_linear_response.md) | spectra as Fourier transforms of correlation functions |
| [6.3 Reaction rates](../6_kinetics/03_rates.md) | the flux through a dividing surface, $\langle\delta(x - x^\ddagger)\,\dot{x}\,\theta(\dot{x})\rangle$ |

### Summary

:::{list-table}
:header-rows: 1
:widths: 22 38 40

* - idea
  - key equation
  - what it says
* - delta function
  - $\int f(x)\,\delta(x - a)\,dx = f(a)$
  - a peak of unit area picks out one value
* - rules
  - $\delta(g(x)) = \sum_i\delta(x - x_i)/|g'(x_i)|$
  - each root counts, weighted by the inverse slope
* - constraint
  - $p_Y(y) = \int p_X(x)\,\delta(y - g(x))\,dx$
  - keep only the states with the given value
* - Fourier transform
  - $\delta(x) = \int\frac{dk}{2\pi}e^{-ikx}$
  - all waves with equal weight add up to a point
* - convolution
  - $\widetilde{f * g} = \tilde{f}\,\tilde{g}$
  - sums of independent variables multiply in $k$
:::

### Problems

All four problems come with worked solutions.

#### Problem 1: Four integrals

Evaluate (a) $\int(x^2 + 1)\,\delta(x - 2)\,dx$, (b) $\int e^{-x}\,\delta(3x - 6)\,dx$, (c) $\int_0^\infty x^2\,\delta(x^2 - 4)\,dx$, (d) $\int e^{2x}\,\delta'(x)\,dx$.

:::{admonition} **Solution**
:class: dropdown solution

(a) $2^2 + 1 = 5$.

(b) $\delta(3x - 6) = \delta(x - 2)/3$, so the integral is $e^{-2}/3 = 0.045$.

(c) Only the root $x = 2$ lies in the range. The slope of $x^2 - 4$ there is 4, so the integral is $2^2/4 = 1$.

(d) $-\dfrac{d}{dx}e^{2x}$ at $x = 0$, which is $-2$.
:::

#### Problem 2: Dwell times with $n$ steps

(a) Find the characteristic function of an exponential waiting time, $p(t) = ke^{-kt}$. (b) Write the characteristic function of the total time of $n$ such steps in a row. (c) Find the mean and the variance of the total time from the cumulants, and the ratio $\sigma^2/\langle t\rangle^2$. (d) A molecular motor has dwell times with $\sigma^2/\langle t\rangle^2 = 0.26$. How many steps of equal rate does a cycle have at least?

:::{admonition} **Solution**
:class: dropdown solution

(a) $G(\omega) = \int_0^\infty ke^{-kt}e^{i\omega t}dt = \dfrac{k}{k - i\omega}$.

(b) The times are independent and add, so the characteristic functions multiply: $G_n(\omega) = [k/(k - i\omega)]^n$.

(c) $\ln G_n = -n\ln(1 - i\omega/k) = n\left[i\omega/k - \tfrac{1}{2}(i\omega/k)^2 + \dots\right]$. The cumulants are the coefficients of $(i\omega)^m/m!$: $\langle t\rangle = n/k$ and $\sigma^2 = n/k^2$. The ratio is $1/n$.

(d) $1/n = 0.26$ gives $n \approx 4$. Steps of unequal rates give a larger ratio for the same number, so four is the smallest number of steps that fits.
:::

#### Problem 3: A decay and its spectrum

A correlation function decays as $C(t) = e^{-|t|/\tau}$. (a) Find its Fourier transform $\hat{C}(\omega) = \int C(t)\,e^{i\omega t}dt$. (b) Find the width of the spectrum at half its height. (c) A dipole in water loses its orientation in $\tau = 8$ ps. At what frequency does its spectrum fall to half?

:::{admonition} **Solution**
:class: dropdown solution

(a) The two halves of the integral give $\dfrac{1}{1/\tau - i\omega} + \dfrac{1}{1/\tau + i\omega} = \dfrac{2\tau}{1 + \omega^2\tau^2}$, a Lorentzian.

(b) It falls to half its height at $\omega = \pm 1/\tau$. A fast decay gives a broad line.

(c) $\omega = 1/\tau = 1.25\times 10^{11}$ s$^{-1}$, a frequency $\omega/2\pi = 20$ GHz, in the microwave range. This is the region in which water absorbs strongly.
:::

#### Problem 4: A ripple that fades

A concentration profile is a constant plus a ripple, $c(x, 0) = c_0 + c_1\cos qx$. (a) Show that the ripple keeps its shape and decays as $e^{-Dq^2t}$. (b) How long does a ripple with a wavelength of 1 $\mu$m take to decay to $1/e$ if $D = 10\ \mu$m$^2$/s? (c) How does the time change when the wavelength is doubled?

:::{admonition} **Solution**
:class: dropdown solution

(a) Try $c = c_0 + a(t)\cos qx$ in the diffusion equation: $\dot{a}\cos qx = -Dq^2a\cos qx$, so $a(t) = c_1e^{-Dq^2t}$. A cosine is a pair of Fourier waves, and each wave decays on its own.

(b) $q = 2\pi/(1\ \mu\text{m}) = 6.28\ \mu$m$^{-1}$, so $Dq^2 = 395$ s$^{-1}$ and the time is 2.5 ms.

(c) The time goes as the square of the wavelength: four times longer, 10 ms. This is the scaling $t \sim L^2/D$ of diffusion, read off from one Fourier mode.
:::
