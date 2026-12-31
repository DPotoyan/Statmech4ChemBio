---
kernelspec:
  name: python3
  display_name: Python 3
---

# A5. Legendre transforms and Lagrange multipliers

[Slides for this page](https://dpotoyan.github.io/Statmech4ChemBio/slides/appendix_a/a5_legendre.html)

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

- A **Legendre transform** describes a curve by its slopes: it trades the variable $x$ for the slope $p = df/dx$, and loses no information.
- In its general form, $g(p) = \max_x\,[px - f(x)]$, it works for any function. The result is always convex, and transforming twice returns the **convex envelope** of the original.
- The **thermodynamic potentials** are Legendre transforms of the energy: $F = E - TS$ trades the entropy for the temperature.
- A **Lagrange multiplier** turns a maximization with a constraint into one without. The multiplier is the **sensitivity** of the maximum to the constraint.
- The two tools are one. Maximizing the entropy at fixed mean energy has the multiplier $\beta$, and the entropy and $\ln Z$ are a Legendre pair.
:::

### A curve described by its slopes

Thermodynamics constantly wants to change which variable is in control: the temperature in place of the entropy, the pressure in place of the volume. Simply substituting $x(p)$ into $f(x)$ will not do. The function $f(x(p))$ no longer says where on the $x$ axis the curve sits, so the curve cannot be rebuilt from it. The Legendre transform keeps that information by recording, for each slope, the intercept of the tangent line.

:::{important} **The Legendre transform**

$$
\begin{gathered}
g(p) = p\,x - f(x), \qquad p = \frac{df}{dx} \\[12pt]
dg = x\,dp, \qquad x = \frac{dg}{dp}, \qquad f''(x)\,g''(p) = 1
\end{gathered}
$$

- $f$: a convex function, so that each slope $p$ occurs at one point $x$.
- $-g(p)$: the intercept of the tangent line of slope $p$ with the vertical axis.
- **Symmetric**: $f(x) + g(p) = xp$. Transforming $g$ returns $f$.
- **The curvatures are inverse to each other.** A stiff direction of $f$ is a soft direction of $g$.
:::

```{code-cell} python
:tags: [hide-input]
# fig: a5_legendre
f = lambda x: 0.5 * x**2 + 0.25 * x**4
fp = lambda x: x + x**3
x = np.linspace(-1.6, 1.6, 400)
fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9))
ax = axes[0]
x0 = 1.0; p0 = fp(x0); icpt = f(x0) - p0 * x0
ax.plot(x, f(x), color=TEAL)
ax.plot(x, f(x0) + p0 * (x - x0), color=CARDINAL, lw=1.6)
ax.plot([x0], [f(x0)], "o", color="black", ms=6)
ax.plot([0], [icpt], "o", color=CARDINAL, ms=6)
ax.annotate("", xy=(0, icpt), xytext=(0, 0), arrowprops=dict(arrowstyle="<->", color=CARDINAL, lw=1.3))
ax.text(-0.07, icpt / 2, r"$-g(p)$", color=CARDINAL, fontsize=13, va="center", ha="right")
ax.text(1.08, f(x0) - 0.18, r"slope $p$", color=CARDINAL, fontsize=12)
ax.text(-1.22, 2.2, r"$f(x)$", color=TEAL, fontsize=13)
ax.axhline(0, color=GRAY, lw=0.8); ax.axvline(0, color=GRAY, lw=0.8)
ax.set_xlabel(r"$x$"); ax.set_ylim(-1.7, 2.6)
ax = axes[1]
for xi in np.linspace(-1.35, 1.35, 13):
    ax.plot(x, f(xi) + fp(xi) * (x - xi), color=GRAY, lw=0.9)
ax.plot(x, f(x), color=TEAL)
ax.set_xlabel(r"$x$"); ax.set_ylim(-1.7, 2.6)
plt.tight_layout(); plt.show()
```

Fig. Left: a convex function (teal) and its tangent of slope $p$ (red). The tangent meets the vertical axis at $-g(p)$. Right: the same curve with thirteen of its tangent lines (gray).

- **A slope and an intercept fix a line**, and $g(p)$ is the list of intercepts, one for each slope.
- **The curve is the envelope of its tangents.** Knowing every tangent line is knowing the curve, which is why nothing is lost.

:::{note} **Example: a spring**

Find the Legendre transform of $f(x) = \tfrac{1}{2}kx^2$.

**Solution.** The slope is $p = kx$, so $x = p/k$ and

$$
g(p) = p\,\frac{p}{k} - \frac{1}{2}k\left(\frac{p}{k}\right)^2 = \frac{p^2}{2k}
$$

The energy as a function of the extension has the stiffness $k$. As a function of the force it has the compliance $1/k$. In thermodynamics the same statement connects response functions: $(\partial^2E/\partial S^2)_V = T/C_V$ and $(\partial^2F/\partial T^2)_V = -C_V/T$.
:::

### When the function is not convex

A function with a dent has the same slope at several points, and $p = df/dx$ cannot be inverted. The definition by a maximum covers this case too.

:::{important} **The Legendre transform as a maximum**

$$
g(p) = \max_x\,\big[\,p\,x - f(x)\,\big]
$$

- For a smooth convex $f$ the maximum is where $p = f'(x)$: the definition of the first box.
- $g$ is **always convex**, whatever $f$ is.
- Transforming twice gives the **convex envelope** of $f$: the dent is bridged by a straight line, the common tangent.
- **A straight segment of $f$ is a kink of $g$**, and the other way around.
:::

```{code-cell} python
:tags: [hide-input]
# fig: a5_hull
x = np.linspace(-1.7, 1.7, 1201)
f = (x**2 - 1)**2
ps = np.linspace(-6, 6, 1201)
g = np.array([np.max(p * x - f) for p in ps])
ff = np.array([np.max(ps * xi - g) for xi in x])
fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.7))
ax = axes[0]
ax.plot(x, f, color=TEAL)
ax.plot(x, ff, color=CARDINAL, lw=1.8, ls="--")
ax.text(-0.42, 1.12, r"$f(x)$", color=TEAL, fontsize=13)
ax.text(-0.62, 0.12, "transformed twice", color=CARDINAL, fontsize=12)
ax.set_xlabel(r"$x$"); ax.set_ylim(-0.3, 3.2)
ax = axes[1]
ax.plot(ps, g, color=ORANGE)
ax.text(-1.6, 3.6, r"$g(p)$", color=ORANGE, fontsize=13)
ax.annotate("kink", xy=(0, 0.15), xytext=(0, 2.3), fontsize=12, ha="center",
            arrowprops=dict(arrowstyle="->", color="black", lw=1.0))
ax.set_xlabel(r"$p$"); ax.set_ylim(-0.3, 6)
plt.tight_layout(); plt.show()
```

Fig. Left: a function with two minima (teal) and the result of transforming it twice (red dashes). Right: its Legendre transform.

- **The second transform bridges the dent** with the common tangent of the two minima. Between them the system does better as a mixture of the two.
- **The kink of $g$ at $p = 0$** is the jump of $x$ from one minimum to the other: a first order transition. This is the common tangent construction of [Lecture 2.3](../2_thermo/03_Potentials.md).

:::{note} **Example: from the entropy of mixing to a two-state partition function**

Find the Legendre transform of $f(x) = x\ln x + (1 - x)\ln(1 - x)$ for $0 < x < 1$.

**Solution.** The maximum of $px - f(x)$ is where $p = \ln[x/(1 - x)]$, so $x = e^p/(1 + e^p)$. At that point $p - \ln x = -\ln(1 - x)$, and

$$
g(p) = x\,(p - \ln x) - (1 - x)\ln(1 - x) = -\ln(1 - x) = \ln\big(1 + e^{p}\big)
$$

The transform of the mixing entropy is the logarithm of the partition function of a two-state unit with the weights 1 and $e^p$. Its derivative, $x = e^p/(1 + e^p)$, is the Langmuir isotherm and the Fermi function ([Lecture 3.4](../3_ensembles/npt.md)).
:::

### The thermodynamic potentials

Thermodynamics writes the transform with the opposite sign and as a minimum: the energy $E(S, V, N)$ is convex in the entropy, and

$$
F(T, V, N) = \min_S\,\big[\,E(S, V, N) - TS\,\big], \qquad T = \left(\frac{\partial E}{\partial S}\right)_{V,N}
$$

Each potential trades one or more extensive variables for the conjugate intensive ones ([Lecture 2.2](../2_thermo/02_FreeEnergies.md)).

| potential | definition | natural variables | differential |
|:--|:--|:--|:--|
| energy | $E$ | $S, V, N$ | $dE = T\,dS - p\,dV + \mu\,dN$ |
| Helmholtz free energy | $F = E - TS$ | $T, V, N$ | $dF = -S\,dT - p\,dV + \mu\,dN$ |
| enthalpy | $H = E + pV$ | $S, p, N$ | $dH = T\,dS + V\,dp + \mu\,dN$ |
| Gibbs free energy | $G = E - TS + pV$ | $T, p, N$ | $dG = -S\,dT + V\,dp + \mu\,dN$ |
| grand potential | $\Psi = E - TS - \mu N$ | $T, V, \mu$ | $d\Psi = -S\,dT - p\,dV - N\,d\mu$ |

In statistical mechanics the same transform appears with the entropy as the starting point. The partition function is a sum over energies that is dominated by its largest term ([A2](a2_laplace.md)):

$$
\ln Z(\beta) = \max_E\,\left[\frac{S(E)}{k_B} - \beta E\right]
$$

So $\ln Z$ is the Legendre transform of the entropy, and every change of ensemble is one more transform.

### Lagrange multipliers

The other way to bring in a new variable is through a constraint. To maximize $f(\mathbf{x})$ among the points that satisfy $g(\mathbf{x}) = c$, move along the constraint until $f$ stops changing. At that point the contour of $f$ touches the constraint, and the two gradients are parallel.

:::{important} **Lagrange multipliers**

$$
\text{maximize } f(\mathbf{x}) \text{ with } g(\mathbf{x}) = c:
\qquad
\nabla f = \lambda\,\nabla g,
\qquad
\lambda = \frac{df_{\max}}{dc}
$$

- In practice: set the derivatives of $f(\mathbf{x}) - \lambda\,[g(\mathbf{x}) - c]$ to zero, with no constraint, and fix $\lambda$ at the end from $g = c$.
- $\lambda$: the **multiplier**. It measures how much the maximum would rise if the constraint were relaxed by one unit.
- One multiplier for each constraint.
:::

```{code-cell} python
:tags: [hide-input]
# fig: a5_lagrange
from scipy.optimize import brentq
p1, p3 = np.meshgrid(np.linspace(1e-4, 1, 500), np.linspace(1e-4, 1, 500))
p2 = 1 - p1 - p3
S = np.where(p2 > 0, -(p1 * np.log(p1) + np.where(p2 > 0, p2, 1) * np.log(np.where(p2 > 0, p2, 1)) + p3 * np.log(p3)), np.nan)
Emean = 0.6
xb = brentq(lambda x: (x + 2 * x**2) / (1 + x + x**2) - Emean, 1e-6, 1)
Zb = 1 + xb + xb**2; pb = np.array([1, xb, xb**2]) / Zb
Sb = -np.sum(pb * np.log(pb))
fig, ax = plt.subplots(figsize=(5.6, 4.6))
ax.contour(p1, p3, S, levels=[0.3, 0.5, 0.7, 0.9, 1.05], colors=GRAY, linewidths=1.0)
ax.contour(p1, p3, S, levels=[Sb], colors=TEAL, linewidths=2.2)
t = np.linspace(0.4, 0.7, 50)
ax.plot(t, t - (1 - Emean), color=CARDINAL)
ax.plot([pb[0]], [pb[2]], "o", color="black", ms=7, zorder=5)
ax.plot([0, 1, 0, 0], [0, 0, 1, 0], color="black", lw=0.9)
ax.text(0.72, 0.305, r"$\langle E\rangle = 0.6\,\varepsilon$", color=CARDINAL, fontsize=12)
ax.text(0.275, 0.195, r"$S = $" + f"{Sb:.2f}", color=TEAL, fontsize=12,
        bbox=dict(fc="white", ec="none", pad=1.5))
ax.text(1 / 3 + 0.02, 1 / 3 + 0.02, r"$S = \ln 3$", fontsize=11, bbox=dict(fc="white", ec="none", pad=1.0))
ax.plot([1 / 3], [1 / 3], "+", color="black", ms=9)
ax.set_xlabel(r"$p_1$"); ax.set_ylabel(r"$p_3$"); ax.set_xlim(0, 1.02); ax.set_ylim(0, 0.72)
ax.set_aspect("equal")
plt.show()
```

Fig. A system with three levels of energy 0, $\varepsilon$ and $2\varepsilon$. Every point inside the triangle is a distribution, with $p_2 = 1 - p_1 - p_3$. Gray: contours of the entropy, which is largest at the uniform distribution (cross). Red: the distributions with mean energy $0.6\,\varepsilon$. Black dot: the one of largest entropy.

- **At the maximum the contour touches the constraint.** Moving along the red line in either direction lowers the entropy.
- **The point is the Boltzmann distribution**, $p = (0.55, 0.29, 0.15)$, with populations in a constant ratio. The multiplier is $\beta\varepsilon = 0.64$.

:::{note} **Example: the largest rectangle**

Find the rectangle of largest area for a given perimeter $L$, and the meaning of the multiplier.

**Solution.** Maximize $xy - \lambda\,[2(x + y) - L]$. The derivatives give $y = 2\lambda$ and $x = 2\lambda$: a square, and the constraint gives $x = y = L/4$ and $\lambda = L/8$. The largest area is $A_{\max} = L^2/16$, and indeed $dA_{\max}/dL = L/8 = \lambda$: the multiplier is the area gained for each unit of perimeter added.
:::

### One tool, not two

Maximize the entropy $-\sum_ip_i\ln p_i$ over distributions with a fixed mean energy $\langle E\rangle$. The multiplier of the energy constraint is called $\beta$, and the result is the Boltzmann distribution ([Lecture 1.4](../1_stats/Entropy.md), [Lecture 3.1](../3_ensembles/nve.md)).

:::{important} **The multiplier is the conjugate variable**

$$
p_i = \frac{e^{-\beta E_i}}{Z},
\qquad
\frac{S_{\max}}{k_B} = \ln Z + \beta\langle E\rangle,
\qquad
\beta = \frac{1}{k_B}\frac{\partial S_{\max}}{\partial\langle E\rangle} = \frac{1}{k_BT}
$$

- The middle equation is a Legendre transform: the entropy, a function of the energy, and $\ln Z$, a function of $\beta$, add up to the product $\beta\langle E\rangle$.
- The last equation is the rule $\lambda = df_{\max}/dc$. It is the thermodynamic definition of the temperature.
- **A constraint on an extensive quantity brings in its conjugate intensive variable as a multiplier**: energy and $1/T$, particle number and $-\mu/T$, volume and $p/T$.
:::

This is the pattern of every ensemble. Fixing a quantity exactly, or fixing its average with a multiplier, differ by a Legendre transform, and for a large system they give the same thermodynamics ([Summary of ensembles](../3_ensembles/ensemble_overview.md)).

::::{tip} **Going further: why the multiplier is the derivative of the maximum**
:class: dropdown

Let $\mathbf{x}^*(c)$ be the maximizing point for the constraint value $c$, and $f_{\max}(c) = f(\mathbf{x}^*(c))$. By the chain rule and the condition $\nabla f = \lambda\nabla g$,

$$
\frac{df_{\max}}{dc} = \nabla f\cdot\frac{d\mathbf{x}^*}{dc} = \lambda\,\nabla g\cdot\frac{d\mathbf{x}^*}{dc} = \lambda\,\frac{d}{dc}\,g\big(\mathbf{x}^*(c)\big) = \lambda
$$

because $g(\mathbf{x}^*(c)) = c$ for every $c$. In economics $\lambda$ is called a shadow price: what one more unit of the constrained resource is worth. In thermodynamics $1/T$ is the entropy that one more unit of energy buys.
::::

::::{tip} **Going further: the Hamiltonian is a Legendre transform**
:class: dropdown

Mechanics makes the same change of variable. The Lagrangian $L(q, \dot{q}) = \tfrac{1}{2}m\dot{q}^2 - U(q)$ is a function of the velocity. Its slope with respect to the velocity is the momentum, $p = \partial L/\partial\dot{q} = m\dot{q}$, and the Legendre transform in that variable is the Hamiltonian:

$$
H(q, p) = p\,\dot{q} - L = \frac{p^2}{2m} + U(q)
$$

The pair of relations $\dot{q} = \partial H/\partial p$ and $p = \partial L/\partial\dot{q}$ is the pair $x = dg/dp$ and $p = df/dx$ of the first box. Statistical mechanics is built on $H$ and not on $L$ because volume in the space of $q$ and $p$ is conserved by the motion, which makes "equal weight for equal phase space volume" a consistent rule ([Lecture 3.3](../3_ensembles/gases.md)).
::::

### Where it is used

| lecture | what it does there |
|:--|:--|
| [1.3 Limit theorems](../1_stats/RandomWalk.md) | the rate function as the Legendre transform of $\ln M(k)$ |
| [1.4 Entropy](../1_stats/Entropy.md) | maximum entropy with Lagrange multipliers |
| [2.2 Thermodynamic potentials](../2_thermo/02_FreeEnergies.md) | $F$, $H$, $G$ and $\Psi$ from $E$ |
| [2.3 Using the potentials](../2_thermo/03_Potentials.md) | convexity, stability and the common tangent |
| [3.1 Counting to Boltzmann](../3_ensembles/nve.md) | from $\Omega$ to $Z$ to $F$ |
| [3.4 Open systems](../3_ensembles/npt.md) | a second multiplier, the chemical potential |
| [3.5 Binding](../3_ensembles/binding.md) | the binding polynomial and the rate function of the saturation |
| [4.1 The Ising model](../4_ising/00_phase_transitions.md), [4.4 Mean field](../4_ising/03_MF.md), [4.5 Polymers](../4_ising/04_polymers.md) | the free energy at fixed field, and the loss of convexity at the spinodal |
| [Theoretical Biophysics 2.1 Bayesian inference](https://dpotoyan.github.io/TheoBiophys/bayes-maxent/) | maximum entropy models of data |

### Summary

:::{list-table}
:header-rows: 1
:widths: 22 38 40

* - idea
  - key equation
  - what it says
* - Legendre transform
  - $g(p) = px - f(x)$, $p = df/dx$
  - a curve described by its tangents
* - general form
  - $g(p) = \max_x\,[px - f(x)]$
  - always convex; twice gives the convex envelope
* - potentials
  - $F = \min_S\,[E - TS]$
  - trade an extensive variable for its conjugate
* - Lagrange multiplier
  - $\nabla f = \lambda\nabla g$, $\lambda = df_{\max}/dc$
  - the price of a constraint
* - the two together
  - $S/k_B = \ln Z + \beta\langle E\rangle$
  - the multiplier is the conjugate variable
:::

### Problems

All four problems come with worked solutions.

#### Problem 1: The transform of an exponential

(a) Find the Legendre transform of $f(x) = e^x$. (b) Transform the result back. (c) The logarithm of the generating function of a Poisson variable with mean $\lambda$ is $\ln M(k) = \lambda(e^k - 1)$. Find its Legendre transform, the rate function of [A6](a6_large_deviations.md).

:::{admonition} **Solution**
:class: dropdown solution

(a) $p = e^x$, so $x = \ln p$ and $g(p) = p\ln p - p$, for $p > 0$.

(b) The slope of $g$ is $\ln p = x$, so $p = e^x$ and $xp - g = xe^x - xe^x + e^x = e^x$.

(c) Maximize $ka - \lambda(e^k - 1)$ over $k$: $a = \lambda e^k$, so $k = \ln(a/\lambda)$ and $I(a) = a\ln(a/\lambda) - a + \lambda$. It is zero at $a = \lambda$ and positive elsewhere.
:::

#### Problem 2: Convex in the entropy, concave in the temperature

(a) Show that $(\partial^2E/\partial S^2)_V = T/C_V$. (b) Show that $(\partial^2F/\partial T^2)_V = -C_V/T$. (c) What does the product of the two say, and what does the sign of each say about stability?

:::{admonition} **Solution**
:class: dropdown solution

(a) $(\partial E/\partial S)_V = T$, so the second derivative is $(\partial T/\partial S)_V = T/C_V$, since $C_V = T(\partial S/\partial T)_V$.

(b) $(\partial F/\partial T)_V = -S$, so the second derivative is $-(\partial S/\partial T)_V = -C_V/T$.

(c) The product is $-1$: the curvatures of a function and of its Legendre transform are inverse to each other, with the minus sign of the thermodynamic convention. A stable system has $C_V > 0$, so $E$ is convex in $S$ and $F$ is concave in $T$. A potential is convex in its extensive variables and concave in its intensive ones.
:::

#### Problem 3: Three levels

A system has three levels with energies 0, $\varepsilon$ and $2\varepsilon$. (a) Maximize the entropy at fixed mean energy with multipliers and show that the populations are in a constant ratio $x = e^{-\beta\varepsilon}$. (b) Find $x$, the populations and $\beta\varepsilon$ for $\langle E\rangle = 0.6\,\varepsilon$. (c) What are the distribution and the multiplier at $\langle E\rangle = \varepsilon$? What happens beyond?

:::{admonition} **Solution**
:class: dropdown solution

(a) Setting the derivative of $-\sum p_i\ln p_i - \alpha(\sum p_i - 1) - \beta(\sum p_iE_i - \langle E\rangle)$ with respect to $p_i$ to zero gives $p_i \propto e^{-\beta E_i}$: populations $1 : x : x^2$.

(b) $\langle E\rangle/\varepsilon = (x + 2x^2)/(1 + x + x^2) = 0.6$ gives $1.4x^2 + 0.4x - 0.6 = 0$ and $x = 0.527$. The populations are 0.554, 0.292 and 0.154, and $\beta\varepsilon = -\ln x = 0.64$.

(c) At $\langle E\rangle = \varepsilon$, $x = 1$: the uniform distribution, $\beta = 0$, an infinite temperature. The entropy has its largest value, $\ln 3$, and the constraint costs nothing. For $\langle E\rangle > \varepsilon$ the upper levels are more populated, $x > 1$ and $\beta < 0$: a negative temperature, possible only because the energy is bounded above.
:::

#### Problem 4: Chemical equilibrium as a constrained minimum

A dimerization $2\,\mathrm{A} \rightleftharpoons \mathrm{A_2}$ takes place at constant $T$ and $p$. (a) Which quantity is conserved? (b) Minimize $G(n_\mathrm{A}, n_{\mathrm{A_2}})$ under that constraint and find the condition of equilibrium. (c) What is the multiplier?

:::{admonition} **Solution**
:class: dropdown solution

(a) The total number of monomer units, $n_\mathrm{A} + 2n_{\mathrm{A_2}} = n$.

(b) The derivatives of $G - \lambda(n_\mathrm{A} + 2n_{\mathrm{A_2}} - n)$ give $\mu_\mathrm{A} = \lambda$ and $\mu_{\mathrm{A_2}} = 2\lambda$. So $\mu_{\mathrm{A_2}} = 2\mu_\mathrm{A}$, the usual condition $\sum_i\nu_i\mu_i = 0$.

(c) $\lambda = dG_{\min}/dn$: the chemical potential of a monomer unit, whichever form it is in. At equilibrium a unit has the same chemical potential as a free monomer and as half of a dimer.
:::
