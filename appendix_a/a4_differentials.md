---
kernelspec:
  name: python3
  display_name: Python 3
---

# A4. Partial derivatives and differentials

[Slides for this page](https://dpotoyan.github.io/Statmech4ChemBio/slides/appendix_a/a4_differentials.html)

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

- In thermodynamics the same quantity is a function of different sets of variables, so a partial derivative must say **what is held fixed**: $(\partial E/\partial V)_T$ and $(\partial E/\partial V)_S$ are different things.
- A differential $M\,dx + N\,dy$ is **exact** when $(\partial M/\partial y)_x = (\partial N/\partial x)_y$. Its integral then depends only on the end points, and it is the change of a **state function**.
- Heat and work are **inexact**: they depend on the path. Dividing the reversible heat by $T$ makes it exact. That is the entropy.
- Four rules move a partial derivative around: **inversion**, the **cyclic rule**, the **chain rule** and the **change of the fixed variable**. With the **Maxwell relations** they reduce any derivative to measured quantities.
- An **extensive** function is the sum of its variables times its derivatives. This is Euler's theorem, and it gives $E = TS - pV + \mu N$.
:::

### The total differential

A state function of two variables, $f(x, y)$, changes by

$$
df = \left(\frac{\partial f}{\partial x}\right)_y dx + \left(\frac{\partial f}{\partial y}\right)_x dy
$$

when both variables change a little. Each coefficient is a slope of the surface $f(x, y)$ along one axis with the other variable held fixed. In mathematics the subscript is not written, because $f$ is one function of one set of variables. In thermodynamics it is essential. The energy can be given as $E(S, V)$ or as $E(T, V)$, and

$$
\left(\frac{\partial E}{\partial V}\right)_S = -p
\qquad\text{but}\qquad
\left(\frac{\partial E}{\partial V}\right)_T = T\left(\frac{\partial p}{\partial T}\right)_V - p
$$

The first is the work of a slow insulated compression. The second is what a thermostat sees, and it vanishes for an ideal gas.

### Exact and inexact differentials

Not every expression of the form $M\,dx + N\,dy$ is the differential of a function. If it is, then $M = \partial f/\partial x$ and $N = \partial f/\partial y$, and the two mixed second derivatives of $f$ must agree.

:::{important} **The test for an exact differential**

$$
M\,dx + N\,dy = df \quad\Longleftrightarrow\quad \left(\frac{\partial M}{\partial y}\right)_x = \left(\frac{\partial N}{\partial x}\right)_y
$$

- **Exact**: the integral from A to B is $f(B) - f(A)$ along every path, and the integral around a closed loop is zero. $E$, $S$, $V$, $F$ and $G$ are state functions, and $dE$, $dS$, $dV$ are exact.
- **Inexact**: the integral depends on the path. Heat and work are of this kind, written $\delta Q$ and $\delta W$. Only their sum, $dE = \delta Q + \delta W$, is exact.
- **Integrating factor**: a function that turns an inexact differential into an exact one when it multiplies it. For the reversible heat it is $1/T$: $dS = \delta Q_{rev}/T$.
:::

:::{note} **Example: is the reversible heat a state function?**

For an ideal gas with constant heat capacity, $\delta Q_{rev} = dE + p\,dV = C_V\,dT + \dfrac{Nk_BT}{V}\,dV$. Test it, and then test $\delta Q_{rev}/T$.

**Solution.** With $M = C_V$ and $N = Nk_BT/V$:

$$
\left(\frac{\partial C_V}{\partial V}\right)_T = 0
\qquad\ne\qquad
\left(\frac{\partial}{\partial T}\frac{Nk_BT}{V}\right)_V = \frac{Nk_B}{V}
$$

The heat is not exact. Dividing by $T$ gives $M = C_V/T$ and $N = Nk_B/V$, and both cross derivatives are zero. So $\delta Q_{rev}/T$ is the differential of a function, $S = C_V\ln T + Nk_B\ln V + \text{constant}$.
:::

The figure shows what the test means for a process. One mole of a monatomic ideal gas is taken from 10 L to 20 L, both at 300 K, in two ways.

```{code-cell} python
:tags: [hide-input]
# fig: a4_paths
R = 8.314; T1 = 300.0; V1, V2 = 10.0, 20.0                     # litres
p = lambda V, T: R * T / (V * 1e-3) / 1e5                      # bar
V = np.linspace(V1, V2, 200)
fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), gridspec_kw={"width_ratios": [1.05, 1]})
ax = axes[0]
ax.fill_between(V, p(V, T1), color=TEAL, alpha=0.18)
ax.fill_between([V1, V2], [p(V1, T1)] * 2, color=ORANGE, alpha=0.10)
ax.plot(V, p(V, T1), color=TEAL)
ax.plot([V1, V2, V2], [p(V1, T1), p(V1, T1), p(V2, T1)], color=ORANGE)
ax.plot([V1, V2], [p(V1, T1), p(V2, T1)], "o", color="black", ms=7, zorder=5)
ax.text(V1 - 0.25, p(V1, T1) + 0.08, "A", ha="right", fontsize=13)
ax.text(V2 + 0.25, p(V2, T1) - 0.05, "B", fontsize=13)
ax.text(13.2, 0.95, "path 1\nisotherm", color=TEAL, fontsize=12, ha="center")
ax.text(15.5, 2.60, "path 2: expand at constant $p$, then cool", color=ORANGE, fontsize=12, ha="center")
ax.set_xlabel(r"$V$ (L)"); ax.set_ylabel(r"$p$ (bar)"); ax.set_xlim(8.5, 22); ax.set_ylim(0, 3.0)
ax = axes[1]
ln2 = np.log(2)
vals = {"$Q$ (kJ)": (R * T1 * ln2 / 1e3, R * T1 / 1e3), "$W$ (kJ)": (-R * T1 * ln2 / 1e3, -R * T1 / 1e3),
        r"$\Delta E$ (kJ)": (0, 0), r"$\Delta S$ (J/K)": (R * ln2, R * ln2)}
xs = np.arange(len(vals)); w = 0.36
ax.bar(xs - w / 2, [v[0] for v in vals.values()], w, color=TEAL, alpha=0.85)
ax.bar(xs + w / 2, [v[1] for v in vals.values()], w, color=ORANGE, alpha=0.85)
for i, v in enumerate(vals.values()):
    for off, val in zip((-w / 2, w / 2), v):
        ax.text(i + off, val + (0.15 if val >= 0 else -0.45), f"{val:.2f}", ha="center", fontsize=10)
ax.axhline(0, color="black", lw=0.8)
ax.set_xticks(xs); ax.set_xticklabels(vals.keys()); ax.set_ylim(-3.4, 6.8)
ax.spines["bottom"].set_visible(False); ax.tick_params(axis="x", length=0)
plt.tight_layout(); plt.show()
```

Fig. Left: two paths between the same states A and B of one mole of an ideal gas. Path 1 (teal) is an isotherm at 300 K. Path 2 (orange) expands at constant pressure, which heats the gas to 600 K, and then cools it at constant volume. The shaded areas are the work done by the gas. Right: heat, work, energy change and entropy change along the two paths.

- **Heat and work depend on the path.** Path 2 takes in 2.49 kJ of heat and path 1 only 1.73 kJ, and the work differs by the same amount.
- **The energy and the entropy do not.** $\Delta E = 0$ and $\Delta S = R\ln 2 = 5.76$ J/K along both, although the heat is different: on path 2 more heat enters, at higher temperatures.

This is also why free energies can be computed along paths that no experiment could follow. A free energy is a state function, so thermodynamic integration and alchemical transformations ([Lecture 5.6](../5_fluids/06_free_energy.md)) are free to choose the most convenient path. The work is not a state function, and its dependence on the path is the subject of [Lecture 6.6](../6_kinetics/06_fluctuation_theorems.md).

### Four rules

Three variables tied by one equation of state, such as $p$, $V$ and $T$, have six partial derivatives. Only two are independent.

:::{important} **Rules for partial derivatives**

$$
\left(\frac{\partial x}{\partial y}\right)_z = \frac{1}{(\partial y/\partial x)_z}
\qquad
\left(\frac{\partial x}{\partial y}\right)_z\left(\frac{\partial y}{\partial z}\right)_x\left(\frac{\partial z}{\partial x}\right)_y = -1
$$

$$
\begin{gathered}
\left(\frac{\partial f}{\partial x}\right)_z = \left(\frac{\partial f}{\partial y}\right)_z\left(\frac{\partial y}{\partial x}\right)_z \\[12pt]
\left(\frac{\partial f}{\partial x}\right)_z = \left(\frac{\partial f}{\partial x}\right)_y + \left(\frac{\partial f}{\partial y}\right)_x\left(\frac{\partial y}{\partial x}\right)_z
\end{gathered}
$$

- **Inversion** (first line, left): only with the same variable held fixed on both sides.
- **Cyclic rule** (first line, right): the product is $-1$, not $+1$. Partial derivatives are not fractions.
- **Chain rule** (second line): insert a new variable, with the same variable held fixed throughout.
- **Change of the fixed variable** (third line): the price of holding $z$ fixed in place of $y$.
:::

The cyclic rule and the last rule both follow from the total differential. Along a path of constant $z$,

$$
0 = dz = \left(\frac{\partial z}{\partial x}\right)_y dx + \left(\frac{\partial z}{\partial y}\right)_x dy
\qquad\Longrightarrow\qquad
\left(\frac{\partial y}{\partial x}\right)_z = -\frac{(\partial z/\partial x)_y}{(\partial z/\partial y)_x}
$$

and the minus sign appears because $x$ and $y$ must change in compensating ways to keep $z$ fixed. Dividing $df = (\partial f/\partial x)_y\,dx + (\partial f/\partial y)_x\,dy$ by $dx$ at constant $z$ gives the last rule.

:::{note} **Example: heating water in a sealed vessel**

Water at 25 °C has the thermal expansion $\alpha = \frac{1}{V}(\partial V/\partial T)_p = 2.57\times 10^{-4}$ K$^{-1}$ and the compressibility $\kappa_T = -\frac{1}{V}(\partial V/\partial p)_T = 4.52\times 10^{-10}$ Pa$^{-1}$. A rigid vessel is completely filled with water and warmed by one kelvin. By how much does the pressure rise?

**Solution.** The derivative needed is $(\partial p/\partial T)_V$. The cyclic rule expresses it through the two that are tabulated:

$$
\left(\frac{\partial p}{\partial T}\right)_V = -\frac{(\partial V/\partial T)_p}{(\partial V/\partial p)_T} = \frac{\alpha}{\kappa_T} = \frac{2.57\times 10^{-4}}{4.52\times 10^{-10}} = 5.7\times 10^{5}\ \text{Pa/K}
$$

Almost 6 bar for one kelvin. A liquid has to be given room to expand.
:::

### Maxwell relations

The differential of a thermodynamic potential is exact, so the test of the first box holds for it. Each potential gives one identity between derivatives that look unrelated.

:::{important} **Maxwell relations**

$$
\begin{aligned}
dF = -S\,dT - p\,dV
\quad&\Longrightarrow\quad
\left(\frac{\partial S}{\partial V}\right)_T = \left(\frac{\partial p}{\partial T}\right)_V \\[12pt]
dG = -S\,dT + V\,dp
\quad&\Longrightarrow\quad
\left(\frac{\partial S}{\partial p}\right)_T = -\left(\frac{\partial V}{\partial T}\right)_p
\end{aligned}
$$

- Left side of each relation: how the entropy responds to volume or pressure, which no instrument reads directly.
- Right side: a property of the equation of state, measured with a thermometer and a pressure gauge.
- $dE = T\,dS - p\,dV$ and $dH = T\,dS + V\,dp$ give two more, at constant entropy.
:::

They are derived and used in [Lecture 2.3](../2_thermo/03_Potentials.md).

:::{note} **Example: the energy of a gas at constant temperature**

Derive $(\partial E/\partial V)_T = T(\partial p/\partial T)_V - p$ and evaluate it for an ideal gas, a van der Waals gas and water.

**Solution.** Divide $dE = T\,dS - p\,dV$ by $dV$ at constant $T$, then use the first Maxwell relation:

$$
\left(\frac{\partial E}{\partial V}\right)_T = T\left(\frac{\partial S}{\partial V}\right)_T - p = T\left(\frac{\partial p}{\partial T}\right)_V - p
$$

- **Ideal gas**, $p = Nk_BT/V$: the two terms cancel. The energy depends on the temperature only.
- **Van der Waals gas**, $p = Nk_BT/(V - Nb) - aN^2/V^2$: the result is $aN^2/V^2 > 0$. Pulling attracting molecules apart costs energy.
- **Water**: $T\alpha/\kappa_T - p = (298)(5.7\times 10^5) - 10^5 = 1.7\times 10^8$ Pa. The cohesion of the liquid is a pressure of 1700 bar.
:::

### A recipe

Any partial derivative of a simple fluid at fixed $N$ can be written with three measured quantities, $\alpha$, $\kappa_T$ and $C_p$, and the state variables themselves. The steps, in order:

1. **A potential in the derivative** ($E$, $H$, $F$ or $G$): bring it to the numerator with inversion or the cyclic rule, and replace it with its differential.
2. **The entropy in the derivative**: bring it to the numerator. If a Maxwell relation removes it, use it. Otherwise insert the temperature with the chain rule, so that $(\partial S/\partial T)_p = C_p/T$ appears.
3. **The volume in the derivative**: bring it to the numerator. What is left is $\alpha$ or $\kappa_T$.
4. **$C_V$**: replace it with $C_p - TV\alpha^2/\kappa_T$.

:::{note} **Example: cooling a gas through a valve**

A gas that expands through a valve keeps its enthalpy. Find the Joule-Thomson coefficient $(\partial T/\partial p)_H$.

**Solution.** Step 1, the cyclic rule brings $H$ to the numerator, and $dH = T\,dS + V\,dp$ replaces it:

$$
\left(\frac{\partial T}{\partial p}\right)_H = -\frac{(\partial H/\partial p)_T}{(\partial H/\partial T)_p} = -\frac{T(\partial S/\partial p)_T + V}{C_p}
$$

Step 2, the Maxwell relation from $G$ gives $(\partial S/\partial p)_T = -V\alpha$:

$$
\left(\frac{\partial T}{\partial p}\right)_H = \frac{V}{C_p}\,(T\alpha - 1)
$$

For an ideal gas $\alpha = 1/T$ and the coefficient is zero. A real gas cools on expansion when $T\alpha > 1$, which is how gases are liquefied.
:::

### Extensive functions

The energy of a large system doubles when the entropy, the volume and the number of molecules are all doubled. A function with this property is called homogeneous of the first degree, and it is fixed by its first derivatives.

:::{important} **Euler's theorem**

$$
f(\lambda x_1, \lambda x_2, \dots) = \lambda\,f(x_1, x_2, \dots)
\qquad\Longrightarrow\qquad
f = \sum_i x_i\,\frac{\partial f}{\partial x_i}
$$

- Proof: differentiate the left equation with respect to $\lambda$ and set $\lambda = 1$.
- For $E(S, V, N)$ it gives $E = TS - pV + \mu N$, and with it $G = \mu N$ and $\Psi = -pV$.
- Comparing $dE$ from this with the Gibbs relation gives the **Gibbs-Duhem relation**, $S\,dT - V\,dp + N\,d\mu = 0$ ([Lecture 2.2](../2_thermo/02_FreeEnergies.md)).
:::

::::{tip} **Going further: Jacobians, the rules in one line**
:class: dropdown

All four rules are properties of one object, the Jacobian determinant

$$
\frac{\partial(u, v)}{\partial(x, y)} = \left(\frac{\partial u}{\partial x}\right)_y\left(\frac{\partial v}{\partial y}\right)_x - \left(\frac{\partial u}{\partial y}\right)_x\left(\frac{\partial v}{\partial x}\right)_y
$$

- **A partial derivative is a Jacobian**: $(\partial u/\partial x)_y = \partial(u, y)/\partial(x, y)$.
- **Exchanging two entries changes the sign**: $\partial(u, v) = -\partial(v, u)$.
- **Jacobians multiply and divide like fractions**: $\dfrac{\partial(u, v)}{\partial(x, y)} = \dfrac{\partial(u, v)}{\partial(s, t)}\,\dfrac{\partial(s, t)}{\partial(x, y)}$.

The cyclic rule is then two lines: $(\partial x/\partial y)_z = \dfrac{\partial(x, z)}{\partial(y, z)} = \dfrac{\partial(x, z)/\partial(x, y)}{\partial(y, z)/\partial(x, y)} = -\dfrac{(\partial z/\partial y)_x}{(\partial z/\partial x)_y}$.

All four Maxwell relations are the single statement $\partial(T, S) = \partial(p, V)$: a small cycle encloses the same area in the $T$-$S$ plane, where the area is heat, as in the $p$-$V$ plane, where it is work.

As an example, the ratio of the heat capacities:

$$
\begin{aligned}
\frac{C_p}{C_V} = \frac{(\partial S/\partial T)_p}{(\partial S/\partial T)_V} &= \frac{\partial(S, p)}{\partial(T, p)}\,\frac{\partial(T, V)}{\partial(S, V)} = \frac{\partial(S, p)}{\partial(S, V)}\,\frac{\partial(T, V)}{\partial(T, p)} \\[12pt]
&= \left(\frac{\partial p}{\partial V}\right)_S\left(\frac{\partial V}{\partial p}\right)_T = \frac{\kappa_T}{\kappa_S}
\end{aligned}
$$

The ratio of the heat capacities equals the ratio of the isothermal and adiabatic compressibilities. This is how $C_p/C_V$ is measured from the speed of sound.
::::

::::{tip} **Going further: why an integrating factor for heat is a law of nature**
:class: dropdown

With two variables, every differential $M\,dx + N\,dy$ has an integrating factor. The equation $M\,dx + N\,dy = 0$ is an ordinary differential equation for curves $y(x)$, its solutions fill the plane, and labeling each curve with a number defines a function that is constant along them.

With three or more variables this is no longer true. A differential such as $dz - y\,dx$ has no integrating factor: any point of space can be reached from any other along a path on which it vanishes. For a system with several work coordinates, the existence of $1/T$ as an integrating factor of $\delta Q_{rev}$ therefore says something about the world. It says that the adiabats, the surfaces along which $\delta Q_{rev} = 0$, exist as surfaces, so that near every state there are states that cannot be reached without heat. This is Carathéodory's form of the second law, and it is the route [Lecture 2.1](../2_thermo/01_Thermo.md) takes: the entropy is the label of the adiabats.
::::

### Where it is used

| lecture | what it does there |
|:--|:--|
| [2.1 Review of thermodynamics](../2_thermo/01_Thermo.md) | exact and inexact differentials, the Gibbs relation |
| [2.2 Thermodynamic potentials](../2_thermo/02_FreeEnergies.md) | differentials of $F$, $H$, $G$; Euler and Gibbs-Duhem |
| [2.3 Using the potentials](../2_thermo/03_Potentials.md) | Maxwell relations, response functions, $C_p - C_V$ |
| [3.1 to 3.4 Ensembles](../3_ensembles/nve.md) | derivatives of $\ln Z$ and $\ln\Xi$, each with its own fixed variables |
| [5.6 Free energy calculations](../5_fluids/06_free_energy.md) | path independence of free energy differences |
| [6.6 Fluctuation theorems](../6_kinetics/06_fluctuation_theorems.md) | work as a quantity that depends on the path |

### Summary

:::{list-table}
:header-rows: 1
:widths: 22 38 40

* - idea
  - key equation
  - what it says
* - exact differential
  - $(\partial M/\partial y)_x = (\partial N/\partial x)_y$
  - the integral does not depend on the path
* - integrating factor
  - $dS = \delta Q_{rev}/T$
  - heat divided by temperature is a state function
* - cyclic rule
  - $(\partial x/\partial y)_z(\partial y/\partial z)_x(\partial z/\partial x)_y = -1$
  - three linked variables, with a minus sign
* - Maxwell relation
  - $(\partial S/\partial V)_T = (\partial p/\partial T)_V$
  - entropy changes from the equation of state
* - Euler's theorem
  - $E = TS - pV + \mu N$
  - an extensive function is fixed by its slopes
:::

### Problems

All four problems come with worked solutions.

#### Problem 1: Two differentials, two paths

Consider $\omega_1 = y\,dx + x\,dy$ and $\omega_2 = y\,dx - x\,dy$. (a) Test both for exactness. (b) Integrate each from $(1, 1)$ to $(2, 2)$ along two paths: first along $x$ and then along $y$, and the other way around. (c) Show that $1/y^2$ is an integrating factor for $\omega_2$ and find the function.

:::{admonition} **Solution**
:class: dropdown solution

(a) For $\omega_1$: $\partial y/\partial y = 1 = \partial x/\partial x$, exact, with $f = xy$. For $\omega_2$: $\partial y/\partial y = 1$ but $\partial(-x)/\partial x = -1$, not exact.

(b) $\omega_1$: $f(2, 2) - f(1, 1) = 3$ along both. $\omega_2$, $x$ first: $\int_1^2 1\,dx - \int_1^2 2\,dy = 1 - 2 = -1$. $\omega_2$, $y$ first: $-\int_1^2 1\,dy + \int_1^2 2\,dx = -1 + 2 = +1$. The two paths disagree.

(c) $\omega_2/y^2 = dx/y - x\,dy/y^2 = d(x/y)$. The function $x/y$ has the same value, 1, at both end points, so the integral of $\omega_2/y^2$ is zero along both paths.
:::

#### Problem 2: Free expansion of a real gas

One mole of nitrogen, with the van der Waals constant $a = 0.137$ Pa m$^6$/mol$^2$ and $C_V = \tfrac{5}{2}R$, expands into a vacuum from 1 L to 2 L in an insulated vessel. (a) Which state function stays constant? (b) Use $(\partial E/\partial V)_T = a/V^2$ per mole to find the change of temperature.

:::{admonition} **Solution**
:class: dropdown solution

(a) No heat and no work: the energy.

(b) Write $dE = C_V\,dT + (\partial E/\partial V)_T\,dV = 0$. Then $C_V\,\Delta T = -\int a\,dV/V^2 = -a\left(\dfrac{1}{V_1} - \dfrac{1}{V_2}\right) = -0.137\,(1000 - 500) = -68.5$ J, and $\Delta T = -68.5/20.8 = -3.3$ K. The molecules climb out of each other's attraction and pay with kinetic energy. An ideal gas would not cool.
:::

#### Problem 3: Squeezing water quickly

Water is compressed without exchange of heat. (a) Use the cyclic rule and a Maxwell relation to show that $(\partial T/\partial p)_S = TV\alpha/C_p$. (b) Evaluate it at 25 °C with $V = 18.07$ cm$^3$/mol, $\alpha = 2.57\times 10^{-4}$ K$^{-1}$ and $C_p = 75.3$ J/(mol K). How much does water warm when it is compressed to 1000 bar?

:::{admonition} **Solution**
:class: dropdown solution

(a) Cyclic rule: $(\partial T/\partial p)_S = -(\partial S/\partial p)_T/(\partial S/\partial T)_p$. The numerator is $-V\alpha$ by the Maxwell relation from $G$, and the denominator is $C_p/T$. So $(\partial T/\partial p)_S = TV\alpha/C_p$.

(b) $(298)(18.07\times 10^{-6})(2.57\times 10^{-4})/75.3 = 1.84\times 10^{-8}$ K/Pa, or $1.8\times 10^{-3}$ K/bar. Over 1000 bar the water warms by about 1.8 K, taking the coefficient as constant.
:::

#### Problem 4: The chemical potential from Gibbs-Duhem

(a) Use the Gibbs-Duhem relation to show that $(\partial\mu/\partial p)_T = V/N$. (b) Integrate it for an ideal gas. (c) Integrate it for a liquid, taken as incompressible, and compare the change of $\mu$ of water and of an ideal gas when the pressure rises from 1 bar to 2 bar at 298 K.

:::{admonition} **Solution**
:class: dropdown solution

(a) At constant $T$ the relation $S\,dT - V\,dp + N\,d\mu = 0$ reads $N\,d\mu = V\,dp$.

(b) $V/N = k_BT/p$, so $\mu(p) = \mu(p^\circ) + k_BT\ln(p/p^\circ)$.

(c) For constant $v = V/N$, $\mu(p) = \mu(p^\circ) + v\,(p - p^\circ)$. Per mole of water, $(18.07\times 10^{-6})(10^5) = 1.8$ J/mol. For the gas, $RT\ln 2 = 1717$ J/mol. The chemical potential of a condensed phase hardly feels the pressure, which is why the activity of a pure liquid or solid is taken as one.
:::
