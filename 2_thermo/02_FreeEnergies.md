---
kernelspec:
  name: python3
  display_name: Python 3
---

# Thermodynamic Potentials

[Slides for this lecture](https://dpotoyan.github.io/Statmech4ChemBio/slides/2_thermo/02_FreeEnergies.html)

:::{admonition} **What you will learn**

- The **Reversible Work Theorem** states that the **minimum work required** to take a system from an initial to a final state is given by a **reversible process**.
- **Thermodynamic potentials**, such as **internal energy**, **Helmholtz free energy**, **Gibbs free energy**, **enthalpy**, and **grand potential**, are obtained via **Legendre transformations** of the energy.
- These potentials are crucial for analyzing thermodynamic systems under different constraints, such as:
  - **Constant temperature and volume** → Helmholtz free energy $F$
  - **Constant temperature and pressure** → Gibbs free energy $G$
- The **Second Law of Thermodynamics**, when expressed in terms of free energy, states that **spontaneous processes decrease the free energy of the system**.

:::

## Maximum entropy and stability

:::{note}
These sections were moved here from Lecture 2.1 when that lecture was rebuilt. They open Lecture 2.2 and will be rewritten with it.
:::

### Entropy maximization principle

- When we release an internal constraint $\xi$ in an adiabatic system (a wall that starts to conduct heat, move or let molecules through), the system rearranges. This spontaneous change must always lead to an increase in entropy, $\Delta S \geq 0$.
- Entropy can increase until it reaches its maximum possible value, after which no further change is possible.
- A real process can only raise the entropy. To test whether a state is stable, imagine **virtual displacements** $\delta\xi$ of the internal variables at fixed $E$ and $\mathbf{X}$: the state is a stable equilibrium if $(\Delta S)_{E,\mathbf{X}} \leq 0$ for every one of them, so that no spontaneous change is possible.
- Therefore the second law gives us a variational principle in terms of entropy for finding the stable equilibrium states of an adiabatic system.

:::{important} **Entropy Maximization Principle**

- The state of equilibrium is found via **entropy maximization** over the unconstrained internal variables $\xi$, at fixed $E$ and work coordinates $\mathbf{X}$

$$
\max_{\xi}\, S(E, \mathbf{X}; \xi) \rightarrow \xi^{eq}
$$

:::

#### Thermodynamic Stability and Concavity of Entropy

- Let us join two systems made of the same substance into a single system. The entropy maximization principle tells us that the entropy of the resulting compound system is given by

$$S(E, X) = \max\,[S(E_1, X_1) + S(E_2, X_2)]$$

- where the maximum is taken over all the partitions of $E$ and $X$ (the collection of work coordinates) between the two systems, $E = E_1 + E_2$ and $X = X_1 + X_2$.
- With the aid of the extensivity, $S(\alpha E, \alpha X) = \alpha S(E, X)$, this implies

$$
S(\alpha E + (1-\alpha) E', \alpha V + (1-\alpha) V') \geq \alpha S(E, V) + (1-\alpha) S(E', V')
$$

- for any $\alpha \in  [0, 1]$. That is, $S$ is a **concave** function of all the thermodynamic coordinates: every chord lies below its graph.

:::{figure} ./figs/concave_convex.png
:width: 500px
:align: center

Entropy is a concave function of all extensive variables.
:::

:::{admonition} **Energy Minimization Principle**
:class: tip dropdown

- The entropy maximization principle states that at the equilibrium values of the thermodynamic coordinates, $X^{eq}$ and $E^{eq}$, the entropy is maximized, so any deviation $X'$ in the coordinates leads to a smaller entropy:

$$ S(E^{eq}, X^{eq}) - S(E^{eq}, X') >0 $$

- Given that entropy is an increasing function of energy, we can raise the energy to $E'>E^{eq}$ in the second term to get an equality

$$ S(E^{eq}, X^{eq}) - S(E', X') =0$$

- This implies that under the constant entropy condition, if the extra constraint fixing $X$ at $X'$ is removed, the system goes from the higher energy $E'$ to the lower energy $E^{eq}$.
- Thus we have the **Energy Minimization Principle:** at constant entropy, the equilibrium state is the one that minimizes the internal energy.
:::

#### Thermodynamic stability and Heat Capacity

- The **entropy function** $S(E, V, N)$ must be **concave** to ensure stability. For equilibrium to be stable, the **second derivative of entropy** must satisfy

$$
\left( \frac{\partial^2 S}{\partial E^2} \right)_{V, N} \leq 0
$$

- This inequality says that the equilibrium state is stable against thermal fluctuations that deviate from equilibrium.
- Taking the second derivative of the entropy and making use of $\frac{1}{T} = \frac{\partial S}{\partial E}$:

$$
\left( \frac{\partial^2 S}{\partial E^2} \right)_{V} = -\frac{1}{T^2} \left( \frac{\partial T}{\partial E} \right)_{V}.
$$

- Since the **heat capacity at constant volume** is $C_V = \left( \frac{\partial E}{\partial T} \right)_{V}$, we obtain the stability condition:

$$
C_V = -\frac{1}{T^2\left( \frac{\partial^2 S}{\partial E^2} \right)_V} > 0
$$

- **Implication:** a positive heat capacity, $C_V > 0$, ensures **local thermodynamic stability**.

#### Spontaneous Change and Partitioning of Extensive Variables

:::{figure} ./figs/part1.png
:width: 300px
:align: center

In what way will the system partition energy, volume and particles when the constraint blocking the flow of these variables is removed?
:::

- A **spontaneous process** occurs when a system undergoes a transformation that **maximizes entropy**. In thermodynamic equilibrium, extensive variables (such as energy, volume, and particle number) partition between subsystems in a way that maximizes the **total entropy**.
- Consider two subsystems, $I$ and $II$, exchanging **energy**. Since the total energy is conserved we can write the total energy and entropy as:

$$
E = E_I + E_{II}, \qquad S_{\text{tot}}(E) = S_I(E_I) + S_{II}(E - E_I)
$$

- At equilibrium, the entropy is maximized by varying the only free extensive coordinate in this case, $E_I$, which determines the energy partitioning:

$$
\delta S_{\text{tot}}(E) = \frac{\partial S_I}{\partial E_I} \delta E_I - \frac{\partial S_{II}}{\partial E_{II}} \delta E_I = 0
\quad\Longrightarrow\quad
\frac{\partial S_I}{\partial E_I} =  \frac{\partial S_{II}}{\partial E_{II}}
$$

- We once again come to appreciate that the derivative of entropy with respect to energy is related to temperature, $\frac{1}{T} = \frac{\partial S}{\partial E}$. The equilibrium condition shows that a temperature imbalance drives the redistribution of energy until the temperatures are equal throughout the system:

$$
T_I = T_{II}
$$

- In general the system **spontaneously** evolves toward equilibrium by redistributing **energy, volume, and particles**:

:::{important} **In equilibrium intensive variables are equal throughout the system**

- **Temperature drives energy partitioning**

$$
T_I = T_{II}
$$

- **Pressure drives volume partitioning**

$$
p_I = p_{II}
$$

- **Chemical potential drives particle partitioning**

$$
\mu_I = \mu_{II}
$$

:::

::::{admonition} **Example: find final energy partitioning**
:class: note dropdown

The fundamental equation for two systems $A$ and $B$, separated by an adiabatic wall (no heat flow allowed), is

$$S =  \left ( N V E \right )^{1/3}$$

- The total energy is $E_A + E_B = 80\ J$.
- The volume and mole number of system $A$ are $9 \times 10^{-6}\ m^3$ and $3$ mol respectively.
- The volume and mole number of system $B$ are $4 \times 10^{-6}\ m^3$ and $2$ mol respectively.

1. Plot the total entropy $S_A + S_B$ as a function of the energy distribution between the two systems, $X=E_A/(E_A + E_B)$.
2. If we enable heat flow between systems A and B a new equilibrium state will be established. What will $E_A$ and $E_B$ be in this new equilibrium state?

:::{dropdown} **Solution**

$$X = \frac{E_A}{E_A + E_B}$$

We know $E_A + E_B = 80$, therefore

$$ E_A = 80X,\hspace{20pt} E_B = 80(1 - X) $$

Plugging in $V_A$, $V_B$, $N_A$ and $N_B$ we get:

$$S(X) = S_A + S_B = \left(3 \times 9 \times 10^{-6} \times 80X \right)^{1/3} + \left(2 \times 4 \times 10^{-6} \times 80(1-X)\right)^{1/3} = 0.129X^{1/3} + 0.086(1-X)^{1/3}$$

- If we enable heat flow we have to seek the maximum of $S(X)$, which gives the value $X^{eq}$ of the energy partitioning between systems A and B. Setting $dS/dX = 0$ gives $\left(\frac{1-X}{X}\right)^{2/3} = \frac{0.086}{0.129} = \frac{2}{3}$, so $X^{eq} = 0.65$, that is $E_A = 51.8\ J$ and $E_B = 28.2\ J$.

:::

::::


### Euler and Gibbs–Duhem relations

- The extensivity property implies linear scaling with respect to the extensive variables. In other words, extensive variables are additive quantities.

$$
E(\lambda S,\lambda V,\lambda N) = \lambda E(S,V,N)
$$

- Differentiating with respect to $\lambda$ with the chain rule, and then setting $\lambda = 1$, we get a linear relationship between the extensive variables that does not involve any differentials:

$$
E(S, V, N) = \frac{\partial E(\lambda S, \lambda V, \lambda N)}{\partial \lambda} =  \Big(\frac{\partial E}{\partial (\lambda S)} \Big)_{V,N}S+ \Big(\frac{\partial E}{\partial  (\lambda V)} \Big)_{S,N}V+\Big(\frac{\partial E}{\partial  (\lambda N)} \Big)_{S,V}N
$$

:::{important} **Euler Relation**

$$E = TS -pV +\mu N$$

:::

- When we take the differential of the Euler relation and compare it with the Gibbs relation, we end up with an equation in which the independent variables are the intensive ones:

:::{important} **Gibbs Duhem relation**

$$SdT-Vdp+Nd\mu =0$$

:::

## Reversible Work Theorem

- Consider two processes between the **same initial and final states**, in contact with a heat bath at temperature $T$.
- One process is **irreversible**, the other is **reversible**. Since both have the same energy change,

$$
dE =  \delta W+ \delta Q = \delta W_{rev} + \delta Q_{rev}
$$

- Since $\delta Q_{rev} = TdS$, we can rewrite the work in terms of the reversible work:

$$
\delta W  = \delta W_{rev} +  TdS - \delta Q
$$

- Using the Clausius inequality $TdS-\delta Q\geq 0$ we arrive at the relationship between irreversible and reversible work

$$
\delta W \geq  \delta W_{\text{rev}}
$$

:::{figure} ./figs/polymer.png
:width: 500px
:align: center

Reversible and irreversible pulling of a chain molecule with a linear force-extension equation of state. The minimum work is achieved by reversible pulling and is equal to the free energy difference.
:::

- Thus, the **minimum work required** for a transformation at constant $T$ is given by the **reversible work**.
- For example, in a chain molecule with a linear force-extension equation of state, the work, equal to the area under the force-extension curve, is minimized when the force just suffices to induce the transition.
- Writing the reversible work in terms of the change of energy and heat, $\delta W_{rev} = dE-TdS$, we see that at $T=const$ the work is bounded by a full differential

$$
\delta W \geq dE - TdS  = d(E-TS)
$$

- We call the quantity $F=E-TS$ the **Helmholtz free energy**. The free energy difference is the **minimum amount of work** that needs to be done on the system to go from equilibrium state A to B.

$$
W \geq \Delta F
$$

- If instead it is the system that is doing work on the environment, $W<0$, then the Helmholtz free energy can be seen as the **maximum amount of energy available to do work** in going from equilibrium state A to B.

$$|\Delta F| \geq |W|$$

:::{important} **Reversible Work Theorem**

$$
W \geq W_{rev} = \Delta F
$$

:::

## Free Energy Minimization Principle

- When no work is done, $W=0$, which happens when the volume and temperature are fixed:

$$
dF_{V,T} \leq 0
$$

- Thus, at fixed $T$ and $V$, equilibrium is achieved when the **free energy is at its minimum**.

:::{important} **Free Energy Minimization Principle**

- The state of equilibrium is found via **free energy minimization** over the unconstrained extensive variables $X_1, X_2, \dots$

$$
\min_X F(X_1, X_2, \dots)  \rightarrow X^{eq}_1, X^{eq}_2, \dots
$$

:::

:::{tip} **Free Energy and the System-Centric Perspective**
:class: dropdown

- In thermodynamics, a system in contact with a thermal reservoir undergoes energy exchange, affecting both the system's entropy $S$ and the reservoir's entropy $S_{\text{res}}$. Directly tracking these changes can be cumbersome. The free energy circumvents this issue by encapsulating the reservoir's effects into a single function.

- Consider the total entropy change in an isothermal process at temperature $T$:

$$
\Delta S_{\text{total}} = \Delta S + \Delta S_{\text{res}} \geq 0
$$

- Since the heat received by the system is $Q = \Delta E - W$, where $E$ is the internal energy and $W$ is the work done on the system, the reservoir's entropy change is:

$$
\Delta S_{\text{res}} = -\frac{Q}{T} = -\frac{\Delta E - W}{T}
$$

- Thus, the total entropy change can be rewritten as:

$$
T \Delta S_{\text{total}} = T\Delta S - \Delta E + W
$$

- With the Helmholtz free energy $F = E - TS$, we arrive at:

$$
T \Delta S_{\text{total}} =  W - \Delta F \geq 0
$$

- This is the reversible work theorem: the work we do on the system goes into the free energy change, and the rest is dissipated

$$
\Delta F \leq W
$$

- For spontaneous processes at constant $T$ and volume ($W = 0$), this simplifies to:

$$
\Delta F \leq 0
$$

- Minimizing $F$ therefore governs equilibrium and spontaneous evolution. The key advantage is that we focus only on the system's free energy $F$, avoiding explicit tracking of the entropy changes in the reservoir.
:::

## Free Energies and Legendre Transforms

- The internal energy $E(S, V, N)$ is a natural function of **extensive** variables; equilibrium corresponds to **minimizing $E$**.
- In practice, it is often more convenient to control **intensive variables** (e.g., $T$, $P$) rather than extensive ones.
- **Legendre transforms** let us trade extensive variables for their conjugate intensive counterparts, yielding new thermodynamic potentials called **free energies**:

$$
E(S, V, N) \;\rightarrow\; F(T, V, N) \qquad \text{(Helmholtz Free Energy)}
$$

$$
E(S, V, N) \;\rightarrow\; G(T, P, N) \qquad \text{(Gibbs Free Energy)}
$$

$$
E(S, V, N) \;\rightarrow\; \Omega(T, V, \mu) \qquad \text{(Grand Potential)}
$$

- Each free energy remains **convex in the extensive variables that were not transformed**, so equilibrium is still found by **minimization**.
- The transform is **invertible**, so each free energy carries **the same information as $E$**, expressed in experimentally accessible variables.

:::{important} **General Procedure of the Legendre Transform in Thermodynamics**

Start from the first law written in terms of conjugate pairs $(X_i,\, f_i)$:

$$
dE = \sum_i f_i \, dX_i
$$

To replace a chosen set of extensive variables $\{X_i\}$ with their intensive conjugates $\{f_i\}$, define a **new thermodynamic potential**:

$$
\Phi \;=\; E - \sum_i f_i X_i
$$

Differentiating $\Phi$ and substituting $dE$:

$$
d\Phi = dE - \sum_i \bigl(f_i \, dX_i + X_i \, df_i\bigr) = -\sum_i X_i \, df_i
$$

The $f_i \, dX_i$ terms cancel exactly, so $\Phi$ depends on the transformed variables **only through the intensive** $\{f_i\}$. This makes it the natural potential for systems where those intensities are held fixed experimentally.

:::

### Helmholtz free energy

$$
E(N, V, S) \rightarrow E - T\cdot S = F(N, V, T)
$$

- Energy and entropy are now expressed in terms of the temperature $T=\frac{\partial E}{\partial S}$

$$dF = dE -d(TS) = dE - TdS - SdT$$

$$dF = -SdT - pdV + \mu dN$$

### Gibbs free energy

$$E(N, V, S) \rightarrow E - T\cdot S + p\cdot V = G(N, p, T)$$

- Energy, entropy and volume are now expressed in terms of the temperature $T=\frac{\partial E}{\partial S}$ and the pressure $p=-\frac{\partial E}{\partial V}$

$$dG = dE -d(TS) + d(pV) = dE - TdS - SdT + pdV + Vdp$$

$$dG = -SdT + Vdp + \mu dN$$

### The potentials side by side

| Potential | Definition | Natural variables | Differential |
|:--|:--|:--|:--|
| Internal energy | $E$ | $S, V, N$ | $dE = TdS - pdV + \mu dN$ |
| Enthalpy | $H = E + pV$ | $S, p, N$ | $dH = TdS + Vdp + \mu dN$ |
| Helmholtz free energy | $F = E - TS$ | $T, V, N$ | $dF = -SdT - pdV + \mu dN$ |
| Gibbs free energy | $G = E - TS + pV$ | $T, p, N$ | $dG = -SdT + Vdp + \mu dN$ |
| Grand potential | $\Omega = E - TS - \mu N$ | $T, V, \mu$ | $d\Omega = -SdT - pdV - Nd\mu$ |

## Visualizing the Legendre Transform

- Simply put, the **Legendre transform** replaces the variable $x$ in a function $f(x)$ with its derivative, the slope

$$
p = \frac{df}{dx}.
$$

- This results in a new function $g(p)$, expressed in terms of the slope.

:::{figure} ./figs/Legendre.png
:width: 300px
:align: center

A convex function and its Legendre transform.
:::

- **Geometric intuition**: a curve can be described either as a collection of points $(x, f(x))$ or as a collection of **tangent lines**, each given by its slope $p = df/dx$ and its intercept.
  - For this correspondence to be **one-to-one**, the function must be **strictly convex**: the slope must keep increasing with $x$, so that each slope occurs at exactly one point.
- **Legendre transform in general**:
  - It maps one **convex function** $f(x)$ to another **convex function** $g(p)$.
  - Moreover, the transformation is **involutive**, meaning that applying it **twice** returns the original function.

:::{important} **Legendre transform**

$$
g(p) = \max_x \big[\, p\, x - f(x) \,\big] = p\,x(p) - f\big(x(p)\big), \qquad \text{where } x(p) \text{ solves } f'(x) = p
$$

Applying the transform again recovers the original function:

$$
f(x) = \max_{p} \big[\, p\, x - g(p) \,\big]
$$

:::

:::{admonition} **Example of the Legendre transform of a 1D function**
:class: note dropdown

$$f(x) = x^2$$

$$p = f'(x) =2x \quad\rightarrow\quad x = p/2 $$

$$g(p) = \max_x \Big[ p\, x - f(x) \Big ] = p^2/2 - p^2/4 = p^2/4$$
:::

The definition can be used as it stands: for every slope $p$, take the largest value of $p\,x - f(x)$ over a grid of $x$. No derivative is needed.

```{code-cell} python
:tags: [hide-input]
import numpy as np

x = np.linspace(-3, 3, 601)
f = x**2                                                      # a convex function

p = np.linspace(-4, 4, 401)                                   # slopes
g = np.max(p[:, None] * x[None, :] - f[None, :], axis=1)      # g(p) = max_x [p x - f(x)]
f_back = np.max(x[:, None] * p[None, :] - g[None, :], axis=1) # transform once more

inside = np.abs(x) <= 2                                       # where the slope 2x is on the p grid
print(f"largest |g(p) - p^2/4|      = {np.abs(g - p**2 / 4).max():.1e}")
print(f"largest |f_back(x) - f(x)|  = {np.abs(f_back - f)[inside].max():.1e}")
```

```{code-cell} python
:tags: [hide-input]
# fig: fe_legendre
import matplotlib.pyplot as plt

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.2))
ax1.plot(x, f, color='black', lw=2.2, label='$f(x) = x^2$')
ax2.plot(p, g, color='gray', lw=1.2, ls='--', label='$g(p) = p^2/4$')

x_tan = [-1.5, -0.75, 0.5, 1.25, 1.75]
colors = plt.cm.viridis(np.linspace(0.05, 0.85, len(x_tan)))
for xt, col in zip(x_tan, colors):
    slope, intercept = 2 * xt, xt**2 - 2 * xt * xt          # tangent line: y = slope * x + intercept
    ax1.plot(x, slope * x + intercept, color=col, lw=1.3)
    ax1.plot(xt, xt**2, 'o', color=col, ms=7)
    ax1.plot(0, intercept, 's', color=col, ms=6)             # the intercept is -g(p)
    ax2.plot(slope, -intercept, 'o', color=col, ms=8)

ax1.axvline(0, color='gray', lw=0.6); ax1.axhline(0, color='gray', lw=0.6)
ax1.set(xlim=(-2.5, 2.5), ylim=(-4, 5), xlabel='$x$', ylabel='$f(x)$',
        title='The curve as a family of tangents\n(squares: intercepts)')
ax2.axvline(0, color='gray', lw=0.6); ax2.axhline(0, color='gray', lw=0.6)
ax2.set(xlim=(-4, 4), ylim=(-0.5, 4), xlabel='slope $p$', ylabel='$g(p)$',
        title='One point per tangent:\n$g(p) = -$ intercept')
ax1.legend(frameon=False, loc='upper center'); ax2.legend(frameon=False, loc='upper center')
plt.tight_layout()
plt.show()
```

Each tangent line is fixed by two numbers, its slope $p$ and its intercept $f(x) - p\,x = -g(p)$. The list of all pairs $(p, g)$ is the same curve, written in terms of its slope.

### Slide the tangent

Drag the red point along the curve, or press *sweep*. The right panel collects one point for each tangent you have drawn. Try $e^x$ and then $x\ln x - x$: each is the transform of the other. In the photon gas example the slope is the temperature and the intercept is the Helmholtz free energy.

```{anywidget} ../widgets/legendre_tangent.mjs
{"fn": "quad"}
```

### Mathematical Formulation of the Legendre Transform

- In mathematics the transform is written with a maximum, $g(p) = \max_x [\, p\,x - f(x)\,]$, as above.
- In thermodynamics we look for minima of energies and free energies, and the potential is the **intercept of the tangent itself**, which is $-g$. Hence we write the Helmholtz free energy as:

$$F(T) = \min_S\,[\, E(S) - T S\,]$$

:::{figure} ./figs/Leg1.png
:width: 300px
:align: center

Draw a line (red line) through the origin with the same slope, $E=TS$. Then $F=E-TS$ is the $E$-coordinate of the yellow dot minus that of the red dot. This implies that $F$ is the minimum of the (signed) distance, measured along the $E$-axis, between the curve $E(S)$ and the line $E=TS$.
:::

## Thermo quiz

:::{dropdown} **Ten questions to test yourself**

1. Give an example of a process in which a system is not heated, but its temperature increases. Also give an example of a process in which a system is heated, but its temperature is unchanged.

2. Which states are in an equilibrium state, a time-dependent non-equilibrium state, or a time-independent but still non-equilibrium state (e.g., steady state)? Explain your reasoning. Sometimes, the state is not a true steady or equilibrium state but close to one. Discuss how it can be treated as a steady or equilibrium state.
    - a cup of hot tea, sitting on the table while cooling down
    - the wine in a bottle that is stored in a wine cellar
    - the sun
    - the atmosphere of the earth
    - electrons in the wiring of a flashlight switched off
    - electrons in the wiring of a flashlight switched on
3. What is meant by a constraint in thermodynamics, and why can its removal never decrease the entropy?
4. What is a quasi-static process in thermodynamics, and how is this idealization used for computing changes in thermodynamic variables?
5. What is the difference between the fundamental equation in thermodynamics, $S(E,V,N)$, and a state equation $P(V,N,T)$, e.g. $PV=NRT$ for the ideal gas?
6. Why does the entropy tend to its maximum value during a spontaneous transformation of a system?
7. Why do we introduce free energies of various kinds? Explain why free energy minimization is equivalent to total entropy maximization.
8. Can the entropy of a part of a total system decrease? Give some examples.
9. Does the entropy change depend on the path between two equilibrium states?
10. How is the adiabatic process different from the quasistatic and reversible process?
:::

## Takeaways

- The work needed to change a system at constant temperature is at least the reversible work, and the reversible work is a change of a state function: $W \geq W_{rev} = \Delta F$, with $F = E - TS$.
- At fixed $T$ and $V$ no work is done, so $dF \leq 0$: equilibrium is the **minimum of the free energy**. This is the entropy maximization of system plus reservoir, written for the system alone.
- A **Legendre transform** trades an extensive variable for its conjugate intensive one, $\Phi = E - \sum_i f_i X_i$, which gives $H$, $F$, $G$ and $\Omega$ from $E$ without losing information.
- Geometrically, the transform stores a convex curve as its family of tangents: the slope is the new variable, and the intercept is the new potential.

## Problems

### Problem 1: Legendre transforms and free energy calculations

- Use Legendre transforms to go from $E(S, V, N)$ to $F(T, V, N)$ and to $G(T, p, N)$.

- 1 mole of an ideal gas at 300 K is quasistatically and isothermally compressed from 5 to 25 atm. Find $\Delta F$ and $\Delta G$.
