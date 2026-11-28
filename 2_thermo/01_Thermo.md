# Review of thermodynamics principles

[Slides for this lecture](https://dpotoyan.github.io/Statmech4ChemBio/slides/2_thermo/01_Thermo.html)

:::{admonition} **What you will learn**

- **Thermodynamics** is an exact **phenomenological theory** that describes changes in material systems in **equilibrium**. "Phenomenological" means that macroscopic phenomena are defined in terms of a few observable and measurable variables, without reference to microscopic details.
- **Extensive variables** are additive quantities, such as energy, volume, and the number of moles, that completely define the **thermodynamic space**.
- **Intensive variables** are size-independent quantities such as temperature, pressure and magnetic field. They are derived from the extensive variables and offer a convenient description of a system under constant external conditions.
- The central goal of thermodynamics is calculating transformations in thermodynamic space by constructing **quasi-static paths** which obey the **fundamental laws**.
- The **first law** expresses the conservation of energy.
- The **second law** determines the direction of spontaneous processes. It implies that thermodynamic space is foliated into adiabatic surfaces of constant entropy.

:::

## Thermodynamic variables and equilibrium

### Extensive vs Intensive variables

- **Extensive variables depend on system size.** These are the fundamental variables that uniquely define the equilibrium states. Examples are $V, N, E, S$.
- **Intensive variables are size independent.** These are derived from the extensive ones and come in conjugate pairs with them, e.g. $V$–$P$, $N$–$\mu$ and $S$–$T$.
- **Intensive variables do not have the same fundamental status as extensive variables**, because they do not always uniquely describe the state of matter in equilibrium.
    - For example, a glass of water with and without an ice cube can be at 1 atm and 0 °C, whereas its energy, entropy and volume will differ.

::::{admonition} **Exercise: Extensivity of Energy**
:class: note dropdown

- For volume, it may be straightforward to explain why it is extensive. But why is energy an extensive quantity, $E= E_1 + E_2$, for a system with $N$ interacting particles?
- Does extensivity of energy always hold? Think of two molecules, ten, thousands, Avogadro's number.

:::{dropdown} **Solution**

- The additivity of energy holds if we assume pairwise interactions between particles with an interaction potential decaying with distance faster than $r^{-3}$ in 3D, so that surface interactions become negligible. For instance, if we divide a glass of water into two parts, the total energy is, to a good approximation, the sum of the two halves. But notice that for microscopic quantities, like a handful of molecules, this is no longer true.
:::

::::

### Equilibrium and thermodynamic space

:::{figure} ./figs/adiabat.png
:width: 300px
:align: center

A and B are equilibrium states. A quasistatic process connecting A and B lies in the thermodynamic space. A process from A to B need not be quasistatic, and most such processes are outside the thermodynamic space (broken curve).
:::

- **Equilibrium** refers to a state of matter which is unchanging. There are no macroscopic fluxes or flows of energy or matter.
- The state of equilibrium is defined relative to the **observation time**! A glass of water on the table is in equilibrium on the time scale of minutes but out of equilibrium on the scale of days, because the water evaporates, changing the thermodynamic state of the glass.
- Equilibrium is represented as a point in the **thermodynamic space** $E(X_1, X_2, ...)$, where the $X_i$ are extensive variables.
    - These coordinates have **unique** and well-defined values for each equilibrium state, irrespective of how the state was created.
    - Intensive variables (temperature, pressure, etc.) become ill-defined if the system is not in equilibrium.
    - Functions like the energy $E$ are called **state functions**. Their changes are given by differences between the initial and final states only, $\Delta E =E_f -E_i$.
    - Quantities such as work $W$ or heat $Q$, on the other hand, are **path dependent**. They characterize the way energy is transferred to the system, not the equilibrium states!

### Fundamental equation of thermodynamics

:::{important} **Fundamental Equation of Thermodynamics**

$$E(X_1, X_2, ...)$$

- The energy $E({\bf X})$ as a function of all of the **extensive variables** ${\bf X} = X_1, X_2, ...$ describing the system.

:::

- **Transformations between equilibrium states** are the central task of thermodynamics. Knowing the fundamental equation, one can predict the equilibrium state B which results from the equilibrium state A through a spontaneous transformation upon removal of a **constraint**, e.g. computing $\Delta E = E_B - E_A$ for the expansion of a box.
- **A quasi-static path is a dense succession of equilibrium states** that connects A with B in the space of extensive variables. It is constructed to compute changes in thermodynamic variables between A and B. The quasistatic process ensures that the system does not deviate from equilibrium during the transformation.
- **Reversible transformations** can go forward or backward without any change in the environment. This necessitates the introduction of entropy, which differentiates reversible from irreversible changes.
- **A quasistatic path may or may not be reversible.** Just because a process is infinitely slow and locally in equilibrium does not make it reversible. For instance, poking a small hole in a container and letting the molecules out one at a time, very slowly, does not make the process reversible.

## First Law

:::{important} **First Law of Thermodynamics**

$$dE = \delta Q +\delta W$$

- $\delta Q$ and $\delta W$ are **inexact differentials**. This means that the work done to go from A to B depends on the path from A to B.
- $dE$ is an **exact differential**. This means that the energy difference between states A and B is the same regardless of the path one takes.
:::

**Note on signs**

- By convention the sign of work or heat is positive if energy is transferred to the system and negative if the system loses energy. Think about signs from the perspective of the system under study.
- If an engine does work against an external pressure $p$ then $\delta W= -p\,dV$. The work is negative for an expanding volume, $dV>0$, and positive for a contracting one, $dV<0$.
- If the system is absorbing heat from the environment (heating up), $\delta Q>0$. If the system is being refrigerated, $\delta Q<0$.

**Adiabatic change, $\delta Q=0$**

$$dE = \delta W$$

**No work, $\delta W=0$**

$$dE = \delta Q$$

## Second Law

### Adiabatic Processes

:::{figure} ./figs/plank.png
:width: 400px
:align: center

With the work coordinates $X_1, X_2$ back at their initial values, an adiabatic process cannot take the system from a state B to a state A of lower energy.
:::

:::{important} **Planck's Formulation of the Second Law**

For any **adiabatic** process in which all **work coordinates return to their initial values** (i.e. an adiabatic cyclic process), the energy of a thermally isolated system **cannot decrease**:

$$
\Delta E \geq 0
$$

:::

- Intuitively, this means that purely mechanical manipulation of an isolated system can only add energy to it, for example through friction or dissipation. It is impossible to extract energy from a closed system by mechanical means alone without producing a net change in the environment.
- As a consequence, **not all paths in thermodynamic state space are accessible**. One cannot, in general, move freely between arbitrary states using adiabatic processes alone. This restriction suggests the existence of a deeper organizing principle, potentially a new state variable, governing adiabatic accessibility.

:::{figure} ./figs/Adiabats.png
:width: 300px
:align: center

Let $Q$ be a state on a vertical line $L$, along which motion is possible by **heat exchange alone**, that can be reached from a state $P$ by an **adiabatic and quasistatic** process. If another state $A$ on $L$ were also adiabatically reachable from $P$, one could construct an adiabatic cycle that decreases the system's energy, violating Planck's principle. Hence, only a single point $Q$ on $L$ is adiabatically accessible from $P$.
:::

:::{figure} ./figs/NO1.png
:width: 200px
:align: center

If two adiabatic curves were to cross or touch, one could trace a closed adiabatic cycle in either direction. This would again permit a decrease of energy in an isolated system, contradicting Planck's formulation of the Second Law.
:::

- These arguments imply that **adiabatic curves (or surfaces) cannot intersect**. If they did, one could design a cyclic mechanical process that lowers the system's energy, in direct violation of the Second Law.
- Therefore, thermodynamic state space is **foliated by non-intersecting adiabats**. Each adiabat defines a class of states that are mutually accessible by **reversible adiabatic** processes.
- This geometric structure motivates the introduction of an extensive state variable, the **entropy** $S$, which is:
  - **constant along each adiabat**, and
  - **monotonically increasing** when moving between different adiabats at fixed work coordinates.

:::{important} **Second Law for Adiabatic Processes**

For any adiabatic process,

$$
\Delta S \geq 0
$$

with equality holding only for **reversible adiabatic** transformations.

:::

- The entropy formulation of the Second Law is **more general** than Planck's statement: it applies not only to adiabatic processes, but also to **non-adiabatic transformations** involving heat exchange.

### Reversible Heat Exchange

- Moving from one adiabat to another **cannot be achieved by mechanical work alone**; it requires the exchange of heat with the surroundings.
- Along a **reversible** path, entropy changes are directly associated with heat flow. In contrast, entropy remains constant or increases during adiabatic processes.

For a reversible heat exchange,

$$
dS = \left( \frac{\partial S}{\partial E} \right)_X dE = \frac{\delta Q_{rev}}{T}
$$

where the partial derivative is taken at fixed work coordinates $X$.

- The proportionality factor relating reversible heat input to entropy change defines the **temperature**:

$$
T \equiv \left( \frac{\partial S}{\partial E} \right)_{X}^{-1}
$$

- Since mechanical manipulation alone does not move the system to a lower adiabat, entropy can be reduced **only** by removing heat from the system:

$$
\delta Q < 0 \quad \Rightarrow \quad dS < 0
$$

### System + reservoir

- For a **general non-adiabatic process** in which a system is in contact with an infinitely large thermal reservoir (heat bath), the Second Law applies to the **combined system + reservoir**:

$$
dS + dS_r \geq 0
$$

- For an ideal reservoir, the entropy change arises solely from heat exchange. Since $\delta Q_r = -\delta Q$,

$$
dS_r = \frac{\delta Q_r}{T} = -\frac{\delta Q}{T}
$$

:::{important} **Second Law of Thermodynamics**

$$
dS \geq \frac{\delta Q}{T}
$$

:::

### Understanding the Inequality

- **Irreversibility and entropy production.** The strict inequality

  $$
  dS > \frac{\delta Q}{T}
  $$

  reflects **internal entropy production** due to irreversible processes such as friction and viscosity in fluids, turbulence, non-equilibrium chemical reactions, and unrestrained (free) expansion.

- **Reversible heat transfer.** The equality

  $$
  dS = \frac{\delta Q}{T}
  $$

  holds only when the system remains in **thermal equilibrium** with its surroundings and heat is exchanged across an **infinitesimal temperature difference**.

- **Equilibrium condition.** At equilibrium, entropy is **maximized**,

  $$
  dS = 0
  $$

  and no spontaneous macroscopic changes occur.

:::{note} **Exercise: Bending an elastic sheet**

- Consider an elastic sheet that you bend slowly by doing some work on it. To a good approximation the bending is reversible, hence $\Delta S=0$, and adiabatic, so $Q=0$.
- When you release the sheet it rapidly snaps back. No heat was exchanged with the environment at that instant, so the process is adiabatic, $Q=0$, and no work was done, so $W=0$. Yet the process is irreversible, hence $\Delta S>0$. Explain what happened.

:::

## Gibbs Relation

- The **internal energy** of a thermodynamic system can be expressed as a function of its **extensive variables**: entropy $S$, volume $V$, and number of particles $N$:

$$
E = E(S, V, N).
$$

- Taking the **total differential** of $E$, we obtain:

$$
dE = \left(\frac{\partial E}{\partial S} \right)_{V,N} dS + \left(\frac{\partial E}{\partial V} \right)_{S,N} dV + \left(\frac{\partial E}{\partial N} \right)_{S,V} dN.
$$

- We identify the **intensive variables** conjugate to the extensive variables: the **temperature** $T$, the **pressure** $P$ and the **chemical potential** $\mu$

$$
T = \left(\frac{\partial E}{\partial S} \right)_{V,N}, \qquad
P = -\left(\frac{\partial E}{\partial V} \right)_{S,N}, \qquad
\mu = \left(\frac{\partial E}{\partial N} \right)_{S,V}
$$

The **first law of thermodynamics** can then be written in its fundamental form, expressing how changes in entropy, volume, and particle number contribute to changes in energy.

:::{important} **Gibbs Relation**

$$
dE = TdS - PdV + \mu dN.
$$

:::

::::{note} **Example: Fundamental equation of ideal gas**

Consider an ideal gas in a container that is in a state of equilibrium and is therefore described by the fundamental equation $E(S, N, V)$ or $S(E, N, V)$.

- Using the ideal gas relation $PV=Nk_B T$ for a monoatomic gas, derive an expression for the entropy.

:::{dropdown} **Solution**

$$dS = \frac{1}{T}dE + \frac{P}{T}dV$$

- $E = \frac{3}{2}Nk_B T$ and $PV = Nk_BT$ for a monoatomic gas

$$dS = \frac{3Nk_B}{2E}dE + \frac{Nk_B}{V}dV$$

$$S(E,V,N) = \frac{3}{2}Nk_B \log \frac{E}{N} +Nk_B \log \frac{V}{N} + const$$
:::

::::

:::{admonition} **Exercise: doubling of Volume**

Consider the sudden doubling of the volume of one mole of an ideal gas in a container.

- Using the information-theoretical view of entropy, compute how much the entropy of the system changes as a result of the sudden doubling.
- Using the expression for entropy, derive how much the entropy of the system changes as a result of the sudden doubling.
- Is the adiabatic expansion of the gas due to volume doubling reversible or irreversible?
- Think about a quasistatic path for this process.

:::

### Gibbs Duhem relation

- The extensivity property implies linear scaling with respect to the extensive variables. In other words, extensive variables are additive quantities.

$$
E(\lambda S,\lambda V,\lambda N) = \lambda E(S,V,N)
$$

- Differentiating with respect to $\lambda$ with the chain rule, and then setting $\lambda = 1$, we get a linear relationship between the extensive variables that does not involve any differentials:

$$
E(S, V, N) = \frac{\partial E(\lambda S, \lambda V, \lambda N)}{\partial \lambda} =  \Big(\frac{\partial E}{\partial (\lambda S)} \Big)_{V,N}S+ \Big(\frac{\partial E}{\partial  (\lambda V)} \Big)_{S,N}V+\Big(\frac{\partial E}{\partial  (\lambda N)} \Big)_{S,V}N
$$

:::{important} **Euler Relation**

$$E = TS -PV +\mu N$$

:::

- When we take the differential of the Euler relation and compare it with the Gibbs relation, we end up with an equation in which the independent variables are the intensive ones:

:::{important} **Gibbs Duhem relation**

$$SdT-VdP+Nd\mu =0$$

:::

## Entropy Maximization Principle

- When we release a constraint in an adiabatic system the extensive coordinates $X_i$ change. This spontaneous change must always lead to an increase in entropy, $\Delta S \geq 0$.
- Entropy can increase until it reaches its maximum possible value, after which no further change is possible.
- The change in the system entropy $\delta S$ due to any change or perturbation therefore tells us that
    - if $\delta S>0$, the system **spontaneously evolves**;
    - if $\delta S < 0$, the system is **thermodynamically stable** (any change away from the maximum leads to a decrease of entropy).
- Therefore the second law gives us a variational principle in terms of entropy for finding the stable equilibrium states of an adiabatic system.

:::{important} **Entropy Maximization Principle**

- The state of equilibrium is found via **entropy maximization** over the unconstrained variables ${\bf X}=X_1, X_2, ...$

$$
\max_{\bf X} S(E, {\bf X}) \rightarrow X^{eq}_1, X^{eq}_2,...
$$

:::

### Thermodynamic Stability and Concavity of Entropy

- Let us join two systems made of the same substance into a single system. The entropy maximization principle tells us that the entropy of the resulting compound system is given by

$$S(E, X) = \max\,[S(E_1, X_1) + S(E_2, X_2)]$$

- where the maximum is taken over all the partitions of $E$ and $X$ (the collection of work coordinates) between the two systems, $E = E_1 + E_2$ and $X = X_1 + X_2$.
- With the aid of the extensivity, $S(\alpha E, \alpha X) = \alpha S(E, X)$, this implies

$$
S(\alpha E + (1-\alpha) E', \alpha V + (1-\alpha) V') \geq \alpha S(E, V) + (1-\alpha) S(E', V')
$$

- for any $\alpha \in  [0, 1]$. That is, $S$ is a concave function (its graph is convex upward) of all the thermodynamic coordinates.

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

### Thermodynamic stability and Heat Capacity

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

### Spontaneous Change and Partitioning of Extensive Variables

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
P_I = P_{II}
$$

- **Chemical potential drives particle partitioning**

$$
\mu_I = \mu_{II}
$$

:::

::::{admonition} **Example: find final energy partitioning**
:class: note dropdown

The fundamental equation for two systems $A$ and $B$, separated by an adiabatic wall (no heat flow allowed), is

$$S =  \left ( N V U \right )^{1/3}$$

- The total energy is $U_A + U_B = 80\ J$.
- The volume and mole number of system $A$ are $9 \times 10^{-6}\ m^3$ and $3$ mol respectively.
- The volume and mole number of system $B$ are $4 \times 10^{-6}\ m^3$ and $2$ mol respectively.

1. Plot the total entropy $S_A + S_B$ as a function of the energy distribution between the two systems, $X=U_A/(U_A + U_B)$.
2. If we enable heat flow between systems A and B a new equilibrium state will be established. What will $U_A$ and $U_B$ be in this new equilibrium state?

:::{dropdown} **Solution**

$$X = \frac{U_A}{U_A + U_B}$$

We know $U_A + U_B = 80$, therefore

$$ U_A = 80X,\hspace{20pt} U_B = 80(1 - X) $$

Plugging in $V_A$, $V_B$, $N_A$ and $N_B$ we get:

$$S(X) = S_A + S_B = \left(3 \times 9 \times 10^{-6} \times 80X \right)^{1/3} + \left(2 \times 4 \times 10^{-6} \times 80(1-X)\right)^{1/3} = 0.129X^{1/3} + 0.086(1-X)^{1/3}$$

- If we enable heat flow we have to seek the maximum of $S(X)$, which gives the value $X^{eq}$ of the energy partitioning between systems A and B. Setting $dS/dX = 0$ gives $\left(\frac{1-X}{X}\right)^{2/3} = \frac{0.086}{0.129} = \frac{2}{3}$, so $X^{eq} = 0.65$, that is $U_A = 51.8\ J$ and $U_B = 28.2\ J$.

:::

::::

## Appendix

:::{admonition} **Entropy and Efficiency of Heat Engines**
:class: tip dropdown

- Consider a heat engine that **absorbs heat** $Q_H$ from a hot reservoir, **performs work** $W$, and **rejects heat** $Q_C$ to a cold reservoir.
- Over one cycle the engine returns to its initial state, so its energy does not change. Using the **first law of thermodynamics**, we express this as:

$$
\Delta E = Q_H - Q_C - W = 0
$$

- Since the engine **does work on the surroundings**, it **loses energy**, meaning $W$ is **negative** from the system's perspective. To express the work as a positive quantity:

$$
|W| = |Q_H| - |Q_C|
$$

- The **efficiency** of the engine, defined as the fraction of the input heat converted into useful work, is:

$$
\eta = \frac{|W|}{|Q_H|} = 1 - \frac{|Q_C|}{|Q_H|}
$$

- The **second law of thermodynamics** states that the total entropy must **increase** or remain constant. The engine returns to its initial state, so only the reservoirs contribute:

$$
\Delta S_{\text{total}} = \Delta S_H + \Delta S_C \geq 0
$$

$$
\Delta S_H = -\frac{|Q_H|}{T_H}, \quad \Delta S_C = \frac{|Q_C|}{T_C}
\quad\Longrightarrow\quad
\frac{|Q_C|}{T_C} \geq \frac{|Q_H|}{T_H}
$$

- This inequality shows that an **irreversible engine** dissipates more heat to the cold reservoir, leading to a **lower work output**.
- Substituting this result into the efficiency expression yields the fundamental upper bound on efficiency:

$$
\eta \leq 1 - \frac{T_C}{T_H}
$$

- This is the **Carnot efficiency**, the **maximum possible efficiency** of any heat engine operating between two reservoirs at temperatures $T_H$ and $T_C$.

:::

## Takeaways

A practical summary of thermodynamic principles:

1. Thermodynamic variables are either **extensive or intensive.** The total amount of an extensive quantity of a compound system is the sum of the extensive quantities of the subsystems (additivity).
2. There is a state called an **equilibrium state**, which is described in terms of extensive thermodynamic coordinates $(E, X_1, X_2, ...)$, where $E$ is the internal energy and the $X_i$ are coordinates in thermodynamic space.
3. The conservation of energy: $dE = \delta Q + \delta W = \delta Q +\sum_i x_i\, d X_i$, where the variables appear in intensive–extensive "conjugate pairs" $(x, X)$ like $(−P,V)$ and $(\mu, N)$.
4. The thermodynamic space is foliated into $S = const$ (hyper)surfaces. For an adiabatic process with work only, $\Delta S < 0$ never happens; to reduce entropy we definitely need cooling.
5. A reversible heat transfer changes the entropy of the system by $dS=\frac{\delta Q}{T}$.
6. Thermodynamic calculations proceed by defining **a quasistatic process** for which the Gibbs relation holds: $dE = TdS -PdV+\mu dN+...$ Often it is convenient to write it as $dS= \frac{1}{T}dE + \frac{P}{T}dV -\frac{\mu}{T} dN$.

## Problems

### Problem 1 Fundamental equations

The following ten equations are purported to be fundamental equations for various thermodynamic systems. Five, however, are inconsistent with the basic postulates of a fundamental equation and are thus unphysical. For each, plot the relationship between $S$ and $U$ and identify the unacceptable five. $v_0$, $\theta$, and $R$ are all positive constants and, in the case of fractional exponents, the real positive root is to be implied.

1. $\ S = \left ( \frac{R^2}{v_0\theta} \right )^{1/3}\left ( NVU \right)^{1/3}$

2. $S = \left ( \frac{R}{\theta^2} \right )^{1/3}\left ( \frac{NU}{V} \right)^{2/3}$

3. $S = \left ( \frac{R}{\theta} \right )^{1/2}\left ( NU + \frac{R\theta V^2}{v_0^2} \right)^{1/2}$

4. $S = \left ( \frac{R^2\theta}{v_0^3} \right ) \frac{V^3}{NU}$

5. $S = \left ( \frac{R^3}{v_0\theta^2} \right )^{1/5}\left ( N^2U^2V \right)$

6. $S = NR \ln \left ( \frac{UV}{N^2 R \theta v_0}  \right )$

7. $S = \left ( \frac{NRU}{\theta} \right )^{1/2}\exp \left (-\frac{V^2}{2N^2v_0^2} \right )$

8. $S = \left ( \frac{NRU}{\theta} \right )^{1/2}\exp \left (-\frac{UV}{NR\theta v_0} \right )$

9. $U = \left ( \frac{NR\theta V}{v_0} \right ) \left ( 1+\frac{S}{NR} \right ) \exp \left (-S/NR \right)$

10. $U = \left ( \frac{v_0\theta}{R} \right ) \frac{S^2}{V} \exp\left ( S/NR \right)$

### Problem 2: Expansion of gas into the vacuum

1. As a general case of a gas expanding into the vacuum, use the Gibbs relation for $E$ to show that $\Big(\frac{\partial S}{\partial V}\Big)_E>0$. This would show that free adiabatic expansion is accompanied by an entropy increase and is hence an irreversible process.

2. Now consider a gas in a container with the energy described by the following equation: $E = 3/2NkT −N^2 V/a$

    - Plot $E$ as a function of $V$ for a few temperatures.

    - Suppose that the gas expands adiabatically into a vacuum. How will the energy and entropy of the system change, and what is the work done by the gas?

    - Initially, the gas occupies a volume $V_1$ at a temperature $T_1$. The gas then expands adiabatically into a vacuum to occupy a total volume $V_2$. What is the final temperature $T_2$ of the gas?

### Problem 3 Entropy of mixing two gases

Using the expression for an ideal gas, $S=Nk_B \log \frac{V}{N}$, calculate the entropy change resulting from removing a divider separating $N_A$ molecules of gas A occupying volume $V_A$ from $N_B$ molecules of gas B occupying volume $V_B$.

*Hints*

- The system overall is thermally insulated and the pressure and temperature are constant; hence, numbers and volumes are proportional, $N_A \sim V_A$, so you can express the entropy change entirely in terms of molar numbers or their fractions $x_A = N_A/(N_A+N_B)$.
- You need to first calculate the entropy change due to gas A expanding from volume $V_A$ to volume $V=V_A+V_B$, and the same for gas B. The total entropy change will be the sum of these two changes.

### Problem 4: Entropy of heating

1. 1 kg of water (specific heat = 4.2 kJ/(kg·K)) at $0\ ^\circ C$ is in contact with a $50\ ^\circ C$ heat bath, and eventually reaches $50\ ^\circ C$. What is the entropy change of the water? What is the increase of the entropy of this water plus the heat bath?

2. Imagine now that the water at $0\ ^\circ C$ is in contact with a $25\ ^\circ C$ heat bath. Then, after reaching thermal equilibrium, the water is subsequently put in contact with a $50\ ^\circ C$ heat bath until it reaches the final temperature $50\ ^\circ C$. What is the increase of the entropy of the water after it has been put in contact with the two heat baths? Compare the answer to the case of (1).

3. Show that in the two-step heating process, whatever the first heat bath temperature $T$ is between $0\ ^\circ C$ and $50\ ^\circ C$, the total change of entropy of the water plus heat baths is less than in the case of (1).
