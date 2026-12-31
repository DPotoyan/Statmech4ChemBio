---
kernelspec:
  name: python3
  display_name: Python 3
---

# Using the Partition Function

[Slides for this lecture](https://dpotoyan.github.io/Statmech4ChemBio/slides/3_ensembles/nvt.html)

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

- For **independent parts** the energies add and the partition function is a product: $Z = z^N$ for $N$ identical, localized units. Everything follows from the partition function $z$ of one unit.
- Every system of levels has a **characteristic temperature** $\theta = \varepsilon/k_B$, the level spacing in kelvin. Far below $\theta$ the system is frozen in its ground state. Far above it, many levels are populated.
- The **two-level system** has an upper-state population that rises to one half and a heat capacity with a peak near $0.4\,\theta$. Its entropy rises from 0 to $k_B\ln 2$.
- The **harmonic oscillator** has $z = e^{-\beta\hbar\omega/2}/(1 - e^{-\beta\hbar\omega})$. Its mean energy is $k_BT$ at high temperature, and at low temperature the vibration is frozen out and stops contributing to the heat capacity.
- The **Einstein solid** is $3N$ such oscillators. It explains why the heat capacity of a solid approaches $3Nk_B$ when it is warm and vanishes when it is cold.
- A **state** that is many microstates has its own partition function and its own free energy, $F_A = -k_BT\ln Z_A$. Populations of states are set by free energy differences, $p_B/p_A = e^{-\beta(F_B - F_A)}$.

:::

### A law that fails for diamond

In 1819 Dulong and Petit found that a mole of almost any solid element takes the same amount of heat to warm by one kelvin, about 25 J/K. Classical mechanics explains the number: each atom vibrates in three directions, each vibration holds $k_BT$ of energy, and $3N_Ak_B = 3R = 24.9$ J/(mol K).

```{code-cell} python
:tags: [hide-input]
# fig: nvt_dulong_petit
elements = ["Pb", "Au", "Ag", "Cu", "Al", "Si", "Be", "B", "C\n(diamond)"]
cp = [26.7, 25.4, 25.4, 24.4, 24.2, 19.8, 16.4, 11.1, 6.1]          # molar heat capacity at 298 K, J/(mol K)
fig, ax = plt.subplots(figsize=(8.6, 3.5))
ax.bar(range(len(cp)), cp, color=[TEAL] * 5 + [ORANGE] * 4, width=0.68)
ax.axhline(3 * 8.314, color=CARDINAL, lw=2, ls="--")
ax.text(8.45, 3 * 8.314 + 0.9, "$3R$", color=CARDINAL, fontsize=14, ha="right")
for i, c in enumerate(cp):
    ax.text(i, 1.0, f"{c:.1f}", ha="center", color="white", fontsize=12.5)
ax.set_xticks(range(len(cp))); ax.set_xticklabels(elements)
ax.set_ylabel("heat capacity at 298 K\n(J mol$^{-1}$ K$^{-1}$)"); ax.set_ylim(0, 30.5)
plt.show()
```

Fig. The molar heat capacity of nine solid elements at 298 K, with the classical value $3R$ (red, dashed). Teal: elements that obey the law of Dulong and Petit. Orange: elements that fall short.

- **Heavy, soft metals obey the law.** Lead, gold, silver, copper and aluminum are all within a few percent of $3R$.
- **Light, hard solids do not.** Diamond holds a quarter of the heat that the law predicts.
- **Cooling makes every solid fail.** Below about 100 K the heat capacity of copper drops too, and at the lowest temperatures all heat capacities vanish.

Classical physics has no explanation: an atom on a spring holds $k_BT$ whatever the spring. The explanation, given by Einstein in 1907, was one of the first successes of the quantum theory, and it is a short calculation with the partition function. This lecture asks:

- **How is $Z$ computed** for $10^{23}$ atoms?
- **What do discrete energy levels do** to the energy and the heat capacity?
- **What is the free energy of a state** such as a conformer, which is not one microstate but many?

### Independent parts: $Z$ factorizes

Lecture 3.1 ended with a recipe: list the energies of the microstates, sum their Boltzmann factors, take the logarithm. For $N$ molecules the list has an astronomical number of entries. The sum can still be done when the molecules do not interact, because then the energy of a microstate is a sum of the energies of its parts, and the exponential of a sum is a product. For two units with states $j$ and $k$:

$$
Z = \sum_{j}\sum_{k} e^{-\beta(\varepsilon_j + \varepsilon_k)} = \Big(\sum_j e^{-\beta\varepsilon_j}\Big)\Big(\sum_k e^{-\beta\varepsilon_k}\Big) = z^2
$$

:::{important} **Partition function of independent units**

$$
Z = z^N, \qquad z = \sum_j e^{-\beta\varepsilon_j} \qquad\Longrightarrow\qquad F = -Nk_BT\ln z
$$

- $z$: the partition function of one unit, a sum over its own states $j$ with energies $\varepsilon_j$.
- $N$: the number of identical, independent units, each at its own place: spins on a lattice, atoms in a crystal, binding sites on a surface.
- $\ln Z = N\ln z$, so the free energy, the energy and the entropy are $N$ times those of one unit.
- The probability that a given unit is in state $j$ is $p_j = e^{-\beta\varepsilon_j}/z$, whatever the others do.
:::

The condition "each at its own place" matters. Molecules of a gas can swap places without making a new microstate, and the count must be corrected for that. Lecture 3.3 does so. Until then the units are localized.

Independence is the same simplification as in Lecture 1.3: a sum of independent terms. There it made variances add. Here it makes $\ln Z$ add.

### The two-level system

The simplest unit has two states, a ground state of energy 0 and an excited state of energy $\varepsilon$: a spin in a magnetic field, a molecule with two conformers, an atom with a low-lying electronic state. Its **characteristic temperature** is $\theta = \varepsilon/k_B$, the gap expressed in kelvin.

:::{important} **Two-level system**

$$
z = 1 + e^{-\theta/T}, \qquad p_1 = \frac{1}{e^{\theta/T} + 1}, \qquad \langle\varepsilon\rangle = \varepsilon\,p_1
$$

$$
c = k_B\left(\frac{\theta}{T}\right)^{2}\frac{e^{\theta/T}}{\left(e^{\theta/T} + 1\right)^{2}}
$$

- $\theta = \varepsilon/k_B$: the characteristic temperature of the gap $\varepsilon$.
- $p_1$: the population of the upper state. $\langle\varepsilon\rangle$: the mean energy of one unit.
- $c = d\langle\varepsilon\rangle/dT$: the heat capacity of one unit. It is also $\varepsilon^2 p_1(1 - p_1)/k_BT^2$, the variance of the energy divided by $k_BT^2$.
- Spectroscopists give gaps in wavenumbers: 1 cm$^{-1}$ corresponds to 1.439 K and to 11.96 J/mol.
:::

```{code-cell} python
:tags: [hide-input]
# fig: nvt_two_level
t = np.linspace(0.02, 4, 500); x = 1 / t                    # t = T / theta
p1 = 1 / (np.exp(x) + 1)
c = x**2 * np.exp(x) / (np.exp(x) + 1)**2
s = np.log(1 + np.exp(-x)) + x * p1                         # entropy / k_B = ln z + <e>/kT
fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"wspace": 0.28})
ax.plot(t, 1 - p1, color=TEAL); ax.plot(t, p1, color=ORANGE)
ax.axhline(0.5, color=GRAY, lw=1.2, ls="--", zorder=0)
ax.text(2.6, 0.67, "ground state", color=TEAL, fontsize=13); ax.text(2.6, 0.29, "excited state", color=ORANGE, fontsize=13)
ax.set_xlabel(r"temperature, $T/\theta$"); ax.set_ylabel("population"); ax.set_xlim(0, 4); ax.set_ylim(0, 1.03)

bx.plot(t, c, color=CARDINAL); bx.plot(t, s, color=PURPLE)
bx.axhline(np.log(2), color=GRAY, lw=1.2, ls="--", zorder=0)
bx.text(3.95, np.log(2) + 0.025, r"$\ln 2$", fontsize=13, ha="right")
bx.text(0.75, 0.31, r"heat capacity, $c/k_B$", color=CARDINAL, fontsize=13)
bx.text(2.0, 0.55, r"entropy, $s/k_B$", color=PURPLE, fontsize=13)
bx.set_xlabel(r"temperature, $T/\theta$"); bx.set_ylabel(r"in units of $k_B$"); bx.set_xlim(0, 4); bx.set_ylim(0, 0.78)
plt.show()
```

Fig. A two-level system against the temperature in units of $\theta = \varepsilon/k_B$. Left: the populations of the two states. Right: the heat capacity (red) and the entropy (purple) of one unit.

- **Below $\theta/5$ nothing happens.** The excited state is empty, the energy and the entropy are zero, and so is the heat capacity. The system is **frozen**.
- **The heat capacity peaks near $0.42\,\theta$**, at $0.44\,k_B$, where the populations change fastest. This is called a **Schottky anomaly**, and finding one in a measured heat capacity reveals a gap.
- **At high temperature the populations level off at one half** and the heat capacity falls back to zero: a system with a highest level cannot keep absorbing energy. The entropy has reached $k_B\ln 2$, one bit per unit.

:::{note} **Example: the two electronic levels of NO**

Nitric oxide has an unpaired electron, and its electronic ground state is split by spin-orbit coupling into two levels 121 cm$^{-1}$ apart, each of them doubly degenerate. What fraction of NO molecules is in the upper level at 298 K, and at what temperature does this gap show in the heat capacity?

**Solution.** $\theta = 121\times 1.439 = 174$ K. The two levels have the same degeneracy, which cancels in the populations, so this is a two-level system with $\theta/T = 0.585$:

$$
p_1 = \frac{1}{e^{0.585} + 1} = 0.36
$$

The electronic heat capacity peaks at $0.42\,\theta = 73$ K, with a height of $0.44\,R = 3.7$ J/(mol K). At 298 K it has faded to $0.08\,R = 0.65$ J/(mol K), and it is still measurable: the heat capacity $C_p$ of NO gas is 29.9 J/(mol K), above the $\tfrac{7}{2}R = 29.1$ J/(mol K) of translation and rotation, and the electronic levels account for most of the excess.
:::

The widget shows the populations as bars on the ladder of levels, with the heat capacity next to it. Slide the temperature through $\theta$, then switch to the other ladders.

```{anywidget} ../widgets/boltzmann_levels.mjs
{"system": "two", "T": 1}
```

- **Two levels:** the bars approach equal heights and never cross. The heat capacity rises, peaks and falls.
- **The oscillator:** new levels keep coming into reach, and the heat capacity rises to a plateau and stays there.
- **The plateau is the classical value.** The next section finds it.

### The harmonic oscillator

A chemical bond, and an atom in a crystal, vibrates about its equilibrium position like a mass on a spring. Quantum mechanics gives such an oscillator of frequency $\omega$ an endless ladder of equally spaced levels, $\varepsilon_n = \hbar\omega\,(n + \tfrac{1}{2})$ with $n = 0, 1, 2, \dots$ Its partition function is a geometric series:

$$
z = \sum_{n=0}^{\infty} e^{-\beta\hbar\omega(n + 1/2)} = e^{-\beta\hbar\omega/2}\left(1 + e^{-\beta\hbar\omega} + e^{-2\beta\hbar\omega} + \dots\right) = \frac{e^{-\beta\hbar\omega/2}}{1 - e^{-\beta\hbar\omega}}
$$

:::{important} **Harmonic oscillator**

$$
z = \frac{e^{-\theta/2T}}{1 - e^{-\theta/T}}, \qquad \langle\varepsilon\rangle = \frac{\hbar\omega}{2} + \frac{\hbar\omega}{e^{\theta/T} - 1}
$$

$$
c = k_B\left(\frac{\theta}{T}\right)^{2}\frac{e^{\theta/T}}{\left(e^{\theta/T} - 1\right)^{2}}
$$

- $\theta = \hbar\omega/k_B$: the characteristic temperature of the vibration.
- $\hbar\omega/2$: the zero-point energy, present even at $T = 0$.
- $1/(e^{\theta/T} - 1)$: the mean number of quanta $\langle n\rangle$ in the oscillator, Planck's formula.
- $T \ll \theta$: $\langle n\rangle \approx e^{-\theta/T}$ and $c \to 0$. The vibration is frozen in its ground state.
- $T \gg \theta$: $\langle\varepsilon\rangle \to k_BT$ and $c \to k_B$, the classical values, with no trace of $\hbar$.
:::

```{code-cell} python
:tags: [hide-input]
# fig: nvt_oscillator
einstein = lambda x: x**2 * np.exp(-x) / np.expm1(-x)**2    # heat capacity of one oscillator, in units of k_B
fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"wspace": 0.28})
t = np.linspace(0.02, 2.5, 400)
ax.plot(t, t, color=GRAY, lw=1.6, ls="--")
ax.plot(t, 0.5 + 1 / np.expm1(1 / t), color=TEAL)
ax.text(1.05, 2.0, "classical, $k_BT$", fontsize=13, rotation=38)
ax.text(1.45, 1.1, r"quantum, $\langle\varepsilon\rangle$", color=TEAL, fontsize=13)
ax.annotate("zero-point energy", xy=(0.12, 0.47), xytext=(0.8, 0.24), color=TEAL, fontsize=12, va="center",
            arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.2))
ax.set_xlabel(r"temperature, $T/\theta$"); ax.set_ylabel(r"mean energy ($\hbar\omega$)"); ax.set_xlim(0, 2.5); ax.set_ylim(0, 2.8)

T = np.linspace(5, 1500, 500)
for name, theta, col, (tx, ty) in [("I$_2$, 308 K", 308, TEAL, (340, 1.04)), ("Cl$_2$, 805 K", 805, ORANGE, (700, 0.72)), ("N$_2$, 3374 K", 3374, PURPLE, (1010, 0.13))]:
    bx.plot(T, einstein(theta / T), color=col); bx.text(tx, ty, name, color=col, fontsize=13)
bx.axvline(298, color=GRAY, lw=1.2, ls=":", zorder=0); bx.text(312, 0.27, "298 K", fontsize=12)
bx.set_xlabel("temperature (K)"); bx.set_ylabel(r"vibrational heat capacity ($k_B$)"); bx.set_xlim(0, 1500); bx.set_ylim(0, 1.14)
plt.show()
```

Fig. Left: the mean energy of a quantum oscillator (teal) and the classical value $k_BT$ (gray, dashed). Right: the heat capacity of the vibration of three diatomic molecules, labeled with their characteristic temperatures.

- **At high temperature the quantum curve runs parallel to $k_BT$**: every added kelvin adds $k_B$ of energy, as classical mechanics says.
- **At low temperature the energy stays at the zero-point value.** The first excited level is out of reach, and warming the oscillator a little changes nothing.
- **At room temperature the stiff bond of N$_2$ is frozen and the soft bond of I$_2$ is nearly classical.** This is why the heat capacity $C_V$ of nitrogen gas is $\tfrac{5}{2}R$, with nothing from the vibration, a puzzle that classical physics could not solve.

:::{note} **Example: which molecules vibrate at room temperature?**

The characteristic temperatures of the vibrations of I$_2$ and N$_2$ are 308 K and 3374 K. For each, find the fraction of molecules that are vibrationally excited at 298 K and the vibrational heat capacity per mole.

**Solution.** The population of level $n$ is $p_n = e^{-n\theta/T}(1 - e^{-\theta/T})$, so the fraction in the ground state is $1 - e^{-\theta/T}$ and the fraction excited is $e^{-\theta/T}$.

- **I$_2$:** $\theta/T = 1.03$. Fraction excited: $e^{-1.03} = 0.36$. Heat capacity: $c = 0.92\,k_B$, or 7.6 J/(mol K).
- **N$_2$:** $\theta/T = 11.3$. Fraction excited: $e^{-11.3} = 1.2\times 10^{-5}$. Heat capacity: $c = 0.0016\,k_B$, or 0.013 J/(mol K).

One iodine molecule in three is vibrationally excited. In nitrogen it is one in eighty thousand, and the vibration is invisible in the heat capacity of air.
:::

:::{tip} **Going further: the classical limit and its first correction**
:class: dropdown

For $T \gg \theta$ the levels are closely spaced compared with $k_BT$, many are populated, and the sum over $n$ can be replaced by an integral ([Appendix B4](../appendix_b/04_quantum_statmech.md) does this for any Hamiltonian):

$$
z \approx \int_0^\infty e^{-\beta\hbar\omega n}\,dn = \frac{k_BT}{\hbar\omega} = \frac{T}{\theta}
$$

So $z$ counts the levels within reach of the thermal energy, about $T/\theta$ of them. Then $\ln z = -\ln\beta + \text{constant}$ and $\langle\varepsilon\rangle = -\partial\ln z/\partial\beta = 1/\beta = k_BT$: the spacing $\hbar\omega$ has dropped out. Any degree of freedom whose levels are dense on the scale of $k_BT$ behaves classically, and Lecture 3.3 shows that every quadratic term in a classical energy then holds $\tfrac{1}{2}k_BT$. An oscillator has two such terms, kinetic and potential.

The exact result shows how the classical limit is approached. With $x = \theta/T$ small,

$$
\frac{1}{e^{x} - 1} = \frac{1}{x} - \frac{1}{2} + \frac{x}{12} - \dots
$$

$$
\langle\varepsilon\rangle = k_BT\left[1 + \frac{1}{12}\left(\frac{\theta}{T}\right)^{2} - \dots\right]
$$

The $-\tfrac{1}{2}$ cancels the zero-point energy exactly, and the first quantum correction is of second order in $\theta/T$. At $T = \theta$ the classical energy is already right to within 8%.
:::

### The Einstein solid

Einstein's model of a solid is the simplest possible: each of the $N$ atoms vibrates about its lattice site in three directions, independently of its neighbors and with one frequency. That is $3N$ independent oscillators, so $Z = z^{3N}$, and the heat capacity is $3N$ times that of one oscillator.

:::{important} **Einstein solid**

$$
C_V = 3Nk_B\left(\frac{\theta_E}{T}\right)^{2}\frac{e^{\theta_E/T}}{\left(e^{\theta_E/T} - 1\right)^{2}}
$$

- $\theta_E = \hbar\omega/k_B$: the **Einstein temperature** of the solid, its one parameter.
- $T \gg \theta_E$: $C_V \to 3Nk_B$, which is $3R$ per mole, the law of Dulong and Petit.
- $T \ll \theta_E$: $C_V \to 0$, as observed for every solid.
- Stiff bonds and light atoms mean a high frequency and a high $\theta_E$: 1320 K for diamond, about 240 K for copper, about 70 K for lead.
:::

```{code-cell} python
:tags: [hide-input]
# fig: nvt_einstein
R = 8.314
fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"wspace": 0.28})
t = np.linspace(0.02, 2, 400)
ax.plot(t, einstein(1 / t), color=CARDINAL)
ax.axhline(1, color=GRAY, lw=1.2, ls="--", zorder=0)
ax.text(1.95, 1.03, "Dulong and Petit", fontsize=12.5, ha="right")
ax.text(0.52, 0.12, "frozen", fontsize=13, ha="center"); ax.text(1.5, 0.82, "classical", fontsize=13, ha="center")
ax.set_xlabel(r"temperature, $T/\theta_E$"); ax.set_ylabel(r"$C_V\,/\,3Nk_B$"); ax.set_xlim(0, 2); ax.set_ylim(0, 1.13)

T = np.linspace(5, 1200, 500)
solids = [("lead", 70, TEAL, 26.7, (25, 26.2)), ("copper", 240, ORANGE, 24.4, (360, 20.6)), ("diamond", 1320, PURPLE, 6.1, (640, 11.0))]
for name, theta, col, measured, (tx, ty) in solids:
    bx.plot(T, 3 * R * einstein(theta / T), color=col); bx.plot(298, measured, "o", color=col, ms=8, mec="black", mew=1)
    bx.text(tx, ty, name, color=col, fontsize=13)
bx.axhline(3 * R, color=GRAY, lw=1.2, ls="--", zorder=0)
bx.set_xlabel("temperature (K)"); bx.set_ylabel("heat capacity (J mol$^{-1}$ K$^{-1}$)"); bx.set_xlim(0, 1200); bx.set_ylim(0, 29)
plt.show()
```

Fig. Left: the heat capacity of an Einstein solid against the temperature in units of $\theta_E$. Right: the same curve for three solids with their Einstein temperatures, and their measured heat capacities at 298 K (circles). The dashed line is $3R$.

- **One curve for all solids.** They differ only in where room temperature falls on it: far to the right for lead, at the foot for diamond.
- **Diamond is a solid that is still cold at room temperature.** Its strong bonds and light atoms put $\theta_E$ at 1320 K, and at 298 K most of its vibrations are in their ground state.
- **Lead lies slightly above $3R$.** The measured value is at constant pressure, which adds a little, and real vibrations are not perfectly harmonic.

The model is too simple at very low temperature. Real heat capacities vanish as $T^3$, more slowly than the exponential of the Einstein solid, because a crystal has slow collective vibrations of long wavelength that a single frequency leaves out. The optional [Appendix B1](../appendix_b/01_quantum_stat.md) repairs this with the Debye model.

### The free energy of a state

A chemist's "state" is rarely one microstate. The gauche conformer of butane, the unfolded form of a protein, the liquid phase: each is a huge set of microstates. The probability of such a state $A$ is the sum of the Boltzmann probabilities of the microstates in it:

$$
p_A = \sum_{i\,\in A}\frac{e^{-\beta E_i}}{Z} = \frac{Z_A}{Z}, \qquad Z_A = \sum_{i\,\in A} e^{-\beta E_i}
$$

$Z_A$ is a partition function restricted to $A$, and its logarithm is the free energy of the state.

:::{important} **Free energy of a state**

$$
F_A = -k_BT\ln Z_A, \qquad \frac{p_B}{p_A} = e^{-\beta\,(F_B - F_A)}
$$

- $Z_A$: the sum of Boltzmann factors over the microstates that make up state $A$.
- $F_A = E_A - TS_A$: the free energy of the state. It contains the entropy of all the microstates inside it.
- **Microstates are weighted by their energy, states by their free energy.**
- For a continuous coordinate $x$, such as a distance or an angle, with probability density $p(x)$: $F(x) = -k_BT\ln p(x) + \text{constant}$, the **free energy profile** along $x$.
:::

This is the equilibrium constant of chemistry. For two states $A$ and $B$ that interconvert, $K = p_B/p_A = e^{-\Delta F/k_BT}$, the relation $\Delta G^\circ = -RT\ln K$ of Lecture 2.3, now with a recipe for computing it. The free energy difference has an energy part and an entropy part, and they can favor different states.

```{code-cell} python
:tags: [hide-input]
# fig: nvt_free_energy
RT298 = 8.314e-3 * 298
x = np.linspace(-2.2, 3.4, 2000)
U = -12.0 * np.exp(-(x + 1.0)**2 / (2 * 0.18**2)) - 7.0 * np.exp(-(x - 1.3)**2 / (2 * 0.72**2))     # kJ/mol
inB = x > -0.35                                                # the dividing point between the two wells

def populations(T):
    w = np.exp(-(U - U.min()) / (8.314e-3 * T))
    return w / np.trapezoid(w, x), np.trapezoid(w[inB], x[inB]) / np.trapezoid(w, x)

fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.9), gridspec_kw={"wspace": 0.3})
ax.plot(x, U, color="black", lw=2)
base = -21.0                                                   # the densities are drawn below the energy curve
for T, col in [(200, TEAL), (500, ORANGE)]:
    dens, _ = populations(T)
    ax.fill_between(x, base, base + 1.7 * dens, color=col, alpha=0.35, lw=0)
    ax.plot(x, base + 1.7 * dens, color=col, lw=1.8)
ax.text(-0.72, -15.6, "$p(x)$ at 200 K", color=TEAL, fontsize=13)
ax.text(1.3, -19.2, "$p(x)$ at 500 K", color=ORANGE, fontsize=13, ha="center")
ax.text(-1.0, 1.0, "$A$", fontsize=15, ha="center"); ax.text(1.3, 1.0, "$B$", fontsize=15, ha="center")
ax.text(3.3, -2.6, "$U(x)$", fontsize=13, ha="right")
ax.set_yticks([-12, -8, -4, 0])
ax.set_xlabel("coordinate, $x$"); ax.set_ylabel("energy (kJ/mol)"); ax.set_xlim(-2.2, 3.4); ax.set_ylim(base, 2.8)

Ts = np.linspace(100, 700, 200)
pB = np.array([populations(T)[1] for T in Ts])
bx.plot(Ts, pB, color=ORANGE); bx.plot(Ts, 1 - pB, color=TEAL)
Tstar = Ts[np.argmin(abs(pB - 0.5))]
bx.axvline(Tstar, color=GRAY, lw=1.2, ls="--", zorder=0)
bx.text(Tstar + 12, 0.04, rf"$F_A = F_B$ at {Tstar:.0f} K", fontsize=12.5)
bx.text(560, 0.80, "$B$, broad", color=ORANGE, fontsize=13); bx.text(560, 0.17, "$A$, deep", color=TEAL, fontsize=13)
bx.set_xlabel("temperature (K)"); bx.set_ylabel("population"); bx.set_xlim(100, 700); bx.set_ylim(0, 1.03)
plt.show()
```

Fig. A molecule with two conformers along a coordinate $x$: $A$ is a deep, narrow well and $B$ a shallower, broad one. Left: the energy $U(x)$ (black) and the probability density of $x$ at 200 K (teal) and at 500 K (orange). Right: the populations of the two states against temperature.

- **At low temperature the deep well wins.** Energy decides, and the molecule sits at the bottom of $A$.
- **At high temperature the broad well wins.** $B$ offers many more positions at a modest cost in energy: its entropy is larger, and $-TS$ grows with $T$.
- **The populations cross where the free energies are equal**, not where the energies are. The lowest point of $U(x)$ is in $A$ at every temperature.

:::{note} **Example: a broad state against a deep one**

Conformer $B$ of a molecule lies 5.0 kJ/mol above conformer $A$, and its well is four times as wide. Treat the width as a number of equally accessible positions. Find $p_B/p_A$ at 298 K, the free energy difference, and the temperature at which the two are equally populated.

**Solution.** Each state has a partition function equal to its number of positions times one Boltzmann factor, so

$$
\frac{p_B}{p_A} = \frac{Z_B}{Z_A} = 4\,e^{-\Delta E/RT} = 4\,e^{-5.0/2.48} = 4\times 0.133 = 0.53
$$

$$
\Delta F = \Delta E - T\Delta S = 5.0 - 2.48\ln 4 = 5.0 - 3.4 = +1.6\ \text{kJ/mol}
$$

The entropy of $B$ is larger by $R\ln 4 = 11.5$ J/(mol K), which recovers two thirds of its energy penalty at room temperature. The populations are equal when $\Delta F = 0$, at $T = \Delta E/(R\ln 4) = 434$ K. Above that, the higher-energy conformer is the more populated one.
:::

:::{tip} **Going further: the entropy of a well**
:class: dropdown

The "number of positions" of a well can be made precise. Near its minimum at $x_A$ a well is a parabola, $U(x) \approx U_A + \tfrac{1}{2}\kappa_A(x - x_A)^2$, with $\kappa_A$ its curvature. The classical partition function of the state is an integral over the positions in the well, and with this $U$ it is a Gaussian integral (Lecture 1.2):

$$
Z_A \;\propto\; \int e^{-\beta U(x)}\,dx = e^{-\beta U_A}\sqrt{\frac{2\pi k_BT}{\kappa_A}}
$$

The square root is the width of the region that the molecule explores at temperature $T$: the thermal spread of a spring of stiffness $\kappa_A$ is $\sqrt{k_BT/\kappa_A}$ (Lecture 1.2). Taking the logarithm,

$$
F_A = U_A - \frac{k_BT}{2}\ln\frac{2\pi k_BT}{\kappa_A} + \text{constant}
$$

The first term is the energy at the bottom of the well. The second is $-TS_A$: a soft well, with small $\kappa_A$, has a large entropy. For two wells,

$$
\frac{p_B}{p_A} = \sqrt{\frac{\kappa_A}{\kappa_B}}\;e^{-\beta(U_B - U_A)}
$$

so a well that is four times as wide has a curvature sixteen times smaller. In many dimensions each soft direction contributes such a factor, and the product of the frequencies of all the vibrations replaces the single ratio. This is how the entropy of a conformer, of a ligand in its binding site, or of a transition state is estimated from the vibrational frequencies of a molecule.
:::

:::{tip} **Going further: free energy profiles are rate functions**
:class: dropdown

The relation $p(x) = e^{-\beta[F(x) - F]}$, with $F = -k_BT\ln Z$ the free energy of the whole system, has the form that Lecture 1.3 met for rare events. Let $x$ be an average over the $N$ parts of a large system: the fraction of spins that point up, the density in a region, the fraction of residues that are helical. Then the restricted partition function is exponential in $N$, the free energy $F(x) = N f(x)$ is extensive, and

$$
p(x) \approx e^{-N\beta\,[\,f(x) - f_{\min}\,]}
$$

This is a large deviation principle ([Appendix A6](../appendix_a/a6_large_deviations.md)), with the rate function $I(x) = \beta[f(x) - f_{\min}]$.

- **Its minimum is the equilibrium state**, the law of large numbers. A macroscopic system is found at the minimum of the free energy because every other value of $x$ is exponentially unlikely in $N$.
- **Its curvature at the minimum gives the Gaussian fluctuations** of $x$, the central limit theorem, and with them a response function, as for the energy in Lecture 3.1.
- **Its full shape gives the rare events**: the probability of a fluctuation that carries the system over a barrier between two minima falls as $e^{-N\beta\Delta f}$.

The sum over all values of $x$ rebuilds the full partition function, $Z = \sum_x e^{-\beta F(x)}$, and for large $N$ only the minimum counts: $F = \min_x F(x)$. This is the principle of minimum free energy of Lecture 2.2, obtained by Laplace's method. Module 4 builds the theory of phase transitions on such a function $f(x)$, with two minima that exchange stability.
:::

### Summary

:::{list-table}
:header-rows: 1
:widths: 22 38 40

* - idea
  - key equation
  - what it says
* - independent units
  - $Z = z^N, \quad F = -Nk_BT\ln z$
  - one unit's partition function is enough
* - two-level system
  - $p_1 = \dfrac{1}{e^{\theta/T} + 1}$
  - frozen below $\theta$, saturated above; heat capacity peak near $0.42\,\theta$
* - harmonic oscillator
  - $\langle\varepsilon\rangle = \dfrac{\hbar\omega}{2} + \dfrac{\hbar\omega}{e^{\theta/T} - 1}$
  - frozen for $T \ll \theta$, classical $k_BT$ for $T \gg \theta$
* - Einstein solid
  - $C_V = 3Nk_B\left(\dfrac{\theta_E}{T}\right)^{2}\dfrac{e^{\theta_E/T}}{(e^{\theta_E/T} - 1)^{2}}$
  - Dulong and Petit when warm, zero when cold
* - free energy of a state
  - $F_A = -k_BT\ln Z_A, \quad \dfrac{p_B}{p_A} = e^{-\beta(F_B - F_A)}$
  - states are weighted by free energy, not energy
:::

Lecture 3.3 turns to molecules that move: a gas, where positions and momenta are continuous and identical molecules can swap places.

### Problems

Problems 1 to 5 come with worked solutions. Problems 6 to 8 are for class and homework, without solutions.

#### Problem 1: A paramagnet

A crystal contains $N$ independent electron spins. In a magnetic field $B$ each spin has two states, with magnetic moment $+\mu_B$ along the field and energy $-\mu_BB$, or $-\mu_B$ and energy $+\mu_BB$, where $\mu_B = 9.27\times 10^{-24}$ J/T. (a) Find $z$. (b) Find the mean magnetic moment per spin, $\langle\mu\rangle$. (c) Find its form for weak fields. (d) Evaluate $\langle\mu\rangle/\mu_B$ in a field of 1 T at 298 K and at 1 K.

:::{admonition} **Solution**
:class: dropdown solution

(a) $z = e^{\beta\mu_BB} + e^{-\beta\mu_BB} = 2\cosh(\beta\mu_BB)$.

(b) $\langle\mu\rangle = \mu_B\,\dfrac{e^{\beta\mu_BB} - e^{-\beta\mu_BB}}{z} = \mu_B\tanh\!\left(\dfrac{\mu_BB}{k_BT}\right)$.

(c) For $\mu_BB \ll k_BT$, $\tanh x \approx x$ and $\langle\mu\rangle \approx \mu_B^2B/k_BT$: the magnetization is proportional to the field and inversely proportional to the temperature. This is **Curie's law**.

(d) At 298 K, $\mu_BB/k_BT = 9.27\times 10^{-24}/4.11\times 10^{-21} = 2.3\times 10^{-3}$, and $\langle\mu\rangle/\mu_B = 0.0023$: thermal agitation leaves the spins almost unaligned. At 1 K, $\mu_BB/k_BT = 0.67$ and $\langle\mu\rangle/\mu_B = \tanh 0.67 = 0.59$. Electron spin resonance, like NMR in Lecture 3.1, gains signal on cooling.
:::

#### Problem 2: Hot bands of carbon monoxide

The vibration of CO has $\theta = 3103$ K. (a) Find the ratio of the populations of the levels $n = 1$ and $n = 0$ at 298 K and at 1000 K. (b) An absorption line that starts from $n = 1$ is called a hot band. By what factor does its intensity, relative to the main line, grow between the two temperatures? (c) Find the vibrational heat capacity of CO at both temperatures, in units of $R$.

:::{admonition} **Solution**
:class: dropdown solution

(a) $p_1/p_0 = e^{-\theta/T}$: $e^{-10.4} = 3.0\times 10^{-5}$ at 298 K and $e^{-3.10} = 0.045$ at 1000 K.

(b) The relative intensity follows the population ratio and grows by a factor $0.045/3.0\times 10^{-5} = 1500$. Hot bands are invisible in a room-temperature spectrum and prominent in a flame, which is how flame temperatures are measured.

(c) $c/k_B = x^2e^x/(e^x - 1)^2$ with $x = \theta/T$. At 298 K, $x = 10.4$ and $c = 0.0033\,R$. At 1000 K, $x = 3.10$ and $c = 9.63\times 0.0450/(0.955)^2 = 0.47\,R$. The vibration, frozen at room temperature, carries half of its classical heat capacity at 1000 K.
:::

#### Problem 3: Finding a gap from a heat capacity

(a) Show that the heat capacity of a two-level system is largest where $x\tanh(x/2) = 2$ with $x = \theta/T$, and solve for $x$ numerically. (b) Find the height of the peak. (c) A salt shows a heat capacity peak at 2.0 K on top of a smooth background. What is the energy gap of its magnetic ions, in kelvin and in cm$^{-1}$?

:::{admonition} **Solution**
:class: dropdown solution

(a) With $c/k_B = x^2e^x/(e^x + 1)^2$, take the logarithm and differentiate with respect to $x$: $2/x + 1 - 2e^x/(e^x + 1) = 0$. Since $1 - 2e^x/(e^x + 1) = -\tanh(x/2)$, the condition is $x\tanh(x/2) = 2$. Its solution is $x = 2.40$, so the peak is at $T = \theta/2.40 = 0.417\,\theta$.

(b) $c_{\max} = (2.40)^2e^{2.40}/(e^{2.40} + 1)^2\,k_B = 0.439\,k_B$, or 3.65 J/K per mole of two-level units, whatever the gap.

(c) $\theta = 2.40\times 2.0 = 4.8$ K, which is $4.8/1.439 = 3.3$ cm$^{-1}$. The position of the peak gives the gap, and its height gives the number of two-level units in the sample.
:::

#### Problem 4: The Einstein temperature of silicon

The molar heat capacity of silicon at 298 K is 19.8 J/(mol K). (a) Find its Einstein temperature. (b) Predict the heat capacity at 100 K and at 1000 K. (c) Silicon atoms are slightly heavier than aluminum atoms, yet aluminum obeys the law of Dulong and Petit at room temperature and silicon does not. What does this say about the bonds?

:::{admonition} **Solution**
:class: dropdown solution

(a) $C_V/3R = 19.8/24.9 = 0.794$. Solving $x^2e^x/(e^x - 1)^2 = 0.794$ numerically gives $x = 1.69$, so $\theta_E = 1.69\times 298 = 503$ K.

(b) At 100 K, $x = 5.03$ and $C_V = 3R\times 0.168 = 4.2$ J/(mol K). At 1000 K, $x = 0.503$ and $C_V = 3R\times 0.979 = 24.4$ J/(mol K).

(c) $\theta_E = \hbar\omega/k_B$ with $\omega = \sqrt{\kappa/m}$, so at nearly equal mass a higher $\theta_E$ means a stiffer spring. The covalent bonds of silicon are stiffer than the metallic bonds of aluminum. Diamond, with the same structure as silicon, has lighter atoms and still stiffer bonds, and its $\theta_E$ is higher again.
:::

#### Problem 5: Cis and trans, with counting

A peptide bond before a proline residue can be *trans* or *cis*. Suppose that the cis form lies 4.0 kJ/mol above the trans form in energy and that the rest of the chain has three times as many conformations available when the bond is trans. (a) Find the free energy difference $F_{\rm cis} - F_{\rm trans}$ at 298 K. (b) What fraction of the bonds is cis? (c) If instead the chain had the same number of conformations in both forms, what would the fraction be? (d) Which of the two contributions changes with temperature?

:::{admonition} **Solution**
:class: dropdown solution

(a) $Z_{\rm trans} = 3g$ and $Z_{\rm cis} = g\,e^{-\beta\Delta E}$ for some number $g$ of conformations, so $\Delta F = \Delta E + RT\ln 3 = 4.0 + 2.48\times 1.10 = 6.7$ kJ/mol.

(b) $p_{\rm cis}/p_{\rm trans} = e^{-6.7/2.48} = 0.066$, so $p_{\rm cis} = 0.066/1.066 = 0.062$, about 6%.

(c) Without the entropy term, $p_{\rm cis}/p_{\rm trans} = e^{-4.0/2.48} = 0.20$ and $p_{\rm cis} = 0.17$. The entropy of the chain suppresses the cis form threefold.

(d) The energy part gives a ratio $e^{-\Delta E/RT}$ that approaches 1 on heating. The counting part gives a fixed factor of $1/3$ at every temperature: an entropy difference contributes $-T\Delta S$ to $\Delta F$, which grows with $T$ so that its Boltzmann factor $e^{\Delta S/R}$ does not change.
:::

#### Problem 6: A chain that pulls back

A polymer is modeled as $N$ segments of length $b$ on a line, each pointing right or left independently. A force $f$ pulls on the end, so that a segment pointing right has energy $-fb$ and one pointing left $+fb$. (a) Find $Z$ and the mean end-to-end length $\langle L\rangle$ as a function of $f$ and $T$. (b) Show that for small forces the chain is a spring, $f = \kappa\langle L\rangle$, and find $\kappa$. How does it depend on temperature, and why is this spring called entropic? (c) Evaluate the force needed to extend a chain of 100 segments of 1 nm to half of its full length at 298 K, in piconewtons. (d) Compare with the paramagnet of Problem 1.

#### Problem 7: Hindered rotation as three levels

A methyl group in a molecule can sit in three equivalent positions, and in a crystal one of them has an energy lower than the other two by $\varepsilon$. (a) Find $z$, the populations and the mean energy. (b) Find the heat capacity and compare the position and the height of its peak with those of the two-level system. (c) Find the entropy at low and at high temperature. (d) Plot the heat capacity and the entropy against $T/\theta$.

#### Problem 8: Project: four ladders and their plateaus

Use the widget of this lecture. (a) For each of the four ladders (two levels, oscillator, rotor, particle in a box) record the heat capacity at ten temperatures from $0.1\,\theta$ to $20\,\theta$ and plot the four curves together. (b) What value does each approach at high temperature? (c) Explain the four values with the classical limit: write $z$ as an integral over the level index for each ladder, and find how it grows with $T$. (d) Which ladder has a heat capacity that overshoots its plateau, and what feature of its levels causes this?
