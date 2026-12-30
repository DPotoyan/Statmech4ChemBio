---
kernelspec:
  name: python3
  display_name: Python 3
---

# From Counting to the Boltzmann Distribution

[Slides for this lecture](https://dpotoyan.github.io/Statmech4ChemBio/slides/3_ensembles/nve.html)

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

- In an **isolated system** every microstate of the given energy is equally likely. The entropy counts them, $S = k_B\ln\Omega(E)$, and this is the **microcanonical ensemble**.
- **Temperature is a slope**: $1/k_BT = \beta = \partial\ln\Omega/\partial E$, the rate at which microstates are gained with energy. Two systems that share energy settle where their slopes are equal.
- A system in contact with a **bath** at temperature $T$ is found in a microstate of energy $E_i$ with the probability $p_i = e^{-\beta E_i}/Z$, the **Boltzmann distribution**. This is the **canonical ensemble**, and the bath enters only through $T$.
- The **partition function** $Z = \sum_i e^{-\beta E_i}$ is the sum of the Boltzmann factors over all microstates. Grouped by energy, it is a rising count $\Omega(E)$ against a falling weight $e^{-\beta E}$.
- The **free energy** is its logarithm, $F = -k_BT\ln Z$. All the thermodynamics of Module 2 follows from $Z$ by differentiation.
- The mean energy and its **fluctuations** are derivatives of $\ln Z$: $\langle E\rangle = -\partial\ln Z/\partial\beta$ and $\sigma_E^2 = k_BT^2C_V$. Relative fluctuations fall as $1/\sqrt{N}$, which is why the two ensembles agree for large systems.

:::

### A molecule in a bath

Module 1 counted the microstates of an isolated box of gas and found that the macrostate with the most microstates is the one that is seen. Module 2 gave that count a name, entropy, and showed that an isolated system at equilibrium has the largest entropy its constraints allow. Neither says what a chemist most often needs to know.

```{code-cell} python
:tags: [hide-input]
# fig: nve_bath
from matplotlib.patches import Rectangle, FancyArrowPatch

rng = np.random.default_rng(4)
fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.4), gridspec_kw={"wspace": 0.12})
for a in (ax, bx):
    a.set_xlim(0, 10); a.set_ylim(0, 6.4); a.set_aspect("equal"); a.axis("off")

# left: an isolated system, drawn with a double wall
ax.add_patch(Rectangle((1.0, 0.9), 8, 4.4, fc="white", ec="black", lw=5))
ax.add_patch(Rectangle((1.0, 0.9), 8, 4.4, fc="none", ec="white", lw=2))
ax.scatter(rng.uniform(1.5, 8.5, 60), rng.uniform(1.4, 4.8, 60), s=28, color=TEAL)
ax.text(5, 5.75, "isolated: $N$, $V$, $E$ fixed", ha="center", fontsize=14)
ax.text(5, 0.25, "every microstate equally likely", ha="center", fontsize=13, color=TEAL)

# right: a small system inside a large bath
bx.add_patch(Rectangle((0.6, 0.9), 8.8, 4.4, fc=TEAL, alpha=0.13, ec="none"))
bx.add_patch(Rectangle((0.6, 0.9), 8.8, 4.4, fc="none", ec="black", lw=5))
bx.add_patch(Rectangle((0.6, 0.9), 8.8, 4.4, fc="none", ec="white", lw=2))
xb, yb = rng.uniform(0.9, 9.1, 150), rng.uniform(1.2, 5.0, 150)
keep = ~((xb > 3.6) & (xb < 8.1) & (yb > 2.0) & (yb < 4.2)) & ~((xb < 3.6) & (yb > 4.2))
bx.scatter(xb[keep], yb[keep], s=14, color=TEAL, alpha=0.7)
bx.add_patch(Rectangle((3.9, 2.2), 2.2, 1.8, fc="white", ec=CARDINAL, lw=2.5))
bx.scatter(rng.uniform(4.2, 5.8, 7), rng.uniform(2.45, 3.75, 7), s=30, color=CARDINAL)
bx.add_patch(FancyArrowPatch((6.25, 2.85), (7.85, 2.85), arrowstyle="<->", mutation_scale=20, lw=2.2, color=ORANGE))
bx.text(7.05, 3.3, "energy", ha="center", fontsize=13, color=ORANGE)
bx.text(2.1, 4.5, "bath at $T$", ha="center", fontsize=13, color=TEAL)
bx.text(5, 5.75, "in a bath: $N$, $V$, $T$ fixed", ha="center", fontsize=14)
bx.text(5, 0.25, "which microstates, and how often?", ha="center", fontsize=13, color=CARDINAL)
plt.show()
```

Fig. Left: an isolated system has a fixed energy. Right: a small system (red) exchanges energy with a much larger bath (teal). The two together are isolated.

A molecule in solution, a protein in a cell, a sample in a thermostat: none of them is isolated. Each trades energy with surroundings so large that their temperature does not change. Its energy is not fixed, and its microstates are not equally likely.

- **How likely is a state of energy $E_i$** when the temperature is $T$? A conformer that lies 4 kJ/mol above the most stable one is populated at room temperature. One that lies 40 kJ/mol above is not. Where is the line, and why?
- **What replaces the count $\Omega$** when the energy is free to fluctuate?
- **How large are those fluctuations**, and when can they be ignored?

The answers come from counting once more, this time the microstates of the bath.

### The isolated system: counting

Start where Modules 1 and 2 ended. An isolated system has a fixed energy $E$, volume $V$ and number of molecules $N$. Its **microstates** are all the ways the molecules can be arranged, in position and in motion, with that energy. Nothing in the constraints favors one of them, so all are taken to be equally likely. This is the one postulate of equilibrium statistical mechanics, and the collection of these equally likely microstates is called the **microcanonical ensemble**.

The number of these microstates is the **multiplicity** $\Omega$, counted as in Lectures 1.1 and 1.4. Here it is always a function of the constraints.

:::{important} **Microcanonical ensemble**

$$
p_i = \frac{1}{\Omega(E, V, N)}, \qquad S(E, V, N) = k_B\ln\Omega(E, V, N)
$$

- $\Omega(E, V, N)$: the number of microstates with energy $E$, volume $V$ and $N$ molecules.
- $p_i$: the probability of microstate $i$. It is the same for all of them.
- $S$: the entropy, the function that Lecture 2.1 built from heat and temperature. Lecture 1.4 reached the same formula as the information missing about $\Omega$ equally likely states.
- $k_B = 1.381\times 10^{-23}$ J/K: Boltzmann's constant. It converts the pure number $\ln\Omega$ to J/K.
:::

Two properties of $\Omega$ carry over from Module 1.

- **It multiplies.** Two independent systems have $\Omega = \Omega_A\Omega_B$ microstates, so their entropies add.
- **It is exponential in the size.** For $N$ molecules $\Omega \approx e^{N s(e)/k_B}$, where $e = E/N$ is the energy per molecule and $s(e)$ the entropy per molecule (Lecture 1.4). Doubling the system squares the count.

With $S = k_B\ln\Omega$ the entropy maximum of Lecture 2.2 has a plain meaning: when a constraint is released, the system moves to the macrostate that can be realized in the largest number of ways.

### Temperature is a slope

Lecture 2.1 defined temperature through the entropy, $1/T = (\partial S/\partial E)_{V,N}$. In terms of the count this is a statement about how fast microstates are gained when energy is added.

:::{important} **Temperature from counting**

$$
\beta \equiv \frac{1}{k_BT} = \left(\frac{\partial\ln\Omega}{\partial E}\right)_{V,N}
$$

- $\beta$: the inverse temperature, in J$^{-1}$. It is the relative increase of $\Omega$ per unit of added energy.
- A cold system (large $\beta$) gains many microstates from a little energy. A hot one (small $\beta$) gains few.
- $k_BT$ at 298 K is $4.1\times 10^{-21}$ J for one molecule, or $RT = 2.5$ kJ/mol.
:::

To see why this slope decides where energy goes, let two systems $A$ and $B$ share a total energy $E_{\rm tot}$. Every microstate of the pair is equally likely, so the probability that $A$ holds the energy $E_A$ is proportional to the number of microstates with that split:

$$
p(E_A) \;\propto\; \Omega_A(E_A)\,\Omega_B(E_{\rm tot} - E_A)
$$

The most probable split maximizes $\ln\Omega_A + \ln\Omega_B$. Setting the derivative with respect to $E_A$ to zero gives $\partial\ln\Omega_A/\partial E_A = \partial\ln\Omega_B/\partial E_B$: **the split with the most microstates is the one with equal temperatures.** If $A$ is colder, moving energy to it gains more microstates in $A$ than are lost in $B$, and that is the direction heat flows.

The widget makes this concrete with two model solids that share quanta of energy. Start with all the energy in one solid and watch the red marker drift to the peak. Then make the solids larger.

```{anywidget} ../widgets/energy_sharing.mjs
{"NA": 30, "NB": 60, "q": 90}
```

- **The marker settles where the two slopes cancel**, which is where the two temperatures agree.
- **Energy is shared in proportion to size**, not equally: the larger solid holds more.
- **The marker keeps moving.** Equilibrium is the most probable split, with fluctuations around it.

```{code-cell} python
:tags: [hide-input]
# fig: nve_sharing
from scipy.special import gammaln

def ln_omega_solid(N, q):
    """ln of the number of ways to place q quanta on N oscillators: (q + N - 1)! / (q! (N - 1)!)"""
    return gammaln(q + N) - gammaln(q + 1) - gammaln(N)

fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"wspace": 0.28})
NA, NB, q = 30, 60, 90
qA = np.arange(q + 1)
la, lb = ln_omega_solid(NA, qA), ln_omega_solid(NB, q - qA)
ax.plot(qA / q, la, color=TEAL); ax.plot(qA / q, lb, color=ORANGE); ax.plot(qA / q, la + lb, color=CARDINAL)
ax.axvline(1 / 3, color=GRAY, lw=1.2, ls="--", zorder=0)
ax.text(0.84, 46, r"$\ln\Omega_A$", color=TEAL, fontsize=14); ax.text(0.03, 62, r"$\ln\Omega_B$", color=ORANGE, fontsize=14)
ax.text(0.60, 116, r"$\ln\Omega_A + \ln\Omega_B$", color=CARDINAL, fontsize=14)
ax.set_xlabel("fraction of the energy in $A$"); ax.set_ylabel(r"$\ln\Omega$"); ax.set_xlim(0, 1); ax.set_ylim(0, 125)

for scale, col, (tx, ty) in zip([1, 10, 100], [ORANGE, PURPLE, TEAL], [(0.56, 0.62), (0.42, 0.80), (0.37, 0.97)]):
    qq = q * scale; x = np.arange(qq + 1)
    lp = ln_omega_solid(NA * scale, x) + ln_omega_solid(NB * scale, qq - x)
    bx.plot(x / qq, np.exp(lp - lp.max()), color=col)
    bx.text(tx, ty, f"$N_A = {NA * scale}$", color=col, fontsize=13)
bx.set_xlabel("fraction of the energy in $A$"); bx.set_ylabel("probability (peak = 1)"); bx.set_xlim(0, 1); bx.set_ylim(0, 1.08)
plt.show()
```

Fig. Two solids, $B$ twice the size of $A$, share their energy. Left: the logarithms of the two counts and their sum, for $N_A = 30$. The dashed line marks the split with equal temperatures. Right: the probability of each split for three sizes at the same energy per oscillator.

- **One count rises while the other falls.** Their sum has a maximum where the two slopes are equal and opposite.
- **The maximum is at one third**, the share of the oscillators that belong to $A$.
- **The peak sharpens as $1/\sqrt{N}$.** For a mole of oscillators no other split would ever be seen. This is the sharpening of Lecture 1.1, now for energy.

:::{note} **Example: the temperature of a two-state system, by counting**

$N$ molecules each have two states, a ground state of energy 0 and an excited state of energy $\varepsilon$. The system is isolated with total energy $E = n\varepsilon$. What fraction of the molecules is excited at temperature $T$?

**Solution.** The energy fixes the number excited, $n$, and the number of ways to choose them is the binomial coefficient of Lecture 1.1. With Stirling's approximation ([Appendix A1](../appendix_a/a1_gaussian.md)) and $f = n/N$:

$$
\ln\Omega = \ln\frac{N!}{n!\,(N - n)!} \approx -N\big[f\ln f + (1 - f)\ln(1 - f)\big]
$$

The energy is $E = Nf\varepsilon$, so the slope is

$$
\beta = \frac{\partial\ln\Omega}{\partial E} = \frac{1}{N\varepsilon}\frac{\partial\ln\Omega}{\partial f} = \frac{1}{\varepsilon}\ln\frac{1 - f}{f}
\qquad\Longrightarrow\qquad f = \frac{1}{1 + e^{\varepsilon/k_BT}}
$$

At low temperature, $k_BT \ll \varepsilon$, the excited fraction is $e^{-\varepsilon/k_BT}$, exponentially small. At high temperature it approaches one half. The calculation worked, but it needed the count for every energy. The rest of the lecture finds a shorter way.
:::

```{code-cell} python
:tags: [hide-input]
# fig: nve_lnomega
fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"wspace": 0.28})
f = np.linspace(1e-4, 1 - 1e-4, 500)
s = -f * np.log(f) - (1 - f) * np.log(1 - f)
ax.plot(f, s, color=TEAL)
for f0, col, lab, (tx, ty) in [(0.08, PURPLE, "cold: steep", (0.13, 0.17)), (0.30, ORANGE, "hot: shallow", (0.37, 0.50))]:
    s0 = -f0 * np.log(f0) - (1 - f0) * np.log(1 - f0); m = np.log((1 - f0) / f0)
    t = np.array([f0 - 0.07, f0 + 0.12])
    ax.plot(t, s0 + m * (t - f0), color=col, lw=1.8); ax.plot(f0, s0, "o", color=col, ms=7)
    ax.text(tx, ty, lab, color=col, fontsize=13, va="center")
ax.text(0.5, 0.33, r"slope $= \varepsilon/k_BT$", fontsize=13, ha="center")
ax.set_xlabel(r"energy per molecule, $E/N\varepsilon$"); ax.set_ylabel(r"$\ln\Omega\,/\,N$"); ax.set_xlim(0, 1); ax.set_ylim(0, 0.78)

N = 200                                                    # exact count for 200 molecules, slope by finite difference
n = np.arange(1, 100)
lnO = gammaln(N + 1) - gammaln(n + 1) - gammaln(N - n + 1)
beta = (lnO[2:] - lnO[:-2]) / 2                            # d ln(Omega) / dn, in units of 1/epsilon
bx.plot(1 / beta[::4], n[1:-1][::4] / N, "o", color=TEAL, ms=5.5)
t = np.linspace(0.05, 5, 300)
bx.plot(t, 1 / (1 + np.exp(1 / t)), color=CARDINAL, zorder=0)
bx.axhline(0.5, color=GRAY, lw=1.2, ls="--", zorder=0)
bx.text(2.6, 0.31, r"$\dfrac{1}{1 + e^{\varepsilon/k_BT}}$", color=CARDINAL, fontsize=14)
bx.text(0.9, 0.08, "counting, $N = 200$", color=TEAL, fontsize=13)
bx.set_xlabel(r"temperature, $k_BT/\varepsilon$"); bx.set_ylabel("fraction excited"); bx.set_xlim(0, 5); bx.set_ylim(0, 0.56)
plt.show()
```

Fig. The two-state system. Left: the logarithm of the count per molecule against the energy, with its tangent at a low and at a higher energy. Right: the fraction excited against the temperature obtained from the slope of the exact count for 200 molecules (points), and the formula of the example (red).

- **The curve is steep where the energy is low**: the first few excitations can be placed in very many ways. Steep means cold.
- **The slope vanishes at half filling**, which is reached only as $T \to \infty$. No temperature excites more than half of the molecules.
- **Two hundred molecules already follow the formula.** Stirling's approximation costs nothing visible here.

### A system in a bath: the Boltzmann distribution

Now let system $B$ be enormous, a **bath**, and ask about one microstate $i$ of the small system, with energy $E_i$. The system and the bath together are isolated with energy $E_{\rm tot}$, so every microstate of the pair is equally likely. Fixing the system in microstate $i$ leaves the bath with the energy $E_{\rm tot} - E_i$, which it can hold in $\Omega_B(E_{\rm tot} - E_i)$ ways:

$$
p_i \;\propto\; \Omega_B(E_{\rm tot} - E_i)
$$

The system's energy is a tiny part of the total, so expand the logarithm of the bath's count to first order. The slope is the bath's inverse temperature:

$$
\ln\Omega_B(E_{\rm tot} - E_i) \approx \ln\Omega_B(E_{\rm tot}) - \frac{\partial\ln\Omega_B}{\partial E}\,E_i = \text{constant} - \beta E_i
$$

Every joule that the system takes costs the bath a factor $e^{-\beta\times 1\,\text{J}}$ in microstates. That is all the system knows about the bath.

:::{important} **Boltzmann distribution**

$$
p_i = \frac{e^{-\beta E_i}}{Z}, \qquad Z = \sum_i e^{-\beta E_i}, \qquad \beta = \frac{1}{k_BT}
$$

- $p_i$: the probability of finding the system in microstate $i$, of energy $E_i$, when it is in equilibrium with a bath at temperature $T$.
- $e^{-\beta E_i}$: the **Boltzmann factor**. It is the number of bath microstates left when the system takes the energy $E_i$, up to a constant.
- $Z$: the **partition function**, the sum of the Boltzmann factors over all microstates of the system. It makes the probabilities add up to one.
- The system with fixed $N$, $V$ and $T$ and these probabilities is the **canonical ensemble**.
- Two microstates differ in probability only through their energy difference: $p_j/p_i = e^{-\beta(E_j - E_i)}$.
:::

Nothing was assumed about the bath except that it is large, and nothing about the system at all: it can be one molecule or a liter of liquid. Lecture 1.4 reached the same exponential form from the other side, as the least biased distribution with a known average energy. There the multiplier $\lambda$ had no meaning. Here it is $1/k_BT$.

```{code-cell} python
:tags: [hide-input]
# fig: nve_boltzmann
RT = 8.314 * 298.15 / 1000                                 # kJ/mol
fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"wspace": 0.3})
dE = np.linspace(0, 60, 300)
ax.semilogy(dE, np.exp(-dE / RT), color=CARDINAL)
ax.axvline(RT, color=GRAY, lw=1.2, ls=":", zorder=0); ax.text(RT + 1, 4e-11, "$RT$", fontsize=12.5)
for e, lab, dx, dy, ha in [(3.8, "gauche butane, 3.8 kJ/mol", 3, 5, "left"), (20, "a hydrogen bond, 20 kJ/mol", 2.5, 8, "left"), (50, "50 kJ/mol", 0, 400, "center")]:
    ax.plot(e, np.exp(-e / RT), "o", color=TEAL, ms=8)
    ax.text(e + dx, np.exp(-e / RT) * dy, lab, fontsize=12.5, ha=ha, va="center")
ax.set_xlabel("energy above the ground state (kJ/mol)"); ax.set_ylabel(r"Boltzmann factor, $e^{-\Delta E/RT}$")
ax.set_xlim(0, 60); ax.set_ylim(1e-11, 6)

T = np.linspace(20, 1000, 400)
for gap, col, (tx, ty) in zip([1, 5, 20], [TEAL, ORANGE, PURPLE], [(160, 0.44), (390, 0.31), (630, 0.095)]):
    bx.plot(T, 1 / (1 + np.exp(gap * 1000 / (8.314 * T))), color=col)
    bx.text(tx, ty, f"{gap} kJ/mol", color=col, fontsize=13)
bx.axhline(0.5, color=GRAY, lw=1.2, ls="--", zorder=0); bx.axvline(298, color=GRAY, lw=1.2, ls=":", zorder=0)
bx.text(308, 0.02, "298 K", fontsize=12)
bx.set_xlabel("temperature (K)"); bx.set_ylabel("population of the upper state"); bx.set_xlim(0, 1000); bx.set_ylim(0, 0.54)
plt.show()
```

Fig. Left: the Boltzmann factor at 298 K against the energy of a state above the ground state, with four energies from chemistry marked. Right: the population of the upper state of a two-state molecule against temperature, for three energy gaps.

- **The scale of energy is $RT$, 2.5 kJ/mol at room temperature.** States within a few $RT$ of the ground state are populated. The rest are not.
- **Each additional 5.7 kJ/mol costs a factor of ten.** A state 20 kJ/mol up, the energy of a hydrogen bond, has a Boltzmann factor of $3\times 10^{-4}$. One that lies 50 kJ/mol up has $2\times 10^{-9}$.
- **Raising the temperature populates the upper state, never beyond one half.** A small gap saturates early, a large gap stays empty.

:::{note} **Example: the conformers of butane**

Rotation about the central bond of butane gives one *anti* conformer and two *gauche* conformers that lie 3.8 kJ/mol higher. What fraction of butane molecules is gauche at 298 K?

**Solution.** There are three states, with energies 0, $\varepsilon$ and $\varepsilon$. With $\varepsilon/RT = 3.8/2.48 = 1.53$ the Boltzmann factor of each gauche state is $e^{-1.53} = 0.216$, and

$$
Z = 1 + 2\,e^{-\varepsilon/RT} = 1.432, \qquad p_{\rm gauche} = \frac{2\,e^{-\varepsilon/RT}}{Z} = \frac{0.432}{1.432} = 0.30
$$

Thirty percent of the molecules are gauche, although each gauche state is five times less likely than the anti state. There are two of them. The number of states at an energy matters as much as the energy, which is the subject of the next section.
:::

:::{tip} **Going further: the same distribution from maximum entropy**
:class: dropdown

Lecture 1.4 asked for the distribution of largest entropy $-\sum_i p_i\ln p_i$ among all those with a given average energy $\langle E\rangle$. With one Lagrange multiplier for normalization and one, $\beta$, for the energy, the maximum is at

$$
-\ln p_i - 1 - \alpha - \beta E_i = 0 \qquad\Longrightarrow\qquad p_i = \frac{e^{-\beta E_i}}{Z}
$$

The two derivations describe one situation in two ways. In the bath derivation the system is part of a larger isolated whole, and the exponential is a count of the bath's microstates. In the maximum entropy derivation the bath is never mentioned: all that is known about the system is its average energy, and the exponential is the least biased guess. They agree because the average energy is all that a large bath fixes.

The multiplier is identified by putting the distribution back into the entropy:

$$
S = -k_B\sum_i p_i\ln p_i = k_B\sum_i p_i\,(\beta E_i + \ln Z) = k_B\beta\,\langle E\rangle + k_B\ln Z
$$

Changing $\langle E\rangle$ at fixed volume, the two changes of $\beta$ cancel because $\partial\ln Z/\partial\beta = -\langle E\rangle$, and $dS = k_B\beta\,d\langle E\rangle$. Comparing with $dS = dE/T$ from Lecture 2.1 gives $\beta = 1/k_BT$.
:::

### Energy against entropy

The sum over microstates can be taken in a different order: first over all microstates that share an energy $E$, of which there are $\Omega(E)$, and then over the energies. Each microstate in a group has the same Boltzmann factor.

:::{important} **Distribution of the energy**

$$
p(E) = \frac{\Omega(E)\,e^{-\beta E}}{Z}, \qquad Z = \sum_E \Omega(E)\,e^{-\beta E}
$$

- $p(E)$: the probability that the system has the energy $E$, whatever its microstate. $E$ now labels a **macrostate**.
- $\Omega(E)$: the number of microstates of the system with energy $E$, also called the **degeneracy** of the level.
- $e^{-\beta E}$: the Boltzmann factor shared by all of them.
- The two factors pull in opposite directions: $\Omega(E)$ rises with energy and $e^{-\beta E}$ falls.
:::

A single microstate is most probable when its energy is lowest. A macrostate is most probable where the product of the count and the Boltzmann factor is largest, and that is not at the lowest energy. This competition between **energy** and **entropy** is the content of every equilibrium in chemistry: a bond lowers the energy, breaking it raises the number of arrangements, and the temperature decides which wins.

```{code-cell} python
:tags: [hide-input]
# fig: nve_energy_dist
fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"wspace": 0.28})
N = 100; n = np.arange(N + 1); x = n / N                   # 100 two-state molecules in a bath with k_B T = epsilon
lnO = gammaln(N + 1) - gammaln(n + 1) - gammaln(N - n + 1)
ax.plot(x, lnO, color=TEAL); ax.plot(x, -n, color=ORANGE); ax.plot(x, lnO - n, color=CARDINAL)
peak = 1 / (1 + np.e)
ax.axvline(peak, color=GRAY, lw=1.2, ls="--", zorder=0)
ax.text(0.74, 64, r"$\ln\Omega(E)$", color=TEAL, fontsize=14); ax.text(0.42, -72, r"$-\beta E$", color=ORANGE, fontsize=14)
ax.text(0.52, 28, r"$\ln\Omega - \beta E$", color=CARDINAL, fontsize=14)
ax.set_xlabel(r"energy per molecule, $E/N\varepsilon$"); ax.set_ylabel("logarithm"); ax.set_xlim(0, 1); ax.set_ylim(-105, 78)

for N_, col, (tx, ty) in zip([20, 200, 2000], [ORANGE, PURPLE, TEAL], [(0.47, 0.42), (0.345, 0.75), (0.30, 0.97)]):
    n_ = np.arange(N_ + 1)
    lp = gammaln(N_ + 1) - gammaln(n_ + 1) - gammaln(N_ - n_ + 1) - n_
    bx.plot(n_ / N_, np.exp(lp - lp.max()), color=col)
    bx.text(tx, ty, f"$N = {N_}$", color=col, fontsize=13)
bx.axvline(peak, color=GRAY, lw=1.2, ls="--", zorder=0)
bx.set_xlabel(r"energy per molecule, $E/N\varepsilon$"); bx.set_ylabel("$p(E)$ (peak = 1)"); bx.set_xlim(0, 0.7); bx.set_ylim(0, 1.08)
plt.show()
```

Fig. Two-state molecules in a bath with $k_BT = \varepsilon$. Left: the logarithm of the count (teal), of the Boltzmann factor (orange) and of their product (red) for 100 molecules. Right: the distribution of the energy for 20, 200 and 2000 molecules. The dashed line is the mean energy.

- **The product peaks where the two slopes cancel**: $\partial\ln\Omega/\partial E = \beta$. The system takes the energy at which its own temperature equals that of the bath.
- **The peak is not at the lowest energy.** At $k_BT = \varepsilon$ it sits where 27% of the molecules are excited.
- **The distribution narrows as the system grows.** A large system in a bath has, for all practical purposes, a definite energy.

### The free energy

The partition function is a sum over energies of terms that are exponential in the size of the system. Write each term with the entropy $S(E) = k_B\ln\Omega(E)$:

$$
Z = \sum_E \Omega(E)\,e^{-\beta E} = \sum_E e^{-\beta\,[E - TS(E)]}
$$

For a large system the sum is its largest term, the one that minimizes $E - TS(E)$. Lecture 2.2 gave that minimum a name: it is the Helmholtz free energy $F$, the quantity that is smallest at equilibrium when the temperature and the volume are fixed. So $Z \approx e^{-\beta F}$.

:::{important} **Free energy from the partition function**

$$
F(T, V, N) = -k_BT\ln Z(T, V, N)
$$

- $F = E - TS$: the Helmholtz free energy of Lecture 2.2, with $E = \langle E\rangle$ the mean energy.
- $Z$: the partition function. It depends on the volume and on $N$ through the energies $E_i$ of the microstates.
- The pressure, the entropy and the chemical potential follow by differentiation, as in Lecture 2.2: $S = -(\partial F/\partial T)_{V,N}$, $p = -(\partial F/\partial V)_{T,N}$, $\mu = (\partial F/\partial N)_{T,V}$.
- $-k_BT\ln Z$ plays for a system in a bath the role that $-TS = -k_BT\ln\Omega$ plays for an isolated one.
:::

This is the working recipe of statistical mechanics. Write down the energies of the microstates, sum their Boltzmann factors, take the logarithm, differentiate. Compare it with the example above, where the count had to be found for every energy before a temperature could be assigned. Lecture 3.2 runs the recipe on molecules.

:::{tip} **Going further: $\Omega$, $Z$ and $F$ as one large deviation problem**
:class: dropdown

The steps from $\Omega$ to $Z$ to $F$ are the mathematics of Lectures 1.1 and 1.3 with new names.

**$Z$ is a Laplace transform of $\Omega$.** With closely spaced energies the sum is an integral,

$$
Z(\beta) = \int \Omega(E)\,e^{-\beta E}\,dE
$$

It trades the variable $E$ for the variable $\beta$ and loses no information: $\Omega(E)$ can be recovered from $Z(\beta)$.

**For large $N$ the integral is done by Laplace's method.** Write $\Omega(E) = e^{N s(e)/k_B}$ with $e = E/N$ (Lecture 1.4). The exponent of the integrand is proportional to $N$, so the integral is dominated by its highest point (Lecture 1.1, [Appendix A2](../appendix_a/a2_laplace.md)):

$$
Z = \int e^{N\,[\,s(e)/k_B - \beta e\,]}\,N\,de \quad\Longrightarrow\quad \frac{\ln Z}{N} \to \max_e\left[\frac{s(e)}{k_B} - \beta e\right]
$$

The corrections are of order $\ln N$, nothing next to $N$. With the free energy per molecule $f = -k_BT\ln Z/N$ this reads

$$
f(T) = \min_e\big[\,e - T\,s(e)\,\big]
$$

**The Laplace transform has become a Legendre transform**, the one that Lecture 2.2 used to pass from $E(S)$ to $F(T)$ ([Appendix A5](../appendix_a/a5_legendre.md)). The minimum is where $ds/de = 1/T$: the bath selects the energy at which the system's own temperature matches.

**It is Cramér's theorem.** Lecture 1.3 ([Appendix A6](../appendix_a/a6_large_deviations.md)) found that the average of $N$ independent variables has $P(\bar{x} \approx a) \approx e^{-NI(a)}$ with $I(a) = \max_k[\,ka - \ln M(k)\,]$ and $M(k) = \langle e^{kx}\rangle$. Take $N$ independent molecules, each with $g$ states of energies $\varepsilon_j$, and pick a microstate of the whole system at random, all equally likely. The energy per molecule is then an average of $N$ independent variables, and with $k = -\beta$

$$
M(-\beta) = \frac{1}{g}\sum_{j} e^{-\beta\varepsilon_j} = \frac{z(\beta)}{g}
$$

is the partition function of one molecule, up to the constant $g$. The fraction of all $g^N$ microstates that have the energy $Ne$ is $\Omega/g^N \approx e^{-NI(e)}$, so

$$
\frac{s(e)}{k_B} = \ln g - I(e) = \min_\beta\big[\,\beta e + \ln z(\beta)\,\big]
$$

**The entropy is a rate function**, measured down from its largest possible value $\ln g$, and $\ln z$ is the cumulant generating function it is paired with. For the two-state molecule, $z = 1 + e^{-\beta\varepsilon}$, and carrying out the minimum returns $s/k_B = -f\ln f - (1 - f)\ln(1 - f)$ with $f = e/\varepsilon$, the count of the example.

| probability (Lecture 1.3) | statistical mechanics |
| :-- | :-- |
| number of samples $N$ | number of molecules $N$ |
| sample mean $\bar{x}$ | energy per molecule $e$ |
| $\ln M(k)$, generates the cumulants | $\ln z(\beta)$, which is $-\beta f$ |
| rate function $I$ | entropy deficit, $\ln g - s(e)/k_B$ |
| law of large numbers | the system has a definite energy $\langle E\rangle$ |
| central limit theorem | Gaussian fluctuations, $\sigma_E^2 = k_BT^2C_V$ |
| large deviations | $p(E) = e^{-\beta[E - TS(E) - F]}$, exponentially small away from the minimum |

The last row is the distribution of the energy in a bath written with the free energy. Its exponent is $N$ times a function that vanishes at the equilibrium energy and is positive everywhere else: a rate function. Thermodynamics is the statement that only its minimum matters.
:::

### Averages and fluctuations from $\ln Z$

The trick of Lecture 1.2 applies: when probabilities are the terms of a sum, derivatives of the sum with respect to a parameter give the averages. Differentiating $Z = \sum_i e^{-\beta E_i}$ with respect to $\beta$ brings down a factor $-E_i$ in every term:

$$
-\frac{\partial\ln Z}{\partial\beta} = \frac{1}{Z}\sum_i E_i\,e^{-\beta E_i} = \langle E\rangle
$$

A second derivative gives $\langle E^2\rangle - \langle E\rangle^2$, the variance. It is also $-\partial\langle E\rangle/\partial\beta$, and since $d\beta = -dT/k_BT^2$ this is $k_BT^2$ times the heat capacity $C_V = \partial\langle E\rangle/\partial T$.

:::{important} **Mean energy and its fluctuations**

$$
\langle E\rangle = -\frac{\partial\ln Z}{\partial\beta}, \qquad \sigma_E^2 = \langle E^2\rangle - \langle E\rangle^2 = \frac{\partial^2\ln Z}{\partial\beta^2} = k_BT^2\,C_V
$$

- $\langle E\rangle$: the mean energy of the system in the bath. It is the energy $E$ of thermodynamics.
- $\sigma_E^2$: the variance of the energy, the size of its spontaneous fluctuations.
- $C_V$: the heat capacity at constant volume, the response of the energy to a change of temperature.
- **A response equals a fluctuation.** How much energy the system absorbs when it is heated is fixed by how much its energy wanders when it is left alone.
- A variance cannot be negative, so $C_V \ge 0$: the stability condition of Lecture 2.2.
:::

:::{note} **Example: the two-state system again, in three lines**

Find the fraction excited and the heat capacity of $N$ independent two-state molecules at temperature $T$.

**Solution.** Group the microstates by the number excited, $n$, and use the binomial theorem:

$$
Z = \sum_{n=0}^{N}\frac{N!}{n!\,(N - n)!}\,e^{-\beta n\varepsilon} = \left(1 + e^{-\beta\varepsilon}\right)^{N}
$$

$$
\langle E\rangle = -\frac{\partial\ln Z}{\partial\beta} = \frac{N\varepsilon}{1 + e^{\beta\varepsilon}}, \qquad
\sigma_E^2 = -\frac{\partial\langle E\rangle}{\partial\beta} = \frac{N\varepsilon^2\,e^{\beta\varepsilon}}{\left(1 + e^{\beta\varepsilon}\right)^2}
$$

The fraction excited, $\langle E\rangle/N\varepsilon = 1/(1 + e^{\beta\varepsilon})$, is the result of the counting example, with no Stirling approximation and no derivative of a count. The variance is $N\varepsilon^2 f(1 - f)$, the binomial variance of Lecture 1.2, and the heat capacity is $C_V = \sigma_E^2/k_BT^2$. At $k_BT = \varepsilon$: $f = 0.27$ and $C_V = 0.20\,Nk_B$.
:::

```{code-cell} python
:tags: [hide-input]
# fig: nve_fluct
rng = np.random.default_rng(7)
fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"wspace": 0.3})
t = np.linspace(0.05, 3, 400); xx = 1 / t
ax.plot(t, xx**2 * np.exp(xx) / (1 + np.exp(xx))**2, color=CARDINAL)
ts = np.linspace(0.15, 2.9, 15); M, reps = 1000, 3000        # 3000 samples of 1000 molecules at each temperature
for tt in ts:
    E = rng.binomial(M, 1 / (1 + np.exp(1 / tt)), reps)      # energy of each sample, in units of epsilon
    ax.plot(tt, E.var() / tt**2 / M, "o", color=TEAL, ms=6)
ax.text(1.25, 0.37, r"$C_V = d\langle E\rangle/dT$", color=CARDINAL, fontsize=13.5)
ax.text(1.25, 0.31, r"$\sigma_E^2/k_BT^2$, sampled", color=TEAL, fontsize=13.5)
ax.set_xlabel(r"temperature, $k_BT/\varepsilon$"); ax.set_ylabel(r"heat capacity per molecule ($k_B$)"); ax.set_xlim(0, 3); ax.set_ylim(0, 0.48)

Ns = np.logspace(0, 24, 100)
bx.loglog(Ns, np.sqrt(2 / (3 * Ns)), color=CARDINAL)
for N_, lab, ha, dx in [(10, "10 atoms: 26%", "left", 6), (1e4, "$10^4$ atoms: 0.8%", "left", 6), (6e23, "1 mol: $10^{-12}$", "right", 0.02)]:
    bx.plot(N_, np.sqrt(2 / (3 * N_)), "o", color=TEAL, ms=8)
    bx.text(N_ * dx, np.sqrt(2 / (3 * N_)) * (2.2 if dx > 1 else 0.8), lab, fontsize=12.5, ha=ha)
bx.text(1e13, 3e-4, r"$\sqrt{2/3N}$", color=CARDINAL, fontsize=14)
bx.set_xlabel("number of atoms, $N$"); bx.set_ylabel(r"relative fluctuation, $\sigma_E/\langle E\rangle$")
bx.set_xlim(1, 1e25); bx.set_ylim(1e-13, 30)
plt.show()
```

Fig. Left: the heat capacity of the two-state molecule from the derivative of the mean energy (red) and from the variance of the energy in sampled systems of 1000 molecules (points). Right: the relative fluctuation of the energy of an ideal gas of $N$ atoms, with three sizes marked.

- **The fluctuations give the heat capacity** without any change of temperature. Simulations measure heat capacities this way.
- **The heat capacity has a peak near $k_BT = 0.4\,\varepsilon$** and vanishes at both ends: at low temperature nothing can be excited, at high temperature the populations have stopped changing.
- **Relative fluctuations fall as $1/\sqrt{N}$.** For ten atoms the energy wanders by a quarter of its mean. For a mole the wandering is in the twelfth decimal.

The right panel settles a question left open so far: which ensemble describes a real sample? An isolated system has a fixed energy and a system in a bath does not, but for a large system the difference is one part in $10^{12}$. The microcanonical and the canonical ensemble give the same thermodynamics, and the choice between them is one of convenience. The canonical one is almost always more convenient. For a single molecule, or a simulation of a few thousand atoms, the fluctuations are the physics, and the canonical ensemble is the one that describes them.

:::{tip} **Going further: why the energy of a large system is Gaussian**
:class: dropdown

The distribution of the energy is $p(E) \propto \Omega(E)\,e^{-\beta E} = e^{[S(E) - E/T]/k_B}$. Expand the exponent around the energy $E^*$ where it is largest. The first derivative vanishes there, which is the condition $\partial S/\partial E = 1/T$. The second derivative of the entropy is

$$
\frac{\partial^2 S}{\partial E^2} = \frac{\partial}{\partial E}\left(\frac{1}{T}\right) = -\frac{1}{T^2}\frac{\partial T}{\partial E} = -\frac{1}{T^2C_V}
$$

It is negative because the entropy is concave (Lecture 2.2). To second order,

$$
p(E) \;\propto\; \exp\!\left[-\frac{(E - E^*)^2}{2k_BT^2C_V}\right]
$$

a Gaussian with the variance $k_BT^2C_V$ of the box, now obtained from the curvature of the entropy and not from $\ln Z$. Both $E^*$ and $C_V$ are proportional to $N$, so the relative width is of order $1/\sqrt{N}$.

This is the central limit theorem at work. The energy of a large system is a sum over many nearly independent parts, and the Gaussian is what a sum of many independent terms always gives (Lecture 1.3). The cumulants of that lecture are here too: $\ln Z(\beta)$ is the logarithm of a sum of exponentials of the energy, and its successive derivatives with respect to $-\beta$ are the mean, the variance and the higher cumulants of the energy, each proportional to $N$.
:::

### Summary

:::{list-table}
:header-rows: 1
:widths: 22 38 40

* - idea
  - key equation
  - what it says
* - microcanonical ensemble
  - $p_i = \dfrac{1}{\Omega}, \quad S = k_B\ln\Omega$
  - isolated system: equal probabilities, entropy is a count
* - temperature
  - $\beta = \dfrac{1}{k_BT} = \dfrac{\partial\ln\Omega}{\partial E}$
  - the rate at which microstates are gained with energy
* - Boltzmann distribution
  - $p_i = \dfrac{e^{-\beta E_i}}{Z}, \quad Z = \sum_i e^{-\beta E_i}$
  - system in a bath: the bath enters only through $T$
* - distribution of the energy
  - $p(E) = \dfrac{\Omega(E)\,e^{-\beta E}}{Z}$
  - a rising count against a falling weight
* - free energy
  - $F = -k_BT\ln Z$
  - thermodynamics from the partition function
* - fluctuations
  - $\langle E\rangle = -\dfrac{\partial\ln Z}{\partial\beta}, \quad \sigma_E^2 = k_BT^2C_V$
  - a response equals a fluctuation; relative size $1/\sqrt{N}$
:::

Lecture 3.2 puts the partition function to work: independent molecules, energy levels, and the free energy of a state that is many microstates.

### Problems

Problems 1 to 5 come with worked solutions. Problems 6 to 8 are for class and homework, without solutions.

#### Problem 1: The Einstein solid by counting

A solid is modeled as $N$ oscillators that share $q$ quanta of energy $\varepsilon$, so $E = q\varepsilon$. The number of ways to distribute the quanta is $\Omega = (q + N - 1)!/[q!\,(N - 1)!]$. (a) Use Stirling's approximation for large $N$ and $q$ to find $\ln\Omega$. (b) Find the temperature from its slope. (c) Solve for the mean number of quanta per oscillator, $q/N$, as a function of $T$. (d) Find the limits $k_BT \ll \varepsilon$ and $k_BT \gg \varepsilon$.

:::{admonition} **Solution**
:class: dropdown solution

(a) Dropping the 1 next to $N$: $\ln\Omega \approx (q + N)\ln(q + N) - q\ln q - N\ln N$.

(b) $\beta = \dfrac{\partial\ln\Omega}{\partial E} = \dfrac{1}{\varepsilon}\dfrac{\partial\ln\Omega}{\partial q} = \dfrac{1}{\varepsilon}\ln\dfrac{q + N}{q}$. The widget of this lecture displays this temperature for each solid.

(c) $e^{\beta\varepsilon} = 1 + N/q$, so

$$
\frac{q}{N} = \frac{1}{e^{\varepsilon/k_BT} - 1}
$$

This is Planck's formula for the mean number of quanta in an oscillator.

(d) For $k_BT \ll \varepsilon$: $q/N \approx e^{-\varepsilon/k_BT}$, the oscillators are frozen in their ground state. For $k_BT \gg \varepsilon$: $e^{\varepsilon/k_BT} - 1 \approx \varepsilon/k_BT$, so $q/N \approx k_BT/\varepsilon$ and the energy per oscillator is $k_BT$, independent of $\varepsilon$. Lecture 3.2 finds both limits again from the partition function.
:::

#### Problem 2: Why NMR is insensitive

A proton in the 14.1 T magnet of a 600 MHz NMR spectrometer has two states, separated by $\Delta E = h\nu$ with $\nu = 600$ MHz. (a) Find $\Delta E/k_BT$ at 298 K. (b) Find the difference between the populations of the lower and the upper state. (c) The NMR signal is proportional to this difference. By what factor does it grow at 4 K? At 1.2 GHz and 298 K?

:::{admonition} **Solution**
:class: dropdown solution

(a) $\Delta E = 6.626\times 10^{-34}\times 6.00\times 10^{8} = 3.98\times 10^{-25}$ J and $k_BT = 4.12\times 10^{-21}$ J, so $\Delta E/k_BT = 9.7\times 10^{-5}$.

(b) With $x = \Delta E/k_BT$ the populations are $1/(1 + e^{-x})$ and $e^{-x}/(1 + e^{-x})$. Their difference is $\tanh(x/2) \approx x/2 = 4.8\times 10^{-5}$. Of a million protons, only 48 more are in the lower state than in the upper one, and only these contribute to the signal.

(c) The difference is proportional to $\nu/T$ as long as $x \ll 1$. Cooling to 4 K gains a factor $298/4 = 75$. Doubling the frequency gains a factor of 2 in the population difference. This is why NMR needs concentrated samples and strong magnets, and why methods that create larger population differences than the Boltzmann distribution allows are worth their complexity.
:::

#### Problem 3: From $Z$ to the entropy

A molecule has two states, of energies 0 and $\varepsilon$, and is in a bath with $k_BT = \varepsilon$. (a) Find $Z$ and the two populations. (b) Find $\langle E\rangle$ and $F$ in units of $\varepsilon$. (c) Find the entropy from $S = (\langle E\rangle - F)/T$ and check it against $S = -k_B\sum_i p_i\ln p_i$. (d) What is the entropy as $T \to \infty$ and as $T \to 0$?

:::{admonition} **Solution**
:class: dropdown solution

(a) $Z = 1 + e^{-1} = 1.368$. The populations are $1/1.368 = 0.731$ and $0.368/1.368 = 0.269$.

(b) $\langle E\rangle = 0.269\,\varepsilon$ and $F = -k_BT\ln Z = -0.313\,\varepsilon$. The free energy is below the energy of the ground state: the system gains more from the entropy of having two states than it pays in energy.

(c) $S/k_B = (0.269 + 0.313)\,\varepsilon/k_BT = 0.582$. From the populations: $-0.731\ln 0.731 - 0.269\ln 0.269 = 0.229 + 0.353 = 0.582$.

(d) As $T \to \infty$ both populations approach $1/2$ and $S \to k_B\ln 2$, the entropy of two equally likely states. As $T \to 0$ only the ground state is populated and $S \to 0$.
:::

#### Problem 4: The energy fluctuations of a protein

A small protein in water has a heat capacity of about 15 kJ/(mol K). (a) Find the root mean square fluctuation of its energy at 298 K, in kJ/mol. (b) The folded state of such a protein is typically more stable than the unfolded one by about 40 kJ/mol. Compare. (c) Find the relative fluctuation of the energy of one mole of argon gas, for which $E = \tfrac{3}{2}Nk_BT$.

:::{admonition} **Solution**
:class: dropdown solution

(a) Per mole of molecules, $\sigma_E = \sqrt{RT^2C_V} = \sqrt{8.314\times 298^2\times 1.5\times 10^{4}} = 1.05\times 10^{5}$ J/mol, or 105 kJ/mol. This is the fluctuation of the energy of a single molecule, expressed per mole.

(b) The energy of one protein molecule wanders by more than twice its stability. This does not unfold it: stability is a free energy difference, and most of the fluctuating energy is exchanged with soft motions of the chain and of the nearby water. But a single protein is far from the thermodynamic limit, and its energy is not a sharp quantity.

(c) $C_V = \tfrac{3}{2}Nk_B$, so $\sigma_E^2 = \tfrac{3}{2}N(k_BT)^2$ and $\sigma_E/\langle E\rangle = \sqrt{2/3N} = 1.1\times 10^{-12}$ for $N = 6.0\times 10^{23}$.
:::

#### Problem 5: Energy against entropy in folding

A toy protein has one folded state of energy 0 and $g$ unfolded states, all of energy $\varepsilon = 200$ kJ/mol. (a) Write the probability of being unfolded. (b) Find the temperature $T_m$ at which half of the molecules are unfolded, in terms of $\varepsilon$ and $g$. (c) What must $g$ be for $T_m = 330$ K? Express it per residue for a chain of 100 residues. (d) Find the free energy of unfolding at 310 K and at 350 K.

:::{admonition} **Solution**
:class: dropdown solution

(a) $Z = 1 + g\,e^{-\beta\varepsilon}$ and $p_U = g\,e^{-\beta\varepsilon}/(1 + g\,e^{-\beta\varepsilon})$.

(b) Half are unfolded when $g\,e^{-\varepsilon/k_BT_m} = 1$, so $T_m = \varepsilon/(k_B\ln g)$: the energy divided by the entropy of unfolding.

(c) $\ln g = \varepsilon/RT_m = 2.00\times 10^{5}/(8.314\times 330) = 72.9$, so $g = 5\times 10^{31}$. Per residue this is $e^{0.729} = 2.1$ conformations: a doubling of the number of states of each residue is enough to balance 200 kJ/mol.

(d) The unfolded macrostate has the free energy $F_U = \varepsilon - k_BT\ln g$ and the folded one $F_F = 0$, so $\Delta F = \varepsilon - RT\ln g = 200 - 0.606\,T$ kJ/mol with $T$ in kelvin. At 310 K, $\Delta F = +12.1$ kJ/mol and $p_U = 0.009$. At 350 K, $\Delta F = -12.1$ kJ/mol and $p_U = 0.985$. A change of 40 K takes the protein from 99% folded to 98% unfolded, because the two large terms nearly cancel.
:::

#### Problem 6: An ideal gas by counting

For $N$ atoms of an ideal gas in a volume $V$ the number of microstates grows as $\Omega \propto V^N E^{3N/2}$. (a) Explain the factor $V^N$ with the counting of Lecture 1.1. (b) Use the slope of $\ln\Omega$ with respect to $E$ to find the energy as a function of temperature. (c) In Lecture 2.1 the pressure is $p/T = (\partial S/\partial V)_{E,N}$. Find the equation of state. (d) Two such gases with $N_1$ and $N_2$ atoms share a total energy. Find the most probable split and the width of the distribution around it. How does the relative width depend on the size?

#### Problem 7: A molecule with three levels

A molecule has three states with energies 0, $\varepsilon$ and $3\varepsilon$. (a) Write $Z$ for one molecule and for $N$ independent molecules. (b) Find the mean energy and the variance of the energy. (c) Plot the populations of the three states, the mean energy, and the heat capacity against $k_BT/\varepsilon$. (d) Find the entropy in the limits of low and of high temperature, and explain both values by counting.

#### Problem 8: Project: a small solid becomes Boltzmann

Simulate two Einstein solids that exchange quanta, as in the widget: a small one with $N_A = 3$ oscillators and a large one with $N_B = 300$, sharing $q = 300$ quanta. At each step move one quantum from a randomly chosen oscillator that has one to another randomly chosen oscillator. (a) Record the number of quanta $q_A$ in the small solid over $10^6$ steps and plot its histogram. (b) The number of microstates of the small solid with $q_A$ quanta is $\Omega_A(q_A) = (q_A + 2)(q_A + 1)/2$. Divide the histogram by it and plot the logarithm of the result against $q_A$. What is the shape, and what does its slope measure? (c) Compare the slope with the temperature of the large solid from Problem 1. (d) Repeat with $N_B = 30$ and $q = 30$. Where does the Boltzmann distribution fail, and which step of its derivation is no longer valid?
