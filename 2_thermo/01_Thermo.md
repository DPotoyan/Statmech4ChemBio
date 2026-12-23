---
kernelspec:
  name: python3
  display_name: Python 3
---

# Equilibrium, the First Law and Entropy

[Slides for this lecture](https://dpotoyan.github.io/Statmech4ChemBio/slides/2_thermo/01_Thermo.html)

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

- **Thermodynamics** describes matter in equilibrium with a handful of macroscopic variables and no reference to molecules. An equilibrium state is a point in **thermodynamic space**, whose coordinates are the energy $E$ and the **work coordinates** $\mathbf{X} = (V, N, \dots)$, all of them **extensive**.
- The **first law**, $dE = \delta Q + \delta W$, says that energy is conserved. $E$ is a state function; the heat $Q$ and the work $W$ depend on the path.
- **Planck's principle**: an adiabatic process that brings every work coordinate back to its starting value can never lower the energy. Stirring warms water; nothing stirs it cold.
- From Planck's principle, the states that can be reached from a given state without heat lie on one side of a surface, the **quasistatic adiabat**. Adiabats never cross, and the number that labels them is the **entropy** $S(E, \mathbf{X})$. In every adiabatic process $\Delta S \geq 0$, with equality only when the process is reversible.
- **Temperature** is defined by $1/T = (\partial S/\partial E)_{\mathbf{X}}$. A reversible heat exchange changes the entropy by $\delta Q/T$, and with a bath at $T_{bath}$ the **Clausius inequality** $dS \geq \delta Q/T_{bath}$ holds for every process.
- The **Gibbs relation** $dE = T\,dS - p\,dV + \mu\,dN$ connects neighboring equilibrium states. Because it relates state functions only, it computes $\Delta S$ even for an irreversible process such as free expansion, where $\Delta S = Nk_B\ln(V_2/V_1)$.

:::

### Ice water at 0 °C

```{code-cell} python
:tags: [hide-input]
# fig: thermo_ice_water
c_ice, c_water, L_melt = 2.09, 4.18, 334.0            # J/(g K), J/(g K), J/g at 1 atm
Q_melt0 = 20 * c_ice                                   # heat to bring 1 g of ice from -20 to 0 C
Q = np.array([0, Q_melt0, Q_melt0 + L_melt, Q_melt0 + L_melt + 40 * c_water])
T = np.array([-20, 0, 0, 40])

fig, ax = plt.subplots(figsize=(7.4, 3.6))
ax.axvspan(Q[1], Q[2], color=TEAL, alpha=0.10, lw=0)
ax.plot(Q, T, color=TEAL, lw=2.8)
ax.axhline(0, color=GRAY, lw=0.8, ls=":")
for x, lab, col in [(Q[1] / 2, "ice", "black"), ((Q[1] + Q[2]) / 2, "ice + water", TEAL), ((Q[2] + 560) / 2, "water", "black")]:
    ax.text(x, 47, lab, color=col, fontsize=13, ha="center", va="bottom")
ax.text(552, -22, "1 g of water at 1 atm", color="black", fontsize=11.5, ha="right")
ax.set_xlabel("heat added (J)")
ax.set_ylabel("temperature (°C)")
ax.set_xlim(0, 560); ax.set_ylim(-25, 45)
plt.show()
```

Fig. The temperature of 1 g of water, starting as ice at −20 °C, as heat is added at a constant pressure of 1 atm. The flat stretch (shaded) is melting: 334 J go in, from 42 J to 376 J, while the temperature stays at 0 °C.

- **Temperature and pressure do not fix the state.** At 0 °C and 1 atm the glass can hold any proportion of ice and water. The heat added, and with it the energy, the volume and the entropy, can be anything along the shaded stretch.
- **Extensive quantities do fix it.** Read the plot from the horizontal axis: each value of the heat added gives exactly one state. This is why thermodynamic space is built on extensive variables.

The glass of ice water raises the questions this lecture answers:

- **What fixes an equilibrium state?** Which variables are the coordinates, and which are derived from them?
- **Why do some changes run only one way?** Heat flows from hot to cold, and stirring warms the water, but no amount of stirring has ever frozen it.
- **What is temperature?** A thermometer reads it, but what quantity does it measure?

Thermodynamics answers all three without molecules, from two laws and the idea of an equilibrium state. The rest of the course derives the same results by counting microstates, which is why it is worth seeing first how much follows without them.

### Thermodynamic space

#### Extensive and intensive variables

- **Extensive variables are additive.** Put two copies of a system side by side and the energy $E$, the volume $V$, the number of molecules $N$ and, as we will see, the entropy $S$ all double.
- **Intensive variables do not depend on size.** Temperature $T$, pressure $p$ and chemical potential $\mu$ are the same in each half of a uniform system. They come in **conjugate pairs** with the extensive ones, $T$ with $S$, $p$ with $V$ and $\mu$ with $N$, and are defined as derivatives of them later in this lecture.
- **Only the extensive variables are coordinates.** The ice water shows why: an intensive variable can stay fixed while the state changes.

:::{tip} **Going further: why is energy extensive?**
:class: dropdown

For $N$ interacting molecules the energy contains the interactions between them, so additivity, $E = E_1 + E_2$ for two halves, is not obvious. It holds when the interactions are **short ranged**: only molecules near the dividing surface interact across it, and their number grows like the area, $N^{2/3}$, while the energy grows like $N$. The interface energy becomes negligible for a macroscopic system. In three dimensions a pair potential must decay faster than $r^{-3}$ for this argument to work.

Additivity fails for a handful of molecules, for gravitating matter and, to some degree, for a small protein whose surface atoms are a large fraction of the whole. Thermodynamics as presented here is the theory of large, short-ranged systems.
:::

#### Equilibrium states

A system is in **equilibrium** when nothing macroscopic changes and there are no flows of energy or matter. Equilibrium is relative to the **time of observation**: a glass of water on the table is in equilibrium over minutes, but over days it evaporates. Thermodynamics deals with states that are unchanging on the time scale we care about.

:::{important} **Thermodynamic space**

$$
(E, \mathbf{X}), \qquad \mathbf{X} = (V, N_1, N_2, \dots)
$$

- $E$: the internal energy of the system.
- $\mathbf{X}$: the **work coordinates**, extensive variables that can be changed by mechanical or chemical means: the volume, the amount of each species and, when needed, a length, an area or a magnetization.
- Each equilibrium state is one point of this space, and every state function, such as $T$, $p$ or $S$, has a single value at each point, however the state was prepared.
:::

```{code-cell} python
:tags: [hide-input]
# fig: thermo_space
fig, ax = plt.subplots(figsize=(5.6, 3.9))
s = np.linspace(0, 1, 200)
Vq, Eq = 1.0 + 2.2 * s, 2.9 - 1.9 * s + 0.55 * np.sin(2 * np.pi * s)          # a quasistatic path from A to B
ax.plot(Vq, Eq, color=TEAL, lw=2.8)
ax.plot(Vq[0] + (Vq[-1] - Vq[0]) * s, Eq[0] + (Eq[-1] - Eq[0]) * s + 2.6 * np.sin(np.pi * s) * (1 - 0.3 * s),
        color=ORANGE, lw=2.4, ls=(0, (5, 4)))                                  # an irreversible process, drawn dashed
ax.plot([Vq[0], Vq[-1]], [Eq[0], Eq[-1]], "o", color="k", ms=8)
ax.text(Vq[0] - 0.12, Eq[0] - 0.05, "A", fontsize=15, ha="right", va="center")
ax.text(Vq[-1] + 0.12, Eq[-1] - 0.05, "B", fontsize=15, va="center")
ax.text(0.6, 0.75, "quasistatic:\nequilibrium states\nall the way", color=TEAL, fontsize=12)
ax.text(2.1, 4.45, "irreversible: no state in between\nis an equilibrium state", color=ORANGE, fontsize=12, ha="center")
ax.set_xlim(0.4, 3.9); ax.set_ylim(0.4, 4.9)
ax.set_xticks([]); ax.set_yticks([])
ax.set_xlabel(r"work coordinate, e.g. volume $V$"); ax.set_ylabel(r"energy $E$")
plt.show()
```

Fig. Two processes between the same equilibrium states A and B. The teal curve is a **quasistatic process**: a continuous sequence of equilibrium states, so it is a curve in thermodynamic space. The orange process, a sudden expansion for example, passes through states with flows and gradients that are not points of the space at all; it is drawn dashed for that reason.

- **State functions do not care about the path.** $\Delta E$, $\Delta S$ and $\Delta V$ are the same for both processes, because they depend on A and B only.
- **Heat and work do care.** They describe how energy was transferred along the way, so they are different for the two processes.

#### Quasistatic, reversible and slow

Thermodynamics computes the change between A and B by inventing a convenient quasistatic path between them, along which every state is an equilibrium state. Two related words need to be kept apart.

- **Quasistatic**: the system passes through a continuous sequence of its own equilibrium states.
- **Reversible**: the process can be run backward so that the system *and everything it interacted with* return to their initial states. A process is reversible when it is quasistatic for every part that takes part in it.
- **Slow is not enough.** Let a gas leak through a pinhole from one chamber into an empty one. If the hole is small enough, each chamber passes through equilibrium states, slowly. The two chambers together do not: they sit at different pressures throughout, and no slow process will push the gas back. The leak is quasistatic for each chamber and still irreversible. Every reversible process is quasistatic, but not the other way around.

```{code-cell} python
:tags: [hide-input]
# fig: thermo_processes
rng = np.random.default_rng(3)

def gas(ax, x0, x1, y0, y1, n, color=TEAL):
    """n molecules scattered uniformly in a box."""
    ax.plot(rng.uniform(x0 + 0.05, x1 - 0.05, n), rng.uniform(y0 + 0.05, y1 - 0.05, n), "o", color=color, ms=3.6, mew=0)

fig, axes = plt.subplots(1, 3, figsize=(10.4, 3.3), gridspec_kw={"wspace": 0.22})
wall = dict(color="#495057", lw=2.4, solid_capstyle="butt")
for ax in axes:
    ax.set_xlim(-0.25, 2.25); ax.set_ylim(-0.62, 1.62); ax.set_aspect("equal"); ax.axis("off")

ax = axes[0]                                           # a piston unloaded one grain at a time
ax.plot([0.45, 0.45, 1.55, 1.55], [1.3, 0, 0, 1.3], **wall)
gas(ax, 0.45, 1.55, 0, 0.74, 34)
ax.add_patch(plt.Rectangle((0.47, 0.76), 1.06, 0.1, color=GRAY, lw=0))
gx = np.arange(0.56, 1.46, 0.085)
ax.plot(gx, np.full(gx.size, 0.9), "o", color=ORANGE, ms=4.6, mew=0)
ax.plot(gx[:-2] + 0.043, np.full(gx.size - 2, 0.972), "o", color=ORANGE, ms=4.6, mew=0)
ax.plot(1.9, 1.2, "o", color=ORANGE, ms=4.6, mew=0)
ax.annotate("", xy=(1.84, 1.19), xytext=(1.42, 1.0), arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=1.4, connectionstyle="arc3,rad=-0.3"))
ax.text(1.0, 1.5, "reversible", color=TEAL, fontsize=13, ha="center", fontweight="bold")
ax.text(1.0, -0.14, "one grain off at a time:\nequilibrium at every step", color=TEAL, fontsize=12, ha="center", va="top")

ax = axes[1]                                           # a leak through a pinhole
ax.plot([0, 2, 2, 0, 0], [0.1, 0.1, 1.2, 1.2, 0.1], **wall)
ax.plot([1, 1], [0.1, 0.6], **wall); ax.plot([1, 1], [0.7, 1.2], **wall)
gas(ax, 0, 1, 0.1, 1.2, 44); gas(ax, 1, 2, 0.1, 1.2, 5)
ax.annotate("", xy=(1.3, 0.65), xytext=(0.82, 0.65), arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=1.8))
ax.text(1.0, 1.5, "quasistatic, irreversible", color=ORANGE, fontsize=13, ha="center", fontweight="bold")
ax.text(1.0, -0.14, "pinhole leak: each side in\nequilibrium, not with the other", color=ORANGE, fontsize=12, ha="center", va="top")

ax = axes[2]                                           # free expansion
ax.plot([0, 2, 2, 0, 0], [0.1, 0.1, 1.2, 1.2, 0.1], **wall)
ax.plot([1, 1], [0.1, 1.2], color=GRAY, lw=1.6, ls=(0, (3, 3)))
gas(ax, 0, 1, 0.1, 1.2, 46); gas(ax, 1, 1.4, 0.1, 1.2, 8)
for y in (0.38, 0.65, 0.92):
    ax.annotate("", xy=(1.85, y), xytext=(1.3, y), arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=1.8))
ax.text(1.0, 1.5, "not quasistatic", color=ORANGE, fontsize=13, ha="center", fontweight="bold")
ax.text(1.0, -0.14, "divider removed: a rush,\nno equilibrium on the way", color=ORANGE, fontsize=12, ha="center", va="top")
plt.show()
```

Fig. Three ways for a gas to expand. Left: a piston loaded with sand is unloaded one grain at a time, so the gas is in equilibrium at every step and putting the grains back undoes everything. Middle: a slow leak through a pinhole, quasistatic for each chamber. Right: free expansion after a divider is removed, which is not quasistatic at all.

- **Teal is reversible, orange is not.** Only the grain-by-grain expansion can be run backward with the gas and its surroundings both restored.
- **The middle panel is the trap.** Each chamber passes through equilibrium states, as slowly as you like, yet the two are never in equilibrium with each other and the gas never goes back through the hole by itself.

### The first law

Energy can enter a system in two ways: as **work**, when a work coordinate changes under a force we can control (a piston moves, molecules are added), and as **heat**, everything else, the energy that crosses the wall without any work coordinate changing.

:::{important} **First law of thermodynamics**

$$
dE = \delta Q + \delta W
$$

- $dE$: an **exact differential**. The change of $E$ between two states is the same along every path.
- $\delta Q$, $\delta W$: **inexact differentials**, the heat and the work received along a particular path. Neither is the change of any function of state.
- Signs: positive when energy enters the system. Along a quasistatic path the work is $\delta W = -p\,dV + \mu\,dN + \dots$, one force times the change of its coordinate, so an expanding gas, $dV > 0$, has $\delta W < 0$.
- **Adiabatic** means $\delta Q = 0$: a thermally insulating wall. Then $dE = \delta W$, and the energy of any state can be measured as the adiabatic work needed to reach it.
:::

```{code-cell} python
:tags: [hide-input]
# fig: thermo_signs
fig, ax = plt.subplots(figsize=(6.4, 3.5))
ax.set_xlim(0, 10); ax.set_ylim(0, 5.5); ax.axis("off")
ax.add_patch(plt.Rectangle((3.6, 1.2), 2.8, 3.0, fc="#f1f3f5", ec="#495057", lw=2))
ax.text(5.0, 2.95, "system", fontsize=14, ha="center"); ax.text(5.0, 2.25, "$E$", fontsize=17, ha="center")
for y, sym, what in [(3.55, "Q", "heat"), (1.85, "W", "work")]:
    ax.annotate("", xy=(3.5, y), xytext=(1.5, y), arrowprops=dict(arrowstyle="-|>", color=CARDINAL, lw=3, mutation_scale=22))
    ax.text(2.45, y + 0.2, f"${sym} > 0$", color=CARDINAL, fontsize=14, ha="center", va="bottom")
    ax.text(2.45, y - 0.2, f"{what} in", color=CARDINAL, fontsize=12, ha="center", va="top")
    ax.annotate("", xy=(8.5, y), xytext=(6.5, y), arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=3, mutation_scale=22))
    ax.text(7.55, y + 0.2, f"${sym} < 0$", color=TEAL, fontsize=14, ha="center", va="bottom")
    ax.text(7.55, y - 0.2, f"{what} out", color=TEAL, fontsize=12, ha="center", va="top")
ax.text(2.45, 5.0, "energy enters: $E$ rises", color=CARDINAL, fontsize=12.5, ha="center")
ax.text(7.55, 5.0, "energy leaves: $E$ falls", color=TEAL, fontsize=12.5, ha="center")
ax.text(2.45, 0.35, "bath warmer, or\ngas compressed", color="black", fontsize=11.5, ha="center", va="center")
ax.text(7.55, 0.35, "bath colder, or\ngas expands", color="black", fontsize=11.5, ha="center", va="center")
plt.show()
```

Fig. The sign convention of the first law. Heat and work are counted from the point of view of the system: positive when they bring energy in (red), negative when they take it out (teal).

- **One rule for both.** $Q > 0$ and $W > 0$ raise $E$; $Q < 0$ and $W < 0$ lower it.
- **Read the sign of the work from the volume.** A compressed gas receives work, $W > 0$. An expanding gas does work on its surroundings, $W < 0$.

:::{note} **Example: the same states, different work**

One mole of an ideal gas at 298 K doubles its volume in two ways. (a) It expands into an evacuated chamber of equal size (**free expansion**), inside an insulating box. (b) It pushes a piston out slowly while in contact with a bath at 298 K. Find $\Delta E$, $W$ and $Q$ for each.

**Solution.** The energy of an ideal gas depends on its temperature only, and the final temperature is 298 K both times, so $\Delta E = 0$ for both. In (a) the gas pushes against nothing, $W = 0$, and the box is insulating, $Q = 0$. In (b) the gas does work on the piston:

$$
W = -\int_{V}^{2V} p\,dV' = -RT\int_V^{2V}\frac{dV'}{V'} = -RT\ln 2 = -1.72\ \text{kJ}, \qquad Q = \Delta E - W = +1.72\ \text{kJ}
$$

Same initial state, same final state, same $\Delta E$, but different heat and work. We return to these two processes at the end of the lecture to compute their entropy changes.
:::

The widget puts this mole of gas in a cylinder with a piston. Double its volume in three ways, slowly in a bath, slowly with insulated walls, and freely behind a divider, and read the heat and the work of each.

```{anywidget} ../widgets/piston.mjs
{"entropy": false}
```

- **The same doubling, three different ledgers.** In the bath, $W = -1.72$ kJ and $Q = +1.72$ kJ. With insulated walls, $Q = 0$ and $W = \Delta E = -1.38$ kJ, and the gas cools to 188 K. In free expansion $Q = W = 0$.
- **$\Delta E = Q + W$ in every column.** Heat and work change with the path; their sum depends on the end states only.
- **The sign follows the energy.** A red entry is energy entering the gas, a teal entry is energy leaving it.

### The second law

The first law forbids nothing that conserves energy. Yet a hot coffee never draws heat from the room to get hotter, and stirring water warms it while nothing stirs it cold. The second law is the statement of this one-way character. Following Oono, we start from the version closest to everyday experience.

#### Planck's principle

:::{important} **Planck's principle**

For an adiabatic process in which every work coordinate returns to its initial value,

$$
\Delta E \geq 0
$$

- **Adiabatic**: no heat exchanged, $Q = 0$, so $\Delta E = W$.
- **Work coordinates return**: the volume, the amounts and so on end where they started; only $E$ may differ.
- Mechanical manipulation of a thermally isolated system can put energy in (stirring, rubbing, shaking) but can never take it out. Equality holds only for a reversible cycle.
:::

```{code-cell} python
:tags: [hide-input]
# fig: thermo_planck
fig, ax = plt.subplots(figsize=(5.2, 3.9))
xL = 0.7
ax.plot([xL, xL], [0.15, 1.0], color="k", lw=2.2)
for y, lab in [(0.78, "B"), (0.38, "A")]:
    ax.plot(xL, y, "o", ms=10, mfc="white", mec="k", mew=1.8)
    ax.text(xL + 0.04, y, lab, fontsize=15, va="center")
ax.annotate("", xy=(xL - 0.01, 0.40), xytext=(xL - 0.01, 0.76),
            arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=2.2, ls="--", connectionstyle="arc3,rad=0.9"))
ax.plot([0.36, 0.48], [0.52, 0.64], color=CARDINAL, lw=4); ax.plot([0.36, 0.48], [0.64, 0.52], color=CARDINAL, lw=4)
ax.text(0.33, 0.58, "adiabatically,\nnever", color=CARDINAL, fontsize=12.5, ha="right", va="center")
ax.annotate("", xy=(xL + 0.17, 0.76), xytext=(xL + 0.17, 0.40), arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=2.2))
ax.text(xL + 0.21, 0.58, "stirring,\nfriction", color=TEAL, fontsize=12.5, va="center")
ax.set_xlim(-0.12, 1.15); ax.set_ylim(0.1, 1.05)
ax.set_xticks([xL]); ax.set_xticklabels([r"$\mathbf{X}$"]); ax.set_yticks([])
ax.set_xlabel("work coordinates"); ax.set_ylabel(r"energy $E$")
plt.show()
```

Fig. Two states with the same work coordinates $\mathbf{X}$ (black line) and different energies. Adiabatic work can take the system from A up to B, for example by stirring, but no adiabatic process returns it from B down to A (orange, crossed out).

- **Up is easy, down needs a cold body.** To get from B to A the energy has to leave as heat.
- **This is all the second law says**, in its plainest form. Everything else in this section follows from it.

:::{note} **Example: bend a sheet and let go**

Bend a stiff elastic sheet slowly with your hands, then let go. It snaps back flat. Compare the flat sheet after the snap with the flat sheet before you bent it. What happened to the work you did?

**Solution.** While you bend the sheet slowly you do work $W > 0$ on it, stored as elastic energy. When you let go, nothing pushes on the sheet, so $W = 0$ during the snap, and it happens too fast for heat to leave, $Q = 0$. The sheet ends flat, with its work coordinate back where it started, and with energy higher by the $W$ you put in. That is an adiabatic cycle with $\Delta E = W > 0$, exactly what Planck's principle allows. The stored elastic energy has become vibration of the material: the sheet is slightly warmer. The reverse, a flat sheet cooling down while it bends itself, would be an adiabatic cycle with $\Delta E < 0$, and it never happens.
:::

#### What can be reached without heat

Planck's principle has a geometric consequence that organizes all of thermodynamics. Take an equilibrium state $P$, and draw the line $L$ of states that share some other set of work coordinates and differ only in energy. Moving along $L$ requires heat, or stirring.

```{code-cell} python
:tags: [hide-input]
# fig: thermo_reachable
fig, ax = plt.subplots(figsize=(5.6, 4.0))
xP, yP, xL = 0.22, 0.36, 0.78
yQ, yB, yA = 0.56, 0.84, 0.30
ax.add_patch(plt.Rectangle((xL - 0.018, 0.08), 0.036, yQ - 0.08 - 0.02, color=CARDINAL, alpha=0.22, lw=0))
ax.plot([xL, xL], [0.08, 1.0], color="k", lw=2.2)
s = np.linspace(0, 1, 100)
ax.plot(xP + (xL - xP) * s, yP + (yQ - yP) * (1.6 * s - 0.6 * s**2), color=TEAL, lw=2.8, label="quasistatic adiabat")
ax.plot(xP + (xL - xP) * s, yP + (yB - yP) * np.sqrt(s), color=ORANGE, lw=2.2, ls=(0, (5, 4)), label="irreversible, adiabatic")
ax.plot(xP + (xL - xP) * s, yP + (yA - yP) * s, color=GRAY, lw=1.6, ls=":", label="impossible without heat")
ax.plot(xP, yP, "o", color="k", ms=9); ax.text(xP - 0.03, yP, "P", fontsize=15, ha="right", va="center")
for y, lab in [(yB, "B"), (yQ, "Q"), (yA, "A")]:
    ax.plot(xL, y, "o", ms=10, mfc="white", mec="k", mew=1.8)
    ax.text(xL + 0.04, y, lab, fontsize=15, va="center")
ax.text(xL - 0.03, 1.0, "L", fontsize=14, ha="right", va="top")
handles, labels = ax.get_legend_handles_labels()
handles.append(plt.Rectangle((0, 0), 1, 1, color=CARDINAL, alpha=0.22, lw=0)); labels.append("out of reach from P")
ax.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=11.5, columnspacing=1.4)
ax.set_xlim(0, 1.15); ax.set_ylim(0.05, 1.05)
ax.set_xticks([]); ax.set_yticks([])
ax.set_xlabel("work coordinates"); ax.set_ylabel(r"energy $E$")
plt.show()
```

Fig. From the state $P$, a slow adiabatic change of the work coordinates (teal) arrives at one state $Q$ on the line $L$. States above $Q$, such as $B$, can also be reached without heat, irreversibly (orange, dashed). States below $Q$, such as $A$, cannot be reached from $P$ by any adiabatic process (gray dots, red band).

Three facts follow, each by building an adiabatic cycle and asking Planck's principle about it:

- **Only one state on $L$ is reached quasistatically.** Quasistatic adiabatic processes can be run backward. If two states $Q$ and $Q'$ on $L$ were both reachable this way, then $Q \to P \to Q'$ and $Q' \to P \to Q$ would both be adiabatic and both return the work coordinates. One of them lowers the energy, which Planck's principle forbids. So $Q' = Q$.
- **Everything above $Q$ is reachable.** Go from $P$ to $Q$ slowly, then stir at fixed work coordinates.
- **Nothing below $Q$ is reachable.** If some $A$ below $Q$ could be reached from $P$ adiabatically, then $Q \to P$, the slow step run backward, followed by $P \to A$ would be an adiabatic process that returns the work coordinates and lowers the energy.

So the quasistatic adiabat through $P$ divides thermodynamic space into the part that $P$ can reach without heat and the part it cannot.

#### Entropy labels the adiabats

Through every state passes one quasistatic adiabat, and two different adiabats can never cross: at a crossing point $R$, both would be the unique quasistatic adiabat through $R$. Thermodynamic space is therefore **foliated** into non-intersecting surfaces, stacked one above the other like the pages of a book. Give each one a number, increasing upward. That number is the **entropy**.

```{code-cell} python
:tags: [hide-input]
# fig: thermo_adiabats
V = np.linspace(0.45, 3.2, 300)
fig, ax = plt.subplots(figsize=(6.6, 4.2))
cs = [0.45, 0.85, 1.35, 1.95, 2.65]
for i, c in enumerate(cs):
    E = c * V**(-2 / 3)                                # monatomic ideal gas: E V^(2/3) is constant on an adiabat
    hot = i == 2
    ax.plot(V, E, color=TEAL if hot else GRAY, lw=2.8 if hot else 1.6,
            label="slow, insulated: $S$ stays fixed" if hot else None)
    ax.text(3.26, c * 3.2**(-2 / 3), f"$S_{i + 1}$", color=TEAL if hot else "black", fontsize=13, va="center")
ax.annotate("", xy=(1.0, 2.6), xytext=(1.0, 0.47), arrowprops=dict(arrowstyle="-|>", color=CARDINAL, lw=2.2, mutation_scale=18))
ax.plot([], [], color=CARDINAL, lw=2.2, label="heat in at fixed $V$: $S$ goes up")
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=11.5, columnspacing=1.4)
ax.set_xlim(0.4, 3.5); ax.set_ylim(0, 3.2)
ax.set_xlabel(r"volume $V$"); ax.set_ylabel(r"energy $E$")
plt.show()
```

Fig. Quasistatic adiabats of a monatomic ideal gas, $EV^{2/3} = \text{const}$ (derived in Problem 6), labeled $S_1 < S_2 < \dots < S_5$. Slow compression or expansion in an insulated cylinder moves the gas along one adiabat (teal); adding heat at fixed volume moves it up to the next (red).

- **The adiabats never cross.** Each state sits on exactly one of them, so the label $S$ is a function of the state.
- **Adiabatic processes go up or stay.** By the previous section, from any state the only adiabatically reachable states are on the same adiabat or above it.

:::{important} **Second law: entropy never decreases without heat**

For every adiabatic process,

$$
\Delta S \geq 0
$$

- $S$: the **entropy**, a state function constant on each quasistatic adiabat and increasing with energy at fixed work coordinates, $(\partial S/\partial E)_{\mathbf{X}} > 0$.
- Equality holds only for a reversible adiabatic process, which stays on its adiabat.
- An isolated system is a special case: when a constraint inside it is released, its entropy can only grow.
:::

The widget lets you move a gas around its thermodynamic space. Follow the three steps of the task at its top: leave the starting adiabat with one stir, then try to return using only adiabatic moves.

```{anywidget} ../widgets/adiabats.mjs
{"V": 1.2, "E": 1.2}
```

- **Slow moves are reversible.** Compress and expand slowly in any order: the gas stays on the starting adiabat, and the entropy meter stays at zero.
- **Every fast adiabatic move raises $S$.** Stirring, free expansion and a hard push all land above the current adiabat. After any of them the start is out of reach without heat.
- **Only cooling goes down.** Removing heat is the one move that lowers the entropy of the gas.

#### The fundamental equation

The entropy as a function of the coordinates holds everything thermodynamics can say about a substance. Because $S$ increases with $E$ at fixed $\mathbf{X}$, the relation can be solved for the energy, and the two forms carry the same information.

:::{important} **Fundamental equation**

$$
S = S(E, \mathbf{X}) \qquad\Longleftrightarrow\qquad E = E(S, \mathbf{X})
$$

- $S(E, \mathbf{X})$: the **entropy representation**, natural after the construction above; for a simple fluid, $S(E, V, N)$.
- $E(S, \mathbf{X})$: the **energy representation**, used when the free energies are built in Lecture 2.2.
- $S$ is **additive and extensive**: two systems side by side have $S = S_1 + S_2$, and $S(\lambda E, \lambda\mathbf{X}) = \lambda S(E, \mathbf{X})$. This turns the numbering of the adiabats into a quantity with a scale, fixed up to a choice of units (see the note below).
:::

:::{tip} **Going further: which label?**
:class: dropdown

The construction fixes which states share an entropy, but any increasing relabeling, $S \to f(S)$, would label the same adiabats. Two further requirements pin the label down. It must be **additive**, the entropy of two systems side by side being the sum of their entropies, and **extensive**, $S(\lambda E, \lambda\mathbf{X}) = \lambda S(E, \mathbf{X})$. Together they leave only $S \to aS + b$ with $a > 0$, and $a$ is a choice of units, fixed in the next section by requiring $1/T = \partial S/\partial E$ to agree with the gas thermometer. Lieb and Yngvason (*Physics Reports* **310**, 1, 1999) give a careful version of this argument; Oono's book follows the route of this lecture.
:::

### Temperature and heat

#### Temperature

Heat is what moves a system from one adiabat to the next. Add a small amount of heat $\delta Q$ slowly at fixed work coordinates. No work is done, so the energy rises by $dE = \delta Q$, and the state jumps from the adiabat labeled $S$ to the one labeled $S + dS$. The temperature compares the two steps: it is the energy it costs to climb one unit of entropy.

:::{important} **Temperature and reversible heat**

$$
\frac{1}{T} \equiv \left(\frac{\partial S}{\partial E}\right)_{\mathbf{X}}, \qquad\qquad dS = \frac{\delta Q_{rev}}{T}
$$

- $T$: the **temperature**, positive because $S$ grows with $E$. With $S$ in units of $k_B$ per molecule it agrees with the ideal gas thermometer (Problem 6).
- **The jump between adiabats.** At fixed work coordinates $dE = \delta Q$, so $dS = S(E + \delta Q, \mathbf{X}) - S(E, \mathbf{X}) = \delta Q/T$.
- **Slow work does not change this.** Quasistatic adiabatic work moves the state along an adiabat, at constant $S$. So in any reversible process only the heat changes the entropy, and $dS = \delta Q_{rev}/T$ whether or not work is done at the same time.
:::

```{code-cell} python
:tags: [hide-input]
# fig: thermo_step
V = np.linspace(0.45, 3.2, 300)
fig, ax = plt.subplots(figsize=(6.4, 4.2))
c1, c2 = 1.02, 1.64                                    # E V^(2/3) on two neighboring adiabats, S and S + dS
for c, lab in [(c1, "$S$"), (c2, "$S + dS$")]:
    ax.plot(V, c * V**(-2 / 3), color=TEAL, lw=2.8, label="neighboring adiabats" if c == c1 else None)
    ax.text(3.26, c * 3.2**(-2 / 3), lab, color=TEAL, fontsize=13, va="center")
for Vh in [1.0, 2.8]:                                  # the same entropy step at a small and at a large volume
    lo, hi = c1 * Vh**(-2 / 3), c2 * Vh**(-2 / 3)
    ax.plot([Vh, Vh], [0, lo], color=GRAY, lw=1, ls=":")
    ax.annotate("", xy=(Vh, hi), xytext=(Vh, lo), arrowprops=dict(arrowstyle="-|>", color=CARDINAL, lw=2.6, mutation_scale=18, shrinkA=0, shrinkB=0))
ax.plot([], [], color=CARDINAL, lw=2.6, label=r"heat at fixed $V$:  $\delta Q = T\,dS$")
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=11.5, columnspacing=1.4)
ax.set_xlim(0.4, 3.8); ax.set_ylim(0, 2.9)
ax.set_xticks([1.0, 2.8]); ax.set_xticklabels(["compressed: hot", "expanded: cold"]); ax.set_yticks([])
ax.set_xlabel(r"volume $V$"); ax.set_ylabel(r"energy $E$")
plt.show()
```

Fig. Two neighboring adiabats of a monatomic ideal gas, labeled $S$ and $S + dS$ (teal). Heat added at fixed volume (red arrows) lifts the gas from one to the other. The entropy step is the same for both arrows; the heat it takes is larger where the gas is compressed and hot than where it is expanded and cold.

- **$\delta Q = T\,dS$ is the height of the step.** At fixed volume, the energy gap between two neighboring adiabats is the temperature times their difference in entropy.
- **Hot means the adiabats are far apart in energy.** Compress the gas slowly and it stays on its adiabat while the next one moves away: the same gain in entropy now costs more heat.
- **Cold means a little heat goes a long way.** Where the adiabats crowd together, a small $\delta Q$ crosses many of them.

This picture already explains which way heat flows. Put a hot body at $T_{hot}$ and a cold one at $T_{cold}$ in contact inside an insulating box, and let a small amount of heat $\delta Q > 0$ pass from the hot body to the cold one. Neither volume changes, so no work is done and each body's entropy changes by the heat it receives over its own temperature. Entropy is additive, so the entropy of the pair is the sum of the two.

```{code-cell} python
:tags: [hide-input]
# fig: thermo_heatflow
fig, ax = plt.subplots(figsize=(6.6, 3.3))
ax.set_xlim(0, 10); ax.set_ylim(0, 5); ax.axis("off")
ax.add_patch(plt.Rectangle((0.5, 1.45), 9.0, 3.2, fc="none", ec=GRAY, lw=5, alpha=0.45))        # the insulating box
ax.text(5.0, 4.82, "insulated: nothing else changes", color="black", fontsize=11.5, ha="center", va="bottom")
for x, col, name in [(1.2, CARDINAL, "hot"), (6.0, TEAL, "cold")]:
    ax.add_patch(plt.Rectangle((x, 1.95), 2.8, 2.2, fc=col, ec=col, alpha=0.16, lw=0))
    ax.add_patch(plt.Rectangle((x, 1.95), 2.8, 2.2, fc="none", ec=col, lw=2))
    ax.text(x + 1.4, 3.05, f"$T_{{{name}}}$", color=col, fontsize=18, ha="center", va="center")
ax.annotate("", xy=(5.95, 3.05), xytext=(4.05, 3.05), arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=3.2, mutation_scale=24))
ax.text(5.0, 3.3, r"$\delta Q$", color=ORANGE, fontsize=16, ha="center", va="bottom")
ax.text(2.6, 0.62, r"$dS_{hot} = -\dfrac{\delta Q}{T_{hot}}$", color=CARDINAL, fontsize=14, ha="center", va="center")
ax.text(7.4, 0.62, r"$dS_{cold} = +\dfrac{\delta Q}{T_{cold}}$", color=TEAL, fontsize=14, ha="center", va="center")
plt.show()
```

Fig. Two bodies in an insulating box exchange a small amount of heat $\delta Q$ (orange arrow). The hot body (red) loses entropy $\delta Q/T_{hot}$; the cold body (teal) gains $\delta Q/T_{cold}$.

- **The same heat, divided by different temperatures.** The cold body gains more entropy than the hot body loses, because $T_{cold} < T_{hot}$.
- **The pair is isolated,** so the second law applies to the sum of the two changes:

$$
dS_{total} = dS_{hot} + dS_{cold} = -\frac{\delta Q}{T_{hot}} + \frac{\delta Q}{T_{cold}} = \delta Q\left(\frac{1}{T_{cold}} - \frac{1}{T_{hot}}\right) > 0
$$

Heat flowing from hot to cold raises the total entropy, and the reverse would lower it. The flow stops when the two temperatures are equal and $dS_{total} = 0$. Lecture 2.2 turns this into the full set of equilibrium conditions.

#### The Clausius inequality

Most processes are neither adiabatic nor reversible: a reaction in a flask exchanges heat with a water bath while it runs. Enclose the system and a large **bath** at temperature $T_{bath}$ in an insulating box. The bath is so large that it stays in equilibrium whatever the system does, so for the bath every exchange is reversible, and it receives $-\delta Q$ when the system receives $\delta Q$:

$$
dS_{bath} = -\frac{\delta Q}{T_{bath}}, \qquad dS + dS_{bath} \geq 0
$$

:::{important} **Clausius inequality**

$$
dS \geq \frac{\delta Q}{T_{bath}}
$$

- $T_{bath}$: the temperature of the bath that supplies the heat. The system's own temperature need not even be defined during an irreversible step.
- Equality: reversible heat exchange, the system at $T_{bath}$ throughout.
- The excess, $dS_{prod} = dS - \delta Q/T_{bath} \geq 0$, is the **entropy produced** inside the system by friction, viscous flow, diffusion, chemical reactions or free expansion.
- An adiabatic process, $\delta Q = 0$, gives back $dS \geq 0$.
:::

Entropy production shrinks when the heat crosses a smaller temperature difference. Heat 1 kg of water from 0 °C to 50 °C by putting it in contact with $n$ baths in turn, at equally spaced temperatures. Each bit of heat $\delta Q$ leaves a bath at $T_{bath}$ and enters water that is colder, so, exactly as for the two bodies above, it produces the entropy $\delta Q\,(1/T_{water} - 1/T_{bath})$. Adding up all the heat,

$$
\Delta S_{prod} = \int\left(\frac{1}{T_{water}} - \frac{1}{T_{bath}}\right)\delta Q \;\approx\; \frac{C\,\Delta T}{2n}\left(\frac{1}{T_i} - \frac{1}{T_f}\right) \;\xrightarrow{\;n \to \infty\;}\; 0
$$

where $C$ is the heat capacity of the water and $\Delta T = T_f - T_i$. With $n$ baths the water is never more than $\Delta T/n$ colder than the bath it touches, so the bracket under the integral, and with it the entropy produced, shrinks in proportion to $1/n$ (Problem 3 works out one and two baths).

```{code-cell} python
:tags: [hide-input]
# fig: thermo_baths
C, Ti, Tf = 4200.0, 273.15, 323.15                     # J/K for 1 kg of water, K

def entropy_produced(n):
    """Water from Ti to Tf through n baths: Delta S_water minus the heat over the bath temperatures."""
    Tb = np.linspace(Ti, Tf, n + 1)
    return C * np.log(Tf / Ti) - np.sum(C * np.diff(Tb) / Tb[1:])

fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.4, 3.8), gridspec_kw={"width_ratios": [1.25, 1], "wspace": 0.32})
Tw = np.linspace(Ti, Tf, 400)
Qw = C * (Tw - Ti) / 1000                               # heat received so far, kJ
ax.plot(Qw, 1000 / Tw, color=TEAL, lw=2.6)
for n, col in [(1, ORANGE), (4, PURPLE)]:
    Tb = np.linspace(Ti, Tf, n + 1)[1:]
    Tbath = Tb[np.minimum(np.searchsorted(Tb, Tw), n - 1)]
    ax.plot(Qw, 1000 / Tbath, color=col, lw=2)
    if n == 1:
        ax.fill_between(Qw, 1000 / Tw, 1000 / Tbath, color=col, alpha=0.15, lw=0)
ax.text(128, 3.39, "water, $1/T_{water}$", color=TEAL, fontsize=12.5)
ax.text(5, 3.05, "one bath at 50 °C, $1/T_{bath}$", color=ORANGE, fontsize=12.5)
ax.text(5, 3.27, "four baths", color=PURPLE, fontsize=12.5)
ax.annotate("shaded gap: entropy\nproduced with one bath", xy=(72, 3.17), xytext=(105, 3.59), color="black", fontsize=11.5,
            arrowprops=dict(arrowstyle="-", color="black", lw=1, shrinkA=2, shrinkB=0))
ax.plot(72, 3.17, "o", color="black", ms=4)
ax.set_ylim(3.03, 3.7)
ax.set_xlabel("heat received by the water (kJ)"); ax.set_ylabel(r"$1/T$ (10$^{-3}$ K$^{-1}$)")

ns = np.array([1, 2, 3, 5, 10, 20, 50, 100])
bx.loglog(ns, [entropy_produced(n) for n in ns], "o", color=TEAL, ms=7)
nn = np.logspace(0, 2, 50)
bx.loglog(nn, C * (Tf - Ti) * (1 / Ti - 1 / Tf) / (2 * nn), color=CARDINAL, lw=2)
bx.text(7, 13, r"$\propto 1/n$", color=CARDINAL, fontsize=14)
bx.set_xlabel("number of baths, $n$"); bx.set_ylabel("entropy produced (J/K)")
plt.show()
```

Fig. Left: $1/T$ of the water (teal) and of the bath it touches, for one bath (orange) and four (purple), against the heat received. The water's entropy change is the area under the teal curve, the baths' loss is the area under their curve, and the shaded gap between them is the entropy produced with one bath, the integral above. Right: the entropy produced for $n$ baths (teal points) and the estimate above (red).

- **The water's entropy change is the same every time,** $C\ln(T_f/T_i) = 706$ J/K, because it depends only on the initial and final states. What changes is how much entropy the baths lose.
- **More baths close the gap.** With four baths the purple staircase hugs the teal curve and the area between them is a quarter of the shaded one. One bath produces 56 J/K, two produce 29 J/K, four produce 15 J/K, and the total falls as $1/n$.
- **Reversible heating is the limit $n \to \infty$:** the bath is at the water's temperature all the way, the gap closes, and no entropy is produced.

:::{tip} **Going further: the efficiency of heat engines**
:class: dropdown

An engine runs in a cycle, taking heat $Q_h > 0$ from a hot bath at $T_h$, giving heat $Q_c < 0$ to a cold bath at $T_c$, and receiving work $W < 0$ (it delivers $-W$). Signs follow the convention of the first law: everything counts as received by the engine.

Over one cycle the engine returns to its initial state, so $\Delta E = Q_h + Q_c + W = 0$ and $\Delta S = 0$. Apply the Clausius inequality to each exchange and add:

$$
0 = \Delta S \geq \frac{Q_h}{T_h} + \frac{Q_c}{T_c} \qquad\Longrightarrow\qquad \frac{-Q_c}{Q_h} \geq \frac{T_c}{T_h}
$$

The efficiency, the delivered work per unit of heat taken in, is then bounded:

$$
\eta = \frac{-W}{Q_h} = 1 + \frac{Q_c}{Q_h} \leq 1 - \frac{T_c}{T_h}
$$

This is the **Carnot efficiency**, reached only by a reversible engine. Any irreversibility produces entropy that must be dumped into the cold bath as extra heat, leaving less work. Problem 7 asks whether a muscle could be a heat engine.
:::

### The Gibbs relation

The entropy representation $S(E, V, N)$ of a simple fluid has three partial derivatives. The first defines the temperature. The other two are fixed by mechanics. In a slow, insulated compression at fixed $N$ the entropy does not change and the energy changes by the mechanical work, $dE = -p\,dV$, so $0 = dE/T + (\partial S/\partial V)_{E,N}\,dV$ gives $(\partial S/\partial V)_{E,N} = p/T$. In the same way the derivative with respect to $N$ defines the **chemical potential** $\mu$, the work of adding a molecule. Solving the differential for $dE$ gives the energy representation.

:::{important} **Gibbs relation**

$$
dE = T\,dS - p\,dV + \mu\,dN \qquad\Longleftrightarrow\qquad dS = \frac{1}{T}\,dE + \frac{p}{T}\,dV - \frac{\mu}{T}\,dN
$$

- $T = (\partial E/\partial S)_{V,N}$, $\;p = -(\partial E/\partial V)_{S,N}$, $\;\mu = (\partial E/\partial N)_{S,V}$: the intensive variables are slopes of the fundamental equation.
- A **state equation** such as $pV = Nk_BT$ is one of these slopes written out for a particular substance, here $p/T = (\partial S/\partial V)_{E,N} = Nk_B/V$. It contains less information than the fundamental equation.
- Along a quasistatic path $T\,dS = \delta Q_{rev}$ and $-p\,dV + \mu\,dN = \delta W$: the Gibbs relation is the first law with heat and work written as changes of state functions.
- It relates neighboring equilibrium states, whatever process connects them. To find $\Delta S$ for an irreversible process, integrate it along any quasistatic path with the same end points.
:::

:::{note} **Example: the entropy of an ideal gas**

A monatomic ideal gas has $E = \tfrac{3}{2}Nk_BT$ and $pV = Nk_BT$. Find its fundamental equation $S(E, V, N)$.

**Solution.** At fixed $N$, substitute $1/T = 3Nk_B/(2E)$ and $p/T = Nk_B/V$ into the Gibbs relation and integrate:

$$
dS = \frac{3Nk_B}{2}\,\frac{dE}{E} + Nk_B\,\frac{dV}{V} \qquad\Longrightarrow\qquad S(E, V, N) = Nk_B\left[\frac{3}{2}\ln\frac{E}{N} + \ln\frac{V}{N} + s_0\right]
$$

The integration constant may depend on $N$. Extensivity, $S(\lambda E, \lambda V, \lambda N) = \lambda S$, fixes how: the logarithms must contain the energy and the volume per molecule, and the remaining constant $s_0$ is per molecule. Statistical mechanics computes $s_0$ (the Sackur–Tetrode equation, Module 3).
:::

:::{note} **Example: the entropy of free expansion**

Return to the two expansions of one mole of ideal gas at 298 K from the first law. Find $\Delta S$ of the gas and of everything else in each case.

**Solution.** The end states are the same, so $\Delta S_{gas}$ is the same. Integrate the Gibbs relation at constant $E$ and $N$ from $V$ to $2V$:

$$
\Delta S_{gas} = \int_V^{2V}\frac{p}{T}\,dV' = R\ln 2 = 5.76\ \text{J/K}
$$

In the free expansion nothing else changed, so the total entropy rose by 5.76 J/K with $Q = 0$: irreversible, as $\Delta S > Q/T_{bath} = 0$ says. In the slow expansion the bath gave up $Q = RT\ln 2$ and lost $Q/T = R\ln 2$: the total change is zero, and the process is reversible. Per molecule $\Delta S_{gas} = k_B\ln 2$, one bit: each molecule can now be in either half of the box (Lecture 1.5).
:::

Here is the piston again, now with the entropy of the gas and of the bath in the ledger. After each expansion, try to put everything back.

```{anywidget} ../widgets/piston.mjs
{}
```

- **Slow steps keep the total entropy fixed.** Insulated, the entropy of the gas does not change at all. In the bath, the gas gains exactly what the bath loses.
- **Sudden steps raise it.** Free expansion adds 5.76 J/K to the gas with nothing else changed, and contact with the bath across a temperature gap adds more to one side than it takes from the other.
- **Reversible means everything can be put back.** After a slow expansion, the slow compression restores the gas and the bath. After a free expansion the gas can still be compressed back to its start, but 1.72 kJ of work has turned into heat in the bath, which keeps 5.76 J/K of extra entropy.

### Summary

:::{list-table}
:header-rows: 1
:widths: 22 38 40

* - idea
  - key equation
  - what it says
* - thermodynamic space
  - $(E, \mathbf{X}), \;\; \mathbf{X} = (V, N, \dots)$
  - an equilibrium state is a point; its coordinates are extensive
* - first law
  - $dE = \delta Q + \delta W$
  - energy is conserved; heat and work depend on the path
* - Planck's principle
  - $\Delta E \geq 0$ for an adiabatic cycle of $\mathbf{X}$
  - work alone can add energy to an isolated system but never remove it
* - second law
  - $\Delta S \geq 0$ for any adiabatic process
  - entropy labels the non-crossing adiabats; without heat it can only grow
* - fundamental equation
  - $S = S(E, \mathbf{X}) \;\Leftrightarrow\; E = E(S, \mathbf{X})$
  - all the thermodynamics of a substance in one function
* - temperature
  - $\dfrac{1}{T} = \left(\dfrac{\partial S}{\partial E}\right)_{\mathbf{X}}, \;\; dS = \dfrac{\delta Q_{rev}}{T}$
  - heat carries entropy $\delta Q/T$; it flows from hot to cold
* - Clausius inequality
  - $dS \geq \dfrac{\delta Q}{T_{bath}}$
  - the excess is entropy produced inside; zero only for reversible processes
* - Gibbs relation
  - $dE = T\,dS - p\,dV + \mu\,dN$
  - connects neighboring equilibrium states; computes $\Delta S$ along any quasistatic path
:::

Lecture 2.2 releases the internal constraints of a system and lets its entropy climb: the maximum gives the conditions of equilibrium, its curvature gives stability, and a bath turns entropy maximization into free energy minimization.

### Problems

Problems 1 to 5 come with worked solutions. Problems 6 to 8 are for class and homework, without solutions.

#### Problem 1: Is it a fundamental equation?

Six candidate fundamental equations follow, with $A$, $R$, $v_0$ and $\theta$ positive constants. A fundamental equation must be **extensive**, $S(\lambda E, \lambda V, \lambda N) = \lambda S(E, V, N)$, and must give a **positive temperature**, $(\partial S/\partial E)_{V,N} > 0$. Which candidates fail, and why? For those that pass, find $E(T, V, N)$.

(a) $S = A\,(NVE)^{1/3}$ $\quad$ (b) $S = A\,(NE/V)^{2/3}$ $\quad$ (c) $S = A\,V^3/(NE)$

(d) $S = NR\ln\dfrac{EV}{N^2R\theta v_0}$ $\quad$ (e) $S = A\,(NE)^{1/2}\exp\!\left(-\dfrac{V^2}{2N^2v_0^2}\right)$ $\quad$ (f) $S = A\,(NE)^{1/2}\exp\!\left(-\dfrac{EV}{NR\theta v_0}\right)$

:::{admonition} **Solution**
:class: dropdown solution

Scale $E$, $V$ and $N$ by $\lambda$ and count the powers of $\lambda$.

- (a) $(\lambda^3)^{1/3} = \lambda$: extensive. $\partial S/\partial E = \tfrac{A}{3}(NV)^{1/3}E^{-2/3} > 0$. **Passes.** Setting this equal to $1/T$ gives $E = (AT/3)^{3/2}(NV)^{1/2}$.
- (b) $(\lambda^{1+1-1})^{2/3} = \lambda^{2/3}$: **fails**, not extensive.
- (c) $\lambda^{3-2} = \lambda$: extensive, but $\partial S/\partial E = -AV^3/(NE^2) < 0$. **Fails**: negative temperature.
- (d) The argument of the logarithm scales as $\lambda^{2-2} = 1$ and the prefactor as $\lambda$: extensive. $\partial S/\partial E = NR/E > 0$. **Passes**, with $E = NRT$.
- (e) The prefactor scales as $\lambda$ and the exponent as $\lambda^0$: extensive, and $\partial S/\partial E > 0$. **Passes**, with $E = \tfrac{A^2T^2N}{4}\exp(-V^2/N^2v_0^2)$.
- (f) The exponent $EV/N$ scales as $\lambda$, so $S$ is not proportional to $\lambda$. **Fails**, not extensive.

Extensivity is the quick test: every ratio inside an exponential or a logarithm must be a ratio of extensive quantities with equal powers.
:::

#### Problem 2: Heat and work depend on the path

One mole of a monatomic ideal gas goes from state A ($p = 1.00$ bar, $V = 20.0$ L) to state B ($p = 2.00$ bar, $V = 40.0$ L). Path 1: expand at 1.00 bar to 40.0 L, then raise the pressure at constant volume. Path 2: raise the pressure at 20.0 L, then expand at 2.00 bar. Both paths are quasistatic. (a) Find $W$, $Q$ and $\Delta E$ for each path. (b) Find $\Delta S$ from the result of the ideal gas example, and check that it does not depend on the path.

:::{admonition} **Solution**
:class: dropdown solution

(a) Only the constant-pressure legs do work, $W = -p\,\Delta V$. Path 1: $W_1 = -(1.00\times 10^5\ \text{Pa})(0.0200\ \text{m}^3) = -2.00$ kJ. Path 2: $W_2 = -(2.00\times 10^5)(0.0200) = -4.00$ kJ. The energy is $E = \tfrac{3}{2}pV$, so $\Delta E = \tfrac{3}{2}(8000 - 2000)\ \text{J} = 9.00$ kJ on both paths. Then $Q = \Delta E - W$: $Q_1 = 11.0$ kJ and $Q_2 = 13.0$ kJ.

(b) $T = pV/R$ goes from 240.6 K to 962.3 K, a factor of 4, and the volume doubles. With $E \propto T$ at fixed $N$,

$$
\Delta S = R\left[\tfrac{3}{2}\ln\frac{T_B}{T_A} + \ln\frac{V_B}{V_A}\right] = R\left[\tfrac{3}{2}\ln 4 + \ln 2\right] = 23.1\ \text{J/K}
$$

It is computed from the end states alone, so it is the same for both paths; $W$ and $Q$ differ by 2 kJ between them.
:::

#### Problem 3: Heating water with one bath or two

(a) 1 kg of water (heat capacity 4.2 kJ/K) at 0 °C is put in contact with a bath at 50 °C until it reaches 50 °C. Find the entropy change of the water, of the bath, and of the two together. (b) Instead, the water first reaches equilibrium with a bath at 25 °C and is then moved to the bath at 50 °C. Find the same three quantities. (c) Show that for any intermediate bath temperature between 0 °C and 50 °C the two-step process produces less entropy than the one-step process.

:::{admonition} **Solution**
:class: dropdown solution

(a) The water's entropy change follows from $dS = C\,dT/T$ along any quasistatic path between its end states: $\Delta S_{water} = C\ln(323.15/273.15) = 706.0$ J/K. The bath gives heat $Q = C\,\Delta T = 210$ kJ at 323.15 K: $\Delta S_{bath} = -649.9$ J/K. Total: $+56.1$ J/K.

(b) $\Delta S_{water}$ is unchanged, 706.0 J/K: same end states. The baths: $-105\ \text{kJ}/298.15\ \text{K} - 105\ \text{kJ}/323.15\ \text{K} = -677.1$ J/K. Total: $+28.9$ J/K, about half.

(c) With an intermediate bath at $T$, the water's change is the same and the baths lose $C(T - T_i)/T + C(T_f - T)/T_f$. Subtract the one-bath loss, $C(T_f - T_i)/T_f$:

$$
\Delta S_{total}^{(2)} - \Delta S_{total}^{(1)} = C\,(T - T_i)\left(\frac{1}{T_f} - \frac{1}{T}\right) < 0 \qquad \text{for } T_i < T < T_f
$$

Each extra bath lets part of the heat cross a smaller temperature difference. The figure of the lecture continues this to $n$ baths.
:::

#### Problem 4: Free expansion of a real gas

(a) Use the Gibbs relation to show that $(\partial S/\partial V)_{E,N} = p/T$, and conclude that free expansion of any gas with positive pressure increases its entropy. (b) Attractions between molecules lower the energy of a gas. A simple model for one mole of argon is $E = \tfrac{3}{2}RT - a/V$, with $a = 0.1355$ Pa m$^6$ mol$^{-2}$. One mole at 300 K expands freely from 1.00 L into an evacuated vessel, to a total of 2.00 L. Find the final temperature. (c) Where did the energy go?

:::{admonition} **Solution**
:class: dropdown solution

(a) At fixed $E$ and $N$ the Gibbs relation reads $dS = (p/T)\,dV$. In free expansion $Q = 0$ and $W = 0$, so $E$ is constant and $V$ grows: $\Delta S = \int (p/T)\,dV > 0$ whenever $p > 0$.

(b) $E$ is the same before and after:

$$
\tfrac{3}{2}RT_2 - \frac{a}{V_2} = \tfrac{3}{2}RT_1 - \frac{a}{V_1} \qquad\Longrightarrow\qquad T_2 - T_1 = -\frac{2a}{3R}\left(\frac{1}{V_1} - \frac{1}{V_2}\right)
$$

With $1/V_1 - 1/V_2 = 1000 - 500 = 500$ m$^{-3}$: $T_2 - T_1 = -2(0.1355)(500)/(3 \times 8.314) = -5.4$ K, so $T_2 = 294.6$ K.

(c) The total energy is unchanged. As the molecules move apart, their attractive potential energy rises toward zero, and the kinetic energy, which is what the temperature measures, falls by the same amount. For an ideal gas, $a = 0$, the temperature would not change (Joule's experiment).
:::

#### Problem 5: Entropy of mixing

$N_A$ molecules of gas A in volume $V_A$ and $N_B$ molecules of gas B in volume $V_B$ are at the same temperature and pressure, separated by a wall in an insulated box. The wall is removed and the gases mix. Treat both as ideal gases. (a) Show that $\Delta S = -Nk_B\,(x_A\ln x_A + x_B\ln x_B)$, with $N = N_A + N_B$ and $x_A = N_A/N$. (b) Evaluate it for one mole with $x_A = x_B = 1/2$. (c) What does the formula $S = Nk_B[\tfrac{3}{2}\ln(E/N) + \ln(V/N) + s_0]$ give if A and B are the same gas? What would it give without the $N$ inside the logarithms?

:::{admonition} **Solution**
:class: dropdown solution

(a) Ideal gases do not interact, so each gas expands into the full volume $V = V_A + V_B$ as if the other were absent, at constant energy and temperature. From the free expansion example, $\Delta S_A = N_Ak_B\ln(V/V_A)$ and $\Delta S_B = N_Bk_B\ln(V/V_B)$. At equal $T$ and $p$ the volumes are proportional to the numbers, $V_A/V = x_A$, so

$$
\Delta S = -N_Ak_B\ln x_A - N_Bk_B\ln x_B = -Nk_B\,(x_A\ln x_A + x_B\ln x_B) > 0
$$

(b) $\Delta S = R\ln 2 = 5.76$ J/K. This is the bracket of Problem 6 in Lecture 1.1: the entropy of choosing which molecules are A.

(c) For identical gases, the formula gives before mixing $N_Ak_B\ln(V_A/N_A) + N_Bk_B\ln(V_B/N_B)$ plus energy terms, and after $Nk_B\ln(V/N)$ plus the same energy terms. At equal $T$ and $p$, $V_A/N_A = V_B/N_B = V/N$, so $\Delta S = 0$: removing a wall between two samples of the same gas changes nothing, as it should. Without the $N$ in the logarithms the formula would predict $R\ln 2$ again, a contradiction known as the **Gibbs paradox**. The $1/N$ comes from extensivity here; in statistical mechanics it comes from the indistinguishability of identical molecules (Module 3).
:::

#### Problem 6: Adiabats of an ideal gas

(a) For a quasistatic adiabatic process the first law reads $dE = -p\,dV$. Use $E = \tfrac{3}{2}pV$ for a monatomic ideal gas to show that $EV^{2/3}$, and therefore $pV^{5/3}$, is constant along an adiabat. (b) Show that the entropy of the ideal gas example is constant along these curves and increases with $E$ at fixed $V$. (c) Show that $1/T = (\partial S/\partial E)_V$ applied to that entropy gives back $E = \tfrac{3}{2}Nk_BT$, so the thermodynamic temperature is the ideal gas temperature. (d) For air, a diatomic gas, $E = \tfrac{5}{2}pV$. A bicycle pump compresses air quickly from 1 bar to 4 bar, starting at 20 °C. Estimate the final temperature, assuming the compression is adiabatic and quasistatic. Is the real pump hotter or colder than your estimate?

#### Problem 7: The entropy budget of a resting human

A resting adult gives off about 100 W of heat to a room at 20 °C, while the body stays at 37 °C. (a) At what rate does the room's entropy increase? How much is that per day? (b) The body is in a steady state, so its own entropy does not change. Use the Clausius inequality to explain how the body can produce entropy inside and still keep its entropy constant. What carries the entropy out besides heat? (c) Muscles convert the chemical energy of food into work with an efficiency of about 25%. Use the Carnot efficiency (the dropdown on heat engines) to show that a muscle cannot be a heat engine running between body and room temperature. How does it get around the bound?

#### Problem 8: Project: adiabats of a real gas

A monatomic van der Waals gas has the equation of state $p = nRT/(V - nb) - an^2/V^2$ and the energy $E = \tfrac{3}{2}nRT - an^2/V$. Take argon, $a = 0.1355$ Pa m$^6$ mol$^{-2}$ and $b = 3.20\times 10^{-5}$ m$^3$ mol$^{-1}$, and $n = 1$ mol.

1. Integrate $dE = -p\,dV$ numerically (for example with `scipy.integrate.solve_ivp`) to draw a family of quasistatic adiabats in the $(V, T)$ plane and in the $(V, E)$ plane, between 0.1 L and 10 L. Check that they never cross.
2. Show analytically that $T(V - nb)^{2/3}$ is constant along an adiabat, and compare with your numerical curves.
3. Find the entropy $S(T, V)$ up to a constant from the Gibbs relation, and check that it labels your adiabats.
4. One mole at 300 K and 0.5 L expands to 5 L, once reversibly and adiabatically, once freely into vacuum. Compare the final temperatures and the entropy changes, and explain the difference with the reachable-states figure of the lecture.

The notebook `2_thermo/vdw_autograd.ipynb` in the course repository solves the van der Waals equation for the volume in three ways; you may borrow from it.

:::{seealso}
- Lecture 1.5 introduces entropy as missing information; the free expansion example shows the two pictures agree, $k_B\ln 2$ per molecule.
- Lecture 3.1 derives the same entropy by counting microstates, $S = k_B\ln\Omega$, and recovers $1/T = \partial S/\partial E$ as the condition for energy sharing.
:::
