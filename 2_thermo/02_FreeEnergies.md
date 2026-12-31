---
kernelspec:
  name: python3
  display_name: Python 3
---

# Maximum Entropy, Stability and Free Energies

[Slides for this lecture](https://dpotoyan.github.io/Statmech4ChemBio/slides/2_thermo/02_FreeEnergies.html)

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

- When an internal constraint is released in an isolated system, the system settles where its entropy is **maximal** over the freed internal variable $\xi$. At the maximum, **temperature, pressure and chemical potential are equal** throughout.
- Extensivity gives the **Euler relation** $E = TS - pV + \mu N$ and the **Gibbs–Duhem relation** $S\,dT - V\,dp + N\,d\mu = 0$: the intensive variables are not independent.
- The entropy is a **concave** function of the extensive variables. Concavity makes equilibrium **stable** and forces $C_V > 0$: a part that gains energy gets hotter and gives it back (Le Chatelier).
- At constant temperature the work done on a system is at least the change of its **Helmholtz free energy**, $W \geq \Delta F$ with $F = E - TS$: the **reversible work theorem**. The excess is dissipated as heat into the bath.
- With no work possible, $F$ can only fall: at fixed $T$ and $V$ equilibrium is the **minimum of $F$**, and at fixed $T$ and $p$ the **minimum of $G = E - TS + pV$**. Minimizing a free energy is maximizing the entropy of system plus bath.
- A **Legendre transform**, $\Phi = E - \sum_i f_iX_i$, trades an extensive variable for its conjugate intensive one without losing information. It turns $E(S, V, N)$ into $H$, $F$, $G$ and $\Psi$, and geometrically it stores a convex curve as the family of its tangents.

:::

### Releasing a constraint

Two systems, A and B, sit side by side inside an insulating box and share a fixed energy $E$. The wall that separates them starts to conduct heat. Where does the energy settle, and why there?

```{code-cell} python
:tags: [hide-input]
# fig: fe_setup
fig, ax = plt.subplots(figsize=(5.6, 3.5))
ax.set_xlim(0, 10); ax.set_ylim(0, 6.2); ax.axis("off")
ax.add_patch(plt.Rectangle((0.5, 0.9), 9.0, 4.2, fc="none", ec=GRAY, lw=5, alpha=0.45))        # the insulating box
ax.text(5.0, 5.3, r"isolated:  $E_A + E_B = E$", color="black", fontsize=14, ha="center", va="bottom")
for x, w, col, name in [(1.0, 4.75, PURPLE, "A"), (5.75, 3.25, ORANGE, "B")]:
    ax.add_patch(plt.Rectangle((x, 1.35), w, 3.3, fc=col, ec="none", alpha=0.14))
    ax.add_patch(plt.Rectangle((x, 1.35), w, 3.3, fc="none", ec=col, lw=2))
    ax.text(x + w / 2, 4.05, name, color=col, fontsize=20, fontweight="bold", ha="center", va="center")
    ax.text(x + w / 2, 3.2, f"$E_{name}$", color=col, fontsize=19, ha="center", va="center")
    ax.text(x + w / 2, 2.4, f"$S_{name}(E_{name})$", color="black", fontsize=14, ha="center", va="center")
ax.plot([5.75, 5.75], [1.35, 4.65], color=CARDINAL, lw=4, solid_capstyle="butt")                # the wall
ax.annotate("", xy=(6.6, 1.8), xytext=(4.9, 1.8), arrowprops=dict(arrowstyle="<|-|>", color=CARDINAL, lw=2.4, mutation_scale=18))
ax.text(5.75, 0.4, "the wall lets heat through", color=CARDINAL, fontsize=12.5, ha="center", va="center")
plt.show()
```

Fig. Two systems in an insulating box (gray frame). The wall between them (red) conducts heat, so the energies $E_A$ and $E_B$ can change while their sum stays fixed.

The box is isolated, so its entropy can only grow (Lecture 2.1). Entropy is additive, and the only thing free to change is how the energy is split. The total entropy is therefore a function of $E_A$ alone:

$$
S(E_A) = S_A(E_A) + S_B(E - E_A)
$$

Move a little energy into A. Every joule that A gains, B loses, $dE_B = -dE_A$, and the slope of each entropy is an inverse temperature, $\partial S/\partial E = 1/T$:

$$
\frac{dS}{dE_A} = \frac{\partial S_A}{\partial E_A} - \frac{\partial S_B}{\partial E_B} = \frac{1}{T_A} - \frac{1}{T_B}
$$

:::{important} **Thermal equilibrium**

$$
\frac{dS}{dE_A} = 0 \quad\Longrightarrow\quad T_A = T_B
$$

- **The energy stops moving at the maximum of $S$.** There the slope vanishes, which says that the two temperatures are equal.
- **Before that, energy flows to the colder side.** If $T_A < T_B$ then $dS/dE_A > 0$: the entropy grows when A gains energy, so that is the way the energy goes.
- **Nothing was assumed about A and B.** Only the additivity of entropy and the conservation of energy were used. What A and B are made of decides how much energy each one holds at the common temperature, as the example shows.
:::

:::{note} **Example: who gets the energy?**

Two systems, A and B, each obey $S = (NVE)^{1/3}$ in SI units. A has $V_A = 9\times 10^{-6}$ m$^3$ and $N_A = 3$ mol, B has $V_B = 4\times 10^{-6}$ m$^3$ and $N_B = 2$ mol. Together they hold $E_A + E_B = 80$ J. The wall between them starts to conduct heat. How is the energy shared at equilibrium?

**Solution.** Let $X = E_A/80$ J be the fraction of the energy held by A, so that $E_A = 80X$ and $E_B = 80(1 - X)$. The total entropy is

$$
\begin{aligned}
S(X) &= (3 \times 9\times 10^{-6} \times 80X)^{1/3} + (2 \times 4\times 10^{-6} \times 80(1 - X))^{1/3} \\
&= 0.129\,X^{1/3} + 0.086\,(1 - X)^{1/3}
\end{aligned}
$$

Setting $dS/dX = 0$ gives $\left(\frac{1 - X}{X}\right)^{2/3} = \frac{0.086}{0.129} = \frac{2}{3}$, so $X^{eq} = 0.648$: $E_A = 51.8$ J and $E_B = 28.2$ J. As a check, $1/T = \partial S/\partial E = S/3E$ for this entropy, and $T = 3E/S$ comes out as 1390 K for both A and B.
:::

```{code-cell} python
:tags: [hide-input]
# fig: fe_partition
E_tot = 80.0                                           # J, shared by A and B
cA, cB = (3 * 9e-6) ** (1 / 3), (2 * 4e-6) ** (1 / 3)  # S = (N V E)^(1/3): (N V)^(1/3) for each system
X = np.linspace(0.02, 0.98, 400)                       # fraction of the energy held by A
SA, SB = cA * (E_tot * X) ** (1 / 3), cB * (E_tot * (1 - X)) ** (1 / 3)
Xeq = 1 / (1 + (cB / cA) ** 1.5)                       # where dS/dX = 0
Smax = cA * (E_tot * Xeq) ** (1 / 3) + cB * (E_tot * (1 - Xeq)) ** (1 / 3)
TA, TB = 3 * E_tot * Xeq / (cA * (E_tot * Xeq) ** (1 / 3)), 3 * E_tot * (1 - Xeq) / (cB * (E_tot * (1 - Xeq)) ** (1 / 3))
print(f"X_eq = {Xeq:.3f}, E_A = {E_tot * Xeq:.1f} J, E_B = {E_tot * (1 - Xeq):.1f} J, T_A = {TA:.0f} K, T_B = {TB:.0f} K")

fig, ax = plt.subplots(figsize=(5.8, 4.0))
ax.plot(X, SA, color=PURPLE, lw=1.8, label="$S_A$"); ax.plot(X, SB, color=ORANGE, lw=1.8, label="$S_B$")
ax.plot(X, SA + SB, color=TEAL, lw=2.8, label="$S = S_A + S_B$")
ax.plot([Xeq, Xeq], [0, Smax], color=CARDINAL, lw=1.4, ls="--")
ax.plot(Xeq, Smax, "o", color=CARDINAL, ms=9)
for x0, x1 in [(0.2, 0.43), (0.97, 0.84)]:             # the energy moves toward the maximum from either side
    ax.annotate("", xy=(x1, 0.196), xytext=(x0, 0.196), arrowprops=dict(arrowstyle="-|>", color=CARDINAL, lw=2, mutation_scale=16))
ax.text(Xeq, 0.208, "$dS/dX = 0$", color=CARDINAL, fontsize=13, ha="center")
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=12, columnspacing=1.6)
ax.set_xlim(0, 1); ax.set_ylim(0, 0.225)
ax.set_xticks([0, 0.25, Xeq, 1]); ax.set_xticklabels(["0", "0.25", f"{Xeq:.3f}", "1"]); ax.set_yticks([])
ax.set_xlabel(r"fraction of the energy in A, $X = E_A/E$"); ax.set_ylabel("entropy")
plt.show()
```

Fig. The entropy of A (purple), of B (orange) and of the pair (teal) against the fraction $X$ of the 80 J held by A. Giving energy to A raises $S_A$ and lowers $S_B$. Their sum is largest at $X = 0.648$ (red dot).

- **The pair settles at the top of the teal curve.** Any other split has less entropy, so once energy can flow, it flows there (red arrows) and stays.
- **The larger system gets more, but not everything.** The last joule taken from B costs B more entropy than A gains from it.

```{code-cell} python
:tags: [hide-input]
invTA = cA / 3 * (E_tot * X) ** (-2 / 3)               # 1/T = dS/dE
invTB = cB / 3 * (E_tot * (1 - X)) ** (-2 / 3)
fig, ax = plt.subplots(figsize=(5.8, 4.0))
ax.plot(X, invTA, color=PURPLE, lw=2.2, label="$1/T_A$"); ax.plot(X, invTB, color=ORANGE, lw=2.2, label="$1/T_B$")
ax.plot([Xeq, Xeq], [0, 1 / TA], color=CARDINAL, lw=1.4, ls="--")
ax.plot(Xeq, 1 / TA, "o", color=CARDINAL, ms=9)
ax.text(Xeq, 0.0019, "$T_A = T_B$", color=CARDINAL, fontsize=13, ha="center")
for x0, x1, lab, ha in [(0.25, 0.45, "A is colder", "left"), (0.94, 0.8, "B is colder", "right")]:
    ax.annotate("", xy=(x1, 0.0034), xytext=(x0, 0.0034), arrowprops=dict(arrowstyle="-|>", color=CARDINAL, lw=2, mutation_scale=16))
    ax.text(x0, 0.0038, lab, color="black", fontsize=12.5, ha=ha)
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=12, columnspacing=1.6)
ax.set_xlim(0, 1); ax.set_ylim(0, 0.0052)
ax.set_xticks([0, 0.25, Xeq, 1]); ax.set_xticklabels(["0", "0.25", f"{Xeq:.3f}", "1"]); ax.set_yticks([])
ax.set_xlabel(r"fraction of the energy in A, $X = E_A/E$"); ax.set_ylabel(r"$1/T = \partial S/\partial E$")
plt.show()
```

Fig. The slopes of the two entropy curves, $1/T_A$ (purple) and $1/T_B$ (orange), for the same example. They cross at the split that maximizes the total entropy.

- **The top is where the slopes are equal.** The two curves cross at $X = 0.648$, where $T_A = T_B$.
- **Away from it, energy flows to the colder side.** Left of the crossing $1/T_A > 1/T_B$: A is colder, and energy flowing into A raises the total entropy. Right of it the roles are swapped.

Lecture 2.1 built the entropy and showed that, without heat, it can only grow. This lecture asks what that implies:

- **Where does a system end up when a constraint is released?** At the maximum of its entropy, with equal temperatures, pressures and chemical potentials.
- **Why does it stay there?** Because the entropy is concave, and concavity makes heat capacities positive.
- **What do we do when the laboratory fixes $T$ and $p$ instead of $E$ and $V$?** Fold the bath into the system's own bookkeeping, and the entropy maximum becomes a free energy minimum.

### Maximum entropy

#### The entropy maximization principle

The split of energy between A and B is one case of something general. Consider an isolated system with an **internal constraint**: an insulating wall between two halves, a wall that cannot move, a membrane that lets no molecules through, a reaction held back by the absence of a catalyst. Each constraint fixes an **internal variable** $\xi$: the energy of one half, its volume, its number of molecules, the extent of the reaction. Release the constraint and $\xi$ is free to change while $E$ and the work coordinates $\mathbf{X}$ of the whole stay fixed. By the second law the entropy can only grow, so the system ends at the largest entropy it can reach.

:::{important} **Entropy maximization principle**

$$
\xi^{eq} = \arg\max_{\xi}\; S(E, \mathbf{X}; \xi)
$$

- $\xi$: an internal variable, free once its constraint is released, with the total $E$ and $\mathbf{X}$ fixed.
- A real process can only raise $S$. A state is a stable equilibrium if every **virtual displacement** $\delta\xi$ lowers the entropy, $(\Delta S)_{E,\mathbf{X}} \leq 0$, so no spontaneous change is possible.
- The maximum principle is the macroscopic shadow of MaxEnt (Lecture 1.4): the equilibrium state is the one with the most microstates.
:::

The idea of a constraint is easiest to see when the thing held back is matter. A box is divided by a partition, with gas A on the left and gas B on the right, at the same temperature and pressure. The partition is the constraint. The internal variable it holds fixed is the fraction $\xi$ of the molecules that have crossed to the other side.

```{code-cell} python
:tags: [hide-input]
# fig: fe_mixing
from matplotlib.lines import Line2D
BLUE = "#1f5fbf"
rng = np.random.default_rng(3)
fig = plt.figure(figsize=(5.6, 5.5))
gs = fig.add_gridspec(2, 2, height_ratios=[0.62, 1], hspace=0.42, wspace=0.12)
for j, (frac, title) in enumerate([(0.0, r"partition closed: $\xi = 0$"), (0.5, r"partition open: $\xi = 1/2$")]):
    ax = fig.add_subplot(gs[0, j]); ax.set_xlim(0, 2); ax.set_ylim(0, 1); ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values(): sp.set_visible(True); sp.set_linewidth(1.6); sp.set_edgecolor("k")
    for col, home in [(CARDINAL, 0), (BLUE, 1)]:                       # A starts on the left, B on the right
        side = np.where(rng.random(26) < frac, 1 - home, home)
        ax.plot(side + 0.08 + 0.84 * rng.random(26), 0.08 + 0.84 * rng.random(26), "o", color=col, ms=4.5)
    ax.plot([1, 1], [0, 1], color="k", lw=3.2 if frac == 0 else 1.2, ls="-" if frac == 0 else ":")
    ax.set_title(title, fontsize=12.5)
ax = fig.add_subplot(gs[1, :])
xi = np.linspace(1e-4, 1 - 1e-4, 400)
Smix = -(xi * np.log(xi) + (1 - xi) * np.log(1 - xi))                 # (S - S_0) / N k_B
ax.plot(xi, Smix, color=TEAL, lw=2.8)
ax.plot(0, 0, "o", ms=10, mfc="white", mec="k", mew=2, clip_on=False, zorder=5)
ax.plot(0.5, np.log(2), "o", color="k", ms=10, zorder=5)
ax.annotate("", xy=(0.4, 0.56), xytext=(0.07, 0.16), arrowprops=dict(arrowstyle="-|>", color="k", lw=2, mutation_scale=16, connectionstyle="arc3,rad=-0.25"))
ax.set_xlim(0, 1); ax.set_ylim(0, 0.875); ax.set_xticks([0, 0.5, 1]); ax.set_xticklabels(["0", "1/2", "1"]); ax.set_yticks([])
ax.set_xlabel(r"fraction that has crossed, $\xi$"); ax.set_ylabel("entropy $S(\\xi)$")
fig.legend(handles=[Line2D([], [], color=CARDINAL, marker="o", ls="", ms=6, label="gas A"), Line2D([], [], color=BLUE, marker="o", ls="", ms=6, label="gas B"),
                    Line2D([], [], color="k", marker="o", mfc="white", mew=2, ms=8, ls="", label="held by the partition"),
                    Line2D([], [], color="k", marker="o", ms=9, ls="", label="equilibrium")],
           loc="lower center", bbox_to_anchor=(0.5, 0.94), ncol=4, fontsize=11, columnspacing=1.0, handletextpad=0.2)
plt.show()
```

Fig. A constraint and its release. Top: gas A (red) and gas B (blue) kept apart by a partition, and the same box after the partition is opened. Bottom: the entropy of the box for every value of the internal variable $\xi$. The partition holds the system at $\xi = 0$ (open circle); once it is opened, $\xi$ climbs to the maximum at $\xi = 1/2$ (filled circle).

:::{note} **Example: two gases mix**

$N_A$ molecules of ideal gas A in a volume $V_A$ and $N_B$ molecules of ideal gas B in a volume $V_B$ are at the same temperature and pressure, on the two sides of a partition in an insulated box. The partition is opened. Find the entropy gained, and the equilibrium value of $\xi$ when the two sides are equal.

**Solution.** The molecules of an ideal gas do not interact, so each gas expands into the whole volume $V = V_A + V_B$ as if the other were not there. No work is done and no heat flows, so the energy and the temperature stay the same. This is the free expansion of Lecture 2.1, where $\Delta S = Nk_B\ln(V_2/V_1)$, once for each gas:

$$
\Delta S = N_Ak_B\ln\frac{V}{V_A} + N_Bk_B\ln\frac{V}{V_B}
$$

At equal $T$ and $p$ the volumes are in the ratio of the amounts, $V_A/V = N_A/N = x_A$ with $N = N_A + N_B$, and the same for B:

$$
\Delta S = -Nk_B\,(x_A\ln x_A + x_B\ln x_B) > 0
$$

For equal sides $x_A = x_B = 1/2$ and $\Delta S = Nk_B\ln 2$. The same formula gives the entropy of every state on the way. When a fraction $\xi$ of the molecules has crossed, the mole fraction of A is $x_A = \xi$ in the right half and $1 - \xi$ in the left half, so

$$
S(\xi) = S(0) - Nk_B\big[\,\xi\ln\xi + (1 - \xi)\ln(1 - \xi)\,\big]
$$

This is the curve in the figure. Its maximum is at $\xi^{eq} = 1/2$, where each gas is spread evenly over the box. No energy changed hands. The mixing is driven by entropy alone.
:::

The box below runs the same experiment. Open the partition and watch the dot climb the entropy curve, then close it again while the gases are still mixing.

```{anywidget} ../widgets/mixing.mjs
{}
```

- **Closed, the partition holds $\xi$ fixed.** The molecules keep moving, but none can cross, so the box stays at one point of the curve.
- **Open, $\xi$ climbs to $1/2$ and stays near it.** Nothing pushes the molecules across. There are simply far more ways to have them spread over the whole box, and $\Delta S$ rises to $Nk_B\ln 2$.
- **With 80 molecules of each gas the dot still wanders about the maximum.** The fluctuations of $\xi$ shrink as $1/\sqrt{N}$ (Lecture 1.1), and for a mole of gas the maximum is the only value ever seen.
- **Closing the partition again does not unmix the gases.** It only sets a new constraint, at the value $\xi$ has at that moment.

#### Equilibrium conditions

Now let A and B exchange volume and molecules as well as energy, with $E = E_A + E_B$, $V = V_A + V_B$ and $N = N_A + N_B$ fixed. The argument of the opening section repeats for each quantity. The entropies add, and the Gibbs relation in entropy form gives the change of the total for a small transfer to A:

$$
\delta S = \left(\frac{1}{T_A} - \frac{1}{T_B}\right)\delta E_A + \left(\frac{p_A}{T_A} - \frac{p_B}{T_B}\right)\delta V_A - \left(\frac{\mu_A}{T_A} - \frac{\mu_B}{T_B}\right)\delta N_A
$$

At the maximum $\delta S = 0$ for every independent transfer, so each bracket vanishes.

:::{important} **Conditions of equilibrium**

$$
T_A = T_B, \qquad p_A = p_B, \qquad \mu_A = \mu_B
$$

- A wall that conducts heat equalizes $T$; a movable wall equalizes $p$; a permeable membrane equalizes $\mu$ for each species that crosses it.
- Away from equilibrium, $\delta S > 0$ fixes the direction of the flows: energy goes to the colder part, volume to the part at higher pressure, molecules to the part with lower $\mu/T$.
- Chemical potential plays for molecules the role temperature plays for energy. A reaction is the same story with $\xi$ the extent of reaction (Lecture 2.3).
:::

### Euler and Gibbs–Duhem relations

Extensivity, $E(\lambda S, \lambda V, \lambda N) = \lambda E(S, V, N)$, has a consequence that the Gibbs relation alone does not. Differentiate both sides with respect to $\lambda$ and set $\lambda = 1$: the left side gives $\frac{\partial E}{\partial S}S + \frac{\partial E}{\partial V}V + \frac{\partial E}{\partial N}N$, the right side gives $E$. Taking the differential of the result and subtracting the Gibbs relation leaves a relation among the intensive variables alone. Euler's theorem for any extensive function is in [Appendix A4](../appendix_a/a4_differentials.md).

:::{important} **Euler and Gibbs–Duhem relations**

$$
E = TS - pV + \mu N \qquad\qquad S\,dT - V\,dp + N\,d\mu = 0
$$

- **Euler**: the energy is the sum of each extensive variable times its conjugate. It holds only for extensive systems.
- **Gibbs–Duhem**: $T$, $p$ and $\mu$ cannot be changed independently. For one component, $d\mu = -s\,dT + v\,dp$, with $s = S/N$ and $v = V/N$.
- Two intensive variables fix the third: this is why a one-component phase diagram can be drawn in the $(T, p)$ plane.
:::

:::{note} **Example: the chemical potential of an ideal gas**

Use the Gibbs–Duhem relation to find how the chemical potential of an ideal gas depends on its pressure at constant temperature.

**Solution.** At fixed $T$, $d\mu = v\,dp = (k_BT/p)\,dp$. Integrating from a reference pressure $p^\circ$:

$$
\mu(T, p) = \mu^\circ(T) + k_BT\ln\frac{p}{p^\circ}
$$

$\mu^\circ(T)$ is the **standard chemical potential**, its value at $p^\circ = 1$ bar. Every $\Delta G^\circ$ and every equilibrium constant in chemistry rests on this logarithm, and in solution the same form appears with concentrations (Lecture 2.3). Thermodynamics fixes the $p$ dependence; statistical mechanics computes $\mu^\circ(T)$ from molecular properties (Module 3).
:::

### Stability

Join two copies of the same substance, one in state $(E, V)$ and one in state $(E', V')$, and let them exchange energy and volume. By the maximum principle the joint entropy can only rise above $S(E, V) + S(E', V')$. Scaling by extensivity turns this into a statement about the shape of $S$: for any $0 \leq \alpha \leq 1$,

$$
S\big(\alpha E + (1 - \alpha)E',\ \alpha V + (1 - \alpha)V'\big) \geq \alpha\,S(E, V) + (1 - \alpha)\,S(E', V')
$$

```{code-cell} python
:tags: [hide-input]
# fig: fe_concave
Sfun = lambda E: 1.5 * np.log(1 + 3 * E)                  # a concave S(E), for illustration
E = np.linspace(0.05, 4.2, 300)
E1, E2, a = 0.2, 3.8, 0.5
Em, chord = a * E1 + (1 - a) * E2, a * Sfun(E1) + (1 - a) * Sfun(E2)
fig, ax = plt.subplots(figsize=(6.2, 3.8))
ax.plot(E, Sfun(E), color=TEAL, lw=2.8)
ax.plot([E1, E2], [Sfun(E1), Sfun(E2)], color=ORANGE, lw=2)
ax.plot([E1, E2], [Sfun(E1), Sfun(E2)], "o", color=ORANGE, ms=8)
ax.plot(Em, Sfun(Em), "o", color=TEAL, ms=9)
ax.plot(Em, chord, "o", ms=9, mfc="white", mec=ORANGE, mew=2)
ax.annotate("", xy=(Em, Sfun(Em) - 0.08), xytext=(Em, chord + 0.08), arrowprops=dict(arrowstyle="-|>", color=CARDINAL, lw=2))
ax.text(Em - 0.1, Sfun(Em) + 0.25, "joined and\nequilibrated", color=CARDINAL, fontsize=12, ha="right")
ax.text(Em + 0.12, chord - 0.55, "kept apart:\n$\\alpha S(E) + (1-\\alpha) S(E')$", color=ORANGE, fontsize=12)
ax.text(3.3, Sfun(3.3) + 0.2, "$S(E)$", color=TEAL, fontsize=13)
ax.set_xticks([E1, Em, E2]); ax.set_xticklabels(["$E$", "$\\alpha E + (1-\\alpha)E'$", "$E'$"])
ax.set_yticks([]); ax.set_ylabel("entropy"); ax.set_xlim(0, 4.4); ax.set_ylim(0, 4.2)
plt.show()
```

Fig. A **concave** function: every chord (orange) lies below the curve (teal). The chord is the entropy of two pieces kept apart at energies $E$ and $E'$; the curve above its midpoint is the entropy after they are joined and share the energy (red arrow).

- **Joining can only help.** Sharing energy and volume between pieces of the same substance never lowers the total entropy, so $S$ bends downward in every direction.
- **A dip in $S$ would split the system.** If $S$ were convex somewhere, a uniform state there would gain entropy by separating into two parts at different energies. Lecture 2.3 shows that this is how phase coexistence appears.

#### The energy minimum principle

The same curve can be read sideways. $S$ rises with $E$, so $S(E)$ can be inverted to $E(S)$, and a curve that bends downward becomes one that bends upward: the energy is a **convex** function of the entropy. The maximum principle turns into a minimum principle on the way.

```{code-cell} python
:tags: [hide-input]
# fig: fe_emin
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
Einv = lambda S: (np.exp(S / 1.5) - 1) / 3               # the same curve, read as E(S)
E0 = 1.6; S0 = Sfun(E0)                                 # one equilibrium state, shown in both panels
Sg2 = np.linspace(0.05, Sfun(4.2), 300)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.9), gridspec_kw={"wspace": 0.22})
ax1.fill_between(E, 0, Sfun(E), color=GRAY, alpha=0.16, lw=0)
ax1.plot(E, Sfun(E), color=TEAL, lw=2.8)
ax1.axvline(E0, color=CARDINAL, lw=1.4, ls="--")
ax1.plot(E0, S0 - 1.3, "o", ms=9, mfc="white", mec="k", mew=2, zorder=5)
ax1.annotate("", xy=(E0, S0 - 0.14), xytext=(E0, S0 - 1.16), arrowprops=dict(arrowstyle="-|>", color=CARDINAL, lw=2.2, mutation_scale=16))
ax1.plot(E0, S0, "o", color=CARDINAL, ms=10, zorder=6)
ax1.set(xlim=(0, 4.3), ylim=(0, 4.4), xlabel="energy $E$", ylabel="entropy $S$")
ax1.set_title("fixed $E$: the entropy is largest", fontsize=13)
ax1.set_xticks([E0]); ax1.set_xticklabels(["$E$ fixed"]); ax1.set_yticks([])
ax2.fill_between(Sg2, Einv(Sg2), 4.6, color=GRAY, alpha=0.16, lw=0)
ax2.plot(Sg2, Einv(Sg2), color=TEAL, lw=2.8)
ax2.axvline(S0, color=CARDINAL, lw=1.4, ls="--")
ax2.plot(S0, E0 + 1.5, "o", ms=9, mfc="white", mec="k", mew=2, zorder=5)
ax2.annotate("", xy=(S0, E0 + 0.14), xytext=(S0, E0 + 1.36), arrowprops=dict(arrowstyle="-|>", color=CARDINAL, lw=2.2, mutation_scale=16))
ax2.plot(S0, E0, "o", color=CARDINAL, ms=10, zorder=6)
ax2.set(xlim=(0, 4.2), ylim=(0, 4.4), xlabel="entropy $S$", ylabel="energy $E$")
ax2.set_title("fixed $S$: the energy is smallest", fontsize=13)
ax2.set_xticks([S0]); ax2.set_xticklabels(["$S$ fixed"]); ax2.set_yticks([])
fig.legend(handles=[Line2D([], [], color=TEAL, lw=2.8, label="equilibrium states"),
                    Patch(color=GRAY, alpha=0.3, label="states held by a constraint"),
                    Line2D([], [], color="k", marker="o", mfc="white", mew=2, ms=8, ls="", label="before release"),
                    Line2D([], [], color=CARDINAL, marker="o", ms=9, ls="", label="after")],
           loc="lower center", bbox_to_anchor=(0.5, 0.97), ncol=4, fontsize=11.5, columnspacing=1.5, handletextpad=0.5)
plt.show()
```

Fig. One curve, drawn twice. Left: $S(E)$, concave. A state held away from equilibrium by a constraint (open circle) has less entropy than the equilibrium state of the same energy, so every such state lies in the shaded region under the curve; released at fixed $E$, it rises to the curve (red). Right: the same curve as $E(S)$, convex. The shaded region is now above the curve: at fixed $S$ the equilibrium state is the one of lowest energy.

- **A state off the curve has energy to spare.** In the right panel the open circle can give up energy as work at fixed entropy until it reaches the curve. Below the curve there is nothing: that would be a state with more entropy than equilibrium allows at its energy.
- **Mechanics is the case with no entropy to trade.** A ball rolls to the bottom of the bowl because its energy can only fall; the heat it sheds is someone else's entropy.

:::{important} **Energy minimum principle**

$$
\xi^{eq} = \arg\min_{\xi}\; E(S, \mathbf{X}; \xi)
$$

- At fixed entropy and work coordinates, the equilibrium value of an internal variable is the one of **least energy**. It picks the same state as the entropy maximum at fixed energy.
- The energy is convex: $E\big(\alpha S + (1 - \alpha)S'\big) \leq \alpha\,E(S) + (1 - \alpha)\,E(S')$, the mirror image of the concavity of $S$.
- **It becomes the free energy minimum in a bath.** System and bath together minimize $E + E_{bath}$ at fixed total entropy. Entropy passed to the system costs the bath the energy $T\,dS$, so $dE_{bath} = -T\,dS$, and the quantity the system minimizes is $E - TS$. The free energies of the next section start here.
:::

Concavity has a second consequence, for the response of a system to heat.

:::{important} **Stability: concavity and positive heat capacity**

$$
\left(\frac{\partial^2 S}{\partial E^2}\right)_{V,N} = -\frac{1}{T^2C_V} \leq 0 \qquad\Longrightarrow\qquad C_V = \left(\frac{\partial E}{\partial T}\right)_{V,N} > 0
$$

- The second derivative follows from $\partial S/\partial E = 1/T$: $\partial^2 S/\partial E^2 = -T^{-2}(\partial T/\partial E)_V$.
- **Le Chatelier**: if a fluctuation puts extra energy into one part, $C_V > 0$ makes that part hotter, and heat flows back out. The fluctuation undoes itself.
- Concavity in $V$ gives the mechanical counterpart, a positive isothermal compressibility $\kappa_T = -\frac{1}{V}\left(\frac{\partial V}{\partial p}\right)_T > 0$, derived from $F$ below, and together with $C_V > 0$ in a Going further box of the section on Legendre transforms.
:::

### Free energies

Most of chemistry and all of biology happens in contact with a bath: a flask in a water bath, a cell at 37 °C, a protein in buffer. The entropy maximum applies to the system plus the bath, but tracking the bath is a nuisance. Free energies fold it into a function of the system alone.

#### The reversible work theorem

Take a system in contact with a bath at temperature $T$ from one equilibrium state to another, both at the bath temperature, doing work $W$ on it along the way. At fixed temperature heat passes freely between system and bath, so the work is the quantity we control and measure. Compare two ways of making the same change: slowly and reversibly, with work $W_{rev}$ and heat $Q_{rev}$, and any other way, with work $W$ and heat $Q$.

1. **Same states, same $\Delta E$.** The energy is a state function, so the first law gives the same sum for both ways: $\Delta E = Q + W = Q_{rev} + W_{rev}$.
2. **Slowly.** In a reversible process at temperature $T$ the heat is $Q_{rev} = T\Delta S$ (Lecture 2.1). The temperature is the same at both ends, so $T\Delta S = \Delta(TS)$ and

$$
W_{rev} = \Delta E - T\Delta S = \Delta(E - TS)
$$

The reversible work at fixed temperature is the change of a state function. That function is the **Helmholtz free energy**, $F = E - TS$.

3. **Any other way.** From step 1, $W = W_{rev} + Q_{rev} - Q = W_{rev} + (T\Delta S - Q)$. The Clausius inequality of Lecture 2.1 says $Q \leq T\Delta S$ for any process in contact with a bath, so the bracket cannot be negative:

$$
W \;\geq\; W_{rev} = \Delta F
$$

Work done in a hurry is partly dissipated inside the system. To end at the bath temperature the system must hand that part to the bath as heat, so less than $W$ is stored. The shortfall is the entropy produced: $\Delta S_{total} = \Delta S - Q/T$, so $W - \Delta F = T\Delta S - Q = T\,\Delta S_{total}$.

:::{important} **Reversible work theorem**

$$
W \;\geq\; \Delta F, \qquad F = E - TS
$$

- $F$: the **Helmholtz free energy**. Its change $\Delta F = \Delta E - T\Delta S$ is the **minimum work** needed to take the system from one state to the other at temperature $T$, reached only by a reversible process.
- If the system does work on its surroundings, $W < 0$, then $-\Delta F$ is the **most work** it can deliver.
- The difference $W - \Delta F = T\,\Delta S_{total} \geq 0$ is the **dissipated work**, released into the bath as heat.
:::

```{code-cell} python
:tags: [hide-input]
# fig: fe_pulling
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
k, l1, l2 = 0.1, 5.0, 20.0                             # pN/nm and nm: a chain with a linear force-extension curve
l, ls = np.linspace(0, 23, 200), np.linspace(l1, l2, 100)
zx = np.linspace(0, l2, 29); zy = 3.1 + 0.16 * np.where(np.arange(29) % 2, 1, -1); zy[[0, -1]] = 3.1   # the chain
fig, axes = plt.subplots(2, 1, figsize=(5.6, 4.9), sharex=True, gridspec_kw={"hspace": 0.34})
for ax, fast in zip(axes, [False, True]):
    ax.plot(l, k * l, color=CARDINAL, lw=1.6, ls="--")
    ax.fill_between(ls, 0, k * ls, color=TEAL, alpha=0.3, lw=0)                       # stored in the chain
    if fast:
        ax.fill_between(ls, k * ls, k * l2, color=ORANGE, alpha=0.4, lw=0)            # dissipated
        ax.plot([l1, l2], [k * l2, k * l2], color="k", lw=2.8)
        ax.set_title(f"irreversible, full force at once:  $W$ = {k * l2 * (l2 - l1):.0f} pN nm", loc="left", fontsize=12.5)
    else:
        ax.plot(ls, k * ls, color="k", lw=2.8)
        ax.set_title(f"reversible, force raised slowly:  $W_{{rev}}$ = {0.5 * k * (l2**2 - l1**2):.2f} pN nm", loc="left", fontsize=12.5)
    ax.plot([0, 0], [2.75, 3.45], color="k", lw=4)                                     # wall
    ax.plot(zx, zy, color="k", lw=1.3); ax.plot(l2, 3.1, "o", color="k", ms=7)
    ax.annotate("", xy=(l2 + 3.6, 3.1), xytext=(l2 + 0.4, 3.1), arrowprops=dict(arrowstyle="-|>", color="k", lw=2, mutation_scale=15))
    ax.text(l2 + 4.0, 3.1, "$f$", fontsize=14, va="center")
    for x0 in (l1, l2):
        ax.plot([x0, x0], [0, 2.7], color=GRAY, lw=0.8, ls=":")
    ax.set_xlim(0, 26); ax.set_ylim(0, 3.6); ax.set_yticks([]); ax.set_ylabel("force")
axes[1].set_xticks([l1, l2]); axes[1].set_xticklabels([r"$l_1$", r"$l_2$"]); axes[1].set_xlabel("extension $l$")
fig.legend(handles=[Line2D([], [], color=CARDINAL, lw=1.6, ls="--", label="equilibrium force $f_{eq}(l)$"),
                    Line2D([], [], color="k", lw=2.8, label="applied force $f$"),
                    Patch(color=TEAL, alpha=0.3, label=r"stored: $\Delta F$"),
                    Patch(color=ORANGE, alpha=0.4, label="dissipated as heat")],
           loc="lower center", bbox_to_anchor=(0.5, 0.94), ncol=2, fontsize=11.5, columnspacing=1.4)
plt.show()
```

Fig. Two ways of stretching a chain molecule from $l_1$ to $l_2$ in a bath, following Limmer. The chain is drawn at the top of each panel, anchored to a wall and pulled by the force $f$. Red dashed: the equilibrium force-extension curve $f_{eq}(l)$, linear here. Black: the applied force; the work is the area under it. Top: the force is raised slowly so that it always matches $f_{eq}$. Bottom: the full final force is applied at once, and the chain is dragged to $l_2$ against it.

- **The slow pull does the least work.** Its area (teal) is $W_{rev} = \Delta F$; any faster protocol pushes harder than the chain resists at some point and does more.
- **The extra area is heat.** The fast pull stores the same teal area, since the two states are the same. The orange area on top of it is the dissipated work, released into the bath (Problem 4 works the numbers).

The widget stretches the same chain live. Pull it slowly, faster and suddenly, and compare the work with the free energy stored in the chain.

```{anywidget} ../widgets/pulling.mjs
{}
```

- **The teal area is the same every time.** It is $\Delta F = 18.75$ pN nm, the work the chain stores and can give back.
- **The orange area is the price of haste.** When the force runs ahead of the chain, the extra work, $W - \Delta F$, is dissipated as heat: 0.7 pN nm for the slow pull, 5.1 for the faster one and 11.25 for the sudden one.
- **For one small molecule the work also fluctuates.** A single pull of a real chain can even come in below $\Delta F$; the theorem is a statement about the average, and its exact form is the Jarzynski equality of Lecture 6.6.

#### Minimum free energy at fixed T and V

If the volume is fixed and nothing else does work on the system, $W = 0$, and the theorem becomes $\Delta F \leq 0$. Releasing an internal constraint at fixed $T$ and $V$ can only lower $F$.

This is the entropy maximum in different clothes. With no work the heat is $Q = \Delta E$, the bath's entropy changes by $-\Delta E/T$, and

$$
\Delta S_{total} = \Delta S - \frac{\Delta E}{T} = -\frac{\Delta F}{T}
$$

A concrete case shows the two pictures side by side. Take $N$ molecules in a bath, each either in a low state or in a high state that costs an energy $\varepsilon = k_BT$, and let the internal variable $\xi$ be the fraction in the high state.

```{code-cell} python
:tags: [hide-input]
# fig: fe_smax_fmin
xi = np.linspace(0.004, 0.996, 400)                    # fraction of molecules in the high state
eps = 1.0                                              # its energy, in units of k_B T
S_sys = -(xi * np.log(xi) + (1 - xi) * np.log(1 - xi)) # entropy of the system, per N k_B
S_bath = -eps * xi                                     # the bath pays the energy: -E/T, per N k_B
F_sys = eps * xi - S_sys                               # F = E - T S of the system, per N k_B T
xi_eq = 1 / (1 + np.exp(eps))
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(5.6, 5.6), sharex=True, gridspec_kw={"hspace": 0.42})
ax1.plot(xi, S_sys, color=PURPLE, lw=1.8, label="system, $S$")
ax1.plot(xi, S_bath, color=ORANGE, lw=1.8, label="bath, $-E/T$")
ax1.plot(xi, S_sys + S_bath, color=TEAL, lw=3, label="total")
ax1.plot(xi_eq, np.log(1 + np.exp(-eps)), "o", color=CARDINAL, ms=9, zorder=5)
ax2.plot(xi, F_sys, color="k", lw=3, label="system alone, $F = E - TS$")
ax2.plot(xi_eq, -np.log(1 + np.exp(-eps)), "o", color=CARDINAL, ms=9, zorder=5)
for ax in (ax1, ax2):
    ax.axvline(xi_eq, color=CARDINAL, lw=1.4, ls="--"); ax.axhline(0, color=GRAY, lw=0.6)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=11.5, columnspacing=1.4, handlelength=1.6)
    ax.set_yticks([])
ax1.set_ylabel("entropy"); ax2.set_ylabel("free energy")
ax2.set_xlim(0, 1); ax2.set_xticks([0, xi_eq, 1]); ax2.set_xticklabels(["0", r"$\xi^{eq}$", "1"])
ax2.set_xlabel(r"internal variable $\xi$")
plt.show()
```

Fig. One internal variable, two ways of finding its equilibrium value. Top: the entropy of the system (purple) rises as molecules are excited, the entropy of the bath (orange) falls because the bath pays the energy, and their sum (teal) has a maximum. Bottom: the free energy of the system alone (black). Its minimum sits at the same $\xi^{eq}$ (red dashed), because $F = -T S_{total}$ up to a constant.

- **The system alone would choose $\xi = 1/2$, the bath $\xi = 0$.** The total entropy peaks at the compromise, as it did for the two systems that shared 80 J at the start of the lecture.
- **$F$ keeps the bath's books for it.** The term $E$ in $F = E - TS$ is the bath's entropy, $-E/T$, multiplied by $-T$. Minimizing $F$ of the system is maximizing the entropy of system plus bath, and the bath no longer has to be drawn.

:::{important} **Free energy minimization at fixed T and V**

$$
\Delta F \leq 0, \qquad \xi^{eq} = \arg\min_{\xi}\; F(T, V, N; \xi)
$$

- Spontaneous change at fixed $T$ and $V$ lowers the Helmholtz free energy; equilibrium is its minimum over the internal variables.
- From the derivation, $-\Delta F/T$ is the entropy gained by system plus bath: minimizing $F$ **is** maximizing the total entropy, written for the system alone.
- $F = E - TS$ shows the competition: low energy favors order, high entropy favors disorder, and $T$ sets the exchange rate between them.
:::

:::{tip} **Going further: the free energy as the cost of a fluctuation**
:class: dropdown

The minimum principle says where $\xi$ settles. Counting microstates, as in Lecture 1.4, says more: how likely the system is to be found away from the minimum.

**Step 1: the entropy of system plus bath.** Hold the internal variable at $\xi$. The system then has the energy $E(\xi)$ and the entropy $S(\xi)$, and the bath has the rest of the total energy:

$$
S_{total}(\xi) = S(\xi) + S_{bath}\big(E_{tot} - E(\xi)\big)
$$

**Step 2: the bath is large.** The energy of the system is a small part of $E_{tot}$, so expand the entropy of the bath to first order, with $\partial S_{bath}/\partial E = 1/T$:

$$
S_{bath}\big(E_{tot} - E\big) = S_{bath}(E_{tot}) - \frac{E}{T}
$$

The next term is $-E^2/(2T^2C_{bath})$. It vanishes as the heat capacity of the bath grows: a bath is a body whose temperature does not notice the exchange.

**Step 3: collect the terms that depend on $\xi$.** The first term of the bath's entropy is a constant, and the rest is the free energy of the system alone:

$$
S_{total}(\xi) = \text{const} - \frac{E(\xi) - TS(\xi)}{T} = \text{const} - \frac{F(\xi)}{T}
$$

**Step 4: count.** By Boltzmann's formula the number of microstates of system plus bath with the internal variable at $\xi$ is $e^{S_{total}(\xi)/k_B}$. When all of them are equally likely, the probability of $\xi$ is its share of the count:

$$
P(\xi) \;\propto\; e^{S_{total}(\xi)/k_B} \;\propto\; e^{-F(\xi)/k_BT}
$$

**Step 5: bring out the size of the system.** The free energy is extensive, $F(\xi) = N f(\xi)$, with $f$ the free energy per molecule. Measured from the minimum,

$$
P(\xi) \approx e^{-N\,I(\xi)}, \qquad I(\xi) = \frac{f(\xi) - f(\xi^{eq})}{k_BT}
$$

- **This is a large deviation principle, and the rate function is a free energy.** $I(\xi)$ is zero at the minimum of $F$ and positive everywhere else, the form of Lecture 1.3 ([Appendix A6](../appendix_a/a6_large_deviations.md)). In Lecture 1.4 the rate function of an isolated system was the entropy that a macrostate lacks; in a bath it is the free energy that the macrostate has in excess.
- **The minimum principle is the limit of large $N$.** The width of $P(\xi)$ shrinks as $1/\sqrt{N}$, so for a mole of molecules every value of $\xi$ but the minimum is exponentially unlikely, and thermodynamics may speak of the equilibrium value.
- **The molecules of the figure.** With $\varepsilon = k_BT$ the free energy per molecule is $f/k_BT = \xi + \xi\ln\xi + (1 - \xi)\ln(1 - \xi)$, with its minimum $-\ln(1 + e^{-1})$ at $\xi^{eq} = 1/(1 + e) = 0.27$. Subtracting gives $I(\xi) = \xi\ln(\xi/\xi^{eq}) + (1 - \xi)\ln[(1 - \xi)/(1 - \xi^{eq})]$: the rate function of Lecture 1.3 for $N$ molecules that are excited independently with probability $\xi^{eq}$.
- **The normalization is the partition function.** The sum of $e^{-F(\xi)/k_BT}$ over all values of $\xi$ is dominated by the minimum, so its logarithm is $-F/k_BT$ at equilibrium. Lecture 3.1 names that sum $Z$ and turns the statement around: $F = -k_BT\ln Z$.
:::

#### Minimum free energy at fixed T and p

In the laboratory a flask is usually open to the atmosphere. The atmosphere holds the pressure fixed, and it takes part in every change of volume, so not all of the work in the reversible work theorem is ours to use.

```{code-cell} python
:tags: [hide-input]
# fig: fe_gibbs_work
fig, ax = plt.subplots(figsize=(4.6, 4.6))
ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis("off")
ax.add_patch(plt.Rectangle((0.6, 0.6), 6.8, 5.6, fc=ORANGE, ec="none", alpha=0.16))              # bath
ax.text(4.0, 1.05, "bath at $T$", color="black", fontsize=12.5, ha="center")
ax.add_patch(plt.Rectangle((2.0, 1.8), 4.0, 3.6, fc=TEAL, ec="none", alpha=0.2))                 # system
ax.plot([2.0, 2.0, 6.0, 6.0], [7.4, 1.8, 1.8, 7.4], color="k", lw=2.4)                           # cylinder walls
ax.add_patch(plt.Rectangle((2.05, 5.4), 3.9, 0.45, fc="k", ec="none"))                           # piston
ax.text(4.0, 3.6, "system", color="black", fontsize=13.5, ha="center", va="center")
for x in (2.8, 4.0, 5.2):                                                                        # the atmosphere pushes down
    ax.annotate("", xy=(x, 5.95), xytext=(x, 7.5), arrowprops=dict(arrowstyle="-|>", color=PURPLE, lw=2.2, mutation_scale=16))
ax.text(4.0, 8.35, "atmosphere, pressure $p$\nwork on the system:  $-p\\,\\Delta V$", color=PURPLE, fontsize=12.5, ha="center", va="center")
ax.annotate("", xy=(6.1, 3.6), xytext=(8.6, 3.6), arrowprops=dict(arrowstyle="-|>", color=CARDINAL, lw=2.6, mutation_scale=18))
ax.text(8.55, 4.75, "$W_{other}$", color=CARDINAL, fontsize=15, ha="center")
ax.text(8.55, 2.3, "electrical,\nmechanical,\nosmotic", color=CARDINAL, fontsize=11.5, ha="center", va="center")
plt.show()
```

Fig. A system in a bath (orange) and open to the atmosphere. Work reaches it in two ways. The atmosphere (purple) presses on it with the constant pressure $p$ and does the work $-p\,\Delta V$ whenever the volume changes. Everything else (red), such as electrical work from a battery, mechanical work from a motor or osmotic work across a membrane, is $W_{other}$.

1. **Two kinds of work.** The total work on the system is $W = -p\,\Delta V + W_{other}$. The first term is not optional: an expanding system must push the atmosphere back, and a contracting one is pushed in.
2. **Reversible work theorem.** The total work obeys $W \geq \Delta F$, so $-p\,\Delta V + W_{other} \geq \Delta F$.
3. **Move the atmosphere's share to the other side.** The pressure is constant, so $p\,\Delta V = \Delta(pV)$ and

$$
W_{other} \;\geq\; \Delta F + p\,\Delta V = \Delta(F + pV)
$$

The work that is ours to supply or collect is bounded by the change of a new state function, $G = F + pV = E - TS + pV$.

:::{important} **Gibbs free energy and useful work**

$$
W_{other} \geq \Delta G, \quad G = E - TS + pV, \quad \Delta G \leq 0 \ \text{ when } W_{other} = 0
$$

- $G$: the **Gibbs free energy**, the free energy for fixed $T$ and $p$. Equilibrium at fixed $T$ and $p$ is the minimum of $G(T, p, N; \xi)$.
- $W_{other}$: all work except pushing back the atmosphere, such as electrical, mechanical or osmotic work. $-\Delta G$ is the most of it a process can deliver.
- This is the free energy of chemistry and biochemistry: $\Delta G < 0$ is the criterion for a spontaneous reaction at constant $T$ and $p$.
:::

:::{note} **Example: how much work can one ATP do?**

In a cell, hydrolysis of ATP has $\Delta G \approx -50$ kJ/mol. A kinesin motor takes one 8 nm step along a microtubule per ATP and stalls against a load of about 6 pN. What fraction of the available free energy does it turn into work at stall?

**Solution.** Per molecule, $-\Delta G = 50\times 10^3/(6.02\times 10^{23})$ J $= 8.3\times 10^{-20}$ J $= 83$ pN nm. That is the most non-expansion work one hydrolysis can deliver. At stall the motor does $6\ \text{pN} \times 8\ \text{nm} = 48$ pN nm per step, about 60% of the bound. No law is broken, and the remaining 35 pN nm, about 8 $k_BT$, is dissipated as heat. A motor turns free energy into work directly, at one temperature, with no hot and cold reservoir involved.
:::

### Legendre transforms

#### Trading variables

The energy $E(S, V, N)$ has extensive natural variables, but the laboratory controls $T$ and $p$. The free energies above do exactly the trade we need: $F$ is naturally a function of $T$ and $V$, $G$ of $T$ and $p$. The combination $E - TS$ does not have to be guessed. It appears as soon as the temperature is held constant.

1. **Start** from the Gibbs relation, $dE = T\,dS - p\,dV + \mu\,dN$. The differentials on the right show that $E$ is a function of $S$, $V$ and $N$.
2. **Hold $T$ constant.** Then $T\,dS = d(TS)$, a total differential, and it can be moved to the left:

$$
d(E - TS) = -p\,dV + \mu\,dN \qquad (T\ \text{constant})
$$

3. **Name it.** At constant temperature the natural quantity is $F = E - TS$: its change is the reversible work, as in the reversible work theorem.
4. **Let $T$ vary too.** In general $d(TS) = T\,dS + S\,dT$, so one more term survives:

$$
dF = dE - T\,dS - S\,dT = -S\,dT - p\,dV + \mu\,dN
$$

The differentials on the right are now $dT$, $dV$ and $dN$, so $F$ is a function of $T$, $V$ and $N$. The entropy has not disappeared: it is the slope $S = -(\partial F/\partial T)_{V,N}$. The same steps work for any conjugate pair held constant: constant $p$ gives $E + pV$, constant $T$ and $p$ give $E - TS + pV$.

:::{important} **Legendre transform of the energy**

$$
\Phi = E - \sum_i f_iX_i \quad\Longrightarrow\quad d\Phi = -\sum_{i\ \text{swapped}} X_i\,df_i \;+ \sum_{j\ \text{kept}} f_j\,dX_j
$$

- Start from $dE = \sum_k f_k\,dX_k$, with the conjugate pairs $(f, X) = (T, S), (-p, V), (\mu, N)$, and pick the pairs to swap.
- The terms $f_i\,dX_i$ cancel, so $\Phi$ depends on the swapped variables only through the intensive $f_i$.
- Each potential is minimized at equilibrium when its own natural variables are held fixed.
- The transform of a general function, with its geometry, is in [Appendix A5](../appendix_a/a5_legendre.md).
:::

Swapping one, two or three pairs gives the potentials in use:

| potential | definition | natural variables | differential | minimized at fixed |
|:--|:--|:--|:--|:--|
| internal energy | $E$ | $S, V, N$ | $dE = T\,dS - p\,dV + \mu\,dN$ | $S, V, N$ |
| enthalpy | $H = E + pV$ | $S, p, N$ | $dH = T\,dS + V\,dp + \mu\,dN$ | $S, p, N$ |
| Helmholtz free energy | $F = E - TS$ | $T, V, N$ | $dF = -S\,dT - p\,dV + \mu\,dN$ | $T, V, N$ |
| Gibbs free energy | $G = E - TS + pV$ | $T, p, N$ | $dG = -S\,dT + V\,dp + \mu\,dN$ | $T, p, N$ |
| grand potential | $\Psi = E - TS - \mu N$ | $T, V, \mu$ | $d\Psi = -S\,dT - p\,dV - N\,d\mu$ | $T, V, \mu$ |

- **Every derivative is a physical quantity.** $S = -(\partial F/\partial T)_V$, $p = -(\partial F/\partial V)_T$, $V = (\partial G/\partial p)_T$, and with the Euler relation, $G = \mu N$ and $\Psi = -pV$.
- **Stability, again.** $F$ is convex in $V$ and concave in $T$: $(\partial^2 F/\partial V^2)_T = 1/(V\kappa_T) \geq 0$ gives $\kappa_T > 0$, and $-(\partial^2 F/\partial T^2)_V = C_V/T \geq 0$ gives $C_V > 0$ again.

:::{tip} **Going further: both stability conditions from one quadratic form**
:class: dropdown

The stability box took one direction at a time. Letting two halves of a system exchange entropy and volume together gives $C_V > 0$ and $\kappa_T > 0$ in one step, and shows that no third condition is hiding.

**Step 1: split the system and move a little across.** Cut a uniform system into two equal halves, each with entropy $S$ and volume $V$, and move $\delta S$ and $\delta V$ from one half to the other. The totals are fixed and the transfer is an internal variable, so by the energy minimum principle the energy of the pair cannot fall:

$$
\Delta E = E(S + \delta S, V + \delta V) + E(S - \delta S, V - \delta V) - 2E(S, V) \;\geq\; 0
$$

**Step 2: expand to second order.** The first-order terms cancel, because what one half gains the other loses. The second-order terms are the same in both halves and add:

$$
\Delta E = E_{SS}\,\delta S^2 + 2E_{SV}\,\delta S\,\delta V + E_{VV}\,\delta V^2
$$

Here $E_{SS} = \partial^2E/\partial S^2$, and likewise for the other two.

**Step 3: write it with the conjugate variables.** The first derivatives of the energy are $T$ and $-p$. In the half that gained, the temperature therefore changes by $\delta T = E_{SS}\,\delta S + E_{SV}\,\delta V$ and the pressure by $\delta p = -E_{SV}\,\delta S - E_{VV}\,\delta V$. Multiplying the first by $\delta S$ and the second by $\delta V$ rebuilds the quadratic form:

$$
\Delta E = \delta T\,\delta S - \delta p\,\delta V \;\geq\; 0
$$

**Step 4: take $T$ and $V$ as the independent variables.** Then $\delta S = (C_V/T)\,\delta T + (\partial S/\partial V)_T\,\delta V$, because $C_V = T(\partial S/\partial T)_V$, and $\delta p = (\partial p/\partial T)_V\,\delta T + (\partial p/\partial V)_T\,\delta V$. The cross terms are $\delta T\,\delta V$ times $(\partial S/\partial V)_T - (\partial p/\partial T)_V$. That difference is zero: by $dF = -S\,dT - p\,dV$ both are the mixed second derivative of $F$, with the same sign (a Maxwell relation, Lecture 2.3). With $(\partial p/\partial V)_T = -1/(V\kappa_T)$ what remains is a sum of two squares:

$$
\Delta E = \frac{C_V}{T}\,\delta T^2 + \frac{1}{V\kappa_T}\,\delta V^2 \;\geq\; 0
$$

**Step 5: read off the conditions.** $\delta T$ and $\delta V$ can be chosen independently, so each coefficient has to be positive on its own:

$$
C_V \geq 0, \qquad \kappa_T \geq 0
$$

- **Two conditions, not three.** In the variables $S$ and $V$ a positive quadratic form needs $E_{SS} \geq 0$, $E_{VV} \geq 0$ and $E_{SS}E_{VV} \geq E_{SV}^2$. With one variable from each conjugate pair, here $T$ and $V$, the cross term is gone and two conditions say it all.
- **Another choice gives other responses.** With $S$ and $p$ as the independent variables the same steps give $\Delta E = (T/C_p)\,\delta S^2 + V\kappa_S\,\delta p^2$: the heat capacity at constant pressure and the adiabatic compressibility $\kappa_S$ are positive too.
- **This is Le Chatelier's principle with numbers.** A fluctuation that heats one half by $\delta T$ and compresses it by $\delta V$ costs the energy $\Delta E$, and the system returns. Where $1/\kappa_T$ falls to zero the volume term vanishes and density fluctuations cost nothing: the edge of stability, met in Lecture 2.3.
- **In Module 3 each coefficient is a variance.** The energy of a system in a bath fluctuates with $\sigma_E^2 = k_BT^2C_V$ (Lecture 3.1), and the number of molecules in an open volume with $\sigma_N^2 = \langle N\rangle\,nk_BT\kappa_T$ (Lecture 3.4). A variance cannot be negative, which is the microscopic reason behind both conditions.
:::

#### The geometry of the transform

In the four steps above the temperature entered as a slope, $T = (\partial E/\partial S)_{V,N}$. To find $F$ at a given $T$, look for the point on the curve $E(S)$ where the tangent has slope $T$. That is the point where the vertical gap between the curve and the straight line $E = TS$ is smallest.

```{code-cell} python
:tags: [hide-input]
# fig: fe_min_gap
Sg = np.linspace(0, 4, 300)
Eg = 2 + 0.25 * Sg**2                                    # a convex E(S) at fixed V, N, for illustration
Ts, Ss = 1.0, 2.0                                        # temperature T and the point where E'(S) = T
Fs = 2 + 0.25 * Ss**2 - Ts * Ss                          # the smallest gap, F = E - T S
fig, ax = plt.subplots(figsize=(6.4, 4.4))
ax.plot(Sg, Eg, color="k", lw=2.6)
ax.plot(Sg, Ts * Sg, color=CARDINAL, lw=2)
ax.plot(Sg, Fs + Ts * Sg, color=TEAL, lw=1.6)
ax.plot([Ss, Ss], [Ts * Ss, Ts * Ss + Fs], color=TEAL, lw=4, solid_capstyle="butt", label="smallest gap: $F$")
ax.plot([3.4, 3.4], [Ts * 3.4, 2 + 0.25 * 3.4**2], color=GRAY, lw=2.2, ls=":", label="a larger gap")
ax.plot([0, 0], [0, Fs], color=TEAL, lw=7, solid_capstyle="butt", clip_on=False, zorder=4)   # the same length on the axis
ax.plot(0, Fs, "s", color=TEAL, ms=9, clip_on=False, zorder=5)
for y_end, lab, col in [(Eg[-1], "$E(S)$", "k"), (Fs + Ts * 4, "tangent, slope $T$", TEAL), (Ts * 4, "$E = TS$", CARDINAL)]:
    ax.text(4.1, y_end, lab, color=col, fontsize=13, va="center")          # each label at the end of its line
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=12, columnspacing=1.6, handlelength=1.6)
ax.set_xlim(0, 5.9); ax.set_ylim(0, 6.4)
ax.set_xticks([Ss]); ax.set_xticklabels(["$S^*$"]); ax.set_yticks([Fs]); ax.set_yticklabels(["$F$"])
ax.set_xlabel("entropy $S$"); ax.set_ylabel("energy $E$")
plt.show()
```

Fig. $F(T) = \min_S[E(S) - TS]$ read off a graph. Black: the energy as a function of entropy. Red: the line $E = TS$. The vertical gap between them is $E - TS$; it is smallest (thick teal) at the entropy $S^*$ where the curve is parallel to the line, $\partial E/\partial S = T$, and that smallest gap is $F$. Any other gap is larger (gray dotted). The tangent at $S^*$ (thin teal) is parallel to the red line, so it stays the same distance above it everywhere: it cuts the vertical axis at the same value $F$ (square, with the same teal length drawn on the axis).

- **The free energy is the smallest gap.** At each $S$ the gap is $E(S) - TS$. It shrinks while the curve is less steep than the line and grows once it is steeper, so it is smallest where the two are parallel, $\partial E/\partial S = T$. That smallest gap is $F(T) = \min_S[E(S) - TS]$, and the formula $F = E - TS$ is the gap evaluated at $S^*$.
- **The intercept is the same length.** The tangent at $S^*$ is parallel to the line $E = TS$, and two parallel lines are the same vertical distance apart everywhere. At $S = 0$ the red line is at zero, so the height of the tangent there, its intercept, is again $F$.
- **Minimizing over $S$ is the bath's job.** At fixed $T$ the system exchanges energy with the bath until $E - TS$ is as small as it can be, which is the free energy minimum principle seen on one curve.

Each temperature picks out one tangent of $E(S)$, and $F(T)$ records where that tangent cuts the axis. The function $F(T)$ is therefore a list of the tangent lines of $E(S)$, one slope and one intercept each.

```{code-cell} python
:tags: [hide-input]
# fig: fe_legendre
Tt = np.linspace(0, 2.1, 200)                            # the same E(S) = 2 + S^2/4: T = S/2, F = 2 - T^2
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.0), gridspec_kw={"wspace": 0.3})
ax1.plot(Sg, Eg, color="k", lw=2.6)
ax2.plot(Tt, 2 - Tt**2, color=GRAY, lw=1.6, ls="--")
for St, col in zip([0.8, 2.0, 3.0, 3.8], [PURPLE, TEAL, ORANGE, CARDINAL]):
    slope = St / 2                                       # T = dE/dS
    intercept = 2 + 0.25 * St**2 - slope * St            # F = E - T S
    ax1.plot(Sg, slope * Sg + intercept, color=col, lw=1.5)
    ax1.plot(St, 2 + 0.25 * St**2, "o", color=col, ms=7)
    ax1.plot(0, intercept, "s", color=col, ms=8, clip_on=False, zorder=5)
    ax2.plot(slope, intercept, "s", color=col, ms=9)
ax1.text(3.15, 5.9, "$E(S)$", fontsize=14)
ax2.text(1.25, 1.2, "$F(T)$", fontsize=14)
ax1.axhline(0, color=GRAY, lw=0.6); ax2.axhline(0, color=GRAY, lw=0.6)
ax1.set(xlim=(0, 4.4), ylim=(-2.2, 6.6), xlabel="entropy $S$", ylabel="energy $E$")
ax2.set(xlim=(0, 2.1), ylim=(-2.2, 2.4), xlabel="slope of the tangent, $T$", ylabel="its intercept, $F$")
ax1.set_xticks([]); ax1.set_yticks([0]); ax2.set_xticks([]); ax2.set_yticks([0])
plt.show()
```

Fig. Left: the same $E(S)$ as in the previous figure (black) and four of its tangents; squares mark where each tangent cuts the vertical axis. The teal one is the tangent of the previous figure. Right: one square per tangent, its intercept against its slope, in the same colors. The squares fall on $F(T)$ (gray dashed).

- **The tangents carry the whole curve.** Draw enough of them and their envelope is $E(S)$ again: $E(S) = \max_T[\,F(T) + TS\,]$. Nothing is lost by switching from $S$ to $T$, so $F(T, V, N)$ is a fundamental equation as complete as $E(S, V, N)$.
- **A convex $E$ gives a concave $F$.** $E(S)$ curves upward, so hotter tangents touch further right and cut the axis lower: $F$ falls with $T$ and curves downward. Its slope is $-S$ and its curvature is $-C_V/T$.

The construction is not special to thermodynamics. For any convex function $f(x)$ the slope $p = f'(x)$ keeps increasing with $x$, so each slope belongs to exactly one point and the curve can be stored as its tangents.

:::{important} **Legendre transform**

$$
g(p) = \max_x\big[\,p\,x - f(x)\,\big] = p\,x(p) - f\big(x(p)\big), \qquad f'\big(x(p)\big) = p
$$

- $g$ is convex too, and transforming it again returns $f$: $f(x) = \max_p[\,p\,x - g(p)\,]$. No information is lost.
- The intercept of the tangent of slope $p$ is $f - p\,x = -g(p)$. At the touching point $f(x) + g(p) = p\,x$.
- **Thermodynamics keeps the intercept itself.** With $f = E$, $x = S$ and $p = T$, the transform is $g = -F$: $-F(T) = \max_S[\,TS - E(S)\,]$, and $F = E - TS$ is the relation $f + g = p\,x$ at the touching point.
:::

:::{note} **Example: the transform of a parabola**

Find the Legendre transform of $f(x) = x^2$ and check that transforming back returns $f$.

**Solution.** $p = f'(x) = 2x$, so $x(p) = p/2$ and $g(p) = p\cdot p/2 - p^2/4 = p^2/4$. Back: $x = g'(p) = p/2$, so $p = 2x$ and $x\cdot 2x - (2x)^2/4 = x^2$.
:::

The definition can be used as it stands: for every slope $p$, take the largest value of $p\,x - f(x)$ over a grid of $x$. No derivative is needed.

```{code-cell} python
:tags: [hide-input]
x = np.linspace(-3, 3, 601)
f = x**2                                                      # a convex function

p = np.linspace(-4, 4, 401)                                   # slopes
g = np.max(p[:, None] * x[None, :] - f[None, :], axis=1)      # g(p) = max_x [p x - f(x)]
f_back = np.max(x[:, None] * p[None, :] - g[None, :], axis=1) # transform once more

inside = np.abs(x) <= 2                                       # where the slope 2x is on the p grid
print(f"largest |g(p) - p^2/4|      = {np.abs(g - p**2 / 4).max():.1e}")
print(f"largest |f_back(x) - f(x)|  = {np.abs(f_back - f)[inside].max():.1e}")
```

Drag the red point along the curve, or press *sweep*; the right panel collects one point per tangent. The widget opens on the photon gas, where the slope is the temperature and the intercept is the Helmholtz free energy. Then try $x^2/2$, which is its own transform, and $e^x$ and $x\ln x - x$, which are each other's transforms.

```{anywidget} ../widgets/legendre_tangent.mjs
{"fn": "photon"}
```

- **A steeper tangent touches further right.** Convexity keeps the map from slope to point one-to-one; on a curve with a dip, two points would share a slope.
- **For the photon gas the intercept is negative and falls as $T^4$.** That is $F(T)$, and its slope gives the entropy, $S = -\partial F/\partial T$.
- **Thermodynamics uses the minimum, mathematics the maximum.** $\max_S[TS - E] = -\min_S[E - TS]$: the same construction with the opposite sign, which is why the widget's right panel plots $g = -F$.

:::{note} **Example: the photon gas**

Black-body radiation in a cavity of volume $V$ has $E = aVT^4$ and $S = \tfrac{4}{3}aVT^3$, with $a$ a constant. Write $E(S, V)$, find $F(T, V)$ by Legendre transform, and use it to find the radiation pressure.

**Solution.** Eliminate $T$: $T = (3S/4aV)^{1/3}$, so $E(S, V) = \left(\tfrac{3}{4}\right)^{4/3}a^{-1/3}V^{-1/3}S^{4/3}$, a convex function of $S$. Its slope $\partial E/\partial S = (3S/4aV)^{1/3}$ is indeed $T$. Then

$$
\begin{aligned}
F(T, V) &= E - TS = aVT^4 - \tfrac{4}{3}aVT^4 = -\tfrac{1}{3}aVT^4 \\
p &= -\left(\frac{\partial F}{\partial V}\right)_T = \tfrac{1}{3}aT^4 = \frac{E}{3V}
\end{aligned}
$$

Light pushes on the walls with one third of its energy density. Check: $-\partial F/\partial T = \tfrac{4}{3}aVT^3 = S$. [Appendix C1](../appendix_c/01_quantum_stat.md) derives $E = aVT^4$ from the Planck distribution.
:::

:::{tip} **Going further: ten questions to test yourself**
:class: dropdown

1. Give an example of a process in which a system is not heated but its temperature rises, and one in which it is heated but its temperature does not change.
2. Which of these are in equilibrium, which in a time-dependent non-equilibrium state, and which in a steady state: a cup of tea cooling on a table; wine stored in a cellar; the sun; the earth's atmosphere; the electrons in the wire of a flashlight that is switched off; the same, switched on? When can a nearly steady state be treated as equilibrium?
3. What is a constraint in thermodynamics, and why can its removal never decrease the entropy?
4. What is a quasistatic process, and how is the idealization used to compute changes of state functions?
5. What is the difference between the fundamental equation $S(E, V, N)$ and a state equation such as $pV = nRT$?
6. Why does the entropy tend to its maximum during a spontaneous change of an isolated system?
7. Why do we introduce free energies? Explain why minimizing a free energy is equivalent to maximizing the total entropy.
8. Can the entropy of part of a system decrease? Give examples.
9. Does the entropy change between two equilibrium states depend on the path?
10. How is an adiabatic process different from a quasistatic one and from a reversible one?
:::

### Summary

:::{list-table}
:header-rows: 1
:widths: 22 38 40

* - idea
  - key equation
  - what it says
* - entropy maximization
  - $\xi^{eq} = \arg\max_\xi S(E, \mathbf{X}; \xi)$
  - a released constraint settles at the entropy maximum
* - equilibrium conditions
  - $T_A = T_B, \;\; p_A = p_B, \;\; \mu_A = \mu_B$
  - each kind of exchange equalizes its intensive variable
* - Euler and Gibbs–Duhem
  - $E = TS - pV + \mu N, \;\; S\,dT - V\,dp + N\,d\mu = 0$
  - the intensive variables are not independent; $\mu = \mu^\circ + k_BT\ln(p/p^\circ)$ for a gas
* - energy minimum
  - $\xi^{eq} = \arg\min_\xi E(S, \mathbf{X}; \xi)$
  - the same equilibrium read at fixed $S$; in a bath it becomes the minimum of $F$
* - stability
  - $\partial^2 S/\partial E^2 \leq 0 \;\Rightarrow\; C_V > 0$
  - concave entropy; fluctuations undo themselves (Le Chatelier)
* - reversible work theorem
  - $W \geq \Delta F, \;\; F = E - TS$
  - least work at constant $T$; the excess is dissipated
* - minimum of $F$
  - $\Delta F \leq 0$ at fixed $T, V$
  - free energy minimum = total entropy maximum
* - minimum of $G$
  - $W_{other} \geq \Delta G, \;\; G = E - TS + pV$
  - fixed $T, p$: $\Delta G < 0$ is spontaneous; $-\Delta G$ is the most useful work
* - Legendre transform of $E$
  - $\Phi = E - \sum_i f_iX_i$
  - trades $X_i$ for $f_i$: $H$, $F$, $G$, $\Psi$
* - Legendre transform
  - $g(p) = \max_x[\,p\,x - f(x)\,]$
  - a convex curve as the family of its tangents; involutive
:::

Lecture 2.3 puts the potentials to work: Maxwell relations and response functions, the chemical potential of mixtures and the equilibrium constant, and what happens when a free energy fails to be convex.

### Problems

Problems 1 to 5 come with worked solutions. Problems 6 to 8 are for class and homework, without solutions.

#### Problem 1: Sharing energy and volume

Return to systems A and B of the Example "who gets the energy?", each with $S = (NVE)^{1/3}$, $N_A = 3$ mol, $N_B = 2$ mol, a total energy of 80 J and a total volume of $13\times 10^{-6}$ m$^3$. Now the wall both conducts heat and moves freely. Find the equilibrium energies and volumes.

:::{admonition} **Solution**
:class: dropdown solution

Equilibrium needs $T_A = T_B$ and $p_A = p_B$, so equal $1/T$ and equal $p/T$. With $S = (NVE)^{1/3}$,

$$
\frac{1}{T} = \frac{1}{3}\left(\frac{NV}{E^2}\right)^{1/3}, \qquad \frac{p}{T} = \frac{1}{3}\left(\frac{NE}{V^2}\right)^{1/3}
$$

Both depend only on $e = E/N$ and $v = V/N$: $1/T = \tfrac{1}{3}(v/e^2)^{1/3}$ and $p/T = \tfrac{1}{3}(e/v^2)^{1/3}$. Equal values of both force equal $e$ and $v$ in A and B. The energy and volume are therefore shared in proportion to the amounts: $E_A = 80 \times 3/5 = 48$ J, $E_B = 32$ J, $V_A = 7.8\times 10^{-6}$ m$^3$, $V_B = 5.2\times 10^{-6}$ m$^3$. Two parts of the same substance at equal $T$ and $p$ have the same energy and volume per mole, which is what extensivity means.
:::

#### Problem 2: Free energy of an isothermal compression

One mole of an ideal gas at 300 K is compressed slowly and isothermally from 5 atm to 25 atm. (a) Find $\Delta G$ from the chemical potential of the Example. (b) Find $\Delta F$ from $dF = -p\,dV$ at constant $T$. (c) Explain why they are equal here, and find $W$ and $Q$.

:::{admonition} **Solution**
:class: dropdown solution

(a) $G = \mu N$, so $\Delta G = RT\ln(p_2/p_1) = 8.314 \times 300 \times \ln 5 = 4.01$ kJ.

(b) $\Delta F = -\int p\,dV = -RT\ln(V_2/V_1) = RT\ln(p_2/p_1) = 4.01$ kJ, since $V \propto 1/p$ at fixed $T$.

(c) $\Delta G - \Delta F = \Delta(pV) = \Delta(RT) = 0$ for an ideal gas at constant temperature. The slow compression is reversible, so $W = \Delta F = 4.01$ kJ of work is done on the gas; its energy does not change, so $Q = -4.01$ kJ flows out to the bath.
:::

#### Problem 3: A negative heat capacity

Gravitating systems such as stars have $C < 0$: they get hotter when they lose energy. (a) Show that a negative heat capacity means $S(E)$ is convex. (b) Two identical bodies with $C < 0$ are put in thermal contact, A slightly hotter than B. Follow the heat flow and show that the temperature difference grows instead of shrinking. (c) What does this say about equilibrium between them?

:::{admonition} **Solution**
:class: dropdown solution

(a) $\partial^2S/\partial E^2 = -1/(T^2C)$, which is positive when $C < 0$: $S$ curves upward, so it is convex.

(b) Heat $\delta Q > 0$ flows from the hotter A to B, which raises the total entropy by $\delta Q(1/T_B - 1/T_A) > 0$. Then $dT_A = -\delta Q/C > 0$ and $dT_B = +\delta Q/C < 0$: A, having lost energy, gets hotter, and B gets colder. The temperature difference grows, so the flow continues and accelerates.

(c) Equal temperatures are an equilibrium (a stationary point of $S$), but an unstable one: it is a minimum of the total entropy along the energy exchange, not a maximum. This is why thermodynamic stability requires $C > 0$, and why a system of short-ranged, extensive matter, whose $S$ is concave, never has a negative heat capacity.
:::

#### Problem 4: Pulling a chain fast and slow

A chain molecule held in an optical trap at 298 K has the equilibrium force-extension curve $f_{eq}(l) = kl$, with $k = 0.1$ pN/nm. It is stretched from $l_1 = 5$ nm to $l_2 = 20$ nm. (a) Find $\Delta F$. (b) Find the work done by a sudden pull at the constant final force $f_{eq}(l_2)$. (c) How much work is dissipated, in units of $k_BT$, and how much entropy is produced?

:::{admonition} **Solution**
:class: dropdown solution

(a) At constant $T$, $dF = f\,dl$ along the reversible path, so $\Delta F = \int_{l_1}^{l_2}kl\,dl = \tfrac{1}{2}k(l_2^2 - l_1^2) = \tfrac{1}{2}(0.1)(400 - 25) = 18.75$ pN nm.

(b) $W = f_{eq}(l_2)\,(l_2 - l_1) = 2\ \text{pN} \times 15\ \text{nm} = 30$ pN nm.

(c) $W - \Delta F = 11.25$ pN nm. With $k_BT = 4.11$ pN nm at 298 K this is 2.7 $k_BT$. It goes into the bath as heat, and the entropy produced is $(W - \Delta F)/T = 11.25\times 10^{-21}\ \text{J}/298\ \text{K} = 3.8\times 10^{-23}$ J/K, or 2.7 $k_B$.
:::

#### Problem 5: The free energy of an ideal gas

Start from the fundamental equation of Lecture 2.1, $S = Nk_B\left[\tfrac{3}{2}\ln(E/N) + \ln(V/N) + s_0\right]$. (a) Find $T$ and write $E$ in terms of $T$. (b) Find $F(T, V, N)$ by Legendre transform. (c) Derive $p$ and $\mu$ from $F$, and check the ideal gas law and the result of the chemical potential Example.

:::{admonition} **Solution**
:class: dropdown solution

(a) $1/T = \partial S/\partial E = 3Nk_B/(2E)$, so $E = \tfrac{3}{2}Nk_BT$.

(b) Substitute $E/N = \tfrac{3}{2}k_BT$ into $S$ and form $F = E - TS$:

$$
F(T, V, N) = \tfrac{3}{2}Nk_BT - Nk_BT\left[\tfrac{3}{2}\ln\left(\tfrac{3}{2}k_BT\right) + \ln\frac{V}{N} + s_0\right]
$$

(c) $p = -(\partial F/\partial V)_{T,N} = Nk_BT/V$: the ideal gas law. For $\mu = (\partial F/\partial N)_{T,V}$, differentiate the prefactor $N$ and the $-\ln N$ inside the bracket:

$$
\begin{aligned}
\mu &= \tfrac{3}{2}k_BT - k_BT\left[\tfrac{3}{2}\ln\left(\tfrac{3}{2}k_BT\right) + \ln\frac{V}{N} + s_0\right] + k_BT \\
&= -k_BT\left[\tfrac{3}{2}\ln\left(\tfrac{3}{2}k_BT\right) + \ln\frac{V}{N} + s_0 - \tfrac{5}{2}\right]
\end{aligned}
$$

At fixed $T$ the only variable term is $-k_BT\ln(V/N) = k_BT\ln(p/k_BT)$, so $\mu = \mu^\circ(T) + k_BT\ln(p/p^\circ)$, as the Gibbs–Duhem relation gave.
:::

#### Problem 6: The thermodynamics of a rubber band

A rubber band of length $L$ is held at temperature $T$ by a force $f$, so that $dF = -S\,dT + f\,dL$. In an ideal rubber the energy depends on temperature only, $E = E(T)$, like an ideal gas. (a) Show that $f = -T(\partial S/\partial L)_T$: the tension is entirely entropic. (b) Explain in terms of the chain molecules why stretching lowers the entropy. (c) Use $dE = T\,dS + f\,dL$ to predict what happens to the temperature of a rubber band stretched quickly (adiabatically). Try it by touching a stretched band to your lip. (d) Why does a rubber band under a hanging weight contract when heated, unlike most materials?

#### Problem 7: How many protons per ATP?

ATP synthase in mitochondria makes ATP from ADP and phosphate, driven by protons flowing back into the matrix across the inner membrane. The membrane potential is about 150 mV (matrix negative) and the matrix pH is about 0.75 units higher than outside, at 37 °C. (a) Use $\Delta\mu_{H^+} = F\Delta\psi + RT\ln(c_{out}/c_{in})$, with $F$ the Faraday constant here, to estimate the free energy released per mole of protons flowing in. (b) Synthesizing ATP in the matrix requires about $+50$ kJ/mol. What is the minimum number of protons per ATP allowed by the Gibbs free energy principle? (c) The measured number is between 3 and 4. What happens to the difference?

#### Problem 8: Project: the Legendre transform of a curve with a dip

The numerical transform $g(p) = \max_x[px - f(x)]$ works for any $f$, convex or not.

1. Take $f(x) = x^4 - 2x^2 + 0.3x$, which has two minima. Compute $g(p)$ on a grid, then transform $g$ back to $f^{**}(x) = \max_p[xp - g(p)]$. Plot $f$ and $f^{**}$ together.
2. Show that $f^{**}$ is the **convex envelope** of $f$: it equals $f$ where $f$ is convex and replaces the dip by a straight segment. Find the two points where that segment touches $f$, and check that $f$ has the same slope at both.
3. Now read $x$ as an energy and $f$ as minus an entropy, or $x$ as a volume and $f$ as a free energy. Explain why the straight segment describes two coexisting phases, and why the slope along it (a temperature or a pressure) stays constant while $x$ changes, as in the ice water of Lecture 2.1.
4. Use `legendre_tangent.mjs` as inspiration: draw the tangent lines of $f$ and show which ones never touch $f^{**}$.

:::{seealso}
- Lecture 3.1 derives the Helmholtz free energy from the canonical partition function, $F = -k_BT\ln Z$, and Appendix C1 recovers the photon gas.
- Lecture 6.6 sharpens the reversible work theorem into the Jarzynski equality, $\langle e^{-W/k_BT}\rangle = e^{-\Delta F/k_BT}$, and uses the same trap widget.
:::
