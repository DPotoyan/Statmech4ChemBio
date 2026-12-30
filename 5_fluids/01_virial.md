---
kernelspec:
  name: python3
  display_name: Python 3
---

# Interacting Gases: Virial Expansion and van der Waals

[Slides for this lecture](https://dpotoyan.github.io/Statmech4ChemBio/slides/5_fluids/01_virial.html)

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

- The momenta of a classical fluid integrate out to the ideal gas. All of the interaction sits in the **configurational integral** $Q_N$, which cannot be computed exactly.
- At low density the pressure is a power series in the density, the **virial expansion**. Its first coefficient, $B_2(T)$, is an integral over the pair potential and carries the effect of pairs of molecules.
- **$B_2$ is positive when repulsion wins and negative when attraction wins.** It changes sign at the **Boyle temperature**. The measured $B_2(T)$ of simple gases fall on one curve when scaled by the size and the well depth of the molecule.
- The same expansion holds for the **osmotic pressure** of a solution, with the potential of mean force in place of the pair potential. A negative $B_2$ announces aggregation, crystallization or phase separation.
- A hard core with a weak attraction has $B_2 = b - a/k_BT$. One more step turns this into the **van der Waals equation**, a mean-field theory with a liquid-gas transition and a critical point.
- Van der Waals gets the shape of the phase diagram right and the numbers wrong: $p_c/n_ck_BT_c = 3/8$ against 0.29 measured, and an exponent $\tfrac12$ against $\tfrac13$. The series itself stops being useful well below liquid densities.

:::

### Where the ideal gas ends

Modules 3 and 4 treated two kinds of systems: molecules that do not interact at all, and spins that interact on a lattice. A fluid is neither. Its molecules interact, and they sit anywhere. This module starts from the dilute end, where the ideal gas of [Lecture 3.3](../3_ensembles/gases.md) is almost right, and asks for the first correction.

```{code-cell} python
:tags: [hide-input]
# fig: vg_potential
R = 8.314                                        # J/(mol K)
eps_Ar, sig_Ar = 119.8, 3.405                    # Lennard-Jones parameters of argon: well depth (K), diameter (angstrom)
u_lj = lambda x: 4 * (x**-12 - x**-6)            # u/epsilon against x = r/sigma
B2_Ar = {273: -21.7, 373: -4.2, 600: 11.9}       # measured second virial coefficient of argon, cm^3/mol

fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"wspace": 0.3})

r = np.linspace(3.1, 9, 500)
ax.axhline(0, color=GRAY, lw=1)
ax.plot(r, eps_Ar * u_lj(r / sig_Ar), color=TEAL)
r_min = 2**(1 / 6) * sig_Ar
ax.annotate("", xy=(r_min, -eps_Ar), xytext=(r_min, 0), arrowprops=dict(arrowstyle="<->", color=CARDINAL, lw=1.4))
ax.text(r_min + 0.15, -62, r"$\varepsilon/k_B = 120$ K", color=CARDINAL, va="center")
ax.plot([sig_Ar], [0], "o", color=ORANGE, zorder=5)
ax.text(sig_Ar + 0.12, 14, r"$\sigma = 3.4$ Å", color=ORANGE)
ax.text(3.75, 130, "repulsion", color=TEAL)
ax.text(6.2, -42, "attraction", color=TEAL)
ax.set(xlabel="distance $r$ (Å)", ylabel="$u(r)/k_B$ (K)", xlim=(3, 9), ylim=(-150, 200))

p = np.linspace(0, 50, 50)                       # bar
bx.axhline(1, color=GRAY, lw=1, ls="--")
bx.text(59.5, 1.0012, "ideal gas", color="black", fontsize=11, ha="right")
for T, c in zip((600, 373, 273), (ORANGE, PURPLE, TEAL)):
    z = 1 + B2_Ar[T] * 1e-6 * p * 1e5 / (R * T)
    bx.plot(p, z, color=c)
    bx.text(51, z[-1], f"{T} K", color=c, va="center")
bx.set(xlabel="pressure (bar)", ylabel="$p/nk_BT$", xlim=(0, 60), ylim=(0.945, 1.02))
plt.show()
```

Fig. Left: the pair potential of two argon atoms, in the Lennard-Jones form. It crosses zero at the diameter $\sigma$ (orange) and has a well of depth $\varepsilon$ (red). Right: the pressure of argon divided by the ideal gas value, at three temperatures, drawn with the measured initial slopes.

- **Cold argon is easier to compress than an ideal gas, hot argon is harder.** At 273 K the pressure at 50 bar is 5% below the ideal value. At 600 K it is 1% above.
- **Somewhere near 400 K the two effects cancel**, and the gas looks ideal although its atoms interact.
- **The potential has two parts**: a steep repulsion when the electron clouds overlap, and a weak attraction, falling as $r^{-6}$, from fluctuating dipoles.

Three questions for this lecture:

- **How does the pair potential fix the slope** of the right panel, and why does the slope change sign?
- **Why do different gases behave alike** once their size and well depth are scaled out?
- **How far can the expansion be pushed?** Does it reach the liquid, and the transition between gas and liquid?

### The configurational integral

A classical fluid of $N$ identical molecules has kinetic energy that depends on the momenta and potential energy that depends on the positions:

$$
H = \sum_{i=1}^{N}\frac{\mathbf{p}_i^2}{2m} + U(\mathbf{r}_1, \dots, \mathbf{r}_N)
$$

The Boltzmann factor is a product of the two parts, so the partition function is too. The integral over the momenta is the one done for the ideal gas in [Lecture 3.3](../3_ensembles/gases.md): each of the $3N$ Gaussian integrals gives a factor $1/\lambda$.

:::{important} **Configurational integral**

$$
Z_N = \frac{Q_N}{N!\,\lambda^{3N}}, \qquad Q_N = \int e^{-\beta U(\mathbf{r}_1, \dots, \mathbf{r}_N)}\,d^3r_1\cdots d^3r_N
$$

- $Z_N$: the canonical partition function. $\lambda = h/\sqrt{2\pi mk_BT}$: the thermal wavelength. $\beta = 1/k_BT$.
- $Q_N$: the **configurational integral**. For an ideal gas $U = 0$ and $Q_N = V^N$.
- The pressure is $p = k_BT\,\partial\ln Q_N/\partial V$. Momenta contribute nothing to it beyond the ideal gas.
- The velocities of an interacting fluid still follow the Maxwell-Boltzmann distribution, whatever $U$ is.
:::

The integral runs over $3N$ coupled coordinates and has no closed form for any realistic $U$. Throughout this module the potential energy is a sum over pairs,

$$
U = \sum_{i<j}u(r_{ij}), \qquad u_{\rm LJ}(r) = 4\varepsilon\Big[\Big(\frac{\sigma}{r}\Big)^{12} - \Big(\frac{\sigma}{r}\Big)^{6}\Big]
$$

with the **Lennard-Jones potential** as the standard example. This is a model. Real molecules also have three-body forces, a few percent of the energy in liquid argon, and molecules that are not spheres need angles.

There are three ways forward, and the module takes them in turn. This lecture expands around the ideal gas. [Lecture 5.2](02_liquids.md) describes the dense liquid by its structure. The later lectures sample $e^{-\beta U}$ by simulation.

### The Mayer function and the virial expansion

The Boltzmann factor of a pair, $e^{-\beta u(r)}$, equals 1 when the two molecules are far apart. Mayer's idea was to subtract that 1.

$$
f(r) = e^{-\beta u(r)} - 1
$$

The **Mayer function** is zero wherever two molecules do not feel each other. It is $-1$ inside the repulsive core, where the pair cannot be, and positive in the well, where the pair is more likely than chance. In a dilute gas the molecules are almost always far apart, $f$ is almost always zero, and an expansion in powers of $f$ is an expansion in powers of the density.

:::{important} **Virial expansion**

$$
\frac{p}{k_BT} = n + B_2(T)\,n^2 + B_3(T)\,n^3 + \cdots
$$

$$
B_2(T) = -\frac12\int f(r)\,d^3r = -2\pi\int_0^\infty\big[e^{-\beta u(r)} - 1\big]r^2\,dr
$$

- $n = N/V$: the number density. The first term is the ideal gas.
- $B_2$: the **second virial coefficient**, a volume. It is the effect of pairs. $B_3$ is the effect of triplets, and so on.
- $B_2 > 0$: the repulsive core wins and the pressure is above the ideal value. $B_2 < 0$: the well wins.
- The expansion is useful when $|B_2|n \ll 1$, when the volume $B_2$ holds much less than one molecule.
:::

:::{tip} **Going further: $B_2$ from the grand partition function**
:class: dropdown

The cleanest derivation works with an open volume, as in [Lecture 3.4](../3_ensembles/npt.md), because there $pV = k_BT\ln\Xi$ and the number of molecules is free.

**Write the grand partition function as a series in the activity.** With $\zeta = e^{\beta\mu}/\lambda^3$, which has the units of a density,

$$
\Xi = \sum_{N=0}^{\infty}e^{\beta\mu N}Z_N = 1 + \zeta Q_1 + \frac{\zeta^2}{2}Q_2 + \cdots
$$

Here $Q_1 = V$, and $Q_2$ is the integral of $e^{-\beta u(r_{12})}$ over the positions of two molecules.

**Take the logarithm**, with $\ln(1 + x) = x - x^2/2 + \cdots$:

$$
\frac{pV}{k_BT} = \ln\Xi = \zeta V + \frac{\zeta^2}{2}\big(Q_2 - V^2\big) + \cdots
$$

**Recognize the Mayer function.** $Q_2 - V^2$ is the integral of $e^{-\beta u} - 1$ over both positions. The integrand depends on the separation only, so one integral gives $V$:

$$
Q_2 - V^2 = V\int f(r)\,d^3r = -2B_2V \qquad\Longrightarrow\qquad \frac{p}{k_BT} = \zeta - B_2\zeta^2
$$

**Trade the activity for the density.** The mean number is $\langle N\rangle = \zeta\,\partial\ln\Xi/\partial\zeta$, so

$$
n = \zeta - 2B_2\zeta^2 \qquad\Longrightarrow\qquad \zeta = n + 2B_2n^2 + \cdots
$$

**Substitute.** To second order in $n$,

$$
\frac{p}{k_BT} = n + 2B_2n^2 - B_2n^2 = n + B_2n^2
$$

For the ideal gas $\zeta = n$, which is $\mu = k_BT\ln(n\lambda^3)$. The interaction shifts the activity, and with it the chemical potential, by $2k_BTB_2n$ (Problem 4).
:::

:::{tip} **Going further: the cluster expansion is a cumulant expansion**
:class: dropdown

The same result follows at fixed $N$, and the route shows what kind of series this is.

**Write $Q_N$ as an average over an ideal gas.** Let $\langle\cdot\rangle_0$ be the average over $N$ positions thrown at random into $V$. Then

$$
\frac{Q_N}{V^N} = \big\langle e^{-\beta U}\big\rangle_0 = \Big\langle\prod_{i<j}\big(1 + f_{ij}\big)\Big\rangle_0
$$

The excess free energy is $F_{\rm ex} = -k_BT\ln\langle e^{-\beta U}\rangle_0$: the logarithm of the average of an exponential, a cumulant generating function ([Appendix A6](../appendix_a/a6_large_deviations.md)).

**Treat the pairs as independent.** One pair has $\langle f_{12}\rangle_0 = (1/V)\int f\,d^3r = -2B_2/V$. There are $N(N-1)/2 \approx N^2/2$ pairs, so

$$
\frac{Q_N}{V^N} \approx \Big(1 - \frac{2B_2}{V}\Big)^{N^2/2} \approx \exp\Big(-\frac{N^2B_2}{V}\Big)
$$

**Read off the free energy and the pressure.**

$$
F = F_{\rm ideal} + Nk_BT\,B_2n, \qquad p = -\frac{\partial F}{\partial V} = nk_BT + k_BT\,B_2n^2
$$

**What was left out.** Two pairs that share a molecule, $f_{12}f_{23}$, are still independent: the average factorizes. Three pairs that close a triangle are not, and they give the next coefficient:

$$
B_3 = -\frac13\int\!\!\int f(r_{12})\,f(r_{13})\,f(r_{23})\,d^3r_2\,d^3r_3
$$

The logarithm keeps only **connected clusters**, in the same way that cumulants keep only what does not factorize. That is why $\ln Q_N$ is extensive, order by order.
:::

:::{note} **Example: how non-ideal is argon?**

At 300 K the second virial coefficient of argon is $-15.5$ cm$^3$/mol. By how much does the pressure differ from the ideal gas at 1 bar and at 100 bar?

**Solution.** Per molecule, $B_2 = -15.5\times10^{-6}/6.022\times10^{23} = -2.57\times10^{-29}$ m$^3$. The ideal gas density at 1 bar is

$$
n = \frac{p}{k_BT} = \frac{10^5}{1.381\times10^{-23}\times300} = 2.41\times10^{25}\ \mathrm{m^{-3}}
$$

The relative correction is $B_2n$:

$$
B_2n = -6.2\times10^{-4}\ \text{at 1 bar}, \qquad B_2n \approx -0.06\ \text{at 100 bar}
$$

At 1 bar argon is ideal to better than a part in a thousand. In a gas cylinder at 100 bar it is 6% off, and the next term, $B_3n^2$, is a few times smaller and of the other sign.
:::

### Three model potentials

$B_2$ needs one integral. Three potentials show everything it can do.

**Hard spheres** of diameter $\sigma$ have $f = -1$ for $r < \sigma$ and zero outside:

$$
B_2 = 2\pi\int_0^\sigma r^2\,dr = \frac{2\pi\sigma^3}{3} \equiv b
$$

The centers of two spheres cannot come closer than $\sigma$, so each pair excludes a sphere of radius $\sigma$, eight times the volume of a molecule. Shared between the two, that is $b$: four times the volume of a molecule. Nothing depends on temperature, because a hard core has no energy scale.

**A hard core with a square well** of depth $\varepsilon$ between $\sigma$ and $\alpha\sigma$ adds a shell where $f = e^{\beta\varepsilon} - 1 > 0$.

:::{important} **Hard core with an attractive well**

$$
B_2(T) = b\,\Big[1 - (\alpha^3 - 1)\big(e^{\varepsilon/k_BT} - 1\big)\Big], \qquad b = \frac{2\pi\sigma^3}{3}
$$

- $b$: the excluded volume per molecule. $\varepsilon$: the depth of the well. $\alpha\sigma$: its outer edge.
- High temperature: the well is not felt and $B_2 \to b$.
- Low temperature: $B_2$ is large and negative, growing as $e^{\varepsilon/k_BT}$. Pairs spend their time bound.
- $B_2 = 0$ at the **Boyle temperature**, $k_BT_B = \varepsilon/\ln[\alpha^3/(\alpha^3 - 1)]$.
:::

**The Lennard-Jones potential** has no closed form for $B_2$, but it has only two parameters. Measuring $r$ in units of $\sigma$ and $T$ in units of $\varepsilon/k_B$ leaves an integral with no parameters at all:

$$
\frac{B_2}{b} = B^*(T^*), \qquad T^* = \frac{k_BT}{\varepsilon}
$$

```{code-cell} python
:tags: [hide-input]
# fig: vg_b2
from scipy.integrate import quad
from scipy.optimize import brentq

mayer = lambda x, T: np.exp(-u_lj(x) / T) - 1    # Mayer function of Lennard-Jones, x = r/sigma, T = k_B T/epsilon

def b2_lj(T):
    """B_2 of the Lennard-Jones potential in units of b = 2 pi sigma^3 / 3."""
    g = lambda x: -3 * mayer(x, T) * x * x
    return quad(g, 0, 1)[0] + quad(g, 1, np.inf)[0]

T_boyle = brentq(b2_lj, 2, 5)
T_boyle_sw = 1 / np.log(1.5**3 / (1.5**3 - 1))

fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"wspace": 0.3})

x = np.linspace(0.75, 3, 500)
ax.axhline(0, color=GRAY, lw=1)
for T, c in zip((1.0, 3.42, 8.0), (TEAL, PURPLE, ORANGE)):
    ax.plot(x, mayer(x, T), color=c, label=f"$T^* = {T:g}$")
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, columnspacing=1.2)
ax.text(1.07, -0.8, "core", color="black")
ax.text(2.0, 0.22, "well", color="black")
ax.set(xlabel=r"$r/\sigma$", ylabel="Mayer function $f(r)$", xlim=(0.75, 3), ylim=(-1.1, 1.9))

T = np.linspace(0.75, 8, 200)
bx.axhline(0, color=GRAY, lw=1)
bx.plot(T, np.ones_like(T), color=GRAY, lw=1.6)
bx.plot(T, [b2_lj(t) for t in T], color=TEAL)
bx.plot(T, 1 - (8 / 3) / T, color=CARDINAL, ls="--", lw=1.8)
bx.plot([T_boyle], [0], "o", color="black", zorder=5)
bx.text(4.6, 1.15, "hard spheres", color="black")
bx.text(4.9, -0.75, "Lennard-Jones", color=TEAL)
bx.text(3.55, -0.42, "Boyle", color="black", ha="left", va="center", fontsize=11)
bx.text(0.62, 0.42, r"$1 - a/bk_BT$", color=CARDINAL)
bx.annotate("", xy=(2.08, -0.27), xytext=(1.8, 0.3), arrowprops=dict(arrowstyle="-", color=CARDINAL, lw=1))
bx.set(xlabel=r"$T^* = k_BT/\varepsilon$", ylabel="$B_2/b$", xlim=(0.5, 8), ylim=(-5, 1.6))
plt.show()

print(f"Boyle temperature T*: Lennard-Jones {T_boyle:.3f}, square well (alpha = 1.5) {T_boyle_sw:.3f}")
print(f"B_2/b of Lennard-Jones at T* = 1, 2, 5: {b2_lj(1):.2f}, {b2_lj(2):.2f}, {b2_lj(5):.2f}")
```

Fig. Left: the Mayer function of the Lennard-Jones potential at three temperatures. Right: the second virial coefficient in units of $b$ for hard spheres (gray) and Lennard-Jones (teal). The black point marks the Boyle temperature. The dashed red line is the high-temperature form $B_2 = b - a/k_BT$ for Lennard-Jones, taken up below.

- **The core is the same at every temperature, the well is not.** Cooling makes the positive lobe of $f$ grow as $e^{\varepsilon/k_BT}$ while the negative lobe stays at $-1$.
- **$B_2$ is the difference of two areas**, each weighted by $r^2$. They cancel at $T^* = 3.42$ for Lennard-Jones.
- **Lennard-Jones stays below $b$** even when hot. Its core is steep but not hard, and fast molecules get closer than $\sigma$.

Try it. Pick a potential and move the temperature. The left panel is the integrand of $B_2$, and the right panel is $B_2(T)$.

```{anywidget} ../widgets/virial_b2.mjs
{"potential": "lj", "T": 1.5}
```

- **Find the Boyle temperature** by making the two shaded areas equal.
- **Widen the square well** at fixed temperature. The well area grows as $\alpha^3 - 1$, and $T_B$ moves up.
- **Compare with the dashed line**, the van der Waals form. Where does it fail, and in which direction?

:::{note} **Example: the Boyle temperature of argon**

The Lennard-Jones parameters of argon are $\varepsilon/k_B = 119.8$ K and $\sigma = 3.405$ Å. Estimate the Boyle temperature, and $B_2$ at 273 K.

**Solution.** The Boyle temperature is $T^* = 3.418$ for every Lennard-Jones fluid:

$$
T_B = 3.418\times119.8\ \mathrm{K} = 409\ \mathrm{K}
$$

The unit of $B_2$ is $b$, per mole $b = (2\pi/3)N_A\sigma^3 = 49.8$ cm$^3$/mol. At 273 K, $T^* = 2.28$, where the integral gives $B^* = -0.432$:

$$
B_2 = -0.432\times49.8 = -21.5\ \mathrm{cm^3/mol}
$$

The measured values are about 410 K and $-21.7$ cm$^3$/mol. Two numbers taken from the potential predict the whole curve.
:::

### Corresponding states

The scaling $B_2 = b\,B^*(k_BT/\varepsilon)$ is a prediction about different gases: plotted in their own units, they should fall on one curve.

```{code-cell} python
:tags: [hide-input]
# fig: vg_states
NA = 6.02214e23
# name: (epsilon/k_B in K, sigma in angstrom, {T in K: measured B_2 in cm^3/mol})
gases = {
    "Ar":     (119.8, 3.405, {100: -187.0, 273: -21.7, 373: -4.2, 600: 11.9}),
    "Kr":     (171.0, 3.60,  {273: -62.9, 373: -28.7, 600: 1.7}),
    "Xe":     (221.0, 4.10,  {273: -153.7, 373: -81.7, 600: -19.6}),
    "N$_2$":  (95.05, 3.698, {100: -160.0, 273: -10.5, 373: 6.2, 600: 21.7}),
    "CH$_4$": (148.2, 3.817, {273: -53.6, 373: -21.2, 600: 8.1}),
}
marks = dict(zip(gases, [("o", TEAL), ("s", CARDINAL), ("D", ORANGE), ("^", PURPLE), ("v", "black")]))

fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"wspace": 0.3})
ax.axhline(0, color=GRAY, lw=1)
bx.axhline(0, color=GRAY, lw=1)
Ts = np.linspace(0.75, 7, 150)
bx.plot(Ts, [b2_lj(t) for t in Ts], color=GRAY, lw=2)
for name, (eps, sig, data) in gases.items():
    m, c = marks[name]
    T, B = np.array(list(data)), np.array(list(data.values()))
    b_molar = 2 * np.pi / 3 * NA * (sig * 1e-8)**3            # cm^3/mol
    ax.plot(T, B, m, color=c, ms=7, label=name)
    bx.plot(T / eps, B / b_molar, m, color=c, ms=7)
ax.set(xlabel="temperature (K)", ylabel=r"$B_2$ (cm$^3$/mol)", xlim=(50, 650))
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=5, columnspacing=1.0, handletextpad=0.1)
bx.text(3.3, -1.9, "Lennard-Jones", color="black")
bx.annotate("", xy=(2.05, -0.62), xytext=(3.25, -1.7), arrowprops=dict(arrowstyle="-", color=GRAY, lw=1))
bx.set(xlabel=r"$k_BT/\varepsilon$", ylabel=r"$B_2/b$", xlim=(0.5, 7), ylim=(-4.2, 0.9))
plt.show()
```

Fig. Left: measured second virial coefficients of five gases. Right: the same points with the temperature divided by the well depth $\varepsilon/k_B$ of each gas and $B_2$ divided by its $b = 2\pi\sigma^3/3$. The gray line is the Lennard-Jones integral.

- **Seventeen measurements, five gases, one curve.** Each gas brings two numbers, a size and an energy, and nothing else matters.
- **This is the microscopic origin of the law of corresponding states**: potentials of the same shape give the same thermodynamics in reduced units.
- **The coldest points fall below the curve.** There the result is most sensitive to the shape of the well, and the Lennard-Jones form is only approximately right. Nitrogen and methane are not spheres either.

### Solutions: the osmotic second virial coefficient

Nothing in the derivation used the fact that the space between the molecules is empty. For solute molecules in a solvent, McMillan and Mayer showed that the osmotic pressure has the same expansion, with one change: the pair potential is replaced by the **potential of mean force** $w(r)$, the free energy of bringing two solute molecules to a distance $r$ with the solvent averaged out. [Lecture 5.2](02_liquids.md) defines it.

:::{important} **Osmotic virial expansion**

$$
\frac{\Pi}{k_BT} = c + B_2\,c^2 + \cdots, \qquad B_2 = -2\pi\int_0^\infty\big[e^{-w(r)/k_BT} - 1\big]r^2\,dr
$$

- $\Pi$: the osmotic pressure. $c$: the number density of solute. The first term is van 't Hoff's law.
- $w(r)$: the potential of mean force between two solute molecules in the solvent.
- $B_2 > 0$: a **good solvent**. The solute molecules avoid each other and the solution is stable.
- $B_2 < 0$: net attraction. The solution is heading for aggregation, crystals or a dense liquid phase.
:::

This is the route by which pair interactions of proteins, polymers and colloids are measured, from osmometry or from the concentration dependence of scattered light. It also connects to [Lecture 4.5](../4_ising/04_polymers.md): expanding the Flory-Huggins osmotic pressure in powers of $\phi$ gives $B_2 = v_0(\tfrac12 - \chi)$ per pair of segments. The theta point of a polymer, $\chi = \tfrac12$, is the Boyle temperature of its segments.

:::{note} **Example: when does a protein crystallize?**

Lysozyme is roughly a sphere of diameter 3.4 nm with a molar mass of 14.3 kg/mol. Protein chemists quote $B_{22} = B_2N_A/M^2$, and proteins tend to crystallize when $B_{22}$ lies between $-1\times10^{-4}$ and $-8\times10^{-4}$ mol mL/g$^2$. What does excluded volume alone give?

**Solution.** For hard spheres $B_2 = b$:

$$
b = \frac{2\pi}{3}(3.4\ \mathrm{nm})^3 = 82\ \mathrm{nm^3} = 8.2\times10^{-20}\ \mathrm{cm^3}
$$

$$
B_{22} = \frac{8.2\times10^{-20}\times6.022\times10^{23}}{(14300)^2} = +2.4\times10^{-4}\ \mathrm{mol\,mL/g^2}
$$

Excluded volume alone puts the protein on the wrong side of zero. Crystals need a net attraction, a few times larger than the repulsion, and no more: beyond the window the protein precipitates as an amorphous solid. Salt, pH and precipitants are the knobs that tune $w(r)$ into the window.
:::

:::{tip} **Going further: why the solvent can be forgotten**
:class: dropdown

Consider a solution in contact, through a membrane that passes only solvent, with a reservoir of pure solvent. The solvent is then at fixed chemical potential, and it can be summed over first, for every fixed arrangement of the solute molecules. What remains is a partition function of the solute alone,

$$
\Xi = \sum_{N}\frac{\zeta^N}{N!}\int e^{-\beta W(\mathbf{r}_1, \dots, \mathbf{r}_N)}\,d^3r_1\cdots d^3r_N
$$

where $W$ is the free energy of the solvent around the solute molecules held at $\mathbf{r}_1, \dots, \mathbf{r}_N$. For two solute molecules $W$ is the potential of mean force $w(r)$. The extra pressure that the solute side needs for equilibrium is the osmotic pressure, $\Pi V = k_BT\ln\Xi$ up to the solvent's own contribution, and the expansion of this lecture goes through line by line.

Two warnings. $w(r)$ depends on temperature, on salt and on everything else that was averaged out, so $B_2$ is a property of the solution, not of the solute. And $W$ is not a sum of pair terms even if all the bare potentials are, which matters from $B_3$ on.
:::

### From $B_2$ to the van der Waals equation

Take a potential with a hard core of diameter $\sigma$ and a weak attraction outside it. Split the integral for $B_2$ at $\sigma$. Inside, $f = -1$ and the integral gives $b$. Outside, at temperatures well above the well depth, $e^{-\beta u} - 1 \approx -\beta u$:

$$
B_2 \approx b + \frac{2\pi}{k_BT}\int_\sigma^\infty u(r)\,r^2\,dr = b - \frac{a}{k_BT}, \qquad a = -2\pi\int_\sigma^\infty u(r)\,r^2\,dr
$$

The constant $a$ is positive, because $u$ is negative outside the core. It is the dashed line of the figure above. The pressure to second order is

$$
p = nk_BT\,(1 + bn) - a\,n^2
$$

Van der Waals's equation follows from one more step, which is a guess and not a derivation: $1 + bn$ is the beginning of the series of $1/(1 - bn)$, and the closed form says that the molecules move in the volume that the others leave free.

:::{important} **Van der Waals equation**

$$
p = \frac{nk_BT}{1 - bn} - a\,n^2, \qquad b = \frac{2\pi\sigma^3}{3}, \qquad a = -2\pi\int_\sigma^\infty u(r)\,r^2\,dr
$$

- $b$: the excluded volume per molecule. The pressure of the repulsion diverges as the free volume $V - Nb$ vanishes.
- $a$: the strength of the attraction. Each molecule has the energy $-an$, proportional to the density around it.
- For Lennard-Jones, $a = (16\pi/9)\,\varepsilon\sigma^3$ and $a/b = (8/3)\,\varepsilon$.
- Its second virial coefficient is $b - a/k_BT$, with Boyle temperature $k_BT_B = a/b$.
:::

:::{tip} **Going further: van der Waals from a mean-field partition function**
:class: dropdown

The equation also follows from a partition function, by the same move as the molecular field of [Lecture 4.4](../4_ising/03_MF.md): every molecule sees the average of the others.

**Replace the repulsion by a free volume.** Each molecule may be anywhere except in the volume $Nb$ excluded by the others, so the $N$ position integrals give $(V - Nb)^N$.

**Replace the attraction by its average.** A molecule is surrounded by the density $n$, so its energy is $\tfrac12n\int_\sigma^\infty u\,d^3r = -an$. The half avoids counting each pair twice. The whole fluid has $U = -aN^2/V$, the same in every configuration.

**Assemble the partition function.**

$$
Z_N = \frac{(V - Nb)^N}{N!\,\lambda^{3N}}\,e^{\beta aN^2/V}
$$

**Take the logarithm**, with Stirling's formula:

$$
F = -Nk_BT\Big[\ln\frac{V - Nb}{N\lambda^3} + 1\Big] - \frac{aN^2}{V}
$$

**Differentiate.** The pressure is $p = -\partial F/\partial V$ and the energy is $E = \partial(\beta F)/\partial\beta$:

$$
p = \frac{Nk_BT}{V - Nb} - \frac{aN^2}{V^2}, \qquad E = \frac32Nk_BT - \frac{aN^2}{V}
$$

The heat capacity $C_V = \tfrac32Nk_B$ is that of an ideal gas. A mean-field fluid has no fluctuations of the potential energy, just as the mean-field magnet above $T_c$ has none.
:::

:::{note} **Example: van der Waals constants from the pair potential**

Compute $a$ and $b$ of argon from its Lennard-Jones parameters and compare with the tabulated values, $a = 1.355$ L$^2$ bar/mol$^2$ and $b = 0.0320$ L/mol.

**Solution.** Per mole, $b = 49.8$ cm$^3$/mol $= 0.0498$ L/mol, as before. With $\varepsilon = 119.8\,k_B = 1.654\times10^{-21}$ J:

$$
a = \frac{16\pi}{9}\,\varepsilon\sigma^3N_A^2 = 0.132\ \mathrm{J\,m^3/mol^2} = 1.32\ \mathrm{L^2\,bar/mol^2}
$$

The attraction comes out within 3%. The excluded volume is 50% too large. The reason is in how the tabulated constants are made: they are fitted to the critical point, at a density where the free volume is no longer $V - Nb$ with the low-density $b$.
:::

### The critical point and corresponding states

The two terms of the van der Waals pressure compete. The repulsion grows with temperature and the attraction does not, so at low temperature the attraction can make the pressure fall as the fluid is compressed. [Lecture 2.3](../2_thermo/03_Potentials.md) treated what happens then: the uniform fluid is unstable, it splits into liquid and gas, and the common tangent to the free energy, or Maxwell's equal areas on the isotherm, gives the two densities. Here the same theory is asked for numbers.

:::{important} **Critical point of the van der Waals fluid**

$$
n_c = \frac{1}{3b}, \qquad k_BT_c = \frac{8a}{27b}, \qquad p_c = \frac{a}{27b^2}, \qquad \frac{p_c}{n_ck_BT_c} = \frac38
$$

$$
p_r = \frac{8T_r}{3v_r - 1} - \frac{3}{v_r^2}
$$

- The critical point is where the loop of the isotherm first appears: $\partial p/\partial n = 0$ and $\partial^2p/\partial n^2 = 0$.
- $p_r = p/p_c$, $T_r = T/T_c$, $v_r = n_c/n$: the **reduced variables**. In them the equation has no parameters.
- The ratio $3/8 = 0.375$ is the same for every van der Waals fluid.
- $T_c = \tfrac{8}{27}T_B$: the critical temperature is a fixed fraction of the Boyle temperature.
:::

:::{tip} **Going further: finding the critical point**
:class: dropdown

**Differentiate the pressure twice.** With $p = nk_BT/(1 - bn) - an^2$,

$$
\frac{\partial p}{\partial n} = \frac{k_BT}{(1 - bn)^2} - 2an, \qquad \frac{\partial^2p}{\partial n^2} = \frac{2b\,k_BT}{(1 - bn)^3} - 2a
$$

**Set both to zero and divide.** The first gives $k_BT = 2an(1 - bn)^2$ and the second $k_BT = a(1 - bn)^3/b$. Their ratio is

$$
2bn = 1 - bn \qquad\Longrightarrow\qquad n_c = \frac{1}{3b}
$$

**Substitute back.** With $1 - bn_c = 2/3$:

$$
k_BT_c = \frac{a}{b}\Big(\frac23\Big)^3 = \frac{8a}{27b}
$$

$$
p_c = \frac{n_ck_BT_c}{2/3} - a\,n_c^2 = \frac{4a}{27b^2} - \frac{3a}{27b^2} = \frac{a}{27b^2}
$$

**Scale.** Writing $p = p_rp_c$, $T = T_rT_c$ and $n = n_c/v_r$ in the equation of state, $a$ and $b$ cancel and the reduced equation of the box is left.
:::

```{code-cell} python
:tags: [hide-input]
# fig: vg_isotherms
from scipy.optimize import fsolve

p_vdw = lambda v, T: 8 * T / (3 * v - 1) - 3 / v**2               # reduced pressure against reduced volume
f_vdw = lambda v, T: -(8 * T / 3) * np.log(3 * v - 1) - 3 / v     # free energy per molecule, up to a constant

def coexist(T, guess):
    """Liquid and gas volumes with equal pressure and equal chemical potential mu = f + p v."""
    mu = lambda v: f_vdw(v, T) + p_vdw(v, T) * v
    return fsolve(lambda x: [p_vdw(x[0], T) - p_vdw(x[1], T), mu(x[0]) - mu(x[1])], guess)

T_co = 1 - np.geomspace(4e-4, 0.4, 240)                           # march down from just below the critical point
v_l, v_g = [], []
guess = np.array([1 - 2 * np.sqrt(1 - T_co[0]), 1 + 2 * np.sqrt(1 - T_co[0])])
for i, T in enumerate(T_co):
    if i:                                                         # near T_c the two volumes open as sqrt(1 - T_r)
        guess = 1 + (guess - 1) * np.sqrt((1 - T) / (1 - T_co[i - 1]))
    guess = coexist(T, guess)
    v_l.append(guess[0]); v_g.append(guess[1])
T_co = np.r_[1.0, T_co]; v_l = np.r_[1.0, v_l]; v_g = np.r_[1.0, v_g]
p_co = p_vdw(v_g, T_co)
assert np.all(v_g[1:] - v_l[1:] > 0.03)                           # the two branches stayed apart

fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.9), gridspec_kw={"wspace": 0.3})

v = np.geomspace(0.42, 4.5, 600)
for T in (0.85, 0.9, 0.95, 1.0, 1.1, 1.2):
    if T < 1:
        vl, vg = coexist(T, [np.interp(T, T_co[::-1], v_l[::-1]), np.interp(T, T_co[::-1], v_g[::-1])])
        ax.plot(v, p_vdw(v, T), color=GRAY, lw=1)                                 # the loop of the uniform fluid
        ax.plot(v[v <= vl], p_vdw(v[v <= vl], T), color=TEAL)
        ax.plot(v[v >= vg], p_vdw(v[v >= vg], T), color=TEAL)
        ax.plot([vl, vg], [p_vdw(vl, T)] * 2, color=TEAL)
    else:
        ax.plot(v, p_vdw(v, T), color=TEAL)
    if T in (0.85, 1.0, 1.2):
        ax.text(4.65, p_vdw(4.5, T), f"$T_r = {T:g}$", color=TEAL, va="center", fontsize=11)
ax.plot(np.r_[v_l[::-1], v_g], np.r_[p_co[::-1], p_co], color=CARDINAL, lw=2)
v_s = np.geomspace(0.6, 2.6, 200)
T_s = (3 * v_s - 1)**2 / (4 * v_s**3)                                             # spinodal: dp/dv = 0
ax.plot(v_s, p_vdw(v_s, T_s), color=ORANGE, ls="--", lw=1.8)
ax.plot([1], [1], "o", color="black", zorder=5)
ax.text(3.0, 0.1, "binodal", color=CARDINAL)
ax.text(1.25, 0.2, "spinodal", color=ORANGE)
ax.set(xscale="log", xlabel="$v_r = n_c/n$", ylabel="$p_r = p/p_c$", xlim=(0.42, 8.5), ylim=(0, 1.6))
ax.set_xticks([0.5, 1, 2, 5]); ax.set_xticklabels(["0.5", "1", "2", "5"])

tau = 1 - np.linspace(0.6, 1, 300)
n_l = 1 + 0.75 * tau + 1.75 * tau**(1 / 3)                                       # Guggenheim's fit to measured densities
n_g = 1 + 0.75 * tau - 1.75 * tau**(1 / 3)
bx.plot(np.r_[n_g, n_l[::-1]], np.r_[1 - tau, (1 - tau)[::-1]], color=TEAL)
bx.plot(np.r_[1 / v_g[::-1], 1 / v_l], np.r_[T_co[::-1], T_co], color=CARDINAL)
bx.plot([1], [1], "o", color="black", zorder=5)
bx.text(1.3, 0.7, "van der\nWaals", color=CARDINAL, ha="center", va="center")
bx.text(2.78, 0.93, "measured", color=TEAL, ha="right")
bx.text(1.0, 1.03, "one phase", color="black", ha="center")
bx.set(xlabel="$n/n_c$", ylabel="$T_r = T/T_c$", xlim=(0, 2.8), ylim=(0.58, 1.08))
plt.show()

i = np.argmin(abs(T_co - 0.9))
print("coexisting densities n/n_c at T_r = 0.9      gas   liquid")
print(f"van der Waals (p_r = {p_co[i]:.3f})               {1 / v_g[i]:.3f}  {1 / v_l[i]:.3f}")
print(f"measured fluids                             {1 + 0.075 - 1.75 * 0.1**(1/3):.3f}  {1 + 0.075 + 1.75 * 0.1**(1/3):.3f}")
```

Fig. Left: isotherms of the van der Waals fluid in reduced variables, at $T_r = 0.85$, 0.9, 0.95, 1, 1.1 and 1.2. Below $T_r = 1$ the loop of the uniform fluid (thin gray) is replaced by a flat stretch at the coexistence pressure. The red curve is the binodal, the dashed orange curve the spinodal, the black point the critical point. Right: the coexisting densities against temperature for van der Waals (red) and for real fluids (teal), from Guggenheim's fit to the measured densities of Ne, Ar, Kr, Xe, N$_2$, O$_2$, CO and CH$_4$.

- **One equation gives gas, liquid, their coexistence and a critical point.** That was the achievement of 1873, and the picture is qualitatively right.
- **Real fluids do obey a law of corresponding states**: eight of them fall on the single teal curve. It is not the van der Waals curve.
- **The measured dome is flatter at the top.** The density difference vanishes as $(T_c - T)^{1/3}$, not as the mean-field $(T_c - T)^{1/2}$. This is the exponent $\beta \approx 0.326$ of the Ising universality class of [Lecture 4.4](../4_ising/03_MF.md).

:::{list-table}
:header-rows: 1
:widths: 28 18 18 18 18

* - fluid
  - $T_c$ (K)
  - $p_c$ (bar)
  - $v_c$ (cm$^3$/mol)
  - $p_cv_c/RT_c$
* - van der Waals
  - 
  - 
  - 
  - 0.375
* - argon
  - 150.7
  - 48.6
  - 74.6
  - 0.289
* - xenon
  - 289.7
  - 58.4
  - 118
  - 0.286
* - nitrogen
  - 126.2
  - 33.9
  - 90.1
  - 0.291
* - methane
  - 190.6
  - 46.0
  - 98.6
  - 0.286
* - carbon dioxide
  - 304.1
  - 73.8
  - 94.0
  - 0.274
* - water
  - 647.1
  - 220.6
  - 55.9
  - 0.229
:::

The simple fluids agree with each other to 2% and disagree with van der Waals by 30%. Polar and hydrogen-bonded molecules, whose potentials have another shape, fall off the common value.

:::{tip} **Going further: equal areas, and why the true free energy is convex**
:class: dropdown

**Coexisting phases have equal chemical potentials.** Along an isotherm the Gibbs-Duhem relation is $d\mu = v\,dp$, with $v = 1/n$ the volume per molecule. Integrating along the van der Waals isotherm from the liquid to the gas,

$$
\mu_g - \mu_l = \int_{l}^{g}v\,dp = 0
$$

**Integrate by parts.** Both ends are at the coexistence pressure $p_{\rm coex}$, so

$$
\int_{l}^{g}v\,dp = p_{\rm coex}(v_g - v_l) - \int_{v_l}^{v_g}p(v)\,dv = 0
$$

The area under the loop equals the area under the flat line: the two lobes cut off by the line are equal. This is Maxwell's construction, and it is the common tangent of Lecture 2.3 drawn on $p(v)$ in place of $f(v)$.

**Why the loop is not real.** In an open volume the probability of holding $N$ molecules is $p(N) \propto e^{-\beta[F(N) - \mu N]}$ ([Lecture 3.4](../3_ensembles/npt.md)). At coexistence it has two peaks of equal height, at the densities of gas and liquid. A density in between is reached by putting part of the volume in each phase, at the cost of an interface only, which grows as $V^{2/3}$ and is negligible per molecule. So the exact free energy per molecule runs straight between the two phases:

$$
f_{\rm exact}(v) = \text{convex envelope of } f_{\rm vdW}(v)
$$

The mean-field partition function forbade this from the start, because it took the density to be the same everywhere. The loop is the price, and Maxwell's construction pays it back. In the language of [Appendix A5](../appendix_a/a5_legendre.md): $\ln\Xi$ is always convex, and a Legendre transform returns the convex envelope.
:::

### How far the series goes

A liquid is not a dilute gas. Does the virial series get there if enough terms are kept? Hard spheres give a clean test, because their coefficients are numbers and their pressure is known accurately from simulation. In terms of the **packing fraction** $\eta = \pi n\sigma^3/6$, the fraction of the volume filled by the spheres, $bn = 4\eta$.

:::{important} **Hard-sphere fluid**

$$
\frac{p}{nk_BT} = 1 + 4\eta + 10\eta^2 + 18.36\,\eta^3 + \cdots \approx \frac{1 + \eta + \eta^2 - \eta^3}{(1 - \eta)^3}
$$

- $\eta = \pi n\sigma^3/6$: the packing fraction. The coefficients are $B_2 = b$, $B_3 = \tfrac58b^2$, $B_4 = 0.287\,b^3$.
- The closed form is the **Carnahan-Starling equation**, which fits the simulated fluid to better than 1%.
- The fluid freezes at $\eta = 0.494$. A liquid near its triple point has $\eta \approx 0.45$.
- Van der Waals's repulsion is $1/(1 - 4\eta)$: right to first order, and divergent at $\eta = 0.25$.
:::

```{code-cell} python
:tags: [hide-input]
# fig: vg_hs
eta = np.linspace(0, 0.494, 300)
cs = (1 + eta + eta**2 - eta**3) / (1 - eta)**3                   # Carnahan-Starling
series = {2: 1 + 4 * eta, 3: 1 + 4 * eta + 10 * eta**2, 4: 1 + 4 * eta + 10 * eta**2 + 18.365 * eta**3}
colors = {2: ORANGE, 3: PURPLE, 4: TEAL}

fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"wspace": 0.3})
ax.plot(eta, cs, color=CARDINAL)
for k, z in series.items():
    ax.plot(eta, z, color=colors[k])
    ax.text(0.5, z[-1], f"to $B_{k}$", color=colors[k], va="center")
ax.text(0.5, cs[-1], "simulation", color=CARDINAL, va="center")
e = eta[eta < 0.21]
ax.plot(e, 1 / (1 - 4 * e), color="black", ls="--", lw=1.6)
ax.text(0.085, 5.8, "van der\nWaals", color="black", ha="center")
ax.axvline(0.494, color=GRAY, lw=1, ls=":")
ax.text(0.502, 0.45, "freezing", color="black", fontsize=11)
ax.set(xlabel=r"packing fraction $\eta$", ylabel="$p/nk_BT$", xlim=(0, 0.68), ylim=(0, 13))

for k, z in series.items():
    bx.plot(eta[1:], 100 * (cs[1:] - z[1:]) / cs[1:], color=colors[k])
    miss = 100 * (cs - z) / cs
    j = np.argmin(abs(miss - 30))
    bx.text(eta[j] + 0.012, 21, f"to $B_{k}$", color=colors[k], va="top")
bx.axhline(1, color=GRAY, lw=1, ls="--")
bx.text(0.47, 1.25, "1%", color="black", fontsize=11)
bx.set(yscale="log", xlabel=r"packing fraction $\eta$", ylabel="pressure missed (%)", xlim=(0, 0.52), ylim=(0.01, 100))
plt.show()

for x in (0.1, 0.3, 0.45):
    c = (1 + x + x**2 - x**3) / (1 - x)**3
    print(f"eta = {x}: fluid {c:5.2f}   to B_2 {1 + 4*x:5.2f}   to B_3 {1 + 4*x + 10*x**2:5.2f}   to B_4 {1 + 4*x + 10*x**2 + 18.365*x**3:5.2f}")
```

Fig. Left: the pressure of the hard-sphere fluid from the Carnahan-Starling fit to simulation (red), from the virial series cut after $B_2$, $B_3$ and $B_4$ (orange, purple, teal), and from van der Waals's free-volume term (dashed black). Right: the percentage of the pressure that each truncation misses.

- **The series converges, slowly.** Each term buys accuracy up to a higher density, but at $\eta = 0.45$ four terms still miss a third of the pressure.
- **A gas at 1 bar has $\eta \approx 10^{-3}$.** There the first correction is all that is ever needed.
- **Van der Waals's closed form overshoots at once.** The free volume is not $V - Nb$ at high density: spheres can pack to $\eta = 0.74$, three times beyond the point where the formula diverges.

The series has a second limit, which no number of terms removes. Every term is a smooth function of density and temperature, and a phase transition is not. The expansion describes the gas up to condensation and says nothing about what lies beyond.

So the liquid needs other tools. One is to keep the mean-field idea and improve the repulsive part. The other is to stop expanding and describe the dense fluid by what is measured in it: the distribution of distances between molecules.

### Summary

:::{list-table}
:header-rows: 1
:widths: 22 38 40

* - idea
  - key equation
  - what it says
* - configurational integral
  - $Z_N = Q_N/N!\,\lambda^{3N}$
  - momenta give the ideal gas, positions carry the interaction
* - virial expansion
  - $p/k_BT = n + B_2n^2 + \cdots$, $\;B_2 = -\tfrac12\int f\,d^3r$
  - pairs give the first correction to the ideal gas
* - core and well
  - $B_2 = b\,[1 - (\alpha^3 - 1)(e^{\varepsilon/k_BT} - 1)]$
  - repulsion against attraction, equal at the Boyle temperature
* - solutions
  - $\Pi/k_BT = c + B_2c^2 + \cdots$
  - the same expansion with the potential of mean force
* - van der Waals
  - $p = nk_BT/(1 - bn) - an^2$
  - free volume plus a mean-field attraction
* - critical point
  - $n_c = \frac{1}{3b}$, $\;k_BT_c = \frac{8a}{27b}$, $\;\frac{p_c}{n_ck_BT_c} = \frac38$
  - one reduced equation for all fluids, with the wrong numbers
* - hard spheres
  - $p/nk_BT = 1 + 4\eta + 10\eta^2 + \cdots$
  - the series converges slowly and stops at condensation
:::

Further reading: D. A. McQuarrie, *Statistical Mechanics*, chapters 12 and 15; U. Schwarz, *Theoretical Statistical Physics*, chapter 7; J.-P. Hansen and I. R. McDonald, *Theory of Simple Liquids*, chapter 3. The corresponding-states fit is from E. A. Guggenheim, J. Chem. Phys. 13, 253 (1945). The crystallization window is from A. George and W. W. Wilson, Acta Cryst. D 50, 361 (1994).

Lecture 5.2 takes the second road: the radial distribution function $g(r)$, which describes a fluid at any density and from which energy, pressure and compressibility follow.

### Problems

Problems 1 to 5 come with worked solutions. Problems 6 to 8 are for class and homework, without solutions.

#### Problem 1: The square well

A potential has a hard core of diameter $\sigma$, a well of depth $\varepsilon$ from $\sigma$ to $\alpha\sigma$, and is zero beyond. (a) Derive $B_2(T)$. (b) Find the Boyle temperature and evaluate it for $\alpha = 1.5$. (c) Expand $B_2$ at high temperature and identify the van der Waals constants $a$ and $b$.

:::{admonition} **Solution**
:class: dropdown solution

(a) The Mayer function is $-1$ in the core, $e^{\beta\varepsilon} - 1$ in the well and zero outside:

$$
B_2 = 2\pi\int_0^\sigma r^2\,dr - 2\pi\big(e^{\beta\varepsilon} - 1\big)\int_\sigma^{\alpha\sigma}r^2\,dr
$$

The two integrals are $\sigma^3/3$ and $(\alpha^3 - 1)\sigma^3/3$. With $b = 2\pi\sigma^3/3$:

$$
B_2 = b\,\Big[1 - (\alpha^3 - 1)\big(e^{\beta\varepsilon} - 1\big)\Big]
$$

(b) $B_2 = 0$ when $e^{\beta\varepsilon} - 1 = 1/(\alpha^3 - 1)$:

$$
k_BT_B = \frac{\varepsilon}{\ln[\alpha^3/(\alpha^3 - 1)]} = \frac{\varepsilon}{\ln(3.375/2.375)} = 2.85\,\varepsilon
$$

A well that reaches half a diameter beyond the core must be 2.85 times shallower than $k_BT$ before the core wins.

(c) For $\beta\varepsilon \ll 1$, $e^{\beta\varepsilon} - 1 \approx \beta\varepsilon$ and

$$
B_2 \approx b - \frac{b\,(\alpha^3 - 1)\,\varepsilon}{k_BT} \qquad\Longrightarrow\qquad a = b\,(\alpha^3 - 1)\,\varepsilon
$$

This agrees with $a = -2\pi\int_\sigma^\infty u\,r^2dr$: the depth of the well times half the volume of the shell.
:::

#### Problem 2: Cooling a gas by expansion

When a gas is forced through a porous plug its enthalpy stays constant and its temperature changes by $\mu_{JT} = (\partial T/\partial p)_H = [T(\partial v/\partial T)_p - v]/c_p$, with $v$ the volume and $c_p$ the heat capacity per molecule. (a) Express $\mu_{JT}$ at low pressure through $B_2(T)$. (b) Find the inversion temperature of a van der Waals gas, below which expansion cools. (c) Evaluate $\mu_{JT}$ for nitrogen at 300 K, with $a = 1.370$ L$^2$ bar/mol$^2$, $b = 0.0387$ L/mol and $C_{p,m} = 29.1$ J/(mol K). Which gases warm when they expand at room temperature?

:::{admonition} **Solution**
:class: dropdown solution

(a) To first order the virial expansion is $v = k_BT/p + B_2(T)$. Then $T(\partial v/\partial T)_p - v = T\,dB_2/dT - B_2$ and

$$
\mu_{JT} = \frac{1}{c_p}\Big[T\frac{dB_2}{dT} - B_2\Big]
$$

An ideal gas has $\mu_{JT} = 0$. The effect measures the interactions alone.

(b) With $B_2 = b - a/k_BT$, $T\,dB_2/dT = a/k_BT$ and

$$
\mu_{JT} = \frac{1}{c_p}\Big[\frac{2a}{k_BT} - b\Big], \qquad k_BT_{\rm inv} = \frac{2a}{b} = 2k_BT_B = \frac{27}{4}k_BT_c
$$

Below $T_{\rm inv}$ the attraction dominates: molecules moving apart climb out of each other's wells and slow down.

(c) Per mole, $2a/RT = 2\times0.1370/(8.314\times300) = 1.10\times10^{-4}$ m$^3$/mol, and $b = 0.39\times10^{-4}$ m$^3$/mol:

$$
\mu_{JT} = \frac{(1.10 - 0.39)\times10^{-4}}{29.1} = 2.4\times10^{-6}\ \mathrm{K/Pa} = 0.24\ \mathrm{K/bar}
$$

The measured value is close to 0.2 K/bar. A drop of 100 bar cools nitrogen by about 20 K, which is how air is liquefied. Van der Waals puts the inversion temperature at $6.75\,T_c$: 850 K for nitrogen and 35 K for helium. Helium and hydrogen are above theirs at room temperature and warm on expansion. They must be cooled first.
:::

#### Problem 3: The third virial coefficient of hard spheres

Use $B_3 = -\tfrac13\int\!\int f(r_{12})f(r_{13})f(r_{23})\,d^3r_2\,d^3r_3$ to show that $B_3 = \tfrac58b^2$ for hard spheres of diameter $\sigma$. The volume common to two spheres of radius $\sigma$ whose centers are a distance $r$ apart is $\tfrac{\pi}{12}(4\sigma + r)(2\sigma - r)^2$.

:::{admonition} **Solution**
:class: dropdown solution

For hard spheres each $f$ is $-1$ if the two centers are closer than $\sigma$ and zero otherwise. The product of three is $-1$ when all three molecules are within $\sigma$ of each other, so

$$
B_3 = \frac13\int_{r_{12}<\sigma}V_{\rm ov}(r_{12})\,d^3r_2
$$

where $V_{\rm ov}(r_{12})$ is the volume available to molecule 3: within $\sigma$ of both 1 and 2. That is the lens of the problem. With $r$ in units of $\sigma$, $(4 + r)(2 - r)^2 = 16 - 12r + r^3$ and

$$
\int_0^1 4\pi r^2\,\frac{\pi}{12}\big(16 - 12r + r^3\big)\,dr = \frac{\pi^2}{3}\Big[\frac{16}{3} - 3 + \frac16\Big] = \frac{5\pi^2}{6}
$$

Then

$$
B_3 = \frac{5\pi^2}{18}\,\sigma^6 = \frac58\Big(\frac{2\pi\sigma^3}{3}\Big)^2 = \frac58\,b^2
$$

In terms of the packing fraction, $B_3n^2 = \tfrac58(4\eta)^2 = 10\,\eta^2$, the coefficient in the box. Van der Waals's $1/(1 - bn)$ has $B_3 = b^2$: it overcounts, because the volumes excluded by two neighbors overlap.
:::

#### Problem 4: Chemical potential and fugacity

(a) From $F = F_{\rm ideal} + Nk_BT\,B_2n$, find the chemical potential of a slightly non-ideal gas as a function of density, then as a function of pressure. (b) The **fugacity** $f$ is defined by $\mu = \mu_{\rm ideal}(T, f)$: the pressure at which an ideal gas would have the same chemical potential. Find $f/p$. (c) Evaluate it for argon at 300 K and 100 bar, where $B_2 = -15.5$ cm$^3$/mol. Why does it matter for a reaction run at high pressure?

:::{admonition} **Solution**
:class: dropdown solution

(a) $F_{\rm ex} = k_BT\,B_2N^2/V$, so $\mu_{\rm ex} = \partial F_{\rm ex}/\partial N = 2k_BT\,B_2n$:

$$
\mu = k_BT\ln(n\lambda^3) + 2k_BT\,B_2n
$$

To change to the pressure, use $p = nk_BT(1 + B_2n)$, which gives $\ln n = \ln(p/k_BT) - B_2n$ to first order:

$$
\mu = k_BT\ln\frac{p\lambda^3}{k_BT} + k_BT\,B_2n \approx k_BT\ln\frac{p\lambda^3}{k_BT} + B_2\,p
$$

(b) Comparing with $\mu_{\rm ideal}(T, f) = k_BT\ln(f\lambda^3/k_BT)$:

$$
\frac{f}{p} = e^{B_2p/k_BT}
$$

(c) Per mole, $B_2p/RT = -15.5\times10^{-6}\times10^7/(8.314\times300) = -0.062$:

$$
\frac{f}{p} = e^{-0.062} = 0.94
$$

The attraction lowers the chemical potential, as if the gas were at 94 bar. Equilibrium constants are ratios of fugacities, not of pressures. In a high-pressure synthesis such as that of ammonia, each gas has its own $f/p$, and the yield at 300 bar differs from the ideal gas prediction by tens of percent.
:::

#### Problem 5: Critical exponents of the van der Waals fluid

Write $T_r = 1 + t$ and $v_r = 1 + \omega$ in the reduced equation. (a) Show that near the critical point $p_r = 1 + 4t - 6t\omega - \tfrac32\omega^3$. (b) Find the shape of the coexistence curve, the critical isotherm and the compressibility above $T_c$, and read off the exponents $\beta$, $\delta$ and $\gamma$. (c) Compare with [Lecture 4.4](../4_ising/03_MF.md) and with measured values.

:::{admonition} **Solution**
:class: dropdown solution

(a) With $3v_r - 1 = 2 + 3\omega$,

$$
\frac{8(1 + t)}{2 + 3\omega} = 4(1 + t)\Big[1 - \frac{3\omega}{2} + \frac{9\omega^2}{4} - \frac{27\omega^3}{8}\Big]
$$

$$
\frac{3}{(1 + \omega)^2} = 3 - 6\omega + 9\omega^2 - 12\omega^3
$$

Subtracting, the terms in $\omega$ and $\omega^2$ cancel at $t = 0$. Keeping the lowest order in each of $t$ and $\omega$:

$$
p_r = 1 + 4t - 6t\omega - \frac32\omega^3
$$

(b) Coexistence. The expression is odd in $\omega$ apart from the terms $1 + 4t$, so the two phases sit at $\pm\omega$ with the odd part equal to zero:

$$
-6t\omega - \frac32\omega^3 = 0 \qquad\Longrightarrow\qquad \omega = \pm2\sqrt{-t}, \qquad \beta = \frac12
$$

Critical isotherm, $t = 0$: $p_r - 1 = -\tfrac32\omega^3$, so $\delta = 3$. Compressibility above $T_c$ at $\omega = 0$: $-\partial p_r/\partial\omega = 6t$, so $\kappa_T \propto 1/t$ and $\gamma = 1$.

(c) These are the exponents of the mean-field magnet, with $\omega$ in place of the magnetization and $p_r - 1 - 4t$ in place of the field. The equation of state near the critical point has the Landau form, an odd cubic, and nothing else about the fluid enters. Measured fluids have $\beta = 0.326$, $\delta = 4.8$ and $\gamma = 1.24$, the values of the three-dimensional Ising model.
:::

#### Problem 6: Dimers and a negative $B_2$

A gas of monomers M forms dimers, $2\mathrm{M} \rightleftharpoons \mathrm{M}_2$, with $n_{\rm D} = K\,n_{\rm M}^2$. Monomers and dimers are otherwise ideal. (a) Write the pressure in terms of the total density of M units, $n = n_{\rm M} + 2n_{\rm D}$, and show that $B_2 = -K$. (b) For the square well at low temperature, show that $B_2 \approx -b(\alpha^3 - 1)e^{\varepsilon/k_BT}$, and read this as an equilibrium constant: which volume and which Boltzmann factor? (c) Acetic acid vapor at 300 K has $B_2 \approx -2\times10^{4}$ cm$^3$/mol, a hundred times that of molecules of the same size. What does this say about the vapor?

#### Problem 7: Tuning a protein into the crystallization window

Model lysozyme as a hard sphere of diameter 3.4 nm with a square well of range $\alpha = 1.2$. (a) Which well depth, in units of $k_BT$, gives $B_{22} = -4\times10^{-4}$ mol mL/g$^2$, the middle of the crystallization window? (b) Which depth gives $B_2 = 0$? (c) The window is a factor of 8 wide in $B_{22}$. How wide is it in $\varepsilon$? Comment on why crystallization conditions are hard to find. (d) Adding salt screens the charge of the protein. In which direction does it move $B_{22}$, and why?

#### Problem 8: Project: the third virial coefficient of argon

1. Write a function that evaluates $B_3(T)$ for the Lennard-Jones potential. For two molecules at a distance $r_{12}$, sample the position of the third by Monte Carlo integration, or use bipolar coordinates to reduce the integral to three dimensions.
2. Check the code on hard spheres, where $B_3 = \tfrac58b^2$.
3. Plot $B_3(T^*)/b^2$ from $T^* = 0.8$ to 10. Where is it negative, and why?
4. With the argon parameters of this lecture, plot $p/nk_BT$ against pressure at 300 K up to 300 bar, with one and with two correction terms. At which pressure do they differ by 1%?
5. The critical point of the truncated series $p = nk_BT(1 + B_2n + B_3n^2)$ follows from $\partial p/\partial n = \partial^2p/\partial n^2 = 0$. Find it and compare with the Lennard-Jones fluid, $T_c^* = 1.31$ and $n_c\sigma^3 = 0.32$, and with van der Waals.
