---
kernelspec:
  name: python3
  display_name: Python 3
---

# Gases and Molecules

[Slides for this lecture](https://dpotoyan.github.io/Statmech4ChemBio/slides/3_ensembles/gases.html)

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

- A classical microstate is a point in **phase space**, the positions and momenta of all particles. The sum over states becomes an integral, with one state per cell of volume $h$ for every pair $(x, p)$.
- The momenta always contribute Gaussian factors. They give the **Maxwell-Boltzmann distribution** of speeds and the **equipartition theorem**, $\tfrac{1}{2}k_BT$ for each quadratic term in the energy, whatever the forces between the molecules.
- One atom in a volume $V$ has $z = V/\lambda^3$, where $\lambda = h/\sqrt{2\pi mk_BT}$ is the **thermal wavelength**. A gas is classical when the atoms are much farther apart than $\lambda$.
- Identical molecules that are free to swap places give $Z = z^N/N!$. From it follow the ideal gas law, the **Sackur-Tetrode entropy** and the chemical potential $\mu = k_BT\ln(n\lambda^3)$.
- For a molecule the energies of translation, rotation, vibration and the electrons add, so $z = z_{\rm trans}\,z_{\rm rot}\,z_{\rm vib}\,z_{\rm elec}$. Each motion has a characteristic temperature that tells whether it is frozen or classical.
- **Equilibrium constants** are ratios of molecular partition functions, with a Boltzmann factor for the difference in ground-state energies.

:::

### An entropy from a formula

The entropy of argon gas at 298 K and 1 bar is 154.8 J/(mol K). Measuring it is laborious: cool the argon to a few kelvin, then warm it step by step, recording the heat capacity of the solid, the heat of melting, the heat capacity of the liquid, the heat of vaporization and the heat capacity of the gas, and add up all the $\delta q/T$. Statistical mechanics gives the same number from the mass of an argon atom and Planck's constant.

```{code-cell} python
:tags: [hide-input]
# fig: gas_noble_entropy
h, kB, NA, amu = 6.62607e-34, 1.380649e-23, 6.02214e23, 1.66054e-27
R = kB * NA
wavelength = lambda M, T: h / np.sqrt(2 * np.pi * M * amu * kB * T)                    # thermal wavelength (m), M in g/mol
sackur_tetrode = lambda M, T=298.15, p=1e5: R * (np.log(kB * T / (p * wavelength(M, T)**3)) + 2.5)

gases = [("He", 4.003, 126.15), ("Ne", 20.18, 146.33), ("Ar", 39.95, 154.85), ("Kr", 83.80, 164.09), ("Xe", 131.29, 169.69)]
M = np.logspace(np.log10(3), np.log10(180), 200)
fig, ax = plt.subplots(figsize=(7.2, 3.8))
ax.plot(M, sackur_tetrode(M), color=CARDINAL, label="Sackur-Tetrode equation")
ax.plot([g[1] for g in gases], [g[2] for g in gases], "o", color=TEAL, ms=10, mec="black", mew=1, label="measured by calorimetry")
for name, m, s in gases:
    ax.text(m * 1.1, s - 4.6, name, fontsize=13)
ax.set_xscale("log"); ax.set_xticks([4, 10, 20, 40, 100]); ax.set_xticklabels(["4", "10", "20", "40", "100"])
ax.set_xlabel("molar mass (g/mol)"); ax.set_ylabel("entropy at 298 K, 1 bar\n(J mol$^{-1}$ K$^{-1}$)")
ax.legend(loc="upper left")
plt.show()
```

Fig. The standard molar entropies of the noble gases at 298 K. Circles: measured by calorimetry. Line: the Sackur-Tetrode equation of this lecture, with no adjustable parameter.

- **The agreement is within 0.01 J/(mol K)** for all five gases.
- **Heavier atoms have more entropy**, by $\tfrac{3}{2}R\ln m$: the same thermal energy reaches more translational states when the mass is larger.
- **The formula contains Planck's constant**, although nothing about a dilute gas at room temperature looks quantum.

This lecture computes partition functions for things that move: atoms in a gas, then molecules that also rotate and vibrate. It asks:

- **Where are the microstates** of a classical particle, whose position and momentum are continuous?
- **How fast do molecules move**, and how much energy does each kind of motion hold?
- **How do the mass, the bond length and the bond stiffness of a molecule** set its entropy and the equilibrium constants of its reactions?

### Classical microstates: phase space

A quantum system has discrete states, and Lecture 3.2 summed over them. A classical particle has a position $x$ and a momentum $p$ that vary continuously, so its state is a point in the plane $(x, p)$, the **phase space**. A sum over states must become an integral over this plane, and an integral needs a unit: how much area holds one state?

Quantum mechanics answers. A state cannot be localized in phase space more sharply than the uncertainty principle allows, $\Delta x\,\Delta p \sim h$, and counting the states of any system that can be solved exactly shows that each one occupies an area of exactly $h$.

```{code-cell} python
:tags: [hide-input]
# fig: gas_phase_space
fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.9), gridspec_kw={"wspace": 0.32, "width_ratios": [1, 1.25]})
phi = np.linspace(0, 2 * np.pi, 300)
ring = lambda n: np.sqrt(2 * n + 1)                              # radius of the orbit of level n, in units of sqrt(hbar)
ax.fill(np.r_[ring(3) * np.cos(phi), ring(2) * np.cos(phi[::-1])], np.r_[ring(3) * np.sin(phi), ring(2) * np.sin(phi[::-1])],
        color=ORANGE, alpha=0.45, lw=0)
for n in range(5):
    ax.plot(ring(n) * np.cos(phi), ring(n) * np.sin(phi), color=TEAL, lw=1.8)
    ax.text(0, ring(n) - 0.33, f"{n}", color=TEAL, fontsize=10.5, ha="center")
ax.annotate("area $h$", xy=(-1.72, -1.72), xytext=(-3.3, -3.25), fontsize=13, color=ORANGE,
            arrowprops=dict(arrowstyle="->", color=ORANGE, lw=1.3))
ax.set_aspect("equal"); ax.set_xlim(-3.5, 3.5); ax.set_ylim(-3.5, 3.5); ax.set_xticks([]); ax.set_yticks([])
ax.set_xlabel("position, $x$"); ax.set_ylabel("momentum, $p$")

t = np.linspace(0.05, 3, 300)
bx.plot(t, t, color=GRAY, lw=1.6, ls="--"); bx.plot(t, 1 / (2 * np.sinh(1 / (2 * t))), color=TEAL)
bx.text(0.12, 2.3, "classical: phase space\narea divided by $h$", fontsize=12.5)
bx.text(2.95, 0.55, "quantum:\nsum over levels", color=TEAL, fontsize=12.5, ha="right")
bx.set_xlabel(r"temperature, $T/\theta$"); bx.set_ylabel("partition function, $z$"); bx.set_xlim(0, 3); bx.set_ylim(0, 3.1)
plt.show()
```

Fig. Left: the orbits of a harmonic oscillator in phase space for the quantum levels $n = 0$ to 4. Right: the partition function of the oscillator from the sum over its levels (teal) and from the classical phase space integral (gray, dashed).

- **Each level adds the same area.** The ring between two successive orbits (orange) has area $h$, whatever the frequency or the mass.
- **Dividing phase space area by $h$ counts states.** The classical integral gives $z = k_BT/\hbar\omega$, the number of levels within reach.
- **The two agree once $T$ exceeds $\theta$**, when several rings are populated and the graininess of phase space no longer matters.

:::{important} **Classical partition function**

$$
Z = \frac{1}{N!\,h^{3N}}\int e^{-\beta H(p, x)}\;d^{3N}p\;d^{3N}x
$$

- $H(p, x)$: the energy as a function of the $3N$ momenta and $3N$ positions, kinetic plus potential, $H = \sum_i p_i^2/2m + U(x)$.
- $h^{3N}$: one factor of Planck's constant for each pair of a coordinate and its momentum. It makes $Z$ a pure number.
- $N!$: identical particles that can swap places are counted once. Leave it out for particles tied to their own sites.
- It is the limit of the quantum sum over states when the levels are closely spaced compared with $k_BT$.
:::

:::{tip} **Going further: why one state takes an area $h$**
:class: dropdown

**The oscillator.** A classical oscillator of energy $E$ moves on the ellipse $p^2/2m + \tfrac{1}{2}m\omega^2x^2 = E$, with semi-axes $\sqrt{2mE}$ along $p$ and $\sqrt{2E/m\omega^2}$ along $x$. Its area is

$$
\pi\sqrt{2mE}\sqrt{\frac{2E}{m\omega^2}} = \frac{2\pi E}{\omega}
$$

The quantum levels are $E_n = \hbar\omega(n + \tfrac{1}{2})$, so the ellipse of level $n$ encloses the area $2\pi\hbar\,(n + \tfrac{1}{2}) = h\,(n + \tfrac{1}{2})$. Each new level adds exactly $h$.

**The particle in a box.** In a box of length $L$ the levels are $E_n = n^2h^2/8mL^2$, so the momentum of level $n$ has magnitude $p_n = nh/2L$ and either sign. The states up to level $n$ fill the rectangle of length $L$ and height $2p_n$ in phase space, of area $2p_nL = nh$. Again one state per $h$.

**The check.** With the classical recipe the oscillator has

$$
z = \frac{1}{h}\int e^{-\beta p^2/2m}\,dp\int e^{-\beta m\omega^2x^2/2}\,dx = \frac{1}{h}\sqrt{\frac{2\pi m}{\beta}}\sqrt{\frac{2\pi}{\beta m\omega^2}} = \frac{k_BT}{\hbar\omega}
$$

which is the high temperature limit of the exact result of Lecture 3.2. No other constant in place of $h$ would match.
:::

### Momenta: the Maxwell-Boltzmann distribution

The energy $H = \sum_i p_i^2/2m + U(x)$ is a sum of a part that depends only on momenta and a part that depends only on positions. The Boltzmann factor is then a product, and the momenta and positions are independent random variables. The potential energy $U$ can be as complicated as that of liquid water. The momenta do not notice.

Each velocity component therefore has a Gaussian distribution with variance $k_BT/m$, the result that Lecture 1.2 used. The speed $v$, the length of the velocity vector, has the distribution found by Maxwell in 1860.

:::{important} **Maxwell-Boltzmann distribution**

$$
f(v) = 4\pi v^2\left(\frac{m}{2\pi k_BT}\right)^{3/2}e^{-mv^2/2k_BT}
$$

- $f(v)\,dv$: the probability that a molecule has a speed between $v$ and $v + dv$.
- $4\pi v^2$: the number of directions with that speed, the area of a sphere in velocity space.
- $e^{-mv^2/2k_BT}$: the Boltzmann factor of the kinetic energy.
- It holds for the molecules of a gas, a liquid or a solid, wherever classical mechanics applies to the motion.
:::

```{code-cell} python
:tags: [hide-input]
# fig: gas_maxwell
speeds = lambda v, M, T: 4 * np.pi * v**2 * (M * amu / (2 * np.pi * kB * T))**1.5 * np.exp(-M * amu * v**2 / (2 * kB * T))
v = np.linspace(0, 2600, 600)
fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"wspace": 0.28})
for T, col, (tx, ty) in [(100, TEAL, (330, 3.25)), (298, ORANGE, (640, 1.75)), (1000, CARDINAL, (1250, 0.8))]:
    ax.plot(v, 1e3 * speeds(v, 28.01, T), color=col); ax.text(tx, ty, f"{T} K", color=col, fontsize=13)
ax.set_xlabel("speed (m/s)"); ax.set_ylabel("probability density\n(per km/s)"); ax.set_xlim(0, 2000); ax.set_ylim(0, 3.7)

for name, M, col, (tx, ty) in [("Ar", 39.95, TEAL, (560, 2.05)), ("N$_2$", 28.01, ORANGE, (700, 1.55)), ("He", 4.003, PURPLE, (1650, 0.6))]:
    bx.plot(v, 1e3 * speeds(v, M, 298), color=col); bx.text(tx, ty, name, color=col, fontsize=13)
bx.set_xlabel("speed (m/s)"); bx.set_ylabel("probability density\n(per km/s)"); bx.set_xlim(0, 2600); bx.set_ylim(0, 2.6)
plt.show()
```

Fig. The Maxwell-Boltzmann distribution of molecular speeds. Left: nitrogen at three temperatures. Right: argon, nitrogen and helium at 298 K.

- **The distribution is broad.** At any moment some molecules are nearly at rest and some move at several times the typical speed.
- **Heating shifts and widens it**, as $\sqrt{T}$.
- **Light molecules are faster**, as $1/\sqrt{m}$: all gases at the same temperature have the same mean kinetic energy.

:::{note} **Example: how fast are the molecules of air?**

Find the most probable speed, the mean speed and the root mean square speed of N$_2$ at 298 K.

**Solution.** The three speeds follow from $f(v)$ by setting its derivative to zero and by integrating $v f$ and $v^2 f$:

$$
v_{\rm mp} = \sqrt{\frac{2k_BT}{m}}, \qquad \langle v\rangle = \sqrt{\frac{8k_BT}{\pi m}}, \qquad v_{\rm rms} = \sqrt{\frac{3k_BT}{m}}
$$

With $k_BT/m = RT/M = 2479/0.02801 = 8.85\times 10^{4}$ m$^2$/s$^2$ they are 421, 475 and 515 m/s. Molecules of air move a little faster than sound, 346 m/s, which they carry. The root mean square speed gives the mean kinetic energy, $\tfrac{1}{2}m v_{\rm rms}^2 = \tfrac{3}{2}k_BT$, or 3.7 kJ/mol at 298 K for any gas.
:::

:::{tip} **Going further: from velocity components to speeds**
:class: dropdown

**One component.** The Boltzmann factor of the kinetic energy $\tfrac{1}{2}m(v_x^2 + v_y^2 + v_z^2)$ is a product of three identical factors, so the components are independent and each is Gaussian with variance $k_BT/m$:

$$
g(v_x) = \sqrt{\frac{m}{2\pi k_BT}}\;e^{-mv_x^2/2k_BT}
$$

**The speed.** The joint density $g(v_x)g(v_y)g(v_z)$ depends only on $v^2 = v_x^2 + v_y^2 + v_z^2$. All velocities with a speed between $v$ and $v + dv$ lie in a spherical shell of volume $4\pi v^2\,dv$ in velocity space, so

$$
f(v)\,dv = 4\pi v^2\,dv\left(\frac{m}{2\pi k_BT}\right)^{3/2}e^{-mv^2/2k_BT}
$$

The factor $v^2$ is a count of directions, an entropy of the speed. It pushes the most probable speed away from zero even though the most probable velocity is zero.

**The three speeds.** Setting $df/dv = 0$ gives $2v - mv^3/k_BT = 0$, so $v_{\rm mp}^2 = 2k_BT/m$. The Gaussian integrals $\int_0^\infty v^3e^{-av^2}dv = 1/2a^2$ and $\int_0^\infty v^4e^{-av^2}dv = \tfrac{3}{8}\sqrt{\pi/a^5}$ with $a = m/2k_BT$ give $\langle v\rangle = \sqrt{8k_BT/\pi m}$ and $\langle v^2\rangle = 3k_BT/m$. The last one is also three times the variance of one component.
:::

### Equipartition

The mean kinetic energy $\tfrac{3}{2}k_BT$ did not depend on the mass, and each of the three velocity components contributed $\tfrac{1}{2}k_BT$. The same Gaussian integral appears for any term of the energy that is the square of a coordinate or of a momentum.

:::{important} **Equipartition theorem**

$$
\Big\langle a\,q^2\Big\rangle = \frac{1}{2}k_BT \qquad\Longrightarrow\qquad E = \frac{f}{2}Nk_BT, \quad C_V = \frac{f}{2}Nk_B
$$

- $a\,q^2$: any term of the classical energy that is quadratic in a momentum or a coordinate $q$, with any constant $a$: $p_x^2/2m$, $\tfrac{1}{2}\kappa x^2$, $L^2/2I$.
- $f$: the number of such terms per molecule.
- The constant $a$ drops out: stiff and soft springs, heavy and light atoms hold the same energy.
- It holds only for motions that are classical, with level spacing well below $k_BT$. A frozen motion holds nothing.
:::

:::{note} **Example: heat capacities by counting**

Predict the molar heat capacity $C_V$ of argon gas, of nitrogen gas and of solid copper, and compare with the measured values at 298 K: 12.5, 20.8 and about 24 J/(mol K).

**Solution.** Count the quadratic terms per molecule.

- **Argon:** three components of momentum, $f = 3$, $C_V = \tfrac{3}{2}R = 12.5$ J/(mol K). Measured: 12.5.
- **Nitrogen:** three for translation and two for rotation about the two axes perpendicular to the bond, $f = 5$, $C_V = \tfrac{5}{2}R = 20.8$. Measured: 20.8. The vibration would add a kinetic and a potential term, for $\tfrac{7}{2}R = 29.1$, but its $\theta$ is 3374 K and it is frozen (Lecture 3.2).
- **Copper:** each atom vibrates in three directions with a kinetic and a potential term each, $f = 6$, $C_V = 3R = 24.9$. Measured: about 24. This is the law of Dulong and Petit.
:::

:::{tip} **Going further: proof of equipartition, and where it stops**
:class: dropdown

Let the energy be $H = a\,q^2 + H'$, where $H'$ does not depend on $q$. The average of $a\,q^2$ is a ratio of integrals in which everything except the integral over $q$ cancels:

$$
\begin{aligned}
\langle a\,q^2\rangle &= \frac{\int a\,q^2\,e^{-\beta aq^2}\,dq}{\int e^{-\beta aq^2}\,dq} = -\frac{\partial}{\partial\beta}\ln\int e^{-\beta aq^2}\,dq \\
&= -\frac{\partial}{\partial\beta}\ln\sqrt{\frac{\pi}{\beta a}} = \frac{1}{2\beta}
\end{aligned}
$$

The constant $a$ is inside a logarithm and does not survive the derivative.

**A general form.** Integration by parts gives, for any coordinate or momentum $q_i$ of a system whose Boltzmann factor vanishes at the limits of integration,

$$
\Big\langle q_i\,\frac{\partial H}{\partial q_j}\Big\rangle = k_BT\,\delta_{ij}
$$

For a quadratic term $q\,\partial H/\partial q = 2aq^2$, which recovers the theorem. For a quartic term $bq^4$ it gives $\langle bq^4\rangle = \tfrac{1}{4}k_BT$: a potential that is not quadratic holds a different share.

**Where it stops.** The proof integrates over $q$ as a continuous variable. When the levels of the motion are farther apart than $k_BT$ the sum over levels cannot be replaced by an integral, and the motion is frozen. The history of the quantum theory began with such failures: the heat capacities of diatomic gases and of solids, and the radiation of a hot cavity ([Appendix C1](../appendix_c/01_quantum_stat.md)).
:::

### The ideal gas

#### One atom in a box

For one atom in a volume $V$, with no potential energy, the phase space integral is the volume times three Gaussian integrals ([Appendix A1](../appendix_a/a1_gaussian.md)) over the momentum components:

$$
z = \frac{1}{h^3}\int d^3x\int e^{-\beta p^2/2m}\,d^3p = \frac{V}{h^3}\left(2\pi mk_BT\right)^{3/2}
$$

:::{important} **Translational partition function**

$$
z = \frac{V}{\lambda^3}, \qquad \lambda = \frac{h}{\sqrt{2\pi mk_BT}}
$$

- $\lambda$: the **thermal wavelength**, the de Broglie wavelength $h/p$ of a particle with a typical thermal momentum.
- $z$: the number of translational states within thermal reach, the volume measured in units of $\lambda^3$.
- $n\lambda^3 \ll 1$, with $n = N/V$ the number density: far more states than atoms. The gas is classical.
- $n\lambda^3 \gtrsim 1$: the wave packets of neighboring atoms overlap, and quantum statistics takes over (Appendix C1).
- The factor $h$ is what is left of quantum mechanics in the classical limit ([Appendix C4](../appendix_c/04_quantum_statmech.md)).
:::

:::{note} **Example: is nitrogen a classical gas?**

Find the thermal wavelength of N$_2$ at 298 K and compare it with the distance between molecules at 1 bar.

**Solution.** With $m = 28.01\times 1.661\times 10^{-27} = 4.65\times 10^{-26}$ kg,

$$
\lambda = \frac{6.626\times 10^{-34}}{\sqrt{2\pi\,(4.65\times 10^{-26})(4.11\times 10^{-21})}} = 1.9\times 10^{-11}\ \text{m} = 19\ \text{pm}
$$

The number density is $n = p/k_BT = 2.4\times 10^{25}$ m$^{-3}$, so the molecules are $n^{-1/3} = 3.5$ nm apart, 180 thermal wavelengths. Then $n\lambda^3 = 1.7\times 10^{-7}$: there are six million translational states for every molecule. Nitrogen at room temperature is classical by a wide margin.
:::

#### $N$ atoms: the factor $N!$

For $N$ atoms that do not interact the integral factorizes, as in Lecture 3.2. But atoms of a gas are identical and are not tied to places. Giving atom 1 the state of atom 2 and atom 2 the state of atom 1 produces the same microstate, and $z^N$ counts it twice. When there are far more states than atoms, two atoms are almost never in the same state, each microstate is counted $N!$ times, and dividing by $N!$ corrects the count.

:::{important} **Partition function of an ideal gas**

$$
Z = \frac{z^N}{N!} = \frac{1}{N!}\left(\frac{V}{\lambda^3}\right)^{N}
$$

- $N!$: the number of ways to assign $N$ identical atoms to $N$ different one-particle states.
- It is valid when $n\lambda^3 \ll 1$, the same condition that makes the gas classical.
- For molecules $z$ contains the internal motions as well, and the same formula holds.
- Localized units, such as the atoms of a crystal or the sites of a lattice, are told apart by their positions and need no $N!$ (Lecture 3.2).
:::

#### Thermodynamics of the ideal gas

With Stirling's formula $\ln N! = N\ln N - N$, the free energy $F = -k_BT\ln Z$ is

$$
F = -Nk_BT\left[\ln\frac{V}{N\lambda^3} + 1\right]
$$

The pressure is $p = -(\partial F/\partial V)_{T,N} = Nk_BT/V$, the ideal gas law, and the energy is $E = -\partial\ln Z/\partial\beta = \tfrac{3}{2}Nk_BT$, as equipartition says. The entropy and the chemical potential are new.

:::{important} **Entropy and chemical potential of an ideal gas**

$$
S = Nk_B\left[\ln\frac{V}{N\lambda^3} + \frac{5}{2}\right], \qquad \mu = k_BT\ln\left(n\lambda^3\right)
$$

- The first is the **Sackur-Tetrode equation**. $V/N\lambda^3$ is the number of translational states available per atom.
- $n = N/V = p/k_BT$: the number density.
- $\mu$ is negative for a classical gas, since $n\lambda^3 \ll 1$, and rises with the logarithm of the density. This is the $\mu = \mu^\circ + RT\ln(p/p^\circ)$ of Lecture 2.3, with $\mu^\circ$ now known.
- Both contain $h$ through $\lambda$. Absolute entropies cannot be had from classical physics.
:::

:::{note} **Example: the entropy of argon**

Evaluate the Sackur-Tetrode equation for argon ($M = 39.95$ g/mol) at 298 K and 1 bar.

**Solution.** The thermal wavelength is $\lambda = 16.0$ pm, so $\lambda^3 = 4.10\times 10^{-33}$ m$^3$. The volume per atom is $V/N = k_BT/p = 4.12\times 10^{-26}$ m$^3$. Then

$$
\frac{V}{N\lambda^3} = 1.0\times 10^{7}, \qquad \frac{S}{R} = \ln\left(1.0\times 10^{7}\right) + 2.5 = 18.62
$$

so $S = 8.314\times 18.62 = 154.8$ J/(mol K).

The calorimetric value is also 154.8 J/(mol K). In 1912 Sackur and Tetrode used the argument in reverse and obtained a value of Planck's constant from the vapor pressure of mercury.
:::

:::{tip} **Going further: why $N!$, and the Gibbs paradox**
:class: dropdown

Without the $N!$ the entropy would be $S = Nk_B[\ln(V/\lambda^3) + \tfrac{3}{2}]$, with $V$ in place of $V/N$ inside the logarithm. This entropy is not extensive. Take two containers of the same gas at the same temperature and density, side by side, and remove the wall between them. Each atom now has twice the volume, and the formula says that the entropy rises by $2Nk_B\ln 2$. Yet nothing has happened: put the wall back and the initial state is restored. This is the **Gibbs paradox**.

With the $N!$ the logarithm contains $V/N$, which does not change when the wall is removed, and the entropy change is zero. If the two gases are different, each kind of atom really does gain volume, $V/N$ doubles for each, and the entropy rises by $2Nk_B\ln 2$: the entropy of mixing of Lecture 2.1.

Classical mechanics has to add the $N!$ by hand. In quantum mechanics it is automatic: a state of identical particles is specified by how many particles are in each one-particle state, with no record of which is which. The division by $N!$ is the dilute limit of that count, and Appendix C1 shows what replaces it when states are shared.
:::

:::{tip} **Going further: the entropy of a gas as a large deviation function**
:class: dropdown

Lecture 3.1 showed that the entropy per particle is a Legendre transform of $\ln z$,

$$
\frac{s(e)}{k_B} = \min_\beta\left[\beta e + \ln z(\beta)\right]
$$

For an atom in a box $\ln z = \ln V - \tfrac{3}{2}\ln\beta + \text{constant}$. The minimum is where $e = \tfrac{3}{2\beta}$, which is equipartition, and substituting $\beta = 3/2e$ gives

$$
\frac{s(e)}{k_B} = \frac{3}{2}\ln e + \ln V + \text{constant}
$$

Since $\Omega = e^{Ns/k_B}$, this says that the number of microstates of an isolated gas grows as $\Omega(E) \propto V^NE^{3N/2}$, the volume of a sphere in the $3N$-dimensional space of momenta. The canonical calculation has done the counting of the microcanonical ensemble without any geometry in $3N$ dimensions.

**The rare events.** In contact with a bath at $\beta$ the energy per atom has probability $p(e) \propto e^{N[s(e)/k_B - \beta e]}$, which with $\bar e = \tfrac{3}{2}k_BT$ becomes

$$
p(e) \approx e^{-N I(e)}, \qquad I(e) = \frac{3}{2}\left[\frac{e}{\bar e} - 1 - \ln\frac{e}{\bar e}\right]
$$

This is Cramér's theorem (Lecture 1.3) for the sum of $N$ independent kinetic energies. The rate function is zero at $e = \bar e$, and its curvature there, $3/2\bar e^2$, gives Gaussian fluctuations with $\sigma_E^2 = \tfrac{3}{2}N(k_BT)^2 = k_BT^2C_V$, the fluctuation formula of Lecture 3.1. For a mole of gas a deviation of the energy by one part in a million has a probability of order $e^{-10^{11}}$.
:::

### Molecules: rotation, vibration, electrons

A molecule moves as a whole, rotates, vibrates, and has electronic states. To a good approximation these energies add, so the partition function of one molecule is a product, the same factorization as for independent units.

:::{important} **Molecular partition function**

$$
z = z_{\rm trans}\,z_{\rm rot}\,z_{\rm vib}\,z_{\rm elec}
$$

$$
z_{\rm trans} = \frac{V}{\lambda^3}, \quad\ z_{\rm rot} = \frac{T}{\sigma\,\theta_{\rm rot}}, \quad\ z_{\rm vib} = \frac{1}{1 - e^{-\theta_{\rm vib}/T}}, \quad\ z_{\rm elec} = g_0
$$

- $\theta_{\rm rot} = \hbar^2/2Ik_B$: the rotational temperature of a linear molecule with moment of inertia $I$. The formula for $z_{\rm rot}$ holds for $T \gg \theta_{\rm rot}$.
- $\sigma$: the **symmetry number**, the number of rotations that map the molecule onto itself. It is 1 for HCl and CO, 2 for N$_2$ and CO$_2$.
- $\theta_{\rm vib} = \hbar\omega/k_B$: the vibrational temperature. Energies are measured from the ground vibrational level, so the zero-point energy is not in $z_{\rm vib}$.
- $g_0$: the degeneracy of the electronic ground state, 1 for most stable molecules, 3 for O$_2$, 2 for an atom with one unpaired electron. Excited electronic states are usually out of reach.
:::

:::{list-table} Characteristic temperatures of some diatomic molecules.
:header-rows: 1
:widths: 16 21 21 16 26

* - molecule
  - $\theta_{\rm rot}$ (K)
  - $\theta_{\rm vib}$ (K)
  - $\sigma$
  - $g_0$
* - H$_2$
  - 85.3
  - 6332
  - 2
  - 1
* - HCl
  - 15.0
  - 4227
  - 1
  - 1
* - N$_2$
  - 2.88
  - 3374
  - 2
  - 1
* - CO
  - 2.77
  - 3103
  - 1
  - 1
* - O$_2$
  - 2.07
  - 2256
  - 2
  - 3
* - I$_2$
  - 0.054
  - 308
  - 2
  - 1
:::

The three scales are far apart. Translation is classical at any temperature where there is a gas, rotation above a few kelvin, and vibration only above thousands of kelvin. The heat capacity of a diatomic gas therefore climbs in steps.

```{code-cell} python
:tags: [hide-input]
# fig: gas_cv_steps
def rotor_heat_capacity(T, theta):                      # c / k_B of a rigid linear rotor, by direct sum over J
    J = np.arange(0, 400)[:, None]; e = J * (J + 1) * theta
    w = (2 * J + 1) * np.exp(-e / T); w = w / w.sum(axis=0)
    return ((w * e**2).sum(axis=0) - (w * e).sum(axis=0)**2) / T**2

T = np.logspace(-0.6, 4.3, 500)
c_rot = rotor_heat_capacity(T, 2.77)
c_vib = (3103 / T)**2 * np.exp(-3103 / T) / np.expm1(-3103 / T)**2      # one oscillator, Lecture 3.2
fig, ax = plt.subplots(figsize=(8.4, 3.8))
ax.fill_between(T, 0, 1.5, color=TEAL, alpha=0.30, lw=0); ax.fill_between(T, 1.5, 1.5 + c_rot, color=ORANGE, alpha=0.35, lw=0)
ax.fill_between(T, 1.5 + c_rot, 1.5 + c_rot + c_vib, color=PURPLE, alpha=0.35, lw=0)
ax.plot(T, 1.5 + c_rot + c_vib, color="black", lw=2)
ax.axvline(298, color=GRAY, lw=1.2, ls=":"); ax.text(330, 0.15, "298 K", fontsize=12)
ax.text(1.2, 0.72, "translation", fontsize=13); ax.text(25, 1.92, "rotation", fontsize=13); ax.text(3500, 2.75, "vibration", fontsize=13)
for x, name in [(2.77, r"$\theta_{\rm rot}$"), (3103, r"$\theta_{\rm vib}$")]:
    ax.annotate(name, xy=(x, 0), xytext=(x, -0.62), ha="center", fontsize=13, annotation_clip=False,
                arrowprops=dict(arrowstyle="->", color="black", lw=1.2))
ax.set_xscale("log"); ax.set_xlim(T[0], T[-1]); ax.set_ylim(0, 3.9); ax.set_yticks([0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5])
ax.set_xlabel("temperature (K)", labelpad=14); ax.set_ylabel("heat capacity, $C_V/R$")
plt.show()
```

Fig. The heat capacity $C_V$ of a diatomic gas against temperature on a logarithmic scale, computed from the levels of CO ($\theta_{\rm rot} = 2.77$ K, $\theta_{\rm vib} = 3103$ K). The shaded bands are the contributions of translation, rotation and vibration.

- **Three plateaus:** $\tfrac{3}{2}R$, $\tfrac{5}{2}R$ and $\tfrac{7}{2}R$, each reached when the temperature passes a characteristic temperature.
- **Room temperature sits on the middle plateau** for nearly all diatomic gases: rotation is classical and vibration is frozen.
- **The rotational step overshoots slightly**, a mark of levels whose spacing grows with $J$.

The widget of Lecture 3.2 shows the rotational ladder. Its levels $J$ have degeneracy $2J + 1$, so the most populated level is not the lowest one.

```{anywidget} ../widgets/boltzmann_levels.mjs
{"system": "rotor", "T": 5}
```

- **Raise the temperature** and the peak of the populations moves up the ladder, near $J \approx \sqrt{T/2\theta_{\rm rot}}$.
- **The heat capacity** levels off at $k_B$, two quadratic terms.
- **Switch to the particle in a box:** its plateau is $\tfrac{1}{2}k_B$, one quadratic term.

:::{note} **Example: the entropy of nitrogen from spectroscopy**

Compute the standard molar entropy of N$_2$ at 298 K from its mass, $\theta_{\rm rot} = 2.88$ K and $\theta_{\rm vib} = 3374$ K. The calorimetric value is 191.6 J/(mol K).

**Solution.** The entropies of the separate motions add, because $\ln z$ is a sum.

- **Translation:** the Sackur-Tetrode equation with $\lambda = 19.1$ pm gives $S_{\rm trans} = R[\ln(5.9\times 10^{6}) + 2.5] = 150.4$ J/(mol K).
- **Rotation:** from $z_{\rm rot} = T/\sigma\theta_{\rm rot} = 298/(2\times 2.88) = 51.8$, the entropy is $S_{\rm rot} = R[\ln z_{\rm rot} + 1] = 8.314\times 4.95 = 41.1$ J/(mol K).
- **Vibration:** frozen, $S_{\rm vib} = 0.001$ J/(mol K).
- **Electrons:** $g_0 = 1$, nothing.

The total is 191.5 J/(mol K), within 0.1 of the calorimetric value. Without the symmetry number the result would be too high by $R\ln 2 = 5.8$ J/(mol K).
:::

:::{tip} **Going further: the rotational sum and the symmetry number**
:class: dropdown

**The sum.** A linear rigid rotor has levels $\varepsilon_J = J(J + 1)\,k_B\theta_{\rm rot}$ with degeneracy $2J + 1$:

$$
z_{\rm rot} = \sum_{J=0}^{\infty}(2J + 1)\,e^{-J(J+1)\theta_{\rm rot}/T}
$$

For $T \gg \theta_{\rm rot}$ many levels contribute and the sum becomes an integral. With $u = J(J + 1)$, $du = (2J + 1)\,dJ$:

$$
z_{\rm rot} \approx \int_0^\infty e^{-u\theta_{\rm rot}/T}\,du = \frac{T}{\theta_{\rm rot}}
$$

The first correction is $z_{\rm rot} = (T/\theta_{\rm rot})(1 + \theta_{\rm rot}/3T + \dots)$, below 2% at room temperature for every molecule in the table except H$_2$.

**The classical route.** The phase space integral over the two angles of the molecular axis and their momenta gives the same $T/\theta_{\rm rot}$, with two quadratic terms and so $k_BT$ of energy.

**The symmetry number.** For N$_2$ the orientations $(\theta, \phi)$ and its opposite are the same configuration, because the two nuclei are identical. The classical integral counts every configuration twice, and dividing by $\sigma = 2$ corrects it. This is the factor $N!$ again, now for identical nuclei inside one molecule. In quantum mechanics the exchange symmetry of the nuclei allows only even $J$ or only odd $J$ for a given nuclear spin state, which halves the sum. For a nonlinear molecule $\sigma$ counts the rotations that carry it into itself: 2 for water, 3 for ammonia, 12 for methane and for benzene.

**Low temperatures.** When $T$ is not much larger than $\theta_{\rm rot}$, as for H$_2$ below room temperature, the sum must be done level by level and the even and odd $J$ treated separately. They are the two forms of hydrogen, para and ortho.
:::

### Chemical equilibrium from partition functions

A mixture of ideal gases has $Z = \prod_i z_i^{N_i}/N_i!$, one factor for each species $i$. Differentiating $F = -k_BT\ln Z$ with respect to $N_i$ gives the chemical potential of a species in terms of its molecular partition function:

$$
\mu_i = -k_BT\ln\frac{z_i}{N_i}
$$

For atoms this is the $k_BT\ln(n\lambda^3)$ found above. Lecture 2.3 showed that a reaction is at equilibrium when $\sum_i\nu_i\mu_i = 0$, with the stoichiometric numbers $\nu_i$ positive for products and negative for reactants. Substituting $\mu_i$ gives the law of mass action, with a formula for its constant.

:::{important} **Equilibrium constant**

$$
K_c = \prod_i n_i^{\nu_i} = \prod_i\left(\frac{z_i}{V}\right)^{\nu_i}e^{-\Delta E_0/k_BT}
$$

- $n_i = N_i/V$: the number density of species $i$ at equilibrium. $\nu_i$: its stoichiometric number.
- $z_i/V$: the partition function of one molecule per unit volume, with energies measured from the molecule's own ground state. It depends only on $T$.
- $\Delta E_0$: the energy of the products minus that of the reactants, all in their ground states: the reaction energy at $T = 0$.
- The Boltzmann factor favors the side of lower energy. The partition functions favor the side with more accessible states, more entropy.
:::

For pressures in place of densities, $K_p = K_c\,(k_BT/p^\circ)^{\Delta\nu}$ with $\Delta\nu = \sum_i\nu_i$. This $K_p$ is the $e^{-\Delta G^\circ/RT}$ of Lecture 2.3, so the standard free energy of any gas reaction can be computed from spectroscopic data.

:::{note} **Example: scrambling hydrogen and deuterium**

Find the equilibrium constant of H$_2$ + D$_2$ $\rightleftharpoons$ 2 HD at 298 K. The rotational temperatures are 85.3, 42.7 and 64.0 K and the vibrational temperatures 6332, 4477 and 5484 K, for H$_2$, D$_2$ and HD.

**Solution.** $K = z_{\rm HD}^2/(z_{\rm H_2}z_{\rm D_2})\;e^{-\Delta E_0/k_BT}$, and the volume cancels. Take the motions one at a time.

- **Translation:** $z \propto m^{3/2}$, so the ratio is $\left(3^2/(2\times 4)\right)^{3/2} = 1.19$.
- **Rotation:** $z \propto 1/\sigma\theta_{\rm rot}$, so the ratio is $\dfrac{\sigma_{\rm H_2}\sigma_{\rm D_2}}{\sigma_{\rm HD}^2}\cdot\dfrac{\theta_{\rm H_2}\theta_{\rm D_2}}{\theta_{\rm HD}^2} = 4\times\dfrac{85.3\times 42.7}{64.0^2} = 3.56$.
- **Vibration:** all three are frozen, ratio 1.
- **Ground states:** the three molecules have the same electronic energy but different zero-point energies $\tfrac{1}{2}k_B\theta_{\rm vib}$: $\Delta E_0/k_B = \tfrac{1}{2}(2\times 5484 - 6332 - 4477) = 79$ K, and $e^{-79/298} = 0.77$.

$$
K = 1.19\times 3.56\times 0.77 = 3.26
$$

Measured values are close to 3.3. Most of it is the factor 4 from the symmetry numbers: an HD molecule can be made in two ways, H-D and D-H, and the homonuclear ones in one. A little is lost to the zero-point energy, which is lower when the heavy atoms are together in D$_2$.
:::

```{code-cell} python
:tags: [hide-input]
# fig: gas_equilibrium
def z_rotor(T, theta, sigma):
    J = np.arange(0, 300)[:, None]
    return ((2 * J + 1) * np.exp(-J * (J + 1) * theta / T)).sum(axis=0) / sigma

T = np.linspace(60, 2000, 400)
rot = {"H2": (85.3, 2), "D2": (42.65, 2), "HD": (63.98, 1)}; vib = {"H2": 6332.0, "D2": 4477.4, "HD": 5483.7}
z_int = {k: z_rotor(T, *rot[k]) / (1 - np.exp(-vib[k] / T)) for k in rot}
K_exchange = 1.125**1.5 * z_int["HD"]**2 / (z_int["H2"] * z_int["D2"]) * np.exp(-0.5 * (2 * vib["HD"] - vib["H2"] - vib["D2"]) / T)

fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"wspace": 0.3})
ax.plot(T, K_exchange, color=TEAL); ax.axhline(4, color=GRAY, lw=1.2, ls="--")
ax.plot(298, 3.26, "o", color=ORANGE, ms=8, mec="black", mew=1); ax.text(360, 3.05, "298 K: 3.26", fontsize=12.5)
ax.text(1950, 4.07, "4, from symmetry numbers", fontsize=12.5, ha="right")
ax.set_xlabel("temperature (K)"); ax.set_ylabel(r"$K$ of H$_2$ + D$_2$ $\rightleftharpoons$ 2 HD"); ax.set_xlim(0, 2000); ax.set_ylim(1.5, 4.5)

T2 = np.linspace(400, 2200, 400)                                   # I2 = 2 I, from D0 = 148.8 kJ/mol, theta_rot, theta_vib, g = 4
Kc = (4 / wavelength(126.90, T2)**3)**2 / (T2 / (2 * 0.0537) / (1 - np.exp(-308 / T2)) / wavelength(253.81, T2)**3) * np.exp(-17898 / T2)
Kp = Kc * kB * T2 / 1e5
alpha = np.sqrt(Kp / (4 + Kp))                                     # degree of dissociation at a total pressure of 1 bar
bx.plot(T2, alpha, color=CARDINAL)
bx.plot(1000, np.interp(1000, T2, alpha), "o", color=ORANGE, ms=8, mec="black", mew=1); bx.text(1030, 0.07, "1000 K: 3%", fontsize=12.5)
bx.set_xlabel("temperature (K)"); bx.set_ylabel(r"fraction of I$_2$ dissociated"); bx.set_xlim(400, 2200); bx.set_ylim(0, 1.03)
plt.show()
```

Fig. Two equilibria computed from molecular partition functions. Left: the equilibrium constant of the exchange H$_2$ + D$_2$ $\rightleftharpoons$ 2 HD. Right: the fraction of I$_2$ dissociated into atoms at a total pressure of 1 bar.

- **The exchange is ruled by counting.** $K$ approaches 4 at high temperature, where the small difference in zero-point energy no longer matters.
- **The dissociation is energy against entropy.** Breaking the bond costs 149 kJ/mol, 18 times $RT$ at 1000 K, yet two atoms have far more translational states than one molecule.
- **Entropy wins at high temperature:** above about 1500 K iodine vapor is mostly atoms.

:::{tip} **Going further: equilibrium as the most probable composition**
:class: dropdown

Take the simplest reaction, A $\rightleftharpoons$ B, with $N$ molecules in all. A composition with $N_B$ molecules of B has the partition function

$$
Z(N_B) = \frac{z_A^{N - N_B}}{(N - N_B)!}\,\frac{z_B^{N_B}}{N_B!}
$$

and the full partition function is the sum over all compositions, which the binomial theorem evaluates:

$$
Z = \sum_{N_B = 0}^{N}Z(N_B) = \frac{(z_A + z_B)^N}{N!}
$$

The probability of a composition is $Z(N_B)/Z$, a binomial distribution: each molecule is B with probability $p = z_B/(z_A + z_B)$, independently of the others. A molecule at equilibrium is a biased coin.

- **The mean** is $\langle N_B\rangle/\langle N_A\rangle = z_B/z_A$, the equilibrium constant of the box above.
- **The fluctuations** are $\sigma_{N_B} = \sqrt{Np(1 - p)}$, a fraction $1/\sqrt{N}$ of the total. Composition fluctuations are invisible in a flask and large in a bacterium that holds a few dozen copies of a protein.
- **The rare events** follow Lecture 1.3: the fraction $x = N_B/N$ has $p(x) \approx e^{-NI(x)}$, where the rate function is the relative entropy of Lecture 1.4,

$$
I(x) = x\ln\frac{x}{p} + (1 - x)\ln\frac{1 - x}{1 - p}
$$

So $F(x) = -k_BT\ln Z(N_B) = F_{\min} + Nk_BT\,I(x)$ is the free energy of a mixture held at composition $x$, the curve of free energy against the extent of reaction in Lecture 2.3. Its minimum is the equilibrium composition, and its curvature gives the fluctuations. The equilibrium constant is the law of large numbers for a reacting mixture.
:::

### Summary

:::{list-table}
:header-rows: 1
:widths: 22 38 40

* - idea
  - key equation
  - what it says
* - classical $Z$
  - $Z = \dfrac{1}{N!\,h^{3N}}\displaystyle\int e^{-\beta H}\,d^{3N}p\,d^{3N}x$
  - one state per $h$ of phase space
* - Maxwell-Boltzmann
  - $f(v) \propto v^2e^{-mv^2/2k_BT}$
  - speeds depend only on $m$ and $T$
* - equipartition
  - $\langle a\,q^2\rangle = \tfrac{1}{2}k_BT$
  - every classical quadratic term holds the same energy
* - translation
  - $z = V/\lambda^3, \quad \lambda = h/\sqrt{2\pi mk_BT}$
  - classical when $n\lambda^3 \ll 1$
* - ideal gas
  - $Z = z^N/N!$
  - identical molecules are counted once
* - entropy and $\mu$
  - $S = Nk_B\left[\ln\dfrac{V}{N\lambda^3} + \dfrac{5}{2}\right], \quad \mu = k_BT\ln(n\lambda^3)$
  - absolute entropy from the mass and $h$
* - molecule
  - $z = z_{\rm trans}\,z_{\rm rot}\,z_{\rm vib}\,z_{\rm elec}$
  - each motion has its own $\theta$
* - equilibrium
  - $K_c = \prod_i (z_i/V)^{\nu_i}\,e^{-\Delta E_0/k_BT}$
  - constants from spectroscopy
:::

In all of this the number of molecules was fixed. Lecture 3.4 opens the system: molecules come and go, and the chemical potential takes the role that temperature played for energy.

### Problems

Problems 1 to 5 come with worked solutions. Problems 6 to 8 are for class and homework, without solutions.

#### Problem 1: Fast molecules

(a) Show from the Maxwell-Boltzmann distribution that the fraction of molecules with a speed above $v_0$ is $\operatorname{erfc}(u) + (2/\sqrt{\pi})\,u\,e^{-u^2}$, with $u = v_0/v_{\rm mp}$. (b) What fraction of N$_2$ molecules at 298 K moves faster than 1000 m/s? (c) By what factor is the mean speed of helium larger than that of nitrogen at the same temperature?

:::{admonition} **Solution**
:class: dropdown solution

(a) With $s = v/v_{\rm mp}$ the distribution is $f\,dv = (4/\sqrt{\pi})\,s^2e^{-s^2}\,ds$. Integrating by parts with $s\cdot se^{-s^2}$:

$$
\begin{aligned}
\frac{4}{\sqrt{\pi}}\int_u^\infty s^2e^{-s^2}\,ds &= \frac{4}{\sqrt{\pi}}\left[\frac{u}{2}e^{-u^2} + \frac{1}{2}\int_u^\infty e^{-s^2}\,ds\right] \\
&= \frac{2}{\sqrt{\pi}}\,u\,e^{-u^2} + \operatorname{erfc}(u)
\end{aligned}
$$

(b) $v_{\rm mp} = 421$ m/s, so $u = 2.38$. Then $\operatorname{erfc}(2.38) = 0.0008$ and $(2/\sqrt{\pi})\times 2.38\times e^{-5.65} = 0.0094$: the fraction is 0.010, one molecule in a hundred.

(c) $\langle v\rangle \propto 1/\sqrt{m}$, so the factor is $\sqrt{28.01/4.003} = 2.65$: 1256 m/s against 475 m/s. Light gases escape from a planet's atmosphere first, because their fast tail reaches the escape velocity.
:::

#### Problem 2: Classical or quantum?

Evaluate $n\lambda^3$ and decide whether classical statistics applies: (a) liquid helium at 4.2 K, density 125 kg/m$^3$; (b) the conduction electrons of copper at 300 K, $8.5\times 10^{28}$ per m$^3$; (c) Why do the electrons fail the test so badly?

:::{admonition} **Solution**
:class: dropdown solution

(a) $\lambda = h/\sqrt{2\pi mk_BT}$ with $m = 6.65\times 10^{-27}$ kg and $T = 4.2$ K gives $\lambda = 0.43$ nm. The number density is $125/(6.65\times 10^{-27}) = 1.9\times 10^{28}$ m$^{-3}$, so $n\lambda^3 = 1.5$. The condition $n\lambda^3 \ll 1$ fails: liquid helium is a quantum liquid, and it becomes superfluid at 2.2 K.

(b) For an electron, $m = 9.11\times 10^{-31}$ kg, $\lambda = 4.3$ nm at 300 K, and $n\lambda^3 = 8.5\times 10^{28}\times(4.3\times 10^{-9})^3 = 6800$. Classical statistics fails completely.

(c) $\lambda \propto 1/\sqrt{m}$. The electron is 7300 times lighter than a helium atom, so its thermal wavelength is 85 times longer at the same temperature, and the electrons in a metal are also dense. Electrons in metals are quantum at every temperature at which the metal exists (Appendix C1).
:::

#### Problem 3: The missing entropy of carbon monoxide

For CO, $M = 28.01$ g/mol, $\theta_{\rm rot} = 2.77$ K, $\theta_{\rm vib} = 3103$ K. (a) Compute the standard molar entropy at 298 K. (b) Calorimetry, starting from the crystal near 0 K, gives about 193 J/(mol K). Explain the difference.

:::{admonition} **Solution**
:class: dropdown solution

(a) Translation: the mass is nearly that of N$_2$, so $S_{\rm trans} = 150.4$ J/(mol K). Rotation: $\sigma = 1$, $z_{\rm rot} = 298/2.77 = 108$, $S_{\rm rot} = R[\ln 108 + 1] = 47.2$ J/(mol K). Vibration: 0.003. The total is 197.6 J/(mol K).

(b) The spectroscopic entropy is larger by about 4 to 5 J/(mol K). Calorimetry measures the entropy difference between the gas and the crystal at the lowest temperature reached, and assumes that the crystal there has zero entropy. But CO is nearly symmetric, and each molecule can sit in the crystal as CO or as OC with almost the same energy. The crystal freezes with the orientations disordered, and its **residual entropy** would be $R\ln 2 = 5.8$ J/(mol K) if the two were chosen at random. The calorimetric value misses it. The partition function counts all the states of the gas and gives the true entropy. N$_2$ has no such disorder, and for it the two methods agree.
:::

#### Problem 4: Iodine atoms

For the dissociation I$_2$ $\rightleftharpoons$ 2 I, the bond energy of I$_2$ from its ground state is $D_0 = 148.8$ kJ/mol, with $\theta_{\rm rot} = 0.0537$ K and $\theta_{\rm vib} = 308$ K. The ground state of the iodine atom has $g_0 = 4$. (a) Compute $K_c$ and $K_p$ at 1000 K. (b) Find the fraction of I$_2$ dissociated at a total pressure of 1 bar. (c) Thermochemical tables give $K_p = 3.2\times 10^{-3}$. Compare.

:::{admonition} **Solution**
:class: dropdown solution

(a) Here $\Delta E_0 = +D_0$, and $D_0/RT = 148800/8314 = 17.9$, so $e^{-\Delta E_0/k_BT} = 1.7\times 10^{-8}$.

Atom: $\lambda_{\rm I} = 4.90$ pm at 1000 K, so $z_{\rm I}/V = g_0/\lambda^3 = 4/(4.90\times 10^{-12})^3 = 3.4\times 10^{34}$ m$^{-3}$.

Molecule: $\lambda_{\rm I_2} = 3.47$ pm, $z_{\rm rot} = 1000/(2\times 0.0537) = 9310$, $z_{\rm vib} = 1/(1 - e^{-0.308}) = 3.77$, so $z_{\rm I_2}/V = 9310\times 3.77/(3.47\times 10^{-12})^3 = 8.4\times 10^{38}$ m$^{-3}$.

$$
K_c = \frac{(3.4\times 10^{34})^2}{8.4\times 10^{38}}\times 1.7\times 10^{-8} = 2.3\times 10^{22}\ \text{m}^{-3}
$$

$$
K_p = K_c\,\frac{k_BT}{p^\circ} = 2.3\times 10^{22}\times\frac{1.38\times 10^{-20}}{10^{5}} = 3.2\times 10^{-3}
$$

(b) With a fraction $\alpha$ dissociated at total pressure $p$, $K_p = 4\alpha^2p/[(1 - \alpha^2)p^\circ]$, so $\alpha = \sqrt{K_p/(4 + K_p)} = 0.028$: about 3%.

(c) The two agree. The ratio of partition functions is $1.4\times 10^{30}$ m$^{-3}$: two atoms have so many more translational states than one molecule that dissociation is noticeable although the Boltzmann factor is $10^{-8}$.
:::

#### Problem 5: The most populated rotational level

(a) Show that the most populated rotational level of a linear molecule is near $J_{\max} = \sqrt{T/2\theta_{\rm rot}} - \tfrac{1}{2}$. (b) Find $J_{\max}$ for CO at 298 K and the fraction of molecules in that level. (c) What does this say about the infrared spectrum of CO?

:::{admonition} **Solution**
:class: dropdown solution

(a) The population is $p_J \propto (2J + 1)\,e^{-J(J+1)\theta_{\rm rot}/T}$. Treating $J$ as continuous and setting the derivative to zero: $2 - (2J + 1)^2\theta_{\rm rot}/T = 0$, so $2J + 1 = \sqrt{2T/\theta_{\rm rot}}$.

(b) $\sqrt{298/(2\times 2.77)} - 0.5 = 6.8$, so the level $J = 7$. Its population is $15\,e^{-56\times 2.77/298}/z_{\rm rot} = 15\times 0.594/108 = 0.083$, about 8% of the molecules.

(c) Each line of the vibration-rotation band starts from one level $J$, and its intensity follows the population. The band has two branches of lines whose intensities rise to a maximum near $J = 7$ and fall off: the degeneracy $2J + 1$ wins at low $J$ and the Boltzmann factor at high $J$. The position of the maximum is a thermometer, used for flames and for interstellar clouds.
:::

#### Problem 6: The heat capacity of carbon dioxide

CO$_2$ is linear, with vibrations at 667 cm$^{-1}$ (a bend, doubly degenerate), 1388 cm$^{-1}$ and 2349 cm$^{-1}$. (a) What would equipartition predict for $C_V$ if all motions were classical? (b) Compute $C_V$ at 298 K, treating translation and rotation as classical and each vibration with the formula of Lecture 3.2. Compare with the measured value, 28.8 J/(mol K). (c) Which vibration matters, and why does that make CO$_2$ a greenhouse gas of interest at the temperature of the Earth's surface? (d) Repeat for water vapor, a nonlinear molecule with three rotational terms and vibrations at 1595, 3657 and 3756 cm$^{-1}$.

#### Problem 7: Hydrogen iodide

For H$_2$ + I$_2$ $\rightleftharpoons$ 2 HI use the table of this lecture and, for HI, $\theta_{\rm rot} = 9.25$ K, $\theta_{\rm vib} = 3266$ K and $\sigma = 1$. The bond energies $D_0$ are 432.1 kJ/mol for H$_2$, 148.8 for I$_2$ and 294.7 for HI. (a) Find $\Delta E_0$. (b) Compute $K$ at 700 K as a product of four factors: translation, rotation, vibration and the Boltzmann factor. (c) Which factor contributes most, and which side does each favor? (d) The measured value is about 55. Name two approximations that could account for the difference.

#### Problem 8: Project: the heat capacity of a diatomic gas, level by level

(a) Write a function that sums $z_{\rm rot}$ over $J$ numerically and returns the rotational energy and heat capacity at a given $T/\theta_{\rm rot}$. Reproduce the overshoot of the rotational step and find its height and position. (b) Add the vibration and plot $C_V/R$ for HCl and for I$_2$ from 1 K to 5000 K. (c) Hydrogen needs more care: sum over even $J$ only (para) and odd $J$ only (ortho), and combine them with weights 1/4 and 3/4. Compare the heat capacity of this mixture between 50 K and 300 K with that of a gas in which all $J$ are summed together. (d) Look up the measured heat capacity of H$_2$ at low temperature and decide which model describes it.
