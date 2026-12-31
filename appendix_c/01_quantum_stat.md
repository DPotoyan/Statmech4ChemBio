---
kernelspec:
  name: python3
  display_name: Python 3
---

# C1. Quantum Statistics

[Slides for this lecture](https://dpotoyan.github.io/Statmech4ChemBio/slides/appendix_c/01_quantum_stat.html)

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

This lecture is optional and can be read after Module 3. The rest of the course uses only the classical limit that it ends with.

:::{note} **What you need to know**

- Identical particles cannot be labeled. A microstate is a set of **occupation numbers** of the one-particle levels: any number for **bosons**, 0 or 1 for **fermions**.
- In the grand canonical ensemble the levels are independent, and the mean occupation is $1/(e^{\beta(\varepsilon - \mu)} \mp 1)$: the **Bose-Einstein** and **Fermi-Dirac** distributions.
- Both reduce to the Boltzmann factor when every level holds much less than one particle, which is the condition $n\lambda^3 \ll 1$ of Lecture 3.3.
- Sums over levels become integrals over the **density of states** $g(\varepsilon)$.
- Bosons with $\mu = 0$ give **Planck's law** for radiation and the **Debye** $T^3$ heat capacity of solids.
- Fermions fill the levels up to the **Fermi energy**. In a metal only the electrons within $k_BT$ of it can take up heat.

:::

### Where the classical gas fails

Lecture 3.3 found that a gas is classical when $n\lambda^3 \ll 1$: the thermal wavelength $\lambda = h/\sqrt{2\pi mk_BT}$ is much shorter than the distance between molecules. For nitrogen in air the number is $2\times 10^{-7}$. The conduction electrons of copper are more than a thousand times lighter than any atom and as dense as a solid, and for them $n\lambda^3 = 6800$ at room temperature. [Appendix A7](../appendix_a/a7_quantum.md) derives the classical limit and the first effect of exchange from the trace over quantum states.

The classical prediction for those electrons fails by a wide margin. Equipartition gives each one $\tfrac32 k_B$ of heat capacity, which would add $\tfrac32 R = 12.5$ J/(mol K) to the $3R$ of the lattice. The measured electronic heat capacity of copper at 300 K is 0.2 J/(mol K), sixty times smaller.

```{code-cell} python
:tags: [hide-input]
# fig: qs_regimes
h, kB, amu, m_e, N_A, c_light, eV = 6.62607e-34, 1.380649e-23, 1.66054e-27, 9.10938e-31, 6.02214e23, 2.99792e8, 1.602177e-19
hbar = h / (2 * np.pi)
wavelength = lambda m, T: h / np.sqrt(2 * np.pi * m * kB * T)       # thermal de Broglie wavelength

T = np.logspace(0, 3.5, 300)
fig, ax = plt.subplots(figsize=(7.4, 4.0))
ax.axhspan(1, 1e7, color=GRAY, alpha=0.14, lw=0)
for name, m, n, col, (tx, ty) in [("electrons in copper", m_e, 8.47e28, CARDINAL, (1.3, 1.2e5)),
                                  (r"liquid $^4$He", 4.0026 * amu, 1.88e28, PURPLE, (150, 0.06)),
                                  ("liquid water", 18.015 * amu, 3.33e28, TEAL, (10, 1.5e-3)),
                                  (r"N$_2$ at the density of air", 28.013 * amu, 2.46e25, ORANGE, (1.3, 6e-7))]:
    ax.loglog(T, n * wavelength(m, T)**3, color=col); ax.text(tx, ty, name, color=col, fontsize=12)
ax.axhline(1, color=GRAY, lw=1.2, ls=":")
ax.text(2800, 30, "quantum", color="k", ha="right", fontsize=12); ax.text(2800, 0.012, "classical", color="k", ha="right", fontsize=12)
ax.set_xlabel("temperature (K)"); ax.set_ylabel(r"$n\lambda^3$"); ax.set_xlim(1, 3162); ax.set_ylim(1e-9, 1e7)
plt.show()
```

Fig. The degeneracy parameter $n\lambda^3$ against temperature for four systems, each at a fixed number density. The classical gas of Lecture 3.3 requires values far below 1 (white region).

- **Molecules are classical.** For a gas at room temperature $n\lambda^3$ is below $10^{-6}$, and even for liquid water it is below $10^{-3}$.
- **Light, cold or dense particles are not.** Helium crosses the line near 5 K, and the electrons of a metal are above it at every temperature at which the metal is solid.
- **Above the line the factor $1/N!$ of Lecture 3.3 is no longer enough.** The particles must be counted as quantum mechanics counts them.

### Occupation numbers

Take particles that do not interact, with one-particle levels of energies $\varepsilon_1, \varepsilon_2, \dots$ The particles are identical, so a microstate cannot say which particle is in which level. It can only say how many are in each.

:::{important} **Microstates of identical particles**

$$
\text{microstate} = \{n_1, n_2, \dots\}, \qquad N = \sum_i n_i, \qquad E = \sum_i n_i\varepsilon_i
$$

- $n_i$: the **occupation number** of level $i$, the number of particles in it. $\varepsilon_i$: the energy of the level.
- **Bosons**: $n_i = 0, 1, 2, \dots$ Particles of integer spin: photons, phonons, $^4$He atoms.
- **Fermions**: $n_i = 0$ or $1$, the Pauli exclusion principle. Particles of half-integer spin: electrons, protons, $^3$He atoms.
:::

:::{note} **Example: two particles in three states**

Two identical particles share three one-particle states. Count the microstates for distinguishable particles, for bosons, for fermions, and with the classical correction $1/N!$.

**Solution.** Distinguishable particles have $3^2 = 9$ microstates. For bosons a microstate is a way to put 2 particles in 3 states with repetition allowed, $\binom{4}{2} = 6$: three with the particles in different states and three with both in the same one. Fermions cannot share a state, which leaves $\binom{3}{2} = 3$. The classical count is $9/2! = 4.5$.

The classical number is not an integer, and it lies between the two true counts. Dividing by $N!$ treats every microstate as if its particles were in different states. That is nearly true when the states far outnumber the particles: for 2 particles in 1000 states the counts are 500 500 for bosons, 499 500 for fermions and 500 000 classically.
:::

### The Bose-Einstein and Fermi-Dirac distributions

In the canonical ensemble the condition $\sum_i n_i = N$ ties the occupation numbers together. In the grand canonical ensemble of Lecture 3.4 the number of particles is free, and the weight of a microstate is a product over levels, $e^{-\beta(E - \mu N)} = \prod_i e^{-\beta(\varepsilon_i - \mu)n_i}$. The grand partition function then factorizes, as it did for independent adsorption sites:

$$
\Xi = \prod_i \xi_i, \qquad \xi_i = \sum_{n} e^{-\beta(\varepsilon_i - \mu)n}
$$

Each level is a small open system of its own. For fermions the sum has two terms, and it is the one-site sum of the Langmuir isotherm. For bosons it is a geometric series. The mean occupation is $\langle n_i\rangle = \partial\ln\xi_i/\partial(\beta\mu)$.

:::{important} **Bose-Einstein and Fermi-Dirac distributions**

$$
\langle n_i\rangle = \frac{1}{e^{\beta(\varepsilon_i - \mu)} \mp 1}, \qquad \xi_i = \left(1 \mp e^{-\beta(\varepsilon_i - \mu)}\right)^{\mp 1}
$$

- Upper sign: bosons, the **Bose-Einstein** distribution. Lower sign: fermions, the **Fermi-Dirac** distribution.
- $\mu$: the chemical potential, fixed by the total number of particles, $\sum_i\langle n_i\rangle = N$.
- For bosons $\mu$ must lie below the lowest level, or its occupation would be negative.
- For fermions $\langle n_i\rangle \le 1$, and a level at $\varepsilon_i = \mu$ is half full.
:::

```{code-cell} python
:tags: [hide-input]
# fig: qs_distributions
n_BE = lambda x: 1 / np.expm1(x)                 # bosons, x = beta (eps - mu) > 0
n_FD = lambda x: 1 / (np.exp(x) + 1)             # fermions
n_MB = lambda x: np.exp(-x)                      # classical limit

fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.4, 3.8), gridspec_kw={"wspace": 0.3})
x = np.linspace(-3, 6, 500); xb = x[x > 0.02]
ax.plot(xb, n_BE(xb), color=CARDINAL); ax.plot(x, n_FD(x), color=TEAL); ax.plot(x, n_MB(x), color=ORANGE, ls="--")
ax.axhline(1, color=GRAY, lw=1.0, ls=":", zorder=0)
ax.text(0.75, 2.2, "Bose-Einstein", color=CARDINAL, fontsize=12); ax.text(-2.9, 0.32, "Fermi-Dirac", color=TEAL, fontsize=12)
ax.text(-2.9, 1.6, "Boltzmann", color=ORANGE, fontsize=12)
ax.set_xlabel(r"$(\varepsilon - \mu)/k_BT$"); ax.set_ylabel(r"mean occupation, $\langle n\rangle$"); ax.set_xlim(-3, 6); ax.set_ylim(0, 3)

e = np.linspace(0, 2, 600)
for t, col in [(0.01, "k"), (0.1, TEAL), (0.3, ORANGE), (1.0, CARDINAL)]:
    bx.plot(e, n_FD((e - 1) / t), color=col, label=f"{t:g}")
bx.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4, fontsize=12, title=r"$k_BT/\mu$", title_fontsize=12, columnspacing=1.2, handlelength=1.2)
bx.set_xlabel(r"level energy, $\varepsilon/\mu$"); bx.set_ylabel(r"mean occupation, $\langle n\rangle$"); bx.set_xlim(0, 2); bx.set_ylim(0, 1.05)
plt.show()
```

Fig. Left: the mean occupation of a level against its energy measured from the chemical potential, for bosons (red), fermions (teal) and the Boltzmann factor (orange, dashed). Right: the Fermi-Dirac distribution at four temperatures, with the chemical potential held fixed.

- **The three laws differ by one constant in the denominator**, and they merge where the occupation is small.
- **Bosons bunch.** The occupation exceeds the Boltzmann value and grows without limit as the level approaches $\mu$.
- **Fermions exclude.** The occupation stays below 1. At low temperature it is a step: levels below $\mu$ are full and levels above it are empty, with a transition a few $k_BT$ wide.

:::{note} **Example: one level, three answers**

Evaluate the three distributions at $(\varepsilon - \mu)/k_BT$ = 0.1, 1, 3 and 6.

**Solution.**

| $(\varepsilon - \mu)/k_BT$ | Bose-Einstein | Boltzmann | Fermi-Dirac |
|:-:|:-:|:-:|:-:|
| 0.1 | 9.51 | 0.905 | 0.475 |
| 1 | 0.582 | 0.368 | 0.269 |
| 3 | 0.0524 | 0.0498 | 0.0474 |
| 6 | 0.00248 | 0.00248 | 0.00247 |

Once a level is more than a few $k_BT$ above the chemical potential it holds much less than one particle, and it no longer matters what kind of particle it is. The differences grow as the occupation approaches 1.
:::

The widget below puts $N$ particles on a ladder of equally spaced levels and finds the chemical potential that makes the occupations add up to $N$. Lower the temperature with fermions selected and watch the lowest $N$ levels fill, one particle each. Switch to bosons and watch them collect in the ground level. Raise the temperature until the three statistics agree.

```{anywidget} ../widgets/quantum_occupation.mjs
{"stat": "fermi", "N": 6, "T": 1}
```

:::{tip} **Going further: the distributions from counting, and $\ln\Xi$ as a maximum**
:class: dropdown

The distributions can also be found the way Lecture 3.1 found the Boltzmann distribution, by counting. Group together $g$ levels of nearly the same energy $\varepsilon$, holding $ng$ particles, so that $n$ is the mean occupation of a level in the group. The number of ways to place the particles is

$$
\Omega_{\rm B} = \frac{(ng + g - 1)!}{(ng)!\,(g - 1)!}, \qquad \Omega_{\rm F} = \frac{g!}{(ng)!\,(g - ng)!}
$$

for bosons and for fermions. With Stirling's approximation the entropy $S = k_B\ln\Omega$ of the group is $k_B\,g\,s(n)$, with

$$
\begin{aligned}
s_{\rm B}(n) &= (1 + n)\ln(1 + n) - n\ln n \\
s_{\rm F}(n) &= -n\ln n - (1 - n)\ln(1 - n)
\end{aligned}
$$

The fermion entropy is the mixing entropy of full and empty levels. For $n \ll 1$ both reduce to $n - n\ln n$, which is the entropy of the classical count $g^{ng}/(ng)!$.

**A large deviation principle for the occupation.** In contact with a reservoir, the probability that the group has occupation $n$ is its number of microstates times the grand canonical weight:

$$
p(n) \propto \Omega\,e^{-\beta(\varepsilon - \mu)ng} = e^{\,g\,[\,s(n) - \beta(\varepsilon - \mu)n\,]}
$$

For large $g$ this is sharply peaked at the occupation that maximizes the exponent. Setting the derivative to zero gives $\ln[(1 + n)/n] = \beta(\varepsilon - \mu)$ for bosons and $\ln[(1 - n)/n] = \beta(\varepsilon - \mu)$ for fermions, which are the two distributions of the box.

**The partition function is the maximum.** The sum of $p(n)$ over all occupations is dominated by its largest term, so

$$
\ln\xi = \max_n\,[\,s(n) - \beta(\varepsilon - \mu)n\,]
$$

per level. Substituting the Bose-Einstein occupation gives $-\ln(1 - e^{-\beta(\varepsilon - \mu)})$, the geometric series, and the Fermi-Dirac occupation gives $\ln(1 + e^{-\beta(\varepsilon - \mu)})$. Summed over all levels, this says that $\Psi = -k_BT\ln\Xi$ is the minimum of $E - TS - \mu N$ over all occupations. It is the relation between $\Omega$, $Z$ and $F$ of Lecture 3.1 with the number of particles added: counting gives an entropy, the partition function is its Legendre transform, and the equilibrium distribution is where the exponent has its maximum.

**Fluctuations.** One more derivative gives the variance of the occupation of a single level, $\sigma_n^2 = \partial\langle n\rangle/\partial(\beta\mu) = \langle n\rangle(1 \pm \langle n\rangle)$. Classical particles would give the Poisson value $\langle n\rangle$. Bosons fluctuate more, which is the bunching of photons, and fermions less.
:::

### The classical limit

Both distributions reduce to the same expression when $e^{\beta(\varepsilon_i - \mu)} \gg 1$ for every level: the $\mp 1$ in the denominator can be dropped, and $\langle n_i\rangle = e^{\beta\mu}e^{-\beta\varepsilon_i}$. The occupations are proportional to the Boltzmann factor. Summing over the translational levels of a particle in a box gives $N = e^{\beta\mu}V/\lambda^3$, which is the chemical potential of the ideal gas found in Lecture 3.3.

:::{important} **Classical limit**

$$
\langle n_i\rangle \approx e^{\beta\mu}\,e^{-\beta\varepsilon_i} \ll 1 \qquad \text{when} \qquad e^{\beta\mu} = n\lambda^3 \ll 1
$$

- $n = N/V$: the number density. $\lambda = h/\sqrt{2\pi mk_BT}$: the thermal wavelength.
- $n\lambda^3$: the number of particles in a volume $\lambda^3$, and the largest occupation of any level.
- When it is small, bosons and fermions both follow **Maxwell-Boltzmann** statistics, and $Z = z^N/N!$ is exact enough.
:::

Quantum statistics matters for particles that are **light**, **cold** or **dense**. For atoms and molecules under the conditions of chemistry and biology none of the three holds.

:::{note} **Example: electrons that are classical and electrons that are not**

Find $n\lambda^3$ at 300 K for the conduction electrons of copper, $n = 8.5\times 10^{28}$ m$^{-3}$, and of lightly doped silicon, $n = 10^{22}$ m$^{-3}$.

**Solution.** The thermal wavelength of an electron at 300 K is

$$
\lambda = \frac{h}{\sqrt{2\pi m_ek_BT}} = \frac{6.63\times 10^{-34}}{\sqrt{2\pi\times 9.11\times 10^{-31}\times 4.14\times 10^{-21}}} = 4.3\ \text{nm}
$$

so $\lambda^3 = 8.0\times 10^{-26}$ m$^3$. For copper $n\lambda^3 = 6800$, deep in the quantum regime. For the semiconductor $n\lambda^3 = 8\times 10^{-4}$: its electrons are a classical gas, and the Boltzmann factor describes them well. The particle is the same in both, and the density decides.
:::

### The density of states

For a macroscopic system the levels are closely spaced, and sums over levels become integrals. The **density of states** $g(\varepsilon)$ counts the levels per unit energy, so that $g(\varepsilon)\,d\varepsilon$ levels lie between $\varepsilon$ and $\varepsilon + d\varepsilon$. As a formula, $g(\varepsilon) = \sum_k\delta(\varepsilon - \varepsilon_k)$ ([Appendix A3](../appendix_a/a3_delta_fourier.md)).

:::{important} **Density of states**

$$
N = \int_0^\infty g(\varepsilon)\,\langle n(\varepsilon)\rangle\,d\varepsilon, \qquad E = \int_0^\infty \varepsilon\,g(\varepsilon)\,\langle n(\varepsilon)\rangle\,d\varepsilon
$$

$$
g(\varepsilon) = \frac{V}{4\pi^2}\left(\frac{2m}{\hbar^2}\right)^{3/2}\sqrt{\varepsilon} \quad \text{(free particles in three dimensions)}
$$

- $g(\varepsilon)$: the number of one-particle levels per unit energy. It depends on the system and not on the statistics.
- $\langle n(\varepsilon)\rangle$: the Bose-Einstein or Fermi-Dirac occupation. It depends on the statistics and not on the system.
- A particle with spin $s$ has $2s + 1$ states per level, a factor of 2 for electrons.
:::

:::{tip} **Going further: counting states in a box**
:class: dropdown

A free particle in a cubic box of side $L$ with periodic boundary conditions has the wavevectors $\mathbf{k} = (2\pi/L)(n_x, n_y, n_z)$, with integer $n$. The allowed points form a lattice in $\mathbf{k}$ space with one state per volume $(2\pi)^3/V$. The number of states with a wavevector shorter than $k$ is the volume of a sphere divided by that:

$$
\mathcal{N}(k) = \frac{4\pi k^3/3}{(2\pi)^3/V} = \frac{Vk^3}{6\pi^2}
$$

With $\varepsilon = \hbar^2k^2/2m$, so that $k = \sqrt{2m\varepsilon}/\hbar$,

$$
g(\varepsilon) = \frac{d\mathcal{N}}{d\varepsilon} = \frac{V}{4\pi^2}\left(\frac{2m}{\hbar^2}\right)^{3/2}\sqrt{\varepsilon}
$$

This is the phase space counting of Lecture 3.3 in another form: one state per volume $h^3$ of phase space, since $\mathbf{p} = \hbar\mathbf{k}$.

For waves with $\omega = ck$, such as light or sound, the same count gives the number of modes per unit frequency, $g(\omega) = Vk^2/(2\pi^2)\times dk/d\omega = V\omega^2/(2\pi^2c^3)$ per polarization. Light has two polarizations. Sound in a solid has three.
:::

### Photons: Planck's law

The electromagnetic field in a cavity at temperature $T$ is a set of independent modes, each a harmonic oscillator of frequency $\omega$. A mode with $n$ quanta has energy $n\hbar\omega$ above its ground state, and the quanta are photons. Lecture 3.2 already found the mean number of quanta in an oscillator. It is the Bose-Einstein distribution with $\mu = 0$:

$$
\langle n\rangle = \frac{1}{e^{\beta\hbar\omega} - 1}
$$

The chemical potential is zero because the number of photons is not conserved. The walls emit and absorb them freely, so there is no constraint on $N$ and no multiplier for it. Multiplying the mean energy of a mode by the density of modes, $V\omega^2/\pi^2c^3$ for two polarizations, gives the spectrum.

:::{important} **Planck's law**

$$
u(\omega) = \frac{\hbar}{\pi^2c^3}\,\frac{\omega^3}{e^{\hbar\omega/k_BT} - 1}
$$

$$
\frac{E}{V} = \int_0^\infty u(\omega)\,d\omega = aT^4, \qquad a = \frac{\pi^2k_B^4}{15\hbar^3c^3}
$$

- $u(\omega)\,d\omega$: the energy of the radiation per unit volume at frequencies between $\omega$ and $\omega + d\omega$.
- $a = 7.57\times 10^{-16}$ J m$^{-3}$ K$^{-4}$: the radiation constant. The total energy density grows as $T^4$, the **Stefan-Boltzmann law**.
- The spectrum peaks at $\hbar\omega = 2.82\,k_BT$, so the peak frequency is proportional to $T$, **Wien's displacement law**.
- For $\hbar\omega \ll k_BT$ each mode has energy $k_BT$, as equipartition says. Modes with $\hbar\omega \gg k_BT$ are frozen out.
:::

Classical physics gives every mode $k_BT$. The number of modes grows as $\omega^2$ without limit, so the classical energy of the radiation in a cavity is infinite. Planck's quantization removes the divergence by freezing out the high-frequency modes, the first appearance of the freezing that Lecture 3.2 found for molecular vibrations.

```{code-cell} python
:tags: [hide-input]
# fig: qs_planck
def planck(wav, T):
    """Energy density of blackbody radiation per unit wavelength, J / m^4."""
    return 8 * np.pi * h * c_light / (wav**5 * np.expm1(h * c_light / (wav * kB * T)))

wav = np.linspace(100e-9, 3000e-9, 600)
fig, ax = plt.subplots(figsize=(7.4, 4.0))
ax.axvspan(380, 750, color=GRAY, alpha=0.16, lw=0); ax.text(565, 1.52, "visible", ha="center", color="k", fontsize=12)
for T_, col in [(6000, CARDINAL), (5000, ORANGE), (4000, TEAL), (3000, PURPLE)]:
    ax.plot(wav * 1e9, planck(wav, T_) * 1e-6, color=col, label=f"{T_} K")
ax.plot(wav * 1e9, 8 * np.pi * kB * 5000 / wav**4 * 1e-6, color=ORANGE, ls="--", lw=1.6, label="classical, 5000 K")
ax.legend(loc="upper right", fontsize=12)
ax.set_xlabel("wavelength (nm)"); ax.set_ylabel(r"energy density (J m$^{-3}$ µm$^{-1}$)"); ax.set_xlim(0, 3000); ax.set_ylim(0, 1.65)
plt.show()
```

Fig. The spectrum of blackbody radiation per unit wavelength at four temperatures, and the classical prediction at 5000 K (dashed), in which every mode has energy $k_BT$.

- **The peak moves to shorter wavelength as the temperature rises**, $\lambda_{\max}T = 2.90$ mm K.
- **The area grows as $T^4$.** Doubling the temperature gives sixteen times the energy.
- **The classical curve agrees at long wavelength and diverges at short wavelength**, the ultraviolet catastrophe.

:::{note} **Example: the color of a star and the pressure of light**

The surface of the Sun is at 5772 K. Find the wavelength at which its spectrum peaks, and the energy density and pressure of radiation at that temperature and at 300 K.

**Solution.** $\lambda_{\max} = 2.90\times 10^{-3}/5772 = 502$ nm, in the green. The energy density is $aT^4$:

$$
\frac{E}{V} = 7.57\times 10^{-16}\times 5772^4 = 0.84\ \text{J/m}^3
$$

and $6.1\times 10^{-6}$ J/m$^3$ at 300 K.

The pressure of the photon gas is $p = u/3$: 0.28 Pa at the surface of the Sun and $2\times 10^{-6}$ Pa at room temperature. Next to the $10^5$ Pa of the air, the radiation in a room is a negligible gas. At the $10^7$ K of a stellar interior it reaches $2.5\times 10^{12}$ Pa.
:::

:::{tip} **Going further: the thermodynamics of the photon gas**
:class: dropdown

Lecture 2.2 took $E = aVT^4$ as given and derived the entropy and the pressure of radiation from it. Statistical mechanics supplies the equation of state. The logarithm of the grand partition function is a sum over modes of $\ln\xi = -\ln(1 - e^{-\beta\hbar\omega})$, and with $\mu = 0$ the grand potential equals the Helmholtz free energy:

$$
F = \Psi = k_BT\int_0^\infty \frac{V\omega^2}{\pi^2c^3}\,\ln\!\left(1 - e^{-\beta\hbar\omega}\right)d\omega = -\tfrac13\,aVT^4
$$

The integral is done by parts, which turns it into the integral of $x^3/(e^x - 1)$, equal to $\pi^4/15$. Everything else follows by differentiation:

$$
p = -\left(\frac{\partial F}{\partial V}\right)_T = \tfrac13 aT^4, \qquad S = -\left(\frac{\partial F}{\partial T}\right)_V = \tfrac43 aVT^3
$$

and $E = F + TS = aVT^4$.

The pressure is one third of the energy density, and since $\Psi = -pV$ the same result can be read off directly. The mean number of photons, $\int g(\omega)\langle n\rangle\,d\omega$, is proportional to $VT^3$: about $5\times 10^{14}$ per cubic meter at 300 K. It is not fixed in advance. It adjusts until the free energy is a minimum, $\partial F/\partial N = \mu = 0$.
:::

### Phonons: the Debye model

The Einstein solid of Lecture 3.2 gave every atom the same vibrational frequency. It explained why the heat capacity of diamond falls below $3R$, and it predicted that the heat capacity vanishes exponentially at low temperature. Measured heat capacities of insulators fall much more slowly, as $T^3$.

The atoms of a crystal do not vibrate independently. Their collective motions are sound waves, with frequencies that run from zero up to a maximum. Each normal mode is a harmonic oscillator, and its quanta are **phonons**, bosons with $\mu = 0$ like photons. Debye took the modes to be sound waves of speed $c_s$ with the density of modes of the dropdown above, $g(\omega) \propto \omega^2$, cut off at a frequency $\omega_D$ chosen so that the total number of modes is $3N$.

:::{important} **Debye heat capacity**

$$
C_V = 9Nk_B\left(\frac{T}{\Theta_D}\right)^3\int_0^{\Theta_D/T}\frac{x^4e^x}{(e^x - 1)^2}\,dx
$$

$$
C_V \to 3Nk_B \ \ (T \gg \Theta_D), \qquad C_V \to \frac{12\pi^4}{5}Nk_B\,\frac{T^3}{\Theta_D^3} \ \ (T \ll \Theta_D)
$$

- $\Theta_D = \hbar\omega_D/k_B$: the **Debye temperature**, set by the speed of sound and the density. $N$: the number of atoms.
- The density of modes is $g(\omega) = 9N\omega^2/\omega_D^3$ for $\omega \le \omega_D$, and zero above.
- High temperature: all $3N$ modes are classical, the law of Dulong and Petit.
- Low temperature: only modes with $\hbar\omega < k_BT$ are excited. Their number grows as $T^3$, and each carries about $k_B$.
:::

```{code-cell} python
:tags: [hide-input]
# fig: qs_debye
def debye_cv(t):
    """Debye heat capacity in units of 3 N k_B at the reduced temperature t = T / Theta_D."""
    x = np.linspace(1e-6, 1 / t, 4000)
    return 3 * t**3 * np.trapezoid(x**4 * np.exp(-x) / np.expm1(-x)**2, x)     # x^4 e^x / (e^x - 1)^2 without overflow

einstein_cv = lambda t: (1 / t)**2 * np.exp(-1 / t) / np.expm1(-1 / t)**2          # t = T / theta_E
R = N_A * kB

fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.4, 3.8), gridspec_kw={"wspace": 0.3})
T = np.linspace(2, 600, 250)
for name, theta, col in [("lead, 105 K", 105, TEAL), ("copper, 343 K", 343, ORANGE), ("diamond, 2230 K", 2230, CARDINAL)]:
    ax.plot(T, [3 * R * debye_cv(Ti / theta) for Ti in T], color=col, label=name)
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=10.5, columnspacing=0.8, handlelength=1.2, handletextpad=0.4)
ax.axhline(3 * R, color=GRAY, lw=1.2, ls=":", zorder=0); ax.text(596, 3 * R + 0.6, "3R", color="k", ha="right", fontsize=12)
ax.set_xlabel("temperature (K)"); ax.set_ylabel(r"$C_V$ (J mol$^{-1}$ K$^{-1}$)"); ax.set_xlim(0, 600); ax.set_ylim(0, 28)

t = np.logspace(-1.7, 0.3, 200)
bx.loglog(t, [debye_cv(ti) for ti in t], color=TEAL, label="Debye"); bx.loglog(t, einstein_cv(t / 0.806), color=ORANGE, label="Einstein")
bx.loglog(t[t < 0.2], 4 * np.pi**4 / 5 * t[t < 0.2]**3, color=CARDINAL, ls="--", lw=1.8, label=r"$T^3$ law")
bx.legend(loc="lower right", fontsize=12)
bx.set_xlabel(r"temperature, $T/\Theta_D$"); bx.set_ylabel(r"$C_V/3Nk_B$"); bx.set_xlim(t[0], t[-1]); bx.set_ylim(1e-5, 2)
plt.show()
```

Fig. The Debye model. Left: molar heat capacity of three solids from their Debye temperatures. Right: the Debye heat capacity on logarithmic axes (teal), the low-temperature $T^3$ law (red, dashed) and the Einstein model with $\theta_E = 0.806\,\Theta_D$ (orange).

- **One curve fits every solid** when the temperature is measured in units of $\Theta_D$. A stiff, light solid such as diamond has a high Debye temperature and is far from $3R$ at room temperature.
- **Below about $\Theta_D/10$ the heat capacity follows the $T^3$ law.**
- **The Einstein model falls too fast.** With one frequency there is a gap $\hbar\omega$ below which nothing can be excited. Sound waves of long wavelength have no gap.

:::{note} **Example: copper at 20 K**

Find the lattice heat capacity of copper at 20 K from the Debye model, $\Theta_D = 343$ K, and from the Einstein model with $\theta_E = 240$ K of Lecture 3.2.

**Solution.** $T/\Theta_D = 0.058$ is in the range of the $T^3$ law:

$$
C_V = \frac{12\pi^4}{5}R\left(\frac{T}{\Theta_D}\right)^3 = 1944\times(0.0583)^3 = 0.39\ \text{J/(mol K)}
$$

The Einstein model gives $3R\,x^2e^{-x}$ with $x = \theta_E/T = 12$, which is $0.022$ J/(mol K), seventeen times smaller. Both models agree at room temperature, where each gives about 23.5 J/(mol K). They part at low temperature, and the measurements follow Debye.
:::

### Electrons: the Fermi gas

The conduction electrons of a metal are, to a first approximation, free fermions in a box. At $T = 0$ they fill the levels from the bottom, two per level for the two spin states, up to the **Fermi energy** $\varepsilon_F$, the value of $\mu$ at zero temperature. Setting $N = \int_0^{\varepsilon_F}2g(\varepsilon)\,d\varepsilon$ with the density of states of free particles fixes it.

:::{important} **Fermi energy and electronic heat capacity**

$$
\varepsilon_F = \frac{\hbar^2}{2m_e}\left(3\pi^2n\right)^{2/3}, \qquad T_F = \frac{\varepsilon_F}{k_B}
$$

$$
C_V^{\rm el} = \frac{\pi^2}{2}\,Nk_B\,\frac{T}{T_F} \qquad (T \ll T_F)
$$

- $n = N/V$: the number density of conduction electrons. $m_e$: the electron mass.
- $T_F$: the **Fermi temperature**. The electron gas is degenerate when $T \ll T_F$.
- Only the electrons within about $k_BT$ of $\varepsilon_F$ have empty levels within reach. They are a fraction $T/T_F$ of all the electrons, and each takes up about $k_B$.
- At $T = 0$ the electrons still have kinetic energy, $\tfrac35\varepsilon_F$ each on average, and exert the **degeneracy pressure** $p = \tfrac25 n\varepsilon_F$.
:::

```{code-cell} python
:tags: [hide-input]
# fig: qs_fermi
e = np.linspace(0, 1.6, 600)                     # energy in units of the Fermi energy
dos = np.sqrt(e)
fig, ax = plt.subplots(figsize=(7.4, 3.9))
ax.plot(e, dos, color=GRAY, lw=1.4, ls=":")
for t, col, (tx, ty) in [(0.005, "k", (0.52, 0.93)), (0.05, TEAL, (1.02, 0.80)), (0.2, CARDINAL, (1.2, 0.36))]:
    mu = 1 - np.pi**2 / 12 * t**2                # chemical potential of the Fermi gas at low temperature
    ax.plot(e, dos * n_FD((e - mu) / t), color=col)
    ax.text(tx, ty, rf"$T/T_F$ = {t:g}", color=col, fontsize=12)
ax.text(1.42, 1.1, r"$g(\varepsilon)$", color="k", fontsize=12)
ax.set_xlabel(r"energy, $\varepsilon/\varepsilon_F$"); ax.set_ylabel(r"occupied states, $g(\varepsilon)\langle n(\varepsilon)\rangle$")
ax.set_xlim(0, 1.6); ax.set_ylim(0, 1.32)
plt.show()
```

Fig. The number of occupied states per unit energy in a free electron gas, the density of states (dotted) times the Fermi-Dirac occupation, at three temperatures in units of the Fermi temperature.

- **At low temperature the occupied states end at a sharp edge**, the Fermi energy. For a metal at room temperature $T/T_F$ is below 0.005, the black curve.
- **Heating moves only the electrons near the edge.** The electrons deep in the Fermi sea have no empty levels to go to.
- **The classical gas is reached only for $T \gg T_F$**, tens of thousands of kelvin for a metal.

:::{note} **Example: the electrons of copper**

Copper has $n = 8.47\times 10^{28}$ conduction electrons per m$^3$, one per atom. Find the Fermi energy, the Fermi temperature and the electronic heat capacity at 300 K.

**Solution.** $(3\pi^2n)^{2/3} = (2.51\times 10^{30})^{2/3} = 1.85\times 10^{20}$ m$^{-2}$, so

$$
\varepsilon_F = \frac{(1.055\times 10^{-34})^2}{2\times 9.11\times 10^{-31}}\times 1.85\times 10^{20} = 1.13\times 10^{-18}\ \text{J} = 7.0\ \text{eV}
$$

and $T_F = \varepsilon_F/k_B = 82\,000$ K. At 300 K, $T/T_F = 0.0037$, and

$$
C_V^{\rm el} = \frac{\pi^2}{2}R\,\frac{T}{T_F} = 4.93\times 8.314\times 0.0037 = 0.15\ \text{J/(mol K)}
$$

which is 1.2% of the classical $\tfrac32R$. The measured value is 0.2 J/(mol K). This solves the puzzle that opened the lecture: the electrons are there, and nearly all of them are frozen in the Fermi sea. The degeneracy pressure, $\tfrac25n\varepsilon_F = 3.8\times 10^{10}$ Pa, is balanced by the attraction of the ions.
:::

### Which statistics, when

:::{list-table} Statistics of common systems.
:header-rows: 1
:widths: 34 26 40

* - system
  - statistics
  - why
* - gases, liquids and solutions of molecules
  - Maxwell-Boltzmann
  - $n\lambda^3$ below $10^{-3}$: heavy, warm, dilute
* - electrons in a lightly doped semiconductor
  - Maxwell-Boltzmann
  - light but dilute
* - photons in a cavity
  - Bose-Einstein, $\mu = 0$
  - the number of photons is not conserved
* - vibrations of a crystal
  - Bose-Einstein, $\mu = 0$
  - phonons, the quanta of normal modes
* - electrons in a metal
  - Fermi-Dirac
  - $T_F \approx 10^5$ K, far above any temperature of the solid
* - liquid $^4$He below 2.17 K
  - Bose-Einstein
  - superfluid: a finite fraction of the atoms in one state
* - liquid $^3$He, neutron stars
  - Fermi-Dirac
  - degenerate fermions
:::

For almost all molecular systems under chemical and biological conditions, Maxwell-Boltzmann statistics is excellent, and the classical partition functions of Module 3 are all that is needed for the translation of molecules. Quantum statistics enters chemistry through the electrons: the Pauli principle builds the periodic table, and the Fermi-Dirac distribution describes metals and electrodes. It enters through nuclear spins in the symmetry number of Lecture 3.3, and through radiation and vibrations wherever $\hbar\omega$ exceeds $k_BT$.

### Summary

:::{list-table}
:header-rows: 1
:widths: 22 38 40

* - idea
  - key equation
  - what it says
* - occupation numbers
  - $E = \sum_i n_i\varepsilon_i, \quad N = \sum_i n_i$
  - bosons: any $n_i$. Fermions: 0 or 1
* - quantum distributions
  - $\langle n_i\rangle = \dfrac{1}{e^{\beta(\varepsilon_i - \mu)} \mp 1}$
  - each level is a small open system
* - classical limit
  - $\langle n_i\rangle \approx e^{\beta\mu}e^{-\beta\varepsilon_i}, \quad n\lambda^3 \ll 1$
  - light, cold or dense particles are quantum
* - density of states
  - $E = \displaystyle\int \varepsilon\,g(\varepsilon)\langle n(\varepsilon)\rangle\,d\varepsilon$
  - the system sets $g$, the statistics set $\langle n\rangle$
* - Planck's law
  - $u(\omega) = \dfrac{\hbar}{\pi^2c^3}\dfrac{\omega^3}{e^{\beta\hbar\omega} - 1}$
  - high-frequency modes freeze out, $E/V = aT^4$
* - Debye model
  - $C_V \to \dfrac{12\pi^4}{5}Nk_B\left(\dfrac{T}{\Theta_D}\right)^3$
  - sound waves give the $T^3$ law
* - Fermi gas
  - $\varepsilon_F = \dfrac{\hbar^2}{2m_e}(3\pi^2n)^{2/3}$
  - only electrons near $\varepsilon_F$ take up heat
:::

The [summary of ensembles](../3_ensembles/ensemble_overview.md) puts these results on one map with the ensembles of Module 3.

### Problems

Problems 1 to 5 come with worked solutions. Problems 6 to 8 are for class and homework, without solutions.

#### Problem 1: Classical or quantum?

Find the thermal wavelength and $n\lambda^3$ for (a) water molecules in liquid water at 298 K, density 997 kg/m$^3$, and (b) hydrogen molecules in liquid hydrogen at 20 K, density 71 kg/m$^3$. (c) Which of the two needs quantum statistics, and what does the answer suggest about the liquid?

:::{admonition} **Solution**
:class: dropdown solution

(a) $n = 997/0.018015\times 6.022\times 10^{23} = 3.33\times 10^{28}$ m$^{-3}$. For $m = 18.0$ u at 298 K, $\lambda = h/\sqrt{2\pi mk_BT} = 23.8$ pm, and $n\lambda^3 = 3.33\times 10^{28}\times 1.35\times 10^{-32} = 4.5\times 10^{-4}$.

(b) $n = 71/0.002016\times 6.022\times 10^{23} = 2.12\times 10^{28}$ m$^{-3}$. For $m = 2.016$ u at 20 K, $\lambda = 275$ pm, and $n\lambda^3 = 0.44$.

(c) Water is classical by a factor of two thousand: the wavelength of a molecule is a tenth of the distance to its neighbors, and the translation of the molecules follows Maxwell-Boltzmann statistics. Liquid hydrogen is at the edge. Its wavelength is comparable to the spacing between molecules, so quantum effects in the motion of the molecules are large. Simulations of liquid hydrogen and helium need quantum methods such as path integrals ([Appendix A8](../appendix_a/a8_path_integrals.md)), where classical molecular dynamics is enough for water.
:::

#### Problem 2: The approach to the classical limit

(a) Show that the Bose-Einstein and Fermi-Dirac distributions both reduce to $e^{-\beta(\varepsilon - \mu)}$ when $e^{\beta(\varepsilon - \mu)} \gg 1$. (b) Find the first correction to the Boltzmann value for each. (c) How far above the chemical potential must a level be for the three distributions to agree within 1%?

:::{admonition} **Solution**
:class: dropdown solution

(a) Write $x = \beta(\varepsilon - \mu)$. When $e^x \gg 1$ the $\mp 1$ in the denominator is negligible next to $e^x$, and $\langle n\rangle = 1/(e^x \mp 1) \approx e^{-x}$.

(b) Factor out $e^{-x}$ and expand:

$$
\langle n\rangle = \frac{e^{-x}}{1 \mp e^{-x}} \approx e^{-x}\left(1 \pm e^{-x}\right)
$$

with the upper sign for bosons. The relative correction is the Boltzmann occupation itself. Bosons lie above the classical value and fermions below it, by equal amounts at this order.

(c) The correction is 1% when $e^{-x} = 0.01$, which is $x = \ln 100 = 4.6$. A level more than $4.6\,k_BT$ above $\mu$ holds less than 0.01 particles and is classical to within 1%. In a gas with $n\lambda^3 = e^{\beta\mu} \ll 1$ every level meets this condition, since the lowest is at $\varepsilon = 0$ and $-\mu/k_BT = \ln(1/n\lambda^3)$ is large.
:::

#### Problem 3: Fluctuations of an occupation number

(a) Use $\sigma_n^2 = \partial\langle n\rangle/\partial(\beta\mu)$ to find the variance of the occupation of one level for bosons, for fermions and in the classical limit. (b) Evaluate the standard deviation for a level with $\langle n\rangle = 0.5$ in each case. (c) Which result can also be found without calculus, and how?

:::{admonition} **Solution**
:class: dropdown solution

(a) With $x = \beta(\varepsilon - \mu)$, $\partial/\partial(\beta\mu) = -\partial/\partial x$, and

$$
\sigma_n^2 = -\frac{\partial}{\partial x}\,\frac{1}{e^x \mp 1} = \frac{e^x}{(e^x \mp 1)^2} = \langle n\rangle\left(1 \pm \langle n\rangle\right)
$$

since $e^x = 1/\langle n\rangle \pm 1$. Bosons: $\langle n\rangle(1 + \langle n\rangle)$. Fermions: $\langle n\rangle(1 - \langle n\rangle)$. In the classical limit $\langle n\rangle = e^{-x}$ and $\sigma_n^2 = \langle n\rangle$, the Poisson result of Lecture 3.4.

(b) For $\langle n\rangle = 0.5$ the variances are 0.75, 0.25 and 0.5, so the standard deviations are 0.87, 0.50 and 0.71.

(c) The fermion result. A level that holds 0 or 1 particles, and is full with probability $\langle n\rangle$, is a coin, with variance $\langle n\rangle(1 - \langle n\rangle)$. It is the variance of the occupation of an adsorption site in Lecture 3.4, and for the same reason. The extra fluctuations of bosons, the term $\langle n\rangle^2$, are the bunching seen in the arrival times of photons from a thermal source.
:::

#### Problem 4: The Stefan-Boltzmann law

(a) Integrate Planck's law over all frequencies and show that $E/V = aT^4$ with $a = \pi^2k_B^4/15\hbar^3c^3$, using $\int_0^\infty x^3/(e^x - 1)\,dx = \pi^4/15$. (b) Evaluate $a$. (c) At what temperature does the pressure of radiation, $aT^4/3$, equal one atmosphere?

:::{admonition} **Solution**
:class: dropdown solution

(a) Substitute $x = \hbar\omega/k_BT$, so that $\omega = xk_BT/\hbar$ and $d\omega = (k_BT/\hbar)\,dx$:

$$
\frac{E}{V} = \frac{\hbar}{\pi^2c^3}\left(\frac{k_BT}{\hbar}\right)^4\int_0^\infty\frac{x^3}{e^x - 1}\,dx = \frac{\hbar}{\pi^2c^3}\,\frac{k_B^4T^4}{\hbar^4}\,\frac{\pi^4}{15} = \frac{\pi^2k_B^4}{15\hbar^3c^3}\,T^4
$$

The power of $T$ follows from the substitution alone: three powers from the density of modes and one from the energy of a mode.

(b) $a = \pi^2\times(1.381\times 10^{-23})^4/[15\times(1.055\times 10^{-34})^3\times(2.998\times 10^8)^3] = 7.57\times 10^{-16}$ J m$^{-3}$ K$^{-4}$.

(c) $T = (3p/a)^{1/4} = (3\times 1.013\times 10^5/7.57\times 10^{-16})^{1/4} = 1.4\times 10^5$ K. Radiation pressure matters in stars and not in laboratories.
:::

#### Problem 5: The electrons of sodium

Sodium has $n = 2.65\times 10^{28}$ conduction electrons per m$^3$. (a) Find the Fermi energy and the Fermi temperature. (b) Find the electronic heat capacity at 300 K and compare it with the classical $\tfrac32R$. (c) The electronic heat capacity is written $C = \gamma T$. Find $\gamma$ and compare it with the measured 1.38 mJ/(mol K$^2$). (d) Below what temperature does the electronic heat capacity exceed that of the lattice, with $\Theta_D = 158$ K?

:::{admonition} **Solution**
:class: dropdown solution

(a) $(3\pi^2n)^{2/3} = (7.85\times 10^{29})^{2/3} = 8.51\times 10^{19}$ m$^{-2}$, so $\varepsilon_F = (1.055\times 10^{-34})^2\times 8.51\times 10^{19}/(2\times 9.11\times 10^{-31}) = 5.19\times 10^{-19}$ J $= 3.24$ eV, and $T_F = 37\,600$ K.

(b) $C_V^{\rm el} = (\pi^2/2)R\,T/T_F = 4.93\times 8.314\times 300/37\,600 = 0.33$ J/(mol K), which is 2.6% of $\tfrac32R = 12.5$ J/(mol K).

(c) $\gamma = (\pi^2/2)R/T_F = 1.09$ mJ/(mol K$^2$). The measured value is 27% larger. The electrons of a real metal move in the potential of the ions and interact with each other, and the effect on the heat capacity can be absorbed in an effective mass a little above $m_e$. That a gas of free fermions comes this close is the surprise.

(d) Set $\gamma T = (12\pi^4/5)R\,(T/\Theta_D)^3$: $T^2 = \gamma\,\Theta_D^3/1944 = 1.09\times 10^{-3}\times 158^3/1944 = 2.2$ K$^2$, so $T = 1.5$ K. Below that temperature the electrons dominate, because a linear term outlasts a cubic one. This is how $\gamma$ is measured: a plot of $C/T$ against $T^2$ is a straight line with intercept $\gamma$.
:::

#### Problem 6: Electrons in two dimensions

In a two-dimensional electron gas, as in graphene or a semiconductor quantum well with a parabolic band, the density of states is constant, $g(\varepsilon) = Am/\pi\hbar^2$ including spin, where $A$ is the area. (a) Find the Fermi energy in terms of the number of electrons per unit area. (b) Show that $\mu = k_BT\ln(e^{\varepsilon_F/k_BT} - 1)$ exactly, and find its limits at low and high temperature. (c) Argue that the heat capacity is proportional to $T$ at low temperature.

#### Problem 7: Diamond and lead

(a) Derive the $T^3$ law from the Debye heat capacity, using $\int_0^\infty x^4e^x/(e^x - 1)^2\,dx = 4\pi^4/15$. (b) With $\Theta_D = 2230$ K for diamond and 105 K for lead, find for each the temperature below which the heat capacity is less than 1% of $3R$. (c) The Debye temperature is $\Theta_D = (\hbar c_s/k_B)(6\pi^2n)^{1/3}$, with $c_s$ the speed of sound and $n$ the number density of atoms. Explain in words why diamond and lead differ by a factor of 20.

#### Problem 8: Project: Bose-Einstein condensation

An ideal gas of bosons at fixed density condenses below a critical temperature.

1. For bosons with the free-particle density of states, write $N = \int_0^\infty g(\varepsilon)\,d\varepsilon/(e^{\beta(\varepsilon - \mu)} - 1)$ in the form $n\lambda^3 = f(e^{\beta\mu})$ and evaluate $f$ numerically for $e^{\beta\mu}$ between 0 and 1. Verify the classical limit $f \approx e^{\beta\mu}$.
2. Show numerically that $f$ reaches its largest value, 2.612, at $\mu = 0$. The integral cannot hold more particles than that. Explain where the others go.
3. Find the critical temperature from $n\lambda^3 = 2.612$, and plot the fraction of particles in the ground level, $1 - (T/T_c)^{3/2}$, against temperature.
4. Evaluate $T_c$ for $^4$He at the density of the liquid, $2.18\times 10^{28}$ m$^{-3}$, and compare it with the superfluid transition at 2.17 K. Evaluate it for a gas of $^{87}$Rb atoms at $10^{20}$ m$^{-3}$.
5. Use the widget of this lecture with bosons selected to find the temperature at which half of the particles are in the ground level, for several values of $N$. Why is the condensation of a few particles on a ladder not a sharp transition?
