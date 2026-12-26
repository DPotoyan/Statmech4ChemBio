---
kernelspec:
  name: python3
  display_name: Python 3
---

# A7. Quantum statistical mechanics

[Slides for this page](https://dpotoyan.github.io/Statmech4ChemBio/slides/appendix/a7_quantum.html)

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

- A quantum system in contact with a bath is described by a **density operator** $\rho$, not by a wavefunction. Every average is a trace, $\langle A\rangle = \mathrm{Tr}(\rho A)$.
- At equilibrium $\rho = e^{-\beta H}/Z$ with $Z = \mathrm{Tr}\,e^{-\beta H}$. In the basis of energy eigenstates this is the sum over levels used throughout Module 3.
- **The trace can be taken in any basis.** Taking it in the position basis leads to the classical limit and to path integrals.
- The **classical partition function** is what is left when the kinetic and the potential energy are treated as commuting. The factor $1/h$ for each degree of freedom comes out of the calculation.
- For **identical particles** only symmetric or antisymmetric states are counted. The classical $1/N!$ is the leading term, and the corrections grow with $n\lambda^3$.
:::

### Two kinds of uncertainty

A system known to be in the state $|\psi\rangle$ still gives uncertain results when measured. That is quantum uncertainty, and the average of an observable is $\langle\psi|A|\psi\rangle$. A system in contact with a bath is not in one known state. It is in the state $|n\rangle$ with probability $p_n$, which is the ordinary uncertainty of statistics. The density operator holds both.

:::{important} **The density operator**

$$
\begin{gathered}
\rho = \sum_n p_n\,|n\rangle\langle n|,
\qquad
\langle A\rangle = \mathrm{Tr}(\rho A) \\[12pt]
\mathrm{Tr}\,\rho = 1,
\qquad
S = -k_B\,\mathrm{Tr}(\rho\ln\rho)
\end{gathered}
$$

- $\mathrm{Tr}$: the **trace**, the sum of the diagonal elements. It has the same value in every basis.
- Diagonal elements of $\rho$ in a basis: **populations**. Off-diagonal elements: **coherences**.
- **Pure state**: one $p_n$ is 1, and $\mathrm{Tr}\,\rho^2 = 1$. **Mixed state**: $\mathrm{Tr}\,\rho^2 < 1$.
- $S$: the von Neumann entropy, the Shannon entropy of the eigenvalues of $\rho$. It is zero for a pure state.
:::

:::{note} **Example: a superposition is not a mixture**

Compare a spin in the superposition $(|\!\uparrow\rangle + |\!\downarrow\rangle)/\sqrt{2}$ with a spin that is up or down with probability one half each.

**Solution.** In the basis of up and down,

$$
\rho_{\text{super}} = \frac{1}{2}\begin{pmatrix} 1 & 1 \\ 1 & 1\end{pmatrix},
\qquad
\rho_{\text{mix}} = \frac{1}{2}\begin{pmatrix} 1 & 0 \\ 0 & 1\end{pmatrix}
$$

Both have the same populations, so $\langle\sigma_z\rangle = 0$ for both. They differ in the coherences. The superposition points along $x$, with $\langle\sigma_x\rangle = 1$ and entropy zero. The mixture has $\langle\sigma_x\rangle = 0$ and entropy $k_B\ln 2$. Contact with a bath destroys the coherences and turns the first into the second.
:::

### Equilibrium

Maximizing the entropy $-k_B\mathrm{Tr}(\rho\ln\rho)$ at a fixed mean energy $\mathrm{Tr}(\rho H)$, as in [Lecture 1.4](../1_stats/Entropy.md), gives the quantum form of the Boltzmann distribution.

:::{important} **The canonical density operator**

$$
\rho = \frac{e^{-\beta H}}{Z},
\qquad
Z = \mathrm{Tr}\,e^{-\beta H} = \sum_n e^{-\beta E_n},
\qquad
\langle A\rangle = \frac{\mathrm{Tr}\big(A\,e^{-\beta H}\big)}{Z}
$$

- In the basis of energy eigenstates $\rho$ is diagonal, with the populations $e^{-\beta E_n}/Z$. There are no coherences between states of different energy at equilibrium.
- $\rho$ commutes with $H$, so it does not change in time.
- $F = -k_BT\ln Z$, and everything else follows as in [Lecture 3.1](../3_ensembles/nve.md).
:::

When the levels are known, nothing more is needed. That is the route of [Lecture 3.2](../3_ensembles/nvt.md): two-level systems, oscillators, rotors. For a liquid or a protein the levels are not known, and the trace has to be taken in another basis.

:::{note} **Example: the signal of an NMR experiment**

A proton in a field of 14.1 T has two levels separated by $\hbar\omega$, with $\omega/2\pi = 600$ MHz. Find the excess population of the lower level at 298 K.

**Solution.** $Z = 2\cosh(\beta\hbar\omega/2)$ and the difference of the populations is $\tanh(\beta\hbar\omega/2)$. With $\hbar\omega/k_BT = (6.63\times 10^{-34})(6.0\times 10^{8})/(4.11\times 10^{-21}) = 9.7\times 10^{-5}$, the polarization is $4.8\times 10^{-5}$. Of every hundred thousand spins, about five more point along the field than against it. This is why NMR needs many molecules and strong magnets.
:::

The harmonic oscillator shows how the quantum result joins the classical one. Its distribution of position at temperature $T$ is a Gaussian at every temperature, and only the width changes.

```{code-cell} python
:tags: [hide-input]
# fig: a7_oscillator
t = np.linspace(0.02, 2.5, 400)                      # T / theta
fig, axes = plt.subplots(1, 2, figsize=(10.8, 3.8))
ax = axes[0]
ax.plot(t, 1 / np.tanh(1 / (2 * t)), color=TEAL)
ax.plot(t, 2 * t, color=GRAY, ls="--", lw=1.6)
ax.axhline(1, color=ORANGE, lw=1.3, ls=":")
ax.text(1.55, 4.3, "classical", color="black", fontsize=12, rotation=38)
ax.text(1.2, 3.3, "quantum", color=TEAL, fontsize=12, rotation=36)
ax.text(1.75, 1.12, "zero-point", color=ORANGE, fontsize=12)
ax.set_xlabel(r"$T/\theta$"); ax.set_ylabel(r"$\langle x^2\rangle$, units of $\hbar/2m\omega$"); ax.set_ylim(0, 5.2)
ax = axes[1]
x = np.linspace(-3.2, 3.2, 500)
for tt, col, ls in [(0.1, TEAL, "-"), (0.1, GRAY, "--")]:
    s2 = (1 / np.tanh(1 / (2 * tt)) if ls == "-" else 2 * tt)
    ax.plot(x, np.exp(-x**2 / (2 * s2)) / np.sqrt(2 * np.pi * s2), color=col, ls=ls, lw=2.4 if ls == "-" else 1.6)
ax.text(1.15, 0.30, "quantum", color=TEAL, fontsize=12)
ax.text(0.42, 0.75, "classical", color="black", fontsize=12)
ax.text(-3.1, 0.82, r"$T = 0.1\,\theta$", fontsize=12)
ax.set_xlabel(r"$x$, units of $\sqrt{\hbar/2m\omega}$"); ax.set_ylabel("density of position"); ax.set_ylim(0, 0.95)
plt.tight_layout(); plt.show()
```

Fig. A harmonic oscillator with $\theta = \hbar\omega/k_B$. Left: the mean square displacement against temperature, $\langle x^2\rangle = (\hbar/2m\omega)\coth(\theta/2T)$ (teal), the classical value $k_BT/m\omega^2$ (gray dashes) and the zero-point value (orange dots). Right: the distribution of position at $T = 0.1\,\theta$.

- **Above $T \approx \theta$ the quantum and the classical widths agree.** The oscillator is a classical object there.
- **Below it the width stops shrinking.** A classical oscillator would come to rest at the bottom of the well. The quantum one keeps a spread set by $\hbar$, five times the classical variance at $T = 0.1\,\theta$.

### The classical limit

Where does the classical recipe of [Lecture 3.3](../3_ensembles/gases.md) come from, with its integral over positions and momenta and its factor $1/h$? Take the trace in the position basis, for one particle with $H = K + U$, kinetic plus potential energy:

$$
Z = \int\langle x|\,e^{-\beta(K + U)}\,|x\rangle\,dx
$$

$K$ and $U$ do not commute, so the exponential of the sum is not the product of the exponentials. At high temperature the difference is small, of order $(\beta\hbar)^2$. Neglecting it, and inserting the momentum states with $\langle x|p\rangle = e^{ipx/\hbar}/\sqrt{2\pi\hbar}$,

$$
\begin{aligned}
\langle x|\,e^{-\beta K}e^{-\beta U}\,|x\rangle &= e^{-\beta U(x)}\int|\langle x|p\rangle|^2\,e^{-\beta p^2/2m}\,dp \\[12pt]
&= e^{-\beta U(x)}\int e^{-\beta p^2/2m}\,\frac{dp}{h}
\end{aligned}
$$

:::{important} **The classical partition function**

$$
\begin{gathered}
Z = \mathrm{Tr}\,e^{-\beta(K + U)} \;\longrightarrow\; \frac{1}{h}\int e^{-\beta H(p, x)}\,dp\,dx \\[12pt]
\text{when}\qquad \lambda = \frac{h}{\sqrt{2\pi mk_BT}} \ll \ell
\end{gathered}
$$

- $1/h$: the squared overlap $|\langle x|p\rangle|^2$ of a position state with a momentum state. **One state for each area $h$ of phase space.**
- $\lambda$: the **thermal wavelength**, the size of the wave packet of a thermal particle. $\ell$: the distance over which the potential changes.
- For an oscillator the condition is $\hbar\omega \ll k_BT$.
:::

How large is $\lambda$? At 300 K it is 0.19 Å for N$_2$, 1.0 Å for a hydrogen atom and 43 Å for an electron. Heavy atoms are classical on the scale of a bond. Electrons never are. Protons are in between: their wavelength is the length of an O-H bond, which is why zero-point energies, isotope effects and tunneling matter in the chemistry of hydrogen.

### Identical particles

Two identical particles in the one-particle states $a$ and $b$ are in one quantum state, not two. For bosons the state is symmetric under exchange and any occupation is allowed. For fermions it is antisymmetric and no state holds two particles. Counting accordingly, with $z(\beta)$ the one-particle partition function,

:::{important} **Two identical particles**

$$
Z_2 = \frac{1}{2}\Big[\,z(\beta)^2 \pm z(2\beta)\,\Big]
\qquad\qquad
Z_N = \frac{z^N}{N!}\,\Big[\,1 \pm O(n\lambda^3)\,\Big]
$$

- Upper sign: bosons. Lower sign: fermions.
- $z^2/2$: the classical count with the $1/N!$ of Gibbs. It is right whenever the two particles are in different states.
- $z(2\beta)$: the states with both particles in the same one-particle state, counted once for bosons and not at all for fermions. Its relative size is $n\lambda^3/2^{3/2}$.
:::

```{code-cell} python
:tags: [hide-input]
# fig: a7_exchange
r = np.linspace(0.01, 1.2, 400)
e = np.exp(-2 * np.pi * r**2)
fig, ax = plt.subplots(figsize=(6.2, 3.8))
ax.plot(r, -np.log(1 + e), color=TEAL)
ax.plot(r, -np.log(1 - e), color=CARDINAL)
ax.axhline(0, color=GRAY, lw=0.9)
ax.text(0.30, 1.15, "fermions", color=CARDINAL, fontsize=12)
ax.text(0.45, -0.62, "bosons", color=TEAL, fontsize=12)
ax.set_xlabel(r"$r/\lambda$"); ax.set_ylabel(r"$v(r)/k_BT$"); ax.set_ylim(-0.9, 2.6)
plt.show()
```

Fig. The effective interaction between two identical free particles that reproduces the effect of exchange, $v(r) = -k_BT\ln\big(1 \pm e^{-2\pi r^2/\lambda^2}\big)$.

- **Fermions avoid each other and bosons bunch**, with no force acting between them. The effect comes from the counting of states alone.
- **The range is the thermal wavelength.** At separations beyond $\lambda$ the particles are classical, which is the condition $n\lambda^3 \ll 1$ of [Lecture 3.3](../3_ensembles/gases.md). [Lecture 3.6](../3_ensembles/quantum_stat.md) treats the case where it fails.

### What quantum mechanics settles

Classical statistical mechanics leaves three things open, and each is closed here.

- **The unit of phase space.** Classically the number of states in a region of phase space is defined only up to a constant, and with it the entropy. The constant is $h$, and it gives absolute entropies such as the Sackur-Tetrode equation.
- **The factor $N!$.** Classically it is added by hand to make the entropy extensive. It is the leading term of the count of symmetrized states.
- **The third law.** Levels are discrete, so as $T \to 0$ only the ground level is populated and $S \to k_B\ln g_0$, with $g_0$ its degeneracy. Degrees of freedom with $\hbar\omega \gg k_BT$ are frozen and hold no heat.

::::{tip} **Going further: the first quantum correction**
:class: dropdown

Keeping the first term that the commutator of $K$ and $U$ contributes gives the Wigner-Kirkwood expansion. For one degree of freedom,

$$
Z \approx \frac{1}{h}\int e^{-\beta H}\left[1 - \frac{\beta^2\hbar^2}{24m}\,U''(x)\right]dp\,dx = Z_{\text{cl}}\left[1 - \frac{\beta^2\hbar^2}{24m}\,\langle U''\rangle\right]
$$

The correction is of order $\hbar^2$ and is governed by the curvature of the potential: quantum effects are largest for light particles in stiff wells. For the harmonic oscillator $U'' = m\omega^2$ and the bracket is $1 - (\beta\hbar\omega)^2/24$, which agrees with the expansion of the exact result,

$$
Z = \frac{1}{2\sinh(\beta\hbar\omega/2)} = \frac{1}{\beta\hbar\omega}\left[1 - \frac{(\beta\hbar\omega)^2}{24} + \dots\right]
$$

At $T = \theta$ the exact value is 0.9595, the classical value is 1 and the corrected value is 0.9583.
::::

::::{tip} **Going further: a free particle is a wave packet of size $\lambda$**
:class: dropdown

The matrix elements of $e^{-\beta K}$ between two positions are a Gaussian integral over the momentum ([A1](a1_gaussian.md)):

$$
\langle x|\,e^{-\beta K}\,|x'\rangle = \int\frac{dp}{h}\,e^{ip(x - x')/\hbar}\,e^{-\beta p^2/2m} = \frac{1}{\lambda}\,e^{-\pi(x - x')^2/\lambda^2}
$$

The diagonal elements, $1/\lambda$, integrate to the partition function $L/\lambda$ of a particle on a line. The off-diagonal elements say how far the coherence of a thermal particle reaches: a distance $\lambda$. As a function of $\beta$ this object obeys

$$
\frac{\partial}{\partial\beta}\,\langle x|e^{-\beta K}|x'\rangle = \frac{\hbar^2}{2m}\,\frac{\partial^2}{\partial x^2}\,\langle x|e^{-\beta K}|x'\rangle
$$

which is the diffusion equation with $\beta$ in the place of time and $\hbar^2/2m$ in the place of the diffusion coefficient. Cooling a particle lets it spread like a diffusing cloud. [A8](a8_path_integrals.md) builds the path integral on this.
::::

::::{tip} **Going further: counting two identical particles**
:class: dropdown

Let the one-particle states have energies $\varepsilon_a$. **Distinguishable particles** have the states $(a, b)$ for every ordered pair, and $Z = \sum_{a,b}e^{-\beta(\varepsilon_a + \varepsilon_b)} = z^2$.

**Bosons** have one state for each unordered pair, including $a = b$:

$$
\begin{aligned}
Z_2 &= \sum_{a < b}e^{-\beta(\varepsilon_a + \varepsilon_b)} + \sum_a e^{-2\beta\varepsilon_a} \\[12pt]
&= \frac{1}{2}\Big[z^2 - z(2\beta)\Big] + z(2\beta) = \frac{1}{2}\Big[z^2 + z(2\beta)\Big]
\end{aligned}
$$

since the terms with $a = b$ in $z^2$ add up to $\sum_a e^{-2\beta\varepsilon_a} = z(2\beta)$. **Fermions** have only the pairs with $a \ne b$, so the last term is left out and $Z_2 = \tfrac{1}{2}[z^2 - z(2\beta)]$.

For a particle in a box $z(\beta) = V/\lambda^3$ and $z(2\beta) = V/(\sqrt{2}\lambda)^3$, so the correction relative to the classical term is $z(2\beta)/z^2 = \lambda^3/2^{3/2}V$. With $N$ particles it becomes of order $n\lambda^3$. For N$_2$ at room temperature and pressure that is $10^{-7}$. For liquid helium at 4 K it is of order one.
::::

::::{tip} **Going further: time evolution, and Liouville's equation**
:class: dropdown

Each state $|n\rangle$ in the mixture evolves by the Schrödinger equation, which gives the **von Neumann equation** for the density operator:

$$
i\hbar\,\frac{\partial\rho}{\partial t} = [H, \rho]
$$

A density operator that is a function of $H$, such as $e^{-\beta H}/Z$, commutes with $H$ and is stationary. In the classical limit the commutator divided by $i\hbar$ becomes the Poisson bracket, and the equation becomes **Liouville's equation** for the density in phase space,

$$
\frac{\partial\rho}{\partial t} = \{H, \rho\} = \frac{\partial H}{\partial x}\frac{\partial\rho}{\partial p} - \frac{\partial H}{\partial p}\frac{\partial\rho}{\partial x}
$$

which says that the density is carried along by the motion like an incompressible fluid. It is the starting point of molecular dynamics ([Lecture 5.2](../5_fluids/Intro2MD.md)).
::::

### Where it is used

| lecture | what it does there |
|:--|:--|
| [3.2 Using the partition function](../3_ensembles/nvt.md) | sums over the levels of two-level systems and oscillators |
| [3.3 Gases and molecules](../3_ensembles/gases.md) | the factor $h$, the thermal wavelength, $N!$ and symmetry numbers |
| [3.6 Quantum statistics](../3_ensembles/quantum_stat.md) | bosons and fermions when $n\lambda^3$ is not small |
| [5.2 Molecular dynamics](../5_fluids/Intro2MD.md) | classical nuclei as an approximation, and where it fails |
| [A8 Path integrals](a8_path_integrals.md) | the trace in the position basis, without the classical approximation |

### Summary

:::{list-table}
:header-rows: 1
:widths: 22 38 40

* - idea
  - key equation
  - what it says
* - density operator
  - $\langle A\rangle = \mathrm{Tr}(\rho A)$
  - quantum and statistical uncertainty in one object
* - equilibrium
  - $\rho = e^{-\beta H}/Z$, $Z = \mathrm{Tr}\,e^{-\beta H}$
  - the Boltzmann distribution, in any basis
* - classical limit
  - $Z \to \frac{1}{h}\int e^{-\beta H}dp\,dx$
  - valid when $\lambda$ is small; one state per $h$
* - identical particles
  - $Z_2 = \tfrac{1}{2}[z(\beta)^2 \pm z(2\beta)]$
  - $1/N!$ plus exchange corrections
:::

### Problems

All four problems come with worked solutions.

#### Problem 1: Populations and coherences

A two-level system has the density matrix $\rho = \begin{pmatrix} 0.75 & c \\ c & 0.25\end{pmatrix}$ with real $c$. (a) Find its entropy for $c = 0$. (b) Find the eigenvalues for a general $c$. (c) What is the largest possible $|c|$, and what kind of state does it give?

:::{admonition} **Solution**
:class: dropdown solution

(a) $S/k_B = -0.75\ln 0.75 - 0.25\ln 0.25 = 0.562$.

(b) The eigenvalues are $\tfrac{1}{2} \pm \sqrt{\tfrac{1}{16} + c^2}$.

(c) Probabilities cannot be negative, so $\sqrt{1/16 + c^2} \le 1/2$ and $|c| \le \sqrt{3}/4 = 0.433$. At that value the eigenvalues are 1 and 0: a pure state, with zero entropy, although the populations are still 0.75 and 0.25. Populations alone do not tell the entropy. The coherences are needed too.
:::

#### Problem 2: The spread of a bond

A C-H stretch has a wavenumber of 3000 cm$^{-1}$ and a reduced mass of 0.92 u. (a) Find $\theta = \hbar\omega/k_B$. (b) Find the root mean square displacement at 300 K from the quantum formula and from the classical one. (c) Which one would a classical molecular dynamics simulation give?

:::{admonition} **Solution**
:class: dropdown solution

(a) $\omega = 2\pi c\tilde{\nu} = 5.65\times 10^{14}$ s$^{-1}$, and $\theta = \hbar\omega/k_B = 4320$ K.

(b) At 300 K, $\coth(\theta/2T) = \coth(7.2) = 1$: the bond is in its ground state. $\langle x^2\rangle = \hbar/2\mu\omega = (1.055\times 10^{-34})/[2(1.53\times 10^{-27})(5.65\times 10^{14})] = 6.1\times 10^{-23}$ m$^2$, so the spread is 0.078 Å. The classical value is $k_BT/\mu\omega^2 = 8.5\times 10^{-24}$ m$^2$, a spread of 0.029 Å.

(c) The classical one, 2.7 times too narrow. It would also give the bond a heat capacity of $k_B$, where the true value is close to zero. For this reason bonds to hydrogen are often held rigid in simulations, which is closer to the truth than letting them vibrate classically.
:::

#### Problem 3: How good is the classical limit?

For a harmonic oscillator, compare the exact $Z = 1/[2\sinh(\theta/2T)]$ with the classical $Z = T/\theta$ at (a) $T = 5\,\theta$, (b) $T = \theta$ and (c) $T = \theta/5$. (d) Where do the vibrations of the bond of I$_2$, with $\theta = 309$ K, and of N$_2$, with $\theta = 3390$ K, stand at 300 K?

:::{admonition} **Solution**
:class: dropdown solution

(a) Exact $1/(2\sinh 0.1) = 4.992$ against 5: classical to 0.2%.

(b) Exact $1/(2\sinh 0.5) = 0.960$ against 1: off by 4%.

(c) Exact $1/(2\sinh 2.5) = 0.083$ against 0.2: the classical value is 2.4 times too large.

(d) I$_2$ has $T/\theta = 0.97$, the case of (b): nearly classical. N$_2$ has $T/\theta = 0.09$: frozen in its ground state, and the classical formula fails completely.
:::

#### Problem 4: When does exchange matter?

The exchange correction to the pressure of an ideal gas is $pV/Nk_BT = 1 \mp n\lambda^3/2^{5/2}$, with the upper sign for bosons. (a) Why is the pressure of bosons lower? (b) Evaluate the correction for N$_2$ at 298 K and 1 bar, where $n\lambda^3 = 1.7\times 10^{-7}$. (c) Liquid $^4$He at 4.2 K has $n = 2.2\times 10^{28}$ m$^{-3}$. Find $\lambda$ and $n\lambda^3$.

:::{admonition} **Solution**
:class: dropdown solution

(a) Bosons bunch, as if they attracted one another, and an attraction lowers the pressure. Fermions avoid one another, which raises it.

(b) $1.7\times 10^{-7}/5.66 = 3\times 10^{-8}$: far beyond the reach of any measurement. Real gases deviate from ideality because of their forces, not because of their statistics.

(c) $\lambda = h/\sqrt{2\pi mk_BT}$ with $m = 6.65\times 10^{-27}$ kg and $k_BT = 5.8\times 10^{-23}$ J gives $\lambda = 4.3$ Å, and $n\lambda^3 = (2.2\times 10^{28})(7.7\times 10^{-29}) = 1.7$. The wave packets overlap. The expansion is useless, and the full Bose statistics of Lecture 3.6 are needed. Two kelvin lower, helium becomes a superfluid.
:::
