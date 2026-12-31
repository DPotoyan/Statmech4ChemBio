---
kernelspec:
  name: python3
  display_name: Python 3
---

# B5. Path Integrals

[Slides for this page](https://dpotoyan.github.io/Statmech4ChemBio/slides/appendix_b/05_path_integrals.html)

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

- A **path integral** computes the quantum partition function $Z = \mathrm{Tr}\,e^{-\beta H}$ without knowing a single energy level. It uses only the potential energy and Gaussian integrals.
- The idea is to **cut $\beta$ into $P$ slices**. Each slice is at the high temperature $PT$, where the classical limit of [B4](04_quantum_statmech.md) holds.
- The result is exact as $P \to \infty$: **a quantum particle has the same partition function as a classical ring polymer** of $P$ beads joined by springs.
- **The size of the ring is the thermal wavelength.** A heavy or hot particle is a point. A light or cold one is spread out, and this is zero-point motion and tunneling.
- In the limit the ring is a **path in imaginary time**, weighted by $e^{-S/\hbar}$. The paths of a **Brownian particle** are weighted in the same way, with $D$ in the place of $\hbar/2m$.
:::

### Slicing the Boltzmann operator

The trouble with $e^{-\beta(K + U)}$ is that the kinetic and potential energies do not commute. [B4](04_quantum_statmech.md) showed that at high temperature this can be ignored, with an error of order $(\beta\hbar)^2$. The temperature of interest may be low. But the operator can be written as a product of $P$ identical factors, each at a temperature $P$ times higher:

$$
e^{-\beta H} = \Big(e^{-\beta H/P}\Big)^P
$$

Take the trace in the position basis and insert a complete set of position states between each pair of factors. This introduces $P$ positions $x_1, \dots, x_P$, and each factor becomes a matrix element between neighbors. For large $P$ each is the high temperature form of [B4](04_quantum_statmech.md), a free-particle Gaussian times a Boltzmann factor of the potential:

$$
\langle x_j|\,e^{-\beta H/P}\,|x_{j+1}\rangle \approx \frac{1}{\lambda_P}\,e^{-\pi(x_j - x_{j+1})^2/\lambda_P^2}\;e^{-\beta U(x_j)/P},
\qquad \lambda_P = \frac{\lambda}{\sqrt{P}}
$$

The trace closes the chain: $x_{P+1} = x_1$.

:::{important} **The discretized path integral**

$$
\begin{gathered}
Z \approx \frac{1}{\lambda_P^{\,P}}\int dx_1\cdots dx_P\;\exp\left\{-\beta\sum_{j=1}^{P}\left[\tfrac{1}{2}k_P(x_j - x_{j+1})^2 + \frac{U(x_j)}{P}\right]\right\} \\[12pt]
k_P = \frac{mP}{\beta^2\hbar^2}
\end{gathered}
$$

- $x_1, \dots, x_P$: the **beads**, $P$ copies of the particle, with $x_{P+1} = x_1$.
- $k_P$: the stiffness of a **spring** between neighboring beads. It grows with the mass and with $T^2$.
- $U/P$: each bead feels the potential, divided by $P$.
- **$P = 1$** is the classical partition function. **$P \to \infty$** is exact.
:::

The integrand is the Boltzmann factor of a classical object: a closed chain of $P$ beads with harmonic springs, in the potential $U/P$, at the temperature $T$. This is the **classical isomorphism**. Whatever can be done for a classical polymer, Monte Carlo and molecular dynamics included, can be done for a quantum particle.

```{code-cell} python
:tags: [hide-input]
# fig: pi_rings
rng = np.random.default_rng(7)
P = 48
def ring(lam):
    steps = rng.normal(0, lam / np.sqrt(2 * np.pi * P), size=(P, 2))
    walk = np.cumsum(steps, axis=0)
    bridge = walk - np.outer(np.arange(1, P + 1) / P, walk[-1])
    return bridge - bridge.mean(axis=0)
fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.6))
for ax, lam, name, col in zip(axes, [0.25, 1.0, 3.2], ["oxygen, 300 K", "proton, 300 K", "proton, 30 K"], [TEAL, ORANGE, CARDINAL]):
    r = ring(lam); r = np.vstack([r, r[0]])
    ax.plot(r[:, 0], r[:, 1], "-", color=col, lw=1.2)
    ax.plot(r[:, 0], r[:, 1], "o", color=col, ms=4)
    ax.plot([-0.5, 0.5], [-1.75, -1.75], color="black", lw=2)
    ax.text(0, -2.0, "1 Å", ha="center", fontsize=11)
    ax.set_xlim(-2.0, 2.0); ax.set_ylim(-2.15, 2.0); ax.set_aspect("equal"); ax.axis("off")
    ax.set_title(name + rf", $\lambda = {lam}$ Å", fontsize=12)
plt.tight_layout(); plt.show()
```

Fig. Ring polymers of 48 beads for a free particle with three thermal wavelengths, drawn to the same scale in two dimensions. Each is one configuration from the Boltzmann distribution of the ring.

- **The ring is as large as the thermal wavelength.** In three dimensions its radius of gyration is $\lambda/\sqrt{8\pi}$, a fifth of $\lambda$.
- **Left**: an oxygen atom at room temperature. The beads sit on top of each other, and one bead would do: the atom is classical.
- **Middle and right**: a proton at room temperature and at 30 K. The particle is in many places at once, and it feels the potential averaged over the ring.

### Reading the ring

The ring polymer turns statements about quantum mechanics into statements about the shape of a classical object.

- **The classical limit.** At high temperature or large mass the springs are stiff, the ring shrinks to a point and all beads feel the same potential. The sum of $U/P$ over the beads is $U$, and $Z$ becomes the classical integral.
- **Zero-point motion.** At low temperature the springs soften as $T^2$ and the ring swells. It cannot collapse into the bottom of a well, so the particle keeps a spread and an energy above the minimum.
- **Tunneling.** A swollen ring can have beads on both sides of a barrier that the particle could not cross classically.
- **Averages.** The density of the particle is the density of the beads, and $\langle A(x)\rangle$ is the average of $A$ over the beads and over the configurations of the ring.

:::{note} **Example: the harmonic oscillator with $P$ beads**

For $U = \tfrac{1}{2}m\omega^2x^2$ the integral over the beads is Gaussian and can be done for any $P$ (see the box below):

$$
Z_P = \frac{1}{2\sinh(P\theta_P/2)}, \qquad \cosh\theta_P = 1 + \frac{1}{2}\left(\frac{\beta\hbar\omega}{P}\right)^2
$$

Check the two limits.

**Solution.** For $P = 1$, $2\sinh(\theta_1/2) = \sqrt{2\cosh\theta_1 - 2} = \beta\hbar\omega$, so $Z_1 = 1/\beta\hbar\omega = k_BT/\hbar\omega$: the classical result. For large $P$, $\cosh\theta_P \approx 1 + \tfrac{1}{2}\theta_P^2$ gives $\theta_P = \beta\hbar\omega/P$, so $Z_P \to 1/[2\sinh(\beta\hbar\omega/2)]$: the exact quantum result.
:::

```{code-cell} python
:tags: [hide-input]
# fig: pi_converge
def ZP(x, P):
    th = np.arccosh(1 + 0.5 * (x / P)**2)
    return 1 / (2 * np.sinh(P * th / 2))
P = np.arange(1, 129)
fig, ax = plt.subplots(figsize=(6.4, 3.9))
for x, col in [(1, TEAL), (4, ORANGE), (16, CARDINAL)]:
    exact = 1 / (2 * np.sinh(x / 2))
    ax.loglog(P, ZP(x, P) / exact - 1, color=col)
ax.text(1.0, 6e-4, r"$\beta\hbar\omega = 1$", color=TEAL, fontsize=12)
ax.text(4.5, 0.3, r"4", color=ORANGE, fontsize=12)
ax.text(11, 4.0, r"16", color=CARDINAL, fontsize=12)
ax.axhline(0.01, color=GRAY, lw=1.0, ls="--")
ax.text(28, 0.013, "1%", color="black", fontsize=11)
ax.set_xlabel(r"number of beads $P$"); ax.set_ylabel(r"$Z_P/Z_{\rm exact} - 1$"); ax.set_ylim(1e-5, 3e3)
plt.show()
```

Fig. The error of the partition function of a harmonic oscillator computed with $P$ beads, for three values of $\beta\hbar\omega$.

- **The error falls as $1/P^2$** once $P$ is larger than $\beta\hbar\omega$.
- **Stiff modes and low temperatures need more beads.** The O-H stretch of water has $\beta\hbar\omega = 17$ at 300 K. Simulations of water at room temperature use about 32 beads, and the number grows as $1/T$.

### Infinitely many beads: paths in imaginary time

Label the beads by a variable $\tau_j = j\,\beta\hbar/P$ that runs from 0 to $\beta\hbar$. As $P \to \infty$ the beads trace a continuous closed curve $x(\tau)$, the spring terms become a derivative and the sums become integrals.

:::{important} **The path integral**

$$
Z = \oint\mathcal{D}x(\tau)\;e^{-S[x]/\hbar},
\qquad
S[x] = \int_0^{\beta\hbar}\left[\frac{m}{2}\left(\frac{dx}{d\tau}\right)^2 + U\big(x(\tau)\big)\right]d\tau
$$

- $\oint\mathcal{D}x(\tau)$: the sum over all closed paths, $x(\beta\hbar) = x(0)$. It is the limit of the integral over the beads.
- $\tau$: **imaginary time**. It has the units of time and the length $\beta\hbar = \hbar/k_BT$, which is 25 fs at 300 K.
- $S$: the **action** of the path in imaginary time, with the kinetic and the potential terms added.
- Paths that move a lot cost kinetic action. At high temperature only paths that stay at one point count, and $Z$ is classical.
:::

The name comes from quantum dynamics. The amplitude to go from $x_a$ to $x_b$ in a real time $t$ is Feynman's sum over paths, $\int\mathcal{D}x\,e^{iS/\hbar}$, with the action $\int(\tfrac{1}{2}m\dot{x}^2 - U)\,dt$ of classical mechanics. Replacing $t$ by $-i\tau$ turns $e^{-iHt/\hbar}$ into $e^{-H\tau/\hbar}$, the oscillating weight into a decaying one, and the minus sign in the action into a plus. **Equilibrium at temperature $T$ is quantum evolution for an imaginary time $\hbar/k_BT$.**

### The same integral for a Brownian particle

Path integrals are not only a quantum tool. The probability of a whole trajectory of a diffusing particle is of the same form. A free Brownian path is a sequence of independent Gaussian steps ([Lecture 1.3](../1_stats/RandomWalk.md)), each with variance $2D\,\Delta t$, and the product of their probabilities is

$$
P[x(t)] \;\propto\; \prod_j e^{-(x_{j+1} - x_j)^2/4D\Delta t} \;\longrightarrow\; \exp\left[-\frac{1}{4D}\int_0^t\dot{x}^2\,dt'\right]
$$

:::{important} **Two path integrals**

$$
\begin{aligned}
\text{quantum, imaginary time:}\quad & e^{-\frac{m}{2\hbar}\int\dot{x}^2d\tau} \\[12pt]
\text{Brownian, real time:}\quad & e^{-\frac{1}{4D}\int\dot{x}^2dt}
\end{aligned}
$$

- The two agree with $D \leftrightarrow \hbar/2m$ and $t \leftrightarrow \tau$. **A thermal quantum particle is a diffusing path that must return to its start after a time $\beta\hbar$.**
- With a force $F(x)$, the Brownian weight becomes $\exp\left[-\frac{1}{4D}\int(\dot{x} - \beta DF)^2dt\right]$: paths that follow the drift are the most probable.
- The most probable path between two states plays the part of the classical trajectory. For weak noise its action gives the rate of a rare transition.
:::

This is the bridge to [Module 6](../6_kinetics/02_fokker_planck.md). The Fokker-Planck equation is a Schrödinger equation in imaginary time, the ratio of the weights of a path and of its reverse is the fluctuation theorem of [Lecture 6.6](../6_kinetics/06_fluctuation_theorems.md), and the diffusion models of [Theoretical Biophysics 3.3](https://dpotoyan.github.io/TheoBiophys/diffusion-models/) generate samples by running such paths backwards.

### What it is used for

- **Nuclear quantum effects in simulations.** Path integral molecular dynamics runs classical dynamics on the ring polymers of all nuclei. It explains why heavy water melts 3.8 K above ordinary water, and it corrects the too-rigid hydrogen bonds of classical water models.
- **Proton and hydride transfer.** Rates of reactions that move a hydrogen have large isotope effects. The ring of the proton straddles the barrier, and the rate is set by the free energy of the ring's center at the barrier top ([Lecture 6.4](../6_kinetics/04_rates.md)).
- **Quantum liquids.** For bosons the rings of different atoms can link into longer rings. In liquid helium below 2.2 K the linked rings span the whole sample, which is Feynman's picture of superfluidity.
- **A test of classical simulations.** One bead is the classical simulation. If more beads change the answer, the classical treatment of that degree of freedom was not adequate.

::::{tip} **Going further: why the slicing is allowed**
:class: dropdown

For two operators that do not commute,

$$
e^{-\epsilon(K + U)} = e^{-\epsilon K}\,e^{-\epsilon U} + O\big(\epsilon^2[K, U]\big)
$$

With $\epsilon = \beta/P$ each of the $P$ factors has an error of order $1/P^2$, so the product has an error of order $1/P$, which vanishes as $P \to \infty$. This is the **Trotter product formula**:

$$
e^{-\beta(K + U)} = \lim_{P\to\infty}\Big(e^{-\beta K/P}\,e^{-\beta U/P}\Big)^P
$$

Splitting the potential symmetrically, $e^{-\epsilon U/2}e^{-\epsilon K}e^{-\epsilon U/2}$, cancels the leading error, and the total error falls as $1/P^2$. Inside a trace the two splittings give the same $Z_P$, which is why the figure shows $1/P^2$.

The matrix element of the kinetic factor is the Gaussian of [B4](04_quantum_statmech.md), $\langle x|e^{-\epsilon K}|x'\rangle = \lambda_P^{-1}e^{-\pi(x - x')^2/\lambda_P^2}$ with $\lambda_P^2 = 2\pi\hbar^2\epsilon/m$. The potential factor is diagonal in the position basis, $e^{-\epsilon U(x)}$. Their product is the link between two beads.
::::

::::{tip} **Going further: the oscillator with $P$ beads, step by step**
:class: dropdown

With $U = \tfrac{1}{2}m\omega^2x^2$ and $R = \beta\hbar\omega/P$, the exponent of the discretized path integral is a quadratic form,

$$
\begin{aligned}
\beta\sum_j\Big[\tfrac{1}{2}k_P(x_j - x_{j+1})^2 &+ \frac{m\omega^2}{2P}x_j^2\Big] \\[12pt]
&= \frac{mP}{2\beta\hbar^2}\sum_j\Big[(x_j - x_{j+1})^2 + R^2x_j^2\Big]
\end{aligned}
$$

**1. Normal modes of a ring.** The matrix of this form is the same along the whole ring, so its eigenvectors are the Fourier modes $e^{2\pi ijk/P}$, with $k = 0, \dots, P - 1$, and its eigenvalues are

$$
a_k = \frac{mP}{\beta\hbar^2}\Big[R^2 + 4\sin^2(\pi k/P)\Big]
$$

**2. A product of Gaussian integrals** ([A1](../appendix_a/a1_gaussian.md)). Each mode gives $\sqrt{2\pi/a_k}$, and the prefactor $\lambda_P^{-P} = (mP/2\pi\beta\hbar^2)^{P/2}$ cancels everything but the brackets:

$$
Z_P = \prod_{k=0}^{P-1}\Big[R^2 + 4\sin^2(\pi k/P)\Big]^{-1/2}
$$

**3. The product in closed form.** With $\cosh\theta = 1 + R^2/2$ each bracket is $2\cosh\theta - 2\cos(2\pi k/P)$, and the identity $\prod_{k=0}^{P-1}[2\cosh\theta - 2\cos(2\pi k/P)] = 2\cosh P\theta - 2 = 4\sinh^2(P\theta/2)$ gives

$$
Z_P = \frac{1}{2\sinh(P\theta/2)}
$$

The mode $k = 0$ is the center of the ring, which moves in the potential like a classical particle. The other modes are the internal vibrations of the ring, and they hold the quantum corrections.
::::

::::{tip} **Going further: identical particles, and rings that link**
:class: dropdown

For $N$ identical bosons the trace runs over symmetric states only. In the position basis this adds a sum over permutations: the chain of particle $i$ may close on the first bead of particle $\pi(i)$ in place of its own,

$$
Z = \frac{1}{N!}\sum_{\pi}\int\prod_{i,j}dx_{i,j}\;e^{-\beta U_{\text{ring}}},
\qquad x_{i,P+1} = x_{\pi(i),1}
$$

Two rings that exchange merge into one ring of $2P$ beads, three into one of $3P$, and so on. Linking costs spring energy unless the atoms are within a thermal wavelength of each other, so at high temperature only the identity permutation counts and the factor $1/N!$ is all that remains: the classical limit of [B4](04_quantum_statmech.md). When $n\lambda^3$ reaches order one, long cycles appear. A cycle that winds around the whole sample responds to the motion of the walls as a single object, and the fraction of atoms in such cycles is the superfluid fraction.

For fermions each permutation carries a sign, and the terms nearly cancel. This **sign problem** is why electrons are treated by other methods.
::::

### Where it is used

| lecture | what it does there |
|:--|:--|
| [B1 Quantum statistics](01_quantum_stat.md) | liquids that need quantum methods, hydrogen and helium |
| [5.4 Molecular dynamics](../5_fluids/04_MD.md) | the classical simulation as the one-bead limit |
| [6.1 Langevin](../6_kinetics/01_langevin.md), [6.2 Fokker-Planck](../6_kinetics/02_fokker_planck.md) | Brownian paths and the equation for their density |
| [6.4 Reaction rates](../6_kinetics/04_rates.md) | tunneling and isotope effects in rates |
| [6.6 Fluctuation theorems](../6_kinetics/06_fluctuation_theorems.md) | probabilities of whole trajectories |
| [Theoretical Biophysics 3.3 Diffusion models](https://dpotoyan.github.io/TheoBiophys/diffusion-models/) | stochastic paths run forwards and backwards |

### Summary

:::{list-table}
:header-rows: 1
:widths: 22 38 40

* - idea
  - key equation
  - what it says
* - slicing
  - $e^{-\beta H} = (e^{-\beta H/P})^P$
  - $P$ steps at a temperature $P$ times higher
* - ring polymer
  - $k_P = mP/\beta^2\hbar^2$, each bead in $U/P$
  - a quantum particle is a classical ring of beads
* - path integral
  - $Z = \oint\mathcal{D}x\,e^{-S[x]/\hbar}$
  - a sum over closed paths in imaginary time
* - Brownian paths
  - $P[x(t)] \propto e^{-\frac{1}{4D}\int\dot{x}^2dt}$
  - the same integral, with $D$ for $\hbar/2m$
:::

### Problems

All four problems come with worked solutions.

#### Problem 1: Beads for an oscillator

For a harmonic oscillator with $\beta\hbar\omega = 2$, compute $Z_P$ for $P = 1$, 2, 4 and 8 and compare with the exact value. How does the error change when $P$ is doubled?

:::{admonition} **Solution**
:class: dropdown solution

The exact value is $1/(2\sinh 1) = 0.4255$. With $\cosh\theta_P = 1 + \tfrac{1}{2}(2/P)^2$:

| $P$ | 1 | 2 | 4 | 8 |
|:--|:--|:--|:--|:--|
| $Z_P$ | 0.5000 | 0.4472 | 0.4312 | 0.4269 |
| error | 17.5% | 5.1% | 1.3% | 0.34% |

Each doubling of $P$ divides the error by about four: it falls as $1/P^2$.
:::

#### Problem 2: How big is the ring?

The thermal wavelength of a hydrogen atom at 300 K is 1.0 Å. (a) Find the radius of gyration $\lambda/\sqrt{8\pi}$ of the free ring for an electron, a proton, a deuteron and an oxygen nucleus at 300 K. (b) Which of them is not a point on the scale of a chemical bond? (c) How do the sizes change at 30 K?

:::{admonition} **Solution**
:class: dropdown solution

(a) $\lambda$ goes as $1/\sqrt{m}$. Electron: $1.0\times\sqrt{1836} = 43$ Å, radius 8.6 Å. Proton: 1.0 Å, radius 0.20 Å. Deuteron: 0.71 Å, radius 0.14 Å. Oxygen: 0.25 Å, radius 0.05 Å.

(b) A bond is about 1 Å long, and the amplitude of a vibration is about 0.1 Å. The electron is spread over many bonds: electrons are never classical in chemistry. The proton and the deuteron are spread over a distance comparable to their vibrations, and differently from each other, which is the origin of isotope effects. Oxygen is close to a point.

(c) $\lambda$ goes as $1/\sqrt{T}$: all sizes grow by $\sqrt{10} = 3.2$. In a potential the ring is also confined by the well, so these are upper limits.
:::

#### Problem 3: Which motions are quantum?

(a) Find the length of imaginary time, $\beta\hbar$, at 300 K. (b) Show that a vibration has $\hbar\omega > k_BT$ when its period is shorter than $2\pi\beta\hbar$. (c) Classify at 300 K: an O-H stretch (3600 cm$^{-1}$), an amide I vibration (1650 cm$^{-1}$), a hydrogen-bond stretch (200 cm$^{-1}$) and a collective motion of a protein (10 cm$^{-1}$).

:::{admonition} **Solution**
:class: dropdown solution

(a) $\hbar/k_BT = (1.055\times 10^{-34})/(4.14\times 10^{-21}) = 2.5\times 10^{-14}$ s, or 25 fs.

(b) The period is $2\pi/\omega$, and $\hbar\omega > k_BT$ means $\omega > 1/\beta\hbar$, so the period is below $2\pi\beta\hbar = h/k_BT = 160$ fs. In wavenumbers the border is $k_BT/hc = 209$ cm$^{-1}$.

(c) The O-H stretch has a period of 9 fs and the amide I vibration 20 fs: both are quantum and frozen in their ground states. The hydrogen-bond stretch, 170 fs, is at the border. The collective motion, 3300 fs, is classical. The slow, large motions that carry out the function of a protein are classical, and the fast local vibrations are not.
:::

#### Problem 4: The most probable path

A Brownian particle goes from $x_a$ at time 0 to $x_b$ at time $t$. (a) Show that the path that maximizes the weight $\exp[-\frac{1}{4D}\int\dot{x}^2dt']$ is a straight line at constant velocity. (b) Evaluate the weight of that path. What is it? (c) Do the same for the quantum weight over an imaginary time $\beta\hbar$ and compare with the density matrix of a free particle in [B4](04_quantum_statmech.md).

:::{admonition} **Solution**
:class: dropdown solution

(a) Maximizing the weight is minimizing $\int\dot{x}^2dt'$ at fixed end points. A small change $\delta x(t')$ that vanishes at the ends changes the integral by $-2\int\ddot{x}\,\delta x\,dt'$, which is zero for every $\delta x$ only if $\ddot{x} = 0$: constant velocity $(x_b - x_a)/t$.

(b) $\int\dot{x}^2dt' = (x_b - x_a)^2/t$, so the weight is $e^{-(x_b - x_a)^2/4Dt}$: the Gaussian of diffusion. For a free particle the most probable path carries the whole dependence on the end points, and the sum over the fluctuations around it gives only the normalization.

(c) With $1/4D \to m/2\hbar$ and $t \to \beta\hbar$ the weight is $e^{-m(x_b - x_a)^2/2\beta\hbar^2} = e^{-\pi(x_b - x_a)^2/\lambda^2}$, since $\lambda^2 = 2\pi\beta\hbar^2/m$. This is the density matrix $\langle x_a|e^{-\beta K}|x_b\rangle$, up to its normalization $1/\lambda$.
:::
