---
kernelspec:
  name: python3
  display_name: Python 3
---

# Summary of Ensembles

This page closes Module 3. It collects the ensembles of Lectures 3.1 to 3.5 and of the optional [Appendix C1](../appendix_c/01_quantum_stat.md) on one map and states what they share. It has no slide deck and no quiz. Use it for review.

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

:::{note} **What to take from Module 3**

- An **ensemble** is fixed by what the system exchanges with its surroundings. Each exchanged quantity adds one factor to the weight of a microstate.
- Each ensemble has a **partition function**, and its logarithm is a **thermodynamic potential**.
- Passing from one ensemble to the next is a **Laplace transform** of the partition function. For a large system it becomes a **Legendre transform** of the potential.
- First derivatives of $\ln$(partition function) are **mean values**. Second derivatives are **variances**, and each variance is a **response function**.
- Relative fluctuations fall as $1/\sqrt{N}$, so for a large system all ensembles give the same thermodynamics.
- The entropy and the free energies are **large deviation functions**. Thermodynamics is the law of large numbers of statistical mechanics.
:::

### One recipe, four ensembles

Every lecture of this module used the same argument. A small system shares something with a large reservoir. The reservoir's multiplicity $\Omega_R$ falls exponentially with the amount the system takes, because $\ln\Omega_R$ is smooth and the reservoir is large. The slopes of $\ln\Omega_R$ are the intensive variables: $\beta$ for energy, $\beta p$ for volume, $-\beta\mu$ for molecules.

```{code-cell} python
:tags: [hide-input]
# fig: ens_map
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

fig, ax = plt.subplots(figsize=(10.5, 4.2))
ax.set_xlim(0, 10.5); ax.set_ylim(0, 4.2); ax.axis("off")
boxes = [   # x, y, color, name, fixed, partition function, potential
    (0.1, 1.35, TEAL,     "microcanonical",      r"fixed $N,\ V,\ E$",   r"$\Omega$", r"$S = k_B\ln\Omega$"),
    (4.0, 1.35, CARDINAL, "canonical",           r"fixed $N,\ V,\ T$",   r"$Z$",      r"$F = -k_BT\ln Z$"),
    (7.65, 2.6,  ORANGE,   "grand canonical",     r"fixed $\mu,\ V,\ T$", r"$\Xi$",    r"$\Psi = -k_BT\ln\Xi$"),
    (7.65, 0.1,  PURPLE,   "isothermal-isobaric", r"fixed $N,\ p,\ T$",   r"$\Delta$", r"$G = -k_BT\ln\Delta$"),
]
w, h = 2.8, 1.5
for x, y, c, name, fixed, pf, pot in boxes:
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", fc="white", ec=c, lw=2.2))
    ax.text(x + w / 2, y + h - 0.28, name, ha="center", va="center", color=c, fontsize=13, fontweight="bold")
    ax.text(x + w / 2, y + h - 0.68, fixed, ha="center", va="center", fontsize=12)
    ax.text(x + w / 2, y + 0.32, pf + ",   " + pot, ha="center", va="center", fontsize=12)
arrows = [((2.9, 2.1), (4.0, 2.1), "exchange $E$", (3.45, 1.0)),
          ((6.8, 2.45), (7.65, 3.2), "exchange $N$", (6.55, 3.3)),
          ((6.8, 1.75), (7.65, 1.0), "exchange $V$", (6.55, 0.9))]
for a, b, label, pos in arrows:
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=20, lw=2.0, color="#343a40"))
    ax.text(*pos, label, ha="center", va="center", fontsize=12)
plt.show()
```

Fig. The ensembles of Module 3 and the steps between them.

- **Each arrow** puts the system in contact with a reservoir for one more quantity. That quantity now fluctuates, and its conjugate intensive variable is fixed in its place.
- **Each box** has a partition function that counts weighted microstates, and a potential that is its logarithm.

:::{important} **The general ensemble**

$$
p_i = \frac{1}{\mathcal{Z}}\,\exp\Big[-\beta\Big(E_i - \sum_k f_k X_{k,i}\Big)\Big]
$$

$$
-k_BT\ln\mathcal{Z} = E - TS - \sum_k f_k X_k
$$

- $X_k$: an extensive quantity that the system exchanges with a reservoir, such as $V$ or $N$. $X_{k,i}$: its value in microstate $i$.
- $f_k$: the conjugate intensive variable, defined by $dE = T\,dS + \sum_k f_k\,dX_k$. It is $-p$ for the volume and $\mu$ for the number of molecules.
- $\mathcal{Z}$: the partition function, the sum of the weights. It is $Z$, $\Xi$ or $\Delta$.
- The logarithm of $\mathcal{Z}$ is the thermodynamic potential whose natural variables are the fixed ones.
:::

```{list-table} The four ensembles.
:header-rows: 1
:widths: 24 20 30 26

* - Ensemble
  - Fixed, fluctuating
  - Partition function
  - Potential
* - Microcanonical (3.1)
  - $N, V, E$ fixed
  - $\Omega(E)$
  - $S = k_B\ln\Omega$
* - Canonical (3.1 to 3.3)
  - $N, V, T$ fixed, $E$ fluctuates
  - $Z = \sum_i e^{-\beta E_i}$
  - $F = -k_BT\ln Z$
* - Grand canonical (3.4, 3.5, C1)
  - $\mu, V, T$ fixed, $E$ and $N$ fluctuate
  - $\Xi = \sum_N e^{\beta\mu N}Z_N$
  - $\Psi = -k_BT\ln\Xi = -pV$
* - Isothermal-isobaric (3.4)
  - $N, p, T$ fixed, $E$ and $V$ fluctuate
  - $\Delta = \int e^{-\beta pV}Z\,dV/V_0$
  - $G = -k_BT\ln\Delta$
```

A microstate and a macrostate have different weights. The weight of a microstate is the reservoir's factor alone. The weight of a macrostate is that factor times the number of microstates it contains, $e^{S/k_B}$, and the competition between the two is what a free energy measures.

```{list-table} Weights of microstates and of macrostates.
:header-rows: 1
:widths: 24 32 44

* - Ensemble
  - Microstate $i$
  - Macrostate
* - Microcanonical
  - $p_i = 1/\Omega$
  - $P(X) \propto e^{S(X)/k_B}$ for an inner variable $X$
* - Canonical
  - $p_i \propto e^{-\beta E_i}$
  - $P(E) \propto e^{S(E)/k_B - \beta E}$
* - Grand canonical
  - $p_i \propto e^{-\beta(E_i - \mu N_i)}$
  - $P(E, N) \propto e^{S(E,N)/k_B - \beta(E - \mu N)}$
* - Isothermal-isobaric
  - $p_i \propto e^{-\beta(E_i + pV_i)}$
  - $P(E, V) \propto e^{S(E,V)/k_B - \beta(E + pV)}$
```

### From Laplace to Legendre

The partition functions are built from one another by summing over the quantity that has been set free:

$$
Z = \int \Omega(E)\,e^{-\beta E}\,dE, \quad\ \Xi = \sum_{N} Z_N\,e^{\beta\mu N}, \quad\ \Delta = \int Z(V)\,e^{-\beta pV}\,\frac{dV}{V_0}
$$

Each is a **Laplace transform**. No information is lost: $\Omega(E)$ can be recovered from $Z(\beta)$. For a large system the integrand is the exponential of something proportional to $N$, so the sum is dominated by its largest term (Lecture 1.1, [Appendix A2](../appendix_a/a2_laplace.md)), and the logarithm of the sum equals the logarithm of that term up to corrections of order $\ln N$.

:::{important} **Laplace transform becomes Legendre transform**

$$
F(T) = \min_E\big[E - T\,S(E)\big]
$$

$$
\Psi(\mu) = \min_N\big[F(N) - \mu N\big], \qquad G(p) = \min_V\big[F(V) + pV\big]
$$

- The minimum is over the quantity that fluctuates. It is reached at its most probable value.
- The condition for the minimum is the equality of an intensive variable with the reservoir: $\partial S/\partial E = 1/T$, $\partial F/\partial N = \mu$, $-\partial F/\partial V = p$.
- These are the Legendre transforms of Lecture 2.2 ([Appendix A5](../appendix_a/a5_legendre.md)). Statistical mechanics derives them, with a correction of order $\ln N$ that thermodynamics ignores.
:::

The figure checks both statements for $N$ two-state units of energy $\varepsilon$, the system of Lectures 3.1 and 3.2.

```{code-cell} python
:tags: [hide-input]
# fig: ens_equivalence
from math import lgamma

def ln_binom(N, n):
    return lgamma(N + 1) - lgamma(n + 1) - lgamma(N - n + 1)

fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.5, 3.9), gridspec_kw={"wspace": 0.32})
t = np.linspace(0.05, 3, 400)
ax.plot(t, 1 / (np.exp(1 / t) + 1), color=TEAL, label="canonical, any $N$")
for N, c, m in [(10, ORANGE, "s"), (100, CARDINAL, "o")]:
    n = np.arange(1, N // 2)
    beta = np.array([0.5 * (ln_binom(N, k + 1) - ln_binom(N, k - 1)) for k in n])   # d ln(Omega)/dE, in units of 1/eps
    keep = slice(None) if N == 10 else slice(4, None, 5)
    ax.plot(1 / beta[keep], n[keep] / N, m, color=c, ms=6, label=f"microcanonical, $N$ = {N}")
ax.set_xlim(0, 3); ax.set_ylim(0, 0.5)
ax.set_xlabel(r"temperature, $k_BT/\varepsilon$"); ax.set_ylabel(r"energy per unit, $E/N\varepsilon$")
ax.legend(loc="lower right")

p1 = np.exp(-1) / (1 + np.exp(-1))                       # beta*eps = 1
Ns = np.unique(np.logspace(1, 6, 26).astype(int))
gap = []
for N in Ns:
    ks = np.arange(max(0, int(p1 * N) - 3), int(p1 * N) + 4)
    largest = max(ln_binom(N, k) - k for k in ks)
    gap.append((N * np.log(1 + np.exp(-1)) - largest) / N)
bx.loglog(Ns, gap, "o", color=TEAL, ms=5, label=r"$[\ln Z - \ln(\mathrm{largest\ term})]/N$")
bx.loglog(Ns, 0.5 * np.log(2 * np.pi * Ns * p1 * (1 - p1)) / Ns, color=CARDINAL, lw=1.6, label=r"$\ln(2\pi N\sigma^2)/2N$")
bx.set_xlabel("number of units, $N$"); bx.set_ylabel("difference per unit")
bx.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0))
plt.show()
```

Fig. Two ensembles, one answer. Left: the energy against the temperature. Right: the error of keeping only the largest term of $Z$, at $k_BT = \varepsilon$.

- **Left:** in the canonical ensemble $T$ is given and $\langle E\rangle$ is computed. In the microcanonical ensemble $E$ is given and $1/T = \partial S/\partial E$ is computed by counting. With 100 units the two curves cannot be told apart.
- **Right:** $\ln Z$ and the logarithm of its largest term differ by about $\tfrac12\ln N$ in total. Per unit the difference is $5\times 10^{-4}$ at $N = 10^4$ and vanishes for a mole.

### Fluctuations and response

Because the weights are exponentials, derivatives of $\ln\mathcal{Z}$ with respect to an intensive variable bring down powers of the conjugate quantity.

:::{important} **Means and variances from the partition function**

$$
\langle X_k\rangle = \frac{\partial\ln\mathcal{Z}}{\partial(\beta f_k)}, \qquad \sigma_{X_k}^2 = \frac{\partial^2\ln\mathcal{Z}}{\partial(\beta f_k)^2} = \frac{\partial\langle X_k\rangle}{\partial(\beta f_k)}
$$

- The derivatives are taken at fixed $\beta$. For the energy the variable is $\beta$ itself: $\langle E\rangle = -\partial\ln Z/\partial\beta$ and $\sigma_E^2 = \partial^2\ln Z/\partial\beta^2$.
- The second equality is a **fluctuation-response relation**: the variance of $X_k$ at equilibrium equals the response of its mean to a change of $f_k$.
- A variance cannot be negative, so every such response function is positive. These are the stability conditions of Lecture 2.2.
:::

```{list-table} One relation, read in each lecture.
:header-rows: 1
:widths: 26 40 34

* - Fluctuating quantity
  - Variance
  - Response function
* - Energy at fixed $T$ (3.1)
  - $\sigma_E^2 = k_BT^2C_V$
  - heat capacity
* - Molecules in an open volume (3.4)
  - $\sigma_N^2 = \langle N\rangle\,nk_BT\kappa_T$
  - compressibility
* - Volume at fixed $p$ (3.4)
  - $\sigma_V^2 = k_BT\langle V\rangle\kappa_T$
  - compressibility
* - Ligands bound to a macromolecule (3.5)
  - $\sigma_N^2 = d\langle N\rangle/d\ln x$
  - slope of the binding curve
* - Occupation of one level (C1)
  - $\sigma_n^2 = \langle n\rangle(1 \pm \langle n\rangle)$
  - $\partial\langle n\rangle/\partial(\beta\mu)$
```

Means are proportional to $N$ and so are variances. The standard deviation relative to the mean is therefore of order $1/\sqrt{N}$, about $10^{-12}$ for a mole. This is why the ensembles are equivalent for thermodynamics: a quantity that is allowed to fluctuate does not, to any precision that matters. The choice of ensemble is then a matter of convenience, and the convenient one is the one in which the sum can be done.

```{list-table} Choosing an ensemble.
:header-rows: 1
:widths: 40 22 38

* - Situation
  - Ensemble
  - Why
* - An isolated system, or molecular dynamics with no thermostat
  - microcanonical
  - Newton's equations conserve the energy
* - Independent units, molecules of a gas, a system with a thermostat
  - canonical
  - $Z$ factorizes into one-unit partition functions
* - Sites that fill and empty, an open volume, identical quantum particles
  - grand canonical
  - $\Xi$ factorizes over sites or levels, and the constraint on $N$ is lifted
* - A flask on the bench, a simulation at 1 bar
  - isothermal-isobaric
  - the pressure is controlled and the volume adjusts
```

The equivalence has limits. In a small system, such as one macromolecule or a nanometer of solvent, fluctuations are the signal. At a phase transition a response function diverges and the fluctuations grow with it, which is the subject of Module 4.

### Large deviations: the common structure

Lecture 1.3 found that the average of $N$ independent variables has the distribution $P(\bar{x}\approx a) \approx e^{-NI(a)}$, with a **rate function** $I(a)$ that is the Legendre transform of the logarithm of a generating function. Statistical mechanics has the same structure, and each object of the module has a name in it. [Appendix A6](../appendix_a/a6_large_deviations.md) has the same dictionary with its derivations.

```{list-table} A dictionary between probability and statistical mechanics.
:header-rows: 1
:widths: 50 50

* - Probability (Module 1)
  - Statistical mechanics (Module 3)
* - average of $N$ variables, $\bar{x}$
  - energy per molecule $e = E/N$, density, fraction bound
* - generating function, $\ln M(k) = \ln\langle e^{kx}\rangle$
  - $\ln z(\beta)$, the free energy $-\beta f$
* - rate function, $I(a) = \max_k[ka - \ln M(k)]$
  - entropy, $s(e)/k_B = \min_\beta[\beta e + \ln z(\beta)]$
* - tilted distribution, $p(x)\,e^{kx}/M(k)$
  - Boltzmann distribution, with $k = -\beta$
* - derivatives of $\ln M$ are cumulants
  - derivatives of $\ln\mathcal{Z}$ are means and variances
* - Gaussian near the minimum of $I$ (central limit theorem)
  - Gaussian fluctuations with variance set by a response function
* - law of large numbers
  - thermodynamics
```

Two statements summarize the module in this language.

- **The entropy is the rate function of the isolated system.** For an inner variable $X$ of an isolated system, $P(X) \propto e^{S(X)/k_B}$. This is Einstein's reading of Boltzmann's formula, and the maximum of $S$ is the equilibrium state.
- **A free energy is the rate function of a system in contact with a reservoir.** At fixed $T$, $P(X) \propto e^{-\beta F(X)}$, and the minimum of $F$ is the equilibrium state. The free energy profiles of Lecture 3.2, the density fluctuations of Lecture 3.4 and the binding polynomial of Lecture 3.5 are all this statement.

:::{tip} **Going further: the Boltzmann distribution as a tilted distribution**
:class: dropdown

Take $N$ independent units, each with $g$ states of energies $\varepsilon_j$, and choose a microstate of the whole system at random with all $g^N$ equally likely. The energy per unit $e$ is an average of $N$ independent variables. Its generating function at $k = -\beta$ is

$$
M(-\beta) = \frac{1}{g}\sum_j e^{-\beta\varepsilon_j} = \frac{z(\beta)}{g}
$$

Cramér's theorem (Lecture 1.3) gives $P(e) \approx e^{-NI(e)}$ with $I(e) = \max_\beta[-\beta e - \ln z(\beta)] + \ln g$. The same probability is $\Omega(E)/g^N$ by counting, so

$$
\frac{s(e)}{k_B} = \frac{\ln\Omega}{N} = \ln g - I(e) = \min_\beta\big[\beta e + \ln z(\beta)\big]
$$

The entropy per unit is the Legendre transform of $\ln z$, and the minimizing $\beta$ satisfies $e = -\partial\ln z/\partial\beta$: it is the temperature at which the mean energy is $e$.

Now put the system in a bath at $\beta_0$. Every microstate is reweighted by $e^{-\beta_0E}$, which is the **exponential tilt** that large deviation theory uses to make a rare value typical. The distribution of the energy becomes

$$
P_{\beta_0}(e) \approx e^{-NJ(e)}, \qquad J(e) = \beta_0e - \frac{s(e)}{k_B} + \ln z(\beta_0)
$$

With $f = -k_BT_0\ln z(\beta_0)$ this is $J(e) = \beta_0\big[e - T_0s(e) - f(T_0)\big]$.

The rate function $J$ is the free energy of the macrostate $e$ above its minimum, in units of $k_BT_0$. It vanishes at the equilibrium energy $e^*$ and is positive elsewhere. Its curvature there gives the central limit theorem of the energy:

$$
J''(e^*) = -\frac{s''(e^*)}{k_B} = \frac{1}{k_BT_0^2\,c_V} \quad\Longrightarrow\quad \sigma_E^2 = \frac{N}{J''(e^*)} = k_BT_0^2\,C_V
$$

where $c_V = C_V/N$. The fluctuation formula of Lecture 3.1 is the Gaussian approximation to a rate function. Replace the energy by the number of molecules and $\beta$ by $-\beta\mu$, and the same three lines give the grand canonical results of Lecture 3.4.
:::

:::{tip} **Going further: when the ensembles disagree**
:class: dropdown

The Legendre transform that takes $s(e)$ to $\ln z(\beta)$ can be inverted only if $s(e)$ is **concave**. If it is, each $\beta$ selects one energy, each energy is selected by one $\beta$, and the two ensembles carry the same information.

Suppose instead that $s(e)$ has a dip, a range of $e$ where it lies below its own tangent line. Then:

- In the microcanonical ensemble the dip is a region where $\partial^2s/\partial e^2 > 0$: the temperature falls as the energy rises, a negative heat capacity.
- In the canonical ensemble the weight $e^{N[s(e)/k_B - \beta e]}$ has two maxima of equal height at one particular $\beta$. The energies in the dip are exponentially unlikely at every temperature. The system is found in one of two states, and the distribution of the energy has two peaks.
- $\ln z(\beta)$ computed from the transform sees only the tangent line across the dip, the **concave hull** of $s$. In the limit of large $N$ it has a kink at that $\beta$: a jump in the mean energy, which is a latent heat.

This is a first-order phase transition. The two-state folding of Lecture 3.5, with its two-peaked distribution of the enthalpy at the melting temperature, is the small-system version. For large systems with short-range forces the dip is filled by states in which two phases coexist, $s(e)$ becomes a straight line there, and the ensembles agree again. For small systems and for long-range forces, such as gravity, the dip is real and the ensembles differ.
:::

### The module on one page

```{list-table}
:header-rows: 1
:widths: 22 38 40

* - Lecture
  - System and partition function
  - Main results
* - 3.1 Counting to Boltzmann
  - any system in a bath, $Z = \sum_i e^{-\beta E_i}$
  - $1/T = \partial S/\partial E$, the Boltzmann distribution, $F = -k_BT\ln Z$, $\sigma_E^2 = k_BT^2C_V$
* - 3.2 Using the partition function
  - independent units, $Z = z^N$
  - two-level system, harmonic oscillator, Einstein solid, free energy of a state
* - 3.3 Gases and molecules
  - identical molecules, $Z = z^N/N!$
  - Maxwell-Boltzmann, equipartition, the entropy and chemical potential of a gas, equilibrium constants
* - 3.4 Open systems
  - a volume or a surface with a reservoir, $\Xi = \sum_N e^{\beta\mu N}Z_N$
  - $pV = k_BT\ln\Xi$, Poisson counts, the Langmuir isotherm, constant pressure
* - 3.5 Binding and cooperativity
  - one macromolecule, $\Xi = \sum_N w_Nx^N$
  - binding curves, the Hill coefficient, MWC allostery, helix-coil and two-state transitions
* - C1 Quantum statistics (optional)
  - identical particles on levels, $\Xi = \prod_i\xi_i$
  - Bose-Einstein and Fermi-Dirac, Planck, Debye, the Fermi gas
```

Every system of this module was made of independent parts: units, molecules, sites, levels. Module 4 turns on the interactions between them, where the partition function no longer factorizes and phase transitions appear.

### Review problems

Four problems that cross the lectures, each with a worked solution.

#### Problem 1: Which ensemble?

Name the ensemble that fits each case and the partition function you would compute. (a) The fraction of an antibody's two binding sites that are occupied at a given antigen concentration. (b) The heat capacity of a crystal. (c) The density of liquid water at 1 bar and 298 K from a simulation. (d) The temperature of a cluster of 50 argon atoms flying through a vacuum with a known total energy.

:::{admonition} **Solution**
:class: dropdown solution

(a) Grand canonical. The antibody exchanges antigen with the solution, whose concentration fixes $\mu$. Compute the binding polynomial $\Xi(x)$ of one antibody (Lecture 3.5).

(b) Canonical. The number of atoms is fixed and the modes are independent, so $Z$ is a product over modes (Lecture 3.2 and Appendix C1).

(c) Isothermal-isobaric. The pressure is fixed and the volume is the quantity to be found, $\langle V\rangle = -\partial\ln\Delta/\partial(\beta p)$ (Lecture 3.4).

(d) Microcanonical. The cluster exchanges nothing, so $E$ is fixed and $1/T = \partial S/\partial E$ with $S = k_B\ln\Omega(E)$ (Lecture 3.1). With only 50 atoms the answer differs measurably from the canonical one.
:::

#### Problem 2: One system, two ensembles

$N$ units each have two states, of energies 0 and $\varepsilon$. (a) Find $E(T)$ in the canonical ensemble. (b) Find $T(E)$ in the microcanonical ensemble from $\Omega = \binom{N}{n}$ with $n = E/\varepsilon$ and Stirling's approximation. (c) Show that the two results are the same relation.

:::{admonition} **Solution**
:class: dropdown solution

(a) $Z = (1 + e^{-\beta\varepsilon})^N$, so

$$
E = -\frac{\partial\ln Z}{\partial\beta} = \frac{N\varepsilon}{e^{\beta\varepsilon} + 1}
$$

(b) With Stirling's approximation $\ln\Omega = -N[x\ln x + (1 - x)\ln(1 - x)]$, where $x = n/N$. Then

$$
\frac{1}{k_BT} = \frac{\partial\ln\Omega}{\partial E} = \frac{1}{N\varepsilon}\frac{\partial\ln\Omega}{\partial x} = \frac{1}{\varepsilon}\ln\frac{1 - x}{x}
$$

(c) Solving (b) for $x$ gives $(1 - x)/x = e^{\beta\varepsilon}$, or $x = 1/(e^{\beta\varepsilon} + 1)$, which is (a). The agreement rests on Stirling's approximation, that is on large $N$. The figure above shows the difference for $N = 10$.
:::

#### Problem 3: A cubic micrometer of water

A cube of liquid water, 1 µm on a side, is at 298 K. Water has $n = 3.33\times 10^{28}$ m$^{-3}$, $\kappa_T = 4.5\times 10^{-10}$ Pa$^{-1}$ and $C_V = 74.5$ J/(mol K). Find (a) $\sigma_N/\langle N\rangle$ if the cube is an open region of a larger volume, (b) $\sigma_V/\langle V\rangle$ if it is a droplet of fixed $N$ at fixed pressure, (c) $\sigma_E$ at fixed $N$ and $V$, compared with $C_VT$. (d) Repeat (a) for a cube 10 nm on a side.

:::{admonition} **Solution**
:class: dropdown solution

The cube holds $\langle N\rangle = nV = 3.33\times 10^{10}$ molecules, or $5.5\times 10^{-14}$ mol.

(a) $\sigma_N^2/\langle N\rangle = nk_BT\kappa_T = 0.062$, so $\sigma_N/\langle N\rangle = \sqrt{0.062/3.33\times 10^{10}} = 1.4\times 10^{-6}$.

(b) $\sigma_V/\langle V\rangle = \sqrt{k_BT\kappa_T/V} = \sqrt{(4.12\times 10^{-21})(4.5\times 10^{-10})/10^{-18}} = 1.4\times 10^{-6}$. It is the same number as in (a): a fluctuation of the density can be seen as molecules crossing a fixed boundary or as a boundary moving around fixed molecules.

(c) $C_V = 4.1\times 10^{-12}$ J/K, and $\sigma_E = \sqrt{k_BT^2C_V} = 2.2\times 10^{-15}$ J. That is $5\times 10^{5}\ k_BT$, large on the molecular scale, and $1.8\times 10^{-6}$ of $C_VT$.

(d) The volume is $10^6$ times smaller, so the relative fluctuation is $10^3$ times larger: $1.4\times 10^{-3}$, with $\langle N\rangle = 33\,300$. All three ratios scale as $1/\sqrt{N}$. At one micrometer every ensemble gives the same water. At a few nanometers the difference starts to show.
:::

#### Problem 4: The largest term of a grand partition function

For an ideal gas $Z_N = (V/\lambda^3)^N/N!$. Write $a = e^{\beta\mu}V/\lambda^3$. (a) Sum the series for $\Xi$. (b) Find the largest term of the series and its logarithm. (c) Compare $\ln\Xi$ with the logarithm of the largest term for $a = 10^{20}$.

:::{admonition} **Solution**
:class: dropdown solution

(a) $\Xi = \sum_N a^N/N! = e^a$, so $\ln\Xi = a$. Since $\langle N\rangle = \partial\ln\Xi/\partial(\beta\mu) = a$, this is $pV = \langle N\rangle k_BT$.

(b) The ratio of successive terms is $a/N$, which passes through 1 at $N^* = a$: the largest term is at the mean. With Stirling's formula $\ln N! = N\ln N - N + \tfrac12\ln(2\pi N)$,

$$
\ln\frac{a^{N^*}}{N^*!} = a\ln a - a\ln a + a - \tfrac12\ln(2\pi a) = a - \tfrac12\ln(2\pi a)
$$

(c) For $a = 10^{20}$, $\ln\Xi = 10^{20}$ and the largest term falls short by $\tfrac12\ln(2\pi\times 10^{20}) = 24$. One term out of about $10^{10}$ that contribute carries the whole logarithm to 19 digits. This is the sense in which $\Psi(\mu) = \min_N[F(N) - \mu N]$: the sum over $N$ may be replaced by its largest term, and the Laplace transform by a Legendre transform.
:::
