---
kernelspec:
  name: python3
  display_name: Python 3
---

# Open Systems

[Slides for this lecture](https://dpotoyan.github.io/Statmech4ChemBio/slides/3_ensembles/npt.html)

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

- A system that exchanges energy and molecules with a reservoir has microstates with probability proportional to $e^{-\beta(E - \mu N)}$. The reservoir sets the temperature and the **chemical potential** $\mu$.
- The normalization is the **grand partition function** $\Xi = \sum_N e^{\beta\mu N}Z_N$. Its logarithm is the **grand potential**, $\Psi = -k_BT\ln\Xi = -pV$.
- The mean number of molecules and its fluctuations are derivatives of $\ln\Xi$ with respect to $\mu$. The variance of $N$ measures the **compressibility**.
- In an ideal gas the number of molecules in an open volume has a **Poisson distribution**, with variance equal to the mean.
- For independent adsorption sites $\Xi$ factorizes, and the coverage follows the **Langmuir isotherm**, $\theta = p/(p + p_0)$.
- At constant pressure the volume fluctuates, and the potential is the Gibbs free energy. Each ensemble is a **Laplace transform** of the one before, and each potential a **Legendre transform**.

:::

### Counting molecules in a small volume

A confocal microscope collects fluorescence from a volume of about one femtoliter, $10^{-15}$ L, inside a much larger sample. At a concentration of 1 nM that volume holds 0.6 molecules on average. The number actually present changes from moment to moment as molecules diffuse in and out, and the fluctuations are the signal of fluorescence correlation spectroscopy.

```{code-cell} python
:tags: [hide-input]
# fig: npt_counts
from math import factorial
rng = np.random.default_rng(7)
n_total, fraction, frames = 400, 0.006, 4000              # ideal gas molecules in a box, and the part of the box observed
counts = (rng.random((frames, n_total)) < fraction).sum(axis=1)     # independent snapshots of the count
mean = counts.mean(); N = np.arange(0, 10)
poisson = np.array([mean**k * np.exp(-mean) / factorial(k) for k in N])

fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.5), gridspec_kw={"wspace": 0.38, "width_ratios": [1.5, 1]})
ax.step(np.arange(120), counts[:120], where="mid", color=TEAL, lw=1.6)
ax.axhline(mean, color=GRAY, lw=1.2, ls="--"); ax.text(121.5, mean, "mean", fontsize=12.5, va="center")
ax.set_xlabel("snapshot"); ax.set_ylabel("molecules in the volume, $N$"); ax.set_xlim(0, 120); ax.set_ylim(0, 9)

bx.bar(N, np.bincount(counts, minlength=10)[:10] / frames, color=TEAL, width=0.7, label="counted")
bx.plot(N, poisson, "o-", color=CARDINAL, ms=6, lw=1.6, label="Poisson")
bx.set_xlabel("molecules in the volume, $N$"); bx.set_ylabel("probability"); bx.set_xticks(N[::2]); bx.legend()
plt.show()
```

Fig. A simulation of an ideal gas of 400 molecules in a box, observed through a window that covers 0.6% of the volume. Left: the number of molecules in the window in 120 successive snapshots. Right: the distribution of that number over 4000 snapshots (bars) and a Poisson distribution with the same mean (red).

- **The number is not fixed.** With 2.4 molecules on average, the window holds anything from none to seven.
- **The fluctuations are as large as the mean.** A count of zero is common.
- **The distribution is known in advance.** It is the Poisson distribution of Lecture 1.2, and this lecture shows why.

The small volume is an **open system**: it exchanges molecules, as well as energy, with the rest of the sample. So is a binding site on a protein, a pore in a zeolite, a surface under a gas and a cell in a medium. The ensembles so far fixed $N$. This lecture asks:

- **What is the probability of a state** when the number of molecules can change?
- **What property of the surroundings sets the mean number**, as temperature sets the mean energy?
- **How large are the fluctuations** of the number, and what do they measure?

### A system that exchanges molecules

Lecture 3.1 placed a system in a bath, allowed energy to pass, and counted the microstates of the bath. The same argument works with one more wall opened.

```{code-cell} python
:tags: [hide-input]
# fig: npt_reservoir
from matplotlib.patches import Rectangle
fig, axes = plt.subplots(1, 3, figsize=(10, 3.1), gridspec_kw={"wspace": 0.08})
rng = np.random.default_rng(3)
panels = [("isolated", "fixed $N, V, E$", "black", 3.2, []),
          ("in a heat bath", "fixed $N, V, T$", CARDINAL, 3.2, ["$E$"]),
          ("open", r"fixed $\mu, V, T$", CARDINAL, 1.4, ["$E$", "$N$"])]
for ax, (name, fixed, wall, lw, flows) in zip(axes, panels):
    ax.add_patch(Rectangle((0, 0), 6, 4.2, facecolor=TEAL, alpha=0.13, lw=0))
    ax.add_patch(Rectangle((1.7, 1.0), 2.6, 2.2, facecolor="white", edgecolor=wall, lw=lw, ls="--" if "$N$" in flows else "-"))
    pts = rng.random((70, 2)) * [6, 4.2]
    ax.plot(pts[:, 0], pts[:, 1], "o", color=TEAL, ms=3.5)
    for k, f in enumerate(flows):
        y = 2.5 - 0.8 * k
        ax.annotate("", xy=(5.3, y), xytext=(3.7, y), arrowprops=dict(arrowstyle="<->", color="black", lw=1.6))
        ax.text(5.42, y, f, fontsize=13, va="center")
    ax.text(3.0, 4.45, name, fontsize=13.5, ha="center"); ax.text(3.0, -0.55, fixed, fontsize=13, ha="center")
    ax.set_xlim(-0.1, 6.1); ax.set_ylim(-0.9, 4.9); ax.axis("off")
plt.show()
```

Fig. Three ways to hold a system (white) inside its surroundings (shaded). Left: isolated, behind insulating walls. Middle: walls that pass heat. Right: walls that pass heat and molecules.

- **Each ensemble opens one more wall.** What passes through the wall fluctuates in the system.
- **The surroundings fix the conjugate variable instead:** the temperature for energy, the chemical potential for molecules.
- **The system need not have real walls.** Any region of a larger sample is open in this sense.

Let the system and its reservoir together be isolated, with total energy $E_{\rm tot}$ and total number $N_{\rm tot}$. The probability that the system is in a microstate $i$ with energy $E_i$ and $N_i$ molecules is proportional to the number of microstates left to the reservoir, $\Omega_R(E_{\rm tot} - E_i,\,N_{\rm tot} - N_i)$. The system is small, so $\ln\Omega_R$ can be expanded to first order in both arguments. The two slopes are known from Lectures 2.1 and 3.1:

$$
\frac{\partial\ln\Omega_R}{\partial E} = \frac{1}{k_BT} = \beta, \qquad \frac{\partial\ln\Omega_R}{\partial N} = -\frac{\mu}{k_BT} = -\beta\mu
$$

so $\ln\Omega_R = \text{constant} - \beta E_i + \beta\mu N_i$.

:::{important} **Grand canonical distribution**

$$
p_i = \frac{e^{-\beta(E_i - \mu N_i)}}{\Xi}
$$

- $E_i$, $N_i$: the energy and the number of molecules of microstate $i$ of the system.
- $\mu$: the chemical potential of the reservoir, the free energy it gives up per molecule supplied.
- $\Xi$: the normalization, a sum over the microstates with every possible number of molecules.
- The reservoir enters only through $T$ and $\mu$. This is the **grand canonical ensemble**.
:::

Each added molecule multiplies the weight of a state by $e^{\beta\mu}$. A high chemical potential in the surroundings pushes molecules into the system, as a high temperature pushes in energy. For a dilute gas or solute $\mu = \mu^\circ + k_BT\ln(c/c^\circ)$, so $e^{\beta\mu}$ is proportional to the concentration outside: raising the concentration tenfold makes every state with one more molecule ten times as likely.

:::{tip} **Going further: the same distribution from maximum entropy**
:class: dropdown

Lecture 1.4 found the Boltzmann distribution as the distribution of largest entropy with a fixed mean energy. With a second constraint, a fixed mean number of molecules, maximize

$$
\begin{aligned}
-\sum_i p_i\ln p_i &- \alpha\Big(\sum_i p_i - 1\Big) - \beta\Big(\sum_i p_iE_i - \langle E\rangle\Big) \\
&- \gamma\Big(\sum_i p_iN_i - \langle N\rangle\Big)
\end{aligned}
$$

Setting the derivative with respect to $p_i$ to zero gives $p_i \propto e^{-\beta E_i - \gamma N_i}$. Each constraint brings one Lagrange multiplier ([Appendix A5](../appendix_a/a5_legendre.md)), and each multiplier is an intensive variable of thermodynamics: $\beta = 1/k_BT$ and $\gamma = -\mu/k_BT$.

The pattern continues. Fixing the mean volume brings a multiplier $\beta p$ and the constant pressure ensemble at the end of this lecture. Fixing the mean magnetization of a magnet brings the magnetic field. An ensemble is a statement of what is known on average.
:::

### The grand partition function and the grand potential

Group the microstates by their number of molecules. The inner sum over the states at fixed $N$ is the canonical partition function $Z_N = Z(N, V, T)$ of the earlier lectures.

:::{important} **Grand partition function and grand potential**

$$
\Xi(\mu, V, T) = \sum_{N=0}^{\infty}e^{\beta\mu N}\,Z_N, \qquad \Psi = -k_BT\ln\Xi = -pV
$$

- $Z_N$: the canonical partition function of the system with $N$ molecules.
- $\Psi = E - TS - \mu N$: the **grand potential**, the thermodynamic potential with natural variables $T$, $V$, $\mu$ (Lecture 2.2).
- $pV = k_BT\ln\Xi$: the grand partition function gives the equation of state directly.
- $e^{\beta\mu N}Z_N/\Xi$ is the probability that the system holds $N$ molecules.
:::

The identification follows the route of Lecture 3.1. The sum over $N$ has a sharp largest term, at the mean number, so $\ln\Xi \approx \beta\mu N + \ln Z_N = -\beta(F - \mu N)$ and $-k_BT\ln\Xi = F - \mu N = E - TS - \mu N$. The Euler relation $E = TS - pV + \mu N$ of Lecture 2.2 turns this into $-pV$.

:::{tip} **Going further: the free energy of a density fluctuation**
:class: dropdown

**Three partition functions.** Each ensemble is obtained from the previous one by letting a variable fluctuate, weighting it with an exponential, and summing:

$$
Z(\beta) = \sum_E\Omega(E)\,e^{-\beta E}, \qquad \Xi(\mu) = \sum_N Z_N\,e^{\beta\mu N}
$$

These are Laplace transforms, or generating functions. For a large system each sum is dominated by its largest term ([Appendix A2](../appendix_a/a2_laplace.md)), and taking the logarithm gives a Legendre transform (Lecture 2.2):

$$
F = \min_E\left[E - TS(E)\right], \qquad \Psi = \min_N\left[F(N) - \mu N\right]
$$

**The distribution of the density.** The probability that an open volume $V$ holds $N$ molecules is $p(N) = e^{\beta\mu N}Z_N/\Xi = e^{-\beta[F(N) - \mu N - \Psi]}$. Write the free energy as $F = V f(n)$, with $f$ the free energy per unit volume at the density $n = N/V$, and use $\Psi = -pV$:

$$
p(n) \approx e^{-V\,I(n)}, \qquad I(n) = \beta\left[f(n) - \mu n + p\right]
$$

This is a large deviation principle (Lecture 1.3, [Appendix A6](../appendix_a/a6_large_deviations.md)), with the volume in the role of the number of trials.

- **The minimum** is where $f'(n) = \mu$: the density at which the chemical potential of the system equals that of the reservoir. There $I = 0$.
- **The curvature** at the minimum is $\beta f''(n) = \beta/(n^2\kappa_T)$, which gives Gaussian fluctuations with $\sigma_N^2 = \langle N\rangle\,nk_BT\kappa_T$, the formula of the next section.
- **For the ideal gas** $f = k_BT\,n[\ln(n\lambda^3) - 1]$, and with $\bar n$ the mean density the rate function is $I(n) = n\ln(n/\bar n) - n + \bar n$, which is the rate function of the Poisson distribution.
- **Two minima of equal depth** are two phases in equilibrium, a liquid and its vapor at the same $\mu$ and $p$. The barrier between them is the free energy of the interface. Modules 4 and 5 start from here.
:::

### Averages and fluctuations of the number

The chemical potential multiplies $N$ in the exponent, as $\beta$ multiplied $E$. Differentiating $\ln\Xi$ with respect to $\beta\mu$ therefore brings down $N$, and a second derivative gives the variance.

:::{important} **Mean and variance of the number of molecules**

$$
\langle N\rangle = \frac{\partial\ln\Xi}{\partial(\beta\mu)}, \qquad \sigma_N^2 = k_BT\left(\frac{\partial\langle N\rangle}{\partial\mu}\right)_{T,V} = \langle N\rangle\,n\,k_BT\,\kappa_T
$$

- $\sigma_N^2 = \partial^2\ln\Xi/\partial(\beta\mu)^2$: $\ln\Xi$ generates the cumulants of $N$, as $\ln Z$ generates those of $E$ (Lecture 3.1).
- $\kappa_T = -\frac{1}{V}(\partial V/\partial p)_T$: the isothermal compressibility. $n = \langle N\rangle/V$: the number density.
- **A fluctuation is a response.** The variance of $N$ is how strongly the mean number responds to a change of $\mu$.
- $\sigma_N/\langle N\rangle \propto 1/\sqrt{\langle N\rangle}$: for a macroscopic volume the number is sharp, and the open and the closed system have the same thermodynamics.
:::

For an ideal gas $\kappa_T = 1/p$ and $nk_BT\kappa_T = 1$: the variance equals the mean. In a liquid the molecules are packed against each other and the fluctuations are much smaller.

:::{note} **Example: number fluctuations in water**

Liquid water at 298 K has a number density of $3.33\times 10^{28}$ m$^{-3}$ and a compressibility $\kappa_T = 4.5\times 10^{-10}$ Pa$^{-1}$. Find the mean and the standard deviation of the number of molecules in a cube of 1 nm$^3$, and compare with an ideal gas of the same density.

**Solution.** The mean is $\langle N\rangle = 3.33\times 10^{28}\times 10^{-27} = 33$. The ratio of the variance to the mean is

$$
n\,k_BT\,\kappa_T = (3.33\times 10^{28})(4.11\times 10^{-21})(4.5\times 10^{-10}) = 0.062
$$

so $\sigma_N = \sqrt{33\times 0.062} = 1.4$. An ideal gas would have $\sigma_N = \sqrt{33} = 5.8$. The variance is sixteen times smaller than in a gas, because a molecule cannot enter a region that is already full. The opposite extreme is a fluid near its critical point, where $\kappa_T$ diverges, the density fluctuates over distances comparable to the wavelength of light, and the fluid turns milky.
:::

:::{tip} **Going further: number fluctuations and the compressibility**
:class: dropdown

The step from $(\partial\langle N\rangle/\partial\mu)_{T,V}$ to the compressibility uses two thermodynamic relations.

**First,** the grand potential $\Psi = -pV$ has the differential $d\Psi = -S\,dT - p\,dV - N\,d\mu$. Its derivative with respect to $\mu$ at fixed $T$ and $V$ is $-N$, and since $\Psi = -pV$ this is also $-V(\partial p/\partial\mu)_T$. So

$$
\left(\frac{\partial p}{\partial\mu}\right)_T = n
$$

which is the Gibbs-Duhem relation of Lecture 2.2 at constant temperature.

**Second,** the density of a one-component fluid at fixed temperature depends on $\mu$ only through the pressure, so by the chain rule

$$
\left(\frac{\partial n}{\partial\mu}\right)_T = \left(\frac{\partial n}{\partial p}\right)_T\left(\frac{\partial p}{\partial\mu}\right)_T = n\kappa_T\cdot n
$$

where $\kappa_T = \frac{1}{n}(\partial n/\partial p)_T$ is the compressibility written with the density. Multiplying by $V$ and by $k_BT$:

$$
\sigma_N^2 = k_BT\left(\frac{\partial\langle N\rangle}{\partial\mu}\right)_{T,V} = k_BT\,V\,n^2\kappa_T = \langle N\rangle\,n\,k_BT\,\kappa_T
$$

The compressibility is never negative, because a variance is never negative: this is the stability condition of Lecture 2.2, now with a reason. Scattering experiments measure the left side directly. The intensity of light or X-rays scattered at small angles is proportional to $\sigma_N^2/\langle N\rangle$.
:::

### The ideal gas, opened

Lecture 3.3 found $Z_N = (V/\lambda^3)^N/N!$ for the ideal gas. The sum over $N$ is then the series of the exponential function:

$$
\Xi = \sum_{N=0}^{\infty}\frac{1}{N!}\left(\frac{e^{\beta\mu}V}{\lambda^3}\right)^{N} = \exp\left(\frac{e^{\beta\mu}V}{\lambda^3}\right)
$$

Three results of the earlier lectures follow in one line each. The mean number is $\langle N\rangle = \partial\ln\Xi/\partial(\beta\mu) = e^{\beta\mu}V/\lambda^3$, which is $\mu = k_BT\ln(n\lambda^3)$. The equation of state is $pV = k_BT\ln\Xi = \langle N\rangle k_BT$. And the probability of $N$ molecules is the term $N$ of the series divided by its sum.

:::{important} **Number of molecules in an open volume of ideal gas**

$$
p(N) = \frac{\langle N\rangle^N}{N!}\,e^{-\langle N\rangle}, \qquad \sigma_N^2 = \langle N\rangle
$$

- A **Poisson distribution**, with one parameter, the mean $\langle N\rangle = nV$.
- It holds for any solute dilute enough that the molecules do not interact, in any volume, however small.
- The relative fluctuation is $\sigma_N/\langle N\rangle = 1/\sqrt{\langle N\rangle}$.
- Deviations from $\sigma_N^2 = \langle N\rangle$ are a sign of interactions: smaller for repulsion, larger for attraction.
:::

:::{note} **Example: air by the cubic micrometer and by the cubic nanometer**

Air at 298 K and 1 bar has $n = 2.4\times 10^{25}$ molecules per m$^3$. Find the mean number and its relative fluctuation in a cube with an edge of 1 µm, and in a cube with an edge of 10 nm.

**Solution.**

- **1 µm:** $V = 10^{-18}$ m$^3$, $\langle N\rangle = 2.4\times 10^{7}$, $\sigma_N = \sqrt{\langle N\rangle} = 4900$, a relative fluctuation of 0.02%.
- **10 nm:** $V = 10^{-24}$ m$^3$, $\langle N\rangle = 24$, $\sigma_N = 4.9$, a relative fluctuation of 20%.

The density of air is a sharp quantity on the scale of a micrometer and a noisy one on the scale of nanometers. These fluctuations of density scatter light, more strongly at short wavelengths, which is why the sky is blue.
:::

### Adsorption: the Langmuir isotherm

A solid surface under a gas offers $M$ sites where a molecule can bind. Take the simplest model: each site is empty, with energy 0, or holds one molecule with energy $-\varepsilon$, and the sites do not affect each other. The surface exchanges molecules with the gas, which acts as the reservoir.

Independent sites factorize, as independent units did in Lecture 3.2: $\Xi = \xi^M$, where $\xi$ is the grand partition function of one site. It has two terms, for $N = 0$ and $N = 1$:

$$
\xi = 1 + e^{\beta(\mu + \varepsilon)}
$$

The second term divided by the sum is the probability that the site is occupied, the **coverage** $\theta$. Substituting the chemical potential of the gas, $e^{\beta\mu} = n\lambda^3 = p\lambda^3/k_BT$, expresses it through the pressure.

:::{important} **Langmuir isotherm**

$$
\theta = \frac{\langle N\rangle}{M} = \frac{1}{e^{-\beta(\mu + \varepsilon)} + 1} = \frac{p}{p + p_0}, \qquad p_0 = \frac{k_BT}{\lambda^3}\,e^{-\varepsilon/k_BT}
$$

- $\theta$: the fraction of sites occupied. $\varepsilon$: the binding energy of a molecule to a site.
- $p_0$: the pressure at which half of the sites are occupied. Strong binding and low temperature make it small.
- $\theta \approx p/p_0$ at low pressure, and $\theta \to 1$ at high pressure, where the surface saturates.
- The variance of the occupation of a site is $\theta(1 - \theta)$, largest at half coverage.
:::

```{code-cell} python
:tags: [hide-input]
# fig: npt_langmuir
h, kB, amu, R = 6.62607e-34, 1.380649e-23, 1.66054e-27, 8.314
half_pressure = lambda T, eps=40e3, M=28.01: kB * T / (h / np.sqrt(2 * np.pi * M * amu * kB * T))**3 * np.exp(-eps / (R * T)) / 1e5   # bar

fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"wspace": 0.3})
p = np.linspace(0, 10, 400)
for T, col, (tx, ty) in [(298, TEAL, (2.6, 0.9)), (325, ORANGE, (5.0, 0.56)), (350, CARDINAL, (6.6, 0.33))]:
    ax.plot(p, p / (p + half_pressure(T)), color=col); ax.text(tx, ty, f"{T} K", color=col, fontsize=13)
ax.set_xlabel("pressure (bar)"); ax.set_ylabel(r"coverage, $\theta$"); ax.set_xlim(0, 10); ax.set_ylim(0, 1.03)

x = np.linspace(-7, 7, 300); theta = 1 / (1 + np.exp(-x))
bx.plot(x, theta, color=TEAL); bx.plot(x, theta * (1 - theta), color=ORANGE)
bx.text(2.2, 0.80, r"coverage, $\theta$", color=TEAL, fontsize=13); bx.text(0.9, 0.31, r"variance, $\theta(1 - \theta)$", color=ORANGE, fontsize=12.5)
bx.axvline(0, color=GRAY, lw=1.2, ls=":", zorder=0)
bx.set_xlabel(r"chemical potential, $(\mu + \varepsilon)/k_BT$"); bx.set_ylabel("per site"); bx.set_xlim(-7, 7); bx.set_ylim(0, 1.03)
plt.show()
```

Fig. The Langmuir isotherm. Left: coverage against the pressure of the gas at three temperatures, for a binding energy of 40 kJ/mol and the mass of N$_2$. Right: coverage (teal) and the variance of the occupation of a site (orange) against the chemical potential.

- **The surface fills in proportion to the pressure, then saturates.** One site holds one molecule.
- **Heating empties the surface.** The gas offers more entropy at a higher temperature, and $p_0$ rises steeply.
- **Against $\mu$ the coverage is a step** a few $k_BT$ wide, centered where $\mu = -\varepsilon$. The fluctuations peak where the step is steepest, since the variance is the slope.

:::{note} **Example: half coverage**

A gas with the mass of N$_2$ binds to the sites of a surface with $\varepsilon = 40$ kJ/mol. Find $p_0$ at 298 K and the coverage under 1 bar of the gas. Treat the bound molecule as having a single state.

**Solution.** From Lecture 3.3, $\lambda = 19.1$ pm at 298 K, so $k_BT/\lambda^3 = 4.12\times 10^{-21}/6.97\times 10^{-33} = 5.9\times 10^{11}$ Pa. This is the pressure at which the gas would have one molecule per $\lambda^3$. The Boltzmann factor is $e^{-40000/2479} = 9.8\times 10^{-8}$, so

$$
p_0 = 5.9\times 10^{11}\times 9.8\times 10^{-8} = 5.8\times 10^{4}\ \text{Pa}
$$

or 0.58 bar. Under 1 bar the coverage is $\theta = 1/(1 + 0.58) = 0.63$.

A binding energy of 16 $k_BT$ is needed to hold a molecule against the entropy of the gas at 1 bar. At 350 K the same surface has $p_0 = 9.5$ bar and a coverage of 10%.
:::

The same curve describes a ligand binding to a site on a protein, with the concentration of ligand in place of the pressure. Lecture 3.5 starts from it and asks what happens when the sites are not independent.

The widget simulates the surface. Each site is filled or emptied at random with the probabilities that the grand canonical distribution requires.

```{anywidget} ../widgets/lattice_gas_gcmc.mjs
{"L": 40, "mu": -1}
```

- **Raise the chemical potential slowly.** The measured coverage traces the Langmuir curve.
- **Watch the histogram of $N$.** It is widest at half coverage and narrow when the surface is nearly empty or nearly full.
- **Switch on an attraction between neighbors.** The sites are no longer independent, molecules cluster, and the coverage leaves the Langmuir curve.

:::{tip} **Going further: grand canonical Monte Carlo**
:class: dropdown

The widget uses a simulation method that works for any open system. Module 4 explains why such methods are correct. The steps are simple enough to state now.

1. Pick a site at random.
2. If it is empty, propose to insert a molecule. Compute the change in energy $\Delta E$ and accept the insertion with probability $\min\left(1, e^{-\beta(\Delta E - \mu)}\right)$.
3. If it is occupied, propose to remove the molecule. Accept with probability $\min\left(1, e^{-\beta(\Delta E + \mu)}\right)$.
4. Repeat, and average the quantities of interest over the states visited.

The two acceptance probabilities are chosen so that, for any pair of states that differ by one molecule, the ratio of the rates of going forward and back equals the ratio of their grand canonical weights, $e^{-\beta(\Delta E - \mu)}$. After many steps the states are visited with the grand canonical probabilities, and $\langle N\rangle$, $\sigma_N^2$ or any other average can be measured.

For sites that do not interact, $\Delta E = -\varepsilon$ for an insertion, and a site is filled with probability $\min(1, e^{\beta(\mu + \varepsilon)})$. With $\mu + \varepsilon = 0$ insertion and removal are equally likely and the surface is half full. For molecules in continuous space the same method inserts molecules at random positions. It is the standard way to compute adsorption isotherms in porous materials, and it fails in dense liquids, where a random insertion almost always lands on another molecule.
:::

### Constant pressure

Most experiments in chemistry are done in a vessel open to the atmosphere or under a piston: the pressure is fixed and the volume adjusts. The reservoir then exchanges energy and volume with the system, and the argument of this lecture goes through with $V$ in place of $N$. The slope $\partial\ln\Omega_R/\partial V = \beta p$ gives each microstate the weight $e^{-\beta(E_i + pV)}$.

:::{important} **Isothermal-isobaric ensemble**

$$
\Delta(N, p, T) = \int_0^\infty e^{-\beta pV}\,Z(N, V, T)\,\frac{dV}{V_0}, \qquad G = -k_BT\ln\Delta
$$

$$
\langle V\rangle = -\frac{\partial\ln\Delta}{\partial(\beta p)}, \qquad \sigma_V^2 = k_BT\,\langle V\rangle\,\kappa_T
$$

- $\Delta$: the partition function at fixed $N$, $p$, $T$. $V_0$: a constant volume that makes it a pure number and drops out of all averages.
- $G = E - TS + pV$: the Gibbs free energy. This is why $G$ is the potential of bench chemistry.
- The second derivative of $\ln\Delta$ with respect to $\beta p$ gives the variance of the volume.
- The compressibility appears again, now as a fluctuation of volume at fixed number.
:::

```{code-cell} python
:tags: [hide-input]
# fig: npt_volume
from math import lgamma
v = np.linspace(0.01, 2.2, 600)                                  # volume in units of N k_B T / p
fig, ax = plt.subplots(figsize=(7.2, 3.6))
for N, col, (tx, ty) in [(10, TEAL, (1.55, 0.75)), (100, ORANGE, (1.2, 2.6)), (1000, CARDINAL, (1.07, 9.5))]:
    logp = N * np.log(N * v) - N * v - lgamma(N + 1) + np.log(N)   # p(V) of an ideal gas at fixed p: V^N e^(-beta p V), normalized
    ax.plot(v, np.exp(logp), color=col); ax.text(tx, ty, f"$N$ = {N}", color=col, fontsize=13)
ax.set_xlabel(r"volume, $V\,/\,(Nk_BT/p)$"); ax.set_ylabel("probability density"); ax.set_xlim(0, 2.2); ax.set_ylim(0, 13.5)
plt.show()
```

Fig. The distribution of the volume of an ideal gas of $N$ molecules held at constant pressure and temperature, for three values of $N$.

- **The volume fluctuates about $Nk_BT/p$**, the value given by the ideal gas law.
- **The relative width is $1/\sqrt{N}$.** Ten molecules under a piston have no definite volume. A thousand already do, to 3%.
- **For a mole the distribution is a spike**, and it makes no difference to the thermodynamics whether the volume or the pressure is the fixed variable.

:::{note} **Example: the compressibility from a simulation**

A simulation of 1000 water molecules at 298 K and 1 bar, with a barostat that lets the box volume fluctuate, gives a mean volume of 30.0 nm$^3$ and a standard deviation of 0.24 nm$^3$. Estimate the compressibility of the model.

**Solution.** Invert the fluctuation formula:

$$
\kappa_T = \frac{\sigma_V^2}{k_BT\,\langle V\rangle} = \frac{(0.24\times 10^{-27})^2}{(4.11\times 10^{-21})(30.0\times 10^{-27})} = 4.7\times 10^{-10}\ \text{Pa}^{-1}
$$

close to the 4.5 $\times 10^{-10}$ Pa$^{-1}$ of real water. The box volume fluctuates by 0.8%. A response function has been obtained without ever changing the pressure, from the spontaneous fluctuations at equilibrium.
:::

### Four ensembles, one pattern

:::{list-table} The ensembles of equilibrium statistical mechanics.
:header-rows: 1
:widths: 20 20 20 20 20

* - ensemble
  - microcanonical
  - canonical
  - grand canonical
  - isothermal-isobaric
* - fixed
  - $N, V, E$
  - $N, V, T$
  - $\mu, V, T$
  - $N, p, T$
* - fluctuates
  - nothing
  - $E$
  - $E, N$
  - $E, V$
* - weight of a microstate
  - $1$
  - $e^{-\beta E}$
  - $e^{-\beta(E - \mu N)}$
  - $e^{-\beta(E + pV)}$
* - partition function
  - $\Omega$
  - $Z$
  - $\Xi$
  - $\Delta$
* - potential
  - $S = k_B\ln\Omega$
  - $F = -k_BT\ln Z$
  - $\Psi = -k_BT\ln\Xi$
  - $G = -k_BT\ln\Delta$
* - fluctuation and response
  - none
  - $\sigma_E^2 = k_BT^2C_V$
  - $\sigma_N^2 = \langle N\rangle nk_BT\kappa_T$
  - $\sigma_V^2 = k_BT\langle V\rangle\kappa_T$
:::

Read along a row and the pattern is the same each time. Opening a wall lets an extensive quantity fluctuate and fixes its conjugate intensive variable. The new partition function is the old one summed with an exponential weight, the new potential is the Legendre transform of the old one, and the variance of the fluctuating quantity is a response function. For macroscopic systems all four give the same thermodynamics, because the relative fluctuations vanish as $1/\sqrt{N}$. The choice of ensemble is a matter of convenience: use the one in which the sum is easiest.

### Summary

:::{list-table}
:header-rows: 1
:widths: 22 38 40

* - idea
  - key equation
  - what it says
* - grand canonical distribution
  - $p_i = e^{-\beta(E_i - \mu N_i)}/\Xi$
  - the reservoir sets $T$ and $\mu$
* - grand potential
  - $\Psi = -k_BT\ln\Xi = -pV$
  - $\Xi = \sum_N e^{\beta\mu N}Z_N$ gives the equation of state
* - number fluctuations
  - $\sigma_N^2 = k_BT\,\dfrac{\partial\langle N\rangle}{\partial\mu} = \langle N\rangle nk_BT\kappa_T$
  - the variance of $N$ measures the compressibility
* - ideal gas
  - $p(N) = \dfrac{\langle N\rangle^N}{N!}e^{-\langle N\rangle}$
  - Poisson counts, variance equal to the mean
* - Langmuir isotherm
  - $\theta = \dfrac{p}{p + p_0}$
  - independent sites fill and saturate
* - constant pressure
  - $G = -k_BT\ln\Delta, \quad \sigma_V^2 = k_BT\langle V\rangle\kappa_T$
  - the volume fluctuates, and $G$ is the potential
:::

Lecture 3.5 applies the sum over occupation states to binding sites that interact, and finds cooperativity.

### Problems

Problems 1 to 5 come with worked solutions. Problems 6 to 8 are for class and homework, without solutions.

#### Problem 1: Counting molecules in a focal volume

A fluorescence correlation experiment observes a volume of 1.0 fL in a solution of a labeled protein. (a) Find the mean number of molecules in the volume at 1 nM and at 1 µM. (b) At 1 nM, what is the probability that the volume is empty? (c) Find the relative fluctuation of the count at both concentrations. (d) Why are such experiments done at nanomolar concentrations?

:::{admonition} **Solution**
:class: dropdown solution

(a) $\langle N\rangle = cN_AV = 10^{-9}\times 6.02\times 10^{23}\times 10^{-15} = 0.60$ at 1 nM, and 600 at 1 µM.

(b) The count is Poisson, so $p(0) = e^{-0.60} = 0.55$. The volume is empty more than half of the time.

(c) $\sigma_N/\langle N\rangle = 1/\sqrt{\langle N\rangle}$: 1.3 at 1 nM and 0.04 at 1 µM.

(d) The signal of the experiment is the fluctuation of the fluorescence as molecules enter and leave. At 1 µM the count changes by 4% and the fluctuations are hard to see above the mean. At 1 nM single molecules cross the volume one at a time and each produces a burst. The time that a burst lasts gives the diffusion coefficient (Lecture 6.1), and the size of the fluctuations gives the concentration.
:::

#### Problem 2: Adsorption with dissociation

Hydrogen adsorbs on many metals as atoms: H$_2$ dissociates, and each atom occupies one site with binding energy $\varepsilon$ relative to half of a gas molecule. (a) What is the chemical potential of an adsorbed atom at equilibrium with the gas? (b) Find the coverage as a function of pressure. (c) How can an experiment tell dissociative from molecular adsorption?

:::{admonition} **Solution**
:class: dropdown solution

(a) The reaction is H$_2$(gas) $\rightleftharpoons$ 2 H(adsorbed), so at equilibrium $2\mu_{\rm H} = \mu_{\rm H_2}$ (Lecture 2.3): each adsorbed atom has $\mu_{\rm H} = \tfrac{1}{2}\mu_{\rm H_2}$.

(b) A site is empty or holds one atom, so $\xi = 1 + e^{\beta(\mu_{\rm H} + \varepsilon)}$ and $\theta = 1/(e^{-\beta(\mu_{\rm H} + \varepsilon)} + 1)$, as before. Now $e^{\beta\mu_{\rm H}} = e^{\beta\mu_{\rm H_2}/2} \propto \sqrt{p}$, so

$$
\theta = \frac{\sqrt{p/p_0}}{1 + \sqrt{p/p_0}}
$$

with $p_0$ the pressure of half coverage.

(c) At low pressure the coverage of a dissociating gas rises as $\sqrt{p}$, and that of a molecular gas as $p$. A plot of $\theta/(1 - \theta)$ against $p$ is a straight line for molecular adsorption and a square root for dissociative adsorption. The exponent counts the number of sites that one gas molecule occupies.
:::

#### Problem 3: A small open system

A cavity in a protein can hold from zero to two water molecules. An empty cavity has energy 0, one water has energy $-\varepsilon$, and two waters have energy $-2\varepsilon - w$, where $w$ is the interaction between them. The cavity exchanges water with the solvent at chemical potential $\mu$. (a) Write the grand partition function. (b) Find the mean occupancy. (c) With $x = e^{\beta(\mu + \varepsilon)} = 0.5$, compare the probabilities of 0, 1 and 2 waters for $w = 0$ and for $\beta w = 3$.

:::{admonition} **Solution**
:class: dropdown solution

(a) One term for each occupation, with $x = e^{\beta(\mu + \varepsilon)}$: $\;\Xi = 1 + x + x^2e^{\beta w}$.

(b) $\langle N\rangle = \dfrac{x + 2x^2e^{\beta w}}{1 + x + x^2e^{\beta w}}$.

(c) For $w = 0$: the weights are 1, 0.5 and 0.25, and the probabilities 0.57, 0.29 and 0.14. For $\beta w = 3$: the weights are 1, 0.5 and $0.25\times 20.1 = 5.0$, and the probabilities 0.15, 0.08 and 0.77.

An attraction of $3k_BT$ between the two waters makes the cavity nearly always doubly occupied or empty, and rarely singly occupied. The waters enter and leave together. This is cooperativity, the subject of Lecture 3.5.
:::

#### Problem 4: The binding energy from two isotherms

For the surface of the worked example, half coverage is reached at 0.58 bar at 298 K and at 9.5 bar at 350 K. (a) Show that $\ln(p_0/T^{5/2})$ is linear in $1/T$ with slope $-\varepsilon/k_B$. (b) Recover $\varepsilon$ from the two pressures. (c) What would the slope of $\ln p_0$ against $1/T$ alone give?

:::{admonition} **Solution**
:class: dropdown solution

(a) $p_0 = (k_BT/\lambda^3)\,e^{-\varepsilon/k_BT}$ and $\lambda \propto T^{-1/2}$, so $k_BT/\lambda^3 \propto T^{5/2}$ and $\ln(p_0/T^{5/2}) = \text{constant} - \varepsilon/k_BT$.

(b) $\ln\dfrac{9.5}{0.58} - \dfrac{5}{2}\ln\dfrac{350}{298} = 2.80 - 0.40 = 2.40$, and $\dfrac{1}{298} - \dfrac{1}{350} = 4.99\times 10^{-4}$ K$^{-1}$. So $\varepsilon = R\times 2.40/4.99\times 10^{-4} = 40$ kJ/mol.

(c) $-d\ln p_0/d(1/T) = \varepsilon/k_B + \tfrac{5}{2}T$: the slope gives $\varepsilon + \tfrac{5}{2}RT$, about 46.7 kJ/mol near 325 K. This is the heat released on adsorption at constant pressure, the **isosteric heat**. It exceeds the binding energy by the enthalpy $\tfrac{5}{2}RT$ that the molecule had in the gas. It is the Clausius-Clapeyron equation of Lecture 2.3 applied to adsorption.
:::

#### Problem 5: An ideal gas under a piston

For an ideal gas of $N$ molecules at fixed $p$ and $T$: (a) compute $\Delta(N, p, T)$, using $\int_0^\infty V^Ne^{-aV}dV = N!/a^{N+1}$. (b) Find $\langle V\rangle$ and $\sigma_V$. (c) Check the fluctuation formula. (d) Find $G$ and compare with $N\mu$.

:::{admonition} **Solution**
:class: dropdown solution

(a) With $Z = V^N/(N!\,\lambda^{3N})$,

$$
\Delta = \frac{1}{V_0\,N!\,\lambda^{3N}}\int_0^\infty V^Ne^{-\beta pV}\,dV = \frac{1}{V_0\,\lambda^{3N}(\beta p)^{N+1}}
$$

(b) $\ln\Delta = -(N + 1)\ln(\beta p) + \dots$, so $\langle V\rangle = -\partial\ln\Delta/\partial(\beta p) = (N + 1)/\beta p \approx Nk_BT/p$, and $\sigma_V^2 = \partial^2\ln\Delta/\partial(\beta p)^2 = (N + 1)/(\beta p)^2$. The relative fluctuation is $\sigma_V/\langle V\rangle = 1/\sqrt{N + 1}$.

(c) For an ideal gas $\kappa_T = 1/p$, so $k_BT\langle V\rangle\kappa_T = k_BT\cdot(Nk_BT/p)\cdot(1/p) = N/(\beta p)^2$, in agreement for large $N$.

(d) $G = -k_BT\ln\Delta \approx Nk_BT\ln(\beta p\lambda^3) = Nk_BT\ln(n\lambda^3) = N\mu$, using the result of Lecture 3.3 for $\mu$. The Gibbs free energy is the chemical potential times the number of molecules, as the Euler relation requires.
:::

#### Problem 6: Two gases compete for a surface

Gases A and B bind to the same sites, with half-coverage pressures $p_A^0$ and $p_B^0$ when each is alone. A site holds at most one molecule. (a) Write $\xi$ for one site with three states. (b) Find the coverages $\theta_A$ and $\theta_B$ in a mixture. (c) Carbon monoxide binds to the iron sites of a catalyst 1000 times more strongly than the reactant, in the sense that $p_{\rm CO}^0 = p_A^0/1000$. What fraction of CO in the feed gas halves the coverage of the reactant when $p_A = p_A^0$? (d) Explain in one sentence why such a gas is called a poison.

#### Problem 7: Fluctuations from an equation of state

A gas obeys the van der Waals equation, $p = nk_BT/(1 - bn) - an^2$. (a) Compute $\kappa_T$ and the ratio $\sigma_N^2/\langle N\rangle = nk_BT\kappa_T$. (b) Show that the repulsion $b$ alone makes the ratio smaller than 1 and the attraction $a$ makes it larger. (c) Find the temperature and the density at which the ratio diverges. (d) What is observed in a fluid at that point, and what does the divergence say about the size of the regions that fluctuate together?

#### Problem 8: Project: a surface in the computer

Write a grand canonical Monte Carlo simulation of a lattice gas on a $40\times 40$ square lattice, following the steps in this lecture, or use the widget to collect data. (a) For sites that do not interact, measure $\theta$ against $\beta(\mu + \varepsilon)$ and compare with the Langmuir isotherm. (b) Measure the variance of $N$ and check that $\sigma_N^2 = M\theta(1 - \theta)$ and that it equals the slope $\partial\langle N\rangle/\partial(\beta\mu)$ of your measured isotherm. (c) Add an attraction $w$ between molecules on neighboring sites and repeat for $\beta w = 1$ and $\beta w = 2$. How do the isotherm and the fluctuations change? (d) At $\beta w = 2$, record the histogram of $N$ at the chemical potential where the coverage is one half. Describe its shape and relate it to the last item of the dropdown on density fluctuations.
