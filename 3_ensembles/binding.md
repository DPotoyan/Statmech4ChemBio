---
kernelspec:
  name: python3
  display_name: Python 3
---

# Binding and Cooperativity

[Slides for this lecture](https://dpotoyan.github.io/Statmech4ChemBio/slides/3_ensembles/binding.html)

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

- A macromolecule with binding sites is a small **open system**. Its grand partition function is a polynomial in the ligand concentration, the **binding polynomial** $\Xi(x) = \sum_N w_N x^N$.
- The **binding curve** is $\langle N\rangle = \partial\ln\Xi/\partial\ln x$, and its slope on a logarithmic axis is the **variance** of the number bound.
- One site gives a hyperbola with **dissociation constant** $K_d = c^\circ e^{\Delta G^\circ/k_BT}$. Independent sites, equal or not, never give a steeper curve.
- **Cooperativity** is excess fluctuation. The **Hill coefficient** $n_H = \sigma_N^2/[nY(1 - Y)]$ compares the variance of the number bound with that of independent sites, and cannot exceed the number of sites.
- The **Monod-Wyman-Changeux model** gets cooperativity from two conformations of the whole molecule. Effectors shift the same balance, and **linkage** relations follow from mixed derivatives of $\ln\Xi$.
- A chain with nearest-neighbor coupling, the **helix-coil transition**, is solved by a $2\times 2$ transfer matrix. **Two-state folding** is the all-or-none limit.

:::

### A curve too steep for one site

Myoglobin stores oxygen in muscle, and hemoglobin carries it in blood. Both bind oxygen at a heme group, and their binding curves have been measured many times. Myoglobin goes from 10% to 90% saturation when the oxygen pressure rises 81-fold. Hemoglobin does it in less than 5-fold.

```{code-cell} python
:tags: [hide-input]
# fig: bd_steepness
p = np.logspace(-1.3, 3.2, 500)
hill = lambda p, p50, n: p**n / (p50**n + p**n)

fig, ax = plt.subplots(figsize=(7.2, 3.7))
for p50, n, col, name, (tx, ty) in [(2.8, 1.0, TEAL, "myoglobin", (0.4, 0.5)), (26.0, 2.8, CARDINAL, "hemoglobin", (70, 0.5))]:
    ax.semilogx(p, hill(p, p50, n), color=col)
    ax.text(tx, ty, name, color=col)
    lo, hi = p50 * 9**(-1 / n), p50 * 9**(1 / n)                     # pressures of 10% and 90% saturation
    yb = 1.22 if n == 1 else 1.07
    ax.annotate("", xy=(hi, yb), xytext=(lo, yb), arrowprops=dict(arrowstyle="<->", color=col, lw=1.6), annotation_clip=False)
    if n == 1:
        ax.text(np.sqrt(lo * hi), yb + 0.035, "81-fold", color=col, ha="center", fontsize=12)
    else:
        ax.text(hi * 1.2, yb, f"{hi / lo:.2g}-fold", color=col, va="center", fontsize=12)
    for xx, yy in [(lo, 0.1), (hi, 0.9)]:
        ax.plot([xx, xx], [yy, yb], color=col, lw=1.0, ls=":", clip_on=False)
for yy in (0.1, 0.9):
    ax.axhline(yy, color=GRAY, lw=1.0, ls=":", zorder=0)
ax.set_xlabel("oxygen pressure (torr)"); ax.set_ylabel(r"fraction of sites filled, $Y$")
ax.set_xlim(p[0], p[-1]); ax.set_ylim(0, 1.0)
plt.show()
```

Fig. Oxygen binding to myoglobin (teal) and to hemoglobin (red) on a logarithmic pressure axis, drawn from their measured midpoints, 2.8 and 26 torr, and Hill coefficients, 1.0 and 2.8. The arrows span the pressures of 10% and 90% saturation.

- **Myoglobin has one site**, and its curve is the Langmuir isotherm of Lecture 3.4. The 81-fold span is the same for every single site, whatever its affinity.
- **Hemoglobin has four sites**, 25 to 40 Å apart. Four sites that ignore each other would repeat the one-site curve.
- **The sites must influence each other.** This lecture shows how the sum over occupation states of Lecture 3.4 describes sites that do, and what the steepness of a binding curve measures.

### A macromolecule is a small open system

A protein with $n$ binding sites, in a solution of a ligand X, exchanges ligand molecules with that solution. This is the situation of [Lecture 3.4](npt.md): the protein is the system, the solution is a reservoir, and the reservoir fixes the temperature and the chemical potential $\mu$ of the ligand. The adsorption model of that lecture had one site per patch of surface. Here the sites sit together on one molecule.

The states of the system are its **ligation states**: which sites are occupied. A state $s$ with $N_s$ ligands bound and energy $E_s$ has the grand canonical weight $e^{-\beta(E_s - \mu N_s)}$. Collecting the states with the same number bound gives the grand partition function of one molecule,

$$
\Xi = \sum_s e^{-\beta(E_s - \mu N_s)} = \sum_{N=0}^{n} Z_N\,e^{\beta\mu N}
$$

where $Z_N$ is the canonical partition function of the molecule with exactly $N$ ligands on it. In a dilute solution the chemical potential of the ligand depends on its concentration $x = [\mathrm{X}]$ as it does in an ideal gas,

$$
\mu = \mu^\circ + k_BT\ln\frac{x}{c^\circ}
$$

with $c^\circ = 1$ M the standard concentration. So $e^{\beta\mu}$ is proportional to $x$, and $\Xi$ is a polynomial in the ligand concentration.

:::{important} **The binding polynomial**

$$
\Xi(x) = \sum_{N=0}^{n} w_N\,x^N, \qquad w_0 = 1, \qquad p_N = \frac{w_N\,x^N}{\Xi}
$$

- $x$: the concentration of free ligand. $n$: the number of sites on one molecule.
- $w_N x^N$: the statistical weight of all states with $N$ ligands bound, relative to the empty molecule.
- $p_N$: the probability that a molecule carries $N$ ligands.
- A model of binding is a list of $n$ numbers, $w_1, \dots, w_n$.
:::

Treating one molecule as the whole system is legitimate as long as the macromolecules are dilute and do not interact with each other. $M$ of them then have $\Xi_{\rm total} = \Xi^M$, as $M$ independent adsorption sites did.

### Binding curve and fluctuations

Everything that a binding experiment measures follows from the polynomial by differentiation, as the number of molecules did in the grand canonical ensemble. Because $\beta\mu = \ln x + \text{constant}$, a derivative with respect to $\beta\mu$ is a derivative with respect to $\ln x$.

:::{important} **Binding curve and fluctuations**

$$
\langle N\rangle = \frac{\partial\ln\Xi}{\partial\ln x}, \qquad \sigma_N^2 = \langle N^2\rangle - \langle N\rangle^2 = \frac{\partial\langle N\rangle}{\partial\ln x}
$$

- $\langle N\rangle$ against $x$: the **binding curve**, the average number of ligands on a molecule.
- $\sigma_N^2$: the variance of the number bound, from molecule to molecule or in one molecule over time.
- The slope of the binding curve on a logarithmic concentration axis is that variance.
:::

The second relation is the fluctuation-response relation that tied the number fluctuations of a fluid to its compressibility. A titration measures fluctuations.

:::{list-table} The open system of Lecture 3.4 and the macromolecule of this lecture.
:header-rows: 1
:widths: 50 50

* - Lecture 3.4
  - this lecture
* - a volume of gas, or a surface site
  - one macromolecule
* - the reservoir sets $\mu$
  - free ligand at concentration $x$ sets $\mu = \mu^\circ + k_BT\ln(x/c^\circ)$
* - $\Xi = \sum_N Z_N\,e^{\beta\mu N}$
  - $\Xi(x) = \sum_N w_N x^N$
* - $\langle N\rangle = \partial\ln\Xi/\partial(\beta\mu)$
  - $\langle N\rangle = \partial\ln\Xi/\partial\ln x$
* - $\sigma_N^2 = \partial\langle N\rangle/\partial(\beta\mu)$
  - the slope of the binding curve on a logarithmic axis
:::

The whole lecture uses one short function. It takes the list of weights and returns the mean, the variance and the probabilities of the ligation states. The cell then checks the two boxed relations on a polynomial with arbitrary weights, by numerical differentiation.

```{code-cell} python
:tags: [hide-input]
from math import comb
from itertools import product

def binding_stats(w, x):
    """Number bound to one molecule with binding polynomial Xi(x) = sum_N w[N] x**N.

    Returns the mean <N>, the variance of N, and the probabilities p[..., N] of the ligation states."""
    w, x = np.asarray(w, float), np.asarray(x, float)
    N = np.arange(len(w))
    terms = w * x[..., None] ** N                  # statistical weight of each ligation state
    p = terms / terms.sum(axis=-1, keepdims=True)
    mean = (p * N).sum(axis=-1)
    return mean, (p * N**2).sum(axis=-1) - mean**2, p

w = np.array([1.0, 3.0, 0.5, 7.0, 2.0])            # any positive numbers will do
x = np.logspace(-2, 2, 9)
h = 1e-5                                           # step in ln x
lnXi = lambda x: np.log(np.polyval(w[::-1], x))
mean, var, _ = binding_stats(w, x)
mean_from_Xi = (lnXi(x * np.exp(h)) - lnXi(x * np.exp(-h))) / (2 * h)
slope = (binding_stats(w, x * np.exp(h))[0] - binding_stats(w, x * np.exp(-h))[0]) / (2 * h)
print("largest error in <N> = d ln Xi / d ln x :", np.abs(mean - mean_from_Xi).max())
print("largest error in var = d <N> / d ln x   :", np.abs(var - slope).max())
```

:::{tip} **Going further: the binding polynomial is a generating function**
:class: dropdown

The two boxed relations are the first two of an infinite list. Multiply the concentration by $e^t$ and divide by the polynomial at the original concentration:

$$
\frac{\Xi(xe^t)}{\Xi(x)} = \sum_N \frac{w_N x^N}{\Xi(x)}\,e^{tN} = \langle e^{tN}\rangle
$$

So $K(t) = \ln\Xi(xe^t) - \ln\Xi(x)$ is the **cumulant generating function** of the number bound. Its derivatives at $t = 0$ are the mean, the variance, the third cumulant, and so on, and each is one more derivative of $\ln\Xi$ with respect to $\ln x$. The binding curve contains the whole distribution of $N$, not only its mean. This is the role that $\ln Z$ played for the energy in Lecture 3.1, with $-\beta$ as the variable, and that $\ln\Xi$ played for the number of molecules in Lecture 3.4, with $\beta\mu$.

**The saturation of a sample.** Take $M$ independent molecules, with $\Xi^M$. The total number bound is a sum of $M$ independent terms, so by Cramér's theorem of Lecture 1.3 ([Appendix A6](../appendix_a/a6_large_deviations.md)) the probability that the sample holds $\nu$ ligands per molecule is

$$
p(\nu) \approx e^{-M I(\nu)}, \qquad I(\nu) = \max_t\,[\,t\nu - K(t)\,] = \nu\ln\frac{x^*}{x} - \ln\frac{\Xi(x^*)}{\Xi(x)}
$$

where $x^*$ is the concentration at which $\nu$ would be the equilibrium value. The rate function is a Legendre transform ([Appendix A5](../appendix_a/a5_legendre.md)) of $\ln\Xi$, the same step that turns the grand potential into the Helmholtz free energy, and $k_BT\,I(\nu)$ is the free energy per molecule of holding the saturation away from equilibrium. Near its minimum $I(\nu) \approx (\nu - \langle N\rangle)^2/2\sigma_N^2$. A molecule with a large variance has a shallow rate function, so a steep binding curve and a sample whose saturation fluctuates strongly are the same fact.

**One molecule.** For a single molecule the same information is in the probabilities themselves. $F_N = -k_BT\ln(w_N x^N)$ is the free energy of the ligation state $N$, in the sense of Lecture 3.2, and $p_N = e^{-\beta F_N}/\Xi$. For independent sites $F_N$ has one minimum, near $N = nY$. For a strongly cooperative molecule at half saturation it has two, at $N = 0$ and $N = n$, with the half-filled states on a barrier between them. Two minima of a free energy at equal depth is what coexistence of two phases looked like in the density fluctuations of Lecture 3.4. A cooperative protein is that picture with four sites in place of $10^{23}$ molecules, and Module 4 follows it to the limit of a true phase transition.
:::

### One site

With a single site there are two states, empty and occupied, and one weight. Write it as $w_1 = 1/K_d$:

$$
\Xi = 1 + \frac{x}{K_d}, \qquad \theta = \langle N\rangle = \frac{x}{K_d + x}
$$

This is the Langmuir isotherm with concentration in place of pressure. Biochemists call it a hyperbolic binding curve. $K_d$, the **dissociation constant**, is the ligand concentration at which the site is occupied half of the time.

In the adsorption model the weight of the occupied state was $e^{\beta(\mu + \varepsilon)}$, with $\varepsilon$ the binding energy. With $\mu = \mu^\circ + k_BT\ln(x/c^\circ)$ this is $(x/c^\circ)\,e^{\beta(\mu^\circ + \varepsilon)}$, and comparing with $x/K_d$ shows that the dissociation constant is a Boltzmann factor.

:::{important} **One site and its dissociation constant**

$$
\theta = \frac{x}{K_d + x}, \qquad K_d = c^\circ\,e^{\Delta G^\circ/k_BT}, \qquad \Delta G^\circ = -(\varepsilon + \mu^\circ)
$$

- $\theta$: the probability that the site is occupied. $K_d$: the concentration of half occupation.
- $\Delta G^\circ$: the **standard free energy of binding**, the free energy change when one ligand is taken out of a 1 M solution and placed on the site. It is negative for any $K_d$ below 1 M.
- $\varepsilon$ is itself a free energy here, since it includes everything the ligand, the site and the solvent do when they meet.
:::

:::{note} **Example: the free energy of a tight complex**

An inhibitor binds its enzyme with $K_d = 1$ nM at 298 K. Find the standard free energy of binding, and the change in $\Delta G^\circ$ for each factor of 10 in $K_d$.

**Solution.** $RT = 2.48$ kJ/mol, so

$$
\Delta G^\circ = RT\ln\frac{K_d}{c^\circ} = 2.48\times\ln(10^{-9}) = -51.4\ \text{kJ/mol} = -20.7\,k_BT
$$

Each factor of 10 is $RT\ln 10 = 5.7$ kJ/mol. A millimolar complex has $-17$ kJ/mol, a micromolar one $-34$, a picomolar one $-68$. A tight, nanomolar complex is held together by about $20\,k_BT$, the strength of a handful of hydrogen bonds.
:::

```{code-cell} python
:tags: [hide-input]
# fig: bd_isotherm
fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"wspace": 0.3})
x = np.linspace(0, 10, 400)
ax.plot(x, x / (1 + x), color=TEAL)
ax.plot([0, 1, 1], [0.5, 0.5, 0], color=GRAY, ls=":", lw=1.2)
ax.plot(x[:44], x[:44], color=CARDINAL, ls="--", lw=1.8)
ax.text(1.4, 0.97, r"initial slope $1/K_d$", color=CARDINAL, va="center"); ax.text(1.25, 0.05, r"$x = K_d$", color="k")
ax.set_xlabel(r"ligand concentration, $x/K_d$"); ax.set_ylabel(r"occupancy, $\theta$"); ax.set_xlim(0, 10); ax.set_ylim(0, 1.06)

x = np.logspace(-3, 3, 400)
bx.semilogx(x, x / (1 + x), color=TEAL)
for xx, th in [(1 / 9, 0.1), (9, 0.9)]:
    bx.plot([1e-3, xx, xx], [th, th, 0], color=GRAY, ls=":", lw=1.2)
bx.annotate("", xy=(9, 0.05), xytext=(1 / 9, 0.05), arrowprops=dict(arrowstyle="<->", color=CARDINAL, lw=1.6))
bx.text(1, 0.085, "81-fold", color=CARDINAL, ha="center")
bx.text(1.4e-3, 0.92, "90%", color="k", fontsize=12); bx.text(1.4e-3, 0.125, "10%", color="k", fontsize=12)
bx.set_xlabel(r"ligand concentration, $x/K_d$"); bx.set_ylabel(r"occupancy, $\theta$"); bx.set_xlim(1e-3, 1e3); bx.set_ylim(0, 1.06)
plt.show()
```

Fig. The binding curve of one site. Left: on a linear concentration axis, with the initial slope (dashed) and the point of half occupation. Right: the same curve on a logarithmic axis.

- **On a linear axis the curve is concave everywhere.** It starts with its largest slope, $1/K_d$, and bends over.
- **On a logarithmic axis it is a fixed S-shape.** Going from 10% to 90% takes an 81-fold increase in concentration, because $\theta/(1 - \theta) = x/K_d$ must go from $1/9$ to $9$.
- **A single site cannot switch more sharply than that.** These two features are the yardstick for everything that follows.

:::{tip} **Going further: what the standard state does**
:class: dropdown

$K_d$ has units of concentration, and a Boltzmann factor has none. The standard concentration $c^\circ$ makes up the difference, so the number $\Delta G^\circ$ depends on the convention $c^\circ = 1$ M. What does not depend on it is the free energy of binding at the actual concentration,

$$
\Delta G = \Delta G^\circ - k_BT\ln\frac{x}{c^\circ} = k_BT\ln\frac{K_d}{x}
$$

The second term is the entropy that the ligand gives up when it leaves a solution of concentration $x$. The more dilute the solution, the larger that loss, and at $x < K_d$ it wins: every complex falls apart on sufficient dilution.

This is the ideal gas result of Lecture 3.3 once more. There $\mu = k_BT\ln(n\lambda^3)$, and the equilibrium constant of a reaction that changes the number of molecules carried a factor of the volume per molecule. A bimolecular binding reaction turns two free molecules into one, and $c^\circ$ is the bookkeeping for the translational entropy of the one that is lost.
:::

### Independent sites

Give the molecule $n$ sites that do not influence each other, with dissociation constants $K_1, \dots, K_n$. Each site has its own factor, as each adsorption site did, and the factors multiply.

:::{important} **Independent sites**

$$
\Xi = \prod_{j=1}^{n}\left(1 + \frac{x}{K_j}\right), \qquad \langle N\rangle = \sum_{j=1}^{n}\theta_j, \qquad \sigma_N^2 = \sum_{j=1}^{n}\theta_j(1 - \theta_j)
$$

- $\theta_j = x/(K_j + x)$: the occupancy of site $j$, a one-site curve.
- The binding curve is a sum of one-site curves, and the variance a sum of one-site variances.
- For identical sites $\Xi = (1 + x/K)^n$, and the fraction of sites filled, $Y = \langle N\rangle/n = x/(K + x)$, is the one-site curve again.
:::

More sites carry more ligand, and they do not switch any more sharply. A sum of concave functions is concave, so **no arrangement of independent sites gives a curve that starts flat and then turns upward** on a linear concentration axis. Different sites make the transition broader than the 81-fold of a single site, never narrower. The variance says the same thing: independent sites fluctuate independently, and the variance of the number bound is at most that of $n$ fair coins, $n/4$.

:::{note} **Example: four identical sites and their stepwise constants**

An experiment that counts ligands per molecule sees the **stepwise** dissociation constants for the $N$-th ligand, $K_N = [\mathrm{PX}_{N-1}][\mathrm{X}]/[\mathrm{PX}_N] = w_{N-1}/w_N$. Find them for four identical independent sites of constant $K$.

**Solution.** Expanding $(1 + x/K)^4$ gives $w_N = \binom{4}{N}K^{-N}$, since there are $\binom{4}{N}$ ways to place $N$ ligands on four sites. Then

$$
K_N = \frac{w_{N-1}}{w_N} = \frac{N}{n - N + 1}\,K
$$

which is $K/4$, $2K/3$, $3K/2$ and $4K$ for the first to the fourth ligand. The first ligand appears to bind 16 times more tightly than the fourth, and nothing about the sites has changed. The first ligand has four empty sites to choose from and one way to leave. The last has one site to choose and four ways to leave. These ratios are **statistical factors**, pure counting, and they must be divided out before any difference between stepwise constants is read as an interaction.
:::

```{code-cell} python
:tags: [hide-input]
# fig: bd_independent
x = np.logspace(-3.5, 3.5, 500)
K_diff = np.array([0.03, 0.3, 3.0, 30.0])                        # four different sites, geometric mean 1
w_same = [comb(4, N) for N in range(5)]
w_diff = np.poly(-1 / K_diff)[::-1] / np.poly(-1 / K_diff)[-1]   # coefficients of prod_j (1 + x / K_j)
Y1 = x / (1 + x)
Ys, Yd = binding_stats(w_same, x)[0] / 4, binding_stats(w_diff, x)[0] / 4

fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.7), gridspec_kw={"wspace": 0.3})
ax.semilogx(x, Y1, color=TEAL, label="one site")
ax.semilogx(x[::20], Ys[::20], "o", color=CARDINAL, ms=5, label="four identical sites")
ax.semilogx(x, Yd, color=ORANGE, label="four different sites")
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=11, columnspacing=1.0, handletextpad=0.4)
ax.set_xlabel(r"ligand concentration, $x/K$"); ax.set_ylabel(r"fraction of sites filled, $Y$"); ax.set_xlim(x[0], x[-1]); ax.set_ylim(0, 1.03)

bx.plot(np.log10(x), np.log10(Y1 / (1 - Y1)), color=TEAL); bx.plot(np.log10(x), np.log10(Yd / (1 - Yd)), color=ORANGE)
bx.text(-3.2, 2.4, "one site, or four identical:\nslope 1", color=TEAL, fontsize=12, va="center")
bx.text(-0.3, -2.3, "four different sites:\nslope below 1", color=ORANGE, fontsize=12, va="center")
bx.set_xlabel(r"$\log_{10}(x/K)$"); bx.set_ylabel(r"$\log_{10}[Y/(1 - Y)]$"); bx.set_xlim(-3.5, 3.5); bx.set_ylim(-3.5, 3.5)
plt.show()
```

Fig. Independent sites. Left: fraction of sites filled for one site, for four identical sites, and for four different sites with $K_j/K$ = 0.03, 0.3, 3 and 30. Right: the same curves as a **Hill plot**, $\log[Y/(1 - Y)]$ against $\log x$.

- **Identical sites repeat the one-site curve.** The circles lie on the line.
- **Different sites broaden it.** The orange curve needs four decades of concentration to fill.
- **The Hill plot of one site is a straight line of slope 1**, since $Y/(1 - Y) = x/K$. Different independent sites give a slope below 1. The next section shows that this slope measures the fluctuations, and that only interacting sites can push it above 1.

### Cooperativity

Hemoglobin fills in a 5-fold range of oxygen pressure, far less than the 81-fold of independent sites. Binding at one site must change the free energy of binding at another. This is **cooperativity**.

#### Two sites that talk to each other

The smallest model has two identical sites with constant $K$ and an **interaction free energy** $\Delta g$ that is gained only when both are occupied. With $y = x/K$ and $\omega = e^{-\beta\Delta g}$,

$$
\Xi = 1 + 2y + \omega y^2, \qquad Y = \frac{\langle N\rangle}{2} = \frac{y + \omega y^2}{1 + 2y + \omega y^2}
$$

The three terms are the empty molecule, the two singly occupied states, and the doubly occupied state with its extra Boltzmann factor. $\omega = 1$ recovers independent sites, $(1 + y)^2$. $\omega > 1$ is **positive cooperativity**, where the second ligand binds more tightly than the first, and $\omega < 1$ is negative cooperativity.

:::{note} **Example: two sites with a strong interaction**

Two identical sites gain $\Delta g = -4.6\,k_BT$ when both are filled, so $\omega = 100$. Where is half saturation, and how often is the molecule half filled there?

**Solution.** Half saturation is where the empty and the full molecule have equal weight, $\omega y^2 = 1$, so $y = 1/\sqrt{\omega} = 0.1$. The weights of the three ligation states are then $1$, $2y = 0.2$ and $1$, and

$$
p_0 = p_2 = \frac{1}{2.2} = 0.45, \qquad p_1 = \frac{0.2}{2.2} = \frac{1}{1 + \sqrt{\omega}} = 0.09
$$

At half saturation the average molecule carries one ligand, and only 9% of the molecules actually do. The rest are empty or full.
:::

```{code-cell} python
:tags: [hide-input]
# fig: bd_two_site
fig, (ax, bx, cx) = plt.subplots(1, 3, figsize=(12.5, 3.7), gridspec_kw={"wspace": 0.36})
s = np.linspace(0, 4, 400)                                    # concentration in units of the half-saturation point
for om, col in [(0.1, PURPLE), (1, "k"), (10, TEAL), (100, CARDINAL)]:
    ax.plot(s, binding_stats([1, 2, om], s / np.sqrt(om))[0] / 2, color=col, label=rf"$\omega$ = {om:g}")
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4, fontsize=10.5, columnspacing=0.8, handlelength=1.0, handletextpad=0.4)
ax.set_xlabel(r"ligand concentration, $x/x_{1/2}$"); ax.set_ylabel(r"fraction of sites filled, $Y$"); ax.set_xlim(0, 4); ax.set_ylim(0, 1.03)

y = np.logspace(-3.5, 2.5, 500)
for om, ls in [(1, "--"), (100, "-")]:
    p = binding_stats([1, 2, om], y)[2]
    for N, col in zip(range(3), [TEAL, ORANGE, CARDINAL]):
        bx.semilogx(y, p[:, N], color=col, ls=ls, lw=2.4 if om == 100 else 1.6, label=["empty", "one bound", "two bound"][N] if om == 100 else None)
bx.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=10.5, columnspacing=0.8, handlelength=1.0, handletextpad=0.4)
bx.set_xlabel(r"ligand concentration, $x/K$"); bx.set_ylabel("probability"); bx.set_xlim(y[0], y[-1]); bx.set_ylim(0, 1.03)

lw = np.linspace(-4, 8, 200)
cx.plot(lw, 2 * np.exp(lw / 2) / (1 + np.exp(lw / 2)), color=TEAL)
h = 1e-5
for lnw in np.arange(-4, 8.1, 1.5):                           # slope of the Hill plot at half saturation, by finite difference
    om = np.exp(lnw)
    lo = lambda yy: np.log(yy * (1 + om * yy) / (1 + yy))     # ln[Y / (1 - Y)] of the two-site model
    y0 = 1 / np.sqrt(om)
    cx.plot(lnw, (lo(y0 * np.exp(h)) - lo(y0 * np.exp(-h))) / (2 * h), "o", color=CARDINAL, ms=6)
cx.axhline(1, color=GRAY, ls=":", lw=1.2, zorder=0); cx.axhline(2, color=GRAY, ls=":", lw=1.2, zorder=0)
cx.text(3.6, 1.05, "independent sites", color="k", fontsize=11); cx.text(-3.8, 2.05, "two sites: the limit", color="k", fontsize=11)
cx.set_xlabel(r"interaction, $\ln\omega = -\Delta g/k_BT$"); cx.set_ylabel(r"Hill coefficient, $n_H$"); cx.set_ylim(0, 2.3)
plt.show()
```

Fig. Two interacting sites. Left: binding curves on a linear axis for four values of the interaction factor $\omega$, with the concentration in units of its value at half saturation. Middle: probabilities of the three ligation states for $\omega = 100$ (thick lines) and for independent sites, $\omega = 1$ (thin dashed lines). Right: the Hill coefficient at half saturation from the formula of the next section (line) and from the numerical slope of the Hill plot (circles).

- **The curves with $\omega > 2$ are sigmoidal.** They start flat and turn upward, the shape that independent sites cannot produce.
- **The half-filled intermediate disappears** as $\omega$ grows. Independent sites are half filled half of the time at the midpoint.
- **The Hill coefficient rises from 1 toward 2**, the number of sites, as the interaction grows. Negative cooperativity gives values below 1.

Expanding the binding curve at small concentration gives $Y \approx y + (\omega - 2)y^2$, so the curvature at the origin changes sign at $\omega = 2$. Between 1 and 2 the sites cooperate without an inflection point, which is why the Hill plot and not the eye is the test.

#### The Hill coefficient is a fluctuation

The **Hill coefficient** is the slope of the Hill plot,

$$
n_H = \frac{d\ln[Y/(1 - Y)]}{d\ln x} = \frac{1}{Y(1 - Y)}\,\frac{dY}{d\ln x}
$$

Since $dY/d\ln x = \sigma_N^2/n$ by the fluctuation relation, the slope is a ratio of two variances.

:::{important} **Hill coefficient**

$$
n_H = \frac{\sigma_N^2}{n\,Y(1 - Y)}, \qquad 1 \le n_H \le n \ \ \text{for positive cooperativity}
$$

- $\sigma_N^2$: the variance of the number bound. $n\,Y(1 - Y)$: the variance that $n$ independent identical sites would have at the same saturation $Y$.
- $n_H = 1$: the sites fluctuate as independent coins.
- $n_H > 1$: the sites fill and empty **together**, so the number bound fluctuates more than for independent sites.
- $n_H < 1$: the number bound fluctuates less. Either the sites oppose each other or they are simply different, and a binding curve alone cannot tell these apart.
:::

Read this way the Hill coefficient needs no model. For the two-site model at half saturation, $\sigma_N^2 = 1 - p_1$ and $n\,Y(1 - Y) = 1/2$, so

$$
n_H = 2\,(1 - p_1) = \frac{2\sqrt{\omega}}{1 + \sqrt{\omega}}
$$

the curve in the right panel above. It is twice the probability that the molecule is not in the intermediate state, 1.82 for $\omega = 100$.

The upper limit $n_H = n$ is reached only if partly filled molecules never occur. That all-or-none molecule has the polynomial $\Xi = 1 + (x/K)^n$ and the binding curve

$$
Y = \frac{x^n}{K^n + x^n}
$$

the **Hill equation**. Hill proposed it in 1910 for hemoglobin as an empirical fit. Statistical mechanics identifies it as a limit: the interaction is so strong that the molecule has only two states.

:::{tip} **Going further: why the Hill coefficient cannot exceed the number of sites**
:class: dropdown

The number bound lies between 0 and $n$, and its mean is $nY$. Among all distributions on that interval with that mean, which has the largest variance? Since $0 \le N \le n$, the product $N(n - N)$ is never negative, so $\langle N^2\rangle \le n\langle N\rangle$ and

$$
\sigma_N^2 = \langle N^2\rangle - \langle N\rangle^2 \le n\langle N\rangle - \langle N\rangle^2 = n^2\,Y(1 - Y)
$$

Dividing by $n\,Y(1 - Y)$ gives $n_H \le n$. Equality requires $N(n - N) = 0$ for every molecule, which means that each molecule is either empty or full: $N = n$ with probability $Y$ and $N = 0$ otherwise. Any population of partly filled molecules lowers the variance and with it the Hill coefficient.

The same inequality bounds every cooperative transition in this lecture. A unit that can switch between two values has the largest possible variance when it visits only those two values, and the steepness of a transition counts how much of the molecule switches at once.
:::

```{code-cell} python
:tags: [hide-input]
# fig: bd_hill
n = 4
models = [(r"independent, $\omega = 1$", [comb(n, N) for N in range(n + 1)], "k", (0.5, 1.2)),
          (r"pairwise $\omega = 3$", [comb(n, N) * 3.0 ** (N * (N - 1) / 2) for N in range(n + 1)], TEAL, (0.5, 1.72)),
          (r"pairwise $\omega = 30$", [comb(n, N) * 30.0 ** (N * (N - 1) / 2) for N in range(n + 1)], ORANGE, (0.5, 3.47)),
          ("all or none", [1, 0, 0, 0, 1], CARDINAL, (0.5, 4.2))]

fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"wspace": 0.3})
u = np.logspace(-2.2, 2.2, 600)
for lab, w, col, (tx, ty) in models:
    w = np.asarray(w, float)
    x_half = w[-1] ** (-1 / n)                                # these polynomials are symmetric: half saturation where w_n x^n = 1
    mean, var, _ = binding_stats(w, u * x_half)
    Y = mean / n
    ax.plot(np.log10(u), np.log10(Y / (1 - Y)), color=col)
    bx.plot(Y, var / (n * Y * (1 - Y)), color=col)
    bx.text(tx, ty, lab, color=col, fontsize=11.5, ha="center")
ax.text(-0.2, 3.2, "all or none:\nslope 4", color=CARDINAL, fontsize=11.5, ha="right", va="center")
ax.text(1.2, -0.55, "independent:\nslope 1", color="k", fontsize=11.5, va="center")
ax.set_xlabel(r"$\log_{10}(x/x_{1/2})$"); ax.set_ylabel(r"$\log_{10}[Y/(1 - Y)]$"); ax.set_xlim(-2.2, 2.2); ax.set_ylim(-4, 4)
bx.set_xlabel(r"fraction of sites filled, $Y$"); bx.set_ylabel(r"Hill coefficient, $n_H$"); bx.set_xlim(0, 1); bx.set_ylim(0, 4.7)
plt.show()
```

Fig. Four sites in which every pair of bound ligands gains the same interaction factor $\omega$, so that $w_N = \binom{4}{N}\omega^{N(N-1)/2}K^{-N}$, together with the all-or-none molecule of the Hill equation. Left: Hill plots. Right: the Hill coefficient along each binding curve.

- **The Hill plot of an interacting molecule is not a straight line.** At very low and very high concentration its slope is 1, because the first ligand to arrive and the last to leave have nobody to cooperate with.
- **The slope is largest near half saturation**, and that maximum is what is quoted as the Hill coefficient.
- **It is an effective number of sites that switch as a unit**, at most the true number.

### Allostery: the Monod-Wyman-Changeux model

Where does the interaction between sites come from? The four oxygen sites of hemoglobin are too far apart for the bound oxygens to feel each other. Monod, Wyman and Changeux proposed in 1965 that the sites communicate through the conformation of the whole protein. Their model needs only the ideas of this module.

1. The molecule has two conformations, **T** (tense) and **R** (relaxed), and all $n$ sites switch together.
2. Without ligand T is the more stable. The ratio of populations is the **allosteric constant** $L = p_{T_0}/p_{R_0} = e^{-\beta(G_T - G_R)} > 1$.
3. Within either conformation the sites are identical and independent. R binds ligand tightly, with dissociation constant $K_R$, and T binds weakly, with $K_T = K_R/c$ and $c < 1$.

The partition function is a sum over the two conformations, and within each it is the independent-site polynomial.

:::{important} **MWC binding polynomial**

$$
\Xi = (1 + \alpha)^n + L\,(1 + c\,\alpha)^n, \qquad \alpha = \frac{x}{K_R}
$$

$$
Y = \frac{\alpha(1 + \alpha)^{n-1} + L\,c\,\alpha(1 + c\,\alpha)^{n-1}}{(1 + \alpha)^n + L\,(1 + c\,\alpha)^n}
$$

- The first term of $\Xi$ sums the states of R, the second those of T.
- $L$: the allosteric constant, the odds of T over R in the empty molecule.
- $c = K_R/K_T$: the ratio of the two affinities. $\alpha$: the ligand concentration in units of $K_R$.
- The fraction of molecules in R is the first term divided by $\Xi$.
:::

Neither conformation is cooperative on its own. The cooperativity is in the sum. A molecule with $N$ ligands bound is found in the two conformations with odds

$$
\frac{p(R, N)}{p(T, N)} = \frac{1}{L\,c^N}
$$

so **each ligand that binds multiplies the odds of R by $1/c$**, a free energy of $k_BT\ln(1/c)$ per ligand in favor of R. The first ligands bind to the weak T form, each one tips the balance, and once the molecule has switched the remaining sites are the strong ones. For the molecule to start in T and end in R the model needs $L \gg 1$ and $L\,c^n \ll 1$.

:::{note} **Example: counting ligands to the switch**

A four-site MWC molecule has $L = 10^4$ and $c = 0.01$. Find the odds of R over T for each number of ligands bound.

**Solution.** The odds are $1/(Lc^N) = 10^{2N - 4}$:

| ligands bound | 0 | 1 | 2 | 3 | 4 |
|:--|:-:|:-:|:-:|:-:|:-:|
| odds of R over T | $10^{-4}$ | $10^{-2}$ | $1$ | $10^{2}$ | $10^{4}$ |

Each ligand favors R by $\ln 100 = 4.6\,k_BT$, and the cost of the conformational change, $\ln L = 9.2\,k_BT$, is paid off by exactly two of them. The empty molecule is almost always T and the full one almost always R.
:::

#### Hemoglobin against myoglobin

The figure below compares one-site curves with an MWC curve for $n = 4$, $L = 10^4$ and $c = 0.01$. These values are illustrative, of the size quoted for hemoglobin, and $K_R$ is set so that half saturation falls at 26 torr of oxygen.

```{code-cell} python
:tags: [hide-input]
def mwc_weights(n, L, c):
    """Weights of the MWC binding polynomial in alpha = x / K_R: both conformations with N ligands bound."""
    return np.array([comb(n, N) * (1 + L * c**N) for N in range(n + 1)])

n, L, c = 4, 1e4, 0.01
w_hb = mwc_weights(n, L, c)
lo, hi = -3.0, 6.0                                 # half saturation in units of K_R, by bisection on a log scale
for _ in range(60):
    mid = 0.5 * (lo + hi)
    lo, hi = (mid, hi) if binding_stats(w_hb, 10.0**mid)[0] < n / 2 else (lo, mid)
a50 = 10.0**lo
P50_hb, P50_mb = 26.0, 2.8                         # torr
K_R = P50_hb / a50                                 # fixes K_R from the midpoint of hemoglobin
```

```{code-cell} python
:tags: [hide-input]
# fig: bd_mwc
p = np.linspace(0.01, 120, 600)
mean, var, prob = binding_stats(w_hb, p / K_R)
alpha = p / K_R
pR = (1 + alpha)**n / ((1 + alpha)**n + L * (1 + c * alpha)**n)

fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.4, 3.8), gridspec_kw={"wspace": 0.3})
for x0, x1, name in [(20, 40, "tissue"), (90, 105, "lungs")]:
    ax.axvspan(x0, x1, color=GRAY, alpha=0.16, lw=0); ax.text(0.5 * (x0 + x1), 1.05, name, ha="center", color="k", fontsize=12)
ax.plot(p, p / (P50_mb + p), color=TEAL, label="one site, 2.8 torr"); ax.plot(p, mean / n, color=CARDINAL, label="four sites, MWC")
ax.plot(p, p / (P50_hb + p), color=ORANGE, ls="--", label="one site, 26 torr")
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=10.5, columnspacing=0.8, handlelength=1.4, handletextpad=0.4)
ax.set_xlabel("oxygen pressure (torr)"); ax.set_ylabel(r"fraction of sites filled, $Y$"); ax.set_xlim(0, 120); ax.set_ylim(0, 1.13)

bx.plot(p, pR, color=TEAL, ls="--")
for N in range(n + 1):
    bx.plot(p, prob[:, N], color=PURPLE if N == 0 else CARDINAL if N == n else ORANGE, lw=2.4 if N in (0, n) else 1.6)
bx.text(13, 0.80, "empty", color=PURPLE, fontsize=12); bx.text(84, 0.70, "four bound", color=CARDINAL, fontsize=12)
bx.text(31, 0.93, "in R", color=TEAL, fontsize=12); bx.text(52, 0.31, "one, two or\nthree bound", color=ORANGE, fontsize=12, va="center")
bx.set_xlabel("oxygen pressure (torr)"); bx.set_ylabel("probability"); bx.set_xlim(0, 120); bx.set_ylim(0, 1.03)
plt.show()
```

Fig. Oxygen binding in the MWC model. Left: a four-site MWC molecule with half saturation at 26 torr (red), a one-site binder with the same midpoint (orange, dashed) and a one-site binder as tight as myoglobin (teal). The bands mark the oxygen pressures of working tissue and of the lungs. Right: for the MWC molecule, the probabilities of the ligation states and the fraction of molecules in the R conformation (dashed).

- **The sigmoidal curve is what makes hemoglobin a transport protein.** It is nearly full in the lungs and gives up a third of its oxygen at the pressure of working tissue.
- **One-site binders do worse.** One with the same midpoint delivers less, and one as tight as myoglobin holds on to almost everything, which is right for a store.
- **The population switches from T to R** over the same narrow range of pressure, and the molecules with one, two or three oxygens are never more than a minority.

:::{note} **Example: oxygen delivered between lungs and tissue**

For the MWC molecule of the figure, half saturation is at $\alpha = 10$, so $K_R = 2.6$ torr and $K_T = 260$ torr. How much oxygen does it release between 100 torr (lungs) and 30 torr (working tissue), compared with the two one-site binders?

**Solution.** Evaluating $Y$ at the two pressures:

| binder | $Y$ at 100 torr | $Y$ at 30 torr | delivered |
|:--|:-:|:-:|:-:|
| MWC, four sites | 0.96 | 0.61 | 0.36 |
| one site, midpoint 26 torr | 0.79 | 0.54 | 0.26 |
| one site, midpoint 2.8 torr | 0.97 | 0.91 | 0.06 |

The cooperative molecule delivers 36% of its capacity over a 3-fold drop in pressure. The Hill coefficient of the model at half saturation is 3.0.
:::

The MWC model is not the only one. In the sequential model of Koshland, Némethy and Filmer each subunit changes conformation as its own site fills, and neighbors interact, which is closer to the two-site model above. Both are binding polynomials, and both are tested the same way: against the full set of ligation-state populations.

#### The fluctuations behind the Hill coefficient

The statement $n_H = \sigma_N^2/[n\,Y(1 - Y)]$ can be seen directly by looking at individual molecules. The cell below draws the number bound for 20 000 molecules from the exact probabilities, once for four independent sites and once for the MWC molecule, both at half saturation.

```{code-cell} python
:tags: [hide-input]
# fig: bd_occupancy
rng = np.random.default_rng(3)
M = 20_000
w_ind = np.array([comb(n, N) for N in range(n + 1)], float)

def sample_bound(w, x, M):
    """Number of ligands on each of M molecules, drawn from the ligation-state probabilities."""
    return rng.choice(len(w), size=M, p=binding_stats(w, x)[2])

fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.4, 3.8), gridspec_kw={"wspace": 0.3})
Ns = np.arange(n + 1)
for k, (name, w, x0, col) in enumerate([("independent sites", w_ind, 1.0, TEAL), ("MWC", w_hb, a50, CARDINAL)]):
    counts = np.bincount(sample_bound(w, x0, M), minlength=n + 1) / M
    ax.bar(Ns + (k - 0.5) * 0.38, counts, width=0.36, color=col, alpha=0.8, label=name)
    ax.plot(Ns + (k - 0.5) * 0.38, binding_stats(w, x0)[2], "k_", ms=14, mew=2)
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=12)
ax.set_xlabel(r"ligands bound to one molecule, $N$"); ax.set_ylabel("fraction of molecules"); ax.set_xticks(Ns); ax.set_ylim(0, 0.45)

u = np.logspace(-1.5, 1.5, 13)                     # concentration relative to the half-saturation point
grid = np.logspace(-1.7, 1.7, 300)
for name, w, x0, col, ty in [("independent sites", w_ind, 1.0, TEAL, 0.62), ("MWC", w_hb, a50, CARDINAL, 3.25)]:
    mean, var, _ = binding_stats(w, grid * x0)
    Yg = mean / n
    bx.semilogx(grid, var / (n * Yg * (1 - Yg)), color=col)
    est = []
    for uu in u:
        Nsam = sample_bound(w, uu * x0, M)
        Ys = Nsam.mean() / n
        est.append(Nsam.var() / (n * Ys * (1 - Ys)))
    bx.semilogx(u, est, "o", color=col, ms=6, mfc="white", mew=1.8)
    bx.text(0.022, ty, name, color=col, fontsize=12)
bx.set_xlabel(r"ligand concentration, $x/x_{1/2}$"); bx.set_ylabel(r"$\sigma_N^2/[\,n\,Y(1 - Y)\,]$"); bx.set_ylim(0, 3.7); bx.set_xlim(grid[0], grid[-1])
plt.show()
```

Fig. Sampled molecules. Left: the distribution of the number bound at half saturation for four independent sites (teal) and for the MWC molecule (red), from 20 000 sampled molecules each (bars) and from the polynomial (black marks). Right: the variance of the sampled molecules relative to the binomial value (circles) and the slope of the Hill plot computed from the polynomial (lines).

- **Both populations carry two ligands per molecule on average.** For independent sites two is also the most common number.
- **For the MWC molecule two is the least common number.** The population is split between nearly empty and nearly full molecules, and the variance is three times the binomial value.
- **The circles lie on the lines.** The variance of the number bound and the slope of the Hill plot are the same quantity.

#### Allostery is linkage

An **allosteric effector** is a second ligand, A, that binds somewhere else on the molecule and changes its affinity for X. In the MWC picture it does so by preferring one conformation. Suppose that A binds to one site that exists only in the T form, with dissociation constant $K_A$. The T term of the polynomial gains a factor,

$$
\Xi(x, a) = (1 + \alpha)^n + L\left(1 + \frac{a}{K_A}\right)(1 + c\,\alpha)^n
$$

so the effector acts as a larger allosteric constant, $L_{\rm app} = L\,(1 + a/K_A)$. It stabilizes T, and oxygen has to pay more to switch the molecule. Protons, carbon dioxide and 2,3-bisphosphoglycerate all lower the oxygen affinity of hemoglobin in this way, which helps it unload in tissue.

There are now two ligands and two binding curves, $\langle N_X\rangle = \partial\ln\Xi/\partial\ln x$ and $\langle N_A\rangle = \partial\ln\Xi/\partial\ln a$, and both are derivatives of the same function. Differentiating once more, in the other variable, gives the same mixed second derivative from either side.

:::{important} **Linkage relation**

$$
\left(\frac{\partial\langle N_X\rangle}{\partial\ln a}\right)_{x} = \left(\frac{\partial\langle N_A\rangle}{\partial\ln x}\right)_{a} = \mathrm{cov}(N_X, N_A)
$$

- $N_X$, $N_A$: the numbers of the two ligands on one molecule. $x$, $a$: their free concentrations.
- The effect of A on the binding of X equals the effect of X on the binding of A.
- Both equal the covariance of the two numbers bound: negative when the ligands exclude each other, positive when they help each other.
:::

If A pushes X off the protein, then X pushes A off, by the same amount. The order of differentiation does not matter, the same fact that gave the [Maxwell relations](../2_thermo/02_FreeEnergies.md) of thermodynamics, and it holds for any model. For hemoglobin it says that binding oxygen must release the effectors that inhibit oxygen binding.

```{code-cell} python
:tags: [hide-input]
# fig: bd_linkage
def linked(alpha, a, n=4, L=1e4, c=0.01):
    """MWC molecule with an effector that binds to one site of the T form only (a in units of K_A).

    Returns <N_X>, <N_A> and cov(N_X, N_A), from the weights of R, T without effector and T with effector."""
    wR, wT0 = (1 + alpha)**n, L * (1 + c * alpha)**n
    wT1 = wT0 * a
    Xi = wR + wT0 + wT1
    NX_R, NX_T = n * alpha / (1 + alpha), n * c * alpha / (1 + c * alpha)     # oxygen bound within each conformation
    NX = (wR * NX_R + (wT0 + wT1) * NX_T) / Xi
    NA = wT1 / Xi
    return NX, NA, wT1 * NX_T / Xi - NX * NA

def dlog(f, z, h=1e-4):
    """Derivative of f with respect to ln z, by central difference."""
    return (f(z * np.exp(h)) - f(z * np.exp(-h))) / (2 * h)

alpha_pts = np.logspace(-0.5, 2.5, 13)
a_eff = 10.0
dNX_dlna = dlog(lambda z: linked(alpha_pts, z)[0], a_eff)        # oxygen curve, differentiated in the effector
dNA_dlnx = dlog(lambda z: linked(z, a_eff)[1], alpha_pts)        # effector curve, differentiated in oxygen

p = np.linspace(0.01, 150, 600)
fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.4, 3.8), gridspec_kw={"wspace": 0.3})
for a_val, col in [(0, "k"), (3, TEAL), (10, ORANGE), (30, CARDINAL)]:
    ax.plot(p, linked(p / K_R, a_val)[0] / 4, color=col, label=f"{a_val}")
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4, fontsize=12, title=r"effector, $a/K_A$", title_fontsize=12, columnspacing=1.2, handlelength=1.2)
ax.set_xlabel("oxygen pressure (torr)"); ax.set_ylabel(r"oxygen sites filled, $Y$"); ax.set_xlim(0, 150); ax.set_ylim(0, 1.03)

pg = np.logspace(-0.3, 2.6, 300) * K_R
bx.semilogx(pg, linked(pg / K_R, a_eff)[1], color=ORANGE); bx.semilogx(pg, linked(pg / K_R, a_eff)[2], color="k")
bx.semilogx(alpha_pts * K_R, dNX_dlna, "o", color=CARDINAL, ms=7, mfc="white", mew=1.8, label=r"$\partial\langle N_X\rangle/\partial\ln a$")
bx.semilogx(alpha_pts * K_R, dNA_dlnx, "x", color=TEAL, ms=6, mew=1.8, label=r"$\partial\langle N_A\rangle/\partial\ln x$")
bx.axhline(0, color=GRAY, lw=1.0, ls=":", zorder=0)
bx.text(1.5, 1.0, r"effector bound, $\langle N_A\rangle$", color=ORANGE, fontsize=12); bx.text(1.5, -0.3, r"cov$(N_X, N_A)$", color="k", fontsize=12)
bx.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=12)
bx.set_xlabel("oxygen pressure (torr)"); bx.set_ylabel("per molecule"); bx.set_xlim(pg[0], pg[-1]); bx.set_ylim(-0.85, 1.15)
plt.show()
```

Fig. An effector that binds only the T form of the MWC molecule. Left: oxygen binding curves at four effector concentrations. Right: at $a/K_A = 10$, the amount of effector bound (orange), the covariance of the two numbers bound computed from the state probabilities (black), and the two derivatives of the linkage relation computed numerically from the two binding curves (symbols).

- **The effector shifts the oxygen curve to higher pressure** without changing its shape much.
- **Oxygen expels the effector.** The amount of effector bound falls from 0.9 to nearly zero as the molecule fills with oxygen.
- **The covariance is negative.** Molecules that carry the effector are T molecules, and T molecules carry less oxygen. The two derivatives, taken from two different binding curves, agree with it and with each other.

Set the number of sites, the allosteric constant $L$ and the affinity ratio $c$ in the widget below, then move the ligand concentration or press **sweep ligand**. The bottom row shows all $2(n + 1)$ species, T as squares and R as circles, with areas proportional to their probabilities. Things to try: find the largest Hill slope you can for four sites; set $c = 1$; raise $L$ until the molecule can no longer switch; go to one site.

```{anywidget} ../widgets/mwc_binding.mjs
{"n": 4, "L": 10000, "c": 0.01}
```

### Cooperativity along a chain: the helix-coil transition

In the MWC model all sites talk to all others through one global switch. In a polymer the units are arranged in a line and each talks to its neighbors. The classic example is a polypeptide of $N$ residues, each of which is either in an **α-helix** (h) or in a disordered **coil** (c). Heat a helical peptide and it melts into a coil over a few degrees, far more sharply than $N$ independent residues would.

Zimm and Bragg assigned a statistical weight to every sequence of h and c.

- A coil residue has weight 1. This is the reference.
- A helical residue has weight $s = e^{-\beta\Delta g}$, the **propagation** parameter: the free energy of adding one residue to an existing helix, where the hydrogen bond gained competes with the backbone entropy lost. $s > 1$ favors helix.
- Every uninterrupted helical stretch carries one extra factor $\sigma \ll 1$, the **nucleation** parameter. The first turn of a helix has to freeze several residues before the first hydrogen bond can form, so starting a helix costs entropy that extending it does not.

A configuration with $n_h$ helical residues in $n_{\rm seg}$ separate stretches has weight $s^{n_h}\sigma^{n_{\rm seg}}$. The chain `cchhhhcchhc`, for example, has weight $\sigma s^4\cdot\sigma s^2$. The partition function is the sum over all $2^N$ sequences, and for a long chain it can be done exactly.

:::{important} **Zimm-Bragg model of the helix-coil transition**

$$
Z_N = \sum_{\{h,c\}} s^{n_h}\sigma^{n_{\rm seg}} \approx \lambda_+^N, \qquad \lambda_+ = \tfrac12\left[1 + s + \sqrt{(1 - s)^2 + 4\sigma s}\,\right]
$$

$$
\theta = \frac{\langle n_h\rangle}{N} = \frac{1}{N}\frac{\partial\ln Z_N}{\partial\ln s} \approx \frac{\partial\ln\lambda_+}{\partial\ln s}, \qquad \left.\frac{d\theta}{d\ln s}\right|_{s=1} = \frac{1}{4\sqrt{\sigma}}
$$

- $\theta$: the fraction of helix, the quantity that circular dichroism measures.
- $s$: the weight of a helical residue. $\sigma$: the extra weight of starting a helical stretch.
- $\lambda_+$: the larger eigenvalue of the $2\times 2$ transfer matrix of the model.
- The midpoint is at $s = 1$, and the transition there is $1/\sqrt{\sigma}$ times steeper than for independent residues.
:::

$\ln s$ plays the role that $\ln x$ played for binding: it is the field that favors one state of each unit. With $\sigma = 1$ the residues are independent, $\lambda_+ = 1 + s$ and $\theta = s/(1 + s)$, the one-site isotherm once more. A small $\sigma$ couples each residue to its neighbor, because being helical is cheap only next to another helical residue.

:::{tip} **Going further: the transfer matrix**
:class: dropdown

The weight of a residue depends only on its own state and the state of the residue before it. So the sum over $2^N$ sequences can be built up one residue at a time. Collect the four possible weights for adding a residue in a matrix, with rows labeled by the previous residue and columns by the new one, in the order (h, c):

$$
\mathbf{M} = \begin{pmatrix} s & 1 \\ \sigma s & 1 \end{pmatrix}
\qquad
\begin{array}{ll}
\text{h after h: } s & \text{c after h: } 1 \\
\text{h after c: } \sigma s & \text{c after c: } 1
\end{array}
$$

Let the row vector $(a_h, a_c)$ hold the total weight of all chains of a given length that end in h and in c. Multiplying by $\mathbf{M}$ from the right appends one residue and updates both totals. Starting from $(0, 1)$, as if a coil residue preceded the chain, $N$ multiplications give

$$
Z_N = \begin{pmatrix} 0 & 1 \end{pmatrix}\mathbf{M}^N\begin{pmatrix} 1 \\ 1 \end{pmatrix}
$$

For two residues this gives $1 + 2\sigma s + \sigma s^2$, which is the sum over cc, hc, ch and hh. The eigenvalues of $\mathbf{M}$ solve $\lambda^2 - (1 + s)\lambda + s(1 - \sigma) = 0$:

$$
\lambda_\pm = \tfrac12\left[1 + s \pm \sqrt{(1 - s)^2 + 4\sigma s}\,\right]
$$

and $\mathbf{M}^N$ is a combination of $\lambda_+^N$ and $\lambda_-^N$. Since $\lambda_+ > \lambda_-$, the first term takes over for a long chain, and $\ln Z_N \approx N\ln\lambda_+$.

At the midpoint $s = 1$ the eigenvalues are $1 \pm\sqrt{\sigma}$. Differentiating $\ln\lambda_+$ twice with respect to $\ln s$ there gives the slope $1/(4\sqrt{\sigma})$. The mean number of helical stretches is $\langle n_{\rm seg}\rangle = \partial\ln Z_N/\partial\ln\sigma$, which at $s = 1$ is $N\sqrt{\sigma}/[2(1 + \sqrt{\sigma})]$. Half of the residues are helical, so the average helical stretch is $1 + 1/\sqrt{\sigma}$ residues long.
:::

The cell below checks the matrix against a sum over all $2^{12}$ sequences of a chain of 12 residues. The matrix works equally well for a thousand residues, where $2^{1000}$ sequences are out of reach.

```{code-cell} python
:tags: [hide-input]
def zimm_bragg_Z(s, sigma, N):
    """Partition function of a chain of N residues from the transfer matrix."""
    M = np.array([[s, 1.0], [sigma * s, 1.0]])
    return np.array([0.0, 1.0]) @ np.linalg.matrix_power(M, N) @ np.array([1.0, 1.0])

def helix_fraction(s, sigma, N, h=1e-5):
    """Helix fraction (1/N) d ln Z / d ln s, by central difference."""
    return (np.log(zimm_bragg_Z(s * np.exp(h), sigma, N)) - np.log(zimm_bragg_Z(s * np.exp(-h), sigma, N))) / (2 * h * N)

def helix_fraction_long(s, sigma):
    """Helix fraction of the infinite chain, s (d lambda_+ / ds) / lambda_+."""
    D = np.sqrt((1 - s)**2 + 4 * sigma * s)
    return s * 0.5 * (1 + (s - 1 + 2 * sigma) / D) / (0.5 * (1 + s + D))

def helix_fraction_enumerated(s, sigma, N):
    """Helix fraction by summing over all 2^N sequences: 1 = helix, 0 = coil."""
    Z = nh_sum = 0.0
    for seq in product((0, 1), repeat=N):
        n_h = sum(seq)
        n_seg = sum(1 for i in range(N) if seq[i] == 1 and (i == 0 or seq[i - 1] == 0))
        wt = s**n_h * sigma**n_seg
        Z += wt; nh_sum += n_h * wt
    return nh_sum / (N * Z)

for sigma in [1.0, 1e-2]:
    for s in [0.8, 1.5]:
        print(f"sigma = {sigma:4.2f}, s = {s}: all sequences {helix_fraction_enumerated(s, sigma, 12):.6f},"
              f" matrix {helix_fraction(s, sigma, 12):.6f}")
```

```{code-cell} python
:tags: [hide-input]
# fig: bd_helix
s = np.logspace(-0.7, 0.7, 400)
fig, (ax, bx, cx) = plt.subplots(1, 3, figsize=(12.5, 3.7), gridspec_kw={"wspace": 0.3})

for sigma, col, lab, (tx, ty) in [(1.0, "k", r"$\sigma = 1$", (0.22, 0.30)), (1e-2, TEAL, r"$10^{-2}$", (0.36, 0.12)), (1e-4, CARDINAL, r"$10^{-4}$", (1.2, 0.40))]:
    ax.semilogx(s, helix_fraction_long(s, sigma), color=col); ax.text(tx, ty, lab, color=col, fontsize=12)
ax.text(0.215, 0.92, "long chain", color="k", fontsize=12)
ax.set_ylabel(r"helix fraction, $\theta$")

sigma = 1e-3
for N, col in [(12, ORANGE), (30, PURPLE), (100, TEAL), (300, CARDINAL)]:
    bx.semilogx(s, [helix_fraction(si, sigma, N) for si in s], color=col, label=f"$N$ = {N}")
bx.semilogx(s, helix_fraction_long(s, sigma), color="k", lw=1.4, ls="--", label="long chain")
bx.legend(loc="lower right", fontsize=10.5, handlelength=1.2, borderaxespad=0.1, labelspacing=0.3)
bx.text(0.215, 0.92, r"$\sigma = 10^{-3}$", color="k", fontsize=12)

s_pts = np.logspace(-0.6, 0.6, 9)
for sigma, col, lab, (tx, ty) in [(1.0, "k", r"$\sigma = 1$", (0.22, 0.30)), (1e-1, TEAL, r"$10^{-1}$", (0.33, 0.14)), (1e-2, ORANGE, r"$10^{-2}$", (2.3, 0.22))]:
    cx.semilogx(s, [helix_fraction(si, sigma, 12) for si in s], color=col); cx.text(tx, ty, lab, color=col, fontsize=12)
    cx.semilogx(s_pts, [helix_fraction_enumerated(si, sigma, 12) for si in s_pts], "o", color=col, ms=6, mfc="white", mew=1.8)
cx.text(0.215, 0.92, r"$N = 12$", color="k", fontsize=12)
for a in (ax, bx, cx):
    a.set_xlabel(r"propagation parameter, $s$"); a.set_xlim(s[0], s[-1]); a.set_ylim(0, 1.03)
    a.set_xticks([0.2, 0.5, 1, 2, 5]); a.set_xticklabels(["0.2", "0.5", "1", "2", "5"]); a.minorticks_off()
plt.show()
```

Fig. The helix-coil transition in the Zimm-Bragg model. Left: a long chain for three values of the nucleation parameter. Middle: chains of 12 to 300 residues at $\sigma = 10^{-3}$, with the long-chain limit (dashed). Right: a chain of 12 residues from the transfer matrix (lines) and from the sum over all $2^{12}$ sequences (circles).

- **A small $\sigma$ sharpens the transition.** The response is that of blocks of about $1/\sqrt{\sigma}$ residues switching together. The same number appears as a length: at the midpoint the average helical stretch is $1 + 1/\sqrt{\sigma}$ residues long. With $\sigma$ between $10^{-3}$ and $10^{-4}$, the range found for polypeptides, that is 30 to 100 residues.
- **Short chains do not form helices.** A chain shorter than the cooperative length pays the nucleation penalty for a helix that is too short to earn it back. Its transition is broad and displaced to $s > 1$. This is why short peptides are mostly disordered in water even when the same sequence is helical inside a protein.
- **There is still no phase transition.** Even for $N\to\infty$ the curve is smooth as long as $\sigma > 0$. The helix fraction jumps only in the limit $\sigma\to 0$, where the chain is all helix or all coil.

:::{tip} **Going further: the largest eigenvalue is a free energy, and a rate function**
:class: dropdown

For a long chain $Z_N \approx \lambda_+^N$, so the free energy is extensive, $F = -Nk_BT\ln\lambda_+$, and $-k_BT\ln\lambda_+$ is the **free energy per residue**. The transfer matrix replaced a sum over $2^N$ states by the largest eigenvalue of a $2\times 2$ matrix, and all the thermodynamics of the chain is in that one number.

**A generating function for correlated units.** As for the binding polynomial, multiplying $s$ by $e^t$ generates the moments of the number of helical residues:

$$
\langle e^{t n_h}\rangle = \frac{Z_N(se^t)}{Z_N(s)} \approx \left[\frac{\lambda_+(se^t)}{\lambda_+(s)}\right]^N
$$

The logarithm of the left side grows in proportion to $N$, with the coefficient $\Lambda(t) = \ln\lambda_+(se^t) - \ln\lambda_+(s)$. That is all a large deviation principle needs. The residues are not independent, so Cramér's theorem of Lecture 1.3 does not apply directly, and its extension to correlated variables, the Gärtner-Ellis theorem, gives the same form:

$$
p(\theta) \approx e^{-N I(\theta)}, \qquad I(\theta) = \max_t\,[\,t\theta - \Lambda(t)\,]
$$

The rate function of the helix fraction is the Legendre transform of $\ln\lambda_+$, as the rate function of the saturation was the Legendre transform of $\ln\Xi$. Its curvature at the minimum is the inverse of the variance per residue, $4\sqrt{\sigma}$ at the midpoint, so a small $\sigma$ makes the rate function shallow and the helix fraction of a chain fluctuate strongly.

**Why there is no phase transition.** A phase transition would need $I(\theta)$ to be flat between two values of $\theta$, which requires a kink in $\ln\lambda_+$ as a function of $\ln s$. A matrix with positive entries has a largest eigenvalue that is never degenerate (the Perron-Frobenius theorem), and a nondegenerate eigenvalue is a smooth function of the entries. So $\ln\lambda_+$ is smooth, $I(\theta)$ has one minimum, and the transition is a crossover, however sharp. Only at $\sigma = 0$ do the two eigenvalues, 1 and $s$, cross at $s = 1$ and produce a kink.

**The correlation length.** The second eigenvalue sets how far the state of one residue is felt along the chain. Correlations decay as $(\lambda_-/\lambda_+)^r$ with the separation $r$, a length of $1/\ln(\lambda_+/\lambda_-) \approx 1/(2\sqrt{\sigma})$ residues at the midpoint. The same $2\times 2$ matrix returns as the one-dimensional Ising model in [Module 4](../4_ising/00_phase_transitions.md), with the same conclusion: a true phase transition needs an infinite system, and for short-range interactions it needs more than one dimension.
:::

### Two-state folding: the cooperative limit

A small globular protein behaves as the limit that the helix-coil chain only approaches: to a good approximation the whole molecule is either folded (F) or unfolded (U), with no populated intermediates. That is the two-level system of [Lecture 3.2](nvt.md), with free energies in place of energies. The unfolded state has higher enthalpy, from broken contacts, and much higher entropy, from its many conformations.

:::{important} **Two-state unfolding**

$$
f_U = \frac{K}{1 + K}, \qquad \ln K = -\frac{\Delta H}{R}\left(\frac{1}{T} - \frac{1}{T_m}\right)
$$

$$
\left.\frac{df_U}{dT}\right|_{T_m} = \frac{\Delta H}{4RT_m^2}, \qquad C_{\rm ex} = \frac{d\langle H\rangle}{dT} = \frac{\Delta H^2 f_U(1 - f_U)}{RT^2} = \frac{\sigma_H^2}{RT^2}
$$

- $f_U$: the fraction of molecules unfolded. $K = p_U/p_F = e^{-\Delta G/RT}$, with $\Delta G = \Delta H - T\Delta S$.
- $\Delta H$, $\Delta S$: the enthalpy and entropy of unfolding per mole, taken as constants. $T_m = \Delta H/\Delta S$: the **melting temperature**, where $f_U = 1/2$.
- $C_{\rm ex}$: the excess heat capacity, the peak that a calorimeter records. $\sigma_H^2 = \Delta H^2 f_U(1 - f_U)$ is the variance of the enthalpy of a molecule that is either at 0 or at $\Delta H$.
- The width of the transition is about $4RT_m^2/\Delta H$, and the area under the heat capacity peak is $\Delta H$.
:::

The expression for $\ln K$ has the form of $\ln s$ for a helical residue and of $\ln(x/K_d)$ for a site: temperature is the field here, and $\Delta H$ sets how strongly the molecule responds to it. The heat capacity peak is the [energy fluctuation formula](nve.md) of Lecture 3.1 applied to a molecule with two states. Extracting $\Delta H$ from the temperature dependence of an equilibrium constant is the **van 't Hoff analysis**, and the result is called the van 't Hoff enthalpy. It is the enthalpy of whatever unit switches as a whole.

```{code-cell} python
:tags: [hide-input]
# fig: bd_folding
R = 8.314462618e-3                                 # kJ/(mol K)
Tm = 330.0

def two_state(T, dH, Tm):
    """Fraction unfolded and excess heat capacity (kJ/mol/K) of a two-state molecule with constant dH."""
    K = np.exp(-dH / R * (1 / T - 1 / Tm))
    f = K / (1 + K)
    return f, dH**2 * f * (1 - f) / (R * T**2)

T = np.linspace(290, 370, 1601)
fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.4, 3.8), gridspec_kw={"wspace": 0.3})
for dH, col, (tx, ty), (ux, uy) in [(150.0, PURPLE, (345, 0.80), (345, 9)), (300.0, TEAL, (338.5, 0.60), (339, 22)), (600.0, CARDINAL, (292, 0.22), (334.5, 80))]:
    f, C = two_state(T, dH, Tm)
    ax.plot(T, f, color=col); bx.plot(T, C, color=col)
    bx.plot(T[::80], np.gradient(f * dH, T)[::80], "o", color=col, ms=5, mfc="white", mew=1.5)
    ax.text(tx, ty, f"{dH:.0f} kJ/mol", color=col, fontsize=12); bx.text(ux, uy, f"{dH:.0f}", color=col, fontsize=12)
ax.set_xlabel("temperature (K)"); ax.set_ylabel(r"fraction unfolded, $f_U$"); ax.set_xlim(290, 370); ax.set_ylim(0, 1.03)
bx.set_xlabel("temperature (K)"); bx.set_ylabel(r"$C_{\rm ex}$ (kJ mol$^{-1}$ K$^{-1}$)"); bx.set_xlim(290, 370); bx.set_ylim(0, 105)
plt.show()
```

Fig. Two-state unfolding with a melting temperature of 330 K and three values of the enthalpy of unfolding. Left: melting curves. Right: the excess heat capacity from the fluctuation formula $\sigma_H^2/RT^2$ (lines) and from the numerical derivative of the mean enthalpy (circles).

- **A larger enthalpy gives a sharper transition.** Doubling $\Delta H$ halves the width and raises the peak four times.
- **The area under each peak is $\Delta H$**, measured directly as heat.
- **The enthalpy plays the role of the number of sites.** It measures the size of the unit that switches.

:::{note} **Example: the width of a melting transition**

A protein unfolds at $T_m = 330$ K with $\Delta H = 300$ kJ/mol. Over what range of temperature does it melt, and how high is its heat capacity peak?

**Solution.** $4RT_m^2 = 4\times 8.314\times 10^{-3}\times 330^2 = 3622$ kJ K/mol. The width is

$$
\frac{4RT_m^2}{\Delta H} = \frac{3622}{300} = 12\ \text{K}
$$

At the midpoint $f_U(1 - f_U) = 1/4$, so the peak is $\Delta H^2/4RT_m^2 = 300^2/3622 = 25$ kJ/(mol K), more than 300 times the heat capacity of a mole of liquid water.
:::

**A test for two-state behavior.** The calorimeter gives $\Delta H$ twice: from the area of the peak, which is the heat actually absorbed, and from its shape through the van 't Hoff relation, $\Delta H_{\rm vH} = \sqrt{4RT_m^2\,C_{\rm ex}^{\max}}$. For a two-state molecule the two agree. If the van 't Hoff enthalpy is smaller, the molecule melts in pieces, each smaller than the whole. This is the Hill coefficient again: $n_H \le n$ became $\Delta H_{\rm vH} \le \Delta H_{\rm cal}$. For the helix-coil chain the same analysis gives $\Delta H_{\rm vH} = \Delta h/\sqrt{\sigma}$ for an enthalpy $\Delta h$ per residue, the enthalpy of one cooperative block. Fitting a measured melting curve for $\Delta H$ and $T_m$, with honest error bars, is the worked example of [Theoretical Biophysics 2.1](https://dpotoyan.github.io/TheoBiophys/bayes-maxent/).

### Summary

:::{list-table}
:header-rows: 1
:widths: 22 38 40

* - idea
  - key equation
  - what it says
* - binding polynomial
  - $\Xi(x) = \sum_N w_N x^N$
  - a macromolecule is a small open system
* - binding curve
  - $\langle N\rangle = \dfrac{\partial\ln\Xi}{\partial\ln x}, \quad \sigma_N^2 = \dfrac{\partial\langle N\rangle}{\partial\ln x}$
  - the slope of a titration is a fluctuation
* - one site
  - $\theta = \dfrac{x}{K_d + x}, \quad K_d = c^\circ e^{\Delta G^\circ/k_BT}$
  - a hyperbola, 81-fold from 10% to 90%
* - independent sites
  - $\Xi = \prod_j(1 + x/K_j)$
  - a sum of hyperbolas, never sigmoidal
* - Hill coefficient
  - $n_H = \dfrac{\sigma_N^2}{nY(1 - Y)} \le n$
  - cooperativity is excess fluctuation
* - MWC model
  - $\Xi = (1 + \alpha)^n + L(1 + c\alpha)^n$
  - two conformations make independent sites cooperate
* - linkage
  - $\dfrac{\partial\langle N_X\rangle}{\partial\ln a} = \dfrac{\partial\langle N_A\rangle}{\partial\ln x}$
  - two ligands affect each other equally
* - helix-coil transition
  - $Z_N \approx \lambda_+^N, \quad \dfrac{d\theta}{d\ln s} = \dfrac{1}{4\sqrt{\sigma}}$
  - blocks of $1/\sqrt{\sigma}$ residues switch together
* - two-state unfolding
  - $C_{\rm ex} = \dfrac{\Delta H^2 f_U(1 - f_U)}{RT^2}$
  - the whole molecule is the cooperative unit
:::

Module 4 follows cooperativity to its limit, the phase transition. The optional [Appendix C1](../appendix_c/01_quantum_stat.md) treats particles that cannot be told apart at all.

### Problems

Problems 1 to 5 come with worked solutions. Problems 6 to 8 are for class and homework, without solutions.

#### Problem 1: An inhibitor and its target

An inhibitor binds one site on a kinase with $K_d = 5$ nM at 298 K. Take the concentrations below as those of free inhibitor. (a) Find the standard free energy of binding in kJ/mol and in units of $k_BT$. (b) Find the occupancy of the site at 1, 5 and 50 nM. (c) What concentration fills 99% of the sites, and by what factor must the concentration rise to take the site from 1% to 99%? (d) A mutation in the site raises $K_d$ to 500 nM. How much binding free energy was lost?

:::{admonition} **Solution**
:class: dropdown solution

(a) $\Delta G^\circ = RT\ln(K_d/c^\circ) = 2.48\times\ln(5\times 10^{-9}) = -47.4$ kJ/mol, which is $-19.1\,k_BT$.

(b) $\theta = x/(K_d + x)$: $1/6 = 0.17$ at 1 nM, $0.50$ at 5 nM and $50/55 = 0.91$ at 50 nM.

(c) $\theta/(1 - \theta) = x/K_d = 99$, so $x = 99K_d = 495$ nM. At 1% the ratio is $1/99$, so the span from 1% to 99% is $99^2 = 9801$-fold, almost four decades. A single site is a poor switch.

(d) $\Delta\Delta G^\circ = RT\ln(500/5) = 2.48\times 4.61 = 11.4$ kJ/mol, or $4.6\,k_BT$. A factor of 100 in $K_d$ is the loss of roughly one good hydrogen bond.
:::

#### Problem 2: Two different sites, or two that repel?

A protein has two independent sites with dissociation constants $K_1$ and $K_2 = r^2K_1$. (a) Write the binding polynomial and show that half saturation is at $x = \sqrt{K_1K_2}$. (b) Show that the Hill coefficient at half saturation is $n_H = 4r/(1 + r)^2$, and evaluate it for $K_2/K_1 = 100$. (c) Find the interaction factor $\omega$ of the two-site model of this lecture that gives the same binding polynomial. Can a binding curve distinguish two unequal independent sites from two equal sites with negative cooperativity?

:::{admonition} **Solution**
:class: dropdown solution

(a) $\Xi = (1 + x/K_1)(1 + x/K_2) = 1 + x\,(1/K_1 + 1/K_2) + x^2/K_1K_2$. Half saturation is where the empty and the full molecule have equal weight, $x^2 = K_1K_2$. With $K_2 = r^2K_1$ that is $x = rK_1$.

(b) At $x = rK_1$ the occupancies are $\theta_1 = r/(1 + r)$ and $\theta_2 = 1/(1 + r)$. The variance is the sum of the two site variances,

$$
\sigma_N^2 = \theta_1(1 - \theta_1) + \theta_2(1 - \theta_2) = \frac{2r}{(1 + r)^2}
$$

and $n\,Y(1 - Y) = 2\times\tfrac14 = \tfrac12$, so $n_H = 4r/(1 + r)^2$. For $K_2/K_1 = 100$, $r = 10$ and $n_H = 40/121 = 0.33$.

(c) Comparing with $1 + 2y + \omega y^2$, $y = x/K$: the linear terms give $2/K = 1/K_1 + 1/K_2$ and the quadratic terms $\omega/K^2 = 1/K_1K_2$, so

$$
\omega = \frac{4K_1K_2}{(K_1 + K_2)^2} = \frac{4r^2}{(1 + r^2)^2}
$$

which is 0.039 for $r = 10$. The two models have the same polynomial, so they have the same binding curve at every concentration, and no titration can tell them apart. An experiment that looks at the sites one at a time can: for unequal sites the singly bound molecules all have the ligand on the tight site, and for equal sites with repulsion it is on either site with equal probability.
:::

#### Problem 3: The MWC switch

For the MWC model: (a) Derive $p(R, N)/p(T, N) = 1/(Lc^N)$ from the binding polynomial. (b) For $n = 4$, $L = 10^4$ and $c = 0.01$, express $L$ and $c$ as free energies in kJ/mol at 310 K. (c) Show that for a single site, $n = 1$, the model gives a hyperbola with $K_{\rm app} = K_R(1 + L)/(1 + Lc)$. What besides two conformations does a molecule need to be cooperative? (d) An effector multiplies $L$ by 100. How many ligands does it now take to switch the molecule, and what happens to the midpoint and to the cooperativity?

:::{admonition} **Solution**
:class: dropdown solution

(a) Expanding the two terms of $\Xi$, the states with $N$ ligands have weight $\binom{n}{N}\alpha^N$ in R and $L\binom{n}{N}(c\alpha)^N$ in T. Their ratio is $1/(Lc^N)$. The binomial factor and the concentration cancel.

(b) $RT = 2.58$ kJ/mol at 310 K. $G_T - G_R = -RT\ln L = -23.7$ kJ/mol: the empty T form is more stable by 23.7 kJ/mol. Each ligand binds more strongly to R by $RT\ln(1/c) = 11.9$ kJ/mol, so two ligands pay for the switch.

(c) For $n = 1$, $\Xi = (1 + L) + \alpha(1 + Lc)$. Dividing by $1 + L$ gives $1 + x/K_{\rm app}$ with $K_{\rm app} = K_R(1 + L)/(1 + Lc)$, a one-site polynomial and so a hyperbola. Two conformations change the affinity and nothing else. Cooperativity needs several sites that are coupled to the same conformational change, so that a ligand at one site changes the affinity of the others.

(d) Now $L = 10^6$ and the odds of R are $10^{2N - 6}$: they reach 1 only with three ligands bound, and the full molecule prefers R by only 100 to 1. Numerically, half saturation moves from $\alpha = 10$ to $\alpha = 35$, which is from 26 to 91 torr for the molecule of this lecture, and the largest Hill coefficient falls from 3.0 to 2.5. The molecule spends more of the titration in the T form, where its sites fill independently, so fewer of them switch together.
:::

#### Problem 4: A Hill coefficient from counted molecules

Native mass spectrometry of a protein with three binding sites, at one ligand concentration, finds fractions 0.40, 0.10, 0.10 and 0.40 of the molecules with 0, 1, 2 and 3 ligands. (a) Find the mean number bound and the saturation $Y$. (b) Find the variance of the number bound and the Hill coefficient at this concentration. (c) What distribution and variance would three independent identical sites have at the same saturation? (d) What is the largest variance that any three-site molecule could have at this saturation?

:::{admonition} **Solution**
:class: dropdown solution

(a) $\langle N\rangle = 0.10 + 2\times 0.10 + 3\times 0.40 = 1.5$, so $Y = 0.5$.

(b) $\langle N^2\rangle = 0.10 + 4\times 0.10 + 9\times 0.40 = 4.10$, so $\sigma_N^2 = 4.10 - 2.25 = 1.85$. Then

$$
n_H = \frac{\sigma_N^2}{n\,Y(1 - Y)} = \frac{1.85}{3\times 0.25} = 2.5
$$

No titration was needed: one snapshot of the population gives the slope of the binding curve at that concentration.

(c) A binomial distribution with $n = 3$ and $Y = 0.5$: fractions $1/8$, $3/8$, $3/8$, $1/8$, with variance $3\times 0.25 = 0.75$ and $n_H = 1$.

(d) Half of the molecules empty and half full: $\sigma_N^2 = n^2\,Y(1 - Y) = 2.25$ and $n_H = 3$. The measured population, with 20% of the molecules partly filled, falls short of that limit.
:::

#### Problem 5: Is it two-state?

A calorimeter records the unfolding of a protein. The heat capacity peak is centered at 330 K, its area is 400 kJ/mol, and its height is 22 kJ/(mol K). (a) Find the van 't Hoff enthalpy from the height of the peak. (b) Compare it with the calorimetric enthalpy. Is the protein a two-state folder? (c) What peak height and width would a two-state protein with the same area have?

:::{admonition} **Solution**
:class: dropdown solution

(a) $\Delta H_{\rm vH} = \sqrt{4RT_m^2\,C_{\rm ex}^{\max}} = \sqrt{3622\times 22} = 282$ kJ/mol.

(b) The calorimetric enthalpy is the area, 400 kJ/mol, and $\Delta H_{\rm vH}/\Delta H_{\rm cal} = 0.71$. The unit that switches is smaller than the whole molecule, so the protein does not unfold in one step. It could have two domains that melt separately, or a populated intermediate.

(c) For a two-state molecule the height is $\Delta H^2/4RT_m^2 = 400^2/3622 = 44$ kJ/(mol K), twice the measured value, and the width is $4RT_m^2/\Delta H = 3622/400 = 9$ K. The measured peak has the same area spread over a wider range of temperature. This is the calorimetric form of $n_H < n$.
:::

#### Problem 6: Three sites on a ring

Three identical sites sit at the corners of a triangle, and each pair of occupied neighbors contributes a factor $\omega$. (a) Show that $\Xi = 1 + 3y + 3\omega y^2 + \omega^3y^3$ with $y = x/K$. (b) Write a program that enumerates the $2^3$ occupation states, samples 50 000 molecules from their probabilities at a series of concentrations, and plots the mean and the variance of the number bound. Verify the output against the exact results of this lecture: the mean must equal $\partial\ln\Xi/\partial\ln x$, the variance must equal the slope of the mean against $\ln x$, and $\omega = 1$ must give a Hill coefficient of exactly 1. (c) For $\omega = 10$ find the largest Hill coefficient and compare it with the limit 3. How large must $\omega$ be to reach 2.9?

#### Problem 7: The length of a helix

(a) Show that the mean number of helical stretches is $\langle n_{\rm seg}\rangle = \partial\ln Z_N/\partial\ln\sigma$, and that for a long chain at $s = 1$ the average length of a helical stretch is $1 + 1/\sqrt{\sigma}$. (b) Write a program that generates random configurations of a chain of $N = 2000$ residues with the correct Zimm-Bragg probabilities, by growing the chain one residue at a time with conditional probabilities obtained from the transfer matrix. Verify it against this lecture: the helix fraction against $s$ must follow $\partial\ln\lambda_+/\partial\ln s$, and the mean helix length at $s = 1$ must be $1 + 1/\sqrt{\sigma}$ for $\sigma = 10^{-2}$ and $10^{-3}$. (c) Plot the distribution of helix lengths at $s = 1$. What simple distribution is it, and why?

#### Problem 8: Project: a three-state protein in the calorimeter

A protein unfolds through an intermediate, F ⇌ I ⇌ U, with $\Delta H = 150$ kJ/mol for each step and midpoints at 325 K and 335 K.

1. Starting from $\langle H\rangle = f_U\Delta H$, derive $C_{\rm ex} = \Delta H^2 f_U(1 - f_U)/RT^2$ for a two-state molecule and show that the area under the peak is $\Delta H$.
2. Write the partition function of the three-state protein relative to F and compute its heat capacity curve from the variance of the enthalpy.
3. Extract the calorimetric enthalpy from the area and the van 't Hoff enthalpy from the peak height. Verify the program first on a two-state molecule, where the two must agree.
4. Explain the ratio that you find in terms of the size of the cooperative unit, and state the analogy with $n_H \le n$.
5. Move the two midpoints together and apart. For what separation does the peak split in two, and what happens to the ratio of the two enthalpies as the steps merge?

### References

- J. Monod, J. Wyman and J.-P. Changeux, *On the nature of allosteric transitions: a plausible model*, J. Mol. Biol. **12**, 88 (1965).
- B. H. Zimm and J. K. Bragg, *Theory of the phase transition between helix and random coil in polypeptide chains*, J. Chem. Phys. **31**, 526 (1959).
- A. V. Hill, *The possible effects of the aggregation of the molecules of haemoglobin on its dissociation curves*, J. Physiol. **40**, iv (1910).
- D. E. Koshland, G. Némethy and D. Filmer, *Comparison of experimental binding data and theoretical models in proteins containing subunits*, Biochemistry **5**, 365 (1966).
- J. Wyman and S. J. Gill, *Binding and Linkage: Functional Chemistry of Biological Macromolecules* (University Science Books, 1990).
- K. A. Dill and S. Bromberg, *Molecular Driving Forces*, 2nd edition (Garland Science, 2010), the chapters on binding polynomials and on cooperativity.
- R. Phillips, J. Kondev, J. Theriot and H. Garcia, *Physical Biology of the Cell*, 2nd edition (Garland Science, 2012), the chapter on two-state systems and allostery.
