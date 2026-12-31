---
kernelspec:
  name: python3
  display_name: Python 3
---

# The Ising Model and Phase Transitions

[Slides for this lecture](https://dpotoyan.github.io/Statmech4ChemBio/slides/4_ising/00_phase_transitions.html)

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

- A **phase transition** is a singular change of a macroscopic property. In a **first-order** transition the order parameter jumps. In a **continuous** transition it grows from zero, and the response functions diverge.
- The **Ising model** puts a spin $s_i = \pm 1$ on every lattice site, with a coupling $J$ between neighbors and a field $h$. The same model describes magnets, lattice gases, alloys and cooperative biomolecules.
- The magnetization, the susceptibility $\chi_T$ and the heat capacity are derivatives of the free energy. Each response function is also a **fluctuation**, and $\chi_T$ is the sum of the spin **correlations**.
- The **chain** is solved exactly. Its correlation length $\xi = -1/\ln\tanh(J/k_BT)$ is finite at every $T > 0$: one dimension has no phase transition.
- The **Peierls argument** explains why. A domain wall in a chain costs a fixed energy and gains entropy $k_B\ln N$. In two dimensions the energy of a wall grows with its length, and order survives.
- **Onsager's solution** of the square lattice gives $k_BT_c = 2.269\,J$. Near $T_c$ all quantities follow power laws with **critical exponents** that are the same for magnets and fluids.

:::

### Order from short-range forces

Iron is a magnet at room temperature and loses its magnetization at 1043 K, the Curie temperature. Water boils at one temperature and not over a range. In both cases the molecules interact only with their near neighbors, yet $10^{23}$ of them change their state together. The simplest model that shows such behavior is a lattice of spins that point up or down and prefer to agree with their neighbors.

```{code-cell} python
:tags: [hide-input]
# fig: pt_snapshots
from matplotlib.colors import ListedColormap

def metropolis_sweeps(s, T, n, rng):
    """n sweeps of single-spin Metropolis moves, one sublattice at a time (J = k_B = 1, h = 0, periodic)."""
    L = s.shape[0]
    ii, jj = np.indices((L, L))
    for _ in range(n):
        for parity in (0, 1):
            nn = np.roll(s, 1, 0) + np.roll(s, -1, 0) + np.roll(s, 1, 1) + np.roll(s, -1, 1)
            flip = ((ii + jj) % 2 == parity) & (rng.random((L, L)) < np.exp(-2 * s * nn / T))
            s[flip] *= -1
    return s

rng = np.random.default_rng(3)
L = 128
runs = [(1.8, "up", 300), (2.27, "random", 4000), (3.5, "random", 300)]
fig, axes = plt.subplots(1, 3, figsize=(10, 3.6), gridspec_kw={"wspace": 0.08})
for ax, (T, start, n) in zip(axes, runs):
    s = np.ones((L, L), dtype=int) if start == "up" else rng.choice([-1, 1], size=(L, L))
    s = metropolis_sweeps(s, T, n, rng)
    ax.imshow(s, cmap=ListedColormap(["#e4eef1", TEAL]), interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_xlabel(f"$k_BT = {T}\\,J$")
plt.show()
```

Fig. Three samples of the Ising model on a $128\times 128$ square lattice, drawn from the Boltzmann distribution by the Metropolis algorithm of [Lecture 4.3](02_MCMC.md). Teal: spin up. Pale: spin down. The transition is at $k_BT_c = 2.269\,J$.

- **Below $T_c$ one orientation wins.** Almost all spins point up, with small islands of the minority.
- **Above $T_c$ the two are balanced.** The patches of agreement are a few spins wide.
- **At $T_c$ there are patches of every size**, from single spins to the whole lattice.

The questions of this lecture:

- **What is a phase transition**, and what distinguishes the two kinds?
- **Can the model be solved?** In one dimension, completely. In two, with great effort.
- **Why does the dimension matter?** A chain never orders. A plane does.
- **What happens close to $T_c$**, where the patches grow without limit?

### Phases and phase transitions

A **phase** is a macroscopic state of matter with uniform properties, such as the density of a liquid or the magnetization of a magnet. A **phase diagram** shows which phase is stable for each value of the control variables. Two phases are told apart by an **order parameter**: the magnetization per spin $m$ for a magnet, the difference in density between liquid and gas for a fluid.

```{code-cell} python
:tags: [hide-input]
# fig: pt_phase_diagrams
fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.7), gridspec_kw={"wspace": 0.3})

ax.plot([0, 1], [0, 0], color=CARDINAL, lw=4, solid_capstyle="butt")
ax.plot(1, 0, "o", color=CARDINAL, ms=9, zorder=5)
ax.text(1.05, -0.2, "critical point", fontsize=12.5)
ax.text(0.62, 0.3, "up, $m > 0$", ha="center", fontsize=13); ax.text(0.62, -0.42, "down, $m < 0$", ha="center", fontsize=13)
ax.annotate("", xy=(0.15, -0.8), xytext=(0.15, 0.8), arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=2.2))
ax.text(0.2, 0.62, "1", color=ORANGE, fontsize=14, fontweight="bold")
ax.annotate("", xy=(1.06, 0), xytext=(2.15, 0), arrowprops=dict(arrowstyle="-|>", color=PURPLE, lw=2.2))
ax.text(1.95, 0.08, "2", color=PURPLE, fontsize=14, fontweight="bold")
th = np.linspace(0.75 * np.pi, -0.75 * np.pi, 80)
ax.plot(1 + 0.8 * np.cos(th), 0.78 * np.sin(th), color=TEAL, lw=2.2)
ax.annotate("", xy=(1 + 0.8 * np.cos(th[-1]), 0.78 * np.sin(th[-1])), xytext=(1 + 0.8 * np.cos(th[-4]), 0.78 * np.sin(th[-4])),
            arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=2.2))
ax.text(1.62, 0.66, "3", color=TEAL, fontsize=14, fontweight="bold")
ax.set_xlim(0, 2.2); ax.set_ylim(-1.05, 1.05); ax.set_xlabel("temperature, $T/T_c$"); ax.set_ylabel("field, $h$"); ax.set_yticks([0])

x = np.linspace(0.55, 1, 100)
bx.plot(x, np.exp(5.3 * (1 - 1 / x)), color=CARDINAL, lw=4, solid_capstyle="butt")
bx.plot(1, 1, "o", color=CARDINAL, ms=9); bx.text(1.03, 1.06, "critical point", fontsize=12.5)
bx.text(0.68, 0.75, "liquid", ha="center", fontsize=13); bx.text(1.1, 0.25, "gas", ha="center", fontsize=13)
bx.set_xlim(0.5, 1.5); bx.set_ylim(0, 1.6); bx.set_xlabel("temperature, $T/T_c$"); bx.set_ylabel("pressure, $p/p_c$")
plt.show()
```

Fig. Phase diagrams of a magnet (left) and of a fluid (right). Red line: the two phases coexist. Red dot: the critical point, where the line ends. The arrows are three ways of changing the state of the magnet.

- **Path 1 crosses the line.** The magnetization jumps from $+m_0$ to $-m_0$. This is a **first-order transition**: the order parameter is discontinuous, and the two phases coexist on the line. Boiling at 1 atm is the same event in the fluid, and the latent heat is the jump in entropy.
- **Path 2 goes through the critical point.** The magnetization grows from zero without a jump. This is a **continuous transition**. No heat is released, but the susceptibility and the heat capacity diverge.
- **Path 3 goes around.** The magnet is turned from up to down, or the liquid into gas, with no transition at all. Above the critical point there is one phase.

The left diagram is drawn for a magnet and the right for a fluid, and they are the same picture. The reason is the subject of the last section.

### The Ising model

Wilhelm Lenz proposed the model in 1920 and gave it to his student Ernst Ising, who solved the chain in 1924.

:::{important} **The Ising model**

$$
H = -J\sum_{\langle ij\rangle}s_is_j - h\sum_i s_i, \qquad Z = \sum_{\{s\}}e^{-\beta H}
$$

- $s_i = \pm 1$: the spin on site $i$. A microstate is one choice of all $N$ spins, and there are $2^N$ of them.
- $\langle ij\rangle$: every pair of nearest neighbors, counted once. A site has $q$ neighbors: 2 on a chain, 4 on the square lattice, 6 on the cubic lattice.
- $J > 0$: the coupling. Two parallel neighbors have energy $-J$, two antiparallel ones $+J$.
- $h$: the field, in units of energy. It favors spin up.
- $K = J/k_BT$: the only combination of $J$ and $T$ that enters $Z$ when $h = 0$.
:::

The energy favors alignment and the entropy favors disorder. At $h = 0$ the model has a symmetry: flipping every spin leaves the energy unchanged. A state with $m \neq 0$ does not have this symmetry, so the ordered phase has **broken** it.

A spin is a variable with two values, so the model applies wherever a unit has two states and neighbors influence each other.

:::{list-table} What the two states and the coupling stand for.
:header-rows: 1
:widths: 24 38 38

* - system
  - $s_i = +1$ and $s_i = -1$
  - $J$ and $h$
* - uniaxial magnet
  - moment up, moment down
  - exchange coupling, magnetic field
* - lattice gas, adsorbed layer
  - site occupied, site empty
  - attraction between neighbors, chemical potential
* - binary alloy or mixture
  - atom A, atom B
  - cost of an unlike contact, difference of chemical potentials
* - helix-coil transition
  - residue helical, residue coil
  - cooperativity, stability of the helix
* - network of neurons
  - neuron firing, neuron resting
  - synaptic weight, threshold
:::

The lattice gas was the open surface of [Lecture 3.4](../3_ensembles/npt.md), where switching on an attraction between neighbors made the molecules cluster. The helix-coil model of [Lecture 3.5](../3_ensembles/binding.md) is an Ising chain. The network of neurons returns in [Theoretical Biophysics 2.2](https://dpotoyan.github.io/TheoBiophys/hopfield/).

:::{note} **Example: the lattice gas is an Ising model**

A lattice gas has occupation numbers $n_i = 0, 1$, an energy $-\varepsilon$ for every pair of occupied neighbors and a chemical potential $\mu$, so that its grand canonical weight is $e^{-\beta(E - \mu N)}$ with $E - \mu N = -\varepsilon\sum_{\langle ij\rangle}n_in_j - \mu\sum_i n_i$. Find the $J$ and $h$ of the equivalent Ising model.

**Solution.** Write $n_i = (1 + s_i)/2$. A pair gives $n_in_j = \tfrac14(1 + s_i + s_j + s_is_j)$. Each site belongs to $q$ pairs, and each pair is counted once, so

$$
E - \mu N = -\frac{\varepsilon}{4}\sum_{\langle ij\rangle}s_is_j - \Big(\frac{\mu}{2} + \frac{q\varepsilon}{4}\Big)\sum_i s_i + \text{const}
$$

Therefore $J = \varepsilon/4$ and $h = \mu/2 + q\varepsilon/4$. Zero field is $\mu = -q\varepsilon/2$, the chemical potential at which the dense and the dilute phase coexist. On the square lattice the gas condenses below $k_BT_c = 2.269\,J = 0.567\,\varepsilon$.
:::

The lattice below runs the Metropolis algorithm in the browser. Start at $k_BT = 2.27\,J$ and move the temperature slowly in both directions.

```{anywidget} ../widgets/ising_metropolis.mjs
{"L": 64, "T": 2.27}
```

- **Cool below 2.27.** One color takes over, and the magnetization settles on the dashed exact curve.
- **Heat above 2.27.** The domains break up, and the magnetization fluctuates around zero.
- **Below $T_c$, apply a small field against the magnetization.** The lattice stays in the wrong phase for a while and then reverses all at once: path 1 of the phase diagram.

### Free energy, magnetization and response

The field is part of $H$, so $Z$ depends on $T$ and $h$, and $F(T, h) = -k_BT\ln Z$ has the differential $dF = -S\,dT - M\,dh$, where $M = \sum_i s_i$ is the total magnetization. This is the Legendre transform ([Appendix A5](../appendix_a/a5_legendre.md)) that makes the field the control variable. Derivatives with respect to $h$ give the magnetization and its fluctuations, as derivatives with respect to $\beta$ gave the energy and its fluctuations in Lecture 3.1.

:::{important} **Magnetization, susceptibility and heat capacity**

$$
m = \frac{\langle M\rangle}{N} = -\left(\frac{\partial f}{\partial h}\right)_T, \qquad
\chi_T = \left(\frac{\partial m}{\partial h}\right)_T = \frac{\langle M^2\rangle - \langle M\rangle^2}{Nk_BT}
$$

$$
C = \left(\frac{\partial\langle E\rangle}{\partial T}\right)_h = \frac{\langle E^2\rangle - \langle E\rangle^2}{k_BT^2}
$$

- $f = F/N = -(k_BT/N)\ln Z$: the free energy per spin.
- $\chi_T$: the **susceptibility**, the response of the magnetization to the field. It is the variance of $M$.
- $C$: the heat capacity, the variance of the energy.
- **A response is a fluctuation.** A system that responds strongly to a small field is one whose magnetization fluctuates strongly without it.
:::

The variance of $M$ can be written with the spins themselves. The **correlation function** of two spins a distance $r$ apart is

$$
G(r) = \langle s_0s_r\rangle - \langle s_0\rangle\langle s_r\rangle
$$

It measures how much knowing one spin tells about the other. Far from a transition it decays as $e^{-r/\xi}$, which defines the **correlation length** $\xi$: the size of the patches in the opening figure.

:::{tip} **Going further: the susceptibility is the sum of the correlations**
:class: dropdown

**Write the variance as a double sum.** With $M = \sum_i s_i$,

$$
\langle M^2\rangle - \langle M\rangle^2 = \sum_{i,j}\big(\langle s_is_j\rangle - \langle s_i\rangle\langle s_j\rangle\big)
$$

**Use translation invariance.** On a lattice with periodic boundaries the term depends only on the separation of $i$ and $j$, so the sum over $i$ gives a factor $N$:

$$
\langle M^2\rangle - \langle M\rangle^2 = N\sum_{\mathbf r}G(\mathbf r)
$$

**Divide by $Nk_BT$.**

$$
\chi_T = \frac{1}{k_BT}\sum_{\mathbf r}G(\mathbf r)
$$

The sum runs over all separations, zero included. For independent spins only $G(0) = 1$ is left, and $\chi_T = 1/k_BT$, the Curie law. When $G$ decays over a length $\xi$, about $\xi^d$ spins contribute in $d$ dimensions. The susceptibility can diverge only if the correlation length does. The same relation holds for a fluid: the compressibility is the integral of the density correlations ([Lecture 5.2](../5_fluids/02_liquids.md)).
:::

### The chain, solved exactly

Take $N$ spins in a row with free ends and no field, $H = -J\sum_{i=1}^{N-1}s_is_{i+1}$. The energy depends only on whether each pair of neighbors agrees. Describe a configuration by the first spin and by the $N - 1$ **bond variables** $\tau_i = s_is_{i+1} = \pm 1$. Every bond is then an independent two-level system: $\tau_i = +1$ with energy $-J$, or $\tau_i = -1$, a **domain wall**, with energy $+J$.

:::{important} **The Ising chain in zero field**

$$
Z = 2\,(2\cosh K)^{N-1}, \qquad \langle s_is_{i+r}\rangle = \tanh^rK = e^{-r/\xi}
$$

$$
\xi = -\frac{1}{\ln\tanh K} \approx \tfrac12 e^{2J/k_BT} \quad (k_BT \ll J)
$$

- $K = J/k_BT$. The factor 2 counts the two values of the first spin.
- $\tanh K = \langle\tau\rangle$: the average of one bond variable.
- $\xi$: the correlation length, in lattice spacings. It is finite at every $T > 0$ and diverges only as $T \to 0$.
:::

:::{tip} **Going further: the chain by bond variables**
:class: dropdown

**Change variables.** The map from $(s_1, s_2, \dots, s_N)$ to $(s_1, \tau_1, \dots, \tau_{N-1})$ is one to one, since $s_{i+1} = s_i\tau_i$. The energy is $H = -J\sum_i\tau_i$.

**Sum each bond separately.**

$$
Z = \sum_{s_1 = \pm 1}\ \prod_{i=1}^{N-1}\ \sum_{\tau_i = \pm 1}e^{K\tau_i} = 2\,(e^{K} + e^{-K})^{N-1} = 2\,(2\cosh K)^{N-1}
$$

**Average one bond.**

$$
\langle\tau\rangle = \frac{e^{K} - e^{-K}}{e^{K} + e^{-K}} = \tanh K
$$

**Write the correlation as a product of bonds.** Since $s_j^2 = 1$,

$$
s_is_{i+r} = (s_is_{i+1})(s_{i+1}s_{i+2})\cdots(s_{i+r-1}s_{i+r}) = \tau_i\tau_{i+1}\cdots\tau_{i+r-1}
$$

The bonds are independent, so the average of the product is the product of the averages: $\langle s_is_{i+r}\rangle = \tanh^rK$. Since $\langle s_i\rangle = 0$, this is $G(r)$.

**Energy and heat capacity.** From $\ln Z$, the energy per bond is $-J\tanh K$ and the heat capacity per bond is $k_BK^2/\cosh^2K$. This is the two-level heat capacity of Lecture 3.2 with a level spacing of $2J$.
:::

```{code-cell} python
:tags: [hide-input]
# fig: pt_chain
rng = np.random.default_rng(11)
temps = [2.0, 1.0, 0.5]
fig = plt.figure(figsize=(10, 3.4))
gs = fig.add_gridspec(3, 2, width_ratios=[1.45, 1], wspace=0.3, hspace=0.9)
for row, T in enumerate(temps):
    wall = rng.random(299) < 1 / (1 + np.exp(2 / T))          # each bond is broken with probability 1/(1 + e^{2K})
    s = np.concatenate([[1], np.cumprod(np.where(wall, -1, 1))])
    ax = fig.add_subplot(gs[row, 0])
    ax.imshow(s[None, :], cmap=ListedColormap(["#e4eef1", TEAL]), aspect="auto", vmin=-1, vmax=1, interpolation="nearest")
    ax.set_yticks([]); ax.set_xticks([] if row < 2 else [0, 100, 200, 300])
    ax.set_title(f"$k_BT = {T}\\,J$", fontsize=12.5, loc="left", pad=3)
ax.set_xlabel("site")

bx = fig.add_subplot(gs[:, 1])
T = np.linspace(0.3, 3, 200)
bx.semilogy(T, -1 / np.log(np.tanh(1 / T)), color=TEAL)
bx.semilogy(T, 0.5 * np.exp(2 / T), color=GRAY, lw=1.4, ls="--")
bx.text(0.78, 60, r"$\frac{1}{2}e^{2J/k_BT}$", fontsize=13)
bx.set_xlabel("temperature, $k_BT/J$"); bx.set_ylabel(r"correlation length, $\xi$"); bx.set_ylim(0.3, 500)
plt.show()
```

Fig. Left: one sample of a chain of 300 spins at three temperatures, drawn exactly by breaking each bond with its Boltzmann probability. Right: the correlation length of the chain (teal) and its low-temperature form (dashed gray).

- **The chain is a row of domains.** Inside a domain the spins agree. Walls sit at random positions.
- **Cooling makes the domains longer, never infinite.** A wall costs $2J$, so its probability is $1/(1 + e^{2K})$, small but not zero.
- **The correlation length grows exponentially in $1/T$.** There is no temperature above zero at which it diverges.

:::{note} **Example: how long are the domains?**

A chain has $J = 2\,k_BT$. Find the fraction of broken bonds, the mean length of a domain and the correlation length.

**Solution.** A bond is broken with probability $1/(1 + e^{2K}) = 1/(1 + e^{4}) = 0.018$. The mean length of a domain is the inverse, 56 spins. The correlation length is $\xi = -1/\ln\tanh 2 = 27$ spins, half the mean domain length: two spins agree on average if fewer than about half a domain lies between them. At $J = 5\,k_BT$ the domains are 22,000 spins long, and still finite.
:::

**A field.** With $h \neq 0$ the bonds are no longer independent, and the sum is done with a matrix. Close the chain into a ring. The Boltzmann weight is then a product of $N$ identical factors, one for each pair of neighbors, and each factor is an element of a $2\times 2$ **transfer matrix**. The sum over all spins becomes the trace of a matrix product. It is the method that solved the helix-coil model in Lecture 3.5.

:::{important} **Transfer matrix of the Ising chain**

$$
Z = \mathrm{Tr}\,\mathbf T^N = \lambda_+^N + \lambda_-^N, \qquad
\mathbf T = \begin{pmatrix}e^{K + \beta h} & e^{-K}\\ e^{-K} & e^{K - \beta h}\end{pmatrix}
$$

$$
\lambda_\pm = e^{K}\cosh\beta h \pm \sqrt{e^{2K}\sinh^2\beta h + e^{-2K}}
$$

- $\mathbf T_{ss'} = \exp[Kss' + \beta h(s + s')/2]$: the weight of one pair of neighbors.
- For large $N$ only the larger eigenvalue counts: $f = -k_BT\ln\lambda_+$.
- $m = \sinh\beta h\big/\sqrt{\sinh^2\beta h + e^{-4K}}$: the magnetization. It vanishes at $h = 0$ for every $T > 0$.
- $\lambda_-/\lambda_+ = \tanh K$ at $h = 0$: the ratio of the eigenvalues gives the correlation length again.
:::

:::{tip} **Going further: the transfer matrix, step by step**
:class: dropdown

**Split the field between the two ends of each bond.** On a ring, with $s_{N+1} = s_1$,

$$
e^{-\beta H} = \prod_{i=1}^{N}\exp\Big[Ks_is_{i+1} + \frac{\beta h}{2}(s_i + s_{i+1})\Big] = \prod_{i=1}^{N}\mathbf T_{s_is_{i+1}}
$$

**Sum over the spins one at a time.** The sum over $s_2$ of $\mathbf T_{s_1s_2}\mathbf T_{s_2s_3}$ is a matrix product, $(\mathbf T^2)_{s_1s_3}$. Repeating around the ring,

$$
Z = \sum_{s_1}(\mathbf T^N)_{s_1s_1} = \mathrm{Tr}\,\mathbf T^N = \lambda_+^N + \lambda_-^N
$$

**Find the eigenvalues.** The trace of $\mathbf T$ is $2e^K\cosh\beta h$ and its determinant is $e^{2K} - e^{-2K}$, so

$$
\lambda^2 - 2e^{K}\cosh\beta h\,\lambda + 2\sinh 2K = 0
$$

whose roots are the $\lambda_\pm$ of the box.

**Take the limit.** $\ln Z = N\ln\lambda_+ + \ln[1 + (\lambda_-/\lambda_+)^N]$, and the second term vanishes for large $N$ because $\lambda_- < \lambda_+$.

**Differentiate.** $m = -\partial f/\partial h = \partial\ln\lambda_+/\partial(\beta h)$ gives the magnetization of the box. Its slope at $h = 0$ is

$$
\chi_T = \frac{e^{2K}}{k_BT}
$$

the Curie law $1/k_BT$ of free spins multiplied by $e^{2K}$. The same result follows from the sum of the correlations, $1 + 2\sum_{r\geq 1}\tanh^rK = e^{2K}$.

**Why no transition.** The elements of $\mathbf T$ are positive and analytic in $T$ and $h$, so its largest eigenvalue is analytic too (Perron and Frobenius). A free energy without a singularity has no phase transition. A singularity needs a matrix of infinite size, which is what a second dimension provides.
:::

```{code-cell} python
:tags: [hide-input]
def transfer_matrix(T, J=1.0, h=0.0):
    """2x2 transfer matrix of the Ising chain, rows and columns ordered as s = +1, -1."""
    b = 1.0 / T
    return np.array([[np.exp(b * (J + h)), np.exp(-b * J)],
                     [np.exp(-b * J),      np.exp(b * (J - h))]])

T, J, h = 1.5, 1.0, 0.3
lam_minus, lam_plus = np.linalg.eigvalsh(transfer_matrix(T, J, h))
b = 1 / T
root = np.sqrt(np.exp(2 * b * J) * np.sinh(b * h)**2 + np.exp(-2 * b * J))
print(f"numerical eigenvalues:  {lam_plus:.6f}, {lam_minus:.6f}")
print(f"closed form:            {np.exp(b*J)*np.cosh(b*h) + root:.6f}, {np.exp(b*J)*np.cosh(b*h) - root:.6f}")
print(f"free energy per spin:   {-T * np.log(lam_plus):.6f}")
```

```{code-cell} python
:tags: [hide-input]
# fig: pt_ising_1d
fig, (ax, bx, cx) = plt.subplots(1, 3, figsize=(11, 3.4), gridspec_kw={"wspace": 0.42})
hh = np.linspace(-1, 1, 400)
for T, c in zip([2.0, 1.0, 0.5], [TEAL, ORANGE, CARDINAL]):
    K = 1 / T
    ax.plot(hh, np.sinh(hh / T) / np.sqrt(np.sinh(hh / T)**2 + np.exp(-4 * K)), color=c, label=f"{T}")
ax.legend(title="$k_BT/J$", loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, columnspacing=1.0, handlelength=1.2, title_fontsize=12)
ax.axhline(0, color=GRAY, lw=0.8); ax.axvline(0, color=GRAY, lw=0.8)
ax.set_xlabel("field, $h/J$"); ax.set_ylabel("magnetization, $m$")

T = np.linspace(0.05, 4, 400); K = 1 / T
bx.plot(T, K**2 / np.cosh(K)**2, color=TEAL)
bx.set_xlabel("temperature, $k_BT/J$"); bx.set_ylabel("heat capacity, $C/Nk_B$"); bx.set_ylim(0, 0.5)
cx.semilogy(T[T > 0.3], (K * np.exp(2 * K))[T > 0.3], color=TEAL)
cx.semilogy(T[T > 0.3], K[T > 0.3], color=GRAY, lw=1.4, ls="--"); cx.text(0.4, 0.2, "free spins", fontsize=12.5); cx.set_ylim(0.13, 4000)
cx.set_xlabel("temperature, $k_BT/J$"); cx.set_ylabel(r"susceptibility, $J\chi_T$")
plt.show()
```

Fig. The Ising chain, exactly. Left: magnetization against field at three temperatures. Middle: heat capacity at $h = 0$. Right: susceptibility at $h = 0$ (teal) and the Curie law of free spins (dashed gray).

- **The magnetization curve steepens on cooling but passes through zero.** There is no spontaneous magnetization and no jump at any $T > 0$.
- **The heat capacity has a smooth maximum** of $0.44\,k_B$ per spin at $k_BT = 0.83\,J$, where the walls are being frozen out. It is not a divergence.
- **The susceptibility grows as $e^{2J/k_BT}$**, in step with the domain size. It diverges only at $T = 0$, which is the critical point of the chain.

### Why a chain cannot order and a plane can

Rudolf Peierls gave the reason in 1936. Start from the ordered state and ask whether a domain of flipped spins lowers the free energy. A domain costs energy at its boundary and gains entropy from the number of places where the boundary can be.

**A chain.** Flip all spins to the right of some bond. One bond is broken, at a cost of $2J$. The wall can sit on any of $N - 1$ bonds, an entropy of $k_B\ln N$. For a long chain the entropy wins at any temperature above zero, however low, so walls appear and the order is lost.

**A plane.** A domain of flipped spins is bounded by a closed wall of length $L$ bonds, which costs $2JL$. The wall is a path on the lattice that can continue in about three directions at every step, so there are about $3^L$ walls of length $L$, an entropy of $k_BL\ln 3$. Energy and entropy now grow in the same way, and the temperature decides.

:::{important} **Peierls argument: the free energy of a domain wall**

$$
\Delta F_{\rm chain} = 2J - k_BT\ln N, \qquad \Delta F_{\rm plane} = L\,(2J - k_BT\ln 3)
$$

- **Chain:** $\Delta F < 0$ for large $N$ at every $T > 0$. No order.
- **Plane:** $\Delta F > 0$ for all wall lengths when $k_BT < 2J/\ln 3 = 1.82\,J$. Large domains of the wrong sign are suppressed and the order is stable.
- The estimate is below the exact $2.269\,J$, and it has the right form: $k_BT_c$ is a number of order one times $J$.
:::

The difference is one of geometry. The boundary of a domain in one dimension is two points, whatever the size of the domain. In two dimensions it is a line whose length grows with the domain. For the same reason a chain with couplings to a few further neighbors still has no transition, and the three-dimensional model orders more easily than the plane.

:::{tip} **Going further: the density of walls in a chain**
:class: dropdown

The argument for one wall extends to any number of them, and gives the exact answer.

**Count the configurations with $n$ walls.** The walls occupy $n$ of the $N$ bonds of a long chain, so there are $\binom{N}{n}$ arrangements. Each wall costs $2J$.

**Write the free energy as a function of the wall density $x = n/N$,** with Stirling's formula ([Appendix A1](../appendix_a/a1_gaussian.md)) for the binomial coefficient:

$$
\frac{F(x)}{N} = 2Jx + k_BT\,[x\ln x + (1 - x)\ln(1 - x)]
$$

**Minimize.**

$$
2J + k_BT\ln\frac{x}{1 - x} = 0 \qquad\Longrightarrow\qquad x = \frac{1}{1 + e^{2J/k_BT}}
$$

This is the probability of a broken bond found above. The entropy term has an infinite slope at $x = 0$, so the minimum is never at $x = 0$: at any temperature above zero some walls are present, and the mean distance between them, $1/x = 1 + e^{2K}$, is finite. $F(x)$ is the free energy of a macrostate in the sense of Lecture 3.2, and the walls are an ideal lattice gas with chemical potential $-2J$.
:::

### Two dimensions: Onsager's solution

In 1941 Kramers and Wannier located the transition of the square lattice by a symmetry argument, and in 1944 Lars Onsager found the free energy exactly, with a transfer matrix that grows with the width of the lattice. The magnetization followed in 1952, from Yang.

:::{important} **The square-lattice Ising model, exactly**

$$
\sinh\frac{2J}{k_BT_c} = 1 \qquad\Longrightarrow\qquad k_BT_c = \frac{2J}{\ln(1 + \sqrt2)} = 2.269\,J
$$

$$
m = \big[1 - \sinh^{-4}(2K)\big]^{1/8} \quad (T < T_c)
$$

$$
\frac{C}{Nk_B} \approx -0.495\,\ln\Big|1 - \frac{T}{T_c}\Big|
$$

- Zero field, nearest-neighbor coupling $J$, infinite lattice.
- $m$: the spontaneous magnetization. It vanishes at $T_c$ as $(T_c - T)^{1/8}$, far more steeply than a square root.
- $C$: the heat capacity near $T_c$. It diverges logarithmically, on both sides.
- No exact solution is known in a field, or in three dimensions.
:::

```{code-cell} python
:tags: [hide-input]
from scipy.special import ellipk

Tc = 2 / np.log(1 + np.sqrt(2))

def onsager_energy(T):
    """Exact energy per spin of the infinite square lattice (J = k_B = 1, h = 0)."""
    K = 1 / T
    k = 2 * np.sinh(2 * K) / np.cosh(2 * K)**2
    return -(1 + 2 / np.pi * (2 * np.tanh(2 * K)**2 - 1) * ellipk(k**2)) / np.tanh(2 * K)

def onsager_m(T):
    return np.where(T < Tc, np.abs(1 - np.sinh(2 / np.minimum(T, Tc))**-4)**0.125, 0.0)

def enumerate_ising_2d(L):
    """Energy and magnetization of every one of the 2^(L*L) states of an L x L lattice with periodic boundaries."""
    N = L * L
    bits = (np.arange(2**N)[:, None] >> np.arange(N)) & 1      # each row: one microstate as N bits
    s = (1 - 2 * bits).reshape(-1, L, L)
    energies = -(s * np.roll(s, -1, axis=1) + s * np.roll(s, -1, axis=2)).sum(axis=(1, 2))   # every bond once
    return energies, s.sum(axis=(1, 2))

def thermo_exact(energies, mags, T, N):
    """Exact averages per spin at temperature T from the full list of microstates."""
    w = np.exp(-(energies - energies.min()) / T)
    p = w / w.sum()
    E, E2 = p @ energies, p @ energies**2
    return E / N, (E2 - E**2) / (N * T**2), p @ np.abs(mags) / N

energies, mags = enumerate_ising_2d(4)
print(f"{len(energies)} microstates of the 4 x 4 lattice, energies from {energies.min()} to {energies.max()}")
print(f"infinite lattice, energy per spin at T_c: {onsager_energy(Tc - 1e-6):.4f}  (exact: {-np.sqrt(2):.4f})")
```

```{code-cell} python
:tags: [hide-input]
# fig: pt_onsager
Ts = np.linspace(0.6, 4.5, 60)
small = np.array([thermo_exact(energies, mags, T, 16) for T in Ts])
Tf = np.concatenate([np.linspace(0.6, Tc - 1e-4, 600), np.linspace(Tc + 1e-4, 4.5, 600)])
u = onsager_energy(Tf)
c = np.gradient(u, Tf); c[599:601] = np.nan                    # do not join the two branches across T_c

fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), gridspec_kw={"wspace": 0.42})
for ax, exact, finite, label in zip(axes, [u, c, onsager_m(Tf)], small.T,
                                    ["energy, $E/NJ$", "heat capacity, $C/Nk_B$", "magnetization, $|m|$"]):
    ax.plot(Ts, finite, color=TEAL)
    ax.plot(Tf, exact, color=CARDINAL)
    ax.axvline(Tc, color=GRAY, lw=1, ls=":")
    ax.set_xlabel("temperature, $k_BT/J$"); ax.set_ylabel(label)
axes[1].set_ylim(0, 3)
axes[0].text(2.9, -1.55, "$4\\times 4$", color=TEAL, fontsize=13); axes[0].text(0.75, -1.25, "infinite", color=CARDINAL, fontsize=13)
plt.show()
```

Fig. The square lattice at $h = 0$. Red: the infinite lattice, from Onsager's and Yang's formulas. Teal: a $4\times 4$ lattice with periodic boundaries, from a sum over all 65,536 microstates. Dotted line: $T_c$.

- **The infinite lattice is singular at $T_c$.** The energy has a vertical tangent, the heat capacity diverges and the magnetization vanishes with infinite slope.
- **The small lattice is smooth.** Its $Z$ is a sum of 65,536 exponentials, and a finite sum of analytic functions is analytic. A phase transition exists only in the limit $N \to \infty$.
- **The small lattice already shows where the transition is.** Its heat capacity peaks near $T_c$, and the peak sharpens as the lattice grows. Simulations, from Lecture 4.3 on, work with this approach to the limit.

:::{tip} **Going further: the critical temperature from duality**
:class: dropdown

Kramers and Wannier found $T_c$ without solving the model, by expanding $Z$ in two ways.

**At high temperature, expand in $\tanh K$.** Since $s_is_j = \pm 1$, each factor is $e^{Ks_is_j} = \cosh K\,(1 + s_is_j\tanh K)$. Multiply out the product over the $2N$ bonds of the square lattice and sum over the spins. A term survives only if every spin appears an even number of times, which means that the chosen bonds form closed loops:

$$
Z = 2^N(\cosh K)^{2N}\sum_{\text{loops}}(\tanh K)^{\text{length}}
$$

**At low temperature, expand in the walls.** Start from all spins up, energy $-2NJ$. Every other state is described by its domain walls, closed loops drawn between the sites, and a wall of length $\ell$ multiplies the weight by $e^{-2K\ell}$:

$$
Z = 2\,e^{2NK}\sum_{\text{loops}}(e^{-2K})^{\text{length}}
$$

**Compare.** The loops between the sites of a square lattice live on another square lattice, so the two sums are the same function, evaluated at $\tanh K$ in one case and at $e^{-2K}$ in the other. A singularity of $Z$ at a coupling $K$ therefore implies one at the dual coupling $K^*$ with $e^{-2K^*} = \tanh K$.

**If there is only one transition, it is its own dual.**

$$
e^{-2K_c} = \tanh K_c \qquad\Longrightarrow\qquad \sinh 2K_c = 1
$$

The triangular lattice is dual to the honeycomb lattice and not to itself, and one more step is needed there.
:::

### Near the critical point

Close to $T_c$ the correlation length grows without limit, and the patches of the opening figure reach every size. Measured quantities then follow power laws in the distance from the critical point.

:::{important} **Critical exponents**

$$
m \sim (-t)^{\beta}, \qquad \chi_T \sim |t|^{-\gamma}, \qquad C \sim |t|^{-\alpha}, \qquad \xi \sim |t|^{-\nu}
$$

- $t = (T - T_c)/T_c$: the reduced temperature. All four laws hold for $|t| \ll 1$ at $h = 0$.
- $\beta$, $\gamma$, $\alpha$, $\nu$: the **critical exponents**. $\beta$ here is not $1/k_BT$.
- $\chi_T$ diverges because $\xi$ does: the susceptibility is the sum of the correlations.
:::

:::{list-table} Critical exponents of the Ising model.
:header-rows: 1
:widths: 28 24 24 24

* - exponent
  - plane, exact
  - three dimensions
  - chain
* - $\beta$, order parameter
  - 1/8
  - 0.326
  - no order
* - $\gamma$, susceptibility
  - 7/4
  - 1.237
  - $\chi_T \sim e^{2K}$
* - $\alpha$, heat capacity
  - 0 (logarithm)
  - 0.110
  - no divergence
* - $\nu$, correlation length
  - 1
  - 0.630
  - $\xi \sim e^{2K}$
:::

The exponents depend on the dimension. They do not depend on the lattice, on the size of $J$ or on what the two states stand for. Fluids are the test.

```{code-cell} python
:tags: [hide-input]
# fig: pt_universality
t = np.linspace(0, 0.45, 400)
fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.7), gridspec_kw={"wspace": 0.32})
ax.plot(1 + 0.75 * t + 1.75 * t**(1 / 3), 1 - t, color=TEAL)
ax.plot(1 + 0.75 * t - 1.75 * t**(1 / 3), 1 - t, color=TEAL)
ax.plot(1, 1, "o", color=CARDINAL, ms=8)
ax.text(0.04, 0.985, "gas", fontsize=13); ax.text(2.3, 0.9, "liquid", fontsize=13, ha="center")
ax.text(1.0, 0.7, "two phases", fontsize=13, ha="center")
ax.set_xlabel(r"density, $\rho/\rho_c$"); ax.set_ylabel("temperature, $T/T_c$"); ax.set_xlim(0, 2.7); ax.set_ylim(0.55, 1.05)

tt = np.logspace(-4, -0.5, 200)
bx.loglog(tt, 1.75 * tt**(1 / 3), color=TEAL)
bx.loglog(tt, onsager_m(Tc * (1 - tt)), color=CARDINAL)
bx.loglog(tt, 2.0 * tt**0.5, color=GRAY, lw=1.4, ls="--")
kw = dict(fontsize=12.5, rotation_mode="anchor", ha="left")
bx.text(2e-4, 0.135, "fluids, slope 1/3", color=TEAL, rotation=23, va="bottom", **kw)
bx.text(2e-4, 0.475, "Ising plane, slope 1/8", color=CARDINAL, rotation=9, va="bottom", **kw)
bx.text(2.5e-3, 0.075, "slope 1/2", rotation=33, va="top", **kw)
bx.set_xlabel("$1 - T/T_c$"); bx.set_ylabel("order parameter"); bx.set_ylim(0.015, 1.6)
plt.show()
```

Fig. Left: the densities of coexisting liquid and gas in reduced units, from Guggenheim's 1945 fit to Ne, Ar, Kr, Xe, N$_2$, O$_2$, CO and CH$_4$, which fall on one curve. Right: the order parameter against the distance from the critical point on logarithmic axes. Teal: fluids, $(\rho_{\rm liq} - \rho_{\rm gas})/2\rho_c$. Red: the exact magnetization of the Ising plane. Dashed gray: a square root, for comparison.

- **Eight fluids share one curve.** Their molecules differ, and the shape of the coexistence curve does not.
- **The fluid exponent is 1/3**, the $\beta \approx 0.33$ of the three-dimensional Ising model. A magnet and a fluid in the same dimension have the same exponents. This is **universality**.
- **Neither slope is 1/2.** A square root is what any theory that replaces the neighbors of a spin by their average predicts, and it is wrong in two and in three dimensions.

Two things are left to explain. The first is where the square root comes from: mean-field theory, in [Lecture 4.4](03_MF.md). The second is why it fails and why the true exponents are universal: the renormalization group, in the optional [Appendix B2](../appendix_b/02_RG.md).

:::{tip} **Going further: a short history**
:class: dropdown

- **1895.** Pierre Curie finds that iron loses its magnetization at a sharp temperature.
- **1920 and 1924.** Lenz proposes the model. Ising solves the chain, finds no transition and concludes, wrongly, that there is none in any dimension.
- **1936.** Peierls proves that the plane orders at low temperature.
- **1941.** Kramers and Wannier find $T_c$ of the square lattice from duality.
- **1944.** Onsager, a chemist by training, solves the square lattice in zero field. Yang derives the magnetization in 1952.
- **1945.** Guggenheim shows that the coexistence curves of simple fluids have an exponent of 1/3, not 1/2.
- **1966 to 1972.** Kadanoff, Wilson and Fisher develop the renormalization group, which explains universality and computes the exponents.
:::

### Summary

:::{list-table}
:header-rows: 1
:widths: 22 38 40

* - idea
  - key equation
  - what it says
* - Ising model
  - $H = -J\sum_{\langle ij\rangle}s_is_j - h\sum_is_i$
  - two states per site, neighbors prefer to agree
* - response
  - $\chi_T = \dfrac{\langle M^2\rangle - \langle M\rangle^2}{Nk_BT}$
  - a response is a fluctuation, and a sum of correlations
* - chain, $h = 0$
  - $\langle s_is_{i+r}\rangle = \tanh^rK, \quad \xi = -\dfrac{1}{\ln\tanh K}$
  - independent bonds; $\xi$ finite at every $T > 0$
* - transfer matrix
  - $Z = \lambda_+^N + \lambda_-^N$
  - a sum over $2^N$ states becomes a $2\times 2$ eigenvalue problem
* - Peierls argument
  - $\Delta F_{\rm plane} = L\,(2J - k_BT\ln 3)$
  - a wall in a plane costs energy in proportion to its length
* - square lattice
  - $\sinh(2J/k_BT_c) = 1, \quad m \sim (T_c - T)^{1/8}$
  - a transition at $k_BT_c = 2.269\,J$
* - critical exponents
  - $m \sim (-t)^{\beta}, \quad \xi \sim |t|^{-\nu}$
  - power laws that are the same for magnets and fluids
:::

Only the chain and the plane in zero field can be solved exactly. Lecture 4.2 begins the method that works for everything else: sampling the microstates at random.

### Problems

Problems 1 to 5 come with worked solutions. Problems 6 to 8 are for class and homework, without solutions.

#### Problem 1: Two spins

Two spins are coupled by $J$, with no field. (a) List the microstates and their energies, and find $Z$. (b) Find the probability that the spins are parallel at $K = 1$. (c) Find $\langle s_1s_2\rangle$ and compare with the chain formula. (d) Find $\langle M^2\rangle$ and the susceptibility per spin, and its limits at high and low temperature.

:::{admonition} **Solution**
:class: dropdown solution

(a) Two states are parallel, with energy $-J$, and two antiparallel, with energy $+J$. $Z = 2e^{K} + 2e^{-K} = 4\cosh K$, which is $2\,(2\cosh K)^{N-1}$ for $N = 2$.

(b) $p_{\parallel} = 2e^{K}/Z = 1/(1 + e^{-2K}) = 0.88$ at $K = 1$.

(c) $\langle s_1s_2\rangle = (2e^{K} - 2e^{-K})/Z = \tanh K$, the chain result for $r = 1$.

(d) $M^2 = (s_1 + s_2)^2 = 2 + 2s_1s_2$, so $\langle M^2\rangle = 2(1 + \tanh K)$ and, with $\langle M\rangle = 0$, $\chi_T = (1 + \tanh K)/k_BT$. At high temperature this is the Curie law $1/k_BT$ of independent spins. At low temperature it is $2/k_BT$: the two spins turn together as one spin of twice the moment, and the susceptibility per spin doubles.
:::

#### Problem 2: A binary alloy

Sites of a lattice hold atoms A or B. A pair of neighbors has energy $\varepsilon_{AA}$, $\varepsilon_{BB}$ or $\varepsilon_{AB}$. (a) With $s = +1$ for A and $-1$ for B, write the energy of a pair as $c - Jss' - b(s + s')$ and find $J$. (b) When does the alloy separate into A-rich and B-rich phases at low temperature, and when does it order with A and B alternating? (c) Brass, CuZn, forms an alternating structure below 740 K. What does that say about the sign of $J$?

:::{admonition} **Solution**
:class: dropdown solution

(a) The three cases give $c - J - 2b = \varepsilon_{AA}$, $c - J + 2b = \varepsilon_{BB}$ and $c + J = \varepsilon_{AB}$. Adding the first two, $c - J = (\varepsilon_{AA} + \varepsilon_{BB})/2$, and subtracting from the third,

$$
J = \frac12\Big[\varepsilon_{AB} - \frac{\varepsilon_{AA} + \varepsilon_{BB}}{2}\Big]
$$

The coupling is half the cost of turning like contacts into unlike ones.

(b) If unlike contacts cost energy, $J > 0$: like neighbors are favored and the alloy separates into two phases, as a ferromagnet separates into up and down. If unlike contacts are favorable, $J < 0$: the ground state has A and B alternating, the analog of an antiferromagnet.

(c) An alternating structure means that Cu prefers Zn neighbors: $J < 0$. The transition at 740 K is a continuous order-disorder transition, and it belongs to the Ising class.
:::

#### Problem 3: A long correlation length

(a) At what temperature does the correlation length of an Ising chain reach 1000 lattice spacings? (b) What is the fraction of broken bonds at that temperature? (c) A magnetic chain compound has $J/k_B = 30$ K. Estimate $\xi$ at 10 K and at 4 K.

:::{admonition} **Solution**
:class: dropdown solution

(a) At low temperature $\xi = \tfrac12e^{2K}$, so $e^{2K} = 2000$, $K = 3.80$ and $k_BT = 0.263\,J$.

(b) $1/(1 + e^{2K}) = 1/2001 = 5.0\times 10^{-4}$: one bond in two thousand.

(c) At 10 K, $K = 3$ and $\xi = \tfrac12e^{6} = 200$ spacings. At 4 K, $K = 7.5$ and $\xi = \tfrac12e^{15} = 1.6\times 10^{6}$ spacings. A small change of temperature changes $\xi$ by four orders of magnitude, but no temperature gives order. In a real compound a weak coupling between the chains, or the finite length of the chains, takes over before that.
:::

#### Problem 4: The susceptibility of the chain

(a) From the magnetization of the transfer-matrix box, find $\chi_T$ at $h = 0$. (b) Obtain the same result from the sum of the correlations $\tanh^{|r|}K$ over all $r$. (c) Explain the result in terms of domains.

:::{admonition} **Solution**
:class: dropdown solution

(a) For small $h$, $\sinh\beta h \approx \beta h$ and the square root is $e^{-2K}$, so $m \approx \beta h\,e^{2K}$ and $\chi_T = e^{2K}/k_BT$.

(b) $\sum_{r = -\infty}^{\infty}\tanh^{|r|}K = 1 + \dfrac{2\tanh K}{1 - \tanh K} = \dfrac{1 + \tanh K}{1 - \tanh K} = e^{2K}$, and $\chi_T = \beta\sum_rG(r) = e^{2K}/k_BT$.

(c) A domain of $\ell$ spins responds to the field as a single spin of moment $\ell$. Free moments have a susceptibility proportional to the square of the moment, so $N/\ell$ domains give $\chi_T \propto (N/\ell)\,\ell^2/N = \ell$ per spin: the Curie law times the domain size, which is of order $e^{2K}$.
:::

#### Problem 5: The heat capacity of the chain

(a) From $Z = 2\,(2\cosh K)^{N-1}$, find the energy and the heat capacity per bond. (b) Find the temperature of the maximum of the heat capacity and its height. (c) Show that the result is the heat capacity of a two-level system, and name the two levels.

:::{admonition} **Solution**
:class: dropdown solution

(a) $\langle E\rangle = -\partial\ln Z/\partial\beta = -(N - 1)J\tanh K$. Per bond, $C = dE/dT = k_BK^2/\cosh^2K$.

(b) Setting the derivative of $K^2/\cosh^2K$ to zero gives $K\tanh K = 1$, $K = 1.20$, or $k_BT = 0.83\,J$. The height is $0.44\,k_B$.

(c) A two-level system with spacing $\Delta$ has $C = k_B(\beta\Delta)^2e^{\beta\Delta}/(1 + e^{\beta\Delta})^2$ (Lecture 3.2). With $\Delta = 2J$ this is $k_B(2K)^2/(4\cosh^2K) = k_BK^2/\cosh^2K$. The two levels are the two states of a bond: intact, or broken by a domain wall.
:::

#### Problem 6: The helix-coil transition as an Ising chain

The Zimm-Bragg model of Lecture 3.5 gives a helical residue the weight $s$ and every start of a helical stretch an extra factor $\sigma$. (a) Write its $2\times 2$ transfer matrix and the equation for its eigenvalues. (b) Compare with the eigenvalue equation of the Ising chain in a field, and show that the two models are the same with $s = e^{2\beta h}$ and $\sigma = e^{-4K}$. (c) Which quantity of the peptide corresponds to the magnetization, and which to the domain walls? (d) A peptide has $\sigma = 10^{-3}$. Find the equivalent $K$, and the correlation length at the midpoint of the transition. Compare with the length of a typical helix in a protein, about 12 residues.

#### Problem 7: No transition in a small system

Use the enumeration code of this page. (a) Add a field, and compute $m(h)$ at $k_BT = 1.5\,J$ for lattices of $2\times 2$, $3\times 3$ and $4\times 4$ spins. (b) Show from the formula for $\chi_T$ that the slope at $h = 0$ grows in proportion to $N$ below $T_c$, and check it on your curves. (c) What does $m(h)$ become as $N \to \infty$? (d) Explain why no finite lattice can have a discontinuous $m(h)$.

#### Problem 8: Project: from the chain toward the plane

A strip of the square lattice that is $w$ spins wide and infinitely long has a transfer matrix of size $2^w\times 2^w$: a state is the configuration of one column. (a) Build the matrix for $h = 0$ with periodic boundaries across the strip, and check that $w = 1$ gives the chain. (b) Compute the free energy and the heat capacity per spin from the largest eigenvalue for $w = 2, 4, 6, 8$. (c) Plot the heat capacity against temperature for each width together with Onsager's result, and describe how the peak moves and grows. (d) The correlation length along the strip is $\xi = 1/\ln(\lambda_1/\lambda_2)$. Plot $\xi/w$ against temperature for several widths and find where the curves cross.
