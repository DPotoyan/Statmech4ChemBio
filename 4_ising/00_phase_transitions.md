---
kernelspec:
  name: python3
  display_name: Python 3
---

# Phase Transitions: A Bird's-Eye View

[Slides for this lecture](https://dpotoyan.github.io/Statmech4ChemBio/slides/4_ising/00_phase_transitions.html)

:::{admonition} **What you will learn**

- The concept of phases, phase diagrams, and what distinguishes first-order from continuous (second-order) phase transitions
- The historical development of the Ising model — from Lenz and Ising through Onsager's exact solution to renormalization group theory
- The Ising Hamiltonian: spin variables, nearest-neighbor coupling $J$, and external field $h$
- Critical phenomena: diverging correlation length, universality, and critical exponents
- Thermodynamics of magnetic systems: free energy, magnetization, susceptibility, and heat capacity
- The Peierls argument for why phase transitions occur in 2D but not in 1D at finite temperature
- Applications of the Ising framework beyond magnetism: alloys, spin glasses, biomolecules, neural networks

:::

## Phases, phase diagrams, and phase transitions

- A **phase** is a macroscopic state of matter characterized by uniform physical properties: density, magnetization, crystal structure, etc. A **phase diagram** maps out which phase is stable as a function of thermodynamic variables like temperature and pressure.
- Phase transitions occur when the system crosses a **phase boundary**. But not every path through the diagram encounters one:

:::{figure} ./figs/phase-diagram.png
:width: 40%
:align: center

Phase diagram for fluids. Path A stays within a single phase — no transition. Path B crosses the coexistence line and undergoes an abrupt phase transition. Path C circumvents the critical point, so the change is gradual and continuous.
:::

## A brief history of phase transitions

**1895 — Pierre Curie** studies magnetism in his doctoral thesis and discovers:

- Magnetic properties change dramatically with temperature
- A sharp phase transition occurs at what is now called the **Curie point**
- The phenomenon has its origin at the atomic scale

:::{figure} ./figs/Curie.png
:width: 40%
:align: center

Spontaneous magnetization of a ferromagnet vanishes at the Curie temperature.
:::

:::{note} **Timeline: from Lenz to the renormalization group**
:class: dropdown

**1920 — Lenz** proposes a lattice model for ferromagnetism, arguing that atomic dipoles occupy one of two orientations. He assigns the problem to his PhD student.

**1924 — Ernst Ising** solves the one-dimensional version exactly and finds no phase transition. He **incorrectly concludes** that no transition occurs in any dimension, and leaves academic research. Despite this, the paper attracts attention from Pauli, Heisenberg, and Dirac.

**1936 — Rudolf Peierls** proves that the 2D model *does* undergo a finite-temperature phase transition, revitalizing interest and demonstrating the crucial role of dimensionality.

**1941 — Kramers and Wannier** calculate the critical temperature of the 2D model using a duality argument.

**1944 — Lars Onsager** solves the 2D Ising model exactly — a landmark of theoretical physics. Exact expressions for the partition function, free energy, and magnetization follow. Onsager, trained as a chemist, was part of a tradition of chemists (later including Ben Widom) who made foundational contributions to phase transition theory.

**1944 onward** — The Ising model becomes a canonical testing ground for new mathematical techniques: transfer matrices, cluster expansions, combinatorics, and series methods. Applications spread to biology, chemistry, economics, and computer science.

**1970s — Kenneth Wilson** develops the **renormalization group** (Nobel Prize, 1982). Key insights: the critical point is **universal** (translation-, scale-, and rotation-invariant), and coarse-graining explains why microscopically different systems share the same critical behavior.

**1984 — Conformal Field Theory (CFT)** provides an elegant framework for 2D critical systems, linking statistical mechanics and quantum field theory through symmetry principles.
:::

:::{figure} ./figs/spont-mag.png
:width: 40%
:align: center

Spontaneous magnetization in a ferromagnet: a continuous phase transition from ordered to disordered phase with increasing temperature.
:::

## The Ising model: the hydrogen atom of phase transitions

:::{figure} ./figs/arrows-ising.png
:width: 20%
:align: center

The Ising model: each lattice site carries a spin that points either up ($+1$) or down ($-1$).
:::

:::{important} **Ising Hamiltonian**

$$H([s]) = -J\sum_{\langle ij \rangle} s_i s_j \;-\; h \sum_i s_i$$

$$Z = \sum_{[s]} e^{-H([s])/k_B T}$$

- Each spin variable takes two values: $s_i = \pm 1$
- $[s] = [s_1, s_2, \dots]$ denotes a microstate — a complete spin configuration
- $J > 0$: ferromagnetic coupling (parallel spins are favored)
- $h$: external magnetic field
- $\langle ij \rangle$: summation over **nearest-neighbor** pairs only
:::

### What do Ising configurations look like?

Before diving into simulations, let's build visual intuition. The plots below show random spin configurations with increasing alignment bias — from a fully disordered state (high $T$) to a nearly ordered state (low $T$).

```{code-cell} python
:tags: [hide-input]
# fig: pt_configurations
import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(4)
fig, axes = plt.subplots(1, 4, figsize=(13, 3.5))

biases = [0.5, 0.65, 0.85, 0.98]
labels = ['Disordered\n($T \\gg T_c$)', 'Weakly ordered', 'Partially ordered', 'Strongly ordered\n($T \\ll T_c$)']
N = 40

for ax, p_up, label in zip(axes, biases, labels):
    spins = rng.choice([-1, 1], size=(N, N), p=[1 - p_up, p_up])   # each spin drawn independently
    ax.imshow(spins, cmap='coolwarm', vmin=-1, vmax=1, interpolation='nearest')
    ax.set_title(label, fontsize=11)
    ax.set_xticks([])
    ax.set_yticks([])

fig.suptitle('Random spin configurations with increasing alignment bias', fontsize=13, y=1.02)
plt.tight_layout()
plt.show()
```

These pictures draw every spin independently, so they miss the essential feature: in the real model the degree of ordering is set self-consistently by the Boltzmann distribution, and neighboring spins are **correlated**. The lattice below samples the Boltzmann distribution with the Metropolis algorithm (derived in [Ising models and Metropolis algorithm](02_MCMC.md)). Slide the temperature through $T_c \approx 2.27$ and watch the "salt-and-pepper" pattern give way to large uniform domains.

```{anywidget} ../widgets/ising_metropolis.mjs
{"L": 64, "T": 2.27}
```

## First-order vs continuous phase transitions

Phase transitions come in two fundamentally different kinds:

- **First-order transitions** involve a discontinuous jump in an order parameter (e.g., density in liquid-gas, magnetization under a field). The system releases or absorbs **latent heat**, and the two phases coexist at the transition. Example: ice melting to water at 0 $^\circ$C.
- **Continuous (second-order) transitions** show no discontinuity in the order parameter itself, but its derivatives (susceptibility, heat capacity) diverge. There is no latent heat and no phase coexistence. Example: the ferromagnetic-to-paramagnetic transition at the Curie temperature.

:::{figure} ./figs/1st_2nd_Ising (1).png
:width: 50%
:align: center

Magnetization of a ferromagnet as a function of temperature $T$ and field $H$. Path 1 crosses $H = 0$ below $T_c$: the magnetization jumps, a first-order transition. Path 2 passes through the critical point at $H = 0$: the magnetization vanishes continuously.
:::

## Critical phenomena

### Diverging correlation length

Near a continuous phase transition, the **correlation length** $\xi$ — the typical distance over which spins "know about" each other — grows without bound. At $T_c$, the system becomes **scale-invariant**: fluctuations of all sizes coexist, and there is no characteristic length scale left in the problem.

This divergence of $\xi$ is the root cause of all critical phenomena: it is why response functions ($C_V$, $\chi$) diverge, why critical slowing down occurs in dynamics, and why the system looks statistically self-similar at every scale.

:::{figure} ./figs/crit1.png
:width: 60%
:align: center

As $T \to T_c$, from above or from below, the correlation length $\xi$ diverges. Spin clusters grow to span the entire system.
:::

### Critical exponents and scaling

Near $T_c$, thermodynamic quantities obey **power laws** characterized by **critical exponents**:

| Quantity | Symbol | Power law | Exponent |
|---|---|---|---|
| Order parameter | $m$ | $m \sim (T_c - T)^\beta$ | $\beta$ |
| Susceptibility | $\chi$ | $\chi \sim \lvert T - T_c\rvert^{-\gamma}$ | $\gamma$ |
| Heat capacity | $C_V$ | $C_V \sim \lvert T - T_c\rvert^{-\alpha}$ | $\alpha$ |
| Correlation length | $\xi$ | $\xi \sim \lvert T - T_c\rvert^{-\nu}$ | $\nu$ |

These exponents are not independent — they are connected by **scaling relations** such as the Rushbrooke relation $\alpha + 2\beta + \gamma = 2$ and the hyperscaling relation $d\nu = 2 - \alpha$ (where $d$ is the spatial dimension).

:::{figure} ./figs/crit3.png
:width: 65%
:align: center

Critical exponents of the Ising model in two, three, and four or more dimensions, and the behavior of the magnetization, susceptibility, and heat capacity near $T_c$.
:::

### Universality

The most remarkable feature of critical phenomena is **universality**: systems with completely different microscopic physics share the **same critical exponents** if they have the same:

1. **Spatial dimensionality** $d$
2. **Symmetry of the order parameter** (e.g., scalar vs vector)
3. **Range of interactions** (short- vs long-range)

This is why the liquid-gas critical point, the Curie point in uniaxial ferromagnets, and the demixing transition in binary fluids all fall into the same **universality class**. The renormalization group explains this: near $T_c$ the correlation length $\xi \to \infty$, and microscopic details are averaged away, leaving only symmetry and dimensionality.

:::{figure} ./figs/crit4.png
:width: 65%
:align: center

The same phase diagram three times: a magnet (up and down), a fluid (liquid and gas), and a binary mixture (phases I and II). Each has a coexistence line that ends at a critical point (CP).
:::

:::{figure} ./figs/gas-universality.png
:width: 40%
:align: center

Universality in fluids: different substances collapse onto the same curve when plotted in reduced variables.
:::

:::{figure} ./figs/universality-ising.png
:width: 40%
:align: center

Universality in magnetic systems: different ferromagnets share the same critical exponents.
:::

## Thermodynamics of magnetic systems

For a magnetic system in an external field $B$, the fundamental thermodynamic relation acquires a magnetic work term:

$$dU = T\,dS + B\,dM$$

The Ising model is solved at fixed temperature and field, so we Legendre transform ([Appendix A5](../appendix/a5_legendre.md)) in both variables to the free energy $F(T, B) = U - TS - BM$:

$$dF = -S\,dT - M\,dB$$

This gives us direct access to magnetization and entropy as derivatives of $F$:

:::{important} **Magnetization and entropy from the free energy**

$$M = -\left(\frac{\partial F}{\partial B}\right)_T, \qquad S = -\left(\frac{\partial F}{\partial T}\right)_B, \qquad F = -k_BT \ln Z$$

:::

### Fluctuations, correlations, and response functions

The connection between microscopic fluctuations and macroscopic response is a central theme of statistical mechanics. For the Ising model, three quantities play a key role:

**Heat capacity** $C_V$ measures energy fluctuations:

$$C_V(T) = \left(\frac{\partial \langle E \rangle}{\partial T}\right)_V = \frac{1}{k_B T^2}\left(\langle E^2 \rangle - \langle E \rangle^2\right)$$

**Magnetic susceptibility** $\chi$ measures magnetization fluctuations:

$$\chi(T) = \left(\frac{\partial \langle M \rangle}{\partial B}\right)_T = \frac{1}{k_B T}\left(\langle M^2 \rangle - \langle M \rangle^2\right)$$

**Correlation function** $c(i,j)$ quantifies how strongly two spins influence each other:

$$c(i,j) = \langle (s_i - \langle s_i \rangle)(s_j - \langle s_j \rangle) \rangle$$

At high temperature, spins are nearly independent and $c(i,j)$ decays rapidly with distance. At low temperature the spins are aligned, and what remains correlated are the small fluctuations around the ordered state. The **correlation length** $\xi$ characterizes the decay: $c(r) \sim e^{-r/\xi}$. At the critical point, $\xi \to \infty$ and correlations become long-ranged.

## Applications of the Ising model beyond magnetism

The Ising model's power lies in its generality — any system of binary variables with local interactions maps onto it:

1. **Ferromagnetism.** The Ising model is the scalar ($n=1$) special case of the more general Heisenberg model with vector spins.

2. **Binary alloys and lattice gases.** Each site is occupied by atom A ($s_i = +1$) or B ($s_i = -1$). Nearest-neighbor interaction energies $\epsilon_{AA}$, $\epsilon_{BB}$, $\epsilon_{AB}$ map to an effective coupling $J = \frac{1}{2}\left[\epsilon_{AB} - \frac{1}{2}(\epsilon_{AA} + \epsilon_{BB})\right]$. The Ising model thus describes order-disorder transitions in alloy composition.

3. **Spin glasses.** Each bond gets its own coupling $J_{ij}$ drawn from a random distribution, mixing ferromagnetic and antiferromagnetic interactions. This models structurally disordered systems with competing interactions.

4. **Biomolecular conformations.** The helix-coil transition in DNA: $s_i = +1$ means a hydrogen bond is closed, $s_i = -1$ means it is open. The transition between helix and coil is an Ising-like cooperative transition. Other examples include oxygen-binding cooperativity in hemoglobin and conformational switching in bacterial flagella.

5. **Neural networks.** In the Hopfield model, $s_i = +1$ means a neuron is firing and $s_i = -1$ means it is resting. Boltzmann machines — used in machine learning — are a stochastic generalization of this idea.

6. **Epidemics and opinion dynamics.** In models of disease or rumor spreading, $s_i = +1$ means "infected" and $s_i = -1$ means "susceptible." If nearest-neighbor coupling is strong enough, a macroscopic fraction of the population becomes infected — a phase transition.

## The Peierls argument

In the 1930s, Rudolf Peierls devised an elegant scaling argument that explains why the Ising model has a phase transition in 2D but not in 1D. The key idea is to compare the **energy cost** of creating a domain of flipped spins against the **entropy gain** from the number of ways to place it.

### No phase transition in 1D at $T > 0$

Start with a 1D chain of $N$ spins, all pointing up. Now create a domain of flipped spins by introducing two domain walls:

$$+ + + + + + {\bf \boxed{-} - - - \boxed{-}} + + + + + +$$

**Energy cost.** Each domain wall breaks one nearest-neighbor bond at a cost of $2J$. Two walls cost:

$$\Delta E = 2 \cdot 2J = 4J$$

**Entropy gain.** The two walls can be placed at any of $\sim N^2/2$ pairs of positions along the chain:

$$\Delta S = k_B \ln \frac{N(N-1)}{2} \approx 2k_B \ln N$$

:::{important} **Free energy of a flipped domain in 1D**

$$\Delta F = 4J - 2k_B T \ln N$$

:::

For any finite $T$ and $N \gg 1$, $\Delta F < 0$: it is *always* favorable to create domain walls. Entropy wins at every temperature, destroying long-range order. **There is no phase transition in 1D at finite temperature.**

### Phase transition in 2D at $T > 0$

In 2D, a domain of flipped spins is bounded by a closed contour of length $L$ — a macroscopic quantity, unlike the fixed cost of two point-like walls in 1D.

**Energy cost.** Each bond along the contour costs $2J$:

$$\Delta E = 2J \cdot L$$

**Entropy gain.** The number of self-avoiding contours of length $L$ on a square lattice grows roughly as $3^L$ (at each step, the contour can go in $\sim 3$ directions):

$$\Delta S \approx k_B L \ln 3$$

:::{important} **Free energy of a flipped domain in 2D**

$$\Delta F = L\,(2J - k_B T \ln 3)$$

:::

At low temperatures, $\Delta F > 0$: creating a domain boundary is costly and the ordered phase is stable. Domain walls become favorable only when:

$$T > T_c = \frac{2J}{k_B \ln 3} \approx 1.82\, J/k_B$$

This is a rough estimate (the exact Onsager result is $T_c \approx 2.27\, J/k_B$), but the essential physics is captured: **in 2D, the energy cost of a domain wall grows with its size, and a finite critical temperature exists.**

## Exact results in one and two dimensions

### Exact solution of the 1D Ising model (transfer matrix)

The 1D Ising model with periodic boundary conditions can be solved exactly using the **transfer matrix method**. For $N$ spins in a ring with coupling $J$ and external field $h$, the Boltzmann weight is a product of identical factors, one per bond, and each factor is an element of the $2 \times 2$ transfer matrix $T_{ss'} = e^{\beta\left[J s s' + h (s + s')/2\right]}$. The sum over all spins becomes a matrix product:

:::{important} **Transfer matrix solution of the 1D Ising model**

$$Z = \text{Tr}(\mathbf{T}^N) = \lambda_+^N + \lambda_-^N$$

$$\lambda_{\pm} = e^{\beta J} \cosh(\beta h) \pm \sqrt{e^{2\beta J} \sinh^2(\beta h) + e^{-2\beta J}}$$

:::

In the thermodynamic limit ($N \to \infty$), only the largest eigenvalue matters: $Z \approx \lambda_+^N$. Since $\lambda_+$ is analytic for all finite $T$, the free energy per spin $f = -k_BT \ln \lambda_+$ has no singularity — confirming that **no phase transition occurs in 1D**.

The whole solution is a $2\times 2$ eigenvalue problem:

```{code-cell} python
:tags: [hide-input]
def transfer_matrix(T, J=1.0, h=0.0):
    """2x2 transfer matrix of the 1D Ising model, rows and columns ordered as s = +1, -1."""
    b = 1.0 / T
    return np.array([[np.exp(b * (J + h)), np.exp(-b * J)],
                     [np.exp(-b * J),      np.exp(b * (J - h))]])

def free_energy_1d(T, J=1.0, h=0.0):
    """Free energy per spin in the thermodynamic limit: f = -T ln(lambda_+)."""
    lam = np.linalg.eigvalsh(transfer_matrix(T, J, h))     # eigenvalues in ascending order
    return -T * np.log(lam[-1])

T, J, h = 1.5, 1.0, 0.3
lam_minus, lam_plus = np.linalg.eigvalsh(transfer_matrix(T, J, h))
b = 1 / T
root = np.sqrt(np.exp(2 * b * J) * np.sinh(b * h)**2 + np.exp(-2 * b * J))
print(f"numerical eigenvalues:  {lam_plus:.6f}, {lam_minus:.6f}")
print(f"closed form:            {np.exp(b*J)*np.cosh(b*h) + root:.6f}, {np.exp(b*J)*np.cosh(b*h) - root:.6f}")
print(f"free energy per spin:   {free_energy_1d(T, J, h):.6f}")
```

Energy, heat capacity, magnetization and susceptibility all follow as derivatives of $f(T, h)$:

```{code-cell} python
:tags: [hide-input]
# fig: pt_ising_1d
Ts = np.linspace(0.3, 5.0, 200)
dT, dh = 1e-4, 1e-4
f = np.vectorize(free_energy_1d)

E   = f(Ts) - Ts * (f(Ts + dT) - f(Ts - dT)) / (2 * dT)                  # E = f + T s,  s = -df/dT
Cv  = -Ts * (f(Ts + dT) - 2 * f(Ts) + f(Ts - dT)) / dT**2                 # C = -T d2f/dT2
M   = -(f(Ts, 1.0, dh) - f(Ts, 1.0, -dh)) / (2 * dh)                      # M = -df/dh at h = 0
chi = -(f(Ts, 1.0, dh) - 2 * f(Ts, 1.0, 0.0) + f(Ts, 1.0, -dh)) / dh**2   # chi = -d2f/dh2

fig, axes = plt.subplots(2, 2, figsize=(10, 7))

axes[0, 0].plot(Ts, E, color='steelblue', lw=2)
axes[0, 0].set(ylabel='$\\langle E \\rangle / N$', xlabel='$T \\; [J/k_B]$')

axes[0, 1].plot(Ts, np.abs(M), color='crimson', lw=2)
axes[0, 1].set(ylabel='$\\langle M \\rangle / N$', xlabel='$T \\; [J/k_B]$', ylim=(-0.05, 1.05))

axes[1, 0].plot(Ts, Cv, color='darkorange', lw=2)
axes[1, 0].set(ylabel='$C_V / N k_B$', xlabel='$T \\; [J/k_B]$')

axes[1, 1].semilogy(Ts, chi, color='seagreen', lw=2)
axes[1, 1].set(ylabel='$\\chi / N$ (log scale)', xlabel='$T \\; [J/k_B]$')

fig.suptitle('Exact 1D Ising model ($h = 0$): no phase transition at finite $T$', fontsize=13)
plt.tight_layout()
plt.show()
```

The 1D results confirm the Peierls argument: energy and magnetization change smoothly — there is no singularity, no divergence in $C_V$ or $\chi$ at any finite temperature, and no spontaneous magnetization at any $T > 0$. The heat capacity shows a broad **Schottky-like peak** rather than a sharp divergence, and the susceptibility grows smoothly as $T \to 0$, where the chain finally orders.

### Exact enumeration of a small 2D Ising lattice

For small enough lattices, we can enumerate **every microstate** and compute the partition function exactly. A $4 \times 4$ lattice has $2^{16} = 65{,}536$ states — perfectly tractable.

```{code-cell} python
:tags: [hide-input]
def enumerate_ising_2d(L, J=1.0):
    """Energy and magnetization of every one of the 2^(L*L) states of an L x L lattice with periodic boundaries."""
    N = L * L
    bits = (np.arange(2**N)[:, None] >> np.arange(N)) & 1      # each row: one microstate as N bits
    s = (1 - 2 * bits).reshape(-1, L, L)                       # spins +1 / -1
    # each spin times its right and its down neighbor: every bond counted once
    energies = -J * (s * np.roll(s, -1, axis=1) + s * np.roll(s, -1, axis=2)).sum(axis=(1, 2))
    mags = s.sum(axis=(1, 2))
    return energies, mags

def thermo_exact(energies, mags, T, N):
    """Exact averages per spin at temperature T from the full list of microstates."""
    w = np.exp(-(energies - energies.min()) / T)               # Boltzmann weights, shifted to avoid overflow
    p = w / w.sum()
    E, E2 = p @ energies, p @ energies**2
    absM, M2 = p @ np.abs(mags), p @ mags**2
    return E / N, absM / N, (E2 - E**2) / (N * T**2), (M2 - absM**2) / (N * T)

L = 4
energies, mags = enumerate_ising_2d(L)
print(f"{len(energies)} microstates, energies from {energies.min():.0f} to {energies.max():.0f}")
print(f"ground states: {(energies == energies.min()).sum()}  (all up, all down)")
```

This brute-force approach gives us exact thermodynamic averages and reveals the signatures of the 2D phase transition: a peak in $C_V$ and $\chi$ near $T_c$, and a steep but smooth change in $\langle E \rangle$ and $\langle |M| \rangle$. Compare the features here with the 1D curves above.

```{code-cell} python
:tags: [hide-input]
# fig: pt_exact_4x4
T_range = np.linspace(0.5, 5.0, 60)
res = np.array([thermo_exact(energies, mags, T, L * L) for T in T_range])
Tc_onsager = 2.0 / np.log(1 + np.sqrt(2))

fig, axes = plt.subplots(2, 2, figsize=(10, 7))
ylabels = ['$\\langle E \\rangle / N$', '$\\langle |M| \\rangle / N$', '$C_V / N k_B$', '$\\chi / N$']
colors = ['steelblue', 'crimson', 'darkorange', 'seagreen']

for ax, y, ylabel, color in zip(axes.flat, res.T, ylabels, colors):
    ax.plot(T_range, y, 'o-', color=color, ms=3)
    ax.axvline(Tc_onsager, ls='--', color='gray', alpha=0.7, label=f'$T_c$ (Onsager) = {Tc_onsager:.3f}')
    ax.set(ylabel=ylabel, xlabel='$T \\; [J/k_B]$')
axes[0, 0].legend(fontsize=9)

fig.suptitle('Exact enumeration: $4 \\times 4$ Ising model ($h = 0$)', fontsize=13)
plt.tight_layout()
plt.show()
```

- Even on this tiny $4 \times 4$ lattice, the hallmarks of the 2D phase transition are visible: the energy changes steeply near $T_c$, magnetization builds up below $T_c$, and both $C_V$ and $\chi$ develop peaks near the Onsager critical temperature $T_c \approx 2.269\, J/k_B$. On larger lattices — accessible only via Monte Carlo — these peaks sharpen and diverge in the thermodynamic limit.

## Takeaways

- A **first-order** transition has a jump in the order parameter, latent heat and coexistence; a **continuous** transition has none of these, but its response functions diverge.
- Near a critical point the **correlation length** diverges, $\xi \sim |T - T_c|^{-\nu}$, and every quantity follows a power law with a **critical exponent**. Systems with the same dimension and symmetry share the same exponents: **universality**.
- The **Ising model**, $H = -J\sum_{\langle ij\rangle} s_i s_j - h\sum_i s_i$, is the simplest model with a critical point, and it describes magnets, alloys, lattice gases and biomolecular switches alike.
- **Peierls argument:** in 1D a domain wall costs a fixed energy while its entropy grows as $\ln N$, so order is destroyed at any $T > 0$. In 2D both the energy and the entropy of a wall grow with its length, which gives a finite $T_c$.
- The 1D model is solved exactly by a $2\times2$ **transfer matrix** and shows no singularity. Exact enumeration of a $4\times4$ lattice already shows the peaks in $C_V$ and $\chi$ that become divergences at $T_c$.
