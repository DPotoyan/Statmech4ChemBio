---
kernelspec:
  name: python3
  display_name: Python 3
---

# Statistical Mechanics of Fluids

[Slides for this lecture](https://dpotoyan.github.io/Statmech4ChemBio/slides/5_fluids/Intro2Fluids.html)

:::{admonition} **What you will learn**

- The classical fluid Hamiltonian factorizes into ideal-gas (kinetic) and configurational (interaction) parts; the **configurational partition function** $Q$ is what makes liquids hard.
- The **radial distribution function** $g(r)$ is the central object that connects microscopic structure to thermodynamics.
- $g(r)$ has two complementary readings: a *structural* one (where the neighbor shells sit) and a *thermodynamic* one (the **potential of mean force** $w(r) = -k_B T \ln g(r)$).
- Energy, pressure, and the **second virial coefficient** $B_2(T)$ all follow from $g(r)$ — for any pair potential.

:::

## From phase space to the configurational integral

A classical fluid of $N$ particles in volume $V$ at temperature $T$ has a Hamiltonian that splits cleanly:

$$
H(\mathbf{r}^N, \mathbf{p}^N) \;=\; \sum_{i=1}^N \frac{\mathbf{p}_i^{\,2}}{2m} \;+\; U(\mathbf{r}^N).
$$

Because the kinetic and configurational pieces add, the canonical partition function factorizes:

:::{important} **Configurational integral**

$$
Z(\beta, V, N) \;=\; \frac{1}{N!\, \lambda^{3N}} \underbrace{\int e^{-\beta U(\mathbf{r}^N)}\, d\mathbf{r}^N}_{\equiv\, Q(\beta, V, N)},
\qquad \lambda \;=\; \frac{h}{\sqrt{2\pi m k_B T}}.
$$

:::

The kinetic prefactor is exactly the ideal gas. **Everything that makes a liquid a liquid lives in $Q$**, the configurational integral. Computing $Q$ analytically is impossible for any realistic $U$ — we need either approximations (mean-field theories, virial expansions) or simulations.

The pressure is

$$
p \;=\; -\frac{\partial F}{\partial V} \;=\; k_B T \, \frac{\partial \ln Q}{\partial V}.
$$

For a *stable* equilibrium fluid the volume dependence of $Q$ gives $p > 0$, but a fluid stretched into the metastable region can sustain $p < 0$ transiently before cavitating — the inequality is a stability statement, not an absolute one.

## Reduced distribution functions

We rarely need the full $N$-body probability $P(\mathbf{r}^N) = e^{-\beta U}/Q$. Most thermodynamic quantities depend only on **low-order marginals**. Define the $n$-particle density

$$
\rho^{(n)}(\mathbf{r}_1, \dots, \mathbf{r}_n) \;=\; \frac{N!}{(N-n)!} \int d\mathbf{r}_{n+1} \cdots d\mathbf{r}_N\, P(\mathbf{r}^N).
$$

The combinatorial prefactor counts the $N!/(N-n)!$ ways to label particles at positions $\mathbf{r}_1, \dots, \mathbf{r}_n$. For a *homogeneous, isotropic* fluid the one-body density is constant, $\rho^{(1)} = N/V \equiv \rho$. The two-body density depends only on the separation $r = |\mathbf{r}_1 - \mathbf{r}_2|$, and it defines the **radial distribution function** $g(r)$:

:::{important} **Radial distribution function**

$$
\rho^{(2)}(\mathbf{r}_1, \mathbf{r}_2) \;=\; \rho^{2}\, g(r)
$$

:::

Read this as: $\rho\, g(r)$ is the *local* density at distance $r$ from a tagged particle. For an ideal gas $g(r) = 1$ everywhere; for a real fluid $g(r)$ is small at small $r$ (excluded volume), oscillates around $1$ at intermediate $r$ (coordination shells), and approaches $1$ at large $r$ (uncorrelated). Experimentally $g(r)$ comes from X-ray or neutron scattering, which measures its Fourier transform, the structure factor ([Appendix A3](../appendix/a3_delta_fourier.md)).

## Measuring $g(r)$: a 2D Lennard-Jones simulation

To make this concrete, run a quick Monte Carlo simulation of a 2D Lennard-Jones fluid, $u(r) = 4\varepsilon\left[(\sigma/r)^{12} - (\sigma/r)^{6}\right]$, and measure $g(r)$ directly. Lengths are in units of $\sigma$ and temperature in units of $\varepsilon/k_B$. The recipe is a histogram: count the pairs whose separation falls in $[r, r + dr]$ and divide by the count an ideal gas of the same density would give. In 2D the shell is a ring of **area** $2\pi r\, dr$ instead of the 3D volume $4\pi r^2 dr$:

$$
g(r) \;=\; \frac{2 \,\langle n_{\text{pair}}(r) \rangle}{N \rho \cdot 2\pi r\, dr},
$$

where $\langle n_{\text{pair}}(r) \rangle$ is the average histogram count of pair separations falling in the ring $[r, r+dr]$ (each unordered pair counted once — hence the factor of 2).

The simulation is the Metropolis algorithm of the previous module applied to particle positions: pick a particle, propose a small displacement, and accept it with probability $\min(1, e^{-\beta \Delta U})$.

```{code-cell} python
:tags: [hide-input]
import numpy as np
import matplotlib.pyplot as plt
from numba import njit


@njit
def particle_energy(pos, i, x, y, Lx, Ly, rcut2):
    '''Lennard-Jones energy of particle i, placed at (x, y), with all the others.'''
    e = 0.0
    for j in range(pos.shape[0]):
        if j == i:
            continue
        dx = x - pos[j, 0]
        dy = y - pos[j, 1]
        dx -= Lx * np.round(dx / Lx)          # minimum image: nearest periodic copy
        dy -= Ly * np.round(dy / Ly)
        r2 = dx * dx + dy * dy
        if r2 < rcut2:
            inv6 = 1.0 / (r2 * r2 * r2)
            e += 4.0 * (inv6 * inv6 - inv6)
    return e


@njit
def lj_mc_2d(pos0, Lx, Ly, T, n_sweeps, max_disp, n_bins, seed):
    '''Metropolis Monte Carlo of a 2D Lennard-Jones fluid in a periodic Lx x Ly box.
    Returns final positions, the pair-distance histogram, the number of sampled
    configurations and the fraction of accepted moves.'''
    np.random.seed(seed)
    pos = pos0.copy()
    N = pos.shape[0]
    r_max = 0.5 * min(Lx, Ly)                 # largest distance the minimum image allows
    rcut2 = r_max * r_max
    hist = np.zeros(n_bins)
    n_samples, n_accepted = 0, 0

    for sweep in range(n_sweeps):
        # one sweep = N attempted single-particle moves
        for _ in range(N):
            i = np.random.randint(N)
            x_new = (pos[i, 0] + (2.0 * np.random.random() - 1.0) * max_disp) % Lx
            y_new = (pos[i, 1] + (2.0 * np.random.random() - 1.0) * max_disp) % Ly
            dE = (particle_energy(pos, i, x_new, y_new, Lx, Ly, rcut2)
                  - particle_energy(pos, i, pos[i, 0], pos[i, 1], Lx, Ly, rcut2))
            if dE <= 0.0 or np.random.random() < np.exp(-dE / T):
                pos[i, 0] = x_new
                pos[i, 1] = y_new
                n_accepted += 1

        # after the first third of the run (equilibration), histogram all pair distances
        if sweep >= n_sweeps // 3:
            for i in range(N - 1):
                for j in range(i + 1, N):
                    dx = pos[i, 0] - pos[j, 0]
                    dy = pos[i, 1] - pos[j, 1]
                    dx -= Lx * np.round(dx / Lx)
                    dy -= Ly * np.round(dy / Ly)
                    r = np.sqrt(dx * dx + dy * dy)
                    if r < r_max:
                        hist[int(r / r_max * n_bins)] += 1
            n_samples += 1

    return pos, hist, n_samples, n_accepted / (n_sweeps * N)
```

Three small helpers set up a run and turn the histogram into $g(r)$. The particles start on a triangular lattice, the densest packing in 2D, in a nearly square box that holds it exactly. A fluid forgets this start within a few hundred sweeps, and a crystal can keep it.

```{code-cell} python
:tags: [hide-input]
def triangular_lattice(nx, ny, rho):
    '''nx * ny particles on a triangular lattice at density rho, and the periodic box that holds it.'''
    a = np.sqrt(2.0 / (np.sqrt(3.0) * rho))               # nearest-neighbor distance
    Lx, Ly = nx * a, ny * a * np.sqrt(3.0) / 2.0
    pos = np.array([[(i + 0.5 * (j % 2)) * a, j * a * np.sqrt(3.0) / 2.0]
                    for j in range(ny) for i in range(nx)])
    return pos, Lx, Ly


def gr_from_hist(hist, n_samples, N, rho, r_max):
    '''Normalize the pair histogram by the ideal-gas count in each ring.'''
    edges = np.linspace(0, r_max, len(hist) + 1)
    r = 0.5 * (edges[:-1] + edges[1:])
    dr = edges[1] - edges[0]
    ring = 2.0 * np.pi * r * dr                           # 2D shell area
    return r, 2.0 * hist / (n_samples * N * rho * ring)


def simulate(rho, T, max_disp, n_sweeps=4000, nx=12, ny=14, dr=0.05, seed=0):
    '''Run the 2D LJ Monte Carlo at density rho and temperature T; return g(r) and the last configuration.'''
    pos0, Lx, Ly = triangular_lattice(nx, ny, rho)
    r_max = 0.5 * min(Lx, Ly)
    pos, hist, n_samples, acc = lj_mc_2d(pos0, Lx, Ly, T, n_sweeps, max_disp, int(r_max / dr), seed)
    r, g = gr_from_hist(hist, n_samples, len(pos), rho, r_max)
    return dict(rho=rho, T=T, r=r, g=g, pos=pos, box=(Lx, Ly), acceptance=acc)


# Three densities at the same temperature. Larger steps at low density keep the acceptance near one half.
T = 1.5
results = {rho: simulate(rho, T, max_disp) for rho, max_disp in [(0.05, 1.5), (0.3, 0.5), (0.7, 0.2)]}
for rho, run in results.items():
    print(f'rho = {rho:4.2f}   N = {len(run["pos"])}   accepted moves: {run["acceptance"]:.0%}')
```

```{code-cell} python
:tags: [hide-input]
# fig: fl_gr
fig, ax = plt.subplots(figsize=(7, 4))
for (rho, run), color in zip(results.items(), ['#e07b00', '#107895', '#C8102E']):
    ax.plot(run['r'], run['g'], lw=1.8, color=color, label=fr'$\rho = {rho}$')
ax.axhline(1, color='k', lw=0.6)
ax.set(xlabel=r'$r/\sigma$', ylabel='$g(r)$', xlim=(0, 5), ylim=(0, 2.8),
       title=f'2D Lennard-Jones $g(r)$ at $T = {T}$')
ax.legend()
ax.grid(True, ls=':', alpha=0.5)
fig.tight_layout()
plt.show()
```

All three curves vanish inside the repulsive core and approach 1 at large $r$, where particles are uncorrelated. The most dilute curve is a single peak of nearest neighbors, at $\rho = 0.3$ a weak second shell appears, and the dense curve develops the damped oscillations characteristic of a liquid.

### Run it live

The same fluid, now moving: molecular dynamics of Lennard-Jones particles with $g(r)$ accumulating on the right. Before you move a slider, predict what it will do to the first peak and to the oscillations behind it. Then press *dense fluid* and *crystal* in turn and watch the second peak split.

```{anywidget} ../widgets/lj_fluid.mjs
{"T": 1.0, "rho": 0.6, "N": 64}
```

## Reading $g(r)$: shells, packing, structure

Three features of a liquid's $g(r)$ encode different physics:

1. **The first peak** sits just outside $r = \sigma$, near the minimum of the pair potential at $2^{1/6}\sigma \approx 1.12\,\sigma$: these are the nearest neighbors. Inside it $g(r) \approx 0$, because repulsive cores cannot overlap. Its height grows with density as the first solvation shell becomes more occupied.
2. **The first minimum** sets the boundary of the first coordination shell; integrating up to it gives the **coordination number**

   $$ n_c \;=\; \rho \int_0^{r_{\min}} g(r)\, 4\pi r^2\, dr. $$

   For reference, $n_c = 6$ in the 2D triangular crystal and $12$ in a close-packed 3D crystal.

3. **Damped oscillations** beyond the first peak reflect packing — like ripples around each particle. They die out at $r$ much larger than the correlation length.

The figure below runs the same simulation at four state points and contrasts a dilute gas, a dense gas, a liquid-like dense fluid, and a crystal. Each snapshot shows a window of the same size, $13\sigma$ on a side.

```{code-cell} python
:tags: [hide-input]
# Three fluid states along the isotherm T = 1.0, and a cold dense state that stays crystalline
states = {
    'dilute gas':    simulate(rho=0.05, T=1.0, max_disp=1.5),
    'dense gas':     simulate(rho=0.40, T=1.0, max_disp=0.4),
    'dense fluid':   simulate(rho=0.80, T=1.0, max_disp=0.15),
    'crystal':       simulate(rho=0.90, T=0.4, max_disp=0.10),
}
```

```{code-cell} python
:tags: [hide-input]
# fig: fl_states
from matplotlib.collections import EllipseCollection

fig, axes = plt.subplots(2, 4, figsize=(13, 6.2), gridspec_kw={'height_ratios': [1.15, 1]})
window = 13.0
for k, (name, run) in enumerate(states.items()):
    ax = axes[0, k]
    discs = EllipseCollection(widths=1.0, heights=1.0, angles=0.0, units='x', offsets=run['pos'],
                              transOffset=ax.transData, facecolor='#107895', edgecolor='white', lw=0.4)
    ax.add_collection(discs)                              # discs of diameter sigma
    ax.set(xlim=(0, window), ylim=(0, window), aspect='equal', xticks=[], yticks=[])
    ax.set_title(f'{name}\n' + fr'$\rho = {run["rho"]}$, $T = {run["T"]}$', fontsize=11)

    ax = axes[1, k]
    ax.plot(run['r'], run['g'], lw=1.6, color='#107895')
    ax.axhline(1, color='k', lw=0.6)
    ax.set(xlim=(0, 5), ylim=(0, 5.6), xlabel=r'$r/\sigma$')
    ax.grid(True, ls=':', alpha=0.5)
axes[1, 0].set_ylabel('$g(r)$')

# lattice distances of the triangular crystal: a, sqrt(3) a, 2a, sqrt(7) a, 3a
a = np.sqrt(2.0 / (np.sqrt(3.0) * 0.90))
for mult in [1, np.sqrt(3), 2, np.sqrt(7), 3]:
    axes[1, 3].axvline(mult * a, color='#C8102E', lw=0.8, ls='--', alpha=0.7)
fig.tight_layout()
plt.show()
```

- **Dilute gas.** One peak, of height close to $e^{\varepsilon/k_BT}$, and then $g = 1$: a particle sees at most one neighbor at a time.
- **Dense gas.** The same peak with a faint second shell behind it. Three-body encounters are no longer rare.
- **Dense fluid.** A tall first peak and several damped shells. Order is strictly local: by four or five diameters $g(r)$ is back to 1.
- **Crystal.** Peaks at the lattice distances $a, \sqrt{3}a, 2a, \sqrt{7}a, 3a, \dots$ (dashed lines), broadened by thermal vibration, and they persist across the whole box. The split second peak is the usual fingerprint of crystalline order.

The three fluid states sit at $T = 1.0$, about twice the critical temperature of the 2D Lennard-Jones fluid ($k_BT_c \approx 0.5\,\varepsilon$). Above $T_c$ gas and liquid are a single fluid phase, so the first three panels are one phase at three densities; the structure at $\rho = 0.8$ is that of a liquid. The last state, at $\rho = 0.9$ and $T = 0.4$, lies below the melting line and keeps its lattice.

## The reversible work theorem: $g(r)$ as a free energy

There is a striking second reading of $g(r)$. Define the **potential of mean force** $w(r)$ by

:::{important} **Potential of mean force**

$$
g(r) \;=\; e^{-\beta w(r)}, \qquad w(r) \;=\; -k_B T \ln g(r).
$$

:::

$w(r)$ is the *reversible work* required to bring two tagged particles from infinity to separation $r$ in the presence of all the others — fully equilibrated. Where $g(r)$ peaks, $w(r)$ has a *minimum*: a coordination-shell separation is favored. Where $g(r)$ dips below 1 (the trough between shells), $w(r)$ has a *barrier*.

This is more than a relabeling. The mean force at fixed separation is

$$
\langle \mathbf{F}_{12}\rangle_r \;=\; -\nabla w(r) \;=\; k_B T\, \nabla \ln g(r),
$$

so $w(r)$ is the effective potential for the relative motion of a pair inside the liquid — exactly the picture you need for association and reaction kinetics in solution.

```{code-cell} python
:tags: [hide-input]
# fig: fl_pmf
# w(r) / k_B T = -ln g(r) from the simulated g(r), against the bare pair potential u(r) / k_B T
fig, ax = plt.subplots(figsize=(7, 4))
r_fine = np.linspace(0.9, 4, 400)
u_lj = 4.0 * (r_fine**-12 - r_fine**-6)
ax.plot(r_fine, u_lj / T, 'k--', lw=1.5, label=r'bare potential $u(r)/k_BT$')
for (rho, run), color in zip(results.items(), ['#e07b00', '#107895', '#C8102E']):
    seen = run['g'] > 0                                   # w is infinite where no pair was ever seen
    ax.plot(run['r'][seen], -np.log(run['g'][seen]), lw=1.8, color=color, label=fr'$\rho = {rho}$')
ax.axhline(0, color='k', lw=0.6)
ax.set(xlabel=r'$r/\sigma$', ylabel='$w(r) / k_B T$', xlim=(0.8, 4), ylim=(-1.2, 2.5),
       title=f'Potential of mean force at $T = {T}$')
ax.legend()
ax.grid(True, ls=':', alpha=0.5)
fig.tight_layout()
plt.show()
```

At the lowest density, $\rho = 0.05$, $w(r)$ follows the bare Lennard-Jones potential — $g(r) \to e^{-\beta u(r)}$. At higher density correlations dress $w(r)$: already at $\rho = 0.3$ a small barrier shows up, and at $\rho = 0.7$ the first well is deeper, a barrier and a second minimum follow it, and the tail oscillates. None of that is in $u(r)$. In water, for example, $w(r)$ between two methane-like solutes carries a *desolvation barrier* that is entirely a many-body effect.

## Thermodynamics from $g(r)$

For pairwise interactions, $g(r)$ determines the most important fluid thermodynamic quantities. In 3D:

:::{important} **Energy per particle**

$$
\frac{\langle E\rangle}{N} \;=\; \frac{3}{2} k_B T \;+\; \frac{\rho}{2} \int_0^\infty g(r)\, u(r)\, 4\pi r^2\, dr.
$$

:::

Each particle has $\rho \cdot g(r) \cdot 4\pi r^2 dr$ neighbors at separation $r$, each contributing $u(r)$; the factor of $1/2$ avoids double counting.

:::{important} **Pressure (virial equation)**

$$
\frac{p}{\rho k_B T} \;=\; 1 \;-\; \frac{\rho}{6 k_B T} \int_0^\infty r u'(r)\, g(r)\, 4\pi r^2\, dr.
$$

:::

The first term is the ideal gas; the integral is the **virial correction**. Repulsive pairs ($u' < 0$) raise the pressure and attractive pairs ($u' > 0$) lower it. In a simulation $g(r)$ is what the histogram counts, and these two formulas turn it into thermodynamics.

## Low-density limit and the second virial coefficient

In the dilute limit, multi-body correlations are rare and a particle "feels" only its instantaneous partner:

$$
g(r) \;\xrightarrow{\rho \to 0}\; e^{-\beta u(r)}.
$$

Put this into the pressure equation and integrate by parts: the result is the first correction to the ideal gas law, the $\rho^2$ term of the **virial expansion**

$$
\frac{p}{k_B T} \;=\; \rho \;+\; B_2(T)\, \rho^2 \;+\; B_3(T)\, \rho^3 \;+\; \cdots,
$$

where the second virial coefficient is

:::{important} **Second virial coefficient**

$$
B_2(T) \;=\; -\frac{1}{2} \int_0^\infty \!\left[ e^{-\beta u(r)} - 1 \right] 4\pi r^2\, dr.
$$

:::

The higher coefficients $B_3, B_4, \dots$ come from the density corrections to $g(r)$, that is, from clusters of three, four, and more particles.

The integrand is the **Mayer $f$-function** $f(r) = e^{-\beta u(r)} - 1$. It captures *deviations from ideality*: $f(r) < 0$ in the repulsive core (excluded volume), $f(r) > 0$ in the attractive well (over-density).

- For hard spheres of diameter $\sigma$, $f = -1$ inside the core and $0$ outside, so $B_2 = \tfrac{2\pi}{3}\sigma^3$ at every temperature: four times the volume of a sphere, the van der Waals $b$.
- At low $T$ attraction wins and $B_2 < 0$ — the gas attracts itself; at high $T$ excluded volume wins and $B_2 > 0$, the gas repels itself.
- Expanding the van der Waals equation in powers of density gives $B_2 = b - a/k_BT$ (with $a$ and $b$ per molecule): a hard core plus a mean-field attraction, with Boyle temperature $k_BT_B = a/b$.
- The temperature where $B_2(T) = 0$ is the **Boyle temperature** $T_B$, where the gas behaves *ideally to second order* despite microscopic interactions.

```{code-cell} python
:tags: [hide-input]
# fig: fl_b2
from scipy.integrate import quad
from scipy.optimize import brentq


def mayer_f(r, T):
    '''Mayer f-function of the Lennard-Jones potential (sigma = epsilon = 1).'''
    return np.exp(-4.0 * (r**-12 - r**-6) / T) - 1.0


def b2_lj(T):
    '''B_2(T) for Lennard-Jones in 3D, in units of sigma^3.'''
    integrand = lambda r: -mayer_f(r, T) * r * r
    core, _ = quad(integrand, 0.0, 1.0)                   # repulsive core
    well, _ = quad(integrand, 1.0, np.inf)                # attractive well and tail
    return 2.0 * np.pi * (core + well)


T_grid = np.linspace(0.6, 6.0, 120)
B2 = np.array([b2_lj(T_i) for T_i in T_grid])
T_Boyle = brentq(b2_lj, 2.0, 5.0)

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
r_grid = np.linspace(0.8, 3.0, 400)
for T_i, color in zip([1.0, 3.42, 8.0], ['#107895', '#e07b00', '#C8102E']):
    axes[0].plot(r_grid, mayer_f(r_grid, T_i), lw=1.8, color=color, label=f'$T = {T_i}$')
axes[0].axhline(0, color='k', lw=0.6)
axes[0].set(xlabel=r'$r/\sigma$', ylabel='$f(r)$', title=r'Mayer function $f(r) = e^{-\beta u(r)} - 1$')
axes[0].legend()
axes[0].grid(True, ls=':', alpha=0.5)

axes[1].plot(T_grid, B2, color='#107895', lw=2)
axes[1].axhline(0, color='k', lw=0.6)
axes[1].axhline(2 * np.pi / 3, color='gray', lw=1, ls=':', label=r'hard spheres, $2\pi\sigma^3/3$')
axes[1].axvline(T_Boyle, color='#C8102E', ls='--', lw=1, label=fr'$T_B \approx {T_Boyle:.2f}$')
axes[1].set(xlabel=r'$T$ (units of $\varepsilon/k_B$)', ylabel=r'$B_2(T) / \sigma^3$', ylim=(-9, 3),
            title='Second virial coefficient of the Lennard-Jones fluid')
axes[1].legend(loc='lower right')
axes[1].grid(True, ls=':', alpha=0.5)
fig.tight_layout()
plt.show()

print(f'Boyle temperature for LJ: T_B = {T_Boyle:.4f}  (literature: 3.418)')
```

For argon, $\varepsilon/k_B \approx 120$ K, so the Lennard-Jones model puts the Boyle temperature near 410 K, which is where the measured $B_2$ of argon changes sign.

## Takeaways

- The whole fluid problem sits in the **configurational integral $Q$**. A simulation never computes $Q$ itself: it samples configurations with weight $e^{-\beta U}/Q$ and measures averages such as $g(r)$.
- $g(r)$ is the **two-point** marginal of the configurational distribution, and almost every thermodynamic quantity is a moment of $g(r)$ against some weight: energy weights it by $u(r)$, pressure by $r u'(r)$, and in the dilute limit the pressure reduces to an integral of Mayer's $f(r)$.
- $g(r)$ has a *thermodynamic* identity through the reversible-work theorem: $w(r) = -k_B T \ln g(r)$ is the free-energy profile felt by a pair embedded in the fluid.
- The low-density expansion ($g(r) \to e^{-\beta u}$) connects $B_2(T)$ directly to the pair potential and locates the **Boyle temperature** where attractive and repulsive contributions balance.

## Problems

1. **Coordination number.** Run the 2D LJ simulation at $T = 1.5$ and $\rho = 0.7$. Identify the location $r_{\min}$ of the first minimum of $g(r)$ and integrate $\rho \cdot g(r) \cdot 2\pi r\, dr$ from 0 to $r_{\min}$ — the result is the average number of *first-shell neighbors*. Repeat at $\rho = 0.3$ and $\rho = 0.85$ and report how the coordination number changes with density.

2. **$B_2$ for the square-well potential.** For $u(r) = +\infty$ for $r < \sigma$, $-\varepsilon$ for $\sigma \le r < \lambda \sigma$, and $0$ for $r > \lambda \sigma$, compute $B_2(T)$ analytically. Show that the Boyle temperature satisfies $\lambda^3 - 1 = (e^{\varepsilon/k_B T_B} - 1)^{-1}$, i.e. $k_B T_B = \varepsilon / \ln(1 + 1/(\lambda^3 - 1))$, and plot $T_B(\lambda)$.

3. **Pressure from $g(r)$.** From the simulated $g(r)$ at $\rho = 0.7$, $T = 1.5$ compute the configurational contribution to the 2D pressure (replace $4\pi r^2$ with $2\pi r$ and $\frac{\rho}{6 k_B T}$ with $\frac{\rho}{4 k_B T}$ in the virial formula — the dimensional factors change). Compare to the ideal-gas value $\rho k_B T$; comment on its sign.

### Reference

J.-P. Hansen and I. R. McDonald, *Theory of Simple Liquids*, 4th ed. (Academic Press, 2013) — chapters 2 (distribution functions) and 3 (perturbation theory). The standard text on everything above.
