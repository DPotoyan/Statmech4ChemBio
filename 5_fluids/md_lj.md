---
kernelspec:
  name: python3
  display_name: Python 3
---

# MD and MC simulations of fluids

[Slides for this lecture](https://dpotoyan.github.io/Statmech4ChemBio/slides/5_fluids/md_lj.html)

:::{admonition} **What you will learn**

- **Molecular dynamics** of a fluid: solve Newton's equations of motion for many interacting particles.
- **Periodic boundary conditions** let a hundred particles stand in for a bulk fluid, and the **minimum image convention** tells us which copy of a neighbor to use.
- The **velocity Verlet** integrator, a thermalization phase with **velocity rescaling**, and a constant-energy production phase.
- How to read a trajectory: energies, temperature, the **pressure** from the virial, the **radial distribution function** $g(r)$, and the **diffusion coefficient** from the mean squared displacement.
- **Metropolis Monte Carlo** on the same fluid gives the same structure and thermodynamics, but no dynamics.

:::

## The Lennard-Jones fluid

The standard model of a simple liquid such as argon is a collection of $N$ point particles that interact in pairs through the **Lennard-Jones (LJ)** potential

$$
u(r) = 4\varepsilon \left[ \left(\frac{\sigma}{r}\right)^{12} - \left(\frac{\sigma}{r}\right)^{6} \right]
$$

- The $r^{-12}$ term is the steep repulsion of overlapping electron clouds; the $r^{-6}$ term is the dispersion attraction.
- The potential crosses zero at $r = \sigma$ and has its minimum, of depth $\varepsilon$, at $r = 2^{1/6}\sigma \approx 1.12\,\sigma$.

### Reduced units

All simulations on this page use **reduced units**: lengths in $\sigma$, energies in $\varepsilon$, masses in $m$. Every other unit follows:

| Quantity | Reduced form | Argon ($\sigma = 3.405$ Å, $\varepsilon/k_B = 119.8$ K) |
|:---|:---|:---|
| Temperature | $T^* = k_B T/\varepsilon$ | $T^* = 1$ is 120 K |
| Density | $\rho^* = \rho\sigma^3$ | $\rho^* = 0.88$ is 1.48 g/cm³ |
| Time | $t^* = t/\tau$, with $\tau = \sigma\sqrt{m/\varepsilon}$ | $\tau = 2.16$ ps |
| Pressure | $P^* = P\sigma^3/\varepsilon$ | $P^* = 1$ is 419 bar |

In these units the potential is simply $u(r) = 4\,(r^{-12} - r^{-6})$, and one simulation describes every LJ substance at the corresponding state. We drop the stars from here on.

### The cutoff

The potential decays quickly, so the sum over pairs is **cut off** at a radius $r_c$ (here $r_c \approx 2.5$): pairs farther apart are ignored. We use the plain truncated potential, without a shift. Two consequences come back later on this page: the energy and pressure miss a small, known **tail** contribution, and the energy has a small jump every time a pair crosses $r_c$.

### Periodic boundary conditions

A hundred particles in a box with walls would be mostly surface. To simulate a piece of **bulk** fluid we surround the box with periodic copies of itself: a particle that leaves through one face re-enters through the opposite one.

:::{figure} ./figs/pbc1.png
:width: 60%
:align: center

Periodic boundary conditions: the simulation box (center) is surrounded by copies of itself, so there are no walls and no surface.
:::

With copies everywhere, the distance between two particles is ambiguous: particle $j$ and every one of its images are candidates. The **minimum image convention** picks the closest one.

:::{figure} ./figs/pbc2.png
:width: 60%
:align: center

Minimum image convention: each particle interacts with the closest image of every other particle. The cutoff sphere must fit inside the box.
:::

For a cubic box of side $L$ the closest image is found component by component, by folding each separation into the interval $[-L/2, L/2)$. A particle must never interact with two images of the same neighbor, which limits the cutoff:

$$
r_c \le \frac{L}{2}
$$

## Molecular dynamics of the LJ fluid

### The algorithm

Particles start on a **face-centered cubic (FCC)** lattice, which guarantees that no two of them overlap, with random velocities. They are then moved with the **velocity Verlet** algorithm, the same integrator as in the [previous lecture](Intro2MD.md).

:::{admonition} **Velocity Verlet algorithm**
:class: tip

**1. Evaluate the initial force from the current position:**

$$
F_t = -\frac{\partial U(r)}{\partial r} \Bigg|_{r(t)}
$$

**2. Update the position:**

$$
r_{t+\Delta t} = r_t + v_t \Delta t + \frac{F_t}{2m} \Delta t^2
$$

**3. Partially update the velocity:**

$$
v_{t+\Delta t/2} = v_t + \frac{F_t}{2m} \Delta t
$$

**4. Evaluate the force at the new position:**

$$
F_{t+\Delta t} = -\frac{\partial U(r)}{\partial r} \Bigg|_{r(t+\Delta t)}
$$

**5. Complete the velocity update:**

$$
v_{t+\Delta t} = v_{t+\Delta t/2} + \frac{F_{t+\Delta t}}{2m} \Delta t
$$

:::

The force of step 4 is the force of step 1 of the next time step, so the forces are evaluated **once** per step and keeps them. The force evaluation is the expensive part of MD: it visits all $N(N-1)/2$ pairs.

### What goes into one step

Three ingredients define the simulation, and none of them depends on how it is programmed:

- **The pair force.** From $u(r) = 4(r^{-12} - r^{-6})$ the force on particle $i$ from particle $j$ is $\mathbf{F}_{ij} = 24\,(2 r^{-14} - r^{-8})\,\mathbf{r}_{ij}$ for $r < r_c$ and zero beyond.
- **The minimum image.** Each component of $\mathbf{r}_{ij}$ is replaced by $r - L\,\mathrm{round}(r/L)$, so every particle interacts with the nearest periodic copy of every other.
- **The sums that are accumulated.** The same pass over the pairs gives the potential energy $U = \sum_{i<j} u(r_{ij})$, the virial $W = \sum_{i<j} \mathbf{F}_{ij}\cdot\mathbf{r}_{ij}$ and a histogram of the pair distances. The kinetic energy comes from the velocities.


```{code-cell} python
:tags: [hide-input]
import numpy as np
import matplotlib.pyplot as plt


class LJBase:
    '''Cubic box of N = 4 * N_cell**3 LJ particles on an FCC lattice
    with periodic boundary conditions and minimum-image pair distances.
    Shared geometry/state for the MD and MC subclasses below.'''

    def __init__(self, rho=0.88, N_cell=3, T=1.0, rcut=2.5, seed=0):
        self.N = 4 * N_cell**3
        self.rho = rho
        self.L = (self.N / rho) ** (1 / 3)
        self.T = T
        self.rcut = min(rcut, self.L / 2)             # minimum image requires rcut <= L/2
        self.rcut_sq = self.rcut ** 2
        self.rng = np.random.default_rng(seed)

        # FCC lattice: 4-atom basis replicated N_cell**3 times
        base = np.array([[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]])
        pos = np.array([b + [i, j, k]
                        for i in range(N_cell)
                        for j in range(N_cell)
                        for k in range(N_cell)
                        for b in base])
        self.pos = pos * (self.L / N_cell)

        # All N(N-1)/2 unique pair indices, built once
        self.I, self.J = np.triu_indices(self.N, k=1)

    def minimum_image(self, r_vec):
        return (r_vec + self.L / 2) % self.L - self.L / 2

    def pair_histogram(self, n_bins=50):
        '''Histogram of all pair distances up to L/2, the raw data for g(r).'''
        r_vec = self.minimum_image(self.pos[self.I] - self.pos[self.J])
        r = np.sqrt(np.sum(r_vec ** 2, axis=1))
        hist, _ = np.histogram(r, bins=n_bins, range=(0, self.L / 2))
        return hist

    def g_of_r(self, hist):
        '''Convert an averaged pair-distance histogram into g(r).
        Each unordered pair (i<j) is counted once, hence the factor of 2.'''
        edges = np.linspace(0, self.L / 2, len(hist) + 1)
        r = 0.5 * (edges[:-1] + edges[1:])            # bin centers
        shell_volumes = 4 * np.pi * r**2 * (edges[1] - edges[0])
        return r, 2.0 * hist / (self.N * self.rho * shell_volumes)


class LJSystem(LJBase):
    '''Lennard-Jones fluid integrated with velocity Verlet (NVE, or NVT by rescaling).'''

    def __init__(self, rho=0.88, N_cell=3, T=1.0, rcut=2.5, seed=0):
        super().__init__(rho, N_cell, T, rcut, seed)
        self.T_target = T
        self.vel = np.sqrt(T) * self.rng.standard_normal((self.N, 3))
        self.vel -= np.mean(self.vel, axis=0)         # zero total momentum
        self.dof = 3 * self.N - 3                     # ... which removes 3 degrees of freedom
        self.forces, self.U, self.W = self.compute_forces()

    def compute_forces(self):
        r_vec = self.minimum_image(self.pos[self.I] - self.pos[self.J])
        r_sq = np.sum(r_vec ** 2, axis=1)

        mask = r_sq < self.rcut_sq
        r_vec = r_vec[mask]
        r_sq = r_sq[mask]

        r2_inv = 1.0 / r_sq
        r6_inv = r2_inv ** 3

        # f_over_r * r_vec = vector force.  f_over_r = -(1/r) dU/dr for LJ:
        #   dU/dr = -24/r * (2/r^12 - 1/r^6)  =>  f_over_r = 48/r^2 (1/r^12 - 1/(2 r^6))
        f_over_r = 48 * r6_inv * (r6_inv - 0.5) * r2_inv
        F_ij = f_over_r[:, None] * r_vec

        forces = np.zeros_like(self.pos)
        np.add.at(forces, self.I[mask],  F_ij)        # scatter pair forces (Newton's 3rd law)
        np.add.at(forces, self.J[mask], -F_ij)

        U = 4 * np.sum(r6_inv * (r6_inv - 1))         # potential energy
        W = np.sum(F_ij * r_vec)                      # virial sum; the pressure is built from it below
        return forces, U, W

    def integrate(self, dt):
        '''One velocity Verlet step. The forces at the start of the step
        are the ones stored at the end of the previous step.'''
        self.vel += 0.5 * dt * self.forces
        self.pos = (self.pos + dt * self.vel) % self.L
        self.forces, self.U, self.W = self.compute_forces()
        self.vel += 0.5 * dt * self.forces
        return 0.5 * np.sum(self.vel ** 2)            # kinetic energy

    def rescale_velocities(self, kin):
        '''Velocity rescaling: multiply all velocities by one factor
        so that the kinetic temperature equals the target exactly.'''
        self.vel *= np.sqrt(self.dof * self.T_target / (2 * kin))

    def simulate(self, dt=0.005, nsteps=5000, freq_out=50, n_thermalize=1000):
        kins, pots, virs, hists = [], [], [], []
        for step in range(nsteps):
            kin = self.integrate(dt)
            if step < n_thermalize:
                self.rescale_velocities(kin)
            if step % freq_out == 0:
                kins.append(kin); pots.append(self.U); virs.append(self.W)
                if step >= n_thermalize:              # structure from the production phase only
                    hists.append(self.pair_histogram())
        return np.array(kins), np.array(pots), np.array(virs), np.mean(hists, axis=0)
```

### Thermalize, then produce

We simulate $N = 108$ particles at $\rho = 0.88$ and $T = 1.0$, a dense liquid not far above the triple point. The run has two phases:

- **Thermalization** (first 2000 steps): after every step the velocities are rescaled to the target temperature. The lattice melts, and the heat this requires is supplied by the rescaling.
- **Production** (the remaining 10000 steps): no rescaling. The system evolves at constant energy (NVE), and this is the part we analyze.

The time step $\Delta t = 0.005$ is about 10 fs for argon, so the production phase covers 50 time units, roughly 100 ps.

```{code-cell} python
:tags: [hide-input]
dt, freq_out, n_thermalize = 0.005, 50, 2000

lj = LJSystem(rho=0.88, N_cell=3, T=1.0, seed=8)
kins, pots, virs, hist_md = lj.simulate(dt=dt, nsteps=12000, freq_out=freq_out, n_thermalize=n_thermalize)

print(f'N = {lj.N},  L = {lj.L:.3f},  cutoff = {lj.rcut:.3f}  (L/2 = {lj.L/2:.3f})')
```

Note the cutoff: the box is slightly too small for $r_c = 2.5$, so it is reduced to $L/2$, the largest value the minimum image convention allows.

Plotting the energies and the temperature as time series is the first thing to do for *any* MD run. It tells you whether the system equilibrated, whether energy is conserved during production, and whether the temperature is the one you asked for. The instantaneous temperature follows from the kinetic energy through equipartition:

$$
T(t) = \frac{2\, K(t)}{(3N - 3)\, k_B}
$$

The count of degrees of freedom is $3N - 3$ and not $3N$ because the total momentum is fixed at zero.

```{code-cell} python
:tags: [hide-input]
# fig: lj_diagnostics
# Time series of the saved frames: each frame is freq_out integrator steps
t_ax = np.arange(len(kins)) * freq_out * dt
T_traj = 2.0 * kins / lj.dof
E_total = kins + pots
prod = t_ax >= n_thermalize * dt                      # production frames

fig, axes = plt.subplots(2, 2, figsize=(11, 6), sharex=True)
axes[0, 0].plot(t_ax, kins / lj.N,    color='crimson',   lw=1.2);  axes[0, 0].set_ylabel('Kinetic energy / N')
axes[0, 1].plot(t_ax, pots / lj.N,    color='steelblue', lw=1.2);  axes[0, 1].set_ylabel('Potential energy / N')
axes[1, 0].plot(t_ax, E_total / lj.N, color='black',     lw=1.2);  axes[1, 0].set_ylabel('Total energy / N')
axes[1, 1].plot(t_ax, T_traj,         color='goldenrod', lw=1.2)
axes[1, 1].axhline(lj.T_target, color='k', ls='--', lw=0.8, label=f'$T_{{\\rm target}} = {lj.T_target}$')
axes[1, 1].set_ylabel('Temperature')
axes[1, 1].legend()

for ax in axes.ravel():
    ax.axvspan(0, n_thermalize * dt, color='gray', alpha=0.15)   # velocity rescaling is on
    ax.grid(True, ls=':', alpha=0.5)
for ax in axes[1]:
    ax.set_xlabel('time (LJ units)')
fig.suptitle('Thermalization with velocity rescaling (gray band), then NVE production', y=1.0)
fig.tight_layout()
plt.show()

E_prod = E_total[prod] / lj.N
print(f'production: E/N = {E_prod.mean():.4f}, standard deviation {E_prod.std():.4f}')
print(f'            <T> = {T_traj[prod].mean():.3f}, standard deviation {T_traj[prod].std():.3f}')
```

Three things to read off the figure:

- **Melting.** During the gray band the potential energy climbs from its lattice value as the crystal melts. The kinetic energy is pinned by the rescaling, so the total energy climbs with it: rescaling does not conserve energy, it is a heat bath.
- **Energy conservation.** Once rescaling stops, the total energy stays constant to better than one part in a thousand. That is the signature of a symplectic integrator with a sensible time step. The small remaining noise is mostly not integration error: the forces we use belong to a potential that is continuous at $r_c$, while the energy we *record* is that of the truncated potential, which jumps by $|u(r_c)| \approx 0.017$ every time a pair crosses the cutoff. Shifting the potential by $u(r_c)$ removes these jumps (see the Problems).
- **Temperature.** In the production phase nothing holds the temperature. It fluctuates, with a relative size of order $1/\sqrt{N}$; the fluctuations are *smaller* than the canonical value $\sqrt{2/3N} \approx 0.08$, because at fixed total energy the kinetic energy can only fluctuate against the potential energy.
- **The average temperature is near the target, not on it.** Switching off the rescaling freezes the total energy at whatever value it had at that instant, and the potential energy was in the middle of a fluctuation. For 108 particles this leaves the production temperature within a few percent of the target: repeating this run with eight different seeds gave averages between 0.95 and 1.07. To hold a temperature exactly you need a thermostat that stays on (see the Problems).

### Structure: the radial distribution function

The pair-distance histograms collected during production give $g(r)$, the local density at distance $r$ from a particle relative to the mean density (see [the lecture on fluids](Intro2Fluids.md)):

$$
g(r) = \frac{2\,\langle n_{\text{pair}}(r) \rangle}{N \rho \, 4\pi r^2\, dr}
$$

where $\langle n_{\text{pair}}(r)\rangle$ is the average number of pairs with separation in $[r, r + dr]$. With periodic boundaries, distances are only meaningful up to $L/2$.

```{code-cell} python
:tags: [hide-input]
# fig: lj_gr_md
r_md, g_md = lj.g_of_r(hist_md)

fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(r_md, g_md, '-o', ms=3, color='steelblue')
ax.axhline(1, color='k', lw=0.5)
ax.set(xlabel='$r$', ylabel='$g(r)$', title=fr'MD: $g(r)$ of the LJ liquid at $\rho = {lj.rho}$, $T = {lj.T_target}$')
ax.grid(True, ls=':', alpha=0.5)
fig.tight_layout()
plt.show()
```

This is the $g(r)$ of a liquid: no particles inside the core, a sharp first shell of neighbors near $r \approx 1.1$, a weaker second shell near $r \approx 2.1$, and a decay towards 1. The sharp lattice peaks of the starting FCC crystal are gone.

### Pressure from the virial

The pass over the pairs also gave the **virial sum** $W = \sum_{i<j} \mathbf{F}_{ij}\cdot\mathbf{r}_{ij}$. It is not a pressure yet. The pressure is the ideal-gas term plus the virial contribution:

$$
P = \rho k_B T + \frac{\langle W \rangle}{3V}
$$

The cutoff leaves out the attraction of all particles beyond $r_c$. Assuming $g(r) = 1$ out there gives the standard **tail corrections**

$$
\frac{U_{\text{tail}}}{N} = \frac{8}{3}\pi\rho\left[\frac{1}{3 r_c^{9}} - \frac{1}{r_c^{3}}\right], \qquad
P_{\text{tail}} = \frac{16}{3}\pi\rho^2\left[\frac{2}{3 r_c^{9}} - \frac{1}{r_c^{3}}\right]
$$

Both are negative, and with a cutoff this short neither is small.

```{code-cell} python
:tags: [hide-input]
def tail_corrections(rho, rc):
    '''Energy per particle and pressure contributed by pairs beyond the cutoff, assuming g(r) = 1.'''
    u_tail = (8 / 3) * np.pi * rho * (1 / (3 * rc**9) - 1 / rc**3)
    p_tail = (16 / 3) * np.pi * rho**2 * (2 / (3 * rc**9) - 1 / rc**3)
    return u_tail, p_tail


def mean_and_error(x, n_blocks=5):
    '''Mean and its standard error from block averages (frames are correlated).'''
    blocks = np.array_split(np.asarray(x), n_blocks)
    means = np.array([b.mean() for b in blocks])
    return means.mean(), means.std(ddof=1) / np.sqrt(n_blocks)


V = lj.L ** 3
P_traj = lj.rho * T_traj + virs / (3 * V)
u_tail, p_tail = tail_corrections(lj.rho, lj.rcut)

T_md, dT_md = mean_and_error(T_traj[prod])
U_md, dU_md = mean_and_error(pots[prod] / lj.N)
P_md, dP_md = mean_and_error(P_traj[prod])

print(f'MD production averages (rho = {lj.rho}):')
print(f'  T   = {T_md:.3f} +- {dT_md:.3f}')
print(f'  U/N = {U_md:.3f} +- {dU_md:.3f}    with tail correction: {U_md + u_tail:.3f}')
print(f'  P   = {P_md:.2f} +- {dP_md:.2f}      with tail correction: {P_md + p_tail:.2f}')
```

The pressure is positive and large: at this density and temperature the liquid is strongly compressed (one reduced unit is about 420 bar for argon). With the tail corrections added, the numbers can be compared with the equation of state of the full Lennard-Jones fluid, for example the fit of Johnson, Zollweg and Gubbins listed in the references or the [NIST benchmark tables](https://mmlapps.nist.gov/srs/LJ_PURE/index.htm). Expect agreement at the level of a few percent: 108 particles and a cutoff of half the box are both small.

## Watching the fluid melt

A second, shorter run at a lower density, $\rho = 0.7$, records the positions as it goes. We save two things: a few snapshots of the box, and the **unwrapped** trajectory, in which a particle that leaves through one face is *not* folded back. The unwrapped positions are needed for diffusion below.

```{code-cell} python
:tags: [hide-input]
lj2 = LJSystem(rho=0.7, N_cell=3, T=1.0, seed=3)
n_therm2, n_prod2, save_every = 1000, 4000, 10

snapshots = {0: lj2.pos.copy()}                       # step -> wrapped positions
unwrapped = lj2.pos.copy()
prev_wrapped = lj2.pos.copy()
unwrapped_traj = []

for step in range(1, n_therm2 + n_prod2 + 1):
    kin = lj2.integrate(dt)
    if step <= n_therm2:
        lj2.rescale_velocities(kin)
    # displacement of this step, with the jump across the box removed
    delta = lj2.pos - prev_wrapped
    delta -= lj2.L * np.round(delta / lj2.L)
    unwrapped += delta
    prev_wrapped = lj2.pos.copy()
    if step in (30, n_therm2 + n_prod2):
        snapshots[step] = lj2.pos.copy()
    if step > n_therm2 and step % save_every == 0:
        unwrapped_traj.append(unwrapped.copy())

unwrapped_traj = np.array(unwrapped_traj)             # (frames, N, 3), production only
```

```{code-cell} python
:tags: [hide-input]
# fig: lj_snapshots
fig = plt.figure(figsize=(11, 3.9))
labels = ['FCC lattice', 'lattice breaking up', 'liquid']
for k, (step, pos) in enumerate(snapshots.items()):
    ax = fig.add_subplot(1, 3, k + 1, projection='3d')
    ax.scatter(pos[:, 0], pos[:, 1], pos[:, 2], s=45, c=pos[:, 1], cmap='viridis',
               edgecolors='k', linewidths=0.4, alpha=0.9)
    ax.set_xlim(0, lj2.L); ax.set_ylim(0, lj2.L); ax.set_zlim(0, lj2.L)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=14, azim=-80)
    ax.set_title(f'{labels[k]}  ($t = {step * dt:g}$)', fontsize=11)
fig.suptitle(fr'The periodic box at $\rho = {lj2.rho}$, $T = {lj2.T_target}$; color marks depth', y=1.0)
fig.tight_layout()
plt.show()
```

After 30 steps the rows of the lattice are distorted but still recognizable; by the end they are gone. Each panel is the full $L \times L \times L$ box; a particle that crosses a face reappears on the opposite one.

The same melting can be watched live. The widget below runs a small two-dimensional Lennard-Jones system with the same velocity Verlet integrator and periodic boundaries; press **crystal**, then raise the temperature, and watch the peaks of $g(r)$ wash out as the lattice melts.

```{anywidget} ../widgets/lj_fluid.mjs
{"T": 0.4, "rho": 0.9, "N": 64}
```

## Diffusion from the mean squared displacement

In a liquid, particles wander. The **mean squared displacement** (MSD) of the unwrapped trajectories has two regimes:

$$
\big\langle |\mathbf{r}(t) - \mathbf{r}(0)|^2 \big\rangle \approx
\begin{cases}
\dfrac{3 k_B T}{m}\, t^2 & \text{short times: free (ballistic) flight} \\[2ex]
6 D\, t & \text{long times: diffusion}
\end{cases}
$$

Before its first collisions a particle flies straight with its thermal velocity, so the MSD grows as $t^2$. After many collisions it performs a random walk, the MSD grows linearly, and the slope defines the **self-diffusion coefficient** $D$ (the Einstein relation). This is one of the most important observables MD gives you, and one MC cannot give, because MC has no real time.

To improve the statistics we average not only over particles but over all **time origins**: every saved frame serves as $t = 0$.

```{code-cell} python
:tags: [hide-input]
def mean_squared_displacement(traj, max_lag):
    '''MSD for lags 1..max_lag-1 frames, averaged over particles and time origins.'''
    return np.array([np.mean(np.sum((traj[lag:] - traj[:-lag]) ** 2, axis=-1))
                     for lag in range(1, max_lag)])


max_lag = len(unwrapped_traj) // 2
msd = mean_squared_displacement(unwrapped_traj, max_lag)
t_msd = np.arange(1, max_lag) * save_every * dt

# Linear fit in the diffusive regime only
fit = (t_msd > 2) & (t_msd < 8)
slope, intercept = np.polyfit(t_msd[fit], msd[fit], 1)
D = slope / 6.0                                       # Einstein relation in 3D
print(f'Self-diffusion coefficient D = {D:.3f} (LJ units)')
```

```{code-cell} python
:tags: [hide-input]
# fig: lj_msd
fig, axes = plt.subplots(1, 2, figsize=(11, 4))

axes[0].plot(t_msd, msd, color='steelblue', lw=2, label=r'$\langle |\mathbf{r}(t) - \mathbf{r}(0)|^2\rangle$')
axes[0].plot(t_msd[fit], slope * t_msd[fit] + intercept, 'r--', lw=1.5, label=fr'linear fit, $D = {D:.3f}$')
axes[0].set(xlabel='time (LJ units)', ylabel='MSD', title=fr'MSD at $\rho={lj2.rho}$, $T={lj2.T_target}$')
axes[0].legend()

axes[1].loglog(t_msd, msd, color='steelblue', lw=2, label='MSD')
t_short = t_msd[t_msd < 0.4]
axes[1].loglog(t_short, 3 * lj2.T_target * t_short**2, 'k:', lw=1.5, label=r'ballistic, $3 k_B T\, t^2/m$')
t_long = t_msd[t_msd > 0.6]
axes[1].loglog(t_long, 6 * D * t_long, 'r--', lw=1.5, label=r'diffusive, $6Dt$')
axes[1].set(xlabel='time (LJ units)', ylabel='MSD', title='Same data, log-log axes')
axes[1].legend()

for ax in axes:
    ax.grid(True, ls=':', alpha=0.5, which='both')
fig.tight_layout()
plt.show()
```

On the log-log axes the two regimes are two straight lines of slope 2 and slope 1. The crossover happens at $t \approx 0.2$, when the particle has moved a fraction of its own diameter and starts to feel the cage of its neighbors. For argon, $D = 0.1\,\sigma^2/\tau$ is about $5 \times 10^{-5}$ cm²/s, the right order of magnitude for a simple liquid. A system of 108 particles underestimates $D$ somewhat: diffusion coefficients computed with periodic boundaries grow with the box size.

## Monte Carlo of the same fluid

Recall the Metropolis rule from the [Ising lecture](../4_ising/02_MCMC.md) and from the 2D LJ fluid in [Statistical mechanics of fluids](Intro2Fluids.md): pick a particle, propose a small random displacement, and accept it with probability

$$
P_\text{accept} = \min\!\left(1,\ e^{-\beta \Delta E}\right)
$$

No forces, no velocities, no time step. Moving one particle changes only its own $N - 1$ pair energies, so one trial move is cheap. The maximum displacement $\delta_{\max}$ is the tuning knob: too small and every move is accepted but goes nowhere, too large and nearly every move is rejected.

```{code-cell} python
:tags: [hide-input]
class LJ_MC_System(LJBase):
    '''Lennard-Jones fluid sampled with Metropolis Monte Carlo.'''

    def __init__(self, rho=0.88, N_cell=3, T=1.0, rcut=2.5, seed=0):
        super().__init__(rho, N_cell, T, rcut, seed)
        self.beta = 1.0 / T
        self.n_trial = 0
        self.n_accept = 0

    def total_energy(self):
        '''Potential energy and virial sum of the whole configuration.'''
        r_vec = self.minimum_image(self.pos[self.I] - self.pos[self.J])
        r_sq = np.sum(r_vec ** 2, axis=1)
        r6_inv = (1.0 / r_sq[r_sq < self.rcut_sq]) ** 3
        return 4 * np.sum(r6_inv * (r6_inv - 1)), 48 * np.sum(r6_inv * (r6_inv - 0.5))

    def particle_energy(self, idx):
        rij = self.minimum_image(self.pos[idx] - self.pos)
        r_sq = np.sum(rij ** 2, axis=1)
        mask = (r_sq < self.rcut_sq) & (r_sq > 0)     # exclude self
        r6_inv = (1.0 / r_sq[mask]) ** 3
        return 4 * np.sum(r6_inv * (r6_inv - 1))

    def mc_move(self, max_disp=0.1):
        idx = self.rng.integers(self.N)
        old_pos = self.pos[idx].copy()
        old_e = self.particle_energy(idx)

        self.pos[idx] = (old_pos + (self.rng.random(3) - 0.5) * 2 * max_disp) % self.L
        new_e = self.particle_energy(idx)

        self.n_trial += 1
        if self.rng.random() < np.exp(-self.beta * (new_e - old_e)):
            self.n_accept += 1                        # accept
        else:
            self.pos[idx] = old_pos                   # reject

    def simulate(self, nsteps=50000, freq_out=500, max_disp=0.1):
        energies, virs, hists = [], [], []
        for step in range(nsteps):
            self.mc_move(max_disp=max_disp)
            if step % freq_out == 0:
                U, W = self.total_energy()
                energies.append(U); virs.append(W)
                hists.append(self.pair_histogram())
        return np.array(energies), np.array(virs), np.mean(hists, axis=0)
```

### MD and MC sample the same ensemble

We run MC at the same state point as the first MD run: the same density, $\rho = 0.88$, and the temperature that the MD production phase *actually had*, which was printed above. MC takes the temperature as an input, so matching it is free. One practical point: the chain is started from the last configuration of the MD run, which is already a liquid. Started from the FCC lattice, single-particle moves need more than a thousand sweeps (one sweep is $N$ trial moves) to melt this small crystal, and everything measured before that describes a half-melted solid.

```{code-cell} python
:tags: [hide-input]
lj_mc = LJ_MC_System(rho=0.88, N_cell=3, T=T_md, seed=3)   # T_md: measured MD temperature
lj_mc.pos = lj.pos.copy()                             # start from the equilibrated MD liquid

energies, virs_mc, hist_mc = lj_mc.simulate(nsteps=200000, freq_out=200, max_disp=0.1)

U_mc, dU_mc = mean_and_error(energies / lj_mc.N)
P_mc, dP_mc = mean_and_error(lj_mc.rho * lj_mc.T + virs_mc / (3 * lj_mc.L ** 3))

print(f'MC: {lj_mc.n_trial // lj_mc.N} sweeps, acceptance rate {lj_mc.n_accept / lj_mc.n_trial:.2f}')
print()
print('            T               U/N               P')
print(f'MD    {T_md:.3f} +- {dT_md:.3f}   {U_md:.3f} +- {dU_md:.3f}   {P_md:.2f} +- {dP_md:.2f}')
print(f'MC    {lj_mc.T:.3f} (input)     {U_mc:.3f} +- {dU_mc:.3f}   {P_mc:.2f} +- {dP_mc:.2f}')
```

```{code-cell} python
:tags: [hide-input]
# fig: lj_gr_md_mc
r_mc, g_mc = lj_mc.g_of_r(hist_mc)

fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(r_md, g_md, '-', lw=2, color='steelblue', label='MD (time average)')
ax.plot(r_mc, g_mc, 'o', ms=4, mfc='none', color='crimson', label='MC (chain average)')
ax.axhline(1, color='k', lw=0.5)
ax.set(xlabel='$r$', ylabel='$g(r)$', title=fr'Same state point, two methods: $\rho = {lj.rho}$, $T = {T_md:.2f}$')
ax.legend()
ax.grid(True, ls=':', alpha=0.5)
fig.tight_layout()
plt.show()
```

The two $g(r)$ curves fall on top of each other, and the energy and pressure agree within the statistical scatter of runs this short: a few hundredths in $U/N$ and a tenth or two in $P$. The agreement is not exact for two reasons. The runs are short, and block-averaged error bars from five blocks are themselves rough estimates. And the ensembles differ: MC samples the canonical ensemble, MD the microcanonical one, and for only 108 particles their averages differ by terms of order $1/N$. With a bit under half of the moves accepted, the displacement $\delta_{\max} = 0.1$ is in the useful range.

### Tagged particle: MD trajectory and MC walk

Both methods sample the same equilibrium distribution, but the *history* of a single particle looks completely different. In MD every step is a slice of physical time: the particle has inertia, flies, collides, and diffuses. In MC every step is a random trial move accepted or rejected by the Metropolis rule: the path is a random walk with no inertia and no clock.

Tracking the unwrapped $x$-coordinate of particle 0 in both makes the contrast visible. Both runs are at $\rho = 0.7$, $T = 1.0$.

```{code-cell} python
:tags: [hide-input]
def mc_sweep(system, max_disp=0.1):
    '''One sweep = N attempted single-particle moves.'''
    for _ in range(system.N):
        system.mc_move(max_disp=max_disp)


lj_mc_track = LJ_MC_System(rho=0.7, N_cell=3, T=1.0, seed=4)
lj_mc_track.pos = lj2.pos.copy()                      # start from the MD liquid at the same density
n_sweeps_mc = 200

mc_unwrapped = lj_mc_track.pos[0, 0]
prev_x = lj_mc_track.pos[0, 0]
mc_traj_x = [mc_unwrapped]
for s in range(n_sweeps_mc):
    mc_sweep(lj_mc_track, max_disp=0.15)
    cur_x = lj_mc_track.pos[0, 0]
    delta = cur_x - prev_x
    delta -= lj_mc_track.L * round(delta / lj_mc_track.L)   # unwrap PBC
    mc_unwrapped += delta
    prev_x = cur_x
    mc_traj_x.append(mc_unwrapped)
mc_traj_x = np.array(mc_traj_x)
```

```{code-cell} python
:tags: [hide-input]
# fig: lj_tagged
md_traj_x = unwrapped_traj[:, 0, 0]
t_md_axis = np.arange(len(md_traj_x)) * save_every * dt

fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
axes[0].plot(t_md_axis, md_traj_x - md_traj_x[0], color='steelblue', lw=1.2)
axes[0].set(xlabel='time (LJ units)', ylabel='$x - x_0$ of the tagged particle',
            title='MD: smooth trajectory in real time')
axes[1].plot(np.arange(len(mc_traj_x)), mc_traj_x - mc_traj_x[0], color='crimson', lw=1.2)
axes[1].set(xlabel='MC sweep', title='MC: random walk, no real time')
for ax in axes:
    ax.grid(True, ls=':', alpha=0.5)
fig.tight_layout()
plt.show()
```

The MD curve is smooth, because the velocity is continuous. The MC curve is a staircase: the particle sits still until one of its trial moves is accepted, then jumps. Its horizontal axis counts sweeps, not time, so there is no way to convert its spreading into a diffusion coefficient.

### Monte Carlo and molecular dynamics compared

| Monte Carlo (MC) | Molecular dynamics (MD) |
|:---|:---|
| A chain of configurations, with no real time | A trajectory in real time |
| Samples the canonical ensemble by construction: $T$ is an input | Samples the microcanonical ensemble: $T$ is measured, and a thermostat is needed for NVT |
| Nothing is conserved along the chain | Energy and momentum are conserved once rescaling stops |
| Needs only energies | Needs forces and an integrator |
| Static properties such as $g(r)$, $U$, $P$; any move that satisfies detailed balance is allowed | Static properties and dynamics: diffusion, viscosity, relaxation times |

## Forces from the energy alone

The LJ force above was derived analytically from the potential. For a complicated energy function this is laborious, and it is not necessary: **automatic differentiation** computes exact derivatives of any function that can be evaluated, at a cost comparable to evaluating the function itself. Given only $U(\mathbf{r}^N; \theta)$ it supplies the forces $-\partial U/\partial \mathbf{r}_i$, the pressure through $\partial U/\partial V$, and the sensitivities $\partial \langle A \rangle / \partial \theta$ of averages to the parameters of the model. This is the basis of *differentiable simulation* and of the machine-learned potentials of the [last module](../7_inference/intro.md).


## Takeaways

- **A hundred particles can stand in for a bulk fluid.** Periodic boundaries remove the surface, the minimum image convention defines distances, and the cutoff must not exceed $L/2$.
- **An MD run has two phases.** Thermalize with a thermostat (here plain velocity rescaling) until the lattice has melted and the temperature is right, then switch it off and collect data at constant energy. Always plot the energies and temperature before analyzing anything.
- **Averages over the trajectory are the thermodynamics.** The kinetic energy gives $T$, the virial gives $P$, the pair-distance histogram gives $g(r)$, and the long-time slope of the mean squared displacement gives $D$.
- **MC and MD agree on everything static.** Same $g(r)$, same energy, same pressure. MC takes $T$ as an input and needs no forces; MD has a clock, so only MD gives diffusion and other dynamical properties.
- **Check that the starting structure is gone.** A crystal can survive a surprisingly long time, especially in MC with local moves. Averages taken before it has melted describe the wrong phase.

## Problems

### MD sim of LJ fluid

1. **Modify the cut-off radius** $r_c$ and observe its effect on pressure and energy.
2. **Remove velocity rescaling** after equilibration and check energy conservation.
3. **Implement a thermostat** (e.g., Andersen, Berendsen) instead of manual rescaling.
4. **Compute the diffusion coefficient** from particle trajectories.
5. **Visualize the particle trajectories** over time (animation!).

### MC sim of LJ fluid

**Vary sim parameters**

6. **Tune the maximum displacement** $\delta_{\max}$ to optimize acceptance rate (~40%-50% is ideal).
7. **Check how $g(r)$** changes when density or temperature changes.
8. **Implement energy cutoffs with shifted potentials** to smooth out the energy at $r_c$.
9. **Try simulating hard spheres** (infinite repulsion at contact).

### Phases of LJ fluid

**Run MD or MC simulations of LJ fluid at several temperatures to identify critical temperature.**

10. At each temperature evaluate heat capacity and RDFs.
11. Plot how energy, heat capacity and RDF change as a function of temperature.
12. Study dependence on sampling efficiency on magnitude of particle displacement.

## References

D. Frenkel and B. Smit, *Understanding Molecular Simulation: From Algorithms to Applications*, 2nd ed. (Academic Press, 2002): chapter 4 on molecular dynamics, chapter 3 on Monte Carlo, and Appendix F on the Lennard-Jones equation of state.

J. K. Johnson, J. A. Zollweg, K. E. Gubbins, *The Lennard-Jones equation of state revisited*, Mol. Phys. **78**, 591 (1993). [doi:10.1080/00268979300100411](https://doi.org/10.1080/00268979300100411)
