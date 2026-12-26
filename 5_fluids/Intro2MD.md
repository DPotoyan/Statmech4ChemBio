---
kernelspec:
  name: python3
  display_name: Python 3
---

# Molecular Dynamics

[Slides for this lecture](https://dpotoyan.github.io/Statmech4ChemBio/slides/5_fluids/Intro2MD.html)

:::{admonition} **What you will learn**

- Why naive **Euler integration** drifts in energy, and why **symplectic** integrators (Verlet, velocity Verlet) do not.
- The **velocity Verlet** algorithm step by step, and how to wrap it as a reusable 1D MD driver.
- How to read MD output: phase-space trajectories, energy conservation, temperature and pressure.
- How to extend MD to **constant-temperature (NVT)** sampling using **Langevin dynamics** and the **BAOAB** splitting integrator.
- How a thermostatted trajectory samples the **Boltzmann distribution** of positions and velocities, and what goes wrong when a barrier is too high to cross.

:::

## What is molecular dynamics?

Molecular dynamics (MD) follows the motion of every particle in a system by solving Newton's equations numerically. Given a potential energy $U(\mathbf{r}^N)$, each particle moves under the force exerted by all the others:

$$
m_i \ddot{\mathbf{r}}_i = \mathbf{F}_i = -\frac{\partial U}{\partial \mathbf{r}_i}, \qquad i = 1, \dots, N.
$$

The output is a **trajectory**: a time-ordered sequence of microstates $(\mathbf{r}^N(t), \mathbf{p}^N(t))$. Averages over a long trajectory estimate the ensemble averages of statistical mechanics, and the time ordering gives access to dynamics as well: diffusion, relaxation, rates.

:::{figure} ./figs/mcmd.png
:width: 45%
:align: center

**MD and MC.** Both methods sample microstates. Molecular dynamics follows the natural motion of the system. Monte Carlo jumps between configurations using rules designed to sample the Boltzmann distribution efficiently, with no notion of time.
:::

### Timescales and length scales

Molecular motion spans many orders of magnitude in time. Bond vibrations take about 10 fs, a water molecule reorients in a few picoseconds, a protein side chain rearranges in nanoseconds, and a conformational transition can take microseconds or longer. The fastest motion sets the time step (about 1 fs), so a microsecond of simulated time costs $10^9$ steps. Brute-force classical MD reaches from picoseconds to microseconds; **enhanced sampling** techniques push beyond that.

:::{figure} ./figs/md-time.png
:width: 80%
:align: center

Time scales of molecular motion, from hydrogen-bond vibrations to conformational transitions of proteins.
:::

### More than Newton's laws

Is MD just Newton's laws applied to big systems? Not quite. A simulation needs three ingredients:

1. a **force field**, a model for the potential energy $U(\mathbf{r}^N)$ of molecules;
2. an **integrator** that advances positions and velocities without accumulating errors over billions of steps;
3. **statistical mechanics**, to turn a trajectory into thermodynamic and kinetic observables.

The 2013 Nobel Prize in Chemistry went to Martin Karplus, Michael Levitt and Arieh Warshel for developing multiscale models of complex chemical systems. Today MD is applied to proteins, polymers, and inorganic and organic materials, and it is used alongside NMR, IR and UV spectroscopy and scattering experiments to interpret their data. The [2013 Nobel lectures by Karplus, Warshel and Levitt](https://www.youtube.com/watch?v=NuaeD9xYBtY) give a first-hand account.

This page builds the second and third ingredients for the simplest possible system, one particle in a 1D potential. The next page applies them to a Lennard-Jones fluid.

## Integrating the equations of motion

### The Euler method

The **Euler method** is the simplest numerical integrator for ordinary differential equations. Write the equations in the standard form

$$
\frac{d \mathbf{y}}{dt} = \mathbf{f}(t, \mathbf{y}),
$$

approximate the derivative by a finite difference,

$$
\frac{d \mathbf{y}}{dt} \approx \frac{\mathbf{y}_{n+1} - \mathbf{y}_n}{\Delta t},
$$

and solve for the next point. This is the **Euler update rule**:

$$
\mathbf{y}_{n+1} = \mathbf{y}_n + \Delta t \, \mathbf{f}(t_n, \mathbf{y}_n).
$$

Integrators that include higher-order terms, the **Runge–Kutta** family (RK2, RK4, ...), are more accurate per step. They are the standard choice for general ODEs, but not for MD: they need several force evaluations per step, and like Euler they do not respect the structure of Hamilton's equations.

**Example: the harmonic oscillator.** With $m = 1$ and $k = 1$ the state vector is $\mathbf{y} = (x, v)$ and

$$
\dot{x} = v, \qquad \dot{v} = -x, \qquad \frac{d \mathbf{y}}{dt} = \mathbf{f}(\mathbf{y}) = \begin{bmatrix} v \\ -x \end{bmatrix}.
$$

The exact solution from $(x, v) = (1, 0)$ is $x = \cos t$, $v = -\sin t$: a circle in phase space with constant energy $E = \tfrac{1}{2}v^2 + \tfrac{1}{2}x^2 = \tfrac{1}{2}$.

```{code-cell} python
:tags: [hide-input]
import numpy as np
import matplotlib.pyplot as plt

def f(y):
    '''Right-hand side for the harmonic oscillator with m = k = 1, y = [x, v].'''
    x, v = y
    return np.array([v, -x])

dt, n_steps = 0.1, 300
y = np.array([1.0, 0.0])                 # initial [x, v]
traj = [y]
for n in range(n_steps):
    y = y + dt * f(y)                    # Euler update
    traj.append(y)

traj = np.array(traj)
t_euler = dt * np.arange(n_steps + 1)
x_euler, v_euler = traj[:, 0], traj[:, 1]
E_euler = 0.5 * v_euler**2 + 0.5 * x_euler**2
```

```{code-cell} python
:tags: [hide-input]
# fig: md_euler
# Euler integration of the harmonic oscillator: phase space, time series and energy
fig, ax = plt.subplots(ncols=3, figsize=(11, 3.4))

theta = np.linspace(0, 2 * np.pi, 200)
ax[0].plot(np.cos(theta), np.sin(theta), 'k--', lw=1, label='exact')
ax[0].plot(x_euler, v_euler, color='crimson', lw=1.2, label='Euler')
ax[0].set(xlabel='$x$', ylabel='$v$', title='Phase space', aspect='equal')
ax[0].legend(loc='upper right', fontsize=8)

ax[1].plot(t_euler, np.cos(t_euler), 'k--', lw=1, label='exact $x(t)$')
ax[1].plot(t_euler, x_euler, color='crimson', lw=1.2, label='Euler $x(t)$')
ax[1].set(xlabel='time', ylabel='$x$', title='Time evolution')
ax[1].legend(loc='upper left', fontsize=8)

ax[2].semilogy(t_euler, E_euler / E_euler[0], color='crimson', lw=1.5, label='Euler')
ax[2].semilogy(t_euler, (1 + dt**2) ** np.arange(n_steps + 1), 'k:', lw=1.5, label=r'$(1 + \Delta t^2)^n$')
ax[2].axhline(1, color='k', ls='--', lw=1)
ax[2].set(xlabel='time', ylabel='$E(t)/E(0)$', title='Energy (should be constant)')
ax[2].legend(fontsize=8)

fig.tight_layout()
plt.show()
```

**The energy is not constant.** The trajectory spirals outward and the energy grows without bound. For the harmonic oscillator this can be worked out exactly: one Euler step gives

$$
x_{n+1}^2 + v_{n+1}^2 = (x_n + \Delta t\, v_n)^2 + (v_n - \Delta t\, x_n)^2 = (1 + \Delta t^2)(x_n^2 + v_n^2),
$$

so the energy is multiplied by $1 + \omega^2 \Delta t^2$ at every step (here $\omega = 1$), and after a time $t = n \Delta t$

$$
E(t) = E(0)\,(1 + \omega^2 \Delta t^2)^{t/\Delta t} \approx E(0)\, e^{\omega^2 \Delta t\, t}.
$$

A smaller time step slows the drift down but never removes it. The reason is geometric. The exact dynamics preserves areas in phase space (Liouville's theorem). The Euler map expands every area by the factor $1 + \omega^2 \Delta t^2$ per step: it is not **symplectic**. The fix is an integrator that respects the Hamiltonian structure, the Verlet family.

### The Verlet algorithm

Expand the position in a Taylor series one step forward and one step backward in time, with $a_t = F_t/m$ the acceleration and $b_t$ the third derivative:

$$
r_{t+\Delta t} = r_t + v_t \Delta t + \frac{1}{2} a_t \Delta t^2 + \frac{1}{6} b_t \Delta t^3 + O(\Delta t^4)
$$

$$
r_{t-\Delta t} = r_t - v_t \Delta t + \frac{1}{2} a_t \Delta t^2 - \frac{1}{6} b_t \Delta t^3 + O(\Delta t^4)
$$

Adding the two expansions cancels every odd power of $\Delta t$, and subtracting them isolates the velocity:

$$
r_{t+\Delta t} = 2 r_t - r_{t-\Delta t} + a_t \Delta t^2 + O(\Delta t^4), \qquad
v_t = \frac{r_{t+\Delta t} - r_{t-\Delta t}}{2 \Delta t} + O(\Delta t^2).
$$

This is the algorithm Loup Verlet introduced to molecular dynamics in 1967.

- The error of one step is $O(\Delta t^4)$ in the position. Over a fixed simulated time the errors of $t/\Delta t$ steps add up to a global error of $O(\Delta t^2)$: Verlet is a second-order method, with a single force evaluation per step.
- The update is symmetric in $t + \Delta t$ and $t - \Delta t$, so the algorithm is **time-reversible**, like Newton's equations.
- Velocities are not needed to move the positions, but they are needed for the kinetic energy and the temperature, and they are only known one step late.
- The update needs the positions at two earlier times, so it cannot start from $(r_0, v_0)$ alone.

### Velocity Verlet

**Velocity Verlet** produces the same positions as Verlet but keeps positions, velocities and forces at the same time, which removes the last two drawbacks. The position update is the Taylor step truncated at second order:

$$
r_{t+\Delta t} = r_t + v_t \Delta t + \frac{F_t}{2m} \Delta t^2.
$$

For the velocity, write the same step backward in time from $t + \Delta t$, $\;r_t = r_{t+\Delta t} - v_{t+\Delta t} \Delta t + \frac{F_{t+\Delta t}}{2m} \Delta t^2$, and add it to the forward step. The positions cancel and what remains is

$$
v_{t+\Delta t} = v_t + \frac{F_t + F_{t+\Delta t}}{2m} \Delta t.
$$

The velocity is advanced with the average of the old and new forces. In a program the velocity update is split in two half steps (kicks) around the position update (drift), so that each step costs one force evaluation.

:::{admonition} **Velocity Verlet algorithm**
:class: tip

Start with $r_t$, $v_t$ and the force $F_t = -\partial U/\partial r$ at $r_t$.

**1. Half kick:** advance the velocity by half a step with the current force

$$
v_{t+\Delta t/2} = v_t + \frac{F_t}{2m} \Delta t
$$

**2. Drift:** advance the position by a full step

$$
r_{t+\Delta t} = r_t + v_{t+\Delta t/2}\, \Delta t
$$

**3. New force:** evaluate the force at the new position

$$
F_{t+\Delta t} = -\frac{\partial U}{\partial r} \Bigg|_{r_{t+\Delta t}}
$$

**4. Half kick:** complete the velocity update with the new force

$$
v_{t+\Delta t} = v_{t+\Delta t/2} + \frac{F_{t+\Delta t}}{2m} \Delta t
$$

:::

Substituting step 1 into step 2 gives back $r_{t+\Delta t} = r_t + v_t \Delta t + \frac{F_t}{2m}\Delta t^2$. Each of the three sub-steps is a shear of phase space, which preserves area exactly, so the whole step is **symplectic** and time-reversible. The energy is not conserved exactly, but its error stays bounded for all time instead of accumulating.

```{code-cell} python
:tags: [hide-input]
def run_md_nve_1d(x, v, dt, t_max, en_force, m=1.0):
    '''Minimal 1D molecular dynamics at constant energy (NVE) with velocity Verlet.

    x, v     : initial position and velocity
    dt       : time step
    t_max    : total simulation time
    en_force : function of x that returns (potential energy, force)
    m        : mass

    Returns arrays of positions, velocities, kinetic and potential energies, one entry per step.
    '''
    pos, vel, KE, PE = [], [], [], []

    pe, F = en_force(x)                  # force at the starting point
    for step in range(int(t_max / dt)):
        v += 0.5 * dt * F / m            # half kick
        x += dt * v                      # drift
        pe, F = en_force(x)              # force at the new position
        v += 0.5 * dt * F / m            # half kick

        pos.append(x)
        vel.append(v)
        KE.append(0.5 * m * v * v)
        PE.append(pe)

    return np.array(pos), np.array(vel), np.array(KE), np.array(PE)
```

### Euler against velocity Verlet: the energy error

To make the contrast quantitative, run both integrators on the same harmonic oscillator, $U = \tfrac{1}{2} k x^2$ with $k = 3$, with the same time step, and plot the relative energy error $|E(t) - E(0)|/E(0)$.

```{code-cell} python
:tags: [hide-input]
def ho_en_force(x, k=3.0):
    '''Harmonic oscillator: returns potential energy and force.'''
    return 0.5 * k * x**2, -k * x

def run_euler_1d(x, v, dt, t_max, en_force, m=1.0):
    '''Forward Euler with the same interface as run_md_nve_1d.'''
    pos, vel, KE, PE = [], [], [], []
    for step in range(int(t_max / dt)):
        pe, F = en_force(x)
        x, v = x + dt * v, v + dt * F / m          # both updates use the old state
        pe, F = en_force(x)
        pos.append(x)
        vel.append(v)
        KE.append(0.5 * m * v * v)
        PE.append(pe)
    return np.array(pos), np.array(vel), np.array(KE), np.array(PE)

k, x0, v0 = 3.0, 1.0, 0.0
omega = np.sqrt(k)
dt_cmp, t_max_cmp = 0.05, 50.0

pE, vE, KEe, PEe = run_euler_1d(x0, v0, dt_cmp, t_max_cmp, ho_en_force)
pV, vV, KEv, PEv = run_md_nve_1d(x0, v0, dt_cmp, t_max_cmp, ho_en_force)

E0 = 0.5 * v0**2 + ho_en_force(x0)[0]
t_cmp = dt_cmp * np.arange(1, len(pE) + 1)
err_e = np.abs(KEe + PEe - E0) / E0
err_v = np.abs(KEv + PEv - E0) / E0
print(f'omega*dt = {omega * dt_cmp:.3f}')
print(f'Euler:           final error {err_e[-1]:.0f},  predicted exp(omega^2 dt t) - 1 = {np.exp(omega**2 * dt_cmp * t_max_cmp) - 1:.0f}')
print(f'velocity Verlet: largest error {err_v.max():.5f},  bound (omega dt)^2 / 4 = {(omega * dt_cmp)**2 / 4:.5f}')
```

```{code-cell} python
:tags: [hide-input]
# fig: md_energy_error
# Relative energy error of forward Euler and velocity Verlet for the same oscillator and time step
fig, ax = plt.subplots(figsize=(7.5, 4))
ax.semilogy(t_cmp, err_e, color='crimson', lw=1.8, label='Euler')
ax.semilogy(t_cmp, np.exp(omega**2 * dt_cmp * t_cmp) - 1, 'k:', lw=1.5, label=r'$e^{\omega^2 \Delta t\, t} - 1$')
ax.semilogy(t_cmp, np.maximum(err_v, 1e-7), color='steelblue', lw=1.2, label='velocity Verlet')
ax.axhline((omega * dt_cmp)**2 / 4, color='steelblue', ls='--', lw=1, label=r'$(\omega \Delta t)^2/4$')
ax.set(xlabel='time', ylabel=r'$|E(t) - E(0)|\,/\,E(0)$', ylim=(1e-7, 1e4),
       title=fr'Relative energy error, $\omega \Delta t = {omega * dt_cmp:.3f}$')
ax.legend(ncol=2, fontsize=9)
ax.grid(True, ls=':', alpha=0.5, which='major')
fig.tight_layout()
plt.show()
```

The Euler error follows the predicted exponential $e^{\omega^2 \Delta t\, t}$ and reaches three orders of magnitude above the initial energy. The velocity Verlet error oscillates below $(\omega \Delta t)^2/4 \approx 0.2\%$ and never grows: for the harmonic oscillator the algorithm conserves a slightly modified ("shadow") energy $\tfrac{1}{2}mv^2 + \tfrac{1}{2}kx^2\,(1 - \omega^2\Delta t^2/4)$ exactly.

### Run it live

Both integrators, same oscillator, same time step. The exact trajectory is the dashed circle. Drag the time step: Euler spirals out for every value, only faster or slower. Velocity Verlet stays on a closed curve until $\omega \Delta t$ reaches 2 (about a third of a period), where it becomes unstable too.

```{anywidget} ../widgets/integrators.mjs
{"dt": 0.05}
```

### Choosing the time step

Velocity Verlet is stable only for $\omega \Delta t < 2$, where $\omega$ is the highest frequency in the system, and its energy error grows as $(\omega \Delta t)^2$. The usual rule is 10 to 20 steps (or more) per period of the fastest motion. In a molecule that is a bond to hydrogen: a C–H stretch at $3000\ \mathrm{cm^{-1}}$ has a period of 11 fs, which is why atomistic simulations use $\Delta t \approx 1$ fs, or 2 fs when those bonds are held rigid by constraints.

## Molecular dynamics of a harmonic oscillator (NVE)

With velocity Verlet in hand, here is a complete constant-energy simulation of one oscillator. The time step is set to 1% of the period $2\pi/\omega$.

```{code-cell} python
:tags: [hide-input]
k, x0, v0 = 3.0, 1.0, 0.0
omega = np.sqrt(k)
period = 2 * np.pi / omega
dt = 0.01 * period                       # time step from the oscillator frequency
t_max = 1000

pos, vel, KE, PE = run_md_nve_1d(x0, v0, dt, t_max, ho_en_force)
t_nve = dt * np.arange(1, len(pos) + 1)
E_tot = KE + PE
print(f'{len(pos)} steps, {t_max / period:.0f} periods')
print(f'relative energy fluctuation: {(E_tot.max() - E_tot.min()) / E_tot.mean():.1e}')
```

```{code-cell} python
:tags: [hide-input]
# fig: md_nve_ho
# NVE trajectory of the harmonic oscillator: phase space, time series, and energies
fig, ax = plt.subplots(ncols=3, figsize=(11, 3.4))
n_show = int(3 * period / dt)

ax[0].plot(pos, vel, color='steelblue', lw=1)
ax[0].set(xlabel='$x$', ylabel='$v$', title='Phase space: a closed orbit')

ax[1].plot(t_nve[:n_show], pos[:n_show], color='steelblue', label='$x(t)$')
ax[1].plot(t_nve[:n_show], vel[:n_show], color='darkorange', label='$v(t)$')
ax[1].set(xlabel='time', title='First three periods')
ax[1].legend(loc='upper right', fontsize=8)

ax[2].plot(t_nve[:n_show], KE[:n_show], color='darkorange', lw=1, label='kinetic')
ax[2].plot(t_nve[:n_show], PE[:n_show], color='steelblue', lw=1, label='potential')
ax[2].plot(t_nve[:n_show], E_tot[:n_show], color='k', lw=1.8, label='total')
ax[2].set(xlabel='time', ylabel='energy', title='Energy is exchanged, the total is constant')
ax[2].legend(loc='center right', fontsize=8)

fig.tight_layout()
plt.show()
```

Kinetic and potential energy trade places twice per period while their sum stays constant to within 0.1% over 276 periods, with no drift.

### Distribution in phase space

A histogram of the positions and velocities visited along the trajectory shows where the oscillator spends its time.

```{code-cell} python
:tags: [hide-input]
# fig: md_nve_hist
# Positions and velocities visited at constant energy, against the exact fixed-energy distributions
A_x, A_v = x0, x0 * omega                # amplitudes of x and v
fig, ax = plt.subplots(ncols=2, figsize=(8.5, 3.4))

xs = np.linspace(-A_x, A_x, 400)[1:-1]
ax[0].hist(pos, bins=40, density=True, color='steelblue', alpha=0.6)
ax[0].plot(xs, 1 / (np.pi * np.sqrt(A_x**2 - xs**2)), 'k-', lw=1.5, label=r'$1/\pi\sqrt{A^2 - x^2}$')
ax[0].set(xlabel='$x$', ylabel='$P(x)$', ylim=(0, 1.6))
ax[0].legend(fontsize=8, loc='upper center')

vs = np.linspace(-A_v, A_v, 400)[1:-1]
ax[1].hist(vel, bins=40, density=True, color='darkorange', alpha=0.6)
ax[1].plot(vs, 1 / (np.pi * np.sqrt(A_v**2 - vs**2)), 'k-', lw=1.5)
ax[1].set(xlabel='$v$', ylabel='$P(v)$', ylim=(0, 1.6 / omega))

fig.tight_layout()
plt.show()
```

The distributions are not Gaussian. An isolated oscillator has a fixed energy, so it stays on one orbit and spends most of its time near the turning points, where it moves slowly. This is the microcanonical (NVE) distribution of a single degree of freedom. To sample the Boltzmann distribution the oscillator has to exchange energy with a heat bath, which is the subject of the second half of this page.

## What to measure in a simulation

Every observable in MD is an average over the trajectory, taken after the system has settled into equilibrium.

:::{admonition} **Time averages and the ergodic hypothesis**
:class: important

$$
\langle A \rangle = \lim_{t \to \infty} \frac{1}{t} \int_{\tau_{eq}}^{\tau_{eq} + t} A(t')\, dt'
$$

- $\tau_{eq}$ is the time the system takes to settle into equilibrium, and $t$ is the length of the production run.
- Time averages equal ensemble averages in the limit $t \to \infty$. In practice $t$ is finite, and deciding how long to sample is part of the work.
- The **ergodic assumption**: during the simulation the system visits all the microstates, or a representative subset of them, that contribute to the ensemble average.
:::

:::{admonition} **Energy**
:class: tip

$$
K(t) = \sum_{i=1}^{N} \frac{\mathbf{p}_i^2}{2 m_i}, \qquad
U(t) = \sum_{i<j} u(r_{ij}), \qquad
E = K + U
$$

- Kinetic and potential energy fluctuate along the trajectory.
- In an NVE simulation the total energy $E$ must stay constant, up to the small bounded error of the integrator. A drift in $E$ signals a time step that is too large or a bug in the forces.
- In NVT or NPT simulations $E$ itself fluctuates, because the system exchanges energy with the bath. Only its average $\langle E \rangle$ is stationary.
:::

:::{admonition} **Temperature**
:class: tip

Equipartition gives $\tfrac{1}{2} k_B T$ of kinetic energy per degree of freedom,

$$
\Big\langle \sum_{i=1}^{N} \frac{\mathbf{p}_i^2}{2 m_i} \Big\rangle = \frac{3}{2} N k_B T,
$$

so the kinetic energy defines an instantaneous temperature whose time average is $T$:

$$
T(t) = \frac{2 K(t)}{3 N k_B}.
$$

:::

:::{admonition} **Pressure**
:class: tip

The virial theorem adds to the ideal-gas (kinetic) pressure a term from the forces between particles:

$$
P = \frac{1}{3V} \Big\langle \sum_{i=1}^{N} \Big[ \frac{\mathbf{p}_i^2}{m_i} + \mathbf{r}_i \cdot \mathbf{F}_i \Big] \Big\rangle
= \frac{N k_B T}{V} + \frac{1}{3V} \Big\langle \sum_{i<j} \mathbf{r}_{ij} \cdot \mathbf{F}_{ij} \Big\rangle
$$

The second form, a sum over pairs, is the one to use with periodic boundary conditions. Repulsive forces ($\mathbf{r}_{ij} \cdot \mathbf{F}_{ij} > 0$) raise the pressure and attractive forces lower it.
:::

## Langevin dynamics: coupling to a heat bath

Newton's equation for a particle of mass $m$ in a potential $U(x)$,

$$
m \ddot{x} = -\frac{dU}{dx},
$$

is deterministic and conserves energy. That is the right description of an isolated system, but it raises a problem: what should we do when we simulate one or a few particles and cannot afford the vast surrounding environment that sets their temperature?

The solution is to model the surroundings, a solvent for example, as an **implicit heat bath**. Collisions with bath molecules do two things to the particle. They slow it down, which is **friction** (dissipation), and they kick it at random, which is **thermal noise** (fluctuation). Adding both forces to Newton's equation gives the Langevin equation.

:::{important} **Langevin equation**

$$
m \ddot{x} = -\frac{dU}{dx} - m \gamma \dot{x} + R(t)
$$

:::

Here $\gamma$ is the **friction rate**, with units of 1/time: $1/\gamma$ is the time over which the particle forgets its velocity. Many texts write the friction force as $-\zeta \dot{x}$ with a friction coefficient $\zeta = m \gamma$; we use the rate because that is the quantity MD programs take as input, in $\mathrm{ps^{-1}}$. $R(t)$ is a random force with zero mean.

When friction is strong the inertial term is negligible, $m \ddot{x} \approx 0$, and the velocity is set by the balance of the remaining forces.

:::{important} **Overdamped limit of Langevin dynamics**

$$
m \gamma \dot{x} = -\frac{dU}{dx} + R(t)
$$

:::

This is **Brownian dynamics**, the motion of a particle in a viscous solvent. With $U = 0$ it is the diffusion of the [random walk lecture](../1_stats/RandomWalk.md), with diffusion coefficient $D = k_B T/(m\gamma)$.

Friction and noise are not independent: both come from the same collisions with the bath. The bath forgets a collision almost immediately, so the random force has no memory, and its strength is fixed by the friction and the temperature.

:::{important} **Fluctuation–dissipation theorem (FDT)**

$$
\langle R(t) \rangle = 0, \qquad \langle R(t) R(t') \rangle = 2 m \gamma k_B T \, \delta(t - t')
$$

:::

The FDT guarantees that the random kicks put in exactly the energy that friction takes out, on average, when the particle has the kinetic energy $\tfrac{1}{2} k_B T$. A system evolving under the Langevin equation therefore reaches and maintains equilibrium at temperature $T$. The same relation ties diffusion (random spreading) to viscosity (resistance to motion): both are controlled by the same collisions.

:::{admonition} **Derivation of the FDT**
:class: dropdown

Consider a free particle, $U(x) = 0$, and write the Langevin equation for its velocity:

$$
m \dot{v}(t) = -m \gamma v(t) + R(t), \qquad \langle R(t) R(t') \rangle = C\, \delta(t - t').
$$

The goal is to find the strength $C$ of the noise for which the particle equilibrates at temperature $T$.

**Step 1: solve for the velocity.** The equation $\dot{v} + \gamma v = R(t)/m$ is linear, and the integrating factor $e^{\gamma t}$ gives

$$
v(t) = v(0)\, e^{-\gamma t} + \frac{1}{m} \int_0^t e^{-\gamma (t - s)} R(s) \, ds.
$$

**Step 2: average the square.**

$$
\langle v^2(t) \rangle
= v^2(0)\, e^{-2\gamma t}
+ \frac{2 v(0) e^{-\gamma t}}{m} \int_0^t e^{-\gamma (t - s)} \langle R(s) \rangle \, ds
+ \frac{1}{m^2} \int_0^t \!\! \int_0^t e^{-\gamma (2t - s - s')} \langle R(s) R(s') \rangle \, ds \, ds'
$$

The middle term vanishes because $\langle R(s) \rangle = 0$. In the last term the delta function ([Appendix A3](../appendix/a3_delta_fourier.md)) removes one integral:

$$
\int_0^t \!\! \int_0^t e^{-\gamma (2t - s - s')}\, C\, \delta(s - s') \, ds \, ds'
= C \int_0^t e^{-2\gamma (t - s)} \, ds
= \frac{C}{2\gamma} \left( 1 - e^{-2\gamma t} \right).
$$

So

$$
\langle v^2(t) \rangle = v^2(0)\, e^{-2\gamma t} + \frac{C}{2 m^2 \gamma} \left( 1 - e^{-2\gamma t} \right).
$$

**Step 3: long-time limit.** The memory of the initial velocity decays, and

$$
\langle v^2 \rangle = \lim_{t \to \infty} \langle v^2(t) \rangle = \frac{C}{2 m^2 \gamma}.
$$

**Step 4: apply equipartition.** At equilibrium $\langle \tfrac{1}{2} m v^2 \rangle = \tfrac{1}{2} k_B T$, so $\langle v^2 \rangle = k_B T/m$. Matching the two expressions,

$$
\frac{C}{2 m^2 \gamma} = \frac{k_B T}{m}
\quad \Longrightarrow \quad
C = 2 m \gamma k_B T, \qquad \langle R(t) R(t') \rangle = 2 m \gamma k_B T \, \delta(t - t').
$$

:::

## Molecular dynamics at constant temperature (NVT)

The goal is to solve the Langevin equation numerically,

$$
m \ddot{x} = -\frac{dU}{dx} - m \gamma \dot{x} + \sqrt{2 m \gamma k_B T}\; \eta(t), \qquad \langle \eta(t) \eta(t') \rangle = \delta(t - t'),
$$

so that the trajectory samples the **canonical distribution**

$$
P(x, v) \propto \exp\left[ -\beta \left( \tfrac{1}{2} m v^2 + U(x) \right) \right].
$$

### The BAOAB integrator

There are many ways to integrate Langevin dynamics. The simplest is Euler–Maruyama (as for diffusion), but it has poor accuracy and stability. We use the **BAOAB** scheme of Leimkuhler and Matthews, which splits one step into three kinds of pieces, each solved exactly:

- **B**: a *kick* of the velocity by the force, $v \to v + \tfrac{\Delta t}{2}\,F(x)/m$.
- **A**: a *drift* of the position at fixed velocity, $x \to x + \tfrac{\Delta t}{2}\,v$.
- **O**: an Ornstein–Uhlenbeck step, friction and noise acting on the velocity alone.

One step applies them in the order **B → A → O → A → B**.

| Feature | Explanation |
|:--------|:------------|
| Stability | Handles both small and large friction $\gamma$ robustly |
| Accuracy | Configurational averages are correct to $\mathcal{O}(\Delta t^2)$ |
| Efficiency | Allows large stable time steps compared with Euler–Maruyama |
| Limits | Reduces to velocity Verlet at $\gamma = 0$ and to overdamped (Brownian) dynamics as $\gamma \to \infty$ |

:::{admonition} **BAOAB scheme (one step of size $\Delta t$)**
:class: tip

1. **B, half kick:** $\quad v \to v + \dfrac{\Delta t}{2m}\, F(x)$

2. **A, half drift:** $\quad x \to x + \dfrac{\Delta t}{2}\, v$

3. **O, friction and noise:** the exact solution of $\dot{v} = -\gamma v + \text{noise}$ over one step,

   $$
   v \to e^{-\gamma \Delta t}\, v + \sqrt{\frac{k_B T}{m}\,\big(1 - e^{-2\gamma \Delta t}\big)} \; \xi, \qquad \xi \sim \mathcal{N}(0,1)
   $$

4. **A, half drift:** $\quad x \to x + \dfrac{\Delta t}{2}\, v$

5. **B, half kick:** $\quad v \to v + \dfrac{\Delta t}{2m}\, F(x)$, with the force at the new position

:::

The O step keeps a fraction $e^{-\gamma \Delta t}$ of the old velocity and replaces the rest with a fresh draw from the Maxwell–Boltzmann distribution, whose variance is $k_B T/m$. This is the FDT at work: the same $\gamma$ sets how much velocity is removed and how much noise is added.

```{code-cell} python
:tags: [hide-input]
def langevin_md_1d(x, v, dt, kBT, gamma, t_max, en_force, m=1.0, seed=None):
    '''Langevin dynamics in a 1D potential with the BAOAB integrator.

    x, v     : initial position and velocity
    dt       : time step
    kBT      : temperature of the bath, in energy units
    gamma    : friction rate (1/time)
    t_max    : total simulation time
    en_force : function of x that returns (potential energy, force)
    m, seed  : mass, and seed of the random number generator

    Returns arrays of times, positions, velocities, kinetic and potential energies.
    '''
    n_steps = int(t_max / dt)
    xi = np.random.default_rng(seed).standard_normal(n_steps).tolist()
    c1 = float(np.exp(-gamma * dt))                  # fraction of the velocity that survives one step
    c2 = float(np.sqrt(kBT / m * (1 - c1**2)))       # size of the thermal kick
    times, pos, vel, KE, PE = [], [], [], [], []

    pe, F = en_force(x)
    for n in range(n_steps):
        v += 0.5 * dt * F / m            # B: half kick
        x += 0.5 * dt * v                # A: half drift
        v = c1 * v + c2 * xi[n]          # O: friction and noise
        x += 0.5 * dt * v                # A: half drift
        pe, F = en_force(x)
        v += 0.5 * dt * F / m            # B: half kick

        times.append((n + 1) * dt)
        pos.append(x)
        vel.append(v)
        KE.append(0.5 * m * v * v)
        PE.append(pe)

    return np.array(times), np.array(pos), np.array(vel), np.array(KE), np.array(PE)
```

### Harmonic oscillator in a heat bath

The first test is the harmonic oscillator, where every distribution is known. The particle starts far from equilibrium, at $x = 2$ with energy $8\,k_B T$.

```{code-cell} python
:tags: [hide-input]
k, m = 1.0, 1.0
kBT, gamma = 0.25, 0.2
dt, t_max = 0.05, 50000                  # omega*dt = 0.05: 126 steps per period

def ho_bath(x, k=k):
    return 0.5 * k * x**2, -k * x

times, pos, vel, KE, PE = langevin_md_1d(2.0, 0.0, dt, kBT, gamma, t_max, ho_bath, seed=1)

eq = times > 10 / gamma                  # discard the first ten relaxation times
print(f'<x^2> = {np.mean(pos[eq]**2):.4f}    k_B T / k = {kBT / k:.4f}')
print(f'<v^2> = {np.mean(vel[eq]**2):.4f}    k_B T / m = {kBT / m:.4f}')
print(f'<E>   = {np.mean((KE + PE)[eq]):.4f}    k_B T     = {kBT:.4f}')
```

```{code-cell} python
:tags: [hide-input]
# fig: md_langevin_ho
# Langevin dynamics of a harmonic oscillator: distributions, phase space, and energy relaxation
fig, ax = plt.subplots(ncols=4, figsize=(13, 3.4))

def gaussian(u, var):
    return np.exp(-u**2 / (2 * var)) / np.sqrt(2 * np.pi * var)

x_grid = np.linspace(-2.2, 2.2, 300)
ax[0].hist(pos[eq], bins=60, density=True, alpha=0.6, color='steelblue')
ax[0].plot(x_grid, gaussian(x_grid, kBT / k), 'k-', lw=1.8)
ax[0].set(xlabel='position $x$', ylabel='$P(x)$', title='Positions (line: Boltzmann)')

ax[1].hist(vel[eq], bins=60, density=True, alpha=0.6, color='darkorange')
ax[1].plot(x_grid, gaussian(x_grid, kBT / m), 'k-', lw=1.8)
ax[1].set(xlabel='velocity $v$', ylabel='$P(v)$', title='Velocities (line: Maxwell–Boltzmann)')

n_seg = int(30 / dt)
ax[2].plot(pos[eq][::400], vel[eq][::400], '.', ms=2.5, color='steelblue', alpha=0.5, label='equilibrium')
ax[2].plot(pos[:n_seg], vel[:n_seg], color='crimson', lw=0.9, label='first 30 time units')
ax[2].set(xlabel='position $x$', ylabel='velocity $v$', title='Phase space', xlim=(-2.3, 2.3), ylim=(-2.3, 3.3))
ax[2].legend(fontsize=7, loc='upper center', ncol=2, markerscale=3)

n_rel = int(60 / dt)
ax[3].plot(times[:n_rel], (KE + PE)[:n_rel], color='k', lw=0.8)
ax[3].axhline(kBT, color='crimson', ls='--', lw=1.2, label=r'$\langle E \rangle = k_B T$')
ax[3].set(xlabel='time', ylabel='total energy $E$', title='Energy flows to the bath')
ax[3].legend(fontsize=8)

fig.tight_layout()
plt.show()
```

The trajectory no longer stays on one orbit. Friction drains the initial energy over a time of order $1/\gamma = 5$ (the red spiral, and the right panel), after which the noise keeps the particle wandering over phase space. The positions and velocities now follow the Boltzmann and Maxwell–Boltzmann distributions, with $\langle x^2 \rangle = k_B T/k$ and $\langle v^2 \rangle = k_B T/m$ as equipartition requires. The total energy is not conserved in an NVT simulation: it fluctuates around $\langle E \rangle = k_B T$, and the size of the fluctuations measures the heat capacity.

### Double-well potential

A harder test is a potential with two minima separated by a barrier, the simplest model of a conformational change or a chemical reaction:

$$
U(x) = \frac{k}{4} (x - a)^2 (x + a)^2, \qquad F(x) = -\frac{dU}{dx} = -k\, x\, (x - a)(x + a).
$$

With $k = 1$ and $a = 3$ the minima sit at $x = \pm 3$ and the barrier at $x = 0$ is $k a^4/4 = 20.25$ high.

```{code-cell} python
:tags: [hide-input]
def double_well(x, k=1, a=3):
    energy = 0.25 * k * (x - a)**2 * (x + a)**2
    force = -k * x * (x - a) * (x + a)
    return energy, force
```

```{code-cell} python
:tags: [hide-input]
# fig: md_double_well
# The double-well potential and its force
x_grid = np.linspace(-4.6, 4.6, 400)
U_grid, F_grid = double_well(x_grid)

fig, ax = plt.subplots(figsize=(6.5, 3.8))
ax.plot(x_grid, U_grid, lw=2.5, color='steelblue', label='$U(x)$')
ax.plot(x_grid, F_grid, lw=2, color='darkorange', alpha=0.7, label=r'$F = -\partial_x U$')
ax.axhline(0, color='k', lw=0.5)
ax.annotate('barrier 20.25', xy=(0, 20.25), xytext=(-0.9, 31), fontsize=10, arrowprops=dict(arrowstyle='->', lw=0.8))
ax.set(xlabel='$x$', ylim=(-25, 40))
ax.legend(fontsize=11, loc='lower left')
ax.grid(True, ls=':', alpha=0.5)
fig.tight_layout()
plt.show()
```

Run the same Langevin simulation at two temperatures: $k_B T = 5$, where the barrier is about $4\,k_B T$, and $k_B T = 2.5$, where it is $8\,k_B T$.

```{code-cell} python
:tags: [hide-input]
gamma, dt, t_max = 1.0, 0.05, 40000      # vary the friction and the temperatures
runs = {}
for kBT in [5.0, 2.5]:
    runs[kBT] = langevin_md_1d(-3.0, 0.0, dt, kBT, gamma, t_max, double_well, seed=2)

def count_hops(x, a=3):
    '''Number of times the trajectory moves from one well deep into the other.'''
    well, hops = np.sign(x[0]), 0
    for xi in x[::5]:
        if xi * well < -0.6 * a:
            well, hops = -well, hops + 1
    return hops

for kBT, (times, pos, vel, KE, PE) in runs.items():
    print(f'k_B T = {kBT}: barrier = {20.25 / kBT:.1f} k_B T, {count_hops(pos)} hops, '
          f'{100 * np.mean(pos < 0):.0f}% of the time in the left well, <KE> = {KE.mean():.2f} (k_B T / 2 = {kBT / 2})')
```

```{code-cell} python
:tags: [hide-input]
# fig: md_double_well_hops
# Trajectories and position histograms in the double well at two temperatures, against the Boltzmann density
fig, ax = plt.subplots(nrows=2, ncols=2, figsize=(11, 5.6), gridspec_kw={'width_ratios': [2, 1]}, sharex='col')
x_grid = np.linspace(-5, 5, 600)
dx = x_grid[1] - x_grid[0]

for row, (kBT, (times, pos, vel, KE, PE)) in enumerate(runs.items()):
    ax[row, 0].plot(times[::20], pos[::20], lw=0.4, color='steelblue')
    ax[row, 0].axhline(0, color='k', lw=0.5, ls='--')
    ax[row, 0].set(ylabel='$x(t)$', ylim=(-5.5, 5.5),
                   title=fr'$k_B T = {kBT}$: barrier $= {20.25 / kBT:.0f}\,k_B T$, {count_hops(pos)} hops')

    boltz = np.exp(-double_well(x_grid)[0] / kBT)
    boltz /= boltz.sum() * dx
    ax[row, 1].hist(pos, bins=80, range=(-5, 5), density=True, alpha=0.6, color='steelblue', label='simulation')
    ax[row, 1].plot(x_grid, boltz, 'k-', lw=1.8, label=r'$e^{-U/k_B T}/Z$')
    ax[row, 1].set(ylabel='$P(x)$')
    ax[row, 1].legend(fontsize=8, loc='upper center')

ax[1, 0].set_xlabel('time')
ax[1, 1].set_xlabel('$x$')
fig.tight_layout()
plt.show()
```

At $k_B T = 5$ the particle crosses the barrier several hundred times, and the histogram of positions matches the Boltzmann density $e^{-U/k_B T}/Z$ in both wells. At $k_B T = 2.5$ the hop rate drops by a factor of about $e^{-4} \approx 1/50$, and only a handful of crossings occur in the same simulation time. Inside each well the histogram has the right shape, but the split between the wells is wrong: the exact answer is 50/50, and nine hops are far too few to find it. The dynamics is ergodic in principle but not on the time scale of the simulation. Rare events like this one are the central difficulty of molecular simulation and the reason enhanced-sampling methods exist.

### Run it live

The same experiment in reduced units: $U(x) = (x^2 - 1)^2$, with $k_B T$ measured in units of the barrier. Lower the temperature and watch the hops become rare. Then change the friction at fixed temperature: the hop rate changes, and is lowest at very weak and very strong friction, but the histogram converges to the same Boltzmann curve. Temperature decides which states are visited; friction only decides how fast.

```{anywidget} ../widgets/langevin_well.mjs
{"kT": 0.4, "gamma": 1}
```

## Takeaways

- **MD is numerical integration of Newton's equations**, and the integrator matters. Forward Euler multiplies the energy of an oscillator by $1 + \omega^2\Delta t^2$ at every step, for any time step.
- **Velocity Verlet** (half kick, drift, half kick) is symplectic and time-reversible. Its energy error is of order $(\omega \Delta t)^2$ and stays bounded, which is why it can run for billions of steps. The fastest vibration sets the time step.
- **A trajectory is a sample.** Energy, temperature and pressure are time averages, taken after equilibration; an isolated system samples the microcanonical ensemble.
- **Langevin dynamics** adds friction and random kicks, tied together by the fluctuation–dissipation theorem, and samples the canonical ensemble. **BAOAB** integrates it with one force evaluation per step and reduces to velocity Verlet at $\gamma = 0$.
- **Sampling can fail silently.** When a barrier is many $k_B T$ high the trajectory stays in one well, every local average looks converged, and the populations are wrong.

## Problems

1. **Time step and stability.** Run the velocity-Verlet harmonic oscillator with $\Delta t \in \{0.01, 0.05, 0.1, 0.2, 0.4\} \cdot 2\pi/\omega$. Plot the relative energy error vs. time on log axes. Where does the integrator become unstable? Why is the criterion $\omega \Delta t \lesssim 1$ universal for explicit symplectic integrators?

2. **Boltzmann sampling.** Run the Langevin harmonic oscillator at $T = 0.25$, $\gamma = 0.5$ for $t_{\max} = 10^4$. Histogram the position trace and overlay the analytical Gaussian $P(x) \propto e^{-\beta\,\tfrac{1}{2} k x^2}$. Check that the variance equals $k_B T / k$ — equipartition.

3. **Friction limits.** For the same harmonic oscillator, vary $\gamma \in \{0.01, 0.1, 1, 10\}$ at fixed $T$ and $\Delta t$. Plot $\langle x^2\rangle$ vs. simulation time. Which $\gamma$ equilibrates fastest? Which is closest to underdamped (oscillatory) vs. overdamped (purely diffusive)?

4. **Custom 1D potential.** Run Langevin dynamics for $V(x) = A x^2 + B x^3 + C x^4$. Try (a) a symmetric double well $A=-1, B=0, C=1$, (b) an asymmetric well $A=-1, B=-1, C=1$. In each case histogram $x(t)$ and overlay $e^{-V(x)/k_B T}$ — do they agree? How does the agreement depend on the simulation length and on $\gamma$?

## References

B. Leimkuhler and C. Matthews, *Robust and efficient configurational molecular sampling via Langevin dynamics*, J. Chem. Phys. **138**, 174102 (2013). [doi:10.1063/1.4802990](https://doi.org/10.1063/1.4802990)

Additional learning resources:

- [Göran Wahnström's MD and MC lectures](http://fy.chalmers.se/~tfsgw/CompPhys/)
- [UCSB ChE 210D — Principles of modern molecular simulation methods](https://sites.engineering.ucsb.edu/~shell/che210d/assignments.html)
- D. Frenkel and B. Smit, *Understanding Molecular Simulation: From Algorithms to Applications*, 2nd ed. (Academic Press, 2002)
