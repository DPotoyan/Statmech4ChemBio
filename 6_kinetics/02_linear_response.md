---
kernelspec:
  name: python3
  display_name: Python 3
---

# Time Correlation Functions and Linear Response

[Slides for this lecture](https://dpotoyan.github.io/Statmech4ChemBio/slides/6_kinetics/02_linear_response.html)

:::{admonition} **What you will learn**

- A **time correlation function** $C(t) = \langle \delta A(0)\, \delta B(t) \rangle$ extends the variances of equilibrium statistical mechanics to dynamics: it measures how long a fluctuation is remembered.
- How to **estimate** a correlation function from one trajectory, and why its tail is always noisier than its start.
- **Green–Kubo relations**: a transport coefficient is the time integral of an equilibrium correlation function, for example $D = \int_0^\infty \langle v_x(0)\, v_x(t) \rangle\, dt$.
- **Onsager's regression hypothesis** and **linear response**: a system pushed slightly out of equilibrium relaxes the way its own spontaneous fluctuations decay.
- The **fluctuation–dissipation theorem** $\chi(t) = -\beta\, dC/dt$, in time and in frequency, and why an absorption spectrum is the Fourier transform of a correlation function.

:::

## From static averages to dynamics

Equilibrium statistical mechanics gave us two kinds of numbers: averages, and the variances around them. The variances turned out to be response coefficients. In the [canonical ensemble](../3_ensembles/nve.md) the energy fluctuations give the heat capacity, $\langle \delta E^2 \rangle = k_B T^2 C_V$, and for the [Ising magnet](../4_ising/00_phase_transitions.md) the magnetization fluctuations give the susceptibility, $\langle \delta M^2 \rangle = k_B T \chi$. A system that fluctuates strongly responds strongly.

A variance says how large a fluctuation is. It does not say how long the fluctuation lasts. Most experiments, however, ask a question about time: how fast a molecule diffuses, how quickly a solution relaxes after a temperature jump, which frequencies of light a liquid absorbs. This page extends the link between fluctuations and response from statics to dynamics, and the result has the same form: **the response of a system to a weak perturbation is determined by the fluctuations it already has at equilibrium.**

| Experiment | What is measured | Equilibrium correlation function behind it |
|:---|:---|:---|
| Tracer diffusion, NMR | diffusion coefficient $D$ | velocity of one molecule |
| Rheology | shear viscosity $\eta$ | off-diagonal element of the stress tensor |
| Conductivity | conductivity $\sigma$ | electric current |
| Dielectric relaxation | $\varepsilon(\omega)$ | total dipole moment of the sample |
| Infrared absorption | absorption line shape | dipole moment |
| Neutron and light scattering | dynamic structure factor | density |

## Time correlation functions

### Definition

Take two observables $A$ and $B$, functions of the microstate. Follow the system along its natural dynamics and write $A(t)$ for the value of $A$ at time $t$. The **time correlation function** of $A$ and $B$ is

$$
C_{AB}(t) = \langle \delta A(0)\, \delta B(t) \rangle, \qquad \delta A = A - \langle A \rangle .
$$

The average is over initial microstates drawn from the equilibrium distribution; each one is propagated for a time $t$ before $B$ is evaluated. When $B = A$ we speak of an **autocorrelation function**. For an ergodic system the ensemble average can be replaced by an average over time origins along one long trajectory,

$$
C_{AB}(t) = \lim_{T \to \infty} \frac{1}{T} \int_0^T \delta A(s)\, \delta B(s + t)\, ds ,
$$

which is how correlation functions are computed in a simulation.

### Five properties

1. **Stationarity.** At equilibrium there is no special origin of time, so $\langle A(s) B(s + t) \rangle$ does not depend on $s$. Shifting the origin by $-t$ gives $C_{AB}(-t) = C_{BA}(t)$, and therefore an autocorrelation function is **even**, $C_{AA}(-t) = C_{AA}(t)$.

2. **The value at $t = 0$ is a static fluctuation.** $C_{AA}(0) = \langle \delta A^2 \rangle$ is the variance we already know: $k_B T^2 C_V$ for the energy, $k_B T \chi$ for the magnetization, $k_B T/m$ for one component of the velocity.

3. **The start is the maximum.** $|C_{AA}(t)| \le C_{AA}(0)$: nothing is better correlated with $A$ than $A$ itself.

4. **Memory is lost.** In a system that mixes, $A(0)$ and $B(t)$ become independent at long times, so $C_{AB}(t) \to \langle \delta A \rangle \langle \delta B \rangle = 0$. The **correlation time**

   $$
   \tau_c = \int_0^\infty \frac{C_{AA}(t)}{C_{AA}(0)}\, dt
   $$

   is the time over which the fluctuation is remembered.

5. **Time reversal.** Positions are unchanged when all momenta are reversed, velocities change sign. For observables of definite parity $\epsilon = \pm 1$ under this operation, $C_{AB}(t) = \epsilon_A \epsilon_B\, C_{AB}(-t)$. So $\langle x(0)\, v(t) \rangle$ is odd in time and vanishes at $t = 0$: position and velocity are uncorrelated at equal times, as the factorized Boltzmann distribution says they must be.

Two identities that follow from stationarity will be used several times. Differentiating $\langle A(s) B(s + t) \rangle$ with respect to $s$ gives zero, so

$$
\langle \dot{A}(0)\, B(t) \rangle = - \langle A(0)\, \dot{B}(t) \rangle , \qquad
\frac{d^2}{dt^2} \langle A(0) A(t) \rangle = - \langle \dot{A}(0)\, \dot{A}(t) \rangle .
$$

For a particle, the second one reads $\ddot{C}_{xx}(t) = -C_{vv}(t)$.

### Estimating a correlation function from a trajectory

A simulation saves $A$ at $n$ equally spaced times, $a_0, a_1, \dots, a_{n-1}$. The estimate at a lag of $k$ frames is the average over every pair of frames that are $k$ apart:

$$
C(k\,\Delta t) \approx \frac{1}{n - k} \sum_{i=0}^{n-k-1} a_i\, a_{i+k} .
$$

Every frame serves as a time origin. Computed as written, the sum costs $n$ operations per lag. A fast Fourier transform gives all lags at once in $n \log n$ operations, because the Fourier transform of a correlation is a product of Fourier transforms ([Appendix A3](../appendix/a3_delta_fourier.md); the Wiener–Khinchin theorem, which returns below as a statement about spectra).

```{code-cell} python
:tags: [hide-input]
import numpy as np
import matplotlib.pyplot as plt
from numba import njit


def autocorrelation(a, max_lag):
    '''<a(0) a(t)> at lags 0 .. max_lag-1 frames. Averaged over all time origins (axis 0)
    and over any further axes, such as particles and Cartesian components.
    Pass fluctuations: subtract the mean first unless it is known to be zero.'''
    n = len(a)
    f = np.fft.rfft(a, 2 * n, axis=0)                      # zero padding: no wrap-around
    c = np.fft.irfft(f * np.conj(f), axis=0)[:max_lag]     # sum over origins of a(s) a(s+t)
    c = c.reshape(max_lag, -1).mean(axis=1)
    return c / (n - np.arange(max_lag))                    # number of origins at each lag
```

:::{admonition} **The tail is always noisy**
:class: warning

A run of length $T_{\text{run}}$ contains only about $T_{\text{run}}/\tau_c$ independent samples, however many frames are saved. The statistical error of the estimate is therefore of order

$$
\sigma_C \sim C(0)\, \sqrt{\frac{\tau_c}{T_{\text{run}}}}
$$

at **every** lag. The error is roughly constant while the function decays, so the relative error grows without bound: a correlation function is known best at short times and worst in its tail. Features in the tail that are smaller than $\sigma_C$ are noise.
:::

## Velocity autocorrelation of a Brownian particle

The simplest correlation function with real physics in it is the velocity autocorrelation function (VACF) of a particle in a solvent. We use the Langevin equation of the [molecular dynamics page](../5_fluids/04_MD.md), with the same convention: $\gamma$ is a friction **rate**,

$$
m \dot{v} = -\frac{dU}{dx} - m \gamma v + R(t), \qquad \langle R(t) R(t') \rangle = 2 m \gamma k_B T\, \delta(t - t') .
$$

### Free particle

With $U = 0$ the solution is $v(t) = v(0)\, e^{-\gamma t} + (\text{integral of the noise after } t = 0)$. Multiply by $v(0)$ and average. The noise after $t = 0$ is independent of the earlier velocity, so only the first term survives:

$$
C_{vv}(t) = \langle v(0)\, v(t) \rangle = \frac{k_B T}{m}\, e^{-\gamma |t|} .
$$

The starting value is equipartition, and the correlation time is $\tau_c = 1/\gamma$: the particle forgets its velocity after one friction time.

### Particle in a harmonic trap

Now add $U = \tfrac{1}{2} k x^2$ and write $\omega_0 = \sqrt{k/m}$. Multiply the Langevin equation at time $t > 0$ by $x(0)$ and average. The noise term drops out again, and what is left is an equation for the position autocorrelation function:

$$
\ddot{C}_{xx} + \gamma\, \dot{C}_{xx} + \omega_0^2\, C_{xx} = 0, \qquad C_{xx}(0) = \frac{k_B T}{k}, \quad \dot{C}_{xx}(0) = \langle x v \rangle = 0 .
$$

The correlation function of the fluctuating particle obeys the equation of motion of a **noise-free damped oscillator**. Remember this; it is the first appearance of Onsager's regression hypothesis. For weak friction, $\gamma < 2\omega_0$, the solution oscillates at $\omega_1 = \sqrt{\omega_0^2 - \gamma^2/4}$:

$$
C_{xx}(t) = \frac{k_B T}{k}\, e^{-\gamma t/2} \left[ \cos \omega_1 t + \frac{\gamma}{2 \omega_1} \sin \omega_1 t \right],
\qquad
C_{vv}(t) = -\ddot{C}_{xx} = \frac{k_B T}{m}\, e^{-\gamma t/2} \left[ \cos \omega_1 t - \frac{\gamma}{2 \omega_1} \sin \omega_1 t \right] .
$$

### Simulation

The integrator is BAOAB, as on the molecular dynamics page, and the trajectories are long because correlation functions need them. One model covers every Brownian example on this page: the potential is $U(x) = \tfrac{1}{2} k_2 x^2 + \tfrac{1}{4} k_4 x^4$, and an external force $f_0 \cos \omega t$ can be switched on. Throughout, $m = 1$ and $k_B T = 1$.

```{code-cell} python
:tags: [hide-input]
@njit
def baoab(x, v, n_steps, dt, kBT, gamma, k2, k4, f0, w, seed):
    '''Langevin dynamics of a particle of mass 1 in U(x) = k2 x^2/2 + k4 x^4/4,
    with an external force f0 cos(w t). Returns the arrays x(t), v(t).
    seed < 0 continues the current random stream.'''
    if seed >= 0:
        np.random.seed(seed)
    c1 = np.exp(-gamma * dt)                      # fraction of the velocity that survives a step
    c2 = np.sqrt(kBT * (1 - c1 * c1))             # size of the thermal kick
    xs, vs = np.empty(n_steps), np.empty(n_steps)
    F = -k2 * x - k4 * x**3 + f0
    for n in range(n_steps):
        v += 0.5 * dt * F                         # B: half kick
        x += 0.5 * dt * v                         # A: half drift
        v = c1 * v + c2 * np.random.standard_normal()     # O: friction and noise
        x += 0.5 * dt * v                         # A: half drift
        F = -k2 * x - k4 * x**3 + f0 * np.cos(w * (n + 1) * dt)
        v += 0.5 * dt * F                         # B: half kick
        xs[n], vs[n] = x, v
    return xs, vs
```

```{code-cell} python
:tags: [hide-input]
kBT, dt = 1.0, 0.05
burn = int(20 / dt)                               # discard the approach to equilibrium

# Free particle, gamma = 1: one long run and five short ones
gamma_free = 1.0
_, v_long = baoab(0.0, 0.0, 2_000_000, dt, kBT, gamma_free, 0.0, 0.0, 0.0, 0.0, 1)
C_long = autocorrelation(v_long[burn:], 240)
T_short = 200.0
C_short = [autocorrelation(baoab(0.0, 0.0, int(T_short / dt) + burn, dt, kBT, gamma_free,
                                 0.0, 0.0, 0.0, 0.0, 10 + s)[1][burn:], 240) for s in range(5)]
t_free = np.arange(240) * dt

# Harmonic trap, omega_0 = 1, gamma = 0.5
gamma_trap, k_trap = 0.5, 1.0
x_trap, v_trap = baoab(0.0, 0.0, 2_000_000, dt, kBT, gamma_trap, k_trap, 0.0, 0.0, 0.0, 2)
Cxx_trap = autocorrelation(x_trap[burn:], 400)
Cvv_trap = autocorrelation(v_trap[burn:], 400)
t_trap = np.arange(400) * dt

def trap_exact(t, gamma, w0=1.0, kBT=1.0):
    '''Exact C_xx(t) and C_vv(t) of the underdamped harmonically bound particle (m = 1).'''
    w1 = np.sqrt(w0**2 - gamma**2 / 4)
    env, s = np.exp(-gamma * t / 2), gamma / (2 * w1)
    return (kBT / w0**2 * env * (np.cos(w1 * t) + s * np.sin(w1 * t)),
            kBT * env * (np.cos(w1 * t) - s * np.sin(w1 * t)))

print(f'free particle:  <v^2> = {C_long[0]:.3f}   (k_B T/m = 1)')
print(f'trap:           <x^2> = {Cxx_trap[0]:.3f}   (k_B T/k = 1),   <v^2> = {Cvv_trap[0]:.3f}')
```

```{code-cell} python
:tags: [hide-input]
# fig: lr_estimate
# Velocity autocorrelation of a free Langevin particle: short runs, a long run, and the exact result
fig, ax = plt.subplots(1, 2, figsize=(11, 3.9))
exact = kBT * np.exp(-gamma_free * t_free)

sigma_short = kBT / np.sqrt(gamma_free * T_short)
ax[0].fill_between(t_free, exact - sigma_short, exact + sigma_short, color='0.85',
                   label=r'$\pm\, C(0)\sqrt{\tau_c / T_{\rm run}}$')
for s, c in enumerate(C_short):
    ax[0].plot(t_free, c, lw=1.0, color='steelblue', alpha=0.8, label='five runs, $T_{\\rm run} = 200$' if s == 0 else None)
ax[0].plot(t_free, exact, 'k-', lw=2, label=r'exact, $e^{-\gamma t}$')
ax[0].axhline(0, color='0.5', lw=0.6)
ax[0].set(xlabel='time $t$', ylabel=r'$\langle v(0)\, v(t) \rangle$', title='Short runs: the tail is noise')
ax[0].legend(fontsize=9)

sigma_long = kBT / np.sqrt(gamma_free * len(v_long) * dt)
ax[1].semilogy(t_free, np.abs(C_long), '.', ms=4, color='steelblue', label=r'one run, $T_{\rm run} = 10^5$')
ax[1].semilogy(t_free, exact, 'k-', lw=1.5, label='exact')
ax[1].axhline(sigma_long, color='crimson', ls='--', lw=1.2, label=r'noise floor $C(0)\sqrt{\tau_c / T_{\rm run}}$')
ax[1].set(xlabel='time $t$', ylabel=r'$|\langle v(0)\, v(t) \rangle|$', ylim=(3e-4, 2),
          title='Long run, log scale: the noise floor')
ax[1].legend(fontsize=9, loc='upper right')

for a in ax:
    a.grid(True, ls=':', alpha=0.5)
fig.tight_layout()
plt.show()
```

The left panel shows five independent runs, each 200 correlation times long. They agree with the exponential at short times and scatter around zero at long times, by the amount the error estimate predicts (gray band). The right panel is a run 500 times longer, on a logarithmic axis. The exponential decay is followed over two decades, and then the estimate hits a floor at $C(0)\sqrt{\tau_c/T_{\text{run}}} \approx 0.003$. Lowering the floor by a factor of ten costs a run one hundred times longer.

```{code-cell} python
:tags: [hide-input]
# fig: lr_trap
# Correlation functions of the harmonically bound particle, and running integrals of the VACF
from scipy.integrate import cumulative_trapezoid

fig, ax = plt.subplots(1, 2, figsize=(11, 3.9))
Cxx_ex, Cvv_ex = trap_exact(t_trap, gamma_trap)

ax[0].plot(t_trap[::4], Cxx_trap[::4], 'o', ms=3.5, color='steelblue', label=r'$\langle x(0)\, x(t) \rangle$, simulation')
ax[0].plot(t_trap[::4], Cvv_trap[::4], 's', ms=3.5, color='darkorange', label=r'$\langle v(0)\, v(t) \rangle$, simulation')
ax[0].plot(t_trap, Cxx_ex, 'k-', lw=1.2, label='exact')
ax[0].plot(t_trap, Cvv_ex, 'k-', lw=1.2)
ax[0].axhline(0, color='0.5', lw=0.6)
ax[0].set(xlabel='time $t$', ylabel='correlation function', title=r'Harmonic trap, $\omega_0 = 1$, $\gamma = 0.5$')
ax[0].legend(fontsize=9)

ax[1].plot(t_free, cumulative_trapezoid(C_long, t_free, initial=0), color='steelblue', lw=2, label='free particle')
ax[1].plot(t_trap, cumulative_trapezoid(Cvv_trap, t_trap, initial=0), color='darkorange', lw=2, label='trapped particle')
ax[1].axhline(kBT / gamma_free, color='k', ls='--', lw=1, label=r'$k_B T / m\gamma$')
ax[1].axhline(0, color='0.5', lw=0.6)
ax[1].set(xlabel='upper limit $t$', ylabel=r'$\int_0^t \langle v(0)\, v(s) \rangle\, ds$', title='Running integral of the VACF')
ax[1].legend(fontsize=9, loc='center right')

for a in ax:
    a.grid(True, ls=':', alpha=0.5)
fig.tight_layout()
plt.show()
```

In the trap both correlation functions oscillate at $\omega_1$ and decay at the rate $\gamma/2$. The velocity turns around because the spring pulls the particle back: a positive velocity now predicts a negative velocity half a period later. The right panel integrates the two velocity autocorrelation functions. For the free particle the integral climbs to $k_B T/m\gamma$. For the trapped particle the negative lobes cancel the positive ones and the integral returns to zero. The next section explains why these two numbers matter.

## Green–Kubo: transport coefficients from fluctuations

### Diffusion

The displacement of a particle is the time integral of its velocity, $x(t) - x(0) = \int_0^t v(s)\, ds$. Square it and average:

$$
\big\langle [x(t) - x(0)]^2 \big\rangle = \int_0^t \!\! \int_0^t \langle v(s)\, v(s') \rangle\, ds\, ds' = 2 \int_0^t (t - \tau)\, C_{vv}(\tau)\, d\tau .
$$

The second step uses stationarity: the integrand depends only on $\tau = |s - s'|$, and a lag $\tau$ occurs with weight $2(t - \tau)$ inside the square. Now differentiate with respect to $t$:

$$
\frac{d}{dt} \big\langle [x(t) - x(0)]^2 \big\rangle = 2 \int_0^t C_{vv}(\tau)\, d\tau .
$$

At long times the left side is the slope of the mean squared displacement, $2D$ in one dimension. This gives the **Green–Kubo relation** for the diffusion coefficient:

$$
\boxed{\; D = \int_0^\infty \langle v_x(0)\, v_x(t) \rangle\, dt = \frac{1}{3} \int_0^\infty \langle \mathbf{v}(0) \cdot \mathbf{v}(t) \rangle\, dt \;}
$$

The Einstein relation used on the [Lennard-Jones page](../5_fluids/05_lj_fluid.md), $\langle |\Delta \mathbf{r}|^2 \rangle \to 6Dt$, and the Green–Kubo relation are two readings of one identity. The mean squared displacement is the double time integral of the VACF; the VACF is half the second derivative of the mean squared displacement.

Written as $D = \langle v_x^2 \rangle\, \tau_c = (k_B T/m)\, \tau_c$, the formula says that a particle diffuses with its thermal velocity for as long as it remembers it. For the Langevin particle $\tau_c = 1/\gamma$, and

$$
D = \frac{k_B T}{m \gamma} ,
$$

the plateau reached by the blue curve above. For the trapped particle the integral vanishes and $D = 0$: a bound particle does not diffuse, and the VACF knows it.

### A real liquid: the Lennard-Jones fluid

A Langevin particle forgets its velocity exponentially because the bath was assumed to have no memory. A molecule in a real liquid is surrounded by neighbors that it has to push out of the way, and they push back. To see what that does to the VACF we run the Lennard-Jones fluid of the [previous page](../5_fluids/05_lj_fluid.md): 108 particles, velocity Verlet, a thermostat while the lattice melts and constant energy afterwards. The force loop is written out and compiled, since we need ten times more steps than before.

```{code-cell} python
:tags: [hide-input]
@njit
def lj_forces(pos, L, rc2):
    '''Lennard-Jones forces with the minimum image convention and a cutoff.'''
    N = pos.shape[0]
    F = np.zeros((N, 3))
    d = np.empty(3)
    for i in range(N - 1):
        for j in range(i + 1, N):
            r2 = 0.0
            for k in range(3):
                d[k] = pos[i, k] - pos[j, k]
                d[k] -= L * np.round(d[k] / L)            # closest periodic image
                r2 += d[k] * d[k]
            if r2 < rc2:
                inv6 = 1.0 / r2**3
                f_over_r = 48 * inv6 * (inv6 - 0.5) / r2
                for k in range(3):
                    F[i, k] += f_over_r * d[k]
                    F[j, k] -= f_over_r * d[k]
    return F


@njit
def lj_md(pos, vel, L, dt, n_steps, T_rescale, save_every):
    '''Velocity Verlet for the LJ fluid; pos and vel are updated in place. Positions are not
    folded back into the box, so the saved trajectory is unwrapped.
    T_rescale > 0: rescale the velocities to that temperature at every step.'''
    N = pos.shape[0]
    rc2 = min(2.5, L / 2)**2
    n_save = n_steps // save_every
    pos_traj, vel_traj = np.empty((n_save, N, 3)), np.empty((n_save, N, 3))
    F = lj_forces(pos, L, rc2)
    for step in range(n_steps):
        vel += 0.5 * dt * F
        pos += dt * vel
        F = lj_forces(pos, L, rc2)
        vel += 0.5 * dt * F
        if T_rescale > 0:
            vel *= np.sqrt(T_rescale * (3 * N - 3) / np.sum(vel**2))
        if step % save_every == 0:
            pos_traj[step // save_every] = pos
            vel_traj[step // save_every] = vel
    return pos_traj, vel_traj
```

Two densities are simulated at $T \approx 1$: $\rho = 0.88$, the dense liquid whose structure was studied on the previous page, and $\rho = 0.7$, the state point at which that page measured $D$ from the mean squared displacement. For each we compute $D$ twice from the same trajectory: from the integral of the VACF, and from the slope of the mean squared displacement.

```{code-cell} python
:tags: [hide-input]
def lj_transport(rho, seed, n_cell=3, T=1.0, dt=0.005, n_therm=2000, n_prod=40000, save_every=2, max_lag=800):
    '''Melt an FCC lattice, run at constant energy, return the VACF and the MSD.'''
    N = 4 * n_cell**3
    L = (N / rho)**(1 / 3)
    base = np.array([[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]])
    pos = np.array([b + [i, j, k] for i in range(n_cell) for j in range(n_cell)
                    for k in range(n_cell) for b in base]) * (L / n_cell)
    vel = np.sqrt(T) * np.random.default_rng(seed).standard_normal((N, 3))
    vel -= vel.mean(axis=0)                                   # zero total momentum

    lj_md(pos, vel, L, dt, n_therm, T, n_therm)               # thermostat on: melt the lattice
    r, v = lj_md(pos, vel, L, dt, n_prod, 0.0, save_every)    # thermostat off: production

    t = np.arange(max_lag) * save_every * dt
    vacf = sum(autocorrelation(v[:, :, k], max_lag) for k in range(3))     # <v(0).v(t)>, averaged over particles
    lags = np.arange(8, max_lag, 8)
    msd = np.array([np.mean(np.sum((r[lag:] - r[:-lag])**2, axis=-1)) for lag in lags])
    T_measured = np.mean(np.sum(v**2, axis=(1, 2))) / (3 * N - 3)
    return dict(rho=rho, T=T_measured, t=t, vacf=vacf, t_msd=t[lags], msd=msd)


runs = [lj_transport(0.88, seed=0), lj_transport(0.70, seed=0)]
for run in runs:
    run['D_running'] = cumulative_trapezoid(run['vacf'], run['t'], initial=0) / 3
    run['D_GK'] = run['D_running'][run['t'] > 2].mean()                    # plateau of the integral
    fit = run['t_msd'] > 2
    run['D_E'] = np.polyfit(run['t_msd'][fit], run['msd'][fit], 1)[0] / 6  # slope of the MSD
    print(f"rho = {run['rho']:.2f}, T = {run['T']:.3f}:   D (Green-Kubo) = {run['D_GK']:.4f}"
          f"   D (Einstein) = {run['D_E']:.4f}")
```

```{code-cell} python
:tags: [hide-input]
# fig: lr_green_kubo
# VACF of the Lennard-Jones fluid at two densities, and D from its integral and from the MSD
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
colors = ['crimson', 'steelblue']

for run, col in zip(runs, colors):
    ax[0].plot(run['t'], run['vacf'] / run['vacf'][0], color=col, lw=2, label=fr"$\rho = {run['rho']:.2f}$")
    # derivative of the MSD divided by 6: the same quantity as the running integral
    tm, slope = run['t_msd'], np.gradient(run['msd'], run['t_msd']) / 6
    ax[1].plot(run['t'], run['D_running'], color=col, lw=2,
               label=fr"$\rho = {run['rho']:.2f}$: $\frac{{1}}{{3}}\int_0^t \langle \mathbf{{v}}(0)\cdot\mathbf{{v}}(s)\rangle ds$")
    ax[1].plot(tm[1::6], slope[1::6], 'o', ms=4.5, mfc='white', color=col, label=r'$\frac{1}{6}\, d\,\mathrm{MSD}/dt$' if col == 'crimson' else None)
    ax[1].axhline(run['D_E'], color=col, ls=':', lw=1)

gam_eff = runs[0]['T'] / runs[0]['D_GK']
ax[0].plot(runs[0]['t'], np.exp(-gam_eff * runs[0]['t']), 'k--', lw=1.2, label=r'Langevin particle with the same $D$')
ax[0].axhline(0, color='0.5', lw=0.6)
ax[0].set(xlabel='time (LJ units)', ylabel=r'$\langle \mathbf{v}(0)\cdot\mathbf{v}(t)\rangle \,/\, \langle v^2 \rangle$',
          xlim=(0, 1.0), title='Velocity autocorrelation function')
ax[0].annotate('cage: the velocity is reversed', xy=(0.19, -0.125), xytext=(0.3, -0.2), fontsize=9,
               arrowprops=dict(arrowstyle='->', lw=0.8))
ax[0].set_ylim(-0.27, 1.05)
ax[0].legend(fontsize=9)

ax[1].set(xlabel='time (LJ units)', ylabel='$D(t)$', xlim=(0, 4), ylim=(0, 0.13),
          title='Green–Kubo integral and Einstein slope')
ax[1].legend(fontsize=8, loc='center right')
for a in ax:
    a.grid(True, ls=':', alpha=0.5)
fig.tight_layout()
plt.show()
```

At $\rho = 0.7$ the VACF decays to zero and stays there. At $\rho = 0.88$ it becomes **negative** after $t \approx 0.1$: a particle that moves forward hits the cage of its neighbors and, more often than not, is sent back. The negative lobe subtracts from the integral, so the dense liquid diffuses almost three times more slowly although its particles have the same thermal velocity.

This backscattering is absent from the Langevin model. The dashed line is the exponential VACF of a Langevin particle with the same temperature and the same $D$ as the dense liquid: it is a different function with the same area. A white-noise bath has no memory, and a cage is a memory. Describing it requires a friction that depends on the history of the velocity, the generalized Langevin equation, which is beyond this course.

In the right panel the running Green–Kubo integral (lines) and the derivative of the mean squared displacement (circles) coincide at all times, as the identity above requires. Both level off after $t \approx 1$ at the value obtained from a straight-line fit to the mean squared displacement (dotted). The $\rho = 0.7$ value is close to the $D \approx 0.09$ found on the previous page from a shorter run.

:::{admonition} **Which route to use?**
:class: tip

The two estimates use the same data and have comparable statistical errors. The mean squared displacement is the easier one to read: a straight line whose slope is $D$. The Green–Kubo integrand shows the mechanism, here the cage. The integral has to be cut off: beyond the correlation time the VACF is noise, and integrating noise adds an error that grows as the square root of the upper limit.
:::

### Other transport coefficients

Every linear transport coefficient is the time integral of the autocorrelation function of a flux, measured at equilibrium:

| Coefficient | Flux | Green–Kubo relation |
|:---|:---|:---|
| Diffusion $D$ | velocity of one particle | $D = \dfrac{1}{3} \displaystyle\int_0^\infty \langle \mathbf{v}(0) \cdot \mathbf{v}(t) \rangle\, dt$ |
| Shear viscosity $\eta$ | off-diagonal stress $P_{xy}$ | $\eta = \dfrac{V}{k_B T} \displaystyle\int_0^\infty \langle P_{xy}(0)\, P_{xy}(t) \rangle\, dt$ |
| Electrical conductivity $\sigma$ | charge current $\mathbf{J} = \sum_i q_i \mathbf{v}_i$ | $\sigma = \dfrac{1}{3 V k_B T} \displaystyle\int_0^\infty \langle \mathbf{J}(0) \cdot \mathbf{J}(t) \rangle\, dt$ |

No shear is applied and no field is switched on. The viscosity of a liquid is contained in the way its stress fluctuates when it is left alone.

## Onsager's regression hypothesis

Why should a coefficient that describes the response to a perturbation be computable from an unperturbed system? In 1931 Lars Onsager proposed the answer as a hypothesis:

:::{admonition} **Regression hypothesis**
:class: important

The decay of a small deviation from equilibrium that was prepared by an external perturbation follows the same law as the decay of a spontaneous equilibrium fluctuation.
:::

A system has no way of knowing how a deviation arose. If a region of a solution has slightly too much solute, the excess spreads by the same molecular motion whether an experimenter injected it or a fluctuation put it there. We already met one case: the correlation function of the trapped particle obeys the equation of the noise-free damped oscillator.

In formulas: prepare the system with a small constant force $f$ that couples to the observable $A$, so that the energy is $H_0 - f A$, and switch the force off at $t = 0$. The hypothesis says that the average of any observable $B$ relaxes as

$$
\boxed{\; \langle \Delta B(t) \rangle = \beta f\, \langle \delta A(0)\, \delta B(t) \rangle_0 = \beta f\, C_{AB}(t), \qquad t > 0 \;}
$$

where $\Delta B = B - \langle B \rangle_0$ and the correlation function on the right is that of the unperturbed system. Within classical statistical mechanics this is a theorem for small $f$.

:::{admonition} **Derivation**
:class: dropdown

At $t = 0$ the system is in equilibrium **with the force on**, so its microstates are distributed as $e^{-\beta (H_0 - f A)}$. After $t = 0$ each microstate evolves under $H_0$ alone. The average of $B$ at time $t$ is therefore an average over initial conditions with the biased weight,

$$
\langle B(t) \rangle = \frac{\big\langle B(t)\, e^{\beta f A(0)} \big\rangle_0}{\big\langle e^{\beta f A(0)} \big\rangle_0} ,
$$

where $\langle \cdot \rangle_0$ is the equilibrium average of the unperturbed system and $B(t)$ is the value of $B$ a time $t$ after the microstate at which $A(0)$ is evaluated. Expand both exponentials to first order in $f$:

$$
\langle B(t) \rangle \approx \frac{\langle B \rangle_0 + \beta f\, \langle A(0) B(t) \rangle_0}{1 + \beta f\, \langle A \rangle_0}
\approx \langle B \rangle_0 + \beta f \big[ \langle A(0) B(t) \rangle_0 - \langle A \rangle_0 \langle B \rangle_0 \big] .
$$

The bracket is $\langle \delta A(0)\, \delta B(t) \rangle_0$. The next term in the expansion is of order $f^2$ and involves a three-point correlation function; it is what limits the range of linear response.
:::

## Linear response

### The response function

A force that is switched off at $t = 0$ is one particular history. For an arbitrary weak force $f(t)$, the most general linear and causal relation between the force and the average of $B$ is

$$
\langle \Delta B(t) \rangle = \int_{-\infty}^{t} \chi_{BA}(t - t')\, f(t')\, dt' .
$$

The **response function** $\chi_{BA}(t)$ is the response to an impulse: for $f(t') = \delta(t')$ the integral gives $\langle \Delta B(t) \rangle = \chi_{BA}(t)$. Linearity means that the responses to kicks at different times add up. Causality means that $\chi(t) = 0$ for $t < 0$.

### The fluctuation–dissipation theorem

Apply this to the step, $f(t') = f$ for $t' < 0$ and zero afterwards: $\langle \Delta B(t) \rangle = f \int_t^\infty \chi_{BA}(s)\, ds$. The regression result says the same quantity equals $\beta f\, C_{AB}(t)$. Differentiating both with respect to $t$ gives the classical **fluctuation–dissipation theorem** (FDT):

$$
\boxed{\; \chi_{BA}(t) = -\beta\, \frac{d}{dt}\, \langle \delta A(0)\, \delta B(t) \rangle_0 \qquad (t > 0) \;}
$$

The left side describes how the system responds when it is driven. The right side is a property of the system at rest. Nothing about the perturbation appears on the right except the variable it couples to.

For the harmonically bound particle with $A = B = x$,

$$
\chi_{xx}(t) = -\beta\, \dot{C}_{xx}(t) = \frac{1}{m \omega_1}\, e^{-\gamma t/2} \sin \omega_1 t .
$$

The temperature has cancelled, and what remains is the textbook impulse response of a damped mechanical oscillator. For a harmonic system the average response does not care about the noise at all.

### The static limit

Leave a constant force on forever. The response is $\langle \Delta B \rangle = f \int_0^\infty \chi_{BA}(s)\, ds = \chi_{BA}^{\text{static}}\, f$, and integrating the FDT gives

$$
\chi_{BA}^{\text{static}} = \beta\, C_{AB}(0) = \beta\, \langle \delta A\, \delta B \rangle .
$$

This is the static fluctuation formula of the equilibrium chapters, recovered as the zero-frequency limit of the dynamic theorem. For the magnet $A = B = M$ and the force is the field, which gives $\chi = \beta \langle \delta M^2 \rangle$. For the trapped particle the formula reads $\langle \Delta x \rangle = \beta \langle x^2 \rangle f = f/k$, which is Hooke's law.

:::{admonition} **Example: calibrating an optical trap from fluctuations**
:class: tip

A polystyrene bead of diameter 1 μm is held in an optical trap in water at 298 K ($k_B T = 4.11$ pN·nm). A camera records a root-mean-square displacement of 10 nm along $x$. What is the stiffness of the trap, and how fast does the bead relax?

**Stiffness.** The static FDT, $\langle x^2 \rangle = k_B T/k$, gives

$$
k = \frac{k_B T}{\langle x^2 \rangle} = \frac{4.11\ \text{pN}\cdot\text{nm}}{(10\ \text{nm})^2} = 0.041\ \text{pN/nm} .
$$

No force was applied: the thermal motion measures the spring.

**Relaxation.** The bead is overdamped, so $C_{xx}(t) = \langle x^2 \rangle\, e^{-t/\tau}$ with $\tau = \zeta/k$ and Stokes friction $\zeta = 6 \pi \eta a$. With $\eta = 0.89$ mPa·s and $a = 0.5$ μm, $\zeta = 8.4 \times 10^{-6}$ pN·s/nm and

$$
\tau = \frac{\zeta}{k} = \frac{8.4 \times 10^{-6}}{0.041}\ \text{s} = 0.20\ \text{ms} .
$$

By the regression hypothesis this is also the time the bead takes to return after being pushed aside.
:::

### The Einstein relation

Pull a free Brownian particle with a constant force $f$. It reaches a drift velocity $\langle v \rangle = \mu f$, where $\mu$ is the **mobility**. Here the force couples to $A = x$ and we observe $B = v$, so

$$
\chi_{vx}(t) = -\beta\, \frac{d}{dt} \langle x(0)\, v(t) \rangle = \beta\, \langle v(0)\, v(t) \rangle ,
$$

using the stationarity identity. The static limit is $\mu = \beta \int_0^\infty C_{vv}(t)\, dt$, and by Green–Kubo the integral is $D$:

$$
\boxed{\; \mu = \frac{D}{k_B T} \;}
$$

This is the **Einstein relation**. Mobility is a response to a force. Diffusion happens with no force at all. They are tied together because the same molecular collisions cause both. For the Langevin particle $\mu = 1/m\gamma$, the inverse of the friction coefficient.

```{code-cell} python
:tags: [hide-input]
# Constant force on a free Langevin particle: drift velocity against the Einstein relation
f_pull = 0.5
_, v_pulled = baoab(0.0, 0.0, 4_000_000, dt, kBT, gamma_free, 0.0, 0.0, f_pull, 0.0, 3)
D_GK = cumulative_trapezoid(C_long, t_free, initial=0)[-1]
print(f'drift velocity <v> = {v_pulled[burn:].mean():.3f}')
print(f'D f / k_B T        = {D_GK * f_pull / kBT:.3f}   with D = {D_GK:.3f} from the unforced VACF')
print(f'exact, f / m gamma = {f_pull / gamma_free:.3f}')
```

### Numerical test of the regression hypothesis

The test is a direct one. Hold the particle with a constant force $f$ until it has equilibrated, switch the force off, record $x(t)$, and repeat $M$ times to average out the noise. Then compare $\langle x(t) \rangle / \beta f$ with the autocorrelation function $C_{xx}(t)$ of a separate run in which nothing was ever done to the particle.

```{code-cell} python
:tags: [hide-input]
@njit
def release(M, t_on, t_off, dt, kBT, gamma, k2, k4, f, seed):
    '''Average of x(t) over M repetitions: constant force f for a time t_on, then no force.'''
    np.random.seed(seed)
    n_on, n_off = int(t_on / dt), int(t_off / dt)
    mean_x = np.zeros(n_off)
    x, v = 0.0, 0.0
    for i in range(M):
        xs, vs = baoab(x, v, n_on, dt, kBT, gamma, k2, k4, f, 0.0, -1)                 # force on
        xs, vs = baoab(xs[-1], vs[-1], n_off, dt, kBT, gamma, k2, k4, 0.0, 0.0, -1)    # force off
        mean_x += xs
        x, v = xs[-1], vs[-1]
    return mean_x / M


t_on, t_off = 24.0, 16.0
t_rel = (np.arange(int(t_off / dt)) + 1) * dt

# Harmonic trap: U = x^2/2
f_harm = 1.0
relax_harm = release(50_000, t_on, t_off, dt, kBT, gamma_trap, 1.0, 0.0, f_harm, 4)

# Anharmonic well: U = x^2/2 + x^4/4, weak and strong forces
x_anh, _ = baoab(0.0, 0.0, 4_000_000, dt, kBT, gamma_trap, 1.0, 1.0, 0.0, 0.0, 5)
Cxx_anh = autocorrelation(x_anh[burn:] - x_anh[burn:].mean(), len(t_rel) + 1)
var_anh, Cxx_anh = Cxx_anh[0], Cxx_anh[1:]                 # C(0), and C(t) at the times of the release data
forces_anh = [0.4, 2.0, 5.0]
relax_anh = [release(M, t_on, t_off, dt, kBT, gamma_trap, 1.0, 1.0, f, 6)
             for f, M in zip(forces_anh, [100_000, 20_000, 20_000])]

print(f'anharmonic well: <x^2> = {var_anh:.3f}')
for f, r in zip(forces_anh, relax_anh):
    print(f'  f = {f:3.1f}:  displacement / (beta f) just after release = {r[0] / f:.3f}')
```

```{code-cell} python
:tags: [hide-input]
# fig: lr_regression
# Relaxation after a force is switched off, against the equilibrium autocorrelation function
fig, ax = plt.subplots(1, 2, figsize=(11, 4))

Cxx_ex, _ = trap_exact(t_rel, gamma_trap)
ax[0].plot(t_trap, Cxx_trap, color='steelblue', lw=3, alpha=0.55, label=r'$C_{xx}(t)$, equilibrium run')
ax[0].plot(t_rel, Cxx_ex, 'k-', lw=1, label=r'$C_{xx}(t)$, exact')
ax[0].plot(t_rel[3::8], relax_harm[3::8] / f_harm, 'o', ms=4.5, mfc='white', color='crimson',
           label=fr'$\langle x(t) \rangle / \beta f$ after release, $f = {f_harm:g}$')
ax[0].set(xlabel='time after the force is switched off', ylabel=r'$\langle x(t) \rangle / \beta f$',
          xlim=(0, 16), title=r'Harmonic trap, $U = x^2/2$')
ax[0].legend(fontsize=9)

ax[1].plot(t_rel, Cxx_anh, color='steelblue', lw=3, alpha=0.55, label=r'$C_{xx}(t)$, equilibrium run')
for f, r, col, mk in zip(forces_anh, relax_anh, ['crimson', 'darkorange', 'seagreen'], ['o', 's', '^']):
    ax[1].plot(t_rel[3::8], r[3::8] / f, mk, ms=4.5, mfc='white', color=col, label=fr'release, $f = {f:g}$')
ax[1].set(xlabel='time after the force is switched off', ylabel=r'$\langle x(t) \rangle / \beta f$',
          xlim=(0, 12), title=r'Anharmonic well, $U = x^2/2 + x^4/4$')
ax[1].legend(fontsize=9)

for a in ax:
    a.axhline(0, color='0.5', lw=0.6)
    a.grid(True, ls=':', alpha=0.5)
fig.tight_layout()
plt.show()
```

In the harmonic trap (left) the released particles retrace the equilibrium correlation function, oscillations included. In the anharmonic well (right) the weak force, $f = 0.4$, does the same: the non-equilibrium relaxation was predicted by a run in which the force never appeared.

The stronger forces show where the theorem stops. At $f = 2$ and $f = 5$ the displacement per unit force is smaller than linear response predicts, because the quartic wall stiffens the well, and the relaxation starts faster, because a particle far up the wall feels a larger restoring force. Linear response requires the energy of the perturbation, $f\,\delta A$, to be small compared with $k_B T$ for typical fluctuations $\delta A$; here that means $f \sqrt{\langle x^2 \rangle} \ll k_B T$, or $f \ll 1.5$. In the harmonic trap the equations of motion are linear, so the result holds for any force; that is a special property of harmonic systems.

## The frequency domain: spectra

Spectroscopy does not kick a sample and watch it relax. It drives the sample at one frequency and measures how much energy is absorbed. The same information is contained in both experiments, and the Fourier transform converts between them.

:::{admonition} **Fourier conventions on this page**
:class: note

$$
\hat{C}(\omega) = \int_{-\infty}^{\infty} C(t)\, e^{i \omega t}\, dt, \qquad
C(t) = \frac{1}{2\pi} \int_{-\infty}^{\infty} \hat{C}(\omega)\, e^{-i \omega t}\, d\omega, \qquad
\chi(\omega) = \int_0^\infty \chi(t)\, e^{i \omega t}\, dt = \chi'(\omega) + i \chi''(\omega) .
$$

Other texts place the $2\pi$ differently, or use $e^{-i\omega t}$ in the forward transform, which changes the sign of $\chi''$. Check the convention before comparing formulas.
:::

### The spectral density

The Fourier transform $\hat{C}(\omega)$ of an autocorrelation function is called the **spectral density** or power spectrum. Because $C(t)$ is real and even, $\hat{C}(\omega)$ is real and even, and $C(0) = \int \hat{C}(\omega)\, d\omega / 2\pi$: the spectral density distributes the variance of $A$ over frequencies. The **Wiener–Khinchin theorem** states that it can be obtained directly from the signal,

$$
\hat{C}(\omega) = \lim_{T \to \infty} \frac{1}{T} \left\langle \left| \int_0^T \delta A(t)\, e^{i \omega t}\, dt \right|^2 \right\rangle ,
$$

which is what a spectrum analyzer measures, and what makes the fast Fourier transform the efficient way to compute a correlation function from a trajectory.

### The fluctuation–dissipation theorem in frequency

Drive the system with $f(t) = f_0 \cos \omega t$. Inserting this into the linear response integral gives

$$
\langle \Delta A(t) \rangle = f_0 \big[ \chi'(\omega) \cos \omega t + \chi''(\omega) \sin \omega t \big] .
$$

The real part $\chi'$ is the response **in phase** with the force. The imaginary part $\chi''$ is the response a quarter period behind. Only the second one absorbs energy. The power delivered by the force, averaged over a period, is

$$
P(\omega) = \overline{f(t)\, \frac{d \langle A \rangle}{dt}} = \tfrac{1}{2}\, \omega\, \chi''(\omega)\, f_0^2 .
$$

Now take the sine transform of the FDT, $\chi(t) = -\beta\, \dot{C}(t)$, and integrate by parts:

$$
\chi''(\omega) = -\beta \int_0^\infty \dot{C}(t) \sin \omega t\, dt = \beta \omega \int_0^\infty C(t) \cos \omega t\, dt
\quad \Longrightarrow \quad
\boxed{\; \chi''(\omega) = \frac{\beta \omega}{2}\, \hat{C}(\omega) \;}
$$

The dissipative part of the response at frequency $\omega$ is proportional to the strength of the spontaneous fluctuations at the same frequency. This is where the theorem gets its name. A system absorbs energy at the frequencies at which it already fluctuates, and

$$
P(\omega) = \frac{\beta\, \omega^2}{4}\, \hat{C}(\omega)\, f_0^2 .
$$

### Two limiting shapes: relaxation and resonance

**Debye relaxation.** If a fluctuation decays exponentially, $C(t) = C(0)\, e^{-|t|/\tau}$, then

$$
\hat{C}(\omega) = \frac{2\, C(0)\, \tau}{1 + \omega^2 \tau^2}, \qquad
\chi(\omega) = \frac{\chi_0}{1 - i \omega \tau}, \qquad
\chi' = \frac{\chi_0}{1 + \omega^2 \tau^2}, \qquad
\chi'' = \frac{\chi_0\, \omega \tau}{1 + \omega^2 \tau^2},
$$

with $\chi_0 = \beta C(0)$ the static susceptibility. The spectral density is a Lorentzian centered at zero frequency, and the loss $\chi''$ is a broad peak at $\omega \tau = 1$. At low frequency the system follows the force and nothing is absorbed; at high frequency it cannot respond at all. This is the shape of the dielectric loss of a polar liquid, where $A$ is the total dipole moment and $\tau$ is the time molecules need to reorient: for liquid water at room temperature $\tau$ is several picoseconds, which places the loss peak in the microwave region. An overdamped particle in a trap is the mechanical analogue, with $\tau = m \gamma/k$.

**Damped oscillator.** For the harmonically bound particle the equation of motion gives $\chi(\omega)$ directly:

$$
\chi(\omega) = \frac{1/m}{\omega_0^2 - \omega^2 - i \gamma \omega}, \qquad
\chi''(\omega) = \frac{\gamma \omega / m}{(\omega_0^2 - \omega^2)^2 + \gamma^2 \omega^2}, \qquad
\hat{C}_{xx}(\omega) = \frac{2 k_B T}{\omega}\, \chi''(\omega) .
$$

When the friction is weak the loss is a narrow **resonance** at $\omega_0$. When it is strong, $\gamma \gg \omega_0$, the same formula reduces to Debye relaxation with $\tau = \gamma/\omega_0^2$. One model contains both shapes.

Both are checked below from equilibrium trajectories. The spectral density is estimated with Welch's method, which cuts the trajectory into segments and averages their periodograms.

```{code-cell} python
:tags: [hide-input]
from scipy.signal import welch

def spectral_density(x, dt, nperseg=2**15):
    '''Two-sided spectral density C(omega) of the signal x, in the convention of this page.'''
    freq, S = welch(x, fs=1 / dt, nperseg=nperseg)        # one-sided, per unit frequency in Hz
    return 2 * np.pi * freq[2:], S[2:] / 2                # omega, and C(omega) = S / 2 (lowest bins dropped)

def chi_oscillator(w, gamma, w0=1.0):
    '''Complex susceptibility of the damped oscillator (m = 1).'''
    return 1.0 / (w0**2 - w**2 - 1j * gamma * w)

spectra = {}
for gamma in (0.5, 10.0):                                 # resonance, and relaxation
    x_eq, _ = baoab(0.0, 0.0, 4_000_000, dt, kBT, gamma, 1.0, 0.0, 0.0, 0.0, 7)
    spectra[gamma] = spectral_density(x_eq[burn:], dt)
```

```{code-cell} python
:tags: [hide-input]
# fig: lr_spectrum
# Spectral density and loss chi'' of the harmonically bound particle: relaxation and resonance
def log_bin(w, y, per_decade=12):
    '''Average a noisy spectrum inside logarithmically spaced bins.'''
    edges = 10**np.arange(np.log10(w[0]), np.log10(w[-1]) + 1e-9, 1 / per_decade)
    idx = np.digitize(w, edges)
    keep = [i for i in np.unique(idx) if np.sum(idx == i) > 0]
    return np.array([w[idx == i].mean() for i in keep]), np.array([y[idx == i].mean() for i in keep])

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
w_line = np.logspace(-2.4, 1.2, 600)
labels = {0.5: r'$\gamma = 0.5$: resonance', 10.0: r'$\gamma = 10$: relaxation'}
cols = {0.5: 'crimson', 10.0: 'steelblue'}

for gamma, (w, C) in spectra.items():
    wb, Cb = log_bin(w, C)
    chi2 = chi_oscillator(w_line, gamma).imag
    ax[0].loglog(wb, Cb, 'o', ms=4, mfc='white', color=cols[gamma], label=labels[gamma])
    ax[0].loglog(w_line, 2 * kBT * chi2 / w_line, '-', lw=1.3, color=cols[gamma])
    ax[1].semilogx(wb, 0.5 * wb * Cb / kBT, 'o', ms=4, mfc='white', color=cols[gamma],
                   label=r'$\beta\omega\, \hat{C}_{xx}(\omega)/2$, ' + labels[gamma].split(':')[1].strip())
    ax[1].semilogx(w_line, chi2, '-', lw=1.3, color=cols[gamma])

tau = 10.0
ax[0].loglog(w_line, 2 * kBT * tau / (1 + (w_line * tau)**2), 'k:', lw=1.3, label=r'Debye, $\tau = \gamma/\omega_0^2$')
ax[1].semilogx(w_line, w_line * tau / (1 + (w_line * tau)**2), 'k:', lw=1.3, label='Debye')
ax[0].set(xlabel=r'frequency $\omega$', ylabel=r'$\hat{C}_{xx}(\omega)$', xlim=(4e-3, 15), ylim=(1e-5, 60),
          title='Spectral density of the equilibrium fluctuations')
ax[1].set(xlabel=r'frequency $\omega$', ylabel=r"$\chi''(\omega)$", xlim=(4e-3, 15),
          title=r"Loss $\chi''$: points from fluctuations, lines exact")
ax[0].legend(fontsize=9, loc='lower left')
ax[1].legend(fontsize=9, loc='upper left')
for a in ax:
    a.grid(True, ls=':', alpha=0.5)
fig.tight_layout()
plt.show()
```

The points are spectra of trajectories on which no force acted; the lines are the exact susceptibilities. With strong friction the fluctuation spectrum is flat up to $\omega \approx 1/\tau = 0.1$ and falls as $\omega^{-2}$ beyond, and the loss is the Debye peak at $\omega\tau = 1$. Only above $\omega \approx 3$ does the trajectory fall below the Debye line: there the inertia of the particle, which the Debye model ignores, begins to matter. With weak friction the spectral weight collects in a resonance at $\omega_0 = 1$.

### Absorption: driving the oscillator

The last test is the spectroscopic one. Drive the weakly damped oscillator at a frequency $\omega$, wait for the transient to die, and measure two things: the average response as a function of the phase of the drive, and the average power $\overline{f(t)\, v(t)}$ delivered by the force. Then compare with what the **undriven** fluctuations predict.

```{code-cell} python
:tags: [hide-input]
f0, gamma = 0.5, 0.5
w_drive = np.array([0.4, 0.6, 0.8, 0.9, 1.0, 1.1, 1.2, 1.4, 1.7, 2.0])
power, folded = [], {}

for i, w in enumerate(w_drive):
    n = int(round(4000 * 2 * np.pi / w / dt))                     # 4000 periods
    x_dr, v_dr = baoab(0.0, 0.0, n, dt, kBT, gamma, 1.0, 0.0, f0, w, 20 + i)
    t_dr = (np.arange(n) + 1) * dt
    x_dr, v_dr, t_dr = x_dr[2 * burn:], v_dr[2 * burn:], t_dr[2 * burn:]
    power.append(np.mean(f0 * np.cos(w * t_dr) * v_dr))            # work done on the particle per unit time
    if w in (0.4, 1.0, 2.0):                                       # average x at fixed phase of the drive
        phase = (w * t_dr) % (2 * np.pi)
        bins = np.linspace(0, 2 * np.pi, 25)
        which = np.digitize(phase, bins) - 1
        folded[w] = (0.5 * (bins[1:] + bins[:-1]), np.array([x_dr[which == b].mean() for b in range(24)]))

power = np.array(power)
```

```{code-cell} python
:tags: [hide-input]
# fig: lr_absorption
# Driven oscillator: in-phase and out-of-phase response, and the absorption line
fig, ax = plt.subplots(1, 2, figsize=(11, 4))

ph = np.linspace(0, 2 * np.pi, 200)
ax[0].plot(ph, f0 * np.cos(ph), color='0.6', lw=1.2, ls='--', label='force $f(t)$')
for w, col in zip((0.4, 1.0, 2.0), ('steelblue', 'crimson', 'seagreen')):
    chi = chi_oscillator(w, gamma)
    ax[0].plot(*folded[w], 'o', ms=4, mfc='white', color=col, label=fr'$\langle x \rangle$, $\omega = {w:g}$')
    ax[0].plot(ph, f0 * (chi.real * np.cos(ph) + chi.imag * np.sin(ph)), '-', lw=1.2, color=col)
ax[0].set(xlabel=r'phase of the drive, $\omega t$', ylabel=r'$\langle x \rangle$',
          title=r"Response: lines are $f_0[\chi' \cos\omega t + \chi'' \sin\omega t]$")
ax[0].set_xticks([0, np.pi / 2, np.pi, 3 * np.pi / 2, 2 * np.pi], ['0', r'$\pi/2$', r'$\pi$', r'$3\pi/2$', r'$2\pi$'])
ax[0].legend(fontsize=8.5, ncol=2, loc='lower left')

w, C = spectra[0.5]
sel = (w > 0.3) & (w < 2.2)
wb, Cb = log_bin(w[sel], C[sel], per_decade=40)
ax[1].plot(wb, wb**2 * Cb * f0**2 / (4 * kBT), '-', color='steelblue', lw=3, alpha=0.55,
           label=r'predicted from fluctuations: $\beta\omega^2 \hat{C}_{xx}(\omega) f_0^2/4$')
w_fine = np.linspace(0.3, 2.2, 400)
ax[1].plot(w_fine, 0.5 * w_fine * chi_oscillator(w_fine, gamma).imag * f0**2, 'k-', lw=1, label=r"exact, $\omega\chi'' f_0^2/2$")
ax[1].plot(w_drive, power, 'o', ms=6, mfc='white', color='crimson', label='measured in driven runs')
ax[1].annotate('', xy=(1 + gamma / 2, f0**2 / (4 * gamma)), xytext=(1 - gamma / 2, f0**2 / (4 * gamma)),
               arrowprops=dict(arrowstyle='<->', lw=0.9))
ax[1].text(1.0, f0**2 / (4 * gamma) - 0.022, r'width $\approx \gamma$', ha='center', fontsize=9)
ax[1].set(xlabel=r'driving frequency $\omega$', ylabel='absorbed power', xlim=(0.3, 2.2), ylim=(0, 0.36),
          title='Absorption line')
ax[1].legend(fontsize=8.5, loc='upper right')

for a in ax:
    a.grid(True, ls=':', alpha=0.5)
fig.tight_layout()
plt.show()
```

Well below resonance the particle follows the force in phase, well above it moves in antiphase, and in neither case is much energy absorbed. At resonance the response lags by a quarter period, the velocity is in phase with the force, and the absorption is at its maximum. The measured absorption line (circles) is reproduced by the spectrum of the equilibrium fluctuations (thick line), which was computed before any drive was applied.

The line has a width. Near the resonance,

$$
P(\omega) \propto \omega\, \chi''(\omega) \approx \frac{1}{2m}\, \frac{\gamma/2}{(\omega - \omega_0)^2 + (\gamma/2)^2} ,
$$

a Lorentzian whose full width at half maximum is $\gamma$. The correlation function decays as $e^{-\gamma t/2}$, so **the width of a spectral line is the decay rate of the correlation function behind it**: a narrow line means long memory.

### Infrared spectra

This is how a vibrational spectrum is computed from a simulation. Light couples to the dipole moment $\boldsymbol{\mu}$ of the sample through the energy $-\boldsymbol{\mu} \cdot \mathbf{E}(t)$, so in the language of this page $A = \boldsymbol{\mu}$ and the force is the electric field. In the classical limit the absorption at frequency $\omega$ is

$$
\alpha(\omega) \propto \omega\, \chi''_{\mu\mu}(\omega) \propto \beta\, \omega^2 \int_{-\infty}^{\infty} \langle \boldsymbol{\mu}(0) \cdot \boldsymbol{\mu}(t) \rangle\, e^{i \omega t}\, dt .
$$

**An infrared absorption spectrum is the Fourier transform of the dipole autocorrelation function.** Run an equilibrium simulation, save the total dipole moment, Fourier transform its autocorrelation function, and the result has a peak for every vibration that modulates the dipole, with a width set by how quickly that vibration loses its phase in the liquid. The oscillator above is the model of one such band: a charged mass on a spring, damped by its surroundings. Real spectra need more care than this sketch suggests: the dipole moment has to come from a good model of the electronic structure, and nuclear quantum effects are added as frequency-dependent correction factors.

The theorem of this page holds near equilibrium. The [fluctuation theorems](04_fluctuation_theorems.md) at the end of the module are its extension to systems driven arbitrarily far from equilibrium.

## Takeaways

- **A time correlation function** $C_{AB}(t) = \langle \delta A(0)\, \delta B(t) \rangle$ starts at a static variance and decays as the system forgets. Estimated from a trajectory, its error is about $C(0)\sqrt{\tau_c/T_{\text{run}}}$ at every lag, so the tail is the least reliable part.
- **Green–Kubo:** transport coefficients are time integrals of equilibrium flux correlations. $D = \int_0^\infty \langle v_x(0) v_x(t) \rangle\, dt$ is the same statement as the Einstein relation for the mean squared displacement. In a dense liquid the VACF turns negative because particles rebound from the cage of their neighbors.
- **Onsager regression:** a small deviation prepared by a force $f$ relaxes as $\langle \Delta B(t) \rangle = \beta f\, C_{AB}(t)$, the decay law of spontaneous fluctuations.
- **Fluctuation–dissipation theorem:** $\chi(t) = -\beta\, dC/dt$. Its static limit is susceptibility $= \beta \times$ variance; applied to a pulled particle it gives the Einstein relation $\mu = D/k_B T$.
- **In frequency:** $\chi''(\omega) = \tfrac{1}{2}\beta\omega\, \hat{C}(\omega)$. A system absorbs energy at the frequencies at which it fluctuates, so an absorption spectrum is the Fourier transform of an equilibrium correlation function, and a line width is a decay rate.
- **Limits:** all of this is first order in the perturbation. It fails when the perturbation energy is no longer small compared with $k_B T$.

## Problems

1. **Stationarity at work.** (a) Show from stationarity that $\langle A(0)\, \dot{A}(0) \rangle = 0$ for any observable, and that $\ddot{C}_{xx}(t) = -C_{vv}(t)$. (b) Starting from the $C_{xx}(t)$ of the harmonically bound particle given on this page, derive $C_{vv}(t)$ and show that $\int_0^\infty C_{vv}(t)\, dt = 0$ without evaluating the integral explicitly. (c) Explain in two sentences why the mean squared displacement of a trapped particle saturates, and at what value.

2. **Green–Kubo.** Write a simulation of a free Langevin particle and compute $D$ in two ways, from the integral of the VACF and from the slope of the mean squared displacement, for $\gamma = 0.2$, $1$ and $5$ at $k_B T/m = 1$. Verify both against $D = k_B T/m\gamma$. Then compute the Green–Kubo estimate as a function of the upper limit of the integral for ten independent runs, and verify that the spread between runs grows as the square root of the upper limit. State which checks you used to validate the simulation.

3. **Debye relaxation.** A correlation function decays as $C(t) = C(0)\, e^{-|t|/\tau}$. (a) Derive $\chi(t)$, $\chi'(\omega)$ and $\chi''(\omega)$ from the fluctuation–dissipation theorem and confirm that $\chi''(\omega) = \tfrac{1}{2}\beta\omega\, \hat{C}(\omega)$. (b) Show that $\chi''$ is largest at $\omega\tau = 1$ and that its maximum is half the static susceptibility. (c) Show that a plot of $\chi''$ against $\chi'$ (a Cole–Cole plot) is a semicircle.

4. **Where linear response ends.** For a particle in the quartic well $U(x) = x^4/4$ at $k_B T = 1$, run the release experiment of this page for a range of forces. (a) Verify that for the weakest force the relaxation agrees with $\beta f\, C_{xx}(t)$ from an independent equilibrium run. (b) Find the force at which the static displacement deviates from $\beta f \langle x^2 \rangle$ by 10%. (c) Compare with the next term of the expansion, $\langle x \rangle_f = \beta f \langle x^2 \rangle + \tfrac{1}{6} (\beta f)^3 \big[ \langle x^4 \rangle - 3 \langle x^2 \rangle^2 \big]$, where the averages are those of the unperturbed well and can be computed by numerical integration.

5. **Line shape and dephasing.** The dipole autocorrelation function of a vibrational band is $C(t) = C(0)\, e^{-|t|/T_2} \cos \omega_0 t$. (a) Compute $\hat{C}(\omega)$ and show that for $\omega_0 T_2 \gg 1$ the band is a Lorentzian centered at $\omega_0$ with full width at half maximum $2/T_2$. (b) A band in a liquid has a width of 10 cm$^{-1}$. What is $T_2$ in picoseconds? (c) Simulate the damped oscillator of this page for $\gamma = 0.1$, $0.3$ and $1$, compute the spectrum $\omega^2 \hat{C}_{xx}(\omega)$ from the trajectory, and verify that the width of the line equals $\gamma$.

## References

- D. Chandler, *Introduction to Modern Statistical Mechanics* (Oxford University Press, 1987), chapter 8.
- R. Zwanzig, *Nonequilibrium Statistical Mechanics* (Oxford University Press, 2001), chapters 1 and 7.
- R. Kubo, *The fluctuation-dissipation theorem*, Rep. Prog. Phys. **29**, 255 (1966).
- D. A. McQuarrie, *Statistical Mechanics* (University Science Books, 2000), chapters 21 and 22.
- D. Frenkel and B. Smit, *Understanding Molecular Simulation*, 2nd ed. (Academic Press, 2002), chapter 4.
