---
kernelspec:
  name: python3
  display_name: Python 3
---

# Time Correlation Functions and Linear Response

[Slides for this lecture](https://dpotoyan.github.io/Statmech4ChemBio/slides/6_kinetics/03_linear_response.html)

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

- A **time correlation function** $C(t) = \langle\delta A(0)\,\delta B(t)\rangle$ starts at a static variance and decays as the system forgets. Its decay time is the **correlation time**.
- Estimated from a trajectory, a correlation function has about the same absolute error at every lag, so its tail is its least reliable part.
- **Green-Kubo relations**: a transport coefficient is the time integral of an equilibrium correlation function, for example $D = \int_0^\infty\langle v_x(0)\,v_x(t)\rangle\,dt$.
- **Onsager's regression hypothesis**: a small deviation prepared by a force decays in the same way as a spontaneous fluctuation.
- The **fluctuation-dissipation theorem**, $\chi(t) = -\beta\,dC/dt$, gives the response to any weak force from fluctuations at equilibrium. Its static limit is the fluctuation formula of the equilibrium ensembles.
- In frequency, $\chi''(\omega) = \tfrac12\beta\omega\,\tilde{C}(\omega)$: a system absorbs energy at the frequencies at which it fluctuates. An absorption spectrum is the Fourier transform of a correlation function.

:::

### How long does a fluctuation last?

Equilibrium statistical mechanics gave two kinds of numbers: averages, and the variances around them. The variances turned out to be response coefficients. The fluctuations of the energy give the heat capacity, $\sigma_E^2 = k_BT^2C_V$ ([Lecture 3.1](../3_ensembles/nve.md)), and the fluctuations of the magnetization give the susceptibility ([Lecture 4.1](../4_ising/00_phase_transitions.md)). A system that fluctuates strongly responds strongly.

A variance says how large a fluctuation is. It does not say how long the fluctuation lasts. The figure shows the velocity of a free Langevin particle of [Lecture 6.1](01_langevin.md) at the same temperature for two friction rates.

```{code-cell} python
:tags: [hide-input]
from numba import njit
from scipy.integrate import cumulative_trapezoid
from scipy.signal import welch

def autocorrelation(a, max_lag):
    """<a(0) a(t)> at lags 0 .. max_lag-1 frames. Averaged over all time origins (axis 0)
    and over any further axes, such as particles and Cartesian components.
    Pass fluctuations: subtract the mean first unless it is known to be zero."""
    n = len(a)
    f = np.fft.rfft(a, 2 * n, axis=0)                      # zero padding: no wrap-around
    c = np.fft.irfft(f * np.conj(f), axis=0)[:max_lag]     # sum over origins of a(s) a(s+t)
    c = c.reshape(max_lag, -1).mean(axis=1)
    return c / (n - np.arange(max_lag))                    # number of origins at each lag

@njit
def baoab(x, v, n_steps, dt, kBT, gamma, k2, k4, f0, w, seed):
    """Langevin dynamics of a particle of mass 1 in U(x) = k2 x^2/2 + k4 x^4/4,
    with an external force f0 cos(w t). Returns the arrays x(t), v(t).
    seed < 0 continues the current random stream."""
    if seed >= 0:
        np.random.seed(seed)
    c1 = np.exp(-gamma * dt)                      # fraction of the velocity that survives a step
    c2 = np.sqrt(kBT * (1 - c1 * c1))             # size of the thermal kick
    xs, vs = np.empty(n_steps), np.empty(n_steps)
    F = -k2 * x - k4 * x**3 + f0
    for n in range(n_steps):
        v += 0.5 * dt * F                         # half kick
        x += 0.5 * dt * v                         # half drift
        v = c1 * v + c2 * np.random.standard_normal()     # friction and noise
        x += 0.5 * dt * v                         # half drift
        F = -k2 * x - k4 * x**3 + f0 * np.cos(w * (n + 1) * dt)
        v += 0.5 * dt * F                         # half kick
        xs[n], vs[n] = x, v
    return xs, vs

kBT, dt = 1.0, 0.05                               # units: m = 1, k_B T = 1
burn = int(20 / dt)                               # discard the approach to equilibrium
memory = {}
for g, seed in [(0.2, 11), (5.0, 12)]:
    v_run = baoab(0.0, 0.0, 400_000 + burn, dt, kBT, g, 0.0, 0.0, 0.0, 0.0, seed)[1][burn:]
    memory[g] = (v_run, autocorrelation(v_run, 400))
print("mean squared velocity at gamma = 0.2 and 5:",
      "  ".join(f"{memory[g][1][0]:.2f}" for g in memory))
```

```{code-cell} python
:tags: [hide-input]
# fig: lr_memory
fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"wspace": 0.3})
t_tr = dt * np.arange(1600)
for g, color, off in [(0.2, TEAL, 3.2), (5.0, ORANGE, -3.2)]:
    ax.plot(t_tr, memory[g][0][:1600] + off, lw=1.0, color=color)
    ax.axhline(off, color=GRAY, lw=0.6)
ax.text(79, 6.3, r"$\gamma = 0.2$", color=TEAL, ha="right")
ax.text(79, -0.1, r"$\gamma = 5$", color=ORANGE, ha="right")
ax.set_xlim(0, 80); ax.set_ylim(-6.6, 7.4); ax.set_yticks([])
ax.set_xlabel("time $t$"); ax.set_ylabel("velocity $v(t)$")

t_c = dt * np.arange(400)
for g, color in [(0.2, TEAL), (5.0, ORANGE)]:
    bx.plot(t_c[::8], memory[g][1][::8], "o", ms=4, color=color)
    bx.plot(t_c, np.exp(-g * t_c), lw=1.4, color=color)
bx.axhline(0, color=GRAY, lw=0.8)
bx.text(5.2, 0.45, r"$\gamma = 0.2$", color=TEAL)
bx.text(0.9, 0.12, r"$\gamma = 5$", color=ORANGE)
bx.set_xlim(0, 20); bx.set_ylim(-0.1, 1.05)
bx.set_xlabel("time $t$"); bx.set_ylabel(r"$\langle v(0)\,v(t)\rangle$")
plt.show()
```

Fig. The velocity of a free Langevin particle at two friction rates, in units where $m = k_BT = 1$. Left: a stretch of each trajectory. Right: the average of $v(0)\,v(t)$ along the whole run (points), with $e^{-\gamma t}$ (lines).

- **The two velocities have the same distribution.** Both are Gaussian with the variance $k_BT/m$, and no equilibrium average tells them apart.
- **They differ in memory.** At low friction the velocity keeps its sign for several time units. At high friction it is new at every glance.
- **The average of the product $v(0)\,v(t)$ measures that memory.** It starts at the variance and decays within $1/\gamma$.

Most experiments ask about time. They measure how fast a molecule diffuses, how quickly a solution relaxes after a temperature jump, or which frequencies of light a liquid absorbs. Behind each of them is an average like the one in the right panel.

| Experiment | What is measured | Equilibrium fluctuation behind it |
|:---|:---|:---|
| Tracer diffusion, NMR | diffusion coefficient $D$ | velocity of one molecule |
| Rheology | shear viscosity $\eta$ | off-diagonal element of the stress |
| Conductivity | conductivity $\sigma$ | electric current |
| Dielectric relaxation | permittivity $\varepsilon(\omega)$ | total dipole moment of the sample |
| Infrared absorption | absorption line shape | dipole moment |
| Neutron and light scattering | dynamic structure factor | density |

Three questions follow.

- How is the memory of a fluctuation defined, and how well can a simulation measure it?
- Why is a transport coefficient, which describes a flow, a property of a system at rest?
- How does a system respond to a weak force that changes in time, and what does a spectrum measure?

### Time correlation functions

Take two observables $A$ and $B$, functions of the microstate. Follow the system along its own dynamics, and write $A(t)$ for the value of $A$ at time $t$.

:::{important} **Time correlation function**

$$
C_{AB}(t) = \langle \delta A(0)\, \delta B(t) \rangle, \qquad \delta A = A - \langle A \rangle
$$

- The average is over initial microstates drawn from the equilibrium distribution. Each is propagated for a time $t$ before $B$ is evaluated. For $B = A$ it is an **autocorrelation function**.
- **Stationarity.** Equilibrium has no origin of time, so $\langle A(s)B(s + t)\rangle$ does not depend on $s$. An autocorrelation function is therefore even, $C_{AA}(-t) = C_{AA}(t)$.
- **The start is a static fluctuation.** $C_{AA}(0) = \langle\delta A^2\rangle$, the variance of the equilibrium ensembles, and $|C_{AA}(t)| \le C_{AA}(0)$.
- **Memory is lost.** At long times $A(0)$ and $B(t)$ are independent and $C_{AB}(t) \to 0$. The **correlation time** is $\tau_c = \int_0^\infty C_{AA}(t)\,dt\,/\,C_{AA}(0)$.

:::

For an ergodic system the average over initial conditions can be replaced by an average over time origins along one long trajectory,

$$
C_{AB}(t) = \lim_{T \to \infty} \frac{1}{T} \int_0^T \delta A(s)\, \delta B(s + t)\, ds
$$

which is how correlation functions are computed in a simulation. One more symmetry is useful. Reversing all momenta leaves positions unchanged and changes the sign of velocities. For two observables with the signs $\epsilon_A, \epsilon_B = \pm1$ under this operation, $C_{AB}(t) = \epsilon_A\epsilon_B\,C_{AB}(-t)$. So $\langle x(0)\,v(t)\rangle$ is odd in time and vanishes at $t = 0$: position and velocity are uncorrelated at equal times, as the Boltzmann distribution says.

:::{tip} **Going further: two identities from stationarity**
:class: dropdown

**Step 1: the origin of time does not matter.** For any two observables and any shift $s$,

$$
\langle A(s)\,B(s + t)\rangle = \langle A(0)\,B(t)\rangle
$$

**Step 2: differentiate with respect to $s$.** The right side does not depend on $s$, so the derivative of the left side vanishes. Setting $s = 0$ afterward,

$$
\langle \dot{A}(0)\,B(t)\rangle + \langle A(0)\,\dot{B}(t)\rangle = 0
$$

**Step 3: apply it twice to an autocorrelation function.** The first derivative of $C_{AA}(t) = \langle A(0)A(t)\rangle$ is $\langle A(0)\dot{A}(t)\rangle$. Differentiating again and moving one time derivative to the first factor with step 2,

$$
\frac{d^2}{dt^2}\,\langle A(0)\,A(t)\rangle = -\langle \dot{A}(0)\,\dot{A}(t)\rangle
$$

- For a particle this reads $\ddot{C}_{xx}(t) = -C_{vv}(t)$: the velocity correlation function is minus the curvature of the position correlation function.
- With $B = A$ and $t = 0$, step 2 gives $\langle A\dot{A}\rangle = 0$. An observable is uncorrelated with its own rate of change at the same time.
- Both identities need only stationarity. They hold for any dynamics that keeps the equilibrium distribution.
:::

### Estimating a correlation function

A simulation saves $A$ at $n$ equally spaced times, $a_0, a_1, \dots, a_{n-1}$, with the mean already subtracted. The estimate at a lag of $k$ frames is the average over every pair of frames that are $k$ apart:

$$
C(k\,\Delta t) \approx \frac{1}{n - k} \sum_{i=0}^{n-k-1} a_i\, a_{i+k}
$$

Every frame serves as a time origin. Computed as written, the sum costs $n$ operations per lag. A fast Fourier transform gives all lags at once in $n\log n$ operations, because the Fourier transform of a correlation is a product of Fourier transforms ([Appendix A3](../appendix_a/a3_delta_fourier.md)). The function `autocorrelation` in the first code cell does this.

:::{important} **Statistical error of a correlation function**

$$
\sigma_C \approx C(0)\, \sqrt{\frac{\tau_c}{T_{\rm run}}} \qquad \text{at every lag}
$$

- $T_{\rm run}$: the length of the run. $\tau_c$: the correlation time. A run holds about $T_{\rm run}/\tau_c$ independent samples, however many frames are saved ([Lecture 5.4](../5_fluids/04_MD.md)).
- The error is roughly the same at every lag while the function decays, so the **relative** error grows without bound. Features of the tail smaller than $\sigma_C$ are noise.
- Halving the error costs a run four times as long.
- Averaging over $N$ equivalent molecules lowers the error by $\sqrt{N}$. A collective quantity, such as the stress, has no such help.

:::

```{code-cell} python
:tags: [hide-input]
# free particle, gamma = 1: one long run and five short ones
gamma_free = 1.0
v_long = baoab(0.0, 0.0, 2_000_000, dt, kBT, gamma_free, 0.0, 0.0, 0.0, 0.0, 1)[1]
C_long = autocorrelation(v_long[burn:], 240)
T_short = 200.0
C_short = [autocorrelation(baoab(0.0, 0.0, int(T_short / dt) + burn, dt, kBT, gamma_free,
                                 0.0, 0.0, 0.0, 0.0, 10 + s)[1][burn:], 240) for s in range(5)]
t_free = np.arange(240) * dt
sigma_short = kBT / np.sqrt(gamma_free * T_short)
sigma_long = kBT / np.sqrt(gamma_free * len(v_long) * dt)
print(f"expected error: {sigma_short:.3f} for T_run = 200, {sigma_long:.4f} for T_run = 100 000")
```

```{code-cell} python
:tags: [hide-input]
# fig: lr_estimate
fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"wspace": 0.3})
exact = kBT * np.exp(-gamma_free * t_free)
ax.fill_between(t_free, exact - sigma_short, exact + sigma_short, color=GRAY, alpha=0.25, lw=0)
for c in C_short:
    ax.plot(t_free, c, lw=1.0, color=TEAL, alpha=0.8)
ax.plot(t_free, exact, color=CARDINAL, lw=1.8)
ax.axhline(0, color=GRAY, lw=0.8)
ax.text(1.3, 0.5, r"exact, $e^{-\gamma t}$", color=CARDINAL)
ax.text(11.8, 0.2, "five runs,\n$T_{\\rm run} = 200$", color=TEAL, ha="right")
ax.set_xlim(0, 12); ax.set_ylim(-0.2, 1.05)
ax.set_xlabel("time $t$"); ax.set_ylabel(r"$\langle v(0)\,v(t)\rangle$")

bx.semilogy(t_free, np.abs(C_long), "o", ms=3, color=TEAL)
bx.semilogy(t_free, exact, color=CARDINAL, lw=1.6)
bx.axhline(sigma_long, color=GRAY, lw=1.3, ls="--")
bx.text(0.4, sigma_long * 0.5, "noise floor", color=GRAY)
bx.text(11.8, 0.4, "one run,\n$T_{\\rm run} = 10^5$", color=TEAL, ha="right")
bx.set_xlim(0, 12); bx.set_ylim(3e-4, 2)
bx.set_xlabel("time $t$"); bx.set_ylabel(r"$|\langle v(0)\,v(t)\rangle|$")
plt.show()
```

Fig. The velocity autocorrelation function of a free Langevin particle with $\gamma = 1$, estimated from runs of two lengths. Left: five independent runs, each 200 correlation times long, with the band of the expected error. Right: a run 500 times longer on a logarithmic axis, with the expected error $C(0)\sqrt{\tau_c/T_{\rm run}}$ as the dashed line, the noise floor.

- **The short runs agree at short times and scatter at long times**, by the amount the error estimate predicts.
- **The long run follows the exponential over two decades**, and then reaches a floor at 0.003.
- **Lowering the floor by a factor of ten costs a run a hundred times longer.**

:::{note} **Example: how long must the run be?**

The orientation of a molecule in a liquid has a correlation time of 5 ps. How long must a simulation run for the orientational correlation function of one molecule to be known down to 1% of its initial value? How does the answer change if the function is averaged over 500 equivalent molecules?

**Solution.** The floor of the estimate is $\sigma_C/C(0) = \sqrt{\tau_c/T_{\rm run}}$. Setting it to 0.01,

$$
T_{\rm run} = \frac{\tau_c}{(0.01)^2} = 10^4 \times 5\ \text{ps} = 50\ \text{ns}
$$

With 500 molecules the error is lower by $\sqrt{500}$, as if the run were 500 times longer:

$$
T_{\rm run} = \frac{50\ \text{ns}}{500} = 100\ \text{ps}
$$

A single-molecule property converges quickly in a simulation of many molecules. A property of the whole sample, such as its total dipole moment, needs the 50 ns.
:::

### A Brownian particle, free and trapped

The simplest correlation function with physics in it is that of the velocity of a Langevin particle,

$$
m \dot{v} = -\frac{dU}{dx} - m \gamma v + R(t), \qquad \langle R(t) R(t') \rangle = 2 m \gamma k_B T\, \delta(t - t')
$$

For the free particle, $U = 0$, Lecture 6.1 found $\langle v(0)\,v(t)\rangle = (k_BT/m)\,e^{-\gamma|t|}$. The starting value is equipartition, and the correlation time is $1/\gamma$. Now put the particle in a harmonic trap, $U = \tfrac12\kappa x^2$, with the natural frequency $\omega_0 = \sqrt{\kappa/m}$.

:::{important} **Correlation function of a trapped particle**

$$
\ddot{C}_{xx} + \gamma\, \dot{C}_{xx} + \omega_0^2\, C_{xx} = 0, \qquad C_{xx}(0) = \frac{k_B T}{\kappa}, \quad \dot{C}_{xx}(0) = 0
$$

- $C_{xx}(t) = \langle x(0)\,x(t)\rangle$: the position autocorrelation function of the fluctuating particle.
- It obeys the equation of motion of a **damped oscillator without noise**, released at rest from the position $k_BT/\kappa$.
- For $\gamma < 2\omega_0$ it oscillates at $\omega_1 = \sqrt{\omega_0^2 - \gamma^2/4}$ and decays at the rate $\gamma/2$. For $\gamma \gg \omega_0$ it decays as $e^{-t/\tau}$ with $\tau = \gamma/\omega_0^2 = m\gamma/\kappa$, the overdamped result of Lecture 6.1.
- The velocity correlation function follows from it, $C_{vv} = -\ddot{C}_{xx}$.

:::

:::{tip} **Going further: the correlation functions of a trapped particle**
:class: dropdown

**Step 1: multiply the Langevin equation at time $t > 0$ by $x(0)$ and average.** The random force after $t = 0$ is independent of the earlier position, so its term vanishes:

$$
m\,\langle x(0)\,\ddot{x}(t)\rangle = -\kappa\,\langle x(0)\,x(t)\rangle - m\gamma\,\langle x(0)\,\dot{x}(t)\rangle
$$

**Step 2: read it as an equation for $C_{xx}(t)$.** The time derivatives act on the second factor only:

$$
\ddot{C}_{xx} + \gamma\,\dot{C}_{xx} + \omega_0^2\,C_{xx} = 0
$$

**Step 3: the initial conditions are equilibrium averages**, equipartition and the vanishing correlation of position and velocity:

$$
C_{xx}(0) = \langle x^2\rangle = \frac{k_BT}{\kappa}, \qquad \dot{C}_{xx}(0) = \langle x\,v\rangle = 0
$$

**Step 4: solve.** For weak friction, $\gamma < 2\omega_0$,

$$
C_{xx}(t) = \frac{k_B T}{\kappa}\, e^{-\gamma t/2} \left[ \cos \omega_1 t + \frac{\gamma}{2 \omega_1} \sin \omega_1 t \right]
$$

and two derivatives give the velocity correlation function:

$$
C_{vv}(t) = -\ddot{C}_{xx} = \frac{k_B T}{m}\, e^{-\gamma t/2} \left[ \cos \omega_1 t - \frac{\gamma}{2 \omega_1} \sin \omega_1 t \right]
$$

- The noise has disappeared from the equation, and the temperature enters only through the starting value.
- This is the first case of a general rule: a fluctuation decays, on average, by the law that governs a deviation prepared from outside.
:::

```{code-cell} python
:tags: [hide-input]
# harmonic trap, omega_0 = 1, gamma = 0.5
gamma_trap, k_trap = 0.5, 1.0
x_trap, v_trap = baoab(0.0, 0.0, 2_000_000, dt, kBT, gamma_trap, k_trap, 0.0, 0.0, 0.0, 2)
Cxx_trap = autocorrelation(x_trap[burn:], 400)
Cvv_trap = autocorrelation(v_trap[burn:], 400)
t_trap = np.arange(400) * dt

def trap_exact(t, gamma, w0=1.0, kBT=1.0):
    """Exact C_xx(t) and C_vv(t) of the underdamped particle in a harmonic trap (m = 1)."""
    w1 = np.sqrt(w0**2 - gamma**2 / 4)
    env, s = np.exp(-gamma * t / 2), gamma / (2 * w1)
    return (kBT / w0**2 * env * (np.cos(w1 * t) + s * np.sin(w1 * t)),
            kBT * env * (np.cos(w1 * t) - s * np.sin(w1 * t)))

print(f"trap:  <x^2> = {Cxx_trap[0]:.3f}  (kT/kappa = 1),   <v^2> = {Cvv_trap[0]:.3f}  (kT/m = 1)")
```

```{code-cell} python
:tags: [hide-input]
# fig: lr_trap
fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"wspace": 0.3})
Cxx_ex, Cvv_ex = trap_exact(t_trap, gamma_trap)
ax.plot(t_trap, Cxx_ex, color=TEAL, lw=1.4)
ax.plot(t_trap, Cvv_ex, color=ORANGE, lw=1.4)
ax.plot(t_trap[::8], Cxx_trap[::8], "o", ms=4, color=TEAL)
ax.plot(t_trap[::8], Cvv_trap[::8], "o", ms=4, color=ORANGE)
ax.axhline(0, color=GRAY, lw=0.8)
ax.text(7.3, 0.47, r"$\langle x(0)\,x(t)\rangle$", color=TEAL)
ax.text(0.9, -0.78, r"$\langle v(0)\,v(t)\rangle$", color=ORANGE)
ax.set_xlim(0, 20); ax.set_ylim(-0.9, 1.05)
ax.set_xlabel("time $t$"); ax.set_ylabel("correlation function")

bx.plot(t_free, cumulative_trapezoid(C_long, t_free, initial=0), color=TEAL, lw=1.8)
bx.plot(t_trap, cumulative_trapezoid(Cvv_trap, t_trap, initial=0), color=ORANGE, lw=1.8)
bx.axhline(kBT / gamma_free, color=GRAY, lw=1.2, ls="--")
bx.axhline(0, color=GRAY, lw=0.8)
bx.text(19.5, 1.05, r"$k_BT/m\gamma$", color=GRAY, ha="right")
bx.text(8, 0.82, "free particle", color=TEAL)
bx.text(8, 0.3, "trapped particle", color=ORANGE)
bx.set_xlim(0, 20); bx.set_ylim(-0.42, 1.25)
bx.set_xlabel("upper limit $t$"); bx.set_ylabel(r"$\int_0^t\langle v(0)\,v(s)\rangle\,ds$")
plt.show()
```

Fig. A Langevin particle in a harmonic trap with $\omega_0 = 1$ and $\gamma = 0.5$. Left: the position and velocity autocorrelation functions from a simulation (points) and from the dropdown (lines). Right: the running integral of the velocity autocorrelation function, for the trapped particle and for the free particle of the previous figure.

- **Both functions oscillate at $\omega_1$ and decay at the rate $\gamma/2$.** A positive velocity now predicts a negative velocity half a period later, because the spring pulls the particle back.
- **For the free particle the integral climbs to $k_BT/m\gamma$.**
- **For the trapped particle the negative lobes cancel the positive ones**, and the integral returns to zero.

The next section shows why those two integrals matter.

### Green-Kubo relations

The displacement of a particle is the time integral of its velocity. [Lecture 5.5](../5_fluids/05_lj_fluid.md) used this to write the mean squared displacement as a double integral of the velocity correlation function, and found the diffusion coefficient as its long-time limit.

:::{important} **Green-Kubo relation for diffusion**

$$
D = \int_0^\infty \langle v_x(0)\, v_x(t) \rangle\, dt = \frac{1}{3} \int_0^\infty \langle \mathbf{v}(0) \cdot \mathbf{v}(t) \rangle\, dt
$$

- A **transport coefficient** is the time integral of the autocorrelation function of a flux, measured at equilibrium. Here the flux is the velocity of one particle.
- Written as $D = (k_BT/m)\,\tau_c$: a particle diffuses with its thermal velocity for as long as it remembers it.
- For the Langevin particle $\tau_c = 1/\gamma$ and $D = k_BT/m\gamma$, the plateau of the figure. For the trapped particle the integral vanishes: a bound particle does not diffuse.
- The slope of the mean squared displacement (Einstein) and this integral are two readings of one identity.

:::

:::{tip} **Going further: one identity, two routes to $D$**
:class: dropdown

**Step 1: square the displacement**, $x(t) - x(0) = \int_0^t v(s)\,ds$, and average:

$$
\big\langle [x(t) - x(0)]^2 \big\rangle = \int_0^t \!\! \int_0^t \langle v(s)\, v(s') \rangle\, ds\, ds'
$$

**Step 2: use stationarity.** The integrand depends only on the lag $u = |s - s'|$, and a lag $u$ occurs with the weight $2(t - u)$ inside the square:

$$
\big\langle [x(t) - x(0)]^2 \big\rangle = 2 \int_0^t (t - u)\, C_{vv}(u)\, du
$$

**Step 3: differentiate with respect to $t$.** The boundary term vanishes because $t - u = 0$ at the upper limit:

$$
\frac{d}{dt} \big\langle [x(t) - x(0)]^2 \big\rangle = 2 \int_0^t C_{vv}(u)\, du
$$

**Step 4: take long times.** The left side is the slope of the mean squared displacement, $2D$ in one dimension:

$$
D = \int_0^\infty C_{vv}(u)\, du
$$

- Step 3 holds at every time, not only at long times: the running integral of the velocity correlation function is half the slope of the mean squared displacement.
- A second derivative gives $C_{vv}(t) = \tfrac12\,d^2\langle\Delta x^2\rangle/dt^2$. The two functions carry the same information.
:::

A Langevin particle forgets its velocity exponentially because its bath was assumed to have no memory. A molecule in a real liquid is surrounded by neighbors that it has to push out of the way, and they push back. To see what that does, we run the Lennard-Jones fluid of Lecture 5.5 with 108 atoms at two state points: the dense liquid of that lecture, $T^* = 0.71$ and $n^* = 0.84$, and a hot fluid at half the density and about twice the temperature, $T^* \approx 1.5$.

```{code-cell} python
:tags: [hide-input]
@njit
def lj_forces(pos, L, rc2):
    """Lennard-Jones forces with the minimum image convention and a cutoff."""
    N = pos.shape[0]
    F = np.zeros((N, 3))
    d = np.empty(3)
    for i in range(N - 1):
        for j in range(i + 1, N):
            r2 = 0.0
            for k in range(3):
                d[k] = pos[i, k] - pos[j, k]
                d[k] -= L * np.round(d[k] / L)            # nearest periodic copy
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
    """Velocity Verlet for the Lennard-Jones fluid; pos and vel are updated in place.
    Positions are not folded back into the box. T_rescale > 0: rescale the velocities
    to that temperature at every step."""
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

def lj_transport(rho, T, seed, n_cell=3, dt=0.005, n_prod=40000, save_every=2, max_lag=800):
    """Melt a lattice, equilibrate at T, run at constant energy. Returns the velocity
    correlation function, the mean squared displacement and the measured temperature."""
    N = 4 * n_cell**3
    L = (N / rho)**(1 / 3)
    base = np.array([[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]])
    pos = np.array([b + [i, j, k] for i in range(n_cell) for j in range(n_cell)
                    for k in range(n_cell) for b in base]) * (L / n_cell)
    vel = np.sqrt(2.0) * np.random.default_rng(seed).standard_normal((N, 3))
    vel -= vel.mean(axis=0)                                   # zero total momentum
    lj_md(pos, vel, L, dt, 2000, 2.0, 2000)                   # melt at T* = 2
    lj_md(pos, vel, L, dt, 4000, T, 4000)                     # equilibrate at the target
    r, v = lj_md(pos, vel, L, dt, n_prod, 0.0, save_every)    # production at constant energy
    t = np.arange(max_lag) * save_every * dt
    vacf = sum(autocorrelation(v[:, :, k], max_lag) for k in range(3))    # <v(0).v(t)>
    lags = np.arange(8, max_lag, 8)
    msd = np.array([np.mean(np.sum((r[lag:] - r[:-lag])**2, axis=-1)) for lag in lags])
    T_measured = np.mean(np.sum(v**2, axis=(1, 2))) / (3 * N - 3)
    return dict(rho=rho, T=T_measured, t=t, vacf=vacf, t_msd=t[lags], msd=msd)

runs = [lj_transport(0.84, 0.71, seed=0), lj_transport(0.42, 1.5, seed=0)]
print("  n*     T*     D (Green-Kubo)   D (slope)   correlation time")
for run in runs:
    run["D_running"] = cumulative_trapezoid(run["vacf"], run["t"], initial=0) / 3
    run["D_GK"] = run["D_running"][run["t"] > 2].mean()                    # plateau of the integral
    fit = run["t_msd"] > 2
    run["D_E"] = np.polyfit(run["t_msd"][fit], run["msd"][fit], 1)[0] / 6  # slope of the MSD
    print(f"{run['rho']:5.2f} {run['T']:6.2f} {run['D_GK']:12.3f} {run['D_E']:13.3f}"
          f" {run['D_GK'] / run['T']:14.3f}")
```

```{code-cell} python
:tags: [hide-input]
# fig: lr_green_kubo
fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"wspace": 0.3})
for run, color in zip(runs, [CARDINAL, TEAL]):
    ax.plot(run["t"], run["vacf"] / run["vacf"][0], color=color, lw=1.8)
    slope = np.gradient(run["msd"], run["t_msd"]) / 6          # the same quantity as the running integral
    bx.semilogy(run["t"][1:], run["D_running"][1:], color=color, lw=1.8)
    bx.semilogy(run["t_msd"][1::6], slope[1::6], "o", ms=4, color=color, mfc="white")
gam_eff = runs[0]["T"] / runs[0]["D_GK"]
ax.plot(runs[0]["t"], np.exp(-gam_eff * runs[0]["t"]), color=GRAY, lw=1.3, ls="--")
ax.axhline(0, color=GRAY, lw=0.8)
ax.text(0.36, 0.42, "hot fluid, $n^* = 0.42$", color=TEAL)
ax.text(0.33, -0.3, "liquid, $n^* = 0.84$:\nthe velocity is reversed", color=CARDINAL)
ax.text(0.3, 0.07, "Langevin", color=GRAY)
ax.set_xlim(0, 1.0); ax.set_ylim(-0.36, 1.05)
ax.set_xlabel(r"time $t/\tau$"); ax.set_ylabel(r"$\langle\mathbf{v}(0)\cdot\mathbf{v}(t)\rangle\,/\,\langle v^2\rangle$")

bx.text(3.9, runs[1]["D_GK"] * 0.55, "hot fluid", color=TEAL, ha="right")
bx.text(3.9, runs[0]["D_GK"] * 1.5, "liquid", color=CARDINAL, ha="right")
bx.set_xlim(0, 4); bx.set_ylim(0.004, 1)
bx.set_xlabel(r"time $t/\tau$"); bx.set_ylabel(r"running estimate of $D^*$")
plt.show()
```

Fig. The Lennard-Jones fluid at two state points, in reduced units with the time unit $\tau = \sigma\sqrt{m/\varepsilon}$ of Lecture 5.5. Left: the normalized velocity autocorrelation function. Dashed: a Langevin particle with the temperature and the diffusion coefficient of the liquid. Right: the running Green-Kubo integral (lines) and one sixth of the slope of the mean squared displacement (open points).

- **In the hot fluid the velocity correlation decays to zero and stays there.**
- **In the liquid it turns negative** after $t \approx 0.13\,\tau$ and is most negative near $0.2\,\tau$. An atom that moves forward hits the cage of its neighbors and, more often than not, is sent back. The negative lobe subtracts from the integral: the liquid diffuses about fifteen times more slowly than the hot fluid, against a factor of two in temperature.
- **The Langevin curve has the same area and a different shape.** A bath of white noise has no memory, and a cage is a memory. Describing it needs a friction that depends on the history of the velocity, the generalized Langevin equation, which this course does not cover.
- **The two routes to $D$ coincide at every time**, as step 3 of the dropdown requires. For the liquid both level off near $D^* = 0.03$, the value of Lecture 5.5.

The two estimates use the same data and have similar errors. The mean squared displacement is the easier one to read, a straight line whose slope is $6D$. The Green-Kubo integrand shows the mechanism, here the cage. The integral has to be cut off: beyond the correlation time the integrand is noise, and integrating noise adds an error that grows as the square root of the upper limit.

Every linear transport coefficient has a formula of this kind.

| Coefficient | Flux | Green-Kubo relation |
|:---|:---|:---|
| Diffusion $D$ | velocity of one particle | $D = \dfrac{1}{3} \displaystyle\int_0^\infty \langle \mathbf{v}(0) \cdot \mathbf{v}(t) \rangle\, dt$ |
| Shear viscosity $\eta$ | off-diagonal stress $P_{xy}$ | $\eta = \dfrac{V}{k_B T} \displaystyle\int_0^\infty \langle P_{xy}(0)\, P_{xy}(t) \rangle\, dt$ |
| Conductivity $\sigma$ | current $\mathbf{J} = \sum_i q_i \mathbf{v}_i$ | $\sigma = \dfrac{1}{3 V k_B T} \displaystyle\int_0^\infty \langle \mathbf{J}(0) \cdot \mathbf{J}(t) \rangle\, dt$ |

No shear is applied and no field is switched on. The viscosity of a liquid is contained in the way its stress fluctuates when it is left alone.

:::{note} **Example: the memory of a water molecule**

The self-diffusion coefficient of water at 298 K is $2.3\times10^{-9}\ \text{m}^2/\text{s}$. Find the correlation time of the velocity of a molecule, and the distance the molecule covers in that time at its thermal speed.

**Solution.** The mass of a molecule is $m = 0.018\ \text{kg/mol}/N_A = 2.99\times10^{-26}\ \text{kg}$, so

$$
\frac{k_BT}{m} = \frac{4.11\times10^{-21}}{2.99\times10^{-26}} = 1.37\times10^{5}\ \text{m}^2/\text{s}^2
$$

The Green-Kubo relation in the form $D = (k_BT/m)\,\tau_c$ gives

$$
\tau_c = \frac{D\,m}{k_BT} = \frac{2.3\times10^{-9}}{1.37\times10^{5}} = 1.7\times10^{-14}\ \text{s} = 17\ \text{fs}
$$

The thermal speed along one direction is $\sqrt{k_BT/m} = 370\ \text{m/s}$, and in 17 fs the molecule covers

$$
370\ \text{m/s} \times 1.7\times10^{-14}\ \text{s} = 6\times10^{-12}\ \text{m} = 0.06\ \text{Å}
$$

That is a fiftieth of the distance to a neighbor. A molecule in a liquid does not fly from one collision to the next. It rattles in a cage, and the net memory of its velocity, after the reversals have been subtracted, is very short.
:::

### Onsager's regression hypothesis

Why should a coefficient that describes the response to a perturbation be computable from a system that is not perturbed? Lars Onsager gave the answer in 1931, as a hypothesis: a system has no way of knowing how a deviation arose. If a region of a solution has slightly too much solute, the excess spreads by the same molecular motion whether an experimenter injected it or a fluctuation put it there.

To state it in formulas, prepare the system with a small constant force $f$ that couples to the observable $A$, so that the energy is $H_0 - fA$. Switch the force off at $t = 0$ and follow the average of an observable $B$.

:::{important} **Regression hypothesis**

$$
\langle \Delta B(t) \rangle = \beta f\, \langle \delta A(0)\, \delta B(t) \rangle_0 = \beta f\, C_{AB}(t), \qquad t > 0
$$

- $\Delta B = B - \langle B\rangle_0$: the deviation from the equilibrium average. $\langle\cdot\rangle_0$: an average in the unperturbed system.
- **The decay of a small prepared deviation follows the decay of a spontaneous fluctuation.**
- The left side is measured in a non-equilibrium experiment. The right side is a property of equilibrium.
- In classical statistical mechanics this is a theorem to first order in $f$. It needs $f\,\delta A \ll k_BT$ for typical fluctuations $\delta A$.

:::

:::{tip} **Going further: the regression hypothesis from the Boltzmann distribution**
:class: dropdown

**Step 1: the starting ensemble.** At $t = 0$ the system is at equilibrium with the force on, so its microstates have the weight $e^{-\beta(H_0 - fA)}$. Written as an average in the unperturbed system,

$$
\langle B(t) \rangle = \frac{\big\langle B(t)\, e^{\beta f A(0)} \big\rangle_0}{\big\langle e^{\beta f A(0)} \big\rangle_0}
$$

**Step 2: the dynamics.** After $t = 0$ each microstate evolves under $H_0$ alone. So $B(t)$ in the numerator is the value of $B$ a time $t$ after the microstate at which $A(0)$ is evaluated: the numerator is an equilibrium time correlation.

**Step 3: expand both exponentials to first order in $f$:**

$$
\langle B(t) \rangle \approx \frac{\langle B \rangle_0 + \beta f\, \langle A(0) B(t) \rangle_0}{1 + \beta f\, \langle A \rangle_0}
$$

**Step 4: expand the denominator.** To first order,

$$
\langle B(t) \rangle \approx \langle B \rangle_0 + \beta f \big[ \langle A(0) B(t) \rangle_0 - \langle A \rangle_0 \langle B \rangle_0 \big] = \langle B \rangle_0 + \beta f\,C_{AB}(t)
$$

- The only inputs are the Boltzmann distribution and the fact that the force is off after $t = 0$. Nothing was assumed about the dynamics.
- The next term is of order $f^2$ and contains a correlation function of three observables. It decides where linear response ends.
- The steps are those of free-energy perturbation ([Lecture 5.6](../5_fluids/06_free_energy.md)): an average in one ensemble, written as a reweighted average in another.
:::

The test is a direct one. Hold a Langevin particle with a constant force $f$ until it has equilibrated, switch the force off, record $x(t)$, and repeat many times to average out the noise. Then compare $\langle x(t)\rangle/\beta f$ with the autocorrelation function $C_{xx}(t)$ of a separate run in which nothing was ever done to the particle.

```{code-cell} python
:tags: [hide-input]
@njit
def release(M, t_on, t_off, dt, kBT, gamma, k2, k4, f, seed):
    """Average of x(t) over M repetitions: constant force f for a time t_on, then no force."""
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

# harmonic trap, U = x^2/2
f_harm = 1.0
relax_harm = release(50_000, t_on, t_off, dt, kBT, gamma_trap, 1.0, 0.0, f_harm, 4)

# anharmonic well, U = x^2/2 + x^4/4, with a weak and two strong forces
x_anh = baoab(0.0, 0.0, 4_000_000, dt, kBT, gamma_trap, 1.0, 1.0, 0.0, 0.0, 5)[0]
Cxx_anh = autocorrelation(x_anh[burn:] - x_anh[burn:].mean(), len(t_rel) + 1)
var_anh, Cxx_anh = Cxx_anh[0], Cxx_anh[1:]                 # C(0), and C(t) at the times of the release
forces_anh = [0.4, 2.0, 5.0]
relax_anh = [release(M, t_on, t_off, dt, kBT, gamma_trap, 1.0, 1.0, f, 6)
             for f, M in zip(forces_anh, [100_000, 20_000, 20_000])]

print(f"anharmonic well: <x^2> = {var_anh:.3f}")
for f, r in zip(forces_anh, relax_anh):
    print(f"   f = {f:3.1f}:  displacement / (beta f) just after release = {r[0] / f:.3f}")
```

```{code-cell} python
:tags: [hide-input]
# fig: lr_regression
fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"wspace": 0.3})
ax.plot(t_trap, Cxx_trap, color=TEAL, lw=2.6, alpha=0.6)
ax.plot(t_rel[3::8], relax_harm[3::8] / f_harm, "o", ms=4, color=CARDINAL, mfc="white")
ax.axhline(0, color=GRAY, lw=0.8)
ax.text(15.6, 0.82, r"$C_{xx}(t)$ at equilibrium", color=TEAL, ha="right")
ax.text(15.6, 0.6, r"after release, $f = 1$", color=CARDINAL, ha="right")
ax.text(15.6, -0.5, "harmonic", color=GRAY, ha="right")
ax.set_xlim(0, 16); ax.set_ylim(-0.6, 1.05)
ax.set_xlabel("time after the force is switched off"); ax.set_ylabel(r"$\langle x(t)\rangle / \beta f$")

bx.plot(t_rel, Cxx_anh, color=TEAL, lw=2.6, alpha=0.6)
for f, r, color, y in zip(forces_anh, relax_anh, [CARDINAL, ORANGE, PURPLE], [0.4, 0.33, 0.26]):
    bx.plot(t_rel[3::8], r[3::8] / f, "o", ms=4, color=color, mfc="white")
    bx.text(11.7, y, f"$f = {f:g}$", color=color, ha="right")
bx.axhline(0, color=GRAY, lw=0.8)
bx.text(11.7, 0.47, r"$C_{xx}(t)$", color=TEAL, ha="right")
bx.text(11.7, -0.25, "anharmonic", color=GRAY, ha="right")
bx.set_xlim(0, 12); bx.set_ylim(-0.3, 0.52)
bx.set_xlabel("time after the force is switched off"); bx.set_ylabel(r"$\langle x(t)\rangle / \beta f$")
plt.show()
```

Fig. Relaxation after a constant force is switched off (points), against the autocorrelation function of the position in an equilibrium run (thick line). Left: the harmonic trap $U = x^2/2$. Right: the anharmonic well $U = x^2/2 + x^4/4$, for three forces. Units: $m = k_BT = 1$, with $\gamma = 0.5$.

- **In the harmonic trap the released particles retrace the equilibrium correlation function**, oscillations included.
- **In the anharmonic well the weak force does the same.** The relaxation was predicted by a run in which the force never appeared.
- **The strong forces show where the theorem stops.** The displacement per unit force is smaller, because the quartic wall stiffens the well, and the oscillation is faster, because a particle far up the wall feels a larger restoring force.
- **Linear response needs $f\sqrt{\langle x^2\rangle} \ll k_BT$**, here $f \ll 1.5$. In the harmonic trap the equation of motion is linear and the result holds for any force. That is special to harmonic systems.

The widget runs the experiment live. The teal ensemble is at equilibrium. The red one starts displaced by the force and is released.

```{anywidget} ../widgets/regression.mjs
{"gamma": 0.5, "force": 0.5, "well": "harmonic"}
```

- **In the harmonic well, raise the force.** The red histogram starts farther out, and the points do not move.
- **In the anharmonic well, raise the force.** The first point drops below the line, and the points run ahead of it.
- **Raise the friction.** The oscillations disappear from both curves at the same setting.

### The fluctuation-dissipation theorem

A force that is switched off at $t = 0$ is one particular history. For a weak force $f(t)$ with any history, the most general linear relation between the force and the average of $B$ sums the effects of the force at all earlier times. The function that weights them is the **response function** $\chi_{BA}(t)$, the response to a short kick: for $f(t') = \delta(t')$ the average is $\langle\Delta B(t)\rangle = \chi_{BA}(t)$.

:::{important} **Linear response and the fluctuation-dissipation theorem**

$$
\begin{aligned}
\langle \Delta B(t) \rangle &= \int_{-\infty}^{t} \chi_{BA}(t - t')\, f(t')\, dt' \\
\chi_{BA}(t) &= -\beta\, \frac{d}{dt}\, \langle \delta A(0)\, \delta B(t) \rangle_0 \qquad (t > 0)
\end{aligned}
$$

- **Linearity**: the responses to kicks at different times add. **Causality**: $\chi(t) = 0$ for $t < 0$.
- The left side describes how the system responds when it is driven. The right side is a property of the system at rest. Of the perturbation, only the variable it couples to appears.
- **Static limit.** A constant force gives $\langle\Delta B\rangle = \beta\,\langle\delta A\,\delta B\rangle\,f$: the susceptibility is $\beta$ times a covariance, the fluctuation formula of the equilibrium ensembles.
- Lecture 6.1 met the theorem in a second form, $\langle R(t)R(t')\rangle = 2m\gamma k_BT\,\delta(t - t')$. Both say that the friction a system exerts and the noise it makes have one origin.

:::

:::{tip} **Going further: from regression to the response function**
:class: dropdown

**Step 1: apply the linear relation to the step**, $f(t') = f$ for $t' < 0$ and zero afterward. With $s = t - t'$,

$$
\langle \Delta B(t) \rangle = f \int_{-\infty}^{0} \chi_{BA}(t - t')\, dt' = f \int_t^\infty \chi_{BA}(s)\, ds
$$

**Step 2: the regression result gives the same quantity:**

$$
f \int_t^\infty \chi_{BA}(s)\, ds = \beta f\, C_{AB}(t)
$$

**Step 3: differentiate both sides with respect to $t$:**

$$
\chi_{BA}(t) = -\beta\, \frac{d C_{AB}}{dt}
$$

**Step 4: the static limit.** Leave a constant force on forever. The response is $f\int_0^\infty\chi_{BA}(s)\,ds$, and the integral of a derivative is the difference of its end values:

$$
\chi_{BA}^{\rm static} = \beta\,\big[C_{AB}(0) - C_{AB}(\infty)\big] = \beta\, \langle \delta A\, \delta B \rangle
$$

- For the trapped particle with $A = B = x$: $\chi_{xx}(t) = -\beta\dot{C}_{xx} = (m\omega_1)^{-1}e^{-\gamma t/2}\sin\omega_1 t$. The temperature has cancelled, and what is left is the textbook response of a damped oscillator to a kick.
- Its static limit is $\langle\Delta x\rangle = \beta\langle x^2\rangle f = f/\kappa$, which is Hooke's law.
- For a magnet $A = B = M$ and the force is the field: $\chi_T = \beta\langle\delta M^2\rangle$, the formula of Lecture 4.1.
:::

:::{tip} **Going further: the static limit and the partition function**
:class: dropdown

The static limit can be reached without any dynamics, and the route shows what kind of statement linear response is.

**Step 1: the partition function with the force on.** The energy is $H_0 - fA$, so

$$
Z(f) = \sum_{\text{states}} e^{-\beta (H_0 - fA)} = Z(0)\,\big\langle e^{\beta fA}\big\rangle_0
$$

**Step 2: $\ln Z$ generates the cumulants of $A$** ([Appendix A6](../appendix_a/a6_large_deviations.md)). Expanding in the force,

$$
\ln\frac{Z(f)}{Z(0)} = \beta f\,\langle A\rangle_0 + \frac{(\beta f)^2}{2}\,\langle\delta A^2\rangle_0 + \frac{(\beta f)^3}{6}\,\langle\delta A^3\rangle_0 + \dots
$$

**Step 3: the mean is the first derivative:**

$$
\langle A\rangle_f = \frac{\partial\ln Z}{\partial(\beta f)} = \langle A\rangle_0 + \beta f\,\langle\delta A^2\rangle_0 + \frac{(\beta f)^2}{2}\,\langle\delta A^3\rangle_0 + \dots
$$

**Step 4: read off the response.** The linear term is the static limit of the theorem, and the next one is the first correction:

$$
\chi^{\rm static} = \frac{\partial\langle A\rangle}{\partial f}\bigg|_{f = 0} = \beta\,\langle\delta A^2\rangle_0
$$

- Linear response is the statement that the free energy $-k_BT\ln Z(f)$ is a parabola in the force. Equivalently, the fluctuations of $A$ are Gaussian, and its rate function is a parabola around the mean.
- For a large system that is the central limit theorem, which is why linear response works so well for macroscopic samples.
- The corrections are the higher cumulants. In a symmetric well the third cumulant vanishes and the first correction is of order $f^3$ (Problem 5).
- The fluctuation-dissipation theorem is the same statement for time-dependent forces, with correlation functions in place of the variance.
:::

Pull a free Brownian particle with a constant force $f$. It reaches a drift velocity $\langle v\rangle = \mu f$, where $\mu$ is the **mobility**. Here the force couples to $A = x$ and the observable is $B = v$, so the theorem gives $\chi_{vx}(t) = -\beta\,\tfrac{d}{dt}\langle x(0)\,v(t)\rangle = \beta\,\langle v(0)\,v(t)\rangle$, by the first identity of the dropdown on stationarity. The static limit is $\mu = \beta\int_0^\infty C_{vv}(t)\,dt$, and by the Green-Kubo relation the integral is $D$:

$$
\mu = \frac{D}{k_BT}
$$

This is the Einstein relation of Lecture 6.1, now without a model of the bath. Mobility is a response to a force. Diffusion happens with no force at all. They are tied together because the same molecular collisions cause both.

```{code-cell} python
:tags: [hide-input]
# a constant force on a free Langevin particle: drift velocity against the Einstein relation
f_pull = 0.5
v_pulled = baoab(0.0, 0.0, 4_000_000, dt, kBT, gamma_free, 0.0, 0.0, f_pull, 0.0, 3)[1]
D_GK = cumulative_trapezoid(C_long, t_free, initial=0)[-1]
print(f"drift velocity <v>   = {v_pulled[burn:].mean():.3f}")
print(f"D f / kT             = {D_GK * f_pull / kBT:.3f}   (D = {D_GK:.3f}, no force applied)")
print(f"exact, f / m gamma   = {f_pull / gamma_free:.3f}")
```

:::{note} **Example: a protein in an electric field**

A protein with the diffusion coefficient $1.0\times10^{-10}\ \text{m}^2/\text{s}$ carries a net charge of $+5e$. Find its drift speed in a field of 1000 V/m at 298 K, as in gel-free electrophoresis. Ignore the screening of the charge by counterions.

**Solution.** The force is

$$
f = qE = 5 \times (1.60\times10^{-19}\ \text{C})(1000\ \text{V/m}) = 8.0\times10^{-16}\ \text{N}
$$

The Einstein relation gives the mobility from the diffusion coefficient:

$$
\mu = \frac{D}{k_BT} = \frac{1.0\times10^{-10}}{4.11\times10^{-21}} = 2.4\times10^{10}\ \text{m/(N s)}
$$

The drift speed is the mobility times the force:

$$
\langle v\rangle = \mu f = (2.4\times10^{10})(8.0\times10^{-16}) = 1.9\times10^{-5}\ \text{m/s} = 19\ \mu\text{m/s}
$$

A measurement of diffusion, made with no field, has predicted the outcome of an electrophoresis experiment. In a real buffer the cloud of counterions of [Lecture 5.3](../5_fluids/03_electrolytes.md) screens part of the charge, and the speed is lower.
:::

### Spectra

Spectroscopy does not kick a sample and watch it relax. It drives the sample at one frequency and measures how much energy is absorbed. The two experiments contain the same information, and the Fourier transform converts between them. The convention is that of Appendix A3:

$$
\tilde{C}(\omega) = \int_{-\infty}^{\infty} C(t)\, e^{i \omega t}\, dt, \qquad
\chi(\omega) = \int_0^\infty \chi(t)\, e^{i \omega t}\, dt = \chi'(\omega) + i \chi''(\omega)
$$

$\tilde{C}(\omega)$ is the **spectral density** of the fluctuations of $A$. Because $C(t)$ is real and even, $\tilde{C}(\omega)$ is real and even, and $C(0) = \int\tilde{C}(\omega)\,d\omega/2\pi$: the spectral density distributes the variance of $A$ over frequencies. Other texts place the $2\pi$ differently or use $e^{-i\omega t}$, which changes the sign of $\chi''$.

:::{important} **Fluctuation-dissipation theorem in frequency**

$$
\chi''(\omega) = \frac{\beta \omega}{2}\, \tilde{C}(\omega), \qquad P(\omega) = \tfrac{1}{2}\, \omega\, \chi''(\omega)\, f_0^2
$$

- $\chi'(\omega)$: the part of the response **in phase** with a force $f_0\cos\omega t$. $\chi''(\omega)$: the part a quarter of a period behind.
- $P(\omega)$: the power absorbed from the force, averaged over a period. Only $\chi''$ absorbs.
- **A system absorbs energy at the frequencies at which it already fluctuates.** This is where the theorem gets its name: $\chi''$ is the dissipation, $\tilde{C}$ the fluctuation.
- Together: $P(\omega) = \tfrac14\beta\omega^2\,\tilde{C}(\omega)\,f_0^2$. An absorption spectrum is the Fourier transform of an equilibrium correlation function.

:::

:::{tip} **Going further: the theorem in frequency, and the absorbed power**
:class: dropdown

**Step 1: drive at one frequency.** Insert $f(t') = f_0\cos\omega t'$ in the linear relation and substitute $s = t - t'$:

$$
\begin{aligned}
\langle \Delta A(t) \rangle &= f_0\int_0^\infty\chi(s)\cos\omega(t - s)\,ds \\
&= f_0 \big[ \chi'(\omega) \cos \omega t + \chi''(\omega) \sin \omega t \big]
\end{aligned}
$$

with $\chi' = \int_0^\infty\chi(s)\cos\omega s\,ds$ and $\chi'' = \int_0^\infty\chi(s)\sin\omega s\,ds$.

**Step 2: the absorbed power** is the force times the rate of change of $A$, averaged over a period. The term with $\chi'$ averages to zero:

$$
\begin{aligned}
P(\omega) = \overline{f(t)\, \frac{d \langle A \rangle}{dt}} &= f_0^2\,\omega\,\Big[-\chi'\,\overline{\cos\omega t\,\sin\omega t} + \chi''\,\overline{\cos^2\omega t}\Big] \\
&= \tfrac{1}{2}\, \omega\, \chi''(\omega)\, f_0^2
\end{aligned}
$$

**Step 3: take the sine transform of $\chi(t) = -\beta\dot{C}(t)$** and integrate by parts. The boundary terms vanish:

$$
\chi''(\omega) = -\beta \int_0^\infty \dot{C}(t) \sin \omega t\, dt = \beta \omega \int_0^\infty C(t) \cos \omega t\, dt
$$

**Step 4: use that $C(t)$ is even**, so that $\int_0^\infty C\cos\omega t\,dt = \tfrac12\tilde{C}(\omega)$:

$$
\chi''(\omega) = \frac{\beta \omega}{2}\, \tilde{C}(\omega)
$$

- The power is never negative, because a spectral density is never negative: a system at equilibrium can only absorb from a weak periodic force.
- The **Wiener-Khinchin theorem** gives the spectral density from the signal itself, $\tilde{C}(\omega) = \lim_{T\to\infty}\tfrac1T\langle|\int_0^T\delta A(t)\,e^{i\omega t}dt|^2\rangle$. That is what a spectrum analyzer measures.
- This is the classical theorem. In quantum mechanics the factor $\beta\omega/2$ becomes $\tanh(\beta\hbar\omega/2)/\hbar$.
:::

Two shapes cover most of what is measured.

**Relaxation.** If a fluctuation decays exponentially, $C(t) = C(0)\,e^{-|t|/\tau}$, then with the static susceptibility $\chi_0 = \beta C(0)$,

$$
\tilde{C}(\omega) = \frac{2\, C(0)\, \tau}{1 + \omega^2 \tau^2}, \qquad
\chi' = \frac{\chi_0}{1 + \omega^2 \tau^2}, \qquad
\chi'' = \frac{\chi_0\, \omega \tau}{1 + \omega^2 \tau^2}
$$

The spectral density is a Lorentzian centered at zero frequency, and the loss $\chi''$ is a broad peak at $\omega\tau = 1$. At low frequency the system follows the force and nothing is absorbed. At high frequency it cannot respond at all. This is **Debye relaxation**, the shape of the dielectric loss of a polar liquid, where $A$ is the total dipole moment. An overdamped particle in a trap is the mechanical analogue, with $\tau = m\gamma/\kappa$.

**Resonance.** For the particle in a harmonic trap the equation of motion gives the response directly:

$$
\chi(\omega) = \frac{1/m}{\omega_0^2 - \omega^2 - i \gamma \omega}, \qquad
\chi''(\omega) = \frac{\gamma \omega / m}{(\omega_0^2 - \omega^2)^2 + \gamma^2 \omega^2}
$$

When the friction is weak the loss is a narrow peak at $\omega_0$. When it is strong, $\gamma \gg \omega_0$, the same formula reduces to Debye relaxation. One model contains both shapes. Both are checked below from trajectories on which no force acted.

```{code-cell} python
:tags: [hide-input]
def spectral_density(x, dt, nperseg=2**15):
    """Two-sided spectral density of the signal x, in the convention of this page."""
    freq, S = welch(x, fs=1 / dt, nperseg=nperseg)        # one-sided, per unit frequency in Hz
    return 2 * np.pi * freq[2:], S[2:] / 2                # omega, and the density (lowest bins dropped)

def chi_oscillator(w, gamma, w0=1.0):
    """Complex susceptibility of the damped oscillator (m = 1)."""
    return 1.0 / (w0**2 - w**2 - 1j * gamma * w)

def log_bin(w, y, per_decade=12):
    """Average a noisy spectrum inside logarithmically spaced bins."""
    edges = 10**np.arange(np.log10(w[0]), np.log10(w[-1]) + 1e-9, 1 / per_decade)
    idx = np.digitize(w, edges)
    keep = np.unique(idx)
    return np.array([w[idx == i].mean() for i in keep]), np.array([y[idx == i].mean() for i in keep])

spectra = {}
for g in (0.5, 10.0):                                     # resonance, and relaxation
    x_eq = baoab(0.0, 0.0, 4_000_000, dt, kBT, g, 1.0, 0.0, 0.0, 0.0, 7)[0]
    spectra[g] = spectral_density(x_eq[burn:], dt)
```

```{code-cell} python
:tags: [hide-input]
# fig: lr_spectrum
fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"wspace": 0.3})
w_line = np.logspace(-2.4, 1.2, 600)
for g, color in [(0.5, CARDINAL), (10.0, TEAL)]:
    wb, Cb = log_bin(*spectra[g])
    chi2 = chi_oscillator(w_line, g).imag
    ax.loglog(w_line, 2 * kBT * chi2 / w_line, lw=1.4, color=color)
    ax.loglog(wb, Cb, "o", ms=4, color=color, mfc="white")
    bx.semilogx(w_line, chi2, lw=1.4, color=color)
    bx.semilogx(wb, 0.5 * wb * Cb / kBT, "o", ms=4, color=color, mfc="white")
tau_D = 10.0                                              # gamma / omega_0^2
ax.loglog(w_line, 2 * kBT * tau_D / (1 + (w_line * tau_D)**2), color=GRAY, lw=1.3, ls=":")
bx.semilogx(w_line, w_line * tau_D / (1 + (w_line * tau_D)**2), color=GRAY, lw=1.3, ls=":")
ax.text(0.006, 4.5, r"$\gamma = 10$", color=TEAL)
ax.text(1.5, 3.0, r"$\gamma = 0.5$", color=CARDINAL)
ax.text(13, 5e-2, "Debye", color=GRAY, ha="right")
ax.set_xlim(4e-3, 15); ax.set_ylim(1e-5, 60)
ax.set_xlabel(r"frequency $\omega$"); ax.set_ylabel(r"spectral density $\tilde{C}_{xx}(\omega)$")
bx.text(0.012, 0.56, "relaxation", color=TEAL)
bx.text(0.6, 1.6, "resonance", color=CARDINAL, ha="right")
bx.set_xlim(4e-3, 15); bx.set_ylim(0, 2.2)
bx.set_xlabel(r"frequency $\omega$"); bx.set_ylabel(r"loss $\chi''(\omega)$")
plt.show()
```

Fig. A particle in a harmonic trap with $\omega_0 = 1$, at weak friction ($\gamma = 0.5$) and at strong friction ($\gamma = 10$). Left: the spectral density of the position from equilibrium trajectories (points) and from the exact response (lines). Right: the loss, from $\tfrac12\beta\omega\,\tilde{C}_{xx}$ of the trajectories (points) and exact (lines). Dotted: Debye relaxation with $\tau = \gamma/\omega_0^2 = 10$.

- **The points are spectra of trajectories on which no force acted.** The lines are exact responses to a force. They agree.
- **Strong friction: relaxation.** The spectrum is flat up to $\omega \approx 1/\tau = 0.1$ and falls as $\omega^{-2}$ beyond. The loss is the Debye peak at $\omega\tau = 1$.
- **Weak friction: resonance.** The spectral weight collects in a peak at $\omega_0 = 1$.
- **Above $\omega \approx 3$ the trajectory falls below the Debye line.** There the inertia of the particle, which the Debye model ignores, begins to matter.

:::{note} **Example: where does water absorb microwaves?**

The total dipole moment of liquid water at 298 K relaxes nearly exponentially, with $\tau = 8.3\ \text{ps}$. At which frequency is the dielectric loss largest? A microwave oven works at 2.45 GHz. What fraction of the maximal loss does it use?

**Solution.** The Debye loss $\chi'' \propto \omega\tau/(1 + \omega^2\tau^2)$ is largest at $\omega\tau = 1$:

$$
\nu_{\max} = \frac{1}{2\pi\tau} = \frac{1}{2\pi\,(8.3\times10^{-12}\ \text{s})} = 1.9\times10^{10}\ \text{Hz} = 19\ \text{GHz}
$$

At 2.45 GHz, $\omega\tau = 2.45/19 = 0.13$, and the loss relative to its maximum of $\chi_0/2$ is

$$
\frac{\chi''}{\chi''_{\max}} = \frac{2\,\omega\tau}{1 + \omega^2\tau^2} = \frac{2 \times 0.13}{1 + 0.13^2} = 0.25
$$

The oven works well below the peak. That is deliberate: at the peak the radiation would be absorbed in the outer few millimeters of the food, and the inside would stay cold. The picoseconds that a water molecule needs to turn set the frequency scale of the whole application.
:::

### Absorption and line shapes

The last test is the spectroscopic one. Drive the weakly damped oscillator at a frequency $\omega$, wait for the transient to die out, and measure two things: the mean position at each phase of the drive, and the mean power $\overline{f(t)\,v(t)}$ delivered by the force. Then compare with what the undriven fluctuations predict.

```{code-cell} python
:tags: [hide-input]
f0, gamma_dr = 0.5, 0.5
w_drive = np.array([0.4, 0.6, 0.8, 0.9, 1.0, 1.1, 1.2, 1.4, 1.7, 2.0])
power, folded = [], {}
for i, w in enumerate(w_drive):
    n = int(round(4000 * 2 * np.pi / w / dt))                     # 4000 periods
    x_dr, v_dr = baoab(0.0, 0.0, n, dt, kBT, gamma_dr, 1.0, 0.0, f0, w, 20 + i)
    t_dr = (np.arange(n) + 1) * dt
    x_dr, v_dr, t_dr = x_dr[2 * burn:], v_dr[2 * burn:], t_dr[2 * burn:]
    power.append(np.mean(f0 * np.cos(w * t_dr) * v_dr))            # work done on the particle per unit time
    if w in (0.4, 1.0, 2.0):                                       # mean position at fixed phase of the drive
        phase = (w * t_dr) % (2 * np.pi)
        bins = np.linspace(0, 2 * np.pi, 25)
        which = np.digitize(phase, bins) - 1
        folded[w] = (0.5 * (bins[1:] + bins[:-1]), np.array([x_dr[which == b].mean() for b in range(24)]))
power = np.array(power)
print(f"absorbed power at resonance: {power[4]:.3f}   (f0^2 / 2 m gamma = {f0**2 / (2 * gamma_dr):.3f})")
```

```{code-cell} python
:tags: [hide-input]
# fig: lr_absorption
fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"wspace": 0.3})
ph = np.linspace(0, 2 * np.pi, 200)
ax.plot(ph, f0 * np.cos(ph), color=GRAY, lw=1.3, ls="--")
for w, color in zip((0.4, 1.0, 2.0), (TEAL, CARDINAL, ORANGE)):
    chi = chi_oscillator(w, gamma_dr)
    ax.plot(ph, f0 * (chi.real * np.cos(ph) + chi.imag * np.sin(ph)), lw=1.4, color=color)
    ax.plot(*folded[w], "o", ms=4, color=color, mfc="white")
ax.text(2.9, -0.8, "force", color=GRAY, ha="center")
ax.text(np.pi / 2, 1.1, r"$\omega = 1$", color=CARDINAL, ha="center")
ax.text(5.4, 0.68, r"$\omega = 0.4$", color=TEAL, ha="center")
ax.text(5.3, -0.34, r"$\omega = 2$", color=ORANGE, ha="center")
ax.set_xticks([0, np.pi / 2, np.pi, 3 * np.pi / 2, 2 * np.pi], ["0", r"$\pi/2$", r"$\pi$", r"$3\pi/2$", r"$2\pi$"])
ax.set_xlim(0, 2 * np.pi); ax.set_ylim(-1.15, 1.32)
ax.set_xlabel(r"phase of the drive $\omega t$"); ax.set_ylabel(r"mean position $\langle x\rangle$")

w, C = spectra[0.5]
sel = (w > 0.3) & (w < 2.2)
wb, Cb = log_bin(w[sel], C[sel], per_decade=40)
bx.plot(wb, wb**2 * Cb * f0**2 / (4 * kBT), color=TEAL, lw=2.6, alpha=0.6)
bx.plot(w_drive, power, "o", ms=6, color=CARDINAL, mfc="white")
top = f0**2 / (2 * gamma_dr)                              # the peak, at half of which the width is read
bx.annotate("", xy=(1 + gamma_dr / 2, top / 2), xytext=(1 - gamma_dr / 2, top / 2),
            arrowprops=dict(arrowstyle="<->", color=GRAY, lw=1))
bx.text(1.0, top / 2 - 0.03, r"width $\gamma$", color=GRAY, ha="center")
bx.text(2.15, 0.22, "from fluctuations,\n" + r"$\frac{1}{4}\beta\omega^2\tilde{C}_{xx}f_0^2$", color=TEAL, ha="right")
bx.text(2.15, 0.16, "driven runs", color=CARDINAL, ha="right")
bx.set_xlim(0.3, 2.2); bx.set_ylim(0, 0.3)
bx.set_xlabel(r"driving frequency $\omega$"); bx.set_ylabel("absorbed power")
plt.show()
```

Fig. The oscillator with $\omega_0 = 1$ and $\gamma = 0.5$, driven by the force $f_0\cos\omega t$ with $f_0 = 0.5$. Left: the mean position at each phase of the drive (points) against $f_0[\chi'\cos\omega t + \chi''\sin\omega t]$ (lines), below, at and above resonance. Dashed: the force. Right: the absorbed power measured in the driven runs (points), and the prediction from the spectrum of the undriven fluctuations (thick line).

- **Below resonance the particle follows the force in phase. Above, it moves in antiphase.** In neither case is much energy absorbed.
- **At resonance the position lags by a quarter of a period.** The velocity is then in phase with the force, and the absorption is largest.
- **The measured absorption line is the spectrum of the equilibrium fluctuations**, computed before any force was applied.
- **The line has the width $\gamma$.** The correlation function decays as $e^{-\gamma t/2}$.

Near the resonance the line is a Lorentzian, and its width is a statement about memory.

:::{important} **Line shape**

$$
P(\omega) \propto \omega\, \chi''(\omega) \approx \frac{1}{2m}\, \frac{\gamma/2}{(\omega - \omega_0)^2 + (\gamma/2)^2}
$$

- A Lorentzian centered at $\omega_0$, with the full width at half maximum $\gamma$.
- **The width of a spectral line is the decay rate of the correlation function behind it.** A narrow line means long memory.
- A correlation function $e^{-|t|/T_2}\cos\omega_0t$ gives a line of width $2/T_2$. The time $T_2$ is the **dephasing time** of the vibration.
- Light couples to the dipole moment $\boldsymbol{\mu}$ of the sample through the energy $-\boldsymbol{\mu}\cdot\mathbf{E}(t)$, so the absorption of light is $\alpha(\omega) \propto \beta\omega^2\int_{-\infty}^{\infty}\langle\boldsymbol{\mu}(0)\cdot\boldsymbol{\mu}(t)\rangle\,e^{i\omega t}\,dt$.
- **An infrared spectrum is the Fourier transform of the dipole autocorrelation function.**

:::

This is how a vibrational spectrum is computed from a simulation. Run at equilibrium, save the total dipole moment, and Fourier transform its autocorrelation function. The result has a peak for every vibration that modulates the dipole, with a width set by how quickly that vibration loses its phase in the liquid. The oscillator above is the model of one such band: a charged mass on a spring, damped by its surroundings. Real spectra need more care. The dipole moment has to come from a good model of the electronic structure, and nuclear quantum effects are added as correction factors that depend on the frequency.

### Summary

```{list-table}
:header-rows: 1
:widths: 22 38 40

* - Idea
  - Key equation
  - What it says
* - Time correlation function
  - $C_{AB}(t) = \langle\delta A(0)\,\delta B(t)\rangle$
  - It starts at a static variance and decays as the system forgets.
* - Error of an estimate
  - $\sigma_C \approx C(0)\sqrt{\tau_c/T_{\rm run}}$
  - The same at every lag, so the tail is the least reliable part.
* - Green-Kubo
  - $D = \int_0^\infty\langle v_x(0)\,v_x(t)\rangle\,dt$
  - A transport coefficient is the integral of a correlation of fluxes at equilibrium.
* - Regression
  - $\langle\Delta B(t)\rangle = \beta f\,C_{AB}(t)$
  - A small prepared deviation decays as a spontaneous fluctuation does.
* - Fluctuation-dissipation
  - $\chi_{BA}(t) = -\beta\,\dot{C}_{AB}(t)$
  - The response to a weak force is fixed by fluctuations at equilibrium.
* - In frequency
  - $\chi''(\omega) = \tfrac12\beta\omega\,\tilde{C}(\omega)$
  - A system absorbs where it fluctuates. A line width is a decay rate.
```

Further reading: D. Chandler, *Introduction to Modern Statistical Mechanics*, chapter 8; R. Zwanzig, *Nonequilibrium Statistical Mechanics*, chapters 1 and 7; R. Kubo, Rep. Prog. Phys. **29**, 255 (1966); D. A. McQuarrie, *Statistical Mechanics*, chapters 21 and 22; D. Frenkel and B. Smit, *Understanding Molecular Simulation*, chapter 4.

Everything on this page holds near equilibrium, to first order in the force. Two things lie beyond it. One is the slowest fluctuation of all, the crossing of a barrier, whose rate [Lecture 6.4](04_rates.md) calculates. The other is a system driven far from equilibrium, where the [fluctuation theorems of Lecture 6.6](06_fluctuation_theorems.md) take the place of the theorem of this page.

### Problems

Problems 1 to 5 come with worked solutions. Problems 6 to 8 are for class and homework, without solutions.

#### Problem 1: Stationarity at work

A particle is bound in a potential, so that its position stays finite. (a) Show from stationarity that $\langle x(0)\,v(t)\rangle = -\langle v(0)\,x(t)\rangle$ and that $\ddot{C}_{xx}(t) = -C_{vv}(t)$. (b) Show that $\int_0^\infty C_{vv}(t)\,dt = 0$ without knowing the potential. (c) Find the mean squared displacement $\langle[x(t) - x(0)]^2\rangle$ in terms of $C_{xx}$, and its value at long times.

:::{admonition} **Solution**
:class: dropdown solution

(a) Stationarity says $\langle x(s)\,x(s + t)\rangle$ does not depend on $s$. Its derivative with respect to $s$ at $s = 0$ is

$$
\langle v(0)\,x(t)\rangle + \langle x(0)\,v(t)\rangle = 0
$$

which is the first identity. Now $\dot{C}_{xx}(t) = \langle x(0)\,v(t)\rangle = -\langle v(0)\,x(t)\rangle$, and one more derivative with respect to $t$ gives

$$
\ddot{C}_{xx}(t) = -\langle v(0)\,v(t)\rangle = -C_{vv}(t)
$$

(b) Integrate the result of part (a):

$$
\int_0^\infty C_{vv}(t)\,dt = -\Big[\dot{C}_{xx}(t)\Big]_0^\infty = \dot{C}_{xx}(0) - \dot{C}_{xx}(\infty)
$$

The first term is $\langle x\,v\rangle = 0$, because position and velocity are uncorrelated at equal times. The second vanishes because the correlation function of a bound particle decays to zero and stays there. So the integral is zero, whatever the potential.

(c) Expand the square and use $\langle x(t)^2\rangle = \langle x(0)^2\rangle$:

$$
\big\langle[x(t) - x(0)]^2\big\rangle = 2\,\big[C_{xx}(0) - C_{xx}(t)\big] \;\longrightarrow\; 2\,\langle\delta x^2\rangle
$$

The mean squared displacement saturates at twice the variance of the position. Its slope at long times is zero, so $D = 0$, in agreement with part (b) and the Green-Kubo relation. A bound particle does not diffuse, and its velocity correlation function says so through the cancellation of its positive and negative parts.
:::

#### Problem 2: Debye relaxation

A correlation function decays as $C(t) = C(0)\,e^{-|t|/\tau}$. (a) Find $\chi(t)$, $\chi'(\omega)$ and $\chi''(\omega)$ from the fluctuation-dissipation theorem, and confirm that $\chi'' = \tfrac12\beta\omega\,\tilde{C}$. (b) Show that $\chi''$ is largest at $\omega\tau = 1$, and that its maximum is half the static susceptibility. (c) Show that a plot of $\chi''$ against $\chi'$ is a semicircle.

:::{admonition} **Solution**
:class: dropdown solution

(a) For $t > 0$, with $\chi_0 = \beta C(0)$,

$$
\chi(t) = -\beta\,\frac{dC}{dt} = \frac{\chi_0}{\tau}\,e^{-t/\tau}
$$

Its transform is

$$
\chi(\omega) = \frac{\chi_0}{\tau}\int_0^\infty e^{-t/\tau}\,e^{i\omega t}\,dt = \frac{\chi_0}{1 - i\omega\tau} = \frac{\chi_0\,(1 + i\omega\tau)}{1 + \omega^2\tau^2}
$$

so $\chi' = \chi_0/(1 + \omega^2\tau^2)$ and $\chi'' = \chi_0\,\omega\tau/(1 + \omega^2\tau^2)$. The spectral density is

$$
\tilde{C}(\omega) = 2\,C(0)\int_0^\infty e^{-t/\tau}\cos\omega t\,dt = \frac{2\,C(0)\,\tau}{1 + \omega^2\tau^2}
$$

and $\tfrac12\beta\omega\,\tilde{C} = \beta C(0)\,\omega\tau/(1 + \omega^2\tau^2) = \chi''$.

(b) With $u = \omega\tau$ the loss is $\chi_0\,u/(1 + u^2)$. Its derivative, $\chi_0(1 - u^2)/(1 + u^2)^2$, vanishes at $u = 1$, where $\chi'' = \chi_0/2$.

(c) Subtract half the static value from the real part:

$$
\chi' - \frac{\chi_0}{2} = \frac{\chi_0}{2}\,\frac{1 - u^2}{1 + u^2}
$$

Then

$$
\left(\chi' - \frac{\chi_0}{2}\right)^2 + \chi''^2 = \frac{\chi_0^2}{4}\,\frac{(1 - u^2)^2 + 4u^2}{(1 + u^2)^2} = \frac{\chi_0^2}{4}
$$

The points $(\chi', \chi'')$ lie on a circle of radius $\chi_0/2$ centered at $(\chi_0/2, 0)$, and since $\chi'' \ge 0$ on its upper half. This is the **Cole-Cole plot**. A measured loss that departs from the semicircle shows that the relaxation is not a single exponential.
:::

#### Problem 3: Line width and dephasing

The dipole autocorrelation function of a vibrational band is $C(t) = C(0)\,e^{-|t|/T_2}\cos\omega_0 t$. (a) Find $\tilde{C}(\omega)$, and show that for $\omega_0T_2 \gg 1$ the band is a Lorentzian at $\omega_0$ with the full width at half maximum $2/T_2$. (b) A band at 1650 cm$^{-1}$ in a liquid has a width of 10 cm$^{-1}$. Find $T_2$. (c) How many periods does the vibration complete before its phase is lost?

:::{admonition} **Solution**
:class: dropdown solution

(a) Write the cosine as two exponentials. Each gives a Lorentzian, as in Problem 2 with the frequency shifted by $\pm\omega_0$:

$$
\tilde{C}(\omega) = C(0)\left[\frac{T_2}{1 + (\omega - \omega_0)^2T_2^2} + \frac{T_2}{1 + (\omega + \omega_0)^2T_2^2}\right]
$$

For $\omega_0T_2 \gg 1$ and $\omega$ near $\omega_0$ the second term is negligible. The first falls to half its peak value where $|\omega - \omega_0| = 1/T_2$, so the full width is $\Delta\omega = 2/T_2$.

(b) A width in wavenumbers converts to an angular frequency with $\Delta\omega = 2\pi c\,\Delta\tilde{\nu}$:

$$
\Delta\omega = 2\pi\,(2.998\times10^{10}\ \text{cm/s})(10\ \text{cm}^{-1}) = 1.88\times10^{12}\ \text{s}^{-1}
$$

$$
T_2 = \frac{2}{\Delta\omega} = 1.06\times10^{-12}\ \text{s} = 1.1\ \text{ps}
$$

(c) The period is $1/c\tilde{\nu}_0 = 1/(2.998\times10^{10} \times 1650) = 20\ \text{fs}$, so

$$
\frac{T_2}{\text{period}} = \frac{1060\ \text{fs}}{20\ \text{fs}} = 52
$$

The vibration keeps its phase for about fifty periods. A width in a spectrum is a time in the liquid: narrow bands belong to vibrations that the surroundings disturb little.
:::

#### Problem 4: Why viscosity is harder than diffusion

A simulation of 1000 molecules runs for 100 ps. The velocity of a molecule and the off-diagonal stress of the box both have correlation times of about 0.1 ps. (a) Estimate the relative noise floor of the velocity correlation function and of the stress correlation function. (b) How long must the run be for the stress correlation function to be known to 1% of its initial value? (c) Why does a larger system help the first and not the second?

:::{admonition} **Solution**
:class: dropdown solution

(a) For one signal the floor is $\sqrt{\tau_c/T_{\rm run}}$. The velocity correlation function is an average over 1000 molecules, which are roughly independent, so

$$
\frac{\sigma_C}{C(0)} \approx \sqrt{\frac{\tau_c}{N\,T_{\rm run}}} = \sqrt{\frac{0.1}{1000 \times 100}} = 1\times10^{-3}
$$

The stress is one number for the whole box at each time:

$$
\frac{\sigma_C}{C(0)} \approx \sqrt{\frac{0.1}{100}} = 0.03
$$

Averaging the three off-diagonal elements $xy$, $xz$ and $yz$ lowers this by $\sqrt3$, to 0.02.

(b) Setting $\sqrt{\tau_c/T_{\rm run}} = 0.01$ gives $T_{\rm run} = 10^4\,\tau_c = 1\ \text{ns}$, or a third of that with three elements. The velocity correlation function reached the same quality in a picosecond.

(c) Diffusion is a property of single molecules, and each molecule in the box is another sample. The stress is a sum over all molecules, and a larger box still gives one value per time step. Its fluctuations shrink as $1/V$, but the Green-Kubo formula for the viscosity carries a factor $V$ that undoes this, and the relative error stays the same. Collective transport coefficients (viscosity, conductivity, thermal conductivity) are converged by running longer, and not by simulating more molecules.
:::

#### Problem 5: Dipoles in a field

A molecule with a permanent dipole moment $\mu_0$ rotates freely in a gas. A field $E$ along $z$ adds the energy $-\mu_0E\cos\theta$. (a) Use the static limit of the fluctuation-dissipation theorem to find the mean dipole moment along the field to first order in $E$. (b) Evaluate the fraction of alignment $\langle\cos\theta\rangle$ for water, $\mu_0 = 6.17\times10^{-30}\ \text{C m}$, at 298 K in a field of $10^6\ \text{V/m}$. (c) Find the exact result from the partition function, and the field at which linear response is off by 1%.

:::{admonition} **Solution**
:class: dropdown solution

(a) The force is $f = E$ and the observable is $A = \mu_z = \mu_0\cos\theta$. Without a field all orientations are equally likely, so $\langle\mu_z\rangle_0 = 0$ and $\langle\mu_z^2\rangle_0 = \mu_0^2\langle\cos^2\theta\rangle = \mu_0^2/3$. The static limit gives

$$
\langle\mu_z\rangle = \beta\,\langle\delta\mu_z^2\rangle_0\,E = \frac{\mu_0^2}{3k_BT}\,E
$$

This is the orientational polarizability of Debye. It falls with temperature because thermal motion works against the alignment.

(b) The ratio of the energy of the dipole in the field to the thermal energy is

$$
a = \frac{\mu_0E}{k_BT} = \frac{(6.17\times10^{-30})(10^6)}{4.11\times10^{-21}} = 1.5\times10^{-3}
$$

and $\langle\cos\theta\rangle = a/3 = 5\times10^{-4}$. Even a strong laboratory field aligns the molecules by a twentieth of a percent.

(c) The partition function of the orientation is

$$
Z(E) = \int_0^\pi e^{a\cos\theta}\,\sin\theta\,d\theta = \frac{2\sinh a}{a}
$$

and the mean is its logarithmic derivative, the **Langevin function**:

$$
\langle\cos\theta\rangle = \frac{\partial\ln Z}{\partial a} = \coth a - \frac1a = \frac{a}{3} - \frac{a^3}{45} + \dots
$$

The first term is linear response. The orientation is symmetric, so the third cumulant vanishes and the first correction is cubic. Its relative size is $a^2/15$, which reaches 1% at $a = 0.39$:

$$
E = \frac{0.39\,k_BT}{\mu_0} = \frac{0.39 \times 4.11\times10^{-21}}{6.17\times10^{-30}} = 2.6\times10^{8}\ \text{V/m}
$$

Air breaks down near $3\times10^6\ \text{V/m}$. For molecular dipoles in laboratory fields, linear response is as good as exact. It fails inside a liquid near an ion, where fields of this size are common.
:::

#### Problem 6: Green-Kubo by simulation

Write a simulation of a free Langevin particle at $k_BT/m = 1$. (a) Before trusting it, check equipartition, the exponential decay of the velocity correlation function, and that halving the time step changes neither. (b) Compute $D$ in two ways, from the integral of the velocity correlation function and from the slope of the mean squared displacement, for $\gamma = 0.2$, 1 and 5, and compare with $k_BT/m\gamma$. (c) For ten independent runs, plot the Green-Kubo estimate against the upper limit of the integral. Show that the spread between runs grows as the square root of the upper limit, and explain why. (d) Where would you cut off the integral?

#### Problem 7: Regression, live

Use the widget of this page. (a) In the harmonic well at $\gamma = 0.5$, raise the force from 0.25 to 3. What changes on the left, and why does nothing change on the right? (b) In the anharmonic well, find the force at which the first point lies 10% below the line. Compare with the condition $f\sqrt{\langle x^2\rangle} \ll k_BT$. (c) At strong force in the anharmonic well, does the released ensemble at first relax faster or more slowly than the fluctuations? Explain with the shape of the potential. (d) Set the friction to 8 in the harmonic well. Read the relaxation time from the curve and compare with $\gamma/\omega_0^2$.

#### Problem 8: Project, a spectrum from a trajectory

Simulate the Langevin particle in the trap $U = x^2/2$ at $k_BT = 1$ for $\gamma = 0.1$, 0.3 and 1, without any driving force.

(a) Compute the spectrum $\omega^2\tilde{C}_{xx}(\omega)$ from each trajectory and measure the width of the line. Compare with $\gamma$.

(b) Add the quartic term, $U = x^2/2 + x^4/4$, at $\gamma = 0.1$. Where is the line now, and why has it moved? Repeat at $k_BT = 0.2$ and explain the change with temperature.

(c) Drive the anharmonic oscillator at its line center with forces $f_0$ from 0.05 to 2, and measure the absorbed power divided by $f_0^2$. At which force does it begin to depend on $f_0$? This is saturation, the end of linear response in spectroscopy.

(d) State the checks you used to validate the spectra: the length of the run, the number of segments averaged, and the test against the exact line of the harmonic case.
