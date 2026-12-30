---
kernelspec:
  name: python3
  display_name: Python 3
---

# Brownian Motion and the Langevin Equation

[Slides for this lecture](https://dpotoyan.github.io/Statmech4ChemBio/slides/6_kinetics/01_langevin.html)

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

- The path of one Brownian particle is random and never repeats. The statistics of many paths are reproducible, and they obey deterministic equations.
- A process without memory obeys the **Chapman-Kolmogorov equation**. For a random walk it becomes the **diffusion equation**, which is also Fick's law combined with the conservation of particles.
- The **Langevin equation** is Newton's equation for one particle in a bath: the force of the potential, a friction force $-m\gamma v$, and a random force $R(t)$.
- Friction and noise come from the same collisions. The **fluctuation-dissipation theorem** fixes the strength of the noise, $2m\gamma k_BT$, so that the particle settles at the temperature of the bath.
- A free particle moves **ballistically** for a time $1/\gamma$ and **diffusively** afterward, with the **Einstein relation** $D = k_BT/m\gamma$.
- In water the velocity is forgotten at once, and the **overdamped** Langevin equation is enough. In a harmonic trap it gives the **Ornstein-Uhlenbeck process**, which can be solved exactly.

:::

### A grain under the microscope

Modules 1 to 5 asked one kind of question: what is the probability of a state at equilibrium? Time entered only as a way to take averages. This module asks how a system moves: how it reaches equilibrium, how fast, and what remains true when it is driven away. The place to start is the oldest experiment of the subject.

A micrometer-sized grain in water never rests. Robert Brown saw it in 1827, Einstein explained it in 1905 as the result of collisions with the molecules of the water, and Jean Perrin used it in 1908 to count those molecules. Perrin marked the position of a grain every 30 seconds and joined the marks by straight lines. The figure repeats his experiment on the computer for a bead of radius $0.5\ \mu\text{m}$ in water at 298 K.

```{code-cell} python
:tags: [hide-input]
kB, T = 1.380649e-23, 298.0
a, eta = 0.5e-6, 0.89e-3                              # radius of the bead (m), viscosity of water (Pa s)
D_bead = kB * T / (6 * np.pi * eta * a)               # diffusion coefficient (m^2/s), derived below

rng = np.random.default_rng(7)
dt_obs, n_obs, n_beads = 30.0, 40, 5000               # one mark every 30 s, 40 marks, 5000 beads
step = np.sqrt(2 * D_bead * dt_obs) * 1e6             # rms step along one axis, in micrometers
tracks = np.cumsum(step * rng.standard_normal((n_beads, n_obs, 2)), axis=1)
tracks = np.concatenate([np.zeros((n_beads, 1, 2)), tracks], axis=1)
t_obs = dt_obs * np.arange(n_obs + 1)

print(f"D of the bead: {D_bead * 1e12:.2f} square micrometers per second")
print(f"rms displacement along x in 30 s: {step:.1f} micrometers")
```

```{code-cell} python
:tags: [hide-input]
# fig: lg_brownian
fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"wspace": 0.3})
for k, color in zip([0, 1, 2], [TEAL, CARDINAL, ORANGE]):
    ax.plot(tracks[k, :, 0] + 45 * (k - 1), tracks[k, :, 1], "-o", ms=2.5, lw=0.9, color=color)
ax.set_aspect("equal"); ax.set_xlim(-85, 85); ax.set_ylim(-65, 65)
ax.set_xlabel(r"$x$ ($\mu$m)"); ax.set_ylabel(r"$y$ ($\mu$m)")

x2 = tracks[:, :, 0]**2
for k in range(6):
    bx.plot(t_obs / 60, x2[k], lw=0.8, color=GRAY, alpha=0.6)
bx.plot(t_obs / 60, x2.mean(axis=0), "o", ms=4, color=TEAL)
bx.plot(t_obs / 60, 2 * D_bead * 1e12 * t_obs, color=CARDINAL, lw=1.6)
bx.text(1.0, 1330, "one bead", color=GRAY)
bx.text(8.5, 820, "mean of 5000", color=TEAL, ha="right")
bx.text(16.2, 780, "$2Dt$", color=CARDINAL)
bx.set_xlim(0, 20); bx.set_ylim(0, 1500)
bx.set_xlabel("time (min)"); bx.set_ylabel(r"$x^2$ ($\mu$m$^2$)")
plt.show()
```

Fig. A bead of radius $0.5\ \mu\text{m}$ in water, marked every 30 seconds for 20 minutes. Left: the paths of three beads, drawn side by side. Right: the squared displacement along $x$ of six beads (gray), the mean over 5000 beads (points), and the line $2Dt$.

- **No two paths agree**, and a second run of the same bead gives a new one.
- **The squared displacement of one bead is erratic.** The mean over many beads grows in proportion to the time.
- **The slope is $2D$**, with $D = 0.49\ \mu\text{m}^2/\text{s}$. Perrin measured such slopes and obtained Avogadro's number from them.

Three questions follow.

- What equation does the density of many such particles obey?
- What equation does one particle obey, and what sets the strength of the random force in it?
- How does a particle that is held by a force, as in an optical trap, come to equilibrium?

### A process without memory

[Lecture 1.3](../1_stats/RandomWalk.md) followed a walker that takes a step of length $\ell$ to the left or to the right once every $\tau$. The walker has no memory: where it goes next depends on where it is, and not on how it got there. Such a process is called a **Markov process**. To go from $x_1$ at time $t_1$ to $x_3$ at time $t_3$ it must pass through some position $x_2$ at an intermediate time $t_2$. The two legs are independent, so their probabilities multiply. The intermediate positions exclude one another, so their contributions add.

:::{figure} ./figs/CK-visual.png
:width: 50%

The transition probability from $x_1$ to $x_3$ is the sum over every intermediate position $x_2$ of the probabilities of the two legs.
:::

:::{important} **Chapman-Kolmogorov equation**

$$
p(x_3, t_3 \mid x_1, t_1) = \int p(x_3, t_3 \mid x_2, t_2)\; p(x_2, t_2 \mid x_1, t_1)\, dx_2
$$

- $p(x_2, t_2 \mid x_1, t_1)$: the **transition probability** density, to be at $x_2$ at time $t_2$ given $x_1$ at time $t_1$.
- The equation is the product rule and the sum rule of probability ([Lecture 1.1](../1_stats/Probabilities_Counting.md)), applied to a process without memory.
- Its most used form advances the density by one step: $p(x, t + \tau) = \int p(x, t + \tau \mid x', t)\, p(x', t)\, dx'$.
- Every equation of motion for a probability in this module is this equation for a short time step.

:::

### The diffusion equation

For the random walk the transition probability is simple. A walker arrives at $x$ only from $x - \ell$ or from $x + \ell$, each with probability $1/2$:

$$
p(x, t + \tau) = \tfrac{1}{2}\, p(x - \ell, t) + \tfrac{1}{2}\, p(x + \ell, t)
$$

When the density changes little over one step, both sides can be expanded in a Taylor series. The first derivatives in $x$ cancel, because a step to the left is as likely as a step to the right. What is left, for small and frequent steps with $\ell^2/2\tau$ held fixed, is the diffusion equation. Lecture 1.3 gives the steps in a dropdown, and solves the equation by Fourier transform in another.

:::{important} **Diffusion equation**

$$
\frac{\partial p}{\partial t} = D\, \frac{\partial^2 p}{\partial x^2}, \qquad D = \frac{\ell^2}{2\tau}
$$

- $p(x, t)$: the probability density of the position. $D$: the **diffusion coefficient**, in $\text{m}^2/\text{s}$.
- The density changes at a rate set by its **curvature**: peaks sink and valleys fill.
- A walker released at $x = 0$ has the Gaussian density $p(x, t) = e^{-x^2/4Dt}/\sqrt{4\pi Dt}$, with the variance $2Dt$ of the figure.
- In three dimensions the second derivative becomes the Laplacian, $\partial p/\partial t = D\nabla^2 p$.

:::

The same equation follows from two macroscopic statements about a density $\rho(x, t)$ of particles and their **flux** $J(x, t)$, the number that crosses a unit area per unit time.

- **Particles are conserved.** The number in a thin slab changes only by the difference between the flux in and the flux out. This is the **continuity equation**, $\partial\rho/\partial t = -\partial J/\partial x$.
- **The flux runs down the gradient.** Random motion carries more particles from the crowded side of a plane than from the empty side, so $J = -D\,\partial\rho/\partial x$. This is **Fick's law**.

Substituting the second into the first gives the diffusion equation for $\rho$. For independent particles $\rho = Np$, and the two equations are the same. [Lecture 6.2](02_fokker_planck.md) keeps the continuity equation and adds to the flux the effect of a force.

The diffusion equation says how the density spreads. It does not say what one particle does between two marks of Perrin's record, where $D$ comes from, or what a force changes. For that we need an equation for the particle itself.

### The Langevin equation

In 1908 Paul Langevin wrote Newton's equation for one particle of mass $m$ in a potential $U(x)$ and divided the force of the bath into two parts. The part that depends on the velocity of the particle is **friction**: a particle moving to the right is hit harder from the front than from behind. The rest is a **random force** $R(t)$, which is there even when the particle is at rest.

:::{important} **Langevin equation**

$$
m \ddot{x} = -\frac{dU}{dx} - m \gamma \dot{x} + R(t), \qquad \langle R(t) \rangle = 0
$$

- $\gamma$: the **friction rate**, in 1/time. $1/\gamma$ is the time over which the particle forgets its velocity. Many texts write the friction force as $-\zeta\dot{x}$ with a friction coefficient $\zeta = m\gamma$.
- For a sphere of radius $a$ in a liquid of viscosity $\eta$, **Stokes' law** gives $m\gamma = 6\pi\eta a$.
- $R(t)$: the random force. It is the sum of a great many collisions, so it is Gaussian by the central limit theorem ([Lecture 1.3](../1_stats/RandomWalk.md)).
- The average $\langle\cdot\rangle$ is over realizations of the random force, that is, over an ensemble of particles.

:::

[Lecture 5.4](../5_fluids/04_MD.md) used this equation as a thermostat for a simulation. Here it is the model of Brownian motion itself. It is a **stochastic differential equation**: its solution $x(t)$ is a different function in every realization, and what can be predicted are averages.

:::{note} **Example: how long does a bead remember its velocity?**

The bead of the figure has a radius of $0.5\ \mu\text{m}$ and a density of $1.05\ \text{g/cm}^3$. The viscosity of water at 298 K is $0.89\ \text{mPa s}$. Find the time $1/\gamma$, the thermal speed of the bead, and how far it travels before its velocity is forgotten.

**Solution.** The mass is $m = \tfrac43\pi a^3 \times 1050\ \text{kg/m}^3 = 5.5\times10^{-16}\ \text{kg}$, and Stokes' law gives the friction coefficient:

$$
m\gamma = 6\pi\eta a = 6\pi\,(0.89\times10^{-3})(0.5\times10^{-6}) = 8.4\times10^{-9}\ \text{kg/s}
$$

The memory time of the velocity is

$$
\frac{1}{\gamma} = \frac{m}{m\gamma} = \frac{5.5\times10^{-16}}{8.4\times10^{-9}} = 66\ \text{ns}
$$

The thermal speed follows from equipartition, $\tfrac12 m\langle v^2\rangle = \tfrac12 k_BT$:

$$
\sqrt{\frac{k_BT}{m}} = \sqrt{\frac{4.11\times10^{-21}}{5.5\times10^{-16}}} = 2.7\ \text{mm/s}
$$

In 66 ns at this speed the bead moves 0.18 nm, less than the diameter of a water molecule. The straight lines of Perrin's record have nothing to do with the true path: between two marks the bead has changed direction about $10^{9}$ times.
:::

### The fluctuation-dissipation theorem

The collisions with the water molecules last about a picosecond, and the bath forgets each one at once. On the time scale of the bead the random force at one moment is independent of the force at any other moment, so its correlation function is a delta function ([Appendix A3](../appendix_a/a3_delta_fourier.md)). That leaves one number to find, the strength of the noise. It is not a free parameter.

:::{important} **Fluctuation-dissipation theorem**

$$
\langle R(t) R(t') \rangle = 2 m \gamma k_B T \, \delta(t - t')
$$

- The delta function says that the random force has no memory. Such a force is called **white noise**.
- The strength $2m\gamma k_BT$ is fixed by the friction and the temperature. With any other strength the particle would settle at the wrong temperature.
- Friction takes energy out of the particle and the random force puts it back. The two balance when $\tfrac12 m\langle v^2\rangle = \tfrac12 k_BT$.
- Fluctuation (the noise) and dissipation (the friction) are two effects of the same collisions. Neither exists without the other.

:::

:::{tip} **Going further: the strength of the noise from equipartition**
:class: dropdown

Take a free particle, $U = 0$, and leave the strength of the noise open: $\langle R(t)R(t')\rangle = C\,\delta(t - t')$. The task is to find the $C$ for which the particle comes to equilibrium at the temperature $T$.

**Step 1: solve for the velocity.** The equation $\dot{v} + \gamma v = R(t)/m$ is linear, and the integrating factor $e^{\gamma t}$ gives

$$
v(t) = v(0)\, e^{-\gamma t} + \frac{1}{m} \int_0^t e^{-\gamma (t - s)} R(s) \, ds
$$

**Step 2: average the square.** The cross term vanishes because $\langle R(s) \rangle = 0$:

$$
\langle v^2(t) \rangle
= v^2(0)\, e^{-2\gamma t}
+ \frac{1}{m^2} \int_0^t \!\! \int_0^t e^{-\gamma (2t - s - s')} \langle R(s) R(s') \rangle \, ds \, ds'
$$

**Step 3: use the delta function.** It removes one of the two integrals:

$$
\begin{aligned}
\int_0^t \!\! \int_0^t e^{-\gamma (2t - s - s')}\, C\, \delta(s - s') \, ds \, ds'
&= C \int_0^t e^{-2\gamma (t - s)} \, ds \\
&= \frac{C}{2\gamma} \left( 1 - e^{-2\gamma t} \right)
\end{aligned}
$$

**Step 4: take the long-time limit.** The memory of the first velocity decays at the rate $2\gamma$:

$$
\langle v^2(t) \rangle = v^2(0)\, e^{-2\gamma t} + \frac{C}{2 m^2 \gamma} \left( 1 - e^{-2\gamma t} \right) \;\longrightarrow\; \frac{C}{2 m^2 \gamma}
$$

**Step 5: apply equipartition.** At equilibrium $\langle v^2 \rangle = k_B T/m$, so

$$
\frac{C}{2 m^2 \gamma} = \frac{k_B T}{m}
\quad \Longrightarrow \quad
C = 2 m \gamma k_B T
$$

- The answer does not depend on the first velocity. Every particle ends at the temperature of the bath.
- The thermostat step of Lecture 5.4 is step 4 for a finite time step: over $\Delta t$ the velocity keeps the fraction $e^{-\gamma\Delta t}$ and receives a Gaussian kick of variance $(k_BT/m)(1 - e^{-2\gamma\Delta t})$.
- The same argument run backward is Einstein's: the bath must supply the noise that keeps a particle with friction at $k_BT$.
:::

The figure tests the theorem. An ensemble of free particles starts at rest, and the Langevin equation is integrated with a noise of half the right strength, the right strength, and twice the right strength.

```{code-cell} python
:tags: [hide-input]
def free_langevin(n, n_steps, dt, rng, gamma=1.0, kT=1.0, m=1.0, strength=1.0, v0=None, every=1):
    """n free Langevin particles. The noise has `strength` times the strength
    2 m gamma kT of the fluctuation-dissipation theorem.
    Returns positions and velocities every `every` steps."""
    x = np.zeros(n)
    v = np.zeros(n) if v0 is None else v0.copy()
    kick = np.sqrt(strength * 2 * gamma * kT / m * dt)
    xs, vs = [x.copy()], [v.copy()]
    for i in range(n_steps):
        v = v - gamma * v * dt + kick * rng.standard_normal(n)
        x = x + v * dt
        if (i + 1) % every == 0:
            xs.append(x.copy()); vs.append(v.copy())
    return np.array(xs), np.array(vs)

rng = np.random.default_rng(1)
strengths = [0.5, 1.0, 2.0]
runs_fdt = [free_langevin(20000, 600, 0.01, rng, strength=s)[1] for s in strengths]
t_fdt = 0.01 * np.arange(601)
print("m<v^2>/kT at the end of the run, for noise of relative strength 0.5, 1, 2:")
print("  ", "   ".join(f"{(v[-1]**2).mean():.2f}" for v in runs_fdt))
```

```{code-cell} python
:tags: [hide-input]
# fig: lg_fdt
fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"wspace": 0.3})
for s, v, color in zip(strengths, runs_fdt, [ORANGE, TEAL, PURPLE]):
    ax.plot(t_fdt[::20], (v**2).mean(axis=1)[::20], "o", ms=4, color=color)
    ax.plot(t_fdt, s * (1 - np.exp(-2 * t_fdt)), color=color, lw=1.4)
    ax.text(6.0, s + 0.1, {0.5: "half", 1.0: "right strength", 2.0: "twice"}[s], color=color, ha="right")
ax.set_xlim(0, 6.2); ax.set_ylim(0, 2.4)
ax.set_xlabel(r"time $\gamma t$"); ax.set_ylabel(r"$m\langle v^2\rangle / k_BT$")

vg = np.linspace(-4.5, 4.5, 300)
edges = np.linspace(-4.5, 4.5, 61)
for s, v, color in zip(strengths, runs_fdt, [ORANGE, TEAL, PURPLE]):
    bx.hist(v[-1], edges, density=True, histtype="step", lw=1.4, color=color)
bx.plot(vg, np.exp(-vg**2 / 2) / np.sqrt(2 * np.pi), color=CARDINAL, lw=1.6, ls="--")
bx.text(-4.3, 0.6, "Maxwell-Boltzmann\nat $T$", color=CARDINAL)
bx.set_xlim(-4.5, 4.5); bx.set_ylim(0, 0.72)
bx.set_xlabel(r"velocity $v / \sqrt{k_BT/m}$"); bx.set_ylabel("probability density")
plt.show()
```

Fig. Free Langevin particles started at rest, with three strengths of the noise. Left: the mean squared velocity of 20 000 particles (points) and the result of the dropdown (lines). Right: the histograms of the velocities at the end of the run, and the Maxwell-Boltzmann distribution at the temperature of the bath (dashed).

- **Only the right strength ends at $k_BT$.** Half the strength gives half the temperature, and twice the strength gives twice.
- **The kinetic energy relaxes at the rate $2\gamma$**, twice the rate of the velocity itself.
- **The velocities are Gaussian in all three runs.** The friction and the noise decide the width, and only one width is the Maxwell-Boltzmann distribution.

### From ballistic to diffusive motion

How far does a free particle get? Over times shorter than $1/\gamma$ it keeps its velocity and moves in a straight line. Over longer times its velocity has been randomized many times, and its path is a random walk with steps of duration about $1/\gamma$. The Langevin equation gives the whole curve.

:::{important} **Mean squared displacement and the Einstein relation**

$$
\big\langle [x(t) - x(0)]^2 \big\rangle = \frac{2k_BT}{m\gamma^2}\left(\gamma t - 1 + e^{-\gamma t}\right), \qquad D = \frac{k_BT}{m\gamma}
$$

- **Short times**, $\gamma t \ll 1$: the displacement is $(k_BT/m)\,t^2$, the square of the thermal speed times the time. The motion is **ballistic**.
- **Long times**, $\gamma t \gg 1$: the displacement is $2Dt$. The motion is **diffusive**.
- $D = k_BT/m\gamma$ is the **Einstein relation**. It joins the spreading of a free particle to the friction that resists a force.
- With Stokes' law it becomes the **Stokes-Einstein relation**, $D = k_BT/6\pi\eta a$: large particles diffuse slowly.

:::

:::{tip} **Going further: the mean squared displacement of a Langevin particle**
:class: dropdown

**Step 1: the velocity correlation function.** Multiply the solution for $v(t)$ in the dropdown above by $v(0)$ and average over the noise and over the equilibrium distribution of $v(0)$. The noise term averages to zero, and $\langle v(0)^2\rangle = k_BT/m$:

$$
\langle v(0)\,v(t)\rangle = \frac{k_BT}{m}\,e^{-\gamma |t|}
$$

**Step 2: the displacement is the integral of the velocity**, $x(t) - x(0) = \int_0^t v(s)\,ds$. Its square is a double integral:

$$
\big\langle [x(t) - x(0)]^2 \big\rangle = \int_0^t \!\! \int_0^t \langle v(s)\,v(s')\rangle\, ds\, ds'
$$

**Step 3: at equilibrium the correlation depends only on the time difference.** The two halves $s' < s$ and $s' > s$ of the square contribute equally:

$$
\big\langle [x(t) - x(0)]^2 \big\rangle = \frac{2k_BT}{m} \int_0^t ds \int_0^s e^{-\gamma (s - s')}\, ds'
$$

**Step 4: do the two integrals.** The inner one gives $(1 - e^{-\gamma s})/\gamma$:

$$
\big\langle [x(t) - x(0)]^2 \big\rangle = \frac{2k_BT}{m\gamma} \int_0^t \left(1 - e^{-\gamma s}\right) ds = \frac{2k_BT}{m\gamma^2}\left(\gamma t - 1 + e^{-\gamma t}\right)
$$

- For $\gamma t \ll 1$, expand the exponential to second order: the bracket is $\tfrac12\gamma^2t^2$.
- For $\gamma t \gg 1$ the bracket is $\gamma t$, and the slope is $2k_BT/m\gamma = 2D$.
- Step 3 with $t \to \infty$ says that $D = \int_0^\infty \langle v(0)v(t)\rangle\,dt$. [Lecture 6.3](03_linear_response.md) shows that this holds for any liquid.
:::

```{code-cell} python
:tags: [hide-input]
rng = np.random.default_rng(2)
v0 = rng.standard_normal(5000)                         # velocities from the Maxwell-Boltzmann distribution
xs, vs = free_langevin(5000, 100_000, 0.002, rng, v0=v0, every=5)
t_msd = 0.01 * np.arange(len(xs))
msd = (xs**2).mean(axis=1)
D_fit = np.polyfit(t_msd[5000:], msd[5000:], 1)[0] / 2
print(f"D from the slope of the mean squared displacement: {D_fit:.2f}   (kT / m gamma = 1)")
```

```{code-cell} python
:tags: [hide-input]
# fig: lg_msd
fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"wspace": 0.3})
for k, color in zip(range(4), [TEAL, CARDINAL, ORANGE, PURPLE]):
    ax.plot(t_msd[:301], xs[:301, k], lw=1.6, color=color)
ax.axvline(1, color=GRAY, lw=1, ls="--")
ax.text(1.06, -2.75, r"$1/\gamma$", color=GRAY)
ax.set_xlim(0, 3); ax.set_ylim(-3, 3)
ax.set_xlabel(r"time $\gamma t$"); ax.set_ylabel("position $x$")

show = np.unique(np.round(np.geomspace(1, len(t_msd) - 1, 45)).astype(int))
tg = np.geomspace(0.01, 200, 200)
bx.loglog(tg, 2 * (tg - 1 + np.exp(-tg)), color=CARDINAL, lw=1.6)
bx.loglog(t_msd[show], msd[show], "o", ms=4, color=TEAL)
bx.loglog(tg[tg < 3], tg[tg < 3]**2, color=GRAY, lw=1.2, ls="--")
bx.loglog(tg[tg > 0.3], 2 * tg[tg > 0.3], color=GRAY, lw=1.2, ls="--")
bx.text(0.2, 1.5e-4, r"ballistic, $\propto t^2$", color=GRAY)
bx.text(4.5, 2.2, r"diffusive, $2Dt$", color=GRAY)
bx.set_xlim(0.01, 200); bx.set_ylim(5e-5, 1e3)
bx.set_xlabel(r"time $\gamma t$"); bx.set_ylabel("mean squared displacement")
plt.show()
```

Fig. Free Langevin particles in units where $m = \gamma = k_BT = 1$. Left: the positions of four particles at short times. Right: the mean squared displacement of 5000 particles (points) against the formula in the box (red line), with its two limits (dashed).

- **Below $1/\gamma$ the paths are smooth**, almost straight lines with the thermal velocity. Above it they wander.
- **The simulation follows the formula over four decades of time**, from the $t^2$ law to the linear one.
- **The crossover is at $\gamma t \approx 1$**, where the two dashed lines meet.

The widget runs the same experiment live. Change the friction and the temperature, and watch the crossover and the slope move.

```{anywidget} ../widgets/brownian_msd.mjs
{"gamma": 1.0, "kT": 1.0}
```

- **More friction moves the crossover to shorter times and lowers the diffusive line**: $D = k_BT/m\gamma$.
- **The ballistic part does not depend on the friction at all.** It is set by the thermal speed alone.
- **A higher temperature raises both parts**, each in proportion to $k_BT$.

:::{note} **Example: a second to cross its own diameter**

Find the diffusion coefficient of the bead of radius $0.5\ \mu\text{m}$ in water at 298 K, and the time it takes to diffuse a distance equal to its diameter.

**Solution.** With $m\gamma = 8.4\times10^{-9}\ \text{kg/s}$ from the example above, the Einstein relation gives

$$
D = \frac{k_BT}{m\gamma} = \frac{4.11\times10^{-21}}{8.4\times10^{-9}} = 4.9\times10^{-13}\ \text{m}^2/\text{s} = 0.49\ \mu\text{m}^2/\text{s}
$$

Along one direction $\langle x^2\rangle = 2Dt$, so a displacement of $1\ \mu\text{m}$ takes

$$
t = \frac{x^2}{2D} = \frac{(1\ \mu\text{m})^2}{2 \times 0.49\ \mu\text{m}^2/\text{s}} = 1.0\ \text{s}
$$

The ballistic stretch lasted 66 ns. Every observation of this bead, from microseconds upward, sees diffusion and nothing else.
:::

### The overdamped limit

In water the velocity is forgotten long before the particle has moved a distance over which the force changes. On time scales longer than $1/\gamma$ the inertial term $m\ddot{x}$ can be dropped, and the friction force balances the other two forces at every moment.

:::{important} **Overdamped Langevin equation**

$$
m\gamma\, \dot{x} = -\frac{dU}{dx} + R(t), \qquad \langle R(t) R(t') \rangle = 2 m \gamma k_B T \, \delta(t - t')
$$

- The velocity has two parts. The **drift** $-U'(x)/m\gamma$ is the force times the **mobility** $1/m\gamma$. The noise $R/m\gamma$ has the strength $2k_BT/m\gamma = 2D$.
- It is a first-order equation: the state of the particle is its position alone. Simulations based on it are called **Brownian dynamics**.
- It holds when the friction rate is large compared with the rate at which the force changes the velocity. For a trap of stiffness $\kappa$ the condition is $\gamma \gg \sqrt{\kappa/m}$.
- Over a short step $\Delta t$ the noise adds a Gaussian displacement of variance $2D\Delta t$. This gives the **Euler-Maruyama** integrator below.

:::

$$
x_{n+1} = x_n - \frac{U'(x_n)}{m\gamma}\, \Delta t + \sqrt{2 D \Delta t}\; g_n
$$

Here $g_n$ is a Gaussian random number of mean 0 and variance 1, drawn anew at every step.

```{code-cell} python
:tags: [hide-input]
def euler_maruyama(x, force, kT, dt, n_steps, rng, m_gamma=1.0):
    """Advance an ensemble of overdamped particles (the array x) by n_steps of size dt.
    force: a function of x that returns -dU/dx.   D = kT / m_gamma."""
    D = kT / m_gamma
    for _ in range(n_steps):
        x = x + force(x) / m_gamma * dt + np.sqrt(2 * D * dt) * rng.standard_normal(x.size)
    return x

def trap_langevin(x, v, n_steps, dt, gamma, rng, kappa=1.0, kT=1.0, m=1.0, every=1):
    """Langevin dynamics with inertia in the trap U = kappa x^2 / 2. Returns x every `every` steps."""
    c = np.exp(-gamma * dt)
    s = np.sqrt(kT / m * (1 - c * c))
    out = [x.copy()]
    for i in range(n_steps):
        v = v - 0.5 * dt * kappa * x / m               # half kick
        x = x + 0.5 * dt * v                           # half drift
        v = c * v + s * rng.standard_normal(x.size)    # friction and noise, solved exactly
        x = x + 0.5 * dt * v
        v = v - 0.5 * dt * kappa * x / m
        if (i + 1) % every == 0:
            out.append(x.copy())
    return np.array(out)

# release 4000 particles at x0 = 1 with thermal velocities, for three friction rates (m = kappa = 1)
rng = np.random.default_rng(4)
gammas, relax = [0.5, 2.0, 10.0], {}
for g in gammas:
    tau_g = g                                          # tau = m gamma / kappa
    xs_g = trap_langevin(np.ones(4000), 0.3 * rng.standard_normal(4000), 500, 0.01 * tau_g, g, rng, kT=0.09)
    relax[g] = xs_g.mean(axis=1)
```

```{code-cell} python
:tags: [hide-input]
# fig: lg_overdamped
fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"wspace": 0.3})
s_ax = np.linspace(0, 5, 501)                          # time in units of tau = m gamma / kappa
for g, color in zip(gammas, [ORANGE, PURPLE, TEAL]):
    ax.plot(s_ax[::25], relax[g][::25], "o", ms=4, color=color)
    ax.plot(s_ax, relax[g], lw=1.2, color=color)
ax.plot(s_ax, np.exp(-s_ax), color=CARDINAL, lw=1.6, ls="--")
ax.axhline(0, color=GRAY, lw=0.8)
ax.text(3.2, 0.72, r"$\gamma = 0.5\,\omega_0$", color=ORANGE)
ax.text(1.75, 0.36, r"$2\,\omega_0$", color=PURPLE)
ax.text(0.2, 0.08, r"$10\,\omega_0$", color=TEAL)
ax.text(2.6, 0.12, r"overdamped, $e^{-t/\tau}$", color=CARDINAL)
ax.set_xlim(0, 5); ax.set_ylim(-0.45, 1.05)
ax.set_xlabel(r"time $t/\tau$"); ax.set_ylabel(r"mean position $\langle x\rangle / x_0$")

rng = np.random.default_rng(5)
for g, color, off in zip([0.5, 10.0], [ORANGE, TEAL], [2.5, -2.5]):
    one = trap_langevin(np.zeros(1), rng.standard_normal(1), 6000, 0.01, g, rng)[:, 0]
    bx.plot(0.01 * np.arange(len(one)), one + off, lw=1.0, color=color)
bx.text(59, 4.9, r"$\gamma = 0.5\,\omega_0$", color=ORANGE, ha="right")
bx.text(59, -0.3, r"$\gamma = 10\,\omega_0$", color=TEAL, ha="right")
bx.set_xlim(0, 60); bx.set_ylim(-5.5, 6); bx.set_yticks([])
bx.set_xlabel(r"time $\omega_0 t$"); bx.set_ylabel("position $x$")
plt.show()
```

Fig. A particle in a harmonic trap with the natural frequency $\omega_0 = \sqrt{\kappa/m}$, simulated with inertia. Left: the mean position of 4000 particles released away from the center, for three friction rates, against the overdamped prediction (dashed). The time is in units of $\tau = m\gamma/\kappa$. Right: one particle at equilibrium, at low and at high friction.

- **At low friction the particle oscillates.** The overdamped equation, which has no oscillations, fails completely.
- **At $\gamma = 10\,\omega_0$ the mean position follows $e^{-t/\tau}$**, and the trajectory looks like a random walk that is pulled back.
- **A bead or a protein in water is far on the overdamped side**, as the next example shows. A bond vibration in a molecule is not.

### An ensemble in a trap

A single trajectory is one realization of a random process. The object of the theory is the ensemble. Release 10 000 overdamped particles from the same position $x_0 = 2$ in a harmonic trap $U = \tfrac12\kappa x^2$ and follow all of them. The units are reduced: $m\gamma = 1$ and $\kappa = 1$, with $k_BT = 0.5$.

```{code-cell} python
:tags: [hide-input]
kappa, kT, x0 = 1.0, 0.5, 2.0                          # trap stiffness, temperature, release point
dt, n_steps, N = 0.01, 500, 10000
tau = 1.0 / kappa                                      # relaxation time m gamma / kappa
rng = np.random.default_rng(1)

x = np.full(N, x0)
traj = [x]
for n in range(n_steps):
    x = euler_maruyama(x, lambda x: -kappa * x, kT, dt, 1, rng)
    traj.append(x)
traj = np.array(traj)                                  # traj[n, i]: particle i after n steps
t_ou = dt * np.arange(n_steps + 1)
print(f"at t = 5 tau:  mean {traj[-1].mean():+.3f},  variance {traj[-1].var():.3f}   (kT / kappa = {kT / kappa})")
```

```{code-cell} python
:tags: [hide-input]
# fig: lg_ensemble
def gauss_density(u, mean, var):
    return np.exp(-(u - mean)**2 / (2 * var)) / np.sqrt(2 * np.pi * var)

fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"wspace": 0.3, "width_ratios": [1.2, 1]})
ax.plot(t_ou, traj[:, :40], color=TEAL, lw=0.5, alpha=0.45)
ax.plot(t_ou, traj[:, 40], color=CARDINAL, lw=1.4)
ax.axhline(0, color=GRAY, lw=1, ls="--")
ax.text(4.9, 2.55, "one trajectory", color=CARDINAL, ha="right")
ax.set_xlim(0, 5); ax.set_ylim(-2.2, 3)
ax.set_xlabel(r"time $t/\tau$"); ax.set_ylabel("position $x$")

xg = np.linspace(-2.5, 3, 400)
edges = np.linspace(-2.5, 3, 111)
for t_show, color in zip([0.05, 0.5, 1.5, 5.0], [GRAY, CARDINAL, ORANGE, TEAL]):
    mean, var = x0 * np.exp(-t_show / tau), kT / kappa * (1 - np.exp(-2 * t_show / tau))
    bx.hist(traj[int(round(t_show / dt))], edges, density=True, histtype="stepfilled", alpha=0.35, color=color)
    bx.plot(xg, gauss_density(xg, mean, var), color=color, lw=1.4)
    bx.text(mean, gauss_density(mean, mean, var) + 0.07, f"{t_show:g}", color=color, ha="center")
bx.set_xlim(-2.5, 3); bx.set_ylim(0, 2.25)
bx.set_xlabel("position $x$"); bx.set_ylabel("$p(x, t)$")
plt.show()
```

Fig. Overdamped particles released at $x_0 = 2$ in a harmonic trap. Left: 40 of the 10 000 trajectories, one of them in red. Right: the histogram of the ensemble at the times $t/\tau = 0.05$, 0.5, 1.5 and 5 (labels), with the exact Gaussians of the next section (lines).

- **No two trajectories agree**, and another seed changes every one of them.
- **The histogram does not share that randomness.** It slides to the bottom of the trap and broadens in a smooth, reproducible way.
- **With more particles it becomes smoother still.** In the limit it is a deterministic function, the probability density $p(x, t)$.

So the same physics has two descriptions: a stochastic equation for one trajectory $x(t)$, and a deterministic equation for the density $p(x, t)$. The second is the Fokker-Planck equation of [Lecture 6.2](02_fokker_planck.md). For the harmonic trap the density can be found without it.

### The Ornstein-Uhlenbeck process

In the trap the overdamped Langevin equation is linear:

$$
\dot{x} = -\frac{x}{\tau} + \frac{R(t)}{m\gamma}, \qquad \tau = \frac{m\gamma}{\kappa}
$$

It defines the **Ornstein-Uhlenbeck process**. The only time scale is the relaxation time $\tau$, friction over stiffness. Because the equation is linear and the noise is Gaussian, $x(t)$ is a sum of Gaussian random numbers and is itself Gaussian at every time. A Gaussian is fixed by its mean and its variance.

:::{important} **Ornstein-Uhlenbeck process**

$$
\langle x(t) \rangle = x_0\, e^{-t/\tau}, \qquad \sigma^2(t) = \frac{k_B T}{\kappa} \left( 1 - e^{-2t/\tau} \right)
$$

- $x_0$: the position at $t = 0$. $p(x, t)$ is the Gaussian with this mean and this variance.
- The **mean** obeys the equation without noise, $\dot{x} = -x/\tau$. On average the noise does nothing.
- The **variance** starts as free diffusion, $\sigma^2 \approx 2Dt$ for $t \ll \tau$, and saturates at the equipartition value $k_BT/\kappa$.
- As $t \to \infty$ the memory of $x_0$ is lost, and $p$ becomes the Boltzmann distribution of the trap.

:::

:::{tip} **Going further: the mean and the variance in the trap**
:class: dropdown

**Step 1: solve the linear equation** with the integrating factor $e^{t/\tau}$, as for the velocity of the free particle:

$$
x(t) = x_0\, e^{-t/\tau} + \frac{1}{m\gamma} \int_0^t e^{-(t - s)/\tau}\, R(s)\, ds
$$

**Step 2: the mean.** The noise averages to zero, and the first term remains:

$$
\langle x(t) \rangle = x_0\, e^{-t/\tau}
$$

**Step 3: the variance** is the mean square of the noise term. The delta function in $\langle R(s)R(s')\rangle = 2m\gamma k_BT\,\delta(s - s')$ removes one integral:

$$
\sigma^2(t) = \frac{2 m\gamma k_BT}{(m\gamma)^2} \int_0^t e^{-2(t - s)/\tau}\, ds = \frac{k_BT\,\tau}{m\gamma} \left( 1 - e^{-2t/\tau} \right)
$$

**Step 4: insert $\tau = m\gamma/\kappa$.** The friction cancels from the long-time limit:

$$
\sigma^2(t) = \frac{k_BT}{\kappa} \left( 1 - e^{-2t/\tau} \right) \;\longrightarrow\; \frac{k_BT}{\kappa}
$$

- The limit is the equipartition theorem for the potential energy, $\tfrac12\kappa\langle x^2\rangle = \tfrac12 k_BT$. The friction decides how fast it is reached and not where it ends.
- The calculation is the one for $\langle v^2\rangle$ of the free particle, with $\gamma$ replaced by $1/\tau$ and $m$ by $m\gamma$. The velocity of a free Langevin particle is an Ornstein-Uhlenbeck process too.
- The same steps give the correlation function at equilibrium, $\langle x(0)x(t)\rangle = (k_BT/\kappa)\,e^{-t/\tau}$ (Problem 4).
:::

```{code-cell} python
:tags: [hide-input]
# fig: lg_ou
fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"wspace": 0.3})
every = 20
ax.plot(t_ou, x0 * np.exp(-t_ou / tau), color=CARDINAL, lw=1.6)
ax.plot(t_ou[::every], traj.mean(axis=1)[::every], "o", ms=4, color=TEAL)
ax.text(1.2, 1.1, r"$x_0\,e^{-t/\tau}$", color=CARDINAL)
ax.set_xlim(0, 5); ax.set_ylim(0, 2.1)
ax.set_xlabel(r"time $t/\tau$"); ax.set_ylabel(r"mean $\langle x\rangle$")

bx.plot(t_ou, kT / kappa * (1 - np.exp(-2 * t_ou / tau)), color=CARDINAL, lw=1.6)
bx.plot(t_ou[::every], traj.var(axis=1)[::every], "o", ms=4, color=TEAL)
bx.plot(t_ou[:31], 2 * kT * t_ou[:31], color=GRAY, lw=1.2, ls="--")
bx.axhline(kT / kappa, color=GRAY, lw=1, ls=":")
bx.text(0.36, 0.2, "free diffusion, $2Dt$", color=GRAY)
bx.text(4.9, 0.455, r"$k_BT/\kappa$", color=GRAY, ha="right")
bx.set_xlim(0, 5); bx.set_ylim(0, 0.56)
bx.set_xlabel(r"time $t/\tau$"); bx.set_ylabel(r"variance $\sigma^2$")
plt.show()
```

Fig. The ensemble of the previous figure against the exact result. Left: the mean position. Right: the variance, with the law of free diffusion (dashed) and the equipartition value (dotted). Points: 10 000 simulated particles. Lines: the formulas in the box.

- **The mean decays with the time constant $\tau$.**
- **The variance relaxes twice as fast**, at the rate $2/\tau$. By $t = 2\tau$ it is within 2% of its final value.
- **At first the particles do not feel the trap**, and the variance grows as for a free particle.

:::{note} **Example: a bead in an optical trap**

The bead of radius $0.5\ \mu\text{m}$ is held in water at 298 K by an optical trap of stiffness $\kappa = 0.05\ \text{pN/nm}$. How far does it wander, how fast does it forget where it was, and is the overdamped equation justified?

**Solution.** The width of the distribution follows from equipartition, with $\kappa = 5\times10^{-5}\ \text{N/m}$:

$$
\sqrt{\langle x^2 \rangle} = \sqrt{\frac{k_B T}{\kappa}} = \sqrt{\frac{4.11\times10^{-21}}{5\times10^{-5}}} = 9.1\ \text{nm}
$$

The relaxation time is friction over stiffness:

$$
\tau = \frac{m\gamma}{\kappa} = \frac{8.4\times10^{-9}}{5\times10^{-5}} = 1.7 \times 10^{-4}\ \text{s} = 0.17\ \text{ms}
$$

The natural frequency of the trap is $\omega_0 = \sqrt{\kappa/m} = 3.0\times10^{5}\ \text{s}^{-1}$, and the friction rate is $\gamma = 1/(66\ \text{ns}) = 1.5\times10^{7}\ \text{s}^{-1}$:

$$
\frac{\gamma}{\omega_0} = 50
$$

The bead explores a region about 9 nm wide and loses the memory of its position in a fraction of a millisecond. The friction rate is 50 times the natural frequency, so the motion is far on the overdamped side. Measuring $\langle x^2\rangle$ and using $\kappa = k_BT/\langle x^2\rangle$ is a standard way to calibrate a trap.
:::

### Summary

```{list-table}
:header-rows: 1
:widths: 22 38 40

* - Idea
  - Key equation
  - What it says
* - Chapman-Kolmogorov
  - $p_{31} = \int p_{32}\,p_{21}\,dx_2$
  - A process without memory gets anywhere through an intermediate point.
* - Diffusion equation
  - $\partial_t p = D\,\partial_x^2 p$
  - The density of random walkers spreads at a rate set by its curvature.
* - Langevin equation
  - $m\ddot{x} = -U' - m\gamma\dot{x} + R(t)$
  - Newton's equation with friction and a random force from the bath.
* - Fluctuation-dissipation
  - $\langle R(t)R(t')\rangle = 2m\gamma k_BT\,\delta(t - t')$
  - Friction and temperature fix the strength of the noise.
* - Einstein relation
  - $D = k_BT/m\gamma$
  - Ballistic motion for $t < 1/\gamma$, then diffusion.
* - Ornstein-Uhlenbeck
  - $\sigma^2 = \frac{k_BT}{\kappa}\big(1 - e^{-2t/\tau}\big)$
  - In a trap the mean decays in $\tau = m\gamma/\kappa$ and the variance reaches equipartition.
```

Further reading: R. Zwanzig, *Nonequilibrium Statistical Mechanics*, chapter 1; N. G. van Kampen, *Stochastic Processes in Physics and Chemistry*, chapters 8 and 9; U. Schwarz, *Theoretical Statistical Physics*, section 9.2; D. T. Gillespie, Am. J. Phys. **64**, 225 (1996); J. Perrin, *Atoms* (1913).

The trap could be solved because its force is linear. For any other potential we need the equation that the density $p(x, t)$ itself obeys. [Lecture 6.2](02_fokker_planck.md) derives it, the Fokker-Planck equation, and shows why its stationary solution is the Boltzmann distribution.

### Problems

Problems 1 to 5 come with worked solutions. Problems 6 to 8 are for class and homework, without solutions.

#### Problem 1: Counting molecules with a microscope

A student repeats Perrin's experiment with spheres of radius $0.50\ \mu\text{m}$ in water at 298 K, where the viscosity is $0.89\ \text{mPa s}$. The root mean squared displacement along $x$ in 30 s is $5.4\ \mu\text{m}$. The gas constant $R = 8.314\ \text{J/(mol K)}$ is known from experiments on gases. Find the diffusion coefficient and Avogadro's number.

:::{admonition} **Solution**
:class: dropdown solution

The mean squared displacement along one direction is $2Dt$:

$$
D = \frac{\langle \Delta x^2\rangle}{2t} = \frac{(5.4\ \mu\text{m})^2}{2 \times 30\ \text{s}} = 0.486\ \mu\text{m}^2/\text{s}
$$

The Stokes-Einstein relation contains $k_B = R/N_A$. Solving it for Avogadro's number,

$$
N_A = \frac{RT}{6\pi\eta a\,D} = \frac{8.314 \times 298}{(8.39\times10^{-9})(4.86\times10^{-13})} = 6.1\times10^{23}\ \text{mol}^{-1}
$$

Everything on the right can be measured with a microscope, a stopwatch and a viscometer. The motion of one visible grain counts the invisible molecules, because the grain shares their thermal energy $k_BT = RT/N_A$. Perrin's own values, obtained in several independent ways, were near $7\times10^{23}$.
:::

#### Problem 2: A protein in water

Lysozyme has a molar mass of 14.3 kg/mol and behaves in water like a sphere of radius 1.9 nm. At 298 K find (a) the friction coefficient and the memory time of the velocity, (b) the thermal speed and the distance covered in one memory time, (c) the diffusion coefficient and the time to diffuse a distance equal to its diameter.

:::{admonition} **Solution**
:class: dropdown solution

(a) The mass of one molecule is $m = 14.3/N_A = 2.4\times10^{-23}\ \text{kg}$. Stokes' law gives

$$
\begin{aligned}
m\gamma &= 6\pi\,(0.89\times10^{-3})(1.9\times10^{-9}) = 3.2\times10^{-11}\ \text{kg/s} \\
\frac{1}{\gamma} &= \frac{2.4\times10^{-23}}{3.2\times10^{-11}} = 0.75\ \text{ps}
\end{aligned}
$$

(b) The thermal speed is $\sqrt{k_BT/m} = \sqrt{4.11\times10^{-21}/2.4\times10^{-23}} = 13\ \text{m/s}$. In 0.75 ps the protein covers

$$
13\ \text{m/s} \times 0.75\times10^{-12}\ \text{s} = 1.0\times10^{-11}\ \text{m} = 0.1\ \text{Å}
$$

(c) The Einstein relation gives

$$
D = \frac{4.11\times10^{-21}}{3.2\times10^{-11}} = 1.3\times10^{-10}\ \text{m}^2/\text{s}
$$

close to the measured value of about $1.1\times10^{-10}\ \text{m}^2/\text{s}$. A displacement of one diameter, 3.8 nm, takes $t = x^2/2D = 56\ \text{ns}$.

The protein forgets its velocity in less than a picosecond, after moving a tenth of an ångström. On every time scale of biochemical interest its motion is overdamped. Inertia matters only for motions inside the molecule, such as bond vibrations, whose periods are shorter than a picosecond.
:::

#### Problem 3: How wrong is the simplest integrator?

For the harmonic trap one Euler-Maruyama step is $x_{n+1} = (1 - a)\,x_n + \sqrt{2D\Delta t}\;g_n$ with $a = \Delta t/\tau$. (a) Find the stationary variance of this recursion and compare it with $k_BT/\kappa$. (b) For which $a$ is the recursion unstable? (c) How small must the step be for the variance to be right within 1%?

:::{admonition} **Solution**
:class: dropdown solution

(a) The new position is a sum of two independent terms, so the variances add. In the stationary state the variance $s^2$ no longer changes:

$$
s^2 = (1 - a)^2 s^2 + 2D\Delta t \quad\Longrightarrow\quad s^2 = \frac{2D\Delta t}{a\,(2 - a)}
$$

With $\Delta t = a\tau$ and $D\tau = k_BT/\kappa$,

$$
s^2 = \frac{k_BT}{\kappa}\,\frac{1}{1 - a/2}
$$

The integrator samples a distribution that is too wide, as if the temperature were higher by the factor $1/(1 - a/2)$.

(b) The mean obeys $\langle x_{n+1}\rangle = (1 - a)\langle x_n\rangle$. It grows without bound when $|1 - a| > 1$, that is, for $a > 2$. Between $a = 1$ and $a = 2$ it decays with alternating sign.

(c) $1/(1 - a/2) < 1.01$ requires $a < 0.02$: fifty steps per relaxation time. The error is of first order in the step, which is poor. The integrators of Lecture 5.4 solve the friction and noise step exactly and do much better.
:::

#### Problem 4: Tracking a trapped bead

A bead is at equilibrium in a harmonic trap. (a) Show that $\langle x(0)\,x(t)\rangle = (k_BT/\kappa)\,e^{-t/\tau}$. (b) Find the mean squared displacement $\langle[x(t) - x(0)]^2\rangle$ and its limits at short and at long times. (c) The bead of the optical-trap example is tracked with a camera at 30 frames per second. What does the camera measure?

:::{admonition} **Solution**
:class: dropdown solution

(a) Multiply the solution of the linear equation, $x(t) = x(0)\,e^{-t/\tau} + (\text{noise after } t = 0)$, by $x(0)$ and average. The noise after $t = 0$ is independent of $x(0)$, and at equilibrium $\langle x(0)^2\rangle = k_BT/\kappa$:

$$
\langle x(0)\,x(t)\rangle = \langle x(0)^2\rangle\, e^{-t/\tau} = \frac{k_BT}{\kappa}\,e^{-t/\tau}
$$

(b) Expand the square and use $\langle x(t)^2\rangle = \langle x(0)^2\rangle$ at equilibrium:

$$
\big\langle[x(t) - x(0)]^2\big\rangle = 2\langle x^2\rangle - 2\langle x(0)\,x(t)\rangle = \frac{2k_BT}{\kappa}\left(1 - e^{-t/\tau}\right)
$$

For $t \ll \tau$ this is $2k_BT\,t/\kappa\tau = 2Dt$: free diffusion, since $k_BT/\kappa\tau = k_BT/m\gamma$. For $t \gg \tau$ it reaches the plateau $2k_BT/\kappa$.

(c) The time between frames is 33 ms, about 200 times the relaxation time of 0.17 ms. Successive frames are independent samples of the Boltzmann distribution, and the measured displacement is the plateau:

$$
\sqrt{2k_BT/\kappa} = \sqrt{2}\times 9.1\ \text{nm} = 12.8\ \text{nm}
$$

The camera gives the stiffness of the trap and says nothing about the friction. Measuring $\tau$, and from it $D$, needs a detector faster than about 10 kHz.
:::

#### Problem 5: Fluctuation and dissipation as an energy balance

(a) For a free Langevin particle show that $\langle R(t)\,v(t)\rangle = \gamma k_BT$. (b) Use it to find the equation of motion of the mean kinetic energy $\langle K\rangle = \tfrac12 m\langle v^2\rangle$. (c) How much power does the water exchange with the bead of this lecture at equilibrium?

:::{admonition} **Solution**
:class: dropdown solution

(a) Insert the solution $v(t) = v(0)e^{-\gamma t} + \tfrac1m\int_0^t e^{-\gamma(t - s)}R(s)\,ds$. The first term is independent of $R(t)$. In the second, the delta function sits at the upper end of the integral and contributes half its weight:

$$
\begin{aligned}
\langle R(t)\,v(t)\rangle &= \frac{1}{m}\int_0^t e^{-\gamma(t - s)}\,2m\gamma k_BT\,\delta(t - s)\,ds \\
&= \frac{1}{m}\cdot\frac{2m\gamma k_BT}{2} = \gamma k_BT
\end{aligned}
$$

(b) Multiply the Langevin equation $m\dot{v} = -m\gamma v + R$ by $v$ and average:

$$
\frac{d\langle K\rangle}{dt} = -m\gamma\langle v^2\rangle + \langle Rv\rangle = -2\gamma\left(\langle K\rangle - \tfrac12 k_BT\right)
$$

Friction removes energy at the rate $2\gamma\langle K\rangle$, and the random force supplies it at the constant rate $\gamma k_BT$. The two balance at $\langle K\rangle = \tfrac12 k_BT$, and a deviation decays at the rate $2\gamma$, as in the left panel of the figure on the fluctuation-dissipation theorem.

(c) With $\gamma = 1.5\times10^{7}\ \text{s}^{-1}$,

$$
\gamma k_BT = (1.5\times10^{7})(4.11\times10^{-21}) = 6\times10^{-14}\ \text{W}
$$

flows from the water into the bead through the random force, and the same power flows back through friction. At equilibrium the two cancel on average, at every moment.
:::

#### Problem 6: Mobility and conductivity

(a) Add a constant force $f$ to the Langevin equation of a free particle and show that the mean velocity settles at $f/m\gamma$. The ratio of velocity to force is the mobility. Express it through $D$. (b) The diffusion coefficient of $\text{Na}^+$ in water at 298 K is $1.33\times10^{-9}\ \text{m}^2/\text{s}$. Find the drift speed of the ion in a field of 100 V/m, and compare it with its thermal speed. (c) Find the molar conductivity of the ion, the charge that one mole carries per unit field, and compare with the measured value of $50\ \text{S cm}^2/\text{mol}$. (d) Why does the Stokes radius obtained from $D$ come out larger than the radius of the bare ion?

#### Problem 7: The crossover, live

Use the widget of this page. (a) At $k_BT = 1$, read the time of the crossover from ballistic to diffusive motion for $\gamma = 0.5$, 2 and 8, and compare with $1/\gamma$. (b) Read the diffusion coefficient from the diffusive line for the same three friction rates, and test the Einstein relation. (c) Double the temperature at fixed friction. By what factor does each part of the curve move, and why is the factor the same? (d) Sketch the curve you expect for a particle in a trap, using Problem 4.

#### Problem 8: Project, calibrate an optical trap

Simulate the bead of the optical-trap example in SI units with the Euler-Maruyama integrator.

(a) Choose the time step from Problem 3, and check that the variance of the position agrees with $k_BT/\kappa$ within the statistical error. Estimate that error from independent blocks of the run (Lecture 5.5).

(b) Calibrate the trap in two ways from the simulated record: from the variance, and from a fit of $e^{-t/\tau}$ to the correlation function $\langle x(0)x(t)\rangle$. The second way needs the friction coefficient. Which of the two would you trust in a laboratory where the radius of the bead is known only to 10%?

(c) Sample the record at 30 frames per second and repeat part (b). What is lost?

(d) Repeat part (a) with the steps $\Delta t/\tau = 0.5$, 1 and 1.5, and compare the variance with the result of Problem 3.
