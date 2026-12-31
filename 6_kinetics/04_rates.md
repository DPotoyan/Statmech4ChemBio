---
kernelspec:
  name: python3
  display_name: Python 3
---

# Reaction Rates: Transition State Theory and Kramers

[Slides for this lecture](https://dpotoyan.github.io/Statmech4ChemBio/slides/6_kinetics/04_rates.html)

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

- A **rate constant** exists when barrier crossings are rare compared with the motion inside a well. Waiting times are then exponential, populations relax at the rate $k_f + k_b$, and $k_f/k_b = K$.
- **Transition state theory**: the rate is the equilibrium flux through a dividing surface, $k_{\rm TST} = (\omega_0/2\pi)\,e^{-\beta\Delta U}$ in one dimension and $(k_BT/h)\,e^{-\Delta G^\ddagger/k_BT}$ in general.
- Transition state theory is an **upper bound**. Trajectories recross the surface, and $k = \kappa\,k_{\rm TST}$ with a **transmission coefficient** $\kappa \le 1$ that depends on the dynamics.
- **Kramers theory** gives $\kappa$ for a Brownian particle. The rate grows with the friction when the friction is weak, falls as $1/\gamma$ when it is strong, and has a maximum in between.
- The Arrhenius factor $e^{-\Delta U/k_BT}$ is a **large deviation**. The most probable way up a barrier is the way down, run backward.
- One barrier crossing costs $e^{\beta\Delta U}$ vibrations, which puts most of chemistry out of reach of direct simulation.

:::

### Equilibrium says where, not how fast

Every result of modules 3 to 5 answers the question of where a system is. The Boltzmann distribution gives the populations of reactant and product, and their ratio is the equilibrium constant $K = e^{-\beta\Delta F}$. It does not say how long the system takes to get there. At room temperature and pressure diamond is less stable than graphite, and it stays diamond.

The simplest model with a reactant and a product is a particle of mass $m$ in a symmetric double well,

$$
U(x) = \Delta U \left( \frac{x^2}{a^2} - 1 \right)^2
$$

with minima A and B at $x = \mp a$ and a barrier of height $\Delta U$ at $x = 0$. The particle obeys the Langevin equation of [Lecture 6.1](01_langevin.md), $m\ddot{x} = -U'(x) - m\gamma\dot{x} + R(t)$, with the friction rate $\gamma$. We use units with $m = a = \Delta U = 1$, so that $k_BT$ is measured in units of the barrier. The figure shows a trajectory at $k_BT = 0.25$, where the barrier is $4\,k_BT$, and $\gamma = 3$.

```{code-cell} python
:tags: [hide-input]
from numba import njit
from scipy import integrate, constants

w0, wb = np.sqrt(8.0), 2.0               # well and barrier frequencies for m = a = Delta U = 1

def U(x):
    return (x**2 - 1)**2

@njit
def langevin_hops(kBT, gamma, dt, n_steps, seed, stride=1000, E_c=0.5):
    """Langevin dynamics in the double well (BAOAB). Returns x every `stride` steps and the hop times."""
    np.random.seed(seed)
    c1 = np.exp(-gamma * dt)                      # fraction of the velocity that survives a step
    c2 = np.sqrt(kBT * (1.0 - c1 * c1))           # size of the thermal kick (m = 1)
    x, v, well = -1.0, 0.0, -1
    F = -4.0 * x * (x * x - 1.0)
    xs = np.empty(n_steps // stride)
    hops = np.empty(n_steps // 20 + 1)
    n_hops = 0
    for n in range(n_steps):
        v += 0.5 * dt * F                         # B: half kick
        x += 0.5 * dt * v                         # A: half drift
        v = c1 * v + c2 * np.random.normal()      # O: friction and noise
        x += 0.5 * dt * v                         # A: half drift
        F = -4.0 * x * (x * x - 1.0)
        v += 0.5 * dt * F                         # B: half kick
        # a hop: on the other side, with too little energy to come straight back
        if x * well < 0.0 and 0.5 * v * v + (x * x - 1.0)**2 < E_c:
            well = -well
            hops[n_hops] = (n + 1) * dt
            n_hops += 1
        if n % stride == 0:
            xs[n // stride] = x
    return xs, hops[:n_hops]

kBT, gamma, dt = 0.25, 3.0, 0.02
xs_short, hops_short = langevin_hops(kBT, gamma, dt, 250_000, seed=7, stride=2)      # for the picture
xs_long, hops_long = langevin_hops(kBT, gamma, dt, 40_000_000, seed=1)               # for the statistics

t_total = 40_000_000 * dt
k_sim = len(hops_long) / t_total
waits = np.diff(hops_long)
print(f"{len(hops_long)} hops in {t_total:.0f} time units")
print(f"rate constant k = hops / time = {k_sim:.5f}")
print(f"one hop per {1 / k_sim:.0f} time units")
print(f"period of vibration in a well, 2 pi / omega_0 = {2 * np.pi / w0:.2f}")
print(f"memory of the velocity, 1 / gamma = {1 / gamma:.2f}")
```

```{code-cell} python
:tags: [hide-input]
# fig: rt_trajectory
t_short = np.arange(len(xs_short)) * 2 * dt
fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.5, 3.6), gridspec_kw={"width_ratios": [2.1, 1], "wspace": 0.22})

ax.plot(t_short, xs_short, lw=0.35, color=TEAL)
state = np.full(len(t_short), -1.0)
for i, th in enumerate(hops_short):
    state[t_short >= th] = (-1.0)**i
ax.plot(t_short, state, color=CARDINAL, lw=1.6)
ax.text(t_short[-1] * 0.99, 2.1, "assigned well", color=CARDINAL, ha="right")
ax.set_xlim(0, t_short[-1]); ax.set_ylim(-1.9, 2.4)
ax.set_xlabel("time $t$"); ax.set_ylabel("position $x(t)$")

th = hops_short[0]
win = (t_short > th - 16) & (t_short < th + 6)
bx.axhspan(-0.54, 0.54, color="#e9ecef", lw=0)
bx.plot(t_short[win], xs_short[win], lw=1.0, color=TEAL)
bx.axhline(0, color=GRAY, lw=0.6, ls="--")
bx.axvline(th, color=CARDINAL, lw=1.4)
bx.text(th - 15.5, 0.3, "dead zone", color=GRAY, va="center")
bx.text(th - 0.5, 2.1, "hop recorded", color=CARDINAL, ha="right")
bx.set_xlim(th - 16, th + 6); bx.set_ylim(-1.9, 2.4)
bx.set_xlabel("time $t$")
plt.show()
```

Fig. A Langevin particle in a double well with a barrier of $4\,k_BT$. Left: 5000 time units of the trajectory, with the well it is assigned to. Right: the first hop, enlarged.

- **The trajectory has two time scales.** Inside a well the particle vibrates with a period of about 2 time units and forgets its velocity even faster. A hop happens about once in 270 time units.
- **A hop is brief.** Once it starts it is over in a few time units. Nearly all of the time is spent waiting.
- **Not every visit to the top is a hop.** In the enlarged panel the particle reaches the barrier region several times and falls back. A hop is recorded only when the particle is on the other side with an energy below half the barrier, which confines it to $|x| > 0.54\,a$.

Three questions follow.

- When can this motion be described by a rate constant, and how is the constant measured?
- How much of a rate is fixed by equilibrium statistical mechanics?
- What does the dynamics add, and how does the rate depend on the friction?

### Rate constants

A chemist describes the two-state system with populations, $p_A(t)$ and $p_B(t) = 1 - p_A(t)$, and a rate law.

:::{important} **Two-state kinetics**

$$
\begin{aligned}
\frac{dp_A}{dt} &= -k_f\,p_A + k_b\,p_B, \qquad \frac{k_f}{k_b} = K \\
p_A(t) - p_A^{\rm eq} &= \big[p_A(0) - p_A^{\rm eq}\big]\,e^{-(k_f + k_b)t}
\end{aligned}
$$

- $k_f$, $k_b$: the forward (A to B) and backward **rate constants**, probabilities per unit time.
- **A relaxation experiment measures the sum** $k_f + k_b$. It is the slowest relaxation rate $\lambda_1$ of [Lecture 6.2](02_fokker_planck.md).
- **The ratio is fixed by thermodynamics.** At equilibrium the two fluxes balance, $k_f\,p_A^{\rm eq} = k_b\,p_B^{\rm eq}$, so $k_f/k_b = K = e^{-\beta\Delta F}$. This is detailed balance.
- A theory of rates therefore has to deliver one number that equilibrium statistical mechanics does not.

:::

The rate law assumes that a molecule in state A leaves with the same probability $k_f\,dt$ in every interval $dt$, whatever its history. That is true when the particle has time, between two hops, to forget how it arrived. Every escape then starts from the same local equilibrium. This **separation of time scales**, fast motion in a well and rare hops between wells, is the condition for a rate constant to exist.

A process with a constant probability per unit time has **exponentially distributed waiting times**,

$$
P(t) = k\,e^{-kt}, \qquad \langle t\rangle = \frac{1}{k}, \qquad \sigma_t = \frac{1}{k}
$$

In a symmetric double well the particle is always in one of the wells and leaves it at the rate $k = k_f = k_b$. The number of hops of one long trajectory, divided by its length, is then the rate constant. The same $k$ must govern an ensemble: of many particles started in the left well, the fraction still on the left is $p_A(t) = \tfrac12\big(1 + e^{-2kt}\big)$.

```{code-cell} python
:tags: [hide-input]
n_walkers, n_steps, stride = 3000, 22_500, 250
left = np.zeros(n_steps // stride)
for i in range(n_walkers):                                    # every walker starts at x = -a
    xs, _ = langevin_hops(kBT, gamma, dt, n_steps, seed=100 + i, stride=stride)
    left += xs < 0
p_left = left / n_walkers
t_relax = np.arange(len(p_left)) * stride * dt
print(f"waiting times: mean {waits.mean():.0f}, standard deviation {waits.std():.0f}")
print(f"1 / k from the hop count: {1 / k_sim:.0f}")
```

```{code-cell} python
:tags: [hide-input]
# fig: rt_waiting
fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"wspace": 0.3})
t_grid = np.linspace(0, 6.5 / k_sim, 300)
w_sorted = np.sort(waits)
surv = 1 - np.arange(len(w_sorted)) / len(w_sorted)
ax.semilogy(w_sorted, surv, color=TEAL, lw=2.4)
ax.semilogy(t_grid, np.exp(-k_sim * t_grid), color=CARDINAL, lw=1.4, ls="--")
ax.text(700, 0.3, "waiting times\nof one trajectory", color=TEAL)
ax.text(180, 0.012, r"$e^{-kt}$", color=CARDINAL)
ax.set_xlim(0, 6.5 / k_sim); ax.set_ylim(2e-3, 1.3)
ax.set_xlabel("time $t$"); ax.set_ylabel("fraction that has not hopped yet")

bx.plot(t_relax, p_left, "o", ms=4, color=TEAL, mfc="white")
bx.plot(t_relax, 0.5 * (1 + np.exp(-2 * k_sim * t_relax)), color=CARDINAL, lw=1.6)
bx.axhline(0.5, color=GRAY, lw=1.0, ls="--")
bx.text(440, 0.455, "equilibrium", color=GRAY, ha="right")
bx.text(120, 0.86, f"{n_walkers} trajectories\nstarted on the left", color=TEAL)
bx.text(200, 0.67, r"$\frac{1}{2}(1 + e^{-2kt})$", color=CARDINAL)
bx.set_xlim(0, 450); bx.set_ylim(0.4, 1.02)
bx.set_xlabel("time $t$"); bx.set_ylabel("fraction in the left well")
plt.show()
```

Fig. Two measurements of one rate constant. Left: the fraction of waiting times of the long trajectory that exceed $t$, on a logarithmic axis. Right: the relaxation of 3000 trajectories started in the left well. Both red lines use the rate $k$ from the hop count, with no adjustable number.

- **The waiting times are exponential**, and their standard deviation equals their mean. A molecule does not react after a time $1/k$. Most hops come early, and a few take many times longer.
- **The ensemble relaxes at the rate $2k = k_f + k_b$**, with the $k$ of the single trajectory.
- **One molecule watched for a long time and many molecules watched once give the same rate.** This is ergodicity for a rate.

:::{note} **Example: how many hops does a rate need?**

A rate constant is estimated by counting hops. How many hops are needed for a relative error of 5%, and how long must the trajectory of the figure be?

**Solution.** Hops with a constant probability per unit time are a Poisson process. The number $N$ counted in a fixed time has the standard deviation $\sqrt{N}$, so the relative error of $k = N/T$ is

$$
\frac{\sigma_k}{k} = \frac{1}{\sqrt{N}} = 0.05 \quad\Longrightarrow\quad N = 400
$$

At one hop in 270 time units the trajectory has to cover

$$
T = 400 \times 270 = 1.1\times10^{5}\ \text{time units} = 5.4\times10^{6}\ \text{steps of } 0.02
$$

The error depends on the number of events and on nothing else. A higher barrier makes each event more expensive without making it more informative.
:::

### Transition state theory

Two frequencies describe the potential near its stationary points:

$$
\omega_0 = \sqrt{\frac{U''(\pm a)}{m}} = \sqrt{\frac{8\,\Delta U}{m a^2}}, \qquad
\omega_b = \sqrt{\frac{|U''(0)|}{m}} = \sqrt{\frac{4\,\Delta U}{m a^2}}
$$

$\omega_0$ is the frequency of vibration in a well. $\omega_b$ measures how sharp the barrier is. In the units of this page $\omega_0 = \sqrt8$ and $\omega_b = 2$.

```{code-cell} python
:tags: [hide-input]
# fig: rt_potential
x = np.linspace(-1.75, 1.75, 500)
fig, ax = plt.subplots(figsize=(5.6, 3.8))
ax.plot(x, U(x), color=TEAL)
xw = np.linspace(-1.5, -0.5, 100)
ax.plot(xw, 0.5 * w0**2 * (xw + 1)**2, "--", lw=1.6, color=ORANGE)
xb = np.linspace(-0.5, 0.5, 100)
ax.plot(xb, 1 - 0.5 * wb**2 * xb**2, "--", lw=1.6, color=CARDINAL)
ax.annotate("", xy=(0.62, 1.0), xytext=(0.62, 0.0), arrowprops=dict(arrowstyle="<->", lw=1.1, color=GRAY))
ax.hlines([0, 1], [0.0, 0.0], [0.75, 0.75], color=GRAY, lw=0.8, ls=":")
ax.text(0.68, 0.46, r"$\Delta U$", color=GRAY)
ax.text(-1, -0.22, "A", ha="center"); ax.text(1, -0.22, "B", ha="center")
ax.text(0, 1.1, r"$\ddagger$", ha="center")
ax.text(-1.0, 1.75, r"$\frac{1}{2}m\omega_0^2(x + a)^2$", color=ORANGE, ha="center")
ax.text(0.0, 1.75, r"$\Delta U - \frac{1}{2}m\omega_b^2x^2$", color=CARDINAL, ha="left")
ax.set_xlim(-1.75, 1.75); ax.set_ylim(-0.32, 2.3)
ax.set_xlabel("$x / a$"); ax.set_ylabel(r"$U(x) / \Delta U$")
plt.show()
```

Fig. The double well, with the parabola that fits the bottom of a well (orange) and the inverted parabola that fits the barrier top (red).

Choose a **dividing surface** between reactant and product. In one dimension it is a point, and the natural choice is the barrier top, $x^\ddagger = 0$. Transition state theory makes one assumption: every trajectory that crosses the surface toward the product ends as product, and none turns back. The rate is then the equilibrium flux through the surface in the forward direction, per reactant molecule.

:::{important} **Transition state theory in one dimension**

$$
k_{\rm TST} = \frac{\omega_0}{2\pi}\,e^{-\beta\Delta U}
$$

- $\omega_0/2\pi$: the **attempt frequency**, the number of times per unit time that the particle runs up the wall of its well.
- $e^{-\beta\Delta U}$: the fraction of attempts with enough energy to reach the top.
- **The Arrhenius law follows**: $\ln k$ is linear in $1/T$ with the slope $-\Delta U/k_B$.
- **The friction does not appear.** The theory is a statement about equilibrium. The mass and the temperature have cancelled from the prefactor.

:::

:::{tip} **Going further: the flux through a dividing surface**
:class: dropdown

**Step 1: write the rate as a flux.** Count the systems that sit on the surface and move forward, and divide by the population of the reactant. The averages are over the Boltzmann distribution, and the delta function ([Appendix A3](../appendix_a/a3_delta_fourier.md)) picks out the surface:

$$
k_{\rm TST} = \frac{\big\langle \delta(x - x^\ddagger)\,\dot{x}\,\theta(\dot{x}) \big\rangle}{\big\langle \theta(x^\ddagger - x) \big\rangle}
$$

**Step 2: the velocity average.** Positions and velocities are independent in the Boltzmann distribution. The mean forward velocity is a Gaussian integral ([Appendix A1](../appendix_a/a1_gaussian.md)):

$$
\big\langle \dot{x}\,\theta(\dot{x}) \big\rangle = \frac{\int_0^\infty v\,e^{-\beta mv^2/2}\,dv}{\int_{-\infty}^\infty e^{-\beta mv^2/2}\,dv} = \sqrt{\frac{k_BT}{2\pi m}}
$$

**Step 3: the position average** is the probability density at the top, relative to the reactant:

$$
\frac{\langle\delta(x - x^\ddagger)\rangle}{\langle\theta(x^\ddagger - x)\rangle} = \frac{e^{-\beta U(x^\ddagger)}}{\int_{-\infty}^{x^\ddagger} e^{-\beta U(x)}\,dx}
$$

**Step 4: Laplace's method for the well** ([Appendix A2](../appendix_a/a2_laplace.md)). For a high barrier the reactant sits near the bottom, where $U \approx U(-a) + \tfrac12m\omega_0^2(x + a)^2$:

$$
\int_{-\infty}^{x^\ddagger} e^{-\beta U(x)}\,dx \approx e^{-\beta U(-a)}\sqrt{\frac{2\pi k_BT}{m\omega_0^2}}
$$

**Step 5: multiply.**

$$
k_{\rm TST} = \sqrt{\frac{k_BT}{2\pi m}}\,\sqrt{\frac{m\omega_0^2}{2\pi k_BT}}\;e^{-\beta[U(x^\ddagger) - U(-a)]} = \frac{\omega_0}{2\pi}\,e^{-\beta\Delta U}
$$

- Only equilibrium averages were used. No equation of motion appears anywhere.
- Before step 4 the result is exact within the assumption of no recrossing, for any shape of the well.
:::

### The Eyring equation

A molecule has many degrees of freedom, and its dividing surface is a surface in a space of many dimensions. The same calculation goes through.

:::{important} **Eyring equation**

$$
k_{\rm TST} = \frac{k_BT}{h}\,\frac{Q^\ddagger}{Q_R}\,e^{-\beta E_0} = \frac{k_BT}{h}\,e^{-\Delta G^\ddagger/k_BT}
$$

- $Q_R$: the partition function of the reactant. $Q^\ddagger$: that of the system held on the dividing surface, without the reaction coordinate. $E_0$: the energy of the transition state relative to the reactant.
- $\Delta G^\ddagger = \Delta H^\ddagger - T\Delta S^\ddagger$: the **free energy of activation**. A rate is controlled by a free energy, not by an energy.
- $k_BT/h = 6.2\times10^{12}\ \text{s}^{-1}$ at 298 K, the same for every reaction. No thermally activated step is faster than a molecular vibration.
- A transition state that is tighter than the reactant, $\Delta S^\ddagger < 0$, is slow even over a low barrier. That is the usual case when two molecules must meet in one orientation.

:::

:::{tip} **Going further: the Eyring equation from partition functions**
:class: dropdown

**Step 1: the flux along the reaction coordinate.** In classical statistical mechanics a pair of coordinate and momentum counts states with the measure $dq\,dp/h$. The forward flux through the surface, per unit of the partition function, is

$$
\frac{1}{h}\int_0^\infty \frac{p}{m}\,e^{-\beta p^2/2m}\,dp = \frac{k_BT}{h}
$$

**Step 2: the other degrees of freedom.** On the surface they contribute the partition function $Q^\ddagger$ and the Boltzmann factor of the barrier. The reactant contributes $Q_R$ in the denominator:

$$
k_{\rm TST} = \frac{k_BT}{h}\,\frac{Q^\ddagger}{Q_R}\,e^{-\beta E_0}
$$

**Step 3: define a free energy of activation** as the free energy of the constrained system relative to the reactant:

$$
\Delta G^\ddagger = E_0 - k_BT\ln\frac{Q^\ddagger}{Q_R} \quad\Longrightarrow\quad k_{\rm TST} = \frac{k_BT}{h}\,e^{-\Delta G^\ddagger/k_BT}
$$

**Step 4: check with one dimension.** The reactant is a classical oscillator with $Q_R = k_BT/\hbar\omega_0$, and nothing is left on the surface, $Q^\ddagger = 1$:

$$
k_{\rm TST} = \frac{k_BT}{h}\,\frac{\hbar\omega_0}{k_BT}\,e^{-\beta\Delta U} = \frac{\omega_0}{2\pi}\,e^{-\beta\Delta U}
$$

- Planck's constant cancels, as it must in a classical theory. It stays in the formula only because $Q^\ddagger$ has one degree of freedom fewer than $Q_R$.
- The temperature dependence of the prefactor depends on which motions are lost at the transition state. This is why measured prefactors vary over orders of magnitude.
:::

```{code-cell} python
:tags: [hide-input]
T = 300.0                                                    # K
kT_over_h = constants.k * T / constants.h                    # 1/s
RT = constants.R * T / 1000                                  # kJ/mol
md_step = 2e-15                                              # s, a typical MD time step

print(f"k_B T / h = {kT_over_h:.2e} 1/s, RT = {RT:.2f} kJ/mol")
print(f"a factor of 10 in the rate costs {RT * np.log(10):.1f} kJ/mol")
print()
print("barrier   barrier   rate      waiting    MD steps")
print("kJ/mol    / RT      1/s       time       per event")
for dG in [10, 20, 40, 60, 80, 100]:
    k = kT_over_h * np.exp(-dG / RT)
    tau = 1 / k
    unit, scale = next((u, s) for u, s in [("ps", 1e-12), ("ns", 1e-9), ("us", 1e-6), ("ms", 1e-3), ("s", 1.0), ("h", 3600.0)]
                       if tau / s < 1000 or u == "h")
    print(f"{dG:5d} {dG / RT:10.1f} {k:11.1e} {tau / scale:7.1f} {unit:<3} {tau / md_step:10.0e}")
```

Every 5.7 kJ/mol of barrier costs a factor of ten in rate at room temperature. A barrier of 20 kJ/mol, a few hydrogen bonds, is crossed in a fraction of a nanosecond. 60 kJ/mol takes milliseconds. 100 kJ/mol, a modest covalent barrier, takes hours. The last column is the number of 2 fs time steps a molecular dynamics simulation needs to see one event.

:::{note} **Example: from a rate to a barrier**

A protein folds with the rate constant $1.0\times10^{3}\ \text{s}^{-1}$ at 298 K. What free energy of activation does the Eyring equation assign to it? By how much must the barrier drop for the rate to rise tenfold?

**Solution.** Solve the Eyring equation for the barrier:

$$
\begin{aligned}
\Delta G^\ddagger = RT\ln\frac{k_BT/h}{k} &= (2.48\ \text{kJ/mol})\,\ln\frac{6.21\times10^{12}}{1.0\times10^{3}} \\
&= 2.48\times22.5 = 56\ \text{kJ/mol}
\end{aligned}
$$

A factor of ten in the rate is

$$
RT\ln10 = 2.48\times2.30 = 5.7\ \text{kJ/mol}
$$

which is about the free energy of one hydrogen bond. For a reaction in solution the prefactor $k_BT/h$ is a convention more than a measurement: the true attempt frequency of a protein chain is much lower. Differences of $\Delta G^\ddagger$ between related reactions are meaningful. Its absolute value is less so.
:::

### Recrossing and the transmission coefficient

Is it true that no trajectory turns back? Measure the rate in the double well at seven temperatures, with $\gamma = 3$, and compare with $k_{\rm TST}$.

```{code-cell} python
:tags: [hide-input]
def k_tst(kBT):
    """Harmonic transition state theory."""
    return w0 / (2 * np.pi) * np.exp(-1.0 / kBT)

def kappa_kramers(gamma):
    """Kramers transmission coefficient for moderate to strong friction (derived below)."""
    return (np.sqrt(gamma**2 / 4 + wb**2) - gamma / 2) / wb

def measure_rate(kBT, gamma, dt, n_hops_target, seed, k_guess):
    """Run long enough to collect about n_hops_target hops; return the rate and its statistical error."""
    n_steps = int(n_hops_target / (k_guess * dt))
    _, hops = langevin_hops(kBT, gamma, dt, n_steps, seed)
    return len(hops) / (n_steps * dt), np.sqrt(len(hops)) / (n_steps * dt)

betas = np.array([2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0])        # barrier height in units of k_B T
k_T = np.array([measure_rate(1 / b, 3.0, 0.02, 600 if b > 5 else 1500, seed=3, k_guess=0.45 * k_tst(1 / b)) for b in betas])

slope = np.polyfit(betas, np.log(k_T[:, 0]), 1)[0]
print("barrier / kT :", " ".join(f"{b:5.1f}" for b in betas))
print("k / k_TST    :", " ".join(f"{r:5.2f}" for r in k_T[:, 0] / k_tst(1 / betas)))
print(f"activation energy from the slope: {-slope:.2f} Delta U")
```

```{code-cell} python
:tags: [hide-input]
# fig: rt_arrhenius
b_grid = np.linspace(1.8, 6.2, 50)
fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"wspace": 0.3})
ax.semilogy(b_grid, k_tst(1 / b_grid), color=CARDINAL, lw=1.8)
ax.semilogy(b_grid, kappa_kramers(3.0) * k_tst(1 / b_grid), color=GRAY, lw=1.8)
ax.errorbar(betas, k_T[:, 0], yerr=k_T[:, 1], fmt="o", ms=6, color=TEAL, mfc="white", capsize=2)
ax.text(2.7, 0.06, "transition state theory", color=CARDINAL)
ax.text(2.0, 0.0016, "simulation, $\\gamma = 3$", color=TEAL)
ax.text(2.0, 0.0008, "Kramers", color=GRAY)
ax.set_xlim(1.8, 6.2)
ax.set_xlabel(r"barrier $\Delta U / k_BT$"); ax.set_ylabel("rate constant $k$")

bx.errorbar(betas, k_T[:, 0] / k_tst(1 / betas), yerr=k_T[:, 1] / k_tst(1 / betas), fmt="o", ms=6, color=TEAL, mfc="white", capsize=2)
bx.axhline(1, color=CARDINAL, lw=1.8)
bx.axhline(kappa_kramers(3.0), color=GRAY, lw=1.8)
bx.text(6.1, 1.04, "transition state theory", color=CARDINAL, ha="right")
bx.text(6.1, 0.54, "Kramers", color=GRAY, ha="right")
bx.set_xlim(1.8, 6.2); bx.set_ylim(0, 1.18)
bx.set_xlabel(r"barrier $\Delta U / k_BT$"); bx.set_ylabel(r"$\kappa = k / k_{\rm TST}$")
plt.show()
```

Fig. The rate constant of the double well at $\gamma = 3$ against the barrier height in units of $k_BT$ (points, with statistical errors). Left: on a logarithmic axis, with transition state theory (red) and Kramers theory (gray). Right: the ratio to transition state theory.

- **The exponential is right.** The rate falls by a factor of fifty over this range, with the slope set by $\Delta U$.
- **The prefactor is wrong.** The measured rate is a little less than half of $k_{\rm TST}$ at every temperature.
- **The reason is in the enlarged hop of the first figure.** A particle at the barrier top is still being kicked by the bath, and it crosses $x = 0$ several times before it settles on one side. The theory counts every forward crossing as a reaction.

:::{important} **Transition state theory is an upper bound**

$$
k = \kappa\,k_{\rm TST}, \qquad 0 < \kappa \le 1
$$

- $\kappa$: the **transmission coefficient**, the fraction of forward crossings that lead to reaction. It is the standard symbol. No trap appears in this lecture, so it cannot be confused with the stiffness $\kappa$ of Lectures 6.1 to 6.3.
- Every reactive trajectory crosses the surface at least once in the forward direction, so the forward flux can only overcount.
- **The best dividing surface is the one with the smallest flux.** Minimizing $k_{\rm TST}$ over surfaces is **variational transition state theory**.
- **$\kappa$ is the dynamical part of a rate.** It is the one number that equilibrium statistical mechanics cannot supply.

:::

The transmission coefficient can be computed without waiting for a rare event. Start many short trajectories at the barrier top and count the fraction that ends as product. This is the **reactive flux** method, an application of the time correlation functions of [Lecture 6.3](03_linear_response.md), and Problem 7 carries it out. Detailed balance survives recrossing. The forward and backward rates share the flux at the surface and differ only in the reactant population, so $k_f/k_b = K$ exactly, and recrossing multiplies both by the same $\kappa$.

### Kramers theory at strong friction

In 1940 Hendrik Kramers asked for the rate of a Brownian particle, where the dynamics is known. The answer has three regimes. At strong friction the velocity relaxes at once, and the density of the particle obeys the Smoluchowski equation of Lecture 6.2 with $D = k_BT/m\gamma$. The crossing becomes a diffusion problem: how long does a walker that starts in the left well take, on average, to reach a point $b$ beyond the barrier for the first time?

:::{important} **Mean first-passage time and the Kramers rate**

$$
\tau(-a \to b) = \frac{1}{D}\int_{-a}^{b} dy\;e^{\beta U(y)}\int_{-\infty}^{y} dz\;e^{-\beta U(z)}
\;\approx\; \frac{2\pi\gamma}{\omega_0\,\omega_b}\,e^{\beta\Delta U}
$$

- The first form is exact for overdamped motion and any barrier. The second holds for a barrier of several $k_BT$.
- **The rate is $k = 1/\tau = (\omega_b/\gamma)\,k_{\rm TST}$**, for $\gamma \gg \omega_b$. The exponential and the attempt frequency are those of transition state theory.
- $\omega_b/\gamma$ is the transmission coefficient. The particle diffuses back and forth across the top, and only this fraction of its crossings succeeds.
- **A flat barrier is slow**, because a small $\omega_b$ is a wide region to diffuse across. The mass has dropped out, as it must for overdamped motion.

:::

:::{tip} **Going further: the equation for the mean first-passage time**
:class: dropdown

**Step 1: take one short step.** Let $\tau(x)$ be the mean time to reach $b$ from $x$. In a time $\Delta t$ the walker moves by $\delta x$, and from its new position it still needs $\tau(x + \delta x)$ on average:

$$
\tau(x) = \Delta t + \big\langle \tau(x + \delta x) \big\rangle
$$

**Step 2: expand to second order.** The overdamped step has $\langle\delta x\rangle = -U'(x)\,\Delta t/m\gamma$ and $\langle\delta x^2\rangle = 2D\,\Delta t$ (Lecture 6.2):

$$
-\frac{U'(x)}{m\gamma}\,\frac{d\tau}{dx} + D\,\frac{d^2\tau}{dx^2} = -1
$$

**Step 3: write it as one derivative**, with $D = k_BT/m\gamma$:

$$
D\,e^{\beta U}\,\frac{d}{dx}\left[e^{-\beta U}\,\frac{d\tau}{dx}\right] = -1
$$

**Step 4: integrate once.** No walker escapes to the far left, so $e^{-\beta U}\tau'$ vanishes there:

$$
e^{-\beta U(y)}\,\frac{d\tau}{dy} = -\frac{1}{D}\int_{-\infty}^{y} e^{-\beta U(z)}\,dz
$$

**Step 5: integrate again**, from the starting point to $b$, where the walk ends and $\tau(b) = 0$:

$$
\tau(x) = \frac{1}{D}\int_{x}^{b} dy\;e^{\beta U(y)}\int_{-\infty}^{y} dz\;e^{-\beta U(z)}
$$

- The operator in step 2 is the adjoint of the Smoluchowski operator. The Fokker-Planck equation asks where the probability goes. This **backward equation** asks where it came from.
- Nothing was assumed about the height of the barrier.
:::

:::{tip} **Going further: two Gaussian integrals give the Kramers rate**
:class: dropdown

Both integrals are done by Laplace's method ([Appendix A2](../appendix_a/a2_laplace.md)).

**Step 1: the inner integral is the population of the well.** For any $y$ near the barrier top it covers the whole left well, where $U(z) \approx U(-a) + \tfrac12m\omega_0^2(z + a)^2$:

$$
\int_{-\infty}^{y} e^{-\beta U(z)}\,dz \approx e^{-\beta U(-a)}\sqrt{\frac{2\pi k_BT}{m\omega_0^2}}
$$

It no longer depends on $y$ and comes out of the outer integral.

**Step 2: the outer integral is dominated by the barrier top**, where $U(y) \approx U(0) - \tfrac12m\omega_b^2y^2$. If $b$ lies beyond the top by more than its thermal width, the limits can be extended:

$$
\int_{-a}^{b} e^{\beta U(y)}\,dy \approx e^{\beta U(0)}\sqrt{\frac{2\pi k_BT}{m\omega_b^2}}
$$

**Step 3: multiply**, with $D = k_BT/m\gamma$ and $\Delta U = U(0) - U(-a)$:

$$
\tau \approx \frac{m\gamma}{k_BT}\cdot\frac{2\pi k_BT}{m\,\omega_0\,\omega_b}\,e^{\beta\Delta U} = \frac{2\pi\gamma}{\omega_0\,\omega_b}\,e^{\beta\Delta U}
$$

**Step 4: invert.**

$$
k = \frac{1}{\tau} = \frac{\omega_0\,\omega_b}{2\pi\gamma}\,e^{-\beta\Delta U} = \frac{\omega_b}{\gamma}\,k_{\rm TST}
$$

- $\gamma$, $\omega_0$ and $\omega_b$ are all rates, so $\gamma/\omega_0\omega_b$ is a time.
- The result does not depend on where in the well the walker starts, or on where exactly $b$ is placed beyond the barrier. The waiting dominates: the separation of time scales again.
- With the diffusion coefficient, $k = (D/2\pi k_BT)\sqrt{U''(a)\,|U''(x^\ddagger)|}\;e^{-\beta\Delta U}$.
:::

The double integral is exact, so it can be tested directly. The cell below evaluates it by quadrature and simulates the first passage from $x = -a$ to $x = +a$ with overdamped dynamics. In this limit the friction only sets the clock, so times are reported as $\tau/\gamma$.

```{code-cell} python
:tags: [hide-input]
def mfpt_exact(kBT):
    """tau / gamma from the double integral, from x = -1 to x = +1 (m = 1)."""
    inner = lambda y: integrate.quad(lambda z: np.exp(-U(z) / kBT), -np.inf, y)[0]
    return integrate.quad(lambda y: np.exp(U(y) / kBT) * inner(y), -1.0, 1.0)[0] / kBT

@njit
def first_passage_times(kBT, n_walkers, dt, seed):
    """Brownian dynamics, m gamma dx = F dt + noise with m gamma = 1: times to go from x = -1 to x = +1."""
    np.random.seed(seed)
    kick = np.sqrt(2.0 * kBT * dt)
    times = np.empty(n_walkers)
    for i in range(n_walkers):
        x, n = -1.0, 0
        while x < 1.0:
            x += -4.0 * x * (x * x - 1.0) * dt + kick * np.random.normal()
            n += 1
        times[i] = n * dt
    return times

betas_fp = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
tau_exact = np.array([mfpt_exact(1 / b) for b in betas_fp])
tau_kramers = 2 * np.pi / (w0 * wb) * np.exp(betas_fp)
fpt = [first_passage_times(1 / b, 300 if b > 5 else 1000, 0.004, seed=5) for b in betas_fp]
tau_sim = np.array([f.mean() for f in fpt])
tau_err = np.array([f.std() / np.sqrt(len(f)) for f in fpt])

print("barrier / kT       :", " ".join(f"{b:5.0f}" for b in betas_fp))
print("simulation / exact :", " ".join(f"{r:5.2f}" for r in tau_sim / tau_exact))
print("its error          :", " ".join(f"{r:5.2f}" for r in tau_err / tau_exact))
print("Kramers / exact    :", " ".join(f"{r:5.2f}" for r in tau_kramers / tau_exact))
```

```{code-cell} python
:tags: [hide-input]
# fig: rt_mfpt
fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"wspace": 0.3})
y = np.linspace(-1.9, 1.5, 600)
outer = np.exp(U(y) / 0.25)
inner = np.exp(-U(y) / 0.25)
ax.plot(y, U(y), color=GRAY, lw=1.5)
ax.fill_between(y, 0, 1.6 * inner / inner.max(), where=y < 0, color=TEAL, alpha=0.45, lw=0)
sel = np.abs(y) < 1
ax.fill_between(y[sel], 0, 1.6 * outer[sel] / outer[sel].max(), color=CARDINAL, alpha=0.4, lw=0)
ax.text(-1.0, 1.75, r"$e^{-\beta U(z)}$" + "\nwell", color=TEAL, ha="center")
ax.text(0.0, 1.75, r"$e^{+\beta U(y)}$" + "\nbarrier top", color=CARDINAL, ha="center")
ax.text(1.42, 0.45, "$U(x)$", color=GRAY, ha="right")
ax.set_xlim(-1.9, 1.5); ax.set_ylim(0, 2.6); ax.set_yticks([])
ax.set_xlabel("$x / a$")

b_fine = np.linspace(1, 6, 60)
bx.semilogy(b_fine, [mfpt_exact(1 / b) for b in b_fine], color=GRAY, lw=1.8)
bx.semilogy(b_fine, 2 * np.pi / (w0 * wb) * np.exp(b_fine), "--", color=CARDINAL, lw=1.6)
bx.errorbar(betas_fp, tau_sim, yerr=tau_err, fmt="o", ms=6, color=TEAL, mfc="white", capsize=2)
bx.text(1.2, 280, "exact double integral", color=GRAY)
bx.text(1.2, 110, "Brownian dynamics", color=TEAL)
bx.text(6.0, 12, "Kramers,\n" + r"$\frac{2\pi}{\omega_0\omega_b}\,e^{\beta\Delta U}$", color=CARDINAL, ha="right")
bx.set_xlabel(r"barrier $\Delta U / k_BT$"); bx.set_ylabel(r"mean first-passage time $\tau / \gamma$")
plt.show()
```

Fig. Left: the two integrands of the double integral at $\Delta U = 4\,k_BT$, each scaled to the same height. Right: the mean first-passage time from one minimum to the other, from overdamped simulations (points), from the exact integral (gray) and from the Kramers formula (dashed).

- **The two integrands peak in different places**, one in the well and one at the top. That is why the double integral becomes a product of two Gaussian integrals.
- **The simulation follows the exact integral at every barrier height**, including the low barriers where no rate constant exists.
- **The Kramers formula is the high-barrier limit.** Its time is 12% too short at $4\,k_BT$ and 8% too short at $6\,k_BT$, because the well and the barrier are not parabolic over a thermal width.

:::{note} **Example: a bead between two optical traps**

A bead with the diffusion coefficient $0.49\ \mu\text{m}^2/\text{s}$ of Lecture 6.1 sits in a double trap made of two laser spots. The potential has the curvature $1.0\ \text{pN}/\mu\text{m}$ at each minimum and $-0.50\ \text{pN}/\mu\text{m}$ at the barrier top, and the barrier is $5\,k_BT$ at 298 K. How often does the bead hop?

**Solution.** The bead is overdamped, so the Kramers rate with the diffusion coefficient applies. With $k_BT = 4.11\times10^{-3}\ \text{pN}\,\mu\text{m}$,

$$
\frac{D}{2\pi k_BT} = \frac{0.49\ \mu\text{m}^2/\text{s}}{2\pi\,(4.11\times10^{-3}\ \text{pN}\,\mu\text{m})} = 19.0\ \frac{\mu\text{m}}{\text{pN s}}
$$

The geometric mean of the two curvatures is $\sqrt{1.0\times0.50} = 0.71\ \text{pN}/\mu\text{m}$, and $e^{-5} = 6.7\times10^{-3}$:

$$
k = 19.0\times0.71\times6.7\times10^{-3} = 0.090\ \text{s}^{-1}
$$

The bead hops about once in 11 seconds, a rate that a camera can follow. Experiments of this kind have tested the Kramers formula directly, with every quantity in it measured separately.
:::

### The Arrhenius factor as a large deviation

The exponential factor $e^{-\beta\Delta U}$ appears in every formula of this page, whatever the friction. It has the form of a large deviation ([Appendix A6](../appendix_a/a6_large_deviations.md)): the probability of an unlikely event is exponentially small in a large parameter, with a rate function in the exponent. Here the large parameter is $1/k_BT$, the inverse of the strength of the noise.

:::{important} **Arrhenius law as a large deviation**

$$
\begin{aligned}
\lim_{T\to0}\big(-k_BT\,\ln k\big) &= \Delta U \\
\Delta U &= \min_{\text{paths up}}\;\frac{m\gamma}{4}\int\left(\dot{x} + \frac{U'(x)}{m\gamma}\right)^2 dt
\end{aligned}
$$

- The probability of an overdamped path is $\exp$ of minus the integral, divided by $k_BT$. A path that follows the force costs nothing. A path against the force needs an unlikely sequence of kicks.
- **The barrier height is the cost of the cheapest path to the top.** $k_BT$ plays the role that $1/N$ plays in the large deviations of module 1.
- **The cheapest path up is the path down, run backward**: $\dot{x} = +U'(x)/m\gamma$.
- The friction and the frequencies sit in the prefactor. They come from the Gaussian fluctuations around the cheapest path.

:::

:::{tip} **Going further: the most probable escape path**
:class: dropdown

**Step 1: the probability of a path.** One overdamped step is $\Delta x = -U'\Delta t/m\gamma + \sqrt{2D\Delta t}\;g$ with a standard Gaussian number $g$, whose weight is $e^{-g^2/2}$. Solving for $g$ and multiplying the weights of all steps ([Appendix C5](../appendix_c/05_path_integrals.md)),

$$
P[x(t)] \propto \exp\left[-\frac{1}{4D}\int\left(\dot{x} + \frac{U'(x)}{m\gamma}\right)^2 dt\right]
$$

**Step 2: complete the square the other way:**

$$
\left(\dot{x} + \frac{U'}{m\gamma}\right)^2 = \left(\dot{x} - \frac{U'}{m\gamma}\right)^2 + \frac{4\,U'(x)\,\dot{x}}{m\gamma}
$$

**Step 3: the last term is a total derivative**, $U'(x)\,\dot{x} = dU/dt$. Its integral depends only on the end points. With $D = k_BT/m\gamma$, for a path from the bottom to the top,

$$
\frac{1}{4D}\int\frac{4\,U'\dot{x}}{m\gamma}\,dt = \frac{U(\text{top}) - U(\text{bottom})}{k_BT} = \beta\,\Delta U
$$

**Step 4: the remaining term is never negative**, and it vanishes for the path $\dot{x} = +U'(x)/m\gamma$, which is relaxation run backward. Relative to a path that costs nothing,

$$
P[\text{any path up}] \le e^{-\beta\Delta U}
$$

- A path down, $\dot{x} = -U'/m\gamma$, has the weight one. The ratio of the weights of a path and of its reverse is $e^{-\beta\Delta U}$: detailed balance, for whole paths.
- That ratio is the starting point of the fluctuation theorems of [Lecture 6.6](06_fluctuation_theorems.md).
- In many dimensions the cheapest path runs along the gradient through a saddle point. It is the **minimum energy path** that reaction-path methods search for.
:::

A long overdamped trajectory can test the statement about paths. Collect every climb from the bottom region of the left well, $x < -0.85$, up to $x = -0.25$, and average the position at each time before arrival. Do the same for every descent from $x = -0.25$ to the bottom, at each time after departure.

```{code-cell} python
:tags: [hide-input]
@njit
def brownian_trajectory(kBT, dt, n_steps, stride, seed):
    """Overdamped motion in the double well (m gamma = 1), saved every `stride` steps."""
    np.random.seed(seed)
    kick = np.sqrt(2.0 * kBT * dt)
    xs = np.empty(n_steps // stride, dtype=np.float32)
    x = -1.0
    for n in range(n_steps):
        x += -4.0 * x * (x * x - 1.0) * dt + kick * np.random.normal()
        if n % stride == 0:
            xs[n // stride] = x
    return xs

@njit
def climbs_and_descents(xs, lo, hi):
    """Frames at which a climb from below `lo` first reaches `hi`, and at which a descent to below `lo` last left `hi`."""
    up, down = [], []
    low, armed, last_down = False, False, 0
    for i in range(1, len(xs)):
        if xs[i] < lo:
            if armed:
                down.append(last_down)
                armed = False
            low = True
        if xs[i] >= hi and xs[i - 1] < hi:
            if low:
                up.append(i)
                low = False
            armed = False
        if xs[i] < hi and xs[i - 1] >= hi:
            last_down, armed = i, True
    return np.array(up), np.array(down)

kBT_path, dt_path, stride_path, n_lag = 0.15, 0.002, 5, 160
x_path = brownian_trajectory(kBT_path, dt_path, 100_000_000, stride_path, seed=3)
up, down = climbs_and_descents(x_path, -0.85, -0.25)
up, down = up[up > n_lag], down[down < len(x_path) - n_lag]
lags = np.arange(n_lag)
x_up = np.array([x_path[i - lags] for i in up])                 # looking back from the arrival
x_down = np.array([x_path[j + lags] for j in down])             # looking forward from the departure
s_path = lags * dt_path * stride_path

x_det = [-0.25]                                                  # relaxation without noise
for _ in range(n_lag - 1):
    xd = x_det[-1]
    for _ in range(20):
        xd += -4.0 * xd * (xd * xd - 1.0) * dt_path * stride_path / 20
    x_det.append(xd)
print(f"{len(up)} climbs and {len(down)} descents in {100_000_000 * dt_path:.0f} time units")
```

```{code-cell} python
:tags: [hide-input]
# fig: rt_escape
fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"wspace": 0.3})
for i in range(12):
    ax.plot(-s_path, x_up[i * 7], lw=0.8, color=TEAL, alpha=0.6)
ax.plot(-s_path, x_up.mean(0), color=CARDINAL, lw=2.2)
ax.axhline(-0.25, color=GRAY, lw=0.8, ls=":")
ax.text(-1.55, -0.22, "arrival at $x = -0.25$", color=GRAY)
ax.text(-1.55, -0.33, "twelve climbs", color=TEAL)
ax.text(-1.55, -0.43, "their average", color=CARDINAL)
ax.set_xlim(-1.6, 0.02); ax.set_ylim(-1.35, -0.1)
ax.set_xlabel("time before arrival"); ax.set_ylabel("position $x$")

bx.plot(-s_path[::4], x_up.mean(0)[::4], "o", ms=5, color=CARDINAL, mfc="white")
bx.plot(-s_path, x_down.mean(0), color=TEAL, lw=1.8)
bx.plot(-s_path, x_det, color=GRAY, lw=1.6, ls="--")
bx.text(-1.55, -0.36, "climbs", color=CARDINAL)
bx.text(-1.55, -0.46, "descents, run backward", color=TEAL)
bx.text(-1.55, -0.56, "relaxation without noise,\nrun backward", color=GRAY, va="top")
bx.set_xlim(-1.6, 0.02); bx.set_ylim(-1.05, -0.2)
bx.set_xlabel("time before arrival"); bx.set_ylabel("average position")
plt.show()
```

Fig. Climbs toward the barrier in an overdamped trajectory at $k_BT = 0.15\,\Delta U$. Left: twelve climbs from the bottom of the well to $x = -0.25$, aligned at the arrival, with the average of all of them. Right: the average climb (points), the average descent plotted backward in time (line), and the noise-free relaxation from $x = -0.25$, plotted backward (dashed).

- **A climb is quick.** The particle waits for a long time near the bottom and then goes up within a few tenths of a time unit.
- **The average climb is the average descent, run backward.** A film of the particle near the barrier does not show which way time runs. This is the reversibility of equilibrium, for a rare event.
- **Both are close to the noise-free path**, the cheapest path of the box. The agreement improves as the temperature is lowered, and at this temperature the noise still makes the last part of the climb faster.

### Moderate and weak friction

For general friction the velocity matters, and the Smoluchowski equation is replaced by the Klein-Kramers equation of Lecture 6.2. Kramers solved it near a parabolic barrier, for a well that stays at equilibrium.

:::{important} **Kramers rate, moderate to strong friction**

$$
k = \frac{\lambda_+}{\omega_b}\;\frac{\omega_0}{2\pi}\,e^{-\beta\Delta U},
\qquad \lambda_+ = \sqrt{\frac{\gamma^2}{4} + \omega_b^2} - \frac{\gamma}{2}
$$

- $\kappa = \lambda_+/\omega_b$ is the transmission coefficient. Near the top the particle obeys $\ddot{x} = \omega_b^2x - \gamma\dot{x}$, with solutions that grow as $e^{\lambda_+t}$. $\lambda_+$ is the rate at which a damped particle slides off the barrier, and $\omega_b$ is that rate without friction.
- **Weak friction**, $\gamma \ll \omega_b$: $\lambda_+ \to \omega_b$ and $k \to k_{\rm TST}$.
- **Strong friction**, $\gamma \gg \omega_b$: $\lambda_+ \to \omega_b^2/\gamma$, the overdamped result.
- At $\gamma = 3 = \tfrac32\omega_b$ the formula gives $\kappa = \tfrac12$, the gray line of the Arrhenius figure. The simulation lies 5 to 10% below it, the high-barrier correction again.

:::

According to this formula the rate approaches transition state theory as $\gamma \to 0$. That cannot be right. With no friction the particle moves at constant energy. One that starts below the barrier energy never escapes, and one above it flies back and forth forever and never settles. A reaction needs the bath twice: to **activate** the particle, and to **deactivate** it on the other side.

At weak friction the slow step is the supply of energy. A particle that moves in the well at an energy near the barrier top loses the energy $\gamma I_b$ per oscillation, where $I_b = \oint p\,dx$ is the action of the orbit at the barrier energy. The bath returns energy in random amounts of similar size. When $\gamma I_b \ll k_BT$ the energy performs a slow random walk, and the states just below the top, from which the reactive flux is drawn, are emptied faster than the bath refills them. Kramers treated this as diffusion along the energy axis and found a rate proportional to the friction,

$$
k \sim \frac{\gamma\,I_b}{k_BT}\,k_{\rm TST} \qquad (\gamma\,I_b \ll k_BT)
$$

up to a factor of order one. In a symmetric double well a particle with an energy just above the barrier visits both wells and is trapped in either with equal probability, which halves the rate. For the double well of this page $I_b = \tfrac83\sqrt{m\,\Delta U}\,a$.

```{code-cell} python
:tags: [hide-input]
kBT = 0.25
gammas = np.array([0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0])
k_weak = 0.5 * gammas * (8 / 3) / kBT * k_tst(kBT)                    # Kramers' weak-friction estimate, halved
k_guess = 0.7 * np.minimum(k_weak, kappa_kramers(gammas) * k_tst(kBT))
k_g = np.array([measure_rate(kBT, g, min(0.04, 0.2 / g), 350 if (g < 0.01 or g > 10) else 800, seed=11, k_guess=kg)
                for g, kg in zip(gammas, k_guess)])

kappa_sim = k_g[:, 0] / k_tst(kBT)
print("gamma / omega_b    k / k_TST    k / k_Kramers")
for g, ks in zip(gammas, kappa_sim):
    print(f"{g / wb:11.4g} {ks:14.3f} {ks / kappa_kramers(g):13.2f}")
print("k / weak-friction estimate, three smallest gamma:",
      " ".join(f"{r:.2f}" for r in k_g[:3, 0] / k_weak[:3]))
```

```{code-cell} python
:tags: [hide-input]
# fig: rt_turnover
g_grid = np.logspace(-3, 2, 300)
fig, ax = plt.subplots(figsize=(6.4, 4.0))
ax.axhline(1, color=CARDINAL, lw=1.8)
ax.loglog(g_grid / wb, kappa_kramers(g_grid), color=GRAY, lw=1.8)
g_low = g_grid[g_grid < 0.2]
ax.loglog(g_low / wb, kappa_sim[0] * g_low / gammas[0], "--", color=ORANGE, lw=1.6)
ax.errorbar(gammas / wb, kappa_sim, yerr=k_g[:, 1] / k_tst(kBT), fmt="o", ms=6.5, color=TEAL, mfc="white", capsize=2, zorder=5)
ax.text(1e-3, 1.25, "transition state theory", color=CARDINAL)
ax.text(12, 0.2, "Kramers,\n" + r"$\lambda_+/\omega_b$", color=GRAY, ha="center")
ax.text(0.0035, 0.008, r"$k \propto \gamma$", color=ORANGE)
ax.text(0.02, 0.0042, "energy diffusion:\nactivation is slow", color=GRAY, fontsize=11)
ax.text(1.2, 0.0042, "spatial diffusion:\ncrossing is slow", color=GRAY, fontsize=11)
ax.set_xlim(8e-4, 40); ax.set_ylim(3e-3, 2.4)
ax.set_xlabel(r"friction $\gamma / \omega_b$"); ax.set_ylabel(r"$\kappa = k / k_{\rm TST}$")
plt.show()
```

Fig. The Kramers turnover: the transmission coefficient of the double well at $\Delta U = 4\,k_BT$ against the friction, over four decades (points). Gray: the Kramers formula for moderate to strong friction. Dashed: a line proportional to $\gamma$ through the first point.

- **Weak friction: the rate grows with $\gamma$.** More coupling to the bath means faster activation.
- **Strong friction: the rate falls as $1/\gamma$.** More coupling means slower diffusion across the barrier top.
- **In between the rate has a maximum**, the **Kramers turnover**, near $\gamma \approx \omega_b/2$. Even there $\kappa$ is only about 0.7. Transition state theory is a ceiling that the rate approaches and never reaches.
- **No simple formula covers the turnover itself.** Connecting the two branches took until the 1980s.

Friction is the coupling to the solvent. Most reactions in liquids are on the strong-coupling side, where a more viscous solvent slows the reaction. Reactions of small molecules in dilute gases are on the weak-coupling side, where more collisions speed the reaction up. That is the pressure dependence of unimolecular reactions.

One caution about the measurement. At weak friction a particle with an energy above the barrier crosses $x = 0$ many times before the bath traps it, so the hop count depends on the energy threshold that assigns the particle to a well. Half the barrier reproduces the rate obtained from the relaxation of an ensemble. A threshold near the barrier top overcounts by more than a factor of two.

### Why rates are hard to simulate

The waiting time for one event is a product of three factors,

$$
\frac{1}{k} \approx \frac{1}{\kappa}\cdot\frac{2\pi}{\omega_0}\cdot e^{\beta\Delta U}
$$

A [molecular dynamics](../5_fluids/04_MD.md) trajectory must resolve the vibrations, so its time step is a small fraction of $2\pi/\omega_0$, and it must wait $e^{\beta\Delta U}$ vibrations for one event. Nearly all of that time is spent in a well, where every local average has long converged and nothing happens.

:::{note} **Example: waiting for one event**

A conformational change has a free energy of activation of 50 kJ/mol at 300 K. Estimate the waiting time with the Eyring equation, the number of 2 fs steps it takes, and the wall-clock time at a simulation speed of 100 ns per day.

**Solution.** With $RT = 2.49\ \text{kJ/mol}$ the barrier is $50/2.49 = 20.0$ in units of $RT$, and

$$
\begin{aligned}
k &= \frac{k_BT}{h}\,e^{-20.0} = (6.25\times10^{12}\ \text{s}^{-1})(2.0\times10^{-9}) = 1.2\times10^{4}\ \text{s}^{-1} \\
\frac{1}{k} &= 81\ \mu\text{s}
\end{aligned}
$$

In time steps and in days,

$$
\frac{81\times10^{-6}\ \text{s}}{2\times10^{-15}\ \text{s}} = 4\times10^{10}\ \text{steps}, \qquad \frac{81\ \mu\text{s}}{0.1\ \mu\text{s/day}} = 810\ \text{days}
$$

More than two years for one event, and a rate needs hundreds of them. A barrier of 50 kJ/mol is not a high one.
:::

The theory of this page points to two ways out.

- **Compute the barrier instead of waiting.** The exponential factor is an equilibrium quantity, the probability of finding the system at the top. The methods of [Theoretical Biophysics 1.3](https://dpotoyan.github.io/TheoBiophys/enhanced-sampling/) compute it, and the prefactor $\kappa$ then needs only short trajectories started at the top.
- **Use the rates and discard the vibrations.** Once the rate constants between states are known, the dynamics at long times is a random sequence of hops with exponential waiting times. [Lecture 6.5](05_master_equations.md) builds on this: a network of states connected by rates, simulated one hop at a time.

The widget runs the Langevin particle of this page in the same double well.

```{anywidget} ../widgets/langevin_well.mjs
{"kT": 0.3, "gamma": 1}
```

- **Count the hops.** At $k_BT = 0.3$ and $\gamma = 1$ the Kramers formula predicts one hop in 80 time units. Expect about 90, because of the high-barrier correction.
- **Lower the temperature.** The hops become exponentially rare, and the particle spends all of its time in one well.
- **Sweep the friction at a fixed temperature.** Hops are rare at very strong friction. At very weak friction they come in bursts, back and forth above the barrier, until the particle is trapped. The widget counts with position thresholds only, so it counts each flight across as a hop.

### Summary

```{list-table}
:header-rows: 1
:widths: 22 38 40

* - Idea
  - Key equation
  - What it says
* - Rate constant
  - $\dot{p}_A = -k_f\,p_A + k_b\,p_B$, $\;k_f/k_b = K$
  - It exists when hops are rare. Waiting times are exponential.
* - Transition state theory
  - $k_{\rm TST} = \dfrac{\omega_0}{2\pi}\,e^{-\beta\Delta U}$
  - The equilibrium flux through a dividing surface.
* - Eyring equation
  - $k_{\rm TST} = \dfrac{k_BT}{h}\,e^{-\Delta G^\ddagger/k_BT}$
  - A rate is controlled by a free energy of activation.
* - Transmission coefficient
  - $k = \kappa\,k_{\rm TST}$, $\;\kappa \le 1$
  - Trajectories recross. The theory is an upper bound.
* - Kramers rate
  - $\kappa = \dfrac{\lambda_+}{\omega_b} \to \dfrac{\omega_b}{\gamma}$
  - Friction sets the prefactor. The rate has a maximum.
* - Large deviation
  - $-k_BT\ln k \to \Delta U$
  - The barrier is the cost of the cheapest path up.
```

Further reading: H. A. Kramers, Physica **7**, 284 (1940); H. Eyring, J. Chem. Phys. **3**, 107 (1935); P. Hänggi, P. Talkner and M. Borkovec, Rev. Mod. Phys. **62**, 251 (1990); D. Chandler, *Introduction to Modern Statistical Mechanics*, chapter 8; R. Zwanzig, *Nonequilibrium Statistical Mechanics*, chapters 4 and 5.

A rate constant replaces the motion inside a well by one number. [Lecture 6.5](05_master_equations.md) takes many states and the rate constants between them and asks what the network does: how a chemical system relaxes, when it can carry a current, and how much noise a small number of molecules makes.

### Problems

Problems 1 to 5 come with worked solutions. Problems 6 to 8 are for class and homework, without solutions.

#### Problem 1: Reading an Eyring plot

A unimolecular rearrangement has $\Delta H^\ddagger = 75$ kJ/mol and $\Delta S^\ddagger = -40$ J/(mol K). (a) Find the rate constant and the mean waiting time at 300 K and at 330 K. (b) Show that the Arrhenius activation energy, $E_a = RT^2\,d\ln k/dT$, equals $\Delta H^\ddagger + RT$. (c) A second reaction has the same $\Delta H^\ddagger$ and $\Delta S^\ddagger = +40$ J/(mol K). By what factor is it faster, and what does the sign of $\Delta S^\ddagger$ say about the transition state?

:::{admonition} **Solution**
:class: dropdown solution

(a) With $\Delta G^\ddagger = \Delta H^\ddagger - T\Delta S^\ddagger$ the Eyring equation is

$$
k = \frac{k_BT}{h}\,e^{\Delta S^\ddagger/R}\,e^{-\Delta H^\ddagger/RT}
$$

The entropy factor is $e^{-40/8.314} = 8.1\times10^{-3}$. At 300 K, $k_BT/h = 6.25\times10^{12}\ \text{s}^{-1}$ and $e^{-75000/(8.314\times300)} = 8.7\times10^{-14}$:

$$
k = (6.25\times10^{12})(8.1\times10^{-3})(8.7\times10^{-14}) = 4.4\times10^{-3}\ \text{s}^{-1}
$$

The mean waiting time is $1/k = 220$ s. At 330 K, $k_BT/h = 6.88\times10^{12}\ \text{s}^{-1}$ and the enthalpy factor is $1.35\times10^{-12}$:

$$
k = (6.88\times10^{12})(8.1\times10^{-3})(1.35\times10^{-12}) = 7.5\times10^{-2}\ \text{s}^{-1}
$$

The waiting time is now 13 s. Thirty kelvin make the reaction 17 times faster.

(b) Take the logarithm, $\ln k = \ln(k_B/h) + \ln T + \Delta S^\ddagger/R - \Delta H^\ddagger/RT$, and differentiate:

$$
E_a = RT^2\,\frac{d\ln k}{dT} = RT^2\left[\frac1T + \frac{\Delta H^\ddagger}{RT^2}\right] = \Delta H^\ddagger + RT
$$

The extra $RT$, 2.5 kJ/mol at 300 K, comes from the temperature dependence of the prefactor.

(c) The two rates differ by the entropy factor alone:

$$
\frac{k_2}{k_1} = e^{[40 - (-40)]/8.314} = e^{9.62} = 1.5\times10^{4}
$$

A negative $\Delta S^\ddagger$ means a transition state that is more ordered than the reactant, for instance a ring that must close. A positive one means a looser transition state, for instance a bond that is nearly broken. The same enthalpy barrier is crossed fifteen thousand times more often when the top is wide.
:::

#### Problem 2: Two wells of different width

An asymmetric double well has minima A and B with energies $U_A$ and $U_B$ and frequencies $\omega_A$ and $\omega_B$, separated by one barrier of energy $U^\ddagger$. (a) Write the two rates of harmonic transition state theory. (b) Show that their ratio equals the ratio of the harmonic partition functions of the wells, and identify the entropy difference. (c) Multiply both rates by the Kramers factor $\lambda_+/\omega_b$. Does the equilibrium constant change?

:::{admonition} **Solution**
:class: dropdown solution

(a) Each rate has the attempt frequency of the well it starts from and the barrier seen from there:

$$
k_f = \frac{\omega_A}{2\pi}\,e^{-\beta(U^\ddagger - U_A)}, \qquad k_b = \frac{\omega_B}{2\pi}\,e^{-\beta(U^\ddagger - U_B)}
$$

(b) The barrier energy cancels from the ratio:

$$
\frac{k_f}{k_b} = \frac{\omega_A}{\omega_B}\,e^{-\beta(U_B - U_A)}
$$

The classical partition function of a harmonic well is $q = (k_BT/\hbar\omega)\,e^{-\beta U}$, so

$$
\frac{q_B}{q_A} = \frac{\omega_A}{\omega_B}\,e^{-\beta(U_B - U_A)} = \frac{k_f}{k_b} = K
$$

Writing $K = e^{-\beta(\Delta U - T\Delta S)}$ identifies $\Delta S = S_B - S_A = k_B\ln(\omega_A/\omega_B)$. A wide well, with a low frequency, holds more configurations and has the higher entropy.

(c) Both rates are multiplied by the same number, because $\lambda_+/\omega_b$ depends only on the friction and on the barrier that the two directions share:

$$
\frac{\kappa\,k_f}{\kappa\,k_b} = \frac{k_f}{k_b} = K
$$

The equilibrium constant does not change, and it could not. It is a property of the Boltzmann distribution, which does not contain the friction. A solvent or a catalyst that changes one rate changes the other by the same factor.
:::

#### Problem 3: First-passage times without a barrier

Use the mean first-passage time with a reflecting wall at $x = 0$ in place of the lower limit $-\infty$. (a) For free diffusion show that the mean time to reach $x = L$ from $x = 0$ is $L^2/2D$. (b) For a constant uphill force, $U = fx$, find $\tau$ exactly and its form for $fL \gg k_BT$. (c) What plays the role of the two frequencies in (b)?

:::{admonition} **Solution**
:class: dropdown solution

(a) With $U = 0$ both exponentials are one, and the inner integral from the wall is $y$:

$$
\tau = \frac1D\int_0^L y\,dy = \frac{L^2}{2D}
$$

This is the time at which the mean squared displacement $2Dt$ of free diffusion reaches $L^2$.

(b) The inner integral is $\int_0^y e^{-\beta fz}\,dz = (1 - e^{-\beta fy})/\beta f$. The outer one is then

$$
\tau = \frac{1}{D\,\beta f}\int_0^L\big(e^{\beta fy} - 1\big)\,dy = \frac{1}{D\,(\beta f)^2}\Big[e^{\beta fL} - 1 - \beta fL\Big]
$$

For a weak force the bracket is $(\beta fL)^2/2$, and the result of (a) returns. For $fL \gg k_BT$,

$$
\tau \approx \frac{1}{D\,(\beta f)^2}\,e^{\beta fL} = \frac{\ell^2}{D}\,e^{\beta fL}, \qquad \ell = \frac{k_BT}{f}
$$

The exponential is the Arrhenius factor of the energy $fL$ that has to be climbed.

(c) There is no smooth minimum and no smooth maximum. The reactant is pressed against the wall in a layer of the thermal thickness $\ell = k_BT/f$, and the top is the last layer of the same thickness below $x = L$. Each Laplace integral is over an exponential and gives $\ell$, where the Kramers formula has the Gaussian widths $\sqrt{2\pi k_BT/m\omega_0^2}$ and $\sqrt{2\pi k_BT/m\omega_b^2}$. The prefactor $\ell^2/D$ is the time to diffuse across one thermal layer.
:::

#### Problem 4: The transmission coefficient across friction

For the Kramers formula at moderate to strong friction write $\kappa$ as a function of $g = \gamma/\omega_b$. (a) Find its form for small and for large $g$. (b) At which friction is $\kappa = \tfrac12$? (c) A reaction in a liquid has $\omega_b = 1.0\times10^{13}\ \text{s}^{-1}$ and $\gamma = 5.0\times10^{13}\ \text{s}^{-1}$. Find $\kappa$, and the factor by which the rate changes when the viscosity of the solvent is doubled.

:::{admonition} **Solution**
:class: dropdown solution

(a) Dividing $\lambda_+$ by $\omega_b$,

$$
\kappa(g) = \sqrt{\frac{g^2}{4} + 1} - \frac{g}{2}
$$

For small $g$ the root is $1 + g^2/8$, so $\kappa \approx 1 - g/2$. For large $g$, $\tfrac{g}{2}\sqrt{1 + 4/g^2} \approx \tfrac{g}{2} + \tfrac1g$, so $\kappa \approx 1/g$. The first is a small correction to transition state theory. The second is the overdamped result $\omega_b/\gamma$.

(b) Setting $\sqrt{g^2/4 + 1} = \tfrac12 + \tfrac{g}{2}$ and squaring,

$$
\frac{g^2}{4} + 1 = \frac14 + \frac{g}{2} + \frac{g^2}{4} \quad\Longrightarrow\quad g = \frac32
$$

A friction rate of one and a half barrier frequencies already turns back half of the crossings.

(c) Here $g = 5$:

$$
\kappa = \sqrt{6.25 + 1} - 2.5 = 0.193
$$

close to the overdamped estimate $1/g = 0.20$. The friction is proportional to the viscosity, so doubling the viscosity gives $g = 10$ and $\kappa = \sqrt{26} - 5 = 0.099$. The rate falls by the factor $0.099/0.193 = 0.51$. In the overdamped regime a rate is inversely proportional to the viscosity of the solvent, which is how the regime is recognized in experiments.
:::

#### Problem 5: Heating a simulation

A process has a free energy of activation of 60 kJ/mol. (a) Find its mean waiting time at 300 K from the Eyring equation. (b) At which temperature would the waiting time be 1 μs, if $\Delta G^\ddagger$ did not depend on temperature? (c) Give two reasons why a rate measured in the hot simulation cannot simply be extrapolated to 300 K.

:::{admonition} **Solution**
:class: dropdown solution

(a) At 300 K the barrier is $60/2.494 = 24.06$ in units of $RT$:

$$
k = (6.25\times10^{12}\ \text{s}^{-1})\,e^{-24.06} = 220\ \text{s}^{-1}, \qquad \frac1k = 4.5\ \text{ms}
$$

(b) The condition $k = 10^{6}\ \text{s}^{-1}$ reads $\Delta G^\ddagger/RT = \ln\big[(k_BT/h)/10^{6}\ \text{s}^{-1}\big]$. The right side depends weakly on $T$, so solve by iteration. Starting from $T = 450$ K, where $k_BT/h = 9.4\times10^{12}\ \text{s}^{-1}$ and the logarithm is 16.05,

$$
T = \frac{60\,000\ \text{J/mol}}{(8.314\ \text{J/(mol K)})(16.05)} = 450\ \text{K}
$$

The guess reproduces itself. Heating by 150 K shortens the wait by a factor of 4500.

(c) First, $\Delta G^\ddagger = \Delta H^\ddagger - T\Delta S^\ddagger$ depends on temperature, and an extrapolation needs $\Delta H^\ddagger$ and $\Delta S^\ddagger$ separately, from runs at several temperatures. Second, heating favors pathways with a large entropy of activation. The mechanism that dominates at 450 K need not be the one that dominates at 300 K, and at 450 K a protein or a solvent may no longer be in the same state at all. The methods of Theoretical Biophysics 1.3 exist because temperature is such a blunt tool.
:::

#### Problem 6: Project, first passage over a barrier of your choice

Pick a smooth one-dimensional potential with one well and one barrier that is not the double well of this page, for example $U(x) = \Delta U\,[3(x/a)^2 - 2(x/a)^3]$ between a steep wall on the left and an absorbing point beyond the maximum. Write an overdamped simulation that measures the mean first-passage time over the barrier for $\Delta U/k_BT = 1, 2, \dots, 6$. (a) Evaluate the exact double integral by quadrature and plot the simulation against it with error bars. (b) Show that the result does not change when the time step is halved. (c) Check that the first-passage times are exponentially distributed at the highest barrier, and say why they are not at the lowest. (d) Add the Kramers formula and report the barrier above which it is within 10% of the exact result.

#### Problem 7: The transmission coefficient from the barrier top

The reactive flux method computes $\kappa$ without waiting for a rare event. Start many Langevin trajectories at $x = 0$ in the double well of this page, each with a velocity $v_0$ drawn from the Maxwell-Boltzmann distribution, and compute

$$
\kappa(t) = \frac{\langle v_0\,\theta[x(t)]\rangle}{\langle v_0\,\theta(v_0)\rangle}
$$

Write the simulation at $\Delta U = 4\,k_BT$. (a) Explain why $\kappa(0^+) = 1$ and why $\kappa(t)$ can only decrease from there at short times. (b) For $\gamma = 3$ and $\gamma = 10$ show that $\kappa(t)$ falls to a plateau within a few time units, and compare the plateau with $\lambda_+/\omega_b$. Why does the plateau itself decay slowly, at the rate $2k$? (c) Repeat for $\gamma = 0.3$ up to $t = 20$ and explain what you see with the picture of energy diffusion. (d) Estimate the number of time steps used in (b), and compare with the cost of obtaining $\kappa$ to the same precision by counting hops.

#### Problem 8: The turnover, live

Use the widget of this page at $k_BT = 0.3$. (a) At $\gamma = 1$ let it run until it has counted 50 hops, and compare the rate with the Kramers formula. What is the statistical error of your rate? (b) Repeat at $\gamma = 10$ and at $\gamma = 0.03$, and plot your three rates against the friction on logarithmic axes. (c) At $\gamma = 0.03$ describe the trace during a burst of crossings. Which of the crossings should a rate constant count, and how would you change the counting rule?
