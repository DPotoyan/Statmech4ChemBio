---
kernelspec:
  name: python3
  display_name: Python 3
---

# Reaction Rates: Transition State Theory and Kramers

[Slides for this lecture](https://dpotoyan.github.io/Statmech4ChemBio/slides/6_kinetics/03_rates.html)

:::{admonition} **What you will learn**

- What a **rate constant** is at the level of a single trajectory, and why it only exists when barrier crossings are rare compared with motion inside a well.
- **Transition state theory (TST)**: the rate as an equilibrium flux through a dividing surface, the one-dimensional result $k = (\omega_0/2\pi)\,e^{-\beta \Delta U}$ and the **Eyring equation**.
- Why TST is an **upper bound**: recrossing, and the **transmission coefficient** $\kappa$.
- **Kramers theory**: the rate as a mean first-passage time of a Brownian particle, and how friction controls the prefactor from the weak-friction to the overdamped limit (the **Kramers turnover**).
- Why the exponential cost $e^{\beta \Delta U}$ puts most chemistry out of reach of brute-force molecular dynamics.

:::

## From equilibrium to rates

Everything so far in this course answers the question *where*: the Boltzmann distribution gives the populations of reactants and products, and their ratio is the equilibrium constant $K = e^{-\beta \Delta F}$. It does not say *how fast* the populations get there. A diamond is less stable than graphite at room temperature and pressure, and it stays a diamond.

The rate is decided by the least likely configurations along the way, those at the top of the barrier that separates reactant from product. This lecture computes how often a system reaches them and what happens next. Two theories answer the question at different levels:

- **Transition state theory** uses only equilibrium statistical mechanics. It counts how often the barrier top is crossed.
- **Kramers theory** adds the dynamics of [Langevin and Fokker–Planck](01_langevin_fp.md). It asks how many of those crossings succeed.

### Two-state kinetics

Take a molecule with two states, A and B, and let $p_A(t)$ and $p_B(t) = 1 - p_A(t)$ be their populations. The phenomenological rate law is

$$
\frac{dp_A}{dt} = -k_f\, p_A + k_b\, p_B ,
$$

with a forward rate constant $k_f$ (A to B) and a backward one $k_b$. Its solution relaxes exponentially to equilibrium:

$$
p_A(t) - p_A^{\rm eq} = \big[p_A(0) - p_A^{\rm eq}\big]\, e^{-(k_f + k_b)\,t}, \qquad p_A^{\rm eq} = \frac{k_b}{k_f + k_b}.
$$

Two facts are worth remembering.

- **A relaxation experiment measures the sum** $k_f + k_b$, not either rate alone.
- **The ratio is fixed by thermodynamics.** At equilibrium the two fluxes balance, $k_f\, p_A^{\rm eq} = k_b\, p_B^{\rm eq}$, so

$$
\frac{k_f}{k_b} = \frac{p_B^{\rm eq}}{p_A^{\rm eq}} = K = e^{-\beta \Delta F}, \qquad \Delta F = F_B - F_A .
$$

This is **detailed balance**. Whatever the dynamics does to one rate (friction, solvent, a catalyst) it does to the other by the same factor. A theory of rates therefore needs to deliver only one number that equilibrium statistical mechanics cannot.

### The model: a particle in a double well

The simplest model with two states is a particle of mass $m$ in a symmetric double well, coupled to a heat bath:

$$
U(x) = \Delta U \left(\frac{x^2}{a^2} - 1\right)^2 .
$$

The minima at $x = \pm a$ are the reactant and the product, and the barrier at $x = 0$ has height $\Delta U$. Two frequencies describe the potential near its stationary points:

$$
\omega_0 = \sqrt{\frac{U''(\pm a)}{m}} = \sqrt{\frac{8\,\Delta U}{m a^2}}, \qquad
\omega_b = \sqrt{\frac{|U''(0)|}{m}} = \sqrt{\frac{4\,\Delta U}{m a^2}} .
$$

$\omega_0$ is the vibrational frequency in a well, and $\omega_b$ measures how sharp the barrier is. We use reduced units with $m = a = \Delta U = 1$, so that $\omega_0 = \sqrt{8}$, $\omega_b = 2$, and the temperature $k_B T$ is measured in units of the barrier. This is the potential of the live widget at the end of the page.

```{code-cell} python
:tags: [hide-input]
import numpy as np
import matplotlib.pyplot as plt
from numba import njit
from scipy import integrate, constants

w0, wb = np.sqrt(8.0), 2.0               # well and barrier frequencies for m = a = Delta U = 1

def U(x):
    return (x**2 - 1)**2
```

```{code-cell} python
:tags: [hide-input]
# fig: rt_potential
# The double well with the harmonic approximations at the minimum and at the barrier top
x = np.linspace(-1.75, 1.75, 500)
fig, ax = plt.subplots(figsize=(6.6, 3.9))
ax.plot(x, U(x), lw=2.6, color='steelblue')
xw = np.linspace(-1.5, -0.5, 100)
ax.plot(xw, 0.5 * w0**2 * (xw + 1)**2, '--', lw=1.6, color='darkorange', label=r'well: $\frac{1}{2} m\omega_0^2 (x + a)^2$')
xb = np.linspace(-0.5, 0.5, 100)
ax.plot(xb, 1 - 0.5 * wb**2 * xb**2, '--', lw=1.6, color='crimson', label=r'barrier: $\Delta U - \frac{1}{2} m\omega_b^2 x^2$')
ax.annotate('', xy=(0.62, 1.0), xytext=(0.62, 0.0), arrowprops=dict(arrowstyle='<->', lw=1.1))
ax.text(0.68, 0.46, r'$\Delta U$', fontsize=12)
ax.hlines([0, 1], [0.0, 0.0], [0.75, 0.75], color='k', lw=0.6, ls=':')
ax.text(-1, -0.2, 'A', ha='center', fontsize=13)
ax.text(1, -0.2, 'B', ha='center', fontsize=13)
ax.text(0, 1.08, r'$\ddagger$', ha='center', fontsize=13)
ax.set(xlabel='$x / a$', ylabel=r'$U(x) / \Delta U$', ylim=(-0.3, 2.3))
ax.legend(fontsize=9, loc='upper center')
ax.grid(True, ls=':', alpha=0.5)
fig.tight_layout()
plt.show()
```

The particle obeys the Langevin equation of the [molecular dynamics lecture](../5_fluids/Intro2MD.md),

$$
m \ddot{x} = -U'(x) - m \gamma \dot{x} + R(t), \qquad \langle R(t) R(t') \rangle = 2 m \gamma k_B T\, \delta(t - t'),
$$

where $\gamma$ is the **friction rate** (units of 1/time). The bath does two jobs here. Its random kicks supply the energy needed to climb the barrier, and its friction removes that energy again on the other side, so that the particle stays in the new well.

### A rate constant from one trajectory

The simulation below integrates the Langevin equation with the BAOAB scheme and records the time of every **hop** between the wells. Deciding what counts as a hop takes some care. A particle that reaches the barrier top often falls back to the side it came from, and counting every sign change of $x$ would count these failed attempts. We therefore use two thresholds with a dead zone between them: the particle is assigned to a well only when it is on that side with total energy below half the barrier, which confines it to $|x| > 0.54\,a$. In between it keeps its last label.

```{code-cell} python
:tags: [hide-input]
@njit
def langevin_hops(kBT, gamma, dt, n_steps, seed, stride=1000, E_c=0.5):
    '''Langevin dynamics in the double well (BAOAB). Returns x every `stride` steps and the hop times.'''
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
```

Run it at $k_B T = 0.25$, where the barrier is $4\,k_B T$, with friction $\gamma = 3$.

```{code-cell} python
:tags: [hide-input]
kBT, gamma, dt = 0.25, 3.0, 0.02

xs_short, hops_short = langevin_hops(kBT, gamma, dt, 250_000, seed=7, stride=2)      # for the picture
xs_long, hops_long = langevin_hops(kBT, gamma, dt, 40_000_000, seed=1)               # for the statistics

t_total = 40_000_000 * dt
k_sim = len(hops_long) / t_total
waits = np.diff(hops_long)
print(f'{len(hops_long)} hops in {t_total:.0f} time units')
print(f'rate constant k = hops / time = {k_sim:.5f}   (one hop per {1 / k_sim:.0f} time units)')
print(f'period of vibration in a well 2 pi / omega_0 = {2 * np.pi / w0:.2f},  velocity memory 1 / gamma = {1 / gamma:.2f}')
```

In a symmetric double well the particle is always in one of the two wells and leaves it at rate $k = k_f = k_b$, so the number of hops divided by the total time is the rate constant.

```{code-cell} python
:tags: [hide-input]
# fig: rt_trajectory
# A Langevin trajectory in the double well: rare hops on the long time scale, fast motion inside a well on the short one
t_short = np.arange(len(xs_short)) * 2 * dt
fig, ax = plt.subplots(ncols=2, figsize=(11.5, 3.6), gridspec_kw={'width_ratios': [2.1, 1]})

ax[0].plot(t_short, xs_short, lw=0.35, color='steelblue')
state = np.full(len(t_short), -1.0)
for i, th in enumerate(hops_short):
    state[t_short >= th] = (-1.0)**i
ax[0].plot(t_short, state, color='crimson', lw=1.6, label='assigned well')
ax[0].set(xlabel='time', ylabel='$x(t)$', ylim=(-1.9, 2.4), xlim=(0, t_short[-1]),
          title=fr'$k_B T = \Delta U/4$, $\gamma = 3$: {len(hops_short)} hops in {t_short[-1]:.0f} time units')
ax[0].legend(fontsize=9, loc='upper right')

th = hops_short[0]
win = (t_short > th - 16) & (t_short < th + 6)
ax[1].plot(t_short[win], xs_short[win], lw=1.0, color='steelblue')
ax[1].axhspan(-0.54, 0.54, color='0.88', lw=0, label='dead zone')
ax[1].axhline(0, color='k', lw=0.5, ls='--')
ax[1].axvline(th, color='crimson', lw=1.2, label='hop recorded')
ax[1].set(xlabel='time', ylabel='$x(t)$', ylim=(-1.9, 2.4), title='The first hop, enlarged')
ax[1].legend(fontsize=8, loc='upper left')
fig.tight_layout()
plt.show()
```

The trajectory has two time scales. Inside a well the particle rattles with a period of about 2 time units and forgets its velocity even faster. Hops happen about once per 270 time units, and each one is over in a few time units. This **separation of time scales** is what makes a rate constant meaningful. Between two hops the particle has time to forget how it arrived, so every escape starts from the same local equilibrium, and the probability of leaving in the next instant is always the same, $k\,dt$.

A process with a constant probability per unit time of happening has **exponentially distributed waiting times**:

$$
P(t) = k\, e^{-k t}, \qquad \langle t \rangle = \frac{1}{k}, \qquad \sigma_t = \frac{1}{k} .
$$

```{code-cell} python
:tags: [hide-input]
# fig: rt_waiting
# Waiting times between hops against the exponential distribution with the measured rate
print(f'mean waiting time {waits.mean():.1f},  standard deviation {waits.std():.1f},  1 / k = {1 / k_sim:.1f}')

fig, ax = plt.subplots(ncols=2, figsize=(10.5, 3.6))
t_grid = np.linspace(0, 6 / k_sim, 300)
ax[0].hist(waits, bins=50, range=(0, 6 / k_sim), density=True, alpha=0.6, color='steelblue', label='simulation')
ax[0].plot(t_grid, k_sim * np.exp(-k_sim * t_grid), 'k-', lw=1.8, label=r'$k\,e^{-kt}$')
ax[0].set(xlabel='waiting time $t$', ylabel='$P(t)$', title='Waiting times between hops')
ax[0].legend(fontsize=10)

w_sorted = np.sort(waits)
surv = 1 - np.arange(len(w_sorted)) / len(w_sorted)
ax[1].semilogy(w_sorted, surv, color='steelblue', lw=2, label='simulation')
ax[1].semilogy(t_grid, np.exp(-k_sim * t_grid), 'k--', lw=1.4, label=r'$e^{-kt}$')
ax[1].set(xlabel='time $t$', ylabel='fraction that has not hopped yet', xlim=(0, 6.5 / k_sim), ylim=(2e-3, 1.3), title='Survival probability')
ax[1].legend(fontsize=10)
for a in ax:
    a.grid(True, ls=':', alpha=0.5)
fig.tight_layout()
plt.show()
```

The waiting times follow the exponential with the measured $k$ and no adjustable parameter, and their standard deviation equals their mean. A single molecule does not react "after a time $1/k$": most hops come early, and a few take many times longer.

The same $k$ governs an ensemble. Start many particles in the left well and follow the fraction that is on the left. The rate law predicts $p_A(t) = \tfrac{1}{2}\big(1 + e^{-2kt}\big)$, a relaxation at rate $k_f + k_b = 2k$.

```{code-cell} python
:tags: [hide-input]
n_walkers, n_steps, stride = 3000, 22_500, 250
left = np.zeros(n_steps // stride)
for i in range(n_walkers):                                    # every walker starts at x = -a
    xs, _ = langevin_hops(kBT, gamma, dt, n_steps, seed=100 + i, stride=stride)
    left += xs < 0
p_left = left / n_walkers
t_relax = np.arange(len(p_left)) * stride * dt
```

```{code-cell} python
:tags: [hide-input]
# fig: rt_relaxation
# Relaxation of the population of the left well against the two-state rate law with the rate from hop counting
fig, ax = plt.subplots(figsize=(6.6, 3.8))
ax.plot(t_relax, p_left, 'o', ms=3.5, color='steelblue', label=f'{n_walkers} trajectories')
ax.plot(t_relax, 0.5 * (1 + np.exp(-2 * k_sim * t_relax)), 'k-', lw=1.6, label=r'$\frac{1}{2}(1 + e^{-2kt})$, $k$ from hop counting')
ax.axhline(0.5, color='crimson', ls='--', lw=1, label='equilibrium')
ax.set(xlabel='time', ylabel='fraction in the left well', ylim=(0.4, 1.02))
ax.legend(fontsize=9)
ax.grid(True, ls=':', alpha=0.5)
fig.tight_layout()
plt.show()
```

The relaxation of the ensemble and the hop count of one long trajectory give the same rate constant, within the scatter of a few percent expected from 3000 trajectories. The curve is not a fit: $k$ comes from the single trajectory above.

## Transition state theory

### Flux through a dividing surface

Choose a **dividing surface** that separates reactant from product; in one dimension it is a point, and the natural choice is the barrier top $x^\ddagger = 0$. Transition state theory makes one assumption:

> Every trajectory that crosses the dividing surface towards the product ends up as product. Nothing turns back.

Under this assumption the rate is the equilibrium flux through the surface in the forward direction, per reactant molecule. In one dimension,

$$
k_{\rm TST} = \frac{\big\langle \delta(x - x^\ddagger)\; \dot{x}\; \theta(\dot{x}) \big\rangle}{\big\langle \theta(x^\ddagger - x) \big\rangle},
$$

where the averages are over the Boltzmann distribution. The delta function ([Appendix A3](../appendix/a3_delta_fourier.md)) picks out the configurations on the dividing surface, $\dot{x}\,\theta(\dot{x})$ counts the flux of those moving forward, and the denominator is the population of the reactant. Both averages factorize into a momentum part and a position part:

$$
k_{\rm TST} = \underbrace{\sqrt{\frac{k_B T}{2 \pi m}}}_{\text{mean forward speed}\ \langle \dot{x}\,\theta(\dot{x}) \rangle}
\times \underbrace{\frac{e^{-\beta U(x^\ddagger)}}{\int_{-\infty}^{x^\ddagger} e^{-\beta U(x)}\, dx}}_{\text{probability density at the top}} .
$$

When the barrier is high the reactant sits near the bottom of its well, where $U(x) \approx U(a) + \tfrac{1}{2} m \omega_0^2 (x - a)^2$, and the integral in the denominator is a Gaussian, $\sqrt{2\pi k_B T / m\omega_0^2}\; e^{-\beta U(a)}$. The mass and the temperature cancel from the prefactor:

:::{important} **Transition state theory in one dimension**

$$
k_{\rm TST} = \frac{\omega_0}{2\pi}\; e^{-\beta \Delta U}
$$

:::

The reading is direct. The particle hits the wall of its well $\omega_0 / 2\pi$ times per unit time (the **attempt frequency**), and a fraction $e^{-\beta \Delta U}$ of the attempts has enough energy to reach the top. The Arrhenius law, $\ln k$ linear in $1/T$ with slope $-\Delta U / k_B$, follows at once. Friction does not appear: TST is a statement about equilibrium, not about dynamics.

### The Eyring equation

For a molecule the reactant has many degrees of freedom and the dividing surface is a surface in a high-dimensional space. The same calculation goes through. The integral over the momentum along the reaction coordinate gives a universal factor,

$$
\frac{1}{h} \int_0^\infty \frac{p}{m}\, e^{-\beta p^2 / 2m}\, dp = \frac{k_B T}{h},
$$

and what remains are two partition functions: $Q^\ddagger$ of the system held on the dividing surface (all degrees of freedom except the reaction coordinate) and $Q_R$ of the reactant.

:::{important} **Eyring equation**

$$
k_{\rm TST} = \frac{k_B T}{h}\, \frac{Q^\ddagger}{Q_R}\, e^{-\beta E_0} = \frac{k_B T}{h}\, e^{-\Delta G^\ddagger / k_B T}
$$

:::

Here $E_0$ is the energy of the transition state relative to the reactant, and the second form defines the **free energy of activation** $\Delta G^\ddagger = \Delta H^\ddagger - T \Delta S^\ddagger$. The one-dimensional result is a special case: the reactant is a classical oscillator with $Q_R = k_B T / \hbar \omega_0$ and $Q^\ddagger = 1$, which gives back $(\omega_0 / 2\pi)\, e^{-\beta \Delta U}$. Planck's constant cancels, as it must in a classical theory.

The Eyring form shows that a rate is controlled by a free energy, not by an energy. A transition state that is tighter than the reactant (fewer accessible configurations, $\Delta S^\ddagger < 0$) is slow even over a low barrier; this is the usual situation when two molecules must meet in a particular orientation. The prefactor $k_B T / h$ is the same for every reaction, and at room temperature it is about $6 \times 10^{12}\ \text{s}^{-1}$: no thermally activated step can be faster than a molecular vibration.

### From a barrier to a rate

```{code-cell} python
:tags: [hide-input]
T = 300.0                                                    # K
kT_over_h = constants.k * T / constants.h                    # 1/s
RT = constants.R * T / 1000                                  # kJ/mol
md_step = 2e-15                                              # s, a typical MD time step

print(f'k_B T / h = {kT_over_h:.3e} 1/s    RT = {RT:.3f} kJ/mol    a factor of 10 in rate = {RT * np.log(10):.2f} kJ/mol')
print()
print('barrier (kJ/mol)   barrier / RT    rate (1/s)    mean waiting time    MD steps per event')
for dG in [10, 20, 40, 60, 80, 100]:
    k = kT_over_h * np.exp(-dG / RT)
    tau = 1 / k
    unit, scale = next((u, s) for u, s in [('ps', 1e-12), ('ns', 1e-9), ('us', 1e-6), ('ms', 1e-3), ('s', 1.0), ('h', 3600.0)]
                       if tau / s < 1000 or u == 'h')
    print(f'{dG:10d} {dG / RT:16.1f} {k:15.2e} {tau / scale:14.1f} {unit:<3} {tau / md_step:18.1e}')
```

Every 5.7 kJ/mol of barrier costs a factor of ten in rate at room temperature. A barrier of 20 kJ/mol, a few hydrogen bonds, is crossed in a fraction of a nanosecond; 60 kJ/mol takes milliseconds; 100 kJ/mol, a modest covalent barrier, takes hours. The last column is the number of 2 fs time steps a molecular dynamics simulation would need to see one event, and it is the reason this lecture matters for simulation as well as for chemistry.

### Recrossing and the transmission coefficient

Is the no-recrossing assumption true? Measure the rate in the double well over a range of temperatures and compare with $k_{\rm TST}$.

```{code-cell} python
:tags: [hide-input]
def k_tst(kBT):
    '''Harmonic transition state theory.'''
    return w0 / (2 * np.pi) * np.exp(-1.0 / kBT)

def kappa_kramers(gamma):
    '''Kramers transmission coefficient for moderate to strong friction (derived below).'''
    return (np.sqrt(gamma**2 / 4 + wb**2) - gamma / 2) / wb

def measure_rate(kBT, gamma, dt, n_hops_target, seed, k_guess):
    '''Run long enough to collect about n_hops_target hops; return the rate and its statistical error.'''
    n_steps = int(n_hops_target / (k_guess * dt))
    _, hops = langevin_hops(kBT, gamma, dt, n_steps, seed)
    return len(hops) / (n_steps * dt), np.sqrt(len(hops)) / (n_steps * dt)

betas = np.array([2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0])        # barrier height in units of k_B T
k_T = np.array([measure_rate(1 / b, 3.0, 0.02, 600 if b > 5 else 1500, seed=3, k_guess=0.45 * k_tst(1 / b)) for b in betas])

slope = np.polyfit(betas, np.log(k_T[:, 0]), 1)[0]
print('barrier / k_B T :', betas)
print('k_sim / k_TST   :', np.round(k_T[:, 0] / k_tst(1 / betas), 3))
print(f'activation energy from the slope of ln k against 1 / k_B T: {-slope:.3f} Delta U')
```

```{code-cell} python
:tags: [hide-input]
# fig: rt_arrhenius
# Arrhenius plot of the simulated rate at gamma = 3 against transition state theory and Kramers theory
b_grid = np.linspace(1.8, 6.2, 50)
fig, ax = plt.subplots(ncols=2, figsize=(10.8, 3.8), gridspec_kw={'width_ratios': [1.5, 1]})
ax[0].semilogy(b_grid, k_tst(1 / b_grid), '-', color='crimson', lw=1.8, label=r'TST: $\frac{\omega_0}{2\pi} e^{-\beta \Delta U}$')
ax[0].semilogy(b_grid, kappa_kramers(3.0) * k_tst(1 / b_grid), '-', color='k', lw=1.8, label=r'Kramers: $\kappa\, k_{\rm TST}$, $\kappa = 0.5$')
ax[0].errorbar(betas, k_T[:, 0], yerr=k_T[:, 1], fmt='o', ms=6, color='steelblue', capsize=2, label=r'simulation, $\gamma = 3$')
ax[0].set(xlabel=r'$\Delta U / k_B T$', ylabel='rate constant $k$', title='Arrhenius plot')
ax[0].legend(fontsize=9)

ax[1].errorbar(betas, k_T[:, 0] / k_tst(1 / betas), yerr=k_T[:, 1] / k_tst(1 / betas), fmt='o', ms=6, color='steelblue', capsize=2, label='simulation')
ax[1].axhline(1, color='crimson', lw=1.8, label='TST')
ax[1].axhline(kappa_kramers(3.0), color='k', lw=1.8, label='Kramers')
ax[1].set(xlabel=r'$\Delta U / k_B T$', ylabel=r'$\kappa = k / k_{\rm TST}$', ylim=(0, 1.15), title='Transmission coefficient')
ax[1].legend(fontsize=9, loc='lower right')
for a in ax:
    a.grid(True, ls=':', alpha=0.5)
fig.tight_layout()
plt.show()
```

TST gets the important part right: the rate falls exponentially with the barrier, with the slope set by $\Delta U$, over a factor of fifty in rate. It gets the prefactor wrong. The measured rate is a little less than half of $k_{\rm TST}$ at every temperature.

The reason is in the enlarged hop of the trajectory figure above. A particle that arrives at the barrier top is still being kicked by the bath, and it can cross $x = 0$ several times before it settles on one side. TST counts every forward crossing as a reaction, although some of those trajectories came from the product side and others return to the reactant. Because each reactive trajectory crosses the surface at least once in the forward direction, the forward flux can only overcount:

:::{important} **TST is an upper bound**

$$
k = \kappa\, k_{\rm TST}, \qquad 0 < \kappa \le 1
$$

The **transmission coefficient** $\kappa$ is the fraction of forward crossings that lead to reaction.

:::

Two consequences follow.

- **The best dividing surface is the one with the smallest flux.** Since any choice gives an upper bound, one can vary the surface to minimize $k_{\rm TST}$; this is **variational transition state theory**, and it is how the reaction coordinate is optimized in practice.
- **$\kappa$ is a dynamical quantity.** It depends on the friction, and it is the one number that equilibrium statistical mechanics cannot supply. It can be computed from short trajectories started at the barrier top (the **reactive flux** method, an application of the time correlation functions of [lecture 6.2](02_linear_response.md)), or, for a particle in a bath, from Kramers theory.

Detailed balance survives all of this. The forward and backward TST rates share the same flux at the dividing surface and differ only in the reactant population in the denominator, so $k_f / k_b = K$ exactly, and recrossing multiplies both by the same $\kappa$.

## Kramers theory

In 1940 Kramers asked what the rate is for a Brownian particle, where the dynamics is known. The answer depends on the friction, and it is different in three regimes.

### Strong friction: the mean first-passage time

When the friction is strong the velocity relaxes instantly, and the particle follows the overdamped Langevin equation $m\gamma \dot{x} = -U'(x) + R(t)$. Its probability density obeys the **Smoluchowski equation** of [lecture 6.1](01_langevin_fp.md),

$$
\frac{\partial p}{\partial t} = D\, \frac{\partial}{\partial x} \left[ e^{-\beta U}\, \frac{\partial}{\partial x} \big( e^{\beta U} p \big) \right], \qquad D = \frac{k_B T}{m \gamma} .
$$

The crossing is now a diffusion problem: how long does a random walker that starts in the left well, at $x = -a$, take to reach a point $b$ on the other side of the barrier for the first time? Call the mean of this time $\tau(x)$ for a walker that starts at $x$. In a short time $dt$ the walker moves by $\delta x$, with $\langle \delta x \rangle = -U'(x)\, dt / m\gamma$ and $\langle \delta x^2 \rangle = 2 D\, dt$, and from its new position it still needs $\tau(x + \delta x)$ on average:

$$
\tau(x) = dt + \big\langle \tau(x + \delta x) \big\rangle
\quad \Longrightarrow \quad
D\, e^{\beta U}\, \frac{d}{dx} \left[ e^{-\beta U}\, \frac{d\tau}{dx} \right] = -1 .
$$

The second form follows by expanding $\tau(x + \delta x)$ to second order in $\delta x$. With $\tau(b) = 0$ (the walk ends at $b$) and no escape to the far left, two integrations give an exact result.

:::{important} **Mean first-passage time**

$$
\tau(-a \to b) = \frac{1}{D} \int_{-a}^{b} dy\; e^{\beta U(y)} \int_{-\infty}^{y} dz\; e^{-\beta U(z)}
$$

:::

The outer integrand $e^{\beta U(y)}$ is largest at the barrier top. The inner integral is the Boltzmann weight to the left of $y$, and it is dominated by the bottom of the well. When the barrier is several $k_B T$ high the two peaks are far apart, both are Gaussian, and the double integral becomes a product.

:::{admonition} **Saddle-point evaluation of the double integral**
:class: dropdown

Both integrals are done by Laplace's method ([Appendix A2](../appendix/a2_laplace.md)).

*Inner integral.* For any $y$ near the barrier top the integral over $z$ covers the whole left well, where $U(z) \approx U(-a) + \tfrac{1}{2} m \omega_0^2 (z + a)^2$:

$$
\int_{-\infty}^{y} e^{-\beta U(z)}\, dz \approx e^{-\beta U(-a)} \int_{-\infty}^{\infty} e^{-\beta m \omega_0^2 (z + a)^2 / 2}\, dz = e^{-\beta U(-a)} \sqrt{\frac{2 \pi k_B T}{m \omega_0^2}} .
$$

It no longer depends on $y$ and comes out of the outer integral.

*Outer integral.* Near the top $U(y) \approx U(0) - \tfrac{1}{2} m \omega_b^2 y^2$, so $e^{\beta U(y)}$ is a Gaussian centred on the barrier. If $b$ lies beyond the barrier by more than its thermal width, the limits can be extended to infinity:

$$
\int_{-a}^{b} e^{\beta U(y)}\, dy \approx e^{\beta U(0)} \int_{-\infty}^{\infty} e^{-\beta m \omega_b^2 y^2 / 2}\, dy = e^{\beta U(0)} \sqrt{\frac{2 \pi k_B T}{m \omega_b^2}} .
$$

*Product.* With $D = k_B T / m\gamma$ and $\Delta U = U(0) - U(-a)$,

$$
\tau \approx \frac{m \gamma}{k_B T} \cdot \frac{2 \pi k_B T}{m\, \omega_0\, \omega_b}\; e^{\beta \Delta U} = \frac{2 \pi \gamma}{\omega_0\, \omega_b}\; e^{\beta \Delta U} .
$$

*Units.* $\gamma$, $\omega_0$ and $\omega_b$ are all rates, so $\gamma / \omega_0 \omega_b$ is a time. The result does not depend on where in the well the walker starts or on where exactly $b$ is placed beyond the barrier: the waiting dominates, which is the separation of time scales again.

:::

The rate is the inverse of the mean first-passage time:

:::{important} **Kramers rate, strong friction**

$$
k = \frac{\omega_0\, \omega_b}{2 \pi \gamma}\; e^{-\beta \Delta U} = \frac{\omega_b}{\gamma}\, k_{\rm TST}
\qquad (\gamma \gg \omega_b)
$$

:::

The exponential and the attempt frequency are those of TST. The new factor $\omega_b / \gamma$ is the transmission coefficient: at strong friction the particle diffuses back and forth across the barrier top many times, and only a fraction $\omega_b / \gamma$ of the crossings succeeds. A flat barrier (small $\omega_b$) is a wide region to diffuse across, and it is slow. Written with the diffusion coefficient the rate is $k = (D / 2\pi k_B T) \sqrt{U''(a)\, |U''(x^\ddagger)|}\; e^{-\beta \Delta U}$: the mass has dropped out, as it must for overdamped motion.

The first-passage integral is exact for any barrier height, so it can be tested directly. The cell below evaluates it by quadrature and simulates the first passage from $x = -a$ to $x = +a$ with overdamped (Brownian) dynamics. In this limit the friction only sets the clock, $\tau \propto \gamma$, so times are reported as $\tau / \gamma$.

```{code-cell} python
:tags: [hide-input]
def mfpt_exact(kBT):
    '''tau / gamma from the double integral, from x = -1 to x = +1 (m = 1).'''
    inner = lambda y: integrate.quad(lambda z: np.exp(-U(z) / kBT), -np.inf, y)[0]
    return integrate.quad(lambda y: np.exp(U(y) / kBT) * inner(y), -1.0, 1.0)[0] / kBT

@njit
def first_passage_times(kBT, n_walkers, dt, seed):
    '''Brownian dynamics, m gamma dx = F dt + noise with m gamma = 1: times to go from x = -1 to x = +1.'''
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

print('barrier / k_B T      :', betas_fp)
print('simulation / exact   :', np.round(tau_sim / tau_exact, 3), ' +/-', np.round(tau_err / tau_exact, 3))
print('Kramers / exact      :', np.round(tau_kramers / tau_exact, 3))
```

```{code-cell} python
:tags: [hide-input]
# fig: rt_mfpt
# Why the saddle point works (left), and the mean first-passage time: simulation, exact integral and Kramers formula (right)
fig, ax = plt.subplots(ncols=2, figsize=(11, 3.8))

y = np.linspace(-1.9, 1.5, 600)
kBT_demo = 0.25
outer = np.exp(U(y) / kBT_demo)
inner = np.exp(-U(y) / kBT_demo)
ax[0].plot(y, U(y), color='0.55', lw=1.5, label='$U(x)$')
ax[0].fill_between(y, 0, 1.6 * inner / inner.max(), where=y < 0, color='steelblue', alpha=0.45, lw=0,
                   label=r'$e^{-\beta U(z)}$: the well')
sel = np.abs(y) < 1
ax[0].fill_between(y[sel], 0, 1.6 * outer[sel] / outer[sel].max(), color='crimson', alpha=0.4, lw=0,
                   label=r'$e^{+\beta U(y)}$: the barrier top')
ax[0].set(xlabel='$x / a$', ylim=(0, 2.4), yticks=[], title=r'The two integrands at $\Delta U = 4\,k_B T$')
ax[0].legend(fontsize=9, loc='upper center')

b_fine = np.linspace(1, 6, 60)
ax[1].semilogy(b_fine, [mfpt_exact(1 / b) for b in b_fine], 'k-', lw=1.8, label='exact double integral')
ax[1].semilogy(b_fine, 2 * np.pi / (w0 * wb) * np.exp(b_fine), '--', color='crimson', lw=1.6,
               label=r'Kramers: $\frac{2\pi}{\omega_0 \omega_b}\, e^{\beta \Delta U}$')
ax[1].errorbar(betas_fp, tau_sim, yerr=tau_err, fmt='o', ms=6, color='steelblue', capsize=2, label='Brownian dynamics')
ax[1].set(xlabel=r'$\Delta U / k_B T$', ylabel=r'mean first-passage time $\tau / \gamma$', title='Overdamped barrier crossing')
ax[1].legend(fontsize=9)
ax[1].grid(True, ls=':', alpha=0.5)
fig.tight_layout()
plt.show()
```

The simulation follows the exact integral at every barrier height, including the low barriers where no rate constant should be expected to exist. The Kramers formula is the high-barrier limit of the integral: its time is 12% too short at $\Delta U = 4\,k_B T$ and 8% at $6\,k_B T$, and the difference keeps shrinking in proportion to $k_B T / \Delta U$, because the wells and the barrier are not exactly parabolic over a thermal width.

### Moderate friction

For general friction the velocity matters and the Smoluchowski equation is replaced by the Fokker–Planck equation in phase space (the Klein–Kramers equation). Kramers solved it near a parabolic barrier, for a well that stays in thermal equilibrium, and found

:::{important} **Kramers rate, moderate to strong friction**

$$
k = \frac{\lambda_+}{\omega_b}\; \frac{\omega_0}{2\pi}\; e^{-\beta \Delta U},
\qquad \lambda_+ = \sqrt{\frac{\gamma^2}{4} + \omega_b^2} - \frac{\gamma}{2}
$$

:::

The transmission coefficient $\kappa = \lambda_+ / \omega_b$ has a simple mechanical meaning. Near the top the particle obeys $\ddot{x} = \omega_b^2 x - \gamma \dot{x}$, and its solutions grow as $e^{\lambda_+ t}$: $\lambda_+$ is the rate at which a damped particle slides off the barrier, and $\omega_b$ is the same rate without friction. The two limits are

$$
\gamma \ll \omega_b:\quad \lambda_+ \to \omega_b,\quad k \to k_{\rm TST}
\qquad\qquad
\gamma \gg \omega_b:\quad \lambda_+ \to \frac{\omega_b^2}{\gamma},\quad k \to \frac{\omega_0\, \omega_b}{2\pi\gamma}\, e^{-\beta \Delta U} .
$$

At $\gamma = 3 = \tfrac{3}{2}\omega_b$ the formula gives $\kappa = \tfrac{1}{2}$, the black line of the Arrhenius figure. The simulation sits about 10% below it, the same high-barrier correction as in the first-passage time.

### Weak friction: energy diffusion

According to the formula above the rate approaches the TST limit as $\gamma \to 0$. That cannot be right. With no friction at all the particle moves at constant energy: one that starts in a well below the barrier energy never escapes, and one above it flies back and forth over the barrier forever and never settles. A reaction needs the bath twice, to **activate** the particle and to **deactivate** it on the other side.

At weak friction the slow step is the supply of energy. A particle moving in the well at an energy near the barrier top loses an energy $\gamma I_b$ per oscillation, where $I_b = \oint p\, dx$ is the action of the orbit at the barrier energy; the bath returns energy in random amounts of comparable size. When $\gamma I_b \ll k_B T$ the energy performs a slow random walk, and the population of states just below the barrier top, from which TST assumes the reactive flux is drawn, is depleted faster than the bath can refill it. Kramers treated this regime as diffusion along the energy axis and found a rate proportional to the friction,

$$
k \sim \frac{\gamma\, I_b}{k_B T}\; k_{\rm TST} \qquad (\gamma\, I_b \ll k_B T),
$$

up to a numerical factor of order one that depends on the shape of the potential. In a symmetric double well a particle with energy just above the barrier visits both wells and is equally likely to be trapped in either, which halves the rate. For the double well of this page $I_b = \tfrac{8}{3}\sqrt{m\,\Delta U}\,a$.

### The Kramers turnover

Fix the temperature at $\Delta U = 4\,k_B T$ and vary the friction over four decades.

```{code-cell} python
:tags: [hide-input]
kBT = 0.25
gammas = np.array([0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0])
k_weak = 0.5 * gammas * (8 / 3) / kBT * k_tst(kBT)                    # Kramers' weak-friction estimate, halved
k_guess = 0.7 * np.minimum(k_weak, kappa_kramers(gammas) * k_tst(kBT))
k_g = np.array([measure_rate(kBT, g, min(0.04, 0.2 / g), 350 if (g < 0.01 or g > 10) else 800, seed=11, k_guess=kg)
                for g, kg in zip(gammas, k_guess)])

kappa_sim = k_g[:, 0] / k_tst(kBT)
print('gamma / omega_b     :', gammas / wb)
print('k_sim / k_TST       :', np.round(kappa_sim, 3))
print('k_sim / k_Kramers   :', np.round(kappa_sim / kappa_kramers(gammas), 3))
print('k_sim / weak-friction estimate at the three smallest gamma:', np.round(k_g[:3, 0] / k_weak[:3], 2))
```

```{code-cell} python
:tags: [hide-input]
# fig: rt_turnover
# The Kramers turnover: transmission coefficient against friction over four decades
g_grid = np.logspace(-3, 2, 300)
fig, ax = plt.subplots(figsize=(7.6, 4.3))
ax.axhline(1, color='crimson', lw=1.8, label='TST (no recrossing)')
ax.loglog(g_grid / wb, kappa_kramers(g_grid), 'k-', lw=1.8, label=r'Kramers, moderate to strong friction: $\lambda_+ / \omega_b$')
ax.loglog(g_grid[g_grid > 2.5] / wb, wb / g_grid[g_grid > 2.5], ':', color='k', lw=1.4, label=r'overdamped limit: $\omega_b / \gamma$')
g_low = g_grid[g_grid < 0.2]
ax.loglog(g_low / wb, kappa_sim[0] * g_low / gammas[0], '--', color='darkorange', lw=1.6, label=r'energy diffusion: $k \propto \gamma$ (guide through the first point)')
ax.errorbar(gammas / wb, kappa_sim, yerr=k_g[:, 1] / k_tst(kBT), fmt='o', ms=6.5, color='steelblue', capsize=2, label='simulation', zorder=5)
ax.text(0.004, 0.0052, 'energy diffusion\nactivation is slow', fontsize=9, ha='center', color='0.3')
ax.text(8, 0.0052, 'spatial diffusion\ncrossing is slow', fontsize=9, ha='center', color='0.3')
ax.set(xlabel=r'friction $\gamma / \omega_b$', ylabel=r'$\kappa = k / k_{\rm TST}$', xlim=(8e-4, 40), ylim=(3e-3, 2.2),
       title=r'Kramers turnover at $\Delta U = 4\,k_B T$')
ax.legend(fontsize=8, loc='lower center')
ax.grid(True, which='both', ls=':', alpha=0.4)
fig.tight_layout()
plt.show()
```

The rate is not a monotonic function of the friction.

- **Weak friction** (left): the rate grows in proportion to $\gamma$. More coupling to the bath means faster activation.
- **Strong friction** (right): the rate falls as $1/\gamma$. More coupling means slower diffusion across the barrier top.
- **In between** the rate passes through a maximum, the **Kramers turnover**, near $\gamma \approx \omega_b / 2$. Even there $\kappa$ is only about 0.7: TST is a ceiling that the true rate approaches and never reaches.

The formula for moderate to strong friction describes the right half of the curve within the 10% high-barrier correction. On the left the simulation has the predicted slope, and lies about a quarter below the weak-friction estimate with the factor of one half; that estimate is again a high-barrier limit, and its corrections decay slowly. No simple formula covers the turnover region itself; connecting the two branches took until the 1980s.

One caution about the measurement. At weak friction a particle with energy above the barrier crosses $x = 0$ many times before the bath traps it, so the hop count depends on the energy threshold used to assign the particle to a well. Half the barrier reproduces the rate obtained from the relaxation of an ensemble; a threshold near the barrier top overcounts by more than a factor of two.

For a chemist the turnover has a practical reading. Friction is the coupling to the solvent. Most reactions in liquids are on the strong-coupling side, where a more viscous solvent slows the reaction, and reactions of small molecules in dilute gases are on the weak-coupling side, where more collisions speed it up (the pressure dependence of unimolecular reactions).

## Why rates are hard to simulate

The rate constant is a product of a prefactor of molecular size and an exponentially small factor:

$$
\frac{1}{k} \approx \frac{1}{\kappa} \cdot \frac{2\pi}{\omega_0} \cdot e^{\beta \Delta U} .
$$

A [molecular dynamics](../5_fluids/Intro2MD.md) trajectory must resolve the vibrations, so its time step is a small fraction of $2\pi / \omega_0$, and it must wait $e^{\beta \Delta U}$ vibrations for one event. The table of the Eyring example shows the cost: a 40 kJ/mol barrier needs $10^{9}$ steps per event and a 60 kJ/mol barrier $10^{12}$, and a rate needs many events. The simulation spends nearly all of this time rattling in a well, which is the failure seen in the double well of the molecular dynamics lecture: every local average converges and nothing happens.

The theory of this lecture points to the ways out.

- **Compute the free energy barrier instead of waiting.** The exponential factor is an equilibrium quantity, $e^{-\beta \Delta F^\ddagger}$, the probability of finding the system at the top. Enhanced sampling methods (umbrella sampling, metadynamics) are built to compute it, and the prefactor $\kappa$ then needs only short trajectories started at the top.
- **Use the rates and discard the vibrations.** Once the rate constants between states are known, the long-time dynamics is a random sequence of hops with exponential waiting times. **Kinetic Monte Carlo** simulates exactly that, and reaches seconds or hours.

### Run it live

The widget runs the same Langevin particle in the same double well. At $k_B T = 0.3$ and $\gamma = 1$ the Kramers formula predicts one hop per 80 time units; expect a few more time units than that, about 90, because of the high-barrier correction, and compare with the counter under the trace. Lower the temperature and the hops become exponentially rare. Then sweep the friction at fixed temperature and look for the turnover: hops are rare at very strong friction and, in a different way, at very weak friction, where the particle crosses in bursts, back and forth above the barrier, until it is trapped. The widget counts with position thresholds only, so at weak friction it counts each flight across as a hop; the bursts are the recrossings discussed above.

```{anywidget} ../widgets/langevin_well.mjs
{"kT": 0.3, "gamma": 1}
```

## Takeaways

- **A rate constant exists when crossings are rare.** Motion inside a well is fast, hops are rare and uncorrelated, waiting times are exponential, and populations relax at $k_f + k_b$. The ratio $k_f / k_b = K$ is fixed by thermodynamics.
- **Transition state theory** is equilibrium statistical mechanics: the forward flux through a dividing surface, $k_{\rm TST} = (\omega_0 / 2\pi)\, e^{-\beta \Delta U}$ in one dimension and $(k_B T / h)\, e^{-\Delta G^\ddagger / k_B T}$ in general. It gives the Arrhenius law and a free energy of activation.
- **TST is an upper bound.** Trajectories recross the dividing surface, and the true rate is $\kappa\, k_{\rm TST}$ with $\kappa \le 1$. The transmission coefficient is the dynamical part of the rate.
- **Kramers theory** gives $\kappa$ for a particle in a bath: proportional to $\gamma$ at weak friction (activation is slow), $\lambda_+ / \omega_b$ at moderate friction, and $\omega_b / \gamma$ at strong friction (crossing is diffusive), with a maximum in between.
- **The cost of a rare event is $e^{\beta \Delta U}$.** Brute-force dynamics cannot pay it for chemical barriers; free energy methods and kinetic Monte Carlo exist because of it.

## Problems

1. **Reading an Eyring plot.** A unimolecular rearrangement has $\Delta H^\ddagger = 75$ kJ/mol and $\Delta S^\ddagger = -40$ J/(mol K). (a) Compute the rate constant and the mean waiting time at 300 K and at 330 K. (b) Show that the Arrhenius activation energy, $E_a = -\,d \ln k / d\beta$ per mole, equals $\Delta H^\ddagger + RT$ for the Eyring equation. (c) A second reaction has the same $\Delta H^\ddagger$ and $\Delta S^\ddagger = +40$ J/(mol K). By what factor is it faster, and what does the sign of $\Delta S^\ddagger$ say about the transition state?

2. **Two wells of different width.** Consider an asymmetric double well whose minima A and B have energies $U_A$ and $U_B$ and frequencies $\omega_A$ and $\omega_B$, separated by one barrier of energy $U^\ddagger$. (a) Write the harmonic TST rates $k_f$ and $k_b$. (b) Show that $k_f / k_b$ equals the ratio of the harmonic partition functions of the two wells, and identify the entropy difference between the wells in the result. (c) Multiply both rates by the Kramers factor $\lambda_+ / \omega_b$. Does the equilibrium constant change? Explain in one sentence why it could not.

3. **First-passage times without a barrier.** Use the mean first-passage time formula, with a reflecting wall at $x = 0$ in place of the lower limit $-\infty$. (a) For free diffusion, $U = 0$, show that the mean time to reach $x = L$ from $x = 0$ is $L^2 / 2D$, and connect the result to the mean squared displacement of the [random walk lecture](../1_stats/RandomWalk.md). (b) For a constant uphill force, $U = f x$, compute $\tau$ exactly and show that it grows as $e^{\beta f L}$ when $f L \gg k_B T$. (c) What plays the role of the well and of the barrier frequencies in (b)? Why does the prefactor differ from Kramers' formula?

4. **First passage over a barrier of your choice.** Pick a smooth one-dimensional potential with one well and one barrier that is *not* the quartic double well of this page (for example $U(x) = \Delta U\,[\,3 (x/a)^2 - 2 (x/a)^3\,]$ between a steep wall on the left and an absorbing point beyond the maximum). Write an overdamped Brownian dynamics simulation that measures the mean first-passage time over the barrier for $\Delta U / k_B T = 1, 2, \dots, 6$. Then verify it yourself: (a) evaluate the exact double integral by quadrature and plot simulation against it with error bars; (b) show that the result does not change when the time step is halved; (c) check that the first-passage times are exponentially distributed at the highest barrier and say why they are not at the lowest; (d) add the saddle-point formula and report the barrier height above which it is within 10% of the exact result.

5. **The transmission coefficient from the barrier top.** The reactive flux method computes $\kappa$ without waiting for a rare event. Start many Langevin trajectories at $x = 0$ in the double well of this page, each with a velocity $v_0$ drawn from the Maxwell–Boltzmann distribution, and compute

   $$
   \kappa(t) = \frac{\langle v_0\; \theta[x(t)] \rangle}{\langle v_0\; \theta(v_0) \rangle} .
   $$

   Write the simulation at $\Delta U = 4\,k_B T$. (a) Explain why $\kappa(0^+) = 1$, the TST value, and why $\kappa(t)$ can only decrease from there at short times. (b) For $\gamma = 3$ and $\gamma = 10$ verify that $\kappa(t)$ falls to a plateau within a few time units and that the plateau agrees with $\lambda_+ / \omega_b$ to within about 5%. Why does the plateau itself decay slowly, at the rate $2k$? (c) Repeat for $\gamma = 0.3$ and follow $\kappa(t)$ to $t = 20$. It first settles near $\lambda_+ / \omega_b$, then drops in steps to roughly half of that value. Use the picture of energy diffusion to explain the steps and the final value. (d) Estimate how many time steps the calculation in (b) took, and compare with the cost of obtaining $\kappa$ to the same precision by counting hops.

## References

- H. A. Kramers, *Brownian motion in a field of force and the diffusion model of chemical reactions*, Physica **7**, 284 (1940). [doi:10.1016/S0031-8914(40)90098-2](https://doi.org/10.1016/S0031-8914(40)90098-2)
- H. Eyring, *The activated complex in chemical reactions*, J. Chem. Phys. **3**, 107 (1935).
- P. Hänggi, P. Talkner and M. Borkovec, *Reaction-rate theory: fifty years after Kramers*, Rev. Mod. Phys. **62**, 251 (1990).
- D. Chandler, *Introduction to Modern Statistical Mechanics* (Oxford University Press, 1987), chapter 8.
- R. Zwanzig, *Nonequilibrium Statistical Mechanics* (Oxford University Press, 2001), chapters 4 and 5.
