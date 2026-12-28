---
kernelspec:
  name: python3
  display_name: Python 3
---

# Langevin and Fokker–Planck Equations

[Slides for this lecture](https://dpotoyan.github.io/Statmech4ChemBio/slides/6_kinetics/01_langevin_fp.html)

:::{admonition} **What you will learn**

- How the **diffusion equation** follows from the random walk, and again from Fick's law and the conservation of particles.
- How a **random trajectory** (Langevin equation) and a **deterministic probability density** (Fokker–Planck equation) describe the same Brownian motion.
- The **Smoluchowski equation** as conservation of probability with two currents, **drift** and **diffusion**.
- Why zero current gives the **Boltzmann distribution**, why that is **detailed balance**, and what a steady state with a current looks like.
- The **Ornstein–Uhlenbeck process**, the one case that can be solved exactly, and what it says about a bead in an optical trap.
- How to solve the Fokker–Planck equation numerically, and how its **spectrum of relaxation rates** separates fast motion inside a well from slow barrier crossing.
- Why the **free energy** of a relaxing system can only decrease, and how that statement is the relative entropy of the [entropy page](../1_stats/Entropy.md).

:::

## From the random walk to the diffusion equation

The [random walk lecture](../1_stats/RandomWalk.md) followed a walker that takes a step of length $\ell$ to the left or to the right once every $\tau$, and found that its position after a time $t$ is Gaussian with variance $2Dt$, where $D = \ell^2/2\tau$. That was a statement about the solution. This section finds the equation that the density $p(x, t)$ obeys, twice: from the microscopic steps and from a macroscopic conservation law. The same two routes, with a force added, lead to the Fokker–Planck equation in the rest of the page.

### Chapman–Kolmogorov: summing over the intermediate position

A walker with no memory gets from $x_1$ at time $t_1$ to $x_3$ at time $t_3$ by passing through some position $x_2$ at an intermediate time $t_2$. The two legs are independent, so their probabilities multiply, and the intermediate positions are mutually exclusive, so their contributions add.

:::{figure} ./figs/CK-visual.png
:width: 50%

The transition probability from $x_1$ to $x_3$ is the sum over every intermediate position $x_2$ of the probabilities of the two legs.
:::

:::{important} **Chapman–Kolmogorov equation**

$$
p(x_3, t_3 \mid x_1, t_1) = \int p(x_3, t_3 \mid x_2, t_2)\; p(x_2, t_2 \mid x_1, t_1)\, dx_2
$$

- $p(x_2, t_2 \mid x_1, t_1)$: the **transition probability** density, from the start to the intermediate position.
- The equation is the product rule and the sum rule of probability, applied to a process without memory (a **Markov** process).

:::

The case used most often connects the density at one time to the density a moment later:

$$
p(x, t + \tau) = \int p(x, t + \tau \mid x', t)\; p(x', t)\, dx'.
$$

### The diffusion equation from the random walk

For the random walk the transition probability is simple. A walker can arrive at $x$ only from $x - \ell$ or from $x + \ell$, each with probability $1/2$, so the integral reduces to two terms:

$$
p(x, t + \tau) = \tfrac{1}{2}\, p(x - \ell, t) + \tfrac{1}{2}\, p(x + \ell, t).
$$

When the density changes little over one step, expand the right side in a Taylor series,

$$
p(x \pm \ell, t) = p(x, t) \pm \ell\, \frac{\partial p}{\partial x} + \frac{\ell^2}{2} \frac{\partial^2 p}{\partial x^2} + \dots
$$

The first derivatives cancel, because a step to the left is as likely as a step to the right. What is left is

$$
\frac{p(x, t + \tau) - p(x, t)}{\tau} = \frac{\ell^2}{2\tau}\, \frac{\partial^2 p}{\partial x^2}.
$$

Let the steps become small and frequent, $\ell \to 0$ and $\tau \to 0$, with $D = \ell^2/2\tau$ held fixed.

:::{important} **Diffusion equation**

$$
\frac{\partial p}{\partial t} = D\, \frac{\partial^2 p}{\partial x^2}, \qquad D = \frac{\ell^2}{2\tau}
$$

- The density at $x$ changes at a rate set by its **curvature**: peaks sink and valleys fill.
- The solution for a walker released at $x = 0$ is the Gaussian of the random walk lecture, $p(x, t) = e^{-x^2/4Dt}/\sqrt{4\pi D t}$, as substitution confirms.

:::

### The same equation from Fick's law

The macroscopic route starts from two statements about a density of particles $\rho(x, t)$ and their **flux** $J(x, t)$, the number that crosses a unit area per unit time.

- **Particles are conserved.** The number of particles in a thin slab changes only by the difference between the flux in and the flux out. This is the **continuity equation**, $\partial\rho/\partial t = -\partial J/\partial x$.
- **The flux runs down the gradient.** Random motion carries more particles from the crowded side of a plane than from the empty side, so $J = -D\,\partial\rho/\partial x$. This is **Fick's law**.

Substituting the second into the first gives the diffusion equation again, $\partial\rho/\partial t = D\,\partial^2\rho/\partial x^2$, now for a density of many particles. For independent particles $\rho = N p$, and the two equations are the same. In three dimensions the second derivative becomes the Laplacian, $\partial\rho/\partial t = D\nabla^2\rho$.

## From one trajectory to a probability density

Equilibrium statistical mechanics answers one question: what is the probability of a state once nothing changes any more? It does not say how the system gets there, or how long that takes. This module puts time back in, and the Brownian particle is the place to start.

### The Langevin equation and the fluctuation-dissipation theorem

A particle of mass $m$ in a potential $U(x)$, in contact with a heat bath at temperature $T$, feels three forces: the force of the potential, a friction force that opposes its velocity, and a random force $R(t)$ from the collisions with the molecules of the bath. [Lecture 5.4](../5_fluids/04_MD.md) used this equation as a thermostat for a simulation. Here it is the model of Brownian motion itself.

:::{important} **Langevin equation**

$$
m \ddot{x} = -\frac{dU}{dx} - m \gamma \dot{x} + R(t)
$$

$$
\langle R(t) \rangle = 0, \qquad \langle R(t) R(t') \rangle = 2 m \gamma k_B T \, \delta(t - t')
$$

:::

The friction rate $\gamma$ has units of 1/time: $1/\gamma$ is the time over which the particle forgets its velocity. Many texts write the friction force as $-\zeta \dot{x}$ with a friction coefficient $\zeta = m\gamma$. We use the rate because that is the quantity molecular dynamics programs take as input, in $\mathrm{ps^{-1}}$.

Friction and noise are not independent: both come from the same collisions. The bath forgets a collision almost immediately, so the random force has no memory. The delta function says that the force at one time is independent of the force at any other ([Appendix A3](../appendix/a3_delta_fourier.md)). Its strength, $2m\gamma k_BT$, is fixed by the friction and the temperature. This is the **fluctuation-dissipation theorem**: the random kicks put in exactly the energy that friction takes out, on average, when the particle has the kinetic energy $\tfrac12 k_BT$. The same relation ties diffusion (random spreading) to viscosity (resistance to motion).

:::{admonition} **Derivation of the fluctuation-dissipation theorem**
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

**Step 2: average the square.** The cross term vanishes because $\langle R(s) \rangle = 0$:

$$
\langle v^2(t) \rangle
= v^2(0)\, e^{-2\gamma t}
+ \frac{1}{m^2} \int_0^t \!\! \int_0^t e^{-\gamma (2t - s - s')} \langle R(s) R(s') \rangle \, ds \, ds'
$$

The delta function removes one integral:

$$
\begin{aligned}
\int_0^t \!\! \int_0^t e^{-\gamma (2t - s - s')}\, C\, \delta(s - s') \, ds \, ds'
&= C \int_0^t e^{-2\gamma (t - s)} \, ds \\
&= \frac{C}{2\gamma} \left( 1 - e^{-2\gamma t} \right).
\end{aligned}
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
C = 2 m \gamma k_B T.
$$

The thermostat step of Lecture 5.4 is the same statement for a finite time step: over a time $\Delta t$ the velocity keeps the fraction $e^{-\gamma\Delta t}$ and receives a Gaussian kick of variance $(k_BT/m)(1 - e^{-2\gamma\Delta t})$, which is step 2 with $t = \Delta t$.

:::

### The overdamped Langevin equation

A molecule or a colloidal bead in water forgets its velocity within a time $1/\gamma$ that is far shorter than anything we observe (picoseconds for a small molecule, tens of nanoseconds for a micron-sized bead). On longer time scales the inertial term can be dropped.

:::{important} **Overdamped Langevin equation (Brownian dynamics)**

$$
\dot{x} = -\frac{1}{m\gamma} \frac{dU}{dx} + \sqrt{2D}\; \eta(t), \qquad \langle \eta(t) \eta(t') \rangle = \delta(t - t'), \qquad D = \frac{k_B T}{m \gamma}
$$

:::

The velocity has two parts. The first is the **drift**: the force $-U'(x)$ times the mobility $1/(m\gamma)$. The second is the noise, whose strength is the diffusion coefficient $D$ of the section above. The relation $D = k_B T/(m\gamma)$ between the two is the **Einstein relation**. For now it is inherited from the fluctuation–dissipation theorem; below it will appear a second time, as the condition for reaching the Boltzmann distribution.

Over a short time step $\Delta t$ the noise integrates to a Gaussian random number of variance $2D\Delta t$, which gives the simplest integrator for this equation, the **Euler–Maruyama** scheme:

$$
x_{n+1} = x_n - \frac{U'(x_n)}{m\gamma}\, \Delta t + \sqrt{2 D \Delta t}\; \xi_n, \qquad \xi_n \sim \mathcal{N}(0, 1).
$$

```{code-cell} python
:tags: [hide-input]
import numpy as np
import matplotlib.pyplot as plt

def euler_maruyama(x, force, kBT, dt, n_steps, rng, m_gamma=1.0):
    '''Advance an ensemble of overdamped particles (the array x) by n_steps of size dt.

    force   : function of x that returns -dU/dx
    m_gamma : friction coefficient m*gamma, so that D = kBT / m_gamma
    '''
    D = kBT / m_gamma
    for _ in range(n_steps):
        x = x + force(x) / m_gamma * dt + np.sqrt(2 * D * dt) * rng.standard_normal(x.size)
    return x
```

Throughout this page the units are reduced: $m\gamma = 1$, so that the mobility is 1 and $D = k_B T$.

### An ensemble of trajectories

A single trajectory is one realization of a random process. The object of the theory is the ensemble. Release $N = 10\,000$ independent particles from the same position $x_0 = 2$ in a harmonic trap $U = \tfrac{1}{2}\kappa x^2$ and follow all of them.

```{code-cell} python
:tags: [hide-input]
kappa, kBT, x0 = 1.0, 0.5, 2.0           # trap stiffness, temperature, release point
dt, n_steps, N = 0.01, 500, 10000
rng = np.random.default_rng(1)

x = np.full(N, x0)
traj = [x]
for n in range(n_steps):
    x = euler_maruyama(x, lambda x: -kappa * x, kBT, dt, 1, rng)
    traj.append(x)
traj = np.array(traj)                    # traj[n, i]: particle i after n steps
t_ou = dt * np.arange(n_steps + 1)
```

```{code-cell} python
:tags: [hide-input]
# fig: fp_ensemble
# Left: individual trajectories. Right: the histogram of the whole ensemble at four times.
fig, ax = plt.subplots(ncols=2, figsize=(10.5, 3.6), gridspec_kw={'width_ratios': [1.25, 1]})

ax[0].plot(t_ou, traj[:, :40], color='steelblue', lw=0.5, alpha=0.5)
ax[0].plot(t_ou, traj[:, 40], color='crimson', lw=1.3, label='one trajectory')
ax[0].axhline(0, color='k', lw=0.8, ls=':')
ax[0].set(xlabel='time $t$', ylabel='position $x$', title='40 of the 10 000 trajectories', xlim=(0, 5))
ax[0].legend(fontsize=8, loc='upper right')

bins = np.linspace(-2.5, 3, 111)
for t_show, color in zip([0.05, 0.5, 1.5, 5.0], ['k', 'crimson', 'darkorange', 'steelblue']):
    ax[1].hist(traj[int(round(t_show / dt))], bins=bins, density=True, histtype='stepfilled',
               alpha=0.45, color=color, label=f'$t = {t_show:g}$')
ax[1].set(xlabel='position $x$', ylabel='$p(x, t)$', title='Histogram of the ensemble', xlim=(-2.5, 3), ylim=(0, 2.2))
ax[1].legend(fontsize=8)

fig.tight_layout()
plt.show()
```

No two trajectories agree, and repeating the simulation with another seed changes every one of them. The histogram does not share that randomness. It slides toward the bottom of the trap and broadens in a smooth, reproducible way, and with more particles it becomes smoother still. In the limit $N \to \infty$ it is a deterministic function, the **probability density** $p(x, t)$: the probability of finding the particle between $x$ and $x + dx$ at time $t$ is $p(x, t)\,dx$.

So the same physics has two descriptions. The Langevin equation is a stochastic equation for one trajectory $x(t)$. There must also be a deterministic equation for $p(x, t)$, and that is the **Fokker–Planck equation**.

## The Fokker–Planck equation

### Probability is conserved

Particles are neither created nor destroyed, so the density can change at a point only because probability flows in or out. This is the continuity equation of the first section, with a **probability current** $J(x, t)$ in place of the particle flux:

$$
\frac{\partial p}{\partial t} = -\frac{\partial J}{\partial x}.
$$

Everything specific to Brownian motion goes into the current, and the overdamped Langevin equation tells us what it is. Each of its two terms moves probability.

- **Drift.** The force pushes every particle at $x$ with velocity $-U'(x)/(m\gamma)$. A density $p$ moving with that velocity carries the current $J_{\text{drift}} = -\dfrac{U'(x)}{m\gamma}\, p$.
- **Diffusion.** The noise makes particles spread from where there are many to where there are few. This is Fick's law, $J_{\text{diff}} = -D\, \dfrac{\partial p}{\partial x}$.

:::{important} **Smoluchowski equation (overdamped Fokker–Planck equation)**

$$
\frac{\partial p}{\partial t} = -\frac{\partial J}{\partial x}, \qquad J = \underbrace{-\frac{1}{m\gamma}\frac{dU}{dx}\, p}_{\text{drift}} \; \underbrace{-\; D\, \frac{\partial p}{\partial x}}_{\text{diffusion}}
$$

Written out,

$$
\frac{\partial p}{\partial t} = \frac{\partial}{\partial x}\left[ \frac{1}{m\gamma}\frac{dU}{dx}\, p \right] + D\, \frac{\partial^2 p}{\partial x^2}.
$$

:::

With $U = 0$ this is the diffusion equation. The argument above is physical rather than rigorous; the derivation from the statistics of a short step is in the box below.

:::{admonition} **Derivation from the short-time moments (Kramers–Moyal expansion)**
:class: dropdown

The noise has no memory, so the process is Markov, and the density at $t + \Delta t$ follows from the density at $t$ by the Chapman–Kolmogorov equation of the first section. Let $w(\Delta \mid x)$ be the probability density of a displacement $\Delta$ in the time $\Delta t$, starting from $x$. A particle that arrives at $x$ started at $x - \Delta$:

$$
p(x, t + \Delta t) = \int p(x - \Delta, t)\, w(\Delta \mid x - \Delta)\, d\Delta.
$$

The integrand is a function of $x - \Delta$ in two places. Expand it in a Taylor series around $x$:

$$
p(x - \Delta, t)\, w(\Delta \mid x - \Delta) = \sum_{n=0}^{\infty} \frac{(-\Delta)^n}{n!} \frac{\partial^n}{\partial x^n} \Big[ p(x, t)\, w(\Delta \mid x) \Big].
$$

Integrate over $\Delta$. The $n = 0$ term gives $p(x, t)$ because $w$ is normalized, and the higher terms contain the **moments of the displacement**, $\langle \Delta^n \rangle_x = \int \Delta^n\, w(\Delta \mid x)\, d\Delta$:

$$
p(x, t + \Delta t) - p(x, t) = \sum_{n=1}^{\infty} \frac{(-1)^n}{n!} \frac{\partial^n}{\partial x^n} \Big[ \langle \Delta^n \rangle_x\; p(x, t) \Big].
$$

Now take the moments from the Langevin equation. Over a short step,

$$
\Delta = -\frac{U'(x)}{m\gamma}\, \Delta t + \sqrt{2 D \Delta t}\; \xi, \qquad \xi \sim \mathcal{N}(0, 1),
$$

so that

$$
\langle \Delta \rangle_x = -\frac{U'(x)}{m\gamma}\, \Delta t, \qquad \langle \Delta^2 \rangle_x = 2 D\, \Delta t + \mathcal{O}(\Delta t^2), \qquad \langle \Delta^n \rangle_x = \mathcal{O}(\Delta t^2) \ \text{ for } n \ge 3.
$$

Only the first two moments are of first order in $\Delta t$. Divide by $\Delta t$ and let $\Delta t \to 0$:

$$
\frac{\partial p}{\partial t} = -\frac{\partial}{\partial x}\left[ -\frac{U'(x)}{m\gamma}\, p \right] + \frac{1}{2} \frac{\partial^2}{\partial x^2} \Big[ 2 D\, p \Big],
$$

which is the Smoluchowski equation. The first moment per unit time is the drift and half the second moment per unit time is the diffusion coefficient. The series stops after two terms because the noise is Gaussian and has no memory. Here $D$ does not depend on $x$; when it does, the meaning of the noise term needs more care (the Itô and Stratonovich conventions), which we do not need.

:::

### With inertia: the Klein–Kramers equation

The full Langevin equation, with the inertial term, describes a point $(x, v)$ in phase space, and the density $P(x, v, t)$ obeys the **Klein–Kramers equation**, stated here without derivation:

$$
\frac{\partial P}{\partial t} = \underbrace{-v \frac{\partial P}{\partial x} + \frac{1}{m}\frac{dU}{dx} \frac{\partial P}{\partial v}}_{\text{Newton's equations}} \; + \; \underbrace{\gamma \frac{\partial}{\partial v}\big( v P \big) + \frac{\gamma k_B T}{m} \frac{\partial^2 P}{\partial v^2}}_{\text{friction and noise}}.
$$

The first two terms move the density along the trajectories of Newton's equations, and the last two are a Fokker–Planck equation for the velocity alone. Its stationary solution is the canonical distribution $P \propto e^{-\beta (m v^2/2 + U)}$, and when $\gamma$ is large it reduces to the Smoluchowski equation for $p(x, t) = \int P\, dv$. The rest of this page stays in the overdamped limit.

## Equilibrium is zero current

### The Boltzmann distribution

A stationary density has $\partial p/\partial t = 0$, so the current is the same at every $x$. If the particle is confined, no probability flows at $x \to \pm\infty$, and a current that is constant and vanishes somewhere vanishes everywhere. Setting $J = 0$,

$$
D\, \frac{dp}{dx} = -\frac{1}{m\gamma} \frac{dU}{dx}\, p \qquad \Longrightarrow \qquad p_{\text{eq}}(x) \propto \exp\left[ -\frac{U(x)}{m \gamma D} \right].
$$

This is the Boltzmann distribution $e^{-U/k_B T}$ if and only if $D = k_B T/(m\gamma)$. The Einstein relation is therefore not an extra assumption: it is what the mobility and the diffusion coefficient must satisfy for the particle to equilibrate at temperature $T$. With it, the current takes a compact form that is used again and again:

$$
J = -D\, e^{-\beta U} \frac{\partial}{\partial x} \Big( e^{\beta U} p \Big).
$$

The current vanishes exactly when $e^{\beta U} p$ is constant, which is the Boltzmann distribution.

:::{important} **Equilibrium**

$$
J(x) = 0 \ \text{ for all } x \qquad \Longleftrightarrow \qquad p_{\text{eq}}(x) = \frac{e^{-\beta U(x)}}{Z}
$$

:::

### Zero current is detailed balance

Equilibrium is not the absence of motion. Drift keeps pushing probability downhill, toward the minimum of $U$, and diffusion keeps spreading it back uphill. At equilibrium the two currents are equal and opposite **at every point**.

```{code-cell} python
:tags: [hide-input]
# fig: fp_current
# Drift and diffusion currents in a harmonic trap: during relaxation and at equilibrium
kappa_c, kBT_c, x0_c = 1.0, 0.5, 2.0
x_grid = np.linspace(-3, 4, 500)

def gauss_density(u, mean, var):
    return np.exp(-(u - mean)**2 / (2 * var)) / np.sqrt(2 * np.pi * var)

fig, ax = plt.subplots(ncols=2, figsize=(10.5, 3.6), sharey=True)
panels = [(x0_c * np.exp(-0.5), kBT_c / kappa_c * (1 - np.exp(-1.0)), 'Relaxing ($t = 0.5\\,\\tau$): a net current'),
          (0.0, kBT_c / kappa_c, 'Equilibrium: the currents cancel')]
for a, (mean, var, title) in zip(ax, panels):
    p = gauss_density(x_grid, mean, var)
    J_drift = -kappa_c * x_grid * p                         # mobility 1
    J_diff = kBT_c * (x_grid - mean) / var * p              # -D dp/dx for a Gaussian
    a.fill_between(x_grid, 0, p, color='0.85', label='$p(x, t)$')
    a.plot(x_grid, J_drift, color='steelblue', lw=1.8, label='drift current')
    a.plot(x_grid, J_diff, color='darkorange', lw=1.8, label='diffusion current')
    a.plot(x_grid, J_drift + J_diff, 'k--', lw=1.8, label='total current $J$')
    a.axhline(0, color='k', lw=0.6)
    a.set(xlabel='position $x$', title=title, xlim=(-2.5, 3.5))
ax[0].set_ylabel('current, density')
ax[0].legend(fontsize=8, loc='upper left')

fig.tight_layout()
plt.show()
```

In the left panel the cloud of particles is still on its way to the center of the trap. The drift current is negative everywhere under the cloud (particles move left), diffusion carries probability outward from the peak in both directions, and the sum is a net current to the left. In the right panel the cloud has arrived. Drift now points inward on both sides and diffusion outward, and they cancel at every $x$, not just on average.

This pointwise cancellation is **detailed balance**, the condition that the [Metropolis algorithm](../4_ising/02_MCMC.md) was built to satisfy. There, the flow of probability from state $i$ to state $j$ equals the reverse flow, $p_i\, w_{i \to j} = p_j\, w_{j \to i}$, for every pair of states. Here the states are neighboring positions $x$ and $x + dx$, and the net flow between them is the current $J(x)$. Brownian motion in a potential and a Metropolis chain are two Markov processes with the same stationary distribution for the same reason.

There is a second way to read the current, closer to chemistry. Define a local chemical potential $\mu(x, t) = U(x) + k_B T \ln p(x, t)$. Then

$$
J = -\frac{p}{m\gamma} \frac{\partial \mu}{\partial x}.
$$

Probability flows down the gradient of the chemical potential with mobility $1/(m\gamma)$, and equilibrium is a uniform chemical potential.

### A steady state that is not equilibrium

Stationary and equilibrium are not the same thing. In an unbounded or confined geometry the only stationary state has $J = 0$. On a **ring** a constant current can flow forever.

Put the particle on a circle of circumference $L = 2\pi$ with the periodic potential $U(x) = U_0 \cos x$, and add a constant force $f$ that pushes it around the ring (a colloidal bead dragged around a circular trap, or a simple model of a molecular motor stepping along a periodic track). The total force $f - U'(x)$ is not the derivative of any periodic potential: going once around the ring, the force does the work $fL$. The current is

$$
J = \frac{f - U'(x)}{m\gamma}\, p - D\, \frac{\partial p}{\partial x},
$$

and a stationary density needs only $J = \text{constant}$. To find it we solve the Fokker–Planck equation numerically. The method is explained in the [next section](#fp-numerics); here are its results next to a Langevin simulation.

```{code-cell} python
:tags: [hide-input]
def fp_generator(U, kBT, h, m_gamma=1.0, f=0.0, periodic=False):
    '''Rate matrix L of the Smoluchowski equation on a grid of spacing h: dP/dt = L P.

    P[i] is the probability of grid point i. A particle hops to a nearest neighbor with a rate
    that satisfies detailed balance for the potential U (an array) plus a constant force f.
    '''
    D = kBT / m_gamma
    dU = U[1:] - U[:-1] - f * h                                # energy change of a hop to the right
    L = np.diag(D / h**2 * np.exp(-dU / (2 * kBT)), -1)        # L[i+1, i]: rate of the hop i -> i+1
    L += np.diag(D / h**2 * np.exp(+dU / (2 * kBT)), +1)       # L[i, i+1]: rate of the hop i+1 -> i
    if periodic:                                               # the last point is a neighbor of the first
        dU_ring = U[0] - U[-1] - f * h
        L[0, -1] = D / h**2 * np.exp(-dU_ring / (2 * kBT))
        L[-1, 0] = D / h**2 * np.exp(+dU_ring / (2 * kBT))
    L -= np.diag(L.sum(axis=0))                                # each column sums to zero: probability is conserved
    return L

def steady_state(L):
    '''The normalized solution of L P = 0.'''
    A = L.copy()
    A[-1, :] = 1.0                                             # replace one equation by sum(P) = 1
    b = np.zeros(len(L)); b[-1] = 1.0
    return np.linalg.solve(A, b)
```

```{code-cell} python
:tags: [hide-input]
U0, kBT_ring, n_ring = 1.0, 0.5, 200
h_ring = 2 * np.pi / n_ring
x_ring = h_ring * np.arange(n_ring)
U_ring = U0 * np.cos(x_ring)

def ring_velocity(f):
    '''Stationary density and mean velocity <v> = J L on the ring, from the rate matrix.'''
    L = fp_generator(U_ring, kBT_ring, h_ring, f=f, periodic=True)
    P = steady_state(L)
    J = L[1, 0] * P[0] - L[0, 1] * P[1]                        # net flow through one bond: the same for all bonds
    return P / h_ring, J * 2 * np.pi

# Langevin simulation of the same ring: 2000 particles for each force
f_sim = np.array([0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0])
rng = np.random.default_rng(2)
dt_ring, N_ring, bins_ring = 0.01, 2000, np.linspace(0, 2 * np.pi, 41)
v_sim, hist_ring = [], {}
for f in f_sim:
    force = lambda x, f=f: U0 * np.sin(x) + f                  # -dU/dx + f
    x = euler_maruyama(rng.uniform(0, 2 * np.pi, N_ring), force, kBT_ring, dt_ring, 2000, rng)   # reach the steady state
    x_start, counts = x.copy(), np.zeros(len(bins_ring) - 1)
    for seg in range(80):                                      # 80 time units, sampled once per time unit
        x = euler_maruyama(x, force, kBT_ring, dt_ring, 100, rng)
        counts += np.histogram(x % (2 * np.pi), bins=bins_ring)[0]
    v_sim.append(np.mean(x - x_start) / 80.0)
    hist_ring[f] = counts / counts.sum() / (bins_ring[1] - bins_ring[0])
v_sim = np.array(v_sim)
```

```{code-cell} python
:tags: [hide-input]
# fig: fp_ring
# Driven particle on a ring: stationary density and mean velocity against the driving force
fig, ax = plt.subplots(ncols=2, figsize=(10.5, 3.7))

centers = 0.5 * (bins_ring[1:] + bins_ring[:-1])
for f, color in zip([0.0, 0.75, 2.0], ['k', 'crimson', 'steelblue']):
    p_ss, v = ring_velocity(f)
    ax[0].plot(x_ring, p_ss, color=color, lw=1.8, label=f'$f = {f:g}$')
    ax[0].plot(centers, hist_ring[f], 'o', color=color, ms=3.5, alpha=0.7)
ax[0].plot(x_ring, 0.03 * U_ring + 0.05, color='0.6', lw=1, ls=':', label='$U(x)$, not to scale')
ax[0].set(xlabel='position on the ring $x$', ylabel='stationary density $p_{ss}(x)$',
          title='Lines: Fokker–Planck. Points: Langevin', xlim=(0, 2 * np.pi), ylim=(0, 0.75))
ax[0].set_xticks([0, np.pi, 2 * np.pi], ['0', r'$\pi$', r'$2\pi$'])
ax[0].legend(fontsize=8)

f_line = np.linspace(0, 3, 121)
ax[1].plot(f_line, [ring_velocity(f)[1] for f in f_line], color='crimson', lw=1.8, label='Fokker–Planck')
ax[1].plot(f_sim, v_sim, 'o', color='k', ms=5, label='Langevin simulation')
ax[1].plot(f_line, f_line, 'k--', lw=1, label=r'no potential: $f/m\gamma$')
f_det = np.linspace(U0, 3, 200)
ax[1].plot(f_det, np.sqrt(f_det**2 - U0**2), color='steelblue', lw=1.2, ls=':', label=r'no noise: $\sqrt{f^2 - U_0^2}/m\gamma$')
ax[1].set(xlabel='driving force $f$', ylabel=r'mean velocity $\langle v \rangle = J L$',
          title='A steady current', xlim=(0, 3), ylim=(0, 3))
ax[1].legend(fontsize=8)

fig.tight_layout()
plt.show()

print('    f    <v> Fokker-Planck   <v> Langevin')
for f, v in zip(f_sim, v_sim):
    print(f'{f:5.2f} {ring_velocity(f)[1]:14.4f} {v:16.4f}')
```

At $f = 0$ the stationary density is the Boltzmann distribution, peaked at the minimum of the potential at $x = \pi$, and there is no current. With $f > 0$ three things change.

- **The density is no longer Boltzmann.** It is pushed against the uphill side of the well, and no choice of potential on the ring reproduces it as $e^{-\beta U}$.
- **A current flows.** The mean velocity $\langle v \rangle = JL$ is positive for any $f > 0$. Without noise the particle would be stuck in a minimum until $f$ exceeds the largest slope $U_0$ of the potential; thermal noise lets it hop over the barriers below that threshold. At large force the potential stops mattering and $\langle v \rangle \to f/(m\gamma)$.
- **Heat is dissipated.** The force does work on the particle at the rate $f \langle v \rangle > 0$, and friction hands that energy to the bath. Nothing in the state of the particle changes with time, yet entropy is produced continuously.

This is a **non-equilibrium steady state**: stationary, but with broken detailed balance. Detailed balance fails because a loop exists around which the force does net work. The last lecture of the module, on [fluctuation theorems](04_fluctuation_theorems.md), makes the link between currents and entropy production quantitative.

## The Ornstein–Uhlenbeck process

The harmonic trap $U = \tfrac{1}{2} \kappa x^2$ is the one potential for which the Fokker–Planck equation can be solved in closed form. The overdamped Langevin equation is linear,

$$
\dot{x} = -\frac{x}{\tau} + \sqrt{2D}\, \eta(t), \qquad \tau = \frac{m\gamma}{\kappa},
$$

and it defines the **Ornstein–Uhlenbeck (OU) process**. The only time scale is the relaxation time $\tau$: friction over stiffness.

Because the equation is linear in $x$ and the noise is Gaussian, $x(t)$ is a sum of Gaussian random numbers and is itself Gaussian at every time. A Gaussian is fixed by its mean and variance, and both follow from the formal solution $x(t) = x_0 e^{-t/\tau} + \sqrt{2D} \int_0^t e^{-(t - s)/\tau} \eta(s)\, ds$, by the same steps as the derivation of the fluctuation–dissipation theorem on the [molecular dynamics page](../5_fluids/04_MD.md).

:::{important} **Ornstein–Uhlenbeck solution**

Released from $x_0$ at $t = 0$:

$$
\langle x(t) \rangle = x_0\, e^{-t/\tau}, \qquad \sigma^2(t) = \frac{k_B T}{\kappa} \left( 1 - e^{-2t/\tau} \right), \qquad p(x, t) = \frac{1}{\sqrt{2\pi \sigma^2(t)}} \exp\left[ -\frac{\big(x - \langle x(t) \rangle\big)^2}{2 \sigma^2(t)} \right]
$$

:::

- The **mean** follows the deterministic equation $\dot{x} = -x/\tau$: on average the noise does nothing.
- The **variance** starts as free diffusion, $\sigma^2 \approx 2Dt$ for $t \ll \tau$ (the particle has not yet felt the trap), and saturates at the equipartition value $k_B T/\kappa$.
- The variance relaxes at the rate $2/\tau$, twice as fast as the mean.
- As $t \to \infty$ the memory of $x_0$ is lost and $p$ becomes the Boltzmann distribution of the trap.

The ensemble simulated at the top of the page is this process with $\tau = 1$, so the formulas can be checked directly.

```{code-cell} python
:tags: [hide-input]
# fig: fp_ou
# Ornstein-Uhlenbeck process: ensemble mean, variance and histograms against the exact solution
tau = 1.0 / kappa                                    # m*gamma = 1
fig, ax = plt.subplots(ncols=3, figsize=(12.5, 3.5))

every = 20
ax[0].plot(t_ou[::every], traj.mean(axis=1)[::every], 'o', ms=4, color='steelblue', label='ensemble')
ax[0].plot(t_ou, x0 * np.exp(-t_ou / tau), 'k-', lw=1.5, label=r'$x_0\, e^{-t/\tau}$')
ax[0].set(xlabel=r'time $t/\tau$', ylabel=r'$\langle x \rangle$', title='Mean')
ax[0].legend(fontsize=8)

ax[1].plot(t_ou[::every], traj.var(axis=1)[::every], 'o', ms=4, color='steelblue', label='ensemble')
ax[1].plot(t_ou, kBT / kappa * (1 - np.exp(-2 * t_ou / tau)), 'k-', lw=1.5, label=r'$(k_BT/\kappa)(1 - e^{-2t/\tau})$')
ax[1].plot(t_ou[:26], 2 * kBT * t_ou[:26], color='crimson', lw=1.2, ls='--', label='free diffusion, $2Dt$')
ax[1].axhline(kBT / kappa, color='k', lw=0.8, ls=':')
ax[1].set(xlabel=r'time $t/\tau$', ylabel=r'$\sigma^2$', title='Variance')
ax[1].legend(fontsize=8, loc='lower right')

x_grid = np.linspace(-2.5, 3, 400)
bins = np.linspace(-2.5, 3, 111)
for t_show, color in zip([0.05, 0.5, 1.5, 5.0], ['k', 'crimson', 'darkorange', 'steelblue']):
    mean, var = x0 * np.exp(-t_show / tau), kBT / kappa * (1 - np.exp(-2 * t_show / tau))
    ax[2].hist(traj[int(round(t_show / dt))], bins=bins, density=True, histtype='stepfilled', alpha=0.4, color=color)
    ax[2].plot(x_grid, gauss_density(x_grid, mean, var), color=color, lw=1.5, label=f'$t = {t_show:g}\\,\\tau$')
ax[2].set(xlabel='position $x$', ylabel='$p(x, t)$', title='Histograms and exact Gaussians', xlim=(-2.5, 3), ylim=(0, 2.2))
ax[2].legend(fontsize=8)

fig.tight_layout()
plt.show()
```

:::{admonition} **Example: a bead in an optical trap**
:class: tip

A polystyrene bead of radius $a = 0.5\ \mu\text{m}$ is held in water at 298 K by an optical trap of stiffness $\kappa = 0.05\ \text{pN/nm}$ (an illustrative value). How far does it wander, and how fast does it forget where it was?

**Friction.** Stokes' law gives the friction coefficient, with the viscosity of water $\eta = 0.89\ \text{mPa}\,\text{s}$:

$$
m\gamma = 6 \pi \eta a = 6\pi\, (0.89 \times 10^{-3}\ \text{Pa}\,\text{s})(0.5 \times 10^{-6}\ \text{m}) = 8.4 \times 10^{-9}\ \text{kg/s}.
$$

**Diffusion coefficient.** With $k_B T = 4.11 \times 10^{-21}\ \text{J}$,

$$
D = \frac{k_B T}{m\gamma} = 4.9 \times 10^{-13}\ \text{m}^2/\text{s} = 0.49\ \mu\text{m}^2/\text{s}.
$$

**Relaxation time.** With $\kappa = 5 \times 10^{-5}\ \text{N/m}$,

$$
\tau = \frac{m\gamma}{\kappa} = 1.7 \times 10^{-4}\ \text{s} = 0.17\ \text{ms}.
$$

**Width of the distribution.** From equipartition,

$$
\sqrt{\langle x^2 \rangle} = \sqrt{\frac{k_B T}{\kappa}} = 9.1\ \text{nm}.
$$

The bead explores a region about 9 nm wide and loses the memory of its position in a fraction of a millisecond, so resolving the relaxation takes a detector that samples faster than about 10 kHz. Measuring $\langle x^2 \rangle$ and using $\kappa = k_B T/\langle x^2 \rangle$ is a standard way to calibrate a trap. Was the overdamped limit justified? The mass of the bead is $5.5 \times 10^{-16}\ \text{kg}$ (density $1.05\ \text{g/cm}^3$), so the velocity relaxes in $1/\gamma = m/(m\gamma) = 66\ \text{ns}$, more than a thousand times faster than $\tau$.

:::

(fp-numerics)=
## Solving the Fokker–Planck equation numerically

### The Fokker–Planck equation as a hopping process

For any potential other than the harmonic one we need a numerical method. A good one comes from reading the equation as a statement about hops. Put the particle on a grid of points $x_i$ with spacing $h$, let $P_i(t)$ be the probability of point $i$, and allow hops to nearest neighbors only:

$$
\frac{dP_i}{dt} = \sum_{j = i \pm 1} \Big[ k_{j \to i}\, P_j - k_{i \to j}\, P_i \Big], \qquad k_{i \to i \pm 1} = \frac{D}{h^2} \exp\left[ -\frac{U_{i \pm 1} - U_i}{2 k_B T} \right].
$$

This is a **master equation**, the same object that the [Monte Carlo page](../4_ising/02_MCMC.md) used for a Markov chain, now in continuous time. Two properties make these rates the right choice.

- **Free diffusion.** With $U = 0$ every hop has the rate $D/h^2$, and the master equation is the finite-difference form of the diffusion equation.
- **Detailed balance.** The forward and backward rates of every bond obey $k_{i \to j}/k_{j \to i} = e^{-\beta (U_j - U_i)}$. The stationary solution is therefore the Boltzmann distribution on the grid, exactly, for any spacing $h$.

Expanding the rates to first order in $h$ recovers the drift and diffusion currents, so as $h \to 0$ the master equation becomes the Smoluchowski equation. Collecting the rates gives the rate matrix $\mathbf{L}$ with $d\mathbf{P}/dt = \mathbf{L}\mathbf{P}$, the same construction as for the ring above.

A linear equation with a constant matrix is solved by its eigenvectors. If $\mathbf{L}\, \mathbf{r}_k = -\lambda_k\, \mathbf{r}_k$, then

$$
\mathbf{P}(t) = \sum_k c_k\, e^{-\lambda_k t}\, \mathbf{r}_k,
$$

with coefficients $c_k$ set by the initial condition. Each eigenvector is a **relaxation mode** that decays at its own rate $\lambda_k$. Detailed balance guarantees that the rates are real and non-negative: the matrix $\mathbf{L}$ becomes symmetric after rescaling by $\sqrt{p_{\text{eq}}}$, which is also the numerically stable way to diagonalize it.

```{code-cell} python
:tags: [hide-input]
def fp_modes(L, P_eq):
    '''Relaxation rates and modes of a rate matrix L that satisfies detailed balance with P_eq.

    Returns the rates lambda_k in increasing order, the modes r_k (columns of R) and the
    vectors l_k (columns of Lv) that project an initial condition onto the modes: c_k = l_k . P(0).
    '''
    s = np.sqrt(P_eq)
    lam, Q = np.linalg.eigh(L * s[None, :] / s[:, None])       # symmetric form of L
    order = np.argsort(-lam)
    return -lam[order], s[:, None] * Q[:, order], Q[:, order] / s[:, None]

def fp_propagate(P0, t, rates, R, Lv):
    '''The probabilities at time t, starting from P0.'''
    return R @ (np.exp(-rates * t) * (Lv.T @ P0))
```

### Double well: ensemble against Fokker–Planck

The test case is the double well of the molecular dynamics page, in the reduced form used by its widget:

$$
U(x) = (x^2 - 1)^2,
$$

with minima at $x = \pm 1$ and a barrier of height 1 at $x = 0$. The temperature is $k_B T = 0.25$, so the barrier is $4\, k_B T$, and all particles start on the outer slope of the left well at $x_0 = -1.5$.

```{code-cell} python
:tags: [hide-input]
def U_dw(x): return (x**2 - 1)**2
def F_dw(x): return -4 * x * (x**2 - 1)

kBT, x0 = 0.25, -1.5

# Fokker-Planck on a grid
x_fp = np.linspace(-2, 2, 401)
h = x_fp[1] - x_fp[0]
P_eq = np.exp(-U_dw(x_fp) / kBT); P_eq /= P_eq.sum()
rates, R, Lv = fp_modes(fp_generator(U_dw(x_fp), kBT, h), P_eq)
P0 = np.zeros(len(x_fp)); P0[np.argmin(np.abs(x_fp - x0))] = 1.0

# Langevin ensemble, observed at times spaced evenly on a logarithmic axis
N, dt = 20000, 0.005
t_snap = [0.05, 0.5, 10.0, 100.0]
n_obs = np.unique(np.round(np.concatenate([np.geomspace(0.01, 150, 36), t_snap]) / dt).astype(int))
t_obs = n_obs * dt
bins_dw = np.linspace(-2, 2, 81)

rng = np.random.default_rng(3)
x, n_now, counts_dw = np.full(N, x0), 0, []
for n in n_obs:
    x = euler_maruyama(x, F_dw, kBT, dt, n - n_now, rng)
    n_now = n
    counts_dw.append(np.histogram(x, bins=bins_dw)[0])
counts_dw = np.array(counts_dw)          # counts_dw[k]: histogram of the ensemble at t_obs[k]
mean_sim = (counts_dw * 0.5 * (bins_dw[1:] + bins_dw[:-1])).sum(axis=1) / N
right_sim = counts_dw[:, 40:].sum(axis=1) / N                  # fraction of particles with x > 0

print(f'slowest relaxation rates: lambda_1 = {rates[1]:.4f}, lambda_2 = {rates[2]:.3f}, lambda_3 = {rates[3]:.3f}')
```

```{code-cell} python
:tags: [hide-input]
# fig: fp_double_well
# Double well: histograms of the Langevin ensemble against the solution of the Fokker-Planck equation
fig, ax = plt.subplots(ncols=4, figsize=(13, 3.3), sharey=True)
centers_dw = 0.5 * (bins_dw[1:] + bins_dw[:-1])
width = bins_dw[1] - bins_dw[0]
for a, t_show in zip(ax, t_snap):
    k = np.argmin(np.abs(t_obs - t_show))
    a.bar(centers_dw, counts_dw[k] / N / width, width=width, color='steelblue', alpha=0.55, label='Langevin ensemble')
    a.plot(x_fp, fp_propagate(P0, t_show, rates, R, Lv) / h, color='crimson', lw=1.6, label='Fokker–Planck')
    a.plot(x_fp, P_eq / h, 'k:', lw=1.2, label='Boltzmann')
    a.plot(x_fp, 0.35 * U_dw(x_fp), color='0.6', lw=1)
    a.set(xlabel='position $x$', title=f'$t = {t_show:g}$', xlim=(-2, 2), ylim=(0, 3.7))
ax[0].set_ylabel('$p(x, t)$')
ax[3].legend(fontsize=8, loc='upper center')
ax[3].text(0, 0.45, '$U(x)$', color='0.4', fontsize=8, ha='center')

fig.tight_layout()
plt.show()
```

The histograms of 20 000 random trajectories and the solution of a deterministic equation agree at every time, which is the claim of this page in one figure. The relaxation has two stages. By $t = 0.5$ the particles have slid into the left well and taken up the local Boltzmann shape, as if the right well did not exist. Filling the right well takes a hundred times longer.

### Two time scales

Two numbers summarize the ensemble: the mean position and the fraction of particles in the right well.

```{code-cell} python
:tags: [hide-input]
# fig: fp_timescales
# Mean position and right-well population against time: fast relaxation in the well, slow exchange between wells
t_line = np.geomspace(0.008, 200, 300)
P_line = np.array([fp_propagate(P0, t, rates, R, Lv) for t in t_line])
mean_fp = P_line @ x_fp

fig, ax = plt.subplots(ncols=2, figsize=(10.5, 3.6))
ax[0].semilogx(t_obs, mean_sim, 'o', ms=4.5, color='steelblue', label='Langevin ensemble')
ax[0].semilogx(t_line, mean_fp, color='crimson', lw=1.6, label='Fokker–Planck')
ax[0].axhline(0, color='k', lw=0.8, ls=':')
ax[0].annotate('slide into\nthe left well', xy=(0.07, -1.2), xytext=(0.012, -0.72), fontsize=8.5,
               arrowprops=dict(arrowstyle='->', color='0.3'))
ax[0].annotate('cross the barrier', xy=(25, -0.45), xytext=(0.5, -0.3), fontsize=8.5,
               arrowprops=dict(arrowstyle='->', color='0.3'))
ax[0].set(xlabel='time $t$ (logarithmic)', ylabel=r'mean position $\langle x \rangle$', title='Two steps, two time scales')
ax[0].legend(fontsize=8, loc='upper left')

t_lin = np.linspace(0, 150, 300)
ax[1].plot(t_obs, right_sim, 'o', ms=4.5, color='steelblue', label='Langevin ensemble')
ax[1].plot(t_lin, [fp_propagate(P0, t, rates, R, Lv)[x_fp > 0].sum() for t in t_lin], color='crimson', lw=1.6, label='Fokker–Planck')
ax[1].plot(t_lin, 0.5 * (1 - np.exp(-rates[1] * t_lin)), 'k--', lw=1.3, label=r'$\frac{1}{2}(1 - e^{-\lambda_1 t})$')
ax[1].axhline(0.5, color='k', lw=0.8, ls=':')
ax[1].set(xlabel='time $t$', ylabel='fraction in the right well', title='Filling the right well', xlim=(0, 150), ylim=(0, 0.55))
ax[1].legend(fontsize=8, loc='lower right')

fig.tight_layout()
plt.show()

k_fit = -np.polyfit(t_obs[(t_obs > 2) & (t_obs < 60)], np.log(1 - 2 * right_sim[(t_obs > 2) & (t_obs < 60)]), 1)[0]
print(f'exchange rate: lambda_1 = {rates[1]:.4f} (Fokker-Planck), {k_fit:.4f} (fit to the Langevin ensemble)')
```

On a logarithmic time axis the mean position moves in two separate steps. The first, finished by $t \approx 0.5$, is relaxation inside the left well. The second, around $t \approx 30$, is the exchange of particles between the wells. In between the ensemble sits in a **local equilibrium**: Boltzmann within one well, far from Boltzmann overall. The filling of the right well is a single exponential with the rate $\lambda_1$, as in the first-order kinetics of a reaction $A \rightleftharpoons B$.

### The spectrum of relaxation rates

Both observations are properties of the eigenvalues of $\mathbf{L}$.

```{code-cell} python
:tags: [hide-input]
# fig: fp_spectrum
# Relaxation rates of the double well, the three slowest modes, and the slowest rate against barrier height
fig, ax = plt.subplots(ncols=3, figsize=(13, 3.6))

k_show = np.arange(1, 9)
ax[0].semilogy(k_show, rates[1:9], 'o', color='steelblue', ms=7)
ax[0].semilogy([1], rates[1:2], 'o', color='crimson', ms=8)
ax[0].annotate('', xy=(1.5, rates[2]), xytext=(1.5, rates[1]), arrowprops=dict(arrowstyle='<->', color='0.3'))
ax[0].text(1.7, np.sqrt(rates[1] * rates[2]), f'gap: a factor\nof {rates[2] / rates[1]:.0f}', fontsize=9, va='center')
ax[0].text(1.25, rates[1] * 0.55, r'$\lambda_1$: barrier crossing', color='crimson', fontsize=9)
ax[0].set(xlabel='mode $k$', ylabel=r'relaxation rate $\lambda_k$', title=r'Spectrum ($\lambda_0 = 0$ not shown)', ylim=(0.01, 60))

sign = np.sign(R[300, :3])                                     # fix the arbitrary sign of each mode
ax[1].plot(x_fp, R[:, 0] * np.sign(R[:, 0].sum()) / h, 'k', lw=1.6, label=r'$r_0$ = Boltzmann, $\lambda_0 = 0$')
ax[1].plot(x_fp, R[:, 1] * sign[1] / np.abs(R[:, 1]).max() * 1.2, color='crimson', lw=1.6, label=f'$r_1$, $\\lambda_1 = {rates[1]:.3f}$')
ax[1].plot(x_fp, R[:, 2] * sign[2] / np.abs(R[:, 2]).max() * 1.2, color='steelblue', lw=1.6, label=f'$r_2$, $\\lambda_2 = {rates[2]:.2f}$')
ax[1].axhline(0, color='k', lw=0.6)
ax[1].set(xlabel='position $x$', ylabel='mode (arbitrary scale)', title='The three slowest modes', xlim=(-2, 2), ylim=(-1.6, 2.3))
ax[1].legend(fontsize=7.5, loc='upper center', ncol=1)

barriers = np.linspace(2, 10, 17)                              # barrier height in units of kBT
lam1 = []
for b in barriers:
    P_b = np.exp(-U_dw(x_fp) * b); P_b /= P_b.sum()
    lam1.append(fp_modes(fp_generator(U_dw(x_fp), 1 / b, h), P_b)[0][1])
lam1 = np.array(lam1)
kramers = 2 * np.sqrt(8 * 4) / (2 * np.pi) * np.exp(-barriers)   # 2 k, with U''(1) = 8 and |U''(0)| = 4
ax[2].semilogy(barriers, lam1, 'o', color='crimson', ms=5, label=r'$\lambda_1$ from the spectrum')
ax[2].semilogy(barriers, kramers, 'k--', lw=1.3, label=r"Kramers' formula ($\propto e^{-\Delta U/k_BT}$)")
ax[2].set(xlabel=r'barrier height $\Delta U / k_BT$', ylabel=r'slowest rate $\lambda_1$', title='An Arrhenius law')
ax[2].legend(fontsize=8)

fig.tight_layout()
plt.show()
```

- **$\lambda_0 = 0$.** One mode does not decay. It is the Boltzmann distribution, and every initial condition contains it with the coefficient $c_0 = 1$ because probability is conserved.
- **$\lambda_1$, the slow mode.** The mode $r_1$ is positive in one well and negative in the other, so adding it to $r_0$ moves population from one well to the other without changing the shape inside either. Its decay is barrier crossing, and $\lambda_1 = 0.030$ is the rate of exchange between the wells: the sum of the forward and backward rate constants, as in chemical kinetics.
- **The gap.** The next mode decays at $\lambda_2 = 3.3$, a hundred times faster, and all higher modes faster still. They rearrange probability inside the wells. After a time of a few $1/\lambda_2$ only $r_0$ and $r_1$ are left, and the dynamics of the whole density reduces to the two-state kinetics of the populations.
- **Arrhenius.** The right panel repeats the calculation at other temperatures. The slowest rate falls exponentially with the barrier height in units of $k_B T$, while the fast rates barely change. The dashed line is Kramers' formula for the rate of escape over a barrier, which is derived in the lecture on [reaction rates](03_rates.md); it becomes accurate once the barrier is several $k_B T$.

A gap in the spectrum is what makes it legitimate to speak of a reactant, a product and a rate constant at all. It is also what makes rare events expensive to simulate: the time step must resolve the fast modes, and the run must last several $1/\lambda_1$.

## Free energy can only decrease

Does every initial density relax to the Boltzmann distribution, and is there a quantity that measures how far it still has to go? For an isolated system the answer is the entropy. For a system in contact with a bath at temperature $T$ it is the free energy, defined now for an arbitrary density $p(x)$, at or away from equilibrium.

:::{important} **Non-equilibrium free energy**

$$
F[p] = \underbrace{\int p(x)\, U(x)\, dx}_{\langle U \rangle} \; \underbrace{+\; k_B T \int p(x) \ln p(x)\, dx}_{-TS}
$$

:::

The first term is the mean energy and the second is $-T$ times the Gibbs–Shannon entropy of $p$. Two facts make $F[p]$ the right measure.

**It is smallest at equilibrium, and the excess is a relative entropy.** Insert $U = -k_B T \ln p_{\text{eq}} - k_B T \ln Z$:

$$
F[p] - F_{\text{eq}} = k_B T \int p(x) \ln \frac{p(x)}{p_{\text{eq}}(x)}\, dx = k_B T\; D_{\mathrm{KL}}\big(p \,\|\, p_{\text{eq}}\big) \;\ge\; 0, \qquad F_{\text{eq}} = -k_B T \ln Z.
$$

The free energy above its equilibrium value is the Kullback–Leibler divergence of the [entropy page](../1_stats/Entropy.md), in units of $k_B T$. It is zero only for $p = p_{\text{eq}}$.

**It decreases monotonically under the Smoluchowski equation.** Differentiate, use the continuity equation and integrate by parts:

$$
\frac{dF}{dt} = \int \frac{\partial p}{\partial t}\, \big( U + k_B T \ln p \big)\, dx = \int J\, \frac{\partial}{\partial x} \big( U + k_B T \ln p \big)\, dx = -m\gamma \int \frac{J^2}{p}\, dx \;\le\; 0.
$$

The first step drops a term $k_B T \int \partial_t p\, dx$, which vanishes because $p$ stays normalized, and the last step uses $J = -(p/m\gamma)\, \partial_x (U + k_B T \ln p)$, the chemical-potential form of the current. The free energy falls as long as any current flows and stops only when $J = 0$ everywhere, which is the Boltzmann distribution. This is the second law for a system in a heat bath, and an **H-theorem** for the Smoluchowski equation: $F[p]$ runs downhill and can never come back up.

```{code-cell} python
:tags: [hide-input]
def free_energy(P, U, kBT, h):
    '''Mean energy, -T S and F = <U> - T S of the probabilities P on a grid of spacing h.'''
    nz = P > 0
    energy = np.sum(P * U)
    minus_TS = kBT * np.sum(P[nz] * np.log(P[nz] / h))         # density p = P / h
    return energy, minus_TS, energy + minus_TS

F_eq = -kBT * np.log(np.sum(np.exp(-U_dw(x_fp) / kBT)) * h)    # -kBT ln Z
t_line = np.geomspace(0.01, 200, 300)
parts = np.array([free_energy(fp_propagate(P0, t, rates, R, Lv).clip(0), U_dw(x_fp), kBT, h) for t in t_line])

# the same from the Langevin ensemble: mean energy and entropy of its histogram
P_bins = counts_dw / N
F_sim = np.array([free_energy(P, U_dw(centers_dw), kBT, width)[2] for P in P_bins])
F_sim -= kBT * ((P_bins > 0).sum(axis=1) - 1) / (2 * N)        # correct the bias of a histogram entropy
```

```{code-cell} python
:tags: [hide-input]
# fig: fp_free_energy
# Free energy of the relaxing double-well ensemble: energy and entropy contributions, and the approach to equilibrium
fig, ax = plt.subplots(ncols=2, figsize=(10.5, 3.7))

ax[0].semilogx(t_line, parts[:, 0], color='darkorange', lw=1.5, label=r'energy $\langle U \rangle$')
ax[0].semilogx(t_line, parts[:, 1], color='steelblue', lw=1.5, label='$-TS$')
ax[0].semilogx(t_line, parts[:, 2], color='crimson', lw=2.2, label='free energy $F$ (Fokker–Planck)')
show = t_obs >= 0.05
ax[0].semilogx(t_obs[show], F_sim[show], 'o', ms=4, color='k', label='$F$ (Langevin ensemble)')
ax[0].axhline(F_eq, color='k', lw=0.9, ls=':')
ax[0].text(0.011, F_eq - 0.14, r'$F_{eq} = -k_BT \ln Z$', fontsize=8.5)
ax[0].set(xlabel='time $t$ (logarithmic)', ylabel='energy', title='Energy, entropy and free energy', ylim=(-0.6, 1.9))
ax[0].legend(fontsize=8)

a_t = np.exp(-rates[1] * t_line)                               # population imbalance of a two-state model
kl_two = 0.5 * ((1 + a_t) * np.log(1 + a_t) + (1 - a_t) * np.log(1 - a_t))
ax[1].loglog(t_line, (parts[:, 2] - F_eq) / kBT, color='crimson', lw=2.2, label=r'$(F - F_{eq})/k_BT = D_{KL}(p\,\|\,p_{eq})$')
ax[1].loglog(t_line, kl_two, 'k--', lw=1.3, label=r'two-state model with rate $\lambda_1$')
ax[1].axhline(np.log(2), color='k', lw=0.9, ls=':')
ax[1].text(0.9, np.log(2) * 1.3, r'$\ln 2$: one of two wells filled', fontsize=8.5)
ax[1].set(xlabel='time $t$', ylabel=r'$(F - F_{eq})/k_BT$', title='Distance from equilibrium', ylim=(1e-3, 20))
ax[1].legend(fontsize=8, loc='lower left')

fig.tight_layout()
plt.show()

print(f'F_eq = {F_eq:.4f},  F at t = 0.5: {np.interp(0.5, t_line, parts[:, 2]):.4f},  difference / kBT = '
      f'{(np.interp(0.5, t_line, parts[:, 2]) - F_eq) / kBT:.3f}  (ln 2 = {np.log(2):.3f})')
```

The free energy falls at all times, in the Fokker–Planck solution and in the Langevin ensemble, but the two stages do it differently. In the fast stage the particles slide down the potential: the energy drops by more than 1, and the entropy term by much less. In the slow stage the energy is already at its equilibrium value and the free energy still has $k_B T \ln 2$ to lose. That remainder is purely entropic: the particles occupy one well and have two available. It disappears only as fast as barrier crossing allows, and during that stage the density is described by a two-state model with one number, the population imbalance.

## Run it live

The widget follows 2000 overdamped particles released from one point (the slider sets where). Choose a potential and a temperature and compare three things: the cloud of particles, the histogram against the Boltzmann curve, and the trace of $F[p] - F_{\text{eq}}$, estimated from the histogram. In the double well, lower the temperature and watch the trace stall at the plateau where one well is filled. In the tilted well, release the particles in the shallow well: they first equilibrate there, in the wrong place, and only later find the deep one.

```{anywidget} ../widgets/fokker_planck.mjs
{"kT": 0.3, "potential": "double"}
```

## Looking ahead

The Ornstein–Uhlenbeck process turns any initial distribution into a Gaussian and erases the memory of where it started. Run on a data set (images, or molecular structures) instead of a single point, it gradually turns data into noise. **Diffusion generative models** learn to run this process backward in time: the reversed process is again a diffusion, with an extra drift proportional to $\partial_x \ln p(x, t)$, the same gradient of $\ln p$ that appears in the chemical potential above. A neural network is trained to estimate that gradient, and new samples are generated by integrating the reversed Langevin equation starting from noise. The last lecture of the course, on [diffusion models and Boltzmann generators](../7_inference/04_generative.md), returns to this.

The next three lectures stay with physics and each take one thread from this page: how fluctuations at equilibrium decay in time ([time correlation functions and linear response](02_linear_response.md)), how to calculate the slow rate $\lambda_1$ ([reaction rates](03_rates.md)), and what can be said when a system is driven, as on the ring ([fluctuation theorems](04_fluctuation_theorems.md)).

## Takeaways

- **Two descriptions of the same motion.** The Langevin equation gives one random trajectory. The Fokker–Planck equation gives the deterministic evolution of the probability density of an ensemble of them.
- **The Smoluchowski equation** is conservation of probability with a drift current, $-U' p/(m\gamma)$, and a diffusion current, $-D\, \partial_x p$.
- **Equilibrium is zero current**, which is detailed balance and gives the Boltzmann distribution, provided $D = k_B T/(m\gamma)$. A steady state with a nonzero current, as on a driven ring, is stationary but not at equilibrium, and it dissipates heat.
- **The Ornstein–Uhlenbeck process** is exactly solvable: a Gaussian whose mean decays as $e^{-t/\tau}$ and whose variance saturates at $k_B T/\kappa$, with $\tau = m\gamma/\kappa$.
- **Relaxation is a sum of modes.** A gap between the slowest rate $\lambda_1$ and the rest of the spectrum separates barrier crossing from motion inside the wells, and is what a rate constant means.
- **The free energy $F[p]$ decreases monotonically**, and $F[p] - F_{\text{eq}} = k_B T\, D_{\mathrm{KL}}(p \,\|\, p_{\text{eq}})$.

## Problems

1. **Sedimentation and the Einstein relation.** Colloidal particles of buoyant mass $m_b$ in a tall column of water feel the potential $U(z) = m_b g z$ above the bottom of the container at $z = 0$.
   (a) Write the drift and diffusion currents and show that the stationary density with $J = 0$ is $p(z) \propto e^{-z/\ell}$. Find $\ell$ in terms of $D$, $m\gamma$, $m_b$ and $g$.
   (b) The equilibrium density must be the barometric (Boltzmann) distribution. Show that this requires $D = k_B T/(m\gamma)$.
   (c) Far from the bottom the particles settle with the drift velocity $v_d = m_b g/(m\gamma)$. Explain how measuring $v_d$ and $\ell$ gives $k_B T$ without knowing the friction coefficient. Perrin used the profile $p(z)$ to determine Avogadro's number.

2. **Moments of the Ornstein–Uhlenbeck process.** For $U = \tfrac{1}{2}\kappa x^2$, multiply the Smoluchowski equation by $x$ and by $x^2$ and integrate over $x$ (integrate by parts, with $p \to 0$ at infinity).
   (a) Show that $d\langle x \rangle/dt = -\langle x \rangle/\tau$ and $d\langle x^2 \rangle/dt = -2\langle x^2 \rangle/\tau + 2D$.
   (b) Solve both equations for a particle released at $x_0$ and recover the mean and the variance quoted on this page.
   (c) Why do the equations for the moments close for the harmonic potential and not for the double well?

3. **How wrong is Euler–Maruyama?** For the harmonic trap one Euler–Maruyama step is $x_{n+1} = (1 - a)\, x_n + \sqrt{2 D \Delta t}\; \xi_n$ with $a = \kappa \Delta t/(m\gamma) = \Delta t/\tau$.
   (a) Show that the stationary variance of this recursion is $\dfrac{k_B T}{\kappa}\, \dfrac{1}{1 - a/2}$, so the integrator samples a temperature that is too high by the factor $1/(1 - a/2)$. For which $a$ does the recursion become unstable?
   (b) Write the simulation for the bead of the optical-trap example, in SI units, for $\Delta t/\tau = 0.02, 0.1, 0.5, 1, 1.5$. Verify its output against three exact results: the stationary variance of part (a), the decay of the mean (which the recursion gives as $(1 - a)^n$, not $e^{-t/\tau}$), and $\sqrt{\langle x^2 \rangle} \to 9.1$ nm as $\Delta t \to 0$.

4. **Spectrum of a tilted double well.** Build the rate matrix for $U(x) = (x^2 - 1)^2 + c\,x$ at $k_B T = 0.25$ and compute its stationary distribution and its relaxation rates for $c = 0, 0.1, 0.2, 0.3$. Before trusting the numbers, check that (i) every column of the matrix sums to zero, (ii) the stationary vector equals $e^{-\beta U}/Z$ on the grid to machine precision, (iii) for $c = 0$ the rate $\lambda_1$ agrees with the value on this page, and (iv) halving the grid spacing changes $\lambda_1$ by less than 1%. Then answer: how do the equilibrium populations of the two wells and the rate $\lambda_1$ change with the tilt? Using $\lambda_1 = k_{L \to R} + k_{R \to L}$ and the ratio of the populations, extract the two rate constants and explain which one the tilt speeds up.

5. **Dissipation.** (a) Fill in the steps of $dF/dt = -m\gamma \int (J^2/p)\, dx$.
   (b) Evaluate both sides of this identity for the double-well relaxation of this page, the left side by a finite difference of $F[p(t)]$ and the right side from the currents through the bonds of the grid, and plot them against time on logarithmic axes. They must agree at every time.
   (c) For a particle on a ring with $U = 0$ and a constant force $f$, show that the steady state is uniform with $J = f/(m\gamma L)$, and that the heat dissipated per unit time is $f \langle v \rangle = f^2/(m\gamma)$. Why can no free energy functional of the form $F[p]$ decrease forever here?

## References

- R. Zwanzig, *Nonequilibrium Statistical Mechanics* (Oxford University Press, 2001).
- H. Risken, *The Fokker–Planck Equation: Methods of Solution and Applications*, 2nd ed. (Springer, 1989).
- N. G. van Kampen, *Stochastic Processes in Physics and Chemistry*, 3rd ed. (North-Holland, 2007).
- D. T. Gillespie, *The mathematics of Brownian motion and Johnson noise*, Am. J. Phys. **64**, 225 (1996).
