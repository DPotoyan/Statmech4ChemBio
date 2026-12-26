---
kernelspec:
  name: python3
  display_name: Python 3
---

# Fluctuation Theorems and Entropy Production

[Slides for this lecture](https://dpotoyan.github.io/Statmech4ChemBio/slides/6_kinetics/04_fluctuation_theorems.html)

:::{admonition} **What you will learn**

- How **work** and **heat** are defined for a single trajectory of a Brownian particle, and why the work of a small system is a **random variable** with a distribution.
- That the second law, $\langle W \rangle \ge \Delta F$, is a statement about the **mean**: individual trajectories can and do have $W < \Delta F$.
- The **Jarzynski equality**, $\langle e^{-\beta W} \rangle = e^{-\beta \Delta F}$, which turns work measured arbitrarily far from equilibrium into an equilibrium free energy, and why its estimator is dominated by rare trajectories.
- The **Crooks fluctuation theorem**, which compares a process with its reverse, and its origin in **microscopic reversibility**, the trajectory version of detailed balance.
- That the dissipated work is a **relative entropy** between the forward and reversed path ensembles: irreversibility is how well a movie can be told apart from its reverse.
- How measurement and feedback (Maxwell's demon) and continuously driven steady states fit into the same framework.

:::

## The second law for a small system

Compress a gas with a piston, at constant temperature, from one equilibrium state to another. The second law says that the work you do is at least the free energy difference between the two states,

$$
W \ge \Delta F,
$$

with equality only if the process is carried out reversibly, that is, infinitely slowly. The excess $W - \Delta F$ is dissipated as heat into the surroundings. For a mole of gas this is a statement about one number, because the work is the same every time the experiment is repeated.

Now shrink the system. A micron-sized bead held in an optical trap, a single RNA hairpin pulled apart by its ends, or a protein in a simulation all exchange energy with their surroundings in amounts of a few $k_B T$. Repeat the same experiment with the same protocol and the work comes out different every time, because the thermal kicks from the solvent are different every time. Some repetitions even give $W < \Delta F$.

Three questions follow, and this lecture answers them.

1. What do work and heat mean for one noisy trajectory?
2. If the work is a random variable, what does the second law constrain?
3. Is there anything exact that can be said about a process driven far from equilibrium?

The answer to the third question is yes, and it is one of the main results of statistical mechanics in the last thirty years: the fluctuation theorems of Jarzynski and Crooks. They are equalities, they hold arbitrarily far from equilibrium, and they contain the second law as a corollary.

## Thermodynamics of a single trajectory

### Work and heat along a path

Take the overdamped Brownian particle of the [molecular dynamics lecture](../5_fluids/Intro2MD.md), now in a potential $U(x, \lambda)$ that depends on a **control parameter** $\lambda$ which the experimenter changes in time according to a **protocol** $\lambda(t)$:

$$
m \gamma\, \dot{x} = -\frac{\partial U(x, \lambda(t))}{\partial x} + R(t), \qquad \langle R(t) R(t') \rangle = 2 m \gamma k_B T \, \delta(t - t').
$$

Here $\lambda$ can be the position of an optical trap, the distance between the two ends of a pulling apparatus, or a coupling parameter that switches an interaction on in a simulation. Along a trajectory the energy of the particle changes for two reasons:

$$
dU = \underbrace{\frac{\partial U}{\partial \lambda}\, d\lambda}_{\text{work } dW} + \underbrace{\frac{\partial U}{\partial x}\, dx}_{\text{heat } dQ} .
$$

- **Work** is the energy change caused by the experimenter moving the potential while the particle sits where it is.
- **Heat** is the energy change caused by the particle moving in the potential as it stands. The only things that move the particle are the force of the potential and the bath (friction and noise), so this term is the energy exchanged with the bath.

Integrating along one trajectory from $t = 0$ to $t = \tau$ gives

$$
W = \int_0^\tau \frac{\partial U}{\partial \lambda}\, \dot{\lambda}\; dt, \qquad Q = \int_0^\tau \frac{\partial U}{\partial x} \,\dot{x}\; dt, \qquad \Delta U = W + Q .
$$

This is the **first law for a single trajectory**. It is an identity, with no averaging involved. The sign convention is the one used in chemistry: $W$ is the work done *on* the system and $Q$ is the heat *absorbed by* the system. This way of assigning work and heat to a stochastic trajectory is due to Sekimoto and is the starting point of **stochastic thermodynamics**.

:::{admonition} **Work is not force times displacement of the particle**
:class: warning

The work defined here is $\int (\partial U/\partial \lambda)\, d\lambda$, the energy that the external agent puts in by changing $\lambda$. For a trap at position $\lambda$ pulling with force $f = -k(x - \lambda)$ on the particle, this is the force of the trap integrated over the displacement of the **trap**, not of the particle. The Jarzynski and Crooks relations hold for this definition.
:::

### A protocol in discrete steps

On a computer the protocol is a sequence $\lambda_0, \lambda_1, \dots, \lambda_n$, and one step of the simulation splits naturally into the two terms above:

1. **Work step.** Change $\lambda_j \to \lambda_{j+1}$ with the particle frozen at $x_j$. The energy changes by $U(x_j, \lambda_{j+1}) - U(x_j, \lambda_j)$, and all of it is work.
2. **Heat step.** Let the particle move, $x_j \to x_{j+1}$, for a time $\Delta t$ in the fixed potential $U(x, \lambda_{j+1})$. The energy changes by $U(x_{j+1}, \lambda_{j+1}) - U(x_j, \lambda_{j+1})$, and all of it is heat.

The simulations below do exactly this for many independent trajectories at once and record the work of each.

```{code-cell} python
:tags: [hide-input]
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm

kBT, zeta = 1.0, 1.0        # temperature and friction coefficient zeta = m * gamma

def switch_work(U, relax, lam, x, rng):
    '''Work done on each trajectory by the protocol lam[0], lam[1], ..., lam[n].

    U(x, lam)         : potential energy
    relax(x, lam, rng): moves the particles for one time step in the fixed potential U(x, lam)
    x                 : starting positions, drawn from equilibrium at lam[0]
    '''
    x = x.copy()
    W = np.zeros_like(x)
    for lam_old, lam_new in zip(lam[:-1], lam[1:]):
        W += U(x, lam_new) - U(x, lam_old)       # work step: the potential changes, x is frozen
        x = relax(x, lam_new, rng)               # heat step: x moves, the potential is frozen
    return W
```

For the heat step we need overdamped Langevin dynamics in a fixed potential. Both examples of this lecture use harmonic traps, for which one step can be taken exactly. In the potential $\tfrac{1}{2} k (x - c)^2$ the displacement from the centre decays as $e^{-k \Delta t / m\gamma}$ and the noise restores the equilibrium variance $k_B T / k$:

$$
x_{j+1} = c + (x_j - c)\, a + \sqrt{\frac{k_B T}{k}\,(1 - a^2)}\;\xi_j, \qquad a = e^{-k \Delta t / m\gamma}, \qquad \xi_j \sim \mathcal{N}(0, 1).
$$

```{code-cell} python
:tags: [hide-input]
def ou_step(x, center, k, dt, rng):
    '''Exact overdamped Langevin step of length dt in the potential k (x - center)^2 / 2.'''
    c = np.exp(-k * dt / zeta)
    return center + (x - center) * c + np.sqrt(kBT / k * (1 - c**2)) * rng.standard_normal(x.shape)
```

This is the position-space twin of the O step of BAOAB, and like it, it leaves the Boltzmann distribution of the current potential exactly unchanged for any $\Delta t$.

### A trap dragged through water

The first example is the standard experiment of the field: a colloidal bead in an optical trap, with the trap dragged through the water at constant speed.

$$
U(x, \lambda) = \tfrac{1}{2} k (x - \lambda)^2, \qquad \lambda(t) = \frac{L}{\tau}\, t, \qquad 0 \le t \le \tau .
$$

The trap moves a distance $L$ in a switching time $\tau$. Moving a trap changes nothing about its partition function, so

$$
\Delta F = 0 .
$$

Every bit of work done on the bead is, on average, dissipated. We use reduced units throughout: energies in $k_B T$, lengths in the thermal width of the trap $\sigma = \sqrt{k_B T/k}$, and times in the relaxation time of the bead in the trap, $\tau_r = m\gamma/k$. For a bead of 1 μm diameter in water, in a trap of stiffness 1 pN/μm, Stokes' law gives $m\gamma = 6\pi\eta a \approx 9.4 \times 10^{-9}$ kg/s, so $\sigma \approx 64$ nm and $\tau_r \approx 9$ ms.

```{code-cell} python
:tags: [hide-input]
k, L = 1.0, 4.0             # trap stiffness and dragging distance (in units of sigma)

def U_drag(x, lam):
    return 0.5 * k * (x - lam)**2

def drag(tau, n_traj, n_steps=2000, seed=0, L=L):
    '''Work of n_traj trajectories for a trap dragged a distance L in time tau.'''
    rng = np.random.default_rng(seed)
    x0 = rng.normal(0.0, np.sqrt(kBT / k), n_traj)             # equilibrium in the trap at lam = 0
    dt = tau / n_steps
    relax = lambda x, lam, rng: ou_step(x, lam, k, dt, rng)
    return switch_work(U_drag, relax, np.linspace(0, L, n_steps + 1), x0, rng)
```

```{code-cell} python
:tags: [hide-input]
# fig: ft_trajectories
# A few trajectories of the dragged bead and the work accumulated along each of them
tau_show, n_show, n_steps = 8.0, 6, 2000
rng = np.random.default_rng(11)
dt = tau_show / n_steps
lam = np.linspace(0, L, n_steps + 1)
x = rng.normal(0.0, 1.0, n_show)
xs, Ws = [x.copy()], [np.zeros(n_show)]
for l0, l1 in zip(lam[:-1], lam[1:]):
    Ws.append(Ws[-1] + U_drag(x, l1) - U_drag(x, l0))
    x = ou_step(x, l1, k, dt, rng)
    xs.append(x.copy())
xs, Ws, t = np.array(xs), np.array(Ws), np.linspace(0, tau_show, n_steps + 1)

fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
colors = plt.cm.viridis(np.linspace(0.05, 0.9, n_show))
order = np.argsort(Ws[-1])
for c, i in zip(colors, order):
    ax[0].plot(t, xs[:, i], color=c, lw=0.8)
    ax[1].plot(t, Ws[:, i], color=c, lw=1.2)
ax[0].plot(t, lam, 'k--', lw=1.8, label=r'trap centre $\lambda(t)$')
ax[0].set(xlabel=r'time $t/\tau_r$', ylabel=r'position $x/\sigma$', title='Six beads, the same protocol')
ax[0].legend(frameon=False)
ax[1].axhline(0, color='k', lw=1)
ax[1].text(0.15, 5.0, r'black line: $\Delta F = 0$', fontsize=10)
ax[1].set(xlabel=r'time $t/\tau_r$', ylabel=r'work so far, $W/k_BT$', title='Six different amounts of work')
fig.tight_layout()
plt.show()
```

The same protocol applied six times gives six different amounts of work. On average the bead lags behind the trap centre, so the trap pulls on it and does positive work. But a bead that happens to be kicked ahead of the trap is pushed back by it, and the trap then receives energy from the bead. A trajectory that spends enough time ahead ends with $W < 0 = \Delta F$.

### The work distribution

For the dragged harmonic trap everything can be worked out exactly. The lag $y = x - \lambda(t)$ obeys a linear Langevin equation, so $y(t)$ is a Gaussian process, and the work $W = -k (L/\tau) \int_0^\tau y\, dt$ is a linear functional of it. The work is therefore Gaussian, and it is enough to find its mean and variance.

:::{admonition} **Mean and variance of the work for the dragged trap**
:class: dropdown

With $v = L/\tau$ and $y = x - vt$, the equation of motion is $m\gamma\, \dot{y} = -k y - m\gamma v + R(t)$. Averaging, with $\langle y(0) \rangle = 0$,

$$
\langle y(t) \rangle = -\frac{m \gamma v}{k} \left( 1 - e^{-t/\tau_r} \right), \qquad \tau_r = \frac{m\gamma}{k} .
$$

The mean lag grows from zero to the steady value $m\gamma v/k$, at which the trap force balances the Stokes drag $m \gamma v$. The mean work is

$$
\langle W \rangle = -k v \int_0^\tau \langle y(t) \rangle\, dt = m\gamma v^2 \left[ \tau - \tau_r \left(1 - e^{-\tau/\tau_r}\right) \right].
$$

The fluctuation $\delta y = y - \langle y \rangle$ obeys the equation of the undriven trap and starts in equilibrium, so it is the stationary Ornstein–Uhlenbeck process with $\langle \delta y(t)\, \delta y(t') \rangle = (k_B T/k)\, e^{-|t - t'|/\tau_r}$. Then

$$
\sigma_W^2 = k^2 v^2 \int_0^\tau \!\! \int_0^\tau \langle \delta y(t)\, \delta y(t') \rangle \, dt\, dt' = 2 k_B T\, m \gamma v^2 \left[ \tau - \tau_r \left(1 - e^{-\tau/\tau_r}\right) \right] = 2 k_B T \langle W \rangle .
$$
:::

:::{important} **Work statistics of the dragged trap**

The work is Gaussian with

$$
\langle W \rangle = \frac{m\gamma L^2}{\tau} \left[ 1 - \frac{\tau_r}{\tau} \left( 1 - e^{-\tau/\tau_r} \right) \right], \qquad \sigma_W^2 = 2 k_B T \, \langle W \rangle .
$$

- **Slow dragging**, $\tau \gg \tau_r$: $\langle W \rangle \to m \gamma L^2/\tau$, the Stokes drag $m\gamma v$ times the distance $L$. It vanishes as $1/\tau$.
- **Sudden jump**, $\tau \ll \tau_r$: $\langle W \rangle \to \tfrac{1}{2} k L^2$, the energy of a bead left behind at distance $L$ from the new centre.
:::

```{code-cell} python
:tags: [hide-input]
def mean_work_drag(tau):
    '''Exact mean work for the dragged trap; the variance is 2 kBT times the mean.'''
    tau_r = zeta / k
    return zeta * L**2 / tau * (1 - tau_r / tau * (1 - np.exp(-tau / tau_r)))

taus = [32.0, 8.0, 2.0, 0.5]
W_drag = {tau: drag(tau, n_traj=20000, seed=1) for tau in taus}

print('  tau    <W> sim   <W> exact    var sim   2 kT <W>    fraction with W < 0')
for tau in taus:
    W, mu = W_drag[tau], mean_work_drag(tau)
    print(f'{tau:5.1f} {W.mean():10.3f} {mu:11.3f} {W.var():10.3f} {2 * kBT * mu:10.3f} {np.mean(W < 0):14.3f}')
```

```{code-cell} python
:tags: [hide-input]
# fig: ft_work_dragged
# Work distributions of the dragged trap at four switching times, against the exact Gaussians
fig, ax = plt.subplots(figsize=(8.2, 4.2))
colors = ['#107895', '#5aa469', '#e07b00', '#C8102E']
w = np.linspace(-6, 19, 600)
for tau, c in zip(taus, colors):
    mu = mean_work_drag(tau)
    ax.hist(W_drag[tau], bins=60, density=True, alpha=0.35, color=c)
    ax.plot(w, norm.pdf(w, mu, np.sqrt(2 * kBT * mu)), color=c, lw=2,
            label=rf'$\tau = {tau:g}\,\tau_r$,  $\langle W\rangle = {mu:.2f}$')
ax.axvline(0, color='k', lw=1.5)
ax.text(-0.25, 0.53, r'$\Delta F = 0$', ha='right', fontsize=10)
ax.axvspan(-6, 0, color='0.5', alpha=0.12)
ax.text(-5.7, 0.36, r'$W < \Delta F$', fontsize=10, color='0.3')
ax.set(xlabel=r'work $W/k_BT$', ylabel=r'$P(W)$', xlim=(-6, 19), ylim=(0, 0.6),
       title='Dragged trap: histograms from simulation, lines exact')
ax.legend(frameon=False, title='switching time')
fig.tight_layout()
plt.show()
```

Slow dragging gives a narrow distribution close to $\Delta F = 0$; fast dragging gives a broad one far above it. In every case a tail reaches below $\Delta F$ (the shaded region). Those trajectories are sometimes called "violations of the second law". They are nothing of the kind, as the next section shows, but they are real: they were first measured on a dragged colloidal bead by Wang, Sevick, Evans and co-workers in 2002.

## The second law is a statement about the mean

What the second law constrains is the average over many repetitions:

$$
\langle W \rangle \ge \Delta F, \qquad W_{\text{diss}} \equiv \langle W \rangle - \Delta F \ge 0 .
$$

$W_{\text{diss}}$ is the **dissipated work**. Dividing it by $T$ gives the average entropy produced in the system and the bath together.

```{code-cell} python
:tags: [hide-input]
# fig: ft_mean_work
# Mean work and the fraction of trajectories with W < Delta F, against the switching time
tau_grid = np.logspace(-1.5, 2.5, 200)
mu_grid = mean_work_drag(tau_grid)
tau_pts = np.array([0.05, 0.2, 0.5, 2.0, 8.0, 32.0, 128.0])
W_pts = [drag(tau, n_traj=10000, n_steps=1000, seed=3) for tau in tau_pts]

fig, ax = plt.subplots(1, 2, figsize=(11, 3.9))
ax[0].semilogx(tau_grid, mu_grid, 'k-', lw=2, label='exact')
ax[0].semilogx(tau_pts, [W.mean() for W in W_pts], 'o', color='#C8102E', ms=7, label='simulation')
ax[0].axhline(0.5 * k * L**2, color='0.5', ls='--', lw=1)
ax[0].text(40, 0.5 * k * L**2 - 0.6, r'sudden jump: $\frac{1}{2}kL^2$', fontsize=9, color='0.3')
ax[0].axhline(0, color='0.5', ls='--', lw=1)
ax[0].text(0.035, 0.25, r'reversible: $\Delta F = 0$', fontsize=9, color='0.3')
ax[0].set(xlabel=r'switching time $\tau/\tau_r$', ylabel=r'$\langle W \rangle / k_BT$',
          title='Mean work: always above $\\Delta F$')
ax[0].legend(frameon=False, loc='center right')

ax[1].semilogx(tau_grid, norm.cdf(-np.sqrt(mu_grid / (2 * kBT))), 'k-', lw=2, label='exact')
ax[1].semilogx(tau_pts, [np.mean(W < 0) for W in W_pts], 'o', color='#C8102E', ms=7, label='simulation')
ax[1].axhline(0.5, color='0.5', ls='--', lw=1)
ax[1].set(xlabel=r'switching time $\tau/\tau_r$', ylabel=r'fraction with $W < \Delta F$', ylim=(0, 0.55),
          title='Single trajectories: often below $\\Delta F$')
ax[1].legend(frameon=False, loc='center left')
fig.tight_layout()
plt.show()
```

The mean work lies above $\Delta F$ at every switching time. The fraction of trajectories below $\Delta F$ is small for a violent protocol but approaches one half for a gentle one: close to equilibrium the work distribution is a narrow Gaussian centred just above $\Delta F$, and almost half of it lies below. For the dragged trap the fraction is $\Phi\big(-\sqrt{\langle W \rangle / 2 k_B T}\big)$, with $\Phi$ the cumulative normal distribution.

The two ends of the left panel are the two classical routes to a free energy difference in simulation.

- **Infinitely slow switching** ($\tau \to \infty$). The system stays in equilibrium at every $\lambda$, the work is the same for every trajectory, and $W = \Delta F = \int \langle \partial U/\partial \lambda \rangle_\lambda \, d\lambda$. This is **thermodynamic integration**.
- **Instantaneous switching** ($\tau \to 0$). The particle has no time to move, so the work is just the energy difference of the starting configuration between the two potentials, $W = \Delta U(x) = U(x, \lambda_1) - U(x, \lambda_0)$, with $x$ drawn from equilibrium at $\lambda_0$. For this case Zwanzig showed in 1954 that

  $$
  \big\langle e^{-\beta \Delta U} \big\rangle_0 = \frac{1}{Z_0} \int e^{-\beta U(x, \lambda_0)}\, e^{-\beta [U(x, \lambda_1) - U(x, \lambda_0)]}\, dx = \frac{Z_1}{Z_0} = e^{-\beta \Delta F} .
  $$

  This is **free-energy perturbation**. It is the protocol above with a single step.

At one end the work equals $\Delta F$; at the other the exponential average of the work gives $\Delta F$. Jarzynski's discovery was that the second statement is true at every speed in between.

## The Jarzynski equality

:::{important} **Jarzynski equality (1997)**

Start in equilibrium at $\lambda_0$ and temperature $T$. Change $\lambda$ from $\lambda_0$ to $\lambda_1$ by **any** protocol, at any speed. Then the work, averaged over repetitions, satisfies

$$
\big\langle e^{-\beta W} \big\rangle = e^{-\beta \Delta F}, \qquad \Delta F = F(\lambda_1) - F(\lambda_0) .
$$
:::

Several features are worth noting.

- The left side is measured in a process that can be arbitrarily far from equilibrium. The right side is a property of two equilibrium states.
- The system does not have to be in equilibrium at the end of the protocol. $\Delta F$ refers to the equilibrium state at $\lambda_1$, which the system would reach if it were left alone.
- It is an equality. The second law, an inequality, follows from it.

:::{admonition} **Derivation for Hamiltonian dynamics**
:class: dropdown

Let $\Gamma = (\mathbf{q}, \mathbf{p})$ be a point in the phase space of the system, or of the system together with its bath, with Hamiltonian $H(\Gamma, \lambda)$. Draw the initial point $\Gamma_0$ from the canonical distribution $e^{-\beta H(\Gamma_0, \lambda_0)}/Z_0$, then let it evolve by Hamilton's equations while $\lambda$ changes from $\lambda_0$ to $\lambda_1$. No heat is exchanged with anything outside, so the work is the change in energy,

$$
W = H(\Gamma_\tau, \lambda_1) - H(\Gamma_0, \lambda_0),
$$

where $\Gamma_\tau$ is the point that $\Gamma_0$ has evolved into. Average $e^{-\beta W}$ over the initial conditions:

$$
\big\langle e^{-\beta W} \big\rangle = \int d\Gamma_0 \; \frac{e^{-\beta H(\Gamma_0, \lambda_0)}}{Z_0}\; e^{-\beta [H(\Gamma_\tau, \lambda_1) - H(\Gamma_0, \lambda_0)]} = \frac{1}{Z_0} \int d\Gamma_0 \; e^{-\beta H(\Gamma_\tau, \lambda_1)} .
$$

The initial Boltzmann factor has cancelled. Now change the integration variable from $\Gamma_0$ to $\Gamma_\tau$. By **Liouville's theorem** Hamiltonian evolution conserves phase-space volume, even with a time-dependent Hamiltonian, so $d\Gamma_0 = d\Gamma_\tau$ and

$$
\big\langle e^{-\beta W} \big\rangle = \frac{1}{Z_0} \int d\Gamma_\tau \; e^{-\beta H(\Gamma_\tau, \lambda_1)} = \frac{Z_1}{Z_0} = e^{-\beta \Delta F} .
$$

The proof for stochastic dynamics follows from the Crooks relation, derived below.
:::

### The second law as a corollary

The exponential is a convex function, so **Jensen's inequality** gives $\langle e^{-\beta W} \rangle \ge e^{-\beta \langle W \rangle}$. Combined with the Jarzynski equality,

$$
e^{-\beta \Delta F} \ge e^{-\beta \langle W \rangle} \quad \Longrightarrow \quad \langle W \rangle \ge \Delta F .
$$

The equality also limits how far below $\Delta F$ a trajectory can fall. For any $\zeta > 0$,

$$
e^{-\beta \Delta F} = \big\langle e^{-\beta W} \big\rangle \ge \int_{-\infty}^{\Delta F - \zeta} P(W)\, e^{-\beta W}\, dW \ge e^{-\beta (\Delta F - \zeta)}\, P(W < \Delta F - \zeta),
$$

so that

$$
P(W < \Delta F - \zeta) \le e^{-\beta \zeta} .
$$

Work values below $\Delta F$ by a few $k_B T$ are common. Values below it by many $k_B T$ are exponentially rare. For a macroscopic system, where even a nanojoule is $2 \times 10^{11}\, k_B T$, they are never seen. This is why the second law looks like an absolute law at our scale.

### Check: a Gaussian work distribution

For a Gaussian work distribution the exponential average ([Appendix A1](../appendix/a1_gaussian.md)) is $\langle e^{-\beta W} \rangle = e^{-\beta \langle W \rangle + \beta^2 \sigma_W^2/2}$, so the Jarzynski equality reads

$$
\Delta F = \langle W \rangle - \frac{\beta\, \sigma_W^2}{2} .
$$

For the dragged trap $\sigma_W^2 = 2 k_B T \langle W \rangle$, and the right side is exactly zero at every dragging speed, as it must be. The relation $W_{\text{diss}} = \beta \sigma_W^2 / 2$ between the mean dissipation and the size of the fluctuations holds for any slow process, because for slow switching the work distribution is Gaussian to a good approximation. It is a **fluctuation–dissipation relation**, and the near-equilibrium results of the [linear response lecture](02_linear_response.md) are the small-driving limit of the fluctuation theorems.

### Which trajectories carry the average

The average of $e^{-\beta W}$ is not dominated by typical trajectories. The weight $e^{-\beta W}$ favours small values of the work so strongly that the integrand $P(W)\, e^{-\beta W}$ peaks far out in the lower tail of $P(W)$. For the dragged trap,

$$
P(W)\, e^{-\beta W} \;\propto\; \exp\left[ -\frac{(W + \langle W \rangle)^2}{4 k_B T \langle W \rangle} \right],
$$

a Gaussian centred at $-\langle W \rangle$: the mirror image of the work distribution.

```{code-cell} python
:tags: [hide-input]
# fig: ft_dominant
# The work distribution and the integrand of the Jarzynski average, for gentle and for fast dragging
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
w = np.linspace(-16, 19, 700)
for a, tau in zip(ax, [8.0, 0.5]):
    mu = mean_work_drag(tau)
    sd = np.sqrt(2 * kBT * mu)
    a.hist(W_drag[tau], bins=60, density=True, alpha=0.35, color='#107895')
    a.plot(w, norm.pdf(w, mu, sd), color='#107895', lw=2, label=r'$P(W)$: what is sampled')
    a.plot(w, norm.pdf(w, -mu, sd), color='#C8102E', lw=2, label=r'$P(W)\,e^{-\beta W}$: what is needed')
    a.axvline(0, color='k', lw=1)
    n_low = np.sum(W_drag[tau] < -mu)
    a.set(xlabel=r'work $W/k_BT$', xlim=(-16, 19),
          title=rf'$\tau = {tau:g}\,\tau_r$: {n_low} of {len(W_drag[tau])} samples below $-\langle W\rangle$')
ax[0].set_ylabel('probability density')
ax[0].legend(frameon=False, fontsize=9, loc='upper right')
fig.tight_layout()
plt.show()
```

For gentle dragging the two curves overlap and a modest number of trajectories samples the integrand well. For fast dragging they are far apart: the average is carried by trajectories with $W \approx -\langle W \rangle$, which occur with a probability of order $e^{-\beta W_{\text{diss}}}$. The number of repetitions needed for the Jarzynski average to converge therefore grows as

$$
N \sim e^{\beta W_{\text{diss}}} .
$$

(For a protocol that is not symmetric the exponent is the dissipated work of the *reverse* process, a point we return to in the problems.)

```{code-cell} python
:tags: [hide-input]
# fig: ft_convergence
# Running Jarzynski estimate of Delta F against the number of trajectories, for three dragging speeds
def running_estimate(W):
    n = np.arange(1, len(W) + 1)
    shift = W.min()                                   # avoids overflow in the exponential
    return shift - kBT * np.log(np.cumsum(np.exp(-(W - shift) / kBT)) / n)

fig, ax = plt.subplots(1, 3, figsize=(12.5, 3.8), sharey=True)
n_rep, n_each = 8, 25000
for a, (tau, dist) in zip(ax, [(8.0, 4.0), (1.0, 4.0), (0.5, 6.0)]):
    W = drag(tau, n_traj=n_rep * n_each, n_steps=60, seed=5, L=dist).reshape(n_rep, n_each)
    for row in W:
        a.semilogx(np.arange(1, n_each + 1), running_estimate(row), color='#107895', lw=0.8, alpha=0.8)
    a.axhline(0, color='k', lw=1.5, label=r'exact $\Delta F = 0$')
    a.axhline(W.mean(), color='#e07b00', ls='--', lw=1.5, label=r'mean work $\langle W \rangle$')
    if np.exp(W.mean() / kBT) < n_each:
        a.axvline(np.exp(W.mean() / kBT), color='0.4', ls=':', lw=1.5, label=r'$N = e^{\beta W_{\rm diss}}$')
    a.set(xlabel='number of trajectories $N$', ylim=(-3, 18),
          title=rf'$L = {dist:g}\,\sigma$, $\tau = {tau:g}\,\tau_r$:  $W_{{\rm diss}} = {W.mean():.1f}\,k_BT$')
ax[0].set_ylabel(r'estimate of $\Delta F$ / $k_BT$')
ax[0].legend(frameon=False, fontsize=9, loc='upper right')
fig.tight_layout()
plt.show()
```

Each blue line is the estimate $-k_B T \ln \big[ \tfrac{1}{N} \sum_i e^{-\beta W_i} \big]$ as trajectories accumulate, for eight independent experiments. With one trajectory the estimate is that trajectory's work. As more are added it moves down from the mean work (dashed) towards $\Delta F$ (solid), in jumps: each jump is the arrival of one rare low-work trajectory that suddenly dominates the sum. The dotted line marks $N = e^{\beta W_{\text{diss}}}$, and the estimates only begin to settle well beyond it. For gentle dragging a few hundred trajectories are enough. For the third protocol, a longer and faster drag that dissipates about $15\, k_B T$, the required number is beyond $e^{15} \approx 3 \times 10^6$: after 25 000 trajectories most of the estimates are still 1 to 3 $k_B T$ too high, and they disagree with one another. With a finite sample the Jarzynski estimator is typically **biased** upwards, and the bias is invisible unless you repeat the experiment.

This sets the practical rule: the Jarzynski equality is exact at any speed, but it is useful only when the dissipated work is no more than a few $k_B T$.

## A free energy difference: tightening the trap

The dragged trap has $\Delta F = 0$ and Gaussian work. For a case with neither, keep the trap in place and change its stiffness from $k_0$ to $k_1$:

$$
U(x, \lambda) = \tfrac{1}{2} \lambda x^2, \qquad \lambda: \; k_0 \to k_1 .
$$

The partition function of a harmonic trap is $Z = \sqrt{2\pi k_B T/k}$, so tightening the trap costs

$$
\Delta F = -k_B T \ln \frac{Z_1}{Z_0} = \frac{k_B T}{2} \ln \frac{k_1}{k_0} .
$$

This is purely entropic: the particle is confined to a smaller region. The work along a trajectory is $W = \tfrac{1}{2} \int \dot{\lambda}\, x^2 \, dt$, which is quadratic in a Gaussian variable and so not Gaussian. In the limit of instantaneous switching, $W = \tfrac{1}{2}(k_1 - k_0)\, x^2$ with $x$ drawn from the initial equilibrium, and

$$
P(W) = \frac{e^{-W/s}}{\sqrt{\pi s W}}, \quad W > 0, \qquad s = \frac{(k_1 - k_0)}{k_0}\, k_B T ,
$$

a distribution with a divergence at $W = 0$ and a long exponential tail.

```{code-cell} python
:tags: [hide-input]
k0, k1 = 1.0, 4.0
dF = 0.5 * kBT * np.log(k1 / k0)

def U_stiff(x, lam):
    return 0.5 * lam * x**2

def stiffen(k_start, k_end, tau, n_traj, n_steps=200, seed=0):
    '''Work of n_traj trajectories when the trap stiffness goes from k_start to k_end in time tau.'''
    rng = np.random.default_rng(seed)
    x0 = rng.normal(0.0, np.sqrt(kBT / k_start), n_traj)
    dt = tau / n_steps
    relax = lambda x, lam, rng: ou_step(x, 0.0, lam, dt, rng)
    return switch_work(U_stiff, relax, np.linspace(k_start, k_end, n_steps + 1), x0, rng)

W_fast = stiffen(k0, k1, tau=1e-9, n_traj=100000, n_steps=1, seed=2)     # one step: free-energy perturbation
W_mid = stiffen(k0, k1, tau=1.0, n_traj=100000, seed=2)
W_slow = stiffen(k0, k1, tau=30.0, n_traj=100000, seed=2)

print(f'exact Delta F = (kT/2) ln(k1/k0) = {dF:.4f}\n')
print('protocol         <W>     -kT ln<exp(-W/kT)>    fraction with W < Delta F')
for name, W in [('instantaneous', W_fast), ('tau = 1', W_mid), ('tau = 30', W_slow)]:
    print(f'{name:14s} {W.mean():6.3f} {-kBT * np.log(np.mean(np.exp(-W / kBT))):16.4f} {np.mean(W < dF):20.3f}')
```

```{code-cell} python
:tags: [hide-input]
# fig: ft_stiffness
# Work distributions for tightening the trap at three speeds, with Delta F and the mean work marked
fig, ax = plt.subplots(1, 3, figsize=(12.5, 3.7), sharey=True)
bins = np.linspace(0, 4.5, 91)
w = np.linspace(0.004, 4.5, 500)
s = (k1 - k0) / k0 * kBT
for a, W, title in zip(ax, [W_fast, W_mid, W_slow],
                       ['instantaneous', r'$\tau = \tau_r$', r'$\tau = 30\,\tau_r$']):
    a.hist(W, bins=bins, density=True, alpha=0.4, color='#107895')
    a.axvline(dF, color='k', lw=2, label=r'$\Delta F$')
    a.axvline(W.mean(), color='#e07b00', lw=2, ls='--', label=r'$\langle W \rangle$')
    a.set(xlabel=r'work $W/k_BT$', title=title, xlim=(0, 4.5), ylim=(0, 3.2), xticks=[0, 1, 2, 3, 4])
ax[0].plot(w, np.exp(-w / s) / np.sqrt(np.pi * s * w), color='#C8102E', lw=1.8, label='exact')
ax[0].set_ylabel(r'$P(W)$')
ax[0].legend(frameon=False)
fig.tight_layout()
plt.show()
```

The mean work drops from $1.5\, k_B T$ for the instantaneous switch to just above $\Delta F = 0.693\, k_B T$ for the slow one, and the distribution changes from a strongly skewed one to a narrow peak around $\Delta F$. In every case the exponential average returns $\Delta F$ to within the sampling error, and about half of the trajectories have $W < \Delta F$.

## The Crooks fluctuation theorem

The Jarzynski equality uses one process. A sharper statement compares a process with its reverse.

- **Forward** process: start in equilibrium at $\lambda_0$ and run the protocol $\lambda_0 \to \lambda_1$. The work has the distribution $P_F(W)$.
- **Reverse** process: start in equilibrium at $\lambda_1$ and run the protocol backwards in time, $\lambda_1 \to \lambda_0$. The work has the distribution $P_R(W)$.

:::{important} **Crooks fluctuation theorem (1999)**

$$
\frac{P_F(W)}{P_R(-W)} = e^{\beta (W - \Delta F)}
$$
:::

In words: seeing work $W$ in the forward process is more likely than seeing $-W$ in the reverse process by a factor that is exponential in the dissipated work $W - \Delta F$. Three consequences follow at once.

- **The crossing point is $\Delta F$.** The two distributions $P_F(W)$ and $P_R(-W)$ are equal exactly at $W = \Delta F$. This locates the free energy difference without any exponential average.
- **A straight line.** $\ln [P_F(W)/P_R(-W)] = \beta (W - \Delta F)$ is linear in $W$ with slope $\beta$: a thermometer and a free energy measurement in one plot.
- **Jarzynski follows.** Multiply by $P_R(-W)\, e^{-\beta W}$ and integrate over $W$: $\int P_F(W)\, e^{-\beta W} dW = e^{-\beta \Delta F} \int P_R(-W)\, dW = e^{-\beta \Delta F}$.

For the tightened trap the reverse process is loosening, $k_1 \to k_0$, starting from equilibrium in the tight trap. Loosening returns work, so $W$ is negative in the reverse process.

```{code-cell} python
:tags: [hide-input]
tau = 1.0
W_F = stiffen(k0, k1, tau, n_traj=200000, seed=7)          # forward: tighten
W_R = stiffen(k1, k0, tau, n_traj=200000, seed=8)          # reverse: loosen

print(f'forward:  <W> = {W_F.mean():+.3f}    reverse: <W> = {W_R.mean():+.3f}    Delta F = {dF:.3f}')
print(f'Jarzynski, forward: {-kBT * np.log(np.mean(np.exp(-W_F / kBT))):+.4f}   '
      f'reverse: {-kBT * np.log(np.mean(np.exp(-W_R / kBT))):+.4f}')
```

```{code-cell} python
:tags: [hide-input]
# fig: ft_crooks
# Crooks: the forward and reverse work distributions cross at Delta F, and their log ratio is a straight line
bins = np.linspace(0, 3.6, 61)
centers = 0.5 * (bins[1:] + bins[:-1])
nF, _ = np.histogram(W_F, bins=bins)
nR, _ = np.histogram(-W_R, bins=bins)
pF = nF / (len(W_F) * np.diff(bins))
pR = nR / (len(W_R) * np.diff(bins))

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].stairs(pF, bins, color='#107895', lw=2, label=r'forward (tighten): $P_F(W)$')
ax[0].stairs(pR, bins, color='#C8102E', lw=2, label=r'reverse (loosen): $P_R(-W)$')
ax[0].axvline(dF, color='k', lw=1.5, ls='--')
ax[0].text(dF + 0.06, 1.55, r'$\Delta F = \frac{k_BT}{2}\ln\frac{k_1}{k_0}$', fontsize=11)
ax[0].set(xlabel=r'work $W/k_BT$', ylabel='probability density', xlim=(0, 3.6),
          title='The two distributions cross at $\\Delta F$')
ax[0].legend(frameon=False, loc='center right')

ok = (nF > 100) & (nR > 100)
ax[1].plot(centers[ok], np.log(pF[ok] / pR[ok]), 'o', color='#107895', ms=5, label='simulation')
ax[1].plot(centers, (centers - dF) / kBT, 'k-', lw=1.5, label=r'$\beta\,(W - \Delta F)$')
ax[1].axhline(0, color='0.6', lw=0.8)
ax[1].axvline(dF, color='k', lw=1, ls='--')
ax[1].set(xlabel=r'work $W/k_BT$', ylabel=r'$\ln\,[P_F(W)/P_R(-W)]$', xlim=(0, 3.6),
          title='A straight line of slope $\\beta$')
ax[1].legend(frameon=False)
fig.tight_layout()
plt.show()
```

The two work distributions have quite different shapes, and neither is Gaussian. They cross at $\Delta F$, and the logarithm of their ratio falls on the line $\beta(W - \Delta F)$ with no adjustable parameter.

### Microscopic reversibility

Where does such a relation come from? From the same property that made Metropolis Monte Carlo work. In the [MCMC lecture](../4_ising/02_MCMC.md), detailed balance tied the probabilities of a move and its reverse to the Boltzmann factor of the energy change. Overdamped Langevin dynamics has the same property, step by step.

Take one short step $x \to x'$ of duration $\Delta t$ in a fixed potential, with force $F = -\partial U/\partial x$. The displacement is Gaussian, with mean $F(x)\Delta t/m\gamma$ and variance $2 D \Delta t$, where $D = k_B T/m\gamma$:

$$
P(x \to x') \propto \exp\left[ -\frac{\big(x' - x - F(x) \Delta t/m\gamma\big)^2}{4 D \Delta t} \right].
$$

Divide by the probability of the reverse step $x' \to x$. The quadratic terms in $x' - x$ cancel, and to leading order in $\Delta t$

$$
\frac{P(x \to x')}{P(x' \to x)} = \exp\left[ \beta\, \frac{F(x) + F(x')}{2}\, (x' - x) \right] = e^{-\beta [U(x') - U(x)]} = e^{-\beta Q},
$$

where $Q = U(x') - U(x)$ is the heat absorbed from the bath in the step. A step that releases heat into the bath ($Q < 0$) is more probable than its reverse by the factor $e^{\beta |Q|}$, that is, by the exponential of the entropy $|Q|/T$ gained by the bath, in units of $k_B$.

Chain the steps together. For a whole trajectory $x(t)$ driven by a protocol $\lambda(t)$, and the time-reversed trajectory $\tilde{x}(t) = x(\tau - t)$ driven by the reversed protocol:

:::{important} **Microscopic reversibility**

$$
\frac{\mathcal{P}_F[\,x(t) \mid x(0)\,]}{\mathcal{P}_R[\,\tilde{x}(t) \mid \tilde{x}(0)\,]} = e^{-\beta Q[x(t)]}
$$

The probability of a path, relative to the probability of the same path run backwards, is set by the heat it exchanges with the bath. The probability of a single Brownian path is written out in [Appendix A8](../appendix/a8_path_integrals.md).
:::

:::{admonition} **From microscopic reversibility to Crooks**
:class: dropdown

Use the discrete protocol of the simulation: work steps $\lambda_j \to \lambda_{j+1}$ at fixed $x_j$, alternating with heat steps $x_j \to x_{j+1}$ at fixed $\lambda_{j+1}$, with transition probability $T_{\lambda}(x \to x')$ that satisfies detailed balance with respect to $e^{-\beta U(x, \lambda)}$. The forward path starts from equilibrium at $\lambda_0$, the reverse path from equilibrium at $\lambda_n$:

$$
\frac{\mathcal{P}_F[x_0, \dots, x_n]}{\mathcal{P}_R[x_n, \dots, x_0]} = \frac{e^{-\beta [U(x_0, \lambda_0) - F_0]}}{e^{-\beta [U(x_n, \lambda_n) - F_n]}} \prod_{j=0}^{n-1} \frac{T_{\lambda_{j+1}}(x_j \to x_{j+1})}{T_{\lambda_{j+1}}(x_{j+1} \to x_j)} .
$$

Detailed balance turns each factor of the product into $e^{-\beta [U(x_{j+1}, \lambda_{j+1}) - U(x_j, \lambda_{j+1})]}$, and the product into $e^{-\beta Q}$. The prefactor is $e^{\beta (\Delta U - \Delta F)}$. With the first law, $\Delta U - Q = W$:

$$
\frac{\mathcal{P}_F[\text{path}]}{\mathcal{P}_R[\text{reversed path}]} = e^{\beta (W - \Delta F)} .
$$

The reversed path has work $-W$. Summing the forward probabilities over all paths with work $W$ gives $P_F(W)$ on the left and $e^{\beta(W - \Delta F)} P_R(-W)$ on the right, which is the Crooks theorem. Nothing in the argument requires the steps to be small: it holds exactly for the discrete protocol of work steps and heat steps, which is why the simulations above obey the theorems to within sampling error at any number of steps.
:::

The chain of ideas is worth stating in one line. Detailed balance (equilibrium, one step) becomes microscopic reversibility (a driven path and its reverse), which becomes the Crooks theorem (work distributions), which becomes the Jarzynski equality (one average), which becomes the second law (one inequality). Each step discards information.

## Entropy production and the arrow of time

Take the logarithm of the Crooks relation and average it over the forward process:

$$
\beta \big( \langle W \rangle_F - \Delta F \big) = \int P_F(W) \ln \frac{P_F(W)}{P_R(-W)}\, dW .
$$

The right side is a relative entropy, the Kullback–Leibler divergence of the [entropy lecture](../1_stats/Entropy.md) ([Appendix A6](../appendix/a6_large_deviations.md)). The same holds, with equality, at the level of whole paths.

:::{important} **Dissipation is relative entropy**

$$
\langle W \rangle - \Delta F = k_B T \; D_{\mathrm{KL}} \big( \mathcal{P}_F \,\big\|\, \mathcal{P}_R \big) \;\ge\; 0
$$

The dissipated work, in units of $k_B T$, is the relative entropy between the ensemble of forward paths and the ensemble of time-reversed paths of the reverse process.
:::

This gives the second law a meaning in terms of information. Relative entropy measures how easily samples from one distribution can be told apart from samples of another. So the dissipated work measures how easily a movie of the process can be told apart from a movie of the reverse process played backwards. A reversible process has $\mathcal{P}_F = \mathcal{P}_R$: the movie looks equally plausible in both directions and nothing is dissipated. The positivity of relative entropy *is* the second law, and the free expansion of a gas is irreversible for the same reason that the spreading Gaussian in the entropy lecture could be told apart from a contracting one.

It also makes the entropy production a property of a single trajectory. For a system that starts and ends in equilibrium at temperature $T$, the entropy of system plus bath changes by

$$
\Delta S_{\text{tot}} = \frac{W - \Delta F}{T}, \qquad \big\langle e^{-\Delta S_{\text{tot}}/k_B} \big\rangle = 1, \qquad \langle \Delta S_{\text{tot}} \rangle \ge 0 .
$$

Trajectories with negative entropy production exist, with exponentially small weight.

### Guessing the direction of time

Here is a game that makes the point concrete. A coin is tossed; on heads you are shown a movie of the forward process, on tails a movie of the reverse process played backwards. You measure the work $W$ in the movie. What is the probability that it was the forward process? Bayes' theorem with the Crooks relation gives

$$
P(\text{forward} \mid W) = \frac{P_F(W)}{P_F(W) + P_R(-W)} = \frac{1}{1 + e^{-\beta (W - \Delta F)}} .
$$

The answer depends only on the dissipated work of the movie, through a logistic function. If $W - \Delta F$ is many $k_B T$, you can be sure. If it is a fraction of $k_B T$, you can do little better than guess. The arrow of time is blurred over a range of a few $k_B T$.

```{code-cell} python
:tags: [hide-input]
# fig: ft_arrow
# Left: dissipated work equals kT times the relative entropy between forward and reverse work distributions.
# Right: the probability that a movie with work W shows the forward process.
tau_list = [1.0, 2.0, 4.0, 8.0, 16.0, 32.0]
diss, kl = [], []
bins_kl = np.concatenate([[0.0], np.logspace(-3, 1.5, 120)])       # fine bins near W = 0, wide ones in the tail
for i, tau_i in enumerate(tau_list):
    wf = stiffen(k0, k1, tau_i, n_traj=200000, n_steps=100, seed=20 + i)
    wr = stiffen(k1, k0, tau_i, n_traj=200000, n_steps=100, seed=40 + i)
    a, _ = np.histogram(wf, bins=bins_kl)
    b, _ = np.histogram(-wr, bins=bins_kl)
    good = (a > 0) & (b > 0)
    p, q = a / a.sum(), b / b.sum()
    kl.append(np.sum(p[good] * np.log(p[good] / q[good])))
    diss.append((wf.mean() - dF) / kBT)

fig, ax = plt.subplots(1, 2, figsize=(11, 3.9))
ax[0].semilogx(tau_list, diss, 'o-', color='#107895', ms=8, label=r'$\beta\,(\langle W\rangle_F - \Delta F)$, from the mean work')
ax[0].semilogx(tau_list, kl, 's', color='#C8102E', ms=9, mfc='none', mew=1.8,
               label=r'$D_{KL}\,(P_F(W)\,\|\,P_R(-W))$, from the histograms')
ax[0].set(xlabel=r'switching time $\tau/\tau_r$', ylabel='dissipation / $k_BT$', ylim=(0, 0.3),
          title='Dissipation is relative entropy')
ax[0].legend(frameon=False)

# the guessing game, with the forward and reverse runs at tau = 1 from the Crooks figure
edges = np.linspace(0, 3.6, 25)
mid = 0.5 * (edges[1:] + edges[:-1])
cF, _ = np.histogram(W_F, bins=edges)
cR, _ = np.histogram(-W_R, bins=edges)
keep = cF + cR > 400
ax[1].plot(mid[keep], cF[keep] / (cF[keep] + cR[keep]), 'o', color='#107895', ms=6, label='fraction of forward movies')
wd = np.linspace(-1.2, 3.2, 200)
ax[1].plot(wd + dF, 1 / (1 + np.exp(-wd / kBT)), 'k-', lw=1.5, label=r'$1/(1 + e^{-\beta(W - \Delta F)})$')
ax[1].axhline(0.5, color='0.6', lw=0.8)
ax[1].axvline(dF, color='k', lw=1, ls='--')
ax[1].set(xlabel=r'work in the movie, $W/k_BT$', ylabel=r'$P(\mathrm{forward} \mid W)$', xlim=(0, 3.6), ylim=(0, 1),
          title='Which way does time run?')
ax[1].legend(frameon=False, loc='lower right')
fig.tight_layout()
plt.show()
```

On the left, two independent estimates of the same quantity agree: the dissipated work from the mean of the forward runs, and the relative entropy computed from the histograms of forward and reverse work. Both go to zero for slow switching. At the fastest switching shown the histogram estimate begins to fall short, and for faster switching it fails, for the reason met above: the forward process produces large work values that the reverse process almost never mirrors, so the reverse histogram is empty where it is needed. On the right, the fraction of forward movies among all movies with a given work follows the logistic curve. With the modest dissipation of this protocol, less than $1\, k_B T$, the direction of time is hard to call.

## Run it live

The widget repeats a switching experiment on a Brownian bead and builds the work histogram, one trajectory at a time. Choose the protocol: **drag the trap** over a distance $3\sigma$ ($\Delta F = 0$), or **tighten the trap** from $k_0$ to $4 k_0$ ($\Delta F = k_B T \ln 2$). Then set the switching speed; the switching time is $\tau = 3\tau_r/\text{speed}$. Three markers show the true $\Delta F$, the mean work, and the Jarzynski estimate from the trajectories collected so far. The button **one at a time** switches to 20 or 200 extra repetitions per frame, to fill the histogram quickly.

- At low speed the three markers nearly coincide, and a large share of the trajectories falls below $\Delta F$ (the shaded region).
- Raise the speed. The mean work moves away from $\Delta F$, but the Jarzynski estimate returns to it once enough trajectories have been collected.
- Drag at the highest speed and lower the temperature. The dissipation is now many $k_B T$, and the estimate stays above $\Delta F$, dropping in jumps each time a rare low-work trajectory arrives.

```{anywidget} ../widgets/jarzynski_trap.mjs
{"speed": 1.0, "kT": 1.0}
```

## Free energies from experiments far from equilibrium

The fluctuation theorems changed how free energies are measured, in the laboratory and on the computer.

**Single-molecule pulling.** An RNA hairpin held between two beads can be unfolded by pulling the beads apart and refolded by bringing them together. The work, force integrated over the displacement of the trap, is a few tens of $k_B T$ and differs from pull to pull. Liphardt, Bustamante and co-workers (2002) used the Jarzynski equality to recover the unfolding free energy of a hairpin from pulls at rates where the work was clearly dissipative. Collin, Ritort and co-workers (2005) pulled and relaxed RNA molecules repeatedly and located $\Delta F$ at the crossing of the unfolding and refolding work histograms, the Crooks construction of the figure above. The Crooks route needs far fewer repetitions, because the crossing point lies where both histograms have data.

**Steered molecular dynamics.** The same experiment is done in simulation: a harmonic restraint is moved along a coordinate, for example pulling a ligand out of a binding pocket or an ion through a channel, and the work is recorded for many repetitions. The simulated pulls are many orders of magnitude faster than the laboratory ones, the dissipation is correspondingly large, and the convergence problem of the Jarzynski average is the main practical limitation.

**Free-energy calculations.** Thermodynamic integration, free-energy perturbation and non-equilibrium switching are now seen as one family, the slow, instantaneous and intermediate members of the same protocol. The best estimators combine forward and reverse work values, as the Crooks theorem suggests; Bennett's acceptance ratio method, widely used in computational chemistry, is the optimal way of doing so.

## Information, feedback and Maxwell's demon

Maxwell imagined a small being that watches the molecules of a gas and opens a trapdoor for the fast ones, creating a temperature difference without doing work. Szilard reduced the idea to a single molecule in a box: measure which half the molecule is in, insert a piston on the other side, and let the molecule push it out isothermally. Each cycle extracts work $k_B T \ln 2$ from a single heat bath, in apparent violation of the second law.

The framework of this lecture handles the demon without strain. A protocol that depends on the outcome of a measurement is a **feedback** protocol, and for it the second law is modified by the information gained. If the measurement shares mutual information $I$ (in nats) with the state of the system, then

$$
\langle W \rangle \ge \Delta F - k_B T \, I .
$$

This is the Sagawa–Ueda bound (2008); it also follows from their generalised Jarzynski equality (2010), $\langle e^{-\beta (W - \Delta F) - I} \rangle = 1$. A perfect measurement of one binary degree of freedom gives $I = \ln 2$, and the Szilard engine saturates the bound: $W = -k_B T \ln 2$ per cycle.

The second law survives because the demon's memory must be reset before the next cycle, and **Landauer's principle** states that erasing one bit dissipates at least $k_B T \ln 2$ of heat. The work gained from the information is paid back when the information is erased. Information is a thermodynamic resource, with an exchange rate of $k_B T \ln 2$ per bit. Both a Szilard-type engine and Landauer's bound have been realised in experiments on single colloidal particles, close relatives of our dragged bead.

## Steady states that never stop dissipating

Everything so far concerned a system driven from one equilibrium state to another. Many systems of interest never get to equilibrium at all. A Brownian particle on a ring pushed by a constant force $f$, the last example of the [Fokker–Planck lecture](01_langevin_fp.md), settles into a **non-equilibrium steady state**: its probability distribution no longer changes, but a current flows around the ring and heat is dissipated into the bath at the rate $f \langle v \rangle$, forever. On a ring without a potential that is $f^2/m\gamma$, and the entropy of the bath grows at the rate $f^2/(m\gamma T)$.

Detailed balance is broken in such a state: a trajectory once around the ring in the direction of the force is more probable than its reverse by $e^{\beta f \ell}$, with $\ell$ the circumference, exactly as microscopic reversibility prescribes. Molecular motors are the biological version. A kinesin walking along a microtubule is driven around a cycle of chemical states by the hydrolysis of ATP, which supplies a free energy of roughly $20\, k_B T$ per molecule under cellular conditions. A forward step is more probable than a backward step by the exponential of the entropy produced, and a motor that dissipated nothing would step backwards as often as forwards. Directed motion, like the direction of time itself, is paid for in dissipation.

## Takeaways

- **Work and heat are defined for single trajectories.** Work is the energy change from moving the control parameter, heat the energy change from the motion of the particle, and $\Delta U = W + Q$ holds path by path. For a small system the work is a random variable.
- **The second law constrains the mean.** $\langle W \rangle \ge \Delta F$, while single trajectories fall below $\Delta F$ with a probability bounded by $e^{-\beta \zeta}$ for a shortfall $\zeta$.
- **Jarzynski:** $\langle e^{-\beta W} \rangle = e^{-\beta \Delta F}$ at any switching speed. It contains thermodynamic integration (slow) and free-energy perturbation (instantaneous) as limits. Its estimator is dominated by rare low-work trajectories and needs of order $e^{\beta W_{\text{diss}}}$ repetitions.
- **Crooks:** $P_F(W)/P_R(-W) = e^{\beta(W - \Delta F)}$. Forward and reverse work distributions cross at $\Delta F$. The theorem follows from microscopic reversibility, the path version of detailed balance.
- **Dissipation is relative entropy** between forward and time-reversed path ensembles: irreversibility is the ability to tell a movie from its reverse.
- **Information counts.** Measurement and feedback lower the bound to $\Delta F - k_B T I$; erasing the record costs at least $k_B T \ln 2$ per bit.

## Problems

1. **A sudden jump of the trap.** A bead is in equilibrium in the trap $U = \tfrac{1}{2} k x^2$. At $t = 0$ the trap centre jumps instantly to $x = L$.
   - Show that the work is $W = \tfrac{1}{2} k L^2 - k L x$, with $x$ the position of the bead at the moment of the jump, and find the distribution $P(W)$.
   - Verify by direct integration that $\langle e^{-\beta W} \rangle = 1$, and that $\sigma_W^2 = 2 k_B T \langle W \rangle$.
   - For $L = 4\sigma$, what fraction of jumps has $W < 0$? Where was the bead in those cases? Roughly how many jumps would you need for the Jarzynski average to converge?

2. **Tightening and loosening.** For the trap whose stiffness is switched instantaneously between $k_0$ and $k_1 > k_0$:
   - Show by Gaussian integration that $\langle e^{-\beta W} \rangle = \sqrt{k_0/k_1}$ for tightening and $\sqrt{k_1/k_0}$ for loosening, in agreement with $\Delta F = \pm \tfrac{1}{2} k_B T \ln (k_1/k_0)$.
   - Find the mean dissipated work in each direction. They are not equal.
   - Show that for loosening, the variance of $e^{-\beta W}$ is infinite when $k_1 \ge 2 k_0$, while for tightening it is always finite. Which direction would you use to estimate $\Delta F$ with the Jarzynski equality? Connect your answer to the statement that the convergence of the forward estimator is controlled by the dissipation of the reverse process.

3. **Verify a dragged-trap simulation.** Write a simulation of an overdamped bead in a harmonic trap dragged a distance $L = 4\sigma$ at constant speed, with the Euler–Maruyama integrator, returning the work of each of $10^4$ trajectories. Do not trust it until it passes these tests, at switching times $\tau/\tau_r = 0.5, 2, 8, 32$:
   - the mean work matches the exact formula of this page;
   - the variance equals $2 k_B T \langle W \rangle$, and the histogram matches the Gaussian;
   - the Jarzynski estimate of $\Delta F$ is zero within its statistical error (estimate the error by splitting the trajectories into ten blocks).

   Then reduce the number of time steps per trajectory until one of the tests fails. Which fails first, and why does the exact harmonic update of this page not have this problem?

4. **Crooks for an anharmonic trap.** Simulate a bead in the quartic potential $U(x, \lambda) = \lambda x^4$, with $\lambda$ switched linearly from 1 to 16 in a time $\tau$, and the reverse process from 16 to 1. Use a Metropolis Monte Carlo move for the heat step.
   - Show analytically that $\Delta F = \tfrac{1}{4} k_B T \ln 16 = k_B T \ln 2$.
   - Check that the forward and reverse work histograms cross at this value, and that $\ln [P_F(W)/P_R(-W)]$ is a straight line of slope $\beta$.
   - Estimate $\Delta F$ three ways (Jarzynski forward, Jarzynski reverse, Crooks crossing) from 500 trajectories each. Repeat ten times. Which estimate scatters least?
   - Why is a Metropolis move a safer choice for the heat step than an Euler–Maruyama step?

5. **The arrow of time and the size of the system.**
   - You are shown a movie of a pulling experiment in which $W - \Delta F = 3\, k_B T$. What is the probability that it shows the forward process rather than the reverse process played backwards? What if $W - \Delta F = -3\, k_B T$?
   - A piston compresses a gas at 300 K. Use the bound $P(W < \Delta F - \zeta) \le e^{-\beta \zeta}$ to estimate the probability that the work falls below $\Delta F$ by as little as one nanojoule.
   - A Szilard engine operates with a measurement that reports the wrong half of the box with probability $\epsilon = 0.1$. The mutual information between the molecule's position and the outcome is $I = \ln 2 + \epsilon \ln \epsilon + (1 - \epsilon) \ln (1 - \epsilon)$. What is the largest average work that can be extracted per cycle, in units of $k_B T$?

## References

- C. Jarzynski, *Nonequilibrium equality for free energy differences*, Phys. Rev. Lett. **78**, 2690 (1997).
- G. E. Crooks, *Entropy production fluctuation theorem and the nonequilibrium work relation for free energy differences*, Phys. Rev. E **60**, 2721 (1999).
- K. Sekimoto, *Langevin equation and thermodynamics*, Prog. Theor. Phys. Suppl. **130**, 17 (1998).
- G. M. Wang, E. M. Sevick, E. Mittag, D. J. Searles and D. J. Evans, *Experimental demonstration of violations of the second law of thermodynamics for small systems and short time scales*, Phys. Rev. Lett. **89**, 050601 (2002).
- J. Liphardt, S. Dumont, S. B. Smith, I. Tinoco and C. Bustamante, *Equilibrium information from nonequilibrium measurements in an experimental test of Jarzynski's equality*, Science **296**, 1832 (2002).
- D. Collin, F. Ritort, C. Jarzynski, S. B. Smith, I. Tinoco and C. Bustamante, *Verification of the Crooks fluctuation theorem and recovery of RNA folding free energies*, Nature **437**, 231 (2005).
- T. Sagawa and M. Ueda, *Generalized Jarzynski equality under nonequilibrium feedback control*, Phys. Rev. Lett. **104**, 090602 (2010).
- C. Jarzynski, *Equalities and inequalities: irreversibility and the second law of thermodynamics at the nanoscale*, Annu. Rev. Condens. Matter Phys. **2**, 329 (2011). A readable review of everything on this page.
