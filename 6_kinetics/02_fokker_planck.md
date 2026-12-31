---
kernelspec:
  name: python3
  display_name: Python 3
---

# The Fokker-Planck Equation

[Slides for this lecture](https://dpotoyan.github.io/Statmech4ChemBio/slides/6_kinetics/02_fokker_planck.html)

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

- The probability density of an ensemble of Brownian particles obeys a deterministic equation, the **Fokker-Planck equation**. For overdamped motion it is called the **Smoluchowski equation**.
- It is the conservation of probability with a **current** that has two parts: **drift**, driven by the force, and **diffusion**, driven by the gradient of the density.
- **Equilibrium is zero current** at every point. That gives the Boltzmann distribution, provided $D = k_BT/m\gamma$, and it is the continuous form of **detailed balance**.
- Stationary is not the same as equilibrium. A particle driven around a ring reaches a **steady state with a current**, and it dissipates heat forever.
- The solution is a sum of **relaxation modes**, each with its own rate. A **gap** between the slowest rate and the others is what makes a rate constant.
- The **free energy** of the density, $F[p]$, can only decrease. Its excess over equilibrium is $k_BT$ times a relative entropy.

:::

### One equation for the whole ensemble

[Lecture 6.1](01_langevin.md) ended with an observation. One Langevin trajectory is random, but the histogram of many is smooth and reproducible. For the harmonic trap that histogram could be found exactly. Here is a case that cannot: the double well

$$
U(x) = (x^2 - 1)^2
$$

with minima at $x = \pm1$ and a barrier of height 1 at $x = 0$. The temperature is $k_BT = 0.25$, so the barrier is $4\,k_BT$. The units are reduced, with $m\gamma = 1$. All particles start on the outer slope of the left well, at $x_0 = -1.5$.

```{code-cell} python
:tags: [hide-input]
def euler_maruyama(x, force, kT, dt, n_steps, rng, m_gamma=1.0):
    """Advance an ensemble of overdamped particles (the array x) by n_steps of size dt.
    force: a function of x that returns -dU/dx.   D = kT / m_gamma."""
    D = kT / m_gamma
    for _ in range(n_steps):
        x = x + force(x) / m_gamma * dt + np.sqrt(2 * D * dt) * rng.standard_normal(x.size)
    return x

def fp_generator(U, kT, h, m_gamma=1.0, f=0.0, periodic=False):
    """Rate matrix L of the Smoluchowski equation on a grid of spacing h: dP/dt = L P.
    P[i] is the probability of grid point i. A particle hops to a nearest neighbor with a rate
    that obeys detailed balance for the potential U (an array) plus a constant force f."""
    D = kT / m_gamma
    dU = U[1:] - U[:-1] - f * h                                # energy change of a hop to the right
    L = np.diag(D / h**2 * np.exp(-dU / (2 * kT)), -1)         # L[i+1, i]: rate of the hop i -> i+1
    L += np.diag(D / h**2 * np.exp(+dU / (2 * kT)), +1)        # L[i, i+1]: rate of the hop i+1 -> i
    if periodic:                                               # the last point is a neighbor of the first
        dU_ring = U[0] - U[-1] - f * h
        L[0, -1] = D / h**2 * np.exp(-dU_ring / (2 * kT))
        L[-1, 0] = D / h**2 * np.exp(+dU_ring / (2 * kT))
    L -= np.diag(L.sum(axis=0))                                # columns sum to zero: probability is conserved
    return L

def steady_state(L):
    """The normalized solution of L P = 0."""
    A = L.copy()
    A[-1, :] = 1.0                                             # replace one equation by sum(P) = 1
    b = np.zeros(len(L)); b[-1] = 1.0
    return np.linalg.solve(A, b)

def fp_modes(L, P_eq):
    """Relaxation rates and modes of a rate matrix L that obeys detailed balance with P_eq.
    Returns the rates in increasing order, the modes r_k (columns of R) and the vectors l_k
    (columns of Lv) that project an initial condition on the modes: c_k = l_k . P(0)."""
    s = np.sqrt(P_eq)
    lam, Q = np.linalg.eigh(L * s[None, :] / s[:, None])       # symmetric form of L
    order = np.argsort(-lam)
    return -lam[order], s[:, None] * Q[:, order], Q[:, order] / s[:, None]

def fp_propagate(P0, t, rates, R, Lv):
    """The probabilities at time t, starting from P0."""
    return R @ (np.exp(-rates * t) * (Lv.T @ P0))
```

```{code-cell} python
:tags: [hide-input]
def U_dw(x): return (x**2 - 1)**2
def F_dw(x): return -4 * x * (x**2 - 1)

kT, x0 = 0.25, -1.5                                            # barrier of 4 kT, release point

# the Fokker-Planck equation on a grid
x_fp = np.linspace(-2, 2, 401)
h = x_fp[1] - x_fp[0]
P_eq = np.exp(-U_dw(x_fp) / kT); P_eq /= P_eq.sum()
rates, R, Lv = fp_modes(fp_generator(U_dw(x_fp), kT, h), P_eq)
P0 = np.zeros(len(x_fp)); P0[np.argmin(np.abs(x_fp - x0))] = 1.0

# the Langevin ensemble, observed at times spaced evenly on a logarithmic axis
N, dt = 20000, 0.005
t_snap = [0.05, 0.5, 10.0, 100.0]
n_obs = np.unique(np.round(np.concatenate([np.geomspace(0.01, 150, 36), t_snap]) / dt).astype(int))
t_obs = n_obs * dt
bins_dw = np.linspace(-2, 2, 81)
centers_dw = 0.5 * (bins_dw[1:] + bins_dw[:-1])
width = bins_dw[1] - bins_dw[0]

rng = np.random.default_rng(3)
x, n_now, counts_dw = np.full(N, x0), 0, []
for n in n_obs:
    x = euler_maruyama(x, F_dw, kT, dt, n - n_now, rng)
    n_now = n
    counts_dw.append(np.histogram(x, bins=bins_dw)[0])
counts_dw = np.array(counts_dw)                                # counts_dw[k]: histogram at t_obs[k]
mean_sim = (counts_dw * centers_dw).sum(axis=1) / N
right_sim = counts_dw[:, 40:].sum(axis=1) / N                  # fraction of particles with x > 0
print("fraction of the particles in the right well")
for t in [0.5, 10, 100]:
    print(f"   t = {t:5.1f}:  {right_sim[np.argmin(np.abs(t_obs - t))]:.3f}")
```

```{code-cell} python
:tags: [hide-input]
# fig: fp_double_well
fig, axes = plt.subplots(2, 2, figsize=(10, 6.2), sharex=True, sharey=True,
                         gridspec_kw={"wspace": 0.08, "hspace": 0.12})
for ax, t_show in zip(axes.flat, t_snap):
    k = np.argmin(np.abs(t_obs - t_show))
    ax.bar(centers_dw, counts_dw[k] / N / width, width=width, color=TEAL, alpha=0.45)
    ax.plot(x_fp, P_eq / h, color=GRAY, lw=1.3, ls=":")
    ax.plot(x_fp, fp_propagate(P0, t_show, rates, R, Lv) / h, color=CARDINAL, lw=1.6)
    ax.plot(x_fp, 0.35 * U_dw(x_fp), color=GRAY, lw=1, alpha=0.6)
    ax.text(0.03, 0.9, f"$t = {t_show:g}$", transform=ax.transAxes)
    ax.set_xlim(-2, 2); ax.set_ylim(0, 4.3)
axes[0, 1].text(1.9, 3.8, "Langevin ensemble", color=TEAL, ha="right")
axes[0, 1].text(1.9, 3.35, "Fokker-Planck", color=CARDINAL, ha="right")
axes[0, 1].text(1.9, 2.9, "Boltzmann", color=GRAY, ha="right")
axes[1, 0].text(0, 0.47, "$U(x)$", color=GRAY, ha="center")
for ax in axes[1]: ax.set_xlabel("position $x$")
for ax in axes[:, 0]: ax.set_ylabel("$p(x, t)$")
plt.show()
```

Fig. Relaxation in a double well. Bars: the histogram of 20 000 Langevin trajectories at four times. Red line: the solution of the Fokker-Planck equation of this lecture. Dotted: the Boltzmann distribution. Thin gray line: the potential, not to scale.

- **The red line is not a fit.** It is the solution of a deterministic equation, with the same potential and temperature and no adjustable number.
- **The relaxation has two stages.** By $t = 0.5$ the particles have slid into the left well and taken its local Boltzmann shape, as if the right well did not exist.
- **Filling the right well takes a hundred times longer.** At $t = 10$ it holds an eighth of the particles, and only at $t = 100$ is it nearly full.

Three questions follow.

- What equation does the density obey, and why is its final state the Boltzmann distribution?
- Is a state that no longer changes always an equilibrium state?
- Why are there two time scales, and is there a quantity that measures how far the ensemble still has to go?

### Probability is conserved

Particles are neither created nor destroyed, so the density can change at a point only because probability flows in or out. This is the continuity equation of Lecture 6.1, with a **probability current** $J(x, t)$ in place of the flux of particles. Everything specific to Brownian motion goes into the current, and the overdamped Langevin equation says what it is. Each of its two terms moves probability.

- **Drift.** The force pushes every particle at $x$ with the velocity $-U'(x)/m\gamma$. A density $p$ that moves with this velocity carries the current $-U'p/m\gamma$.
- **Diffusion.** The noise makes particles spread from where there are many to where there are few. This is Fick's law, $-D\,\partial p/\partial x$.

:::{important} **Smoluchowski equation**

$$
\frac{\partial p}{\partial t} = -\frac{\partial J}{\partial x}, \qquad J = -\frac{1}{m\gamma}\frac{dU}{dx}\, p - D\, \frac{\partial p}{\partial x}
$$

- $p(x, t)$: the probability density of the position. $J(x, t)$: the **probability current**, the net probability that crosses $x$ per unit time.
- The first term of the current is the **drift**, the second is **diffusion**. With $U = 0$ the equation is the diffusion equation.
- It is the **Fokker-Planck equation** of the overdamped Langevin equation. The two describe the same motion: one gives a random trajectory, the other the density of the ensemble.
- The equation is linear in $p$ and of first order in time. The density at one time fixes it at all later times.

:::

The argument above is physical. The dropdown derives the equation from the statistics of one short step.

:::{tip} **Going further: from the short step to the Fokker-Planck equation**
:class: dropdown

**Step 1: one short step.** The noise has no memory, so the density at $t + \Delta t$ follows from the density at $t$ by the Chapman-Kolmogorov equation. Let $w(\Delta \mid x)$ be the probability density of a displacement $\Delta$ in the time $\Delta t$, starting from $x$. A particle that arrives at $x$ started at $x - \Delta$:

$$
p(x, t + \Delta t) = \int p(x - \Delta, t)\, w(\Delta \mid x - \Delta)\, d\Delta
$$

**Step 2: expand in the starting point.** The integrand depends on $x - \Delta$ in two places. Expand it in a Taylor series around $x$:

$$
p(x - \Delta, t)\, w(\Delta \mid x - \Delta) = \sum_{n=0}^{\infty} \frac{(-\Delta)^n}{n!} \frac{\partial^n}{\partial x^n} \Big[ p(x, t)\, w(\Delta \mid x) \Big]
$$

**Step 3: integrate over the displacement.** The term $n = 0$ gives $p(x, t)$, because $w$ is normalized. The others contain the moments $\langle \Delta^n \rangle_x = \int \Delta^n\, w(\Delta \mid x)\, d\Delta$:

$$
p(x, t + \Delta t) - p(x, t) = \sum_{n=1}^{\infty} \frac{(-1)^n}{n!} \frac{\partial^n}{\partial x^n} \Big[ \langle \Delta^n \rangle_x\; p(x, t) \Big]
$$

**Step 4: take the moments from the Langevin equation.** Over a short step, $\Delta = -U'(x)\,\Delta t/m\gamma + \sqrt{2D\Delta t}\;g$ with a Gaussian number $g$:

$$
\langle \Delta \rangle_x = -\frac{U'(x)}{m\gamma}\, \Delta t, \qquad \langle \Delta^2 \rangle_x = 2 D\, \Delta t + \mathcal{O}(\Delta t^2)
$$

All higher moments are of order $\Delta t^2$ or smaller.

**Step 5: divide by $\Delta t$ and let it go to zero.** Only two terms survive:

$$
\frac{\partial p}{\partial t} = \frac{\partial}{\partial x}\left[ \frac{U'(x)}{m\gamma}\, p \right] + D\,\frac{\partial^2 p}{\partial x^2}
$$

- The first moment per unit time is the drift. Half the second moment per unit time is the diffusion coefficient.
- The series is the **Kramers-Moyal expansion**. It stops after two terms because the noise is Gaussian and has no memory.
- Here $D$ does not depend on $x$. When it does, the noise term needs more care (the conventions of Itô and Stratonovich), which this course does not need.
:::

:::{tip} **Going further: with inertia, the Klein-Kramers equation**
:class: dropdown

The Langevin equation with inertia describes a point $(x, v)$, and its ensemble has a density $P(x, v, t)$ in phase space.

**Step 1: Newton's equations move the density along the trajectories.** Without a bath, $\dot{x} = v$ and $m\dot{v} = -U'$, and the density is carried along (Liouville's equation):

$$
\frac{\partial P}{\partial t} = -v \frac{\partial P}{\partial x} + \frac{1}{m}\frac{dU}{dx} \frac{\partial P}{\partial v}
$$

**Step 2: friction and noise act on the velocity alone.** The velocity of a free Langevin particle is an Ornstein-Uhlenbeck process with drift $-\gamma v$ and a diffusion coefficient $\gamma k_BT/m$ in velocity space. Adding its Fokker-Planck terms gives the **Klein-Kramers equation**:

$$
\frac{\partial P}{\partial t} = -v \frac{\partial P}{\partial x} + \frac{U'}{m} \frac{\partial P}{\partial v} + \gamma \frac{\partial}{\partial v}\left( v P + \frac{k_B T}{m} \frac{\partial P}{\partial v} \right)
$$

**Step 3: the stationary solution.** Insert the canonical distribution. The bracket vanishes because $\partial P/\partial v = -(mv/k_BT)P$, and the first two terms cancel each other:

$$
P_{\rm eq}(x, v) \propto \exp\left[-\frac{1}{k_BT}\left(\frac{mv^2}{2} + U(x)\right)\right]
$$

- At large $\gamma$ the velocity relaxes at once, and integrating over $v$ gives the Smoluchowski equation for $p(x, t) = \int P\,dv$.
- [Lecture 6.4](04_rates.md) needs this equation to find reaction rates at moderate and low friction.
:::

### Equilibrium is zero current

A stationary density has $\partial p/\partial t = 0$, so the current is the same at every $x$. If the particle is confined, no probability flows at $x \to \pm\infty$, and a current that is constant and vanishes somewhere vanishes everywhere. Setting $J = 0$,

$$
D\, \frac{dp}{dx} = -\frac{1}{m\gamma} \frac{dU}{dx}\, p \quad \Longrightarrow \quad p(x) \propto \exp\left[ -\frac{U(x)}{m \gamma D} \right]
$$

This is the Boltzmann distribution if and only if $m\gamma D = k_BT$.

:::{important} **Equilibrium**

$$
J(x) = 0 \ \text{ for all } x \quad \Longleftrightarrow \quad p_{\rm eq}(x) = \frac{e^{-\beta U(x)}}{Z}, \qquad D = \frac{k_BT}{m\gamma}
$$

- The **Einstein relation** is not an extra assumption here. It is what the mobility and the diffusion coefficient must obey for the particle to equilibrate at the temperature $T$.
- Equilibrium is not the absence of motion. Drift pushes probability downhill, diffusion spreads it back uphill, and the two currents cancel **at every point**.
- With the Einstein relation the current is $J = -D\,e^{-\beta U}\,\partial_x\big(e^{\beta U}p\big)$. It vanishes exactly when $e^{\beta U}p$ is constant.
- With the local chemical potential $\mu(x, t) = U(x) + k_BT\ln p(x, t)$ the current is $J = -(p/m\gamma)\,\partial_x\mu$. Probability flows down the gradient of $\mu$, and equilibrium is a uniform chemical potential.

:::

```{code-cell} python
:tags: [hide-input]
# fig: fp_current
def gauss_density(u, mean, var):
    return np.exp(-(u - mean)**2 / (2 * var)) / np.sqrt(2 * np.pi * var)

kappa_c, kT_c, x0_c = 1.0, 0.5, 2.0                            # the trap of Lecture 6.1, with m gamma = 1
xg = np.linspace(-3, 4, 500)
fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True, gridspec_kw={"wspace": 0.08})
panels = [(x0_c * np.exp(-0.5), kT_c / kappa_c * (1 - np.exp(-1.0))), (0.0, kT_c / kappa_c)]
for a, (mean, var) in zip([ax, bx], panels):
    p = gauss_density(xg, mean, var)
    J_drift = -kappa_c * xg * p                                # mobility 1
    J_diff = kT_c * (xg - mean) / var * p                      # -D dp/dx for a Gaussian
    a.fill_between(xg, 0, p, color=GRAY, alpha=0.2, lw=0)
    a.plot(xg, J_drift, color=TEAL, lw=1.8)
    a.plot(xg, J_diff, color=ORANGE, lw=1.8)
    a.plot(xg, J_drift + J_diff, color=CARDINAL, lw=1.8, ls="--")
    a.axhline(0, color=GRAY, lw=0.8)
    a.set_xlim(-2.5, 3.5); a.set_xlabel("position $x$")
ax.set_ylabel("current, density")
ax.text(-2.3, 0.52, r"relaxing, $t = 0.5\,\tau$")
bx.text(-2.3, 0.52, "equilibrium")
ax.text(1.25, 0.64, "$p(x, t)$", color=GRAY, ha="center")
ax.text(2.3, -0.52, "drift", color=TEAL)
ax.text(2.25, 0.3, "diffusion", color=ORANGE)
ax.text(-0.75, -0.45, "total $J$", color=CARDINAL)
plt.show()
```

Fig. The drift current, the diffusion current and their sum for the Ornstein-Uhlenbeck process of Lecture 6.1. The gray area is the density. Left: during relaxation. Right: at equilibrium.

- **Left: the cloud is still on its way to the center.** Drift carries it to the left, diffusion carries probability outward from the peak, and the sum is a net current to the left.
- **Right: the cloud has arrived.** Drift points inward on both sides, diffusion outward, and they cancel at every $x$, not only on average.

This pointwise cancellation is **detailed balance**, the condition that the Metropolis algorithm of [Lecture 4.3](../4_ising/02_MCMC.md) was built to obey. There the flow of probability from state $i$ to state $j$ equals the reverse flow, for every pair of states. Here the states are neighboring positions, and the net flow between them is the current $J(x)$. Brownian motion in a potential and a Metropolis chain have the same stationary distribution for the same reason.

:::{note} **Example: how high does a suspension reach?**

Polystyrene beads of radius $0.5\ \mu\text{m}$ and density $1.05\ \text{g/cm}^3$ are suspended in water (density $0.997\ \text{g/cm}^3$) at 298 K. Find the stationary density above the bottom of the container, and the speed at which a bead far from the bottom settles.

**Solution.** The potential is $U(z) = m_bgz$ with the buoyant mass

$$
m_b = \tfrac43\pi a^3\,(1050 - 997)\ \text{kg/m}^3 = 2.8\times10^{-17}\ \text{kg}
$$

The bottom is a wall, so the stationary state has $J = 0$ and is the Boltzmann distribution, $p(z) \propto e^{-z/\ell}$ with

$$
\ell = \frac{k_BT}{m_bg} = \frac{4.11\times10^{-21}}{(2.8\times10^{-17})(9.81)} = 15\ \mu\text{m}
$$

Far from the bottom the density is uniform, there is no diffusion current, and the bead settles with the drift velocity

$$
v_d = \frac{m_bg}{m\gamma} = \frac{2.7\times10^{-16}}{8.4\times10^{-9}} = 32\ \text{nm/s}
$$

The two numbers are tied by the Einstein relation: $D/v_d = k_BT/m_bg = \ell$. Measuring the settling speed and the height of the cloud gives $k_BT$ without knowing the friction. Perrin counted grains at different heights under his microscope and obtained Avogadro's number in this way as well.
:::

### A steady state that is not equilibrium

In a confined geometry the only stationary state has $J = 0$. On a **ring** a constant current can flow forever.

Put the particle on a circle of circumference $L = 2\pi$ with the periodic potential $U(x) = U_0\cos x$, and add a constant force $f$ that pushes it around the ring. This is a colloidal bead dragged around a circular trap, or a simple model of a molecular motor that steps along a periodic track. The total force $f - U'(x)$ is not the derivative of any periodic potential: once around the ring it does the work $fL$.

:::{important} **Non-equilibrium steady state**

$$
J = \frac{f - U'(x)}{m\gamma}\, p - D\, \frac{\partial p}{\partial x} = \text{constant} \ne 0, \qquad \langle v\rangle = JL
$$

- $f$: a constant force around the ring. $L$: its circumference. $\langle v\rangle$: the mean velocity of the particle.
- The density is stationary, and it is **not** the Boltzmann distribution of any potential on the ring.
- **Detailed balance is broken.** More probability crosses every point forward than backward.
- The force does work at the rate $f\langle v\rangle$, and friction hands it to the bath as heat. Entropy is produced at the rate $f\langle v\rangle/T$, although nothing in the state of the particle changes.

:::

:::{tip} **Going further: the current on the ring in closed form**
:class: dropdown

Collect the periodic potential and the constant force in the tilted potential $V(x) = U(x) - fx$. It is not periodic: $V(x + L) = V(x) - fL$.

**Step 1: write the current with the tilted potential.** With the Einstein relation,

$$
J = -D\, e^{-\beta V(x)}\, \frac{d}{dx}\Big( e^{\beta V(x)}\, p(x) \Big)
$$

**Step 2: integrate over one turn**, from $x$ to $x + L$, with $J$ constant:

$$
e^{\beta V(x + L)}\,p(x + L) - e^{\beta V(x)}\,p(x) = -\frac{J}{D} \int_x^{x + L} e^{\beta V(y)}\, dy
$$

**Step 3: use that the density is periodic and the tilted potential is not**, $p(x + L) = p(x)$ and $V(x + L) = V(x) - fL$:

$$
p(x) = \frac{J}{D}\; \frac{1}{1 - e^{-\beta fL}} \int_x^{x + L} e^{\beta [V(y) - V(x)]}\, dy
$$

**Step 4: normalize**, $\int_0^L p\,dx = 1$, and solve for the current:

$$
J = \frac{D\left(1 - e^{-\beta fL}\right)}{\displaystyle\int_0^L dx \int_x^{x + L} dy\; e^{\beta [V(y) - V(x)]}}
$$

- Without a force the numerator vanishes: no current, and step 3 reduces to the Boltzmann distribution.
- Without a potential the double integral is $L\,(1 - e^{-\beta fL})/\beta f$, so $J = f/m\gamma L$ and $\langle v\rangle = f/m\gamma$.
- For a weak force the current is proportional to $f$, with a mobility reduced by the factor $L^2\big/\!\int_0^L e^{-\beta U}dx\int_0^L e^{\beta U}dx$. The barriers slow the particle down exponentially.
- The formula is due to Stratonovich (1958). The code below evaluates it and compares it with the numerical solution.
:::

```{code-cell} python
:tags: [hide-input]
U0, kT_ring, n_ring = 1.0, 0.5, 200
h_ring = 2 * np.pi / n_ring
x_ring = h_ring * np.arange(n_ring)
U_ring = U0 * np.cos(x_ring)

def ring_velocity(f):
    """Stationary density and mean velocity <v> = J L on the ring, from the rate matrix."""
    L = fp_generator(U_ring, kT_ring, h_ring, f=f, periodic=True)
    P = steady_state(L)
    J = L[1, 0] * P[0] - L[0, 1] * P[1]                        # net flow through one bond, the same for all
    return P / h_ring, J * 2 * np.pi

def ring_velocity_exact(f, n=4000):
    """The closed form of the dropdown, by numerical integration."""
    xs = 2 * np.pi * (np.arange(n) + 0.5) / n
    V = lambda u: (U0 * np.cos(u) - f * u) / kT_ring
    inner = np.array([np.sum(np.exp(V(x + xs) - V(x))) for x in xs]) * (2 * np.pi / n)
    J = kT_ring * (1 - np.exp(-f * 2 * np.pi / kT_ring)) / (np.sum(inner) * 2 * np.pi / n)
    return J * 2 * np.pi

# Langevin simulation of the same ring: 2000 particles for each force
f_sim = np.array([0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0])
rng = np.random.default_rng(2)
dt_ring, N_ring, bins_ring = 0.01, 2000, np.linspace(0, 2 * np.pi, 41)
v_sim, hist_ring = [], {}
for f in f_sim:
    force = lambda x, f=f: U0 * np.sin(x) + f                  # -dU/dx + f
    x = euler_maruyama(rng.uniform(0, 2 * np.pi, N_ring), force, kT_ring, dt_ring, 2000, rng)
    x_start, counts = x.copy(), np.zeros(len(bins_ring) - 1)
    for seg in range(80):                                      # 80 time units, sampled once per time unit
        x = euler_maruyama(x, force, kT_ring, dt_ring, 100, rng)
        counts += np.histogram(x % (2 * np.pi), bins=bins_ring)[0]
    v_sim.append(np.mean(x - x_start) / 80.0)
    hist_ring[f] = counts / counts.sum() / (bins_ring[1] - bins_ring[0])
v_sim = np.array(v_sim)

print("mean velocity on the ring")
print("  force    grid   closed form   Langevin")
for f, v in zip(f_sim, v_sim):
    print(f"{f:7.2f} {abs(ring_velocity(f)[1]):7.3f} {abs(ring_velocity_exact(f)):10.3f} {abs(v):11.3f}")
```

```{code-cell} python
:tags: [hide-input]
# fig: fp_ring
fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"wspace": 0.3})
centers = 0.5 * (bins_ring[1:] + bins_ring[:-1])
for f, color in zip([0.0, 0.75, 2.0], [GRAY, CARDINAL, TEAL]):
    p_ss, v = ring_velocity(f)
    ax.plot(x_ring, p_ss, color=color, lw=1.8)
    ax.plot(centers, hist_ring[f], "o", color=color, ms=3.5, alpha=0.8)
ax.plot(x_ring, 0.04 * U_ring + 0.06, color=GRAY, lw=1, ls=":")
ax.text(np.pi, 0.56, "$f = 0$", color=GRAY, ha="center")
ax.text(4.45, 0.37, "$f = 0.75$", color=CARDINAL)
ax.text(5.15, 0.29, "$f = 2$", color=TEAL)
ax.text(np.pi + 0.3, 0.035, "$U(x)$", color=GRAY)
ax.set_xlim(0, 2 * np.pi); ax.set_ylim(0, 0.75)
ax.set_xticks([0, np.pi, 2 * np.pi], ["0", r"$\pi$", r"$2\pi$"])
ax.set_xlabel("position on the ring $x$"); ax.set_ylabel("stationary density")

f_line = np.linspace(0, 3, 121)
f_det = np.linspace(U0, 3, 200)
bx.plot(f_line, f_line, color=GRAY, lw=1.2, ls="--")
bx.plot(f_det, np.sqrt(f_det**2 - U0**2), color=GRAY, lw=1.2, ls=":")
bx.plot(f_line, [ring_velocity(f)[1] for f in f_line], color=CARDINAL, lw=1.8)
bx.plot(f_sim, v_sim, "o", color=TEAL, ms=5)
bx.text(1.0, 1.6, "no potential", color=GRAY, ha="center")
bx.text(2.05, 0.95, "no noise", color=GRAY)
bx.set_xlim(0, 3); bx.set_ylim(0, 3)
bx.set_xlabel("driving force $f$"); bx.set_ylabel(r"mean velocity $\langle v\rangle$")
plt.show()
```

Fig. A driven particle on a ring with $U_0 = 1$ and $k_BT = 0.5$. Left: the stationary density for three forces. Right: the mean velocity against the force. Lines: the Fokker-Planck equation. Points: a Langevin simulation of 2000 particles. Dashed: the ring without a potential, $f/m\gamma$. Dotted: the particle without noise.

- **At $f = 0$ the density is the Boltzmann distribution**, peaked at the minimum of the potential, and no current flows.
- **With a force the density is pushed against the uphill side of the well.** No potential on the ring gives it as $e^{-\beta U}$.
- **A current flows for any force.** Without noise the particle would be stuck until $f$ exceeds the largest slope $U_0$. Thermal noise lets it hop over the barriers below that threshold.
- **At large force the potential stops mattering**, and the velocity approaches $f/m\gamma$.

[Lecture 6.5](05_master_equations.md) meets the same structure in chemistry, where a cycle of reactions is driven by the hydrolysis of ATP. [Lecture 6.6](06_fluctuation_theorems.md) makes the link between currents and entropy production quantitative.

### Hops on a grid

For any potential other than the harmonic one the Fokker-Planck equation needs a numerical method. A good one reads the equation as a statement about hops. Put the particle on a grid of points $x_i$ with spacing $h$, let $P_i(t)$ be the probability of point $i$, and allow hops between nearest neighbors only.

:::{important} **Master equation on a grid**

$$
\frac{dP_i}{dt} = \sum_{j = i \pm 1} \Big[ k_{j \to i}\, P_j - k_{i \to j}\, P_i \Big], \qquad k_{i \to j} = \frac{D}{h^2}\, e^{-\beta (U_j - U_i)/2}
$$

- $k_{i\to j}$: the rate of the hop from point $i$ to its neighbor $j$. The first term is the gain of point $i$, the second its loss.
- **Free diffusion.** With $U = 0$ every hop has the rate $D/h^2$, and this is the diffusion equation with the second derivative written as a difference.
- **Detailed balance.** The rates of every bond obey $k_{i\to j}/k_{j\to i} = e^{-\beta(U_j - U_i)}$, so the stationary solution is the Boltzmann distribution on the grid, exactly, for any spacing.
- As $h \to 0$ the equation becomes the Smoluchowski equation. In matrix form it reads $d\mathbf{P}/dt = \mathbf{L}\mathbf{P}$ with the **rate matrix** $\mathbf{L}$.

:::

An equation of this form, with probabilities of discrete states and rates of jumps between them, is called a **master equation**. Lecture 4.3 met it in discrete time, as a Markov chain. Here it is a numerical tool. In Lecture 6.5 the states are chemical ones and the master equation is the model itself. The red lines of the first figure and the stationary densities on the ring were computed in this way.

### Relaxation is a sum of modes

A linear equation with a constant matrix is solved by its eigenvectors. If $\mathbf{L}\,\mathbf{r}_k = -\lambda_k\,\mathbf{r}_k$, each eigenvector decays on its own, at its own rate.

:::{important} **Relaxation modes**

$$
p(x, t) = p_{\rm eq}(x) + \sum_{k \ge 1} c_k\, e^{-\lambda_k t}\, r_k(x), \qquad 0 = \lambda_0 < \lambda_1 \le \lambda_2 \le \dots
$$

- $r_k(x)$: the **relaxation modes**, the eigenfunctions of the Fokker-Planck equation. $\lambda_k$: their **relaxation rates**. $c_k$: coefficients set by the density at $t = 0$.
- The mode with $\lambda_0 = 0$ does not decay. It is the Boltzmann distribution, and every initial density contains it with the coefficient 1, because probability is conserved.
- Detailed balance guarantees that all rates are real and not negative: the density relaxes without oscillating.
- At long times only the slowest mode is left, and the approach to equilibrium is exponential with the rate $\lambda_1$.

:::

:::{tip} **Going further: the Fokker-Planck equation as a Schrödinger equation**
:class: dropdown

Why are the rates real? Because a change of variable turns the Fokker-Planck equation into a Schrödinger equation in imaginary time, and the energies of a Hamiltonian are real.

**Step 1: write the equation with the Einstein relation:**

$$
\frac{\partial p}{\partial t} = D\,\frac{\partial}{\partial x}\left(\beta U' p + \frac{\partial p}{\partial x}\right)
$$

**Step 2: divide out the square root of the Boltzmann factor**, $p(x, t) = e^{-\beta U(x)/2}\,\psi(x, t)$. The bracket becomes

$$
\beta U' p + \frac{\partial p}{\partial x} = e^{-\beta U/2}\left(\frac{\partial\psi}{\partial x} + \frac{\beta U'}{2}\,\psi\right)
$$

**Step 3: differentiate once more.** The first derivatives of $\psi$ cancel:

$$
\frac{\partial\psi}{\partial t} = D\,\frac{\partial^2\psi}{\partial x^2} - W(x)\,\psi, \qquad W(x) = D\left[\frac{(\beta U')^2}{4} - \frac{\beta U''}{2}\right]
$$

**Step 4: read it as quantum mechanics.** This is $\partial_t\psi = -\hat{H}\psi$ with the Hamiltonian $\hat{H} = -D\,\partial_x^2 + W(x)$, a kinetic energy plus a potential. Its eigenvalues are real, and they are the relaxation rates:

$$
\hat{H}\,\psi_k = \lambda_k\,\psi_k, \qquad r_k(x) = e^{-\beta U(x)/2}\,\psi_k(x)
$$

- The ground state is $\psi_0 = e^{-\beta U/2}$ with $\lambda_0 = 0$: the Boltzmann distribution. All other rates are positive.
- For the harmonic trap $W$ is again harmonic, and the levels are equally spaced: $\lambda_n = n/\tau$.
- For the double well $W$ has three minima, at the two wells and at the barrier top. The two lowest levels are split by tunneling between the outer two, and the small splitting is the rate of barrier crossing.
- A path integral over $\hat{H}$ ([Appendix C5](../appendix_c/05_path_integrals.md)) gives the probability of a whole trajectory. Lecture 6.6 uses that probability.
:::

:::{note} **Example: the modes of the trap**

In the harmonic trap of Lecture 6.1 the mean position decays as $e^{-t/\tau}$ and the variance relaxes as $e^{-2t/\tau}$. Explain both with the relaxation rates of the trap, $\lambda_n = n/\tau$.

**Solution.** The modes of the trap are the Boltzmann Gaussian times a polynomial of degree $n$. The mode $r_1 \propto x\,p_{\rm eq}$ is odd: adding it shifts the Gaussian to one side without changing its width. Its coefficient is therefore the mean position, which decays at

$$
\lambda_1 = \frac{1}{\tau}
$$

The mode $r_2 \propto (x^2 - \sigma^2)\,p_{\rm eq}$ is even: adding it makes the Gaussian wider or narrower. It carries the deviation of the variance from $k_BT/\kappa$, which decays at

$$
\lambda_2 = \frac{2}{\tau}
$$

The rates are equally spaced, so there is no gap, and no single rate dominates. The code below finds 0, 1, 2, 3, 4 in units of $1/\tau$ on the grid.
:::

```{code-cell} python
:tags: [hide-input]
x_tr = np.linspace(-5, 5, 501)                                 # the trap of Lecture 6.1: kappa = 1, kT = 0.5
P_tr = np.exp(-0.5 * x_tr**2 / 0.5); P_tr /= P_tr.sum()
rates_tr = fp_modes(fp_generator(0.5 * x_tr**2, 0.5, x_tr[1] - x_tr[0]), P_tr)[0]
print("harmonic trap, rates in units of 1/tau:", " ".join(f"{abs(r):.2f}" for r in rates_tr[:5]))
print(f"double well:  {rates[1]:.4f}, {rates[2]:.2f}, {rates[3]:.2f}"
      f"   (gap: a factor of {rates[2] / rates[1]:.0f})")
sel = (t_obs > 2) & (t_obs < 60)
k_fit = -np.polyfit(t_obs[sel], np.log(1 - 2 * right_sim[sel]), 1)[0]
print(f"filling of the right well, fitted to the Langevin ensemble: {k_fit:.3f}")
```

The double well is different. Two numbers summarize its ensemble: the mean position, and the fraction of the particles in the right well.

```{code-cell} python
:tags: [hide-input]
# fig: fp_timescales
t_line = np.geomspace(0.008, 200, 300)
P_line = np.array([fp_propagate(P0, t, rates, R, Lv) for t in t_line])
fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"wspace": 0.3})
ax.semilogx(t_line, P_line @ x_fp, color=CARDINAL, lw=1.6)
ax.semilogx(t_obs, mean_sim, "o", ms=4, color=TEAL)
ax.axhline(0, color=GRAY, lw=1, ls="--")
ax.text(0.011, -0.82, "slide into\nthe left well", color=GRAY)
ax.text(1.2, -0.5, "cross the\nbarrier", color=GRAY)
ax.set_xlim(0.008, 200); ax.set_ylim(-1.6, 0.15)
ax.set_xlabel("time $t$"); ax.set_ylabel(r"mean position $\langle x\rangle$")

t_lin = np.linspace(0, 150, 300)
bx.plot(t_lin, [fp_propagate(P0, t, rates, R, Lv)[x_fp > 0].sum() for t in t_lin], color=CARDINAL, lw=1.6)
bx.plot(t_lin, 0.5 * (1 - np.exp(-rates[1] * t_lin)), color=GRAY, lw=1.3, ls="--")
bx.plot(t_obs, right_sim, "o", ms=4, color=TEAL)
bx.axhline(0.5, color=GRAY, lw=1, ls=":")
bx.text(60, 0.3, r"$\frac{1}{2}\left(1 - e^{-\lambda_1 t}\right)$", color=GRAY)
bx.set_xlim(0, 150); bx.set_ylim(0, 0.55)
bx.set_xlabel("time $t$"); bx.set_ylabel("fraction in the right well")
plt.show()
```

Fig. Two time scales in the double well. Left: the mean position on a logarithmic time axis. Right: the fraction of the particles in the right well. Points: the Langevin ensemble. Red lines: the Fokker-Planck equation. Dashed: a single exponential with the slowest rate $\lambda_1$.

- **The mean position moves in two separate steps.** The first, over by $t \approx 0.5$, is relaxation inside the left well. The second, around $t \approx 30$, is the exchange between the wells.
- **In between the ensemble is in a local equilibrium**: Boltzmann within one well, far from Boltzmann overall.
- **The right well fills as a single exponential** with the rate $\lambda_1$, as in the first-order kinetics of a reaction $A \rightleftharpoons B$.

Both observations are properties of the relaxation rates.

```{code-cell} python
:tags: [hide-input]
# fig: fp_spectrum
fig, (ax, bx, cx) = plt.subplots(1, 3, figsize=(11.5, 3.6), gridspec_kw={"wspace": 0.38})
ax.semilogy(np.arange(2, 9), rates[2:9], "o", color=TEAL, ms=7)
ax.semilogy([1], rates[1:2], "o", color=CARDINAL, ms=8)
ax.annotate("", xy=(1.5, rates[2]), xytext=(1.5, rates[1]), arrowprops=dict(arrowstyle="<->", color=GRAY))
ax.text(1.75, np.sqrt(rates[1] * rates[2]), "gap: a factor\nof 100", color=GRAY, va="center")
ax.text(1.3, rates[1] * 0.5, "barrier crossing", color=CARDINAL)
ax.set_xlim(0.5, 8.5); ax.set_ylim(0.01, 60)
ax.set_xlabel("mode $k$"); ax.set_ylabel(r"relaxation rate $\lambda_k$")

sign = np.sign(R[300, :3])                                     # fix the arbitrary sign of each mode
bx.plot(x_fp, R[:, 0] * np.sign(R[:, 0].sum()) / h, color=GRAY, lw=1.6)
bx.plot(x_fp, R[:, 1] * sign[1] / np.abs(R[:, 1]).max() * 1.2, color=CARDINAL, lw=1.6)
bx.plot(x_fp, R[:, 2] * sign[2] / np.abs(R[:, 2]).max() * 1.2, color=TEAL, lw=1.6)
bx.axhline(0, color=GRAY, lw=0.8)
bx.text(0, 1.75, "$r_0$", color=GRAY, ha="center")
bx.text(-1.75, -1.2, "$r_1$", color=CARDINAL)
bx.text(0.0, -1.1, "$r_2$", color=TEAL, ha="center")
bx.set_xlim(-2, 2); bx.set_ylim(-1.6, 2.2)
bx.set_xlabel("position $x$"); bx.set_ylabel("mode")

barriers = np.linspace(2, 10, 17)                              # barrier height in units of kT
lam1 = []
for b in barriers:
    P_b = np.exp(-U_dw(x_fp) * b); P_b /= P_b.sum()
    lam1.append(fp_modes(fp_generator(U_dw(x_fp), 1 / b, h), P_b)[0][1])
lam1 = np.array(lam1)
kramers = 2 * np.sqrt(8 * 4) / (2 * np.pi) * np.exp(-barriers)   # 2 k, with U''(1) = 8 and |U''(0)| = 4
cx.semilogy(barriers, kramers, color=GRAY, lw=1.3, ls="--")
cx.semilogy(barriers, lam1, "o", color=CARDINAL, ms=5)
cx.text(5.6, 0.03, "Kramers", color=GRAY)
cx.set_xlabel(r"barrier $\Delta U/k_BT$"); cx.set_ylabel(r"slowest rate $\lambda_1$")
plt.show()
```

Fig. The relaxation rates of the double well. Left: the eight slowest rates at $k_BT = 0.25$; the rate $\lambda_0 = 0$ is not shown. Middle: the three slowest modes. Right: the slowest rate against the height of the barrier in units of $k_BT$, with the formula of Kramers from Lecture 6.4 (dashed).

- **The slow mode $r_1$ is positive in one well and negative in the other.** Adding it to $r_0$ moves population from one well to the other without changing the shape inside either. Its decay is barrier crossing.
- **$\lambda_1 = 0.030$ is the rate of exchange between the wells**: the sum of the forward and the backward rate constant, as in chemical kinetics.
- **The gap.** The next mode decays at $\lambda_2 = 3.3$, a hundred times faster, and the higher ones faster still. They rearrange probability inside the wells. After a few times $1/\lambda_2$ only $r_0$ and $r_1$ are left, and the whole density follows two-state kinetics.
- **The slowest rate obeys an Arrhenius law.** It falls exponentially with the barrier in units of $k_BT$, while the fast rates hardly change.

A gap in the spectrum is what makes it legitimate to speak of a reactant, a product and a rate constant at all. It is also what makes rare events expensive to simulate ([Theoretical Biophysics 1.3](https://dpotoyan.github.io/TheoBiophys/enhanced-sampling/)): the time step must resolve the fast modes, and the run must last several times $1/\lambda_1$.

### Free energy can only decrease

Does every initial density relax to the Boltzmann distribution, and is there a quantity that measures how far it still has to go? For an isolated system the answer is the entropy. For a system in contact with a bath it is the free energy, defined now for any density $p(x)$, at equilibrium or away from it.

:::{important} **Free energy of a density**

$$
F[p] = \int p\,U\,dx + k_BT\int p\ln p\,dx, \quad\; \frac{dF}{dt} = -m\gamma\int\frac{J^2}{p}\,dx \le 0
$$

- The first term is the mean energy $\langle U\rangle$. The second is $-TS$ with the Gibbs-Shannon entropy of [Lecture 1.4](../1_stats/Entropy.md).
- $F[p]$ is smallest at equilibrium, where it equals $-k_BT\ln Z$. The excess is a relative entropy: $F[p] - F_{\rm eq} = k_BT\,D_{\rm KL}(p\,\|\,p_{\rm eq})$.
- The free energy falls as long as any current flows, and stops only when $J = 0$ everywhere. This is the second law for a system in a bath.
- $N$ independent particles at equilibrium show the density $p$ with the probability $e^{-N D_{\rm KL}(p\|p_{\rm eq})}$ ([Appendix A6](../appendix_a/a6_large_deviations.md)). So $\beta(F[p] - F_{\rm eq})$ is the **rate function** of the density, and relaxation runs down it.

:::

:::{tip} **Going further: why the free energy can only decrease**
:class: dropdown

**Step 1: the excess is a relative entropy.** Insert $U = -k_BT\ln p_{\rm eq} - k_BT\ln Z$ into the definition of $F[p]$:

$$
F[p] - F_{\rm eq} = k_BT\int p\,\ln\frac{p}{p_{\rm eq}}\,dx = k_BT\,D_{\rm KL}\big(p\,\|\,p_{\rm eq}\big) \;\ge\; 0
$$

**Step 2: differentiate with respect to time.** The term $k_BT\int\partial_tp\,dx$ vanishes, because $p$ stays normalized:

$$
\frac{dF}{dt} = \int\frac{\partial p}{\partial t}\,\big(U + k_BT\ln p\big)\,dx = \int\frac{\partial p}{\partial t}\,\mu\,dx
$$

**Step 3: use the continuity equation and integrate by parts.** The boundary term vanishes for a confined particle:

$$
\frac{dF}{dt} = -\int\frac{\partial J}{\partial x}\,\mu\,dx = \int J\,\frac{\partial\mu}{\partial x}\,dx
$$

**Step 4: insert the current**, $J = -(p/m\gamma)\,\partial_x\mu$, to eliminate the gradient of the chemical potential:

$$
\frac{dF}{dt} = -m\gamma\int\frac{J^2}{p}\,dx \;\le\; 0
$$

- The integrand is a friction coefficient times a velocity squared, $J/p$ being the mean velocity of the particles at $x$. The loss of free energy is the heat that friction hands to the bath.
- The statement is an **H-theorem** for the Smoluchowski equation: $F[p]$ runs downhill and never comes back up.
- On the ring step 3 fails. The chemical potential with the force included is not periodic, the boundary term stays, and a current can flow forever at constant $F$.
:::

```{code-cell} python
:tags: [hide-input]
def free_energy(P, U, kT, h):
    """Mean energy, -T S and F = <U> - T S of the probabilities P on a grid of spacing h."""
    nz = P > 0
    energy = np.sum(P * U)
    minus_TS = kT * np.sum(P[nz] * np.log(P[nz] / h))          # density p = P / h
    return energy, minus_TS, energy + minus_TS

F_eq = -kT * np.log(np.sum(np.exp(-U_dw(x_fp) / kT)) * h)      # -kT ln Z
t_line = np.geomspace(0.01, 200, 300)
parts = np.array([free_energy(fp_propagate(P0, t, rates, R, Lv).clip(0), U_dw(x_fp), kT, h) for t in t_line])

# the same from the Langevin ensemble: mean energy and entropy of its histogram
P_bins = counts_dw / N
F_sim = np.array([free_energy(P, U_dw(centers_dw), kT, width)[2] for P in P_bins])
F_sim -= kT * ((P_bins > 0).sum(axis=1) - 1) / (2 * N)         # correct the bias of a histogram entropy
excess = (np.interp(0.5, t_line, parts[:, 2]) - F_eq) / kT
print(f"(F - F_eq)/kT at t = 0.5:  {excess:.2f}   (ln 2 = {np.log(2):.2f})")
```

```{code-cell} python
:tags: [hide-input]
# fig: fp_free_energy
fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"wspace": 0.3})
ax.semilogx(t_line, parts[:, 0], color=ORANGE, lw=1.6)
ax.semilogx(t_line, parts[:, 1], color=TEAL, lw=1.6)
ax.semilogx(t_line, parts[:, 2], color=CARDINAL, lw=2.2)
show = t_obs >= 0.05
ax.semilogx(t_obs[show], F_sim[show], "o", ms=4, color=GRAY)
ax.axhline(F_eq, color=GRAY, lw=1, ls=":")
ax.text(6, 0.25, r"energy $\langle U\rangle$", color=ORANGE)
ax.text(0.012, -0.47, "$-TS$", color=TEAL)
ax.text(0.05, 1.25, "$F$", color=CARDINAL)
ax.text(0.012, F_eq - 0.17, r"$F_{\rm eq}$", color=GRAY)
ax.set_xlim(0.01, 200); ax.set_ylim(-0.7, 1.9)
ax.set_xlabel("time $t$"); ax.set_ylabel("energy")

a_t = np.exp(-rates[1] * t_line)                               # population imbalance of a two-state model
kl_two = 0.5 * ((1 + a_t) * np.log(1 + a_t) + (1 - a_t) * np.log(1 - a_t))
bx.loglog(t_line, (parts[:, 2] - F_eq) / kT, color=CARDINAL, lw=2.2)
bx.loglog(t_line, kl_two, color=GRAY, lw=1.3, ls="--")
bx.axhline(np.log(2), color=GRAY, lw=1, ls=":")
bx.text(0.012, np.log(2) * 0.42, r"$\ln 2$", color=GRAY)
bx.text(0.3, 0.012, "two-state model\nwith the rate $\\lambda_1$", color=GRAY)
bx.set_xlim(0.01, 200); bx.set_ylim(1e-3, 20)
bx.set_xlabel("time $t$"); bx.set_ylabel(r"$(F - F_{\rm eq})/k_BT$")
plt.show()
```

Fig. The free energy of the relaxing double-well ensemble. Left: the mean energy, the entropy term and their sum $F$ from the Fokker-Planck equation (lines), and $F$ from the histograms of the Langevin ensemble (points). Right: the excess over equilibrium in units of $k_BT$, against a two-state model (dashed).

- **The free energy falls at all times**, in the Fokker-Planck solution and in the Langevin ensemble.
- **In the fast stage the particles slide down the potential.** The energy drops by more than 1, and the entropy term by much less.
- **In the slow stage the energy is already at its final value**, and the free energy still has $k_BT\ln 2$ to lose. That remainder is entropy alone: the particles occupy one well and have two available.
- **The last $k_BT\ln 2$ disappears only as fast as the barrier is crossed.** During that stage one number, the imbalance of the populations, describes the whole density.

The widget follows 2000 overdamped particles released from one point. The slider sets where. Choose a potential and a temperature, and compare the cloud of particles, the histogram against the Boltzmann curve, and the trace of $F[p] - F_{\rm eq}$ estimated from the histogram.

```{anywidget} ../widgets/fokker_planck.mjs
{"kT": 0.3, "potential": "double"}
```

- **In the double well, lower the temperature.** The trace stalls at the plateau where one well is filled.
- **In the tilted well, release the particles in the shallow well.** They first equilibrate there, in the wrong place, and only later find the deep one.
- **The trace never rises**, apart from the noise of a histogram of 2000 particles.

### Summary

```{list-table}
:header-rows: 1
:widths: 22 38 40

* - Idea
  - Key equation
  - What it says
* - Smoluchowski equation
  - $\partial_tp = -\partial_xJ$, $\;J = -\frac{U'}{m\gamma}p - D\,\partial_xp$
  - Probability is conserved, and it moves by drift and by diffusion.
* - Equilibrium
  - $J = 0 \iff p = e^{-\beta U}/Z$
  - Zero current everywhere is detailed balance, and it needs $D = k_BT/m\gamma$.
* - Steady state with a current
  - $J = \text{const} \ne 0$, $\;\dot{Q} = f\langle v\rangle$
  - On a ring a force drives a current forever and dissipates heat.
* - Master equation on a grid
  - $\dot{P}_i = \sum_j\,[k_{j\to i}P_j - k_{i\to j}P_i]$
  - Hops with rates that obey detailed balance reproduce the equation.
* - Relaxation modes
  - $p = p_{\rm eq} + \sum_k c_k\,e^{-\lambda_kt}\,r_k$
  - A gap after the slowest rate is what makes a rate constant.
* - Free energy of a density
  - $F[p] - F_{\rm eq} = k_BT\,D_{\rm KL}(p\,\|\,p_{\rm eq})$
  - It can only decrease, at the rate $m\gamma\int J^2/p\,dx$.
```

Further reading: R. Zwanzig, *Nonequilibrium Statistical Mechanics*, chapters 2 and 4; H. Risken, *The Fokker-Planck Equation*, chapters 4 to 6; N. G. van Kampen, *Stochastic Processes in Physics and Chemistry*, chapter 8; U. Schwarz, *Theoretical Statistical Physics*, section 9.2.

The next lectures each take one thread from this one. [Lecture 6.3](03_linear_response.md) asks how fluctuations at equilibrium decay in time. [Lecture 6.4](04_rates.md) calculates the slow rate $\lambda_1$. [Lecture 6.5](05_master_equations.md) builds master equations from such rates, and Lecture 6.6 returns to driven systems such as the ring. The Ornstein-Uhlenbeck process run backward in time is the basis of the diffusion models of [Theoretical Biophysics 3.3](https://dpotoyan.github.io/TheoBiophys/diffusion-models/).

### Problems

Problems 1 to 5 come with worked solutions. Problems 6 to 8 are for class and homework, without solutions.

#### Problem 1: Moments from the Smoluchowski equation

For the harmonic trap $U = \tfrac12\kappa x^2$, multiply the Smoluchowski equation by $x$ and by $x^2$ and integrate over $x$. (a) Find the equations of motion of $\langle x\rangle$ and $\langle x^2\rangle$. (b) Solve them for a particle released at $x_0$, and recover the mean and the variance of Lecture 6.1. (c) Why does this not work for the double well?

:::{admonition} **Solution**
:class: dropdown solution

(a) Integrate by parts, with $p$ and $J$ vanishing at infinity:

$$
\frac{d\langle x\rangle}{dt} = -\int x\,\frac{\partial J}{\partial x}\,dx = \int J\,dx, \qquad \frac{d\langle x^2\rangle}{dt} = 2\int x\,J\,dx
$$

With $J = -(\kappa x/m\gamma)\,p - D\,\partial_xp$ and $\tau = m\gamma/\kappa$, the diffusion term integrates to zero in the first equation and to $D$ in the second:

$$
\frac{d\langle x\rangle}{dt} = -\frac{\langle x\rangle}{\tau}, \qquad \frac{d\langle x^2\rangle}{dt} = -\frac{2\langle x^2\rangle}{\tau} + 2D
$$

(b) The first gives $\langle x\rangle = x_0e^{-t/\tau}$. The second relaxes to $D\tau$ at the rate $2/\tau$, starting from $x_0^2$:

$$
\langle x^2\rangle = x_0^2\,e^{-2t/\tau} + D\tau\left(1 - e^{-2t/\tau}\right)
$$

The variance is $\langle x^2\rangle - \langle x\rangle^2 = D\tau\,(1 - e^{-2t/\tau})$, and $D\tau = k_BT/\kappa$.

(c) The force of the trap is linear, so the equation for each moment contains only that moment and lower ones. For the double well $U' = 4x^3 - 4x$, and the equation for $\langle x\rangle$ contains $\langle x^3\rangle$, whose equation contains $\langle x^5\rangle$, without end. The moments do not close, and the density itself is needed.
:::

#### Problem 2: The ring without a potential

A bead of radius $0.5\ \mu\text{m}$ in water at 298 K, with $m\gamma = 8.4\times10^{-9}\ \text{kg/s}$, is dragged around a ring by a constant force of 0.1 pN. There is no potential along the ring. (a) Find the stationary density and the current. (b) Find the speed of the bead and the heat dissipated per second, in units of $k_BT$. (c) Why does no free energy $F[p]$ decrease here?

:::{admonition} **Solution**
:class: dropdown solution

(a) With $U = 0$ the uniform density $p = 1/L$ makes the diffusion current vanish and the drift current constant, so it is stationary:

$$
J = \frac{f}{m\gamma}\,p = \frac{f}{m\gamma L}
$$

(b) The mean velocity is $\langle v\rangle = JL = f/m\gamma$:

$$
\langle v\rangle = \frac{1.0\times10^{-13}}{8.4\times10^{-9}} = 1.2\times10^{-5}\ \text{m/s} = 12\ \mu\text{m/s}
$$

The force does work at the rate $f\langle v\rangle = f^2/m\gamma$, and all of it becomes heat:

$$
\begin{aligned}
f\langle v\rangle &= (1.0\times10^{-13})(1.2\times10^{-5}) = 1.2\times10^{-18}\ \text{W} \\
&= 290\ k_BT\ \text{per second}
\end{aligned}
$$

The entropy of the water grows by $290\,k_B$ every second.

(c) The density does not change, so any function of the density is constant. The heat does not come from a store of free energy in the particle. It comes from the work of the force, which is supplied from outside for as long as the force acts. A steady state with a current needs a source.
:::

#### Problem 3: How fast does a protein explore a bacterium?

A protein with $D = 1.3\times10^{-10}\ \text{m}^2/\text{s}$ diffuses in a cell, modeled as a box of length $L = 1\ \mu\text{m}$ with walls that no probability crosses. (a) Find the relaxation modes and rates. (b) How long does it take the protein to forget where it started? (c) Is there a gap in the spectrum, and what does that say about describing the motion with a rate constant?

:::{admonition} **Solution**
:class: dropdown solution

(a) With $U = 0$ the equation is the diffusion equation, and the walls demand $J = -D\,\partial_xp = 0$ at $x = 0$ and $x = L$. The functions $\cos(n\pi x/L)$ have zero slope at both walls and are eigenfunctions of the second derivative:

$$
r_n(x) = \cos\frac{n\pi x}{L}, \qquad \lambda_n = D\left(\frac{n\pi}{L}\right)^2, \qquad n = 0, 1, 2, \dots
$$

The mode $n = 0$ is the uniform density, the equilibrium state.

(b) The slowest mode moves probability from one half of the box to the other. Its relaxation time is

$$
\frac{1}{\lambda_1} = \frac{L^2}{\pi^2D} = \frac{(10^{-6})^2}{\pi^2\,(1.3\times10^{-10})} = 0.78\ \text{ms}
$$

After a few milliseconds the protein is equally likely to be anywhere in the cell.

(c) The rates grow as $n^2$: $\lambda_2 = 4\lambda_1$, $\lambda_3 = 9\lambda_1$. There is no gap, and no stage in which a single exponential describes the density. Free diffusion has no reactant and no product. The double well of this lecture has a gap of a factor of 100, and that is what turned its slow motion into a rate process.
:::

#### Problem 4: The free energy of a cloud in a trap

A Gaussian density with the mean $\mu$ and the variance $\sigma^2$ sits in a harmonic trap whose equilibrium variance is $\sigma_{\rm eq}^2 = k_BT/\kappa$. (a) Show that the excess free energy is

$$
\frac{F - F_{\rm eq}}{k_BT} = \frac{\mu^2}{2\sigma_{\rm eq}^2} + \frac12\left[\frac{\sigma^2}{\sigma_{\rm eq}^2} - 1 - \ln\frac{\sigma^2}{\sigma_{\rm eq}^2}\right]
$$

(b) Evaluate it at $t = \tau$ for the ensemble of Lecture 6.1, released at $x_0 = 2$ with $\kappa = 1$ and $k_BT = 0.5$. (c) How does it decay at long times?

:::{admonition} **Solution**
:class: dropdown solution

(a) The excess is $k_BT\,D_{\rm KL}(p\,\|\,p_{\rm eq})$, and the relative entropy of two Gaussians is a Gaussian integral ([Appendix A1](../appendix_a/a1_gaussian.md)). With $\ln(p/p_{\rm eq}) = \ln(\sigma_{\rm eq}/\sigma) - (x - \mu)^2/2\sigma^2 + x^2/2\sigma_{\rm eq}^2$ and the averages $\langle(x - \mu)^2\rangle = \sigma^2$ and $\langle x^2\rangle = \sigma^2 + \mu^2$,

$$
D_{\rm KL} = -\frac12\ln\frac{\sigma^2}{\sigma_{\rm eq}^2} - \frac12 + \frac{\sigma^2 + \mu^2}{2\sigma_{\rm eq}^2}
$$

which is the result. The first term is the potential energy of the displaced mean, $\tfrac12\kappa\mu^2$, in units of $k_BT$. The bracket is zero for $\sigma = \sigma_{\rm eq}$ and positive otherwise.

(b) At $t = \tau$ the mean is $\mu = 2e^{-1} = 0.736$ and $\sigma^2/\sigma_{\rm eq}^2 = 1 - e^{-2} = 0.865$:

$$
\begin{aligned}
\frac{F - F_{\rm eq}}{k_BT} &= \frac{(0.736)^2}{2\times0.5} + \frac12\big[0.865 - 1 + 0.145\big] \\
&= 0.541 + 0.005 = 0.546
\end{aligned}
$$

The cloud already has nearly its final width. What is left is the energy of its displaced center.

(c) For long times $\mu^2 = x_0^2e^{-2t/\tau}$. With $\varepsilon = e^{-2t/\tau}$ the bracket is $-\varepsilon - \ln(1 - \varepsilon) \approx \varepsilon^2/2$, which decays twice as fast. So

$$
F - F_{\rm eq} \approx \tfrac12\kappa x_0^2\,e^{-2t/\tau}
$$

The free energy decays at twice the slowest rate $\lambda_1 = 1/\tau$, because it is quadratic in the deviation from equilibrium. It decreases at all times, as it must.
:::

#### Problem 5: Two rate constants from one relaxation rate

A tilted double well has the slowest relaxation rate $\lambda_1 = 0.040$, and at equilibrium the right well holds three times the population of the left one. (a) Find the two rate constants. (b) Find the mean lifetime of a particle in each well. (c) What is the free-energy difference between the wells?

:::{admonition} **Solution**
:class: dropdown solution

(a) With populations $p_L$ and $p_R = 1 - p_L$ and rate constants $k_{LR}$ and $k_{RL}$, two-state kinetics reads $\dot{p}_L = -k_{LR}\,p_L + k_{RL}\,p_R$. A deviation from equilibrium decays at the sum of the two rate constants, and at equilibrium the two flows balance:

$$
k_{LR} + k_{RL} = \lambda_1 = 0.040, \qquad \frac{k_{LR}}{k_{RL}} = \frac{p_R^{\rm eq}}{p_L^{\rm eq}} = 3
$$

So $k_{LR} = 0.030$ and $k_{RL} = 0.010$.

(b) The lifetimes are the inverse rate constants: $1/k_{LR} = 33$ time units in the left well and $1/k_{RL} = 100$ in the right one.

(c) The ratio of the populations is a Boltzmann factor of the free energies of the two states:

$$
F_R - F_L = -k_BT\ln\frac{p_R^{\rm eq}}{p_L^{\rm eq}} = -k_BT\ln3 = -1.1\,k_BT
$$

A relaxation experiment measures the sum of the two rate constants. Equilibrium gives their ratio. Both are needed to separate them, and the ratio is fixed by thermodynamics whatever the dynamics.
:::

#### Problem 6: The spectrum of a tilted double well

Build the rate matrix for $U(x) = (x^2 - 1)^2 + cx$ at $k_BT = 0.25$ with the functions of this page, for $c = 0$, 0.1, 0.2 and 0.3. (a) Before trusting the numbers, check that every column of the matrix sums to zero, that the stationary vector equals $e^{-\beta U}/Z$ on the grid, that $c = 0$ gives the rate $\lambda_1$ of this page, and that halving the grid spacing changes $\lambda_1$ by less than 1%. (b) How do the equilibrium populations of the two wells and the rate $\lambda_1$ change with the tilt? (c) Separate the two rate constants as in Problem 5. Which one does the tilt speed up, and why?

#### Problem 7: Relaxation, live

Use the widget of this page. (a) In the harmonic potential, release the particles far from the center and describe how the energy and the entropy contribute to the fall of the free energy. (b) In the double well at $k_BT = 0.3$, measure the height of the plateau of $F - F_{\rm eq}$ and compare with $k_BT\ln2$. (c) Lower the temperature to 0.15. How does the length of the plateau change, and why does its height in units of $k_BT$ stay the same? (d) In the tilted well, release the particles in the shallow well and predict the height of the plateau from the equilibrium populations.

#### Problem 8: Project, dissipation on the grid

(a) For the relaxation in the double well of this page, evaluate both sides of $dF/dt = -m\gamma\int J^2/p\,dx$ on the grid: the left side by a finite difference of $F[p(t)]$, the right side from the net flow through each bond of the grid. Plot them against time on logarithmic axes. They must agree at every time.

(b) Solve the ring of this page for forces from 0 to 3 with the rate matrix, and compare the mean velocity with the closed form of the dropdown. Find the mobility at weak force and compare it with the reduction factor given there.

(c) For the ring, compute the rate of dissipation $f\langle v\rangle$ against the force. In which range of forces does the potential matter, and what replaces it at large force?

(d) Raise the barrier on the ring to $U_0 = 3$ at $k_BT = 0.5$. Plot the velocity against the force and explain the shape of the curve near $f = U_0$.
