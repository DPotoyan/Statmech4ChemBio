---
kernelspec:
  name: python3
  display_name: Python 3
---

# Fluctuation Theorems and Entropy Production

[Slides for this lecture](https://dpotoyan.github.io/Statmech4ChemBio/slides/6_kinetics/06_fluctuation_theorems.html)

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

- **Work and heat are defined for one trajectory** of a Brownian particle. Work is the energy change caused by moving the potential, heat the energy change caused by the motion of the particle, and $\Delta U = W + Q$ holds trajectory by trajectory.
- For a small system the work is a **random variable**. The second law, $\langle W\rangle \ge \Delta F$, is a statement about its mean. Single trajectories with $W < \Delta F$ exist.
- The **Jarzynski equality**, $\langle e^{-\beta W}\rangle = e^{-\beta\Delta F}$, holds at any speed of the process. It turns work measured far from equilibrium into an equilibrium free energy, and its average is carried by rare trajectories.
- The **Crooks theorem**, $P_F(W)/P_R(-W) = e^{\beta(W - \Delta F)}$, compares a process with its reverse. It follows from **microscopic reversibility**: a path is more probable than its reverse by $e^{-\beta Q}$.
- The dissipated work is $T$ times the **entropy produced**, and it is the relative entropy between the forward paths and the reversed ones. Irreversibility measures how well a movie can be told from its reverse.
- A **steady state** produces entropy at a constant rate. The probabilities of a current and of its reverse differ by the exponential of the entropy produced, a symmetry of the rate function.

:::

### The second law for a small system

Compress a gas with a piston at constant temperature, from one equilibrium state to another. The second law says that the work is at least the difference of free energy between the two states, $W \ge \Delta F$, with equality for an infinitely slow process. For a mole of gas this is a statement about one number, because the work is the same every time the experiment is repeated.

Now make the system small. A bead of one micrometer held in an optical trap, one RNA hairpin pulled by its ends, or a protein in a simulation exchange energy with their surroundings in amounts of a few $k_BT$. The same protocol repeated gives a different work every time, because the kicks of the solvent are different every time.

The figure shows the standard experiment. The bead is the overdamped Brownian particle of [Lecture 6.1](01_langevin.md) in a harmonic trap, and the trap is dragged through the water at a constant speed. Moving a trap does not change its partition function, so $\Delta F = 0$.

```{code-cell} python
:tags: [hide-input]
from scipy import stats

kBT, mgamma = 1.0, 1.0        # temperature and friction coefficient m gamma
kappa, L = 1.0, 4.0           # trap stiffness and dragging distance, in units of the trap width

def ou_step(x, center, stiffness, dt, rng):
    """Exact overdamped Langevin step of length dt in the trap stiffness (x - center)^2 / 2."""
    a = np.exp(-stiffness * dt / mgamma)
    return center + (x - center) * a + np.sqrt(kBT / stiffness * (1 - a**2)) * rng.standard_normal(x.shape)

def switch_work(U, relax, lam, x, rng):
    """Work done on each trajectory by the protocol lam[0], lam[1], ..., lam[n].
    U(x, lam): potential energy. relax(x, lam, rng): one time step in the fixed potential.
    x: starting positions, drawn from equilibrium at lam[0]."""
    x = x.copy()
    W = np.zeros_like(x)
    for lam_old, lam_new in zip(lam[:-1], lam[1:]):
        W += U(x, lam_new) - U(x, lam_old)       # work step: the potential changes, x is frozen
        x = relax(x, lam_new, rng)               # heat step: x moves, the potential is frozen
    return W

def U_drag(x, lam):
    return 0.5 * kappa * (x - lam)**2

def drag(tau, n_traj, n_steps=2000, seed=0, L=L):
    """Work of n_traj trajectories for a trap dragged the distance L in the time tau."""
    rng = np.random.default_rng(seed)
    x0 = rng.normal(0.0, np.sqrt(kBT / kappa), n_traj)        # equilibrium in the trap at lam = 0
    dt = tau / n_steps
    relax = lambda x, lam, rng: ou_step(x, lam, kappa, dt, rng)
    return switch_work(U_drag, relax, np.linspace(0, L, n_steps + 1), x0, rng)
```

```{code-cell} python
:tags: [hide-input]
# fig: ft_trajectories
tau_show, n_show, n_steps = 8.0, 6, 2000
rng = np.random.default_rng(21)
dt = tau_show / n_steps
lam = np.linspace(0, L, n_steps + 1)
x = rng.normal(0.0, 1.0, n_show)
xs, Ws = [x.copy()], [np.zeros(n_show)]
for l0, l1 in zip(lam[:-1], lam[1:]):
    Ws.append(Ws[-1] + U_drag(x, l1) - U_drag(x, l0))
    x = ou_step(x, l1, kappa, dt, rng)
    xs.append(x.copy())
xs, Ws, t = np.array(xs), np.array(Ws), np.linspace(0, tau_show, n_steps + 1)

fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"wspace": 0.3})
order = np.argsort(Ws[-1])
for rank, i in enumerate(order):
    c = CARDINAL if rank == 0 else (ORANGE if rank == n_show - 1 else TEAL)
    ax.plot(t, xs[:, i], color=c, lw=0.8, alpha=0.9 if c != TEAL else 0.5)
    bx.plot(t, Ws[:, i], color=c, lw=1.5, alpha=1.0 if c != TEAL else 0.6)
ax.plot(t, lam, "--", color="black", lw=1.6)
ax.text(0.3, 5.2, "trap center $\\lambda(t)$", color="black")
ax.set_xlim(0, 8); ax.set_xlabel(r"time $t/\tau_r$"); ax.set_ylabel(r"position $x/\sigma$")
bx.axhline(0, color=GRAY, lw=1.2)
bx.text(5.6, -0.75, r"$\Delta F = 0$", color=GRAY)
bx.set_xlim(0, 8); bx.set_xlabel(r"time $t/\tau_r$"); bx.set_ylabel(r"work so far, $W/k_BT$")
plt.show()
print("work of the six trajectories, in kT:", " ".join(f"{w:.2f}" for w in np.sort(Ws[-1])))
```

Fig. Six repetitions of the same experiment: a trap is dragged over 4 times its width in 8 relaxation times of the bead. Left: the positions of the six beads and the center of the trap (dashed). Right: the work done on each bead up to the time $t$. Red and orange mark the repetitions with the least and the most work.

- **The same protocol gives six different amounts of work.** On average the bead lags behind the trap, and the trap does positive work on it.
- **A bead that is kicked ahead of the trap is pushed back by it**, and the trap then receives energy.
- **One repetition ends with $W < 0 = \Delta F$.** It did less work than the second law seems to allow.

Three questions follow.

- What do work and heat mean for one noisy trajectory?
- If the work is a random variable, what does the second law constrain?
- Can anything exact be said about a process driven far from equilibrium?

The answer to the third question is yes. The fluctuation theorems of Jarzynski and Crooks are equalities, they hold at any distance from equilibrium, and they contain the second law.

### Work and heat along one trajectory

Let the potential $U(x, \lambda)$ depend on a **control parameter** $\lambda$ that the experimenter changes in time, the **protocol** $\lambda(t)$. It can be the position of an optical trap, the distance between the ends of a pulling apparatus, or a parameter that switches an interaction on in a simulation. The particle obeys the overdamped Langevin equation

$$
m\gamma\,\dot{x} = -\frac{\partial U(x, \lambda(t))}{\partial x} + R(t)
\qquad \langle R(t)R(t')\rangle = 2m\gamma k_BT\,\delta(t - t')
$$

Along a trajectory the energy of the particle changes for two reasons: the potential changes under the particle, and the particle moves in the potential.

:::{important} **The first law for one trajectory**

$$
dU = \underbrace{\frac{\partial U}{\partial\lambda}\,d\lambda}_{\text{work } dW} + \underbrace{\frac{\partial U}{\partial x}\,dx}_{\text{heat } dQ}
$$

$$
W = \int_0^\tau\frac{\partial U}{\partial\lambda}\,\dot\lambda\,dt
\qquad
Q = \int_0^\tau\frac{\partial U}{\partial x}\,\dot x\,dt
\qquad
\Delta U = W + Q
$$

- $W$: the **work** done on the particle. The experimenter changes the potential while the particle sits where it is.
- $Q$: the **heat** absorbed by the particle. The particle moves in the potential as it stands, pushed by friction and noise, the two forces of the bath.
- The first law is an identity for each trajectory. Nothing is averaged.
- $W$ and $Q$ depend on the whole trajectory $x(t)$. They are random variables with distributions.

:::

The signs are those of chemistry: work done on the system and heat absorbed by it are positive. For a trap at the position $\lambda$ the work is the force of the trap integrated over the displacement of the **trap**, not of the particle. This assignment of work and heat to a single trajectory is due to Sekimoto (1998), and it is the starting point of **stochastic thermodynamics**.

:::{tip} **Going further: Sekimoto's derivation from the Langevin equation**
:class: dropdown

**Step 1: energy from Newton's equation.** Multiply $m\ddot x = -U'(x)$ by the velocity:

$$
m\ddot x\,\dot x = -U'(x)\,\dot x \quad\Longrightarrow\quad \frac{d}{dt}\Big[\tfrac12m\dot x^2 + U(x)\Big] = 0
$$

A balance of forces, multiplied by a displacement, becomes a balance of energy.

**Step 2: read the Langevin equation as a balance of forces.**

$$
0 = -\frac{\partial U}{\partial x} + \big[-m\gamma\,\dot x + R(t)\big]
$$

The bracket is the force that the bath exerts on the particle, friction and noise together.

**Step 3: multiply by the displacement $dx$.** The work that the bath does on the particle is the energy that the particle takes from the bath, which is heat:

$$
dQ = \big[-m\gamma\,\dot x + R(t)\big]\,dx = \frac{\partial U}{\partial x}\,dx
$$

**Step 4: complete the differential.** The potential depends on $x$ and on $\lambda$:

$$
dU = \frac{\partial U}{\partial x}\,dx + \frac{\partial U}{\partial\lambda}\,d\lambda = dQ + dW
$$

The second term is the only other way in which the energy can change, and it is the work.

**Step 5: integrate along the trajectory** to get the two functionals of the box.

- The product with $dx$ is taken at the middle of each short step. With this rule the ordinary chain rule of step 4 holds for a Brownian path.
- With inertia the kinetic energy joins $U$, and nothing else changes.
- Both functionals have been measured for a colloidal bead in a time-dependent laser trap, and they add up to the change of energy.
:::

On a computer the protocol is a sequence $\lambda_0, \lambda_1, \dots, \lambda_n$, and one step splits into the two terms of the first law.

- **Work step.** Change $\lambda_j \to \lambda_{j+1}$ with the particle frozen at $x_j$. The energy changes by $U(x_j, \lambda_{j+1}) - U(x_j, \lambda_j)$, and all of it is work.
- **Heat step.** Let the particle move from $x_j$ to $x_{j+1}$ in the fixed potential $U(x, \lambda_{j+1})$. The energy changes by $U(x_{j+1}, \lambda_{j+1}) - U(x_j, \lambda_{j+1})$, and all of it is heat.

The simulations of this lecture do this for many trajectories at once. For a harmonic trap the heat step can be taken exactly, with the Ornstein-Uhlenbeck update of Lecture 6.1.

:::{note} **Example: the bookkeeping of one jump**

A bead sits 30 nm to the right of the center of a trap of stiffness $\kappa = 2\ \text{pN}/\mu\text{m}$. The trap is moved suddenly by 100 nm to the right, and the bead is then left to relax. Find the work of the jump. How much heat does the bead exchange with the water afterward, on average? Take $k_BT = 4.1$ pN nm.

**Solution.** During the jump the bead does not move, so the change of its energy is all work. Before the jump its distance from the center is 30 nm, after it 70 nm, and $\kappa = 0.002$ pN/nm:

$$
W = \tfrac12\kappa\,\big[(70\ \text{nm})^2 - (30\ \text{nm})^2\big] = \tfrac12\kappa\,(4000\ \text{nm}^2) = 4.0\ \text{pN nm}
$$

This is $0.98\,k_BT$. After the jump the trap does not change, so every change of energy is heat. The energy starts at $\tfrac12\kappa(70\ \text{nm})^2 = 4.9$ pN nm and relaxes to the equilibrium average $\tfrac12k_BT = 2.05$ pN nm:

$$
\langle Q\rangle = 2.05 - 4.9 = -2.85\ \text{pN nm} = -0.70\,k_BT
$$

The bead gives $0.70\,k_BT$ of heat to the water. A bead that had started 60 nm to the right would have been closer to the new center after the jump, and the work would have been negative.
:::

### A trap dragged through water

The trap of the opening figure moves the distance $L$ in the switching time $\tau$:

$$
U(x, \lambda) = \tfrac12\kappa\,(x - \lambda)^2 \qquad \lambda(t) = \frac{L}{\tau}\,t \qquad \Delta F = 0
$$

We use reduced units: energies in $k_BT$, lengths in the thermal width of the trap $\sigma = \sqrt{k_BT/\kappa}$, and times in the relaxation time of the bead in the trap, $\tau_r = m\gamma/\kappa$, the time $\tau$ of Lecture 6.1. The lag $y = x - \lambda(t)$ of the bead behind the trap obeys a linear Langevin equation, so it is a Gaussian process. The work is a sum of Gaussian variables, $W = -\kappa(L/\tau)\int_0^\tau y\,dt$, and it is Gaussian too.

:::{important} **Work of the dragged trap**

$$
\langle W\rangle = \frac{m\gamma L^2}{\tau}\left[1 - \frac{\tau_r}{\tau}\big(1 - e^{-\tau/\tau_r}\big)\right]
\qquad\qquad
\sigma_W^2 = 2k_BT\,\langle W\rangle
$$

- The work has a Gaussian distribution with this mean and this variance.
- **Slow dragging**, $\tau \gg \tau_r$: $\langle W\rangle \to m\gamma L^2/\tau$, the Stokes drag $m\gamma L/\tau$ times the distance. It vanishes as $1/\tau$.
- **Sudden jump**, $\tau \ll \tau_r$: $\langle W\rangle \to \tfrac12\kappa L^2$, the energy of a bead left behind at the distance $L$.
- The variance is tied to the mean. More dissipation means larger fluctuations.

:::

:::{tip} **Going further: the mean and the variance of the work**
:class: dropdown

**Step 1: the equation for the lag.** With the speed $v = L/\tau$ and $y = x - vt$,

$$
m\gamma\,\dot y = -\kappa\,y - m\gamma\,v + R(t)
$$

The moving trap acts on the lag as a constant force $-m\gamma v$.

**Step 2: the mean lag.** Averaging removes the noise. With $\langle y(0)\rangle = 0$,

$$
\langle y(t)\rangle = -\frac{m\gamma\,v}{\kappa}\big(1 - e^{-t/\tau_r}\big) = -v\,\tau_r\big(1 - e^{-t/\tau_r}\big)
$$

It grows to the steady value $v\tau_r$, where the force of the trap balances the Stokes drag.

**Step 3: the mean work.** The work is $W = \int(\partial U/\partial\lambda)\,\dot\lambda\,dt = -\kappa v\int_0^\tau y\,dt$:

$$
\langle W\rangle = \kappa\,v^2\tau_r\int_0^\tau\big(1 - e^{-t/\tau_r}\big)\,dt = m\gamma\,v^2\Big[\tau - \tau_r\big(1 - e^{-\tau/\tau_r}\big)\Big]
$$

**Step 4: the fluctuations.** The deviation $\delta y = y - \langle y\rangle$ obeys the equation of the trap at rest and starts at equilibrium. It is the stationary Ornstein-Uhlenbeck process, with the correlation function of [Lecture 6.3](03_linear_response.md):

$$
\langle\delta y(t)\,\delta y(t')\rangle = \frac{k_BT}{\kappa}\,e^{-|t - t'|/\tau_r}
$$

**Step 5: the variance** is the double integral of this correlation function:

$$
\begin{aligned}
\sigma_W^2 &= \kappa^2v^2\int_0^\tau\!\!\int_0^\tau\langle\delta y(t)\,\delta y(t')\rangle\,dt\,dt' \\
&= 2k_BT\,m\gamma\,v^2\Big[\tau - \tau_r\big(1 - e^{-\tau/\tau_r}\big)\Big]
\end{aligned}
$$

- The bracket is the same as in step 3, so $\sigma_W^2 = 2k_BT\langle W\rangle$ at every speed.
- The mean work is a response to the driving, and the variance is a fluctuation at equilibrium. Their proportionality is the fluctuation-dissipation theorem of Lecture 6.3.
:::

```{code-cell} python
:tags: [hide-input]
def mean_work_drag(tau, L=L):
    """Exact mean work of the dragged trap. The variance is 2 kT times the mean."""
    tau_r = mgamma / kappa
    return mgamma * L**2 / tau * (1 - tau_r / tau * (1 - np.exp(-tau / tau_r)))

taus = [32.0, 8.0, 2.0, 0.5]
W_drag = {tau: drag(tau, n_traj=20000, seed=1) for tau in taus}

print("  tau   <W> sim  <W> exact   var sim  2kT<W>   fraction W < 0")
for tau in taus:
    W, mu = W_drag[tau], mean_work_drag(tau)
    print(f"{tau:5.1f} {W.mean():9.3f} {mu:10.3f} {W.var():9.3f} {2 * kBT * mu:7.3f} {np.mean(W < 0):12.3f}")
```

```{code-cell} python
:tags: [hide-input]
# fig: ft_work_dragged
fig, ax = plt.subplots(figsize=(6.4, 4.0))
w = np.linspace(-6, 19, 600)
ax.axvspan(-6, 0, color=GRAY, alpha=0.13)
for tau, c in zip(taus, (TEAL, PURPLE, ORANGE, CARDINAL)):
    mu = mean_work_drag(tau)
    ax.hist(W_drag[tau], bins=60, density=True, alpha=0.3, color=c)
    ax.plot(w, stats.norm.pdf(w, mu, np.sqrt(2 * kBT * mu)), color=c, lw=2)
ax.axvline(0, color="black", lw=1.2)
ax.text(1.5, 0.40, r"$\tau = 32\,\tau_r$", color=TEAL)
ax.text(3.2, 0.215, r"$8\,\tau_r$", color=PURPLE)
ax.text(7.2, 0.125, r"$2\,\tau_r$", color=ORANGE)
ax.text(12.5, 0.09, r"$0.5\,\tau_r$", color=CARDINAL)
ax.text(-5.7, 0.47, r"$W < \Delta F$", color=GRAY)
ax.set_xlim(-6, 19); ax.set_ylim(0, 0.56)
ax.set_xlabel(r"work $W/k_BT$"); ax.set_ylabel(r"probability density $P(W)$")
plt.show()
```

Fig. The distribution of the work for a trap dragged over $4\sigma$, at four switching times. Histograms: 20 000 simulated trajectories each. Lines: the Gaussians of the box. The shaded region is $W < \Delta F = 0$.

- **Slow dragging gives a narrow distribution close to $\Delta F$.** Fast dragging gives a broad one far above it.
- **Every distribution has a tail below $\Delta F$.** At $\tau = 32\,\tau_r$ it holds a third of the trajectories.
- These trajectories are sometimes called violations of the second law. They are real, and they were first measured on a dragged colloidal bead in 2002. The next section shows that they violate nothing.

:::{note} **Example: dragging a real bead**

A bead of diameter 1 μm in water is held in a trap of stiffness 1 pN/μm at 300 K. The trap is moved by 0.26 μm in 75 ms. Find the mean work and the fraction of repetitions with negative work. The viscosity of water is $0.89\times10^{-3}$ Pa s.

**Solution.** Stokes' law gives the friction coefficient, and with it the two units:

$$
m\gamma = 6\pi\eta a = 6\pi\,(0.89\times10^{-3})(0.5\times10^{-6}) = 8.4\times10^{-9}\ \text{kg/s}
$$

$$
\sigma = \sqrt{\frac{k_BT}{\kappa}} = \sqrt{\frac{4.14\times10^{-21}\ \text{J}}{10^{-6}\ \text{N/m}}} = 64\ \text{nm}
\qquad
\tau_r = \frac{m\gamma}{\kappa} = 8.4\ \text{ms}
$$

The experiment has $L = 4.0\,\sigma$ and $\tau = 8.9\,\tau_r$. In reduced units $m\gamma L^2/\tau = 16/8.9 = 1.80\,k_BT$, and

$$
\langle W\rangle = 1.80\left[1 - \frac{1}{8.9}\big(1 - e^{-8.9}\big)\right]k_BT = 1.60\,k_BT
$$

The standard deviation is $\sqrt{2\times1.60} = 1.79\,k_BT$. The fraction below zero is the Gaussian tail beyond $1.60/1.79 = 0.89$ standard deviations, which is 0.19. One repetition in five takes energy out of the water and gives it to the trap.
:::

### The second law is a statement about the mean

:::{important} **The second law for a small system**

$$
\langle W\rangle \ge \Delta F
\qquad\qquad
W_{\rm diss} = \langle W\rangle - \Delta F \ge 0
$$

- The average is over many repetitions of the same protocol, each started at equilibrium.
- $W_{\rm diss}$: the **dissipated work**. Divided by $T$ it is the average entropy produced in the system and the bath together.
- Nothing is said about one repetition.

:::

```{code-cell} python
:tags: [hide-input]
# fig: ft_mean_work
tau_grid = np.logspace(-1.5, 2.5, 200)
mu_grid = mean_work_drag(tau_grid)
tau_pts = np.array([0.05, 0.2, 0.5, 2.0, 8.0, 32.0, 128.0])
W_pts = [drag(tau, n_traj=10000, n_steps=1000, seed=3) for tau in tau_pts]

fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"wspace": 0.3})
ax.axhline(0.5 * kappa * L**2, color=GRAY, ls=":", lw=1.2); ax.axhline(0, color=GRAY, ls=":", lw=1.2)
ax.semilogx(tau_grid, mu_grid, color=TEAL)
ax.semilogx(tau_pts, [W.mean() for W in W_pts], "o", color=TEAL, mfc="white", mew=1.6)
ax.text(300, 7.1, r"sudden jump, $\frac{1}{2}\kappa L^2$", color=GRAY, ha="right")
ax.text(0.035, 0.35, r"reversible, $\Delta F = 0$", color=GRAY)
ax.set_xlim(0.03, 320); ax.set_ylim(-0.5, 8.6)
ax.set_xlabel(r"switching time $\tau/\tau_r$"); ax.set_ylabel(r"mean work $\langle W\rangle / k_BT$")

bx.axhline(0.5, color=GRAY, ls=":", lw=1.2)
bx.semilogx(tau_grid, stats.norm.cdf(-np.sqrt(mu_grid / (2 * kBT))), color=CARDINAL)
bx.semilogx(tau_pts, [np.mean(W < 0) for W in W_pts], "o", color=CARDINAL, mfc="white", mew=1.6)
bx.text(0.035, 0.515, "one half", color=GRAY)
bx.set_xlim(0.03, 320); bx.set_ylim(0, 0.56)
bx.set_xlabel(r"switching time $\tau/\tau_r$"); bx.set_ylabel(r"fraction with $W < \Delta F$")
plt.show()
```

Fig. The dragged trap against the switching time. Left: the mean work. Right: the fraction of trajectories with $W < \Delta F$. Lines are exact, points are simulations of 10 000 trajectories.

- **The mean work lies above $\Delta F$ at every speed.**
- **The fraction below $\Delta F$ approaches one half for a gentle protocol.** Close to equilibrium the work distribution is a narrow Gaussian centered just above $\Delta F$, and almost half of it lies below.
- **For a violent protocol the fraction is small**, and it is never zero.

The two ends of the left panel are the two classical routes to a free-energy difference in a simulation, both from [Lecture 5.6](../5_fluids/06_free_energy.md).

- **Infinitely slow switching.** The system stays at equilibrium at every $\lambda$, the work is the same for every trajectory, and $W = \Delta F = \int\langle\partial U/\partial\lambda\rangle_\lambda\,d\lambda$. This is thermodynamic integration.
- **Instantaneous switching.** The particle has no time to move. The work is the energy difference of the starting configuration, $W = U(x, \lambda_1) - U(x, \lambda_0)$, and Zwanzig's formula says $\langle e^{-\beta W}\rangle_0 = Z_1/Z_0 = e^{-\beta\Delta F}$. This is free-energy perturbation.

At one end the work equals $\Delta F$. At the other end the exponential average of the work gives $\Delta F$. Jarzynski found in 1997 that the second statement is true at every speed in between.

### The Jarzynski equality

:::{important} **The Jarzynski equality**

$$
\big\langle e^{-\beta W}\big\rangle = e^{-\beta\Delta F}
\qquad\qquad
\Delta F = F(\lambda_1) - F(\lambda_0) = -k_BT\ln\frac{Z(\lambda_1)}{Z(\lambda_0)}
$$

- The system starts at equilibrium at $\lambda_0$ and the temperature $T$. Then $\lambda$ is changed to $\lambda_1$ by **any** protocol, at any speed. The average is over repetitions.
- The left side is measured in a process that can be far from equilibrium. The right side is a ratio of two partition functions.
- The system need not be at equilibrium at the end. $\Delta F$ refers to the equilibrium state at $\lambda_1$, which the system would reach if left alone.
- It is an equality. The second law, an inequality, follows from it.

:::

:::{tip} **Going further: the derivation for Hamiltonian dynamics**
:class: dropdown

**Step 1: the setting.** Let $\Gamma = (q, p)$ be a point in the phase space of the system together with its bath, with the Hamiltonian $H(\Gamma, \lambda)$. The starting point $\Gamma_0$ is drawn from the canonical distribution $e^{-\beta H(\Gamma_0, \lambda_0)}/Z_0$ and then follows Hamilton's equations while $\lambda$ changes.

**Step 2: the work.** Nothing outside exchanges heat with the whole, so the work is the change of its energy:

$$
W = H(\Gamma_\tau, \lambda_1) - H(\Gamma_0, \lambda_0)
$$

Here $\Gamma_\tau$ is the point that $\Gamma_0$ has moved to.

**Step 3: average over the starting points.** The starting Boltzmann factor cancels:

$$
\begin{aligned}
\big\langle e^{-\beta W}\big\rangle &= \int d\Gamma_0\,\frac{e^{-\beta H(\Gamma_0, \lambda_0)}}{Z_0}\,e^{-\beta[H(\Gamma_\tau, \lambda_1) - H(\Gamma_0, \lambda_0)]} \\
&= \frac{1}{Z_0}\int d\Gamma_0\,e^{-\beta H(\Gamma_\tau, \lambda_1)}
\end{aligned}
$$

**Step 4: change the variable of integration** from $\Gamma_0$ to $\Gamma_\tau$. By Liouville's theorem ([Lecture 5.4](../5_fluids/04_MD.md)) Hamiltonian motion conserves the volume of phase space, also when the Hamiltonian depends on time, so $d\Gamma_0 = d\Gamma_\tau$:

$$
\big\langle e^{-\beta W}\big\rangle = \frac{1}{Z_0}\int d\Gamma_\tau\,e^{-\beta H(\Gamma_\tau, \lambda_1)} = \frac{Z_1}{Z_0} = e^{-\beta\Delta F}
$$

- The proof uses two facts: the starting distribution is canonical, and the dynamics conserves phase-space volume.
- For Langevin dynamics the equality follows from the Crooks theorem, derived below.
:::

:::{tip} **Going further: the second law, and how rare a violation is**
:class: dropdown

**Step 1: Jensen's inequality.** The exponential is a convex function, so the average of the exponential is at least the exponential of the average:

$$
\big\langle e^{-\beta W}\big\rangle \ge e^{-\beta\langle W\rangle}
$$

**Step 2: the second law.** With the Jarzynski equality on the left,

$$
e^{-\beta\Delta F} \ge e^{-\beta\langle W\rangle} \quad\Longrightarrow\quad \langle W\rangle \ge \Delta F
$$

**Step 3: there must be violations.** Write the equality as $\langle e^{-\beta(W - \Delta F)}\rangle = 1$. For $W > \Delta F$ the exponential is smaller than 1. The average can reach 1 only if some trajectories have $W < \Delta F$, unless every trajectory has $W = \Delta F$ exactly.

**Step 4: a bound on the violations.** Keep only the part of the average with $W < \Delta F - \zeta$, where the exponential is at least $e^{-\beta(\Delta F - \zeta)}$:

$$
e^{-\beta\Delta F} = \big\langle e^{-\beta W}\big\rangle \ge e^{-\beta(\Delta F - \zeta)}\,P(W < \Delta F - \zeta)
$$

**Step 5: the result.**

$$
P(W < \Delta F - \zeta) \le e^{-\beta\zeta}
$$

- Work values below $\Delta F$ by a few $k_BT$ are common. Values below it by many $k_BT$ are exponentially rare.
- Dissipated work is extensive. For $N$ independent molecules the typical $W - \Delta F$ grows as $N$, and the probability of a violation falls as $e^{-cN}$. This is a large deviation ([Appendix A6](../appendix_a/a6_large_deviations.md)), and it is why the second law looks absolute at our scale.
:::

:::{note} **Example: a Gaussian work distribution**

In a pulling experiment the work has a Gaussian distribution with the mean $12\,k_BT$ and the standard deviation $3\,k_BT$. Find $\Delta F$ and the dissipated work. How often does a pull fall below $\Delta F$ by more than $5\,k_BT$, at most?

**Solution.** For a Gaussian variable $\langle e^{-\beta W}\rangle = e^{-\beta\langle W\rangle + \beta^2\sigma_W^2/2}$ ([Appendix A1](../appendix_a/a1_gaussian.md)), so the Jarzynski equality reads

$$
\Delta F = \langle W\rangle - \frac{\beta\sigma_W^2}{2} = 12 - \frac{9}{2} = 7.5\,k_BT
$$

The dissipated work is $W_{\rm diss} = \beta\sigma_W^2/2 = 4.5\,k_BT$. The bound gives $P(W < \Delta F - 5\,k_BT) \le e^{-5} = 0.7\%$. The Gaussian itself gives the tail beyond $(12 - 2.5)/3 = 3.2$ standard deviations, 0.08%, well inside the bound. For the dragged trap $\sigma_W^2 = 2k_BT\langle W\rangle$, and the formula returns $\Delta F = 0$ at every speed. The relation $W_{\rm diss} = \beta\sigma_W^2/2$ holds for any slow process, because the work of a slow process is close to Gaussian. It is the fluctuation-dissipation theorem again.
:::

### Which trajectories carry the average

The average of $e^{-\beta W}$ is not made by typical trajectories. The weight $e^{-\beta W}$ favors small work so strongly that the product $P(W)\,e^{-\beta W}$ has its maximum far out in the lower tail of $P(W)$. For the dragged trap the product is a Gaussian centered at $-\langle W\rangle$, the mirror image of the work distribution:

$$
P(W)\,e^{-\beta W} \propto \exp\left[-\frac{(W + \langle W\rangle)^2}{4k_BT\,\langle W\rangle}\right]
$$

```{code-cell} python
:tags: [hide-input]
# fig: ft_dominant
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True, gridspec_kw={"wspace": 0.12})
w = np.linspace(-16, 19, 700)
for ax, tau in zip(axes, (8.0, 0.5)):
    mu = mean_work_drag(tau)
    sd = np.sqrt(2 * kBT * mu)
    ax.hist(W_drag[tau], bins=60, density=True, alpha=0.3, color=TEAL)
    ax.plot(w, stats.norm.pdf(w, mu, sd), color=TEAL, lw=2)
    ax.plot(w, stats.norm.pdf(w, -mu, sd), color=CARDINAL, lw=2)
    ax.axvline(0, color=GRAY, lw=1)
    ax.set_xlim(-16, 19); ax.set_xlabel(r"work $W/k_BT$")
    print(f"tau = {tau:3.1f}: {np.sum(W_drag[tau] < -mu):4d} of {len(W_drag[tau])} samples below -<W> = {-mu:.2f}")
axes[0].set_ylim(0, 0.25); axes[0].set_ylabel("probability density")
axes[0].text(4.3, 0.19, "sampled:\n$P(W)$", color=TEAL)
axes[0].text(-15.3, 0.19, "needed:\n$P(W)\\,e^{-\\beta W}$", color=CARDINAL)
axes[0].text(-15.3, 0.232, r"$\tau = 8\,\tau_r$", color=GRAY)
axes[1].text(-15.3, 0.232, r"$\tau = 0.5\,\tau_r$", color=GRAY)
plt.show()
```

Fig. The work distribution of the dragged trap (teal, with the histogram of 20 000 trajectories) and the product $P(W)e^{-\beta W}$ whose integral is the Jarzynski average (red, normalized). Left: gentle dragging. Right: fast dragging.

- **Gentle dragging: the two curves overlap**, and a modest number of trajectories samples the product well.
- **Fast dragging: they are far apart.** The average is carried by trajectories with $W \approx -\langle W\rangle$, and the simulation has almost none.
- This is the overlap problem of free-energy perturbation in Lecture 5.6, now for trajectories.

Trajectories with $W \approx -\langle W\rangle$ occur with a probability of the order $e^{-\beta W_{\rm diss}}$, so the number of repetitions needed grows as

$$
N \sim e^{\beta W_{\rm diss}}
$$

```{code-cell} python
:tags: [hide-input]
# fig: ft_convergence
def running_estimate(W):
    """The Jarzynski estimate of Delta F from the first N work values, for every N."""
    n = np.arange(1, len(W) + 1)
    shift = W.min()                                   # avoids overflow in the exponential
    return shift - kBT * np.log(np.cumsum(np.exp(-(W - shift) / kBT)) / n)

fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True, gridspec_kw={"wspace": 0.12})
n_rep, n_each = 8, 25000
for ax, (tau, dist, x_label) in zip(axes, ((8.0, 4.0, 250), (0.5, 6.0, 25))):
    W = drag(tau, n_traj=n_rep * n_each, n_steps=60, seed=5, L=dist).reshape(n_rep, n_each)
    for row in W:
        ax.semilogx(np.arange(1, n_each + 1), running_estimate(row), color=TEAL, lw=0.8, alpha=0.8)
    ax.axhline(0, color="black", lw=1.4)
    ax.axhline(W.mean(), color=ORANGE, ls="--", lw=1.6)
    ax.text(x_label, W.mean() + 0.6, r"mean work $\langle W\rangle$", color=ORANGE)
    ax.set_xlim(1, n_each); ax.set_xlabel("number of trajectories $N$")
    final = running_estimate(W.ravel())[-1]
    print(f"L = {dist:.0f}, tau = {tau:3.1f}: W_diss = {W.mean():5.2f} kT, exp(W_diss) = {np.exp(W.mean()):.3g}")
    print(f"    estimate of Delta F from all {W.size} trajectories: {final:5.2f} kT")
axes[0].set_ylim(-3, 18); axes[0].set_ylabel(r"estimate of $\Delta F$ / $k_BT$")
axes[0].text(250, -1.7, r"exact, $\Delta F = 0$", color="black")
axes[0].text(1.2, 16.2, r"$W_{\rm diss} = 1.8\,k_BT$", color=GRAY)
axes[1].text(1.2, -1.7, r"$W_{\rm diss} = 15\,k_BT$", color=GRAY)
plt.show()
```

Fig. The Jarzynski estimate $-k_BT\ln\big[\tfrac1N\sum_ie^{-\beta W_i}\big]$ as trajectories accumulate, for eight independent experiments (teal). Left: the trap is dragged over $4\sigma$ in $8\,\tau_r$. Right: over $6\sigma$ in $0.5\,\tau_r$.

- **With one trajectory the estimate is that trajectory's work.** As more are added it moves down from the mean work toward $\Delta F$.
- **It moves in jumps.** Each jump is the arrival of one rare trajectory with low work that then dominates the sum.
- **At $1.8\,k_BT$ of dissipation a few hundred trajectories are enough.** At $15\,k_BT$ the number needed is $e^{15} \approx 3\times10^6$. After 25 000 trajectories seven experiments are still 2 to 3 $k_BT$ too high, and one that caught a very rare trajectory is too low.

The equality is exact at any speed. It is useful when the dissipated work is no more than a few $k_BT$.

### A free-energy difference: tightening the trap

The dragged trap has $\Delta F = 0$ and Gaussian work. For a case with neither, keep the trap in place and change its stiffness from $\kappa_0$ to $\kappa_1$:

$$
U(x, \lambda) = \tfrac12\lambda\,x^2 \qquad \lambda:\ \kappa_0 \to \kappa_1
$$

The partition function of a harmonic trap is $Z = \sqrt{2\pi k_BT/\kappa}$, so tightening the trap costs

$$
\Delta F = -k_BT\ln\frac{Z_1}{Z_0} = \frac{k_BT}{2}\ln\frac{\kappa_1}{\kappa_0}
$$

The cost is entropic: the particle is confined to a smaller region. The work along a trajectory is $W = \tfrac12\int\dot\lambda\,x^2\,dt$. It is quadratic in a Gaussian variable, so it is not Gaussian, and for tightening it is never negative.

```{code-cell} python
:tags: [hide-input]
k0, k1 = 1.0, 4.0
dF = 0.5 * kBT * np.log(k1 / k0)

def U_stiff(x, lam):
    return 0.5 * lam * x**2

def stiffen(k_start, k_end, tau, n_traj, n_steps=200, seed=0):
    """Work of n_traj trajectories when the stiffness goes from k_start to k_end in the time tau."""
    rng = np.random.default_rng(seed)
    x0 = rng.normal(0.0, np.sqrt(kBT / k_start), n_traj)
    dt = tau / n_steps
    relax = lambda x, lam, rng: ou_step(x, 0.0, lam, dt, rng)
    return switch_work(U_stiff, relax, np.linspace(k_start, k_end, n_steps + 1), x0, rng)

W_fast = stiffen(k0, k1, tau=1e-9, n_traj=100000, n_steps=1, seed=2)     # one step: free-energy perturbation
W_mid = stiffen(k0, k1, tau=1.0, n_traj=100000, seed=2)
W_slow = stiffen(k0, k1, tau=30.0, n_traj=100000, seed=2)

print(f"exact Delta F = (kT/2) ln(kappa_1/kappa_0) = {dF:.4f}")
print("protocol        <W>   -kT ln<exp(-W/kT)>   fraction W < Delta F")
for name, W in (("instantaneous", W_fast), ("tau = 1", W_mid), ("tau = 30", W_slow)):
    print(f"{name:14s} {W.mean():5.3f} {-kBT * np.log(np.mean(np.exp(-W / kBT))):14.4f} {np.mean(W < dF):18.3f}")
```

```{code-cell} python
:tags: [hide-input]
# fig: ft_stiffness
fig, ax = plt.subplots(figsize=(6.4, 4.0))
bins = np.linspace(0, 4.5, 91)
for W, c in ((W_fast, CARDINAL), (W_mid, ORANGE), (W_slow, TEAL)):
    ax.hist(W, bins=bins, density=True, histtype="step", color=c, lw=1.8)
    ax.plot([W.mean()] * 2, [0, 0.16], color=c, lw=3)
ax.axvline(dF, color="black", lw=1.4, ls="--")
ax.text(dF + 0.07, 2.95, r"$\Delta F = \frac{1}{2}k_BT\ln 4$", color="black")
ax.text(1.05, 2.1, r"$\tau = 30\,\tau_r$", color=TEAL)
ax.text(1.45, 0.72, r"$\tau = \tau_r$", color=ORANGE)
ax.text(2.6, 0.3, "instantaneous", color=CARDINAL)
ax.set_xlim(0, 4.5); ax.set_ylim(0, 3.2)
ax.set_xlabel(r"work $W/k_BT$"); ax.set_ylabel(r"probability density $P(W)$")
plt.show()
```

Fig. The distribution of the work for a trap tightened from $\kappa_0$ to $4\kappa_0$ at three speeds, 100 000 trajectories each. The thick ticks on the axis mark the three mean values. Dashed: $\Delta F = 0.693\,k_BT$.

- **The mean work falls** from $1.5\,k_BT$ for the instantaneous switch to just above $\Delta F$ for the slow one.
- **The shape changes** from a strongly skewed distribution to a narrow peak around $\Delta F$.
- **The exponential average returns $\Delta F$ in all three cases**, to within the sampling error, and about half of the trajectories have $W < \Delta F$.

### The Crooks fluctuation theorem

The Jarzynski equality uses one process. A sharper statement compares a process with its reverse.

- **Forward:** start at equilibrium at $\lambda_0$ and run the protocol $\lambda_0 \to \lambda_1$. The work has the distribution $P_F(W)$.
- **Reverse:** start at equilibrium at $\lambda_1$ and run the protocol backward in time, $\lambda_1 \to \lambda_0$. The work has the distribution $P_R(W)$.

:::{important} **The Crooks fluctuation theorem**

$$
\frac{P_F(W)}{P_R(-W)} = e^{\beta(W - \Delta F)}
$$

- The work $W$ in the forward process is more likely than the work $-W$ in the reverse process, by a factor that is exponential in the dissipated work $W - \Delta F$.
- **The two distributions cross at $W = \Delta F$.** This locates the free-energy difference without an exponential average.
- **A straight line:** $\ln[P_F(W)/P_R(-W)] = \beta(W - \Delta F)$, with the slope $\beta$.
- **The Jarzynski equality follows.** Multiply by $P_R(-W)\,e^{-\beta W}$ and integrate over $W$.

:::

For the tightened trap the reverse process is loosening, $\kappa_1 \to \kappa_0$, started at equilibrium in the tight trap. Loosening returns work, so $W$ is negative in the reverse process.

```{code-cell} python
:tags: [hide-input]
tau = 1.0
W_F = stiffen(k0, k1, tau, n_traj=200000, seed=7)          # forward: tighten
W_R = stiffen(k1, k0, tau, n_traj=200000, seed=8)          # reverse: loosen

print(f"forward: <W> = {W_F.mean():+.3f}   reverse: <W> = {W_R.mean():+.3f}   Delta F = {dF:.3f}")
print(f"Jarzynski estimate, forward: {-kBT * np.log(np.mean(np.exp(-W_F / kBT))):+.4f}"
      f"   reverse: {-kBT * np.log(np.mean(np.exp(-W_R / kBT))):+.4f}")
```

```{code-cell} python
:tags: [hide-input]
# fig: ft_crooks
bins = np.linspace(0, 3.6, 61)
centers = 0.5 * (bins[1:] + bins[:-1])
nF, _ = np.histogram(W_F, bins=bins)
nR, _ = np.histogram(-W_R, bins=bins)
pF = nF / (len(W_F) * np.diff(bins))
pR = nR / (len(W_R) * np.diff(bins))

fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"wspace": 0.3})
ax.stairs(pF, bins, color=TEAL, lw=2)
ax.stairs(pR, bins, color=CARDINAL, lw=2)
ax.axvline(dF, color="black", lw=1.2, ls="--")
ax.text(dF + 0.08, 1.75, r"$\Delta F$", color="black")
ax.text(1.5, 0.62, "forward (tighten)\n$P_F(W)$", color=TEAL)
ax.text(0.95, 1.25, "reverse (loosen)\n$P_R(-W)$", color=CARDINAL)
ax.set_xlim(0, 3.6); ax.set_ylim(0, 1.95)
ax.set_xlabel(r"work $W/k_BT$"); ax.set_ylabel("probability density")

ok = (nF > 100) & (nR > 100)
bx.axhline(0, color="#ced4da", lw=1); bx.axvline(dF, color="black", lw=1.2, ls="--")
bx.plot(centers, (centers - dF) / kBT, color=GRAY, lw=1.8)
bx.plot(centers[ok], np.log(pF[ok] / pR[ok]), "o", color=TEAL, ms=5, mfc="white", mew=1.4)
bx.text(1.9, 0.75, r"$\beta\,(W - \Delta F)$", color=GRAY)
bx.set_xlim(0, 3.6)
bx.set_xlabel(r"work $W/k_BT$"); bx.set_ylabel(r"$\ln\,[P_F(W)/P_R(-W)]$")
plt.show()
```

Fig. The Crooks theorem for a trap tightened in the time $\tau_r$ and loosened in the same time, 200 000 trajectories each. Left: the distribution of the work of tightening, and of minus the work of loosening. Right: the logarithm of their ratio (points) and the line $\beta(W - \Delta F)$.

- **The two distributions have different shapes, and neither is Gaussian.**
- **They cross at $\Delta F$**, and the logarithm of their ratio falls on the predicted line. No parameter is fitted.
- The crossing lies where both histograms have data. This is why the Crooks route needs far fewer repetitions than the Jarzynski average.

:::{note} **Example: reading a pair of histograms**

An RNA hairpin is unfolded by pulling, and refolded by the reverse protocol. The histogram of the unfolding work and the histogram of minus the refolding work cross at $110\,k_BT$. What is the free energy of unfolding in kJ/mol at 298 K? At $W = 113\,k_BT$, how do the heights of the two histograms compare?

**Solution.** The crossing point is $\Delta F$:

$$
\Delta F = 110\,k_BT = 110\times2.48\ \text{kJ/mol} = 273\ \text{kJ/mol}
$$

This includes the work of stretching the handles and the unfolded strand, which must be subtracted to get the free energy of the hairpin alone. Three $k_BT$ above the crossing,

$$
\frac{P_F(W)}{P_R(-W)} = e^{3} = 20
$$

The unfolding histogram is 20 times higher there than the mirrored refolding histogram.
:::

### Microscopic reversibility

Where does such a relation come from? From the property that made the Metropolis algorithm work. In [Lecture 4.3](../4_ising/02_MCMC.md) detailed balance tied the probabilities of a move and of its reverse to the Boltzmann factor of the energy change, and in [Lecture 6.5](05_master_equations.md) it tied the two rate constants of a link. Overdamped Langevin dynamics has the same property, step by step, also while the potential is changing.

:::{important} **Microscopic reversibility**

$$
\frac{\mathcal{P}_F[\,x(t)\mid x(0)\,]}{\mathcal{P}_R[\,\tilde x(t)\mid\tilde x(0)\,]} = e^{-\beta Q[x(t)]}
$$

- $\mathcal{P}_F$: the probability of the path $x(t)$ under the protocol $\lambda(t)$, given its starting point. The probability of a Brownian path is written out in [Appendix B5](../appendix_b/05_path_integrals.md).
- $\mathcal{P}_R$: the probability of the reversed path $\tilde x(t) = x(\tau - t)$ under the reversed protocol.
- $Q$: the heat absorbed along the path. A path that gives heat to the bath is more probable than its reverse, by the exponential of the entropy $-Q/T$ gained by the bath in units of $k_B$.

:::

:::{tip} **Going further: one step and its reverse**
:class: dropdown

**Step 1: the probability of one short step.** In a fixed potential with the force $f = -\partial U/\partial x$, the displacement in a time $\Delta t$ is Gaussian with the mean $f(x)\Delta t/m\gamma$ and the variance $2D\Delta t$, with $D = k_BT/m\gamma$ (Lecture 6.1):

$$
P(x \to x') \propto \exp\left[-\frac{\big(x' - x - f(x)\,\Delta t/m\gamma\big)^2}{4D\,\Delta t}\right]
$$

**Step 2: the reverse step** $x' \to x$ has the same form with $x$ and $x'$ exchanged:

$$
P(x' \to x) \propto \exp\left[-\frac{\big(x - x' - f(x')\,\Delta t/m\gamma\big)^2}{4D\,\Delta t}\right]
$$

**Step 3: divide.** The squares of $x' - x$ cancel. The cross terms add to $\big(f(x) + f(x')\big)(x' - x)/2m\gamma D$, and the terms of order $\Delta t$ are negligible for a short step. With $m\gamma D = k_BT$,

$$
\frac{P(x \to x')}{P(x' \to x)} = \exp\left[\beta\,\frac{f(x) + f(x')}{2}\,(x' - x)\right]
$$

**Step 4: recognize the heat.** The mean force times the displacement is minus the change of the potential:

$$
\frac{P(x \to x')}{P(x' \to x)} = e^{-\beta[U(x') - U(x)]} = e^{-\beta Q}
$$

**Step 5: chain the steps.** A path is a sequence of steps, and its probability is the product of theirs. The heats add, which gives the box.

- With the potential fixed, this is the result of [Lecture 6.4](04_rates.md): the path up a barrier is less probable than the path down, reversed, by $e^{-\beta\Delta U}$.
- Step 4 is detailed balance for one step. The Einstein relation $D = k_BT/m\gamma$ is what makes the ratio a Boltzmann factor.
:::

:::{tip} **Going further: from microscopic reversibility to Crooks and Jarzynski**
:class: dropdown

**Step 1: the probability of a whole path.** Use the discrete protocol: work steps $\lambda_j \to \lambda_{j+1}$ at fixed $x_j$, alternating with heat steps $x_j \to x_{j+1}$ at fixed $\lambda_{j+1}$. The forward path starts at equilibrium at $\lambda_0$:

$$
\mathcal{P}_F[x_0, \dots, x_n] = \frac{e^{-\beta U(x_0, \lambda_0)}}{Z_0}\prod_{j=0}^{n-1}T_{\lambda_{j+1}}(x_j \to x_{j+1})
$$

Here $T_\lambda(x \to x')$ is the probability of a heat step. It obeys detailed balance with $e^{-\beta U(x, \lambda)}$.

**Step 2: the reversed path** starts at equilibrium at $\lambda_n$ and visits the same points in the opposite order:

$$
\mathcal{P}_R[x_n, \dots, x_0] = \frac{e^{-\beta U(x_n, \lambda_n)}}{Z_n}\prod_{j=0}^{n-1}T_{\lambda_{j+1}}(x_{j+1} \to x_j)
$$

**Step 3: divide.** Detailed balance turns each ratio of heat steps into a Boltzmann factor, and their product into $e^{-\beta Q}$. The prefactors give $e^{\beta(\Delta U - \Delta F)}$, with $Z_n/Z_0 = e^{-\beta\Delta F}$:

$$
\frac{\mathcal{P}_F[\text{path}]}{\mathcal{P}_R[\text{reversed path}]} = e^{\beta(\Delta U - \Delta F)}\,e^{-\beta Q} = e^{\beta(W - \Delta F)}
$$

The last step is the first law, $\Delta U - Q = W$.

**Step 4: collect the paths with the same work.** The reversed path has the work $-W$. Summing the forward probabilities over all paths with the work $W$ gives the Crooks theorem:

$$
P_F(W) = e^{\beta(W - \Delta F)}\,P_R(-W)
$$

**Step 5: integrate.** Multiply by $e^{-\beta W}$ and integrate over $W$. The reverse distribution is normalized:

$$
\int P_F(W)\,e^{-\beta W}\,dW = e^{-\beta\Delta F}\int P_R(-W)\,dW = e^{-\beta\Delta F}
$$

- Nothing requires the steps to be small. The simulations of this page obey both theorems to within the sampling error for any number of steps.
- The chain is: detailed balance for one step, microscopic reversibility for a path, Crooks for the work distributions, Jarzynski for one average, the second law for one inequality. Each link discards information.
:::

### Entropy production and the arrow of time

The dissipated work of one trajectory has a direct meaning. With the first law, and with $\Delta F = \Delta U_{\rm eq} - T\Delta S$ between the two equilibrium states,

$$
W - \Delta F = -Q + T\Delta S = T\,\Delta S_{\rm bath} + T\,\Delta S = T\,\Delta S_{\rm tot}
$$

The heat $-Q$ given to the bath raises its entropy by $-Q/T$, and $\Delta S$ is the change of the entropy of the system. Dissipated work is $T$ times the entropy produced in the system and the bath together. The Jarzynski equality is then the statement $\langle e^{-\Delta S_{\rm tot}/k_B}\rangle = 1$, and the second law is $\langle\Delta S_{\rm tot}\rangle \ge 0$. Trajectories with negative entropy production exist, with an exponentially small weight.

Take the logarithm of the Crooks theorem and average it over the forward process. The right side becomes a relative entropy, the quantity of [Lecture 1.4](../1_stats/Entropy.md) that measures how well two distributions can be told apart.

:::{important} **Dissipation is relative entropy**

$$
\langle W\rangle - \Delta F = k_BT\,D\big(\mathcal{P}_F\,\big\|\,\mathcal{P}_R\big) \ge 0
\qquad
D(P\|Q) = \sum P\ln\frac{P}{Q}
$$

- $\mathcal{P}_F$: the probabilities of the forward paths. $\mathcal{P}_R$: the probabilities of the same paths, run backward, in the reverse process.
- The dissipated work in units of $k_BT$ measures how easily a movie of the process can be told from a movie of the reverse process played backward.
- A reversible process has $\mathcal{P}_F = \mathcal{P}_R$. The movie looks equally plausible in both directions, and nothing is dissipated.
- A relative entropy is never negative. This is the second law.

:::

Here is a game that makes the point concrete. A coin is tossed. On heads you are shown a movie of the forward process, on tails a movie of the reverse process played backward. You measure the work $W$ in the movie. Bayes' theorem with the Crooks theorem gives the probability that the movie shows the forward process:

$$
P(\text{forward}\mid W) = \frac{P_F(W)}{P_F(W) + P_R(-W)} = \frac{1}{1 + e^{-\beta(W - \Delta F)}}
$$

```{code-cell} python
:tags: [hide-input]
# fig: ft_arrow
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
print("tau / tau_r               :", " ".join(f"{x:6.0f}" for x in tau_list))
print("dissipated work / kT      :", " ".join(f"{x:6.3f}" for x in diss))
print("relative entropy          :", " ".join(f"{x:6.3f}" for x in kl))

fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"wspace": 0.3})
ax.semilogx(tau_list, diss, "-", color=TEAL)
ax.semilogx(tau_list, kl, "s", color=CARDINAL, ms=8, mfc="none", mew=1.8)
ax.text(2.6, 0.2, "from the mean work,\n" + r"$\beta\,(\langle W\rangle - \Delta F)$", color=TEAL)
ax.text(1.0, 0.035, "from the two\nhistograms", color=CARDINAL)
ax.set_ylim(0, 0.3)
ax.set_xticks(tau_list); ax.set_xticklabels([f"{x:.0f}" for x in tau_list]); ax.minorticks_off()
ax.set_xlabel(r"switching time $\tau/\tau_r$"); ax.set_ylabel("dissipation / $k_BT$")

edges = np.linspace(0, 3.6, 25)
mid = 0.5 * (edges[1:] + edges[:-1])
cF, _ = np.histogram(W_F, bins=edges)
cR, _ = np.histogram(-W_R, bins=edges)
keep = cF + cR > 400
wd = np.linspace(-1.2, 3.2, 200)
bx.axhline(0.5, color="#ced4da", lw=1); bx.axvline(dF, color="black", lw=1.2, ls="--")
bx.plot(wd + dF, 1 / (1 + np.exp(-wd / kBT)), color=GRAY, lw=1.8)
bx.plot(mid[keep], cF[keep] / (cF[keep] + cR[keep]), "o", color=TEAL, ms=5, mfc="white", mew=1.4)
bx.text(dF + 0.08, 0.06, r"$\Delta F$", color="black")
bx.set_xlim(0, 3.6); bx.set_ylim(0, 1)
bx.set_xlabel(r"work in the movie, $W/k_BT$"); bx.set_ylabel(r"$P(\mathrm{forward}\mid W)$")
plt.show()
```

Fig. Left: the dissipated work of tightening the trap against the switching time, from the mean work (line) and as the relative entropy between the histograms of the forward work and of minus the reverse work (squares). Right: among all movies with a given work, the fraction that show the forward process (points), and the logistic function (line).

- **Two independent estimates of the dissipation agree**, and both go to zero for slow switching.
- **The direction of time is read from the dissipated work of the movie.** At many $k_BT$ the answer is certain. At a fraction of $k_BT$ it is little better than a guess.
- **The arrow of time is blurred over a few $k_BT$.** For this protocol the dissipation is below $1\,k_BT$, and the direction is hard to call.

### Steady states

Everything so far concerned a system driven from one equilibrium state to another. A driven cycle of [Lecture 6.5](05_master_equations.md), or the Brownian particle on a ring of [Lecture 6.2](02_fokker_planck.md), never reaches equilibrium. It settles into a steady state that carries a current and gives heat to the bath at a constant rate.

The simplest case is a molecular motor that steps forward with the rate $k_+$ and backward with the rate $k_-$. A forward step releases the free energy $\Delta\mu$, less the work done against a load, and local detailed balance fixes the ratio $k_+/k_- = e^{\Delta\mu/k_BT}$. Each forward step gives the heat $\Delta\mu$ to the bath and produces the entropy $\Delta\mu/T$. Each backward step takes it back. Let $n$ be the net number of steps in the time $t$.

:::{important} **The fluctuation theorem for a steady state**

$$
\frac{P_t(n)}{P_t(-n)} = e^{n\,\Delta\mu/k_BT}
\qquad\qquad
I(-j) - I(j) = \frac{\Delta\mu}{k_BT}\,j
$$

- $n\,\Delta\mu/T$: the entropy produced by a net advance of $n$ steps. A history that produces entropy is more probable than one that destroys the same amount, by the exponential of that entropy in units of $k_B$.
- $I(j)$: the **rate function** of the current $j = n/t$, defined by $P_t(n) \asymp e^{-t\,I(n/t)}$ for long times. The theorem is a symmetry of the rate function.
- The entropy produced grows in proportion to the time. Runs against the driving become exponentially rare in the time, and for a macroscopic current they are never seen.

:::

:::{tip} **Going further: the fluctuation theorem as a symmetry of a rate function**
:class: dropdown

**Step 1: the generating function.** Forward and backward steps come at random with constant rates, so their numbers in the time $t$ are independent Poisson variables with the means $k_+t$ and $k_-t$. A Poisson count with the mean $\mu$ has the generating function $\langle e^{qn}\rangle = e^{\mu(e^q - 1)}$ ([Lecture 1.3](../1_stats/RandomWalk.md)), so for $n = n_+ - n_-$

$$
\big\langle e^{qn}\big\rangle = e^{t\,\psi(q)} \qquad \psi(q) = k_+\,(e^{q} - 1) + k_-\,(e^{-q} - 1)
$$

**Step 2: a symmetry.** Let $A = \Delta\mu/k_BT$, so that $k_+ = k_-\,e^{A}$. Replace $q$ by $-q - A$. The two terms change places:

$$
k_+\,e^{-q - A} = k_-\,e^{-q} \qquad k_-\,e^{q + A} = k_+\,e^{q} \quad\Longrightarrow\quad \psi(-q - A) = \psi(q)
$$

**Step 3: the rate function is a Legendre transform** of $\psi$ ([Appendix A6](../appendix_a/a6_large_deviations.md), [Appendix A5](../appendix_a/a5_legendre.md)):

$$
I(j) = \max_q\big[\,q\,j - \psi(q)\,\big]
$$

**Step 4: transfer the symmetry.** In $I(-j)$ substitute $q = -q' - A$ and use step 2:

$$
I(-j) = \max_{q'}\big[\,(q' + A)\,j - \psi(q')\,\big] = I(j) + A\,j
$$

**Step 5: back to probabilities.** With $P_t(n) \asymp e^{-t\,I(n/t)}$,

$$
\frac{P_t(n)}{P_t(-n)} \asymp e^{t\,[I(-j) - I(j)]} = e^{A\,n}
$$

For this model the ratio is exact at every time, not only at long times.

- **The same pair as in equilibrium.** $\psi(q)$ plays the role of a free energy, $t$ the role of the system size, and $I(j)$ the role of an entropy. They are Legendre transforms of each other, as $\ln Z$ and $S$ are in Module 3.
- **At $q = -A$** the symmetry gives $\psi(-A) = \psi(0) = 0$, that is $\langle e^{-n\Delta\mu/k_BT}\rangle = 1$. This is the steady-state twin of the Jarzynski equality.
- **Near equilibrium** expand $\psi(q) \approx v\,q + D_n\,q^2$, with the mean velocity $v$ and the diffusion coefficient $D_n$ of the count. Then $\psi(-A) = 0$ gives $v = D_n\,\Delta\mu/k_BT$: the Einstein relation of Lecture 6.1. Linear response is the first term of the fluctuation theorem.
:::

```{code-cell} python
:tags: [hide-input]
# fig: ft_steady
A = 1.0                                                # Delta mu / kT of one step
k_plus, k_minus = np.exp(A / 2), np.exp(-A / 2)
rng = np.random.default_rng(3)
n_runs = 2_000_000

fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"wspace": 0.3})
ax.axvspan(-12, 0, color=GRAY, alpha=0.13)
bx.plot([0, 7.5], [0, 7.5 * A], color=GRAY, lw=1.8)
print("   t   mean n   fraction of runs with n < 0")
for t_obs, c, mk, size in ((2.0, GRAY, "s", 11), (6.0, TEAL, "o", 7), (18.0, CARDINAL, "^", 4)):
    n = rng.poisson(k_plus * t_obs, n_runs) - rng.poisson(k_minus * t_obs, n_runs)
    grid = np.arange(-12, 41)
    ax.plot(grid, stats.skellam.pmf(grid, k_plus * t_obs, k_minus * t_obs), "-", color=c, lw=1.6)
    counts = {m: np.sum(n == m) for m in range(-9, 10)}
    ms = [m for m in range(1, 10) if counts[m] > 200 and counts[-m] > 200]
    bx.plot(ms, [np.log(counts[m] / counts[-m]) for m in ms], mk, color=c, mfc="white", mew=1.5, ms=size)
    print(f"{t_obs:4.0f} {n.mean():8.2f} {np.mean(n < 0):14.4f}")
ax.text(3.6, 0.2, "$t = 2$", color=GRAY); ax.text(10.5, 0.105, "$t = 6$", color=TEAL)
ax.text(24, 0.07, "$t = 18$", color=CARDINAL)
ax.text(-11.3, 0.205, "$n < 0$", color=GRAY)
ax.set_xlim(-12, 40); ax.set_ylim(0, 0.23)
ax.set_xlabel("net number of steps $n$"); ax.set_ylabel("probability $P_t(n)$")
bx.text(4.2, 2.6, r"$n\,\Delta\mu/k_BT$", color=GRAY)
bx.set_xlim(0, 7.5); bx.set_ylim(0, 7.5)
bx.set_xlabel("net number of steps $n$"); bx.set_ylabel(r"$\ln\,[P_t(n)/P_t(-n)]$")
plt.show()
```

Fig. A motor that steps forward and backward with $\Delta\mu = 1\,k_BT$ for each step. Left: the distribution of the net number of steps after three times, in units of $1/\sqrt{k_+k_-}$. Right: the logarithm of the ratio of the probabilities of $n$ and of $-n$ steps, from two million simulated runs at each time (squares, circles and triangles in the order of the times), and the line $n\,\Delta\mu/k_BT$.

- **The distribution moves forward and spreads.** The part with a net backward motion shrinks from 10% of the runs to 0.1%.
- **The ratio is the same straight line at all three times.** It depends on the entropy produced and on nothing else.
- **A weakly driven motor often runs backward for a while.** A motor driven by $20\,k_BT$ for each step almost never does.

:::{note} **Example: backward steps of a motor**

A motor is observed to take 100 forward steps for each backward step. How much free energy does it dissipate in one step? If it steps 50 times a second, how much heat does it produce in a second, in $k_BT$ and in watts at 300 K?

**Solution.** The ratio of forward to backward steps is the ratio of the two rates:

$$
\frac{k_+}{k_-} = e^{\Delta\mu/k_BT} = 100 \quad\Longrightarrow\quad \Delta\mu = k_BT\ln100 = 4.6\,k_BT
$$

Here $\Delta\mu$ is what is left for dissipation after any work against a load. The net rate is $50\times(1 - 0.01) = 49.5$ steps in a second, so the heat is

$$
49.5\ \text{s}^{-1}\times4.6\,k_BT = 228\,k_BT\ \text{s}^{-1} = 9.4\times10^{-19}\ \text{W}
$$

Counting backward steps measures the entropy production of a single molecule, with no calorimeter. A motor that dissipated nothing would step backward as often as forward. Directed motion is paid for in dissipation.
:::

### Free energies from experiments far from equilibrium

The fluctuation theorems changed how free energies are measured, in the laboratory and on the computer.

- **Pulling single molecules.** An RNA hairpin held between two beads is unfolded by pulling the beads apart and refolded by bringing them together. The work is a few tens of $k_BT$ and differs from pull to pull. The Jarzynski equality gave the unfolding free energy from pulls at rates where the work was clearly dissipative (2002), and the crossing of the unfolding and refolding histograms gave it with far fewer pulls (2005).
- **Steered molecular dynamics.** A harmonic restraint is moved along a coordinate in a simulation, for instance to pull a ligand out of a binding pocket, and the work is recorded for many repetitions. This is the moving restraint of [Theoretical Biophysics 1.3](https://dpotoyan.github.io/TheoBiophys/enhanced-sampling/). Simulated pulls are many orders of magnitude faster than laboratory ones, the dissipation is large, and the convergence of the Jarzynski average is the practical limit.
- **Free-energy calculations.** Thermodynamic integration, free-energy perturbation and switching at a finite speed are one family: the slow, the instantaneous and the intermediate member of the same protocol. The best estimators combine forward and reverse work, as the Crooks theorem suggests. The acceptance-ratio method of Lecture 5.6 is the optimal way of doing so.

The widget repeats a switching experiment on a Brownian bead and builds the work histogram, one trajectory at a time. Choose between dragging the trap over $3\sigma$, with $\Delta F = 0$, and tightening it from $\kappa_0$ to $4\kappa_0$, with $\Delta F = k_BT\ln2$. The switching time is $\tau = 3\,\tau_r/\text{speed}$. Three markers show $\Delta F$, the mean work, and the Jarzynski estimate from the trajectories collected so far.

```{anywidget} ../widgets/jarzynski_trap.mjs
{"speed": 1.0, "kT": 1.0}
```

- **At a low speed the three markers nearly coincide**, and a large share of the trajectories falls below $\Delta F$ (shaded).
- **Raise the speed.** The mean work moves away from $\Delta F$. The Jarzynski estimate returns to it once enough trajectories are collected.
- **Drag at the highest speed and lower the temperature.** The dissipation is now many $k_BT$. The estimate stays above $\Delta F$ and drops in jumps, each time a rare trajectory with low work arrives.

### Information and Maxwell's demon

Maxwell imagined a small being that watches the molecules of a gas and opens a door for the fast ones, creating a temperature difference without doing work. Szilard reduced the idea to one molecule in a box. Measure which half the molecule is in, insert a piston on the other side, and let the molecule push it out at constant temperature. Each cycle extracts the work $k_BT\ln2$ from a single heat bath, which the second law forbids.

A protocol that depends on the outcome of a measurement is a **feedback** protocol, and for it the second law changes by the information gained.

:::{important} **The second law with feedback**

$$
\langle W\rangle \ge \Delta F - k_BT\,I
$$

- $I$: the mutual information between the outcome of the measurement and the state of the system, in natural units ([Lecture 1.4](../1_stats/Entropy.md)).
- A perfect measurement of one binary degree of freedom gives $I = \ln2$. The Szilard engine reaches the bound, $W = -k_BT\ln2$ in each cycle.
- **Landauer's principle:** erasing one bit of memory dissipates at least $k_BT\ln2$ of heat. The memory of the demon must be reset before the next cycle, and the work gained from the information is paid back then.

:::

Information is a thermodynamic resource, with the exchange rate $k_BT\ln2$ for each bit. An engine of Szilard's kind and Landauer's bound have both been realized in experiments on single colloidal particles, close relatives of the dragged bead.

:::{note} **Example: the price of a bit**

How much work can a Szilard engine extract from one perfect measurement at 300 K? Compare the least heat needed to erase one gigabyte of memory with the energy of one ATP hydrolysis, $20\,k_BT$.

**Solution.** One bit is worth

$$
k_BT\ln2 = (4.14\times10^{-21}\ \text{J})(0.693) = 2.9\times10^{-21}\ \text{J}
$$

which is 1.7 kJ/mol, less than the thermal energy $RT = 2.5$ kJ/mol. One gigabyte is $8\times10^{9}$ bits:

$$
8\times10^{9}\times2.9\times10^{-21}\ \text{J} = 2.3\times10^{-11}\ \text{J}
$$

This is the energy of $2.3\times10^{-11}/(20\times4.14\times10^{-21}) = 2.8\times10^{8}$ ATP molecules, about $5\times10^{-16}$ mol. Real memory dissipates many orders of magnitude more than the bound. The $20\,k_BT$ of one GTP, which a ribosome spends to proofread one amino acid, is about 30 times the price of one bit.
:::

### Summary

```{list-table}
:header-rows: 1
:widths: 22 38 40

* - Idea
  - Key equation
  - What it says
* - First law for a trajectory
  - $dU = \dfrac{\partial U}{\partial\lambda}d\lambda + \dfrac{\partial U}{\partial x}dx$
  - Work moves the potential, heat moves the particle. Both are random.
* - Second law
  - $\langle W\rangle \ge \Delta F$
  - A statement about the mean. Single trajectories fall below $\Delta F$.
* - Jarzynski equality
  - $\langle e^{-\beta W}\rangle = e^{-\beta\Delta F}$
  - Exact at any speed. Needs about $e^{\beta W_{\rm diss}}$ repetitions.
* - Crooks theorem
  - $\dfrac{P_F(W)}{P_R(-W)} = e^{\beta(W - \Delta F)}$
  - Forward and reverse work distributions cross at $\Delta F$.
* - Microscopic reversibility
  - $\dfrac{\mathcal{P}_F[x(t)]}{\mathcal{P}_R[\tilde x(t)]} = e^{-\beta Q}$
  - Detailed balance for paths. The source of both theorems.
* - Entropy production
  - $W - \Delta F = T\Delta S_{\rm tot}$, $\;\langle\cdot\rangle = k_BT\,D(\mathcal{P}_F\|\mathcal{P}_R)$
  - Dissipation tells a movie from its reverse.
* - Steady state
  - $\dfrac{P_t(n)}{P_t(-n)} = e^{n\Delta\mu/k_BT}$
  - A symmetry of the rate function of the current.
```

Further reading: K. Sekimoto, Prog. Theor. Phys. Suppl. **130**, 17 (1998); C. Jarzynski, Phys. Rev. Lett. **78**, 2690 (1997); G. E. Crooks, Phys. Rev. E **60**, 2721 (1999); G. M. Wang et al., Phys. Rev. Lett. **89**, 050601 (2002); J. Liphardt et al., Science **296**, 1832 (2002); D. Collin et al., Nature **437**, 231 (2005); V. Blickle et al., Phys. Rev. Lett. **96**, 070603 (2006); T. Sagawa and M. Ueda, Phys. Rev. Lett. **104**, 090602 (2010); C. Jarzynski, Annu. Rev. Condens. Matter Phys. **2**, 329 (2011), a readable review of most of this page; U. Seifert, Rep. Prog. Phys. **75**, 126001 (2012).

This lecture closes the core of the course. It began with the counting of states at equilibrium and ends with equalities that hold far from it, and the same objects appear at both ends: partition functions, relative entropies and rate functions. The course [Theoretical Biophysics](https://dpotoyan.github.io/TheoBiophys/) uses them once more, to infer distributions from data, and runs the Langevin dynamics of this module backward in time to generate samples.

### Problems

Problems 1 to 5 come with worked solutions. Problems 6 to 8 are for class and homework, without solutions.

#### Problem 1: A sudden jump of the trap

A bead is at equilibrium in the trap $U = \tfrac12\kappa x^2$. At $t = 0$ the center of the trap jumps to $x = L$. (a) Find the work as a function of the position $x$ of the bead at the moment of the jump, and the distribution of the work. (b) Verify that $\langle e^{-\beta W}\rangle = 1$ and that $\sigma_W^2 = 2k_BT\langle W\rangle$. (c) For $L = 4\sigma$, what fraction of jumps has $W < 0$, and where was the bead in those cases? (d) Roughly how many jumps does the Jarzynski average need?

:::{admonition} **Solution**
:class: dropdown solution

(a) The bead does not move during the jump, so the work is the change of its potential energy:

$$
W = \tfrac12\kappa\,(x - L)^2 - \tfrac12\kappa\,x^2 = \tfrac12\kappa L^2 - \kappa L\,x
$$

The position is Gaussian with the mean 0 and the variance $k_BT/\kappa$. The work is linear in $x$, so it is Gaussian with

$$
\langle W\rangle = \tfrac12\kappa L^2 \qquad \sigma_W^2 = \kappa^2L^2\,\frac{k_BT}{\kappa} = \kappa L^2\,k_BT
$$

(b) The variance is $2k_BT\langle W\rangle$. For a Gaussian variable

$$
\big\langle e^{-\beta W}\big\rangle = e^{-\beta\langle W\rangle + \beta^2\sigma_W^2/2} = e^{-\beta\langle W\rangle + \beta\langle W\rangle} = 1
$$

as it must be, since moving a trap has $\Delta F = 0$.

(c) With $L = 4\sigma$ and $\sigma^2 = k_BT/\kappa$, the mean is $8\,k_BT$ and the standard deviation is $4\,k_BT$. Negative work lies more than 2 standard deviations below the mean, a fraction of 2.3%. The condition $W < 0$ is $x > L/2$: the bead was already more than halfway to the new center, and the jump lowered its energy.

(d) The average is carried by work values near $-\langle W\rangle = -8\,k_BT$, which need $x \approx L$, a bead that happens to sit at the new center. The estimate $N \sim e^{\beta W_{\rm diss}} = e^{8} \approx 3000$ gives the scale. Work below $-8\,k_BT$ lies 4 standard deviations below the mean, a fraction of $3\times10^{-5}$, so a sample that covers the important region well needs tens of thousands of jumps.
:::

#### Problem 2: Tightening and loosening

The stiffness of a trap is switched instantaneously between $\kappa_0$ and $\kappa_1 = r\,\kappa_0$, with $r > 1$. (a) Show by Gaussian integration that $\langle e^{-\beta W}\rangle = 1/\sqrt{r}$ for tightening and $\sqrt{r}$ for loosening. (b) Find the mean dissipated work in each direction, and evaluate both for $r = 4$. (c) For which values of $r$ is the variance of $e^{-\beta W}$ finite in each direction? Which direction is the better one for the Jarzynski estimate of $\Delta F$?

:::{admonition} **Solution**
:class: dropdown solution

(a) For tightening the work is $W = \tfrac12(\kappa_1 - \kappa_0)x^2$, with $x$ drawn from the wide trap:

$$
\big\langle e^{-\beta W}\big\rangle = \sqrt{\frac{\beta\kappa_0}{2\pi}}\int e^{-\beta\kappa_0x^2/2}\,e^{-\beta(\kappa_1 - \kappa_0)x^2/2}\,dx = \sqrt{\frac{\kappa_0}{\kappa_1}} = \frac{1}{\sqrt r}
$$

For loosening $W = -\tfrac12(\kappa_1 - \kappa_0)x^2$, with $x$ drawn from the tight trap. The exponent is now $-\beta\kappa_0x^2/2$, and the integral gives $\sqrt{\kappa_1/\kappa_0} = \sqrt r$. Both agree with $\Delta F = \pm\tfrac12k_BT\ln r$.

(b) The mean of $x^2$ is $k_BT/\kappa_0$ in the wide trap and $k_BT/\kappa_1$ in the tight one:

$$
\langle W\rangle_{\rm tighten} = \frac{k_BT}{2}\,(r - 1) \qquad \langle W\rangle_{\rm loosen} = -\frac{k_BT}{2}\left(1 - \frac1r\right)
$$

Subtracting $\Delta F = \pm\tfrac12k_BT\ln r$,

$$
W_{\rm diss}^{\rm tighten} = \frac{k_BT}{2}\,(r - 1 - \ln r) \qquad W_{\rm diss}^{\rm loosen} = \frac{k_BT}{2}\left(\ln r - 1 + \frac1r\right)
$$

For $r = 4$ these are $0.81\,k_BT$ and $0.32\,k_BT$. Both are positive, and they are not equal.

(c) The second moment of $e^{-\beta W}$ is a Gaussian integral with twice the exponent. For tightening it is $\sqrt{\kappa_0/(2\kappa_1 - \kappa_0)}$, finite for every $r$. For loosening the integrand is $e^{-\beta(2\kappa_0 - \kappa_1)x^2/2}$, and the integral is finite only for $\kappa_1 < 2\kappa_0$. For $r \ge 2$ the loosening estimate has an infinite variance: it is dominated by beads far out in the tail of the tight trap, where the wide trap would have placed them often. Tightening is the better direction. Its estimate is carried by beads near the center, which the wide trap samples well. This is the rule of Lecture 5.6: sample the broad distribution and reweight toward the narrow one.
:::

#### Problem 3: The arrow of time and the size of the system

(a) You are shown a movie of a pulling experiment with $W - \Delta F = 3\,k_BT$. What is the probability that it shows the forward process, and not the reverse process played backward? What if $W - \Delta F = -3\,k_BT$? (b) $N$ independent beads are dragged with the same protocol, each with the mean work $0.5\,k_BT$ and $\Delta F = 0$. Find the probability that the total work is negative for $N = 1$, 100 and $10^4$. (c) A piston compresses a gas at 300 K. Bound the probability that the work falls below $\Delta F$ by one nanojoule.

:::{admonition} **Solution**
:class: dropdown solution

(a) The logistic function of this page gives

$$
P(\text{forward}\mid W) = \frac{1}{1 + e^{-3}} = 0.95
$$

For $W - \Delta F = -3\,k_BT$ it is $1/(1 + e^{3}) = 0.05$: the movie almost certainly shows the reverse process played backward.

(b) The work of one bead is Gaussian with the mean $0.5\,k_BT$ and the variance $2k_BT\langle W\rangle = 1\,(k_BT)^2$. For $N$ independent beads the means and the variances add, so the total has the mean $0.5N$ and the standard deviation $\sqrt N$, in $k_BT$. Negative total work lies $0.5\sqrt N$ standard deviations below the mean:

| $N$ | standard deviations | probability |
|---|---|---|
| 1 | 0.5 | 0.31 |
| 100 | 5 | $3\times10^{-7}$ |
| $10^4$ | 50 | $10^{-545}$ |

The probability falls as $e^{-N/8}$. A violation that is common for one bead is impossible to observe for ten thousand.

(c) One nanojoule is $10^{-9}/(4.14\times10^{-21}) = 2.4\times10^{11}\,k_BT$. The bound gives

$$
P(W < \Delta F - 1\ \text{nJ}) \le e^{-2.4\times10^{11}}
$$

No experiment will ever see it. The second law is a statistical statement, and for a macroscopic system its statistics leave no room.
:::

#### Problem 4: A motor seen for a short time

A motor steps forward with the rate $k_+ = 50\ \text{s}^{-1}$ and backward with $k_- = 0.5\ \text{s}^{-1}$. It is watched for 0.1 s. (a) Find the probability that it has made a net advance of exactly $+1$ step, and of exactly $-1$ step, keeping only the most probable way for each. (b) Compare their ratio with the fluctuation theorem. (c) Estimate the probability of any net backward motion in 0.1 s and in 1 s.

:::{admonition} **Solution**
:class: dropdown solution

(a) The numbers of forward and backward steps are independent Poisson variables with the means $k_+t = 5$ and $k_-t = 0.05$. The most probable way to end at $+1$ is one forward step and no backward step:

$$
P(+1) \approx 5\,e^{-5}\times e^{-0.05} = 0.0337\times0.951 = 0.0320
$$

The most probable way to end at $-1$ is no forward step and one backward step:

$$
P(-1) \approx e^{-5}\times0.05\,e^{-0.05} = 0.00674\times0.0476 = 3.2\times10^{-4}
$$

(b) The ratio is 100, which is $k_+/k_- = e^{\Delta\mu/k_BT}$ with $\Delta\mu = 4.6\,k_BT$, as the theorem requires for $n = 1$. The other ways of reaching $\pm1$, with one more step in each direction, are related by the same factor, so the ratio is exact.

(c) In 0.1 s a net backward motion is almost always the case $-1$ just computed. Adding the next two ways, one forward step with two backward steps ($4\times10^{-5}$) and two backward steps alone ($1\times10^{-5}$), gives $3.7\times10^{-4}$. In 1 s the mean numbers are 50 and 0.5. A net backward motion needs fewer forward steps than backward steps, and the probability of no forward step at all is $e^{-50} = 2\times10^{-22}$. Summing over all the ways gives $3\times10^{-20}$. The motor is seen to go backward in one short window out of a few thousand, and never over a second.
:::

#### Problem 5: An imperfect demon

A Szilard engine works with a measurement that reports the wrong half of the box with the probability $\epsilon$. The mutual information between the position of the molecule and the outcome is $I = \ln2 + \epsilon\ln\epsilon + (1 - \epsilon)\ln(1 - \epsilon)$. (a) Find the largest work that can be extracted in a cycle for $\epsilon = 0$, 0.1 and 0.5, in $k_BT$. (b) The demon stores each outcome in one bit of memory. Show that the cycle, with the memory reset, does not beat the second law for any $\epsilon$.

:::{admonition} **Solution**
:class: dropdown solution

(a) The bound with feedback, with $\Delta F = 0$ for a cycle, is $\langle W\rangle \ge -k_BT\,I$, so the work extracted is at most $k_BT\,I$:

| $\epsilon$ | $I$ | largest work extracted |
|---|---|---|
| 0 | $\ln2 = 0.693$ | $0.693\,k_BT$ |
| 0.1 | $0.693 - 0.230 - 0.095 = 0.368$ | $0.368\,k_BT$ |
| 0.5 | $0.693 - 0.347 - 0.347 = 0$ | 0 |

A measurement that is wrong one time in ten is worth about half of a perfect one. A measurement that is wrong half of the time is a coin toss and is worth nothing.

(b) The outcome is one of two values with equal probabilities, whatever $\epsilon$, so the memory holds one bit. Resetting it costs at least $k_BT\ln2$ of work, by Landauer's principle. The net work extracted in a cycle is at most

$$
k_BT\,I - k_BT\ln2 = k_BT\big[\epsilon\ln\epsilon + (1 - \epsilon)\ln(1 - \epsilon)\big] \le 0
$$

The bracket is minus the entropy of the errors. With a perfect measurement the cycle breaks even, and with any error it loses. The demon cannot run an engine from one heat bath.
:::

#### Problem 6: Project, verify a simulation of a dragged trap

Write a simulation of an overdamped bead in a harmonic trap dragged over $L = 4\sigma$ at a constant speed, with the Euler-Maruyama step of Lecture 6.1, that returns the work of each of $10^4$ trajectories. Test it at the switching times $\tau/\tau_r = 0.5$, 2, 8 and 32. (a) Compare the mean work with the exact formula of this page. (b) Check that the variance equals $2k_BT\langle W\rangle$ and that the histogram matches the Gaussian. (c) Check that the Jarzynski estimate of $\Delta F$ is zero within its error, with the error estimated from ten blocks of trajectories. (d) Reduce the number of time steps in a trajectory until one of the tests fails. Which fails first? Explain why the exact harmonic update of this page does not have this problem.

#### Problem 7: Crooks for an anharmonic trap

Simulate a bead in the potential $U(x, \lambda) = \lambda x^4$, with $\lambda$ switched linearly from 1 to 16 in a time $\tau$, and the reverse process from 16 to 1. Use a Metropolis move for the heat step. (a) Show from the partition function that $\Delta F = k_BT\ln2$. (b) Check that the forward and reverse work histograms cross at this value, and that the logarithm of their ratio is a straight line with the slope $\beta$. (c) Estimate $\Delta F$ in three ways, from the forward Jarzynski average, from the reverse one and from the crossing, with 500 trajectories each. Repeat ten times. Which estimate scatters least? (d) Explain why a Metropolis move is a safer choice for the heat step than an Euler-Maruyama step.

#### Problem 8: The work histogram, live

Use the widget of this page. (a) Drag the trap at the speed 1 and collect 2000 trajectories. Record the mean work, the fraction of trajectories below $\Delta F$ and the Jarzynski estimate, and compare the first two with the formulas of this page for $L = 3\sigma$ and $\tau = 3\,\tau_r$. (b) Repeat at the speeds 0.1 and 10. At which speed does the Jarzynski estimate fail to reach $\Delta F$, and what is the dissipated work there? (c) Switch to tightening the trap. Describe how the shape of the histogram changes with the speed, and explain why no trajectory has negative work. (d) At the highest speed, lower the temperature to its smallest value. Explain what the temperature changes in units of $k_BT$, and why the estimate now drops in jumps.
