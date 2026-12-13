---
kernelspec:
  name: python3
  display_name: Python 3
---

# Ising models and Metropolis algorithm

[Slides for this lecture](https://dpotoyan.github.io/Statmech4ChemBio/slides/4_ising/02_MCMC.html)

:::{admonition} **What you will learn**

- **Ising Model** as a minimal lattice model for studying phase transitions, defined by spin–spin coupling $J$ and external field $h$.
- **Thermodynamic observables** from simulations: magnetization, energy, heat capacity $C_V$, and susceptibility $\chi$.
- **Why plain MC fails** for many-body systems — most microstates contribute negligibly to the Boltzmann distribution.
- **Master equation and detailed balance** — the theoretical foundation ensuring MCMC converges to the correct equilibrium distribution.
- **Metropolis algorithm** — a practical MCMC scheme: propose a spin flip, accept/reject based on the Boltzmann factor $e^{-\beta \Delta E}$.
- **Autocorrelation functions** — diagnosing how many MC steps are needed for independent samples.

:::

## Ising model

:::{important} **Ising Model**

$$H([s]) = - \sum_{\langle ij \rangle} J s_i s_j - h \sum_i s_i$$

$$Z = \sum_{[s]} e^{-H([s])/k_B T}$$

- Each spin variable takes values $s_i = \pm 1$
- $[s] = [s_1, s_2, \dots]$ denotes a microstate defined by the configuration of all spins
- Parameters of the Ising model: $h$ is the external magnetic field, and $J$ is the spin–spin coupling strength
- The summation $\langle ij \rangle$ is over **nearest-neighbor** spin pairs

:::

### Microstates of Ising model

One randomly drawn microstate of an $8 \times 8$ lattice, out of $2^{64}$:

```{code-cell} python
:tags: [hide-input]
import numpy as np
import matplotlib.pyplot as plt

np.random.seed(1)
spins = np.random.choice([-1, 1], size=(8, 8))   # every call samples a new microstate
print(spins)
```

## Sampling microstates of Ising Model

- The **Monte Carlo** approach to computing observables is simple: all we have to do is sample microstates from the Boltzmann distribution.

$$P(E_i)= \frac{e^{-\beta E_i}}{\sum_i e^{-\beta E_i}}$$

$$\langle A\rangle = \sum_i A_iP(E_i) \approx\frac{1}{N}\sum_{i=1}^N \underbrace{A_i}_{{\rm chosen}\ {\rm acc.}\ {\rm to}\ P(E_i)}$$

- **Problems with regular MC**
    - There is an astronomical number of states: $2^{L^2}$ for an $L \times L$ lattice, already $\sim 10^{19}$ for $L = 8$.
    - Most of these microstates make an exponentially small contribution to the probability distribution $P(E_i)$.
    - Brute force MC will not be efficient for sampling the important portions of $P(E_i)$.

## Extracting thermodynamics from Ising models

### Magnetization

- Magnetization $M$, or magnetization per spin $m$, measures the net alignment of spins.

$$M([s]) = \sum_i s_i$$

$$m([s]) = \frac{M}{N}$$

### Free Energy

- We can calculate the probability of a macrostate defined to include all spin configurations with a fixed value of magnetization $M$.

$$P(M) = \frac{Z(M)}{Z} = \frac{\sum_{[s]} e^{-\beta H([s])} \, \delta(M - M([s]))}{Z}$$

- From this, we can compute the **free energy** as a function of magnetization $M$

$$F(M) = -\beta^{-1} \log Z(M) + const$$

- This magnetization-dependent free energy tells us about the relative stability and likelihood of different magnetization states in the system.
- If there are multiple coexisting phases we expect to see multiple minima!

### Response functions

To quantify **fluctuations** in energy and magnetization, we compute the following **response functions**:

- **Heat capacity**, $C_V$, measures energy fluctuations:

$$C_V(T) = \left( \frac{\partial \langle E \rangle}{\partial T} \right)_V = \frac{1}{k_B T^2} \left( \langle E^2 \rangle - \langle E \rangle^2 \right)$$

- **Magnetic susceptibility**, $\chi_T$, measures magnetization fluctuations in response to an external field $B$:

$$\chi_T = \left( \frac{\partial \langle M \rangle}{\partial B} \right)_T = \frac{1}{k_B T} \left( \langle M^2 \rangle - \langle M \rangle^2 \right)$$

- These response functions become particularly important near critical points, where fluctuations are enhanced, and $C_V$ and $\chi_T$ may diverge in the thermodynamic limit.

## Enforcing periodic boundary conditions

- In the **Ising model with periodic boundary conditions**, the **modulo operation** is used to wrap around the edges of the lattice, so that spins on one edge interact with those on the opposite edge.
- This effectively turns a 2D grid into a torus (doughnut shape), avoiding edge effects and mimicking an infinite system.
- Consider a 2D lattice of size $L \times L$. For a site at position $(i, j)$, its **right neighbor** is at $(i, j+1)$. But if $j = L - 1$, then $j+1$ exceeds the lattice. To **wrap around**, we use:

$$
j_{\text{right}} = (j + 1) \mod L
$$

- This brings the index back to $0$ when it exceeds $L - 1$.

```{code-cell} python
:tags: [hide-input]
L = 10  # Lattice size
spins = np.random.choice([-1, 1], size=(L, L))

i, j = 3, 9  # Current spin, on the right edge

# Neighbors with periodic boundary conditions
right = spins[i][(j + 1) % L]
left  = spins[i][(j - 1) % L]
up    = spins[(i - 1) % L][j]
down  = spins[(i + 1) % L][j]
```

```{code-cell} python
:tags: [hide-input]
# fig: mcmc_pbc
color_map = np.full((L, L), 0.5)   # gray background
color_map[i, j] = 1.0              # tagged spin
for (a, b) in [(i, (j + 1) % L), (i, (j - 1) % L), ((i - 1) % L, j), ((i + 1) % L, j)]:
    color_map[a, b] = 0.2          # its four neighbors

fig, ax = plt.subplots(figsize=(5, 5))
ax.imshow(color_map, cmap="coolwarm", origin="upper", vmin=0, vmax=1)
for x in range(L):
    for y in range(L):
        ax.text(y, x, f"{spins[x, y]}", ha='center', va='center', color='black', fontsize=10)
ax.set_xticks([]); ax.set_yticks([])
ax.set_title(f"Tagged spin at ({i}, {j}) and its neighbors: the right one wraps around", fontsize=11)
plt.tight_layout()
plt.show()
```

Flipping one spin changes only its four bonds, so the energy change is a **local** calculation:

$$
\Delta E = 2\, s_{ij} \Big( J \sum_{\text{nn}} s_{\text{nn}} + B \Big),
$$

where the sum runs over the four neighbors of the flipped spin.

```{code-cell} python
:tags: [hide-input]
def get_dE(spins, i, j, J=1, B=0):
    '''Change in energy of a 2D spin lattice after flipping the spin at (i, j)'''
    N = len(spins)
    z = spins[(i+1)%N, j] + spins[(i-1)%N, j] + \
        spins[i, (j+1)%N] + spins[i, (j-1)%N]
    dE = 2*spins[i, j]*(J*z + B)
    return dE
```

## Generating chains! Master Equation and Detailed Balance

**Independent (plain MC) vs. Markov chain sampling**

- In plain MC, each sample $X_i$ is drawn independently — uncorrelated samples converge fast by the CLT, but most samples miss the important regions of configuration space.
- In MCMC, each sample $X_{i+1}$ is generated from $X_i$ via a **transition probability** $T_{X'X} = P(X'|X)$. This introduces correlations (slower convergence per sample), but the chain naturally gravitates toward high-probability regions — a huge net win for many-body systems.

$$P(X_N, \dots, X_1) = P_1(X_1) \prod_{i=1}^{N-1} T(X_{i+1} | X_i)$$

- The probability of being at $X$ at $t+\Delta t$ given a prior state at $(X',t)$ can be written in terms of $T_{XX'}$ as:

$$P(X, t+\Delta t) = \sum_{X'}  T_{XX'} P(X', t)$$

- Subtracting $P(X,t)$ from both sides we obtain the equation of motion of the Markov chain.

$$P(X, t+\Delta t) -P(X,t)= \sum_{X'}  T_{XX'} P(X', t) - P(X, t)\sum_{X'} T_{X'X}$$

- Defining **transition rates** as the limit $w_{X'X} = \lim_{\Delta t \rightarrow 0}\frac{T_{X'X} (\Delta t)}{\Delta t}$ we arrive at the master equation:

:::{important} **Master equation: a continuity equation in probability space**

$$\frac{\partial P(X,t)}{\partial t} = \sum_{X'}  w_{X X'} P(X', t) - \sum_{X'} w_{X' X} P(X, t)$$

:::

From the master equation we see that to reach equilibrium the probability must stop depending on time. There are two possibilities:

$$\frac{\partial P(X,t)}{\partial t}  = \sum_{X'} P(X', t) w_{XX'} - \sum_{X'} P(X, t) w_{X' X}=0$$

- The sum is zero because the influx and outflux of probability currents cancel. This is a steady state, not true equilibrium, for there are macroscopic fluxes in the system.
- Every single pair of terms is identically zero. This is the detailed balance condition, which is equivalent to thermodynamic equilibrium.

:::{important} **Detailed Balance $\equiv$ Condition for equilibrium**

$$w_{ij}\cdot p_j =  w_{ji} \cdot p_i$$

:::

**Master equation for a two state dynamics**

$$\frac{dP(x_1,t)}{dt} = w_{12} p_2 - w_{21} p_1$$

$$\frac{dP(x_2,t)}{dt} = w_{21} p_1  -  w_{12} p_2$$

- Equilibrium is established when the probability ratio matches the ratio of transition rates, $\frac{p_1}{p_2} = \frac{w_{12}}{w_{21}}$
- In the $NVT$ ensemble we have an explicit requirement for the transition rates: $\frac{p_1}{p_2} = e^{-\beta (E_1-E_2)} = \frac{w_{12}}{w_{21}}$

## How to pick the moves for Markov chain?

- Now it is time to consider practical aspects of conducting MCMC. How to pick states and transitions?

$$[transition] =  [accept/reject] \cdot [move]$$

$$T(X' \leftarrow X) = \alpha_{X' X}\cdot A_{X' X} $$

- We have great freedom in picking states and moves as long as we satisfy detailed balance, that is, as long as the ratio of transition probabilities matches the ratio of Boltzmann factors!

**The simplest choice of proposal.** Pick one spin at random and flip it:

$$
\alpha_{X' \leftarrow X} \;=\; \frac{1}{L^2}, \qquad \alpha_{X \leftarrow X'} \;=\; \frac{1}{L^2}
$$

The proposal is **symmetric**, so it drops out of detailed balance and we only need to choose the acceptance probability $A_{X' \leftarrow X}$ so that

$$
\frac{A_{X' \leftarrow X}}{A_{X \leftarrow X'}} \;=\; \frac{p(X')}{p(X)} \;=\; e^{-\beta \Delta E}, \qquad \Delta E \;=\; E(X') - E(X).
$$

Metropolis' 1953 choice is the simplest thing that works:

$$
\boxed{\;P_{\text{accept}}(X \to X') \;=\; \min\!\left(1,\; e^{-\beta\,\Delta E}\right)\;}
$$

Read in words: **if the move lowers the energy, always accept it; if it raises the energy, accept with probability $e^{-\beta \Delta E}$**. At high $T$ (small $\beta$) almost every uphill move is accepted and the chain wanders freely; at low $T$ (large $\beta$) uphill moves are suppressed and the chain settles into minima. That one line is the entire algorithm.

:::{admonition} **Why $\min(1, \cdot)$ satisfies detailed balance**
:class: note dropdown

Take any pair $X, X'$ and assume without loss of generality $p(X') \leq p(X)$, i.e. $\Delta E \geq 0$. Then

- forward move $X \to X'$: accepted with $e^{-\beta \Delta E} < 1$,
- reverse move $X' \to X$: energy decreases, accepted with probability $1$.

Detailed balance then reads

$$
p(X)\cdot e^{-\beta \Delta E} \;=\; p(X')\cdot 1,
$$

which is exactly the Boltzmann ratio $p(X')/p(X) = e^{-\beta \Delta E}$. Done — the stationary distribution is the Boltzmann distribution regardless of how you propose moves (as long as proposals are symmetric and the chain is ergodic).

:::

:::{tip} **Metropolis algorithm — the full recipe**

$$
P_{\text{accept}}(X \to X') \;=\; \min\!\left(1,\; e^{-\beta\,\Delta E}\right)
$$

**1. Initialize.** Pick any starting configuration $[s_0]$ (random spins or all aligned — doesn't matter for the final distribution, only for the burn-in time).

**2. Propose.** Pick a spin at random and flip it tentatively. Compute $\Delta E = E_{\text{new}} - E_{\text{old}}$. For the 2D Ising model this is a local calculation touching only the flipped spin and its four neighbors — no need to recompute the total energy.

**3. Accept or reject.** Draw $r \sim \mathrm{Uniform}[0, 1]$.

- If $\Delta E \leq 0$: **always accept** the flip.
- Else if $r < e^{-\beta \Delta E}$: **accept** the flip.
- Otherwise: **reject** — leave the spin as it was. (Rejecting is not a null step: the rejected state still counts as a sample in the chain.)

**4. Loop.** Go back to step 2. After enough steps, ensemble averages of any observable $\mathcal{O}$ are recovered as time averages along the chain:

$$
\langle \mathcal{O} \rangle \;\approx\; \frac{1}{M} \sum_{t = t_\text{burn}}^{t_\text{burn} + M} \mathcal{O}(X_t).
$$

:::

## Metropolis in Action: the Müller-Brown Surface

- Before applying Metropolis to the Ising model, let's build intuition on a continuous 2D energy landscape.
- The **Müller-Brown potential** is a classic test surface in computational chemistry with three minima and two saddle points:

$$
V(x,y) = \sum_{k=1}^{4} A_k \exp\!\Big[a_k(x - x_k^0)^2 + b_k(x - x_k^0)(y - y_k^0) + c_k(y - y_k^0)^2\Big]
$$

- It mimics a molecular free energy landscape with multiple metastable states separated by barriers.
- By running Metropolis at different temperatures, we can see how thermal fluctuations help the system **cross barriers** and explore all minima.

The sampler is the recipe above, step for step: propose a random displacement, compute $\Delta V$, accept or reject.

```{code-cell} python
:tags: [hide-input]
# Müller-Brown potential
A  = np.array([-200, -100, -170,  15])
a  = np.array([  -1,   -1, -6.5, 0.7])
b  = np.array([   0,    0,   11, 0.6])
c  = np.array([ -10,  -10, -6.5, 0.7])
x0 = np.array([   1,    0, -0.5, -1 ])
y0 = np.array([   0,  0.5,  1.5,  1 ])

def muller_brown(x, y):
    """Müller-Brown potential energy surface."""
    V = 0.0
    for k in range(4):
        V += A[k] * np.exp(a[k]*(x - x0[k])**2
                         + b[k]*(x - x0[k])*(y - y0[k])
                         + c[k]*(y - y0[k])**2)
    return V

def metropolis_2d(V, N=200000, beta=0.02, delta=0.15, start=(-0.5, 1.5)):
    """Metropolis sampling on a 2D potential V(x,y)."""
    samples = np.zeros((N, 2))
    samples[0] = start
    n_accept = 0

    for i in range(1, N):
        xy_old = samples[i - 1]
        xy_new = xy_old + np.random.uniform(-delta, delta, size=2)   # propose

        dV = V(xy_new[0], xy_new[1]) - V(xy_old[0], xy_old[1])

        if dV < 0 or np.random.rand() < np.exp(-beta * dV):          # accept
            samples[i] = xy_new
            n_accept += 1
        else:                                                        # reject: the old state counts again
            samples[i] = xy_old

    return samples, n_accept / N
```

```{code-cell} python
:tags: [hide-input]
# fig: mcmc_mb_surface
from matplotlib.patheffects import withStroke

# Energy surface on a grid
xg = np.linspace(-1.7, 1.2, 300)
yg = np.linspace(-0.5, 2.2, 300)
X, Y = np.meshgrid(xg, yg)
Z = muller_brown(X, Y)
Z_clip = np.clip(Z, -200, 100)  # clamp for visualization

fig, ax = plt.subplots(figsize=(7, 5.2))
cont = ax.contourf(X, Y, Z_clip, levels=40, cmap='RdYlBu_r')
ax.contour(X, Y, Z_clip, levels=15, colors='k', linewidths=0.4, alpha=0.5)
plt.colorbar(cont, ax=ax, label='$V(x,y)$')

# Mark the three minima
minima = [(-0.558, 1.442), (0.623, 0.028), (-0.050, 0.467)]
labels = ['A (global)', 'B', 'C']
for (mx, my), lbl in zip(minima, labels):
    ax.plot(mx, my, 'w*', markersize=14, markeredgecolor='k', markeredgewidth=0.8)
    ax.annotate(lbl, (mx, my), textcoords="offset points", xytext=(8, 8),
                fontsize=12, fontweight='bold', color='white',
                path_effects=[withStroke(linewidth=2, foreground='black')])

ax.set_xlabel('$x$', fontsize=14)
ax.set_ylabel('$y$', fontsize=14)
ax.set_title('Müller-Brown Potential Energy Surface', fontsize=14)
plt.tight_layout()
plt.show()
```

### Temperature controls barrier crossing

- At **low temperature** (high $\beta$), the chain gets trapped in one basin — it rarely has enough "thermal energy" to cross the barrier.
- At **high temperature** (low $\beta$), the chain moves freely across all basins, sampling the full landscape.
- This is the same physics that governs protein folding, chemical reactions, and phase transitions!

```{code-cell} python
:tags: [hide-input]
# fig: mcmc_mb_temperatures
betas  = [0.1,  0.02,  0.005]
labels_T = ['Low $T$\n($\\beta=0.1$)', 'Medium $T$\n($\\beta=0.02$)', 'High $T$\n($\\beta=0.005$)']

fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))

for ax, beta, lab in zip(axes, betas, labels_T):
    samples, acc = metropolis_2d(muller_brown, N=300000, beta=beta, delta=0.15)
    burn = 10000
    s = samples[burn:]

    ax.contourf(X, Y, Z_clip, levels=30, cmap='RdYlBu_r', alpha=0.6)
    ax.contour(X, Y, Z_clip, levels=12, colors='k', linewidths=0.3, alpha=0.4)
    ax.plot(s[::20, 0], s[::20, 1], '-', color='black', lw=0.15, alpha=0.4)      # trajectory, thinned
    ax.hexbin(s[:, 0], s[:, 1], gridsize=50, cmap='hot_r', alpha=0.55, mincnt=1)  # sampled density
    for (mx, my) in minima:
        ax.plot(mx, my, 'w*', markersize=12, markeredgecolor='k', markeredgewidth=0.7)

    ax.set_xlim(-1.7, 1.2)
    ax.set_ylim(-0.5, 2.2)
    ax.set_xlabel('$x$', fontsize=13)
    ax.set_ylabel('$y$', fontsize=13)
    ax.set_title(f'{lab}\nacc = {acc:.2f}', fontsize=13)

plt.suptitle('Metropolis Sampling on the Müller-Brown Surface', fontsize=15, y=1.03)
plt.tight_layout()
plt.show()
```

```{code-cell} python
:tags: [hide-input]
# Trace plots: watching the chain explore
samples, acc = metropolis_2d(muller_brown, N=200000, beta=0.02, delta=0.15)
E_trace = muller_brown(samples[:, 0], samples[:, 1])   # energy along the trajectory

fig, axes = plt.subplots(3, 1, figsize=(11, 6), sharex=True)

axes[0].plot(samples[:, 0], lw=0.3, color='steelblue')
axes[0].set_ylabel('$x$', fontsize=13)
axes[0].set_title(f'Metropolis on Müller-Brown ($\\beta=0.02$, acc={acc:.2f})', fontsize=14)

axes[1].plot(samples[:, 1], lw=0.3, color='darkorange')
axes[1].set_ylabel('$y$', fontsize=13)

axes[2].plot(E_trace, lw=0.3, color='crimson')
axes[2].set_ylabel('$V(x,y)$', fontsize=13)
axes[2].set_xlabel('MC step', fontsize=13)

for ax in axes:
    ax.grid(True, linestyle=':', alpha=0.5)

plt.tight_layout()
plt.show()
```

### From samples to a free energy profile

The Müller-Brown surface is a **potential** $V(x,y)$. What the experimentalist usually cares about is the **free energy** along some reaction coordinate $q$ — the potential of mean force with the other degrees of freedom integrated out:

$$
F(q) = -k_B T \ln p(q), \qquad p(q) = \int dx\,dy\; e^{-\beta V(x,y)}\,\delta\!\big(q - q(x,y)\big)
$$

Since our Metropolis chain samples $(x_i,y_i) \sim p(x,y) \propto e^{-\beta V}$, the projected density $p(q)$ is just a **histogram** of $q(x_i,y_i)$. Taking $q = x$ gives a 1D profile we can read by eye.

Two ideas worth pausing on:

- **$V$ and $F$ are not the same thing.** Well *depths* in $F(x)$ differ from well depths in $V$ because entropy reshapes them — a wide shallow basin can dominate a narrow deep one. $F = U - TS$ made concrete.
- **This is exactly umbrella sampling / WHAM / metadynamics — in its honest form.** Everything fancier exists to *force* the histogram to converge when direct MCMC can't cross barriers fast enough.

At medium temperature the chain crosses all three wells, so the histogram converges and $F(x) = -k_B T \ln p(x)$ can be read off directly:

```{code-cell} python
:tags: [hide-input]
beta = 0.05
samples, acc = metropolis_2d(muller_brown, N=500_000, beta=beta, delta=0.15)
burn = 20_000
x = samples[burn:, 0]

# Histogram -> density -> -kT ln p
hist, edges = np.histogram(x, bins=120, range=(-1.7, 1.2), density=True)
centers = 0.5 * (edges[1:] + edges[:-1])
F = -np.log(hist + 1e-12) / beta
F -= F.min()   # zero at the global minimum

print(f'bins visited: {(hist > 0).sum()} / {len(hist)}')
```

```{code-cell} python
:tags: [hide-input]
# For comparison, a 'bare potential' curve along y=0 (naive 1D slice)
V_slice = muller_brown(centers, np.zeros_like(centers))
V_slice -= V_slice.min()

fig, ax = plt.subplots(figsize=(8, 4.2))
ax.plot(centers, F,       lw=2.0, color='crimson',   label=r'$F(x) = -k_BT\ln p(x)$  (from MCMC)')
ax.plot(centers, V_slice, lw=1.2, color='steelblue', ls='--', label=r'$V(x, y{=}0)$  (1D slice, for reference)')
ax.set_xlabel('$x$'); ax.set_ylabel('energy')
ax.set_title(fr'Free energy profile at $\beta = {beta}$  (acc = {acc:.2f})')
ax.legend(frameon=False); ax.grid(alpha=0.3)
plt.tight_layout(); plt.show()
```

#### When $F(q)$ is a lie

- Lower the temperature and the chain gets **stuck** in whichever basin it started in. The histogram is missing entire regions, and $-k_BT\ln p$ in the empty bins diverges. The curve you plot is not the free energy — it's the free energy *of one metastable basin*, masquerading as the whole thing.
- This is the **rare-event problem** in its cleanest form. The reason umbrella sampling, metadynamics, and replica exchange exist is that this failure mode is the default in real molecular simulations, not the exception.

```{code-cell} python
:tags: [hide-input]
# fig: mcmc_mb_trapped
# Low T: the chain is trapped. Plot the trajectory next to F(x) so the failure mode is impossible to miss.
beta_low = 0.2
samples_low, acc_low = metropolis_2d(muller_brown, N=500_000, beta=beta_low, delta=0.15)
x_low = samples_low[burn:, 0]

hist_low, edges_low = np.histogram(x_low, bins=120, range=(-1.7, 1.2), density=True)
centers_low = 0.5 * (edges_low[1:] + edges_low[:-1])
F_low = -np.log(hist_low + 1e-12) / beta_low
F_low -= F_low.min()

fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))

# Left: trajectory x(t), visibly stuck in one basin
axes[0].plot(samples_low[:, 0], lw=0.3, color='crimson')
axes[0].set_xlabel('MC step'); axes[0].set_ylabel('$x$')
axes[0].set_title(fr'Trapped chain at $\beta = {beta_low}$  (acc = {acc_low:.2f})')
axes[0].set_ylim(-1.7, 1.2); axes[0].grid(alpha=0.3)

# Right: the 'free energy' it produces vs. the reference from the mixing chain
axes[1].plot(centers,     F,     lw=2.0, color='steelblue', label=fr'$F(x)$, $\beta={beta}$ (converged)')
axes[1].plot(centers_low, F_low, lw=2.0, color='crimson',   label=fr'$F(x)$, $\beta={beta_low}$ (trapped)')
axes[1].set_xlabel('$x$'); axes[1].set_ylabel(r'$-k_BT\ln p(x)$')
axes[1].set_title('Same algorithm, two temperatures — one of these is a lie')
axes[1].legend(frameon=False); axes[1].grid(alpha=0.3)

plt.tight_layout(); plt.show()

print(f'bins visited at beta={beta_low}: {(hist_low > 0).sum()} / {len(hist_low)}')
```

## Metropolis sampling of the 2D Ising model

Three properties of the chain matter more than any detail of how it is programmed:

- **Every step is local.** One step is the Metropolis recipe again: pick a spin, sum its four neighbors, compute $\Delta E$, accept or reject. The total energy and magnetization are updated by $\Delta E$ and $\Delta M = -2 s_i$ and never recomputed, so the cost of a step does not depend on the lattice size.
- **Time is counted in sweeps.** One sweep is $L^2$ attempted flips, one per spin on average. Relaxation and correlation times are quoted in sweeps so that lattices of different size can be compared.
- **The chain has a transient.** The first part of the chain remembers the initial configuration and is discarded (the *burn-in*) before any average is taken. A run can also be started from the last configuration of a previous run, which is how the temperature and field sweeps below stay close to equilibrium.


```{code-cell} python
:tags: [hide-input]
from numba import njit

@njit
def run_ising2d(spins, T, J, B, n_steps, out_freq):
    """
    2D Ising Metropolis MCMC.

    Parameters
    ----------
    spins    : (N, N) int array — initial spin configuration (modified in-place)
    T, J, B  : Temperature, coupling, field
    n_steps  : Number of single-spin-flip attempts
    out_freq : Record observables every out_freq steps

    Returns
    -------
    spins : final configuration (same array, modified in-place)
    S_out : snapshots of spin configs at each output step
    E_out : per-spin energy trace
    M_out : per-spin magnetization trace
    """
    N = spins.shape[0]
    E_t = _total_energy(spins, J, B)
    M_t = float(np.sum(spins))

    n_out = n_steps // out_freq
    S_out = np.empty((n_out, N, N), dtype=np.int8)
    E_out = np.empty(n_out)
    M_out = np.empty(n_out)
    k = 0

    for step in range(n_steps):
        i = np.random.randint(N)                             # propose: one random spin
        j = np.random.randint(N)

        S = spins[i, j]
        nn = (spins[(i+1)%N, j] + spins[(i-1)%N, j]
            + spins[i, (j+1)%N] + spins[i, (j-1)%N])
        dE = 2.0 * S * (J * nn + B)

        if dE <= 0 or np.random.rand() < np.exp(-dE / T):    # accept
            spins[i, j] = -S
            E_t += dE
            M_t += -2.0 * S

        if step % out_freq == 0:
            S_out[k] = spins
            E_out[k] = E_t / N**2
            M_out[k] = M_t / N**2
            k += 1

    return spins, S_out, E_out, M_out
```

```{code-cell} python
:tags: [hide-input]
# Helpers: total energy, initial lattices, thermodynamic averages
@njit
def _total_energy(spins, J, B):
    """Total energy of a 2D Ising configuration (no double-counting)."""
    N = spins.shape[0]
    E = 0.0
    for i in range(N):
        for j in range(N):
            S = spins[i, j]
            # Only count right and down neighbors to avoid double-counting
            E -= J * S * (spins[(i+1)%N, j] + spins[i, (j+1)%N])
            E -= B * S
    return E


def init_spins(N, state='random'):
    """Initialize an N x N spin lattice.
    state: 'random', 'up' (+1), or 'down' (-1).
    """
    if state == 'random':
        return np.random.choice(np.array([-1, 1]), size=(N, N)).astype(np.int64)
    elif state == 'up':
        return np.ones((N, N), dtype=np.int64)
    elif state == 'down':
        return -np.ones((N, N), dtype=np.int64)


def compute_thermo(E, M, T, n_spins, burnin=0.1):
    """Thermodynamic averages per spin from the per-spin E and M traces.

    Discards the first `burnin` fraction of data.
    Returns dict with <E>, <M>, <|M|>, Cv, chi.
    """
    idx = int(len(E) * burnin)
    E, M = E[idx:], M[idx:]
    return {
        'E': np.mean(E),
        'M': np.mean(M),
        'absM': np.mean(np.abs(M)),
        'Cv': n_spins * np.var(E) / T**2,
        'chi': n_spins * np.var(np.abs(M)) / T,
    }
```

```{code-cell} python
:tags: [hide-input]
# Simulation parameters
N = 40
T, J, B = 2.0, 1, 0
n_steps = 1000_000
out_freq = 10

# Initialize and run
spins = init_spins(N, state='random')
spins, S, E, M = run_ising2d(spins, T, J, B, n_steps, out_freq)

print(f'Snapshots: {S.shape},  E trace: {E.shape},  M trace: {M.shape}')
```

```{code-cell} python
:tags: [hide-input]
# fig: mcmc_ising_run
# Four snapshots along the run, above the energy and magnetization traces
frames = [0, len(S) // 50, len(S) // 8, len(S) - 1]
fig = plt.figure(figsize=(11, 5.2))
gs = fig.add_gridspec(2, 4, height_ratios=[1.25, 1], hspace=0.35, wspace=0.45)
for k, f in enumerate(frames):
    ax = fig.add_subplot(gs[0, k])
    ax.pcolormesh(S[f], cmap='coolwarm', vmin=-1, vmax=1)
    ax.set(aspect='equal', xticks=[], yticks=[], title=f'step {f * out_freq:,}')
axE, axM = fig.add_subplot(gs[1, :2]), fig.add_subplot(gs[1, 2:])
t = np.arange(len(E)) * out_freq
axE.plot(t, E, lw=0.5, color='darkorange'); axE.set(xlabel='MC step', ylabel='$E/N^2$')
axM.plot(t, M, lw=0.5, color='steelblue');  axM.set(xlabel='MC step', ylabel='$M/N^2$', ylim=(-1.05, 1.05))
for f in frames:
    axE.axvline(f * out_freq, color='red', lw=0.8, ls='--'); axM.axvline(f * out_freq, color='red', lw=0.8, ls='--')
plt.show()
```

### Run it live

The same Markov chain, running in your browser. Slide the temperature through $T_c \approx 2.27$ and watch the domains; start from *all up* at high $T$ to see the order melt; switch on a field and reverse it slowly.

```{anywidget} ../widgets/ising_metropolis.mjs
{"L": 64, "T": 2.0}
```

## Carry out explorative simulations

- How do we know if the simulation has done enough sampling? How do we assess convergence and errors?
- Test the dependence of observables on system size.
- Test the dependence of observables on initial conditions.
- Vary intensive parameters, e.g., temperature and field strength. Investigate changes in observables such as magnetization, energy, susceptibility, heat capacity.
- Think about alternative ways of accelerating and enhancing the sampling.

### Parameter sweeps

Sweep the temperature from hot to cold, carrying the final configuration of each run into the next one (annealing), so that every run starts close to equilibrium:

```{code-cell} python
:tags: [hide-input]
Ts = np.linspace(4, 1, 40)          # hot to cold
N = 40
results = {key: [] for key in ['E', 'absM', 'Cv', 'chi']}

spins = init_spins(N)
for T in Ts:
    spins, _, E, M = run_ising2d(spins, T, J=1, B=0, n_steps=1_000_000, out_freq=10)
    th = compute_thermo(E, M, T, n_spins=N**2)
    for key in results:
        results[key].append(th[key])
```

```{code-cell} python
:tags: [hide-input]
# fig: mcmc_ising_sweep
fig, ax = plt.subplots(ncols=2, nrows=2, figsize=(8.5, 6))

labels = {'E': '$\\langle E \\rangle / N^2$', 'absM': '$\\langle |M| \\rangle / N^2$',
          'Cv': '$C_V / N^2$', 'chi': '$\\chi / N^2$'}
Tc = 2 / np.log(1 + np.sqrt(2))

for axi, key in zip(ax.flat, ['E', 'absM', 'Cv', 'chi']):
    axi.scatter(Ts, results[key], s=15)
    axi.axvline(Tc, color='gray', lw=0.8, ls='--')
    axi.set(xlabel='$T$', ylabel=labels[key])
    axi.grid(True, ls=':', alpha=0.5)

# Onsager's exact spontaneous magnetization of the infinite lattice
T_ex = np.linspace(1, Tc, 200)
m_ex = np.clip(1 - np.sinh(2 / T_ex)**-4, 0, None)**(1 / 8)
ax[0, 1].plot(T_ex, m_ex, color='crimson', lw=1.5, label='Onsager (exact)')
ax[0, 1].legend(frameon=False)

fig.tight_layout()
```

## Autocorrelation functions

- For any observable $A(t)$ along a Markov chain, the (unnormalized) autocorrelation is the lag-$n$ covariance:

$$
C_A(n) = \big\langle \big(A(t) - \langle A \rangle\big)\big(A(t+n) - \langle A \rangle\big) \big\rangle
$$

- Dividing by the variance gives the **normalized** autocorrelation function, with $\rho_A(0) = 1$:

$$
\rho_A(n) = \frac{C_A(n)}{C_A(0)}
= \frac{\big\langle (A(t) - \langle A \rangle)(A(t+n) - \langle A \rangle) \big\rangle}
{\big\langle (A(t) - \langle A \rangle)^2 \big\rangle}
$$

| Observable            | Type                  | Purpose                              |
|-----------------------|-----------------------|--------------------------------------|
| $M(t)$, $E(t)$        | Global observables    | System-wide relaxation               |
| $s_i s_{i+r}$         | Spatial correlation   | Correlation length / criticality     |
| $C(n)$                | General ACF           | Basis for estimating correlation time|

### Integrated and exponential autocorrelation time

- Once you have $\rho_A(n)$, two numbers summarize it:

- **Integrated autocorrelation time** — controls the statistical error of $\langle A\rangle$:

$$
\tau_{\text{int}} = \frac{1}{2} + \sum_{n=1}^{n_{\text{cut}}} \rho_A(n)
$$

The effective number of independent samples is $N_{\text{eff}} = N / (2\tau_{\text{int}})$, so the true standard error of the mean is $\sigma/\sqrt{N_{\text{eff}}}$ — not $\sigma/\sqrt{N}$. Ignoring $\tau$ makes error bars look artificially tight.

- **Exponential autocorrelation time** — governs the slowest mode and how long burn-in needs to be: $\rho_A(n) \sim \exp(-n/\tau_{\text{exp}})$ for large $n$.

- For a pure exponential, $\tau_{\text{int}} \approx \tau_{\text{exp}}$; in general they differ, and $\tau_{\text{int}}$ is the one that enters error bars.

#### Reading an ACF — a diagnostic checklist

Before trusting any average from a Markov chain, eyeball the ACF and ask:

1. **Does it decay toward zero?** If it plateaus, the chain is non-ergodic on your run length — throw the average away.
2. **How fast?** A short $\tau$ means cheap independent samples; a long $\tau$ means you're paying for correlated ones.
3. **Is $N \gg \tau$?** Rule of thumb: you want at least $\sim 100\,\tau$ samples after burn-in, otherwise error bars are meaningless.
4. **Does the tail look noisy?** The ACF estimator becomes unreliable at large lags; truncate the $\tau_{\text{int}}$ sum with a window proportional to $\tau$ itself (Sokal's automated windowing).

```{code-cell} python
:tags: [hide-input]
def autocorr(x):
    """Normalized autocorrelation function rho(n) of a 1D series.

    Uses the *biased* estimator (divide by N, not N-k): noisier tail but far
    more stable than the unbiased form — this is what Sokal and most MCMC
    textbooks recommend. Computed with an FFT, which is O(N log N).
    """
    x = np.asarray(x, dtype=float)
    x = x - x.mean()
    n = len(x)
    f = np.fft.rfft(x, 2 * n)                    # zero-padded, so the lags do not wrap around
    acf = np.fft.irfft(f * np.conj(f))[:n]
    return acf / acf[0]

def tau_int_sokal(acf, c=5.0):
    """Integrated autocorrelation time with Sokal's automated windowing.

    Truncates the sum at the first M such that M >= c * tau_int(M).
    Returns (tau_int, window_M).
    """
    tau = 0.5
    for M in range(1, len(acf)):
        tau += acf[M]
        if M >= c * tau:
            return tau, M
    return tau, len(acf) - 1
```

```{code-cell} python
:tags: [hide-input]
def tau_exp_fit(acf, n_fit=None):
    """Exponential autocorrelation time by linear fit of log|acf|.

    Fits only up to the first zero-crossing (or n_fit, whichever is smaller)
    to avoid the noisy tail. Returns tau_exp.
    """
    zc = np.argmax(acf <= 0) if np.any(acf <= 0) else len(acf)   # first zero-crossing
    end = zc if n_fit is None else min(zc, n_fit)
    end = max(end, 3)  # need at least a few points
    lags = np.arange(end)
    log_acf = np.log(acf[:end])
    slope, _ = np.polyfit(lags, log_acf, 1)
    return -1.0 / slope
```

Run two simulations, well above $T_c$ and near $T_c$, recording $M$ after every step so that the lag is measured in single-flip steps:

```{code-cell} python
:tags: [hide-input]
N = 40
n_steps = 200_000

spins_hi = init_spins(N)
_, _, E_hi, M_hi = run_ising2d(spins_hi, T=4.0,  J=1, B=0, n_steps=n_steps, out_freq=1)

spins_cr = init_spins(N)
_, _, E_cr, M_cr = run_ising2d(spins_cr, T=2.27, J=1, B=0, n_steps=n_steps, out_freq=1)

# Discard burn-in (first 10%)
burn = n_steps // 10
M_hi, M_cr = M_hi[burn:], M_cr[burn:]
print(f'T=4.00 : <|M|> = {np.abs(M_hi).mean():.3f}')
print(f'T=2.27 : <|M|> = {np.abs(M_cr).mean():.3f}  (near Tc)')
```

```{code-cell} python
:tags: [hide-input]
# fig: mcmc_acf
# Three ACFs side by side: white noise, Ising well above Tc, Ising near Tc.
max_lag = 2000
noise = np.random.randn(len(M_hi))

rho_noise = autocorr(noise)[:max_lag]
rho_hi    = autocorr(M_hi)[:max_lag]
rho_cr    = autocorr(M_cr)[:max_lag]

fig, ax = plt.subplots(figsize=(8, 4.2))
ax.plot(rho_noise, lw=1.2, label='white noise',         color='gray')
ax.plot(rho_hi,    lw=1.2, label='Ising, $T=4.0$',      color='steelblue')
ax.plot(rho_cr,    lw=1.2, label='Ising, $T=2.27$ (≈ $T_c$)', color='crimson')
ax.axhline(0, color='k', lw=0.5)
ax.set_xlabel('lag $n$ (single-flip steps)')
ax.set_ylabel(r'$\rho_M(n)$')
ax.set_title('Magnetization autocorrelation: the signature of critical slowing down')
ax.legend(frameon=False)
ax.grid(alpha=0.3)
plt.tight_layout()
plt.show()
```

For each chain, compute $\tau_{\text{int}}$ (Sokal) and $\tau_{\text{exp}}$ (log-linear fit), then compare naive and autocorrelation-corrected error bars on $\langle M\rangle$:

```{code-cell} python
:tags: [hide-input]
def report(label, M):
    acf = autocorr(M)
    tau_i, window = tau_int_sokal(acf, c=5.0)
    try:
        tau_e = tau_exp_fit(acf)
    except Exception:
        tau_e = float('nan')
    N = len(M)
    N_eff = N / (2 * tau_i)
    mean = M.mean()
    sigma = M.std(ddof=1)
    err_naive = sigma / np.sqrt(N)
    err_true  = sigma / np.sqrt(N_eff)
    print(f'--- {label} ---')
    print(f'  tau_int = {tau_i:7.1f}  (window M = {window})')
    print(f'  tau_exp = {tau_e:7.1f}')
    print(f'  N       = {N}')
    print(f'  N_eff   = {N_eff:7.1f}')
    print(f'  <M>     = {mean:+.4f}')
    print(f'  err (naive, ignoring tau) = {err_naive:.5f}')
    print(f'  err (true,  using tau)    = {err_true:.5f}')
    print(f'  inflation factor          = {err_true/err_naive:.1f}x')
    print()

report('Ising T = 4.0',              M_hi)
report('Ising T = 2.27 (near T_c)',  M_cr)
```

Back to Müller-Brown, for a warning. The chain trapped at low $T$ has the *shorter* autocorrelation time: inside its one basin it decorrelates quickly, and nothing in its ACF reveals that two basins were never visited. The medium-$T$ chain decays slowly because it hops between basins. A short $\tau$ certifies the sampling only of the region the chain has seen.

```{code-cell} python
:tags: [hide-input]
samples_trap, _ = metropolis_2d(muller_brown, N=200_000, beta=0.1,  delta=0.15)
samples_mix,  _ = metropolis_2d(muller_brown, N=200_000, beta=0.02, delta=0.15)

burn = 10_000
x_trap = samples_trap[burn:, 0]
x_mix  = samples_mix[burn:, 0]

max_lag = 5000
rho_trap = autocorr(x_trap)[:max_lag]
rho_mix  = autocorr(x_mix)[:max_lag]

fig, ax = plt.subplots(figsize=(8, 4.2))
ax.plot(rho_trap, color='crimson',   lw=1.2, label=r'low $T$ ($\beta=0.1$) — trapped')
ax.plot(rho_mix,  color='steelblue', lw=1.2, label=r'medium $T$ ($\beta=0.02$) — mixing')
ax.axhline(0, color='k', lw=0.5)
ax.set_xlabel('lag $n$')
ax.set_ylabel(r'$\rho_x(n)$')
ax.set_title('Müller-Brown: autocorrelation of $x$ along the chain')
ax.legend(frameon=False)
ax.grid(alpha=0.3)
plt.tight_layout()
plt.show()
```

## Takeaways

- A Markov chain whose moves obey **detailed balance** settles into the Boltzmann distribution, for any symmetric proposal, as long as the chain is ergodic.
- **Metropolis** is the simplest such chain: propose a local move and accept it with probability $\min(1, e^{-\beta \Delta E})$. For the Ising model $\Delta E$ involves only the four neighbors of the flipped spin.
- Averages along the chain give $\langle E\rangle$, $\langle M\rangle$, $C_V$ and $\chi$; a histogram of a coordinate gives the free energy $F(q) = -k_BT\ln p(q)$.
- Successive samples are **correlated**: honest error bars use $N_{\text{eff}} = N/2\tau_{\text{int}}$, and $\tau$ grows sharply near $T_c$.
- A chain that cannot cross its barriers reports one basin as if it were everything, and its short $\tau$ gives no warning.

## Problems

### Problem-1

Revisit the example MCMC simulation for determining the value of $\pi$. Vary the size of the displacement to determine the optimal size that generates the quickest convergence to the value of $\pi$.

### Problem-2

Carry out MC simulation of the 2D Ising spin model for various lattice sizes $N= 16, 32, 64$ at temperatures above and below critical, e.g. $T<T_c$ and $T>T_c$.

- How long does it take to equilibrate the system as a function of size and as a function of $T$?
- Plot some observables as a function of the number of sampled states to show that the system is carrying out some sort of random walk in the configurational space.
- How do profiles of energy vs $T$, magnetization vs $T$, heat capacity vs $T$, and susceptibility vs $T$ change as a function of the size of our lattice?
- Does $J>0$ vs $J<0$ change the nature of the phase transition?

### Problem-3

Compute correlation functions of the spin variable, that is, how correlated are spins as a function of distance $L$ on a lattice: $C(L)=\langle s_i s_{i+L}\rangle -\langle s_i\rangle \langle s_{i+L}\rangle$. Make sure to account for the periodic boundary conditions!

> Note that you can pick a special tagged spin and calculate the correlation function of the tagged spin ($s_{13}$ for instance) with any other as a function of lattice separation by averaging over the produced MC configurations. Or you can take advantage of the fact that there are no privileged spins and average over many spins as well as over MC configurations, e.g. $s_1, s_2, ...$. For example, you can pick a horizontal line of spins and run a summation for each fixed distance $r_{ab}$.

### Problem-4

Take a 20 by 20 lattice and equilibrate the system with a value of the external field $B$ equal to $+1$.
Now slowly change $B$ to $-1$ in discrete steps; during each of these steps, use the previously equilibrated configuration as the input for the system to undergo equilibration again.

Calculate average and variance quantities (e.g. $E$, $M$, $C$, etc.). Notice anything interesting :)
