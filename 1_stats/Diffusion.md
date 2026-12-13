---
kernelspec:
  name: python3
  display_name: Python 3
---

# Diffusion

[Slides for this lecture](https://dpotoyan.github.io/Statmech4ChemBio/slides/1_stats/Diffusion.html)

:::{admonition} **What you will learn**

- Microscopic model of diffusion and its link to the random walk
- Mean square displacement as a measure of diffusive motion
- Mesoscopic model of diffusion and how to simulate Brownian motion
- Macroscopic model of diffusion and Fick's law
- Solving the diffusion equation analytically (Fourier transform, Fourier series) and numerically (finite differences)

:::

:::{figure} https://upload.wikimedia.org/wikipedia/commons/4/4d/DiffusionMicroMacro.gif
:width: 40%
:alt: Diffusion at three scales

Diffusion at micro, meso and macroscopic scales.

:::

## Microscopic view: the random walk

- Microscopic theories of diffusion are built on **random walk models**, which lead to the derivation of the **diffusion equation**.
- We begin with an **unbiased random walk** of $n$ steps $r_i$, starting from the origin, $r_0 = 0$.
- Repeating the walk $N$ times lets us compute **ensemble averages**. The average single step is zero, which is what unbiased means, and so is the average total displacement $R_n$:

$$
\langle r_i \rangle = 0, \qquad R_n = \sum^{n}_{i=1} r_i, \qquad \langle R_n \rangle = \sum^{n}_{i=1} \langle r_i \rangle = 0.
$$

- A more insightful measure is the **mean square displacement (MSD)**, which quantifies how far the walker strays from the origin as a function of time.

A random walk is a cumulative sum of random steps:

```{code-cell} python
:tags: [hide-input]
import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)

def random_walk(num_steps, max_step=0.05):
    """A 3D random walk from the origin, as a (num_steps, 3) array of positions."""
    steps = rng.uniform(-max_step, max_step, size=(num_steps, 3))
    return np.cumsum(steps, axis=0)

num_steps, num_walks = 100, 500
walks = np.array([random_walk(num_steps) for _ in range(num_walks)])   # (walker, step, xyz)
```

```{code-cell} python
:tags: [hide-input]
# fig: diff_walks
fig = plt.figure(figsize=(11, 4.4))

# Left: 40 of the walks in 3D, all starting at the origin
ax1 = fig.add_subplot(1, 2, 1, projection='3d')
for walk in walks[:40]:
    ax1.plot(walk[:, 0], walk[:, 1], walk[:, 2], lw=0.8, alpha=0.8)
ax1.scatter(0, 0, 0, color='k', s=25)
ax1.set(xlabel='$x$', ylabel='$y$', zlabel='$z$', title='40 random walks from the origin')

# Right: one coordinate against time; the cloud widens as sqrt(t)
ax2 = fig.add_subplot(1, 2, 2)
steps = np.arange(1, num_steps + 1)
ax2.plot(steps, walks[:40, :, 0].T, lw=0.6, alpha=0.6)
sigma = np.sqrt(steps * 0.05**2 / 3)                 # sqrt(2 D t) with D = <dx^2> / 2 dt
ax2.plot(steps,  2 * sigma, 'k--', lw=1.5, label=r'$\pm 2\sqrt{2Dt}$')
ax2.plot(steps, -2 * sigma, 'k--', lw=1.5)
ax2.set(xlabel='step', ylabel='$x$', title='The $x$ coordinate of the same walks')
ax2.legend(frameon=False)
plt.tight_layout()
plt.show()
```

### Mean square displacement and the diffusion coefficient

- Writing the number of steps in terms of time increments, $n = t/\delta t$, the **ensemble average** of the squared displacement is

$$
\langle R^2_n\rangle = \sum^{n}_{i=1} \sum^{n}_{j=1} \langle r_i r_j \rangle = \sum_i \langle r^2_i \rangle
$$

- **The cross terms vanish** because the steps are independent: $\langle r_i r_j \rangle = \langle r_i \rangle \langle r_j \rangle=0$.
- All dimensions are equivalent, so for a 3D walker $\langle r^2\rangle= 3\langle \delta x^2\rangle$, and in $d$ dimensions

$$
\langle R^2_n\rangle = d \cdot n \cdot  \langle \delta x^2 \rangle = d \cdot \frac{t}{\delta t}  \cdot \langle \delta x^2 \rangle
$$

- Grouping the constants together defines the **diffusion coefficient** $D$, which characterizes how fast a particle spreads:

$$
D = \frac{\langle \delta x^2 \rangle}{2\delta t}
$$

:::{important} **Mean Square Displacement (MSD)**

$$
\langle R^2 (t) \rangle = 2d D t
$$

- Dimension $d=1, 2, 3, \dots$
- Time $t$
- Displacement from the origin $R$

:::

- The CLT also predicts that after a large number of steps the displacement is Gaussian, with the MSD setting its width:

$$
P(x, t) \approx \frac{1}{\sqrt{4 \pi D t }} \exp\left(-\frac{x^2}{4Dt }\right)
$$

Two ways to measure $D$ from the simulated walks, the slope of the MSD and the variance of a single step:

```{code-cell} python
:tags: [hide-input]
def mean_square_displacement(walks):
    """MSD over all walkers at every step: <|R(t)|^2>."""
    return np.mean(np.sum(walks**2, axis=2), axis=0)

dt, max_step = 1, 0.05
time = dt * np.arange(1, num_steps + 1)
msd = mean_square_displacement(walks)

slope, intercept = np.polyfit(time, msd, 1)
D_fit  = slope / 6                                         # 3D: MSD = 6 D t
D_step = np.mean(np.diff(walks, axis=1)**2) / (2 * dt)     # D = <dx^2> / 2 dt, per coordinate

print(f'D from the MSD slope      : {D_fit:.3e}')
print(f'D from step fluctuations  : {D_step:.3e}')
print(f'D exact, max_step^2 / 6 dt: {max_step**2 / (6 * dt):.3e}')
```

```{code-cell} python
:tags: [hide-input]
# fig: diff_msd
fig, ax = plt.subplots(figsize=(6.5, 4.2))
ax.plot(time, msd, color='steelblue', lw=2, label=f'MSD of {num_walks} walkers')
ax.plot(time, slope * time + intercept, '--', color='crimson', label=f'linear fit, $D$ = {D_fit:.2e}')
ax.set(xlabel='time step', ylabel=r'$\langle R^2(t)\rangle$', title='MSD grows linearly: $6Dt$ in 3D')
ax.legend(frameon=False)
ax.grid(alpha=0.3)
plt.tight_layout()
plt.show()
```

:::{admonition} **Pause to reflect: from random walk to diffusion equation**
:class: note dropdown

- What probability distribution does the random walk model of diffusion predict?
- How can we derive an equation of motion that governs $p(x, t)$?
- Take a molecule with equal jump probabilities $1/2$. How is the probability of being at $x$ at the advanced time $t+\delta t$ related to the probabilities of being at the nearby locations $x\pm \delta x$ at the previous time $t$?
- Try forming a time derivative from the difference $p(x, t+\delta t)-p(x,t)$: it leads to the equation of motion.
:::

## Chapman-Kolmogorov and transition probabilities

- **Key idea of time-evolving probabilities:** the total probability of going from $y_1$ to $y_3$ is obtained by considering every possible intermediate state $y_2$ and adding up the probabilities of the two consecutive transitions.

:::{figure} ./figs/CK-visual.png
:width: 50%

The Chapman-Kolmogorov equation relates the transition probability $P(y_3, t_3 |y_1, t_1 )$, from the start position $y_1$ at $t_1$ to the end position $y_3$ at $t_3$, to the transition probabilities from the start to any position at $t_2$ and from there to the end.
:::

- The Chapman-Kolmogorov (CK) relation is a restatement of the basic probability rules (product rule and sum rule), tailored to stochastic processes evolving in time.

:::{important} **Chapman-Kolmogorov and transition probabilities**

$$
P(y_3, t_3 | y_1, t_1) = \int P(y_3, t_3 | y_2, t_2 ) P(y_2, t_2 | y_1, t_1 ) \, dy_2
$$

- $P(y_2, t_2 | y_1, t_1 )$: probability of going from the **initial state** to an **intermediate state**
- $P(y_3, t_3 | y_2, t_2 )$: probability of going from the **intermediate state** to the **final state**
- $P(y_3, t_3 | y_1, t_1 )$: probability of going from the **initial state** to the **final state**
:::

- The situation of most interest to us: start with a distribution of molecules $P(x',t)$ and connect it to the distribution $P(x, t+\delta t)$ a moment later. The link is the **transition probability** $P(x, t+\delta t| x', t)$:

$$
P(x, t+\delta t) = \int P(x, t+\delta t | x', t ) \cdot P(x', t ) \, dx'
$$

### The diffusion equation emerges from the random walk

- A particle can land at $x$ only from the point to the left, $x-\delta x$, or from the point to the right, $x+\delta x$. The CK relation becomes a sum of the probabilities of being at those two points, each multiplied by the transition probability $1/2$ of making the jump:

$$
P(x, t+\delta t) = \frac{1}{2} P(x - \delta x, t ) + \frac{1}{2} P(x + \delta x, t).
$$

- Expressions that relate the probability at an advanced step to the previous steps are called **recurrence relations**. (The same one follows from plugging the delta-function form of the random walk into the CK integral: see the delta function primer below.)
- Expand $P(x\pm \delta x, t)$ in a **Taylor series** for small $\delta x$:

$$
P(x \pm \delta x, t ) \approx P(x, t ) \pm \delta x \frac{\partial P}{\partial x} + \frac{(\delta x)^2}{2} \frac{\partial^2 P}{\partial x^2}.
$$

- Substitute into the recurrence relation. The first-derivative terms cancel, having opposite signs:

$$
P(x, t+\delta t) = P(x, t) + \frac{(\delta x)^2}{2} \frac{\partial^2 P}{\partial x^2}.
$$

- Rearrange to form a time derivative:

$$
\frac{P(x, t+\delta t) - P(x, t)}{\delta t} = \frac{(\delta x)^2}{2 \delta t} \frac{\partial^2 P}{\partial x^2}.
$$

- Take the limit $\delta t \to 0$ with the **diffusion coefficient** $D = \frac{(\delta x)^2}{2 \delta t}$ held fixed:

:::{important} **Diffusion Equation**

$$ \frac{\partial P(x,t)}{\partial t} = D \frac{\partial^2 P(x,t)}{\partial x^2} $$

:::

- The probability at $x$ changes faster (time derivative) the larger the imbalance of probability around $x$ (second derivative in $x$).
- One particular solution, which you can verify by substitution, is once again a Gaussian, now with a variance that grows in time. It describes the distribution of Brownian particles released at the origin:

$$
P(x, t) = \frac{1}{\sqrt{4 \pi D t }} \exp\left(-\frac{x^2}{4Dt }\right)
$$

### Run it live

Release a few thousand walkers at the origin and watch the recurrence relation at work: the histogram of their positions follows the Gaussian solution, and the mean squared displacement follows the line $2Dt$. Change the step rule (coin flip, uniform, Gaussian): as long as the step variance is the same, so is everything else.

```{anywidget} ../widgets/diffusion_walkers.mjs
{"N": 3000, "ell": 1}
```

:::{admonition} **Exercise: use CK to compute how a Gaussian evolves after two steps**
:class: note dropdown

Start with the transition probability of a Gaussian diffusion process:

$$
P(x, t + \Delta t | x_0, t) = \frac{1}{\sqrt{4 \pi D \Delta t}} \exp\left(-\frac{(x - x_0)^2}{4 D \Delta t}\right).
$$

According to the Chapman-Kolmogorov equation, the two-step transition probability must satisfy

$$
P(x, t + 2\Delta t | x_0, t) = \int_{-\infty}^{\infty} P(x, t + 2\Delta t | x', t + \Delta t) P(x', t + \Delta t | x_0, t) \, dx'.
$$

- Substituting the Gaussian transition probability into the integral,

$$
P(x, t + 2\Delta t | x_0, t) = \int_{-\infty}^{\infty} \frac{1}{\sqrt{4 \pi D \Delta t}} \exp\left(-\frac{(x - x')^2}{4 D \Delta t}\right) \times \frac{1}{\sqrt{4 \pi D \Delta t}} \exp\left(-\frac{(x' - x_0)^2}{4 D \Delta t}\right) dx'.
$$

- Expanding the exponents and carrying out the integration gives another Gaussian, with the variances added. This is the result we already know from the CLT, $\sigma^2 = \sigma^2_1+\sigma^2_2$:

$$
P(x, t + 2\Delta t | x_0, t) = \frac{1}{\sqrt{8 \pi D \Delta t}} \exp\left(-\frac{(x - x_0)^2}{8 D \Delta t}\right).
$$

- It matches the direct solution at time $t + 2\Delta t$, so the Chapman-Kolmogorov equation holds.

:::

:::{admonition} **Delta functions: a primer for statistical mechanics**
:class: tip dropdown

**1. Definition and intuition**

- The delta function is **zero everywhere except at $x = 0$** and **integrates to one**:

$$
\delta(x) = 0 \quad \text{for } x \neq 0, \quad \text{and} \quad \int_{-\infty}^{\infty} \delta(x) \, dx = 1.
$$

- It can be viewed as the limit of a **narrow Gaussian**:

$$
\delta(x) = \lim_{\sigma \to 0} \frac{1}{\sqrt{2\pi}\sigma} e^{-\frac{x^2}{2\sigma^2}}.
$$

**2. Sifting (sampling) property**

- The most important property for statistical mechanics is the **sifting property**, which extracts the value of a function at a point:

$$
\int_{-\infty}^{\infty} f(x) \delta(x - x_0) \, dx = f(x_0).
$$

- It is useful for representing probability distributions in which all the probability is concentrated at a single state or energy level.

**3. Delta function in Fourier space**

- The delta function appears frequently in **Fourier transforms**, which are used to compute **correlation functions** and analyze **spectral densities**. Its **Fourier representation** is

$$
\delta(x) = \frac{1}{2\pi} \int_{-\infty}^{\infty} e^{ikx} \, dk.
$$

**4. Delta functions represent discrete outcomes**

- The delta function is the natural tool for **discrete probabilities in continuous space**: it marks a **probability mass at a single point**.
- If a particle is at position $x_0$ at time $t$ with probability 1, its distribution is

$$
P(x, t) = \delta(x - x_0), \qquad \int P(x,t)\,dx = \int \delta(x - x_0)\, dx = 1.
$$

- When the possible outcomes are discrete, the distribution is a **sum of delta functions**, each weighted by its probability. A coin toss with values $\pm1$ is two deltas, the two equal bars of a histogram:

$$
P(x) = \frac{1}{2}\delta(x+1)+\frac{1}{2}\delta(x-1), \qquad \int P(x)\,dx  = \frac{1}{2}+\frac{1}{2}=1.
$$

- A die roll is six delta functions weighted by $1/6$, and so on.

**5. Random walk example**

- In a **1D symmetric random walk**, a walker at $x'$ moves either one step to the left, to $x' - l$, or one step to the right, to $x' + l$, each with probability $\frac{1}{2}$:

$$
P(x, t + \delta t | x', t) = \frac{1}{2} \delta(x - x' - l) + \frac{1}{2} \delta(x - x' + l).
$$

- Plugging this transition probability into the Chapman-Kolmogorov relation, the sifting property turns the integral into the **recurrence relation**:

$$
P(x, t + \delta t) = \int_{-\infty}^{\infty} P(x, t + \delta t | x', t) P(x', t) \, dx' = \frac{1}{2} P(x-l, t) + \frac{1}{2} P(x+l, t)
$$

:::

:::{admonition} **Generating functions and the emergence of the Gaussian distribution**
:class: tip dropdown

- Consider a **random walk with variable steps**: the steps $X_i$ are themselves random variables, each with probability density $P(x)$.
- After $n$ steps we want the probability that the steps sum to a displacement $R$:

$$R = X_1 +X_2+ \dots + X_n $$

Start from the **definition of the probability distribution** of a sum of independent steps, with a **Dirac delta function** enforcing the sum constraint:

$$
P_n(R) = \int dx_1 dx_2 \dots dx_n \, P(x_1) P(x_2) \dots P(x_n) \, \delta\left(R - \sum_{i=1}^{n} x_i \right)
$$

Introduce the **Fourier representation** of the delta function:

$$
\delta\Big(R - \sum_i x_i\Big) = \int \frac{dk}{2\pi} e^{-ik(R - \sum_i x_i)}
$$

Substituting, the integrals over the steps factorize, because the steps are independent:

$$
P_n(R) = \int \frac{dk}{2\pi} e^{-ikR} \left[ \int dx \, P(x) e^{ikx} \right]^n = \int \frac{dk}{2\pi} e^{-ikR} \left[G(k)\right]^n
$$

The term in brackets is the **generating function** (the Fourier transform of the step distribution):

$$
G(k) = \int dx \, P(x) e^{ikx}
$$

For unbiased steps, expand $G(k)$ in a Taylor series at small $k$:

$$
G(k) = 1 - \frac{1}{2} k^2 \langle x^2 \rangle + \mathcal{O}(k^4)
$$

For large $n$ only small $k$ matters, and

$$
\left[G(k)\right]^n \approx e^{ -\frac{1}{2} n k^2 \langle x^2 \rangle }
$$

Taking the inverse Fourier transform gives a **Gaussian probability density**:

$$
P_n(R) = \frac{1}{\sqrt{2\pi n \langle x^2 \rangle}} e^{ -\frac{R^2}{2n \langle x^2 \rangle} }
$$

With $n = t/\delta t$ and $D = \langle x^2 \rangle / 2\delta t$ this is the **diffusion propagator**, the solution of the diffusion equation $\partial P/\partial t = D \nabla^2 P$:

$$
P(R, t) = \frac{1}{\sqrt{4\pi D t}} e^{-R^2 / (4Dt)}
$$

Diffusion emerges **from the sum of many independent random steps**, whatever their distribution: the central limit theorem at work.

:::

## Mesoscopic view: Brownian motion

:::{figure} ./figs/history_diff.png
:width: 35%

Fick's laws of diffusion, proposed by Adolf Fick in 1855, were based largely on experimental observations. They describe diffusion in a manner analogous to Fourier's heat equation (1822), which models heat transport. In 1827 Robert Brown observed the random motion of microscopic particles suspended in a fluid, later termed Brownian motion. Building on this, Albert Einstein developed a microscopic theory of diffusion in 1905. His work was instrumental in convincing scientists of the particulate nature of matter, a key step toward validating atomic theory.

:::

- The random walk is a microscopic model of the self-diffusion of molecules. Here we move to a coarser, mesoscopic scale, where a heavier solute particle moves erratically as a result of collisions with lighter solvent molecules. This setup is called **Brownian motion**.
- Einstein's 1905 derivation of the diffusion equation bridges statistical mechanics and the macroscopic diffusion laws.

:::{figure} ./figs/dp_diffusion.png
:width: 30%

The probability of the solute being at $(x, t+\Delta t)$, given that it started a distance $\Delta x$ away. The jump $\Delta x$ is itself a random variable: it sums numerous collisions with solvent molecules, which makes it Gaussian by the CLT.

:::

- Let $P(x,t)$ be the probability density of finding the solute particle at position $x$ at time $t$.
- The probability that a particle at $x-\Delta x$ jumps by $\Delta x$ in a time interval $\Delta t$ is the transition probability $\Phi(\Delta x) = P(x, t+\Delta t | x - \Delta x, t)$.
- By the CK relation, the probability of finding the particle at $x$ at time $t+\Delta t$ is

$$ P(x,t+\Delta t) = \int_{-\infty}^{\infty} \Phi(\Delta x ) P(x-\Delta x, t)\, d(\Delta x)$$

- For small displacements, expand $P(x-\Delta x, t)$ in a Taylor series:

$$ P(x-\Delta x, t) \approx P(x,t) - \Delta x \frac{\partial P}{\partial x} + \frac{(\Delta x)^2}{2} \frac{\partial^2 P}{\partial x^2}$$

- Plug the expansion into the integral. The transition probability is normalized, and it is symmetric, so its first moment vanishes:

$$ \int_{-\infty}^{\infty} \Phi(\Delta x)\, d(\Delta x) = 1, \qquad \int_{-\infty}^{\infty} \Phi(\Delta x)\, \Delta x \, d(\Delta x) = 0 $$

- Only the second moment survives. Taking the difference of probabilities and dividing by the time step:

$$ \frac{P(x,t+\Delta t) - P(x,t )}{\Delta t}= D \frac{\partial^2 P}{\partial x^2}$$

- In the limit $\Delta t \to 0$ we recover the **diffusion equation**, $\partial P/\partial t = D\, \partial^2 P/\partial x^2$, with the diffusion coefficient now defined as the **second moment of the transition probability**:

:::{important} **Diffusion coefficient from the transition probability**

$$ D = \frac{1}{2\Delta t}\int_{-\infty}^{\infty} \Phi(\Delta x)\, (\Delta x)^2 \, d(\Delta x)$$

:::

A Gaussian stays Gaussian under diffusion: its variance grows linearly, $\sigma^2(t) = \sigma_0^2 + 2Dt$, so the profile spreads and thins.

```{code-cell} python
:tags: [hide-input]
# fig: diff_gaussian_spreading
import matplotlib.cm as cm

x = np.linspace(-5, 5, 200)
sigma_initial, D, t_max, num_frames = 0.3, 0.1, 5, 10

def gaussian(x, sigma):
    return np.exp(-x**2 / (2 * sigma**2)) / (np.sqrt(2 * np.pi) * sigma)

times = np.linspace(0, t_max, num_frames)
sigma_values = np.sqrt(sigma_initial**2 + 2 * D * times)
colors = cm.Blues(np.linspace(0.3, 1, num_frames))

plt.figure(figsize=(7.5, 4.6))
for i, sigma in enumerate(sigma_values):
    plt.plot(x, gaussian(x, sigma), color=colors[i], label=f'$t={times[i]:.1f}$')
plt.annotate('', xy=(1.2, 1.2), xytext=(-1.2, 1.2), arrowprops=dict(arrowstyle='<->', color='k'))
plt.xlabel("Position $x$")
plt.ylabel("Density $\\rho(x,t)$")
plt.title("Time evolution of a Gaussian due to diffusion, $D = 0.1$")
plt.legend(ncol=2, frameon=False)
plt.grid(alpha=0.3)
plt.show()
```

```{code-cell} python
:tags: [hide-input]
# The same spreading in two dimensions
xg = np.linspace(-5, 5, 100)
Xg, Yg = np.meshgrid(xg, xg)

def gaussian_2d(X, Y, sigma):
    return np.exp(-(X**2 + Y**2) / (2 * sigma**2)) / (2 * np.pi * sigma**2)

times_2d = np.linspace(0, t_max, 3)
fig = plt.figure(figsize=(12, 4))
for i, t in enumerate(times_2d):
    ax = fig.add_subplot(1, 3, i + 1, projection='3d')
    ax.plot_surface(Xg, Yg, gaussian_2d(Xg, Yg, np.sqrt(sigma_initial**2 + 2 * D * t)), cmap='Blues', edgecolor='none', alpha=0.8)
    ax.set(title=f'$t={t:.1f}$', xlabel="$x$", ylabel="$y$", zlim=(0, 0.6))
plt.suptitle("Gaussian diffusion in 2D: $\\rho(x,y,t)$")
plt.show()
```

:::{admonition} **Exercise: compute a second derivative numerically**
:class: note dropdown

- Write down the first and second derivatives of a function $p(x)$ as limits of differences.
- Take a simple function $p(x)$, for example a Gaussian, and sketch its first and second differences on a grid of spacing $\Delta x$. Where is the second difference negative, and what does the diffusion equation do to $p$ there?
:::

### Simulating Brownian motion

:::{figure} https://upload.wikimedia.org/wikipedia/commons/c/c2/Brownian_motion_large.gif
:width: 25%
:alt: Brownian motion animation

Brownian motion of a large particle among small ones.

:::

- **Brownian motion** is the random movement of a particle suspended in a solvent of much smaller molecules. It arises from **a large number of independent random collisions** with the solvent.
- The mesoscopic theory gave us the probability distribution $P(x, t)$ of solute molecules in a dilute solution.
- Now switch perspective to random variables. By the CLT, the displacement of the particle over a small time step $dt$ is a normally distributed random variable with variance $\sigma^2 = 2D\,dt$:

$$
x(t+dt) - x(t) \sim \mathcal{N}(0,\; 2D\, dt)
$$

- Using the transformation $\mathcal{N}(\mu, \sigma^2) = \mu + \sigma\, \mathcal{N}(0,1)$ we arrive at a simple recipe for simulating Brownian motion.

:::{important} **Simulating Brownian motion with normal random variables**

$$
x(t+dt) = x(t) + \sqrt{2D\, dt} \cdot \mathcal{N}(0,1)
$$

- $dt$: simulation time step
- $D$: diffusion coefficient
:::

- Later we will meet the Langevin equation, also a mesoscopic model, which sits at a finer level of description: it models the forces on the Brownian particle and the relaxation of its momentum explicitly.

The recipe applied to 10,000 independent particles:

```{code-cell} python
:tags: [hide-input]
num_steps, num_walks = 1000, 10000
dt, D = 1, 1

steps = np.sqrt(2 * D * dt) * rng.normal(size=(num_walks, num_steps))   # x(t + dt) - x(t)
positions = np.cumsum(steps, axis=1)                                     # x after 1, 2, ..., num_steps steps

time = dt * np.arange(1, num_steps + 1)
msd = np.mean(positions**2, axis=0)
```

```{code-cell} python
:tags: [hide-input]
# fig: diff_brownian
fig, (ax1, ax2) = plt.subplots(ncols=2, figsize=(10, 4))

# Left: histograms of the positions at four times against the Gaussian solution
for t, color in zip([10, 100, 500, 1000], ['C0', 'C1', 'C2', 'C3']):
    hist, edges = np.histogram(positions[:, t - 1], bins=50, density=True)
    ax1.plot(0.5 * (edges[:-1] + edges[1:]), hist, color=color, alpha=0.75, label=f"$t={t}$")
    x_vals = np.linspace(-4 * np.sqrt(2 * D * t), 4 * np.sqrt(2 * D * t), 200)
    ax1.plot(x_vals, np.exp(-x_vals**2 / (4 * D * t)) / np.sqrt(4 * np.pi * D * t), '--', color=color)
ax1.set(xlabel="$x$", ylabel="$P(x,t)$", xlim=(-150, 150), title="simulated (solid) and Gaussian solution (dashed)")
ax1.legend(frameon=False)
ax1.grid(alpha=0.3)

# Right: mean squared displacement against 2Dt
ax2.plot(time, msd, color='steelblue', lw=2, label="simulated MSD")
ax2.plot(time, 2 * D * time, 'r--', label="$2Dt$")
ax2.set(xlabel="$t$", ylabel=r"$\langle x^2(t)\rangle$", title="mean squared displacement")
ax2.legend(frameon=False)
ax2.grid(alpha=0.3)

fig.tight_layout()
```

## Macroscopic view: Fick's law

:::{figure} ./figs/flux1d.png
:width: 15%

Consider a small volume element at point $x$. The difference between the incoming and outgoing fluxes, $\partial J/\partial x$, equals the change of the amount of matter in the element over time, $\partial\rho/\partial t$. In 2D and 3D, with flux through all sides, the flux difference is $\nabla\cdot\mathbf{J}$.
:::

- The continuity equation expresses the conservation of the number of particles: the change of matter in a small volume element $dV$ equals the difference of the fluxes through its sides.

:::{important} **Continuity equation**

$$
\frac{\partial \rho}{\partial t} + \nabla \cdot \mathbf{J} = 0
$$

- $\rho(\mathbf{r}, t)$: local particle density (how many particles in a given volume)
- $\mathbf{J}(\mathbf{r}, t)$: particle flux (how many particles flow through a unit area per unit time)
:::

- Assume that the **particle flux is proportional to the negative gradient of the density (Fick's law)**. The assumption holds wherever the particles move by random walk.

:::{important} **Fick's law (linear transport)**

$$
\mathbf{J} = -D \nabla \rho
$$

- $D$: diffusion coefficient, a measure of how easily particles diffuse
- $\nabla \rho$: density gradient, a measure of how the density changes across space
:::

- Substituting the linear transport law for $\mathbf{J}$ into the continuity equation gives the diffusion equation.

:::{important} **Diffusion Equation**

$$
\frac{\partial \rho}{\partial t} = D \nabla^2 \rho
$$
:::

## Analytic solutions of the diffusion equation

| Method | Best for | Boundary Conditions | Initial Conditions | Solution Form |
|---------|---------|---------------------|--------------------|--------------|
| **Fourier Transform** | Infinite domains $(-\infty, \infty)$ | No boundaries or natural decay at $\pm\infty$ | Arbitrary, especially delta functions or Gaussians | Continuous integral representation |
| **Fourier Series** | Finite domains ($[0,L]$) | Dirichlet/Neumann/Periodic | Arbitrary but expandable in sinusoidal modes | Discrete sum over sinusoidal modes |

### Fourier transform solution

- Consider free diffusion in which all particles start at the origin, $\rho(x,t=0) =  \delta(x)$, and spread with no boundaries, $\rho(\pm \infty)=0$.
- Unbounded diffusion is handled by the Fourier transform of the density (the generating function), and the solution is the Gaussian we have met already, spreading and thinning as in the figure above:

$$
\rho(x,t) = \frac{1}{\sqrt{4\pi D t}} e^{-x^2 / (4Dt)}
$$

:::{admonition} **Solution of the 1D diffusion equation via generating functions**
:class: tip dropdown

We solve the **1D diffusion equation**

$$
\frac{\partial \rho(x,t)}{\partial t} = D \frac{\partial^2 \rho(x,t)}{\partial x^2}
$$

**Step 1: define the generating function.** The **generating function** (or **Fourier transform**) of $\rho(x,t)$ is

$$
G(k,t) = \int_{-\infty}^{\infty} e^{ikx} \rho(x,t)\, dx
$$

Applying the Fourier transform to both sides of the diffusion equation turns it into a **first-order differential equation** in time:

$$
\frac{\partial G(k,t)}{\partial t} = -D k^2 G(k,t)
$$

**Step 2: solve the ODE for $G(k,t)$.** It has the **exponential solution**

$$
G(k,t) = G(k,0)\, e^{-D k^2 t}
$$

For an initial **delta function**, $\rho(x,0) = \delta(x)$, the Fourier transform is **unity**, $G(k,0) = 1$, so

$$
G(k,t) = e^{-D k^2 t}
$$

**Step 3: invert the Fourier transform.**

$$
\rho(x,t) = \frac{1}{2\pi} \int_{-\infty}^{\infty} e^{-D k^2 t} e^{-ikx}\, dk
$$

This is a well-known **Gaussian integral**:

$$
\rho(x,t) = \frac{1}{\sqrt{4\pi D t}} e^{-x^2 / (4Dt)}
$$

This is the **fundamental solution** of the 1D diffusion equation: the initial **delta function** spreads into a **Gaussian** with variance $\sigma^2 = 2Dt$.

:::

### Fourier series solution

- Another technique for PDEs such as the diffusion or the Schrödinger equation is **separation of variables**.
- The solution is a Fourier series whose coefficients $A_n$ are determined by the initial condition $\rho(x,0)$.
- Unlike the Fourier transform, it handles a finite domain (e.g. $[0, L]$) with boundary conditions. The price is that there is no compact analytic solution.

$$
\rho(x,t) = \sum_{n=1}^{\infty} A_n e^{-D (n \pi / L)^2 t} \sin\left(\frac{n \pi x}{L}\right).
$$

:::{admonition} **Solution of the 1D diffusion equation via separation of variables**
:class: tip dropdown

Assume a separable solution of $\partial\rho/\partial t = D\, \partial^2\rho/\partial x^2$:

$$
\rho(x,t) = X(x)T(t).
$$

Substituting into the diffusion equation and separating the variables gives two independent ordinary differential equations:

1. **Temporal equation:**

   $$
   \frac{1}{T} \frac{dT}{dt} = -\lambda D
   \qquad\Longrightarrow\qquad
   T(t) = e^{-\lambda D t}.
   $$

2. **Spatial equation:**

   $$
   \frac{d^2X}{dx^2} + \lambda X = 0
   \qquad\Longrightarrow\qquad
   X(x) = A \cos(\sqrt{\lambda}\, x) + B \sin(\sqrt{\lambda}\, x).
   $$

**Fourier series representation.** On a finite domain $x \in [0, L]$ with boundary conditions the eigenvalues are discrete, $\lambda_n = \frac{n^2 \pi^2}{L^2}$. For a density that vanishes at both ends only the sines survive, and the general solution is the **Fourier series**

$$
\rho(x,t) = \sum_{n=1}^{\infty} A_n e^{-D (n \pi / L)^2 t} \sin\left(\frac{n \pi x}{L}\right).
$$

The coefficients $A_n$ are determined by the **initial condition**:

$$
\rho(x,0) = \sum_{n=1}^{\infty} A_n \sin\left(\frac{n \pi x}{L}\right),
\qquad
A_n = \frac{2}{L} \int_0^L \rho(x,0) \sin\left(\frac{n \pi x}{L}\right) dx.
$$

- Each mode decays on its own, the higher $n$ the faster, which is how an arbitrary initial condition smooths out over time.
:::

The series at work: density starts in the left quarter of a box whose walls hold $\rho = 0$.

```{code-cell} python
:tags: [hide-input]
L, D, N = 1.0, 0.1, 50                  # box length, diffusion coefficient, number of Fourier modes
x = np.linspace(0, L, 100)
rho_0 = np.where(x < L / 4, 1.0, 0.0)   # initial condition: a step in the left-hand quarter

def compute_fourier_coefficients(f, N, L):
    """Sine-series coefficients A_n of the initial condition f(x), with their wavenumbers k_n."""
    coefficients = []
    for n in range(1, N + 1):
        k_n = n * np.pi / L
        A_n = (2 / L) * np.trapezoid(f * np.sin(k_n * x), x)
        coefficients.append((k_n, A_n))
    return coefficients

def fourier_solution(x, t, coefficients, D):
    """Sum of the modes, each decayed by exp(-D k_n^2 t)."""
    solution = np.zeros_like(x)
    for k_n, A_n in coefficients:
        solution += A_n * np.sin(k_n * x) * np.exp(-D * k_n**2 * t)
    return solution

coefficients = compute_fourier_coefficients(rho_0, N, L)
```

```{code-cell} python
:tags: [hide-input]
# fig: diff_fourier_series
snap_times = [0, 0.01, 0.05, 0.2, 0.5, 1.0]
colors = cm.viridis(np.linspace(0, 0.9, len(snap_times)))

fig, ax = plt.subplots(figsize=(7.5, 4.4))
for t, color in zip(snap_times, colors):
    ax.plot(x, fourier_solution(x, t, coefficients, D), color=color, lw=2, label=f'$t={t}$')
ax.set(xlabel="Position $x$", ylabel="Density $\\rho(x,t)$", xlim=(0, L),
       title=f"Diffusion from the left-hand corner: Fourier series, {N} modes")
ax.legend(frameon=False)
ax.grid(alpha=0.3)
plt.show()
```

## Numerical solution of the diffusion equation

### Finite differences in one dimension

- To solve the diffusion equation numerically, **discretize** both derivatives with **finite difference approximations**: divide space into **grid points** $x_i$ with spacing $\Delta x$, and advance the solution over **time steps** $t^n$ of length $\Delta t$.
- **Second spatial derivative (central difference):**

$$
\frac{\partial^2 \rho(x,t)}{\partial x^2} \approx \frac{\rho_{i+1}^n - 2\rho_i^n + \rho_{i-1}^n}{\Delta x^2}
$$

- **Time derivative (forward Euler):**

$$
\frac{\partial \rho(x,t)}{\partial t}\approx \frac{\rho_i^{n+1} - \rho_i^n}{\Delta t}
$$

:::{important} **Explicit finite-difference update**

$$
\rho_i^{n+1} = \rho_i^n + \alpha \left( \rho_{i+1}^n - 2\rho_i^n + \rho_{i-1}^n \right), \qquad \alpha = \frac{D \Delta t}{\Delta x^2}
$$

- $\alpha$ is the stability parameter. In one dimension it must satisfy $\alpha \leq 1/2$ to **prevent numerical instability** (the so-called [CFL condition](https://en.wikipedia.org/wiki/Courant%E2%80%93Friedrichs%E2%80%93Lewy_condition)).
:::

:::{admonition} **Initial and boundary conditions**
:class: tip dropdown

**Initial condition.** The system starts with a localized distribution, a single filled grid point or a narrow **Gaussian peak**, which approximates a **delta function**:

$$
\rho(x, 0) = \frac{1}{\sqrt{2\pi\sigma^2}} e^{-x^2 / (2\sigma^2)}
$$

**Boundary conditions.** We use **fixed boundary conditions**, in which the values at the two ends of the grid stay constant over time: the update is applied to the interior points $i = 1, \dots, N-2$ only, and $\rho_0$ and $\rho_{N-1}$ keep their values. One could also have periodic or absorbing boundary conditions.

:::


The whole solver is this one update, applied to every interior point at every time step:

```{code-cell} python
:tags: [hide-input]
D, L, dx, dt = 1, 100, 1.0, 0.1         # diffusion coefficient, domain length, grid spacing, time step
alpha = D * dt / dx**2
assert alpha <= 0.5, "Choose a smaller dt or larger dx for numerical stability."

num_steps = 500
time_steps = [0, 100, 250, 500]         # steps at which to keep a snapshot

x = np.arange(0, L, dx)
rho = np.zeros_like(x)
rho[L // 2] = 1.0 / dx                  # initial delta function at the center

snapshots = {}
for step in range(num_steps + 1):
    if step in time_steps:
        snapshots[step] = rho.copy()
    rho_new = rho.copy()
    # interior points only: indices 1 to N-2, the boundaries 0 and N-1 keep their values
    rho_new[1:-1] = rho[1:-1] + alpha * (rho[:-2] - 2 * rho[1:-1] + rho[2:])
    rho = rho_new
```

```{code-cell} python
:tags: [hide-input]
# fig: diff_fd_1d
fig, axes = plt.subplots(1, len(time_steps), figsize=(14, 3.6))
for ax, step in zip(axes, time_steps):
    t = step * dt
    ax.plot(x, snapshots[step], color='steelblue', lw=2, label='finite differences')
    if t > 0:
        ax.plot(x, np.exp(-(x - x[L // 2])**2 / (4 * D * t)) / np.sqrt(4 * np.pi * D * t), 'k--', lw=1, label='exact Gaussian')
    ax.set(title=f"t = {t:.1f}", xlabel="x")
axes[0].set_ylabel("Probability density $\\rho(x, t)$")
axes[1].legend(frameon=False, fontsize=8)
plt.suptitle("Time evolution of 1D diffusion", fontsize=13)
plt.tight_layout()
plt.show()
```

### Finite differences in two dimensions

- The probability density $\rho(x,y,t)$ starts as a **delta function** at the center.
- The **explicit finite difference scheme** is the same, on a grid indexed by $i$ and $j$:

$$
  \rho_{i,j}^{n+1} = \rho_{i,j}^n + \alpha \left( \rho_{i+1,j}^n + \rho_{i-1,j}^n + \rho_{i,j+1}^n + \rho_{i,j-1}^n - 4\rho_{i,j}^n \right)
$$

- The **numerical stability condition** is tighter in two dimensions: $\alpha = \frac{D \Delta t}{\Delta x^2} \leq \frac{1}{4}$.

```{code-cell} python
:tags: [hide-input]
D, L, dx, dt = 1, 20, 1.0, 0.1          # L x L grid
alpha = D * dt / dx**2
assert alpha <= 0.25, "Choose a smaller dt or larger dx for numerical stability."

num_steps = 500
time_steps = [0, 100, 250, 500]

rho = np.zeros((L, L))
rho[L // 2, L // 2] = 1.0 / dx**2       # initial delta function at the center

snapshots = {}
for step in range(num_steps + 1):
    if step in time_steps:
        snapshots[step] = rho.copy()
    rho_new = rho.copy()
    rho_new[1:-1, 1:-1] = rho[1:-1, 1:-1] + alpha * (
        rho[:-2, 1:-1] + rho[2:, 1:-1] + rho[1:-1, :-2] + rho[1:-1, 2:] - 4 * rho[1:-1, 1:-1]
    )
    rho = rho_new
```

```{code-cell} python
:tags: [hide-input]
# The heat maps show the probability spreading from the center; each panel has its own color scale
fig, axes = plt.subplots(1, len(time_steps), figsize=(14, 3.6))
for ax, step in zip(axes, time_steps):
    im = ax.imshow(snapshots[step], extent=[-L // 2, L // 2, -L // 2, L // 2], cmap="hot", origin="lower")
    ax.set(title=f"t = {step * dt:.1f}", xlabel="x", ylabel="y")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
plt.suptitle("Time evolution of 2D diffusion: $\\rho(x, y, t)$", fontsize=13)
plt.tight_layout()
plt.show()
```

## Micro, meso, and macro scales

The same Gaussian appears at all three levels of description:

$$
P(x, t) = \frac{1}{\sqrt{4 \pi D t}} e^{-\frac{x^2}{4 D t}}
$$

| Scale | Model | Meaning of time | How the Gaussian arises |
|---|---|---|---|
| **Microscopic** | Random walk: a **stochastic process** of discrete random displacements, $X(t) = X_1+X_2 + \dots + X_n$ with $X_i = \pm 1$ at equal probability | $t = n\,\delta t$ counts individual random jumps; the displacement is **binomially distributed** | For large $n$ the CLT makes the displacement **approximately Gaussian**, with $D = \frac{\langle \delta x^2 \rangle}{2\delta t}$ |
| **Mesoscopic** | Einstein's relation and Brownian motion: numerous collisions on the time scale $\delta t$ add up to observable random displacements | $t$ is a **coarse-grained time** that aggregates many microscopic steps | The displacement of a Brownian particle is a **normal random variable**, $x(t) \sim \mathcal{N}(0, 2Dt)$ |
| **Macroscopic** | Fick's laws: concentration is a continuous field, $\frac{\partial P}{\partial t} = D \nabla^2 P$ | $t$ is a **continuous time variable** | The Gaussian is the **solution of the diffusion equation**: a smooth, deterministic evolution at large scales |

## Takeaways

- A random walk has zero mean displacement, but its mean square displacement grows linearly in time: $\langle R^2\rangle = 2dDt$, with $D = \langle\delta x^2\rangle / 2\delta t$.
- The Chapman-Kolmogorov relation turns the walk into a recurrence relation for $P(x,t)$, and a Taylor expansion of the recurrence gives the diffusion equation, $\partial P/\partial t = D\,\partial^2 P/\partial x^2$.
- Brownian motion is simulated by adding Gaussian increments, $x(t+dt) = x(t) + \sqrt{2D\,dt}\;\mathcal{N}(0,1)$.
- At the macroscopic level the same equation follows from conservation of particles (continuity) plus Fick's law, $\mathbf{J} = -D\nabla\rho$.
- A point source spreads as a Gaussian of variance $2Dt$; finite domains are handled by Fourier series, and anything else by finite differences, provided $\alpha = D\Delta t/\Delta x^2$ respects the stability limit.

## References

**The mighty little books**
-  ["Random Walks in Biology",  H Berg (1993)](https://www.amazon.com/Random-Walks-Biology-Howard-Berg/dp/0691000646)
-  ["Physical models of Living systems",  P Nelson (2015)](https://www.amazon.com/gp/product/1464140294/ref=ppx_yo_dt_b_search_asin_title?ie=UTF8&psc=1)

**More in depth**
 - ["Simple Brownian Diffusion: An Introduction to the Standard Theoretical Models", D Gillespie](https://www.amazon.com/Simple-Brownian-Diffusion-Introduction-Theoretical/dp/0199664501/ref=sr_1_1?keywords=diffusion+brownian&qid=1579882520&sr=8-1)
 - ["Stochastic Processes for Physicists" K Jacobs](https://www.amazon.com/Stochastic-Processes-Physicists-Understanding-Systems/dp/0521765420/ref=sr_1_1?keywords=kurt+jacobs+stochastic&qid=1579882738&sr=8-1)
