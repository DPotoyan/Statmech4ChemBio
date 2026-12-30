---
kernelspec:
  name: python3
  display_name: Python 3
---

# B8. Normalizing Flows and Boltzmann Generators

[Slides for this lecture](https://dpotoyan.github.io/Statmech4ChemBio/slides/appendix_b/08_normalizing_flows.html)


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

- A **generative model** is a map from simple noise to a complicated distribution. Its samples are independent: there is no trajectory, no correlation time and no barrier to wait for.
- A **normalizing flow** is an invertible map. The change of variables gives the density of its samples exactly, normalization included.
- A **Boltzmann generator** is a flow trained on an energy function. Training **by energy** minimizes the variational free energy $F[q] \ge F$. Training **by example** maximizes the likelihood of configurations from simulations. They are the two directions of the relative entropy.
- Training by energy finds only the states where it already has samples. This **mode collapse** is the rare-event problem, moved from the trajectory to the training.
- **Importance weights** $e^{-\beta U}/q$ make an imperfect generator exact and give the partition function. They cannot repair a generator that misses a state.
- A **continuous flow** moves the samples with a velocity field. **Flow matching** learns the field by regression on straight lines between noise and data, without simulating the flow during training.

:::

### Sampling without a trajectory

Every simulation method of this course answers one request: here is an energy function $U(x)$, produce configurations distributed as $e^{-\beta U(x)}/Z$. Machine learning has a request that looks different: here are a million images, produce new ones of the same kind. Side by side, the two are mirror images.

```{list-table}
:header-rows: 1
:widths: 20 40 40

* -
  - Statistical mechanics
  - Generative modeling
* - Given
  - the energy $U(x)$, so $p \propto e^{-\beta U}$ is known up to $Z$
  - samples from an unknown $p(x)$
* - Wanted
  - samples from $p(x)$
  - more samples from $p(x)$
* - Hard because
  - barriers: a trajectory decorrelates in a time $\propto e^{\beta\Delta U}$
  - no formula for $p(x)$, in thousands of dimensions
```

The test case of this lecture is a particle in a tilted double well, at a temperature where the barrier is $10\,k_BT$.

```{code-cell} python
:tags: [hide-input]
from scipy.optimize import minimize
from scipy.stats import norm

kBT = 0.1
def U(x, tilt=0.06):
    """Tilted double well: the barrier is 1 = 10 k_BT, and the left well is deeper by 0.12 = 1.2 k_BT."""
    return (x**2 - 1)**2 + tilt * x

# in one dimension quadrature gives everything about the target
xq = np.linspace(-2, 2, 1601); dxq = xq[1] - xq[0]
p_target = np.exp(-U(xq) / kBT)
Z = p_target.sum() * dxq
p_target /= Z
cdf_target = np.cumsum(p_target) * dxq                      # cumulative distribution, for drawing exact samples
P_R = p_target[xq > 0].sum() * dxq                          # population of the right well
dF_exact = -np.log(P_R / (1 - P_R))                         # (F_R - F_L) / k_BT

# overdamped Langevin dynamics with friction 1, started in the left well
rng = np.random.default_rng(1)
dt, n_steps = 0.002, 100_000
x_traj = np.empty(n_steps); x = -1.0
for s, xi in enumerate(rng.standard_normal(n_steps)):
    x += -(4 * x * (x**2 - 1) + 0.06) * dt + np.sqrt(2 * kBT * dt) * xi
    x_traj[s] = x
k_kramers = np.sqrt(8) * 2 / (2 * np.pi) * np.exp(-(U(0.0) - U(-1.0)) / kBT)     # Kramers rate of Lecture 6.4, high friction
x_indep = np.interp(rng.uniform(size=300), cdf_target, xq)                        # 300 independent samples of the target

print(f"free energy F / k_BT = -ln Z = {-np.log(Z):.3f}")
print(f"population of the right well P_R = {P_R:.3f}    (F_R - F_L) / k_BT = {dF_exact:.3f}")
print(f"trajectory of length {n_steps * dt:.0f}: largest x = {x_traj.max():.2f}; Kramers: one escape from the left well per {1 / k_kramers:.0f} time units")
```

```{code-cell} python
:tags: [hide-input]
# fig: nf_problem
# The tilted double well, a Langevin trajectory that never leaves its well, and independent samples of the target
fig, ax = plt.subplots(1, 3, figsize=(9.6, 3.4), gridspec_kw={"width_ratios": [1, 1.1, 1.1]})
ax[0].plot(xq, U(xq) / kBT, color="k", lw=1.6)
ax[0].fill_between(xq, 4.2 * p_target, color=TEAL, alpha=0.35, lw=0)
ax[0].text(-1.0, 8.3, f"{1 - P_R:.0%}", color=TEAL, ha="center", fontsize=11)
ax[0].text(1.0, 3.3, f"{P_R:.0%}", color=TEAL, ha="center", fontsize=11)
ax[0].text(0.0, 11.0, r"$10\,k_BT$", ha="center", fontsize=11)
ax[0].set(xlabel="$x$", ylabel=r"$U(x)/k_BT$", xlim=(-1.8, 1.8), ylim=(-1, 16))

ax[1].plot((np.arange(n_steps) + 1)[::50] * dt, x_traj[::50], color=CARDINAL, lw=0.7)
ax[1].axhline(0, color=GRAY, lw=0.8, ls=":")
ax[1].text(100, 1.25, "Langevin trajectory", color=CARDINAL, ha="center", fontsize=11)
ax[1].set(xlabel="time", ylabel="$x$", ylim=(-1.8, 1.8))

ax[2].plot(np.arange(300), x_indep, "o", color=TEAL, ms=3)
ax[2].axhline(0, color=GRAY, lw=0.8, ls=":")
ax[2].text(150, 0.22, "independent samples", color=TEAL, ha="center", fontsize=11)
ax[2].set(xlabel="sample number", ylim=(-1.8, 1.8))
ax[2].set_yticklabels([])
fig.tight_layout()
plt.show()
```

Fig. Left: the tilted double well and its Boltzmann distribution, with the populations of the two wells. Middle: a Langevin trajectory of 100 000 steps, started in the left well. Right: 300 independent samples of the Boltzmann distribution.

- **The trajectory never crosses.** One escape from the left well takes about 45 000 time units on average, and many crossings are needed before the two populations are known.
- **Independent samples show both wells at once,** in the ratio 76 to 24. With 300 of them the populations are known to a few percent.
- **A generator has to produce the samples on the right without the trajectory in the middle.** The numbers printed above, from quadrature, are what it must reproduce.

A **generative model** removes the trajectory. Draw a number $z$ from a Gaussian, which costs nothing, and pass it through a map, $x = g_\theta(z)$. Every sample is independent of the last one. The whole difficulty has moved into finding the map, whose parameters $\theta$ are fitted by optimization.

The lecture answers three questions.

- **How can a map from noise have a density that is known?** By being invertible. The density then follows from the change of variables.
- **How is the map trained to produce the Boltzmann distribution?** By minimizing the variational free energy, by fitting configurations from simulations, or both, with importance weights for what is left.
- **How is a flexible map built in many dimensions?** As the solution of a differential equation with a learned velocity field, trained by regression.

### A map with a known density

Let $z$ be a standard normal number with the density $\mathcal N(z)$, and let $x = g(z)$ with $g$ increasing. The probability of an interval is the same whether it is labeled by $z$ or by $x$, so $q(x)\,dx = \mathcal N(z)\,dz$.

:::{important} **Change of variables**

$$
q(x) = \frac{\mathcal N(z)}{g'(z)}
\qquad\qquad
z = g^{-1}(x)
$$

$$
\ln q(\mathbf x) = \ln\mathcal N(\mathbf z) - \ln\left|\det\frac{\partial\mathbf g}{\partial\mathbf z}\right|
\qquad\qquad
\mathbf z = \mathbf g^{-1}(\mathbf x)
$$

- $\mathcal N$: the density of the noise, a standard normal distribution.
- $g$: an invertible map from noise to configurations. $q$: the density of the configurations it produces.
- First equation: one dimension. Second: $d$ dimensions, where the slope becomes the **Jacobian determinant**, the factor by which the map changes a volume.
- Where the map stretches, $g' > 1$, the density is diluted. Where it compresses, the density piles up.
- This is the rule of [Lecture 1.2](../1_stats/Random_Variables.md) for the distribution of a function of a random variable.
:::

A **normalizing flow** is a family of invertible maps $g_\theta$ that is flexible enough to bend a Gaussian into a complicated distribution, and built so that the Jacobian determinant is cheap. Such a model has two properties that few models of a distribution in many dimensions have together: it is **sampled** in one step, and its density $q_\theta(x)$ is **evaluated** exactly, with its normalization.

:::{tip} **Going further: maps whose Jacobian is cheap**
:class: dropdown

A general determinant of a $d \times d$ matrix costs $d^3$ operations. Flows are built from maps for which it costs $d$.

**Step 1: compose simple maps.** For $\mathbf g = \mathbf g_L \circ \dots \circ \mathbf g_1$ the Jacobian is a product of matrices, so the logarithms of the determinants add:

$$
\ln\left|\det\frac{\partial\mathbf g}{\partial\mathbf z}\right| = \sum_{l=1}^{L}\ln\left|\det\frac{\partial\mathbf g_l}{\partial\mathbf h_{l-1}}\right|
\qquad\qquad \mathbf h_l = \mathbf g_l(\mathbf h_{l-1})
$$

**Step 2: a coupling layer.** Divide the coordinates into two groups, A and B. Leave A as it is, and stretch and shift every coordinate of B by amounts that depend on A:

$$
\mathbf x_{\rm A} = \mathbf h_{\rm A}
\qquad\qquad
\mathbf x_{\rm B} = \mathbf h_{\rm B}\odot e^{\mathbf s(\mathbf h_{\rm A})} + \mathbf t(\mathbf h_{\rm A})
$$

**Step 3: its Jacobian is triangular,** because $\mathbf x_{\rm A}$ does not depend on $\mathbf h_{\rm B}$. The determinant of a triangular matrix is the product of its diagonal:

$$
\ln\left|\det\frac{\partial\mathbf x}{\partial\mathbf h}\right| = \sum_{i\in{\rm B}}s_i(\mathbf h_{\rm A})
$$

- The layer is inverted in closed form, $\mathbf h_{\rm B} = (\mathbf x_{\rm B} - \mathbf t)\odot e^{-\mathbf s}$, whatever the functions $\mathbf s$ and $\mathbf t$ are. They can be neural networks of any kind.
- One layer leaves half of the coordinates untouched. The next layer exchanges the roles of A and B, and a stack of them moves everything.
- For molecules the energy does not change when the molecule is translated, rotated or its identical atoms are exchanged. The density of the flow should have the same symmetries, as the descriptors of [Appendix B6](06_coarse_graining.md) had.
:::

:::{note} **Example: the entropy that a map adds**

The noise is stretched and shifted by the map $x = \mu + s\,z$. Find the density of $x$ and its entropy.

**Solution.** The inverse is $z = (x - \mu)/s$ and the slope is $g' = s$:

$$
q(x) = \frac{1}{s}\,\mathcal N\Big(\frac{x - \mu}{s}\Big) = \frac{1}{\sqrt{2\pi s^2}}\,e^{-(x-\mu)^2/2s^2}
$$

a Gaussian of width $s$. Its entropy is the average of $-\ln q = -\ln\mathcal N(z) + \ln g'(z)$ over the noise:

$$
\frac{S[q]}{k_B} = \tfrac12\ln(2\pi e) + \ln s
$$

The first term is the entropy of the noise. The second is the logarithm of the stretching. This holds for every flow: **the map adds the average of $\ln g'$ to the entropy of the noise.**
:::

In one dimension an increasing map is easy to write down. The one used in this lecture is a straight line plus $K = 3$ smooth steps,

$$
x = g_\theta(z) = a + b\,z + \sum_{k=1}^{K}c_k\tanh\Big(\frac{z - d_k}{e_k}\Big)
\qquad\qquad b,\ c_k,\ e_k > 0
$$

with $2 + 3K = 11$ parameters. A step moves all the noise above $d_k$ to the right by $2c_k$, and the slope $b$ sets the width of the pieces.

```{code-cell} python
:tags: [hide-input]
K = 3                                                        # number of tanh steps

def flow(z, theta):
    """The map x = g(z) and ln g'(z): a line plus K smooth steps. Positive parameters are stored as logarithms."""
    a, b = theta[0], np.exp(theta[1])
    c, d, e = np.exp(theta[2:2 + K]), theta[2 + K:2 + 2 * K], np.exp(theta[2 + 2 * K:])
    steps = np.tanh((z[:, None] - d) / e)
    return a + b * z + steps @ c, np.log(b + (1 - steps**2) @ (c / e))

def start(center, width, step=0.01):
    """Starting parameters: the Gaussian N(center, width^2) plus K steps of height `step` at z = -1, 0, 1."""
    return np.concatenate([[center, np.log(width)], np.log([step] * K), [-1.0, 0.0, 1.0], np.log([0.5] * K)])

box = [(-5, 5)] * (2 + 3 * K)                                # limits for the optimizer: no absurdly sharp or tall steps

z_table = np.linspace(-8, 8, 4001)
def log_q(x, theta):
    """ln q(x) of the flow: invert the increasing map by table lookup, then change variables."""
    x_table, log_slope = flow(z_table, theta)
    return norm.logpdf(np.interp(x, x_table, z_table)) - np.interp(x, x_table, log_slope)
```

Before any training, one step set by hand shows how a flow makes two peaks out of one. Put a sharp step at $d = \Phi^{-1}(1 - P_R)$, where $\Phi$ is the cumulative distribution of the standard normal. The fraction $1 - P_R$ of the noise lies below the step and lands in the left well, and the rest is thrown across the barrier.

```{code-cell} python
:tags: [hide-input]
# fig: nf_flow
# A flow built by hand: Gaussian noise, the map with one sharp step, and the density it produces
d_hand = norm.ppf(1 - P_R)
theta_hand = np.concatenate([[0.0, np.log(0.11)], np.log([1.0, 1e-6, 1e-6]), [d_hand, -3.0, 3.0], np.log([0.04, 0.5, 0.5])])
zz = np.linspace(-3.5, 3.5, 1401)
x_map, _ = flow(zz, theta_hand)
x_s, _ = flow(np.random.default_rng(0).standard_normal(40000), theta_hand)

fig, ax = plt.subplots(1, 3, figsize=(9.6, 3.4))
ax[0].plot(zz, norm.pdf(zz), color="k", lw=1.4)
ax[0].fill_between(zz, norm.pdf(zz), where=zz < d_hand, color=TEAL, alpha=0.45, lw=0)
ax[0].fill_between(zz, norm.pdf(zz), where=zz >= d_hand, color=ORANGE, alpha=0.55, lw=0)
ax[0].text(-1.9, 0.33, f"{1 - P_R:.0%}", color=TEAL, fontsize=11, ha="center")
ax[0].text(2.0, 0.2, f"{P_R:.0%}", color=ORANGE, fontsize=11, ha="center")
ax[0].set(xlabel="noise $z$", ylabel=r"$\mathcal{N}(z)$", ylim=(0, 0.45))

ax[1].plot(zz[zz < d_hand], x_map[zz < d_hand], color=TEAL, lw=2.2)
ax[1].plot(zz[zz >= d_hand], x_map[zz >= d_hand], color=ORANGE, lw=2.2)
ax[1].text(-3.3, -0.55, "gentle slope:\ndensity piles up", fontsize=10, ha="left")
ax[1].text(0.95, -0.2, "steep step:\ndensity is\ndiluted", fontsize=10, ha="left")
ax[1].set(xlabel="noise $z$", ylabel=r"$x = g_\theta(z)$")

xs = np.linspace(-1.8, 1.8, 721)
ax[2].fill_between(xq, p_target, color=GRAY, alpha=0.35, lw=0)
ax[2].hist(x_s, bins=120, range=(-1.8, 1.8), density=True, histtype="step", color=CARDINAL, lw=0.9)
ax[2].plot(xs, np.exp(log_q(xs, theta_hand)), color="k", lw=1.3)
ax[2].text(0.0, 4.6, "target (gray)\nsamples (red)\n" + r"$\mathcal{N}(z)/g'(z)$ (black)", fontsize=10, ha="center")
ax[2].set(xlabel="$x$", ylabel="density", xlim=(-1.8, 1.8), ylim=(0, 6.3))
fig.tight_layout()
plt.show()
```

Fig. A flow with one sharp step, set by hand. Left: the noise, divided at the position of the step. Middle: the map. Right: the density of the samples, as a histogram of 40 000 samples (red) and from the change of variables (black), with the target (gray).

- **The formula and the histogram agree.** The density of the samples is known without counting them.
- **The populations are right,** because the step was placed with the answer in hand.
- **The shapes are wrong.** Each peak is a piece of a Gaussian, and the real wells are not. Training has to find the eleven parameters without being told the answer.


### Training by energy

A **Boltzmann generator** is a normalizing flow trained to turn Gaussian noise into the Boltzmann distribution of a given energy function. Its density $q_\theta$ is a trial distribution, so the Gibbs-Bogoliubov inequality of [Appendix B5](05_variational.md) applies to it. For a flow both terms of the variational free energy are averages over the noise.

:::{important} **Variational free energy of a flow**

$$
\beta F[q_\theta] = \Big\langle\beta U\big(g_\theta(z)\big) - \ln g_\theta'(z)\Big\rangle_z - \tfrac12\ln(2\pi e) \;\ge\; \beta F
$$

- $\langle\dots\rangle_z$: an average over Gaussian noise. In practice it is a batch of random numbers.
- First term: the mean energy of the generated configurations.
- Second and third term: minus the entropy of the generator, the entropy of the noise plus the mean logarithm of the stretching.
- The gap is $F[q_\theta] - F = k_BT\,D(q_\theta\,\|\,p)$, the relative entropy to the Boltzmann distribution.
- Minimizing over $\theta$ is **training by energy**. It needs no data: only the energy function, evaluated at the generator's own samples.
:::

:::{tip} **Going further: the free energy of a flow and its gradient**
:class: dropdown

**Step 1: the entropy.** Change the variable of integration from $x$ to $z$, with $q(x)\,dx = \mathcal N(z)\,dz$ and $\ln q(x) = \ln\mathcal N(z) - \ln g'(z)$:

$$
\begin{aligned}
\frac{S[q]}{k_B} &= -\int q(x)\ln q(x)\,dx = -\int\mathcal N(z)\big[\ln\mathcal N(z) - \ln g'(z)\big]\,dz \\
&= \tfrac12\ln(2\pi e) + \langle\ln g'\rangle_z
\end{aligned}
$$

**Step 2: the energy** by the same change of variable, $\langle U\rangle_q = \langle U(g(z))\rangle_z$. Then $\beta F[q] = \beta\langle U\rangle_q - S[q]/k_B$ is the equation of the box.

**Step 3: the gradient.** The noise does not depend on the parameters, so the derivative goes inside the average:

$$
\frac{\partial\,\beta F[q_\theta]}{\partial\theta} = \Big\langle\beta\,U'\big(g_\theta(z)\big)\,\frac{\partial g_\theta(z)}{\partial\theta} - \frac{\partial\ln g_\theta'(z)}{\partial\theta}\Big\rangle_z
$$

- The first term is minus the force on each generated configuration times the displacement of that configuration when the parameter changes. **Training by energy moves the samples along the forces.**
- The second term resists compression. Without it every sample would end at the bottom of a well.
- Writing a sample as a function of noise, so that a gradient can pass through it, is the device that trained the variational autoencoder of Appendix B5.
- The partition function is never needed. It is what the minimum of $F[q_\theta]$ estimates.
:::

```{code-cell} python
:tags: [hide-input]
z_batch = norm.ppf((np.arange(2000) + 0.5) / 2000)           # a fixed batch of noise, spread evenly over the Gaussian

def free_energy(theta, potential=U, kT=kBT):
    """Variational free energy F[q] / k_BT of the flow: mean energy minus entropy."""
    x, log_slope = flow(z_batch, theta)
    return np.mean(potential(x) / kT - log_slope) - 0.5 * np.log(2 * np.pi * np.e)

fit_right = minimize(free_energy, start(+1.0, 0.2), method="L-BFGS-B", bounds=box)    # start as a narrow Gaussian in the right well
fit_left = minimize(free_energy, start(-1.0, 0.2), method="L-BFGS-B", bounds=box)     # start in the left well

print(f"exact free energy               F / k_BT = {-np.log(Z):.3f}")
for name, fit, P in (("right", fit_right, P_R), ("left", fit_left, 1 - P_R)):
    in_right = np.mean(flow(z_batch, fit.x)[0] > 0)
    print(f"trained by energy, start {name:5s}: F[q] / k_BT = {fit.fun:.3f}   excess = {fit.fun + np.log(Z):.3f}"
          f"   samples in the right well: {in_right:.0%}   -ln P_{name} = {-np.log(P):.3f}")
```

Neither run found the free energy. Each generator ended with all of its samples in the well where it started. The excess free energy is not a rough number: it equals $-\ln P_{\rm well}$ to three decimal places.

:::{note} **Example: the free energy of a collapsed generator**

A generator reproduces the Boltzmann distribution inside one well perfectly and puts no sample in the other. The population of its well is $P$. Find its variational free energy.

**Solution.** The density of the generator is $q = p/P$ inside the well and zero outside. The relative entropy is

$$
D(q\,\|\,p) = \int q\ln\frac{q}{p}\,dx = \ln\frac1P
\qquad\Longrightarrow\qquad
F[q] = F - k_BT\ln P
$$

For the right well, $P_R = 0.24$ gives an excess of $1.44\,k_BT$. For the left well, $P_L = 0.76$ gives $0.27\,k_BT$. The value $F - k_BT\ln P$ is the free energy of the well by itself, so each run has found the free energy of one state.
:::

### Training by example

If configurations of the target are available, the flow is fitted to them as any density model is fitted to data, by maximum likelihood. This is possible because a flow has an exact $\ln q_\theta(x)$.

:::{important} **Maximum likelihood for a flow**

$$
-\big\langle\ln q_\theta(x)\big\rangle_{\rm data} = D\big(p_{\rm data}\,\|\,q_\theta\big) + \frac{S[p_{\rm data}]}{k_B}
$$

$$
\ln q_\theta(x) = \ln\mathcal N\big(g_\theta^{-1}(x)\big) - \ln g_\theta'\big(g_\theta^{-1}(x)\big)
$$

- First equation, left side: minus the log-likelihood per example, which is minimized over $\theta$.
- It is the relative entropy in the other direction, from the data to the model, plus a constant.
- Second equation: the density of the flow at a data point, from the change of variables.
- Training by example runs the map backward, from configurations to noise, and asks that the result look Gaussian.
- This direction is **mass-covering** (Appendix B5): the model must put density wherever the data are.
:::

There is an objection. Equilibrium configurations from every well are what could not be had. What can be had are short simulations started in each known state. Each explores its own well and never crosses, so together they show where the wells are and say nothing about their populations. The cell imitates this with 1000 examples from each well: a data set of 50 to 50 for a system whose populations are 76 to 24.

```{code-cell} python
:tags: [hide-input]
rng = np.random.default_rng(0)
u_left, u_right = rng.uniform(0, 1 - P_R, 1000), rng.uniform(1 - P_R, 1, 1000)
examples = np.interp(np.concatenate([u_left, u_right]), cdf_target, xq)    # two "short simulations", one in each well

minus_log_likelihood = lambda theta: -np.mean(log_q(examples, theta))
fits = [minimize(minus_log_likelihood, start(0.0, width, step=0.3), method="L-BFGS-B", bounds=box) for width in (0.3, 0.5, 1.0)]
fit_example = min(fits, key=lambda fit: fit.fun)             # the optimizer finds local optima: keep the best of three starts
fit_both = minimize(free_energy, fit_example.x, method="L-BFGS-B", bounds=box)        # then train by energy from there

print("log-likelihood per example from the three starts:", np.round([-fit.fun for fit in fits], 3))
print(f"examples: {np.mean(examples > 0):.1%} in the right well    equilibrium: {P_R:.1%}")
for name, theta in (("by example", fit_example.x), ("by example, then by energy", fit_both.x)):
    print(f"trained {name:27s}: excess free energy = {free_energy(theta) + np.log(Z):.3f} k_BT"
          f"   samples in the right well: {np.mean(flow(z_batch, theta)[0] > 0):.1%}")
```

```{code-cell} python
:tags: [hide-input]
# fig: nf_training
# Four ways to train the same flow: by energy from either well, by example, and by example followed by energy
panels = (("by energy,\nstart right", fit_right.x, CARDINAL), ("by energy,\nstart left", fit_left.x, CARDINAL),
          ("by example", fit_example.x, ORANGE), ("by example,\nthen by energy", fit_both.x, TEAL))
xs = np.linspace(-1.8, 1.8, 1441)
fig, ax = plt.subplots(1, 4, figsize=(9.6, 3.0), sharey=True)
for a, (name, theta, color) in zip(ax, panels):
    a.fill_between(xq, p_target, color=GRAY, alpha=0.35, lw=0)
    a.plot(xs, np.exp(log_q(xs, theta)), color=color, lw=1.5)
    a.text(0.0, 5.05, name, ha="center", va="top", fontsize=10.5, color=color)
    a.text(0.0, 3.5, f"excess\n${free_energy(theta) + np.log(Z):.2f}\\,k_BT$", ha="center", va="top", fontsize=10.5)
    a.set(xlabel="$x$", xlim=(-1.8, 1.8), ylim=(0, 5.2))
ax[0].set_ylabel("density")
fig.tight_layout()
plt.show()
```

Fig. The density of the trained flow (line) against the target (gray) for four ways of training, with the excess of the variational free energy over the exact one.

- **By energy alone:** one well, perfectly, and nothing of the other.
- **By example:** both wells, with the populations of the examples, 50 to 50. The model reproduces what it was shown.
- **By example, then by energy:** the populations are repaired and the excess falls to about a hundredth of $k_BT$.
- This is the recipe of the first Boltzmann generators (Noé and coworkers, 2019). **Examples tell the generator where the states are, and the energy tells it how much of each there should be.**

Why can training by energy move a quarter of the samples across the barrier now, when it could not move any before? Look at the flow that was built by hand. Once both wells are populated, the populations are set by the position of the step. Sliding the step moves probability from one well to the other without putting more samples on the barrier.

The limits on the parameters matter for training by example. Without them the likelihood grows without bound when an infinitely sharp step is placed on a single data point. This is overfitting, and the limits are the crudest form of the priors of [Appendix B1](01_bayes_maxent.md).

### Mode collapse is the rare-event problem

Why does training by energy fail? The generator learns about $U$ only where it puts samples. To discover the second well it has to move some probability there, and every map on the way puts samples on the barrier, where the energy term costs more than anything gained. The signal that a second well exists is smaller by the factor $e^{-\beta\Delta U}$ that makes barrier crossing rare in dynamics ([Lecture 6.4](../6_kinetics/04_rates.md)). This is the **mode-seeking** behavior of $D(q\,\|\,p)$ from Appendix B5. For a target with several states it is called **mode collapse**.

The height of the barrier decides whether it happens. The cell repeats the training by energy at a series of temperatures, with the tilt kept at $1.2\,k_BT$ and with starts of three widths in the right well.

```{code-cell} python
:tags: [hide-input]
barriers = np.array([2, 3, 4, 5, 6, 7, 8, 9, 10, 12])                    # barrier height in units of k_BT
widths = (0.1, 0.2, 0.3)                                                  # three starting widths, all in the right well
excess, one_well = [], []
for b in barriers:
    kT = 1 / b
    potential = lambda x: U(x, tilt=0.6 * kT)
    boltz = np.exp(-potential(xq) / kT)
    fits = [minimize(free_energy, start(+1.0, w), args=(potential, kT), method="L-BFGS-B", bounds=box) for w in widths]
    excess.append([fit.fun + np.log(boltz.sum() * dxq) for fit in fits])  # F[q] - F
    P_right = boltz[xq > 0].sum() / boltz.sum()
    one_well.append([-np.log(P_right), -np.log(1 - P_right)])             # excess if all samples are in the right or in the left well
excess, one_well = np.array(excess), np.array(one_well)
print("barrier / k_BT :", barriers)
for w, row in zip(widths, excess.T):
    print(f"(F[q] - F) / k_BT, starting width {w}:", np.round(row, 2))
```

```{code-cell} python
:tags: [hide-input]
# fig: nf_collapse
# Training by energy started in the right well, from three starting widths: the excess free energy against the barrier height
fig, ax = plt.subplots(figsize=(6.4, 3.8))
ax.plot(barriers, one_well[:, 0], "--", color=CARDINAL, lw=1.5)
ax.plot(barriers, one_well[:, 1], "--", color=TEAL, lw=1.5)
ax.axhline(0, color="k", lw=1.0)
for i, (w, marker) in enumerate(zip(widths, "osD")):
    ax.plot(barriers + 0.12 * (i - 1), excess[:, i], marker, color="k", ms=5.5, mfc="none" if i else "k")
ax.text(12.3, one_well[-1, 0], r"right well only, $-\ln P_R$", color=CARDINAL, fontsize=11, va="center")
ax.text(12.3, one_well[-1, 1], r"left well only, $-\ln P_L$", color=TEAL, fontsize=11, va="center")
ax.text(12.3, 0.0, "both wells", fontsize=11, va="center")
ax.set(xlabel=r"barrier height $\Delta U / k_BT$", ylabel=r"$(F[q] - F)\,/\,k_BT$", xlim=(1.5, 12.2), ylim=(-0.12, 1.75))
fig.tight_layout()
plt.show()
```

Fig. The excess free energy of a flow trained by energy from the right well, against the barrier height. The three markers are three starting widths. The dashed lines are the values for a generator that has all of its samples in one well.

- **Every run ends near one of three levels:** both wells, the right well only, or the left well only.
- **Over a low barrier** the tail of the generator reaches the second well, and most runs find both.
- **Over a high barrier no run does.** Chemical barriers are far above the threshold seen here.
- At barriers in between, the level a run reaches depends on details of the optimizer and of the start. The trend does not.


### Importance weights

A trained generator is never perfect. Because its density is known, the error can be removed. Each sample gets a weight, the ratio of what its density should be to what it is.

:::{important} **Reweighting a generator**

$$
w(x) = \frac{e^{-\beta U(x)}}{q_\theta(x)}
\qquad\qquad
\langle A\rangle_p = \frac{\langle w\,A\rangle_q}{\langle w\rangle_q}
\qquad\qquad
Z = \langle w\rangle_q
$$

- $\langle\dots\rangle_q$: an average over samples of the generator. $\langle\dots\rangle_p$: the Boltzmann average.
- This is the importance sampling of [Lecture 4.2](../4_ising/01_MC.md) with a learned proposal.
- **The mean weight is the partition function**, which neither Metropolis sampling nor molecular dynamics gives.
- $N_{\rm eff} = \big(\sum_iw_i\big)^2/\sum_iw_i^2$: the **effective sample size**, the number of equally weighted samples that the weighted set is worth. It is $N$ for equal weights and falls toward 1 when a few samples carry everything.
:::

:::{note} **Example: the price of wrong populations**

A generator reproduces the shape of both wells and puts half of its samples in each. The populations of the target are 0.76 and 0.24. Find the weights and the effective sample size.

**Solution.** Inside a well the weight is constant, the ratio of the two populations: $w_L = 0.76/0.5 = 1.52$ and $w_R = 0.24/0.5 = 0.48$. Half of the samples have each weight, so

$$
\frac{N_{\rm eff}}{N} = \frac{\big(\tfrac12\,1.52 + \tfrac12\,0.48\big)^2}{\tfrac12\,1.52^2 + \tfrac12\,0.48^2} = \frac{1}{1.27} = 0.79
$$

The weighted samples have the right populations, and four out of five still count.
:::

```{code-cell} python
:tags: [hide-input]
def reweight(theta, n=200_000, seed=0):
    """Samples of the generator and the logarithms of their importance weights, ln w = -U / k_BT - ln q."""
    z = np.random.default_rng(seed).standard_normal(n)
    x, log_slope = flow(z, theta)
    return x, -U(x) / kBT - (norm.logpdf(z) - log_slope)

def free_energy_difference(x, w, n_blocks=20):
    """(F_R - F_L) / k_BT from weighted counts in the two wells, with an error from blocks."""
    right = x > 0
    if min(right.mean(), 1 - right.mean()) < 1e-3:                        # (almost) no samples in one well: no estimate
        return np.nan, np.nan
    blocks = [-np.log(wb[rb].sum() / wb[~rb].sum()) for wb, rb in zip(np.array_split(w, n_blocks), np.array_split(right, n_blocks))]
    return -np.log(w[right].sum() / w[~right].sum()), np.std(blocks) / np.sqrt(n_blocks)

print(f"exact:  ln Z = {np.log(Z):.4f}    (F_R - F_L) / k_BT = {dF_exact:.4f}\n")
print("generator                    N_eff / N    ln Z from <w>    F_R - F_L, raw counts    F_R - F_L, reweighted")
results = {}
for name, theta in (("energy, start right", fit_right.x), ("energy, start left", fit_left.x), ("example", fit_example.x), ("example, then energy", fit_both.x)):
    x, log_w = reweight(theta)
    w = np.exp(log_w - log_w.max())
    ess = w.sum()**2 / (w**2).sum() / len(w)
    lnZ = np.log(np.mean(np.exp(log_w)))
    raw, raw_err = free_energy_difference(x, np.ones_like(w))
    rew, rew_err = free_energy_difference(x, w)
    results[name] = (ess, lnZ, raw, raw_err, rew, rew_err)
    fmt = lambda v, e: "        none        " if np.isnan(v) else f"{v:8.3f} +- {e:.3f}    "
    print(f"{name:24s} {ess:9.3f} {lnZ:15.4f}      {fmt(raw, raw_err)}   {fmt(rew, rew_err)}")
```

```{code-cell} python
:tags: [hide-input]
# fig: nf_reweight
# Effective sample size, error of the partition function and free energy difference from four generators
names = list(results)
short = ["energy\n(right)", "energy\n(left)", "example", "both"]
colors = [CARDINAL, CARDINAL, ORANGE, TEAL]
fig, ax = plt.subplots(1, 3, figsize=(9.6, 3.5), gridspec_kw={"width_ratios": [1, 1, 0.8]})

ax[0].bar(range(4), [results[n][0] for n in names], color=colors, width=0.6)
ax[0].set(ylabel=r"$N_{\rm eff}/N$", ylim=(0, 1.12))
ax[0].set_xticks(range(4), short, fontsize=9)

ax[1].bar(range(4), [results[n][1] - np.log(Z) for n in names], color=colors, width=0.6)
ax[1].axhline(0, color="k", lw=1.0)
ax[1].axhline(np.log(P_R), color=CARDINAL, lw=1.0, ls="--")
ax[1].axhline(np.log(1 - P_R), color=CARDINAL, lw=1.0, ls=":")
ax[1].text(3.45, np.log(P_R) + 0.04, r"$\ln P_R$", ha="right", fontsize=10.5, color=CARDINAL)
ax[1].text(3.45, np.log(1 - P_R) - 0.15, r"$\ln P_L$", ha="right", fontsize=10.5, color=CARDINAL)
ax[1].set(ylabel=r"$\ln\langle w\rangle - \ln Z$", ylim=(-1.7, 0.25))
ax[1].set_xticks(range(4), short, fontsize=9)

for i, n in enumerate(names[2:]):
    ess, lnZ, raw, raw_err, rew, rew_err = results[n]
    ax[2].errorbar(i - 0.12, raw, raw_err, fmt="s", color=ORANGE, capsize=3)
    ax[2].errorbar(i + 0.12, rew, rew_err, fmt="o", color="k", capsize=3)
ax[2].axhline(dF_exact, color=TEAL, lw=1.2)
ax[2].text(-0.5, dF_exact + 0.07, "exact", color=TEAL, fontsize=10.5)
ax[2].text(0.02, 0.12, "raw counts", color=ORANGE, fontsize=10.5)
ax[2].text(-0.5, 0.82, "reweighted (black)", fontsize=10.5)
ax[2].set(ylabel=r"$(F_R - F_L)\,/\,k_BT$", xlim=(-0.6, 1.6), ylim=(-0.1, 1.45))
ax[2].set_xticks(range(2), short[2:], fontsize=9)
fig.tight_layout()
plt.show()
```

Fig. Four generators, each with 200 000 samples: trained by energy from a start in the right well and in the left well, trained by example, and trained by example and then by energy ("both"). Left: the effective sample size. Middle: the error of the partition function from the mean weight. Right: the free energy difference of the two wells from raw and from reweighted counts, for the two generators that cover both wells.

- **Reweighting removes the bias of a generator that covers every state.** The generator trained on examples puts half of its samples in each well, so its raw counts give a free energy difference near zero. Reweighted, it agrees with quadrature within the error bar, and so does $\ln Z$.
- **The price is statistical.** That generator keeps about three quarters of its samples, and the refined one nearly all. With many degrees of freedom the weights spread over orders of magnitude, and $N_{\rm eff}/N$ falls exponentially with the dimension (Problem 3). This is the main obstacle to larger systems.
- **Reweighting cannot repair a generator that misses a state.** The collapsed generators have $N_{\rm eff}/N \approx 1$, which looks perfect. Their partition function is wrong by the factor $P_{\rm well}$, and they give no free energy difference at all. A weight corrects only samples that exist.

:::{tip} **Going further: a generator is a free-energy perturbation with a map**
:class: dropdown

**Step 1: the weight as a work.** Write the weight of a sample in terms of its noise, $w = \sqrt{2\pi}\,e^{-\beta W}$, with

$$
\beta W(z) = \beta U\big(g_\theta(z)\big) - \ln g_\theta'(z) - \tfrac12z^2
$$

**Step 2: an exponential average.** From $Z = \langle w\rangle_q$,

$$
\big\langle e^{-\beta W}\big\rangle_z = \frac{Z}{\sqrt{2\pi}} = e^{-\beta\Delta F}
$$

where $\Delta F$ is the free energy difference between the target and the Gaussian reference, whose partition function is $\sqrt{2\pi}$.

**Step 3: the mean work.** By Jensen's inequality $\langle\beta W\rangle_z \ge \beta\Delta F$, and $\langle\beta W\rangle_z$ is the variational free energy of the box above, up to the constant.

- Step 2 is the Jarzynski equality of [Lecture 6.6](../6_kinetics/06_fluctuation_theorems.md) for an instantaneous switch, which is the free-energy perturbation of [Lecture 5.6](../5_fluids/06_free_energy.md). The one change: the configuration is moved by the map while the energy function is switched, and the work includes the entropy that the map supplies. Jarzynski called this targeted free-energy perturbation in 2002.
- Free-energy perturbation fails when the two ensembles do not overlap. **The map creates the overlap.** A perfect map gives every sample the same work, $W = \Delta F$.
- Training by energy minimizes the mean work. Step 3 is the second law, and the excess free energy is the dissipated work.
- The switch can also be made in many small steps with relaxation in between, with the work summed as in Lecture 6.6. Statisticians call this annealed importance sampling (Neal, 2001). Slower protocols dissipate less and give weights of lower variance.
:::

The widget is a flow with one step, trained by hand.

```{anywidget} ../widgets/flow_map.mjs
{"shift": 0, "width": 0.3, "step": 0.6, "position": 0}
```

- **Set the step to zero** and move the Gaussian into the left well (shift $-1$, width 0.11). The excess free energy is $0.28\,k_BT$, the right well is empty, and still more than 90% of the samples count after reweighting. The effective sample size cannot see a state that the generator never visits.
- **Add a step** and lower the free energy with all four sliders. The best map with one step reaches $0.16\,k_BT$ with 18% of the samples in the right well. One slope has to serve both peaks, so the map trades correct populations for better shapes. The flow of the figures has three steps and reaches $0.01\,k_BT$.
- **Move the position of the step.** It sets the populations: the noise above the step lands in the right well.
- **Make the peaks narrow** (width 0.08). The free energy rises to about $0.5\,k_BT$ and the effective sample size falls to 5%, because the tails of the wells are no longer sampled.

### Continuous flows

A deep flow is a long composition of small invertible steps. In the limit of infinitely many infinitesimal steps the composition is the solution of a differential equation. The sample starts as noise at $t = 0$ and moves with a velocity field until $t = 1$.

:::{important} **Continuous normalizing flow**

$$
\frac{dx}{dt} = v_\theta(x, t)
\qquad\qquad
\frac{\partial q}{\partial t} + \frac{\partial}{\partial x}\big(q\,v_\theta\big) = 0
$$

$$
\frac{d}{dt}\ln q(x_t, t) = -\frac{\partial v_\theta}{\partial x}
$$

- $v_\theta(x, t)$: a **velocity field**, in practice a neural network. $q(x, t)$: the density of the samples at time $t$, with $q(x, 0) = \mathcal N(x)$.
- Second equation: the continuity equation. Probability is carried along and is neither made nor lost.
- Third equation: the density along a trajectory. In $d$ dimensions the right side is minus the divergence of the velocity field.
- **Any smooth velocity field gives an invertible map,** because the trajectories of a differential equation do not cross. The inverse is the same equation run backward.
:::

:::{tip} **Going further: the density along a trajectory**
:class: dropdown

**Step 1: the continuity equation.** The samples move with the velocity $v(x, t)$, so the probability current is $q\,v$. This is the Smoluchowski equation of [Lecture 6.2](../6_kinetics/02_fokker_planck.md) without the diffusion term:

$$
\frac{\partial q}{\partial t} = -\frac{\partial}{\partial x}\big(q\,v\big) = -v\,\frac{\partial q}{\partial x} - q\,\frac{\partial v}{\partial x}
$$

**Step 2: follow a sample.** The density that a sample sees changes because time passes and because the sample moves:

$$
\frac{d}{dt}q(x_t, t) = \frac{\partial q}{\partial t} + v\,\frac{\partial q}{\partial x} = -q\,\frac{\partial v}{\partial x}
$$

**Step 3: divide by $q$ and integrate** from noise to data:

$$
\ln q(x_1, 1) = \ln\mathcal N(x_0) - \int_0^1\frac{\partial v}{\partial x}(x_t, t)\,dt
$$

- This is the change of variables for a map made of infinitesimal steps. The integral is $\ln g'$.
- **Hamiltonian dynamics has zero divergence** in phase space. The density along a trajectory is then constant, which is Liouville's theorem of [Lecture 5.4](../5_fluids/04_MD.md). A flow that is to change a density must compress and expand.
- In $d$ dimensions the divergence is the trace of the Jacobian of $\mathbf v$, which is cheaper than a determinant.
- Training such a model by maximum likelihood solves the differential equation for every example at every step of the optimizer, which is slow.
:::

### Flow matching

Flow matching trains the velocity field directly, without solving the differential equation during training. Pair every example $x_1$ with an independent noise point $x_0$ and connect the two by a straight line, traveled at constant velocity $x_1 - x_0$. Then ask the model for the velocity at a random point of the line.

:::{important} **Flow matching**

$$
\mathcal L(\theta) = \Big\langle\big|v_\theta(x_t, t) - (x_1 - x_0)\big|^2\Big\rangle
\qquad\qquad
x_t = (1 - t)\,x_0 + t\,x_1
$$

- $x_0$: Gaussian noise. $x_1$: an example from the data. $t$: uniform between 0 and 1. The average is over all three.
- The loss is a least-squares regression. Its minimum is the **mean velocity of all lines that pass through $x$ at time $t$**, $v(x, t) = \langle x_1 - x_0\rangle_{x_t = x}$.
- The flow with this velocity field carries the noise to the distribution of the data.
- Training needs no simulation of the flow and no density. Generation solves $dx/dt = v_\theta$ from $t = 0$ to 1.
:::

:::{tip} **Going further: why regression on straight lines gives the right flow**
:class: dropdown

**Step 1: least squares returns the conditional mean.** As for force matching in [Appendix B6](06_coarse_graining.md), the function that minimizes the squared deviation from a noisy target is the mean of the target at fixed input:

$$
v^*(x, t) = \big\langle x_1 - x_0\big\rangle_{x_t = x}
$$

**Step 2: the density of the points on the lines.** With independent $x_0$ and $x_1$,

$$
p_t(x) = \Big\langle\delta\big(x - (1 - t)\,x_0 - t\,x_1\big)\Big\rangle
\qquad\qquad p_0 = \mathcal N \qquad p_1 = p_{\rm data}
$$

**Step 3: its time derivative.** The time enters through the position of the point, whose velocity is $x_1 - x_0$:

$$
\frac{\partial p_t}{\partial t} = -\frac{\partial}{\partial x}\Big\langle(x_1 - x_0)\,\delta(x - x_t)\Big\rangle = -\frac{\partial}{\partial x}\Big[p_t(x)\,v^*(x, t)\Big]
$$

The last step is the definition of a conditional mean: the average of $(x_1 - x_0)$ over the pairs whose line is at $x$ equals $p_t(x)$ times the mean velocity there.

**Step 4: this is the continuity equation.** The density $p_t$ and the velocity field $v^*$ obey it, so the flow with $v^*$ turns $p_0$ into $p_1$.

- **The lines cross, and the trajectories of the flow do not.** Two lines through the same point have different velocities, and the flow takes their mean. The flow sends each noise point to its own data point, which is in general not the one it was paired with.
- **The targets are noisy.** The loss does not go to zero. What is left at the minimum is the variance of the velocities of the lines through a point, like the floor of force matching.
- **Other paths.** Curved paths with a different schedule of noise give the diffusion models of [Appendix B9](09_diffusion_models.md), which learn the same field in another form.
:::

:::{note} **Example: the velocity field at the two ends**

Find the velocity field of flow matching at $t = 0$ and at $t = 1$.

**Solution.** At $t = 0$ the point is the noise, $x_t = x_0$, and it says nothing about the example that it is paired with:

$$
v(x, 0) = \langle x_1\rangle - x
$$

Every point starts toward the mean of the data. At $t = 1$ the point is the example, $x_t = x_1$, and it says nothing about the noise, whose mean is zero:

$$
v(x, 1) = x
$$

In between, the field has to decide which well a point goes to. For the double well the mean of the data is near zero, so the noise first contracts toward the barrier top and is then divided between the wells.
:::

The cell trains a velocity field on the 2000 examples of the last section. The model is a table of velocities on a grid of $x$ and $t$ with linear interpolation, which is linear in its parameters, so the regression is solved in one step. Each example is paired with 400 noise points and times.

```{code-cell} python
:tags: [hide-input]
gx, gt = np.linspace(-3.5, 3.5, 71), np.linspace(0, 1, 41)   # the grid of the velocity table
hx, ht = gx[1] - gx[0], gt[1] - gt[0]

def hats(x, t):
    """The four grid points around (x, t) and their weights in the linear interpolation."""
    ix = np.clip(((x - gx[0]) / hx).astype(int), 0, len(gx) - 2); fx = (x - gx[0]) / hx - ix
    it = np.clip((t / ht).astype(int), 0, len(gt) - 2); ft = t / ht - it
    index = np.stack([ix * len(gt) + it, ix * len(gt) + it + 1, (ix + 1) * len(gt) + it, (ix + 1) * len(gt) + it + 1], 1)
    weight = np.stack([(1 - fx) * (1 - ft), (1 - fx) * ft, fx * (1 - ft), fx * ft], 1)
    return index, weight, ix, it, ft

rng = np.random.default_rng(1)
x1 = np.repeat(examples, 400)
x0, t = rng.standard_normal(x1.size), rng.uniform(0, 1, x1.size)
xt, velocity = (1 - t) * x0 + t * x1, x1 - x0                # a point on each line, and the velocity of the line
keep = (xt > gx[0]) & (xt < gx[-1])
index, weight, *_ = hats(xt[keep], t[keep])
n_par = len(gx) * len(gt)
A, b = np.zeros((n_par, n_par)), np.zeros(n_par)             # normal equations of the least-squares fit
for i in range(4):
    np.add.at(b, index[:, i], weight[:, i] * velocity[keep])
    for j in range(4): np.add.at(A, (index[:, i], index[:, j]), weight[:, i] * weight[:, j])
table = np.linalg.solve(A + 1e-3 * np.eye(n_par), b).reshape(len(gx), len(gt))
residual = np.mean((np.einsum("ij,ij->i", weight, table.ravel()[index]) - velocity[keep])**2)

def v_model(x, t):
    """The learned velocity and its derivative with respect to x."""
    index, weight, ix, it, ft = hats(np.clip(x, gx[0], gx[-1]), np.full_like(x, t))
    slope = ((table[ix + 1, it] - table[ix, it]) * (1 - ft) + (table[ix + 1, it + 1] - table[ix, it + 1]) * ft) / hx
    return np.einsum("ij,ij->i", weight, table.ravel()[index]), slope

def generate(z, n_steps=200):
    """Solve dx/dt = v from t = 0 to 1 by the midpoint rule. Returns the samples, ln q and the trajectories."""
    x, log_q_flow, h, path = z.copy(), norm.logpdf(z), 1 / n_steps, [z.copy()]
    for s in range(n_steps):
        x_mid = x + 0.5 * h * v_model(x, s * h)[0]
        v, slope = v_model(x_mid, (s + 0.5) * h)
        x = x + h * v; log_q_flow = log_q_flow - h * slope; path.append(x.copy())
    return x, log_q_flow, np.array(path)

z_fm = np.random.default_rng(5).standard_normal(100_000)
x_fm, log_q_fm, path_fm = generate(z_fm)
log_w = -U(x_fm) / kBT - log_q_fm
w_fm = np.exp(log_w - log_w.max())
print(f"{n_par} parameters, {keep.sum()} lines; loss at the minimum {residual:.2f}, variance of the velocities {velocity.var():.2f}")
print(f"velocity at t = 0 for x = -1, 0, 1: {np.round(v_model(np.array([-1.0, 0.0, 1.0]), 0.0)[0], 2)}   mean of the examples: {examples.mean():.2f}")
print(f"generated samples: {np.mean(x_fm > 0):.1%} in the right well, {np.mean(np.abs(x_fm) < 0.4):.2%} on the barrier; width of the left peak {x_fm[x_fm < 0].std():.3f} (examples {examples[examples < 0].std():.3f})")
print(f"reweighted: N_eff / N = {w_fm.sum()**2 / (w_fm**2).sum() / len(w_fm):.2f}   ln Z = {np.log(np.mean(np.exp(log_w))):.3f} (exact {np.log(Z):.3f})"
      f"   P_R = {w_fm[x_fm > 0].sum() / w_fm.sum():.3f} (exact {P_R:.3f})")
```

```{code-cell} python
:tags: [hide-input]
# fig: nf_flow_matching
# Flow matching for the double well: the straight lines of the training set, the trajectories of the learned flow, and the samples
fig, ax = plt.subplots(1, 3, figsize=(9.6, 3.5))
pick = np.random.default_rng(3).choice(x1.size, 70, replace=False)
for i in pick: ax[0].plot([0, 1], [x0[i], x1[i]], color=GRAY, lw=0.6)
ax[0].text(0.5, 2.6, "training: straight lines\nbetween random pairs", ha="center", va="top", fontsize=10.5)
ax[0].set(xlabel="$t$", ylabel="$x$", ylim=(-2.8, 2.8))

t_axis = np.linspace(0, 1, path_fm.shape[0])
order = np.argsort(z_fm[:70])
for i in order: ax[1].plot(t_axis, path_fm[:, i], color=TEAL if path_fm[-1, i] < 0 else ORANGE, lw=0.7)
ax[1].text(0.5, 2.6, "generation: trajectories\nof the learned flow", ha="center", va="top", fontsize=10.5)
ax[1].set(xlabel="$t$", ylim=(-2.8, 2.8))
ax[1].set_yticklabels([])

ax[2].fill_between(xq, p_target, color=GRAY, alpha=0.35, lw=0)
ax[2].hist(x_fm, bins=120, range=(-1.8, 1.8), density=True, histtype="step", color=ORANGE, lw=1.0)
ax[2].hist(x_fm, bins=120, range=(-1.8, 1.8), weights=w_fm, density=True, histtype="step", color="k", lw=1.0)
ax[2].text(0.0, 3.4, "target (gray)\ngenerated (orange)\nreweighted (black)", ha="center", fontsize=10)
ax[2].set(xlabel="$x$", ylabel="density", xlim=(-1.8, 1.8), ylim=(0, 4.6))
fig.tight_layout()
plt.show()
```

Fig. Flow matching for the double well. Left: 70 of the straight lines between noise at $t = 0$ and examples at $t = 1$ that make up the training set. Middle: 70 trajectories of the learned flow, colored by the well they end in. Right: the density of 100 000 generated samples before and after reweighting, with the target.

- **The lines cross and the trajectories do not.** The learned flow sorts the noise: points below a threshold go to the left well and points above it to the right.
- **The trajectories first converge and then divide,** as the example above predicts. The decision between the wells is made around $t = 0.5$.
- **The generator reproduces its examples,** half in each well, with almost no sample on the barrier. It was trained by example, so its populations are those of the data.
- **Its density is known** from the divergence of the velocity field, so the samples can be reweighted. The populations and $\ln Z$ then agree with quadrature.

#### From this toy to current models

- **Coupling flows** made exact densities practical in many dimensions (2017). The first Boltzmann generators (2019) used them, trained by example and by energy, to sample small proteins in internal coordinates.
- **Equivariant flows** (2020) build the symmetries of a molecule under rotation and exchange of identical atoms into the map.
- **Continuous flows** (2018) replaced the stack of layers by a differential equation, and **flow matching** (2023) made their training a regression. Stochastic interpolants and rectified flows are closely related constructions.
- **Transferable Boltzmann generators** (2024) are trained by flow matching on simulations of some small peptides and applied to others, with reweighting to the Boltzmann distribution.
- **Ensembles of proteins.** AlphaFlow (2024) retrains a structure predictor by flow matching, so that it generates an ensemble of conformations for a sequence. [Appendix B9](09_diffusion_models.md) returns to these models.

#### What to ask of a generated ensemble

Samples from a learned model are Boltzmann distributed only if something made them so: equilibrium training data, a training term with the energy, or importance weights.

- **Was it trained on equilibrium samples,** and of which force field and temperature? A model inherits every error of its data, including the states that the simulations never reached.
- **Can its density be evaluated,** so that the samples can be reweighted? What is the effective sample size?
- **Are the populations of known states right,** or only their locations? The collapsed generators above put every sample in a real minimum and were still wrong.
- **Does it find states that are absent from its training set?** A model trained by example alone has no reason to.

### Summary

```{list-table}
:header-rows: 1
:widths: 22 38 40

* - Idea
  - Equation
  - Meaning
* - Change of variables
  - $q(x) = \mathcal N(z)/g'(z)$
  - an invertible map of noise has a density that is known exactly
* - Training by energy
  - $\beta F[q_\theta] = \langle\beta U(g_\theta(z)) - \ln g_\theta'(z)\rangle_z - \tfrac12\ln(2\pi e)$
  - variational free energy; needs only the energy function
* - Training by example
  - $-\langle\ln q_\theta\rangle_{\rm data} \to \min$
  - maximum likelihood; needs configurations of every state
* - Mode collapse
  - $F[q] = F - k_BT\ln P_{\rm well}$
  - training by energy finds the states where it starts
* - Importance weights
  - $w = e^{-\beta U}/q_\theta$, $Z = \langle w\rangle_q$
  - exact averages and $Z$ from an imperfect generator that covers every state
* - Continuous flow
  - $d\ln q/dt = -\partial v_\theta/\partial x$
  - a velocity field moves the samples; any smooth field is invertible
* - Flow matching
  - $\langle\lvert v_\theta(x_t, t) - (x_1 - x_0)\rvert^2\rangle \to \min$
  - the velocity field by regression on straight lines from noise to data
```

Further reading: F. Noé, S. Olsson, J. Köhler and H. Wu, Science **365**, eaaw1147 (2019); D. J. Rezende and S. Mohamed, *Variational inference with normalizing flows*, Proc. ICML (2015); L. Dinh, J. Sohl-Dickstein and S. Bengio, *Density estimation using Real NVP*, ICLR (2017); G. Papamakarios and coworkers, J. Mach. Learn. Res. **22**, 57 (2021); M. S. Albergo, G. Kanwar and P. E. Shanahan, Phys. Rev. D **100**, 034515 (2019); C. Jarzynski, Phys. Rev. E **65**, 046122 (2002); P. Wirnsberger and coworkers, J. Chem. Phys. **153**, 144112 (2020); R. M. Neal, Stat. Comput. **11**, 125 (2001); R. T. Q. Chen, Y. Rubanova, J. Bettencourt and D. Duvenaud, *Neural ordinary differential equations*, NeurIPS (2018); W. Grathwohl and coworkers, *FFJORD*, ICLR (2019); J. Köhler, L. Klein and F. Noé, *Equivariant flows*, Proc. ICML (2020); Y. Lipman and coworkers, *Flow matching for generative modeling*, ICLR (2023); M. S. Albergo and E. Vanden-Eijnden, *Building normalizing flows with stochastic interpolants*, ICLR (2023); X. Liu, C. Gong and Q. Liu, *Flow straight and fast*, ICLR (2023); L. Klein and F. Noé, *Transferable Boltzmann generators*, NeurIPS (2024); B. Jing, B. Berger and T. Jaakkola, *AlphaFold meets flow matching for generating protein ensembles*, Proc. ICML (2024).

A flow carries noise to data along a deterministic path. [Appendix B9](09_diffusion_models.md) does the same with a stochastic one: a diffusion model adds noise to the data by Langevin dynamics and generates by running the dynamics backward in time.

### Problems

Problems 1 to 5 come with worked solutions. Problems 6 to 8 are for class and homework, without solutions.

#### Problem 1: An exponential map

Gaussian noise is passed through the map $x = e^z$.

(a) Find the density of $x$. (b) Find its entropy. (c) Where is the maximum of the density, and where is its median?

:::{admonition} **Solution**
:class: dropdown solution

**(a)** The inverse is $z = \ln x$ and the slope is $g'(z) = e^z = x$, so for $x > 0$

$$
q(x) = \frac{\mathcal N(\ln x)}{x} = \frac{1}{x\sqrt{2\pi}}\,e^{-(\ln x)^2/2}
$$

This is the log-normal distribution.

**(b)** The map adds the mean of $\ln g'(z) = z$ to the entropy of the noise, and the mean of $z$ is zero:

$$
\frac{S[q]}{k_B} = \tfrac12\ln(2\pi e) + \langle z\rangle = \tfrac12\ln(2\pi e)
$$

The entropy is that of the noise, although the shape is different. The map stretches the upper half of the noise and compresses the lower half by the same factor on a logarithmic scale.

**(c)** The maximum of $\ln q = -\tfrac12(\ln x)^2 - \ln x + \text{const}$ is where $-(\ln x)/x - 1/x = 0$, at $x = e^{-1} = 0.37$. The median is the image of the median of the noise, $g(0) = 1$. An increasing map carries quantiles to quantiles. It does not carry the maximum of the density to the maximum, because the density also contains the slope.
:::

#### Problem 2: A Boltzmann generator with two parameters

A particle is in the harmonic well $U = \tfrac12\kappa(x - x^*)^2$. The generator is the map $x = \mu + s\,z$.

(a) Evaluate the variational free energy and minimize it. Show that the minimum is the exact free energy. (b) Find the excess free energy of a generator with the right $\mu$ and a width that is wrong by the factor $\lambda$, and evaluate it for $\lambda = 0.9$ and $\lambda = 0.5$.

:::{admonition} **Solution**
:class: dropdown solution

**(a)** With $\langle z\rangle = 0$, $\langle z^2\rangle = 1$ and $\ln g' = \ln s$,

$$
\beta F[q] = \tfrac12\beta\kappa\big[(\mu - x^*)^2 + s^2\big] - \ln s - \tfrac12\ln(2\pi e)
$$

The derivative with respect to $\mu$ vanishes at $\mu = x^*$. The derivative with respect to $s$ is $\beta\kappa\,s - 1/s$, which vanishes at $s^2 = k_BT/\kappa$, the equipartition value. At the minimum

$$
\beta F[q] = \tfrac12 - \tfrac12\ln\frac{k_BT}{\kappa} - \tfrac12\ln(2\pi) - \tfrac12 = -\ln\sqrt{\frac{2\pi k_BT}{\kappa}} = -\ln Z
$$

The family of maps contains the exact answer, so the bound is reached.

**(b)** With $s = \lambda\sqrt{k_BT/\kappa}$ the energy term is $\lambda^2/2$ and the entropy changes by $\ln\lambda$:

$$
\beta\big(F[q] - F\big) = \tfrac12(\lambda^2 - 1) - \ln\lambda
$$

This is 0.010 for $\lambda = 0.9$ and 0.32 for $\lambda = 0.5$. A width that is wrong by 10% costs a hundredth of $k_BT$: the free energy is flat near its minimum, so it is a forgiving measure of quality.
:::

#### Problem 3: Importance weights in many dimensions

The target is a Gaussian of width $\sigma$ in each of $d$ independent coordinates. The generator is a Gaussian of width $\lambda\sigma$ in each.

(a) For one coordinate, show that $N_{\rm eff}/N = \langle w\rangle_q^2/\langle w^2\rangle_q = \sqrt{2\lambda^2 - 1}/\lambda^2$ for a large sample. (b) For $\lambda = 0.9$, how many coordinates can the generator handle before fewer than 1% of its samples count? (c) What happens for $\lambda \le 1/\sqrt2$? Is a generator that is too narrow or one that is too broad the more dangerous?

:::{admonition} **Solution**
:class: dropdown solution

**(a)** With both densities normalized, $w = p/q$ and $\langle w\rangle_q = 1$. The second moment is

$$
\langle w^2\rangle_q = \int\frac{p^2}{q}\,dx = \frac{\lambda}{\sigma\sqrt{2\pi}}\int e^{-(x^2/\sigma^2)(1 - 1/2\lambda^2)}\,dx = \frac{\lambda^2}{\sqrt{2\lambda^2 - 1}}
$$

so $N_{\rm eff}/N = \sqrt{2\lambda^2 - 1}/\lambda^2$.

**(b)** For independent coordinates the weights multiply, so $N_{\rm eff}/N$ is the $d$-th power of the value for one. For $\lambda = 0.9$ one coordinate gives $\sqrt{0.62}/0.81 = 0.972$, and

$$
0.972^d = 0.01 \quad\Longrightarrow\quad d = \frac{\ln0.01}{\ln0.972} = 163
$$

By Problem 2 the excess free energy at this point is $163 \times 0.010 = 1.7\,k_BT$ in total. A generator within $2\,k_BT$ of the exact free energy can still have an effective sample size of 1%.

**(c)** For $\lambda \le 1/\sqrt2$ the integral diverges and the variance of the weights is infinite. Rare samples in the tails of the generator, where $q$ is far smaller than $p$, carry weights without bound, and the estimate of $N_{\rm eff}$ from a finite sample is itself unreliable. A generator that is too broad is safe: for $\lambda = 2$ the ratio is $\sqrt7/4 = 0.66$ for one coordinate. Too narrow is the dangerous side, and it is the side on which training by energy errs, because $D(q\,\|\,p)$ is mode-seeking.
:::

#### Problem 4: The weights of a collapsed generator

A generator reproduces the Boltzmann distribution of the left well exactly and puts no sample in the right well, whose population is $P_R = 0.24$.

(a) Find the importance weights and the effective sample size. (b) What does the mean weight give for $\ln Z$? (c) Which check would have revealed the problem?

:::{admonition} **Solution**
:class: dropdown solution

**(a)** In the left well $q = p/P_L = e^{-\beta U}/(Z\,P_L)$, so every sample has the same weight,

$$
w = \frac{e^{-\beta U}}{q} = Z\,P_L
$$

Equal weights give $N_{\rm eff} = N$.

**(b)** $\langle w\rangle_q = Z\,P_L$, so the estimate of $\ln Z$ is low by $\ln P_L = \ln0.76 = -0.27$. For a generator collapsed onto the right well it is low by $\ln0.24 = -1.43$.

**(c)** No check on the weights alone, since they are perfect. The error shows only against other information: a second generator started elsewhere gives a different $\ln Z$, a short simulation started in a state the generator never produces has weight that the generator cannot account for, and training by example on configurations of all known states changes the answer. Because $F[q]$ is an upper bound, of two generators the one with the lower free energy is the better, and the difference is a lower bound on what the other one is missing.
:::

#### Problem 5: Flow matching between two Gaussians

The noise is a standard normal number and the data are Gaussian with the mean $\mu$ and the width $s$.

(a) Find the distribution of $x_t = (1 - t)\,x_0 + t\,x_1$. (b) Find the velocity field of flow matching. (c) Solve the flow and find the map from noise to data. (d) Are the trajectories of the flow straight lines?

:::{admonition} **Solution**
:class: dropdown solution

**(a)** A sum of independent Gaussians is Gaussian, with the mean $t\mu$ and the variance

$$
\sigma_t^2 = (1 - t)^2 + t^2s^2
$$

**(b)** The velocity of a line is $u = x_1 - x_0$, and $u$ and $x_t$ are jointly Gaussian. The conditional mean of one Gaussian variable given another is linear:

$$
v(x, t) = \langle u\rangle + \frac{\langle\delta u\,\delta x_t\rangle}{\sigma_t^2}\,(x - t\mu) = \mu + \frac{t\,s^2 - (1 - t)}{\sigma_t^2}\,(x - t\mu)
$$

**(c)** Try $x(t) = t\mu + \sigma_t\,z$, which starts at the noise $z$. Then $dx/dt = \mu + \dot\sigma_t\,z = \mu + (\dot\sigma_t/\sigma_t)(x - t\mu)$, and $\sigma_t\dot\sigma_t = t\,s^2 - (1 - t)$, which is the velocity field of (b). At $t = 1$,

$$
x_1 = \mu + s\,z
$$

the map of Problem 2.

**(d)** No. A trajectory is straight only if $\sigma_t$ is linear in $t$, and $\sigma_t = \sqrt{(1-t)^2 + t^2s^2}$ is not. For $s = 1$ the width falls to 0.71 at $t = \tfrac12$ and grows back to 1: all trajectories first approach the line from $0$ to $\mu$ and then move away from it. The lines of the training set are straight for each random pair. The flow connects each noise point $z$ to the one data point $\mu + s\,z$, and on the way it averages over all lines through each point.
:::

#### Problem 6: Training by hand

Use the widget of this lecture.

(a) With the step height at zero the generator is a Gaussian. Find the shift and the width with the lowest free energy, and compare the excess with $-\ln P_L = 0.27$. Why is it larger?
(b) Find the best map with one step. Record the four parameters, the excess free energy and the effective sample size.
(c) From the best map, move the position of the step in both directions. Plot the excess free energy against the population of the right well. Where is the minimum, and how does the curve compare with a relative entropy between two populations?
(d) Halve the width from its best value. Which changes more, the free energy or the effective sample size? Relate this to Problem 3.

#### Problem 7: Mode collapse, measured

Reproduce the flow of this page and train it by energy for the symmetric double well $U = (x^2 - 1)^2$ at $k_BT = 0.08$, 0.1, 0.15, 0.2 and 0.3, once from a narrow Gaussian in the right well and once from a broad Gaussian centered on the barrier.

(a) Check the calculation against three exact statements: the density of the trained flow integrates to 1; when all samples end in one well, $F[q] - F = k_BT\ln2$; the reweighted $\ln Z$ agrees with quadrature when both wells are populated and is low by $\ln2$ when one is not.
(b) Below which barrier height does training by energy find both wells from each start?
(c) Does a larger number of steps in the map change the answer?
(d) Propose one change of the training procedure that helps, and test it.

#### Problem 8: Annealed importance sampling

Define the distributions $p_\lambda(x) \propto \mathcal N(x)^{1-\lambda}\,e^{-\lambda\beta U(x)}$ between the standard normal ($\lambda = 0$) and the double well of this page ($\lambda = 1$). Start from Gaussian samples, raise $\lambda$ in $n$ equal steps, add up the work $\beta W = \sum_k(\lambda_{k+1} - \lambda_k)\big[\beta U(x_k) + \ln\mathcal N(x_k)\big]$, and apply a few Metropolis moves for $p_\lambda$ after each step.

(a) Verify that $-\ln\langle e^{-\beta W}\rangle$ equals $-\ln Z$ from quadrature for $n = 1$, 10, 100 and 1000, and that $\langle\beta W\rangle$ is always larger.
(b) The case $n = 1$ is free-energy perturbation from the Gaussian. What is its effective sample size, and how does it grow with $n$?
(c) At $10\,k_BT$ the Metropolis moves cannot cross the barrier at $\lambda = 1$. Why does the method give the right populations anyway, and for which protocols would it fail?
(d) Which quantity of [Lecture 6.6](../6_kinetics/06_fluctuation_theorems.md) plays the role of the number of steps?
