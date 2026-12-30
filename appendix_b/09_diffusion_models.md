---
kernelspec:
  name: python3
  display_name: Python 3
---

# B9. Diffusion Models

[Slides for this lecture](https://dpotoyan.github.io/Statmech4ChemBio/slides/appendix_b/09_diffusion_models.html)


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

- A **diffusion model** has two halves. The forward process adds noise to the data until nothing of them is left: it is the relaxation of an ensemble of Brownian particles in a harmonic trap. Generation runs this relaxation backward in time.
- The **score** $\partial\ln p_t/\partial x$ is the mean force of the noised data in units of $k_BT$. It does not contain a partition function.
- The **reverse-time equation** is a Langevin equation with the trap force reversed and twice the score added. The **probability-flow equation** has the score once and no noise, and is a continuous normalizing flow.
- The score is learned from samples by **denoising score matching**: a regression that predicts the noise that was added to a data point.
- The training loss bounds the relative entropy between the data and the model. It is a relative entropy between ensembles of paths, like the dissipated work of Lecture 6.6.
- **Diffusion models of molecular structure**, such as AlphaFold 3 and RFdiffusion, are trained on experimental structures. They sample the distribution of their training data, which is a Boltzmann distribution only if the data were.

:::

### Noise in, structure out

AlphaFold 3 predicts the structure of a complex of proteins, nucleic acids and small molecules by starting from atoms at random positions and moving them, in a sequence of denoising steps, to where they belong. RFdiffusion designs protein backbones that have never existed by the same procedure, and so do the models that generate images from a sentence. All of them are **diffusion models**, and their two ingredients are in Module 6: the Ornstein-Uhlenbeck process of [Lecture 6.1](../6_kinetics/01_langevin.md) and the Smoluchowski equation of [Lecture 6.2](../6_kinetics/02_fokker_planck.md).

The idea is to destroy the data slowly and to learn how to undo the destruction. Take a data set, here positions sampled from the tilted double well of [Appendix B8](08_normalizing_flows.md), and let every data point be the starting position of a Brownian particle in a harmonic trap. The trap has nothing to do with the double well. It is there to turn any data set into the same Gaussian.

```{code-cell} python
:tags: [hide-input]
from scipy.stats import norm

kBT = 0.1                                                    # temperature of the data: a barrier of 10 k_BT

def U(x, tilt=0.06):
    """Tilted double well of Appendix B8: minima near x = -1 and x = +1, barrier of height 1 at x = 0."""
    return (x**2 - 1)**2 + tilt * x

# the data distribution by quadrature
xq = np.linspace(-2, 2, 1601); dxq = xq[1] - xq[0]
p_target = np.exp(-U(xq) / kBT)
p_target /= p_target.sum() * dxq
cdf_target = np.cumsum(p_target) * dxq                      # cumulative distribution, for drawing exact samples
P_R = p_target[xq > 0].sum() * dxq                          # population of the right well

def signal_noise(t):
    """alpha_t and sigma_t of the Ornstein-Uhlenbeck process with D = 1 and relaxation time 1."""
    alpha = np.exp(-t)
    return alpha, np.sqrt(1 - alpha**2)

xg = np.linspace(-5, 5, 501); dxg = xg[1] - xg[0]
x_src, w_src = xq[::2], p_target[::2] * 2 * dxq             # starting points and their weights, for the quadrature

def noised(t, x_src=x_src, w_src=w_src):
    """Density p_t and score d ln p_t / dx on the grid xg, by a sum over the starting point x_0."""
    alpha, sigma = signal_noise(t)
    kernel = np.exp(-(xg[:, None] - alpha * x_src[None, :])**2 / (2 * sigma**2)) / np.sqrt(2 * np.pi * sigma**2)
    p = kernel @ w_src
    dp = (kernel * (alpha * x_src[None, :] - xg[:, None]) / sigma**2) @ w_src
    return p, dp / np.maximum(p, 1e-300)

t_end, t_min, n_steps = 4.0, 1e-3, 400
ts = t_min + (t_end - t_min) * (np.arange(n_steps + 1) / n_steps)**2      # time grid, finer near the data
p_table, exact_score = map(np.array, zip(*[noised(t) for t in ts]))       # one row for each time
kl_t = np.sum(p_table * (np.log(np.maximum(p_table, 1e-300)) - norm.logpdf(xg)), axis=1) * dxg
print(f"population of the right well P_R = {P_R:.3f}")
print(f"relative entropy to the Gaussian: {kl_t[0]:.2f} at t = {ts[0]:.3f}, {kl_t[np.argmin(abs(ts - 1))]:.3f} at t = 1, {kl_t[-1]:.1e} at t = {ts[-1]:.0f}")
```

```{code-cell} python
:tags: [hide-input]
# fig: dm_forward
# The forward process: density and trajectories in space and time, snapshots of the density, and the relative entropy to the Gaussian
from matplotlib.colors import LinearSegmentedColormap
wash = LinearSegmentedColormap.from_list("wash", ["white", TEAL])
shade = LinearSegmentedColormap.from_list("shade", [TEAL, PURPLE, ORANGE])

rng = np.random.default_rng(1)
x0_big = np.interp(rng.random(40000), cdf_target, xq)
paths = [x0_big[:14].copy()]
for k in range(1, n_steps + 1):                              # exact Ornstein-Uhlenbeck step from ts[k-1] to ts[k]
    a, s = signal_noise(ts[k] - ts[k - 1])
    paths.append(a * paths[-1] + s * rng.standard_normal(14))
paths = np.array(paths)

fig, ax = plt.subplots(1, 3, figsize=(10.2, 3.5), gridspec_kw={"width_ratios": [1.25, 1.2, 0.95]})
ax[0].pcolormesh(ts, xg, np.sqrt(p_table.T), cmap=wash, shading="gouraud", rasterized=True, vmax=1.6)
ax[0].plot(ts, paths, lw=0.6, color="k", alpha=0.8)
ax[0].annotate("", (2.6, -2.75), (0.4, -2.75), arrowprops=dict(arrowstyle="->", color="k"))
ax[0].text(1.5, -2.6, "noising", ha="center", va="bottom", fontsize=11)
ax[0].set(xlabel="time $t$", ylabel="$x$", xlim=(0, 3), ylim=(-3.2, 3.2))

for t, c, (lx, ly) in zip([0.02, 0.2, 0.7, 3.0], shade(np.linspace(0, 1, 4)), [(-0.4, 1.3), (-2.9, 0.55), (1.0, 0.62), (2.0, 0.3)]):
    a, s = signal_noise(t)
    ax[1].hist(a * x0_big + s * rng.standard_normal(len(x0_big)), bins=140, range=(-3.5, 3.5), density=True, color=c, alpha=0.25)
    ax[1].plot(xg, noised(t)[0], color=c, lw=1.6)
    ax[1].text(lx, ly, f"$t = {t}$", color=c, fontsize=11)
ax[1].plot(xg, norm.pdf(xg), "k--", lw=1.0)
ax[1].set(xlabel="$x$", ylabel="$p_t(x)$", xlim=(-3.5, 3.5), ylim=(0, 2.0))

ax[2].semilogy(ts, kl_t, "k", lw=1.8)
ax[2].semilogy(ts, kl_t[-1] * np.exp(-2 * (ts - ts[-1])), "--", color=CARDINAL, lw=1.2)
ax[2].text(2.3, 0.02, r"$\propto e^{-2t}$", color=CARDINAL, fontsize=12)
ax[2].set(xlabel="time $t$", ylabel=r"$D(p_t\,\|\,\mathcal{N})$", xlim=(0, 4), ylim=(1e-4, 3))
fig.tight_layout()
plt.show()
```

Fig. The forward process. Left: the density of the ensemble in space and time, with 14 trajectories. Middle: histograms of 40 000 noised data points at four times, with the exact density (lines) and the standard normal (dashed). Right: the relative entropy between the ensemble and the standard normal.

- **The data dissolve.** The two wells blur, merge, and by $t \approx 3$ the ensemble is a Gaussian, whatever the data were.
- **This is relaxation to equilibrium.** The relative entropy to the Gaussian is the free energy of the ensemble in the trap, in units of $k_BT$ (Lecture 6.2). It only decreases, and at late times it decays as $e^{-2t}$.
- **Generation is this picture read from right to left:** start from Gaussian noise, which costs nothing to sample, and arrive at the data.

In this lecture $t = 0$ is the data and large $t$ is the noise. This is the convention of the diffusion literature and the opposite of the flow matching of Appendix B8, where the noise was at $t = 0$.

The lecture answers three questions.

- **How is a relaxation run backward in time?** By Langevin dynamics with one extra force, twice the gradient of the logarithm of the density. This gradient is called the score.
- **How is the score found when only samples are given?** By regression: add noise to a data point and train a model to predict the noise.
- **What do such models sample when they are trained on molecular structures?** The distribution of their training set, which is a Boltzmann distribution only if something made it one.

### The forward process

Every data point $x_0$ follows the overdamped Langevin equation of a particle in the trap $U_{\rm trap} = \tfrac12x^2$. The units are those of the trap and not of the double well: the friction and the temperature of the noising process are set to one, so that $D = 1$ and the relaxation time is 1.

:::{important} **Forward process**

$$
\frac{dx}{dt} = -x + \sqrt2\,\eta(t)
\qquad\Longrightarrow\qquad
x_t = \alpha_t\,x_0 + \sigma_t\,\varepsilon
$$

$$
\alpha_t = e^{-t}
\qquad\qquad
\sigma_t^2 = 1 - e^{-2t}
$$

- $\eta(t)$: Gaussian white noise. $\varepsilon$: a standard normal number.
- First line: the Ornstein-Uhlenbeck process and its solution after a time $t$ ([Lecture 6.1](../6_kinetics/01_langevin.md)).
- $\alpha_t$: the **signal**, the fraction of the data point that is left. $\sigma_t$: the **noise** that has been added.
- A noised point at any time is made in one step, without simulating the process.
- At large $t$ the signal is gone and $x_t$ is a standard normal number.
:::

The density of the ensemble is the data distribution $p_0$ carried forward by this rule. Each data point contributes a Gaussian of width $\sigma_t$ centered at $\alpha_tx_0$:

$$
p_t(x) = \int p_0(x_0)\,\mathcal N\big(x;\,\alpha_tx_0,\,\sigma_t^2\big)\,dx_0
$$

where $\mathcal N(x;\,m,\,\sigma^2)$ is the normal density with mean $m$ and variance $\sigma^2$. In one dimension this integral is done by quadrature, which is how the figure above was made. In $3N$ dimensions it is as hard as a partition function.

:::{note} **Example: how fast Gaussian data are forgotten**

The data are Gaussian with mean $\mu_0$ and variance $s_0^2$. Find $p_t$ and its relative entropy to the standard normal at late times.

**Solution.** A sum of two independent Gaussian numbers is Gaussian. The mean and the variance of $x_t = \alpha_tx_0 + \sigma_t\varepsilon$ are

$$
m_t = \mu_0\,e^{-t}
\qquad\qquad
v_t = s_0^2\,e^{-2t} + 1 - e^{-2t}
$$

The relative entropy between two Gaussians ([Lecture 1.4](../1_stats/Entropy.md)) is

$$
D(p_t\,\|\,\mathcal N) = \tfrac12\big(v_t - 1 - \ln v_t\big) + \tfrac12m_t^2 \;\approx\; \tfrac12\mu_0^2\,e^{-2t}
$$

at late times. The mean is the slowest mode and decays as $e^{-t}$, so the relative entropy decays as $e^{-2t}$. The width is forgotten faster: its contribution is $\tfrac14(v_t - 1)^2 \propto e^{-4t}$.
:::

:::{tip} **Going further: noising dissipates free energy**
:class: dropdown

**Step 1: the Smoluchowski equation of the trap.** With $D = 1$ and the equilibrium density $\mathcal N \propto e^{-x^2/2}$, the current of [Lecture 6.2](../6_kinetics/02_fokker_planck.md) is written with the ratio of the density to its equilibrium form:

$$
\frac{\partial p_t}{\partial t} = -\frac{\partial J}{\partial x}
\qquad\qquad
J = -x\,p_t - \frac{\partial p_t}{\partial x} = -p_t\,\frac{\partial}{\partial x}\ln\frac{p_t}{\mathcal N}
$$

**Step 2: differentiate the relative entropy** $D(p_t\,\|\,\mathcal N) = \int p_t\ln(p_t/\mathcal N)\,dx$. The term from the derivative of the logarithm integrates to zero because $p_t$ stays normalized:

$$
\frac{d}{dt}D(p_t\,\|\,\mathcal N) = \int\frac{\partial p_t}{\partial t}\ln\frac{p_t}{\mathcal N}\,dx = \int J\,\frac{\partial}{\partial x}\ln\frac{p_t}{\mathcal N}\,dx
$$

after one integration by parts.

**Step 3: insert the current.**

$$
\frac{d}{dt}D(p_t\,\|\,\mathcal N) = -\Big\langle\Big(\frac{\partial}{\partial x}\ln\frac{p_t}{\mathcal N}\Big)^2\Big\rangle_{p_t} \le 0
$$

- The relative entropy to the equilibrium distribution is the free energy of the ensemble above its equilibrium value, in units of $k_BT$. It can only decrease, which is the second law for a relaxing ensemble.
- The rate of decrease is the mean square of the difference between two forces: the gradient of $\ln p_t$ and the gradient of $\ln\mathcal N$, which is $-x$.
- The gradient of $\ln p_t$ is the quantity that the rest of the lecture is about.
:::

### The score is a force

The density of the noised ensemble defines a potential of mean force, as the pair distribution function did in [Lecture 5.2](../5_fluids/02_liquids.md). Its gradient has a name of its own in statistics.

:::{important} **Score**

$$
s_t(x) = \frac{\partial\ln p_t(x)}{\partial x} = -\frac{1}{k_BT}\frac{\partial w_t(x)}{\partial x}
\qquad\qquad
w_t(x) = -k_BT\ln p_t(x)
$$

- $s_t$: the **score** of the noised data at time $t$. $w_t$: the potential of mean force of their density.
- The score is the mean force on a point of the ensemble, in units of $k_BT$.
- **It does not contain the normalization.** For $p = e^{-\beta U}/Z$ the score is $-\beta U'$, and $Z$ has dropped out.
- **It is local.** It says in which direction the probability increases from a given point, which is what a sampler needs.
- In $d$ dimensions the score is the gradient $\nabla\ln p_t(\mathbf x)$, a vector field.
:::

```{code-cell} python
:tags: [hide-input]
# fig: dm_score
# The potential of mean force of the noised data, its score, and the potential in which the reversed process moves
times = [0.001, 0.02, 0.1, 0.3, 1.0, 4.0]
fig, ax = plt.subplots(1, 3, figsize=(10.2, 3.6))
for t, c in zip(times, shade(np.linspace(0, 1, len(times)))):
    p, s = noised(t)
    w = -np.log(np.maximum(p, 1e-300))
    ax[0].plot(xg, w - w.min(), color=c, lw=1.6)
    ax[1].plot(xg, s, color=c, lw=1.6)
    u_rev = 2 * w - 0.5 * xg**2
    ax[2].plot(xg, u_rev - u_rev[np.abs(xg) < 2.2].min(), color=c, lw=1.6)
ax[0].plot(xg, 0.5 * xg**2, "k--", lw=1.0)
ax[1].plot(xg, -xg, "k--", lw=1.0)
ax[2].plot(xg, 0.5 * xg**2, "k--", lw=1.0)
ax[1].text(1.3, 9.5, "$t = 0.001$", color=shade(0.0), fontsize=11)
ax[1].text(-2.4, 3.6, "$-x$", fontsize=11)
ax[0].set(xlabel="$x$", ylabel=r"$w_t(x)\,/\,k_BT$", xlim=(-2.6, 2.6), ylim=(-0.3, 12))
ax[1].set(xlabel="$x$", ylabel=r"score $s_t(x)$", xlim=(-2.6, 2.6), ylim=(-14, 14))
ax[2].set(xlabel="$x$", ylabel=r"$(2w_t - U_{\rm trap})\,/\,k_BT$", xlim=(-2.6, 2.6), ylim=(-0.5, 22))
fig.tight_layout()
plt.show()
```

Fig. Left: the potential of mean force of the noised data at $t = 0.001$, 0.02, 0.1, 0.3, 1 and 4, from teal to orange, with the trap (dashed). Middle: the score at the same times. Right: the potential $2w_t - U_{\rm trap}$, which the next section explains.

- **At late times** the potential of mean force is the parabola of the trap and the score is $-x$.
- **Toward $t = 0$** the parabola flattens at the bottom and divides into two wells, which deepen into the double well of the data. The score becomes the physical force of the double well in units of its own temperature, $-U'(x)/k_BT$.
- **The score at all times is the whole model.** The next section shows that whoever knows $s_t(x)$ can turn noise into data.


### Reversing time

Record a movie of the forward process and play it backward. Points start as featureless noise and arrange themselves into the data distribution. Is the reversed movie the movie of some other Brownian motion, one that could be simulated? It is.

:::{important} **Reverse-time equation**

$$
\frac{dx}{du} = x + 2\,s_t(x) + \sqrt2\,\eta(u)
\qquad\qquad
u = t_{\rm end} - t
$$

$$
\frac{dx}{du} = x + s_t(x)
$$

- $u$: a clock that runs forward while $t$ runs backward from $t_{\rm end}$ to 0.
- First equation: a Langevin equation with the same noise as the forward process, the trap force reversed, and twice the score. Started from $p_{t_{\rm end}}$, it has the density $p_t$ at every time and ends in the data distribution (Anderson, 1982).
- Second equation: the **probability-flow equation**. It has the score once and no noise, and it passes through the same densities.
- **Only the score is unknown.** Everything else is fixed in advance.
- With a friction and a temperature, $dx/du = U_{\rm trap}'/m\gamma + 2D\,s_t + \sqrt{2D}\,\eta$.
:::

:::{tip} **Going further: the reversed movie is a diffusion**
:class: dropdown

**Step 1: the forward equation.** The density obeys the Smoluchowski equation of the trap, with drift velocity $-x$ and $D = 1$:

$$
\frac{\partial p_t}{\partial t} = \frac{\partial}{\partial x}\big(x\,p_t\big) + \frac{\partial^2p_t}{\partial x^2}
$$

**Step 2: reverse the clock.** With $u = t_{\rm end} - t$ the time derivative changes sign:

$$
\frac{\partial p}{\partial u} = -\frac{\partial}{\partial x}\big(x\,p\big) - \frac{\partial^2p}{\partial x^2}
$$

The diffusion term has the wrong sign for a Smoluchowski equation.

**Step 3: move the excess into the drift.** Write $-\partial_x^2p = \partial_x^2p - 2\,\partial_x^2p$, and use the identity $\partial_x^2p = \partial_x(p\,s)$, which holds because $p\,s = \partial_xp$:

$$
\frac{\partial p}{\partial u} = -\frac{\partial}{\partial x}\Big[\big(x + 2s\big)\,p\Big] + \frac{\partial^2p}{\partial x^2}
$$

This is the Smoluchowski equation of a particle with the drift velocity $x + 2s$ and $D = 1$: the reverse-time equation.

**Step 4: move all of the diffusion into the drift.** The same identity removes the second derivative altogether:

$$
\frac{\partial p}{\partial u} = -\frac{\partial}{\partial x}\Big[\big(x + s\big)\,p\Big]
$$

This is a continuity equation. The same densities are produced by particles that move without noise at the velocity $x + s$: the probability-flow equation.

- The argument shows that the processes have the same density at every time. Anderson proved more: the reverse-time equation generates the forward trajectories played backward, with the same probabilities.
- **A family of generators.** The drift $x + (1 + \lambda)\,s$ with the noise strength $\lambda$ gives the same densities for every $\lambda \ge 0$. The reverse-time equation is $\lambda = 1$ and the probability flow is $\lambda = 0$.
- The velocity of the probability flow is the current divided by the density, the mean velocity of the probability fluid.
:::

Three remarks on the box.

- **It is Brownian motion in a moving potential.** The drift $x + 2s_t$ is minus the gradient of $2w_t - U_{\rm trap}$ in units of $k_BT$, the potential in the right panel of the last figure. The reversed process is ordinary overdamped Langevin dynamics at the temperature of the trap, in a potential that starts as the trap and ends as two steep wells.
- **At equilibrium the movie looks the same in both directions.** If the data are already the Boltzmann distribution of the trap, then $w_t = U_{\rm trap}$, the score is $-x$, and the reverse-time equation is the forward equation. This is detailed balance (Lecture 6.2). The two directions differ only because noised data are out of equilibrium.
- **The probability flow is a normalizing flow.** Integrated from $t_{\rm end}$ to 0 it is a deterministic, invertible map from a Gaussian sample to a data sample: the continuous flow of Appendix B8, with a velocity field that is given by the score.

:::{note} **Example: reversing Gaussian data**

The data are Gaussian with mean zero and standard deviation $s_0 = 0.3$. Find the score and the reverse-time equation.

**Solution.** From the example above the noised data are Gaussian with the variance $v_t = s_0^2e^{-2t} + 1 - e^{-2t}$, which grows from 0.09 to 1. The score of a Gaussian is linear, $s_t(x) = -x/v_t$, so

$$
\frac{dx}{du} = -\Big(\frac{2}{v_t} - 1\Big)\,x + \sqrt2\,\eta(u)
$$

The reversed particle is in a harmonic trap that is always stiffer than the forward one, because $v_t \le 1$. Its stiffness grows to $2/s_0^2 - 1 = 21$ as $t \to 0$, and a stiffer trap at the same temperature holds a narrower distribution. The variance of this linear equation obeys

$$
\frac{dv}{du} = -2\Big(\frac{2}{v_t} - 1\Big)v + 2 = 2v - 2
\qquad\text{at } v = v_t
$$

which is the forward equation $dv/dt = -2v + 2$ with the sign of time reversed. The variance retraces its path back to $s_0^2$.
:::

```{code-cell} python
:tags: [hide-input]
def generate(score_table, n, seed, flow_only=False, keep=0, times=ts):
    """Run time backward from Gaussian noise at the last time to the first, with a score tabulated on (times, xg)."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(n)
    path = [x[:keep].copy()]
    for k in range(len(times) - 1, 0, -1):
        h = times[k] - times[k - 1]
        s = np.interp(x, xg, score_table[k])
        if flow_only:
            x = x + (x + s) * h                                               # probability-flow equation
        else:
            x = x + (x + 2 * s) * h + np.sqrt(2 * h) * rng.standard_normal(n)  # reverse-time equation
        path.append(x[:keep].copy())
    return x, np.array(path)

# the example: Gaussian data of standard deviation 0.3
s0 = 0.3
gauss_score = np.array([-xg / (s0**2 * np.exp(-2 * t) + 1 - np.exp(-2 * t)) for t in ts])
v_min = s0**2 * np.exp(-2 * t_min) + 1 - np.exp(-2 * t_min)
for name, flow_only in (("reverse-time equation", False), ("probability flow", True)):
    x_gauss, _ = generate(gauss_score, 50_000, seed=2, flow_only=flow_only)
    print(f"Gaussian data, {name:22s}: variance of the generated sample {x_gauss.var():.4f}   exact {v_min:.4f}")

# the double well, with the exact score from quadrature
x_sde, path_sde = generate(exact_score, 100_000, seed=1, keep=14)
x_ode, path_ode = generate(exact_score, 100_000, seed=1, flow_only=True, keep=14)
err = np.sqrt(P_R * (1 - P_R) / len(x_sde))
print(f"double well, population of the right well: exact {P_R:.4f}   reverse-time equation {np.mean(x_sde > 0):.4f}"
      f"   probability flow {np.mean(x_ode > 0):.4f}   (statistical error {err:.4f})")
z_cut = norm.ppf(1 - P_R)
print(f"probability flow: noise above z = {z_cut:.2f} should end in the right well; "
      f"fraction of the sample that follows this rule {np.mean((np.random.default_rng(1).standard_normal(100_000) > z_cut) == (x_ode > 0)):.4f}")
```

Both equations return the variance of the Gaussian data to within the error of the finite time step. For the double well the exact score is in the table that was computed by quadrature.

```{code-cell} python
:tags: [hide-input]
# fig: dm_reverse
# Generation with the exact score: trajectories of the reverse-time equation and of the probability flow, and the generated densities
fig, ax = plt.subplots(1, 3, figsize=(10.2, 3.5), gridspec_kw={"width_ratios": [1.2, 1.2, 1.1]})
for a, path, color, name in ((ax[0], path_sde, CARDINAL, "reverse-time equation"), (ax[1], path_ode, PURPLE, "probability flow")):
    a.pcolormesh(ts, xg, np.sqrt(p_table.T), cmap=wash, shading="gouraud", rasterized=True, vmax=1.6)
    a.plot(ts[::-1], path, lw=0.7, color=color)
    a.annotate("", (0.4, -2.75), (2.6, -2.75), arrowprops=dict(arrowstyle="->", color="k"))
    a.text(1.5, -2.6, "generation", ha="center", va="bottom", fontsize=11)
    a.text(1.5, 2.6, name, ha="center", fontsize=11, color=color)
    a.set(xlabel="time $t$", xlim=(3, 0), ylim=(-3.2, 3.2))
ax[0].set_ylabel("$x$")
ax[2].fill_between(xq, p_target, color=GRAY, alpha=0.35, lw=0)
ax[2].hist(x_sde, bins=150, range=(-1.8, 1.8), density=True, histtype="step", color=CARDINAL, lw=1.1)
ax[2].hist(x_ode, bins=150, range=(-1.8, 1.8), density=True, histtype="step", color=PURPLE, lw=1.1)
ax[2].text(0.0, 3.2, "data (gray)\nwith noise (red)\nflow (purple)", ha="center", fontsize=10.5)
ax[2].set(xlabel="$x$", ylabel="density", xlim=(-1.8, 1.8), ylim=(0, 4.2))
fig.tight_layout()
plt.show()
```

Fig. Generation with the exact score. Left and middle: 14 trajectories of the reverse-time equation and of the probability flow, from the same starting noise, over the density of the forward process. Time runs from right to left. Right: the density of 100 000 generated points for each equation, with the data distribution.

- **Noise becomes data,** with both equations, populations included.
- **No generated point crosses a high barrier.** The wells separate while the noise level is still high and the barrier of the reversed potential is low. Each point is committed to a well before the barrier grows.
- **With noise the paths wander and cross. Without it they do not cross,** because a deterministic flow in one dimension preserves the order of the points. The noise below a threshold becomes the left well: the probability flow has found the same kind of map as the flow built by hand in Appendix B8.

The widget is a diffusion model in two dimensions with the exact score, which is known in closed form because its data are a mixture of Gaussians.

```{anywidget} ../widgets/diffusion_model.mjs
{"data": "clusters"}
```

- **Press "noise".** Data points, colored by cluster, lose their signal as $e^{-t}$. By $t \approx 1.5$ the cloud is round and the arrows of the score all point at the origin: the score of a Gaussian is $-x$. The first button steps through three data sets.
- **Press "generate".** A fresh Gaussian cloud runs back through the same score fields with the reverse-time equation. It ends as three clusters with about half of the points in the top one, as in the data. With 600 points that fraction scatters by about two percentage points from run to run.
- **Press "flow".** The same starting cloud is carried by the probability-flow equation, without noise. The points move on smooth curves and arrive at the same three clusters.
- **Drag the time slider through a generation.** The exact density (dashed outlines) divides into separate peaks near $t \approx 0.3$, where the signal 0.75 has just overtaken the noise 0.67, as in Problem 2. The clusters sharpen only afterward.

:::{tip} **Going further: the probability flow is flow matching on other paths**
:class: dropdown

Appendix B8 trained a velocity field on straight lines between noise and data. The forward process defines paths between the same two ends, and the same construction applies to them.

**Step 1: a path and its velocity.** For a fixed data point and a fixed noise, the path and its velocity are

$$
x_t = \alpha_t\,x_0 + \sigma_t\,\varepsilon
\qquad\qquad
\frac{dx_t}{dt} = \dot\alpha_t\,x_0 + \dot\sigma_t\,\varepsilon
$$

**Step 2: the mean velocity of the paths through a point,** as in the box on flow matching:

$$
v(x, t) = \dot\alpha_t\,\langle x_0\rangle_{x_t = x} + \dot\sigma_t\,\langle\varepsilon\rangle_{x_t = x}
$$

**Step 3: both conditional means follow from the score.** The next section shows that $\langle\varepsilon\rangle_{x_t = x} = -\sigma_t\,s_t(x)$. Since $x = \alpha_t\langle x_0\rangle + \sigma_t\langle\varepsilon\rangle$,

$$
\langle x_0\rangle_{x_t = x} = \frac{x + \sigma_t^2\,s_t(x)}{\alpha_t}
$$

**Step 4: insert the schedule** of the Ornstein-Uhlenbeck process, $\dot\alpha_t = -\alpha_t$ and $\sigma_t\dot\sigma_t = \alpha_t^2 = 1 - \sigma_t^2$:

$$
v(x, t) = -\big(x + \sigma_t^2\,s_t\big) - \big(1 - \sigma_t^2\big)\,s_t = -x - s_t(x)
$$

- This is the velocity of the probability flow in the forward direction of time. Run backward it is $dx/du = x + s_t$.
- **A diffusion model and flow matching learn the same kind of object,** the mean velocity of a family of paths from noise to data. They differ in the paths (curved by the schedule $\alpha_t$, $\sigma_t$, or straight) and in whether noise is added during generation.
- The equation of step 3 is the best guess for the clean data point behind a noisy one. It is the output of a denoiser.
:::

### Learning the score

In one dimension the score came from quadrature over the data distribution. For a molecule that integral runs over all coordinates, and what is available is a finite set of samples. The step that made diffusion models practical is that the score is learned from samples by regression.

Take a data point $x_0$, a time $t$ and a standard normal number $\varepsilon$, and form the noised point $x_t = \alpha_tx_0 + \sigma_t\varepsilon$. Then ask a model $\varepsilon_\theta(x_t, t)$ to guess, from $x_t$ alone, the noise that was added.

:::{important} **Denoising score matching**

$$
\mathcal L(\theta) = \Big\langle\big(\varepsilon_\theta(x_t, t) - \varepsilon\big)^2\Big\rangle
\qquad\Longrightarrow\qquad
s_t(x) = -\frac{\varepsilon_\theta(x, t)}{\sigma_t}
$$

- The average is over data points $x_0$, noise $\varepsilon$ and times $t$.
- $\varepsilon_\theta$: a model with parameters $\theta$, in practice a neural network.
- Right side: at the minimum of the loss, the predicted noise gives the score.
- Training needs no density, no partition function and no simulation of the process. Each training pair is made in one step.
:::

:::{tip} **Going further: why guessing the noise gives the score**
:class: dropdown

**Step 1: least squares returns the conditional mean.** Many pairs $(x_0, \varepsilon)$ lead to the same noised point. The function that minimizes the squared error is the mean of the target over all of them, as for force matching in [Appendix B6](06_coarse_graining.md):

$$
\varepsilon_\theta(x, t) \to \langle\varepsilon\rangle_{x_t = x}
$$

**Step 2: differentiate the density of the noised data** under the integral:

$$
\frac{\partial p_t(x)}{\partial x} = \int p_0(x_0)\,\mathcal N\big(x;\,\alpha_tx_0,\,\sigma_t^2\big)\Big[-\frac{x - \alpha_tx_0}{\sigma_t^2}\Big]dx_0
$$

**Step 3: recognize the noise.** The combination $(x - \alpha_tx_0)/\sigma_t$ is the noise $\varepsilon$ that carried $x_0$ to $x$, and the integral with the weight $p_0\,\mathcal N$ is $p_t(x)$ times an average over the starting points that lead to $x$:

$$
\frac{\partial p_t(x)}{\partial x} = -\frac{p_t(x)}{\sigma_t}\,\langle\varepsilon\rangle_{x_t = x}
\qquad\Longrightarrow\qquad
s_t(x) = -\frac{\langle\varepsilon\rangle_{x_t = x}}{\sigma_t}
$$

- **The loss does not go to zero.** The noise cannot be recovered from $x_t$. What is left at the minimum is the variance of $\varepsilon$ around its conditional mean, $1 - \sigma_t^2\langle s_t^2\rangle$.
- **The targets are noisy and the fit is right anyway.** No single pair reveals the score. The regression through all of them does.
- **At small $t$ the score is a physical force.** If the data are Boltzmann distributed, $s_0 = -\beta U'$. A diffusion model trained on equilibrium configurations of coarse-grained sites therefore contains a coarse-grained force field, found by a relative of the force matching of Appendix B6 that needs no forces in the data.
:::

:::{note} **Example: denoising between two data points**

The data set has two points, $x_0 = +a$ and $x_0 = -a$, with equal weight. A noised point is at $x$ at time $t$. What is the best guess for the data point that it came from, and what is the score?

**Solution.** By Bayes' rule the probability that $x$ came from $+a$ is proportional to $\mathcal N(x;\,\alpha_ta,\,\sigma_t^2)$, and likewise for $-a$. The ratio of the two is $e^{2\alpha_tax/\sigma_t^2}$, so the mean of $x_0$ given $x$ is

$$
\langle x_0\rangle_{x_t = x} = a\tanh\Big(\frac{\alpha_t\,a\,x}{\sigma_t^2}\Big)
$$

The score follows from $\langle x_0\rangle = (x + \sigma_t^2s_t)/\alpha_t$:

$$
s_t(x) = \frac{1}{\sigma_t^2}\Big[\alpha_t\,a\tanh\Big(\frac{\alpha_t\,a\,x}{\sigma_t^2}\Big) - x\Big]
$$

At high noise the argument of the hyperbolic tangent is small and the best guess is near zero: the mean of the data, which is not a data point. At low noise the guess is $+a$ or $-a$. **The best guess under a squared error is an average, and it is blurred whenever the noisy point is compatible with more than one answer.**
:::

Any function approximator can take the role of $\varepsilon_\theta$. To keep the regression transparent the cell uses a model that is linear in its parameters, so that the minimum of the loss is the solution of one set of linear equations:

$$
\varepsilon_\theta(x, t) = \sigma_t\,x + \sum_j\theta_j\,\phi_j(x, \sigma_t)
$$

where each $\phi_j$ is a Gaussian bump in $x$ times a Gaussian bump in $\ln\sigma_t$, on a grid of 59 by 10. The first term is the answer for pure noise, where the score is $-x$. The bumps learn the departure from it, which is the part of the score that knows about the data. The data are 2000 equilibrium samples of the double well, each noised 20 times.

```{code-cell} python
:tags: [hide-input]
centers_x = np.linspace(-4.4, 4.4, 59)                                       # centers of the bumps in position
centers_s = np.linspace(np.log(signal_noise(t_min)[1]), 0.0, 10)             # and in ln(sigma)
width_x, width_s = centers_x[1] - centers_x[0], centers_s[1] - centers_s[0]

def features(x, sigma):
    fx = np.exp(-0.5 * ((x[:, None] - centers_x) / width_x)**2)
    fs = np.exp(-0.5 * ((np.log(sigma)[:, None] - centers_s) / width_s)**2)
    return (fx[:, :, None] * fs[:, None, :]).reshape(len(x), -1)

def train(data, copies, seed, ridge=1e-6):
    """Denoising score matching for the bump model: returns the score table on (ts, xg) and the training set."""
    rng = np.random.default_rng(seed)
    x0 = np.repeat(data, copies)
    t_train = t_min + (t_end - t_min) * rng.random(len(x0))**3              # more weight near the data
    eps = rng.standard_normal(len(x0))
    alpha, sigma = signal_noise(t_train)
    x_t = alpha * x0 + sigma * eps
    Phi = features(x_t, sigma)                                               # predict the noise, minus the known part sigma * x
    theta = np.linalg.solve(Phi.T @ Phi + ridge * len(x0) * np.eye(Phi.shape[1]), Phi.T @ (eps - sigma * x_t))
    loss = np.mean((Phi @ theta + sigma * x_t - eps)**2)
    table = np.array([-(features(xg, np.full_like(xg, s)) @ theta + s * xg) / s for s in signal_noise(ts)[1]])
    return table, (x_t, sigma, eps), loss, len(theta)

data = np.interp(np.random.default_rng(0).random(2000), cdf_target, xq)     # the data: 2000 equilibrium samples
learned_score, (x_t, sigma, eps), loss, n_par = train(data, copies=20, seed=3)
sigmas = signal_noise(ts)[1]
score_err = np.sum(p_table * (learned_score - exact_score)**2, axis=1) * dxg
print(f"{len(data)} data points, {len(eps)} noised copies, {n_par} parameters")
print(f"loss at the minimum: {loss:.3f}   (a guess of zero gives 1.000)")
```

```{code-cell} python
:tags: [hide-input]
# fig: dm_dsm
# Denoising score matching as a regression, the learned score against the exact one, and the error of the predicted noise
fig, ax = plt.subplots(1, 3, figsize=(10.2, 3.5), gridspec_kw={"width_ratios": [1.15, 1.15, 0.9]})
k_show = np.argmin(np.abs(ts - 0.1))
s_k = sigmas[k_show]
near = np.abs(np.log(sigma / s_k)) < 0.08
ax[0].plot(x_t[near], eps[near], ".", ms=2.5, color=GRAY, alpha=0.5)
ax[0].plot(xg, -s_k * exact_score[k_show], "k", lw=2.0)
ax[0].plot(xg, -s_k * learned_score[k_show], "--", color=CARDINAL, lw=1.6)
ax[0].text(0.75, -1.9, "training pairs (gray)\nexact (black)\nfit (red, dashed)", fontsize=10, va="top")
ax[0].set(xlabel="noised position $x_t$", ylabel=r"noise $\varepsilon$", xlim=(-2.6, 2.6), ylim=(-3.6, 3.6))

show_t = [0.02, 0.1, 0.3, 1.0]
for t, c in zip(show_t, shade(np.linspace(0, 1, 4))):
    k = np.argmin(np.abs(ts - t))
    populated = p_table[k] > 1e-3
    ax[1].plot(xg[populated], exact_score[k][populated], color=c, lw=2.4, alpha=0.45)
    ax[1].plot(xg[populated], learned_score[k][populated], "--", color=c, lw=1.3)
ax[1].text(0.75, 11.0, "$t = 0.02$", color=shade(0.0), fontsize=11)
ax[1].text(-2.4, -2.0, "$t = 1$", color=shade(1.0), fontsize=11)
ax[1].set(xlabel="$x$", ylabel=r"score $s_t(x)$", xlim=(-2.6, 2.6), ylim=(-14, 14))

ax[2].semilogy(ts, sigmas**2 * score_err, "k", lw=1.6)
ax[2].set(xlabel="time $t$", ylabel=r"$\sigma_t^2\,\langle(s_\theta - s_t)^2\rangle$", xlim=(0, 4))
fig.tight_layout()
plt.show()
```

Fig. Left: the regression at $t = 0.1$. Each gray point is a noised position and the noise that produced it. Middle: the learned score (dashed) against the exact one (solid) at $t = 0.02$, 0.1, 0.3 and 1, drawn where the density is appreciable. Right: the mean squared error of the predicted noise against time.

- **The left panel is the whole method.** No single point of the cloud reveals the score. The regression line through the cloud lands on the exact curve from quadrature.
- **The learned score follows the exact one wherever there are data.** Outside that range the model has nothing to learn from.
- **The error is largest near the data,** at small $t$, where the score is steep and each noised copy carries the least noise.

```{code-cell} python
:tags: [hide-input]
x_learned, _ = generate(learned_score, 100_000, seed=1)
x_learned_ode, _ = generate(learned_score, 100_000, seed=1, flow_only=True)

def kl_from_target(x, n_bins=80):
    """Relative entropy of a sample from the data distribution, by histogram, with the bias of a finite sample removed."""
    counts, edges = np.histogram(x, bins=n_bins, range=(-2, 2))
    f = counts / counts.sum()
    cdf = np.interp(edges, xq, cdf_target)
    q = np.diff(cdf) / (cdf[-1] - cdf[0])
    ok = f > 0
    return np.sum(f[ok] * np.log(f[ok] / q[ok])) - (ok.sum() - 1) / (2 * len(x))

print(f"population of the right well: exact {P_R:.3f}, in the {len(data)} data points {np.mean(data > 0):.3f}")
print("score      equation              P_R     relative entropy from the data distribution")
for name, x in (("exact      with noise", x_sde), ("exact      probability flow", x_ode),
                ("learned    with noise", x_learned), ("learned    probability flow", x_learned_ode)):
    print(f"{name:28s} {np.mean(x > 0):.3f}   {kl_from_target(x):.4f}")
```

```{code-cell} python
:tags: [hide-input]
# fig: dm_generated
# Samples generated with the learned score against the data distribution, and the population of the right well
fig, ax = plt.subplots(1, 2, figsize=(9.2, 3.5), gridspec_kw={"width_ratios": [1.5, 1]})
ax[0].fill_between(xq, p_target, color=GRAY, alpha=0.35, lw=0)
ax[0].hist(data, bins=60, range=(-1.8, 1.8), density=True, histtype="step", color=TEAL, lw=1.1)
ax[0].hist(x_learned, bins=150, range=(-1.8, 1.8), density=True, histtype="step", color=CARDINAL, lw=1.2)
ax[0].text(0.0, 3.3, "data distribution (gray)\nthe 2000 data points (teal)\ngenerated (red)", ha="center", fontsize=10.5)
ax[0].set(xlabel="$x$", ylabel="density", xlim=(-1.8, 1.8), ylim=(0, 4.3))

labels = ["data\npoints", "exact\nscore", "learned,\nnoise", "learned,\nflow"]
values = [np.mean(data > 0), np.mean(x_sde > 0), np.mean(x_learned > 0), np.mean(x_learned_ode > 0)]
errors = [np.sqrt(v * (1 - v) / n) for v, n in zip(values, [len(data), len(x_sde), len(x_learned), len(x_learned_ode)])]
ax[1].errorbar(range(4), values, errors, fmt="o", color="k", capsize=4)
ax[1].axhline(P_R, color=CARDINAL, lw=1.2)
ax[1].text(3.45, P_R + 0.004, "exact", color=CARDINAL, fontsize=11, ha="right")
ax[1].set(ylabel="population of the right well", xlim=(-0.5, 3.5), ylim=(0.19, 0.29))
ax[1].set_xticks(range(4), labels, fontsize=9.5)
fig.tight_layout()
plt.show()
```

Fig. Left: 100 000 points generated with the learned score, against the data distribution and the 2000 data points. Right: the population of the right well in the data points and in three generated samples, with the exact value.

- **A small model is enough here.** The score model has 590 coefficients, found by one linear solve from 2000 data points. With the reverse-time equation its populations are within about one percentage point of the exact ones.
- **The exact score sets a floor.** Even with the exact score the relative entropy is about 0.01 and not zero, because generation stops at $t_{\min}$ and the time step is finite.
- **The model cannot know more than its data.** The 2000 data points have 24.1% in the right well, where the exact value is 23.6%. No training can remove that difference.
- **The probability flow is less forgiving.** With the learned score it gives 21.6% and a relative entropy of 0.10, against 0.03 with noise. The noise of the reverse-time equation keeps correcting the errors made earlier, and a deterministic flow carries them to the end.

#### New samples or copies

The exact score of the data distribution is not what a model trained on a finite data set should learn. Its training set is a sum of delta functions, and the exact score of that sum is the one of the example above with more points: at small $t$ it pulls every noised point back to the nearest data point. The cell trains on only 12 data points, once with the exact score of the 12 points and once with the bump model.

```{code-cell} python
:tags: [hide-input]
few = np.sort(np.interp(np.random.default_rng(5).random(12), cdf_target, xq))   # a data set of 12 points
ts_fine = 1e-4 + (t_end - 1e-4) * (np.arange(801) / 800)**3                      # a time grid that ends closer to the data

def score_of_points(x, t, points):
    """Exact score of a finite data set with equal weights: a mixture of Gaussians around alpha_t times each point."""
    alpha, sigma = signal_noise(t)
    pull = (alpha * points[None, :] - x[:, None]) / sigma**2
    log_w = -0.5 * (x[:, None] - alpha * points[None, :])**2 / sigma**2
    w = np.exp(log_w - log_w.max(axis=1, keepdims=True))
    return (w * pull).sum(axis=1) / w.sum(axis=1)

rng = np.random.default_rng(4)
x_copy = rng.standard_normal(20_000)
for k in range(len(ts_fine) - 1, 0, -1):                                         # reverse-time equation
    h = ts_fine[k] - ts_fine[k - 1]
    x_copy = x_copy + (x_copy + 2 * score_of_points(x_copy, ts_fine[k], few)) * h + np.sqrt(2 * h) * rng.standard_normal(len(x_copy))

smooth_score, _, _, _ = train(few, copies=3000, seed=6)
x_new, _ = generate(smooth_score, 20_000, seed=4)

def distance_to_data(x):
    return np.abs(x[:, None] - few[None, :]).min(axis=1)
print(f"12 data points, {np.sum(few > 0)} of them in the right well; median spacing between neighbors {np.median(np.diff(few)):.3f}")
for name, x in (("exact score of the 12 points", x_copy), ("bump model trained on them", x_new)):
    d = distance_to_data(x)
    print(f"{name:30s}: median distance of a generated point to the nearest data point {np.median(d):.4f}; "
          f"within 0.03 of a data point {np.mean(d < 0.03):.0%}; in the right well {np.mean(x > 0):.0%}")
```

```{code-cell} python
:tags: [hide-input]
# fig: dm_memorize
# A data set of 12 points: generation with the exact score of the 12 points returns them, a smooth model generates new points
fig, ax = plt.subplots(1, 2, figsize=(9.2, 3.3), sharey=True)
for a, x, color, name in ((ax[0], x_copy, CARDINAL, "exact score of the 12 points"), (ax[1], x_new, TEAL, "smooth model")):
    a.fill_between(xq, p_target, color=GRAY, alpha=0.35, lw=0)
    a.hist(x, bins=360, range=(-1.8, 1.8), density=True, color=color, lw=0)
    a.plot(few, np.full(len(few), 7.4), "|", color="k", ms=9, mew=1.2)
    a.text(0.0, 8.3, name, ha="center", fontsize=11, color=color)
    a.set(xlabel="$x$", xlim=(-1.8, 1.8), ylim=(0, 9))
ax[0].set_ylabel("density")
fig.tight_layout()
plt.show()
```

Fig. Generation from a data set of 12 points (black ticks), with the distribution that they were drawn from (gray). Left: with the exact score of the 12 points. Right: with the bump model trained on them.

- **The exact score of a training set returns the training set.** The generated points lie at a median distance of 0.007 from the nearest data point, where neighboring data points are 0.036 apart. Nothing new is generated.
- **The bump model cannot represent so sharp a score,** and it generates a smooth distribution between the data points. Its limited resolution acts as a prior, in the sense of Appendix B1.
- **Neither model knows the true distribution.** Both put 25% of their points in the right well, because 3 of the 12 data points are there.
- **Capacity decides.** A model with enough parameters and enough training approaches the exact score of its training set and copies it. When and why training stops short of that in practice is an open question.

#### From this toy to practice

The logic above is the logic of every diffusion model. The scale is different.

- **The model.** A grid of bumps needs a number of parameters that grows exponentially with the dimension ([Lecture 4.2](../4_ising/01_MC.md)). Real models are deep neural networks with $10^6$ to $10^9$ parameters, trained by stochastic gradient descent on the same loss.
- **The data.** The toy has 2000 numbers. Image models are trained on $10^8$ to $10^9$ images, and structure models on the roughly $10^5$ experimental structures of the Protein Data Bank and on millions of predicted or simulated ones.
- **The check.** Every result here was compared with an exact answer. In many dimensions there is no quadrature and no exact score, and the quality of the samples is judged indirectly.
- **Conditioning.** Useful models generate $x$ given something else: an image given a sentence, a structure given a sequence. The condition is an extra input of the network, and the score is that of the conditional distribution.


### The thermodynamic reading

The first paper on diffusion models (Sohl-Dickstein and coworkers, 2015) has the title *Deep unsupervised learning using nonequilibrium thermodynamics*. The connection is more than a metaphor. It gives the meaning of the training loss.

Let $\mathcal P$ be the ensemble of paths of the noising process, and $\mathcal P_\theta$ the ensemble of paths of the generating process, run with a learned score $s_\theta$ from exact Gaussian noise. Let $q_\theta$ be the distribution of the generated samples, the end points of the paths of $\mathcal P_\theta$.

:::{important} **The loss bounds the relative entropy**

$$
D\big(p_0\,\|\,q_\theta\big) \;\le\; D\big(\mathcal P\,\|\,\mathcal P_\theta\big)
$$

$$
D\big(\mathcal P\,\|\,\mathcal P_\theta\big) = D\big(p_{t_{\rm end}}\,\|\,\mathcal N\big) + \int_0^{t_{\rm end}}\Big\langle\big(s_\theta(x, t) - s_t(x)\big)^2\Big\rangle_{p_t}dt
$$

- First line: two ensembles of paths are at least as easy to tell apart as their end points.
- Second line, first term: what is left of the data at the end of the noising. Second term: the squared error of the score, averaged over the noised data and integrated over time.
- The error of the score is the excess of the denoising loss over its minimum, divided by $\sigma_t^2$.
- **Training by denoising minimizes a bound on the relative entropy between the data and the samples of the model.** It is training by example (Appendix B8) without a density.
:::

:::{tip} **Going further: the relative entropy between two diffusions**
:class: dropdown

**Step 1: the probability of a path.** For a Langevin equation $dx/du = a(x, u) + \sqrt{2D}\,\eta$, the noise that a path requires is $\dot x - a$, and the path has the weight of [Appendix A8](../appendix_a/a8_path_integrals.md):

$$
\mathcal P[x(u)] \propto p_{\rm start}\big(x(0)\big)\,\exp\Big[-\frac{1}{4D}\int\big(\dot x - a\big)^2du\Big]
$$

**Step 2: the ratio for two drifts.** The process $\mathcal P$ has the drift $a$ and starts from $p_{t_{\rm end}}$. The process $\mathcal P_\theta$ has the drift $a_\theta$ and starts from $\mathcal N$. For the same path,

$$
\ln\frac{\mathcal P}{\mathcal P_\theta} = \ln\frac{p_{t_{\rm end}}}{\mathcal N} + \frac{1}{4D}\int\Big[2\big(\dot x - a\big)\big(a - a_\theta\big) + \big(a - a_\theta\big)^2\Big]du
$$

**Step 3: average over the paths of $\mathcal P$.** On these paths $\dot x - a$ is the noise $\sqrt{2D}\,\eta$, which is independent of where the particle is when it acts. The cross term averages to zero:

$$
D\big(\mathcal P\,\|\,\mathcal P_\theta\big) = D\big(p_{t_{\rm end}}\,\|\,\mathcal N\big) + \frac{1}{4D}\int\Big\langle\big(a - a_\theta\big)^2\Big\rangle du
$$

**Step 4: insert the drifts.** By Anderson's theorem the noising process played backward is the reverse-time equation with the exact score, so $a - a_\theta = 2D\,(s_t - s_\theta)$, and with $D = 1$ the second line of the box follows.

**Step 5: from paths to end points.** A path consists of its end point and the rest. The relative entropy of the pair is the relative entropy of the end points plus the average relative entropy of the rest given the end point, which is not negative. Leaving out the rest can only lower it.

- The cross term of step 3 vanishes because the noise is evaluated before the step it causes. This is the convention that the Euler integrator uses.
- The bound is not tight. Errors of the score at one time can be corrected by the noise at later times.
:::

```{code-cell} python
:tags: [hide-input]
# both sides of the bound for the learned score, between t_min and t_end
bound = kl_t[-1] + np.sum(np.diff(ts) * score_err[1:])
counts, edges = np.histogram(x_learned, bins=60, range=(-1.8, 1.8))
g = counts / counts.sum()
cdf_min = np.interp(edges, xg, np.cumsum(p_table[0]) * dxg)
f = np.diff(cdf_min) / (cdf_min[-1] - cdf_min[0])
ok = (f > 1e-6) & (g > 0)
print(f"relative entropy of the data (noised to t_min) from the generated sample: {np.sum(f[ok] * np.log(f[ok] / g[ok])):.4f}")
print(f"bound from the integrated error of the score:                              {bound:.4f}")
print(f"what is left of the data at t_end:                                         {kl_t[-1]:.1e}")
```

The inequality holds with room to spare: 0.007 against 0.024. A bound on whole paths is not tight for their end points.

Three statements of Module 6 are in this result.

- **Noising is relaxation.** The forward process is the spontaneous relaxation of an ensemble in a trap. The free energy that it dissipates is the relative entropy of the first figure.
- **Generation is a driven process.** The reversed process restores that free energy. It can, because its potential $2w_t - U_{\rm trap}$ changes in time along a prescribed protocol, like the moving trap of [Lecture 6.6](../6_kinetics/06_fluctuation_theorems.md). The information needed to separate the data again was not destroyed. It is stored in the protocol, which is what the network learns.
- **The loss compares two movies.** In Lecture 6.6 the dissipated work was $k_BT$ times the relative entropy between the forward paths and the reversed ones. The training loss of a diffusion model is a relative entropy of the same kind: it measures how easily a movie of the generation can be told from a movie of the noising played backward. With a perfect score the two cannot be told apart.

### Diffusion models of molecular structure

For a molecule, $\mathbf x$ is the list of the coordinates of its atoms or residues, the data are known structures, and the network that predicts the noise takes the chemical identity of the molecule as a condition. Since 2022 this has become the standard way to generate molecular structures.

```{list-table}
:header-rows: 1
:widths: 24 40 36

* - Model
  - Generates
  - Trained on
* - AlphaFold 3 (2024)
  - the positions of all atoms of a complex of proteins, nucleic acids, ions and ligands, given the sequences
  - experimental structures of the Protein Data Bank, and predicted structures
* - RFdiffusion (2023)
  - protein backbones, as a position and an orientation for each residue; given a motif, a target to bind, or a symmetry
  - experimental structures of the Protein Data Bank
* - Chroma (2023)
  - backbones and sequences of proteins, steered by constraints on shape, symmetry or class
  - experimental structures of the Protein Data Bank
* - DiffDock (2023)
  - the position, orientation and torsion angles of a ligand on a protein
  - experimental structures of protein-ligand complexes
* - Distributional Graphormer (2024), BioEmu (2025)
  - an ensemble of conformations for a protein sequence
  - molecular dynamics simulations, with energy functions or measured stabilities
```

AlphaFold 2 (2021) predicted one structure for a sequence with a network that had no noise in it. AlphaFold 3 replaced its last part by a diffusion model, which generates several candidate structures that are then ranked. RFdiffusion turns the same idea toward design: the noise is denoised into a backbone that no natural protein has, and a sequence that folds into it is designed afterward.

#### What changes in three dimensions

- **Symmetry.** A rotated or translated molecule is the same molecule, so the density must be invariant and the score, a vector on every atom, must rotate with the molecule. Some models build this into the network, as the descriptors of [Appendix B6](06_coarse_graining.md) did. Others, AlphaFold 3 among them, learn it from randomly rotated copies of the data.
- **Other spaces.** An orientation is a point on the group of rotations and a torsion angle is a point on a circle. Brownian motion and the Smoluchowski equation exist on such spaces, and the reversal goes through unchanged. RFdiffusion diffuses the orientations of the residues, and DiffDock the torsion angles of the ligand.
- **Conditioning as a force.** By Bayes' rule the score of the structures $\mathbf x$ that satisfy a condition $c$ is the unconditional score plus a second force that pulls toward the condition:

$$
\nabla\ln p_t(\mathbf x\,|\,c) = \nabla\ln p_t(\mathbf x) + \nabla\ln p_t(c\,|\,\mathbf x)
$$

- **Guidance.** Many models multiply the second force by a factor larger than one, or reduce the noise during generation. Both sharpen the samples and reduce their diversity, as lowering a temperature would. This is a deliberate departure from the distribution of the training data.

#### What these models sample

A diffusion model samples the distribution of its training set. For structure prediction and design that set is the Protein Data Bank.

- **The data are not an ensemble.** Each protein contributes one or a few structures, determined in a crystal or in vitreous ice. The distribution over this data set is a distribution over proteins. It is not a Boltzmann distribution over the conformations of one protein.
- **There is no temperature in the model.** Nothing in the training refers to an energy function or to $k_BT$. The spread of the samples for one sequence reflects what the model is unsure about. It often correlates with flexibility, and it is not a thermal ensemble: it cannot say how a population changes between 300 K and 350 K.
- **Ensemble models change the data.** Models that aim at equilibrium ensembles are trained on molecular dynamics, and then inherit the force field and every state that the simulations did not reach. BioEmu is in addition adjusted to reproduce measured folding stabilities.
- **The density of a diffusion model can be evaluated,** through the divergence of its probability flow (Appendix B8), so its samples can in principle be reweighted with $e^{-\beta U}/q$. For large molecules the effective sample size is the obstacle.
- **The questions of Appendix B8 apply:** were the training data at equilibrium, can the samples be reweighted, are the populations right or only the locations of the states, and does the model find states that its training set does not contain?

### The course in one page

The last two lectures used something from every module, which is a fair summary of the course.

```{list-table}
:header-rows: 1
:widths: 24 38 38

* - Lecture
  - Idea
  - Where it appeared in Appendices B8 and B9
* - [1.2 Random variables](../1_stats/Random_Variables.md)
  - change of variables; the Gaussian as the sum of many small kicks
  - the density of a flow; noise as the common starting point
* - [1.4 Entropy](../1_stats/Entropy.md)
  - relative entropy and its asymmetry
  - training by energy against training by example
* - [2.2 Free energies](../2_thermo/02_FreeEnergies.md)
  - the free energy is a minimum at equilibrium
  - the objective $F[q]$; noising dissipates free energy
* - [3.2 Canonical ensemble](../3_ensembles/nvt.md)
  - $p = e^{-\beta U}/Z$, and $Z$ is the hard part
  - the target; the score needs no $Z$; the mean weight gives it
* - [4.2 Monte Carlo](../4_ising/01_MC.md)
  - importance sampling; the curse of dimensionality
  - reweighting a generator; why bumps on a grid do not scale
* - [4.4 Mean field](../4_ising/03_MF.md)
  - a trial distribution that can be handled
  - a flow is a far more flexible one
* - [5.2 Liquids](../5_fluids/02_liquids.md)
  - the potential of mean force
  - the score is its force
* - [5.6 Free energy](../5_fluids/06_free_energy.md)
  - free-energy perturbation needs overlap
  - a generator is a perturbation with a map that creates the overlap
* - [6.1 Langevin](../6_kinetics/01_langevin.md), [6.2 Fokker-Planck](../6_kinetics/02_fokker_planck.md)
  - the Ornstein-Uhlenbeck process; the probability current
  - the forward process; the reverse-time equation
* - [6.4 Rates](../6_kinetics/04_rates.md)
  - crossing a barrier takes a time $\propto e^{\beta\Delta U}$
  - why generators are wanted; why training by energy collapses
* - [6.6 Fluctuation theorems](../6_kinetics/06_fluctuation_theorems.md)
  - $\langle e^{-\beta W}\rangle = e^{-\beta\Delta F}$; dissipation is a relative entropy of paths
  - importance weights; the training loss of a diffusion model
* - [B1 Inference](01_bayes_maxent.md)
  - fitting a model is maximizing a likelihood
  - training by example
* - [B3 Boltzmann machines](03_boltzmann_machines.md)
  - learn an energy, and sample it by Monte Carlo
  - learn the force, and no sampling is needed to train
* - [B5 Variational methods](05_variational.md)
  - $F[q] \ge F$
  - training by energy
* - [B6 Learning energy functions](06_coarse_graining.md)
  - least squares returns a conditional mean
  - flow matching and denoising score matching
```

### Summary

```{list-table}
:header-rows: 1
:widths: 22 38 40

* - Idea
  - Equation
  - Meaning
* - Forward process
  - $x_t = \alpha_tx_0 + \sigma_t\varepsilon$, $\alpha_t = e^{-t}$, $\sigma_t^2 = 1 - e^{-2t}$
  - data relax into Gaussian noise in a harmonic trap
* - Score
  - $s_t = \partial\ln p_t/\partial x$
  - the mean force of the noised data; no partition function
* - Reverse-time equation
  - $dx/du = x + 2s_t + \sqrt2\,\eta$
  - Langevin dynamics that turns noise into data
* - Probability flow
  - $dx/du = x + s_t$
  - the same densities without noise: a continuous normalizing flow
* - Denoising score matching
  - $\langle(\varepsilon_\theta - \varepsilon)^2\rangle \to \min$, $s_t = -\varepsilon_\theta/\sigma_t$
  - the score by regression on noised data
* - Bound
  - $D(p_0\,\|\,q_\theta) \le D(\mathcal P\,\|\,\mathcal P_\theta)$
  - the loss is a relative entropy between movies
```

Further reading: J. Sohl-Dickstein, E. A. Weiss, N. Maheswaranathan and S. Ganguli, *Deep unsupervised learning using nonequilibrium thermodynamics*, Proc. ICML (2015); J. Ho, A. Jain and P. Abbeel, *Denoising diffusion probabilistic models*, NeurIPS (2020); Y. Song and S. Ermon, *Generative modeling by estimating gradients of the data distribution*, NeurIPS (2019); Y. Song and coworkers, *Score-based generative modeling through stochastic differential equations*, ICLR (2021); B. D. O. Anderson, Stoch. Proc. Appl. **12**, 313 (1982); A. Hyvärinen, J. Mach. Learn. Res. **6**, 695 (2005); P. Vincent, Neural Comput. **23**, 1661 (2011); J. Ho and T. Salimans, *Classifier-free diffusion guidance*, arXiv:2207.12598 (2022); G. Raya and L. Ambrogioni, *Spontaneous symmetry breaking in generative diffusion models*, NeurIPS (2023); G. Biroli, T. Bonnaire, V. de Bortoli and M. Mézard, Nat. Commun. **15**, 9957 (2024); E. Hoogeboom, V. G. Satorras, C. Vignac and M. Welling, *Equivariant diffusion for molecule generation in 3D*, Proc. ICML (2022); J. Yim and coworkers, *SE(3) diffusion model with application to protein backbone generation*, Proc. ICML (2023); J. Jumper and coworkers, Nature **596**, 583 (2021); J. Abramson and coworkers, Nature **630**, 493 (2024); J. L. Watson and coworkers, Nature **620**, 1089 (2023); J. B. Ingraham and coworkers, Nature **623**, 1070 (2023); G. Corso and coworkers, *DiffDock*, ICLR (2023); M. Arts and coworkers, J. Chem. Theory Comput. **19**, 6151 (2023); S. Zheng and coworkers, Nat. Mach. Intell. **6**, 558 (2024); S. Lewis and coworkers, Science, eadv9817 (2025).

This is the last lecture of the notes. It began with a Brownian particle in a trap and ended with a protein structure, and on the way it used the Gaussian of Module 1, the free energy of Module 2, the Boltzmann distribution of Module 3 and the Langevin equation of Module 6. The methods will change. These ideas are the ones they are built from.

### Problems

Problems 1 to 5 come with worked solutions. Problems 6 to 8 are for class and homework, without solutions.

#### Problem 1: Reversing a Gaussian

The data are Gaussian with mean $\mu_0$ and variance $s_0^2$.

(a) Write the reverse-time equation and show that the mean and the variance of the reversed process retrace the forward ones. (b) Solve the probability-flow equation and show that it is a linear map from the noise to the data. (c) What do the two equations become for $\mu_0 = 0$ and $s_0 = 1$?

:::{admonition} **Solution**
:class: dropdown solution

**(a)** The noised data are Gaussian with $m_t = \mu_0e^{-t}$ and $v_t = s_0^2e^{-2t} + 1 - e^{-2t}$, so $s_t(x) = -(x - m_t)/v_t$ and

$$
\frac{dx}{du} = x - \frac{2\,(x - m_t)}{v_t} + \sqrt2\,\eta(u)
$$

Averaging, the mean $\bar x$ of the reversed process obeys $d\bar x/du = \bar x - 2(\bar x - m_t)/v_t$, which at $\bar x = m_t$ is $d\bar x/du = m_t$. The forward mean obeys $dm/dt = -m$, so the reversed mean retraces it. The variance obeys $dv/du = 2v - 4v/v_t + 2$, which at $v = v_t$ is $2v_t - 2$: the forward equation $dv/dt = -2v + 2$ with the sign of time reversed.

**(b)** The probability-flow equation is $dx/du = x - (x - m_t)/v_t$. Try $x = m_t + c\sqrt{v_t}$ with a constant $c$. Then, with $du = -dt$,

$$
\frac{dx}{du} = -\dot m_t - \frac{c\,\dot v_t}{2\sqrt{v_t}} = m_t + \frac{c\,(v_t - 1)}{\sqrt{v_t}}
$$

and the right side of the equation is $m_t + c\sqrt{v_t} - c/\sqrt{v_t}$, which is the same. So $(x - m_t)/\sqrt{v_t}$ is constant along a trajectory, and

$$
x_0 = \mu_0 + s_0\,\frac{x_t - m_t}{\sqrt{v_t}}
$$

At large $t$ this is $x_0 = \mu_0 + s_0z$ with $z$ the noise: the affine flow of Appendix B8, found by a differential equation.

**(c)** The data are already the equilibrium distribution of the trap. Then $v_t = 1$, the score is $-x$, and the reverse-time equation is $dx/du = -x + \sqrt2\,\eta$, the forward equation: at equilibrium a movie looks the same in both directions, which is detailed balance. The probability flow is $dx/du = 0$: the current vanishes at equilibrium, and the probability fluid is at rest although every particle moves.
:::

#### Problem 2: When a diffusion model decides

The data are two points, $x_0 = \pm a$, with equal weight, as in the example on denoising.

(a) At which time $t^*$ does the density $p_t$ change from one peak to two? (b) Show that the positions of the peaks obey the self-consistency equation of a magnet. (c) What does the reversed process do as $t \to 0$?

:::{admonition} **Solution**
:class: dropdown solution

**(a)** The density has a single peak at $x = 0$ as long as the score has a negative slope there. From the example,

$$
\frac{\partial s_t}{\partial x}\Big|_{x=0} = \frac{1}{\sigma_t^2}\Big[\frac{\alpha_t^2a^2}{\sigma_t^2} - 1\Big]
$$

which changes sign at $\alpha_ta = \sigma_t$: the two peaks appear when the separation of the noised data points exceeds the width of the noise. With $\alpha_t^2 = e^{-2t}$ and $\sigma_t^2 = 1 - e^{-2t}$,

$$
t^* = \tfrac12\ln\big(1 + a^2\big)
$$

For $a = 1$ this is $t^* = 0.35$.

**(b)** The peaks and the minimum between them are where the score vanishes, $x = \alpha_ta\tanh(\alpha_ta\,x/\sigma_t^2)$. Measure the position in units of the noised data point, $x = \alpha_ta\,m$:

$$
m = \tanh\Big(\frac{\alpha_t^2a^2}{\sigma_t^2}\,m\Big)
$$

This is the mean-field equation $m = \tanh(\beta qJm)$ of [Lecture 4.4](../4_ising/03_MF.md), with $\alpha_t^2a^2/\sigma_t^2$ in the place of $T_c/T$. Above $t^*$ the only solution is $m = 0$: a point has not chosen. Below $t^*$ there are two more solutions, the potential of mean force $w_t$ has two minima like the free energy of the magnet below $T_c$, and a point commits to one of them. **Generation passes through a symmetry-breaking transition, with the noise level in the role of the temperature.**

**(c)** As $t \to 0$, $\sigma_t \to 0$ and $\alpha_t \to 1$. The hyperbolic tangent becomes the sign of $x$, and the score is $(\pm a - x)/\sigma_t^2$: a harmonic force toward the nearer data point with a stiffness that diverges. The reversed process ends exactly at $+a$ or $-a$. With the exact score of a finite data set a diffusion model returns its training points.
:::

#### Problem 3: The best denoiser for Gaussian data

The data are Gaussian with mean zero and variance $s_0^2$.

(a) Find the function $\varepsilon_\theta(x, t)$ that minimizes the denoising loss. (b) Find the value of the loss at the minimum. (c) Interpret the limits $t \to 0$ and $t \to \infty$.

:::{admonition} **Solution**
:class: dropdown solution

**(a)** The minimum is the conditional mean, $\varepsilon_\theta = -\sigma_ts_t$. With $s_t = -x/v_t$ and $v_t = \alpha_t^2s_0^2 + \sigma_t^2$,

$$
\varepsilon_\theta(x, t) = \frac{\sigma_t}{v_t}\,x
$$

a linear function of the noised position.

**(b)** The loss at the minimum is the variance of the noise around its conditional mean, $1 - \sigma_t^2\langle s_t^2\rangle$. With $\langle x^2\rangle = v_t$,

$$
\mathcal L_{\min}(t) = 1 - \frac{\sigma_t^2}{v_t} = \frac{\alpha_t^2s_0^2}{\alpha_t^2s_0^2 + \sigma_t^2}
$$

the fraction of the variance of $x_t$ that comes from the data.

**(c)** As $t \to 0$ the noise is small against the spread of the data, the noised point says almost nothing about the noise, and the loss approaches 1, the value for a guess of zero. As $t \to \infty$ the point is all noise, $\varepsilon_\theta = x$, and the loss approaches zero. The loss is small where the task is easy, which is why practical losses weight the times.
:::

#### Problem 4: A wrong score and the bound

The data are already the equilibrium distribution of the trap, $p_0 = \mathcal N$. A model has the score $s_\theta = -\kappa x$ at all times, with $\kappa \ne 1$.

(a) Evaluate the bound of the box for a generation of duration $t_{\rm end}$. (b) Find the distribution of the generated samples for long $t_{\rm end}$ and its relative entropy from the data. (c) Compare the two for $\kappa = 1.2$.

:::{admonition} **Solution**
:class: dropdown solution

**(a)** The noised data are $\mathcal N$ at all times, so the exact score is $-x$, the first term of the bound vanishes, and

$$
D\big(\mathcal P\,\|\,\mathcal P_\theta\big) = \int_0^{t_{\rm end}}(\kappa - 1)^2\langle x^2\rangle\,dt = (\kappa - 1)^2\,t_{\rm end}
$$

It grows without limit with the duration.

**(b)** The generating equation is $dx/du = x - 2\kappa x + \sqrt2\,\eta = -(2\kappa - 1)\,x + \sqrt2\,\eta$, an Ornstein-Uhlenbeck process whose stationary variance is $v = 1/(2\kappa - 1)$. From the formula for two Gaussians,

$$
D\big(p_0\,\|\,q_\theta\big) = \tfrac12\Big(\frac1v - 1 + \ln v\Big) = \kappa - 1 - \tfrac12\ln(2\kappa - 1)
$$

**(c)** For $\kappa = 1.2$: $D(p_0\,\|\,q_\theta) = 0.2 - \tfrac12\ln1.4 = 0.032$, and the bound is $0.04\,t_{\rm end}$, which is 0.16 for $t_{\rm end} = 4$. The bound holds and is far from tight. Two movies with different drifts become easier to tell apart the longer they run, while the end point forgets the early errors, because the noise of the later steps corrects them.
:::

#### Problem 5: Guidance is a temperature

A model has the exact score of Gaussian data with mean zero and variance $s_0^2$, and the data are at equilibrium in the sense that $t$ is small and the noise is negligible. To sharpen its samples, the score is multiplied by a factor $\lambda > 1$ in a Langevin equation $dx/du = \lambda\,s_0(x) + \sqrt2\,\eta$.

(a) Which distribution does this equation sample? (b) Express the result as a change of temperature. (c) What does the same factor do to the populations of two states with a free energy difference $\Delta F$?

:::{admonition} **Solution**
:class: dropdown solution

**(a)** The drift is $\lambda\,\partial\ln p_0/\partial x = \partial\ln p_0^\lambda/\partial x$. A Langevin equation with $D = 1$ whose drift is the gradient of $\ln\pi$ has the stationary distribution $\pi$ (Lecture 6.2), so the equation samples

$$
\pi(x) \propto p_0(x)^\lambda \propto e^{-\lambda x^2/2s_0^2}
$$

a Gaussian with the variance $s_0^2/\lambda$.

**(b)** If the data are Boltzmann distributed, $p_0 \propto e^{-U/k_BT}$, then $p_0^\lambda \propto e^{-U/(k_BT/\lambda)}$: the samples are those of the same energy function at the temperature $T/\lambda$.

**(c)** The ratio of the populations changes from $e^{-\beta\Delta F}$ to approximately $e^{-\lambda\beta\Delta F}$, if the states have similar widths. With $\beta\Delta F = 1.2$ and $\lambda = 2$ the minor state falls from 23% to 8%. Sharpened samples look better one by one, and their populations are those of a colder system.
:::

#### Problem 6: Noise and generation in the widget

Use the widget of this lecture.

(a) Run the noising for each of the three data sets. At which time can you no longer tell where a point started? Compare with the time at which the signal $e^{-t}$ times the distance between the clusters equals the noise $\sigma_t$.
(b) Generate with noise and with the probability flow from the same starting points. Which features of the two sets of final points agree, and which differ?
(c) Step through a generation and find the time at which the points commit to a cluster. Compare with Problem 2.

#### Problem 7: A diffusion model with the wrong populations

Train the bump model of this lecture on 1000 examples from each well of the double well, as in Appendix B8.

(a) What populations do the generated samples have?
(b) Evaluate the density of the generated samples with the probability-flow equation: integrate $d\ln q/du = -\partial(x + s_\theta)/\partial x$ along each trajectory, starting from the density of the noise.
(c) Reweight the samples with $e^{-\beta U}/q$. Report the effective sample size, the population of the right well and $\ln Z$, and compare with the flow of Appendix B8.

#### Problem 8: Memorization and capacity

Repeat the calculation with 12 data points of this lecture.

(a) Verify the exact score of the 12 points against the formula of the example on denoising, extended to 12 points, at $t = 0.05$, 0.3 and 1.
(b) Train the bump model with 30, 59 and 118 bumps in $x$. How does the median distance of a generated point to the nearest data point change?
(c) A network with $10^9$ parameters could represent the exact score of its training set. Suggest two reasons why trained models do not, and one experiment that would detect a model that does.
