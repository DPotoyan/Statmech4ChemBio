---
kernelspec:
  name: python3
  display_name: Python 3
---

# Random variables and distributions

[Slides for this lecture](https://dpotoyan.github.io/Statmech4ChemBio/slides/1_stats/Random_Variables.html)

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

- A **random variable** is a number attached to the outcome of a trial: the number of bound receptors, the time a ligand stays bound, the velocity of a molecule. Its **distribution** says how likely each value is.
- A discrete variable has **probabilities** $P(n)$ that sum to one. A continuous variable has a **probability density** $p(x)$: only $p(x)\,dx$ is a probability, and the density integrates to one. The **cumulative distribution** $F(x)$ is the probability of a value up to $x$.
- Two numbers summarize a distribution: the **mean** $\langle x\rangle$, where it is centered, and the **variance** $\sigma^2 = \langle x^2\rangle - \langle x\rangle^2$, how far it scatters. Means always add. Variances add for **independent** variables; otherwise the **covariance** enters.
- Four distributions cover most of this course. **Binomial**: how many of $N$ independent two-state molecules are in one state. **Poisson**: how many rare, independent events are counted. **Exponential**: how long until an event with a constant rate happens. **Gaussian**: a quantity built from many small contributions, or one with a quadratic energy.
- **Gaussian integrals**, $\int e^{-ax^2}dx = \sqrt{\pi/a}$ and the moments that follow from it, are the integrals of statistical mechanics. Every partition function of a classical gas or a harmonic spring is one of them.
- A density changes when the variable does: $p_Y(y) = p_X(x)\,|dx/dy|$. The factor $|dx/dy|$ keeps the probability of every interval the same in both variables.

:::

### One receptor, many numbers

A receptor on a cell surface binds a ligand from solution, holds it for a while, and lets it go. Single-molecule experiments record this as a signal that jumps between two levels. The figure is a simulation of such a record, for one receptor and for a patch of 20.

```{code-cell} python
:tags: [hide-input]
# fig: rv_trace
def receptor(p, T, rng, koff=1.0):
    """Switching times and states (1 bound, 0 free) of one receptor that is bound a fraction p of the time."""
    kon = koff * p / (1 - p)
    t, s = 0.0, int(rng.random() < p)
    times, states = [0.0], [s]
    while t < T:
        t += rng.exponential(1 / (koff if s else kon))      # the time to the next switch
        s = 1 - s
        times.append(t); states.append(s)
    return np.array(times), np.array(states)

rng = np.random.default_rng(4)
p_bound, N_rec, T_long = 0.25, 20, 2000.0
records = [receptor(p_bound, T_long, rng) for _ in range(N_rec)]
grid = np.arange(0, T_long, 0.05)
on = np.array([s[np.searchsorted(t, grid, side="right") - 1] for t, s in records])   # receptor by time
n_bound = on.sum(axis=0)
dwells = np.concatenate([np.diff(t)[s[:-1] == 1] for t, s in records])               # every time bound

fig, (ax, bx) = plt.subplots(2, 1, figsize=(9.5, 4.3), sharex=True, gridspec_kw={"height_ratios": [1, 1.7], "hspace": 0.25})
show = grid < 60
ax.step(grid[show], on[0, show], where="post", color=TEAL, lw=2)
ax.set_yticks([0, 1]); ax.set_yticklabels(["free", "bound"]); ax.set_ylim(-0.25, 1.6)
t0, s0 = records[0]
k = np.argmax(np.where((s0[:-1] == 1) & (t0[1:] < 55), np.diff(t0), 0))               # the longest stay in view
ax.annotate("", xy=(t0[k], 1.25), xytext=(t0[k + 1], 1.25), arrowprops=dict(arrowstyle="<->", color="k", lw=1.2))
ax.text(t0[k + 1] + 0.8, 1.25, "time bound, $t$", va="center", fontsize=12.5)
bx.step(grid[show], n_bound[show], where="post", color=TEAL, lw=2)
bx.axhline(N_rec * p_bound, color=CARDINAL, ls="--", lw=1.8)
bx.text(60.5, N_rec * p_bound, "$Np = 5$", color=CARDINAL, va="center", fontsize=12.5)
bx.set_ylim(0, 12.5); bx.set_yticks([0, 5, 10]); bx.set_xlim(0, 60); bx.set_xlabel("time (s)"); bx.set_ylabel("number bound, $n$")
plt.show()
```

Fig. A simulated experiment on receptors that bind a ligand. Top: one receptor, free or bound; a bound ligand leaves at a rate of 1 s$^{-1}$, and the receptor is bound a quarter of the time. Bottom: the number bound among 20 such receptors, which act independently, with its average (red, dashed).

The record never repeats, yet it is not lawless. Three questions can be asked of it:

- **Is the receptor bound right now?** The answer is yes or no, and it is yes a quarter of the time. How is a yes-or-no answer turned into a number that can be averaged?
- **How long does a ligand stay?** Some visits are too short to see and one lasts several seconds. Is there a typical time, and how far do the times scatter around it?
- **How many of the 20 receptors are bound?** The count wanders around 5 and does not pass 10 in this minute. How wide is the band, and how does it change for 20,000 receptors?

Each question asks for a number that changes from one observation to the next. Such a number is a random variable, and this lecture is about how to describe one.

```{code-cell} python
:tags: [hide-input]
print(f"fraction of the time bound:  {on.mean():.3f}")
print(f"time bound:    mean {dwells.mean():.2f} s,  spread {dwells.std():.2f} s   ({dwells.size:,} visits)")
print(f"number bound:  mean {n_bound.mean():.2f},    spread {n_bound.std():.2f}")
```

These five numbers come from 2000 s of the simulated record. By the end of the lecture each of them is predicted from two inputs: the rate $k = 1$ s$^{-1}$ at which a ligand leaves and the probability $p = 1/4$ that a receptor is bound.

### Random variables and their distributions

A **random variable** $X$ assigns a number to every outcome in the sample space of Lecture 1.1. The lowercase $x$ stands for one of the values it can take. The **distribution** of $X$ lists how likely each value is.

| random variable | values | type | distribution (this lecture) |
| :-- | :-- | :-- | :-- |
| state of one receptor | 0 (free), 1 (bound) | discrete | two-state |
| number bound among $N$ receptors | $0, 1, \dots, N$ | discrete | binomial |
| number of molecules in a small volume | $0, 1, 2, \dots$ | discrete | Poisson |
| time a ligand stays bound | $t \ge 0$ | continuous | exponential |
| velocity of a molecule along $x$ | $-\infty < v_x < \infty$ | continuous | Gaussian |

- **A discrete variable takes values that can be listed.** Each value has a probability $P(x)$, and the probabilities sum to one.
- **A continuous variable takes any value in a range.** The probability of any single exact value is zero. What is finite is the probability of a small interval, $p(x)\,dx$, and $p(x)$ is called the **probability density**.

:::{important} **Distribution of a random variable**

$$
\text{discrete:}\quad \sum_x P(x) = 1
$$

$$
\text{continuous:}\quad \int p(x)\,dx = 1, \qquad P(a \le x \le b) = \int_a^b p(x)\,dx
$$

$$
\text{cumulative:}\quad F(x) = P(X \le x) = \int_{-\infty}^{x} p(x')\,dx', \qquad p(x) = \frac{dF}{dx}
$$

- $P(x)$: the probability that the variable takes the value $x$. It is a pure number between 0 and 1.
- $p(x)$: the probability density. $p(x)\,dx$ is the probability of finding the variable between $x$ and $x + dx$.
- A density has the units of $1/x$, and it can be larger than 1. For the time bound, $p(t)$ is in s$^{-1}$.
- $F(x)$: the **cumulative distribution**, the probability of a value no larger than $x$. It rises from 0 to 1, and the density is its slope. For a discrete variable it is the running sum of $P(x)$.
:::

```{code-cell} python
:tags: [hide-input]
# fig: rv_pmf_pdf
from scipy.stats import binom, poisson, norm

fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.5), gridspec_kw={"wspace": 0.28})
n = np.arange(0, 13)
P = binom.pmf(n, N_rec, p_bound)
ax.bar(n, P, width=0.72, color=TEAL, alpha=0.35)
ax.bar(5, P[5], width=0.72, color=TEAL)
ax.text(6.0, P[5] + 0.005, f"$P(5) = {P[5]:.2f}$", color=TEAL, fontsize=13, va="bottom")
ax.set_xlabel("number bound, $n$"); ax.set_ylabel("probability, $P(n)$"); ax.set_xticks(n[::2]); ax.set_ylim(0, 0.25)

t = np.linspace(0, 5, 400)
bx.plot(t, np.exp(-t), color=TEAL)
sel = (t >= 1) & (t <= 2)
bx.fill_between(t[sel], np.exp(-t[sel]), color=ORANGE, alpha=0.55, lw=0)
bx.annotate(r"$P(1 \leq t \leq 2) = 0.23$", xy=(1.5, 0.12), xytext=(2.2, 0.5), color=ORANGE, fontsize=13,
            arrowprops=dict(arrowstyle="-", color=ORANGE, lw=1.2))
bx.set_xlabel("time bound, $t$ (s)"); bx.set_ylabel(r"density, $p(t)$ (s$^{-1}$)"); bx.set_xlim(0, 5); bx.set_ylim(0, 1.05)
plt.show()
```

Fig. Left: the distribution of a discrete variable, the number bound among 20 receptors. Right: the density of a continuous variable, the time a ligand stays bound, with the probability of a stay between 1 and 2 s shaded (orange).

- **For a discrete variable, read the heights.** The bar at $n = 5$ says that 5 receptors are bound 20% of the time. All the bars together add up to 1.
- **For a continuous variable, read the areas.** The height at $t = 1$ s is not a probability. The shaded area is: 23% of the stays last between 1 and 2 s.
- **The area up to $x$ is the cumulative distribution.** In the right panel the area to the left of $t = 1$ s is $F(1\ \text{s}) = 0.63$, and the shaded area is $F(2\ \text{s}) - F(1\ \text{s})$. The value of $x$ where $F = 1/2$ is the **median**.
- **A density is a probability per unit of $x$.** If the ligand left five times faster, the density at $t = 0$ would be 5 s$^{-1}$, with the same total area of 1.

### Mean and variance

A full distribution is a function. Two numbers computed from it say most of what is needed: where the values are centered and how widely they scatter.

:::{important} **Mean and variance**

$$
\langle f(x)\rangle = \sum_x f(x)\,P(x) \quad\text{or}\quad \int f(x)\,p(x)\,dx
$$

$$
\sigma^2 = \big\langle (x - \langle x\rangle)^2\big\rangle = \langle x^2\rangle - \langle x\rangle^2
$$

- $\langle f(x)\rangle$: the **average** of any function of $x$, each value weighted by its probability. Also written $E[f(x)]$.
- $\langle x\rangle$: the **mean**, often written $\mu$.
- $\sigma^2$: the **variance**, the average squared distance from the mean. Its square root $\sigma$ is the **standard deviation**, in the units of $x$. In this course it is also called the spread, or the size of the **fluctuations**.
- Averaging is linear: $\langle a x + b\rangle = a\langle x\rangle + b$. Shifting a variable does not change its spread, and scaling it scales the spread: the variance of $ax + b$ is $a^2\sigma^2$.
:::

The mean $\langle x\rangle$ belongs to the distribution. An average over a finite set of measurements only estimates it, and how well it does is the subject of Lecture 1.3.

:::{note} **Example: a two-state molecule**

A receptor is bound with probability $p$ and free with probability $1 - p$. Assign the number $x = 1$ to bound and $x = 0$ to free. Find the mean and the variance of $x$.

**Solution.** There are two values to sum over:

$$
\langle x\rangle = 1\cdot p + 0\cdot(1 - p) = p, \qquad \langle x^2\rangle = 1^2\cdot p + 0^2\cdot(1 - p) = p
$$

$$
\sigma^2 = \langle x^2\rangle - \langle x\rangle^2 = p - p^2 = p\,(1 - p)
$$

The mean of a 0-or-1 variable is the probability of the 1: this is how a yes-or-no answer becomes a number that can be averaged. The variance is largest at $p = 1/2$, where $\sigma = 0.5$, and it vanishes at $p = 0$ and $p = 1$, where the receptor never changes. For $p = 1/4$, $\sigma = 0.43$: the spread is larger than the mean.
:::

### Two variables at once

Most questions involve more than one random variable: two binding sites on one protein, the position and the velocity of a molecule. The joint, marginal and conditional probabilities of Lecture 1.1 carry over to values:

- **Joint** $p(x, y)$: the density of finding the first variable at $x$ and the second at $y$.
- **Marginal** $p(x) = \int p(x, y)\,dy$: the density of $x$ whatever $y$ is. A sum replaces the integral for discrete variables.
- **Independent** variables have a joint density that factorizes, $p(x, y) = p(x)\,p(y)$. Then every average of a product factorizes too: $\langle x y\rangle = \langle x\rangle\langle y\rangle$.

:::{important} **Covariance, and the variance of a sum**

$$
\text{cov}(x, y) = \big\langle (x - \langle x\rangle)(y - \langle y\rangle)\big\rangle = \langle x y\rangle - \langle x\rangle\langle y\rangle
$$

$$
\langle x + y\rangle = \langle x\rangle + \langle y\rangle \qquad\qquad \sigma^2_{x+y} = \sigma_x^2 + \sigma_y^2 + 2\,\text{cov}(x, y)
$$

- $\text{cov}(x, y)$: the **covariance**. It is positive when $x$ and $y$ tend to be above their means together, negative when one tends to be high while the other is low.
- Means add, always. **Variances add only when the covariance is zero**, which is the case for independent variables.
- $\rho = \text{cov}(x, y)/(\sigma_x\sigma_y)$: the **correlation coefficient**, the covariance on a scale from $-1$ to $1$.
:::

```{code-cell} python
:tags: [hide-input]
# fig: rv_correlation
rng = np.random.default_rng(2)
fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), gridspec_kw={"wspace": 0.12})
for ax, rho, col in zip(axes, [0.0, 0.6, -0.9], [PURPLE, TEAL, ORANGE]):
    x, y = rng.multivariate_normal([0, 0], [[1, rho], [rho, 1]], 500).T
    ax.plot(x, y, "o", color=col, ms=3.5, alpha=0.55, mew=0)
    ax.text(0.04, 0.93, rf"$\rho = {rho:g}$", transform=ax.transAxes, fontsize=14, va="center")
    ax.set_xlim(-3.6, 3.6); ax.set_ylim(-3.6, 3.6); ax.set_aspect("equal")
    ax.set_xticks([-2, 0, 2]); ax.set_yticks([-2, 0, 2] if ax is axes[0] else []); ax.set_xlabel("$x$")
axes[0].set_ylabel("$y$")
plt.show()
```

Fig. Five hundred samples of two variables, each with mean 0 and variance 1, for three values of the correlation coefficient $\rho$.

- **The marginals are the same in all three panels.** Projected on either axis, every cloud is the same bell. The covariance is information about the pair that neither variable holds alone.
- **Correlation narrows or widens a sum.** The variance of $x + y$ is $2 + 2\rho$: 2 for the independent pair, 3.2 for $\rho = 0.6$, and only 0.2 for $\rho = -0.9$, where the two fluctuations nearly cancel.

:::{note} **Example: two binding sites on a dimer**

A dimer has two identical binding sites, each occupied half of the time. Let $x_1$ and $x_2$ be 1 when a site is occupied and 0 when it is empty. Compare the fluctuations of the number bound, $n = x_1 + x_2$, for (a) independent sites and (b) cooperative sites, where the dimer is found empty 40% of the time, full 40% of the time, and with one ligand 20% of the time.

**Solution.** In both cases $\langle x_i\rangle = 1/2$ and $\sigma_{x_i}^2 = 1/4$ for each site, so $\langle n\rangle = 1$. The product $x_1 x_2$ is 1 only when the dimer is full, so $\langle x_1 x_2\rangle = P(\text{full})$.

(a) Independent sites: $P(\text{full}) = \frac{1}{2}\cdot\frac{1}{2} = 0.25$, the covariance is $0.25 - 0.25 = 0$, and $\sigma_n^2 = \frac{1}{4} + \frac{1}{4} = 0.5$.

(b) Cooperative sites: $P(\text{full}) = 0.4$, the covariance is $0.4 - 0.25 = 0.15$, so $\rho = 0.6$ and $\sigma_n^2 = \frac{1}{4} + \frac{1}{4} + 2(0.15) = 0.8$.

The average occupation is the same. Cooperativity shows up only in the fluctuations: the sites fill and empty together, and the number bound swings more widely. Lecture 3.5 turns this observation into a way to measure cooperativity.
:::

### Four distributions to know

The same few distributions return throughout the course, because the same few situations do. The table is a map of this section.

| distribution | the variable | where it comes from | set by |
| :-- | :-- | :-- | :-- |
| binomial | how many of $N$ | $N$ independent two-state units | $N$, $p$ |
| Poisson | how many, with no upper limit | many independent chances, each one rare | $\lambda$ |
| exponential | how long until | an event with a constant rate and no memory | $k$ |
| Gaussian | how much | many small independent contributions; a quadratic energy | $\mu$, $\sigma$ |

#### Binomial: how many of N

Take $N$ receptors, each bound with probability $p$ independently of the others, and let $n = x_1 + x_2 + \dots + x_N$ be the number bound. Its mean and variance need no new calculation. Means add, and for independent variables variances add, so the result for one two-state molecule is multiplied by $N$:

$$
\langle n\rangle = N p, \qquad \sigma_n^2 = N p\,(1 - p)
$$

The full distribution is a count. A particular set of $n$ bound and $N - n$ free receptors has the probability $p^n(1 - p)^{N - n}$ by the product rule, and there are $\Omega(N, n)$ such sets (Lecture 1.1).

:::{important} **Binomial distribution**

$$
P(n) = \frac{N!}{n!\,(N - n)!}\,p^n\,(1 - p)^{N - n}
$$

$$
\langle n\rangle = N p, \qquad \sigma_n^2 = N p\,(1 - p)
$$

- $N$: the number of independent units. $p$: the probability that one unit is in the state being counted.
- $n$: the number of units found in that state, from 0 to $N$.
- For $p = 1/2$ it is $\Omega(N, n)/2^N$, the gas in two halves of a box.
- The relative fluctuation, $\sigma_n/\langle n\rangle = \sqrt{(1 - p)/(N p)}$, falls as $1/\sqrt{N}$.
:::

```{code-cell} python
:tags: [hide-input]
# fig: rv_binomial
fig, ax = plt.subplots(figsize=(7.4, 3.5))
n = np.arange(0, 21)
for p, col, (tx, ty) in zip([0.1, 0.25, 0.5], [ORANGE, TEAL, PURPLE], [(3.3, 0.265), (6.6, 0.185), (12.3, 0.15)]):
    ax.vlines(n, 0, binom.pmf(n, 20, p), color=col, lw=1.6, alpha=0.5)
    ax.plot(n, binom.pmf(n, 20, p), "o", color=col, ms=6.5)
    ax.text(tx, ty, f"$p = {p}$", color=col, fontsize=13)
ax.set_xlabel("number bound, $n$, among $N = 20$"); ax.set_ylabel("$P(n)$")
ax.set_xticks(n[::2]); ax.set_ylim(0, 0.31); ax.set_xlim(-0.6, 20.6)
plt.show()
```

Fig. The binomial distribution for 20 receptors at three occupancies $p$.

- **The peak sits at $Np$.** It moves from 2 to 5 to 10 as the occupancy rises.
- **The spread is largest at half occupancy.** $\sigma_n = \sqrt{N p (1 - p)}$ is 1.3, 1.9 and 2.2 for the three curves.
- **Low occupancy gives a lopsided distribution.** At $p = 0.1$ the count cannot go below zero but has a long tail upward.

:::{note} **Example: receptors on a cell and in a patch**

At a ligand concentration that leaves each receptor bound a quarter of the time, find the mean and the spread of the number bound (a) on a whole cell with 10,000 receptors and (b) in a membrane patch with 20.

**Solution.** With $p = 1/4$:

$$
\begin{aligned}
\text{(a)}\quad & \langle n\rangle = 10^4\cdot\tfrac{1}{4} = 2500, & \sigma_n &= \sqrt{10^4\cdot\tfrac{1}{4}\cdot\tfrac{3}{4}} = 43 \\
\text{(b)}\quad & \langle n\rangle = 20\cdot\tfrac{1}{4} = 5, & \sigma_n &= \sqrt{20\cdot\tfrac{1}{4}\cdot\tfrac{3}{4}} = 1.9
\end{aligned}
$$

The cell reads the concentration to within 1.7%, the patch to within 39%. This answers the third question about the record: the band around 5 is about 2 wide on each side, and for 20,000 receptors it would be 1.2% of the mean. A cell that must respond reliably to a few bound receptors has to cope with this noise.
:::

:::{tip} **Going further: moments by differentiating a sum**
:class: dropdown

The mean of the binomial distribution can also be found from its normalization. Write $q$ for $1 - p$ and treat $p$ and $q$ as separate variables for a moment. The binomial theorem gives

$$
\sum_{n=0}^{N}\frac{N!}{n!\,(N - n)!}\,p^n q^{N - n} = (p + q)^N
$$

Apply $p\,\partial/\partial p$ to both sides. On the left it brings down a factor $n$ in every term; on the right it gives $Np\,(p + q)^{N - 1}$. Setting $q = 1 - p$ at the end:

$$
\langle n\rangle = \sum_n n\,P(n) = N p
$$

Applying $p\,\partial/\partial p$ a second time gives $\langle n^2\rangle = Np + N(N - 1)p^2$, and so $\sigma_n^2 = Np(1 - p)$.

The trick is general: when the probabilities are the terms of a sum, derivatives of the sum with respect to a parameter produce the averages. In Lecture 3.1 the sum is the partition function $Z = \sum_i e^{-\beta E_i}$, and its derivatives with respect to $\beta$ give the mean energy and the size of the energy fluctuations.
:::

#### Poisson: counting rare events

Often $N$ is huge and unknown, $p$ is tiny, and only their product $\lambda = Np$ is known: the number of solute molecules in a small volume, the photons reaching a detector in a millisecond, the mutations in a genome in one division. Take the binomial distribution in the limit $N \to \infty$ with $\lambda = Np$ fixed. For $n \ll N$ the ratio $N!/(N - n)!$ is a product of $n$ factors close to $N$, and the last factor becomes an exponential:

$$
P(n) = \frac{N!}{(N - n)!}\,\frac{1}{n!}\left(\frac{\lambda}{N}\right)^{n}\left(1 - \frac{\lambda}{N}\right)^{N - n}
\;\longrightarrow\;
N^n\,\frac{1}{n!}\,\frac{\lambda^n}{N^n}\,e^{-\lambda}
$$

:::{important} **Poisson distribution**

$$
P(n) = \frac{\lambda^n}{n!}\,e^{-\lambda}, \quad n = 0, 1, 2, \dots \qquad\qquad \langle n\rangle = \lambda, \qquad \sigma_n^2 = \lambda
$$

- $\lambda$: the mean number of events, the only parameter. $N$ and $p$ have disappeared.
- **The variance equals the mean.** This is the fingerprint of independent rare events, and the relative fluctuation is $1/\sqrt{\lambda}$.
- $P(0) = e^{-\lambda}$: the probability that nothing is counted.
:::

```{code-cell} python
:tags: [hide-input]
# fig: rv_poisson
fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.5), gridspec_kw={"wspace": 0.25})
n = np.arange(0, 11)
for N, col, ms, ty in zip([6, 30, 300], [ORANGE, PURPLE, TEAL], [5, 6, 7], [0.30, 0.265, 0.23]):
    ax.plot(n[n <= N], binom.pmf(n[n <= N], N, 3 / N), "o", color=col, ms=ms)
    ax.text(5.9, ty, f"binomial, $N = {N}$", color=col, fontsize=12.5)
ax.plot(n, poisson.pmf(n, 3), "-", color=CARDINAL, lw=2, zorder=0)
ax.text(5.9, 0.195, r"Poisson, $\lambda = 3$", color=CARDINAL, fontsize=12.5)
ax.set_xlabel("$n$"); ax.set_ylabel("$P(n)$"); ax.set_ylim(0, 0.34)

n = np.arange(0, 21)
for lam, col, (tx, ty) in zip([0.6, 3, 10], [ORANGE, CARDINAL, TEAL], [(1.2, 0.5), (4.3, 0.215), (12.5, 0.12)]):
    bx.vlines(n, 0, poisson.pmf(n, lam), color=col, lw=1.6, alpha=0.5)
    bx.plot(n, poisson.pmf(n, lam), "o", color=col, ms=6)
    bx.text(tx, ty, rf"$\lambda = {lam}$", color=col, fontsize=13)
bx.set_xlabel("$n$"); bx.set_ylabel("$P(n)$"); bx.set_xticks(n[::4]); bx.set_ylim(0, 0.6)
plt.show()
```

Fig. Left: binomial distributions with the same mean $Np = 3$ and growing $N$ (orange, purple, teal points) against the Poisson distribution with $\lambda = 3$ (red). Right: the Poisson distribution for three values of $\lambda$.

- **Thirty chances are already many.** At $N = 30$ the binomial points are close to the Poisson line, and at $N = 300$ they sit on it.
- **Small $\lambda$ is all about zero and one.** For $\lambda = 0.6$ more than half of the probability is at $n = 0$.
- **Large $\lambda$ looks like a bell.** At $\lambda = 10$ the distribution is nearly symmetric, with a spread of $\sqrt{10} \approx 3$.

:::{note} **Example: one nanomolar in a bacterium**

A transcription factor is present at 1 nM in *E. coli*, a cell with a volume of about 1 fL. How many molecules does a cell hold, and what fraction of the cells hold none?

**Solution.** The mean number is the concentration times the volume times Avogadro's number:

$$
\lambda = (10^{-9}\ \text{mol/L})(10^{-15}\ \text{L})(6.02\times 10^{23}\ \text{mol}^{-1}) = 0.60
$$

Each of the many molecules in the culture has a tiny chance of being in this particular cell, so the count is Poisson distributed:

$$
P(0) = e^{-0.6} = 0.55, \quad P(1) = 0.6\,e^{-0.6} = 0.33, \quad P(n \ge 2) = 0.12
$$

A concentration of 1 nM means less than one molecule per cell. More than half of the cells have none at all, and "the concentration in the cell" describes the population, not any one cell.
:::

#### Exponential: waiting for an event

How long does a ligand stay bound? Suppose a bound ligand leaves with a probability $k\,dt$ in every short interval $dt$, the same whether it arrived a millisecond or a minute ago. The constant $k$ is the **rate** of leaving, the rate constant of chemical kinetics. Let $S(t)$ be the probability that the ligand is still bound at time $t$. To survive to $t + dt$ it must survive to $t$ and then not leave during $dt$:

$$
S(t + dt) = S(t)\,(1 - k\,dt) \quad\Longrightarrow\quad \frac{dS}{dt} = -k\,S \quad\Longrightarrow\quad S(t) = e^{-kt}
$$

The probability of leaving between $t$ and $t + dt$ is the probability of surviving to $t$ times $k\,dt$. That product is $p(t)\,dt$.

:::{important} **Exponential distribution**

$$
p(t) = k\,e^{-kt}, \quad t \ge 0 \qquad\qquad \langle t\rangle = \frac{1}{k}, \qquad \sigma_t = \frac{1}{k}
$$

- $k$: the rate of the event, in s$^{-1}$. Its inverse $\tau = 1/k$ is the mean waiting time, the **lifetime**.
- **The spread equals the mean.** Waiting times scatter as widely as they are long.
- $S(t) = e^{-kt}$: the probability that the event has not happened by time $t$. This **survival probability** is $1 - F(t)$. Half of the waits are shorter than the **half-life** $t_{1/2} = \ln 2/k$.
- **No memory**: the probability of waiting a further time $u$ is $e^{-ku}$, whatever the time already waited.
:::

```{code-cell} python
:tags: [hide-input]
# fig: rv_exponential
fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.5), gridspec_kw={"wspace": 0.3})
t = np.linspace(0, 6, 400)
ax.plot(t, np.exp(-t), color=CARDINAL)
ax.fill_between(t[t >= 3], np.exp(-t[t >= 3]), color=ORANGE, alpha=0.6, lw=0)
ax.annotate("5% of the stays\nare longer than $3/k$", xy=(3.5, 0.02), xytext=(3.0, 0.36), color=ORANGE, fontsize=12.5,
            arrowprops=dict(arrowstyle="-", color=ORANGE, lw=1.2))
ax.axvline(1, color=GRAY, lw=1.3, ls=":"); ax.text(1.08, 0.9, r"mean, $1/k$", fontsize=12.5)
ax.set_xlabel("time bound, $t$ (units of $1/k$)"); ax.set_ylabel("$p(t)$ (units of $k$)"); ax.set_xlim(0, 6); ax.set_ylim(0, 1.05)

counts, edges = np.histogram(dwells, bins=np.arange(0, 9.01, 0.5))
mid, dens = 0.5 * (edges[1:] + edges[:-1]), counts / (dwells.size * 0.5)
bx.semilogy(mid[counts > 0], dens[counts > 0], "o", color=TEAL, ms=7)
bx.semilogy(t * 1.5, np.exp(-t * 1.5), color=CARDINAL, lw=2)
bx.text(4.6, 0.03, r"$k\,e^{-kt}$", color=CARDINAL, fontsize=13); bx.text(0.5, 0.004, "simulated record", color=TEAL, fontsize=12.5)
bx.set_xlabel("time bound, $t$ (s)"); bx.set_ylabel(r"$p(t)$ (s$^{-1}$)"); bx.set_xlim(0, 9); bx.set_ylim(1e-4, 2)
plt.show()
```

Fig. Left: the exponential density, with its mean (dotted) and the 5% of stays longer than three lifetimes (orange). Right: the times bound in the simulated record of the first figure (points) against $k\,e^{-kt}$ with $k = 1$ s$^{-1}$ (red), on a logarithmic axis.

- **The most likely stay is the shortest one.** The density is highest at $t = 0$: the typical visit is brief, and the mean is held up by a few long ones.
- **On a logarithmic axis an exponential is a straight line.** Its slope is $-k$. This is how a rate constant is read from single-molecule data, and a bend in the line is the sign of more than one kind of bound state.
- **This answers the second question about the record.** The times scatter around $1/k = 1$ s with a spread of 1 s, as the printed numbers showed.

Counting and waiting are two views of the same process. If events happen independently at a constant rate $r$, the number counted in a window of length $T$ is Poisson distributed with $\lambda = rT$, and the wait between one event and the next is exponential with rate $r$. The probability of an empty window, $P(0) = e^{-rT}$, is the probability that the wait is longer than $T$.

:::{note} **Example: does a ligand that has stayed long leave soon?**

A ligand unbinds with $k = 0.5$ s$^{-1}$. (a) What is the probability that it stays bound for more than 6 s? (b) A ligand has already been bound for 6 s. What is the probability that it stays for 6 s more?

**Solution.** (a) The mean stay is $1/k = 2$ s, and 6 s is three lifetimes: $S(6\ \text{s}) = e^{-kt} = e^{-3} = 0.05$.

(b) The conditional probability is the ratio of two survival probabilities:

$$
P(t > 12\ \text{s}\,|\,t > 6\ \text{s}) = \frac{S(12\ \text{s})}{S(6\ \text{s})} = \frac{e^{-6}}{e^{-3}} = e^{-3} = 0.05
$$

The same as for a ligand that has just arrived. A molecule with a constant rate of leaving does not age. This is what a first-order rate law means at the level of one molecule.
:::

The widget runs the record of the first figure live. A pool of receptors binds and releases ligands; the bars collect the times bound and the number bound, and the red curves are the exponential and binomial predictions. Change the occupancy $p$ first and watch which histogram moves.

```{anywidget} ../widgets/binding_trace.mjs
{"p": 0.25, "N": 20}
```

- **The occupancy does not change how long a ligand stays.** The time bound depends only on the rate of leaving. A higher $p$ means that a free receptor waits less for its next ligand.
- **The number bound follows the binomial distribution.** Its mean and spread land on $Np$ and $\sqrt{Np(1 - p)}$ for every choice of $N$ and $p$.
- **A hundred receptors look steady, four look erratic.** The absolute spread grows as $\sqrt{N}$, but relative to the mean it shrinks as $1/\sqrt{N}$.

#### Gaussian: many small causes

The fourth distribution is the bell curve. It is fixed by its mean and its variance and by nothing else.

:::{important} **Gaussian (normal) distribution**

$$
p(x) = \frac{1}{\sqrt{2\pi\sigma^2}}\,\exp\!\left[-\frac{(x - \mu)^2}{2\sigma^2}\right], \quad \langle x\rangle = \mu, \quad \big\langle (x - \mu)^2\big\rangle = \sigma^2
$$

- $\mu$: the mean, where the peak is. $\sigma$: the standard deviation, the half-width of the peak.
- 68% of the probability lies within $\sigma$ of the mean, 95% within $2\sigma$, and 99.7% within $3\sigma$.
- $z = (x - \mu)/\sigma$ is the **standardized** variable: it has mean 0 and variance 1 for every Gaussian.
:::

It appears in this course for two reasons:

- **Sums of many independent contributions are Gaussian**, whatever the contributions are. This is the central limit theorem of Lecture 1.3, and it is why the binomial and Poisson distributions turn into bells when their means are large.
- **A quadratic energy gives a Gaussian.** In Lecture 3.1 the probability of a state at temperature $T$ will be found to be proportional to $e^{-E/k_BT}$. A kinetic energy $\frac{1}{2}mv_x^2$ or a spring energy $\frac{1}{2}\kappa x^2$ in the exponent is a Gaussian in $v_x$ or in $x$.

```{code-cell} python
:tags: [hide-input]
# fig: rv_gaussian
fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.5), gridspec_kw={"wspace": 0.28})
z = np.linspace(-4, 4, 500)
ax.plot(z, norm.pdf(z), color=TEAL)
ax.fill_between(z[abs(z) <= 2], norm.pdf(z[abs(z) <= 2]), color=TEAL, alpha=0.18, lw=0)
ax.fill_between(z[abs(z) <= 1], norm.pdf(z[abs(z) <= 1]), color=TEAL, alpha=0.35, lw=0)
ax.text(0, 0.16, "68%", ha="center", fontsize=13); ax.text(0, 0.02, "95%", ha="center", fontsize=13)
ax.annotate("", xy=(0, 0.243), xytext=(1, 0.243), arrowprops=dict(arrowstyle="<->", color="k", lw=1.2))
ax.text(0.5, 0.262, r"$\sigma$", ha="center", fontsize=14)
ax.set_xticks(range(-3, 4)); ax.set_xlabel(r"$z = (x - \mu)/\sigma$"); ax.set_ylabel(r"$p$ (units of $1/\sigma$)"); ax.set_ylim(0, 0.44)

kT, amu = 1.380649e-23 * 298, 1.66054e-27
v = np.linspace(-2400, 2400, 600)
for name, mass, col, (tx, ty) in [("N$_2$", 28.01, TEAL, (330, 1.15)), ("He", 4.003, ORANGE, (540, 0.56))]:
    s = np.sqrt(kT / (mass * amu))
    bx.plot(v, 1e3 * norm.pdf(v, 0, s), color=col)
    bx.text(tx, ty, f"{name}, $\\sigma = {s:.0f}$ m/s", color=col, fontsize=12.5)
bx.set_xlabel("velocity along $x$, $v_x$ (m/s)"); bx.set_ylabel(r"$p(v_x)$ ($10^{-3}$ s/m)"); bx.set_xlim(-2400, 2400); bx.set_ylim(0, 1.5)
plt.show()
```

Fig. Left: the Gaussian density in standardized form, with the probability within one and two standard deviations of the mean shaded. Right: the density of one velocity component of N$_2$ and He molecules at 298 K.

- **Three standard deviations hold nearly everything.** Only 0.3% of the probability lies beyond $3\sigma$, and the tails fall faster than any exponential.
- **The same temperature, different widths.** Both gases have $\sigma^2 = k_BT/m$. Helium, seven times lighter, has a distribution $\sqrt{7}$ times wider.

### Gaussian integrals

Averages over a Gaussian are integrals of $e^{-ax^2}$ times a power of $x$. Two of them are used so often that they are worth knowing by heart. The rest are in [Appendix A1](../appendix_a/a1_gaussian.md).

:::{important} **Gaussian integrals**

$$
\int_{-\infty}^{\infty} e^{-a x^2}\,dx = \sqrt{\frac{\pi}{a}} \qquad\qquad \int_{-\infty}^{\infty} x^2\,e^{-a x^2}\,dx = \frac{1}{2a}\sqrt{\frac{\pi}{a}}
$$

$$
\langle x^2\rangle = \frac{\int x^2\,e^{-a x^2}\,dx}{\int e^{-a x^2}\,dx} = \frac{1}{2a}
$$

- $a > 0$: the coefficient of $x^2$ in the exponent. For the Gaussian distribution $a = 1/(2\sigma^2)$.
- The first integral is the normalization: it is where the factor $1/\sqrt{2\pi\sigma^2}$ comes from.
- The second follows from the first by differentiating both sides with respect to $a$, which brings down a factor $-x^2$.
- Their ratio is the mean of $x^2$ for a density proportional to $e^{-ax^2}$.
- Any odd power of $x$ integrates to zero, by symmetry.
:::

:::{note} **Example: one velocity component of N$_2$**

At temperature $T$ the velocity of a molecule of mass $m$ along $x$ has a density proportional to $e^{-m v_x^2/2k_BT}$. Find the normalized density, the standard deviation of $v_x$ for N$_2$ at 298 K, and the mean kinetic energy of the motion along $x$.

**Solution.** The exponent is $-a v_x^2$ with $a = m/(2k_BT)$. The first integral gives the normalization and the ratio of the two gives the variance:

$$
p(v_x) = \sqrt{\frac{m}{2\pi k_BT}}\;e^{-m v_x^2/2k_BT}, \qquad \langle v_x^2\rangle = \frac{1}{2a} = \frac{k_BT}{m}
$$

For N$_2$, $m = 28.0 \times 1.66\times 10^{-27}$ kg $= 4.65\times 10^{-26}$ kg and $k_BT = 4.11\times 10^{-21}$ J, so $\sigma = \sqrt{k_BT/m} = 297$ m/s. The mean kinetic energy is

$$
\left\langle \tfrac{1}{2} m v_x^2\right\rangle = \tfrac{1}{2} m\,\frac{k_BT}{m} = \tfrac{1}{2} k_BT
$$

The mass has dropped out: every molecule carries $\frac{1}{2}k_BT$ per direction of motion, whatever it weighs. This is the equipartition theorem, which returns in Lecture 3.3.
:::

:::{tip} **Going further: where the $\sqrt{\pi}$ comes from**
:class: dropdown

Call the first integral $I$ and multiply it by itself, once with the variable $x$ and once with $y$:

$$
I^2 = \int_{-\infty}^{\infty}\!\!\int_{-\infty}^{\infty} e^{-a(x^2 + y^2)}\,dx\,dy
$$

This is an integral over the whole plane of a function that depends only on the distance $r = \sqrt{x^2 + y^2}$ from the origin. In polar coordinates the area element is $2\pi r\,dr$, and the extra factor $r$ makes the integral elementary:

$$
I^2 = \int_0^\infty e^{-a r^2}\,2\pi r\,dr = \frac{\pi}{a} \qquad\Longrightarrow\qquad I = \sqrt{\frac{\pi}{a}}
$$

The change from $dx\,dy$ to $2\pi r\,dr$ is a change of variables, the subject of the next section. Differentiating $I$ repeatedly with respect to $a$ gives every even moment: $\langle x^4\rangle = 3/(4a^2) = 3\sigma^4$, and so on.
:::

### Changing variables

A measurement may record one variable while the theory is written for another: a velocity and a kinetic energy, a concentration and its logarithm. If $y$ is a function of $x$, every interval $dx$ maps onto an interval $dy$, and the probability of landing in it cannot depend on which variable is used to label it: $p_Y(y)\,|dy| = p_X(x)\,|dx|$.

:::{important} **Change of variables**

$$
p_Y(y) = p_X(x)\left|\frac{dx}{dy}\right|, \qquad x = x(y)
$$

- $p_X(x)$: the density of the original variable. $p_Y(y)$: the density of the new one.
- $|dx/dy|$: the **Jacobian** factor. Where the map stretches an interval the density thins out, and where it squeezes one the density piles up.
- A shift and a scale, $y = ax + b$, give $p_Y(y) = p_X\big((y - b)/a\big)/|a|$: the same shape, moved and stretched.
- If several values of $x$ give the same $y$, their contributions add.
:::

```{code-cell} python
:tags: [hide-input]
# fig: rv_change
fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.5), gridspec_kw={"wspace": 0.28})
z = np.linspace(-3.5, 3.5, 600)
ax.plot(z, norm.pdf(z), color=TEAL)
for lo, hi in [(1.2, 1.5), (-1.5, -1.2)]:
    s = (z >= lo) & (z <= hi)
    ax.fill_between(z[s], norm.pdf(z[s]), color=ORANGE, alpha=0.7, lw=0)
ax.set_xlabel(r"velocity, $v_x$ (units of $\sqrt{k_BT/m}$)"); ax.set_ylabel("$p(v_x)$"); ax.set_ylim(0, 0.44)

e = np.linspace(0.004, 3.5, 800)
pe = np.exp(-e) / np.sqrt(np.pi * e)
bx.plot(e, pe, color=CARDINAL)
s = (e >= 0.5 * 1.2**2) & (e <= 0.5 * 1.5**2)
bx.fill_between(e[s], pe[s], color=ORANGE, alpha=0.7, lw=0)
bx.set_xlabel(r"kinetic energy, $\varepsilon$ (units of $k_BT$)"); bx.set_ylabel(r"$p(\varepsilon)$"); bx.set_xlim(0, 3.5); bx.set_ylim(0, 2.2)
plt.show()
```

Fig. Left: the density of a velocity component, with two strips of velocities shaded. Right: the density of the kinetic energy $\varepsilon = \frac{1}{2}mv_x^2$. The two strips on the left map onto the one strip on the right.

- **The shaded areas are equal.** The two orange strips on the left hold together the same probability, 10%, as the one on the right. The widths differ, so the heights must.
- **A smooth density can turn into a divergent one.** Near $v_x = 0$ a wide range of velocities is squeezed into a narrow range of energies, and the density of $\varepsilon$ rises without limit while its area stays finite.

:::{note} **Example: from velocity to kinetic energy**

Find the density of the kinetic energy $\varepsilon = \frac{1}{2}mv_x^2$ of the motion along $x$.

**Solution.** Solve for the velocity, $v_x = \pm\sqrt{2\varepsilon/m}$, and differentiate: $|dv_x/d\varepsilon| = 1/\sqrt{2m\varepsilon}$. Two velocities, $+v_x$ and $-v_x$, give the same energy and have the same density, so their contributions add to a factor of 2:

$$
p(\varepsilon) = 2\,\sqrt{\frac{m}{2\pi k_BT}}\;e^{-\varepsilon/k_BT}\,\frac{1}{\sqrt{2m\varepsilon}} = \frac{1}{\sqrt{\pi k_BT\,\varepsilon}}\;e^{-\varepsilon/k_BT}, \qquad \varepsilon \ge 0
$$

The mass has cancelled again. The Boltzmann factor $e^{-\varepsilon/k_BT}$ is multiplied by $1/\sqrt{\varepsilon}$, which comes entirely from the change of variables: it counts how many velocities share an energy. Factors of this kind are called densities of states, and they return with the ensembles of Module 3. The same change of variables can be written in one line with a delta function, $p(\varepsilon) = \int p(v_x)\,\delta\big(\varepsilon - \tfrac{1}{2}mv_x^2\big)\,dv_x$ ([Appendix A3](../appendix_a/a3_delta_fourier.md)).
:::

### Summary

:::{list-table}
:header-rows: 1
:widths: 22 38 40

* - idea
  - key equation
  - what it says
* - distribution
  - $\sum_x P(x) = 1$, $\;\int p(x)\,dx = 1$, $\;p = dF/dx$
  - probabilities for a discrete variable, a density for a continuous one: only $p(x)\,dx$ is a probability, and $F(x)$ is the running total
* - mean and variance
  - $\sigma^2 = \langle x^2\rangle - \langle x\rangle^2$
  - where a distribution is centered and how widely it scatters
* - variance of a sum
  - $\sigma^2_{x+y} = \sigma_x^2 + \sigma_y^2 + 2\,\text{cov}(x, y)$
  - means always add; variances add for independent variables
* - binomial
  - $P(n) = \dfrac{N!}{n!\,(N - n)!}\,p^n(1 - p)^{N - n}$
  - $n$ of $N$ independent two-state units: mean $Np$, variance $Np(1 - p)$
* - Poisson
  - $P(n) = \dfrac{\lambda^n}{n!}\,e^{-\lambda}$
  - counts of rare independent events: the variance equals the mean
* - exponential
  - $p(t) = k\,e^{-kt}$
  - the wait for an event of constant rate: mean and spread $1/k$, no memory
* - Gaussian
  - $p(x) = \dfrac{1}{\sqrt{2\pi\sigma^2}}\,e^{-(x - \mu)^2/2\sigma^2}$
  - many small causes, or a quadratic energy; 95% within $2\sigma$
* - Gaussian integrals
  - $\displaystyle\int_{-\infty}^{\infty} e^{-ax^2}dx = \sqrt{\dfrac{\pi}{a}}$, $\;\langle x^2\rangle = \dfrac{1}{2a}$
  - normalization and moments of every Gaussian
* - change of variables
  - $p_Y(y) = p_X(x)\left\vert\dfrac{dx}{dy}\right\vert$
  - the probability of an interval is the same in both variables
:::

The next lecture adds many random variables together, and finds that their sum forgets almost everything about them except the mean and the variance.

### Problems

Problems 1 to 5 come with worked solutions. Problems 6 to 8 are for class and homework, without solutions.

#### Problem 1: The isotope pattern of chlorine

Chlorine has two stable isotopes, $^{35}$Cl with an abundance of 75.8% and $^{37}$Cl with 24.2%. (a) Find the mean and the standard deviation of the mass number of one chlorine atom. (b) Find the distribution of the mass number of a Cl$_2$ molecule, and the relative heights of its three peaks in a mass spectrum. (c) Find the mean and the standard deviation of the mass number of Cl$_2$ without using the distribution of part (b). (d) What fraction of CCl$_4$ molecules contain only $^{35}$Cl?

:::{admonition} **Solution**
:class: dropdown solution

(a) $\langle A\rangle = 35(0.758) + 37(0.242) = 35.48$. Write $A = 35 + 2x$, where $x$ is a two-state variable that is 1 with probability $p = 0.242$. Its variance is $p(1 - p) = 0.183$, and scaling by 2 multiplies the variance by 4: $\sigma_A^2 = 0.734$, $\sigma_A = 0.86$.

(b) The two atoms are independent, so the number of $^{37}$Cl atoms is binomial with $N = 2$:

$$
P(70) = 0.758^2 = 0.575, \qquad P(72) = 2(0.758)(0.242) = 0.367
$$

$$
P(74) = 0.242^2 = 0.059
$$

The peak heights are in the ratio $9.8 : 6.3 : 1$, the pattern by which a mass spectrum shows that a molecule contains two chlorine atoms.

(c) Means add: $\langle A_1 + A_2\rangle = 2(35.48) = 70.97$. The atoms are independent, so variances add: $\sigma^2 = 2(0.734) = 1.47$, $\sigma = 1.21$.

(d) Four independent atoms: $0.758^4 = 0.33$. Two thirds of the molecules contain at least one $^{37}$Cl, and the spectrum has five peaks, two mass units apart, with binomial heights for $N = 4$.
:::

#### Problem 2: The charge of a peptide

A peptide has 12 lysine side chains with p$K_a = 10.5$ and no other groups that ionize near pH 9.5. At pH 9.5 each lysine is protonated, with charge $+1$, with probability $p = 1/(1 + 10^{\text{pH} - \text{p}K_a})$. Treat the side chains as independent. (a) Find the mean charge of the peptide and its standard deviation. (b) Find the probabilities that the charge is $+12$ and $+11$. Which charge is the most probable? (c) In a real peptide the side chains are close to each other. Is the covariance between the charges of two neighboring lysines positive or negative, and is the real distribution of the charge wider or narrower than the one found in (a)?

:::{admonition} **Solution**
:class: dropdown solution

(a) $p = 1/(1 + 10^{-1}) = 0.909$. The charge $n$ is binomial with $N = 12$: $\langle n\rangle = Np = 10.9$ and $\sigma_n = \sqrt{Np(1 - p)} = \sqrt{12(0.909)(0.091)} = 1.0$.

(b) $P(12) = 0.909^{12} = 0.32$ and $P(11) = 12\,(0.909)^{11}(0.091) = 0.38$. The most probable charge is $+11$, with $+12$ close behind and $P(10) = 0.21$. A solution of this peptide is a mixture of charge states, which is why a mass spectrum or a capillary electrophoresis run shows a ladder of peaks.

(c) A protonated lysine repels the proton of its neighbor, so one is less likely to be charged when the other is: the covariance is negative. The variance of the total charge is the sum of the 12 single-site variances plus twice the sum of the covariances of all pairs, so it is smaller than the binomial value. Repulsion makes the charge distribution narrower.
:::

#### Problem 3: Digital PCR

Digital PCR counts DNA molecules by splitting a sample into 20,000 droplets, amplifying the DNA inside each one, and reading which droplets light up. A droplet lights up if it holds one or more copies of the target. (a) Why is the number of copies in a droplet Poisson distributed? (b) A sample holds on average 0.2 copies per droplet. What fractions of the droplets hold no copy, one copy, and more than one? (c) In another run 30% of the droplets light up. How many copies did the sample contain? By how much would counting the lit droplets underestimate it?

:::{admonition} **Solution**
:class: dropdown solution

(a) Each of the many DNA molecules in the sample ends up in a given droplet with the tiny probability $1/20{,}000$, independently of the others: many chances, each one rare.

(b) With $\lambda = 0.2$:

$$
P(0) = e^{-0.2} = 0.819, \qquad P(1) = 0.2\,e^{-0.2} = 0.164
$$

$$
P(n \ge 2) = 1 - 0.819 - 0.164 = 0.018
$$

(c) A droplet is dark only if it is empty, so $P(0) = e^{-\lambda} = 0.70$ and $\lambda = -\ln 0.70 = 0.357$ copies per droplet. The sample held $0.357 \times 20{,}000 = 7130$ copies. Only 6000 droplets are lit, because some hold more than one copy: counting them would underestimate the number by 16%. The Poisson distribution corrects for the copies that share a droplet, and it is the reason the method needs no calibration curve.
:::

#### Problem 4: Fluorescence lifetime and quantum yield

An excited dye molecule returns to the ground state by emitting a photon, with rate $k_r = 2.0\times 10^{8}$ s$^{-1}$, or without emitting one, with rate $k_{nr} = 0.5\times 10^{8}$ s$^{-1}$. The two channels are independent, and each has a constant rate. (a) Show that the time spent in the excited state is exponentially distributed, and find its mean. (b) What fraction of the molecules are still excited 10 ns after a short laser pulse? (c) Find the median time in the excited state and compare it with the mean. (d) What is the probability that the molecule emits a photon?

:::{admonition} **Solution**
:class: dropdown solution

(a) The molecule is still excited at time $t$ if neither channel has acted. The channels are independent, so the survival probabilities multiply:

$$
S(t) = e^{-k_r t}\,e^{-k_{nr} t} = e^{-(k_r + k_{nr})t}
$$

This is the survival probability of an exponential distribution with $k = k_r + k_{nr} = 2.5\times 10^{8}$ s$^{-1}$. Rates of independent channels add. The mean time is $\tau = 1/k = 4.0$ ns, the fluorescence lifetime.

(b) $S(10\ \text{ns}) = e^{-2.5} = 0.082$.

(c) The median is the half-life, $\ln 2/k = 2.8$ ns. It is shorter than the mean of 4.0 ns: most molecules decay early, and a few long-lived ones pull the mean up.

(d) In every short interval $dt$ the molecule emits with probability $k_r\,dt$ and decays in some way with probability $k\,dt$, so a fraction $k_r/k$ of all decays are emissions:

$$
P(\text{photon}) = \int_0^\infty k_r\,e^{-kt}\,dt = \frac{k_r}{k_r + k_{nr}} = 0.80
$$

This is the fluorescence quantum yield. A quencher adds a third channel, which shortens the lifetime and lowers the yield by the same factor.
:::

#### Problem 5: Calibrating an optical trap

A bead held in an optical trap feels a restoring force like that of a spring, with the energy $E = \frac{1}{2}\kappa x^2$ at a displacement $x$ from the center. At temperature $T$ the density of $x$ is proportional to $e^{-E/k_BT}$. (a) Find the normalized density of $x$ and its standard deviation. (b) Find the mean energy of the bead. (c) A camera records a standard deviation of 10 nm at 298 K. What is the stiffness $\kappa$ of the trap, in pN/nm? (d) What fraction of the time is the bead more than 20 nm from the center?

:::{admonition} **Solution**
:class: dropdown solution

(a) The exponent is $-a x^2$ with $a = \kappa/(2k_BT)$. The Gaussian integrals give

$$
p(x) = \sqrt{\frac{\kappa}{2\pi k_BT}}\;e^{-\kappa x^2/2k_BT}, \qquad \sigma^2 = \langle x^2\rangle = \frac{1}{2a} = \frac{k_BT}{\kappa}
$$

(b) $\langle E\rangle = \frac{1}{2}\kappa\langle x^2\rangle = \frac{1}{2}k_BT$, whatever the stiffness. A stiffer trap holds the bead in a narrower range, but the mean energy is the same.

(c) $\kappa = k_BT/\sigma^2 = (4.11\times 10^{-21}\ \text{J})/(10^{-8}\ \text{m})^2 = 4.1\times 10^{-5}$ N/m $= 0.041$ pN/nm. The trap is calibrated by watching the bead fluctuate, with no force applied.

(d) 20 nm is $2\sigma$. A Gaussian has 95.4% of its probability within $2\sigma$, so the bead is farther out 4.6% of the time.
:::

#### Problem 6: Counting photons

A single fluorescent molecule sends photons to a detector at a constant average rate of 2000 per second. The photons arrive independently of each other. (a) Find the mean and the standard deviation of the number counted in a bin of 1 ms and in a bin of 100 ms. (b) How long must a bin be for the relative fluctuation of the count to be 5%? (c) The detector also counts background photons, independently, at 500 per second. Find the mean and the variance of the total count in a 100 ms bin. Is the total Poisson distributed? (d) What is the probability that a 1 ms bin is empty? What is the distribution of the time between one photon and the next, and what is its mean?

#### Problem 7: A distribution of barriers

In a glass or a folded protein each molecule sits in a slightly different environment, and the barrier $G$ of a reaction varies from molecule to molecule. Take $G$ to be Gaussian with mean $G_0$ and standard deviation $s$, and the rate of a molecule to be $k = A\,e^{-G/k_BT}$. (a) Find the density $p(k)$ of the rate. (b) Sketch it for $s = 2k_BT$. Is it symmetric about $k_0 = A\,e^{-G_0/k_BT}$? (c) Show that the mean rate is $\langle k\rangle = k_0\,e^{s^2/2(k_BT)^2}$, by completing the square in a Gaussian integral, and evaluate $\langle k\rangle/k_0$ for $s = 2k_BT$. (d) Explain in words why the mean rate is larger than the rate of the molecule with the mean barrier.

#### Problem 8: Project: fluctuations of a receptor patch

Use the widget of this lecture. (a) For $N = 20$ and $p = 0.25$, predict the mean and the spread of the time bound and of the number bound, then let the widget run until its numbers settle and compare. (b) Switch to $p = 0.5$ and then to $N = 100$. Which of the four numbers change, and by what factor? Check each against its formula. (c) The receptors of the widget are independent. Suppose instead that every pair of receptors has the same covariance $c$. Show that the variance of the number bound is $Np(1 - p) + N(N - 1)\,c$. (d) What is the largest value $c$ can have, and what is the variance of the number bound then? Describe what the trace of the number bound would look like. (e) An experiment on a patch of 100 receptors at half occupancy finds a spread of 11 in the number bound. Are the receptors independent? Estimate $c$ and the correlation coefficient of a pair.
