---
kernelspec:
  name: python3
  display_name: Python 3
---

# Entropy and information

[Slides for this lecture](https://dpotoyan.github.io/Statmech4ChemBio/slides/1_stats/Entropy.html)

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

- The **surprise** of an event of probability $p$ is $-\ln p$. It is the only measure of information that adds up for independent events. In base 2 it counts yes/no questions, in **bits**.
- The **Shannon entropy** $S = -\sum_i p_i \ln p_i$ is the average surprise of a distribution: the information that is missing before the outcome is known. It is zero for a certain outcome and largest, $\ln \Omega$, for $\Omega$ equally likely ones.
- For $\Omega$ equally likely microstates the entropy is **Boltzmann's** $S = k_B \ln \Omega$. The constant $k_B$ only converts the units to J/K.
- The number of microstates of a **macrostate** grows as $\Omega(f) \approx e^{N s(f)}$, where $s(f)$ is the entropy per unit. The most probable macrostate is the one of largest entropy, and the rate function of Lecture 1.3 is the entropy that a macrostate lacks.
- The **maximum entropy principle** picks the least biased distribution that agrees with what is known. A known average always gives an exponential distribution, $p_k = e^{-\lambda x_k}/Z$. With the energy as the known average this is the Boltzmann distribution.
- The **relative entropy** $D(P\|Q) = \sum_x P \ln (P/Q)$ measures how far a distribution $P$ is from a reference $Q$. It is never negative, it is not symmetric, and measured from the equilibrium distribution it can only decrease with time.

:::

### How much do you learn from an observation?

Three observations, each with an outcome that was uncertain before it was made:

- **A base in a genome is read and turns out to be G.** If the four bases were equally likely, two yes/no questions would have found it: is it a purine? is it G?
- **The same position is read in a related species, where it is G in 97% of all relatives.** Finding G again was expected and teaches almost nothing. Finding T would be news.
- **A gas of $N$ atoms is found evenly spread over its box.** Nobody is surprised. Finding all the atoms in the left half would be astonishing, although that arrangement is exactly as probable as any other single arrangement of the atoms.

The less probable the outcome, the more is learned from it. This lecture makes that quantitative and answers three questions:

- **How is information measured**, and what is its average over a whole distribution?
- **Why is that average the entropy of thermodynamics**, the quantity that a gas maximizes when it spreads?
- **Which probabilities should be assigned** when all that is known is an average?

### Surprise

Let $s(p)$ be the information gained when an event of probability $p$ is observed. Three requirements fix it:

- A certain event teaches nothing: $s(1) = 0$.
- A less probable event teaches more: $s$ falls as $p$ rises.
- Information from **independent** events adds up. Their probabilities multiply, so $s(p_1 p_2) = s(p_1) + s(p_2)$.

Only the logarithm turns a product into a sum.

:::{tip} **Going further: why only the logarithm?**
:class: dropdown

The third requirement is an equation for an unknown function, $s(p_1 p_2) = s(p_1) + s(p_2)$. Differentiate both sides with respect to $p_1$, and then set $p_1 = 1$:

$$
p_2\,s'(p_1 p_2) = s'(p_1) \qquad\Longrightarrow\qquad p_2\,s'(p_2) = s'(1) \equiv -c
$$

So $s'(p) = -c/p$ for every $p$, and integrating gives $s(p) = -c\ln p + \text{constant}$. The first requirement, $s(1) = 0$, removes the constant. The second, that $s$ falls as $p$ rises, makes $c$ positive. Nothing is left to choose but $c$, and $c$ only sets the unit: 1 for nats, $1/\ln 2$ for bits, $k_B$ for J/K.

Shannon proved a stronger statement about the average. Suppose a choice among three outcomes is made in two stages: first between outcome 1 and "the rest", which has the probability $q = p_2 + p_3$, and then, if needed, between 2 and 3. The information missing should not depend on how the choice is staged, with the second stage counted only as often as it happens:

$$
S(p_1, p_2, p_3) = S(p_1, q) + q\,S\!\left(\frac{p_2}{q}, \frac{p_3}{q}\right)
$$

The entropy $-\sum_i p_i\ln p_i$ of the next section obeys this rule, as writing out the right side shows: the terms $-q\ln q$ and $(p_2 + p_3)\ln q$ cancel. Shannon showed that, up to the choice of unit, it is the only function that does, if it is also continuous in the probabilities and grows with the number of equally likely outcomes.
:::

:::{important} **Surprise**

$$
s(p) = -\ln p = \ln\frac{1}{p}
$$

- $p$: the probability of the event that was observed.
- With the natural logarithm the unit is the **nat**. Dividing by $\ln 2$ gives $s = \log_2(1/p)$ in **bits**: one bit is the answer to one yes/no question with equally likely answers.
- Multiplying by $k_B$ gives the units of thermodynamic entropy, J/K. The choice of unit changes nothing else.
:::

One of four equally likely bases carries $\log_2 4 = 2$ bits. One of twenty equally likely amino acids carries $\log_2 20 = 4.3$ bits. All $N$ atoms of a gas in the left half has probability $2^{-N}$ and a surprise of $N$ bits, one for each atom. A mole of bits would have to be delivered before that observation is believed.

### Shannon entropy

A source of outcomes with probabilities $p_1, p_2, \dots$ gives a surprise of $-\ln p_i$ whenever outcome $i$ occurs, which happens with probability $p_i$. Its average is the entropy.

:::{important} **Shannon entropy**

$$
S = -\sum_i p_i \ln p_i
$$

- $p_i$: the probability of outcome $i$. The sum runs over all outcomes, and terms with $p_i = 0$ contribute nothing.
- $S$ is the **average surprise**: the information gained, on average, when the outcome is learned. Before the outcome is known, it is the information that is **missing**.
- $S = 0$ when one outcome is certain. $S$ is largest, $\ln \Omega$, when all $\Omega$ outcomes are equally likely.
- For independent variables the entropies add: $S_{xy} = S_x + S_y$.
:::

```{code-cell} python
:tags: [hide-input]
# fig: ent_binary
fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"wspace": 0.3})
p = np.linspace(0.004, 1, 500)
ax.plot(p, -np.log2(p), color=CARDINAL)
marks = [(1 / 2, "a coin toss, 1 bit", (0.56, 1.35)), (1 / 4, "a DNA base, 2 bits", (0.31, 2.35)),
         (1 / 20, "an amino acid, 4.3 bits", (0.11, 4.6))]
for pm, lab, (tx, ty) in marks:
    ax.plot(pm, -np.log2(pm), "o", color=TEAL, ms=8)
    ax.text(tx, ty, lab, fontsize=12, va="center")
ax.set_xlabel("probability of the event, $p$"); ax.set_ylabel("surprise (bits)"); ax.set_xlim(0, 1.02); ax.set_ylim(0, 7)

q = np.linspace(1e-6, 1 - 1e-6, 500)
bx.plot(q, -(q * np.log2(q) + (1 - q) * np.log2(1 - q)), color=CARDINAL)
for qm, lab, ha, dx in [(0.5, "fair coin: 1 bit", "center", 0), (0.9, "90 : 10\n0.47 bits", "right", -0.03), (0.03, "97 : 3\n0.19 bits", "left", 0.04)]:
    sm = -(qm * np.log2(qm) + (1 - qm) * np.log2(1 - qm))
    bx.plot(qm, sm, "o", color=TEAL, ms=8)
    bx.text(qm + dx, sm - 0.1 if qm == 0.5 else sm, lab, ha=ha, va="top" if qm == 0.5 else "center", fontsize=12)
bx.set_xlabel("probability of the first outcome, $p$"); bx.set_ylabel("entropy (bits)"); bx.set_xlim(0, 1); bx.set_ylim(0, 1.1)
plt.show()
```

Fig. Left: the surprise of an event against its probability, with three events marked. Right: the entropy of a variable with two outcomes, of probabilities $p$ and $1 - p$.

- **Surprise has no upper limit.** It grows without bound as the event becomes less probable.
- **Entropy does.** Two outcomes hold at most one bit, reached when they are equally likely.
- **A lopsided source holds little information.** A position that is G in 97% of the cases has an entropy of 0.19 bits: the rare outcome is very surprising, but it is rare.

:::{note} **Example: a conserved position in a protein binding site**

A position of a DNA binding site is G in 91% of the known sites and A, C or T in 3% each. Find its entropy. How much more is known about this position than about a position with no preference?

**Solution.** In bits,

$$
S = -0.91\log_2 0.91 - 3\times 0.03\log_2 0.03 = 0.124 + 0.455 = 0.58\ \text{bits}
$$

A position with no preference has $\log_2 4 = 2$ bits. The difference, $2 - 0.58 = 1.42$ bits, is the **information content** of the position. It is the height of the letter stack in a sequence logo, and it measures how strongly the protein constrains the base.
:::

### Equally likely microstates: Boltzmann's entropy

Lecture 1.1 counted the microstates of a system and assigned them equal probabilities. With $p_i = 1/\Omega$ for each of the $\Omega$ microstates, every term of the Shannon entropy is the same:

$$
S = -\sum_{i=1}^{\Omega}\frac{1}{\Omega}\ln\frac{1}{\Omega} = \ln \Omega
$$

:::{important} **Boltzmann's entropy**

$$
S = k_B \ln \Omega
$$

- $\Omega$: the number of equally likely microstates.
- $k_B = 1.381\times 10^{-23}$ J/K: Boltzmann's constant. It converts nats into J/K, the units in which entropy was first measured. Per mole, $N_A k_B = R$.
- $S/(k_B\ln 2)$ is the number of yes/no questions needed to find out which microstate the system is in.
- Two independent systems have $\Omega = \Omega_1 \Omega_2$ microstates, so their entropies add. This is why entropy, and not $\Omega$, is the extensive quantity.
:::

For microstates that are not equally likely the general form is $S = -k_B\sum_i p_i\ln p_i$, the Shannon entropy in thermodynamic units. Module 3 uses it for a system at a fixed temperature.

:::{note} **Example: one bit per molecule**

A gas of $N$ atoms expands freely from a volume $V$ to $2V$. By how much does its entropy rise? Evaluate for one mole.

**Solution.** Each atom has twice as many positions available, and the velocities are unaffected, so the number of microstates is multiplied by $2$ for every atom: $\Omega \to 2^N \Omega$.

$$
\Delta S = k_B\ln\left(2^N \Omega\right) - k_B\ln \Omega = N k_B\ln 2
$$

For one mole, $\Delta S = R\ln 2 = 5.76$ J/K, the value that Lecture 2.1 obtains from heat and temperature alone. In the language of this lecture, after the expansion one more yes/no question per atom is needed to locate it: left half or right half? The entropy rose by one bit per molecule.
:::

### The entropy of a macrostate

A macrostate is a set of microstates, and the entropy of a macrostate is the logarithm of how many it holds. Take $N$ two-state units, such as atoms in the left or right half of a box, and let the macrostate be the fraction $f$ that is in the first state. Lecture 1.1 counted $\Omega = N!/[n!\,(N - n)!]$ microstates with $n = fN$, and Stirling's approximation gave its logarithm.

:::{important} **Entropy of a macrostate**

$$
\Omega(f) \approx e^{N s(f)}, \qquad s(f) = -f\ln f - (1 - f)\ln(1 - f)
$$

- $f$: the fraction of the $N$ units in the first state. $\Omega(f)$: the number of microstates with that fraction.
- $s(f)$: the entropy per unit, in units of $k_B$. It is the Shannon entropy of one unit that is in the first state with probability $f$.
- $S(f) = k_B\ln \Omega(f) = N k_B\,s(f)$: the entropy of the macrostate, proportional to $N$.
- The number of microstates is exponential in $N$, so a small difference in $s$ is an enormous ratio of $\Omega$.
:::

When the microstates are equally likely, the probability of a macrostate is its share of them: $P(f) = \Omega(f)/2^N$. This is the large deviation form of Lecture 1.3 ([Appendix A6](../appendix_a/a6_large_deviations.md)), and it identifies the rate function:

$$
P(f) \approx e^{-N\left[\ln 2 - s(f)\right]} \qquad\Longrightarrow\qquad I(f) = \ln 2 - s(f)
$$

**The rate function is the entropy that the macrostate lacks**, measured from the largest possible value. The most probable macrostate is the one of maximum entropy, and every other macrostate is exponentially less probable. A system that moves among its microstates without preference is therefore found in the macrostate of largest entropy almost all the time. That is the second law of thermodynamics, seen from below.

```{code-cell} python
:tags: [hide-input]
# fig: ent_gas
from scipy.special import gammaln

rng = np.random.default_rng(0)
N, dt, speed, n_steps = 400, 0.01, 0.55, 3000
x, y = rng.random(N) * 0.2, rng.random(N)                  # all the atoms start in the left fifth of the box
theta = rng.random(N) * 2 * np.pi
vx, vy = speed * np.cos(theta), speed * np.sin(theta)

snap_at, snaps, nL = [0, n_steps - 1], {}, np.empty(n_steps, dtype=int)
for step in range(n_steps):                                # free flight with elastic walls
    if step in snap_at:
        snaps[step] = (x.copy(), y.copy())
    nL[step] = np.sum(x < 0.5)
    x, y = x + vx * dt, y + vy * dt
    vx[(x < 0) | (x > 1)] *= -1; x = np.clip(x, 0, 1)
    vy[(y < 0) | (y > 1)] *= -1; y = np.clip(y, 0, 1)

lnW = gammaln(N + 1) - gammaln(nL + 1) - gammaln(N - nL + 1)   # entropy of the macrostate n_L, in units of k_B
fig, axes = plt.subplots(1, 3, figsize=(11, 3.3), gridspec_kw={"width_ratios": [1, 1, 1.6], "wspace": 0.32})
for ax, step, lab in zip(axes[:2], snap_at, ["start", "later"]):
    ax.scatter(*snaps[step], s=5, color=TEAL)
    ax.axvline(0.5, color=GRAY, lw=1.2, ls="--")
    ax.set(xlim=(0, 1), ylim=(0, 1), aspect="equal", xticks=[], yticks=[])
    ax.set_xlabel(f"{lab}: {nL[step]} on the left", fontsize=13)
    for s in ax.spines.values():
        s.set_visible(True)
ax = axes[2]
ax.plot(np.arange(n_steps) * dt, lnW, color=TEAL, lw=1.3)
ax.axhline(N * np.log(2), color=CARDINAL, ls="--", lw=2)
ax.text(29.5, N * np.log(2) - 12, r"$N\ln 2$", color=CARDINAL, fontsize=14, ha="right", va="top")
ax.set_xlabel("time"); ax.set_ylabel(r"entropy, $\ln \Omega(n_L)$"); ax.set_xlim(0, 30); ax.set_ylim(0, 300)
plt.show()
```

Fig. A gas of 400 atoms that do not interact, released in the left fifth of a box. Left and middle: the atoms at the start and later. Right: the entropy $\ln \Omega(n_L)$ of the macrostate "$n_L$ atoms in the left half" against time, with its largest possible value (red, dashed).

- **The entropy rises from zero and stays at the top.** Nothing pushes the atoms apart. There are simply far more microstates with an even split.
- **The fluctuations that remain are small.** Once the gas has spread, the entropy stays within a few percent of its largest value: the gas visits only macrostates near the even split.
- **The motion is reversible, the entropy is not.** Every atom moves by Newton's laws, which run as well backward. The return to the left fifth is allowed, and it has a probability of $5^{-400}$.

::::{tip} **Going further: is information physical?**
:class: dropdown

:::{figure} ./figs/max-dem.png
:width: 420px
:align: center

Maxwell's demon sorts fast and slow molecules by opening a door at the right moments.
:::

Maxwell imagined a being that watches the molecules of a gas and opens a door only for the fast ones. It would build up a temperature difference without work, and lower the entropy of the gas, with information alone. The resolution took a century. The demon must record what it sees, and its memory is a physical system. **Landauer's principle** says that erasing one bit of memory produces an entropy of at least $k_B\ln 2$ in the surroundings, a heat of

$$
k_B T\ln 2 = 2.9\times 10^{-21}\ \text{J at 298 K}, \qquad \text{or } 1.7\ \text{kJ per mole of bits}
$$

The entropy that the demon removes from the gas reappears when its memory is reset. The bit of this lecture and the $k_B\ln 2$ of thermodynamics are the same quantity. Experiments with single colloidal particles in optical traps have measured the Landauer limit, and Lecture 6.6 returns to them.
::::

### The maximum entropy principle

Probabilities so far came from symmetry: equally likely microstates. Often something else is known, such as the average energy of a molecule, and a distribution must be assigned to states that are clearly not equally likely. Many distributions have the right average. Which one should be used?

The **maximum entropy principle** answers: of all the distributions that agree with what is known, take the one with the largest entropy. Any other choice has less missing information, and so claims knowledge that nobody has. The counting argument of the last section supports it: the maximum entropy distribution is the one that can be realized in the largest number of ways.

Let the variable take the values $x_k$ with unknown probabilities $p_k$, and let its average $\langle x\rangle$ be known. Maximize the entropy subject to the two constraints, normalization and the average, with a Lagrange multiplier for each ([Appendix A5](../appendix_a/a5_legendre.md)):

$$
\begin{aligned}
&\frac{\partial}{\partial p_k}\left[-\sum_j p_j\ln p_j - \alpha\Big(\sum_j p_j - 1\Big) - \lambda\Big(\sum_j p_j x_j - \langle x\rangle\Big)\right] \\
&\qquad = -\ln p_k - 1 - \alpha - \lambda x_k = 0
\end{aligned}
$$

So $\ln p_k$ is linear in $x_k$. The multiplier $\alpha$ is fixed by normalization and $\lambda$ by the average.

:::{important} **Maximum entropy distribution**

$$
p_k = \frac{e^{-\lambda x_k}}{Z}, \qquad Z = \sum_k e^{-\lambda x_k}, \qquad \langle x\rangle = -\frac{\partial\ln Z}{\partial\lambda}
$$

- $x_k$: the values of the variable whose average is known. $p_k$: their least biased probabilities.
- $Z$: the normalization, a sum over all the values. It is called the **partition function**.
- $\lambda$: the Lagrange multiplier. Its value is found from the last equation, which says that the average comes out right.
- With no constraint other than normalization, $\lambda = 0$ and all values are equally likely.
- With several known averages there is one multiplier and one exponential factor for each.
:::

:::{note} **Example: a die that averages 4.5**

A die is rolled many times and the average is 4.5 instead of 3.5. Nothing else is known. What are the least biased probabilities of its faces?

**Solution.** The faces are $x_k = k$, so $p_k = e^{-\lambda k}/Z$: each face is more probable than the one before by the same factor $e^{-\lambda}$. The condition $\sum_k k\,p_k = 4.5$ has no solution in closed form, but its left side falls steadily as $\lambda$ rises, and a root finder gives $\lambda = -0.371$.
:::

```{code-cell} python
:tags: [hide-input]
from scipy.optimize import brentq

faces = np.arange(1, 7)

def maxent_die(lam):
    """Maximum entropy probabilities of the faces, p_k = exp(-lam k) / Z."""
    w = np.exp(-lam * faces)
    return w / w.sum()

lam = brentq(lambda l: maxent_die(l) @ faces - 4.5, -5, 5)   # the multiplier that gives an average of 4.5
p_die = maxent_die(lam)
print(f"lambda = {lam:.3f}, ratio of neighboring faces = {np.exp(-lam):.3f}")
print("faces:        ", "      ".join(str(k) for k in faces))
print("probabilities:", "  ".join(f"{p:.3f}" for p in p_die))
print(f"entropy = {-(p_die * np.log(p_die)).sum():.3f}   fair die: ln 6 = {np.log(6):.3f}")
```

Each face is 1.45 times as probable as the one below it. The distribution has the form of a Boltzmann factor with the face in the role of the energy, and $\lambda$ is negative because the average was pushed above the fair value. Slide the average in the widget and watch the die tilt. The entropy is largest for the fair die, and it falls to zero as the average approaches 1 or 6, where a single face is left.

```{anywidget} ../widgets/maxent_die.mjs
{"mean": 4.5}
```

The distributions of Lecture 1.2 are all of this kind. Each is the least biased distribution for a different piece of knowledge:

| what is known | maximum entropy distribution |
| :-- | :-- |
| nothing but the list of states | uniform, $p_k = 1/\Omega$ |
| the mean of a positive variable, $\langle t\rangle$ | exponential, $p(t) = k\,e^{-kt}$ with $k = 1/\langle t\rangle$ |
| the mean and the variance | Gaussian |
| the mean energy, $\langle E\rangle$ | Boltzmann, $p_k = e^{-\beta E_k}/Z$ |

The last line is the foundation of Module 3. A molecule in contact with its surroundings does not have a fixed energy, but its average energy is fixed, and the least biased distribution over its states is exponential in the energy. The multiplier $\beta$ will turn out to be $1/k_BT$.

### Relative entropy

Entropy measures the information missing from one distribution. Many questions compare two: a model with the data, a guess with the truth, the present state of a system with its equilibrium.

:::{important} **Relative entropy**

$$
D(P\,\|\,Q) = \sum_x P(x)\ln\frac{P(x)}{Q(x)} \;\ge\; 0
$$

- $P$: the distribution that the outcomes actually follow. $Q$: the reference, or the model. For continuous variables the sum is an integral over densities.
- $D$ is the average, over $P$, of the difference in surprise, $\ln(1/Q) - \ln(1/P)$: the extra surprise of someone who expects $Q$ while the outcomes follow $P$.
- $D \ge 0$, and $D = 0$ only when $P = Q$.
- $D(P\|Q) \ne D(Q\|P)$ in general: it is not a distance.
- It is also called the **Kullback-Leibler divergence**.
:::

:::{tip} **Going further: why relative entropy is never negative**
:class: dropdown

The proof rests on one inequality: $\ln u \le u - 1$ for every $u > 0$, with equality only at $u = 1$. The line $u - 1$ is the tangent to the logarithm at $u = 1$, and the logarithm curves downward, so it lies below its tangent everywhere else. Apply it with $u = Q(x)/P(x)$ and average over $P$:

$$
\begin{aligned}
-D(P\,\|\,Q) = \sum_x P(x)\ln\frac{Q(x)}{P(x)} &\le \sum_x P(x)\left[\frac{Q(x)}{P(x)} - 1\right] \\
&= \sum_x Q(x) - \sum_x P(x) = 0
\end{aligned}
$$

Equality needs $u = 1$ in every term, that is $Q(x) = P(x)$ for every outcome. The result is known as **Gibbs' inequality**, and two statements made earlier in this lecture follow from it.

- **No distribution over $\Omega$ outcomes has an entropy above $\ln \Omega$.** With the uniform reference $Q = 1/\Omega$, $D(P\|Q) = \ln \Omega - S(P) \ge 0$.
- **The maximum entropy distribution is a maximum**, not only a stationary point. Let $q_k = e^{-\lambda x_k}/Z$ and let $P$ be any other distribution with the same average $\langle x\rangle$. Then $\ln q_k = -\lambda x_k - \ln Z$ has the same average over $P$ as over $q$, namely $-S(q)$, and

$$
D(P\,\|\,q) = \sum_k P_k\ln P_k - \sum_k P_k\ln q_k = S(q) - S(P) \;\ge\; 0
$$

Every other distribution with the same average has less entropy than $q$, and the deficit is its relative entropy to $q$.
:::

The relative entropy has already appeared twice in this module without its name.

- **It is the rate function of Lecture 1.3.** For a two-state unit with probabilities $(p, 1 - p)$ and observed fractions $(f, 1 - f)$, $I(f) = f\ln(f/p) + (1 - f)\ln[(1 - f)/(1 - p)] = D(f\|p)$. The probability that $N$ samples drawn from $Q$ look as if they came from $P$ is $e^{-N D(P\|Q)}$: the relative entropy is the rate at which data tell two distributions apart.
- **Measured from the uniform distribution, it is the entropy deficit.** With $Q = 1/\Omega$, $D(P\|Q) = \ln \Omega - S(P)$. Maximizing the entropy is the same as minimizing the relative entropy to the uniform distribution.

```{code-cell} python
:tags: [hide-input]
# fig: ent_kl_asym
from scipy.stats import norm

xs = np.linspace(-5, 5, 1000)
P = norm.pdf(xs)
fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"wspace": 0.28})
ax.fill_between(xs, P, color=TEAL, alpha=0.3, lw=0); ax.plot(xs, P, color=TEAL)
for s2, col, (tx, ty), lab in [(2.0, ORANGE, (2.5, 0.13), "$Q$ too broad"), (0.5, PURPLE, (0.62, 0.68), "$Q$ too narrow")]:
    Q = norm.pdf(xs, 0, s2)
    ax.plot(xs, Q, color=col); ax.text(tx, ty, lab, color=col, fontsize=13)
    integrand = P * np.log(P / Q)
    bx.plot(xs, integrand, color=col)
    bx.fill_between(xs, integrand, color=col, alpha=0.2, lw=0)
ax.text(-4.8, 0.3, "$P$", color=TEAL, fontsize=15)
ax.set_xlabel("$x$"); ax.set_ylabel("density"); ax.set_xlim(-5, 5); ax.set_ylim(0, 0.85)
bx.axhline(0, color=GRAY, lw=1)
bx.text(1.5, -0.2, "too narrow:\n$D = 0.81$", color=PURPLE, fontsize=13); bx.text(-4.7, -0.2, "too broad:\n$D = 0.32$", color=ORANGE, fontsize=13)
bx.set_xlabel("$x$"); bx.set_ylabel(r"$P\,\ln(P/Q)$"); bx.set_xlim(-5, 5)
plt.show()
```

Fig. Left: a standard Gaussian $P$ (teal) and two models of it, one twice too broad (orange) and one twice too narrow (purple). Right: the integrand of $D(P\|Q)$ for each model. The area under each curve is the relative entropy.

- **The narrow model is punished more.** It gives almost no probability to the tails, where $P$ still has some, and the logarithm of the ratio is large there.
- **The broad model wastes probability** where $P$ has little, at a smaller cost: 0.32 against 0.81.
- **Exchange $P$ and $Q$ and the two numbers trade places.** $D(P\|Q)$ punishes a model that misses what happens; $D(Q\|P)$ punishes a model that predicts what does not happen. Theoretical Biophysics 3.1 uses both orders.

:::{note} **Example: the relative entropy of two Gaussians**

Find $D(P\|Q)$ for two Gaussians, $P$ with mean $\mu_1$ and variance $\sigma_1^2$ and $Q$ with $\mu_2$ and $\sigma_2^2$. Evaluate it for the two models of the figure.

**Solution.** The logarithm of the ratio of the two densities is

$$
\ln\frac{P(x)}{Q(x)} = \ln\frac{\sigma_2}{\sigma_1} - \frac{(x - \mu_1)^2}{2\sigma_1^2} + \frac{(x - \mu_2)^2}{2\sigma_2^2}
$$

Average it over $P$, with $\langle (x - \mu_1)^2\rangle = \sigma_1^2$ and $\langle (x - \mu_2)^2\rangle = \sigma_1^2 + (\mu_1 - \mu_2)^2$:

$$
D(P\,\|\,Q) = \ln\frac{\sigma_2}{\sigma_1} + \frac{\sigma_1^2 + (\mu_1 - \mu_2)^2}{2\sigma_2^2} - \frac{1}{2}
$$

For $\sigma_1 = 1$ and a model with $\sigma_2 = 2$: $D = \ln 2 + 1/8 - 1/2 = 0.32$. For $\sigma_2 = 1/2$: $D = -\ln 2 + 2 - 1/2 = 0.81$. For equal widths and means that differ by $\Delta\mu$, $D = \Delta\mu^2/2\sigma^2$: half the squared distance between the means, in units of the width.
:::

:::{tip} **Going further: joint, conditional and mutual information**
:class: dropdown

Relative entropy also measures how much two random variables know about each other. Take two variables with the joint distribution $p(x, y)$ and the marginals $p(x)$ and $p(y)$ of Lecture 1.2. Three quantities describe the pair.

- **Joint entropy**, $S(x, y) = -\sum_{x, y} p(x, y)\ln p(x, y)$: the information missing about the pair.
- **Conditional entropy**, $S(x|y) = -\sum_{x, y} p(x, y)\ln p(x|y)$: what is still missing about $x$ once $y$ is known, averaged over $y$.
- **Mutual information**, the relative entropy between the joint distribution and the product of the marginals:

$$
I(x; y) = \sum_{x, y} p(x, y)\ln\frac{p(x, y)}{p(x)\,p(y)} \;\ge\; 0
$$

It is zero only for independent variables, and it does not change when $x$ and $y$ are exchanged. The product rule $p(x, y) = p(x|y)\,p(y)$, put inside the logarithms, ties the three together:

$$
S(x, y) = S(y) + S(x|y)
$$

$$
I(x; y) = S(x) - S(x|y) = S(x) + S(y) - S(x, y)
$$

Three statements follow from $I \ge 0$.

- **Knowing more never adds uncertainty on average**: $S(x|y) \le S(x)$.
- **Correlations lower the entropy**: $S(x, y) \le S(x) + S(y)$, with equality only for independent variables. Entropies add for independent systems and for no others. The entropy of a liquid lies below that of an ideal gas of the same density partly for this reason: the positions of its molecules are correlated.
- **A variable cannot tell more about another than it holds itself**: $I(x; y)$ is at most the smaller of $S(x)$ and $S(y)$, because a conditional entropy of a discrete variable is never negative.

As an example, let a receptor be bound or free with equal odds, and let a readout inside the cell report its state correctly 90% of the time. Then $S(x) = S(y) = \ln 2 = 0.693$, the conditional entropy is $S(y|x) = -0.9\ln 0.9 - 0.1\ln 0.1 = 0.325$, and $I = 0.693 - 0.325 = 0.368$ nats, or 0.53 bits. One look at the readout gives about half a bit about the receptor.

```{code-cell} python
:tags: [hide-input]
# fig: ent_mutual
h2 = lambda q: -q * np.log(q) - (1 - q) * np.log(1 - q)
Sx = Sy = np.log(2); Scond = h2(0.1); Imut = Sx - Scond; Sxy = Sx + Scond
fig, ax = plt.subplots(figsize=(8.5, 3.0))
bars = [(3, 0, Sxy, PURPLE, r"joint, $S(x, y)$ = 1.02"),
        (2, 0, Sx, TEAL, r"$S(x)$ = 0.69"), (2, Sx, Scond, ORANGE, r"$S(y|x)$ = 0.33"),
        (1, 0, Scond, TEAL, r"$S(x|y)$ = 0.33"), (1, Scond, Sy, ORANGE, r"$S(y)$ = 0.69"),
        (0, Scond, Imut, CARDINAL, r"mutual, $I(x; y)$ = 0.37")]
for row, x0, w, col, lab in bars:
    ax.barh(row, w, left=x0, height=0.74, color=col, alpha=0.28, edgecolor="none")
    ax.barh(row, w, left=x0, height=0.74, color="none", edgecolor=col, lw=1.8)
    ax.text(x0 + w / 2, row, lab, ha="center", va="center", fontsize=12)
ax.set_yticks([]); ax.spines["left"].set_visible(False)
ax.set_xlabel("entropy (nats)"); ax.set_xlim(0, 1.04); ax.set_ylim(-0.6, 3.6)
plt.show()
```

Fig. The entropies of the receptor ($x$) and its readout ($y$), drawn as lengths.

- **The joint entropy splits in two ways**: into $S(x)$ and $S(y|x)$, or into $S(x|y)$ and $S(y)$.
- **The mutual information is the overlap** of $S(x)$ and $S(y)$, the part that is counted twice when the two are added.

The decomposition follows U. Schwarz, *Theoretical Statistical Physics* (lecture notes, Heidelberg University).
:::

#### Relative entropy and the approach to equilibrium

The third appearance of the relative entropy is the most important for this course. Let $p_t$ be the distribution of a system at time $t$ and $p_{\text{eq}}$ the distribution that it reaches after a long time. For any process without memory that leaves $p_{\text{eq}}$ unchanged, **$D(p_t\|p_{\text{eq}})$ can only decrease**.

```{code-cell} python
:tags: [hide-input]
# fig: ent_relax
M = 50                                                     # sites of a box with reflecting walls
T = np.zeros((M, M))                                       # one step: stay with probability 1/2, hop left or right with 1/4 each
for i in range(M):
    for j, w in ((i - 1, 0.25), (i + 1, 0.25)):
        if 0 <= j < M: T[j, i] += w
        else: T[i, i] += w                                 # a hop into the wall is not made
    T[i, i] += 0.5
peq = np.ones(M) / M

def relax(p0, n_steps, keep=()):
    """Evolve p0 for n_steps; return the relative entropy to equilibrium at every step and the kept distributions."""
    p, D, kept = p0.copy(), [], {}
    for t in range(n_steps + 1):
        if t in keep: kept[t] = p.copy()
        nz = p > 0
        D.append(np.sum(p[nz] * np.log(p[nz] / peq[nz])))
        p = T @ p
    return np.array(D), kept

starts = {"one site": np.eye(M)[8], "two peaks": 0.5 * np.eye(M)[5] + 0.5 * np.eye(M)[40], "left half": np.r_[np.ones(M // 2), np.zeros(M // 2)] / (M // 2)}
fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"wspace": 0.28})
D1, kept = relax(starts["one site"], 5000, keep=(20, 200, 1000, 5000))
for (t, p), col, ty in zip(kept.items(), [ORANGE, PURPLE, TEAL, CARDINAL], [0.118, 0.103, 0.088, 0.073]):
    ax.plot(np.arange(M) + 0.5, p, color=col)
    ax.text(48, ty, f"{t} steps", color=col, fontsize=12.5, ha="right")
ax.set_xlabel("position (site)"); ax.set_ylabel("probability"); ax.set_xlim(0, M); ax.set_ylim(0, 0.135)

for (name, p0), col, ty in zip(starts.items(), [TEAL, ORANGE, PURPLE], [2.2, 0.85, 0.33]):
    D, _ = relax(p0, 5000)
    bx.semilogy(D, color=col); bx.text(4800, ty, "start: " + name, color=col, fontsize=12.5, ha="right")
bx.set_xlabel("time (steps)"); bx.set_ylabel(r"$D(p_t\,\|\,p_{\mathrm{eq}})$"); bx.set_xlim(0, 5000); bx.set_ylim(1e-4, 6)
plt.show()
```

Fig. A random walker in a box of 50 sites with reflecting walls. Left: the distribution of its position 20, 200, 1000 and 5000 steps after release at site 9. Right: the relative entropy to the uniform equilibrium distribution against time, for three different starting distributions.

- **Every starting distribution relaxes to the same uniform one**, and its relative entropy to equilibrium falls at every step, whatever the start.
- **Here the equilibrium is uniform, so $D = \ln \Omega - S$**: the fall of the relative entropy is the rise of the entropy.
- **With forces the equilibrium is not uniform**, and the entropy of the system alone can fall, as when a gas condenses. The relative entropy to equilibrium still decreases. Lecture 6.2 proves this and shows that $k_BT\,D(p_t\|p_{\text{eq}})$ is the free energy of the system above its equilibrium value.

The irreversibility of the macroscopic world is this one-way decrease. No microscopic step is forbidden from running backward. A distribution far from equilibrium is one of very few, and relaxation carries it toward the one that all the others approach.

:::{tip} **Going further: entropy in protein sequences**
:class: dropdown

Protein sequences from one family, aligned position by position, are a sample from the distribution of sequences that fold and function. Two entropies of this lecture are the standard tools to read them.

**Conservation is low entropy.** At each position $i$ of the alignment the amino acids occur with frequencies $p_i(a)$, and the site entropy

$$
S_i = -\sum_a p_i(a)\ln p_i(a)
$$

measures how much variation the position tolerates. Positions with low entropy are constrained: active sites, binding interfaces, the core of the fold.

**Coevolution is relative entropy.** Two positions that are in contact in the folded structure cannot mutate independently. Their joint distribution $p_{ij}(a, b)$ then differs from the product of the single-site frequencies, and the relative entropy between the two,

$$
I(i, j) = \sum_{a, b} p_{ij}(a, b)\ln\frac{p_{ij}(a, b)}{p_i(a)\,p_j(b)}
$$

is the **mutual information** of the two positions, the quantity of the dropdown on joint and conditional entropies. It is zero for independent positions. Large values point to pairs of residues that touch, and this signal is what made the prediction of protein structure from sequences possible. [Theoretical Biophysics 2.4](https://dpotoyan.github.io/TheoBiophys/potts-dca/) builds the maximum entropy model of a protein family from these single-site and pair frequencies.
:::

### Summary

:::{list-table}
:header-rows: 1
:widths: 22 38 40

* - idea
  - key equation
  - what it says
* - surprise
  - $s(p) = -\ln p$
  - information gained from an event; adds up for independent events
* - Shannon entropy
  - $S = -\sum_i p_i\ln p_i$
  - average surprise, the information missing from a distribution
* - Boltzmann's entropy
  - $S = k_B\ln \Omega$
  - entropy of $\Omega$ equally likely microstates, in J/K
* - entropy of a macrostate
  - $\Omega(f) \approx e^{N s(f)}$
  - the most probable macrostate has the largest entropy
* - maximum entropy
  - $p_k = \dfrac{e^{-\lambda x_k}}{Z}$
  - a known average gives an exponential distribution
* - relative entropy
  - $D(P\|Q) = \sum_x P\ln\dfrac{P}{Q} \ge 0$
  - how far $P$ is from $Q$; decreases on the way to equilibrium
:::

Module 2 meets entropy again from the other side, as a quantity measured with heat and temperature, before Module 3 joins the two pictures.

### Problems

Problems 1 to 5 come with worked solutions. Problems 6 to 8 are for class and homework, without solutions.

#### Problem 1: How much information does a binding site need?

The genome of *E. coli* has $4.6\times 10^{6}$ base pairs. A regulatory protein must find its binding site among them. (a) How many bits are needed to specify one position in the genome? (b) A position of the binding site is one base in 70% of the known sites and each of the other three in 10%. Find its entropy and its information content, taking the four bases as equally likely elsewhere in the genome. (c) A site carries a total information of 12 bits. How often does a sequence that fits it as well occur by chance in the genome? (d) How many bits should a site have to be found about once by chance, and how many positions like the one of (b) does that take?

:::{admonition} **Solution**
:class: dropdown solution

(a) One of $4.6\times 10^6$ equally likely positions: $\log_2(4.6\times 10^6) = 22.1$ bits.

(b) $S = -0.7\log_2 0.7 - 3\times 0.1\log_2 0.1 = 0.360 + 0.997 = 1.36$ bits. A position without preference has 2 bits, so the information content is $2 - 1.36 = 0.64$ bits.

(c) Each bit of information halves the fraction of random sequences that fit. A site of 12 bits is matched by a fraction $2^{-12}$ of random positions, so it occurs $4.6\times 10^6\times 2^{-12} \approx 1100$ times by chance. Such a site cannot be found reliably.

(d) One chance match needs $2^{-R}\times 4.6\times 10^6 \approx 1$, so $R = 22$ bits: the information of the site must equal the information needed to locate it. With 0.64 bits per position that takes about 35 positions. Real sites are shorter because their positions are better conserved, typically above 1 bit each.
:::

#### Problem 2: Residual entropy

(a) In a crystal of carbon monoxide each molecule can lie in one of two orientations, CO or OC, with almost the same energy. If the orientations are frozen in at random, what is the molar entropy of the crystal at $T = 0$? The measured value is 4.6 J/(mol K). (b) In ice each oxygen is bonded to four neighbors, with one hydrogen on each bond. A water molecule can place its two own hydrogens on any two of its four bonds. Count the orientations of one molecule. (c) An orientation of the whole crystal is acceptable only if every bond holds exactly one hydrogen. Treating the bonds as independent, each of the $2N$ bonds of a crystal of $N$ molecules is acceptable with probability $1/2$. Estimate the number of acceptable configurations and the molar residual entropy of ice. The measured value is 3.4 J/(mol K).

:::{admonition} **Solution**
:class: dropdown solution

(a) Two orientations for each of $N$ molecules give $\Omega = 2^N$ and $S = N k_B\ln 2$. Per mole, $R\ln 2 = 5.76$ J/(mol K). The measured 4.6 J/(mol K) is smaller: the two orientations are not quite equally likely, and the crystal orders partly before it freezes.

(b) Two bonds out of four: $\binom{4}{2} = 6$ orientations.

(c) Without the bond rule there are $6^N$ configurations. A bond is shared by two molecules, and each of them puts a hydrogen on it with probability $1/2$. Of the four combinations, two give exactly one hydrogen, so a bond is acceptable with probability $1/2$:

$$
\Omega \approx 6^N\left(\frac{1}{2}\right)^{2N} = \left(\frac{3}{2}\right)^N \quad\Longrightarrow\quad S = R\ln\frac{3}{2} = 3.37\ \text{J/(mol K)}
$$

Pauling's estimate agrees with the measured 3.4 J/(mol K). An entropy measured with a calorimeter confirms a count of microstates.
:::

#### Problem 3: The entropy cost of folding a protein

In the unfolded state each residue of a protein can take about 6 backbone conformations independently of the others. The folded state is a single conformation. (a) How many conformations does an unfolded chain of 100 residues have, and how many bits are needed to specify one? (b) Find the molar conformational entropy that is lost on folding. (c) Find the corresponding free energy cost $T\Delta S$ at 298 K, and compare with the typical stability of a folded protein, 20 to 60 kJ/mol. What does the comparison say? (d) A chain that tried one conformation every $10^{-13}$ s would need how long to try them all?

:::{admonition} **Solution**
:class: dropdown solution

(a) $\Omega = 6^{100} = 6.5\times 10^{77}$ conformations, and $100\log_2 6 = 258$ bits.

(b) $\Delta S = R\ln \Omega = 100\,R\ln 6 = 1490$ J/(mol K) is lost.

(c) $T\Delta S = 298\times 1490 = 444$ kJ/mol. The stability of the folded state is ten times smaller. Folding is therefore a small difference of two large terms: the entropy lost by the chain is almost exactly paid for by the interactions in the folded state and by the entropy gained by the water that is released from nonpolar side chains. This near cancellation is why proteins unfold with a small change of temperature or of solvent.

(d) $6.5\times 10^{77}\times 10^{-13}$ s $= 6.5\times 10^{64}$ s, against an age of the universe of $4\times 10^{17}$ s. Proteins fold in milliseconds, so they do not search at random. This is Levinthal's paradox, and its resolution is that the energy guides the search.
:::

#### Problem 4: Maximum entropy with a known energy

A molecule has three conformations with energies $0$, $\varepsilon$ and $2\varepsilon$. Its average energy is measured to be $\varepsilon/2$. (a) Write the maximum entropy probabilities in terms of $x = e^{-\beta\varepsilon}$. (b) Solve for $x$ and find the three probabilities. (c) Find $\beta\varepsilon$. (d) The distribution $(3/4, 0, 1/4)$ has the same average energy. Compare its entropy with that of the maximum entropy distribution. What does it assume that was not given?

:::{admonition} **Solution**
:class: dropdown solution

(a) $p_k = e^{-\beta E_k}/Z$ gives $p_0 = 1/Z$, $p_1 = x/Z$, $p_2 = x^2/Z$ with $Z = 1 + x + x^2$.

(b) The average energy, in units of $\varepsilon$:

$$
\frac{x + 2x^2}{1 + x + x^2} = \frac{1}{2} \quad\Longrightarrow\quad 3x^2 + x - 1 = 0, \quad x = \frac{\sqrt{13} - 1}{6} = 0.434
$$

Then $Z = 1.623$ and the probabilities are $0.616$, $0.268$ and $0.116$. Check: $0.268 + 2\times 0.116 = 0.500$.

(c) $\beta\varepsilon = -\ln 0.434 = 0.834$. With $\beta = 1/k_BT$ this says $k_BT = 1.2\,\varepsilon$.

(d) Maximum entropy: $S = -(0.616\ln 0.616 + 0.268\ln 0.268 + 0.116\ln 0.116) = 0.90$. The other distribution: $S = -(0.75\ln 0.75 + 0.25\ln 0.25) = 0.56$. It has the right average but assumes that the middle conformation never occurs, which nothing in the measurement supports.
:::

#### Problem 5: Telling two models apart

A receptor is bound to its ligand with probability $P = 0.6$. A competing model says $Q = 0.5$. The receptor is observed at $N$ well-separated times, and each observation finds it bound or free. (a) Compute $D(P\|Q)$ for one observation. (b) The logarithm of the ratio of the probabilities that the two models give to the whole record grows, on average, as $N D(P\|Q)$. How many observations are needed before the true model is favored by 100 to 1? (c) Compute $D(Q\|P)$. Is the asymmetry large here? (d) A third model says that the receptor is always bound. What is the relative entropy of the truth from it, and what does the value mean?

:::{admonition} **Solution**
:class: dropdown solution

(a) $D(P\|Q) = 0.6\ln(0.6/0.5) + 0.4\ln(0.4/0.5) = 0.1094 - 0.0893 = 0.0201$.

(b) A ratio of 100 to 1 is a logarithm of $\ln 100 = 4.6$, reached on average after $N = 4.6/0.0201 \approx 230$ observations. The relative entropy is small because the models are close, and close models need many data. The rate function of Lecture 1.3 said the same from the other side: $e^{-N I(0.6)}$ is the probability that a fair coin imitates a 60% coin for $N$ tosses.

(c) $D(Q\|P) = 0.5\ln(0.5/0.6) + 0.5\ln(0.5/0.4) = -0.0912 + 0.1116 = 0.0204$. For two distributions that are close, the relative entropy is nearly symmetric: both orders reduce to the same quadratic form, the parabola of the rate function.

(d) The model gives probability zero to "free", which the true distribution produces 40% of the time: $D = 0.6\ln(0.6/1) + 0.4\ln(0.4/0) = \infty$. A single observation of a free receptor rules the model out for good. A model should never assign zero probability to something that can happen.
:::

#### Problem 6: The entropy of a continuous variable

For a continuous variable the entropy is defined with the density, $S = -\int p(x)\ln p(x)\,dx$. (a) Show that a Gaussian of variance $\sigma^2$ has $S = \tfrac{1}{2}\ln(2\pi e\,\sigma^2)$. (b) Evaluate $S$ for a bond length with $\sigma = 0.04$ Å, with the length in Å and then in pm. Can this entropy be negative? What is wrong with it as a measure of missing information? (c) Show that the difference of the entropies of two Gaussians does not depend on the unit of length. (d) Show the same for the relative entropy of two Gaussians, using the result of the example. Why is the relative entropy the right generalization of entropy to continuous variables?

#### Problem 7: Where the Gaussian comes from

(a) A continuous variable on the whole real line has a known mean $\mu$ and a known variance $\sigma^2$. Show that the maximum entropy density is the Gaussian. Use two multipliers, one for $\langle x\rangle$ and one for $\langle x^2\rangle$. (b) A positive variable has a known mean $\langle t\rangle$. Show that the maximum entropy density is the exponential, and find its rate. (c) A molecule has a known average kinetic energy $\langle \tfrac{1}{2}mv_x^2\rangle$ and nothing else is known about its velocity. What is the least biased distribution of $v_x$? Compare with Lecture 1.2. (d) Lecture 1.3 obtained the Gaussian as the limit of a sum of many independent terms. In what sense do the two derivations say the same thing?

#### Problem 8: Project: the entropy of a tilted die and the rare averages of a fair one

Use the widget of this lecture. (a) Record the entropy $S$ of the maximum entropy die for averages from 1.5 to 5.5 in steps of 0.5, and plot $\ln 6 - S$ against the average. Where is its minimum, and what is its shape near the minimum? (b) Roll $N$ fair dice in Python and estimate the probability that their average is 4.5 or more, for $N = 10$, 20 and 40, from at least $10^6$ trials each. (c) Plot $-\ln P/N$ against $1/N$. Does it approach the value of $\ln 6 - S$ that you recorded for an average of 4.5? (d) Explain the agreement with the two readings of the relative entropy given in this lecture: when $N$ fair dice produce an unusual average, what do their faces look like?
