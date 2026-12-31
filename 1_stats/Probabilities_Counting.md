---
kernelspec:
  name: python3
  display_name: Python 3
---

# Probability Theory

[Slides for this lecture](https://dpotoyan.github.io/Statmech4ChemBio/slides/1_stats/Probabilities_Counting.html)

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

- A system of $10^{23}$ molecules cannot be followed one molecule at a time. Statistical mechanics asks instead **how likely** each arrangement is, and the tools for that are probability and counting.
- The **sample space** $\Omega$ is the set of all elementary outcomes of a trial. In statistical mechanics an elementary outcome is a **microstate**, and an event that collects many microstates is a **macrostate**.
- When all microstates are equally likely, a probability is a fraction: $P(A) = n(A)/n(\Omega)$. Four rules (positivity, normalization, addition, product) build every other probability from simple ones.
- **Bayes' theorem**, $P(A|B)\,P(B) = P(B|A)\,P(A)$, turns one conditional probability into the other. It is how data update a belief, and it explains why a positive result from a good test can still mean the disease is unlikely.
- **Binomial and multinomial coefficients** count the microstates of a macrostate. For large $N$ the most even macrostate has overwhelmingly more microstates than any other: this is why a gas fills its box.
- **Stirling's approximation**, $\ln N! \approx N\ln N - N$, turns the factorials of large systems into smooth functions that can be differentiated and maximized.

:::

### A box of gas

:::{figure} ./figs/gas_box.gif
:align: center
:width: 360px

Fig. 120 gas atoms released from the left half of a box, teal while in the left half and orange in the right. Each frame is one arrangement of all the atoms; the movie restarts from the release.
:::

Watch the animation for a while and the same few questions come up:

- **The atoms never gather in one corner.** Nothing in the laws of motion forbids it. Why does it not happen?
- **The gas spreads out but never un-spreads.** Played backwards, each collision would still obey Newton's laws. What picks the direction?
- **A snapshot is never exactly uniform.** How large are the deviations, and how do they depend on the number of atoms?

Following every atom cannot answer these questions, and does not need to. Each one is about **how many arrangements** look a certain way compared with all the others. This lecture builds the language for that count; the rest of the course turns it into thermodynamics.

### Sample space, microstates and macrostates

A **trial** is anything with an uncertain result: an experiment, a simulation, a snapshot of the gas. The **sample space** $\Omega$ is the set of all its elementary outcomes, the ones that cannot be broken into simpler outcomes. An **event** is any subset of $\Omega$.

| trial | sample space $\Omega$ | size $n(\Omega)$ | an event |
| :-- | :-- | :-- | :-- |
| roll a die | $\{1, 2, 3, 4, 5, 6\}$ | 6 | even: $\{2, 4, 6\}$ |
| toss a coin | $\{H, T\}$ | 2 | heads: $\{H\}$ |
| toss three coins | $\{HHH, HHT, \dots, TTT\}$ | $2^3 = 8$ | two heads: $\{HHT, HTH, THH\}$ |
| place $N$ atoms in two halves of a box | every left/right assignment | $2^N$ | $n$ atoms on the left |
| place one atom in a box of length $L$ | all positions $0 \le x \le L$ | infinite | right half: $L/2 < x \le L$ |

Statistical mechanics renames these objects:

- **A microstate is one elementary outcome.** For the gas it is the full list of which atom is where.
- **A macrostate is an event**, defined by what is measured: "$n$ atoms in the left half", "total energy $E$". It usually contains a great many microstates.
- **The same macrostate can be reached in different numbers of ways.** For three coins, "three heads" has one microstate and "two heads" has three. That difference in counts is the whole subject of this lecture.
- **One letter for the set and for the count.** The sample space is $\Omega$, and the number of microstates in a macrostate is written with the same letter and an argument, $\Omega(n)$ or $\Omega(E)$: the size of the part of the sample space that the macrostate selects.

### Probability by counting

If every elementary outcome is equally likely, the probability of an event is the fraction of the sample space it occupies.

:::{important} **Probability as a fraction of the sample space**

$$
P(A) = \frac{n(A)}{n(\Omega)}
$$

- $n(A)$: the number of elementary outcomes in the event $A$. Rolling an even number: $n(A) = 3$.
- $n(\Omega)$: the size of the sample space. One die: $n(\Omega) = 6$, so $P(\text{even}) = 1/2$.
- Valid only when all elementary outcomes are **equally likely**. For a gas in equilibrium this is the assumption on which the course is built (Lecture 3.1).
:::

Events are sets, so they combine like sets. The **intersection** $A \cap B$ is "both $A$ and $B$"; the **union** $A \cup B$ is "$A$ or $B$ or both". Counting the outcomes in each region gives their probabilities:

```{code-cell} python
:tags: [hide-input]
space = {1, 2, 3, 4, 5, 6}      # one roll of a die
A = {1, 2, 3, 4, 5}             # not a six
B = {4, 5, 6}                   # more than three

P = lambda event: len(event) / len(space)
print(f"P(A) = {P(A):.3f}   P(B) = {P(B):.3f}   P(A and B) = {P(A & B):.3f}   P(A or B) = {P(A | B):.3f}")
```

```{code-cell} python
:tags: [hide-input]
# fig: prob_venn
from matplotlib.patches import Circle, FancyBboxPatch

fig, ax = plt.subplots(figsize=(6.2, 3.4))
ax.add_patch(FancyBboxPatch((0.05, 0.05), 5.9, 3.3, boxstyle="round,pad=0,rounding_size=0.15", fc="#f8f9fa", ec=GRAY, lw=1.4))
ax.add_patch(Circle((2.35, 1.7), 1.35, fc=TEAL, ec=TEAL, alpha=0.18, lw=0))
ax.add_patch(Circle((2.35, 1.7), 1.35, fc="none", ec=TEAL, lw=2.2))
ax.add_patch(Circle((3.75, 1.7), 1.05, fc=ORANGE, ec=ORANGE, alpha=0.18, lw=0))
ax.add_patch(Circle((3.75, 1.7), 1.05, fc="none", ec=ORANGE, lw=2.2))
for (x, y), face in zip([(1.6, 2.25), (1.5, 1.35), (2.2, 0.75), (3.15, 2.1), (3.15, 1.3), (4.3, 1.7)], "123456"):
    ax.text(x, y, face, ha="center", va="center", fontsize=17, weight="bold")
ax.text(0.3, 0.35, r"$\Omega$", fontsize=16, color=GRAY, va="center")
ax.text(0.35, 3.12, r"$A$: not a six", fontsize=13, color=TEAL, va="center")
ax.text(3.45, 3.12, r"$B$: more than three", fontsize=13, color=ORANGE, va="center")
ax.text(3.15, 0.35, r"$A \cap B$", fontsize=13, ha="center", va="center")
ax.annotate("", xy=(3.15, 0.95), xytext=(3.15, 0.55), arrowprops=dict(arrowstyle="-|>", color="k", lw=1.2))
ax.set_xlim(0, 6); ax.set_ylim(0, 3.4); ax.set_aspect("equal"); ax.axis("off")
plt.show()
```

Fig. One roll of a die. The six outcomes (black) fill the sample space $\Omega$; the event $A$ (teal) holds five of them, the event $B$ (orange) three, and two outcomes lie in both.

- **Probabilities are areas counted in outcomes.** $P(A) = 5/6$, $P(B) = 3/6$, $P(A \cap B) = 2/6$.
- **Overlapping events do not simply add.** The overlap would be counted twice: $P(A \cup B) = P(A) + P(B) - P(A \cap B) = 5/6 + 3/6 - 2/6 = 1$.

### The rules of probability

Counting works for dice, but most probabilities in physics are not found by listing outcomes. They are built from simpler ones with four rules, the axioms of probability.

:::{important} **The rules of probability**

| rule | formula | for a die |
| :-- | :-- | :-- |
| positivity | $P(A) \ge 0$ | no event is less likely than impossible |
| normalization | $P(\Omega) = 1$ | some face always comes up |
| addition, for mutually exclusive events ($A_i \cap A_j = \emptyset$) | $P(A_1 \cup A_2 \cup \dots) = P(A_1) + P(A_2) + \dots$ | an even face: $\frac{1}{6} + \frac{1}{6} + \frac{1}{6} = \frac{1}{2}$ |
| product, for independent events | $P(A_1 \cap A_2 \cap \dots) = P(A_1)\,P(A_2)\cdots$ | a 3 and then a 5: $\frac{1}{6}\cdot\frac{1}{6} = \frac{1}{36}$ |

- **Mutually exclusive**: the events cannot happen together, so their probabilities add.
- **Independent**: one event says nothing about the other, so their probabilities multiply.
- **Complement** follows from the first three: $A$ and "not $A$" are exclusive and fill $\Omega$, so $P(\bar{A}) = 1 - P(A)$.
:::

The product rule already answers the first question about the gas. Each atom is in the left half with probability $1/2$, independently of the others, so

$$
P(\text{all } N \text{ atoms on the left}) = \left(\tfrac{1}{2}\right)^N
$$

For $N = 10$ that is $10^{-3}$: it happens about once in a thousand snapshots. For $N = 100$ it is $10^{-30}$, and for a mole of gas, $N = 6\times 10^{23}$, it is a number with $10^{23}$ zeros after the decimal point. The arrangement is allowed. It is only outnumbered.

### Conditional probability and Bayes' theorem

Learning that $B$ happened changes the probability of $A$. The **conditional probability** $P(A|B)$ is the probability of $A$ counted only among the outcomes where $B$ happened. For a die, $P(4\,|\,\text{even}) = 1/3$: knowing the face is even leaves three outcomes, and one of them is a 4.

Three related probabilities describe two events:

- **Joint** $P(A, B)$: both happen.
- **Marginal** $P(A) = \sum_B P(A, B)$: $A$ happens, whatever $B$ does.
- **Conditional** $P(A|B) = P(A, B)/P(B)$: $A$ happens, given that $B$ did.

```{code-cell} python
:tags: [hide-input]
# fig: prob_mosaic
from matplotlib.patches import Rectangle

pX, sens, fpr = 0.2, 0.9, 0.15                       # P(X), P(+|X), P(+|not X), for display
fig, ax = plt.subplots(figsize=(7.2, 3.6))
cells = [(0, 0, pX, sens, CARDINAL, 1.0, r"$P(X,+)$"), (0, sens, pX, 1 - sens, CARDINAL, 0.25, ""),
         (pX, 0, 1 - pX, fpr, ORANGE, 1.0, r"$P(\bar X,+)$"), (pX, fpr, 1 - pX, 1 - fpr, GRAY, 0.18, r"$P(\bar X,-)$")]
for x, y, w, h, col, a, lab in cells:
    ax.add_patch(Rectangle((x, y), w, h, fc=col, alpha=a, ec="white", lw=2.5))
    if lab:
        ax.text(x + w / 2, y + h / 2, lab, ha="center", va="center", fontsize=14, color="white" if a == 1 else "k")
ax.text(pX / 2, -0.09, r"$P(X)$", ha="center", va="top", fontsize=14, color=CARDINAL)
ax.text(pX + (1 - pX) / 2, -0.09, r"$P(\bar X) = 1 - P(X)$", ha="center", va="top", fontsize=14, color=GRAY)
ax.annotate("", xy=(-0.015, 0), xytext=(-0.015, sens), arrowprops=dict(arrowstyle="<->", color=CARDINAL, lw=1.4))
ax.text(-0.03, sens / 2, r"$P(+|X)$", ha="right", va="center", fontsize=14, color=CARDINAL)
ax.annotate("", xy=(1.015, 0), xytext=(1.015, fpr), arrowprops=dict(arrowstyle="<->", color=ORANGE, lw=1.4))
ax.text(1.03, fpr / 2, r"$P(+|\bar X)$", ha="left", va="center", fontsize=14, color=ORANGE)
ax.set_xlim(-0.2, 1.2); ax.set_ylim(-0.2, 1.02); ax.axis("off")
plt.show()
```

Fig. A unit square cut by two questions: is a person sick ($X$, red, columns) and does the test come out positive ($+$, rows)? Column widths are marginal probabilities, the heights inside a column are conditional probabilities, and each area is a joint probability. Here $P(X) = 0.2$ so the sick column is visible.

- **Every area is a width times a height.** $P(X, +) = P(+|X)\,P(X)$: the joint probability is a marginal times a conditional.
- **The same area can be cut the other way.** Slicing by test result first gives $P(X, +) = P(X|+)\,P(+)$. Setting the two equal is Bayes' theorem.

:::{important} **Bayes' theorem**

$$
P(A, B) = P(A|B)\,P(B) = P(B|A)\,P(A)
$$

$$
P(A|B) = \frac{P(B|A)\,P(A)}{P(B)}
$$

- $P(A|B)$ and $P(B|A)$ are different numbers. Bayes' theorem converts one into the other.
- The denominator is a marginal, found by summing over the alternatives: $P(B) = P(B|A)\,P(A) + P(B|\bar{A})\,P(\bar{A})$.
- Die: $P(4\,|\,\text{even}) = \dfrac{P(\text{even}\,|\,4)\,P(4)}{P(\text{even})} = \dfrac{1\cdot\frac{1}{6}}{\frac{1}{2}} = \dfrac{1}{3}$.
:::

:::{note} **Example: a positive test**

A test for a cancer is 90% accurate: it is positive in 90% of patients who have the cancer, and negative in 90% of people who do not. One person in a hundred has the cancer. You test positive. How likely is it that you have the cancer?

**Solution.** Write $X$ for having the cancer. The data are $P(+|X) = 0.9$, $P(+|\bar{X}) = 0.1$ and $P(X) = 0.01$. Bayes' theorem, with the denominator written out:

$$
\begin{aligned}
P(X|+) &= \frac{P(+|X)\,P(X)}{P(+|X)\,P(X) + P(+|\bar{X})\,P(\bar{X})} \\[4pt]
&= \frac{0.9 \times 0.01}{0.9 \times 0.01 + 0.1 \times 0.99} = 0.083
\end{aligned}
$$

About 8%, not 90%. In a thousand people, 10 are sick and 9 of them test positive; 990 are healthy and 99 of them test positive too. The healthy are so many that their few errors outnumber the true positives.
:::

The widget repeats the count with your own numbers. Lower the prevalence and the posterior falls even for an excellent test; then test the positives a second time, using the first answer as the new prior.

```{anywidget} ../widgets/bayes_test.mjs
{"prevalence": 0.01, "sensitivity": 0.9, "specificity": 0.9}
```

- **The prior matters as much as the test.** At a prevalence of 50% the same test gives a posterior of 90%.
- **A second positive test helps a lot.** The prior is now 8.3%, and the posterior climbs to 45% (Problem 4).
- **The posterior saturates with the prevalence.** Write $x = P(X)$ for the prevalence and $c$ for the ratio of the false positive rate to the true positive rate. Bayes' theorem becomes

$$
P(X|+) = \frac{x}{x + c\,(1 - x)} \;\approx\; \frac{x}{x + c} \quad (x \ll 1), \qquad c = \frac{P(+|\bar{X})}{P(+|X)}
$$

Here $c = 0.1/0.9 = 0.11$. The posterior grows in proportion to $x$ while $x \ll c$, passes one half near $x = c$, and levels off at 1. A test is informative only where the condition is more common than its false positives. The same curve returns as the Langmuir isotherm of Lecture 3.4 and the binding curve of Lecture 3.5, with a pressure or a concentration in the place of $x$.

:::{tip} **Going further: prior, likelihood and posterior**
:class: dropdown

Bayes' theorem is also how a model parameter $\theta$ is learned from data $D$:

$$
\underbrace{P(\theta|D)}_{\text{posterior}} = \frac{\overbrace{P(D|\theta)}^{\text{likelihood}}\;\overbrace{P(\theta)}^{\text{prior}}}{\underbrace{P(D)}_{\text{evidence}}}
$$

- **Prior** $P(\theta)$: what is believed about $\theta$ before the data. With no information, a uniform distribution.
- **Likelihood** $P(D|\theta)$: how probable the data are for a given $\theta$. For a coin with bias $\theta$ and the data $HTHH$, it is $\theta^3(1 - \theta)$.
- **Evidence** $P(D)$: the probability of the data averaged over all $\theta$. It only normalizes the posterior.
- **Posterior** $P(\theta|D)$: the updated belief. With a uniform prior the posterior for $HTHH$ peaks at $\theta = 3/4$, the observed fraction of heads.

[Theoretical Biophysics 2.1](https://dpotoyan.github.io/TheoBiophys/bayes-maxent/) builds on this to fit models of molecular systems to data.
:::

### Counting microstates

When all microstates are equally likely, the probability of a macrostate is the number of its microstates divided by the total. Counting microstates is therefore the central calculation of statistical mechanics. Two formulas cover most cases.

#### Two states: the binomial coefficient

$N$ molecules each sit in one of two states: the left or right half of a box, spin up or down, a ligand bound or free. A macrostate fixes how many, $n$, are in the first state.

:::{important} **Microstates of a two-state system**

$$
\Omega(N, n) = \binom{N}{n} = \frac{N!}{n!\,(N - n)!}
$$

- $\Omega(N, n)$: the number of ways to choose **which** $n$ of the $N$ molecules are in the first state.
- $N!$ counts all orderings of the molecules; dividing by $n!$ and $(N - n)!$ removes the reorderings inside each group, which give the same microstate.
- Summed over all macrostates, $\sum_n \Omega(N, n) = 2^N$, the size $n(\Omega)$ of the whole sample space: each molecule has two choices.
- With equal odds for the two states, $P(n) = \Omega(N, n)/2^N$.
:::

:::{note} **Example: 1000 argon atoms**

A container holds 1000 argon atoms, each equally likely to be in either half. What is the probability of finding exactly 500 atoms in the left half? Exactly 400?

**Solution.**

$$
\begin{aligned}
P(500) &= \frac{1}{2^{1000}}\,\frac{1000!}{500!\,500!} = 0.025 \\[4pt]
P(400) &= \frac{1}{2^{1000}}\,\frac{1000!}{400!\,600!} = 4.6\times 10^{-11}
\end{aligned}
$$

The even split is the most likely single macrostate, yet it happens only one time in 40: macrostates close to it are nearly as likely. A 40/60 split is already half a billion times rarer than the even one.
:::

```{code-cell} python
:tags: [hide-input]
from scipy.special import comb

N = 1000
for n in [500, 450, 400, 1000]:
    print(f"n = {n:4d} on the left:  P = Ω(N, n) / 2^N = {comb(N, n, exact=True) / 2**N:.2e}")
```

The widget places atoms at random again and again and counts the left half each time. Each snapshot is one microstate; the histogram collects the macrostates.

```{anywidget} ../widgets/gas_halves.mjs
{"N": 10}
```

- **The snapshots follow the count.** After a few thousand snapshots the histogram sits on $\Omega(N, n)/2^N$: equally likely microstates and counting are all it takes.
- **One box many times, or many boxes once.** The widget follows a single box through time. A thousand boxes prepared in the same way and looked at once would give the same histogram. Statistical mechanics computes the second kind of average, over an **ensemble** of copies, and takes it to equal the first, the average over time. That assumption is the ergodic hypothesis, and Lecture 5.2 comes back to it.
- **"All on the left" is common for 4 atoms and never seen for 100.** It happens once in 16 snapshots for $N = 4$ and once in $10^{30}$ for $N = 100$.
- **The peak narrows as $N$ grows.** On the axis $n/N$ the spread is $1/(2\sqrt{N})$: 16% of the box for 10 atoms, 1.6% for 1000.

```{code-cell} python
:tags: [hide-input]
# fig: prob_binomial_sharpening
from scipy.special import gammaln

fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.7), gridspec_kw={"width_ratios": [1.5, 1], "wspace": 0.3})
for N, col in zip([10, 100, 1000, 10000], [GRAY, PURPLE, TEAL, CARDINAL]):
    n = np.arange(N + 1)
    lnW = gammaln(N + 1) - gammaln(n + 1) - gammaln(N - n + 1)
    ax.plot(n / N, np.exp(lnW - lnW.max()), color=col, lw=2.2, marker="o" if N == 10 else None, ms=5, label=f"N = {N:,}")
ax.legend(loc="upper right")
ax.set_xlim(0, 1); ax.set_ylim(0, 1.06)
ax.set_xlabel("fraction in the left half, $n/N$"); ax.set_ylabel(r"$\Omega(N, n)\,/\,\Omega_{\max}$")

Ns = np.logspace(0.5, 4.2, 40)
bx.loglog(Ns, 0.5 / np.sqrt(Ns), color=CARDINAL, lw=2.2)
rng = np.random.default_rng(1)
Nsim = np.array([4, 10, 30, 100, 300, 1000, 3000, 10000])
bx.loglog(Nsim, [np.std(rng.binomial(N, 0.5, 20000) / N) for N in Nsim], "o", color=TEAL, ms=7)
bx.text(60, 0.17, r"$\dfrac{1}{2\sqrt{N}}$", color=CARDINAL, fontsize=15)
bx.text(500, 0.06, "simulated", color=TEAL, fontsize=12.5)
bx.set_xlabel("number of atoms, $N$"); bx.set_ylabel(r"spread of $n/N$")
plt.show()
```

Fig. Left: the number of microstates of each macrostate, relative to the even split, for 10 to 10,000 atoms. Right: the spread (standard deviation) of the fraction on the left, from 20,000 simulated snapshots (teal) and from the binomial distribution (red).

- **More atoms, the same peak squeezed.** Every curve is centered on $n/N = 1/2$, and the width shrinks as $1/\sqrt{N}$.
- **For a mole the peak is a spike.** With $N = 6\times 10^{23}$ the spread is $6\times 10^{-13}$ of the box: the macrostate "uniform density" is all that is ever observed. This is the answer to why a gas fills its container.

#### Many states: the multinomial coefficient

With $m$ states instead of two, a macrostate lists the occupation of each, $n_1, n_2, \dots, n_m$ with $\sum_i n_i = N$. The same argument, all orderings divided by the reorderings inside each group, gives

:::{important} **Microstates of a many-state system**

$$
\Omega(n_1, n_2, \dots, n_m) = \frac{N!}{n_1!\,n_2!\cdots n_m!}, \qquad \sum_{i=1}^{m} n_i = N
$$

- $n_i$: the number of molecules in state $i$, for example in energy level $i$ or in region $i$ of a box.
- For $m = 2$ it is the binomial coefficient, with $n_1 = n$ and $n_2 = N - n$.
:::

For 100 molecules in three equal regions of a box, the more even the partition, the more microstates it has:

| partition $(n_1, n_2, n_3)$ | microstates $\Omega$ |
| :-- | :-- |
| 50, 50, 0 | $1.0\times 10^{29}$ |
| 50, 25, 25 | $1.3\times 10^{43}$ |
| 34, 33, 33 | $4.2\times 10^{45}$ |

Emptying one region costs a factor of $10^{16}$ in microstates, for only 100 molecules.

### Stirling's approximation

The counts above contain factorials of the number of molecules. For $N \sim 10^{23}$ neither a calculator nor a computer can evaluate $N!$. Its logarithm, however, is a sum that an integral approximates very well:

$$
\ln N! = \sum_{k=1}^{N}\ln k \;\approx\; \int_1^N \ln x\,dx = N\ln N - N + 1
$$

:::{important} **Stirling's approximation**

$$
\ln N! \approx N\ln N - N \qquad\qquad N! \approx N^N e^{-N}\sqrt{2\pi N}
$$

- The first form is the one used throughout the course. Its error, $\frac{1}{2}\ln(2\pi N)$, grows only as $\ln N$, while $\ln N!$ grows as $N\ln N$.
- The second form, with $\sqrt{2\pi N}$, is accurate to $1/(12N)$ even for small $N$.
:::

```{code-cell} python
:tags: [hide-input]
# fig: prob_stirling
N = np.arange(2, 201)
exact = gammaln(N + 1)
crude = N * np.log(N) - N
better = crude + 0.5 * np.log(2 * np.pi * N)

fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"wspace": 0.3})
ax.plot(N[:48], exact[:48], "o", color=GRAY, ms=4.5, label=r"exact $\ln N!$")
ax.plot(N[:48], crude[:48], color=ORANGE, ls="--", label=r"$N\ln N - N$")
ax.plot(N[:48], better[:48], color=TEAL, label=r"$N\ln N - N + \frac{1}{2}\ln 2\pi N$")
ax.set_xlabel("$N$"); ax.set_ylabel(r"$\ln N!$"); ax.legend(loc="upper left")

bx.loglog(N, (exact - crude) / exact, color=ORANGE, ls="--")
bx.loglog(N, (exact - better) / exact, color=TEAL)
bx.text(30, 0.11, r"$N\ln N - N$", color=ORANGE, fontsize=12.5)
bx.text(2.2, 4e-6, r"with $\sqrt{2\pi N}$", color=TEAL, fontsize=12.5)
bx.set_xlabel("$N$"); bx.set_ylabel(r"relative error in $\ln N!$")
plt.show()
```

Fig. Left: $\ln N!$ (gray points) and its two Stirling approximations. Right: their relative errors, which shrink as $N$ grows.

- **The simple form is better than 1% from $N = 100$ on.** At $N = 10^{23}$ its relative error is about $5\times 10^{-24}$.
- **What matters in this course is $\ln \Omega$, not $\Omega$.** Logarithms turn the products of factorials into sums, and Stirling turns the sums into smooth functions that can be differentiated. Entropy (Lecture 1.4) is exactly this logarithm.

:::{note} **Example: how many microstates does the even split have?**

Use Stirling's approximation to estimate $\ln \Omega(N, N/2)$ for large $N$.

**Solution.** Apply $\ln N! \approx N\ln N - N$ to each factorial:

$$
\begin{aligned}
\ln \Omega\!\left(N, \tfrac{N}{2}\right) &= \ln N! - 2\ln\!\left(\tfrac{N}{2}\right)! \\
&\approx N\ln N - N - 2\left[\tfrac{N}{2}\ln\tfrac{N}{2} - \tfrac{N}{2}\right] = N\ln 2
\end{aligned}
$$

So $\Omega(N, N/2) \approx 2^N$: the even split alone has nearly as many microstates as all macrostates together. For $N = 1000$ the exact value is $\ln \Omega = 689.5$ against $N\ln 2 = 693.1$; the difference, $\frac{1}{2}\ln(\pi N/2)$, is what the $\sqrt{2\pi N}$ term recovers.
:::

:::{tip} **Going further: where the $\sqrt{2\pi N}$ comes from**
:class: dropdown

The factorial can be written as an integral, which integration by parts, done $N$ times, confirms:

$$
N! = \int_0^\infty x^N e^{-x}\,dx = \int_0^\infty e^{\,g(x)}\,dx, \qquad g(x) = N\ln x - x
$$

The integrand is the product of a rising power and a falling exponential, so it has a single peak. The slope $g'(x) = N/x - 1$ vanishes at $x = N$, where the curvature is $g''(N) = -1/N$. To second order around the peak,

$$
g(x) \approx N\ln N - N - \frac{(x - N)^2}{2N}
$$

The first two terms are the simple form of Stirling's approximation: the logarithm of the height of the peak. The third makes the integrand a Gaussian of width $\sqrt{N}$ centered on $x = N$. The peak is far narrower than its distance from zero, so the lower limit can be moved to $-\infty$, and the Gaussian integral of Lecture 1.2 ([Appendix A1](../appendix_a/a1_gaussian.md)) gives the rest:

$$
N! \approx N^N e^{-N}\int_{-\infty}^{\infty} e^{-(x - N)^2/2N}\,dx = N^N e^{-N}\sqrt{2\pi N}
$$

This way of doing an integral, by its highest point and the Gaussian around it, is called **Laplace's method** ([Appendix A2](../appendix_a/a2_laplace.md)). It works whenever the exponent is proportional to a large number, and the course uses it again and again: a sum over the macrostates of $10^{23}$ molecules is its largest term times a correction that does not matter in the logarithm.
:::

### Summary

:::{list-table}
:header-rows: 1
:widths: 22 38 40

* - idea
  - key equation
  - what it says
* - probability by counting
  - $P(A) = \dfrac{n(A)}{n(\Omega)}$
  - for equally likely microstates, a probability is a fraction of the sample space
* - addition rule
  - $P(A_1 \cup A_2) = P(A_1) + P(A_2)$
  - exclusive events: probabilities add
* - product rule
  - $P(A_1 \cap A_2) = P(A_1)\,P(A_2)$
  - independent events: probabilities multiply; all $N$ atoms on the left has $P = 2^{-N}$
* - Bayes' theorem
  - $P(A|B) = \dfrac{P(B|A)\,P(A)}{P(B)}$
  - turns one conditional probability into the other; the prior matters
* - two-state counting
  - $\Omega(N, n) = \dfrac{N!}{n!\,(N - n)!}$
  - microstates of a macrostate; the even split dominates, with spread $1/(2\sqrt{N})$
* - many-state counting
  - $\Omega = \dfrac{N!}{n_1!\,n_2!\cdots n_m!}$
  - the more even the occupations, the more microstates
* - Stirling
  - $\ln N! \approx N\ln N - N$
  - makes $\ln \Omega$ a smooth function of the occupations
:::

The next lecture turns outcomes into numbers, **random variables**, and asks for their averages and spreads.

### Problems

Problems 1 to 5 come with worked solutions. Problems 6 to 8 are for class and homework, without solutions.

#### Problem 1: Coins and dice

(a) A coin is flipped 10 times. What is the probability of exactly 4 heads? (b) Of the particular sequence HHHTTTHHHT? (c) A die is thrown 10 times. What is the probability that a 6 never comes up? (d) A die is thrown 3 times. What is the probability that the faces add up to 7?

:::{admonition} **Solution**
:class: dropdown solution

(a) Each of the $2^{10} = 1024$ sequences is equally likely, and $\Omega(10, 4) = 210$ of them have 4 heads: $P = 210/1024 = 0.205$.

(b) One sequence out of 1024: $P = 2^{-10} = 9.8\times 10^{-4}$. Any particular sequence, even HTHTHTHTHT, is this unlikely. "4 heads" is a macrostate; a sequence is a microstate.

(c) Each throw misses the 6 with probability $5/6$, independently: $P = (5/6)^{10} = 0.16$.

(d) There are $6^3 = 216$ outcomes. The triples with sum 7 are the permutations of (1, 1, 5), (1, 2, 4), (1, 3, 3) and (2, 2, 3): $3 + 6 + 3 + 3 = 15$ outcomes, so $P = 15/216 = 0.069$.
:::

#### Problem 2: Picking spins

A small magnetic cluster has 100 atoms, 10 of them with spin down. Ten atoms are chosen at random. What is the probability that all ten have spin up?

:::{admonition} **Solution**
:class: dropdown solution

All choices of 10 atoms out of 100 are equally likely: $n(\Omega) = \binom{100}{10}$. The favorable choices take all 10 from the 90 atoms with spin up: $n(A) = \binom{90}{10}$.

$$
P = \frac{\binom{90}{10}}{\binom{100}{10}} = \frac{90!\,90!}{80!\,100!} = 0.33
$$

The same number is the product of ten factors, $\frac{90}{100}\cdot\frac{89}{99}\cdots\frac{81}{91}$, one for each atom picked without putting it back.
:::

#### Problem 3: Ligands on a protein

A protein has 6 identical binding sites. (a) In how many ways can 2 ligand molecules be bound? (b) A receptor with 10 sites binds 3 molecules of ligand A and 2 of ligand B, one molecule per site. How many microstates does this macrostate have? (c) If every arrangement of the 5 molecules on the 10 sites is equally likely, what is the probability that the A molecules occupy sites 1, 2 and 3?

:::{admonition} **Solution**
:class: dropdown solution

(a) Choose 2 of the 6 sites: $\Omega = \binom{6}{2} = 15$.

(b) Three groups: 3 sites with A, 2 with B, 5 empty. $\Omega = \dfrac{10!}{3!\,2!\,5!} = 2520$.

(c) With A on sites 1 to 3, the two B molecules go on 2 of the 7 remaining sites: $\binom{7}{2} = 21$ microstates. $P = 21/2520 = 1/120$, which is also $1/\binom{10}{3}$: the B molecules do not affect where the A molecules are.
:::

#### Problem 4: Testing twice

A person who tested positive in the Example above takes a second, independent test of the same accuracy, and it is positive again. (a) What is the probability now that the person has the cancer? (b) How many positive tests in a row are needed before the probability exceeds 99%?

:::{admonition} **Solution**
:class: dropdown solution

(a) After the first test the probability is $0.083$. It becomes the prior for the second test:

$$
P(X|{+}{+}) = \frac{0.9 \times 0.083}{0.9 \times 0.083 + 0.1 \times 0.917} = 0.45
$$

The same number follows from treating the two results as one piece of data with $P({+}{+}|X) = 0.81$ and $P({+}{+}|\bar{X}) = 0.01$, which shows that updating one test at a time is consistent.

(b) Each positive test multiplies the odds $P(X)/P(\bar{X})$ by $0.9/0.1 = 9$. The odds start at $1/99$, and 99% means odds of 99, so $9^k \ge 99^2$, that is $k \ge 4.2$: five positive tests.
:::

#### Problem 5: Density fluctuations in a gas

A volume $V$ holds $N$ molecules of a dilute gas, so that each molecule is placed independently of the others. Divide the volume into two parts, $V_1$ and $V_2 = V - V_1$. (a) What is the probability $p$ that a given molecule is in $V_1$? (b) What is the probability that $N_1$ molecules are in $V_1$ and $N_2 = N - N_1$ in $V_2$? (c) What is the average number of molecules in $V_1$? (d) Show that the relative fluctuation $\sigma_{N_1}/\langle N_1\rangle$ shrinks as $1/\sqrt{N}$, and evaluate it for $V_1 = 1\ \mu\text{m}^3$ of air at room conditions.

:::{admonition} **Solution**
:class: dropdown solution

(a) The molecule is equally likely to be anywhere in $V$, so $p = V_1/V$.

(b) Choose which $N_1$ molecules are in $V_1$, then multiply the probabilities of independent molecules:

$$
P(N_1) = \frac{N!}{N_1!\,N_2!}\,p^{N_1}(1 - p)^{N_2}
$$

For $p = 1/2$ this is $\Omega(N, N_1)/2^N$, the result of the lecture.

(c) Each molecule contributes $p$ on average, so $\langle N_1\rangle = Np$.

(d) The variance of this binomial distribution is $\sigma_{N_1}^2 = Np(1 - p)$ (derived in Lecture 1.2), so

$$
\frac{\sigma_{N_1}}{\langle N_1\rangle} = \sqrt{\frac{1 - p}{Np}} \;\propto\; \frac{1}{\sqrt{N}}
$$

Air at 1 atm and 298 K has $P/k_BT = 2.5\times 10^{25}$ molecules per m$^3$, so $1\ \mu\text{m}^3 = 10^{-18}$ m$^3$ holds on average $2.5\times 10^{7}$ molecules. With $p \ll 1$ the relative fluctuation is $1/\sqrt{\langle N_1\rangle} = 2\times 10^{-4}$: even a volume the size of a bacterium has a density fixed to 0.02%.
:::

#### Problem 6: The entropy of mixing, previewed

(a) Use $\ln N! \approx N\ln N - N$ to show that for large $N$

$$
\ln \Omega(N, n) \approx -N\left[x\ln x + (1 - x)\ln(1 - x)\right], \qquad x = \frac{n}{N}
$$

(b) Plot the bracket as a function of $x$. Where is its maximum, and what is its value there? (c) Use the result to compare $\Omega$ for $x = 0.5$ and $x = 0.4$ when $N = 1000$, and check against the exact ratio from the Example on argon. The bracket returns in Lecture 1.4 as the entropy of a two-state system.

#### Problem 7: Restriction sites in a genome

The restriction enzyme EcoRI cuts DNA at the six-base sequence GAATTC. Treat a genome as a random sequence in which each of the four bases appears with probability $1/4$ at each position, independently. (a) What is the probability that the site begins at a given position? (b) How many sites do you expect in the 4.6 million base pairs of the *E. coli* genome, counting one strand? (c) What is the average length of the fragments the enzyme produces? (d) Name one reason why a real genome might not follow this estimate.

#### Problem 8: Project: porosity of a material

A simple model of a porous rock places overlapping disks at random in a box: the disks are the rock and the space between them the pores. For disks of area $v$ in a box of area $V$, the porosity (the fraction of the box not covered) is $\phi = e^{-Nv/V}$.

Place $N$ disks of diameter $d = 1$ at uniformly random positions in a square box. Divide the box into square cells of side $d$. Find the probability of having 0, 1, 2 or 3 disk centers in a cell for $\phi = 0.03$, 0.1 and 0.5. Before simulating, predict the answer: for points placed at random the number in a cell follows a Poisson distribution (Lecture 1.2). With what mean? Compare the prediction with your counts. Random disk placement is used to model real porous materials; see [R. Shkarin *et al.*, PLoS ONE 2019](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0215137).
