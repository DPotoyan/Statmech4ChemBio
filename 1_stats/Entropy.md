---
kernelspec:
  name: python3
  display_name: Python 3
---

# Entropy and Information

[Slides for this lecture](https://dpotoyan.github.io/Statmech4ChemBio/slides/1_stats/Entropy.html)

:::{admonition} **What you will learn**

- Entropy is a measure of information or uncertainty, quantified using probability distributions.
- When expressed in $\log_2$, entropy represents the number of binary (yes/no) questions needed to identify a microstate within a macrostate.
- Entropy quantifies the diversity of microstates, reaching its maximum for a uniform (flat) distribution.
- The Maximum Entropy (MaxEnt) principle provides the most unbiased way to infer probability distributions given empirical constraints.
- Relative entropy quantifies the information lost when approximating one probability distribution with another.
- Relative entropy also shows that information (or uncertainty) tends to increase irreversibly in the absence of external interventions.

:::

## Surprise and information

### Surprise (self-information)

The sequences

$$
HHHHHHH \quad \text{and} \quad HTHTTHHT
$$

have exactly the same probability for a fair coin:

$$
P(N)=2^{-N}
$$

- So why does one feel shocking and the other boring?
- How would you describe each sequence to a friend?
- Frame the problem in terms of micro and macro states.

**A measure of information (whatever it may be) is closely related to the element of... surprise!**

- An expected event has very high probability and so conveys little information.
- An unexpected event has very low probability and so conveys much information.

> If we quantify surprise we will quantify information

### Additivity of information

**Knowledge leads to gaining information.** Which is more surprising (contains more information)?

- $E_1$: the card is a heart, $P(E_1) = \frac{1}{4}$
- $E_2$: the card is a Queen, $P(E_2)  =  \frac{4}{52} = \frac{1}{13}$
- $E_1$ and $E_2$: the card is the Queen of hearts, $P(E_1 \text{ and } E_2) = \frac{1}{52}$

**Knowledge of events should add up our information, with $I(E) \geq 0$:**

1. We learn the card is a heart, $I(E_1)$
2. We learn the card is a Queen, $I(E_2)$
3. $I(E_1 \text{ and } E_2) = I(E_1) + I(E_2)$

**A logarithm of probability is a good candidate function for information!**

$$\log_2 \big[P(E_1) P(E_2)\big] = \log_2 P(E_1) + \log_2 P(E_2)$$

- What about the sign? Probabilities are below one, so the minus sign makes information positive:

:::{important} **Surprise (self-information)**

$$I_i = -\log_2 p_i$$

- This quantifies the **surprise or self-information** associated with one specific event or microstate with probability $p_i$

:::

### Why bits (base two)

- Consider a symmetric 1D random walk with equal jump probabilities. We can view a **random walk as a string of Yes/No questions**.
- Imagine driving to a location: how many left/right turn instructions do you need to reach the destination?
- You gain one bit of information when you are told a Yes/No answer

$$I(X=0) = I(X=1) = -\log_2 \frac{1}{2} = 1$$

- To decode an $N$-step random walk trajectory we need $N$ bits.

$$(x_0,x_1,...x_N) = 10111101001010100100$$

## Shannon entropy

- If we want to understand the overall uncertainty in the system, we need to consider all possible outcomes weighted by their probability of occurrence.
- Rather than looking at the surprise of a single event, **we consider the average surprise one would experience over many trials drawn from $p$.**
- Taking the expectation of surprise over the entire distribution, $\langle -\log p \rangle$, we arrive at Shannon's expression for entropy.

:::{important} **Shannon Entropy**

$$S = -\sum_i p_i \log_2 p_i$$

- $S$: entropy (information) measured in bits
- $p_i$: probability of microstate $i$, e.g. coin flip or die roll outcomes

:::

- One often uses $H$ to denote Shannon entropy ($\log_2$) and the letter $S$ with $\log_e$ for entropy in units of the Boltzmann constant $k_B$.
- For now let's just roll with $k_B=1$: we won't be doing any thermodynamics in here.
- John von Neumann's advice to Claude Shannon: "You should call it entropy, for two reasons. In the first place your uncertainty function has been used in statistical mechanics under that name. In the second place, and more importantly, no one knows what entropy really is, so in a debate you will always have the advantage."

```{code-cell} python
:tags: [hide-input]
# fig: ent_binary
import numpy as np
import matplotlib.pyplot as plt

def binary_entropy(p):
    """Binary Shannon entropy in bits, for 0 < p < 1."""
    return -p * np.log2(p) - (1 - p) * np.log2(1 - p)

p_vals = np.linspace(0.001, 0.999, 1000)   # avoid the endpoints, where log(0) appears

fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))

# Left: binary Shannon entropy
ax[0].plot(p_vals, binary_entropy(p_vals), lw=3, color='midnightblue',
           label=r"$H(p)=-p\log_2 p-(1-p)\log_2(1-p)$")
ax[0].set_xlabel(r"Probability $p$", fontsize=13)
ax[0].set_ylabel("Entropy (bits)", fontsize=13)
ax[0].set_title("Binary Shannon Entropy", fontsize=14)
ax[0].set_ylim(0, 1.25)
ax[0].legend(fontsize=11, loc='upper center', frameon=False)
ax[0].grid(True, alpha=0.4)

# Right: three two-outcome distributions and their entropy
distributions = {
    "Uniform (0.5, 0.5)": [0.5, 0.5],
    "Skewed (0.8, 0.2)": [0.8, 0.2],
    "Extreme (0.99, 0.01)": [0.99, 0.01],
}
colors = ["skyblue", "salmon", "lightgreen"]
width = 0.25
x_ticks = np.arange(2)

for i, (label, probs) in enumerate(distributions.items()):
    entropy_val = -np.sum(np.array(probs) * np.log2(probs))
    ax[1].bar(x_ticks + i * width - width, probs, width=width, color=colors[i],
              label=f"{label}: {entropy_val:.2f} bits")

ax[1].set_xticks(x_ticks)
ax[1].set_xticklabels(["Outcome 1", "Outcome 2"], fontsize=12)
ax[1].set_ylabel("Probability", fontsize=13)
ax[1].set_title("Example Distributions", fontsize=14)
ax[1].set_ylim(0, 1.3)
ax[1].legend(fontsize=11, frameon=False)
ax[1].grid(True, axis='y', alpha=0.4)

plt.tight_layout()
plt.show()
```

- From the Shannon formula $S=-\sum_i p_i\log p_i$ we see clearly that entropy is a statistical quantity characterized by the probability distribution over all possibilities.
- The more uncertain (unpredictable) the outcome, the higher the entropy of the probability distribution that generates it.

```{code-cell} python
:tags: [hide-input]
from scipy import stats

fig, axes = plt.subplots(2, 2, figsize=(9, 6))
x = np.linspace(-5, 5, 1000)

distributions = {
    "Flat (Uniform)": stats.uniform(loc=-2.5, scale=5),
    "Gaussian (Normal)": stats.norm(loc=0, scale=1),
    "Narrow Gaussian": stats.norm(loc=0, scale=0.5),
    "Exponential": stats.expon(scale=1),
}

for ax, (name, dist) in zip(axes.flatten(), distributions.items()):
    pdf = dist.pdf(x)
    ax.plot(x, pdf, color='black')
    ax.fill_between(x, pdf, alpha=0.2, color='gray')
    ax.set_title(f"{name}: entropy = {dist.entropy():.2f}")
    ax.set_yticks([])

plt.tight_layout()
plt.show()
```

### Quick exercises

::::{admonition} **Exercise: Information per letter $I(m)$ to decode the message**
:class: note, dropdown

- Let $m$ represent the letters in an alphabet. For example:

  - **Korean:** 24 letters
  - **English:** 26 letters
  - **Russian:** 33 letters

- The information content associated with these alphabets satisfies:

  $$
  I(\text{Russian}) > I(\text{English}) > I(\text{Korean})
  $$

- The information of a sequence of letters is additive, regardless of the order in which they are transmitted:

  $$
  I(m_1, m_2) = I(m_1) + I(m_2)
  $$

- **Question:** If the symbols of the English alphabet (+ blank) appear equally probably, what is the information carried by a single symbol? This must be $\log_2(26 + 1) = 4.755$ bits, but for actual English sentences, it is known to be about **$1.3$ bits. Why?**

:::{dropdown} **Solution**

- Not every letter has equal probability or frequency of appearing in a sentence!

:::

::::

::::{admonition} **Exercise: entropy of die rolls**
:class: note, dropdown

- How much knowledge do we need to find out the outcome of a fair die?
- We are told the die shows a digit higher than 2 (3, 4, 5 or 6). How much knowledge does this information carry?

:::{dropdown} **Solution**

- $H(E_1) = \log_2 6$
- $H(E_1) - H(E_2) = \log_2 6 - \log_2 4$

:::

::::

::::{admonition} **Exercise: Two cats**
:class: note, dropdown

There are two kittens. We are told that at least one of them is a male. What is the information we get from this message?

:::{dropdown} **Solution**

$$E_1 = \{mm,mf,fm, ff \} $$

$$E_2 = \{mm,mf,fm\}$$

$$H(E_1) -H(E_2) = \log_2 4 -\log_2 3 = 0.41$$

:::

::::

::::{admonition} **Exercise: Monty Hall problem**
:class: note, dropdown

There are five boxes, of which one contains a prize. A game participant is asked to choose one box. After they choose one of the five boxes, the "coordinator" of the game identifies as empty three of the four unchosen boxes. What is the information of this message?

:::{dropdown} **Solution**

- $H(E_1) = \log_2 5 = 2.322$
- $H(E_2) = -\frac{1}{5} \log_2 \frac{1}{5} - \frac{4}{5} \log_2 \frac{4}{5} = 0.722$
- $H(E_1)-H(E_2) = 1.6$

:::

::::

::::{admonition} **Exercise: Why are there non-integer numbers of YES/NO questions?**
:class: note, dropdown

Explain the origin of the non-integer information. Why does it take less than one bit to encode information?

:::{dropdown} **Solution**

- We have encountered a fraction of a bit of information several times now. What does it imply in terms of the number of YES/NO questions? In some cases a single YES/NO question can rule out more than one elementary event.
- In other words, we can ask clever questions that get us to the answer faster than doing YES/NO on every single possibility.
- 999 blue balls and 1 red ball: how many questions do we need to ask to determine the colors of all balls? $S = 9.97$ bits, or 0.01 bit per ball. Divide the container into 500 and 500 and ask where the red ball is: one question rules out 500 balls at once.

:::

::::

## Entropy, microstates and macrostates

- When all $\Omega$ microstates of the system have equal probability $p_i=\frac{1}{\Omega}$, the entropy of the system is:

$$
S= -\sum_i \frac{1}{\Omega} \log \frac{1}{\Omega} = -\Omega \cdot  \frac{1}{\Omega} \log \frac{1}{\Omega} = \log\Omega
$$

- We arrive at the expression for entropy first obtained by Boltzmann, where thermal energy units (Boltzmann's constant) are used.

:::{important} **Entropy expression for equally probable microstates**

$$S(\Omega) = k_B \log \Omega$$

- $\Omega$: **number of microstates available to the system**
- $k_B$: Boltzmann's constant

:::

- The **entropy of a macrostate $A$** which has $\Omega(A)$ microstates can be written in terms of the macrostate probability

$$P(A) = \frac{\Omega(A)}{\Omega}$$

$$S(A) = \log \Omega(A) = \log P(A) + const$$

- The entropy of a macrostate **quantifies how probable that macrostate is!** This is yet another manifestation of the Large Deviation Theorem we encountered before

$$P(A) \sim e^{S(A)}$$

:::{admonition} **Flashback to Random Walk, Binomial, and Large Deviation Theorem**
:class: tip, dropdown

- [Where have we seen the entropy expression before?](https://dpotoyan.github.io/Statmech4ChemBio/randomwalk)

- Probability of a macrostate ($n$ gas particles out of $N$ landing in the right hand side of the container):

$$
  P(n) = \frac{\Omega(n)}{\Omega_{\text{total}}} =  \frac{N!}{n! (N-n)!} \cdot \frac{1}{2^N}
$$

- where $\Omega_{\text{total}} = 2^N$ is the **total number of microstates**.
- When we took the log of this we called it entropy, but why?

$$
S(n) = \log \frac{N!}{n! (N-n)!} = N \left[ - f \log f - (1-f) \log (1-f) \right] = N s(f)
$$

- Here, $f = n/N$ represents the **fraction (empirical probability)** of steps to the right in a random walk.
- $s(f) = S/N$ is the **entropy per particle (or per step)**, while $S$ is the **total entropy**.

**Connection to the Large Deviation Theorem.** When we express probability in terms of entropy, we recover the **Large Deviation Theorem**, which states that **fluctuations from the most likely macrostates are exponentially suppressed**:

$$
P(f) \sim e^{N s(f)}
$$

This result highlights how entropy naturally governs the likelihood of macrostates in statistical mechanics.

:::

A gas of $N = 400$ non-interacting particles starts in the left part of a box. The macrostate is the number $n_L$ of particles in the left half: the gas spreads, and from then on $n_L$ stays near $N/2$, the macrostate with by far the most microstates.

```{code-cell} python
:tags: [hide-input]
# fig: ent_gas
# 2D gas in a box: free flight with elastic walls; macrostate n_L = number of particles in the left half
from scipy.stats import binom

rng = np.random.default_rng(0)
N, dt, speed, n_steps = 400, 0.01, 0.55, 20_000

x = rng.random(N) * 0.45            # start on the left to show the mixing
y = rng.random(N)
theta = rng.random(N) * 2 * np.pi
vx, vy = speed * np.cos(theta), speed * np.sin(theta)

snap_at = [0, 60, n_steps - 1]
snaps, nL = {}, np.empty(n_steps, dtype=int)
for step in range(n_steps):
    if step in snap_at:
        snaps[step] = (x.copy(), y.copy())
    nL[step] = np.sum(x < 0.5)
    x, y = x + vx * dt, y + vy * dt
    vx[(x < 0) | (x > 1)] *= -1; x = np.clip(x, 0, 1)      # reflect at the walls
    vy[(y < 0) | (y > 1)] *= -1; y = np.clip(y, 0, 1)

fig = plt.figure(figsize=(11, 6))
gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 1], hspace=0.38, wspace=0.3)
for k, step in enumerate(snap_at):
    ax = fig.add_subplot(gs[0, k])
    ax.scatter(*snaps[step], s=6, color='steelblue')
    ax.axvline(0.5, color='k', lw=1.5)
    ax.set(xlim=(0, 1), ylim=(0, 1), aspect='equal', xticks=[], yticks=[],
           title=f"step {step:,}:  $n_L$ = {nL[step]}")

ax_t = fig.add_subplot(gs[1, :2])
ax_t.plot(nL[:3000], lw=0.8, color='steelblue')
ax_t.axhline(N / 2, color='k', lw=0.8, ls='--')
ax_t.set(xlabel='step', ylabel='$n_L$', title='The macrostate relaxes to $N/2$, then fluctuates')

ax_h = fig.add_subplot(gs[1, 2])
eq = nL[2000:]                                              # after the gas has spread
n_vals = np.arange(150, 251)
ax_h.hist(eq, bins=np.arange(149.5, 251.5, 2), density=True, color='steelblue', alpha=0.6, label='simulation')
ax_h.plot(n_vals, binom.pmf(n_vals, N, 0.5), color='crimson', lw=1.8, label=r'$\Omega(n_L)/2^N$')
ax_h.set(xlabel='$n_L$', ylabel='$P(n_L)$', title='Macrostate occupancy', ylim=(0, 0.06))
ax_h.legend(frameon=False, fontsize=9, loc='upper right')
plt.show()
```

## What entropy means

### Entropy as information

Entropy measures the **information required to specify the exact microstate** of a system. Equivalently, it is the **number of binary (yes/no) questions** needed to uniquely identify that microstate.

Examples include specifying:

- the full trajectory of an $N$-step random walk,
- the detailed molecular configuration of a gas.

### Entropy as uncertainty

Entropy quantifies **uncertainty over microstates**.

- **Broad, uniform distributions** over microstates correspond to **high entropy**.
- **Narrow, concentrated distributions** correspond to **low entropy**.

When all microstates are equally likely, $S = k_B \ln \Omega$, where $\Omega$ is the number of accessible microstates. Systems naturally evolve toward macrostates with higher entropy because these correspond to **overwhelmingly more microstates** and are therefore statistically favored.

### Physical meaning

High entropy means that many microstates are consistent with the same macrostate, making the exact microstate hard to identify.

- **Lowering entropy requires physical work**, such as compressing a gas to reduce the number of accessible configurations.
- **In isolated systems, entropy tends to increase**, reflecting the statistical bias toward more probable macrostates.

This statistical tendency is the content of the **Second Law of Thermodynamics**.

### Is information physical?

:::{figure} ./figs/max-dem.png
:width: 35%
:align: center

Maxwell's demon controlling the door that allows the passage of single molecules from one side to the other. The initial hot gas gets hotter at the end of the process while the cold gas gets colder.
:::

- **Maxwell's Demon** is a thought experiment that challenges the second law of thermodynamics by envisioning a tiny being capable of sorting molecules based on their speeds.
- By selectively allowing faster or slower molecules to pass through a gate, the demon appears to reduce entropy without expending energy.
- However, the act of gathering and processing information incurs a thermodynamic cost, ensuring that the overall entropy balance is maintained.
- This paradox underscores that information is a physical quantity with measurable effects on energy and entropy.

## Maximum Entropy (MaxEnt) principle

- Probability represents our incomplete information. Given partial knowledge about some variables, how should we construct a probability distribution that is unbiased beyond what we know?
- The **Maximum Entropy (MaxEnt) Principle** provides the best approach: we choose probabilities to **maximize Shannon entropy** while satisfying the given constraints.

$$
S = - \sum_k p_k \log p_k.
$$

- We seek to maximize $S(p)$ subject to the constraints:

$$
\sum_k p_k = 1, \quad \sum_k p_k \, x_k = \langle x \rangle, \quad \sum_k p_k \, y_k = \langle y \rangle, \quad \text{etc.}
$$

- To enforce these constraints, we introduce **Lagrange multipliers** $\lambda_0, \lambda_1, \lambda_2, \dots$, leading to the **Lagrangian** (also called the objective function):

$$
J[p] = - \sum_k p_k \log p_k - \lambda_0 \left( \sum_k p_k - 1 \right) - \lambda_1 \left( \sum_k p_k \, x_k - \langle x \rangle \right) - \lambda_2 \left( \sum_k p_k \, y_k - \langle y \rangle \right) - \dots
$$

- To maximize $J[p]$, we take its derivative with respect to $p_k$:

$$
\frac{\delta J}{\delta p_k} = - (1 + \log p_k) - \lambda_0 - \lambda_1 x_k - \lambda_2 y_k - \dots = 0.
$$

$$
\log p_k = - 1 - \lambda_0 - \lambda_1 x_k - \lambda_2 y_k - \dots
$$

$$
p_k = e^{-1 - \lambda_0} e^{- \lambda_1 x_k} e^{- \lambda_2 y_k} \dots
$$

- Since $e^{-1 - \lambda_0}$ is simply a constant normalization factor, we define $Z = e^{1+\lambda_0}$ and arrive at the final expression for the probability distribution.

:::{important} **MaxEnt: maximize entropy subject to constraints**

- **Step 1:** construct the entropy functional $J[p]$ with a Lagrange multiplier for each constraint on the variables $x$, $y$, ...

- **Step 2:** maximize $J[p]$ by setting $\delta J[p] = 0$:

$$
p_k = \frac{1}{Z} e^{- \lambda_1 x_k- \lambda_2 y_k - \dots}, \qquad Z = \sum_k e^{- \lambda_1 x_k- \lambda_2 y_k- \dots}
$$

- **Step 3:** solve for the $\lambda_i$ using the constraints:

$$
\sum_k p_k \, x_k= \langle x \rangle, \quad \sum_k p_k \, y_k= \langle y \rangle, \quad \dots
$$

:::

**Interpretation of MaxEnt**

- The probability distribution takes an **exponential form** in the constrained variables $x_k, y_k, \dots$.
- The normalization constant $Z$ (also called the **partition function**) ensures that the probabilities sum to 1.
- The Lagrange multipliers $\lambda_1, \lambda_2, \dots$ encode the specific constraints imposed on the system.
- This result is fundamental in **statistical mechanics**, where it leads to **Boltzmann distributions**, and in **machine learning**, where it underpins **maximum entropy models**.

### Application of MaxEnt: the biased die

- If we are given a fair die, MaxEnt predicts $p_i=1/6$, as there are no constraints.
- But suppose we are given a biased die which rolls on average $\langle x \rangle = 5.5$. The entropy function to maximize becomes:

$$ J[p_1, p_2, \dots] = - \sum_i p_i \log p_i - \lambda \left( \sum_i p_i - 1 \right) - B \left( \sum_i p_i x_i - 5.5 \right). $$

- Solving the variational equation, we find that the optimal probability distribution follows an exponential form:

$$ p_i = \frac{e^{- B x_i}}{Z}, \qquad Z = \sum_{i=1}^{6} e^{- B x_i}, $$

- where $Z$ is the partition function ensuring normalization.
- To determine $B$, we use the constraint $\langle x \rangle = 5.5$:

$$ \sum_{i=1}^{6} x_i \frac{e^{- B x_i}}{Z} = 5.5. $$

- This equation has no closed-form solution, but one line of root finding solves it numerically:

```{code-cell} python
from scipy.optimize import root

x = np.arange(1, 7)
target_mean = 5.5

def maxent_prob(B):
    """MaxEnt die: p_i = exp(-B x_i) / Z."""
    w = np.exp(-B * x)
    return w / w.sum()

def constraint(B):
    """Zero when the die has the target average."""
    return [maxent_prob(B[0]) @ x - target_mean]

B_opt = root(constraint, [0.0]).x[0]      # solve for the Lagrange multiplier
p_opt = maxent_prob(B_opt)

print(f"B = {B_opt:.4f}")
for i, p in zip(x, p_opt):
    print(f"P({i}) = {p:.4f}")
```

```{code-cell} python
:tags: [hide-input]
fig, ax = plt.subplots(figsize=(6, 3.8))
ax.bar(x, p_opt, edgecolor='black', color='steelblue')
ax.axhline(1 / 6, color='gray', ls='--', lw=1, label='fair die, 1/6')
ax.set(title=rf"MaxEnt die with $\langle x \rangle$ = {target_mean}  ($B$ = {B_opt:.2f})",
       xlabel="Die outcome", ylabel="Probability", xticks=x)
ax.grid(axis='y', linestyle='--', alpha=0.6)
ax.legend(frameon=False)
plt.show()
```

- The distribution has the form of the Boltzmann factor in statistical mechanics, with the outcome playing the role of the energy and $B$ the role of $1/k_BT$.
- Here the required average is above the fair value of 3.5, so $B$ is negative and higher outcomes are exponentially *more* probable. For an average below 3.5, $B$ is positive and higher outcomes are exponentially suppressed, just like high energies.

Slide the average and watch the die tilt. The entropy is largest for the fair die and drops to zero as the average is pushed toward 1 or 6, where only one face is left.

```{anywidget} ../widgets/maxent_die.mjs
{"mean": 5.5}
```

:::{tip} **Physical constraints on energy**

- If the system is in thermal contact with a heat bath at temperature $T$, energy is allowed to fluctuate. The mean energy $\langle E \rangle = U$, however, should be constant, hence we use it as a constraint:

$$ J = -\sum_k p_k \log p_k - \lambda \left( \sum_k p_k - 1 \right) - \beta \left( \sum_k p_k E_k - U \right). $$

- Solving, we obtain the Boltzmann distribution:

$$ p_k = \frac{e^{-\beta E_k}}{Z} $$

:::

## Relative entropy

- In the MaxEnt derivation, we implicitly maximized entropy **relative to an underlying assumption of equal-probability microstates**. We now make this idea precise.
- Consider a 1D Brownian particle starting at $x_0=0$ and diffusing freely. Its probability distribution at time $t$ is Gaussian:

$$
p(x,t)=\frac{1}{\sqrt{4\pi Dt}}e^{-x^2/(4Dt)}.
$$

- The Shannon entropy of this distribution is

$$
S(t)=-\int p(x,t)\log p(x,t)\,dx = \frac{1}{2}\log(4\pi eDt),
$$

- suggesting that entropy grows as the particle spreads in space.

### Grid dependence of Shannon entropy

- For continuous variables, Shannon entropy is **not absolute**: it depends on the choice of spatial resolution $\Delta x$. Refining the grid causes $S$ to diverge, making it unsuitable for comparing entropy across different distributions or times.
- To obtain a **well-defined, resolution-independent measure**, we instead use **relative entropy**.

:::{important} **Relative Entropy (Kullback–Leibler Divergence)**

$$
D_{\mathrm{KL}}(P\|Q)=\sum_x P(x)\log\frac{P(x)}{Q(x)},\qquad
D_{\mathrm{KL}}(P\|Q)=\int P(x)\log\frac{P(x)}{Q(x)}\,dx.
$$

- $Q$: reference / model / prior distribution
- $P$: distribution describing the system

:::

- Relative entropy quantifies the **information cost of using $Q$ when the system is actually distributed as $P$**. It is non-negative and vanishes if and only if $P=Q$.

:::{note} **Connection to Random Walks and Large Deviations**
:class: dropdown

In the random-walk problem, we encountered the large-deviation form

$$
P_N(f)\sim e^{-NI(f)}.
$$

The rate function is precisely a relative entropy:

$$
I(f)=f_+\log\frac{f_+}{p_+}+f_-\log\frac{f_-}{p_-}
= D(f\|p).
$$

Thus, relative entropy **quantifies how unlikely it is to observe deviations from typical behavior**.

:::

:::{dropdown} **Quantifying entropy of regions A and B**

- Let $X$ be a random variable with distribution $p(x)$. Partition its domain into two disjoint regions $A$ and $B$.

**Probabilities (weights)**

$$
P_A = \int_A p(x)\,dx, \qquad P_B = 1 - P_A
$$

**Conditional (within-region) entropies** would then be:

$$
H_A \equiv H(X \mid X \in A)
= -\int_A \frac{p(x)}{P_A}\log\!\left(\frac{p(x)}{P_A}\right) dx
$$

$$
H_B \equiv H(X \mid X \in B)
= -\int_B \frac{p(x)}{P_B}\log\!\left(\frac{p(x)}{P_B}\right) dx
$$

- These quantify the **intrinsic spread / heterogeneity within each region**, independent of how often the region is occupied.

**Macro (between-region) entropy.** Define a coarse-grained variable $M \in \{A,B\}$.

$$
H(M) = -P_A \log P_A - P_B \log P_B
$$

This quantifies the **uncertainty about which region the system is in**.

**Exact entropy decomposition**

$$
\boxed{
H(X) = H(M) + P_A H_A + P_B H_B
}
$$

> **Total entropy = between-region uncertainty + weighted within-region uncertainty.**

- $H(M)$: uncertainty **between** regions A and B
- $H_A, H_B$: uncertainty **within** regions (conditional entropies)
- $P_A, P_B$: weights that tell how much each region contributes

:::

### Asymmetry of KL divergence and irreversibility

- Consider two normal distributions,

$$
P(x)=\mathcal{N}(\mu_1,\sigma_1^2), \qquad
Q(x)=\mathcal{N}(\mu_2,\sigma_2^2).
$$

- The KL divergence can be computed analytically:

$$
D_{\mathrm{KL}}(P\|Q)
= \ln\frac{\sigma_2}{\sigma_1}
+ \frac{\sigma_1^2+(\mu_1-\mu_2)^2}{2\sigma_2^2}
- \frac{1}{2}.
$$

- This expression is **not symmetric** under $P\leftrightarrow Q$, highlighting that KL divergence defines a *directed* notion of distance between distributions.
- For diffusion, the probability distribution at time $t$ is Gaussian with variance $\sigma^2(t)=2Dt$. Comparing distributions at two times $t_1$ and $t_2$ yields:

$$
D(p_{t_1}\|p_{t_2})
= \frac{1}{2}\left(\frac{t_1}{t_2}-1+\ln\frac{t_2}{t_1}\right).
$$

- This quantity is strictly positive unless $t_1=t_2$.

**Physical interpretation of relative entropy.** KL divergence measures the **statistical distinguishability** between probability distributions. For diffusion, the forward process (spreading in time) is statistically distinguishable from the hypothetical time-reversed process (spontaneous contraction).

$$
D_{\mathrm{KL}}(P_{\text{forward}}\|P_{\text{backward}}) > 0
$$

- This asymmetry reflects **irreversibility**: diffusion naturally increases entropy, while its time-reversed counterpart is overwhelmingly improbable.
- This statistical asymmetry underlies the **thermodynamic arrow of time**.

```{code-cell} python
:tags: [hide-input]
# fig: ent_arrow
# Forward diffusion spreads (variance t), the reversed process contracts (variance 2.1 - t)
t_forward = np.linspace(0.1, 2, 100)
t_reverse = t_forward[::-1]

x = np.linspace(-8, 8, 801)
sigma_forward = np.sqrt(t_forward[:, None])
sigma_reverse = np.sqrt(t_reverse[:, None])

P_forward = np.exp(-x**2 / (2 * sigma_forward**2)) / (np.sqrt(2 * np.pi) * sigma_forward)
P_reverse = np.exp(-x**2 / (2 * sigma_reverse**2)) / (np.sqrt(2 * np.pi) * sigma_reverse)

# D_KL(P_forward || P_reverse) at each time, by numerical integration, and from the formula above
D_KL = np.trapezoid(P_forward * np.log(P_forward / P_reverse), x, axis=1)
D_exact = 0.5 * (t_forward / t_reverse - 1 + np.log(t_reverse / t_forward))

fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))

view = np.abs(x) <= 3
extent = [t_forward.min(), t_forward.max(), -3, 3]
ax[0].imshow(P_forward[:, view].T, extent=extent, aspect='auto', origin='lower', cmap='Blues', alpha=0.7)
ax[0].imshow(P_reverse[:, view].T, extent=extent, aspect='auto', origin='lower', cmap='Reds', alpha=0.5)
ax[0].set_xlabel("Time")
ax[0].set_ylabel("Position")
ax[0].set_title("Forward (blue) vs reverse (red) diffusion")
ax[0].annotate("", xy=(1.8, 2.5), xytext=(0.3, 2.5), arrowprops=dict(arrowstyle="->", lw=1.5))
ax[0].annotate("", xy=(0.3, -2.5), xytext=(1.8, -2.5), arrowprops=dict(arrowstyle="->", lw=1.5))

ax[1].plot(t_forward, D_KL, color='black', lw=2,
           label=r'$D_{KL}(P_{\mathrm{forward}} \| P_{\mathrm{reverse}})$, numerical')
ax[1].plot(t_forward[::6], D_exact[::6], 'o', ms=4, color='crimson', label='formula')
ax[1].set_xlabel("Time")
ax[1].set_ylabel("KL divergence")
ax[1].set_title("Arrow of time and irreversibility")
ax[1].legend(frameon=False)

plt.tight_layout()
plt.show()
```

### Relative entropy in machine learning

- If $Q(x)$ assigns **very low probability** where $P(x)$ is large, the term $\log \frac{P(x)}{Q(x)}$ becomes large, **strongly penalizing underestimation** of the data distribution.
- If $Q(x)$ is **broader than $P(x)$** and assigns probability to unlikely regions, the penalty is mild because $P(x)$ is small there.
- As a result, KL divergence is **asymmetric** and **not a true distance metric**.
- It penalizes **missing probability mass** far more than **wasting probability mass**, which is why it is widely used in machine learning and statistical inference.

The closed form for two Gaussians makes the asymmetry concrete. Take $P = \mathcal{N}(0, 1)$ and a model $Q$ that is either too broad or too narrow:

```{code-cell} python
def kl_gauss(mu1, s1, mu2, s2):
    """D_KL(P || Q) for P = N(mu1, s1^2) and Q = N(mu2, s2^2)."""
    return np.log(s2 / s1) + (s1**2 + (mu1 - mu2)**2) / (2 * s2**2) - 0.5

for name, s2 in [("Q too broad  (sigma = 2.0)", 2.0), ("Q too narrow (sigma = 0.5)", 0.5)]:
    print(f"{name}:  D(P||Q) = {kl_gauss(0, 1, 0, s2):.3f}   D(Q||P) = {kl_gauss(0, s2, 0, 1):.3f}")
```

```{code-cell} python
:tags: [hide-input]
# fig: ent_kl_asym
from scipy.stats import norm

xg = np.linspace(-5, 5, 1000)
P = norm.pdf(xg, 0, 1)

fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
for ax, (title, s2) in zip(axes, [("Model $Q$ too broad", 2.0), ("Model $Q$ too narrow", 0.5)]):
    Q = norm.pdf(xg, 0, s2)
    ax.plot(xg, P, lw=2, color='steelblue', label=r'$P = \mathcal{N}(0, 1)$')
    ax.plot(xg, Q, lw=2, ls='--', color='crimson', label=rf'$Q = \mathcal{{N}}(0, {s2}^2)$')
    ax.fill_between(xg, P, Q, color='gray', alpha=0.25)
    ax.set_title(f"{title}\n$D(P\\|Q)$ = {kl_gauss(0, 1, 0, s2):.2f},   $D(Q\\|P)$ = {kl_gauss(0, s2, 0, 1):.2f}",
                 fontsize=12)
    ax.set_xlabel('$x$')
    ax.legend(frameon=False, loc='upper left', fontsize=9)
axes[0].set_ylabel('Probability density')
plt.tight_layout()
plt.show()
```

- A $Q$ that is too broad costs little in $D(P\|Q)$; a $Q$ that is too narrow misses the tails of $P$ and costs much more. Swapping the arguments swaps which mistake is expensive.

:::{note} **Protein Sequences, Evolution, and Entropy**
:class: dropdown

**1. Sequence conservation as low entropy**

Protein sequences evolve under functional and structural constraints. At each sequence position $i$, amino-acid usage is described by a probability distribution $p_i(a)$.

The **site entropy**

$$
S_i = -\sum_a p_i(a)\log p_i(a)
$$

measures variability at that position.

- **Low entropy** → strong evolutionary conservation (few amino acids tolerated)
- **High entropy** → weak constraint (many amino acids allowed)

Conserved sites often correspond to **active sites, binding interfaces, or structural cores**.

**2. Coevolution as shared constraint**

Some positions are not conserved individually but are **correlated across evolution**.

For two positions $i,j$, define a joint distribution $p_{ij}(a,b)$. Their **mutual information**

$$
I(i,j) = \sum_{a,b} p_{ij}(a,b)\log\frac{p_{ij}(a,b)}{p_i(a)p_j(b)}
$$

quantifies coevolution.

- High $I(i,j)$: mutations at $i$ depend on mutations at $j$
- Indicates **structural contacts, compensatory mutations, or allosteric coupling**

Coevolution reflects **constraints on combinations**, not individual residues.

**3. Entropy reduction by function**

Evolution does not minimize entropy everywhere — it **redistributes it**.

- Functional requirements reduce entropy at critical sites
- Flexibility and robustness allow entropy elsewhere
- Coevolution preserves function while permitting sequence diversity

Thus, proteins balance:

$$
\text{global sequence diversity} \quad \text{vs} \quad \text{local constraints}
$$

**4. Big picture**

- **Entropy** quantifies how many sequences are compatible with function
- **Conservation** identifies where entropy is suppressed
- **Coevolution** reveals how entropy is shared across positions

> **Evolution sculpts protein sequences by concentrating entropy away from functionally critical degrees of freedom.**

:::

## Takeaways

- **Information is surprise:** an event of probability $p$ carries $-\log_2 p$ bits, and Shannon entropy $S = -\sum_i p_i \log p_i$ is the average surprise, the number of yes/no questions needed to pin down the microstate.
- **Equal microstates give Boltzmann's formula:** $S = k_B \log \Omega$, and the entropy of a macrostate measures its probability, $P(A) \sim e^{S(A)}$.
- **MaxEnt is the least biased inference:** maximizing entropy under constraints always gives an exponential family $p_k = e^{-\lambda x_k}/Z$; constraining the mean energy gives the Boltzmann distribution.
- **Relative entropy compares distributions:** $D_{\mathrm{KL}}(P\|Q) \geq 0$ is resolution independent, asymmetric, and it is the rate function of large deviations.
- **Irreversibility is statistical:** forward diffusion is distinguishable from its time reverse, which is the arrow of time.

## Problems

### Problem-1: Compute Entropy for gas partitioning

- A container is divided into two equal halves. It contains **100 non-interacting gas particles** that can freely move between the two sides. A macrostate is defined by the fraction of particles in the right half $f$.

1. **Write down an expression for entropy $S(f)$**
    - Consult the section on the [Random Walk and Combinatorics formula](https://dpotoyan.github.io/Statmech4ChemBio/randomwalk)

2. **Evaluate $S(f)$ for:**
   - $f_L = 0.1$ (10% left, 90% right)
   - $f_L = 0.25$ (25% left, 75% right)
   - $f_L = 0.5$ (50% left, 50% right)

3. **Relate entropy to probability using Large Deviation Theory** and answer the following questions:

   - Which macrostate is most probable?
   - How does entropy influence probability?
   - Why are extreme fluctuations (e.g., $f = 0.1$) unlikely?

### Problem-2: Gaussians in 2D

- Below we generate three 2D Gaussians $P(x,y)$ with varying degree of correlation between $x$ and $y$. Run the code to visualize.

```python
import numpy as np
import matplotlib.pyplot as plt

# Define mean values
mu_x, mu_y = 0, 0  # Mean of x and y

# Define standard deviations
sigma_x, sigma_y = 1, 1  # Standard deviation of x and y

# Define different correlation coefficients
correlations = [0.0, 0.5, 0.9]  # Varying degrees of correlation

# Generate and plot 2D Gaussian samples for different correlations
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

for i, rho in enumerate(correlations):
    # Construct covariance matrix
    covariance_matrix = np.array([[sigma_x**2, rho * sigma_x * sigma_y],
                                   [rho * sigma_x * sigma_y, sigma_y**2]])

    # Generate samples from the 2D Gaussian distribution
    samples = np.random.multivariate_normal([mu_x, mu_y], covariance_matrix, size=1000)

    # Plot scatter of samples
    axes[i].scatter(samples[:, 0], samples[:, 1], alpha=0.5)
    axes[i].set_title(f"2D Gaussian with Correlation ρ = {rho}")
    axes[i].set_xlabel("X")
    axes[i].set_ylabel("Y")

plt.tight_layout()
plt.show()
```

- Compute entropy using probability distributions $P(x,y)$, $P(x|y=0)$, $P(x)$ and $P(y)$
- Compute relative entropy $D_{KL}(P(x,y)\| p(x) p(y))$, which is known as **Mutual Information**. How can you interpret this quantity?
- You will need these functions. Also check out [`scipy.stats.entropy`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.entropy.html)

| Task | `numpy` Function |
|------|-----------------|
| Compute histogram for $P(x, y)$ | `numpy.histogram2d` |
| Compute histogram for $P(x)$, $P(y)$ | `numpy.histogram` |
| Normalize histograms to get probabilities | `numpy.sum()` |
| Compute entropy manually | `numpy.log()`, `numpy.sum()` |

### Problem-3: Gambling with ten sided die

- Take a ten sided die described by random variable $X =1,2,\dots,10$
- Experiment shows that after many throws the average number the die shows is $E[x]=5$ with variance $V[X] = 1.5$.
- Determine the probabilities of the ten die sides $p(x)$. You can use the code for the six sided die on this page. But remember there are now two constraints, one on the mean and one on the variance!

### Problem-4: Biased Random walker in 2D

A **random walker** moves on a **2D grid**, taking steps in one of four possible directions. Each step occurs with **unknown probabilities**:

$$
p_{\rightarrow}, p_{\leftarrow}, p_{\uparrow}, p_{\downarrow}$$

which satisfy the **normalization condition**:

$$
p_{\rightarrow} + p_{\leftarrow} + p_{\uparrow} + p_{\downarrow} = 1.
$$

Experimental measurements indicate the **expected displacement per step**:

$$
\mathbb{E}[x] = p_{\rightarrow} - p_{\leftarrow} = \mu_x = 0.2, \quad
\mathbb{E}[y] = p_{\uparrow} - p_{\downarrow} = \mu_y = 0.1.
$$

Using the **Maximum Entropy (MaxEnt) principle**, determine the probabilities $p^*$ by **numerically solving an optimization problem**.

- You will need `scipy.optimize.minimize(entropy, initial_guess, bounds=bounds, constraints=constraints, method='SLSQP')` to do the minimization. Check [the documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.minimize.html) to see how it works.

### Problem-5: Arrow of time in 2D diffusion

1. **Simulate 2D diffusion using a Gaussian distribution**
   - Model diffusion in **two dimensions** with a probability distribution:

     $$
     P(x, y, t) = \frac{1}{4\pi D t} \exp\left(-\frac{x^2 + y^2}{4 D t}\right)
     $$

   - Generate samples at different time steps $t$ using **`numpy.random.normal`** with time-dependent variance.

2. **Compute the relative entropy as a function of time $S_{\text{rel}}(t)$**
   - Use **relative entropy** (Kullback-Leibler divergence) to compare the probability distributions at time $t$ with a reference time $t_0 = 0.1$:

     $$
     D_{\text{KL}}(P(x, y, t) \| P(x, y, t_0))
     $$

3. **Compare forward and reverse evolution of diffusion**
   - Compute the relative entropy between **forward** ($t \to t + \Delta t$) and **reverse** ($t \to t - \Delta t$) diffusion distributions.
   - Quantify how diffusion leads to **irreversible evolution** by evaluating:

     $$
     D_{\text{KL}}(P_{\text{forward}} \| P_{\text{reverse}})
     $$

4. **Interpret the results**
   - How does **relative entropy change with time**?
   - Why is the forward process distinguishable from the reverse process?
   - What does this tell us about the **arrow of time**?
