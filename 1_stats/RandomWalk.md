---
kernelspec:
  name: python3
  display_name: Python 3
---

# Random Walk and Limit Theorems

[Slides for this lecture](https://dpotoyan.github.io/Statmech4ChemBio/slides/1_stats/RandomWalk.html)

:::{admonition} **What you will learn**

- **The 1D random walk** as a unifying example that connects probability, statistics, and thermodynamics.
- **Microstates and macrostates**: the exact binomial description of step counts, and how macroscopic behavior emerges from microscopic randomness.
- **Law of Large Numbers** explains typical behavior, the **Central Limit Theorem** gives Gaussian fluctuations around the mean, and **Large Deviation Theory** describes exponentially rare events far from the typical value.
- **Entropy and energy** of a macrostate: how combinatorics and probability naturally lead to thermodynamic structure.

:::

## Random walk in 1D

Consider a system with a **binary outcome**, where each trial results in either a “+” or “−” outcome with fixed probabilities

$$
p_{+} + p_{-} = 1
$$

A classic example is a **one-dimensional random walk** of $N$ steps, where a particle moves right $(+1)$ or left $(-1)$ at each step.

Other equivalent examples include:
- tossing $N$ coins (heads or tails),
- counting $N$ non-interacting molecules on the left vs right side of a container.

### Microstates

Each experiment generates a specific **sequence of outcomes**, for example

$$
+1, -1, -1, +1, -1
$$

or equivalently for coin tosses

$$
HTHTT
$$

Each sequence represents a **single microstate**. Since each step has two possible outcomes, the total number of microstates is

$$
\Omega = 2^N
$$

- For an **unbiased random walk** $(p_{+} = p_{-} = 1/2)$, all microstates are equally probable, with probability $1/2^N$.
- For a **biased random walk** $(p_{+} \neq p_{-})$, microstate probabilities depend on the number of $+$ and $-$ steps.

:::{important} **Probability of a microstate (sequence)**

$$
P(\text{sequence}) = p_{+}^{N_{+}} \, p_{-}^{N_{-}}
$$

where $N_{+}$ and $N_{-}$ are the numbers of $+$ and $-$ steps in the sequence.
:::

### Macrostates

Often, we are not interested in the exact order of steps, but only in **how many** steps go to the right or left. These quantities define a **macrostate**:

$$
N_{+} + N_{-} = N
$$

The **net displacement** from the origin is

$$
x = N_{+} - N_{-}
$$

Many different microstates correspond to the same macrostate.

:::{important} **Probability of a macrostate**

**Probability of $N_{+}$ steps to the right**

$$
P(N_{+} \mid N, p_{+})
=
\frac{N!}{N_{+}! \, N_{-}!}
\, p_{+}^{N_{+}} \, p_{-}^{N_{-}}
$$

**Probability of a net displacement $x=N_{+}-N_{-}$**

$$
P(x \mid N, p_{+})
=
\frac{N!}
{\left(\frac{N+x}{2}\right)! \left(\frac{N-x}{2}\right)!}
\, p_{+}^{(N+x)/2} \, p_{-}^{(N-x)/2}
$$

:::

The binomial probability, written in terms of the displacement $x$:

```{code-cell} python
:tags: [hide-input]
import numpy as np
import matplotlib.pyplot as plt
from scipy.special import comb

def P_x(N, x, p):
    """Binomial probability of a net displacement x = N_+ - N_- after N steps."""
    if (N + x) % 2 != 0:       # x and N must have the same parity
        return 0.0
    k = (N + x) // 2           # number of '+' steps
    return comb(N, k) * (p**k) * ((1 - p)**(N - k))
```

```{code-cell} python
:tags: [hide-input]
# fig: rw_binomial
p = 0.5                          # probability of '+'
N_values = [10, 50, 100, 200]

plt.figure(figsize=(7, 4.5))
for N in N_values:
    x_vals = np.arange(-N, N + 1, 2)
    P_vals = [P_x(N, x, p) for x in x_vals]
    plt.plot(x_vals / N, P_vals, marker="o", ms=4, label=f"N = {N}")

plt.xlabel(r"$x/N$")
plt.ylabel(r"$P(x)$")
plt.title(fr"Binomial distribution in $x = N_+ - N_-$  (p = {p})")
plt.legend()
plt.tight_layout()
plt.show()
```

Plotted against $x/N$, the distribution sharpens around its mean as $N$ grows.

### Large-$N$ limits of the binomial

For large $N$, the binomial is well-approximated by a normal distribution, so $x$ is also approximately normal:

$$
x \;\sim\; \mathcal{N}\!\big(N(p_{+}-p_{-}),\,4Np_{+}p_{-}\big).
$$

Equivalently, the standardized displacement converges in distribution to a standard Gaussian:

$$
z
=
\frac{x-N(p_{+}-p_{-})}{2\sqrt{Np_{+}p_{-}}}
\;\xrightarrow[N\to\infty]{}\;
\mathcal{N}(0,1)
$$

:::{important} **Gaussian limit of the random walk**

$$
P(x\mid N,p_{+}) \approx \frac{1}{2\sqrt{2\pi Np_{+}p_{-}}}
\exp\!\left[-\frac{\big(x-N(p_{+}-p_{-})\big)^2}{8Np_{+}p_{-}}\right]
$$

This is a probability **density** in $x$. The allowed values of $x$ are spaced by $\Delta x = 2$, so the probability of one of them is the density times $\Delta x$.
:::

:::{admonition} **Gaussian or large $N$ limit of Binomial Distribution**
:class: tip dropdown

The binomial distribution for large values of $N$ has a sharply peaked distribution around its maximum (most likely) value $\tilde{n}$. This motivates us to seek a continuous approximation by Taylor expanding the probability distribution around its maximum value, $\Delta n = n - \tilde{n}$, and keeping terms up to quadratic order.

$$
P_N(n) = \frac{N!}{n! (N - n)!} p^{n} (1-p)^{N-n}
$$

Thus, from the onset, we aim for a Gaussian distribution. The task is to find the coefficients and justify that the third term in the Taylor expansion is negligible compared to the second.

$$
\log P(n) = \log P(\tilde{n}) + \frac{1}{2} B_2 \Delta n^2 + O(\Delta n^3)
$$

$$
\log P(n) = \log N! - \log n! - \log( N - n)! + n \log p + (N - n) \log(1-p)
$$

We evaluate the derivative of $\log n!$ in the limit of $n \gg 1$ as:

$$
\frac{d}{dn} \log n! = \frac{\log(n+1)! - \log n!}{n+1 - n} \approx \log(n+1) \approx \log(n)
$$

- We could also arrive at the same result by using Stirling's approximation $\log N! \approx N \log N - N$.
- Taking the first derivative of the Taylor expansion for the binomial distribution, we find the peak of the distribution around which we expand:

$$
\frac{d}{dn} \log P(n) \Big|_{n = \tilde{n}} = - \log n + \log(N - n) + \log(p) - \log(1-p) = 0
$$

$$
\log \left( \frac{N - n}{n} \cdot \frac{p}{1 - p} \right) = 0 \quad \Rightarrow \quad \tilde{n} = N p
$$

- We recall that $\tilde{n} = N p$ is also the mean of the binomial distribution!
- Having found the peak of the distribution and knowing the first derivative, we now proceed to compute the second derivative:

$$
B_2 = \frac{d^2}{d n^2} \log P(n) \Big|_{n = \tilde{n}}
$$

$$
= \frac{d}{dn} \log \left( \frac{N - n}{n} \cdot \frac{p}{1 - p} \right) = \left( -\frac{1}{N - n} - \frac{1}{n} \right) \Bigg|_{n = \tilde{n}} = -\frac{1}{N p(1 - p)}
$$

- While the first derivative gave us the mean of the binomial distribution, we notice that the second derivative produces the variance $\sigma^2 = N p (1 - p)$.
- Now, all that remains is to plug the coefficients into our approximated probability distribution and normalize it. Why normalize? The binomial was already properly normalized, but since we made an approximation by neglecting higher-order terms, we must re-normalize.

$$
P(n) \approx P(\tilde{n}) e^{-(n - \tilde{n})^2 / 2N p (1 - p)}
$$

- Normalizing the Gaussian distribution is done via the following integral:

$$
\int_{-\infty}^{+\infty} e^{-a x^2} dx = \left(\frac{\pi}{a}\right)^{1/2}
$$

$$
\int P(\tilde{n}) e^{-(n - \tilde{n})^2 / 2N p (1 - p)} dn = P(\tilde{n}) (2\pi N p (1 - p))^{1/2} = 1
$$

- Finally, we obtain the normalized Gaussian approximation to the binomial distribution:

$$
P(n) \approx \frac{1}{(2\pi N p (1 - p))^{1/2}} e^{-(n - \tilde{n})^2 / 2N p (1 - p)} = \frac{1}{(2\pi \sigma^2)^{1/2}} e^{-(n - \mu)^2 / 2\sigma^2}
$$
:::

:::{admonition} **Poisson limit: large $N$ and small $p$ such that $Np=const$**
:class: tip dropdown

- This is the situation of rare events, like rains in a forest or radioactive decay of uranium, where each individual event has a small chance of happening, $p \rightarrow 0$, yet there is a large number of trials, $N\rightarrow \infty$, such that one has a constant average number of events $\lambda = pN = const$.
- In this limit the distribution is no longer well described by the Gaussian, as its shape is heavily skewed due to the tiny values of $p$.

$$P_N(n) = \frac{N!}{n! (N-n)!} p^n (1-p)^{(N-n)}$$

- Writing the factorial ratio $N!/(N-n)!$ explicitly we realize that it is dominated by $N^n$, and also $N-n \approx N$:

$$P_N(n) = \frac{N(N-1)\cdots(N-n+1)}{n!} p^n (1-p)^{(N-n)} \approx \frac{N^n}{n!} p^n (1-p)^{N}$$

- Next let us plug in $\lambda = pN = const$ and recall the definition of the exponential, $\lim_{N\rightarrow \infty }(1-\lambda/N)^N = e^{-\lambda}$:

$$P(n) = \frac{N^n}{n!} \Big( \frac{\lambda}{N} \Big)^n \Big( 1-\frac{\lambda}{N} \Big)^{N} = \frac{\lambda^n}{n!} \Big( 1-\frac{\lambda}{N} \Big)^{N} \approx \frac{\lambda^n}{n!} e^{-\lambda}$$
:::

## Entropy and energy of a macrostate

A macrostate of a random walk with $N$ steps is specified by the number of “+” steps $N_{+}$ (with $N_{-} = N - N_{+}$). The logarithm of the probability of observing a given macrostate is

$$
\log P(N_{+} \mid N, p_{+})
=
\log \frac{N!}{N_{+}! N_{-}!}
+
\log \left[ p_{+}^{N_{+}} \, p_{-}^{N_{-}} \right]
$$

### Frequencies and probabilities

In simulations, we measure the **fractions of steps**

$$
f_{\pm} = \frac{N_{\pm}}{N}
$$

These fractions fluctuate in finite simulations but converge to the true probabilities in the long-time limit:

$$
f_{\pm} \to p_{\pm}
$$

Since $f_{+} + f_{-} = 1$ and $p_{+} + p_{-} = 1$, we introduce the shorthand notation

$$
f \equiv f_{+}, \qquad p \equiv p_{+}
$$

With this notation, the logarithm of the macrostate probability can be written as

$$
\log P(f \mid N, p) = S(f) - E(f)
$$

where
- $S(f)$ is an entropy term, related to the number of microstates in a macrostate
- $E(f)$ is an energy-like term encoding the bias in step probabilities

### Energy as a measure of bias

The probability factor contributes an energy-like term

$$
E = - \log \left[ p^{Nf} (1-p)^{N(1-f)} \right]
$$

which simplifies to

$$
E = -N \left[ f \log p + (1-f) \log (1-p) \right]
= N \, \epsilon(f)
$$

where $\epsilon(f) = E/N = -\left[ f \log p + (1-f) \log (1-p) \right]$ is the energy per step.

When $p = \frac{1}{2}$, there is no bias and the energy reduces to

$$
E = N \log 2
$$

### Entropy as the logarithm of the number of microstates

The entropy term arises from the combinatorial factor. Using Stirling’s approximation,

$$
S(f) = \log \frac{N!}{N_{+}! N_{-}!}
\approx
N \log N
-
N_{+} \log N_{+}
-
N_{-} \log N_{-}
$$

Rewriting in terms of the fraction $f = N_{+}/N$ gives $S(f) = N s(f)$, where $s(f) = S/N$ is the entropy per step.

:::{important} **Entropy of a macrostate in an $N$-step random walk**

- **Entropy of a macrostate** defined by a fraction of steps $f$ is:

$$S(f) = N \Big[-f \log f - (1-f) \log (1-f)\Big]$$

- Alternatively, in terms of the displacement per step $x/N = 2f - 1$:

$$S(x) = -N \Bigg[\frac{1+x/N}{2} \log \frac{1+x/N}{2} + \frac{1-x/N}{2} \log \frac{1-x/N}{2}\Bigg]$$
:::

## Large deviation theory

- For many systems, the probability of observing a macrostate characterized by a fraction $f$ has the form

$$
\log P_N(f)
\approx
- N \big[ \epsilon(f) - s(f) \big]
= -N I(f)
$$

- where $I(f)$ is a function that does **not** depend on $N$.
- As the number of steps, molecules, or components $N$ increases, the probability distribution becomes sharply concentrated near the minimum of $I(f)$.
- This function therefore controls both the **shape** and **decay** of the probability distribution in the large-$N$ limit. This general scaling behavior is known as **Large Deviation Theory**.

:::{important} **Large Deviation Theorem (LDT)**

For a macrostate probability $P_N(f)$, where $f = n/N$ is an empirical fraction or average over $N$ components,

$$
P_N(f) \sim e^{-N I(f)}
$$

The function $I(f)$ is called the **rate function** and quantifies how unlikely fluctuations away from the most probable value are.
:::

### Example: random walk

- For a random walk, the large deviation function measures how deviations of the empirical fractions $f_{\pm}$ from the true probabilities $p_{\pm}$ are suppressed as $N$ increases:

$$
I(f)
=
f_{+} \log \frac{f_{+}}{p_{+}}
+
f_{-} \log \frac{f_{-}}{p_{-}}
$$

- As $N$ grows, fluctuations away from $f_{+} = p_{+}$ become exponentially unlikely.

For a biased walk, the three functions and the probability they predict take a few lines:

```{code-cell} python
:tags: [hide-input]
p = 0.7                                   # bias: probability of a '+' step
f = np.linspace(0.01, 0.99, 200)          # fraction of '+' steps (avoiding log 0)

s   = -(f * np.log(f) + (1 - f) * np.log(1 - f))    # entropy per step
eps = -(f * np.log(p) + (1 - f) * np.log(1 - p))    # energy per step
I   = eps - s                                       # rate function

N = 50
P_ldt = np.exp(-N * I)                    # exponential suppression away from f = p
P_ldt /= np.trapezoid(P_ldt, f)           # normalize as a probability density in f
```

```{code-cell} python
:tags: [hide-input]
# fig: rw_rate_function
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

axes[0].plot(f, s, label=r"$s(f)$ (entropy)", color="blue")
axes[0].plot(f, eps, label=r"$\epsilon(f)$ (energy)", color="green")
axes[0].plot(f, I, label=r"$I(f)$ (rate function)", color="red")
axes[0].axvline(p, linestyle="--", color="black", label=r"$f_+ = p_+$")
axes[0].set_xlabel(r"$f_+$")
axes[0].set_ylabel("value per step")
axes[0].set_title(fr"Entropy, energy, and rate function ($p_+ = {p}$)")
axes[0].legend()
axes[0].grid(alpha=0.4)

axes[1].plot(f, P_ldt, label=r"$P_N(f_+)$", color="purple")
axes[1].axvline(p, linestyle="--", color="black", label=r"$f_+ = p_+$")
axes[1].set_xlabel(r"$f_+$")
axes[1].set_ylabel(r"$P_N(f_+)$")
axes[1].set_title(fr"Probability distribution ($N = {N}$)")
axes[1].legend()
axes[1].grid(alpha=0.4)

plt.tight_layout()
plt.show()
```

How good is the approximation? Compare $e^{-N I(f)}$ with the exact binomial for a fair coin and growing $N$:

```{code-cell} python
:tags: [hide-input]
# fig: rw_ldt_vs_binomial
def plot_large_deviation(N, theta, color):
    """Large deviation approximation for given N and bias theta."""
    f = np.linspace(0.01, 0.99, 200)
    I = f * np.log(f / theta) + (1 - f) * np.log((1 - f) / (1 - theta))   # rate function
    p_ldt = np.exp(-N * I)
    p_ldt /= np.trapezoid(p_ldt, f)                                       # normalize as a density
    plt.plot(f, p_ldt, color=color, linestyle="-", linewidth=2, label=f"LDT approx. (N={N})")

def plot_binomial(N, theta, color):
    """Exact binomial distribution for given N and bias theta."""
    n = np.arange(N + 1)
    f = n / N                                                             # counts to fractions
    prob = comb(N, n) * theta**n * (1 - theta)**(N - n)
    prob /= np.trapezoid(prob, f)                                         # same normalization as the LDT curve
    plt.plot(f, prob, 'o', color=color, markersize=5, label=f"Binomial (N={N})")

theta = 0.5                      # fair coin
Ns = [5, 10, 20, 50, 100]
colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(Ns)))

plt.figure(figsize=(8, 5.2))
for i, N in enumerate(Ns):
    plot_large_deviation(N, theta, colors[i])
    plot_binomial(N, theta, colors[i])

plt.xlabel(r"$f_+$", fontsize=13)
plt.ylabel("probability density", fontsize=13)
plt.title("Binomial distribution (points) and large deviation approximation (lines)", fontsize=12)
plt.legend(loc="upper left", fontsize=9)
plt.grid(alpha=0.4)
plt.show()
```

### Gaussian nature of fluctuations

- For large systems, the probability of observing a fraction $f$ typically has the large-deviation form

$$
P(f) \sim e^{-N I(f)}
$$

- where $I(f)$ is the large deviation function. The most probable value $f_{\text{min}}$ minimizes $I(f)$. To understand small fluctuations, we expand $I(f)$ around this minimum:

$$
I(f)= I(f_{\text{min}}) + \frac{1}{2} I''(f_{\text{min}}) (f - f_{\text{min}})^2 + \cdots
$$

- Keeping only the quadratic term we once again see that for large $N$, **fluctuations around the most probable value are Gaussian**, with a width that shrinks as $1/\sqrt{N}$.

$$
P(f)
\approx
\exp\left[
- \frac{N}{2} I''(f_{\text{min}}) (f - f_{\text{min}})^2
\right]
$$

:::{admonition} **Example of Gaussian limit of Large Deviation function for random walk**
:class: note dropdown

The large deviation rate function for a simple random walk is given by:

$$
I(f) = f_+ \log \frac{f_+}{p_+} + f_- \log \frac{f_-}{p_-}
$$

where $f_+$ and $f_-$ are empirical step fractions, and $p_+$, $p_-$ are their expected values with $p_+ + p_- = 1$.

**Expansion around the minimum**

The function $I(f)$ is minimized at $f_+ = p_+$, $f_- = p_-$. Introducing small deviations $\delta f$:

$$
f_+ = p_+ + \delta f, \quad f_- = p_- - \delta f.
$$

Expanding the logarithms:

$$
\log \frac{p_+ + \delta f}{p_+} \approx \frac{\delta f}{p_+} - \frac{(\delta f)^2}{2 p_+^2}, \quad
\log \frac{p_- - \delta f}{p_-} \approx -\frac{\delta f}{p_-} - \frac{(\delta f)^2}{2 p_-^2}.
$$

Substituting into $I(f)$, the linear terms cancel, and we obtain:

$$
I(f) \approx \frac{(\delta f)^2}{2} \left( \frac{1}{p_+} + \frac{1}{p_-} \right).
$$

**Gaussian limit**

By the large deviation principle:

$$
P(f) \approx e^{-N I(f)} = e^{-N \frac{(\delta f)^2}{2} \left( \frac{1}{p_+} + \frac{1}{p_-} \right)} = e^{- \frac{(\delta f)^2}{2 p_{+}p_{-}/N} }
$$

This is a Gaussian with variance:

$$
\sigma^2 = \frac{p_+ p_-}{N}.
$$

Thus, the empirical frequency $f_+$ follows a Gaussian distribution in the large $N$ limit.

:::

## Big picture: LLN, CLT, and LDT for a 1D random walk

Consider a biased random walk with
- $N$ steps
- step $s_i = \pm 1$
- $P(s_i=+1)=p$, $P(s_i=-1)=1-p$

Define the total displacement

$$
x = \sum_{i=1}^N s_i,
\qquad
\mu = \mathbb{E}[s_i]=p-(1-p)=2p-1,
\qquad
\sigma^2=\mathrm{Var}(s_i)=4p(1-p).
$$

and the displacement per step $v = x/N$.

| Theorem | What it describes | Scaling with $N$ | Statement for random walk | What it tells us physically |
|----------|-------------------|------------------|----------------------------|-----------------------------|
| **Law of Large Numbers (LLN)** | Typical value | Fluctuations $\sim 1/\sqrt{N}$ | $\dfrac{x}{N} \to \mu$ | The average velocity converges to the drift |
| **Central Limit Theorem (CLT)** | Typical fluctuations | Width $\sim \sqrt{N}$ | $\dfrac{x-N\mu}{\sqrt{N}} \Rightarrow \mathcal{N}(0,\sigma^2)$ | Near the mean, the distribution becomes Gaussian |
| **Large Deviation Theory (LDT)** | Rare events | Probability $\sim e^{-N I(v)}$ | $P\!\left(\dfrac{x}{N}=v\right)\approx e^{-N I(v)}$ | Exponentially small probability of atypical drift |

### Hierarchy of approximations

**Conceptually:**

- **LLN** → tells us *where the distribution concentrates*
- **CLT** → tells us *its Gaussian shape near the peak*
- **LDT** → tells us *how the tails decay far from the peak*

**Graphically:**

- LLN identifies the **maximum** of the distribution
- CLT describes the **quadratic expansion near the maximum**
- LDT provides the **full rate function** governing the global shape

$$
\boxed{
P\!\left(\frac{x}{N}=v\right)
\approx
\exp[-N I(v)]
}
$$

Near the minimum of $I(v)$:

$$
I(v) \approx \frac{(v-\mu)^2}{2\sigma^2}
\quad \Longrightarrow \quad
\text{CLT Gaussian}
$$

## Takeaways

- A walk of $N$ steps has $2^N$ microstates. A macrostate fixes only $N_+$, collects $N!/(N_+!\,N_-!)$ of them, and has a binomial probability.
- The log of a macrostate probability splits into **entropy minus energy**, $\log P = S(f) - E(f)$: entropy counts the sequences, the energy-like term carries the bias.
- **LDT**: $P_N(f) \sim e^{-N I(f)}$ with the rate function $I(f) = \epsilon(f) - s(f)$, which is zero at $f = p$ and independent of $N$.
- The minimum of $I$ is the **LLN**, its quadratic expansion is the **CLT** (a Gaussian of variance $p_+p_-/N$ in $f$), and the full function gives the tails.
- Fluctuations of fractions shrink as $1/\sqrt{N}$, while the binomial also has a Poisson limit for rare events with $Np$ fixed.

## Problems

1. Add a Gaussian curve to the binomial distribution plot. Keep in mind when comparing a discrete and a continuous distribution: you are comparing $P(x_n)$ to $P(x)\Delta x$, where $\Delta x$ is the spacing between discrete points!
2. Plot the entropy as a function of the fraction of molecules going to the left/right corners.
3. Plot the energy as a function of the bias to go left/right.
4. Plot the large deviation function as a function of the fraction.
