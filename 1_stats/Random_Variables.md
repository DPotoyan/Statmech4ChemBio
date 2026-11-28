---
kernelspec:
  name: python3
  display_name: Python 3
---

# Random variables

[Slides for this lecture](https://dpotoyan.github.io/Statmech4ChemBio/slides/1_stats/Random_Variables.html)

:::{note} **What you will learn**

- Summing independent random variables results in another random variable called the **sample sum**. The mean of a sample is different from the population mean, or expectation, which is the exact quantity we want to approximate by sampling.
- The **Law of Large Numbers** states that as the number of samples $N$ grows, the sample mean approaches the population mean, with a standard deviation falling off as $N^{-1/2}$.
- The **Central Limit Theorem (CLT)** tells us that summing independent and identically distributed random variables with well-defined means and variances results in a Gaussian distribution, regardless of the nature of the random variable.
- The **random walk** describes the erratic, unpredictable motion of atoms and molecules, providing a fundamental model for diffusion and molecular motion in fluids. The number of steps to the right (or left) of a 1D random walker follows a binomial distribution, which by the CLT is well approximated in the large $N$ limit by a Gaussian with the same mean and variance.

:::

## Introducing random variables

:::{figure} ./figs/RV.png
:width: 500px

A random variable is what we interact with in experiments and simulations to infer probability distributions over the sample space.
:::

- **A random variable $X$** is a variable whose value depends on the realization of an experiment or a simulation.
    - $X(\omega)$ is a function of the possible outcomes $\omega \in \Omega$ of a sample space.
    - For a coin toss $\Omega=\{H,T\}$, $X(H)=+1$ and $X(T)=-1$. Every time the experiment is done, $X$ returns either $+1$ or $-1$. We could also make functions of random variables, e.g., every time $X=+1$ we earn 25 cents.

- Random variables are classified into two main types: **discrete and continuous.**
    - **Discrete random variable:** it assumes a number of distinct values. Discrete random variables model scenarios where outcomes can be counted, such as the number of particles emitted by a radioactive source in a given time interval or the number of photons hitting a detector in a certain period.
    - **Continuous random variable:** it can take any value within a continuous range. These variables describe quantities that vary smoothly, such as the position of a particle in space, the velocity of a molecule in a gas, or the energy of a molecule in a liquid.

### Random numbers in Python

- The [**numpy.random**](https://numpy.org/doc/stable/reference/random/index.html) module provides highly efficient random number generators, implemented in optimized C code.
- The most commonly used generators are:
  - `np.random.rand()` – **uniform** random numbers in the interval $[0,1]$.
  - `np.random.randn()` – **standard normal** (Gaussian) random numbers with a **mean of 0** and a **variance of 1**.
- Random numbers are unpredictable, so running the same code twice gives different results. To ensure **reproducibility**, set a fixed random seed before generating them: the same sequence is then produced each time the code runs.

```{code-cell} python
import numpy as np
import matplotlib.pyplot as plt

np.random.seed(8376743)

X = np.random.rand(50)
print(X[:10])

plt.figure(figsize=(6, 3))
plt.plot(X, '-o')
plt.xlabel('sample'); plt.ylabel('X');
```

## Probability distribution of a random variable

- For any random variable $X$, we are interested in the probability distribution over its possible values $x$, denoted $p_X(x)$.
- It is important to distinguish between:
  - $x$, a **specific value** the variable can take (e.g., $1,2, \dots, 6$ for a die).
  - $X$, the **random variable itself**, generating values $x$ according to the probability distribution $p(x)$.

### Histograms

- A histogram provides an empirical estimate of a distribution by grouping data into bins and counting occurrences within each bin.
- For **continuous distributions**, histograms approximate the **probability density function (PDF)**.
- For **discrete distributions**, histograms approximate the **probability mass function (PMF)**.
- The choice of **bin width** matters: too few bins obscure details, too many introduce noise.

`np.histogram(X, bins=20)` divides the range of values of `X` into 20 bins and counts how many data points fall into each. It returns the `counts` in each bin and the `bin_edges`. For plotting, `plt.hist()` histograms a random variable directly, and Seaborn's `sns.histplot(np.random.randn(1000), kde=True)` adds a smooth density curve.

```{code-cell} python
# Generate 1000 random values from a uniform distribution
X = np.random.rand(1000)

# Compute the histogram using NumPy
counts, bin_edges = np.histogram(X, bins=20)

print("Bin edges:", bin_edges)
print("Counts per bin:", counts)

plt.figure(figsize=(6, 3))
plt.bar(bin_edges[:-1], counts, width=np.diff(bin_edges), align='edge', edgecolor='black', alpha=0.7)
plt.xlabel("Value"); plt.ylabel("Count"); plt.title("Histogram of a Random Variable");
```

:::{admonition} **Try it**
:class: note, dropdown

- Show that the 1D histogram above is normalized!
- Do it for a 2D Gaussian distribution.
:::

```{code-cell} python
:tags: [hide-input]
# fig: rv_pdf_pmf
from scipy.stats import norm, poisson

np.random.seed(42)
x_continuous = np.random.normal(loc=0, scale=1, size=1000)   # continuous: normal
x_discrete = np.random.poisson(lam=3, size=1000)             # discrete: Poisson

x_cont_range = np.linspace(-4, 4, 1000)
x_disc_range = np.arange(0, 10)

fig, axes = plt.subplots(1, 2, figsize=(11, 4))

axes[0].hist(x_continuous, bins=30, density=True, alpha=0.6, color='b', edgecolor='black', label="Histogram")
axes[0].plot(x_cont_range, norm.pdf(x_cont_range, loc=0, scale=1), 'r-', lw=2, label="PDF")
axes[0].set_title("Continuous Distribution (Normal)")
axes[0].set_xlabel("Value"); axes[0].set_ylabel("Density"); axes[0].legend()

axes[1].hist(x_discrete, bins=np.arange(11)-0.5, density=True, alpha=0.6, color='g', edgecolor='black', label="Histogram")
axes[1].scatter(x_disc_range, poisson.pmf(x_disc_range, mu=3), color='r', label="PMF", zorder=3)
axes[1].set_title("Discrete Distribution (Poisson)")
axes[1].set_xlabel("Value"); axes[1].set_ylabel("Probability"); axes[1].legend()

plt.tight_layout()
plt.show()
```

## Expectation and variance

- The expectation of a random variable, $E[x]$, represents the **theoretical mean**, as distinct from the **sample mean** computed in simulations.
- For example, consider the difference between:
  - The average height of people computed from a sample of cities.
  - The true mean height of the entire world population.
- As the sample size increases, the sample mean **converges to** the expectation.
- Expectation can be applied to the variable or to any function $f(x)$ of it.
- An important expectation is that of the square of the mean-subtracted $x$, which quantifies the **variance**, or **fluctuations**, of $x$.

:::{important} **Expectation of a Random Variable**

$$
E[f(x)] = \int f(x) \cdot p(x) \,dx
$$

$$
E[x] = \int x \cdot p(x) \,dx = \mu
$$

:::

:::{important} **Variance as the Expectation of Fluctuations About the Mean**

$$
V[x] = E[(x - E[x])^2] = E[x^2] - E[x]^2 = \sigma^2
$$

- We often use the shorthand $\sigma^2 = V[x]$, where $\sigma$ is the **standard deviation**.

:::

Three distributions come up again and again. For each, we draw samples and look at them twice: as a trajectory of values, and as a histogram.

```{code-cell} python
:tags: [hide-input]
def plot_samples(r):
    """A sequence of random numbers as a trajectory and as a histogram."""
    fig, ax = plt.subplots(ncols=2, figsize=(9, 3))
    ax[0].plot(r, color='blue', lw=0.8)
    ax[0].set_xlabel('Samples of RN'); ax[0].set_ylabel('Values of RN'); ax[0].set_title('trajectory')
    ax[1].hist(r, density=True, color='red')
    ax[1].set_xlabel('Values of RN'); ax[1].set_ylabel('Probability Density'); ax[1].set_title('histogram')
    fig.tight_layout()
```

### Binomial

- An example of a discrete distribution, the binomial is defined by its probability mass function (PMF)

$$P(n |p, N) =  \frac{N!}{(N-n)! n!}p^n (1-p)^{N-n}$$

- $E[n] = Np$
- $V[n] = Np(1-p)$
- $B(n, p)$ is modeled by `np.random.binomial(n, p, size)`

```{code-cell} python
r = np.random.binomial(n=1, p=0.6, size=2000)
plot_samples(r)
```

### Gaussian

- An example of a continuous distribution, the Gaussian is defined by its probability density function (PDF)

$$P(x |\mu, \sigma) = \frac{1}{\sigma \sqrt{2\pi}}e^{-\frac{(x-\mu)^2}{2\sigma^2}}$$

- $E[x] = \mu$
- $V[x] = \sigma^2$
- $N(\mu, \sigma^2)$ is modeled by `np.random.normal(loc, scale, size=(N, M))`
- $N(0, 1)$ is modeled by `np.random.randn(N, M, P, ...)`

```{code-cell} python
r = np.random.randn(200)   # standard normal: mu=0, sigma=1
plot_samples(r)
```

### Uniform

- In the uniform distribution all values within a given range are equally likely. Its PDF is

$$
P(x | a, b) =
\begin{cases}
\frac{1}{b - a}, & a \leq x \leq b \\
0, & \text{otherwise}
\end{cases}
$$

- $E[x] = \frac{a + b}{2}$
- $V[x] = \frac{(b - a)^2}{12}$
- $U(a, b)$ is modeled by `np.random.uniform(low, high, size=(N, M))`
- $U(0,1)$ is modeled by `np.random.rand(N, M, P, ...)`

```{code-cell} python
r = np.random.random(200)  # standard uniform
plot_samples(r)
```

### Exact vs sampled probability distributions

The sampled mean and variance approach the exact ones, and the histogram approaches the exact density, as the number of samples grows.

```{code-cell} python
:tags: [hide-input]
x = np.linspace(-4, 4, 200)
px = norm.pdf(x)             # exact standard normal PDF
r = np.random.randn(1000)    # samples

plt.figure(figsize=(6.5, 3.6))
plt.hist(r, bins=30, density=True, alpha=0.6, color='blue', edgecolor='black',
         label=f'Sampled: mean={r.mean():.2f}, var={r.var():.2f}')
plt.plot(x, px, 'k-', linewidth=2, label='Exact: mean=0, var=1')
plt.legend(loc="upper left", fontsize=9)
plt.xlabel(r'$x$', fontsize=13); plt.ylabel(r'$p(x)$', fontsize=13)
plt.title("Comparison of Sampled Data with Normal Distribution", fontsize=11)
plt.grid(alpha=0.3)
plt.show()
```

## Transforming random variables

- When a random variable $X$ is transformed by adding a constant, multiplying by a constant, or applying a function $Y = f(X)$, its probability distribution changes accordingly from $p(x)$ to $p(y)$.
- Two transformations are used all the time:

  - **Generating a Gaussian** from a standard normal:

    $$
    N(\mu, \sigma^2) = \mu + \sigma \cdot N(0,1)
    $$

  - **Generating a uniform distribution** from a standard uniform:

    $$
    U(a, b) = (b - a) \cdot U(0,1) + a
    $$

:::{admonition} **Where these rules come from: the Jacobian factor**
:class: note, dropdown

- When transforming a random variable $X$ to a new variable $Y = f(X)$, the probability density functions are related by a **Jacobian factor** that accounts for how the transformation stretches or compresses the distribution:

$$
p(x)\, dx = p(y)\, dy
$$

which gives:

$$
p(y) = p(x) \cdot \Bigg| \frac{dx}{dy} \Bigg|
$$

- **Examples of simple transformations:**
  1. **Addition:** $Y = X + a$. The distribution is unchanged except for a shift:

     $$
     p_Y(y) = p_X(y - a) \cdot 1
     $$

  2. **Multiplication:** $Y = aX$. The distribution is stretched, and scaled by a factor $\frac{1}{|a|}$:

     $$
     p_Y(y) = p_X(y/a) \cdot \frac{1}{|a|}
     $$

- These transformations yield two useful properties:
  - **Shifting the mean:** $E[X + a] = E[X] + a$
  - **Scaling the variance:** $V[aX] = a^2 V[X]$

- Applying them to $N(0,1)$ and $U(0,1)$ gives the two rules above.

:::

```{code-cell} python
mu, sigma = 5, 2  # Mean and standard deviation for the Gaussian
a, b = 2, 8       # Bounds for the uniform

# Standard distributions
std_normal = np.random.randn(10000)   # N(0,1)
std_uniform = np.random.rand(10000)   # U(0,1)

# Transformed distributions
normal_dist = mu + sigma * std_normal        # N(mu, sigma^2)
uniform_dist = a + (b - a) * std_uniform     # U(a, b)

print(f"normal : mean {normal_dist.mean():.3f}, variance {normal_dist.var():.3f}   (expected {mu}, {sigma**2})")
print(f"uniform: mean {uniform_dist.mean():.3f}, variance {uniform_dist.var():.3f}   (expected {(a+b)/2}, {(b-a)**2/12})")
```

```{code-cell} python
:tags: [hide-input]
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))

axes[0].hist(normal_dist, bins=40, density=True, alpha=0.6, color='b', edgecolor='black')
axes[0].set_title(f"Transformed Normal Distribution N({mu}, {sigma}²)")
axes[0].set_xlabel("x"); axes[0].set_ylabel("Density")

axes[1].hist(uniform_dist, bins=20, density=True, alpha=0.6, color='g', edgecolor='black')
axes[1].set_title(f"Transformed Uniform Distribution U({a}, {b})")
axes[1].set_xlabel("x"); axes[1].set_ylabel("Density")

plt.tight_layout()
plt.show()
```

## Sum of two random variables

- Consider the sum of two random variables, such as:
  - The sum of the numbers obtained from rolling two dice.
  - The sum of two coin flips (e.g., heads = 1, tails = 0).
  - The sum of the kinetic energies of ideal gas particles.

$$
X = X_1 + X_2
$$

- The sum of random variables is itself a random variable!
- We want to understand the properties of summed random variables, as they offer a prototype of how large systems emerge from small components.
- Given the probability distributions of $X_1$ and $X_2$, how do we find the probability distribution of $X$?

:::{admonition} **Play with sums of RVs**
:class: note, dropdown
Take uniform random numbers between 0 and 1. Generate 10, 20, 100 of them and see how their sums behave. Some helpful tips:
- `np.random.random(n)` generates an array of random variables of size $n$
- `np.random.random((n, m))` generates an array of random variables of shape $(n, m)$
:::

### Expectation and variance of the sum

- Expectation is always a **linear operator**, which follows from its definition and the linearity of integration:

$$
E[X_1 + X_2] = E[X_1] + E[X_2]
$$

- Variance, however, is **not** generally a linear operator. To see this, write it out explicitly:

$$
V[X_1 + X_2] = E\left[(X_1 + X_2 - E[X_1 + X_2])^2\right]
$$

- Defining the **mean-subtracted variables** $Y_i = X_i - E[X_i]$, we express the variance of the sum in terms of the component random variables:

$$
V[X_1 + X_2] = E\left[(X_1 - E[X_1] + X_2 - E[X_2])^2\right] = E\left[(Y_1 + Y_2)^2\right]
$$

- Since $V[X_i] = E[Y_i^2]$, this simplifies to:

$$
V[X_1 + X_2] = E[Y^2_1] + E[Y^2_2] + 2E[Y_1 Y_2] = V[X_1] + V[X_2] + 2\, \text{Cov}[X_1, X_2]
$$

- The cross term is the **covariance**, which measures the degree to which two random variables **vary together**.
- To obtain a **scale-independent** measure, we define the **correlation coefficient**, whose sign shows whether the correlation is positive or negative.

:::{important} **Covariance and Correlation of Two Random Variables**

$$
\text{Cov}[X_1, X_2] = E[(X_1 - E[X_1])(X_2 - E[X_2])]
$$

$$
\text{Corr}[X_1, X_2] = \frac{\text{Cov}[X_1, X_2]}{\sigma_{X_1} \sigma_{X_2}}
$$

:::

- In the special case where $X_1$ and $X_2$ are **statistically independent**, the covariance (and the correlation) is zero and variances are additive!

$$V[X_1+X_2] = V[X_1]+V[X_2]$$

- This result is **fundamental** in statistical mechanics, probability theory, and the sciences: it explains why variances add for independent random variables.

```{code-cell} python
:tags: [hide-input]
# fig: rv_correlation
np.random.seed(42)
num_points = 300
correlations = [0.0, 0.3, 0.6, 0.9]

fig, axes = plt.subplots(1, len(correlations), figsize=(14, 3.6))
for ax, corr in zip(axes, correlations):
    cov_matrix = [[1, corr], [corr, 1]]   # unit variances, so covariance = correlation
    data = np.random.multivariate_normal([0, 0], cov_matrix, num_points)
    ax.scatter(data[:, 0], data[:, 1], alpha=0.6, s=14)
    ax.set_title(f'Correlation = {corr}', fontsize=12)
    ax.set_xlabel('$X_1$'); ax.set_ylabel('$X_2$')
    ax.set_xlim(-3, 3); ax.set_ylim(-3, 3); ax.set_aspect('equal')

plt.suptitle("Correlation Coefficient Between Two Random Variables", fontsize=13)
plt.tight_layout()
plt.show()
```

## Sum of $N$ random variables

- Consider a sequence of **independent and identically distributed (i.i.d.)** random variables, $X_1, X_2, \ldots, X_n$.
- Since they are **identically distributed**, each variable has the same **mean** $\mu$ and **variance** $\sigma^2$.
- Our goal is to understand how the **sum** and the **mean** of these variables depend on the sample size $n$.
- For convenience we again use the **zero-mean random variables** $Y_i = X_i-E[X_i]$, for which $E[Y_i]=0$.

:::{important} **Sample Sum and Sample Mean**

$$
S_n = \sum_{i=1}^{n} X_i, \quad M_n = \frac{1}{n} \sum_{i=1}^{n} X_i
$$

- $S_n$ is the **sample sum**, and $M_n$ is the **sample mean**.
- These quantities fluctuate from sample to sample, but we expect them to **converge to their expectations** for large $n$.

:::

:::{important} **Mean and Variance of the Sum of i.i.d. Random Variables**

- **Expectation of the sum:**

$$
E[S_n] = E\left[ \sum_{i=1}^{n} X_i \right] = \sum_{i=1}^{n} E[X_i] = n\mu
$$

- **Variance of the sum:** independence kills every cross term, $E[Y_i Y_j] = 0$ for $i \neq j$

$$
V[S_n] = E\left[ (S_n - n\mu)^2 \right] = E\Bigg[\Big(\sum_{i=1}^{n}  Y_i \Big)^2\Bigg] = \sum_{i=1}^{n} \sum_{j=1}^{n}E[Y_i Y_j] = \sum_{i=1}^{n} V[X_i] = n\sigma^2
$$
:::

### Law of Large Numbers

- For the **sample mean**, the sum of i.i.d. variables is multiplied by $1/n$, which becomes a factor $1/n^2$ in the variance:

$$
E[M_n] = \frac{1}{n} E[S_n] = \mu
$$

$$
V[M_n] = \frac{1}{n^2} V[S_n] = \frac{\sigma^2}{n}
$$

- Thus the sample mean is an **unbiased estimator** of $\mu$, and its variance decreases as $1/n$: the estimate becomes more stable as $n$ increases.

:::{important} **Law of Large Numbers (LLN)**

$$
E[M_n] = \mu, \qquad V[M_n] = \frac{\sigma^2}{n} \to 0
$$

**Implication:**
- The sample mean provides a reliable estimate of $\mu$ for large $n$.
- The variance of $M_n$ decreases as $1/n$, meaning fluctuations shrink as $1/\sqrt{n}$.
- This justifies ensemble averaging in statistical mechanics, ensuring that macroscopic observables (e.g., temperature, pressure) are stable and predictable.
:::

Thirty runs of $10^5$ coin tosses: the running fraction of heads is a cumulative sum divided by the number of tosses so far.

```{code-cell} python
N, runs = int(1e5), 30

tosses = np.random.randint(2, size=(runs, N))               # 0 for tails, 1 for heads
fractions = np.cumsum(tosses, axis=1) / np.arange(1, N+1)   # fraction of heads after each toss

print("fraction of heads after 100 tosses    :", np.round(fractions[:5, 99], 3))
print("fraction of heads after 100,000 tosses:", np.round(fractions[:5, -1], 3))
```

```{code-cell} python
:tags: [hide-input]
# fig: rv_lln
idx = np.unique(np.geomspace(1, N, 600).astype(int)) - 1    # log-spaced points are enough for a log axis
n_axis = idx + 1

plt.figure(figsize=(9, 4.5))
for run in range(runs):
    plt.semilogx(n_axis, fractions[run, idx], color='grey', alpha=0.3)
plt.semilogx(n_axis, fractions[0, idx], color='blue', linewidth=2, label='Highlighted Run')
plt.fill_between(n_axis, 0.5 - 0.5/np.sqrt(n_axis), 0.5 + 0.5/np.sqrt(n_axis), color='red', alpha=0.08,
                 label=r'$\mu \pm \sigma/\sqrt{n}$')
plt.axhline(y=0.5, color='red', linestyle='--', label='Expected Value (0.5)')
plt.xlabel('Number of Trials'); plt.ylabel('Fraction of Heads')
plt.title('Law of Large Numbers: Fraction of Heads in Coin Tossing')
plt.legend()
plt.show()
```

### The Central Limit Theorem (CLT)

- The **Central Limit Theorem** asserts that the probability density function of a sum of random variables becomes a Gaussian with mean $n\mu$ and variance $n\sigma^2$.
- Note that the CLT assumes that the **mean and variance**, $\mu$ and $\sigma^2$, **are finite!** Thus the CLT does not hold for certain power-law distributed random variables.

:::{important} **Central Limit Theorem (CLT)**

- The sum of i.i.d. variables (even if they are not Gaussian) is a normally distributed random variable for large $n$:

$$X_1 +X_2+...+X_n \rightarrow N(n\mu, n\sigma^2)$$

- The probability density function (PDF) of $S_n$ approaches a Gaussian:

$$p(s) = \frac{1}{(2\pi  n\sigma^2)^{1/2}}e^{-\frac{(s-n\mu)^2}{2 n\sigma^2}}$$

:::

The mean of $n$ uniform random numbers, for growing $n$: the flat distribution becomes a triangle at $n=2$ and is already close to the Gaussian $N(\tfrac{1}{2}, \tfrac{1}{12 n})$ at $n = 5$.

```{code-cell} python
:tags: [hide-input]
# fig: rv_clt_uniform
num_samples = 10000              # samples per distribution
sample_sizes = [1, 2, 5, 10, 30]
bin_edges = np.linspace(0, 1, 51)
xs = np.linspace(0, 1, 400)

fig, axes = plt.subplots(1, len(sample_sizes), figsize=(15, 3.2), sharex=True)
for ax, n in zip(axes, sample_sizes):
    samples = np.mean(np.random.uniform(0, 1, (num_samples, n)), axis=1)   # sample means
    ax.hist(samples, bins=bin_edges, density=True, alpha=0.7, edgecolor='black', lw=0.3)
    ax.plot(xs, norm.pdf(xs, loc=0.5, scale=np.sqrt(1 / (12 * n))), 'r-', lw=1.8)
    ax.set_title(f'n = {n}'); ax.set_xlabel('sample mean'); ax.set_yticks([])
axes[0].set_ylabel('probability density')
fig.suptitle("CLT with means of uniform random numbers (red: predicted Gaussian)", fontsize=13)
plt.tight_layout()
plt.show()
```

#### Run it live

Choose the parent distribution and slide $N$. In *sum* mode the window follows the sum, so you see only its shape change. In *mean* mode the window is the range of a single draw, so you see the histogram narrow. Which parent needs the largest $N$ to look Gaussian, and why?

```{anywidget} ../widgets/clt_sums.mjs
{"parent": "die", "N": 2}
```

### Standardized random variables

$$S_n = \sum^{n}_{i=1} X_i \rightarrow N(n\mu, n\sigma^2)$$

- The CLT motivates us to subtract the mean and divide the sum by $\sigma n^{1/2}$, which gives another Gaussian variable, a simpler one with no parameters!

$$\frac{N(n\mu, n\sigma^2)- n\mu}{\sigma n^{1/2} }   = N(0,1)$$

- Notice that **we are dividing the sum by $n^{1/2}$**. If we were to divide the sum by $n$ we would have the mean, the variance of which goes to zero: that is the Law of Large Numbers.
- The process of de-meaning a random variable and scaling it by $\sigma$ is called **standardization**. It gives standard random variables, defined by $E[Z]=0$ and $V[Z]=1$:

$$Z_i = \frac{X_i - \mu}{\sigma}$$

Ten thousand experiments of a thousand coin tosses each, with the sums standardized:

```{code-cell} python
N, runs = 1000, 10000    # coin tosses in each experiment, number of experiments

tosses = np.random.randint(2, size=(N, runs))   # one column per experiment
Sn = np.sum(tosses, axis=0)                     # sum of each experiment

z = (Sn - Sn.mean()) / Sn.std(ddof=1)           # standardize with the sample mean and standard deviation

print(f"S_n: mean {Sn.mean():.2f} (N/2 = {N/2}),  variance {Sn.var(ddof=1):.1f} (N/4 = {N/4})")
```

```{code-cell} python
:tags: [hide-input]
# fig: rv_clt_standardized
plt.figure(figsize=(6.5, 3.8))
plt.hist(z, density=True, bins=40, alpha=0.6, label="Simulated")
zs = np.linspace(z.min(), z.max(), 1000)
plt.plot(zs, norm.pdf(zs), 'k', label='N(0,1)')
plt.title('Distribution of Standardized Sums of Coin Tosses')
plt.xlabel('Standardized Sum (Z-score)'); plt.ylabel('Density')
plt.legend()
plt.show()
```

:::{admonition} **Example of CLT applied to the random walk problem**
:class: note, dropdown

A walker steps $+1$ with probability $f$ and $-1$ with probability $1-f$. Applying the formulas, the mean and variance of a single step are

$$
E[X_1] = f \cdot 1 + (1-f) \cdot (-1) = 2f-1
$$

$$
V[X_1] = E[X^2_1] -  E[X_1]^2 = f \cdot 1^2+ (1-f) (-1)^2 - (2f-1)^2 = 4 f(1-f)
$$

Since the steps of a random walker are independent, we obtain the mean and variance of the total displacement by multiplying the mean and variance of a single step by $N$:

$$
E[x]=N(2f -1)
$$

$$
V[x]=N\sigma^2_1 = 4Nf (1-f)
$$

The variance of the mean $\bar{x} = x/N$ is then:

$$
V[\bar{x}] = \frac{4f (1-f)}{N}
$$

:::

## Simulating an unbiased random walk

### Random walk in 1D

- Each step of a random walker is modeled by a random variable $X_i$, taking the value $+1$ or $-1$. We follow $N$ random walkers (columns) over $n$ steps (rows).
- We then take the **cumulative sum over the $n$ steps**, thereby summing $n$ random variables for each of the **$N$ walkers**. The convenient `np.cumsum()` method does this.

```{code-cell} python
def rw_1d(n, N):
    """
    Simulates a 1D symmetric random walk.

    Parameters:
    n (int): Number of steps.
    N (int): Number of walkers.

    Returns:
    np.ndarray: A (n+1, N) array where each column is a walker's trajectory, starting at zero.
    """
    steps = np.random.choice([-1, 1], size=(n, N))   # random steps for all walkers
    rw = np.cumsum(steps, axis=0)                    # cumulative sum gives the displacement
    return np.vstack([np.zeros(N), rw])              # initial position is zero

rw = rw_1d(1000, 3)

plt.figure(figsize=(6.5, 3.4))
plt.plot(rw)
plt.ylabel('X (displacement)'); plt.xlabel('n (steps)'); plt.title('1D Random Walk');
```

A thousand walkers, looked at after 10, 100, 500 and 900 steps. The positions spread as a Gaussian $N(0, n)$: the variance divided by $n$ stays close to 1.

```{code-cell} python
:tags: [hide-input]
# fig: rv_rw_snapshots
from scipy import stats

n_max, N_max = 1000, 1000          # steps, walkers
rw = rw_1d(n_max, N_max)           # row n holds the positions after n steps
snapshots = [10, 100, 500, 900]

fig, axes = plt.subplots(nrows=2, ncols=len(snapshots), figsize=(15, 6), constrained_layout=True)
for i, n in enumerate(snapshots):
    ax = axes[0, i]
    ax.plot(rw[:, :50], alpha=0.3)                             # 50 trajectories for clarity
    ax.axvline(x=n, color='black', lw=2, linestyle="--")       # current step
    ax.set_xlabel('Step (n)'); ax.set_ylabel('Position (X)'); ax.set_title(f'Step n = {n}')

    ax_hist = axes[1, i]
    w = 2 * max(1, round(np.sqrt(n) / 6))      # after an even number of steps only even sites are occupied:
    bins = np.arange(-101, 102, w)             # bins of even width, with edges on odd integers
    ax_hist.hist(rw[n, :], bins=bins, color='orange', density=True, alpha=0.6, label=f'n = {n}')
    x = np.linspace(-100, 100, 1000)
    ax_hist.plot(x, stats.norm.pdf(x, loc=0, scale=np.sqrt(n)), color='black', lw=2, label='N(0, n)')
    ax_hist.set_xlim([-100, 100]); ax_hist.set_xlabel('Position (X)')
    ax_hist.legend()
    ax_hist.set_title(rf'$\sigma^2$ / n = {np.var(rw[n, :]) / n:.3f}')
plt.show()
```

### Random walk in 2D and 3D

On a square lattice the walker picks one of four directions at each step; the trajectory is again a cumulative sum.

```{code-cell} python
def rw_2d(n, N):
    """
    Simulates a 2D symmetric random walk.

    Parameters:
    n (int): Number of steps.
    N (int): Number of trajectories.

    Returns:
    np.ndarray: A (n+1, N, 2) array where each trajectory is stored in the last dimension.
    """
    steps = np.array([(1, 0), (0, 1), (-1, 0), (0, -1)])     # right, up, left, down
    random_steps = steps[np.random.choice(4, size=(n, N))]   # one direction per step and walker

    rw = np.zeros((n + 1, N, 2), dtype=int)                  # initial position (0,0) for all walkers
    rw[1:] = np.cumsum(random_steps, axis=0)
    return rw

traj = rw_2d(1000, 100)
```

```{code-cell} python
:tags: [hide-input]
# fig: rv_rw_2d_3d
fig = plt.figure(figsize=(11, 4.6))

ax = fig.add_subplot(1, 2, 1)
ax.plot(traj[:, :3, 0], traj[:, :3, 1], lw=0.9)          # first three walkers
ax.plot(0, 0, 'ko')
ax.set_xlabel('X (displacement)'); ax.set_ylabel('Y (displacement)'); ax.set_title('2D Random Walk')
ax.set_aspect('equal')

# 3D: a random step of +1 or -1 along each of x, y, z
np.random.seed(42)
num_steps = 200
positions = np.cumsum(np.random.choice([-1, 1], size=(num_steps, 3)), axis=0)

ax = fig.add_subplot(1, 2, 2, projection='3d')
ax.plot(positions[:, 0], positions[:, 1], positions[:, 2], 'b-', lw=1.2)
ax.plot(*positions[0], 'ko'); ax.plot(*positions[-1], 'ro')
ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z'); ax.set_title('3D Random Walk (200 steps)')

plt.tight_layout()
plt.show()
```

:::{admonition} **In class exercises**
:class: note, dropdown

- Generate random particle positions uniformly distributed in 1D. Count how many end up in the right-hand side. Repeat the experiment many times, then histogram the ratio of particles that end up in the right-hand side.
- Generate 1000 exponentially distributed random numbers. Show that their sum approaches a Gaussian. Convert it to a unit normal distribution by rescaling.
- Show how to use a standard uniform random number and the transformation rules to generate $+1/-1$ random numbers.
- Create standard random numbers. Use the transformation properties to convert them to Gaussian distributions with different mean and sigma values.
- Generate a biased random walk by changing the left/right probabilities.
:::

## Takeaways

- A random variable is known through its samples: a histogram estimates its distribution, and sample means and variances estimate $E[x]$ and $V[x]$.
- Shifting and scaling turn the standard generators into any Gaussian or uniform: $\mu + \sigma N(0,1)$ and $a + (b-a)U(0,1)$.
- Expectations always add. Variances add only for independent variables; otherwise the covariance enters.
- For $n$ i.i.d. variables the sum has mean $n\mu$ and variance $n\sigma^2$, so the mean has variance $\sigma^2/n$: fluctuations of an average shrink as $1/\sqrt{n}$ (LLN).
- The sum is Gaussian for large $n$ whatever the parent distribution, as long as its variance is finite (CLT). A random walk is such a sum, which is why its positions spread as $N(0, n)$.

## Problems

### Problem 1 Binomial as generator of Gaussian and Poisson distributions

- Show that in the large number limit the binomial distribution tends to a Gaussian. Show this by expanding the binomial distribution $\log p(n)$ in a power series and showing that terms beyond quadratic can be ignored.

- In the limit $N\rightarrow \infty$ but for very small values of $p \rightarrow 0$ such that $\lambda =pN=const$, there is another distribution that better approximates the binomial distribution: $p(k)=\frac{\lambda^k}{k!}e^{-\lambda}$. It is known as the Poisson distribution. <br>
The Poisson distribution is an excellent approximation for probabilities of rare events, such as infrequently firing neurons in the brain, radioactive decay events of plutonium or rains in the desert. <br> Derive the Poisson distribution by taking the limit of $p\rightarrow 0$ in the binomial distribution.

- Using numpy and matplotlib, plot the binomial probability distribution
against the Gaussian and Poisson distributions for different values of N=(10,100,1000,10000). <br>
- For a value N=10000 do four plots with the following values
p=0.0001, 0.001, 0.01, 0.1. You can use the subplot functionality to make a pretty 4 column plot. (See plotting module)

```python
fig, ax =  plt.subplots(nrows=1, ncols=4)
ax[0].plot()
ax[1].plot()
ax[2].plot()
ax[3].plot()
```

### Problem-2 Confined diffusion.

Simulate a 2D random walk in a circular confinement. Re-write the 2D random walk code to simulate diffusion of a particle which is stuck inside a sphere.
Study how the root mean square deviation of position scales with time.
- Carry out simulations for different confinement sizes.
- Make plots of simulated trajectories.

### Problem-3 Return to the origin!

- Simulate a random walk in 1D and 2D for a different number of steps $N=10, 10^2,10^3, 10^4, 10^5$
- Compute the average number of returns to the origin $\langle n_{orig} \rangle$, that is, the number of times a random walker returns to the origin $0$ for 1D or $(0,0)$ for 2D. You may want to use some 1000 trajectories to obtain the average.
- Plot how $\langle n_{orig} \rangle$ depends on the number of steps N for the 1D and the 2D walker.

### Problem-4 Breaking the CLT; Cauchy vs Normal random walk in 2D

For this problem we are going to simulate two kinds of random walks in continuum space (not on a lattice): Levy flights and a normally distributed random walk.

To simulate a 2D continuum space random walk we need to generate random step sizes $r_x$, $r_y$.
You will also need uniform random numbers to sample angles in 2D, giving you a continuum random walk in 2D space: $x = r_x \sin\theta$ and $y=r_y\cos\theta$

- Normally: $r\sim N(0,1)$
- Cauchy distribution (long tails, infinite variance) $r\sim Cauchy(0,1)$
- Uniform angles $\theta \sim U(0,2\pi)$

Visualize the random walk using matplotlib and study the statistics of the random walkers the way it is done for the normal random walk/Brownian motion examples!

### Problem-5 Continuous time random walk (CTRW)

Simulate a 1D random walk but instead of picking times at regular intervals pick them from an exponential distribution. <br>
Hint: you may want to use random variables from scipy.stats.expon <br>

[scipy.stats.expon](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.expon.html) <br>

Study the root mean square deviation as a function of the decay parameter $\lambda$ of the exponential distribution $e^{-\lambda x}$.
