---
kernelspec:
  name: python3
  display_name: Python 3
---

# Probability theory

[Slides for this lecture](https://dpotoyan.github.io/Statmech4ChemBio/slides/1_stats/Probabilities_Counting.html)

:::{admonition} **What you will learn**

- **Sample space** $\Omega$ is the set of all elementary outcomes of a trial.
- **Events** are subsets ($A$, $B$, $C$, ...) of $\Omega$ and can contain more than one elementary outcome. In statistical mechanics elementary outcomes are **microstates** and events are **macrostates**.
- **Probability function** $P(A)$ assigns to each event a number between 0 and 1 that quantifies how certain the event is.
- **Venn diagrams** visualize $P(A)$ as a "volume fraction" of the sample space.
- **Probability axioms** are the logical rules for building composite events from simple ones.
- **Bayesian approach:** in physical sciences and modeling one often deals with situations where counting is impossible. Probability is then interpreted as a degree of belief, updated by data.
- **Combinatorics** counts the microstates of a macrostate, and the **Stirling approximation** makes the factorials manageable.

:::

## Probabilistic world of complex many particle systems

:::{figure} ./figs/2d_gas_simulation.gif
:align: center

Characterizing complex many particle systems is best done via a probabilistic approach.
:::

- Do you ever see most particles clumped in one corner?
- Why does the gas spread out but never spontaneously un-spread?
- What is the probability to find all of the gas on the left side?
- How does the probability of "all particles in the left half" scale with the particle number $N$?
- If you reversed the animation, would the motion look natural?
- What is the probability distribution of the velocities of the gas particles?
- If you take a snapshot, is "uniform density" guaranteed?
- What does it mean for the system to be "in equilibrium" in this animation?

:::{figure} ./figs/1d_random_walk.gif
:align: center
:width: 300px

Simulation of a random walk in 1D.
:::

- What is the probability of a gas particle taking $n$ out of $N$ steps to the right?
- How do we obtain the probability distribution after $N$ steps given the probability of a single step?
- Why is there a tendency for probability distributions to evolve towards a Gaussian?

## Sample space

- The **sample space**, often denoted by $\Omega$, is the set of **all possible elementary events**.
- Elementary means the events cannot be broken down into simpler events. For instance, rolling a die can result in any one of six elementary events.
- States of $\Omega$ are sampled during a trial of the system, which could be an experiment or a simulation.

Examples, with the size of the sample space $n(\Omega)$:

- A single roll of a six-sided die, $n(\Omega) = 6$

$$\Omega =\{1, 2, 3, 4, 5, 6 \}$$

- A fair coin tossed once, $n(\Omega) = 2$

$$\Omega = \{H, T \}$$

- A fair coin tossed three times in a row, $n(\Omega) = 2^3$

$$\Omega = \{H,T\}^{3}= \{HTT, THT, TTH, THH, HTH, HHT, HHH, TTT\}$$

- The position of an atom along $x$ in a container of size $L_x$. Here $n(\Omega)$ is a huge number, and we will need some special tools to quantify it.

$$
\Omega = \{0, \dots, L_x\}
$$

## Events, micro and macro states

- An event in probability theory is an outcome of an experiment. An event can contain one or more elementary events from $\Omega$.
- An event can be getting a 5 on a die, or getting any number less than 5.
- In the context of statistical mechanics, we call the elementary events in $\Omega$ **microstates** and events containing multiple microstates **macrostates**.

    - If we roll a single die there are six microstates. We can define a macrostate as the event $A$ of getting any number less than 4

    $$A= \{1, 2, 3 \}$$

    - Or we can create a macrostate $B$ containing only even numbers

    $$B = \{2, 4, 6 \}$$

    - If we toss two coins the microstates are HT, TH, HH, TT. We can define a macrostate $D$ of having 50% H and 50% T

    $$D = \{TH, HT\}$$

    - A microstate of a gas atom in a 1D container could be its position $x$. A macrostate could be finding the atom anywhere in the second half of the container

    $$C  = \{L_x/2, \dots, L_x \} $$

## Compute probabilities through counting

:::{important} **Probabilities of events as fractions of the sample space**

$$
P(A) = \frac{n(A)}{n(\Omega)}
$$

- $n(A)$ is the number of elementary outcomes in the event. For rolling an even number, $n(A) = 3$.
- $n(\Omega)$ is the size of the sample space. For a single die roll, $n(\Omega) = 6$.
- The formula assumes that all elementary outcomes are equally likely.

:::

### Visualizing events as Venn diagrams

Events are sets, and probabilities are found by counting their elements. The intersection $A \cap B$ is the event "both $A$ and $B$", the union $A \cup B$ is "either $A$ or $B$".

```{code-cell} python
:tags: [hide-input]
Omega = {1, 2, 3, 4, 5, 6}     # sample space of one die roll
A = {1, 2, 3, 4, 5}            # event: anything but a six
B = {4, 5, 6}                  # event: more than three

def P(event):
    '''Probability of an event as its fraction of the sample space'''
    return len(event) / len(Omega)

print(f"P(A)       = {P(A):.3f}")
print(f"P(B)       = {P(B):.3f}")
print(f"P(A and B) = {P(A & B):.3f}")
print(f"P(A or B)  = {P(A | B):.3f}")
```

```{code-cell} python
:tags: [hide-input]
# fig: prob_venn
# matplotlib-venn comes with Colab; locally: pip install matplotlib-venn
import matplotlib.pyplot as plt
import matplotlib_venn as venn

fig, ax = plt.subplots(figsize=(4.5, 3.2))
venn.venn2([A, B], set_labels=('A', 'B'), ax=ax)
ax.set_title(r"One die roll: number of outcomes in each region")
plt.show()
```

The two events overlap, so their probabilities do not simply add: the overlap would be counted twice, and $P(A \cup B) = P(A) + P(B) - P(A \cap B)$.

## Probability Axioms

:::{important} **Positivity and Normalization**

$$P(A) \ge 0$$

$$P(\Omega)=1$$

> The probability of rolling each number is 1/6, and of rolling any number is 1.
:::

:::{important} **Addition rule**

For any sequence of **mutually exclusive** events, $A_i \cap A_j = \emptyset$, the probability of their union is the sum of their probabilities,

$$P\left( A_1 \cup A_2 \cup \ldots \right) = P\left(A_1\right) + P\left(A_2\right) + \ldots$$

> The probability of a die rolling an even number is $1/6+1/6+1/6$
:::

:::{important} **Product rule**

For **independent** events, the probability of their intersection is the product of their probabilities

$$P\left( A_1 \cap A_2 \cap \ldots \right) = P\left(A_1\right) \cdot P\left(A_2\right) \cdot \ldots$$

> The probability of rolling a 3 and then a 5 in two rolls is $\frac{1}{6}\cdot \frac{1}{6}$
:::

:::{important} **Complement**

Given that $A \cap \bar A=\emptyset$ and $A \cup \bar A=\Omega$,

$$P(\bar A)=1-P(A)$$

> The probability of not rolling a given number, say a six, is $1-\frac{1}{6}$
:::

:::{important} **Conditional probability and Bayes Theorem**

Knowledge of past events may change the probability of future events

$$P(A,B)=P(A|B)P(B)=P(B|A)P(A)$$

> The probability of getting 4 given that we have rolled an even number: $p(4|even) = \frac{p(even|4)p(4)}{p(even)}=\frac{1\cdot 1/6}{1/2}=1/3$
:::

## Bayes Theorem

:::{figure} ./figs/bayes.png
:align: center
:width: 500px

**Joint probability $P(A,B)$** quantifies the probability of two or more events happening simultaneously. **Marginal probability $P(A)$** quantifies the probability of an event irrespective of the outcomes of other random variables; it is obtained by marginalization, summing over all possibilities of $B$. **Conditional probability $P(A|B)$** quantifies the probability of event $A$ given the information that event $B$ happened.
:::

::::{admonition} **Example of Using Bayes Formula to Test Hypothesis**

- A test for cancer is known to be 90% accurate either in detecting cancer if present or in giving an all-clear if cancer is absent.
- The prevalence of cancer in the population is 1%. How worried should you be if you test positive? Try answering this question using Bayes' theorem.

:::{dropdown} **Solution**

- Accuracy of the test (how often a positive shows up when cancer is certain, and a negative when it is absent)

$$P(+|X) = 0.9, \qquad P(-|X^c)=0.9$$

- Only 1% of the population has cancer; hence the probability of an individual having (not having) cancer is

$$P(X)=0.01, \qquad P(X^c)=1-P(X)=0.99$$

- Now we have all the terms to compute $P(X|+)$, the probability of disease given the positive test.

$$P(X|+) = \frac{P(+|X)P(X)}{P(+)} = \frac{P(+|X)P(X)}{P(+|X)P(X)+P(+| X^c)P(X^c)} =  \frac{0.9\cdot 0.01}{0.9\cdot 0.01+0.1\cdot 0.99} = 0.083$$
:::

::::

:::{admonition} **Prior, Posterior, and Likelihood**
:class: tip dropdown

Bayes' theorem provides a powerful framework for testing hypotheses or learning model parameters from data. While the mathematical formulation remains the same, the terminology used in Bayesian inference differs from the standard probability notation:

$$
P(\theta | D) = \frac{P(D | \theta) \cdot P(\theta)}{P(D)}
$$

where:

- **Prior**: $P(\theta)$ represents our initial belief about the hypothesis or parameter before observing the data. For example, if we are tossing a coin, a reasonable prior might be a Gaussian centered at $1/2$, or a uniform distribution in the absence of information.

- **Evidence**: $P(D)$ is the probability of the observed data, also known as the **marginal likelihood**. It accounts for all possible parameter values and normalizes the posterior. For example, it is the probability of obtaining a specific sequence, such as $HTHH$, given all possible biases of the coin.

- **Likelihood**: $P(D | \theta)$ describes how probable the observed data is for a given parameter $\theta$. For the sequence $HTHH$ it is $L(\theta)=\theta^3(1-\theta)$, the probability of landing three H and one T.

- **Posterior**: $P(\theta | D)$ is the updated probability of the hypothesis after incorporating the observed data. This is the key quantity in Bayesian inference, as it represents our revised belief about $\theta$ given the data. We can take the value of $\theta$ at the maximum of the posterior as the most likely value of our parameter. For a uniform prior and the likelihood above the maximum is at $\theta = 3/4$, as we may expect.

:::

## Computing number of microstates via combinatorics

### Binomial coefficient: two-state systems

When molecules can be in **two states** (e.g., adsorbed vs. free, spin-up vs. spin-down), the number of ways to arrange $N$ molecules with $n$ in **state A** and $N-n$ in **state B** is

:::{important} **Number of microstates of a two-state system**

$$
W(N, n) = \binom{N}{n} = \frac{N!}{n!(N-n)!}
$$

:::

- For example, if $N$ gas molecules distribute between two parts of a box, or spins occupy two energy levels, this formula gives the number of microstates for a given occupation $n$.

### Multinomial coefficient: multiple states

For systems with **more than two states**, such as molecules distributed among **$m$ energy levels**, the number of ways to assign $N$ molecules to the states with occupations $n_1, n_2, ..., n_m$, where $\sum n_i = N$, is

$$
W(n_1, n_2, ..., n_m) = \frac{N!}{n_1! n_2! \cdots n_m!}.
$$

::::{admonition} **Example: partitioning gas particles**

Consider a container filled with 1000 atoms of Ar. Each atom is equally likely to be found anywhere in the container.

:::{dropdown} What is the total number of all possible partitionings of the gas atoms between the two halves of the container?

$$
n(S) = \sum^{N}_{n=0}\frac{N!}{n! \cdot (N-n)!} = 2^N
$$

Each of the $N$ atoms is either in the left or in the right half, which gives $2^N$ states.
:::

:::{dropdown} What is the probability that the left half has 400 atoms?

The number of ways to choose which 400 atoms are on the left, divided by the total number of states:

$$n(A) = \frac{1000!}{400! \cdot 600 !}, \qquad P(A) = \frac{n(A)}{2^{1000}}$$

:::

:::{dropdown} What is the probability that the left half has 500 atoms?

$$n(B) = \frac{1000!}{500! \cdot 500 !}, \qquad P(B) = \frac{n(B)}{2^{1000}}$$

:::

:::{dropdown} What is the probability that the first 1/3 of the container has 100, the next 1/3 has 200 and the last 1/3 has 700 atoms?

Now each atom has three equally likely places, so there are $3^{1000}$ states in total:

$$n(C) = \frac{1000!}{100!\cdot 200! \cdot 700!}, \qquad P(C) = \frac{n(C)}{3^{1000}}$$

:::

::::

The numbers are worth computing. The factorials can be evaluated exactly:

```{code-cell} python
:tags: [hide-input]
from scipy.special import comb

N = 1000
total = 2**N                              # every atom is either left or right

for n in [400, 500, 1000]:
    W = comb(N, n, exact=True)            # ways to choose which n atoms are on the left
    print(f"n = {n:4d} atoms on the left:  P = W / 2^N = {W / total:.2e}")
```

An even split is the single most likely outcome, a 40/60 split is already about a billion times less likely, and finding all the atoms on one side essentially never happens. The larger $N$, the sharper the peak around the even split:

```{code-cell} python
:tags: [hide-input]
# fig: prob_binomial_sharpening
import numpy as np
from scipy.special import gammaln

fig, ax = plt.subplots(figsize=(6.5, 3.8))
for N_atoms, color in zip([10, 100, 1000, 10000], ['tab:gray', 'tab:blue', 'tab:orange', 'tab:red']):
    n = np.arange(N_atoms + 1)
    logW = gammaln(N_atoms + 1) - gammaln(n + 1) - gammaln(N_atoms - n + 1)   # log of the binomial coefficient
    ax.plot(n / N_atoms, np.exp(logW - logW.max()), color=color, label=f"N = {N_atoms}")
ax.set_xlabel("fraction of atoms in the left half, $n/N$")
ax.set_ylabel(r"$W(N, n)\, /\, W_{\max}$")
ax.set_title("Number of microstates, relative to the even split")
ax.legend(frameon=False)
plt.tight_layout()
plt.show()
```

::::{admonition} **Example: spins**

A solid metal has 100 atoms. Magnetic measurements show that there are 10 atoms with spin down. If ten atoms are chosen at random, what is the probability that they all have spin up?

:::{dropdown} **Solution**

- The total number of ways to choose any 10 atoms out of 100, regardless of spin, is

$$n(S) = \frac{100!}{10!\,90!}$$

- The number of ways to choose 10 atoms out of the 90 with spin up is

$$n(up) = \frac{90!}{10!\,80!}$$

- The probability of picking 10 up spins is

$$p(up) =\frac{n(up)}{n(S)} \approx 0.33$$

:::

::::

The multinomial coefficient for a gas partitioned among three regions. The more even the partition, the more microstates it has:

```{code-cell} python
:tags: [hide-input]
from scipy.special import factorial

def gas_partition(k1=30, k2=30, k3=30):
    '''Number of ways to partition N = k1 + k2 + k3 gas molecules into three regions'''
    N = k1 + k2 + k3
    return factorial(N) / (factorial(k1) * factorial(k2) * factorial(k3))

for ks in [(50, 50, 0), (50, 49, 1), (50, 25, 25), (34, 33, 33)]:
    print(f"{ks}:  W = {gas_partition(*ks):.2e}")
```

## Stirling approximation of factorial and binomials

:::{important} **Stirling approximation of $N!$**

- The crude version of the Stirling approximation, which works for $N\gg 1$:

$$\log N! = \sum_{k=1}^{N} \log k \approx \int_1^N \log x \, dx \approx N\log N-N$$

$$N! \approx N^N e^{-N}$$

- A more accurate version is:

$$N! \approx N^N e^{-N} \sqrt{2\pi N}$$

:::

```{code-cell} python
:tags: [hide-input]
# fig: prob_stirling
N_values = np.arange(2, 100)

log_fact_exact = gammaln(N_values + 1)                                   # exact log N!
log_fact_crude = N_values * np.log(N_values) - N_values                  # crude Stirling
log_fact_accurate = log_fact_crude + 0.5 * np.log(2 * np.pi * N_values)  # accurate Stirling

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.8))
ax1.plot(N_values, log_fact_exact, label=r"exact $\log N!$", color="black", lw=2)
ax1.plot(N_values, log_fact_crude, label=r"crude: $N\log N - N$", ls="--", color="red", lw=2)
ax1.plot(N_values, log_fact_accurate, label=r"accurate: $+\,\frac{1}{2}\log 2\pi N$", ls=":", color="blue", lw=2)
ax1.set_xlabel("$N$"); ax1.set_ylabel(r"$\log N!$")
ax1.set_title(r"Stirling approximations of $\log N!$")
ax1.legend(frameon=False); ax1.grid(alpha=0.3)

ax2.plot(N_values, (log_fact_exact - log_fact_crude) / log_fact_exact, ls="--", color="red", lw=2, label="crude")
ax2.plot(N_values, (log_fact_exact - log_fact_accurate) / log_fact_exact, ls=":", color="blue", lw=2, label="accurate")
ax2.set_ylim(-0.05, 1.0)
ax2.set_xlabel("$N$"); ax2.set_ylabel(r"relative error in $\log N!$")
ax2.set_title("The error dies out as $N$ grows")
ax2.legend(frameon=False); ax2.grid(alpha=0.3)
plt.tight_layout()
plt.show()
```

## Takeaways

- A probability is a fraction of the sample space: $P(A) = n(A)/n(\Omega)$ when all microstates are equally likely. A macrostate is an event that collects many microstates.
- A handful of rules builds everything else: add probabilities of mutually exclusive events, multiply probabilities of independent events, and use $P(\bar A) = 1 - P(A)$.
- Bayes' theorem, $P(A|B)P(B) = P(B|A)P(A)$, inverts a conditional probability and is how data update a prior belief.
- Binomial and multinomial coefficients count the microstates of a macrostate. For large $N$ the count is overwhelmingly dominated by the most even partition.
- The Stirling approximation, $\log N! \approx N \log N - N$, turns the factorials of large systems into smooth functions.

## Problems

### Problem 1: Counting Dies and coins

You flip a coin 10 times and record the data in the form of heads/tails or 1s and 0s
- What would be the probability of landing 4 H's?
- What would be the probability of landing the HHHTTTHHHT sequence?
- In how many ways can we have 2 heads and 8 tails in this experiment?
- Okay, now you got tired of flipping coins and decide to play some dice. You throw a die 10 times; what is the probability of never landing the number 6?
- You throw a die 3 times; what is the probability of obtaining a combined sum of 7?

### Problem 2: Counting gas molecules

$$C^{N}_{k}$$

A container of volume $V$ contains $N$ molecules of a gas. We assume that the gas is dilute so that the position of any one molecule is independent of all other molecules. Although the density will be uniform on the average, there are fluctuations in the density. Divide the volume $V$ into two parts $V_1$ and $V_2$, where $V = V_1 + V_2$.
- What is the probability $p$ that a particular molecule is in each part?
- What is the probability that $N_1$ molecules are in $V_1$ and $N_2$ molecules are in $V_2$?
- What is the average number of molecules in each part?
- What are the relative fluctuations of the number of particles in each part?

### Project [Porosity of materials](https://en.wikipedia.org/wiki/Porosity)

A simple model of a porous rock can be imagined by placing a series of overlapping spheres at random into a container of fixed volume $V$. The spheres represent the rock and the space between the spheres represents the pores. If we write the volume of the sphere as $v$, it can be shown that the fraction of the space between the spheres, or the porosity $\phi$, is $\phi =e^{-Nv/V}$, where $N$ is the number of spheres.

For simplicity, consider a 2D system (e.g. $v=\frac{1}{4}\pi d^2$, see [wiki](https://en.wikipedia.org/wiki/Area_of_a_circle) if you forgot the formula).
Place disks of $d=1$ at uniformly random positions in a square box. The disks can overlap. Divide the box into square cells, each of which has an edge length equal to the diameter of the disks. Find the probability of having 0, 1, 2, or 3 disks in a cell for $\phi$ = 0.03, 0.1, and 0.5.

> Before simulating, predict the answer: for randomly placed disks the number per cell should follow a Poisson distribution. With what mean? Compare the prediction with the counts.
> Random disk placement is also used to evaluate the porosity of materials, see [R Shkarin, et al Plos Comp Bio 2019](https://journals.plos.org/plosone/article/file?id=10.1371/journal.pone.0215137&type=printable)
