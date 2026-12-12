---
kernelspec:
  name: python3
  display_name: Python 3
---

# Simulating with an AI Agent: Specify and Verify

:::{admonition} **What you will learn**

- How to divide the work: **you own the physics and the evidence, the agent owns the code**.
- How to write a **specification** that an AI coding agent can implement and that you can check.
- The **verification ladder**: exact invariants, known limits, agreement within error bars, scaling, independence, and a second route to the same number.
- Why a plot that "looks right" verifies nothing, and how many samples a check needs before it can see an error.
- How the same ladder applies to every simulation in this course.

:::

## Why this tutorial comes first

An AI coding agent will write a working random-walk simulation, a Monte Carlo sampler or a molecular dynamics loop in under a minute. It will also, now and then, write one that runs without error, produces a smooth plot, and is wrong. The agent cannot tell you which of the two you have, and neither can the plot.

Knowing which one you have is a physics question. A simulation is correct when its output satisfies what the theory says must be true, to within its statistical error. Writing those statements down before any code exists, and checking them afterwards, is the skill this course trains. The Python syntax is the part you can now delegate.

| You | The agent |
|:---|:---|
| Choose the model and what to measure | Writes and runs the code |
| State what the answer must satisfy | Implements the checks you stated |
| Decide what counts as agreement | Reports numbers, errors and failures |
| Interpret the result | Explains the code when asked |

The left column is not delegable. An agent asked to "check that the code is correct" will compare the code with itself.

## The specification

A specification is a short text that fixes five things. The running example is the one-dimensional random walk of the [random walk lecture](../../1_stats/RandomWalk.md): each step is $+1$ with probability $p$ and $-1$ otherwise.

1. **The model.** What the system is, in words and symbols, with units.
2. **The interface.** What goes in and what comes out, so that a check can call the code without reading it.
3. **Constraints.** Libraries, where the random numbers come from, what must not happen.
4. **Checks.** Statements with exact right-hand sides that the output must satisfy. These come from you, and they are written before the code.
5. **The report.** What the agent must show you: measured value, exact value, standard error, and how many standard errors apart they are.

For the random walk the whole specification fits on a card:

```text
Model       M independent walkers on the integers, each taking N steps;
            a step is +1 with probability p and -1 with probability 1 - p.
Interface   walk(n_steps, n_walkers, p, rng) -> integer array of final positions,
            shape (n_walkers,)
Constraints numpy only; every random number comes from the generator rng that is passed in.
Checks      1. each position has the parity of N and lies between -N and N
            2. mean      = N (2p - 1)       within 3 standard errors
            3. variance  = 4 N p (1 - p)    within 3 standard errors
            4. histogram = binomial distribution (chi-square)
            5. checks 2-4 hold at p = 0.5 and at p = 0.7
            6. the same seed gives the same output
Report      a table: check, measured, exact, standard error, z-score, pass or fail
```

Each check has a source in the lecture. Check 1 is an exact constraint: after $N$ steps of $\pm 1$ the position is $N$ minus an even number. Checks 2 and 3 are the mean and variance of the binomial distribution. Check 4 is the full distribution. Check 5 is there because $p = 0.5$ is a symmetric point, and many errors vanish by symmetry.

## The verification ladder

The checks above are instances of six general rungs. A result that has climbed all six is hard to get wrong.

1. **Exact invariants.** Quantities that must hold exactly, sample by sample: parity, conservation laws, normalization, a probability between 0 and 1. They need no statistics, so they catch errors that are far too small to see in an average.
2. **Known limits.** Parameter values where the answer is known in closed form. Test at more than one, and never only at a symmetric point.
3. **Agreement within error bars.** A measured value agrees with theory when the difference is a few standard errors, not when the curves overlap by eye. Report the difference in units of the standard error, the $z$-score.
4. **Scaling and convergence.** How the result changes with the number of samples, the time step or the system size. Statistical errors must fall as $1/\sqrt{M}$; the *prefactor* of a scaling law is part of the check.
5. **Independence and reproducibility.** Samples that are supposed to be independent must be; the same seed must give the same output.
6. **A second route.** The same number from a different method: exact enumeration against sampling, an analytic formula against a simulation, two algorithms against each other.

## A worked case: five random walks, four of them wrong

Here are the checks of the specification as a function. It calls an implementation through its interface and never looks inside it.

```{code-cell} python
import numpy as np
from scipy.stats import binom

def check_walk(walk, p, n_steps=400, n_walkers=20000, seed=1):
    """Run the checks of the specification on one implementation at one value of p."""
    x = np.asarray(walk(n_steps, n_walkers, p, np.random.default_rng(seed)), dtype=float)
    again = np.asarray(walk(n_steps, n_walkers, p, np.random.default_rng(seed)), dtype=float)

    mean_exact, var_exact = n_steps * (2 * p - 1), 4 * n_steps * p * (1 - p)
    z_mean = (x.mean() - mean_exact) / np.sqrt(var_exact / n_walkers)
    z_var = (x.var(ddof=1) - var_exact) / (var_exact * np.sqrt(2 / (n_walkers - 1)))

    k = (x + n_steps) / 2                                  # number of +1 steps, if x is on the lattice
    lattice = np.all(k == np.round(k)) and k.min() >= 0 and k.max() <= n_steps
    z_chi = np.nan
    if lattice:                                            # chi-square against the binomial distribution
        expected = n_walkers * binom.pmf(np.arange(n_steps + 1), n_steps, p)
        observed = np.bincount(k.astype(int), minlength=n_steps + 1)
        keep = expected >= 5                               # pool the sparse tails into one bin
        obs = np.append(observed[keep], observed[~keep].sum())
        exp = np.append(expected[keep], expected[~keep].sum())
        chi2 = np.sum((obs - exp) ** 2 / exp)
        z_chi = (chi2 - (len(obs) - 1)) / np.sqrt(2 * (len(obs) - 1))

    return {"lattice": lattice, "mean": abs(z_mean) < 3, "variance": abs(z_var) < 3,
            "histogram": bool(z_chi < 3), "same seed": np.array_equal(x, again),
            "z_mean": z_mean, "z_var": z_var}
```

The standard error of the mean is $\sqrt{\sigma^2 / M}$. The standard error of a sample variance is $\sigma^2 \sqrt{2/(M-1)}$ when the samples are close to Gaussian, which they are after 400 steps.

Now five implementations, each a few lines, each the kind of code an agent or a person might write. All five run without error.

```{code-cell} python
def walk_reference(n_steps, n_walkers, p, rng):
    steps = np.where(rng.random((n_walkers, n_steps)) < p, 1, -1)
    return steps.sum(axis=1)

def walk_symmetric_only(n_steps, n_walkers, p, rng):
    steps = rng.choice([-1, 1], size=(n_walkers, n_steps))          # p is never used
    return steps.sum(axis=1)

def walk_shared_noise(n_steps, n_walkers, p, rng):
    steps = np.where(rng.random(n_steps) < p, 1, -1)                # one row of random numbers ...
    return np.tile(steps, (n_walkers, 1)).sum(axis=1)               # ... copied to every walker

def walk_uniform_steps(n_steps, n_walkers, p, rng):
    steps = rng.uniform(-1, 1, size=(n_walkers, n_steps)) + (2 * p - 1)   # a step of random length
    return steps.sum(axis=1)

def walk_one_step_short(n_steps, n_walkers, p, rng):
    steps = np.where(rng.random((n_walkers, n_steps - 1)) < p, 1, -1)     # N - 1 steps
    return steps.sum(axis=1)

walks = [walk_reference, walk_symmetric_only, walk_shared_noise, walk_uniform_steps, walk_one_step_short]
```

```{code-cell} python
:tags: [hide-input]

names = ["lattice", "mean", "variance", "histogram", "same seed"]
for p in (0.5, 0.7):
    print(f"p = {p}")
    print(f"  {'implementation':22s}" + "".join(f"{n:>11s}" for n in names) + f"{'z(mean)':>10s}{'z(var)':>9s}")
    for walk in walks:
        r = check_walk(walk, p)
        cells = "".join(f"{'pass' if r[n] else 'FAIL':>11s}" for n in names)
        print(f"  {walk.__name__[5:]:22s}{cells}{r['z_mean']:10.1f}{r['z_var']:9.1f}")
    print()
```

Read the table one row at a time.

- **`symmetric_only`** passes every check at $p = 0.5$. It ignores $p$, and at the symmetric point that does not matter. Only the second test point exposes it. *Rung 2: never test only where symmetry does the work for you.*
- **`shared_noise`** gives every walker the same steps. A plot of one trajectory looks perfect, and each position is a legitimate random-walk position. The variance across walkers is exactly zero. *Rung 5: independence is a property you have to test.*
- **`uniform_steps`** has the right mean and a variance that grows linearly with $N$, as a random walk should. The steps have the wrong size distribution, so the prefactor is $1/3$ of the correct one, and the positions are not integers. *Rungs 1 and 4: the prefactor is part of the law.*
- **`one_step_short`** takes $N - 1$ steps. Its variance is low by one part in 400, far inside the statistical error, so the variance check passes at both values of $p$. At $p = 0.5$ the mean passes too. At $p = 0.7$ the mean is low by 0.4, which sits right at three standard errors: a marginal failure that another seed could turn into a pass. The parity check fails on the first walker, every time. *Rung 1: an exact invariant sees what no average can.*

At $p = 0.5$ the two most familiar checks, the mean and the variance, miss two of the four errors. The histogram away from the symmetric point is the one check that rejects all four, because it tests the whole distribution, but it does not say what is wrong. The simpler checks do: a failed parity points at the number or size of the steps, a failed mean at the bias, a zero variance at the random numbers.

## A straight line is not a verification

The most common "check" of a diffusion simulation is to plot the mean squared displacement against time and see a straight line. Two of the implementations above, extended to record the whole trajectory, give this:

```{code-cell} python
:tags: [hide-input]

import matplotlib.pyplot as plt

rng = np.random.default_rng(2)
n_steps, n_walkers = 400, 5000
t = np.arange(1, n_steps + 1)
msd_ref = (np.cumsum(np.where(rng.random((n_walkers, n_steps)) < 0.5, 1, -1), axis=1) ** 2).mean(axis=0)
msd_uni = (np.cumsum(rng.uniform(-1, 1, size=(n_walkers, n_steps)), axis=1) ** 2).mean(axis=0)

fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
ax[0].plot(t, msd_ref, color='C0', lw=2, label='reference')
ax[0].plot(t, msd_uni, color='C3', lw=2, label='uniform steps')
ax[0].set(xlabel='number of steps $N$', ylabel=r'$\langle x^2 \rangle$', title='Both are straight lines')
ax[0].legend(frameon=False)

ax[1].plot(t, msd_ref / t, color='C0', lw=2, label='reference')
ax[1].plot(t, msd_uni / t, color='C3', lw=2, label='uniform steps')
ax[1].axhline(1, color='k', ls='--', lw=1, label='theory: 1')
ax[1].axhline(1 / 3, color='gray', ls=':', lw=1)
ax[1].set(xlabel='number of steps $N$', ylabel=r'$\langle x^2 \rangle / N$', ylim=(0, 1.3),
          title='Divided by the prediction, only one is right')
ax[1].legend(frameon=False)
plt.tight_layout()
plt.show()
```

On the left both curves look like diffusion. On the right, where the data are divided by what theory predicts, the correct simulation sits on 1 and the other on 1/3. Whenever theory gives a number, plot the ratio to it (or the difference in units of the standard error). A plot of the raw curve invites you to see what you expect.

## How precise must a check be?

A statistical check can only see errors larger than its own noise. For a quantity estimated as a variance from $M$ independent samples the relative standard error is $\sqrt{2/M}$, so a relative error $\epsilon$ in the code shows up at three standard errors only when

$$
\epsilon > 3\sqrt{\frac{2}{M}} \qquad\Longleftrightarrow\qquad M > \frac{18}{\epsilon^2} .
$$

```{code-cell} python
for eps in (0.1, 0.01, 0.0025):
    print(f"to see a {100 * eps:5.2f}% error in a variance at 3 standard errors: M > {18 / eps**2:,.0f} samples")
```

The last line is the `one_step_short` error, one part in 400. Statistics would need three million walkers to find it; the parity check needed one. This is the general pattern: use exact invariants wherever the model has them, and for everything else state how small an error your check could have detected. "Agrees with theory" always means "agrees to within $x$ percent".

## Asking well

The specification already contains most of what makes a request to an agent work. A few habits help with the rest.

- **Checks first.** Ask for the checking function before the simulation, and read it. It is short, and it is the part you must understand completely.
- **Ask for the table, not the plot.** "Report measured value, exact value, standard error and $z$-score for each check" leaves no room for "the results look reasonable".
- **Test away from special points.** Ask for every check at two or three parameter values, at least one of them without symmetry.
- **Make assumptions explicit.** Ask the agent to list the units, the random number generator, the boundary conditions and anything it chose that you did not specify.
- **One change at a time.** After a check passes, change one thing and run all checks again. A failure then has one possible cause.
- **Ask how it could be wrong.** "Name three ways this code could give a plausible but wrong answer, and say which check would catch each" is a question agents answer well.
- **Keep the specification with the code.** The next request starts from it, and so does the person who reads your work.

Two requests for the same task show the difference.

```text
Weak     Simulate a 1D random walk and plot the mean squared displacement.

Strong   Implement walk(n_steps, n_walkers, p, rng) as specified below. First write
         check_walk, which tests the six checks listed, and show it to me. Then write
         walk, run check_walk at p = 0.5 and p = 0.7 with 20000 walkers of 400 steps,
         and report the table. Do not change a check to make it pass; if one fails,
         tell me which and why.
```

The last sentence matters. An agent that is asked to make the checks pass can do so by weakening the checks.

## The same ladder for the rest of the course

Every simulation in this course has exact statements it must satisfy. The table lists the ones to reach for first; each lecture derives them.

| Simulation | Exact statements to check |
|:---|:---|
| [Random walks](../../1_stats/RandomWalk.md) and [diffusion](../../1_stats/Diffusion.md) | Mean and variance of the binomial distribution; Gaussian limit; $\langle x^2 \rangle = 2Dt$ per dimension |
| [Canonical ensemble](../../3_ensembles/nvt.md) | Equipartition, $\tfrac{1}{2} k_B T$ per quadratic term; heat capacity from energy fluctuations, $C_V = \mathrm{var}(E) / k_B T^2$ |
| [Monte Carlo of the Ising model](../../4_ising/02_MCMC.md) | Exact enumeration of a small lattice; the exact one-dimensional solution; the exact critical temperature in two dimensions |
| [Molecular dynamics](../../5_fluids/Intro2MD.md) | Energy conservation with an error that falls as $\Delta t^2$; conserved total momentum; the same trajectory backward when velocities are reversed |
| [Langevin dynamics](../../6_kinetics/01_langevin_fp.md) | Boltzmann distribution of positions; $\langle v^2 \rangle = k_B T / m$; $D = k_B T / m\gamma$ |
| [Free energies](../../5_fluids/free_energy.md) | The exact answer for harmonic wells; agreement of forward and reverse estimates |

## Takeaways

- A simulation is verified by statements with exact right-hand sides that are written **before** the code, and by nothing else.
- **You** supply those statements and decide what agreement means. The agent writes code and reports numbers.
- Climb the ladder: **exact invariants, known limits, error bars, scaling with its prefactor, independence, a second route**. Each rung catches errors the others miss.
- Report agreement as a **$z$-score**, and say how small an error the check could have seen.
- Divide by the prediction. A straight line is not a verification.

## Problems

1. **A specification of your own.** Write a one-card specification, in the format used above, for a random walk on the square lattice in two dimensions with four equally likely steps. Include at least one exact invariant, two statistical checks with their standard errors, and one check that would fail if the steps were taken along the diagonals. Then have an AI agent implement the checks and the walk, and report the table.

2. **Find the rung.** Without running them, say which rung of the ladder catches each of the two functions below, and which checks each would pass. Then run `check_walk` on both and compare with your prediction. If `check_walk` passes one of them, add the check that is missing from it and from the specification.

   ```python
   def walk_mystery_1(n_steps, n_walkers, p, rng):
       steps = np.where(rng.random((n_walkers, n_steps)) > p, 1, -1)
       return steps.sum(axis=1)

   def walk_mystery_2(n_steps, n_walkers, p, rng):
       steps = np.where(np.random.default_rng(0).random((n_walkers, n_steps)) < p, 1, -1)
       return steps.sum(axis=1)
   ```

3. **How many samples?** A diffusion coefficient is estimated from $\langle x^2 \rangle = 2Dt$ with $M$ independent walkers. (a) How many walkers are needed to detect a 1% error in $D$ at three standard errors? (b) You have 10,000 walkers and the measured $D$ is 2% below theory. Is that evidence of a bug? (c) Have an AI agent simulate it and verify your answer to (b) by repeating the measurement with 50 different seeds.

4. **A biased estimator.** The entropy of a fair six-sided die is $\ln 6$. Estimate it from $M$ rolls by inserting the observed frequencies into $-\sum_i f_i \ln f_i$ (see the [entropy lecture](../../1_stats/Entropy.md)). (a) Have an AI agent compute the average of this estimate over many repetitions for $M = 20, 50, 100, 500$. (b) The estimate is too low on average. Show from your data that the shortfall is close to $(K - 1) / 2M$ with $K = 6$ outcomes. (c) Which rung of the ladder would have caught a student who checked only at $M = 10^6$?

5. **Break it on purpose.** Give an AI agent the reference implementation and ask it to introduce one subtle error without telling you what it is. Find the error using only checks, without reading the code. Then swap roles: you introduce the error, and the agent must find it with checks of its own design. Which of you needed fewer checks, and why?
