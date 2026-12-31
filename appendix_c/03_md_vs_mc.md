# C3. Dynamics against Monte Carlo

The same energy landscape sampled twice: on the left by Langevin dynamics, on the right by Metropolis Monte Carlo. Both get the same number of steps, and both must end at the same Boltzmann distribution.

```{anywidget} ../widgets/lab_md_vs_mc.mjs
{"land": "wells", "T": 0.3, "gamma": 1, "delta": 0.4}
```

### Knobs

| knob | what it does |
|:--|:--|
| temperature $T$ | in units of the barrier of the two wells |
| friction $\gamma$ | of the dynamics; Monte Carlo does not know about it |
| largest move $\delta$ | of Monte Carlo; the dynamics does not know about it |
| landscape | two wells, the three basins of Müller and Brown, a rough bowl, or two rooms joined by a neck |
| walkers | one particle to follow, or a hundred for good averages |

### Experiments

**1. Same answer, different roads.** Choose 100 walkers and let both run on the two wells.

:::{admonition} **What to look for**
:class: dropdown
All walkers start in the left well. The two histograms come down on the exact curve, but not at the same speed. The trace on the right shows why: the dynamics rattles in a well and crosses now and then, and Monte Carlo jumps about without inertia. The distribution at the end depends only on the landscape and on $T$.
:::

**2. Get trapped.** Press **trapped** and watch one walker at $T = 0.12$.

:::{admonition} **What to look for**
:class: dropdown
The barrier is more than eight times the thermal energy, and neither method crosses it often. The share on the left stays wrong for a long time, although each histogram looks smooth. A smooth histogram is no proof that the sampling is complete. The two methods fail for the same reason here, since both move in small steps.
:::

**3. Tune each method.** At $T = 0.2$ with 100 walkers, vary the friction from 1 to 20 and the move from 0.05 to 4, and count the crossings.

:::{admonition} **What to look for**
:class: dropdown
More friction slows the dynamics down, in the way Kramers predicted ([Lecture 6.4](../6_kinetics/04_rates.md)). For Monte Carlo there is a best move. Small ones are nearly always accepted and lead nowhere. At $\delta \approx 2$, the distance between the wells, only one move in twenty is accepted and yet the walkers cross most often: a trial move can land in the other well without ever visiting the barrier. This is a freedom that dynamics does not have. It works because someone who knew the landscape chose the move, and with many atoms such moves are hard to find.
:::

**4. A barrier made of entropy.** Choose the narrow neck with 100 walkers, and compare the crossings at $T = 0.3$ and $T = 1.2$. Do the same with the two wells.

:::{admonition} **What to look for**
:class: dropdown
In the two wells the crossings become more than ten times as frequent. Through the neck they hardly double. There is no energy to climb along the axis, only a narrow passage to find, and heat does not help with that. A rate that barely depends on temperature is the mark of an entropic barrier.
:::

### Under the hood

The dynamics uses the BAOAB integrator of [Lecture 5.4](../5_fluids/04_MD.md) with unit mass. Monte Carlo draws a trial point in a square of half-width $\delta$ and accepts it with probability $\min(1, e^{-\Delta U/T})$. The exact curve is an integral over a grid. A crossing is counted when a walker is clearly on the other side, 0.3 past the dividing line.

:::{seealso}
[Lecture 4.3](../4_ising/02_MCMC.md) on Metropolis Monte Carlo, [Lecture 5.4](../5_fluids/04_MD.md) on dynamics, and [Lecture 6.4](../6_kinetics/04_rates.md) on rates.
:::
