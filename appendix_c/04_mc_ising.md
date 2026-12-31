# C4. The Ising Model

Spins on a lattice, each of which wants to agree with its neighbors. The model is fixed, but there are several ways to move through its states, and they differ a great deal in speed and in what they conserve.

```{anywidget} ../widgets/lab_mc_ising.mjs
{"L": 64, "T": 2.27}
```

### Knobs

| knob | what it does |
|:--|:--|
| temperature $T$ | in units of $J/k_B$; the critical point is at $T_c = 2.269$ |
| field $h$ | favors up spins when it is positive |
| spins up at the start | the composition, which the **swap** move never changes |
| move | **Metropolis** and **heat bath** flip one spin, **cluster** flips a whole domain (Wolff), **swap** exchanges two neighbors (Kawasaki) |
| coupling | $J = +1$ favors equal neighbors, $J = -1$ opposite ones |

### Experiments

**1. Measure the phase transition.** Press **scan T** and watch one dot appear for each temperature. Do it again with $L = 32$ and $L = 128$, and look at the plot **energy** too.

:::{admonition} **What to look for**
:class: dropdown
Far from $T_c$ the dots sit on the exact curve of the infinite lattice. Near $T_c$ they do not: a finite lattice has no sharp transition, and the step is rounder for a smaller one. The scatter is also largest there, because the fluctuations are slow. The energy has no jump, only its steepest slope at $T_c$.
:::

**2. Race the algorithms at the critical point.** Press **critical point**, which uses the cluster move, and compare the trace of the magnetization with that of **Metropolis**.

:::{admonition} **What to look for**
:class: dropdown
With cluster moves the magnetization changes sign again and again. With single flips it wanders, and takes hundreds of sweeps to go anywhere. This is critical slowing down. The averages are the same in the long run, and only one of the two gets there while you watch ([Lecture 4.3](../4_ising/02_MCMC.md)).
:::

**3. Quench.** Press **quench**: a random lattice is suddenly at $T = 1.2$.

:::{admonition} **What to look for**
:class: dropdown
Domains form at once and then grow slowly, by moving their curved walls. Sometimes the run ends in one uniform domain. Sometimes it gets stuck with a straight stripe across the box, whose flat walls have no reason to move. Press restart a few times and count.
:::

**4. Oil and water.** Press **oil and water**. The move is now a swap, so the 35% of up spins stay 35%.

:::{admonition} **What to look for**
:class: dropdown
The magnetization is a flat line, because it cannot change. The lattice separates into drops that merge and coarsen, much more slowly than after a quench with flips, since material has to diffuse from drop to drop. Read the up spins as molecules of one kind, and this is the lattice model of [Lecture 4.5](../4_ising/04_polymers.md) for chains of length one. Raise $T$ and the drops dissolve.
:::

**5. Hysteresis.** Press **sweep the field**. Then change the temperature and sweep again.

:::{admonition} **What to look for**
:class: dropdown
Below $T_c$ the magnetization keeps its sign after the field has changed sign, until a droplet of the right phase grows large enough to take over. The loop is wider at lower temperature. It is not an equilibrium curve: a slower sweep would give a narrower loop.
:::

**6. Change the sign of the coupling.** Press **antiferromagnet**, then turn on the field.

:::{admonition} **What to look for**
:class: dropdown
The ordered state is now a checkerboard, and the plot shows the staggered magnetization, which counts the two sublattices with opposite signs. Without a field it has the same transition at the same $T_c$. A uniform field works on both sublattices alike and can no longer choose between the two ordered states, so the order survives a moderate field.
:::

### Under the hood

$H = -J\sum_{\langle ij\rangle}s_is_j - h\sum_i s_i$ on a square lattice with periodic boundaries. All four moves obey detailed balance for the same Boltzmann distribution, with the magnetization held fixed in the case of the swap. The exact curves are those of Onsager and Yang for the infinite lattice at $h = 0$. A dot is the average over one run, after 50 sweeps of equilibration, which close to $T_c$ are not always enough.

:::{seealso}
[Lecture 4.1](../4_ising/00_phase_transitions.md) on the transition, [Lecture 4.3](../4_ising/02_MCMC.md) on the algorithms, [Lecture 4.4](../4_ising/03_MF.md) on mean-field theory, and [Appendix B2](../appendix_b/02_RG.md) on the critical point.
:::
