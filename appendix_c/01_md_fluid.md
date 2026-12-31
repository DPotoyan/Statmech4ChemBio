# C1. Particles in a Box

Newton's equations for a hundred particles that repel at short distance and attract a little farther out. That is enough for a gas, a liquid, a droplet and a crystal.

```{anywidget} ../widgets/lab_md_fluid.mjs
{"T": 0.4, "n": 0.3, "N": 144}
```

### Knobs

| knob | what it does |
|:--|:--|
| temperature $T$ | the temperature of the heat bath, in units of $\varepsilon/k_B$ |
| density $n$ | particles per area $\sigma^2$; a perfect crystal at the potential minimum has $n = 0.92$ |
| attraction $a$ | 1 is the Lennard-Jones potential, 0 leaves only the repulsive core |
| friction $\gamma$ | how strongly the bath holds the temperature; at 0 the box is isolated |
| time step $\Delta t$ | the interval between two force evaluations, in units of $\tau = \sigma\sqrt{m/\varepsilon}$ |

### Experiments

**1. Evaporate a droplet.** Press **droplet** and let the clusters merge for a while. Then raise the temperature slowly to 1.

:::{admonition} **What to look for**
:class: dropdown
Below $T \approx 0.45$ a dense phase and a dilute one share the box. Above it the clusters dissolve, and $g(r)$ comes close to the dilute-gas curve $e^{-\beta u(r)}$. In the droplets $g(r)$ has a second and a third peak, which the dilute curve does not have: they are the neighbors of neighbors.
:::

**2. Take away the attraction.** Start from **droplet** and set $a = 0$. Then press **liquid** and set $a = 0$ again.

:::{admonition} **What to look for**
:class: dropdown
The droplet flies apart: without attraction there is nothing to hold it together, at any temperature. The dense liquid hardly notices, and its $g(r)$ keeps its shape. The repulsive cores decide how a dense liquid is packed, and the attraction mostly supplies the pressure that keeps it together ([Lecture 5.2](../5_fluids/02_liquids.md)).
:::

**3. Cut the box off from the bath.** Press **isolated**. The particles start with velocities for $T = 0.5$. What temperature do they settle at?

:::{admonition} **What to look for**
:class: dropdown
The total energy is flat and the temperature falls below 0.4. The run starts from a perfect lattice, which has a low potential energy. As the lattice melts, the potential energy rises, and at constant total energy the kinetic energy has to pay. The temperature is now a result of the run and not a setting, and the temperature knob does nothing. Choose the plot **speeds**: the Maxwell-Boltzmann distribution is there without any bath.
:::

**4. Break the integrator.** Stay in the isolated box and raise $\Delta t$ in small steps from 0.005 to 0.04.

:::{admonition} **What to look for**
:class: dropdown
Up to about 0.02 the energy keeps its value, with small wiggles. Then it starts to drift, and near 0.04 the run blows up after a few time units: two particles travel into each other's cores between two force evaluations, and the next force throws them out of the box. A heat bath hides the drift, which is why the time step should be tested with the bath turned off ([Lecture 5.4](../5_fluids/04_MD.md)).
:::

**5. Measure diffusion.** Choose the plot **displacement** and compare **gas**, **liquid** and **crystal**.

:::{admonition} **What to look for**
:class: dropdown
At short times every curve follows free flight, $\langle\Delta r^2\rangle = 2Tt^2$. In the gas it stays there for a long time. In the liquid it bends over to a slope of one, which is diffusion. In the crystal it stops: the particles rattle around their sites and go nowhere.
:::

### Under the hood

The pair potential is $u(r) = 4\varepsilon[(\sigma/r)^{12} - (\sigma/r)^6]$, split at its minimum into a repulsive core and a tail that is multiplied by $a$, and cut at $2.5\,\sigma$. The box is periodic. The integrator is BAOAB Langevin dynamics, which becomes velocity Verlet at $\gamma = 0$. The model is two-dimensional, so its phase diagram is not that of argon: the critical temperature is less than half of the one in three dimensions.

:::{seealso}
[Lecture 5.4](../5_fluids/04_MD.md) derives the integrator, [Lecture 5.5](../5_fluids/05_lj_fluid.md) runs the same model in three dimensions, and [C5](05_mc_disks.md) samples a similar fluid with Monte Carlo.
:::
