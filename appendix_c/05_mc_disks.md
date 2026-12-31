# C5. Hard Disks

Coins on a table that is being made smaller. The disks have no energy at all, only the rule that they cannot overlap, and still they freeze.

```{anywidget} ../widgets/lab_mc_disks.mjs
{"eta": 0.62, "delta": 0.15, "e": 0, "N": 144}
```

### Knobs

| knob | what it does |
|:--|:--|
| packing fraction $\eta$ | the share of the area that the disks cover; the densest packing has $\eta = 0.907$ |
| largest move $\delta$ | the size of a trial move, in disk diameters |
| stickiness $\varepsilon/k_BT$ | an attraction between disks closer than 1.2 diameters |

### Experiments

**1. Freeze a fluid.** From **dense fluid**, raise $\eta$ in steps of 0.02 and watch the sixfold order.

:::{admonition} **What to look for**
:class: dropdown
Up to about 0.68 the order stays low. A little above 0.70 it climbs, and the disks line up in rows. No attraction pulls them together. The ordered arrangement leaves each disk more room to rattle than a random one at the same density does, so it has the larger entropy. Temperature plays no role: with no energy in the problem, only $\eta$ matters.
:::

**2. Melt a crystal.** Press **crystal**, then **melt it**.

:::{admonition} **What to look for**
:class: dropdown
At $\eta = 0.76$ the lattice is stable, although every disk moves. When the box opens to 0.62 the rows dissolve, and the peaks of $g(r)$ beyond the second one fade. Compress it again and the order returns more slowly than it left, often with defects.
:::

**3. Find the best move.** Press **scan δ**.

:::{admonition} **What to look for**
:class: dropdown
Tiny moves are nearly always accepted and lead nowhere. Huge moves are nearly always rejected. In between, near $\delta = 0.3$, there is a broad maximum of the distance covered. Only about one move in five is accepted there, so a high acceptance rate is not a goal in itself. Repeat the scan at $\eta = 0.3$: now the largest moves win, because there is so much free space that a disk can often land in an empty spot far away.
:::

**4. Read the pressure off the picture.** Choose the plot **structure g(r)** and compare the pressure in the caption with the estimate $p/nk_BT = (1 + \eta^2/8)/(1-\eta)^2$ at $\eta = 0.2$, $0.4$ and $0.6$.

:::{admonition} **What to look for**
:class: dropdown
The estimate gives 1.6, 2.8 and 6.5. The caption should agree within a few percent after some seconds. Only the value of $g(r)$ at contact enters, because hard disks push on each other only when they touch.
:::

**5. Make them sticky.** Press **sticky gel**, and then vary the stickiness between 0 and 5 at $\eta = 0.25$.

:::{admonition} **What to look for**
:class: dropdown
Up to about 2 the disks form short-lived pairs and triplets. At 4 they build clusters that branch and hardly rearrange, because a disk with three neighbors would have to break three bonds at once. The state on the screen is then not the equilibrium one, which would be a single compact cluster. Proteins with sticky patches and colloids with short-ranged attraction form gels in this way.
:::

### Under the hood

One move shifts one disk by a random vector and is rejected if it creates an overlap. With stickiness, the change in energy enters through the Metropolis rule. To compress, the box shrinks after each sweep as far as the closest pair allows, so a dense target takes a while to reach. The pressure comes from the contact value, $p/nk_BT = 1 + 2\eta\,g(\sigma^+)$.

:::{seealso}
[Lecture 5.1](../5_fluids/01_virial.md) on hard spheres and the virial expansion, [Lecture 5.2](../5_fluids/02_liquids.md) on $g(r)$ and freezing, and [Lecture 4.3](../4_ising/02_MCMC.md) on the acceptance rate. The freezing of hard spheres was one of the first discoveries made on a computer (Wood and Jacobson, and Alder and Wainwright, *J. Chem. Phys.* **27**, 1207 and 1208, 1957).
:::
