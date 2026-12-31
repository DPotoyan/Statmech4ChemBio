# C2. A Polymer Chain

One chain of beads on springs, shaken by a solvent at temperature $T$. Depending on how the beads feel about each other it is a loose coil, a compact globule or a stiff rod.

```{anywidget} ../widgets/lab_md_chain.mjs
{"N": 60, "e": 0, "kappa": 0, "f": 0}
```

### Knobs

| knob | what it does |
|:--|:--|
| beads $N$ | the length of the chain |
| attraction $\varepsilon/k_BT$ | how much two beads gain by touching: a poor solvent has a large value |
| stiffness $\kappa/k_BT$ | the cost of a bend; it is also the persistence length, in bonds |
| pulling force $f$ | pulls the two ends apart, in units of $k_BT$ per bond length |
| beads | solid beads cannot overlap; the others are an ideal chain |

### Experiments

**1. Ideal against real.** Press **ideal chain**, wait for the lower plot to settle, and then press **good solvent**.

:::{admonition} **What to look for**
:class: dropdown
The ideal chain lies on the dashed line, with the slope $\tfrac12$ of a random walk. The real chain is steeper, close to $0.6$, because it cannot cross itself. At 60 beads it is already nearly twice as large.
:::

**2. Collapse.** In the good solvent, raise the attraction in steps of 0.25 and write down $R_g$ each time.

:::{admonition} **What to look for**
:class: dropdown
For 60 beads $R_g$ falls from about 6 to about 2, and most of the change happens between 0.25 and 0.75. The number of contacts jumps in the same range. In the lower plot the curve of the globule goes flat: two beads far apart along the chain are no farther apart in space than two that are close. Between coil and globule there is an attraction at which the chain follows the dashed line again, the theta point ([Appendix B3](../appendix_b/03_condensates.md)).
:::

**3. Stiffen it.** Start from **ideal chain** and raise $\kappa$ to 20.

:::{admonition} **What to look for**
:class: dropdown
Over fewer bonds than the persistence length the chain is straight, and the lower plot has slope 1. Over many more it bends back to slope $\tfrac12$. A chain of 60 beads with $\kappa = 20$ is three persistence lengths long, about like 450 base pairs of DNA, whose persistence length is 50 nm.
:::

**4. Pull on a globule.** Press **pull a globule** and vary the force.

:::{admonition} **What to look for**
:class: dropdown
With $f = 6$ the globule holds for a moment, then unravels, and the chain ends up at more than 80% of its full length. With $f = 3$ it hardly changes shape. In between, both states can last for a long time, and which one is seen depends on where the chain came from: lower the force from 6 to 4 and the stretched chain takes its time to fold up. The chain behaves like a two-state system under force. What it costs to pull a chain slowly or fast is the subject of [Lecture 2.2](../2_thermo/02_FreeEnergies.md).
:::

### Under the hood

The bonds are stiff springs of unit length. Beads that are not neighbors along the chain repel at contact and attract out to $2.5$ diameters with a depth $\varepsilon$. The dashed line is exact for the ideal chain, for any stiffness: $\langle R^2\rangle = \sum_{i,j}\langle\mathbf b_i\cdot\mathbf b_j\rangle$ with $\langle\cos\theta\rangle = \coth\kappa - 1/\kappa$ at each joint. Friction and noise come from a Langevin thermostat. The solvent has no flow, so the shapes are right and the speeds are not.

:::{seealso}
[Lecture 1.3](../1_stats/RandomWalk.md) on random walks, [Lecture 4.5](../4_ising/04_polymers.md) on solutions of many chains, and [Appendix B3](../appendix_b/03_condensates.md) on collapse and condensates.
:::
