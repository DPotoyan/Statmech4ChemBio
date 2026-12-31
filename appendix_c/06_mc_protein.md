# C6. A Lattice Protein

A chain on a square grid with two kinds of beads. Red ones are hydrophobic (H) and gain energy when they touch. White ones are polar (P) and do not care. This is the HP model of Lau and Dill, the simplest model with a sequence, a native state and a folding transition.

```{anywidget} ../widgets/lab_mc_protein.mjs
{"seq": "20", "T": 0.5}
```

### Knobs

| knob | what it does |
|:--|:--|
| temperature $T$ | in units of one H–H contact |
| moves per frame | the speed of the simulation |
| chain | four benchmark sequences, whose lowest energies are known |
| click on a bead | turns H into P and back: a mutation |

### Experiments

**1. Fold it.** Let the chain of 20 run at $T = 0.5$ and wait for the first native state. How long does it take at $T = 0.3$, and at $T = 1$?

:::{admonition} **What to look for**
:class: dropdown
There is a best temperature for folding, between 0.4 and 0.5. When it is hot, the chain rarely becomes compact. When it is cold, it collapses at once into a wrong shape and has to break contacts to get out again. The native state of this chain has nine contacts and a core of red beads.
:::

**2. Quench against anneal.** Press **quench** a few times and note the final energy. Then press **anneal**.

:::{admonition} **What to look for**
:class: dropdown
A sudden drop to $T = 0.15$ usually ends in a trap, one or more contacts short of the native state. Slow cooling does better, though not every time. With 36 beads the native energy of $-14$ is hard to reach either way. This is the problem of protein structure prediction in its smallest form: the energy function is known exactly, and the search is still hard.
:::

**3. Melt it.** Choose the plot **melting curve** and press **anneal**. One dot appears for each temperature on the way down.

:::{admonition} **What to look for**
:class: dropdown
The mean energy rises in an S-shape between $T \approx 0.3$ and $0.7$. The steepest part is where the heat capacity peaks. The transition is broad because the chain is short. If the dots level off above the lowest energy at low $T$, the chain was trapped, and the curve is not an equilibrium one there. Choose **energies visited** and see whether the histogram at the midpoint has two peaks or one.
:::

**4. Mutate it.** Anneal the chain of 20, then click on a red bead in the core. Do the same with one at the surface.

:::{admonition} **What to look for**
:class: dropdown
A mutation in the core costs several contacts at once and may leave no single best structure. One at the surface changes little. Turning a white bead red can also be harmful: it lowers the energy of many wrong shapes, so that the native one no longer stands out.
:::

### Under the hood

The energy is minus the number of H–H pairs on neighboring sites that are not neighbors along the chain. Four in five moves are local (an end turns, a corner flips, a crankshaft rotates), and one in five pivots a whole arm of the chain. The moves are not a model of how a protein moves in time, so the number of moves is not a folding time.

The benchmark sequences are from Unger and Moult, *J. Mol. Biol.* **231**, 75 (1993), and the model from Lau and Dill, *Macromolecules* **22**, 3986 (1989).

:::{seealso}
[Lecture 3.5](../3_ensembles/binding.md) on folding as a two-state equilibrium, [Lecture 4.3](../4_ising/02_MCMC.md) on Metropolis moves, and [C2](02_md_chain.md) for a chain off the lattice.
:::
