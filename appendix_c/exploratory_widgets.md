Appendix C: Exploratory Widgets
=======================

Small simulations to play with. Each page has one toy model with all its knobs open, a few experiments to try, and what to look for in each. They run in the browser, so there is nothing to install and nothing to break: a run that blows up is part of the lesson, and **restart** brings it back.

### Molecular dynamics

- **[C1. Particles in a box](01_md_fluid.md).** Gas, liquid, droplet and crystal from one pair potential. Change the temperature, the density, the attraction, the heat bath and the time step.
- **[C2. A polymer chain](02_md_chain.md).** Coil, globule and stiff rod in three dimensions. Change the length, the stickiness of the beads, the stiffness, and pull on the ends.
- **[C3. Dynamics against Monte Carlo](03_md_vs_mc.md).** One energy landscape, two ways to sample it, side by side. Change the barrier crossing by temperature, friction and the size of the trial move.

### Monte Carlo

- **[C4. The Ising model](04_mc_ising.md).** Four kinds of moves, a field, both signs of the coupling. Measure the phase transition point by point, or trace a hysteresis loop.
- **[C5. Hard disks](05_mc_disks.md).** Freezing without any attraction. Compress a fluid, melt a crystal, make the disks sticky, and find the best size for a trial move.
- **[C6. A lattice protein](06_mc_protein.md).** A chain of hydrophobic and polar beads that folds. Quench it, anneal it, melt it, and mutate it by clicking on a bead.

### Widgets inside the lectures

The lectures have simpler widgets, each built around one idea. This is where to find them.

| Lecture | Widget | What to explore |
|---|---|---|
| [1.1 Probability theory](../1_stats/Probabilities_Counting.md) | a screening test on 1000 people | how rare a disease has to be before most positive tests are false |
| [1.1 Probability theory](../1_stats/Probabilities_Counting.md) | atoms in two halves of a box | how the fluctuations shrink as the number of atoms grows |
| [1.2 Random variables](../1_stats/Random_Variables.md) | receptors that bind and release | binomial, Poisson and exponential numbers from one experiment |
| [1.3 Random walks](../1_stats/RandomWalk.md) | sums of random numbers | how fast a sum forgets where it came from |
| [1.3 Random walks](../1_stats/RandomWalk.md) | walkers that spread | why the kind of step does not matter |
| [1.4 Entropy](../1_stats/Entropy.md) | a loaded die | the least biased guess for a given average |
| [2.1 Thermodynamics](../2_thermo/01_Thermo.md) | adiabats of a gas | which states can be reached without heat |
| [2.1 Thermodynamics](../2_thermo/01_Thermo.md) | a piston | heat, work and entropy for three ways of doubling a gas's volume |
| [2.2 Free energies](../2_thermo/02_FreeEnergies.md) | mixing | two gases mix once the partition opens, driven by entropy alone |
| [2.2 Free energies](../2_thermo/02_FreeEnergies.md) | pulling on a molecule | a fast pull costs more work than a slow one, never less than $\Delta F$ |
| [2.2 Free energies](../2_thermo/02_FreeEnergies.md) | tangents of a curve | the Legendre transform, drawn |
| [2.3 Using the potentials](../2_thermo/03_Potentials.md) | a reaction running downhill | where a reaction stops, and why |
| [3.1 The Boltzmann distribution](../3_ensembles/nve.md) | two solids that share energy | why the most likely split has equal temperatures |
| [3.2 Partition function](../3_ensembles/nvt.md) and [3.3 Gases](../3_ensembles/gases.md) | populations of energy levels | which levels are occupied at a given temperature |
| [3.4 Open systems](../3_ensembles/npt.md) | molecules on a surface | adsorption, and condensation once they attract |
| [3.5 Binding](../3_ensembles/binding.md) | the MWC model | where cooperativity comes from |
| [4.1 The Ising model](../4_ising/00_phase_transitions.md) and [4.3 Metropolis](../4_ising/02_MCMC.md) | a live Ising lattice | domains, the critical point, a small field |
| [4.2 Monte Carlo](../4_ising/01_MC.md) | pebbles thrown at a circle | how the error falls with the number of throws |
| [4.4 Mean-field theory](../4_ising/03_MF.md) | the self-consistency equation | how two new solutions appear below the critical temperature |
| [4.5 Polymers](../4_ising/04_polymers.md) and [B3 Condensates](../appendix_b/03_condensates.md) | the Flory-Huggins free energy | when a polymer solution separates, and into what |
| [5.1 Interacting gases](../5_fluids/01_virial.md) | the second virial coefficient | when attraction and repulsion cancel |
| [5.2 Liquids](../5_fluids/02_liquids.md) and [5.5 Simulating a fluid](../5_fluids/05_lj_fluid.md) | a Lennard-Jones fluid | the structure of gas, liquid and crystal |
| [5.3 Electrolytes](../5_fluids/03_electrolytes.md) | the cloud around an ion | how salt screens a charge |
| [5.4 Molecular dynamics](../5_fluids/04_MD.md) | Euler against Verlet | why one integrator keeps the energy and the other does not |
| [5.4 Molecular dynamics](../5_fluids/04_MD.md) and [6.4 Reaction rates](../6_kinetics/04_rates.md) | a particle in a double well | hops between two states |
| [5.6 Free-energy differences](../5_fluids/06_free_energy.md) | two wells that overlap | when perturbation theory fails |
| [6.1 Brownian motion](../6_kinetics/01_langevin.md) | a Brownian particle | from free flight to diffusion |
| [6.2 Fokker-Planck](../6_kinetics/02_fokker_planck.md) | an ensemble that relaxes | the approach to the Boltzmann distribution |
| [6.3 Linear response](../6_kinetics/03_linear_response.md) | a relaxation and a fluctuation | that the two decay in the same way |
| [6.5 Master equations](../6_kinetics/05_master_equations.md) | a gene that makes protein in bursts | noise in gene expression |
| [6.6 Fluctuation theorems](../6_kinetics/06_fluctuation_theorems.md) | a trap that is dragged | free energies from work done out of equilibrium |
| [B1 Quantum statistics](../appendix_b/01_quantum_stat.md) | bosons and fermions | how many particles a level holds |
| [B2 Renormalization group](../appendix_b/02_RG.md) | block spins | what a critical lattice looks like from farther away |
