Inference and Machine Learning (optional)
=======================

Statistical mechanics starts from an energy function and asks what configurations it produces. Inference and machine learning run the same mathematics in the other direction: they start from data and ask what distribution produced it. In this last module every tool of the course reappears under a second name. The module is optional: its lectures are not part of the core sequence, and each can be read on its own after Modules 1 to 6.

- **Bayesian inference and maximum entropy**: the posterior as a Boltzmann distribution, the evidence as a partition function, and maximum entropy as the principle behind the ensembles.
- **Hopfield networks**: Ising models whose couplings are written down from patterns, with memories as energy minima.
- **Boltzmann machines**: Ising models whose couplings are learned from data, with hidden units for what pair couplings cannot express.
- **Protein sequences: Potts models and DCA**: the inverse problem on real data, where the couplings learned from the sequences of a protein family locate the contacts of its three-dimensional structure.
- **Variational free energy and variational inference**: the inequality behind mean-field theory is the one behind approximate inference.
- **Learning energy functions**: a coarse-grained potential is a free energy, found by matching forces or distributions, and a machine-learned potential is a regression of quantum energies and forces.
- **Markov state models and maximum caliber**: a master equation estimated from many short trajectories gives relaxation times, equilibrium populations and committors, and maximum entropy over paths gives the least biased dynamics.
- **Normalizing flows and Boltzmann generators**: an invertible map turns Gaussian noise into Boltzmann samples with a density that is known exactly, trained by the variational free energy, by example, or by flow matching.
- **Diffusion models**: data relax into Gaussian noise, Langevin dynamics with a learned score runs the relaxation backward, and the models that generate molecular structures this way sample the distribution of their training data.
