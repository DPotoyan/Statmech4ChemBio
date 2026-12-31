Appendix B: Inference and Machine Learning
=======================

Statistical mechanics starts from an energy function and asks what configurations it produces. Inference and machine learning run the same mathematics in the other direction: they start from data and ask what distribution produced it. In this appendix every tool of the course reappears under a second name.

The nine lectures are optional and are not on the calendar. Each has the form of a core lecture, with notes, a slide deck and eight problems, and each can be read after Modules 1 to 6. They are written to be read in order, and every one names the earlier lectures it leans on.

- **[B1. Bayesian inference and maximum entropy](01_bayes_maxent.md).** The posterior as a Boltzmann distribution, the evidence as a partition function, and maximum entropy as the principle behind the ensembles.
- **[B2. Hopfield networks: memories as energy minima](02_hopfield.md).** Ising models whose couplings are written down from the patterns to be stored.
- **[B3. Boltzmann machines: learning the couplings from data](03_boltzmann_machines.md).** The inverse of the Hopfield problem: couplings fitted to samples, with hidden units for what pair couplings cannot express.
- **[B4. Protein sequences: Potts models and direct coupling analysis](04_potts_dca.md).** The inverse problem on real data, where the couplings learned from the sequences of a protein family locate the contacts of its three-dimensional structure.
- **[B5. Variational free energy and variational inference](05_variational.md).** The inequality behind mean-field theory is the one behind approximate inference.
- **[B6. Learning energy functions: coarse-graining and machine-learned potentials](06_coarse_graining.md).** A coarse-grained potential is a free energy, found by matching forces or distributions, and a machine-learned potential is a regression of quantum energies and forces.
- **[B7. Markov state models and maximum caliber](07_markov_models.md).** A master equation estimated from many short trajectories gives relaxation times, equilibrium populations and committors, and maximum entropy over paths gives the least biased dynamics.
- **[B8. Normalizing flows and Boltzmann generators](08_normalizing_flows.md).** An invertible map turns Gaussian noise into Boltzmann samples with a density that is known exactly, trained by the variational free energy, by example, or by flow matching.
- **[B9. Diffusion models](09_diffusion_models.md).** Data relax into Gaussian noise, Langevin dynamics with a learned score runs the relaxation backward, and the models that generate molecular structures this way sample the distribution of their training data.
