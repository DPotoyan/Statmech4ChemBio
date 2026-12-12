Inference and Machine Learning
=======================

Statistical mechanics starts from an energy function and asks what configurations it produces. Inference and machine learning run the same mathematics in the other direction: they start from data and ask what distribution produced it. In this last module every tool of the course reappears under a second name.

- **Bayesian inference and maximum entropy**: the posterior as a Boltzmann distribution, the evidence as a partition function, and maximum entropy as the principle behind the ensembles.
- **Hopfield networks and Boltzmann machines**: Ising models whose couplings are learned from data, with memories as energy minima.
- **Variational free energy and variational inference**: the inequality behind mean-field theory is the one behind approximate inference.
- **Diffusion models and Boltzmann generators**: Langevin dynamics run backward in time turns noise into data, and learned maps turn noise into Boltzmann samples.

The tutorials for this module are [coin, Bayes and maximum likelihood](../labs/np-lab/coin_bayes.ipynb) and [change of variables with automatic differentiation](../labs/rw-lab/change_rv_jax.ipynb).
