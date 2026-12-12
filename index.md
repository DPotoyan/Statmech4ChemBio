---
title: Statistical Mechanics for Chemistry and Biology
site:
  hide_outline: true
  hide_toc: false
  hide_title_block: false
---

<div style="text-align: center">

```{figure} logo.jpg
:width: 35%
:align: center
```


### Spring 2027 schedule

Each row is one module: the lecture notes, the slide deck for each lecture, and the tutorials that go with it. Assignments will be added here.

| Module | Notes | Slides | Tutorials | Assignments |
|---|---|---|---|---|
| **1. Probability and statistics** | [Probability theory](1_stats/Probabilities_Counting.md) · [Random variables](1_stats/Random_Variables.md) · [Random walk](1_stats/RandomWalk.md) · [Diffusion](1_stats/Diffusion.md) · [Entropy and information](1_stats/Entropy.md) | [1.1](https://dpotoyan.github.io/Statmech4ChemBio/slides/1_stats/Probabilities_Counting.html) · [1.2](https://dpotoyan.github.io/Statmech4ChemBio/slides/1_stats/Random_Variables.html) · [1.3](https://dpotoyan.github.io/Statmech4ChemBio/slides/1_stats/RandomWalk.html) · [1.4](https://dpotoyan.github.io/Statmech4ChemBio/slides/1_stats/Diffusion.html) · [1.5](https://dpotoyan.github.io/Statmech4ChemBio/slides/1_stats/Entropy.html) | [Simulating with an AI agent](labs/agent-lab/specify_verify.md) · [Random walks](labs/rw-lab/intro.md) · self-study: [Python](labs/py-lab/intro.md), [NumPy](labs/np-lab/intro.md) | |
| **2. Thermodynamics** | [Review of thermodynamics](2_thermo/01_Thermo.md) · [Thermodynamic potentials](2_thermo/02_FreeEnergies.md) | [2.1](https://dpotoyan.github.io/Statmech4ChemBio/slides/2_thermo/01_Thermo.html) · [2.2](https://dpotoyan.github.io/Statmech4ChemBio/slides/2_thermo/02_FreeEnergies.html) | | |
| **3. Ensembles** | [Statistical ensembles](3_ensembles/nve.md) · [Ensembles in phase space](3_ensembles/nvt.md) · [Open systems](3_ensembles/npt.md) · [Quantum statistics](3_ensembles/quantum_stat.md) · [Binding and cooperativity](3_ensembles/binding.md) · [Summary of ensembles](3_ensembles/ensemble_overview.md) | [3.1](https://dpotoyan.github.io/Statmech4ChemBio/slides/3_ensembles/nve.html) · [3.2](https://dpotoyan.github.io/Statmech4ChemBio/slides/3_ensembles/nvt.html) · [3.3](https://dpotoyan.github.io/Statmech4ChemBio/slides/3_ensembles/npt.html) · [3.4](https://dpotoyan.github.io/Statmech4ChemBio/slides/3_ensembles/quantum_stat.html) · [3.5](https://dpotoyan.github.io/Statmech4ChemBio/slides/3_ensembles/binding.html) | [Application of ensembles](labs/lab4/intro.md) | |
| **4. Phase transitions and Ising models** | [Phase transitions](4_ising/00_phase_transitions.md) · [Monte Carlo](4_ising/01_MC.md) · [Ising models and Metropolis](4_ising/02_MCMC.md) · [Mean field](4_ising/03_MF.md) · [The renormalization group](4_ising/04_RG.md) · [Polymers and biomolecular condensates](4_ising/05_condensates.md) | [4.1](https://dpotoyan.github.io/Statmech4ChemBio/slides/4_ising/00_phase_transitions.html) · [4.2](https://dpotoyan.github.io/Statmech4ChemBio/slides/4_ising/01_MC.html) · [4.3](https://dpotoyan.github.io/Statmech4ChemBio/slides/4_ising/02_MCMC.html) · [4.4](https://dpotoyan.github.io/Statmech4ChemBio/slides/4_ising/03_MF.html) · [4.5](https://dpotoyan.github.io/Statmech4ChemBio/slides/4_ising/04_RG.html) · [4.6](https://dpotoyan.github.io/Statmech4ChemBio/slides/4_ising/05_condensates.html) | [Simulating Ising models](labs/lab5/intro.md) | |
| **5. Fluids and molecular dynamics** | [Statistical mechanics of fluids](5_fluids/Intro2Fluids.md) · [Molecular dynamics](5_fluids/Intro2MD.md) · [MD and MC simulations of fluids](5_fluids/md_lj.md) · [Free energy calculations and enhanced sampling](5_fluids/free_energy.md) | [5.1](https://dpotoyan.github.io/Statmech4ChemBio/slides/5_fluids/Intro2Fluids.html) · [5.2](https://dpotoyan.github.io/Statmech4ChemBio/slides/5_fluids/Intro2MD.html) · [5.3](https://dpotoyan.github.io/Statmech4ChemBio/slides/5_fluids/md_lj.html) · [5.4](https://dpotoyan.github.io/Statmech4ChemBio/slides/5_fluids/free_energy.html) | [Simulating fluids](labs/lab6/intro.md) · [Enhanced sampling](labs/lab5/enhance-sampling.ipynb) | |
| **6. Dynamics and non-equilibrium** | [Langevin and Fokker–Planck equations](6_kinetics/01_langevin_fp.md) · [Time correlation functions and linear response](6_kinetics/02_linear_response.md) · [Reaction rates](6_kinetics/03_rates.md) · [Fluctuation theorems and entropy production](6_kinetics/04_fluctuation_theorems.md) | [6.1](https://dpotoyan.github.io/Statmech4ChemBio/slides/6_kinetics/01_langevin_fp.html) · [6.2](https://dpotoyan.github.io/Statmech4ChemBio/slides/6_kinetics/02_linear_response.html) · [6.3](https://dpotoyan.github.io/Statmech4ChemBio/slides/6_kinetics/03_rates.html) · [6.4](https://dpotoyan.github.io/Statmech4ChemBio/slides/6_kinetics/04_fluctuation_theorems.html) | [Langevin equation](labs/rw-lab/langevin.ipynb) · [Kramers' rate](labs/lab6/tst.ipynb) · [Kinetic Monte Carlo](labs/lab5/kinetic_mc.ipynb) | |
| **7. Inference and machine learning** | [Bayesian inference and maximum entropy](7_inference/01_bayes_maxent.md) · [Hopfield networks and Boltzmann machines](7_inference/02_energy_models.md) · [Variational free energy and variational inference](7_inference/03_variational.md) · [Diffusion models and Boltzmann generators](7_inference/04_generative.md) | [7.1](https://dpotoyan.github.io/Statmech4ChemBio/slides/7_inference/01_bayes_maxent.html) · [7.2](https://dpotoyan.github.io/Statmech4ChemBio/slides/7_inference/02_energy_models.html) · [7.3](https://dpotoyan.github.io/Statmech4ChemBio/slides/7_inference/03_variational.html) · [7.4](https://dpotoyan.github.io/Statmech4ChemBio/slides/7_inference/04_generative.html) | [Coin, Bayes and maximum likelihood](labs/np-lab/coin_bayes.ipynb) · [Change of variables with autodiff](labs/rw-lab/change_rv_jax.ipynb) | |

### Description

* This website hosts the course materials for **“Chem 5630: Statistical Mechanics for Chemistry and Biology,”** taught during the Spring semester in the Department of Chemistry at Iowa State University.
* The objective of the course is to provide students in STEM fields with a rigorous theoretical foundation in statistical mechanics while highlighting its computational power for tackling a wide range of complex chemical and biological problems.
* The course places strong emphasis on computation, with extensive discussion of Monte Carlo methods, Molecular Dynamics, stochastic processes, and modern machine learning techniques.
* Each lecture has a page of notes, whose figures are produced by the code shown on the page, a slide deck, and live simulations that run in the browser. The tutorials are Jupyter notebooks that can be run locally on a personal laptop or through Google Colab.

### Prerequisites

* No prior programming experience is assumed. Simulations are written with the help of AI coding agents, and the first tutorial teaches how to specify a simulation and verify its output. Tutorials on Python 3 and its scientific computing ecosystem are provided for self-study.
* The only formal prerequisites are a basic working knowledge of calculus and prior exposure to thermodynamics, as typically covered in undergraduate chemistry curricula.

### Feedback

* If you find a typo or have suggestions for improvement, please open an issue on [GitHub](https://github.com/DPotoyan/Statmech4ChemBio). Feedback and contributions are very welcome and greatly appreciated.


<div style="text-align: center", font-size: 1.2em>
Davit Potoyan
</div>


</div>