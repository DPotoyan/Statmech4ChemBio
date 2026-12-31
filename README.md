Statistical Mechanics for Chemistry and Biology
===============================================

Course materials for Chem 5630, "Statistical Mechanics for Chemistry and Biology," taught in the Department of Chemistry at Iowa State University.

The site is at <https://dpotoyan.github.io/Statmech4ChemBio/>. It holds, for every lecture, a page of notes, a slide deck, live simulations that run in the browser, and eight problems.

## What is here

- `1_stats/` to `6_kinetics/`: the six modules of the course, one markdown page per lecture. Figures are produced by code cells that run when the site is built.
- `appendix_a/`: a math toolbox. `appendix_b/`: a page that links to the lectures on inference and machine learning, now in the Theoretical Biophysics course. `appendix_c/`: optional advanced topics.
- `slides/`: one Quarto reveal.js deck per lecture.
- `widgets/`: the live simulations, plain JavaScript modules shared by the pages and the decks.
- `scripts/`: helpers for the plot style, the slide figures and the build checks.
- `LECTURE_TEMPLATE.md`: the conventions every lecture follows.

## Building it

```
pip install -r requirements.txt
jupyter-book build --html --execute
quarto render slides/1_stats/Probabilities_Counting.qmd --to revealjs
```

The site is built with [Jupyter Book 2](https://jupyterbook.org) (MyST) and the decks with [Quarto](https://quarto.org). Every push to `master` rebuilds and publishes both.

## Feedback

Comments and corrections are welcome: please open an issue.
