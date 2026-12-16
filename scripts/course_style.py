"""Course plot style: one palette and one set of matplotlib defaults for every page figure and deck still.

This file is the single source. `scripts/sync_style.py` pastes the block between the two marker lines into the
first cell of every lecture page that opts in with

    ```{code-cell} python
    :tags: [remove-cell]
    # synced: style
    ...replaced...
    ```

so each page stays self-contained (it runs as is in Colab) and every figure on every page looks the same.
`scripts/make_slide_figures.py` runs the same cells, so deck stills inherit the style too.

Palette (shared with Chem 3240, the widgets and slides/theme.scss):
    TEAL      the main curve, data, simulation
    CARDINAL  theory, the prediction a simulation is compared with, the highlighted case
    ORANGE    a second quantity or a contrasting case
    PURPLE    a third quantity
    GRAY      reference lines, exact or old results drawn underneath
Figures carry no in-figure titles: the page caption ("Fig. ...") and the slide title say what a figure shows.
Label curves directly where there is room, and use a frameless legend where there is not.
"""
# ---8<--- synced block starts
import numpy as np
import matplotlib.pyplot as plt

TEAL, CARDINAL, GRAY, PURPLE, ORANGE = "#107895", "#C8102E", "#6c757d", "#6a3d9a", "#e07b00"
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight", "savefig.facecolor": "white",
    "font.size": 13, "axes.labelsize": 13, "axes.titlesize": 13, "xtick.labelsize": 12, "ytick.labelsize": 12,
    "legend.fontsize": 12, "legend.frameon": False, "legend.handlelength": 1.8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 1.0, "axes.edgecolor": "#495057",
    "axes.prop_cycle": plt.cycler(color=[TEAL, CARDINAL, ORANGE, PURPLE, GRAY]),
    "lines.linewidth": 2.4, "lines.markersize": 6, "axes.grid": False,
    "xtick.direction": "out", "ytick.direction": "out", "mathtext.fontset": "dejavusans",
})
try:                                                   # crisp 2x PNGs on the website
    from matplotlib_inline.backend_inline import set_matplotlib_formats
    set_matplotlib_formats("retina")
except Exception:
    pass
# ---8<--- synced block ends
