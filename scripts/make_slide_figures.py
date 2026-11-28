#!/usr/bin/env python3
"""Save the figures of a lecture page as PNGs for its slide deck.

The page is the single source: this runs every ```{code-cell}``` block of the
page in order, in one namespace, and saves the figure of each cell whose first
line is a marker comment

    # fig: NAME

to <page folder>/figs/NAME.png. The deck then includes that file.

Usage: python scripts/make_slide_figures.py 4_ising/02_MCMC.md
"""
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

page = Path(sys.argv[1])
out = page.parent / "figs"
out.mkdir(exist_ok=True)
plt.show = lambda *a, **k: None                       # keep figures open until they are saved

ns = {"__name__": "__main__"}
for cell in re.finditer(r"```\{code-cell\}[^\n]*\n(.*?)\n```", page.read_text(encoding="utf-8"), re.S):
    code = re.sub(r"\A(:[\w-]+:.*\n)+", "", cell.group(1))    # drop directive options such as :tags:
    exec(compile(code, str(page), "exec"), ns)
    marker = re.match(r"# fig: (\S+)", code)
    if marker and plt.get_fignums():
        target = out / f"{marker.group(1)}.png"
        plt.gcf().savefig(target, dpi=150, bbox_inches="tight", facecolor="white")
        print(f"saved {target}")
    plt.close("all")
