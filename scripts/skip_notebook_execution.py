#!/usr/bin/env python3
"""Mark every .ipynb so that `jupyter book build --execute` leaves it alone.

The site executes its markdown pages (```{code-cell}``` blocks) at build time,
but notebooks are shown with the outputs committed in them: the labs need
OpenMM, a GPU or minutes of sampling, and must not run on every deploy.
MyST has no project-wide switch for this, only a per-page one. For a notebook
it reads page settings from the notebook metadata, so this sets
metadata.execute.skip = true there (the notebook form of the frontmatter
`execute: skip: true`). The deploy workflow runs this script on its own
checkout before building, so the setting never has to be committed and a new
notebook is covered automatically.

Usage: python scripts/skip_notebook_execution.py [ROOT]

To build locally the way CI does, run it, build, then `git checkout -- '*.ipynb'`.
"""
import json
import sys
from pathlib import Path

root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
n = 0
for path in sorted(root.rglob("*.ipynb")):
    if any(part.startswith((".", "_build")) for part in path.relative_to(root).parts[:-1]):
        continue                                      # .ipynb_checkpoints, .venv, _build
    nb = json.loads(path.read_text(encoding="utf-8"))
    execute = nb.setdefault("metadata", {}).setdefault("execute", {})
    if execute.get("skip") is not True:
        execute["skip"] = True
        path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        n += 1
print(f"marked {n} notebooks to skip execution")
