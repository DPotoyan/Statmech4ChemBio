#!/usr/bin/env python3
"""Paste the course plot style (scripts/course_style.py) into every lecture page that opts in.

A page opts in with a cell whose first code line is `# synced: style` (put it first on the page, tagged
remove-cell so readers never see it). Everything after the marker is replaced. Edit course_style.py, never
the cells. Run from the repo root:

    python scripts/sync_style.py              # every page under the module folders, appendix_a/ and appendix_b/
    python scripts/sync_style.py 1_stats/Probabilities_Counting.md
"""
import re
import sys
from pathlib import Path

src = Path("scripts/course_style.py").read_text(encoding="utf-8")
block = re.search(r"# ---8<--- synced block starts\n(.*?)# ---8<--- synced block ends", src, re.S).group(1)

pages = [Path(p) for p in sys.argv[1:]] or sorted(
    [*Path(".").glob("[0-9]_*/*.md"), *Path(".").glob("appendix*/*.md")])
pat = re.compile(r"(```\{code-cell\} python\n(?::[\w-]+:[^\n]*\n)*# synced: style\n)(.*?)(```)", re.S)
for page in pages:
    text = page.read_text(encoding="utf-8")
    new, n = pat.subn(lambda m: m.group(1) + block + m.group(3), text)
    if n:
        page.write_text(new, encoding="utf-8")
        print(f"{page}: style synced")
