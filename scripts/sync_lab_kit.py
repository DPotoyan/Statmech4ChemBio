#!/usr/bin/env python3
"""Paste scripts/lab_kit.js into every lab widget of Appendix C.

MyST publishes each widget as one file with no imports, so the frame that the labs share (knobs, plots, the loop) has to
be inside each of them. It is written once, in scripts/lab_kit.js, and this script replaces the block between the
"lab kit" and "end of the lab kit" lines of widgets/lab_*.mjs with it.

Usage: python scripts/sync_lab_kit.py            # update the widgets
       python scripts/sync_lab_kit.py --check    # exit with 1 if a widget is out of date
"""
import re
import sys
from pathlib import Path

root = Path(__file__).resolve().parent.parent
kit = (root / "scripts" / "lab_kit.js").read_text(encoding="utf-8").strip()
block = re.compile(r"// -{10} lab kit.*?// -{10} end of the lab kit -{10}", re.S)
stale = []
for path in sorted((root / "widgets").glob("lab_*.mjs")):
    text = path.read_text(encoding="utf-8")
    if not block.search(text):
        sys.exit(f"{path.name}: no lab kit block")
    new = block.sub(lambda _: kit, text, count=1)
    if new != text:
        stale.append(path.name)
        if "--check" not in sys.argv:
            path.write_text(new, encoding="utf-8")
print("out of date: " + ", ".join(stale) if stale else "all lab widgets are up to date")
sys.exit(1 if stale and "--check" in sys.argv else 0)
