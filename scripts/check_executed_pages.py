#!/usr/bin/env python3
"""Fail the deploy if an executed markdown page came out without its outputs.

Run after `jupyter book build --html --execute`. Every markdown page that has
code cells must carry at least one output and no error output; otherwise the
kernel did not run (or a cell crashed) and the page would be published as bare
code. Notebooks are not checked: they are never executed in CI.

Usage: python scripts/check_executed_pages.py [BUILD_DIR]
"""
import json
import sys
from pathlib import Path

build = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("_build")


def walk(node):
    if isinstance(node, dict):
        yield node
        for value in node.values():
            yield from walk(value)
    elif isinstance(node, list):
        for value in node:
            yield from walk(value)


bad, checked = [], 0
for path in sorted((build / "site" / "content").glob("*.json")):
    page = json.loads(path.read_text(encoding="utf-8"))
    location = page.get("location", "")
    if page.get("kind") != "Notebook" or not location.endswith(".md"):
        continue
    if page.get("frontmatter", {}).get("execute", {}).get("skip"):
        continue
    outputs = [n for n in walk(page["mdast"]) if n.get("type") == "output"]
    errors = [n for n in outputs if (n.get("jupyter_data") or {}).get("output_type") == "error"]
    checked += 1
    if not outputs:
        bad.append(f"{location}: no outputs, its cells were not executed")
    elif errors:
        names = sorted({(n["jupyter_data"].get("ename") or "error") for n in errors})
        bad.append(f"{location}: {len(errors)} cell(s) raised {', '.join(names)}")
    else:
        print(f"ok  {location}: {len(outputs)} outputs")

if bad:
    print("\n".join(f"FAIL  {line}" for line in bad))
    sys.exit(1)
print(f"{checked} executed page(s) checked")
