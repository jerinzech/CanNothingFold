"""Build report-new.docx from report-new.md via pandoc (brew install pandoc).

Run from the repo root:  pandoc is on PATH, then
    .venv/bin/python src/build_report_docx.py
or directly:
    pandoc report-new.md -o report-new.docx --toc --toc-depth=2

The HTML cover <div> in report-new.md is replaced by a YAML title block
(pandoc drops raw HTML in docx output); pandoc renders it as a Word title page.
Images in figures/ resolve relative to the repo root and are embedded.
"""

import sys
from pathlib import Path
import subprocess

BASE = sys.argv[1] if len(sys.argv) > 1 else "report-new"  # e.g. "report-simple"

ROOT = Path(__file__).resolve().parents[1]

YAML = """---
title: "Can Nothing Fold?"
subtitle: "An end-to-end AI study of whether Nothing should launch a foldable smartphone in 2027"
author: "CanNothingFold group"
date: "Detailed analysis report - merged final draft (report-new) - October-November 2026"
lang: en
---
"""


def main():
    md = (ROOT / f"{BASE}.md").read_text()
    if '<div class="cover">' in md:
        start = md.index('<div class="cover">')
        end = md.index("</div>", start) + len("</div>")
        body = md[end:]
    else:
        body = md
    tmp = ROOT / f"_{BASE}-docx-src.md"
    tmp.write_text(body if body.lstrip().startswith("---") else YAML + body)
    try:
        subprocess.run(
            ["pandoc", str(tmp), "-o", str(ROOT / f"{BASE}.docx"),
             "--toc", "--toc-depth=2", "--resource-path", str(ROOT),
             "--metadata", "lang=en"],
            check=True, cwd=ROOT)
    finally:
        tmp.unlink()
    out = ROOT / f"{BASE}.docx"
    print(f"wrote {out} ({out.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
