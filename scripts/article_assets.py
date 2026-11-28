r"""Regenerate the article's material into exports/article/ (the same as ``eps-cis article``).

Run from the repository root::

    .\.venv\Scripts\python.exe scripts\article_assets.py

Every table (LaTeX, CSV, Markdown), every figure (PDF, SVG, 300 dpi PNG, one- and two-column),
``numbers.json`` and ``README.md`` come from fixed configurations and seeds (ADR-029); the files
are never edited by hand.
"""

from __future__ import annotations

import sys
from pathlib import Path

from eps_cis.services.article import ARTICLE_DIR, build_article

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    """Write the material and report what was written."""
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if reconfigure is not None:
        reconfigure(encoding="utf-8", errors="replace")
    material = build_article(
        ROOT / ARTICLE_DIR, root=ROOT, progress=lambda text: print(f"· {text}")
    )
    tables = sum(a.kind == "table" for a in material.artefacts)
    figures = sum(a.kind == "figure" for a in material.artefacts)
    numbers = len(material.numbers)
    print(f"{tables} tables, {figures} figures, {numbers} numbers → {ARTICLE_DIR.as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
