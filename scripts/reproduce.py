"""Reproduce every result of the revised article with one command.

Run from the repository root, in the environment where eps-cis is installed::

    python scripts/reproduce.py              # fetch the six datasets, then eps-cis revision
    python scripts/reproduce.py --workers 4  # options after the script go to eps-cis revision

First ``scripts/fetch_datasets.py`` downloads and checks the six datasets that the repository does
not hold (DATASETS.md). Then ``eps-cis revision`` runs the cross-validated grid, the timing and the
outputs into ``exports/revision/``; the grid resumes from the cells already saved there (ADR-035).
"""

from __future__ import annotations

import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def commands(arguments: Sequence[str]) -> list[list[str]]:
    """The two commands: fetch the datasets, then run the revision."""
    return [
        [sys.executable, str(ROOT / "scripts" / "fetch_datasets.py")],
        [sys.executable, "-m", "eps_cis", "revision", *arguments],
    ]


def main(argv: Sequence[str] | None = None) -> int:
    """Run the commands in order; stop at the first that fails."""
    for command in commands(sys.argv[1:] if argv is None else argv):
        code = subprocess.call(command, cwd=ROOT)
        if code != 0:
            return code
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
