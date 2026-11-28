"""Shared paths and fixtures."""

from __future__ import annotations

import os
from pathlib import Path

# GUI tests draw into memory: no window appears and no display is needed (set before Qt loads)
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ROOT / "datasets"
CONFIGS = ROOT / "configs"
WORKBOOK = ROOT / "resources" / "Experiments" / "ε-CIS algorithm Penguins (6, 6) - Opus 5.5.xlsx"
"""The ε-CIS workbook: the specification and its golden values."""
SOURCE_ROWS = (134, 135, 223, 242, 260, 322)
"""The source rows (objects of Penguins (333, 6, 3)) of the workbook's S₁ … S₆."""
