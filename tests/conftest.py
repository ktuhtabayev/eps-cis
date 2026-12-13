"""Shared paths and fixtures."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from eps_cis.core.algorithm import EpsCISResult, run_eps_cis
from eps_cis.core.distances import Distances, compute_distances
from eps_cis.data import Dataset, load_builtin, resolve_dataset
from eps_cis.services.example import find_example

# GUI tests draw into memory: no window appears and no display is needed (set before Qt loads)
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ROOT / "datasets"
CONFIGS = ROOT / "configs"
EXAMPLE = find_example(ROOT)
"""``resources/Experiments/ε-CIS algorithm Penguins (6, 6) - Opus 5.5.xlsx``, the six-object
example: the specification and its golden values.

None where ``resources/`` is absent (it is not part of the GitHub repository); the tests marked
``resources`` are then skipped.
"""
GUIDE_FILE = (
    ROOT
    / "resources"
    / "Interpretation"
    / "ε-CIS Algorithm – Step-by-Step Guide with a Worked Example - Opus 5.5.docx"
)
"""The step-by-step guide with its worked example."""
GUIDE = GUIDE_FILE if GUIDE_FILE.is_file() else None
"""The step-by-step guide, or None where it is absent."""
SOURCE_ROWS = (134, 135, 223, 242, 260, 322)
"""The source rows (objects of Penguins (333, 6, 3)) of the six-object example's S₁ … S₆."""


FETCHED = (
    "Quantitative/College-Private/College-Private (777, 17, 2)",
    "Heterogeneous/Credit-Data/Credit-Data (4037, 13, 2)",
    "Heterogeneous/Hall-of-Fame/Hall-of-Fame (1320, 16, 3)",
    "Heterogeneous/Irish-Education/Irish-Education (438, 5, 3)",
    "Heterogeneous/Scat/Scat (91, 17, 3)",
    "Heterogeneous/South-African-Heart/South-African-Heart (462, 9, 2)",
)
"""The datasets the repository does not hold: ``scripts/fetch_datasets.py`` prepares them."""
FETCHED_ABSENT = [
    stem for stem in FETCHED
    if not all((DATASETS / f"{stem}{suffix}").is_file() for suffix in (".csv", ".dat"))
]  # fmt: skip
"""The datasets of scripts/fetch_datasets.py that are not prepared yet."""
BUILTIN_COUNT = 17 - len(FETCHED_ABSENT)
"""The datasets present: the default, the ten the repository holds and the fetched ones."""


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Skip the tests marked ``fetched`` or ``resources`` when what they need is absent."""
    if EXAMPLE is None or GUIDE is None:
        missing = pytest.mark.skip(
            reason="resources/ is absent: the six-object example and the guide"
        )
        for item in items:
            if "resources" in item.keywords:
                item.add_marker(missing)
    if not FETCHED_ABSENT:
        return
    skip = pytest.mark.skip(
        reason=f"{len(FETCHED_ABSENT)} datasets are absent: run python scripts/fetch_datasets.py"
    )
    for item in items:
        if "fetched" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(scope="session")
def default_dataset() -> Dataset:
    """Penguins (6, 6, 3) — ``datasets/default.dat``, the six-object example."""
    return resolve_dataset("default", start=ROOT)


@pytest.fixture(scope="session")
def default_distances(default_dataset: Dataset) -> Distances:
    """Step 0 of the default dataset (min–max, the Zhuravlev metric)."""
    return compute_distances(default_dataset.X, default_dataset.quantitative)


@pytest.fixture(scope="session")
def default_run(default_distances: Distances, default_dataset: Dataset) -> EpsCISResult:
    """ε-CIS on the six-object example: p = 10, the literal reading."""
    return run_eps_cis(default_distances.matrix, default_dataset.y)


@pytest.fixture(scope="session")
def penguins333() -> Dataset:
    """Penguins (333, 6, 3), the full version (built-in copy)."""
    return load_builtin("penguins-333")
