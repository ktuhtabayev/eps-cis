"""Golden tests: the package against every computed sheet of the six-object example (ADR-001)."""

from __future__ import annotations

from functools import cache

import pytest

from eps_cis.config.models import EpsCISConfig, ExperimentConfig, ReadingsConfig
from eps_cis.core.readings import Readings
from eps_cis.data import resolve_dataset
from eps_cis.services.example import read_cells
from eps_cis.services.experiment import run_experiment
from eps_cis.services.validation import (
    Collector,
    Context,
    ValidationReport,
    checkers,
    same,
    validate_example,
)

from ..conftest import EXAMPLE

pytestmark = [pytest.mark.golden, pytest.mark.resources]

SHEETS = (
    "Parameters",
    "Object Selection",
    "Source Dataset (333)",
    "Dataset",
    "Normalized Dataset",
    "Zhuravlev Distances",
    "Sorted Neighbors",
    "ε-CIS Characteristics",
    "Hyperspheres (Step 1)",
    "Priority Queue",
    "ε-CIS Iterations",
    "Hyperspheres (Iterations)",
    "ε-CIS Trace",
    "Case Checklist",
    "Output (R and D)",
    "Charts",
    "Readings (Switches)",
    "Full Dataset Run (333)",
    "Validation",
    "Hypersphere Data",
)
"""Every computed sheet of the six-object example."""


@cache
def report() -> ValidationReport:
    return validate_example(EXAMPLE)


def test_the_built_in_datasets_rebuild_the_example_as_its_own_sheets_do():
    """The context of tests/test_validation_checkers.py passes every check of the file."""
    assert EXAMPLE is not None
    cells = read_cells(EXAMPLE)
    run = run_experiment(dataset=resolve_dataset("default"))
    context = Context(cells, run, resolve_dataset("penguins-333"))
    out = Collector(cells)
    for sheet, checker, exempt in checkers(list(cells.sheets())):
        out.compare(sheet, checker(context), exempt=exempt)
    assert len(out.checks) == len(report().checks)
    assert all(check.passed for check in out.checks)


@pytest.mark.parametrize("sheet", SHEETS)
def test_every_cell_of_the_sheet_is_reproduced(sheet: str):
    checks = [check for check in report().checks if check.sheet == sheet]
    assert checks, f"{sheet} is not validated"
    failures = [(c.cell, c.expected, c.actual, c.note) for c in checks if not c.passed]
    assert failures == []


def test_the_whole_example_passes():
    assert report().passed
    assert [sheet for sheet, _, _ in report().sheets()] == list(SHEETS)
    assert report().summary.endswith("all passed")


def test_another_reading_fails_the_comparison():
    other = ExperimentConfig(
        eps_cis=EpsCISConfig(readings=ReadingsConfig.from_readings(Readings.from_code("1211")))
    )
    failed = validate_example(EXAMPLE, config=other)
    assert not failed.passed
    assert len(failed.failures) > 100
    assert failed.summary.endswith("failed")


def test_cells_are_compared_like_the_example():
    assert same(1.0, 1.0 + 1e-12)
    assert not same(1.0, 1.0 + 1e-6)
    assert same("", None)
    assert not same("a", "b")
    assert not same(1.0, "1")
    assert not same(float("nan"), 1.0)
    assert same(True, True)
    assert not same(1, True)
