"""The checkers of ``eps-cis validate`` on the built-in six objects, without the example's file.

``eps-cis validate`` compares the cells these checkers rebuild with the six-object example
(``tests/golden/test_example.py``, which needs the local file). Here every checker runs on the
built-in default dataset and Penguins (333, 6, 3), the datasets of that example: the procedure's
results for the six objects appear in the rebuilt cells, and the comparison passes on the
rebuilt cells themselves and fails on a changed or a missing one.
"""

from __future__ import annotations

import re
from typing import Any

import pytest

from eps_cis.data import resolve_dataset
from eps_cis.services.example import ExampleCells, split_cell
from eps_cis.services.experiment import run_experiment
from eps_cis.services.validation import NA, Collector, Context, checkers

Rebuilt = dict[str, dict[str, Any]]


@pytest.fixture(scope="module")
def context() -> Context:
    run = run_experiment(dataset=resolve_dataset("default"))
    return Context(ExampleCells({}, {}), run, resolve_dataset("penguins-333"))


@pytest.fixture(scope="module")
def rebuilt(context: Context) -> Rebuilt:
    return {sheet: checker(context) for sheet, checker, _ in checkers()}


def as_example(rebuilt: Rebuilt) -> ExampleCells:
    """The rebuilt cells as the cached values and the formula cells of an example."""
    values = {
        sheet: {cell: "#N/A" if value is NA else value for cell, value in cells.items()}
        for sheet, cells in rebuilt.items()
    }
    return ExampleCells(values, {sheet: frozenset(cells) for sheet, cells in rebuilt.items()})


def test_every_sheet_is_rebuilt_at_valid_cells(rebuilt: Rebuilt):
    assert len(rebuilt) == 20
    for sheet, cells in rebuilt.items():
        assert cells, sheet
        for name in cells:
            column, row = split_cell(name)
            assert re.fullmatch("[A-Z]+", column), name
            assert row >= 1, name


def test_the_rebuilt_cells_hold_the_results_of_the_six_objects(rebuilt: Rebuilt):
    output = set(map(str, rebuilt["Output (R and D)"].values()))
    assert "{S₁, S₃, S₄}" in output  # R
    assert "{S₂, S₅, S₆}" in output  # D = E₀ \ R
    assert 925 in rebuilt["Parameters"].values()  # ε = (min y + max y) / p, in grams
    assert len(rebuilt["Source Dataset (333)"]) == 333


def test_the_comparison_passes_on_the_rebuilt_cells(context: Context, rebuilt: Rebuilt):
    out = Collector(as_example(rebuilt))
    for sheet, checker, exempt in checkers(list(rebuilt)):
        out.compare(sheet, checker(context), exempt=exempt)
    assert len(out.checks) == sum(len(cells) for cells in rebuilt.values())
    assert all(check.passed for check in out.checks)


def test_the_comparison_fails_on_a_changed_cell(rebuilt: Rebuilt):
    sheet = "Parameters"
    cell = next(name for name, value in rebuilt[sheet].items() if value == 925)
    cells = as_example(rebuilt)
    cells.values[sheet][cell] = 926
    out = Collector(cells)
    out.compare(sheet, rebuilt[sheet])
    assert [check.cell for check in out.checks if not check.passed] == [cell]


def test_the_comparison_fails_on_a_formula_cell_not_rebuilt(rebuilt: Rebuilt):
    sheet = "Output (R and D)"
    expected = dict(rebuilt[sheet])
    missing = sorted(expected)[0]
    del expected[missing]
    out = Collector(as_example(rebuilt))
    out.compare(sheet, expected)
    failed = [check for check in out.checks if not check.passed]
    assert [(check.cell, check.note) for check in failed] == [(missing, "formula not rebuilt")]
    out = Collector(as_example(rebuilt))
    out.compare(sheet, expected, exempt=frozenset({missing}))
    assert all(check.passed for check in out.checks)
