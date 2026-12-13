"""Golden tests: *Full Dataset Run (333)* from the dataset folder's own Penguins (333, 6, 3).

The six-object example's table was computed from its *Source Dataset (333)* sheet; here the same
runs are made from the lab file of the dataset folder, so both sources must agree.
"""

from __future__ import annotations

import openpyxl
import pytest

from eps_cis.core.readings import EpsilonFormula, all_readings
from eps_cis.data import Dataset
from eps_cis.services.analysis import compare_readings, p_sweep

from ..conftest import EXAMPLE

pytestmark = [pytest.mark.golden, pytest.mark.slow, pytest.mark.resources]

SHEET = "Full Dataset Run (333)"


@pytest.fixture(scope="module")
def table():
    book = openpyxl.open(EXAMPLE, data_only=True, read_only=True)
    rows = list(book[SHEET].iter_rows(min_row=6, max_row=55, max_col=13, values_only=True))
    book.close()
    return rows


def test_the_p_sweep_of_both_formulas(penguins333: Dataset, table):
    sweep = p_sweep(penguins333)
    for row, k in zip(table[:39], range(2, 41), strict=True):
        assert row[0] == k
        for formula, first in ((EpsilonFormula.SUM, 1), (EpsilonFormula.RANGE, 6)):
            got = next(r for r in sweep.of(formula) if r.p == k)
            assert got.epsilon == pytest.approx(row[first], abs=1e-9)
            assert (got.selected, got.reduced, got.isolated, got.iterations) == tuple(
                row[first + 1 : first + 5]
            )


def test_the_eight_readings_at_k_10(penguins333: Dataset, table):
    runs = compare_readings(penguins333, readings=list(all_readings(with_tie=False)))
    for run, row in zip(runs, table[42:50], strict=True):
        assert run.readings.example_code == "".join(str(v) for v in row[:3])
        assert run.epsilon == row[3]
        assert (run.result.selected.size, run.result.reduced.size, run.iterations) == row[4:7]
        assert run.reduced_by_class == tuple(row[7:10])
        assert run.mean_y(penguins333, "reduced") == pytest.approx(row[10], abs=1e-9)
        assert run.mean_y(penguins333, "selected") == pytest.approx(row[11], abs=1e-9)
    assert runs[0].class_names == ("Adelie", "Chinstrap", "Gentoo")


def test_the_literal_reading_on_all_333_objects(penguins333: Dataset):
    literal = compare_readings(penguins333, readings=list(all_readings())[:1])[0]
    assert (literal.result.selected.size, literal.result.reduced.size) == (95, 238)
    assert literal.iterations == 239
