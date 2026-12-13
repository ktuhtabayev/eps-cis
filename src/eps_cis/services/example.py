"""Reading the six-object example for validation: cached values, formulas, the experiment's inputs.

The example is an Excel file. It is opened twice — once for the cached values (what Excel computed),
once for the formulas (which cells are computed) — and the experiment's inputs are read from it: the
source rows of the *Dataset* sheet, the divisor p and the readings A, B, C on *Parameters*, the 333
objects of *Source Dataset (333)*.
"""

from __future__ import annotations

import re
import warnings
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import openpyxl
from openpyxl.utils import get_column_letter

from eps_cis.core.readings import Readings
from eps_cis.data.loaders import LoadOptions, load_example_dataset
from eps_cis.data.schema import Dataset, LabTable, as_regression, labels_of
from eps_cis.data.targets import PENGUINS
from eps_cis.errors import DatasetError

EXAMPLE_NAME = "ε-CIS algorithm Penguins (6, 6) - Opus 5.5.xlsx"
"""File name of the six-object example in ``resources/Experiments/``."""
SOURCE_SHEET = "Source Dataset (333)"
"""The sheet of all 333 objects."""

_CELL = re.compile(r"^([A-Z]+)(\d+)$")


def cell_name(row: int, column: int) -> str:
    """``(5, 2)`` → ``B5``."""
    return f"{get_column_letter(column)}{row}"


def split_cell(name: str) -> tuple[str, int]:
    """``B5`` → (``B``, 5)."""
    match = _CELL.match(name)
    if match is None:
        raise ValueError(f"not a cell name: {name!r}")
    return match.group(1), int(match.group(2))


@dataclass(frozen=True)
class ExampleCells:
    """The cached values and the formula cells of every sheet."""

    values: dict[str, dict[str, Any]]
    """Sheet → cell → cached value (``None`` for an empty cell)."""
    formulas: dict[str, frozenset[str]]
    """Sheet → the cells that hold a formula."""

    def value(self, sheet: str, cell: str) -> Any:
        """The cached value of a cell (``None`` when empty)."""
        return self.values.get(sheet, {}).get(cell)

    def row(self, sheet: str, row: int, first: int, last: int) -> list[Any]:
        """The cached values of columns ``first`` … ``last`` (1-based) of a row."""
        return [self.value(sheet, cell_name(row, column)) for column in range(first, last + 1)]

    def find(self, sheet: str, column: str, prefix: str, start: int = 1) -> int:
        """The first row ≥ ``start`` whose cell in ``column`` starts with ``prefix``; 0 if none."""
        rows = sorted(
            split_cell(name)[1]
            for name, value in self.values.get(sheet, {}).items()
            if split_cell(name)[0] == column and isinstance(value, str) and value.startswith(prefix)
        )
        return next((row for row in rows if row >= start), 0)

    def sheets(self) -> Iterator[str]:
        """The sheet names in the order of the six-object example."""
        return iter(self.values)


def read_cells(path: Path) -> ExampleCells:
    """Read every sheet of the six-object example: cached values and formula cells.

    Raises:
        DatasetError: The file is not a readable Excel file.
    """
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # openpyxl warns about chart and data-validation parts
            computed = openpyxl.open(path, data_only=True)
            written = openpyxl.open(path, data_only=False)
    except Exception as error:  # openpyxl raises many types for a bad file
        raise DatasetError(f"{path.name}: not a readable Excel file ({error})") from error
    values: dict[str, dict[str, Any]] = {}
    formulas: dict[str, frozenset[str]] = {}
    for sheet in written.worksheets:
        cached = computed[sheet.title]
        sheet_values: dict[str, Any] = {}
        sheet_formulas: set[str] = set()
        for row in sheet.iter_rows():
            for cell in row:
                if cell.value is None:
                    continue
                name = cell.coordinate
                sheet_values[name] = cached[name].value
                if isinstance(cell.value, str) and cell.value.startswith("="):
                    sheet_formulas.add(name)
        values[sheet.title] = sheet_values
        formulas[sheet.title] = frozenset(sheet_formulas)
    return ExampleCells(values, formulas)


def example_readings(cells: ExampleCells) -> Readings:
    """The readings A, B, C of *Parameters* (T = 1: the six-object example has no tie switch)."""
    code = "".join(str(int(cells.value("Parameters", name))) for name in ("B19", "B20", "B21"))
    return Readings.from_code(code + "1")


def example_p(cells: ExampleCells) -> int:
    """The divisor of ε on *Parameters* (the sheet calls it k)."""
    return int(cells.value("Parameters", "B8"))


def source_rows(cells: ExampleCells) -> tuple[int, ...]:
    """The source rows of S₁ … S₆ (*Dataset* B5:B10)."""
    rows = []
    for row in range(5, 5 + 64):
        label = cells.value("Dataset", f"A{row}")
        if not (isinstance(label, str) and label.startswith("S")):
            break
        rows.append(int(cells.value("Dataset", f"B{row}")))
    return tuple(rows)


def source_dataset(cells: ExampleCells) -> Dataset:
    """All 333 objects of *Source Dataset (333)* in the file's column order, set up for regression.

    Raises:
        DatasetError: The sheet does not have the six-object example's layout.
    """
    sheet = SOURCE_SHEET
    end = cells.find(sheet, "A", "Type")
    if end == 0:
        raise DatasetError(f"{sheet}: no type row")
    values = np.array(
        [cells.row(sheet, row, 2, 7) for row in range(5, end)],
        dtype=np.float64,
    )
    labels = labels_of([cells.value(sheet, f"H{row}") for row in range(5, end)])
    flags = tuple(int(v) for v in cells.row(sheet, end, 2, 7))
    lab = LabTable(values, labels, flags)
    return as_regression(
        lab,
        PENGUINS.feature,
        name=f"Penguins ({lab.m}, {lab.n}, {lab.c})",
        target_name=PENGUINS.name,
        target_label=PENGUINS.label,
        target_unit=PENGUINS.unit,
        file_labels=PENGUINS.file_labels,
        class_label=PENGUINS.class_label,
        categories=PENGUINS.categories,
    )


def experiment_dataset(path: Path) -> Dataset:
    """The six objects of the *Dataset* sheet as the experiment's dataset."""
    return load_example_dataset(path, LoadOptions())


def find_example(start: Path | None = None) -> Path | None:
    """The example in ``resources/Experiments/`` of the project at ``start`` or a parent."""
    here = (start or Path.cwd()).resolve()
    for folder in (here, *here.parents):
        candidate = folder / "resources" / "Experiments" / EXAMPLE_NAME
        if candidate.is_file():
            return candidate
    return None
