"""Validation of the package against the six-object example (``eps-cis validate``, ADR-001).

The six-object example ``ε-CIS algorithm Penguins (6, 6) - Opus 5.5.xlsx`` is the executable
specification. Its inputs — the source rows of the six objects, the divisor p and the readings A,
B, C — are read from the file itself, the package runs ε-CIS on them, and every computed sheet is
rebuilt cell by cell at the file's own coordinates and compared with the cached values (tolerance
1e-9): numbers, the example's labels with their rounding, and the ``#N/A`` cells that hide chart
points ("point absent"). The check is complete: a formula cell of a validated sheet that the
package does not rebuild is itself a failed check. The engine values of the example — the readings
table, the full dataset run, the 2-D map — are compared the same way.

Two sheets are checked in part: *Object Selection* records a random search that cannot be
repeated, so only its live table of the chosen objects is checked; *Overview* only links to other
sheets.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from eps_cis.config.models import EpsCISConfig, ExperimentConfig, ReadingsConfig
from eps_cis.data.schema import Dataset
from eps_cis.errors import DatasetError
from eps_cis.services.example import (
    ExampleCells,
    example_p,
    example_readings,
    experiment_dataset,
    find_example,
    read_cells,
    source_dataset,
)
from eps_cis.services.experiment import ExperimentResult, run_experiment

logger = logging.getLogger(__name__)

DEFAULT_TOLERANCE = 1e-9
"""Tolerance of the numeric checks — the six-object example's own."""


class _NotAvailable:
    """The ``#N/A`` of a cell that hides a chart point (``NA()``)."""

    def __repr__(self) -> str:
        return "#N/A"


NA: Any = _NotAvailable()
"""Expected ``#N/A``: the point is absent from its chart series."""

Expected = Mapping[str, Any]
"""Cell → expected value of one sheet."""


@dataclass(frozen=True)
class Check:
    """One compared cell."""

    sheet: str
    cell: str
    expected: Any
    actual: Any
    passed: bool
    note: str = ""


@dataclass(frozen=True)
class ValidationReport:
    """The result of validating the package against the six-object example."""

    example: str
    checks: tuple[Check, ...]
    tolerance: float = DEFAULT_TOLERANCE

    @property
    def passed(self) -> bool:
        """Every check passed."""
        return all(check.passed for check in self.checks)

    @property
    def failures(self) -> tuple[Check, ...]:
        """The failed checks."""
        return tuple(check for check in self.checks if not check.passed)

    def sheets(self) -> list[tuple[str, int, int]]:
        """(sheet, checks, failures) in the order of the six-object example."""
        order: dict[str, list[int]] = {}
        for check in self.checks:
            counts = order.setdefault(check.sheet, [0, 0])
            counts[0] += 1
            counts[1] += 0 if check.passed else 1
        return [(sheet, total, failed) for sheet, (total, failed) in order.items()]

    @property
    def summary(self) -> str:
        """``8,214 checks on 18 sheets, all passed`` or ``… 3 failed``."""
        failed = len(self.failures)
        tail = "all passed" if failed == 0 else f"{failed:,} failed"
        return f"{len(self.checks):,} checks on {len(self.sheets())} sheets, {tail}"


def same(expected: Any, actual: Any, tolerance: float = DEFAULT_TOLERANCE) -> bool:
    """Whether a cached cell value equals the package's value."""
    if expected is NA:
        return bool(actual == "#N/A")
    if expected is None or expected == "":
        return actual is None or actual == ""
    if isinstance(expected, bool) or isinstance(actual, bool):
        return bool(expected) == bool(actual) and type(expected) is type(actual)
    if isinstance(expected, int | float):
        if not isinstance(actual, int | float):
            return False
        if math.isnan(float(expected)):
            return False
        return abs(float(expected) - float(actual)) <= tolerance * max(1.0, abs(float(expected)))
    return bool(expected == actual)


@dataclass
class Collector:
    """Compares the rebuilt cells of every sheet with the six-object example."""

    cells: ExampleCells
    tolerance: float = DEFAULT_TOLERANCE
    checks: list[Check] = field(default_factory=list)

    def compare(
        self, sheet: str, expected: Expected, *, exempt: frozenset[str] = frozenset()
    ) -> None:
        """Compare ``expected`` with the cached values and check that no formula cell is missed.

        Args:
            sheet: The sheet.
            expected: Cell → the package's value.
            exempt: Formula cells that are not rebuilt on purpose (documented with the checker).
        """
        for cell, value in expected.items():
            actual = self.cells.value(sheet, cell)
            self.checks.append(
                Check(sheet, cell, value, actual, same(value, actual, self.tolerance))
            )
        missing = sorted(self.cells.formulas.get(sheet, frozenset()) - set(expected) - exempt)
        for cell in missing:
            actual = self.cells.value(sheet, cell)
            self.checks.append(Check(sheet, cell, None, actual, False, "formula not rebuilt"))


@dataclass(frozen=True)
class Context:
    """What the checkers need: the six-object example, the run and the full dataset."""

    cells: ExampleCells
    run: ExperimentResult
    full: Dataset
    """All 333 objects of *Source Dataset (333)*."""

    @property
    def m(self) -> int:
        """Number of objects of the experiment."""
        return self.run.dataset.m


Checker = Callable[[Context], Expected]
"""Rebuilds the computed cells of one sheet."""


def example_config(cells: ExampleCells) -> ExperimentConfig:
    """The configuration of the example's experiment: its divisor p and readings, else defaults."""
    return ExperimentConfig(
        name="eps-cis-example",
        eps_cis=EpsCISConfig(
            p=example_p(cells),
            readings=ReadingsConfig.from_readings(example_readings(cells)),
        ),
    )


def checkers(order: list[str] | None = None) -> list[tuple[str, Checker, frozenset[str]]]:
    """(sheet, checker, exempt cells), in the example's sheet order when ``order`` is given."""
    from eps_cis.services import checks, checks_spheres

    found = [*checks.CHECKERS, *checks_spheres.CHECKERS]
    if order:
        found.sort(key=lambda item: order.index(item[0]) if item[0] in order else len(order))
    return found


def validate_example(
    path: Path,
    *,
    tolerance: float = DEFAULT_TOLERANCE,
    config: ExperimentConfig | None = None,
) -> ValidationReport:
    """Validate the package against every computed sheet of the six-object example.

    Args:
        path: The six-object example.
        tolerance: The numeric tolerance.
        config: Run with this configuration instead of the example's own (to show that the
            comparison is not lenient: another reading fails).

    Raises:
        DatasetError: The file is not the six-object example.
    """
    cells = read_cells(path)
    if "Dataset" not in cells.values or "Parameters" not in cells.values:
        raise DatasetError(
            f"{path.name}: not the six-object example (no Dataset or Parameters sheet)"
        )
    run = run_experiment(config or example_config(cells), dataset=experiment_dataset(path))
    context = Context(cells, run, source_dataset(cells))
    out = Collector(cells, tolerance)
    for sheet, checker, exempt in checkers(list(cells.sheets())):
        out.compare(sheet, checker(context), exempt=exempt)
    report = ValidationReport(path.name, tuple(out.checks), tolerance)
    logger.info(
        "six-object example validated",
        extra={"checks": len(report.checks), "failed": len(report.failures)},
    )
    return report


__all__ = [
    "NA",
    "Check",
    "Collector",
    "Context",
    "ValidationReport",
    "find_example",
    "same",
    "validate_example",
]
