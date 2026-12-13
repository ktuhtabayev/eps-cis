"""Analyses: the 16 readings and the sweep over the divisor p (ADR-019).

``compare_readings`` is the sheet *Readings (Switches)* and the lower table of *Full Dataset Run
(333)*: ε-CIS under every reading on one sample — Step 0 once, ε and Step 1 once per reading A and
T (the switches that change them), Steps 2–7 for every B and C. ``p_sweep`` is the upper table of
*Full Dataset Run (333)*: |R| and |D| for every divisor p under both ε formulas. Every run uses
min–max over the objects run (Step 0 of the configuration), as the six-object example does.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

import numpy as np

from eps_cis.config.models import EpsCISConfig, ExperimentConfig, ReadingsConfig
from eps_cis.core.algorithm import EpsCISResult, run_steps
from eps_cis.core.characteristics import Characteristics, compute_characteristics
from eps_cis.core.distances import Distances
from eps_cis.core.readings import EpsilonFormula, Readings, all_readings
from eps_cis.data.schema import Dataset
from eps_cis.errors import AlgorithmUndefinedError
from eps_cis.services.experiment import step0

DEFAULT_PS = tuple(range(2, 41))
"""The divisors p of the six-object example's sweep: 2 … 40."""


def class_codes(dataset: Dataset) -> tuple[np.ndarray, tuple[str, ...]]:
    """The file's class of every object and the names of the classes (``Adelie``, …).

    A dataset without a lab table has no class: every object is in one class ``—``.
    """
    if dataset.origin is None:
        return np.ones(dataset.m, dtype=np.int64), ("—",)
    labels = dataset.origin.lab.labels
    codes = sorted({int(v) for v in labels})
    named = (
        dataset.categories.get(dataset.feature_names[-1], ())
        if dataset.origin.class_as_feature
        else ()
    )
    names = tuple(named[code - 1] if 0 < code <= len(named) else f"class {code}" for code in codes)
    return labels, names


@dataclass(frozen=True)
class ReadingRun:
    """ε-CIS under one reading."""

    readings: Readings
    result: EpsCISResult
    class_names: tuple[str, ...] = ()
    reduced_by_class: tuple[int, ...] = ()
    """|D| per file class."""
    selected_by_class: tuple[int, ...] = ()
    """|R| per file class."""

    @property
    def code(self) -> str:
        """``1111``."""
        return self.readings.code

    @property
    def epsilon(self) -> float:
        """ε of the reading."""
        return self.result.epsilon

    @property
    def order(self) -> tuple[int, ...]:
        """The processing order: Sᵢ of every iteration."""
        return tuple(record.selected for record in self.result.iterations)

    @property
    def iterations(self) -> int:
        """The number of iterations."""
        return len(self.result.iterations)

    def mean_y(self, dataset: Dataset, which: str) -> float:
        """The mean target of D (``reduced``) or R (``selected``); NaN when the set is empty."""
        index = self.result.reduced if which == "reduced" else self.result.selected
        return float(dataset.y[index].mean()) if index.size else math.nan


def _by_class(labels: np.ndarray, index: np.ndarray, codes: Sequence[int]) -> tuple[int, ...]:
    return tuple(int(np.sum(labels[index] == code)) for code in codes)


def compare_readings(
    dataset: Dataset,
    config: ExperimentConfig | None = None,
    *,
    readings: Iterable[Readings] | None = None,
    distances: Distances | None = None,
) -> tuple[ReadingRun, ...]:
    """ε-CIS under every reading (16 by default) on one sample — *Readings (Switches)*.

    Args:
        dataset: The sample.
        config: Step 0 and p (its readings are replaced); the defaults when ``None``.
        readings: The readings to run; all 16 by default.
        distances: Step 0 when already computed.

    Raises:
        AlgorithmUndefinedError: ε ≤ 0 under a reading.
    """
    chosen = config or ExperimentConfig()
    step = distances if distances is not None else step0(chosen, dataset)
    labels, names = class_codes(dataset)
    codes = sorted({int(v) for v in labels})
    cache: dict[tuple[str, str, str], Characteristics] = {}
    runs = []
    for reading in readings if readings is not None else all_readings():
        key = (reading.epsilon.value, reading.tie.value, reading.boundary.value)
        if key not in cache:
            cache[key] = compute_characteristics(
                step.matrix,
                dataset.y,
                p=chosen.p,
                readings=reading,
                decimals=chosen.distance.decimals,
            )
        result = run_steps(cache[key], step.matrix, reading, decrement=chosen.eps_cis.decrement)
        runs.append(
            ReadingRun(
                reading,
                result,
                names,
                _by_class(labels, result.reduced, codes),
                _by_class(labels, result.selected, codes),
            )
        )
    return tuple(runs)


@dataclass(frozen=True)
class SweepRow:
    """ε-CIS at one divisor p under one ε formula."""

    p: int
    formula: EpsilonFormula
    epsilon: float
    """ε; NaN when it is not positive."""
    selected: int = 0
    """|R|."""
    reduced: int = 0
    """|D|."""
    isolated: int = 0
    """Objects with g = 1 (never in the queue)."""
    iterations: int = 0
    undefined: str = ""
    """Why ε-CIS is undefined at this p (ε ≤ 0), else empty."""

    @property
    def share(self) -> float:
        """|R| / m."""
        total = self.selected + self.reduced
        return self.selected / total if total else math.nan


@dataclass(frozen=True)
class Sweep:
    """The sweep over p of one dataset."""

    dataset: str
    m: int
    rows: tuple[SweepRow, ...] = field(default_factory=tuple)
    readings: Readings = field(default_factory=Readings)

    def of(self, formula: EpsilonFormula | str) -> tuple[SweepRow, ...]:
        """The rows of one ε formula, by p."""
        wanted = EpsilonFormula(formula)
        return tuple(row for row in self.rows if row.formula is wanted)


def p_sweep(
    dataset: Dataset,
    config: ExperimentConfig | None = None,
    *,
    ps: Iterable[int] = DEFAULT_PS,
    formulas: Iterable[EpsilonFormula | str] = (EpsilonFormula.SUM, EpsilonFormula.RANGE),
    distances: Distances | None = None,
) -> Sweep:
    """|R| and |D| for every divisor p under the ε formulas — *Full Dataset Run (333)*.

    The other readings (B, C, T) are the configuration's (the literal ones by default).
    """
    chosen = config or ExperimentConfig()
    step = distances if distances is not None else step0(chosen, dataset)
    rows = []
    base = chosen.readings
    for formula in (EpsilonFormula(f) for f in formulas):
        reading = Readings(formula, base.blocked_cover, base.boundary, base.tie)
        for p in ps:
            try:
                c1 = compute_characteristics(
                    step.matrix, dataset.y, p=p, readings=reading, decimals=chosen.distance.decimals
                )
            except AlgorithmUndefinedError as error:
                rows.append(SweepRow(p, formula, math.nan, undefined=str(error)))
                continue
            result = run_steps(c1, step.matrix, reading, decrement=chosen.eps_cis.decrement)
            rows.append(
                SweepRow(
                    p,
                    formula,
                    c1.epsilon,
                    int(result.selected.size),
                    int(result.reduced.size),
                    int(np.sum(c1.g == 1)),
                    len(result.iterations),
                )
            )
    return Sweep(dataset.name, dataset.m, tuple(rows), base)


def with_readings(
    config: ExperimentConfig, readings: Readings, p: int | None = None
) -> ExperimentConfig:
    """A copy of ``config`` with other readings (and divisor p)."""
    section = EpsCISConfig(
        p=p if p is not None else config.p,
        readings=ReadingsConfig.from_readings(readings),
        decrement=config.eps_cis.decrement,
    )
    return config.model_copy(update={"eps_cis": section})
