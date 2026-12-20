"""Everything the outputs of the second round are built from (ADR-040).

:func:`gather` reads the saved cells, the timing and ``numbers.json`` of round 1 and the files of
round 2 (the replayed cells, the theory checks, the memory measurement). The per-dataset ratios,
shares and random counts come from the round-1 cells through the functions of round 1, so they are
the numbers of ``exports/revision/``; the fold values come from the replayed cells.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from eps_cis.core.arrays import FloatArray, IntArray
from eps_cis.errors import DatasetError
from eps_cis.services.revision import stats
from eps_cis.services.revision.grid import NEIGHBOURS, STAGES, load_dataset
from eps_cis.services.revision.material import Material, dataset_info, with_ratios
from eps_cis.services.revision.runner import dataset_entries, load_stage
from eps_cis.services.revision.summaries import (
    BASELINES,
    COMPARED,
    EPS_CIS,
    SUMMARY_METHODS,
    means,
    per_dataset,
)
from eps_cis.services.revision2.driver import (
    REPLAYED,
    Revision2Settings,
    memory_path,
    read_json,
    replay_path,
    source_code,
    theory_path,
)
from eps_cis.services.revision2.intervals import (
    FriedmanDetail,
    MeanInterval,
    SignedRank,
    corrected_interval,
    friedman_detail,
    signed_rank,
)
from eps_cis.services.revision2.quota import DECILES, target_deciles
from eps_cis.services.revision2.theory import CHUNKS

OTHERS = tuple(method for method in COMPARED if method not in EPS_CIS)
"""The methods each D is tested against: the eight baselines and T."""
SAMPLES = ("T", "D (1111)", "D (2111)", "R (1111)", "R (2111)", *BASELINES)
"""The training samples of the supplementary tables, in their order."""


@dataclass(frozen=True)
class Target:
    """What the outputs need of a dataset's target and class."""

    unit: str
    minimum: float
    maximum: float
    eta2: float
    """The share of the target's variance that the class explains."""
    classes: int
    spans: tuple[float | None, ...]
    """The width of every target decile (largest − smallest target in it)."""
    epsilon: float
    """ε of 1111 at p = 10 on the whole dataset."""


@dataclass
class Evidence:
    """The round-1 and round-2 material."""

    material: Material
    replayed: dict[str, dict[str, list[dict[str, Any]]]]
    """Stage → dataset → the replayed cells, by seed."""
    targets: dict[str, Target]
    theory: dict[str, dict[str, Any]]
    random_theory: list[dict[str, Any]]
    selection_memory: list[dict[str, Any]]
    round1: dict[str, Any]
    """The numbers of ``exports/revision/numbers.json``."""
    code: str
    """The code fingerprint of the round-1 cells."""
    values: dict[tuple[str, int, str], dict[str, dict[str, list[float]]]] = field(
        default_factory=dict
    )
    """A cache of :func:`per_dataset`."""

    @property
    def ids(self) -> list[str]:
        """The datasets in the order of the tables."""
        return self.material.ids

    def short(self, dataset: str) -> str:
        """The article's name of a dataset."""
        return self.material.short(dataset)

    def named(self, names: Sequence[str]) -> list[str]:
        """The ids of the datasets with these names that are present."""
        return [d for d in self.ids if self.short(d) in names]

    def seeds(self, value: str, k: int = 1, stage: str = "main") -> dict[str, Any]:
        """Training sample → dataset → one value per seed (round 1's rows, p = 10)."""
        key = (value, k, stage)
        if key not in self.values:
            found = per_dataset(self.material, stage=stage, k=k, value=value)
            self.values[key] = {name: dict(rows) for name, rows in found.items()}
        return self.values[key]

    def mean_over_seeds(
        self, method: str, value: str = "mae_ratio", k: int = 1, stage: str = "main"
    ) -> list[float]:
        """The per-dataset value of a training sample: its mean over the seeds."""
        return means(self.seeds(value, k, stage).get(method, {}), self.ids)

    def ratios(self, k: int, stage: str = "main") -> dict[str, list[float]]:
        """Training sample → the per-dataset mean ratio."""
        return {m: self.mean_over_seeds(m, k=k, stage=stage) for m in SUMMARY_METHODS}

    def folds(
        self, dataset: str, method: str, k: int, stage: str = "main"
    ) -> tuple[FloatArray, FloatArray, FloatArray]:
        """The fold MAE of a training sample and of T, and n_test/n_train, over seeds × folds."""
        cells = self.replayed[stage][dataset]
        own = np.array([cell["mae"][method][str(k)] for cell in cells], dtype=np.float64)
        whole = np.array([cell["mae"]["T"][str(k)] for cell in cells], dtype=np.float64)
        test = np.array([cell["n_test"] for cell in cells], dtype=np.float64)
        train = np.array([cell["n_train"] for cell in cells], dtype=np.float64)
        return own.ravel(), whole.ravel(), (test / train).ravel()

    def ratio_interval(
        self, dataset: str, method: str, k: int, stage: str = "main"
    ) -> MeanInterval:
        """The mean of the fold ratios MAE(sample)/MAE(T) with its intervals."""
        own, whole, share = self.folds(dataset, method, k, stage)
        with np.errstate(divide="ignore", invalid="ignore"):
            return corrected_interval(own / whole, share)

    def difference_interval(
        self, dataset: str, method: str, k: int, stage: str = "main"
    ) -> MeanInterval:
        """The mean of the paired fold differences MAE(sample) − MAE(T) with its intervals."""
        own, whole, share = self.folds(dataset, method, k, stage)
        return corrected_interval(own - whole, share)

    def mae_interval(self, dataset: str, method: str, k: int) -> MeanInterval:
        """The mean of the fold MAEs with its intervals."""
        own, _, share = self.folds(dataset, method, k)
        return corrected_interval(own, share)


@dataclass(frozen=True)
class Tests:
    """The tests over the datasets for one k and one set of ratios."""

    friedman: FriedmanDetail
    pairs: Mapping[str, SignedRank]
    """``D (1111) vs RegENN`` → the signed-rank test of D − RegENN."""
    holm: Mapping[str, float]
    """The same keys → the Holm-adjusted p over the family of all pairs."""


def run_tests(ratios: Mapping[str, Sequence[float]]) -> Tests:
    """The Friedman test over the eleven samples and the 18 signed-rank tests with Holm."""
    pairs = {
        f"{d} vs {other}": signed_rank(ratios[d], ratios[other])
        for d in EPS_CIS
        for other in OTHERS
    }
    adjusted = stats.holm({name: found.p_value for name, found in pairs.items()})
    return Tests(friedman_detail({m: ratios[m] for m in COMPARED}), pairs, adjusted)


def eta_squared(y: FloatArray, labels: IntArray) -> float:
    """The between-class share of the variance of y."""
    total = float(np.sum((y - y.mean()) ** 2))
    between = sum(
        float(np.sum(labels == c)) * (float(y[labels == c].mean()) - float(y.mean())) ** 2
        for c in np.unique(labels)
    )
    return between / total if total > 0 else float("nan")


def _target(y: FloatArray, labels: IntArray, unit: str) -> Target:
    bins = target_deciles(y)
    spans = tuple(
        float(np.ptp(y[bins == decile])) if np.any(bins == decile) else None
        for decile in range(DECILES)
    )
    low, high = float(y.min()), float(y.max())
    return Target(unit, low, high, eta_squared(y, labels), int(np.unique(labels).size), spans,
                  (low + high) / 10)  # fmt: skip


def gather(settings: Revision2Settings) -> Evidence:
    """Read round 1 and round 2.

    Raises:
        DatasetError: A replayed cell or a check is missing (run the other parts first).
    """
    code = source_code(settings.source)
    entries = dataset_entries(settings.root, settings.datasets or None)
    ids = [entry.id for entry in entries]
    cells = {
        stage: load_stage(settings.source, stage, ids, settings.seeds, fingerprint=code)
        for stage in STAGES
    }
    rows: list[dict[str, Any]] = []
    for stage in REPLAYED:
        own = [row for cell in cells[stage] for row in cell.rows]
        rows += with_ratios(own, own)
    material = Material(
        datasets=[],
        rows=[row for row in rows if row["k"] in NEIGHBOURS],
        random=[row for cell in cells["main"] for row in cell.random],
        events=[
            {"stage": cell.stage, "dataset": cell.dataset, "seed": cell.seed, "event": event}
            for stage in STAGES
            for cell in cells[stage]
            for event in cell.events
        ],
        seeds={stage: list(settings.seeds) for stage in STAGES},
        cells={stage: len(found) for stage, found in cells.items()},
        code=code,
    )
    timing = settings.source / "timing"
    targets: dict[str, Target] = {}
    for entry in entries:
        material.timing.extend(read_json(timing / f"{entry.id}.json") or [])
        data = load_dataset(entry, STAGES["main"])
        info = dataset_info(entry, data)
        material.datasets.append(info)
        assert data.origin is not None
        targets[entry.id] = _target(data.y, data.origin.lab.labels, info.unit)
    material.scaling = read_json(timing / "scalability.json") or []
    material.machine = read_json(timing / "machine.json") or {}

    def need(path: Path) -> Any:
        found = read_json(path)
        if found is None:
            raise DatasetError(f"{path.as_posix()} is missing: run eps-cis revision2 first")
        return found

    out = settings.output
    replayed = {
        stage: {d: [need(replay_path(out, stage, d, s)) for s in settings.seeds] for d in ids}
        for stage in REPLAYED
    }
    numbers = settings.source / "numbers.json"
    round1 = json.loads(numbers.read_text(encoding="utf-8"))["numbers"] if numbers.is_file() else {}
    return Evidence(
        material=material,
        replayed=replayed,
        targets=targets,
        theory={d: need(theory_path(out, d)) for d in ids},
        random_theory=[need(theory_path(out, f"random-{chunk}")) for chunk in range(CHUNKS)],
        selection_memory=read_json(memory_path(out)) or [],
        round1=round1,
        code=code,
    )


__all__ = [
    "OTHERS",
    "SAMPLES",
    "Evidence",
    "Target",
    "Tests",
    "eta_squared",
    "gather",
    "run_tests",
]
