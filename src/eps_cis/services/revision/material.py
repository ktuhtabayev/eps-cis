"""The data behind the revision's outputs: the saved cells, the measurements, whole-dataset runs.

:func:`gather` reads everything ``eps-cis revision`` computed and saved — the cells of the three
stages, the timing — and runs the whole-dataset analyses; the tables, figures, numbers and the
report are built from the :class:`Material` it returns.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from eps_cis.config import ExperimentConfig
from eps_cis.core.arrays import FloatArray
from eps_cis.data import Dataset
from eps_cis.data.catalog import CatalogEntry, project_catalog
from eps_cis.data.targets import target_for
from eps_cis.errors import DatasetError
from eps_cis.services.experiment import step0
from eps_cis.services.revision import analyses
from eps_cis.services.revision.grid import STAGES, WHOLE, key_of, load_dataset
from eps_cis.services.revision.runner import code_fingerprint, load_stage

SHORT_NAMES: Mapping[str, str] = {
    "auto-mpg-origin-392": "Auto-MPG",
    "cats-144": "Cats",
    "college-private-777": "College",
    "glass-214": "Glass",
    "arrhythmia-420": "Arrhythmia",
    "automobile-159": "Automobile",
    "contraceptive-method-1425": "Contraceptive",
    "credit-data-4037": "Credit",
    "german-1000": "German",
    "hall-of-fame-1320": "Hall-of-Fame",
    "heart-disease-270": "Heart",
    "heart-disease-hungarian-261": "Hungarian",
    "irish-education-438": "Irish",
    "penguins-333": "Penguins",
    "scat-91": "Scat",
    "south-african-heart-462": "SA-Heart",
}
"""The names of the datasets in the article."""
SOURCES: Mapping[str, str] = {
    "auto-mpg-origin-392": "UCI (Auto MPG)",
    "cats-144": "R package MASS",
    "college-private-777": "R package ISLR",
    "glass-214": "UCI",
    "arrhythmia-420": "UCI",
    "automobile-159": "UCI",
    "contraceptive-method-1425": "UCI",
    "credit-data-4037": "R package modeldata",
    "german-1000": "UCI (Statlog)",
    "hall-of-fame-1320": "StatLib (analcatdata)",
    "heart-disease-270": "UCI (Statlog)",
    "heart-disease-hungarian-261": "UCI",
    "irish-education-438": "StatLib",
    "penguins-333": "R package palmerpenguins",
    "scat-91": "R package caret",
    "south-african-heart-462": "ESL / R package ElemStatLearn",
}
"""Where every dataset comes from (DATASETS.md gives the details)."""
SEEN_AT_SEED_0 = (
    ("auto-mpg-origin-392", "automobile-159", "cats-144", "hall-of-fame-1320", "penguins-333",
     "scat-91"),
    ("college-private-777", "arrhythmia-420", "credit-data-4037", "german-1000",
     "heart-disease-hungarian-261", "irish-education-438", "south-african-heart-462"),
)  # fmt: skip
"""The submitted article (seed 0): ≥ 93 random subsets as good as D; ≤ 10."""
SWEEP = (2, 5, 10, 20, 40)
"""The divisors of the whole-dataset sweep (the removed share over p)."""
CONTRASTS = 2
"""Datasets of the ≤ 10 group added to the decile analysis (the lowest median counts)."""


@dataclass(frozen=True)
class DatasetInfo:
    """A dataset of the grid."""

    id: str
    short: str
    m: int
    quantitative: int
    """|I| after the set-up (the target excluded)."""
    nominal: int
    """|J| after the set-up (the class included)."""
    target: str
    unit: str
    source: str
    family: str
    """The family folder of the dataset files."""


@dataclass
class Material:
    """Everything the outputs are built from."""

    datasets: list[DatasetInfo]
    rows: list[dict[str, Any]]
    """Every row of every stage, with ``mae_ratio`` (to T of the same seed, k and rule)."""
    random: list[dict[str, Any]]
    events: list[dict[str, Any]]
    seeds: dict[str, list[int]]
    """Stage → the seeds complete for every dataset."""
    timing: list[dict[str, Any]] = field(default_factory=list)
    scaling: list[dict[str, Any]] = field(default_factory=list)
    machine: dict[str, Any] = field(default_factory=dict)
    whole: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    """Whole-dataset analyses by name (``decomposition``, ``small_spread``, ``gower``, …)."""
    deciles: list[dict[str, Any]] = field(default_factory=list)
    decile_errors: list[dict[str, Any]] = field(default_factory=list)
    removed: list[dict[str, Any]] = field(default_factory=list)
    orders: dict[str, list[str]] = field(default_factory=dict)
    """``T1`` / ``T2`` → the visiting order π of the six-object example; ``T1 candidates`` / ``T2
    candidates`` → the candidates of its rounds."""
    cells: dict[str, int] = field(default_factory=dict)
    """Stage → the number of cells read."""
    code: str = ""
    """The code fingerprint of the cells."""
    cost: dict[str, dict[str, float]] = field(default_factory=dict)
    """Stage → cells, seconds per part (summed over the cells), worker seconds, peak memory."""

    def short(self, dataset: str) -> str:
        """The article's name of a dataset."""
        return SHORT_NAMES.get(dataset, dataset)

    @property
    def ids(self) -> list[str]:
        """The dataset ids in the order of the tables."""
        return [info.id for info in self.datasets]


def _entries(root: Path | None, names: Sequence[str]) -> list[CatalogEntry]:
    catalog = project_catalog(root)
    if catalog is None:
        raise DatasetError("the dataset folder is not found")
    entries = list(catalog.folder_entries())
    return [entry for entry in entries if not names or entry.id in names]


def dataset_info(entry: CatalogEntry, data: Dataset) -> DatasetInfo:
    """The description of a dataset for the tables."""
    spec = target_for(entry.name)
    return DatasetInfo(
        entry.id,
        SHORT_NAMES.get(entry.id, entry.name),
        data.m,
        int(data.quantitative.sum()),
        int(data.nominal.sum()),
        (spec.label if spec.label == spec.name else f"{spec.label} ({spec.name})")
        if spec
        else data.target_name,
        spec.unit if spec else data.target_unit,
        SOURCES.get(entry.id, ""),
        entry.family,
    )


def with_ratios(
    rows: Iterable[dict[str, Any]], reference: Iterable[dict[str, Any]]
) -> list[dict[str, Any]]:
    """The rows with ``mae_ratio``: MAE over the MAE of T (same dataset, seed, k and rule).

    T is taken from ``reference`` (the rows of T of the same stage, or of the main stage for a
    stage without T).
    """
    whole = {
        (r["dataset"], r["seed"], r["k"], r["tie_rule"]): r["mae"]
        for r in reference
        if r["method"] == WHOLE
    }
    found = []
    for row in rows:
        t = whole.get((row["dataset"], row["seed"], row["k"], row["tie_rule"]))
        ratio = row["mae"] / t if t else float("nan")
        found.append({**row, "mae_ratio": ratio})
    return found


def complete_seeds(cells: Iterable[Any], datasets: Sequence[str]) -> list[int]:
    """The seeds saved for every dataset."""
    by_seed: dict[int, set[str]] = defaultdict(set)
    for cell in cells:
        by_seed[cell.seed].add(cell.dataset)
    return sorted(seed for seed, found in by_seed.items() if set(datasets) <= found)


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def gather(
    out: Path,
    *,
    root: Path | None = None,
    datasets: Sequence[str] = (),
    seeds: Sequence[int] = tuple(range(10)),
    progress: Callable[[str], None] | None = None,
) -> Material:
    """Read the saved cells and measurements under ``out`` and run the whole-dataset analyses."""
    report = progress or (lambda line: None)
    entries = _entries(root, datasets)
    ids = [entry.id for entry in entries]
    code = code_fingerprint()
    cells = {
        name: load_stage(out, name, ids, seeds, arrays=(name == "main"), fingerprint=code)
        for name in STAGES
    }
    main_rows = [row for cell in cells["main"] for row in cell.rows]
    rows = with_ratios(main_rows, main_rows)
    no_class = [row for cell in cells["no-class"] for row in cell.rows]
    rows += with_ratios(no_class, no_class)
    rows += with_ratios([row for cell in cells["decrement"] for row in cell.rows], main_rows)
    random = [row for stage in cells.values() for cell in stage for row in cell.random]
    events = [
        {"stage": cell.stage, "dataset": cell.dataset, "seed": cell.seed, "event": event}
        for stage in cells.values()
        for cell in stage
        for event in cell.events
    ]
    material = Material(
        datasets=[],
        rows=rows,
        random=random,
        events=events,
        seeds={name: complete_seeds(found, ids) for name, found in cells.items()},
        cells={name: len(found) for name, found in cells.items()},
        code=code,
    )
    timing_folder = out / "timing"
    for entry in entries:
        found = _load_json(timing_folder / f"{entry.id}.json")
        if found:
            material.timing.extend(found)
    material.scaling = _load_json(timing_folder / "scalability.json") or []
    material.machine = _load_json(timing_folder / "machine.json") or {}

    predictions: dict[str, dict[int, dict[str, FloatArray]]] = defaultdict(dict)
    wanted = {
        key_of("D", "1111", 10, 1, "average"): "D (1111)",
        key_of("D", "2111", 10, 1, "average"): "D (2111)",
        key_of(WHOLE, "", "", 1, "average"): "T",
    }
    for cell in cells["main"]:
        predictions[cell.dataset][cell.seed] = {
            label: cell.predictions[key] for key, label in wanted.items() if key in cell.predictions
        }
    material.cost = {name: stage_cost(found) for name, found in cells.items()}
    del cells
    _whole_analyses(material, entries, predictions, report)
    return material


def stage_cost(cells: Sequence[Any]) -> dict[str, float]:
    """The compute of a stage: cells, seconds per part summed, worker seconds, peak memory (MB)."""
    parts: dict[str, float] = defaultdict(float)
    for cell in cells:
        for part, value in cell.seconds.items():
            parts[f"{part}_s"] += float(value)
    return {
        "cells": float(len(cells)),
        **parts,
        "worker_s": sum(float(cell.extra.get("worker_seconds", 0.0)) for cell in cells),
        "peak_memory_mb": max(
            (float(cell.extra.get("peak_memory_mb", 0.0)) for cell in cells), default=0.0
        ),
    }


def decile_datasets(material: Material) -> list[str]:
    """The six datasets of the submitted article's ≥ 93 group and two contrasting ones.

    The contrasting ones are the datasets of the ≤ 10 group with the lowest median count of
    random subsets as good as D (1111, p = 10, k = 1, the rule ``average``) over the seeds.
    """
    counts: dict[str, list[int]] = defaultdict(list)
    for row in material.random:
        if (
            row["stage"] == "main"
            and row["set"] == "D"
            and row["variant"] == "1111"
            and row["tie_rule"] == "average"
        ):
            counts[row["dataset"]].append(int(row["as_good_mae"]))
    low = [name for name in SEEN_AT_SEED_0[1] if counts.get(name)]
    low.sort(key=lambda name: (float(np.median(counts[name])), name))
    return [name for name in SEEN_AT_SEED_0[0] if name in material.ids] + low[:CONTRASTS]


def _whole_analyses(
    material: Material,
    entries: Sequence[CatalogEntry],
    predictions: Mapping[str, Mapping[int, Mapping[str, FloatArray]]],
    report: Callable[[str], None],
) -> None:
    """The analyses on whole datasets (fills ``material.whole``, the deciles, the orders)."""
    config = ExperimentConfig()
    whole: dict[str, list[dict[str, Any]]] = defaultdict(list)
    loaded: dict[str, tuple[Dataset, FloatArray]] = {}
    for entry in entries:
        data = load_dataset(entry, STAGES["main"])
        material.datasets.append(dataset_info(entry, data))
        rho = step0(config, data).matrix
        loaded[entry.id] = (data, rho)
        for code in ("1111", "2111"):
            run = analyses.whole_run(rho, data, entry.id, code, 10)
            whole["decomposition"].append(analyses.decomposition(run))
            for rule in ("index", "average"):
                whole["in_sample"].append(analyses.in_sample(rho, data.y, run, rule))
        whole["small_spread"].append(analyses.small_spread(rho, data, entry.id))
        for code in ("1111", "2111"):
            for p in SWEEP:
                counts = analyses.whole_run(rho, data, entry.id, code, p).counts()
                removed = counts["R"]
                whole["sweep"].append(
                    {"dataset": entry.id, "variant": code, "p": p, "R": removed,
                     "removed_share": None if removed is None else removed / data.m}
                )  # fmt: skip
        whole["gower"].append(analyses.gower_check(data, entry.id, config))
        whole["ties"].append({"dataset": entry.id, **analyses.nearest_ties(rho)})
        report(f"outputs: whole-dataset analyses of {entry.id}")
    material.whole = dict(whole)
    for dataset in decile_datasets(material):
        if dataset not in loaded:
            continue
        data, rho = loaded[dataset]
        for code in ("1111", "2111"):
            run = analyses.whole_run(rho, data, dataset, code, 10)
            material.deciles.extend(analyses.decile_rows(rho, data, dataset, run))
            material.removed.append(
                {"dataset": dataset, "variant": code, **analyses.removed_distances(rho, run)}
            )
        if dataset in predictions:
            material.decile_errors.extend(
                analyses.decile_errors(
                    data.y, predictions[dataset], ("D (1111)", "D (2111)", "T"), dataset
                )
            )
    loaded.clear()
    material.orders = six_object_orders()


def six_object_orders() -> dict[str, list[str]]:
    """The visiting order π of the six-object example under T1 and T2 (1111 / 1112, p = 10)."""
    catalog = project_catalog()
    entry = catalog.default if catalog is not None else None
    if entry is None:  # pragma: no cover - the default dataset is built in
        return {}
    data = entry.load()
    rho = step0(ExperimentConfig(), data).matrix
    found = {}
    for name, code in (("T1", "1111"), ("T2", "1112")):
        result = analyses.whole_run(rho, data, "default", code, 10).result
        assert result is not None
        found[name] = [data.object_ids[i] for i in analyses.visiting_order(result)]
        found[f"{name} candidates"] = [data.object_ids[i] for i in analyses.candidates(result)]
    return found


__all__ = [
    "CONTRASTS",
    "SEEN_AT_SEED_0",
    "SHORT_NAMES",
    "SOURCES",
    "SWEEP",
    "DatasetInfo",
    "Material",
    "complete_seeds",
    "dataset_info",
    "decile_datasets",
    "gather",
    "six_object_orders",
    "stage_cost",
    "with_ratios",
]
