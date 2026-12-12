r"""Run folders: a saved ε-CIS run that can be listed, reopened and repeated (ADR-018).

``runs/<YYYYMMDD_HHMMSS>_<config hash[:8]>/``:

``manifest.yaml``
    the versions (package, Python, numpy), the hashes of the configuration and the dataset, the
    metric chosen, the readings with every non-literal one flagged, the result in brief (ε, |R|,
    |D|, iterations) and the SHA-256 of every file of the folder;
``config.yaml``
    the configuration that was run;
``dataset.json``
    the sample exactly (features, target, types, names, ids, source rows, the lab table) — the run
    does not depend on the file it was read from;
``result.json``
    ε and Step 1 (g, r, 1/r, the queue), the trace of every iteration, R and D;
``selected.dat|csv``, ``reduced.dat|csv``
    R (selected, removed) and D = E₀ \ R (the reduced sample) in the author's lab layout.

Paths in the manifest are relative to the project (ADR-016). :func:`load_run` repeats the run from
``config.yaml`` and ``dataset.json`` and checks that it gives the stored R and D.
"""

from __future__ import annotations

import hashlib
import json
import platform
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from eps_cis import __version__
from eps_cis.config.io import config_hash, dumps, load_config
from eps_cis.data.schema import Dataset, FeatureType, LabOrigin, LabTable
from eps_cis.data.writers import write_extended
from eps_cis.errors import EpsCISError
from eps_cis.notation import object_set
from eps_cis.services.experiment import ExperimentResult, run_experiment

MANIFEST = "manifest.yaml"
CONFIG = "config.yaml"
DATASET = "dataset.json"
RESULT = "result.json"
STEMS = {"selected": "R · selected (removed)", "reduced": "D = E₀ \\ R · reduced sample"}
"""The dataset files of a run and what they hold."""


class RunError(EpsCISError, RuntimeError):
    """A run folder is missing, incomplete, or does not repeat its stored result."""


@dataclass(frozen=True)
class RunInfo:
    """A run folder in brief (``eps-cis runs`` and the GUI)."""

    folder: Path
    created: str
    dataset: str
    p: int
    """The divisor p of ε."""
    reading: str
    selected: int
    reduced: int
    iterations: int


def run_id(experiment: ExperimentResult, when: datetime | None = None) -> str:
    """``20261128_104107_1a2b3c4d`` — the folder name of a run."""
    moment = when or datetime.now(UTC)
    return f"{moment:%Y%m%d_%H%M%S}_{config_hash(experiment.config)[:8]}"


def dataset_to_data(dataset: Dataset) -> dict[str, Any]:
    """The dataset as plain data (exact floats)."""
    data: dict[str, Any] = {
        "name": dataset.name,
        "X": dataset.X.tolist(),
        "y": dataset.y.tolist(),
        "feature_types": [t.value for t in dataset.feature_types],
        "feature_names": list(dataset.feature_names),
        "feature_labels": list(dataset.feature_labels),
        "object_ids": list(dataset.object_ids),
        "target_name": dataset.target_name,
        "target_label": dataset.target_label,
        "target_unit": dataset.target_unit,
        "categories": {key: list(value) for key, value in dataset.categories.items()},
        "source_rows": list(dataset.source_rows),
        "source": dataset.source,
        "lab": None,
    }
    if dataset.origin is not None:
        lab = dataset.origin.lab
        data["lab"] = {
            "values": lab.values.tolist(),
            "labels": lab.labels.tolist(),
            "flags": list(lab.flags),
            "c": lab.c,
            "target": dataset.origin.target,
            "class_as_feature": dataset.origin.class_as_feature,
        }
    return data


def dataset_from_data(data: dict[str, Any]) -> Dataset:
    """The dataset of :func:`dataset_to_data`."""
    lab = data.get("lab")
    origin = None
    if lab is not None:
        origin = LabOrigin(
            LabTable(
                np.array(lab["values"]), np.array(lab["labels"]), tuple(lab["flags"]), lab["c"]
            ),
            int(lab["target"]),
            bool(lab["class_as_feature"]),
        )
    return Dataset(
        X=np.array(data["X"], dtype=np.float64),
        y=np.array(data["y"], dtype=np.float64),
        feature_types=tuple(FeatureType(t) for t in data["feature_types"]),
        feature_names=tuple(data["feature_names"]),
        feature_labels=tuple(data["feature_labels"]),
        object_ids=tuple(data["object_ids"]),
        name=data["name"],
        target_name=data["target_name"],
        target_label=data["target_label"],
        target_unit=data["target_unit"],
        categories={key: tuple(value) for key, value in data["categories"].items()},
        source_rows=tuple(data["source_rows"]),
        source=data["source"],
        origin=origin,
    )


def result_to_data(experiment: ExperimentResult) -> dict[str, Any]:
    """ε, Step 1, the trace, R and D as plain data."""
    result = experiment.result
    c = result.characteristics
    return {
        "p": c.p,
        "epsilon": c.epsilon,
        "readings": result.readings.code,
        "step1": {
            "g": c.g.tolist(),
            "r": c.r.tolist(),
            "priority": [None if np.isnan(v) else float(v) for v in c.priority],
            "order": c.order.tolist(),
        },
        "iterations": [
            {
                "t": record.t,
                "selected": record.selected,
                "L": record.L.tolist(),
                "decision": record.decision.value,
                "lowered": record.lowered.tolist(),
                "g_before": record.g_before.tolist(),
                "removed": record.removed.tolist(),
            }
            for record in result.iterations
        ],
        "selected": result.selected.tolist(),
        "reduced": result.reduced.tolist(),
    }


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, data: object) -> None:
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n"
    )


def versions() -> dict[str, str]:
    """The versions a run records: the package, Python and numpy."""
    return {"eps_cis": __version__, "python": platform.python_version(), "numpy": np.__version__}


def save_run(experiment: ExperimentResult, runs_dir: Path | None = None) -> Path:
    """Write a run folder and return it.

    Args:
        experiment: The run.
        runs_dir: The folder of the runs; the configuration's ``output.runs_dir`` by default.
    """
    root = runs_dir if runs_dir is not None else Path(experiment.config.output.runs_dir)
    folder = root / run_id(experiment)
    suffix = 1
    while folder.exists():
        suffix += 1
        folder = root / f"{run_id(experiment)}-{suffix}"
    folder.mkdir(parents=True)
    (folder / CONFIG).write_text(dumps(experiment.config), encoding="utf-8", newline="\n")
    _write_json(folder / DATASET, dataset_to_data(experiment.dataset))
    _write_json(folder / RESULT, result_to_data(experiment))
    for fmt in experiment.config.output.dataset_formats:
        write_extended(experiment.selected_dataset, folder / f"selected.{fmt}")
        write_extended(experiment.reduced_dataset, folder / f"reduced.{fmt}")
    result = experiment.result
    manifest = {
        "eps_cis_run": 1,
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "versions": versions(),
        "config_hash": config_hash(experiment.config),
        "dataset": {
            "name": experiment.dataset.name,
            "source": experiment.dataset.source,
            "content_hash": experiment.dataset.content_hash(),
            "m": experiment.dataset.m,
            "n": experiment.dataset.n,
            "target": experiment.dataset.target_name,
            "type": experiment.dataset.dataset_type.value,
        },
        "metric": experiment.metric,
        "preset": experiment.preset,
        "readings": result.readings.label,
        "non_literal": [f"⚠ {note.switch}: {note.statement}" for note in experiment.notes],
        "p": result.p,
        "epsilon": result.epsilon,
        "result": {
            "selected": int(result.selected.size),
            "reduced": int(result.reduced.size),
            "iterations": len(result.iterations),
            "R": object_set(result.selected) if experiment.dataset.m <= 60 else None,
            "D": object_set(result.reduced) if experiment.dataset.m <= 60 else None,
        },
        "files": {
            path.name: _sha256(path) for path in sorted(folder.iterdir()) if path.name != MANIFEST
        },
    }
    (folder / MANIFEST).write_text(
        yaml.safe_dump(manifest, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
        newline="\n",
    )
    return folder


def read_manifest(folder: Path) -> dict[str, Any]:
    """The manifest of a run folder.

    Raises:
        RunError: No readable manifest.
    """
    path = folder / MANIFEST
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as error:
        raise RunError(f"{folder.name}: no readable {MANIFEST} ({error})") from error
    if not isinstance(data, dict) or "eps_cis_run" not in data:
        raise RunError(f"{folder.name}: {MANIFEST} is not an ε-CIS run manifest")
    return data


def verify_files(folder: Path) -> list[str]:
    """The files whose SHA-256 differs from the manifest (or that are missing)."""
    manifest = read_manifest(folder)
    problems = []
    for name, digest in manifest.get("files", {}).items():
        path = folder / name
        if not path.is_file():
            problems.append(f"{name}: missing")
        elif _sha256(path) != digest:
            problems.append(f"{name}: changed since the run")
    return problems


def load_run(folder: Path) -> ExperimentResult:
    """Repeat a saved run and check that it gives the stored R and D.

    Raises:
        RunError: The folder is incomplete, a file changed, or the run gives another result.
    """
    manifest = read_manifest(folder)
    problems = verify_files(folder)
    if problems:
        raise RunError(f"{folder.name}: " + "; ".join(problems))
    config = load_config(folder / CONFIG)
    dataset = dataset_from_data(json.loads((folder / DATASET).read_text(encoding="utf-8")))
    stored = json.loads((folder / RESULT).read_text(encoding="utf-8"))
    experiment = run_experiment(config, dataset=dataset)
    if (
        experiment.result.selected.tolist() != stored["selected"]
        or experiment.result.reduced.tolist() != stored["reduced"]
    ):
        raise RunError(f"{folder.name}: the run no longer gives the stored R and D")
    if manifest["config_hash"] != config_hash(config):
        raise RunError(f"{folder.name}: the configuration does not match the manifest")
    return experiment


def list_runs(runs_dir: Path) -> list[RunInfo]:
    """The run folders under ``runs_dir``, newest first (unreadable folders are skipped)."""
    if not runs_dir.is_dir():
        return []
    found = []
    for folder in sorted((p for p in runs_dir.iterdir() if p.is_dir()), reverse=True):
        try:
            manifest = read_manifest(folder)
        except RunError:
            continue
        result = manifest["result"]
        found.append(
            RunInfo(
                folder,
                str(manifest["created"]),
                str(manifest["dataset"]["name"]),
                int(manifest["p"] if "p" in manifest else manifest["k"]),  # k: before 1.0
                str(manifest["readings"]),
                int(result["selected"]),
                int(result["reduced"]),
                int(result["iterations"]),
            )
        )
    return found


def latest_run(runs_dir: Path) -> Path | None:
    """The newest run folder, if any."""
    runs = list_runs(runs_dir)
    return runs[0].folder if runs else None
