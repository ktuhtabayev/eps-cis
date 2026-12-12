"""The resumable, parallel execution of the grid (ADR-035).

Every cell (stage, dataset, seed) is saved as it finishes, as ``seed-<s>.json`` (the rows, the
random subsets, the fallbacks, the times) and ``seed-<s>.npz`` (the folds, the baselines' subsets,
the pooled predictions for k = 1), under

    <out>/cache/<stage>/<settings>-<code>/<dataset>/

where ``<settings>`` hashes the stage and its configuration and ``<code>`` fingerprints the
modules that compute (the core, the data, the configuration, the evaluation and the grid). A run
skips every cell already saved under the same key, so an interrupted run resumes where it
stopped, and a change of the computing code starts a new cache instead of mixing results.

The cells run in worker processes (default: the logical cores − 1), each with one BLAS thread and
a fresh process per cell; the largest datasets start first, and a cell starts only while the
estimated memory of the running cells stays within the budget: 70 % of the memory available
now plus the estimates of the running cells (``psutil``; 4 GB without it).
"""

from __future__ import annotations

import ast
import hashlib
import json
import logging
import multiprocessing
import os
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from eps_cis.data.catalog import CatalogEntry, project_catalog
from eps_cis.errors import DatasetError
from eps_cis.services.revision.grid import STAGES, Cell, Stage, load_dataset, run_cell, stage_key
from eps_cis.services.revision.provenance import PACKAGE_ROOT

log = logging.getLogger(__name__)

COMPUTING = (
    "core/*.py",
    "data/*.py",
    "data/datasets/*.csv",
    "config/*.py",
    "errors.py",
    "services/evaluation.py",
    "services/experiment.py",
    "services/revision/grid.py",
)
"""The package files whose bytes decide the numbers of a cell (the cache key)."""
THREAD_VARIABLES = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)
"""Environment variables that set the BLAS threads of a worker."""
BYTES_PER_PAIR = 64.0
"""Estimated peak memory of a cell per pair of objects (m² pairs), from the pilot."""
BASE_BYTES = 80e6
"""Estimated memory of a worker process without data (the pilot: 54 MB on Cats)."""
BUDGET_SHARE = 0.7
"""The share of the memory that the running cells may use."""
FALLBACK_BUDGET = 4e9
"""The memory budget when ``psutil`` is not installed."""


class _Wording(ast.NodeTransformer):
    """Blank what never changes a number: docstrings and the text of errors and log messages."""

    LOGGING = frozenset({"debug", "info", "warning", "error", "exception", "critical"})

    def _blank(self, node: ast.AST) -> ast.AST:
        for child in ast.walk(node):
            if isinstance(child, ast.Constant) and isinstance(child.value, str):
                child.value = ""
        return node

    def visit_Raise(self, node: ast.Raise) -> ast.AST:
        return self._blank(node)

    def visit_Call(self, node: ast.Call) -> ast.AST:
        function = node.func
        if isinstance(function, ast.Attribute) and function.attr in self.LOGGING:
            return self._blank(node)
        return self.generic_visit(node)

    def generic_visit(self, node: ast.AST) -> ast.AST:
        body = getattr(node, "body", None)
        if (
            isinstance(body, list)
            and body
            and isinstance(body[0], ast.Expr)
            and isinstance(body[0].value, ast.Constant)
            and isinstance(body[0].value.value, str)
        ):
            body[0].value.value = ""
        return super().generic_visit(node)


def computing_form(source: str) -> str:
    """The code of a module without its wording: docstrings, comments, error and log texts.

    Two versions of a module that differ only in their wording have the same computing form.
    """
    tree = _Wording().visit(ast.parse(source))
    return ast.dump(tree, annotate_fields=False, include_attributes=False)


def code_fingerprint(root: Path = PACKAGE_ROOT) -> str:
    """SHA-256 over the computing modules (:data:`COMPUTING`), the cache key of the cells.

    A Python module enters in its :func:`computing_form`, a data file byte for byte (line ends
    normalised): a change of wording keeps the cache, a change of the computation starts a new one.
    """
    digest = hashlib.sha256()
    files = sorted({path for pattern in COMPUTING for path in root.glob(pattern)})
    for path in files:
        data = path.read_bytes().replace(b"\r\n", b"\n")
        if path.suffix == ".py":
            data = computing_form(data.decode("utf-8")).encode("utf-8")
        digest.update(path.relative_to(root).as_posix().encode("utf-8") + b"\0" + data + b"\0")
    return digest.hexdigest()


@dataclass(frozen=True)
class Task:
    """One cell to run."""

    stage: str
    dataset: str
    seed: int
    m: int

    @property
    def label(self) -> str:
        """``main · credit-data-4037 · seed 3``."""
        return f"{self.stage} · {self.dataset} · seed {self.seed}"

    def memory(self) -> float:
        """The estimated peak memory of the cell, in bytes."""
        train = self.m - self.m // 10
        return BASE_BYTES + BYTES_PER_PAIR * float(train) * float(train)


def cache_folder(out: Path, stage: Stage, fingerprint: str | None = None) -> Path:
    """The folder of a stage's cells under ``out``."""
    code = (fingerprint or code_fingerprint())[:12]
    return out / "cache" / stage.name / f"{stage_key(stage)}-{code}"


def cell_paths(folder: Path, dataset: str, seed: int) -> tuple[Path, Path]:
    """The JSON and NPZ files of a cell."""
    base = folder / dataset / f"seed-{seed}"
    return base.with_suffix(".json"), base.with_suffix(".npz")


def save_cell(cell: Cell, folder: Path, extra: Mapping[str, Any] | None = None) -> Path:
    """Write a cell (the NPZ first, then the JSON that marks it complete); return the JSON."""
    json_path, npz_path = cell_paths(folder, cell.dataset, cell.seed)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray[Any, Any]] = {}
    index: dict[str, Any] = {"predictions": {}, "baselines": {}, "folds": []}
    for number, fold in enumerate(cell.folds):
        arrays[f"f{number}"] = np.asarray(fold, dtype=np.int64)
        index["folds"].append(f"f{number}")
    for number, (key, subset) in enumerate(sorted(cell.baseline_subsets.items())):
        arrays[f"b{number}"] = np.asarray(subset, dtype=np.int64)
        index["baselines"][key] = f"b{number}"
    for number, (key, values) in enumerate(sorted(cell.predictions.items())):
        arrays[f"p{number}"] = np.asarray(values, dtype=np.float64)
        index["predictions"][key] = f"p{number}"
    temporary = npz_path.with_name(npz_path.stem + ".tmp.npz")
    np.savez_compressed(temporary, **arrays)  # type: ignore[arg-type]
    temporary.replace(npz_path)
    data = {**cell.as_data(), "arrays": index, **(dict(extra) if extra else {})}
    text = json.dumps(data, ensure_ascii=False, indent=1, allow_nan=True)
    temporary_json = json_path.with_name(json_path.stem + ".tmp.json")
    temporary_json.write_text(text + "\n", encoding="utf-8", newline="\n")
    temporary_json.replace(json_path)
    return json_path


def load_cell(folder: Path, dataset: str, seed: int, *, arrays: bool = True) -> Cell | None:
    """A saved cell, or ``None`` when it is not (completely) saved."""
    json_path, npz_path = cell_paths(folder, dataset, seed)
    if not json_path.is_file():
        return None
    data = json.loads(json_path.read_text(encoding="utf-8"))
    cell = Cell(
        data["dataset"],
        int(data["seed"]),
        data["stage"],
        int(data["m"]),
        rows=data["rows"],
        random=data["random"],
        events=data["events"],
        seconds=data["seconds"],
    )
    cell.extra = {key: data[key] for key in ("peak_memory_mb", "worker_seconds") if key in data}
    if arrays and npz_path.is_file():
        index = data["arrays"]
        with np.load(npz_path) as stored:
            cell.folds = [stored[name] for name in index["folds"]]
            cell.baseline_subsets = {key: stored[name] for key, name in index["baselines"].items()}
            cell.predictions = {key: stored[name] for key, name in index["predictions"].items()}
    return cell


def peak_memory_mb() -> float | None:
    """The peak memory of this process (MB), when ``psutil`` can tell."""
    try:
        import psutil  # optional
    except ImportError:  # pragma: no cover - psutil is in the analysis extra
        return None
    info = psutil.Process().memory_info()
    peak = getattr(info, "peak_wset", None) or getattr(info, "rss", None)
    return None if peak is None else float(peak) / 2**20


def available_memory() -> float:
    """The memory available now (bytes); :data:`FALLBACK_BUDGET` without ``psutil``."""
    try:
        import psutil  # optional
    except ImportError:  # pragma: no cover - psutil is in the analysis extra
        return FALLBACK_BUDGET
    return float(psutil.virtual_memory().available)


def single_thread_environment() -> None:
    """One BLAS thread in every process started from now on."""
    for name in THREAD_VARIABLES:
        os.environ[name] = "1"


def _entries(root: Path | None, names: Sequence[str] | None) -> list[CatalogEntry]:
    catalog = project_catalog(root)
    if catalog is None:
        raise DatasetError("the dataset folder is not found (run eps-cis revision in the project)")
    entries = list(catalog.folder_entries())
    if not names:
        return entries
    chosen = []
    for name in names:
        found = catalog.find(name)
        if found is None:
            raise DatasetError(f"unknown dataset {name!r}")
        chosen.append(found)
    return chosen


def dataset_entries(
    root: Path | None = None, names: Sequence[str] | None = None
) -> list[CatalogEntry]:
    """The datasets of the grid: the folder's 16 (or those named), in the folder's order."""
    return _entries(root, names)


def run_task(task: Task, out: str, root: str | None, fingerprint: str) -> dict[str, Any]:
    """Run and save one cell (in a worker process); return its summary."""
    start = time.perf_counter()
    stage = STAGES[task.stage]
    entries = _entries(Path(root) if root else None, [task.dataset])
    data = load_dataset(entries[0], stage)
    cell = run_cell(data, task.dataset, stage, task.seed)
    seconds = time.perf_counter() - start
    peak = peak_memory_mb()
    extra = {"peak_memory_mb": peak, "worker_seconds": round(seconds, 3), "code": fingerprint}
    save_cell(cell, cache_folder(Path(out), stage, fingerprint), extra)
    return {
        "task": task.label,
        "seconds": seconds,
        "peak_memory_mb": peak,
        "events": len(cell.events),
    }


def plan(
    entries: Iterable[CatalogEntry],
    stages: Sequence[str],
    seeds: Sequence[int],
    out: Path,
    fingerprint: str,
) -> tuple[list[Task], int]:
    """The cells not yet saved (largest datasets first) and the number already saved."""
    todo: list[Task] = []
    done = 0
    listed = list(entries)
    for name in stages:
        stage = STAGES[name]
        folder = cache_folder(out, stage, fingerprint)
        for entry in listed:
            m = entry.lab().m
            for seed in seeds:
                if cell_paths(folder, entry.id, seed)[0].is_file():
                    done += 1
                else:
                    todo.append(Task(name, entry.id, seed, m))
    order = {name: number for number, name in enumerate(stages)}
    todo.sort(key=lambda task: (order[task.stage], -task.m, task.seed, task.dataset))
    return todo, done


def default_workers() -> int:
    """The logical cores − 1 (at least 1)."""
    return max(1, (os.cpu_count() or 2) - 1)


def run_grid(
    tasks: Sequence[Task],
    out: Path,
    *,
    root: Path | None = None,
    workers: int | None = None,
    budget: float | None = None,
    fingerprint: str | None = None,
    progress: Callable[[str], None] | None = None,
) -> list[dict[str, Any]]:
    """Run ``tasks`` in parallel, saving every cell as it finishes.

    Args:
        tasks: The cells (from :func:`plan`).
        out: The output folder (``exports/revision``).
        root: The project folder (its ``datasets/``).
        workers: Worker processes; :func:`default_workers` by default.
        budget: Memory budget in bytes; by default, before each start, 70 % of the memory
            available now plus the estimates of the running cells (memory freed by other
            programs is used, memory they take is left to them).
        fingerprint: The code fingerprint (:func:`code_fingerprint` by default).
        progress: Receives one line per finished cell.

    Returns:
        The summary of every finished cell.

    Raises:
        Exception: The first failure of a cell, after the running cells have finished.
    """
    code = fingerprint or code_fingerprint()
    count = workers or default_workers()
    report = progress or (lambda line: log.info("%s", line))
    single_thread_environment()
    pending = list(tasks)
    running: dict[Future[dict[str, Any]], Task] = {}
    finished: list[dict[str, Any]] = []
    failure: BaseException | None = None
    started = time.perf_counter()
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(count, mp_context=context, max_tasks_per_child=1) as pool:
        while pending or running:
            while pending and len(running) < count and failure is None:
                used = sum(task.memory() for task in running.values())
                limit = budget if budget is not None else BUDGET_SHARE * (available_memory() + used)
                fits = [t for t in pending if not running or used + t.memory() <= limit]
                if not fits:
                    break
                task = fits[0]
                pending.remove(task)
                future = pool.submit(run_task, task, str(out), str(root) if root else None, code)
                running[future] = task
            if not running:
                break
            done, _ = wait(running, return_when=FIRST_COMPLETED)
            for future in done:
                task = running.pop(future)
                try:
                    summary = future.result()
                except Exception as error:  # reported after the others finish
                    report(f"FAILED {task.label}: {error!r}")
                    failure = failure or error
                    continue
                finished.append(summary)
                elapsed = time.perf_counter() - started
                memory = summary["peak_memory_mb"]
                report(
                    f"[{len(finished)}/{len(tasks)}] {task.label}: {summary['seconds']:.1f} s"
                    + (f", peak {memory:.0f} MB" if memory else "")
                    + (f", {summary['events']} fallbacks" if summary["events"] else "")
                    + f" · elapsed {elapsed / 60:.1f} min"
                )
            if failure is not None:
                pending.clear()
    if failure is not None:
        raise failure
    return finished


def load_stage(
    out: Path,
    stage: str,
    datasets: Sequence[str],
    seeds: Sequence[int],
    *,
    arrays: bool = False,
    fingerprint: str | None = None,
) -> list[Cell]:
    """Every saved cell of a stage for the datasets and seeds (missing cells left out)."""
    folder = cache_folder(out, STAGES[stage], fingerprint)
    found = []
    for dataset in datasets:
        for seed in seeds:
            cell = load_cell(folder, dataset, seed, arrays=arrays)
            if cell is not None:
                found.append(cell)
    return found


__all__ = [
    "COMPUTING",
    "Task",
    "cache_folder",
    "cell_paths",
    "code_fingerprint",
    "computing_form",
    "dataset_entries",
    "default_workers",
    "load_cell",
    "load_stage",
    "peak_memory_mb",
    "plan",
    "run_grid",
    "run_task",
    "save_cell",
    "single_thread_environment",
]
