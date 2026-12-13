"""Run time and memory: per dataset and fold, and the scalability on Credit-Data (ADR-035).

Measured sequentially, one dataset at a time in a fresh process with one BLAS thread, after the
grid (nothing else of the command runs at the same time):

per fold of seed 0, every dataset
    Step 0 (the scaling constants and ρ of T, and ρ from V to T); the selection — ε-CIS (variant
    1111, p = 10) split into Step 1 (ε, g, r: the characteristics) and Steps 2–7 (the peeling),
    and every baseline; the prediction of V with k = 1 and k = 9 from D, every baseline's subset
    and T. Every time is the median of 3 repetitions, as wall time (``perf_counter``) and CPU time
    (``process_time``). The peak memory of each operation is measured by ``tracemalloc`` in a
    separate, untimed repetition; the resident memory (RSS) of the process is recorded when
    ``psutil`` is installed.
scalability
    Credit-Data subsamples of m ∈ {500, 1000, 2000, 4037} objects, 5 draws each (a draw of 4037 is
    the whole dataset): the fit time (Step 0 + the selection) and its peak memory for ε-CIS and
    every baseline; the slope of log time against log m (least squares) per method.
"""

from __future__ import annotations

import json
import multiprocessing
import os
import platform
import statistics
import time
import tracemalloc
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from eps_cis.config import ExperimentConfig
from eps_cis.core.algorithm import run_steps
from eps_cis.core.baselines import seeded_params, select_baseline
from eps_cis.core.characteristics import compute_characteristics
from eps_cis.core.readings import Readings
from eps_cis.core.regression import TieRule, kfold, knn_predict
from eps_cis.data import Dataset
from eps_cis.services.evaluation import BASELINE_STREAM, _complement, fit_fold, streams
from eps_cis.services.experiment import step0
from eps_cis.services.revision.grid import BASELINE_LABELS, FOLDS, STAGES, WHOLE, load_dataset
from eps_cis.services.revision.runner import dataset_entries, single_thread_environment

if TYPE_CHECKING:
    from eps_cis.services.revision.driver import RevisionSettings

REPEATS = 3
"""Repetitions of every timed operation (the median is reported)."""
HIGHLIGHT = ("credit-data-4037", "contraceptive-method-1425", "hall-of-fame-1320")
"""The datasets the report highlights."""
SCALING_DATASET = "credit-data-4037"
"""The dataset of the scalability measurement."""
SCALING_SIZES = (500, 1000, 2000, 4037)
"""The subsample sizes m."""
SCALING_DRAWS = 5
"""Subsamples per size."""
TIMING_SEED = 0
"""The seed of the folds and the subsamples."""
TIMED_NEIGHBOURS = (1, 9)
"""k of the timed predictions."""


def _rss_mb() -> float | None:
    try:
        import psutil  # optional
    except ImportError:  # pragma: no cover - psutil is in the analysis extra
        return None
    return float(psutil.Process().memory_info().rss) / 2**20


def measure(
    operation: Callable[[], object], repeats: int = REPEATS, *, memory: bool = True
) -> dict[str, float | None]:
    """Median wall and CPU time of ``repeats`` runs; the peak of one more run under tracemalloc.

    Returns:
        ``wall_s``, ``cpu_s`` (medians), ``peak_mb`` (tracemalloc; ``None`` without ``memory``)
        and ``rss_mb`` (the resident memory afterwards, ``None`` without psutil).
    """
    walls, cpus = [], []
    for _ in range(repeats):
        wall, cpu = time.perf_counter(), time.process_time()
        operation()
        walls.append(time.perf_counter() - wall)
        cpus.append(time.process_time() - cpu)
    peak = None
    if memory:
        tracemalloc.start()
        try:
            operation()
            peak = tracemalloc.get_traced_memory()[1] / 2**20
        finally:
            tracemalloc.stop()
    return {
        "wall_s": statistics.median(walls),
        "cpu_s": statistics.median(cpus),
        "peak_mb": peak,
        "rss_mb": _rss_mb(),
    }


def time_dataset(dataset_id: str, root: str | None) -> list[dict[str, Any]]:
    """Every timed operation of every fold of one dataset (seed 0; run in a worker process)."""
    stage = STAGES["main"]
    entry = dataset_entries(Path(root) if root else None, [dataset_id])[0]
    data = load_dataset(entry, stage)
    config = stage.config(ExperimentConfig())
    readings = Readings.from_code("1111")
    rows: list[dict[str, Any]] = []
    folds = kfold(streams(TIMING_SEED)(1), data.m, FOLDS)

    def add(
        fold: int, part: str, method: str, k: int | str, found: dict[str, float | None]
    ) -> None:
        rows.append(
            {
                "dataset": dataset_id,
                "m": data.m,
                "fold": fold + 1,
                "part": part,
                "method": method,
                "k": k,
                **found,
            }
        )

    for number, held_out in enumerate(folds):
        train = _complement(data.m, held_out)
        fit = fit_fold(data, config, train, held_out)
        add(
            number, "step0", "Step 0", "", measure(partial(fit_fold, data, config, train, held_out))
        )
        matrix, y_t = fit.step.matrix, fit.part.y
        c1 = compute_characteristics(matrix, y_t, p=10, readings=readings)
        result = run_steps(c1, matrix, readings)
        add(
            number,
            "selection",
            "ε-CIS Step 1",
            "",
            measure(partial(compute_characteristics, matrix, y_t, p=10, readings=readings)),
        )
        add(
            number,
            "selection",
            "ε-CIS Steps 2–7",
            "",
            measure(partial(run_steps, c1, matrix, readings)),
        )
        subsets: dict[str, np.ndarray[Any, Any]] = {"D": result.reduced}
        for name, label in BASELINE_LABELS.items():
            own = seeded_params(name, streams(TIMING_SEED)(BASELINE_STREAM, number))
            subsets[label] = select_baseline(name, matrix, y_t, own)
            selection = partial(select_baseline, name, matrix, y_t, own)
            add(number, "selection", label, "", measure(selection))
        subsets[WHOLE] = np.arange(fit.part.m)
        for label, subset in subsets.items():
            index = np.sort(subset)
            if index.size == 0:
                continue
            for k in TIMED_NEIGHBOURS:
                columns, targets = fit.rho_v[:, index], y_t[index]
                operation = partial(knn_predict, columns, targets, k, TieRule.AVERAGE)
                add(number, "prediction", label, k, measure(operation))
    return rows


def time_scaling(root: str | None) -> list[dict[str, Any]]:
    """The fit time and peak memory on Credit-Data subsamples (run in a worker process)."""
    stage = STAGES["main"]
    entry = dataset_entries(Path(root) if root else None, [SCALING_DATASET])[0]
    data = load_dataset(entry, stage)
    config = stage.config(ExperimentConfig())
    readings = Readings.from_code("1111")
    rng = np.random.default_rng(np.random.SeedSequence([TIMING_SEED, 9]))
    rows: list[dict[str, Any]] = []
    for size in SCALING_SIZES:
        for draw in range(SCALING_DRAWS):
            chosen = np.sort(rng.choice(data.m, size=min(size, data.m), replace=False))
            part = data.subset(chosen)
            methods: dict[str, Callable[[], object]] = {
                "Step 0": partial(step0, config, part),
                "ε-CIS": partial(_eps_cis_fit, config, part, readings),
            }
            for name, label in BASELINE_LABELS.items():
                own = seeded_params(name, streams(TIMING_SEED)(BASELINE_STREAM, size, draw))
                methods[label] = partial(_baseline_fit, name, config, part, own)
            for label, operation in methods.items():
                found = measure(operation, repeats=1)
                rows.append({"m": size, "draw": draw + 1, "method": label, **found})
    return rows


def _eps_cis_fit(config: ExperimentConfig, part: Dataset, readings: Readings) -> object:
    """Step 0 and ε-CIS (p = 10) on ``part``."""
    distances = step0(config, part)
    c1 = compute_characteristics(distances.matrix, part.y, p=10, readings=readings)
    return run_steps(c1, distances.matrix, readings)


def _baseline_fit(
    name: str, config: ExperimentConfig, part: Dataset, params: dict[str, object] | None
) -> object:
    """Step 0 and a baseline's selection on ``part``."""
    return select_baseline(name, step0(config, part).matrix, part.y, params)


def machine() -> dict[str, Any]:
    """The machine and the software of the measurements."""
    info: dict[str, Any] = {
        "system": f"{platform.system()} {platform.release()} ({platform.version()})",
        "machine": platform.machine(),
        "processor": platform.processor(),
        "logical_cores": os.cpu_count(),
        "python": platform.python_version(),
        "numpy": np.__version__,
    }
    try:
        blas = np.show_config(mode="dicts")["Build Dependencies"]["blas"]
        info["blas"] = f"{blas.get('name')} {blas.get('version')}"
    except (TypeError, KeyError):  # pragma: no cover - older numpy
        info["blas"] = "unknown"
    try:
        import psutil  # optional

        info["physical_cores"] = psutil.cpu_count(logical=False)
        info["memory_gb"] = round(psutil.virtual_memory().total / 2**30, 1)
        frequency = psutil.cpu_freq()
        if frequency is not None:
            info["max_frequency_mhz"] = round(frequency.max)
    except ImportError:  # pragma: no cover - psutil is in the analysis extra
        pass
    info["blas_threads"] = os.environ.get("OPENBLAS_NUM_THREADS", "default")
    return info


def _in_worker(function: Callable[..., Any], *args: Any) -> Any:
    """Run ``function`` in a fresh single-threaded process and wait for it."""
    single_thread_environment()
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(1, mp_context=context, max_tasks_per_child=1) as pool:
        return pool.submit(function, *args).result()


def _worker_machine() -> dict[str, Any]:
    return machine()


def run_timing(settings: RevisionSettings, log: Callable[[str], None]) -> None:
    """Measure every dataset and the scalability; skip what is saved (``<out>/timing/``)."""
    folder = settings.output / "timing"
    folder.mkdir(parents=True, exist_ok=True)
    root = str(settings.root) if settings.root else None
    entries = dataset_entries(settings.root, settings.datasets or None)
    info_path = folder / "machine.json"
    if not info_path.is_file():
        _write(info_path, _in_worker(_worker_machine))
    for entry in entries:
        path = folder / f"{entry.id}.json"
        if path.is_file():
            continue
        start = time.perf_counter()
        _write(path, _in_worker(time_dataset, entry.id, root))
        log(f"timing: {entry.id} in {time.perf_counter() - start:.0f} s")
    path = folder / "scalability.json"
    if not path.is_file() and any(entry.id == SCALING_DATASET for entry in entries):
        start = time.perf_counter()
        _write(path, _in_worker(time_scaling, root))
        log(f"timing: scalability in {time.perf_counter() - start:.0f} s")


def _write(path: Path, data: object) -> None:
    temporary = path.with_name(path.stem + ".tmp.json")
    text = json.dumps(data, ensure_ascii=False, indent=1)
    temporary.write_text(text + "\n", encoding="utf-8", newline="\n")
    temporary.replace(path)


def slope(sizes: Sequence[float], seconds: Sequence[float]) -> float:
    """The least-squares slope of log(seconds) against log(sizes)."""
    x = np.log(np.asarray(sizes, dtype=np.float64))
    y = np.log(np.asarray(seconds, dtype=np.float64))
    return float(np.polyfit(x, y, 1)[0])


__all__ = [
    "HIGHLIGHT",
    "REPEATS",
    "SCALING_DATASET",
    "SCALING_SIZES",
    "machine",
    "measure",
    "run_timing",
    "slope",
    "time_dataset",
    "time_scaling",
]
