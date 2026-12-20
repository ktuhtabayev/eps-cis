"""The peak memory and time of every selection alone against m (ADR-040).

The scalability measurement of round 1 gives the peak memory of Step 0 alone and of every method's
fit (Step 0 and the selection together). In a fit the peak is always that of Step 0, so it says
nothing about the selections. This module measures Steps 1–7 of ε-CIS and the selection of every
baseline alone, on the same subsamples of Credit-Data (the same generator, order of draws and
baseline seeds), with ``tracemalloc``, in a fresh single-threaded process. Step 0 runs before the
measurement starts, so its matrix ρ is an input that is not counted.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np

from eps_cis.config import ExperimentConfig
from eps_cis.core.algorithm import run_steps
from eps_cis.core.arrays import FloatArray
from eps_cis.core.baselines import seeded_params, select_baseline
from eps_cis.core.characteristics import compute_characteristics
from eps_cis.core.readings import Readings
from eps_cis.services.evaluation import BASELINE_STREAM, streams
from eps_cis.services.experiment import step0
from eps_cis.services.revision.grid import BASELINE_LABELS, STAGES, load_dataset
from eps_cis.services.revision.runner import dataset_entries
from eps_cis.services.revision.timing import (
    SCALING_DATASET,
    SCALING_DRAWS,
    SCALING_SIZES,
    TIMING_SEED,
    measure,
)


def _select(matrix: FloatArray, y: FloatArray, readings: Readings) -> object:
    c1 = compute_characteristics(matrix, y, p=10, readings=readings)
    return run_steps(c1, matrix, readings)


def selection_memory(
    root: str | None,
    dataset: str = SCALING_DATASET,
    sizes: tuple[int, ...] = SCALING_SIZES,
    draws: int = SCALING_DRAWS,
) -> list[dict[str, Any]]:
    """Peak memory and time of every selection (ε-CIS: 1111, p = 10) per subsample."""
    stage = STAGES["main"]
    entry = dataset_entries(Path(root) if root else None, [dataset])[0]
    data = load_dataset(entry, stage)
    config = stage.config(ExperimentConfig())
    readings = Readings.from_code("1111")
    rng = np.random.default_rng(np.random.SeedSequence([TIMING_SEED, 9]))
    rows: list[dict[str, Any]] = []
    for size in sizes:
        for draw in range(draws):
            chosen = np.sort(rng.choice(data.m, size=min(size, data.m), replace=False))
            part = data.subset(chosen)
            matrix = step0(config, part).matrix
            selections: dict[str, Callable[[], object]] = {
                "ε-CIS": partial(_select, matrix, part.y, readings)
            }
            for name, label in BASELINE_LABELS.items():
                own = seeded_params(name, streams(TIMING_SEED)(BASELINE_STREAM, size, draw))
                selections[label] = partial(select_baseline, name, matrix, part.y, own)
            for label, operation in selections.items():
                found = measure(operation, repeats=1)
                rows.append({"m": size, "draw": draw + 1, "method": f"{label} selection", **found})
            del matrix
    return rows


__all__ = ["selection_memory"]
