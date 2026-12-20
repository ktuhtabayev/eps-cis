"""The peak memory of the selection alone against m (ADR-040).

The scalability measurement of round 1 gives the peak memory of Step 0 alone and of every method's
fit (Step 0 and the selection together). It does not give the selection of ε-CIS alone, which this
module measures on the same subsamples of Credit-Data (the same generator and order of draws), with
``tracemalloc``, in a fresh single-threaded process. Step 0 runs before the measurement starts, so
its matrix ρ is an input that is not counted.
"""

from __future__ import annotations

from functools import partial
from pathlib import Path
from typing import Any

import numpy as np

from eps_cis.config import ExperimentConfig
from eps_cis.core.algorithm import run_steps
from eps_cis.core.arrays import FloatArray
from eps_cis.core.characteristics import compute_characteristics
from eps_cis.core.readings import Readings
from eps_cis.services.experiment import step0
from eps_cis.services.revision.grid import STAGES, load_dataset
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
    """Peak memory and time of ε-CIS's selection (Steps 1–7, 1111, p = 10) per subsample."""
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
            found = measure(partial(_select, matrix, part.y, readings), repeats=1)
            rows.append({"m": size, "draw": draw + 1, "method": "ε-CIS selection", **found})
            del matrix
    return rows


__all__ = ["selection_memory"]
