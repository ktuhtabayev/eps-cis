"""Checks of two statements about L and the counters, in all 16 variants (ADR-040).

*The candidate belongs to L.* Step 4 puts Sⱼ in L when Sⱼ ∈ D, its sphere holds the candidate and
g(Sⱼ) > 1. For the candidate itself ρ = 0, so the sphere test is a test of its own radius:

========  ==========================  =======================================
B         C = 1 (ρ < radius)          C = 2 (ρ ≤ radius)
========  ==========================  =======================================
1 (r)     r > 0 and g > 1             r ≥ 0 and g > 1
2 (|r|)   r ≠ 0 and g > 1             g > 1
========  ==========================  =======================================

A candidate comes from the queue, so r > 0; and r > 0 means that another object is ε-close, so g ≥ 2
at the start, and an object of D never has a counter that fell to 1. Every condition of the table
holds: the candidate is in L in all 16 variants.

*Idle objects.* An idle object has r = 0: it is never a candidate. With C = 1 no distance is below
0, so it is never in L, keeps its counter and stays in D. With C = 2 it enters L when it lies at
distance 0 from the candidate and g > 1 (its ε-neighbours all coincide with it); it then loses
counter units and can be removed.

*The floor of the counters.* g counts the object itself, and L requires g > 1, so a counter goes
from 2 to 1 at the lowest; at 1 its object leaves D in the same step.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np

from eps_cis.config import ExperimentConfig
from eps_cis.core.algorithm import (
    Decision,
    EpsCISResult,
    State,
    _apply,
    neighbourhood,
    run_eps_cis,
)
from eps_cis.core.arrays import BoolArray, FloatArray
from eps_cis.core.distances import compute_distances
from eps_cis.core.readings import BlockedCover, Boundary, Readings
from eps_cis.data import Dataset
from eps_cis.errors import AlgorithmUndefinedError
from eps_cis.services.experiment import step0

ALL_CODES = tuple(f"{a}{b}{c}{t}" for a in (1, 2) for b in (1, 2) for c in (1, 2) for t in (1, 2))
"""The 16 variants."""
SAMPLES = 6000
"""Random samples of the check."""
CHUNKS = 6
"""The random samples run in this many independent parts."""
SEED = 7
"""The seed of the random samples (with the number of the part)."""


def condition_text(code: str) -> str:
    """When an object of D would be in its own L — the exact condition of a variant."""
    readings = Readings.from_code(code)
    signed = readings.blocked_cover is BlockedCover.DROPPED
    if readings.boundary is Boundary.STRICT:
        return "r > 0 and g > 1" if signed else "r ≠ 0 and g > 1"
    return "r ≥ 0 and g > 1" if signed else "g > 1"


def in_own_l(state: State, readings: Readings) -> BoolArray:
    """The condition of :func:`condition_text`, for every object."""
    signed = readings.blocked_cover is BlockedCover.DROPPED
    if readings.boundary is Boundary.STRICT:
        radius = state.r > 0 if signed else state.r != 0
    else:
        radius = state.r >= 0 if signed else np.ones(state.r.size, dtype=bool)
    return np.asarray(state.in_d & radius & (state.g > 1), dtype=bool)


def condition_failures(rho: FloatArray, state: State, readings: Readings) -> int:
    """Objects whose membership in their own L differs from the condition."""
    expected = in_own_l(state, readings)
    failures = 0
    for i in np.flatnonzero(state.in_d):
        members, _, _ = neighbourhood(rho[:, i], state, readings)
        failures += int(bool(members[i]) != bool(expected[i]))
    return failures


def check_run(result: EpsCISResult) -> dict[str, int]:
    """Replay a run and count what the statements speak about (violations must be 0)."""
    start = result.initial_state()
    in_d, g, r = start.in_d.copy(), start.g.copy(), start.r.copy()
    idle = r == 0
    at_zero = np.zeros(result.m, dtype=bool)
    candidate_missing = low_counter_in_l = idle_in_l = 0
    floor = int(g.min())
    for record in result.iterations:
        i = record.selected
        candidate_missing += int(i not in record.L)
        low_counter_in_l += int(np.sum(g[record.L] <= 1))
        idle_in_l += int(np.sum(idle[record.L]))
        twins = result.rho[:, i] == 0
        twins[i] = False
        at_zero |= twins
        _apply(record, in_d, g, r)
        floor = min(floor, int(g.min()))
        if record.decision is Decision.CORRECT and np.any(g[in_d & (start.g > 1)] < 2):
            low_counter_in_l += 1  # an object whose counter fell to 1 must have left D
    removed = np.zeros(result.m, dtype=bool)
    removed[result.selected] = True
    return {
        "objects": result.m,
        "candidates": len(result.iterations),
        "candidate_not_in_l": candidate_missing,
        "counter_1_in_l": low_counter_in_l,
        "lowest_counter": floor,
        "idle": int(idle.sum()),
        "idle_with_neighbours": int(np.sum(idle & (start.g > 1))),
        "idle_in_l": idle_in_l,
        "idle_removed": int(np.sum(idle & removed)),
        "at_distance_0_from_a_candidate": int(at_zero.sum()),
        "idle_at_distance_0_from_a_candidate": int(np.sum(at_zero & idle)),
    }


def worked_example() -> dict[str, Any]:
    """x = (3, 3, 0), y = (5, 2, 8), p = 2 under 1111 and 1121: an idle object that is removed."""
    x, y = np.array([[3.0], [3.0], [0.0]]), np.array([5.0, 2.0, 8.0])
    rho = compute_distances(x, np.array([True])).matrix
    found: dict[str, Any] = {"x": [3, 3, 0], "y": [5, 2, 8], "p": 2}
    for code in ("1111", "1121"):
        result = run_eps_cis(rho, y, p=2, readings=Readings.from_code(code))
        found[code] = {
            "epsilon": result.epsilon,
            "g": result.characteristics.g.tolist(),
            "r": result.characteristics.r.tolist(),
            "rounds": [
                {
                    "candidate": record.selected + 1,
                    "L": [int(j) + 1 for j in record.L],
                    "step": record.decision.value,
                    "removed": [int(j) + 1 for j in record.removed],
                }
                for record in result.iterations
            ],
            "R": [int(j) + 1 for j in result.selected],
            "D": [int(j) + 1 for j in result.reduced],
            **check_run(result),
        }
    return found


def random_sample(rng: np.random.Generator) -> tuple[FloatArray, FloatArray, int]:
    """A small sample with many equal objects and distances: ρ, y and p."""
    m, n = int(rng.integers(2, 15)), int(rng.integers(1, 4))
    x = rng.integers(0, int(rng.integers(2, 6)), size=(m, n)).astype(np.float64)
    y = rng.integers(0, int(rng.integers(3, 31)), size=m).astype(np.float64)
    quantitative = rng.random(n) < 0.6
    return compute_distances(x, quantitative).matrix, y, int(rng.choice([2, 3, 5, 10]))


def random_checks(samples: int, chunk: int, codes: Iterable[str] = ALL_CODES) -> dict[str, Any]:
    """The statements on ``samples`` random samples, every variant; the counts summed."""
    rng = np.random.default_rng(np.random.SeedSequence([SEED, chunk]))
    chosen = [(code, Readings.from_code(code)) for code in codes]
    totals: dict[str, dict[str, int]] = {code: {} for code, _ in chosen}
    for _ in range(samples):
        rho, y, p = random_sample(rng)
        for code, readings in chosen:
            total = totals[code]
            try:
                result = run_eps_cis(rho, y, p=p, readings=readings)
            except AlgorithmUndefinedError:  # ε ≤ 0: all targets 0 (A = 1) or equal (A = 2)
                total["undefined"] = total.get("undefined", 0) + 1
                continue
            found = check_run(result)
            found["condition_failures"] = condition_failures(
                rho, result.initial_state(), readings
            ) + condition_failures(rho, result.final, readings)
            found["runs"] = 1
            lowest = min(total.get("lowest_counter", found["lowest_counter"]),
                         found["lowest_counter"])  # fmt: skip
            for name, value in found.items():
                total[name] = total.get(name, 0) + value
            total["lowest_counter"] = lowest
    return {"samples": samples, "chunk": chunk, "variants": totals}


def dataset_checks(data: Dataset, dataset_id: str, p: int = 10) -> dict[str, Any]:
    """The statements on all objects of a dataset, every variant at divisor ``p``."""
    rho = step0(ExperimentConfig(), data).matrix
    variants: dict[str, Any] = {}
    for code in ALL_CODES:
        readings = Readings.from_code(code)
        result = run_eps_cis(rho, data.y, p=p, readings=readings)
        found = check_run(result)
        found["removed"] = int(result.selected.size)
        expected = in_own_l(result.initial_state(), readings)
        # at the start only the diagonal matters: ρ(Sᵢ, Sᵢ) = 0 against the own radius
        radius = np.zeros(data.m)
        own = radius < result.characteristics.r
        if readings.boundary is not Boundary.STRICT:
            own = radius <= result.characteristics.r
        found["condition_failures"] = int(
            np.sum((own & (result.characteristics.g > 1)) != expected)
        )
        variants[code] = found
        del result
    return {"dataset": dataset_id, "p": p, "variants": variants}


__all__ = [
    "ALL_CODES",
    "CHUNKS",
    "SAMPLES",
    "SEED",
    "check_run",
    "condition_failures",
    "condition_text",
    "dataset_checks",
    "in_own_l",
    "random_checks",
    "random_sample",
    "worked_example",
]
