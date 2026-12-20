"""The replay of the round-1 grid: fold-level values that its cells do not hold (ADR-040).

A saved cell of ``eps-cis revision`` keeps the pooled scores of every training sample, the folds,
the baselines' subsets and the per-object predictions for k = 1. The second round also needs, for
k = 1, 3, 5 and 9, the MAE of every fold; the neighbours that ties at the k-th distance add; the
share of every target decile that D keeps; and the decile quota (ADR-041). The replay repeats only
what is missing, on the same folds: Step 0, ε-CIS for 1111 and 2111 at p = 10 and the k-NN
predictions. The baselines are not run again: their saved subsets predict.

Every replayed value that round 1 saved is compared with it (:data:`TOLERANCE`): the folds, the
predictions for k = 1 and the pooled MAE, RMSE and share kept for every k. A difference stops the
run, so the fold values belong to exactly the numbers of ``exports/revision/``.

A replayed cell holds no value of a single object — no target, no prediction, no distance — only
means over folds and deciles, so the cells of all sixteen datasets can be in the repository
(ADR-036 keeps out per-object values of the six fetched datasets).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from eps_cis.config import ExperimentConfig
from eps_cis.core.arrays import FloatArray, IntArray
from eps_cis.core.readings import Readings
from eps_cis.core.regression import (
    Scores,
    TieRule,
    at_least_as_good,
    kfold,
    knn_predict,
    random_subsets,
    scores,
)
from eps_cis.data import Dataset
from eps_cis.errors import EpsCISError
from eps_cis.services.evaluation import _complement, fit_fold, select_eps_cis, streams
from eps_cis.services.revision.grid import (
    BASELINE_LABELS,
    DRAWS,
    FOLDS,
    NEIGHBOURS,
    STAGES,
    WHOLE,
    Cell,
    _stream_of,
    key_of,
)
from eps_cis.services.revision2.quota import DECILES, QUOTAS, apply_quota, target_deciles

CODES = ("1111", "2111")
"""The ε-CIS variants of the second round."""
P = 10
"""The divisor p of the second round."""
TOLERANCE = 1e-9
"""The largest relative difference between a replayed value and the saved one."""
TIED = (WHOLE, "D (1111)")
"""The training samples whose neighbour counts are recorded."""
DECILE_SAMPLES = (WHOLE, "D (1111)", "D (2111)")
"""The training samples whose MAE per target decile is recorded (with the quotas)."""


class ReplayError(EpsCISError):
    """A replayed value differs from the one round 1 saved."""


def quota_label(code: str, q: float) -> str:
    """``D (1111) q = 0.10``."""
    return f"D ({code}) q = {q:.2f}"


@dataclass
class _Pool:
    """A training sample: its pooled predictions and its fold values."""

    label: str
    pooled: dict[int, FloatArray]
    mae: dict[int, list[float]] = field(default_factory=dict)
    size: list[int] = field(default_factory=list)
    fallback: list[int] = field(default_factory=list)


def _close(found: float, saved: float) -> bool:
    return bool(np.isclose(found, saved, rtol=TOLERANCE, atol=1e-12, equal_nan=True))


def _check(condition: bool, what: str) -> None:
    if not condition:
        raise ReplayError(f"the replay differs from the saved cell: {what}")


def _row_label(row: Mapping[str, Any]) -> str | None:
    """The label of a saved row at p = 10, or None for a row the replay does not repeat."""
    if row["method"] in ("R", "D"):
        wanted = row["variant"] in CODES and row["p"] == P
        return f"{row['method']} ({row['variant']})" if wanted else None
    return str(row["method"])


def compare(cell: Cell, pools: Mapping[str, _Pool], y: FloatArray, train: list[int]) -> int:
    """Compare every replayed value with the saved cell; return the number of values compared."""
    compared = 0
    for row in cell.rows:
        label = _row_label(row)
        if label is None or row["tie_rule"] != TieRule.AVERAGE.value:
            continue
        where = f"{cell.stage} · {cell.dataset} · seed {cell.seed} · {label} · k = {row['k']}"
        pool = pools[label]
        measured = scores(y, pool.pooled[row["k"]])
        _check(_close(measured.mae, row["mae"]), f"MAE of {where}")
        _check(_close(measured.rmse, row["rmse"]), f"RMSE of {where}")
        share = float(np.mean([s / t for s, t in zip(pool.size, train, strict=True)]))
        saved = row["share_kept"] + row["fallbacks"] / FOLDS
        _check(_close(share, saved), f"share kept of {where}")
        _check(sum(pool.fallback) == row["fallbacks"], f"fallbacks of {where}")
        compared += 4
        if row["k"] == 1:
            key = key_of(row["method"], row["variant"], row["p"], 1, TieRule.AVERAGE.value)
            saved_predictions = cell.predictions[key]
            same = np.allclose(pool.pooled[1], saved_predictions, rtol=TOLERANCE, atol=1e-12)
            _check(bool(same), f"predictions of {where}")
            compared += int(saved_predictions.size)
    return compared


def _neighbour_counts(columns: FloatArray, k: int) -> IntArray:
    """How many training objects the averaging rule uses for every row: those at ρ ≤ d_k."""
    used = min(k, columns.shape[1])
    bound = np.partition(columns, used - 1, axis=1)[:, used - 1]
    return np.asarray((columns <= bound[:, None]).sum(axis=1), dtype=np.int64)


def _nearest_other(matrix: FloatArray, block: int = 512) -> FloatArray:
    """The distance from every object to its nearest other object (in blocks, to save memory)."""
    out = np.empty(matrix.shape[0])
    for start in range(0, matrix.shape[0], block):
        rows = np.array(matrix[start : start + block])
        rows[np.arange(rows.shape[0]), start + np.arange(rows.shape[0])] = np.inf
        out[start : start + block] = rows.min(axis=1)
    return out


def _by_decile(bins: IntArray, values: FloatArray) -> list[float | None]:
    """The median of ``values`` per decile (None for a decile without a value)."""
    return [
        float(np.median(values[bins == decile])) if np.any(bins == decile) else None
        for decile in range(DECILES)
    ]


def replay(data: Dataset, cell: Cell, *, draws: int = DRAWS) -> dict[str, Any]:
    """Replay one saved cell (stage ``main`` or ``no-class``).

    Args:
        data: The dataset as the cell's stage sees it.
        cell: The saved cell with its arrays.
        draws: Random subsets per quota sample and fold (the tests use few).

    Returns:
        Plain data: ``n_test``, ``n_train``, ``mae`` (training sample → k → one value per fold),
        ``size``, ``fallback``, ``mean_mae`` (the MAE per fold of the mean training target),
        ``compared`` and, in the stage ``main``, ``ties``, ``deciles`` and ``quota``.

    Raises:
        ReplayError: A value differs from the saved one.
    """
    stage = STAGES[cell.stage]
    config = stage.config(ExperimentConfig())
    main = stage.name == "main"
    y, m = data.y, data.m
    rng = streams(cell.seed)
    folds = kfold(rng(1), m, FOLDS)
    _check(len(folds) == len(cell.folds), "the number of folds")
    for number, (drawn_fold, saved_fold) in enumerate(zip(folds, cell.folds, strict=True)):
        _check(bool(np.array_equal(drawn_fold, saved_fold)), f"fold {number + 1}")

    pools: dict[str, _Pool] = {}

    def pool_of(label: str) -> _Pool:
        if label not in pools:
            pools[label] = _Pool(
                label, {k: np.full(m, np.nan) for k in NEIGHBOURS}, {k: [] for k in NEIGHBOURS}
            )
        return pools[label]

    n_train: list[int] = []
    mean_mae: list[float] = []
    more = {label: dict.fromkeys(NEIGHBOURS, 0) for label in TIED}
    used = {label: dict.fromkeys(NEIGHBOURS, 0) for label in TIED}
    objects = np.zeros(DECILES, dtype=np.int64)
    kept_objects: dict[str, IntArray] = {}
    removed_bins: dict[str, list[IntArray]] = {code: [] for code in CODES}
    removed_gaps: dict[str, list[FloatArray]] = {code: [] for code in CODES}
    nearest_bins: list[IntArray] = []
    nearest_gaps: list[FloatArray] = []
    added: dict[str, list[int]] = {}
    drawn: dict[str, FloatArray] = {}

    for number, held_out in enumerate(folds):
        fit = fit_fold(data, config, _complement(m, held_out), held_out)
        y_t, y_v = fit.part.y, y[held_out]
        t = fit.part.m
        n_train.append(t)
        mean_mae.append(float(np.mean(np.abs(y_v - float(y_t.mean())))))
        everything = np.arange(t, dtype=np.int64)
        subsets: dict[str, IntArray] = {WHOLE: everything}
        bins = target_deciles(y_t)
        if main:
            objects += np.bincount(bins, minlength=DECILES)
            nearest_bins.append(bins)
            nearest_gaps.append(_nearest_other(fit.step.matrix))
        for code in CODES:
            result = select_eps_cis(
                fit.step.matrix, y_t, config, p=P, readings=Readings.from_code(code)
            )
            _check(result is not None, f"ε-CIS {code} undefined in fold {number + 1}")
            assert result is not None
            removed, reduced = np.array(result.selected), np.array(result.reduced)
            order = np.array(result.characteristics.order)
            del result  # it holds m × m matrices
            subsets[f"R ({code})"], subsets[f"D ({code})"] = removed, reduced
            if not main:
                continue
            if removed.size and reduced.size:
                gaps = fit.step.matrix[np.ix_(removed, reduced)].min(axis=1)
                removed_bins[code].append(bins[removed])
                removed_gaps[code].append(gaps)
            predicted: dict[int, FloatArray] = {}
            for q in QUOTAS:
                label = quota_label(code, q)
                filled = apply_quota(y_t, reduced, order, q)
                subsets[label] = filled
                added.setdefault(label, []).append(int(filled.size - reduced.size))
                # the fold's draws of plain D (R's draws first, as round 1 took them): where the
                # quota adds nothing, the random subsets are those D was compared with
                if filled.size not in predicted:
                    fold_rng = rng(_stream_of(stage, code, P), number)
                    random_subsets(fold_rng, everything, removed.size, DRAWS)
                    rows = random_subsets(fold_rng, everything, filled.size, draws)
                    predicted[int(filled.size)] = np.array(
                        [
                            knn_predict(fit.rho_v[:, row], y_t[row], 1, TieRule.AVERAGE)
                            for row in rows
                        ]
                    )
                pooled = drawn.setdefault(label, np.full((draws, m), np.nan))
                pooled[:, held_out] = predicted[int(filled.size)]
        for name, label in BASELINE_LABELS.items():
            subsets[label] = np.asarray(cell.baseline_subsets[f"{number}/{name}"], dtype=np.int64)
        for label, subset in subsets.items():
            pool = pool_of(label)
            empty = subset.size == 0
            index = everything if empty else np.sort(subset)
            whole = index.size == t
            columns = fit.rho_v if whole else fit.rho_v[:, index]
            targets = y_t if whole else y_t[index]
            pool.size.append(int(index.size))
            pool.fallback.append(int(empty))
            for k in NEIGHBOURS:
                predictions = knn_predict(columns, targets, k, TieRule.AVERAGE)
                pool.pooled[k][held_out] = predictions
                pool.mae[k].append(float(np.mean(np.abs(predictions - y_v))))
                if main and label in TIED:
                    counts = _neighbour_counts(columns, k)
                    extra = counts > k
                    more[label][k] += int(extra.sum())
                    used[label][k] += int(counts[extra].sum())
            if main and (label.startswith("D (")):
                inside = np.bincount(bins[index], minlength=DECILES)
                kept_objects[label] = kept_objects.get(label, np.zeros(DECILES, np.int64)) + inside

    compared = compare(cell, pools, y, n_train)
    found: dict[str, Any] = {
        "dataset": cell.dataset,
        "seed": cell.seed,
        "stage": cell.stage,
        "m": m,
        "n_test": [int(fold.size) for fold in folds],
        "n_train": n_train,
        "mae": {label: {str(k): pool.mae[k] for k in NEIGHBOURS} for label, pool in pools.items()},
        "size": {label: pool.size for label, pool in pools.items()},
        "fallback": {label: pool.fallback for label, pool in pools.items() if any(pool.fallback)},
        "mean_mae": mean_mae,
        "compared": compared,
    }
    if not main:
        return found
    found["ties"] = {
        label: {
            str(k): {"more_than_k": more[label][k], "neighbours_used": used[label][k]}
            for k in NEIGHBOURS
        }
        for label in TIED
    }
    whole_bins = target_deciles(y)
    quota_labels = [quota_label(code, q) for code in CODES for q in QUOTAS]
    found["deciles"] = {
        "objects": objects.tolist(),
        "kept": {label: counts.tolist() for label, counts in kept_objects.items()},
        "mae": {
            label: [
                float(np.mean(np.abs(pools[label].pooled[1] - y)[whole_bins == decile]))
                if np.any(whole_bins == decile)
                else None
                for decile in range(DECILES)
            ]
            for label in (*DECILE_SAMPLES, *quota_labels)
        },
        "removed_to_kept_median": {
            code: _by_decile(np.concatenate(removed_bins[code]), np.concatenate(removed_gaps[code]))
            if removed_gaps[code]
            else [None] * DECILES
            for code in CODES
        },
        "removed_to_kept": {
            code: _quartiles(np.concatenate(removed_gaps[code])) if removed_gaps[code] else None
            for code in CODES
        },
        "nearest_median": _by_decile(np.concatenate(nearest_bins), np.concatenate(nearest_gaps)),
    }
    quota: dict[str, Any] = {}
    for label in quota_labels:
        reference = scores(y, pools[label].pooled[1])
        values: list[Scores] = [scores(y, row) for row in drawn[label]]
        quota[label] = {
            "added": added[label],
            "draws": draws,
            "as_good_mae": sum(at_least_as_good(s, reference, "MAE") for s in values),
        }
    found["quota"] = quota
    return found


def _quartiles(values: FloatArray) -> dict[str, float]:
    q1, median, q3 = (float(v) for v in np.quantile(values, [0.25, 0.5, 0.75]))
    return {"q1": q1, "median": median, "q3": q3, "max": float(values.max())}


__all__ = [
    "CODES",
    "DECILE_SAMPLES",
    "TIED",
    "TOLERANCE",
    "P",
    "ReplayError",
    "compare",
    "quota_label",
    "replay",
]
