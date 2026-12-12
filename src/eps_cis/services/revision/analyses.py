"""Analyses of the revision on whole datasets (ADR-035).

Every function here runs ε-CIS on all objects of a dataset (not on training folds) and returns
plain rows:

* :func:`decomposition` — |R|, |A|, |B|, |C|, |I₀| and |D| of a variant and divisor p;
* :func:`small_spread` — q = max y / min y and |A|, |C|, |R| at p = 2 (variant 1111);
* :func:`visiting_order` — the visiting order π under T1 or T2, and :func:`candidates`;
* :func:`gower_check` — whether ρ/(|I| + |J|) (the Gower dissimilarity) gives the same R and D;
* :func:`nearest_ties` — how often the nearest training object is not unique;
* :func:`in_sample` — D of the whole dataset predicting R, against all objects leave-one-out;
* :func:`decile_rows` — per target decile: the share kept by D, the distance from each removed
  object to its nearest kept object;
* :func:`decile_errors` — per target decile: the cross-validated MAE of D and T from the pooled
  predictions of the grid.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from eps_cis.config import ExperimentConfig, plugin
from eps_cis.core.algorithm import EpsCISResult, run_eps_cis
from eps_cis.core.arrays import FloatArray, IntArray
from eps_cis.core.readings import Readings
from eps_cis.core.regression import TieRule, knn_predict, leave_one_out
from eps_cis.data import Dataset
from eps_cis.errors import AlgorithmUndefinedError
from eps_cis.services.experiment import step0

DECILES = 10
"""Target bins of the decile analyses."""


@dataclass(frozen=True)
class WholeRun:
    """ε-CIS on all objects of a dataset."""

    dataset: str
    code: str
    p: int
    result: EpsCISResult | None
    """``None`` when ε-CIS is undefined (ε ≤ 0)."""

    def counts(self) -> dict[str, int | None]:
        """|R|, |A|, |B|, |C|, |I₀|, |D| (``None`` when undefined)."""
        r = self.result
        if r is None:
            return dict.fromkeys(("R", "A", "B", "C", "I0", "D"))
        return {
            "R": int(r.selected.size),
            "A": int(r.removed_as_candidates.size),
            "B": int(r.blocked_candidates.size),
            "C": int(r.removed_by_counters.size),
            "I0": int(r.idle.size),
            "D": int(r.reduced.size),
        }


def whole_run(rho: FloatArray, dataset: Dataset, dataset_id: str, code: str, p: int) -> WholeRun:
    """ε-CIS (``code``, ``p``) on every object of ``dataset`` with its ρ."""
    try:
        result = run_eps_cis(rho, dataset.y, p=p, readings=Readings.from_code(code))
    except AlgorithmUndefinedError:
        result = None
    return WholeRun(dataset_id, code, p, result)


def decomposition(run: WholeRun) -> dict[str, Any]:
    """One row: the dataset, the variant, p and the sizes of the parts of the output."""
    return {"dataset": run.dataset, "variant": run.code, "p": run.p, **run.counts()}


def spread_ratio(y: FloatArray) -> float:
    """The spread ratio q = max y / min y (NaN unless min y > 0)."""
    low, high = float(np.min(y)), float(np.max(y))
    return high / low if low > 0 else float("nan")


def small_spread(rho: FloatArray, dataset: Dataset, dataset_id: str) -> dict[str, Any]:
    """The spread ratio q and |A|, |C|, |R| at p = 2, variant 1111.

    With p = 2, ε = (min y + max y)/2 exceeds max y − min y exactly when q < 3: then every pair
    of objects is ε-close.
    """
    run = whole_run(rho, dataset, dataset_id, "1111", 2)
    q = spread_ratio(dataset.y)
    counts = run.counts()
    return {
        "dataset": dataset_id,
        "m": dataset.m,
        "q": q,
        "q_below_3": bool(q < 3),
        "epsilon": None if run.result is None else run.result.epsilon,
        "A": counts["A"],
        "C": counts["C"],
        "R": counts["R"],
    }


def visiting_order(result: EpsCISResult) -> list[int]:
    """π: the objects with r > 0 in the order of the queue before the first round (0-based).

    Lemma 1: every candidate is the first object of π that is still waiting; equal radii are
    ordered by reading T.
    """
    return [int(i) for i in result.queue_before(1)]


def candidates(result: EpsCISResult) -> list[int]:
    """The candidates of the rounds, in order (0-based)."""
    return [record.selected for record in result.iterations]


def gower_check(
    dataset: Dataset, dataset_id: str, config: ExperimentConfig | None = None
) -> dict[str, Any]:
    """ε-CIS 1111 at p = 10 with Zhuravlev's ρ and with the Gower dissimilarity ρ/(|I| + |J|).

    Both distances are computed by Step 0 on the same scaled features and rounded to the same
    decimals; R and D must be identical, since ε-CIS uses ρ only through comparisons.
    """
    base = config or ExperimentConfig()
    found: dict[str, EpsCISResult] = {}
    for name in ("zhuravlev", "gower"):
        chosen = base.model_copy(
            update={"distance": base.distance.model_copy(update={"metric": plugin(name)})}
        )
        rho = step0(chosen, dataset).matrix
        found[name] = run_eps_cis(rho, dataset.y, p=10, readings=Readings.from_code("1111"))
    z, g = found["zhuravlev"], found["gower"]
    return {
        "dataset": dataset_id,
        "n": dataset.n,
        "R_zhuravlev": int(z.selected.size),
        "R_gower": int(g.selected.size),
        "same_R": bool(np.array_equal(z.selected, g.selected)),
        "same_D": bool(np.array_equal(z.reduced, g.reduced)),
    }


def nearest_ties(rho: FloatArray) -> dict[str, float]:
    """Leave-one-out on all objects: how often the nearest other object is not unique.

    Returns:
        ``tied_share`` (objects with at least two nearest others), ``zero_share`` (objects with
        another object at ρ = 0) and ``mean_tied`` (the mean number of nearest others).
    """
    matrix = np.array(rho, dtype=np.float64)
    np.fill_diagonal(matrix, np.inf)
    nearest = matrix.min(axis=1)
    count = (matrix == nearest[:, None]).sum(axis=1)
    return {
        "tied_share": float(np.mean(count > 1)),
        "zero_share": float(np.mean(nearest == 0)),
        "mean_tied": float(np.mean(count)),
    }


def in_sample(rho: FloatArray, y: FloatArray, run: WholeRun, tie_rule: str) -> dict[str, Any]:
    """D of the whole dataset predicts the objects of R (1-NN); all objects leave-one-out.

    Returns:
        ``mae_R_from_D``, ``mae_loo`` (every object from all others) and their ``ratio``; NaN when
        ε-CIS is undefined or R or D is empty.
    """
    rule = TieRule(tie_rule)
    loo = float(np.mean(np.abs(leave_one_out(rho, y, 1, rule) - y)))
    result = run.result
    found = {"dataset": run.dataset, "variant": run.code, "p": run.p, "tie_rule": rule.value}
    if result is None or result.selected.size == 0 or result.reduced.size == 0:
        nan = float("nan")
        return {**found, "mae_R_from_D": nan, "mae_loo": loo, "ratio": nan}
    test, train = result.selected, np.sort(result.reduced)
    predictions = knn_predict(np.asarray(rho)[np.ix_(test, train)], y[train], 1, rule)
    mae = float(np.mean(np.abs(predictions - y[test])))
    ratio = mae / loo if loo else float("nan")
    return {**found, "mae_R_from_D": mae, "mae_loo": loo, "ratio": ratio}


def decile_bins(y: FloatArray, bins: int = DECILES) -> IntArray:
    """The target decile of every object (0 … bins − 1), by the quantiles of y."""
    edges = np.quantile(y, np.linspace(0, 1, bins + 1)[1:-1])
    return np.searchsorted(edges, y, side="right").astype(np.int64)


def decile_rows(
    rho: FloatArray, dataset: Dataset, dataset_id: str, run: WholeRun
) -> list[dict[str, Any]]:
    """Per target decile: objects, the share kept in D and the distance of removed objects.

    The distance of a removed object is ρ to its nearest object of D; for context, the median
    distance of every object to its nearest other object (leave-one-out) is given per decile.
    """
    if run.result is None:
        return []
    y = dataset.y
    bins = decile_bins(y)
    kept = np.zeros(dataset.m, dtype=bool)
    kept[run.result.reduced] = True
    matrix = np.array(rho, dtype=np.float64)
    to_kept = matrix[:, kept].min(axis=1) if kept.any() else np.full(dataset.m, np.nan)
    np.fill_diagonal(matrix, np.inf)
    nearest = matrix.min(axis=1)
    rows = []
    for decile in range(DECILES):
        members = bins == decile
        removed = members & ~kept
        rows.append(
            {
                "dataset": dataset_id,
                "variant": run.code,
                "p": run.p,
                "decile": decile + 1,
                "objects": int(members.sum()),
                "y_low": float(y[members].min()) if members.any() else float("nan"),
                "y_high": float(y[members].max()) if members.any() else float("nan"),
                "share_kept": float(kept[members].mean()) if members.any() else float("nan"),
                "removed": int(removed.sum()),
                "removed_to_kept_median": (
                    float(np.median(to_kept[removed])) if removed.any() else float("nan")
                ),
                "removed_to_kept_max": (
                    float(np.max(to_kept[removed])) if removed.any() else float("nan")
                ),
                "nearest_median": float(np.median(nearest[members]))
                if members.any()
                else float("nan"),
            }
        )
    return rows


def removed_distances(rho: FloatArray, run: WholeRun) -> dict[str, float]:
    """The distance from every removed object to its nearest kept object, summarised."""
    if run.result is None or run.result.reduced.size == 0 or run.result.selected.size == 0:
        return {"median": float("nan"), "q1": float("nan"), "q3": float("nan"), "max": float("nan")}
    matrix = np.asarray(rho, dtype=np.float64)
    values = matrix[np.ix_(run.result.selected, run.result.reduced)].min(axis=1)
    q1, median, q3 = np.quantile(values, [0.25, 0.5, 0.75])
    return {"median": float(median), "q1": float(q1), "q3": float(q3), "max": float(values.max())}


def decile_errors(
    y: FloatArray,
    predictions: Mapping[int, Mapping[str, FloatArray]],
    methods: Sequence[str],
    dataset_id: str,
) -> list[dict[str, Any]]:
    """Per target decile and method: the cross-validated MAE, the mean over the seeds.

    Args:
        y: The targets.
        predictions: seed → method → the pooled predictions of the objects.
        methods: The methods to report (keys of the inner mappings).
        dataset_id: For the rows.
    """
    bins = decile_bins(y)
    rows = []
    for method in methods:
        for decile in range(DECILES):
            members = bins == decile
            values = [
                float(np.mean(np.abs(found[method][members] - y[members])))
                for found in predictions.values()
                if method in found
            ]
            rows.append(
                {
                    "dataset": dataset_id,
                    "method": method,
                    "decile": decile + 1,
                    "objects": int(members.sum()),
                    "mae": float(np.mean(values)) if values else float("nan"),
                    "seeds": len(values),
                }
            )
    return rows


__all__ = [
    "DECILES",
    "WholeRun",
    "candidates",
    "decile_bins",
    "decile_errors",
    "decile_rows",
    "decomposition",
    "gower_check",
    "in_sample",
    "nearest_ties",
    "removed_distances",
    "small_spread",
    "spread_ratio",
    "visiting_order",
    "whole_run",
]
