r"""k-NN regression — how well a training sample predicts the target of other objects (ADR-028).

The problem statement selects R and leaves D = E₀ \\ R but does not say which one is the training
sample nor how it is judged. The evaluation uses each as the training sample of the k-nearest-
neighbour regression rule under the metric of the run: an object's prediction is the mean target
of its ``n_neighbours`` nearest training objects. Its measures are MAE, RMSE and R².

Equal distances are frequent — the distances are rounded to 10 decimals, so mathematically equal
distances tie exactly — and the tie rule decides them (:class:`TieRule`, ADR-031):

``average`` (the default)
    k = 1: the mean target of *all* training objects at the minimum distance; k > 1: with d_k the
    k-th smallest distance, the mean target of all training objects at distance ≤ d_k. The
    prediction does not depend on the order of the training objects.
``index`` (the rule of release 0.1.0)
    exactly k objects, equal distances going to the smaller index (as the queue of Step 2 does).

Pure numpy: random subsets and folds come from a :class:`numpy.random.Generator` the caller seeds.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum

import numpy as np
import numpy.typing as npt

from eps_cis.core.arrays import FloatArray, IntArray, as_float_vector
from eps_cis.errors import AlgorithmUndefinedError

DEFAULT_NEIGHBOURS = 1
"""The default number of neighbours of the rule (1-NN)."""


class TieRule(StrEnum):
    """How the k-NN rule treats training objects at equal distance (ADR-031)."""

    AVERAGE = "average"
    """Every training object at distance ≤ d_k takes part, d_k the k-th smallest distance."""
    INDEX = "index"
    """Exactly k objects; equal distances go to the smaller index (release 0.1.0)."""


DEFAULT_TIE_RULE = TieRule.AVERAGE
"""The tie rule of the evaluation."""
LEGACY_TIE_RULE = TieRule.INDEX
"""The tie rule of release 0.1.0 (``eps-cis article`` reproduces its numbers with it)."""
BLOCK_CELLS = 4_000_000
"""The averaging tie rule works on row blocks of at most this many distances (bounded memory)."""


@dataclass(frozen=True)
class Scores:
    """The quality of predictions: MAE, RMSE and R² (NaN when undefined)."""

    mae: float
    """Mean absolute error."""
    rmse: float
    """Root mean squared error."""
    r2: float
    """Coefficient of determination 1 − SS_res/SS_tot; NaN when the targets are all equal."""
    count: int
    """Number of objects predicted."""

    @classmethod
    def empty(cls) -> Scores:
        """No prediction was possible (an empty training sample or nothing to predict)."""
        return cls(math.nan, math.nan, math.nan, 0)

    def as_dict(self) -> dict[str, float]:
        """``{"MAE": …, "RMSE": …, "R²": …}``."""
        return {"MAE": self.mae, "RMSE": self.rmse, "R²": self.r2}


MEASURES = ("MAE", "RMSE", "R²")
"""The measures in display order."""
LOWER_IS_BETTER = {"MAE": True, "RMSE": True, "R²": False}
"""The direction of every measure."""


def scores(y_true: npt.ArrayLike, y_pred: npt.ArrayLike) -> Scores:
    """MAE, RMSE and R² of predictions."""
    truth = as_float_vector(y_true)
    pred = as_float_vector(y_pred, "predictions")
    if truth.size == 0 or truth.size != pred.size or not np.all(np.isfinite(pred)):
        return Scores.empty()
    error = pred - truth
    mae = float(np.mean(np.abs(error)))
    rmse = float(np.sqrt(np.mean(np.square(error))))
    total = float(np.sum(np.square(truth - truth.mean())))
    r2 = 1.0 - float(np.sum(np.square(error))) / total if total > 0 else math.nan
    return Scores(mae, rmse, r2, int(truth.size))


def at_least_as_good(candidate: Scores, reference: Scores, measure: str) -> bool:
    """Whether ``candidate`` is at least as good as ``reference`` on ``measure``."""
    a = candidate.as_dict()[measure]
    b = reference.as_dict()[measure]
    if math.isnan(a) or math.isnan(b):
        return False
    return a <= b if LOWER_IS_BETTER[measure] else a >= b


def _average_ties(matrix: FloatArray, targets: FloatArray, used: int) -> FloatArray:
    """The averaging tie rule: the mean target of every column at distance ≤ the used-th smallest.

    The rows are independent, so they are taken in blocks of at most :data:`BLOCK_CELLS` distances;
    each row's sum is numpy's pairwise sum, the same for any block size.
    """
    rows, columns = matrix.shape
    out = np.empty(rows, dtype=np.float64)
    step = max(1, BLOCK_CELLS // max(columns, 1))
    for start in range(0, rows, step):
        block = matrix[start : start + step]
        if used == 1:
            bound = block.min(axis=1)
        else:
            bound = np.partition(block, used - 1, axis=1)[:, used - 1]
        within = block <= bound[:, None]
        total = np.where(within, targets[None, :], 0.0).sum(axis=1)
        out[start : start + step] = total / within.sum(axis=1)
    return out


def _nearest_mean(
    matrix: FloatArray, targets: FloatArray, n_neighbours: int, tie_rule: TieRule
) -> FloatArray:
    """The k-NN mean of every row of ``matrix`` (at least one column) under ``tie_rule``."""
    used = min(n_neighbours, targets.size)
    if tie_rule is TieRule.AVERAGE:
        return _average_ties(matrix, targets, used)
    if used == 1:
        return targets[np.argmin(matrix, axis=1)]
    nearest = np.argsort(matrix, axis=1, kind="stable")[:, :used]
    return targets[nearest].mean(axis=1)


def knn_predict(
    distances: npt.ArrayLike,
    y_train: npt.ArrayLike,
    n_neighbours: int = DEFAULT_NEIGHBOURS,
    tie_rule: TieRule | str = DEFAULT_TIE_RULE,
) -> FloatArray:
    """k-NN regression: the mean target of the nearest training objects.

    Args:
        distances: Shape (q, t): row i holds the distances from the i-th object to predict to the t
            training objects, the columns in ascending index of the training objects.
        y_train: The targets of the training objects.
        n_neighbours: The number of neighbours k (≥ 1); more than t means all of them.
        tie_rule: ``average`` (every object at distance ≤ d_k, the default) or ``index`` (exactly
            k objects, equal distances to the smaller index).

    Returns:
        The q predictions; NaN for every row when the training sample is empty.

    Raises:
        AlgorithmUndefinedError: ``n_neighbours`` < 1 or the sizes disagree.
        ValueError: An unknown tie rule.
    """
    matrix = np.atleast_2d(np.asarray(distances, dtype=np.float64))
    targets = as_float_vector(y_train)
    rule = TieRule(tie_rule)
    if n_neighbours < 1:
        raise AlgorithmUndefinedError(f"n_neighbours must be ≥ 1, got {n_neighbours}")
    if matrix.shape[1] != targets.size:
        raise AlgorithmUndefinedError(
            f"{matrix.shape[1]} distances per object for {targets.size} training targets"
        )
    if targets.size == 0:
        return np.full(matrix.shape[0], np.nan)
    return _nearest_mean(matrix, targets, n_neighbours, rule)


def predict_from(
    rho: npt.ArrayLike,
    y: npt.ArrayLike,
    train: npt.ArrayLike,
    test: npt.ArrayLike,
    n_neighbours: int = DEFAULT_NEIGHBOURS,
    tie_rule: TieRule | str = DEFAULT_TIE_RULE,
) -> FloatArray:
    """Predict the objects ``test`` from the training objects ``train`` of one sample (ρ of E₀)."""
    matrix = np.asarray(rho, dtype=np.float64)
    targets = as_float_vector(y)
    train_index = np.sort(np.asarray(train, dtype=np.int64))
    test_index = np.asarray(test, dtype=np.int64)
    return knn_predict(
        matrix[np.ix_(test_index, train_index)], targets[train_index], n_neighbours, tie_rule
    )


def leave_one_out(
    rho: npt.ArrayLike,
    y: npt.ArrayLike,
    n_neighbours: int = DEFAULT_NEIGHBOURS,
    tie_rule: TieRule | str = DEFAULT_TIE_RULE,
) -> FloatArray:
    """Every object predicted from all the others (E₀ leave-one-out).

    The object itself is left out; another object at distance 0 is a neighbour like any other.
    """
    matrix = np.array(rho, dtype=np.float64)
    targets = as_float_vector(y)
    rule = TieRule(tie_rule)
    np.fill_diagonal(matrix, np.inf)
    if targets.size < 2:
        return np.full(targets.size, np.nan)
    return _nearest_mean(matrix, targets, min(n_neighbours, targets.size - 1), rule)


def random_subsets(
    rng: np.random.Generator, population: npt.ArrayLike, size: int, draws: int
) -> IntArray:
    """``draws`` random subsets of ``size`` objects of ``population``, each in ascending index."""
    pool = np.asarray(population, dtype=np.int64)
    if not 0 <= size <= pool.size:
        raise AlgorithmUndefinedError(f"a subset of {size} from {pool.size} objects")
    rows = [np.sort(rng.choice(pool, size=size, replace=False)) for _ in range(draws)]
    return np.array(rows, dtype=np.int64).reshape(draws, size)


def kfold(rng: np.random.Generator, m: int, folds: int) -> tuple[IntArray, ...]:
    """K folds from a seeded permutation of the m objects; fold sizes differ by at most one.

    Raises:
        AlgorithmUndefinedError: fewer than 2 folds or more folds than objects.
    """
    if not 2 <= folds <= m:
        raise AlgorithmUndefinedError(f"{folds} folds for {m} objects (need 2 ≤ folds ≤ m)")
    permutation = rng.permutation(m)
    return tuple(np.sort(part).astype(np.int64) for part in np.array_split(permutation, folds))
