"""k-NN regression, its measures, random subsets and folds (ADR-028)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from eps_cis.core.regression import (
    Scores,
    at_least_as_good,
    kfold,
    knn_predict,
    leave_one_out,
    predict_from,
    random_subsets,
    scores,
)
from eps_cis.errors import AlgorithmUndefinedError

RHO = np.array(
    [
        [0.0, 1.0, 2.0, 3.0],
        [1.0, 0.0, 1.0, 2.0],
        [2.0, 1.0, 0.0, 1.0],
        [3.0, 2.0, 1.0, 0.0],
    ]
)
Y = np.array([10.0, 20.0, 30.0, 40.0])


def test_one_nearest_neighbour_breaks_ties_by_the_smaller_index():
    # object 1 is at distance 1 from 0 and 2: the smaller index wins
    assert predict_from(RHO, Y, train=[2, 0], test=[1]).tolist() == [10.0]
    assert knn_predict(RHO[[1]][:, [0, 2]], Y[[0, 2]], 2).tolist() == [20.0]
    assert knn_predict(np.zeros((2, 0)), np.zeros(0)).shape == (2,)
    assert np.isnan(knn_predict(np.zeros((1, 0)), np.zeros(0))[0])
    with pytest.raises(AlgorithmUndefinedError, match="n_neighbours"):
        knn_predict(RHO, Y, 0)
    with pytest.raises(AlgorithmUndefinedError, match="distances per object"):
        knn_predict(RHO, Y[:2])


def test_leave_one_out_never_uses_the_object_itself():
    assert leave_one_out(RHO, Y).tolist() == [20.0, 10.0, 20.0, 30.0]
    assert leave_one_out(RHO, Y, 2).tolist() == [25.0, 20.0, 30.0, 25.0]
    assert np.isnan(leave_one_out(np.zeros((1, 1)), [1.0])[0])


def test_measures():
    perfect = scores(Y, Y)
    assert (perfect.mae, perfect.rmse, perfect.r2, perfect.count) == (0.0, 0.0, 1.0, 4)
    off = scores([1.0, 3.0], [2.0, 2.0])
    assert off.mae == 1.0
    assert off.rmse == 1.0
    assert off.r2 == 0.0
    assert math.isnan(scores([2.0, 2.0], [1.0, 3.0]).r2)
    assert scores([], []).count == 0
    assert math.isnan(scores([1.0], [np.nan]).mae)
    assert Scores.empty().as_dict()["R²"] != Scores.empty().as_dict()["R²"]
    better, worse = scores(Y, Y), scores(Y, Y + 1)
    assert at_least_as_good(better, worse, "MAE")
    assert at_least_as_good(better, worse, "R²")
    assert not at_least_as_good(worse, better, "RMSE")
    assert not at_least_as_good(Scores.empty(), better, "MAE")


def test_random_subsets_and_folds_are_seeded():
    draws = random_subsets(np.random.default_rng(0), np.arange(10), 3, 5)
    again = random_subsets(np.random.default_rng(0), np.arange(10), 3, 5)
    assert draws.shape == (5, 3)
    np.testing.assert_array_equal(draws, again)
    assert all(list(row) == sorted(row) for row in draws)
    assert random_subsets(np.random.default_rng(0), np.arange(3), 0, 2).shape == (2, 0)
    with pytest.raises(AlgorithmUndefinedError, match="subset"):
        random_subsets(np.random.default_rng(0), np.arange(3), 4, 1)
    folds = kfold(np.random.default_rng(1), 11, 3)
    assert sorted(np.concatenate(folds).tolist()) == list(range(11))
    assert sorted(len(f) for f in folds) == [3, 4, 4]
    with pytest.raises(AlgorithmUndefinedError, match="folds"):
        kfold(np.random.default_rng(1), 3, 4)
