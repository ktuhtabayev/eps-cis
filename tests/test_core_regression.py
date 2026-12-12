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


def test_the_index_rule_breaks_ties_by_the_smaller_index():
    # object 1 is at distance 1 from 0 and 2: the smaller index wins (release 0.1.0)
    assert predict_from(RHO, Y, train=[2, 0], test=[1], tie_rule="index").tolist() == [10.0]
    assert knn_predict(RHO[[1]][:, [0, 2]], Y[[0, 2]], 2, "index").tolist() == [20.0]
    assert knn_predict(np.zeros((2, 0)), np.zeros(0)).shape == (2,)
    assert np.isnan(knn_predict(np.zeros((1, 0)), np.zeros(0))[0])
    with pytest.raises(AlgorithmUndefinedError, match="n_neighbours"):
        knn_predict(RHO, Y, 0)
    with pytest.raises(AlgorithmUndefinedError, match="distances per object"):
        knn_predict(RHO, Y[:2])
    with pytest.raises(ValueError, match="random"):
        knn_predict(RHO, Y, 1, "random")


def test_the_average_rule_takes_every_object_at_the_tied_distance():
    # 1-NN: objects 0 and 2 are both at distance 1 from object 1 → the mean of 10 and 30
    assert predict_from(RHO, Y, train=[2, 0], test=[1]).tolist() == [20.0]
    assert predict_from(RHO, Y, train=[2, 0], test=[1], tie_rule="average").tolist() == [20.0]
    # k = 2 from object 0: d₂ = 2 (objects 1 at 1, 2 at 2) → 20 and 30; no tie beyond
    assert knn_predict(RHO[[0]][:, [1, 2, 3]], Y[[1, 2, 3]], 2).tolist() == [25.0]
    # k = 2 with a tie at d₂: distances 1, 2, 2 → all three objects take part
    tied = np.array([[1.0, 2.0, 2.0]])
    assert knn_predict(tied, [3.0, 6.0, 9.0], 2).tolist() == [6.0]
    assert knn_predict(tied, [3.0, 6.0, 9.0], 2, "index").tolist() == [4.5]
    # k larger than the training sample: every object
    assert knn_predict(tied, [3.0, 6.0, 9.0], 9).tolist() == [6.0]
    # a single nearest object: its target exactly
    assert knn_predict(np.array([[0.3, 0.1, 0.2]]), [1.0, 7.25, 3.0]).tolist() == [7.25]


def test_cats_like_exact_ties():
    """Several training objects at ρ = 0 with different targets: the rule averages all of them.

    Cats has one quantitative feature (body weight, one decimal) besides the class, so many cats
    share their features exactly and lie at ρ = 0; the file is ordered by the target, so the
    index rule always takes the lightest heart of the group.
    """
    unified = np.array([[2.0, 0.0], [2.0, 0.0], [2.0, 0.0], [2.1, 0.0], [3.0, 1.0]])
    y_train = np.array([6.5, 7.0, 9.6, 8.0, 12.0])  # the file's order: y ascending within ties
    query = np.array([2.0, 0.0])
    distances = np.round(np.abs(unified - query).sum(axis=1), 10)[None, :]
    assert distances.tolist() == [[0.0, 0.0, 0.0, 0.1, 2.0]]
    assert knn_predict(distances, y_train, 1, "index").tolist() == [6.5]
    assert knn_predict(distances, y_train, 1).tolist() == [pytest.approx((6.5 + 7.0 + 9.6) / 3)]
    # 3-NN: the three objects at ρ = 0 exactly (d₃ = 0)
    assert knn_predict(distances, y_train, 3).tolist() == [pytest.approx((6.5 + 7.0 + 9.6) / 3)]
    # 2-NN: d₂ = 0, so all three tied objects take part under the average rule
    assert knn_predict(distances, y_train, 2).tolist() == [pytest.approx((6.5 + 7.0 + 9.6) / 3)]
    assert knn_predict(distances, y_train, 2, "index").tolist() == [6.75]
    # the average rule does not depend on the order of the training objects
    order = np.array([4, 2, 0, 3, 1])
    assert knn_predict(distances[:, order], y_train[order], 2).tolist() == [
        pytest.approx((6.5 + 7.0 + 9.6) / 3)
    ]


def test_the_average_rule_in_blocks_equals_the_whole(monkeypatch: pytest.MonkeyPatch):
    rng = np.random.default_rng(3)
    matrix = np.round(rng.integers(0, 4, size=(37, 11)) / 4, 10)
    y_train = rng.normal(size=11)
    whole = knn_predict(matrix, y_train, 3)
    monkeypatch.setattr("eps_cis.core.regression.BLOCK_CELLS", 25)
    np.testing.assert_array_equal(knn_predict(matrix, y_train, 3), whole)


def test_leave_one_out_never_uses_the_object_itself():
    assert leave_one_out(RHO, Y, tie_rule="index").tolist() == [20.0, 10.0, 20.0, 30.0]
    assert leave_one_out(RHO, Y, 2, "index").tolist() == [25.0, 20.0, 30.0, 25.0]
    # object 1 is at distance 1 from 0 and 2 → the average rule takes both
    assert leave_one_out(RHO, Y).tolist() == [20.0, 20.0, 30.0, 30.0]
    assert np.isnan(leave_one_out(np.zeros((1, 1)), [1.0])[0])
    # another object at distance 0 is a neighbour like any other
    twins = np.zeros((3, 3))
    assert leave_one_out(twins, [1.0, 2.0, 6.0]).tolist() == [4.0, 3.5, 1.5]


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
