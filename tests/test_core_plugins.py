"""Step 0: the registries, normalizers, metrics and the distance pipeline."""

from __future__ import annotations

import numpy as np
import pytest
from pydantic.dataclasses import dataclass as params_dataclass

from eps_cis.core.distances import (
    TYPE_METRICS,
    auto_metric,
    compute_distances,
    cross_distances,
    kind_of,
    select_features,
)
from eps_cis.core.mapping import classical_mds, orient
from eps_cis.core.metrics import METRICS, traits_of
from eps_cis.core.neighbours import neighbour_order, neighbour_ranks
from eps_cis.core.normalizers import NORMALIZERS, decimal_power
from eps_cis.core.registry import PARAMS_CONFIG, Registry, normalize_name
from eps_cis.data import Dataset
from eps_cis.errors import ConfigError, RegistryError

X = np.array([[1.0, 10.0, 1.0], [2.0, 30.0, 2.0], [4.0, 20.0, 1.0], [3.0, 20.0, 3.0]])
"""Two quantitative features and a nominal one."""
Q = np.array([True, True, False])


def test_registry_names_aliases_and_parameters():
    registry: Registry[object] = Registry("things")
    registry.add("My Thing", object(), aliases=("other_name",), summary="s")
    assert "my-thing" in registry
    assert "other-name" in registry
    assert 3 not in registry
    assert "" not in registry
    assert registry.info("OTHER NAME").name == "my-thing"
    with pytest.raises(RegistryError, match="already registered"):
        registry.add("my_thing", object())
    registry.add("my-thing", 1, replace=True)
    assert registry.get("my-thing") == 1
    with pytest.raises(RegistryError, match="unknown things"):
        registry.get("nothing")
    with pytest.raises(RegistryError, match="empty"):
        normalize_name("  ")
    assert registry.entry_point_group == "eps_cis.things"
    assert registry.load_entry_points() == 0
    assert len(registry) == 1
    assert "my-thing" in repr(registry)

    @params_dataclass(frozen=True, config=PARAMS_CONFIG)
    class Params:
        size: int = 1

    registry.add("sized", object(), params_type=Params)
    assert registry.make_params("sized", {"size": 3}).size == 3
    with pytest.raises(ConfigError, match="invalid parameters"):
        registry.make_params("sized", {"size": "big", "colour": 1})
    with pytest.raises(ConfigError, match="takes no parameters"):
        registry.make_params("my-thing", {"a": 1})
    assert registry.make_params("my-thing") is None
    decorated = registry.register("decorated")(len)
    assert decorated is len


def test_minmax_maps_to_the_unit_interval_and_constants_to_zero():
    values = np.column_stack([X, np.full(4, 5.0)])
    mask = np.append(Q, True)
    scaling = NORMALIZERS.get("minmax")(values, mask, None)
    unified = scaling.transform(values)
    np.testing.assert_allclose(unified[:, 0], [0, 1 / 3, 1, 2 / 3])
    np.testing.assert_array_equal(unified[:, 2], X[:, 2])  # nominal codes unchanged
    np.testing.assert_array_equal(unified[:, 3], 0.0)
    with pytest.raises(ValueError, match="features"):
        scaling.transform(X)
    assert scaling.statistics["min"][0] == 1.0


@pytest.mark.parametrize("name", NORMALIZERS.names())
def test_every_normalizer_keeps_nominal_codes(name: str):
    scaling = NORMALIZERS.get(name)(X, Q, NORMALIZERS.make_params(name))
    unified = scaling.transform(X)
    np.testing.assert_array_equal(unified[:, 2], X[:, 2])
    assert np.all(np.isfinite(unified))
    outside = scaling.transform(np.array([[10.0, -5.0, 9.0]]))
    assert np.all(np.isfinite(outside))


def test_normalizers_on_details():
    z = NORMALIZERS.get("z-score")(X, Q, NORMALIZERS.make_params("z-score", {"ddof": 0}))
    assert z.transform(X)[:, 0].mean() == pytest.approx(0.0)
    rank = NORMALIZERS.get("rank")(X, Q, None)
    np.testing.assert_allclose(rank.transform(X)[:, 1], [0, 1, 0.5, 0.5])
    np.testing.assert_allclose(rank.transform(np.array([[0.0, 25.0, 1.0]]))[0, :2], [0, 0.75])
    unit = NORMALIZERS.get("unit-length")(X, Q, None).transform(np.array([[0.0, 0.0, 1.0]]))
    np.testing.assert_array_equal(unit, [[0.0, 0.0, 1.0]])
    assert decimal_power(0.0) == 0
    assert decimal_power(999.0) == 3
    assert decimal_power(1000.0) == 4
    assert decimal_power(0.5) == 0
    one = NORMALIZERS.get("z-score")(X[:1], Q, None).transform(X[:1])
    assert np.all(np.isfinite(one))
    robust = NORMALIZERS.get("robust")(X, Q, None)
    assert np.all(np.isfinite(robust.transform(X)))
    nominal_only = NORMALIZERS.get("robust")(X[:, 2:], np.array([False]), None)
    np.testing.assert_array_equal(nominal_only.transform(X[:, 2:]), X[:, 2:])


def test_zhuravlev_is_the_sum_of_both_parts():
    distances = compute_distances(X, Q, metric="zhuravlev")
    assert distances.metric == "zhuravlev"
    np.testing.assert_allclose(
        distances.matrix, distances.quantitative_part + distances.nominal_part, atol=1e-10
    )
    assert distances.matrix[0, 1] == pytest.approx(1 / 3 + 1.0 + 1.0)
    assert np.array_equal(distances.matrix, distances.matrix.T)
    assert distances.m == 4


def test_the_metric_follows_the_dataset_type():
    assert kind_of(np.array([True, True])) == "quantitative"
    assert kind_of(np.array([False])) == "nominal"
    assert kind_of(Q) == "heterogeneous"
    assert auto_metric(Q) == "zhuravlev"
    assert auto_metric(np.array([True])) == "euclidean"
    assert auto_metric(np.array([False])) == "hamming"
    assert auto_metric(Q, {**TYPE_METRICS, "heterogeneous": "gower"}) == "gower"
    assert compute_distances(X[:, :2], Q[:2]).metric == "euclidean"


@pytest.mark.parametrize("name", METRICS.names())
def test_every_metric_is_a_rounded_symmetric_distance(name: str):
    domain = traits_of(METRICS.get(name)).domain
    distances = compute_distances(X, Q, metric=name)
    matrix = distances.matrix
    assert np.allclose(np.diag(matrix), 0.0)
    assert np.array_equal(matrix, matrix.T)
    assert np.all(matrix >= 0)
    assert np.array_equal(matrix, np.round(matrix, 10))
    expected = {"quantitative": [0, 1], "nominal": [2], "any": [0, 1, 2]}[domain]
    assert distances.features.tolist() == expected
    held_out = cross_distances(distances, X[:2])
    np.testing.assert_allclose(held_out, matrix[:2], atol=1e-9)


def test_metric_details():
    euclid = compute_distances(X[:, :2], Q[:2], metric="euclidean").matrix
    assert euclid[0, 1] == pytest.approx(np.hypot(1 / 3, 1.0))
    weighted = compute_distances(
        X, Q, metric="weighted-zhuravlev", metric_params={"nominal_weight": 2.0}
    )
    assert weighted.matrix[0, 1] == pytest.approx(1 / 3 + 1.0 + 2.0)
    with pytest.raises(ConfigError, match="feature weights"):
        compute_distances(X, Q, metric="weighted-zhuravlev", metric_params={"feature_weights": [1]})
    with pytest.raises(ConfigError, match="invalid parameters"):
        compute_distances(
            X, Q, metric="weighted-zhuravlev", metric_params={"feature_weights": [-1, 1, 1]}
        )
    minkowski = compute_distances(X[:, :2], Q[:2], metric="minkowski", metric_params={"p": 1})
    manhattan = compute_distances(X[:, :2], Q[:2], metric="manhattan")
    np.testing.assert_allclose(minkowski.matrix, manhattan.matrix)
    zero = np.zeros((2, 2))
    assert (
        compute_distances(zero, np.array([True, True]), metric="cosine", normalizer="none").matrix[
            0, 1
        ]
        == 0
    )
    single = compute_distances(X[:1, :2], Q[:2], metric="mahalanobis").matrix
    assert single.shape == (1, 1)


def test_feature_selection_is_checked():
    assert select_features(Q, "nominal").tolist() == [2]
    assert select_features(Q, [0, 2]).tolist() == [0, 2]
    with pytest.raises(ConfigError, match="unknown feature selection"):
        select_features(Q, "some")
    with pytest.raises(ConfigError, match="out of range"):
        select_features(Q, [5])
    with pytest.raises(ConfigError, match="repeats"):
        select_features(Q, [0, 0])
    with pytest.raises(ConfigError, match="empty"):
        select_features(np.array([True]), "nominal")
    with pytest.raises(ConfigError, match="quantitative features only"):
        select_features(Q, "all", domain="quantitative", metric="euclidean")
    with pytest.raises(ConfigError, match="nominal features only"):
        select_features(Q, "all", domain="nominal", metric="hamming")
    with pytest.raises(ConfigError, match="feature types"):
        compute_distances(X, Q[:2])


def test_neighbours_order_ties_by_index(default_distances):
    order = neighbour_order(default_distances.matrix)
    assert order[0].tolist() == [1, 5, 4, 2, 3]
    ranks = neighbour_ranks(default_distances.matrix)
    assert ranks[0].tolist() == [0, 1, 4, 5, 3, 2]
    tie = neighbour_order(np.array([[0.0, 1.0, 1.0], [1.0, 0.0, 2.0], [1.0, 2.0, 0.0]]))
    assert tie[0].tolist() == [1, 2]


def test_the_map_reproduces_the_workbook(default_distances, default_dataset: Dataset):
    mapped = classical_mds(default_distances.matrix, default_dataset.y)
    np.testing.assert_array_equal(
        mapped.coordinates,
        [
            [-2.81617, 1.505202],
            [-2.266917, -0.780731],
            [2.0121, -0.781875],
            [2.322551, -0.544592],
            [2.026291, 1.839013],
            [-1.277855, -1.237017],
        ],
    )
    assert mapped.note == "correlation with ρ = 0.963, stress-1 = 0.12"
    unoriented = classical_mds(default_distances.matrix)
    assert np.abs(unoriented.coordinates).max() == pytest.approx(np.abs(mapped.coordinates).max())
    np.testing.assert_array_equal(orient(np.array([1.0, -3.0]), None), [1.0, -3.0])
    np.testing.assert_array_equal(orient(np.array([3.0, -1.0]), np.array([5.0, 5.0])), [-3.0, 1.0])
    assert classical_mds(np.zeros((1, 1))).coordinates.shape == (1, 2)
