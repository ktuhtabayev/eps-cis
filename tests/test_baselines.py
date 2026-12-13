"""The baselines: established instance-selection methods for regression (ADR-030)."""

from __future__ import annotations

import numpy as np
import pytest

from eps_cis.core.baselines import (
    BASELINES,
    SUBMITTED,
    EnnParams,
    bin_codes,
    entropy_bins,
    reg_enn,
    seeded_params,
    select_baseline,
)
from eps_cis.data import Dataset
from eps_cis.errors import AlgorithmUndefinedError, ConfigError, RegistryError
from eps_cis.services.evaluation import EvaluationSettings, evaluate
from eps_cis.services.experiment import run_experiment

LINE = np.arange(12, dtype=float)
"""Twelve objects on a line, one unit apart."""
RHO = np.abs(LINE[:, None] - LINE[None, :])


def test_the_registry_holds_the_eight_methods():
    assert BASELINES.names() == [
        "regenn",
        "regcnn",
        "discenn",
        "drop2-re",
        "drop3-re",
        "drop2-rt",
        "drop3-rt",
        "crdisa",
    ]
    assert list(SUBMITTED) == BASELINES.names()[:7]
    with pytest.raises(RegistryError):
        select_baseline("nothing", RHO, LINE)
    with pytest.raises(AlgorithmUndefinedError, match="shape"):
        select_baseline("regenn", RHO, LINE[:3])
    with pytest.raises(ConfigError, match="invalid parameters"):
        select_baseline("regenn", RHO, LINE, {"alpha": -1})


def test_regenn_removes_an_outlier():
    y = np.full(12, 10.0) + np.linspace(0, 0.5, 12)
    y[5] = 100.0
    kept = select_baseline("regenn", RHO, y, {"k": 3, "alpha": 2.0})
    assert 5 not in kept
    assert len(kept) == 11
    assert reg_enn(RHO, y, EnnParams(k=3, alpha=1e5)).size == 12


def test_regcnn_keeps_the_first_object_and_what_it_cannot_predict():
    y = np.repeat([0.0, 50.0, 100.0], 4)
    kept = select_baseline("regcnn", RHO, y, {"k": 3, "alpha": 0.25})
    assert kept[0] == 0
    assert 4 in kept  # the first of the second level is predicted badly from the first level
    assert 8 in kept
    assert len(kept) < 12
    assert select_baseline("regcnn", np.zeros((0, 0)), np.zeros(0)).size == 0


def test_discretization_and_enn():
    assert entropy_bins(np.full(5, 3.0)) == 1
    assert bin_codes(np.array([0.0, 5.0, 10.0]), 2).tolist() == [0, 1, 1]
    assert bin_codes(np.array([1.0, 1.0]), 3).tolist() == [0, 0]
    two_levels = np.repeat([0.0, 10.0], 6)
    assert entropy_bins(two_levels) >= 2
    y = two_levels.copy()
    y[2] = 10.0  # an object of the upper level among the lower neighbours
    kept = select_baseline("discenn", RHO, y, {"k": 3})
    assert 2 not in kept
    single = select_baseline("discenn", np.zeros((1, 1)), np.array([1.0]))
    assert single.tolist() == [0]


@pytest.mark.parametrize("name", ["drop2-re", "drop3-re", "drop2-rt", "drop3-rt"])
def test_drop_variants_thin_out_a_smooth_line(name: str):
    y = 2.0 * LINE + 1.0
    kept = select_baseline(name, RHO, y, {"k": 3})
    assert 0 < len(kept) < 12
    assert list(kept) == sorted(kept)
    again = select_baseline(name, RHO, y, {"k": 3})
    np.testing.assert_array_equal(kept, again)


def test_drop_on_the_objects_of_the_example(default_distances, default_dataset: Dataset):
    rho, y = default_distances.matrix, default_dataset.y
    assert select_baseline("drop2-re", rho, y).tolist() == [0, 2, 3]
    assert select_baseline("drop2-rt", rho, y).tolist() == [4, 5]
    assert select_baseline("regenn", rho, y).size == 6


def test_the_evaluation_runs_every_baseline(default_dataset: Dataset):
    settings = EvaluationSettings(folds=3, draws=3, baselines=tuple(BASELINES.names()))
    evaluation = evaluate(settings=settings, run=run_experiment(dataset=default_dataset))
    assert set(BASELINES.names()) <= set(evaluation.in_sample.samples)
    assert evaluation.cross is not None
    assert set(BASELINES.names()) <= set(evaluation.cross.sizes)


# ---------------------------------------------------------------------- CRDISA (ADR-039)


def _crdisa_as_written(x: np.ndarray, y: np.ndarray, seed: int, k: int = 9, lam: float = 2.5):
    """CRDISA word for word from its paper (Eq. 1–8, Alg. 1–5), in the difference space.

    Every expert xᵢ holds its knowledge base Kᵢ = {(xᵢ − xⱼ, yᵢ − yⱼ) | j ≠ i} (Eq. 1–2) and
    predicts x by ŷ = yᵢ + mean Δyᵢₚ over the k difference vectors nearest to xᵢ − x (Eq. 4).
    """
    m = y.size
    order = np.random.default_rng(seed).permutation(m)
    halves = np.sort(order[: m // 2]), np.sort(order[m // 2 :])
    kept: set[int] = set()
    for experts, checks in (halves, halves[::-1]):
        boundary = []
        for j in checks:
            others = checks[checks != j]
            nearest = others[np.argsort(np.linalg.norm(x[others] - x[j], axis=1))[:k]]
            boundary.append(lam * np.std(y[nearest]))  # Eq. (5)
        right = np.zeros((experts.size, checks.size), dtype=bool)
        for row, i in enumerate(experts):
            base = experts[experts != i]
            dx, dy = x[i] - x[base], y[i] - y[base]  # Kᵢ (Eq. 2)
            for column, j in enumerate(checks):
                query = x[i] - x[j]
                nearest = np.argsort(np.linalg.norm(dx - query, axis=1))[:k]
                estimate = y[i] + dy[nearest].mean()  # Eq. (4)
                right[row, column] = abs(estimate - y[j]) <= boundary[column]  # Eq. (6)
        reliable = right.sum(axis=0) > experts.size / 2  # Eq. (7)
        if reliable.any():
            score = right[:, reliable].sum(axis=1)
            kept |= set(experts[score > reliable.sum() / 2].tolist())  # Eq. (8)
    return np.array(sorted(kept), dtype=np.int64)


@pytest.mark.parametrize("seed", [0, 1, 7])
def test_crdisa_follows_its_paper_word_for_word(seed: int):
    rng = np.random.default_rng(seed)
    x = rng.random((40, 3))
    y = x @ np.array([3.0, -1.0, 2.0]) + rng.normal(0.0, 0.3, 40)
    rho = np.linalg.norm(x[:, None, :] - x[None, :, :], axis=2)
    kept = select_baseline("crdisa", rho, y, {"seed": seed})
    np.testing.assert_array_equal(kept, _crdisa_as_written(x, y, seed))
    assert 0 < kept.size < 40


def test_crdisa_drops_an_object_whose_target_is_far_from_its_neighbours():
    y = 2.0 * LINE + 1.0
    y[6] = 80.0
    kept = select_baseline("crdisa", RHO, y, {"k": 3, "seed": 0})
    assert 6 not in kept
    assert list(kept) == sorted(kept)


def test_crdisa_is_reproducible_and_seeded_by_the_run():
    rng = np.random.default_rng(3)
    y = rng.normal(size=30)
    rho = np.abs(np.arange(30.0)[:, None] - np.arange(30.0)[None, :])
    first = select_baseline("crdisa", rho, y, {"seed": 5})
    np.testing.assert_array_equal(first, select_baseline("crdisa", rho, y, {"seed": 5}))
    assert seeded_params("regenn", np.random.default_rng(0)) is None
    own = seeded_params("crdisa", np.random.default_rng(0))
    assert own == seeded_params("crdisa", np.random.default_rng(0))
    assert own is not None
    assert isinstance(own["seed"], int)
    with pytest.raises(ConfigError, match="invalid parameters"):
        select_baseline("crdisa", rho, y, {"seed": -1})


@pytest.mark.parametrize("m", [0, 1, 2, 3, 4])
def test_crdisa_on_tiny_samples(m: int):
    y = np.arange(m, dtype=float)
    rho = np.abs(y[:, None] - y[None, :])
    kept = select_baseline("crdisa", rho, y)
    assert set(kept.tolist()) <= set(range(m))
    if m < 2:
        assert kept.tolist() == list(range(m))
