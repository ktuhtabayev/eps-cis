"""The baselines: established instance-selection methods for regression (ADR-030)."""

from __future__ import annotations

import numpy as np
import pytest

from eps_cis.core.baselines import (
    BASELINES,
    EnnParams,
    bin_codes,
    entropy_bins,
    reg_enn,
    select_baseline,
)
from eps_cis.data import Dataset
from eps_cis.errors import AlgorithmUndefinedError, ConfigError, RegistryError
from eps_cis.services.evaluation import EvaluationSettings, evaluate
from eps_cis.services.experiment import run_experiment

LINE = np.arange(12, dtype=float)
"""Twelve objects on a line, one unit apart."""
RHO = np.abs(LINE[:, None] - LINE[None, :])


def test_the_registry_holds_the_seven_methods():
    assert BASELINES.names() == [
        "regenn",
        "regcnn",
        "discenn",
        "drop2-re",
        "drop3-re",
        "drop2-rt",
        "drop3-rt",
    ]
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
