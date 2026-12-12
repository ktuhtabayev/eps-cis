"""Services: the experiment runner and the analyses (the 16 readings, the sweep over p)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from eps_cis.config import DatasetConfig, EpsCISConfig, ExperimentConfig, ReadingsConfig, plugin
from eps_cis.core.readings import EpsilonFormula, Readings, all_readings
from eps_cis.data import Dataset
from eps_cis.errors import AlgorithmUndefinedError, ConfigError
from eps_cis.notation import object_set
from eps_cis.services.analysis import class_codes, compare_readings, p_sweep, with_readings
from eps_cis.services.experiment import (
    ExperimentResult,
    dataset_from_config,
    metric_label,
    run_experiment,
)

from .conftest import DATASETS, ROOT


@pytest.fixture(scope="module")
def default_experiment(default_dataset: Dataset) -> ExperimentResult:
    return run_experiment(dataset=default_dataset)


def test_the_default_experiment(default_experiment: ExperimentResult):
    assert object_set(default_experiment.result.selected) == "{S₁, S₃, S₄}"
    assert default_experiment.metric == "zhuravlev (auto · heterogeneous dataset)"
    assert default_experiment.preset == "literal"
    assert default_experiment.notes == ()
    assert all(case.occurs for case in default_experiment.cases)
    assert default_experiment.map.coordinates.shape == (6, 2)
    selected = default_experiment.selected_dataset
    assert selected.object_ids == ("S₁", "S₃", "S₄")
    assert selected.name.endswith("· R")
    assert default_experiment.reduced_dataset.m == 3


def test_datasets_come_from_the_configuration(tmp_path: Path):
    by_id = dataset_from_config(DatasetConfig(path="penguins-333"), ROOT)
    assert by_id.m == 333
    copy = tmp_path / "mine.dat"
    copy.write_bytes((DATASETS / "default.dat").read_bytes())
    relative = dataset_from_config(DatasetConfig(path="mine.dat", target=5), tmp_path)
    assert relative.m == 6
    assert dataset_from_config(DatasetConfig(path="builtin:cats-144")).m == 144


def test_metrics_and_features_follow_the_configuration(default_dataset: Dataset):
    euclid = ExperimentConfig(distance={"metric": plugin("euclidean"), "features": "quantitative"})
    assert metric_label(euclid, default_dataset) == "euclidean"
    run = run_experiment(euclid, dataset=default_dataset)
    assert run.distances.metric == "euclidean"
    named = ExperimentConfig(distance={"features": ("x1", "x2")})
    with pytest.raises(ConfigError, match="unknown features"):
        run_experiment(named, dataset=default_dataset)
    chosen = ExperimentConfig(distance={"features": ("x₂", "x₃")})
    assert run_experiment(chosen, dataset=default_dataset).distances.features.tolist() == [1, 2]
    with pytest.raises(AlgorithmUndefinedError, match="two objects"):
        run_experiment(dataset=default_dataset.subset([0]))


def test_the_sixteen_readings(default_dataset: Dataset):
    runs = compare_readings(default_dataset)
    assert [run.code for run in runs] == [r.code for r in all_readings()]
    assert object_set(runs[0].result.selected) == "{S₁, S₃, S₄}"
    assert runs[0].order == (1, 5, 0)
    assert runs[0].class_names == ("Adelie", "Chinstrap", "Gentoo")
    assert sum(runs[0].reduced_by_class) + sum(runs[0].selected_by_class) == 6
    assert runs[0].mean_y(default_dataset, "selected") == pytest.approx(4625.0)
    distinct = {object_set(run.result.selected) for run in runs}
    assert len(distinct) == 7


def test_the_p_sweep(default_dataset: Dataset):
    sweep = p_sweep(default_dataset, ps=range(2, 6))
    assert [row.p for row in sweep.of("sum")] == [2, 3, 4, 5]
    assert len(sweep.rows) == 8
    first = sweep.of(EpsilonFormula.RANGE)[0]
    assert first.epsilon == pytest.approx(1375.0)
    assert first.selected + first.reduced == 6
    assert 0 <= first.share <= 1


def test_an_undefined_epsilon_is_reported_in_the_sweep():
    flat = Dataset(
        X=np.array([[1.0], [2.0], [3.0]]), y=[5.0, 5.0, 5.0], feature_types=("quantitative",)
    )
    sweep = p_sweep(flat, ps=[2])
    sum_row, range_row = sweep.rows
    assert sum_row.undefined == ""
    assert math.isnan(range_row.epsilon)
    assert "needs a target that is not constant" in range_row.undefined
    assert math.isnan(range_row.share)
    codes, names = class_codes(flat)
    assert names == ("—",)
    assert codes.tolist() == [1, 1, 1]


def test_with_readings_replaces_k_and_the_readings():
    config = ExperimentConfig(
        eps_cis=EpsCISConfig(p=4, readings=ReadingsConfig(tie="higher-index"))
    )
    other = with_readings(config, Readings.from_code("2111"), p=8)
    assert other.p == 8
    assert other.readings.code == "2111"
    assert with_readings(config, Readings()).p == 4
