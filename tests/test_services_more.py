"""Services: run folders, dataset summaries, the evaluation (ADR-018, ADR-028)."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest

from eps_cis.config import EpsCISConfig, ExperimentConfig, dumps, load_config
from eps_cis.config.presets import project_configs
from eps_cis.core.baselines import select_baseline
from eps_cis.core.distances import compute_distances, cross_distances
from eps_cis.core.readings import Readings
from eps_cis.core.regression import kfold
from eps_cis.data import Dataset
from eps_cis.errors import ConfigError
from eps_cis.services.datasets import folder_summaries, summarize
from eps_cis.services.evaluation import (
    EvaluationSettings,
    evaluate,
    evaluate_many,
    fit_fold,
    select_eps_cis,
    streams,
    summary_rows,
)
from eps_cis.services.experiment import run_experiment
from eps_cis.services.runs import (
    RunError,
    dataset_from_data,
    dataset_to_data,
    latest_run,
    list_runs,
    load_run,
    read_manifest,
    save_run,
    verify_files,
)

from .conftest import BUILTIN_COUNT, CONFIGS, ROOT


def test_the_project_configurations_are_written_by_the_package():
    for name, config in project_configs().items():
        path = CONFIGS / name
        assert path.read_text(encoding="utf-8") == dumps(config)
        assert load_config(path) == config
    full = run_experiment(project_configs()["penguins-333.yaml"], base_dir=ROOT)
    assert (full.result.selected.size, full.result.reduced.size) == (95, 238)


def test_a_run_folder_repeats_itself(tmp_path: Path, default_dataset: Dataset):
    run = run_experiment(dataset=default_dataset)
    folder = save_run(run, tmp_path)
    names = sorted(path.name for path in folder.iterdir())
    assert names == [
        "config.yaml",
        "dataset.json",
        "manifest.yaml",
        "reduced.csv",
        "reduced.dat",
        "result.json",
        "selected.csv",
        "selected.dat",
    ]
    manifest = read_manifest(folder)
    assert manifest["result"]["R"] == "{S₁, S₃, S₄}"
    assert manifest["dataset"]["source"] == "datasets/default.dat"
    assert manifest["versions"]["numpy"] == np.__version__
    assert not any(":\\" in str(value) for value in manifest["dataset"].values())
    assert (folder / "selected.csv").read_bytes().startswith(b"3,6,2,,,,\r\n")
    again = load_run(folder)
    assert again.result.selected.tolist() == run.result.selected.tolist()
    second = save_run(run, tmp_path)
    assert second != folder
    infos = list_runs(tmp_path)
    assert len(infos) == 2
    assert infos[0].selected == 3
    assert latest_run(tmp_path) == infos[0].folder
    assert list_runs(tmp_path / "none") == []
    assert latest_run(tmp_path / "none") is None


def test_changed_or_broken_runs_are_refused(tmp_path: Path, default_dataset: Dataset):
    folder = save_run(run_experiment(dataset=default_dataset), tmp_path)
    (folder / "selected.dat").write_text("changed", encoding="utf-8")
    assert verify_files(folder) == ["selected.dat: changed since the run"]
    with pytest.raises(RunError, match="changed since the run"):
        load_run(folder)
    (folder / "selected.dat").unlink()
    assert verify_files(folder) == ["selected.dat: missing"]
    broken = tmp_path / "broken"
    broken.mkdir()
    with pytest.raises(RunError, match="no readable"):
        read_manifest(broken)
    (broken / "manifest.yaml").write_text("a: 1", encoding="utf-8")
    with pytest.raises(RunError, match="not an ε-CIS run"):
        read_manifest(broken)
    assert len(list_runs(tmp_path)) == 1


def test_a_run_that_no_longer_repeats_is_refused(tmp_path: Path, default_dataset: Dataset):
    folder = save_run(run_experiment(dataset=default_dataset), tmp_path)
    result = json.loads((folder / "result.json").read_text(encoding="utf-8"))
    result["selected"] = [0]
    (folder / "result.json").write_text(json.dumps(result), encoding="utf-8")
    manifest = (folder / "manifest.yaml").read_text(encoding="utf-8")
    import hashlib

    digest = hashlib.sha256((folder / "result.json").read_bytes()).hexdigest()
    lines = [
        f"  result.json: {digest}" if line.startswith("  result.json:") else line
        for line in manifest.splitlines()
    ]
    (folder / "manifest.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(RunError, match="no longer gives"):
        load_run(folder)


def test_datasets_round_trip_through_plain_data(default_dataset: Dataset):
    again = dataset_from_data(dataset_to_data(default_dataset))
    assert again.content_hash() == default_dataset.content_hash()
    assert again.to_lab().shape == default_dataset.to_lab().shape
    plain = Dataset(X=[[1.0], [2.0]], y=[1.0, 2.0], feature_types=("quantitative",))
    assert dataset_from_data(dataset_to_data(plain)).origin is None


def test_dataset_summaries(default_dataset: Dataset, tmp_path: Path):
    summary = summarize(default_dataset)
    assert (summary.m, summary.n, summary.quantitative, summary.nominal) == (6, 6, 3, 3)
    assert summary.target == "5 body_mass_g (body mass, g)"
    assert summary.y_range == "3250 – 6000"
    assert summary.metric == "zhuravlev"
    rows = folder_summaries(ROOT)
    assert len(rows) == BUILTIN_COUNT
    assert {row.kind for row in rows} == {"heterogeneous"}
    cats = folder_summaries(ROOT, ids=["cats-144"])[0]
    assert cats.folder == "Quantitative/Cats"
    assert cats.target == "2 Hwt (heart weight, g)"
    plain = Dataset(X=[[1.0], [2.0]], y=[1.0, 2.0], feature_types=("quantitative",))
    assert summarize(plain).target == "y"
    assert folder_summaries(tmp_path) == []


def test_the_evaluation_of_the_six_objects(default_dataset: Dataset):
    settings = EvaluationSettings(folds=3, draws=20, seed=0)
    evaluation = evaluate(default_dataset, settings=settings)
    assert evaluation.in_sample.sizes == {"R": 3.0, "D": 3.0, "E₀": 6.0}
    r_to_d = evaluation.in_sample.samples["R"]
    assert r_to_d.count == 3
    assert evaluation.cross is not None
    assert evaluation.cross.samples["E₀"].count == 6
    rows = summary_rows(evaluation)
    assert {row["sample"] for row in rows} == {"R", "D", "E₀"}
    assert 0 <= evaluation.in_sample.random["R"].at_least_as_good("MAE") <= 20
    again = evaluate(default_dataset, settings=settings)
    assert summary_rows(again) == rows  # the same seed, the same numbers


def test_the_seed_streams_are_independent():
    rng = streams(3)
    assert rng(1).integers(1000) == streams(3)(1).integers(1000)
    assert rng(0).integers(10**9) != rng(1).integers(10**9)
    first = EvaluationSettings(draws=5)
    assert first.folds == 10


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"n_neighbours": 0}, "n_neighbours"),
        ({"folds": 1}, "folds"),
        ({"draws": 0}, "draws"),
    ],
)
def test_settings_are_checked(options: dict[str, int], message: str):
    with pytest.raises(ConfigError, match=message):
        EvaluationSettings(**options)


def test_more_folds_than_objects_and_several_datasets(default_dataset: Dataset):
    with pytest.raises(ConfigError, match="folds"):
        evaluate(default_dataset, settings=EvaluationSettings(folds=7, draws=2))
    seen = []
    many = evaluate_many(
        [default_dataset], settings=EvaluationSettings(folds=0, draws=2), progress=seen.append
    )
    assert seen == ["Penguins (6, 6, 3)"]
    assert many[0].cross is None
    assert [name for name, _ in many[0].parts] == ["in-sample"]


def test_an_empty_training_sample_falls_back_to_all_objects():
    data = Dataset(X=[[0.0], [1.0], [2.0]], y=[1.0, 50.0, 100.0], feature_types=("quantitative",))
    evaluation = evaluate(data, settings=EvaluationSettings(folds=0, draws=3))
    assert evaluation.in_sample.sizes["R"] == 0.0
    # R is empty: its complement (every object) is predicted leave-one-out from E₀ instead
    assert evaluation.in_sample.samples["R"] == evaluation.in_sample.samples["E₀"]
    assert evaluation.in_sample.fallbacks["R"] == 1
    assert evaluation.in_sample.fallbacks["random R"] == 3
    assert evaluation.in_sample.fallbacks["D"] == 0
    assert any("R is empty" in note for note in evaluation.notes)


def _nominal(values: int, y: list[float]) -> Dataset:
    return Dataset(
        X=[[float(v)] for v in range(values)], y=y, feature_types=("nominal",), name="nominal"
    )


def test_cross_validation_never_drops_an_object():
    # every pair of a training part is ε-close and at distance 1: all of T goes to R, D is empty
    data = _nominal(6, [10.0, 10.2, 10.4, 10.6, 10.8, 11.0])
    config = ExperimentConfig(eps_cis=EpsCISConfig(p=2))
    evaluation = evaluate(data, config, EvaluationSettings(folds=3, draws=4))
    cross = evaluation.cross
    assert cross is not None
    assert cross.sizes["D"] == 0.0
    assert cross.fallbacks["D"] == 3
    assert cross.fallbacks["random D"] == 3 * 4
    assert cross.fallbacks["R"] == 0
    assert cross.samples["D"] == cross.samples["E₀"]  # every object predicted from T
    assert cross.samples["D"].count == 6
    assert sum(note.startswith("fold") and "D is empty" in note for note in evaluation.notes) == 3
    assert evaluation.in_sample.fallbacks["D"] == 1  # in-sample too: all six objects go to R


def test_a_fold_where_eps_cis_is_undefined_falls_back():
    # ε > 0 on all objects (−10 + 20 > 0) but not on the fold that holds out 20
    y = [-10.0, -9.0, -8.0, -7.0, -6.0, -5.0, 20.0]
    data = Dataset(X=[[float(v)] for v in range(7)], y=y, feature_types=("quantitative",))
    config = ExperimentConfig(eps_cis=EpsCISConfig(p=2))
    evaluation = evaluate(data, config, EvaluationSettings(folds=7, draws=2))
    cross = evaluation.cross
    assert cross is not None
    assert cross.fallbacks["R"] == cross.fallbacks["D"] == 1
    assert cross.fallbacks["random R"] == cross.fallbacks["random D"] == 2
    assert cross.samples["R"].count == cross.samples["D"].count == 7
    assert any("undefined" in note for note in evaluation.notes)


def test_the_held_out_fold_never_influences_the_training_part(penguins333: Dataset):
    """Step 0, ε, ε-CIS and the baselines are fitted on T only (ADR-028, ADR-032)."""
    config = ExperimentConfig()
    folds = kfold(np.random.default_rng(1), penguins333.m, 10)
    held_out = folds[3]
    train = np.setdiff1d(np.arange(penguins333.m), held_out)
    changed_X = np.array(penguins333.X, dtype=np.float64)
    changed_y = np.array(penguins333.y, dtype=np.float64)
    quantitative = np.flatnonzero(penguins333.quantitative)
    changed_X[np.ix_(held_out, quantitative)] *= 1000.0  # far outside the range of T
    changed_X[np.ix_(held_out, quantitative)] -= 77.0
    changed_y[held_out] = -1e6  # would make ε ≤ 0 if it entered ε
    changed = dataclasses.replace(penguins333, X=changed_X, y=changed_y, origin=None)
    first = fit_fold(penguins333, config, train, held_out)
    second = fit_fold(changed, config, train, held_out)
    np.testing.assert_array_equal(first.step.scaling.offset, second.step.scaling.offset)
    np.testing.assert_array_equal(first.step.scaling.scale, second.step.scaling.scale)
    np.testing.assert_array_equal(first.step.matrix, second.step.matrix)
    np.testing.assert_array_equal(first.part.y, second.part.y)
    for code in ("1111", "2111", "1211", "2211"):
        reading = Readings.from_code(code)
        a = select_eps_cis(first.step.matrix, first.part.y, config, readings=reading)
        b = select_eps_cis(second.step.matrix, second.part.y, config, readings=reading)
        assert a is not None
        assert b is not None
        assert a.epsilon == b.epsilon
        np.testing.assert_array_equal(a.selected, b.selected)
        np.testing.assert_array_equal(a.reduced, b.reduced)
    for name in ("regenn", "discenn", "drop3-re"):
        np.testing.assert_array_equal(
            select_baseline(name, first.step.matrix, first.part.y),
            select_baseline(name, second.step.matrix, second.part.y),
        )
    # only the distances of the held-out objects themselves change
    assert not np.array_equal(first.rho_v, second.rho_v)


def test_a_constant_feature_contributes_nothing():
    """A quantitative feature with max = min on the objects run adds 0 to every distance.

    It maps to 0 for the objects run and for any other object (a held-out fold), whatever its value.
    """
    X = np.array([[1.0, 5.0, 0.0], [2.0, 5.0, 1.0], [4.0, 5.0, 0.0]])
    quantitative = np.array([True, True, False])
    with_constant = compute_distances(X, quantitative)
    without = compute_distances(X[:, [0, 2]], quantitative[[0, 2]])
    np.testing.assert_array_equal(with_constant.matrix, without.matrix)
    assert with_constant.scaling.constant.tolist() == [False, True, False]
    other = np.array([[3.0, 123.0, 1.0]])
    np.testing.assert_array_equal(
        cross_distances(with_constant, other), cross_distances(without, other[:, [0, 2]])
    )
