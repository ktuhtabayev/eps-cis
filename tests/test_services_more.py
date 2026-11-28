"""Services: run folders, dataset summaries, the evaluation (ADR-018, ADR-028)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from eps_cis.config import dumps, load_config
from eps_cis.config.presets import project_configs
from eps_cis.data import Dataset
from eps_cis.errors import ConfigError
from eps_cis.services.datasets import folder_summaries, summarize
from eps_cis.services.evaluation import (
    EvaluationSettings,
    evaluate,
    evaluate_many,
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

from .conftest import CONFIGS, ROOT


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
    assert len(rows) == 17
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


def test_empty_sets_predict_nothing():
    rho = np.array([[0.0, 1.0, 2.0], [1.0, 0.0, 1.0], [2.0, 1.0, 0.0]])
    data = Dataset(X=[[0.0], [1.0], [2.0]], y=[1.0, 50.0, 100.0], feature_types=("quantitative",))
    evaluation = evaluate(data, settings=EvaluationSettings(folds=0, draws=3))
    assert rho.shape == (3, 3)
    assert evaluation.in_sample.sizes["R"] == 0.0
    assert math.isnan(evaluation.in_sample.samples["R"].mae)
    assert any("R is empty" in note for note in evaluation.notes)
