"""The revision's grid, cache, runner, provenance and timing (ADR-035)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from eps_cis.config import ExperimentConfig
from eps_cis.core.algorithm import Decrement
from eps_cis.core.regression import LEGACY_TIE_RULE
from eps_cis.data import Dataset
from eps_cis.data.catalog import project_catalog
from eps_cis.services.evaluation import EvaluationSettings, evaluate
from eps_cis.services.revision import provenance
from eps_cis.services.revision.driver import RevisionSettings, run_revision
from eps_cis.services.revision.grid import (
    BASELINE_LABELS,
    STAGES,
    Stage,
    key_of,
    load_dataset,
    run_cell,
    stage_key,
    stage_names,
    with_draws,
)
from eps_cis.services.revision.runner import (
    Task,
    cache_folder,
    code_fingerprint,
    computing_form,
    load_cell,
    load_stage,
    plan,
    run_grid,
    save_cell,
)
from eps_cis.services.revision.timing import measure, slope

from .conftest import ROOT


@pytest.fixture(scope="module")
def cats() -> Dataset:
    catalog = project_catalog(ROOT)
    assert catalog is not None
    entry = catalog.find("cats-144")
    assert entry is not None
    return load_dataset(entry, STAGES["main"])


@pytest.fixture(scope="module")
def cats_cell(cats: Dataset):
    return run_cell(cats, "cats-144", STAGES["main"], 0)


def test_the_grid_reproduces_the_legacy_evaluation(cats: Dataset, cats_cell):
    """Seed 0, the index rule, 1111 at p = 10, 1-NN: the numbers of release 0.1.0."""
    legacy = evaluate(
        cats,
        settings=EvaluationSettings(
            baselines=tuple(BASELINE_LABELS), tie_rule=LEGACY_TIE_RULE, seed=0
        ),
    )
    cross = legacy.cross
    assert cross is not None
    rows = {(r["method"], r["variant"], r["p"], r["k"], r["tie_rule"]): r for r in cats_cell.rows}
    for name, measured in cross.samples.items():
        if name in ("R", "D"):
            key = (name, "1111", 10, 1, "index")
        elif name == "E₀":
            key = ("T", "", "", 1, "index")
        else:
            key = (BASELINE_LABELS[name], "", "", 1, "index")
        row = rows[key]
        assert (row["mae"], row["rmse"], row["r2"]) == (measured.mae, measured.rmse, measured.r2)
        assert row["train_size"] == cross.sizes[name]
    for name in ("R", "D"):
        draws = cross.random[name]
        (row,) = [
            r
            for r in cats_cell.random
            if r["set"] == name and r["variant"] == "1111" and r["tie_rule"] == "index"
        ]
        assert row["as_good_mae"] == draws.at_least_as_good("MAE")
        assert row["as_good_r2"] == draws.at_least_as_good("R²")
        assert row["random_mae_mean"] == draws.mean("MAE")


def test_a_cell_has_every_row(cats_cell):
    # 4 variants × 4 p × (R, D) + 7 baselines + T = 40 samples; 4 k + the index rule
    assert len(cats_cell.rows) == 40 * 5
    assert len(cats_cell.random) == 2 * 2 * 2  # 1111 and 2111 × R, D × two rules
    assert {r["tie_rule"] for r in cats_cell.rows} == {"average", "index"}
    whole = [r for r in cats_cell.rows if r["method"] == "T"]
    assert all(r["share_kept"] == 1.0 for r in whole)
    assert all(r["fallbacks"] == 0 for r in cats_cell.rows)
    assert key_of("D", "1111", 10, 1, "average") in cats_cell.predictions
    assert len(cats_cell.folds) == 10
    assert np.array_equal(np.sort(np.concatenate(cats_cell.folds)), np.arange(144))
    shares = {r["share_kept"] for r in cats_cell.rows if r["method"] == "D"}
    assert all(0 < share < 1 for share in shares)


def test_the_cache_round_trip(cats_cell, tmp_path: Path):
    folder = tmp_path / "cache"
    path = save_cell(cats_cell, folder, {"peak_memory_mb": 1.0})
    assert path.is_file()
    again = load_cell(folder, "cats-144", 0)
    assert again is not None
    assert again.rows == json.loads(json.dumps(cats_cell.rows))
    assert again.extra == {"peak_memory_mb": 1.0}
    for key, values in cats_cell.predictions.items():
        np.testing.assert_array_equal(again.predictions[key], values)
    for key, values in cats_cell.baseline_subsets.items():
        np.testing.assert_array_equal(again.baseline_subsets[key], values)
    assert load_cell(folder, "cats-144", 1) is None
    light = load_cell(folder, "cats-144", 0, arrays=False)
    assert light is not None
    assert light.predictions == {}


def test_the_stages(cats: Dataset):
    assert stage_names("all") == ("main", "no-class", "decrement")
    assert stage_names("decrement,main") == ("main", "decrement")
    with pytest.raises(ValueError, match="unknown stage"):
        stage_names("other")
    no_class = STAGES["no-class"].config(ExperimentConfig())
    assert no_class.distance.metric.name == "zhuravlev"
    decrement = STAGES["decrement"].config(ExperimentConfig())
    assert decrement.eps_cis.decrement is Decrement.TARGET_NEIGHBOURS
    assert STAGES["main"].config(ExperimentConfig()) == ExperimentConfig()
    keys = {stage_key(stage) for stage in STAGES.values()}
    assert len(keys) == 3
    assert stage_key(with_draws(STAGES["main"], 5)) != stage_key(STAGES["main"])


def test_the_ablation_stages_run(cats: Dataset):
    catalog = project_catalog(ROOT)
    assert catalog is not None
    entry = catalog.find("cats-144")
    assert entry is not None
    without = load_dataset(entry, STAGES["no-class"])
    assert without.n == cats.n - 1
    cell = run_cell(without, "cats-144", STAGES["no-class"], 1)
    assert {r["method"] for r in cell.rows} == {"R", "D", "T", *BASELINE_LABELS.values()}
    assert cell.random == []
    decrement = run_cell(cats, "cats-144", STAGES["decrement"], 1)
    assert {r["method"] for r in decrement.rows} == {"R", "D"}
    assert {r["k"] for r in decrement.rows} == {1}


def test_a_small_stage_with_fallbacks():
    """Every training part has ε ≤ 0 under A = 1 and p = 2: each fold falls back to T."""
    y = np.r_[np.full(19, -10.0), 5.0]
    data = Dataset(X=np.arange(20.0)[:, None], y=y, feature_types=("quantitative",))
    stage = Stage(
        "tiny", "a test", ("1111", "2111"), (2,), (1,), legacy_rule=False, baselines=(),
        whole=True, random=(("1111", 2), ("2111", 2)), draws=3,
    )  # fmt: skip
    cell = run_cell(data, "tiny", stage, 0)
    undefined = [r for r in cell.rows if r["variant"] == "1111"]
    assert all(r["fallbacks"] == 10 for r in undefined)
    whole = next(r for r in cell.rows if r["method"] == "T")
    assert all(r["mae"] == whole["mae"] for r in undefined)
    assert sum("1111" in event and "undefined" in event for event in cell.events) == 10
    # A = 2 is undefined only where T holds one target value: the fold that holds out y = 5
    assert sum("2111" in event and "undefined" in event for event in cell.events) == 1
    draws = [r for r in cell.random if r["variant"] == "1111"]
    assert all(r["fallbacks"] == 10 * 3 for r in draws)


@pytest.mark.fetched
def test_plan_resume_and_run(tmp_path: Path):
    catalog = project_catalog(ROOT)
    assert catalog is not None
    entries = [catalog.find("scat-91")]
    code = code_fingerprint()
    todo, done = plan(entries, ("decrement",), (0, 1), tmp_path, code)  # type: ignore[arg-type]
    assert (len(todo), done) == (2, 0)
    assert todo[0] == Task("decrement", "scat-91", 0, 91)
    seen: list[str] = []
    finished = run_grid(
        todo[:1], tmp_path, root=ROOT, workers=1, fingerprint=code, progress=seen.append
    )
    assert len(finished) == 1
    assert "[1/1] decrement · scat-91 · seed 0" in seen[0]
    todo, done = plan(entries, ("decrement",), (0, 1), tmp_path, code)  # type: ignore[arg-type]
    assert (len(todo), done) == (1, 1)
    cells = load_stage(tmp_path, "decrement", ["scat-91"], [0, 1], fingerprint=code)
    assert [cell.seed for cell in cells] == [0]
    assert cells[0].extra["worker_seconds"] > 0
    assert cache_folder(tmp_path, STAGES["decrement"], code).is_dir()


@pytest.mark.fetched
def test_the_driver_runs_the_grid(tmp_path: Path):
    settings = RevisionSettings(
        output=tmp_path, stages="decrement", datasets=("scat-91",), seeds=(2,), workers=1,
        parts="grid", root=ROOT,
    )  # fmt: skip
    lines: list[str] = []
    run_revision(settings, lines.append)
    assert any("grid: 1 cells to run" in line for line in lines)
    assert (tmp_path / "logs" / "revision.log").is_file()
    with pytest.raises(ValueError, match="unknown part"):
        RevisionSettings(parts="other").part_names()


def test_the_cache_key_ignores_wording():
    source = (
        "def g(x):\n"
        '    """Doc."""\n'
        "    # a comment\n"
        "    if x < 0:\n"
        "        raise ValueError(f'bad {x}: the definition')\n"
        "    log.warning('w %s', x)\n"
        "    return x + 1\n"
    )
    reworded = (
        source.replace("Doc.", "Other.")
        .replace("the definition", "another text")
        .replace("'w %s'", "'z %s'")
        .replace("# a comment", "# another")
    )
    assert computing_form(source) == computing_form(reworded)
    assert computing_form(source) != computing_form(source.replace("x + 1", "x + 2"))
    assert len(code_fingerprint()) == 64


def test_provenance(tmp_path: Path):
    found = provenance.collect("eps-cis revision --test", ROOT)
    assert found.command == "eps-cis revision --test"
    assert len(found.fingerprint) == 64
    assert found.versions["numpy"] == np.__version__
    data = found.with_settings(seeds=[0, 1]).as_dict()
    assert data["settings"] == {"seeds": [0, 1]}
    assert provenance.csv_header(found).startswith("# generated by: eps-cis revision --test\n")
    assert "-->" in provenance.markdown_header(found)
    assert provenance.latex_header(found).startswith("% generated by")
    assert provenance.figure_metadata(found, "t", "pdf")["Title"] == "t"
    assert "Software" in provenance.figure_metadata(found, "t", "png")
    assert provenance.git_state(tmp_path) == ("unknown", False)
    assert provenance.source_fingerprint() == provenance.source_fingerprint()


def test_timing_helpers():
    found = measure(lambda: sum(range(1000)), repeats=3)
    assert found["wall_s"] is not None
    assert found["wall_s"] >= 0
    assert found["peak_mb"] is not None
    assert measure(lambda: None, repeats=1, memory=False)["peak_mb"] is None
    assert slope([10, 100, 1000], [1, 100, 10000]) == pytest.approx(2.0)
