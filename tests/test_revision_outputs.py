"""The revision's analyses, statistics, tables, figures, numbers and report (ADR-035)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from eps_cis.config import ExperimentConfig
from eps_cis.data import Dataset
from eps_cis.data.catalog import project_catalog
from eps_cis.services.experiment import step0
from eps_cis.services.revision import analyses, stats
from eps_cis.services.revision.driver import RevisionSettings
from eps_cis.services.revision.grid import STAGES, load_dataset, run_cell
from eps_cis.services.revision.material import Material, gather, six_object_orders, with_ratios
from eps_cis.services.revision.outputs import table_latex, table_markdown, write_outputs
from eps_cis.services.revision.provenance import collect
from eps_cis.services.revision.report import (
    SUBMITTED_TABLE3,
    Values,
    legacy_check,
    run_times,
)
from eps_cis.services.revision.runner import cache_folder, code_fingerprint, save_cell
from eps_cis.services.revision.summaries import RTable, fmt, name_of, reach, seed_range

from .conftest import ROOT


def _dataset(dataset_id: str) -> Dataset:
    catalog = project_catalog(ROOT)
    assert catalog is not None
    entry = catalog.find(dataset_id)
    assert entry is not None
    return load_dataset(entry, STAGES["main"])


# ---------------------------------------------------------------------- statistics


def test_the_critical_difference_and_holm():
    assert stats.nemenyi_cd(9, 16) == pytest.approx(3.0032, abs=1e-4)
    adjusted = stats.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adjusted == pytest.approx({"a": 0.03, "b": 0.06, "c": 0.06})
    assert stats.holm({"a": 0.5, "b": 0.9}) == {"a": 1.0, "b": 1.0}


def test_wilcoxon_friedman_and_the_seed_summary():
    assert stats.wilcoxon([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]) == (0.0, 1.0)
    statistic, p_value = stats.wilcoxon(list(range(1, 11)), [0.0] * 10)
    assert p_value < 0.01
    assert statistic >= 0
    table = {"a": [1.0, 1.0, 1.0, 1.0], "b": [2.0, 2.0, 2.0, 2.0], "c": [3.0, 3.0, 3.0, 3.0]}
    found = stats.friedman(table)
    assert found.ranks == {"a": 1.0, "b": 2.0, "c": 3.0}
    assert found.datasets == 4
    assert found.p_value < 0.05
    summary = stats.seed_summary([1.0, 2.0, 3.0, 4.0])
    assert summary.n == 4
    assert summary.mean == 2.5
    assert summary.median == 2.5
    assert summary.t_low < 2.5 < summary.t_high
    assert math.isnan(stats.seed_summary([]).mean)


# ---------------------------------------------------------------------- analyses


def test_the_visiting_order_of_the_six_objects():
    orders = six_object_orders()
    # Table 2 of the article: positions S₂ 1, S₆ 2, S₃ 3, S₁ 4, S₄ 5 (equal radii by index)
    assert orders["T1"] == ["S₂", "S₆", "S₃", "S₁", "S₄"]
    assert orders["T2"] == ["S₆", "S₂", "S₃", "S₄", "S₁"]
    assert orders["T1 candidates"] == ["S₂", "S₆", "S₁"]


def test_the_whole_dataset_analyses():
    data = _dataset("penguins-333")
    rho = step0(ExperimentConfig(), data).matrix
    run = analyses.whole_run(rho, data, "penguins-333", "1111", 10)
    counts = run.counts()
    assert counts["R"] == 95  # Table 1 of the article
    assert counts["R"] == counts["A"] + counts["C"]
    assert counts["D"] == counts["B"] + counts["I0"]
    small = analyses.small_spread(rho, data, "penguins-333")
    assert small["q_below_3"]
    assert small["R"] <= 2
    assert small["C"] <= 1
    rows = analyses.decile_rows(rho, data, "penguins-333", run)
    assert sum(r["objects"] for r in rows) == data.m
    assert sum(r["removed"] for r in rows) == counts["R"]
    distances = analyses.removed_distances(rho, run)
    assert 0 < distances["median"] <= distances["max"]
    for rule in ("index", "average"):
        found = analyses.in_sample(rho, data.y, run, rule)
        assert found["ratio"] > 0
    ties = analyses.nearest_ties(rho)
    assert 0 <= ties["zero_share"] <= 1
    assert ties["mean_tied"] >= 1


def test_an_undefined_run_gives_empty_analyses():
    data = Dataset(np.array([[1.0], [2.0], [3.0]]), np.array([-1.0, 0.0, 1.0]), ("quantitative",))
    rho = step0(ExperimentConfig(), data).matrix
    run = analyses.whole_run(rho, data, "x", "1111", 10)
    assert run.result is None
    assert run.counts()["R"] is None
    assert analyses.decile_rows(rho, data, "x", run) == []
    assert math.isnan(analyses.removed_distances(rho, run)["median"])
    assert math.isnan(analyses.in_sample(rho, data.y, run, "average")["ratio"])
    assert math.isnan(analyses.spread_ratio(data.y))


def test_decile_errors_average_over_seeds():
    y = np.arange(20, dtype=np.float64)
    predictions = {0: {"T": y + 1.0}, 1: {"T": y + 3.0}}
    rows = analyses.decile_errors(y, predictions, ("T", "D"), "x")
    found = [r for r in rows if r["method"] == "T"]
    assert len(found) == analyses.DECILES
    assert all(r["mae"] == 2.0 and r["seeds"] == 2 for r in found)
    assert all(math.isnan(r["mae"]) for r in rows if r["method"] == "D")


@pytest.mark.parametrize(
    "dataset_id", ["cats-144", pytest.param("scat-91", marks=pytest.mark.fetched)]
)
def test_gower_gives_the_same_selection_fast(dataset_id: str):
    found = analyses.gower_check(_dataset(dataset_id), dataset_id)
    assert found["same_R"]
    assert found["same_D"]


@pytest.mark.slow
@pytest.mark.fetched
def test_gower_gives_the_same_selection():
    """m14: ρ/(|I| + |J|) gives the same R and D as ρ on all 16 datasets (1111, p = 10)."""
    catalog = project_catalog(ROOT)
    assert catalog is not None
    entries = catalog.folder_entries()
    assert len(entries) == 16
    for entry in entries:
        found = analyses.gower_check(load_dataset(entry, STAGES["main"]), entry.id)
        assert found["same_R"], entry.id
        assert found["same_D"], entry.id


# ---------------------------------------------------------------------- summaries


def test_formats_and_names():
    assert fmt("ratio", 1.0124) == "1.012"
    assert fmt("share", 0.705) == "0.70" or fmt("share", 0.705) == "0.71"
    assert fmt("p", 0.0001) == "< 0.001"
    assert fmt("p", 0.04) == "0.040"
    assert fmt("ratio", float("nan")) == "—"
    assert fmt("ratio", None) == "—"
    assert fmt("int", 3.0) == "3"
    assert fmt("pct", -30.27) == "-30.3"
    with pytest.raises(ValueError, match="other"):
        fmt("other", 1.0)
    assert name_of("D (1111)") == "D_1111"
    assert seed_range([0, 1, 2, 3]) == "seeds 0–3"
    assert seed_range([0]) == "seed 0"
    assert seed_range([0, 2]) == "seeds 0, 2"
    assert seed_range([]) == "no seeds"


def test_ratios_to_t():
    rows = [
        {"dataset": "a", "seed": 0, "k": 1, "tie_rule": "average", "method": "T", "mae": 2.0},
        {"dataset": "a", "seed": 0, "k": 1, "tie_rule": "average", "method": "D", "mae": 3.0},
        {"dataset": "b", "seed": 0, "k": 1, "tie_rule": "average", "method": "D", "mae": 3.0},
    ]
    found = with_ratios(rows, rows)
    assert [r["mae_ratio"] for r in found[:2]] == [1.0, 1.5]
    assert math.isnan(found[2]["mae_ratio"])


def test_reach_at_an_equal_share():
    curves = {"1111": [(5, 0.9, dict.fromkeys((1, 3, 5, 9), 1.0)),
                       (10, 0.5, dict.fromkeys((1, 3, 5, 9), 1.2))]}  # fmt: skip
    points = {
        "DiscENN": (0.7, dict.fromkeys((1, 3, 5, 9), 1.05)),
        "DROP2-RE": (0.95, dict.fromkeys((1, 3, 5, 9), 1.5)),
        "DROP3-RE": (0.95, dict.fromkeys((1, 3, 5, 9), 0.9)),
    }
    numbers: dict[str, object] = {}
    found = reach(curves, points, numbers)
    assert numbers["reach.DiscENN.k1.best_eps_cis_ratio_at_share"] == pytest.approx(1.1)
    assert numbers["reach.DiscENN.k1.dominating"] == []
    assert numbers["reach.DROP2-RE.k1.dominating"] == ["1111 p=5", "1111 p=10"]
    outside = numbers["reach.DROP3-RE.k1.best_eps_cis_ratio_at_share"]
    assert isinstance(outside, float)
    assert math.isnan(outside)
    assert "DiscENN" in found["text"]


def test_tables_are_written_with_the_caption_above():
    table = RTable("t", "Table X. A caption.", ["A", "|R|"], ["text", "ratio"],
                   [["x|y", 1.23456]], note="A note.")  # fmt: skip
    markdown = table_markdown(table)
    assert markdown.index("Table X") < markdown.index("| A |")
    assert "x\\|y" in markdown
    assert "1.235" in markdown
    latex = table_latex(table)
    assert latex.index("\\caption") < latex.index("\\begin{tabular}")
    assert "table*" in latex


# ---------------------------------------------------------------------- the report


def test_the_legacy_check_and_the_values():
    numbers: dict[str, object] = {}
    for method, (ratio, below, lowest, share) in SUBMITTED_TABLE3.items():
        key = f"legacy.seed0.{name_of(method)}"
        numbers[f"{key}.median_ratio"] = ratio
        numbers[f"{key}.below_1"] = below
        numbers[f"{key}.lowest"] = lowest
        numbers[f"{key}.median_share_kept"] = share
    same, rows = legacy_check(Values(numbers))
    assert same
    assert all(row[-1] == "yes" for row in rows)
    numbers["legacy.seed0.D_1111.median_ratio"] = 1.5
    assert not legacy_check(Values(numbers))[0]
    values = Values({"a": 0.123456, "b": [], "c": "S₁ → S₂", "d": 0.7})
    assert values.r("a") == "0.123 (`a`)"
    assert values.v("b") == "none"
    assert values.v("c") == "S₁ → S₂"
    assert values.pct("d") == "70 % (`d`)"
    assert values.pct("missing").startswith("—")


def test_run_times_are_read_from_the_log(tmp_path: Path):
    log = tmp_path / "logs" / "revision.log"
    log.parent.mkdir()
    log.write_text(
        "2026-01-01T00:00:00 start: eps-cis revision · parts grid\n"
        "2026-01-01T00:00:01 grid: 3 cells to run, 0 saved · stages main · 2 datasets · "
        "seeds 0–1 · 2 workers · code aaaaaaaaaaaa\n"
        "2026-01-01T00:30:00 [1/3] main · cats-144 · seed 0: 1.0 s, peak 9 MB · elapsed 30.0 min\n"
        "2026-01-01T00:40:00 start: eps-cis revision · parts grid\n"
        "2026-01-01T00:40:01 grid: 2 cells to run, 1 saved · stages main · 2 datasets · "
        "seeds 0–1 · 1 workers · code aaaaaaaaaaaa\n"
        "2026-01-01T00:50:00 [1/2] main · cats-144 · seed 1: 1.0 s, peak 9 MB · elapsed 10.0 min\n"
        "2026-01-01T01:00:00 [2/2] main · scat-91 · seed 0: 1.0 s, peak 9 MB · elapsed 20.0 min\n"
        "2026-01-01T01:00:01 grid: done in 20.5 min\n"
        "2026-01-01T02:00:00 timing: cats-144 in 12 s\n"
        "not a log line\n",
        encoding="utf-8",
    )
    found = run_times(tmp_path)
    assert found["grid_runs"] == [
        {
            "code": "aaaaaaaaaaaa",
            "workers": 2,
            "cells": 3,
            "finished": 1,
            "minutes": 30.0,
            "complete": False,
        },
        {
            "code": "aaaaaaaaaaaa",
            "workers": 1,
            "cells": 2,
            "finished": 2,
            "minutes": 20.5,
            "complete": True,
        },
    ]
    assert found["timing_seconds"] == {"cats-144": 12}
    assert found["starts"] == [
        "2026-01-01T00:00:00 eps-cis revision · parts grid",
        "2026-01-01T00:40:00 eps-cis revision · parts grid",
    ]
    assert run_times(tmp_path / "none")["grid_runs"] == []


# ---------------------------------------------------------------------- end to end


@pytest.fixture(scope="module")
def revision_folder(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Cells of two small datasets (seed 0; main stage, decrement stage) saved under a folder."""
    out = tmp_path_factory.mktemp("revision")
    fingerprint = code_fingerprint()
    for dataset_id in ("cats-144", "scat-91"):
        data = _dataset(dataset_id)
        for name in ("main", "decrement"):
            stage = STAGES[name]
            cell = run_cell(data, dataset_id, stage, 0)
            folder = cache_folder(out, stage, fingerprint)
            save_cell(cell, folder, {"peak_memory_mb": 1.0, "worker_seconds": 1.0})
    return out


@pytest.fixture(scope="module")
def written(revision_folder: Path) -> Path:
    settings = RevisionSettings(
        output=revision_folder, datasets=("cats-144", "scat-91"), seeds=(0,), root=ROOT,
        command="eps-cis revision --parts outputs",
    )  # fmt: skip
    code = code_fingerprint()[:12]
    log = revision_folder / "logs" / "revision.log"
    log.parent.mkdir(exist_ok=True)
    log.write_text(
        "2026-01-01T00:00:01 grid: 2 cells to run, 0 saved · stages main · 2 datasets · "
        "seeds 0–0 · 1 workers · code 000000000000\n"
        "2026-01-01T00:09:00 grid: done in 9.0 min\n"
        "2026-01-01T00:10:01 grid: 4 cells to run, 0 saved · stages main, decrement · "
        f"2 datasets · seeds 0–0 · 2 workers · code {code}\n"
        "2026-01-01T00:12:00 [1/4] main · cats-144 · seed 0: 1.0 s, peak 9 MB · elapsed 2.0 min\n"
        "2026-01-01T00:13:00 start: eps-cis revision --parts grid · parts grid\n"
        "2026-01-01T00:13:01 grid: 3 cells to run, 1 saved · stages main, decrement · "
        f"2 datasets · seeds 0–0 · 1 workers · code {code}\n"
        "2026-01-01T00:14:00 grid: done in 1.0 min\n",
        encoding="utf-8",
    )
    lines: list[str] = []
    write_outputs(settings, lines.append)
    assert any(line.startswith("outputs:") and "files" in line for line in lines)
    return revision_folder


@pytest.mark.fetched
def test_gather_reads_the_cells(revision_folder: Path):
    material = gather(revision_folder, root=ROOT, datasets=("cats-144", "scat-91"), seeds=(0,))
    assert isinstance(material, Material)
    assert material.seeds["main"] == [0]
    assert material.seeds["no-class"] == []
    assert material.cells == {"main": 2, "no-class": 0, "decrement": 2}
    assert [info.short for info in material.datasets] == ["Cats", "Scat"]
    assert material.cost["main"]["cells"] == 2
    decrement = [r for r in material.rows if r["stage"] == "decrement"]
    assert decrement
    assert all(not math.isnan(r["mae_ratio"]) for r in decrement)


@pytest.mark.fetched
def test_the_numbers_match_the_cells(written: Path):
    document = json.loads((written / "numbers.json").read_text(encoding="utf-8"))
    assert "git_commit" in document["generated_by"]
    numbers = document["numbers"]
    material = gather(written, root=ROOT, datasets=("cats-144", "scat-91"), seeds=(0,))
    ratios = [
        r["mae_ratio"]
        for r in material.rows
        if r["stage"] == "main" and r["method"] == "D" and r["variant"] == "1111"
        and r["p"] == 10 and r["k"] == 1 and r["tie_rule"] == "average"
    ]  # fmt: skip
    assert len(ratios) == 2
    assert numbers["summary.k1.D_1111.median_ratio"] == pytest.approx(float(np.median(ratios)))
    assert numbers["datasets.Cats.whole.1111.R"] == 37  # Table 1 of the article
    assert numbers["gower.identical_datasets"] == 2
    assert numbers["six_objects.pi.T1"] == "S₂ → S₆ → S₃ → S₁ → S₄"
    assert numbers["fallbacks.total_folds"] == 0
    # the legacy check compares the submitted article's seven baselines only (ADR-039)
    assert "legacy.seed0.DiscENN.lowest" in numbers
    assert not any(key.startswith("legacy.seed0.CRDISA") for key in numbers)
    assert "summary.k1.CRDISA.lowest" in numbers


@pytest.mark.fetched
def test_the_tables_figures_and_report_are_written(written: Path):
    for key in ("r1", "r2", "r3", "r4", "r6", "r7", "r8", "r9", "r10", "s7_legacy"):
        csv = (written / "tables" / f"{key}.csv").read_text(encoding="utf-8")
        assert csv.startswith("﻿# generated by: eps-cis revision --parts outputs")
        markdown = (written / "tables" / f"{key}.md").read_text(encoding="utf-8")
        assert markdown.startswith("<!--")
        assert "**Table" in markdown
        assert (written / "tables" / f"{key}.tex").read_text(encoding="utf-8").startswith("% ")
    for key in ("tradeoff", "ratios", "deciles", "deciles_mae"):
        for kind in ("png", "pdf"):
            assert (written / "figures" / f"{key}.{kind}").stat().st_size > 1000
    from PIL import Image

    with Image.open(written / "figures" / "tradeoff.png") as image:
        assert round(image.info["dpi"][0]) == 600
    assert b"TimesNewRoman" in (written / "figures" / "ratios.pdf").read_bytes()
    assert (written / "data" / "grid.csv").is_file()
    report = (written / "REVISION_REPORT.md").read_text(encoding="utf-8")
    for heading in ("## 4. Key results", "## 5. Evidence per item", "## 8. Manuscript update guide",
                    "## 9. Results for the reply letter"):  # fmt: skip
        assert heading in report
    assert "`summary.k1.D_1111.median_ratio`" in report
    assert (
        "* Wall-clock time of the grid on this code (from the log): 3.0 min in 2 runs "
        "(2.0 min, 2 workers, stopped after 1 of 4 cells; 1.0 min, 1 worker, 3 cells)."
    ) in report
    provenance = json.loads((written / "provenance.json").read_text(encoding="utf-8"))
    assert provenance["settings"]["seeds"]["main"] == [0]


def test_provenance_is_collected():
    found = collect("eps-cis revision", ROOT)
    assert found.as_dict()["command"] == "eps-cis revision"
