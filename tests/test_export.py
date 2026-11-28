"""Exports: tables, text formats, Excel, figures, HTML, datasets, the article (ADR-020, ADR-029)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pytest
from openpyxl import load_workbook

from eps_cis.config import EpsCISConfig, ExperimentConfig, ReadingsConfig
from eps_cis.core.readings import Readings
from eps_cis.data import Dataset
from eps_cis.errors import RegistryError
from eps_cis.export import EXPORTERS, FORMATS, ExportOptions, bundle_of, export_result
from eps_cis.export.evaluation import evaluation_tables
from eps_cis.export.figures import (
    FigureSpec,
    draw_evaluation,
    draw_readings,
    draw_sweep,
    figure,
    iteration_gif,
    panel,
    run_figures,
    save,
    sweep_grid,
)
from eps_cis.export.tables import MATRIX_LIMIT, Table, run_tables
from eps_cis.export.text import (
    BOM,
    csv_value,
    dumps_json,
    latex_escape,
    shown,
    table_csv,
    table_latex,
    table_markdown,
)
from eps_cis.export.theme import SWATCHES, hex_rgb, legend, stage_of, swatch
from eps_cis.services.analysis import compare_readings, k_sweep
from eps_cis.services.article import ArticleSettings, build_article
from eps_cis.services.evaluation import EvaluationSettings, evaluate
from eps_cis.services.experiment import ExperimentResult, run_experiment

from .conftest import ROOT


@pytest.fixture(scope="module")
def run(default_dataset: Dataset) -> ExperimentResult:
    return run_experiment(dataset=default_dataset)


@pytest.fixture(scope="module")
def options(default_dataset: Dataset) -> ExportOptions:
    return ExportOptions(
        readings=compare_readings(default_dataset),
        sweep=k_sweep(default_dataset, ks=range(2, 8)),
        evaluations=[evaluate(default_dataset, settings=EvaluationSettings(folds=3, draws=5))],
    )


def test_every_table_names_its_workbook_sheet(run: ExperimentResult, options: ExportOptions):
    tables = bundle_of(run, options).tables
    keys = [table.key for table in tables]
    assert keys[:3] == ["parameters", "dataset", "normalized"]
    assert {"iteration_1", "iteration_2", "iteration_3", "readings", "sweep"} <= set(keys)
    assert all(table.sheet for table in tables)
    output = next(t for t in tables if t.key == "output")
    assert "R = {S₁, S₃, S₄}" in output.title
    assert output.rows[0][3] == "R · selected (removed)"
    assert output.mark(1, 0) == "D"
    assert output.header_mark(0) is None
    assert "R" in output.used_marks()


def test_large_samples_leave_out_matrices_and_iteration_blocks(penguins333: Dataset):
    keys = [t.key for t in run_tables(run_experiment(dataset=penguins333))]
    assert "distances" in keys
    assert not any(key.startswith("iteration_") for key in keys)


def test_text_values():
    assert csv_value(None) == ""
    assert csv_value(3.0) == "3"
    assert csv_value(0.1) == "0.1"
    assert csv_value(float("nan")) == "NaN"
    assert shown(1.23456789012345) == "1.2345678901"
    assert shown(-0.00000000001) == "0"
    assert shown(float("nan")) == "—"
    assert shown(None) == ""
    assert latex_escape("a_b & 50%") == r"a\_b \& 50\%"
    with pytest.raises(ValueError, match="Out of range float values"):
        dumps_json({"x": float("nan")})


def test_text_formats_of_a_table():
    table = Table(
        "t", "Title | x", ("a", "b"), ((1, 2.5), ("x", None)), note="n", sheet="S", extra={"k": "v"}
    )
    assert table_csv(table).startswith(BOM + "a,b\n1,2.5\n")
    markdown = table_markdown(table)
    assert "*Workbook sheet: S*" in markdown
    assert "### Title | x" in markdown
    assert "**k:** v" in markdown
    latex = table_latex(table, caption="Cap", label="tab:t")
    assert "\\toprule" in latex
    assert "\\caption{Cap}" in latex
    assert "\\label{tab:t}" in latex
    assert "|" not in latex.split("tabular}{")[1].split("}")[0]


def test_every_format_is_written(tmp_path: Path, run: ExperimentResult, options: ExportOptions):
    files = export_result(run, tmp_path, options=options)
    names = {path.relative_to(tmp_path).as_posix() for path in files}
    assert {"run.json", "report.md", "report.html", "workbook.xlsx"} <= names
    assert "csv/characteristics.csv" in names
    assert "latex/queue.tex" in names
    assert "figures/map.svg" in names
    assert "figures/iteration-spheres.gif" in names
    assert "datasets/selected.csv" in names
    assert (tmp_path / "datasets" / "selected.csv").read_bytes().startswith(b"3,6,2,,,,\r\n")
    data = json.loads((tmp_path / "run.json").read_text(encoding="utf-8"))
    assert data["selected"] == [0, 2, 3]
    assert data["warnings"] == []
    book = load_workbook(tmp_path / "workbook.xlsx")
    assert "Parameters" in book.sheetnames
    assert "Colour legend" in book.sheetnames
    assert book["Parameters"].sheet_properties.tabColor.rgb.endswith("404040")
    assert "Training Samples" in book.sheetnames
    page = (tmp_path / "report.html").read_text(encoding="utf-8")
    assert page.startswith("<!doctype html>")
    assert "<svg" in page
    assert "Colour legend" in page
    with pytest.raises(RegistryError):
        export_result(run, tmp_path, ["nothing"])
    assert list(EXPORTERS.names()) == list(FORMATS)


def test_csv_and_json_are_deterministic(tmp_path: Path, run: ExperimentResult):
    first = export_result(run, tmp_path / "a", ["csv", "json", "markdown", "latex"])
    second = export_result(run, tmp_path / "b", ["csv", "json", "markdown", "latex"])
    for a, b in zip(first, second, strict=True):
        assert a.read_bytes() == b.read_bytes(), a.name


def test_a_non_literal_reading_is_flagged(tmp_path: Path, default_dataset: Dataset):
    config = ExperimentConfig(
        eps_cis=EpsCISConfig(readings=ReadingsConfig.from_readings(Readings.from_code("1211")))
    )
    other = run_experiment(config, dataset=default_dataset)
    export_result(other, tmp_path, ["html", "markdown", "json"])
    assert "⚠ reading B" in (tmp_path / "report.html").read_text(encoding="utf-8")
    assert "⚠ reading B" in (tmp_path / "report.md").read_text(encoding="utf-8")
    assert json.loads((tmp_path / "run.json").read_text(encoding="utf-8"))["warnings"]


def test_figures(tmp_path: Path, run: ExperimentResult, options: ExportOptions):
    specs = run_figures(run)
    assert [s.key for s in specs][:5] == ["map", "radii", "sizes", "windows", "strips"]
    for suffix in (".png", ".svg", ".pdf"):
        fig = figure(specs[0], "publication")
        assert save(fig, tmp_path / f"map{suffix}").stat().st_size > 1000
        plt.close(fig)
    assert b"CreationDate" not in (tmp_path / "map.pdf").read_bytes()
    extra = [
        FigureSpec("readings", lambda ax, k: draw_readings(ax, options.readings, k)),
        FigureSpec("sweep", lambda ax, k: draw_sweep(ax, options.sweep, k, share=False)),
        FigureSpec(
            "evaluation",
            lambda ax, k: draw_evaluation(ax, list(options.evaluations), k, part="in-sample"),
        ),
    ]
    for spec in extra:
        plt.close(figure(spec))
    with pytest.raises(ValueError, match="measure"):
        plt.close(
            figure(
                FigureSpec(
                    "bad",
                    lambda ax, k: draw_evaluation(ax, list(options.evaluations), k, measure="x"),
                )
            )
        )
    assert options.sweep is not None
    plt.close(sweep_grid([options.sweep] * 7))
    plt.close(panel([lambda ax, k: draw_readings(ax, options.readings, k)]))
    assert iteration_gif(run, tmp_path / "it.gif") is not None


def test_no_gif_without_iterations(tmp_path: Path):
    data = Dataset(X=[[0.0], [1.0]], y=[1.0, 100.0], feature_types=("quantitative",))
    lonely = run_experiment(dataset=data)
    assert lonely.result.iterations == ()
    assert iteration_gif(lonely, tmp_path / "x.gif") is None


def test_evaluation_tables(options: ExportOptions):
    tables = evaluation_tables(options.evaluations)
    assert [t.key for t in tables] == ["evaluation_in_sample", "evaluation_cross_validated"]
    assert tables[0].rows[0][1] == "R"
    in_sample_only = evaluate(settings=EvaluationSettings(folds=0, draws=2))
    assert [t.key for t in evaluation_tables([in_sample_only])] == ["evaluation_in_sample"]


def test_the_theme():
    assert swatch("R") is SWATCHES["R"]
    assert swatch(None) is None
    assert swatch("nothing") is None
    assert legend(["R", "L", "quantitative", None]) == [
        ("Columns", ["quantitative"]),
        ("Sets", ["R"]),
        ("Steps of the algorithm", ["L"]),
    ]
    assert stage_of("ε-CIS Iterations").colour == "#C55A11"
    assert stage_of("Other") is None
    assert hex_rgb("#0072B2") == (0, 114, 178)


@pytest.mark.slow
def test_the_article_material_is_complete_and_repeatable(tmp_path: Path):
    settings = ArticleSettings(EvaluationSettings(draws=3, folds=3, baselines=()), ("cats-144",))
    first = build_article(tmp_path / "a", root=ROOT, settings=settings)
    second = build_article(tmp_path / "b", root=ROOT, settings=settings)
    numbers = json.loads((tmp_path / "a" / "numbers.json").read_text(encoding="utf-8"))["numbers"]
    assert numbers["worked.R"] == "{S₁, S₃, S₄}"
    assert numbers["worked.epsilon"] == 925.0
    assert numbers["worked.readings.distinct_R"] == 7
    assert numbers["datasets.cats-144.m"] == 144
    readme = (tmp_path / "a" / "README.md").read_text(encoding="utf-8")
    assert "T01-worked-step1" in readme
    assert "F01-worked-map" in readme
    assert len(first.artefacts) == len(second.artefacts)
    for path in sorted((tmp_path / "a").rglob("*")):
        if path.suffix in (".csv", ".json", ".md", ".tex"):
            twin = tmp_path / "b" / path.relative_to(tmp_path / "a")
            assert path.read_bytes() == twin.read_bytes(), path.name
    assert (tmp_path / "a" / "figures" / "one-column" / "F01-worked-map.pdf").is_file()
    assert MATRIX_LIMIT == 60
