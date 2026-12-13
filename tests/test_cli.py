"""The eps-cis command (ADR-024)."""

from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from eps_cis import __version__
from eps_cis.cli.app import app, paint
from eps_cis.config import save_config
from eps_cis.config.presets import project_configs

from .conftest import BUILTIN_COUNT, EXAMPLE, ROOT

runner = CliRunner()


@pytest.fixture(autouse=True)
def _project(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(ROOT)
    monkeypatch.setenv("NO_COLOR", "1")


def call(*args: str) -> tuple[int, str]:
    result = runner.invoke(app, list(args))
    return result.exit_code, result.output


def test_version_and_help():
    assert call("--version") == (0, f"eps-cis {__version__}\n")
    code, output = call("--help")
    assert code == 0
    for command in (
        "run",
        "spheres",
        "readings",
        "sweep",
        "evaluate",
        "validate",
        "article",
        "runs",
        "export",
        "data",
        "config",
        "plugins",
        "gui",
    ):
        assert command in output


def test_run_prints_the_result_of_the_example():
    code, output = call("run")
    assert code == 0, output
    assert "R · selected (removed):            3   {S₁, S₃, S₄}" in output
    assert "D = E₀ \\ R · reduced sample:       3   {S₂, S₅, S₆}" in output
    assert "cases: 18 of 18 occur" in output
    assert "Step 1 · g, r and the priority 1/r" in output


def test_run_flags_a_non_literal_reading_and_saves_and_exports(tmp_path: Path):
    code, output = call(
        "run",
        "penguins-333",
        "-r",
        "1211",
        "--brief",
        "--export",
        "csv,json",
        "-o",
        str(tmp_path / "out"),
    )
    assert code == 0, output
    assert "⚠ not the literal reading — B" in output
    assert "R · selected (removed):          252" in output
    assert (tmp_path / "out" / "run.json").is_file()


def test_run_folders_are_listed_and_exported(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.chdir(tmp_path)
    code, output = call("run", "builtin:penguins-6", "--brief", "--save")
    assert code == 0, output
    assert "saved: runs/" in output
    code, listing = call("runs")
    assert "Penguins (6, 6, 3)" in listing
    folder = next((tmp_path / "runs").iterdir())
    code, output = call("export", str(folder), "--formats", "csv,markdown")
    assert code == 0, output
    assert (folder / "export" / "report.md").is_file()
    assert call("runs", "--runs-dir", str(tmp_path / "none"))[1].startswith("no runs")
    (folder / "selected.dat").write_text("changed", encoding="utf-8")
    assert call("export", str(folder))[0] == 1


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (("run", "-p", "1"), "p must be an integer ≥ 2"),
        (("run", "-r", "9999"), "switch A takes"),
        (("run", "nothing"), "unknown dataset"),
        (("run", "-c", "missing.yaml"), "cannot read"),
        (("run", "--target", "1"), "nominal"),
        (("spheres", "-s", "S9"), "is not one of"),
        (("spheres", "-i", "9"), "outside"),
        (("sweep", "-p", "a-b"), "p values"),
        (("evaluate", "--folds", "1"), "folds"),
    ],
)
def test_usage_errors_exit_with_two(args: tuple[str, ...], message: str):
    code, output = call(*args)
    assert code == 2
    assert message in output


def test_spheres_readings_and_sweep(tmp_path: Path):
    code, output = call("spheres")
    assert code == 0
    assert "spheres of influence" in output
    code, output = call("spheres", "--object", "S1", "-f", str(tmp_path / "s1.png"))
    assert "S₁: r = 5.5316" in output
    assert (tmp_path / "s1.png").is_file()
    code, output = call("spheres", "-i", "2", "-f", str(tmp_path / "it.svg"))
    assert "Iteration 2 · Sᵢ = S₆" in output
    code, output = call("readings")
    assert code == 0
    assert "1211" in output
    code, output = call("sweep", "-k", "2,10", "-f", str(tmp_path / "sweep.pdf"))
    assert code == 0
    assert (tmp_path / "sweep.pdf").is_file()
    assert call("sweep", "-k", "2-4")[0] == 0


def test_evaluate(tmp_path: Path):
    code, output = call("evaluate", "--folds", "3", "--draws", "5", "-o", str(tmp_path))
    assert code == 0, output
    assert "R and D as training samples · cross-validated" in output
    assert (tmp_path / "evaluation_in_sample.csv").is_file()
    assert (tmp_path / "evaluation.png").is_file()
    code, output = call(
        "evaluate", "cats-144", "--folds", "0", "--draws", "3", "--baselines", "none"
    )
    assert code == 0, output


@pytest.mark.golden
@pytest.mark.resources
def test_validate_reproduces_every_sheet():
    code, output = call("validate", "--example", str(EXAMPLE))
    assert code == 0, output
    assert "20 sheets, all passed" in output


def test_validate_reports_a_wrong_file(tmp_path: Path):
    bad = tmp_path / "other.xlsx"
    bad.write_bytes(b"not an Excel file")
    code, output = call("validate", "--example", str(bad))
    assert code == 2
    assert "not a readable Excel file" in output


def test_data_and_plugins():
    code, output = call("data", "list")
    assert code == 0
    assert "penguins-333" in output
    code, output = call("data", "check")
    assert code == 0
    assert f"{BUILTIN_COUNT} of {BUILTIN_COUNT} datasets pass" in output
    code, output = call("data", "info", "cats-144", "--drop-class")
    assert "quantitative" in output
    assert "metric (auto): euclidean" in output
    code, output = call("plugins")
    assert "zhuravlev" in output
    assert "Export formats" in output


def test_config_commands(tmp_path: Path):
    code, output = call("config", "show")
    assert code == 0
    assert output.startswith("# eps-cis experiment configuration")
    code, output = call("config", "init", str(tmp_path))
    assert code == 0
    assert (tmp_path / "default.yaml").is_file()
    assert call("config", "init", str(tmp_path))[0] == 2
    code, output = call("config", "check", str(tmp_path / "penguins-333.yaml"))
    assert code == 0, output
    assert "m = 333" in output
    odd = project_configs()["default.yaml"].model_copy(
        update={
            "dataset": project_configs()["default.yaml"].dataset.model_copy(
                update={"path": "missing.dat"}
            )
        }
    )
    save_config(odd, tmp_path / "odd.toml")
    assert call("config", "check", str(tmp_path / "odd.toml"))[0] == 1


def test_paint_respects_no_color(monkeypatch: pytest.MonkeyPatch):
    assert paint("x", "R") == "x"
    monkeypatch.delenv("NO_COLOR")
    assert paint("x", None) == "x"
    assert "\x1b[" in paint("x", "R")
