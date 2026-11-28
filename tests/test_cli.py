"""The eps-cis command (ADR-024)."""

from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from eps_cis import __version__
from eps_cis.cli.app import app

from .conftest import WORKBOOK

runner = CliRunner()


def test_version():
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert result.output.strip() == f"eps-cis {__version__}"


@pytest.mark.golden
def test_validate_reproduces_every_sheet():
    result = runner.invoke(app, ["validate", "--workbook", str(WORKBOOK)])
    assert result.exit_code == 0, result.output
    assert "20 sheets, all passed" in result.output
    assert "✓ Hypersphere Data" in result.output


def test_validate_reports_a_missing_or_wrong_workbook(tmp_path: Path):
    bad = tmp_path / "other.xlsx"
    bad.write_bytes(b"not a workbook")
    result = runner.invoke(app, ["validate", "--workbook", str(bad)])
    assert result.exit_code == 2
    assert "not a readable workbook" in result.output
