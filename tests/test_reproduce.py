"""scripts/reproduce.py: fetch the datasets, then run eps-cis revision."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

from .conftest import ROOT

SPEC = importlib.util.spec_from_file_location("reproduce", ROOT / "scripts" / "reproduce.py")
assert SPEC is not None
assert SPEC.loader is not None
reproduce = importlib.util.module_from_spec(SPEC)
sys.modules["reproduce"] = reproduce
SPEC.loader.exec_module(reproduce)


def test_the_commands_fetch_then_run_the_revision():
    fetch, revision = reproduce.commands(["--workers", "2"])
    assert Path(fetch[-1]).name == "fetch_datasets.py"
    assert revision[1:] == ["-m", "eps_cis", "revision", "--workers", "2"]


def test_main_stops_at_the_first_failure(monkeypatch: pytest.MonkeyPatch):
    calls: list[list[str]] = []

    def call(command: list[str], cwd: Path) -> int:
        calls.append(command)
        return 3

    monkeypatch.setattr(reproduce.subprocess, "call", call)
    assert reproduce.main([]) == 3
    assert len(calls) == 1
    monkeypatch.setattr(reproduce.subprocess, "call", lambda command, cwd: 0)
    assert reproduce.main(["--parts", "outputs"]) == 0
