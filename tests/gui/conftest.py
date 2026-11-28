"""Fixtures of the GUI tests: a main window in the project folder, messages captured.

The window's settings live in an ini file of the test's folder, so the user's are never touched;
runs and exports go to the test's folder too.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
from PySide6.QtCore import QSettings
from pytestqt.qtbot import QtBot

from eps_cis.gui.settings import Settings
from eps_cis.gui.window import MainWindow
from tests.conftest import ROOT

TIMEOUT = 300_000
"""The longest a test waits for a background task (milliseconds)."""


@pytest.fixture
def messages() -> list[str]:
    """What the window reported to the user."""
    return []


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    """Settings in an ini file of the test's folder."""
    return Settings(QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat))


@pytest.fixture
def window(
    qtbot: QtBot,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    messages: list[str],
    settings: Settings,
) -> Iterator[MainWindow]:
    """The main window; the datasets are the project's, runs and exports go to ``tmp_path``."""
    monkeypatch.chdir(ROOT)
    created = MainWindow(settings=settings)
    created.show_message = lambda title, text: messages.append(f"{title}: {text}")  # type: ignore[method-assign]
    created.run_page.runs_dir = tmp_path / "runs"
    created.export_page.folder.setText(str(tmp_path / "exports"))
    qtbot.addWidget(created)
    yield created
    created.wait()
    created.run_page.log_bridge.detach()


@pytest.fixture
def loaded(window: MainWindow) -> MainWindow:
    """A window with the default dataset loaded."""
    assert window.dataset_page.load("default")
    return window


Run = Callable[[MainWindow], None]


@pytest.fixture
def run(qtbot: QtBot) -> Run:
    """Run ε-CIS in a window's worker thread and wait for the result."""

    def start(window: MainWindow) -> None:
        with qtbot.waitSignal(window.run_page.finished, timeout=TIMEOUT) as blocker:
            window.run_page.start()
        assert blocker.args == [True]
        assert window.state.result is not None

    return start


@pytest.fixture
def ran(loaded: MainWindow, run: Run) -> MainWindow:
    """A window with the default dataset run."""
    run(loaded)
    return loaded
