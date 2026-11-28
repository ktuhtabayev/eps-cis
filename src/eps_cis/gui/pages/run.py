r"""Run page: ε-CIS on the dataset with the configuration, in a worker thread.

The result in brief: R — selected (removed) — and D = E₀ \ R — the reduced sample — with ε, the
iterations and the cases that occurred; a reading other than the literal one is flagged ⚠. A run
can be saved as a run folder (``eps-cis runs``) that repeats and checks itself when it is opened
again.
"""

from __future__ import annotations

import html
from collections.abc import Callable, Iterable
from pathlib import Path

from PySide6.QtCore import Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QWidget,
)

from eps_cis.errors import EpsCISError
from eps_cis.export.tables import MATRIX_LIMIT
from eps_cis.gui.state import AppState
from eps_cis.gui.widgets import LogBridge, Page, WarningBox, chip, section_title
from eps_cis.gui.workers import TaskRunner
from eps_cis.notation import fixed, object_set
from eps_cis.services.experiment import ExperimentResult, run_experiment
from eps_cis.services.runs import save_run

LOG_LINES = 2000
"""The lines the log keeps."""


def members(indices: Iterable[int], m: int) -> str:
    """``{S₁, S₃}`` for samples up to 60 objects, else nothing (the count says it)."""
    return object_set(indices) if m <= MATRIX_LIMIT else ""


def brief_lines(result: ExperimentResult) -> list[tuple[str, str]]:
    """The result in brief: (what, value) lines for the page and the self-test."""
    run = result.result
    m = result.dataset.m
    c = run.characteristics
    occurring = sum(1 for case in result.cases if case.occurs)
    selected = " · ".join(filter(None, (members(run.selected, m), f"|R| = {run.selected.size}")))
    reduced = " · ".join(filter(None, (members(run.reduced, m), f"|D| = {run.reduced.size}")))
    return [
        ("R · selected (removed)", selected),
        ("D = E₀ \\ R · reduced sample", reduced),
        ("ε", f"{fixed(c.epsilon, 4)}  (k = {c.k}, {c.formula.value} formula)"),
        ("Iterations", str(len(run.iterations))),
        ("Cases", f"{occurring} of {len(result.cases)} occur"),
        ("Reading", f"{result.config.readings.code} · {result.preset}"),
        ("Metric", result.metric),
    ]


class RunPage(Page):
    """Run ε-CIS and see R and D at once."""

    title = "Run"
    explanation = (
        "Runs Steps 0–7 on the dataset of the Dataset page with the settings of the Configure "
        "page. R is the set of the selected (removed) objects, D = E₀ \\ R the reduced sample. "
        "Every table of the run is on the Results page; a saved run folder repeats and checks "
        "itself when it is opened again (File → Open a run folder)."
    )
    finished = Signal(bool)
    """A run ended (``True`` if it succeeded)."""

    def __init__(
        self, state: AppState, report: Callable[[str, str], None], parent: QWidget | None = None
    ) -> None:
        """The buttons, the brief result and the log."""
        super().__init__(parent)
        self.state = state
        self.report = report
        self.tasks = TaskRunner(self)
        self.runs_dir = Path(state.config.output.runs_dir)
        """Where *Save the run folder* writes (``runs/`` of the working folder)."""
        self.saved: Path | None = None

        row = QHBoxLayout()
        self.run_button = QPushButton("Run ε-CIS")
        self.run_button.setObjectName("primary")
        self.run_button.setToolTip("Steps 0–7 on the dataset with the configuration (F5)")
        self.save_button = QPushButton("Save the run folder")
        self.save_button.setToolTip("The configuration, the dataset, R and D and a manifest")
        self.open_button = QPushButton("Open the folder")
        row.addWidget(self.run_button)
        row.addWidget(self.save_button)
        row.addWidget(self.open_button)
        row.addStretch(1)
        self.content.addLayout(row)
        self.progress = QProgressBar()
        self.progress.setRange(0, 1)
        self.progress.setTextVisible(False)
        self.content.addWidget(self.progress)

        self.status = QLabel("Load a dataset, then run ε-CIS.")
        self.content.addWidget(self.status)
        self.brief = QLabel()
        self.brief.setTextFormat(Qt.TextFormat.RichText)
        self.brief.setWordWrap(True)
        self.brief.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.content.addWidget(self.brief)
        self.warning = WarningBox()
        self.content.addWidget(self.warning)
        self.content.addWidget(section_title("Log"))
        self.console = QPlainTextEdit()
        self.console.setObjectName("console")
        self.console.setReadOnly(True)
        self.console.setMaximumBlockCount(LOG_LINES)
        self.content.addWidget(self.console, 1)
        self.log_bridge = LogBridge(self)
        self.log_bridge.attach(self.console.appendPlainText)

        self.run_button.clicked.connect(self.start)
        self.save_button.clicked.connect(self.save)
        self.open_button.clicked.connect(self._open)
        state.datasetChanged.connect(lambda _: self._enable())
        state.resultChanged.connect(self._show)
        self._show(state.result)

    def _enable(self) -> None:
        idle = not self.tasks.busy()
        self.run_button.setEnabled(self.state.dataset is not None and idle)
        self.save_button.setEnabled(self.state.result is not None and idle)
        self.open_button.setEnabled(self.saved is not None and self.saved.is_dir())

    def start(self) -> None:
        """Run ε-CIS in the background."""
        dataset, config = self.state.dataset, self.state.config
        if dataset is None or self.tasks.busy():
            return
        self.progress.setRange(0, 0)
        self.status.setText(f"Running ε-CIS on {dataset.name} …")
        self.run_button.setEnabled(False)
        self.save_button.setEnabled(False)
        self.tasks.start(
            lambda: run_experiment(config, dataset=dataset), self._succeeded, self._failed
        )

    def _succeeded(self, result: object) -> None:
        self.progress.setRange(0, 1)
        self.progress.setValue(1)
        if isinstance(result, ExperimentResult):
            self.saved = None
            self.state.set_result(result)
            self.status.setText(f"ε-CIS on {result.dataset.name}: done.")
        self._enable()
        self.finished.emit(True)

    def _failed(self, message: str) -> None:
        self.progress.setRange(0, 1)
        self.progress.setValue(0)
        self.status.setText("The run failed.")
        self.report("ε-CIS failed", message)
        self._enable()
        self.finished.emit(False)

    def _show(self, result: ExperimentResult | None) -> None:
        if result is None:
            self.brief.setText("")
            self.warning.set_text("")
            self._enable()
            return
        lines = brief_lines(result)
        marks = {"R · selected (removed)": "R", "D = E₀ \\ R · reduced sample": "D"}
        self.brief.setText(
            "<table cellspacing='3'>"
            + "".join(
                f"<tr><td>{chip(name, marks[name]) if name in marks else html.escape(name)}"
                f"</td><td>&nbsp;<b>{html.escape(value)}</b></td></tr>"
                for name, value in lines
            )
            + "</table>"
        )
        warnings = [f"⚠ {note.switch}: {note.statement}" for note in result.notes]
        self.warning.set_text("\n".join(warnings))
        self._enable()

    def save(self) -> Path | None:
        """Write the run on show as a run folder under :attr:`runs_dir`."""
        result = self.state.result
        if result is None:
            return None
        try:
            folder = save_run(result, self.runs_dir)
        except (EpsCISError, OSError) as error:
            self.report("Cannot save the run", str(error))
            return None
        self.saved = folder
        self.state.saved_run = str(folder)
        self.status.setText(f"Run saved to {folder}")
        self._enable()
        return folder

    def _open(self) -> None:
        if self.saved is not None and self.saved.is_dir():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.saved.resolve())))

    def wait(self) -> bool:
        """Wait for a running run."""
        return self.tasks.wait()
