r"""Export page: the current run as tables, an Excel file, figures, a report and datasets.

Every format is a plug-in of :data:`~eps_cis.export.EXPORTERS`; the readings comparison, the p
sweep and the evaluation computed on the other pages can be added. R — selected (removed) — and
D = E₀ \ R — the reduced sample — are written as datasets in the author's lab layout.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from PySide6.QtCore import QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QCheckBox,
    QFileDialog,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from eps_cis.export import EXPORTERS, ExportOptions, export_result
from eps_cis.gui.state import AppState
from eps_cis.gui.widgets import Page
from eps_cis.gui.workers import TaskRunner


class ExportPage(Page):
    """Write the current run into a folder in the chosen formats."""

    title = "Export"
    explanation = (
        "CSV and JSON keep every value exactly; the Excel file is laid out like the six-object "
        "example, with its colours; the HTML report is one self-contained page; the figures "
        "are PNG and SVG; the datasets are R — selected (removed) — and D — the reduced sample — "
        "in the lab layout (.dat and .csv). A reading that is not the literal one is flagged ⚠ "
        "in every report."
    )
    finished = Signal(bool)
    """The export ended (``True`` if it succeeded)."""

    def __init__(
        self, state: AppState, report: Callable[[str, str], None], parent: QWidget | None = None
    ) -> None:
        """The formats, the analyses to add, the folder and the files written."""
        super().__init__(parent)
        self.state = state
        self.report = report
        self.tasks = TaskRunner(self)
        box = QGroupBox("Formats")
        grid = QGridLayout(box)
        self.formats: dict[str, QCheckBox] = {}
        for index, info in enumerate(EXPORTERS):
            check = QCheckBox(f"{info.name} — {info.summary}")
            check.setChecked(True)
            self.formats[info.name] = check
            grid.addWidget(check, index // 2, index % 2)
        self.content.addWidget(box)
        extras = QGroupBox("Add")
        extras_layout = QVBoxLayout(extras)
        self.with_readings = QCheckBox("the comparison of the 16 readings (Readings page)")
        self.with_sweep = QCheckBox("the sweep over p (Readings page)")
        self.with_evaluation = QCheckBox("R and D as training samples (Training samples page)")
        self.with_figures = QCheckBox("draw the figures (the figures format and the HTML report)")
        self.with_figures.setChecked(True)
        for check in (self.with_readings, self.with_sweep, self.with_evaluation, self.with_figures):
            extras_layout.addWidget(check)
        self.content.addWidget(extras)
        row = QHBoxLayout()
        self.folder = QLineEdit(str(Path("exports").resolve()))
        browse = QPushButton("Browse…")
        row.addWidget(QLabel("Folder:"))
        row.addWidget(self.folder, 1)
        row.addWidget(browse)
        self.content.addLayout(row)
        buttons = QHBoxLayout()
        self.export_button = QPushButton("Export")
        self.export_button.setObjectName("primary")
        self.open_button = QPushButton("Open the folder")
        buttons.addWidget(self.export_button)
        buttons.addWidget(self.open_button)
        buttons.addStretch(1)
        self.content.addLayout(buttons)
        self.status = QLabel()
        self.content.addWidget(self.status)
        self.files = QListWidget()
        self.content.addWidget(self.files, 1)
        browse.clicked.connect(self._browse)
        self.export_button.clicked.connect(self.export)
        self.open_button.clicked.connect(self._open)
        state.resultChanged.connect(lambda _: self._enable())
        state.analysisChanged.connect(self._enable)
        state.evaluationChanged.connect(self._enable)
        self._enable()

    def _enable(self) -> None:
        self.export_button.setEnabled(self.state.result is not None and not self.tasks.busy())
        for check, ready in (
            (self.with_readings, bool(self.state.readings)),
            (self.with_sweep, self.state.sweep is not None),
            (self.with_evaluation, self.state.evaluation is not None),
        ):
            check.setEnabled(ready)
            if ready and not check.property("offered"):
                check.setChecked(True)  # a new analysis is added unless the user says no
            check.setProperty("offered", ready)
            if not ready:
                check.setChecked(False)

    def _browse(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Export folder", self.folder.text())
        if folder:
            self.folder.setText(folder)

    def chosen_formats(self) -> list[str]:
        """The ticked formats."""
        return [name for name, check in self.formats.items() if check.isChecked()]

    def options(self) -> ExportOptions:
        """The analyses to add, as ticked."""
        evaluation = self.state.evaluation
        return ExportOptions(
            readings=self.state.readings or () if self.with_readings.isChecked() else (),
            sweep=self.state.sweep if self.with_sweep.isChecked() else None,
            evaluations=(evaluation,) if evaluation and self.with_evaluation.isChecked() else (),
            figures=self.with_figures.isChecked(),
        )

    def export(self) -> None:
        """Export the current run in the background."""
        result = self.state.result
        formats = self.chosen_formats()
        if result is None or self.tasks.busy():
            return
        if not formats:
            self.report("No format chosen", "Tick at least one format.")
            return
        options = self.options()
        folder = Path(self.folder.text())
        self.export_button.setEnabled(False)
        self.status.setText(f"Exporting to {folder} …")
        self.tasks.start(
            lambda: export_result(result, folder, formats, options=options),
            self._exported,
            self._failed,
        )

    def _exported(self, files: object) -> None:
        written = [str(path) for path in files] if isinstance(files, list) else []
        self.files.clear()
        self.files.addItems(written)
        self.status.setText(f"{len(written)} files written to {self.folder.text()}")
        self._enable()
        self.finished.emit(True)

    def _failed(self, message: str) -> None:
        self.status.setText("The export failed.")
        self.report("The export failed", message)
        self._enable()
        self.finished.emit(False)

    def _open(self) -> None:
        folder = Path(self.folder.text())
        if folder.is_dir():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder.resolve())))

    def wait(self) -> bool:
        """Wait for a running export."""
        return self.tasks.wait()
