"""Readings page: the 16 readings A, B, C, T on the dataset, and the sweep over p.

The definition leaves four points open (ADR-003); every combination is run on the current dataset
with the current Step 0 and p, the literal one marked green and the others orange — the
sheet *Readings (Switches)* of the six-object example. The sweep runs ε-CIS for the divisors
p = 2 … 40 (or the given ones) under both ε formulas and shows how |R| depends on p (ADR-017).
"""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QProgressBar,
    QPushButton,
    QSplitter,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from eps_cis.core.characteristics import MIN_P
from eps_cis.export.figures import FigureSpec, draw_readings, draw_sweep, figure
from eps_cis.export.tables import readings_table, sweep_table
from eps_cis.gui.state import AppState
from eps_cis.gui.widgets import FigureView, Legend, Page, TableView, section_title
from eps_cis.gui.workers import TaskRunner
from eps_cis.services.analysis import DEFAULT_PS, ReadingRun, Sweep, compare_readings, p_sweep

DEFAULT_PS_TEXT = f"{DEFAULT_PS[0]}-{DEFAULT_PS[-1]}"
"""The divisors p of the sweep by default: 2-40."""


def parse_ps(text: str) -> tuple[int, ...]:
    """``2-40``, ``2-40:2`` or ``2, 5, 10`` → the divisors p, sorted and unique; empty → 2 … 40.

    Raises:
        ValueError: A part is not a whole number or a range, or a p is below 2.
    """
    ks: set[int] = set()
    for part in (piece.strip() for piece in text.split(",")):
        if not part:
            continue
        span, _, step = part.partition(":")
        if "-" in span:
            low, high = (int(value) for value in span.split("-", 1))
            ks.update(range(low, high + 1, int(step) if step else 1))
        else:
            ks.add(int(span))
    if ks and min(ks) < MIN_P:
        raise ValueError(f"p must be an integer ≥ {MIN_P}")
    return tuple(sorted(ks)) or DEFAULT_PS


class ReadingsPage(Page):
    """Compare the 16 readings and sweep p — the sheets *Readings* and the sweep over p."""

    title = "Readings"
    explanation = (
        "The definition leaves four points open: the formula of ε (A), whether blocked objects "
        "still cover (B), whether the boundary of a sphere counts (C) and the order of equal r "
        "(T). Compare all 16 combinations on the current dataset — R, D and the iterations of "
        "each — and see how |R| changes with the divisor p under both ε formulas."
    )
    finished = Signal(bool)
    """An analysis ended (``True`` if it succeeded)."""

    def __init__(
        self, state: AppState, report: Callable[[str, str], None], parent: QWidget | None = None
    ) -> None:
        """The two analyses: the readings and the sweep over p."""
        super().__init__(parent)
        self.state = state
        self.report = report
        self.tasks = TaskRunner(self)

        controls = QHBoxLayout()
        readings_box = QGroupBox("Readings A, B, C, T")
        readings_row = QHBoxLayout(readings_box)
        self.readings_button = QPushButton("Compare the 16 readings")
        self.readings_button.setObjectName("primary")
        readings_row.addWidget(self.readings_button)
        controls.addWidget(readings_box)
        sweep_box = QGroupBox("The sweep over p, both ε formulas")
        sweep_row = QHBoxLayout(sweep_box)
        self.ps = QLineEdit()
        self.ps.setPlaceholderText(f"p, e.g. 2,5,10 or 2-40:2 (empty: {DEFAULT_PS_TEXT})")
        self.share = QCheckBox("|R| / m")
        self.share.setChecked(True)
        self.share.setToolTip("Draw the share of the selected objects instead of |R|")
        self.sweep_button = QPushButton("Sweep p")
        self.sweep_button.setObjectName("primary")
        sweep_row.addWidget(QLabel("p:"))
        sweep_row.addWidget(self.ps, 1)
        sweep_row.addWidget(self.share)
        sweep_row.addWidget(self.sweep_button)
        controls.addWidget(sweep_box, 1)
        self.content.addLayout(controls)

        self.progress = QProgressBar()
        self.progress.setRange(0, 1)
        self.progress.setTextVisible(False)
        self.content.addWidget(self.progress)
        self.status = QLabel()
        self.content.addWidget(self.status)

        splitter = QSplitter()
        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)
        self.readings_view = TableView()
        self.readings_legend = Legend()
        self.sweep_view = TableView()
        self.sweep_legend = Legend()
        left_layout.addWidget(section_title("The 16 readings"))
        left_layout.addWidget(self.readings_view, 1)
        left_layout.addWidget(self.readings_legend)
        left_layout.addWidget(section_title("The sweep over p"))
        left_layout.addWidget(self.sweep_view, 1)
        left_layout.addWidget(self.sweep_legend)
        splitter.addWidget(left)
        self.figures = QTabWidget()
        self.readings_figure = FigureView()
        self.sweep_figure = FigureView()
        self.figures.addTab(self.readings_figure, "Readings")
        self.figures.addTab(self.sweep_figure, "p sweep")
        splitter.addWidget(self.figures)
        splitter.setSizes([640, 520])
        self.content.addWidget(splitter, 1)

        self.readings_button.clicked.connect(self.compare)
        self.sweep_button.clicked.connect(self.sweep)
        self.share.toggled.connect(lambda _: self._draw_sweep())
        state.analysisChanged.connect(self._show)
        state.datasetChanged.connect(lambda _: self._enable())
        self._enable()

    def _enable(self) -> None:
        ready = self.state.dataset is not None and not self.tasks.busy()
        self.readings_button.setEnabled(ready)
        self.sweep_button.setEnabled(ready)

    def _busy(self, text: str) -> None:
        self.progress.setRange(0, 0)
        self.status.setText(text)
        self.readings_button.setEnabled(False)
        self.sweep_button.setEnabled(False)

    def _done(self, text: str) -> None:
        self.progress.setRange(0, 1)
        self.progress.setValue(1)
        self.status.setText(text)
        self._enable()

    # ------------------------------------------------------------------ the analyses

    def compare(self) -> None:
        """Run the 16 readings in the background."""
        dataset, config = self.state.dataset, self.state.config
        if dataset is None or self.tasks.busy():
            return
        self._busy(f"Running the 16 readings on {dataset.name} …")
        self.tasks.start(lambda: compare_readings(dataset, config), self._compared, self._failed)

    def _compared(self, runs: object) -> None:
        items = runs if isinstance(runs, tuple) else ()
        found = tuple(run for run in items if isinstance(run, ReadingRun))
        distinct = len({tuple(run.result.selected.tolist()) for run in found})
        self._done(f"{len(found)} readings · {distinct} different R")
        self.state.set_readings(found)
        self.figures.setCurrentWidget(self.readings_figure)
        self.finished.emit(True)

    def sweep(self) -> None:
        """Run the sweep over p in the background."""
        dataset, config = self.state.dataset, self.state.config
        if dataset is None or self.tasks.busy():
            return
        try:
            ks = parse_ps(self.ps.text())
        except ValueError:
            self.report(
                "Invalid p", f"Give p as 2,5,10 or as a range 2-40 (or 2-40:2), every p ≥ {MIN_P}."
            )
            return
        self._busy(f"Sweeping p = {ks[0]} … {ks[-1]} on {dataset.name} …")
        self.tasks.start(lambda: p_sweep(dataset, config, ps=ks), self._swept, self._failed)

    def _swept(self, sweep: object) -> None:
        if isinstance(sweep, Sweep):
            self._done(f"p sweep: {len(sweep.rows) // 2} values of p, both ε formulas")
            self.state.set_sweep(sweep)
            self.figures.setCurrentWidget(self.sweep_figure)
        self.finished.emit(True)

    def _failed(self, message: str) -> None:
        self._done("The analysis failed.")
        self.report("The analysis failed", message)
        self.finished.emit(False)

    # ------------------------------------------------------------------ showing

    def _show(self) -> None:
        runs = self.state.readings
        if runs:
            table = readings_table(runs, self.state.config.readings.code)
            self.readings_view.show_table(table)
            self.readings_legend.show_table(table)
            found = runs
            self.readings_figure.show_figure(
                figure(
                    FigureSpec(
                        "readings", lambda ax, kind: draw_readings(ax, found, kind), height=4.6
                    )
                )
            )
        else:
            self.readings_view.show_table(None)
            self.readings_legend.show_table(None)
            self.readings_figure.clear()
        sweep = self.state.sweep
        if sweep is not None:
            table = sweep_table(sweep)
            self.sweep_view.show_table(table)
            self.sweep_legend.show_table(table)
        else:
            self.sweep_view.show_table(None)
            self.sweep_legend.show_table(None)
        self._draw_sweep()

    def _draw_sweep(self) -> None:
        sweep = self.state.sweep
        if sweep is None:
            self.sweep_figure.clear()
            return
        share = self.share.isChecked()
        self.sweep_figure.show_figure(
            figure(FigureSpec("sweep", lambda ax, kind: draw_sweep(ax, sweep, kind, share=share)))
        )

    def wait(self) -> bool:
        """Wait for a running analysis."""
        return self.tasks.wait()
