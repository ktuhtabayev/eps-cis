r"""Training samples page: R and D as training samples of k-NN regression (ADR-028).

In-sample, R predicts D and D predicts R, random subsets of the same sizes are drawn for
comparison and E₀ is scored leave-one-out; by K-fold cross-validation, ε-CIS runs on the training
folds and R_T, D_T, random subsets like them, the baselines and all of T predict the held-out
fold. The tables and the figure are the exporters' own; *Save tables…* writes what
``eps-cis evaluate -o`` writes.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path

from PySide6.QtCore import Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QSplitter,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from eps_cis.core.baselines import BASELINES
from eps_cis.core.regression import MEASURES
from eps_cis.data.schema import Dataset
from eps_cis.export.evaluation import evaluation_figure_spec, evaluation_tables, write_evaluation
from eps_cis.export.figures import figure
from eps_cis.gui.state import AppState
from eps_cis.gui.widgets import FigureView, Legend, Page, TableView, WarningBox, hint
from eps_cis.gui.workers import TaskRunner
from eps_cis.services.evaluation import (
    DEFAULT_DRAWS,
    DEFAULT_FOLDS,
    DEFAULT_SEED,
    Evaluation,
    EvaluationSettings,
    evaluate,
)

MAX_DRAWS = 10_000
"""The most random subsets per comparison the page offers."""
MAX_NEIGHBOURS = 50
"""The largest k of the k-NN rule the page offers."""
TABLE_DECIMALS = 4


class TrainingPage(Page):
    """R and D as training samples: k-NN regression against random subsets and all objects."""

    title = "Training samples"
    explanation = (
        "How good are R — the selected (removed) objects — and D — the reduced sample — as "
        "training samples? Each predicts y with k-nearest-neighbour regression (the "
        "configuration's Step 0) and is compared with random subsets of the same size and with "
        "all objects: in-sample (R predicts D, D predicts R, E₀ leave-one-out) and by "
        "cross-validation (ε-CIS on the training folds, the held-out fold predicted). Baselines "
        "are other instance-selection methods for regression, run on the same folds."
    )
    finished = Signal(bool)
    """The evaluation ended (``True`` if it succeeded)."""
    saved = Signal(bool)
    """Saving the tables ended (``True`` if it succeeded)."""

    def __init__(
        self, state: AppState, report: Callable[[str, str], None], parent: QWidget | None = None
    ) -> None:
        """The settings, the baselines, the tables and the figure."""
        super().__init__(parent)
        self.state = state
        self.report = report
        self.tasks = TaskRunner(self)
        self.folder: Path | None = None
        self.folds_wanted = DEFAULT_FOLDS
        """The folds asked for; a smaller dataset lowers the box, not the wish."""
        self._clamping = False

        settings = QGroupBox("k-NN regression with R, D, random subsets and all objects")
        grid = QGridLayout(settings)
        self.folds = QSpinBox()
        self.folds.setRange(0, DEFAULT_FOLDS)
        self.folds.setValue(DEFAULT_FOLDS)
        self.folds.setSpecialValueText("in-sample only")
        self.folds.setToolTip("Folds of the cross-validation (2 … m; 0: in-sample only)")
        self.draws = QSpinBox()
        self.draws.setRange(1, MAX_DRAWS)
        self.draws.setValue(DEFAULT_DRAWS)
        self.draws.setToolTip("Random subsets per comparison, each of the size of R (or D)")
        self.seed = QSpinBox()
        self.seed.setRange(0, 2**31 - 1)
        self.seed.setValue(DEFAULT_SEED)
        self.seed.setToolTip("The seed of every random choice: the draws and the folds")
        self.neighbours = QSpinBox()
        self.neighbours.setRange(1, MAX_NEIGHBOURS)
        self.neighbours.setValue(1)
        self.neighbours.setToolTip("k of the k-NN rule (equal distances: the smaller index)")
        for column, (label, widget) in enumerate(
            (
                ("Folds", self.folds),
                ("Random subsets", self.draws),
                ("Seed", self.seed),
                ("Neighbours", self.neighbours),
            )
        ):
            grid.addWidget(QLabel(label), 0, column)
            grid.addWidget(widget, 1, column)
        self.baselines = QListWidget()
        self.baselines.setMaximumHeight(96)
        self.baselines.setToolTip(
            "Instance-selection baselines run next to ε-CIS on the same folds"
        )
        for name in BASELINES.names():
            item = QListWidgetItem(name)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Unchecked)
            item.setToolTip(BASELINES.info(name).summary)
            self.baselines.addItem(item)
        self.no_baselines = hint("No baselines are registered.", "note")
        self.no_baselines.setVisible(self.baselines.count() == 0)
        self.baselines.setVisible(self.baselines.count() > 0)
        grid.addWidget(QLabel("Baselines"), 0, 4)
        grid.addWidget(self.baselines, 1, 4, 2, 1)
        grid.addWidget(self.no_baselines, 1, 4)
        grid.setColumnStretch(4, 1)
        buttons = QVBoxLayout()
        self.evaluate_button = QPushButton("Evaluate R and D")
        self.evaluate_button.setObjectName("primary")
        self.save_button = QPushButton("Save tables…")
        self.save_button.setToolTip(
            "CSV, Markdown, LaTeX, Excel and the figure (as eps-cis evaluate -o)"
        )
        self.open_button = QPushButton("Open the folder")
        for button in (self.evaluate_button, self.save_button, self.open_button):
            buttons.addWidget(button)
        grid.addLayout(buttons, 0, 5, 3, 1)
        self.content.addWidget(settings)

        self.progress = QProgressBar()
        self.progress.setRange(0, 1)
        self.progress.setTextVisible(False)
        self.content.addWidget(self.progress)
        self.status = QLabel()
        self.content.addWidget(self.status)
        self.warning = WarningBox()
        self.content.addWidget(self.warning)

        splitter = QSplitter()
        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)
        self.table_tabs = QTabWidget()
        self.views: dict[str, TableView] = {}
        self.legend = Legend()
        left_layout.addWidget(self.table_tabs, 1)
        left_layout.addWidget(self.legend)
        splitter.addWidget(left)
        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)
        choice = QHBoxLayout()
        self.part = QComboBox()
        self.part.addItem("cross-validated", "cross-validated")
        self.part.addItem("in-sample", "in-sample")
        self.measure = QComboBox()
        for name in MEASURES:
            self.measure.addItem(name, name)
        choice.addWidget(QLabel("Part:"))
        choice.addWidget(self.part)
        choice.addWidget(QLabel("Measure:"))
        choice.addWidget(self.measure)
        choice.addStretch(1)
        right_layout.addLayout(choice)
        self.figure_view = FigureView()
        right_layout.addWidget(self.figure_view, 1)
        splitter.addWidget(right)
        splitter.setSizes([680, 520])
        self.content.addWidget(splitter, 1)

        self.folds.valueChanged.connect(self._folds_edited)
        self.evaluate_button.clicked.connect(self.evaluate)
        self.save_button.clicked.connect(self._choose_folder)
        self.open_button.clicked.connect(self._open)
        self.part.currentIndexChanged.connect(lambda _: self._draw())
        self.measure.currentIndexChanged.connect(lambda _: self._draw())
        self.table_tabs.currentChanged.connect(lambda _: self._explain())
        state.evaluationChanged.connect(self._show)
        state.datasetChanged.connect(self._dataset_changed)
        self._dataset_changed(state.dataset)

    # ------------------------------------------------------------------ settings

    def _folds_edited(self, value: int) -> None:
        if not self._clamping:
            self.folds_wanted = value

    def _dataset_changed(self, dataset: Dataset | None) -> None:
        """At most m folds; a sample of fewer than two objects has no cross-validation."""
        self._clamping = True
        if dataset is None:
            self.folds.setMaximum(DEFAULT_FOLDS)
        else:
            self.folds.setMaximum(dataset.m if dataset.m >= 2 else 0)
        self.folds.setValue(min(self.folds_wanted, self.folds.maximum()))
        self._clamping = False
        self._enable()

    def chosen_baselines(self) -> tuple[str, ...]:
        """The ticked baselines."""
        return tuple(
            self.baselines.item(row).text()
            for row in range(self.baselines.count())
            if self.baselines.item(row).checkState() == Qt.CheckState.Checked
        )

    def set_baselines(self, names: Sequence[str]) -> None:
        """Tick exactly the baselines ``names``."""
        for row in range(self.baselines.count()):
            item = self.baselines.item(row)
            checked = Qt.CheckState.Checked if item.text() in names else Qt.CheckState.Unchecked
            item.setCheckState(checked)

    def settings(self) -> EvaluationSettings:
        """The settings on show.

        Raises:
            ConfigError: A value out of range.
        """
        return EvaluationSettings(
            n_neighbours=self.neighbours.value(),
            folds=self.folds.value(),
            draws=self.draws.value(),
            seed=self.seed.value(),
            baselines=self.chosen_baselines(),
        )

    def _enable(self) -> None:
        idle = not self.tasks.busy()
        self.evaluate_button.setEnabled(self.state.dataset is not None and idle)
        self.save_button.setEnabled(self.state.evaluation is not None and idle)
        self.open_button.setEnabled(self.folder is not None and self.folder.is_dir())

    def _busy(self, text: str) -> None:
        self.progress.setRange(0, 0)
        self.status.setText(text)
        self.evaluate_button.setEnabled(False)
        self.save_button.setEnabled(False)

    def _done(self, text: str) -> None:
        self.progress.setRange(0, 1)
        self.progress.setValue(1)
        self.status.setText(text)
        self._enable()

    # ------------------------------------------------------------------ evaluate

    def evaluate(self) -> None:
        """Evaluate R and D in the background with the page's settings."""
        dataset, config = self.state.dataset, self.state.config
        if dataset is None or self.tasks.busy():
            return
        try:
            settings = self.settings()
        except ValueError as error:
            self.report("Invalid setting", str(error))
            return
        result = self.state.result
        run = (
            result
            if result is not None and result.dataset is dataset and result.config == config
            else None
        )
        self._busy(f"Evaluating R and D on {dataset.name} …")
        self.tasks.start(
            lambda: evaluate(dataset, config, settings, run=run), self._evaluated, self._failed
        )

    def _evaluated(self, evaluation: object) -> None:
        if isinstance(evaluation, Evaluation):
            folds = evaluation.settings.folds
            self._done(
                f"{evaluation.dataset} · {evaluation.metric} · "
                + (f"{folds}-fold cross-validation" if folds else "in-sample only")
                + f" · {evaluation.settings.draws} random subsets"
            )
            self.state.set_evaluation(evaluation)
        self.finished.emit(True)

    def _failed(self, message: str) -> None:
        self._done("The evaluation failed.")
        self.report("The evaluation failed", message)
        self.finished.emit(False)

    def _show(self) -> None:
        evaluation = self.state.evaluation
        self.views.clear()
        while self.table_tabs.count():
            page = self.table_tabs.widget(0)
            self.table_tabs.removeTab(0)
            if page is not None:
                page.deleteLater()
        if evaluation is None:
            self.legend.show_table(None)
            self.figure_view.clear()
            self.warning.set_text("")
            self.status.setText("")
            self._enable()
            return
        for table in evaluation_tables([evaluation]):
            view = TableView()
            view.show_table(table, TABLE_DECIMALS)
            self.views[table.key] = view
            self.table_tabs.addTab(view, table.title.split(" · ")[-1])
        self.warning.set_text("\n".join(f"⚠ {note}" for note in evaluation.notes))
        self._draw()
        self._explain()
        self._enable()

    def _explain(self) -> None:
        page = self.table_tabs.currentWidget()
        view = page if isinstance(page, TableView) else None
        self.legend.show_table(view.table if view is not None else None)

    def _draw(self) -> None:
        evaluation = self.state.evaluation
        if evaluation is None:
            return
        part = str(self.part.currentData())
        if part == "cross-validated" and evaluation.cross is None:
            part = "in-sample"
        spec = evaluation_figure_spec([evaluation], part, str(self.measure.currentData()))
        self.figure_view.show_figure(figure(spec))

    # ------------------------------------------------------------------ save

    def _choose_folder(self) -> None:
        start = str(self.folder or Path("exports").resolve())
        folder = QFileDialog.getExistingDirectory(self, "Save the evaluation in", start)
        if folder:
            self.save(Path(folder))

    def save(self, folder: Path) -> None:
        """Write the evaluation's tables and figure into ``folder`` in the background."""
        evaluation = self.state.evaluation
        if evaluation is None or self.tasks.busy():
            return
        self.folder = folder
        self._busy(f"Saving to {folder} …")
        self.tasks.start(
            lambda: write_evaluation([evaluation], folder), self._saved, self._save_failed
        )

    def _saved(self, files: object) -> None:
        count = len(files) if isinstance(files, list) else 0
        self._done(f"{count} files written to {self.folder}")
        self.saved.emit(True)

    def _save_failed(self, message: str) -> None:
        self._done("Saving failed.")
        self.report("Saving the evaluation failed", message)
        self.saved.emit(False)

    def _open(self) -> None:
        if self.folder is not None and self.folder.is_dir():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.folder.resolve())))

    def wait(self) -> bool:
        """Wait for a running evaluation or save."""
        return self.tasks.wait()
