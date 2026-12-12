"""Dataset page: the sample E₀ — a dataset of the folder, a built-in one or a file — and its target.

ε-CIS selects objects of a regression sample: the target y is a quantitative feature taken out of
the features (ADR-008). Every dataset declares its target; another quantitative feature can be
chosen instead, and the class column of a lab file can stay a nominal feature or be left out.
The dataset type after this set-up decides the metric of ``auto`` (ADR-013).
"""

from __future__ import annotations

import csv
import html
from collections.abc import Callable
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QStandardItemModel
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QWidget,
)

from eps_cis.config.models import DatasetConfig, ExperimentConfig
from eps_cis.core.readings import EpsilonFormula
from eps_cis.data import (
    DEFAULT_BUILTIN,
    Dataset,
    LoadOptions,
    builtin_datasets,
    detect_format,
    load_dataset,
    project_catalog,
    resolve_dataset,
    target_for,
)
from eps_cis.data.builtin import BUILTIN_PREFIX
from eps_cis.data.catalog import DEFAULT_ID
from eps_cis.errors import DatasetError, EpsCISError
from eps_cis.export.tables import Cell, Table
from eps_cis.gui.state import AppState
from eps_cis.gui.widgets import Legend, Page, TableView, WarningBox, badge, chip
from eps_cis.notation import fixed, object_name
from eps_cis.services.datasets import summarize
from eps_cis.services.experiment import dataset_from_config, metric_label

FILE_FILTER = "Datasets (*.csv *.dat *.xlsx *.xlsm *.parquet);;All files (*)"
TABLE_FORMATS = ("csv", "xlsx")
"""Formats without a declared target (the last column is the default)."""
DECLARED = "declared"
"""The data of the target choice that keeps the dataset's declared target."""
DEFAULT_LABEL = "Penguins (6, 6, 3) — the workbook's six objects (default)"


def table_columns(path: Path) -> list[str]:
    """The header of a table file (CSV or Excel; the first sheet), ``[]`` when unknown.

    Raises:
        DatasetError: The file cannot be read.
    """
    try:
        if path.suffix.lower() == ".csv":
            with path.open(encoding="utf-8-sig", newline="") as handle:
                return [cell.strip() for cell in next(csv.reader(handle), [])]
        if path.suffix.lower() in (".xlsx", ".xlsm"):
            from openpyxl import load_workbook

            book = load_workbook(path, read_only=True, data_only=True)
            try:
                sheet = book.active
                rows = (
                    sheet.iter_rows(max_row=1, values_only=True) if sheet is not None else iter(())
                )
                first = next(rows, ())
            finally:
                book.close()
            return [str(cell).strip() for cell in first if cell is not None]
    except (OSError, UnicodeDecodeError, ValueError) as error:
        raise DatasetError(f"{path.name}: cannot be read ({error})") from error
    return []


def preview_table(dataset: Dataset) -> Table:
    """The objects, their features and the target, coloured like the workbook's *Dataset*."""
    feature_marks = ["quantitative" if q else "nominal" for q in dataset.quantitative]
    columns = (
        "№",
        "Source row",
        *(dataset.feature_title(j) for j in range(dataset.n)),
        dataset.target_title,
    )
    rows: list[tuple[Cell, ...]] = []
    for i in range(dataset.m):
        values: list[Cell] = [object_name(i), dataset.source_rows[i]]
        values += [float(v) for v in dataset.X[i]]
        values.append(float(dataset.y[i]))
        rows.append(tuple(values))
    marks = (None, None, *feature_marks, "target")
    return Table(
        "dataset",
        f"Dataset · {dataset.name}",
        columns,
        tuple(rows),
        tuple(marks for _ in rows),
        sheet="Dataset",
        header_marks=marks,
        note="The target y is not a feature: it enters ε-CIS only through ε, g and r.",
    )


class DatasetPage(Page):
    """Choose the sample E₀ and its target."""

    title = "Dataset"
    explanation = (
        "The default is the workbook's sample: six penguins, y = body mass (g). The folder's "
        "datasets are grouped by type; any file of the lab layout (.dat, .csv), a table "
        "(.csv, .xlsx, .parquet) or a built-in copy can be opened. The target y is never a "
        "feature: it enters ε-CIS only through ε, g and r. The dataset type after the set-up "
        "(target out, class in) decides the metric of auto."
    )

    def __init__(
        self, state: AppState, report: Callable[[str, str], None], parent: QWidget | None = None
    ) -> None:
        """The chooser, the target, the summary and the table of the objects."""
        super().__init__(parent)
        self.state = state
        self.report = report
        self.source: str | None = None
        """What the dataset on show was loaded from: an id, ``builtin:<id>`` or a path."""
        self._filling = False

        row = QHBoxLayout()
        self.chooser = QComboBox()
        self.chooser.setMinimumContentsLength(40)
        self._fill_chooser()
        self.load_button = QPushButton("Load")
        self.load_button.setObjectName("primary")
        self.file_button = QPushButton("Open a file…")
        row.addWidget(QLabel("Dataset:"))
        row.addWidget(self.chooser, 1)
        row.addWidget(self.load_button)
        row.addWidget(self.file_button)
        self.content.addLayout(row)

        setup = QHBoxLayout()
        self.target_box = QComboBox()
        self.target_box.setMinimumContentsLength(24)
        self.target_box.setToolTip("The target y: a quantitative feature taken out of the features")
        self.class_box = QCheckBox("the class column stays a nominal feature")
        self.class_box.setChecked(True)
        self.class_box.setToolTip(
            "A lab file's class column becomes the last nominal feature (the workbook's set-up)"
        )
        self.type_badge = badge()
        self.metric_badge = badge()
        setup.addWidget(QLabel("Target y:"))
        setup.addWidget(self.target_box)
        setup.addSpacing(12)
        setup.addWidget(self.class_box)
        setup.addStretch(1)
        setup.addWidget(QLabel("Type:"))
        setup.addWidget(self.type_badge)
        setup.addWidget(QLabel("Metric:"))
        setup.addWidget(self.metric_badge)
        self.content.addLayout(setup)

        self.summary = QLabel("No dataset loaded.")
        self.summary.setTextFormat(Qt.TextFormat.RichText)
        self.summary.setWordWrap(True)
        self.summary.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.content.addWidget(self.summary)
        self.warning = WarningBox()
        self.content.addWidget(self.warning)
        self.table = TableView()
        self.content.addWidget(self.table, 1)
        self.legend = Legend()
        self.content.addWidget(self.legend)

        self.load_button.clicked.connect(self._load_chosen)
        self.chooser.activated.connect(lambda _: self._load_chosen())
        self.file_button.clicked.connect(self._choose_file)
        self.target_box.currentIndexChanged.connect(lambda _: self._setup_changed())
        self.class_box.toggled.connect(lambda _: self._setup_changed())
        state.configChanged.connect(lambda _: self._describe())
        self._describe()

    # ------------------------------------------------------------------ choices

    def _fill_chooser(self) -> None:
        """The default first, then the folder's datasets by type (or the built-in copies)."""
        self.chooser.addItem(DEFAULT_LABEL, DEFAULT_ID)
        catalog = project_catalog()
        groups: list[tuple[str, list[tuple[str, str]]]] = []
        if catalog is not None:
            for folder, entries in catalog.groups():
                groups.append((folder, [(entry.name, entry.id) for entry in entries]))
        else:
            copies = [
                (copy.name, BUILTIN_PREFIX + copy.id)
                for copy in builtin_datasets()
                if copy.id != DEFAULT_BUILTIN
            ]
            groups.append(("Built-in datasets", copies))
        model = self.chooser.model()
        for title, members in groups:
            if not members:
                continue
            self.chooser.insertSeparator(self.chooser.count())
            self.chooser.addItem(title, None)
            if isinstance(model, QStandardItemModel):
                heading = model.item(self.chooser.count() - 1)
                heading.setEnabled(False)
                font = heading.font()
                font.setBold(True)
                heading.setFont(font)
            for name, key in members:
                self.chooser.addItem(f"   {name}", key)

    def keys(self) -> list[str]:
        """The datasets the chooser offers (ids or ``builtin:<id>``)."""
        found = (self.chooser.itemData(i) for i in range(self.chooser.count()))
        return [str(key) for key in found if key]

    def _load_chosen(self) -> None:
        key = self.chooser.currentData()
        if key:
            self.load(str(key))

    def _choose_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Open a dataset", "", FILE_FILTER)
        if path:
            self.load_file(Path(path))

    # ------------------------------------------------------------------ loading

    def options(self, target: int | str | None = None) -> LoadOptions:
        """The loader options of the page's set-up (the declared target for ``None``)."""
        return LoadOptions(target=target, class_as_feature=self.class_box.isChecked())

    def load(self, key: str, target: int | str | None = None) -> bool:
        """Load a dataset by id, name or ``builtin:<id>``; reports and returns False on failure."""
        try:
            dataset = resolve_dataset(key, options=self.options(target))
        except EpsCISError as error:
            self.report("Cannot load the dataset", str(error))
            return False
        index = self.chooser.findData(key)
        if index >= 0:
            self.chooser.setCurrentIndex(index)
        self._show(dataset, key, target)
        return True

    def load_file(self, path: Path, target: int | str | None = None) -> bool:
        """Load a dataset file; reports and returns False on failure.

        A table (CSV, Excel) declares no target: without one, its last column is taken (another
        can be chosen as the target afterwards).
        """
        try:
            if target is None and path.is_file() and detect_format(path) in TABLE_FORMATS:
                columns = table_columns(path)
                target = columns[-1] if columns else None
            dataset = load_dataset(path, self.options(target))
        except EpsCISError as error:
            self.report("Cannot load the dataset", str(error))
            return False
        self._show(dataset, str(path), target)
        return True

    def load_config(self, config: DatasetConfig, base_dir: Path | None = None) -> bool:
        """Load the dataset a configuration names (its target and class set-up too)."""
        try:
            dataset = dataset_from_config(config, base_dir)
        except EpsCISError as error:
            self.report("Cannot load the dataset", str(error))
            return False
        self._filling = True
        self.class_box.setChecked(config.class_as_feature)
        self._filling = False
        self._show(dataset, config.path or DEFAULT_ID, config.target)
        return True

    def _setup_changed(self) -> None:
        """A new target or class set-up: load the same source again."""
        if self._filling or self.source is None:
            return
        data = self.target_box.currentData()
        target = None if data in (None, DECLARED) else data
        source = self.source
        if Path(source).is_file():
            self.load_file(Path(source), target)
        else:
            self.load(source, target)

    def _show(self, dataset: Dataset, source: str, target: int | str | None) -> None:
        self.source = source
        self._fill_targets(dataset, target)
        path = None if source == DEFAULT_ID else source
        if path is not None and Path(path).is_file():
            path = Path(path).as_posix()  # a configuration is read on every platform
        config = self.state.config
        chosen = DatasetConfig(
            path=path,
            target=target,
            class_as_feature=self.class_box.isChecked(),
        )
        if config.dataset != chosen:
            self.state.set_config(config.model_copy(update={"dataset": chosen}))
        self.state.set_dataset(dataset)
        table = preview_table(dataset)
        self.table.show_table(table)
        self.legend.show_table(table)
        self._describe()

    def _fill_targets(self, dataset: Dataset, target: int | str | None) -> None:
        """The quantitative features that can be the target, the declared one first."""
        self._filling = True
        self.target_box.clear()
        origin = dataset.origin
        if origin is not None:
            spec = target_for(dataset.name.split(" · ")[0])
            labels = spec.file_labels if spec is not None else ()
            declared = spec.feature if spec is not None else None
            if spec is not None:
                self.target_box.addItem(f"declared · {spec.feature} {spec.name}", DECLARED)
            for j, flag in enumerate(origin.lab.flags):
                if flag != 1:
                    continue
                label = labels[j] if j < len(labels) else ""
                self.target_box.addItem(f"{j + 1} · x{j + 1} {label}".rstrip(), j + 1)
            current = (
                target if target is not None else (DECLARED if declared else origin.target + 1)
            )
        else:  # a table: its numeric columns
            self.target_box.addItem(dataset.target_name, dataset.target_name)
            for j in range(dataset.n):
                if dataset.quantitative[j]:
                    name = dataset.feature_names[j]
                    self.target_box.addItem(name, name)
            current = dataset.target_name
        index = self.target_box.findData(current)
        self.target_box.setCurrentIndex(max(index, 0))
        self._filling = False

    # ------------------------------------------------------------------ summary

    def _describe(self) -> None:
        dataset = self.state.dataset
        if dataset is None:
            self.summary.setText("No dataset loaded.")
            self.type_badge.setText("—")
            self.metric_badge.setText("—")
            self.warning.set_text("")
            return
        config: ExperimentConfig = self.state.config
        found = summarize(dataset, config=config)
        self.type_badge.setText(found.kind)
        self.metric_badge.setText(metric_label(config, dataset))
        self.summary.setText(
            f"<b>{html.escape(found.name)}</b> &nbsp; "
            f"{chip(f'm = {found.m} objects', 'parameter')} "
            f"{chip(f'|I| = {found.quantitative} quantitative', 'quantitative')} "
            f"{chip(f'|J| = {found.nominal} nominal', 'nominal')} "
            f"{chip(f'y = {found.target}', 'target')}<br>"
            f"y from {found.y_min:g} to {found.y_max:g}, mean {fixed(found.y_mean, 2)} · "
            f"{html.escape(found.kind)} dataset · "
            f"metric: {html.escape(metric_label(config, dataset))}"
            + (f" · source: {html.escape(dataset.source)}" if dataset.source else "")
        )
        warnings = []
        if dataset.m < 2:
            warnings.append("⚠ ε-CIS needs at least two objects.")
        if config.readings.epsilon is EpsilonFormula.SUM and found.y_min + found.y_max <= 0:
            warnings.append(
                "⚠ min y + max y ≤ 0: the literal ε = (min y + max y)/p is not positive here — "
                "choose reading A = 2 (the range) on the Configure page."
            )
        if found.y_min == found.y_max:
            warnings.append("⚠ y is constant: every object is ε-close to every other.")
        self.warning.set_text("\n".join(warnings))
