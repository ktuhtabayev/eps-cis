"""Configure page: Step 0 (normalizer, metric), the divisor p and the readings A, B, C, T.

The definition fixes Steps 1–7 except for four points it leaves open; the readings switch between
them. A switch set to anything but the literal text is shown in the warning colours, and so is
the preset badge whenever the reading is not the literal one (ADR-003, ADR-004). The metric
``auto`` takes the metric of the dataset type (ADR-013); a metric that is not defined on the
loaded dataset's features cannot be chosen.
"""

from __future__ import annotations

from collections.abc import Callable
from enum import StrEnum
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QStandardItemModel
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSpinBox,
    QWidget,
)

from eps_cis.config.io import load_config, save_config
from eps_cis.config.models import (
    AUTO_METRIC,
    DistanceConfig,
    EpsCISConfig,
    ExperimentConfig,
    PluginSpec,
    PreprocessingConfig,
    ReadingsConfig,
    TypeMetricsConfig,
)
from eps_cis.config.presets import PresetName, matching_preset, preset, reading_notes
from eps_cis.core.characteristics import DEFAULT_P, MIN_P
from eps_cis.core.metrics import METRICS, traits_of
from eps_cis.core.normalizers import NORMALIZERS
from eps_cis.core.readings import BlockedCover, Boundary, EpsilonFormula, Tie
from eps_cis.data.schema import Dataset, DatasetType
from eps_cis.errors import EpsCISError
from eps_cis.gui.forms import ParamsForm
from eps_cis.gui.state import AppState
from eps_cis.gui.widgets import Page, WarningBox, badge, hint, restyle
from eps_cis.services.experiment import metric_for

CONFIG_FILTER = "Configurations (*.yaml *.yml *.toml *.json);;All files (*)"
MAX_P = 100_000
"""The largest divisor p the spin box offers."""
READING_CHOICES: dict[str, tuple[tuple[str, StrEnum], ...]] = {
    "epsilon": (
        ("A = 1 · ε = (min y + max y)/p, as printed (literal)", EpsilonFormula.SUM),
        ("A = 2 · ε = (max y − min y)/p, the spread of y", EpsilonFormula.RANGE),
    ),
    "blocked_cover": (
        (
            "B = 1 · a blocked object never covers again: ρ < r, r signed (literal)",
            BlockedCover.DROPPED,
        ),
        ("B = 2 · blocked objects keep covering with |r|", BlockedCover.KEPT),
    ),
    "boundary": (
        ("C = 1 · strict ρ(Sⱼ, Sᵢ) < r(Sⱼ), as printed (literal)", Boundary.STRICT),
        ("C = 2 · closed ρ(Sⱼ, Sᵢ) ≤ r(Sⱼ): the sphere's boundary counts", Boundary.CLOSED),
    ),
    "tie": (
        ("T = 1 · equal r: the smaller index first (literal)", Tie.LOWER_INDEX),
        ("T = 2 · equal r: the larger index first", Tie.HIGHER_INDEX),
    ),
}
"""The choices of every switch; the first one is the literal text."""
READING_LABELS = {
    "epsilon": "Reading A · ε",
    "blocked_cover": "Reading B · blocked objects",
    "boundary": "Reading C · sphere boundary",
    "tie": "Reading T · equal r",
}
FEATURE_CHOICES = (
    ("auto", "auto — the metric's domain"),
    ("all", "all features (I ∪ J)"),
    ("quantitative", "quantitative features (I)"),
    ("nominal", "nominal features (J)"),
)


def domain_of(name: str) -> str:
    """The features a metric is defined on: ``any``, ``quantitative`` or ``nominal``."""
    return str(traits_of(METRICS.get(name)).domain)


def fit_of(name: str, kind: DatasetType) -> str:
    """``suited``, ``partial`` (sees only some features) or ``unsuited`` (none) on ``kind``."""
    domain = domain_of(name)
    if domain == "any" or domain == kind.value:
        return "suited"
    return "partial" if kind is DatasetType.HETEROGENEOUS else "unsuited"


def type_choices(kind: DatasetType) -> list[str]:
    """The metrics that ``auto`` may take on datasets of ``kind`` (defined on all features)."""
    return [info.name for info in METRICS if fit_of(info.name, kind) == "suited"]


class ConfigurePage(Page):
    """Edit the configuration; every change goes to the shared state at once."""

    title = "Configure"
    explanation = (
        "The defaults reproduce the six-object example: min–max scaling over E₀, the metric of the "
        "dataset type (Zhuravlev on heterogeneous data, Euclidean on quantitative, Hamming on "
        "nominal), distances rounded to 10 decimals, p = 10 and the literal reading "
        "A = B = C = T = 1. The definition leaves four points open; the readings switch between "
        "them, and a reading other than the literal one is flagged ⚠ everywhere."
    )

    def __init__(
        self, state: AppState, report: Callable[[str, str], None], parent: QWidget | None = None
    ) -> None:
        """The editors, grouped by the steps of the algorithm."""
        super().__init__(parent)
        self.state = state
        self.report = report
        self._loading = False

        self.preset_badge = badge()
        self.literal_button = QPushButton("Literal reading")
        self.literal_button.setToolTip("A = B = C = T = 1 — the definition's text")
        self.reset_button = QPushButton("Reset")
        self.reset_button.setToolTip(
            "Every setting back to the six-object example's (the dataset stays)"
        )
        self.header.addWidget(QLabel("Preset:"))
        self.header.addWidget(self.preset_badge)
        self.header.addWidget(self.literal_button)
        self.header.addWidget(self.reset_button)
        self.warning = WarningBox()
        self.content.addWidget(self.warning)

        columns = QHBoxLayout()
        step0 = QGroupBox("Step 0 · scale unification and the metric ρ")
        form0 = QFormLayout(step0)
        self.normalizer_box = QComboBox()
        for info in NORMALIZERS:
            self.normalizer_box.addItem(info.name, info.name)
            self.normalizer_box.setItemData(
                self.normalizer_box.count() - 1, info.summary, Qt.ItemDataRole.ToolTipRole
            )
        self.normalizer_params = ParamsForm()
        self.normalizer_note = hint("", "note")
        self.metric_box = QComboBox()
        self.metric_box.addItem("auto — the metric of the dataset type", AUTO_METRIC)
        for metric in METRICS:
            domain = domain_of(metric.name)
            label = metric.name + ("" if domain == "any" else f"  ({domain} features)")
            self.metric_box.addItem(label, metric.name)
            self.metric_box.setItemData(
                self.metric_box.count() - 1, metric.summary, Qt.ItemDataRole.ToolTipRole
            )
        self.metric_params = ParamsForm()
        self.metric_note = hint("", "note")
        self.type_boxes: dict[DatasetType, QComboBox] = {}
        for kind in DatasetType:
            box = QComboBox()
            for name in type_choices(kind):
                box.addItem(name, name)
            box.setToolTip(f"The metric auto takes on {kind.value} datasets")
            self.type_boxes[kind] = box
        self.features = QComboBox()
        for value, text in FEATURE_CHOICES:
            self.features.addItem(text, value)
        self.decimals = QSpinBox()
        self.decimals.setRange(0, 15)
        self.decimals.setToolTip(
            "ρ is rounded to this many decimals (10: the six-object example's)"
        )
        form0.addRow("Normalizer", self.normalizer_box)
        form0.addRow("", self.normalizer_note)
        form0.addRow(self.normalizer_params)
        form0.addRow("Metric ρ", self.metric_box)
        for kind, box in self.type_boxes.items():
            form0.addRow(f"   auto · {kind.value}", box)
        form0.addRow("", self.metric_note)
        form0.addRow(self.metric_params)
        form0.addRow("Features", self.features)
        form0.addRow("Distance decimals", self.decimals)
        self.form0 = form0
        columns.addWidget(step0, 1)

        steps = QGroupBox("Steps 1–6 · p and the readings of the open points")
        form1 = QFormLayout(steps)
        self.p_box = QSpinBox()
        self.p_box.setRange(MIN_P, MAX_P)
        self.p_box.setValue(DEFAULT_P)
        self.p_box.setToolTip("The divisor p of ε, an integer ≥ 2 (10: the six-object example's)")
        form1.addRow("p (divisor of ε)", self.p_box)
        self.readings: dict[str, QComboBox] = {}
        for field, choices in READING_CHOICES.items():
            box = QComboBox()
            for text, value in choices:
                box.addItem(text, value)
            self.readings[field] = box
            form1.addRow(READING_LABELS[field], box)
        form1.addRow(
            hint(
                "Step 1: Sⱼ is ε-close to Sᵢ when |yᵢ − yⱼ| < ε; g(Sᵢ) counts the ε-close objects "
                "(Sᵢ too) and r(Sᵢ) is the distance to the farthest of them. Step 2: the queue "
                "by r ↑ (1/r ↓), equal r by reading T. Step 4: L = the objects of D whose sphere "
                "holds Sᵢ with g > 1; |L| = 1 removes Sᵢ to R (5a), |L| > 1 blocks Sᵢ and lowers "
                "the counters of L (5b). Step 7: R — selected (removed), D = E₀ \\ R — the "
                "reduced sample.",
                "note",
            )
        )
        columns.addWidget(steps, 1)
        self.content.addLayout(columns)
        self.content.addStretch(1)

        for box in (
            self.normalizer_box,
            self.metric_box,
            *self.type_boxes.values(),
            self.features,
            *self.readings.values(),
        ):
            box.currentIndexChanged.connect(self._edited)
        self.decimals.valueChanged.connect(self._edited)
        self.p_box.valueChanged.connect(self._edited)
        self.normalizer_params.changed.connect(self._edited)
        self.metric_params.changed.connect(self._edited)
        self.literal_button.clicked.connect(lambda: self.apply_preset(PresetName.LITERAL))
        self.reset_button.clicked.connect(self.reset)
        state.configChanged.connect(self._external)
        state.datasetChanged.connect(lambda _: self._refresh(self.state.config))
        self.show_config(state.config)

    # ------------------------------------------------------------------ configuration → editors

    def show_config(self, config: ExperimentConfig) -> None:
        """Put ``config`` into the editors and the shared state."""
        self._loading = True
        try:
            normalizer = config.preprocessing.normalizer
            self._select(self.normalizer_box, NORMALIZERS.info(normalizer.name).name)
            self.normalizer_params.set_plugin(NORMALIZERS, normalizer.name, dict(normalizer.params))
            metric = config.distance.metric
            if metric.name.lower() == AUTO_METRIC:
                self._select(self.metric_box, AUTO_METRIC)
                self.metric_params.clear()
            else:
                self._select(self.metric_box, METRICS.info(metric.name).name)
                self.metric_params.set_plugin(METRICS, metric.name, dict(metric.params))
            for kind, box in self.type_boxes.items():
                self._select(
                    box, METRICS.info(config.distance.type_metrics.for_type(kind.value).name).name
                )
            features = config.distance.features
            self._select(self.features, features if isinstance(features, str) else "auto")
            self.decimals.setValue(config.distance.decimals)
            self.p_box.setValue(config.p)
            readings = config.eps_cis.readings
            for field, box in self.readings.items():
                self._select(box, getattr(readings, field))
        finally:
            self._loading = False
        self.state.set_config(config)
        self._refresh(config)

    @staticmethod
    def _select(box: QComboBox, value: object) -> None:
        index = box.findData(value)
        if index >= 0:
            box.setCurrentIndex(index)

    def _external(self, config: ExperimentConfig) -> None:
        if config != self.current():
            self.show_config(config)
        else:
            self._refresh(config)

    # ------------------------------------------------------------------ editors → configuration

    def current(self) -> ExperimentConfig:
        """The configuration the editors describe (the rest from the shared state).

        Raises:
            ValueError: A parameter cannot be read (a list of numbers holds something else).
        """
        base = self.state.config
        metric = str(self.metric_box.currentData())
        params = {} if metric == AUTO_METRIC else self.metric_params.values()
        readings = ReadingsConfig(
            **{field: box.currentData() for field, box in self.readings.items()}
        )
        explicit = base.distance.features
        chosen_features = self.features.currentData()
        features = (
            explicit
            if not isinstance(explicit, str) and chosen_features == "auto"
            else chosen_features
        )
        return base.model_copy(
            update={
                "preprocessing": PreprocessingConfig(
                    normalizer=PluginSpec(
                        name=str(self.normalizer_box.currentData()),
                        params=self.normalizer_params.values(),
                    )
                ),
                "distance": DistanceConfig(
                    metric=PluginSpec(name=metric, params=params),
                    type_metrics=self._type_metrics(base),
                    features=features,
                    decimals=self.decimals.value(),
                ),
                "eps_cis": EpsCISConfig(
                    p=self.p_box.value(),
                    readings=readings,
                    decrement=base.eps_cis.decrement,
                ),
            }
        )

    def _type_metrics(self, base: ExperimentConfig) -> TypeMetricsConfig:
        """The metric of each dataset type; one kept from ``base`` keeps its parameters."""
        chosen: dict[str, PluginSpec] = {}
        for kind, box in self.type_boxes.items():
            name = str(box.currentData())
            before = base.distance.type_metrics.for_type(kind.value)
            same = METRICS.info(before.name).name == name
            chosen[kind.value] = PluginSpec(name=name, params=before.params if same else {})
        return TypeMetricsConfig(**chosen)

    def _edited(self) -> None:
        if self._loading:
            return
        sender = self.sender()
        if sender is self.normalizer_box:
            self.normalizer_params.set_plugin(
                NORMALIZERS, str(self.normalizer_box.currentData()), {}
            )
        elif sender is self.metric_box:
            metric = str(self.metric_box.currentData())
            if metric == AUTO_METRIC:
                self.metric_params.clear()
            else:
                self.metric_params.set_plugin(METRICS, metric, {})
        try:
            config = self.current()
        except (EpsCISError, ValueError) as error:
            self.report("Invalid setting", str(error))
            return
        self.state.set_config(config)
        self._refresh(config)

    # ------------------------------------------------------------------ flags and notes

    @staticmethod
    def _flag(widget: QWidget, value: bool) -> None:
        if widget.property("flagged") != value:
            widget.setProperty("flagged", value)
            restyle(widget)

    def _refresh(self, config: ExperimentConfig) -> None:
        chosen = matching_preset(config)
        notes = reading_notes(config)
        self.preset_badge.setText(chosen.value if chosen else "custom ⚠")
        self.preset_badge.setObjectName("badge" if chosen else "warningBadge")
        restyle(self.preset_badge)
        self.normalizer_note.setText(NORMALIZERS.info(config.preprocessing.normalizer.name).summary)
        dataset = self.state.dataset
        note, problem = self._metric_texts(config, dataset)
        self.metric_note.setText(note)
        self._mark_metrics(dataset)
        automatic = config.distance.metric.name.lower() == AUTO_METRIC
        for box in self.type_boxes.values():
            self.form0.setRowVisible(box, automatic)
        for field, box in self.readings.items():
            literal = READING_CHOICES[field][0][1]
            flagged = box.currentData() != literal
            self._flag(box, flagged)
            box.setToolTip(
                "⚠ not the literal reading of the text" if flagged else "the literal reading"
            )
        messages = []
        if notes:
            messages.append(
                "⚠ Not the literal reading: " + "; ".join(note.statement for note in notes)
            )
        if problem:
            messages.append(f"⚠ {problem}")
        self.warning.set_text("\n".join(messages))

    @staticmethod
    def _metric_texts(config: ExperimentConfig, dataset: Dataset | None) -> tuple[str, str]:
        """(the note under the metric, a ⚠ text or ``""``) of ``config`` on ``dataset``."""
        metric = config.distance.metric
        automatic = metric.name.lower() == AUTO_METRIC
        if dataset is None:
            if automatic:
                return (
                    "the metric of the dataset type: "
                    + " · ".join(
                        f"{kind.value} → {config.distance.type_metrics.for_type(kind.value).name}"
                        for kind in DatasetType
                    ),
                    "",
                )
            return METRICS.info(metric.name).summary, ""
        spec = metric_for(config, dataset)
        summary = METRICS.info(spec.name).summary
        kind = dataset.dataset_type
        if automatic:
            summary = f"{dataset.name} is a {kind.value} dataset → {spec.name}: {summary}"
        fit = fit_of(spec.name, kind)
        domain = domain_of(spec.name)
        if fit == "unsuited":
            return summary, f"{spec.name} needs {domain} features; {dataset.name} has none"
        if fit == "partial":
            return summary, f"{spec.name} sees only the {domain} features of {dataset.name}"
        return summary, ""

    def _mark_metrics(self, dataset: Dataset | None) -> None:
        """Disable the metrics that are not defined on the dataset's features."""
        model = self.metric_box.model()
        if not isinstance(model, QStandardItemModel):  # pragma: no cover - Qt's default model
            return
        for row in range(self.metric_box.count()):
            name = str(self.metric_box.itemData(row))
            if name == AUTO_METRIC:
                continue
            fit = fit_of(name, dataset.dataset_type) if dataset is not None else "suited"
            item = model.item(row)
            item.setEnabled(fit != "unsuited")
            reason = {
                "suited": "",
                "partial": f" — sees only the {domain_of(name)} features of this dataset",
                "unsuited": f" — not defined here: the dataset has no {domain_of(name)} features",
            }[fit]
            item.setToolTip(METRICS.info(name).summary + reason)

    # ------------------------------------------------------------------ presets and files

    def apply_preset(self, name: PresetName | str) -> None:
        """Apply the p and the readings of a preset (Step 0 and the dataset stay)."""
        found = preset(name).eps_cis
        self.show_config(self.current().model_copy(update={"eps_cis": found}))

    def reset(self) -> None:
        """Every setting back to the defaults; the dataset section stays."""
        self.show_config(ExperimentConfig(dataset=self.state.config.dataset))

    def choose_open(self) -> Path | None:
        """Ask for a configuration file to open."""
        path, _ = QFileDialog.getOpenFileName(self, "Open a configuration", "", CONFIG_FILTER)
        return Path(path) if path else None

    def open(self, path: Path) -> ExperimentConfig | None:
        """Load a configuration file into the editors; ``None`` (reported) on failure."""
        try:
            config = load_config(path)
        except EpsCISError as error:
            self.report("Cannot load the configuration", str(error))
            return None
        self.show_config(config)
        return config

    def choose_save(self) -> None:
        """Ask where to save the configuration and save it."""
        path, _ = QFileDialog.getSaveFileName(
            self, "Save the configuration", "eps-cis.yaml", CONFIG_FILTER
        )
        if path:
            self.save(Path(path))

    def save(self, path: Path) -> bool:
        """Write the configuration on show to ``path`` (overwriting it)."""
        try:
            save_config(self.current(), path, overwrite=True)
        except (EpsCISError, ValueError) as error:
            self.report("Cannot save the configuration", str(error))
            return False
        return True
