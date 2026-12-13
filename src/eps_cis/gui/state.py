"""The application state shared by the pages: dataset, configuration, run and analyses.

The analyses are the comparison of the 16 readings, the sweep over p and the evaluation of R and D
as training samples. Pages change the state and listen to its signals; nothing else connects them.
"""

from __future__ import annotations

from PySide6.QtCore import QObject, Signal

from eps_cis.config.models import ExperimentConfig
from eps_cis.data.schema import Dataset
from eps_cis.services.analysis import ReadingRun, Sweep
from eps_cis.services.evaluation import Evaluation
from eps_cis.services.experiment import ExperimentResult


class AppState(QObject):
    """Dataset → configuration → run → analyses, with a signal for each change."""

    datasetChanged = Signal(object)
    """The new :class:`~eps_cis.data.schema.Dataset` (or ``None``)."""
    configChanged = Signal(object)
    """The new :class:`~eps_cis.config.models.ExperimentConfig`."""
    resultChanged = Signal(object)
    """The new :class:`~eps_cis.services.experiment.ExperimentResult` (or ``None``)."""
    analysisChanged = Signal()
    """The readings comparison or the sweep over p changed."""
    evaluationChanged = Signal()
    """The evaluation of R and D as training samples changed."""

    def __init__(self, parent: QObject | None = None) -> None:
        """Start with no dataset and the literal configuration."""
        super().__init__(parent)
        self.dataset: Dataset | None = None
        self.config = ExperimentConfig()
        self.result: ExperimentResult | None = None
        self.readings: tuple[ReadingRun, ...] | None = None
        self.sweep: Sweep | None = None
        self.evaluation: Evaluation | None = None
        self.saved_run: str | None = None

    def set_dataset(self, dataset: Dataset | None) -> None:
        """Replace the dataset; the run and the analyses of the previous one are dropped."""
        self.dataset = dataset
        self.datasetChanged.emit(dataset)
        self.clear_result()

    def set_config(self, config: ExperimentConfig) -> None:
        """Replace the configuration (the run stays until the next one)."""
        if config == self.config:
            return
        self.config = config
        self.configChanged.emit(config)

    def set_result(self, result: ExperimentResult | None, saved: str | None = None) -> None:
        """Replace the run."""
        self.result = result
        self.saved_run = saved
        self.resultChanged.emit(result)

    def set_readings(self, runs: tuple[ReadingRun, ...] | None) -> None:
        """Replace the comparison of the readings."""
        self.readings = runs
        self.analysisChanged.emit()

    def set_sweep(self, sweep: Sweep | None) -> None:
        """Replace the sweep over p."""
        self.sweep = sweep
        self.analysisChanged.emit()

    def set_evaluation(self, evaluation: Evaluation | None) -> None:
        """Replace the evaluation of R and D as training samples."""
        self.evaluation = evaluation
        self.evaluationChanged.emit()

    def clear_result(self) -> None:
        """Drop the run and the analyses."""
        self.set_result(None)
        self.readings = None
        self.sweep = None
        self.analysisChanged.emit()
        self.set_evaluation(None)
