"""The experiment runner: configuration → dataset → Step 0 → ε-CIS → result.

The CLI, the GUI, the analyses, the evaluation and the validation all run ε-CIS through
:func:`run_experiment`, so they cannot disagree. The dataset comes from the configuration (or is
given); Step 0 uses the configuration's normalizer and the metric of the dataset type (``auto``,
ADR-013); ε, Step 1 and Steps 2–7 use its divisor p and readings.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

from eps_cis.config.models import AUTO_METRIC, DatasetConfig, ExperimentConfig, PluginSpec
from eps_cis.config.presets import ReadingNote, matching_preset, reading_notes
from eps_cis.core.algorithm import EpsCISResult, run_steps
from eps_cis.core.cases import CaseResult, detect_cases
from eps_cis.core.characteristics import compute_characteristics
from eps_cis.core.distances import Distances, compute_distances
from eps_cis.core.mapping import Map2D, classical_mds
from eps_cis.data.catalog import resolve_dataset
from eps_cis.data.loaders import LoadOptions
from eps_cis.data.schema import Dataset
from eps_cis.errors import AlgorithmUndefinedError, ConfigError

logger = logging.getLogger(__name__)


def load_options(config: DatasetConfig) -> LoadOptions:
    """The loader options of a dataset configuration."""
    return LoadOptions(
        format=config.format,
        target=config.target,
        class_as_feature=config.class_as_feature,
        sheet=config.sheet,
        class_column=config.class_column,
        id_column=config.id_column,
        feature_types=config.feature_types,
    )


def dataset_from_config(config: DatasetConfig, base_dir: Path | None = None) -> Dataset:
    """The dataset a configuration names: the default, a folder id, ``builtin:…`` or a path.

    A relative path is taken against ``base_dir`` (the configuration file's folder) when the file
    exists there.

    Raises:
        DatasetError: The dataset cannot be found or read.
    """
    source: str | None = config.path
    if source is not None and base_dir is not None:
        candidate = base_dir / source
        if candidate.is_file():
            source = str(candidate)
    return resolve_dataset(source, start=base_dir, options=load_options(config))


def metric_for(config: ExperimentConfig, dataset: Dataset) -> PluginSpec:
    """The metric of a run: the configured one, or the dataset type's for ``auto`` (ADR-013)."""
    if config.distance.metric.name.lower() == AUTO_METRIC:
        return config.distance.type_metrics.for_type(dataset.dataset_type.value)
    return config.distance.metric


def metric_label(config: ExperimentConfig, dataset: Dataset) -> str:
    """``zhuravlev (auto · heterogeneous dataset)`` or the configured metric's name."""
    spec = metric_for(config, dataset)
    if config.distance.metric.name.lower() == AUTO_METRIC:
        return f"{spec.name} (auto · {dataset.dataset_type.value} dataset)"
    return spec.name


def step0(config: ExperimentConfig, dataset: Dataset) -> Distances:
    """Step 0 of a configuration on a dataset: the normalizer and the metric on its features.

    Raises:
        ConfigError: An unknown feature in an explicit feature selection, or bad parameters.
    """
    spec = metric_for(config, dataset)
    features = config.distance.features
    selection: object = features
    if isinstance(features, tuple):
        unknown = [name for name in features if name not in dataset.feature_names]
        if unknown:
            raise ConfigError(f"unknown features in distance.features: {', '.join(unknown)}")
        selection = [dataset.feature_names.index(name) for name in features]
    return compute_distances(
        dataset.X,
        dataset.quantitative,
        normalizer=config.preprocessing.normalizer.name,
        normalizer_params=config.preprocessing.normalizer.params,
        metric=spec.name,
        metric_params=spec.params,
        features=selection,  # type: ignore[arg-type]
        decimals=config.distance.decimals,
        names=dataset.feature_names,
    )


@dataclass(frozen=True, eq=False)
class ExperimentResult:
    """One run of ε-CIS: its configuration, dataset, Step 0 and result."""

    config: ExperimentConfig
    dataset: Dataset
    distances: Distances
    result: EpsCISResult
    metric: str = field(default="")
    """``zhuravlev (auto · heterogeneous dataset)``."""

    @property
    def notes(self) -> tuple[ReadingNote, ...]:
        """The non-literal readings (⚠)."""
        return reading_notes(self.config)

    @property
    def preset(self) -> str:
        """``literal`` or ``custom``."""
        found = matching_preset(self.config)
        return found.value if found else "custom"

    @cached_property
    def cases(self) -> tuple[CaseResult, ...]:
        """The 18 cases of the run."""
        return detect_cases(self.result)

    @cached_property
    def map(self) -> Map2D:
        """The 2-D map (classical MDS of ρ, oriented by y)."""
        return classical_mds(self.distances.matrix, self.dataset.y)

    @property
    def selected_dataset(self) -> Dataset:
        """R — the selected (removed) objects as a dataset."""
        return self.dataset.subset(self.result.selected, name=f"{self.dataset.name} · R")

    @property
    def reduced_dataset(self) -> Dataset:
        r"""D = E₀ \ R — the reduced sample as a dataset."""
        return self.dataset.subset(self.result.reduced, name=f"{self.dataset.name} · D")


def run_experiment(
    config: ExperimentConfig | None = None,
    *,
    dataset: Dataset | None = None,
    base_dir: Path | None = None,
) -> ExperimentResult:
    """Run ε-CIS as a configuration describes it.

    Args:
        config: The configuration; the literal defaults when ``None``.
        dataset: The dataset; the configuration's when ``None``.
        base_dir: The folder relative dataset paths are taken against.

    Raises:
        DatasetError: The dataset cannot be loaded.
        ConfigError: Invalid components or parameters, or p is not an integer ≥ 2.
        AlgorithmUndefinedError: ε ≤ 0, or fewer than two objects.
    """
    chosen = config or ExperimentConfig()
    data = dataset if dataset is not None else dataset_from_config(chosen.dataset, base_dir)
    if data.m < 2:
        raise AlgorithmUndefinedError(f"{data.name}: ε-CIS needs at least two objects")
    distances = step0(chosen, data)
    characteristics = compute_characteristics(
        distances.matrix,
        data.y,
        p=chosen.p,
        readings=chosen.readings,
        decimals=chosen.distance.decimals,
    )
    result = run_steps(
        characteristics, distances.matrix, chosen.readings, decrement=chosen.eps_cis.decrement
    )
    logger.info(
        "ε-CIS run",
        extra={
            "dataset": data.name,
            "m": data.m,
            "p": chosen.p,
            "reading": chosen.readings.code,
            "selected": int(result.selected.size),
            "reduced": int(result.reduced.size),
        },
    )
    return ExperimentResult(chosen, data, distances, result, metric_label(chosen, data))
