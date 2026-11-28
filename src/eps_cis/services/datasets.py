"""Dataset summaries: what every dataset of the folder holds for the regression set-up.

One row per dataset — m, n, |I| and |J| after the set-up, the target with its range, the dataset
type and the metric ``auto`` chooses — for ``eps-cis data``, the GUI and the article's dataset
table. The checks of the folder (same data in both files, conventions, targets) are the
catalogue's (:meth:`~eps_cis.data.catalog.DatasetCatalog.check`).
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from eps_cis.config.models import ExperimentConfig
from eps_cis.data.catalog import CatalogEntry, project_catalog
from eps_cis.data.loaders import LoadOptions
from eps_cis.data.schema import Dataset
from eps_cis.services.experiment import metric_for


@dataclass(frozen=True)
class DatasetSummary:
    """One dataset as the regression set-up sees it."""

    id: str
    """``penguins-333`` (``default`` for the default dataset)."""
    name: str
    """``Penguins (333, 6, 3)``."""
    folder: str
    """``Heterogeneous/Penguins`` — the type folder and the family."""
    m: int
    """Objects."""
    n: int
    """Features after the set-up (the target out, the class in)."""
    quantitative: int
    """|I|."""
    nominal: int
    """|J|."""
    target: str
    """``5 body_mass_g (body mass, g)``."""
    target_number: int
    """The target's 1-based feature number in the file."""
    y_min: float
    y_max: float
    y_mean: float
    kind: str
    """``heterogeneous`` — the dataset type after the set-up."""
    metric: str
    """The metric of ``distance.metric: auto`` (or the configured one)."""

    @property
    def y_range(self) -> str:
        """``2700 – 6300``."""
        return f"{self.y_min:g} – {self.y_max:g}"


def summarize(
    dataset: Dataset, *, id: str = "", folder: str = "", config: ExperimentConfig | None = None
) -> DatasetSummary:
    """The summary of one dataset."""
    chosen = config or ExperimentConfig()
    number = dataset.origin.target + 1 if dataset.origin is not None else 0
    details = ", ".join(part for part in (dataset.target_label, dataset.target_unit) if part)
    target = f"{number} {dataset.target_name}" if number else dataset.target_name
    if details:
        target += f" ({details})"
    return DatasetSummary(
        id=id or dataset.name,
        name=dataset.name,
        folder=folder,
        m=dataset.m,
        n=dataset.n,
        quantitative=int(dataset.quantitative.sum()),
        nominal=int(dataset.nominal.sum()),
        target=target,
        target_number=number,
        y_min=float(dataset.y.min()),
        y_max=float(dataset.y.max()),
        y_mean=float(dataset.y.mean()),
        kind=dataset.dataset_type.value,
        metric=metric_for(chosen, dataset).name,
    )


def summarize_entry(entry: CatalogEntry, config: ExperimentConfig | None = None) -> DatasetSummary:
    """The summary of a dataset of the folder."""
    chosen = config or ExperimentConfig()
    options = LoadOptions(class_as_feature=chosen.dataset.class_as_feature)
    folder = f"{entry.kind.folder}/{entry.family}" if entry.kind else ""
    return summarize(entry.load(options), id=entry.id, folder=folder, config=chosen)


def folder_summaries(
    start: Path | None = None,
    config: ExperimentConfig | None = None,
    *,
    ids: Iterable[str] | None = None,
) -> list[DatasetSummary]:
    """The summaries of the datasets of the project's folder (all, or the given ids)."""
    catalog = project_catalog(start)
    if catalog is None:
        return []
    wanted = set(ids) if ids is not None else None
    return [
        summarize_entry(entry, config) for entry in catalog if wanted is None or entry.id in wanted
    ]
