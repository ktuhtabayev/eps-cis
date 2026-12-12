"""Step 0 — from the feature values to the distance matrix ρ(Sᵢ, Sⱼ).

The definition names the metric by the scale of the data — «метрика Журавлёва (для разнотипных
данных) или евклидова метрика (для количественных признаков)» — and the six-object example rescales
the quantitative features to [0, 1] first. Step 0 is a pipeline of three exchangeable parts: the
feature selection, a normalizer (:mod:`.normalizers`) and a metric (:mod:`.metrics`). Its result,
:class:`Distances`, is everything Steps 1–7 need besides the target.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from eps_cis.core.arrays import BoolArray, FloatArray, IntArray, as_float_matrix, readonly
from eps_cis.core.metrics import METRICS, round_distances, traits_of, zhuravlev
from eps_cis.core.normalizers import NORMALIZERS, Scaling
from eps_cis.errors import ConfigError

logger = logging.getLogger(__name__)

FeatureSelection = Literal["auto", "all", "quantitative", "nominal"] | Sequence[int]
"""Which features the metric sees: ``auto`` (the metric's domain), ``all`` (I ∪ J),
``quantitative`` (I), ``nominal`` (J) or explicit 0-based feature indices."""

Kind = Literal["quantitative", "nominal", "heterogeneous"]
"""The type of a dataset, from its features."""

TYPE_METRICS: Mapping[str, str] = {
    "heterogeneous": "zhuravlev",
    "quantitative": "euclidean",
    "nominal": "hamming",
}
"""The metric of ``distance.metric: auto`` for each dataset type (ADR-013)."""


def kind_of(quantitative: BoolArray) -> Kind:
    """The dataset type from the mask of set I: all quantitative, all nominal or both."""
    mask = np.asarray(quantitative, dtype=bool)
    if mask.all():
        return "quantitative"
    if not mask.any():
        return "nominal"
    return "heterogeneous"


def auto_metric(quantitative: BoolArray, choices: Mapping[str, str] | None = None) -> str:
    """Step 0 — the metric the dataset type calls for (``distance.metric: auto``, ADR-013)."""
    return (choices or TYPE_METRICS)[kind_of(quantitative)]


@dataclass(frozen=True, eq=False)
class Distances:
    """The result of Step 0."""

    matrix: FloatArray
    """ρ(Sᵢ, Sⱼ), shape (m, m), symmetric, zero diagonal, rounded to :attr:`decimals`."""
    unified: FloatArray
    """The unified values x′ of all features, shape (m, n) — *Normalized Dataset*."""
    scaling: Scaling
    """The fitted unification (min and max per feature for min–max)."""
    metric: str
    """Registry name of the metric."""
    features: IntArray
    """0-based indices of the features the metric used."""
    decimals: int
    """Rounding of the distances."""
    quantitative_part: FloatArray | None = None
    """ρ_I = Σ_{j∈I} |x′ⱼ − y′ⱼ| (Zhuravlev metric only)."""
    nominal_part: FloatArray | None = None
    """ρ_J = Σ_{j∈J} [xⱼ ≠ yⱼ] (Zhuravlev metric only)."""
    metric_params: Any = None
    """What the metric receives: its validated parameters or what its fit step returned."""

    def __post_init__(self) -> None:
        """Freeze the arrays."""
        for value in (self.matrix, self.unified, self.features):
            readonly(value)
        for part in (self.quantitative_part, self.nominal_part):
            if part is not None:
                readonly(part)

    @property
    def m(self) -> int:
        """Number of objects."""
        return int(self.matrix.shape[0])


def select_features(
    quantitative: BoolArray,
    selection: FeatureSelection = "auto",
    *,
    domain: str = "any",
    names: Sequence[str] | None = None,
    metric: str = "metric",
) -> IntArray:
    """Step 0 — the 0-based indices of the features the metric sees.

    Raises:
        ConfigError: The selection is empty, names an unknown feature, or holds features outside
            the metric's domain.
    """
    mask = np.asarray(quantitative, dtype=bool)
    n = mask.size
    labels = list(names) if names is not None else [f"x{j + 1}" for j in range(n)]
    if isinstance(selection, str):
        chosen = domain if selection == "auto" else selection
        if chosen in ("any", "all"):
            index = np.arange(n)
        elif chosen == "quantitative":
            index = np.flatnonzero(mask)
        elif chosen == "nominal":
            index = np.flatnonzero(~mask)
        else:
            raise ConfigError(f"unknown feature selection {selection!r}")
    else:
        index = np.asarray(list(selection), dtype=np.int64)
        bad = [int(j) for j in index if not 0 <= j < n]
        if bad:
            raise ConfigError(f"feature indices {bad} are out of range (the dataset has {n})")
        if len(set(index.tolist())) != index.size:
            raise ConfigError("the feature selection repeats a feature")
    if index.size == 0:
        raise ConfigError(
            f"{metric}: the feature selection {selection!r} is empty for this dataset"
        )
    if domain == "quantitative" and not mask[index].all():
        wrong = ", ".join(labels[j] for j in index if not mask[j])
        raise ConfigError(
            f"{metric} is defined on quantitative features only; the selection holds the nominal "
            f"features {wrong} (select 'quantitative' or 'auto')"
        )
    if domain == "nominal" and mask[index].any():
        wrong = ", ".join(labels[j] for j in index if mask[j])
        raise ConfigError(
            f"{metric} is defined on nominal features only; the selection holds the quantitative "
            f"features {wrong} (select 'nominal' or 'auto')"
        )
    return index.astype(np.int64)


def zhuravlev_parts(
    Z: FloatArray, quantitative: BoolArray, decimals: int
) -> tuple[FloatArray, FloatArray]:
    """Step 0 — ρ_I and ρ_J of the Zhuravlev metric (the lower tables of *Zhuravlev Distances*)."""
    mask = np.asarray(quantitative, dtype=bool)
    m = Z.shape[0]
    part_i = zhuravlev(Z[:, mask], Z[:, mask], mask[mask], decimals, None) if mask.any() else None
    part_j = (
        zhuravlev(Z[:, ~mask], Z[:, ~mask], mask[~mask], decimals, None) if (~mask).any() else None
    )
    return (
        part_i if part_i is not None else np.zeros((m, m)),
        part_j if part_j is not None else np.zeros((m, m)),
    )


def compute_distances(
    X: FloatArray,
    quantitative: BoolArray,
    *,
    normalizer: str = "minmax",
    normalizer_params: Mapping[str, object] | None = None,
    metric: str = "auto",
    metric_params: Mapping[str, object] | None = None,
    features: FeatureSelection = "auto",
    decimals: int = 10,
    names: Sequence[str] | None = None,
) -> Distances:
    """Step 0: scale unification on the objects run, then the metric on the selected features.

    Args:
        X: Feature values, shape (m, n); nominal columns hold category codes; never the target.
        quantitative: Mask of set I.
        normalizer: Registry name in :data:`~eps_cis.core.normalizers.NORMALIZERS`.
        normalizer_params: The normalizer's parameters.
        metric: Registry name in :data:`~eps_cis.core.metrics.METRICS`, or ``auto`` — the metric
            of the dataset type (:func:`auto_metric`).
        metric_params: The metric's parameters.
        features: The features the metric sees (:data:`FeatureSelection`).
        decimals: Rounding of the distances (10 in the six-object example).
        names: Feature names for messages.

    Raises:
        RegistryError: Unknown normalizer or metric.
        ConfigError: Invalid parameters or feature selection.
    """
    values = as_float_matrix(X)
    mask = np.asarray(quantitative, dtype=bool)
    if mask.size != values.shape[1]:
        raise ConfigError(f"{mask.size} feature types for {values.shape[1]} features")
    scaling = NORMALIZERS.get(normalizer)(
        values, mask, NORMALIZERS.make_params(normalizer, normalizer_params)
    )
    unified = scaling.transform(values)

    info = METRICS.info(auto_metric(mask) if metric == "auto" else metric)
    declared = traits_of(info.obj)
    index = select_features(mask, features, domain=declared.domain, names=names, metric=info.name)
    sub_mask = mask[index]
    params: Any = METRICS.make_params(info.name, metric_params)
    if declared.check is not None:
        declared.check(sub_mask, params)
    Z = unified[:, index]
    if declared.fit is not None:
        params = declared.fit(Z, sub_mask, params)
    matrix = np.array(info.obj(Z, Z, sub_mask, decimals, params), dtype=np.float64)
    np.fill_diagonal(matrix, 0.0)  # an object is at distance 0 from itself
    if not np.array_equal(matrix, matrix.T):  # a symmetric matrix is never rounded twice
        matrix = round_distances((matrix + matrix.T) / 2.0, decimals)

    parts: tuple[FloatArray | None, FloatArray | None] = (None, None)
    if info.name == "zhuravlev":
        parts = zhuravlev_parts(Z, sub_mask, decimals)
    logger.debug(
        "Step 0 computed",
        extra={"m": values.shape[0], "metric": info.name, "normalizer": scaling.normalizer},
    )
    return Distances(
        matrix=matrix,
        unified=unified,
        scaling=scaling,
        metric=info.name,
        features=index,
        decimals=decimals,
        quantitative_part=parts[0],
        nominal_part=parts[1],
        metric_params=params,
    )


def cross_distances(distances: Distances, X: FloatArray) -> FloatArray:
    """Step 0 for objects outside the objects run: ρ from them to S₁ … Sₘ.

    The other objects (a held-out fold) are unified with the constants of the objects run — their
    values may fall outside [0, 1] — and measured with the metric's statistics of the objects run
    (ADR-028).

    Returns:
        Shape (k, m): row i holds the distances from the i-th object to S₁ … Sₘ.

    Raises:
        ValueError: ``X`` has another number of features.
    """
    index = distances.features
    Z = distances.scaling.transform(X)[:, index]
    reference = distances.unified[:, index]
    mask = distances.scaling.quantitative[index]
    metric = METRICS.info(distances.metric).obj
    return np.array(
        metric(Z, reference, mask, distances.decimals, distances.metric_params), dtype=np.float64
    )
