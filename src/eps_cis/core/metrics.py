"""Step 0 — metrics: the distance ρ(Sᵢ, Sⱼ) between two objects.

A metric computes the distances between the rows of two matrices of unified values restricted to
the selected features, rounded to ``decimals`` so that mathematically equal distances tie exactly
(ADR-010): r(Sᵢ), the queue and L depend on exact ties.

Registry :data:`METRICS`:

``zhuravlev``
    ρ = Σ_{j∈I} |x′ⱼ − y′ⱼ| + Σ_{j∈J} [xⱼ ≠ yⱼ] — the statement's metric for heterogeneous data;
``weighted-zhuravlev``, ``heom``, ``gower``
    further heterogeneous metrics;
``manhattan``, ``euclidean``, ``chebyshev``, ``minkowski``, ``canberra``, ``cosine``,
``mahalanobis``
    on quantitative features (set I) — ``euclidean`` is the statement's metric for them;
``hamming``
    on nominal features (set J).

What ε-CIS must know about a metric besides its distance function is declared with
:func:`traits`: the feature types it is defined on, a *fit step* that estimates its statistics on
the objects run, and a check of its parameters. No metric sees the target y: it enters ε-CIS only
through ε, g and r.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal, Protocol, TypeVar

import numpy as np
from pydantic import Field, field_validator
from pydantic.dataclasses import dataclass as params_dataclass

from eps_cis.core.arrays import BoolArray, FloatArray, readonly
from eps_cis.core.registry import PARAMS_CONFIG, Registry
from eps_cis.errors import ConfigError


class Metric(Protocol):
    """Distances between the rows of ``A`` and the rows of ``B``."""

    def __call__(
        self, A: FloatArray, B: FloatArray, quantitative: BoolArray, decimals: int, params: Any, /
    ) -> FloatArray:
        """The (len(A), len(B)) matrix of distances, rounded to ``decimals``.

        Args:
            A: Unified values of the objects measured (columns = the selected features).
            B: Unified values of the reference objects (same columns).
            quantitative: Which columns belong to set I.
            decimals: Rounding of the distances.
            params: The validated parameters (``None`` if none), or what the fit step returned.
        """
        ...


class MetricFit(Protocol):
    """Fit step of a metric: its statistics over the objects run."""

    def __call__(self, Z: FloatArray, quantitative: BoolArray, params: Any, /) -> Any:
        """What the metric then receives as ``params``."""
        ...


class MetricCheck(Protocol):
    """Check of a metric's parameters against the selected features."""

    def __call__(self, quantitative: BoolArray, params: Any, /) -> None:
        """Raise ``ConfigError`` if ``params`` do not fit the selected features."""
        ...


Domain = Literal["any", "quantitative", "nominal"]
"""The feature types a metric is defined on."""


@dataclass(frozen=True)
class MetricTraits:
    """What ε-CIS must know about a metric besides its distance function (ADR-012)."""

    domain: Domain = "any"
    """``quantitative``: set I only; ``nominal``: set J only; ``any``: heterogeneous."""
    fit: MetricFit | None = None
    """Estimates statistics on the objects run; ``None`` if the metric has none."""
    check: MetricCheck | None = None
    """Checks the parameters against the selected features."""


METRICS: Registry[Metric] = Registry("metrics")
"""Distance functions by name."""

_TRAITS = "_eps_cis_metric_traits"
_M = TypeVar("_M")


def traits(
    *, domain: Domain = "any", fit: MetricFit | None = None, check: MetricCheck | None = None
) -> Callable[[_M], _M]:
    """Declare a metric's traits; put it below ``@METRICS.register``."""

    def decorate(metric: _M) -> _M:
        setattr(metric, _TRAITS, MetricTraits(domain, fit, check))
        return metric

    return decorate


def traits_of(metric: Metric) -> MetricTraits:
    """The declared traits of ``metric`` (heterogeneous, no fit step, when none are declared)."""
    found = getattr(metric, _TRAITS, None)
    return found if isinstance(found, MetricTraits) else MetricTraits()


def round_distances(values: FloatArray, decimals: int) -> FloatArray:
    """Distances rounded to ``decimals`` (ADR-010)."""
    return np.round(values, decimals)


def _zeros(A: FloatArray, B: FloatArray) -> FloatArray:
    return np.zeros((A.shape[0], B.shape[0]))


def _differences(A: FloatArray, B: FloatArray, j: int) -> FloatArray:
    return np.abs(A[:, j, None] - B[None, :, j])


# ---------------------------------------------------------------- the Zhuravlev metric


@METRICS.register(
    "zhuravlev",
    aliases=("zhuravlyov", "juravlev"),  # other transliterations of Журавлёв (ADR-011)
    summary="ρ = Σ_{j∈I} |x′ⱼ − y′ⱼ| + Σ_{j∈J} [xⱼ ≠ yⱼ] (heterogeneous data)",
)
def zhuravlev(
    A: FloatArray, B: FloatArray, quantitative: BoolArray, decimals: int, params: Any = None, /
) -> FloatArray:
    """Step 0 — the Zhuravlev metric the problem statement names for heterogeneous data.

    ρ(x, y) = ρ_I + ρ_J = Σ_{j∈I} |x′ⱼ − y′ⱼ| + Σ_{j∈J} [xⱼ ≠ yⱼ], x′ the unified values. As on
    *Zhuravlev Distances*, the quantitative part is rounded first and then the sum; the terms are
    added feature by feature, so equal inputs give bit-identical distances.
    """
    del params
    quantitative_part = _zeros(A, B)
    nominal_part = _zeros(A, B)
    for j in range(A.shape[1]):
        if quantitative[j]:
            quantitative_part += _differences(A, B, j)
        else:
            nominal_part += A[:, j, None] != B[None, :, j]
    return round_distances(round_distances(quantitative_part, decimals) + nominal_part, decimals)


@params_dataclass(frozen=True, config=PARAMS_CONFIG)
class WeightedZhuravlevParams:
    """Parameters of the ``weighted-zhuravlev`` metric."""

    quantitative_weight: float = Field(default=1.0, ge=0.0)
    """Weight of every quantitative feature (set I)."""
    nominal_weight: float = Field(default=1.0, ge=0.0)
    """Weight of every nominal feature (set J)."""
    feature_weights: tuple[float, ...] = ()
    """One more weight per selected feature, in feature order (empty: every weight 1)."""

    @field_validator("feature_weights")
    @classmethod
    def _not_negative(cls, values: tuple[float, ...]) -> tuple[float, ...]:
        if any(value < 0.0 for value in values):
            raise ValueError("feature weights must not be negative")
        return values


def check_feature_weights(
    quantitative: BoolArray, params: WeightedZhuravlevParams | None = None, /
) -> None:
    """``feature_weights`` must list one weight per selected feature, or none.

    Raises:
        ConfigError: Another number of weights.
    """
    given = len(params.feature_weights) if params else 0
    if given and given != quantitative.size:
        raise ConfigError(
            f"weighted-zhuravlev: {given} feature weights for {quantitative.size} selected "
            "features — give one weight per selected feature, in feature order"
        )


@METRICS.register(
    "weighted-zhuravlev",
    aliases=("weighted-zhuravlyov",),
    summary="Σ_{j∈I} wⱼ·|x′ⱼ − y′ⱼ| + Σ_{j∈J} wⱼ·[xⱼ ≠ yⱼ]",
    params_type=WeightedZhuravlevParams,
)
@traits(check=check_feature_weights)
def weighted_zhuravlev(
    A: FloatArray,
    B: FloatArray,
    quantitative: BoolArray,
    decimals: int,
    params: WeightedZhuravlevParams | None = None,
    /,
) -> FloatArray:
    """Step 0 — the Zhuravlev metric with weights wⱼ = (weight of the type) · (feature weight).

    Rounded like the Zhuravlev metric, so with every weight 1 it is that metric bit for bit.
    """
    chosen = params or WeightedZhuravlevParams()
    check_feature_weights(quantitative, chosen)
    own = chosen.feature_weights or (1.0,) * A.shape[1]
    quantitative_part = _zeros(A, B)
    nominal_part = _zeros(A, B)
    for j in range(A.shape[1]):
        if quantitative[j]:
            quantitative_part += chosen.quantitative_weight * own[j] * _differences(A, B, j)
        else:
            nominal_part += chosen.nominal_weight * own[j] * (A[:, j, None] != B[None, :, j])
    return round_distances(round_distances(quantitative_part, decimals) + nominal_part, decimals)


# ---------------------------------------------------------------- HEOM and Gower


@dataclass(frozen=True, eq=False)
class Ranges:
    """Ranges of the unified values over the objects run — the fit of ``heom`` and ``gower``."""

    spread: FloatArray
    """max − min per selected feature; +∞ for a feature without spread (it then adds 0)."""

    def __post_init__(self) -> None:
        """Freeze the array."""
        readonly(self.spread)


def fit_ranges(Z: FloatArray, quantitative: BoolArray, params: Any = None, /) -> Ranges:
    """The range of every selected quantitative feature (fit step)."""
    del params
    spread = np.full(Z.shape[1], np.inf)
    for j in np.flatnonzero(quantitative):
        width = float(Z[:, j].max() - Z[:, j].min())
        if width > 0.0:
            spread[j] = width
    return Ranges(spread)


@METRICS.register(
    "heom",
    summary="√(Σ_{j∈I} (|x′ⱼ − y′ⱼ| / rangeⱼ)² + Σ_{j∈J} [xⱼ ≠ yⱼ])",
)
@traits(fit=fit_ranges)
def heom(
    A: FloatArray, B: FloatArray, quantitative: BoolArray, decimals: int, params: Ranges, /
) -> FloatArray:
    """Step 0 — Heterogeneous Euclidean-Overlap Metric (Wilson & Martinez, 1997)."""
    total = _zeros(A, B)
    for j in range(A.shape[1]):
        if quantitative[j]:
            total += np.square(_differences(A, B, j) / params.spread[j])
        else:
            total += A[:, j, None] != B[None, :, j]
    return round_distances(np.sqrt(total), decimals)


@METRICS.register(
    "gower",
    summary="(Σ_{j∈I} |x′ⱼ − y′ⱼ| / rangeⱼ + Σ_{j∈J} [xⱼ ≠ yⱼ]) / n",
)
@traits(fit=fit_ranges)
def gower(
    A: FloatArray, B: FloatArray, quantitative: BoolArray, decimals: int, params: Ranges, /
) -> FloatArray:
    """Step 0 — Gower distance (1 − Gower's similarity coefficient, 1971)."""
    total = _zeros(A, B)
    n = A.shape[1]
    for j in range(n):
        if quantitative[j]:
            total += _differences(A, B, j) / params.spread[j]
        else:
            total += A[:, j, None] != B[None, :, j]
    return round_distances(total / max(n, 1), decimals)


# ---------------------------------------------------------------- quantitative features


@METRICS.register("manhattan", aliases=("cityblock", "l1"), summary="Σ_{j∈I} |x′ⱼ − y′ⱼ|")
@traits(domain="quantitative")
def manhattan(
    A: FloatArray, B: FloatArray, quantitative: BoolArray, decimals: int, params: Any = None, /
) -> FloatArray:
    """Step 0 — Manhattan (L₁) distance over the quantitative features."""
    del quantitative, params
    total = _zeros(A, B)
    for j in range(A.shape[1]):
        total += _differences(A, B, j)
    return round_distances(total, decimals)


@METRICS.register("euclidean", aliases=("l2",), summary="√(Σ_{j∈I} (x′ⱼ − y′ⱼ)²)")
@traits(domain="quantitative")
def euclidean(
    A: FloatArray, B: FloatArray, quantitative: BoolArray, decimals: int, params: Any = None, /
) -> FloatArray:
    """Step 0 — Euclidean distance, the statement's metric for quantitative data (ADR-013)."""
    del quantitative, params
    total = _zeros(A, B)
    for j in range(A.shape[1]):
        total += np.square(A[:, j, None] - B[None, :, j])
    return round_distances(np.sqrt(total), decimals)


@METRICS.register("chebyshev", aliases=("maximum", "linf"), summary="max_{j∈I} |x′ⱼ − y′ⱼ|")
@traits(domain="quantitative")
def chebyshev(
    A: FloatArray, B: FloatArray, quantitative: BoolArray, decimals: int, params: Any = None, /
) -> FloatArray:
    """Step 0 — Chebyshev (L∞) distance over the quantitative features."""
    del quantitative, params
    total = _zeros(A, B)
    for j in range(A.shape[1]):
        total = np.maximum(total, _differences(A, B, j))
    return round_distances(total, decimals)


@params_dataclass(frozen=True, config=PARAMS_CONFIG)
class MinkowskiParams:
    """Parameters of the ``minkowski`` metric."""

    p: float = Field(default=3.0, ge=1.0)
    """The order p ≥ 1 (1: Manhattan, 2: Euclidean)."""


@METRICS.register(
    "minkowski",
    summary="(Σ_{j∈I} |x′ⱼ − y′ⱼ|^p)^(1/p), p ≥ 1",
    params_type=MinkowskiParams,
)
@traits(domain="quantitative")
def minkowski(
    A: FloatArray,
    B: FloatArray,
    quantitative: BoolArray,
    decimals: int,
    params: MinkowskiParams | None = None,
    /,
) -> FloatArray:
    """Step 0 — Minkowski distance of order p over the quantitative features."""
    del quantitative
    p = (params or MinkowskiParams()).p
    total = _zeros(A, B)
    for j in range(A.shape[1]):
        total += _differences(A, B, j) ** p
    return round_distances(total ** (1.0 / p), decimals)


@METRICS.register(
    "canberra",
    summary="Σ_{j∈I} |x′ⱼ − y′ⱼ| / (|x′ⱼ| + |y′ⱼ|), 0/0 = 0",
)
@traits(domain="quantitative")
def canberra(
    A: FloatArray, B: FloatArray, quantitative: BoolArray, decimals: int, params: Any = None, /
) -> FloatArray:
    """Step 0 — Canberra distance over the quantitative features (a term 0/0 counts 0)."""
    del quantitative, params
    total = _zeros(A, B)
    for j in range(A.shape[1]):
        top = _differences(A, B, j)
        bottom = np.abs(A[:, j, None]) + np.abs(B[None, :, j])
        total += np.divide(top, bottom, out=np.zeros_like(top), where=bottom > 0)
    return round_distances(total, decimals)


@METRICS.register("cosine", summary="1 − cos(x′, y′) over I; 0 between two zero vectors")
@traits(domain="quantitative")
def cosine(
    A: FloatArray, B: FloatArray, quantitative: BoolArray, decimals: int, params: Any = None, /
) -> FloatArray:
    """Step 0 — cosine distance 1 − ⟨x′, y′⟩ / (‖x′‖‖y′‖) over the quantitative features.

    Two zero vectors are at distance 0; a zero vector and another at distance 1.
    """
    del quantitative, params
    dot = A @ B.T
    norms = np.sqrt(np.sum(A * A, axis=1))[:, None] * np.sqrt(np.sum(B * B, axis=1))[None, :]
    similarity = np.divide(dot, norms, out=np.zeros_like(dot), where=norms > 0)
    both_zero = (norms == 0) & (
        (np.sum(A * A, axis=1) == 0)[:, None] & (np.sum(B * B, axis=1) == 0)[None, :]
    )
    distance = np.clip(1.0 - similarity, 0.0, 2.0)
    distance[both_zero] = 0.0
    return round_distances(distance, decimals)


@dataclass(frozen=True, eq=False)
class Whitening:
    """The fit of ``mahalanobis``: the pseudo-inverse of the covariance of the objects run."""

    inverse: FloatArray
    """Pseudo-inverse of the covariance matrix of the selected features."""

    def __post_init__(self) -> None:
        """Freeze the array."""
        readonly(self.inverse)


def fit_whitening(Z: FloatArray, quantitative: BoolArray, params: Any = None, /) -> Whitening:
    """The pseudo-inverse covariance of the objects run (fit step); a single object gives 0."""
    del quantitative, params
    if Z.shape[0] < 2:
        return Whitening(np.zeros((Z.shape[1], Z.shape[1])))
    covariance = np.atleast_2d(np.cov(Z, rowvar=False))
    return Whitening(np.linalg.pinv(covariance))


@METRICS.register(
    "mahalanobis",
    summary="√((x′ − y′)ᵀ Σ⁺ (x′ − y′)), Σ the covariance of the objects run",
)
@traits(domain="quantitative", fit=fit_whitening)
def mahalanobis(
    A: FloatArray, B: FloatArray, quantitative: BoolArray, decimals: int, params: Whitening, /
) -> FloatArray:
    """Step 0 — Mahalanobis distance with the pseudo-inverse covariance of the objects run."""
    del quantitative
    left = A @ params.inverse
    squared = (
        np.sum(left * A, axis=1)[:, None]
        - 2.0 * (left @ B.T)
        + np.sum((B @ params.inverse) * B, axis=1)[None, :]
    )
    return round_distances(np.sqrt(np.clip(squared, 0.0, None)), decimals)


# ---------------------------------------------------------------- nominal features


@METRICS.register("hamming", aliases=("overlap",), summary="Σ_{j∈J} [xⱼ ≠ yⱼ]")
@traits(domain="nominal")
def hamming(
    A: FloatArray, B: FloatArray, quantitative: BoolArray, decimals: int, params: Any = None, /
) -> FloatArray:
    """Step 0 — Hamming distance: the number of nominal features with different codes.

    The nominal part of the Zhuravlev metric; ``distance.metric: auto`` uses it on nominal data.
    """
    del quantitative, params
    total = _zeros(A, B)
    for j in range(A.shape[1]):
        total += A[:, j, None] != B[None, :, j]
    return round_distances(total, decimals)
