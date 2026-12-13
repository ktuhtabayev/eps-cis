"""Step 0 — scale unification: normalizers fitted on the objects run.

The definition names the metric but not how the quantitative features are prepared; the six-object
example rescales them to [0, 1] over the objects of the experiment (*Normalized Dataset*). A
normalizer maps the quantitative features (set I) with constants estimated on the objects run;
nominal codes (set J) never change, and the target is not a feature, so it is never rescaled
(ADR-008). Applied to other objects (a held-out fold), the fitted constants are kept, so values may
fall outside [0, 1].

Registry :data:`NORMALIZERS`:

``minmax`` (default)
    x′ = (x − min) / (max − min), the six-object example's transform;
``z-score``, ``robust``, ``max-abs``, ``decimal-scaling``
    other maps x′ = (x − offset) / scale;
``rank``
    the mid-rank among the values of the objects run, scaled to [0, 1];
``unit-length``
    every object's quantitative part divided by its Euclidean norm;
``none``
    values unchanged.

A quantitative feature without spread carries no information and maps to 0 under every fitted
normalizer, as the six-object example's ``IF(MAX = MIN, 0, …)`` does (ADR-010).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Protocol

import numpy as np
from pydantic import Field
from pydantic.dataclasses import dataclass as params_dataclass

from eps_cis.core.arrays import BoolArray, FloatArray, as_float_matrix, readonly
from eps_cis.core.registry import PARAMS_CONFIG, Registry


@dataclass(frozen=True, eq=False)
class Scaling:
    """A fitted scale unification: x′ⱼ = (xⱼ − offsetⱼ) / scaleⱼ for j ∈ I.

    Quantitative features without spread on the objects run (``constant``) map to 0.
    """

    normalizer: str
    """Registry name of the normalizer that produced it."""
    quantitative: BoolArray
    """Mask of set I."""
    offset: FloatArray
    """The subtracted constant per feature (0 for nominal features)."""
    scale: FloatArray
    """The divisor per feature (1 for nominal and constant features)."""
    constant: BoolArray
    """Quantitative features without spread (mapped to 0)."""
    statistics: Mapping[str, FloatArray] = field(default_factory=dict)
    """Statistics for display, e.g. ``min`` and ``max`` (NaN for nominal features)."""

    def __post_init__(self) -> None:
        """Freeze the arrays."""
        object.__setattr__(self, "statistics", MappingProxyType(dict(self.statistics)))
        for value in (self.quantitative, self.offset, self.scale, self.constant):
            readonly(value)
        for value in self.statistics.values():
            readonly(value)

    def transform(self, X: FloatArray) -> FloatArray:
        """Step 0 for objects (rows of ``X``, original values): their unified values.

        Raises:
            ValueError: ``X`` has another number of features.
        """
        Z = as_float_matrix(X)
        if Z.shape[1] != self.quantitative.shape[0]:
            raise ValueError(
                f"X has {Z.shape[1]} features; the scaling was fitted on {self.quantitative.size}"
            )
        return self._unify(Z)

    def _unify(self, Z: FloatArray) -> FloatArray:
        """Map the rows of ``Z`` (a copy of the original values) in place and return it."""
        scaled = self.quantitative & ~self.constant
        Z[:, scaled] = (Z[:, scaled] - self.offset[scaled]) / self.scale[scaled]
        Z[:, self.quantitative & self.constant] = 0.0
        return Z


@dataclass(frozen=True, eq=False, kw_only=True)
class RankScaling(Scaling):
    """Rank unification: a value becomes its mid-rank among the values of the objects run.

    A value with ``less`` smaller and ``equal`` equal values (itself included) maps to
    (less + (equal − 1)/2) / (m − 1). Another value is interpolated between the levels of its
    neighbouring values; a value outside the range takes the level of the nearest one.
    """

    knots: tuple[FloatArray, ...]
    """Per feature, the distinct values in increasing order (empty for set J)."""
    levels: tuple[FloatArray, ...]
    """Per feature, the unified value of each knot."""

    def __post_init__(self) -> None:
        """Freeze the arrays."""
        super().__post_init__()
        for value in (*self.knots, *self.levels):
            readonly(value)

    def _unify(self, Z: FloatArray) -> FloatArray:
        for j in np.flatnonzero(self.quantitative & ~self.constant):
            knots, levels = self.knots[j], self.levels[j]
            below = np.clip(np.searchsorted(knots, Z[:, j], side="right") - 1, 0, knots.size - 1)
            above = np.minimum(below + 1, knots.size - 1)
            Z[:, j] = np.clip(np.interp(Z[:, j], knots, levels), levels[below], levels[above])
        Z[:, self.quantitative & self.constant] = 0.0
        return Z


@dataclass(frozen=True, eq=False)
class UnitLengthScaling(Scaling):
    """Unit-length unification: x′ = x_I / ‖x_I‖₂ for every object (0 stays 0)."""

    def _unify(self, Z: FloatArray) -> FloatArray:
        part = Z[:, self.quantitative]
        length = np.sqrt(np.sum(np.square(part), axis=1))
        Z[:, self.quantitative] = part / np.where(length == 0.0, 1.0, length)[:, None]
        return Z


class Normalizer(Protocol):
    """Fits a :class:`Scaling` on the objects run."""

    def __call__(self, X: FloatArray, quantitative: BoolArray, params: Any, /) -> Scaling:
        """Estimate the constants from the rows of ``X``."""
        ...


NORMALIZERS: Registry[Normalizer] = Registry("normalizers")
"""Scale-unification methods by name."""


def _sample(X: FloatArray, quantitative: BoolArray) -> tuple[FloatArray, BoolArray, FloatArray]:
    Z = as_float_matrix(X)
    mask = np.asarray(quantitative, dtype=bool)
    return Z, mask, Z[:, mask]


def _over_all(mask: BoolArray, values: FloatArray) -> FloatArray:
    """A statistic of set I as a vector over all features (NaN for nominal features)."""
    out = np.full(mask.size, np.nan)
    out[mask] = values
    return out


def _affine(
    name: str,
    mask: BoolArray,
    part: FloatArray,
    offset: FloatArray,
    scale: FloatArray,
    statistics: Mapping[str, FloatArray] | None = None,
) -> Scaling:
    """x′ = (x − offset) / scale on set I; ``offset``, ``scale`` and the statistics are over I."""
    lo = _over_all(mask, part.min(axis=0)) if part.size else np.full(mask.size, np.nan)
    hi = _over_all(mask, part.max(axis=0)) if part.size else np.full(mask.size, np.nan)
    constant = mask & (hi == lo)
    scaled = mask & ~constant
    extra = {key: _over_all(mask, values) for key, values in (statistics or {}).items()}
    return Scaling(
        normalizer=name,
        quantitative=mask.copy(),
        offset=np.where(scaled, _over_all(mask, offset), 0.0),
        scale=np.where(scaled, _over_all(mask, scale), 1.0),
        constant=constant,
        statistics={"min": lo, "max": hi, **extra},
    )


@NORMALIZERS.register(
    "minmax",
    aliases=("min-max",),
    summary="x′ = (x − min) / (max − min) on I over the objects run (default)",
)
def minmax(X: FloatArray, quantitative: BoolArray, params: Any = None, /) -> Scaling:
    """Step 0 — min–max: x′ⱼ = (xⱼ − minⱼ) / (maxⱼ − minⱼ) for j ∈ I, as on *Normalized Dataset*.

    The six-object example's choice; a feature without spread maps to 0.
    """
    del params
    _, mask, part = _sample(X, quantitative)
    lo = part.min(axis=0) if part.size else np.empty(0)
    hi = part.max(axis=0) if part.size else np.empty(0)
    return _affine("minmax", mask, part, lo, hi - lo)


@NORMALIZERS.register("none", aliases=("identity",), summary="values unchanged")
def no_scaling(X: FloatArray, quantitative: BoolArray, params: Any = None, /) -> Scaling:
    """Step 0 without unification: the original values."""
    del X, params
    mask = np.asarray(quantitative, dtype=bool)
    n = mask.size
    return Scaling("none", mask.copy(), np.zeros(n), np.ones(n), np.zeros(n, dtype=bool))


@params_dataclass(frozen=True, config=PARAMS_CONFIG)
class ZScoreParams:
    """Parameters of the ``z-score`` normalizer."""

    ddof: int = Field(default=1, ge=0, le=1)
    """1: sample standard deviation (divisor m − 1); 0: population (divisor m)."""


@NORMALIZERS.register(
    "z-score",
    aliases=("zscore", "standard"),
    summary="x′ = (x − mean) / std on I",
    params_type=ZScoreParams,
)
def zscore(
    X: FloatArray, quantitative: BoolArray, params: ZScoreParams | None = None, /
) -> Scaling:
    """Step 0 — standardization: x′ⱼ = (xⱼ − meanⱼ) / stdⱼ for j ∈ I."""
    ddof = (params or ZScoreParams()).ddof
    _, mask, part = _sample(X, quantitative)
    m = part.shape[0]
    mean = part.mean(axis=0) if part.size else np.empty(0)
    std = part.std(axis=0, ddof=ddof if m > ddof else 0) if part.size else np.empty(0)
    return _affine("z-score", mask, part, mean, std, {"mean": mean, "std": std})


@NORMALIZERS.register(
    "robust",
    summary="x′ = (x − median) / IQR on I",
)
def robust(X: FloatArray, quantitative: BoolArray, params: Any = None, /) -> Scaling:
    """Step 0 — robust scaling: x′ⱼ = (xⱼ − medianⱼ) / IQRⱼ; the range when the IQR is 0."""
    del params
    _, mask, part = _sample(X, quantitative)
    if not part.size:
        return _affine("robust", mask, part, np.empty(0), np.empty(0))
    median = np.median(part, axis=0)
    q1, q3 = np.percentile(part, [25, 75], axis=0)
    iqr = q3 - q1
    spread = np.where(iqr > 0, iqr, part.max(axis=0) - part.min(axis=0))
    return _affine("robust", mask, part, median, spread, {"median": median, "iqr": iqr})


@NORMALIZERS.register("max-abs", aliases=("maxabs",), summary="x′ = x / max|x| on I")
def max_abs(X: FloatArray, quantitative: BoolArray, params: Any = None, /) -> Scaling:
    """Step 0 — x′ⱼ = xⱼ / max|xⱼ| for j ∈ I."""
    del params
    _, mask, part = _sample(X, quantitative)
    peak = np.abs(part).max(axis=0) if part.size else np.empty(0)
    return _affine("max-abs", mask, part, np.zeros_like(peak), peak, {"max_abs": peak})


def decimal_power(peak: float) -> int:
    """The smallest j ≥ 0 with peak / 10^j < 1 (0 for 0)."""
    if peak <= 0 or not math.isfinite(peak):
        return 0
    power = max(math.floor(math.log10(peak)) + 1, 0)
    while peak / 10.0**power >= 1.0:
        power += 1
    while power > 0 and peak / 10.0 ** (power - 1) < 1.0:
        power -= 1
    return power


@NORMALIZERS.register(
    "decimal-scaling",
    summary="x′ = x / 10^j, the smallest j with max|x′| < 1, on I",
)
def decimal_scaling(X: FloatArray, quantitative: BoolArray, params: Any = None, /) -> Scaling:
    """Step 0 — x′ⱼ = xⱼ / 10^p, p the smallest power with max|x′ⱼ| < 1."""
    del params
    _, mask, part = _sample(X, quantitative)
    peak = np.abs(part).max(axis=0) if part.size else np.empty(0)
    scale = np.array([10.0 ** decimal_power(float(value)) for value in peak])
    return _affine("decimal-scaling", mask, part, np.zeros_like(scale), scale, {"scale": scale})


@NORMALIZERS.register("rank", aliases=("quantile",), summary="x′ = mid-rank scaled to [0, 1]")
def rank(X: FloatArray, quantitative: BoolArray, params: Any = None, /) -> RankScaling:
    """Step 0 — rank transform: x′ⱼ = (mid-rank − 1) / (m − 1) for j ∈ I."""
    del params
    Z, mask, part = _sample(X, quantitative)
    m = Z.shape[0]
    lo = _over_all(mask, part.min(axis=0)) if part.size else np.full(mask.size, np.nan)
    hi = _over_all(mask, part.max(axis=0)) if part.size else np.full(mask.size, np.nan)
    knots: list[FloatArray] = []
    levels: list[FloatArray] = []
    for j in range(mask.size):
        if not mask[j]:
            knots.append(np.empty(0))
            levels.append(np.empty(0))
            continue
        values, counts = np.unique(Z[:, j], return_counts=True)
        less = np.cumsum(counts) - counts
        knots.append(values)
        levels.append((less + (counts - 1) / 2.0) / max(m - 1, 1))
    return RankScaling(
        normalizer="rank",
        quantitative=mask.copy(),
        offset=np.zeros(mask.size),
        scale=np.ones(mask.size),
        constant=mask & (hi == lo),
        statistics={"min": lo, "max": hi},
        knots=tuple(knots),
        levels=tuple(levels),
    )


@NORMALIZERS.register("unit-length", aliases=("unit-norm",), summary="x′ = x_I / ‖x_I‖₂")
def unit_length(X: FloatArray, quantitative: BoolArray, params: Any = None, /) -> UnitLengthScaling:
    """Step 0 — every object's quantitative part scaled to length 1 (nothing is estimated)."""
    del X, params
    mask = np.asarray(quantitative, dtype=bool)
    n = mask.size
    return UnitLengthScaling(
        "unit-length", mask.copy(), np.zeros(n), np.ones(n), np.zeros(n, dtype=bool)
    )
