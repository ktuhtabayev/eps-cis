r"""ε and Step 1 — the auxiliary functions g(Sᵢ), r(Sᵢ) and the priority 1/r(Sᵢ).

The problem statement:

* ε = (min yᵢ + max yᵢ)/p, the divisor p an integer ≥ 2 (reading A = 2: (max y − min y)/p);
* g(Sᵢ) = |{Sⱼ : |yᵢ − yⱼ| < ε}| — the objects close to Sᵢ in the target, Sᵢ itself included, so
  g ≥ 1;
* r(Sᵢ) — the distance from Sᵢ to the farthest object of that set, the radius of compactness by
  the target (r = 0 when g = 1);
* the priority 1/r(Sᵢ), larger first: Step 2 orders by r ascending; equal r by reading T.

Everything is computed once, over the objects run (E₀), and is the state of the first iteration.
ε comes from y of the objects run; it must be positive (ADR-007): under A = 1 this needs
min y + max y > 0, under A = 2 a target that is not constant. The divisor is called p (ADR-033);
k is the number of neighbours of the k-NN rule. The closeness test compares
|yᵢ − yⱼ| and ε rounded to the decimals of the distances (ADR-010).
"""

from __future__ import annotations

import logging
import numbers
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from eps_cis.core.arrays import BoolArray, FloatArray, IntArray, as_float_vector, readonly
from eps_cis.core.readings import LITERAL, Boundary, EpsilonFormula, Readings, Tie
from eps_cis.errors import AlgorithmUndefinedError, ConfigError

logger = logging.getLogger(__name__)

DEFAULT_P = 10
"""The default divisor p of ε (ADR-007). The configuration holds the value in use."""
MIN_P = 2
"""The smallest divisor the problem statement allows (p ≥ 2)."""


def check_p(p: object) -> int:
    """The divisor p of ε as an int.

    Raises:
        ConfigError: p is not an integer ≥ 2.
    """
    if isinstance(p, bool) or not isinstance(p, numbers.Integral) or int(p) < MIN_P:
        raise ConfigError(
            f"the divisor p must be an integer ≥ {MIN_P} (the problem statement), got {p!r}"
        )
    return int(p)


def epsilon_value(y: npt.ArrayLike, p: int, formula: EpsilonFormula | str) -> float:
    """ε of the given formula (reading A) for the targets y — without the positivity check.

    A = 1 (``sum``): (min y + max y)/p; A = 2 (``range``): (max y − min y)/p.
    """
    values = as_float_vector(y)
    if values.size == 0:
        raise AlgorithmUndefinedError("ε needs at least one object")
    lo, hi = float(values.min()), float(values.max())
    total = lo + hi if EpsilonFormula(formula) is EpsilonFormula.SUM else hi - lo
    return total / check_p(p)


def epsilon(y: npt.ArrayLike, p: int, formula: EpsilonFormula | str = EpsilonFormula.SUM) -> float:
    """ε — the closeness threshold in the target (reading A).

    Raises:
        ConfigError: p is not an integer ≥ 2.
        AlgorithmUndefinedError: ε ≤ 0. The message names the condition that failed — under A = 1
            ε > 0 needs min y + max y > 0, under A = 2 a target that is not constant — and the
            values (ADR-007).
    """
    value = epsilon_value(y, p, formula)
    if not value > 0:
        values = as_float_vector(y)
        lo, hi = float(values.min()), float(values.max())
        if EpsilonFormula(formula) is EpsilonFormula.SUM:
            raise AlgorithmUndefinedError(
                "ε-CIS is undefined: under A = 1 (sum threshold) ε > 0 needs min y + max y > 0, "
                f"but min y + max y = {lo:g} + {hi:g} = {lo + hi:g}, so "
                f"ε = (min y + max y)/p = {value:g} (p = {p}); the range threshold (A = 2) "
                "needs only a target that is not constant"
            )
        raise AlgorithmUndefinedError(
            "ε-CIS is undefined: under A = 2 (range threshold) ε > 0 needs a target that is not "
            f"constant, but max y = min y = {hi:g}, so ε = (max y − min y)/p = {value:g} "
            f"(p = {p})"
        )
    return value


def closeness(y: npt.ArrayLike, eps: float, decimals: int = 10) -> BoolArray:
    """ε and Step 1 — N(i, j) = [|yᵢ − yⱼ| < ε], both sides rounded to ``decimals`` (ADR-010)."""
    values = as_float_vector(y)
    gap = np.round(np.abs(values[:, None] - values[None, :]), decimals)
    return readonly(gap < round(eps, decimals))


@dataclass(frozen=True, eq=False)
class Characteristics:
    """ε and Step 1 of ε-CIS: g, r, 1/r and the static order of the queue."""

    y: FloatArray
    """The target of every object (never rescaled)."""
    p: int
    """The divisor p of ε."""
    formula: EpsilonFormula
    """Reading A: the formula of ε."""
    epsilon: float
    """ε in use."""
    epsilon_sum: float
    """(min y + max y)/p — the literal formula, shown on *Parameters*."""
    epsilon_range: float
    """(max y − min y)/p — the range formula."""
    close: BoolArray
    """N(i, j) = [|yᵢ − yⱼ| < ε], shape (m, m); its row sums are g."""
    g: IntArray
    """g(Sᵢ): the ε-neighbours of Sᵢ, itself included (≥ 1)."""
    r: FloatArray
    """r(Sᵢ): the distance to the farthest ε-neighbour (0 when g = 1)."""
    farthest: IntArray
    """The farthest ε-neighbour (smallest index among those at distance r); −1 when g = 1."""
    priority: FloatArray
    """1/r(Sᵢ), NaN where r = 0."""
    order: IntArray
    """Step 2: the objects with r > 0 by r ascending, equal r by reading T."""
    positions: IntArray
    """1-based priority position: the queue first, then the objects with r = 0 by index."""
    inside: BoolArray
    """M(i, j) = [ρ(Sᵢ, Sⱼ) < r(Sᵢ)] (≤ under reading C = 2) — the spheres of influence."""
    tie: Tie
    """Reading T used for the order."""
    boundary: Boundary
    """Reading C used for :attr:`inside`."""

    def __post_init__(self) -> None:
        """Freeze the arrays."""
        for value in (self.y, self.close, self.g, self.r, self.farthest, self.priority):
            readonly(value)
        for value in (self.order, self.positions, self.inside):
            readonly(value)

    @property
    def m(self) -> int:
        """Number of objects."""
        return int(self.y.size)

    @property
    def queued(self) -> BoolArray:
        """Objects with r > 0 — the ones that ever enter the queue."""
        return self.r > 0

    @property
    def neighbours(self) -> tuple[IntArray, ...]:
        """The ε-neighbours of every object (itself included), by index."""
        return tuple(np.flatnonzero(row) for row in self.close)

    def tied_pairs(self) -> list[tuple[int, int]]:
        """Adjacent objects of the queue with equal r — ordered by the index (case 4)."""
        return [
            (int(a), int(b))
            for a, b in zip(self.order[:-1], self.order[1:], strict=True)
            if self.r[a] == self.r[b]
        ]


def static_order(r: FloatArray, tie: Tie | str = Tie.LOWER_INDEX) -> IntArray:
    """Step 2 — the objects with r > 0 by r ascending (1/r descending), equal r by reading T."""
    queued = np.flatnonzero(r > 0)
    secondary = queued if Tie(tie) is Tie.LOWER_INDEX else -queued
    return queued[np.lexsort((secondary, r[queued]))].astype(np.int64)


def compute_characteristics(
    matrix: npt.ArrayLike,
    y: npt.ArrayLike,
    *,
    p: int = DEFAULT_P,
    readings: Readings = LITERAL,
    decimals: int = 10,
) -> Characteristics:
    """ε and Step 1: g, r, 1/r, the farthest ε-neighbours and the static order of Step 2.

    Args:
        matrix: ρ of the objects run (Step 0), shape (m, m).
        y: Their targets.
        p: The divisor of ε, an integer ≥ 2.
        readings: The readings; A chooses ε, T the order of equal r, C the sphere matrix.
        decimals: Rounding of the distances, also used for the closeness test.

    Raises:
        ConfigError: p is not an integer ≥ 2.
        AlgorithmUndefinedError: ε ≤ 0, or ``matrix`` and ``y`` disagree in size.
    """
    values = as_float_vector(y)
    rho = np.asarray(matrix, dtype=np.float64)
    m = values.size
    if rho.shape != (m, m):
        raise AlgorithmUndefinedError(f"ρ has shape {rho.shape} for {m} targets")
    divisor = check_p(p)
    eps = epsilon(values, divisor, readings.epsilon)
    close = closeness(values, eps, decimals)
    g = close.sum(axis=1).astype(np.int64)
    r = np.round(np.where(close, rho, 0.0).max(axis=1), decimals) if m else np.zeros(0)
    farthest = np.full(m, -1, dtype=np.int64)
    for i in np.flatnonzero(g > 1):
        at_r = np.flatnonzero(close[i] & (rho[i] == r[i]))
        farthest[i] = int(at_r[0]) if at_r.size else -1
    priority = np.divide(1.0, r, out=np.full(m, np.nan), where=r > 0)
    order = static_order(r, readings.tie)
    positions = np.empty(m, dtype=np.int64)
    positions[order] = np.arange(1, order.size + 1)
    rest = np.flatnonzero(r <= 0)
    positions[rest] = np.arange(order.size + 1, m + 1)
    strict = readings.boundary is Boundary.STRICT
    inside = rho < r[:, None] if strict else rho <= r[:, None]
    if np.any(r == 0):
        logger.debug(
            "objects with r = 0 never enter the queue", extra={"count": int(np.sum(r == 0))}
        )
    return Characteristics(
        y=values,
        p=divisor,
        formula=readings.epsilon,
        epsilon=eps,
        epsilon_sum=epsilon_value(values, divisor, EpsilonFormula.SUM),
        epsilon_range=epsilon_value(values, divisor, EpsilonFormula.RANGE),
        close=close,
        g=g,
        r=r,
        farthest=farthest,
        priority=priority,
        order=order,
        positions=positions,
        inside=inside,
        tie=readings.tie,
        boundary=readings.boundary,
    )
