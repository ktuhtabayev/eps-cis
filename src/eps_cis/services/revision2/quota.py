"""The decile quota: an exploratory remedy outside the 16 variants (ADR-041).

ε-CIS can leave a part of the target range with few objects. The quota q returns removed objects to
the reduced sample D of a training part until D keeps at least the share q of every target decile:

1. split the training part into ten deciles of its own targets (:func:`target_deciles`);
2. in a decile where D keeps fewer than q·(objects of the decile), return removed objects of that
   decile until D keeps ⌈q·(objects of the decile)⌉;
3. return them in the visiting order π of Step 2 — the radius r of Step 1 ascending, equal radii by
   reading T.

Two orders are reasonable: the place in π, and the round in which the object was removed. π is
used because it is fixed in Step 1, orders every removed object of the variants with C = 1 (those
removed in Step 5a and those whose counter fell to 1 in Step 5b alike), and returns the objects with
the smallest spheres first: the objects whose neighbourhood in the target is the most compact.

The procedure is not changed: the quota is applied to its output, uses only the training part, and
is not one of the variants. It lives outside ``eps_cis.core`` so that it cannot change the code
that the saved cells of the grid were computed with.
"""

from __future__ import annotations

import math

import numpy as np
import numpy.typing as npt

from eps_cis.core.arrays import IntArray

DECILES = 10
"""Target bins of the quota."""
QUOTAS = (0.10, 0.20)
"""The quotas q that the second round evaluates."""


def target_deciles(y: npt.ArrayLike, bins: int = DECILES) -> IntArray:
    """The decile of every target (0 … bins − 1) by the quantiles of y; equal targets stay together.

    With many equal targets a decile can be empty or hold more than a tenth of the objects.
    """
    values = np.asarray(y, dtype=np.float64)
    edges = np.quantile(values, np.linspace(0, 1, bins + 1)[1:-1])
    return np.searchsorted(edges, values, side="right").astype(np.int64)


def required(objects: int, q: float) -> int:
    """⌈q·objects⌉: the fewest objects whose share of the decile is at least q."""
    return math.ceil(q * objects - 1e-9)


def apply_quota(
    y: npt.ArrayLike, reduced: npt.ArrayLike, order: npt.ArrayLike, q: float, bins: int = DECILES
) -> IntArray:
    """D with every target decile filled up to the share q.

    Args:
        y: The targets of the training part.
        reduced: D — the objects ε-CIS keeps (indices into the training part).
        order: π — the objects with r > 0 in the order of Step 2
            (:attr:`~eps_cis.core.characteristics.Characteristics.order`). A removed object that is
            not in π (possible only under C = 2) comes after all others, by index.
        q: The quota, 0 ≤ q ≤ 1.
        bins: The number of target bins.

    Returns:
        The filled-up D, ascending; D itself when every decile already keeps enough.

    Raises:
        ValueError: q is outside [0, 1].
    """
    if not 0 <= q <= 1:
        raise ValueError(f"the quota must be between 0 and 1, got {q}")
    values = np.asarray(y, dtype=np.float64)
    kept = np.zeros(values.size, dtype=bool)
    kept[np.asarray(reduced, dtype=np.int64)] = True
    visiting = np.asarray(order, dtype=np.int64)
    position = visiting.size + np.arange(values.size, dtype=np.int64)
    position[visiting] = np.arange(visiting.size, dtype=np.int64)
    decile = target_deciles(values, bins)
    for number in range(bins):
        members = np.flatnonzero(decile == number)
        missing = required(members.size, q) - int(kept[members].sum())
        if missing > 0:
            removed = members[~kept[members]]
            kept[removed[np.argsort(position[removed], kind="stable")][:missing]] = True
    return np.flatnonzero(kept).astype(np.int64)


__all__ = ["DECILES", "QUOTAS", "apply_quota", "required", "target_deciles"]
