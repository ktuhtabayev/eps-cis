r"""The definition's notation for display (ADR-006).

Code is 0-based; everything a user sees — tables, messages, exports, the GUI — names objects and
features 1-based with subscript digits (S₁, x₆), prints sets as {S₁, S₃}, orders as
S₂ → S₆ → S₃, removals as ``S₃ (5b), S₄ (5b)`` and counter changes as ``S₁: 4 → 3``, exactly as
the six-object example does, so the tests can compare text.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from decimal import ROUND_HALF_UP, Decimal

_SUBSCRIPTS = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")

DASH = "—"
"""Shown for an undefined or empty value, as in the six-object example."""
EMPTY_SET = "∅"
"""The empty set (R = ∅)."""
ARROW = " → "
"""Separator of an order (S₂ → S₆ → S₃)."""
SELECTED = "R · selected (removed)"
"""The set of an object that ends in R («селектированных объектов», ADR-005)."""
REDUCED = "D · reduced sample"
"""The set of an object that ends in D = E₀ \\ R («результирующая сокращенная выборка»)."""
REDUCED_LONG = "D = E₀ \\ R · reduced sample"
"""D as a set heading."""


def set_name(selected: bool) -> str:
    """``R · selected (removed)`` or ``D · reduced sample`` — the set of an object (Step 7)."""
    return SELECTED if selected else REDUCED


def subscript(number: int) -> str:
    """``12`` → ``₁₂``."""
    return str(number).translate(_SUBSCRIPTS)


def object_name(index: int) -> str:
    """Name of the object with 0-based ``index``: ``S₁`` for 0."""
    return f"S{subscript(index + 1)}"


def feature_name(index: int) -> str:
    """Name of the feature with 0-based ``index``: ``x₁`` for 0."""
    return f"x{subscript(index + 1)}"


def _names(indices: Iterable[int], names: Sequence[str] | None) -> list[str]:
    return [names[i] if names is not None else object_name(i) for i in indices]


def object_set(indices: Iterable[int], names: Sequence[str] | None = None) -> str:
    """``[0, 2]`` → ``{S₁, S₃}``; ``∅`` when empty. ``names`` replaces the default names."""
    items = _names(indices, names)
    return "{" + ", ".join(items) + "}" if items else EMPTY_SET


def object_order(indices: Iterable[int], names: Sequence[str] | None = None) -> str:
    """``[1, 5, 2]`` → ``S₂ → S₆ → S₃``; ``—`` when empty."""
    items = _names(indices, names)
    return ARROW.join(items) if items else DASH


def removals_text(removals: Iterable[tuple[int, str]], names: Sequence[str] | None = None) -> str:
    """``[(2, "5b"), (3, "5b")]`` → ``S₃ (5b), S₄ (5b)``; ``—`` when nothing moved to R."""
    items = [
        f"{names[j] if names is not None else object_name(j)} ({step})" for j, step in removals
    ]
    return ", ".join(items) if items else DASH


def changes_text(
    changes: Iterable[tuple[int, int, int]], names: Sequence[str] | None = None
) -> str:
    """``[(0, 4, 3)]`` → ``S₁: 4 → 3``; ``—`` when no counter changed."""
    items = [
        f"{names[j] if names is not None else object_name(j)}: {before} → {after}"
        for j, before, after in changes
    ]
    return ", ".join(items) if items else DASH


def fixed(value: float, decimals: int = 2) -> str:
    """A spreadsheet's ``TEXT(value, "0.00")``: halves rounded up (away from zero).

    Python's ``f"{x:.2f}"`` rounds the binary value, so 2.675 would print as 2.67; the example
    prints 2.68. The decimal string of the float (its shortest repr) is rounded instead.
    """
    quantum = Decimal(1).scaleb(-decimals)
    rounded = Decimal(repr(float(value))).quantize(quantum, rounding=ROUND_HALF_UP)
    return str(abs(rounded) if rounded == 0 else rounded)
