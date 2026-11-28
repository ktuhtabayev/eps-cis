"""Array type aliases and immutability helpers of the numerical core."""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]
"""Real values: features, targets, distances, r, 1/r."""
IntArray = npt.NDArray[np.int64]
"""Counts (g), indices and positions."""
BoolArray = npt.NDArray[np.bool_]
"""Masks: quantitative features, membership in D, R and L, ε-closeness."""


def readonly(array: npt.NDArray[Any]) -> npt.NDArray[Any]:
    """Mark ``array`` read-only in place and return it (results and traces are immutable)."""
    array.setflags(write=False)
    return array


def as_float_matrix(values: npt.ArrayLike, what: str = "X") -> FloatArray:
    """A 2-D float64 copy of ``values``.

    Raises:
        ValueError: ``values`` is not two-dimensional.
    """
    matrix = np.array(values, dtype=np.float64)
    if matrix.ndim != 2:
        raise ValueError(f"{what} must be a 2-D array (objects × features), got {matrix.ndim}-D")
    return matrix


def as_float_vector(values: npt.ArrayLike, what: str = "y") -> FloatArray:
    """A 1-D float64 copy of ``values``.

    Raises:
        ValueError: ``values`` is not one-dimensional.
    """
    vector = np.array(values, dtype=np.float64)
    if vector.ndim != 1:
        raise ValueError(f"{what} must be a 1-D array (one value per object), got {vector.ndim}-D")
    return vector
