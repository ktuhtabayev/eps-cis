"""The 2-D map of the objects — classical multidimensional scaling of ρ (sheet *Charts*).

B = −½·J·ρ²·J with J = I − 11ᵀ/m; the two leading eigenvectors scaled by √λ are the coordinates.
An eigenvector's sign is arbitrary, so it is fixed by the target (ADR-023): every axis is oriented
so that y increases along it (positive covariance of the coordinate with y); an axis without
covariance falls back to "its component of largest magnitude is negative". With this rule the map
reproduces the coordinates of the six-object example (stored with 6 decimals) exactly. The map
only shows the arrangement: every computation of ε-CIS uses ρ itself.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from eps_cis.core.arrays import FloatArray, as_float_vector, readonly

COORDINATE_DECIMALS = 6
"""The six-object example stores the coordinates with 6 decimals."""


@dataclass(frozen=True, eq=False)
class Map2D:
    """The 2-D map of the objects and how well it keeps ρ."""

    coordinates: FloatArray
    """Shape (m, 2): x and y of every object, rounded to 6 decimals."""
    eigenvalues: FloatArray
    """The two leading eigenvalues of B."""
    correlation: float
    """Pearson correlation of the map's distances with ρ (over the pairs i < j)."""
    stress: float
    """Kruskal's stress-1: √(Σ (ρ − d)² / Σ ρ²) over the pairs i < j."""

    def __post_init__(self) -> None:
        """Freeze the arrays."""
        readonly(self.coordinates)
        readonly(self.eigenvalues)

    @property
    def note(self) -> str:
        """``correlation with ρ = 0.963, stress-1 = 0.12`` — the six-object example's note."""
        return f"correlation with ρ = {self.correlation:.3f}, stress-1 = {self.stress:.2f}"


def orient(axis: FloatArray, y: FloatArray | None) -> FloatArray:
    """The sign rule of ADR-023: y increases along the axis; else the largest component < 0."""
    if y is not None:
        covariance = float(np.dot(axis - axis.mean(), y - y.mean()))
        if covariance != 0.0:
            return axis if covariance > 0 else -axis
    largest = int(np.argmax(np.abs(axis))) if axis.size else 0
    return -axis if axis.size and axis[largest] > 0 else axis


def classical_mds(rho: npt.ArrayLike, y: npt.ArrayLike | None = None) -> Map2D:
    """The 2-D map of *Charts*: classical MDS of ρ, oriented by the target y."""
    matrix = np.asarray(rho, dtype=np.float64)
    m = matrix.shape[0]
    target = None if y is None else as_float_vector(y)
    if m < 2:
        return Map2D(np.zeros((m, 2)), np.zeros(2), float("nan"), float("nan"))
    centre = np.eye(m) - np.full((m, m), 1.0 / m)
    B = -0.5 * centre @ np.square(matrix) @ centre
    values, vectors = np.linalg.eigh((B + B.T) / 2.0)
    top = np.argsort(values)[::-1][:2]
    lam = np.clip(values[top], 0.0, None)
    coordinates = np.zeros((m, 2))
    for axis, (value, index) in enumerate(zip(lam, top, strict=True)):
        coordinates[:, axis] = orient(vectors[:, index] * np.sqrt(value), target)
    coordinates = np.round(coordinates, COORDINATE_DECIMALS) + 0.0
    upper = np.triu_indices(m, 1)
    mapped = np.sqrt(np.sum(np.square(coordinates[:, None] - coordinates[None]), axis=-1))
    d, r = mapped[upper], matrix[upper]
    correlation = (
        float(np.corrcoef(d, r)[0, 1]) if d.size > 1 and d.std() > 0 and r.std() > 0 else 1.0
    )
    total = float(np.sum(np.square(r)))
    stress = float(np.sqrt(np.sum(np.square(r - d)) / total)) if total > 0 else 0.0
    return Map2D(coordinates, lam, correlation, stress)
