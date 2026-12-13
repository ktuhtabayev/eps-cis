"""Step 0 — sorted neighbours: every object's neighbour list by ascending ρ.

Equal distances are ordered by the smaller index first, as the sheet *Sorted Neighbors* of the
six-object example ranks them (``1 + #{closer} + #{equally close with a smaller index}``, the object
itself left out).
"""

from __future__ import annotations

import numpy as np

from eps_cis.core.arrays import FloatArray, IntArray, readonly


def neighbour_order(matrix: FloatArray) -> IntArray:
    """Step 0 — row i: the other objects in the order (ρ(Sᵢ, Sⱼ), j), shape (m, m − 1)."""
    m = matrix.shape[0]
    order = np.empty((m, max(m - 1, 0)), dtype=np.int64)
    index = np.arange(m)
    for i in range(m):
        others = index[index != i]
        order[i] = others[np.lexsort((others, matrix[i, others]))]
    return readonly(order)


def neighbour_ranks(matrix: FloatArray) -> IntArray:
    """Step 0 — rank of Sⱼ in the neighbour list of Sᵢ (1 = nearest), 0 on the diagonal."""
    order = neighbour_order(matrix)
    m = matrix.shape[0]
    ranks = np.zeros((m, m), dtype=np.int64)
    for i in range(m):
        ranks[i, order[i]] = np.arange(1, m)
    return readonly(ranks)
