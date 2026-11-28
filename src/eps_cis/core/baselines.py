"""Baselines: established instance-selection methods for regression (ADR-030).

The evaluation (ADR-028) measures R and D of ε-CIS next to random subsets; the baselines add the
established methods of the literature, run on the same distance matrix (the metric of the run) and
measured with the same k-NN regression and the same folds. A baseline returns the subset it keeps
as the training sample, in ascending index.

Registry :data:`BASELINES` (filled by the methods below):

``regenn``, ``regcnn``
    Edited and Condensed Nearest Neighbour for regression;
``discenn``
    the target discretized into bins, then classification ENN;
``drop2-re``, ``drop3-re``, ``drop2-rt``, ``drop3-rt``
    DROP adapted to regression with the error (RE) or the threshold (RT) criterion.
"""

from __future__ import annotations

from typing import Any, Protocol

import numpy as np
import numpy.typing as npt

from eps_cis.core.arrays import FloatArray, IntArray, as_float_vector
from eps_cis.core.registry import Registry
from eps_cis.errors import AlgorithmUndefinedError


class Baseline(Protocol):
    """An instance-selection method: the kept subset of a sample."""

    def __call__(self, rho: FloatArray, y: FloatArray, params: Any, /) -> IntArray:
        """The indices of the kept objects (the training sample), ascending.

        Args:
            rho: The distances of the sample (its metric, rounded like ε-CIS's).
            y: The targets.
            params: The method's validated parameters.
        """
        ...


BASELINES: Registry[Baseline] = Registry("baselines")
"""Instance-selection methods for regression by name."""


def select_baseline(
    name: str,
    rho: npt.ArrayLike,
    y: npt.ArrayLike,
    params: dict[str, object] | None = None,
) -> IntArray:
    """The subset a baseline keeps from a sample.

    Raises:
        RegistryError: Unknown baseline.
        ConfigError: Invalid parameters.
        AlgorithmUndefinedError: The sizes disagree.
    """
    matrix = np.asarray(rho, dtype=np.float64)
    targets = as_float_vector(y)
    if matrix.shape != (targets.size, targets.size):
        raise AlgorithmUndefinedError(f"ρ has shape {matrix.shape} for {targets.size} targets")
    info = BASELINES.info(name)
    kept = info.obj(matrix, targets, BASELINES.make_params(info.name, params))
    return np.sort(np.asarray(kept, dtype=np.int64))
