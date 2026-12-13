"""Statistics of the revision: over seeds and over datasets (ADR-035; needs scipy).

Over seeds (one dataset, one method): mean, median, IQR and the 95 % t-interval of the MAE
ratio over the 10 repetitions of the cross-validation. The repetitions share their data, so they
are not independent samples; the interval describes the spread of the repetitions, not a
sampling error.

Over datasets (Demšar, JMLR 7 (2006) 1–30): the per-dataset mean ratios of the methods; the
Friedman test; the average ranks (rank 1 = the lowest ratio, ties share their mean rank); the
Nemenyi critical difference CD = q_α √(k(k + 1)/(6N)), q_α the studentized range quantile
divided by √2; two-sided Wilcoxon signed-rank tests with the Holm correction.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

try:
    from scipy import stats as _scipy
except ImportError as error:  # pragma: no cover - scipy is in the analysis extra
    raise ImportError(
        "the statistics of eps-cis revision need scipy: pip install eps-cis[analysis]"
    ) from error

ALPHA = 0.05
"""The significance level of the critical difference."""


@dataclass(frozen=True)
class SeedSummary:
    """The spread of one quantity over the seeds."""

    n: int
    mean: float
    median: float
    q1: float
    q3: float
    t_low: float
    t_high: float

    @property
    def iqr(self) -> float:
        """q3 − q1."""
        return self.q3 - self.q1


def seed_summary(values: npt.ArrayLike) -> SeedSummary:
    """Mean, median, quartiles and the 95 % t-interval of the mean."""
    data = np.asarray(values, dtype=np.float64)
    data = data[np.isfinite(data)]
    n = int(data.size)
    if n == 0:
        nan = float("nan")
        return SeedSummary(0, nan, nan, nan, nan, nan, nan)
    mean = float(data.mean())
    q1, median, q3 = (float(v) for v in np.quantile(data, [0.25, 0.5, 0.75]))
    if n > 1:
        half = float(_scipy.t.ppf(0.975, n - 1)) * float(data.std(ddof=1)) / math.sqrt(n)
    else:
        half = float("nan")
    return SeedSummary(n, mean, median, q1, q3, mean - half, mean + half)


def average_ranks(matrix: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """The mean rank of every column over the rows (rank 1 = the smallest value)."""
    data = np.asarray(matrix, dtype=np.float64)
    ranks = np.apply_along_axis(_scipy.rankdata, 1, data)
    return np.asarray(ranks.mean(axis=0), dtype=np.float64)


@dataclass(frozen=True)
class Friedman:
    """The Friedman test over N datasets and k methods."""

    statistic: float
    p_value: float
    ranks: Mapping[str, float]
    critical_difference: float
    datasets: int


def nemenyi_cd(methods: int, datasets: int, alpha: float = ALPHA) -> float:
    """The Nemenyi critical difference of the average ranks."""
    q = float(_scipy.studentized_range.ppf(1 - alpha, methods, np.inf)) / math.sqrt(2)
    return q * math.sqrt(methods * (methods + 1) / (6 * datasets))


def friedman(table: Mapping[str, Sequence[float]]) -> Friedman:
    """The Friedman test of methods (keys) over datasets (the values, in one order)."""
    names = list(table)
    matrix = np.column_stack([np.asarray(table[name], dtype=np.float64) for name in names])
    result = _scipy.friedmanchisquare(*matrix.T)
    ranks = average_ranks(matrix)
    return Friedman(
        float(result.statistic),
        float(result.pvalue),
        dict(zip(names, (float(r) for r in ranks), strict=True)),
        nemenyi_cd(len(names), matrix.shape[0]),
        int(matrix.shape[0]),
    )


def wilcoxon(first: Sequence[float], second: Sequence[float]) -> tuple[float, float]:
    """The two-sided Wilcoxon signed-rank test of paired values: (statistic, p).

    Pairs with a zero difference are dropped (Wilcoxon's treatment); with no difference at all,
    p = 1.
    """
    x = np.asarray(first, dtype=np.float64)
    y = np.asarray(second, dtype=np.float64)
    if np.all(x - y == 0):
        return 0.0, 1.0
    result = _scipy.wilcoxon(x, y, alternative="two-sided", zero_method="wilcox")
    return float(result.statistic), float(result.pvalue)


def holm(p_values: Mapping[str, float]) -> dict[str, float]:
    """Holm's step-down adjustment of a family of p-values."""
    order = sorted(p_values, key=lambda key: p_values[key])
    count = len(order)
    adjusted: dict[str, float] = {}
    running = 0.0
    for position, key in enumerate(order):
        value = min(1.0, (count - position) * p_values[key])
        running = max(running, value)
        adjusted[key] = running
    return adjusted


__all__ = [
    "ALPHA",
    "Friedman",
    "SeedSummary",
    "average_ranks",
    "friedman",
    "holm",
    "nemenyi_cd",
    "seed_summary",
    "wilcoxon",
]
