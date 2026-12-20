"""Intervals and test details of the second-round analyses (ADR-040; needs scipy).

Over the folds of repeated cross-validation
    The 100 fold values (10 seeds × 10 folds) share their training objects, so they are not
    independent and the usual t interval is too short. :func:`corrected_interval` is the corrected
    resampled t of Nadeau and Bengio (Machine Learning 52 (2003) 239–281) in the form that Bouckaert
    and Frank (PAKDD 2004) recommend for repeated cross-validation: the variance of the mean is
    s²·(1/(r·K) + n_test/n_train) instead of s²/(r·K), with r·K − 1 degrees of freedom. The factor
    is an approximation: no unbiased estimate of that variance exists.
Over the datasets
    :func:`bootstrap_medians` — the percentile bootstrap of a median over datasets;
    :func:`signed_rank` — the details of the two-sided Wilcoxon signed-rank test and the
    Hodges–Lehmann estimate with the interval that belongs to the test;
    :func:`friedman_detail` — the Friedman statistic with and without the tie correction and the
    Iman–Davenport F.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from eps_cis.services.revision import stats

try:
    from scipy import stats as _scipy
except ImportError as error:  # pragma: no cover - scipy is in the analysis extra
    raise ImportError(
        "the statistics of eps-cis revision2 need scipy: pip install eps-cis[analysis]"
    ) from error

LEVEL = 0.95
"""The confidence level of every interval."""
RESAMPLES = 10_000
"""Bootstrap resamples of the datasets."""
BOOTSTRAP_SEED = 20261220
"""The seed of the bootstrap: the same resamples serve every method and every k."""


# ---------------------------------------------------------------------- over the folds


@dataclass(frozen=True)
class MeanInterval:
    """The mean of the fold values with the corrected and the naive 95 % interval."""

    n: int
    """The fold values used (those that are finite)."""
    mean: float
    low: float
    """The corrected resampled t interval."""
    high: float
    naive_low: float
    """The t interval that takes the folds as independent."""
    naive_high: float
    dropped: int = 0
    """Fold values left out because they are not finite (the MAE of T is 0 in the fold)."""


def corrected_interval(
    values: npt.ArrayLike, test_train: npt.ArrayLike, level: float = LEVEL
) -> MeanInterval:
    """The mean of r·K fold values with the corrected resampled t interval.

    Args:
        values: One value per fold of every repetition (r·K values).
        test_train: n_test/n_train of the same folds; their mean enters the correction (the fold
            sizes differ by at most one object).
        level: The confidence level.
    """
    data = np.asarray(values, dtype=np.float64).ravel()
    ratio = np.broadcast_to(np.asarray(test_train, dtype=np.float64).ravel(), data.shape)
    finite = np.isfinite(data)
    dropped = int(data.size - finite.sum())
    data, ratio = data[finite], ratio[finite]
    n = int(data.size)
    nan = float("nan")
    if n == 0:
        return MeanInterval(0, nan, nan, nan, nan, nan, dropped)
    mean = float(data.mean())
    if n == 1:
        return MeanInterval(1, mean, nan, nan, nan, nan, dropped)
    variance = float(data.var(ddof=1))
    quantile = float(_scipy.t.ppf(0.5 + level / 2, n - 1))
    half = quantile * math.sqrt((1 / n + float(ratio.mean())) * variance)
    naive = quantile * math.sqrt(variance / n)
    return MeanInterval(n, mean, mean - half, mean + half, mean - naive, mean + naive, dropped)


# ---------------------------------------------------------------------- over the datasets


def bootstrap_indices(
    n: int, resamples: int = RESAMPLES, seed: int = BOOTSTRAP_SEED
) -> npt.NDArray[np.int64]:
    """``resamples`` samples of n datasets with replacement, shape (resamples, n)."""
    rng = np.random.default_rng(np.random.SeedSequence([seed]))
    return rng.integers(0, n, size=(resamples, n), dtype=np.int64)


def bootstrap_medians(
    values: npt.ArrayLike, indices: npt.NDArray[np.int64], level: float = LEVEL
) -> tuple[float, float, float]:
    """The median of ``values`` over the datasets and its percentile bootstrap interval."""
    data = np.asarray(values, dtype=np.float64)
    medians = np.median(data[indices], axis=1)
    low, high = np.quantile(medians, [0.5 - level / 2, 0.5 + level / 2])
    return float(np.median(data)), float(low), float(high)


def signed_rank_counts(n: int) -> npt.NDArray[np.float64]:
    """How many of the 2ⁿ sign patterns give W⁺ = 0, 1, …, n(n + 1)/2 (no ties, no zeros)."""
    counts = np.zeros(n * (n + 1) // 2 + 1, dtype=np.float64)
    counts[0] = 1.0
    for rank in range(1, n + 1):
        shifted = np.zeros_like(counts)
        shifted[rank:] = counts[:-rank]
        counts = counts + shifted
    return counts


@dataclass(frozen=True)
class SignedRank:
    """The two-sided Wilcoxon signed-rank test of D against another method, in detail."""

    n: int
    """The datasets compared."""
    lower: int
    """Datasets where D is lower (better)."""
    higher: int
    tied: int
    """Datasets with equal values: dropped by the test (Wilcoxon's treatment)."""
    statistic: float
    """W = min(W⁺, W⁻), as scipy gives it for the two-sided test."""
    p_value: float
    """The unadjusted two-sided p."""
    exact: bool
    """Whether p is exact (no zero difference and no tied |difference|)."""
    estimate: float
    """The Hodges–Lehmann estimate of the difference D − other (the median of the Walsh means)."""
    low: float
    high: float
    """The interval that belongs to the test."""
    coverage: float
    """The exact coverage of the interval without ties (≥ 0.95)."""
    tied_ranks: int
    """Non-zero differences whose absolute value is tied with another."""


def signed_rank(
    first: Sequence[float], second: Sequence[float], level: float = LEVEL
) -> SignedRank:
    """The signed-rank test of ``first − second`` with the Hodges–Lehmann estimate and interval.

    The interval inverts the exact test: with the M = n(n + 1)/2 Walsh means (dᵢ + dⱼ)/2, i ≤ j, in
    ascending order, its ends are the c-th smallest and the c-th largest, c the smallest integer
    with P(W⁺ ≤ c) ≥ (1 − level)/2. All n differences enter the Walsh means, zeros included: a zero
    is an ordinary value for every shift other than 0. With ties the null distribution without ties
    is kept, so the coverage is then approximate. The p-value is that of round 1
    (:func:`eps_cis.services.revision.stats.wilcoxon`).
    """
    x = np.asarray(first, dtype=np.float64)
    y = np.asarray(second, dtype=np.float64)
    d = x - y
    n = int(d.size)
    statistic, p_value = stats.wilcoxon(x.tolist(), y.tolist())
    i, j = np.triu_indices(n)
    walsh = np.sort((d[i] + d[j]) / 2)
    cumulative = np.cumsum(signed_rank_counts(n)) / 2.0**n
    c = max(1, int(np.searchsorted(cumulative, (1 - level) / 2, side="left")))
    magnitude = np.abs(d[d != 0])
    _, multiplicity = np.unique(magnitude, return_counts=True)
    tied_ranks = int(multiplicity[multiplicity > 1].sum())
    zeros = int(np.sum(d == 0))
    return SignedRank(
        n=n,
        lower=int(np.sum(d < 0)),
        higher=int(np.sum(d > 0)),
        tied=zeros,
        statistic=statistic,
        p_value=p_value,
        exact=zeros == 0 and tied_ranks == 0,
        estimate=float(np.median(walsh)),
        low=float(walsh[c - 1]),
        high=float(walsh[walsh.size - c]),
        coverage=float(1 - 2 * cumulative[c - 1]),
        tied_ranks=tied_ranks,
    )


@dataclass(frozen=True)
class FriedmanDetail:
    """The Friedman test with and without the tie correction, and the Iman–Davenport F."""

    datasets: int
    methods: int
    statistic: float
    """χ² with the tie correction (the statistic of Table R2)."""
    p_value: float
    uncorrected: float
    """χ² without the tie correction, from the unrounded mean ranks."""
    uncorrected_p: float
    from_rounded_ranks: float
    """χ² without the correction from the mean ranks rounded to 2 decimals (for checking)."""
    correction: float
    """The divisor C = 1 − Σ(t³ − t)/(N·k·(k² − 1)); χ² = uncorrected/C."""
    iman_davenport: float
    """F = (N − 1)χ²/(N(k − 1) − χ²) from the tie-corrected χ²."""
    iman_davenport_p: float
    df1: int
    df2: int
    ranks: Mapping[str, float]
    critical_difference: float
    ties: Mapping[int, tuple[tuple[str, ...], ...]]
    """Dataset (position) → the groups of methods that share a rank."""


def _chi2(ranks: npt.NDArray[np.float64], n: int) -> float:
    k = ranks.size
    return float(12 * n / (k * (k + 1)) * (np.sum(ranks**2) - k * (k + 1) ** 2 / 4))


def friedman_detail(table: Mapping[str, Sequence[float]]) -> FriedmanDetail:
    """The Friedman test of methods (keys) over datasets, every quantity a reader can check."""
    names = list(table)
    found = stats.friedman(table)
    matrix = np.column_stack([np.asarray(table[name], dtype=np.float64) for name in names])
    n, k = matrix.shape
    ranks = stats.average_ranks(matrix)
    ties: dict[int, tuple[tuple[str, ...], ...]] = {}
    total = 0
    for row in range(n):
        groups = []
        for value in np.unique(matrix[row]):
            members = np.flatnonzero(matrix[row] == value)
            if members.size > 1:
                groups.append(tuple(names[m] for m in members))
                total += int(members.size) ** 3 - int(members.size)
        if groups:
            ties[row] = tuple(groups)
    uncorrected = _chi2(ranks, n)
    df1, df2 = k - 1, (k - 1) * (n - 1)
    f = (n - 1) * found.statistic / (n * (k - 1) - found.statistic)
    return FriedmanDetail(
        datasets=n,
        methods=k,
        statistic=found.statistic,
        p_value=found.p_value,
        uncorrected=uncorrected,
        uncorrected_p=float(_scipy.chi2.sf(uncorrected, df1)),
        from_rounded_ranks=_chi2(np.round(ranks, 2), n),
        correction=1 - total / (n * k * (k**2 - 1)),
        iman_davenport=f,
        iman_davenport_p=float(_scipy.f.sf(f, df1, df2)),
        df1=df1,
        df2=df2,
        ranks=found.ranks,
        critical_difference=found.critical_difference,
        ties=ties,
    )


__all__ = [
    "BOOTSTRAP_SEED",
    "LEVEL",
    "RESAMPLES",
    "FriedmanDetail",
    "MeanInterval",
    "SignedRank",
    "bootstrap_indices",
    "bootstrap_medians",
    "corrected_interval",
    "friedman_detail",
    "signed_rank",
    "signed_rank_counts",
]
