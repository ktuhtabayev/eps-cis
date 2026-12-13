"""Baselines: established instance-selection methods for regression (ADR-030).

The evaluation (ADR-028) measures R and D of ε-CIS next to random subsets; the baselines add the
established methods of the literature, run on the same distances (the metric of the run) and
measured with the same k-NN regression and the same folds. A baseline returns the subset it keeps
— its training sample — in ascending index. The model inside every method is the k-NN mean with
k = 9 neighbours ordered by (ρ, index), as in the publications' experiments.

``regenn`` — Edited Nearest Neighbour for regression
    M. Kordos, M. Blachnik, "Instance Selection with Neural Networks for Regression Problems",
    ICANN 2012, LNCS 7553, pp. 263–270, doi:10.1007/978-3-642-33266-1_33 (Alg. 1). In dataset
    order, x is removed at once when |y − ŷ| > α·σ, ŷ and σ (sample standard deviation) over the k
    nearest neighbours of x in the current set; α = 5.
``regcnn`` — Condensed Nearest Neighbour for regression
    The same paper (Alg. 2): P = {x₁}; one pass; x is added to P when |y − ŷ| > α·σ, ŷ from the
    k nearest objects of P, σ over the k nearest neighbours of x in the sample; α = 0.25.
``discenn`` — discretization + ENN
    Á. Arnaiz-González, J. F. Díez-Pastor, J. J. Rodríguez, C. García-Osorio, "Instance selection
    for regression by discretization", Expert Systems with Applications 54 (2016) 340–350,
    doi:10.1016/j.eswa.2015.12.046: y in equal-width bins (1 … 10 bins, the number minimizing the
    leave-one-out entropy estimate), then Wilson's ENN on the bins (k = 9; a tied vote keeps).
``drop2-re``, ``drop3-re``, ``drop2-rt``, ``drop3-rt`` — DROP for regression
    The same authors, "Instance selection for regression: Adapting DROP", Neurocomputing 201
    (2016) 66–81, doi:10.1016/j.neucom.2016.04.003 (Alg. 2 and 4), on Wilson & Martinez's DROP2
    (Machine Learning 38 (2000) 257–286): (k + 1)-neighbour lists and associates; the error
    criterion (RE: remove x when Σ|y(a) − ŷ without x| ≤ Σ|y(a) − ŷ with x| over its associates)
    or the threshold criterion (RT: remove x when at least as many associates are predicted within
    α_D·σ without x as with it, α_D = 0.5); RT and DROP3 visit the objects by the distance to
    their nearest "enemy" (|y − y'| > α_E·σ), furthest first; DROP3 filters with RegENN first.
    α_E = 5 (DROP3-RE), 4 (DROP2-RT, DROP3-RT): the values reported for a k-NN regressor.
``crdisa`` — cognitive-reasoning instance selection (ADR-039)
    L. Yin, W. Cai, Z. Li, X. Hou, "A distributed instance selection algorithm based on cognitive
    reasoning for regression tasks", Applied Sciences 16 (2026) 913, doi:10.3390/app16020913
    (Eq. 4–8, Alg. 1–5), on one machine: the sample in two random halves; each half in turn holds
    the experts and the other the validation objects. Expert xᵢ predicts a validation object x
    by Eq. (4), ŷ = yᵢ + mean(yᵢ − yₚ) over the k nearest objects xₚ of x among the experts
    without xᵢ (the nearest difference vectors xᵢ − xₚ to xᵢ − x are the nearest xₚ to x); it is
    right when |ŷ − y| ≤ λ·σ, σ (n) over the k nearest neighbours of x in its own half (Eq. 5–6).
    The validation objects that more than half of the experts get right are reliable (Eq. 7);
    the experts right on more than half of them are kept (Eq. 8); the two halves' kept sets are
    joined. k = 9, λ = 2.5.
"""

from __future__ import annotations

import math
from typing import Any, Protocol

import numpy as np
import numpy.typing as npt
from pydantic import Field
from pydantic.dataclasses import dataclass as params_dataclass

from eps_cis.core.arrays import FloatArray, IntArray, as_float_vector
from eps_cis.core.registry import PARAMS_CONFIG, Registry
from eps_cis.errors import AlgorithmUndefinedError

MODEL_NEIGHBOURS = 9
"""k of the k-NN model inside the methods (the publications' value)."""
MAX_BINS = 10
"""DiscENN tries 1 … 10 equal-width bins."""
SUBMITTED = ("regenn", "regcnn", "discenn", "drop2-re", "drop3-re", "drop2-rt", "drop3-rt")
"""The seven baselines of the submitted article (release 0.1.0; ADR-029, ADR-039)."""
SEEDED = frozenset({"crdisa"})
"""The baselines that draw at random: they take a ``seed`` parameter (:func:`seeded_params`)."""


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


def _order(rho: FloatArray, i: int) -> IntArray:
    """The other objects by (ρ(xᵢ, ·), index)."""
    row = rho[i]
    index = np.arange(row.size)
    order = np.lexsort((index, row))
    return np.asarray(order[order != i], dtype=np.int64)


def _nearest(rho: FloatArray, i: int, alive: npt.NDArray[np.bool_], k: int) -> IntArray:
    """The k nearest objects of xᵢ among ``alive`` (xᵢ itself left out), by (ρ, index)."""
    order = _order(rho, i)
    return order[alive[order]][:k]


def _sigma(values: FloatArray) -> float:
    """The sample standard deviation (n − 1); NaN for fewer than two values."""
    return float(np.std(values, ddof=1)) if values.size > 1 else math.nan


def _threshold(alpha: float, values: FloatArray) -> float:
    """α·σ of the values; α itself when σ is undefined (the authors' code)."""
    sigma = _sigma(values)
    return alpha if math.isnan(sigma) else alpha * sigma


# ---------------------------------------------------------------------- RegENN and RegCNN


@params_dataclass(frozen=True, config=PARAMS_CONFIG)
class EnnParams:
    """Parameters of RegENN."""

    k: int = Field(default=MODEL_NEIGHBOURS, ge=1)
    """Neighbours of the model and of σ."""
    alpha: float = Field(default=5.0, gt=0.0)
    """θ = α·σ."""


def reg_enn(rho: FloatArray, y: FloatArray, params: EnnParams | None = None) -> IntArray:
    """RegENN (Kordos & Blachnik 2012, Alg. 1): sequential editing, removal at once."""
    chosen = params or EnnParams()
    alive = np.ones(y.size, dtype=bool)
    for i in range(y.size):
        neighbours = _nearest(rho, i, alive, chosen.k)
        if neighbours.size == 0:
            continue
        estimate = float(y[neighbours].mean())
        if abs(y[i] - estimate) > _threshold(chosen.alpha, y[neighbours]):
            alive[i] = False
    return np.flatnonzero(alive).astype(np.int64)


@BASELINES.register(
    "regenn",
    summary="RegENN (Kordos & Blachnik 2012): remove x when |y − ŷ| > α·σ of its k-NN",
    params_type=EnnParams,
)
def regenn(rho: FloatArray, y: FloatArray, params: EnnParams | None = None, /) -> IntArray:
    """RegENN: Edited Nearest Neighbour for regression (k = 9, α = 5)."""
    return reg_enn(rho, y, params)


@params_dataclass(frozen=True, config=PARAMS_CONFIG)
class CnnParams:
    """Parameters of RegCNN."""

    k: int = Field(default=MODEL_NEIGHBOURS, ge=1)
    """Neighbours of the model and of σ."""
    alpha: float = Field(default=0.25, gt=0.0)
    """θ = α·σ."""


@BASELINES.register(
    "regcnn",
    summary="RegCNN (Kordos & Blachnik 2012): add x to P when P predicts it worse than α·σ",
    params_type=CnnParams,
)
def regcnn(rho: FloatArray, y: FloatArray, params: CnnParams | None = None, /) -> IntArray:
    """RegCNN: Condensed Nearest Neighbour for regression (one pass from x₁; k = 9, α = 0.25)."""
    chosen = params or CnnParams()
    m = y.size
    kept = np.zeros(m, dtype=bool)
    if m == 0:
        return np.empty(0, dtype=np.int64)
    kept[0] = True
    everyone = np.ones(m, dtype=bool)
    for i in range(1, m):
        model = _nearest(rho, i, kept, chosen.k)
        estimate = float(y[model].mean())
        sample = _nearest(rho, i, everyone, chosen.k)
        if abs(y[i] - estimate) > _threshold(chosen.alpha, y[sample]):
            kept[i] = True
    return np.flatnonzero(kept).astype(np.int64)


# ---------------------------------------------------------------------- DiscENN


def entropy_bins(y: FloatArray, max_bins: int = MAX_BINS) -> int:
    """The number of equal-width bins (1 … max_bins) that minimizes the leave-one-out entropy.

    H(b) = −Σⱼ nⱼ·ln((nⱼ − 1)/w_b) over the non-empty bins, w_b = range/b; a bin with a single
    object rules b out (Weka's unsupervised discretization with bin optimization). Ties go to the
    smaller b; a constant target gives one bin.
    """
    lo, hi = float(y.min()), float(y.max())
    if hi <= lo:
        return 1
    best, best_h = 1, math.inf
    for bins in range(1, max_bins + 1):
        counts = np.bincount(bin_codes(y, bins), minlength=bins)
        filled = counts[counts > 0]
        if np.any(filled < 2):
            continue
        width = (hi - lo) / bins
        h = -float(np.sum(filled * np.log((filled - 1) / width)))
        if h < best_h:
            best, best_h = bins, h
    return best


def bin_codes(y: FloatArray, bins: int) -> IntArray:
    """The equal-width bin (0 … bins − 1) of every target; the maximum falls in the last bin."""
    lo, hi = float(y.min()), float(y.max())
    if hi <= lo or bins <= 1:
        return np.zeros(y.size, dtype=np.int64)
    codes = np.floor((y - lo) / (hi - lo) * bins).astype(np.int64)
    return np.clip(codes, 0, bins - 1)


@params_dataclass(frozen=True, config=PARAMS_CONFIG)
class DiscParams:
    """Parameters of DiscENN."""

    k: int = Field(default=MODEL_NEIGHBOURS, ge=1)
    """Neighbours of the vote."""
    max_bins: int = Field(default=MAX_BINS, ge=1)
    """The largest number of bins tried."""


@BASELINES.register(
    "discenn",
    summary="DiscENN (Arnaiz-González et al. 2016): y in equal-width bins, then ENN",
    params_type=DiscParams,
)
def discenn(rho: FloatArray, y: FloatArray, params: DiscParams | None = None, /) -> IntArray:
    """DiscENN: Wilson's ENN on the target binned into equal-width intervals (k = 9)."""
    chosen = params or DiscParams()
    codes = bin_codes(y, entropy_bins(y, chosen.max_bins))
    everyone = np.ones(y.size, dtype=bool)
    keep = np.ones(y.size, dtype=bool)
    for i in range(y.size):
        neighbours = _nearest(rho, i, everyone, chosen.k)
        if neighbours.size == 0:
            continue
        votes = np.bincount(codes[neighbours], minlength=int(codes.max()) + 1)
        keep[i] = votes[codes[i]] >= votes.max()  # a tied vote keeps the object
    return np.flatnonzero(keep).astype(np.int64)


# ---------------------------------------------------------------------- DROP for regression


@params_dataclass(frozen=True, config=PARAMS_CONFIG)
class DropParams:
    """Parameters of the DROP variants for regression."""

    k: int = Field(default=MODEL_NEIGHBOURS, ge=1)
    """Neighbours of the model; the lists hold k + 1."""
    alpha_d: float = Field(default=0.5, gt=0.0)
    """α_D of the threshold criterion (RT)."""
    alpha_e: float = Field(default=4.0, gt=0.0)
    """α_E: the RegENN filter of DROP3 and the threshold of the nearest enemy."""


class _Lists:
    """The (k + 1)-neighbour lists and the associates of Wilson & Martinez's DROP2."""

    def __init__(self, rho: FloatArray, alive: npt.NDArray[np.bool_], size: int) -> None:
        self.rho = rho
        self.alive = alive
        self.size = size
        m = rho.shape[0]
        self.orders: dict[int, npt.NDArray[np.int32]] = {}
        self.pointer: dict[int, int] = {}
        self.neighbours: dict[int, list[int]] = {}
        self.associates: dict[int, list[int]] = {i: [] for i in range(m)}
        for i in np.flatnonzero(alive):
            self.neighbours[int(i)] = []
            self._fill(int(i))
            for j in self.neighbours[int(i)]:
                self.associates[j].append(int(i))

    def _fill(self, i: int) -> list[int]:
        """Top the list of i up to ``size`` with the next alive objects; returns the new ones."""
        order = self.orders.get(i)
        if order is None:
            order = _order(self.rho, i).astype(np.int32)
            self.orders[i] = order
            self.pointer[i] = 0
        added = []
        members = self.neighbours[i]
        while len(members) < self.size and self.pointer[i] < order.size:
            j = int(order[self.pointer[i]])
            self.pointer[i] += 1
            if self.alive[j] and j not in members:
                members.append(j)
                added.append(j)
        return added

    def remove(self, x: int) -> None:
        """X leaves S: its associates replace it in their lists (x keeps its own associates)."""
        self.alive[x] = False
        for a in list(self.associates[x]):
            members = self.neighbours.get(a)
            if members is None or x not in members:
                continue
            members.remove(x)
            for new in self._fill(a):
                self.associates[new].append(a)


def _enemy_distances(
    rho: FloatArray, y: FloatArray, alive: npt.NDArray[np.bool_], k: int, alpha_e: float
) -> FloatArray:
    """Every object's distance to its nearest enemy: |y − y'| > α_E·σ of its k nearest (∞: none)."""
    distance = np.full(y.size, np.inf)
    for i in np.flatnonzero(alive):
        order = _order(rho, int(i))
        order = order[alive[order]]
        theta = _threshold(alpha_e, y[order[:k]])
        enemies = order[np.abs(y[order] - y[i]) > theta]
        if enemies.size:
            distance[i] = rho[i, enemies[0]]
    return distance


def _drop(
    rho: FloatArray,
    y: FloatArray,
    params: DropParams,
    *,
    criterion: str,
    filtered: bool,
    sort: bool,
) -> IntArray:
    alive = np.ones(y.size, dtype=bool)
    if filtered:
        alive[:] = False
        alive[reg_enn(rho, y, EnnParams(k=params.k, alpha=params.alpha_e))] = True
    visit = np.flatnonzero(alive)
    if sort:
        enemy = _enemy_distances(rho, y, alive, params.k, params.alpha_e)
        visit = visit[np.lexsort((visit, -enemy[visit]))]
    lists = _Lists(rho, alive, params.k + 1)
    for x in (int(v) for v in visit):
        if not alive[x]:  # pragma: no cover - every object is visited once
            continue
        with_score = 0.0
        without_score = 0.0
        for a in lists.associates[x]:
            members = lists.neighbours.get(a, [])
            if x not in members:
                continue
            targets = y[members]
            others = y[[j for j in members if j != x]]
            with_estimate = float(targets[: params.k].mean())
            without_estimate = float(others.mean()) if others.size else math.nan
            if criterion == "error":
                with_score += abs(y[a] - with_estimate)
                without_score += abs(y[a] - without_estimate) if others.size else math.inf
            else:
                theta = _threshold(params.alpha_d, targets)
                with_score += float(abs(y[a] - with_estimate) <= theta)
                without_score += float(others.size > 0 and abs(y[a] - without_estimate) <= theta)
        remove = (
            without_score <= with_score if criterion == "error" else without_score >= with_score
        )
        if remove:
            lists.remove(x)
    return np.flatnonzero(alive).astype(np.int64)


@params_dataclass(frozen=True, config=PARAMS_CONFIG)
class Drop3ReParams(DropParams):
    """Parameters of DROP3-RE: α_E = 5 (the RegENN filter and the nearest enemy)."""

    alpha_e: float = Field(default=5.0, gt=0.0)
    """α_E: the RegENN filter and the threshold of the nearest enemy."""


@BASELINES.register(
    "drop2-re",
    summary="DROP2-RE (Arnaiz-González et al. 2016): the error criterion, no sorting",
    params_type=DropParams,
)
def drop2_re(rho: FloatArray, y: FloatArray, params: DropParams | None = None, /) -> IntArray:
    """DROP2-RE: remove x when its associates are predicted no worse without it."""
    return _drop(rho, y, params or DropParams(), criterion="error", filtered=False, sort=False)


@BASELINES.register(
    "drop3-re",
    summary="DROP3-RE: RegENN filter, nearest-enemy order, the error criterion",
    params_type=Drop3ReParams,
)
def drop3_re(rho: FloatArray, y: FloatArray, params: DropParams | None = None, /) -> IntArray:
    """DROP3-RE: RegENN (α_E = 5) first, then DROP2-RE in the nearest-enemy order."""
    return _drop(rho, y, params or Drop3ReParams(), criterion="error", filtered=True, sort=True)


@BASELINES.register(
    "drop2-rt",
    summary="DROP2-RT: nearest-enemy order, the threshold criterion (α_D = 0.5, α_E = 4)",
    params_type=DropParams,
)
def drop2_rt(rho: FloatArray, y: FloatArray, params: DropParams | None = None, /) -> IntArray:
    """DROP2-RT: remove x when as many associates are within α_D·σ without it as with it."""
    return _drop(rho, y, params or DropParams(), criterion="threshold", filtered=False, sort=True)


@BASELINES.register(
    "drop3-rt",
    summary="DROP3-RT: RegENN filter, nearest-enemy order, the threshold criterion",
    params_type=DropParams,
)
def drop3_rt(rho: FloatArray, y: FloatArray, params: DropParams | None = None, /) -> IntArray:
    """DROP3-RT: RegENN (α_E = 4) first, then DROP2-RT."""
    return _drop(rho, y, params or DropParams(), criterion="threshold", filtered=True, sort=True)


# ---------------------------------------------------------------------- CRDISA


@params_dataclass(frozen=True, config=PARAMS_CONFIG)
class CrdisaParams:
    """Parameters of CRDISA."""

    k: int = Field(default=MODEL_NEIGHBOURS, ge=1)
    """Neighbours of the experts' reasoning and of the soft boundary."""
    alpha: float = Field(default=2.5, gt=0.0)
    """λ of the soft boundary λ·σ (Eq. 5)."""
    seed: int = Field(default=0, ge=0)
    """Seed of the two random halves."""


def _ranked(rho: FloatArray, rows: IntArray, among: IntArray, count: int) -> IntArray:
    """For every object of ``rows``, the first ``count`` objects of ``among`` by (ρ, index).

    ``among`` is ascending; an object of ``rows`` that is also in ``among`` is left out of its own
    row. Rows with fewer candidates are padded with −1.
    """
    distances = rho[np.ix_(rows, among)].copy()
    own = rows[:, None] == among[None, :]
    distances[own] = np.inf
    order = np.argsort(distances, axis=1, kind="stable")[:, :count]
    ranked = np.full((rows.size, count), -1, dtype=np.int64)
    ranked[:, : order.shape[1]] = among[order]
    available = among.size - own.sum(axis=1)
    ranked[np.arange(count)[None, :] >= available[:, None]] = -1
    return ranked


def _crdisa_pass(
    rho: FloatArray, y: FloatArray, experts: IntArray, checks: IntArray, chosen: CrdisaParams
) -> IntArray:
    """One pass of CRDISA (Alg. 1, lines 9–17): the experts kept on the validation objects."""
    k = chosen.k
    if experts.size == 0 or checks.size == 0:
        return np.empty(0, dtype=np.int64)
    # Eq. (5): the soft boundary λ·σ over the k nearest neighbours of x in its own half
    boundary_of = _ranked(rho, checks, checks, k)
    boundary = np.full(checks.size, -np.inf)
    for column, neighbours in enumerate(boundary_of):
        found = neighbours[neighbours >= 0]
        if found.size:
            boundary[column] = chosen.alpha * float(np.std(y[found]))
    # Eq. (4): expert xᵢ reasons from the k nearest experts of x without itself, so its estimate
    # 2yᵢ − mean(yₚ) uses the k nearest experts of x, or the (k + 1)-th instead of xᵢ itself
    nearest = _ranked(rho, checks, experts, k + 1)
    position = np.full(rho.shape[0], -1, dtype=np.int64)
    position[experts] = np.arange(experts.size)
    estimates = np.full((experts.size, checks.size), np.nan)
    for column in range(checks.size):
        row = nearest[column]
        first, spare = row[:k][row[:k] >= 0], row[k] if row.size > k else -1
        if first.size:
            estimates[:, column] = 2.0 * y[experts] - float(y[first].mean())
        for member in first:
            others = first[first != member]
            if spare >= 0:
                others = np.append(others, spare)
            if others.size:
                estimates[position[member], column] = 2.0 * y[member] - float(y[others].mean())
            else:
                estimates[position[member], column] = np.nan
    with np.errstate(invalid="ignore"):
        right = np.abs(estimates - y[checks][None, :]) <= boundary[None, :]
    # Eq. (7) and (8): reliable validation objects, then the experts right on most of them
    reliable = right.sum(axis=0) > experts.size / 2
    if not reliable.any():
        return np.empty(0, dtype=np.int64)
    score = right[:, reliable].sum(axis=1)
    return np.asarray(experts[score > reliable.sum() / 2], dtype=np.int64)


@BASELINES.register(
    "crdisa",
    summary="CRDISA (Yin et al. 2026): experts on random halves, soft boundaries, two votes",
    params_type=CrdisaParams,
)
def crdisa(rho: FloatArray, y: FloatArray, params: CrdisaParams | None = None, /) -> IntArray:
    """CRDISA (Alg. 1): two passes over random halves; the union of the experts kept."""
    chosen = params or CrdisaParams()
    m = y.size
    if m < 2:
        return np.arange(m, dtype=np.int64)
    order = np.random.default_rng(chosen.seed).permutation(m)
    first, second = np.sort(order[: m // 2]), np.sort(order[m // 2 :])
    kept = np.union1d(
        _crdisa_pass(rho, y, first, second, chosen), _crdisa_pass(rho, y, second, first, chosen)
    )
    return np.asarray(kept, dtype=np.int64)


def seeded_params(name: str, rng: np.random.Generator) -> dict[str, object] | None:
    """The parameters of a baseline in one run: a seed from ``rng`` when it draws at random."""
    if name not in SEEDED:
        return None
    return {"seed": int(rng.integers(2**62))}


def select_baseline(
    name: str,
    rho: npt.ArrayLike,
    y: npt.ArrayLike,
    params: dict[str, object] | None = None,
) -> IntArray:
    """The subset a baseline keeps from a sample, in ascending index.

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
