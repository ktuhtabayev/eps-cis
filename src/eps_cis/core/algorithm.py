r"""Steps 2–7 of ε-CIS: the queue, the set L, Step 5a / 5b and the output R, D.

One iteration (the definition, readings in :mod:`.readings`):

Step 2
    queue = the objects of D with r > 0 by r ascending (1/r descending), equal r by reading T;
    negative r (blocked) are ignored and r = 0 never enters; an empty queue goes to Step 7.
Step 3
    Sᵢ = the first object of the queue.
Step 4
    L = {Sⱼ ∈ D | ρ(Sⱼ, Sᵢ) < r(Sⱼ) and g(Sⱼ) > 1} — signed r (B = 1) or |r| (B = 2), "<" (C = 1)
    or "≤" (C = 2). Sᵢ itself is always in L, so |L| ≥ 1.
Step 5a
    |L| = 1: D = D \ {Sᵢ}, R = R ∪ {Sᵢ}.
Step 5b
    |L| > 1: r(Sᵢ) ← −r(Sᵢ) (blocked); for every Sⱼ ∈ L \ {Sᵢ}, in ascending index: g(Sⱼ) − 1, and
    g(Sⱼ) = 1 moves Sⱼ from D to R.
Step 6
    back to Step 2 while D holds an object with r > 0.
Step 7
    R — «селектированных объектов» (``selected``); D = E₀ \ R — «результирующая сокращенная
    выборка» (``reduced``), ADR-005.

Every iteration removes or blocks Sᵢ, so the loop ends after at most m iterations. The output
can be empty: when every candidate meets |L| = 1, every waiting object is removed and D holds only
the idle objects — none at all when every object has an ε-neighbour (:attr:`EpsCISResult.empty`).

An experimental option outside the 16 variants (``decrement``, ADR-034) lowers in Step 5b only the
members Sⱼ of L \\ {Sᵢ} whose target neighbourhood N(j) holds Sᵢ (|yⱼ − yᵢ| < ε); the definition
lowers every member.

The trace
(:class:`Iteration`) records only what changes; :meth:`EpsCISResult.state_after` replays it into
the full state of any iteration, as the six-object example's *ε-CIS Iterations* blocks show it.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import StrEnum
from functools import cached_property

import numpy as np
import numpy.typing as npt

from eps_cis.core.arrays import BoolArray, FloatArray, IntArray, as_float_vector, readonly
from eps_cis.core.characteristics import DEFAULT_P, Characteristics, compute_characteristics
from eps_cis.core.readings import LITERAL, BlockedCover, Boundary, Readings
from eps_cis.errors import AlgorithmUndefinedError

logger = logging.getLogger(__name__)


class Decision(StrEnum):
    """What Step 5 did with the selected object (the six-object example's text)."""

    REMOVE = "5a"
    """|L| = 1 → Step 5a: Sᵢ removed to R."""
    CORRECT = "5b"
    """|L| > 1 → Step 5b: Sᵢ blocked, counters corrected."""

    @property
    def text(self) -> str:
        """``|L| = 1 → Step 5a: Sᵢ removed to R`` — the six-object example's decision line."""
        if self is Decision.REMOVE:
            return "|L| = 1 → Step 5a: Sᵢ removed to R"
        return "|L| > 1 → Step 5b: Sᵢ blocked, counters corrected"


STOP_TEXT = "Step 6 · stop — D has no object with r > 0"
"""The decision line of a block with an empty queue."""


class Decrement(StrEnum):
    r"""Which members of L \ {Sᵢ} lose one unit of their counter in Step 5b (ADR-034)."""

    ALL = "all"
    """Every member — the definition (all 16 variants)."""
    TARGET_NEIGHBOURS = "target-neighbours"
    """Experimental, outside the 16 variants: only the Sⱼ whose N(j) holds Sᵢ (|yⱼ − yᵢ| < ε)."""


@dataclass(frozen=True, eq=False)
class Iteration:
    """What one iteration changed (Steps 2–6)."""

    t: int
    """1-based iteration number."""
    selected: int
    """Step 3: the 0-based index of Sᵢ."""
    L: IntArray
    """Step 4: the members of L in ascending index (Sᵢ included)."""
    decision: Decision
    """Step 5a or 5b."""
    lowered: IntArray
    """Step 5b: the objects whose counter decreased (L \\ {Sᵢ}), ascending; empty for 5a."""
    g_before: IntArray
    """Their counters before the decrease (after = before − 1)."""
    removed: IntArray
    """The objects moved to R in this iteration, ascending (Sᵢ for 5a; g fell to 1 for 5b)."""
    queue_length: int
    """The length of the queue of Step 2 before the selection."""

    def __post_init__(self) -> None:
        """Freeze the arrays."""
        for value in (self.L, self.lowered, self.g_before, self.removed):
            readonly(value)

    @property
    def size(self) -> int:
        """|L|."""
        return int(self.L.size)

    @property
    def blocked(self) -> bool:
        """Whether Sᵢ was blocked (Step 5b)."""
        return self.decision is Decision.CORRECT

    @property
    def changes(self) -> tuple[tuple[int, int, int], ...]:
        """``(j, before, after)`` of every decreased counter — ``S₁: 4 → 3``."""
        return tuple(
            (int(j), int(before), int(before) - 1)
            for j, before in zip(self.lowered, self.g_before, strict=True)
        )

    @property
    def removals(self) -> tuple[tuple[int, str], ...]:
        """``(j, step)`` of every object moved to R — ``S₃ (5b)``."""
        return tuple((int(j), self.decision.value) for j in self.removed)


@dataclass(frozen=True, eq=False)
class State:
    """The full state of the run after an iteration (or at the start)."""

    in_d: BoolArray
    """Objects still in D."""
    g: IntArray
    """The counters g."""
    r: FloatArray
    """The signed radii (negative = blocked)."""

    def __post_init__(self) -> None:
        """Freeze the arrays."""
        for value in (self.in_d, self.g, self.r):
            readonly(value)

    @property
    def in_r(self) -> BoolArray:
        """Objects in R."""
        return ~self.in_d

    @property
    def queue_mask(self) -> BoolArray:
        """Step 2: the objects in D with r > 0."""
        return self.in_d & (self.r > 0)


def radius_used(r: FloatArray, readings: Readings) -> FloatArray:
    """Step 4 — the radius compared: the signed r(Sⱼ) (B = 1) or |r(Sⱼ)| (B = 2)."""
    return r if readings.blocked_cover is BlockedCover.DROPPED else np.abs(r)


def covers(rho_to_i: FloatArray, radius: FloatArray, readings: Readings) -> BoolArray:
    """Step 4 — Sᵢ inside the sphere of Sⱼ: ρ(Sⱼ, Sᵢ) < radius (≤ under C = 2)."""
    if readings.boundary is Boundary.STRICT:
        return rho_to_i < radius
    return rho_to_i <= radius


def neighbourhood(
    rho_to_i: FloatArray, state: State, readings: Readings
) -> tuple[BoolArray, FloatArray, BoolArray]:
    """Step 4 — L = {Sⱼ ∈ D | ρ(Sⱼ, Sᵢ) < r(Sⱼ) and g(Sⱼ) > 1} of the current state.

    Returns:
        The mask of L, the radii used and the mask of the spheres that hold Sᵢ.
    """
    radius = radius_used(state.r, readings)
    inside = covers(rho_to_i, radius, readings)
    return state.in_d & inside & (state.g > 1), radius, inside


@dataclass(frozen=True, eq=False)
class EpsCISResult:
    """The run of ε-CIS: Step 1, the trace of Steps 2–6 and the output of Step 7."""

    characteristics: Characteristics
    """ε and Step 1."""
    readings: Readings
    """The readings of the open points."""
    rho: FloatArray
    """ρ of the objects run (Step 0)."""
    iterations: tuple[Iteration, ...]
    """One record per iteration."""
    selected: IntArray
    """Step 7: R — the selected (removed) objects, ascending."""
    reduced: IntArray
    """Step 7: D = E₀ \\ R — the reduced sample, ascending."""
    final: State
    """The state after the last iteration."""
    decrement: Decrement = Decrement.ALL
    """Step 5b's counters: ``all`` (the definition) or the experimental ``target-neighbours``."""

    def __post_init__(self) -> None:
        """Freeze the arrays."""
        for value in (self.rho, self.selected, self.reduced):
            readonly(value)

    @property
    def m(self) -> int:
        """Number of objects."""
        return self.characteristics.m

    @property
    def epsilon(self) -> float:
        """ε in use."""
        return self.characteristics.epsilon

    @property
    def p(self) -> int:
        """The divisor p of ε."""
        return self.characteristics.p

    @property
    def empty(self) -> bool:
        r"""Whether the reduced sample D = E₀ \ R is empty (every object was removed)."""
        return self.reduced.size == 0

    @property
    def removed_as_candidates(self) -> IntArray:
        """A: the candidates removed with |L| = 1 (Step 5a), ascending."""
        found = [r.selected for r in self.iterations if r.decision is Decision.REMOVE]
        return np.array(sorted(found), dtype=np.int64)

    @property
    def blocked_candidates(self) -> IntArray:
        """B: the candidates blocked with |L| > 1 (Step 5b), ascending."""
        found = [r.selected for r in self.iterations if r.decision is Decision.CORRECT]
        return np.array(sorted(found), dtype=np.int64)

    @property
    def removed_by_counters(self) -> IntArray:
        """C: the objects removed because their counter fell to 1 (Step 5b), ascending."""
        found = [
            int(j) for r in self.iterations if r.decision is Decision.CORRECT for j in r.removed
        ]
        return np.array(sorted(found), dtype=np.int64)

    @property
    def idle(self) -> IntArray:
        """I₀: the objects with r = 0 — never in the queue; with C = 1 they stay in D."""
        return self.never_queued

    @property
    def blocked(self) -> IntArray:
        """Objects blocked in Step 5b that stayed in D (r < 0 at the end)."""
        return np.flatnonzero(self.final.in_d & (self.final.r < 0)).astype(np.int64)

    @property
    def never_queued(self) -> IntArray:
        """Objects with r = 0: never in the queue; with C = 1 they stay in D."""
        return np.flatnonzero(self.characteristics.r == 0).astype(np.int64)

    def initial_state(self) -> State:
        """The state of Step 1: D = E₀, g and r of Step 1."""
        c = self.characteristics
        return State(np.ones(self.m, dtype=bool), c.g.copy(), c.r.copy())

    def state_after(self, t: int) -> State:
        """The state after iteration ``t`` (0 = the start), replayed from the trace.

        Raises:
            IndexError: ``t`` is outside 0 … number of iterations.
        """
        if not 0 <= t <= len(self.iterations):
            raise IndexError(f"iteration {t} is outside 0 … {len(self.iterations)}")
        if t == len(self.iterations):
            return self.final
        start = self.initial_state()
        in_d, g, r = start.in_d.copy(), start.g.copy(), start.r.copy()
        for record in self.iterations[:t]:
            _apply(record, in_d, g, r)
        return State(in_d, g, r)

    def queue_before(self, t: int) -> IntArray:
        """Step 2 of iteration ``t`` (1-based): the queue in its order."""
        state = self.state_after(t - 1)
        order = self.characteristics.order
        return order[state.queue_mask[order]].astype(np.int64)

    @cached_property
    def counter_history(self) -> IntArray:
        """G after every iteration: row 0 = Step 1, row t = after iteration t."""
        return self._history()[0]

    @cached_property
    def radius_history(self) -> FloatArray:
        """The signed r after every iteration: row 0 = Step 1, row t = after iteration t."""
        return self._history()[1]

    @cached_property
    def membership_history(self) -> BoolArray:
        """In D after every iteration: row 0 = Step 1, row t = after iteration t."""
        return self._history()[2]

    def _history(self) -> tuple[IntArray, FloatArray, BoolArray]:
        start = self.initial_state()
        in_d, g, r = start.in_d.copy(), start.g.copy(), start.r.copy()
        gs, rs, ds = [g.copy()], [r.copy()], [in_d.copy()]
        for record in self.iterations:
            _apply(record, in_d, g, r)
            gs.append(g.copy())
            rs.append(r.copy())
            ds.append(in_d.copy())
        return readonly(np.array(gs)), readonly(np.array(rs)), readonly(np.array(ds))

    def decrease_counts(self) -> IntArray:
        """How many iterations decreased each counter (the trace's last summary row)."""
        counts = np.zeros(self.m, dtype=np.int64)
        for record in self.iterations:
            counts[record.lowered] += 1
        return counts

    def removal_steps(self) -> dict[int, tuple[int, str]]:
        """Object → (iteration, ``5a`` | ``5b``) for every object of R."""
        steps: dict[int, tuple[int, str]] = {}
        for record in self.iterations:
            for j, step in record.removals:
                steps[j] = (record.t, step)
        return steps


def _apply(record: Iteration, in_d: BoolArray, g: IntArray, r: FloatArray) -> None:
    """Replay one iteration onto the state arrays (in place)."""
    if record.decision is Decision.CORRECT:
        r[record.selected] = -r[record.selected]
        g[record.lowered] -= 1
    in_d[record.removed] = False


def run_steps(
    characteristics: Characteristics,
    rho: npt.ArrayLike,
    readings: Readings = LITERAL,
    *,
    decrement: Decrement | str = Decrement.ALL,
) -> EpsCISResult:
    """Steps 2–7 of ε-CIS on the characteristics of Step 1.

    Args:
        characteristics: ε and Step 1 (``compute_characteristics``); its readings A and T
            must be those of ``readings``.
        rho: ρ of the objects run (Step 0).
        readings: The readings; B and C act here.
        decrement: ``all`` (the definition) or the experimental ``target-neighbours`` (ADR-034).

    Raises:
        AlgorithmUndefinedError: ``rho`` does not match the characteristics.
    """
    matrix = np.asarray(rho, dtype=np.float64)
    only_close = Decrement(decrement) is Decrement.TARGET_NEIGHBOURS
    c = characteristics
    m = c.m
    if matrix.shape != (m, m):
        raise AlgorithmUndefinedError(f"ρ has shape {matrix.shape} for {m} objects")
    in_d = np.ones(m, dtype=bool)
    g = c.g.copy()
    r = c.r.copy()
    order = c.order
    pointer = 0
    records: list[Iteration] = []
    while True:
        # Step 2/3: the first object of the static order still in D with r > 0; objects before
        # the pointer never come back (a blocked r stays negative, R is never left)
        while pointer < order.size and not (in_d[order[pointer]] and r[order[pointer]] > 0):
            pointer += 1
        if pointer >= order.size:
            break  # Step 6: D holds no object with r > 0 → Step 7
        i = int(order[pointer])
        state = State(in_d.copy(), g.copy(), r.copy())
        members, _, _ = neighbourhood(matrix[:, i], state, readings)
        L = np.flatnonzero(members).astype(np.int64)
        if L.size == 0:  # pragma: no cover - Sᵢ ∈ L always (ρ = 0 < r(Sᵢ), g(Sᵢ) ≥ 2)
            raise AlgorithmUndefinedError(f"L is empty for S{i + 1}, which cannot happen")
        if L.size == 1:
            decision = Decision.REMOVE
            lowered = np.empty(0, dtype=np.int64)
            before = np.empty(0, dtype=np.int64)
            removed = np.array([i], dtype=np.int64)
            in_d[i] = False
        else:
            decision = Decision.CORRECT
            r[i] = -r[i]
            lowered = L[i != L]
            if only_close:
                lowered = lowered[c.close[lowered, i]]
            before = g[lowered].copy()
            g[lowered] -= 1
            removed = lowered[g[lowered] == 1]
            in_d[removed] = False
        records.append(
            Iteration(
                t=len(records) + 1,
                selected=i,
                L=L,
                decision=decision,
                lowered=lowered,
                g_before=before,
                removed=removed,
                queue_length=int(np.sum(state.queue_mask)),
            )
        )
    selected = np.flatnonzero(~in_d).astype(np.int64)
    reduced = np.flatnonzero(in_d).astype(np.int64)
    logger.debug(
        "ε-CIS run",
        extra={"m": m, "iterations": len(records), "selected": int(selected.size)},
    )
    if m and reduced.size == 0:
        logger.warning("the reduced sample D is empty: every object was removed", extra={"m": m})
    return EpsCISResult(
        characteristics=c,
        readings=readings,
        rho=matrix,
        iterations=tuple(records),
        selected=selected,
        reduced=reduced,
        final=State(in_d, g, r),
        decrement=Decrement(decrement),
    )


def run_eps_cis(
    rho: npt.ArrayLike,
    y: npt.ArrayLike,
    *,
    p: int = DEFAULT_P,
    readings: Readings = LITERAL,
    decimals: int = 10,
    decrement: Decrement | str = Decrement.ALL,
) -> EpsCISResult:
    """ε-CIS on a distance matrix and a target: ε, Step 1, Steps 2–7.

    Args:
        rho: ρ of the objects run (Step 0), shape (m, m).
        y: Their targets.
        p: The divisor of ε (an integer ≥ 2).
        readings: The readings of the open points (literal by default).
        decimals: Rounding of the distances (and of the closeness test).
        decrement: Step 5b's counters — ``all`` (the definition) or the experimental
            ``target-neighbours`` (ADR-034).

    Raises:
        ConfigError: p is not an integer ≥ 2.
        AlgorithmUndefinedError: ε ≤ 0 or the sizes disagree.
    """
    values = as_float_vector(y)
    if values.size < 2:
        raise AlgorithmUndefinedError("ε-CIS needs at least two objects")
    characteristics = compute_characteristics(
        rho, values, p=p, readings=readings, decimals=decimals
    )
    return run_steps(characteristics, rho, readings, decrement=decrement)
