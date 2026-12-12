r"""The 18 cases of ε-CIS — the six-object example's *Case Checklist*.

Cases 1–4 come from Step 1 and Step 2, cases 5–14 from the iterations, cases 15–18 from the whole
run and the output of Step 7. Every case is detected from the run exactly as the checklist detects
it, with the iteration where it first occurs. Two cases cannot happen and are not listed: |L| = 0
(Sᵢ is always in its own L) and — under the literal reading B = 1 — a blocked object removed by
Step 5b.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from eps_cis.core.algorithm import EpsCISResult, neighbourhood
from eps_cis.core.arrays import BoolArray


@dataclass(frozen=True)
class CaseInfo:
    """One case of the checklist."""

    number: int
    """1 … 18."""
    text: str
    """What happens (the six-object example's wording)."""
    sheet: str
    """The sheet where the case is checked."""
    kind: str
    """``Step 1``, ``Step 2``, ``iteration`` or ``run`` — where it is decided."""
    why: str
    """Why it matters."""


CASES: tuple[CaseInfo, ...] = (
    CaseInfo(
        1,
        "An object with g = 1: no other object within ε in y → r = 0, it never enters the queue",
        "ε-CIS Characteristics",
        "Step 1",
        "Such an object cannot be selected and is never in L; it stays in D to the end",
    ),
    CaseInfo(
        2,
        "An object with g ≥ 2 and r > 0: it enters the queue",
        "ε-CIS Characteristics",
        "Step 1",
        "Only these objects are processed",
    ),
    CaseInfo(
        3,
        "An ε-far object (|yᵢ − yⱼ| ≥ ε) lies strictly inside a sphere (Sᵢ, r(Sᵢ))",
        "Hyperspheres (Step 1)",
        "Step 1",
        "The sphere is set by the target but filled by the features — the source of case 8",
    ),
    CaseInfo(
        4,
        "Two queue objects with equal r — Step 2 orders them by the index",
        "Priority Queue",
        "Step 2",
        "The text gives no tie rule; equal r comes from mutual farthest ε-neighbours",
    ),
    CaseInfo(
        5,
        "A blocked object (r < 0) waits in D and is skipped by a later queue",
        "ε-CIS Iterations",
        "iteration",
        "«Отрицательные значения r(Sᵢ) … игнорируются»",
    ),
    CaseInfo(
        6,
        "|L| = 1 → Step 5a: Sᵢ is removed to R (no other object of D covers it)",
        "ε-CIS Iterations",
        "iteration",
        "Step 5a",
    ),
    CaseInfo(
        7,
        "|L| > 1 → Step 5b: Sᵢ is blocked and the counters of L \\ {Sᵢ} are corrected",
        "ε-CIS Iterations",
        "iteration",
        "Step 5b",
    ),
    CaseInfo(
        8,
        "L contains an object Sⱼ that is ε-far from Sᵢ in y",
        "ε-CIS Iterations",
        "iteration",
        "L is decided by the spheres, not by the target",
    ),
    CaseInfo(
        9,
        "Sⱼ in D with ρ(Sⱼ, Sᵢ) = r(Sⱼ) > 0 is left out of L by the strict <",
        "ε-CIS Iterations",
        "iteration",
        "Reading C: Sᵢ is the farthest ε-neighbour of Sⱼ and lies on its sphere",
    ),
    CaseInfo(
        10,
        "A blocked Sⱼ with ρ(Sⱼ, Sᵢ) < |r(Sⱼ)| is left out of L because r(Sⱼ) < 0",
        "ε-CIS Iterations",
        "iteration",
        "Reading B: blocking by r ← −r hides the object from Step 4 for good",
    ),
    CaseInfo(
        11,
        "Step 5b lowers g(Sⱼ) and it stays above 1",
        "ε-CIS Iterations",
        "iteration",
        "Correction without removal",
    ),
    CaseInfo(
        12,
        "Step 5b lowers g(Sⱼ) to 1 → Sⱼ is removed to R",
        "ε-CIS Iterations",
        "iteration",
        "Removal by Step 5b",
    ),
    CaseInfo(
        13,
        "Two objects are removed to R in the same Step 5b",
        "ε-CIS Iterations",
        "iteration",
        "«Для каждого Sⱼ ∈ L \\ {Sᵢ}» — all of L is corrected",
    ),
    CaseInfo(
        14,
        "Step 5b removes an object that was never processed (it leaves the queue early)",
        "ε-CIS Iterations",
        "iteration",
        "Step 5b changes the queue of later iterations",
    ),
    CaseInfo(
        15,
        "One counter g(Sⱼ) is decreased in two different iterations",
        "ε-CIS Trace",
        "run",
        "State carried from one iteration to the next",
    ),
    CaseInfo(
        16,
        "Result: D = E₀ \\ R keeps a blocked (processed) object",
        "Output (R and D)",
        "Step 7",
        "Blocked objects never leave D (reading B = 1)",
    ),
    CaseInfo(
        17,
        "Result: D keeps an object that never entered the queue (r = 0)",
        "Output (R and D)",
        "Step 7",
        "Objects isolated in the target always stay in D",
    ),
    CaseInfo(
        18,
        "Result: R and D = E₀ \\ R are both non-empty",
        "Output (R and D)",
        "Step 7",
        "A usable split of the sample",
    ),
)
"""The 18 cases in the checklist's order."""


@dataclass(frozen=True)
class CaseResult:
    """Whether a case occurs in a run, and where first."""

    info: CaseInfo
    occurs: bool
    first: int | None
    """The first iteration (cases 5–14); ``None`` for the other cases."""
    per_iteration: tuple[bool, ...] = ()
    """Cases 5–14: whether it occurs in each iteration."""

    @property
    def where(self) -> str:
        """``Step 1``, ``2`` (the first iteration), ``run``, ``Step 7`` or ``—``."""
        if self.info.kind == "iteration":
            return str(self.first) if self.first is not None else "—"
        return self.info.kind


def iteration_flags(result: EpsCISResult, t: int) -> dict[int, bool]:
    """Cases 5–14 in iteration ``t`` (1-based), as the checklist's columns J … O detect them."""
    record = result.iterations[t - 1]
    before = result.state_after(t - 1)
    i = record.selected
    rho_to_i = result.rho[:, i]
    members, _, _ = neighbourhood(rho_to_i, before, result.readings)
    others = np.ones(result.m, dtype=bool)
    others[i] = False
    close_to_i: BoolArray = result.characteristics.close[i]
    lowered_after = record.g_before - 1
    removed_by_5b = record.removed if record.blocked else np.empty(0, dtype=np.int64)
    return {
        5: bool(np.any(before.in_d & (before.r < 0))),
        6: record.decision.value == "5a",
        7: record.blocked,
        8: bool(np.any(members & others & ~close_to_i)),
        9: bool(np.any(before.in_d & others & (before.r > 0) & (rho_to_i == before.r) & ~members)),
        10: bool(np.any(before.in_d & (before.r < 0) & (rho_to_i < np.abs(before.r)) & ~members)),
        11: bool(np.any(lowered_after > 1)),
        12: bool(np.any(lowered_after == 1)),
        13: removed_by_5b.size >= 2,
        14: bool(np.any(before.r[removed_by_5b] > 0)),
    }


def detect_cases(result: EpsCISResult) -> tuple[CaseResult, ...]:
    """The 18 cases of the checklist for a run (*Case Checklist*)."""
    c = result.characteristics
    m = result.m
    T = len(result.iterations)
    flags = [iteration_flags(result, t) for t in range(1, T + 1)]
    far_inside = (~c.close) & (result.rho < c.r[:, None])
    whole = {
        1: bool(np.any(c.g == 1)),
        2: bool(np.any(c.r > 0)),
        3: bool(np.any(far_inside)),
        4: bool(c.tied_pairs()),
        15: bool(np.any(result.decrease_counts() >= 2)),
        16: result.blocked.size > 0,
        17: bool(np.any(result.final.in_d & (c.r == 0))),
        18: 0 < result.selected.size < m,
    }
    found = []
    for info in CASES:
        if info.kind == "iteration":
            per = tuple(f[info.number] for f in flags)
            first = next((t + 1 for t, hit in enumerate(per) if hit), None)
            found.append(CaseResult(info, first is not None, first, per))
        else:
            found.append(CaseResult(info, whole[info.number], None))
    return tuple(found)
