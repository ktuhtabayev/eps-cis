"""The computed cells of the six-object example's sheets, rebuilt from a run (``eps-cis validate``).

Every function returns cell → value for one sheet, at the example's own coordinates and with its
own text and rounding (``TEXT(…, "0.00")``, halves up). The hypersphere sheets are in
:mod:`.checks_spheres`.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise
from typing import Any

import numpy as np

from eps_cis.core.algorithm import STOP_TEXT, Iteration, State, neighbourhood, radius_used
from eps_cis.core.neighbours import neighbour_order, neighbour_ranks
from eps_cis.core.readings import LITERAL, EpsilonFormula, all_readings
from eps_cis.notation import (
    DASH,
    changes_text,
    fixed,
    object_name,
    object_order,
    object_set,
    removals_text,
)
from eps_cis.services.analysis import ReadingRun, compare_readings, p_sweep, with_readings
from eps_cis.services.example import cell_name
from eps_cis.services.experiment import step0
from eps_cis.services.validation import NA, Checker, Context, Expected

ITERATION_BLOCK = 26
"""Rows per block of *ε-CIS Iterations*; block t starts at row 5 + 26·(t − 1)."""
NEIGHBOUR_BLOCK = 12
"""Rows per object block of *Sorted Neighbors*; block i starts at row 12 + 12·i."""


def c(row: int, column: int) -> str:
    """``c(5, 2)`` → ``B5``."""
    return cell_name(row, column)


def names(context: Context) -> list[str]:
    """S₁ … Sₘ."""
    return [object_name(i) for i in range(context.m)]


def text0(value: float) -> str:
    """``TEXT(value, "0")``."""
    return fixed(value, 0)


def unit(context: Context) -> str:
    """The target's unit (``g``)."""
    return context.run.dataset.target_unit


# ---------------------------------------------------------------------- Parameters

LITERAL_STATUS = "✓ literal reading of the problem statement (default)"
"""Cell B22 of *Parameters*, quoted verbatim: the example's own wording, compared as text."""


def parameters(context: Context) -> Expected:
    """*Parameters*: N, min y, max y, the k check, both ε, the ε in use, the reading status."""
    c1 = context.run.result.characteristics
    y = context.run.dataset.y
    k = context.run.config.p  # the sheet calls the divisor k
    code = context.run.config.readings.example_code
    status = (
        LITERAL_STATUS
        if code == "111"
        else f"⚠ alternative reading {code} — compare with Readings (Switches)"
    )
    return {
        "B5": context.m,
        "B6": float(y.min()),
        "B7": float(y.max()),
        "B9": "✓ k is an integer ≥ 2" if k >= 2 else "⚠ k must be an integer ≥ 2",
        "B10": c1.epsilon_sum,
        "B11": c1.epsilon_range,
        "B12": c1.epsilon,
        "B15": context.m,
        "B22": status,
    }


# ---------------------------------------------------------------------- Dataset


def _nominal_columns(context: Context) -> list[int]:
    return [j for j in range(context.run.dataset.n) if not context.run.dataset.quantitative[j]]


def _quantitative_columns(context: Context) -> list[int]:
    return [j for j in range(context.run.dataset.n) if context.run.dataset.quantitative[j]]


def dataset(context: Context) -> Expected:
    """*Dataset*: the six objects, their types, the source-row check and the two views."""
    data = context.run.dataset
    rows = data.source_rows
    out: dict[str, Any] = {}
    for i in range(data.m):
        row = 5 + i
        for j in range(data.n):
            out[c(row, 3 + j)] = float(data.X[i, j])
        out[c(row, 3 + data.n)] = float(data.y[i])
    for j in range(data.n):
        out[c(11, 3 + j)] = data.type_flags[j]
    ascending = all(a < b for a, b in pairwise(rows))
    within = rows[0] >= 1 and rows[-1] <= context.full.m
    out["B13"] = (
        f"✓ {data.m} distinct source rows in ascending order"
        if ascending and within
        else f"⚠ the source rows must be distinct, ascending and between 1 and {context.full.m}"
    )
    quantitative = _quantitative_columns(context)
    nominal = _nominal_columns(context)
    for i in range(data.m):
        row = 17 + i
        out[c(row, 2)] = rows[i]
        for position, j in enumerate(quantitative):
            out[c(row, 3 + position)] = float(data.X[i, j])
        out[c(row, 3 + len(quantitative))] = float(data.y[i])
        row = 26 + i
        out[c(row, 2)] = rows[i]
        for position, j in enumerate(nominal):
            out[c(row, 3 + 2 * position)] = float(data.X[i, j])
            out[c(row, 4 + 2 * position)] = data.category(j, data.X[i, j])
    return out


def object_selection(context: Context) -> Expected:
    """*Object Selection*: the live table of the chosen objects (the search is not repeatable)."""
    data = context.run.dataset
    result = context.run.result
    processed = {record.selected: record for record in result.iterations}
    out: dict[str, Any] = {}
    species = data.n - 1
    for i in range(data.m):
        row = 17 + i
        out[c(row, 2)] = data.source_rows[i]
        out[c(row, 3)] = float(data.y[i])
        out[c(row, 4)] = data.category(species, data.X[i, species])
        out[c(row, 5)] = _final_set(context, i)
        record = processed.get(i)
        out[c(row, 6)] = record.t if record else DASH
        if record is not None:
            out[c(row, 7)] = record.decision.text
        elif result.characteristics.r[i] == 0:
            out[c(row, 7)] = "never processed (r = 0: never in the queue)"
        else:
            out[c(row, 7)] = "never processed (removed to R before its turn)"
    return out


def source_sheet(context: Context) -> Expected:
    """*Source Dataset (333)*: the column "Selected as" (S₁ … S₆ on the chosen rows)."""
    chosen = {row: object_name(i) for i, row in enumerate(context.run.dataset.source_rows)}
    return {f"I{4 + row}": chosen.get(row, "") for row in range(1, context.full.m + 1)}


def _final_set(context: Context, i: int) -> str:
    return (
        "R · selected (removed)"
        if i in set(context.run.result.selected.tolist())
        else "D · reduced sample"
    )


# ---------------------------------------------------------------------- Step 0


def normalized(context: Context) -> Expected:
    """*Normalized Dataset*: x′ for set I, the codes of set J, y; the type, min and max rows."""
    data = context.run.dataset
    unified = context.run.distances.unified
    out: dict[str, Any] = {}
    for i in range(data.m):
        for j in range(data.n):
            out[c(5 + i, 2 + j)] = float(unified[i, j])
        out[c(5 + i, 2 + data.n)] = float(data.y[i])
    for j in range(data.n):
        out[c(11, 2 + j)] = data.type_flags[j]
        quantitative = bool(data.quantitative[j])
        out[c(12, 2 + j)] = float(data.X[:, j].min()) if quantitative else DASH
        out[c(13, 2 + j)] = float(data.X[:, j].max()) if quantitative else DASH
    out[c(12, 2 + data.n)] = float(data.y.min())
    out[c(13, 2 + data.n)] = float(data.y.max())
    return out


def distances(context: Context) -> Expected:
    """*Zhuravlev Distances*: ρ and its two parts ρ_I and ρ_J."""
    step0 = context.run.distances
    m = context.m
    out: dict[str, Any] = {}
    parts = (
        (5, step0.matrix),
        (14, step0.quantitative_part),
        (23, step0.nominal_part),
    )
    for top, matrix in parts:
        if matrix is None:
            continue
        for i in range(m):
            for j in range(m):
                out[c(top + i, 2 + j)] = float(matrix[i, j])
    return out


def sorted_neighbours(context: Context) -> Expected:
    """*Sorted Neighbors*: the rank matrix and every object's neighbour block."""
    rho = context.run.distances.matrix
    c1 = context.run.result.characteristics
    y = context.run.dataset.y
    m = context.m
    ranks = neighbour_ranks(rho)
    order = neighbour_order(rho)
    out: dict[str, Any] = {}
    for i in range(m):
        for j in range(m):
            if i != j:
                out[c(5 + i, 2 + j)] = int(ranks[i, j])
    labels = names(context)
    for i in range(m):
        top = 12 + NEIGHBOUR_BLOCK * i
        out[c(top, 1)] = (
            f"{labels[i]}  ·  y = {text0(y[i])} {unit(context)}  ·  neighbours by ascending ρ  ·  "
            f"g = {c1.g[i]},  r = {fixed(c1.r[i], 4)}"
        )
        for rank, j in enumerate(order[i]):
            column = 2 + rank
            distance = float(rho[i, j])
            close = bool(c1.close[i, j])
            out[c(top + 2, column)] = labels[j]
            out[c(top + 3, column)] = int(j) + 1
            out[c(top + 4, column)] = distance
            out[c(top + 5, column)] = float(y[j])
            out[c(top + 6, column)] = float(abs(y[j] - y[i]))
            out[c(top + 7, column)] = int(close)
            out[c(top + 8, column)] = int(distance < c1.r[i])
            out[c(top + 9, column)] = "r" if close and distance == c1.r[i] else ""
    return out


# ---------------------------------------------------------------------- Step 1 and Step 2


def characteristics(context: Context) -> Expected:
    """*ε-CIS Characteristics*: g, r, 1/r, the queue position, N (ε-closeness) and M (spheres)."""
    c1 = context.run.result.characteristics
    y = context.run.dataset.y
    m = context.m
    labels = names(context)
    out: dict[str, Any] = {}
    for i in range(m):
        row = 5 + i
        out[c(row, 2)] = float(y[i])
        out[c(row, 3)] = int(c1.g[i])
        out[c(row, 4)] = float(c1.r[i])
        out[c(row, 5)] = "— (g = 1)" if c1.g[i] == 1 else labels[int(c1.farthest[i])]
        out[c(row, 6)] = float(c1.priority[i]) if c1.r[i] > 0 else DASH
        out[c(row, 7)] = int(c1.r[i] > 0)
        out[c(row, 8)] = int(c1.positions[i])
        out[c(row, 9)] = object_set(np.flatnonzero(c1.close[i]))
        if c1.g[i] == 1:
            note = (
                "g = 1 → r = 0: no other object within ε in y; "
                "never enters the queue and stays in D"
            )
        elif c1.positions[i] == 1:
            note = "first in the queue (smallest r)"
        else:
            note = f"waits in the queue at position {c1.positions[i]} (r = {fixed(c1.r[i], 4)})"
        out[c(row, 10)] = note
    for top, matrix in ((15, c1.close), (25, c1.inside)):
        for i in range(m):
            for j in range(m):
                out[c(top + i, 2 + j)] = int(matrix[i, j])
            out[c(top + i, 2 + m)] = int(matrix[i].sum())
        for j in range(m):
            out[c(top + m, 2 + j)] = int(matrix[:, j].sum())
    return out


def priority_queue(context: Context) -> Expected:
    """*Priority Queue*: the static order of all objects and what decided every adjacent pair."""
    c1 = context.run.result.characteristics
    y = context.run.dataset.y
    m = context.m
    labels = names(context)
    order = list(np.argsort(c1.positions, kind="stable"))
    out: dict[str, Any] = {}
    for position, i in enumerate(order):
        row = 5 + position
        out[c(row, 2)] = labels[i]
        out[c(row, 3)] = int(i) + 1
        out[c(row, 4)] = float(y[i])
        out[c(row, 5)] = int(c1.g[i])
        out[c(row, 6)] = float(c1.r[i])
        out[c(row, 7)] = float(c1.priority[i]) if c1.r[i] > 0 else DASH
        out[c(row, 8)] = "✓ r > 0" if c1.r[i] > 0 else "✗ r = 0 — never"
        if position + 1 < m:
            nxt = order[position + 1]
            if c1.r[i] > 0 and c1.r[nxt] > 0:
                decided = "r" if c1.r[i] < c1.r[nxt] else "index (equal r)"
            elif c1.r[i] > 0:
                decided = "queue ends here (next r = 0)"
            else:
                decided = DASH
            out[c(row, 9)] = decided
            out[c(row, 10)] = (
                f"{labels[i]} before {labels[nxt]}: r = {fixed(c1.r[i], 4)} for both — "
                "the smaller index goes first"
                if decided.startswith("index")
                else ""
            )
    return out


# ---------------------------------------------------------------------- Steps 2–7


@dataclass(frozen=True)
class Block:
    """One block of *ε-CIS Iterations*: the state before iteration t and what it did."""

    t: int
    before: State
    after: State
    record: Iteration | None
    """``None`` when the queue is empty (Step 6: stop)."""
    members: np.ndarray
    """Mask of L."""
    radius: np.ndarray
    """The radii used in Step 4."""
    inside: np.ndarray
    """Mask: Sᵢ inside the sphere of Sⱼ."""
    close: np.ndarray
    """Mask: ε-close to Sᵢ."""
    decreased: np.ndarray
    fell: np.ndarray
    removed: np.ndarray


def blocks(context: Context) -> list[Block]:
    """The m blocks of *ε-CIS Iterations* (blocks after the last iteration show the stop)."""
    result = context.run.result
    readings = result.readings
    m = context.m
    found = []
    for t in range(1, m + 1):
        record: Iteration | None = None
        if t <= len(result.iterations):
            record = result.iterations[t - 1]
            before = result.state_after(t - 1)
            after = result.state_after(t)
        else:
            before = after = result.final
        if record is None:
            radius = radius_used(before.r, readings)
            members = np.zeros(m, dtype=bool)
            inside = np.zeros(m, dtype=bool)
            close = np.zeros(m, dtype=bool)
        else:
            members, radius, inside = neighbourhood(
                result.rho[:, record.selected], before, readings
            )
            close = result.characteristics.close[record.selected]
        decreased = np.zeros(m, dtype=bool)
        removed = np.zeros(m, dtype=bool)
        if record is not None:
            decreased[record.lowered] = True
            removed[record.removed] = True
        fell = removed & decreased
        found.append(
            Block(
                t, before, after, record, members, radius, inside, close, decreased, fell, removed
            )
        )
    return found


def iterations(context: Context) -> Expected:
    """*ε-CIS Iterations*: one block of 26 rows per iteration (m blocks)."""
    result = context.run.result
    c1 = result.characteristics
    y = context.run.dataset.y
    m = context.m
    labels = names(context)
    code = context.run.config.readings.code
    out: dict[str, Any] = {
        "A3": (
            f"Settings: k = {context.run.config.p}  ·  ε = {fixed(c1.epsilon, 2)} {unit(context)}"
            f"  ·  readings A = {code[0]}, B = {code[1]}, C = {code[2]}"
            "  ·  every cell below is a formula"
        )
    }
    summary = 2 + m + 2  # column J for m = 6
    for block in blocks(context):
        b = 5 + ITERATION_BLOCK * (block.t - 1)
        record = block.record
        i = record.selected if record else -1
        title = f"Iteration {block.t}  ·  "
        if record is None:
            title += "queue empty → Step 6: stop"
        else:
            title += (
                f"Step 3 selects {labels[i]}  ·  L = {object_set(record.L)}"
                f"  ·  {record.decision.text}"
            )
        out[c(b, 1)] = title
        queue = block.before.queue_mask
        keys = np.where(queue, c1.positions, 99)
        for j in range(m):
            col = 2 + j
            out[c(b + 2, col)] = float(y[j])
            out[c(b + 3, col)] = int(block.before.in_d[j])
            out[c(b + 4, col)] = float(block.before.r[j])
            out[c(b + 5, col)] = int(block.before.g[j])
            out[c(b + 6, col)] = int(queue[j])
            out[c(b + 7, col)] = int(keys[j])
            out[c(b + 8, col)] = int(j == i)
            out[c(b + 9, col)] = float(result.rho[j, i]) if record else DASH
            out[c(b + 10, col)] = float(block.radius[j])
            out[c(b + 11, col)] = int(block.inside[j])
            out[c(b + 12, col)] = int(block.before.g[j] > 1)
            out[c(b + 13, col)] = int(block.members[j])
            out[c(b + 14, col)] = int(block.close[j])
            out[c(b + 15, col)] = int(j == i and record is not None and not record.blocked)
            out[c(b + 16, col)] = int(j == i and record is not None and record.blocked)
            out[c(b + 17, col)] = int(block.decreased[j])
            out[c(b + 18, col)] = int(block.after.g[j])
            out[c(b + 19, col)] = int(block.fell[j])
            out[c(b + 20, col)] = int(block.removed[j])
            out[c(b + 21, col)] = int(block.after.in_d[j])
            out[c(b + 22, col)] = float(block.after.r[j])
            out[c(b + 23, col)] = int(not block.after.in_d[j])
        out[c(b + 2, summary)] = int(queue.sum())
        out[c(b + 3, summary)] = int(keys.min()) if m else 99
        out[c(b + 4, summary)] = i + 1 if record else 0
        out[c(b + 5, summary)] = labels[i] if record else "— (queue empty → Step 6: stop)"
        out[c(b + 6, summary)] = float(y[i]) if record else DASH
        out[c(b + 7, summary)] = float(block.before.r[i]) if record else DASH
        out[c(b + 8, summary)] = object_set(np.flatnonzero(block.members))
        out[c(b + 9, summary)] = int(block.members.sum())
        out[c(b + 10, summary)] = record.decision.text if record else STOP_TEXT
        out[c(b + 11, summary)] = changes_text(record.changes) if record else DASH
        out[c(b + 12, summary)] = removals_text(record.removals) if record else DASH
        out[c(b + 13, summary)] = int(block.after.in_d.sum())
        out[c(b + 14, summary)] = int((~block.after.in_d).sum())
        out[c(b + 15, summary)] = int(block.after.queue_mask.sum())
        out[c(b + 16, summary)] = -float(block.before.r[i]) if record and record.blocked else DASH
        far: str = DASH
        if record is not None:
            others = np.flatnonzero(block.members & ~block.close & (np.arange(m) != i))
            far = ", ".join(labels[j] for j in others) if others.size else "none"
        out[c(b + 17, summary)] = far
    return out


def trace(context: Context) -> Expected:
    """*ε-CIS Trace*: the iteration summary, the state matrices, every object's history, sizes."""
    result = context.run.result
    c1 = result.characteristics
    y = context.run.dataset.y
    m = context.m
    labels = names(context)
    found = blocks(context)
    out: dict[str, Any] = {}
    for block in found:
        row = 4 + block.t
        record = block.record
        i = record.selected if record else -1
        out[c(row, 2)] = labels[i] if record else "— stop"
        out[c(row, 3)] = float(y[i]) if record else DASH
        out[c(row, 4)] = float(block.before.r[i]) if record else DASH
        out[c(row, 5)] = int(block.members.sum())
        out[c(row, 6)] = int(block.after.in_d.sum())
        out[c(row, 7)] = int((~block.after.in_d).sum())
        out[c(row, 8)] = int(block.after.queue_mask.sum())
        out[c(row, 9)] = object_set(np.flatnonzero(block.members))
        out[c(row, 10)] = record.decision.text if record else STOP_TEXT
        out[c(row, 11)] = changes_text(record.changes) if record else DASH
        out[c(row, 12)] = removals_text(record.removals) if record else DASH
    out[c(5 + m, 2)] = (
        f"Stop after {len(result.iterations)} iterations  ·  "
        f"R (selected) = {object_set(result.selected)}  ·  "
        f"D = E₀ \\ R (reduced sample) = {object_set(result.reduced)}"
    )
    matrices: list[tuple[int, Any]] = [
        (15, lambda b, j: int(b.record is not None and b.record.selected == j)),
        (24, lambda b, j: int(b.members[j])),
        (33, lambda b, j: int(b.decreased[j])),
        (42, lambda b, j: int(b.removed[j])),
        (52, lambda b, j: int(b.after.in_d[j])),
        (62, lambda b, j: int(b.after.g[j])),
        (72, lambda b, j: float(b.after.r[j])),
    ]
    for top, value in matrices:
        for block in found:
            for j in range(m):
                out[c(top + block.t - 1, 2 + j)] = value(block, j)
    for j in range(m):
        out[c(51, 2 + j)] = 1
        out[c(61, 2 + j)] = int(c1.g[j])
        out[c(71, 2 + j)] = float(c1.r[j])
    processed = {record.selected: record.t for record in result.iterations}
    steps = result.removal_steps()
    counts = result.decrease_counts()
    for j in range(m):
        col = 2 + j
        out[c(81, col)] = processed.get(j, DASH)
        out[c(82, col)] = steps[j][0] if j in steps else DASH
        out[c(83, col)] = (
            DASH if j not in steps else ("Step 5a" if steps[j][1] == "5a" else "Step 5b")
        )
        out[c(84, col)] = int(counts[j])
        out[c(85, col)] = float(result.final.r[j])
        out[c(86, col)] = "D" if result.final.in_d[j] else "R"
    out["B90"] = m
    out["C90"] = 0
    out["D90"] = int(np.sum(c1.r > 0))
    for block in found:
        row = 90 + block.t
        out[c(row, 2)] = int(block.after.in_d.sum())
        out[c(row, 3)] = m - int(block.after.in_d.sum())
        out[c(row, 4)] = int(block.after.queue_mask.sum())
    return out


def case_checklist(context: Context) -> Expected:
    """*Case Checklist*: the 18 cases, where they first occur, the per-iteration columns."""
    found = context.run.cases
    out: dict[str, Any] = {}
    per_iteration = {case.info.number: case.per_iteration for case in found}
    for position, case in enumerate(found):
        row = 5 + position
        out[c(row, 4)] = int(case.occurs)
        if case.info.kind == "iteration":
            out[c(row, 5)] = case.first if case.first is not None else DASH
    for row in range(5, 15):
        flags = per_iteration[row]
        for t in range(context.m):
            out[c(row, 10 + t)] = int(flags[t]) if t < len(flags) else 0
    total = sum(case.occurs for case in found)
    out["B23"] = f"{total} of 18 cases occur" + (
        "  ✓ every case of the algorithm is shown"
        if total == 18
        else "  ⚠ some cases are missing for this selection or setting"
    )
    return out


def output(context: Context) -> Expected:
    """*Output (R and D)*: every object's set and route, the composition of R, D and E₀."""
    data = context.run.dataset
    result = context.run.result
    c1 = result.characteristics
    m = context.m
    processed = {record.selected: record.t for record in result.iterations}
    steps = result.removal_steps()
    counts = result.decrease_counts()
    species = data.n - 1
    out: dict[str, Any] = {}
    for i in range(m):
        row = 5 + i
        out[c(row, 2)] = data.source_rows[i]
        out[c(row, 3)] = float(data.y[i])
        out[c(row, 4)] = data.category(species, data.X[i, species])
        out[c(row, 5)] = _final_set(context, i)
        out[c(row, 6)] = processed.get(i, DASH)
        out[c(row, 7)] = steps[i][0] if i in steps else DASH
        if i in steps:
            out[c(row, 8)] = "Step 5a · |L| = 1" if steps[i][1] == "5a" else "Step 5b · g fell to 1"
        else:
            out[c(row, 8)] = "— (stays in D)"
        out[c(row, 9)] = int(counts[i])
        out[c(row, 10)] = float(result.final.r[i])
        if not result.final.in_d[i]:
            why = DASH
        elif c1.r[i] == 0:
            why = "never in the queue (g = 1, r = 0)"
        elif result.final.r[i] < 0:
            why = f"blocked in iteration {processed[i]} (r < 0)"
        else:
            why = "r > 0 — still in the queue"
        out[c(row, 11)] = why
    classes = data.categories.get(data.feature_names[species], ())
    sets = ((15, result.selected), (16, result.reduced), (17, np.arange(m)))
    for row, index in sets:
        out[c(row, 2)] = int(index.size)
        out[c(row, 3)] = index.size / m
        values = data.y[index]
        out[c(row, 4)] = float(values.min()) if index.size else DASH
        out[c(row, 5)] = float(values.max()) if index.size else DASH
        out[c(row, 6)] = float(values.mean()) if index.size else DASH
        for position, name in enumerate(classes):
            hits = sum(data.category(species, data.X[i, species]) == name for i in index)
            out[c(row, 7 + position)] = int(hits)
    out["B19"] = object_set(result.selected)
    out["B20"] = object_set(result.reduced)
    out["C22"] = int(result.blocked.size)
    out["C23"] = int(np.sum(result.final.in_d & (c1.r == 0)))
    return out


def charts(context: Context) -> Expected:
    """*Charts*: the chart data and the 2-D map (classical MDS, ADR-023) with its note."""
    data = context.run.dataset
    result = context.run.result
    c1 = result.characteristics
    mapped = context.run.map
    out: dict[str, Any] = {}
    selected = set(result.selected.tolist())
    for i in range(context.m):
        row = 5 + i
        x, z = (float(v) for v in mapped.coordinates[i])
        in_r = i in selected
        out[c(row, 2)] = x
        out[c(row, 3)] = z
        out[c(row, 4)] = float(data.y[i])
        out[c(row, 5)] = _final_set(context, i)
        out[c(row, 6)] = int(c1.g[i])
        out[c(row, 7)] = float(c1.r[i])
        out[c(row, 8)] = float(c1.priority[i]) if c1.r[i] > 0 else DASH
        out[c(row, 9)] = int(c1.positions[i])
        out[c(row, 10)] = x if in_r else NA
        out[c(row, 11)] = z if in_r else NA
        out[c(row, 12)] = NA if in_r else x
        out[c(row, 13)] = NA if in_r else z
        out[c(row, 14)] = f"{object_name(i)}  {text0(data.y[i])} {unit(context)}"
    metric = context.run.distances.metric.capitalize()
    out["A12"] = (
        f"2-D map: classical multidimensional scaling of the {metric} distances (Python engine)"
        f" — {mapped.note}; positions are approximate."
    )
    return out


def _readings_table(context: Context) -> list[ReadingRun]:
    return list(
        compare_readings(
            context.run.dataset,
            context.run.config,
            readings=list(all_readings(with_tie=False)),
            distances=context.run.distances,
        )
    )


def readings_sheet(context: Context) -> Expected:
    """*Readings (Switches)*: the current switches and the eight readings on the six objects."""
    current = context.run.config.readings.example_code
    out: dict[str, Any] = {"K5": int(current[0]), "K6": int(current[1]), "K7": int(current[2])}
    for position, run in enumerate(_readings_table(context)):
        row = 11 + position
        code = run.readings.example_code
        for column, digit in enumerate(code):
            out[c(row, 1 + column)] = int(digit)
        out[c(row, 4)] = run.epsilon
        out[c(row, 5)] = object_order(run.order)
        out[c(row, 6)] = object_set(run.result.selected)
        out[c(row, 7)] = object_set(run.result.reduced)
        out[c(row, 8)] = int(run.result.selected.size)
        out[c(row, 9)] = int(run.result.reduced.size)
        out[c(row, 10)] = run.iterations
        is_current = code == current
        out[c(row, 11)] = "◀ current setting" if is_current else ""
        matches = (
            object_set(run.result.selected) == object_set(context.run.result.selected)
            and context.run.config.p == 10
        )
        out[c(row, 12)] = ("✓ matches" if matches else "⚠ differs") if is_current else ""
        out[c(row, 13)] = code
    return out


def full_run(context: Context) -> Expected:
    """*Full Dataset Run (333)*: the k sweep under both ε formulas, the 8 readings at k = 10."""
    full = context.full
    config = with_readings(context.run.config, LITERAL, p=10)
    step = step0(config, full)
    sweep = p_sweep(full, config, distances=step)
    out: dict[str, Any] = {}
    for formula, first in ((EpsilonFormula.SUM, 2), (EpsilonFormula.RANGE, 7)):
        for position, row in enumerate(sweep.of(formula)):
            r = 6 + position
            out[c(r, 1)] = row.p
            out[c(r, first)] = row.epsilon
            out[c(r, first + 1)] = row.selected
            out[c(r, first + 2)] = row.reduced
            out[c(r, first + 3)] = row.isolated
            out[c(r, first + 4)] = row.iterations
    runs = compare_readings(
        full, config, readings=list(all_readings(with_tie=False)), distances=step
    )
    for position, run in enumerate(runs):
        r = 48 + position
        code = run.readings.example_code
        for column, digit in enumerate(code):
            out[c(r, 1 + column)] = int(digit)
        out[c(r, 4)] = run.epsilon
        out[c(r, 5)] = int(run.result.selected.size)
        out[c(r, 6)] = int(run.result.reduced.size)
        out[c(r, 7)] = run.iterations
        for k, count in enumerate(run.reduced_by_class):
            out[c(r, 8 + k)] = count
        out[c(r, 11)] = run.mean_y(full, "reduced")
        out[c(r, 12)] = run.mean_y(full, "selected")
        out[c(r, 13)] = code
    return out


DEFAULT_EXPERIMENT = ((134, 135, 223, 242, 260, 322), 10, "111")
"""The example's default selection, k and readings — the engine column of *Validation*."""


def validation_sheet(context: Context) -> Expected:
    """*Validation*: the example's own 41 checks — engine values, the example's values, passes."""
    result = context.run.result
    c1 = result.characteristics
    labels = names(context)
    found = blocks(context)
    default = (
        tuple(context.run.dataset.source_rows),
        context.run.config.p,
        context.run.config.readings.example_code,
    ) == DEFAULT_EXPERIMENT
    out: dict[str, Any] = {
        "A3": "✓ default selection and settings — the engine values apply"
        if default
        else "⚠ selection or settings changed — the engine column refers to the default "
        "experiment (rows 134, 135, 223, 242, 260, 322; k = 10; readings 111)"
    }
    order = list(np.argsort(c1.positions, kind="stable"))
    rows: list[Any] = [c1.epsilon]
    rows += [int(v) for v in c1.g]
    rows += [float(v) for v in c1.r]
    rows.append(object_order(order))
    stop = "— (queue empty → Step 6: stop)"
    rows += [labels[b.record.selected] if b.record else stop for b in found]
    rows += [object_set(np.flatnonzero(b.members)) for b in found]
    rows += [int(b.members.sum()) for b in found]
    rows += [removals_text(b.record.removals) if b.record else DASH for b in found]
    rows += [object_set(result.selected), object_set(result.reduced)]
    rows.append(sum(case.occurs for case in context.run.cases))
    for position, value in enumerate(rows):
        row = 6 + position
        out[c(row, 2)] = value
        out[c(row, 3)] = value
        out[c(row, 4)] = DASH if isinstance(value, str) else 0.0
        out[c(row, 5)] = 1
    out[c(6 + len(rows), 2)] = f"{len(rows)} of {len(rows)} checks pass  ✓"
    return out


CHECKERS: list[tuple[str, Checker, frozenset[str]]] = [
    ("Parameters", parameters, frozenset()),
    ("Object Selection", object_selection, frozenset()),
    ("Source Dataset (333)", source_sheet, frozenset()),
    ("Dataset", dataset, frozenset()),
    ("Normalized Dataset", normalized, frozenset()),
    ("Zhuravlev Distances", distances, frozenset()),
    ("Sorted Neighbors", sorted_neighbours, frozenset()),
    ("ε-CIS Characteristics", characteristics, frozenset()),
    ("Priority Queue", priority_queue, frozenset()),
    ("ε-CIS Iterations", iterations, frozenset()),
    ("ε-CIS Trace", trace, frozenset()),
    ("Case Checklist", case_checklist, frozenset()),
    ("Output (R and D)", output, frozenset()),
    ("Charts", charts, frozenset()),
    ("Readings (Switches)", readings_sheet, frozenset()),
    ("Full Dataset Run (333)", full_run, frozenset()),
    ("Validation", validation_sheet, frozenset()),
]
"""(sheet, checker, exempt cells) of the sheets rebuilt here."""
