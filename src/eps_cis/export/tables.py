r"""Plain tables of a run — one model for CSV, JSON, Markdown, LaTeX, Excel, HTML and the GUI.

Every table mirrors a section of a sheet of the six-object example and names that sheet (ADR-020).
Cells are plain values (text, integers, floats, ``None``); :attr:`Table.marks` gives a cell an
optional *mark* — what it means, not how it looks — which the GUI, the Excel writer, the HTML
report and the console turn into colours (:mod:`eps_cis.export.theme`). :attr:`Table.header_marks`
says what kind of quantity a column holds.

Both sets of Step 7 appear everywhere: R — selected (removed) — and D = E₀ \ R — the reduced
sample (ADR-005).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from eps_cis.core.algorithm import STOP_TEXT
from eps_cis.core.hyperspheres import (
    containers_text,
    containments,
    iteration_view,
    sphere_profiles,
)
from eps_cis.core.neighbours import neighbour_ranks
from eps_cis.core.regression import MEASURES
from eps_cis.notation import (
    DASH,
    changes_text,
    fixed,
    object_name,
    object_order,
    object_set,
    removals_text,
    set_name,
)
from eps_cis.services.analysis import ReadingRun, Sweep
from eps_cis.services.experiment import ExperimentResult

Cell = str | int | float | None
"""A table cell."""
MATRIX_LIMIT = 60
"""For m > 60, m × m tables are left out of text reports, iteration blocks of every export."""
MATRIX_FILE_LIMIT = 400
"""m × m tables are built up to 400 objects (CSV, JSON, Excel) and left out above."""
TICK = "✓"
CROSS = "✗"


@dataclass(frozen=True)
class Table:
    """A titled table of plain values."""

    key: str
    """Identifier and file stem (``characteristics``)."""
    title: str
    """Heading (``Step 1 · g, r and 1/r``)."""
    columns: tuple[str, ...]
    """Column headers."""
    rows: tuple[tuple[Cell, ...], ...]
    """The cells, row by row."""
    marks: tuple[tuple[str | None, ...], ...] = ()
    """Per cell, an optional mark; empty when there are none."""
    note: str = ""
    """One line under the table."""
    matrix: bool = False
    """An m × m table (or a per-iteration block): left out of text reports when m > 60."""
    sheet: str = ""
    """The six-object example sheet this table mirrors."""
    extra: dict[str, str] = field(default_factory=dict)
    """Additional text (the summary of an iteration)."""
    header_marks: tuple[str | None, ...] = ()
    """Per column, an optional mark of its header."""

    def mark(self, row: int, column: int) -> str | None:
        """The mark of a cell, or ``None``."""
        return self.marks[row][column] if self.marks else None

    def header_mark(self, column: int) -> str | None:
        """The mark of a column header, or ``None``."""
        return self.header_marks[column] if self.header_marks else None

    def used_marks(self) -> set[str]:
        """Every mark of the table's cells and headers (what its legend must explain)."""
        found = {mark for row in self.marks for mark in row if mark}
        return found | {mark for mark in self.header_marks if mark}


def _brief(index: np.ndarray, m: int) -> str:
    """``{S₁, S₃}`` for samples up to 60 objects, else the count."""
    return object_set(index) if m <= MATRIX_LIMIT else str(len(index))


def _names(m: int) -> list[str]:
    return [object_name(i) for i in range(m)]


def _set_mark(run: ExperimentResult, i: int) -> str:
    return "D" if run.result.final.in_d[i] else "R"


def _object_marks(run: ExperimentResult) -> list[str]:
    return [_set_mark(run, i) for i in range(run.dataset.m)]


def _feature_marks(run: ExperimentResult) -> list[str]:
    return ["quantitative" if q else "nominal" for q in run.dataset.quantitative]


# ---------------------------------------------------------------------- inputs and Step 0


def parameters_table(run: ExperimentResult) -> Table:
    """*Parameters*: the sample, the target, p, both ε, the readings, Step 0."""
    c = run.result.characteristics
    data = run.dataset
    readings = run.config.readings
    rows: list[tuple[Cell, ...]] = [
        ("Dataset", data.name),
        ("Objects m", data.m),
        ("Features n (after the set-up)", data.n),
        ("Target y", data.target_title.removeprefix("y ")),
        ("min y", float(data.y.min())),
        ("max y", float(data.y.max())),
        ("p (divisor of ε)", c.p),
        ("ε literal = (min y + max y)/p", c.epsilon_sum),
        ("ε range = (max y − min y)/p", c.epsilon_range),
        ("ε used", c.epsilon),
        ("Readings A B C T", readings.code),
        (
            "Reading status",
            "literal" if readings.literal else "⚠ " + ", ".join(readings.non_literal),
        ),
        ("Normalizer", run.distances.scaling.normalizer),
        ("Metric", run.metric),
        ("Distance rounding", f"{run.config.distance.decimals} decimals"),
    ]
    marks: list[tuple[str | None, ...]] = [("parameter", None) for _ in rows]
    marks[9] = ("parameter", "priority")
    marks[11] = ("parameter", "literal" if readings.literal else "warning")
    return Table(
        "parameters",
        "Parameters · the sample, p, ε and the readings",
        ("Parameter", "Value"),
        tuple(rows),
        tuple(marks),
        sheet="Parameters",
        note="ε is computed from y of the objects run; the divisor p is an integer ≥ 2 (ADR-007).",
    )


def dataset_table(run: ExperimentResult) -> Table:
    """*Dataset*: the objects, their features (x₁ …) and the target y."""
    data = run.dataset
    columns = (
        "№",
        "Source row",
        *(data.feature_title(j) for j in range(data.n)),
        data.target_title,
    )
    rows = []
    for i in range(data.m):
        values: list[Cell] = [object_name(i), data.source_rows[i]]
        values += [float(v) for v in data.X[i]]
        values.append(float(data.y[i]))
        rows.append(tuple(values))
    header = (None, None, *_feature_marks(run), "target")
    marks = tuple((mark, None, *_feature_marks(run), "target") for mark in _object_marks(run))
    return Table(
        "dataset",
        f"Dataset · {data.name}, {data.target_title}",
        columns,
        tuple(rows),
        marks,
        sheet="Dataset",
        header_marks=header,
        note="The target y is not a feature: it enters ε-CIS only through ε, g and r (ADR-008).",
    )


def normalized_table(run: ExperimentResult) -> Table:
    """*Normalized Dataset*: x′ of set I, the codes of set J, y (not rescaled)."""
    data = run.dataset
    unified = run.distances.unified
    stats = run.distances.scaling.statistics
    rows: list[tuple[Cell, ...]] = []
    for i in range(data.m):
        rows.append((object_name(i), *(float(v) for v in unified[i]), float(data.y[i])))
    rows.append(("Type", *data.type_flags, "target"))
    for name in ("min", "max"):
        if name in stats:
            values = [DASH if np.isnan(v) else float(v) for v in stats[name]]
            rows.append((name, *values, float(getattr(data.y, name)())))
    marks = [(_set_mark(run, i), *_feature_marks(run), "target") for i in range(data.m)]
    marks += [("type",) + ("type",) * data.n + ("type",)]
    marks += [("statistic",) * (data.n + 2) for _ in rows[data.m + 1 :]]
    return Table(
        "normalized",
        f"Step 0 · scale unification ({run.distances.scaling.normalizer})",
        ("№", *data.feature_names, "y (not scaled)"),
        tuple(rows),
        tuple(marks),
        sheet="Normalized Dataset",
        header_marks=(None, *_feature_marks(run), "target"),
    )


def matrix_table(
    run: ExperimentResult, key: str, title: str, matrix: np.ndarray, sheet: str, corner: str
) -> Table:
    """An m × m table of the objects (ρ, its parts, ranks, closeness, spheres)."""
    m = run.dataset.m
    names = _names(m)
    rows = tuple((names[i], *(_plain(matrix[i, j]) for j in range(m))) for i in range(m))
    return Table(key, title, (corner, *names), rows, matrix=True, sheet=sheet)


def _plain(value: object) -> Cell:
    if isinstance(value, np.bool_ | bool):
        return int(value)
    if isinstance(value, np.integer):
        return int(value)
    return float(value)  # type: ignore[arg-type]


def distance_tables(run: ExperimentResult) -> list[Table]:
    """*Zhuravlev Distances* (ρ and, for the Zhuravlev metric, ρ_I and ρ_J); *Sorted Neighbors*."""
    step = run.distances
    sheet = "Zhuravlev Distances"
    tables = [
        matrix_table(
            run,
            "distances",
            f"Step 0 · ρ ({step.metric}, rounded to {step.decimals})",
            step.matrix,
            sheet,
            "ρ",
        )
    ]
    if step.quantitative_part is not None and step.nominal_part is not None:
        tables.append(
            matrix_table(
                run,
                "distances_quantitative",
                "ρ_I · quantitative part",
                step.quantitative_part,
                sheet,
                "ρ_I",
            )
        )
        tables.append(
            matrix_table(
                run, "distances_nominal", "ρ_J · nominal part", step.nominal_part, sheet, "ρ_J"
            )
        )
    ranks = neighbour_ranks(step.matrix)
    tables.append(
        matrix_table(
            run,
            "ranks",
            "Rank of Sⱼ in the neighbour list of Sᵢ (equal ρ → smaller index)",
            ranks,
            "Sorted Neighbors",
            "Sᵢ \\ Sⱼ",
        )
    )
    return tables


# ---------------------------------------------------------------------- Step 1 and Step 2


def characteristics_table(run: ExperimentResult) -> Table:
    """*ε-CIS Characteristics*: g, r, the farthest ε-neighbour, 1/r, the queue position."""
    c = run.result.characteristics
    y = run.dataset.y
    names = _names(c.m)
    rows = []
    marks = []
    for i in range(c.m):
        queued = c.r[i] > 0
        rows.append(
            (
                names[i],
                float(y[i]),
                int(c.g[i]),
                float(c.r[i]),
                names[int(c.farthest[i])] if c.farthest[i] >= 0 else "— (g = 1)",
                float(c.priority[i]) if queued else DASH,
                int(c.positions[i]),
                object_set(np.flatnonzero(c.close[i])),
            )
        )
        marks.append(
            (
                _set_mark(run, i),
                "target",
                "characteristic" if queued else "isolated",
                "characteristic" if queued else "isolated",
                None,
                "priority" if queued else None,
                "priority" if queued else None,
                None,
            )
        )
    return Table(
        "characteristics",
        f"Step 1 · g, r and the priority 1/r (ε = {fixed(c.epsilon, 2)})",
        (
            "№",
            "y",
            "g(Sᵢ)",
            "r(Sᵢ)",
            "Farthest ε-neighbour",
            "1/r(Sᵢ)",
            "Priority position",
            "ε-neighbours",
        ),
        tuple(rows),
        tuple(marks),
        sheet="ε-CIS Characteristics",
        header_marks=(
            None,
            "target",
            "characteristic",
            "characteristic",
            None,
            "priority",
            "priority",
            None,
        ),
        note="g counts Sᵢ itself; r = 0 when g = 1 — such an object never enters the queue.",
    )


def closeness_tables(run: ExperimentResult) -> list[Table]:
    """The ε-closeness matrix N and the sphere-of-influence matrix M of Step 1."""
    c = run.result.characteristics
    sheet = "ε-CIS Characteristics"
    return [
        matrix_table(
            run,
            "closeness",
            "N(i, j) = 1 when |yᵢ − yⱼ| < ε (row sum = g)",
            c.close,
            sheet,
            "Sᵢ \\ Sⱼ",
        ),
        matrix_table(
            run,
            "spheres",
            "M(i, j) = 1 when Sⱼ is inside the sphere (Sᵢ, r(Sᵢ))",
            c.inside,
            sheet,
            "Sphere of Sᵢ \\ Sⱼ",
        ),
    ]


def spheres_step1_table(run: ExperimentResult) -> Table:
    """*Hyperspheres (Step 1)*: what every sphere (Sᵢ, r(Sᵢ)) holds and whose spheres hold Sⱼ."""
    names = _names(run.dataset.m)
    held = containments(run.result)
    rows = []
    marks = []
    for profile, contained in zip(sphere_profiles(run.result), held, strict=True):
        i = profile.index
        rows.append(
            (
                names[i],
                profile.radius,
                profile.close_inside,
                profile.close_on,
                profile.far_inside,
                profile.far_on,
                containers_text(contained.containers),
                containers_text(contained.surface),
                contained.potential_l if contained.potential_l is not None else DASH,
            )
        )
        marks.append(
            (
                _set_mark(run, i),
                "characteristic",
                "close",
                "close",
                "far" if profile.far_inside else None,
                None,
                None,
                None,
                None,
            )
        )
    return Table(
        "spheres_step1",
        "Step 1 · the spheres of influence (strict “<”): contents and containers",
        (
            "№",
            "r(Sᵢ)",
            "ε-close inside",
            "ε-close on",
            "ε-far inside",
            "ε-far on",
            "Inside the spheres of",
            "On the surface of",
            "Potential |L|",
        ),
        tuple(rows),
        tuple(marks),
        sheet="Hyperspheres (Step 1)",
        note="The radius comes from the target, the contents from the features: ε-far objects fit.",
    )


def queue_table(run: ExperimentResult) -> Table:
    """*Priority Queue*: the static order of Step 2 and what decided every adjacent pair."""
    c = run.result.characteristics
    names = _names(c.m)
    order = list(np.argsort(c.positions, kind="stable"))
    rows = []
    marks = []
    for position, i in enumerate(order):
        nxt = order[position + 1] if position + 1 < len(order) else None
        if nxt is None:
            decided = "— (last)"
        elif c.r[i] > 0 and c.r[nxt] > 0:
            decided = "r" if c.r[i] < c.r[nxt] else "index (equal r)"
        elif c.r[i] > 0:
            decided = "queue ends here (next r = 0)"
        else:
            decided = DASH
        rows.append(
            (
                position + 1,
                names[i],
                float(run.dataset.y[i]),
                int(c.g[i]),
                float(c.r[i]),
                float(c.priority[i]) if c.r[i] > 0 else DASH,
                "✓ r > 0" if c.r[i] > 0 else "✗ r = 0 — never",
                decided,
            )
        )
        marks.append(
            (
                "priority",
                _set_mark(run, i),
                "target",
                "characteristic",
                "characteristic",
                "priority",
                None,
                "tie-index" if decided.startswith("index") else None,
            )
        )
    return Table(
        "queue",
        f"Step 2 · the queue: r ↑, equal r by reading T ({run.config.readings.tie.value})",
        (
            "Position",
            "Object",
            "y",
            "g(Sᵢ)",
            "r(Sᵢ)",
            "1/r(Sᵢ)",
            "In the queue",
            "Order against the next decided by",
        ),
        tuple(rows),
        tuple(marks),
        sheet="Priority Queue",
        note="Order: " + object_order(order) + ".",
    )


# ---------------------------------------------------------------------- Steps 2–7


def iteration_tables(run: ExperimentResult) -> list[Table]:
    """*ε-CIS Iterations*: one table per iteration — the state of every object and the decision."""
    result = run.result
    names = _names(run.dataset.m)
    tables = []
    for record in result.iterations:
        view = iteration_view(result, record.t)
        rows = []
        marks = []
        for j in range(run.dataset.m):
            role = "selected" if j == record.selected else ("L" if view.in_l[j] else None)
            rows.append(
                (
                    names[j],
                    int(view.in_d[j]),
                    float(view.r[j]),
                    int(view.g[j]),
                    float(view.rho[j]) if view.rho is not None else DASH,
                    float(view.radius[j]),
                    int(view.inside[j]),
                    int(view.in_l[j]),
                    int(view.close[j]),
                    view.counter_text(j) or DASH,
                    view.status(j).value,
                )
            )
            marks.append(
                (
                    role or ("blocked" if view.r[j] < 0 and view.in_d[j] else None),
                    None,
                    "blocked" if view.r[j] < 0 else "characteristic",
                    "decreased" if view.decreased[j] else "characteristic",
                    None,
                    None,
                    "inside" if view.inside[j] else None,
                    "L" if view.in_l[j] else None,
                    "close" if view.close[j] else "far",
                    "removed" if view.removed[j] else ("decreased" if view.decreased[j] else None),
                    None,
                )
            )
        tables.append(
            Table(
                f"iteration_{record.t}",
                (
                    f"Iteration {record.t} · Sᵢ = {names[record.selected]} · "
                    f"L = {object_set(record.L)} · {record.decision.text}"
                ),
                (
                    "Sⱼ",
                    "In D",
                    "r (signed)",
                    "g",
                    "ρ(Sⱼ, Sᵢ)",
                    "Radius used",
                    "Sᵢ inside",
                    "In L",
                    "ε-close to Sᵢ",
                    "Counter / move",
                    "Status",
                ),
                tuple(rows),
                tuple(marks),
                matrix=True,
                sheet="ε-CIS Iterations",
                extra={
                    "decision": record.decision.text,
                    "counters": changes_text(record.changes),
                    "removed": removals_text(record.removals),
                },
            )
        )
    return tables


def trace_table(run: ExperimentResult) -> Table:
    """*ε-CIS Trace*: one line per iteration."""
    result = run.result
    names = _names(run.dataset.m)
    rows = []
    marks = []
    histories = result.membership_history
    for record in result.iterations:
        in_d = histories[record.t]
        after_r = result.radius_history[record.t]
        rows.append(
            (
                record.t,
                names[record.selected],
                float(run.dataset.y[record.selected]),
                float(result.radius_history[record.t - 1][record.selected]),
                record.size,
                object_set(record.L),
                record.decision.text,
                changes_text(record.changes),
                removals_text(record.removals),
                int(in_d.sum()),
                int((~in_d).sum()),
                int(np.sum(in_d & (after_r > 0))),
            )
        )
        marks.append(
            (
                None,
                "selected",
                "target",
                "characteristic",
                "L",
                "L",
                None,
                "decreased" if record.changes else None,
                "removed" if record.removals else None,
                "D",
                "R",
                None,
            )
        )
    return Table(
        "trace",
        f"Steps 2–6 · the trace ({len(result.iterations)} iterations)",
        (
            "t",
            "Selected Sᵢ",
            "y(Sᵢ)",
            "r(Sᵢ)",
            "|L|",
            "L",
            "Decision",
            "Counters g: before → after",
            "Removed to R",
            "|D| after",
            "|R| after",
            "Queue left",
        ),
        tuple(rows),
        tuple(marks),
        sheet="ε-CIS Trace",
        note=STOP_TEXT,
    )


def cases_table(run: ExperimentResult) -> Table:
    """*Case Checklist*: the 18 cases, whether they occur and where first."""
    rows = []
    marks = []
    for case in run.cases:
        rows.append(
            (
                case.info.number,
                case.info.text,
                case.info.sheet,
                TICK if case.occurs else CROSS,
                case.where,
            )
        )
        marks.append((None, None, None, "yes" if case.occurs else "no", None))
    total = sum(case.occurs for case in run.cases)
    return Table(
        "cases",
        f"Case checklist · {total} of 18 cases occur",
        ("#", "Case", "Checked on", "Occurs", "First"),
        tuple(rows),
        tuple(marks),
        sheet="Case Checklist",
    )


def output_table(run: ExperimentResult) -> Table:
    """*Output (R and D)*: the set of every object and how it got there."""
    result = run.result
    data = run.dataset
    processed = {record.selected: record.t for record in result.iterations}
    steps = result.removal_steps()
    counts = result.decrease_counts()
    rows = []
    marks = []
    for i in range(data.m):
        in_r = not result.final.in_d[i]
        if i in steps:
            how = "Step 5a · |L| = 1" if steps[i][1] == "5a" else "Step 5b · g fell to 1"
        else:
            how = "— (stays in D)"
        if in_r:
            why = DASH
        elif result.characteristics.r[i] == 0:
            why = "never in the queue (g = 1, r = 0)"
        elif result.final.r[i] < 0:
            why = f"blocked in iteration {processed[i]} (r < 0)"
        else:
            why = "r > 0 — still in the queue"
        rows.append(
            (
                object_name(i),
                data.source_rows[i],
                float(data.y[i]),
                set_name(in_r),
                processed.get(i, DASH),
                steps[i][0] if i in steps else DASH,
                how,
                int(counts[i]),
                float(result.final.r[i]),
                why,
            )
        )
        marks.append(
            (
                _set_mark(run, i),
                None,
                "target",
                _set_mark(run, i),
                None,
                None,
                None,
                None,
                "blocked" if result.final.r[i] < 0 else None,
                None,
            )
        )
    return Table(
        "output",
        (
            f"Step 7 · R = {_brief(result.selected, data.m)} (selected, removed) · "
            "D = E₀ \\ R (reduced sample)"
        ),
        (
            "№",
            "Source row",
            "y",
            "Final set",
            "Processed in iteration",
            "Entered R in iteration",
            "Entered R by",
            "Counter decreases",
            "Final r(Sᵢ)",
            "Why it stays in D",
        ),
        tuple(rows),
        tuple(marks),
        sheet="Output (R and D)",
    )


def composition_table(run: ExperimentResult) -> Table:
    """*Output (R and D)*: the sizes, shares and target statistics of R, D and E₀."""
    result = run.result
    y = run.dataset.y
    m = run.dataset.m
    rows = []
    for name, index in (
        ("R · selected (removed)", result.selected),
        ("D = E₀ \\ R · reduced sample", result.reduced),
        ("E₀ · all objects", np.arange(m)),
    ):
        values = y[index]
        rows.append(
            (
                name,
                int(index.size),
                index.size / m,
                float(values.min()) if index.size else DASH,
                float(values.max()) if index.size else DASH,
                float(values.mean()) if index.size else DASH,
            )
        )
    return Table(
        "composition",
        "Step 7 · composition of R and D",
        ("Set", "Objects", "Share of m", "y min", "y max", "y mean"),
        tuple(rows),
        (("R",) + ("R",) * 5, ("D",) + ("D",) * 5, (None,) * 6),
        sheet="Output (R and D)",
        note=(
            f"Blocked objects kept in D: {result.blocked.size} · never-queued objects in D "
            f"(r = 0): {int(np.sum(result.final.in_d & (result.characteristics.r == 0)))}."
        ),
    )


def map_table(run: ExperimentResult) -> Table:
    """*Charts*: the 2-D map (classical MDS of ρ oriented by y) with the sets."""
    mapped = run.map
    rows = tuple(
        (
            object_name(i),
            float(mapped.coordinates[i, 0]),
            float(mapped.coordinates[i, 1]),
            float(run.dataset.y[i]),
            set_name(not run.result.final.in_d[i]),
        )
        for i in range(run.dataset.m)
    )
    return Table(
        "map",
        "2-D map · classical MDS of ρ (y increases along both axes)",
        ("№", "x", "y (map)", "target y", "Final set"),
        rows,
        tuple(
            (_set_mark(run, i), None, None, "target", _set_mark(run, i))
            for i in range(run.dataset.m)
        ),
        sheet="Charts",
        note=mapped.note + " (ADR-023).",
    )


def readings_table(runs: Sequence[ReadingRun], current: str) -> Table:
    """*Readings (Switches)*: ε-CIS under every reading on one sample."""
    rows = []
    marks = []
    small = all(run.result.m <= MATRIX_LIMIT for run in runs)
    for run in runs:
        code = run.code
        rows.append(
            (
                code,
                run.epsilon,
                object_order(run.order) if small else DASH,
                object_set(run.result.selected) if small else DASH,
                object_set(run.result.reduced) if small else DASH,
                int(run.result.selected.size),
                int(run.result.reduced.size),
                run.iterations,
                "literal" if run.readings.literal else "⚠ " + ", ".join(run.readings.non_literal),
            )
        )
        flag = "literal" if run.readings.literal else "warning"
        marks.append(
            (flag if code == current else None, None, None, "R", "D", "R", "D", None, flag)
        )
    return Table(
        "readings",
        "Readings of the open points A, B, C, T",
        (
            "Reading",
            "ε",
            "Processing order",
            "R (selected / removed)",
            "D = E₀ \\ R",
            "|R|",
            "|D|",
            "Iterations",
            "Status",
        ),
        tuple(rows),
        tuple(marks),
        sheet="Readings (Switches)",
        note="A: ε formula · B: blocked objects cover · C: sphere boundary · T: equal r (ADR-003).",
    )


def sweep_table(sweep: Sweep) -> Table:
    """*Full Dataset Run*: |R| and |D| for every divisor p under both ε formulas."""
    rows = []
    ps = sorted({row.p for row in sweep.rows})
    for p in ps:
        line: list[Cell] = [p]
        for formula in ("sum", "range"):
            row = next(r for r in sweep.of(formula) if r.p == p)
            line += [
                row.epsilon if not row.undefined else DASH,
                row.selected,
                row.reduced,
                row.isolated,
                row.iterations,
            ]
        rows.append(tuple(line))
    return Table(
        "sweep",
        f"The sweep over p · {sweep.dataset}",
        (
            "p",
            "ε (sum)",
            "|R| (sum)",
            "|D| (sum)",
            "g = 1 (sum)",
            "Iterations (sum)",
            "ε (range)",
            "|R| (range)",
            "|D| (range)",
            "g = 1 (range)",
            "Iterations (range)",
        ),
        tuple(rows),
        sheet="Full Dataset Run (333)",
        header_marks=(
            "parameter",
            "priority",
            "R",
            "D",
            "isolated",
            None,
            "priority",
            "R",
            "D",
            "isolated",
            None,
        ),
        note="A = 1 (sum): ε = (min y + max y)/p · A = 2 (range): ε = (max y − min y)/p.",
    )


def run_tables(
    run: ExperimentResult, *, readings: Sequence[ReadingRun] = (), sweep: Sweep | None = None
) -> list[Table]:
    """Every table of a run, in the order of the six-object example."""
    m = run.dataset.m
    matrices = m <= MATRIX_FILE_LIMIT
    tables = [
        parameters_table(run),
        dataset_table(run),
        normalized_table(run),
        *(distance_tables(run) if matrices else []),
        characteristics_table(run),
        *(closeness_tables(run) if matrices else []),
        spheres_step1_table(run),
        queue_table(run),
        *(iteration_tables(run) if m <= MATRIX_LIMIT else []),
        trace_table(run),
        cases_table(run),
        output_table(run),
        composition_table(run),
        map_table(run),
    ]
    if readings:
        tables.append(readings_table(readings, run.config.readings.code))
    if sweep is not None:
        tables.append(sweep_table(sweep))
    return tables


__all__ = ["MATRIX_FILE_LIMIT", "MATRIX_LIMIT", "MEASURES", "Cell", "Table", "run_tables"]
