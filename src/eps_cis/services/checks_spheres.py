"""The hypersphere sheets of the six-object example, rebuilt from a run (ADR-022).

Used by ``eps-cis validate``.

*Hyperspheres (Step 1)* (the contents of every sphere and the column view), *Hyperspheres
(Iterations)* (every iteration's spheres around Sᵢ, one block per iteration up to m) and
*Hypersphere Data* (the coordinates of every diagram: the radial diagrams, the strips, the
ε-windows, the iteration circles) at the six-object example's own coordinates, from
:mod:`eps_cis.core.hyperspheres`.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from eps_cis.core.hyperspheres import (
    CIRCLE_SEGMENTS,
    containers_text,
    containments,
    epsilon_windows,
    iteration_diagram,
    iteration_view,
    radial_diagram,
    rho_max,
    sphere_profiles,
    strips,
    unit_circle,
)
from eps_cis.notation import DASH, object_name
from eps_cis.services.example import cell_name
from eps_cis.services.validation import NA, Checker, Context, Expected

STEP1_TOP = 5
"""First row of the sphere table of *Hyperspheres (Step 1)*."""
STEP1_COLUMNS = 14
"""First row of its column view."""
ITERATION_SPHERE_BLOCK = 34
"""Rows per block of *Hyperspheres (Iterations)* (block t starts at row 5 + 34·(t − 1))."""
OBJECT_BLOCK = 32
"""Rows per object block of *Hypersphere Data* (block i starts at row 32 + 32·i)."""
STRIPS_TOP = 226
"""First row of the strips of *Hypersphere Data*."""
TICKS_TOP = 265
"""First row of the r ticks."""
STRIP_LABELS_TOP = 279
"""First row of the strip labels."""
WINDOWS_TOP = 290
"""First row of the ε-windows."""
SEGMENTS_TOP = 298
"""First row of the ε-window segments."""
ITERATION_DATA_TOP = 314
"""First row of the iteration blocks of *Hypersphere Data* (34 rows each)."""
CIRCLE_COLUMN = 23
"""Column W: the first circle column of an iteration block (6 columns per object)."""


def c(row: int, column: int) -> str:
    """``c(5, 2)`` → ``B5``."""
    return cell_name(row, column)


def _unit(context: Context) -> str:
    return context.run.dataset.target_unit


def _point(show: bool, value: float) -> Any:
    """A chart point: the value, or #N/A to leave it out of the series."""
    return float(value) if show else NA


# ---------------------------------------------------------------------- Hyperspheres (Step 1)


def step1(context: Context) -> Expected:
    """*Hyperspheres (Step 1)*: what every sphere holds, and whose spheres hold every object."""
    result = context.run.result
    y = context.run.dataset.y
    m = context.m
    out: dict[str, Any] = {}
    for profile in sphere_profiles(result):
        row = STEP1_TOP + profile.index
        name = object_name(profile.index)
        out[c(row, 2)] = float(y[profile.index])
        out[c(row, 3)] = profile.radius
        out[c(row, 4)] = "— (g = 1)" if profile.g == 1 else object_name(profile.farthest)
        out[c(row, 5)] = profile.close_inside
        out[c(row, 6)] = profile.close_on
        out[c(row, 7)] = profile.far_inside
        out[c(row, 8)] = profile.far_on
        out[c(row, 9)] = profile.counted
        out[c(row, 10)] = int(profile.consistent)
        out[c(row, 11)] = containers_text(profile.inside)
        out[c(row, 12)] = profile.note(name)
    for found in containments(result):
        row = STEP1_COLUMNS + found.index
        out[c(row, 2)] = float(y[found.index])
        out[c(row, 3)] = containers_text(found.containers)
        out[c(row, 5)] = len(found.containers)
        out[c(row, 6)] = found.close
        out[c(row, 7)] = found.far
        out[c(row, 8)] = containers_text(found.surface)
        out[c(row, 9)] = len(found.surface)
        out[c(row, 11)] = (
            found.potential_l if found.potential_l is not None else "— (never selected: r = 0)"
        )
        out[c(row, 12)] = found.note
    del m
    return out


# ---------------------------------------------------------------------- Hyperspheres (Iterations)


def iterations(context: Context) -> Expected:
    """*Hyperspheres (Iterations)*: one block per iteration (up to m), the spheres around Sᵢ."""
    result = context.run.result
    code = context.run.config.readings.example_code
    out: dict[str, Any] = {
        "A3": (
            "Diagram: Sᵢ at the centre, every Sⱼ at its true distance ρ(Sⱼ, Sᵢ), the circle of "
            "Sⱼ has radius |r(Sⱼ)| — Sᵢ is inside it ⇔ Sⱼ covers Sᵢ  ·  readings " + code
        )
    }
    for t in range(1, context.m + 1):
        view = iteration_view(result, t)
        top = 5 + ITERATION_SPHERE_BLOCK * (t - 1)
        out[c(top, 1)] = view.title(result.selected, result.reduced)
        for j in range(context.m):
            row = top + 2 + j
            out[c(row, 2)] = int(view.in_d[j])
            out[c(row, 3)] = float(view.r[j])
            out[c(row, 4)] = DASH if view.rho is None else float(view.rho[j])
            out[c(row, 5)] = int(view.inside[j])
            out[c(row, 6)] = int(view.g[j])
            out[c(row, 7)] = int(view.in_l[j])
            out[c(row, 8)] = int(view.close[j])
            out[c(row, 9)] = view.status(j).value
            out[c(row, 10)] = view.counter_text(j)
    return out


# ---------------------------------------------------------------------- Hypersphere Data


def data(context: Context) -> Expected:
    """*Hypersphere Data*: the coordinates of every sphere diagram of the two sphere sheets."""
    out: dict[str, Any] = {}
    _scalars(context, out)
    _object_blocks(context, out)
    _strips(context, out)
    _windows(context, out)
    _iteration_blocks(context, out)
    return out


def _scalars(context: Context, out: dict[str, Any]) -> None:
    result = context.run.result
    m = context.m
    out["B5"] = rho_max(result)
    out["B6"] = 2 * np.pi / (m - 1)
    out["B9"] = result.characteristics.epsilon
    out["B11"] = 2 * np.pi / m
    angles, cos, sin = unit_circle()
    for k in range(CIRCLE_SEGMENTS + 1):
        out[c(5 + k, 11)] = float(angles[k])
        out[c(5 + k, 12)] = float(cos[k])
        out[c(5 + k, 13)] = float(sin[k])
    for j in range(m):
        out[c(13, 2 + j)] = float(context.run.dataset.y[j])


def _object_blocks(context: Context, out: dict[str, Any]) -> None:
    result = context.run.result
    y = context.run.dataset.y
    m = context.m
    for i in range(m):
        diagram = radial_diagram(result, i, _unit(context))
        top = 32 + OBJECT_BLOCK * i
        out[c(top + 1, 2)] = diagram.caption
        for j in range(m):
            row = top + 3 + j
            centre = j == i
            out[c(row, 2)] = float(y[j])
            if not centre:  # the centre's rank is the constant 0
                out[c(row, 3)] = int(diagram.ranks[j])
            out[c(row, 4)] = float(diagram.distances[j])
            out[c(row, 5)] = float(diagram.angles[j])
            out[c(row, 6)] = float(diagram.x[j])
            out[c(row, 7)] = float(diagram.y[j])
            close = bool(diagram.close[j])
            out[c(row, 8)] = int(close)
            out[c(row, 9)] = _point(not centre and close, diagram.x[j])
            out[c(row, 10)] = _point(not centre and close, diagram.y[j])
            out[c(row, 11)] = _point(not centre and not close, diagram.x[j])
            out[c(row, 12)] = _point(not centre and not close, diagram.y[j])
            out[c(row, 13)] = _point(centre, diagram.x[j])
            out[c(row, 14)] = _point(centre, diagram.y[j])
            out[c(row, 15)] = diagram.labels[j]
        for k in range(CIRCLE_SEGMENTS + 1):
            out[c(top + 3 + k, 18)] = float(diagram.sphere_x[k])
            out[c(top + 3 + k, 19)] = float(diagram.sphere_y[k])
        out[c(top + 10, 15)] = diagram.info[0]
        out[c(top + 11, 15)] = diagram.info[1]


def _strips(context: Context, out: dict[str, Any]) -> None:
    result = context.run.result
    m = context.m
    for strip in strips(result):
        p = strip.position
        for j in range(m):
            row = STRIPS_TOP + m * (p - 1) + j
            code = strip.code(j)
            out[c(row, 2)] = object_name(strip.centre)
            out[c(row, 3)] = strip.centre + 1
            out[c(row, 5)] = float(strip.distances[j])
            out[c(row, 6)] = strip.level
            out[c(row, 7)] = code
            out[c(row, 9)] = _point(code == 1, strip.distances[j])
            out[c(row, 10)] = _point(code == 1, strip.level)
            out[c(row, 11)] = _point(code == 0, strip.distances[j])
            out[c(row, 12)] = _point(code == 0, strip.level)
            out[c(row, 13)] = _point(code == "c", 0.0)
            out[c(row, 14)] = _point(code == "c", strip.level)
        low, high = strip.tick
        out[c(TICKS_TOP + 2 * (p - 1), 2)] = strip.radius
        out[c(TICKS_TOP + 2 * (p - 1), 3)] = low
        out[c(TICKS_TOP + 2 * (p - 1) + 1, 2)] = strip.radius
        out[c(TICKS_TOP + 2 * (p - 1) + 1, 3)] = high
        out[c(STRIP_LABELS_TOP + p - 1, 3)] = strip.level
        out[c(STRIP_LABELS_TOP + p - 1, 4)] = strip.label


def _windows(context: Context, out: dict[str, Any]) -> None:
    for window in epsilon_windows(context.run.result):
        row = WINDOWS_TOP + window.index
        out[c(row, 2)] = window.y
        out[c(row, 3)] = window.row
        out[c(row, 4)] = window.low
        out[c(row, 5)] = window.high
        out[c(row, 6)] = window.label
        segment = SEGMENTS_TOP + 2 * window.index
        out[c(segment, 2)] = window.low
        out[c(segment, 3)] = window.row
        out[c(segment + 1, 2)] = window.high
        out[c(segment + 1, 3)] = window.row


def _iteration_blocks(context: Context, out: dict[str, Any]) -> None:
    result = context.run.result
    m = context.m
    _, cos, sin = unit_circle()
    for t in range(1, m + 1):
        diagram = iteration_diagram(result, t)
        view = diagram.view
        top = ITERATION_DATA_TOP + ITERATION_SPHERE_BLOCK * (t - 1)
        out[c(top + 1, 2)] = 0 if view.selected is None else view.selected + 1
        out[c(top + 1, 4)] = diagram.scale
        out[c(top + 10, 11)] = diagram.status_line
        for j in range(m):
            row = top + 3 + j
            kind = diagram.point_kind(j)
            out[c(row, 2)] = int(view.in_d[j])
            out[c(row, 3)] = float(view.r[j])
            out[c(row, 4)] = float(abs(view.r[j]))
            out[c(row, 5)] = float(diagram.distances[j])
            out[c(row, 6)] = float(diagram.angles[j])
            out[c(row, 7)] = float(diagram.x[j])
            out[c(row, 8)] = float(diagram.y[j])
            out[c(row, 9)] = view.status(j).value
            out[c(row, 10)] = float(diagram.radii[j])
            out[c(row, 11)] = diagram.labels[j]
            for column, wanted in ((12, "L"), (14, "D"), (16, "blocked"), (18, "R")):
                out[c(row, column)] = _point(kind == wanted, diagram.x[j])
                out[c(row, column + 1)] = _point(kind == wanted, diagram.y[j])
            selected = diagram.is_selected(j)
            out[c(row, 20)] = _point(selected, diagram.x[j])
            out[c(row, 21)] = _point(selected, diagram.y[j])
            circle = diagram.circle_kind(j)
            base = CIRCLE_COLUMN + 6 * j
            for k in range(CIRCLE_SEGMENTS + 1):
                point_row = top + 3 + k
                px = float(diagram.x[j] + diagram.radii[j] * cos[k])
                py = float(diagram.y[j] + diagram.radii[j] * sin[k])
                for offset, wanted in ((0, "L"), (2, "D"), (4, "blocked")):
                    out[c(point_row, base + offset)] = _point(circle == wanted, px)
                    out[c(point_row, base + offset + 1)] = _point(circle == wanted, py)


CHECKERS: list[tuple[str, Checker, frozenset[str]]] = [
    ("Hyperspheres (Step 1)", step1, frozenset()),
    ("Hyperspheres (Iterations)", iterations, frozenset()),
    ("Hypersphere Data", data, frozenset()),
]
"""(sheet, checker, exempt cells) of the hypersphere sheets."""
