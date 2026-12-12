"""Steps 1–5 as hyperspheres — the geometry of the six-object example's sphere sheets (ADR-022)."""

from __future__ import annotations

import numpy as np
import pytest

from eps_cis.core.algorithm import EpsCISResult, run_eps_cis
from eps_cis.core.hyperspheres import (
    CIRCLE_SEGMENTS,
    STRIP_TICK,
    Status,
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
from eps_cis.notation import object_set


def test_unit_circle_has_25_points():
    angles, cos, sin = unit_circle()
    assert angles.size == CIRCLE_SEGMENTS + 1
    assert cos[0] == 1.0
    assert sin[6] == 1.0
    assert cos[-1] == pytest.approx(1.0)


def test_sphere_profiles_of_the_example(default_run: EpsCISResult):
    profiles = sphere_profiles(default_run)
    first = profiles[0]
    assert (first.close_inside, first.close_on, first.far_inside, first.far_on) == (2, 1, 2, 0)
    assert first.counted == first.g == 4
    assert first.consistent
    assert containers_text(first.inside) == "{S₂, S₃, S₅, S₆}"
    assert (
        first.note("S₁") == "2 ε-far object(s) inside: the sphere is wider than the ε-window in y"
    )
    assert profiles[1].note("S₂") == "only ε-neighbours inside"
    isolated = profiles[4]
    assert isolated.radius == 0
    assert isolated.farthest == -1
    assert (isolated.close_inside, isolated.close_on) == (0, 0)
    assert isolated.note("S₅") == "g = 1: the sphere has radius 0 — S₅ is isolated in the target"
    assert all(profile.consistent for profile in profiles)


def test_containments_of_the_example(default_run: EpsCISResult):
    found = containments(default_run)
    first = found[0]
    assert containers_text(first.containers) == "{S₂}"
    assert (first.close, first.far) == (1, 0)
    assert containers_text(first.surface) == "{S₃, S₄}"
    assert first.potential_l == 2
    assert first.note.startswith("on the surface of 2 sphere(s)")
    assert found[4].potential_l is None
    assert found[2].note == ""
    assert containers_text(()) == "∅"


def test_radial_diagram_of_s1(default_run: EpsCISResult):
    diagram = radial_diagram(default_run, 0, "g")
    assert diagram.caption == "S₁  ·  y = 4250 g  ·  g = 4  ·  r = 5.532"
    assert diagram.info == ("g = 4  ·  r = 5.532  ·  queue #4", "y = 4250 g  ·  ε = 925 g")
    assert diagram.ranks.tolist() == [0, 1, 4, 5, 3, 2]
    assert diagram.labels[0] == "S₁"
    assert diagram.labels[1] == "S₂  1.25"
    assert diagram.labels[3] == "S₄  5.53  = r"
    assert diagram.x[1] == pytest.approx(0.0, abs=1e-15)
    assert diagram.y[1] == pytest.approx(1.2500670062 / 5.531570711)
    assert diagram.close.tolist() == [False, True, True, True, False, False]
    assert diagram.far.tolist() == [False, False, False, False, True, True]
    assert diagram.sphere_x[0] == pytest.approx(1.0)
    assert rho_max(default_run) == 5.531570711
    never = radial_diagram(default_run, 4)
    assert never.info == ("g = 1  ·  r = 0.000  ·  never in the queue", "y = 6000  ·  ε = 925")
    assert never.caption == "S₅  ·  y = 6000  ·  g = 1  ·  r = 0.000"


def test_strips_follow_the_queue(default_run: EpsCISResult):
    found = strips(default_run)
    assert [strip.centre for strip in found] == [1, 5, 2, 0, 3, 4]
    first = found[0]
    assert first.level == 6.0
    assert first.tick == (6.0 - STRIP_TICK, 6.0 + STRIP_TICK)
    assert first.label == "S₂  r = 1.74"
    assert [first.code(j) for j in range(6)] == [1, "c", 0, 0, 0, 1]
    assert found[-1].label == "S₅  r = 0.00"


def test_epsilon_windows(default_run: EpsCISResult):
    windows = epsilon_windows(default_run)
    assert (windows[0].low, windows[0].high, windows[0].row) == (3325.0, 5175.0, 6.0)
    assert windows[0].label == "S₁  4250"
    assert windows[5].row == 1.0


def test_iteration_views_of_the_example(default_run: EpsCISResult):
    first = iteration_view(default_run, 1)
    assert first.selected == 1
    assert object_set(first.members) == "{S₁, S₂, S₃, S₄}"
    assert first.status(1) is Status.SELECTED
    assert first.status(0) is Status.COVERS
    assert first.status(4) is Status.ZERO
    assert first.status(5) is Status.APART
    assert first.counter_text(0) == "4 → 3"
    assert first.counter_text(1) == ""
    assert first.title(default_run.selected, default_run.reduced) == (
        "Iteration 1  ·  Sᵢ = S₂  ·  L = {S₁, S₂, S₃, S₄}  ·  "
        "|L| > 1 → Step 5b: Sᵢ blocked, counters corrected"
    )
    second = iteration_view(default_run, 2)
    assert second.status(1) is Status.BLOCKED
    assert second.counter_text(2) == "2 → 1  → R"
    assert second.removed.tolist() == [False, False, True, True, False, False]
    third = iteration_view(default_run, 3)
    assert third.status(2) is Status.IN_R
    stopped = iteration_view(default_run, 4)
    assert stopped.stopped
    assert stopped.rho is None
    assert stopped.status(0) is Status.IN_R
    assert stopped.status(1) is Status.IN_D
    assert stopped.title(default_run.selected, default_run.reduced) == (
        "Iteration 4  ·  queue empty → Step 6: stop  ·  R = {S₁, S₃, S₄}  ·  D = {S₂, S₅, S₆}"
    )
    with pytest.raises(IndexError):
        iteration_view(default_run, 0)


def test_iteration_diagrams_of_the_example(default_run: EpsCISResult):
    first = iteration_diagram(default_run, 1)
    assert first.scale == pytest.approx(9.8130744158)
    assert first.status_line == "Sᵢ = S₂   ·   L = {S₁, S₂, S₃, S₄}   ·   Step 5b"
    assert first.labels[0] == "S₁  g 4→3"
    assert first.labels[1] == "S₂  = Sᵢ"
    assert first.labels[5] == "S₆"
    assert [first.point_kind(j) for j in range(6)] == ["L", None, "L", "L", "D", "D"]
    assert first.is_selected(1)
    assert [first.circle_kind(j) for j in range(6)] == ["L", "L", "L", "L", None, "D"]
    xs, ys = first.circle(0)
    assert xs[0] == pytest.approx(0.563693953252167)
    assert ys[0] == pytest.approx(0.127387906504334)
    second = iteration_diagram(default_run, 2)
    assert second.labels[1] == "S₂  (blocked)"
    assert second.point_kind(1) == "blocked"
    assert second.circle_kind(1) == "blocked"
    third = iteration_diagram(default_run, 3)
    assert third.status_line == "Sᵢ = S₁   ·   L = {S₁}   ·   Step 5a"
    assert third.labels[2] == "S₃  (R)"
    assert third.point_kind(2) == "R"
    assert third.circle_kind(2) is None
    stopped = iteration_diagram(default_run, 4)
    assert not stopped.active
    assert stopped.scale == 1.0
    assert stopped.point_kind(0) is None
    assert stopped.circle_kind(1) is None
    assert not stopped.is_selected(1)
    assert stopped.labels == ("",) * 6
    assert stopped.status_line.startswith("Queue empty → Step 6: stop   ·   R = {S₁, S₃, S₄}")


def test_a_sample_without_spread_draws_on_the_unit_scale():
    result = run_eps_cis(np.zeros((2, 2)), [1.0, 2.0], p=2)
    assert rho_max(result) == 0.0
    diagram = radial_diagram(result, 0)
    np.testing.assert_array_equal(diagram.x, [0.0, 0.0])
    assert diagram.labels == ("S₁", "S₂  0.00  = r")  # ε-close at ρ = r = 0
    assert iteration_view(result, 1).stopped
