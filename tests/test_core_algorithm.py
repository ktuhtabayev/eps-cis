"""ε, Step 1, Steps 2–7, the readings and the 18 cases — hand-checked on the six-object example."""

from __future__ import annotations

import numpy as np
import pytest

from eps_cis.core.algorithm import Decision, EpsCISResult, run_eps_cis, run_steps
from eps_cis.core.cases import CASES, detect_cases
from eps_cis.core.characteristics import (
    check_p,
    closeness,
    compute_characteristics,
    epsilon,
    static_order,
)
from eps_cis.core.distances import Distances, compute_distances
from eps_cis.core.readings import (
    LITERAL,
    BlockedCover,
    Boundary,
    EpsilonFormula,
    Readings,
    Tie,
    all_readings,
)
from eps_cis.data import Dataset
from eps_cis.errors import AlgorithmUndefinedError, ConfigError
from eps_cis.notation import changes_text, object_order, object_set, removals_text

R_GOLDEN = [5.531570711, 1.735917898, 5.3140730238, 5.531570711, 0.0, 1.735917898]
"""r(S₁) … r(S₆) of the six-object example."""


def test_epsilon_follows_reading_a():
    y = [4250, 3400, 4750, 4875, 6000, 3250]
    assert epsilon(y, 10) == 925.0
    assert epsilon(y, 10, EpsilonFormula.RANGE) == 275.0
    with pytest.raises(AlgorithmUndefinedError, match="at least one object"):
        epsilon([], 2)


def test_a_non_positive_epsilon_names_the_failed_condition():
    # A = 1: ε > 0 needs min y + max y > 0
    with pytest.raises(AlgorithmUndefinedError, match=r"under A = 1.*min y \+ max y > 0") as info:
        epsilon([-5.0, 2.0], 2)
    assert "-5 + 2 = -3" in str(info.value)
    with pytest.raises(AlgorithmUndefinedError, match="min y \\+ max y > 0"):
        epsilon([-3.0, 3.0], 10)  # a sum of exactly 0 is not enough
    # A = 2: ε > 0 needs a target that is not constant
    with pytest.raises(AlgorithmUndefinedError, match=r"under A = 2.*not constant") as info:
        epsilon([3.0, 3.0], 2, "range")
    assert "max y = min y = 3" in str(info.value)
    # a negative level does not matter under A = 2
    assert epsilon([-5.0, -1.0], 2, "range") == 2.0


def test_an_empty_reduced_sample_is_flagged():
    # three objects, one nominal feature with three values: every distance is 1; y = 10, 10.5, 11;
    # p = 2 gives ε = 10.5, so every pair is ε-close, g = 3 and r = 1 for all; every candidate
    # is held only by itself (ρ = 1 is not < r = 1), so all three go to R in Step 5a
    X = np.array([[1.0], [2.0], [3.0]])
    distances = compute_distances(X, np.array([False]))
    np.testing.assert_array_equal(distances.matrix, 1.0 - np.eye(3))
    result = run_eps_cis(distances.matrix, [10.0, 10.5, 11.0], p=2)
    assert result.epsilon == 10.5
    assert result.empty
    assert result.reduced.size == 0
    assert result.selected.tolist() == [0, 1, 2]
    assert result.removed_as_candidates.tolist() == [0, 1, 2]  # |A| = 3
    assert result.blocked_candidates.size == 0
    assert result.removed_by_counters.size == 0
    assert result.idle.size == 0
    # an object without ε-neighbours is idle and keeps D non-empty
    assert run_eps_cis(distances.matrix, [10.0, 10.5, 100.0], p=10).reduced.tolist() == [2]


def test_the_output_decomposes_into_a_b_c_and_idle(default_run: EpsCISResult):
    result = default_run
    assert result.removed_as_candidates.tolist() == [0]  # A = {S₁}
    assert result.blocked_candidates.tolist() == [1, 5]  # B = {S₂, S₆}
    assert result.removed_by_counters.tolist() == [2, 3]  # C = {S₃, S₄}
    assert result.idle.tolist() == [4]  # I₀ = {S₅}
    assert not result.empty


@pytest.mark.parametrize("p", [1, 0, -3, 2.5, "10", True, None])
def test_p_must_be_an_integer_of_at_least_two(p: object):
    with pytest.raises(ConfigError, match="integer ≥ 2"):
        check_p(p)
    assert check_p(np.int64(7)) == 7


def test_closeness_rounds_both_sides():
    # 0.1 + 0.2 differs from 0.3 by a rounding error only: the difference equals ε, not < ε
    close = closeness([0.0, 0.1 + 0.2], 0.3)
    assert not close[0, 1]
    assert close[0, 0]


def test_step_1_of_the_example(default_run: EpsCISResult):
    c = default_run.characteristics
    assert c.epsilon == 925.0
    assert c.epsilon_sum == 925.0
    assert c.epsilon_range == 275.0
    np.testing.assert_array_equal(c.g, [4, 3, 3, 3, 1, 2])
    np.testing.assert_allclose(c.r, R_GOLDEN, rtol=0, atol=1e-12)
    assert object_order(c.order) == "S₂ → S₆ → S₃ → S₁ → S₄"
    np.testing.assert_array_equal(c.positions, [4, 1, 3, 5, 6, 2])
    np.testing.assert_array_equal(c.farthest, [3, 5, 0, 0, -1, 1])
    assert np.isnan(c.priority[4])
    assert c.priority[1] == pytest.approx(1 / 1.735917898)
    assert c.tied_pairs() == [(1, 5), (0, 3)]
    assert object_set(c.neighbours[0]) == "{S₁, S₂, S₃, S₄}"
    assert c.queued.tolist() == [True, True, True, True, False, True]


def test_the_iterations_of_the_example(default_run: EpsCISResult):
    first, second, third = default_run.iterations
    assert (first.selected, object_set(first.L), first.decision) == (1, "{S₁, S₂, S₃, S₄}", "5b")
    assert changes_text(first.changes) == "S₁: 4 → 3, S₃: 3 → 2, S₄: 3 → 2"
    assert removals_text(first.removals) == "—"
    assert first.queue_length == 5
    assert (second.selected, object_set(second.L)) == (5, "{S₁, S₃, S₄, S₆}")
    assert removals_text(second.removals) == "S₃ (5b), S₄ (5b)"
    assert changes_text(second.changes) == "S₁: 3 → 2, S₃: 2 → 1, S₄: 2 → 1"
    assert (third.selected, object_set(third.L), third.decision) == (0, "{S₁}", Decision.REMOVE)
    assert removals_text(third.removals) == "S₁ (5a)"
    assert third.size == 1
    assert not third.blocked
    assert Decision.REMOVE.text == "|L| = 1 → Step 5a: Sᵢ removed to R"
    assert object_set(default_run.selected) == "{S₁, S₃, S₄}"
    assert object_set(default_run.reduced) == "{S₂, S₅, S₆}"
    assert object_set(default_run.blocked) == "{S₂, S₆}"
    assert object_set(default_run.never_queued) == "{S₅}"
    assert default_run.removal_steps() == {2: (2, "5b"), 3: (2, "5b"), 0: (3, "5a")}


def test_the_trace_replays_every_state(default_run: EpsCISResult):
    assert object_order(default_run.queue_before(1)) == "S₂ → S₆ → S₃ → S₁ → S₄"
    assert object_order(default_run.queue_before(2)) == "S₆ → S₃ → S₁ → S₄"
    assert object_order(default_run.queue_before(3)) == "S₁"
    after_two = default_run.state_after(2)
    np.testing.assert_array_equal(after_two.g, [2, 3, 1, 1, 1, 2])
    assert object_set(np.flatnonzero(after_two.in_r)) == "{S₃, S₄}"
    np.testing.assert_array_equal(default_run.counter_history[-1], default_run.final.g)
    np.testing.assert_array_equal(default_run.radius_history[0], default_run.characteristics.r)
    assert default_run.membership_history.shape == (4, 6)
    np.testing.assert_array_equal(default_run.decrease_counts(), [2, 0, 2, 2, 0, 0])
    assert default_run.state_after(3) is default_run.final
    with pytest.raises(IndexError):
        default_run.state_after(4)


def test_the_eighteen_cases_occur(default_run: EpsCISResult):
    found = detect_cases(default_run)
    assert len(found) == len(CASES) == 18
    assert all(case.occurs for case in found)
    first = {case.info.number: case.where for case in found}
    assert first == {
        1: "Step 1",
        2: "Step 1",
        3: "Step 1",
        4: "Step 2",
        5: "2",
        6: "3",
        7: "1",
        8: "1",
        9: "1",
        10: "3",
        11: "1",
        12: "2",
        13: "2",
        14: "2",
        15: "run",
        16: "Step 7",
        17: "Step 7",
        18: "Step 7",
    }


EXAMPLE_READINGS = {
    "111": "{S₁, S₃, S₄}",
    "112": "{S₁, S₄, S₆}",
    "121": "{S₃, S₄}",
    "122": "{S₃, S₄, S₆}",
    "211": "{S₂, S₃, S₄, S₆}",
    "212": "{S₄, S₆}",
    "221": "{S₂, S₃, S₄, S₆}",
    "222": "{S₄, S₆}",
}


@pytest.mark.parametrize(("code", "selected"), EXAMPLE_READINGS.items())
def test_the_eight_readings_of_the_example(
    default_distances: Distances, default_dataset: Dataset, code: str, selected: str
):
    result = run_eps_cis(
        default_distances.matrix, default_dataset.y, readings=Readings.from_code(code)
    )
    assert object_set(result.selected) == selected


def test_readings_codes_and_labels():
    assert LITERAL.code == "1111"
    assert LITERAL.literal
    assert LITERAL.label == "A=1 B=1 C=1 T=1 (literal)"
    reading = Readings.from_code("1211")
    assert reading.blocked_cover is BlockedCover.KEPT
    assert reading.non_literal == ("B = 2 (kept)",)
    assert reading.label == "A=1 B=2 C=1 T=1 ⚠ B = 2 (kept)"
    assert Readings.from_code("212").code == "2121"
    assert Readings.from_code("212").example_code == "212"
    assert Readings("range", "kept", "closed", "higher-index").code == "2222"
    assert len(list(all_readings())) == 16
    assert len(list(all_readings(with_tie=False))) == 8
    for bad in ("12", "12345", "3111", "1a11"):
        with pytest.raises(ValueError, match=r"reading|switch"):
            Readings.from_code(bad)


def test_tie_reading_reverses_equal_radii(default_distances: Distances, default_dataset: Dataset):
    reading = Readings(tie=Tie.HIGHER_INDEX)
    c = compute_characteristics(default_distances.matrix, default_dataset.y, readings=reading)
    assert object_order(c.order) == "S₆ → S₂ → S₃ → S₄ → S₁"
    np.testing.assert_array_equal(
        static_order(np.array([0.0, 2.0, 1.0, 2.0]), "higher-index"), [2, 3, 1]
    )
    closed = Readings(boundary=Boundary.CLOSED)
    c2 = compute_characteristics(default_distances.matrix, default_dataset.y, readings=closed)
    assert c2.inside.sum() > c.inside.sum()


def test_the_full_version_of_penguins(penguins333: Dataset):
    from eps_cis.core.distances import compute_distances

    rho = compute_distances(penguins333.X, penguins333.quantitative).matrix
    literal = run_eps_cis(rho, penguins333.y)
    assert literal.characteristics.epsilon == 900.0
    assert (literal.selected.size, literal.reduced.size, len(literal.iterations)) == (95, 238, 239)
    kept = run_eps_cis(rho, penguins333.y, readings=Readings.from_code("1211"))
    assert (kept.selected.size, kept.reduced.size) == (252, 81)
    # k = 2 makes every pair ε-close: ε = 4500 g > the range 3600 g
    wide = compute_characteristics(rho, penguins333.y, p=2)
    assert wide.epsilon == 4500.0
    assert np.all(wide.g == penguins333.m)


def test_runs_are_checked(default_distances: Distances, default_dataset: Dataset):
    with pytest.raises(AlgorithmUndefinedError, match="at least two"):
        run_eps_cis(np.zeros((1, 1)), [1.0])
    with pytest.raises(AlgorithmUndefinedError, match="shape"):
        run_eps_cis(np.zeros((3, 3)), [1.0, 2.0])
    c = compute_characteristics(default_distances.matrix, default_dataset.y)
    with pytest.raises(AlgorithmUndefinedError, match="shape"):
        run_steps(c, np.zeros((2, 2)))
    with pytest.raises(ConfigError):
        run_eps_cis(default_distances.matrix, default_dataset.y, p=1)


def test_an_object_without_epsilon_neighbours_never_moves():
    rho = np.array([[0.0, 1.0, 2.0], [1.0, 0.0, 1.5], [2.0, 1.5, 0.0]])
    result = run_eps_cis(rho, [1.0, 1.2, 100.0], p=2, readings=Readings(epsilon="range"))
    assert result.characteristics.g.tolist() == [2, 2, 1]
    assert 2 in result.reduced
    assert result.iterations[0].selected == 0
