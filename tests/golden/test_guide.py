"""Golden tests of the step-by-step guide: its worked example is the second oracle (ADR-001).

``resources/Interpretation/ε-CIS Algorithm – Step-by-Step Guide with a Worked Example - Opus
5.5.docx`` works ε-CIS through by hand on seven penguins with four features (bill and flipper
length, quantitative; island and sex, nominal) and the body mass as y, k = 10. Its Tables 3–14
give every intermediate number of the literal reading, Table 16 the reading T = 2 and Table 17 the
eight readings A B C; the values below are transcribed from those tables.
"""

from __future__ import annotations

import numpy as np
import pytest

from eps_cis.core.algorithm import Decision, EpsCISResult, run_eps_cis
from eps_cis.core.distances import compute_distances
from eps_cis.core.readings import Readings

from ..conftest import ROOT

pytestmark = pytest.mark.golden

GUIDE = (
    ROOT
    / "resources"
    / "Interpretation"
    / "ε-CIS Algorithm – Step-by-Step Guide with a Worked Example - Opus 5.5.docx"
)

# Table 3: bill length x1, flipper length x2 (mm), island x3 (Torgersen 1, Dream 2),
# sex x4 (female 1, male 2); body mass y (g).
X = np.array(
    [
        [41, 189, 1, 1],
        [42, 189, 1, 2],
        [43, 191, 2, 2],
        [43, 201, 1, 2],
        [40, 185, 2, 1],
        [44, 185, 1, 1],
        [50, 205, 2, 2],
    ],
    dtype=float,
)
QUANTITATIVE = np.array([True, True, False, False])
Y = np.array([3000, 3800, 3900, 4700, 4800, 4900, 5000], dtype=float)
K = 10

# Table 5: the rescaled quantitative features.
UNIFIED = np.array(
    [[0.1, 0.2], [0.2, 0.2], [0.3, 0.3], [0.3, 0.8], [0.0, 0.0], [0.4, 0.0], [1.0, 1.0]]
)
# Table 6 (and Appendix A): Zhuravlev distances.
RHO = np.array(
    [
        [0.0, 1.1, 2.3, 1.8, 1.3, 0.5, 3.7],
        [1.1, 0.0, 1.2, 0.7, 2.4, 1.4, 2.6],
        [2.3, 1.2, 0.0, 1.5, 1.6, 2.4, 1.4],
        [1.8, 0.7, 1.5, 0.0, 3.1, 1.9, 1.9],
        [1.3, 2.4, 1.6, 3.1, 0.0, 1.4, 3.0],
        [0.5, 1.4, 2.4, 1.9, 1.4, 0.0, 3.6],
        [3.7, 2.6, 1.4, 1.9, 3.0, 3.6, 0.0],
    ]
)
# Table 7: g, r and 1/r of Step 1.
G = [1, 2, 2, 4, 4, 4, 4]
R = [0.0, 1.2, 1.2, 3.1, 3.1, 3.6, 3.6]
PRIORITY = [None, 0.8333, 0.8333, 0.3226, 0.3226, 0.2778, 0.2778]
# Table 8: the queue of Step 2 (0-based indices).
QUEUE = [1, 2, 3, 4, 5, 6]
# Table 12: the rounds — Sᵢ, L, the step, the objects moved to R.
ROUNDS = [
    (1, [1, 3, 4, 5, 6], Decision.CORRECT, []),
    (2, [2, 3, 4, 5, 6], Decision.CORRECT, []),
    (3, [3, 5, 6], Decision.CORRECT, [5, 6]),
    (4, [4], Decision.REMOVE, [4]),
]
# Table 13: the counters g after every round (an object's last counter is kept once in R).
COUNTERS = [
    [1, 2, 2, 4, 4, 4, 4],
    [1, 2, 2, 3, 3, 3, 3],
    [1, 2, 2, 2, 2, 2, 2],
    [1, 2, 2, 2, 2, 1, 1],
    [1, 2, 2, 2, 2, 1, 1],
]
# Table 17 (A B C, T = 1) and Table 16 (T = 2): rounds, R (0-based).
READINGS = {
    "1111": (4, [4, 5, 6]),
    "1121": (3, [2, 5, 6]),
    "1211": (4, [1, 4, 5, 6]),
    "1221": (3, [1, 2, 5, 6]),
    "2111": (2, [3, 4, 5, 6]),
    "2121": (2, [2, 3, 5, 6]),
    "2211": (2, [3, 4, 5, 6]),
    "2221": (2, [2, 3, 5, 6]),
    "1112": (4, [3, 5, 6]),
}


def run(code: str = "1111") -> EpsCISResult:
    """ε-CIS on the guide's seven objects."""
    distances = compute_distances(X, QUANTITATIVE)
    return run_eps_cis(distances.matrix, Y, k=K, readings=Readings.from_code(code))


def test_the_guide_is_in_the_resources():
    assert GUIDE.is_file()


def test_step0_rescaled_features_and_distances():
    distances = compute_distances(X, QUANTITATIVE)
    np.testing.assert_allclose(distances.unified[:, :2], UNIFIED, atol=1e-12)
    np.testing.assert_allclose(distances.matrix, RHO, atol=1e-9)


def test_epsilon_and_step1():
    c = run().characteristics
    assert c.epsilon == 800.0  # (3000 + 5000)/10
    assert c.g.tolist() == G
    np.testing.assert_allclose(c.r, R, atol=1e-9)
    for priority, expected in zip(c.priority, PRIORITY, strict=True):
        if expected is not None:
            assert round(float(priority), 4) == expected
    assert run("2111").characteristics.epsilon == 200.0
    assert run("2111").characteristics.g.tolist() == [1, 2, 2, 2, 3, 3, 2]  # Table 16, A


def test_the_queue_of_step2():
    result = run()
    assert result.queue_before(1).tolist() == QUEUE
    assert result.queue_before(4).tolist() == [4]  # S₅ alone in round 4


def test_the_rounds():
    result = run()
    assert len(result.iterations) == len(ROUNDS)
    for record, (selected, members, decision, removed) in zip(
        result.iterations, ROUNDS, strict=True
    ):
        assert record.selected == selected
        assert record.L.tolist() == members
        assert record.decision is decision
        assert record.removed.tolist() == removed
    assert result.counter_history.tolist() == COUNTERS


def test_the_output():
    result = run()
    assert result.selected.tolist() == [4, 5, 6]  # R = {S₅, S₆, S₇}
    assert result.reduced.tolist() == [0, 1, 2, 3]  # D = {S₁, S₂, S₃, S₄}
    assert result.blocked.tolist() == [1, 2, 3]  # S₂, S₃, S₄ stay in D blocked
    assert result.never_queued.tolist() == [0]  # S₁: g = 1


@pytest.mark.parametrize(("code", "expected"), list(READINGS.items()))
def test_the_readings(code: str, expected: tuple[int, list[int]]):
    rounds, selected = expected
    result = run(code)
    assert len(result.iterations) == rounds
    assert result.selected.tolist() == selected


def test_the_tie_reading_takes_the_larger_index_first():
    result = run("1112")
    assert [record.selected for record in result.iterations] == [2, 1, 4, 3]  # S₃, S₂, S₅, S₄
