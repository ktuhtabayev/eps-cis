"""Property-based tests of the invariants of ε-CIS (there is no step-by-step guide yet, ADR-001).

For random samples and every reading: Sᵢ ∈ L; every iteration removes or blocks Sᵢ; at most m
iterations; every object of D with r > 0 has g ≥ 2 before every iteration; R ∩ D = ∅ and
R ∪ D = E₀; the replayed states agree with the run.
"""

from __future__ import annotations

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from eps_cis.core.algorithm import run_eps_cis
from eps_cis.core.cases import detect_cases
from eps_cis.core.distances import compute_distances
from eps_cis.core.readings import Readings, all_readings

READINGS = list(all_readings())


@st.composite
def samples(draw: st.DrawFn) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, Readings]:
    m = draw(st.integers(2, 14))
    n_q = draw(st.integers(0, 3))
    n_j = draw(st.integers(0 if n_q else 1, 2))
    quantitative = [draw(st.lists(st.integers(0, 6), min_size=m, max_size=m)) for _ in range(n_q)]
    nominal = [draw(st.lists(st.integers(1, 3), min_size=m, max_size=m)) for _ in range(n_j)]
    X = np.array(quantitative + nominal, dtype=float).T.reshape(m, n_q + n_j)
    mask = np.array([True] * n_q + [False] * n_j)
    y = np.array(draw(st.lists(st.integers(1, 50), min_size=m, max_size=m)), dtype=float)
    k = draw(st.integers(2, 12))
    reading = draw(st.sampled_from(READINGS))
    return X, mask, y, k, reading


@given(samples())
@settings(max_examples=150, deadline=None)
def test_the_invariants_hold(sample):
    X, mask, y, k, reading = sample
    if reading.epsilon.value == "range" and y.max() == y.min():
        return  # ε = 0: a usage error, tested elsewhere
    rho = compute_distances(X, mask).matrix
    result = run_eps_cis(rho, y, k=k, readings=reading)
    m = y.size
    assert len(result.iterations) <= m
    selected, reduced = set(result.selected.tolist()), set(result.reduced.tolist())
    assert not selected & reduced
    assert selected | reduced == set(range(m))
    seen = set()
    for record in result.iterations:
        before = result.state_after(record.t - 1)
        i = record.selected
        assert i in record.L.tolist()  # Sᵢ ∈ L, so |L| = 0 never happens
        assert before.in_d[i]
        assert before.r[i] > 0
        assert np.all(before.g[before.in_d & (before.r > 0)] >= 2)
        after = result.state_after(record.t)
        assert (not after.in_d[i]) or after.r[i] < 0  # removed or blocked
        assert i not in seen
        seen.add(i)
        assert np.all(after.g >= 1)
    np.testing.assert_array_equal(result.state_after(len(result.iterations)).g, result.final.g)
    assert len(detect_cases(result)) == 18
    # an object with r = 0 never moves
    assert (
        set(np.flatnonzero(result.characteristics.r == 0).tolist()) <= reduced
        or reading.boundary.value == "closed"
    )
