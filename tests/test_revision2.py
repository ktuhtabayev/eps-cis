"""The second round: intervals, quota, replay, theory and the frozen first round (ADR-040)."""

from __future__ import annotations

import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np
import pytest
from scipy import stats as sp

from eps_cis.core.algorithm import run_eps_cis
from eps_cis.core.readings import Readings
from eps_cis.core.regression import TieRule, knn_predict
from eps_cis.errors import AlgorithmUndefinedError
from eps_cis.services.revision.grid import BASELINE_LABELS, STAGES, Cell, load_dataset
from eps_cis.services.revision.runner import cache_folder, dataset_entries, load_cell
from eps_cis.services.revision2 import theory
from eps_cis.services.revision2.driver import (
    Revision2Settings,
    plan,
    replay_path,
    run_revision2,
    source_code,
    theory_path,
)
from eps_cis.services.revision2.intervals import (
    bootstrap_indices,
    bootstrap_medians,
    corrected_interval,
    friedman_detail,
    signed_rank,
    signed_rank_counts,
)
from eps_cis.services.revision2.outputs import MANIFEST, check_manifest
from eps_cis.services.revision2.quota import apply_quota, required, target_deciles
from eps_cis.services.revision2.replay import ReplayError, quota_label, replay

from .conftest import ROOT

ROUND1 = ROOT / "exports" / "revision"
ROUND2 = ROOT / "exports" / "revision2"
HELD_BACK = ("college-private-777", "credit-data-4037", "hall-of-fame-1320",
             "irish-education-438", "scat-91", "south-african-heart-462")  # fmt: skip
"""The datasets whose round-1 cells are not in the repository (ADR-036)."""


# ---------------------------------------------------------------------- the first round is frozen


def test_the_first_round_is_unchanged():
    """No file of exports/revision and exports/article differs from its recorded SHA-256."""
    manifest = ROUND2 / MANIFEST
    found = check_manifest(manifest, ROOT)
    assert found["changed"] == []
    for name in found["missing"]:  # only files that git keeps out may be absent
        assert name.startswith("exports/article/") or any(f"/{d}/" in name for d in HELD_BACK), name
    listed = {line.split("  ", 1)[1] for line in manifest.read_text("utf-8").splitlines()}
    present = {path.relative_to(ROOT).as_posix() for path in ROUND1.rglob("*") if path.is_file()}
    assert present <= listed, "a file was added to exports/revision"
    assert found["files"] + len(found["missing"]) == len(listed) == 1165


def test_a_changed_or_missing_file_is_found(tmp_path: Path):
    (tmp_path / "a.txt").write_bytes(b"a")
    digest = hashlib.sha256(b"a").hexdigest()
    manifest = tmp_path / "list.sha256"
    manifest.write_text(f"{digest}  a.txt\n{digest}  b.txt\n", encoding="utf-8")
    assert check_manifest(manifest, tmp_path) == {"files": 1, "changed": [], "missing": ["b.txt"]}
    (tmp_path / "a.txt").write_bytes(b"b")
    assert check_manifest(manifest, tmp_path)["changed"] == ["a.txt"]


def test_outputs_of_the_first_round_are_refused():
    with pytest.raises(ValueError, match="outputs of round 1"):
        Revision2Settings(output=ROUND1, source=ROUND1).part_names()


# ---------------------------------------------------------------------- intervals


def test_the_corrected_interval():
    rng = np.random.default_rng(1)
    values = rng.normal(1.0, 0.1, size=100)
    share = np.full(100, 1 / 9)
    found = corrected_interval(values, share)
    s, t = float(np.std(values, ddof=1)), float(sp.t.ppf(0.975, 99))
    half = t * s * math.sqrt(1 / 100 + 1 / 9)
    assert found.mean == pytest.approx(values.mean())
    assert (found.low, found.high) == pytest.approx((values.mean() - half, values.mean() + half))
    naive = t * s / 10
    assert (found.naive_low, found.naive_high) == pytest.approx(
        (values.mean() - naive, values.mean() + naive)
    )
    with_gap = corrected_interval(np.r_[values, np.nan, np.inf], np.full(102, 1 / 9))
    assert (with_gap.n, with_gap.dropped) == (100, 2)
    assert with_gap.mean == pytest.approx(values.mean())


def test_the_bootstrap_of_a_median():
    values = np.linspace(0.9, 1.1, 16)
    indices = bootstrap_indices(16)
    assert indices.shape == (10_000, 16)
    assert np.array_equal(indices, bootstrap_indices(16))  # a fixed seed
    median, low, high = bootstrap_medians(values, indices)
    assert median == pytest.approx(1.0)
    medians = np.median(values[indices], axis=1)
    assert (low, high) == pytest.approx(tuple(np.quantile(medians, [0.025, 0.975])))


def test_signed_rank_counts():
    for n in range(1, 9):
        sums = [
            sum(rank for rank, sign in enumerate(signs, 1) if sign)
            for signs in itertools.product((0, 1), repeat=n)
        ]
        assert signed_rank_counts(n).tolist() == np.bincount(sums).tolist()


def test_the_signed_rank_test_and_its_interval():
    rng = np.random.default_rng(3)
    for n in (6, 11, 16):
        first, second = rng.normal(1.0, 0.1, n), rng.normal(1.02, 0.1, n)
        found = signed_rank(first, second)
        reference = sp.wilcoxon(first, second, method="exact")  # two-sided by default
        assert found.exact
        assert found.statistic == pytest.approx(reference.statistic)
        assert found.p_value == pytest.approx(reference.pvalue)
        d = first - second
        walsh = np.sort([(d[i] + d[j]) / 2 for i in range(n) for j in range(i, n)])
        assert found.estimate == pytest.approx(np.median(walsh))
        assert (found.lower, found.higher, found.tied) == (np.sum(d < 0), np.sum(d > 0), 0)
        # the interval holds exactly the shifts that the test does not reject
        inside = np.linspace(found.low, found.high, 7)[1:-1]
        assert all(sp.wilcoxon(d - shift, method="exact").pvalue > 0.05 for shift in inside)
        outside = (found.low - 1e-6, found.high + 1e-6)
        assert all(sp.wilcoxon(d - shift, method="exact").pvalue <= 0.05 for shift in outside)
        assert found.coverage >= 0.95


def test_the_signed_rank_test_with_zeros():
    found = signed_rank([1.0, 1.0, 0.9, 0.8, 0.7], [1.0, 1.0, 1.0, 1.0, 1.0])
    assert (found.lower, found.higher, found.tied) == (3, 0, 2)
    same = signed_rank([1.0, 1.0], [1.0, 1.0])
    assert (same.p_value, same.tied) == (1.0, 2)


def test_the_friedman_test_in_every_form():
    rng = np.random.default_rng(5)
    table = {name: rng.normal(1, 0.1, 12).round(2).tolist() for name in "ABCD"}
    table["B"][0] = table["A"][0]
    found = friedman_detail(table)
    reference = sp.friedmanchisquare(*table.values())
    assert found.statistic == pytest.approx(reference.statistic)
    assert found.p_value == pytest.approx(reference.pvalue)
    assert found.uncorrected == pytest.approx(found.statistic * found.correction)
    assert 0 in found.ties
    n, k = 12, 4
    f = (n - 1) * found.statistic / (n * (k - 1) - found.statistic)
    assert found.iman_davenport == pytest.approx(f)
    assert (found.df1, found.df2) == (3, 33)
    assert found.iman_davenport_p == pytest.approx(sp.f.sf(f, 3, 33))
    assert sum(found.ranks.values()) == pytest.approx(k * (k + 1) / 2)


# ---------------------------------------------------------------------- the tie rule (Part 6)


@pytest.mark.parametrize("k", [1, 3, 5, 9])
def test_the_average_rule_uses_every_object_up_to_the_kth_distance(k: int):
    """ŷ = mean of y over all training objects at ρ ≤ d_k, so more than k objects under ties."""
    rng = np.random.default_rng(k)
    rho = rng.integers(0, 5, size=(60, 30)).astype(float)
    y = rng.normal(size=30)
    found = knn_predict(rho, y, k, TieRule.AVERAGE)
    more = 0
    for row, prediction in zip(rho, found, strict=True):
        bound = np.sort(row)[k - 1]
        near = row <= bound
        more += int(near.sum() > k)
        assert prediction == pytest.approx(y[near].mean(), abs=1e-12)
    assert more > 0  # the sample has ties at the boundary


# ---------------------------------------------------------------------- the quota (Part 8)


def test_the_quota_returns_objects_in_the_visiting_order():
    y = np.arange(20.0)  # two objects per decile
    assert target_deciles(y).tolist() == [i // 2 for i in range(20)]
    assert (required(2, 0.1), required(20, 0.1), required(21, 0.1), required(0, 0.2)) == (
        1,
        2,
        3,
        0,
    )
    reduced = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
    order = [19, 18, 16, 17]  # smallest radius first
    filled = apply_quota(y, reduced, order, 0.1)
    assert filled.tolist() == [*reduced, 16, 19]
    assert apply_quota(y, reduced, order, 0.0).tolist() == reduced
    assert apply_quota(y, reduced, order, 1.0).tolist() == list(range(20))
    with pytest.raises(ValueError, match="between 0 and 1"):
        apply_quota(y, reduced, order, 1.2)


# ---------------------------------------------------------------------- the replay


@pytest.fixture(scope="module")
def saved() -> Cell:
    cell = load_cell(cache_folder(ROUND1, STAGES["main"], source_code(ROUND1)), "cats-144", 3)
    assert cell is not None
    return cell


def test_the_replay_equals_the_saved_cell(saved: Cell):
    data = load_dataset(dataset_entries(ROOT, ["cats-144"])[0], STAGES["main"])
    found = replay(data, saved, draws=100)
    assert found["compared"] > 2000
    assert set(BASELINE_LABELS.values()) < set(found["mae"])
    committed = json.loads(replay_path(ROUND2, "main", "cats-144", 3).read_text("utf-8"))
    for name in ("mae", "size", "ties", "quota", "mean_mae", "n_test", "n_train"):
        assert json.loads(json.dumps(found[name])) == committed[name]
    # the pooled MAE is the mean of the fold values weighted by the fold sizes
    size = np.array(found["n_test"])
    row = next(r for r in saved.rows if (r["method"], r["variant"], r["p"], r["k"], r["tie_rule"])
               == ("D", "1111", 10, 3, "average"))  # fmt: skip
    own = np.array(found["mae"]["D (1111)"]["3"])
    assert float((size * own).sum() / size.sum()) == pytest.approx(row["mae"])
    # the quota only adds objects
    for q in (0.1, 0.2):
        label = quota_label("1111", q)
        grown = np.array(found["size"][label]) - np.array(found["size"]["D (1111)"])
        assert grown.tolist() == found["quota"][label]["added"]
        assert (grown >= 0).all()


def test_the_replay_stops_at_a_difference(saved: Cell):
    data = load_dataset(dataset_entries(ROOT, ["cats-144"])[0], STAGES["main"])
    row = next(r for r in saved.rows if r["method"] == "T" and r["k"] == 9)
    old = row["mae"]
    row["mae"] = old * (1 + 1e-6)
    try:
        with pytest.raises(ReplayError, match="MAE of main · cats-144 · seed 3 · T · k = 9"):
            replay(data, saved, draws=2)
    finally:
        row["mae"] = old


def test_the_plan_skips_what_is_saved(tmp_path: Path):
    settings = Revision2Settings(
        output=tmp_path, source=ROUND1, datasets=("cats-144",), seeds=(0,), workers=1,
        parts="replay,theory", samples=60, root=ROOT,
    )  # fmt: skip
    code = source_code(ROUND1)
    jobs, done = plan(settings, code)
    assert (len(jobs), done) == (2 + 1 + theory.CHUNKS, 0)
    lines: list[str] = []
    run_revision2(
        Revision2Settings(output=tmp_path, source=ROUND1, datasets=("cats-144",), seeds=(0,),
                          workers=1, parts="replay", root=ROOT), lines.append
    )  # fmt: skip
    assert any("values equal to round 1" in line for line in lines)
    jobs, done = plan(settings, code)
    assert (len(jobs), done) == (1 + theory.CHUNKS, 2)
    assert not theory_path(tmp_path, "cats-144").is_file()
    with pytest.raises(ValueError, match="unknown part"):
        Revision2Settings(parts="other").part_names()


# ---------------------------------------------------------------------- the theory (Part 7)


@pytest.mark.parametrize("code", theory.ALL_CODES)
def test_the_candidate_and_the_counters(code: str):
    """The candidate is in L; no object with g = 1 is in L; no counter falls below 1."""
    readings = Readings.from_code(code)
    rng = np.random.default_rng(11)
    rounds = idle_in_l = 0
    for _ in range(60):
        rho, y, p = theory.random_sample(rng)
        try:
            result = run_eps_cis(rho, y, p=p, readings=readings)
        except AlgorithmUndefinedError:
            continue
        found = theory.check_run(result)
        assert found["candidate_not_in_l"] == 0
        assert found["counter_1_in_l"] == 0
        assert found["lowest_counter"] >= 1
        assert (result.initial_state().g >= 1).all()  # g counts the object itself
        for state in (result.initial_state(), result.final):
            assert theory.condition_failures(rho, state, readings) == 0
        rounds += found["candidates"]
        idle_in_l += found["idle_in_l"]
        if code[2] == "1":
            assert found["idle_in_l"] == found["idle_removed"] == 0
    assert rounds > 50
    assert (idle_in_l > 0) == (code[2] == "2")


def test_the_worked_example():
    """x = (3, 3, 0), y = (5, 2, 8), p = 2: S₂ is idle, and C = 2 removes it."""
    found = theory.worked_example()
    assert found["1111"]["R"] == [1, 3]
    assert found["1111"]["idle_in_l"] == 0
    assert found["1121"]["R"] == [2, 3]
    assert found["1121"]["r"][1] == 0
    assert found["1121"]["idle_removed"] == 1


def test_the_saved_checks_hold():
    """The 6,000 random samples and the sixteen datasets: no violation."""
    parts = [json.loads(theory_path(ROUND2, f"random-{i}").read_text("utf-8")) for i in range(6)]
    assert sum(part["samples"] for part in parts) == theory.SAMPLES
    saved = [*parts, *(json.loads(p.read_text("utf-8"))
                       for p in (ROUND2 / "cache" / "theory").glob("*[0-9].json")
                       if not p.name.startswith("random"))]  # fmt: skip
    assert len(saved) == 6 + 16
    for found in saved:
        for code, counts in found["variants"].items():
            assert counts["candidate_not_in_l"] == counts["counter_1_in_l"] == 0
            assert counts["condition_failures"] == 0
            assert counts["lowest_counter"] >= 1
            if code[2] == "1":
                assert counts["idle_in_l"] == counts["idle_removed"] == 0


def test_the_random_checks_are_reproducible():
    first = theory.random_checks(20, 0, codes=("1111", "2122"))
    assert first == theory.random_checks(20, 0, codes=("1111", "2122"))
    assert first["variants"]["1111"]["candidate_not_in_l"] == 0
