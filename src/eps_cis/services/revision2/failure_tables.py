"""Tables of Parts 6, 7 and 8: ties, the theory checks, the failure mode and the quota."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np

from eps_cis.services.revision import stats
from eps_cis.services.revision.grid import NEIGHBOURS
from eps_cis.services.revision.summaries import name_of
from eps_cis.services.revision2.evidence import Evidence
from eps_cis.services.revision2.intervals import signed_rank
from eps_cis.services.revision2.quota import DECILES, QUOTAS
from eps_cis.services.revision2.replay import CODES, quota_label
from eps_cis.services.revision2.sheets import (
    ALPHA,
    DASH,
    Sheet,
    number,
    p_value,
    percent,
    ratio,
    share,
    significant,
)
from eps_cis.services.revision2.stat_tables import Numbers, ks
from eps_cis.services.revision2.theory import ALL_CODES, condition_text

WEAK = ("Auto-MPG", "Automobile", "Hall-of-Fame", "Penguins")
"""The four datasets where D of 1111 was no better than random subsets of its size in round 1."""
CONTRAST = ("Credit", "Arrhythmia")
"""Two datasets for comparison."""
CLOSED = tuple(code for code in ALL_CODES if code[2] == "2")
"""The variants with the closed sphere (C = 2)."""
LOW_SHARE = 0.10
"""A decile that keeps less than this share is counted as thinned out (the smaller quota)."""

# ---------------------------------------------------------------------- Part 6


def ties_sheet(ev: Evidence, numbers: Numbers) -> Sheet:
    """How often ties at the k-th distance add neighbours, and how many."""
    sheet = Sheet(
        "s_ties",
        "Ties at the k-th neighbour: share of the held-out predictions (ten seeds) that average "
        "more than k training objects, and in parentheses the mean number of objects that these "
        "predictions average.",
        ["Dataset", *(f"{s}, {ks(k)}" for s in ("T", "D 1111") for k in NEIGHBOURS)],
        ["dataset", "sample", "k", "predictions", "share_more_than_k", "mean_neighbours"],
        size="scriptsize",
        landscape=True,
        note="The rule averages the targets of every training object at a distance of at most the "
        "k-th smallest distance d_k; distances are rounded to 10 decimals before they are "
        "compared.",
    )
    everything: dict[tuple[str, int], list[float]] = {}
    for d in ev.ids:
        cells = [ev.short(d)]
        for sample in ("T", "D (1111)"):
            for k in NEIGHBOURS:
                found = [c["ties"][sample][str(k)] for c in ev.replayed["main"][d]]
                total = sum(c["m"] for c in ev.replayed["main"][d])
                more = sum(f["more_than_k"] for f in found)
                used = sum(f["neighbours_used"] for f in found)
                part, mean = more / total, used / more if more else None
                everything.setdefault((sample, k), []).append(part)
                cells.append(f"{percent(part, 1)} ({number(mean, 1)})" if more else "0 %")
                sheet.data.append([ev.short(d), sample, k, total, part, mean])
                key = f"ties.{ev.short(d)}.{name_of(sample)}.k{k}"
                numbers[f"{key}.share"], numbers[f"{key}.mean_neighbours"] = part, mean
        sheet.rows.append(cells)
    for (sample, k), parts in everything.items():
        numbers[f"ties.median.{name_of(sample)}.k{k}.share"] = float(np.median(parts))
    return sheet


# ---------------------------------------------------------------------- Part 7


def condition_sheet(ev: Evidence, numbers: Numbers) -> Sheet:
    """The exact condition of "the candidate belongs to L" and its checks."""
    samples = sum(int(part["samples"]) for part in ev.random_theory)
    sheet = Sheet(
        "s_conditions",
        "When an object of D belongs to its own set L, per variant ABCT, and the checks: on "
        f"{samples} random samples and on the {len(ev.ids)} datasets (p = 10, all objects). "
        "Candidates: rounds checked; violations: rounds whose candidate is not in L, or that have "
        "an object with g = 1 in L; lowest g: the smallest counter ever seen.",
        ["ABCT", "Sᵢ ∈ L(Sᵢ) if and only if", "Candidates, random", "Violations", "Lowest g",
         "Candidates, datasets", "Violations", "Lowest g"],
        ["variant", "condition", "random_runs", "random_candidates", "random_candidate_not_in_l",
         "random_counter_1_in_l", "random_condition_failures", "random_lowest_counter",
         "dataset_candidates", "dataset_candidate_not_in_l", "dataset_counter_1_in_l",
         "dataset_condition_failures", "dataset_lowest_counter"],
        text_columns=2,
        size="scriptsize",
        note="A candidate comes from the queue, so its radius r is above 0. Then another object "
        "is ε-close and g ≥ 2 as long as the object is in D. So every condition holds for a "
        "candidate. g counts the object itself.",
    )  # fmt: skip
    violations = 0
    for code in ALL_CODES:
        rnd = [part["variants"][code] for part in ev.random_theory]
        own = [ev.theory[d]["variants"][code] for d in ev.ids]
        names = ("candidates", "candidate_not_in_l", "counter_1_in_l", "condition_failures")
        a = [sum(int(v[name]) for v in rnd) for name in names]
        b = [sum(int(v[name]) for v in own) for name in names]
        low = [min(int(v["lowest_counter"]) for v in found) for found in (rnd, own)]
        violations += sum(a[1:]) + sum(b[1:])
        sheet.add(
            [code, condition_text(code), str(a[0]), str(sum(a[1:])), str(low[0]), str(b[0]),
             str(sum(b[1:])), str(low[1])],
            [code, condition_text(code), sum(int(v["runs"]) for v in rnd), *a, low[0], *b, low[1]],
        )  # fmt: skip
        numbers[f"theory.{code}.random_candidates"] = a[0]
        numbers[f"theory.{code}.dataset_candidates"] = b[0]
        numbers[f"theory.{code}.lowest_counter"] = min(low)
        numbers[f"theory.{code}.random_idle_removed"] = sum(int(v["idle_removed"]) for v in rnd)
        numbers[f"theory.{code}.random_idle_in_l"] = sum(int(v["idle_in_l"]) for v in rnd)
    numbers["theory.samples"] = samples
    numbers["theory.violations"] = violations
    numbers["theory.idle_in_l_under_C1"] = sum(
        int(v["variants"][code]["idle_in_l"])
        for v in [*ev.random_theory, *ev.theory.values()]
        for code in ALL_CODES
        if code not in CLOSED
    )
    return sheet


def idle_sheet(ev: Evidence, numbers: Numbers) -> Sheet:
    """Idle objects removed under C = 2, per dataset."""
    sheet = Sheet(
        "s_idle",
        "Idle objects (r = 0) under the closed sphere (C = 2), p = 10, all objects of the "
        "dataset: idle objects that end in R / idle objects / objects at distance 0 from a "
        "candidate.",
        ["Dataset", *CLOSED],
        ["dataset", "variant", "idle", "idle_with_neighbours", "idle_in_l", "idle_removed",
         "at_distance_0_from_a_candidate", "idle_at_distance_0_from_a_candidate", "removed"],
        size="scriptsize",
        landscape=True,
        note="With the open sphere (C = 1) no idle object is ever in L or in R; the CSV file "
        "holds all 16 variants.",
    )  # fmt: skip
    columns = ("idle", "idle_with_neighbours", "idle_in_l", "idle_removed",
               "at_distance_0_from_a_candidate", "idle_at_distance_0_from_a_candidate",
               "removed")  # fmt: skip
    totals = dict.fromkeys(ALL_CODES, 0)
    touched: dict[str, list[str]] = {code: [] for code in ALL_CODES}
    for d in ev.ids:
        variants = ev.theory[d]["variants"]
        for code in ALL_CODES:
            v = variants[code]
            sheet.data.append([ev.short(d), code, *(int(v[name]) for name in columns)])
            totals[code] += int(v["idle_removed"])
            if v["idle_removed"]:
                touched[code].append(ev.short(d))
                numbers[f"idle.{ev.short(d)}.{code}.removed"] = int(v["idle_removed"])
        sheet.rows.append(
            [ev.short(d)]
            + [
                f"{variants[c]['idle_removed']} / {variants[c]['idle']} / "
                f"{variants[c]['at_distance_0_from_a_candidate']}"
                for c in CLOSED
            ]
        )
    for code in ALL_CODES:
        numbers[f"idle.total.{code}.removed"] = totals[code]
        numbers[f"idle.total.{code}.datasets"] = touched[code]
    return sheet


# ---------------------------------------------------------------------- Part 8


def _pooled_shares(cells: Sequence[dict[str, Any]], label: str) -> list[float]:
    kept = np.sum([c["deciles"]["kept"][label] for c in cells], axis=0)
    objects = np.sum([c["deciles"]["objects"] for c in cells], axis=0)
    return [float(a) / float(b) if b else math.nan for a, b in zip(kept, objects, strict=True)]


def _mean_by_decile(rows: Sequence[Sequence[float | None]], middle: bool = False) -> list[float]:
    """The mean (or median) over the seeds for every decile."""
    out = []
    for decile in range(DECILES):
        found = [row[decile] for row in rows]
        values = [v for v in found if v is not None]
        out.append(float(np.median(values) if middle else np.mean(values)) if values else math.nan)
    return out


def failure_sheet(ev: Evidence, numbers: Numbers) -> Sheet:
    """Per target decile: the share kept, the errors, the distances."""
    sheet = Sheet(
        "s_failure",
        "The failure mode by target decile (1 = smallest targets), p = 10, one neighbour, ten "
        "seeds: the width of the decile in units of ε; the share of its objects that D keeps; the "
        "cross-validated MAE of T and of D; the median distance from a removed object to its "
        "nearest kept object, and the median distance of an object of T to its nearest other "
        "object.",
        ["Dataset", "Quantity", *(str(i + 1) for i in range(DECILES))],
        ["dataset", "quantity", "decile", "value"],
        text_columns=2,
        size="scriptsize",
        landscape=True,
        note="First four datasets: D of 1111 is no better than random subsets of its size; last "
        "two: for comparison. Width: 1 means that the decile spans one ε. The share kept counts "
        "the objects of the training parts by the deciles of the part; the MAE counts the "
        "held-out objects by the deciles of the whole dataset. A dash: no object (equal targets "
        "share a decile).",
    )
    for d in [*ev.named(WEAK), *ev.named(CONTRAST)]:
        sheet.group()
        cells = ev.replayed["main"][d]
        target = ev.targets[d]
        lines: list[tuple[str, list[float], Any]] = [
            ("Width / ε",
             [math.nan if s is None else s / target.epsilon for s in target.spans], share),
        ]  # fmt: skip
        shares = {code: _pooled_shares(cells, f"D ({code})") for code in CODES}
        errors = {
            label: _mean_by_decile([c["deciles"]["mae"][label] for c in cells])
            for label in ("T", "D (1111)", "D (2111)")
        }
        lines += [(f"Kept, D {code}", shares[code], share) for code in CODES]
        lines += [(f"MAE, {name.replace('(', '').replace(')', '')}", values, significant)
                  for name, values in errors.items()]  # fmt: skip
        for code in CODES:
            gaps = [c["deciles"]["removed_to_kept_median"][code] for c in cells]
            lines.append(
                (f"Removed → kept, {code}", _mean_by_decile(gaps, middle=True), significant)
            )
        nearest = _mean_by_decile([c["deciles"]["nearest_median"] for c in cells], middle=True)
        lines.append(("Nearest in T", nearest, significant))
        for position, (name, values, show) in enumerate(lines):
            digits = (lambda v: significant(v, 3)) if show is significant else show
            sheet.rows.append([ev.short(d) if position == 0 else "", name, *map(digits, values)])
            sheet.data += [[ev.short(d), name, i + 1, v] for i, v in enumerate(values)]
        key = f"failure.{ev.short(d)}"
        numbers[f"{key}.width_over_epsilon"] = [None if math.isnan(v) else v for v in lines[0][1]]
        for code in CODES:
            values = shares[code]
            numbers[f"{key}.{code}.share_by_decile"] = [
                None if math.isnan(v) else v for v in values
            ]
            known = [v for v in values if not math.isnan(v)]
            numbers[f"{key}.{code}.lowest_share"] = min(known)
            numbers[f"{key}.{code}.highest_share"] = max(known)
            numbers[f"{key}.{code}.deciles_below_10_percent"] = [
                i + 1 for i, v in enumerate(values) if v < LOW_SHARE
            ]
            against = [
                a / b if b else math.nan
                for a, b in zip(errors[f"D ({code})"], errors["T"], strict=True)
            ]
            numbers[f"{key}.{code}.mae_ratio_by_decile"] = [
                None if math.isnan(v) else v for v in against
            ]
            numbers[f"{key}.{code}.highest_mae_ratio"] = float(np.nanmax(against))
            quartiles = [c["deciles"]["removed_to_kept"][code] for c in cells]
            for name in ("q1", "median", "q3", "max"):
                numbers[f"{key}.{code}.removed_to_kept_{name}"] = float(
                    np.median([q[name] for q in quartiles])
                )
        numbers[f"{key}.nearest_in_T_median"] = float(np.nanmedian(nearest))
    return sheet


def distance_ratio(cells: Sequence[dict[str, Any]], code: str) -> float | None:
    """Median distance removed → nearest kept, over the median nearest-neighbour distance in T."""
    nearest = _mean_by_decile([c["deciles"]["nearest_median"] for c in cells], middle=True)
    usual = float(np.nanmedian(nearest))
    found = [c["deciles"]["removed_to_kept"][code] for c in cells]
    gaps = [q["median"] for q in found if q is not None]
    return float(np.median(gaps)) / usual if usual > 0 and gaps else None


def thinned_sheet(ev: Evidence, numbers: Numbers) -> Sheet:
    """Every dataset: its least covered decile and the gap that the removal leaves."""
    sheet = Sheet(
        "s_thinned",
        "Every dataset, D of 1111 and of 2111 (p = 10, one neighbour, ten seeds). Lowest: the "
        "lowest share of a target decile that D keeps (which decile); Gap: the median distance "
        "from a removed object to its nearest kept object, divided by the usual distance to the "
        "nearest neighbour in T; Kept: the share kept overall; Ratio: the MAE ratio to T.",
        ["Dataset", "1111: Lowest", "Gap", "Kept", "Ratio", "2111: Lowest", "Gap", "Kept",
         "Ratio"],
        ["dataset", "variant", "lowest_share", "lowest_decile", "deciles_below_10_percent",
         "gap", "share_kept", "ratio"],
        note="The usual distance is the median over the target deciles of the median "
        "nearest-neighbour distance. A dash: most objects have a twin at distance 0.",
    )  # fmt: skip
    for position, d in enumerate(ev.ids):
        cells = [ev.short(d)]
        for code in CODES:
            shares = _pooled_shares(ev.replayed["main"][d], f"D ({code})")
            lowest = int(np.nanargmin(shares))
            below = sum(v < LOW_SHARE for v in shares)
            gap = distance_ratio(ev.replayed["main"][d], code)
            kept = ev.mean_over_seeds(f"D ({code})", "share_kept")[position]
            value = ev.mean_over_seeds(f"D ({code})")[position]
            cells += [f"{percent(shares[lowest])} ({lowest + 1})", number(gap, 1), share(kept),
                      ratio(value)]  # fmt: skip
            sheet.data.append(
                [ev.short(d), code, shares[lowest], lowest + 1, below, gap, kept, value]
            )
            key = f"thinned.{ev.short(d)}.{code}"
            numbers[f"{key}.lowest_share"] = shares[lowest]
            numbers[f"{key}.lowest_decile"] = lowest + 1
            numbers[f"{key}.deciles_below_10_percent"] = below
            numbers[f"{key}.gap"] = gap
        sheet.rows.append(cells)
    for code in CODES:
        numbers[f"thinned.datasets.{code}"] = [
            ev.short(d)
            for d in ev.ids
            if numbers[f"thinned.{ev.short(d)}.{code}.deciles_below_10_percent"]
        ]
    return sheet


def quota_value(ev: Evidence, dataset: str, label: str, k: int) -> float:
    """The MAE ratio to T of a quota sample: pooled per seed, the mean over the seeds."""
    values = []
    for cell in ev.replayed["main"][dataset]:
        size = np.array(cell["n_test"], dtype=np.float64)
        own = np.array(cell["mae"][label][str(k)], dtype=np.float64)
        whole = np.array(cell["mae"]["T"][str(k)], dtype=np.float64)
        values.append(float(np.sum(size * own) / np.sum(size * whole)))
    return float(np.mean(values))


def _kept(ev: Evidence, dataset: str, label: str) -> float:
    return float(
        np.mean(
            [
                np.mean(np.array(c["size"][label]) / np.array(c["n_train"]))
                for c in ev.replayed["main"][dataset]
            ]
        )
    )


def quota_sheets(ev: Evidence, numbers: Numbers) -> list[Sheet]:
    """The quota per dataset (k = 1 shown, all k in the CSV file) and over the datasets."""
    labels = [(code, q, quota_label(code, q)) for code in CODES for q in QUOTAS]
    detail = Sheet(
        "s_quota",
        "The decile quota q, an exploratory option outside the 16 variants (p = 10, one "
        "neighbour, ten seeds): share kept, MAE ratio to T, and the random subsets out of 100 at "
        "least as good (median over the seeds), for plain D, q = 0.10 and q = 0.20.",
        ["Dataset", "D of", "Kept: D", "0.10", "0.20", "Ratio: D", "0.10", "0.20", "Random: D",
         "0.10", "0.20"],
        ["dataset", "variant", "q", "share_kept", "share_change", "random_median", "random_min",
         "random_max", *(f"ratio_k{k}" for k in NEIGHBOURS),
         *(f"ratio_change_k{k}" for k in NEIGHBOURS)],
        text_columns=2,
        size="scriptsize",
        note="The quota returns removed objects to a target decile until D keeps the share q of "
        "it, smallest radius first. The CSV file holds k = 3, 5 and 9 and the change against "
        "plain D.",
    )  # fmt: skip
    plain_random: dict[tuple[str, str], list[int]] = {}
    for row in ev.material.random:
        if row["tie_rule"] == "average" and row["set"] == "D":
            plain_random.setdefault((row["dataset"], row["variant"]), []).append(
                int(row["as_good_mae"])
            )
    ratios: dict[tuple[str, float, int], list[float]] = {}
    kept: dict[tuple[str, float], list[float]] = {}
    for d in ev.ids:
        detail.group()
        for code in CODES:
            found: dict[float, tuple[float, list[int], list[float]]] = {}
            base = f"D ({code})"
            position = ev.ids.index(d)
            found[0.0] = (
                ev.mean_over_seeds(base, "share_kept")[position],
                plain_random.get((d, code), []),
                [ev.mean_over_seeds(base, k=k)[position] for k in NEIGHBOURS],
            )
            for q in QUOTAS:
                label = quota_label(code, q)
                found[q] = (
                    _kept(ev, d, label),
                    [int(c["quota"][label]["as_good_mae"]) for c in ev.replayed["main"][d]],
                    [quota_value(ev, d, label, k) for k in NEIGHBOURS],
                )
            for q, (size, random, values) in found.items():
                kept.setdefault((code, q), []).append(size)
                for k, value in zip(NEIGHBOURS, values, strict=True):
                    ratios.setdefault((code, q, k), []).append(value)
                detail.data.append(
                    [ev.short(d), code, q, size, size - found[0.0][0],
                     float(np.median(random)) if random else None,
                     min(random) if random else None, max(random) if random else None, *values,
                     *(v - w for v, w in zip(values, found[0.0][2], strict=True))]
                )  # fmt: skip
                key = f"quota.{ev.short(d)}.{code}.{'plain' if q == 0 else f'q{round(100 * q)}'}"
                numbers[f"{key}.share"] = size
                if random:
                    numbers[f"{key}.random_median"] = float(np.median(random))
                for k, value in zip(NEIGHBOURS, values, strict=True):
                    numbers[f"{key}.k{k}.ratio"] = value
            detail.rows.append(
                [ev.short(d) if code == CODES[0] else "", code,
                 *(share(found[q][0]) for q in found), *(ratio(found[q][2][0]) for q in found),
                 *(f"{float(np.median(found[q][1])):g}" if found[q][1] else DASH for q in found)]
            )  # fmt: skip
    across = Sheet(
        "s_quota_summary",
        f"The decile quota over the {len(ev.ids)} datasets: median share kept, median MAE ratio to "
        "T, datasets where the quota has a lower / higher / equal ratio than plain D, the "
        "Hodges–Lehmann estimate of the difference (quota − plain D) and the Holm-adjusted p of "
        "the two-sided Wilcoxon signed-rank test (4 tests per k).",
        ["k", "D of", "q", "Kept", "Ratio", "Lower / higher / equal", "HL", "Holm"],
        ["k", "variant", "q", "median_share", "median_ratio", "lower", "higher", "equal", "W",
         "hodges_lehmann", "ci_low", "ci_high", "p", "p_holm"],
        text_columns=3,
        note="* significant at α = 0.05 after Holm's correction. q = 0 is plain D. Datasets "
        "where the quota adds nothing have equal ratios; the test drops them.",
    )  # fmt: skip
    for k in NEIGHBOURS:
        across.group()
        tests = {
            (code, q): signed_rank(ratios[(code, q, k)], ratios[(code, 0.0, k)])
            for code, q, _ in labels
        }
        holm = stats.holm({f"{c} {q}": t.p_value for (c, q), t in tests.items()})
        for code in CODES:
            for q in (0.0, *QUOTAS):
                median = float(np.median(ratios[(code, q, k)]))
                size = float(np.median(kept[(code, q)]))
                key = f"quota.k{k}.{code}.{'plain' if q == 0 else f'q{round(100 * q)}'}"
                numbers[f"{key}.median_ratio"] = median
                numbers[f"{key}.median_share"] = size
                if q == 0:
                    across.add(
                        [str(k), code, "0", share(size), ratio(median), DASH, DASH, DASH],
                        [k, code, q, size, median, *([None] * 9)],
                    )
                    continue
                t, p = tests[(code, q)], holm[f"{code} {q}"]
                across.add(
                    [str(k), code, f"{q:.2f}", share(size), ratio(median),
                     f"{t.lower} / {t.higher} / {t.tied}", ratio(t.estimate),
                     p_value(p, mark=True)],
                    [k, code, q, size, median, t.lower, t.higher, t.tied, t.statistic, t.estimate,
                     t.low, t.high, t.p_value, p],
                )  # fmt: skip
                numbers[f"{key}.lower"], numbers[f"{key}.higher"] = t.lower, t.higher
                numbers[f"{key}.equal"] = t.tied
                numbers[f"{key}.hodges_lehmann"] = t.estimate
                numbers[f"{key}.ci_low"], numbers[f"{key}.ci_high"] = t.low, t.high
                numbers[f"{key}.p"], numbers[f"{key}.p_holm"] = t.p_value, p
                numbers[f"{key}.significant"] = p < ALPHA
    return [detail, across]


__all__ = [
    "CLOSED",
    "CONTRAST",
    "WEAK",
    "condition_sheet",
    "failure_sheet",
    "idle_sheet",
    "quota_sheets",
    "thinned_sheet",
    "ties_sheet",
]
