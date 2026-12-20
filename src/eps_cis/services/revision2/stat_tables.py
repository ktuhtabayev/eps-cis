"""Tables of Parts 1, 2 and 5: errors per dataset, intervals and tests (ADR-040)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from eps_cis.services.revision import stats
from eps_cis.services.revision.grid import NEIGHBOURS
from eps_cis.services.revision.summaries import BASELINES, COMPARED, EPS_CIS, name_of
from eps_cis.services.revision2.evidence import OTHERS, SAMPLES, Evidence, Tests
from eps_cis.services.revision2.intervals import bootstrap_indices, bootstrap_medians
from eps_cis.services.revision2.sheets import (
    ALPHA,
    DASH,
    Sheet,
    interval,
    number,
    p_value,
    ratio,
    share,
    significant,
    spread,
)

Numbers = dict[str, Any]
REDUCED = tuple(sample for sample in SAMPLES if sample != "T")
"""Every training sample that is compared with T."""


def ks(k: int) -> str:
    """``k = 1``."""
    return f"k = {k}"


def key_of_pair(name: str) -> str:
    """``D (1111) vs RegENN`` → ``D_1111__vs__RegENN``."""
    return name_of(name.replace(" vs ", "__vs__"))


def fallback_folds(ev: Evidence, dataset: str, sample: str) -> int:
    """Folds (of seeds × 10) in which T replaced an empty training sample."""
    return sum(sum(c["fallback"].get(sample, [])) for c in ev.replayed["main"][dataset])


def _random_counts(ev: Evidence) -> dict[tuple[str, str], list[int]]:
    found: dict[tuple[str, str], list[int]] = {}
    for row in ev.material.random:
        if row["tie_rule"] == "average":
            label = f"{row['set']} ({row['variant']})"
            found.setdefault((row["dataset"], label), []).append(int(row["as_good_mae"]))
    return found


def dataset_sheets(ev: Evidence, numbers: Numbers) -> list[Sheet]:
    """One table per k: absolute errors, the ratio, the share kept and the random subsets."""
    counts = _random_counts(ev)
    sheets = []
    for k in NEIGHBOURS:
        first = k == 1
        sheet = Sheet(
            f"s_datasets_k{k}",
            f"Results per dataset and training sample for {ks(k)} (ε-CIS at p = 10). MAE and RMSE "
            "in the unit of the target: median over the ten seeds; 95 % CI: corrected resampled t "
            "interval of the mean fold MAE; Ratio: MAE relative to T, mean over the seeds; Kept: "
            "share of the training objects, median over the seeds [min–max]"
            + ("; Random: random subsets out of 100 at least as good, median [min–max]." if first
               else "."),
            ["Dataset", "Sample", "MAE", "95 % CI", "RMSE", "Ratio", "Kept"]
            + (["Random"] if first else []),
            ["dataset", "unit", "sample", "k", "mae_median", "mae_fold_mean", "mae_ci_low",
             "mae_ci_high", "rmse_median", "ratio_mean", "share_median", "share_min", "share_max",
             "random_median", "random_min", "random_max", "fallback_folds"],
            text_columns=2,
            size="scriptsize",
            note="“At least as good” means that the pooled MAE of the random subset is at most "
            "that of the sample; the subsets have the size of the sample in every fold. "
            "† T replaced an empty training sample in some folds (see the table of the "
            "fallbacks).",
        )  # fmt: skip
        mae, rmse = ev.seeds("mae", k), ev.seeds("rmse", k)
        kept = ev.seeds("share_kept", k)
        for d in ev.ids:
            sheet.group()
            unit = ev.targets[d].unit
            name = ev.short(d) + (f" ({unit})" if unit else "")
            for position, sample in enumerate(SAMPLES):
                ci = ev.mae_interval(d, sample, k)
                m, r = float(np.median(mae[sample][d])), float(np.median(rmse[sample][d]))
                value = float(np.mean(ev.seeds("mae_ratio", k)[sample][d]))
                shares = kept[sample][d]
                low, mid, high = min(shares), float(np.median(shares)), max(shares)
                random = counts.get((d, sample), []) if first else []
                folds = fallback_folds(ev, d, sample)
                middle = float(np.median(random)) if random else None
                cells = [
                    name if position == 0 else "",
                    sample + ("†" if folds else ""),
                    significant(m),
                    f"[{significant(ci.low)}, {significant(ci.high)}]",
                    significant(r),
                    ratio(value),
                    "1" if sample == "T" else f"{share(mid)} [{spread(low, high)}]",
                ]
                if first:
                    cells.append(
                        f"{number(middle, 0 if middle == int(middle) else 1)} "
                        f"[{min(random)}–{max(random)}]"
                        if middle is not None
                        else DASH
                    )
                sheet.add(
                    cells,
                    [ev.short(d), unit, sample, k, m, ci.mean, ci.low, ci.high, r, value, mid, low,
                     high, middle, min(random) if random else None,
                     max(random) if random else None, folds],
                )  # fmt: skip
                key = f"dataset.k{k}.{ev.short(d)}.{name_of(sample)}"
                numbers[f"{key}.mae_median"] = m
                numbers[f"{key}.mae_ci_low"], numbers[f"{key}.mae_ci_high"] = ci.low, ci.high
                numbers[f"{key}.rmse_median"] = r
                numbers[f"{key}.ratio"] = value
                numbers[f"{key}.share_median"] = mid
                numbers[f"{key}.share_min"], numbers[f"{key}.share_max"] = low, high
                if random:
                    numbers[f"{key}.random_median"] = middle
                    numbers[f"{key}.random_min"] = min(random)
                    numbers[f"{key}.random_max"] = max(random)
                if folds:
                    numbers[f"{key}.fallback_folds"] = folds
        sheets.append(sheet)
    return sheets


def interval_sheets(ev: Evidence, numbers: Numbers) -> list[Sheet]:
    """One table per k: the fold ratios and paired differences, corrected and naive intervals."""
    sheets = []
    for k in NEIGHBOURS:
        sheet = Sheet(
            f"s_intervals_k{k}",
            f"MAE relative to T on the same held-out fold for {ks(k)}: mean over the 100 folds (10 "
            "seeds × 10) of the ratio and of the paired difference (sample − T, in the unit of "
            "the target), each with the corrected resampled t interval (95 % CI) and the naive t "
            "interval that takes the folds as independent.",
            ["Dataset", "Sample", "Ratio", "95 % CI", "Naive", "Difference", "95 % CI", "Naive"],
            ["dataset", "sample", "k", "folds", "test_train", "ratio_mean", "ratio_ci_low",
             "ratio_ci_high", "ratio_naive_low", "ratio_naive_high", "difference_mean",
             "difference_ci_low", "difference_ci_high", "difference_naive_low",
             "difference_naive_high"],
            text_columns=2,
            size="scriptsize",
        )  # fmt: skip
        dropped = 0
        for d in ev.ids:
            sheet.group()
            for position, sample in enumerate(REDUCED):
                a = ev.ratio_interval(d, sample, k)
                b = ev.difference_interval(d, sample, k)
                dropped += a.dropped
                test_train = float(np.mean(ev.folds(d, sample, k)[2]))
                sheet.add(
                    [ev.short(d) if position == 0 else "", sample, ratio(a.mean),
                     interval(a.low, a.high), interval(a.naive_low, a.naive_high),
                     significant(b.mean, 3), f"[{significant(b.low, 3)}, {significant(b.high, 3)}]",
                     f"[{significant(b.naive_low, 3)}, {significant(b.naive_high, 3)}]"],
                    [ev.short(d), sample, k, a.n, test_train, a.mean, a.low, a.high, a.naive_low,
                     a.naive_high, b.mean, b.low, b.high, b.naive_low, b.naive_high],
                )  # fmt: skip
                key = f"folds.k{k}.{ev.short(d)}.{name_of(sample)}"
                for name, found in (("ratio", a), ("difference", b)):
                    numbers[f"{key}.{name}.mean"] = found.mean
                    numbers[f"{key}.{name}.ci_low"] = found.low
                    numbers[f"{key}.{name}.ci_high"] = found.high
                    numbers[f"{key}.{name}.naive_low"] = found.naive_low
                    numbers[f"{key}.{name}.naive_high"] = found.naive_high
        sheet.note = (
            "The mean of the fold ratios is not the ratio of the pooled errors that the main "
            "table uses; the two differ a little. "
            + (f"In {dropped} cases the MAE of T is 0 in a fold; the ratio leaves the fold out."
               if dropped else "The MAE of T is above 0 in every fold.")
        )  # fmt: skip
        sheets.append(sheet)
    return sheets


def direction(low: float, high: float) -> str:
    """``below``, ``above`` or ``open``: where an interval of a difference lies against 0."""
    return "below" if high < 0 else "above" if low > 0 else "open"


def direction_sheet(ev: Evidence, numbers: Numbers) -> Sheet:
    """On how many datasets the interval of the difference to T lies below, above or around 0."""
    sheet = Sheet(
        "s_interval_counts",
        "Datasets (of 16) on which the 95 % interval of the paired MAE difference to T lies below "
        "0 / contains 0 / lies above 0: corrected resampled t interval, and the naive interval in "
        "parentheses.",
        ["Sample", *(ks(k) for k in NEIGHBOURS)],
        ["sample", "k", "below", "open", "above", "naive_below", "naive_open", "naive_above"],
        note="Below 0: the sample predicts better than T. An interval that contains 0 does not "
        "show that the two errors are the same.",
    )
    for sample in REDUCED:
        cells = [sample]
        for k in NEIGHBOURS:
            found = [ev.difference_interval(d, sample, k) for d in ev.ids]
            own = [direction(f.low, f.high) for f in found]
            naive = [direction(f.naive_low, f.naive_high) for f in found]
            a = [own.count(name) for name in ("below", "open", "above")]
            b = [naive.count(name) for name in ("below", "open", "above")]
            cells.append(f"{a[0]} / {a[1]} / {a[2]} ({b[0]} / {b[1]} / {b[2]})")
            sheet.data.append([sample, k, *a, *b])
            key = f"interval_counts.k{k}.{name_of(sample)}"
            for name, x, y in zip(("below", "open", "above"), a, b, strict=True):
                numbers[f"{key}.{name}"], numbers[f"{key}.naive_{name}"] = x, y
        sheet.rows.append(cells)
    return sheet


def across_sheet(ev: Evidence, numbers: Numbers) -> Sheet:
    """The median ratio over the datasets with its bootstrap interval."""
    sheet = Sheet(
        "s_across",
        "Median over the 16 datasets of the MAE ratio to T (per-dataset mean over the seeds) with "
        "the 95 % percentile bootstrap interval over the datasets (10 000 resamples).",
        ["Sample", *(ks(k) for k in NEIGHBOURS)],
        ["sample", "k", "median_ratio", "ci_low", "ci_high"],
        note="The resamples are the same for every sample and k. With 16 datasets the interval of "
        "a median is wide and takes only values between the datasets' ratios.",
    )
    indices = bootstrap_indices(len(ev.ids))
    for sample in REDUCED:
        cells = [sample]
        for k in NEIGHBOURS:
            median, low, high = bootstrap_medians(ev.mean_over_seeds(sample, k=k), indices)
            cells.append(f"{ratio(median)} {interval(low, high)}")
            sheet.data.append([sample, k, median, low, high])
            key = f"across.k{k}.{name_of(sample)}"
            numbers[f"{key}.median_ratio"] = median
            numbers[f"{key}.ci_low"], numbers[f"{key}.ci_high"] = low, high
        sheet.rows.append(cells)
    return sheet


def pair_sheet(ev: Evidence, tests: dict[int, Tests], numbers: Numbers) -> Sheet:
    """Every two-sided Wilcoxon signed-rank test, with everything a reader needs."""
    family = len(EPS_CIS) * len(OTHERS)
    sheet = Sheet(
        "s_pairs",
        "Two-sided Wilcoxon signed-rank tests of D against every baseline and T over the 16 "
        "datasets (per-dataset mean ratios). Lower / higher / tied: datasets where D has the "
        "lower (better), higher or equal ratio; W = min(W⁺, W⁻); p: unadjusted; Holm: adjusted "
        f"over the {family} tests of the same k; HL: Hodges–Lehmann estimate of the difference D − "
        "other with the 95 % interval that belongs to the test.",
        ["k", "D of", "Other", "Lower / higher / tied", "W", "p", "Holm", "HL", "95 % CI"],
        ["k", "d", "other", "lower", "higher", "tied", "W", "p", "p_holm", "family", "significant",
         "exact", "hodges_lehmann", "ci_low", "ci_high", "ci_coverage", "tied_ranks"],
        text_columns=3,
    )  # fmt: skip
    coverage = set()
    inexact: dict[str, int] = {}
    for k in NEIGHBOURS:
        for d in EPS_CIS:
            sheet.group()
            for other in OTHERS:
                name = f"{d} vs {other}"
                found, holm = tests[k].pairs[name], tests[k].holm[name]
                coverage.add(round(found.coverage, 4))
                if not found.exact:
                    inexact[f"{d} against {other}, k = {k}"] = found.tied
                sheet.add(
                    [str(k), d[3:7], other, f"{found.lower} / {found.higher} / {found.tied}",
                     f"{found.statistic:g}", p_value(found.p_value), p_value(holm, mark=True),
                     ratio(found.estimate), interval(found.low, found.high)],
                    [k, d, other, found.lower, found.higher, found.tied, found.statistic,
                     found.p_value, holm, family, holm < ALPHA, found.exact, found.estimate,
                     found.low, found.high, found.coverage, found.tied_ranks],
                )  # fmt: skip
                key = f"pair.k{k}.{key_of_pair(name)}"
                numbers[f"{key}.lower"], numbers[f"{key}.higher"] = found.lower, found.higher
                numbers[f"{key}.tied"] = found.tied
                numbers[f"{key}.W"] = found.statistic
                numbers[f"{key}.p"], numbers[f"{key}.p_holm"] = found.p_value, holm
                numbers[f"{key}.significant"] = holm < ALPHA
                numbers[f"{key}.hodges_lehmann"] = found.estimate
                numbers[f"{key}.ci_low"], numbers[f"{key}.ci_high"] = found.low, found.high
        numbers[f"pair.k{k}.family"] = family
    numbers["pair.sided"] = "two-sided"
    numbers["pair.ci_coverage"] = max(coverage)
    sheet.note = (
        "* significant at α = 0.05 after Holm's correction. The interval inverts the exact test "
        f"for n = {len(ev.ids)} (coverage {100 * max(coverage):.1f} %); zero differences would "
        "stay in the Walsh means and be dropped by the test. "
        + ("No pair has a zero difference or tied differences, so every p is exact."
           if not inexact
           else "Not exact because of ties or zeros: " + "; ".join(inexact) + ".")
    )  # fmt: skip
    numbers["pair.inexact"] = sorted(inexact)
    return sheet


def printed_ranks_chi2(ranks: dict[str, float], datasets: int) -> float:
    """χ² (no tie correction) from the mean ranks as a table prints them (2 decimals)."""
    values = np.array([float(f"{rank:.2f}") for rank in ranks.values()])
    k = values.size
    return float(12 * datasets / (k * (k + 1)) * (np.sum(values**2) - k * (k + 1) ** 2 / 4))


def friedman_sheets(ev: Evidence, tests: dict[int, Tests], numbers: Numbers) -> list[Sheet]:
    """The Friedman statistics in every form, and the unrounded mean ranks."""
    n = len(ev.ids)
    methods = len(COMPARED)
    sheet = Sheet(
        "s_friedman",
        f"Friedman test over {methods} training samples and {n} datasets: χ² with and without the "
        "tie correction (from the unrounded mean ranks), χ² from the mean ranks printed with 2 "
        "decimals, the Iman–Davenport F from the tie-corrected χ², and the Nemenyi critical "
        "difference (CD, α = 0.05).",
        ["k", "χ², ties corrected", "p", "χ², no correction", "χ², printed ranks", "F", "p of F",
         "CD", "Datasets with ties"],
        ["k", "chi2_tie_corrected", "p", "chi2_uncorrected", "p_uncorrected", "chi2_printed_ranks",
         "correction", "F", "df1", "df2", "p_F", "cd", "datasets_with_ties"],
    )  # fmt: skip
    notes = []
    for k in NEIGHBOURS:
        f = tests[k].friedman
        printed = printed_ranks_chi2(dict(f.ranks), n)
        sheet.add(
            [str(k), number(f.statistic, 2), p_value(f.p_value), number(f.uncorrected, 2),
             number(printed, 2), number(f.iman_davenport, 2), p_value(f.iman_davenport_p),
             number(f.critical_difference, 2), str(len(f.ties))],
            [k, f.statistic, f.p_value, f.uncorrected, f.uncorrected_p, printed, f.correction,
             f.iman_davenport, f.df1, f.df2, f.iman_davenport_p, f.critical_difference,
             len(f.ties)],
        )  # fmt: skip
        key = f"friedman.k{k}"
        numbers[f"{key}.chi2"], numbers[f"{key}.p"] = f.statistic, f.p_value
        numbers[f"{key}.chi2_uncorrected"] = f.uncorrected
        numbers[f"{key}.chi2_printed_ranks"] = printed
        numbers[f"{key}.tie_correction"] = f.correction
        numbers[f"{key}.F"], numbers[f"{key}.F_p"] = f.iman_davenport, f.iman_davenport_p
        numbers[f"{key}.F_df"] = [f.df1, f.df2]
        numbers[f"{key}.cd"] = f.critical_difference
        groups = {
            ev.short(ev.ids[row]): [" = ".join(group) for group in found]
            for row, found in f.ties.items()
        }
        numbers[f"{key}.ties"] = groups
        if groups:
            notes.append(
                f"k = {k}: " + "; ".join(f"{d} ({', '.join(g)})" for d, g in groups.items())
            )
    sheet.note = (
        f"F has {tests[1].friedman.df1} and {tests[1].friedman.df2} degrees of freedom. Tied "
        "ranks: " + (". ".join(notes) if notes else "none") + "."
    )
    ranks = Sheet(
        "s_ranks",
        "Mean ranks of the Friedman test over the 16 datasets, unrounded values shown with 4 "
        "decimals (rank 1 = the lowest MAE ratio).",
        ["Sample", *(ks(k) for k in NEIGHBOURS)],
        ["sample", "k", "mean_rank"],
    )
    for method in COMPARED:
        values = [tests[k].friedman.ranks[method] for k in NEIGHBOURS]
        ranks.rows.append([method, *(number(v, 4) for v in values)])
        for k, value in zip(NEIGHBOURS, values, strict=True):
            ranks.data.append([method, k, value])
            numbers[f"friedman.k{k}.rank.{name_of(method)}"] = value
    return [sheet, ranks]


def main_table(ev: Evidence, tests: dict[int, Tests], numbers: Numbers) -> Sheet:
    """The main table of the paper (its Table 2): one neighbour, p = 10."""
    result = tests[1]
    cd = result.friedman.critical_difference
    sheet = Sheet(
        "table2",
        "One-nearest-neighbour MAE ratio to the whole training part (p = 10): median over the 16 "
        "datasets with its 95% bootstrap interval, datasets below 1, median IQR over the seeds, "
        "median share kept, Friedman mean rank (11 samples; Nemenyi critical difference "
        f"{cd:.2f} at α = 0.05), and Holm-adjusted p of the two-sided Wilcoxon signed-rank tests "
        "against D of 1111 (p1) and of 2111 (p2); * significant at α = 0.05.",
        ["Sample", "Ratio [95% CI]", "< 1", "IQR", "Kept", "Rank", "p1", "p2"],
        ["sample", "median_ratio", "ci_low", "ci_high", "below_1", "median_iqr", "median_share",
         "mean_rank", "p_holm_1111", "p_holm_2111", "significant_1111", "significant_2111"],
        size="scriptsize",
        separation=1.3,
        paper=True,
    )  # fmt: skip
    indices = bootstrap_indices(len(ev.ids))
    for method in COMPARED:
        whole = method == "T"
        values = ev.mean_over_seeds(method)
        median, low, high = bootstrap_medians(values, indices)
        below = sum(v < 1 for v in values)
        seeds = ev.seeds("mae_ratio")[method]
        iqr = float(np.median([stats.seed_summary(seeds[d]).iqr for d in ev.ids]))
        kept = float(np.median(ev.mean_over_seeds(method, "share_kept")))
        rank = result.friedman.ranks[method]
        holm = [result.holm.get(f"{d} vs {method}") for d in EPS_CIS]
        sheet.add(
            [method.replace("(", "").replace(")", ""),
             "1" if whole else f"{ratio(median)} {interval(low, high)}", str(below),
             DASH if whole else ratio(iqr), share(kept), number(rank, 2),
             *(p_value(p, mark=True) for p in holm)],
            [method, median, None if whole else low, None if whole else high, below,
             None if whole else iqr, kept, rank, *holm,
             *(None if p is None else p < ALPHA for p in holm)],
        )  # fmt: skip
        key = f"table2.{name_of(method)}"
        numbers[f"{key}.median_ratio"] = median
        if not whole:
            numbers[f"{key}.ci_low"], numbers[f"{key}.ci_high"] = low, high
            numbers[f"{key}.median_iqr"] = iqr
        numbers[f"{key}.below_1"] = below
        numbers[f"{key}.median_share"] = kept
        numbers[f"{key}.mean_rank"] = rank
        for name, p in zip(("p1", "p2"), holm, strict=True):
            if p is not None:
                numbers[f"{key}.{name}"] = p
    numbers["table2.cd"] = cd
    return sheet


def round1_differences(ev: Evidence, tests: dict[int, Tests]) -> list[tuple[str, float, float]]:
    """Numbers of round 1 that this round computes again with another value: (name, old, new)."""
    found = []
    for k in NEIGHBOURS:
        new: dict[str, float] = {
            f"friedman.k{k}.statistic": tests[k].friedman.statistic,
            f"friedman.k{k}.critical_difference": tests[k].friedman.critical_difference,
        }
        for method in COMPARED:
            key = f"summary.k{k}.{name_of(method)}"
            new[f"{key}.median_ratio"] = float(np.median(ev.mean_over_seeds(method, k=k)))
            new[f"{key}.mean_rank"] = tests[k].friedman.ranks[method]
        for name, value in tests[k].holm.items():
            new[f"wilcoxon.k{k}.{key_of_pair(name)}.p_holm"] = value
            new[f"wilcoxon.k{k}.{key_of_pair(name)}.p_raw"] = tests[k].pairs[name].p_value
        for name, value in new.items():
            old = ev.round1.get(name)
            if old is not None and not math.isclose(old, value, rel_tol=1e-9, abs_tol=1e-12):
                found.append((name, float(old), value))
    return found


__all__ = [
    "BASELINES",
    "REDUCED",
    "Numbers",
    "across_sheet",
    "dataset_sheets",
    "direction_sheet",
    "fallback_folds",
    "friedman_sheets",
    "interval_sheets",
    "key_of_pair",
    "ks",
    "main_table",
    "pair_sheet",
    "printed_ranks_chi2",
    "round1_differences",
]
