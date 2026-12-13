"""The tables R1–R10 (and the supplementary S-tables) and the named numbers (ADR-035).

Conventions of every summary:

* the MAE ratio of a method on a dataset and seed is its pooled cross-validated MAE over that of
  T (the whole training part) with the same k and tie rule; the **per-dataset ratio** is its mean
  over the seeds; the summaries over datasets take the median of the per-dataset ratios;
* the share kept is the mean over the folds of |subset|/|T|, averaged over the seeds;
* ε-CIS is variant 1111 (A1) or 2111 (A2) at p = 10 unless a table says otherwise; the main
  results use k = 1 and the tie rule ``average``;
* "lowest" counts the datasets where a method's per-dataset ratio is the minimum among the
  compared methods (D of 1111 and 2111, the eight baselines, T); ties count for every method
  tied.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from eps_cis.core.baselines import SUBMITTED
from eps_cis.services.revision import stats
from eps_cis.services.revision.grid import BASELINE_LABELS, BASELINE_TIES, NEIGHBOURS, PS
from eps_cis.services.revision.material import SEEN_AT_SEED_0, Material

BASELINES = tuple(BASELINE_LABELS.values())
"""The baselines' names, in the order of the tables."""
SUBMITTED_BASELINES = tuple(BASELINE_LABELS[name] for name in SUBMITTED)
"""The seven baselines of the submitted article: the legacy check compares only these."""
COMPARED = ("D (1111)", "D (2111)", *BASELINES, "T")
"""The methods of the statistical comparison."""
SUMMARY_METHODS = ("D (1111)", "D (2111)", "R (1111)", "R (2111)", *BASELINES, "T")
"""The rows of the summary tables R2 and R3."""
EPS_CIS = ("D (1111)", "D (2111)")
"""The ε-CIS training samples tested against the others."""
MAIN_P = 10
"""The divisor of the main comparison."""


# ---------------------------------------------------------------------- formats


def fmt(kind: str, value: Any) -> str:
    """A value as the article shows it: ratios 3 decimals, shares 2 decimals, …."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "—"
    if kind == "text":
        return str(value)
    if kind == "int":
        return str(int(value))
    if kind == "ratio":
        return f"{value:.3f}"
    if kind == "share":
        return f"{value:.2f}"
    if kind == "rank":
        return f"{value:.2f}"
    if kind == "p":
        return "< 0.001" if value < 0.001 else f"{value:.3f}"
    if kind == "q":
        return f"{value:.4f}"
    if kind == "sec":
        return f"{value:.3g}" if value >= 0.001 else f"{value:.1e}"
    if kind == "mb":
        return f"{value:.1f}"
    if kind == "num":
        return f"{value:.4g}"
    if kind == "share3":
        return f"{value:.3f}"
    if kind == "pct":
        return f"{value:.1f}"
    if kind == "slope":
        return f"{value:.2f}"
    raise ValueError(kind)


@dataclass
class RTable:
    """A table of the revision: exact values for CSV, formatted cells for Markdown and LaTeX."""

    key: str
    """File stem (``r2``)."""
    caption: str
    """The caption, written to go above the table."""
    columns: list[str]
    kinds: list[str]
    """The format of every column (:func:`fmt`)."""
    rows: list[list[Any]] = field(default_factory=list)
    note: str = ""
    width: str = "text"
    """``column`` (7.5 cm) or ``text`` (15.5 cm)."""

    def shown(self) -> list[list[str]]:
        """The formatted cells."""
        return [
            [fmt(kind, value) for kind, value in zip(self.kinds, row, strict=True)]
            for row in self.rows
        ]


Numbers = dict[str, Any]
"""Named numbers for ``numbers.json``."""


def _clean(value: Any) -> Any:
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return None if math.isnan(number) else number
    if isinstance(value, (np.integer,)):
        return int(value)
    return value


def name_of(label: str) -> str:
    """``D (1111)`` → ``D_1111`` (a key of numbers.json)."""
    return label.replace(" (", "_").replace(")", "").replace(" ", "_")


# ---------------------------------------------------------------------- selections


def _label(row: Mapping[str, Any]) -> str:
    if row["method"] in ("R", "D"):
        return f"{row['method']} ({row['variant']})"
    return str(row["method"])


def per_dataset(
    material: Material,
    *,
    stage: str = "main",
    k: int = 1,
    rule: str = "average",
    p: int = MAIN_P,
    value: str = "mae_ratio",
) -> dict[str, dict[str, list[float]]]:
    """Method label → dataset → the values over the seeds (ε-CIS at divisor ``p``)."""
    found: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for row in material.rows:
        if row["stage"] != stage or row["k"] != k or row["tie_rule"] != rule:
            continue
        if row["method"] in ("R", "D") and row["p"] != p:
            continue
        found[_label(row)][row["dataset"]].append(float(row[value]))
    return found


def means(values: Mapping[str, Sequence[float]], datasets: Sequence[str]) -> list[float]:
    """The mean over the seeds for every dataset, in ``datasets`` order (NaN when missing)."""
    return [float(np.mean(values[d])) if values.get(d) else float("nan") for d in datasets]


def _median(values: Iterable[float]) -> float:
    data = [v for v in values if not math.isnan(v)]
    return float(np.median(data)) if data else float("nan")


# ---------------------------------------------------------------------- R1


def r1_datasets(material: Material, numbers: Numbers) -> RTable:
    """R1: the datasets and ε-CIS on all their objects."""
    parts = {(r["dataset"], r["variant"]): r for r in material.whole.get("decomposition", [])}
    table = RTable(
        "r1",
        "Table R1. The datasets: m objects, |I| quantitative and |J| nominal features (both "
        "without the target; J includes the class label), the target, the source, and |R|, |A| "
        "and |I₀| of ε-CIS (variants 1111 and 2111, p = 10) computed on the whole dataset, not "
        "on the training folds.",
        ["Dataset", "m", "|I|", "|J|", "Target", "Unit", "Source",
         "|R| 1111", "|A| 1111", "|I₀| 1111", "|R| 2111", "|A| 2111", "|I₀| 2111"],
        ["text", "int", "int", "int", "text", "text", "text",
         "int", "int", "int", "int", "int", "int"],
    )  # fmt: skip
    for info in material.datasets:
        a, b = parts.get((info.id, "1111"), {}), parts.get((info.id, "2111"), {})
        table.rows.append(
            [info.short, info.m, info.quantitative, info.nominal, info.target, info.unit or "—",
             info.source, a.get("R"), a.get("A"), a.get("I0"), b.get("R"), b.get("A"),
             b.get("I0")]
        )  # fmt: skip
        key = f"datasets.{info.short}"
        numbers[f"{key}.m"] = info.m
        numbers[f"{key}.I"] = info.quantitative
        numbers[f"{key}.J"] = info.nominal
        numbers[f"{key}.target"] = info.target
        for code, part in (("1111", a), ("2111", b)):
            for name in ("R", "A", "B", "C", "I0", "D"):
                numbers[f"{key}.whole.{code}.{name}"] = part.get(name)
    shares = [
        parts[(info.id, code)]["R"] / info.m
        for info in material.datasets
        for code in ("1111",)
        if parts.get((info.id, code), {}).get("R") is not None
    ]
    numbers["datasets.whole.1111.median_removed_share"] = _median(shares)
    return table


# ---------------------------------------------------------------------- R2 / R3 and statistics


@dataclass
class Comparison:
    """The statistics of one k."""

    k: int
    ratios: dict[str, list[float]]
    """Method → per-dataset mean ratio (dataset order)."""
    shares: dict[str, list[float]]
    friedman: stats.Friedman | None
    p_raw: dict[str, float]
    """``D (1111) vs RegENN`` → raw two-sided Wilcoxon p."""
    p_holm: dict[str, float]


def comparison(material: Material, k: int) -> Comparison:
    """Per-dataset mean ratios, the Friedman test, the Wilcoxon tests with Holm, for one k."""
    datasets = material.ids
    ratio_values = per_dataset(material, k=k)
    share_values = per_dataset(material, k=k, value="share_kept")
    ratios = {m: means(ratio_values.get(m, {}), datasets) for m in SUMMARY_METHODS}
    shares = {m: means(share_values.get(m, {}), datasets) for m in SUMMARY_METHODS}
    complete = all(not any(math.isnan(v) for v in ratios[m]) for m in COMPARED)
    friedman = stats.friedman({m: ratios[m] for m in COMPARED}) if complete else None
    p_raw: dict[str, float] = {}
    if complete:
        for d in EPS_CIS:
            for other in COMPARED:
                if other in EPS_CIS:
                    continue
                p_raw[f"{d} vs {other}"] = stats.wilcoxon(ratios[d], ratios[other])[1]
    return Comparison(k, ratios, shares, friedman, p_raw, stats.holm(p_raw) if p_raw else {})


def summary_rows(material: Material, result: Comparison, numbers: Numbers) -> list[list[Any]]:
    """The rows of R2 (or of one k of R3)."""
    rows = []
    compared = np.array([result.ratios[m] for m in COMPARED])
    lowest = np.isclose(compared, np.nanmin(compared, axis=0)[None, :], rtol=0, atol=1e-12)
    for method in SUMMARY_METHODS:
        values = result.ratios[method]
        median = _median(values)
        below = sum(v < 1 for v in values if not math.isnan(v))
        is_compared = method in COMPARED
        wins = int(lowest[COMPARED.index(method)].sum()) if is_compared else None
        share = _median(result.shares[method])
        rank = result.friedman.ranks.get(method) if result.friedman and is_compared else None
        p1 = result.p_holm.get(f"D (1111) vs {method}")
        p2 = result.p_holm.get(f"D (2111) vs {method}")
        rows.append([method, median, below, wins, share, rank, p1, p2])
        key = f"summary.k{result.k}.{name_of(method)}"
        numbers[f"{key}.median_ratio"] = median
        numbers[f"{key}.below_1"] = below
        numbers[f"{key}.lowest"] = wins
        numbers[f"{key}.median_share_kept"] = share
        numbers[f"{key}.mean_rank"] = rank
        numbers[f"{key}.p_holm_vs_D_1111"] = p1
        numbers[f"{key}.p_holm_vs_D_2111"] = p2
    if result.friedman is not None:
        key = f"friedman.k{result.k}"
        numbers[f"{key}.statistic"] = result.friedman.statistic
        numbers[f"{key}.p_value"] = result.friedman.p_value
        numbers[f"{key}.critical_difference"] = result.friedman.critical_difference
        numbers[f"{key}.datasets"] = result.friedman.datasets
    for name, value in result.p_raw.items():
        numbers[f"wilcoxon.k{result.k}.{name_of(name.replace(' vs ', '__vs__'))}.p_raw"] = value
        numbers[f"wilcoxon.k{result.k}.{name_of(name.replace(' vs ', '__vs__'))}.p_holm"] = (
            result.p_holm[name]
        )
    return rows


SUMMARY_COLUMNS = [
    "Method", "Median ratio", "Ratio < 1", "Lowest", "Median share kept", "Mean rank",
    "p vs D (1111)", "p vs D (2111)",
]  # fmt: skip
SUMMARY_KINDS = ["text", "ratio", "int", "int", "share", "rank", "p", "p"]


def _friedman_note(result: Comparison) -> str:
    f = result.friedman
    if f is None:
        return "The statistics need every dataset and method; some are missing."
    return (
        f"Friedman χ² = {f.statistic:.2f}, p = {fmt('p', f.p_value)} over {f.datasets} "
        f"datasets and {len(COMPARED)} methods; Nemenyi CD (α = 0.05) = "
        f"{f.critical_difference:.2f} ranks."
    )


def r2_summary(material: Material, numbers: Numbers) -> tuple[RTable, Comparison]:
    """R2: the main summary at k = 1."""
    result = comparison(material, 1)
    table = RTable(
        "r2",
        "Table R2. Cross-validated MAE ratio to the whole training part T over {datasets} datasets "
        "(1-NN, ties averaged; {seeds} × 10-fold cross-validation, {seed_range}). Ratio: "
        "per-dataset "
        "mean over the seeds; median over the datasets. Lowest: datasets where the method has "
        f"the lowest ratio of the {len(COMPARED)} compared methods. Mean rank: Friedman average "
        "rank (1 = best). p: two-sided Wilcoxon signed-rank test against D, Holm-adjusted over "
        f"the {len(EPS_CIS) * (len(COMPARED) - len(EPS_CIS))} comparisons.",
        SUMMARY_COLUMNS,
        SUMMARY_KINDS,
        summary_rows(material, result, numbers),
        note=_friedman_note(result)
        + " R is not part of the comparison (no rank, no lowest count). ε-CIS at p = 10.",
    )
    return table, result


def r3_summary(material: Material, numbers: Numbers) -> tuple[RTable, list[Comparison]]:
    """R3: the same summary for k = 3, 5, 9."""
    table = RTable(
        "r3",
        "Table R3. The summary of Table R2 for k-NN regression with k = 3, 5 and 9 (ties at the "
        "k-th distance averaged).",
        ["k", *SUMMARY_COLUMNS],
        ["int", *SUMMARY_KINDS],
    )
    found = []
    notes = []
    for k in NEIGHBOURS[1:]:
        result = comparison(material, k)
        found.append(result)
        table.rows.extend([k, *row] for row in summary_rows(material, result, numbers))
        notes.append(f"k = {k}: " + _friedman_note(result))
    table.note = " ".join(notes)
    return table, found


def seed_statistics(material: Material, numbers: Numbers) -> RTable:
    """S1: per dataset and method, the spread of the MAE ratio over the seeds (k = 1)."""
    values = per_dataset(material, k=1)
    table = RTable(
        "s1_seed_spread",
        "Table S1. The MAE ratio to T over the {seeds} seeds per dataset and method (k = 1): mean, "
        "median, IQR and 95 % t-interval of the mean. The repetitions of the cross-validation "
        "share their data and are not independent; the interval shows their spread.",
        ["Dataset", "Method", "Seeds", "Mean", "Median", "Q1", "Q3", "IQR", "t low", "t high"],
        ["text", "text", "int", "ratio", "ratio", "ratio", "ratio", "ratio", "ratio", "ratio"],
    )
    for info in material.datasets:
        for method in SUMMARY_METHODS:
            if method == "T":
                continue
            s = stats.seed_summary(values.get(method, {}).get(info.id, []))
            table.rows.append(
                [info.short, method, s.n, s.mean, s.median, s.q1, s.q3, s.iqr, s.t_low, s.t_high]
            )
            key = f"seeds.{info.short}.{name_of(method)}"
            numbers[f"{key}.mean"] = s.mean
            numbers[f"{key}.median"] = s.median
            numbers[f"{key}.iqr"] = s.iqr
            numbers[f"{key}.t_low"] = s.t_low
            numbers[f"{key}.t_high"] = s.t_high
    return table


# ---------------------------------------------------------------------- R4 and the random subsets


def _spread(values: Sequence[float]) -> tuple[float, float, float]:
    data = np.asarray([v for v in values if not math.isnan(v)], dtype=np.float64)
    if data.size == 0:
        return float("nan"), float("nan"), float("nan")
    q1, median, q3 = np.quantile(data, [0.25, 0.5, 0.75])
    return float(median), float(q1), float(q3)


def _cell(values: Sequence[float], kind: str) -> str:
    median, q1, q3 = _spread(values)
    if math.isnan(median):
        return "—"
    return f"{fmt(kind, median)} [{fmt(kind, q1)}–{fmt(kind, q3)}]"


def random_counts(material: Material, code: str, rule: str = "average") -> dict[str, list[int]]:
    """Dataset → the number of random subsets as good as D (MAE), per seed."""
    found: dict[str, list[int]] = defaultdict(list)
    for row in material.random:
        if (
            row["stage"] == "main"
            and row["set"] == "D"
            and row["variant"] == code
            and row["tie_rule"] == rule
        ):
            found[row["dataset"]].append(int(row["as_good_mae"]))
    return found


def r4_per_dataset(material: Material, numbers: Numbers) -> tuple[RTable, RTable]:
    """R4: per dataset, absolute MAE and RMSE; R4b: shares kept and random-subset counts."""
    mae = per_dataset(material, value="mae")
    rmse = per_dataset(material, value="rmse")
    share = per_dataset(material, value="share_kept")
    counts = {code: random_counts(material, code) for code in ("1111", "2111")}
    errors = RTable(
        "r4",
        "Table R4. Absolute cross-validated MAE and RMSE per dataset (1-NN, ties averaged): T, "
        "D of ε-CIS (1111, 2111; p = 10) and the best baseline (lowest median MAE); median over "
        "the {seeds} seeds [IQR].",
        ["Dataset", "MAE T", "MAE D (1111)", "MAE D (2111)", "Best baseline", "MAE best",
         "RMSE T", "RMSE D (1111)", "RMSE D (2111)", "RMSE best"],
        ["text"] * 10,
    )  # fmt: skip
    kept = RTable(
        "r4b",
        "Table R4 (continued). Share of T kept and random subsets of the size of D that are at "
        "least as good as D (MAE, out of 100 per seed); median over the {seeds} seeds [IQR].",
        ["Dataset", "Share D (1111)", "Share D (2111)", "Share best", "Random ≥ D (1111)",
         "Random ≥ D (2111)"],
        ["text"] * 6,
    )  # fmt: skip
    for info in material.datasets:
        d = info.id
        best = min(BASELINES, key=lambda b: _spread(mae.get(b, {}).get(d, [float("inf")]))[0])
        errors.rows.append(
            [info.short]
            + [_cell(mae.get(m, {}).get(d, []), "num") for m in ("T", "D (1111)", "D (2111)")]
            + [best, _cell(mae.get(best, {}).get(d, []), "num")]
            + [_cell(rmse.get(m, {}).get(d, []), "num") for m in ("T", "D (1111)", "D (2111)")]
            + [_cell(rmse.get(best, {}).get(d, []), "num")]
        )
        kept.rows.append(
            [info.short]
            + [_cell(share.get(m, {}).get(d, []), "share") for m in ("D (1111)", "D (2111)")]
            + [_cell(share.get(best, {}).get(d, []), "share")]
            + [_cell([float(c) for c in counts[code].get(d, [])], "int") for code in counts]
        )
        key = f"per_dataset.{info.short}"
        numbers[f"{key}.best_baseline"] = best
        for method in ("T", "D (1111)", "D (2111)", best):
            label = "best" if method == best else name_of(method)
            for measure, source in (("mae", mae), ("rmse", rmse), ("share_kept", share)):
                median, q1, q3 = _spread(source.get(method, {}).get(d, []))
                numbers[f"{key}.{label}.{measure}.median"] = median
                numbers[f"{key}.{label}.{measure}.q1"] = q1
                numbers[f"{key}.{label}.{measure}.q3"] = q3
    return errors, kept


def random_table(material: Material, numbers: Numbers) -> RTable:
    """S2: random subsets as good as D per dataset over the seeds, and the two groups."""
    table = RTable(
        "s2_random",
        "Table S2. Random subsets of the size of D at least as good as D (MAE, out of 100) per "
        "dataset: median, minimum and maximum over the {seeds} seeds; seeds with ≥ 93 and with "
        "≤ 10; "
        "seed 0 with the tie rule of the submitted article (index).",
        ["Dataset", "Variant", "Median", "Min", "Max", "Seeds ≥ 93", "Seeds ≤ 10",
         "Seed 0 (index)"],
        ["text", "text", "num", "int", "int", "int", "int", "int"],
    )  # fmt: skip
    groups: dict[str, dict[str, list[str]]] = {}
    for code in ("1111", "2111"):
        counts = random_counts(material, code)
        legacy = random_counts(material, code, "index")
        high, low = [], []
        for info in material.datasets:
            values = counts.get(info.id, [])
            if not values:
                continue
            median = float(np.median(values))
            seed0 = legacy.get(info.id, [None])[0] if legacy.get(info.id) else None
            table.rows.append(
                [info.short, code, median, min(values), max(values),
                 sum(v >= 93 for v in values), sum(v <= 10 for v in values), seed0]
            )  # fmt: skip
            key = f"random.{info.short}.D_{code}"
            numbers[f"{key}.median"] = median
            numbers[f"{key}.min"] = min(values)
            numbers[f"{key}.max"] = max(values)
            numbers[f"{key}.seeds_ge_93"] = sum(v >= 93 for v in values)
            numbers[f"{key}.seeds_le_10"] = sum(v <= 10 for v in values)
            if median >= 93:
                high.append(info.short)
            if median <= 10:
                low.append(info.short)
        groups[code] = {"ge93": high, "le10": low}
        numbers[f"random.groups.D_{code}.median_ge_93"] = high
        numbers[f"random.groups.D_{code}.median_le_10"] = low
    numbers["random.groups.submitted_seed0.ge_93"] = [material.short(d) for d in SEEN_AT_SEED_0[0]]
    numbers["random.groups.submitted_seed0.le_10"] = [material.short(d) for d in SEEN_AT_SEED_0[1]]
    return table


# ---------------------------------------------------------------------- R5 timing


TIMED = ("ε-CIS Step 1", "ε-CIS Steps 2–7", *BASELINES)


def _timing_values(material: Material) -> dict[tuple[str, str, str, Any], list[dict[str, Any]]]:
    found: dict[tuple[str, str, str, Any], list[dict[str, Any]]] = defaultdict(list)
    for row in material.timing:
        found[(row["dataset"], row["part"], row["method"], row["k"])].append(row)
    return found


def _median_of(rows: Sequence[Mapping[str, Any]], key: str) -> float:
    values = [float(r[key]) for r in rows if r.get(key) is not None]
    return float(np.median(values)) if values else float("nan")


def r5_timing(material: Material, numbers: Numbers) -> list[RTable]:
    """R5: run time per fold (selection, prediction), peak memory, the scalability slopes."""
    timing = _timing_values(material)
    highlight = {"credit-data-4037", "contraceptive-method-1425", "hall-of-fame-1320"}
    selection = RTable(
        "r5",
        "Table R5. Run time per cross-validation fold (seconds, wall clock, median over the 10 "
        "folds of seed 0, each the median of 3 repetitions; one thread): Step 0 (scaling and "
        "distances of T and of the held-out fold), ε-CIS (Step 1 + Steps 2–7, 1111, p = 10) and "
        "every baseline. * the three largest datasets.",
        ["Dataset", "m", "Step 0", "ε-CIS", "ε-CIS Step 1", "ε-CIS Steps 2–7", *BASELINES],
        ["text", "int", *(["sec"] * (4 + len(BASELINES)))],
    )
    prediction = RTable(
        "r5b",
        "Table R5 (continued). Prediction time of the held-out fold (seconds, median over the "
        "folds) with D and with T for k = 1 and k = 9, and peak memory (MB, tracemalloc) of "
        "Step 0, of ε-CIS and of the most demanding baseline.",
        ["Dataset", "D k = 1", "T k = 1", "D k = 9", "T k = 9", "Peak MB Step 0",
         "Peak MB ε-CIS", "Peak MB baselines (max)"],
        ["text", "sec", "sec", "sec", "sec", "mb", "mb", "mb"],
    )  # fmt: skip
    for info in material.datasets:
        d = info.id
        step0 = timing.get((d, "step0", "Step 0", ""), [])
        if not step0:
            continue
        name = info.short + (" *" if d in highlight else "")
        part = {m: timing.get((d, "selection", m, ""), []) for m in TIMED}
        folds = sorted({r["fold"] for r in step0})
        eps_total = [
            sum(
                float(r["wall_s"])
                for m in ("ε-CIS Step 1", "ε-CIS Steps 2–7")
                for r in part[m]
                if r["fold"] == fold
            )
            for fold in folds
        ]
        eps = float(np.median(eps_total))
        selection.rows.append(
            [name, info.m, _median_of(step0, "wall_s"), eps]
            + [_median_of(part[m], "wall_s") for m in TIMED]
        )
        predicted = {
            (m, k): _median_of(timing.get((d, "prediction", m, k), []), "wall_s")
            for m in ("D", "T")
            for k in (1, 9)
        }
        peak_eps = max(_median_of(part[m], "peak_mb") for m in ("ε-CIS Step 1", "ε-CIS Steps 2–7"))
        peak_base = max(_median_of(part[m], "peak_mb") for m in BASELINES)
        prediction.rows.append(
            [name, predicted[("D", 1)], predicted[("T", 1)], predicted[("D", 9)],
             predicted[("T", 9)], _median_of(step0, "peak_mb"), peak_eps, peak_base]
        )  # fmt: skip
        key = f"timing.{info.short}"
        numbers[f"{key}.step0_s"] = _median_of(step0, "wall_s")
        numbers[f"{key}.eps_cis_s"] = eps
        numbers[f"{key}.eps_cis_cpu_s"] = float(
            np.median(
                [
                    sum(
                        float(r["cpu_s"])
                        for m in ("ε-CIS Step 1", "ε-CIS Steps 2–7")
                        for r in part[m]
                        if r["fold"] == fold
                    )
                    for fold in folds
                ]
            )
        )
        for m in BASELINES:
            numbers[f"{key}.{m}_s"] = _median_of(part[m], "wall_s")
            numbers[f"{key}.{m}_cpu_s"] = _median_of(part[m], "cpu_s")
        numbers[f"{key}.peak_mb.eps_cis"] = peak_eps
        numbers[f"{key}.peak_mb.baselines_max"] = peak_base
        numbers[f"{key}.peak_mb.step0"] = _median_of(step0, "peak_mb")
    scaling = RTable(
        "r5c",
        "Table R5 (continued). Scalability on Credit-Data subsamples (5 per size): median fit "
        "time (Step 0 and the selection, seconds) per m, the slope of log time against log m, "
        "and the peak memory (MB) at m = 4037.",
        ["Method", "m = 500", "m = 1000", "m = 2000", "m = 4037", "Slope", "Peak MB (4037)"],
        ["text", "sec", "sec", "sec", "sec", "slope", "mb"],
        width="column",
    )
    by_method: dict[str, dict[int, list[Mapping[str, Any]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for row in material.scaling:
        by_method[row["method"]][int(row["m"])].append(row)
    for method in ("Step 0", "ε-CIS", *BASELINES):
        sizes = by_method.get(method)
        if not sizes:
            continue
        ms = sorted(sizes)
        medians = [_median_of(sizes[m], "wall_s") for m in ms]
        slope = stats_slope(ms, medians)
        scaling.rows.append(
            [method, *medians, slope, _median_of(sizes[ms[-1]], "peak_mb")]
            if len(ms) == 4
            else [method, *(medians + [float("nan")] * (4 - len(ms))), slope, float("nan")]
        )
        numbers[f"scalability.{method}.slope"] = slope
        for size, value in zip(ms, medians, strict=True):
            numbers[f"scalability.{method}.m{size}_s"] = value
    return [selection, prediction, scaling]


def stats_slope(sizes: Sequence[int], seconds: Sequence[float]) -> float:
    """The least-squares slope of log time against log m (NaN with fewer than 2 points)."""
    pairs = [(m, s) for m, s in zip(sizes, seconds, strict=True) if s > 0 and not math.isnan(s)]
    if len(pairs) < 2:
        return float("nan")
    x = np.log([m for m, _ in pairs])
    y = np.log([s for _, s in pairs])
    return float(np.polyfit(x, y, 1)[0])


# ---------------------------------------------------------------------- R6 trade-off


def tradeoff(material: Material, numbers: Numbers) -> tuple[RTable, dict[str, Any]]:
    """R6: median share kept and median ratio of D over p per variant, and the baselines."""
    datasets = material.ids
    table = RTable(
        "r6",
        "Table R6. The accuracy–size trade-off: median over the {datasets} datasets of the share "
        "of T "
        "kept and of the MAE ratio to T, for D of every ε-CIS variant and divisor p and for the "
        "baselines, with k = 1, 3, 5 and 9.",
        ["Method", "Variant", "p", "Median share kept", "Ratio k = 1", "Ratio k = 3",
         "Ratio k = 5", "Ratio k = 9"],
        ["text", "text", "int", "share", "ratio", "ratio", "ratio", "ratio"],
    )  # fmt: skip
    curves: dict[str, list[tuple[int, float, dict[int, float]]]] = {}
    for code in ("1111", "2111", "1211", "2211"):
        curve = []
        for p in PS:
            share = _median(means(per_dataset(material, p=p, value="share_kept").get(
                f"D ({code})", {}), datasets))  # fmt: skip
            ratio = {
                k: _median(means(per_dataset(material, k=k, p=p).get(f"D ({code})", {}), datasets))
                for k in NEIGHBOURS
            }
            curve.append((p, share, ratio))
            table.rows.append(["D", code, p, share, *(ratio[k] for k in NEIGHBOURS)])
            key = f"tradeoff.D_{code}.p{p}"
            numbers[f"{key}.median_share_kept"] = share
            for k in NEIGHBOURS:
                numbers[f"{key}.k{k}.median_ratio"] = ratio[k]
        curves[code] = curve
    points: dict[str, tuple[float, dict[int, float]]] = {}
    for method in BASELINES:
        share = _median(means(per_dataset(material, value="share_kept").get(method, {}), datasets))
        ratio = {
            k: _median(means(per_dataset(material, k=k).get(method, {}), datasets))
            for k in NEIGHBOURS
        }
        points[method] = (share, ratio)
        table.rows.append([method, "", None, share, *(ratio[k] for k in NEIGHBOURS)])
        numbers[f"tradeoff.{method}.median_share_kept"] = share
        for k in NEIGHBOURS:
            numbers[f"tradeoff.{method}.k{k}.median_ratio"] = ratio[k]
    verdict = reach(curves, points, numbers)
    table.note = "D at p = 5 keeps the most objects, at p = 40 the fewest. " + verdict["text"]
    return table, {"curves": curves, "points": points, **verdict}


def reach(
    curves: Mapping[str, Sequence[tuple[int, float, Mapping[int, float]]]],
    points: Mapping[str, tuple[float, Mapping[int, float]]],
    numbers: Numbers,
) -> dict[str, Any]:
    """Does some variant or p reach DiscENN or DROP-RE at an equal share kept?

    For every baseline B of {DiscENN, DROP2-RE, DROP3-RE} and every k: the ratio of each
    variant's curve interpolated (linearly in the share) at B's share, when B's share lies within
    the curve; and whether some (variant, p) keeps no more than B with a ratio no higher.
    """
    lines = []
    found: dict[str, Any] = {}
    for baseline in ("DiscENN", "DROP2-RE", "DROP3-RE"):
        share_b, ratio_b = points[baseline]
        for k in NEIGHBOURS:
            dominating = [
                (code, p)
                for code, curve in curves.items()
                for p, share, ratio in curve
                if share <= share_b and ratio[k] <= ratio_b[k]
            ]
            at_share = {}
            for code, curve in curves.items():
                ordered = sorted((share, ratio[k]) for _, share, ratio in curve)
                xs = [s for s, _ in ordered]
                if xs and xs[0] <= share_b <= xs[-1]:
                    at_share[code] = float(np.interp(share_b, xs, [r for _, r in ordered]))
            best = min(at_share.values()) if at_share else float("nan")
            key = f"reach.{baseline}.k{k}"
            numbers[f"{key}.baseline_share"] = share_b
            numbers[f"{key}.baseline_ratio"] = ratio_b[k]
            numbers[f"{key}.best_eps_cis_ratio_at_share"] = best
            numbers[f"{key}.dominating"] = [f"{code} p={p}" for code, p in dominating]
            found[key] = {"dominating": dominating, "at_share": at_share}
            if k == 1:
                lines.append(
                    f"{baseline} (share {share_b:.2f}, ratio {ratio_b[k]:.3f}): at the same "
                    f"share the best ε-CIS curve gives {fmt('ratio', best)}; "
                    + (
                        "no variant and p keeps no more objects with a ratio as low"
                        if not dominating
                        else "reached by " + ", ".join(f"{c} p = {p}" for c, p in dominating)
                    )
                    + "."
                )
    found["text"] = " ".join(lines)
    return found


# ---------------------------------------------------------------------- R7 small spread


def r7_small_spread(material: Material, numbers: Numbers) -> RTable:
    """R7: q = max y/min y and |A|, |C|, |R| at p = 2 (1111), and π under T1 and T2."""
    table = RTable(
        "r7",
        "Table R7. Small target spread: q = max y / min y, and |A|, |C| and |R| of ε-CIS "
        "(variant 1111, p = 2) on the whole dataset. With p = 2 every pair of objects is ε-close "
        "exactly when q < 3.",
        ["Dataset", "m", "q", "q < 3", "|A|", "|C|", "|R|"],
        ["text", "int", "q", "text", "int", "int", "int"],
        width="column",
    )
    rows = {r["dataset"]: r for r in material.whole.get("small_spread", [])}
    for info in material.datasets:
        r = rows.get(info.id)
        if r is None:
            continue
        table.rows.append(
            [info.short, r["m"], r["q"], "yes" if r["q_below_3"] else "no", r["A"], r["C"], r["R"]]
        )
        key = f"small_spread.{info.short}"
        for name in ("q", "A", "C", "R"):
            numbers[f"{key}.{name}"] = r[name]
    small = [r for r in rows.values() if r["q_below_3"]]
    numbers["small_spread.q_below_3.datasets"] = [material.short(r["dataset"]) for r in small]
    numbers["small_spread.q_below_3.max_R"] = max((r["R"] for r in small), default=None)
    numbers["small_spread.q_below_3.max_A"] = max((r["A"] for r in small), default=None)
    numbers["small_spread.q_below_3.max_C"] = max((r["C"] for r in small), default=None)
    for name, order in material.orders.items():
        key = name.replace(" candidates", "")
        part = "candidates" if name.endswith("candidates") else "pi"
        numbers[f"six_objects.{part}.{key}"] = " → ".join(order)
    orders = material.orders
    table.note = (
        "Visiting order π of the six-object example (p = 10): T1 (equal r by increasing index) "
        + " → ".join(orders.get("T1", []))
        + ", candidates of the rounds "
        + " → ".join(orders.get("T1 candidates", []))
        + "; T2 (by decreasing index) "
        + " → ".join(orders.get("T2", []))
        + ", candidates "
        + " → ".join(orders.get("T2 candidates", []))
        + "."
    )
    return table


# ---------------------------------------------------------------------- R8 the tie rule


def r8_ties(material: Material, numbers: Numbers) -> tuple[RTable, RTable]:
    """R8: the Cats tie effect; S3: the same comparison on every dataset."""
    ties = {r["dataset"]: r for r in material.whole.get("ties", [])}
    table = RTable(
        "r8",
        "Table R8. Cats: the tie rule of the submitted article (index: the nearest object with "
        "the smallest index) against averaging the tied targets (1-NN, D and R of 1111 at p = "
        "10). Seed 0 and the median over the {seeds} seeds.",
        ["Seeds", "Tie rule", "MAE T", "MAE D", "Ratio D", "MAE R", "Ratio R", "Random ≥ D"],
        ["text", "text", "num", "num", "ratio", "num", "ratio", "int"],
        width="text",
    )
    every = RTable(
        "s3_ties",
        "Table S3. The tie rule on every dataset (1-NN, 1111, p = 10, median over the seeds): "
        "the MAE ratio of D under the index rule and under the average rule, and the share of "
        "objects whose nearest other object is not unique (all objects, leave-one-out).",
        ["Dataset", "Ratio D (index)", "Ratio D (average)", "Change", "MAE T change %",
         "Tied nearest share", "At ρ = 0 share"],
        ["text", "ratio", "ratio", "ratio", "pct", "share", "share"],
    )  # fmt: skip
    for info in material.datasets:
        found: dict[str, dict[str, list[float]]] = {}
        for rule in ("index", "average"):
            found[rule] = {
                "T": per_dataset(material, rule=rule, value="mae").get("T", {}).get(info.id, []),
                "D": per_dataset(material, rule=rule, value="mae")
                .get("D (1111)", {})
                .get(info.id, []),
                "R": per_dataset(material, rule=rule, value="mae")
                .get("R (1111)", {})
                .get(info.id, []),
                "Dr": per_dataset(material, rule=rule).get("D (1111)", {}).get(info.id, []),
                "Rr": per_dataset(material, rule=rule).get("R (1111)", {}).get(info.id, []),
            }
        if not found["index"]["T"]:
            continue
        t_change = 100 * (_median(found["average"]["T"]) / _median(found["index"]["T"]) - 1)
        d_index, d_average = _median(found["index"]["Dr"]), _median(found["average"]["Dr"])
        tie = ties.get(info.id, {})
        every.rows.append(
            [info.short, d_index, d_average, d_average - d_index, t_change,
             tie.get("tied_share"), tie.get("zero_share")]
        )  # fmt: skip
        key = f"ties.{info.short}"
        numbers[f"{key}.ratio_D_1111.index"] = d_index
        numbers[f"{key}.ratio_D_1111.average"] = d_average
        numbers[f"{key}.mae_T_change_percent"] = t_change
        numbers[f"{key}.tied_nearest_share"] = tie.get("tied_share")
        numbers[f"{key}.zero_distance_share"] = tie.get("zero_share")
        if info.id != "cats-144":
            continue
        counts = {rule: random_counts(material, "1111", rule).get(info.id, []) for rule in found}
        for label, pick in (("seed 0", lambda v: v[0] if v else float("nan")), ("median", _median)):
            for rule in ("index", "average"):
                f = found[rule]
                row = [
                    label, rule, pick(f["T"]), pick(f["D"]), pick(f["Dr"]), pick(f["R"]),
                    pick(f["Rr"]), pick([float(c) for c in counts[rule]]),
                ]  # fmt: skip
                table.rows.append(row)
                base = f"cats_ties.{label.replace(' ', '')}.{rule}"
                for name, value in zip(
                    ("mae_T", "mae_D", "ratio_D", "mae_R", "ratio_R", "random_ge_D"),
                    row[2:],
                    strict=True,
                ):
                    numbers[f"{base}.{name}"] = value
    return table, every


# ---------------------------------------------------------------------- R9 ablations


def r9_ablations(material: Material, numbers: Numbers) -> RTable:
    """R9: without the class label (k = 1, 3, 5, 9), and the experimental decrement (k = 1)."""
    datasets = material.ids
    table = RTable(
        "r9",
        "Table R9. Ablations (median over the {datasets} datasets of the per-dataset mean MAE "
        "ratio to "
        "T, and of the share kept). (a) Without the class-label feature: every method and T "
        "rerun on the reduced features (Zhuravlev's metric in both). (b) The experimental "
        "decrement (only the counters whose target neighbourhood holds the candidate) against "
        "the definition, k = 1.",
        ["Ablation", "Method", "k", "Ratio (definition)", "Ratio (ablation)",
         "Share (definition)", "Share (ablation)", "Datasets lower"],
        ["text", "text", "int", "ratio", "ratio", "share", "share", "int"],
    )  # fmt: skip
    for k in NEIGHBOURS:
        for method in ("D (1111)", "D (2111)", *BASELINES):
            a = means(per_dataset(material, k=k).get(method, {}), datasets)
            b = means(per_dataset(material, stage="no-class", k=k).get(method, {}), datasets)
            sa = means(per_dataset(material, k=k, value="share_kept").get(method, {}), datasets)
            sb = means(
                per_dataset(material, stage="no-class", k=k, value="share_kept").get(method, {}),
                datasets,
            )
            lower = sum(y < x for x, y in zip(a, b, strict=True) if not math.isnan(x + y))
            row = ["no class", method, k, _median(a), _median(b), _median(sa), _median(sb), lower]
            table.rows.append(row)
            key = f"ablation.no_class.k{k}.{name_of(method)}"
            numbers[f"{key}.median_ratio_with_class"] = row[3]
            numbers[f"{key}.median_ratio_without_class"] = row[4]
            numbers[f"{key}.datasets_lower_without_class"] = lower
        t_a = means(per_dataset(material, k=k, value="mae").get("T", {}), datasets)
        t_b = means(
            per_dataset(material, stage="no-class", k=k, value="mae").get("T", {}), datasets
        )
        change = [y / x for x, y in zip(t_a, t_b, strict=True) if x and not math.isnan(x + y)]
        numbers[f"ablation.no_class.k{k}.T_mae_ratio_without_to_with"] = _median(change)
        table.rows.append(["no class", "T (MAE without / with)", k, None, _median(change), None,
                           None, sum(c < 1 for c in change)])  # fmt: skip
    for method in ("D (1111)", "D (2111)", "R (1111)", "R (2111)"):
        a = means(per_dataset(material).get(method, {}), datasets)
        b = means(per_dataset(material, stage="decrement").get(method, {}), datasets)
        sa = means(per_dataset(material, value="share_kept").get(method, {}), datasets)
        sb = means(per_dataset(material, stage="decrement", value="share_kept").get(method, {}),
                   datasets)  # fmt: skip
        lower = sum(y < x for x, y in zip(a, b, strict=True) if not math.isnan(x + y))
        changed = sum(
            abs(x - y) > 1e-12 for x, y in zip(sa, sb, strict=True) if not math.isnan(x + y)
        )
        table.rows.append(
            ["decrement", method, 1, _median(a), _median(b), _median(sa), _median(sb), lower]
        )
        key = f"ablation.decrement.k1.{name_of(method)}"
        numbers[f"{key}.median_ratio_definition"] = _median(a)
        numbers[f"{key}.median_ratio_experimental"] = _median(b)
        numbers[f"{key}.median_share_definition"] = _median(sa)
        numbers[f"{key}.median_share_experimental"] = _median(sb)
        numbers[f"{key}.datasets_lower"] = lower
        numbers[f"{key}.datasets_share_changed"] = changed
    return table


# ---------------------------------------------------------------------- R10 fallbacks


def r10_fallbacks(material: Material, numbers: Numbers) -> RTable:
    """R10: the fallback events (an empty sample or ε-CIS undefined on a fold), by method."""
    table = RTable(
        "r10",
        "Table R10. Fallbacks: folds where a training sample was empty or ε-CIS was undefined "
        "(ε ≤ 0 on T), so that T predicted instead, summed over the {seeds} seeds and 10 folds. "
        "Random: draws that fell back, out of 100 × 10 × {seeds}.",
        ["Stage", "Dataset", "Method", "Variant", "p", "k", "Fallback folds"],
        ["text", "text", "text", "text", "text", "int", "int"],
        width="column",
    )
    totals: dict[tuple[str, str, str, str, str], int] = defaultdict(int)
    for row in material.rows:
        if row["fallbacks"] and row["tie_rule"] == "average" and row["k"] == 1:
            key = (row["stage"], row["dataset"], row["method"], row["variant"], str(row["p"]))
            totals[key] += int(row["fallbacks"])
    for row in material.random:
        if row["fallbacks"] and row["tie_rule"] == "average":
            key = (row["stage"], row["dataset"], f"random {row['set']}", row["variant"],
                   str(row["p"]))  # fmt: skip
            totals[key] += int(row["fallbacks"])
    for (stage, dataset, method, variant, p), count in sorted(totals.items()):
        table.rows.append([stage, material.short(dataset), method, variant, p, 1, count])
    numbers["fallbacks.total_folds"] = sum(
        count for key, count in totals.items() if not key[2].startswith("random")
    )
    numbers["fallbacks.total_random_draws"] = sum(
        count for key, count in totals.items() if key[2].startswith("random")
    )
    numbers["fallbacks.events"] = len(material.events)
    if not totals:
        table.rows.append(["all", "all 16", "all", "all", "all", 1, 0])
        table.note = "No fallback occurred in any stage, dataset, seed, fold or method."
    return table


# ---------------------------------------------------------------------- supplementary


def gower_table(material: Material, numbers: Numbers) -> RTable:
    """S4: ε-CIS with Zhuravlev's ρ and with the Gower dissimilarity ρ/(|I| + |J|)."""
    table = RTable(
        "s4_gower",
        "Table S4. ε-CIS (1111, p = 10, all objects) with Zhuravlev's distance and with the "
        "Gower dissimilarity ρ/(|I| + |J|): |R| and whether R and D are identical.",
        ["Dataset", "|I| + |J|", "|R| Zhuravlev", "|R| Gower", "Same R", "Same D"],
        ["text", "int", "int", "int", "text", "text"],
        width="column",
    )
    rows = {r["dataset"]: r for r in material.whole.get("gower", [])}
    for info in material.datasets:
        r = rows.get(info.id)
        if r is None:
            continue
        same_r, same_d = ("yes" if r[key] else "NO" for key in ("same_R", "same_D"))
        table.rows.append([info.short, r["n"], r["R_zhuravlev"], r["R_gower"], same_r, same_d])
    numbers["gower.identical_datasets"] = sum(r["same_R"] and r["same_D"] for r in rows.values())
    numbers["gower.datasets"] = len(rows)
    return table


def decile_table(material: Material, numbers: Numbers) -> RTable:
    """S5: per target decile, the share kept and the distances of removed objects; the MAE."""
    errors = {(r["dataset"], r["method"], r["decile"]): r["mae"] for r in material.decile_errors}
    table = RTable(
        "s5_deciles",
        "Table S5. Per target decile (whole dataset, p = 10): objects, the share kept in D, the "
        "median distance from a removed object to its nearest kept object, the median distance "
        "of every object to its nearest other object, and the cross-validated MAE of D and T "
        "(1-NN, mean over the seeds).",
        ["Dataset", "Variant", "Decile", "Objects", "Share kept", "Removed → kept",
         "Nearest", "MAE D", "MAE T"],
        ["text", "text", "int", "int", "share", "num", "num", "num", "num"],
    )  # fmt: skip
    for row in material.deciles:
        d, code, decile = row["dataset"], row["variant"], row["decile"]
        mae_d = errors.get((d, f"D ({code})", decile))
        mae_t = errors.get((d, "T", decile))
        table.rows.append(
            [material.short(d), code, decile, row["objects"], row["share_kept"],
             row["removed_to_kept_median"], row["nearest_median"], mae_d, mae_t]
        )  # fmt: skip
        key = f"deciles.{material.short(d)}.{code}.d{decile}"
        numbers[f"{key}.share_kept"] = row["share_kept"]
        numbers[f"{key}.mae_D"] = mae_d
        numbers[f"{key}.mae_T"] = mae_t
    for row in material.removed:
        key = f"removed_distance.{material.short(row['dataset'])}.{row['variant']}"
        for name in ("median", "q1", "q3", "max"):
            numbers[f"{key}.{name}"] = row[name]
    return table


def whole_tables(material: Material, numbers: Numbers) -> list[RTable]:
    """S8: the removed share over p on whole datasets; S9: D predicting R in-sample."""
    sweep = RTable(
        "s8_sweep",
        "Table S8. ε-CIS on all objects of every dataset: the median over the {datasets} "
        "datasets of the removed share |R|/m for p = 2, 5, 10, 20 and 40, and the datasets with "
        "|R| ≤ 2.",
        ["Variant", "p", "Median |R|/m", "Min |R|/m", "Max |R|/m", "Datasets with |R| ≤ 2"],
        ["text", "int", "q", "q", "q", "int"],
        width="column",
    )
    rows = material.whole.get("sweep", [])
    for code in ("1111", "2111"):
        for p in sorted({r["p"] for r in rows}):
            found = [r for r in rows if r["variant"] == code and r["p"] == p]
            shares = [r["removed_share"] for r in found if r["removed_share"] is not None]
            small = [
                material.short(r["dataset"]) for r in found if r["R"] is not None and r["R"] <= 2
            ]
            median = _median(shares)
            sweep.rows.append([code, p, median, min(shares, default=None),
                               max(shares, default=None), len(small)])  # fmt: skip
            key = f"whole.D_{code}.p{p}"
            numbers[f"{key}.median_removed_share"] = median
            numbers[f"{key}.datasets_R_le_2"] = small
    inside = RTable(
        "s9_in_sample",
        "Table S9. In-sample: D of ε-CIS on all objects (p = 10) predicts the objects of R "
        "(1-NN); the MAE over that of every object predicted leave-one-out from all others. "
        "Median over the {datasets} datasets, under both tie rules.",
        ["Variant", "Tie rule", "Median ratio", "Min", "Max"],
        ["text", "text", "ratio", "ratio", "ratio"],
        width="column",
    )
    found_rows = material.whole.get("in_sample", [])
    for code in ("1111", "2111"):
        for rule in ("index", "average"):
            ratios = [
                r["ratio"]
                for r in found_rows
                if r["variant"] == code and r["tie_rule"] == rule and not math.isnan(r["ratio"])
            ]
            median = _median(ratios)
            inside.rows.append([code, rule, median, min(ratios, default=None),
                                max(ratios, default=None)])  # fmt: skip
            numbers[f"in_sample.D_{code}.{rule}.median_ratio"] = median
    return [sweep, inside]


def baseline_ties_table() -> RTable:
    """S6: the tie rule inside every baseline (unchanged, as published)."""
    table = RTable(
        "s6_baseline_ties",
        "Table S6. The tie rule inside every baseline's selection (as published; the option "
        "tie_rule applies to the evaluation's predictions only).",
        ["Baseline", "Internal tie rule"],
        ["text", "text"],
        width="column",
    )
    for name, label in BASELINE_LABELS.items():
        table.rows.append([label, BASELINE_TIES[name]])
    return table


def legacy_check(material: Material, numbers: Numbers) -> RTable:
    """S7: the submitted article's Table 3 rebuilt from the grid (seed 0, the index rule)."""
    datasets = material.ids
    table = RTable(
        "s7_legacy",
        "Table S7. The setting of the submitted article (seed 0, 1-NN, ties by index, 1111, p = "
        "10) rebuilt from the grid with its seven baselines: median ratio, datasets with ratio "
        "< 1, lowest, median share.",
        ["Method", "Median ratio", "Ratio < 1", "Lowest", "Median share"],
        ["text", "ratio", "int", "int", "share"],
        width="column",
    )
    methods = ("D (1111)", "R (1111)", *SUBMITTED_BASELINES)
    ratios: dict[str, list[float]] = {}
    shares: dict[str, list[float]] = {}
    for method in methods:
        found = per_dataset(material, rule="index").get(method, {})
        ratios[method] = [found[d][0] if found.get(d) else float("nan") for d in datasets]
        share = per_dataset(material, rule="index", value="share_kept").get(method, {})
        shares[method] = [share[d][0] if share.get(d) else float("nan") for d in datasets]
    contenders = ("D (1111)", *SUBMITTED_BASELINES)
    compared = np.array([ratios[m] for m in contenders])
    lowest = np.isclose(compared, np.nanmin(compared, axis=0)[None, :], rtol=0, atol=1e-12)
    for method in methods:
        wins = int(lowest[contenders.index(method)].sum()) if method != "R (1111)" else 0
        row = [method.replace(" (1111)", ""), _median(ratios[method]),
               sum(v < 1 for v in ratios[method]), wins, _median(shares[method])]  # fmt: skip
        table.rows.append(row)
        key = f"legacy.seed0.{name_of(method)}"
        numbers[f"{key}.median_ratio"] = row[1]
        numbers[f"{key}.below_1"] = row[2]
        numbers[f"{key}.lowest"] = row[3]
        numbers[f"{key}.median_share_kept"] = row[4]
    return table


def seed_range(seeds: Sequence[int]) -> str:
    """``seeds 0–9`` for a run of seeds, else the list (``seeds 0, 2``)."""
    if not seeds:
        return "no seeds"
    if list(seeds) == list(range(seeds[0], seeds[-1] + 1)) and len(seeds) > 2:
        return f"seeds {seeds[0]}–{seeds[-1]}"
    return ("seed " if len(seeds) == 1 else "seeds ") + ", ".join(str(s) for s in seeds)


def scope(material: Material) -> dict[str, str]:
    """The words the captions are filled with: the number of datasets and of seeds."""
    seeds = material.seeds.get("main", [])
    return {
        "datasets": str(len(material.ids)),
        "seeds": str(len(seeds)),
        "seed_range": seed_range(seeds),
    }


@dataclass
class Built:
    """Every table and the numbers."""

    tables: list[RTable]
    numbers: Numbers
    main: Comparison
    others: list[Comparison]
    tradeoff: dict[str, Any]


def build(material: Material) -> Built:
    """Every table and number from the material."""
    numbers: Numbers = {}
    r2, main = r2_summary(material, numbers)
    r3, others = r3_summary(material, numbers)
    r4, r4b = r4_per_dataset(material, numbers)
    r6, trade = tradeoff(material, numbers)
    r8, s3 = r8_ties(material, numbers)
    tables = [
        r1_datasets(material, numbers), r2, r3, r4, r4b, *r5_timing(material, numbers), r6,
        r7_small_spread(material, numbers), r8, r9_ablations(material, numbers),
        r10_fallbacks(material, numbers), seed_statistics(material, numbers),
        random_table(material, numbers), s3, gower_table(material, numbers),
        decile_table(material, numbers), *whole_tables(material, numbers), baseline_ties_table(),
        legacy_check(material, numbers),
    ]  # fmt: skip
    words = scope(material)
    for table in tables:
        table.caption = table.caption.format_map(words)
        table.note = table.note.format_map(words)
    numbers["grid.seeds.main"] = material.seeds.get("main", [])
    numbers["grid.seeds.no_class"] = material.seeds.get("no-class", [])
    numbers["grid.seeds.decrement"] = material.seeds.get("decrement", [])
    numbers["grid.cells"] = dict(material.cells)
    for stage, cost in material.cost.items():
        for name, value in cost.items():
            numbers[f"cost.{stage}.{name}"] = value
    cleaned = {key: _clean(value) for key, value in numbers.items()}
    return Built(tables, cleaned, main, others, trade)


__all__ = [
    "BASELINES",
    "COMPARED",
    "SUBMITTED_BASELINES",
    "SUMMARY_METHODS",
    "Built",
    "Comparison",
    "RTable",
    "build",
    "comparison",
    "fmt",
    "name_of",
    "per_dataset",
    "scope",
    "seed_range",
]
