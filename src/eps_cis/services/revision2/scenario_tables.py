"""Tables of Parts 3 and 5.3: the class labels, the fallbacks and the tests under alternatives."""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Mapping, Sequence

import numpy as np

from eps_cis.services.revision.grid import NEIGHBOURS
from eps_cis.services.revision.summaries import COMPARED, EPS_CIS, name_of
from eps_cis.services.revision2.classes import CLASSES, FLAGGED, NAMED_IN_ADVANCE
from eps_cis.services.revision2.evidence import OTHERS, Evidence, Tests, run_tests
from eps_cis.services.revision2.intervals import MeanInterval, corrected_interval
from eps_cis.services.revision2.sheets import (
    ALPHA,
    DASH,
    Sheet,
    interval,
    number,
    p_value,
    ratio,
)
from eps_cis.services.revision2.stat_tables import Numbers, key_of_pair, ks

Scenario = Mapping[int, Tests]
"""k → the tests."""

# ---------------------------------------------------------------------- tests under alternatives


def changes(base: Scenario, other: Scenario) -> tuple[list[str], list[str]]:
    """What differs between two scenarios at α = 0.05: (the tests, the Nemenyi differences)."""
    tests, ranks = [], []
    for k in NEIGHBOURS:
        a, b = base[k], other[k]
        if (a.friedman.p_value < ALPHA) != (b.friedman.p_value < ALPHA):
            tests.append(f"k = {k}: the Friedman test ({p_value(b.friedman.p_value)})")
        for name in a.pairs:
            p, q = a.holm[name], b.holm[name]
            if (p < ALPHA) != (q < ALPHA):
                word = "now significant" if q < ALPHA else "no longer significant"
                tests.append(f"k = {k}: {name}, Holm p {p_value(p)} → {p_value(q)}, {word}")
            d, rival = name.split(" vs ")
            gaps = [abs(t.friedman.ranks[d] - t.friedman.ranks[rival]) for t in (a, b)]
            over = [g > t.friedman.critical_difference for g, t in zip(gaps, (a, b), strict=True)]
            if over[0] != over[1]:
                word = "above" if over[1] else "below"
                ranks.append(
                    f"k = {k}: {name}, rank difference {gaps[0]:.2f} → {gaps[1]:.2f}, now {word} CD"
                )
    return tests, ranks


def slug_of(name: str) -> str:
    """A scenario's name for ``numbers.json``."""
    return re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_").lower()


def _said(found: Sequence[str]) -> str:
    return "nothing changes" if not found else "; ".join(found)


def scenario_sheets(
    key: str, title: str, scenarios: Mapping[str, Scenario], numbers: Numbers, prefix: str
) -> list[Sheet]:
    """The Friedman test with the mean ranks, and the Holm p-values, of every scenario.

    The first scenario is the comparison as it is; the others are compared with it.
    """
    short = [m.replace("(", "").replace(")", "") for m in COMPARED]
    ranks = Sheet(
        f"{key}_ranks",
        f"{title}: Friedman χ² (ties corrected), its p, the Nemenyi critical difference (CD) and "
        "the mean ranks of the eleven training samples.",
        ["k", "Scenario", "χ²", "p", "CD", *short],
        ["k", "scenario", "chi2", "p", "cd", *COMPARED],
        text_columns=2,
        landscape=True,
        size="scriptsize",
    )
    tests = Sheet(
        f"{key}_tests",
        f"{title}: Holm-adjusted p of the two-sided Wilcoxon signed-rank tests of D against every "
        "other sample (18 tests per k and scenario); * significant at α = 0.05.",
        ["k", "D of", "Scenario", *OTHERS],
        ["k", "d", "scenario", *OTHERS],
        text_columns=3,
        landscape=True,
        size="scriptsize",
    )
    names = list(scenarios)
    for k in NEIGHBOURS:
        ranks.group()
        for name in names:
            f = scenarios[name][k].friedman
            values = [f.ranks[m] for m in COMPARED]
            ranks.add(
                [str(k), name, number(f.statistic, 2), p_value(f.p_value),
                 number(f.critical_difference, 2), *(number(v, 2) for v in values)],
                [k, name, f.statistic, f.p_value, f.critical_difference, *values],
            )  # fmt: skip
        for d in EPS_CIS:
            tests.group()
            for name in names:
                holm = [scenarios[name][k].holm[f"{d} vs {other}"] for other in OTHERS]
                tests.add(
                    [str(k), d[3:7], name, *(p_value(p, mark=True) for p in holm)],
                    [k, d, name, *holm],
                )
    notes: tuple[list[str], list[str]] = ([], [])
    for name in names[1:]:
        slug = slug_of(name)
        by_test, by_rank = changes(scenarios[names[0]], scenarios[name])
        numbers[f"{prefix}.{slug}.changed_tests"] = by_test
        numbers[f"{prefix}.{slug}.changed_ranks"] = by_rank
        notes[0].append(f"{name}: {_said(by_test)}.")
        notes[1].append(f"{name}: {_said(by_rank)}.")
        for k in NEIGHBOURS:
            t = scenarios[name][k]
            numbers[f"{prefix}.{slug}.k{k}.chi2"] = t.friedman.statistic
            numbers[f"{prefix}.{slug}.k{k}.p"] = t.friedman.p_value
            numbers[f"{prefix}.{slug}.k{k}.cd"] = t.friedman.critical_difference
            for m in COMPARED:
                numbers[f"{prefix}.{slug}.k{k}.rank.{name_of(m)}"] = t.friedman.ranks[m]
            for pair, p in t.holm.items():
                numbers[f"{prefix}.{slug}.k{k}.p_holm.{key_of_pair(pair)}"] = p
    tests.note = f"Changes at α = 0.05 against the first scenario ({names[0]}). " + " ".join(
        notes[0]
    )
    ranks.note = (
        "The Friedman test is significant everywhere. Rank differences of D that cross the CD "
        f"against the first scenario ({names[0]}). " + " ".join(notes[1])
    )
    return [ranks, tests]


# ---------------------------------------------------------------------- Part 3


def class_sheet(ev: Evidence, numbers: Numbers) -> Sheet:
    """The provenance of the class column of every dataset."""
    sheet = Sheet(
        "s_classes",
        "The class column of every dataset, kept as a nominal feature: what it records and how it "
        "relates to the target, from the documentation of the source (the URLs are in the CSV "
        "file and in DATASETS.md). Our preparation never computes a class; it only recodes it.",
        ["Dataset", "Class column", "What it records", "Relation to the target",
         "Computed from the target by the source?", "Flag"],
        ["dataset", "class_column", "records", "relation", "computed_from_target", "flag", "url"],
        text_columns=6,
        landscape=True,
        size="scriptsize",
        widths={1: 2.4, 2: 5.0, 3: 7.6, 4: 2.6, 5: 3.9},
        note="Flag: the class may be derived from the target, or recorded after it and because of "
        "it. An empty flag means that the source gives no sign of this.",
    )  # fmt: skip
    for d in ev.ids:
        c = CLASSES[d]
        sheet.add(
            [ev.short(d), c.name, c.records, c.relation, c.computed, c.flag or DASH],
            [ev.short(d), c.name, c.records, c.relation, c.computed, c.flag, c.url],
        )
    numbers["class.flagged"] = [ev.short(d) for d in ev.ids if d in FLAGGED]
    numbers["class.not_flagged"] = [ev.short(d) for d in ev.ids if d not in FLAGGED]
    return sheet


def removal_interval(ev: Evidence, dataset: str, k: int) -> MeanInterval:
    """MAE of T without the class over MAE of T with it, on the same folds."""
    without = np.array([c["mae"]["T"][str(k)] for c in ev.replayed["no-class"][dataset]]).ravel()
    _, whole, share = ev.folds(dataset, "T", k)
    with np.errstate(divide="ignore", invalid="ignore"):
        return corrected_interval(without / whole, share)


def class_effect_sheet(ev: Evidence, numbers: Numbers) -> Sheet:
    """η² of the class, and what removing it changes."""
    sheet = Sheet(
        "s_class_effect",
        "What the class carries about the target (k = 1): η², the share of the variance of the "
        "target explained by the class; the MAE of T without the class relative to the MAE with "
        "it; and the MAE ratio of D to T with and without the class. Means over the 100 folds "
        "with the corrected 95 % interval.",
        ["Dataset", "η²", "T without / with class", "D 1111 with", "D 1111 without",
         "D 2111 with", "D 2111 without"],
        ["dataset", "flagged", "k", "eta2", "classes", "t_ratio", "t_low", "t_high",
         *(f"d{c}_{w}_{v}" for c in ("1111", "2111") for w in ("with", "without")
           for v in ("mean", "low", "high"))],
        size="scriptsize",
        note="† flagged: the class may depend on the target. A ratio above 1 in the third column "
        "means that the class helps the prediction of T. The CSV file also holds k = 3, 5 and 9.",
    )  # fmt: skip
    helps: dict[int, list[str]] = defaultdict(list)
    harms: dict[int, list[str]] = defaultdict(list)
    for k in NEIGHBOURS:
        for d in ev.ids:
            target = ev.targets[d]
            t = removal_interval(ev, d, k)
            if t.low > 1:
                helps[k].append(ev.short(d))
            if t.high < 1:
                harms[k].append(ev.short(d))
            found = [
                ev.ratio_interval(d, f"D ({code})", k, stage)
                for code in ("1111", "2111")
                for stage in ("main", "no-class")
            ]
            exact = [ev.short(d), d in FLAGGED, k, target.eta2, target.classes, t.mean, t.low,
                     t.high, *(v for f in found for v in (f.mean, f.low, f.high))]  # fmt: skip
            key = f"class.{ev.short(d)}"
            numbers[f"{key}.eta2"] = target.eta2
            numbers[f"{key}.k{k}.t_without_over_with"] = t.mean
            numbers[f"{key}.k{k}.t_ci_low"], numbers[f"{key}.k{k}.t_ci_high"] = t.low, t.high
            for name, f in zip(("D_1111.with", "D_1111.without", "D_2111.with", "D_2111.without"),
                               found, strict=True):  # fmt: skip
                numbers[f"{key}.k{k}.{name}"] = f.mean
                numbers[f"{key}.k{k}.{name}_ci_low"] = f.low
                numbers[f"{key}.k{k}.{name}_ci_high"] = f.high
            if k == 1:
                sheet.add(
                    [ev.short(d) + ("†" if d in FLAGGED else ""), ratio(target.eta2),
                     f"{ratio(t.mean)} {interval(t.low, t.high)}",
                     *(f"{ratio(f.mean)} {interval(f.low, f.high)}" for f in found)],
                    exact,
                )  # fmt: skip
            else:
                sheet.data.append(exact)
        numbers[f"class.k{k}.removal_raises_mae_of_T"] = helps[k]
        numbers[f"class.k{k}.removal_lowers_mae_of_T"] = harms[k]
        pooled = [
            float(np.mean([w / x for w, x in zip(ev.seeds("mae", k, "no-class")["T"][d],
                                                 ev.seeds("mae", k)["T"][d], strict=True)]))
            for d in ev.ids
        ]  # fmt: skip
        numbers[f"class.k{k}.median_t_without_over_with"] = float(np.median(pooled))
        for code in ("1111", "2111"):
            values = ev.mean_over_seeds(f"D ({code})", k=k, stage="no-class")
            numbers[f"class.k{k}.D_{code}.median_ratio_without"] = float(np.median(values))
    return sheet


def class_scenarios(ev: Evidence, main: Scenario) -> dict[str, Scenario]:
    """The main comparison with the class removed from the flagged datasets."""
    found: dict[str, Scenario] = {"none": main}
    chosen = {
        "4 named": NAMED_IN_ADVANCE,
        f"{len(FLAGGED)} flagged": FLAGGED,
        "all 16": tuple(ev.ids),
    }
    for name, datasets in chosen.items():
        scenario = {}
        for k in NEIGHBOURS:
            with_class, without = ev.ratios(k), ev.ratios(k, "no-class")
            scenario[k] = run_tests(
                {
                    m: [
                        without[m][i] if d in datasets else with_class[m][i]
                        for i, d in enumerate(ev.ids)
                    ]
                    for m in COMPARED
                }
            )
        found[name] = scenario
    return found


# ---------------------------------------------------------------------- Part 5.3

EVENT = re.compile(r"fold (\d+): (.+?) is empty")
PENGUINS = "penguins-333"
WAYS = ("T replaces the empty sample", "folds left out", "mean target predicts")
"""The three treatments of an empty training sample."""


def fallback_sheet(ev: Evidence, numbers: Numbers) -> Sheet:
    """Every fallback event of round 1, grouped by training sample."""
    sheet = Sheet(
        "s_fallbacks",
        "Every case in which an empty training sample was replaced by the whole training part: "
        "stage, dataset, training sample, and the folds (seed/fold).",
        ["Stage", "Dataset", "Sample", "Folds", "Seed/fold"],
        ["stage", "dataset", "sample", "folds", "seed_fold"],
        text_columns=3,
        widths={4: 8.0},
        size="scriptsize",
        note="R is not part of the statistical comparison, so only CRDISA's folds enter it.",
    )
    groups: dict[tuple[str, str, str], list[tuple[int, int]]] = defaultdict(list)
    for event in ev.material.events:
        match = EVENT.match(event["event"])
        if match is None:  # pragma: no cover - ε ≤ 0 on a training part does not occur
            raise ValueError(f"an event that is not an empty sample: {event['event']}")
        groups[(event["stage"], event["dataset"], match[2])].append(
            (int(event["seed"]), int(match[1]))
        )
    for (stage, dataset, sample), folds in groups.items():
        every = len(folds) == 10 * len(ev.replayed["main"][dataset])
        text = " ".join(f"{seed}/{fold}" for seed, fold in folds)
        sheet.add(
            [stage, ev.short(dataset), sample, str(len(folds)), "every fold" if every else text],
            [stage, ev.short(dataset), sample, len(folds), text],
        )
        numbers[f"fallback.{stage}.{ev.short(dataset)}.{sample.replace(' ', '_')}.folds"] = len(
            folds
        )
    numbers["fallback.samples"] = sorted({f"{ev.short(d)}: {s}" for _, d, s in groups})
    return sheet


def crdisa_ratio(ev: Evidence, k: int, way: str) -> float:
    """CRDISA's ratio on Penguins under one treatment of its empty folds (mean over the seeds)."""
    values = []
    for cell in ev.replayed["main"][PENGUINS]:
        size = np.array(cell["n_test"], dtype=np.float64)
        own = np.array(cell["mae"]["CRDISA"][str(k)], dtype=np.float64)
        whole = np.array(cell["mae"]["T"][str(k)], dtype=np.float64)
        empty = np.array(cell["fallback"].get("CRDISA", [0] * size.size), dtype=bool)
        keep = np.ones(size.size, dtype=bool)
        if way == WAYS[1]:
            keep = ~empty
        elif way == WAYS[2]:
            own = np.where(empty, np.array(cell["mean_mae"], dtype=np.float64), own)
        values.append(float(np.sum((size * own)[keep]) / np.sum((size * whole)[keep])))
    return float(np.mean(values))


def fallback_scenarios(
    ev: Evidence, main: Scenario, numbers: Numbers
) -> tuple[Sheet, dict[str, Scenario]]:
    """CRDISA's ratio on Penguins in three ways, and the tests under each."""
    sheet = Sheet(
        "s_fallback_ratio",
        "CRDISA under three treatments of its 14 empty folds on Penguins: its MAE ratio there, "
        "its median ratio over the 16 datasets and its Friedman mean rank.",
        ["Treatment", "k", "Ratio on Penguins", "Median ratio", "Mean rank"],
        ["treatment", "k", "ratio_penguins", "median_ratio", "mean_rank"],
    )
    scenarios: dict[str, Scenario] = {}
    position = ev.ids.index(PENGUINS)
    for number_of_way, way in enumerate(WAYS):
        sheet.group()
        scenario: dict[int, Tests] = {}
        for k in NEIGHBOURS:
            ratios = {m: list(values) for m, values in ev.ratios(k).items() if m in COMPARED}
            if number_of_way:
                ratios["CRDISA"][position] = crdisa_ratio(ev, k, way)
            scenario[k] = run_tests(ratios) if number_of_way else main[k]
            own, median = ratios["CRDISA"][position], float(np.median(ratios["CRDISA"]))
            rank = scenario[k].friedman.ranks["CRDISA"]
            sheet.add([way, str(k), ratio(own), ratio(median), number(rank, 2)],
                      [way, k, own, median, rank])  # fmt: skip
            slug = ("as_now", "left_out", "mean_target")[number_of_way]
            numbers[f"fallback.crdisa.{slug}.k{k}.ratio_penguins"] = own
            numbers[f"fallback.crdisa.{slug}.k{k}.median_ratio"] = median
            numbers[f"fallback.crdisa.{slug}.k{k}.mean_rank"] = rank
        scenarios[way] = scenario
    return sheet, scenarios


__all__ = [
    "PENGUINS",
    "WAYS",
    "changes",
    "class_effect_sheet",
    "class_scenarios",
    "class_sheet",
    "crdisa_ratio",
    "fallback_scenarios",
    "fallback_sheet",
    "ks",
    "removal_interval",
    "scenario_sheets",
    "slug_of",
]
