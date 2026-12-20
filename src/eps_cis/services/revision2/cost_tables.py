"""Tables of Part 4: the full cost of a fold, the peak memory and the scaling (ADR-040)."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np

from eps_cis.services.revision.summaries import BASELINES, name_of
from eps_cis.services.revision.timing import HIGHLIGHT, slope
from eps_cis.services.revision2.evidence import Evidence
from eps_cis.services.revision2.sheets import DASH, Sheet, number, significant
from eps_cis.services.revision2.stat_tables import Numbers

TIMED = ("T", "D (1111)", *BASELINES)
"""The training samples whose cost is given."""
PARTS = ("step0", "selection", "prediction_k1", "prediction_k9", "total_k1", "total_k9")
EPS_PARTS = ("ε-CIS Step 1", "ε-CIS Steps 2–7")


def milliseconds(value: float | None) -> str:
    """Seconds shown in milliseconds with 3 significant digits."""
    return significant(None if value is None else 1000 * value, 3)


def megabytes(value: float | None) -> str:
    """MB with 1 decimal (2 below 1 MB)."""
    return number(value, 2 if value is not None and value < 1 else 1)


class Costs:
    """The timed operations of round 1, by dataset, part, method, k and fold."""

    def __init__(self, ev: Evidence) -> None:
        """Index the rows."""
        self.rows: dict[tuple[str, str, str, Any], dict[int, dict[str, Any]]] = defaultdict(dict)
        for row in ev.material.timing:
            key = (row["dataset"], row["part"], row["method"], row["k"])
            self.rows[key][int(row["fold"])] = row
        self.borrowed: set[tuple[str, str]] = set()
        """(dataset, sample) with a fold whose empty sample was replaced by T."""

    def _part(self, dataset: str, part: str, method: str, k: int | str, measure: str,
              fold: int) -> float | None:  # fmt: skip
        row = self.rows.get((dataset, part, method, k), {}).get(fold)
        return None if row is None else float(row[measure])

    def fold(self, dataset: str, sample: str, measure: str, fold: int) -> dict[str, float]:
        """The parts of one fold: ``wall_s``, ``cpu_s`` or ``peak_mb``."""
        step = self._part(dataset, "step0", "Step 0", "", measure, fold)
        assert step is not None
        together = max if measure == "peak_mb" else lambda *values: float(sum(values))
        if sample == "T":
            selection = 0.0
        elif sample == "D (1111)":
            parts = [self._part(dataset, "selection", m, "", measure, fold) for m in EPS_PARTS]
            selection = together(*(p or 0.0 for p in parts))
        else:
            found = self._part(dataset, "selection", sample, "", measure, fold)
            assert found is not None
            selection = found
        label = "D" if sample == "D (1111)" else sample
        predicted = {}
        for k in (1, 9):
            value = self._part(dataset, "prediction", label, k, measure, fold)
            if value is None:  # the sample is empty in this fold: T predicts instead
                self.borrowed.add((dataset, sample))
                value = self._part(dataset, "prediction", "T", k, measure, fold)
            assert value is not None
            predicted[k] = value
        return {
            "step0": step,
            "selection": selection,
            "prediction_k1": predicted[1],
            "prediction_k9": predicted[9],
            "total_k1": together(step, selection, predicted[1]),
            "total_k9": together(step, selection, predicted[9]),
        }

    def median(self, dataset: str, sample: str, measure: str) -> dict[str, float]:
        """The medians over the folds (a total is the median of the folds' totals)."""
        folds = sorted(self.rows[(dataset, "step0", "Step 0", "")])
        found = [self.fold(dataset, sample, measure, fold) for fold in folds]
        return {part: float(np.median([f[part] for f in found])) for part in PARTS}


def cost_sheets(ev: Evidence, costs: Costs, numbers: Numbers) -> list[Sheet]:
    """Wall-clock and CPU time, and the peak memory, per dataset and training sample."""
    head = ["Dataset", "Sample", "Step 0", "Selection", "Predict, k = 1", "Predict, k = 9",
            "Total, k = 1", "Total, k = 9"]  # fmt: skip
    titles = {
        "wall_s": "Wall-clock time of one cross-validation fold in milliseconds",
        "cpu_s": "CPU time of one cross-validation fold in milliseconds",
        "peak_mb": "Peak memory of the parts of one cross-validation fold in MB",
    }
    notes = {
        "wall_s": "One thread; every operation is the median of 3 repetitions. The total is the "
        "median of the folds' totals, so the parts do not add up to it exactly.",
        "cpu_s": "The CPU clock of the system advances in steps of about 16 ms, so a short "
        "operation shows 0; the wall-clock times are the finer measurement.",
        "peak_mb": "Measured by tracemalloc during the operation. The peak of the selection does "
        "not include the distance matrix of Step 0, which every selection reads; “Total” is the "
        "largest of the three peaks, not a sum.",
    }
    sheets = []
    for measure, title in titles.items():
        show = megabytes if measure == "peak_mb" else milliseconds
        sheet = Sheet(
            f"s_cost_{measure.split('_')[0]}",
            f"{title} (seed 0, median over the 10 folds): Step 0 (scaling and all distances, also "
            "to the held-out objects), the selection, the prediction of the held-out fold, and "
            "their total. T has no selection.",
            head,
            ["dataset", "m", "sample", *(f"{part}_{measure}" for part in PARTS)],
            text_columns=2,
            size="scriptsize",
        )
        for info in ev.material.datasets:
            sheet.group()
            for position, sample in enumerate(TIMED):
                found = costs.median(info.id, sample, measure)
                mark = "†" if (info.id, sample) in costs.borrowed else ""
                sheet.add(
                    [f"{info.short} ({info.m})" if position == 0 else "", sample + mark,
                     *(DASH if sample == "T" and part == "selection" else show(found[part])
                       for part in PARTS)],
                    [info.short, info.m, sample, *(found[part] for part in PARTS)],
                )  # fmt: skip
                for part in PARTS:
                    key = f"cost.{info.short}.{name_of(sample)}.{part}.{measure}"
                    numbers[key] = found[part]
        sheet.note = notes[measure]
        if costs.borrowed:
            sheet.note += (
                " † In a fold with an empty sample T predicts, so T's prediction time counts."
            )
        sheets.append(sheet)
    return sheets


def paper_cost_table(ev: Evidence, costs: Costs, numbers: Numbers) -> Sheet:
    """The compact table for the paper: three large datasets, four training samples."""
    sheet = Sheet(
        "table_cost",
        "Wall-clock time per fold in seconds on the three largest datasets: Step 0 with all "
        "distances, the selection, the prediction of the held-out fold (one neighbour) and the "
        "total, for ε-CIS (1111, p = 10), the fastest and the slowest baseline, and T.",
        ["Dataset", "Sample", "Step 0", "Select", "Predict", "Total"],
        ["dataset", "m", "role", "sample", "step0_s", "selection_s", "prediction_k1_s", "total_s"],
        text_columns=2,
        size="scriptsize",
        paper=True,
    )  # fmt: skip
    for d in (d for d in ev.ids if d in HIGHLIGHT):
        sheet.group()
        found = {sample: costs.median(d, sample, "wall_s") for sample in TIMED}
        order = sorted(BASELINES, key=lambda b: found[b]["selection"])
        rows = [("eps_cis", "D (1111)"), ("fastest", order[0]), ("slowest", order[-1]), ("t", "T")]
        info = next(i for i in ev.material.datasets if i.id == d)
        for position, (role, sample) in enumerate(rows):
            v = found[sample]
            shown = "ε-CIS" if sample == "D (1111)" else sample
            values = [v["step0"], v["selection"], v["prediction_k1"], v["total_k1"]]
            sheet.add(
                [info.short if position == 0 else "", shown,
                 *(DASH if sample == "T" and i == 1 else number(x, 4 if i == 2 else 3)
                   for i, x in enumerate(values))],
                [info.short, info.m, role, sample, *values],
            )  # fmt: skip
        key = f"cost.summary.{info.short}"
        numbers[f"{key}.fastest_baseline"], numbers[f"{key}.slowest_baseline"] = order[0], order[-1]
        own = found["D (1111)"]
        numbers[f"{key}.step0_share_of_total"] = own["step0"] / own["total_k1"]
        numbers[f"{key}.selection_share_of_total"] = own["selection"] / own["total_k1"]
        numbers[f"{key}.total_over_T"] = own["total_k1"] / found["T"]["total_k1"]
        numbers[f"{key}.prediction_over_T"] = own["prediction_k1"] / found["T"]["prediction_k1"]
        numbers[f"{key}.total_over_fastest"] = own["total_k1"] / found[order[0]]["total_k1"]
        numbers[f"{key}.total_over_slowest"] = own["total_k1"] / found[order[-1]]["total_k1"]
    return sheet


def scaling_sheet(ev: Evidence, numbers: Numbers) -> Sheet:
    """The slopes of log time and log peak memory against log m on the Credit subsamples."""
    sheet = Sheet(
        "s_scaling",
        "Scaling on subsamples of Credit (m = 500, 1000, 2000 and 4037, 5 of each): slope of log "
        "time and of log peak memory against log m (least squares on the medians), and the peak "
        "memory and the time at m = 4037, for the whole fit (Step 0 and the selection) and for "
        "the selection alone.",
        ["Method", "Fit: time", "memory", "MB", "s", "Selection: time", "memory", "MB", "s"],
        ["method", "part", "time_slope", "memory_slope", "peak_mb_500", "peak_mb_4037",
         "wall_s_500", "wall_s_4037"],
        note="Time and memory: slopes. A slope of 2 is quadratic growth. The peak of every fit is "
        "the peak of Step 0. The selections alone were measured in this round on the same "
        "subsamples; they read the distance matrix, which their peak does not include.",
    )  # fmt: skip
    by_method: dict[str, dict[int, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for row in [*ev.material.scaling, *ev.selection_memory]:
        by_method[row["method"]][int(row["m"])].append(row)
    for method in ("Step 0", "ε-CIS", *BASELINES):
        cells = [method]
        for part, name in (("fit", method), ("selection", f"{method} selection")):
            sizes = by_method.get(name)
            if not sizes:
                cells += [DASH] * 4
                continue
            ms = sorted(sizes)
            wall = [float(np.median([r["wall_s"] for r in sizes[m]])) for m in ms]
            peak = [float(np.median([r["peak_mb"] for r in sizes[m]])) for m in ms]
            time_slope, memory_slope = slope(ms, wall), slope(ms, peak)
            cells += [number(time_slope, 2), number(memory_slope, 2), megabytes(peak[-1]),
                      number(wall[-1], 3)]  # fmt: skip
            sheet.data.append([method, part, time_slope, memory_slope, peak[0], peak[-1], wall[0],
                               wall[-1]])  # fmt: skip
            key = f"scaling.{name_of(method)}.{part}"
            numbers[f"{key}.time_slope"] = time_slope
            numbers[f"{key}.memory_slope"] = memory_slope
            numbers[f"{key}.peak_mb_4037"] = peak[-1]
            numbers[f"{key}.wall_s_4037"] = wall[-1]
            numbers[f"{key}.bytes_per_pair_4037"] = peak[-1] * 2**20 / ms[-1] ** 2
        sheet.rows.append(cells)
    return sheet


__all__ = ["TIMED", "Costs", "cost_sheets", "paper_cost_table", "scaling_sheet"]
