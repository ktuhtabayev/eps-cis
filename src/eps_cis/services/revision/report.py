"""REVISION_REPORT.md: the changes, the commands, the results, the manuscript guide (ADR-035).

The report is generated from ``numbers.json`` and the saved data only; every value it quotes is
given with its name in ``numbers.json``. The values printed in the submitted article
(:data:`SUBMITTED_TABLE3`, :data:`SUBMITTED_TABLE1`, :data:`SUBMITTED_TEXT`) are the "old" side of
the manuscript guide; the report checks them against the legacy setting recomputed by the grid
(seed 0, ties by index) and against ε-CIS on the whole datasets.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from eps_cis.services.revision.material import SEEN_AT_SEED_0, SHORT_NAMES, Material
from eps_cis.services.revision.provenance import Provenance, markdown_header
from eps_cis.services.revision.summaries import BASELINES, COMPARED, Built, fmt, name_of, scope

if TYPE_CHECKING:
    from eps_cis.services.revision.driver import RevisionSettings

SUBMITTED_TABLE3: Mapping[str, tuple[float, int, int, float]] = {
    "D (1111)": (1.012, 7, 1, 0.70),
    "R (1111)": (1.463, 0, 0, 0.30),
    "RegENN": (0.999, 8, 5, 1.00),
    "RegCNN": (1.041, 2, 0, 0.82),
    "DiscENN": (0.973, 10, 8, 0.61),
    "DROP2-RE": (0.999, 9, 1, 0.71),
    "DROP3-RE": (0.998, 9, 1, 0.71),
    "DROP2-RT": (1.068, 0, 0, 0.45),
    "DROP3-RT": (1.054, 0, 0, 0.45),
}
"""Table 3 of the submitted article: median ratio, ratio < 1, lowest, median share kept."""
SUBMITTED_TABLE1: Mapping[str, tuple[int, int, int, int, int, int]] = {
    "Auto-MPG": (392, 6, 1, 183, 1, 0),
    "Cats": (144, 1, 1, 37, 1, 1),
    "College": (777, 16, 1, 411, 1, 0),
    "Glass": (214, 8, 1, 2, 2, 0),
    "Arrhythmia": (420, 196, 62, 33, 1, 0),
    "Automobile": (159, 14, 10, 51, 0, 0),
    "Contraceptive": (1425, 1, 8, 645, 0, 1),
    "Credit": (4037, 8, 5, 1191, 1, 1),
    "German": (1000, 6, 14, 305, 1, 1),
    "Hall-of-Fame": (1320, 14, 2, 659, 2, 0),
    "Heart": (270, 5, 8, 67, 1, 0),
    "Hungarian": (261, 4, 6, 75, 1, 0),
    "Irish": (438, 1, 4, 99, 1, 0),
    "Penguins": (333, 3, 3, 95, 1, 0),
    "Scat": (91, 10, 7, 39, 1, 1),
    "SA-Heart": (462, 7, 2, 70, 1, 0),
}
"""Table 1 of the submitted article: m, |I|, |J|, |R|, |A|, |I₀| (1111, k = 10, all objects)."""
SUBMITTED_TEXT: Mapping[str, float] = {
    "removed_share_p2": 0.012,
    "removed_share_p10": 0.29,
    "removed_share_p40": 0.71,
    "in_sample_ratio": 1.47,
}
"""Numbers of the submitted text (Sections 4.2 and 4.3)."""


class Values:
    """``numbers.json`` with formatting.

    ``v(key, kind)`` gives the value, ``r(key, kind)`` the value and its name.
    """

    def __init__(self, numbers: Mapping[str, Any]) -> None:
        """Wrap the numbers."""
        self.numbers = numbers

    def get(self, key: str) -> Any:
        """The raw value (``None`` when missing)."""
        return self.numbers.get(key)

    def v(self, key: str, kind: str = "ratio") -> str:
        """The value formatted as in the article."""
        value = self.numbers.get(key)
        if isinstance(value, list):
            return ", ".join(str(item) for item in value) if value else "none"
        if isinstance(value, str):
            return value
        return fmt(kind, value)

    def r(self, key: str, kind: str = "ratio") -> str:
        """The value and its name: ``1.012 (`summary.k1.D_1111.median_ratio`)``."""
        return f"{self.v(key, kind)} (`{key}`)"

    def pct(self, key: str) -> str:
        """A share as a whole percent with its name."""
        value = self.numbers.get(key)
        if value is None or (isinstance(value, float) and math.isnan(value)):
            return f"— (`{key}`)"
        return f"{round(100 * value)} % (`{key}`)"


def _compare(a: float | None, b: float | None, lower: str, higher: str, same: str) -> str:
    if a is None or b is None or math.isnan(a) or math.isnan(b):
        return "—"
    if abs(a - b) < 5e-4:
        return same
    return lower if a < b else higher


def _table(columns: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    def cell(text: str) -> str:
        return text.replace("|", "\\|")

    lines = [
        "| " + " | ".join(map(cell, columns)) + " |",
        "|" + "|".join("---" for _ in columns) + "|",
    ]
    lines += ["| " + " | ".join(map(cell, row)) + " |" for row in rows]
    return [*lines, ""]


# ---------------------------------------------------------------------- checks


def legacy_check(n: Values) -> tuple[bool, list[list[str]]]:
    """Does the legacy setting rebuilt from the grid give Table 3 of the submitted article?"""
    rows = []
    every = True
    for method, (ratio, below, lowest, share) in SUBMITTED_TABLE3.items():
        key = f"legacy.seed0.{name_of(method)}"
        found = (
            n.get(f"{key}.median_ratio"),
            n.get(f"{key}.below_1"),
            n.get(f"{key}.lowest"),
            n.get(f"{key}.median_share_kept"),
        )
        same = (
            found[0] is not None
            and f"{found[0]:.3f}" == f"{ratio:.3f}"
            and found[1] == below
            and found[2] == lowest
            and found[3] is not None
            and f"{found[3]:.2f}" == f"{share:.2f}"
        )
        every &= same
        rows.append(
            [
                method,
                f"{ratio:.3f} / {below} / {lowest} / {share:.2f}",
                " / ".join(
                    fmt(kind, value)
                    for kind, value in zip(("ratio", "int", "int", "share"), found, strict=True)
                ),
                "yes" if same else "**NO**",
            ]
        )
    return every, rows


def table1_check(n: Values) -> tuple[int, int, list[str]]:
    """Table 1 of the submitted article against ε-CIS 1111 at p = 10 on the whole datasets."""
    equal = total = 0
    differing = []
    for short, (m, i, j, r, a, idle) in SUBMITTED_TABLE1.items():
        key = f"datasets.{short}"
        found = (
            n.get(f"{key}.m"),
            n.get(f"{key}.I"),
            n.get(f"{key}.J"),
            n.get(f"{key}.whole.1111.R"),
            n.get(f"{key}.whole.1111.A"),
            n.get(f"{key}.whole.1111.I0"),
        )
        if found[0] is None:
            continue
        for name, old, new in zip(("m", "|I|", "|J|", "|R|", "|A|", "|I₀|"), (m, i, j, r, a, idle),
                                  found, strict=True):  # fmt: skip
            total += 1
            if old == new:
                equal += 1
            else:
                differing.append(f"{short} {name}: {old} → {new}")
    return equal, total, differing


# ---------------------------------------------------------------------- run times


LINE = re.compile(r"^(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d) (.*)$")


GRID_START = re.compile(r"grid: (\d+) cells to run, \d+ saved · .* · (\d+) workers · code (\w+)$")
GRID_CELL = re.compile(r"\[(\d+)/\d+\] .* · elapsed ([\d.]+) min$")


def run_times(out: Path) -> dict[str, Any]:
    """The wall-clock times in ``logs/revision.log``: grid runs, timing, the starts.

    Every grid run is listed with the code fingerprint it ran (12 characters), its workers, the
    cells it had to run and finished, and its minutes: those of its ``grid: done`` line, or, for a
    run stopped before it, the elapsed time of its last finished cell.
    """
    path = out / "logs" / "revision.log"
    found: dict[str, Any] = {"grid_runs": [], "timing_seconds": {}, "starts": []}
    if not path.is_file():
        return found
    run: dict[str, Any] | None = None
    for line in path.read_text(encoding="utf-8").splitlines():
        match = LINE.match(line)
        if not match:
            continue
        stamp, text = match.groups()
        if text.startswith("start: "):
            found["starts"].append(f"{stamp} {text[7:]}")
            run = None
        elif grid := GRID_START.match(text):
            run = {
                "code": grid.group(3),
                "workers": int(grid.group(2)),
                "cells": int(grid.group(1)),
                "finished": 0,
                "minutes": 0.0,
                "complete": False,
            }
            found["grid_runs"].append(run)
        elif run is not None and (cell := GRID_CELL.search(text)):
            run["finished"] = int(cell.group(1))
            run["minutes"] = float(cell.group(2))
        elif run is not None and (done := re.match(r"grid: done in ([\d.]+) min", text)):
            run["minutes"] = float(done.group(1))
            run["complete"] = True
        elif timed := re.match(r"timing: (\S+) in (\d+) s", text):
            found["timing_seconds"][timed.group(1)] = int(timed.group(2))
    return found


def _grid_run_text(run: Mapping[str, Any]) -> str:
    workers = f"{run['workers']} worker{'s' if run['workers'] != 1 else ''}"
    cells = (
        f"{run['cells']} cells"
        if run["complete"]
        else f"stopped after {run['finished']} of {run['cells']} cells"
    )
    return f"{run['minutes']:.1f} min, {workers}, {cells}"


# ---------------------------------------------------------------------- sections


def _summary(material: Material, built: Built, n: Values, times: Mapping[str, Any]) -> list[str]:
    words = scope(material)
    cells = ", ".join(f"{stage} {count}" for stage, count in material.cells.items())
    lines = [
        "## 1. Scope of this run",
        "",
        f"* Datasets: {words['datasets']} (`grid.seeds.*`, Table R1).",
        f"* Seeds of the main stage: {words['seed_range']}; each seed a 10-fold cross-validation.",
        f"* Cells read (dataset × seed): {cells}; code fingerprint `{material.code[:12]}`.",
        f"* Named numbers in `numbers.json`: {len(built.numbers)}.",
    ]
    runs = [
        run
        for run in times["grid_runs"]
        if run["code"] == material.code[:12] and run["cells"] and run["minutes"]
    ]
    if runs:
        total = sum(run["minutes"] for run in runs)
        lines.append(
            f"* Wall-clock time of the grid on this code (from the log): {total:.1f} min in "
            f"{len(runs)} run{'s' if len(runs) != 1 else ''} "
            f"({'; '.join(_grid_run_text(run) for run in runs)})."
        )
    for stage, cost in material.cost.items():
        if cost.get("cells"):
            lines.append(
                f"* Stage `{stage}`: {int(cost['cells'])} cells, "
                f"{cost.get('total_s', 0.0) / 3600:.2f} CPU-hours of computation in the workers, "
                f"peak memory of a worker {cost.get('peak_memory_mb', 0.0):.0f} MB."
            )
    if times["timing_seconds"]:
        total = sum(times["timing_seconds"].values())
        lines.append(f"* Timing part (sequential, one thread): {total / 60:.1f} min.")
    machine = material.machine
    if machine:
        lines.append(
            "* Machine of the timing: "
            + ", ".join(
                f"{key} {machine[key]}"
                for key in (
                    "cpu",
                    "logical_cores",
                    "physical_cores",
                    "ram_gb",
                    "os",
                    "python",
                    "numpy",
                    "scipy",
                )
                if key in machine
            )
            + "."
        )
    return [*lines, ""]


CHANGES = [
    ("m8", ("Tie rule of k-NN prediction: `tie_rule` = `average` (default; the targets of all "
     "objects tied at the k-th distance are averaged) or `index` (the submitted setting)."),
     "core/regression.py; ADR-031; Tables R8, S3"),
    ("M9", ("Degenerate cases: a constant feature contributes 0 to ρ; ε ≤ 0 is a usage error "
     "naming the failed condition; an empty D is flagged; a fold with an empty training sample or "
     "an undefined ε-CIS falls back to T and is counted."),
     "core/metrics.py, core/algorithm.py, services/evaluation.py; ADR-032; Table R10"),
    ("M3/m11", ("The divisor of ε is called p (the number of neighbours stays k); `k` is still "
     "read as an alias of `p` in configuration files."), "config.py, CLI, GUI; ADR-033"),
    ("M10", ("Fold-wise fitting is tested: scaling, ρ, ε, the selections and the baselines of a "
     "fold never see its held-out objects."),
     "tests/test_services_more.py::test_the_held_out_fold_never_influences_the_training_part"),
    ("m12", ("An experimental option outside the 16 variants: in step 5 only the counters of "
     "objects whose target neighbourhood holds the candidate are decreased "
     "(`decrement: target-neighbours`); flagged ⚠ everywhere."), "ADR-034; Table R9"),
    ("M1–M7", ("`eps-cis revision`: the cross-validated grid (16 datasets × seeds 0–9 × 10 "
     "folds; variants 1111, 2111, 1211, 2211 × p ∈ {5, 10, 20, 40}; eight baselines; k ∈ "
     "{1, 3, 5, 9}; 100 random subsets), resumable and parallel; timing; statistics; tables, "
     "figures, numbers and this report."), "services/revision/; ADR-035; every table"),
    ("M2", ("Statistics (scipy, optional extra `analysis`): per-dataset spread over seeds, "
     "Friedman, Nemenyi CD, Wilcoxon signed-rank with Holm."),
     "services/revision/stats.py; Tables R2, R3, S1"),
    ("—", ("Legacy regression test: the setting of the submitted article reproduces every number "
     "of release 0.1.0."), "tests/golden/test_legacy.py"),
]  # fmt: skip


def _changes() -> list[str]:
    rows = [[label, text, where] for label, text, where in CHANGES]
    return ["## 2. What changed and why", "", *_table(["Item", "Change", "Where"], rows)]


def _commands(settings: RevisionSettings) -> list[str]:
    return [
        "## 3. Commands",
        "",
        (
            "Everything in this folder is produced by one command (resumable; the cells are cached "
            "under `cache/` and skipped when present):"
        ),
        "",
        "```",
        "eps-cis revision",
        "```",
        "",
        "or part by part, as in this run:",
        "",
        "```",
        "eps-cis revision --parts grid        # the cross-validated grid, cores − 1 workers",
        "eps-cis revision --parts timing      # sequential, one thread, nothing else running",
        "eps-cis revision --parts outputs     # tables, figures, numbers.json, this report",
        "```",
        "",
        f"This report was written by: `{settings.command}`.",
        "",
        (
            "The legacy setting (seed 0, ties by index, 1111, p = 10, 1-NN) is checked by "
            "`pytest -m golden tests/golden/test_legacy.py`; the Gower check by "
            "`pytest tests/test_revision_outputs.py -k gower`."
        ),
        "",
    ]


def _key_results(n: Values, built: Built) -> list[str]:
    k1 = "summary.k1"
    lines = ["## 4. Key results", ""]
    lines.append(
        f"* **1-NN, 10 seeds, ties averaged (Table R2).** D (1111): median ratio "
        f"{n.r(f'{k1}.D_1111.median_ratio')}, share kept "
        f"{n.r(f'{k1}.D_1111.median_share_kept', 'share')}, "
        f"ratio < 1 on {n.v(f'{k1}.D_1111.below_1', 'int')} datasets, mean rank "
        f"{n.r(f'{k1}.D_1111.mean_rank', 'rank')}. D (2111): {n.r(f'{k1}.D_2111.median_ratio')}, "
        f"share {n.r(f'{k1}.D_2111.median_share_kept', 'share')}, mean rank "
        f"{n.r(f'{k1}.D_2111.mean_rank', 'rank')}."
    )
    best = min(BASELINES, key=lambda m: n.get(f"{k1}.{name_of(m)}.mean_rank") or math.inf)
    lines.append(
        f"* Best mean rank among the baselines: {best}, "
        f"{n.r(f'{k1}.{name_of(best)}.mean_rank', 'rank')}, "
        f"median ratio {n.r(f'{k1}.{name_of(best)}.median_ratio')} at share "
        f"{n.r(f'{k1}.{name_of(best)}.median_share_kept', 'share')}. T: mean rank "
        f"{n.r(f'{k1}.T.mean_rank', 'rank')}."
    )
    lines.append(
        f"* Friedman ({len(COMPARED)} methods): χ² = {n.r('friedman.k1.statistic', 'num')}, p = "
        f"{n.r('friedman.k1.p_value', 'p')}; Nemenyi CD = "
        f"{n.r('friedman.k1.critical_difference', 'rank')} "
        "ranks."
    )
    holm = [
        f"{other} {n.v(f'{k1}.{name_of(other)}.p_holm_vs_D_1111', 'p')}"
        for other in (*BASELINES, "T")
    ]
    lines.append(
        "* Wilcoxon, D (1111) against each method, Holm-adjusted p "
        f"(`{k1}.<method>.p_holm_vs_D_1111`): " + "; ".join(holm) + "."
    )
    holm2 = [
        f"{other} {n.v(f'{k1}.{name_of(other)}.p_holm_vs_D_2111', 'p')}"
        for other in (*BASELINES, "T")
    ]
    lines.append(
        f"* The same for D (2111) (`{k1}.<method>.p_holm_vs_D_2111`): " + "; ".join(holm2) + "."
    )
    for k in (3, 5, 9):
        lines.append(
            f"* k = {k} (Table R3): D (1111) {n.r(f'summary.k{k}.D_1111.median_ratio')}, "
            f"D (2111) {n.r(f'summary.k{k}.D_2111.median_ratio')}, DiscENN "
            f"{n.r(f'summary.k{k}.DiscENN.median_ratio')}; Friedman p = "
            f"{n.r(f'friedman.k{k}.p_value', 'p')}."
        )
    lines.append(
        f"* R as a training sample: R (1111) {n.r(f'{k1}.R_1111.median_ratio')}, R (2111) "
        f"{n.r(f'{k1}.R_2111.median_ratio')} (k = 1)."
    )
    lines.append(
        f"* Fallbacks: {n.r('fallbacks.total_folds', 'int')} folds and "
        f"{n.r('fallbacks.total_random_draws', 'int')} random draws in all stages (Table R10)."
    )
    lines.append("")
    return lines


ITEMS: Sequence[tuple[str, str]] = (
    ("M1", "Variant A2 (2111) in the main comparison"),
    ("M2", "Seeds, spread and statistical tests"),
    ("M3", "k-NN prediction with k = 3, 5, 9; the divisor renamed p"),
    ("M4", "Run time, memory and scalability"),
    ("M5", "Trade-off over p"),
    ("M6", "Per-dataset absolute errors and shares"),
    ("M7", "Random subsets"),
    ("M8", "Small spread; Lemma 1 under T1/T2; Theorem 4"),
    ("M9", "Degenerate cases"),
    ("M10", "Fold-wise fitting and the class label"),
    ("M11", "Public code and data"),
    ("m8", "Tie rule"),
    ("m9", "Data statement"),
    ("m11", "k of the threshold vs k of k-NN"),
    ("m12", "The counter decrement"),
    ("m14", "Zhuravlev metric and Gower dissimilarity"),
)


def _evidence(n: Values, material: Material, built: Built) -> list[str]:
    k1 = "summary.k1"
    d1, d2 = n.get(f"{k1}.D_1111.median_ratio"), n.get(f"{k1}.D_2111.median_ratio")
    s1, s2 = n.get(f"{k1}.D_1111.median_share_kept"), n.get(f"{k1}.D_2111.median_share_kept")
    groups = {
        code: (n.get(f"random.groups.D_{code}.median_ge_93") or [],
               n.get(f"random.groups.D_{code}.median_le_10") or [])
        for code in ("1111", "2111")
    }  # fmt: skip
    cats = "cats_ties.median"
    found = {
        "M1": (
            "Tables R2, R3; Figure R2",
            f"D (2111) has median ratio {n.r(f'{k1}.D_2111.median_ratio')} at share "
            f"{n.r(f'{k1}.D_2111.median_share_kept', 'share')}, against "
            f"{n.v(f'{k1}.D_1111.median_ratio')} at "
            f"{n.v(f'{k1}.D_1111.median_share_kept', 'share')} "
            f"for 1111: A2 keeps "
            + _compare(s2, s1, "fewer", "more", "as many")
            + " objects with a "
            + _compare(d2, d1, "lower", "higher", "equal")
            + " median ratio.",
        ),
        "M2": (
            "Tables R2, R3, S1; `friedman.*`, `wilcoxon.*`, `seeds.*`",
            (
                f"Over the {len(material.seeds.get('main', []))} seeds, Friedman p = "
                f"{n.r('friedman.k1.p_value', 'p')} for k = 1; Holm-adjusted Wilcoxon p of D "
                f"(1111) "
                f"against DiscENN {n.r(f'{k1}.DiscENN.p_holm_vs_D_1111', 'p')} and against T "
                f"{n.r(f'{k1}.T.p_holm_vs_D_1111', 'p')}."
            ),
        ),
        "M3": (
            "Table R3; ADR-033",
            (
                f"With k = 9 the median ratio of D (1111) is "
                f"{n.r('summary.k9.D_1111.median_ratio')} "
                f"and of DiscENN {n.r('summary.k9.DiscENN.median_ratio')}; the divisor of ε is "
                "called p throughout the code, the configuration and the outputs."
            ),
        ),
        "M4": (
            "Tables R5; Figure R3; `timing.*`, `scalability.*`",
            (
                f"On Credit-Data a fold takes ε-CIS {n.r('timing.Credit.eps_cis_s', 'sec')} s "
                f"against "
                f"DiscENN {n.r('timing.Credit.DiscENN_s', 'sec')} s and DROP3-RE "
                f"{n.r('timing.Credit.DROP3-RE_s', 'sec')} s; the log–log slope of the ε-CIS fit "
                f"time is {n.r('scalability.ε-CIS.slope', 'slope')}."
            ),
        ),
        "M5": (
            "Table R6; Figure R1; `tradeoff.*`, `reach.*`",
            built.tradeoff.get("text", ""),
        ),
        "M6": (
            "Tables R4 (two parts); `per_dataset.*`",
            (
                "Absolute MAE and RMSE of T, D (1111, 2111) and the best baseline per dataset, "
                "median over the seeds with the IQR."
            ),
        ),
        "M7": (
            "Tables S2, S5; Figures R4, R5; `random.*`, `deciles.*`",
            (
                f"Median over the seeds ≥ 93 random subsets as good as D: 1111 — "
                f"{', '.join(groups['1111'][0]) or 'none'}; 2111 — "
                f"{', '.join(groups['2111'][0]) or 'none'}. "
                f"≤ 10: 1111 — {', '.join(groups['1111'][1]) or 'none'}; 2111 — "
                f"{', '.join(groups['2111'][1]) or 'none'}."
            ),
        ),
        "M8": (
            "Table R7; `small_spread.*`, `six_objects.pi.*`",
            (
                f"On the datasets with q < 3 ({n.v('small_spread.q_below_3.datasets')}) p = 2 "
                f"gives "
                f"|A| ≤ {n.v('small_spread.q_below_3.max_A', 'int')}, |C| ≤ "
                f"{n.v('small_spread.q_below_3.max_C', 'int')}, |R| ≤ "
                f"{n.v('small_spread.q_below_3.max_R', 'int')}; π of the six-object example is "
                f"{n.v('six_objects.pi.T1')} under T1 and {n.v('six_objects.pi.T2')} under T2."
            ),
        ),
        "M9": (
            (
                "Table R10; tests `test_an_empty_reduced_sample_is_flagged`, "
                "`test_a_constant_feature_contributes_nothing`, "
                "`test_a_non_positive_epsilon_names_the_failed_condition`, "
                "`test_cross_validation_never_drops_an_object`"
            ),
            (
                f"{n.v('fallbacks.total_folds', 'int')} fallback folds occurred in the grid; the "
                "degenerate cases are handled explicitly and tested."
            ),
        ),
        "M10": (
            "Table R9 (a); test `test_the_held_out_fold_never_influences_the_training_part`",
            (
                f"Without the class label the median ratio of D (1111) at k = 1 is "
                f"{n.r('ablation.no_class.k1.D_1111.median_ratio_without_class')} against "
                f"{n.v('ablation.no_class.k1.D_1111.median_ratio_with_class')} with it; T's MAE "
                f"without / with the class: median "
                f"{n.r('ablation.no_class.k1.T_mae_ratio_without_to_with')}."
            ),
        ),
        "M11": (
            "DATASETS.md; the public repository and its DOI (Part 9)",
            (
                "Code, prepared datasets or their fetch scripts, configurations, seeds and these "
                "outputs are published together."
            ),
        ),
        "m8": (
            "Tables R8, S3; `cats_ties.*`, `ties.*`",
            (
                f"On Cats the MAE of T changes by "
                f"{n.v('ties.Cats.mae_T_change_percent', 'pct')} % "
                f"(`ties.Cats.mae_T_change_percent`) "
                f"from the index rule to averaging; the ratio of D (1111) moves from "
                f"{n.v(f'{cats}.index.ratio_D')} to {n.v(f'{cats}.average.ratio_D')} "
                f"(`{cats}.*.ratio_D`)."
            ),
        ),
        "m9": (
            "DATASETS.md",
            "All 16 datasets are public, anonymised benchmarks; no new data were collected.",
        ),
        "m11": (
            "ADR-033; the configuration key `p`",
            "The threshold divisor is p; k is only the number of neighbours of k-NN.",
        ),
        "m12": (
            "Table R9 (b); `ablation.decrement.*`",
            (
                f"With the experimental decrement the median share kept by D (1111) is "
                f"{n.r('ablation.decrement.k1.D_1111.median_share_experimental', 'share')} against "
                f"{n.v('ablation.decrement.k1.D_1111.median_share_definition', 'share')}, and the "
                f"median ratio {n.r('ablation.decrement.k1.D_1111.median_ratio_experimental')} "
                f"against "
                f"{n.v('ablation.decrement.k1.D_1111.median_ratio_definition')}."
            ),
        ),
        "m14": (
            "Table S4; test `test_gower_gives_the_same_selection`",
            (
                f"R and D are identical with ρ/(|I| + |J|) on "
                f"{n.v('gower.identical_datasets', 'int')} "
                f"of {n.v('gower.datasets', 'int')} datasets."
            ),
        ),
    }
    lines = ["## 5. Evidence per item", ""]
    rows = []
    for label, title in ITEMS:
        where, text = found[label]
        rows.append([label, title, where, text])
    lines += _table(["Item", "Request", "Evidence", "What it shows"], rows)
    return lines


def _reach(built: Built, n: Values) -> list[str]:
    lines = ["## 6. Does a variant or p reach DiscENN or DROP-RE at an equal share kept?", ""]
    rows = []
    for baseline in ("DiscENN", "DROP2-RE", "DROP3-RE"):
        for k in (1, 3, 5, 9):
            key = f"reach.{baseline}.k{k}"
            dominating = n.get(f"{key}.dominating") or []
            rows.append(
                [baseline, str(k), n.v(f"{key}.baseline_share", "share"),
                 n.v(f"{key}.baseline_ratio"), n.v(f"{key}.best_eps_cis_ratio_at_share"),
                 ", ".join(dominating) or "none"]
            )  # fmt: skip
    lines += _table(
        ["Baseline", "k", "Its share", "Its ratio", "Best ε-CIS ratio at that share",
         "ε-CIS (variant, p) keeping ≤ share with ratio ≤"],
        rows,
    )  # fmt: skip
    lines += [
        (
            "The ε-CIS curves are the medians over the datasets of D for every variant (1111, "
            "2111, "
            "1211, 2211) and p ∈ {5, 10, 20, 40}; the ratio at the baseline's share is "
            "interpolated "
            "linearly between the two neighbouring p of the same variant (`reach.*`)."
        ),
        "",
    ]
    return lines


def _deviations(material: Material, n: Values, legacy_ok: bool) -> list[str]:
    lines = ["## 7. Deviations and problems", ""]
    lines.append(
        "* Two numbers of the submitted `numbers.json` change in the legacy reproduction: "
        "`config_hash.default` and `config_hash.penguins_333`, because the configuration gained "
        "the keys `p`, `tie_rule` and `decrement`. Every other number is identical "
        "(tests/golden/test_legacy.py)."
    )
    if not legacy_ok:
        lines.append(
            "* **The legacy setting rebuilt from the grid does not give Table 3 of the submitted "
            "article in every value; see Section 8.**"
        )
    lines.append(
        "* Reviewer 3, request 20 (the baselines of [19] and [20]). CRDISA [19] is the eighth "
        "baseline (ADR-039), implemented from the equations of its paper: the code its authors "
        "published differs in the sign of Eq. (4), and with that sign an expert's estimate "
        "no longer depends on its own target and every object is kept. SBNNR [20] is not "
        "implemented: it chooses the features, a weight per instance and k together with the "
        "instances, and trains a GAN for synthetic objects and a DNN for derived features, so "
        "its training sample is not a subset of T and cannot be measured by the same k-NN "
        "regression; the paper gives neither the settings of its bat algorithm (population, "
        "iterations, frequencies, loudness, pulse rate) nor code, and reports 1–3 hours per "
        "dataset of at most 308 objects."
    )
    lines.append(
        "* The repetitions of the cross-validation share their data; the t-intervals of Table S1 "
        "describe the spread over the seeds and are not confidence intervals of independent "
        "samples. The tests across datasets (Friedman, Wilcoxon) use one value per dataset, the "
        "mean over the seeds."
    )
    lines.append(
        "* The decile analysis (Table S5, Figures R4 and R5) takes the selection from ε-CIS on "
        "all objects of a dataset, while the MAE per decile is the cross-validated MAE pooled over "
        "the folds; the two describe different training sets."
    )
    lines.append(
        "* Each baseline keeps its own published tie handling inside its selection (Table S6); "
        "`tie_rule` acts on the predictions of the evaluation only."
    )
    missing = [s for s, seeds in material.seeds.items() if len(seeds) < 10]
    if missing:
        lines.append(
            "* Stages with fewer than 10 complete seeds: "
            + ", ".join(f"{s} ({len(material.seeds[s])})" for s in missing)
            + "."
        )
    if not material.timing:
        lines.append("* The timing part has not been run; Table R5 and Figure R3 are empty.")
    lines.append("")
    return lines


def _guide(
    n: Values, legacy_rows: list[list[str]], table1: tuple[int, int, list[str]]
) -> list[str]:
    k1 = "summary.k1"
    equal, total, differing = table1
    lines = [
        "## 8. Manuscript update guide",
        "",
        (
            "Old: the value printed in the submitted article. New: this run, with its name in "
            "`numbers.json`. Ratios to 3 decimals, shares to 2 decimals or whole percent."
        ),
        "",
        "### Check: the submitted Table 3 rebuilt from the grid (seed 0, ties by index)",
        "",
        *_table(
            [
                "Method",
                "Submitted: ratio / < 1 / lowest / share",
                "Rebuilt (`legacy.seed0.*`)",
                "Equal",
            ],
            legacy_rows,
        ),
        f"Table 1 of the submitted article against ε-CIS on the whole datasets: {equal} of "
        f"{total} values equal" + (": " + "; ".join(differing) if differing else "") + ".",
        "",
    ]

    def row(where: str, what: str, old: str, key: str, kind: str = "ratio") -> list[str]:
        return [where, what, old, n.v(key, kind), f"`{key}`"]

    def pct(where: str, what: str, old: str, key: str) -> list[str]:
        value = n.get(key)
        new = "—" if value is None or math.isnan(value) else f"{round(100 * value)} %"
        return [where, what, old, new, f"`{key}`"]

    rows = [
        pct("Abstract", "Median share kept by D (1111)", "70 %", f"{k1}.D_1111.median_share_kept"),
        row("Abstract", "Median ratio of D (1111)", "1.01", f"{k1}.D_1111.median_ratio"),
        pct(
            "Abstract (add)", "Median share kept by D (2111)", "—", f"{k1}.D_2111.median_share_kept"
        ),
        row("Abstract (add)", "Median ratio of D (2111)", "—", f"{k1}.D_2111.median_ratio"),
        row(
            "Abstract (add)",
            "DiscENN median ratio",
            "0.973 (Sect. 4.3)",
            f"{k1}.DiscENN.median_ratio",
        ),
        pct(
            "Abstract (add)",
            "DiscENN median share kept",
            "61 % (Sect. 4.3)",
            f"{k1}.DiscENN.median_share_kept",
        ),
        row("Abstract (add)", "Friedman p, k = 1", "—", "friedman.k1.p_value", "p"),
        ["2.1", "Divisor of ε", "k", "p", "ADR-033"],
        row(
            "2.1 (add)",
            "Datasets where ρ/(|I|+|J|) gives the same R and D",
            "—",
            "gower.identical_datasets",
            "int",
        ),
        [
            "2.2",
            "Degenerate cases (ε ≤ 0, constant features, empty D)",
            "—",
            "explicit; see Table R10",
            "`fallbacks.total_folds`",
        ],
        [
            "2.3 (add)",
            "The decrement option (outside the 16 variants)",
            "—",
            "Table R9 (b)",
            "`ablation.decrement.*`",
        ],
        [
            "2.4",
            "Protocol",
            "one seed, 1-NN, ties by index",
            "seeds 0–9, k ∈ {1, 3, 5, 9}, ties averaged, Friedman / Nemenyi / Wilcoxon–Holm",
            "`grid.seeds.main`",
        ],
        ["2.4", "Code availability", "on request", "public repository with DOI", "—"],
        [
            "Table 1",
            "m, |I|, |J|, |R|, |A|, |I₀| (1111)",
            "as printed",
            f"{equal} of {total} values unchanged; add target, unit, source and the 2111 columns",
            "`datasets.<name>.*` (Table R1)",
        ],
        row(
            "3.1",
            "Log–log slope of the ε-CIS fit time (Credit-Data)",
            "—",
            "scalability.ε-CIS.slope",
            "slope",
        ),
        [
            "3.1",
            "Lemma 1: π of the six objects, T1",
            "—",
            n.v("six_objects.pi.T1"),
            "`six_objects.pi.T1`",
        ],
        [
            "3.1",
            "Lemma 1: π of the six objects, T2",
            "—",
            n.v("six_objects.pi.T2"),
            "`six_objects.pi.T2`",
        ],
        row(
            "3.2",
            "Theorem 4: max |R| at p = 2 where q < 3",
            "≤ 2",
            "small_spread.q_below_3.max_R",
            "int",
        ),
        row(
            "3.2",
            "Theorem 4: max |C| at p = 2 where q < 3",
            "≤ 1",
            "small_spread.q_below_3.max_C",
            "int",
        ),
        row(
            "3.2",
            "Theorem 4: max |A| at p = 2 where q < 3",
            "—",
            "small_spread.q_below_3.max_A",
            "int",
        ),
        row(
            "4.2",
            "Median removed share, 1111, p = 2",
            f"{SUBMITTED_TEXT['removed_share_p2']}",
            "whole.D_1111.p2.median_removed_share",
            "share3",
        ),
        row(
            "4.2",
            "Median removed share, 1111, p = 10",
            f"{SUBMITTED_TEXT['removed_share_p10']}",
            "whole.D_1111.p10.median_removed_share",
            "share",
        ),
        row(
            "4.2",
            "Median removed share, 1111, p = 40",
            f"{SUBMITTED_TEXT['removed_share_p40']}",
            "whole.D_1111.p40.median_removed_share",
            "share",
        ),
        [
            "4.2",
            "Datasets with |R| ≤ 2 at p = 2",
            "Glass, Penguins, Arrhythmia, Heart, Hungarian, Irish, SA-Heart",
            n.v("whole.D_1111.p2.datasets_R_le_2"),
            "`whole.D_1111.p2.datasets_R_le_2`",
        ],
        ["4.2 (add)", "Trade-off over p", "—", "Table R6, Figure R1", "`tradeoff.*`"],
    ]
    for method, (ratio, below, lowest, share) in SUBMITTED_TABLE3.items():
        key = f"{k1}.{name_of(method)}"
        rows.append(row("Table 3 → R2", f"{method}: median ratio", f"{ratio:.3f}",
                        f"{key}.median_ratio"))  # fmt: skip
        rows.append(
            row("Table 3 → R2", f"{method}: ratio < 1", str(below), f"{key}.below_1", "int")
        )
        rows.append(row("Table 3 → R2", f"{method}: lowest", str(lowest), f"{key}.lowest", "int"))
        rows.append(row("Table 3 → R2", f"{method}: median share kept", f"{share:.2f}",
                        f"{key}.median_share_kept", "share"))  # fmt: skip
    rows += [
        row("Table 3 → R2 (add)", "D (2111): median ratio", "—", f"{k1}.D_2111.median_ratio"),
        row(
            "Table 3 → R2 (add)",
            "D (2111): median share kept",
            "—",
            f"{k1}.D_2111.median_share_kept",
            "share",
        ),
        row("Table 3 → R2 (add)", "D (1111): mean rank", "—", f"{k1}.D_1111.mean_rank", "rank"),
        row("Table 3 → R2 (add)", "D (2111): mean rank", "—", f"{k1}.D_2111.mean_rank", "rank"),
        row("4.3", "R as a training sample, median ratio", "1.463", f"{k1}.R_1111.median_ratio"),
        [
            "4.3",
            "Datasets with ≤ 10 random subsets as good as D (1111)",
            ", ".join(SHORT_NAMES[d] for d in SEEN_AT_SEED_0[1]) + " (seed 0)",
            n.v("random.groups.D_1111.median_le_10") + " (median over seeds)",
            "`random.groups.D_1111.median_le_10`",
        ],
        [
            "4.3",
            "Datasets with ≥ 93 random subsets as good as D (1111)",
            ", ".join(SHORT_NAMES[d] for d in SEEN_AT_SEED_0[0]) + " (seed 0)",
            n.v("random.groups.D_1111.median_ge_93") + " (median over seeds)",
            "`random.groups.D_1111.median_ge_93`",
        ],
        [
            "4.3 (add)",
            "The same for D (2111): ≥ 93 / ≤ 10",
            "—",
            n.v("random.groups.D_2111.median_ge_93")
            + " / "
            + n.v("random.groups.D_2111.median_le_10"),
            "`random.groups.D_2111.*`",
        ],
        row(
            "4.3",
            "D (whole dataset) predicting R / leave-one-out, median",
            f"{SUBMITTED_TEXT['in_sample_ratio']}",
            "in_sample.D_1111.average.median_ratio",
        ),
        row(
            "4.3 (check)",
            "The same with ties by index (submitted setting)",
            f"{SUBMITTED_TEXT['in_sample_ratio']}",
            "in_sample.D_1111.index.median_ratio",
        ),
        [
            "4.3 (add)",
            "k-NN with k = 3, 5, 9",
            "—",
            "Table R3",
            "`summary.k3.*`, `summary.k5.*`, `summary.k9.*`",
        ],
        ["4.3 (add)", "Per-dataset absolute MAE / RMSE", "—", "Table R4", "`per_dataset.*`"],
        ["4.3 (add)", "Run time and memory", "—", "Table R5, Figure R3", "`timing.*`"],
        [
            "Figure 2 → R2",
            "Per-dataset ratios",
            "1111 only, log scale",
            "D (1111), D (2111) and the eight baselines; mean over seeds",
            "figures/ratios.pdf",
        ],
        row(
            "5",
            "Cats: ratio of D (1111), ties by index → averaged",
            "biased (unquantified)",
            "cats_ties.median.average.ratio_D",
        ),
        row(
            "5",
            "Cats: MAE change of T from the index rule to averaging (%)",
            "—",
            "ties.Cats.mae_T_change_percent",
            "pct",
        ),
        pct("6", "Share kept by D (1111)", "about 70 %", f"{k1}.D_1111.median_share_kept"),
    ]
    lines += _table(["Where", "Quantity", "Old", "New", "numbers.json"], rows)
    lines += [
        (
            "Figure 1 (holding digraph), Table 2 (six objects), Sections 3.3 and 4.1 and the "
            "variant "
            "counts of Section 4.2 do not depend on the evaluation and are unchanged; with the "
            "divisor renamed p, ε = 925 g of the worked example is unchanged."
        ),
        "",
    ]
    return lines


def _reply(n: Values, material: Material) -> list[str]:
    k1 = "summary.k1"
    d2 = f"{k1}.D_2111"
    items = [
        (
            "Reviewer 1, 1 (A2, B2 in Table 3)",
            (
                f"D (2111) is in Tables R2/R3 (median ratio {n.r(f'{d2}.median_ratio')}, share "
                f"{n.r(f'{d2}.median_share_kept', 'share')}); the B2 variants 1211 and 2211 are "
                f"in Table "
                f"R6 and Figure R1 (p = 10: share "
                f"{n.r('tradeoff.D_1211.p10.median_share_kept', 'share')}, "
                f"ratio {n.r('tradeoff.D_1211.p10.k1.median_ratio')} for 1211)."
            ),
        ),
        (
            "Reviewer 1, 2 (statistics, seeds)",
            (
                f"10 × 10-fold cross-validation; Friedman p = "
                f"{n.r('friedman.k1.p_value', 'p')}, Nemenyi "
                f"CD {n.r('friedman.k1.critical_difference', 'rank')}; Holm-adjusted Wilcoxon "
                f"in Table R2; "
                "spread per dataset in Table S1."
            ),
        ),
        (
            "Reviewer 1, 3 (k-NN)",
            (
                f"Table R3: at k = 9, D (1111) {n.r('summary.k9.D_1111.median_ratio')}, D (2111) "
                f"{n.r('summary.k9.D_2111.median_ratio')}."
            ),
        ),
        (
            "Reviewer 1, 4 (CPU time)",
            (
                f"Table R5: per fold on Credit-Data, ε-CIS "
                f"{n.r('timing.Credit.eps_cis_cpu_s', 'sec')} s "
                f"CPU; DiscENN {n.r('timing.Credit.DiscENN_cpu_s', 'sec')} s; DROP3-RE "
                f"{n.r('timing.Credit.DROP3-RE_cpu_s', 'sec')} s; Contraceptive and "
                f"Hall-of-Fame in the "
                "same table."
            ),
        ),
        ("Reviewer 1, 5 (trade-off over k)", "Table R6 and Figure R1; Section 6 of this report."),
        ("Reviewer 1, 6 (novelty)", "Answered in the text; no result of this project."),
        (
            "Reviewer 1, technical issues (target, file, version)",
            (
                "Table R1 (target, unit, source) and DATASETS.md (file, version or access date, "
                "licence, preprocessing)."
            ),
        ),
        (
            "Reviewer 1, 7 / Reviewer 2, 10 / Reviewer 3, 21 (code and data)",
            (
                "Public repository with DOI; DATASETS.md (sources, licences, targets, "
                "preprocessing); "
                "every number from `eps-cis revision`."
            ),
        ),
        (
            "Reviewer 1, minor: abstract",
            (
                f"DiscENN {n.r(f'{k1}.DiscENN.median_ratio')} at "
                f"{n.pct(f'{k1}.DiscENN.median_share_kept')}."
            ),
        ),
        (
            "Reviewer 1, minor: Table 1 caption",
            "Table R1 states that |R|, |A|, |I₀| are computed on the whole dataset.",
        ),
        (
            "Reviewer 1, minor: name the datasets (Sect. 4.3)",
            f"≥ 93: {n.v('random.groups.D_1111.median_ge_93')} (1111, median over seeds).",
        ),
        (
            "Reviewer 1, minor / Reviewer 2, minor: ties",
            (
                f"Averaged by default; Cats: T's MAE changes by "
                f"{n.v('ties.Cats.mae_T_change_percent', 'pct')} % "
                f"(`ties.Cats.mae_T_change_percent`), "
                f"D's ratio {n.v('cats_ties.median.index.ratio_D')} → "
                f"{n.v('cats_ties.median.average.ratio_D')} (Table R8)."
            ),
        ),
        ("Reviewer 1, minor: Figure 2 names", "Figure R2 with the dataset names at 8 pt."),
        ("Reviewer 2, 8 (A2 in the benchmark)", "Tables R2, R3; Figure R2."),
        (
            "Reviewer 2, 9 (dispersion, tests)",
            "Tables S1 (IQR, t-interval), R2 (Friedman, Nemenyi, Holm).",
        ),
        ("Reviewer 2, 11 (run times)", "Table R5 (16 datasets), R5 (continued), Figure R3."),
        ("Reviewer 2, 12 (seeds, k)", "Seeds 0–9; k ∈ {1, 3, 5, 9} (Tables R2, R3)."),
        (
            "Reviewer 2, 13 (random subsets; does A2 change it)",
            (
                f"≥ 93 with 1111: {n.v('random.groups.D_1111.median_ge_93')}; with 2111: "
                f"{n.v('random.groups.D_2111.median_ge_93')}; share kept and MAE per target "
                f"decile in "
                "Table S5 and Figures R4, R5."
            ),
        ),
        (
            "Reviewer 2, minor: Cats |I|",
            "|I| and |J| exclude the target; J includes the class (Table R1).",
        ),
        ("Reviewer 2, minor: data statement", "DATASETS.md and the text of Section 2.4."),
        (
            "Reviewer 3, 14 (Lemma 1, Theorem 4)",
            (
                f"π under T1: {n.v('six_objects.pi.T1')}; under T2: {n.v('six_objects.pi.T2')}; "
                f"at p = 2 with q < 3: |A| ≤ {n.v('small_spread.q_below_3.max_A', 'int')}, |C| ≤ "
                f"{n.v('small_spread.q_below_3.max_C', 'int')} (Table R7)."
            ),
        ),
        ("Reviewer 3, 15 (A2)", "Tables R2, R3."),
        ("Reviewer 3, 16 (seeds, intervals, tests)", "Tables S1, R2, R3."),
        ("Reviewer 3, 17 (absolute errors, random)", "Tables R4, S2."),
        (
            "Reviewer 3, 18 (fold-wise, class label)",
            (
                "Fold-wise fitting is tested; without the class label: Table R9 (a), D (1111) "
                f"{n.r('ablation.no_class.k1.D_1111.median_ratio_without_class')}."
            ),
        ),
        (
            "Reviewer 3, 19 (time, memory, scalability)",
            f"Table R5; slope {n.r('scalability.ε-CIS.slope', 'slope')} (Figure R3).",
        ),
        (
            "Reviewer 3, 20 (baselines [19], [20])",
            (
                f"[19] CRDISA, the eighth baseline: median ratio "
                f"{n.r('summary.k1.CRDISA.median_ratio')} at share "
                f"{n.r('summary.k1.CRDISA.median_share_kept', 'share')} (Tables R2, R3, R5). "
                "[20] SBNNR: not a subset selection (features, weights, k, GAN and DNN "
                "together); no settings or code published (Section 7)."
            ),
        ),
        (
            "Reviewer 3, 22 (degenerate cases)",
            (
                f"Handled and tested; {n.r('fallbacks.total_folds', 'int')} fallback folds (Table "
                f"R10)."
            ),
        ),
        ("Reviewer 3, minor: k vs k", "The divisor is p."),
        (
            "Reviewer 3, minor: decrement",
            (
                f"Table R9 (b): share kept "
                f"{n.v('ablation.decrement.k1.D_1111.median_share_definition', 'share')}"
                f" → {n.v('ablation.decrement.k1.D_1111.median_share_experimental', 'share')}."
            ),
        ),
        (
            "Reviewer 3, minor: statements about R",
            f"R's median ratio {n.r(f'{k1}.R_1111.median_ratio')} in these experiments.",
        ),
        (
            "Reviewer 3, minor: Gower",
            (
                f"Same R and D on {n.v('gower.identical_datasets', 'int')} of "
                f"{n.v('gower.datasets', 'int')} datasets (Table S4)."
            ),
        ),
    ]
    return [
        "## 9. Results for the reply letter",
        "",
        *_table(["Reviewer item", "Result to quote"], [list(item) for item in items]),
    ]


def _files(out: Path) -> list[str]:
    lines = ["## 10. Files", ""]
    for folder in ("tables", "figures", "data"):
        path = out / folder
        if path.is_dir():
            names = sorted(p.name for p in path.iterdir() if p.is_file())
            lines.append(f"* `{folder}/`: " + ", ".join(names))
    lines += ["* `numbers.json`, `provenance.json`, `logs/`, `timing/`, `cache/`", ""]
    return lines


def report_text(
    out: Path,
    material: Material,
    built: Built,
    provenance: Provenance,
    settings: RevisionSettings,
    times: Mapping[str, Any] | None = None,
) -> str:
    """The text of REVISION_REPORT.md."""
    n = Values(built.numbers)
    legacy_ok, legacy_rows = legacy_check(n)
    table1 = table1_check(n)
    found = times if times is not None else run_times(out)
    sections: list[Callable[[], list[str]]] = [
        lambda: _summary(material, built, n, found),
        _changes,
        lambda: _commands(settings),
        lambda: _key_results(n, built),
        lambda: _evidence(n, material, built),
        lambda: _reach(built, n),
        lambda: _deviations(material, n, legacy_ok),
        lambda: _guide(n, legacy_rows, table1),
        lambda: _reply(n, material),
        lambda: _files(out),
    ]
    lines = [
        "# ε-CIS — revision report",
        "",
        (
            "Generated by `eps-cis revision`; never edited by hand. Every value is given with its "
            "name in `numbers.json`; the tables and figures are in `tables/` and `figures/`."
        ),
        "",
        "Provenance: commit `"
        + str(provenance.as_dict().get("git_commit", ""))
        + "`, command `"
        + settings.command
        + "`.",
        "",
    ]
    for section in sections:
        lines += section()
    return "\n".join(lines).rstrip() + "\n"


def write_report(
    out: Path, material: Material, built: Built, provenance: Provenance, settings: RevisionSettings
) -> Path:
    """Write ``REVISION_REPORT.md``."""
    path = out / "REVISION_REPORT.md"
    text = markdown_header(provenance) + report_text(out, material, built, provenance, settings)
    path.write_text(text, encoding="utf-8", newline="\n")
    return path


__all__ = [
    "SUBMITTED_TABLE1",
    "SUBMITTED_TABLE3",
    "SUBMITTED_TEXT",
    "Values",
    "legacy_check",
    "report_text",
    "run_times",
    "table1_check",
    "write_report",
]
