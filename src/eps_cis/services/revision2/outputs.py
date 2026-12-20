"""The outputs of ``eps-cis revision2`` in ``exports/revision2/`` (ADR-040).

Layout::

    exports/revision2/
      REVISION2_REPORT.md     what was added, the results, the coverage table, the manuscript guide
      SUPPLEMENT.md, .tex     the numbered tables S1, S2, … with an introduction
      numbers.json            every number the paper or the reply may quote, by name
      provenance.json         the command, commit, source fingerprint, versions, settings, seeds
      round1_files.sha256     the SHA-256 of every file of exports/revision and exports/article
      tables/                 every table: CSV (exact), Markdown, LaTeX
      figures/                Figure 1 in two versions: PNG (600 dpi) and PDF
      cache/, timing/, logs/  the replayed cells, the checks, the memory measurement
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from eps_cis.config import ExperimentConfig
from eps_cis.services.revision.grid import NEIGHBOURS, STAGES
from eps_cis.services.revision.provenance import (
    Provenance,
    collect,
    latex_header,
    markdown_header,
)
from eps_cis.services.revision2 import figure, intervals, theory
from eps_cis.services.revision2.cost_tables import (
    Costs,
    cost_sheets,
    paper_cost_table,
    scaling_sheet,
)
from eps_cis.services.revision2.driver import REPLAYED, Revision2Settings
from eps_cis.services.revision2.evidence import Evidence, gather, run_tests
from eps_cis.services.revision2.failure_tables import (
    condition_sheet,
    failure_sheet,
    idle_sheet,
    quota_sheets,
    thinned_sheet,
    ties_sheet,
)
from eps_cis.services.revision2.layout import LANDSCAPE, place
from eps_cis.services.revision2.quota import QUOTAS
from eps_cis.services.revision2.replay import CODES, P
from eps_cis.services.revision2.report import report_markdown
from eps_cis.services.revision2.scenario_tables import (
    class_effect_sheet,
    class_scenarios,
    class_sheet,
    fallback_scenarios,
    fallback_sheet,
    scenario_sheets,
)
from eps_cis.services.revision2.sheets import Sheet, write_sheet
from eps_cis.services.revision2.stat_tables import (
    Numbers,
    across_sheet,
    dataset_sheets,
    direction_sheet,
    friedman_sheets,
    interval_sheets,
    main_table,
    pair_sheet,
    round1_differences,
)
from eps_cis.services.revision2.supplement import (
    number_tables,
    supplement_latex,
    supplement_markdown,
)

MANIFEST = "round1_files.sha256"
"""The hashes of the first round's files, recorded before this round."""


@dataclass
class Results:
    """Every table and number of the second round."""

    supplement: dict[str, Sheet]
    paper: dict[str, Sheet]
    numbers: Numbers


def build(ev: Evidence) -> Results:
    """Compute every table."""
    numbers: Numbers = {
        "design.datasets": len(ev.ids),
        "design.seeds": len(ev.material.seeds["main"]),
        "design.largest": max(info.m for info in ev.material.datasets),
    }
    tests = {k: run_tests(ev.ratios(k)) for k in NEIGHBOURS}
    costs = Costs(ev)
    crdisa, fallbacks = fallback_scenarios(ev, tests, numbers)
    supplement = [
        *dataset_sheets(ev, numbers),
        *interval_sheets(ev, numbers),
        direction_sheet(ev, numbers),
        across_sheet(ev, numbers),
        *friedman_sheets(ev, tests, numbers),
        pair_sheet(ev, tests, numbers),
        class_sheet(ev, numbers),
        class_effect_sheet(ev, numbers),
        *scenario_sheets(
            "s_class",
            "The comparison with the class removed from some datasets",
            class_scenarios(ev, tests),
            numbers,
            "no_class",
        ),
        fallback_sheet(ev, numbers),
        crdisa,
        *scenario_sheets(
            "s_fallback",
            "The comparison under three treatments of an empty training sample",
            fallbacks,
            numbers,
            "empty_sample",
        ),
        *cost_sheets(ev, costs, numbers),
        scaling_sheet(ev, numbers),
        ties_sheet(ev, numbers),
        condition_sheet(ev, numbers),
        idle_sheet(ev, numbers),
        thinned_sheet(ev, numbers),
        failure_sheet(ev, numbers),
        *quota_sheets(ev, numbers),
    ]
    paper = [main_table(ev, tests, numbers), paper_cost_table(ev, costs, numbers)]
    found = Results(
        {sheet.key: sheet for sheet in supplement}, {sheet.key: sheet for sheet in paper}, numbers
    )
    numbers["supplement.tables"] = number_tables(found.supplement)
    widths = {sheet.key: place(sheet) for sheet in [*supplement, *paper]}
    numbers["supplement.widest_cm"] = max(widths[key] for key in found.supplement)
    numbers["supplement.landscape"] = [
        sheet.number.removeprefix("Table ") for sheet in supplement if sheet.landscape
    ]
    for key in found.paper:
        numbers[f"{key}.width_cm"] = widths[key]
    if numbers["supplement.widest_cm"] > LANDSCAPE:
        wide = [key for key in found.supplement if widths[key] > LANDSCAPE]
        raise ValueError(f"tables wider than a landscape page: {wide}")
    numbers["round1.differences"] = [
        {"name": name, "old": old, "new": new} for name, old, new in round1_differences(ev, tests)
    ]
    numbers["replay.values_compared"] = sum(
        int(cell["compared"]) for stage in ev.replayed.values() for cells in stage.values()
        for cell in cells
    )  # fmt: skip
    numbers["theory.example"] = theory.worked_example()
    numbers["figure1.points_outside_the_whisker"] = [
        ev.short(d)
        for d, value in zip(ev.ids, ev.mean_over_seeds("D (1111)"), strict=True)
        for ci in [ev.ratio_interval(d, "D (1111)", 1)]
        if not ci.low <= value <= ci.high
    ]
    return found


def check_manifest(path: Path, root: Path) -> dict[str, Any]:
    """Compare the files of round 1 with the hashes recorded before this round."""
    changed, missing, checked = [], [], 0
    for line in path.read_text(encoding="utf-8").splitlines():
        digest, _, name = line.partition("  ")
        file = root / name
        if not file.is_file():
            missing.append(name)
            continue
        checked += 1
        if hashlib.sha256(file.read_bytes()).hexdigest() != digest:
            changed.append(name)
    return {"files": checked, "changed": changed, "missing": missing}


def run_times(path: Path) -> Numbers:
    """The command and the time of the long parts: the longest run of each in the log."""
    found: Numbers = {}
    command, jobs, workers = "", 0, 0
    for line in path.read_text(encoding="utf-8").splitlines() if path.is_file() else []:
        if match := re.search(r" start: (.+?) · parts", line):
            command = match[1]
        elif match := re.search(r" jobs: (\d+) to run, .* · (\d+) workers", line):
            jobs, workers = int(match[1]), int(match[2])
        elif match := re.search(r" jobs: done in ([\d.]+) min", line):
            if jobs > found.get("runs.jobs.count", 0):
                found |= {
                    "runs.jobs.command": command,
                    "runs.jobs.count": jobs,
                    "runs.jobs.workers": workers,
                    "runs.jobs.minutes": float(match[1]),
                }
        elif match := re.search(r" memory: the selection alone in (\d+) s", line):
            minutes = int(match[1]) / 60
            if minutes > found.get("runs.memory.minutes", 0):
                found |= {"runs.memory.command": command, "runs.memory.minutes": minutes}
    return found


def provenance_of(settings: Revision2Settings, ev: Evidence) -> Provenance:
    """The provenance: the command, the code, the configuration, the settings, the seeds."""
    found = collect(settings.command, settings.root)
    return found.with_settings(
        configuration=ExperimentConfig().model_dump(mode="json"),
        stages={name: STAGES[name].settings() for name in REPLAYED},
        seeds=dict(ev.material.seeds),
        variants=list(CODES),
        p=P,
        neighbours=list(NEIGHBOURS),
        interval_level=intervals.LEVEL,
        bootstrap={"resamples": intervals.RESAMPLES, "seed": intervals.BOOTSTRAP_SEED},
        quotas=list(QUOTAS),
        theory={"samples": settings.samples, "seed": theory.SEED},
        datasets=ev.ids,
        round1_code_fingerprint=ev.code,
        machine=ev.material.machine,
    )


def _text(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")
    return path


def _json(path: Path, data: Mapping[str, Any]) -> Path:
    return _text(path, json.dumps(data, ensure_ascii=False, indent=1) + "\n")


def write_outputs(settings: Revision2Settings, log: Callable[[str], None]) -> None:
    """Write every output of the second round from the saved files."""
    out = settings.output
    ev = gather(settings)
    provenance = provenance_of(settings, ev)
    results = build(ev)
    numbers = results.numbers
    manifest = out / MANIFEST
    if manifest.is_file():
        checked = check_manifest(manifest, settings.root or Path.cwd())
        numbers |= {f"round1.unchanged.{name}": value for name, value in checked.items()}
    numbers |= run_times(out / "logs" / "revision2.log")
    written: list[Path] = []
    for sheet in [*results.supplement.values(), *results.paper.values()]:
        written += write_sheet(sheet, out / "tables", provenance)
    for key, whiskers in (("figure1", False), ("figure1_ci", True)):
        drawn = figure.figure1(ev, whiskers=whiskers)
        written += figure.save_figure(drawn, out / "figures", key, provenance)
    written += [
        _json(out / "numbers.json", {"generated_by": provenance.as_dict(), "numbers": numbers}),
        _json(out / "provenance.json", provenance.as_dict()),
        _text(
            out / "SUPPLEMENT.md",
            markdown_header(provenance) + supplement_markdown(ev, results.supplement),
        ),
        _text(
            out / "SUPPLEMENT.tex",
            latex_header(provenance) + supplement_latex(ev, results.supplement),
        ),
    ]
    report = report_markdown(numbers)
    if report is None:
        log("report: skipped, it needs all datasets and seeds")
    else:
        written.append(_text(out / "REVISION2_REPORT.md", markdown_header(provenance) + report))
    log(f"outputs: {len(written)} files, {len(numbers)} numbers → {out.as_posix()}")


__all__ = [
    "MANIFEST",
    "Results",
    "build",
    "check_manifest",
    "provenance_of",
    "run_times",
    "write_outputs",
]
