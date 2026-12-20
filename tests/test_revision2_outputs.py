"""The tables, figures, supplement and report of the second round (ADR-040)."""

from __future__ import annotations

import csv
import fnmatch
import io
import json
import re
import shutil
from pathlib import Path

import numpy as np
import pytest

from eps_cis.services.revision.grid import NEIGHBOURS
from eps_cis.services.revision.material import SHORT_NAMES
from eps_cis.services.revision2 import figure, layout
from eps_cis.services.revision2.classes import CLASSES, FLAGGED, provenance_rows
from eps_cis.services.revision2.driver import Revision2Settings, run_revision2
from eps_cis.services.revision2.evidence import Evidence, eta_squared, gather
from eps_cis.services.revision2.outputs import MANIFEST, Results, build, run_times
from eps_cis.services.revision2.report import Filler, covered, report_markdown, wrapped
from eps_cis.services.revision2.sheets import (
    Sheet,
    interval,
    latex_text,
    number,
    p_value,
    percent,
    sheet_latex,
    sheet_markdown,
    significant,
)

from .conftest import ROOT

ROUND1 = ROOT / "exports" / "revision"
ROUND2 = ROOT / "exports" / "revision2"
SUBSET = ("auto-mpg-origin-392", "cats-144", "automobile-159", "glass-214", "penguins-333",
          "heart-disease-hungarian-261")  # fmt: skip
"""Datasets whose round-1 cells are in the repository."""


@pytest.fixture(scope="module")
def evidence() -> Evidence:
    return gather(
        Revision2Settings(output=ROUND2, source=ROUND1, datasets=SUBSET, parts="outputs", root=ROOT)
    )


@pytest.fixture(scope="module")
def results(evidence: Evidence) -> Results:
    return build(evidence)


@pytest.fixture(scope="module")
def numbers() -> dict:
    return json.loads((ROUND2 / "numbers.json").read_text("utf-8"))["numbers"]


def test_every_table_is_built(results: Results):
    tables = results.numbers["supplement.tables"]
    assert list(tables.values()) == [f"S{i + 1}" for i in range(len(tables))]
    for sheet in [*results.supplement.values(), *results.paper.values()]:
        if sheet.key != "table_cost":  # its three datasets are not in the subset
            assert sheet.rows, sheet.key
            assert sheet.data, sheet.key
        assert all(len(row) == len(sheet.head) for row in sheet.rows), sheet.key
        assert all(len(row) == len(sheet.data_head) for row in sheet.data), sheet.key
        width = layout.table_width(sheet)
        assert width <= (layout.LANDSCAPE if sheet.landscape else layout.PORTRAIT), sheet.key
        assert sheet_latex(sheet).count("\\begin{") == sheet_latex(sheet).count("\\end{")


def test_the_dataset_table_holds_the_numbers_of_round_1(evidence: Evidence, results: Results):
    """The supplement's ratios and shares are the per-dataset means of exports/revision/."""
    for row in results.supplement["s_datasets_k1"].data:
        name, _, sample, k = row[:4]
        assert k == 1
        position = evidence.ids.index(next(d for d in evidence.ids if evidence.short(d) == name))
        assert row[9] == evidence.mean_over_seeds(sample)[position]
        low, mid, high = row[11], row[10], row[12]
        assert low <= mid <= high
        if sample == "T":
            assert (low, mid, high, row[9]) == (1, 1, 1, 1)


def test_the_intervals_hold_the_means(results: Results):
    for k in NEIGHBOURS:
        for row in results.supplement[f"s_intervals_k{k}"].data:
            mean, low, high, naive_low, naive_high = row[5:10]
            assert low <= naive_low <= mean <= naive_high <= high
            assert (low < naive_low) == (naive_low < naive_high)  # equal errors have no width


def test_the_fallback_folds_of_crdisa(evidence: Evidence, results: Results):
    found = {(row[1], row[2]): row[3] for row in results.supplement["s_fallbacks"].data}
    assert found[("Penguins", "CRDISA")] == 14
    assert sum(n for (name, _), n in found.items() if name == "Glass") == 400
    assert results.numbers["fallback.samples"][0].startswith("Glass: R 1211")
    ways = {(row[0], row[1]): row[2] for row in results.supplement["s_fallback_ratio"].data}
    assert len(set(ways.values())) > 4  # the three treatments differ


def test_the_figure_has_the_size_of_a_column(evidence: Evidence):
    for whiskers in (False, True):
        drawn = figure.figure1(evidence, whiskers=whiskers)
        width, height = drawn.get_size_inches() * 2.54
        assert width == pytest.approx(7.5)
        assert height <= 8
        sizes = {text.get_fontsize() for text in drawn.findobj(match=figure.mpl.text.Text)
                 if text.get_text()}  # fmt: skip
        assert min(sizes) >= 8
        figure.plt.close(drawn)


def test_the_outputs_are_written(tmp_path: Path):
    """The whole part on a few datasets: files, provenance, no report without all datasets."""
    chosen = SUBSET[1:5]
    for stage in ("main", "no-class"):
        for d in chosen:
            shutil.copytree(ROUND2 / "cache" / stage / d, tmp_path / "cache" / stage / d)
    shutil.copytree(ROUND2 / "cache" / "theory", tmp_path / "cache" / "theory")
    shutil.copytree(ROUND2 / "timing", tmp_path / "timing")
    (tmp_path / MANIFEST).write_text("", encoding="utf-8")
    lines: list[str] = []
    run_revision2(
        Revision2Settings(output=tmp_path, source=ROUND1, datasets=chosen, parts="outputs",
                          command="eps-cis revision2 --parts outputs", root=ROOT), lines.append
    )  # fmt: skip
    assert any("report: skipped" in line for line in lines)
    assert any("outputs:" in line for line in lines)
    for name in ("figure1.png", "figure1.pdf", "figure1_ci.png", "figure1_ci.pdf"):
        assert (tmp_path / "figures" / name).stat().st_size > 5000
    written = (tmp_path / "tables" / "s_pairs.csv").read_text("utf-8-sig")
    assert "# generated by: eps-cis revision2 --parts outputs" in written
    body = "".join(line for line in io.StringIO(written) if not line.startswith("#"))
    assert len(list(csv.DictReader(io.StringIO(body)))) == 4 * 18
    document = json.loads((tmp_path / "numbers.json").read_text("utf-8"))
    assert document["generated_by"]["settings"]["bootstrap"]["resamples"] == 10_000
    assert document["generated_by"]["settings"]["seeds"]["main"] == list(range(10))
    supplement = (tmp_path / "SUPPLEMENT.md").read_text("utf-8")
    assert supplement.index("**Table S1. ") < supplement.index("**Table S2. ")
    assert (tmp_path / "SUPPLEMENT.tex").read_text("utf-8").rstrip().endswith("\\end{document}")


# ---------------------------------------------------------------------- the committed results


def test_the_values_confirmed_for_the_reply(numbers: dict):
    """χ² of round 1 in its three forms, the ties, and two signed-rank tests."""
    assert f"{numbers['friedman.k1.chi2']:.2f}" == "54.82"
    assert f"{numbers['friedman.k1.chi2_uncorrected']:.2f}" == "54.78"
    assert f"{numbers['friedman.k1.chi2_printed_ranks']:.2f}" == "54.89"
    assert len(numbers["friedman.k1.ties"]) == 3
    assert f"{numbers['friedman.k1.cd']:.2f}" == "3.77"
    assert f"{numbers['pair.k1.D_1111__vs__DROP2-RT.p']:.4f}" == "0.3755"
    assert numbers["pair.k1.D_1111__vs__DROP2-RT.lower"] == 11
    assert f"{numbers['pair.k1.D_1111__vs__DROP3-RT.p']:.4f}" == "0.4037"
    assert numbers["round1.differences"] == []
    assert numbers["theory.violations"] == 0
    assert numbers["theory.idle_in_l_under_C1"] == 0


def test_the_committed_report_follows_from_the_numbers(numbers: dict):
    text = (ROUND2 / "REVISION2_REPORT.md").read_text("utf-8")
    report = report_markdown(numbers)
    assert report is not None
    assert text.endswith(report)
    assert "equivalent" not in report.replace("not equivalent", "").lower()


def test_every_name_in_the_report_exists(numbers: dict):
    """A name in code font is an entry of numbers.json, a file, or a command."""
    report = report_markdown(numbers)
    assert report is not None
    files = [p.relative_to(ROUND2).as_posix() for p in ROUND2.rglob("*") if p.is_file()]
    files += [p.name for p in ROOT.iterdir()]
    for name in set(re.findall(r"`([^`]+)`", report)):
        if name.startswith("eps-cis ") or name.endswith("/") or name in {"*", "numbers.json"}:
            continue
        if name in {"figures/figure1", "figures/figure1_ci", "tables/table_cost"}:
            name += ".*"
        if name in {"figure1", "figure1_ci"}:
            continue
        assert fnmatch.filter([*numbers, *files], name), name


def test_the_words_of_the_report_hold(numbers: dict):
    """What the report says in words, without quoting a number."""
    say = Filler(numbers)
    weak = ["Auto-MPG", "Automobile", "Hall-of-Fame", "Penguins"]
    assert say("{x random_bad_1111}") == "Auto-MPG, Automobile, Hall-of-Fame and Penguins"
    for d in weak:
        assert numbers[f"dataset.k1.{d}.D_1111.random_median"] == 100
        assert numbers[f"quota.{d}.1111.q20.random_median"] == 100
    assert say("{x better_k3_1111} {x better_k5_1111} {x better_k9_1111}") == "CRDISA CRDISA CRDISA"
    three = {"RegENN", "DROP2-RE", "DROP3-RE"}
    assert set(say._significant(5, "1111", worse=True)) == three | {"T"}
    assert set(say._significant(9, "1111", worse=True)) == three | {"RegCNN", "T"}
    first = [name for name in numbers if name.startswith("pair.k1.") and name.endswith("icant")]
    assert [name for name in first if numbers[name]] == ["pair.k1.D_2111__vs__DiscENN.significant"]
    assert numbers["pair.k1.D_2111__vs__DiscENN.hodges_lehmann"] > 0
    assert numbers["pair.inexact"] == []
    for k in NEIGHBOURS:
        assert numbers[f"friedman.k{k}.p"] < 0.001
        assert numbers[f"friedman.k{k}.F_p"] < 0.001
        raised = ["College", "German"] if k == 9 else ["College"]
        assert numbers[f"class.k{k}.removal_raises_mae_of_T"] == raised
        for scenario in ("4_named", "8_flagged", "all_16"):
            assert numbers[f"no_class.{scenario}.k{k}.p"] < 0.001
        for way in ("folds_left_out", "mean_target_predicts"):
            for name, value in numbers.items():
                if match := re.fullmatch(rf"empty_sample\.{way}\.k{k}\.(p_holm|rank)\.(.+)", name):
                    kind, rest = match.groups()
                    old = f"friedman.k{k}.rank.{rest}"
                    if kind == "p_holm":
                        old = f"pair.k{k}.{rest}.p_holm"
                    assert value == numbers[old]
            assert numbers[f"empty_sample.{way}.k{k}.chi2"] == numbers[f"friedman.k{k}.chi2"]
    for scenario in ("4_named", "8_flagged"):
        assert not [c for c in numbers[f"no_class.{scenario}.changed_tests"] if "k = 1:" in c]
    fifth = [c for c in numbers["no_class.8_flagged.changed_tests"] if "k = 5: D (1111)" in c]
    assert [re.findall(r"vs (\S+),", c)[0] for c in fifth] == ["DROP2-RE", "DROP3-RE"]
    assert all("no longer significant" in c for c in fifth)
    for sample in ("RegENN", "RegCNN", "DiscENN"):
        assert numbers[f"scaling.{sample}.selection.peak_mb_4037"] < 1
    for name in ("DROP2-RE", "DROP3-RE", "DROP2-RT", "DROP3-RT"):
        assert abs(numbers[f"scaling.{name}.selection.peak_mb_4037"] - 67) < 1
    largest = ["College", "Contraceptive", "Credit", "German", "Hall-of-Fame"]
    assert set(largest) <= set(say("{x fastest_selection}").replace(" and ", ", ").split(", "))
    assert numbers["across.k1.DiscENN.median_ratio"] == min(
        v for name, v in numbers.items() if re.fullmatch(r"across\.k1\..+\.median_ratio", name)
    )
    assert not any(
        v for name, v in numbers.items() if re.fullmatch(r"idle\.total\.\d+\.removed", name)
    )
    assert min(v for name, v in numbers.items() if name.endswith(".lowest_counter")) == 1
    harm = {
        (d, code, q): numbers[f"quota.{d}.{code}.{q}.k1.ratio"]
        - numbers[f"quota.{d}.{code}.plain.k1.ratio"]
        for d in SHORT_NAMES.values()
        for code in ("1111", "2111")
        for q in ("q10", "q20")
    }
    assert max(harm, key=lambda key: harm[key]) == ("Irish", "2111", "q20")
    assert not [n for n in numbers if re.match(r"quota\.k1\..*significant", n) and numbers[n]]


def test_the_coverage_table_has_every_point_in_order():
    assert [name.split(" ")[0].rstrip(",") for name in covered()] == [
        "R1.1–R1.6", "R1.7", "R1.a", "R1.b", "R1.c", "R1.d", "R1.e", "R1.f", "R1.g",
        "R2.8–R2.13", "R2.new", "R2.14", "R2.refs",
        "R3.15", "R3.17", "R3.18", "R3.19", "R3.20", "R3.new-a", "R3.new-b", "R3.new-c",
        "R3.24", "R3.25", "R3.26", "R3.27", "R3.28", "R3.29", "R3.30", "R3.31", "R3.title",
    ]  # fmt: skip


def test_the_report_needs_the_whole_design(numbers: dict):
    assert report_markdown({**numbers, "design.seeds": 3}) is None
    assert report_markdown({k: v for k, v in numbers.items() if "runs." not in k}) is None


def test_the_text_is_wrapped():
    text = "* one\n  two\n\n| a |\n|---|\n\n1. " + "word " * 30 + "\n"
    shown = wrapped(text).splitlines()
    assert shown[:5] == ["* one two", "", "| a |", "|---|", ""]
    assert shown[6].startswith("   word")


def test_the_run_times_come_from_the_log(tmp_path: Path):
    log = tmp_path / "revision2.log"
    log.write_text(
        "2026 start: eps-cis revision2 -j 4 · parts replay, theory\n"
        "2026 jobs: 12 to run, 0 saved · 4 workers · round-1 code abc\n"
        "2026 jobs: done in 2.5 min\n"
        "2026 start: eps-cis revision2 · parts memory\n"
        "2026 jobs: 0 to run, 12 saved · 2 workers · round-1 code abc\n"
        "2026 jobs: done in 0.1 min\n"
        "2026 memory: the selection alone in 90 s\n",
        encoding="utf-8",
    )
    assert run_times(log) == {
        "runs.jobs.command": "eps-cis revision2 -j 4",
        "runs.jobs.count": 12,
        "runs.jobs.workers": 4,
        "runs.jobs.minutes": 2.5,
        "runs.memory.command": "eps-cis revision2",
        "runs.memory.minutes": 1.5,
    }
    assert run_times(tmp_path / "none.log") == {}


def test_every_table_and_figure_is_committed(numbers: dict):
    for key in [*numbers["supplement.tables"], "table2", "table_cost"]:
        for suffix in ("csv", "md", "tex"):
            assert (ROUND2 / "tables" / f"{key}.{suffix}").is_file()


def test_the_class_columns_are_documented():
    """DATASETS.md shows the same provenance as the supplement."""
    text = (ROOT / "DATASETS.md").read_text("utf-8")
    for row in provenance_rows(SHORT_NAMES):
        assert row in text
    assert set(CLASSES) == set(SHORT_NAMES)
    assert len(FLAGGED) == 8


# ---------------------------------------------------------------------- the cells of a table


def test_shown_values():
    assert number(-0.0001, 3) == "0.000"
    assert number(-1.5, 1) == "−1.5"
    assert number(None, 2) == number(float("nan"), 2) == "—"
    assert significant(1234.5) == "1234"
    assert significant(0.0012345) == "0.001234"
    assert significant(0.0) == "0"
    assert p_value(0.0004) == "< 0.001"
    assert p_value(0.0312, mark=True) == "0.031*"
    assert p_value(0.5, mark=True) == "0.500"
    assert interval(0.98765, 1.0341) == "[0.988, 1.034]"
    assert percent(0.125) == "12 %"


def test_a_sheet_in_both_formats():
    sheet = Sheet(
        "a_key", "A caption with ε ≤ 1 & more", ["Name", "x | y"], ["name", "x"], paper=True
    )
    sheet.add(["a*", "1"], ["a", 1.0])
    sheet.group()
    sheet.add(["b", "−2"], ["b", -2.0])
    text = sheet_markdown(sheet)
    assert "| Name | x \\| y |" in text
    assert "| a\\* | 1 |" in text
    latex = sheet_latex(sheet)
    assert "$\\varepsilon$ $\\leq$ 1 \\& more" in latex
    assert latex.count("\\midrule") == 2
    with pytest.raises(ValueError, match="a_key"):
        sheet.add(["only one"], ["a", 1])
    assert latex_text("D ∖ R — 5 %") == "D $\\setminus$ R --- 5 \\%"


def test_eta_squared():
    y = np.array([1.0, 1.0, 3.0, 3.0])
    assert eta_squared(y, np.array([1, 1, 2, 2])) == pytest.approx(1.0)
    assert eta_squared(y, np.array([1, 2, 1, 2])) == pytest.approx(0.0)
