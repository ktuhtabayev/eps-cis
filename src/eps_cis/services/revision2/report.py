"""REVISION2_REPORT.md, written from ``numbers.json`` alone (ADR-040).

The words are in :mod:`~eps_cis.services.revision2.report_texts`. Every value they quote is looked
up by its name when the report is written, so the report cannot differ from ``numbers.json``; a test
writes it again from the committed numbers and compares.
"""

from __future__ import annotations

import re
import textwrap
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from eps_cis.services.revision2 import report_texts as texts
from eps_cis.services.revision2.figure import CAPTIONS
from eps_cis.services.revision2.sheets import number, p_value, percent, ratio

ALL_DATASETS, ALL_SEEDS = 16, 10
"""What the report needs: the whole design."""
BASELINES = (
    "RegENN",
    "RegCNN",
    "DiscENN",
    "DROP2-RE",
    "DROP3-RE",
    "DROP2-RT",
    "DROP3-RT",
    "CRDISA",
)
MARK = re.compile(r"\{(\w+) ([^{}]+)\}")
Numbers = Mapping[str, Any]


def _plain(value: Any) -> str:
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


FORMATS: Mapping[str, Callable[[Any], str]] = {
    "n": _plain,
    "r": ratio,
    "p": p_value,
    "s": percent,
    "s1": lambda v: f"{number(100 * v, 1)} %",
    "f0": lambda v: number(v, 0),
    "f1": lambda v: number(v, 1),
    "f2": lambda v: number(v, 2),
    "f3": lambda v: number(v, 3),
    "f4": lambda v: number(v, 4),
    "ms": lambda v: number(1000 * v, 1),
    "l": lambda v: _join(v),
    "thousands": lambda v: f"{v:,}",
}
"""The first word of a mark → how its value is shown."""


def _join(names: Sequence[str]) -> str:
    names = list(names)
    if not names:
        return "none"
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"


class Filler:
    """Replace the marks of a text by values.

    ``t`` gives the number of a table, ``ci`` the interval of a name, ``x`` a list or a phrase
    derived here from several numbers; the other words are the keys of :data:`FORMATS`.
    """

    def __init__(self, numbers: Numbers) -> None:
        """Derive the lists and phrases that the texts use."""
        self.numbers: dict[str, Any] = dict(numbers)
        self.datasets = [
            key.split(".")[1]
            for key in numbers
            if key.startswith("class.") and key.endswith(".eta2")
        ]
        self.numbers.update(self._derived())
        self.phrases = self._phrases()

    def __call__(self, text: str) -> str:
        """The text with every mark replaced."""
        return MARK.sub(self._mark, text)

    def _mark(self, match: re.Match[str]) -> str:
        kind, name = match.groups()
        if kind == "t":
            return f"Table {self.numbers['supplement.tables'][name]}"
        if kind == "x":
            return self.phrases[name]
        if kind == "ci":
            low, high = self.numbers[f"{name}.ci_low"], self.numbers[f"{name}.ci_high"]
            return f"[{ratio(low)}, {ratio(high)}]"
        return FORMATS[kind](self.numbers[name])

    def _where(self, test: Callable[[str], bool]) -> list[str]:
        return [d for d in self.datasets if test(d)]

    def _side(self, sample: str, *, above: bool) -> str:
        """The datasets whose corrected interval of the MAE difference to T avoids 0 (k = 1)."""
        n = self.numbers
        name = "folds.k1.{}." + sample + ".difference.ci_{}"
        if above:
            return _join(self._where(lambda d: n[name.format(d, "low")] > 0))
        return _join(self._where(lambda d: n[name.format(d, "high")] < 0))

    def _significant(self, k: int, code: str, *, worse: bool) -> list[str]:
        """The samples that D differs from significantly, after Holm's correction."""
        n, start = self.numbers, f"pair.k{k}.D_{code}__vs__"
        found = []
        for key in n:
            if key.startswith(start) and key.endswith(".significant") and n[key]:
                rival = key.removeprefix(start).removesuffix(".significant")
                if (n[f"{start}{rival}.hodges_lehmann"] > 0) == worse:
                    found.append(rival.replace("_", "-"))
        return found

    def _closest(self) -> tuple[float, str]:
        """The smallest Holm-adjusted p of D of 1111 with one neighbour, and its rival."""
        start, end = "pair.k1.D_1111__vs__", ".p_holm"
        return min(
            (value, key.removeprefix(start).removesuffix(end).replace("_", "-"))
            for key, value in self.numbers.items()
            if key.startswith(start) and key.endswith(end)
        )

    def _derived(self) -> dict[str, Any]:
        """Values that a text quotes and that summarise several numbers."""
        n = self.numbers
        often = ("Cats", "Irish", "Contraceptive")
        return {
            "derived.k1_1111_smallest_p": self._closest()[0],
            "derived.quota_k1_smallest_p": min(
                v for key, v in n.items() if re.fullmatch(r"quota\.k1\.\d+\.q\d+\.p_holm", key)
            ),
            "derived.ties_k1_elsewhere": max(
                n[f"ties.{d}.T.k1.share"] for d in self.datasets if d not in often
            ),
            "derived.tables": len(n["supplement.tables"]),
        }

    def _deciles(self, dataset: str, first: int, last: int) -> list[float]:
        return list(self.numbers[f"failure.{dataset}.1111.share_by_decile"][first - 1 : last])

    def _phrases(self) -> dict[str, str]:
        n = self.numbers

        def selection(d: str, sample: str) -> float:
            return float(n[f"cost.{d}.{sample}.selection.wall_s"])

        def random(d: str) -> float:
            return float(n[f"dataset.k1.{d}.D_1111.random_median"])

        def shares(dataset: str, first: int, last: int) -> str:
            return _join([percent(v) for v in self._deciles(dataset, first, last)])

        def spread(dataset: str, first: int, last: int) -> str:
            found = self._deciles(dataset, first, last)
            return f"{number(100 * min(found), 0)}–{percent(max(found))}"

        weak = self._where(lambda d: random(d) >= 93)
        outside = n["figure1.points_outside_the_whisker"]
        example = n["theory.example"]
        found = {
            "below_k1_1111": self._side("D_1111", above=False),
            "above_k1_1111": self._side("D_1111", above=True),
            "above_k1_2111": self._side("D_2111", above=True),
            "random_bad_1111": _join(weak),
            "random_good_1111": _join(self._where(lambda d: random(d) <= 10)),
            "fastest_selection": _join(
                self._where(
                    lambda d: selection(d, "D_1111") < min(selection(d, b) for b in BASELINES)
                )
            ),
            "changes_8": "; ".join(n["no_class.8_flagged.changed_tests"]),
            "changes_4": "; ".join(n["no_class.4_named.changed_tests"]),
            "flagged_list": _join(n["class.flagged"]),
            "ties_k1": "; ".join(
                f"{name} ({', '.join(found)})" for name, found in n["friedman.k1.ties"].items()
            ),
            "example_C1": _removed(example["1111"]["R"]),
            "example_C2": _removed(example["1121"]["R"]),
            "deciles_hall": shares("Hall-of-Fame", 7, 10),
            "deciles_auto": shares("Automobile", 8, 10),
            "deciles_penguins": shares("Penguins", 7, 8),
            "range_hall": spread("Hall-of-Fame", 7, 10),
            "range_auto": spread("Automobile", 8, 10),
            "gaps_weak": _join([f"{number(n[f'thinned.{d}.1111.gap'], 1)} ({d})" for d in weak]),
            "k1_1111_closest": self._closest()[1],
            "whisker_check": (
                "In Figure 1 every point of D 1111 lies inside its interval."
                if not outside
                else f"In Figure 1 the point of D 1111 is outside its interval on {_join(outside)}."
            ),
            "manifest_changed": _join(n["round1.unchanged.changed"]),
            "manifest_missing": _join(n["round1.unchanged.missing"]),
            "round1_differences": _join([str(row) for row in n["round1.differences"]]),
        }
        for k in (3, 5, 9):
            found[f"worse_k{k}_1111"] = _join(self._significant(k, "1111", worse=True))
            found[f"better_k{k}_1111"] = _join(self._significant(k, "1111", worse=False))
        return found


def _removed(objects: Sequence[int]) -> str:
    return "R = {" + ", ".join(str(i) for i in objects) + "}"


def records(text: str) -> list[dict[str, str]]:
    """The records of a text: the words after ``@`` under ``name``, then the fields."""
    found: list[dict[str, str]] = []
    field = ""
    for line in text.splitlines():
        if line.startswith("@ "):
            found.append({"name": line.removeprefix("@ ")})
        elif match := re.match(r"([a-z]+): (.*)", line):
            field = match[1]
            found[-1][field] = match[2]
        elif line.strip():
            found[-1][field] += " " + line.strip()
    return found


def _table(head: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    def line(cells: Sequence[str]) -> str:
        return "| " + " | ".join(cell.replace("|", "\\|") for cell in cells) + " |"

    return "\n".join([line(head), "|" + "---|" * len(head), *(line(row) for row in rows)]) + "\n"


def wrapped(text: str) -> str:
    """The text with every paragraph and list item broken at 100 columns; tables stay."""
    blocks: list[str] = []
    for line in text.splitlines():
        starts = re.match(r"(\* |\d+\. |\||#)", line) or not line.strip()
        if starts or not blocks or re.match(r"(\||#|$)", blocks[-1]):
            blocks.append(line)
        else:
            blocks[-1] += " " + line.strip()
    shown = []
    for block in blocks:
        mark = re.match(r"(\* |\d+\. )?", block)
        indent = " " * len(mark[0]) if mark else ""
        if re.match(r"(\||#|$)", block):
            shown.append(block)
        else:
            shown += textwrap.wrap(
                block,
                width=100,
                subsequent_indent=indent,
                break_long_words=False,
                break_on_hyphens=False,
            )
    return "\n".join(shown) + "\n"


def covered() -> list[str]:
    """The points of the review in the coverage table, in order."""
    return [record["name"] for record in records(texts.COVERAGE)]


def report_markdown(numbers: Numbers) -> str | None:
    """The whole report, or None when a dataset, a seed or the log of the long parts is missing."""
    if (
        numbers.get("design.datasets") != ALL_DATASETS
        or numbers.get("design.seeds") != ALL_SEEDS
        or "runs.memory.command" not in numbers
        or "runs.jobs.command" not in numbers
        or "round1.unchanged.files" not in numbers
    ):
        return None
    fill = Filler(numbers)
    parts = _table(
        ["Part", "What was added", "Where", "Why"],
        [[r["name"], r["what"], r["where"], r["for"]] for r in records(texts.PARTS)],
    )
    coverage = _table(
        ["Point", "Status", "Evidence", "Sentence for the manuscript or the reply", "Facts"],
        [
            [r["name"], r["status"], r["evidence"], r["quote"], r.get("facts", "—")]
            for r in records(texts.COVERAGE)
        ],
    )
    guide = _table(
        ["Place", "Old", "New", "Names in numbers.json or table"],
        [[r["name"], r["old"], r["new"], r["names"]] for r in records(texts.GUIDE)],
    )
    captions = "\n".join(f"* `{key}`: {caption}" for key, caption in CAPTIONS.items())
    sections = [
        texts.INTRODUCTION,
        "## 1. What was added, and why\n\n" + parts,
        "## 2. Commands and run times\n\n" + texts.COMMANDS,
        "## 3. Results\n\n" + texts.RESULTS,
        "## 4. Where ε-CIS is better, equal or worse\n\n" + texts.SUMMARY,
        "## 5. Every point of the review\n\n" + coverage,
        "## 6. What to change in the manuscript\n\n" + guide + "\nCaptions of Figure 1:\n\n",
        "## 7. How to write about tests that are not significant\n\n" + texts.WORDING,
        "## 8. Deviations and problems\n\n" + texts.PROBLEMS,
        "## 9. The files of round 1\n\n" + texts.FILES,
    ]
    sections[6] = sections[6].rstrip("\n") + "\n\n" + captions + "\n"
    return "\n".join(wrapped(fill(section)) for section in sections)


__all__ = ["Filler", "covered", "records", "report_markdown", "wrapped"]
