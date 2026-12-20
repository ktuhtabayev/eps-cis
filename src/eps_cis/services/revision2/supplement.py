"""SUPPLEMENT.md and SUPPLEMENT.tex: the numbered tables with a short introduction (ADR-040)."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence

from eps_cis.services.revision2.evidence import Evidence
from eps_cis.services.revision2.sheets import Sheet, latex_text, sheet_latex, sheet_markdown

TITLE = (
    "Compactness-Based Instance Selection for Nearest-Neighbour Regression: Graph-Theoretic "
    "Analysis and Benchmark Evaluation"
)
"""The title of the paper."""
SECTIONS: Sequence[tuple[str, str, tuple[str, ...]]] = (
    (
        "Results per dataset",
        ("One table per number of neighbours k. They show the absolute errors, the share of the "
        "training objects kept and, for k = 1, the comparison with random subsets."),
        ("s_datasets_k1", "s_datasets_k3", "s_datasets_k5", "s_datasets_k9"),
    ),
    (
        "Confidence intervals",
        ("The folds of repeated cross-validation share training data, so their values are not "
        "independent. The corrected resampled t interval widens the naive interval for this "
        "reason. It is an approximation."),
        ("s_intervals_k1", "s_intervals_k3", "s_intervals_k5", "s_intervals_k9",
         "s_interval_counts", "s_across"),
    ),
    (
        "Tests over the datasets",
        "All tests use one value per dataset: the mean over the ten seeds of the MAE ratio to T.",
        ("s_friedman", "s_ranks", "s_pairs"),
    ),
    (
        "The class labels",
        ("The class of a dataset is one of its features. These tables show where it comes from, "
        "what it carries about the target, and the comparison without it."),
        ("s_classes", "s_class_effect", "s_class_ranks", "s_class_tests"),
    ),
    (
        "Empty training samples",
        ("A method can remove every object of a training part. Then T predicts in this fold. These "
        "tables show how much this rule matters."),
        ("s_fallbacks", "s_fallback_ratio", "s_fallback_ranks", "s_fallback_tests"),
    ),
    (
        "Computational cost",
        "Measured with one thread and nothing else running. Step 0 is the same for every method.",
        ("s_cost_wall", "s_cost_cpu", "s_cost_peak", "s_scaling"),
    ),
    (
        "Ties at the k-th neighbour",
        ("All training objects at a distance of at most d_k are averaged. A prediction can "
        "therefore use more than k neighbours."),
        ("s_ties",),
    ),
    (
        "Checks of the theory",
        ("The membership of the candidate in L, the floor of the counters, and the idle objects "
        "under the closed sphere."),
        ("s_conditions", "s_idle"),
    ),
    (
        "The failure mode and a possible remedy",
        ("Where D keeps few objects of a part of the target range, and what a minimum share per "
        "target decile changes. The quota is exploratory. It is not a variant of ε-CIS."),
        ("s_thinned", "s_failure", "s_quota", "s_quota_summary"),
    ),
)  # fmt: skip
"""Section title, its words, its tables in order."""


def number_tables(sheets: Mapping[str, Sheet]) -> dict[str, str]:
    """Give every table its number, in the order of the sections."""
    order = [key for _, _, keys in SECTIONS for key in keys]
    if set(order) != set(sheets):
        raise ValueError(f"tables without a place: {sorted(set(order) ^ set(sheets))}")
    for position, key in enumerate(order):
        sheets[key].number = f"Table S{position + 1}"
    return {key: sheets[key].number.removeprefix("Table ") for key in order}


INTRODUCTION = """\
## Data

We use {datasets} public regression datasets with {smallest} to {largest} objects. A dataset has
quantitative and nominal features and one quantitative target. Its class label is kept as a nominal
feature. The target is never a feature and is never rescaled. Sources and preparation are in
DATASETS.md of the software.

## Protocol

Every result comes from 10-fold cross-validation, repeated with {seeds} seeds (0–{last}). In each
fold the quantitative features are scaled to [0, 1] on the training part T. Distances are Euclidean
on quantitative data and Zhuravlev's on mixed data. The selection sees only T. The selected training
sample then predicts the held-out fold by the k-nearest-neighbour mean, with k = 1, 3, 5 and 9.

The k-NN prediction averages the targets of all training objects at a distance of at most d_k, the
k-th smallest distance. With ties at d_k it averages more than k objects.

## Definitions

T: the whole training part of a fold. R (ABCT): the objects that the variant ABCT of ε-CIS selects
and removes. D (ABCT) = T ∖ R: the reduced sample. All ε-CIS results use the divisor p = 10.

MAE and RMSE are in the unit of the target. They are computed over all held-out objects of a seed.
The ratio is the MAE of a sample divided by the MAE of T for the same seed; the tables give its mean
over the seeds. A ratio below 1 means a lower error than T.

Share kept: the size of the training sample divided by the size of T, mean over the folds of a seed.

Random subsets: in every fold, 100 random subsets of T with the size of the sample predict the
held-out fold. The tables count how many of the 100 have a pooled MAE of at most that of the sample.
A count of 50 means that the sample is as good as a typical random subset. A small count is good for
the sample.

Corrected resampled t interval (Nadeau and Bengio, 2003; recommended by Bouckaert and Frank, 2004):
mean ± t · s · √(1/(r·K) + n_test/n_train) with r = {seeds} seeds, K = 10 folds, the mean
n_test/n_train of the folds, and r·K − 1 degrees of freedom. The naive interval uses only 1/(r·K).

An interval that contains 0 (or a ratio of 1) and a test that is not significant do not show that
two methods have the same error. They show that the data do not separate them. The interval shows
how large the difference may still be.
"""
"""The introduction: headings and paragraphs, filled by :func:`introduction`."""


def introduction(ev: Evidence) -> list[tuple[str, list[str]]]:
    """Heading → paragraphs."""
    sizes = [info.m for info in ev.material.datasets]
    seeds = len(ev.material.seeds["main"])
    text = INTRODUCTION.format(
        datasets=len(sizes), smallest=min(sizes), largest=max(sizes), seeds=seeds, last=seeds - 1
    )
    found: list[tuple[str, list[str]]] = []
    for block in text.strip().split("\n\n"):
        if block.startswith("## "):
            found.append((block.removeprefix("## "), []))
        else:
            found[-1][1].append(" ".join(block.split("\n")))
    return found


def _short(title: str) -> str:
    """The title up to its first sentence end or colon."""
    return re.split(r"\. |: ", title)[0].rstrip(".")


def supplement_markdown(ev: Evidence, sheets: Mapping[str, Sheet]) -> str:
    """The whole supplement as Markdown."""
    lines = ["# Supplementary material", "", f"**{TITLE}**", ""]
    for heading, paragraphs in introduction(ev):
        lines += [f"## {heading}", ""]
        for paragraph in paragraphs:
            lines += [paragraph, ""]
    lines += ["## List of tables", ""]
    for _, _, keys in SECTIONS:
        for key in keys:
            turned = " *(landscape page)*" if sheets[key].landscape else ""
            lines.append(f"- {sheets[key].number}: {_short(sheets[key].title)}.{turned}")
    lines.append("")
    for heading, words, keys in SECTIONS:
        lines += [f"## {heading}", "", words, ""]
        for key in keys:
            lines += [sheet_markdown(sheets[key]), ""]
    return "\n".join(lines).rstrip("\n") + "\n"


PREAMBLE = r"""\documentclass[10pt,a4paper]{article}
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{mathptmx}
\usepackage[margin=2.5cm]{geometry}
\usepackage{booktabs,longtable,pdflscape,caption,amssymb}
\setlength{\emergencystretch}{3em}
\begin{document}
"""


def supplement_latex(ev: Evidence, sheets: Mapping[str, Sheet]) -> str:
    """The whole supplement as a LaTeX document."""
    lines = [PREAMBLE, "\\section*{Supplementary material}", f"\\textbf{{{latex_text(TITLE)}}}", ""]
    for heading, paragraphs in introduction(ev):
        lines += [f"\\subsection*{{{latex_text(heading)}}}", ""]
        for paragraph in paragraphs:
            lines += [latex_text(paragraph), ""]
    for heading, words, keys in SECTIONS:
        lines += [
            "\\clearpage",
            f"\\subsection*{{{latex_text(heading)}}}",
            "",
            latex_text(words),
            "",
        ]
        lines += [sheet_latex(sheets[key]) for key in keys]
    return "\n".join([*lines, "\\end{document}"]) + "\n"


__all__ = ["SECTIONS", "TITLE", "number_tables", "supplement_latex", "supplement_markdown"]
