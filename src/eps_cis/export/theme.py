"""Colour semantics — one source for the tables, the figures, Excel, HTML, the GUI and the CLI.

A table cell or column header may carry a *mark* (:mod:`eps_cis.export.tables`): what it means,
not how it looks. This module gives every mark its colours, so a category looks the same on
screen, in the Excel file, in the HTML report, in the figures and in the console (ADR-021).
The tints are the six-object example's own legend (*Overview*, "Colour legend"):

Columns (what kind of quantity a column holds)
    ``quantitative`` feature blue · ``nominal`` feature yellow · ``target`` y red ·
    ``characteristic`` g, r green · ``priority`` 1/r bright green · ``parameter`` lavender ·
    ``type`` flags and ``statistic`` grey
Sets
    ``R`` — selected (removed), the six-object example's blue · ``D`` — the reduced sample, violet ·
    ``removed`` to R in this iteration takes R's colours
Steps of the algorithm
    ``selected`` Sᵢ and ``close`` (ε-close) green · ``L``, ``decreased``, ``inside`` yellow ·
    ``far`` (ε-far) and ``isolated`` (g = 1) pink · ``blocked`` peach · ``tie-index`` blue
Readings and checks
    ``literal`` and ``yes`` green · ``warning`` peach (a non-literal reading) · ``no`` red

The figures use a colour-blind-safe categorical palette (:data:`SERIES`, the Okabe–Ito colours);
R and D keep their accents everywhere, and no meaning rests on colour alone: the figures also
tell R from D by the marker (square / circle) and the fill.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

# ---------------------------------------------------------------- figures

SERIES = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#F0E442", "#000000")
"""Categorical slots: the Okabe–Ito colours in a validated fixed order (ADR-021) — every adjacent
pair separates under protan and deutan simulation (OKLab ΔE ≥ 8; green–purple 7.6 always with a
second encoding) and under normal vision (ΔE ≥ 21); orange and sky blue, below 3:1 on white, always
carry a label."""
SURFACE = "#ffffff"
"""Figure background."""
INK = "#1a1a1a"
"""Text and values in the figures."""
INK_SECONDARY = "#4d4d4d"
"""Axis labels, legends, notes."""
MUTED = "#8c8c8c"
"""De-emphasised marks and ticks."""
GRID = "#e6e6e6"
TEXT = "#1f2430"
"""Ink on the light tints (the application's text colour)."""

R_ACCENT = "#0072B2"
"""R · selected (removed) — blue, the six-object example's colour of "removed to R"."""
D_ACCENT = "#D55E00"
"""D = E₀ \\ R · reduced sample — vermilion."""
CLOSE_ACCENT = "#009E73"
"""ε-close objects — bluish green."""
FAR_ACCENT = "#CC79A7"
"""ε-far objects — reddish purple (always with a marker of its own)."""
L_ACCENT = "#E69F00"
"""Members of L — gold, the colour the six-object example gives the spheres that hold Sᵢ."""
BLOCKED_ACCENT = "#8c8c8c"
"""Blocked objects (r < 0) — grey."""


# ---------------------------------------------------------------- marks


@dataclass(frozen=True)
class Swatch:
    """The colours of one mark."""

    fill: str
    """Background of a cell or a header (a light tint, the six-object example's)."""
    ink: str
    """Text on :attr:`fill`."""
    accent: str
    """The strong colour: figures, legend swatches, the console."""
    meaning: str
    """What the colour says (tooltips and legends)."""


CATEGORIES: dict[str, Swatch] = {
    "quantitative": Swatch("#DDEBF7", TEXT, "#0072B2", "quantitative feature (set I)"),
    "nominal": Swatch("#FFF2CC", TEXT, "#B8860B", "nominal feature (set J)"),
    "target": Swatch("#F4CCCC", "#7f1d1d", "#D55E00", "target y (never rescaled)"),
    "type": Swatch("#D6DCE4", TEXT, MUTED, "feature types: 1 = quantitative (I), 0 = nominal (J)"),
    "characteristic": Swatch("#E2EFDA", TEXT, "#009E73", "ε-CIS characteristic g, r / counter g"),
    "priority": Swatch("#C6EFCE", "#006100", "#009E73", "priority 1/r(Sᵢ) and the Step 2 order"),
    "parameter": Swatch("#E4DFEC", "#3f3151", "#7b68b5", "parameter / setting"),
    "statistic": Swatch("#EDEDED", "#404040", MUTED, "scaling statistic"),
}
"""What kind of quantity a column holds — the six-object example's legend."""

SETS: dict[str, Swatch] = {
    "R": Swatch("#BDD7EE", "#0b3a66", R_ACCENT, "R · selected (removed)"),
    "D": Swatch("#FBE0D2", "#7a2e00", D_ACCENT, "D = E₀ \\ R · reduced sample"),
    "removed": Swatch("#BDD7EE", "#0b3a66", R_ACCENT, "removed to R in this iteration"),
}
"""The two sets of Step 7."""

STATES: dict[str, Swatch] = {
    "selected": Swatch("#C6EFCE", "#006100", "#009E73", "the selected object Sᵢ (Step 3)"),
    "close": Swatch("#C6EFCE", "#006100", CLOSE_ACCENT, "ε-close in the target: |yᵢ − yⱼ| < ε"),
    "L": Swatch("#FFE699", "#5c4400", L_ACCENT, "member of L (Step 4)"),
    "decreased": Swatch("#FFE699", "#5c4400", "#B8860B", "counter g decreased (Step 5b)"),
    "inside": Swatch("#FFE699", "#5c4400", "#B8860B", "inside a sphere of influence"),
    "far": Swatch("#FDE9E7", "#9c0006", FAR_ACCENT, "ε-far in the target"),
    "isolated": Swatch("#FDE9E7", "#9c0006", FAR_ACCENT, "g = 1: no ε-neighbour, never queued"),
    "blocked": Swatch("#FCE4D6", "#833c0b", BLOCKED_ACCENT, "blocked: r < 0 (Step 5b)"),
    "tie-index": Swatch("#BDD7EE", "#0b3a66", R_ACCENT, "Step 2 order decided by the index"),
}
"""The steps of the algorithm — the six-object example's legend."""

CHECKS: dict[str, Swatch] = {
    "literal": Swatch("#C6EFCE", "#006100", "#009E73", "the literal reading of the text"),
    "warning": Swatch("#FCE4D6", "#833c0b", "#E69F00", "⚠ not the literal reading of the text"),
    "yes": Swatch("#C6EFCE", "#006100", "#009E73", "occurs / holds"),
    "no": Swatch("#FFC7CE", "#9c0006", "#D55E00", "does not occur / does not hold"),
}
"""Readings and checks."""

SWATCHES: dict[str, Swatch] = {**CATEGORIES, **SETS, **STATES, **CHECKS}
"""Every mark and its colours."""

LEGEND_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Columns", tuple(CATEGORIES)),
    ("Sets", tuple(SETS)),
    ("Steps of the algorithm", tuple(STATES)),
    ("Readings and checks", tuple(CHECKS)),
)
"""The legend's sections, in order."""


def swatch(mark: str | None) -> Swatch | None:
    """The colours of ``mark``; ``None`` for no mark or an unknown one."""
    return SWATCHES.get(mark) if mark else None


def legend(marks: Iterable[str | None]) -> list[tuple[str, list[str]]]:
    """The legend sections that ``marks`` need: (section, marks in the theme's order)."""
    present = {mark for mark in marks if mark in SWATCHES}
    sections = []
    for title, members in LEGEND_GROUPS:
        chosen = [mark for mark in members if mark in present]
        if chosen:
            sections.append((title, chosen))
    return sections


# ---------------------------------------------------------------- sheets and stages


@dataclass(frozen=True)
class Stage:
    """A stage of the experiment: the six-object example colours its sheet tabs by stage."""

    name: str
    colour: str


STAGES: dict[str, Stage] = {
    "info": Stage("Parameters and checks", "#404040"),
    "data": Stage("The sample E₀", "#2F5597"),
    "step0": Stage("Step 0 · scaling and distances", "#7030A0"),
    "steps": Stage("Steps 1–6 · ε-CIS", "#C55A11"),
    "result": Stage("Step 7 · R and D, cases, charts", "#548235"),
    "analysis": Stage("Readings, the sweep over p, the evaluation", "#BF8F00"),
}
"""The stages and their tab colours (the six-object example's)."""

SHEET_STAGES: dict[str, str] = {
    "Parameters": "info",
    "Dataset": "data",
    "Normalized Dataset": "step0",
    "Zhuravlev Distances": "step0",
    "Sorted Neighbors": "step0",
    "ε-CIS Characteristics": "steps",
    "Hyperspheres (Step 1)": "steps",
    "Priority Queue": "steps",
    "ε-CIS Iterations": "steps",
    "Hyperspheres (Iterations)": "steps",
    "ε-CIS Trace": "steps",
    "Case Checklist": "result",
    "Output (R and D)": "result",
    "Charts": "result",
    "Readings (Switches)": "analysis",
    "Full Dataset Run (333)": "analysis",
    "Training Samples": "analysis",
}
"""Example sheet → stage."""


def stage_of(sheet: str) -> Stage | None:
    """The stage of a sheet of the six-object example, if it is one of the six-object example's."""
    key = SHEET_STAGES.get(sheet)
    return STAGES[key] if key else None


HEADER_FILL = "#D6DCE4"
"""The six-object example's column-header fill."""
LABEL_FILL = "#EDEDED"
"""The six-object example's object-label fill."""
TITLE_FILL = "#1F3864"
"""The six-object example's sheet-title bar."""
BLOCK_FILL = "#2F5597"
"""The six-object example's table-title bar."""


def hex_rgb(colour: str) -> tuple[int, int, int]:
    """``#0072B2`` → ``(0, 114, 178)``."""
    value = colour.lstrip("#")
    return int(value[0:2], 16), int(value[2:4], 16), int(value[4:6], 16)
