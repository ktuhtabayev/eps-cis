"""Tables of the second round: shown cells for reading, exact values for CSV (ADR-040).

A :class:`Sheet` keeps the two apart: the Markdown and LaTeX files show rounded cells in the form
of the article (ratios 3 decimals, shares 2, p-values 3 with "< 0.001"), often an estimate with its
interval in one cell; the CSV file holds every value in its own column, unrounded.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from eps_cis.export.text import latex_escape
from eps_cis.services.revision.outputs import write_csv
from eps_cis.services.revision.provenance import Provenance, latex_header, markdown_header

DASH = "—"
"""A value that does not exist."""
MARK = "*"
"""The mark of a p-value below 0.05."""
ALPHA = 0.05
"""The significance level."""


def missing(value: Any) -> bool:
    """None or NaN."""
    return value is None or (isinstance(value, float) and math.isnan(value))


def number(value: float | None, decimals: int) -> str:
    """A value with fixed decimals and a true minus sign."""
    if value is None or missing(value):
        return DASH
    text = f"{value:.{decimals}f}"
    if float(text) == 0:
        text = text.lstrip("-")
    return text.replace("-", "−")


def ratio(value: float | None) -> str:
    """3 decimals."""
    return number(value, 3)


def share(value: float | None) -> str:
    """2 decimals."""
    return number(value, 2)


def percent(value: float | None, decimals: int = 0) -> str:
    """A share as a percentage."""
    return DASH if value is None or missing(value) else f"{number(100 * value, decimals)} %"


def significant(value: float | None, digits: int = 4) -> str:
    """``digits`` significant digits without an exponent (errors in the unit of the target)."""
    if value is None or missing(value):
        return DASH
    if value == 0:
        return "0"
    decimals = max(0, digits - 1 - math.floor(math.log10(abs(value))))
    return number(value, decimals)


def p_value(value: float | None, *, mark: bool = False) -> str:
    """3 decimals, "< 0.001" below that; ``mark`` adds * when the value is below 0.05."""
    if value is None or missing(value):
        return DASH
    text = "< 0.001" if value < 0.001 else f"{value:.3f}"
    return text + (MARK if mark and value < ALPHA else "")


def interval(low: float | None, high: float | None, decimals: int = 3) -> str:
    """``[0.987, 1.034]``."""
    if missing(low) or missing(high):
        return DASH
    return f"[{number(low, decimals)}, {number(high, decimals)}]"


def spread(low: float | None, high: float | None, decimals: int = 2) -> str:
    """``0.69–0.73``."""
    if missing(low) or missing(high):
        return DASH
    return f"{number(low, decimals)}–{number(high, decimals)}"


@dataclass
class Sheet:
    """One table."""

    key: str
    """The file stem."""
    title: str
    """The caption without its number."""
    head: list[str]
    """The columns shown."""
    data_head: list[str]
    """The columns of the CSV file."""
    rows: list[list[str]] = field(default_factory=list)
    data: list[list[Any]] = field(default_factory=list)
    note: str = ""
    text_columns: int = 1
    """The first columns that hold text (left-aligned)."""
    landscape: bool = False
    size: str = "footnotesize"
    """The LaTeX size of the table."""
    separation: float = 3.0
    """``tabcolsep`` in points: the space on each side of a column."""
    widths: Mapping[int, float] = field(default_factory=dict)
    """Column → width in cm, for columns whose text wraps."""
    rules: list[int] = field(default_factory=list)
    """Rows that start a new group (a rule above them)."""
    paper: bool = False
    """Whether the table is for the paper (a floating table) or for the supplement (it may break
    over pages)."""
    number: str = ""
    """``Table S3``, given when the supplement is put together."""

    def add(self, shown: Sequence[str], exact: Sequence[Any]) -> None:
        """One row, shown and exact."""
        if len(shown) != len(self.head) or len(exact) != len(self.data_head):
            raise ValueError(f"{self.key}: a row with {len(shown)} and {len(exact)} cells")
        self.rows.append(list(shown))
        self.data.append(list(exact))

    def group(self) -> None:
        """Start a new group of rows."""
        if self.rows:
            self.rules.append(len(self.rows))

    @property
    def caption(self) -> str:
        """The caption with its number."""
        return f"{self.number}. {self.title}" if self.number else self.title


def sheet_markdown(sheet: Sheet) -> str:
    """The caption above, the table, the note."""

    def cell(text: str) -> str:
        return text.replace("|", "\\|").replace("*", "\\*")

    count = len(sheet.head)
    lines = [f"**{cell(sheet.caption)}**", ""]
    lines.append("| " + " | ".join(cell(c) for c in sheet.head) + " |")
    left = [i < sheet.text_columns or i in sheet.widths for i in range(count)]
    lines.append("|" + "|".join("---" if at_left else "---:" for at_left in left) + "|")
    lines += ["| " + " | ".join(cell(c) for c in row) + " |" for row in sheet.rows]
    if sheet.note:
        lines += ["", cell(sheet.note)]
    return "\n".join(lines) + "\n"


_SYMBOLS = {
    "−": "$-$", "≤": "$\\leq$", "≥": "$\\geq$", "≠": "$\\neq$", "×": "$\\times$", "·": "$\\cdot$",
    "ε": "$\\varepsilon$", "ρ": "$\\rho$", "η": "$\\eta$", "χ": "$\\chi$", "α": "$\\alpha$",
    "π": "$\\pi$",
    "λ": "$\\lambda$", "σ": "$\\sigma$", "Δ": "$\\Delta$", "∈": "$\\in$", "²": "$^2$", "⁰": "$^0$",
    "₀": "$_0$", "₁": "$_1$", "₂": "$_2$", "ᵢ": "$_i$", "ⱼ": "$_j$", "→": "$\\to$", "√": "$\\surd$",
    "∖": "$\\setminus$", "–": "--", "—": "---", "…": "\\ldots{}", "“": "``", "”": "''", "’": "'",
    "⌈": "$\\lceil$", "⌉": "$\\rceil$", "±": "$\\pm$",
}  # fmt: skip
_PATTERN = re.compile("|".join(re.escape(symbol) for symbol in _SYMBOLS))


def latex_text(text: str) -> str:
    """Text for LaTeX that any engine sets: symbols as commands."""
    return _PATTERN.sub(lambda match: _SYMBOLS[match.group()], latex_escape(text))


def sheet_latex(sheet: Sheet) -> str:
    """A ``table`` for the paper, a ``longtable`` (booktabs) for the supplement."""
    count = len(sheet.head)
    columns = "".join(
        f"p{{{sheet.widths[i]}cm}}" if i in sheet.widths else "l" if i < sheet.text_columns else "r"
        for i in range(count)
    )
    head = " & ".join(latex_text(c) for c in sheet.head) + r" \\"
    caption = (
        f"\\caption*{{{latex_text(sheet.caption)}}}\\label{{tab:{sheet.key.replace('_', '-')}}}"
    )
    body: list[str] = []
    for position, row in enumerate(sheet.rows):
        if position in sheet.rules:
            body.append("\\midrule" if sheet.paper else "\\midrule[0.02em]")
        body.append(" & ".join(latex_text(c) for c in row) + r" \\")
    note = f"\\par\\smallskip{{\\{sheet.size} {latex_text(sheet.note)}\\par}}" if sheet.note else ""
    if sheet.paper:
        lines = ["\\begin{table}[htbp]", "\\centering", f"\\{sheet.size}",
                 f"\\setlength{{\\tabcolsep}}{{{sheet.separation:g}pt}}", caption,
                 f"\\begin{{tabular}}{{@{{}}{columns}@{{}}}}",
                 "\\toprule", head, "\\midrule", *body, "\\bottomrule", "\\end{tabular}", note,
                 "\\end{table}"]  # fmt: skip
        return "\n".join(line for line in lines if line) + "\n"
    lines = [f"\\begingroup\\{sheet.size}\\setlength{{\\tabcolsep}}{{{sheet.separation:g}pt}}",
             f"\\begin{{longtable}}{{@{{}}{columns}@{{}}}}", caption + r"\\", "\\toprule", head,
             "\\midrule", "\\endfirsthead", "\\toprule", head, "\\midrule", "\\endhead",
             "\\bottomrule", "\\endlastfoot", *body, "\\end{longtable}", note,
             "\\endgroup"]  # fmt: skip
    if sheet.landscape:
        lines = ["\\begin{landscape}", *lines, "\\end{landscape}"]
    return "\n".join(line for line in lines if line) + "\n"


def write_sheet(sheet: Sheet, folder: Path, provenance: Provenance) -> list[Path]:
    """``key.csv`` (exact), ``key.md`` and ``key.tex`` (as shown), each with its provenance."""
    paths = [write_csv(folder / f"{sheet.key}.csv", sheet.data_head, sheet.data, provenance)]
    for suffix, text in (
        ("md", markdown_header(provenance) + sheet_markdown(sheet)),
        ("tex", latex_header(provenance) + sheet_latex(sheet)),
    ):
        path = folder / f"{sheet.key}.{suffix}"
        path.write_text(text, encoding="utf-8", newline="\n")
        paths.append(path)
    return paths


__all__ = [
    "ALPHA",
    "DASH",
    "MARK",
    "Sheet",
    "interval",
    "latex_text",
    "missing",
    "number",
    "p_value",
    "percent",
    "ratio",
    "share",
    "sheet_latex",
    "sheet_markdown",
    "significant",
    "spread",
    "write_sheet",
]
