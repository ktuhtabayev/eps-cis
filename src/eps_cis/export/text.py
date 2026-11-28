"""Text formats of the tables: CSV, JSON, Markdown and LaTeX (ADR-020).

CSV and JSON keep every value exactly (floats in their shortest round-trip form) and are
deterministic: the same run gives byte-identical files. Markdown and LaTeX show up to 10
decimals. Text files are UTF-8 with LF line ends; a CSV file starts with a byte-order mark, so
that Excel shows S₁, ρ and ∅. LaTeX tables use booktabs rules, no vertical rules, and carry a
caption and a label.
"""

from __future__ import annotations

import csv
import io
import json
import math
from collections.abc import Iterable, Sequence
from typing import Any

from eps_cis.export.tables import Cell, Table

BOM = "\ufeff"
"""The byte-order mark that starts a CSV file."""
TEXT_DECIMALS = 10
"""Decimals shown in Markdown, LaTeX and HTML."""


def csv_value(cell: Cell) -> str:
    """A cell for CSV: exact floats (shortest round trip), integral floats without a point."""
    if cell is None:
        return ""
    if isinstance(cell, float):
        if math.isnan(cell):
            return "NaN"
        return str(int(cell)) if cell.is_integer() and abs(cell) < 1e15 else repr(cell)
    return str(cell)


def shown(cell: Cell, decimals: int = TEXT_DECIMALS) -> str:
    """A cell for reading: floats rounded to ``decimals`` without trailing zeros."""
    if cell is None:
        return ""
    if isinstance(cell, float):
        if math.isnan(cell):
            return "—"
        text = f"{cell:.{decimals}f}".rstrip("0").rstrip(".")
        return "0" if text in ("-0", "") else text
    return str(cell)


def table_csv(table: Table) -> str:
    """The table as CSV (BOM, LF line ends)."""
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(table.columns)
    for row in table.rows:
        writer.writerow([csv_value(cell) for cell in row])
    return BOM + buffer.getvalue()


def json_value(cell: Cell) -> Any:
    """A cell for JSON: NaN becomes ``null``."""
    if isinstance(cell, float) and math.isnan(cell):
        return None
    return cell


def table_data(table: Table) -> dict[str, Any]:
    """The table as plain data (JSON)."""
    return {
        "key": table.key,
        "title": table.title,
        "sheet": table.sheet,
        "columns": list(table.columns),
        "rows": [[json_value(cell) for cell in row] for row in table.rows],
        "note": table.note,
        **({"extra": dict(table.extra)} if table.extra else {}),
    }


def dumps_json(data: object) -> str:
    """Deterministic JSON: sorted keys, two-space indent, UTF-8, LF, final newline."""
    return json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n"


def _md_escape(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def table_markdown(table: Table, *, heading: str = "###") -> str:
    """The table as a Markdown section: heading, the sheet it mirrors, the table, its note."""
    lines = [f"{heading} {table.title}", ""]
    if table.sheet:
        lines += [f"*Workbook sheet: {table.sheet}*", ""]
    lines.append("| " + " | ".join(_md_escape(c) for c in table.columns) + " |")
    lines.append("|" + "|".join("---" for _ in table.columns) + "|")
    for row in table.rows:
        lines.append("| " + " | ".join(_md_escape(shown(cell)) for cell in row) + " |")
    if table.note:
        lines += ["", table.note]
    for key, value in table.extra.items():
        lines += ["", f"**{key}:** {value}"]
    return "\n".join(lines) + "\n"


LATEX_SPECIAL = {
    "\\": r"\textbackslash{}",
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
}


def latex_escape(text: str) -> str:
    """Escape LaTeX's special characters (Unicode is kept: compile with XeLaTeX or LuaLaTeX)."""
    return "".join(LATEX_SPECIAL.get(char, char) for char in text)


def _numeric(column: Sequence[Cell]) -> bool:
    values = [cell for cell in column if cell not in (None, "", "—")]
    return bool(values) and all(isinstance(cell, int | float) for cell in values)


def table_latex(
    table: Table,
    *,
    caption: str | None = None,
    label: str | None = None,
    decimals: int = 4,
    placement: str = "htbp",
    environment: str = "table",
) -> str:
    """The table as a LaTeX ``table`` with booktabs rules, a caption and a label.

    Numeric columns are right-aligned and rounded to ``decimals``; text columns are left-aligned.
    """
    columns = list(zip(*table.rows, strict=True)) if table.rows else [() for _ in table.columns]
    align = "".join("r" if _numeric(column) else "l" for column in columns)
    lines = [
        f"\\begin{{{environment}}}[{placement}]",
        "\\centering",
        f"\\caption{{{latex_escape(caption or table.title)}}}",
        f"\\label{{{label or 'tab:' + table.key.replace('_', '-')}}}",
        f"\\begin{{tabular}}{{{align}}}",
        "\\toprule",
        " & ".join(latex_escape(c) for c in table.columns) + r" \\",
        "\\midrule",
    ]
    for row in table.rows:
        lines.append(" & ".join(latex_escape(shown(cell, decimals)) for cell in row) + r" \\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    if table.note:
        lines.append(f"\\par\\smallskip{{\\footnotesize {latex_escape(table.note)}}}")
    lines.append(f"\\end{{{environment}}}")
    return "\n".join(lines) + "\n"


def markdown_document(title: str, tables: Iterable[Table], *, intro: Sequence[str] = ()) -> str:
    """A Markdown document of tables."""
    parts = [f"# {title}", ""]
    parts += [*intro, ""] if intro else []
    for table in tables:
        parts.append(table_markdown(table, heading="##"))
    return "\n".join(parts).rstrip() + "\n"
