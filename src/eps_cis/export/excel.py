"""The Excel export: the tables of a run on sheets named and coloured like the six-object example.

See ADR-020. The tables of one sheet of the six-object example are stacked on one sheet, in its
order, each under a title bar; the sheet tab takes the colour of its stage, a header the colour of
its column kind and a cell the colour of its mark (:mod:`eps_cis.export.theme`), so the export
reads like the six-object example. A last sheet explains the colours. Values are written exactly.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path

from openpyxl import Workbook as Book  # the openpyxl class of an Excel file
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from eps_cis.export.tables import Table
from eps_cis.export.theme import (
    BLOCK_FILL,
    HEADER_FILL,
    LABEL_FILL,
    SWATCHES,
    TITLE_FILL,
    legend,
    stage_of,
    swatch,
)

MAX_SHEET_NAME = 31
"""Excel's limit on a sheet name."""


def _fill(colour: str) -> PatternFill:
    return PatternFill(
        "solid", start_color=colour.lstrip("#").upper(), end_color=colour.lstrip("#").upper()
    )


def _value(cell: object) -> object:
    if isinstance(cell, float) and math.isnan(cell):
        return "—"
    return cell


def new_book() -> Book:
    """A new, empty Excel file (with openpyxl's default sheet)."""
    return Book()


def write_xlsx(tables: Sequence[Table], path: Path, *, title: str = "ε-CIS") -> Path:
    """Write the tables to an Excel file laid out like the six-object example."""
    book = new_book()
    book.remove(book.active)  # type: ignore[arg-type]
    sheets: dict[str, list[Table]] = {}
    for table in tables:
        sheets.setdefault(table.sheet or "Tables", []).append(table)
    used: set[str] = set()
    for name, members in sheets.items():
        sheet = book.create_sheet(name[:MAX_SHEET_NAME])
        stage = stage_of(name)
        if stage is not None:
            sheet.sheet_properties.tabColor = stage.colour.lstrip("#").upper()
        heading = sheet.cell(1, 1, f"{name} · {title}")
        heading.font = Font(bold=True, color="FFFFFF", size=12)
        heading.fill = _fill(TITLE_FILL)
        row = 3
        widths: dict[int, int] = {}
        for table in members:
            bar = sheet.cell(row, 1, table.title)
            bar.font = Font(bold=True, color="FFFFFF")
            bar.fill = _fill(BLOCK_FILL)
            row += 1
            for column, header in enumerate(table.columns, start=1):
                cell = sheet.cell(row, column, header)
                cell.font = Font(bold=True)
                mark = swatch(table.header_mark(column - 1))
                cell.fill = _fill(mark.fill if mark else HEADER_FILL)
                cell.alignment = Alignment(wrap_text=True, vertical="top")
                widths[column] = max(widths.get(column, 8), min(len(str(header)) + 2, 40))
            row += 1
            for r, values in enumerate(table.rows):
                for column, value in enumerate(values, start=1):
                    cell = sheet.cell(row, column, _value(value))
                    mark = swatch(table.mark(r, column - 1))
                    if mark is not None:
                        cell.fill = _fill(mark.fill)
                        cell.font = Font(color=mark.ink.lstrip("#").upper())
                    elif column == 1:
                        cell.fill = _fill(LABEL_FILL)
                    widths[column] = max(widths.get(column, 8), min(len(str(value)) + 2, 50))
                    used.update(m for m in (table.mark(r, column - 1),) if m)
                row += 1
            for header_mark in table.header_marks:
                if header_mark:
                    used.add(header_mark)
            if table.note:
                sheet.cell(row, 1, table.note).font = Font(italic=True, color="595959")
                row += 1
            for key, text in table.extra.items():
                sheet.cell(row, 1, f"{key}: {text}")
                row += 1
            row += 1
        for column, width in widths.items():
            sheet.column_dimensions[get_column_letter(column)].width = width
    _legend_sheet(book, used)
    path.parent.mkdir(parents=True, exist_ok=True)
    book.save(path)
    return path


def _legend_sheet(book: Book, used: set[str]) -> None:
    sheet = book.create_sheet("Colour legend")
    sheet.cell(1, 1, "Colour legend · what every colour means").font = Font(bold=True, size=12)
    row = 3
    for section, marks in legend(used or SWATCHES):
        sheet.cell(row, 1, section).font = Font(bold=True)
        row += 1
        for mark in marks:
            found = SWATCHES[mark]
            sample = sheet.cell(row, 1, "Aa")
            sample.fill = _fill(found.fill)
            sample.font = Font(color=found.ink.lstrip("#").upper())
            sheet.cell(row, 2, found.meaning)
            row += 1
        row += 1
    sheet.column_dimensions["B"].width = 60
