"""The HTML report: one self-contained page of a run — tables, figures, legend (ADR-020).

The page has no external resources: the figures are embedded as SVG, the styles inline. Cells and
headers carry the colours of their marks; a non-literal reading is flagged at the top (⚠). Matrix
tables of samples larger than 60 objects are left out.
"""

from __future__ import annotations

import html
import io
from collections.abc import Sequence

import matplotlib.pyplot as plt

from eps_cis import DISPLAY_NAME, TITLE, __version__
from eps_cis.export.figures import FigureSpec, figure
from eps_cis.export.tables import MATRIX_LIMIT, Table
from eps_cis.export.text import shown
from eps_cis.export.theme import HEADER_FILL, LABEL_FILL, SWATCHES, TEXT, legend, swatch

CSS = f"""
body {{ font-family: "Segoe UI", system-ui, sans-serif; color: {TEXT}; margin: 2rem auto;
       max-width: 72rem; line-height: 1.45; }}
h1 {{ font-size: 1.6rem; margin-bottom: 0.2rem; }}
h2 {{ font-size: 1.15rem; margin-top: 2.2rem; border-bottom: 1px solid #ddd; }}
.meta {{ color: #555; }}
.warning {{ background: #FCE4D6; color: #833c0b; padding: 0.6rem 0.9rem; border-radius: 4px; }}
table {{ border-collapse: collapse; margin: 0.6rem 0; font-size: 0.86rem; }}
th, td {{ border: 1px solid #d9d9d9; padding: 0.2rem 0.5rem; text-align: right; }}
th {{ background: {HEADER_FILL}; text-align: center; }}
td:first-child {{ background: {LABEL_FILL}; text-align: left; }}
.sheet {{ color: #777; font-size: 0.8rem; }}
.note {{ color: #555; font-size: 0.85rem; }}
figure {{ margin: 1rem 0; }}
.legend span {{ display: inline-block; padding: 0.1rem 0.5rem; margin: 0.15rem;
               border-radius: 3px; }}
"""


def svg_of(spec: FigureSpec) -> str:
    """The figure as inline SVG markup."""
    fig = figure(spec)
    buffer = io.StringIO()
    fig.savefig(buffer, format="svg", metadata={"Date": None})
    plt.close(fig)
    text = buffer.getvalue()
    return text[text.index("<svg") :]


def table_html(table: Table) -> str:
    """One table with its colours."""
    parts = [f"<h2 id='{html.escape(table.key)}'>{html.escape(table.title)}</h2>"]
    if table.sheet:
        parts.append(f"<div class='sheet'>Workbook sheet: {html.escape(table.sheet)}</div>")
    parts.append("<table><thead><tr>")
    for column, header in enumerate(table.columns):
        mark = swatch(table.header_mark(column))
        style = f" style='background:{mark.fill};color:{mark.ink}'" if mark else ""
        parts.append(f"<th{style}>{html.escape(header)}</th>")
    parts.append("</tr></thead><tbody>")
    for r, row in enumerate(table.rows):
        parts.append("<tr>")
        for column, cell in enumerate(row):
            mark = swatch(table.mark(r, column))
            style = f" style='background:{mark.fill};color:{mark.ink}'" if mark else ""
            parts.append(f"<td{style}>{html.escape(shown(cell))}</td>")
        parts.append("</tr>")
    parts.append("</tbody></table>")
    if table.note:
        parts.append(f"<p class='note'>{html.escape(table.note)}</p>")
    for key, value in table.extra.items():
        parts.append(f"<p class='note'><b>{html.escape(key)}:</b> {html.escape(value)}</p>")
    return "\n".join(parts)


def legend_html(tables: Sequence[Table]) -> str:
    """The colour legend of the marks the tables use."""
    marks: set[str] = set()
    for table in tables:
        marks |= table.used_marks()
    parts = ["<h2 id='legend'>Colour legend</h2>", "<div class='legend'>"]
    for section, members in legend(marks):
        parts.append(f"<p><b>{html.escape(section)}:</b> ")
        for mark in members:
            found = SWATCHES[mark]
            parts.append(
                f"<span style='background:{found.fill};color:{found.ink}'>"
                f"{html.escape(found.meaning)}</span>"
            )
        parts.append("</p>")
    parts.append("</div>")
    return "\n".join(parts)


def report_html(
    title: str,
    tables: Sequence[Table],
    figures: Sequence[FigureSpec] = (),
    *,
    summary: Sequence[str] = (),
    warnings: Sequence[str] = (),
    m: int = 0,
) -> str:
    """The self-contained HTML page."""
    shown_tables = [t for t in tables if not (t.matrix and m > MATRIX_LIMIT)]
    parts = [
        "<!doctype html>",
        "<html lang='en'><head><meta charset='utf-8'>",
        "<meta name='viewport' content='width=device-width, initial-scale=1'>",
        f"<title>{html.escape(title)}</title><style>{CSS}</style></head><body>",
        f"<h1>{html.escape(title)}</h1>",
        f"<p class='meta'>{html.escape(TITLE)} · {DISPLAY_NAME} {html.escape(__version__)}</p>",
    ]
    for line in warnings:
        parts.append(f"<p class='warning'>⚠ {html.escape(line)}</p>")
    if summary:
        parts.append(
            "<ul>" + "".join(f"<li>{html.escape(line)}</li>" for line in summary) + "</ul>"
        )
    for table in shown_tables:
        parts.append(table_html(table))
    if figures:
        parts.append("<h2 id='figures'>Figures</h2>")
        for spec in figures:
            parts.append(f"<figure id='figure-{html.escape(spec.key)}'>{svg_of(spec)}</figure>")
    parts.append(legend_html(shown_tables))
    parts.append("</body></html>")
    return "\n".join(parts) + "\n"
