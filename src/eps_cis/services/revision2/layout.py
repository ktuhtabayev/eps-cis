"""The printed width of a table, so that the supplement fits on A4 (ADR-040).

No typesetting program is needed: the width of every cell is measured with the metrics of the serif
font (Times New Roman where it is installed) at the size of the table.
"""

from __future__ import annotations

from functools import lru_cache

from matplotlib.font_manager import FontProperties, findfont, get_font

from eps_cis.services.revision2.sheets import Sheet

POINTS = {"tiny": 6.0, "scriptsize": 7.0, "footnotesize": 8.0, "small": 9.0}
"""The LaTeX sizes at a 10 pt text."""
CM_PER_POINT = 2.54 / 72.27
PORTRAIT = 16.0
"""The text width of an A4 page with margins of 2.5 cm, in cm."""
LANDSCAPE = 24.7
"""The text width of the same page turned."""


SAME_WIDTH = str.maketrans({"∈": "C"})
"""Characters that the font lacks → one as wide as them in a mathematical font."""


@lru_cache(maxsize=4096)
def text_points(text: str, size: float) -> float:
    """The width of a text in points."""
    font = get_font(findfont(FontProperties(family=["Times New Roman", "DejaVu Serif"])))
    font.set_size(size, 72)
    font.set_text(text.translate(SAME_WIDTH))
    return float(font.get_width_height()[0]) / 64


def table_width(sheet: Sheet) -> float:
    """The width of the table in cm (a column that wraps has its given width)."""
    size = POINTS[sheet.size]
    total = 0.0
    for column in range(len(sheet.head)):
        if column in sheet.widths:
            total += sheet.widths[column] / CM_PER_POINT
            continue
        cells = [sheet.head[column], *(row[column] for row in sheet.rows)]
        total += max(text_points(cell, size) for cell in cells)
    total += 2 * sheet.separation * (len(sheet.head) - 1)
    return total * CM_PER_POINT


def place(sheet: Sheet) -> float:
    """Set portrait or landscape by the width; return the width in cm."""
    width = table_width(sheet)
    if not sheet.paper:
        sheet.landscape = width > PORTRAIT
    return width


__all__ = ["LANDSCAPE", "PORTRAIT", "place", "table_width", "text_points"]
