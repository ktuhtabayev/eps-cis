"""The Qt model of an exporter's plain table, its marks turned into colours.

What a cell or a column means is the table's *mark* (:mod:`eps_cis.export.tables`);
:mod:`eps_cis.export.theme` gives every mark the colours the Excel workbook, the HTML report and
the figures use, so a table looks the same on screen and in every export (ADR-021).
"""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import QAbstractTableModel, QModelIndex, QObject, QPersistentModelIndex, Qt
from PySide6.QtGui import QBrush, QColor, QFont

from eps_cis.export.tables import Table
from eps_cis.export.text import shown
from eps_cis.export.theme import Swatch, swatch

Index = QModelIndex | QPersistentModelIndex
SCREEN_DECIMALS = 6
"""Floats on screen; the tooltip shows the exported precision."""
EXACT_DECIMALS = 10
"""The precision of the tooltips (the distances' rounding)."""


class TableModel(QAbstractTableModel):
    """A read-only view of a :class:`~eps_cis.export.tables.Table`."""

    def __init__(
        self, table: Table, decimals: int = SCREEN_DECIMALS, parent: QObject | None = None
    ) -> None:
        """Show ``table`` with floats rounded to ``decimals``.

        Give the view as ``parent``: Qt then frees the model with its view, never while the view
        still shows it.
        """
        super().__init__(parent)
        self.table = table
        self.decimals = decimals
        self._bold = QFont()
        self._bold.setBold(True)

    def rowCount(self, parent: Index = QModelIndex()) -> int:  # noqa: B008 - Qt's signature
        """The number of rows."""
        return 0 if parent.isValid() else len(self.table.rows)

    def columnCount(self, parent: Index = QModelIndex()) -> int:  # noqa: B008 - Qt's signature
        """The number of columns."""
        return 0 if parent.isValid() else len(self.table.columns)

    def cell_swatch(self, row: int, column: int) -> Swatch | None:
        """The colours of a cell (what it means)."""
        return swatch(self.table.mark(row, column))

    def header_swatch(self, column: int) -> Swatch | None:
        """The colours of a column header (what kind of quantity the column holds)."""
        return swatch(self.table.header_mark(column))

    def data(self, index: Index, role: int = Qt.ItemDataRole.DisplayRole) -> Any:
        """The text, colours, alignment and tooltip of a cell."""
        if not index.isValid():
            return None
        value = self.table.rows[index.row()][index.column()]
        colours = self.cell_swatch(index.row(), index.column())
        if role == Qt.ItemDataRole.DisplayRole:
            return shown(value, self.decimals)
        if role == Qt.ItemDataRole.ToolTipRole:
            parts = [shown(value, EXACT_DECIMALS)]
            if colours is not None:
                parts.append(colours.meaning)
            return " · ".join(part for part in parts if part)
        if role == Qt.ItemDataRole.BackgroundRole and colours is not None:
            return QBrush(QColor(colours.fill))
        if role == Qt.ItemDataRole.ForegroundRole and colours is not None:
            return QBrush(QColor(colours.ink))
        if role == Qt.ItemDataRole.TextAlignmentRole:
            numeric = isinstance(value, int | float) and not isinstance(value, bool)
            side = Qt.AlignmentFlag.AlignRight if numeric else Qt.AlignmentFlag.AlignLeft
            return int(side | Qt.AlignmentFlag.AlignVCenter)
        if role == Qt.ItemDataRole.FontRole and index.column() == 0:
            return self._bold
        return None

    def headerData(
        self, section: int, orientation: Qt.Orientation, role: int = Qt.ItemDataRole.DisplayRole
    ) -> Any:
        """The column titles, with what their colour means; rows are numbered."""
        if orientation == Qt.Orientation.Vertical:
            return str(section + 1) if role == Qt.ItemDataRole.DisplayRole else None
        if role == Qt.ItemDataRole.DisplayRole:
            return self.table.columns[section]
        if role == Qt.ItemDataRole.ToolTipRole:
            colours = self.header_swatch(section)
            title = self.table.columns[section]
            return f"{title}\n{colours.meaning}" if colours is not None else title
        return None
