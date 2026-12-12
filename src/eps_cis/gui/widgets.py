"""Reusable widgets: the page frame, titles, the ⚠ box, coloured tables, figures, the log.

A table paints every column header in the colour of what the column holds and every marked cell
in the colour of what it means; :class:`Legend` explains the colours a table uses and
:func:`chip` writes a name or a count in its mark's colours (ADR-021).
"""

from __future__ import annotations

import html
import logging
from collections.abc import Callable, Iterable

import shiboken6
from matplotlib.backends.backend_qt import NavigationToolbar2QT
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import QObject, QRect, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QGuiApplication,
    QIcon,
    QKeySequence,
    QPainter,
    QPalette,
    QPixmap,
    QShortcut,
)
from PySide6.QtWidgets import (
    QAbstractItemView,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QSizePolicy,
    QTableView,
    QVBoxLayout,
    QWidget,
)

from eps_cis.export.tables import Table
from eps_cis.export.theme import SWATCHES, legend
from eps_cis.gui.models import SCREEN_DECIMALS, TableModel
from eps_cis.log import KeyValueFormatter

LOGGER = "eps_cis"
"""The package's logger, shown on the Run page."""
COLUMN_LIMIT = 340
"""The widest a column opens (pixels)."""


def chip(text: str, mark: str, *, bold: bool = True) -> str:
    """Rich text: ``text`` in the tint and the ink of ``mark``."""
    found = SWATCHES[mark]
    weight = " font-weight:600;" if bold else ""
    return (
        f"<span style='background-color:{found.fill}; color:{found.ink};{weight}'>"
        f"&nbsp;{html.escape(text)}&nbsp;</span>"
    )


def swatch_icon(colour: str, size: int = 10) -> QIcon:
    """A small square of ``colour`` (the stage of a tab)."""
    pixmap = QPixmap(size, size)
    pixmap.fill(QColor(colour))
    return QIcon(pixmap)


def page_title(text: str) -> QLabel:
    """The heading of a page."""
    label = QLabel(text)
    label.setObjectName("pageTitle")
    return label


def hint(text: str, name: str = "pageHint") -> QLabel:
    """Small secondary text that wraps."""
    label = QLabel(text)
    label.setObjectName(name)
    label.setWordWrap(True)
    return label


def section_title(text: str) -> QLabel:
    """A heading inside a page."""
    label = QLabel(text)
    label.setObjectName("sectionTitle")
    return label


def badge(text: str = "", *, warning: bool = False) -> QLabel:
    """A small rounded label; ``warning`` gives it the ⚠ colours."""
    label = QLabel(text)
    label.setObjectName("warningBadge" if warning else "badge")
    label.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
    return label


def restyle(widget: QWidget) -> None:
    """Apply the style sheet again after a property or object name changed."""
    widget.style().unpolish(widget)
    widget.style().polish(widget)


class WarningBox(QFrame):
    """A ⚠ box for what must not be missed: a reading other than the literal text, a failure."""

    def __init__(self, text: str = "", parent: QWidget | None = None) -> None:
        """The box; it hides itself while it has no text."""
        super().__init__(parent)
        self.setObjectName("warningBox")
        layout = QHBoxLayout(self)
        layout.setContentsMargins(10, 7, 10, 7)
        self.label = QLabel()
        self.label.setWordWrap(True)
        self.label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.label)
        self.set_text(text)

    def set_text(self, text: str) -> None:
        """Show ``text``; an empty text hides the box."""
        self.label.setText(text)
        self.setVisible(bool(text))

    def text(self) -> str:
        """The text on show."""
        return self.label.text()


class Legend(QLabel):
    """What the colours of a table mean: one chip per mark, by section (ADR-021)."""

    def __init__(self, parent: QWidget | None = None) -> None:
        """An empty legend, hidden until it has marks."""
        super().__init__(parent)
        self.setObjectName("legend")
        self.setWordWrap(True)
        self.setTextFormat(Qt.TextFormat.RichText)
        self.marks: list[str] = []
        """The marks explained, in legend order."""
        self.setVisible(False)

    def show_marks(self, marks: Iterable[str | None]) -> None:
        """Explain ``marks``."""
        sections = legend(marks)
        self.marks = [mark for _, members in sections for mark in members]
        self.setText(
            " &nbsp; ".join(
                f"{html.escape(title)}: "
                + " ".join(chip(SWATCHES[mark].meaning, mark) for mark in members)
                for title, members in sections
            )
        )
        self.setVisible(bool(sections))

    def show_table(self, table: Table | None) -> None:
        """Explain the colours of ``table`` (nothing for ``None``)."""
        self.show_marks(table.used_marks() if table is not None else ())


class RoleHeader(QHeaderView):
    """A horizontal header that paints a column in the colour of what it holds."""

    def __init__(self, parent: QWidget | None = None) -> None:
        """Unmarked columns keep the style sheet's look."""
        super().__init__(Qt.Orientation.Horizontal, parent)

    def paintSection(self, painter: QPainter, rect: QRect, logicalIndex: int) -> None:
        """Fill a marked column's header with its tint and write its title in its ink."""
        model = self.model()
        found = model.header_swatch(logicalIndex) if isinstance(model, TableModel) else None
        if found is None or not rect.isValid():
            super().paintSection(painter, rect, logicalIndex)
            return
        painter.save()
        painter.fillRect(rect, QColor(found.fill))
        painter.setPen(self.palette().color(QPalette.ColorRole.Mid))
        painter.drawLine(rect.topRight(), rect.bottomRight())
        painter.drawLine(rect.bottomLeft(), rect.bottomRight())
        font = painter.font()
        font.setBold(True)
        painter.setFont(font)
        painter.setPen(QColor(found.ink))
        title = str(model.headerData(logicalIndex, Qt.Orientation.Horizontal) or "")
        area = rect.adjusted(8, 0, -8, 0)
        title = painter.fontMetrics().elidedText(title, Qt.TextElideMode.ElideRight, area.width())
        painter.drawText(
            area, int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter), title
        )
        painter.restore()


class TableView(QTableView):
    """A read-only view of an exporter's :class:`~eps_cis.export.tables.Table`."""

    def __init__(self, parent: QWidget | None = None) -> None:
        """An empty view: alternating rows, row selection, Ctrl+C copies the selection."""
        super().__init__(parent)
        self.setHorizontalHeader(RoleHeader(self))
        self.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.setAlternatingRowColors(True)
        self.setWordWrap(False)
        self.setSortingEnabled(False)  # the six-object example's order
        header = self.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        header.setDefaultAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        self.verticalHeader().setVisible(False)
        self.verticalHeader().setDefaultSectionSize(24)
        QShortcut(QKeySequence.StandardKey.Copy, self, self.copy_selection)
        self.table: Table | None = None

    def show_table(self, table: Table | None, decimals: int = SCREEN_DECIMALS) -> None:
        """Show ``table`` (nothing for ``None``); columns fit their content up to a limit."""
        previous = self.model()
        self.table = table
        if table is None:
            self.setModel(None)
        else:
            self.setModel(TableModel(table, decimals, self))  # owned by the view
        if previous is not None:
            previous.deleteLater()
        if table is None:
            self.setToolTip("")
            return
        self.resizeColumnsToContents()
        for column in range(len(table.columns)):
            if self.columnWidth(column) > COLUMN_LIMIT:
                self.setColumnWidth(column, COLUMN_LIMIT)
        self.setToolTip(table.note)

    def copy_selection(self) -> str:
        """Copy the selected cells as tab-separated text (for Excel); returns the text."""
        model = self.model()
        indexes = sorted(self.selectedIndexes(), key=lambda i: (i.row(), i.column()))
        if model is None or not indexes:
            return ""
        rows: dict[int, dict[int, str]] = {}
        for index in indexes:
            rows.setdefault(index.row(), {})[index.column()] = str(model.data(index) or "")
        columns = sorted({c for row in rows.values() for c in row})
        text = "\n".join("\t".join(rows[r].get(c, "") for c in columns) for r in sorted(rows))
        QGuiApplication.clipboard().setText(text)
        return text


class FigureView(QWidget):
    """A matplotlib figure on a Qt canvas, with the navigation toolbar."""

    def __init__(self, parent: QWidget | None = None) -> None:
        """An empty figure."""
        super().__init__(parent)
        self.canvas = FigureCanvasQTAgg(Figure())  # type: ignore[no-untyped-call]
        self.toolbar = NavigationToolbar2QT(self.canvas, self)  # type: ignore[no-untyped-call]
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.toolbar)
        layout.addWidget(self.canvas, 1)

    def show_figure(self, figure: Figure) -> None:
        """Show ``figure``, sized to the canvas once the canvas is on screen.

        The exporters make their figures outside pyplot, so the figure on show before is released
        as soon as the canvas lets go of it.
        """
        figure.set_canvas(self.canvas)
        self.canvas.figure = figure
        width, height = self.canvas.width(), self.canvas.height()
        if self.canvas.isVisible() and width > 1 and height > 1:
            ratio = float(self.canvas.device_pixel_ratio)
            figure.set_size_inches(
                width * ratio / figure.dpi, height * ratio / figure.dpi, forward=False
            )
        self.canvas.draw_idle()  # type: ignore[no-untyped-call]

    @property
    def figure(self) -> Figure:
        """The figure on show."""
        return self.canvas.figure

    def clear(self) -> None:
        """Show an empty figure."""
        self.show_figure(Figure())


class Page(QWidget):
    """A page of the workflow: a heading, a hint and the content."""

    title = "Page"
    """The sidebar entry and the heading."""
    explanation = ""
    """The hint under the heading."""

    def __init__(self, parent: QWidget | None = None) -> None:
        """The heading row and the hint; a page adds its widgets to :attr:`content`."""
        super().__init__(parent)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(18, 14, 18, 12)
        outer.setSpacing(8)
        self.header = QHBoxLayout()
        self.header.addWidget(page_title(self.title))
        self.header.addStretch(1)
        outer.addLayout(self.header)
        if self.explanation:
            outer.addWidget(hint(self.explanation))
        self.content = QVBoxLayout()
        self.content.setSpacing(8)
        outer.addLayout(self.content, 1)


class LogBridge(QObject):
    """Forwards the package's log records to a widget, thread-safe through a signal."""

    record = Signal(str)

    def __init__(self, parent: QObject | None = None) -> None:
        """Not attached yet; :meth:`attach` installs the handler."""
        super().__init__(parent)
        self._handler: logging.Handler | None = None

    def attach(self, sink: Callable[[str], None], level: int = logging.INFO) -> None:
        """Send every record of the package's logger at ``level`` or above to ``sink``."""
        self.record.connect(sink)
        bridge = self

        class _Handler(logging.Handler):
            def emit(self, record: logging.LogRecord) -> None:
                if shiboken6.isValid(bridge):  # records of a worker after the window is gone
                    bridge.record.emit(self.format(record))

        handler = _Handler(level)
        handler.setFormatter(
            KeyValueFormatter("%(asctime)s %(levelname)-7s %(message)s", "%H:%M:%S")
        )
        logger = logging.getLogger(LOGGER)
        logger.addHandler(handler)
        # a window deleted without closing (a test, the self-test) must not leave its handler
        self.destroyed.connect(lambda: logger.removeHandler(handler))
        if logger.level == logging.NOTSET or logger.level > level:
            logger.setLevel(level)
        self._handler = handler

    def detach(self) -> None:
        """Remove the handler."""
        if self._handler is not None:
            logging.getLogger(LOGGER).removeHandler(self._handler)
            self._handler = None
