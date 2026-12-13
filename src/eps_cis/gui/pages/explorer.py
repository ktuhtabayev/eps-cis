r"""The hypersphere explorer of the Results page: Steps 1–6 as spheres, step by step.

The sheets *Hyperspheres (Step 1)* and *Hyperspheres (Iterations)* of the six-object example, object
by object and iteration by iteration. The *object* view draws the sphere of influence (Sᵢ, r(Sᵢ))
with every other object at its true distance; the *iteration* view draws the selected Sᵢ with the
spheres of D around it — the members of L solid, the blocked dotted — up to Step 6, R and D. Step
through them with ◀ ▶ or *Play*. The figures and tables are the exporters' own (ADR-022): the
explorer computes nothing.
"""

from __future__ import annotations

import html

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from eps_cis.core.hyperspheres import iteration_view
from eps_cis.export.figures import FigureSpec, draw_iteration, draw_radial, figure
from eps_cis.export.tables import Table, spheres_step1_table, trace_table
from eps_cis.gui.widgets import FigureView, Legend, TableView, hint
from eps_cis.notation import fixed, object_name, object_set
from eps_cis.services.experiment import ExperimentResult

VIEWS = (
    ("object", "The sphere of influence of an object (Step 1)"),
    ("iteration", "The spheres around Sᵢ in an iteration (Steps 2–6)"),
)
"""The views: key → name."""
PLAY_MILLISECONDS = 1500
"""How long *Play* shows every object or iteration."""
HELP = {
    "object": "Sᵢ in the centre, every other object at its true distance ρ (scaled by the "
    "largest). The circle is the sphere of influence (Sᵢ, r(Sᵢ)) through the farthest ε-close "
    "object; filled circles are ε-close in y (|yᵢ − yⱼ| < ε), triangles ε-far.",
    "iteration": "The selected Sᵢ in the centre, every Sⱼ at ρ(Sⱼ, Sᵢ) with its sphere of radius "
    "|r(Sⱼ)|: solid gold — the spheres that hold Sᵢ with g > 1 (L); dashed — the rest of D; "
    "dotted — blocked (r < 0). Crosses are already in R. The last step is Step 6: R and D.",
}


class SpheresExplorer(QWidget):
    """Steps 1–6 as hyperspheres, object by object and iteration by iteration."""

    def __init__(self, parent: QWidget | None = None) -> None:
        """The controls, the figure, its summary and the table under it."""
        super().__init__(parent)
        self.result: ExperimentResult | None = None
        self.table: Table | None = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        row = QHBoxLayout()
        self.view_choice = QComboBox()
        for key, name in VIEWS:
            self.view_choice.addItem(name, key)
        self.previous_button = QPushButton("◀")
        self.previous_button.setToolTip("The previous object or iteration")
        self.item_choice = QComboBox()
        self.item_choice.setMinimumContentsLength(30)
        self.next_button = QPushButton("▶")
        self.next_button.setToolTip("The next object or iteration")
        self.play_button = QPushButton("Play")
        self.play_button.setObjectName("primary")
        self.play_button.setCheckable(True)
        self.play_button.setToolTip("Step through the objects or the iterations by themselves")
        row.addWidget(QLabel("View:"))
        row.addWidget(self.view_choice)
        row.addSpacing(12)
        for widget in (self.previous_button, self.item_choice, self.next_button, self.play_button):
            row.addWidget(widget)
        row.addStretch(1)
        layout.addLayout(row)
        self.help = hint("")
        layout.addWidget(self.help)

        splitter = QSplitter(Qt.Orientation.Vertical)
        upper = QSplitter(Qt.Orientation.Horizontal)
        self.figure_view = FigureView()
        upper.addWidget(self.figure_view)
        self.summary = QLabel()
        self.summary.setObjectName("note")
        self.summary.setWordWrap(True)
        self.summary.setTextFormat(Qt.TextFormat.RichText)
        self.summary.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self.summary.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.summary.setMinimumWidth(220)
        upper.addWidget(self.summary)
        upper.setStretchFactor(0, 3)
        upper.setStretchFactor(1, 1)
        upper.setSizes([900, 320])
        splitter.addWidget(upper)
        lower = QWidget()
        lower_layout = QVBoxLayout(lower)
        lower_layout.setContentsMargins(0, 4, 0, 0)
        self.table_view = TableView()
        self.legend = Legend()
        lower_layout.addWidget(self.table_view, 1)
        lower_layout.addWidget(self.legend)
        splitter.addWidget(lower)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        splitter.setSizes([480, 280])
        layout.addWidget(splitter, 1)

        self.timer = QTimer(self)
        self.timer.setInterval(PLAY_MILLISECONDS)
        self.timer.timeout.connect(self._advance)
        self.view_choice.currentIndexChanged.connect(lambda _: self._view_changed())
        self.item_choice.currentIndexChanged.connect(lambda _: self._draw())
        self.previous_button.clicked.connect(lambda: self.step(-1))
        self.next_button.clicked.connect(lambda: self.step(1))
        self.play_button.toggled.connect(self.play)
        self._view_changed()

    # ------------------------------------------------------------------ state

    @property
    def view(self) -> str:
        """The key of the view on show: ``object`` or ``iteration``."""
        return str(self.view_choice.currentData())

    def show_result(self, result: ExperimentResult | None) -> None:
        """Explore ``result`` (nothing for ``None``)."""
        self.play(False)
        self.result = result
        self._fill_items()
        self._draw()

    def show_object(self, i: int) -> None:
        """The sphere of influence of object ``i`` (0-based)."""
        self._select("object", i)

    def show_iteration(self, t: int) -> None:
        """Iteration ``t`` (1-based; one past the last: Step 6)."""
        self._select("iteration", t - 1)

    def _select(self, view: str, index: int) -> None:
        self.view_choice.setCurrentIndex(self.view_choice.findData(view))
        if 0 <= index < self.item_choice.count():
            self.item_choice.setCurrentIndex(index)

    def _view_changed(self) -> None:
        self.play(False)
        self.help.setText(HELP[self.view])
        self._fill_items()
        self._draw()

    def _fill_items(self) -> None:
        """The objects in index order, or the iterations and Step 6."""
        result = self.result
        for widget in (self.previous_button, self.item_choice, self.next_button, self.play_button):
            widget.setEnabled(result is not None)
        self.item_choice.blockSignals(True)
        self.item_choice.clear()
        if result is not None and self.view == "object":
            c = result.result.characteristics
            queued = {int(i): position for position, i in enumerate(c.order, start=1)}
            for i in range(result.dataset.m):
                where = f"queue {queued[i]}" if i in queued else "never queued (g = 1)"
                self.item_choice.addItem(
                    f"{object_name(i)}  ·  r {fixed(float(c.r[i]), 3)}  ·  g {int(c.g[i])}"
                    f"  ·  {where}",
                    i,
                )
        elif result is not None:
            for record in result.result.iterations:
                self.item_choice.addItem(
                    f"t = {record.t}  ·  Sᵢ = {object_name(record.selected)}  ·  "
                    f"Step {record.decision.value}",
                    record.t,
                )
            self.item_choice.addItem("Step 6  ·  stop: R and D", len(result.result.iterations) + 1)
        self.item_choice.blockSignals(False)

    # ------------------------------------------------------------------ stepping

    def step(self, direction: int) -> None:
        """Show the previous (−1) or the next (+1) object or iteration, round the end."""
        count = self.item_choice.count()
        if count:
            self.item_choice.setCurrentIndex((self.item_choice.currentIndex() + direction) % count)

    def play(self, on: bool) -> None:
        """Start or stop stepping by themselves."""
        if on and self.item_choice.count() > 1:
            if self.item_choice.currentIndex() == self.item_choice.count() - 1:
                self.item_choice.setCurrentIndex(0)
            self.timer.start()
        else:
            self.timer.stop()
            on = False
        if self.play_button.isChecked() != on:
            self.play_button.blockSignals(True)
            self.play_button.setChecked(on)
            self.play_button.blockSignals(False)
        self.play_button.setText("Pause" if on else "Play")

    def _advance(self) -> None:
        """One step of *Play*; it stops on the last object or at Step 6."""
        if self.item_choice.currentIndex() >= self.item_choice.count() - 1:
            self.play(False)
            return
        self.step(1)

    # ------------------------------------------------------------------ drawing

    def _draw(self) -> None:
        result = self.result
        if result is None:
            self.figure_view.clear()
            self.table_view.show_table(None)
            self.legend.show_table(None)
            self.summary.setText("Run ε-CIS to explore its spheres.")
            self.table = None
            return
        data = self.item_choice.currentData()
        if self.view == "object":
            i = int(data) if data is not None else 0
            spec = FigureSpec(
                f"object-{i + 1}", lambda ax, kind: draw_radial(ax, result, i, kind), 5.0, 5.0
            )
            table = spheres_step1_table(result)
            lines = self._object_lines(result, i)
        else:
            t = int(data) if data is not None else 1
            spec = FigureSpec(
                f"iteration-{t}", lambda ax, kind: draw_iteration(ax, result, t, kind), 5.0, 5.0
            )
            table = trace_table(result)
            lines = self._iteration_lines(result, t)
        self.figure_view.show_figure(figure(spec))
        self.table = table
        self.table_view.show_table(table)
        self.legend.show_table(table)
        self.summary.setText(
            f"<b>{html.escape(lines[0][1])}</b>"
            + "".join(
                f"<br>{html.escape(name)}: <b>{html.escape(value)}</b>" for name, value in lines[1:]
            )
        )

    @staticmethod
    def _object_lines(result: ExperimentResult, i: int) -> list[tuple[str, str]]:
        c = result.result.characteristics
        return [
            ("", f"The sphere of influence of {object_name(i)}"),
            ("y", f"{float(c.y[i]):g}"),
            ("g (ε-close objects, itself too)", str(int(c.g[i]))),
            ("r (farthest ε-close object)", fixed(float(c.r[i]), 4)),
            ("ε", fixed(c.epsilon, 4)),
            (
                "Ends in",
                "R · selected (removed)" if result.result.final.in_r[i] else "D · reduced sample",
            ),
        ]

    @staticmethod
    def _iteration_lines(result: ExperimentResult, t: int) -> list[tuple[str, str]]:
        run = result.result
        if t > len(run.iterations):
            return [
                ("", "Step 6 · stop — D has no object with r > 0"),
                ("R · selected (removed)", object_set(run.selected)),
                ("D = E₀ \\ R · reduced sample", object_set(run.reduced)),
            ]
        view = iteration_view(run, t)
        record = run.iterations[t - 1]
        return [
            ("", f"Iteration {t} · Sᵢ = {object_name(record.selected)}"),
            ("L", object_set(view.in_l.nonzero()[0])),
            ("Decision", record.decision.text),
            ("Counters lowered", object_set(view.decreased.nonzero()[0])),
            ("Removed to R", object_set(view.removed.nonzero()[0])),
            ("Queue left", str(record.queue_length)),
        ]
