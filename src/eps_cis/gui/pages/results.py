"""Results page: every table of the workbook for the current run, the figures and the spheres.

Each tab carries the colour of its stage, as the workbook's sheet tabs do; the legend under the
tabs explains the colours of the table on show (ADR-021). The *Hyperspheres* tab explores Steps
1–6 object by object and iteration by iteration; a double click on an object's or an iteration's
row opens it there.
"""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import QModelIndex
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QLabel, QTabWidget, QVBoxLayout, QWidget

from eps_cis.export.figures import FigureSpec, figure, run_figures
from eps_cis.export.tables import Table, run_tables
from eps_cis.export.theme import STAGES, stage_of
from eps_cis.gui.pages.explorer import SpheresExplorer
from eps_cis.gui.state import AppState
from eps_cis.gui.widgets import FigureView, Legend, Page, TableView, swatch_icon
from eps_cis.notation import object_name
from eps_cis.services.experiment import ExperimentResult

TAB_NAMES = {
    "parameters": "Parameters",
    "dataset": "Dataset",
    "normalized": "Step 0 · scaled",
    "distances": "ρ",
    "distances_quantitative": "ρ_I",
    "distances_nominal": "ρ_J",
    "ranks": "Neighbour ranks",
    "characteristics": "Step 1 · g, r, 1/r",
    "closeness": "ε-closeness",
    "spheres": "Sphere matrix",
    "spheres_step1": "Spheres (Step 1)",
    "queue": "Step 2 · queue",
    "trace": "Trace",
    "cases": "Cases",
    "output": "R and D",
    "composition": "Composition",
    "map": "2-D map",
    "readings": "Readings",
    "sweep": "k sweep",
}
"""Tab titles per table key; an iteration's table is ``t = 1``, ``t = 2``, …"""
FIGURE_NAMES = {
    "map": "2-D map of R and D (classical MDS of ρ)",
    "radii": "r of every object, in the Step 2 order",
    "sizes": "|D| and |R| by iteration",
    "windows": "The ε-window of every object",
    "strips": "Neighbourhood strips (Step 1)",
}
"""What every figure of a run shows; the per-object and per-iteration ones are named below."""
EXPLORER = "explorer"
"""The key of the *Hyperspheres* tab (:meth:`ResultsPage.show_tab`)."""
FIGURES = "figures"
"""The key of the *Figures* tab."""


def tab_name(key: str) -> str:
    """The title of a table's tab."""
    if key.startswith("iteration_"):
        return f"t = {key.removeprefix('iteration_')}"
    return TAB_NAMES.get(key, key)


def figure_name(key: str) -> str:
    """The name of a run figure in the figure list."""
    if key.startswith("object-"):
        return f"Sphere of influence of {object_name(int(key.removeprefix('object-')) - 1)}"
    if key.startswith("iteration-"):
        return f"Iteration {key.removeprefix('iteration-')} as spheres"
    return FIGURE_NAMES.get(key, key)


class ResultsPage(Page):
    """The current run, table by table — the sheets of the ε-CIS workbook."""

    title = "Results"
    explanation = (
        "Every table of the ε-CIS workbook for the current run; a tab's square is the colour of "
        "its stage. Column headers are coloured by what they hold (feature type, target, g and r, "
        "1/r, parameter) and cells by what they mean (R — selected (removed), D — the reduced "
        "sample, Sᵢ, a member of L, blocked, …) — the legend under the tabs explains the table on "
        "show; hover a cell for its exact value. Double-click an object or an iteration to see "
        "its spheres."
    )

    def __init__(self, state: AppState, parent: QWidget | None = None) -> None:
        """The tabs, filled when a run arrives."""
        super().__init__(parent)
        self.state = state
        self.empty = QLabel("Run ε-CIS to see its results.")
        self.content.addWidget(self.empty)
        self.tabs = QTabWidget()
        self.tabs.setUsesScrollButtons(True)
        self.content.addWidget(self.tabs, 1)
        self.legend = Legend()
        self.content.addWidget(self.legend)
        self.views: dict[str, TableView] = {}
        self.tables: dict[str, Table] = {}
        self.specs: dict[str, FigureSpec] = {}
        self.figure_choice = QComboBox()
        self.figure_view = FigureView()
        self.figures_page = QWidget(self)  # owned by the page while no run is on show
        self.figures_page.hide()
        figures_layout = QVBoxLayout(self.figures_page)
        choice_row = QHBoxLayout()
        choice_row.addWidget(QLabel("Figure:"))
        choice_row.addWidget(self.figure_choice)
        choice_row.addStretch(1)
        figures_layout.addLayout(choice_row)
        figures_layout.addWidget(self.figure_view, 1)
        self.explorer = SpheresExplorer(self)
        self.explorer.hide()
        self.tabs.currentChanged.connect(lambda _: self._explain())
        self.figure_choice.currentIndexChanged.connect(lambda _: self.draw())
        state.resultChanged.connect(self._show)
        state.analysisChanged.connect(lambda: self._show(self.state.result))
        self._show(state.result)

    def _clear(self) -> None:
        """Delete the table tabs of the previous run; the figures and the explorer stay."""
        self.views.clear()
        self.tables.clear()
        while self.tabs.count():
            page = self.tabs.widget(0)
            self.tabs.removeTab(0)
            if page is not None and page not in (self.figures_page, self.explorer):
                page.deleteLater()

    def _show(self, result: ExperimentResult | None) -> None:
        current = self.current_key()
        self._clear()
        self.empty.setVisible(result is None)
        self.tabs.setVisible(result is not None)
        if result is None:
            self.legend.show_table(None)
            self.explorer.show_result(None)
            self.specs.clear()
            self.figure_choice.clear()
            return
        tables = run_tables(result, readings=self.state.readings or (), sweep=self.state.sweep)
        for table in tables:
            view = TableView()
            view.show_table(table)
            self.views[table.key] = view
            self.tables[table.key] = table
            index = self.tabs.addTab(view, tab_name(table.key))
            stage = stage_of(table.sheet)
            if stage is not None:
                self.tabs.setTabIcon(index, swatch_icon(stage.colour))
                self.tabs.setTabToolTip(index, f"{table.title}\nStage: {stage.name}")
            view.doubleClicked.connect(self._opener(table.key))
        index = self.tabs.addTab(self.figures_page, "Figures")
        self.tabs.setTabIcon(index, swatch_icon(STAGES["result"].colour))
        if self.explorer.result is not result:
            self.explorer.show_result(result)
        index = self.tabs.addTab(self.explorer, "Hyperspheres")
        self.tabs.setTabIcon(index, swatch_icon(STAGES["steps"].colour))
        self.tabs.setTabToolTip(index, "Steps 1–6 as spheres, object by object and step by step")
        self._fill_figures(result)
        if current:
            self.show_tab(current)
        self._explain()

    def _fill_figures(self, result: ExperimentResult) -> None:
        specs = {spec.key: spec for spec in run_figures(result)}
        if specs.keys() == self.specs.keys() and self.figure_choice.count():
            self.specs = specs
            self.draw()
            return
        self.specs = specs
        self.figure_choice.blockSignals(True)
        self.figure_choice.clear()
        for key in specs:
            self.figure_choice.addItem(figure_name(key), key)
        self.figure_choice.blockSignals(False)
        self.draw()

    def _opener(self, key: str) -> Callable[[QModelIndex], None]:
        def open_row(cell: QModelIndex) -> None:
            self.open_spheres(key, cell.row())

        return open_row

    def current_key(self) -> str | None:
        """The key of the tab on show (a table key, ``figures`` or ``explorer``)."""
        page = self.tabs.currentWidget()
        if page is self.figures_page:
            return FIGURES
        if page is self.explorer:
            return EXPLORER
        return next((key for key, view in self.views.items() if view is page), None)

    def _explain(self) -> None:
        """The legend of the table on show (figures and the explorer carry their own)."""
        key = self.current_key()
        self.legend.show_table(self.tables.get(key) if key else None)

    def draw(self) -> None:
        """Draw the chosen figure of the run."""
        key = self.figure_choice.currentData()
        spec = self.specs.get(str(key)) if key is not None else None
        if spec is not None:
            self.figure_view.show_figure(figure(spec))

    def open_spheres(self, key: str, row: int) -> bool:
        """Show the spheres of the object or the iteration of a table row; ``False`` if none."""
        result = self.state.result
        table = self.tables.get(key)
        if result is None or table is None or not 0 <= row < len(table.rows):
            return False
        cells = table.rows[row]
        if key.startswith("iteration_"):
            self.explorer.show_iteration(int(key.removeprefix("iteration_")))
        elif key == "trace" and isinstance(cells[0], int):
            self.explorer.show_iteration(cells[0])
        else:
            names = [object_name(i) for i in range(result.dataset.m)]
            found = next((str(cell) for cell in cells[:2] if str(cell) in names), None)
            if found is None:
                return False
            self.explorer.show_object(names.index(found))
        self.show_tab(EXPLORER)
        return True

    def show_tab(self, key: str) -> None:
        """Bring the tab of table ``key`` (or ``figures``, or ``explorer``) to the front."""
        if key == FIGURES:
            self.tabs.setCurrentWidget(self.figures_page)
        elif key == EXPLORER:
            self.tabs.setCurrentWidget(self.explorer)
        elif key in self.views:
            self.tabs.setCurrentWidget(self.views[key])
