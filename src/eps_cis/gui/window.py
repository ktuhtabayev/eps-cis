"""The main window: a sidebar of pages, the menus, the status bar.

Dataset → Configure → Run → Results → Readings → Training samples → Export, around one shared
:class:`~eps_cis.gui.state.AppState`. The View menu switches the theme (light, dark, system) and
the zoom; both are remembered with the window geometry (:mod:`eps_cis.gui.settings`).
"""

from __future__ import annotations

import html
import sys
from collections.abc import Callable
from importlib.metadata import PackageNotFoundError, metadata
from pathlib import Path

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QAction, QActionGroup, QCloseEvent, QDesktopServices, QKeySequence
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QMainWindow,
    QMessageBox,
    QStackedWidget,
    QWidget,
)

from eps_cis import DISPLAY_NAME, PROBLEM_TITLE, TITLE, __version__
from eps_cis.errors import EpsCISError
from eps_cis.gui import DOCUMENTATION_FOLDER
from eps_cis.gui.pages.configure import ConfigurePage
from eps_cis.gui.pages.dataset import DatasetPage
from eps_cis.gui.pages.export import ExportPage
from eps_cis.gui.pages.readings import ReadingsPage
from eps_cis.gui.pages.results import ResultsPage
from eps_cis.gui.pages.run import RunPage
from eps_cis.gui.pages.training import TrainingPage
from eps_cis.gui.settings import Settings
from eps_cis.gui.state import AppState
from eps_cis.gui.theme import FONT_SCALES, ThemeName, apply_theme
from eps_cis.gui.widgets import Page
from eps_cis.services.runs import load_run

APP_TITLE = "ε-CIS — ε-Compactness Instance Selection"
"""The application's name."""
WINDOW_TITLE = f"{DISPLAY_NAME} {__version__} — ε-Compactness Instance Selection"
"""The window title, with the version."""


def local_documentation() -> Path | None:
    """The documentation shipped with the executable (``documentation/index.html`` beside it).

    ``None`` when the application is not frozen or the copy is missing.
    """
    if not getattr(sys, "frozen", False):
        return None
    index = Path(sys.executable).parent / DOCUMENTATION_FOLDER / "index.html"
    return index if index.is_file() else None


def documentation_url() -> str:
    """The documentation: the copy beside the executable, else the package's URL.

    The copy is read offline; without it, the package's ``Documentation`` (or ``Repository``)
    URL from its metadata.
    """
    local = local_documentation()
    if local is not None:
        return local.as_uri()
    try:
        urls = metadata("eps-cis").get_all("Project-URL") or []
    except PackageNotFoundError:  # pragma: no cover - the package is always installed
        urls = []
    found = dict(entry.split(", ", 1) for entry in urls if ", " in entry)
    return found.get("Documentation") or found.get("Repository") or ""


class MainWindow(QMainWindow):
    """Dataset → Configure → Run → Results → Readings → Training samples → Export."""

    def __init__(self, state: AppState | None = None, settings: Settings | None = None) -> None:
        """Build the window around ``state`` and restore the appearance of the last session."""
        super().__init__()
        self.state = state or AppState(self)
        self.settings = settings or Settings()
        self.theme = self.settings.theme
        self.font_scale = self.settings.font_scale
        self.setWindowTitle(WINDOW_TITLE)

        report = self.report
        self.dataset_page = DatasetPage(self.state, report)
        self.configure_page = ConfigurePage(self.state, report)
        self.run_page = RunPage(self.state, report)
        self.results_page = ResultsPage(self.state)
        self.readings_page = ReadingsPage(self.state, report)
        self.training_page = TrainingPage(self.state, report)
        self.export_page = ExportPage(self.state, report)
        self.pages: list[Page] = [
            self.dataset_page,
            self.configure_page,
            self.run_page,
            self.results_page,
            self.readings_page,
            self.training_page,
            self.export_page,
        ]
        self.sidebar = QListWidget()
        self.sidebar.setObjectName("sidebar")
        self.sidebar.setFixedWidth(184)
        self.stack = QStackedWidget()
        for number, page in enumerate(self.pages, start=1):
            self.sidebar.addItem(f"{number}  {page.title}")
            self.stack.addWidget(page)
        self.sidebar.currentRowChanged.connect(self.stack.setCurrentIndex)
        self.sidebar.setCurrentRow(0)
        central = QWidget()
        layout = QHBoxLayout(central)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self.sidebar)
        layout.addWidget(self.stack, 1)
        self.setCentralWidget(central)

        self.status_dataset = QLabel()
        self.status_reading = QLabel()
        self.status_result = QLabel()
        self.status_zoom = QLabel()
        for label in (self.status_dataset, self.status_reading):
            self.statusBar().addWidget(label)
        self.statusBar().addPermanentWidget(self.status_result)
        self.statusBar().addPermanentWidget(self.status_zoom)
        self._menus()
        self.state.datasetChanged.connect(lambda _: self._status())
        self.state.configChanged.connect(lambda _: self._status())
        self.state.resultChanged.connect(lambda _: self._status())
        self._status()
        geometry = self.settings.geometry()
        if geometry is not None:
            self.restoreGeometry(geometry)
        else:
            self.resize(1360, 860)
        self.apply_appearance()

    # ------------------------------------------------------------------ menus

    def _action(
        self,
        text: str,
        slot: Callable[[], object],
        shortcut: str | QKeySequence | QKeySequence.StandardKey | None = None,
    ) -> QAction:
        action = QAction(text, self)
        if shortcut is not None:
            action.setShortcut(QKeySequence(shortcut))
        action.triggered.connect(slot)
        return action

    def _menus(self) -> None:
        bar = self.menuBar()
        file_menu = bar.addMenu("&File")
        file_menu.addAction(
            self._action("Open a dataset file…", self.dataset_page._choose_file, "Ctrl+O")
        )
        file_menu.addAction(self._action("Open a configuration…", self._choose_config))
        file_menu.addAction(
            self._action("Save the configuration…", self.configure_page.choose_save, "Ctrl+S")
        )
        file_menu.addAction(self._action("Open a run folder…", self._choose_run))
        file_menu.addSeparator()
        file_menu.addAction(self._action("Quit", self.close, QKeySequence.StandardKey.Quit))

        run_menu = bar.addMenu("&Run")
        self.run_action = self._action("Run ε-CIS", self._run, "F5")
        run_menu.addAction(self.run_action)
        run_menu.addAction(self._action("Compare the 16 readings", self._compare))
        run_menu.addAction(self._action("Sweep k", self._sweep))
        run_menu.addAction(self._action("Evaluate R and D", self._evaluate))
        run_menu.addAction(self._action("Export", self._export, "Ctrl+E"))

        view_menu = bar.addMenu("&View")
        self.theme_actions: dict[ThemeName, QAction] = {}
        group = QActionGroup(self)
        for name, text in (
            (ThemeName.LIGHT, "Light theme"),
            (ThemeName.DARK, "Dark theme"),
            (ThemeName.SYSTEM, "System theme"),
        ):
            action = QAction(text, self, checkable=True)
            action.setChecked(name is self.theme)
            action.triggered.connect(self._theme_setter(name))
            group.addAction(action)
            view_menu.addAction(action)
            self.theme_actions[name] = action
        view_menu.addSeparator()
        view_menu.addAction(
            self._action("Zoom in", lambda: self.zoom(1), QKeySequence.StandardKey.ZoomIn)
        )
        view_menu.addAction(
            self._action("Zoom out", lambda: self.zoom(-1), QKeySequence.StandardKey.ZoomOut)
        )
        view_menu.addAction(self._action("Actual size", lambda: self.set_font_scale(1.0), "Ctrl+0"))
        view_menu.addSeparator()
        for number, page in enumerate(self.pages, start=1):
            view_menu.addAction(self._action(page.title, self._goer(page), f"Ctrl+{number}"))

        help_menu = bar.addMenu("&Help")
        help_menu.addAction(self._action("Documentation", self.open_documentation, "F1"))
        help_menu.addAction(self._action(f"About {DISPLAY_NAME}", self._about))

    def _theme_setter(self, name: ThemeName) -> Callable[[], None]:
        return lambda: self.set_theme(name)

    def _goer(self, page: Page) -> Callable[[], None]:
        return lambda: self.go_to(page)

    # ------------------------------------------------------------------ navigation

    def go_to(self, page: Page) -> None:
        """Show ``page``."""
        self.sidebar.setCurrentRow(self.pages.index(page))

    def current_page(self) -> Page:
        """The page on show."""
        return self.pages[self.stack.currentIndex()]

    def _run(self) -> None:
        self.go_to(self.run_page)
        self.run_page.start()

    def _compare(self) -> None:
        self.go_to(self.readings_page)
        self.readings_page.compare()

    def _sweep(self) -> None:
        self.go_to(self.readings_page)
        self.readings_page.sweep()

    def _evaluate(self) -> None:
        self.go_to(self.training_page)
        self.training_page.evaluate()

    def _export(self) -> None:
        self.go_to(self.export_page)
        self.export_page.export()

    # ------------------------------------------------------------------ files

    def _choose_config(self) -> None:
        path = self.configure_page.choose_open()
        if path is not None:
            self.open_config(path)

    def open_config(self, path: Path) -> bool:
        """Open a configuration file and the dataset it names."""
        config = self.configure_page.open(path)
        if config is None:
            return False
        self.dataset_page.load_config(config.dataset, path.parent)
        self.configure_page.show_config(
            self.state.config.model_copy(update={"dataset": config.dataset})
        )
        return True

    def _choose_run(self) -> None:
        folder = QFileDialog.getExistingDirectory(
            self, "Open a run folder", str(self.run_page.runs_dir)
        )
        if folder:
            self.open_run(Path(folder))

    def open_run(self, folder: Path) -> bool:
        """Repeat a saved run, check it and show it."""
        try:
            result = load_run(folder)
        except EpsCISError as error:
            self.report("Cannot open the run", str(error))
            return False
        self.state.set_dataset(result.dataset)
        self.configure_page.show_config(result.config)
        self.state.set_result(result, saved=str(folder))
        self.go_to(self.results_page)
        return True

    # ------------------------------------------------------------------ appearance

    def set_theme(self, name: ThemeName | str) -> None:
        """Switch the theme and remember it."""
        self.theme = ThemeName(name)
        self.settings.theme = self.theme
        self.theme_actions[self.theme].setChecked(True)
        self.apply_appearance()

    def set_font_scale(self, scale: float) -> None:
        """Set the zoom (one of :data:`~eps_cis.gui.theme.FONT_SCALES`) and remember it."""
        self.font_scale = min(FONT_SCALES, key=lambda step: abs(step - scale))
        self.settings.font_scale = self.font_scale
        self.apply_appearance()

    def zoom(self, direction: int) -> None:
        """One zoom step up (+1) or down (−1)."""
        index = FONT_SCALES.index(self.font_scale) + direction
        self.set_font_scale(FONT_SCALES[max(0, min(index, len(FONT_SCALES) - 1))])

    def apply_appearance(self) -> None:
        """Apply the theme and the zoom to the application."""
        app = QApplication.instance()
        if isinstance(app, QApplication):
            apply_theme(app, self.theme, self.font_scale)
        self.status_zoom.setText(f"zoom {round(self.font_scale * 100)} %")

    # ------------------------------------------------------------------ status and help

    def _status(self) -> None:
        dataset = self.state.dataset
        config = self.state.config
        self.status_dataset.setText(
            f"{dataset.name} · m = {dataset.m}" if dataset is not None else "no dataset"
        )
        readings = config.readings
        flag = "" if readings.literal else " ⚠"
        self.status_reading.setText(f"k = {config.k} · reading {readings.code}{flag}")
        result = self.state.result
        self.status_result.setText(
            f"|R| = {result.result.selected.size} · |D| = {result.result.reduced.size}"
            if result is not None
            else ""
        )

    def open_documentation(self) -> str:
        """Open the documentation in the browser; returns its URL ("" when there is none)."""
        url = documentation_url()
        if url:
            QDesktopServices.openUrl(QUrl(url))
        else:
            self.report("No documentation", "The documentation URL is not known.")
        return url

    def about_text(self) -> str:
        """The text of Help → About."""
        return (
            f"<b>{html.escape(APP_TITLE)}</b><br>version {html.escape(__version__)}<br><br>"
            f"{html.escape(TITLE)} — «{html.escape(PROBLEM_TITLE)}». Every object Sᵢ gets the "
            "number g(Sᵢ) of objects ε-close to it in the target and the radius r(Sᵢ) of the "
            "farthest of them; the objects are visited by the priority 1/r(Sᵢ). The result is "
            "R — the selected (removed) objects — and D = E₀ \\ R — the reduced sample."
            "<br><br>MIT License · Kudratillo Tuhtabayev"
        )

    def _about(self) -> None:
        QMessageBox.about(self, f"About {DISPLAY_NAME}", self.about_text())

    def report(self, title: str, text: str) -> None:
        """Report a problem (through :meth:`show_message`, which the tests replace)."""
        self.show_message(title, text)

    def show_message(self, title: str, text: str) -> None:
        """Show a problem to the user."""
        box = QMessageBox(QMessageBox.Icon.Warning, title, text[:4000], parent=self)
        box.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        box.exec()

    def wait(self) -> None:
        """Wait for every background task."""
        for page in (self.run_page, self.readings_page, self.training_page, self.export_page):
            page.wait()

    def closeEvent(self, event: QCloseEvent) -> None:
        """Let running tasks end, remember the window, then close."""
        self.wait()
        self.settings.save_geometry(self.saveGeometry())
        self.settings.sync()
        self.run_page.log_bridge.detach()
        super().closeEvent(event)
