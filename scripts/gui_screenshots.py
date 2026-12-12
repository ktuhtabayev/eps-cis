r"""Screenshots of every page of the desktop application, for the documentation.

Run from the repository root::

    .\.venv\Scripts\python.exe scripts\gui_screenshots.py            # docs/images/gui
    .\.venv\Scripts\python.exe scripts\gui_screenshots.py OUTFOLDER  # elsewhere

The window is laid out by the platform but never shown on screen. The default dataset is run,
its 16 readings compared and k swept; every page is grabbed in the light theme and the Results
page once more in the dark theme. The Training samples page is grabbed with Penguins (333, 6, 3)
evaluated: R and D as training samples mean more on 333 objects than on the six of the six-object
example. The user's settings are never read or changed.
"""

from __future__ import annotations

import os
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "images" / "gui"
SIZE = (1360, 860)
"""The window size of every screenshot (pixels)."""


def main() -> int:
    """Grab every page into the screenshot folder; print the files written."""
    os.chdir(ROOT)
    # the native platform draws with the system fonts (Qt's offscreen platform has none)
    if sys.platform == "win32":
        os.environ["QT_QPA_PLATFORM"] = "windows"
    from PySide6.QtCore import QCoreApplication, QSettings, Qt

    from eps_cis.gui.app import create_application, wait_for
    from eps_cis.gui.settings import Settings
    from eps_cis.gui.theme import ThemeName
    from eps_cis.gui.widgets import Page
    from eps_cis.gui.window import MainWindow

    out = Path(sys.argv[1]) if len(sys.argv) > 1 else OUT
    out.mkdir(parents=True, exist_ok=True)
    create_application()
    scratch = tempfile.TemporaryDirectory()
    store = QSettings(str(Path(scratch.name) / "settings.ini"), QSettings.Format.IniFormat)
    window = MainWindow(settings=Settings(store))
    window.show_message = lambda title, text: print(f"{title}: {text}", file=sys.stderr)  # type: ignore[method-assign]
    window.run_page.runs_dir = Path(scratch.name) / "runs"
    window.export_page.folder.setText(str(Path(scratch.name) / "exports"))
    window.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
    window.resize(*SIZE)
    window.show()

    def settle(seconds: float = 0.6) -> None:
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            QCoreApplication.processEvents()
            time.sleep(0.02)

    def grab(name: str, page: Page, prepare: Callable[[], None] | None = None) -> None:
        window.go_to(page)
        if prepare is not None:
            prepare()
        settle()
        target = out / f"{name}.png"
        window.grab().save(str(target))
        print(target.relative_to(ROOT) if target.is_relative_to(ROOT) else target)

    window.set_theme(ThemeName.LIGHT)
    window.set_font_scale(1.0)
    window.dataset_page.load("default")
    window.run_page.start()
    wait_for(window.run_page.tasks)
    window.readings_page.compare()
    wait_for(window.readings_page.tasks)
    window.readings_page.ks.setText("2-40")
    window.readings_page.sweep()
    wait_for(window.readings_page.tasks)
    window.readings_page.figures.setCurrentWidget(window.readings_page.readings_figure)
    results = window.results_page
    explorer = results.explorer

    def results_tab(key: str) -> Callable[[], None]:
        return lambda: results.show_tab(key)

    def show_object() -> None:
        results.show_tab("explorer")
        explorer.show_object(1)

    def show_iteration() -> None:
        results.show_tab("explorer")
        explorer.show_iteration(2)

    def show_map() -> None:
        results.show_tab("figures")
        results.figure_choice.setCurrentIndex(results.figure_choice.findData("map"))

    grab("dataset", window.dataset_page)
    grab("configure", window.configure_page)
    grab("run", window.run_page)
    grab("results-characteristics", results, results_tab("characteristics"))
    grab("results-iteration", results, results_tab("iteration_2"))
    grab("results-output", results, results_tab("output"))
    grab("results-figure", results, show_map)
    grab("results-spheres-object", results, show_object)
    grab("results-spheres-iteration", results, show_iteration)
    grab("readings", window.readings_page)
    grab("export", window.export_page)
    window.set_theme(ThemeName.DARK)
    grab("dark-results-characteristics", results, results_tab("characteristics"))
    window.set_theme(ThemeName.LIGHT)

    window.dataset_page.load("penguins-333")
    training = window.training_page
    training.draws.setValue(100)
    training.evaluate()
    wait_for(training.tasks)
    grab("training-samples", training)
    window.close()
    scratch.cleanup()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
