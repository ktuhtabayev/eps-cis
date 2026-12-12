r"""Start the desktop application: ``eps-cis-gui`` (or ``eps-cis gui``).

``eps-cis-gui [DATASET] [--config FILE] [--theme light|dark|system]`` opens the window;
``eps-cis-gui --self-test [REPORT]`` drives every page without showing the window — the default
dataset, both themes, a run (R = {S₁, S₃, S₄}, D = {S₂, S₅, S₆}), the tables, a figure, the
hypersphere explorer, the 16 readings, a short sweep over p, a short evaluation and every export
format — and prints one line per check (✓ or ✗), into ``REPORT`` too when it is given (a windowed
executable has no console). The exit code is 0 when every check passed.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import time
import traceback
from collections.abc import Sequence
from pathlib import Path

from PySide6.QtCore import QCoreApplication, QSettings, Qt
from PySide6.QtWidgets import QApplication

from eps_cis import __version__
from eps_cis.export import EXPORTERS
from eps_cis.gui.settings import APPLICATION, ORGANIZATION, Settings
from eps_cis.gui.theme import ThemeName, is_dark, theme_name
from eps_cis.gui.window import APP_TITLE, MainWindow, local_documentation
from eps_cis.gui.workers import TaskRunner
from eps_cis.log import configure_logging
from eps_cis.notation import object_set

SELF_TEST_SECONDS = 600.0
"""The longest the self-test waits for one background task."""
EXPECTED_R = "{S₁, S₃, S₄}"
"""R of the workbook's six objects (the literal reading, p = 10)."""
EXPECTED_D = "{S₂, S₅, S₆}"
"""D = E₀ \\ R of the workbook's six objects."""


def create_application(argv: Sequence[str] | None = None) -> QApplication:
    """The application object (created once; Fusion style, the names of the stored settings)."""
    existing = QApplication.instance()
    if isinstance(existing, QApplication):
        return existing
    QCoreApplication.setOrganizationName(ORGANIZATION)
    QCoreApplication.setApplicationName(APPLICATION)
    QCoreApplication.setApplicationVersion(__version__)
    app = QApplication(list(argv) if argv is not None else [sys.argv[0]])
    app.setApplicationDisplayName(APP_TITLE)
    app.setStyle("Fusion")
    return app


def create_window(
    *,
    dataset: str | None = None,
    config: Path | None = None,
    theme: str | None = None,
    settings: Settings | None = None,
) -> MainWindow:
    """The main window with a dataset (the default one unless a configuration names one)."""
    window = MainWindow(settings=settings)
    if theme is not None:
        window.set_theme(theme_name(theme))
    if config is not None:
        window.open_config(config)
    if dataset is not None:
        if Path(dataset).is_file():
            window.dataset_page.load_file(Path(dataset))
        else:
            window.dataset_page.load(dataset)
    elif window.state.dataset is None:
        window.dataset_page.load("default")
    return window


def launch(dataset: str | None = None, config: Path | None = None, theme: str | None = None) -> int:
    """Open the window and run the event loop until it closes."""
    configure_logging()
    app = create_application()
    window = create_window(dataset=dataset, config=config, theme=theme)
    window.show()
    return int(app.exec())


def wait_for(tasks: TaskRunner, seconds: float = SELF_TEST_SECONDS) -> bool:
    """Process events until ``tasks`` are idle (and their results delivered); False on timeout."""
    end = time.monotonic() + seconds
    QCoreApplication.processEvents()
    while tasks.busy():
        if time.monotonic() > end:
            return False
        QCoreApplication.processEvents()
        time.sleep(0.01)
    for _ in range(5):  # the queued result signals
        QCoreApplication.processEvents()
    return True


class SelfTest:
    """The checks of ``--self-test``, one line each."""

    def __init__(self) -> None:
        """No check yet."""
        self.lines: list[str] = []
        self.passed = True

    def check(self, what: str, ok: bool, detail: str = "") -> bool:
        """Record one check."""
        self.passed = self.passed and ok
        line = f"{'✓' if ok else '✗'} {what}"
        self.lines.append(f"{line} — {detail}" if detail else line)
        return ok

    def text(self) -> str:
        """The report."""
        verdict = "every check passed" if self.passed else "SOME CHECKS FAILED"
        return "\n".join([f"{APP_TITLE} {__version__} · self-test", *self.lines, verdict]) + "\n"


def _run_checks(window: MainWindow, test: SelfTest, problems: list[str], scratch: Path) -> None:
    check = test.check
    app = QApplication.instance()
    state = window.state

    loaded = window.dataset_page.load("default")
    dataset = state.dataset
    check(
        "default dataset loads",
        loaded and dataset is not None and dataset.m == 6,
        dataset.name if dataset is not None else "",
    )
    for name in (ThemeName.DARK, ThemeName.LIGHT):
        window.set_theme(name)
        dark = isinstance(app, QApplication) and is_dark(app.palette())
        check(f"{name.value} theme applies", dark == (name is ThemeName.DARK))
    window.zoom(1)
    zoomed = window.font_scale
    window.set_font_scale(1.0)
    check("zoom steps", zoomed > 1.0 and window.font_scale == 1.0, f"{round(zoomed * 100)} %")

    window.go_to(window.run_page)
    window.run_page.start()
    wait_for(window.run_page.tasks)
    result = state.result
    selected = reduced = ""
    if result is not None:
        selected, reduced = object_set(result.result.selected), object_set(result.result.reduced)
    check(
        "ε-CIS run",
        selected == EXPECTED_R and reduced == EXPECTED_D,
        f"R = {selected or '—'} · D = {reduced or '—'}",
    )
    if result is None:
        return
    results = window.results_page
    window.go_to(results)
    view = results.views.get("characteristics")
    model = view.model() if view is not None else None
    check(
        "results tables fill",
        len(results.views) > 10 and model is not None and model.rowCount() == 6,
        f"{len(results.views)} tables",
    )
    results.show_tab("figures")
    results.draw()
    check(
        "figure draws", bool(results.figure_view.figure.axes), results.figure_choice.currentText()
    )
    explorer = results.explorer
    explorer.show_object(1)
    explorer.step(1)
    on_object = explorer.view == "object" and explorer.item_choice.currentIndex() == 2
    explorer.show_iteration(2)
    explorer.step(1)
    on_iteration = explorer.view == "iteration" and "Iteration 3" in explorer.summary.text()
    check("hypersphere explorer steps", on_object and on_iteration)

    readings = window.readings_page
    window.go_to(readings)
    readings.compare()
    wait_for(readings.tasks)
    runs = state.readings or ()
    check("16 readings compare", len(runs) == 16, readings.status.text())
    readings.ps.setText("2-5")
    readings.sweep()
    wait_for(readings.tasks)
    sweep = state.sweep
    check("p sweep", sweep is not None and len(sweep.rows) == 8, readings.status.text())

    training = window.training_page
    window.go_to(training)
    training.folds.setValue(3)
    training.draws.setValue(5)
    training.evaluate()
    wait_for(training.tasks)
    evaluation = state.evaluation
    check(
        "evaluation of R and D",
        evaluation is not None and evaluation.cross is not None and bool(training.views),
        training.status.text(),
    )

    export = window.export_page
    window.go_to(export)
    for fmt in EXPORTERS.names():  # one folder per format: each must write its own files
        for other, box in export.formats.items():
            box.setChecked(other == fmt)
        folder = scratch / "export" / fmt
        export.folder.setText(str(folder))
        export.export()
        wait_for(export.tasks)
        written = export.files.count()
        files = "file" if written == 1 else "files"
        check(f"export {fmt}", written > 0 and folder.is_dir(), f"{written} {files}")
    for box in export.formats.values():
        box.setChecked(True)
    if getattr(sys, "frozen", False):
        documentation = local_documentation()
        check(
            "offline documentation",
            documentation is not None,
            str(documentation) if documentation else "missing",
        )


def self_test(report: Path | None = None) -> int:
    """Drive every page without showing the window; returns the exit code (0: every check)."""
    create_application()
    test = SelfTest()
    problems: list[str] = []
    with tempfile.TemporaryDirectory() as scratch_name:
        scratch = Path(scratch_name)
        store = QSettings(str(scratch / "settings.ini"), QSettings.Format.IniFormat)
        window: MainWindow | None = None
        try:
            window = MainWindow(settings=Settings(store))
            window.show_message = lambda title, text: problems.append(f"{title}: {text}")  # type: ignore[method-assign]
            window.run_page.runs_dir = scratch / "runs"
            window.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
            window.show()
            _run_checks(window, test, problems, scratch)
        except Exception:  # the report must say what broke
            test.check("self-test ran to the end", False, traceback.format_exc().strip())
        for problem in problems:
            test.check("no problem reported", False, problem.splitlines()[0])
        if window is not None:
            window.wait()
            window.close()
            window.run_page.log_bridge.detach()
            window.deleteLater()
            QCoreApplication.processEvents()
    text = test.text()
    if report is not None:
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(text, encoding="utf-8", newline="\n")
    stream = sys.stdout
    if stream is not None:  # a windowed executable has no console
        try:
            stream.write(text)
            stream.flush()
        except (OSError, UnicodeEncodeError):  # pragma: no cover - a console without UTF-8
            pass
    return 0 if test.passed else 1


def parser() -> argparse.ArgumentParser:
    """The command line of ``eps-cis-gui``."""
    found = argparse.ArgumentParser(prog="eps-cis-gui", description=f"{APP_TITLE} {__version__}")
    found.add_argument(
        "dataset", nargs="?", help="a dataset id, name or file (default: the default)"
    )
    found.add_argument("--config", type=Path, help="a configuration file (YAML, TOML or JSON)")
    found.add_argument("--theme", choices=[name.value for name in ThemeName], help="the theme")
    found.add_argument(
        "--self-test",
        nargs="?",
        const="",
        default=None,
        metavar="REPORT",
        help="drive every page without showing the window; write the report to REPORT too",
    )
    found.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return found


def main(argv: list[str] | None = None) -> int:
    """The entry point; returns the exit code."""
    arguments = parser().parse_args(sys.argv[1:] if argv is None else argv)
    if arguments.self_test is not None:
        report = Path(arguments.self_test) if arguments.self_test else None
        return self_test(report)
    return launch(arguments.dataset, arguments.config, arguments.theme)


if __name__ == "__main__":
    raise SystemExit(main())
