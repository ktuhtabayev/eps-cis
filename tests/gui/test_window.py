"""The main window, the appearance, the entry points, the self-test and the building blocks."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from PySide6.QtCore import QSettings, Qt
from PySide6.QtWidgets import QApplication, QCheckBox, QLineEdit
from pytestqt.qtbot import QtBot

from eps_cis import __version__
from eps_cis.core.metrics import METRICS
from eps_cis.core.normalizers import NORMALIZERS
from eps_cis.errors import ConfigError
from eps_cis.export.tables import Table
from eps_cis.gui import DOCUMENTATION_FOLDER, GUI_EXTRA_HINT
from eps_cis.gui import app as gui_app
from eps_cis.gui.app import create_application, create_window, main, parser, self_test
from eps_cis.gui.forms import ParamsForm, bounds, parse_numbers
from eps_cis.gui.models import TableModel
from eps_cis.gui.settings import Settings
from eps_cis.gui.theme import (
    DARK,
    FONT_SCALES,
    LIGHT,
    ThemeName,
    apply_theme,
    is_dark,
    resolve,
    stylesheet,
    system_is_dark,
    theme_name,
)
from eps_cis.gui.widgets import FigureView, Legend, TableView, WarningBox, chip
from eps_cis.gui.window import (
    APP_TITLE,
    WINDOW_TITLE,
    MainWindow,
    documentation_url,
    local_documentation,
)
from eps_cis.gui.workers import TaskRunner
from tests.conftest import ROOT
from tests.gui.conftest import TIMEOUT

pytestmark = pytest.mark.gui


# ---------------------------------------------------------------------- the window


def test_window_title_pages_and_navigation(window: MainWindow):
    assert APP_TITLE == "ε-CIS — ε-Compactness Instance Selection"
    assert window.windowTitle() == WINDOW_TITLE
    assert __version__ in WINDOW_TITLE
    titles = [page.title for page in window.pages]
    assert titles == [
        "Dataset",
        "Configure",
        "Run",
        "Results",
        "Readings",
        "Training samples",
        "Export",
    ]
    for page in window.pages:
        window.go_to(page)
        assert window.current_page() is page
        assert window.stack.currentWidget() is page
    window.sidebar.setCurrentRow(1)
    assert window.current_page() is window.configure_page
    menus = [action.text() for action in window.menuBar().actions()]
    assert menus == ["&File", "&Run", "&View", "&Help"]
    assert window.status_dataset.text() == "no dataset"
    assert "k = 10 · reading 1111" in window.status_reading.text()


def test_menu_actions_run_the_pages(loaded: MainWindow, qtbot: QtBot, tmp_path: Path):
    with qtbot.waitSignal(loaded.run_page.finished, timeout=TIMEOUT):
        loaded.run_action.trigger()
    assert loaded.current_page() is loaded.run_page
    assert loaded.state.result is not None
    loaded.readings_page.ks.setText("2-3")
    with qtbot.waitSignal(loaded.readings_page.finished, timeout=TIMEOUT):
        loaded._sweep()
    with qtbot.waitSignal(loaded.readings_page.finished, timeout=TIMEOUT):
        loaded._compare()
    assert loaded.current_page() is loaded.readings_page
    loaded.training_page.folds.setValue(0)
    loaded.training_page.draws.setValue(2)
    with qtbot.waitSignal(loaded.training_page.finished, timeout=TIMEOUT):
        loaded._evaluate()
    assert loaded.state.evaluation is not None
    for name, box in loaded.export_page.formats.items():
        box.setChecked(name == "json")
    with qtbot.waitSignal(loaded.export_page.finished, timeout=TIMEOUT):
        loaded._export()
    assert (tmp_path / "exports").is_dir()


def test_themes_and_zoom(window: MainWindow, settings: Settings):
    app = QApplication.instance()
    assert isinstance(app, QApplication)
    window.set_theme(ThemeName.DARK)
    assert is_dark(app.palette())
    assert settings.theme is ThemeName.DARK
    assert window.theme_actions[ThemeName.DARK].isChecked()
    window.theme_actions[ThemeName.LIGHT].trigger()
    assert not is_dark(app.palette())
    window.set_theme("system")
    assert settings.theme is ThemeName.SYSTEM
    window.set_theme(ThemeName.LIGHT)
    window.set_font_scale(1.0)
    window.zoom(1)
    assert window.font_scale == 1.15
    assert window.status_zoom.text() == "zoom 115 %"
    assert settings.font_scale == 1.15
    assert app.font().pointSizeF() == pytest.approx(11.5)
    for _ in range(10):
        window.zoom(1)
    assert window.font_scale == FONT_SCALES[-1] == 1.75
    for _ in range(10):
        window.zoom(-1)
    assert window.font_scale == FONT_SCALES[0] == 0.85
    window.set_font_scale(1.02)
    assert window.font_scale == 1.0


def test_settings_are_remembered(qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.chdir(ROOT)
    store = QSettings(str(tmp_path / "remembered.ini"), QSettings.Format.IniFormat)
    first = MainWindow(settings=Settings(store))
    qtbot.addWidget(first)
    first.set_theme(ThemeName.DARK)
    first.set_font_scale(1.3)
    first.resize(900, 700)
    first.close()
    second = MainWindow(settings=Settings(store))
    qtbot.addWidget(second)
    assert second.theme is ThemeName.DARK
    assert second.font_scale == 1.3
    assert second.settings.geometry() is not None
    second.set_theme(ThemeName.LIGHT)
    second.set_font_scale(1.0)
    second.close()
    store.setValue("appearance/font_scale", "huge")
    store.setValue("appearance/theme", "purple")
    assert Settings(store).font_scale == 1.0
    assert Settings(store).theme is ThemeName.LIGHT
    store.setValue("appearance/font_scale", 1.6)
    assert Settings(store).font_scale == 1.0


def test_help(window: MainWindow, monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    opened: list[str] = []
    monkeypatch.setattr(
        "eps_cis.gui.window.QDesktopServices.openUrl", lambda url: opened.append(url.toString())
    )
    assert local_documentation() is None
    url = documentation_url()
    assert url.startswith("https://")
    assert window.open_documentation() == url
    assert opened == [url]
    text = window.about_text()
    assert __version__ in text
    assert "selected (removed)" in text
    assert "reduced sample" in text
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(tmp_path / "eps-cis-gui.exe"))
    assert local_documentation() is None
    index = tmp_path / DOCUMENTATION_FOLDER / "index.html"
    index.parent.mkdir()
    index.write_text("<html></html>", encoding="utf-8")
    assert local_documentation() == index
    assert documentation_url() == index.as_uri()
    monkeypatch.setattr("eps_cis.gui.window.documentation_url", lambda: "")
    messages: list[str] = []
    window.show_message = lambda title, text: messages.append(title)  # type: ignore[method-assign]
    assert window.open_documentation() == ""
    assert messages == ["No documentation"]


def test_create_window_and_main(qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.chdir(ROOT)
    settings = Settings(QSettings(str(tmp_path / "s.ini"), QSettings.Format.IniFormat))
    window = create_window(theme="dark", settings=settings)
    qtbot.addWidget(window)
    assert window.state.dataset is not None
    assert window.state.dataset.m == 6
    assert window.theme is ThemeName.DARK
    window.set_theme(ThemeName.LIGHT)
    other = create_window(dataset="datasets/default.csv", settings=settings)
    qtbot.addWidget(other)
    assert other.state.config.dataset.path == "datasets/default.csv"
    config = tmp_path / "k5.yaml"
    config.write_text("eps_cis: {k: 5}\n", encoding="utf-8")
    third = create_window(dataset="penguins-333", config=config, settings=settings)
    qtbot.addWidget(third)
    assert third.state.config.k == 5
    assert third.state.dataset is not None
    assert third.state.dataset.m == 333
    assert create_application() is QApplication.instance()
    arguments = parser().parse_args(["penguins-333", "--theme", "dark"])
    assert (arguments.dataset, arguments.theme, arguments.self_test) == (
        "penguins-333",
        "dark",
        None,
    )
    assert parser().parse_args(["--self-test"]).self_test == ""
    launched: list[tuple[object, ...]] = []
    monkeypatch.setattr(gui_app, "launch", lambda *args: launched.append(args) or 0)
    assert main([]) == 0
    assert main(["penguins-333", "--config", "x.yaml"]) == 0
    assert launched == [(None, None, None), ("penguins-333", Path("x.yaml"), None)]
    with pytest.raises(SystemExit):
        main(["--version"])
    assert "PySide6" in GUI_EXTRA_HINT


def test_launch_opens_and_closes(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.chdir(ROOT)
    created: list[MainWindow] = []
    real = gui_app.create_window

    def window_in_tmp(**options: object) -> MainWindow:
        store = QSettings(str(tmp_path / "launch.ini"), QSettings.Format.IniFormat)
        found = real(settings=Settings(store), **options)  # type: ignore[arg-type]
        found.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
        created.append(found)
        return found

    monkeypatch.setattr(gui_app, "create_window", window_in_tmp)
    monkeypatch.setattr(gui_app, "configure_logging", lambda: None)
    app = QApplication.instance()
    assert isinstance(app, QApplication)
    monkeypatch.setattr(app, "exec", lambda: 0)
    assert gui_app.launch() == 0
    assert created
    assert created[0].isVisible()
    created[0].close()


def test_self_test(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    monkeypatch.chdir(ROOT)
    report = tmp_path / "report" / "self-test.txt"
    assert main(["--self-test", str(report)]) == 0
    text = report.read_text(encoding="utf-8")
    assert "✗" not in text
    assert "✓ ε-CIS run — R = {S₁, S₃, S₄} · D = {S₂, S₅, S₆}" in text
    assert "✓ 16 readings compare" in text
    assert "✓ export html" in text
    assert text.endswith("every check passed\n")
    assert capsys.readouterr().out == text


def test_self_test_reports_a_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.chdir(ROOT)
    monkeypatch.setattr(gui_app, "EXPECTED_R", "{S₂}")

    def broken_export(*args: object, **options: object) -> list[Path]:
        raise ConfigError("broken on purpose")

    monkeypatch.setattr("eps_cis.gui.pages.export.export_result", broken_export)
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(tmp_path / "eps-cis-gui.exe"))
    report = tmp_path / "self-test.txt"
    assert self_test(report) == 1
    text = report.read_text(encoding="utf-8")
    assert "✗ ε-CIS run" in text
    assert "✗ export csv" in text
    assert "✗ offline documentation — missing" in text
    assert "✗ no problem reported — The export failed: broken on purpose" in text
    assert text.endswith("SOME CHECKS FAILED\n")


def test_self_test_survives_an_exception(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.chdir(ROOT)

    def explode(*args: object) -> None:
        raise RuntimeError("boom")

    monkeypatch.setattr(gui_app, "_run_checks", explode)
    report = tmp_path / "self-test.txt"
    assert self_test(report) == 1
    assert "✗ self-test ran to the end — Traceback" in report.read_text(encoding="utf-8")


# ---------------------------------------------------------------------- building blocks


def _table() -> Table:
    return Table(
        "demo",
        "Demo",
        ("№", "y", "text"),
        (("S₁", 1.25, "a"), ("S₂", 2.0, None)),
        (("R", "target", None), ("D", None, "warning")),
        note="a note",
        header_marks=(None, "target", "parameter"),
    )


def test_table_model_roles():
    model = TableModel(_table(), decimals=1)
    assert (model.rowCount(), model.columnCount()) == (2, 3)
    first = model.index(0, 1)
    assert model.data(first) == "1.2"
    assert model.data(first, Qt.ItemDataRole.ToolTipRole) == "1.25 · target y (never rescaled)"
    assert model.data(first, Qt.ItemDataRole.BackgroundRole) is not None
    assert model.data(first, Qt.ItemDataRole.ForegroundRole) is not None
    assert model.data(model.index(0, 0), Qt.ItemDataRole.FontRole).bold()
    assert model.data(model.index(1, 1), Qt.ItemDataRole.BackgroundRole) is None
    assert model.data(model.index(1, 2)) == ""
    right = int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
    assert model.data(first, Qt.ItemDataRole.TextAlignmentRole) == right
    assert model.data(model.index(0, 2), Qt.ItemDataRole.DecorationRole) is None
    assert model.data(model.index(5, 5)) is None
    assert model.headerData(1, Qt.Orientation.Horizontal) == "y"
    assert "target y" in model.headerData(1, Qt.Orientation.Horizontal, Qt.ItemDataRole.ToolTipRole)
    assert model.headerData(0, Qt.Orientation.Horizontal, Qt.ItemDataRole.ToolTipRole) == "№"
    assert model.headerData(0, Qt.Orientation.Horizontal, Qt.ItemDataRole.FontRole) is None
    assert model.headerData(1, Qt.Orientation.Vertical) == "2"
    assert model.headerData(1, Qt.Orientation.Vertical, Qt.ItemDataRole.ToolTipRole) is None
    assert model.rowCount(model.index(0, 0)) == 0
    assert model.columnCount(model.index(0, 0)) == 0


def test_table_view_legend_and_copy(qtbot: QtBot):
    view = TableView()
    qtbot.addWidget(view)
    view.resize(600, 200)
    view.show()
    view.show_table(_table())
    assert view.toolTip() == "a note"
    view.grab()  # paints the coloured headers
    assert view.copy_selection() == ""
    view.selectAll()
    assert view.copy_selection() == "S₁\t1.25\ta\nS₂\t2\t"
    assert QApplication.clipboard().text().startswith("S₁")
    view.show_table(None)
    assert view.model() is None
    assert view.toolTip() == ""
    legend = Legend()
    legend.show_table(_table())
    assert legend.marks == ["target", "parameter", "R", "D", "warning"]
    assert not legend.isHidden()
    legend.show_table(None)
    assert legend.isHidden()
    box = WarningBox("⚠ careful")
    assert box.text() == "⚠ careful"
    assert not box.isHidden()
    box.set_text("")
    assert box.isHidden()
    assert "background-color:#BDD7EE" in chip("R", "R")
    figure = FigureView()
    qtbot.addWidget(figure)
    figure.show()
    figure.clear()
    assert not figure.figure.axes


def test_params_form(qtbot: QtBot):
    form = ParamsForm()
    qtbot.addWidget(form)
    form.set_plugin(METRICS, "minkowski", {"p": 4.0})
    spin = form.editors["p"]
    assert spin.value() == 4.0
    assert spin.minimum() == 1.0
    assert form.values() == {"p": 4.0}
    form.set_plugin(NORMALIZERS, "z-score", {})
    assert form.values() == {}
    form.editors["ddof"].setValue(0)  # type: ignore[attr-defined]
    assert form.values() == {"ddof": 0}
    form.set_plugin(METRICS, "weighted-zhuravlev", {"feature_weights": [1.0, 0.5]})
    line = form.editors["feature_weights"]
    assert isinstance(line, QLineEdit)
    assert line.text() == "1, 0.5"
    assert form.values() == {"feature_weights": [1.0, 0.5]}
    form.set_plugin(METRICS, "euclidean", {})
    assert form.editors == {}
    assert parse_numbers("1; 2,, 3") == (1.0, 2.0, 3.0)
    assert bounds([]) == (-1e9, 1e9)


def test_params_form_other_fields(qtbot: QtBot):
    from pydantic import Field
    from pydantic.dataclasses import dataclass

    from eps_cis.core.registry import PARAMS_CONFIG, Registry

    @dataclass(frozen=True, config=PARAMS_CONFIG)
    class Demo:
        flag: bool = False
        name: str = "x"
        count: int = Field(default=2, gt=0, lt=10)
        share: float = Field(default=0.5, gt=0.0, lt=1.0)

    registry: Registry[object] = Registry("demo")
    registry.add("demo", object(), params_type=Demo)
    form = ParamsForm()
    qtbot.addWidget(form)
    form.set_plugin(registry, "demo", {"name": "y"})
    flag = form.editors["flag"]
    assert isinstance(flag, QCheckBox)
    flag.setChecked(True)
    assert form.values() == {"flag": True, "name": "y"}
    count = form.editors["count"]
    assert (count.minimum(), count.maximum()) == (0, 10)  # type: ignore[attr-defined]
    form.clear()
    assert form.values() == {}


def test_theme_functions():
    assert theme_name("Dark") is ThemeName.DARK
    assert theme_name(None) is ThemeName.LIGHT
    assert resolve("light") is LIGHT
    assert resolve("dark") is DARK
    assert resolve("system") in (LIGHT, DARK)
    assert isinstance(system_is_dark(), bool)
    sheet = stylesheet(DARK, 1.5)
    assert "font-size: 15.0pt" in sheet
    assert DARK.window in sheet
    assert 'QComboBox[flagged="true"]' in sheet
    app = QApplication.instance()
    assert isinstance(app, QApplication)
    assert apply_theme(app, "dark", 1.0) is DARK
    assert apply_theme(app, "dark", 1.0) is DARK  # nothing changes the second time
    assert apply_theme(app, "light", 1.0) is LIGHT


def test_task_runner(qtbot: QtBot):
    runner = TaskRunner()
    results: list[object] = []
    failures: list[str] = []

    def fail_deliberately() -> None:
        raise ConfigError("a deliberate error")

    def fail_by_a_bug() -> None:
        raise ZeroDivisionError("a bug")

    for job in (lambda: 42, fail_deliberately, fail_by_a_bug):
        runner.start(job, results.append, failures.append)
    qtbot.waitUntil(lambda: len(results) + len(failures) == 3, timeout=5000)
    assert results == [42]
    # the jobs run concurrently: their failures arrive in the order they finish
    deliberate = [text for text in failures if text == "a deliberate error"]
    bugs = [text for text in failures if "ZeroDivisionError" in text]
    assert len(deliberate) == 1
    assert len(bugs) == 1
    assert runner.wait()
    assert not runner.busy()


def test_task_runs_in_the_calling_thread_too():
    from eps_cis.gui.workers import Task

    found: list[object] = []
    for job in (lambda: 7, lambda: 1 / 0):
        task = Task(job)
        task.succeeded.connect(found.append)
        task.failed.connect(found.append)
        task.run()  # what the worker thread runs, here traced by coverage
    assert found[0] == 7
    assert "ZeroDivisionError" in str(found[1])


def test_save_evaluation(tmp_path: Path):
    from eps_cis.export.evaluation import write_evaluation
    from eps_cis.services.evaluation import EvaluationSettings, evaluate

    evaluation = evaluate(settings=EvaluationSettings(folds=0, draws=2))
    written = write_evaluation([evaluation], tmp_path / "saved")
    names = {path.name for path in written}
    assert "evaluation.xlsx" in names
    assert "evaluation.png" in names
    assert all(path.is_file() for path in written)
