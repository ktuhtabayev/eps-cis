"""Every page of the desktop application, driven like a user would (offscreen)."""

from __future__ import annotations

from pathlib import Path

import pytest
from PySide6.QtGui import QStandardItemModel
from pytestqt.qtbot import QtBot

from eps_cis.config.io import load_config
from eps_cis.core.readings import BlockedCover, Boundary, EpsilonFormula, Tie
from eps_cis.data import DatasetType
from eps_cis.export import EXPORTERS
from eps_cis.export.tables import run_tables
from eps_cis.gui.pages.configure import fit_of, type_choices
from eps_cis.gui.pages.dataset import table_columns
from eps_cis.gui.pages.readings import parse_ps
from eps_cis.gui.pages.results import EXPLORER, FIGURES, figure_name, tab_name
from eps_cis.gui.pages.run import brief_lines
from eps_cis.gui.window import MainWindow
from eps_cis.services.runs import MANIFEST
from tests.gui.conftest import TIMEOUT, Run

pytestmark = pytest.mark.gui


def _table(folder: Path, text: str, name: str = "table.csv") -> Path:
    path = folder / name
    path.write_text(text, encoding="utf-8")
    return path


# ---------------------------------------------------------------------- Dataset


def test_dataset_page_lists_and_loads(window: MainWindow, messages: list[str]):
    page = window.dataset_page
    assert window.state.dataset is None
    keys = page.keys()
    assert keys[0] == "default"
    assert "penguins-333" in keys
    assert len(keys) >= 11  # the default and the ten datasets the repository holds
    assert page.load("default")
    dataset = window.state.dataset
    assert dataset is not None
    assert dataset.m == 6
    assert dataset.name == "Penguins (6, 6, 3)"
    text = page.summary.text()
    assert "m = 6 objects" in text
    assert "body_mass_g" in text
    assert "zhuravlev (auto · heterogeneous dataset)" in text
    assert page.type_badge.text() == "heterogeneous"
    assert page.table.model().rowCount() == 6
    assert "target" in page.legend.marks
    assert not page.load("no-such-dataset")
    assert messages[-1].startswith("Cannot load the dataset")


def test_dataset_page_target_and_class(window: MainWindow):
    page = window.dataset_page
    assert page.load("penguins-333")
    assert window.state.dataset is not None
    assert window.state.dataset.m == 333
    assert page.target_box.currentData() == "declared"
    choices = [page.target_box.itemData(i) for i in range(page.target_box.count())]
    assert 3 in choices  # bill depth is quantitative
    page.target_box.setCurrentIndex(choices.index(3))
    dataset = window.state.dataset
    assert dataset is not None
    assert dataset.target_name != "body_mass_g"
    assert window.state.config.dataset.target == 3
    n_with_class = dataset.n
    page.class_box.setChecked(False)
    dataset = window.state.dataset
    assert dataset is not None
    assert dataset.n == n_with_class - 1
    assert window.state.config.dataset.class_as_feature is False


def test_dataset_page_files(window: MainWindow, messages: list[str], tmp_path: Path):
    page = window.dataset_page
    assert page.load_file(Path("datasets/default.csv"))
    assert window.state.config.dataset.path == "datasets/default.csv"
    table = _table(tmp_path, "a,b,y\n1,2,5\n4,5,6\n7,1,9\n")
    assert table_columns(table) == ["a", "b", "y"]
    assert page.load_file(table)
    dataset = window.state.dataset
    assert dataset is not None
    assert dataset.target_name == "y"
    assert dataset.m == 3
    page.target_box.setCurrentIndex(page.target_box.findData("a"))
    dataset = window.state.dataset
    assert dataset is not None
    assert dataset.target_name == "a"
    assert not page.load_file(tmp_path / "missing.csv")
    assert messages
    assert messages[-1].startswith("Cannot load")
    assert table_columns(tmp_path / "x.parquet") == []


def test_dataset_page_warns(window: MainWindow, tmp_path: Path):
    page = window.dataset_page
    assert page.load_file(_table(tmp_path, "a,y\n1,-5\n2,-6\n3,-9\n"))
    assert "min y + max y ≤ 0" in page.warning.text()
    assert page.load_file(_table(tmp_path, "a,y\n1,4\n2,4\n", "flat.csv"))
    assert "constant" in page.warning.text()


def test_dataset_page_excel_header(tmp_path: Path):
    from eps_cis.export.excel import new_book

    book = new_book()
    sheet = book.active
    assert sheet is not None
    sheet.append(["x", "z", "target"])
    sheet.append([1, 2, 3])
    path = tmp_path / "table.xlsx"
    book.save(path)
    assert table_columns(path) == ["x", "z", "target"]


# ---------------------------------------------------------------------- Configure


def test_configure_page_readings_and_k(loaded: MainWindow):
    page = loaded.configure_page
    assert page.preset_badge.text() == "literal"
    assert page.warning.isHidden()
    page.readings["blocked_cover"].setCurrentIndex(1)
    assert loaded.state.config.eps_cis.readings.blocked_cover is BlockedCover.KEPT
    assert page.readings["blocked_cover"].property("flagged") is True
    assert "B = 2" in page.warning.text()
    assert page.preset_badge.text().startswith("custom")
    page.readings["epsilon"].setCurrentIndex(1)
    page.readings["boundary"].setCurrentIndex(1)
    page.readings["tie"].setCurrentIndex(1)
    readings = loaded.state.config.eps_cis.readings
    assert (readings.epsilon, readings.boundary, readings.tie) == (
        EpsilonFormula.RANGE,
        Boundary.CLOSED,
        Tie.HIGHER_INDEX,
    )
    assert loaded.state.config.readings.code == "2222"
    assert "⚠" in loaded.status_reading.text()
    page.p_box.setValue(7)
    assert loaded.state.config.p == 7
    page.literal_button.click()
    assert loaded.state.config.readings.literal
    assert loaded.state.config.p == 10
    assert page.preset_badge.text() == "literal"
    page.p_box.setValue(4)
    page.reset_button.click()
    assert loaded.state.config.p == 10
    assert loaded.state.config.dataset.path is None


def test_configure_page_step0(loaded: MainWindow, messages: list[str]):
    page = loaded.configure_page
    page.normalizer_box.setCurrentIndex(page.normalizer_box.findData("z-score"))
    assert loaded.state.config.preprocessing.normalizer.name == "z-score"
    assert "ddof" in page.normalizer_params.editors
    page.metric_box.setCurrentIndex(page.metric_box.findData("minkowski"))
    assert loaded.state.config.distance.metric.name == "minkowski"
    assert "sees only the quantitative features" in page.warning.text()
    spin = page.metric_params.editors["p"]
    spin.setValue(2.5)  # type: ignore[attr-defined]
    assert loaded.state.config.distance.metric.params == {"p": 2.5}
    page.metric_box.setCurrentIndex(page.metric_box.findData("weighted-zhuravlev"))
    line = page.metric_params.editors["feature_weights"]
    line.setText("1, 2, x")  # type: ignore[attr-defined]
    line.editingFinished.emit()  # type: ignore[attr-defined]
    assert messages
    assert messages[-1].startswith("Invalid setting")
    line.setText("1; 2")  # type: ignore[attr-defined]
    line.editingFinished.emit()  # type: ignore[attr-defined]
    assert loaded.state.config.distance.metric.params == {"feature_weights": [1.0, 2.0]}
    page.metric_box.setCurrentIndex(0)
    assert loaded.state.config.distance.metric.name == "auto"
    assert not page.metric_params.editors
    page.type_boxes[DatasetType.HETEROGENEOUS].setCurrentIndex(
        page.type_boxes[DatasetType.HETEROGENEOUS].findData("gower")
    )
    assert loaded.state.config.distance.type_metrics.heterogeneous.name == "gower"
    assert "gower" in loaded.dataset_page.metric_badge.text()
    page.features.setCurrentIndex(page.features.findData("quantitative"))
    page.decimals.setValue(8)
    distance = loaded.state.config.distance
    assert (distance.features, distance.decimals) == ("quantitative", 8)


def test_configure_page_marks_metrics(window: MainWindow):
    page = window.configure_page
    assert "heterogeneous → zhuravlev" in page.metric_note.text()
    page.metric_box.setCurrentIndex(page.metric_box.findData("hamming"))
    assert page.metric_note.text()
    assert window.dataset_page.load("cats-144")
    window.dataset_page.class_box.setChecked(False)  # quantitative now: Hamming has no features
    dataset = window.state.dataset
    assert dataset is not None
    assert dataset.dataset_type is DatasetType.QUANTITATIVE
    model = page.metric_box.model()
    assert isinstance(model, QStandardItemModel)
    assert not model.item(page.metric_box.findData("hamming")).isEnabled()
    assert model.item(page.metric_box.findData("euclidean")).isEnabled()
    assert "needs nominal features" in page.warning.text()
    assert fit_of("hamming", DatasetType.QUANTITATIVE) == "unsuited"
    assert "hamming" in type_choices(DatasetType.NOMINAL)


def test_configure_page_files(loaded: MainWindow, messages: list[str], tmp_path: Path):
    page = loaded.configure_page
    page.p_box.setValue(5)
    path = tmp_path / "chosen.yaml"
    assert page.save(path)
    assert load_config(path).p == 5
    page.p_box.setValue(9)
    assert loaded.open_config(path)
    assert loaded.state.config.p == 5
    assert loaded.state.dataset is not None
    assert loaded.state.dataset.m == 6
    broken = tmp_path / "broken.yaml"
    broken.write_text("eps_cis: {k: 1}\n", encoding="utf-8")
    assert not loaded.open_config(broken)
    assert messages[-1].startswith("Cannot load the configuration")
    assert not page.save(tmp_path / "missing" / "x.unknown")
    assert messages[-1].startswith("Cannot save")


# ---------------------------------------------------------------------- Run


def test_run_page(ran: MainWindow, tmp_path: Path):
    page = ran.run_page
    result = ran.state.result
    assert result is not None
    text = page.brief.text()
    assert "{S₁, S₃, S₄}" in text
    assert "{S₂, S₅, S₆}" in text
    assert "R · selected (removed)" in text
    assert "reduced sample" in text
    lines = dict(brief_lines(result))
    assert lines["Iterations"] == "3"
    assert lines["Cases"] == "18 of 18 occur"
    assert page.warning.isHidden()
    assert "|R| = 3" in ran.status_result.text()
    assert "ε-CIS run" in page.console.toPlainText()
    folder = page.save()
    assert folder is not None
    assert folder.parent == tmp_path / "runs"
    assert (folder / MANIFEST).is_file()
    assert page.open_button.isEnabled()
    assert ran.open_run(folder)
    assert ran.current_page() is ran.results_page
    assert ran.state.saved_run == str(folder)


def test_run_page_flags_and_failures(loaded: MainWindow, run: Run, qtbot: QtBot, tmp_path: Path):
    loaded.configure_page.readings["tie"].setCurrentIndex(1)
    run(loaded)
    assert "T: equal r in Step 2" in loaded.run_page.warning.text()
    assert loaded.dataset_page.load_file(_table(tmp_path, "a,y\n1,-5\n2,-6\n3,-9\n"))
    messages: list[str] = []
    loaded.show_message = lambda title, text: messages.append(title)  # type: ignore[method-assign]
    with qtbot.waitSignal(loaded.run_page.finished, timeout=TIMEOUT) as blocker:
        loaded.run_page.start()
    assert blocker.args == [False]
    assert messages == ["ε-CIS failed"]
    assert loaded.run_page.save() is None
    assert not loaded.open_run(tmp_path / "no-run")
    assert messages[-1] == "Cannot open the run"


# ---------------------------------------------------------------------- Results


def test_results_page(ran: MainWindow):
    page = ran.results_page
    result = ran.state.result
    assert result is not None
    keys = [table.key for table in run_tables(result)]
    assert list(page.views) == keys
    assert page.tabs.count() == len(keys) + 2
    assert tab_name("iteration_2") == "t = 2"
    assert tab_name("queue") == "Step 2 · queue"
    page.show_tab("characteristics")
    assert page.current_key() == "characteristics"
    assert page.legend.marks
    model = page.views["characteristics"].model()
    assert model.rowCount() == 6
    page.show_tab(FIGURES)
    assert page.current_key() == FIGURES
    assert page.figure_choice.count() == 14
    page.figure_choice.setCurrentIndex(page.figure_choice.findData("windows"))
    assert page.figure_view.figure.axes
    assert figure_name("object-2") == "Sphere of influence of S₂"
    assert figure_name("iteration-3") == "Iteration 3 as spheres"
    assert page.open_spheres("queue", 0)  # S₂ is first in the queue
    assert page.current_key() == EXPLORER
    assert page.explorer.view == "object"
    assert page.explorer.item_choice.currentIndex() == 1
    assert page.open_spheres("trace", 1)
    assert page.explorer.view == "iteration"
    assert "Iteration 2" in page.explorer.summary.text()
    assert page.open_spheres("iteration_3", 0)
    assert "Iteration 3" in page.explorer.summary.text()
    assert not page.open_spheres("parameters", 0)
    assert not page.open_spheres("nothing", 0)
    view = page.views["output"]
    view.doubleClicked.emit(view.model().index(2, 0))
    assert page.explorer.item_choice.currentIndex() == 2


def test_explorer_steps_and_plays(ran: MainWindow, qtbot: QtBot):
    explorer = ran.results_page.explorer
    explorer.show_object(0)
    assert "S₁" in explorer.summary.text()
    explorer.step(-1)
    assert explorer.item_choice.currentIndex() == 5
    explorer.show_iteration(4)
    assert "Step 6" in explorer.summary.text()
    assert "{S₁, S₃, S₄}" in explorer.summary.text()
    explorer.play(True)  # from the last item: starts again at the first
    assert explorer.timer.isActive()
    assert explorer.play_button.text() == "Pause"
    assert explorer.item_choice.currentIndex() == 0
    explorer.timer.setInterval(10)
    qtbot.waitUntil(lambda: not explorer.timer.isActive(), timeout=5000)
    assert explorer.item_choice.currentIndex() == 3
    assert explorer.play_button.text() == "Play"
    explorer.play_button.click()
    assert explorer.timer.isActive()
    explorer.play_button.click()
    assert not explorer.timer.isActive()
    assert explorer.table is not None
    assert explorer.legend.marks


def test_results_clear_with_a_new_dataset(ran: MainWindow):
    assert ran.dataset_page.load("cats-144")
    page = ran.results_page
    assert ran.state.result is None
    assert not page.views
    assert page.empty.isVisibleTo(page)
    assert "Run ε-CIS" in page.explorer.summary.text()


# ---------------------------------------------------------------------- Readings


def test_parse_ps():
    assert parse_ps("") == tuple(range(2, 41))
    assert parse_ps("2-6:2, 9, 9") == (2, 4, 6, 9)
    with pytest.raises(ValueError, match="p must be an integer"):
        parse_ps("1-3")
    with pytest.raises(ValueError, match="invalid literal"):
        parse_ps("two")


def test_readings_page(ran: MainWindow, qtbot: QtBot, messages: list[str]):
    page = ran.readings_page
    with qtbot.waitSignal(page.finished, timeout=TIMEOUT):
        page.compare()
    assert ran.state.readings is not None
    assert len(ran.state.readings) == 16
    assert page.readings_view.model().rowCount() == 16
    assert "7 different R" in page.status.text()
    assert page.readings_figure.figure.axes
    assert "readings" in ran.results_page.views
    page.ps.setText("2-4")
    with qtbot.waitSignal(page.finished, timeout=TIMEOUT):
        page.sweep()
    assert ran.state.sweep is not None
    assert len(ran.state.sweep.rows) == 6
    assert page.sweep_view.model().rowCount() == 3  # one row per k, both formulas
    assert "sweep" in ran.results_page.views
    page.share.setChecked(False)
    assert page.sweep_figure.figure.axes
    page.ps.setText("0-3")
    page.sweep()
    assert messages[-1].startswith("Invalid p")


def test_readings_page_failure(window: MainWindow, qtbot: QtBot, tmp_path: Path):
    messages: list[str] = []
    window.show_message = lambda title, text: messages.append(title)  # type: ignore[method-assign]
    assert window.dataset_page.load_file(_table(tmp_path, "a,y\n1,-5\n2,-6\n3,-9\n"))
    with qtbot.waitSignal(window.readings_page.finished, timeout=TIMEOUT) as blocker:
        window.readings_page.compare()
    assert blocker.args == [False]
    assert messages == ["The analysis failed"]


# ---------------------------------------------------------------------- Training samples


def test_training_page(ran: MainWindow, qtbot: QtBot, tmp_path: Path):
    page = ran.training_page
    assert page.folds.maximum() == 6
    page.folds.setValue(3)
    page.draws.setValue(5)
    page.neighbours.setValue(1)
    page.set_baselines(page.chosen_baselines())  # whatever is registered, none ticked
    assert page.settings().baselines == ()
    with qtbot.waitSignal(page.finished, timeout=TIMEOUT) as blocker:
        page.evaluate()
    assert blocker.args == [True]
    evaluation = ran.state.evaluation
    assert evaluation is not None
    assert evaluation.cross is not None
    assert len(page.views) == 2
    assert page.table_tabs.count() == 2
    assert page.figure_view.figure.axes
    assert page.legend.marks
    page.part.setCurrentIndex(1)
    page.measure.setCurrentIndex(page.measure.findData("RMSE"))
    assert page.figure_view.figure.axes
    with qtbot.waitSignal(page.saved, timeout=TIMEOUT) as saved:
        page.save(tmp_path / "evaluation")
    assert saved.args == [True]
    files = sorted(path.name for path in (tmp_path / "evaluation").iterdir())
    assert "evaluation.xlsx" in files
    assert "evaluation.png" in files
    assert "evaluation_in_sample.csv" in files
    assert page.open_button.isEnabled()


def test_training_page_in_sample_and_baselines(loaded: MainWindow, qtbot: QtBot):
    page = loaded.training_page
    page.folds.setValue(0)
    page.draws.setValue(3)
    names = [page.baselines.item(row).text() for row in range(page.baselines.count())]
    assert page.no_baselines.isVisibleTo(page) == (not names)
    if names:
        page.set_baselines(names[:1])
        assert page.chosen_baselines() == tuple(names[:1])
    with qtbot.waitSignal(page.finished, timeout=TIMEOUT):
        page.evaluate()
    evaluation = loaded.state.evaluation
    assert evaluation is not None
    assert evaluation.cross is None
    assert "in-sample only" in page.status.text()
    assert page.figure_view.figure.axes  # cross-validated asked, in-sample drawn
    assert loaded.dataset_page.load("default")
    assert page.table_tabs.count() == 0


def test_training_page_folds_follow_the_dataset(window: MainWindow, qtbot: QtBot):
    page = window.training_page
    assert page.folds.value() == 10
    assert window.dataset_page.load("default")
    assert page.folds.value() == 6
    assert page.folds_wanted == 10
    assert window.dataset_page.load("cats-144")
    assert page.folds.value() == 10
    messages: list[str] = []
    window.show_message = lambda title, text: messages.append(title)  # type: ignore[method-assign]
    page.folds.setValue(2)
    page.save(Path("unused"))  # nothing evaluated: nothing to save
    assert page.folder is None


# ---------------------------------------------------------------------- Export


def test_export_page(ran: MainWindow, qtbot: QtBot, tmp_path: Path, messages: list[str]):
    page = ran.export_page
    assert set(page.formats) == set(EXPORTERS.names())
    assert not page.with_readings.isEnabled()
    with qtbot.waitSignal(ran.readings_page.finished, timeout=TIMEOUT):
        ran.readings_page.compare()
    assert page.with_readings.isEnabled()
    assert page.with_readings.isChecked()
    for name, box in page.formats.items():
        box.setChecked(name in ("csv", "markdown"))
    page.with_figures.setChecked(False)
    options = page.options()
    assert len(options.readings) == 16
    assert options.sweep is None
    assert not options.figures
    with qtbot.waitSignal(page.finished, timeout=TIMEOUT) as blocker:
        page.export()
    assert blocker.args == [True]
    folder = tmp_path / "exports"
    assert (folder / "csv" / "readings.csv").is_file()
    assert page.files.count() > 20
    assert "files written" in page.status.text()
    for box in page.formats.values():
        box.setChecked(False)
    page.export()
    assert messages[-1].startswith("No format chosen")


def test_export_page_failure(ran: MainWindow, qtbot: QtBot, tmp_path: Path):
    messages: list[str] = []
    ran.show_message = lambda title, text: messages.append(title)  # type: ignore[method-assign]
    blocker_file = tmp_path / "taken"
    blocker_file.write_text("a file, not a folder", encoding="utf-8")
    page = ran.export_page
    page.folder.setText(str(blocker_file / "inside"))
    with qtbot.waitSignal(page.finished, timeout=TIMEOUT) as blocker:
        page.export()
    assert blocker.args == [False]
    assert messages == ["The export failed"]
    assert page.status.text() == "The export failed."


def test_pages_ignore_actions_without_data(window: MainWindow):
    window.run_page.start()
    window.readings_page.compare()
    window.readings_page.sweep()
    window.training_page.evaluate()
    window.export_page.export()
    assert not window.run_page.tasks.busy()
    assert window.state.result is None
    assert window.run_page.save() is None
    assert not window.run_page.run_button.isEnabled()
    assert window.results_page.empty.isVisibleTo(window.results_page)
    assert window.results_page.current_key() is None
    window.results_page.draw()
