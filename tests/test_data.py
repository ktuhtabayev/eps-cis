"""The data layer: lab files, regression set-up, writers, catalogue, built-ins (ADR-008, 009)."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest

from eps_cis.data import (
    DEFAULT_BUILTIN,
    Dataset,
    DatasetType,
    FeatureType,
    LabTable,
    LoadOptions,
    as_regression,
    builtin_datasets,
    dataset_id,
    detect_format,
    discover,
    extended_text,
    load_builtin,
    load_dataset,
    project_catalog,
    read_lab,
    resolve_dataset,
    shape_name,
    target_for,
    write_extended,
)
from eps_cis.data.builtin import find_builtin
from eps_cis.data.catalog import check_entry, find_datasets_root
from eps_cis.data.writers import convention_problem, csv_number, dat_dialect, dat_number
from eps_cis.errors import DatasetError
from eps_cis.export.excel import new_book

from .conftest import DATASETS, EXAMPLE, ROOT, SOURCE_ROWS

FOLDER_FILES = sorted(p for p in DATASETS.rglob("*") if p.suffix in (".csv", ".dat"))
"""Every dataset file of the folder."""
PENGUINS = DATASETS / "Heterogeneous" / "Penguins" / "Penguins (333, 6, 3)"


@pytest.mark.parametrize("path", FOLDER_FILES, ids=lambda p: p.name)
def test_every_file_of_the_folder_is_rewritten_byte_for_byte(path: Path):
    text = extended_text(read_lab(path), path.suffix, dat_dialect(path))
    assert text.encode("utf-8") == path.read_bytes()


@pytest.mark.fetched
def test_the_folder_passes_every_check():
    catalog = project_catalog(ROOT)
    assert catalog is not None
    assert len(catalog) == 17
    assert [check.problems for check in catalog.check() if not check.passed] == []
    assert [name for name, _ in catalog.groups()] == ["Quantitative", "Heterogeneous"]
    assert catalog.default is not None
    assert len(catalog.folder_entries()) == 16
    for entry in catalog.folder_entries():
        assert entry.target is not None
        assert entry.label.endswith(entry.kind.folder)


def test_the_default_dataset_is_six_objects_of_penguins_copied_line_for_line():
    for suffix in (".csv", ".dat"):
        source = PENGUINS.with_suffix(suffix).read_bytes().splitlines(keepends=True)
        default = (DATASETS / f"default{suffix}").read_bytes().splitlines(keepends=True)
        assert default[1:7] == [source[row] for row in SOURCE_ROWS]
        assert default[-1] == source[-1]
        assert default[0].rstrip() in (b"6,6,3,,,,", b"6 6 3")


@pytest.mark.resources
def test_the_default_dataset_equals_the_dataset_sheet_of_the_example():
    assert EXAMPLE is not None
    from_file = resolve_dataset("default", start=ROOT)
    from_example = load_dataset(EXAMPLE)
    assert from_file.content_hash() == from_example.content_hash()
    assert from_example.source_rows == SOURCE_ROWS == from_file.source_rows
    assert from_file.name == "Penguins (6, 6, 3)"
    np.testing.assert_array_equal(from_file.y, [4250, 3400, 4750, 4875, 6000, 3250])
    assert from_file.dataset_type is DatasetType.HETEROGENEOUS
    assert [from_file.feature_title(j) for j in range(6)] == [
        "x₁ island",
        "x₂ bill length",
        "x₃ bill depth",
        "x₄ flipper length",
        "x₅ sex",
        "x₆ species",
    ]
    assert from_file.target_title == "y body mass (g)"
    assert from_file.category(0, 2) == "Dream"
    assert from_file.category(5, 3) == "Gentoo"
    assert from_file.category(1, 39.7) == "?"
    assert extended_text(from_example, ".csv").encode() == (DATASETS / "default.csv").read_bytes()
    assert detect_format(EXAMPLE) == "eps-cis-example"


def test_the_builtin_copies_equal_the_folder():
    folder = {p.name: p.read_bytes() for p in DATASETS.rglob("*.csv") if p.name != "default.csv"}
    package = ROOT / "src" / "eps_cis" / "data" / "datasets"
    copies = {p.name: p.read_bytes() for p in package.glob("*.csv")}
    assert copies.pop("Penguins (6, 6, 3).csv") == (DATASETS / "default.csv").read_bytes()
    assert copies == folder
    assert builtin_datasets()[0].id == DEFAULT_BUILTIN
    assert len(builtin_datasets()) == len(folder) + 1  # 17 once the fetched datasets are present
    assert load_builtin("default").content_hash() == resolve_dataset(start=ROOT).content_hash()
    assert find_builtin("nothing") is None
    with pytest.raises(DatasetError, match="unknown built-in"):
        load_builtin("nothing")


def test_regression_set_up_takes_the_target_out_and_appends_the_class():
    lab = read_lab(PENGUINS.with_suffix(".dat"))
    data = as_regression(lab, 5, name="p")
    assert data.n == 6
    np.testing.assert_array_equal(data.y, lab.values[:, 4])
    np.testing.assert_array_equal(data.X[:, :4], lab.values[:, :4])
    np.testing.assert_array_equal(data.X[:, 4], lab.values[:, 5])
    np.testing.assert_array_equal(data.X[:, 5], lab.labels)
    assert data.type_flags == (0, 1, 1, 1, 0, 0)
    assert data.target_name == "x5"
    dropped = as_regression(lab, 5, class_as_feature=False)
    assert dropped.n == 5
    assert dropped.to_lab() is lab
    with pytest.raises(DatasetError, match="nominal"):
        as_regression(lab, 1)
    with pytest.raises(DatasetError, match="out of range"):
        as_regression(lab, 7)
    single = LabTable(np.array([[1.0], [2.0]]), np.array([1, 2]), (1,))
    with pytest.raises(DatasetError, match="no feature is left"):
        as_regression(single, 1, class_as_feature=False)


def test_the_dataset_type_is_decided_after_the_set_up():
    cats = resolve_dataset("cats-144", start=ROOT)
    assert cats.dataset_type is DatasetType.HETEROGENEOUS  # Bwt + the class (sex)
    no_class = resolve_dataset("cats-144", start=ROOT, options=LoadOptions(class_as_feature=False))
    assert no_class.dataset_type is DatasetType.QUANTITATIVE
    assert no_class.target_title == "y heart weight (g)"


def test_subsets_keep_their_lab_table_and_write_in_the_author_layout(tmp_path: Path):
    data = resolve_dataset("default", start=ROOT)
    part = data.subset([0, 2, 3], name="R")
    assert part.object_ids == ("S₁", "S₃", "S₄")
    assert part.source_rows == (134, 223, 242)
    lab = part.to_lab()
    assert lab.shape == (3, 6, 2)
    assert shape_name("Penguins (6, 6, 3)", part) == "Penguins (3, 6, 2)"
    path = write_extended(part, tmp_path / "selected.csv")
    assert path.read_bytes().startswith(b"3,6,2,,,,\r\n2,39.7,17.9,193,4250,2,1\r\n")
    with pytest.raises(DatasetError, match="already exists"):
        write_extended(part, path, overwrite=False)
    again = read_lab(path)
    np.testing.assert_array_equal(again.values, lab.values)
    dat = write_extended(part, tmp_path / "selected.dat")
    assert dat.read_bytes().splitlines()[1] == b"2.0 39.7 17.9 193.0 4250.0 2.0 1"
    with pytest.raises(DatasetError, match="written as"):
        extended_text(part, ".txt")
    with pytest.raises(DatasetError, match="dialect"):
        extended_text(part, ".dat", "other")


def test_numbers_follow_the_author_conventions():
    assert csv_number(193.0) == "193"
    assert csv_number(39.7) == "39.7"
    assert csv_number(3e-05) == "0.00003"
    assert dat_number(193) == "193.0"
    assert dat_number(3e-05) == "0.00003"


def test_a_dataset_without_lab_table_writes_the_target_last():
    data = Dataset(
        X=np.array([[1.0, 2], [3, 1]]), y=[10.5, 20], feature_types=("quantitative", "nominal")
    )
    lab = data.to_lab()
    assert lab.flags == (1, 0, 1)
    assert extended_text(data, ".csv") == "2,3,1,\r\n1,2,10.5,1\r\n3,1,20,1\r\n1,0,1,\r\n"


def test_convention_problems_are_reported(tmp_path: Path):
    lab = read_lab(DATASETS / "default.csv")
    bad = tmp_path / "default.csv"
    bad.write_bytes((DATASETS / "default.csv").read_bytes().replace(b"\r\n", b"\n"))
    assert "CRLF" in convention_problem(bad, lab)
    bad.write_bytes((DATASETS / "default.csv").read_bytes().replace(b"39.7", b"39.70"))
    assert "cell 2 is '39.70'" in convention_problem(bad, lab)
    bad.write_bytes((DATASETS / "default.csv").read_bytes() + b"extra\r\n")
    assert "after the type row" in convention_problem(bad, lab)
    bad.write_bytes(b"6,6,3,,,,\r\n")
    assert "ends before" in convention_problem(bad, lab)
    assert "cannot be compared" in convention_problem(tmp_path / "missing.csv", lab)


def test_folder_checks_find_wrong_files(tmp_path: Path):
    family = tmp_path / "Quantitative" / "Penguins"
    family.mkdir(parents=True)
    (family / "Penguins (333, 6, 3).dat").write_bytes(PENGUINS.with_suffix(".dat").read_bytes())
    (family / "Penguins (333, 6, 3).csv").write_bytes((DATASETS / "default.csv").read_bytes())
    (family / "Unknown (7, 6, 3).dat").write_bytes((DATASETS / "default.dat").read_bytes())
    (family / "Broken (1, 1, 1).dat").write_bytes(b"1 1 1\n")
    catalog = discover(tmp_path)
    problems = {check.entry.name: " | ".join(check.problems) for check in catalog.check()}
    assert "different data" in problems["Penguins (333, 6, 3)"]
    assert "heterogeneous, but it is in Quantitative/" in problems["Penguins (333, 6, 3)"]
    assert "no regression target" in problems["Unknown (7, 6, 3)"]
    assert "first row says (6, 6, 3)" in problems["Unknown (7, 6, 3)"]
    assert "rows between" in problems["Broken (1, 1, 1)"]
    assert catalog.default is None
    assert check_entry(catalog.entries[0]).entry.family == "Penguins"


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("x y z\n", "first row"),
        ("2 1 1\n1 1\n1\n", "rows between"),
        ("1 2 1\n1 1\n1 1\n", "expected 2 features"),
        ("1 1 1\n? 1\n1\n", "missing value"),
        ("1 1 1\nabc 1\n1\n", "not a number"),
        ("1 1 1\ninf 1\n1\n", "not a finite"),
        ("1 1 1\n1 1\n1 1\n", "type row has 2 flags"),
        ("1 1 1\n1 1\n2\n", "flags must be 1"),
        ("1 1 1\n1 1.5\n1\n", "integer codes"),
    ],
)
def test_lab_files_with_errors_are_rejected(tmp_path: Path, text: str, message: str):
    path = tmp_path / "bad.dat"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(DatasetError, match=message):
        read_lab(path)


def test_lab_targets_are_declared_or_given(tmp_path: Path):
    path = tmp_path / "Mystery (6, 6, 3).dat"
    path.write_bytes((DATASETS / "default.dat").read_bytes())
    with pytest.raises(DatasetError, match="no target is declared"):
        load_dataset(path)
    given = load_dataset(path, LoadOptions(target=3))
    assert given.target_name == "x3"
    with pytest.raises(DatasetError, match="no column names"):
        load_dataset(path, LoadOptions(target="body_mass_g"))
    named = load_dataset(DATASETS / "default.dat", LoadOptions(target="body_mass_g"))
    assert named.target_name == "body_mass_g"
    other = load_dataset(DATASETS / "default.dat", LoadOptions(target=2))
    assert other.target_name == "x2"
    assert other.target_unit == ""
    assert target_for("Nothing (1, 1, 1)") is None


def _write_table(path: Path, rows: list[list[object]]) -> Path:
    with path.open("w", encoding="utf-8", newline="") as handle:
        csv.writer(handle).writerows(rows)
    return path


def test_csv_tables_are_read_with_a_named_target(tmp_path: Path):
    path = _write_table(
        tmp_path / "table.csv",
        [
            ["id", "mass", "colour", "length", "kind"],
            ["a", 10, "red", 1.5, "K"],
            ["b", 12, "blue", 2.5, "L"],
            ["c", 15, "red", 3.0, "K"],
        ],
    )
    assert detect_format(path) == "csv"
    options = LoadOptions(target="mass", class_column="kind", id_column="id")
    data = load_dataset(path, options)
    assert data.feature_names == ("colour", "length", "kind")
    assert data.type_flags == (0, 1, 0)
    assert data.object_ids == ("a", "b", "c")
    np.testing.assert_array_equal(data.X[:, 0], [2, 1, 2])
    assert data.categories["colour"] == ("blue", "red")
    np.testing.assert_array_equal(data.y, [10, 12, 15])
    dropped = load_dataset(path, LoadOptions(target=2, class_column="kind", class_as_feature=False))
    assert dropped.feature_names == ("id", "colour", "length")
    typed = load_dataset(path, LoadOptions(target="mass", feature_types={"length": "nominal"}))
    assert typed.type_flags == (0, 0, 0, 0)
    with pytest.raises(DatasetError, match="needs a target"):
        load_dataset(path)
    with pytest.raises(DatasetError, match="no target column"):
        load_dataset(path, LoadOptions(target="weight"))
    with pytest.raises(DatasetError, match="out of range"):
        load_dataset(path, LoadOptions(target=9))
    with pytest.raises(DatasetError, match="not numeric"):
        load_dataset(path, LoadOptions(target="colour"))


def test_tables_with_missing_values_or_nothing_left_are_rejected(tmp_path: Path):
    missing = _write_table(tmp_path / "m.csv", [["a", "y"], [1, 2], ["?", 3]])
    with pytest.raises(DatasetError, match="missing values"):
        load_dataset(missing, LoadOptions(target="y"))
    alone = _write_table(tmp_path / "a.csv", [["y"], [1], [2]])
    with pytest.raises(DatasetError, match="no feature is left"):
        load_dataset(alone, LoadOptions(target="y"))
    empty = _write_table(tmp_path / "e.csv", [["a", "y"]])
    with pytest.raises(DatasetError, match="no rows"):
        load_dataset(empty, LoadOptions(target="y"))
    (tmp_path / "z.csv").write_text("", encoding="utf-8")
    with pytest.raises(DatasetError, match="empty"):
        load_dataset(tmp_path / "z.csv", LoadOptions(format="csv", target="y"))


def test_excel_tables_are_read(tmp_path: Path):
    book = new_book()
    sheet = book.active
    sheet.title = "Data"
    for row in (["x", "y"], [1, 2.5], [2, 3.5]):
        sheet.append(row)
    path = tmp_path / "table.xlsx"
    book.save(path)
    assert detect_format(path) == "xlsx"
    data = load_dataset(path, LoadOptions(target="y", sheet="Data"))
    np.testing.assert_array_equal(data.y, [2.5, 3.5])
    with pytest.raises(DatasetError, match="no sheet"):
        load_dataset(path, LoadOptions(target="y", sheet="Other"))
    with pytest.raises(DatasetError, match="no sheet 'Dataset'"):
        load_dataset(path, LoadOptions(format="eps-cis-example"))


def test_formats_and_files_are_checked(tmp_path: Path):
    with pytest.raises(DatasetError, match="not found"):
        load_dataset(tmp_path / "none.dat")
    odd = tmp_path / "data.json"
    odd.write_text("{}", encoding="utf-8")
    with pytest.raises(DatasetError, match="unknown dataset format"):
        load_dataset(odd)
    with pytest.raises(DatasetError, match="unknown dataset format 'json'"):
        load_dataset(DATASETS / "default.dat", LoadOptions(format="json"))
    assert detect_format(tmp_path / "x.parquet") == "parquet"
    broken = tmp_path / "broken.xlsx"
    broken.write_bytes(b"not an Excel file")
    assert detect_format(broken) == "xlsx"


def test_names_resolve_to_the_folder_or_the_builtin_copies(tmp_path: Path, monkeypatch):
    assert resolve_dataset("penguins-333", start=ROOT).m == 333
    assert resolve_dataset("Penguins (333, 6, 3)", start=ROOT).m == 333
    assert resolve_dataset("builtin:heart-disease-270").m == 270
    assert resolve_dataset(str(DATASETS / "default.csv")).m == 6
    assert dataset_id("Heart Disease (270, 13, 2)") == "heart-disease-270"
    with pytest.raises(DatasetError, match="unknown dataset"):
        resolve_dataset("nothing", start=ROOT)
    with pytest.raises(DatasetError, match="not found"):
        resolve_dataset("nothing.dat", start=ROOT)
    monkeypatch.setenv("EPS_CIS_DATASETS", str(tmp_path / "missing"))
    assert find_datasets_root() is None
    assert resolve_dataset("glass-214").source == "builtin:glass-214"
    monkeypatch.setenv("EPS_CIS_DATASETS", str(DATASETS))
    assert find_datasets_root() == DATASETS
    monkeypatch.delenv("EPS_CIS_DATASETS")
    monkeypatch.chdir(tmp_path)
    assert find_datasets_root() is None
    assert resolve_dataset().source == "builtin:penguins-6"


def test_datasets_validate_their_content():
    with pytest.raises(DatasetError, match="2-D"):
        Dataset(X=np.zeros(3), y=np.zeros(3), feature_types=("quantitative",))
    with pytest.raises(DatasetError, match="at least one object"):
        Dataset(X=np.zeros((0, 1)), y=np.zeros(0), feature_types=("quantitative",))
    with pytest.raises(DatasetError, match="non-finite"):
        Dataset(X=[[np.nan]], y=[1.0], feature_types=("quantitative",))
    with pytest.raises(DatasetError, match="target values"):
        Dataset(X=[[1.0]], y=[1.0, 2.0], feature_types=("quantitative",))
    with pytest.raises(DatasetError, match="feature types"):
        Dataset(X=[[1.0]], y=[1.0], feature_types=())
    with pytest.raises(DatasetError, match="unique"):
        Dataset(X=[[1.0, 2.0]], y=[1.0], feature_types=("nominal",) * 2, feature_names=("a", "a"))
    with pytest.raises(DatasetError, match="feature labels"):
        Dataset(X=[[1.0]], y=[1.0], feature_types=("nominal",), feature_labels=("a", "b"))
    with pytest.raises(DatasetError, match="source rows"):
        Dataset(X=[[1.0]], y=[1.0], feature_types=("nominal",), source_rows=(1, 2))
    with pytest.raises(DatasetError, match="unknown features"):
        Dataset(X=[[1.0]], y=[1.0], feature_types=("nominal",), categories={"z": ("a",)})
    data = Dataset(X=[[1.0]], y=[1.0], feature_types=("nominal",))
    with pytest.raises(DatasetError, match="unknown features"):
        data.with_feature_types({"z": "nominal"})
    assert data.with_feature_types({"x₁": FeatureType.QUANTITATIVE}).type_flags == (1,)
    assert "Dataset('dataset', m=1, n=1" in repr(data)
    with pytest.raises(DatasetError, match="flags must be 1"):
        FeatureType.from_flag(2)
    with pytest.raises(DatasetError, match="class labels"):
        LabTable(np.ones((2, 1)), np.ones(3), (1,))
    with pytest.raises(DatasetError, match="type flags"):
        LabTable(np.ones((2, 1)), np.ones(2), (1, 1))
    with pytest.raises(DatasetError, match="at least one object"):
        LabTable(np.ones((0, 1)), np.ones(0), (1,))
    assert DatasetType.from_folder("Heterogeneous") is DatasetType.HETEROGENEOUS
    assert DatasetType.from_folder("Other") is None
