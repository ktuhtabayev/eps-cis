"""The download-and-prepare script of the datasets the repository does not hold (ADR-036)."""

from __future__ import annotations

import gzip
import hashlib
import importlib.util
import math
import struct
import sys
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "fetch_datasets", ROOT / "scripts" / "fetch_datasets.py"
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


fetch = _load()


# A data frame ``df`` (a factor f with levels a, b and a double x, each with one NA) in R's XDR
# serialization, written by hand: version 3, a pairlist of one tagged object.
def _int(value: int) -> bytes:
    return struct.pack(">i", value)


def _char(text: str) -> bytes:
    return _int(9) + _int(len(text)) + text.encode()


def _symbol(text: str) -> bytes:
    return _int(1) + _char(text)


def _strings(*texts: str) -> bytes:
    return _int(16) + _int(len(texts)) + b"".join(_char(t) for t in texts)


NIL = _int(254)
TAGGED_PAIR = _int(2 | 1 << 10)
WITH_ATTRIBUTES = 1 << 9


def _rdata() -> bytes:
    factor_attributes = (
        TAGGED_PAIR + _symbol("levels") + _strings("a", "b")
        + TAGGED_PAIR + _symbol("class") + _strings("factor") + NIL
    )  # fmt: skip
    factor = _int(13 | WITH_ATTRIBUTES) + _int(3) + _int(1) + _int(2) + _int(-(2**31))
    double = _int(14) + _int(3) + struct.pack(">3d", 1.5, math.nan, 3.0)
    frame_attributes = (
        TAGGED_PAIR
        + _symbol("names")
        + _strings("f", "x")
        + TAGGED_PAIR
        + _int(255 | 3 << 8)
        + _strings("data.frame")
        + NIL
    )  # fmt: skip  (the second "class" is a reference to symbol 3)
    frame = (
        _int(19 | WITH_ATTRIBUTES) + _int(2) + factor + factor_attributes + double
        + frame_attributes
    )  # fmt: skip
    body = _int(3) + _int(0x040400) + _int(0x030500) + _int(5) + b"UTF-8"
    body += TAGGED_PAIR + _symbol("df") + frame + NIL
    return gzip.compress(b"RDX3\nX\n" + body)


def test_the_r_reader_reads_a_data_frame() -> None:
    objects = fetch.read_rdata(_rdata())
    assert list(objects) == ["df"]
    names, rows, levels = fetch.data_frame(objects["df"])
    assert names == ["f", "x"]
    assert rows == [["a", 1.5], ["b", None], [None, 3.0]]
    assert levels == {"f": ["a", "b"]}
    assert objects["df"].attr("class") == ["data.frame"]


def test_the_r_reader_refuses_other_files() -> None:
    with pytest.raises(ValueError, match="XDR"):
        fetch.read_rdata(b"RDA2\nA\n")


ARFF = """% a comment
@relation demo
@attribute 'size' REAL
@attribute colour {red, 'dark blue', green}
@attribute class {p, q, r}
@data
1.5, red, p
?, green, r
2, 'dark blue', r
2, 'dark blue', r
"""


def test_the_arff_reader() -> None:
    attributes, rows = fetch.read_arff(ARFF)
    assert attributes == [("size", None), ("colour", ["red", "dark blue", "green"]),
                          ("class", ["p", "q", "r"])]  # fmt: skip
    assert rows[0] == ["1.5", "red", "p"]
    assert rows[2] == ["2", "dark blue", "r"]


def test_the_preparation_rules() -> None:
    attributes, rows = fetch.read_arff(ARFF)
    kept = fetch.without_duplicates(fetch.without_missing(rows))
    assert kept == [["1.5", "red", "p"], ["2", "dark blue", "r"]]
    table = fetch.lab_table(kept, [declared for _, declared in attributes[:-1]], ["p", "q", "r"])
    # Codes count only the values that occur: red → 1, dark blue → 2; classes p → 1, r → 2.
    assert table.values.tolist() == [[1.5, 1.0], [2.0, 2.0]]
    assert table.labels.tolist() == [1, 2]
    assert table.c == 2


def _recipe(tmp_path: Path, **changes: str) -> object:
    blob = ARFF.encode()
    (tmp_path / "demo.arff").write_bytes(blob)
    table = fetch._arff_table(blob, duplicates=True)
    files = {s: fetch.extended_text(table, s).encode() for s in (".csv", ".dat")}
    fields = {
        "stem": "Demo/Demo (2, 2, 2)",
        "url": "https://example.invalid/demo.arff",
        "source_sha256": fetch.sha256(blob),
        "build": lambda data: fetch._arff_table(data, duplicates=True),
        "csv_sha256": hashlib.sha256(files[".csv"]).hexdigest(),
        "dat_sha256": hashlib.sha256(files[".dat"]).hexdigest(),
    }
    return fetch.Recipe(**{**fields, **changes})


def test_prepare_checks_the_source_and_the_files(tmp_path: Path) -> None:
    files = fetch.prepare(_recipe(tmp_path), tmp_path)
    assert files[".csv"].splitlines()[0] == b"2,2,2"
    with pytest.raises(ValueError, match="the source changed"):
        fetch.prepare(_recipe(tmp_path, source_sha256="0" * 64), tmp_path)
    with pytest.raises(ValueError, match="differs from the original"):
        fetch.prepare(_recipe(tmp_path, dat_sha256="0" * 64), tmp_path)


def test_the_dataset_files_are_as_published() -> None:
    problems = fetch.check(ROOT / "datasets")
    fetched = {recipe.stem for recipe in fetch.RECIPES}
    # The six fetched datasets may be absent (a fresh clone); nothing present may differ.
    assert [p for p in problems if not p.startswith("missing: ")] == []
    missing = {p.removeprefix("missing: ").rsplit(".", 1)[0] for p in problems}
    assert missing <= fetched
    assert len(fetch.RECIPES) + len(fetch.INCLUDED) == 17


def test_check_reports_missing_files(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert fetch.main(["--check", "--datasets", str(tmp_path)]) == 1
    assert "34 problems" in capsys.readouterr().out


def test_main_writes_the_folder_files_and_the_package_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    downloads = tmp_path / "downloads"
    downloads.mkdir()
    monkeypatch.setattr(fetch, "RECIPES", (_recipe(downloads),))
    datasets, package = tmp_path / "datasets", tmp_path / "package"
    arguments = ["--datasets", str(datasets), "--downloads", str(downloads)]
    assert fetch.main([*arguments, "--package", str(package)]) == 0
    written = datasets / "Demo" / "Demo (2, 2, 2).csv"
    assert (package / "Demo (2, 2, 2).csv").read_bytes() == written.read_bytes()
    assert (datasets / "Demo" / "Demo (2, 2, 2).dat").is_file()
