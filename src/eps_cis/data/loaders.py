"""Loading regression datasets from files (ADR-008, ADR-009).

Formats (``LoadOptions.format``; ``auto`` detects them):

``extended``
    the author's lab layout (``.csv``/``.dat``): ``m n c``, m rows of n features and the class, the
    n type flags. The target is the family's declared one (:mod:`.targets`) unless given.
``eps-cis-workbook``
    the *Dataset* sheet of the ε-CIS workbook: the six objects S₁ … S₆ with their source rows,
    x₁ … x₆ and y.
``csv``, ``xlsx``, ``parquet``
    a table with a header row; the target column is given by name or 1-based number, an optional
    class column becomes a nominal feature, numeric columns are quantitative and text columns
    nominal (their categories coded 1, 2, … in sorted order).

Missing values are errors: ε-CIS has no rule for them.
"""

from __future__ import annotations

import csv
import math
import re
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from eps_cis.core.arrays import FloatArray
from eps_cis.data.schema import (
    Dataset,
    FeatureType,
    LabTable,
    as_regression,
    labels_of,
)
from eps_cis.data.targets import (
    DEFAULT_NAME,
    DEFAULT_SOURCE_ROWS,
    PENGUINS,
    TargetSpec,
    target_for,
)
from eps_cis.errors import DatasetError

FORMATS = ("auto", "extended", "eps-cis-workbook", "csv", "xlsx", "parquet")
"""The dataset formats."""
WORKBOOK_SHEET = "Dataset"
"""The workbook's sheet of the experiment's objects."""
MISSING = frozenset({"", "?", "na", "nan", "null", "none"})
"""Cells read as a missing value."""
_MAX_REPORTED = 10


@dataclass(frozen=True)
class LoadOptions:
    """How to read a dataset file."""

    format: str = "auto"
    """One of :data:`FORMATS`."""
    target: int | str | None = None
    """The target: a 1-based feature (lab layout) or column (table) number, or a column name;
    ``None`` takes the declared target of a lab file (:mod:`.targets`)."""
    class_as_feature: bool = True
    """Keep the class column as a nominal feature (ADR-008)."""
    sheet: str | None = None
    """The sheet of an Excel file."""
    class_column: str | None = None
    """A table's class column (becomes a nominal feature)."""
    id_column: str | None = None
    """A table's column of object names."""
    feature_types: Mapping[str, str] | None = None
    """Feature name → ``quantitative`` | ``nominal``, replacing the detected types."""
    name: str | None = None
    """Name of the dataset; the file name by default."""


def display_source(path: Path) -> str:
    """``path`` relative to the working folder when it lies inside it, else its name.

    Datasets, manifests and exports never record an absolute path (ADR-016).
    """
    try:
        return path.resolve().relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return path.name


# ---------------------------------------------------------------------- the lab layout

_HEADER = re.compile(r"^\s*(\d+)[,\s]+(\d+)[,\s]+(\d+)[,\s]*$")


def _tokens(line: str, kind: str) -> list[str]:
    return line.split(",") if kind == ".csv" else line.split()


def _number(token: str, where: str) -> float:
    text = token.strip()
    if text.lower() in MISSING:
        raise DatasetError(f"{where}: missing value {token!r}")
    try:
        value = float(text)
    except ValueError:
        raise DatasetError(f"{where}: {token!r} is not a number") from None
    if not math.isfinite(value):
        raise DatasetError(f"{where}: {token!r} is not a finite number")
    return value


def read_lab(path: Path) -> LabTable:
    """Read a file of the author's lab layout (``.csv`` comma- or ``.dat`` space-separated).

    Raises:
        DatasetError: The file does not follow the layout.
    """
    kind = path.suffix.lower()
    if kind not in (".csv", ".dat"):
        raise DatasetError(f"{path.name}: the lab layout is a .csv or .dat file")
    try:
        lines = path.read_text(encoding="utf-8-sig").splitlines()
    except (OSError, UnicodeDecodeError) as error:
        raise DatasetError(f"{path.name}: cannot be read ({error})") from error
    lines = [line for line in lines if line.strip()]
    header = _HEADER.match(lines[0]) if lines else None
    if header is None:
        raise DatasetError(
            f"{path.name}: the first row must be 'm n c' (objects, features, classes)"
        )
    m, n, c = (int(header.group(i)) for i in (1, 2, 3))
    if len(lines) != m + 2:
        raise DatasetError(
            f"{path.name}: the header announces {m} objects; the file has {len(lines) - 2} rows "
            "between the header and the type row"
        )
    values = np.empty((m, n), dtype=np.float64)
    labels = np.empty(m, dtype=np.float64)
    for i, line in enumerate(lines[1 : m + 1]):
        cells = _tokens(line, kind)
        if len(cells) != n + 1:
            raise DatasetError(
                f"{path.name}, object {i + 1}: {len(cells)} values, expected {n} features + class"
            )
        for j, cell in enumerate(cells[:n]):
            values[i, j] = _number(cell, f"{path.name}, object {i + 1}, feature {j + 1}")
        labels[i] = _number(cells[n], f"{path.name}, object {i + 1}, class")
    flag_cells = [cell for cell in _tokens(lines[-1], kind) if cell.strip()]
    if len(flag_cells) != n:
        raise DatasetError(
            f"{path.name}: the type row has {len(flag_cells)} flags for {n} features"
        )
    flags = tuple(int(_number(cell, f"{path.name}, type row")) for cell in flag_cells)
    return LabTable(values, labels_of(labels), flags, c)


def lab_dataset(
    lab: LabTable,
    stem: str,
    options: LoadOptions,
    *,
    source: str | None = None,
    spec: TargetSpec | None = None,
    source_rows: Sequence[int] = (),
) -> Dataset:
    """The regression set-up of a lab table with the declared or the given target.

    Raises:
        DatasetError: No target is declared or given, or it is not a quantitative feature.
    """
    declared = spec if spec is not None else target_for(stem)
    name = options.name or stem
    if options.target is None:
        if declared is None:
            raise DatasetError(
                f"{name}: no target is declared for this dataset; give one "
                "(dataset.target: the 1-based number of a quantitative feature)"
            )
        target = declared.feature
    elif isinstance(options.target, int):
        target = options.target
    elif declared is not None and options.target == declared.name:
        target = declared.feature
    else:
        raise DatasetError(
            f"{name}: the lab layout has no column names; give the target as a 1-based number"
        )
    same = declared is not None and target == declared.feature
    dataset = as_regression(
        lab,
        target,
        class_as_feature=options.class_as_feature,
        name=name,
        target_name=declared.name if same and declared else "",
        target_label=declared.label if same and declared else "",
        target_unit=declared.unit if same and declared else "",
        file_labels=declared.file_labels if declared else (),
        class_label=declared.class_label if declared else "class",
        categories=declared.categories if declared else None,
        source_rows=source_rows,
        source=source,
    )
    return _override_types(dataset, options.feature_types)


def load_extended(path: Path, options: LoadOptions) -> Dataset:
    """A lab file (``.csv``/``.dat``) as a regression dataset (format ``extended``)."""
    default = path.stem == "default"
    if default and options.name is None:
        options = replace(options, name=DEFAULT_NAME)
    return lab_dataset(
        read_lab(path),
        path.stem,
        options,
        source=display_source(path),
        source_rows=DEFAULT_SOURCE_ROWS if default else (),
    )


# ---------------------------------------------------------------------- the workbook


def _open_workbook(path: Path) -> Any:
    from openpyxl import load_workbook

    try:
        return load_workbook(path, data_only=True, read_only=True)
    except Exception as error:  # openpyxl raises many types for a bad file
        raise DatasetError(f"{path.name}: not a readable Excel workbook ({error})") from error


def _looks_like_workbook(path: Path) -> bool:
    try:
        book = _open_workbook(path)
    except DatasetError:
        return False
    try:
        if WORKBOOK_SHEET not in book.sheetnames:
            return False
        title = book[WORKBOOK_SHEET]["A1"].value
        return isinstance(title, str) and title.startswith("Dataset ·")
    finally:
        book.close()


_HEADING = re.compile(r"^(?P<name>[xy][₀-₉]*)\s*(?P<label>.*?)(?:\s*\((?P<unit>[^)]*)\))?$")


def load_workbook_dataset(path: Path, options: LoadOptions) -> Dataset:
    """The *Dataset* sheet of the ε-CIS workbook: S₁ … S₆, x₁ … x₆ and y (body mass).

    The sheet shows the regression view; the lab table of the same objects is rebuilt in the
    file's column order (the target back at feature 5, species as the class), so the dataset is
    identical to ``datasets/default.dat``.

    Raises:
        DatasetError: The sheet does not have the workbook's layout.
    """
    book = _open_workbook(path)
    try:
        if WORKBOOK_SHEET not in book.sheetnames:
            raise DatasetError(f"{path.name}: no sheet {WORKBOOK_SHEET!r}")
        rows = list(book[WORKBOOK_SHEET].iter_rows(min_row=4, max_row=40, values_only=True))
    finally:
        book.close()
    header = rows[0]
    target_col = next(
        (k for k, cell in enumerate(header) if isinstance(cell, str) and cell.startswith("y ")),
        None,
    )
    if target_col is None or header[1] != "Source row":
        raise DatasetError(f"{path.name}: the sheet {WORKBOOK_SHEET!r} has an unknown layout")
    feature_cols = range(2, target_col)
    objects = []
    type_row: tuple[Any, ...] | None = None
    for row in rows[1:]:
        first = row[0]
        if first == "Type":
            type_row = row
            break
        if isinstance(first, str) and first.startswith("S"):
            objects.append(row)
    if not objects or type_row is None:
        raise DatasetError(f"{path.name}: no objects or no type row on {WORKBOOK_SHEET!r}")
    where = f"{path.name}, {WORKBOOK_SHEET}"
    X = np.array(
        [[_number(str(row[k]), where) for k in feature_cols] for row in objects], dtype=np.float64
    )
    y = np.array([_number(str(row[target_col]), where) for row in objects], dtype=np.float64)
    source_rows = tuple(int(_number(str(row[1]), where)) for row in objects)
    flags = [int(_number(str(type_row[k]), where)) for k in feature_cols]
    spec = PENGUINS
    column = spec.feature - 1
    values = np.insert(X[:, :-1], column, y, axis=1)
    lab = LabTable(values, labels_of(X[:, -1]), (*flags[:column], 1, *flags[column:-1]))
    stem = options.name or DEFAULT_NAME
    return lab_dataset(
        lab,
        stem,
        LoadOptions(name=stem, class_as_feature=True, feature_types=options.feature_types),
        source=display_source(path),
        spec=spec,
        source_rows=source_rows,
    )


# ---------------------------------------------------------------------- tables


def _is_missing(value: object) -> bool:
    return value is None or (isinstance(value, str) and value.strip().lower() in MISSING)


def _as_float(value: object) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int | float):
        return float(value) if math.isfinite(float(value)) else None
    if isinstance(value, str):
        try:
            number = float(value.strip())
        except ValueError:
            return None
        return number if math.isfinite(number) else None
    return None


def _column(header: Sequence[str], key: int | str, what: str, name: str) -> int:
    if isinstance(key, int):
        if not 1 <= key <= len(header):
            raise DatasetError(f"{name}: {what} column {key} is out of range 1 … {len(header)}")
        return key - 1
    if key not in header:
        raise DatasetError(f"{name}: no {what} column {key!r} (columns: {', '.join(header)})")
    return header.index(key)


def _codes(values: list[object]) -> tuple[FloatArray, tuple[str, ...]]:
    """Category codes 1, 2, … for text values in sorted order (numbers keep their value)."""
    numbers = [_as_float(v) for v in values]
    if all(number is not None for number in numbers):
        return np.array(numbers, dtype=np.float64), ()
    categories = tuple(sorted({str(v).strip() for v in values}))
    code = {category: index + 1 for index, category in enumerate(categories)}
    return np.array([code[str(v).strip()] for v in values], dtype=np.float64), categories


def table_to_dataset(
    header: Sequence[object],
    rows: Sequence[Sequence[object]],
    options: LoadOptions,
    *,
    name: str,
    source: str | None = None,
) -> Dataset:
    """A table with a header row as a regression dataset.

    Raises:
        DatasetError: No target is given, a value is missing, or the target is not numeric.
    """
    columns = [str(cell).strip() if cell is not None else "" for cell in header]
    if options.target is None:
        raise DatasetError(f"{name}: a table needs a target (dataset.target: a column)")
    width = len(columns)
    body = [
        tuple(row) + (None,) * (width - len(row))
        for row in rows
        if any(c is not None and str(c).strip() for c in row)
    ]
    if not body:
        raise DatasetError(f"{name}: the table has no rows")
    missing = [
        f"({i + 1}, {columns[k] or k + 1})"
        for i, row in enumerate(body)
        for k in range(width)
        if _is_missing(row[k])
    ]
    if missing:
        raise DatasetError(
            f"{name}: missing values at (row, column) {', '.join(missing[:_MAX_REPORTED])}"
        )
    target = _column(columns, options.target, "target", name)
    special = {target}
    class_col = (
        _column(columns, options.class_column, "class", name) if options.class_column else None
    )
    id_col = _column(columns, options.id_column, "id", name) if options.id_column else None
    special |= {k for k in (class_col, id_col) if k is not None}
    y_values = [_as_float(row[target]) for row in body]
    if any(value is None for value in y_values):
        raise DatasetError(f"{name}: the target column {columns[target]!r} is not numeric")
    feature_cols = [k for k in range(width) if k not in special]
    if class_col is not None and options.class_as_feature:
        feature_cols.append(class_col)
    if not feature_cols:
        raise DatasetError(f"{name}: no feature is left once the target is taken out")
    data, types, categories = [], [], {}
    names = [columns[k] or f"column {k + 1}" for k in feature_cols]
    for k, feature in zip(feature_cols, names, strict=True):
        values, cats = _codes([row[k] for row in body])
        data.append(values)
        nominal = bool(cats) or k == class_col
        types.append(FeatureType.NOMINAL if nominal else FeatureType.QUANTITATIVE)
        if cats:
            categories[feature] = cats
    ids = tuple(str(row[id_col]).strip() for row in body) if id_col is not None else ()
    dataset = Dataset(
        X=np.column_stack(data),
        y=np.array(y_values, dtype=np.float64),
        feature_types=tuple(types),
        feature_names=tuple(names),
        object_ids=ids,
        name=name,
        target_name=columns[target],
        categories=categories,
        source=source,
    )
    return _override_types(dataset, options.feature_types)


def _override_types(dataset: Dataset, types: Mapping[str, str] | None) -> Dataset:
    if not types:
        return dataset
    return dataset.with_feature_types({key: FeatureType(value) for key, value in types.items()})


def _csv_rows(path: Path) -> Iterator[list[str]]:
    try:
        with path.open(encoding="utf-8-sig", newline="") as handle:
            yield from csv.reader(handle)
    except (OSError, UnicodeDecodeError) as error:
        raise DatasetError(f"{path.name}: cannot be read ({error})") from error


def load_csv(path: Path, options: LoadOptions) -> Dataset:
    """A CSV table with a header row (format ``csv``)."""
    rows = list(_csv_rows(path))
    if not rows:
        raise DatasetError(f"{path.name}: the file is empty")
    return table_to_dataset(
        rows[0], rows[1:], options, name=options.name or path.stem, source=display_source(path)
    )


def load_xlsx(path: Path, options: LoadOptions) -> Dataset:
    """A table on a sheet of an Excel file (format ``xlsx``)."""
    book = _open_workbook(path)
    try:
        name = options.sheet or book.sheetnames[0]
        if name not in book.sheetnames:
            raise DatasetError(f"{path.name}: no sheet {name!r}")
        rows = list(book[name].iter_rows(values_only=True))
    finally:
        book.close()
    if not rows:
        raise DatasetError(f"{path.name}: the sheet {name!r} is empty")
    return table_to_dataset(
        rows[0], rows[1:], options, name=options.name or path.stem, source=display_source(path)
    )


def load_parquet(path: Path, options: LoadOptions) -> Dataset:  # pragma: no cover - optional
    """A Parquet table (format ``parquet``; needs ``pyarrow``)."""
    try:
        import pyarrow.parquet as pq  # type: ignore[import-not-found]
    except ImportError as error:
        raise DatasetError("reading Parquet needs the package pyarrow") from error
    table = pq.read_table(path)
    header = list(table.column_names)
    columns = [table.column(name).to_pylist() for name in header]
    rows = list(zip(*columns, strict=True))
    return table_to_dataset(
        header, rows, options, name=options.name or path.stem, source=display_source(path)
    )


# ---------------------------------------------------------------------- dispatch

Loader = Callable[[Path, LoadOptions], Dataset]

LOADERS: dict[str, Loader] = {
    "extended": load_extended,
    "eps-cis-workbook": load_workbook_dataset,
    "csv": load_csv,
    "xlsx": load_xlsx,
    "parquet": load_parquet,
}
"""Format → loader; plug-ins add to it through the entry-point group ``eps_cis.loaders``."""


def detect_format(path: Path) -> str:
    """The format of ``path``: ``.dat`` and a ``.csv`` starting with ``m,n,c`` are the lab layout.

    Raises:
        DatasetError: The extension is unknown.
    """
    suffix = path.suffix.lower()
    if suffix == ".dat":
        return "extended"
    if suffix == ".csv":
        try:
            with path.open(encoding="utf-8-sig") as handle:
                first = handle.readline()
        except OSError as error:
            raise DatasetError(f"{path.name}: cannot be read ({error})") from error
        return "extended" if _HEADER.match(first.strip()) else "csv"
    if suffix in (".xlsx", ".xlsm"):
        return "eps-cis-workbook" if _looks_like_workbook(path) else "xlsx"
    if suffix == ".parquet":
        return "parquet"
    raise DatasetError(f"{path.name}: unknown dataset format {suffix!r}")


def load_dataset(path: Path, options: LoadOptions | None = None) -> Dataset:
    """Load a regression dataset from ``path``.

    Raises:
        DatasetError: The file is missing, its format unknown or its content invalid.
    """
    opts = options or LoadOptions()
    if not path.is_file():
        raise DatasetError(f"dataset file not found: {path.name}")
    fmt = detect_format(path) if opts.format == "auto" else opts.format
    if fmt not in LOADERS:
        raise DatasetError(f"unknown dataset format {fmt!r} (known: {', '.join(LOADERS)})")
    return LOADERS[fmt](path, opts)
