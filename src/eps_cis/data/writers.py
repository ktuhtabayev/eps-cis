r"""Writing datasets in the author's lab layout — R and D of ε-CIS, folds, the default dataset.

The files follow the author's conventions byte for byte (ADR-009):

``.csv``
    comma-separated, CRLF line ends; the first row ``m,n,c`` padded with empty cells to n + 1
    cells; integral values without a decimal point (``193``), others in their shortest form
    (``39.7``, ``0.00003`` — never an exponent); the class code; the type row ends with an empty
    cell under the class column.
``.dat``
    space-separated, LF line ends; the first row ``m n c``; every feature value as a decimal
    (``193.0``, ``39.7``), the class code as an integer; the type row with n flags. Two of the
    author's older ``.dat`` files (German, Heart Disease) follow an earlier convention — CRLF line
    ends and integral values without a point, as in the ``.csv`` files; the dialect ``integral``
    reproduces them, and :func:`dat_dialect` tells which one a file uses.

A regression dataset is written through its lab table (:meth:`Dataset.to_lab`): the target back in
its column, the class last.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np

from eps_cis.data.schema import Dataset, LabTable, shape_text
from eps_cis.errors import DatasetError

EXTENDED_SUFFIXES = (".csv", ".dat")
"""The file types of the lab layout."""
DAT_DIALECTS = ("decimal", "integral")
"""The author's ``.dat`` conventions: current (LF, ``193.0``) and earlier (CRLF, ``193``)."""


def _decimal(value: float) -> str:
    """The shortest digits that read back as ``value``, never in exponent form (``0.00003``)."""
    return np.format_float_positional(float(value), unique=True, trim="0")


def csv_number(value: float) -> str:
    """``193.0`` → ``193``, ``39.7`` → ``39.7``, ``3e-05`` → ``0.00003`` (the author's .csv)."""
    return str(int(value)) if float(value).is_integer() else _decimal(value)


def dat_number(value: float) -> str:
    """``193`` → ``193.0``, ``39.7`` → ``39.7``, ``3e-05`` → ``0.00003`` (the author's .dat)."""
    return _decimal(value)


def _table(data: LabTable | Dataset) -> LabTable:
    return data.to_lab() if isinstance(data, Dataset) else data


def dat_dialect(path: Path) -> str:
    """``integral`` for a ``.dat`` file in the earlier convention (CRLF), else ``decimal``."""
    with path.open("rb") as handle:
        first = handle.readline()
    return "integral" if path.suffix.lower() == ".dat" and first.endswith(b"\r\n") else "decimal"


def line_end(suffix: str, dialect: str = "decimal") -> str:
    """The line end of a file type and ``.dat`` dialect: CRLF for ``.csv`` and ``integral``."""
    return "\r\n" if suffix.lower() == ".csv" or dialect == "integral" else "\n"


def extended_lines(
    data: LabTable | Dataset, suffix: str, dialect: str = "decimal"
) -> Iterator[str]:
    """The lines of a lab-layout file (``.csv`` or ``.dat``), without line ends.

    Raises:
        DatasetError: The suffix is neither ``.csv`` nor ``.dat``, or the dialect is unknown.
    """
    kind = suffix.lower()
    if kind not in EXTENDED_SUFFIXES:
        raise DatasetError(f"the lab layout is written as .csv or .dat, not {suffix!r}")
    if dialect not in DAT_DIALECTS:
        raise DatasetError(f"unknown .dat dialect {dialect!r} (known: {', '.join(DAT_DIALECTS)})")
    return _lines(_table(data), kind, dialect)


def _lines(lab: LabTable, kind: str, dialect: str) -> Iterator[str]:
    m, n, c = lab.shape
    flags = [str(flag) for flag in lab.flags]
    if kind == ".csv":
        yield ",".join([str(m), str(n), str(c)] + [""] * max(n + 1 - 3, 0))
        for row, label in zip(lab.values, lab.labels, strict=True):
            yield ",".join([*(csv_number(v) for v in row), str(int(label))])
        yield ",".join([*flags, ""])
        return
    number = csv_number if dialect == "integral" else dat_number
    yield f"{m} {n} {c}"
    for row, label in zip(lab.values, lab.labels, strict=True):
        yield " ".join([*(number(v) for v in row), str(int(label))])
    yield " ".join(flags)


def extended_text(data: LabTable | Dataset, suffix: str, dialect: str = "decimal") -> str:
    """The content of a lab-layout file (``.csv`` or ``.dat`` in the given dialect).

    Raises:
        DatasetError: The suffix is neither ``.csv`` nor ``.dat``, or the dialect is unknown.
    """
    end = line_end(suffix, dialect)
    return "".join(line + end for line in extended_lines(data, suffix, dialect))


def write_extended(data: LabTable | Dataset, path: Path, *, overwrite: bool = True) -> Path:
    """Write ``data`` to ``path`` (``.csv`` or ``.dat``) in the author's lab layout.

    Raises:
        DatasetError: The file exists and ``overwrite`` is false, or the suffix is unknown.
    """
    if path.exists() and not overwrite:
        raise DatasetError(f"{path.name} already exists")
    text = extended_text(data, path.suffix)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode("utf-8"))
    return path


def convention_problem(path: Path, data: LabTable | Dataset) -> str:
    """How the file ``path`` departs from the author's conventions for its data, or ``""``.

    The file is compared line by line with what :func:`write_extended` writes, so a file of any
    size is checked without holding its text in memory (ADR-009).
    """
    kind = path.suffix.lower()
    try:
        dialect = dat_dialect(path)
        end = line_end(kind, dialect).encode()
        with path.open("rb") as handle:
            for number, line in enumerate(extended_lines(data, kind, dialect), start=1):
                expected = line.encode("utf-8") + end
                actual = handle.readline()
                if actual != expected:
                    return f"{path.name}, line {number}: {_difference(actual, expected, kind)}"
            if handle.read(1):
                return f"{path.name}: text after the type row"
    except (OSError, DatasetError) as error:
        return f"{path.name}: cannot be compared with the conventions ({error})"
    return ""


def _difference(actual: bytes, expected: bytes, kind: str) -> str:
    """What makes the line ``actual`` differ from the line the conventions write."""
    end = "CRLF" if expected.endswith(b"\r\n") else "LF"
    if not actual:
        return "the file ends before the type row"
    if not actual.endswith(b"\n"):
        return f"the line must end with {end}"
    got = actual.rstrip(b"\r\n").decode("utf-8", "replace")
    want = expected.rstrip(b"\r\n").decode("utf-8")
    if got == want:
        return f"{kind} lines end with {end}"
    separator = "," if kind == ".csv" else " "
    got_cells, want_cells = got.split(separator), want.split(separator)
    for index, (a, b) in enumerate(zip(got_cells, want_cells, strict=False)):
        if a != b:
            return f"cell {index + 1} is {a!r}; the {kind} conventions write {b!r}"
    return f"{len(got_cells)} cells; the {kind} conventions write {len(want_cells)}"


def shape_name(name: str, data: LabTable | Dataset) -> str:
    """``Penguins (6, 6, 3)`` — the author's file naming (a trailing shape is replaced)."""
    base = name.rsplit(" (", 1)[0] if name.endswith(")") and " (" in name else name
    return f"{base} {shape_text(_table(data).shape)}"
