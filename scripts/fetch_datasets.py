r"""Download and prepare the datasets whose files are not redistributed with ε-CIS.

The sources of six of the sixteen datasets do not clearly allow redistribution (DATASETS.md), so
the repository holds this recipe instead of their files. For each of them the script downloads
the source from a pinned URL, checks its SHA-256, prepares it exactly as DATASETS.md describes
(missing values, duplicates, constant features; codes 1, 2, … in the declared order of the values
that occur) and writes
the ``.csv`` and ``.dat`` files into ``datasets/``, checking the SHA-256 of every file written. The
``.csv`` is also copied into the package (``src/eps_cis/data/datasets/``), which carries a copy of
every dataset of the folder (ADR-009).
Only the standard library, numpy and eps_cis are used (R data files are read by the small reader
of R's serialization format below).

Run from the repository root::

    python scripts/fetch_datasets.py            # download, prepare, check and write
    python scripts/fetch_datasets.py --check    # check the dataset files already present

``--check`` also checks the ten datasets that are part of the repository.
"""

from __future__ import annotations

import argparse
import bz2
import csv
import gzip
import hashlib
import io
import lzma
import math
import struct
import sys
import tempfile
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from eps_cis.data.schema import LabTable
from eps_cis.data.writers import extended_text

ROOT = Path(__file__).resolve().parents[1]
PACKAGE_COPIES = ROOT / "src" / "eps_cis" / "data" / "datasets"
"""The package's copies of the datasets' ``.csv`` files (the built-in datasets)."""
USER_AGENT = "eps-cis-fetch/1.0"

# ---------------------------------------------------------------------- R serialization (XDR)

NA_INTEGER = -(2**31)
NIL, REF = 254, 255
SPECIAL = {253, 252, 251, 247, 242, 241}  # environments and markers without content
PACKAGE, NAMESPACE, ENV, ALTREP = 250, 249, 4, 238
PAIRS = {2, 3, 5, 6, 239, 240}  # pairlist, closure, promise, language, attribute pairlists
SYM, CHAR, LGL, INT, REAL, CPLX, STR, VEC, EXPR, RAW = 1, 9, 10, 13, 14, 15, 16, 19, 20, 24


@dataclass
class RObject:
    """An R vector, list or pairlist and its attributes."""

    kind: int
    value: Any
    attributes: dict[str, Any] = field(default_factory=dict)

    def attr(self, name: str) -> Any:
        """The value of an attribute (``None`` when absent)."""
        found = self.attributes.get(name)
        return found.value if isinstance(found, RObject) else found


class _Reader:
    def __init__(self, data: bytes) -> None:
        self.data = data
        self.at = 0
        self.refs: list[Any] = []

    def raw(self, size: int) -> bytes:
        found = self.data[self.at : self.at + size]
        self.at += size
        return found

    def int(self) -> int:
        return int(struct.unpack(">i", self.raw(4))[0])

    def length(self) -> int:
        n = self.int()
        return (self.int() << 32) + self.int() if n == -1 else n

    def item(self) -> Any:
        flags = self.int()
        kind = flags & 0xFF
        has_attributes, has_tag = bool(flags & (1 << 9)), bool(flags & (1 << 10))
        if kind == NIL:
            return None
        if kind in SPECIAL:
            return RObject(kind, None)
        if kind == REF:
            index = flags >> 8 or self.int()
            return self.refs[index - 1]
        if kind == SYM:
            name = self.item()
            self.refs.append(name)
            return name
        if kind in (PACKAGE, NAMESPACE):
            self.int()
            found = RObject(kind, [self.item() for _ in range(self.int())])
            self.refs.append(found)
            return found
        if kind == ENV:
            found = RObject(ENV, None)
            self.refs.append(found)
            self.int()
            found.value = [self.item() for _ in range(3)]
            attributes = self.item()
            found.attributes = _pairs(attributes)
            return found
        if kind in PAIRS:
            attributes = _pairs(self.item()) if has_attributes else {}
            tag = self.item() if has_tag else None
            return RObject(2, (tag, self.item(), self.item()), attributes)
        if kind == CHAR:
            n = self.int()
            return None if n == -1 else self.raw(n).decode("utf-8", errors="replace")
        if kind == ALTREP:
            info, state, attributes = self.item(), self.item(), self.item()
            found = _altrep(info, state)
            found.attributes = _pairs(attributes)
            return found
        n = self.length()
        if kind in (LGL, INT):
            values: list[Any] = [
                None if v == NA_INTEGER else v for v in struct.unpack(f">{n}i", self.raw(4 * n))
            ]
        elif kind == REAL:
            values = list(struct.unpack(f">{n}d", self.raw(8 * n)))
        elif kind == CPLX:
            values = list(struct.unpack(f">{2 * n}d", self.raw(16 * n)))
        elif kind in (STR, VEC, EXPR):
            values = [self.item() for _ in range(n)]
        elif kind == RAW:
            values = list(self.raw(n))
        else:
            raise ValueError(f"R type {kind} is not supported")
        return RObject(kind, values, _pairs(self.item()) if has_attributes else {})


def _pairs(node: Any) -> dict[str, Any]:
    found: dict[str, Any] = {}
    while isinstance(node, RObject) and node.kind == 2:
        tag, car, node = node.value
        found[str(tag)] = car
    return found


def _altrep(info: Any, state: Any) -> RObject:
    kind = str(info.value[1])
    if kind == "compact_intseq":
        n, start, step = state.value
        return RObject(INT, [int(start + i * step) for i in range(int(n))])
    if kind == "compact_realseq":
        n, start, step = state.value
        return RObject(REAL, [start + i * step for i in range(int(n))])
    if kind.startswith("wrap_"):
        wrapped: RObject = state.value[0]
        return RObject(wrapped.kind, wrapped.value)
    raise ValueError(f"the R ALTREP class {kind} is not supported")


def read_rdata(blob: bytes) -> dict[str, RObject]:
    """The objects of an ``.rda`` / ``.RData`` file (XDR format) by name."""
    if blob[:2] == b"\x1f\x8b":
        blob = gzip.decompress(blob)
    elif blob[:3] == b"BZh":
        blob = bz2.decompress(blob)
    elif blob[:6] == b"\xfd7zXZ\x00":
        blob = lzma.decompress(blob)
    if blob[:5] not in (b"RDX2\n", b"RDX3\n") or blob[5:7] != b"X\n":
        raise ValueError("not an R data file in the XDR format")
    reader = _Reader(blob[7:])
    version = reader.int()
    reader.int()
    reader.int()
    if version == 3:
        reader.raw(reader.int())
    return _pairs(reader.item())


def data_frame(frame: RObject) -> tuple[list[str], list[list[Any]], dict[str, list[str]]]:
    """Rows of a data frame (factors as their levels, NA as ``None``) and the factor levels."""
    names = [str(name) for name in frame.attr("names")]
    columns: list[list[Any]] = []
    levels: dict[str, list[str]] = {}
    for name, column in zip(names, frame.value, strict=True):
        found = column.attr("levels")
        if found is not None:
            levels[name] = [str(level) for level in found]
            columns.append([None if v is None else found[v - 1] for v in column.value])
        elif column.kind == REAL:
            columns.append([None if math.isnan(v) else v for v in column.value])
        else:
            columns.append(list(column.value))
    return names, [list(row) for row in zip(*columns, strict=True)], levels


# ---------------------------------------------------------------------- ARFF


def read_arff(text: str) -> tuple[list[tuple[str, list[str] | None]], list[list[str]]]:
    """Attributes (name, declared nominal values or ``None``) and data rows of an ARFF file."""
    attributes: list[tuple[str, list[str] | None]] = []
    rows: list[list[str]] = []
    in_data = False
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("%"):
            continue
        if in_data:
            rows.append(_values(line))
        elif line.lower().startswith("@attribute"):
            rest = line[len("@attribute") :].strip()
            if rest[0] in "'\"":
                end = rest.index(rest[0], 1)
                name, kind = rest[1:end], rest[end + 1 :].strip()
            else:
                name, kind = rest.split(None, 1)
            nominal = _values(kind.strip("{} \t")) if kind.startswith("{") else None
            attributes.append((name, nominal))
        elif line.lower().startswith("@data"):
            in_data = True
    return attributes, rows


def _values(line: str) -> list[str]:
    """The comma-separated values of an ARFF line, quotes (' or ") removed."""
    quote = "'" if "'" in line else '"'
    reader = csv.reader(io.StringIO(line), quotechar=quote, skipinitialspace=True)
    return [value.strip() for value in next(reader)]


# ---------------------------------------------------------------------- preparation


def without_missing(rows: Sequence[Sequence[Any]]) -> list[list[Any]]:
    """The rows without a missing value (``None`` or ``?``)."""
    return [list(row) for row in rows if all(v is not None and v != "?" for v in row)]


def without_duplicates(rows: Sequence[Sequence[Any]]) -> list[list[Any]]:
    """The rows without repetitions (all columns, the class included); the first one is kept."""
    seen: set[tuple[Any, ...]] = set()
    kept = []
    for row in rows:
        if tuple(row) not in seen:
            seen.add(tuple(row))
            kept.append(list(row))
    return kept


def lab_table(
    rows: Sequence[Sequence[Any]],
    levels: Sequence[Sequence[Any] | None],
    classes: Sequence[Any],
) -> LabTable:
    """The lab table of rows whose last column is the class.

    A column with levels is nominal; one without is quantitative. Nominal values and classes are
    coded 1, 2, … in their declared order, counting only the values that occur in ``rows``.
    """
    values = np.empty((len(rows), len(levels)))
    for j, declared in enumerate(levels):
        column = [row[j] for row in rows]
        values[:, j] = (
            [float(v) for v in column]
            if declared is None
            else [_occurring(declared, column).index(v) + 1 for v in column]
        )
    occurring = _occurring(classes, [row[-1] for row in rows])
    labels = np.array([occurring.index(row[-1]) + 1 for row in rows])
    flags = tuple(1 if declared is None else 0 for declared in levels)
    return LabTable(values, labels, flags, len(occurring))


def _occurring(declared: Sequence[Any], column: Sequence[Any]) -> list[Any]:
    """The declared values that occur in ``column``, in their declared order."""
    found = set(column)
    return [value for value in declared if value in found]


def _frame_table(
    blob: bytes,
    name: str,
    features: Sequence[str],
    label: str,
    *,
    binary: Sequence[str] = (),
    classes: Sequence[Any] | None = None,
    missing: bool = True,
    duplicates: bool = False,
) -> LabTable:
    names, rows, levels = data_frame(read_rdata(blob)[name])
    if missing:
        rows = without_missing(rows)
    chosen = [[row[names.index(f)] for f in (*features, label)] for row in rows]
    if duplicates:
        chosen = without_duplicates(chosen)
    declared = [levels.get(f) or ([0, 1] if f in binary else None) for f in features]
    return lab_table(chosen, declared, classes if classes is not None else levels[label])


def _arff_table(blob: bytes, *, drop: int = 0, duplicates: bool = False) -> LabTable:
    attributes, rows = read_arff(blob.decode("utf-8"))
    attributes, rows = attributes[drop:], [row[drop:] for row in rows]
    rows = without_missing(rows)
    if duplicates:
        rows = without_duplicates(rows)
    classes = attributes[-1][1]
    if classes is None:  # pragma: no cover - every source declares its classes
        raise ValueError("the class attribute is not nominal")
    return lab_table(rows, [declared for _, declared in attributes[:-1]], classes)


def college(blob: bytes) -> LabTable:
    """ISLR College: 17 quantitative features, class Private (No, Yes)."""
    features = (
        "Apps", "Accept", "Enroll", "Top10perc", "Top25perc", "F.Undergrad", "P.Undergrad",
        "Outstate", "Room.Board", "Books", "Personal", "PhD", "Terminal", "S.F.Ratio",
        "perc.alumni", "Expend", "Grad.Rate",
    )  # fmt: skip
    return _frame_table(blob, "College", features, "Private")


def credit(blob: bytes) -> LabTable:
    """The modeldata credit_data: objects with a missing value and repeated rows removed."""
    features = (
        "Seniority", "Home", "Time", "Age", "Marital", "Records", "Job", "Expenses", "Income",
        "Assets", "Debt", "Amount", "Price",
    )  # fmt: skip
    return _frame_table(blob, "credit_data", features, "Status", duplicates=True)


def scat(blob: bytes) -> LabTable:
    """The caret scat: objects with a missing value removed, the constant feature flat left out."""
    features = (
        "Month", "Year", "Site", "Location", "Age", "Number", "Length", "Diameter", "Taper", "TI",
        "Mass", "d13C", "d15N", "CN", "ropey", "segmented", "scrape",
    )  # fmt: skip
    return _frame_table(blob, "scat", features, "Species", binary=("ropey", "segmented", "scrape"))


def south_african_heart(blob: bytes) -> LabTable:
    """ElemStatLearn SAheart: famhist Absent → 1, Present → 2; class chd 0 → 1, 1 → 2."""
    features = ("sbp", "tobacco", "ldl", "adiposity", "famhist", "typea", "obesity", "alcohol",
                "age")  # fmt: skip
    return _frame_table(blob, "SAheart", features, "chd", classes=(0, 1), missing=False)


def hall_of_fame(blob: bytes) -> LabTable:
    """analcatdata_halloffame: the column Player left out, objects with a missing value removed."""
    return _arff_table(blob, drop=1)


def irish(blob: bytes) -> LabTable:
    """irish: objects with a missing value removed, then repeated rows removed."""
    return _arff_table(blob, duplicates=True)


@dataclass(frozen=True)
class Recipe:
    """One dataset prepared from a downloaded source."""

    stem: str
    """The files' path in ``datasets/`` without the suffix."""
    url: str
    source_sha256: str
    build: Callable[[bytes], LabTable]
    csv_sha256: str
    dat_sha256: str


ARFF = "https://raw.githubusercontent.com/renatopp/arff-datasets/c59f172882592bb58982cc54d2d3c8a2b57e9b73"
RECIPES: tuple[Recipe, ...] = (
    Recipe(
        "Quantitative/College-Private/College-Private (777, 17, 2)",
        "https://raw.githubusercontent.com/cran/ISLR/1.4/data/College.rda",
        "180b488f3ad3d3586688c5fa5bd6b6f1e195ba834b7c26ee5bd25bfbc7242feb",
        college,
        "63078944d00c79bc1ed42207cbb1b2e2c09e7fd894fbc092d75e4833274626cd",
        "9e44ada76aa3bcbbedacabf087980092404ebe1fcd90211dd1149a8c4e39a1f3",
    ),
    Recipe(
        "Heterogeneous/Credit-Data/Credit-Data (4037, 13, 2)",
        "https://raw.githubusercontent.com/cran/modeldata/1.6.0/data/credit_data.RData",
        "cfe367c953c10bf46eb3b5c0b69c16e7e449318e5e95ed691925396d752737b8",
        credit,
        "c4e5bcc63da2a4abc6f45576466541410b567446074771310427fa339ed9ac86",
        "156bc2a5b759221e83fb460a6f3b26fdb430c284db801156acdc64ae766758a8",
    ),
    Recipe(
        "Heterogeneous/Hall-of-Fame/Hall-of-Fame (1320, 16, 3)",
        f"{ARFF}/statlib/nominal/analcatdata_halloffame.arff",
        "e8677a3a48588734deb5e7c50d1e08818f41b42008e0b2ddfdc7bb75de489165",
        hall_of_fame,
        "2381495d5bd02b520ed9d71f8bfae29373b05c0821f353ea659881d8a01d1d01",
        "63d97d5b57cc2f79513195ce34ddc4151a3aba25c340c03cd0001b4e7e4701d6",
    ),
    Recipe(
        "Heterogeneous/Irish-Education/Irish-Education (438, 5, 3)",
        f"{ARFF}/statlib/nominal/irish.arff",
        "baf49212a2d802eb9f0d56828856b6f1166f10c996338e59fa008a3b5084bfff",
        irish,
        "d5be0e1b32def3b4c34bb1eff608144d806867aeb7e2df633e8c00f354a619c8",
        "5fb6e3b6438f64666eb4320536db9fac1cb0b3a596625878f6ef34f798d63e4a",
    ),
    Recipe(
        "Heterogeneous/Scat/Scat (91, 17, 3)",
        "https://raw.githubusercontent.com/cran/caret/7.0-1/data/scat.RData",
        "7025574298140e03b1bcab374e35c4690f63b27fbe24a5d155bdcbdc89de2dcf",
        scat,
        "a5144070609ef7c34ac6a577a6168f3c7b4ebf6350ecd6cd443b0051f8d08dc4",
        "d333f3dfc7598db7ad1c8ec3067be6dd8a5490273e449e915c3d453315122515",
    ),
    Recipe(
        "Heterogeneous/South-African-Heart/South-African-Heart (462, 9, 2)",
        "https://raw.githubusercontent.com/cran/ElemStatLearn/2015.6.26.2/data/SAheart.RData",
        "5fdc08ced9980b80290ad15ef1d0694e0b7f3df702238b3cb4ae05de3af168fe",
        south_african_heart,
        "90fe840ba3b887a08ce5abf41d430722e85f763aa982eda1276626bf944d9a34",
        "bd90a748db05383716395237b914a06226bc6974a366c2890a2ad0c7697ce49a",
    ),
)
"""The six datasets prepared from their sources (the SHA-256 of the files written)."""


INCLUDED: tuple[tuple[str, str, str], ...] = (
    (
        "Heterogeneous/Arrhythmia/Arrhythmia (420, 258, 12)",
        "873e996356853b09911c92683502583503f4658290d48ee2d0847e2b70f3e8fc",
        "19b5f2859d9ae807e0e57a7a984826037af3ffaa9e15f61ef3640c605364789c",
    ),
    (
        "Heterogeneous/Automobile/Automobile (159, 24, 6)",
        "00867f10bfe9922712787be83ca30ff93cfed5f8b5a5c2cb610c0b6639192509",
        "6536519c650959c5a37c06c1476825b480db9fabf5de555575c06f19e68f88f5",
    ),
    (
        "Heterogeneous/Contraceptive-Method/Contraceptive-Method (1425, 9, 3)",
        "912a2315aec2c0300389eba1f8aa585d91cfa5472388243e8cf080f51f239271",
        "4d67f8c04b0022e73662ec8cf84de31d3aebbf1295fc7adb3ae6aae567277a14",
    ),
    (
        "Heterogeneous/German/German (1000, 20, 2)",
        "6d9cdf0af7d85eb20d49f5a362cde0067e12d01607dec4fc6143783f514d75aa",
        "9ba282857a625d9941954b944530ba8e67ac0c7945cfe97fe929039f88ec47b1",
    ),
    (
        "Heterogeneous/Heart-Disease/Heart Disease (270, 13, 2)",
        "984cd77f05791472f55e77be279914941b0cf3fd598e36afaef9ba937bcbfb42",
        "d4748063c33d7572831417f75a0907608a9abef29ff4691de70288558c41ce09",
    ),
    (
        "Heterogeneous/Heart-Disease-Hungarian/Heart-Disease-Hungarian (261, 10, 2)",
        "8b5f1787ba29928286bdbe89b91dc3492417d9d3e5459eeab75078078309088e",
        "0e598d1a24549d15092d64a1cfe4dfed280a8c345600e70915e0b292fa7c9174",
    ),
    (
        "Heterogeneous/Penguins/Penguins (333, 6, 3)",
        "de8de755bc8571faf3ae15c96f6abff22ed0b3a88328989a0e7398852e3a3c5f",
        "5092c0747616eb20c6b0a10f443ad3f06614497f8d6196b298035fb4a09bad21",
    ),
    (
        "Quantitative/Auto-MPG-Origin/Auto-MPG-Origin (392, 7, 3)",
        "fd53385efc6630a1edc749947abaeff72e1bfe2a478969b6705a2c7b02d1429b",
        "386aaaf6a03032d8ecc2df14b6844d27b0cc1ee31216e6dbf35a8847e1e62a91",
    ),
    (
        "Quantitative/Cats/Cats (144, 2, 2)",
        "48304a516c37d5ced8f4d580f0143b02eeb87235f2aacc187d3b138bdcc69b6d",
        "b204eb10d5c1837ee18badfb4a32c2f5b56f1b8263d5f0052c37a169b5fa6f40",
    ),
    (
        "Quantitative/Glass/Glass (214, 9, 6)",
        "2edfa09edc724f0c769b1f5b8a7b9e098ce1815469c6332a2ec7410a0b778316",
        "0312a0bb048d28ccf1d8c85d3103b6f3b8e91cf1ed73dd07e0ea154b0d359198",
    ),
    (
        "default",
        "b1032db2b9f06455747d940d3fdab19a0df7cdb4d6aa78fc50eabf4e07012377",
        "5448414b6df796269647f65af59a4babce9c2dd0feaef94613de6bd9b26a23ae",
    ),
)
"""The dataset files of the repository: stem, SHA-256 of the ``.csv`` and of the ``.dat``."""


def sha256(data: bytes) -> str:
    """The SHA-256 of bytes, hexadecimal."""
    return hashlib.sha256(data).hexdigest()


def download(url: str, folder: Path) -> bytes:
    """The bytes at ``url``, kept in ``folder`` and reused when present."""
    path = folder / url.rsplit("/", 1)[-1]
    if path.is_file():
        return path.read_bytes()
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=120) as response:
        data: bytes = response.read()
    path.write_bytes(data)
    return data


def prepare(recipe: Recipe, folder: Path) -> dict[str, bytes]:
    """The ``.csv`` and ``.dat`` bytes of a recipe, checked against the recorded hashes."""
    blob = download(recipe.url, folder)
    if sha256(blob) != recipe.source_sha256:
        raise ValueError(f"{recipe.url}: the source changed (SHA-256 {sha256(blob)})")
    table = recipe.build(blob)
    files = {suffix: extended_text(table, suffix).encode("utf-8") for suffix in (".csv", ".dat")}
    for suffix, expected in ((".csv", recipe.csv_sha256), (".dat", recipe.dat_sha256)):
        if sha256(files[suffix]) != expected:
            raise ValueError(f"{recipe.stem}{suffix}: the prepared file differs from the original")
    return files


def check(datasets: Path) -> list[str]:
    """Problems of the dataset files: missing or different from the published ones."""
    problems = []
    expected_files = [(r.stem, r.csv_sha256, r.dat_sha256) for r in RECIPES] + list(INCLUDED)
    for stem, csv_sha256, dat_sha256 in expected_files:
        for suffix, expected in ((".csv", csv_sha256), (".dat", dat_sha256)):
            path = datasets / f"{stem}{suffix}"
            if not path.is_file():
                problems.append(f"missing: {path.relative_to(datasets).as_posix()}")
            elif sha256(path.read_bytes()) != expected:
                problems.append(f"changed: {path.relative_to(datasets).as_posix()}")
    return problems


def main(argv: Sequence[str] | None = None) -> int:
    """Download, prepare, check and write the datasets (or only check them)."""
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if reconfigure is not None:
        reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--datasets", type=Path, default=ROOT / "datasets")
    parser.add_argument("--downloads", type=Path, default=None, help="keep the sources here")
    parser.add_argument(
        "--package", type=Path, default=PACKAGE_COPIES, help="where the package keeps its copies"
    )
    parser.add_argument("--check", action="store_true", help="only check the files present")
    args = parser.parse_args(argv)
    if args.check:
        problems = check(args.datasets)
        for line in problems:
            print(line)
        print("all dataset files are as published" if not problems else f"{len(problems)} problems")
        return 1 if problems else 0
    with tempfile.TemporaryDirectory() as temporary:
        folder = args.downloads or Path(temporary)
        folder.mkdir(parents=True, exist_ok=True)
        for recipe in RECIPES:
            files = prepare(recipe, folder)
            for suffix, data in files.items():
                path = args.datasets / f"{recipe.stem}{suffix}"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
            args.package.mkdir(parents=True, exist_ok=True)
            (args.package / f"{Path(recipe.stem).name}.csv").write_bytes(files[".csv"])
            print(f"· {recipe.stem}: prepared and checked")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
