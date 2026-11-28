"""The project's dataset folder: discovery, checks and name resolution (ADR-009).

Layout::

    datasets/
      default.dat, default.csv     the default dataset: Penguins (6, 6, 3), the workbook's six
                                   objects (objects 134, 135, 223, 242, 260, 322 of the 333)
      Quantitative/<Family>/<Name (m, n, c)>.dat|.csv
                                   files whose features are all quantitative,
      Heterogeneous/<Family>/…     quantitative and nominal,
      Nominal/<Family>/…           all nominal
      Datasets-Tree.txt            the author's description of the folder

Every file is in the author's lab layout (:func:`~eps_cis.data.loaders.read_lab`); the ``.dat``
and ``.csv`` of one stem are the same data, kept byte for byte. A family's regression target is
declared in :mod:`.targets`. :meth:`DatasetCatalog.check` verifies that both files hold the same
data, that the header's (m, n, c) matches the file name, that the type flags match the type
folder, that the target is declared and quantitative, and that both files follow the author's
conventions byte for byte.

Datasets are named by id (``penguins-333``), by file name (``Penguins (333, 6, 3)``), by
``default`` or by a path; ``EPS_CIS_DATASETS`` points to another folder. Without a ``datasets``
folder the package's built-in copies are used, so an installed GUI or the executable still has
its datasets.
"""

from __future__ import annotations

import hashlib
import os
import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from eps_cis.data.loaders import LoadOptions, lab_dataset, load_dataset, read_lab
from eps_cis.data.schema import Dataset, DatasetType, FeatureType, LabTable
from eps_cis.data.targets import DEFAULT_NAME, DEFAULT_SOURCE_ROWS, TargetSpec, target_for
from eps_cis.data.writers import convention_problem
from eps_cis.errors import DatasetError

DATASETS_DIR = "datasets"
"""The folder of the datasets, at the project root."""
DEFAULT_ID = "default"
"""The id of the default dataset."""
EXTENSIONS = (".dat", ".csv")
"""The files of a dataset, the preferred first."""
ENVIRONMENT_VARIABLE = "EPS_CIS_DATASETS"
"""Points to a dataset folder other than the project's."""

_SHAPE = re.compile(r"^(?P<name>.*?)\s*\((?P<m>\d+),\s*(?P<n>\d+),\s*(?P<c>\d+)\)$")


def slug(text: str) -> str:
    """``Heart Disease`` → ``heart-disease``."""
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def dataset_id(stem: str) -> str:
    """``Penguins (333, 6, 3)`` → ``penguins-333``; ``default`` stays ``default``."""
    match = _SHAPE.match(stem)
    return f"{slug(match['name'])}-{match['m']}" if match else slug(stem)


def file_sha256(path: Path) -> str:
    """SHA-256 of a file's bytes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


@dataclass(frozen=True)
class CatalogEntry:
    """One dataset of the folder: its files in both formats."""

    id: str
    """``penguins-333``."""
    name: str
    """The file stem: ``Penguins (333, 6, 3)``."""
    family: str
    """The family folder: ``Penguins``."""
    kind: DatasetType | None
    """The type folder (``None`` for the default dataset)."""
    files: tuple[Path, ...]
    """The dataset's files, ``.dat`` first."""

    @property
    def path(self) -> Path:
        """The file that is read (``.dat`` preferred)."""
        return self.files[0]

    @property
    def formats(self) -> tuple[str, ...]:
        """``('.dat', '.csv')``."""
        return tuple(path.suffix for path in self.files)

    @property
    def target(self) -> TargetSpec | None:
        """The declared target."""
        return target_for(self.name)

    @property
    def label(self) -> str:
        """``Penguins (333, 6, 3) · Heterogeneous`` — for lists."""
        return f"{self.name} · {self.kind.folder}" if self.kind else self.name

    def lab(self) -> LabTable:
        """The lab table of the preferred file."""
        return read_lab(self.path)

    def load(self, options: LoadOptions | None = None) -> Dataset:
        """The regression dataset (the declared target unless ``options`` give one)."""
        opts = options or LoadOptions()
        name = opts.name or (DEFAULT_NAME if self.id == DEFAULT_ID else self.name)
        rows = DEFAULT_SOURCE_ROWS if self.id == DEFAULT_ID else ()
        return lab_dataset(
            self.lab(),
            self.name,
            LoadOptions(
                target=opts.target,
                class_as_feature=opts.class_as_feature,
                feature_types=opts.feature_types,
                name=name,
            ),
            source=f"{DATASETS_DIR}/{self.relative}",
            source_rows=rows,
        )

    @property
    def relative(self) -> str:
        """The preferred file relative to the dataset folder."""
        parts = [self.kind.folder, self.family] if self.kind else []
        return "/".join([*parts, self.path.name])


@dataclass(frozen=True)
class EntryCheck:
    """The result of checking one dataset of the folder."""

    entry: CatalogEntry
    problems: tuple[str, ...] = field(default_factory=tuple)

    @property
    def passed(self) -> bool:
        """No problem found."""
        return not self.problems


def type_of_flags(flags: tuple[int, ...]) -> DatasetType:
    """The type of a lab file from its flags (all 1, all 0 or both)."""
    return DatasetType.of([FeatureType.from_flag(flag) for flag in flags])


def check_entry(entry: CatalogEntry) -> EntryCheck:
    """Check one dataset: same data in both files, its name, type folder, target, conventions."""
    problems: list[str] = []
    labs: dict[str, LabTable] = {}
    for path in entry.files:
        try:
            labs[path.suffix] = read_lab(path)
        except DatasetError as error:
            problems.append(str(error))
    if problems:
        return EntryCheck(entry, tuple(problems))
    tables = list(labs.values())
    first = tables[0]
    for other in tables[1:]:
        same = (
            other.shape == first.shape
            and other.flags == first.flags
            and np.array_equal(other.values, first.values)
            and np.array_equal(other.labels, first.labels)
        )
        if not same:
            problems.append(f"{entry.name}: the .dat and .csv files hold different data")
    match = _SHAPE.match(entry.name)
    if match and tuple(int(match[k]) for k in "mnc") != first.shape:
        problems.append(f"{entry.name}: the file's first row says {first.shape}")
    if entry.kind is not None and type_of_flags(first.flags) is not entry.kind:
        problems.append(
            f"{entry.name}: its type flags make it {type_of_flags(first.flags).value}, "
            f"but it is in {entry.kind.folder}/"
        )
    spec = entry.target
    if spec is None:
        problems.append(f"{entry.name}: no regression target is declared (eps_cis.data.targets)")
    elif not 1 <= spec.feature <= first.n or first.flags[spec.feature - 1] != 1:
        problems.append(f"{entry.name}: the declared target {spec.feature} is not quantitative")
    for path in entry.files:
        problem = convention_problem(path, labs[path.suffix])
        if problem:
            problems.append(problem)
    return EntryCheck(entry, tuple(problems))


@dataclass(frozen=True)
class DatasetCatalog:
    """The datasets of one folder."""

    root: Path
    entries: tuple[CatalogEntry, ...]

    @property
    def default(self) -> CatalogEntry | None:
        """The default dataset, if the folder has one."""
        return next((e for e in self.entries if e.id == DEFAULT_ID), None)

    def __iter__(self) -> Iterator[CatalogEntry]:
        """The entries: the default first, then by type folder and name."""
        return iter(self.entries)

    def __len__(self) -> int:
        """Number of datasets."""
        return len(self.entries)

    def folder_entries(self) -> tuple[CatalogEntry, ...]:
        """The datasets of the type folders (the default dataset left out)."""
        return tuple(e for e in self.entries if e.id != DEFAULT_ID)

    def groups(self) -> tuple[tuple[str, tuple[CatalogEntry, ...]], ...]:
        """The entries grouped by type folder, in the order Quantitative, Nominal, Heterogeneous."""
        groups = []
        for kind in DatasetType:
            members = tuple(e for e in self.entries if e.kind is kind)
            if members:
                groups.append((kind.folder, members))
        return tuple(groups)

    def find(self, key: str) -> CatalogEntry | None:
        """The entry with id or file name ``key`` (case-insensitive)."""
        wanted = key.strip().lower()
        return next(
            (
                e
                for e in self.entries
                if wanted in (e.id, e.name.lower()) or e.id == dataset_id(key)
            ),
            None,
        )

    def check(self) -> list[EntryCheck]:
        """Check every dataset (:func:`check_entry`)."""
        return [check_entry(entry) for entry in self.entries]


def find_datasets_root(start: Path | None = None) -> Path | None:
    """The dataset folder: ``EPS_CIS_DATASETS``, else ``datasets/`` in ``start`` or a parent."""
    override = os.environ.get(ENVIRONMENT_VARIABLE)
    if override:
        path = Path(override)
        return path if path.is_dir() else None
    here = (start or Path.cwd()).resolve()
    for folder in (here, *here.parents):
        candidate = folder / DATASETS_DIR
        if (candidate / "default.dat").is_file() or (candidate / "default.csv").is_file():
            return candidate
    return None


def _stems(folder: Path) -> dict[str, list[Path]]:
    stems: dict[str, list[Path]] = {}
    for path in sorted(folder.iterdir()):
        if path.is_file() and path.suffix.lower() in EXTENSIONS:
            stems.setdefault(path.stem, []).append(path)
    return stems


def _ordered(paths: list[Path]) -> tuple[Path, ...]:
    return tuple(sorted(paths, key=lambda p: EXTENSIONS.index(p.suffix.lower())))


def discover(root: Path) -> DatasetCatalog:
    """Every dataset of the folder ``root``: the default and the type folders' families."""
    entries: list[CatalogEntry] = []
    top = _stems(root)
    if DEFAULT_ID in top:
        entries.append(CatalogEntry(DEFAULT_ID, DEFAULT_ID, "", None, _ordered(top[DEFAULT_ID])))
    for kind in DatasetType:
        folder = root / kind.folder
        if not folder.is_dir():
            continue
        for family in sorted(p for p in folder.iterdir() if p.is_dir()):
            for stem, paths in _stems(family).items():
                entries.append(
                    CatalogEntry(dataset_id(stem), stem, family.name, kind, _ordered(paths))
                )
    return DatasetCatalog(root, tuple(entries))


def project_catalog(start: Path | None = None) -> DatasetCatalog | None:
    """The catalogue of the project's dataset folder, if there is one."""
    root = find_datasets_root(start)
    return discover(root) if root is not None else None


def resolve_dataset(
    source: str | Path | None = None,
    start: Path | None = None,
    options: LoadOptions | None = None,
) -> Dataset:
    """A dataset by name or path.

    ``None`` and ``default`` give the default dataset; an id (``penguins-333``) or a file name
    (``Penguins (333, 6, 3)``) a dataset of the folder — or its built-in copy when there is no
    folder; ``builtin:<id>`` a built-in dataset; anything else is a file path.

    Raises:
        DatasetError: Nothing matches.
    """
    from eps_cis.data.builtin import BUILTIN_PREFIX, find_builtin, load_builtin

    opts = options or LoadOptions()
    key = DEFAULT_ID if source is None else str(source)
    if key.startswith(BUILTIN_PREFIX):
        return load_builtin(key.removeprefix(BUILTIN_PREFIX), opts)
    path = Path(key)
    if path.suffix.lower() in (*EXTENSIONS, ".xlsx", ".xlsm", ".parquet") and path.is_file():
        return load_dataset(path, opts)
    catalog = project_catalog(start)
    entry = catalog.find(key) if catalog is not None else None
    if entry is not None:
        return entry.load(opts)
    builtin = find_builtin(key)
    if builtin is not None:
        return load_builtin(builtin.id, opts)
    if path.suffix:
        raise DatasetError(f"dataset file not found: {path.name}")
    raise DatasetError(
        f"unknown dataset {key!r}: give an id (eps-cis data list), a file name or a path"
    )
