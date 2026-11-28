"""Built-in datasets: copies of the dataset folder inside the package (ADR-009).

The package carries the ``.csv`` file of every dataset of the folder, byte for byte, and
``Penguins (6, 6, 3).csv`` — the default dataset, equal to ``datasets/default.csv``. They make an
installed package, the desktop application and the Windows executable work without the project's
folder; a test keeps them equal to the folder.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from importlib.resources import as_file, files

from eps_cis.data.loaders import LoadOptions, lab_dataset, read_lab
from eps_cis.data.schema import Dataset
from eps_cis.data.targets import DEFAULT_NAME, DEFAULT_SOURCE_ROWS, target_for
from eps_cis.errors import DatasetError

PACKAGE_FOLDER = "datasets"
"""The folder of the copies inside :mod:`eps_cis.data`."""
BUILTIN_PREFIX = "builtin:"
"""Names a built-in dataset explicitly: ``builtin:penguins-333``."""
DEFAULT_BUILTIN = "penguins-6"
"""The id of the default dataset among the built-in ones."""


@dataclass(frozen=True)
class BuiltinDataset:
    """A dataset carried inside the package."""

    id: str
    """``penguins-333``."""
    file: str
    """``Penguins (333, 6, 3).csv``."""

    @property
    def name(self) -> str:
        """The file stem: ``Penguins (333, 6, 3)``."""
        return self.file.removesuffix(".csv")

    def load(self, options: LoadOptions | None = None) -> Dataset:
        """The regression dataset with its declared target (or the one ``options`` give)."""
        opts = options or LoadOptions()
        resource = files("eps_cis.data") / PACKAGE_FOLDER / self.file
        with as_file(resource) as path:
            lab = read_lab(path)
        default = self.id == DEFAULT_BUILTIN
        return lab_dataset(
            lab,
            self.name,
            LoadOptions(
                target=opts.target,
                class_as_feature=opts.class_as_feature,
                feature_types=opts.feature_types,
                name=opts.name or self.name,
            ),
            source=f"{BUILTIN_PREFIX}{self.id}",
            spec=target_for(self.name),
            source_rows=DEFAULT_SOURCE_ROWS if default else (),
        )


@cache
def builtin_datasets() -> tuple[BuiltinDataset, ...]:
    """Every built-in dataset: the default first, then by name."""
    from eps_cis.data.catalog import dataset_id

    folder = files("eps_cis.data") / PACKAGE_FOLDER
    names = sorted(item.name for item in folder.iterdir() if item.name.endswith(".csv"))
    found = [BuiltinDataset(dataset_id(name.removesuffix(".csv")), name) for name in names]
    found.sort(key=lambda d: (d.id != DEFAULT_BUILTIN, d.name))
    return tuple(found)


def find_builtin(key: str) -> BuiltinDataset | None:
    """The built-in dataset with id or name ``key`` (``default`` is the default dataset)."""
    from eps_cis.data.catalog import DEFAULT_ID, dataset_id

    wanted = key.strip().lower()
    if wanted in (DEFAULT_ID, DEFAULT_NAME.lower()):
        wanted = DEFAULT_BUILTIN
    return next(
        (
            d
            for d in builtin_datasets()
            if wanted in (d.id, d.name.lower()) or d.id == dataset_id(key)
        ),
        None,
    )


def load_builtin(name: str, options: LoadOptions | None = None) -> Dataset:
    """A built-in dataset by id or name (``penguins-6``, ``Penguins (333, 6, 3)``).

    Raises:
        DatasetError: No built-in dataset has that name.
    """
    found = find_builtin(name)
    if found is None:
        known = ", ".join(d.id for d in builtin_datasets())
        raise DatasetError(f"unknown built-in dataset {name!r} (built in: {known})")
    return found.load(options)
