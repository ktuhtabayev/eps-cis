r"""Dataset schema for regression: objects E₀ = {S₁ … Sₘ}, features (sets I and J), a target y.

Two levels (ADR-008, ADR-009):

:class:`LabTable`
    the author's lab layout as stored in a ``.csv``/``.dat`` file: m objects × n features, the
    class column and the n type flags (1 = quantitative, 0 = nominal). The writers reproduce it
    byte for byte.
:class:`Dataset`
    the regression sample ε-CIS works on: the features X after the set-up (the target taken out,
    the class appended as a nominal feature unless dropped), the quantitative target y — never a
    feature, never rescaled — and, when the data came from a lab table, that table for the same
    objects, so that R and D can be written back in the author's layout.

Both are immutable and perform no I/O; :mod:`.loaders` builds them from files.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from types import MappingProxyType

import numpy as np
import numpy.typing as npt

from eps_cis.core.arrays import BoolArray, FloatArray, IntArray, readonly
from eps_cis.errors import DatasetError
from eps_cis.notation import feature_name, object_name


class FeatureType(StrEnum):
    """Type of a feature."""

    QUANTITATIVE = "quantitative"
    """Set I: real values, rescaled in Step 0."""
    NOMINAL = "nominal"
    """Set J: category codes, compared by equality."""

    @property
    def flag(self) -> int:
        """The type flag of the lab layout and of the example: 1 = quantitative, 0 = nominal."""
        return 1 if self is FeatureType.QUANTITATIVE else 0

    @classmethod
    def from_flag(cls, flag: int) -> FeatureType:
        """The type of a flag (1 → I, 0 → J).

        Raises:
            DatasetError: The flag is neither 0 nor 1.
        """
        if flag == 1:
            return cls.QUANTITATIVE
        if flag == 0:
            return cls.NOMINAL
        raise DatasetError(
            f"feature-type flags must be 1 (quantitative) or 0 (nominal), got {flag}"
        )


class DatasetType(StrEnum):
    """Type of a dataset, from the types of its features (ADR-008).

    For a regression dataset it is decided after the target is taken out and the class added;
    ``distance.metric: auto`` takes the metric from it (ADR-013).
    """

    QUANTITATIVE = "quantitative"
    """Every feature is quantitative (set J is empty)."""
    NOMINAL = "nominal"
    """Every feature is nominal (set I is empty)."""
    HETEROGENEOUS = "heterogeneous"
    """Quantitative and nominal features."""

    @property
    def folder(self) -> str:
        """``Quantitative`` — the name of the dataset folder of this type."""
        return self.value.capitalize()

    @classmethod
    def of(cls, types: Sequence[FeatureType]) -> DatasetType:
        """The type of a dataset whose features have ``types``."""
        kinds = set(types)
        if kinds == {FeatureType.QUANTITATIVE}:
            return cls.QUANTITATIVE
        if kinds == {FeatureType.NOMINAL}:
            return cls.NOMINAL
        return cls.HETEROGENEOUS

    @classmethod
    def from_folder(cls, name: str) -> DatasetType | None:
        """The type a dataset folder stands for (``Heterogeneous`` → heterogeneous), else None."""
        return next((kind for kind in cls if kind.value == name.lower()), None)


def _finite(values: FloatArray, name: str) -> None:
    if not np.all(np.isfinite(values)):
        rows, cols = np.nonzero(~np.isfinite(np.atleast_2d(values.T).T))
        where = ", ".join(f"({r + 1}, {c + 1})" for r, c in zip(rows[:10], cols[:10], strict=True))
        raise DatasetError(f"{name}: missing or non-finite values at (object, column) {where}")


@dataclass(frozen=True, eq=False)
class LabTable:
    """The author's lab layout: m objects × n features, the class column, n type flags.

    Args:
        values: Feature values, shape (m, n); nominal columns hold their 1-based codes.
        labels: The class code of every object, shape (m,).
        flags: The type flag of every feature: 1 = quantitative, 0 = nominal.
        c: The number of classes the header declares; the number of distinct labels by default.
    """

    values: FloatArray
    labels: IntArray
    flags: tuple[int, ...]
    c: int = 0

    def __post_init__(self) -> None:
        """Validate the shapes; store read-only copies."""
        values = np.array(self.values, dtype=np.float64)
        if values.ndim != 2 or values.shape[0] == 0 or values.shape[1] == 0:
            raise DatasetError("a lab table needs at least one object and one feature (2-D)")
        _finite(values, "lab table")
        labels = np.array(self.labels, dtype=np.int64)
        if labels.shape != (values.shape[0],):
            raise DatasetError(f"{labels.size} class labels for {values.shape[0]} objects")
        flags = tuple(int(flag) for flag in self.flags)
        if len(flags) != values.shape[1]:
            raise DatasetError(f"{len(flags)} type flags for {values.shape[1]} features")
        for flag in flags:
            FeatureType.from_flag(flag)
        object.__setattr__(self, "values", readonly(values))
        object.__setattr__(self, "labels", readonly(labels))
        object.__setattr__(self, "flags", flags)
        object.__setattr__(self, "c", int(self.c) or len(np.unique(labels)))

    @property
    def m(self) -> int:
        """Number of objects."""
        return int(self.values.shape[0])

    @property
    def n(self) -> int:
        """Number of features (the class column is not counted)."""
        return int(self.values.shape[1])

    @property
    def shape(self) -> tuple[int, int, int]:
        """(m, n, c) — the first row of the file and the author's file name."""
        return self.m, self.n, self.c

    def subset(self, indices: Sequence[int] | IntArray) -> LabTable:
        """The objects at ``indices``; c becomes the number of their distinct classes."""
        index = np.asarray(indices, dtype=np.int64)
        labels = self.labels[index]
        return LabTable(self.values[index], labels, self.flags, len(np.unique(labels)))


@dataclass(frozen=True)
class LabOrigin:
    """How a :class:`Dataset` was set up from a lab table (ADR-008)."""

    lab: LabTable
    """The lab table of the same objects, in the same order."""
    target: int
    """0-based column of the target in the lab table."""
    class_as_feature: bool
    """Whether the class column became the last nominal feature."""

    def subset(self, indices: Sequence[int] | IntArray) -> LabOrigin:
        """The origin of the objects at ``indices``."""
        return LabOrigin(self.lab.subset(indices), self.target, self.class_as_feature)


@dataclass(frozen=True, eq=False)
class Dataset:
    """A regression sample: features X (sets I and J) and a quantitative target y.

    Args:
        X: Feature values, shape (m, n); nominal columns hold category codes.
        y: The target of every object, shape (m,) — never a feature, never rescaled.
        feature_types: Type (I or J) of every feature.
        feature_names: Feature names; ``x₁ … xₙ`` by default.
        feature_labels: What every feature is (``island``); empty strings by default.
        object_ids: Object names; ``S₁ … Sₘ`` by default.
        name: Short name of the dataset.
        target_name: The target's name (``body_mass_g``).
        target_label: What the target is (``body mass``).
        target_unit: The target's unit (``g``), empty if none.
        categories: For nominal features: code c → ``categories[name][c - 1]``.
        source_rows: The 1-based object numbers in the source file; 1 … m by default.
        source: Where the data came from, relative to the project when possible (display only).
        origin: The lab table the dataset was set up from, if any.
    """

    X: FloatArray
    y: FloatArray
    feature_types: tuple[FeatureType, ...]
    feature_names: tuple[str, ...] = ()
    feature_labels: tuple[str, ...] = ()
    object_ids: tuple[str, ...] = ()
    name: str = "dataset"
    target_name: str = "y"
    target_label: str = ""
    target_unit: str = ""
    categories: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    source_rows: tuple[int, ...] = ()
    source: str | None = None
    origin: LabOrigin | None = None

    def __post_init__(self) -> None:
        """Validate shapes, names and values; store read-only copies."""
        X = np.array(self.X, dtype=np.float64)
        if X.ndim != 2:
            raise DatasetError(f"{self.name}: X must be 2-D (objects × features), got {X.ndim}-D")
        m, n = X.shape
        if m == 0 or n == 0:
            raise DatasetError(
                f"{self.name}: the dataset needs at least one object and one feature"
            )
        _finite(X, self.name)
        y = np.array(self.y, dtype=np.float64)
        if y.shape != (m,):
            raise DatasetError(f"{self.name}: {y.size} target values for {m} objects")
        _finite(y, f"{self.name} (target)")
        types = tuple(FeatureType(t) for t in self.feature_types)
        if len(types) != n:
            raise DatasetError(f"{self.name}: {len(types)} feature types for {n} features")
        names = self.feature_names or tuple(feature_name(j) for j in range(n))
        labels = self.feature_labels or ("",) * n
        ids = self.object_ids or tuple(object_name(i) for i in range(m))
        rows = self.source_rows or tuple(range(1, m + 1))
        _check_unique(names, n, "feature names", self.name)
        _check_unique(ids, m, "object ids", self.name)
        if len(labels) != n:
            raise DatasetError(f"{self.name}: {len(labels)} feature labels for {n} features")
        if len(rows) != m:
            raise DatasetError(f"{self.name}: {len(rows)} source rows for {m} objects")
        unknown = sorted(set(self.categories) - set(names))
        if unknown:
            raise DatasetError(f"{self.name}: categories given for unknown features {unknown}")
        if self.origin is not None and self.origin.lab.m != m:
            raise DatasetError(f"{self.name}: the lab table has {self.origin.lab.m} objects")
        object.__setattr__(self, "X", readonly(X))
        object.__setattr__(self, "y", readonly(y))
        object.__setattr__(self, "feature_types", types)
        object.__setattr__(self, "feature_names", tuple(names))
        object.__setattr__(self, "feature_labels", tuple(labels))
        object.__setattr__(self, "object_ids", tuple(ids))
        object.__setattr__(self, "source_rows", tuple(int(r) for r in rows))
        object.__setattr__(self, "categories", MappingProxyType(dict(self.categories)))

    # ------------------------------------------------------------------ sizes and types

    @property
    def m(self) -> int:
        """Number of objects."""
        return int(self.X.shape[0])

    @property
    def n(self) -> int:
        """Number of features (after the regression set-up)."""
        return int(self.X.shape[1])

    @property
    def quantitative(self) -> BoolArray:
        """Mask of the quantitative features (set I)."""
        return np.array([t is FeatureType.QUANTITATIVE for t in self.feature_types], dtype=bool)

    @property
    def nominal(self) -> BoolArray:
        """Mask of the nominal features (set J)."""
        return ~self.quantitative

    @property
    def type_flags(self) -> tuple[int, ...]:
        """The type row: 1 = quantitative, 0 = nominal."""
        return tuple(t.flag for t in self.feature_types)

    @property
    def dataset_type(self) -> DatasetType:
        """Quantitative, nominal or heterogeneous — from the features after the set-up."""
        return DatasetType.of(self.feature_types)

    @property
    def target_title(self) -> str:
        """``y body mass (g)`` — the target as the six-object example heads its column."""
        label = self.target_label or self.target_name
        return f"y {label} ({self.target_unit})" if self.target_unit else f"y {label}"

    def feature_title(self, j: int) -> str:
        """``x₁ island`` — feature ``j`` (0-based) with its label, as the example heads it."""
        label = self.feature_labels[j]
        return f"{self.feature_names[j]} {label}" if label else self.feature_names[j]

    def category(self, j: int, code: float) -> str:
        """The meaning of ``code`` of the nominal feature ``j`` (``Dream``), or ``?``."""
        names = self.categories.get(self.feature_names[j], ())
        index = int(code) - 1
        return names[index] if float(code).is_integer() and 0 <= index < len(names) else "?"

    # ------------------------------------------------------------------ derived datasets

    def subset(self, indices: Sequence[int] | IntArray, *, name: str | None = None) -> Dataset:
        """The objects at ``indices``, in that order (a training fold, R or D)."""
        index = np.asarray(indices, dtype=np.int64)
        return Dataset(
            X=self.X[index],
            y=self.y[index],
            feature_types=self.feature_types,
            feature_names=self.feature_names,
            feature_labels=self.feature_labels,
            object_ids=tuple(self.object_ids[i] for i in index),
            name=name or self.name,
            target_name=self.target_name,
            target_label=self.target_label,
            target_unit=self.target_unit,
            categories=self.categories,
            source_rows=tuple(self.source_rows[i] for i in index),
            source=self.source,
            origin=None if self.origin is None else self.origin.subset(index),
        )

    def with_feature_types(self, types: Mapping[str, FeatureType | str]) -> Dataset:
        """A copy with the types of the named features replaced.

        Raises:
            DatasetError: A name is not a feature of this dataset.
        """
        unknown = sorted(set(types) - set(self.feature_names))
        if unknown:
            raise DatasetError(f"{self.name}: feature types given for unknown features {unknown}")
        new_types = tuple(
            FeatureType(types.get(name, current))
            for name, current in zip(self.feature_names, self.feature_types, strict=True)
        )
        return Dataset(
            X=self.X,
            y=self.y,
            feature_types=new_types,
            feature_names=self.feature_names,
            feature_labels=self.feature_labels,
            object_ids=self.object_ids,
            name=self.name,
            target_name=self.target_name,
            target_label=self.target_label,
            target_unit=self.target_unit,
            categories=self.categories,
            source_rows=self.source_rows,
            source=self.source,
            origin=self.origin,
        )

    def to_lab(self) -> LabTable:
        """The dataset in the author's lab layout.

        A dataset set up from a lab table returns that table (the target in its column, the
        class last). Otherwise the features are written first and the target last, as a
        quantitative feature, with one class for every object.
        """
        if self.origin is not None:
            return self.origin.lab
        values = np.column_stack([self.X, self.y])
        flags = (*self.type_flags, 1)
        return LabTable(values, np.ones(self.m, dtype=np.int64), flags, 1)

    # ------------------------------------------------------------------ identity

    def content_hash(self) -> str:
        """SHA-256 of the content: values, target, feature names and types, object ids.

        The name, labels and the source are not part of it, so the same data read from a lab file,
        a table or the six-object example have the same hash.
        """
        header = {
            "features": list(self.feature_names),
            "types": [t.value for t in self.feature_types],
            "objects": list(self.object_ids),
            "target": self.target_name,
        }
        digest = hashlib.sha256()
        digest.update(json.dumps(header, sort_keys=True, ensure_ascii=False).encode("utf-8"))
        digest.update(np.ascontiguousarray(self.X, dtype="<f8").tobytes())
        digest.update(np.ascontiguousarray(self.y, dtype="<f8").tobytes())
        return digest.hexdigest()

    def __repr__(self) -> str:
        """``Dataset('penguins-6', m=6, n=6, target='body_mass_g', heterogeneous)``."""
        return (
            f"Dataset({self.name!r}, m={self.m}, n={self.n}, target={self.target_name!r}, "
            f"{self.dataset_type.value})"
        )


def as_regression(
    lab: LabTable,
    target: int,
    *,
    class_as_feature: bool = True,
    name: str = "dataset",
    target_name: str = "",
    target_label: str = "",
    target_unit: str = "",
    file_labels: Sequence[str] = (),
    class_label: str = "class",
    categories: Mapping[int, Sequence[str]] | None = None,
    source_rows: Sequence[int] = (),
    source: str | None = None,
) -> Dataset:
    """The regression set-up of a lab table (ADR-008).

    The target — a quantitative feature, numbered 1-based as in the file's ReadMe — is taken out
    of X; the remaining features keep the file's order and are renumbered x₁ …; the class column
    becomes the last nominal feature unless ``class_as_feature`` is false.

    Args:
        lab: The lab table.
        target: The target's 1-based feature number in the file.
        class_as_feature: Keep the class as a nominal feature (the default) or drop it.
        name: Name of the dataset.
        target_name: The target's name; ``x<target>`` by default.
        target_label: What the target is.
        target_unit: The target's unit.
        file_labels: Labels of the file's n features (``island``, …), optional.
        class_label: Label of the class column as a feature.
        categories: 1-based file column (n + 1 for the class) → names of its codes, optional.
        source_rows: The objects' 1-based numbers in the source file.
        source: Where the data came from (display only).

    Raises:
        DatasetError: The target is out of range or nominal, or no feature is left.
    """
    if not 1 <= target <= lab.n:
        raise DatasetError(f"{name}: target feature {target} is out of range 1 … {lab.n}")
    column = target - 1
    if lab.flags[column] != 1:
        raise DatasetError(
            f"{name}: target feature {target} is nominal (type flag 0); "
            "a regression target must be quantitative"
        )
    keep = [j for j in range(lab.n) if j != column]
    columns = [lab.values[:, j] for j in keep]
    types = [FeatureType.from_flag(lab.flags[j]) for j in keep]
    labels = [file_labels[j] if file_labels else "" for j in keep]
    file_columns = [j + 1 for j in keep]
    if class_as_feature:
        columns.append(lab.labels.astype(np.float64))
        types.append(FeatureType.NOMINAL)
        labels.append(class_label if file_labels else "")
        file_columns.append(lab.n + 1)
    if not columns:
        raise DatasetError(f"{name}: no feature is left once the target is taken out")
    X = np.column_stack(columns)
    names = tuple(feature_name(j) for j in range(len(columns)))
    named_categories = {
        names[position]: tuple(categories[column_number])
        for position, column_number in enumerate(file_columns)
        if categories and column_number in categories
    }
    return Dataset(
        X=X,
        y=lab.values[:, column],
        feature_types=tuple(types),
        feature_names=names,
        feature_labels=tuple(labels),
        name=name,
        target_name=target_name or f"x{target}",
        target_label=target_label,
        target_unit=target_unit,
        categories=named_categories,
        source_rows=tuple(source_rows),
        source=source,
        origin=LabOrigin(lab, column, class_as_feature),
    )


def shape_text(shape: tuple[int, int, int]) -> str:
    """``(6, 6, 3)`` — the author's way of writing (m, n, c)."""
    return f"({shape[0]}, {shape[1]}, {shape[2]})"


def _check_unique(values: Sequence[str], expected: int, what: str, dataset: str) -> None:
    if len(values) != expected:
        raise DatasetError(f"{dataset}: {len(values)} {what} for {expected} entries")
    repeated = sorted(value for value, count in Counter(values).items() if count > 1)
    if repeated:
        raise DatasetError(f"{dataset}: {what} must be unique (repeated: {', '.join(repeated)})")


def labels_of(values: npt.ArrayLike) -> IntArray:
    """Class codes as int64.

    Raises:
        DatasetError: A code is not an integer.
    """
    array = np.asarray(values, dtype=np.float64)
    if not np.all(np.isfinite(array)) or not np.all(array == np.round(array)):
        raise DatasetError("class labels of the lab layout must be integer codes")
    return array.astype(np.int64)
