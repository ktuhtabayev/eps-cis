"""Data layer: the regression schema, loaders and writers, the dataset folder, built-in datasets."""

from eps_cis.data.builtin import DEFAULT_BUILTIN, BuiltinDataset, builtin_datasets, load_builtin
from eps_cis.data.catalog import (
    DatasetCatalog,
    dataset_id,
    discover,
    project_catalog,
    resolve_dataset,
)
from eps_cis.data.loaders import LOADERS, LoadOptions, detect_format, load_dataset, read_lab
from eps_cis.data.schema import (
    Dataset,
    DatasetType,
    FeatureType,
    LabOrigin,
    LabTable,
    as_regression,
)
from eps_cis.data.targets import TARGETS, TargetSpec, target_for
from eps_cis.data.writers import extended_text, shape_name, write_extended

__all__ = [
    "DEFAULT_BUILTIN",
    "LOADERS",
    "TARGETS",
    "BuiltinDataset",
    "Dataset",
    "DatasetCatalog",
    "DatasetType",
    "FeatureType",
    "LabOrigin",
    "LabTable",
    "LoadOptions",
    "TargetSpec",
    "as_regression",
    "builtin_datasets",
    "dataset_id",
    "detect_format",
    "discover",
    "extended_text",
    "load_builtin",
    "load_dataset",
    "project_catalog",
    "read_lab",
    "resolve_dataset",
    "shape_name",
    "target_for",
    "write_extended",
]
