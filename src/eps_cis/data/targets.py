"""The declared regression targets of the dataset folder (ADR-009).

A lab file has a class but no target; the regression set-up needs one (ADR-008). Every family of
``datasets/`` declares here which quantitative feature of its file is the target — numbered
1-based, as in the family's ``ReadMe.txt`` — with its name, what it is and its unit. Every target
was checked in its file (type flag 1, many distinct values) and against leakage: no other feature
is computed from it or it from them, and the class was not derived from it.

Penguins also carries the labels of its features and the meaning of its nominal codes, which the
*Dataset* sheet of the six-object example shows.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType


@dataclass(frozen=True)
class TargetSpec:
    """The target of a dataset family and how to show the family's features."""

    feature: int
    """The target's 1-based feature number in the file."""
    name: str
    """The target's name in the family's ReadMe."""
    label: str
    """What the target is, in words."""
    unit: str = ""
    """The target's unit, empty when it has none."""
    file_labels: tuple[str, ...] = ()
    """Labels of the file's n features, optional."""
    class_label: str = "class"
    """Label of the class column as a feature."""
    categories: Mapping[int, tuple[str, ...]] = field(default_factory=dict)
    """1-based file column (n + 1 for the class) → names of its codes 1, 2, …"""


PENGUINS = TargetSpec(
    feature=5,
    name="body_mass_g",
    label="body mass",
    unit="g",
    file_labels=("island", "bill length", "bill depth", "flipper length", "body mass", "sex"),
    class_label="species",
    categories=MappingProxyType(
        {
            1: ("Biscoe", "Dream", "Torgersen"),
            6: ("female", "male"),
            7: ("Adelie", "Chinstrap", "Gentoo"),
        }
    ),
)
"""Penguins: body mass (g) of the Palmer penguins; species, the file's class, becomes x₆."""

TARGETS: Mapping[str, TargetSpec] = MappingProxyType(
    {
        "Penguins": PENGUINS,
        "Auto-MPG-Origin": TargetSpec(1, "mpg", "fuel consumption", "miles per gallon"),
        "Automobile": TargetSpec(24, "price", "price", "USD"),
        "Cats": TargetSpec(2, "Hwt", "heart weight", "g"),
        "College-Private": TargetSpec(8, "Outstate", "out-of-state tuition", "USD"),
        "Glass": TargetSpec(1, "RI", "refractive index"),
        "German": TargetSpec(5, "credit amount", "credit amount", "DM"),
        "Hall-of-Fame": TargetSpec(4, "Runs", "career runs"),
        "Heart Disease": TargetSpec(8, "thalach", "maximum heart rate", "bpm"),
        "Heart-Disease-Hungarian": TargetSpec(8, "thalach", "maximum heart rate", "bpm"),
        "Irish-Education": TargetSpec(2, "DVRT", "verbal reasoning test score"),
        "Scat": TargetSpec(11, "Mass", "scat mass", "g"),
        "South-African-Heart": TargetSpec(1, "sbp", "systolic blood pressure", "mmHg"),
        "Arrhythmia": TargetSpec(7, "Q-T interval", "Q-T interval", "ms"),
        "Credit-Data": TargetSpec(12, "Amount", "credit amount"),
        "Contraceptive-Method": TargetSpec(4, "children", "children ever born"),
    }
)
"""File name without its shape (``Penguins`` of ``Penguins (333, 6, 3)``) → its target."""

DEFAULT_NAME = "Penguins (6, 6, 3)"
"""The name of the default dataset (``datasets/default.dat``)."""
DEFAULT_SOURCE_ROWS = (134, 135, 223, 242, 260, 322)
"""The objects of Penguins (333, 6, 3) that make the default dataset Penguins (6, 6, 3)."""


def target_for(stem: str) -> TargetSpec | None:
    """The declared target of a file stem (``Penguins (333, 6, 3)``, ``default``), if any."""
    if stem == "default":
        return PENGUINS
    base = stem.rsplit(" (", 1)[0] if stem.endswith(")") and " (" in stem else stem
    return TARGETS.get(base)
