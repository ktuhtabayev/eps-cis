"""The class column of every dataset: what it records and how it relates to the target (ADR-042).

The class is kept as a nominal feature (ADR-008), so a class that is derived from the target, or
recorded after it and because of it, would carry the target into the features. Every statement
here was read in the source's own documentation on 20.12.2026 (the URL is given); what the source
does not say is marked "not documented", and a conclusion of ours is worded as ours.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

NOT_DOCUMENTED = "not documented"
UCI = "https://archive.ics.uci.edu/ml/machine-learning-databases/"
CRAN = "https://raw.githubusercontent.com/cran/"
ARFF = (
    "https://raw.githubusercontent.com/renatopp/arff-datasets/"
    "c59f172882592bb58982cc54d2d3c8a2b57e9b73/statlib/nominal/"
)


@dataclass(frozen=True)
class ClassColumn:
    """The class column of a dataset."""

    name: str
    """Its name in the source."""
    records: str
    """What it records, from the source's documentation."""
    url: str
    relation: str
    """When and how it is assigned relative to the target."""
    computed: str
    """Whether the source computes it from the target (our preparation never does)."""
    flag: str = ""
    """Why the class may depend on the target; empty: no sign of it."""


CLASSES: dict[str, ClassColumn] = {
    "auto-mpg-origin-392": ClassColumn(
        "origin",
        "the origin of the car; the file gives only the codes 1, 2, 3",
        UCI + "auto-mpg/auto-mpg.names",
        "A property of the model, fixed before its fuel consumption is measured (our reading).",
        "no",
    ),
    "cats-144": ClassColumn(
        "Sex",
        "the sex of the cat (F, M)",
        CRAN + "MASS/7.3-66/man/cats.Rd",
        "Fixed at birth, before the heart is weighed.",
        "no",
    ),
    "college-private-777": ClassColumn(
        "Private",
        "whether the university is private or public",
        CRAN + "ISLR/1.4/man/College.Rd",
        "The legal status of the university; it exists before a year's tuition is set (our "
        "reading).",
        "no",
    ),
    "glass-214": ClassColumn(
        "Type of glass",
        "the kind of glass (building windows, containers, tableware, headlamps, …)",
        UCI + "glass/glass.names",
        "The product the sample comes from. How it was established is not documented.",
        "no sign of it",
    ),
    "arrhythmia-420": ClassColumn(
        "class",
        "the type of arrhythmia or “normal”; the cardiologist's decision is the “gold standard”",
        UCI + "arrhythmia/arrhythmia.names",
        "Read from the ECG recording that also gives the Q-T interval.",
        NOT_DOCUMENTED,
        "read from the same ECG as the target",
    ),
    "automobile-159": ClassColumn(
        "symboling",
        "the insurance risk rating of the car",
        UCI + "autos/imports-85.names",
        "A car first gets a risk symbol “associated with its price”, the target; the symbol is "
        "then moved up or down when the car is more or less risky than its price indicates.",
        "in part: it starts from the price",
        "starts from the target (price) by the source's own rule",
    ),
    "contraceptive-method-1425": ClassColumn(
        "Contraceptive method used",
        "the method in use at the interview (none, long-term, short-term)",
        UCI + "cmc/cmc.names",
        "Recorded in the same interview as the number of children ever born. The children are "
        "already born when the current method is chosen (our reading).",
        "no",
        "a present choice that may depend on the number of children",
    ),
    "credit-data-4037": ClassColumn(
        "Status",
        "the credit status (good, bad)",
        "https://github.com/gastonstat/CreditScoring",
        "The target is the amount requested, known before the status. How the status is decided "
        "is not documented.",
        NOT_DOCUMENTED,
        "recorded after the amount and may depend on it",
    ),
    "german-1000": ClassColumn(
        "class",
        "whether the customer is a good or a bad credit risk",
        UCI + "statlog/german/german.doc",
        "The target is the amount of the credit, known before its outcome. How the risk was "
        "judged is not documented.",
        NOT_DOCUMENTED,
        "recorded after the amount and may depend on it",
    ),
    "hall-of-fame-1320": ClassColumn(
        "Hall_of_Fame",
        "membership in the baseball Hall of Fame (0, 1, 2); the file does not explain the codes",
        ARFF + "analcatdata_halloffame.arff",
        "Decided after the career, whose record includes the runs (our reading; the file says "
        "nothing about it).",
        NOT_DOCUMENTED,
        "decided after the career, in part on records such as the runs",
    ),
    "heart-disease-270": ClassColumn(
        "(variable to be predicted)",
        "absence or presence of heart disease",
        UCI + "statlog/heart/heart.doc",
        "How the diagnosis was made is not documented in this file. In the UCI Heart Disease data "
        "with the same features it is the angiographic status, not a reading of the heart rate.",
        "no sign of it",
    ),
    "heart-disease-hungarian-261": ClassColumn(
        "num",
        "the diagnosis, “angiographic disease status”: vessel narrowing below or above 50 %",
        UCI + "heart-disease/heart-disease.names",
        "Read from the angiogram; the target is the maximum heart rate of the exercise test. The "
        "order of the two examinations is not documented.",
        "no",
    ),
    "irish-education-438": ClassColumn(
        "Type of school",
        "the school after primary school (secondary, vocational, or none)",
        ARFF + "irish.arff",
        "The children were 11 years old when the sample was drawn; the type of school records "
        "where they went later (our reading). Whether the score decided it is not documented.",
        NOT_DOCUMENTED,
        "recorded after the test and may depend on its score",
    ),
    "penguins-333": ClassColumn(
        "species",
        "the penguin's species",
        CRAN + "palmerpenguins/0.1.1/man/penguins.Rd",
        "Fixed at birth, before the bird is weighed.",
        "no",
    ),
    "scat-91": ClassColumn(
        "Species",
        "the species that left the scat, “DNA verified”",
        CRAN + "caret/7.0-1/man/scat.Rd",
        "Established from DNA, not from the scat's mass.",
        "no",
    ),
    "south-african-heart-462": ClassColumn(
        "chd",
        "coronary heart disease (the response)",
        CRAN + "ElemStatLearn/2015.6.26.2/man/SAheart.Rd",
        "Not computed from the blood pressure, but tied to it both ways: high pressure is a risk "
        "factor, and many men with the disease had their pressure treated; some measurements "
        "“were made after these treatments”.",
        "no",
        "cause and effect in both directions between blood pressure and the disease",
    ),
}
"""Dataset id → its class column, in the order of the tables."""
FLAGGED = tuple(name for name, column in CLASSES.items() if column.flag)
"""The datasets whose class may depend on the target."""
NAMED_IN_ADVANCE = ("hall-of-fame-1320", "arrhythmia-420", "german-1000", "credit-data-4037")
"""The four datasets singled out before the sources were read."""


def provenance_rows(names: Mapping[str, str]) -> list[str]:
    """The Markdown rows of DATASETS.md; ``names``: dataset id → the article's name."""
    return [
        f"| {name} | {c.name} | {c.records} | {c.relation} | {c.computed} "
        f"| {c.flag or '—'} | [source]({c.url}) |"
        for name, c in ((names[d], c) for d, c in CLASSES.items())
    ]


__all__ = [
    "CLASSES",
    "FLAGGED",
    "NAMED_IN_ADVANCE",
    "NOT_DOCUMENTED",
    "ClassColumn",
    "provenance_rows",
]
