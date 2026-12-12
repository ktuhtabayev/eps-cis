"""The preset and the readings that differ from the literal text (ADR-004).

``literal`` (the only preset)
    The literal reading of the definition on the six-object example's settings: p = 10,
    A = B = C = T = 1; reproduces the six-object example.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from eps_cis.config.models import EpsCISConfig, ExperimentConfig, ReadingsConfig
from eps_cis.core.algorithm import Decrement
from eps_cis.core.characteristics import DEFAULT_P
from eps_cis.core.readings import LETTERS, LITERAL


class PresetName(StrEnum):
    """Names of the built-in presets."""

    LITERAL = "literal"


def preset(name: PresetName | str = PresetName.LITERAL) -> ExperimentConfig:
    """The configuration of a named preset."""
    chosen = PresetName(name)
    return ExperimentConfig(
        name=f"eps-cis-{chosen.value}",
        eps_cis=EpsCISConfig(p=DEFAULT_P, readings=ReadingsConfig.from_readings(LITERAL)),
    )


def matching_preset(config: ExperimentConfig) -> PresetName | None:
    """The preset whose readings ``config`` uses (``literal``), else ``None`` (custom)."""
    standard = config.eps_cis.decrement is Decrement.ALL
    return PresetName.LITERAL if config.readings == LITERAL and standard else None


@dataclass(frozen=True)
class ReadingNote:
    """A switch that departs from the literal text."""

    switch: str
    """``A``, ``B``, ``C``, ``T`` or ``experimental`` (an option outside the 16 variants)."""
    statement: str
    """What the configuration does instead."""


STATEMENTS = {
    "A": "ε = (max y − min y)/p instead of (min y + max y)/p (A = 2)",
    "B": "blocked objects keep covering with |r| in Step 4 (B = 2)",
    "C": "Step 4 uses ρ(Sⱼ, Sᵢ) ≤ r(Sⱼ): the sphere's boundary counts (C = 2)",
    "T": "equal r in Step 2: the larger index first (T = 2)",
}
"""What every non-literal switch does."""
EXPERIMENTAL_DECREMENT = (
    "Step 5b lowers only the counters of the members of L whose target neighbourhood holds Sᵢ "
    "(decrement = target-neighbours; an experimental option outside the 16 variants)"
)
"""The note of the experimental decrement option (ADR-034)."""


def reading_notes(config: ExperimentConfig) -> tuple[ReadingNote, ...]:
    """The switches of ``config`` that depart from the literal text (flagged ⚠ everywhere)."""
    code = config.readings.code
    notes = [
        ReadingNote(letter, STATEMENTS[letter])
        for letter, digit in zip(LETTERS, code, strict=True)
        if digit != "1"
    ]
    if config.eps_cis.decrement is not Decrement.ALL:
        notes.append(ReadingNote("experimental", EXPERIMENTAL_DECREMENT))
    return tuple(notes)


def project_configs() -> dict[str, ExperimentConfig]:
    """The configurations of ``configs/``, written by the package (``eps-cis config init``).

    ``default.yaml`` is the example's experiment — its six objects, p = 10, the literal reading;
    ``penguins-333.yaml`` is the full version: all 333 objects of Penguins (333, 6, 3).
    """
    from eps_cis.config.models import DatasetConfig

    literal = preset()
    return {
        "default.yaml": literal.model_copy(
            update={
                "name": "eps-cis-default",
                "description": (
                    "The six-object example: Penguins (6, 6, 3), y = body mass, p = 10, "
                    "the literal reading (reproduces every sheet)."
                ),
            }
        ),
        "penguins-333.yaml": literal.model_copy(
            update={
                "name": "eps-cis-penguins-333",
                "description": (
                    "The full version: all 333 objects of Penguins (333, 6, 3), y = body mass, "
                    "p = 10, the literal reading."
                ),
                "dataset": DatasetConfig(path="penguins-333"),
            }
        ),
    }
