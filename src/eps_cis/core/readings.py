"""The four open points of the definition as typed switches (ADR-003).

Value 1 of every switch is the literal text and the default; a reading is written as the code of
A, B, C, T (``1111``, ``1211``) — 16 readings. The sheet *Readings (Switches)* of the six-object
example holds the 8 readings of A, B, C with T = 1.

A · ``epsilon``
    ``sum`` — ε = (min y + max y)/k as printed; ``range`` — ε = (max y − min y)/k.
B · ``blocked_cover``
    ``dropped`` — Step 4 compares with the signed r(Sⱼ): a blocked object never covers again;
    ``kept`` — with |r(Sⱼ)|: blocking only prevents re-selection.
C · ``boundary``
    ``strict`` — ρ(Sⱼ, Sᵢ) < r(Sⱼ) as printed; ``closed`` — ρ(Sⱼ, Sᵢ) ≤ r(Sⱼ).
T · ``tie``
    ``lower-index`` — equal r in Step 2 in ascending index; ``higher-index`` — descending.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from enum import StrEnum
from itertools import product


class EpsilonFormula(StrEnum):
    """Switch A — the formula of ε."""

    SUM = "sum"
    """ε = (min y + max y)/k, as printed (A = 1)."""
    RANGE = "range"
    """ε = (max y − min y)/k, the spread of the target (A = 2)."""


class BlockedCover(StrEnum):
    """Switch B — whether an object blocked in Step 5b (r ← −r) still covers in Step 4."""

    DROPPED = "dropped"
    """ρ(Sⱼ, Sᵢ) < r(Sⱼ) with the signed r: a blocked object never covers again (B = 1)."""
    KEPT = "kept"
    """ρ(Sⱼ, Sᵢ) < |r(Sⱼ)|: blocking only prevents re-selection (B = 2)."""


class Boundary(StrEnum):
    """Switch C — the boundary of the sphere in Step 4."""

    STRICT = "strict"
    """ρ(Sⱼ, Sᵢ) < r(Sⱼ), as printed (C = 1)."""
    CLOSED = "closed"
    """ρ(Sⱼ, Sᵢ) ≤ r(Sⱼ): the farthest ε-neighbour on the sphere counts (C = 2)."""


class Tie(StrEnum):
    """Switch T — the order of equal r in the queue of Step 2 (the text has no rule)."""

    LOWER_INDEX = "lower-index"
    """The smaller index first (T = 1)."""
    HIGHER_INDEX = "higher-index"
    """The larger index first (T = 2)."""


SWITCHES = (EpsilonFormula, BlockedCover, Boundary, Tie)
"""The four switches in code order A, B, C, T."""
LETTERS = "ABCT"
"""The letters of the switches."""


@dataclass(frozen=True)
class Readings:
    """One reading of the four open points (ADR-003)."""

    epsilon: EpsilonFormula = EpsilonFormula.SUM
    blocked_cover: BlockedCover = BlockedCover.DROPPED
    boundary: Boundary = Boundary.STRICT
    tie: Tie = Tie.LOWER_INDEX

    def __post_init__(self) -> None:
        """Accept the switch values as text."""
        object.__setattr__(self, "epsilon", EpsilonFormula(self.epsilon))
        object.__setattr__(self, "blocked_cover", BlockedCover(self.blocked_cover))
        object.__setattr__(self, "boundary", Boundary(self.boundary))
        object.__setattr__(self, "tie", Tie(self.tie))

    @property
    def values(self) -> tuple[StrEnum, StrEnum, StrEnum, StrEnum]:
        """The four switch values in code order."""
        return (self.epsilon, self.blocked_cover, self.boundary, self.tie)

    @property
    def code(self) -> str:
        """``1111`` — the 1-based position of every value in its switch, A B C T."""
        return "".join(
            str(list(kind).index(value) + 1)
            for kind, value in zip(SWITCHES, self.values, strict=True)
        )

    @property
    def example_code(self) -> str:
        """``111`` — A B C, the code of the example's *Readings (Switches)* (T = 1 there)."""
        return self.code[:3]

    @property
    def literal(self) -> bool:
        """Whether this is the literal text (every switch = 1)."""
        return self.code == "1111"

    @property
    def non_literal(self) -> tuple[str, ...]:
        """``('B = 2 (kept)',)`` — every switch that departs from the text."""
        return tuple(
            f"{letter} = {code} ({value.value})"
            for letter, code, value in zip(LETTERS, self.code, self.values, strict=True)
            if code != "1"
        )

    @property
    def label(self) -> str:
        """``A=1 B=1 C=1 T=1 (literal)`` or ``A=1 B=2 C=1 T=1 ⚠ B = 2 (kept)``."""
        codes = " ".join(
            f"{letter}={code}" for letter, code in zip(LETTERS, self.code, strict=True)
        )
        return f"{codes} (literal)" if self.literal else f"{codes} ⚠ {', '.join(self.non_literal)}"

    @classmethod
    def from_code(cls, code: str) -> Readings:
        """``1211`` → B = kept; a 3-digit code (the six-object example's) means T = 1.

        Raises:
            ValueError: The code is not 3 or 4 digits within the switches' ranges.
        """
        text = code.strip()
        if len(text) == 3:
            text += "1"
        if len(text) != 4 or not text.isdigit():
            raise ValueError(f"a reading is 4 digits A B C T (e.g. 1211), got {code!r}")
        values = []
        for letter, kind, digit in zip(LETTERS, SWITCHES, text, strict=True):
            options = list(kind)
            if not 1 <= int(digit) <= len(options):
                raise ValueError(
                    f"switch {letter} takes 1 … {len(options)}, got {digit} in {code!r}"
                )
            values.append(options[int(digit) - 1])
        return cls(*values)  # type: ignore[arg-type]


LITERAL = Readings()
"""The literal reading A = B = C = T = 1 — the default, the six-object example's."""


def all_readings(*, with_tie: bool = True) -> Iterator[Readings]:
    """The 16 readings in code order (``1111``, ``1112``, …); the example's 8 without T."""
    kinds = SWITCHES if with_tie else SWITCHES[:3]
    for values in product(*(list(kind) for kind in kinds)):
        yield Readings(*values)  # type: ignore[arg-type]
