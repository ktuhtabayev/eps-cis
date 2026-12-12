"""The tables, figures, ``numbers.json`` and the report of the revision (ADR-035)."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from eps_cis.services.revision.driver import RevisionSettings


def write_outputs(settings: RevisionSettings, log: Callable[[str], None]) -> None:
    """Write every output of the revision from the saved cells and measurements."""
    raise NotImplementedError("the outputs are written by a later step of the revision")
