"""Golden tests of the step-by-step guide — waiting for the guide (ADR-001).

``resources/Interpretation/`` is empty: there is no step-by-step guide with a worked example yet,
so the workbook is the only oracle. When the author adds the guide, its worked example (objects,
ε, g, r, the queue, every iteration, R and D) becomes a second oracle here, as the workbook's six
objects are in ``test_workbook.py``.
"""

from __future__ import annotations

import pytest

from ..conftest import ROOT

GUIDE = ROOT / "resources" / "Interpretation"

pytestmark = [
    pytest.mark.golden,
    pytest.mark.skip(
        reason="no step-by-step guide yet: resources/Interpretation/ is empty (ADR-001)"
    ),
]


def test_the_worked_example_of_the_guide():
    guides = sorted(GUIDE.glob("*.docx")) if GUIDE.is_dir() else []
    assert guides, "add the guide's worked example as golden values"
