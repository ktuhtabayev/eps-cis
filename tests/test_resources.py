"""resources/ is never modified (ADR-001, ADR-015): every file keeps the hash of its source."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

RESOURCES = Path(__file__).resolve().parents[1] / "resources"

HASHES = {
    "Experiments/ε-CIS algorithm Penguins (6, 6) - Opus 5.5.xlsx": (
        "8347857d93bc1d6648598f38f3361c8589bce23fa2c0669182ee3eef9ae9d067"
    ),
    "ε-CIS - Article Title and Code Name.txt": (
        "91f6901d3cbff0174782d1bc0d69088038eacab6b96547aa29686b04c6a0e333"
    ),
    "Interpretation/ε-CIS Algorithm – Step-by-Step Guide with a Worked Example - Opus 5.5.docx": (
        "ff1a4afa454e1b3aa810f2c858eac728f99e957a8c26718e4ab3ff2409522016"
    ),
}
"""The six-object example, the title note and the guide: kept out of Git since 1.0.0 (ADR-038)."""
LOCAL = {
    "Problem Statement/Problem Statement (ε-CIS).pdf": (
        "b0e28ebae1f9bf76c1f5ddd613ef376374f75a563c016c984b09e2d98557e435"
    ),
    "AI Agent/Claude Code CLI build prompt (ε-CIS).md": (
        "72225c67daca583cd7401c2b00ed0c1051e6f9e688124900bf104dcc778f71e4"
    ),
}
"""The git-ignored resources: checked where they exist (the author's machine)."""


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.mark.parametrize(("name", "digest"), HASHES.items())
def test_the_example_the_guide_and_the_title_note_are_unchanged(name: str, digest: str):
    path = RESOURCES / name
    if not path.exists():
        pytest.skip("not part of the repository (ADR-015, ADR-038)")
    assert sha256(path) == digest


@pytest.mark.parametrize(("name", "digest"), LOCAL.items())
def test_local_resources_are_unchanged(name: str, digest: str):
    path = RESOURCES / name
    if not path.exists():
        pytest.skip("kept out of Git (ADR-015)")
    assert sha256(path) == digest
