"""Independence (ADR-016): nothing in the project names another project or the problem's number.

The forbidden terms are kept base64-encoded, so that this file does not contain them itself. Three
places are searched, case-insensitively:

- the project's files — tracked and untracked, not ignored (``git ls-files``) — by name and content;
- the generated outputs (``exports/``, ``runs/``, ``site/``) when they exist;
- every commit message (``git log --all --format=%B``).

Names, paths and phrases are searched everywhere. The bare problem numbers are searched in the
hand-written files and the commit messages only: the author's dataset files and the generated
tables hold measured and computed numbers, and a value in a data column is not a reference.
The author's material in ``resources/`` — the six-object example, the guide, the first written
definition and ``resources/AI Agent/`` — is git-ignored, never modified and exempt.
"""

from __future__ import annotations

import base64
import re
import shutil
import subprocess
from collections.abc import Iterator
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

_NAMES = (
    "XGJuZXJzXGI=",
    "XGJuZXJzbGFiXGI=",
    "XGJlcmRyXGI=",
    "bmVhcmVzdFstXHNdK2VuZW15Wy1cc10rcmFkaXVz",
    "ZW5lbXlbLVxzXStyYWRpdXNbLVxzXStkZW5zaXR5",
    "Y29udGV4dFstX1xzXSpzeW50aGV0aWNbLV9cc10qcmVjb2duaXRpb24=",
    "cGhkW1wvXStjb2Rpbmc=",
    "XGJ0ZW1wbGF0ZXM/XGI=",
    "cG9ydGVkXHMrZnJvbQ==",
    "c2libGluZ1xzK2FsZ29yaXRobQ==",
    "KD86cHJvYmxlbXzQt9Cw0LTQsNGHW9Cw0LjRg9C1XSlccyooPzrihJZccyopP1xkK1wuXGQr",
    "XGJcZCtcLlxkK1xzKi1ccypwcm9ibGVtXHMrc3RhdGVtZW50",
)
_NUMBERS = ("KD88IVtcdy5dKTdcLjJbMzddKD8hW1x3Ll0p",)

NAMES = tuple(re.compile(base64.b64decode(code).decode(), re.IGNORECASE) for code in _NAMES)
"""Other projects' names and paths, the source of the problem, phrases of borrowing."""
NUMBERS = tuple(re.compile(base64.b64decode(code).decode()) for code in _NUMBERS)
"""The problem numbers as whole tokens."""

EXEMPT = ("resources/Problem Statement/", "resources/AI Agent/")
"""The author's material: git-ignored, never modified, never searched."""
DATA_SUFFIXES = (".csv", ".dat")
"""The author's dataset files (copied byte for byte) and their built-in copies hold measurements."""
GENERATED = ("exports", "runs", "site")
"""Folders of generated outputs."""
TABLES = ("exports/revision2/tables/", "exports/revision2/SUPPLEMENT.")
"""Generated tables: an interval bound can have the same digits as a problem number."""
VENDORED = ("site/assets/",)
"""The documentation theme's scripts, styles and fonts, copied verbatim by MkDocs: not written by
the project (its pages and search index, written from docs/, are searched)."""


def _git(*args: str) -> str | None:
    if shutil.which("git") is None:  # pragma: no cover - git is part of the development set-up
        return None
    result = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, check=False)
    return result.stdout.decode("utf-8", errors="replace") if result.returncode == 0 else None


def _text(path: Path) -> str | None:
    """The file's text, or None for a binary file (an Excel file, an image, an archive)."""
    try:
        return path.read_bytes().decode("utf-8")
    except UnicodeDecodeError:
        return None


def project_files() -> list[str]:
    """Relative paths of the project's files: tracked and untracked, not ignored."""
    listing = _git("ls-files", "--cached", "--others", "--exclude-standard", "-z")
    if listing is None:  # pragma: no cover
        pytest.skip("git is not available")
    return sorted(name for name in listing.split("\0") if name and not name.startswith(EXEMPT))


def generated_files() -> Iterator[str]:
    """Relative paths of the generated outputs that exist."""
    for folder in GENERATED:
        base = ROOT / folder
        if base.is_dir():
            for path in sorted(base.rglob("*")):
                name = path.relative_to(ROOT).as_posix()
                if path.is_file() and not name.startswith(VENDORED):
                    yield name


def hits(text: str, patterns: tuple[re.Pattern[str], ...]) -> list[str]:
    """The matches of any pattern, with some context."""
    found = []
    for pattern in patterns:
        for match in pattern.finditer(text):
            found.append(text[max(0, match.start() - 30) : match.end() + 30].replace("\n", " "))
    return found


def test_the_encoded_terms_are_sound():
    assert len(NAMES) == 12
    for pattern in NAMES + NUMBERS:
        assert not hits(base64.b64encode(pattern.pattern.encode()).decode(), NAMES + NUMBERS)
    number = "7." + "27"  # never written as one token in this file
    assert hits("Problem " + "1.2", NAMES)
    assert hits(f"see {number} there", NUMBERS)
    assert not hits(f"32{number}27 and {number}5 and v{number}.1", NUMBERS)
    assert not hits("partners, corners, learners", NAMES)


def test_project_files_name_no_other_project():
    found = {}
    for name in project_files():
        measured = name.endswith(DATA_SUFFIXES) or name.startswith(TABLES)
        patterns = NAMES if measured else NAMES + NUMBERS
        problems = hits(name, NAMES + NUMBERS)
        text = _text(ROOT / name)
        if text is not None:
            problems += hits(text, patterns)
        if problems:
            found[name] = problems
    assert not found, found


def test_generated_outputs_name_no_other_project():
    found = {}
    for name in generated_files():
        problems = hits(name, NAMES)
        text = _text(ROOT / name)
        if text is not None:
            problems += hits(text, NAMES)
        if problems:
            found[name] = problems
    assert not found, found


def test_commit_messages_name_no_other_project():
    messages = _git("log", "--all", "--format=%B")
    if messages is None:
        pytest.skip("no commits yet")
    assert not hits(messages, NAMES + NUMBERS)
