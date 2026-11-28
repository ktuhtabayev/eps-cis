"""The package: version, typing marker, logging and notation."""

import io
import json
import logging
from importlib.resources import files
from pathlib import Path

import eps_cis
from eps_cis.log import configure_logging
from eps_cis.notation import (
    changes_text,
    fixed,
    object_order,
    object_set,
    removals_text,
    set_name,
    subscript,
)


def test_version_and_marker():
    assert eps_cis.__version__ != "0+unknown"
    assert (files("eps_cis") / "py.typed").is_file()
    assert eps_cis.DISPLAY_NAME == "ε-CIS"


def test_notation():
    assert subscript(12) == "₁₂"
    assert object_set([]) == "∅"
    assert object_set([0, 2, 3]) == "{S₁, S₃, S₄}"
    assert object_set([0, 2], ["a", "b", "c"]) == "{a, c}"
    assert object_order([1, 5, 2]) == "S₂ → S₆ → S₃"
    assert object_order([]) == "—"
    assert removals_text([]) == "—"
    assert removals_text([(2, "5b"), (3, "5b")]) == "S₃ (5b), S₄ (5b)"
    assert changes_text([(0, 4, 3)]) == "S₁: 4 → 3"
    assert changes_text([]) == "—"
    assert set_name(True) == "R · selected (removed)"
    assert set_name(False) == "D · reduced sample"


def test_fixed_rounds_halves_up_like_a_spreadsheet():
    assert fixed(2.675) == "2.68"
    assert fixed(925) == "925.00"
    assert fixed(-0.001) == "0.00"
    assert fixed(-2.675) == "-2.68"
    assert fixed(5.531570711, 4) == "5.5316"


def test_logging(tmp_path: Path):
    stream = io.StringIO()
    path = tmp_path / "log.jsonl"
    logger = configure_logging("INFO", stream=stream, json_path=path)
    logging.getLogger("eps_cis.test").info("hello", extra={"m": 6, "label": "ε"})
    configure_logging("WARNING", stream=stream)  # replaces its own handlers
    assert "hello m=6 label='ε'" in stream.getvalue()
    record = json.loads(path.read_text(encoding="utf-8").splitlines()[0])
    assert record["m"] == 6
    assert record["message"] == "hello"
    assert len([h for h in logger.handlers if getattr(h, "_eps_cis_handler", False)]) == 1


def test_the_core_performs_no_io():
    import ast

    allowed = {"__future__", "collections", "dataclasses", "decimal", "enum", "functools"}
    allowed |= {"importlib", "itertools", "logging", "math", "numbers", "numpy", "pydantic"}
    allowed |= {"types", "typing", "eps_cis"}
    core = Path(eps_cis.__file__).parent / "core"
    for path in core.glob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            else:
                continue
            for name in names:
                assert name.split(".")[0] in allowed, (path.name, name)
                assert name in ("eps_cis.errors", "eps_cis") or not name.startswith(
                    ("eps_cis.data", "eps_cis.services", "eps_cis.gui", "eps_cis.export")
                ), name
