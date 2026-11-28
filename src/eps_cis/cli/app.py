"""The ``eps-cis`` command."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Annotated

import typer

from eps_cis import TITLE, __version__
from eps_cis.errors import EpsCISError

app = typer.Typer(name="eps-cis", help=TITLE, no_args_is_help=True, add_completion=False)


def _utf8() -> None:
    """UTF-8 output on every Windows code page (S₁, ρ, ε, ∅, ⚠)."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors="replace")


def _fail(error: EpsCISError, code: int = 2) -> typer.Exit:
    typer.echo(f"error: {error}", err=True)
    return typer.Exit(code)


@app.callback(invoke_without_command=True)
def root(
    version: Annotated[bool, typer.Option("--version", help="Show the version and exit.")] = False,
) -> None:
    """ε-Compactness Instance Selection (ε-CIS) — training-sample selection for regression."""
    _utf8()
    if version:
        typer.echo(f"eps-cis {__version__}")
        raise typer.Exit


@app.command()
def validate(
    workbook: Annotated[
        Path | None,
        typer.Option("--workbook", "-w", help="The workbook (default: resources/Experiments/)."),
    ] = None,
    failures: Annotated[int, typer.Option(help="How many failed checks to list.")] = 20,
) -> None:
    """Compare the package with every computed sheet of the workbook (tolerance 1e-9)."""
    from eps_cis.services.validation import find_workbook, validate_workbook

    path = workbook or find_workbook()
    if path is None:
        raise _fail(EpsCISError("the workbook is not found; give it with --workbook"))
    try:
        report = validate_workbook(path)
    except EpsCISError as error:
        raise _fail(error) from error
    typer.echo(f"Workbook: {path.name}")
    width = max(len(sheet) for sheet, _, _ in report.sheets())
    for sheet, total, failed in report.sheets():
        mark = "✓" if failed == 0 else "✗"
        typer.echo(f"  {mark} {sheet:<{width}}  {total:>6,} checks  {failed:>4} failed")
    for check in report.failures[:failures]:
        typer.echo(
            f"  ✗ {check.sheet}!{check.cell}: expected {check.expected!r}, "
            f"workbook {check.actual!r} {check.note}".rstrip()
        )
    typer.echo(report.summary)
    raise typer.Exit(0 if report.passed else 1)


def main() -> None:
    """Entry point of the ``eps-cis`` script."""
    app()
