"""The ``eps-cis`` command."""

from __future__ import annotations

import typer

from eps_cis import TITLE, __version__

app = typer.Typer(name="eps-cis", help=TITLE, no_args_is_help=True, add_completion=False)


@app.callback(invoke_without_command=True)
def root(
    version: bool = typer.Option(False, "--version", help="Show the version and exit."),
) -> None:
    """ε-Compactness Instance Selection (ε-CIS) — training-sample selection for regression."""
    if version:
        typer.echo(f"eps-cis {__version__}")
        raise typer.Exit


def main() -> None:
    """Entry point of the ``eps-cis`` script."""
    app()
