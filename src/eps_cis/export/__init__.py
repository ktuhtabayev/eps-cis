r"""Exports of a run: CSV, JSON, Markdown, LaTeX, Excel, figures, HTML and the datasets (ADR-020).

Every format reads the same tables (:mod:`.tables`) and figures (:mod:`.figures`), so they cannot
disagree. :func:`export_result` writes the chosen formats into one folder:

``csv/``            one CSV per table (BOM, exact values)
``run.json``        every table, the configuration and the versions
``report.md``       the tables as Markdown
``latex/``          one booktabs table per file
``tables.xlsx``   the tables on sheets coloured like the six-object example
``figures/``        PNG and SVG of every figure, ``iteration-spheres.gif``
``report.html``     one self-contained page
``datasets/``       R (``selected.dat|csv``) and D = E₀ \ R (``reduced.dat|csv``) in the author's
                    lab layout

Formats are plug-ins of :data:`EXPORTERS` (entry-point group ``eps_cis.exporters``). A non-literal
reading is flagged (⚠) in every report.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from eps_cis import __version__
from eps_cis.config.io import config_hash, to_data
from eps_cis.core.registry import Registry
from eps_cis.data.writers import write_extended
from eps_cis.export.evaluation import evaluation_tables
from eps_cis.export.excel import write_xlsx
from eps_cis.export.figures import FigureSpec, figure, iteration_gif, run_figures, save
from eps_cis.export.report import report_html
from eps_cis.export.tables import MATRIX_LIMIT, Table, run_tables
from eps_cis.export.text import dumps_json, markdown_document, table_csv, table_data, table_latex
from eps_cis.notation import object_set
from eps_cis.services.analysis import ReadingRun, Sweep
from eps_cis.services.evaluation import Evaluation
from eps_cis.services.experiment import ExperimentResult


@dataclass(frozen=True)
class ExportOptions:
    """What to add to the run's own tables."""

    readings: Sequence[ReadingRun] = ()
    """The readings comparison (``compare_readings``)."""
    sweep: Sweep | None = None
    """The sweep over the divisor p."""
    evaluations: Sequence[Evaluation] = ()
    """R and D as training samples."""
    figures: bool = True
    """Draw the figures (PNG, SVG, GIF)."""


@dataclass(frozen=True)
class Bundle:
    """What one export writes: the run, its tables and figures."""

    run: ExperimentResult
    tables: list[Table]
    figures: list[FigureSpec] = field(default_factory=list)

    @property
    def warnings(self) -> list[str]:
        """The non-literal readings."""
        return [f"reading {note.switch}: {note.statement}" for note in self.run.notes]

    @property
    def summary(self) -> list[str]:
        """The run in a few lines."""
        result = self.run.result
        small = self.run.dataset.m <= MATRIX_LIMIT
        data = self.run.dataset
        return [
            (f"Dataset {data.name} (m = {data.m}, n = {data.n}), target {data.target_title}"),
            (
                f"p = {result.p}, ε = {result.epsilon:g}, readings {result.readings.label}, "
                f"metric {self.run.metric}"
            ),
            f"R · selected (removed): {result.selected.size}"
            + (f" {object_set(result.selected)}" if small else ""),
            f"D = E₀ \\ R · reduced sample: {result.reduced.size}"
            + (f" {object_set(result.reduced)}" if small else ""),
            f"iterations: {len(result.iterations)}",
        ]


Exporter = Callable[[Bundle, Path], list[Path]]
"""Writes one format of a bundle into a folder; returns the files written."""

EXPORTERS: Registry[Exporter] = Registry("exporters")
"""Export formats by name."""


@EXPORTERS.register("csv", summary="one CSV file per table (BOM, exact values)")
def export_csv(bundle: Bundle, folder: Path) -> list[Path]:
    """Every table as CSV."""
    target = folder / "csv"
    target.mkdir(parents=True, exist_ok=True)
    written = []
    for table in bundle.tables:
        path = target / f"{table.key}.csv"
        path.write_text(table_csv(table), encoding="utf-8", newline="\n")
        written.append(path)
    return written


@EXPORTERS.register("json", summary="run.json: every table, the configuration, the versions")
def export_json(bundle: Bundle, folder: Path) -> list[Path]:
    """The run as one JSON document (deterministic)."""
    run = bundle.run
    data = {
        "eps_cis": __version__,
        "numpy": np.__version__,
        "configuration": to_data(run.config),
        "config_hash": config_hash(run.config),
        "dataset": {
            "name": run.dataset.name,
            "content_hash": run.dataset.content_hash(),
            "source": run.dataset.source,
        },
        "metric": run.metric,
        "warnings": bundle.warnings,
        "selected": run.result.selected.tolist(),
        "reduced": run.result.reduced.tolist(),
        "tables": [table_data(table) for table in bundle.tables],
    }
    path = folder / "run.json"
    path.write_text(dumps_json(data), encoding="utf-8", newline="\n")
    return [path]


def _text_tables(bundle: Bundle) -> list[Table]:
    return [t for t in bundle.tables if not (t.matrix and bundle.run.dataset.m > MATRIX_LIMIT)]


@EXPORTERS.register("markdown", aliases=("md",), summary="report.md: the tables as Markdown")
def export_markdown(bundle: Bundle, folder: Path) -> list[Path]:
    """The tables as one Markdown report."""
    intro = [f"- {line}" for line in bundle.summary] + [f"- ⚠ {line}" for line in bundle.warnings]
    path = folder / "report.md"
    path.write_text(
        markdown_document(f"ε-CIS · {bundle.run.dataset.name}", _text_tables(bundle), intro=intro),
        encoding="utf-8",
        newline="\n",
    )
    return [path]


@EXPORTERS.register("latex", aliases=("tex",), summary="one booktabs table per file")
def export_latex(bundle: Bundle, folder: Path) -> list[Path]:
    """Every table as a LaTeX file."""
    target = folder / "latex"
    target.mkdir(parents=True, exist_ok=True)
    written = []
    for table in _text_tables(bundle):
        path = target / f"{table.key}.tex"
        path.write_text(table_latex(table), encoding="utf-8", newline="\n")
        written.append(path)
    return written


@EXPORTERS.register(
    "xlsx", aliases=("excel",), summary="tables.xlsx: sheets like the six-object example"
)
def export_xlsx(bundle: Bundle, folder: Path) -> list[Path]:
    """The tables as an Excel file."""
    return [write_xlsx(bundle.tables, folder / "tables.xlsx", title=bundle.run.dataset.name)]


@EXPORTERS.register("figures", summary="PNG and SVG of every figure, the iterations as GIF")
def export_figures(bundle: Bundle, folder: Path) -> list[Path]:
    """Every figure as PNG and SVG, and the iterations as an animated GIF."""
    target = folder / "figures"
    written = []
    for spec in bundle.figures:
        fig = figure(spec)
        written.append(save(fig, target / f"{spec.key}.png"))
        written.append(save(fig, target / f"{spec.key}.svg"))
        plt.close(fig)
    gif = iteration_gif(bundle.run, target / "iteration-spheres.gif")
    if gif is not None:
        written.append(gif)
    return written


@EXPORTERS.register("html", summary="report.html: one self-contained page")
def export_html(bundle: Bundle, folder: Path) -> list[Path]:
    """The self-contained HTML report."""
    path = folder / "report.html"
    path.write_text(
        report_html(
            f"ε-CIS · {bundle.run.dataset.name}",
            bundle.tables,
            bundle.figures,
            summary=bundle.summary,
            warnings=bundle.warnings,
            m=bundle.run.dataset.m,
        ),
        encoding="utf-8",
        newline="\n",
    )
    return [path]


@EXPORTERS.register("datasets", summary="R and D as datasets in the author's lab layout")
def export_datasets(bundle: Bundle, folder: Path) -> list[Path]:
    """R (selected) and D (reduced) as ``.dat`` and ``.csv``."""
    target = folder / "datasets"
    written = []
    for stem, data in (
        ("selected", bundle.run.selected_dataset),
        ("reduced", bundle.run.reduced_dataset),
    ):
        if data.m == 0:
            continue
        for suffix in (".dat", ".csv"):
            written.append(write_extended(data, target / f"{stem}{suffix}"))
    return written


FORMATS = ("csv", "json", "markdown", "latex", "xlsx", "figures", "html", "datasets")
"""Every built-in format, in the order they are written."""


def bundle_of(run: ExperimentResult, options: ExportOptions | None = None) -> Bundle:
    """The tables and figures of a run (with the analyses of ``options``)."""
    opts = options or ExportOptions()
    tables = run_tables(run, readings=opts.readings, sweep=opts.sweep)
    if opts.evaluations:
        tables += evaluation_tables(opts.evaluations)
    figures = run_figures(run) if opts.figures else []
    return Bundle(run, tables, figures)


def export_result(
    run: ExperimentResult,
    folder: Path,
    formats: Sequence[str] = FORMATS,
    *,
    options: ExportOptions | None = None,
) -> list[Path]:
    """Write the chosen formats of a run into ``folder``.

    Raises:
        RegistryError: An unknown format.
    """
    exporters = [EXPORTERS.get(name) for name in formats]
    bundle = bundle_of(run, options)
    folder.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for exporter in exporters:
        written += exporter(bundle, folder)
    return written


__all__ = ["EXPORTERS", "FORMATS", "Bundle", "ExportOptions", "bundle_of", "export_result"]
