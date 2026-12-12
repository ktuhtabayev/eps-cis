"""The outputs of ``eps-cis revision`` in ``exports/revision/`` (ADR-035).

Layout::

    exports/revision/
      REVISION_REPORT.md      what changed, the commands, the results, the manuscript guide
      numbers.json            every number the article may quote, by name
      provenance.json         the command, commit, source fingerprint, versions, settings, seeds
      tables/                 R1–R10 and the supplementary S-tables: CSV, Markdown, LaTeX
      figures/                R1–R5: PNG (600 dpi) and PDF
      data/                   the tidy data: grid.csv, random.csv, fallbacks.csv, timing.csv, …
      cache/, timing/, logs/  what the grid and the timing saved (inputs of the outputs)

Every file records its provenance: CSV files in ``#`` lines at the top, Markdown in an HTML
comment, LaTeX in ``%`` lines, figures in their metadata, JSON in a ``generated_by`` member.
"""

from __future__ import annotations

import csv
import io
import json
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from eps_cis.config import ExperimentConfig
from eps_cis.export.text import BOM, latex_escape
from eps_cis.services.revision import plots
from eps_cis.services.revision.grid import STAGES
from eps_cis.services.revision.material import SHORT_NAMES, Material, decile_datasets, gather
from eps_cis.services.revision.provenance import (
    Provenance,
    collect,
    csv_header,
    latex_header,
    markdown_header,
)
from eps_cis.services.revision.summaries import Built, RTable, build, scope

if TYPE_CHECKING:
    from eps_cis.services.revision.driver import RevisionSettings


def _text(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")
    return path


def _csv_value(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        if value != value:  # NaN
            return "NaN"
        return str(int(value)) if value.is_integer() and abs(value) < 1e15 else repr(value)
    if isinstance(value, (list, tuple)):
        return " ".join(str(v) for v in value)
    return str(value)


def write_csv(
    path: Path, columns: Sequence[str], rows: Iterable[Sequence[Any]], provenance: Provenance
) -> Path:
    """A CSV file: a byte-order mark, the provenance as ``#`` lines, the header, the rows."""
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(columns)
    for row in rows:
        writer.writerow([_csv_value(value) for value in row])
    return _text(path, BOM + csv_header(provenance) + buffer.getvalue())


def write_records(path: Path, records: Sequence[Mapping[str, Any]], provenance: Provenance) -> Path:
    """Tidy records (dicts with the same keys) as CSV."""
    columns = list(records[0]) if records else []
    return write_csv(path, columns, ([r.get(c) for c in columns] for r in records), provenance)


def table_markdown(table: RTable) -> str:
    """A table as Markdown: the caption above, the table, the note."""
    lines = [f"**{table.caption}**", ""]
    lines.append("| " + " | ".join(c.replace("|", "\\|") for c in table.columns) + " |")
    lines.append("|" + "|".join("---:" if k not in ("text",) else "---" for k in table.kinds) + "|")
    for row in table.shown():
        lines.append("| " + " | ".join(cell.replace("|", "\\|") for cell in row) + " |")
    if table.note:
        lines += ["", table.note]
    return "\n".join(lines) + "\n"


def table_latex(table: RTable) -> str:
    """A table as LaTeX (booktabs): the caption above, small type, the note below."""
    align = "".join("l" if kind == "text" else "r" for kind in table.kinds)
    environment = "table*" if table.width == "text" else "table"
    lines = [
        f"\\begin{{{environment}}}[htbp]",
        "\\centering",
        "\\small",
        f"\\caption{{{latex_escape(table.caption)}}}",
        f"\\label{{tab:{table.key.replace('_', '-')}}}",
        f"\\begin{{tabular}}{{{align}}}",
        "\\toprule",
        " & ".join(latex_escape(c) for c in table.columns) + r" \\",
        "\\midrule",
    ]
    lines += [" & ".join(latex_escape(c) for c in row) + r" \\" for row in table.shown()]
    lines += ["\\bottomrule", "\\end{tabular}"]
    if table.note:
        lines.append(f"\\par\\smallskip{{\\footnotesize {latex_escape(table.note)}}}")
    lines.append(f"\\end{{{environment}}}")
    return "\n".join(lines) + "\n"


def write_table(table: RTable, folder: Path, provenance: Provenance) -> list[Path]:
    """``key.csv`` (exact values), ``key.md`` and ``key.tex`` (rounded as in the article)."""
    return [
        write_csv(folder / f"{table.key}.csv", table.columns, table.rows, provenance),
        _text(folder / f"{table.key}.md", markdown_header(provenance) + table_markdown(table)),
        _text(folder / f"{table.key}.tex", latex_header(provenance) + table_latex(table)),
    ]


def write_figures(
    built: Built, material: Material, folder: Path, provenance: Provenance
) -> list[Path]:
    """Figures R1–R5."""
    words = scope(material)
    paths = []
    paths += plots.save(plots.tradeoff_figure(built), folder, "tradeoff", provenance, words)
    paths += plots.save(
        plots.ratios_figure(built, SHORT_NAMES, material.ids, material),
        folder,
        "ratios",
        provenance,
        words,
    )
    if material.scaling:
        paths += plots.save(
            plots.scalability_figure(material.scaling), folder, "scalability", provenance, words
        )
    chosen = [
        d for d in decile_datasets(material) if any(r["dataset"] == d for r in material.deciles)
    ]
    if chosen:
        paths += plots.save(
            plots.decile_figure(material.deciles, chosen, SHORT_NAMES, value="share"),
            folder,
            "deciles",
            provenance,
            words,
        )
        paths += plots.save(
            plots.decile_figure(
                material.deciles, chosen, SHORT_NAMES, value="mae", errors=material.decile_errors
            ),
            folder,
            "deciles_mae",
            provenance,
            words,
        )
    return paths


def write_data(material: Material, folder: Path, provenance: Provenance) -> list[Path]:
    """The tidy data behind the tables."""
    paths = [
        write_records(folder / "grid.csv", material.rows, provenance),
        write_records(folder / "random.csv", material.random, provenance),
        write_records(folder / "fallbacks.csv", material.events, provenance),
        write_records(folder / "deciles.csv", material.deciles, provenance),
        write_records(folder / "decile_errors.csv", material.decile_errors, provenance),
        write_records(folder / "removed_distances.csv", material.removed, provenance),
    ]
    for name, records in material.whole.items():
        paths.append(write_records(folder / f"whole_{name}.csv", records, provenance))
    if material.timing:
        paths.append(write_records(folder / "timing.csv", material.timing, provenance))
    if material.scaling:
        paths.append(write_records(folder / "scalability.csv", material.scaling, provenance))
    return paths


def provenance_of(settings: RevisionSettings, material: Material) -> Provenance:
    """The provenance of the outputs: the command, the code, the grid's settings and seeds."""
    found = collect(settings.command, settings.root)
    return found.with_settings(
        configuration=ExperimentConfig().model_dump(mode="json"),
        stages={name: stage.settings() for name, stage in STAGES.items()},
        seeds=dict(material.seeds),
        cells=material.cells,
        code_fingerprint=material.code,
        datasets=material.ids,
        machine=material.machine,
    )


def write_outputs(settings: RevisionSettings, log: Callable[[str], None]) -> None:
    """Write every output of the revision from the saved cells and measurements."""
    out = settings.output
    material = gather(
        out, root=settings.root, datasets=settings.datasets, seeds=settings.seeds, progress=log
    )
    provenance = provenance_of(settings, material)
    built = build(material)
    written: list[Path] = []
    for table in built.tables:
        written += write_table(table, out / "tables", provenance)
    written += write_figures(built, material, out / "figures", provenance)
    written += write_data(material, out / "data", provenance)
    document = {"generated_by": provenance.as_dict(), "numbers": built.numbers}
    written.append(
        _text(out / "numbers.json", json.dumps(document, ensure_ascii=False, indent=1) + "\n")
    )
    written.append(
        _text(
            out / "provenance.json",
            json.dumps(provenance.as_dict(), ensure_ascii=False, indent=1) + "\n",
        )
    )
    all_tables = "\n".join(table_markdown(table) for table in built.tables)
    written.append(_text(out / "tables" / "all.md", markdown_header(provenance) + all_tables))
    from eps_cis.services.revision.report import write_report

    written.append(write_report(out, material, built, provenance, settings))
    log(f"outputs: {len(written)} files, {len(built.numbers)} numbers → {out.as_posix()}")


__all__ = [
    "provenance_of",
    "table_latex",
    "table_markdown",
    "write_csv",
    "write_data",
    "write_figures",
    "write_outputs",
    "write_records",
    "write_table",
]
