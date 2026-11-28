"""Tables of the evaluation: R and D as training samples (ADR-028).

One row per dataset and training sample — R, D, every baseline and E₀ — with its size, MAE, RMSE
and R², and for R and D the random subsets of their size: their mean and how many draws are at
least as good. The tables name the analysis (*Training Samples*), so the Excel export puts them on
one sheet.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from eps_cis.core.regression import MEASURES
from eps_cis.export.excel import write_workbook
from eps_cis.export.figures import FigureSpec, draw_evaluation, figure, save
from eps_cis.export.tables import Cell, Table
from eps_cis.export.text import table_csv, table_latex, table_markdown
from eps_cis.notation import DASH
from eps_cis.services.evaluation import Evaluation

SHEET = "Training Samples"
"""The sheet of the evaluation tables."""
SAMPLE_MARKS = {"R": "R", "D": "D", "E₀": "parameter"}
"""The mark of a training sample's row."""


def evaluation_table(evaluations: Sequence[Evaluation], part: str = "cross-validated") -> Table:
    """MAE, RMSE, R² of R, D, the baselines and E₀, with the random draws, for every dataset."""
    rows: list[tuple[Cell, ...]] = []
    marks: list[tuple[str | None, ...]] = []
    draws = evaluations[0].settings.draws if evaluations else 0
    for evaluation in evaluations:
        found = dict(evaluation.parts).get(part)
        if found is None:
            continue
        for name, score in found.samples.items():
            comparison = found.random.get(name)
            line: list[Cell] = [evaluation.dataset, name, found.sizes.get(name, float("nan"))]
            line += [score.as_dict()[measure] for measure in MEASURES]
            if comparison is not None:
                line += [comparison.mean("MAE"), comparison.mean("RMSE"), comparison.mean("R²")]
                line += [comparison.at_least_as_good(measure) for measure in MEASURES]
            else:
                line += [DASH] * 6
            rows.append(tuple(line))
            mark = SAMPLE_MARKS.get(name)
            marks.append((None, mark, mark) + (None,) * (len(line) - 3))
    settings = evaluations[0].settings if evaluations else None
    note = ""
    if settings is not None:
        note = (
            f"k-NN regression with {settings.n_neighbours} neighbour(s), the metric of the run; "
            f"{settings.draws} random subsets per comparison; seed {settings.seed}"
            + (f"; {settings.folds}-fold cross-validation" if part == "cross-validated" else "")
            + ". In-sample, R predicts D and D predicts R; E₀ is predicted leave-one-out."
        )
    return Table(
        f"evaluation_{part.replace('-', '_')}",
        f"R and D as training samples · {part}",
        (
            "Dataset",
            "Training sample",
            "Size",
            "MAE",
            "RMSE",
            "R²",
            "Random mean MAE",
            "Random mean RMSE",
            "Random mean R²",
            f"Random ≥ (MAE, of {draws})",
            f"Random ≥ (RMSE, of {draws})",
            f"Random ≥ (R², of {draws})",
        ),
        tuple(rows),
        tuple(marks),
        sheet=SHEET,
        note=note,
    )


def evaluation_tables(evaluations: Sequence[Evaluation]) -> list[Table]:
    """The in-sample and the cross-validated table."""
    tables = [evaluation_table(evaluations, "in-sample")]
    if any(evaluation.cross is not None for evaluation in evaluations):
        tables.append(evaluation_table(evaluations, "cross-validated"))
    return tables


def evaluation_figure_spec(
    evaluations: Sequence[Evaluation], part: str = "cross-validated", measure: str = "MAE"
) -> FigureSpec:
    """The figure of the evaluation: R, D, the baselines and the random subsets against E₀."""
    return FigureSpec(
        "evaluation",
        lambda ax, kind: draw_evaluation(ax, evaluations, kind, part=part, measure=measure),
        height=max(3.0, 0.4 * len(evaluations) + 1.5),
    )


def write_evaluation(evaluations: Sequence[Evaluation], folder: Path) -> list[Path]:
    """Write the evaluation's tables (CSV, Markdown, LaTeX, Excel) and its figure into ``folder``.

    What ``eps-cis evaluate -o`` and the desktop application's *Save tables…* write; the figure
    shows the cross-validated part when there is one.
    """
    folder.mkdir(parents=True, exist_ok=True)
    tables = evaluation_tables(evaluations)
    written: list[Path] = []
    for table in tables:
        for suffix, text in (
            ("csv", table_csv(table)),
            ("md", table_markdown(table)),
            ("tex", table_latex(table)),
        ):
            path = folder / f"{table.key}.{suffix}"
            path.write_text(text, encoding="utf-8", newline="\n")
            written.append(path)
    written.append(
        write_workbook(tables, folder / "evaluation.xlsx", title="R and D as training samples")
    )
    part = "cross-validated" if evaluations and evaluations[0].cross is not None else "in-sample"
    spec = evaluation_figure_spec(evaluations, part)
    written.append(save(figure(spec), folder / "evaluation.png"))
    return written
