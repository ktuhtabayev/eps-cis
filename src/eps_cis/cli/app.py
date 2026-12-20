r"""The ``eps-cis`` command (ADR-024).

Commands: ``run`` (ε-CIS on a dataset: ε, Step 1, the iterations, R and D, the cases; optionally
saved and exported), ``spheres`` (Steps 1–5 as spheres), ``readings`` (the 16 readings),
``sweep`` (|R| and |D| against the divisor p), ``evaluate`` (R and D as training samples),
``validate`` (the package against the six-object example), ``article`` (every table, figure and
number of the submitted article), ``revision`` (every result of the revision),
``runs`` and ``export`` (saved run folders), ``data`` (the dataset folder), ``config``,
``plugins`` and ``gui``.

The command is a thin layer over the services: it parses options, calls the same runner, analyses
and exporters as the desktop application and prints the same tables (ADR-020). On a terminal the
output is coloured like the reports (R blue, D vermilion, ⚠ lines orange); without a terminal or
with ``NO_COLOR`` it is plain. Exit codes: 0 success, 1 a failed check (validation, dataset
folder), 2 a usage error (an unknown dataset, an invalid configuration, ε ≤ 0).
"""

from __future__ import annotations

import importlib
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Annotated

import typer

from eps_cis import TITLE, __version__
from eps_cis.config import (
    ConfigFormat,
    DatasetConfig,
    EpsCISConfig,
    ExperimentConfig,
    ReadingsConfig,
    config_hash,
    dumps,
    header_lines,
    load_config,
    save_config,
)
from eps_cis.config.presets import project_configs
from eps_cis.core.baselines import BASELINES, SUBMITTED
from eps_cis.core.characteristics import check_p
from eps_cis.core.metrics import METRICS, traits_of
from eps_cis.core.normalizers import NORMALIZERS
from eps_cis.core.readings import Readings
from eps_cis.core.regression import LEGACY_TIE_RULE, MEASURES, TieRule
from eps_cis.data import LOADERS, builtin_datasets
from eps_cis.data.catalog import check_entry, project_catalog
from eps_cis.errors import EpsCISError
from eps_cis.export.tables import (
    MATRIX_LIMIT,
    Table,
    cases_table,
    characteristics_table,
    output_table,
    queue_table,
    readings_table,
    spheres_step1_table,
    sweep_table,
    trace_table,
)
from eps_cis.export.text import shown
from eps_cis.export.theme import hex_rgb, swatch
from eps_cis.log import configure_logging
from eps_cis.notation import object_name, object_order, object_set
from eps_cis.services.experiment import ExperimentResult, dataset_from_config, run_experiment

app = typer.Typer(name="eps-cis", help=TITLE, no_args_is_help=True, add_completion=False)
config_app = typer.Typer(help="Show, write and check configurations.", no_args_is_help=True)
data_app = typer.Typer(help="The dataset folder: list, check, describe.", no_args_is_help=True)
app.add_typer(config_app, name="config")
app.add_typer(data_app, name="data")

TABLE_ROWS = 40
"""Rows of a table printed without --all."""

DatasetArgument = Annotated[
    str | None,
    typer.Argument(
        help="Dataset id (penguins-333), name, builtin:<id> or a file; default: the six objects."
    ),
]
ConfigOption = Annotated[
    Path | None, typer.Option("--config", "-c", help="A configuration file (YAML, TOML, JSON).")
]
POption = Annotated[
    int | None,
    typer.Option(
        "--divisor",
        "-p",
        "-k",
        help="The divisor p of ε = (min y + max y)/p (an integer ≥ 2); -k is its old name.",
    ),
]
ReadingOption = Annotated[
    str | None,
    typer.Option(
        "--reading", "-r", help="The readings A B C T as a code, e.g. 1211 (⚠ when not 1111)."
    ),
]
TargetOption = Annotated[
    str | None,
    typer.Option("--target", "-t", help="The target: a 1-based feature number or a column name."),
]
NoClassOption = Annotated[
    bool,
    typer.Option(
        "--drop-class", help="Drop the file's class column instead of keeping it as a feature."
    ),
]


# ---------------------------------------------------------------------- output


def _utf8() -> None:
    """UTF-8 output on every Windows code page (S₁, ρ, ε, ∅, ⚠)."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors="replace")


def paint(text: str, mark: str | None, *, bold: bool = False) -> str:
    """``text`` in the console colour of ``mark``; plain without a mark or with ``NO_COLOR``."""
    found = swatch(mark)
    if found is None or os.environ.get("NO_COLOR"):
        return text
    return typer.style(text, fg=hex_rgb(found.accent), bold=bold)


def _fail(error: Exception, code: int = 2) -> typer.Exit:
    typer.echo(f"error: {error}", err=True)
    return typer.Exit(code)


def _is_number(text: str) -> bool:
    if text in ("", "—"):
        return True
    try:
        float(text)
    except ValueError:
        return False
    return True


def echo_table(table: Table, *, limit: int | None = TABLE_ROWS, decimals: int = 4) -> None:
    """Print a table with aligned columns (floats rounded; marked cells in their colours)."""
    rows = [[shown(v, decimals) for v in row] for row in table.rows]
    visible = rows if limit is None or len(rows) <= limit else rows[:limit]
    columns = list(table.columns)
    widths = [len(c) for c in columns]
    for row in visible:
        for j, cell in enumerate(row):
            widths[j] = min(max(widths[j], len(cell)), 48)
    numeric = [j > 0 and all(_is_number(row[j]) for row in visible) for j in range(len(columns))]

    def line(cells: Sequence[str], marks: Sequence[str | None], *, bold: bool = False) -> str:
        parts = []
        for j, cell in enumerate(cells):
            text = cell if len(cell) <= widths[j] else cell[: widths[j] - 1] + "…"
            gap = " " * (widths[j] - len(text))
            styled = paint(text, marks[j], bold=bold)
            parts.append(gap + styled if numeric[j] else styled + gap)
        return "  ".join(parts).rstrip()

    typer.echo(table.title)
    typer.echo(line(columns, [table.header_mark(j) for j in range(len(columns))], bold=True))
    typer.echo("  ".join("─" * w for w in widths))
    for r, row in enumerate(visible):
        typer.echo(line(row, [table.mark(r, j) for j in range(len(row))]))
    if len(visible) < len(rows):
        typer.echo(f"… {len(rows) - len(visible)} more rows (--all shows every row)")
    if table.note:
        typer.echo(table.note)
    typer.echo("")


# ---------------------------------------------------------------------- configurations


def _readings(code: str) -> Readings:
    try:
        return Readings.from_code(code)
    except ValueError as error:
        raise _fail(error) from error


def _settings(
    config_path: Path | None,
    *,
    p: int | None = None,
    reading: str | None = None,
    target: str | None = None,
    drop_class: bool = False,
) -> tuple[ExperimentConfig, Path | None]:
    """The configuration of a command: the file (or the defaults) with the options applied."""
    try:
        config = load_config(config_path) if config_path is not None else ExperimentConfig()
        base = config_path.parent if config_path is not None else None
        if p is not None or reading is not None:
            if p is not None:
                check_p(p)
            section = config.eps_cis
            chosen = (
                ReadingsConfig.from_readings(_readings(reading))
                if reading is not None
                else section.readings
            )
            config = config.model_copy(
                update={
                    "eps_cis": EpsCISConfig(
                        p=p if p is not None else section.p,
                        readings=chosen,
                        decrement=section.decrement,
                    )
                }
            )
        if target is not None or drop_class:
            fields = config.dataset.model_dump()
            if target is not None:
                fields["target"] = int(target) if target.isdigit() else target
            if drop_class:
                fields["class_as_feature"] = False
            config = config.model_copy(update={"dataset": DatasetConfig(**fields)})
    except (EpsCISError, ValueError) as error:
        raise _fail(error) from error
    return config, base


def _run(source: str | None, config: ExperimentConfig, base: Path | None) -> ExperimentResult:
    try:
        chosen = (
            config
            if source is None
            else config.model_copy(
                update={"dataset": config.dataset.model_copy(update={"path": source})}
            )
        )
        dataset = dataset_from_config(chosen.dataset, base)
        return run_experiment(chosen, dataset=dataset)
    except EpsCISError as error:
        raise _fail(error) from error


def _echo_header(run: ExperimentResult) -> None:
    """The dataset, the settings and a ⚠ line for every non-literal reading."""
    data = run.dataset
    result = run.result
    typer.echo(
        f"{data.name}  (m = {data.m}, n = {data.n}, {data.dataset_type.value})  ·  "
        f"target {data.target_title}  ·  p = {result.p}, ε = {result.epsilon:g}"
    )
    typer.echo(
        f"readings {result.readings.label}  ·  "
        f"normalizer {run.distances.scaling.normalizer}  ·  metric {run.metric}"
    )
    for note in run.notes:
        typer.echo(paint(f"⚠ not the literal reading — {note.switch}: {note.statement}", "warning"))
    typer.echo("")


def _brief(run: ExperimentResult) -> None:
    result = run.result
    small = run.dataset.m <= MATRIX_LIMIT
    order = (
        object_order(result.characteristics.order)
        if small
        else f"{result.characteristics.order.size} objects"
    )
    typer.echo(f"Step 2 queue order: {order}")
    typer.echo(f"iterations: {len(result.iterations)}")
    r_set = object_set(result.selected) if small else ""
    d_set = object_set(result.reduced) if small else ""
    typer.echo(
        paint(f"R · selected (removed):        {result.selected.size:5d}", "R", bold=True)
        + f"   {r_set}".rstrip()
    )
    typer.echo(
        paint(f"D = E₀ \\ R · reduced sample:   {result.reduced.size:5d}", "D", bold=True)
        + f"   {d_set}".rstrip()
    )
    typer.echo(f"cases: {sum(c.occurs for c in run.cases)} of {len(run.cases)} occur")


# ---------------------------------------------------------------------- commands


@app.callback(invoke_without_command=True)
def root(
    version: Annotated[bool, typer.Option("--version", help="Show the version and exit.")] = False,
    verbose: Annotated[
        int, typer.Option("--verbose", "-v", count=True, help="More log output (-vv: debug).")
    ] = 0,
) -> None:
    """ε-Compactness Instance Selection (ε-CIS) — training-sample selection for regression."""
    _utf8()
    configure_logging({0: "WARNING", 1: "INFO"}.get(verbose, "DEBUG"))
    if version:
        typer.echo(f"eps-cis {__version__}")
        raise typer.Exit


@app.command("run")
def run_command(
    source: DatasetArgument = None,
    config_path: ConfigOption = None,
    p: POption = None,
    reading: ReadingOption = None,
    target: TargetOption = None,
    drop_class: NoClassOption = False,
    brief: Annotated[bool, typer.Option("--brief", help="Only the result in brief.")] = False,
    show_all: Annotated[bool, typer.Option("--all", help="Every row of every table.")] = False,
    save: Annotated[bool, typer.Option("--save", help="Save the run folder (runs/).")] = False,
    export: Annotated[
        str | None,
        typer.Option("--export", help="Export formats: all or csv,json,… (into --output)."),
    ] = None,
    output: Annotated[Path, typer.Option("--output", "-o", help="Folder of the exports.")] = Path(
        "exports"
    )
    / "run",
) -> None:
    """ε-CIS on a dataset: ε, Step 1, the iterations, R and D, the cases."""
    config, base = _settings(
        config_path, p=p, reading=reading, target=target, drop_class=drop_class
    )
    run = _run(source, config, base)
    _echo_header(run)
    limit = None if show_all else TABLE_ROWS
    if not brief:
        echo_table(characteristics_table(run), limit=limit)
        echo_table(queue_table(run), limit=limit)
        echo_table(trace_table(run), limit=limit)
        echo_table(output_table(run), limit=limit)
        echo_table(cases_table(run), limit=None)
    _brief(run)
    if save:
        from eps_cis.services.runs import save_run

        folder = save_run(run)
        typer.echo(f"saved: {folder.as_posix()}")
    if export:
        from eps_cis.export import FORMATS, export_result

        formats = FORMATS if export == "all" else tuple(part.strip() for part in export.split(","))
        try:
            files = export_result(run, output, formats)
        except EpsCISError as error:
            raise _fail(error) from error
        typer.echo(f"exported {len(files)} files to {output.as_posix()}")


def _object(text: str, m: int) -> int:
    digits = text.lstrip("Ss").translate(str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789"))
    if not digits.isdigit() or not 1 <= int(digits) <= m:
        raise _fail(ValueError(f"object {text!r} is not one of S1 … S{m}"))
    return int(digits) - 1


@app.command("spheres")
def spheres(
    source: DatasetArgument = None,
    config_path: ConfigOption = None,
    p: POption = None,
    reading: ReadingOption = None,
    obj: Annotated[
        str | None, typer.Option("--object", "-s", help="One object's sphere (S1 or 1).")
    ] = None,
    iteration: Annotated[
        int | None, typer.Option("--iteration", "-i", help="One iteration as spheres.")
    ] = None,
    figure_path: Annotated[
        Path | None, typer.Option("--figure", "-f", help="Write the figure (PNG, SVG, PDF).")
    ] = None,
) -> None:
    """Steps 1–5 as spheres: every object's sphere, one object or one iteration."""
    from eps_cis.core.hyperspheres import iteration_view, sphere_profiles
    from eps_cis.export.figures import (
        FigureSpec,
        draw_iteration,
        draw_radial,
        draw_strips,
        figure,
        save,
    )

    config, base = _settings(config_path, p=p, reading=reading)
    run = _run(source, config, base)
    _echo_header(run)
    spec: FigureSpec
    if iteration is not None:
        if not 1 <= iteration <= len(run.result.iterations):
            raise _fail(
                ValueError(f"iteration {iteration} is outside 1 … {len(run.result.iterations)}")
            )
        view = iteration_view(run.result, iteration)
        typer.echo(
            f"Iteration {iteration} · Sᵢ = {object_name(view.selected or 0)} · "
            f"L = {object_set(view.members)}"
        )
        for j in range(run.dataset.m):
            typer.echo(
                f"  {object_name(j)}  {view.status(j).value}  {view.counter_text(j)}".rstrip()
            )
        spec = FigureSpec(
            f"iteration-{iteration}",
            lambda ax, kind: draw_iteration(ax, run, iteration, kind),
            width=5.0,
            height=5.0,
        )
    elif obj is not None:
        i = _object(obj, run.dataset.m)
        profile = sphere_profiles(run.result)[i]
        typer.echo(
            f"{object_name(i)}: r = {profile.radius:.4f}, g = {profile.g}; ε-close inside "
            f"{profile.close_inside}, on the sphere {profile.close_on}; ε-far inside "
            f"{profile.far_inside}, on the sphere {profile.far_on}"
        )
        typer.echo(profile.note(object_name(i)))
        spec = FigureSpec(
            f"object-{i + 1}", lambda ax, kind: draw_radial(ax, run, i, kind), width=5.0, height=5.0
        )
    else:
        echo_table(spheres_step1_table(run))
        spec = FigureSpec("strips", lambda ax, kind: draw_strips(ax, run, kind))
    if figure_path is not None:
        save(figure(spec), figure_path)
        typer.echo(f"figure: {figure_path.as_posix()}")


@app.command("readings")
def readings(
    source: DatasetArgument = None, config_path: ConfigOption = None, p: POption = None
) -> None:
    """ε-CIS under all 16 readings A, B, C, T of the open points."""
    from eps_cis.services.analysis import compare_readings

    config, base = _settings(config_path, p=p)
    run = _run(source, config, base)
    _echo_header(run)
    try:
        runs = compare_readings(run.dataset, run.config, distances=run.distances)
    except EpsCISError as error:
        raise _fail(error) from error
    echo_table(readings_table(runs, run.config.readings.code), limit=None)


def _ps(text: str) -> list[int]:
    try:
        if "-" in text or "…" in text:
            first, last = (int(v) for v in text.replace("…", "-").split("-"))
            return list(range(first, last + 1))
        return [int(v) for v in text.split(",")]
    except ValueError as error:
        raise _fail(
            ValueError(f"p values must be a range 2-40 or a list 2,5,10, got {text!r}")
        ) from error


@app.command("sweep")
def sweep(
    source: DatasetArgument = None,
    config_path: ConfigOption = None,
    ps: Annotated[
        str,
        typer.Option(
            "--divisors",
            "-p",
            "-k",
            help="The divisors p: a range 2-40 or a list 2,5,10 (-k is the old name).",
        ),
    ] = "2-40",
    figure_path: Annotated[
        Path | None, typer.Option("--figure", "-f", help="Write the figure of |R|/m against p.")
    ] = None,
) -> None:
    """|R| and |D| against the divisor p under both ε formulas (the example's full dataset run)."""
    from eps_cis.export.figures import FigureSpec, draw_sweep, figure, save
    from eps_cis.services.analysis import p_sweep

    config, base = _settings(config_path)
    run = _run(source, config, base)
    _echo_header(run)
    found = p_sweep(run.dataset, run.config, ps=_ps(ps), distances=run.distances)
    echo_table(sweep_table(found), limit=None)
    if figure_path is not None:
        save(figure(FigureSpec("sweep", lambda ax, kind: draw_sweep(ax, found, kind))), figure_path)
        typer.echo(f"figure: {figure_path.as_posix()}")


@app.command("evaluate")
def evaluate(
    sources: Annotated[
        list[str] | None,
        typer.Argument(help="Datasets (ids, names or files); default: the six-object example."),
    ] = None,
    every_dataset: Annotated[
        bool, typer.Option("--every-dataset", help="Every dataset of the folder.")
    ] = False,
    config_path: ConfigOption = None,
    p: POption = None,
    reading: ReadingOption = None,
    neighbours: Annotated[
        int, typer.Option("--neighbours", "-n", help="k of the k-NN regression.")
    ] = 1,
    tie_rule: Annotated[
        str,
        typer.Option(
            "--tie-rule",
            help="Equal distances in k-NN: average (every object at distance ≤ d_k) or index "
            "(exactly k, the smaller index first; release 0.1.0).",
        ),
    ] = "average",
    folds: Annotated[int, typer.Option("--folds", help="Cross-validation folds (0: none).")] = 10,
    draws: Annotated[int, typer.Option("--draws", help="Random subsets per comparison.")] = 100,
    seed: Annotated[int, typer.Option("--seed", help="The seed of the draws and the folds.")] = 0,
    baselines: Annotated[
        str, typer.Option("--baselines", help="none, all, or names (regenn,regcnn,…).")
    ] = "none",
    output: Annotated[
        Path | None, typer.Option("--output", "-o", help="Write the tables and the figure here.")
    ] = None,
) -> None:
    """R and D as training samples: k-NN regression against random subsets and all objects."""
    from eps_cis.export.evaluation import evaluation_tables
    from eps_cis.services.evaluation import EvaluationSettings
    from eps_cis.services.evaluation import evaluate as evaluate_one

    config, base = _settings(config_path, p=p, reading=reading)
    chosen = (
        ()
        if baselines == "none"
        else tuple(BASELINES.names())
        if baselines == "all"
        else tuple(b.strip() for b in baselines.split(","))
    )
    try:
        rule = TieRule(tie_rule.strip().lower())
    except ValueError as error:
        raise _fail(
            EpsCISError(f"--tie-rule must be average or index, got {tie_rule!r}")
        ) from error
    try:
        settings = EvaluationSettings(neighbours, folds, draws, seed, chosen, rule)
    except EpsCISError as error:
        raise _fail(error) from error
    names: list[str | None] = list(sources or [])
    if every_dataset:
        catalog = project_catalog()
        if catalog is None:
            raise _fail(EpsCISError("no dataset folder here"))
        names = [entry.id for entry in catalog.folder_entries()]
    if not names:
        names = [None]
    evaluations = []
    for name in names:
        run = _run(name, config, base)
        typer.echo(f"evaluating {run.dataset.name} …", err=True)
        try:
            evaluations.append(evaluate_one(settings=settings, run=run))
        except EpsCISError as error:
            raise _fail(error) from error
    for note in (n for e in evaluations for n in e.notes):
        typer.echo(paint(f"⚠ {note}", "warning"))
    for table in evaluation_tables(evaluations):
        echo_table(table, limit=None, decimals=3)
    if output is not None:
        _write_evaluation(evaluations, output)


def _write_evaluation(evaluations: Sequence[object], output: Path) -> None:
    from eps_cis.export.evaluation import write_evaluation
    from eps_cis.services.evaluation import Evaluation

    write_evaluation([e for e in evaluations if isinstance(e, Evaluation)], output)
    typer.echo(f"written to {output.as_posix()}")


@app.command("validate")
def validate(
    example: Annotated[
        Path | None,
        typer.Option(
            "--example", "-e", help="The six-object example (default: resources/Experiments/)."
        ),
    ] = None,
    failures: Annotated[int, typer.Option(help="How many failed checks to list.")] = 20,
) -> None:
    """Compare the package with every computed sheet of the six-object example (tolerance 1e-9)."""
    from eps_cis.services.validation import find_example, validate_example

    path = example or find_example()
    if path is None:
        raise _fail(EpsCISError("the six-object example is not found; give it with --example"))
    try:
        report = validate_example(path)
    except EpsCISError as error:
        raise _fail(error) from error
    typer.echo(f"Example: {path.name}")
    width = max(len(sheet) for sheet, _, _ in report.sheets())
    for sheet, total, failed in report.sheets():
        mark = paint("✓", "yes") if failed == 0 else paint("✗", "no")
        typer.echo(f"  {mark} {sheet:<{width}}  {total:>6,} checks  {failed:>4} failed")
    for check in report.failures[:failures]:
        typer.echo(
            f"  ✗ {check.sheet}!{check.cell}: expected {check.expected!r}, "
            f"example {check.actual!r} {check.note}".rstrip()
        )
    typer.echo(paint(report.summary, "yes" if report.passed else "no", bold=True))
    raise typer.Exit(0 if report.passed else 1)


@app.command("article")
def article(
    output: Annotated[
        Path, typer.Option("--output", "-o", help="The folder of the material.")
    ] = Path("exports") / "article",
    datasets: Annotated[
        str | None, typer.Option("--datasets", help="Only these dataset ids (comma-separated).")
    ] = None,
    draws: Annotated[int, typer.Option("--draws", help="Random subsets per comparison.")] = 100,
) -> None:
    """Every table, figure and number of the article into exports/article/ (ADR-029)."""
    from eps_cis.services.article import ArticleSettings, build_article
    from eps_cis.services.evaluation import EvaluationSettings

    settings = ArticleSettings(
        EvaluationSettings(draws=draws, baselines=SUBMITTED, tie_rule=LEGACY_TIE_RULE),
        tuple(d.strip() for d in datasets.split(",")) if datasets else (),
    )
    try:
        material = build_article(
            output, settings=settings, progress=lambda text: typer.echo(f"· {text}", err=True)
        )
    except EpsCISError as error:
        raise _fail(error) from error
    tables = sum(a.kind == "table" for a in material.artefacts)
    figures = sum(a.kind == "figure" for a in material.artefacts)
    typer.echo(
        f"{tables} tables, {figures} figures, {len(material.numbers)} numbers → {output.as_posix()}"
    )


def _seeds(text: str) -> list[int]:
    """``0-9`` or ``0,3,5`` → the seeds."""
    found: list[int] = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        low, _, high = part.partition("-")
        if not low.isdigit() or (high and not high.isdigit()):
            raise typer.BadParameter(f"seeds are integers or ranges (0-9), got {part!r}")
        found.extend(range(int(low), int(high or low) + 1))
    if not found:
        raise typer.BadParameter("no seeds")
    return sorted(set(found))


@app.command("revision")
def revision(
    output: Annotated[
        Path, typer.Option("--output", "-o", help="The folder of the revision's material.")
    ] = Path("exports") / "revision",
    stages: Annotated[
        str, typer.Option("--stages", help="Stages of the grid: all or main,no-class,decrement.")
    ] = "all",
    datasets: Annotated[
        str | None, typer.Option("--datasets", help="Only these dataset ids (comma-separated).")
    ] = None,
    seeds: Annotated[str, typer.Option("--seeds", help="Seeds: 0-9 or 0,3,5.")] = "0-9",
    workers: Annotated[
        int | None, typer.Option("--workers", "-j", help="Worker processes (cores − 1).")
    ] = None,
    parts: Annotated[str, typer.Option("--parts", help="all or grid,timing,outputs.")] = "all",
) -> None:
    """The revision's experiments into exports/revision/ (resumable; ADR-035)."""
    from eps_cis.services.revision.driver import RevisionSettings, run_revision

    try:
        settings = RevisionSettings(
            output=output,
            stages=stages,
            datasets=tuple(d.strip() for d in datasets.split(",")) if datasets else (),
            seeds=tuple(_seeds(seeds)),
            workers=workers,
            parts=parts,
            command=" ".join(["eps-cis", *sys.argv[1:]]),
        )
        run_revision(settings, progress=lambda text: typer.echo(f"· {text}", err=True))
    except (EpsCISError, ValueError) as error:
        raise _fail(error) from error


@app.command("revision2")
def revision2(
    output: Annotated[
        Path, typer.Option("--output", "-o", help="The folder of the second round's material.")
    ] = Path("exports") / "revision2",
    source: Annotated[
        Path, typer.Option("--source", help="The folder of round 1 (read, never written).")
    ] = Path("exports") / "revision",
    datasets: Annotated[
        str | None, typer.Option("--datasets", help="Only these dataset ids (comma-separated).")
    ] = None,
    seeds: Annotated[str, typer.Option("--seeds", help="Seeds: 0-9 or 0,3,5.")] = "0-9",
    workers: Annotated[int, typer.Option("--workers", "-j", help="Worker processes.")] = 4,
    parts: Annotated[
        str, typer.Option("--parts", help="all or replay,theory,memory,outputs.")
    ] = "all",
) -> None:
    """The second round's analyses into exports/revision2/ (resumable; ADR-040)."""
    from eps_cis.services.revision2.driver import Revision2Settings, run_revision2

    try:
        settings = Revision2Settings(
            output=output,
            source=source,
            datasets=tuple(d.strip() for d in datasets.split(",")) if datasets else (),
            seeds=tuple(_seeds(seeds)),
            workers=workers,
            parts=parts,
            command=" ".join(["eps-cis", *sys.argv[1:]]),
        )
        run_revision2(settings, progress=lambda text: typer.echo(f"· {text}", err=True))
    except (EpsCISError, ValueError) as error:
        raise _fail(error) from error


@app.command("runs")
def runs(
    runs_dir: Annotated[Path, typer.Option("--runs-dir", help="The folder of the runs.")] = Path(
        "runs"
    ),
) -> None:
    """The saved run folders, newest first."""
    from eps_cis.services.runs import list_runs

    found = list_runs(runs_dir)
    if not found:
        typer.echo(f"no runs in {runs_dir.as_posix()}")
        return
    for info in found:
        typer.echo(
            f"{info.folder.name}  {info.dataset}  p = {info.p}  {info.reading}  "
            f"|R| = {info.selected}  |D| = {info.reduced}  iterations {info.iterations}"
        )


@app.command("export")
def export_run(
    folder: Annotated[Path, typer.Argument(help="A run folder (runs/<…>).")],
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Where to export (default: the run folder/export)."),
    ] = None,
    formats: Annotated[
        str,
        typer.Option(
            "--formats", help="all or csv,json,markdown,latex,xlsx,figures,html,datasets."
        ),
    ] = "all",
) -> None:
    """Repeat a saved run, check that it gives the stored R and D, and export it."""
    from eps_cis.export import FORMATS, export_result
    from eps_cis.services.runs import load_run

    try:
        run = load_run(folder)
        chosen = FORMATS if formats == "all" else tuple(f.strip() for f in formats.split(","))
        files = export_result(run, output or folder / "export", chosen)
    except EpsCISError as error:
        raise _fail(error, 1) from error
    typer.echo(f"exported {len(files)} files to {(output or folder / 'export').as_posix()}")


@app.command("gui")
def gui() -> None:
    """Start the desktop application (needs the extra [gui])."""
    try:
        module = importlib.import_module("eps_cis.gui.app")
    except ImportError as error:  # pragma: no cover - depends on the installation
        message = f"the desktop application needs PySide6: pip install eps-cis[gui] ({error})"
        raise _fail(EpsCISError(message)) from error
    raise typer.Exit(module.main([]))  # pragma: no cover - opens a window


@app.command("plugins")
def plugins() -> None:
    """The normalizers, metrics, loaders, exporters, baselines and built-in datasets."""
    from eps_cis.export import EXPORTERS

    typer.echo("Normalizers (Step 0):")
    for normalizer in NORMALIZERS:
        typer.echo(f"  {normalizer.name:<20} {normalizer.summary}")
    typer.echo("Metrics (Step 0; auto: Zhuravlev / Euclidean / Hamming by dataset type):")
    for metric in METRICS:
        typer.echo(f"  {metric.name:<20} [{traits_of(metric.obj).domain}] {metric.summary}")
    typer.echo("Dataset formats: " + ", ".join(LOADERS))
    typer.echo("Export formats:  " + ", ".join(EXPORTERS.names()))
    typer.echo("Baselines:       " + (", ".join(BASELINES.names()) or "none"))
    typer.echo("Built-in datasets: " + ", ".join(d.id for d in builtin_datasets()))


# ---------------------------------------------------------------------- data


@data_app.command("list")
def data_list() -> None:
    """The datasets of the folder by type, with their targets."""
    from eps_cis.services.datasets import folder_summaries

    rows = folder_summaries()
    if not rows:
        typer.echo(
            "no dataset folder here; the built-in datasets: "
            + ", ".join(d.id for d in builtin_datasets())
        )
        return
    for row in rows:
        typer.echo(
            f"{row.id:<28} {row.name:<40} m = {row.m:<5} n = {row.n:<4} "
            f"y = {row.target}  [{row.kind}, {row.metric}]"
        )


@data_app.command("check")
def data_check() -> None:
    """Check the folder: same data in both files, names, types, targets, the conventions."""
    catalog = project_catalog()
    if catalog is None:
        raise _fail(EpsCISError("no dataset folder here"))
    failed = 0
    for entry in catalog:
        result = check_entry(entry)
        if result.passed:
            typer.echo(f"{paint('✓', 'yes')} {entry.label}")
        else:
            failed += 1
            for problem in result.problems:
                typer.echo(f"{paint('✗', 'no')} {problem}")
    typer.echo(f"{len(catalog) - failed} of {len(catalog)} datasets pass")
    raise typer.Exit(0 if failed == 0 else 1)


@data_app.command("info")
def data_info(
    source: DatasetArgument = None, target: TargetOption = None, drop_class: NoClassOption = False
) -> None:
    """A dataset as the regression set-up sees it."""
    from eps_cis.services.datasets import summarize

    config, base = _settings(None, target=target, drop_class=drop_class)
    run_config = (
        config
        if source is None
        else config.model_copy(
            update={"dataset": config.dataset.model_copy(update={"path": source})}
        )
    )
    try:
        data = dataset_from_config(run_config.dataset, base)
    except EpsCISError as error:
        raise _fail(error) from error
    row = summarize(data)
    typer.echo(f"{row.name}  ({data.source})")
    typer.echo(
        f"objects m = {row.m}, features n = {row.n} "
        f"(|I| = {row.quantitative}, |J| = {row.nominal}), {row.kind}"
    )
    typer.echo(f"target y: {row.target}, {row.y_range}, mean {row.y_mean:g}")
    typer.echo(f"metric (auto): {row.metric}")
    typer.echo("features: " + ", ".join(data.feature_title(j) for j in range(data.n)))


# ---------------------------------------------------------------------- config


@config_app.command("show")
def config_show(
    config_path: Annotated[
        Path | None, typer.Argument(help="A configuration file; default: the defaults.")
    ] = None,
) -> None:
    """Print a configuration (the defaults without a file) with its header and hash."""
    config, _ = _settings(config_path)
    typer.echo(dumps(config), nl=False)
    typer.echo(f"# hash {config_hash(config)}")


@config_app.command("init")
def config_init(
    folder: Annotated[
        Path, typer.Argument(help="Where to write the project's configurations.")
    ] = Path("configs"),
    overwrite: Annotated[bool, typer.Option("--overwrite", help="Replace existing files.")] = False,
) -> None:
    """Write configs/default.yaml (the six-object example) and configs/penguins-333.yaml."""
    for name, config in project_configs().items():
        try:
            path = save_config(config, folder / name, overwrite=overwrite)
        except EpsCISError as error:
            raise _fail(error) from error
        typer.echo(f"written: {path.as_posix()}")


@config_app.command("check")
def config_check(
    config_path: Annotated[Path, typer.Argument(help="A configuration file.")],
) -> None:
    """Check a configuration and the dataset it names; flag every non-literal reading."""
    config, base = _settings(config_path)
    for line in header_lines(config):
        typer.echo(paint(line, "warning") if line.startswith("⚠") else line)
    try:
        data = dataset_from_config(config.dataset, base)
    except EpsCISError as error:
        raise _fail(error, 1) from error
    typer.echo(f"dataset: {data.name} (m = {data.m}, n = {data.n}, target {data.target_name})")
    typer.echo(
        f"format {ConfigFormat(config_path.suffix.lstrip('.').replace('yml', 'yaml')).value}"
        f" · hash {config_hash(config)[:12]}"
    )


def main() -> None:
    """Entry point of the ``eps-cis`` script."""
    app()


__all__ = ["MEASURES", "app", "echo_table", "main", "paint"]
