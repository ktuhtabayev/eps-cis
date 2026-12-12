"""Figures of a run — drawn on axes the caller provides, so the GUI shows the exports' drawings.

Every ``draw_*`` function draws one figure on a matplotlib :class:`~matplotlib.axes.Axes`;
:func:`figure` makes a figure of one of them in the report style or the publication style
(ADR-020, ADR-021, ADR-029). Colours follow :mod:`eps_cis.export.theme`: R blue squares, D
vermilion circles, ε-close green circles, ε-far purple triangles, L gold — no meaning rests on
colour alone. The publication style has no titles (captions belong to the article), 8–9 pt type
and the widths of a one-column (3.5 in) and a two-column (7.16 in) journal layout.
"""

from __future__ import annotations

import io
from collections.abc import Callable, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.layout_engine import ConstrainedLayoutEngine
from matplotlib.lines import Line2D
from matplotlib.patches import Circle
from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator, NullLocator

from eps_cis.core.hyperspheres import (
    epsilon_windows,
    iteration_diagram,
    radial_diagram,
    strips,
)
from eps_cis.core.regression import MEASURES
from eps_cis.export.theme import (
    BLOCKED_ACCENT,
    CLOSE_ACCENT,
    D_ACCENT,
    FAR_ACCENT,
    GRID,
    INK,
    INK_SECONDARY,
    L_ACCENT,
    MUTED,
    R_ACCENT,
    SERIES,
    SURFACE,
)
from eps_cis.notation import fixed, object_name
from eps_cis.services.analysis import ReadingRun, Sweep
from eps_cis.services.evaluation import Evaluation
from eps_cis.services.experiment import ExperimentResult

Style = Literal["report", "publication"]
"""The report style (titles, screen sizes) or the publication style (no titles, 8–9 pt)."""
ONE_COLUMN = 3.5
"""Width of a one-column figure, inches."""
TWO_COLUMN = 7.16
"""Width of a two-column figure, inches."""
LABEL_LIMIT = 60
"""Object labels are drawn on samples up to 60 objects."""


@contextmanager
def style(kind: Style = "report") -> Any:
    """The rc settings of a figure style."""
    base: dict[str, Any] = {
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK_SECONDARY,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": INK_SECONDARY,
        "ytick.color": INK_SECONDARY,
        "text.color": INK,
        "legend.frameon": False,
        "svg.hashsalt": "eps-cis",
        "svg.fonttype": "path",
        "pdf.fonttype": 42,
        "font.family": "DejaVu Sans",
    }
    if kind == "publication":
        base |= {
            "font.size": 8,
            "axes.labelsize": 8,
            "axes.titlesize": 9,
            "legend.fontsize": 7,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "lines.linewidth": 1.2,
            "lines.markersize": 5,
        }
    else:
        base |= {"font.size": 10, "axes.titlesize": 11, "legend.fontsize": 9}
    with plt.rc_context(cast(Any, base)):
        yield


def _title(ax: Axes, text: str, kind: Style) -> None:
    if kind == "report":
        ax.set_title(text, loc="left", color=INK)


def _legend(ax: Axes, handles: Sequence[Any]) -> None:
    """The legend above the plot, where it covers nothing (inside it, when the layout is fixed)."""
    fig = ax.figure
    if isinstance(fig, Figure) and isinstance(fig.get_layout_engine(), ConstrainedLayoutEngine):
        fig.legend(handles=list(handles), loc="outside upper center", ncol=2, fontsize="small")
    else:
        ax.legend(handles=list(handles), loc="best", fontsize="small")


def _labels(run: ExperimentResult) -> bool:
    return run.dataset.m <= LABEL_LIMIT


SET_STYLE = {
    "R": {"color": R_ACCENT, "marker": "s", "label": "R · selected (removed)"},
    "D": {"color": D_ACCENT, "marker": "o", "label": "D = E₀ \\ R · reduced sample"},
}
"""Marker, colour and label of the two sets."""


# ---------------------------------------------------------------------- the run


def draw_map(ax: Axes, run: ExperimentResult, kind: Style = "report") -> None:
    """The 2-D map (classical MDS of ρ, y increasing along both axes) with R and D."""
    xy = run.map.coordinates
    selected = ~run.result.final.in_d
    for name, mask in (("R", selected), ("D", ~selected)):
        spec = SET_STYLE[name]
        ax.scatter(
            xy[mask, 0],
            xy[mask, 1],
            s=36 if run.dataset.m <= LABEL_LIMIT else 12,
            marker=spec["marker"],
            color=spec["color"],
            edgecolor=SURFACE,
            linewidth=0.8,
            label=f"{spec['label']} ({int(mask.sum())})",
            zorder=3,
        )
    if _labels(run):
        unit = run.dataset.target_unit
        for i, (x, y) in enumerate(xy):
            ax.annotate(
                f"{object_name(i)} {fixed(run.dataset.y[i], 0)}{(' ' + unit) if unit else ''}",
                (x, y),
                textcoords="offset points",
                xytext=(5, 5),
                fontsize="small",
                color=INK,
            )
    ax.set_xlabel("MDS axis 1")
    ax.set_ylabel("MDS axis 2")
    ax.legend(loc="best")
    _title(ax, f"2-D map of {run.dataset.name}\n{run.map.note}", kind)


def draw_radii(ax: Axes, run: ExperimentResult, kind: Style = "report") -> None:
    """r(Sᵢ) of every object in the Step 2 order (objects with r = 0 last), by final set."""
    c = run.result.characteristics
    order = list(np.argsort(c.positions, kind="stable"))
    selected = ~run.result.final.in_d
    colours = [R_ACCENT if selected[i] else D_ACCENT for i in order]
    ax.bar(range(len(order)), [c.r[i] for i in order], color=colours, width=0.8)
    if _labels(run):
        ax.set_xticks(range(len(order)), [object_name(i) for i in order])
    ax.set_xlabel("objects in the Step 2 order (r ↑)")
    ax.set_ylabel("r(Sᵢ)")
    handles = [
        Line2D(
            [],
            [],
            color=SET_STYLE[n]["color"],
            marker="s",
            linestyle="",
            label=SET_STYLE[n]["label"],
        )
        for n in ("R", "D")
    ]
    ax.legend(handles=handles, loc="upper left")
    _title(ax, f"Step 1 · radius of compactness r(Sᵢ) (ε = {fixed(c.epsilon, 2)})", kind)


def draw_sizes(ax: Axes, run: ExperimentResult, kind: Style = "report") -> None:
    """|D| and |R| after every iteration (iteration 0 = Step 1)."""
    history = run.result.membership_history
    t = np.arange(history.shape[0])
    in_d = history.sum(axis=1)
    ax.step(t, in_d, where="post", color=D_ACCENT, label="|D| (working set)")
    ax.step(t, run.dataset.m - in_d, where="post", color=R_ACCENT, label="|R|")
    ax.set_xlabel("iteration t")
    ax.set_ylabel("objects")
    ax.legend(loc="center right")
    _title(ax, "Steps 2–6 · the sizes of D and R", kind)


def draw_radial(ax: Axes, run: ExperimentResult, i: int, kind: Style = "report") -> None:
    """Step 1 as a sphere: the neighbours of Sᵢ at their true distance ρ/ρ_max (ADR-022)."""
    diagram = radial_diagram(run.result, i, run.dataset.target_unit)
    angle = np.linspace(0, 2 * np.pi, 200)
    ax.plot(np.cos(angle), np.sin(angle), color=GRID, linewidth=0.8)
    radius = float(np.hypot(diagram.sphere_x[0], diagram.sphere_y[0]))
    ax.add_patch(Circle((0, 0), radius, fill=False, color=CLOSE_ACCENT, linewidth=1.5))
    ax.plot([], [], color=CLOSE_ACCENT, linewidth=1.5, label="sphere (Sᵢ, r(Sᵢ))")
    close = diagram.close
    far = diagram.far
    ax.scatter(
        diagram.x[close],
        diagram.y[close],
        color=CLOSE_ACCENT,
        marker="o",
        s=36,
        label="ε-close in y",
        zorder=3,
    )
    ax.scatter(
        diagram.x[far],
        diagram.y[far],
        color=FAR_ACCENT,
        marker="^",
        s=40,
        label="ε-far in y",
        zorder=3,
    )
    ax.scatter([0], [0], color=INK, marker="*", s=90, label=object_name(i), zorder=4)
    if _labels(run):
        for j, label in enumerate(diagram.labels):
            if j != i:
                ax.annotate(
                    label,
                    (diagram.x[j], diagram.y[j]),
                    textcoords="offset points",
                    xytext=(4, 4),
                    fontsize="x-small",
                )
    ax.set_aspect("equal")
    ax.set_xlim(-1.15, 1.15)
    ax.set_ylim(-1.15, 1.15)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.legend(loc="lower right", fontsize="x-small")
    _title(ax, diagram.caption, kind)


def draw_strips(ax: Axes, run: ExperimentResult, kind: Style = "report") -> None:
    """Step 1 as strips: every centre in the Step 2 order, its neighbours at x = ρ."""
    found = strips(run.result)
    for strip in found:
        level = strip.level
        others = np.arange(strip.distances.size) != strip.centre
        close = strip.close & others
        far = ~strip.close & others
        ax.scatter(
            strip.distances[close],
            np.full(close.sum(), level),
            color=CLOSE_ACCENT,
            marker="o",
            s=18,
            zorder=3,
        )
        ax.scatter(
            strip.distances[far],
            np.full(far.sum(), level),
            color=FAR_ACCENT,
            marker="^",
            s=20,
            zorder=3,
        )
        ax.plot([strip.radius, strip.radius], list(strip.tick), color=INK, linewidth=1.2)
        ax.scatter([0], [level], color=INK, marker="*", s=40, zorder=4)
    if _labels(run):
        ax.set_yticks([s.level for s in found], [s.label for s in found])
    ax.set_xlabel("ρ(Sᵢ, Sⱼ) — the tick is r(Sᵢ)")
    handles = [
        Line2D([], [], color=CLOSE_ACCENT, marker="o", linestyle="", label="ε-close in y"),
        Line2D([], [], color=FAR_ACCENT, marker="^", linestyle="", label="ε-far in y"),
        Line2D([], [], color=INK, linestyle="-", label="r(Sᵢ)"),
    ]
    ax.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, fontsize="small"
    )
    _title(ax, "Step 1 · neighbourhood strips in the Step 2 order", kind)


def draw_windows(ax: Axes, run: ExperimentResult, kind: Style = "report") -> None:
    """ε and the target: every object's ε-window [y − ε, y + ε]."""
    windows = epsilon_windows(run.result)
    selected = ~run.result.final.in_d
    for window in windows:
        colour = R_ACCENT if selected[window.index] else D_ACCENT
        ax.plot(
            [window.low, window.high],
            [window.row, window.row],
            color=colour,
            linewidth=2.5,
            solid_capstyle="butt",
        )
        ax.scatter([window.y], [window.row], color=INK, s=12, zorder=3)
    if _labels(run):
        ax.set_yticks([w.row for w in windows], [w.label for w in windows])
    unit = run.dataset.target_unit
    ax.set_xlabel(f"y ({unit})" if unit else "y")
    handles = [
        Line2D([], [], color=SET_STYLE[n]["color"], linewidth=2.5, label=SET_STYLE[n]["label"])
        for n in ("R", "D")
    ]
    ax.legend(handles=handles, loc="lower right", fontsize="small")
    _title(ax, f"ε = {fixed(run.result.epsilon, 2)}: the ε-window of every object", kind)


def draw_iteration(ax: Axes, run: ExperimentResult, t: int, kind: Style = "report") -> None:
    """Iteration t: Sᵢ at the centre, every Sⱼ at ρ(Sⱼ, Sᵢ), its sphere of radius |r(Sⱼ)|."""
    diagram = iteration_diagram(run.result, t)
    circle_styles: dict[str, dict[str, Any]] = {
        "L": {"color": L_ACCENT, "linestyle": "-", "linewidth": 1.6},
        "D": {"color": MUTED, "linestyle": "--", "linewidth": 0.9},
        "blocked": {"color": BLOCKED_ACCENT, "linestyle": ":", "linewidth": 1.1},
    }
    point_styles: dict[str, dict[str, Any]] = {
        "L": {"color": L_ACCENT, "marker": "o"},
        "D": {"color": MUTED, "marker": "o"},
        "blocked": {"color": BLOCKED_ACCENT, "marker": "o"},
        "R": {"color": R_ACCENT, "marker": "x"},
    }
    for j in range(run.dataset.m):
        circle = diagram.circle_kind(j)
        if circle is not None:
            centre = (float(diagram.x[j]), float(diagram.y[j]))
            ax.add_patch(
                Circle(centre, float(diagram.radii[j]), fill=False, **circle_styles[circle])
            )
        point = diagram.point_kind(j)
        if diagram.is_selected(j):
            ax.scatter([diagram.x[j]], [diagram.y[j]], color=INK, marker="*", s=90, zorder=4)
        elif point is not None:
            ax.scatter([diagram.x[j]], [diagram.y[j]], s=30, zorder=3, **point_styles[point])
        if _labels(run) and diagram.labels[j]:
            ax.annotate(
                diagram.labels[j],
                (diagram.x[j], diagram.y[j]),
                textcoords="offset points",
                xytext=(4, 4),
                fontsize="x-small",
            )
    ax.set_aspect("equal")
    ax.set_xlim(-1.15, 1.15)
    ax.set_ylim(-1.15, 1.15)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    handles = [
        Line2D([], [], color=L_ACCENT, linestyle="-", label="sphere holds Sᵢ (in L)"),
        Line2D([], [], color=MUTED, linestyle="--", label="in D, does not hold Sᵢ"),
        Line2D([], [], color=BLOCKED_ACCENT, linestyle=":", label="blocked (r < 0)"),
        Line2D([], [], color=R_ACCENT, marker="x", linestyle="", label="already in R"),
    ]
    ax.legend(handles=handles, loc="lower right", fontsize="x-small")
    _title(ax, f"Iteration {t} · {diagram.status_line}", kind)


# ---------------------------------------------------------------------- analyses


def draw_readings(ax: Axes, runs: Sequence[ReadingRun], kind: Style = "report") -> None:
    """|R| and |D| under every reading."""
    codes = [run.code for run in runs]
    selected = [run.result.selected.size for run in runs]
    reduced = [run.result.reduced.size for run in runs]
    x = np.arange(len(runs))
    for values, bottom, colour, label in (
        (selected, None, R_ACCENT, "|R| · selected (removed)"),
        (reduced, selected, D_ACCENT, "|D| · reduced sample"),
    ):  # stacked, a surface line between the parts
        ax.bar(x, values, 0.7, bottom, color=colour, label=label, edgecolor=SURFACE, linewidth=1.0)
    ax.set_xticks(x, codes, rotation=90 if len(codes) > 8 else 0)
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_xlabel("reading A B C T (1111 = literal)")
    ax.set_ylabel("objects (|R| + |D| = m)")
    _legend(ax, ax.get_legend_handles_labels()[0])
    _title(ax, "The readings of the open points", kind)


def draw_sweep(ax: Axes, sweep: Sweep, kind: Style = "report", *, share: bool = True) -> None:
    """|R| (or |R|/m) against the divisor p under both ε formulas."""
    for formula, colour, marker, label in (
        ("sum", R_ACCENT, "o", "ε = (min y + max y)/p (literal, A = 1)"),
        ("range", SERIES[2], "s", "ε = (max y − min y)/p (A = 2)"),
    ):
        rows = [row for row in sweep.of(formula) if not row.undefined]
        ps = [row.p for row in rows]
        values = [row.share if share else row.selected for row in rows]
        ax.plot(ps, values, color=colour, marker=marker, markersize=3, label=label)
    ax.set_xlabel("p")
    ax.set_ylabel("|R| / m" if share else "|R|")
    ax.legend(loc="best")
    _title(ax, f"The sweep over p · {sweep.dataset}", kind)


RATIO_TICKS = (0.5, 0.67, 0.8, 1.0, 1.25, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0)
"""Tick values of a ratio axis (log scale)."""


def _ratio_axis(ax: Axes, values: Sequence[float]) -> None:
    """A log-scaled axis of ratios with plain ticks around the values."""
    finite = [v for v in values if np.isfinite(v) and v > 0]
    lo, hi = (min(finite), max(finite)) if finite else (1.0, 1.0)
    lo, hi = min(lo, 1.0) / 1.08, max(hi, 1.0) * 1.08
    ax.set_xscale("log")
    ax.set_xlim(lo, hi)
    gap = np.log(hi / lo) / 7  # at most about seven ticks, never crowded
    ticks: list[float] = []
    for value in sorted(RATIO_TICKS, key=lambda v: (v != 1.0, v)):  # 1 first: always shown
        if lo <= value <= hi and all(abs(np.log(value / kept)) >= gap for kept in ticks):
            ticks.append(value)
    ax.xaxis.set_major_locator(FixedLocator(sorted(ticks)))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_locator(NullLocator())


def _short(name: str) -> str:
    """A dataset's name without its shape: 'Penguins (333, 6, 3)' → 'Penguins'."""
    return name.split(" (", 1)[0]


def draw_evaluation(
    ax: Axes,
    evaluations: Sequence[Evaluation],
    kind: Style = "report",
    *,
    part: str = "cross-validated",
    measure: str = "MAE",
) -> None:
    """Every dataset: the measure of R, D, the baselines and the random draws, relative to E₀.

    One row per dataset on a log axis of the ratio to E₀ (1 = as good as all objects): R and D
    with the 5–95 % band of random subsets of their sizes, and the baselines as one series — a
    tick per method on the line of their range (their names are in the evaluation's tables).
    """
    if measure not in MEASURES:
        raise ValueError(f"unknown measure {measure!r}")
    names = [_short(e.dataset) if kind == "publication" else e.dataset for e in evaluations]
    shown: list[float] = []
    baselines = bool(evaluations and evaluations[0].settings.baselines)
    for row, evaluation in enumerate(evaluations):
        found = dict(evaluation.parts).get(part)
        if found is None:
            continue
        base = found.samples["E₀"].as_dict()[measure]
        for offset, name in ((-0.18, "R"), (0.18, "D")):
            draws = found.random[name].values(measure) / base
            draws = draws[np.isfinite(draws)]
            if draws.size:
                lo, hi = np.percentile(draws, [5, 95])
                ax.plot(
                    [lo, hi],
                    [row + offset, row + offset],
                    color=MUTED,
                    linewidth=3.5,
                    solid_capstyle="butt",
                    zorder=1,
                )
                shown += [float(lo), float(hi)]
            value = found.samples[name].as_dict()[measure] / base
            spec = SET_STYLE[name]
            ax.scatter(
                [value],
                [row + offset],
                color=spec["color"],
                marker=spec["marker"],
                s=20,
                zorder=3,
                edgecolors=SURFACE,
                linewidths=0.6,
            )
            shown.append(value)
        values = [
            found.samples[name].as_dict()[measure] / base
            for name in evaluation.settings.baselines
            if name in found.samples
        ]
        if values:
            ax.plot([min(values), max(values)], [row, row], color=INK, linewidth=0.7, zorder=2)
            ax.scatter(values, [row] * len(values), color=INK, marker="|", s=30, linewidths=0.9)
            shown += values
    ax.axvline(1.0, color=INK_SECONDARY, linewidth=0.8, zorder=0)
    _ratio_axis(ax, shown)
    ax.set_yticks(range(len(names)), names)
    ax.set_ylim(len(names) - 0.5, -0.5)
    detail = f"{part}, log scale" if kind == "report" else "log scale"
    ax.set_xlabel(f"{measure} relative to E₀ ({detail})")
    handles = [
        Line2D([], [], color=R_ACCENT, marker="s", linestyle="", label="R as training sample"),
        Line2D([], [], color=D_ACCENT, marker="o", linestyle="", label="D as training sample"),
        Line2D([], [], color=MUTED, linewidth=3.5, label="random subsets of the size, 5–95 %"),
    ]
    if baselines:
        count = len(evaluations[0].settings.baselines)
        handles.append(
            Line2D([], [], color=INK, marker="|", linewidth=0.7, label=f"{count} baselines")
        )
    _legend(ax, handles)
    _title(ax, f"{measure} relative to all objects", kind)


# ---------------------------------------------------------------------- figures and files


@dataclass(frozen=True)
class FigureSpec:
    """A figure: its file stem, size and drawing."""

    key: str
    draw: Callable[[Axes, Style], None]
    width: float = ONE_COLUMN * 1.6
    height: float = 4.0


def figure(
    spec: FigureSpec,
    kind: Style = "report",
    *,
    width: float | None = None,
    height: float | None = None,
) -> Figure:
    """A matplotlib figure of one drawing.

    Figures are made outside pyplot: nothing keeps them alive once the caller lets go, and drawing
    on a worker thread never touches a window system.
    """
    with style(kind):
        fig = Figure(figsize=(width or spec.width, height or spec.height), layout="constrained")
        ax = fig.add_subplot()
        spec.draw(ax, kind)
    return fig


def save(fig: Figure, path: Path, *, dpi: int = 150) -> Path:
    """Write a figure (PNG, SVG or PDF from the suffix) without creation dates."""
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata: dict[str, Any] = {}
    suffix = path.suffix.lower()
    if suffix == ".svg":
        metadata = {"Date": None, "Creator": "eps-cis"}
    elif suffix == ".pdf":
        metadata = {
            "CreationDate": None,
            "ModDate": None,
            "Creator": "eps-cis",
            "Producer": "eps-cis",
        }
    elif suffix == ".png":
        metadata = {"Software": "eps-cis"}
    fig.savefig(path, dpi=dpi, metadata=metadata, facecolor=SURFACE)
    return path


def _radial(run: ExperimentResult, i: int) -> Callable[[Axes, Style], None]:
    return lambda ax, kind: draw_radial(ax, run, i, kind)


def _iteration(run: ExperimentResult, t: int) -> Callable[[Axes, Style], None]:
    return lambda ax, kind: draw_iteration(ax, run, t, kind)


def run_figures(run: ExperimentResult) -> list[FigureSpec]:
    """The figures of a run: the map, r, the sizes, ε-windows, strips, spheres and iterations."""
    specs = [
        FigureSpec("map", lambda ax, k: draw_map(ax, run, k)),
        FigureSpec("radii", lambda ax, k: draw_radii(ax, run, k)),
        FigureSpec("sizes", lambda ax, k: draw_sizes(ax, run, k), height=3.2),
        FigureSpec("windows", lambda ax, k: draw_windows(ax, run, k)),
    ]
    if run.dataset.m <= LABEL_LIMIT:
        specs.append(FigureSpec("strips", lambda ax, k: draw_strips(ax, run, k)))
        for i in range(run.dataset.m):
            specs.append(FigureSpec(f"object-{i + 1}", _radial(run, i), width=5.0, height=5.0))
        for record in run.result.iterations:
            specs.append(
                FigureSpec(
                    f"iteration-{record.t}", _iteration(run, record.t), width=5.0, height=5.0
                )
            )
    return specs


def iteration_gif(run: ExperimentResult, path: Path, *, seconds: float = 1.5) -> Path | None:
    """An animated GIF of the iterations as spheres (samples up to 60 objects)."""
    from PIL import Image

    if run.dataset.m > LABEL_LIMIT or not run.result.iterations:
        return None
    frames = []
    for record in run.result.iterations:
        fig = figure(FigureSpec("frame", _iteration(run, record.t), width=5.0, height=5.0))
        buffer = io.BytesIO()
        fig.savefig(buffer, format="png", dpi=90, facecolor=SURFACE)
        plt.close(fig)
        buffer.seek(0)
        frames.append(Image.open(buffer).convert("P", palette=Image.Palette.ADAPTIVE))
    path.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        path, save_all=True, append_images=frames[1:], duration=int(seconds * 1000), loop=0
    )
    return path


def sweep_grid(
    sweeps: Sequence[Sweep], kind: Style = "publication", *, width: float = TWO_COLUMN
) -> Figure:
    """Small multiples: |R|/m against p under both ε formulas, one panel per dataset."""
    count = len(sweeps)
    columns = 4 if count > 6 else max(1, min(count, 3))
    rows = int(np.ceil(count / columns))
    with style(kind):
        fig = Figure(figsize=(width, 1.55 * rows + 0.5), layout="constrained")
        axes = fig.subplots(rows, columns, sharex=True, sharey=True, squeeze=False)
        for ax, sweep in zip(axes.flat, sweeps, strict=False):
            for formula, colour, marker in (("sum", R_ACCENT, "o"), ("range", SERIES[2], "s")):
                rows_ = [row for row in sweep.of(formula) if not row.undefined]
                ax.plot(
                    [r.p for r in rows_],
                    [r.share for r in rows_],
                    color=colour,
                    marker=marker,
                    markersize=1.8,
                    linewidth=1.0,
                )
            title = sweep.dataset.replace(" (", "\n(", 1)  # the shape on a second line
            ax.set_title(title, fontsize="small", loc="left")
            ax.set_ylim(-0.02, 1.02)
        for ax in axes.flat[count:]:
            ax.set_visible(False)
        fig.supxlabel("p")
        fig.supylabel("|R| / m")
        handles = [
            Line2D([], [], color=R_ACCENT, marker="o", label="ε = (min y + max y)/p (literal)"),
            Line2D([], [], color=SERIES[2], marker="s", label="ε = (max y − min y)/p"),
        ]
        fig.legend(handles=handles, loc="outside upper center", ncol=2)
    return fig


def panel(
    draws: Sequence[Callable[[Axes, Style], None]],
    kind: Style = "publication",
    *,
    width: float = TWO_COLUMN,
    height: float = 3.0,
) -> Figure:
    """Several drawings side by side (the worked example's panels)."""
    with style(kind):
        fig = Figure(figsize=(width, height), layout="constrained")
        axes = fig.subplots(1, len(draws), squeeze=False)
        for ax, draw in zip(axes.flat, draws, strict=True):
            draw(ax, kind)
    return fig
