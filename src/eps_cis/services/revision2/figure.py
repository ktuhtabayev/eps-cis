"""Figure 1 of the paper, at the size of one column (ADR-040)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from eps_cis.services.revision.plots import CM, COLUMN, STYLE
from eps_cis.services.revision.provenance import Provenance, figure_metadata
from eps_cis.services.revision.summaries import BASELINES
from eps_cis.services.revision2.evidence import Evidence

HEIGHT = 7.6 * CM
"""The height of the figure."""
OFFSET = 0.24
"""The two markers of D lie this far above and below the middle of their row."""
CAPTIONS = {
    "figure1": (
        "Figure 1. MAE ratio to the whole training part T per dataset (one neighbour, p = 10, mean "
        "over ten seeds). Grey bar: range of the eight baselines. Left of the line: better than "
        "T."
    ),
    "figure1_ci": (
        "Figure 1. MAE ratio to the whole training part T per dataset (one neighbour, p = 10, mean "
        "over ten seeds). Grey bar: range of the eight baselines. Whisker: corrected 95% "
        "confidence interval of D of 1111. Left of the line: better than T."
    ),
}
"""The captions, to be set below the figure."""


def figure1(ev: Evidence, *, whiskers: bool = False) -> Figure:
    """The per-dataset ratios of D (1111, 2111), DiscENN and the range of the baselines."""
    first = dict(zip(ev.ids, ev.mean_over_seeds("D (1111)"), strict=True))
    second = dict(zip(ev.ids, ev.mean_over_seeds("D (2111)"), strict=True))
    star = dict(zip(ev.ids, ev.mean_over_seeds("DiscENN"), strict=True))
    others = {b: dict(zip(ev.ids, ev.mean_over_seeds(b), strict=True)) for b in BASELINES}
    rows = sorted(ev.ids, key=lambda d: -first[d])  # the smallest ratio on top
    style = {**STYLE, "lines.markersize": 4, "axes.labelpad": 2}
    with plt.rc_context(cast(Any, style)):
        figure, axes = plt.subplots(figsize=(COLUMN, HEIGHT), layout="constrained")
        engine = cast(Any, figure.get_layout_engine())
        engine.set(w_pad=0.01, h_pad=0.03)
        axes.axvline(1.0, color="black", linewidth=0.6, zorder=1)
        for y, d in enumerate(rows):
            values = [others[b][d] for b in BASELINES]
            axes.barh(y, max(values) - min(values), left=min(values), height=0.72, color="0.82",
                      linewidth=0, zorder=0)  # fmt: skip
            if whiskers:
                ci = ev.ratio_interval(d, "D (1111)", 1)
                axes.plot([ci.low, ci.high], [y + OFFSET] * 2, color="black", linewidth=0.7,
                          solid_capstyle="butt", zorder=2)  # fmt: skip
        at = np.arange(len(rows))
        axes.plot([star[d] for d in rows], at, linestyle="none", marker="*", markersize=6,
                  color="0.35", markeredgecolor="white", markeredgewidth=0.4,
                  zorder=6)  # fmt: skip
        axes.plot([first[d] for d in rows], at + OFFSET, linestyle="none", marker="o",
                  markersize=3.6, color="black", markeredgewidth=0, zorder=5)  # fmt: skip
        axes.plot([second[d] for d in rows], at - OFFSET, linestyle="none", marker="s",
                  markersize=3.4, markerfacecolor="white", markeredgecolor="black",
                  markeredgewidth=0.7, zorder=4)  # fmt: skip
        axes.set_yticks(at, [ev.short(d) for d in rows])
        axes.set_ylim(-0.6, len(rows) - 0.4)
        axes.margins(x=0.03)
        low, high = axes.get_xlim()
        axes.set_xlim(min(low, min(star.values()) - 0.03), high)
        axes.tick_params(axis="y", length=0, pad=2)
        axes.tick_params(axis="x", length=2.5, pad=2)
        axes.spines[["top", "right"]].set_visible(False)
        axes.set_xlabel("MAE ratio to T")
        handles = [
            Line2D([], [], linestyle="none", marker="o", markersize=3.6, color="black",
                   markeredgewidth=0),
            Line2D([], [], linestyle="none", marker="s", markersize=3.4, markerfacecolor="white",
                   markeredgecolor="black", markeredgewidth=0.7),
            Line2D([], [], linestyle="none", marker="*", markersize=6, color="0.35",
                   markeredgewidth=0),
            Patch(color="0.82", linewidth=0),
        ]  # fmt: skip
        figure.legend(handles, ["D of 1111", "D of 2111", "DiscENN", "eight baselines"],
                      loc="outside lower center", ncol=2, handletextpad=0.4, columnspacing=1.5,
                      handlelength=1.2, borderpad=0.1, labelspacing=0.25,
                      borderaxespad=0)  # fmt: skip
    return figure


def save_figure(figure: Figure, folder: Path, key: str, provenance: Provenance) -> list[Path]:
    """``key.png`` (600 dpi) and ``key.pdf`` at the exact size (no cropping)."""
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    with plt.rc_context(cast(Any, STYLE)):
        for kind in ("png", "pdf"):
            path = folder / f"{key}.{kind}"
            figure.savefig(path, dpi=600, metadata=figure_metadata(provenance, CAPTIONS[key], kind))
            paths.append(path)
    plt.close(figure)
    return paths


__all__ = ["CAPTIONS", "figure1", "save_figure"]
