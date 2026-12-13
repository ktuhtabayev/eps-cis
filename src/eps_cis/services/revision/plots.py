"""The figures of the revision (ADR-035): grayscale-safe, serif 8 pt, PNG 600 dpi and PDF.

Widths: a column is 7.5 cm, the text 15.5 cm. Every text of a figure is 8 pt at that size. The
captions (written to go below the figures) are in :data:`CAPTIONS`.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from eps_cis.services.revision.provenance import Provenance, figure_metadata
from eps_cis.services.revision.summaries import BASELINES, Built, means, per_dataset

CM = 1 / 2.54
"""Inches per centimetre."""
COLUMN = 7.5 * CM
TEXT = 15.5 * CM
STYLE: Mapping[str, Any] = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8,
    "axes.titlesize": 8,
    "axes.labelsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "lines.linewidth": 0.9,
    "lines.markersize": 4,
    "legend.frameon": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "savefig.dpi": 600,
}
"""The style of every figure."""
VARIANT_STYLE: Mapping[str, Mapping[str, Any]] = {
    "1111": {"color": "black", "linestyle": "-", "marker": "o", "markerfacecolor": "black"},
    "2111": {"color": "black", "linestyle": "--", "marker": "s", "markerfacecolor": "white"},
    "1211": {"color": "0.45", "linestyle": ":", "marker": "^", "markerfacecolor": "0.45"},
    "2211": {"color": "0.45", "linestyle": "-.", "marker": "D", "markerfacecolor": "white"},
}
"""Line and marker of every ε-CIS variant."""
BASELINE_MARKERS: Mapping[str, str] = {
    "RegENN": "v",
    "RegCNN": "^",
    "DiscENN": "*",
    "DROP2-RE": "<",
    "DROP3-RE": ">",
    "DROP2-RT": "P",
    "DROP3-RT": "X",
    "CRDISA": "h",
}
"""The marker of every baseline."""
CAPTIONS: Mapping[str, str] = {
    "tradeoff": (
        "Figure R1. Accuracy against size (1-NN, ties averaged, {seeds} × 10-fold "
        "cross-validation): median over the {datasets} datasets of the share of T kept (x) and of "
        "the MAE ratio to T (y). "
        "Lines: D of ε-CIS per variant for p = 5, 10, 20, 40 (from right to left, a larger p "
        "keeps fewer objects); markers alone: the baselines; ratio 1: T."
    ),
    "ratios": (
        "Figure R2. MAE ratio to T per dataset (1-NN, ties averaged; mean over {seeds} seeds of "
        "10-fold cross-validation): D of ε-CIS (1111 and 2111, p = 10) and the eight baselines. "
        "Left of the line: better than T."
    ),
    "scalability": (
        "Figure R3. Fit time (Step 0 and the selection, one thread) on Credit-Data subsamples of "
        "m objects, median of 5 per size, log–log axes; the legend gives the slope of log time "
        "against log m."
    ),
    "deciles": (
        "Figure R4. Share of the objects kept in D per target decile (whole dataset, p = 10), "
        "variants 1111 and 2111, on the six datasets where random subsets matched D in the "
        "submitted article and two contrasting datasets."
    ),
    "deciles_mae": (
        "Figure R5. Cross-validated MAE of D relative to that of T per target decile (1-NN, "
        "mean over {seeds} seeds), variants 1111 and 2111, on the datasets of Figure R4."
    ),
}


def caption(key: str, words: Mapping[str, str]) -> str:
    """The caption of a figure, filled with the number of datasets and seeds."""
    return CAPTIONS.get(key, key).format_map(words)


def save(
    figure: Figure, folder: Path, key: str, provenance: Provenance, words: Mapping[str, str]
) -> list[Path]:
    """Write ``key.png`` (600 dpi) and ``key.pdf`` with their provenance; close the figure."""
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    with plt.rc_context(cast(Any, STYLE)):  # the fonts are found when the figure is drawn
        for kind in ("png", "pdf"):
            path = folder / f"{key}.{kind}"
            figure.savefig(
                path,
                dpi=600,
                bbox_inches="tight",
                pad_inches=0.02,
                metadata=figure_metadata(provenance, caption(key, words), kind),
            )
            paths.append(path)
    plt.close(figure)
    return paths


def tradeoff_figure(built: Built) -> Figure:
    """Figure R1: median share kept against median ratio, ε-CIS over p, the baselines."""
    curves = built.tradeoff["curves"]
    points = built.tradeoff["points"]
    with plt.rc_context(cast(Any, STYLE)):
        figure, axes = plt.subplots(figsize=(TEXT, 7.0 * CM), layout="constrained")
        axes.axhline(1.0, color="0.6", linewidth=0.6)
        for code, curve in curves.items():
            shares = [share for _, share, _ in curve]
            ratios = [ratio[1] for _, _, ratio in curve]
            axes.plot(shares, ratios, label=f"ε-CIS D {code}", **VARIANT_STYLE[code])
            if code == "1111":
                for p, share, ratio in curve:
                    axes.annotate(f"p = {p}", (share, ratio[1]), textcoords="offset points",
                                  xytext=(3, 4), fontsize=8)  # fmt: skip
        for name, (share, ratio) in points.items():
            axes.plot([share], [ratio[1]], linestyle="none", color="0.25",
                      marker=BASELINE_MARKERS[name], markersize=5, label=name)  # fmt: skip
        axes.plot([1.0], [1.0], linestyle="none", marker="o", markersize=5,
                  markerfacecolor="white", color="black", label="T")  # fmt: skip
        axes.set_xlabel("Median share of T kept")
        axes.set_ylabel("Median MAE ratio to T")
        axes.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), handlelength=2.4)
    return figure


def ratios_figure(
    built: Built, short: Mapping[str, str], datasets: Sequence[str], material: Any
) -> Figure:
    """Figure R2: the per-dataset ratio of D (1111, 2111) and the baselines (the old F08)."""
    values = per_dataset(material, k=1)
    methods = ("D (1111)", "D (2111)", *BASELINES)
    rows = list(reversed(datasets))
    with plt.rc_context(cast(Any, STYLE)):
        figure, axes = plt.subplots(figsize=(TEXT, 10.5 * CM), layout="constrained")
        axes.axvline(1.0, color="0.6", linewidth=0.6)
        offsets = np.linspace(-0.3, 0.3, len(methods))
        for offset, method in zip(offsets, methods, strict=True):
            ratio = means(values.get(method, {}), rows)
            y = np.arange(len(rows)) + offset
            if method.startswith("D ("):
                style = VARIANT_STYLE[method[3:7]]
                axes.plot(ratio, y, linestyle="none", marker=style["marker"], color="black",
                          markerfacecolor=style["markerfacecolor"], markersize=4.5,
                          label=f"ε-CIS {method}")  # fmt: skip
            else:
                axes.plot(ratio, y, linestyle="none", marker=BASELINE_MARKERS[method],
                          color="0.4", markersize=4, label=method)  # fmt: skip
        for position in range(len(rows) - 1):
            axes.axhline(position + 0.5, color="0.9", linewidth=0.5)
        axes.set_yticks(np.arange(len(rows)), [short.get(d, d) for d in rows])
        axes.set_ylim(-0.6, len(rows) - 0.4)
        seeds = len(material.seeds.get("main", []))
        axes.set_xlabel(f"MAE ratio to T (mean over {seeds} seeds)")
        axes.legend(loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=5, handletextpad=0.3,
                    columnspacing=1.0)  # fmt: skip
    return figure


def scalability_figure(rows: Sequence[Mapping[str, Any]]) -> Figure:
    """Figure R3: fit time against m on log–log axes, one line per method."""
    by_method: dict[str, dict[int, list[float]]] = {}
    for row in rows:
        by_method.setdefault(row["method"], {}).setdefault(int(row["m"]), []).append(
            float(row["wall_s"])
        )
    styles: dict[str, dict[str, Any]] = {
        "ε-CIS": {"color": "black", "marker": "o", "linestyle": "-", "linewidth": 1.3},
        "Step 0": {"color": "black", "marker": ".", "linestyle": ":"},
    }
    with plt.rc_context(cast(Any, STYLE)):
        figure, axes = plt.subplots(figsize=(COLUMN, 9.0 * CM), layout="constrained")
        for method in ("ε-CIS", "Step 0", *BASELINES):
            sizes = by_method.get(method)
            if not sizes:
                continue
            ms = sorted(sizes)
            medians = [float(np.median(sizes[m])) for m in ms]
            x, y = np.log(ms), np.log(medians)
            slope = float(np.polyfit(x, y, 1)[0]) if len(ms) > 1 else math.nan
            fallback: dict[str, Any] = {
                "color": "0.4",
                "marker": BASELINE_MARKERS.get(method, "o"),
                "linestyle": "--",
            }
            style = styles.get(method, fallback)
            axes.plot(ms, medians, label=f"{method} ({slope:.2f})", markersize=3.5, **style)
        axes.set_xscale("log")
        axes.set_yscale("log")
        axes.set_xlabel("m (objects)")
        axes.set_ylabel("Fit time (s)")
        axes.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, handlelength=2.2)
    return figure


def decile_figure(
    rows: Sequence[Mapping[str, Any]],
    datasets: Sequence[str],
    short: Mapping[str, str],
    *,
    value: str,
    errors: Sequence[Mapping[str, Any]] = (),
) -> Figure:
    """Figures R4 and R5: per target decile, the share kept (``share``) or MAE D / MAE T."""
    columns = 4
    lines = max(1, math.ceil(len(datasets) / columns))
    mae = {(r["dataset"], r["method"], r["decile"]): r["mae"] for r in errors}
    with plt.rc_context(cast(Any, STYLE)):
        figure, grid = plt.subplots(
            lines, columns, figsize=(TEXT, 3.6 * CM * lines + 1.2 * CM), sharex=True,
            layout="constrained", squeeze=False,
        )  # fmt: skip
        for position, dataset in enumerate(datasets):
            axes = grid[position // columns][position % columns]
            for code in ("1111", "2111"):
                style = VARIANT_STYLE[code]
                deciles = sorted(
                    (r["decile"], r)
                    for r in rows
                    if r["dataset"] == dataset and r["variant"] == code
                )
                x = [d for d, _ in deciles]
                if value == "share":
                    y = [r["share_kept"] for _, r in deciles]
                else:
                    y = [
                        mae.get((dataset, f"D ({code})", d), math.nan)
                        / mae.get((dataset, "T", d), math.nan)
                        for d in x
                    ]
                axes.plot(x, y, markersize=3, label=code, **style)
            if value != "share":
                axes.axhline(1.0, color="0.6", linewidth=0.6)
            else:
                axes.set_ylim(-0.05, 1.05)
            axes.set_title(short.get(dataset, dataset))
            axes.set_xticks([1, 5, 10])
        for position in range(len(datasets), lines * columns):
            grid[position // columns][position % columns].set_visible(False)
        figure.supxlabel("Target decile (1 = smallest y)", fontsize=8)
        figure.supylabel("Share kept in D" if value == "share" else "MAE D / MAE T", fontsize=8)
        handles, labels = grid[0][0].get_legend_handles_labels()
        figure.legend(handles, [f"ε-CIS {label}" for label in labels], loc="outside upper center",
                      ncol=2)  # fmt: skip
    return figure


__all__ = [
    "CAPTIONS",
    "COLUMN",
    "STYLE",
    "TEXT",
    "caption",
    "decile_figure",
    "ratios_figure",
    "save",
    "scalability_figure",
    "tradeoff_figure",
]
