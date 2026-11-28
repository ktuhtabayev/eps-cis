r"""Draw the figures of the documentation into docs/images/figures/.

Run from the repository root::

    .\.venv\Scripts\python.exe scripts\doc_figures.py

The figures of *Visualizations* come from the default experiment (the workbook's six objects) and
the full version (all 333 penguins), drawn by the package's own ``draw_*`` functions (ADR-027).
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt

from eps_cis.config.presets import project_configs
from eps_cis.core.baselines import BASELINES
from eps_cis.export.figures import (
    FigureSpec,
    draw_evaluation,
    draw_readings,
    draw_sweep,
    figure,
    iteration_gif,
    run_figures,
    save,
)
from eps_cis.services.analysis import compare_readings, k_sweep
from eps_cis.services.evaluation import EvaluationSettings, evaluate
from eps_cis.services.experiment import run_experiment

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "images" / "figures"
KEPT = ("map", "radii", "sizes", "windows", "strips", "object-1", "iteration-1", "iteration-2")
"""The run figures the documentation shows."""


def main() -> int:
    """Draw every figure of the documentation."""
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if reconfigure is not None:
        reconfigure(encoding="utf-8", errors="replace")
    configs = project_configs()
    six = run_experiment(configs["default.yaml"], base_dir=ROOT)
    full = run_experiment(configs["penguins-333.yaml"], base_dir=ROOT)
    specs = [spec for spec in run_figures(six) if spec.key in KEPT]
    readings = compare_readings(six.dataset, six.config, distances=six.distances)
    sweep = k_sweep(full.dataset, full.config, distances=full.distances)
    settings = EvaluationSettings(draws=100, folds=10, baselines=tuple(BASELINES.names()))
    evaluations = [evaluate(settings=settings, run=full)]
    specs += [
        FigureSpec("readings", lambda ax, kind: draw_readings(ax, readings, kind)),
        FigureSpec("sweep", lambda ax, kind: draw_sweep(ax, sweep, kind)),
        FigureSpec(
            "evaluation", lambda ax, kind: draw_evaluation(ax, evaluations, kind), height=2.6
        ),
    ]
    OUT.mkdir(parents=True, exist_ok=True)
    for spec in specs:
        fig = figure(spec)
        save(fig, OUT / f"{spec.key}.png", dpi=110)
        plt.close(fig)
        print(f"docs/images/figures/{spec.key}.png")
    gif = iteration_gif(six, OUT / "iteration-spheres.gif")
    print(f"docs/images/figures/{gif.name if gif else '—'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
