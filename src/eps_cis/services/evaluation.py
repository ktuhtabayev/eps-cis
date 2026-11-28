r"""R and D as training samples: k-NN regression against random subsets and all objects (ADR-028).

The problem statement selects R and leaves D = E₀ \ R without saying which one is the training
sample. The evaluation measures both with the k-NN regression rule (:mod:`eps_cis.core.regression`)
under the metric of the run, so the article can decide on evidence:

In-sample
    ε-CIS on E₀ as ``eps-cis run`` does; R predicts D and D predicts R; random subsets of E₀ of the
    size of R (of D) predict their own complement, ``draws`` times; E₀ is predicted leave-one-out.
Cross-validated
    K folds from a seeded permutation. For every fold V the other folds T are the sample: Step 0 is
    fitted on T, ε comes from y of T, ε-CIS runs on T, and V is unified with the constants of T.
    R_T, D_T, random subsets of T of their sizes, and T itself predict V; the predictions are pooled
    over the folds (every object is predicted once), and the d-th draws of the folds are pooled into
    one draw.
Baselines
    Established instance-selection methods for regression (:mod:`eps_cis.core.baselines`) select
    their own subset of E₀ (of T) and are measured the same way.

Measures: MAE, RMSE, R². "Random at least as good" counts the draws whose measure is at least as
good as that of R (of D). One seed drives everything through :class:`numpy.random.SeedSequence`
streams — the in-sample draws (stream 0), the folds (1) and every fold's draws (2, fold) — so the
number of draws never changes the folds. The settings are options of the analysis, not of the
configuration.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field

import numpy as np

from eps_cis.config.models import ExperimentConfig
from eps_cis.core.algorithm import run_steps
from eps_cis.core.arrays import FloatArray, IntArray
from eps_cis.core.baselines import BASELINES, select_baseline
from eps_cis.core.characteristics import compute_characteristics
from eps_cis.core.distances import cross_distances
from eps_cis.core.regression import (
    DEFAULT_NEIGHBOURS,
    MEASURES,
    Scores,
    at_least_as_good,
    kfold,
    knn_predict,
    leave_one_out,
    random_subsets,
    scores,
)
from eps_cis.data.schema import Dataset
from eps_cis.errors import AlgorithmUndefinedError, ConfigError
from eps_cis.services.experiment import ExperimentResult, run_experiment, step0

logger = logging.getLogger(__name__)

DEFAULT_FOLDS = 10
"""K of the cross-validation."""
DEFAULT_DRAWS = 100
"""Random subsets per comparison."""
DEFAULT_SEED = 0
"""The seed of every random choice."""

SETS = ("R", "D")
"""The two sets of ε-CIS: R (selected, removed) and D = E₀ \\ R (the reduced sample)."""


@dataclass(frozen=True)
class EvaluationSettings:
    """The options of the evaluation (not part of the configuration)."""

    n_neighbours: int = DEFAULT_NEIGHBOURS
    """k of the k-NN regression rule (1 by default; equal distances → the smaller index)."""
    folds: int = DEFAULT_FOLDS
    """K of the cross-validation; 0 skips it."""
    draws: int = DEFAULT_DRAWS
    """Random subsets per comparison."""
    seed: int = DEFAULT_SEED
    """The seed of the draws and the folds."""
    baselines: tuple[str, ...] = ()
    """Baselines to run next to ε-CIS (names of :data:`~eps_cis.core.baselines.BASELINES`)."""

    def __post_init__(self) -> None:
        """Validate the options.

        Raises:
            ConfigError: A value out of range or an unknown baseline.
        """
        if self.n_neighbours < 1:
            raise ConfigError(f"n_neighbours must be ≥ 1, got {self.n_neighbours}")
        if self.folds == 1 or self.folds < 0:
            raise ConfigError(f"folds must be 0 (no cross-validation) or ≥ 2, got {self.folds}")
        if self.draws < 1:
            raise ConfigError(f"draws must be ≥ 1, got {self.draws}")
        for name in self.baselines:
            BASELINES.info(name)


def streams(seed: int) -> Callable[..., np.random.Generator]:
    """``rng(0)`` (in-sample draws), ``rng(1)`` (folds), ``rng(2, fold)`` (a fold's draws)."""

    def rng(*stream: int) -> np.random.Generator:
        return np.random.default_rng(np.random.SeedSequence([seed, *stream]))

    return rng


@dataclass(frozen=True)
class RandomComparison:
    """Random subsets of the size of R (or D) against R (or D)."""

    reference: str
    """``R`` or ``D``."""
    size: int
    """The size of the subsets (in-sample) or the mean size over the folds."""
    draws: tuple[Scores, ...]
    """The scores of every draw."""
    reference_scores: Scores
    """The scores of R (of D)."""

    def at_least_as_good(self, measure: str) -> int:
        """How many draws are at least as good as the reference on ``measure``."""
        return sum(at_least_as_good(draw, self.reference_scores, measure) for draw in self.draws)

    def values(self, measure: str) -> FloatArray:
        """The draws' values of ``measure``."""
        return np.array([draw.as_dict()[measure] for draw in self.draws], dtype=np.float64)

    def mean(self, measure: str) -> float:
        """The mean of ``measure`` over the draws (NaN draws left out)."""
        values = self.values(measure)
        finite = values[np.isfinite(values)]
        return float(finite.mean()) if finite.size else float("nan")


@dataclass(frozen=True)
class Part:
    """One part of the evaluation: in-sample or cross-validated."""

    samples: Mapping[str, Scores]
    """``R``, ``D``, ``E₀`` (leave-one-out or all of T) and every baseline → its scores."""
    sizes: Mapping[str, float]
    """The size of every training sample (the mean over the folds when cross-validated)."""
    random: Mapping[str, RandomComparison]
    """``R`` and ``D`` → the random subsets of their size."""


@dataclass(frozen=True)
class Evaluation:
    """R and D as training samples on one dataset."""

    dataset: str
    m: int
    k: int
    reading: str
    metric: str
    settings: EvaluationSettings
    in_sample: Part
    cross: Part | None = None
    notes: tuple[str, ...] = field(default_factory=tuple)
    """What could not be computed (an empty set, a fold where ε ≤ 0)."""

    @property
    def parts(self) -> tuple[tuple[str, Part], ...]:
        """(``in-sample``, …), (``cross-validated``, …)."""
        found = [("in-sample", self.in_sample)]
        if self.cross is not None:
            found.append(("cross-validated", self.cross))
        return tuple(found)


def _complement(m: int, index: IntArray) -> IntArray:
    mask = np.ones(m, dtype=bool)
    mask[index] = False
    return np.flatnonzero(mask).astype(np.int64)


def _predict_complement(
    rho: FloatArray, y: FloatArray, train: IntArray, n_neighbours: int
) -> tuple[IntArray, FloatArray]:
    """The objects outside ``train`` and their predictions from ``train``."""
    test = _complement(y.size, train)
    if train.size == 0 or test.size == 0:
        return test, np.full(test.size, np.nan)
    predictions = knn_predict(rho[np.ix_(test, np.sort(train))], y[np.sort(train)], n_neighbours)
    return test, predictions


def _in_sample(
    run: ExperimentResult, settings: EvaluationSettings, notes: list[str]
) -> tuple[Part, dict[str, IntArray]]:
    rho = run.distances.matrix
    y = run.dataset.y
    m = y.size
    rng = streams(settings.seed)(0)
    subsets: dict[str, IntArray] = {"R": run.result.selected, "D": run.result.reduced}
    for name in settings.baselines:
        subsets[name] = select_baseline(name, rho, y)
    samples: dict[str, Scores] = {}
    sizes: dict[str, float] = {}
    for name, train in subsets.items():
        test, predictions = _predict_complement(rho, y, train, settings.n_neighbours)
        samples[name] = scores(y[test], predictions)
        sizes[name] = float(train.size)
        if train.size == 0:
            notes.append(f"in-sample: {name} is empty, it predicts nothing")
    samples["E₀"] = scores(y, leave_one_out(rho, y, settings.n_neighbours))
    sizes["E₀"] = float(m)
    random: dict[str, RandomComparison] = {}
    for name in SETS:
        size = subsets[name].size
        draws = random_subsets(rng, np.arange(m), size, settings.draws)
        drawn = []
        for subset in draws:
            test, predictions = _predict_complement(rho, y, subset, settings.n_neighbours)
            drawn.append(scores(y[test], predictions))
        random[name] = RandomComparison(name, size, tuple(drawn), samples[name])
    return Part(samples, sizes, random), subsets


def _cross(
    dataset: Dataset,
    config: ExperimentConfig,
    settings: EvaluationSettings,
    notes: list[str],
) -> Part:
    m = dataset.m
    rng = streams(settings.seed)
    folds = kfold(rng(1), m, settings.folds)
    names = ["R", "D", *settings.baselines, "E₀"]
    pooled: dict[str, FloatArray] = {name: np.full(m, np.nan) for name in names}
    size_sum: dict[str, float] = dict.fromkeys(names, 0.0)
    draw_predictions = {name: np.full((settings.draws, m), np.nan) for name in SETS}
    for number, held_out in enumerate(folds):
        train = _complement(m, held_out)
        part = dataset.subset(train)
        step = step0(config, part)
        rho_v = cross_distances(step, dataset.X[held_out])
        try:
            c1 = compute_characteristics(
                step.matrix,
                part.y,
                k=config.k,
                readings=config.readings,
                decimals=config.distance.decimals,
            )
        except AlgorithmUndefinedError as error:
            notes.append(f"fold {number + 1}: {error}")
            continue
        result = run_steps(c1, step.matrix, config.readings)
        subsets: dict[str, IntArray] = {
            "R": result.selected,
            "D": result.reduced,
            "E₀": np.arange(part.m, dtype=np.int64),
        }
        for name in settings.baselines:
            subsets[name] = select_baseline(name, step.matrix, part.y)
        for name, subset in subsets.items():
            size_sum[name] += subset.size
            if subset.size:
                pooled[name][held_out] = knn_predict(
                    rho_v[:, np.sort(subset)], part.y[np.sort(subset)], settings.n_neighbours
                )
        fold_rng = rng(2, number)
        for name in SETS:
            draws = random_subsets(fold_rng, np.arange(part.m), subsets[name].size, settings.draws)
            for d, subset in enumerate(draws):
                if subset.size:
                    draw_predictions[name][d, held_out] = knn_predict(
                        rho_v[:, subset], part.y[subset], settings.n_neighbours
                    )
    samples = {name: _pooled_scores(dataset.y, pooled[name]) for name in names}
    sizes = {name: size_sum[name] / len(folds) for name in names}
    random = {
        name: RandomComparison(
            name,
            round(sizes[name]),
            tuple(_pooled_scores(dataset.y, row) for row in draw_predictions[name]),
            samples[name],
        )
        for name in SETS
    }
    return Part(samples, sizes, random)


def _pooled_scores(y: FloatArray, predictions: FloatArray) -> Scores:
    """Scores over the objects that got a prediction (all of them unless a fold failed)."""
    known = np.isfinite(predictions)
    return scores(y[known], predictions[known]) if known.any() else Scores.empty()


def evaluate(
    dataset: Dataset | None = None,
    config: ExperimentConfig | None = None,
    settings: EvaluationSettings | None = None,
    *,
    run: ExperimentResult | None = None,
) -> Evaluation:
    """R and D as training samples on one dataset (ADR-028).

    Args:
        dataset: The dataset; the configuration's (the default dataset) when ``None``.
        config: Step 0, k and the readings; the literal defaults when ``None``.
        settings: The options of the evaluation.
        run: ε-CIS on the dataset when already computed (its dataset and configuration are used).

    Raises:
        DatasetError, ConfigError, AlgorithmUndefinedError: as :func:`run_experiment`.
    """
    chosen = settings or EvaluationSettings()
    experiment = run if run is not None else run_experiment(config, dataset=dataset)
    notes: list[str] = []
    in_sample, _ = _in_sample(experiment, chosen, notes)
    cross = None
    if chosen.folds:
        if chosen.folds > experiment.dataset.m:
            raise ConfigError(f"{chosen.folds} folds for {experiment.dataset.m} objects")
        cross = _cross(experiment.dataset, experiment.config, chosen, notes)
    logger.info("evaluation", extra={"dataset": experiment.dataset.name, "folds": chosen.folds})
    return Evaluation(
        dataset=experiment.dataset.name,
        m=experiment.dataset.m,
        k=experiment.config.k,
        reading=experiment.config.readings.code,
        metric=experiment.metric,
        settings=chosen,
        in_sample=in_sample,
        cross=cross,
        notes=tuple(notes),
    )


def evaluate_many(
    datasets: Iterable[Dataset],
    config: ExperimentConfig | None = None,
    settings: EvaluationSettings | None = None,
    *,
    progress: Callable[[str], None] | None = None,
) -> list[Evaluation]:
    """The evaluation of several datasets (the article's table)."""
    found = []
    for dataset in datasets:
        if progress is not None:
            progress(dataset.name)
        found.append(evaluate(dataset, config, settings))
    return found


def summary_rows(evaluation: Evaluation) -> list[dict[str, object]]:
    """One row per part and training sample: sizes, MAE, RMSE, R² and the random counts."""
    rows: list[dict[str, object]] = []
    for part_name, part in evaluation.parts:
        for name, value in part.samples.items():
            row: dict[str, object] = {
                "dataset": evaluation.dataset,
                "part": part_name,
                "sample": name,
                "size": part.sizes.get(name, float("nan")),
                **value.as_dict(),
            }
            if name in part.random:
                comparison = part.random[name]
                for measure in MEASURES:
                    row[f"random ≥ {name} ({measure})"] = comparison.at_least_as_good(measure)
                    row[f"random mean {measure}"] = comparison.mean(measure)
            rows.append(row)
    return rows


__all__ = [
    "DEFAULT_DRAWS",
    "DEFAULT_FOLDS",
    "DEFAULT_SEED",
    "SETS",
    "Evaluation",
    "EvaluationSettings",
    "Part",
    "RandomComparison",
    "evaluate",
    "evaluate_many",
    "streams",
    "summary_rows",
]
