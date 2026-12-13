r"""R and D as training samples: k-NN regression against random subsets and all objects (ADR-028).

The definition selects R and leaves D = E₀ \ R without saying which one is the training
sample. The evaluation measures both with the k-NN regression rule (:mod:`eps_cis.core.regression`)
under the metric of the run, so the article can decide on evidence:

In-sample
    ε-CIS on E₀ as ``eps-cis run`` does; R predicts D and D predicts R; random subsets of E₀ of the
    size of R (of D) predict their own complement, ``draws`` times; E₀ is predicted leave-one-out.
Cross-validated
    K folds from a seeded permutation. For every fold V the other folds T are the sample: Step 0 is
    fitted on T, ε comes from y of T, ε-CIS runs on T, and V is unified with the constants of T
    (:func:`fit_fold`; nothing of V enters the constants, ε or a selection). R_T, D_T, random
    subsets of T of their sizes, and T itself predict V; the predictions are pooled over the folds
    (every object is predicted once), and the d-th draws of the folds are pooled into one draw.
Fallback
    No object is ever left out of the scores (ADR-032). When a training sample is empty (R, D, a
    baseline's subset or a random subset) or ε-CIS is undefined on T (ε ≤ 0), the held-out objects
    are predicted from the whole training part T instead — in-sample, the objects are predicted
    leave-one-out from E₀ — and every such event is counted per training sample
    (:attr:`Part.fallbacks`).
Baselines
    Established instance-selection methods for regression (:mod:`eps_cis.core.baselines`) select
    their own subset of E₀ (of T) and are measured the same way.

Measures: MAE, RMSE, R². "Random at least as good" counts the draws whose measure is at least as
good as that of R (of D). The k-NN rule averages over equal distances by default (``tie_rule``,
ADR-031); ``index`` is the rule of release 0.1.0. One seed drives everything through
:class:`numpy.random.SeedSequence` streams — the in-sample draws (stream 0), the folds (1) and every
fold's draws (2, fold) — so the number of draws never changes the folds. The settings are options
of the analysis, not of the configuration.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field

import numpy as np

from eps_cis.config.models import ExperimentConfig
from eps_cis.core.algorithm import EpsCISResult, run_steps
from eps_cis.core.arrays import FloatArray, IntArray
from eps_cis.core.baselines import BASELINES, seeded_params, select_baseline
from eps_cis.core.characteristics import compute_characteristics
from eps_cis.core.distances import Distances, cross_distances
from eps_cis.core.readings import Readings
from eps_cis.core.regression import (
    DEFAULT_NEIGHBOURS,
    DEFAULT_TIE_RULE,
    MEASURES,
    Scores,
    TieRule,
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
    """k of the k-NN regression rule (1 by default)."""
    folds: int = DEFAULT_FOLDS
    """K of the cross-validation; 0 skips it."""
    draws: int = DEFAULT_DRAWS
    """Random subsets per comparison."""
    seed: int = DEFAULT_SEED
    """The seed of the draws and the folds."""
    baselines: tuple[str, ...] = ()
    """Baselines to run next to ε-CIS (names of :data:`~eps_cis.core.baselines.BASELINES`)."""
    tie_rule: TieRule = DEFAULT_TIE_RULE
    """Equal distances in the k-NN rule: ``average`` (default) or ``index`` (release 0.1.0)."""

    def __post_init__(self) -> None:
        """Validate the options.

        Raises:
            ConfigError: A value out of range, an unknown tie rule or an unknown baseline.
        """
        try:
            object.__setattr__(self, "tie_rule", TieRule(self.tie_rule))
        except ValueError:
            rules = ", ".join(rule.value for rule in TieRule)
            raise ConfigError(f"tie_rule must be one of {rules}, got {self.tie_rule!r}") from None
        if self.n_neighbours < 1:
            raise ConfigError(f"n_neighbours must be ≥ 1, got {self.n_neighbours}")
        if self.folds == 1 or self.folds < 0:
            raise ConfigError(f"folds must be 0 (no cross-validation) or ≥ 2, got {self.folds}")
        if self.draws < 1:
            raise ConfigError(f"draws must be ≥ 1, got {self.draws}")
        for name in self.baselines:
            BASELINES.info(name)


BASELINE_STREAM = 20
"""The stream of a baseline that draws at random (CRDISA's halves): ``rng(20)`` in-sample,
``rng(20, fold)`` in a fold (ADR-039)."""


def streams(seed: int) -> Callable[..., np.random.Generator]:
    """Independent generators of one seed.

    ``rng(0)`` (in-sample draws), ``rng(1)`` (folds), ``rng(2, fold)`` (a fold's draws),
    ``rng(BASELINE_STREAM, …)`` (a baseline's draws).
    """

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
    fallbacks: Mapping[str, int] = field(default_factory=dict)
    """Training sample → how many times it was replaced by the whole training part (an empty
    sample, or ε-CIS undefined on a fold); ``random R`` / ``random D`` count the draws. Expected to
    be all zero."""


@dataclass(frozen=True)
class Evaluation:
    """R and D as training samples on one dataset."""

    dataset: str
    m: int
    p: int
    """The divisor p of ε."""
    reading: str
    metric: str
    settings: EvaluationSettings
    in_sample: Part
    cross: Part | None = None
    notes: tuple[str, ...] = field(default_factory=tuple)
    """Every fallback event: an empty training sample, a fold where ε-CIS is undefined."""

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


@dataclass(frozen=True, eq=False)
class FoldFit:
    """Step 0 of one cross-validation fold: fitted on the training part T only."""

    train: IntArray
    """The objects of T (indices into the dataset), ascending."""
    held_out: IntArray
    """The objects of the held-out fold V, ascending."""
    part: Dataset
    """T as a dataset (its targets ``part.y``)."""
    step: Distances
    """Step 0 fitted on T: the scaling constants, the metric's statistics and ρ of T."""
    rho_v: FloatArray
    """ρ from every object of V to every object of T, V unified with the constants of T."""


def fit_fold(
    dataset: Dataset, config: ExperimentConfig, train: IntArray, held_out: IntArray
) -> FoldFit:
    """Step 0 of a fold: fitted on T = ``train``; V = ``held_out`` is only mapped (ADR-028).

    The scaling constants, the metric's statistics and ρ of T come from the objects of T alone;
    the objects of V are unified with those constants and measured against T. Nothing of V — its
    features or its targets — enters the constants, ε, ε-CIS or a baseline's selection.
    """
    part = dataset.subset(train)
    step = step0(config, part)
    return FoldFit(train, held_out, part, step, cross_distances(step, dataset.X[held_out]))


def select_eps_cis(
    matrix: FloatArray,
    y: FloatArray,
    config: ExperimentConfig,
    *,
    p: int | None = None,
    readings: Readings | None = None,
) -> EpsCISResult | None:
    """ε-CIS on a training part (its ρ and targets); ``None`` when it is undefined (ε ≤ 0).

    ``p`` and ``readings`` replace the configuration's.
    """
    chosen = readings if readings is not None else config.readings
    try:
        c1 = compute_characteristics(
            matrix,
            y,
            p=p if p is not None else config.p,
            readings=chosen,
            decimals=config.distance.decimals,
        )
    except AlgorithmUndefinedError:
        return None
    return run_steps(c1, matrix, chosen, decrement=config.eps_cis.decrement)


def predict_with_fallback(
    rho_v: FloatArray,
    y_train: FloatArray,
    subset: IntArray | None,
    n_neighbours: int,
    tie_rule: TieRule | str = DEFAULT_TIE_RULE,
) -> tuple[FloatArray, bool]:
    """Predict the held-out objects from ``subset`` of T, or from all of T (the fallback).

    The fallback applies when ``subset`` is ``None`` (ε-CIS undefined on T) or empty.

    Returns:
        The predictions and whether the fallback was used.
    """
    if subset is None or subset.size == 0:
        return knn_predict(rho_v, y_train, n_neighbours, tie_rule), True
    index = np.sort(subset)
    return knn_predict(rho_v[:, index], y_train[index], n_neighbours, tie_rule), False


def _predict_complement(
    rho: FloatArray, y: FloatArray, train: IntArray, settings: EvaluationSettings
) -> tuple[IntArray, FloatArray, bool]:
    """The objects outside ``train``, their predictions from ``train`` and the fallback flag.

    An empty ``train`` falls back to E₀: every object is predicted leave-one-out.
    """
    test = _complement(y.size, train)
    if test.size == 0:
        return test, np.empty(0), False
    if train.size == 0:
        loo = leave_one_out(rho, y, settings.n_neighbours, settings.tie_rule)
        return test, loo[test], True
    index = np.sort(train)
    predictions = knn_predict(
        rho[np.ix_(test, index)], y[index], settings.n_neighbours, settings.tie_rule
    )
    return test, predictions, False


def _in_sample(
    run: ExperimentResult, settings: EvaluationSettings, notes: list[str]
) -> tuple[Part, dict[str, IntArray]]:
    rho = run.distances.matrix
    y = run.dataset.y
    m = y.size
    rng = streams(settings.seed)(0)
    subsets: dict[str, IntArray] = {"R": run.result.selected, "D": run.result.reduced}
    for name in settings.baselines:
        own = seeded_params(name, streams(settings.seed)(BASELINE_STREAM))
        subsets[name] = select_baseline(name, rho, y, own)
    samples: dict[str, Scores] = {}
    sizes: dict[str, float] = {}
    fallbacks: dict[str, int] = {}
    for name, train in subsets.items():
        test, predictions, fell_back = _predict_complement(rho, y, train, settings)
        samples[name] = scores(y[test], predictions)
        sizes[name] = float(train.size)
        fallbacks[name] = int(fell_back)
        if fell_back:
            notes.append(f"in-sample: {name} is empty; E₀ predicts leave-one-out instead")
    samples["E₀"] = scores(y, leave_one_out(rho, y, settings.n_neighbours, settings.tie_rule))
    sizes["E₀"] = float(m)
    random: dict[str, RandomComparison] = {}
    for name in SETS:
        size = subsets[name].size
        draws = random_subsets(rng, np.arange(m), size, settings.draws)
        drawn = []
        empty = 0
        for subset in draws:
            test, predictions, fell_back = _predict_complement(rho, y, subset, settings)
            drawn.append(scores(y[test], predictions))
            empty += int(fell_back)
        random[name] = RandomComparison(name, size, tuple(drawn), samples[name])
        fallbacks[f"random {name}"] = empty
    return Part(samples, sizes, random, fallbacks), subsets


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
    fallbacks: dict[str, int] = dict.fromkeys([*names[:-1], *(f"random {n}" for n in SETS)], 0)
    draw_predictions = {name: np.full((settings.draws, m), np.nan) for name in SETS}
    k, rule = settings.n_neighbours, settings.tie_rule
    for number, held_out in enumerate(folds):
        fit = fit_fold(dataset, config, _complement(m, held_out), held_out)
        y_t = fit.part.y
        result = select_eps_cis(fit.step.matrix, y_t, config)
        if result is None:
            notes.append(
                f"fold {number + 1}: ε-CIS is undefined on the training part (ε ≤ 0); "
                "the whole training part predicts its held-out objects instead of R and D"
            )
        subsets: dict[str, IntArray | None] = {
            "R": None if result is None else result.selected,
            "D": None if result is None else result.reduced,
        }
        for name in settings.baselines:
            own = seeded_params(name, rng(BASELINE_STREAM, number))
            subsets[name] = select_baseline(name, fit.step.matrix, y_t, own)
        for name, subset in subsets.items():
            size_sum[name] += 0 if subset is None else subset.size
            pooled[name][held_out], fell_back = predict_with_fallback(
                fit.rho_v, y_t, subset, k, rule
            )
            if fell_back:
                fallbacks[name] += 1
                if subset is not None:
                    notes.append(
                        f"fold {number + 1}: {name} is empty; the whole training part predicts"
                        " its held-out objects instead"
                    )
        size_sum["E₀"] += fit.part.m
        pooled["E₀"][held_out] = knn_predict(fit.rho_v, y_t, k, rule)
        fold_rng = rng(2, number)
        for name in SETS:
            chosen = subsets[name]
            size = fit.part.m if chosen is None else chosen.size
            draws = random_subsets(fold_rng, np.arange(fit.part.m), size, settings.draws)
            for d, subset in enumerate(draws):
                usable = None if chosen is None else subset
                draw_predictions[name][d, held_out], fell_back = predict_with_fallback(
                    fit.rho_v, y_t, usable, k, rule
                )
                fallbacks[f"random {name}"] += int(fell_back)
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
    return Part(samples, sizes, random, fallbacks)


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
        p=experiment.config.p,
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
    "FoldFit",
    "Part",
    "RandomComparison",
    "evaluate",
    "evaluate_many",
    "fit_fold",
    "predict_with_fallback",
    "select_eps_cis",
    "streams",
    "summary_rows",
]
