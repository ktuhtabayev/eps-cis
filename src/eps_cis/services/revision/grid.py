"""The cross-validated grid of the revision: one cell = one dataset, one seed, one stage (ADR-035).

A cell runs the folds of one seed — 10-fold cross-validation, the folds drawn from the seed's
stream 1 (:func:`~eps_cis.services.evaluation.streams`) exactly as the evaluation draws them. In
every fold, Step 0 is fitted on the training part T only (:func:`~.evaluation.fit_fold`); then

* ε-CIS runs for every variant (reading code) and divisor p of the stage; R and D are both kept;
* every baseline of the stage selects its subset from T, once per fold (the subsets are cached
  with the cell and reused by the stages that change only ε-CIS);
* every training sample — R and D of each variant and p, each baseline, T itself — predicts the
  held-out objects with k-NN for every k of the stage (the tie rule ``average``, ADR-031) and,
  when the stage asks for it, with k = 1 and the rule ``index`` of release 0.1.0;
* random subsets of the size of R and of D are drawn for the variants of the stage that ask for
  them (100 draws each, k = 1); the draws of variant ``1111`` at p = 10 come from the fold's
  stream (2, fold), R first, then D — as in release 0.1.0 — and those of any other variant from
  its own stream (3 + its position, fold).

The predictions of all folds are pooled, so every object is predicted once; MAE, RMSE and R² are
computed on the pooled predictions. A training sample that is empty, or a fold where ε-CIS is
undefined (ε ≤ 0 on T), falls back to the whole training part (ADR-032); every fallback is
counted. Nothing of the held-out fold enters Step 0, ε, ε-CIS or a baseline.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from eps_cis.config import ExperimentConfig, plugin
from eps_cis.core.algorithm import Decrement, EpsCISResult
from eps_cis.core.arrays import FloatArray, IntArray
from eps_cis.core.baselines import seeded_params, select_baseline
from eps_cis.core.readings import Readings
from eps_cis.core.regression import (
    Scores,
    TieRule,
    at_least_as_good,
    kfold,
    knn_predict,
    random_subsets,
)
from eps_cis.data import Dataset
from eps_cis.data.catalog import CatalogEntry
from eps_cis.data.loaders import LoadOptions
from eps_cis.services.evaluation import (
    BASELINE_STREAM,
    _complement,
    _pooled_scores,
    fit_fold,
    select_eps_cis,
    streams,
)

BASELINE_LABELS: Mapping[str, str] = {
    "regenn": "RegENN",
    "regcnn": "RegCNN",
    "discenn": "DiscENN",
    "drop2-re": "DROP2-RE",
    "drop3-re": "DROP3-RE",
    "drop2-rt": "DROP2-RT",
    "drop3-rt": "DROP3-RT",
    "crdisa": "CRDISA",
}
"""The eight baselines (registry name → name in the tables), in the order of the tables: the seven
of the submitted article and CRDISA (ADR-039)."""
BASELINE_TIES: Mapping[str, str] = {
    "regenn": "its 9 neighbours by (ρ, index): the smaller index wins a tie",
    "regcnn": "its 9 neighbours by (ρ, index): the smaller index wins a tie",
    "discenn": "its 9 neighbours by (ρ, index); a tied vote keeps the object",
    "drop2-re": "neighbour lists by (ρ, index); the 9-NN mean inside",
    "drop3-re": "neighbour lists by (ρ, index); the 9-NN mean inside",
    "drop2-rt": "neighbour lists by (ρ, index); nearest-enemy order ties by index",
    "drop3-rt": "neighbour lists by (ρ, index); nearest-enemy order ties by index",
    "crdisa": "the 9 nearest experts and the boundary's 9 neighbours by (ρ, index)",
}
"""The tie rule inside every baseline, as published (it is not changed by ``tie_rule``)."""
WHOLE = "T"
"""The method name of the whole training part."""
FOLDS = 10
"""Folds of every cross-validation."""
DRAWS = 100
"""Random subsets per set (R, D) and fold."""
LEGACY_STREAM_VARIANT = ("1111", 10)
"""The variant whose random draws use the stream (2, fold) of release 0.1.0."""


@dataclass(frozen=True)
class Stage:
    """What a cell computes."""

    name: str
    """``main``, ``no-class`` or ``decrement``."""
    title: str
    """One line for the report."""
    readings: tuple[str, ...]
    """The ε-CIS variants (reading codes)."""
    ps: tuple[int, ...]
    """The divisors p of ε."""
    neighbours: tuple[int, ...]
    """k of the k-NN regression (the tie rule ``average``)."""
    legacy_rule: bool
    """Also k = 1 with the tie rule ``index`` (release 0.1.0)."""
    baselines: tuple[str, ...]
    """The baselines run in this stage (empty: none)."""
    whole: bool
    """Whether T itself is a row of the stage."""
    random: tuple[tuple[str, int], ...]
    """(reading code, p) of the variants with random subsets."""
    class_as_feature: bool = True
    """Keep the file's class as a nominal feature (ADR-008)."""
    metric: str | None = None
    """The metric of every dataset; ``None``: the configuration's (``auto``)."""
    decrement: Decrement = Decrement.ALL
    """The counter decrement of ε-CIS (ADR-034)."""
    draws: int = DRAWS
    """Random subsets per set and fold."""

    def settings(self) -> dict[str, Any]:
        """Plain data (for provenance and the cache key)."""
        return {
            "stage": self.name,
            "readings": list(self.readings),
            "p": list(self.ps),
            "k": list(self.neighbours),
            "legacy_rule": self.legacy_rule,
            "baselines": list(self.baselines),
            "whole": self.whole,
            "random": [list(v) for v in self.random],
            "class_as_feature": self.class_as_feature,
            "metric": self.metric or "auto",
            "decrement": self.decrement.value,
            "draws": self.draws,
            "folds": FOLDS,
        }

    def rules(self) -> tuple[tuple[int, TieRule], ...]:
        """Every (k, tie rule) of the stage."""
        found = [(k, TieRule.AVERAGE) for k in self.neighbours]
        if self.legacy_rule:
            found.append((1, TieRule.INDEX))
        return tuple(found)

    def config(self, base: ExperimentConfig) -> ExperimentConfig:
        """The configuration of the stage: ``base`` with the stage's metric and decrement."""
        config = base
        if self.metric is not None:
            distance = config.distance.model_copy(update={"metric": plugin(self.metric)})
            config = config.model_copy(update={"distance": distance})
        if self.decrement is not Decrement.ALL:
            eps_cis = config.eps_cis.model_copy(update={"decrement": self.decrement})
            config = config.model_copy(update={"eps_cis": eps_cis})
        return config


VARIANTS = ("1111", "2111", "1211", "2211")
"""The ε-CIS variants of the main grid: A ∈ {1, 2} × B ∈ {1, 2}, C = T = 1."""
PS = (5, 10, 20, 40)
"""The divisors p of the main grid."""
NEIGHBOURS = (1, 3, 5, 9)
"""k of the k-NN regression."""

STAGES: Mapping[str, Stage] = {
    "main": Stage(
        "main",
        "the main grid: 4 variants × 4 divisors, 8 baselines, T, k ∈ {1, 3, 5, 9}",
        VARIANTS,
        PS,
        NEIGHBOURS,
        legacy_rule=True,
        baselines=tuple(BASELINE_LABELS),
        whole=True,
        random=(("1111", 10), ("2111", 10)),
    ),
    "no-class": Stage(
        "no-class",
        "ablation: without the class-label feature (Zhuravlev's metric throughout)",
        ("1111", "2111"),
        (10,),
        NEIGHBOURS,
        legacy_rule=False,
        baselines=tuple(BASELINE_LABELS),
        whole=True,
        random=(),
        class_as_feature=False,
        metric="zhuravlev",
    ),
    "decrement": Stage(
        "decrement",
        "ablation: the experimental decrement (only the counters whose N(j) holds the candidate)",
        ("1111", "2111"),
        (10,),
        (1,),
        legacy_rule=False,
        baselines=(),
        whole=False,
        random=(),
        decrement=Decrement.TARGET_NEIGHBOURS,
    ),
}
"""The stages of the grid, in the order they run."""


@dataclass
class Cell:
    """The result of one dataset, seed and stage."""

    dataset: str
    """The dataset's id (``credit-data-4037``)."""
    seed: int
    stage: str
    m: int
    rows: list[dict[str, Any]] = field(default_factory=list)
    """One row per training sample and (k, tie rule): the pooled scores (:func:`score_rows`)."""
    random: list[dict[str, Any]] = field(default_factory=list)
    """One row per variant, set and tie rule: the random subsets against R (D)."""
    events: list[str] = field(default_factory=list)
    """Every fallback, one line each."""
    seconds: dict[str, float] = field(default_factory=dict)
    """Wall time by part: ``step0``, ``baselines``, ``eps-cis``, ``predict``, ``random``."""
    predictions: dict[str, FloatArray] = field(default_factory=dict)
    """``method|variant|p|k|rule`` → the pooled predictions of the objects, for k = 1."""
    folds: list[IntArray] = field(default_factory=list)
    """The held-out objects of every fold."""
    baseline_subsets: dict[str, IntArray] = field(default_factory=dict)
    """``fold/name`` → the subset of T the baseline keeps (indices into T)."""
    extra: dict[str, Any] = field(default_factory=dict)
    """What the runner adds: the peak memory and the time of the worker."""

    def as_data(self) -> dict[str, Any]:
        """The JSON part of the cache."""
        return {
            "dataset": self.dataset,
            "seed": self.seed,
            "stage": self.stage,
            "m": self.m,
            "rows": self.rows,
            "random": self.random,
            "events": self.events,
            "seconds": self.seconds,
        }


def key_of(method: str, variant: str, p: int | str, k: int, rule: str) -> str:
    """The key of a training sample's predictions."""
    return f"{method}|{variant}|{p}|{k}|{rule}"


@dataclass
class _Sample:
    """A training sample of the cell, its pooled predictions per rule and its sizes."""

    method: str
    variant: str = ""
    p: int | str = ""
    pooled: dict[tuple[int, str], FloatArray] = field(default_factory=dict)
    size: float = 0.0
    share: float = 0.0
    fallbacks: int = 0


def load_dataset(entry: CatalogEntry, stage: Stage) -> Dataset:
    """The dataset of ``entry`` as the stage sees it (with or without the class)."""
    return entry.load(LoadOptions(class_as_feature=stage.class_as_feature))


def _stream_of(stage: Stage, code: str, p: int) -> int:
    """Stream 2 for variant 1111 at p = 10 (release 0.1.0); 3, 4, … for the others in order."""
    if (code, p) == LEGACY_STREAM_VARIANT:
        return 2
    others = [variant for variant in stage.random if variant != LEGACY_STREAM_VARIANT]
    return 3 + others.index((code, p))


def _label(sample: _Sample) -> str:
    parts = [sample.method, sample.variant, f"p = {sample.p}" if sample.p != "" else ""]
    return " ".join(part for part in parts if part)


def run_cell(
    dataset: Dataset,
    dataset_id: str,
    stage: Stage,
    seed: int,
    base: ExperimentConfig | None = None,
    *,
    cached_baselines: Mapping[str, IntArray] | None = None,
    clock: Callable[[], float] = time.perf_counter,
) -> Cell:
    """Run one cell: every fold of ``seed`` for the stage on ``dataset``.

    Args:
        dataset: The dataset as the stage sees it (:func:`load_dataset`).
        dataset_id: Its id, for the rows.
        stage: What to compute.
        seed: The seed of the folds and the draws.
        base: The configuration (default: the literal reading, p = 10, ``auto`` metric).
        cached_baselines: Baseline subsets of an earlier run of this dataset and seed
            (``fold/name`` → indices into T), used instead of running the baselines again.
        clock: The timer.
    """
    config = stage.config(base or ExperimentConfig())
    m = dataset.m
    rng = streams(seed)
    folds = kfold(rng(1), m, FOLDS)
    rules = stage.rules()
    cell = Cell(dataset_id, seed, stage.name, m, folds=list(folds))
    seconds = dict.fromkeys(("step0", "eps-cis", "baselines", "predict", "random"), 0.0)
    samples: dict[tuple[str, str, int | str], _Sample] = {}

    def sample(method: str, variant: str = "", p: int | str = "") -> _Sample:
        key = (method, variant, p)
        if key not in samples:
            found = _Sample(method, variant, p)
            found.pooled = {rule: np.full(m, np.nan) for rule in rules}
            samples[key] = found
        return samples[key]

    draw_pooled: dict[tuple[str, int, str, str], FloatArray] = {}
    draw_fallbacks: dict[tuple[str, int, str], int] = {}
    for number, held_out in enumerate(folds):
        start = clock()
        fit = fit_fold(dataset, config, _complement(m, held_out), held_out)
        y_t = fit.part.y
        seconds["step0"] += clock() - start

        subsets: list[tuple[_Sample, IntArray | None, bool]] = []
        # only R and D of every selection are kept: a result holds m × m matrices
        selections: dict[tuple[str, int], dict[str, IntArray] | None] = {}
        start = clock()
        for code in stage.readings:
            readings = Readings.from_code(code)
            for p in stage.ps:
                kept_sets = _sets(
                    select_eps_cis(fit.step.matrix, y_t, config, p=p, readings=readings)
                )
                selections[(code, p)] = kept_sets
                if kept_sets is None:
                    cell.events.append(
                        f"fold {number + 1}: ε-CIS {code} p = {p} is undefined on T (ε ≤ 0)"
                    )
                for name in ("R", "D"):
                    chosen = None if kept_sets is None else kept_sets[name]
                    subsets.append((sample(name, code, p), chosen, True))
        seconds["eps-cis"] += clock() - start

        start = clock()
        for name in stage.baselines:
            key = f"{number}/{name}"
            if cached_baselines is not None and key in cached_baselines:
                kept = np.asarray(cached_baselines[key], dtype=np.int64)
            else:
                own = seeded_params(name, rng(BASELINE_STREAM, number))
                kept = select_baseline(name, fit.step.matrix, y_t, own)
            cell.baseline_subsets[key] = kept
            subsets.append((sample(BASELINE_LABELS[name]), kept, False))
        seconds["baselines"] += clock() - start

        start = clock()
        if stage.whole:
            whole = sample(WHOLE)
            whole.size += fit.part.m
            whole.share += 1.0
            for k, rule in rules:
                whole.pooled[(k, rule)][held_out] = knn_predict(fit.rho_v, y_t, k, rule)
        for target, subset, from_eps_cis in subsets:
            usable = subset is not None and subset.size > 0
            if usable:
                assert subset is not None
                index = np.sort(subset)
                columns, y_s = fit.rho_v[:, index], y_t[index]
                target.size += index.size
                target.share += index.size / fit.part.m
            else:
                columns, y_s = fit.rho_v, y_t
                target.fallbacks += 1
                if subset is not None:
                    cell.events.append(
                        f"fold {number + 1}: {_label(target)} is empty; T predicts instead"
                    )
                elif not from_eps_cis:  # pragma: no cover - a baseline always returns a subset
                    raise AssertionError(target.method)
            for k, rule in rules:
                target.pooled[(k, rule)][held_out] = knn_predict(columns, y_s, k, rule)
        seconds["predict"] += clock() - start

        start = clock()
        for code, p in stage.random:
            sets = selections[(code, p)]
            fold_rng = rng(_stream_of(stage, code, p), number)
            for name in ("R", "D"):
                chosen = None if sets is None else sets[name]
                size = fit.part.m if chosen is None else chosen.size
                draws = random_subsets(fold_rng, np.arange(fit.part.m), size, stage.draws)
                for rule in (TieRule.AVERAGE, TieRule.INDEX):
                    if rule is TieRule.INDEX and not stage.legacy_rule:
                        continue
                    pooled = draw_pooled.setdefault(
                        (code, p, name, rule), np.full((stage.draws, m), np.nan)
                    )
                    for d, subset in enumerate(draws):
                        if chosen is None or subset.size == 0:
                            pooled[d, held_out] = knn_predict(fit.rho_v, y_t, 1, rule)
                            draw_fallbacks[(code, p, f"{name}|{rule}")] = (
                                draw_fallbacks.get((code, p, f"{name}|{rule}"), 0) + 1
                            )
                        else:
                            pooled[d, held_out] = knn_predict(
                                fit.rho_v[:, subset], y_t[subset], 1, rule
                            )
        seconds["random"] += clock() - start

    y = dataset.y
    for found in samples.values():
        for (k, rule_name), pooled in found.pooled.items():
            measured = _pooled_scores(y, pooled)
            cell.rows.append(
                {
                    "dataset": dataset_id,
                    "seed": seed,
                    "stage": stage.name,
                    "method": found.method,
                    "variant": found.variant,
                    "p": found.p,
                    "k": k,
                    "tie_rule": str(rule_name),
                    "mae": measured.mae,
                    "rmse": measured.rmse,
                    "r2": measured.r2,
                    "train_size": found.size / FOLDS,
                    "share_kept": found.share / FOLDS,
                    "fallbacks": found.fallbacks,
                }
            )
            if k == 1:
                key = key_of(found.method, found.variant, found.p, k, str(rule_name))
                cell.predictions[key] = pooled
    for (code, p, name, rule_name), pooled in draw_pooled.items():
        ref = _pooled_scores(y, samples[(name, code, p)].pooled[(1, rule_name)])
        draw_scores: list[Scores] = [_pooled_scores(y, row) for row in pooled]
        cell.random.append(
            {
                "dataset": dataset_id,
                "seed": seed,
                "stage": stage.name,
                "set": name,
                "variant": code,
                "p": p,
                "k": 1,
                "tie_rule": str(rule_name),
                "draws": stage.draws,
                "mae": ref.mae,
                "as_good_mae": sum(at_least_as_good(s, ref, "MAE") for s in draw_scores),
                "as_good_rmse": sum(at_least_as_good(s, ref, "RMSE") for s in draw_scores),
                "as_good_r2": sum(at_least_as_good(s, ref, "R²") for s in draw_scores),
                "random_mae_mean": float(np.mean([s.mae for s in draw_scores])),
                "random_mae_median": float(np.median([s.mae for s in draw_scores])),
                "fallbacks": draw_fallbacks.get((code, p, f"{name}|{rule_name}"), 0),
            }
        )
    cell.seconds = {name: round(value, 6) for name, value in seconds.items()}
    cell.seconds["total"] = round(sum(seconds.values()), 6)
    return cell


def _sets(result: EpsCISResult | None) -> dict[str, IntArray] | None:
    """R and D of a result (copies, so that the result itself can be freed)."""
    if result is None:
        return None
    return {
        "R": np.array(result.selected, dtype=np.int64),
        "D": np.array(result.reduced, dtype=np.int64),
    }


def stage_key(stage: Stage, base: ExperimentConfig | None = None) -> str:
    """A short hash of the stage's settings and configuration (part of the cache key)."""
    config = stage.config(base or ExperimentConfig())
    text = json.dumps(
        {"stage": stage.settings(), "config": config.model_dump(mode="json")},
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def with_draws(stage: Stage, draws: int) -> Stage:
    """The stage with another number of random draws (the tests use few)."""
    return replace(stage, draws=draws)


def stage_names(text: str | Sequence[str]) -> tuple[str, ...]:
    """``main,no-class`` or ``all`` → the stage names, in their order."""
    names = [text] if isinstance(text, str) else list(text)
    chosen = [part.strip() for name in names for part in name.split(",") if part.strip()]
    if not chosen or "all" in chosen:
        return tuple(STAGES)
    unknown = [name for name in chosen if name not in STAGES]
    if unknown:
        raise ValueError(f"unknown stage {unknown[0]!r}; choose from {', '.join(STAGES)}, all")
    return tuple(name for name in STAGES if name in chosen)


__all__ = [
    "BASELINE_LABELS",
    "BASELINE_TIES",
    "DRAWS",
    "FOLDS",
    "NEIGHBOURS",
    "PS",
    "STAGES",
    "VARIANTS",
    "WHOLE",
    "Cell",
    "Stage",
    "key_of",
    "load_dataset",
    "run_cell",
    "stage_key",
    "stage_names",
    "with_draws",
]
