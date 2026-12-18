"""Step ``report``: held-out accuracy of both arms and their paired comparison."""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
import logging
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from scipy import stats

from all_of_us import held_out_comparison, probability_calibration
from all_of_us.config import ARMS, WorkspaceConfig
from all_of_us.held_out import (
    HeldOutCell,
    HeldOutTrait,
    STACKING_SPLITS,
    baseline_scores,
    evaluated_counts,
    evaluation_cells,
    held_out_rows,
    partial_r2_tables,
    partition_hidden,
    scored_folds,
    stacked_scores,
)
from all_of_us.held_out_comparison import Measured, auc, covariance, mean_of, partial_r2s, weighted_sum
from all_of_us.output_tables import ACCURACY, COMPARISON, PANEL, QUARANTINED, Rows, UNCERTIFIED, number_text, shown_counts, write_tables
from all_of_us.people import Cohort, read_cohort
from all_of_us.phenotypes import is_small
from all_of_us.run import Run
from all_of_us.score import Scores, read_scores
from sv_pgs._typing import F64Array, I64Array
from sv_pgs.config import TraitType
from sv_pgs.finished import bytes_digest


LOGGER = logging.getLogger(__name__)
NULL_VARIANCE = 1e-12
"""An arm whose held-out genetic score varies by no more than this, in the outcome's units squared, scores everyone alike: its fits found
no genetic signal. It is the threshold of the pre-registered test of SV gain, where the least variance of a pair that counted was 1.3e-11
(benchmarks/bench_real/SV_GAIN_PRESPEC.txt). The two collapsed fits seen so far had effects of mean 2.8e-21 and 5.4e-18."""


def _without_signal(readings: Mapping[str, _Reading]) -> dict[str, list[str]]:
    """Each trait of ``readings`` with an arm that found no genetic signal (NULL_VARIANCE), and its arms that did not. The difference of
    such a pair of arms is no measure of what structural variants add, whatever the tables say of it."""
    found = {}
    for trait, reading in readings.items():
        genetic = reading.genetic[:, np.isfinite(reading.targets)]
        if arms := [arm for arm, scores in zip(ARMS, genetic) if scores.size and not np.var(scores) > NULL_VARIANCE]:
            LOGGER.warning("workspace pipeline: the fits of %s found no genetic signal in %s; its comparison of the arms is no test of SVs", trait, ", ".join(arms))
            found[trait] = arms
    return found


COMPARED = {
    "delta_auc": "auc", "delta_pgs_auc": "pgs_auc", "delta_pgs_partial_r2": "pgs_partial_r2", "log_likelihood_gain": "log_loss", "brier_reduction": "brier",
}
"""Each comparison of the arms and the metric that it is a difference of."""
LOSSES = ("log_loss", "brier")
"""The metrics that are smaller for the better score."""
PROPER_SCORES = (*LOSSES, *(comparison for comparison, metric in COMPARED.items() if metric in LOSSES))
"""The metrics of a disease's frozen probabilities, which a fold with one outcome class still has (``report_step``)."""


def _proper_folds(nonempty: Sequence[I64Array], scored: Sequence[I64Array], targets: F64Array, binary: bool) -> Sequence[I64Array]:
    """The folds a cell's frozen-probability metrics are read on: every nonempty one, or ``scored``, the other metrics' folds,
    where the two sets differ by 1 to 20 rows, cases or controls. Each row of a cell shows its own metric's counts, so a reader
    could subtract them."""
    wide_rows, wide_cases = evaluated_counts(nonempty, targets, binary)
    narrow_rows, narrow_cases = evaluated_counts(scored, targets, binary)
    left_out = [wide_rows - narrow_rows]
    if binary:
        assert wide_cases is not None and narrow_cases is not None
        left_out += [wide_cases - narrow_cases, (wide_rows - wide_cases) - (narrow_rows - narrow_cases)]
    return scored if any(map(is_small, left_out)) else nonempty


@dataclass(frozen=True, slots=True)
class _Reading:
    """One trait's held-out people as the report reads them: outcome (NaN off the held-out rows), own covariates and families by
    row, and both arms' linear predictors, genetic scores and calibrated logits [arms, rows], each person's from the model that
    held them out. The calibration is that model's own reserved families': another fold's model trained on this fold's labels."""

    binary: bool
    targets: F64Array
    covariates: F64Array
    families: I64Array
    linear: F64Array
    genetic: F64Array
    frozen: F64Array

    @classmethod
    def of(cls, cohort: Cohort, scores: Scores, trait: int) -> _Reading:
        return cls(
            cohort.trait_types[trait] == TraitType.BINARY, np.where(held_out_rows(cohort, trait), cohort.targets[:, trait], np.nan),
            cohort.covariates[:, cohort.covariate_columns[trait]], cohort.families, scores.held_out_linear_predictor[:, :, trait],
            scores.held_out_genetic[:, :, trait], scores.held_out_calibrated_logits[:, :, trait],
        )

    def at(self, rows: I64Array) -> _Reading:
        return _Reading(
            self.binary, self.targets[rows], self.covariates[rows], self.families[rows], self.linear[:, rows], self.genetic[:, rows], self.frozen[:, rows]
        )


def _metrics(binary: bool, calibrated: bool) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """The metrics of accuracy.tsv and of comparison.tsv; those of a disease's frozen probabilities where the run is ``calibrated``.
    A disease's pgs_partial_r2 is a quantitative trait's, so each compares with LDpred2 (bench_real/aou_rivals.py) on one scale."""
    if not binary:
        return ("r2", "pgs_partial_r2"), ("delta_pgs_partial_r2",)
    ranked, compared = ("auc", "pgs_auc", "pgs_partial_r2"), ("delta_auc", "delta_pgs_auc")
    if not calibrated:
        return ranked, compared
    return (*ranked, "log_loss", "brier", "calibration_intercept", "calibration_slope"), (*compared, "log_likelihood_gain", "brier_reduction")


def _frozen_metric(metric: str, fold: _Reading, logits: F64Array) -> Measured:
    """One arm's ``metric`` of the frozen calibrated ``logits``, NaN on a fold whose calibration has no maximum."""
    value = math.nan
    if np.all(np.isfinite(logits)):
        if metric in LOSSES:
            return mean_of(probability_calibration.proper_scores(fold.targets, logits)[metric], fold.families)
        # Descriptive: the outcome's logistic fit on the frozen logit over the evaluated rows (intercept 0 and slope 1
        # where the frozen probabilities are calibrated there). It never changes a frozen probability or a proper score.
        with contextlib.suppress(held_out_comparison.RecalibrationSeparationError):
            intercept, slope = held_out_comparison.logistic_recalibration_coefficients(logits, fold.targets)
            value = float(intercept if metric == "calibration_intercept" else slope)
    families = np.unique(fold.families)
    return Measured(value, families, np.full(families.size, np.nan))


def _measured(metric: str, fold: _Reading) -> list[Measured]:
    """Both arms' held-out ``metric`` on one fold's rows, in ARMS' order."""
    if metric in ("auc", "pgs_auc"):
        return [auc(fold.targets, scores, fold.families) for scores in (fold.linear if metric == "auc" else fold.genetic)]
    if metric == "r2":
        return partial_r2s(fold.targets, fold.linear, np.ones((fold.targets.shape[0], 1)), fold.families)
    if metric == "pgs_partial_r2":
        return partial_r2s(fold.targets, fold.genetic, fold.covariates, fold.families)
    return [_frozen_metric(metric, fold, logits) for logits in fold.frozen]


def _over_folds(metric: str, folds: Sequence[_Reading]) -> list[Measured]:
    """Both arms' ``metric`` over ``folds``, each fold's own model on its own fold, weighted by its rows: never one pooled correlation of
    the folds' differently scaled predictors (``held_out_comparison``). The folds' models share training rows, and the covariance that
    gives is left out: a biobank-scale fit never forms what it needs."""
    counts = np.array([fold.targets.shape[0] for fold in folds], dtype=np.float64)
    return [weighted_sum(found, counts / counts.sum()) for found in zip(*(_measured(metric, fold) for fold in folds))]


def _gain(comparison: str, arms: Sequence[Measured]) -> Measured:
    """How much better ``with_sv`` predicts by a ``comparison``, from both arms' metric (COMPARED)."""
    without, with_sv = arms
    return without - with_sv if COMPARED[comparison] in LOSSES else with_sv - without


def report_inputs(config: WorkspaceConfig) -> dict[str, Any]:
    """What the report reads beyond its upstream steps: the pre-registered panel and each baseline file's digest
    (BASELINE_DIRECTORY), so a baseline placed in the run after its report makes the report again."""
    directory = config.baselines()
    return {
        "panel": None if config.panel is None else [config.panel.primary_fold, [list(weight) for weight in config.panel.weights]],
        "baselines": {path.stem: bytes_digest(path) for path in sorted(directory.glob("*.npz"))} if directory.is_dir() else {},
    }


def _panel_rows(run: Run, cohort: Cohort, readings: Sequence[_Reading], quarantined: Mapping[str, Any]) -> tuple[Rows, dict[str, Any]]:
    """The rows of PANEL and its summary: the pre-registered one-sided test that the ``with_sv`` arm predicts better, on the
    config's frozen primary fold.

    A disease's test is its gain in log likelihood of the frozen probabilities (its delta AUC where the run has none), a
    quantitative trait's its delta partial r^2. One outer fold makes each z exact conditional on that fold's models; more would
    need each arm's posterior covariance. The panel's z is w'z / sqrt(w'Rw), with the frozen weights w and R the correlation of
    the traits' family-summed influences. A trait without a defined test leaves the panel and is named in the summary. A row
    shows what accuracy.tsv shows of its fold; the panel's z counts the trait either way."""
    panel = run.config.panel
    assert panel is not None
    weights = dict(panel.weights)
    tests: dict[str, Measured] = {}
    heads: list[tuple[str, str, str, str, bool]] = []
    for trait, (name, reading) in enumerate(zip(cohort.trait_names, readings)):
        rows = np.flatnonzero(np.isfinite(reading.targets) & (cohort.folds == panel.primary_fold))
        count, cases = evaluated_counts([rows], reading.targets, reading.binary)
        hidden = partition_hidden(evaluation_cells(cohort, trait, run.config.fold_count), reading.targets, reading.binary)
        counts, shown = shown_counts(count, cases, hidden.get(("fold", str(panel.primary_fold))))
        metric = "delta_pgs_partial_r2" if not reading.binary else "log_likelihood_gain" if run.config.calibration_fraction else "delta_auc"
        if name in quarantined:
            metric = "quarantined"
        elif count and (cases is None or min(cases, count - cases) >= 2):
            gain = _gain(metric, _measured(COMPARED[metric], reading.at(rows)))
            if np.isfinite(gain.z_score) and gain.standard_error > 0:
                tests[name] = gain
        heads.append((name, *counts, metric, shown))
    z = np.array([gain.z_score for gain in tests.values()])
    adjusted = dict(zip(tests, held_out_comparison.hommel_adjusted(stats.norm.sf(z))))
    table = []
    for name, *head, shown in heads:
        found = tests.get(name) if shown else None
        values = () if found is None else (found.estimate, found.standard_error, found.z_score, stats.norm.sf(found.z_score), adjusted[name])
        table.append(PANEL.row(name, *head, *values, notes=(number_text(weights[name]),)))
    summary: dict[str, Any] = {"primary_fold": panel.primary_fold, "left_out": [name for name in cohort.trait_names if name not in tests]}
    weight = np.array([weights[name] for name in tests])
    if weight.sum() > 0:
        between = covariance(list(tests.values()))
        spread = np.sqrt(np.diag(between))
        statistic = held_out_comparison.panel_z(z, weight, between / np.outer(spread, spread))
        summary.update(panel_z=statistic, panel_p_one_sided=float(stats.norm.sf(statistic)), traits_in_panel=list(tests))
        table.append(PANEL.row("panel", "", "", "weighted_z", "", "", statistic, stats.norm.sf(statistic)))
    return table, summary


def _cell_folds(held: HeldOutCell, reading: _Reading, hidden: str | None) -> dict[bool, tuple[list[_Reading], tuple[str, str]]]:
    """The folds of a report cell that a metric is read on and the counts its row shows, by whether it is one of PROPER_SCORES. No
    folds where the cell is ``hidden`` or where they hold too few rows, cases or controls (``values_shown``)."""
    targets, binary = reading.targets, reading.binary
    counts, shown = shown_counts(*evaluated_counts(held.folds, targets, binary), hidden)
    if not shown:
        return dict.fromkeys((False, True), ([], counts))
    scored = scored_folds(held, targets, binary)
    read = {}
    for proper, folds in ((False, scored), (True, _proper_folds([rows for rows in held.folds if rows.shape[0]], scored, targets, binary))):
        counts, shown = shown_counts(*evaluated_counts(folds, targets, binary), None)
        read[proper] = ([reading.at(rows) for rows in folds] if shown else [], counts)
    return read


def _comparison_row(keys: Sequence[str], metric: str, certified: str, gain: Measured | None, fold_count: int, counts: tuple[str, str]) -> tuple[Any, ...]:
    """COMPARISON's row of ``metric``, blank without a ``gain`` to show. The covariance that shared training rows give the folds is not
    estimated, so several folds have no z or p."""
    if gain is None:
        return COMPARISON.row(*keys, *counts, metric, notes=("", certified))
    test, inference = ("", ""), "descriptive_cross_fit"
    if fold_count == 1:
        test = (gain.z_score, 2.0 * stats.norm.sf(abs(gain.z_score)))
        inference = "conditional_on_fitted_models" if np.isfinite(gain.z_score) else "undefined"
    return COMPARISON.row(*keys, *counts, metric, gain.estimate, gain.standard_error, *test, notes=(inference, certified))


def _trait_rows(run: Run, cohort: Cohort, trait: int, reading: _Reading, certified: str) -> tuple[Rows, Rows]:
    """One trait's rows of ACCURACY, over every report cell, and of COMPARISON, over all its held-out rows and each ancestry
    group: a fold is one term of every cell's sum, and the halves split the measurement, not the population."""
    name = cohort.trait_names[trait]
    metrics, compared = _metrics(reading.binary, bool(run.config.calibration_fraction))
    cells = evaluation_cells(cohort, trait, run.config.fold_count)
    hidden = partition_hidden(cells, reading.targets, reading.binary)
    accuracy, comparison = [], []
    for cell, level, held in cells:
        read = _cell_folds(held, reading, hidden.get((cell, level)))
        found = {metric: _over_folds(metric, folds) for metric in metrics if (folds := read[metric in PROPER_SCORES][0])}
        for index, arm in enumerate(ARMS):
            for metric in metrics:
                value = found[metric][index].estimate if metric in found else math.nan
                accuracy.append(ACCURACY.row(name, arm, cell, level, *read[metric in PROPER_SCORES][1], metric, value))
        for metric in compared if cell in ("all", "ancestry") else ():
            folds, counts = read[metric in PROPER_SCORES]
            gain = _gain(metric, found[COMPARED[metric]]) if folds else None
            comparison.append(_comparison_row((name, cell, level), metric, certified, gain, len(folds), counts))
    return accuracy, comparison


def _held_out_trait(run: Run, cohort: Cohort, trait: int, reading: _Reading, structural: F64Array, baselines: Mapping[str, F64Array]) -> HeldOutTrait:
    """What ``partial_r2_tables`` reads of one trait: the genetic scores of the arms, of each baseline that scored it and of each
    stacked one (``stacked_scores``)."""
    evaluated = cohort.evaluated_folds(trait, run.config.fold_count)
    methods = dict(zip(ARMS, reading.genetic))
    methods |= {baseline: values[:, trait] for baseline, values in baselines.items() if np.isfinite(values[:, trait]).any()}
    methods |= stacked_scores(
        reading.targets, reading.covariates, methods, structural[:, trait], cohort.families, cohort.folds, evaluated, run.config.seed
    )
    return HeldOutTrait(cohort.trait_names[trait], reading.binary, reading.targets, reading.covariates, methods, evaluated)


def report_step(run: Run, directory: Path) -> dict[str, Any]:
    """The tables of both arms' held-out accuracy, their paired comparison and every method's partial r^2 (``output_tables``),
    per trait over all held-out rows, each fold, ancestry group and half. Each fold is read with its own model and weighted by
    its rows (``_Reading``)."""
    cohort = read_cohort(run)
    scores = read_scores(run)
    quarantined = run.summary("score")["quarantined"]
    uncertified = run.summary("score")["uncertified"]
    readings = [_Reading.of(cohort, scores, trait) for trait in range(len(cohort.trait_names))]
    reported = [trait for trait, name in enumerate(cohort.trait_names) if name not in quarantined]
    rows = [_trait_rows(run, cohort, trait, readings[trait], "no" if cohort.trait_names[trait] in uncertified else "yes") for trait in reported]
    baselines, refused_baselines = baseline_scores(run, cohort)
    held_out_tables, incomplete = partial_r2_tables(
        [_held_out_trait(run, cohort, trait, readings[trait], scores.held_out_structural, baselines) for trait in reported],
        cohort.families, cohort.folds, cohort.ancestry,
    )
    tables = {
        ACCURACY.name: [row for accuracy, _comparison in rows for row in accuracy],
        COMPARISON.name: [row for _accuracy, comparison in rows for row in comparison],
        QUARANTINED.name: [(name, "; ".join(arms)) for name, arms in quarantined.items()],
        UNCERTIFIED.name: [(name, "; ".join(arms)) for name, arms in uncertified.items()],
        **held_out_tables,
    }
    panel_summary: dict[str, Any] | str = "no pre-registered panel in the run config"
    if run.config.panel is not None:
        tables[PANEL.name], panel_summary = _panel_rows(run, cohort, readings, quarantined)
    return {
        **write_tables(directory, tables),
        "quarantined": sorted(quarantined),
        "uncertified": sorted(uncertified),
        "no_genetic_signal": _without_signal({cohort.trait_names[trait]: readings[trait] for trait in reported}),
        "panel": panel_summary,
        "baselines": sorted(baselines),
        "baselines_refused": refused_baselines,
        "baselines_incomplete": incomplete,
        "comparison_inference": (
            "Standard errors are conditional on fitted models. Multi-fold comparisons are descriptive: "
            "shared-training covariance is not estimated, so combined z and p-values are omitted."
        ),
        "partial_r2_inference": (
            "Errors are summed within each family of the held-out people, for every method and trait on the same people; conditional "
            "on the fitted models and on each stacked score's weights, which are "
            f"cross-fitted over {STACKING_SPLITS} parts of each fold's held-out families and never fitted on the person scored."
        ),
    }
