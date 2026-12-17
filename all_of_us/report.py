"""Step ``report``: held-out accuracy of both arms and their paired comparison."""

from __future__ import annotations

from dataclasses import dataclass
import logging
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from scipy import stats

from all_of_us import held_out_comparison, probability_calibration
from all_of_us.config import ARMS, WorkspaceConfig
from all_of_us.held_out import (
    BOOTSTRAP_RESAMPLES,
    HeldOutCell,
    HeldOutTrait,
    STACKING_SPLITS,
    baseline_scores,
    evaluated_counts,
    evaluation_cells,
    held_out_rows,
    partial_r2,
    partial_r2_tables,
    partition_hidden,
    scored_folds,
    stacked_scores,
)
from all_of_us.held_out_comparison import PairedComparison, auc_components, paired_delta_auc, paired_delta_r2
from all_of_us.output_tables import ACCURACY, COMPARISON, PANEL, QUARANTINED, Rows, UNCERTIFIED, number_text, shown_counts, write_tables
from all_of_us.people import Cohort, read_cohort
from all_of_us.phenotypes import is_small
from all_of_us.run import Run
from all_of_us.score import Scores, read_scores
from sv_pgs._typing import F64Array, I64Array
from sv_pgs.config import TraitType
from sv_pgs.content_identity import bytes_digest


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


def fold_weighted(values: Sequence[tuple[int, float]]) -> float:
    """The n-weighted mean of per-fold values: each fold's own model on its own fold, never one pooled correlation of
    the K folds' differently scaled predictors (``held_out_comparison``)."""
    counts = np.array([count for count, _value in values], dtype=np.float64)
    return float(np.dot(counts, [value for _count, value in values]) / counts.sum()) if counts.sum() else float("nan")


def fold_combined(comparisons: Sequence[tuple[int, PairedComparison]]) -> PairedComparison:
    """Per-fold paired estimates combined with weights n_f / n and their variances in quadrature. The folds' models share training
    rows, and the covariance that gives is left out: a biobank-scale fit never forms what it needs."""
    counts = np.array([count for count, _comparison in comparisons], dtype=np.float64)
    weights = counts / counts.sum()
    estimate = float(np.dot(weights, [comparison.estimate for _count, comparison in comparisons]))
    standard_error = float(np.sqrt(np.dot(weights**2, [comparison.standard_error**2 for _count, comparison in comparisons])))
    return held_out_comparison.comparison_from_estimate(estimate, standard_error)


PROPER_SCORES = ("log_loss", "brier", "log_likelihood_gain", "brier_reduction")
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


def _held_out_metric(metric: str, fold: _Reading, arm: int) -> float:
    """One arm's held-out ``metric`` on one fold's rows. One of the frozen calibrated logits is NaN on a fold whose calibration
    has no maximum."""
    targets, frozen = fold.targets, fold.frozen[arm]
    if metric in ("log_loss", "brier", "calibration_intercept", "calibration_slope") and not np.all(np.isfinite(frozen)):
        return float("nan")
    if metric in ("log_loss", "brier"):
        return float(np.mean(probability_calibration.proper_scores(targets, frozen)[metric]))
    if metric in ("calibration_intercept", "calibration_slope"):
        # Descriptive: the outcome's logistic fit on the frozen logit over the evaluated rows (intercept 0 and slope 1
        # where the frozen probabilities are calibrated there). It never changes a frozen probability or a proper score.
        try:
            intercept, slope = held_out_comparison.logistic_recalibration_coefficients(frozen, targets)
        except held_out_comparison.RecalibrationSeparationError:
            return float("nan")
        return float(intercept if metric == "calibration_intercept" else slope)
    if metric in ("auc", "pgs_auc"):
        return auc_components(targets, (fold.linear if metric == "auc" else fold.genetic)[arm]).auc
    if metric == "r2":
        return partial_r2(targets, fold.linear[arm], np.ones((targets.shape[0], 1)))
    if metric == "pgs_partial_r2":
        return partial_r2(targets, fold.genetic[arm], fold.covariates)
    raise ValueError(f"unknown metric {metric!r}")


def _paired(metric: str, fold: _Reading) -> PairedComparison:
    """One fold's paired comparison of the arms on its held-out rows, in ARMS' order: positive favours ``with_sv``. One of the
    frozen probabilities is NaN on a fold whose calibration has no maximum."""
    if metric in ("log_likelihood_gain", "brier_reduction"):
        if not np.all(np.isfinite(fold.frozen)):
            return PairedComparison(float("nan"), float("nan"), float("nan"))
        return probability_calibration.paired_frozen_gain(
            fold.targets, *fold.frozen, fold.families, metric="log_loss" if metric == "log_likelihood_gain" else "brier"
        )
    if metric in ("delta_auc", "delta_pgs_auc"):
        return paired_delta_auc(fold.targets, *(fold.linear if metric == "delta_auc" else fold.genetic), fold.families)
    if metric == "delta_pgs_partial_r2":
        return paired_delta_r2(fold.targets, *fold.genetic, fold.covariates, fold.families)
    raise ValueError(f"unknown comparison {metric!r}")


def _primary_influence(metric: str, fold: _Reading) -> F64Array:
    """The per-person influence of ``_paired``'s ``metric`` on one fold's rows, which its standard error is made from
    (``held_out_comparison.clustered_standard_error``)."""
    if metric == "log_likelihood_gain":
        return probability_calibration.frozen_gain_influence(fold.targets, *fold.frozen, metric="log_loss")[1]
    if metric == "delta_auc":
        return held_out_comparison.delta_auc_influence(fold.targets, *fold.linear)[1]
    if metric == "delta_pgs_partial_r2":
        return held_out_comparison.delta_r2_influence(fold.targets, *fold.genetic, fold.covariates)[1]
    raise ValueError(f"no primary influence for {metric!r}")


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
    tests: dict[str, PairedComparison] = {}
    influences: list[F64Array] = []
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
            comparison = _paired(metric, reading.at(rows))
            if np.isfinite(comparison.z_score) and comparison.standard_error > 0:
                tests[name] = comparison
                influence = np.zeros(reading.targets.shape[0])
                influence[rows] = _primary_influence(metric, reading.at(rows))
                influences.append(influence)
        heads.append((name, *counts, metric, shown))
    z = np.array([comparison.z_score for comparison in tests.values()])
    adjusted = dict(zip(tests, held_out_comparison.hommel_adjusted(stats.norm.sf(z))))
    table = []
    for name, *head, shown in heads:
        found = tests.get(name) if shown else None
        values = () if found is None else (found.estimate, found.standard_error, found.z_score, stats.norm.sf(found.z_score), adjusted[name])
        table.append(PANEL.row(name, *head, *values, notes=(number_text(weights[name]),)))
    summary: dict[str, Any] = {"primary_fold": panel.primary_fold, "left_out": [name for name in cohort.trait_names if name not in tests]}
    weight = np.array([weights[name] for name in tests])
    if weight.sum() > 0:
        statistic = held_out_comparison.panel_z(z, weight, held_out_comparison.influence_correlation(influences, cohort.families))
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


def _comparison_row(keys: Sequence[str], metric: str, certified: str, folds: Sequence[_Reading], counts: tuple[str, str]) -> tuple[Any, ...]:
    """COMPARISON's row of ``metric`` over a cell's ``folds``, blank without any. The covariance that shared training rows give the
    folds is not estimated, so several folds have no z or p."""
    if not folds:
        return COMPARISON.row(*keys, *counts, metric, notes=("", certified))
    combined = fold_combined([(fold.targets.shape[0], _paired(metric, fold)) for fold in folds])
    test, inference = ("", ""), "descriptive_cross_fit"
    if len(folds) == 1:
        test = (combined.z_score, 2.0 * stats.norm.sf(abs(combined.z_score)))
        inference = "conditional_on_fitted_models" if np.isfinite(combined.z_score) else "undefined"
    return COMPARISON.row(*keys, *counts, metric, combined.estimate, combined.standard_error, *test, notes=(inference, certified))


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
        for index, arm in enumerate(ARMS):
            for metric in metrics:
                folds, counts = read[metric in PROPER_SCORES]
                value = fold_weighted([(fold.targets.shape[0], _held_out_metric(metric, fold, index)) for fold in folds])
                accuracy.append(ACCURACY.row(name, arm, cell, level, *counts, metric, value))
        if cell in ("all", "ancestry"):
            comparison += [_comparison_row((name, cell, level), metric, certified, *read[metric in PROPER_SCORES]) for metric in compared]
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
        cohort.families, cohort.folds, cohort.ancestry, run.config.seed, BOOTSTRAP_RESAMPLES, run.budget.host_bytes // 2,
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
            f"{BOOTSTRAP_RESAMPLES} family-clustered bootstrap resamples of the held-out people within each fold, every method "
            "and trait on the same resamples; conditional on the fitted models and on each stacked score's weights, which are "
            f"cross-fitted over {STACKING_SPLITS} parts of each fold's held-out families and never fitted on the person scored."
        ),
    }
