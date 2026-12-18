"""Step ``report``: the held-out accuracy of both arms and of every baseline, and their paired comparisons."""

from __future__ import annotations

import contextlib
import dataclasses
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
    EVERYBODY,
    HeldOutCell,
    MAIN,
    STACKING_SPLITS,
    Tested,
    across_traits,
    baseline_scores,
    evaluated_counts,
    evaluation_cells,
    held_out_rows,
    listed_people,
    method_pairs,
    partition_hidden,
    scored_folds,
    stacked_scores,
)
from all_of_us.held_out_comparison import (
    Measured,
    auc,
    covariance,
    liability_scale,
    mean_of,
    partial_r2_interval,
    partial_r2s,
    relative_gain,
    summand,
    weighted_sum,
    with_interval,
)
from all_of_us.output_tables import ACCURACY, COMPARISON, PANEL, QUARANTINED, Rows, UNCERTIFIED, number_text, shown_counts, values_shown, write_tables
from all_of_us.people import Cohort, read_cohort
from all_of_us.small_counts import is_small
from all_of_us.run import Run
from all_of_us.score import Scores, read_scores
from sv_pgs._typing import BoolArray, F64Array, I64Array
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
    "auc": "delta_auc", "pgs_auc": "delta_pgs_auc", "pgs_partial_r2": "delta_pgs_partial_r2", "log_loss": "log_likelihood_gain", "brier": "brier_reduction",
}
"""Each metric that two methods are compared by, and the name of their difference."""
LOSSES = ("log_loss", "brier")
"""The metrics of a disease's frozen probabilities that are smaller for the better method. A fold with one outcome class still has them
(``_cell_folds``)."""


def _few_apart(wide: tuple[int, int | None], narrow: tuple[int, int | None]) -> bool:
    """Whether some of a trait's people (``evaluated_counts``) are 1 to 20 rows, cases or controls fewer than all of them: a reader who learns both
    counts could subtract them."""
    (rows, cases), (fewer_rows, fewer_cases) = wide, narrow
    left_out = [rows - fewer_rows]
    if cases is not None and fewer_cases is not None:
        left_out += [cases - fewer_cases, (rows - cases) - (fewer_rows - fewer_cases)]
    return any(map(is_small, left_out))


def _proper_folds(nonempty: Sequence[I64Array], scored: Sequence[I64Array], targets: F64Array, binary: bool) -> Sequence[I64Array]:
    """The folds a cell's frozen-probability metrics are read on: every nonempty one, or ``scored``, the other metrics' folds,
    where the two sets are ``_few_apart``: each row of a cell shows its own metric's counts."""
    return scored if _few_apart(evaluated_counts(nonempty, targets, binary), evaluated_counts(scored, targets, binary)) else nonempty


@dataclass(frozen=True, slots=True)
class _Reading:
    """One trait's held-out people as the report reads them: outcome (NaN off the held-out rows), own covariates and families by
    row; the genetic score [methods, rows] of each of ``methods``, the arms first; and both arms' linear predictors and calibrated logits
    [arms, rows]. Each person's are from the model that held them out. The calibration is that model's own reserved families':
    another fold's model trained on this fold's labels. ``main`` is who counts in the main number, None where the report has none."""

    binary: bool
    methods: tuple[str, ...]
    targets: F64Array
    covariates: F64Array
    families: I64Array
    genetic: F64Array
    linear: F64Array
    frozen: F64Array
    main: BoolArray | None

    @classmethod
    def of(cls, cohort: Cohort, scores: Scores, trait: int, main: BoolArray | None) -> _Reading:
        return cls(
            cohort.trait_types[trait] == TraitType.BINARY, ARMS, np.where(held_out_rows(cohort, trait), cohort.targets[:, trait], np.nan),
            cohort.covariates[:, cohort.covariate_columns[trait]], cohort.families, scores.held_out_genetic[:, :, trait],
            scores.held_out_linear_predictor[:, :, trait], scores.held_out_calibrated_logits[:, :, trait], main,
        )

    def beside(self, baselines: Mapping[str, F64Array], structural: F64Array, folds: I64Array, evaluated: Sequence[int], seed: int) -> _Reading:
        """With each of ``baselines`` that scored every held-out person, and what the arms add to it (``stacked_scores``)."""
        held = np.isfinite(self.targets)
        if not np.all(np.isfinite(self.genetic[:, held])):
            raise ValueError("an arm's genetic score is missing for a held-out person the report reads.")
        methods = dict(zip(ARMS, self.genetic)) | {name: values for name, values in baselines.items() if np.all(np.isfinite(values[held]))}
        methods |= stacked_scores(self.targets, self.covariates, methods, structural, self.families, folds, evaluated, seed)
        return dataclasses.replace(self, methods=tuple(methods), genetic=np.vstack(list(methods.values())))

    def at(self, rows: I64Array) -> _Reading:
        return dataclasses.replace(
            self, targets=self.targets[rows], covariates=self.covariates[rows], families=self.families[rows], genetic=self.genetic[:, rows],
            linear=self.linear[:, rows], frozen=self.frozen[:, rows], main=None if self.main is None else self.main[rows],
        )

    def of_metric(self, metric: str) -> tuple[str, ...]:
        """The methods that have ``metric``: all have a genetic score, whose metrics begin with ``pgs_``, and the arms alone a whole model."""
        return self.methods if metric.startswith("pgs_") else ARMS


def _metrics(binary: bool, calibrated: bool) -> tuple[str, ...]:
    """A trait's metrics; those of a disease's frozen probabilities where the run is ``calibrated``. A disease's pgs_partial_r2 is a
    quantitative trait's, so all compare on one scale."""
    if not binary:
        return "r2", "pgs_partial_r2"
    ranked = ("auc", "pgs_auc", "pgs_partial_r2")
    return (*ranked, *LOSSES, "calibration_intercept", "calibration_slope") if calibrated else ranked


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
    """Each method's held-out ``metric`` on one fold's rows, in the order of ``of_metric``."""
    if metric in ("auc", "pgs_auc"):
        return [auc(fold.targets, scores, fold.families) for scores in (fold.linear if metric == "auc" else fold.genetic)]
    if metric == "r2":
        return partial_r2s(fold.targets, fold.linear, np.ones((fold.targets.shape[0], 1)), fold.families)
    if metric == "pgs_partial_r2":
        return partial_r2s(fold.targets, fold.genetic, fold.covariates, fold.families)
    return [_frozen_metric(metric, fold, logits) for logits in fold.frozen]


def _over_folds(metric: str, folds: Sequence[_Reading]) -> list[Measured]:
    """Each method's ``metric`` over ``folds``, each fold's own model on its own fold, weighted by its rows: never one pooled correlation of
    the folds' differently scaled predictors (``held_out_comparison``). The folds' models share training rows, and the covariance that
    gives is left out: a biobank-scale fit never forms what it needs."""
    counts = np.array([fold.targets.shape[0] for fold in folds], dtype=np.float64)
    return [weighted_sum(found, counts / counts.sum()) for found in zip(*(_measured(metric, fold) for fold in folds))]


def _gain(metric: str, candidate: Measured, baseline: Measured) -> Measured:
    """How much better the ``candidate`` predicts than the ``baseline``, by the ``metric`` of each (COMPARED)."""
    return baseline - candidate if metric in LOSSES else candidate - baseline


def _inference(one: Measured, fold_count: int) -> str:
    """What the interval of ``one`` holds. Folds share training rows, and the covariance that gives is not estimated."""
    if fold_count > 1:
        return "descriptive_cross_fit"
    return "conditional_on_fitted_models" if np.isfinite(one.z_score) else "undefined"


def _main_people(config: WorkspaceConfig, cohort: Cohort) -> tuple[BoolArray | None, str]:
    """Who of the cohort counts in the main number, all but the config's ``left_out_people``, and what the report says of that list: never one of
    its IDs or how many there are. Nobody counts (None) without a list that names somebody of this run: a missing or wrong list would leave
    nobody out, and the number would look right."""
    path, again = config.left_out_people, "and start the run again with the same commit: only the report and the export are made again"
    if path is None:
        return None, f"no main number: the run config's left_out_people is null. Put the path of a list of research IDs there {again}"
    if not path.is_file():
        return None, f"no main number: the run config's left_out_people is no file on this machine. Correct the path {again}"
    listed = listed_people(path)
    main = np.array([one not in listed for one in cohort.research_ids], dtype=bool)
    if main.all():
        return None, f"no main number: nobody of this run is on the list left_out_people. Give it research IDs {again}"
    found = "" if listed <= set(cohort.research_ids) else " Some IDs of the list weren't found in this run."
    return main, "The people of the run config's left_out_people are left out." + found


def report_inputs(config: WorkspaceConfig) -> dict[str, Any]:
    """What the report reads beyond its upstream steps: the pre-registered panel, the digest of the list of people whom the main number leaves out and
    each baseline file's (BASELINE_DIRECTORY), so a list or a baseline that comes after the report makes the report again."""
    directory, left_out = config.baselines(), config.left_out_people
    return {
        "left_out_people": None if left_out is None else bytes_digest(left_out) if left_out.is_file() else "no file",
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
        metric = "pgs_partial_r2" if not reading.binary else "log_loss" if run.config.calibration_fraction else "auc"
        shown_metric = COMPARED[metric]
        if name in quarantined:
            shown_metric = "quarantined"
        elif count and (cases is None or min(cases, count - cases) >= 2):
            without, with_sv = _measured(metric, reading.at(rows))
            gain = _gain(metric, with_sv, without)
            if np.isfinite(gain.z_score) and gain.standard_error > 0:
                tests[name] = gain
        heads.append((name, *counts, shown_metric, shown))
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
    """The folds of a report cell that a metric is read on and the counts its row shows, by whether it is one of LOSSES. No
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


def _comparison(metric: str, candidate: Measured, baseline: Measured, fold_count: int) -> tuple[Any, ...]:
    """The values of a COMPARISON row by ``metric``: across several folds it is descriptive, with no z or p."""
    gain = _gain(metric, candidate, baseline)
    test = (gain.z_score, 2.0 * stats.norm.sf(abs(gain.z_score))) if fold_count == 1 else ("", "")
    relative = relative_gain(candidate, baseline) if metric == "pgs_partial_r2" else ("", "", "")
    return *with_interval(gain.estimate, gain.standard_error), *test, *relative, _inference(gain, fold_count)


UNREAD = Measured(math.nan, np.zeros(1, dtype=np.int64), np.full(1, math.nan))
"""A partial r^2 of too few people."""


def _tests(
    fold: _Reading, pairs: Sequence[tuple[str, str]], cell: tuple[str, str], trait: str, everybody: Mapping[str, Measured], converged: bool, silent: Sequence[str],
) -> tuple[list[Tested], bool]:
    """The tests of partial r^2 of ``pairs`` of methods in a report cell of one fold, on everybody and, where there is a main number, on its people; and
    whether these two are ``_few_apart``. ``silent`` are the arms that found no genetic signal in the trait. That takes it out of the comparison of
    the arms alone: against another method, a fit that finds nothing has to be seen."""
    cases = float(np.mean(fold.targets)) if fold.binary else None
    weight = fold.targets.size / liability_scale(cases)
    groups, few_apart = [(EVERYBODY, everybody, ())], False
    if fold.main is not None:
        rows = np.flatnonzero(fold.main)
        whole, kept = (evaluated_counts([chosen], fold.targets, fold.binary) for chosen in (np.arange(fold.main.size), rows))
        few_apart = _few_apart(whole, kept)
        if values_shown(*kept):
            groups.append((MAIN, dict(zip(fold.methods, _measured("pgs_partial_r2", fold.at(rows)))), ()))
        else:
            groups.append((MAIN, dict.fromkeys(fold.methods, UNREAD), ("too few people",)))
    tested = []
    for pair in pairs:
        why = () if converged else ("not converged",)
        if set(pair) == set(ARMS):
            why += tuple(f"no genetic signal in {arm}" for arm in silent)
        for people, found, unread in groups:
            candidate, baseline = (summand(found[method], cases) for method in pair)
            untested = () if unread or np.isfinite((candidate - baseline).z_score) else ("no test",)
            tested.append(Tested(pair, cell, trait, people, weight, candidate, baseline, (*why, *unread, *untested)))
    return tested, few_apart


def _trait_rows(
    run: Run, cohort: Cohort, trait: int, reading: _Reading, certified: str, silent: Sequence[str],
) -> tuple[Rows, Rows, list[Tested], list[tuple[str, str]]]:
    """One trait's rows of ACCURACY, over every report cell, and of COMPARISON, over all its held-out rows and each ancestry group (a
    fold is one term of every cell's sum, and the halves split the measurement, not the population), and its tested pairs of
    partial r^2 (``_tests``) and the cells whose main people are few apart from everybody, as ``across_traits`` reads them."""
    name = cohort.trait_names[trait]
    cells = evaluation_cells(cohort, trait, run.config.fold_count)
    hidden = partition_hidden(cells, reading.targets, reading.binary)
    accuracy, comparison, tested, few_apart = [], [], [], []
    for cell, level, held in cells:
        read = _cell_folds(held, reading, hidden.get((cell, level)))
        for metric in _metrics(reading.binary, bool(run.config.calibration_fraction)):
            folds, counts = read[metric in LOSSES]
            methods = reading.of_metric(metric)
            found = dict(zip(methods, _over_folds(metric, folds))) if folds else {}
            for method in methods:
                values: tuple[Any, ...] = ()
                if method in found:
                    one = found[method]
                    ends = partial_r2_interval(one) if metric.endswith("r2") else with_interval(one.estimate, one.standard_error)[2:]
                    values = (one.estimate, one.standard_error, *ends, _inference(one, len(folds)))
                accuracy.append(ACCURACY.row(name, method, cell, level, *counts, metric, *values))
            if metric not in COMPARED or cell not in ("all", "ancestry"):
                continue
            pairs = method_pairs(methods)
            for candidate, baseline in pairs:
                values = _comparison(metric, found[candidate], found[baseline], len(folds)) if found else ()
                comparison.append(COMPARISON.row(name, candidate, baseline, cell, level, *counts, COMPARED[metric], *values, notes=(certified,)))
            if metric == "pgs_partial_r2" and len(folds) == 1:
                more, few = _tests(folds[0], pairs, (cell, level), name, found, certified == "yes", silent)
                tested += more
                few_apart += [(cell, level)] * few
    return accuracy, comparison, tested, few_apart


def report_step(run: Run, directory: Path) -> dict[str, Any]:
    """The tables of every method's held-out accuracy and of their paired comparisons (``output_tables``), per trait over all held-out
    rows, each fold, ancestry group and half, and the traits combined. Each fold is read with its own model and weighted by its rows
    (``_Reading``)."""
    cohort = read_cohort(run)
    scores = read_scores(run)
    quarantined = run.summary("score")["quarantined"]
    uncertified = run.summary("score")["uncertified"]
    main, main_people = _main_people(run.config, cohort)
    readings = [_Reading.of(cohort, scores, trait, main) for trait in range(len(cohort.trait_names))]
    reported = [trait for trait, name in enumerate(cohort.trait_names) if name not in quarantined]
    baselines, refused_baselines = baseline_scores(run, cohort)
    silent = _without_signal({cohort.trait_names[trait]: readings[trait] for trait in reported})
    accuracy, comparison, tested, few_apart, incomplete = [], [], [], [], []
    for trait in reported:
        name = cohort.trait_names[trait]
        given = {baseline: values[:, trait] for baseline, values in baselines.items() if np.isfinite(values[:, trait]).any()}
        reading = readings[trait].beside(
            given, scores.held_out_structural[:, trait], cohort.folds, cohort.evaluated_folds(trait, run.config.fold_count), run.config.seed
        )
        incomplete += [f"{name}: {baseline}" for baseline in given if baseline not in reading.methods]
        made = _trait_rows(run, cohort, trait, reading, "no" if name in uncertified else "yes", silent.get(name, ()))
        for rows, more in zip((accuracy, comparison, tested, few_apart), made):
            rows += more
    tables = {
        ACCURACY.name: accuracy,
        COMPARISON.name: comparison,
        QUARANTINED.name: [(name, "; ".join(arms)) for name, arms in quarantined.items()],
        UNCERTIFIED.name: [(name, "; ".join(arms)) for name, arms in uncertified.items()],
        **across_traits(tested, main_people, few_apart),
    }
    panel_summary: dict[str, Any] | str = "no pre-registered panel in the run config"
    if run.config.panel is not None:
        tables[PANEL.name], panel_summary = _panel_rows(run, cohort, readings, quarantined)
    return {
        **write_tables(directory, tables),
        "quarantined": sorted(quarantined),
        "uncertified": sorted(uncertified),
        "no_genetic_signal": silent,
        "panel": panel_summary,
        "baselines": sorted(baselines),
        "baselines_refused": refused_baselines,
        "baselines_incomplete": incomplete,
        "main_number": (
            "relative_gain in the row \"all traits\" of across_traits.tsv: how much larger the summed r^2 of all traits is with the candidate than with "
            "the baseline, each trait weighted by its number of people and share of cases. It counts only traits whose fits all converged: "
            f"{len(uncertified)} of {len(reported)} have one that didn't and are left out (uncertified.tsv says why). Between the two arms it also leaves "
            f"out a trait where one found no genetic signal: {', '.join(f'{sum(arm in arms for arms in silent.values())} in {arm}' for arm in ARMS)} "
            "(no_genetic_signal names them). The traits that are predicted best lead it (led_by), so every trait's own gain stands below it, also that "
            "of those left out. Its weights were chosen by a comparison on "
            "made-up data on 17 December 2026 (commit 8c1efbec), after results of earlier fits on real people had been seen, so it is no pre-registered "
            "test. The pre-registered analysis of the gain from SVs (benchmarks/bench_real/SV_GAIN_PRESPEC.txt) stands beside it unchanged. The panel's "
            "test, where a run has one, keeps its own table and its own weights."
        ),
        "main_number_people": main_people if tested else "no main number: no trait has exactly one test fold with enough people (a run with cross_fit has several)",
        "inference": (
            "Errors are summed within each family of the held-out people, for every method and trait on the same people. They are conditional "
            "on the fitted models and on each stacked score's weights, which are cross-fitted over "
            f"{STACKING_SPLITS} parts of each fold's held-out families and never fitted on the person scored. Multi-fold comparisons are "
            "descriptive: shared-training covariance is not estimated, so combined z and p-values are omitted."
        ),
    }
