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
from all_of_us.across_traits import CANNOT_BE_SCORED, EVERYBODY, MAIN, OWN_GAIN_ERROR, TOO_FEW, Tested, UNREAD, across_traits, main_people
from all_of_us.config import ARMS, WorkspaceConfig
from all_of_us.fit import kind_floors
from all_of_us.held_out import (
    HeldOutCell,
    STACKING_SPLITS,
    baseline_scores,
    evaluated_counts,
    evaluation_cells,
    held_out_rows,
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
from all_of_us.output_tables import ACCURACY, COMPARISON, PANEL, QUARANTINED, Rows, UNCERTIFIED, VARIANTS, number_text, shown_counts, values_shown, write_tables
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


def _without_signal(readings: Mapping[str, _Reading], tested: BoolArray) -> dict[str, list[str]]:
    """Each trait of ``readings`` with an arm that found no genetic signal (NULL_VARIANCE), and its arms that did not, by the model that predicts the
    people of the test fold (``tested``). The difference of such a pair of arms is no measure of what structural variants add, whatever the tables say of it."""
    found = {}
    for trait, reading in readings.items():
        genetic = reading.genetic[:, np.isfinite(reading.targets) & tested]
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
        if name not in weights:
            continue
        rows = np.flatnonzero(np.isfinite(reading.targets) & (cohort.folds == panel.primary_fold))
        count, cases = evaluated_counts([rows], reading.targets, reading.binary)
        hidden = partition_hidden(evaluation_cells(cohort, trait, run.config.fold_count), reading.targets, reading.binary)
        counts, shown = shown_counts(count, cases, hidden.get(("fold", str(panel.primary_fold))))
        metric = "pgs_partial_r2" if not reading.binary else "log_loss" if run.config.calibration_fraction else "auc"
        shown_metric = COMPARED[metric]
        if name in quarantined:
            shown_metric = "quarantined"
        elif count and (cases is None or min(cases, count - cases) >= 2):
            without, with_sv = _measured(metric, reading.at(rows))[:len(ARMS)]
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
    summary: dict[str, Any] = {"primary_fold": panel.primary_fold, "left_out": [name for name in weights if name not in tests]}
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


def _cell_tests(
    reading: _Reading, scored: Sequence[I64Array], fold: I64Array, cell: tuple[str, str], trait: str, why: tuple[str, ...], silent: Sequence[str],
) -> tuple[list[Tested], bool]:
    """The tests of partial r^2 of a trait's pairs of methods in a report cell, on the rows of the test ``fold`` in it: of everybody and, where there is a
    main number, of its people; and whether these two are ``_few_apart``. The weight and the share of cases are those of all the cell's ``scored`` folds,
    whose counts the report shows. ``why`` says why the trait doesn't count in any comparison, and ``silent`` are the arms that found no genetic signal in
    it. That takes it out of the comparison of the arms alone: against another method, a fit that finds nothing has to be seen."""
    count, affected = evaluated_counts(scored, reading.targets, reading.binary)
    cases = affected / count if affected is not None and count else None
    weight = count / liability_scale(cases) if count else math.nan
    groups = {EVERYBODY: fold} if reading.main is None else {EVERYBODY: fold, MAIN: fold[reading.main[fold]]}
    counts = {people: evaluated_counts([rows], reading.targets, reading.binary) for people, rows in groups.items()}
    tested = []
    for people, rows in groups.items():
        unread = () if fold.size and values_shown(*counts[people]) else (TOO_FEW,)
        found = {} if unread or CANNOT_BE_SCORED in why else dict(zip(reading.methods, _measured("pgs_partial_r2", reading.at(rows))))
        for pair in method_pairs(reading.methods):
            candidate, baseline = (summand(found[method], cases) if found else UNREAD for method in pair)
            without = tuple(f"no genetic signal in {arm}" for arm in silent) if set(pair) == set(ARMS) else ()
            untested = () if not found or np.isfinite((candidate - baseline).z_score) else ("no test",)
            tested.append(Tested(pair, cell, trait, people, weight, candidate, baseline, (*why, *without, *unread, *untested)))
    return tested, MAIN in groups and _few_apart(counts[EVERYBODY], counts[MAIN])


def _trait_tests(run: Run, read: RunReading, trait: int) -> tuple[list[Tested], list[tuple[str, str]]]:
    """One trait's tests (``_cell_tests``) over all its held-out people and in each ancestry group, and the cells whose main people are few apart from
    everybody, as ``across_traits`` reads them. They are read on the test fold alone, also where the run has several: the folds' models share training
    rows, so a sum over folds has no error that is known. In a cell whose counts, or whose fold's, accuracy.tsv hides, nothing is read."""
    name, fold, reading = read.cohort.trait_names[trait], run.config.test_fold(), read.readings[trait]
    why = (CANNOT_BE_SCORED,) if name in read.quarantined else ("not converged",) if name in read.uncertified else ()
    cells = evaluation_cells(read.cohort, trait, run.config.fold_count)
    hidden = partition_hidden(cells, reading.targets, reading.binary)
    tested, few_apart = [], []
    for cell, level, held in cells:
        if cell not in ("all", "ancestry"):
            continue
        scored = [] if {(cell, level), ("fold", str(fold))} & set(hidden) else scored_folds(held, reading.targets, reading.binary)
        rows = next((rows for rows in scored if read.cohort.folds[rows[0]] == fold), np.zeros(0, dtype=np.int64))
        more, few = _cell_tests(reading, scored, rows, (cell, level), name, why, read.silent.get(name, ()))
        tested += more
        few_apart += [(cell, level)] * few
    return tested, few_apart


def _trait_rows(run: Run, cohort: Cohort, trait: int, reading: _Reading, certified: str) -> tuple[Rows, Rows]:
    """One trait's rows of ACCURACY, over every report cell, and of COMPARISON, over all its held-out rows and each ancestry group (a
    fold is one term of every cell's sum, and the halves split the measurement, not the population)."""
    name = cohort.trait_names[trait]
    cells = evaluation_cells(cohort, trait, run.config.fold_count)
    hidden = partition_hidden(cells, reading.targets, reading.binary)
    accuracy, comparison = [], []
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
            for candidate, baseline in method_pairs(methods):
                values = _comparison(metric, found[candidate], found[baseline], len(folds)) if found else ()
                comparison.append(COMPARISON.row(name, candidate, baseline, cell, level, *counts, COMPARED[metric], *values, notes=(certified,)))
    return accuracy, comparison


@dataclass(frozen=True, slots=True)
class RunReading:
    """A run's scores as the report reads them: every trait's held-out people (``_Reading``), beside them the other methods that scored them all, and
    what is known of its fits. ``people`` says whom the main number leaves out, or why there is none (``main_people``)."""

    cohort: Cohort
    readings: tuple[_Reading, ...]
    people: str
    quarantined: Mapping[str, Sequence[str]]
    uncertified: Mapping[str, Sequence[str]]
    silent: Mapping[str, Sequence[str]]
    baselines: tuple[str, ...]
    refused_baselines: Mapping[str, str]
    incomplete_baselines: tuple[str, ...]


def read_run(run: Run) -> RunReading:
    """What the report reads of a run whose cohort and score steps are finished. A quarantined trait has no other method's scores: it is in no table of
    them."""
    cohort, scores, summary = read_cohort(run), read_scores(run), run.summary("score")
    main, people = main_people(run.config, cohort)
    readings = [_Reading.of(cohort, scores, trait, main) for trait in range(len(cohort.trait_names))]
    reported = [trait for trait, name in enumerate(cohort.trait_names) if name not in summary["quarantined"]]
    baselines, refused = baseline_scores(run, cohort)
    silent = _without_signal({cohort.trait_names[trait]: readings[trait] for trait in reported}, cohort.folds == run.config.test_fold())
    incomplete = []
    for trait in reported:
        given = {baseline: values[:, trait] for baseline, values in baselines.items() if np.isfinite(values[:, trait]).any()}
        readings[trait] = readings[trait].beside(
            given, scores.held_out_structural[:, trait], cohort.folds, cohort.evaluated_folds(trait, run.config.fold_count), run.config.seed
        )
        incomplete += [f"{cohort.trait_names[trait]}: {baseline}" for baseline in given if baseline not in readings[trait].methods]
    return RunReading(
        cohort, tuple(readings), people, summary["quarantined"], summary["uncertified"], silent, tuple(sorted(baselines)), refused, tuple(incomplete),
    )


def run_tests(run: Run, read: RunReading) -> tuple[list[Tested], list[tuple[str, str]]]:
    """The tests of all of a run's traits, and the cells in which a trait's main people are few apart from everybody (``_trait_tests``)."""
    made = [_trait_tests(run, read, trait) for trait in range(len(read.cohort.trait_names))]
    return [one for tested, _few_apart in made for one in tested], [cell for _tested, few_apart in made for cell in few_apart]


OF_DISEASES = "Fits of yes/no traits are still being repaired: with few cases, ridge regression found more in our tests."
"""What the report of a run with diseases says of them, as the launcher does before it (launcher.workspace.submit). Goes away with the repair."""


def report_step(run: Run, directory: Path) -> dict[str, Any]:
    """The tables of every method's held-out accuracy and of their paired comparisons (``output_tables``), per trait over all held-out
    rows, each fold, ancestry group and half, and the traits combined. Each fold is read with its own model and weighted by its rows
    (``_Reading``)."""
    read = read_run(run)
    cohort, quarantined, uncertified, silent = read.cohort, read.quarantined, read.uncertified, read.silent
    reported = [trait for trait, name in enumerate(cohort.trait_names) if name not in quarantined]
    accuracy, comparison = [], []
    for trait in reported:
        made = _trait_rows(run, cohort, trait, read.readings[trait], "no" if cohort.trait_names[trait] in uncertified else "yes")
        for rows, more in zip((accuracy, comparison), made):
            rows += more
    tested, few_apart = run_tests(run, read)
    variants = run.summary("fit")["variants"]
    tables = {
        VARIANTS.name: [(kind, variants[kind]["in_the_store"], variants[kind]["in_the_fit"], *floors) for kind, floors in kind_floors(*run.config.fit_floors()).items()],
        ACCURACY.name: accuracy,
        COMPARISON.name: comparison,
        QUARANTINED.name: [(name, "; ".join(arms)) for name, arms in quarantined.items()],
        UNCERTIFIED.name: [(name, "; ".join(arms)) for name, arms in uncertified.items()],
        **across_traits(tested, run.config.test_fold(), read.people, few_apart),
    }
    panel_summary: dict[str, Any] | str = "no pre-registered panel in the run config"
    if run.config.panel is not None:
        panel_summary = "not tested: the run lacks a disease or trait of the panel, whose test is planned for all of them"
        if run.config.panel.weights:
            tables[PANEL.name], panel_summary = _panel_rows(run, cohort, read.readings, quarantined)
    return {
        **write_tables(directory, tables),
        "quarantined": sorted(quarantined),
        "uncertified": sorted(uncertified),
        "no_genetic_signal": silent,
        "panel": panel_summary,
        **({"diseases": OF_DISEASES} if TraitType.BINARY in cohort.trait_types else {}),
        "baselines": list(read.baselines),
        "baselines_refused": read.refused_baselines,
        "baselines_incomplete": list(read.incomplete_baselines),
        "main_number": (
            "relative_gain in the row \"all traits\" of across_traits.tsv: how much larger the summed r^2 of all traits is with the candidate than with "
            f"the baseline, each trait weighted by its number of people and share of cases. It is read on fold {run.config.test_fold()} alone, the one a "
            "single split tests: no other fold goes into it, however many the run has. It counts only traits whose fits all converged: "
            f"{len(uncertified)} of {len(reported)} have one that didn't and are left out (uncertified.tsv says why). Between the two arms it also leaves "
            f"out a trait where one found no genetic signal: {', '.join(f'{sum(arm in arms for arms in silent.values())} in {arm}' for arm in ARMS)} "
            "(no_genetic_signal names them). The traits that are predicted best lead it (led_by), so every trait's own gain stands below it, also that "
            "of those left out. Its weights were chosen by a comparison on "
            "made-up data on 17 December 2026 (commit 8c1efbec), after results of earlier fits on real people had been seen, so it is no pre-registered "
            "test. The pre-registered analysis of the gain from SVs (benchmarks/bench_real/SV_GAIN_PRESPEC.txt) stands beside it unchanged. The panel's "
            "test, where a run has one, keeps its own table and its own weights."
        ),
        "main_number_people": read.people,
        "second_number": (
            "own_gains in the same row: how many traits, and which, gain by a test of their own. A gain that only a few badly predicted traits have is nearly "
            "always missed by the main number. Each trait's one-sided p-value for its gain in r is corrected for the number of traits (Hommel; own_p), so that "
            f"a trait without a gain is named in at most {OWN_GAIN_ERROR:.0%} of studies. It stands beside the main number and doesn't replace it. It was chosen on "
            "made-up data on 18 December 2026."
        ),
        "inference": (
            "Errors are summed within each family of the held-out people, for every method and trait on the same people. They are conditional "
            "on the fitted models and on each stacked score's weights, which are cross-fitted over "
            f"{STACKING_SPLITS} parts of each fold's held-out families and never fitted on the person scored. Multi-fold comparisons are "
            "descriptive: shared-training covariance is not estimated, so combined z and p-values are omitted."
        ),
    }
