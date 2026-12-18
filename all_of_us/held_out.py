"""Held-out partial r^2 of every method, their paired differences and the traits combined."""

from __future__ import annotations

from dataclasses import dataclass, replace
import logging
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence, TypeAlias

import numpy as np
from scipy import stats

from all_of_us import held_out_comparison
from all_of_us.config import ARMS
from all_of_us.effects import CONFIDENCE_LEVEL, with_interval
from all_of_us.held_out_comparison import residualized
from all_of_us.output_tables import (
    HETEROGENEITY,
    META_ANALYSIS,
    PAIRED_DIFFERENCES,
    PARTIAL_R2,
    Rows,
    TRAIT_COVARIANCE,
    cases_text,
    hidden_counts,
    number_text,
    shown_counts,
)
from all_of_us.people import Cohort
from all_of_us.phenotypes import reportable_count, reportable_partition
from all_of_us.run import Run
from sv_pgs._typing import BoolArray, F64Array, I64Array
from sv_pgs.artifact import cohort_digest

LOGGER = logging.getLogger(__name__)


def partial_r2(target: F64Array, score: F64Array, covariates: F64Array) -> float:
    """The squared correlation of a score with a target after both are residualized on the covariates."""
    if not target.size or not all(np.all(np.isfinite(values)) for values in (target, score, covariates)):
        return float("nan")
    target_residual, score_residual = residualized(target, covariates), residualized(score, covariates)
    if np.std(target_residual) == 0.0 or np.std(score_residual) == 0.0:
        return float("nan")
    return float(np.corrcoef(target_residual, score_residual)[0, 1] ** 2)


@dataclass(frozen=True, slots=True)
class HeldOutCell:
    """One report cell of one trait, split by fold: each fold's held-out rows in the cell (its own model scored them)."""

    folds: tuple[I64Array, ...]

    @property
    def count(self) -> int:
        return int(sum(rows.shape[0] for rows in self.folds))


def held_out_cells(observed: BoolArray, folds: I64Array, evaluated: Sequence[int], groupings: Mapping[str, Sequence[str]]) -> list[tuple[str, str, HeldOutCell]]:
    """The report cells of one trait's held-out rows (``observed`` rows in the ``evaluated`` folds): all of them, each
    evaluated fold, then each level of every grouping in ``groupings`` (a label per row, by the grouping's name)."""

    def cell(member: BoolArray) -> HeldOutCell:
        return HeldOutCell(tuple(np.flatnonzero(observed & member & (folds == fold)) for fold in evaluated))

    cells = [("all", "all", cell(np.ones(folds.shape[0], dtype=bool)))] + [("fold", str(fold), cell(folds == fold)) for fold in evaluated]
    for grouping, labels in groupings.items():
        labelled = np.asarray(labels)
        cells += [(grouping, label, cell(labelled == label)) for label in sorted(set(labelled.tolist()))]
    return cells


def held_out_rows(cohort: Cohort, trait: int) -> BoolArray:
    """A trait's rows that one of its models holds out and that observe it: the people its held-out metrics are read on."""
    return np.isfinite(cohort.targets[:, trait]) & cohort.held_out[:, cohort.trait_models(trait)].any(axis=1)


def evaluation_cells(cohort: Cohort, trait: int, fold_count: int) -> list[tuple[str, str, HeldOutCell]]:
    """Every report cell of a trait: all its held-out rows, each evaluated fold, each ancestry group and each half."""
    return held_out_cells(
        held_out_rows(cohort, trait), cohort.folds, cohort.evaluated_folds(trait, fold_count), {"ancestry": cohort.ancestry, "half": cohort.half}
    )


def partition_hidden(cells: Sequence[tuple[str, str, HeldOutCell]], targets: F64Array, binary: bool) -> dict[tuple[str, str], str]:
    """The cells of one trait whose counts are hidden, those of 1 to 20 and those that would give them back, each with "rows"
    or, of a disease, "cases" where only that count is: the folds, the ancestry groups and the halves each partition the cell
    "all", so a single hidden count would follow from the total (``all_of_us.reportable_partition``)."""
    whole = next(held for cell, _level, held in cells if cell == "all")

    def cases_of(held: HeldOutCell) -> int:
        return int(sum(int(targets[rows].sum()) for rows in held.folds))

    totals = {"rows": reportable_count(whole.count)}
    if binary:
        totals["cases"] = cases_text(whole.count, cases_of(whole))
        written = totals["rows"].isdigit() and totals["cases"].isdigit()
        totals["controls"] = reportable_count(whole.count - cases_of(whole)) if written else "suppressed"
    hidden: dict[tuple[str, str], str] = {}
    for family in dict.fromkeys(cell for cell, _level, _held in cells if cell != "all"):
        members = {level: held for cell, level, held in cells if cell == family}
        parts = {"rows": {level: held.count for level, held in members.items()}}
        if binary:
            parts["cases"] = {level: cases_of(held) for level, held in members.items()}
            parts["controls"] = {level: parts["rows"][level] - parts["cases"][level] for level in members}
        for kind, counts in parts.items():
            for level, text in reportable_partition(totals[kind], counts).items():
                if not text.isdigit() and hidden.get((family, level)) != "rows":
                    hidden[(family, level)] = "rows" if kind == "rows" else "cases"
    return hidden


def scored_folds(held: HeldOutCell, targets: F64Array, binary: bool) -> list[I64Array]:
    """The folds of a cell that a held-out metric can be read on: a disease's with at least two cases and two controls
    (DeLong's components need a variance of each), a quantitative trait's whose targets vary."""
    if binary:
        return [rows for rows in held.folds if min(int(targets[rows].sum()), rows.shape[0] - int(targets[rows].sum())) >= 2]
    return [rows for rows in held.folds if rows.shape[0] and np.ptp(targets[rows]) > 0.0]


def evaluated_counts(selected: Sequence[I64Array], targets: F64Array, binary: bool) -> tuple[int, int | None]:
    """The rows, and a disease's cases, of the folds a metric is read on."""
    return sum(rows.shape[0] for rows in selected), int(sum(targets[rows].sum() for rows in selected)) if binary else None


BOOTSTRAP_RESAMPLES = 2000
"""The resamples behind every held-out partial r^2 interval and paired difference (``partial_r2_tables``): Efron and
Tibshirani's 1,000 to 2,000 for a percentile interval (An Introduction to the Bootstrap, 1993, section 19.3)."""
# five-fold cross-fitting of the stacking weights, as in Hastie, Tibshirani and Friedman, The Elements of Statistical Learning (2009), section 7.10.1.
STACKING_SPLITS = 5
"""The parts a held-out fold's families are dealt into for a stacked score (``stacked_scores``): each part's weights are
fitted on the other four, so every weight trains on 80% of the fold's held-out people and never on the person it
scores, as five-fold cross-validation is usually run."""
STACKED_PARTS = ("with_sv", "structural")
"""What a stacked score adds to a baseline: the ``with_sv`` arm's whole held-out score, or only its structural part
(``Scores.held_out_structural``). A stacked method is named ``<baseline>+<part>``."""


@dataclass(frozen=True, slots=True)
class HeldOutTrait:
    """One trait's held-out genetic scores on a cohort's rows, as ``partial_r2_tables`` reads them: its outcome (NaN off
    its held-out rows), its own covariates (the intercept among them), each method's genetic score (finite on the
    trait's held-out rows) and the folds its held-out rows come from."""

    name: str
    binary: bool
    targets: F64Array
    covariates: F64Array
    scores: Mapping[str, F64Array]
    folds: tuple[int, ...]


def method_pairs(methods: Sequence[str]) -> list[tuple[str, str]]:
    """The (candidate, baseline) pairs the tables compare: with_sv against snv_indel, each arm against each baseline
    method, and each stacked score against the baseline it adds to (``stacked_scores``) where that baseline is compared."""
    pairs = [("with_sv", "snv_indel")]
    for method in methods:
        if method in ARMS:
            continue
        baseline = method.split("+")[0]
        if baseline == method:
            pairs.extend((arm, method) for arm in reversed(ARMS))
        elif baseline in methods:
            pairs.append((method, baseline))
    return pairs


def stacked_scores(
    targets: F64Array, covariates: F64Array, scores: Mapping[str, F64Array], structural: F64Array, families: I64Array, folds: I64Array,
    evaluated: Sequence[int], seed: int,
) -> dict[str, F64Array]:
    """For every baseline method among ``scores``, each of STACKED_PARTS added to it: per evaluated fold, least-squares weights of
    the baseline and the part given the covariates, cross-fitted over the fold's held-out families (STACKING_SPLITS), so nobody's
    score comes from weights fitted on their family; NaN off the held-out rows. A fold deals its families alike for every stack,
    so two stacks differ only by what they add."""
    parts = {"with_sv": scores["with_sv"], "structural": structural}
    stacked: dict[str, F64Array] = {}
    for baseline, values in scores.items():
        if baseline in ARMS:
            continue
        for part in STACKED_PARTS:
            result = np.full(targets.shape[0], np.nan)
            for fold in evaluated:
                rows = np.flatnonzero((folds == fold) & np.isfinite(targets))
                result[rows] = held_out_comparison.cross_fitted_stack(
                    targets[rows], covariates[rows], np.vstack([values[rows], parts[part][rows]]), families[rows], STACKING_SPLITS,
                    np.random.default_rng([seed, int(fold)]),
                )
            stacked[f"{baseline}+{part}"] = result
    return stacked


PARTIAL_R2_INFERENCE = {True: "conditional_on_fitted_models", False: "descriptive_cross_fit"}
"""What an interval holds, by whether its cell is read on a single fold."""


@dataclass(frozen=True, slots=True)
class _ReadCell:
    """One cell of a trait's partial r^2: its counts as shown, and each fold's rows its value is read on, none where it
    is not shown."""

    cell: str
    level: str
    counts: tuple[str, str]
    folds: Sequence[I64Array]


@dataclass(frozen=True, slots=True)
class _Resampled:
    """A named estimate and its value on each resample, NaN on one that has none."""

    name: str
    estimate: float
    values: F64Array


_Keyed: TypeAlias = list[tuple[tuple[str, ...], _Resampled]]


def _read_cells(trait: HeldOutTrait, folds: I64Array, ancestry: Sequence[str]) -> list[_ReadCell]:
    """The cells of ``trait``'s partial r^2, the report's (``held_out_cells``: all held-out rows, each ancestry group), hidden as
    the accuracy table hides them. A cell's counts are those of the folds its partial r^2 is read on, as in accuracy.tsv. Where
    these are too few to show a value no count is shown: the whole cell's less accuracy.tsv's could be 1 to 20 dropped people."""
    cells = [entry for entry in held_out_cells(np.isfinite(trait.targets), folds, trait.folds, {"ancestry": ancestry}) if entry[0] != "fold"]
    hidden = partition_hidden(cells, trait.targets, trait.binary)
    read = []
    for cell, level, held in cells:
        counts, shown = shown_counts(*evaluated_counts(held.folds, trait.targets, trait.binary), hidden.get((cell, level)))
        selected = scored_folds(held, trait.targets, trait.binary) if shown else []
        if shown:
            counts, shown = shown_counts(*evaluated_counts(selected, trait.targets, trait.binary), None)
            if not shown:
                counts, selected = hidden_counts(held.count, trait.binary), []
        read.append(_ReadCell(cell, level, counts, selected))
    return read


def _resampled_partial_r2(
    trait: HeldOutTrait, methods: Sequence[str], cells: Sequence[_ReadCell], clusters: I64Array, cluster_folds: I64Array, seed: int,
    resamples: int, chunk: int,
) -> list[tuple[F64Array, F64Array]]:
    """Each cell's partial r^2 of every method [methods] and its value on every resample [resamples, methods]: each
    fold's, read with that fold's covariates, weighted by the fold's rows. The resamples are those of
    ``cluster_bootstrap_counts``, ``chunk`` at a time."""
    scores = np.vstack([np.asarray(trait.scores[method], dtype=np.float64) for method in methods])

    def weighted(weights: Callable[[I64Array], F64Array], selected: Sequence[I64Array]) -> F64Array:
        total, mass = 0.0, 0.0
        for rows in selected:
            fold_weights = weights(rows)
            total = total + fold_weights.sum(axis=1)[:, None] * held_out_comparison.weighted_partial_r2(
                fold_weights, trait.covariates[rows], trait.targets[rows], scores[:, rows]
            )
            mass = mass + fold_weights.sum(axis=1)[:, None]
        # A resample that draws none of a small cell's families has no partial r^2 there (NaN).
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.asarray(total / mass)

    points = [weighted(lambda rows: np.ones((1, rows.shape[0])), cell.folds)[0] for cell in cells]
    resampled = [np.empty((resamples, len(methods))) for _cell in cells]
    generator = np.random.default_rng(seed)
    for start in range(0, resamples, chunk):
        counts = held_out_comparison.cluster_bootstrap_counts(cluster_folds, min(chunk, resamples - start), generator)
        for cell, values in zip(cells, resampled):
            values[start : start + counts.shape[0]] = weighted(lambda rows: counts[:, clusters[rows]], cell.folds)
    return list(zip(points, resampled))


def _spread(values: F64Array) -> tuple[F64Array, float, float, float]:
    """The finite ones of an estimate's resampled ``values``, their standard deviation and the ends of their
    CONFIDENCE_LEVEL interval, NaN where too few are finite."""
    finite = values[np.isfinite(values)]
    deviation = float(np.std(finite, ddof=1)) if finite.shape[0] > 1 else float("nan")
    low, high = np.quantile(finite, [(1.0 - CONFIDENCE_LEVEL) / 2.0, (1.0 + CONFIDENCE_LEVEL) / 2.0]) if finite.shape[0] else (np.nan, np.nan)
    return finite, deviation, low, high


def _difference_row(
    keys: Sequence[str], counts: tuple[str, str], difference: _Resampled, baseline: float, baseline_resampled: F64Array, single_fold: bool
) -> tuple[tuple[Any, ...], bool]:
    """PAIRED_DIFFERENCES' row of ``difference`` from a ``baseline``'s partial r^2, and whether it holds a test, which only
    a ``single_fold``'s does."""
    finite, standard_error, low, high = _spread(difference.values)
    count = finite.shape[0]
    z_score = held_out_comparison.comparison_from_estimate(difference.estimate, standard_error).z_score
    bootstrap_p = min(1.0, 2.0 * min(np.sum(finite <= 0.0) + 1, np.sum(finite >= 0.0) + 1) / (count + 1)) if count else np.nan
    with np.errstate(divide="ignore", invalid="ignore"):
        relative = (np.divide(difference.estimate, baseline), *_spread(difference.values / baseline_resampled)[2:])
    test = (z_score, 2.0 * stats.norm.sf(abs(z_score)), bootstrap_p) if single_fold else ("", "", "")
    row = PAIRED_DIFFERENCES.row(*keys, *counts, difference.estimate, standard_error, low, high, *test, *relative, count, PARTIAL_R2_INFERENCE[single_fold])
    return row, single_fold and bool(np.isfinite(z_score)) and standard_error > 0.0


def _combined(entries: Sequence[_Resampled]) -> tuple[held_out_comparison.MetaAnalysis, F64Array] | None:
    """The meta-analysis of ``entries`` and their covariance over the resamples every one of them has, or None with fewer
    than two entries or resamples."""
    resampled = np.vstack([entry.values for entry in entries])
    complete = resampled[:, np.all(np.isfinite(resampled), axis=0)]
    if len(entries) < 2 or complete.shape[1] < 2:
        return None
    covariance = np.atleast_2d(np.cov(complete))
    return held_out_comparison.meta_analysis(np.array([entry.estimate for entry in entries]), covariance), covariance


def _complete_methods(trait: HeldOutTrait, cells: Sequence[_ReadCell]) -> list[str]:
    """The methods with a score for every held-out row that ``cells`` read; an arm without one is an error."""
    rows = [rows for cell in cells for rows in cell.folds]
    methods = [method for method, values in trait.scores.items() if all(np.all(np.isfinite(values[selected])) for selected in rows)]
    for method in ARMS:
        if method in trait.scores and method not in methods:
            raise ValueError(f"{trait.name}: the {method} genetic score is missing on held-out rows the report reads.")
    return methods


def _partial_r2_rows(
    trait: HeldOutTrait, methods: Sequence[str], cells: Sequence[_ReadCell], estimates: Iterable[tuple[F64Array, F64Array]]
) -> tuple[Rows, Rows, _Keyed]:
    """One trait's rows of PARTIAL_R2 and of PAIRED_DIFFERENCES, and its tested differences by (candidate, baseline, cell, level).
    ``estimates`` are ``_resampled_partial_r2``'s for the cells that are read."""
    partial, paired, tested = [], [], []
    pairs, read = method_pairs(methods), iter(estimates)
    for cell in cells:
        place = (cell.cell, cell.level)
        if not cell.folds:
            partial += [PARTIAL_R2.row(trait.name, method, *place, *cell.counts) for method in methods]
            paired += [PAIRED_DIFFERENCES.row(trait.name, *pair, *place, *cell.counts) for pair in pairs]
            continue
        single = len(cell.folds) == 1
        point, resampled = next(read)
        for index, method in enumerate(methods):
            finite, *spread = _spread(resampled[:, index])
            partial.append(PARTIAL_R2.row(trait.name, method, *place, *cell.counts, point[index], *spread, finite.shape[0], PARTIAL_R2_INFERENCE[single]))
        for pair in pairs:
            first, second = map(methods.index, pair)
            difference = _Resampled(trait.name, float(point[first] - point[second]), resampled[:, first] - resampled[:, second])
            row, holds_test = _difference_row((trait.name, *pair, *place), cell.counts, difference, point[second], resampled[:, second], single)
            paired.append(row)
            if holds_test:
                tested.append(((*pair, *place), difference))
    return partial, paired, tested


def _across_traits(key: Sequence[str], entries: Sequence[_Resampled]) -> tuple[Rows, Rows, _Resampled | None]:
    """The rows of META_ANALYSIS and of TRAIT_COVARIANCE for the traits' ``entries`` of one (candidate, baseline, cell, level), and
    their fixed effect, named by the level, None where it has none."""
    found = _combined(entries)
    if found is None:
        return [], [], None
    result, covariance = found
    names = [entry.name for entry in entries]
    meta = [
        META_ANALYSIS.row(
            *key, model, ";".join(names), *with_interval(effect.estimate, effect.standard_error), effect.z_score, 2.0 * stats.norm.sf(abs(effect.z_score)),
            result.heterogeneity_q, result.heterogeneity_p, result.i_squared, tau_squared, result.positive, "joint_bootstrap",
        )
        for model, effect, tau_squared in (("fixed", result.fixed, ""), ("random", result.random, result.tau_squared))
    ]
    pairs = [
        TRAIT_COVARIANCE.row(*key, names[first], names[second], covariance[first, second])
        for first in range(len(names)) for second in range(first, len(names))
    ]
    if not np.isfinite(result.fixed.estimate):
        return meta, pairs, None
    precision = np.linalg.pinv(covariance, hermitian=True)
    weights = precision.sum(axis=1) / precision.sum()
    return meta, pairs, _Resampled(key[-1], result.fixed.estimate, weights @ np.vstack([entry.values for entry in entries]))


def _by_key(entries: _Keyed) -> dict[tuple[str, ...], list[_Resampled]]:
    grouped: dict[tuple[str, ...], list[_Resampled]] = {}
    for key, entry in entries:
        grouped.setdefault(key, []).append(entry)
    return grouped


def partial_r2_tables(
    traits: Sequence[HeldOutTrait], families: I64Array, folds: I64Array, ancestry: Sequence[str], seed: int, resamples: int, working_bytes: int,
) -> tuple[dict[str, Rows], list[str]]:
    """The rows of PARTIAL_R2, PAIRED_DIFFERENCES, META_ANALYSIS, TRAIT_COVARIANCE and HETEROGENEITY by file name, and each
    "trait: method" left out because the baseline has no score for a held-out row its cells read. Every method and trait is read
    on the same bootstrap resamples of each fold's families, so differences keep the methods' correlation and the meta-analysis
    the traits'. The fitted models are fixed: across several folds an interval is descriptive, with no z or p."""
    # The resampled clusters: a fold's members of one family (the kinship folds keep a family in one fold, so these are
    # the families), each in its fold's stratum.
    span = int(families.max(initial=0)) + 1
    keys, clusters = np.unique(np.asarray(folds, dtype=np.int64) * span + families, return_inverse=True)
    cluster_folds = keys // span
    chunk = max(1, min(resamples, working_bytes // (np.dtype(np.float64).itemsize * (cluster_folds.shape[0] + 2 * families.shape[0]))))
    tables: dict[str, Rows] = {table.name: [] for table in (PARTIAL_R2, PAIRED_DIFFERENCES, META_ANALYSIS, TRAIT_COVARIANCE, HETEROGENEITY)}
    incomplete: list[str] = []
    tested: _Keyed = []
    levels: _Keyed = []
    for trait in traits:
        cells = _read_cells(trait, folds, ancestry)
        methods = _complete_methods(trait, cells)
        incomplete += [f"{trait.name}: {method}" for method in trait.scores if method not in methods]
        estimates = _resampled_partial_r2(trait, methods, [cell for cell in cells if cell.folds], clusters, cluster_folds, seed, resamples, chunk)
        partial, paired, differences = _partial_r2_rows(trait, methods, cells, estimates)
        tables[PARTIAL_R2.name] += partial
        tables[PAIRED_DIFFERENCES.name] += paired
        tested += differences
        levels += [((trait.name, *key[:-1]), replace(difference, name=key[-1])) for key, difference in differences]
    for key, entries in _by_key(tested).items():
        meta, covariance, fixed = _across_traits(key, entries)
        tables[META_ANALYSIS.name] += meta
        tables[TRAIT_COVARIANCE.name] += covariance
        if fixed is not None:
            levels.append((("combined", *key[:-1]), fixed))
    # A grouping's levels against each other, for each trait and for the traits' fixed effect; the cell "all" has one level.
    for key, entries in _by_key(levels).items():
        found = _combined(entries)
        if found is not None:
            tables[HETEROGENEITY.name].append(HETEROGENEITY.row(
                *key, ";".join(entry.name for entry in entries), ";".join(number_text(entry.estimate) for entry in entries),
                found[0].heterogeneity_q, len(entries) - 1, found[0].heterogeneity_p,
            ))
    return tables, incomplete


def _training_digest(cohort: Cohort, model: int) -> str:
    """The digest of one model's training research IDs (``artifact.cohort_digest``)."""
    return cohort_digest([cohort.research_ids[row] for row in np.flatnonzero(cohort.training[:, model])])


def _held_out_models(cohort: Cohort, trait: int) -> list[int]:
    """A trait's models that hold someone out: its fold models, never the all-rows model (which holds no one out)."""
    return [int(model) for model in cohort.trait_models(trait) if cohort.held_out[:, model].any()]


def write_baseline_scores(path: Path, cohort: Cohort, scores: Mapping[str, F64Array]) -> None:
    """A method's held-out genetic scores, ``scores[trait name]`` one value per cohort row, finite on exactly the held-out
    rows of the trait's models it fitted (``_held_out_models``, whole models), as the report reads them
    (BASELINE_DIRECTORY): per trait the scored research IDs, their scores and folds, and per fitted model its name and the
    digest of its training research IDs, from which the report knows the method trained on those models' rows and scored
    their held-out people. A trait with no finite score is not written."""
    arrays: dict[str, np.ndarray] = {}
    names = []
    for name, values in scores.items():
        trait = cohort.trait_names.index(name)
        values = np.asarray(values, dtype=np.float64)
        rows = np.flatnonzero(np.isfinite(values))
        if not rows.shape[0]:
            continue
        models = [model for model in _held_out_models(cohort, trait) if np.all(np.isfinite(values[cohort.held_out[:, model]]))]
        if not np.array_equal(rows, np.flatnonzero(cohort.held_out[:, models].any(axis=1))):
            raise ValueError(f"{name}: the scores are not the held-out rows of whole models.")
        names.append(name)
        arrays |= {
            f"{name}/research_ids": np.array([cohort.research_ids[row] for row in rows], dtype=str), f"{name}/scores": values[rows],
            f"{name}/folds": cohort.folds[rows], f"{name}/models": np.array([cohort.model_names[model] for model in models], dtype=str),
            f"{name}/training": np.array([_training_digest(cohort, model) for model in models], dtype=str),
        }
    with Path(path).open("wb") as handle:
        np.savez(handle, traits=np.array(names, dtype=str), **arrays)


def baseline_scores(run: Run, cohort: Cohort) -> tuple[dict[str, F64Array], dict[str, str]]:
    """Each baseline method's held-out genetic scores (BASELINE_DIRECTORY) [cohort rows, traits], NaN off the rows it scored,
    and why each other file was left out. A file is read only where its models of a trait are this cohort's, trained on the same
    rows (by digest), and it scored exactly the people each holds out: a comparison is on the same people and split, or it is
    not made."""
    directory = run.config.baselines()
    found: dict[str, F64Array] = {}
    refused: dict[str, str] = {}
    paths = sorted(directory.glob("*.npz")) if directory.is_dir() else []
    position = {research_id: row for row, research_id in enumerate(cohort.research_ids)} if paths else {}
    for path in paths:
        values = np.full(cohort.targets.shape, np.nan)
        try:
            with np.load(path) as arrays:
                for name in [str(name) for name in arrays["traits"]]:
                    if name not in cohort.trait_names:
                        continue
                    trait = cohort.trait_names.index(name)
                    held_out = {cohort.model_names[model]: model for model in _held_out_models(cohort, trait)}
                    trained = dict(zip((str(model) for model in arrays[f"{name}/models"]), (str(digest) for digest in arrays[f"{name}/training"])))
                    if not trained or any(model not in held_out or digest != _training_digest(cohort, held_out[model]) for model, digest in trained.items()):
                        raise ValueError(f"its {name} models are not this report's fold models trained on their rows")
                    rows = np.array([position.get(str(research_id), -1) for research_id in arrays[f"{name}/research_ids"]], dtype=np.int64)
                    expected = np.flatnonzero(cohort.held_out[:, [held_out[model] for model in trained]].any(axis=1))
                    if np.any(rows < 0) or not np.array_equal(np.sort(rows), expected) or not np.array_equal(arrays[f"{name}/folds"], cohort.folds[rows]):
                        raise ValueError(f"its {name} scores are not on those models' held-out people in their folds")
                    values[rows, trait] = arrays[f"{name}/scores"]
        except (KeyError, ValueError) as error:
            refused[path.stem] = f"{path.name}: {error}; it was made on another cohort or split, and is not compared."
            LOGGER.warning("workspace pipeline: baseline %s", refused[path.stem])
            continue
        found[path.stem] = values
    return found, refused
