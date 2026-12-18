"""The cells of the held-out people that a table reads, the other methods' scores beside the arms', and the traits combined."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
import logging
import math
from pathlib import Path
from typing import Any, Container, Mapping, Sequence

import numpy as np
from scipy import stats

from all_of_us import held_out_comparison
from all_of_us.config import ARMS
from all_of_us.held_out_comparison import Measured, covariance, relative_gain, weighted_sum, with_interval
from all_of_us.output_tables import ACROSS_TRAITS, ALL_TRAITS, HETEROGENEITY, Rows, TRAIT_COVARIANCE, cases_text, number_text
from all_of_us.people import Cohort
from all_of_us.small_counts import reportable_count, reportable_partition
from all_of_us.run import Run
from sv_pgs._typing import BoolArray, F64Array, I64Array
from sv_pgs.artifact import cohort_digest

LOGGER = logging.getLogger(__name__)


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


# five-fold cross-fitting of the stacking weights, as in Hastie, Tibshirani and Friedman, The Elements of Statistical Learning (2009), section 7.10.1.
STACKING_SPLITS = 5
"""The parts a held-out fold's families are dealt into for a stacked score (``stacked_scores``): each part's weights are
fitted on the other four, so every weight trains on 80% of the fold's held-out people and never on the person it
scores, as five-fold cross-validation is usually run."""
STACKED_PARTS = ("with_sv", "structural")
"""What a stacked score adds to a baseline: the ``with_sv`` arm's whole held-out score, or only its structural part
(``Scores.held_out_structural``). A stacked method is named ``<baseline>+<part>``."""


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


MAIN, EVERYBODY = "main", "everybody"
"""Whom a row of ACROSS_TRAITS is about: the people of the main number, all but the config's ``left_out_people``, or everybody."""


def listed_people(path: str | Path) -> set[str]:
    """The research IDs of a list: one a line, or a tab-separated table's column ``research_id``."""
    with Path(path).open(encoding="utf-8") as handle:
        rows = [line.rstrip("\n").split("\t") for line in handle if line.strip()]
    if rows and "research_id" in rows[0]:
        column = rows[0].index("research_id")
        return {row[column] for row in rows[1:]}
    return {row[0] for row in rows}


@dataclass(frozen=True, slots=True)
class Tested:
    """Two methods' partial r^2 of one trait on the same ``people``, in one report cell, each as a sum over traits takes it (``summand``), and the trait's
    ``weight`` in the relative gain of the sums: its people over its ``liability_scale``, which is the precision that its number of people and its share of
    cases give a gain, whatever the gain is. Both are everybody's, whose counts the report shows, also for MAIN: a reader finds the weights from the
    shares, and from other weights how many people are left out. ``not_counted`` is why a number for all traits doesn't take the trait."""

    pair: tuple[str, str]
    cell: tuple[str, str]
    trait: str
    people: str
    weight: float
    candidate: Measured
    baseline: Measured
    not_counted: tuple[str, ...] = ()

    @property
    def gain(self) -> Measured:
        return self.candidate - self.baseline


def _leaders(shares: Mapping[str, float]) -> str:
    """The fewest traits that have more than half of the summed r^2, in words."""
    names, held = [], 0.0
    for name, share in sorted(shares.items(), key=lambda item: -item[1]):
        names.append(f"{name} ({share:.0%})")
        held += share
        if held > 0.5:
            break
    return f"{', '.join(names)} of {len(shares)} traits: more than half of the baseline's weighted sum, and so of the relative gain"


def _across_row(tested: Tested, relative: tuple[float, float, float], share: float, counted: str, led_by: str = "") -> tuple[Any, ...]:
    gain = tested.gain
    return ACROSS_TRAITS.row(
        *tested.pair, *tested.cell, tested.trait, tested.people, *relative, *with_interval(gain.estimate, gain.standard_error),
        gain.z_score, 2.0 * stats.norm.sf(abs(gain.z_score)), tested.baseline.estimate, share, notes=(counted, led_by),
    )


def _all_traits(traits: Sequence[Tested]) -> tuple[tuple[Any, ...], dict[str, float], list[Tested]]:
    """The row of ``traits`` together, each one's share of its weighted sum (none where the sum may be 0: they would say nothing), and the mean of
    their gains, none where no trait counts."""
    first, counted = traits[0], [one for one in traits if not one.not_counted]
    reasons = Counter(why for one in traits for why in one.not_counted)
    said = "; ".join([f"{len(counted)} of {len(traits)} traits", *(f"{why}: {number}" for why, number in reasons.items())])
    if not counted:
        return ACROSS_TRAITS.row(*first.pair, *first.cell, ALL_TRAITS, first.people, notes=(said, "")), {}, []
    candidates, baselines = [one.candidate for one in counted], [one.baseline for one in counted]
    whole = sum(one.weight for one in counted)
    weights, equal = [one.weight / whole for one in counted], [1.0 / len(counted)] * len(counted)
    mean = replace(first, trait=ALL_TRAITS, weight=whole, candidate=weighted_sum(candidates, equal), baseline=weighted_sum(baselines, equal), not_counted=())
    summed = weighted_sum(baselines, weights)
    relative = relative_gain(weighted_sum(candidates, weights), summed)
    known = np.isfinite(relative[0])
    shares = {one.trait: weight * one.baseline.estimate / summed.estimate for one, weight in zip(counted, weights)} if known else {}
    return _across_row(mean, relative, 1.0, said, _leaders(shares) if known else ""), shares, [mean]


def across_traits(tested: Sequence[Tested], no_main: str, few_apart: Container[tuple[str, str]] = ()) -> dict[str, Rows]:
    """The rows of ACROSS_TRAITS, TRAIT_COVARIANCE and HETEROGENEITY by file name. Every error is the sum of what each family adds to it
    (``Measured``), so the correlation of two traits on the same people is in it, and that of two groups with relatives in both.

    The number for all traits is the relative gain of the weighted sums, and beside it stands the plain mean of the traits' gains. The weights
    (``Tested``) never read a result. Unweighted, the rarest diseases have the largest errors by far on the scale of the liability and drown what
    the others gain. And weighted by the errors that were found (a fixed effect), a trait that nothing predicts, or whose two scores are nearly
    the same, has the smallest error, so that such traits take nearly all of the weight.

    Which traits count is the pre-registration's rule (benchmarks/bench_real/SV_GAIN_PRESPEC.txt): not one with a fit that didn't converge
    (amendment 8), since its gain measures where the optimizer stopped, nor, between the two arms, one where an arm found no genetic signal
    (amendment 2). Each keeps its own row.

    Where ``tested`` has nobody of MAIN, ``no_main`` says why. In a cell of ``few_apart`` everybody and the main people differ by so few that only
    the main number is given."""
    tables: dict[str, Rows] = {table.name: [] for table in (ACROSS_TRAITS, TRAIT_COVARIANCE, HETEROGENEITY)}
    by_comparison: dict[tuple[tuple[str, str], tuple[str, str]], dict[str, list[Tested]]] = {}
    for one in tested:
        by_comparison.setdefault((one.pair, one.cell), {}).setdefault(one.people, []).append(one)
    singles, means = [], []
    for (pair, cell), groups in by_comparison.items():
        def unsaid(people: str, why: str) -> tuple[Any, ...]:
            return ACROSS_TRAITS.row(*pair, *cell, ALL_TRAITS, people, notes=(why, ""))

        traits = groups.get(MAIN, groups[EVERYBODY])
        together, shares, mean = _all_traits(traits)
        if MAIN not in groups:
            both = unsaid(MAIN, no_main), together
        elif cell in few_apart:
            both = together, unsaid(EVERYBODY, "not shown: too few people make the difference")
        else:
            both = together, _all_traits(groups[EVERYBODY])[0]
        tables[ACROSS_TRAITS.name] += both
        tables[ACROSS_TRAITS.name] += [
            _across_row(
                one, relative_gain(one.candidate, one.baseline), shares.get(one.trait, math.nan), f"no: {', '.join(one.not_counted)}" if one.not_counted else "yes",
            )
            for one in traits
        ]
        read = [one for one in traits if np.isfinite(one.gain.estimate)]
        singles += read
        means += mean
        between = covariance([one.gain for one in read]) if read else None
        tables[TRAIT_COVARIANCE.name] += [
            TRAIT_COVARIANCE.row(*pair, *cell, read[first].trait, read[second].trait, between[first, second])
            for first in range(len(read)) for second in range(first, len(read))
        ]
    # A grouping's levels against each other, for each trait and for the traits' mean gain; the cell "all" has one level.
    by_level: dict[tuple[str, ...], dict[str, Measured]] = {}
    for one in (*singles, *means):
        by_level.setdefault((one.trait, *one.pair, one.cell[0]), {})[one.cell[1]] = one.gain
    for key, gains in by_level.items():
        if len(gains) > 1:
            estimates = [gain.estimate for gain in gains.values()]
            found = held_out_comparison.meta_analysis(np.array(estimates), covariance(list(gains.values())))
            tables[HETEROGENEITY.name].append(HETEROGENEITY.row(
                *key, ";".join(gains), ";".join(map(number_text, estimates)), found.heterogeneity_q, len(gains) - 1, found.heterogeneity_p,
            ))
    return tables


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
