"""``sv-pgs fit`` and ``sv-pgs score``: a store and a table of people in, tables that a person can open out. docs/files.md explains every column.

A result is a folder. ``summary.txt`` is written last: with it the result is finished, and without it the same command goes on where the last one stopped.

The traits are fitted twice. A first model learns without the people held out and is measured on them; the model that is handed out then learns from everybody. Each is saved as soon as it is
there, so what stops the second fit doesn't cost the first."""
from __future__ import annotations

import hashlib
import itertools
import os
import shutil
from collections.abc import Collection, Mapping, Sequence
from dataclasses import replace
from operator import itemgetter
from pathlib import Path

import numpy as np
from scipy import stats

from sv_pgs._typing import BoolArray, F64Array, I64Array
from sv_pgs.artifact import FittedModel, Prediction, code_digest, load_model, predict, with_fit
from sv_pgs.compute_budget import ComputeBudget
from sv_pgs.config import InputError, TraitType
from sv_pgs.dosage_store import DosageStore
from sv_pgs.effects_by_type import ALL, ALL_SMALL, ALL_STRUCTURAL, REPORT, REPORT_PEOPLE, effect_report
from sv_pgs.finished import stated_build
from sv_pgs.fit_model import FitRequest, cohort_seed, memory_report, request_problem, require_memory, save_fit, work_folder
from sv_pgs.gene_records import GENE_EFFECTS, gene_effects
from sv_pgs.genotype_files import SITES_FILE, X_FILE
from sv_pgs.known_genes import add_where_known
from sv_pgs.model_acceptance import PUBLISHED_ERROR, PUBLISHED_WEIGHT, found_nothing
from sv_pgs.neighbours import NEIGHBOURS, Neighbours, gauge_rows, learn, told_rows
from sv_pgs.other_records import carried_over
from sv_pgs.progress import kept_in, log, tell
from sv_pgs.score_files import PublishedScore, read_score
from sv_pgs.stage2_wiring import stage0_candidates, store_log_reliability
from sv_pgs.tables import People, Reading, missing_by_name, read_table, write_table
from sv_pgs.x_copies import untold

MODEL, FIRST_MODEL, LOG, PEOPLE, COLUMNS = "model", "first_model", "log.txt", "people.tsv", "columns.tsv"
SCORES, ACCURACY, TYPES, GENES, SUMMARY = "held_out_scores.tsv", "accuracy.tsv", "variant_types.tsv", "gene_effects.tsv", "summary.txt"
TRAINING, HELD_OUT, HELD_OUT_FIRST, NEW, NOT_TOLD = "training", "held out", "held out first", "new", "not told"
"""What somebody was to a model. ``HELD_OUT_FIRST``: held out from the first one, and trained the one that is handed out. ``NOT_TOLD``: a version to give away (``share``) doesn't say who
trained it."""
SCORE_COLUMNS = ("id", "trait", "score", "score_low", "score_high", "prediction", "observed", "used_as")
ACCURACY_COLUMNS = ("trait", "kind", "people", "cases", "from", "measure", "value", "low", "high", "learned_from", "note")
PAGE = "https://github.com/SauersML/SV-PGS/blob/main/docs/files.md"
_NORMAL = stats.norm.ppf(0.975)
"""How many standard errors a 95% range reaches to either side: 2.5% lie outside on each."""


# ---- How good a prediction is


def _r2(observed: F64Array, predicted: F64Array) -> tuple[float, float, float]:
    """The squared correlation and its 95% range (Fisher's), each with the correlation's sign: a prediction that goes the wrong way isn't a good one.
    Fisher's z has the variance 1 / (people - 3), so 3 people say nothing."""
    if observed.size <= 3 or np.ptp(observed) == 0.0 or np.ptp(predicted) == 0.0:
        return np.nan, np.nan, np.nan
    correlation, reach = float(np.corrcoef(observed, predicted)[0, 1]), _NORMAL / np.sqrt(observed.size - 3)
    with np.errstate(divide="ignore"):
        z = np.arctanh(correlation)  # infinite where the prediction is perfect, and then so are both ends
    value, low, high = (float(at * abs(at)) for at in (correlation, np.tanh(z - reach), np.tanh(z + reach)))
    return value, low, high


def _auc(observed: F64Array, predicted: F64Array) -> tuple[float, float, float]:
    """The chance that a case has a higher prediction than somebody who isn't one, and its 95% range (DeLong's)."""
    cases, others = predicted[observed == 1.0], predicted[observed == 0.0]
    if cases.size < 2 or others.size < 2:
        return np.nan, np.nan, np.nan
    together = stats.rankdata(np.concatenate([cases, others]))
    above = (together[: cases.size] - stats.rankdata(cases)) / others.size
    below = 1.0 - (together[cases.size :] - stats.rankdata(others)) / cases.size
    value, reach = float(above.mean()), _NORMAL * np.sqrt(above.var(ddof=1) / cases.size + below.var(ddof=1) / others.size)
    return value, float(max(value - reach, 0.0)), float(min(value + reach, 1.0))


def accuracy(trait: str, kind: TraitType, observed: F64Array, score: F64Array, covariates: F64Array, learned_from: object) -> list[tuple[object, ...]]:
    """The rows of ACCURACY_COLUMNS for people whose trait was ``observed``: of the genetic ``score`` alone, of what the ``covariates`` say alone, and of
    both together, a yes/no trait's on the log odds. Of a measured trait the score explains what the covariates leave. ``learned_from``: how many people trained the model."""
    binary = kind == TraitType.BINARY
    measure, of = ("auc", _auc) if binary else ("r2", _r2)
    found = {"score": of(observed if binary else observed - covariates, score)}
    if np.ptp(covariates) > 0.0:
        found |= {"covariates": of(observed, covariates), "both": of(observed, score + covariates)}
    cases = int(observed.sum()) if binary else "NA"
    return [(trait, "yes/no" if binary else "measured", observed.size, cases, source, measure, *values, learned_from, "") for source, values in found.items()]


# ---- Scores


def scored(
    model: FittedModel, store: DosageStore, people: People, chosen: I64Array, covariates: F64Array, observed: dict[str, F64Array], used_as: dict[str, list[str]],
    learned_from: Mapping[str, object], budget: ComputeBudget,
) -> tuple[list[tuple[object, ...]], list[tuple[object, ...]]]:
    """The rows of SCORE_COLUMNS for the people ``chosen`` of the table, and those of ACCURACY_COLUMNS from the ones who have a value ``observed`` and are known not to have trained the model.
    Whoever lacks a covariate has a score, but no prediction."""
    whole = np.isfinite(covariates[chosen]).all(axis=1)
    found: Prediction = predict(model, store, people.store_columns[chosen], np.where(np.isfinite(covariates[chosen]), covariates[chosen], 0.0), budget)
    rows: list[tuple[object, ...]] = []
    measured: list[tuple[object, ...]] = []
    for index, (trait, kind, scoring) in enumerate(zip(model.model_names, model.trait_types, model.scoring, strict=True)):
        score, (low, high) = found.genetic.means[:, index], found.genetic_range[:, :, index]
        prediction = np.where(whole, found.predictive_mean[:, index], np.nan)
        known = observed.get(trait, np.full(len(people.names), np.nan))[chosen]
        roles = [used_as.get(trait, [])[place] if trait in used_as else NEW for place in chosen.tolist()]
        rows += zip([people.names[place] for place in chosen.tolist()], [trait] * chosen.size, score, low, high, prediction, known, roles)
        counted = np.isfinite(known) & whole & np.array([role not in (TRAINING, NOT_TOLD) for role in roles])
        if counted.any():
            measured += accuracy(trait, kind, known[counted], score[counted], scoring.of_covariates(covariates[chosen[counted]]), learned_from.get(trait, "NA"))
    return rows, measured


def score_people(result: Path, store_path: Path, table: Path, output: Path, budget: ComputeBudget, new: bool = False) -> dict[str, str]:
    """``sv-pgs score``: the scores of a table's people under the model of ``result``. Where the table has the trait itself, the accuracy among those who didn't train the model is written beside
    them. A version to give away doesn't say who did: ``new`` says that none of these people did. Returns the traits without a fit, each with the reason."""
    beside = output.with_name(f"{output.stem}.{ACCURACY}")
    for path in (output, beside):
        if path.exists():
            raise FileExistsError(f"{path} exists already. Choose another name, or delete it")
    # A version to give away has no list of people, and is written whole.
    if not (result / MODEL).exists() or not ((result / PEOPLE).exists() or (result / SUMMARY).exists()):
        raise InputError(f"{result} has no fitted model yet. `sv-pgs fit` writes one; if it stopped, run the same command again and it goes on")
    with kept_in(output.with_name(f"{output.stem}.{LOG}")):
        return _score_people(result, store_path, table, output, beside, budget, new)


def _score_people(result: Path, store_path: Path, table: Path, output: Path, beside: Path, budget: ComputeBudget, new: bool) -> dict[str, str]:
    (model,), failed = with_fit([load_model(result / MODEL)])
    with DosageStore.open(store_path) as store:
        people = People.read(table, people_of(store), store_path)
        reading = Reading.read(result / COLUMNS)
        covariates = people.as_fitted(model.covariate_names, reading.groups)
        if gaps := missing_by_name(model.covariate_names, covariates):
            tell("no prediction for " + ", ".join(f"{count:,} people without {name}" for name, count in gaps.items()) + "; their scores don't need it")
        roles, _absent, learned_from = used_by(result, people, model.model_names, new)
        used_as = {trait: [TRAINING if role == HELD_OUT_FIRST else role for role in own] for trait, own in roles.items()}
        observed = {
            trait: people.trait_as_fitted(trait, kind, trait in reading.one_is_no) for trait, kind in zip(model.model_names, model.trait_types)
            if trait in people.table and any(people.table[trait])
        }
        model, cost = carried_over(model, result / SITES_FILE, store, store_path / SITES_FILE, Neighbours.read(result / NEIGHBOURS))
        for line in cost:
            log(line)
        rows, measured = scored(model, store, people, np.arange(len(people.names)), covariates, observed, used_as, learned_from, budget)
    write_table(output, SCORE_COLUMNS, rows)
    nobody = "How good the scores are can only be said from people whose trait is known and who weren't in the fit, and here are none."
    if observed and not new and not (result / PEOPLE).exists():
        nobody = "People who were in the fit can't be told apart from new ones here, because this model doesn't say who they were. So how good the scores are isn't measured. If nobody in the table was in the fit, say so with --new."
    if (result / ACCURACY).exists():
        nobody += f" {result / ACCURACY} says it of a first model, for the people held out from that one" + (f"; {result / SCORES} has their scores." if (result / SCORES).exists() else ".")
    print("\n".join([*cost, *[""] * bool(cost), *(_said_of_accuracy(measured, model) if measured else [nobody, ""]), *_doubts(model, failed), f"Scores: {output}"]))
    if measured:
        if PUBLISHED_WEIGHT in model.certificate:
            print("Published scores are part of this model. The accuracy holds only if nobody here was in the studies behind them.")
        write_table(beside, ACCURACY_COLUMNS, measured)
        print(f"Accuracy among the people who did not train the model: {beside}")
    return failed


def people_of(store: DosageStore) -> list[str]:
    """The people of a store, by its columns."""
    return [name for half in store.half_samples() for name in half.names]


def used_by(result: Path, people: People, traits: Sequence[str], new: bool = False) -> tuple[dict[str, list[str]], list[str], dict[str, object]]:
    """What each of the ``people`` was to the model of each trait: training, held out first or new; whom of the fit's people the table lacks; and how many trained each trait. Everybody is
    ``NOT_TOLD`` to a version to give away, unless the user says that all of them are ``new``."""
    if not (result / PEOPLE).exists():
        return {trait: [NEW if new else NOT_TOLD] * len(people.names) for trait in traits}, [], {}
    used = read_table(result / PEOPLE)
    place, here = {name: row for row, name in enumerate(used["id"])}, set(people.names)
    if new and (known := [name for name in people.names if name in place]):
        raise InputError(f"{len(known):,} of the people in {people.path} were in the fit, such as {known[0]}, so not all of them are new. Leave out --new: this result knows who was in the fit")
    roles = {trait: [used[trait][place[name]] or NEW if name in place else NEW for name in people.names] for trait in traits}
    learned_from: dict[str, object] = {trait: sum(role in (TRAINING, HELD_OUT_FIRST) for role in used[trait]) for trait in traits if trait in used}
    return roles, [name for name in used["id"] if name not in here], learned_from


# ---- The fit


# Measured on 60 made-up traits of 150 to 500 people, 0 for all but the highest: where a tenth keeps its value the measured fit's score has an r2 of .25 and the yes/no fit's .32, where 3 in 100 do
# .15 and .22. Between a tenth and all it isn't measured.
_MOSTLY_ALIKE = 0.9
"""From this share of people with one and the same value on, somebody hears that a measured trait is probably predicted better as a yes/no one."""


def said_of_values(trait: str, values: F64Array, written: Sequence[str]) -> list[str]:
    """What somebody should know about the known ``values`` of a measured ``trait``, as ``written`` in their table, before they trust its fit: it takes what the genotypes leave for bell-shaped."""
    away = (values - values.mean()) ** 2
    farthest, (kinds, counts) = int(np.argmax(away)), np.unique(values, return_counts=True)
    lines = list[str]()
    if away[farthest] > 0.5 * away.sum():
        lines.append(f"{trait}: one person's value, {written[farthest]}, makes up {away[farthest] / away.sum():.1%} of its variance, and the more that is, the less the fit learns from all others. "
                     "If it is a mistake, write NA there")
    elif counts.max() >= _MOSTLY_ALIKE * values.size:
        lines.append(f"{trait} is {kinds[np.argmax(counts)]:g} for {counts.max() / values.size:.1%} of the people. Once yes/no fits are released, a yes/no trait, 1 for everybody else, is probably predicted better")
    return lines


def _request(
    store: DosageStore, people: People, folder: Path, traits: Sequence[str], covariates: Sequence[str], hold_out: str, budget: ComputeBudget, published: Sequence[Path],
) -> tuple[FitRequest, People, Reading, dict[str, str]]:
    """The first fit of ``traits`` on the people of the table (``_with_everybody`` makes the second one of it), those who count for it, who have every covariate and one of the traits, how
    the table was read, and the traits that nothing can be learned about, each with the reason: the others are fitted without them."""
    if both := sorted(set(traits) & set(covariates)):
        raise InputError(f"{both[0]} is given as a trait and as a covariate; it can only be one of them")
    if len(set(traits)) != len(traits):
        raise InputError("--traits names a trait twice")
    if named := [name for name in (*traits, *covariates) if name.lower() in ("id", "iid")]:
        raise InputError(f"{named[0]} says who each line is about, so it is neither a trait nor a covariate")
    values, kinds = zip(*(people.trait(trait) for trait in traits), strict=True)
    targets = np.column_stack(values)
    names, design, groups = people.covariates(covariates)
    reading = Reading(groups, frozenset(trait for trait in traits if people.one_is_no(trait)))
    unused = [name for name in people.table if name.lower() not in ("id", "iid", "fid", "family") and name not in (*traits, *covariates, hold_out)]
    if unused:
        tell(f"not used from {people.path.name}: {', '.join(unused)}")
    if not covariates:
        tell("no covariates: age, sex and the first principal components of the genotypes nearly always belong here (--covariates)")
    held = people.held_out(hold_out)
    if gaps := missing_by_name(names, design):
        tell("left out: " + ", ".join(f"{count:,} people without {name}" for name, count in gaps.items()))
    counted, silent = np.isfinite(design).all(axis=1), dict[str, str]()
    for trait, column in zip(traits, targets.T):
        own = np.flatnonzero(counted & np.isfinite(column))
        if not own.size:
            silent[trait] = "nobody with genotypes and every covariate has a value of it"
        elif np.ptp(column[own]) == 0.0:
            silent[trait] = f"it is {people.column(trait)[own[0]]} for everybody who counts, so nothing can be learned about it"
    if len(silent) == len(traits):
        raise InputError(f"{people.path}: " + "; ".join(f"{trait}: {reason}" for trait, reason in silent.items()))
    for trait, reason in silent.items():
        tell(f"{trait} is left out: {reason}")
    for trait, kind, column in zip(traits, kinds, targets.T):
        own = np.flatnonzero(counted & np.isfinite(column))
        if kind == TraitType.QUANTITATIVE and trait not in silent:
            for line in said_of_values(trait, column[own], [people.column(trait)[row] for row in own]):
                tell(line)
    good = [index for index, trait in enumerate(traits) if trait not in silent]
    traits, kinds, targets = [traits[index] for index in good], [kinds[index] for index in good], targets[:, good]
    known = np.isfinite(targets)
    kept = np.flatnonzero(counted & known.any(axis=1))
    if held[kept].all():
        raise InputError(f"everybody would be held out (--hold-out {hold_out}), and nobody is left to learn from. Does the family column say the same for everybody?")
    people = People(people.path, {name: [column[row] for row in kept] for name, column in people.table.items()}, [people.names[row] for row in kept], people.store_columns[kept])
    held, known = held[kept], known[kept]
    if (store.root / X_FILE).exists() and untold(np.array(read_table(store.root / X_FILE)["copies"], dtype=np.float64)[people.store_columns], design[kept]):
        tell("the genotypes have chromosome X, but no covariate tells men from women, so what differs between them can pass for an effect of X: add sex to --covariates")
    add_where_known(store)
    if silent_records := store.n_variants - stage0_candidates(store, people.store_columns, store_log_reliability(store)).size:
        tell(f"{silent_records:,} of the store's {store.n_variants:,} records are left out of the fit: all these people have the same of them, or their imputation quality is 0")
    scores = tuple(read_score(path, store.root / SITES_FILE, stated_build(store.root)) for path in published)
    for line in [line for score in scores for line in score.said()]:
        tell(line)
    return FitRequest(
        store=store, store_columns=people.store_columns, covariates=design[kept], covariate_names=tuple(names), covariate_columns=np.ones((len(traits), len(names)), dtype=bool),
        targets=targets[kept], training=known & ~held[:, None], model_names=tuple(traits), trait_types=tuple(kinds), research_ids=tuple(people.names), log_variance_offset=None,
        budget=budget, work_dir=work_folder(folder / FIRST_MODEL), seed=cohort_seed(store, people.names), published=scores,
    ), people, reading, silent


def _with_everybody(first: FitRequest, folder: Path) -> FitRequest:
    """The fit that is handed out: nobody is held out from it."""
    return replace(first, training=np.isfinite(first.targets), work_dir=work_folder(folder / MODEL))


def _fitted(request: FitRequest, target: Path) -> FittedModel:
    """The model of ``request`` in ``target``, fitted now or by an earlier run that stopped later on."""
    if not target.exists():
        save_fit(request, target)
    model = load_model(target)
    if model.provenance.problem_digest != request_problem(request):
        raise InputError(f"{target.parent} has a model of other genotypes, people, traits, covariates or published scores than this command asks for. Choose another name, or delete it")
    # A finished result stands as it is, whoever fitted it, and only its tables are made anew.
    if model.provenance.code_digest != code_digest() and not (target.parent / SUMMARY).exists():
        raise InputError(f"{target} was fitted by another version of this package. Delete that folder and it is fitted again, or choose another name for the result")
    return model


def _prevalences(asked: Sequence[str], request: FitRequest, silent: Collection[str]) -> dict[str, float]:
    """How common yes/no traits are in the population, from what was ``asked``, each TRAIT=SHARE. One of a ``silent`` trait, which is left out of the fit, isn't needed."""
    kinds, found = dict(zip(request.model_names, request.trait_types)), dict[str, float]()
    for given in asked:
        trait, _is, share = given.rpartition("=")
        if trait in silent:
            continue
        if trait not in kinds:
            raise InputError(f"--prevalence {given}: it takes TRAIT=SHARE, and {trait or given!r} is none of the traits {', '.join(kinds)}")
        if kinds[trait] != TraitType.BINARY:
            raise InputError(f"--prevalence {given}: {trait} is a measured trait; only a yes/no trait has a prevalence")
        try:
            found[trait] = float(share)
        except ValueError:
            found[trait] = np.nan
        if not 0.0 < found[trait] < 1.0:
            raise InputError(f"--prevalence {given}: the share of the population that has {trait} is a number between 0 and 1, such as 0.1 for one in ten")
    return found


def _own_or_new(folder: Path) -> None:
    """InputError where ``folder`` holds something else than what a fit writes, such as the store, whose name is easily given twice."""
    if folder.is_dir() and any(folder.iterdir()) and not any((folder / name).exists() for name in (LOG, MODEL, FIRST_MODEL)):
        raise InputError(f"{folder} is there already, and isn't a result of `sv-pgs fit`. RESULT is the name of a new folder")


def check_fit(store_path: Path, table: Path, folder: Path, traits: Sequence[str], covariates: Sequence[str], hold_out: str, prevalence: Sequence[str], budget: ComputeBudget, published: Sequence[Path] = ()) -> None:
    """``sv-pgs fit --check``: read the files as the fit would, say whom it learns from and what memory it needs, and stop."""
    _own_or_new(folder)
    with DosageStore.open(store_path) as store:
        request, _people, _reading, silent = _request(store, People.read(table, people_of(store), store_path), folder, traits, covariates, hold_out, budget, published)
        for name, kind, training, known in zip(request.model_names, request.trait_types, request.training.T, np.isfinite(request.targets).T):
            held = f"; {(known & ~training).sum():,} of them are held out from a first fit, which measures the score" if (known & ~training).any() else ""
            print(f"{name}: {'yes/no' if kind == TraitType.BINARY else 'measured'}, {known.sum():,} people to learn from{held}")
        _prevalences(prevalence, request, silent)
        print(memory_report(_with_everybody(request, folder)))


def fit_people(store_path: Path, table: Path, folder: Path, traits: Sequence[str], covariates: Sequence[str], hold_out: str, prevalence: Sequence[str], budget: ComputeBudget, published: Sequence[Path] = ()) -> dict[str, str]:
    """``sv-pgs fit``: fit the traits without the people held out, measure them on these, fit them on everybody, and write the result. Returns the traits without a fit, each with the reason.
    With a ``prevalence`` a finished result is taken up again: its models stay, and what each type of variant contributes is worked out anew."""
    if (folder / SUMMARY).exists() and not prevalence:
        raise FileExistsError(f"{folder} holds a finished result. Choose another name, or delete it")
    _own_or_new(folder)
    folder.mkdir(parents=True, exist_ok=True)
    with kept_in(folder / LOG):
        log(f"this machine: {budget.describe()}")
        return _fit_people(store_path, table, folder, traits, covariates, hold_out, prevalence, budget, published)


def _fit_people(store_path: Path, table: Path, folder: Path, traits: Sequence[str], covariates: Sequence[str], hold_out: str, prevalence: Sequence[str], budget: ComputeBudget, published: Sequence[Path] = ()) -> dict[str, str]:
    with DosageStore.open(store_path) as store:
        first, people, reading, silent = _request(store, People.read(table, people_of(store), store_path), folder, traits, covariates, hold_out, budget, published)
        common = _prevalences(prevalence, first, silent)
        everybody, held = _with_everybody(first, folder), np.isfinite(first.targets) & ~first.training
        measured: list[tuple[object, ...]] = []
        unmeasured: dict[str, str] = {}
        measuring: FittedModel | None = None
        if held.any():
            if not (folder / MODEL).exists():
                # The second fit is the larger one: what it lacks is said now, and not when the first is done.
                require_memory(replace(everybody, work_dir=folder))
                tell("two fits follow: a first one without the people held out, to measure the score on them, and then the model itself, on everybody")
            if not (folder / FIRST_MODEL).exists():
                (folder / ACCURACY).unlink(missing_ok=True)  # one that is there is that of a first model which somebody deleted
            measuring, unmeasured = _measuring(_fitted(first, folder / FIRST_MODEL))
            if (folder / ACCURACY).exists():
                measured = _measured_before(folder)
            elif measuring is not None:
                measured = _measured(measuring, first, held, store, people, folder, budget)
            _write_accuracy(folder, first, measured, unmeasured)
            if not (folder / MODEL).exists():
                tell(f"the score is measured, and {folder} has the accuracy. Now the model on everybody")
        whole = _fitted(everybody, folder / MODEL)
        reading.write(folder / COLUMNS, dict(zip(first.model_names, first.trait_types)), covariates)
        roles = np.where(first.training, TRAINING, np.where(held, HELD_OUT_FIRST, "NA"))
        write_table(folder / PEOPLE, ("id", *first.model_names), zip(people.names, *roles.T.tolist()))
        if (store_path / SITES_FILE).exists():
            shutil.copyfile(store_path / SITES_FILE, folder / SITES_FILE)
        (model,), failed = with_fit([whole])
        _write_accuracy(folder, first, measured, unmeasured | failed)
        if not (folder / NEIGHBOURS).exists():
            tell("which variants tell one that new people's files may lack")
            read = [scoring.store_rows for scoring in model.scoring]
            carry = told_rows(read, [scoring.coefficients for scoring in model.scoring])
            gauges = gauge_rows(read, [scoring.coefficients**2 + scoring.posterior_draws.variance for scoring in model.scoring], everybody.seed)
            learn(store, everybody.store_columns[everybody.training.any(axis=1)], np.union1d(carry, gauges), everybody.seed).write(folder / NEIGHBOURS)
        tell("what each type of variant contributes")
        types, = effect_report([model], store, _some(people, everybody.training.any(axis=1)), common, budget.host_bytes // 2, budget.cpu_threads)
        write_table(folder / TYPES, ("trait", *REPORT[1:]), types)
        if any(scoring.posterior_draws.genes is not None for scoring in model.scoring):
            write_table(folder / GENES, GENE_EFFECTS, gene_effects(model.model_names, model.scoring, store))
    good = _said_of_accuracy(measured, model, first=True) if measured else ["Nobody was measured, so nothing here says how good the score is.", ""]
    doubts = _doubts(model, silent | failed, {trait: reason for trait, reason in unmeasured.items() if trait not in failed}, first=bool(measured))
    unknown = [trait for trait, kind in zip(model.model_names, model.trait_types) if kind == TraitType.BINARY and trait not in common]
    more = [
        f"How much variance each type of variant has in {', '.join(unknown)} depends on how common that is in the population. If you know it, give the same command with --prevalence {unknown[0]}=SHARE: "
        f"the models stay, and {TYPES} gets those numbers.", "",
    ] if unknown else []
    summary = "\n".join([*good, *_said_of_published(first.published, model, measuring), *_said_of_types(types), *more, *doubts, *_files(folder)]) + "\n"
    aside = folder / f".{SUMMARY}"
    aside.write_text(summary, encoding="utf-8")
    os.replace(aside, folder / SUMMARY)
    print(summary, end="")
    return silent | failed


def _measuring(first: FittedModel) -> tuple[FittedModel | None, dict[str, str]]:
    """The first model's traits that have a fit, None for none, and the others, each with the reason: everybody may still be enough for these."""
    if len(first.failed) == len(first.model_names):
        return None, first.failed
    (model,), failed = with_fit([first])
    return model, failed


def _measured(model: FittedModel, first: FitRequest, held: BoolArray, store: DosageStore, people: People, folder: Path, budget: ComputeBudget) -> list[tuple[object, ...]]:
    """The accuracy of the first ``model`` in the people ``held`` out from it [people, traits], whose scores under it are written."""
    tell(f"scoring the {np.count_nonzero(held.any(axis=1)):,} people held out")
    used_as = dict(zip(first.model_names, np.where(first.training, TRAINING, np.where(held, HELD_OUT, "NA")).T.tolist()))
    observed, learned_from = dict(zip(first.model_names, first.targets.T)), dict(zip(first.model_names, first.training.sum(axis=0).tolist()))
    rows, measured = scored(model, store, people, np.flatnonzero(held.any(axis=1)), first.covariates, observed, used_as, learned_from, budget)
    write_table(folder / SCORES, SCORE_COLUMNS, [row for row in rows if row[-1] == HELD_OUT])
    return measured


def _measured_before(folder: Path) -> list[tuple[object, ...]]:
    """What ``_measured`` gave in an earlier run that stopped later on, but for the digits that a table leaves out."""
    table = read_table(folder / ACCURACY)
    return [
        (trait, kind, int(people), int(cases) if cases else "NA", source, measure, *(float(number) if number else np.nan for number in numbers), int(learned_from), "")
        for trait, kind, people, cases, source, measure, *numbers, learned_from, note in zip(*(table[name] for name in ACCURACY_COLUMNS)) if not note
    ]


def _write_accuracy(folder: Path, request: FitRequest, measured: Sequence[tuple[object, ...]], failed: dict[str, str]) -> None:
    if measured or failed:
        write_table(folder / ACCURACY, ACCURACY_COLUMNS, [*measured, *_without_fit(request, failed)])


def _without_fit(request: FitRequest, failed: dict[str, str]) -> list[tuple[object, ...]]:
    """A row of ACCURACY_COLUMNS for each trait that has no fit, with the reason, for whoever only opens the table."""
    kinds = dict(zip(request.model_names, request.trait_types))
    return [
        tuple((dict.fromkeys(ACCURACY_COLUMNS, "NA") | {"trait": trait, "kind": "yes/no" if kinds[trait] == TraitType.BINARY else "measured", "note": f"no fit: {reason}"}).values())
        for trait, reason in failed.items()
    ]


def _some(people: People, trained: BoolArray) -> I64Array:
    """Up to REPORT_PEOPLE of the people who ``trained``, drawn by their IDs, as columns of the store in its order."""
    rows = np.flatnonzero(trained).tolist()
    drawn = sorted(rows, key=lambda row: hashlib.sha256(f"report {people.names[row]}".encode()).digest())[:REPORT_PEOPLE]
    return np.sort(people.store_columns[drawn])


# ---- What is said at the end


def _said_of_accuracy(measured: Sequence[tuple[object, ...]], model: FittedModel, first: bool = False) -> list[str]:
    """The accuracy in words, a paragraph for each trait. What stands below each other is a share of the same thing: what a measured trait's score explains of what the covariates leave has a
    sentence of its own. ``first``: it is that of the first model, and not of the one that is handed out."""
    covariates, lines = list(dict.fromkeys(name.partition("=")[0] for name in model.covariate_names)), list[str]()
    names, leave = ", ".join(covariates), "leaves" if len(covariates) == 1 else "leave"
    for trait, rows in itertools.groupby(measured, itemgetter(0)):
        found = {row[4]: row for row in rows}
        _trait, _kind, people, cases, _from, measure, _value, _low, _high, learned_from, _note = found["score"]
        head = f"{trait}, in {people:,} people " + (f"held out from a first model, which learned from {learned_from:,} others" if first else "who weren't in the fit") + (f", {cases:,} of them cases" if isinstance(cases, int) else "")
        lines += [""] * bool(lines) + [f"{head}: {'AUC (0.5 is chance, 1 is perfect)' if measure == 'auc' else 'share of the variance explained'}"]
        if "covariates" not in found:
            lines.append(f"  the genetic score: {_shown(found['score'])}")
            continue
        lines += [f"  {names} alone: {_shown(found['covariates'])}", f"  with the genetic score: {_shown(found['both'])}"]
        lines.append(f"  the genetic score alone: {_shown(found['score'])}" if measure == "auc" else f"Of what {names} {leave}, the genetic score explains: {_shown(found['score'])}")
    if first:
        settled = [trait for trait, own in zip(model.model_names, model.converged) if own and trait in {row[0] for row in measured}]
        whole = len(settled) == len({row[0] for row in measured})
        better = f"{'It' if whole else 'For ' + ', '.join(settled) + ' it'} should be a little better than that, but nobody is left to measure it." if settled else "Nobody is left to measure it."
        lines.append(f"The final model learned from everybody. {better}")
    return [*lines, ""]


def _said_of_published(scores: Sequence[PublishedScore], model: FittedModel, first: FittedModel | None) -> list[str]:
    """What the fits made of the published ``scores``: each one's weight in the ``model``, and in the ``first`` one, whose accuracy is told."""
    if not scores:
        return []
    names = [score.name for score in scores]
    lines = ["Published scores in the model. The weight is what one standard deviation of the score adds to the trait, in its own unit or in log odds; after it stands its standard error. A weight of less than about two of these may be chance:"]
    for index, trait in enumerate(model.model_names):
        for place, name in enumerate(names):
            weights = f"{model.certificate[PUBLISHED_WEIGHT][index, place]:.3g} ({model.certificate[PUBLISHED_ERROR][index, place]:.2g})"
            if first is not None and trait in first.model_names:
                before = first.model_names.index(trait)
                weights += f"; in the first model {first.certificate[PUBLISHED_WEIGHT][before, place]:.3g} ({first.certificate[PUBLISHED_ERROR][before, place]:.2g})"
            lines.append(f"  {trait}: {name} {weights}")
        if found_nothing(model.certificate)[index]:
            lines.append(f"  {trait}: beyond the published scores the fit found no genetic variance it can measure, so its scores have no range")
    behind = "the study behind " + names[0] if len(names) == 1 else "the studies behind " + ", ".join(names[:-1]) + " and " + names[-1]
    return [
        *lines, *(line for score in scores for line in score.said()),
        f"The accuracy holds only if nobody here was in {behind}. Otherwise it is too high, and the score counts for too much in new people as well.",
        "The shares of the types of variants count what these scores add. They seldom list structural variants, so the share of those can come out too small.", "",
    ]


def _shown(row: tuple[object, ...]) -> str:
    value, low, high = (float(str(number)) for number in row[6:9])
    return f"{value:.3f} (95% range {low:.3f} to {high:.3f})" if np.isfinite(value) else "can't be measured, it is the same for everybody or there are too few people"


def _said_of_types(types: Sequence[tuple[object, ...]]) -> list[str]:
    """Each type's share of the genetic variance beside its share of the variants."""
    lines: list[str] = []
    for trait in dict.fromkeys(row[0] for row in types):
        own = [row for row in types if row[0] == trait]
        shares = {row[2]: (float(row[5]), int(row[3])) for row in own if row[4] == "share" and row[2] not in (ALL, ALL_SMALL, ALL_STRUCTURAL)}
        if not shares:
            lines += [f"{trait}: {own[0][-1]}, so nothing is said about types of variants.", ""]
            continue
        total = sum(count for _share, count in shares.values())
        lines += [f"{trait}, share of the genetic variance by type of variant (experimental, an estimate without a range):"]
        lines += [f"  {kind}: {share:.1%} from {count:,} variants, {count / total:.1%} of all" for kind, (share, count) in shares.items()]
        if any(row[2] == ALL_STRUCTURAL for row in own):
            lines.append(f"  SVs that are typed with errors show too little here: a part of theirs counts for the small variants beside them ({PAGE})")
        lines.append("")
    return lines


def _doubts(model: FittedModel, failed: dict[str, str], unmeasured: Mapping[str, str] | None = None, first: bool = False) -> list[str]:
    """What to be careful about: the traits that ``failed``, those ``unmeasured`` because only the first model has no fit for them, and what didn't settle. ``first``: the accuracy that was told is
    the first model's."""
    lines = [f"{trait}: NO FIT, so it has no scores: {reason}" for trait, reason in failed.items()]
    lines += [f"{trait}: its accuracy isn't measured, because the first model has no fit for it: {reason}" for trait, reason in (unmeasured or {}).items()]
    accuracy = "The accuracy above is the first model's and need not hold for this one" if first else "Go by the accuracy in people who weren't in the fit"
    for index, (trait, kind, settled) in enumerate(zip(model.model_names, model.trait_types, model.converged)):
        if trait in failed:
            continue
        if not settled:
            left = f"its {LOG} says what was left"
            if kind != TraitType.BINARY and np.isfinite(change := float(model.certificate["law_change"][index])):
                left = f"over its last passes through the genome the score still changed, by about {change:.2g} of r2"
            lines.append(f"{trait}: the fit did not settle: {left}. {accuracy}; what the score's range and the types of variants say is less sure.")
        if kind == TraitType.BINARY:
            lines.append(f"{trait}: the range from score_low to score_high is usually too narrow for a yes/no trait.")
    return [*lines, ""] if lines else []


def _files(folder: Path) -> list[str]:
    said = {
        MODEL: "the model, for `sv-pgs score`", ACCURACY: "how good the first model is in the people held out from it", SCORES: "their scores under it, for a study on these same people",
        TYPES: "what each type of variant contributes", GENES: "the effects of variants that break or add genes, their own and the genes'", PEOPLE: "who trained the model, and who was held out first",
        COLUMNS: "how your table of people was read", FIRST_MODEL: "the first model, which `sv-pgs share` needs", SITES_FILE: "the variants it knows, without genotypes",
        NEIGHBOURS: "which variants stand in for one that new people's files lack", LOG: "everything the run said",
    }
    return [f"In {folder} ({PAGE} explains every column):"] + [f"  {name}: {what}" for name, what in said.items() if (folder / name).exists()]
