"""``sv-pgs fit`` and ``sv-pgs score``: a store and a table of people in, tables that a person can open out. docs/files.md explains every column.

A result is a folder. ``summary.txt`` is written last: with it the result is finished, and without it the same command goes on where the last one stopped."""
from __future__ import annotations

import hashlib
import itertools
import os
import shutil
from collections.abc import Sequence
from operator import itemgetter
from pathlib import Path

import numpy as np
from scipy import stats

from sv_pgs._typing import BoolArray, F64Array, I64Array
from sv_pgs.artifact import FittedModel, Prediction, load_model, predict, with_fit
from sv_pgs.compute_budget import ComputeBudget
from sv_pgs.config import InputError, TraitType
from sv_pgs.dosage_store import DosageStore
from sv_pgs.effects_by_type import ALL, ALL_SMALL, ALL_STRUCTURAL, REPORT, REPORT_PEOPLE, effect_report
from sv_pgs.fit_model import FitRequest, cohort_seed, memory_report, request_problem, save_fit, work_folder
from sv_pgs.genotype_files import SITES_FILE
from sv_pgs.known_genes import add_where_known
from sv_pgs.other_records import carried_over
from sv_pgs.progress import kept_in, log, tell
from sv_pgs.tables import People, missing_by_name, read_table, write_table

MODEL, LOG, PEOPLE, SCORES, ACCURACY, TYPES, SUMMARY = "model", "log.txt", "people.tsv", "held_out_scores.tsv", "accuracy.tsv", "variant_types.tsv", "summary.txt"
TRAINING, HELD_OUT = "training", "held out"
SCORE_COLUMNS = ("id", "trait", "score", "score_low", "score_high", "prediction", "observed", "used_as")
ACCURACY_COLUMNS = ("trait", "kind", "people", "cases", "from", "measure", "value", "low", "high", "note")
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


def accuracy(trait: str, kind: TraitType, observed: F64Array, score: F64Array, prediction: F64Array) -> list[tuple[object, ...]]:
    """The rows of ACCURACY_COLUMNS for people whose trait was ``observed``: of the genetic ``score`` alone, of the covariates alone, and of the ``prediction``
    from both, a yes/no trait's on the log odds. Of a measured trait the score explains what the covariates leave."""
    covariates = prediction - score
    binary = kind == TraitType.BINARY
    measure, of = ("auc", _auc) if binary else ("r2", _r2)
    found = {"score": of(observed if binary else observed - covariates, score), "covariates": of(observed, covariates), "both": of(observed, prediction)}
    # The covariates' part is a difference of two rounded numbers: what is no more than their rounding tells nobody apart.
    if np.ptp(covariates) <= 2.0 * np.finfo(np.float64).eps * (np.abs(prediction).max() + np.abs(score).max()):
        found = {"score": found["score"]}
    cases = int(observed.sum()) if binary else "NA"
    return [(trait, "yes/no" if binary else "measured", observed.size, cases, source, measure, *values, "") for source, values in found.items()]


# ---- Scores


def scored(
    model: FittedModel, store: DosageStore, people: People, chosen: I64Array, covariates: F64Array, observed: dict[str, F64Array], used_as: dict[str, list[str]], budget: ComputeBudget,
) -> tuple[list[tuple[object, ...]], list[tuple[object, ...]]]:
    """The rows of SCORE_COLUMNS for the people ``chosen`` of the table, and those of ACCURACY_COLUMNS from the ones who have a value ``observed`` and didn't train the model.
    Whoever lacks a covariate has a score, but no prediction."""
    whole = np.isfinite(covariates[chosen]).all(axis=1)
    found: Prediction = predict(model, store, people.store_columns[chosen], np.where(np.isfinite(covariates[chosen]), covariates[chosen], 0.0), budget)
    rows: list[tuple[object, ...]] = []
    measured: list[tuple[object, ...]] = []
    for index, (trait, kind) in enumerate(zip(model.model_names, model.trait_types)):
        score, (low, high) = found.genetic.means[:, index], found.genetic_range[:, :, index]
        prediction = np.where(whole, found.predictive_mean[:, index], np.nan)
        known = observed.get(trait, np.full(len(people.names), np.nan))[chosen]
        roles = [used_as.get(trait, [])[place] if trait in used_as else "new" for place in chosen.tolist()]
        rows += zip([people.names[place] for place in chosen.tolist()], [trait] * chosen.size, score, low, high, prediction, known, roles)
        counted = np.isfinite(known) & whole & (np.array(roles, dtype=object) != TRAINING)
        if counted.any():
            measured += accuracy(trait, kind, known[counted], score[counted], found.linear_predictor[counted, index])
    return rows, measured


def score_people(result: Path, store_path: Path, table: Path, output: Path, budget: ComputeBudget) -> dict[str, str]:
    """``sv-pgs score``: the scores of a table's people under the model of ``result``. Where the table has the trait itself, the accuracy among those who didn't train the model is written beside
    them. Returns the traits without a fit, each with the reason."""
    beside = output.with_name(f"{output.stem}.{ACCURACY}")
    for path in (output, beside):
        if path.exists():
            raise FileExistsError(f"{path} exists already. Choose another name, or delete it")
    # A version to give away has no list of people, and is written whole.
    if not (result / MODEL).exists() or not ((result / PEOPLE).exists() or (result / SUMMARY).exists()):
        raise InputError(f"{result} has no fitted model yet. `sv-pgs fit` writes one; if it stopped, run the same command again and it goes on")
    with kept_in(output.with_name(f"{output.stem}.{LOG}")):
        return _score_people(result, store_path, table, output, beside, budget)


def _score_people(result: Path, store_path: Path, table: Path, output: Path, beside: Path, budget: ComputeBudget) -> dict[str, str]:
    (model,), failed = with_fit([load_model(result / MODEL)])
    with DosageStore.open(store_path) as store:
        people = People.read(table, people_of(store), store_path)
        covariates = people.as_fitted(model.covariate_names)
        if gaps := missing_by_name(model.covariate_names, covariates):
            tell("no prediction for " + ", ".join(f"{count:,} people without {name}" for name, count in gaps.items()) + "; their scores don't need it")
        used_as, _absent = used_by(result, people, model.model_names)
        observed = {trait: people.trait(trait)[0] for trait in model.model_names if trait in people.table and any(people.table[trait])}
        model, cost = carried_over(model, result / SITES_FILE, store, store_path / SITES_FILE)
        for line in cost:
            log(line)
        rows, measured = scored(model, store, people, np.arange(len(people.names)), covariates, observed, used_as, budget)
    write_table(output, SCORE_COLUMNS, rows)
    nobody = "How good the scores are can only be said from people whose trait is known and who weren't in the fit, and here are none."
    if (result / ACCURACY).exists():
        nobody += f" {result / ACCURACY} says it for the people held out of the fit."
    print("\n".join([*(_said_of_accuracy(measured, model) if measured else [nobody, ""]), *cost, *_doubts(model, failed), f"Scores: {output}"]))
    if measured:
        write_table(beside, ACCURACY_COLUMNS, measured)
        print(f"Accuracy among the people who didn't train the model: {beside}")
    return failed


def people_of(store: DosageStore) -> list[str]:
    """The people of a store, by its columns."""
    return [name for half in store.half_samples() for name in half.names]


def used_by(result: Path, people: People, traits: Sequence[str]) -> tuple[dict[str, list[str]], list[str]]:
    """What each of the ``people`` was to the model of each trait: training, held out or new; and whom of the fit's people the table lacks. A version to give away (``share``) doesn't say who
    trained it, so everybody is new to it."""
    used = read_table(result / PEOPLE) if (result / PEOPLE).exists() else {"id": []}
    place, here = {name: row for row, name in enumerate(used["id"])}, set(people.names)
    return {trait: [used[trait][place[name]] or "new" if name in place else "new" for name in people.names] for trait in traits}, [name for name in used["id"] if name not in here]


# ---- The fit


def _request(store: DosageStore, people: People, folder: Path, traits: Sequence[str], covariates: Sequence[str], hold_out: str, budget: ComputeBudget) -> tuple[FitRequest, People]:
    """The fit of ``traits`` on the people of the table, and those who count for it: they have every covariate and one of the traits."""
    if both := sorted(set(traits) & set(covariates)):
        raise InputError(f"{both[0]} is given as a trait and as a covariate; it can only be one of them")
    if len(set(traits)) != len(traits):
        raise InputError("--traits names a trait twice")
    values, kinds = zip(*(people.trait(trait) for trait in traits), strict=True)
    targets = np.column_stack(values)
    names, design = people.covariates(covariates)
    unused = [name for name in people.table if name.lower() not in ("id", "iid", "fid", "family") and name not in (*traits, *covariates, hold_out)]
    if unused:
        tell(f"not used from {people.path.name}: {', '.join(unused)}")
    if not covariates:
        tell("no covariates: age, sex and the first principal components of the genotypes nearly always belong here (--covariates)")
    held = people.held_out(hold_out)
    if gaps := missing_by_name(names, design):
        tell("left out: " + ", ".join(f"{count:,} people without {name}" for name, count in gaps.items()))
    known = np.isfinite(targets)
    kept = np.flatnonzero(np.isfinite(design).all(axis=1) & known.any(axis=1))
    if not kept.size:
        raise InputError(f"nobody in {people.path} has genotypes, a trait and every covariate")
    if held[kept].all():
        raise InputError(f"everybody would be held out (--hold-out {hold_out}), and nobody is left to learn from. Does the family column say the same for everybody?")
    people = People(people.path, {name: [column[row] for row in kept] for name, column in people.table.items()}, [people.names[row] for row in kept], people.store_columns[kept])
    held, known = held[kept], known[kept]
    add_where_known(store)
    return FitRequest(
        store=store, store_columns=people.store_columns, covariates=design[kept], covariate_names=tuple(names), covariate_columns=np.ones((len(traits), len(names)), dtype=bool),
        targets=targets[kept], training=known & ~held[:, None], model_names=tuple(traits), trait_types=tuple(kinds), research_ids=tuple(people.names), log_variance_offset=None,
        budget=budget, work_dir=work_folder(folder / MODEL), seed=cohort_seed(store.root, people.names),
    ), people


def check_fit(store_path: Path, table: Path, folder: Path, traits: Sequence[str], covariates: Sequence[str], hold_out: str, budget: ComputeBudget) -> None:
    """``sv-pgs fit --check``: read the files as the fit would, say whom it learns from and what memory it needs, and stop."""
    with DosageStore.open(store_path) as store:
        request, _people = _request(store, People.read(table, people_of(store), store_path), folder, traits, covariates, hold_out, budget)
        for name, kind, training, known in zip(request.model_names, request.trait_types, request.training.T, np.isfinite(request.targets).T):
            print(f"{name}: {'yes/no' if kind == TraitType.BINARY else 'measured'}, {training.sum():,} people to learn from, {(known & ~training).sum():,} held out")
        print(memory_report(request))


def fit_people(store_path: Path, table: Path, folder: Path, traits: Sequence[str], covariates: Sequence[str], hold_out: str, budget: ComputeBudget) -> dict[str, str]:
    """``sv-pgs fit``: fit the traits, measure them on the people held out, and write the result. Returns the traits without a fit, each with the reason."""
    if (folder / SUMMARY).exists():
        raise FileExistsError(f"{folder} holds a finished result. Choose another name, or delete it")
    folder.mkdir(parents=True, exist_ok=True)
    with kept_in(folder / LOG):
        log(f"this machine: {budget.describe()}")
        return _fit_people(store_path, table, folder, traits, covariates, hold_out, budget)


def _fit_people(store_path: Path, table: Path, folder: Path, traits: Sequence[str], covariates: Sequence[str], hold_out: str, budget: ComputeBudget) -> dict[str, str]:
    with DosageStore.open(store_path) as store:
        request, people = _request(store, People.read(table, people_of(store), store_path), folder, traits, covariates, hold_out, budget)
        held = np.isfinite(request.targets) & ~request.training
        used_as = {trait: [TRAINING if trained else HELD_OUT if out else "NA" for trained, out in zip(request.training[:, index], held[:, index])] for index, trait in enumerate(request.model_names)}
        if not (folder / MODEL).exists():
            save_fit(request, folder / MODEL)
        whole = load_model(folder / MODEL)
        if whole.provenance.problem_digest != request_problem(request):
            raise InputError(f"{folder} has a model of other people, traits or covariates than this command asks for. Choose another name, or delete it")
        write_table(folder / PEOPLE, ("id", *traits), zip(people.names, *used_as.values()))
        if (store_path / SITES_FILE).exists():
            shutil.copyfile(store_path / SITES_FILE, folder / SITES_FILE)
        (model,), failed = with_fit([whole])
        measured: list[tuple[object, ...]] = []
        if held.any():
            tell(f"scoring the {np.count_nonzero(held.any(axis=1)):,} people held out")
            observed = {trait: request.targets[:, index] for index, trait in enumerate(request.model_names)}
            rows, measured = scored(model, store, people, np.flatnonzero(held.any(axis=1)), request.covariates, observed, used_as, budget)
            write_table(folder / SCORES, SCORE_COLUMNS, [row for row in rows if row[-1] == HELD_OUT])
        if measured or failed:
            write_table(folder / ACCURACY, ACCURACY_COLUMNS, [*measured, *_without_fit(request, failed)])
        tell("what each type of variant contributes")
        types, = effect_report([model], store, _some(people, request.training.any(axis=1)), {}, budget.host_bytes // 2, budget.cpu_threads)
        write_table(folder / TYPES, ("trait", *REPORT[1:]), types)
    good = _said_of_accuracy(measured, model) if measured else ["Nobody was held out, so nothing here says how good the score is.", ""]
    summary = "\n".join([*good, *_said_of_types(types), *_doubts(model, failed), *_files(folder, bool(measured))]) + "\n"
    aside = folder / f".{SUMMARY}"
    aside.write_text(summary, encoding="utf-8")
    os.replace(aside, folder / SUMMARY)
    print(summary, end="")
    return failed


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


def _said_of_accuracy(measured: Sequence[tuple[object, ...]], model: FittedModel) -> list[str]:
    """The accuracy in words, a paragraph for each trait. What stands below each other is a share of the same thing: what a measured trait's score explains of what the covariates leave has a
    sentence of its own."""
    names, lines = ", ".join(dict.fromkeys(name.partition("=")[0] for name in model.covariate_names)), list[str]()
    for trait, rows in itertools.groupby(measured, itemgetter(0)):
        found = {row[4]: row for row in rows}
        _trait, _kind, people, cases, _from, measure, *_values = found["score"]
        head = f"{trait}, in {people:,} people who weren't in the fit" + (f", {cases:,} of them cases" if isinstance(cases, int) else "")
        lines += [""] * bool(lines) + [f"{head}: {'AUC (0.5 is chance, 1 is perfect)' if measure == 'auc' else 'share of the variance explained'}"]
        if "covariates" not in found:
            lines.append(f"  the genetic score: {_shown(found['score'])}")
            continue
        lines += [f"  {names} alone: {_shown(found['covariates'])}", f"  with the genetic score: {_shown(found['both'])}"]
        lines.append(f"  the genetic score alone: {_shown(found['score'])}" if measure == "auc" else f"Of what {names} leave, the genetic score explains: {_shown(found['score'])}")
    return [*lines, ""]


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
        lines += [f"  {kind}: {share:.1%} from {count:,} variants, {count / total:.1%} of all" for kind, (share, count) in shares.items()] + [""]
    return lines


def _doubts(model: FittedModel, failed: dict[str, str]) -> list[str]:
    lines = [f"{trait}: NO FIT, so it has no scores: {reason}" for trait, reason in failed.items()]
    for trait, kind, settled in zip(model.model_names, model.trait_types, model.converged):
        if trait in failed:
            continue
        if not settled:
            lines.append(f"{trait}: the fit did not settle (its {LOG} says what was left). Go by the accuracy in people who weren't in the fit; what the score's range and the types of variants say is less sure.")
        if kind == TraitType.BINARY:
            lines.append(f"{trait}: the range from score_low to score_high is usually too narrow for a yes/no trait.")
    return [*lines, ""] if lines else []


def _files(folder: Path, held_out: bool) -> list[str]:
    said = {
        ACCURACY: "how good the score is in the people held out", SCORES: "their scores", TYPES: "what each type of variant contributes", PEOPLE: "who trained the model and who was held out",
        MODEL: "the model, for `sv-pgs score`", SITES_FILE: "the variants it knows, without genotypes", LOG: "everything the run said",
    }
    return [f"In {folder} ({PAGE} explains every column):"] + [f"  {name}: {what}" for name, what in said.items() if (folder / name).exists() and (held_out or name not in (ACCURACY, SCORES))]
