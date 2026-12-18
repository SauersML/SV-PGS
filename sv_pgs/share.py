"""``sv-pgs share``: a second version of a fitted model, to be given away, without the variants that only few people carry. The fit's own model stays as it is.

A model names nobody, but it lists the variants of the people it was trained on, also those that only one of them has. The version to give away keeps the variants that enough of the people who
trained a trait carry, for that trait. Its scores lack what the others would add, so their range is wider (``other_records.moved``). What that costs is measured on the first model of the fit, which
didn't see the people held out: it loses the same variants."""
from __future__ import annotations

import gzip
import math
import os
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import numpy as np

from sv_pgs._typing import BoolArray, F64Array, I64Array
from sv_pgs.artifact import FittedModel, load_model, model_subset, save_model, sites_digest, with_fit
from sv_pgs.code_arrays import DEFAULT_INNER_CHUNK_ROWS
from sv_pgs.compute_budget import ComputeBudget
from sv_pgs.config import InputError, TraitType, VariantClass
from sv_pgs.dosage_store import VARIANT_CLASSES, DosageStore, StoreRowReader
from sv_pgs.finished import remove_tree
from sv_pgs.fit_model import work_folder
from sv_pgs.genotype_files import SITES_FILE
from sv_pgs.neighbours import NEIGHBOURS, Neighbours
from sv_pgs.other_records import Found, moved
from sv_pgs.progress import tell
from sv_pgs.results import ACCURACY, ACCURACY_COLUMNS, COLUMNS, FIRST_MODEL, HELD_OUT, HELD_OUT_FIRST, MODEL, PEOPLE, SUMMARY, TRAINING, people_of, scored, used_by
from sv_pgs.tables import People, Reading, read_table, write_packed, write_table


def carriers_of(store: DosageStore, columns: I64Array, training: BoolArray, rows: I64Array) -> I64Array:
    """[rows, traits]: how many of the people who trained a trait, ``training`` [people, traits], carry the rarer allele of each of the ascending ``rows``. A dosage counts as the nearest number
    of copies. Of a copy number: how many have another one than most people, or as many as most, whichever are fewer."""
    order, table = np.argsort(columns), store.variant_table
    reader, inside = StoreRowReader(store, columns[order]), training[order].astype(np.float32)
    units, origin = np.asarray(table.codes_per_unit)[rows].astype(np.float32), np.asarray(table.value_origin)[rows].astype(np.float32)
    copy_number = np.asarray(table.variant_class)[rows] == VARIANT_CLASSES.index(VariantClass.COPY_NUMBER)
    counted, at_once = np.empty((rows.size, training.shape[1]), dtype=np.int64), DEFAULT_INNER_CHUNK_ROWS * store.reader_threads
    for first in range(0, rows.size, at_once):
        own = slice(first, first + at_once)
        copies = np.rint(reader.read(rows[own]) / units[own, None]) + origin[own, None]
        others = np.where(copy_number[own, None], copies == 0, copies < 2)
        counted[own] = np.minimum((copies != 0).astype(np.float32) @ inside, others.astype(np.float32) @ inside)
    return counted


def _rests_on_few(kind: TraitType, observed: F64Array, covariates: F64Array, names: Sequence[str], carriers: int) -> str | None:
    """Why the model of a trait can't be given away at all, None where it can: fewer than ``carriers`` people trained it, are its cases or its others, or tell a covariate's effect."""
    if observed.size < carriers:
        return f"fewer than {carriers:,} people trained it"
    if kind == TraitType.BINARY and min(cases := int(observed.sum()), observed.size - cases) < carriers:
        return f"fewer than {carriers:,} of the people who trained it are {'cases' if 2 * cases < observed.size else 'no cases'}"
    for name, values in zip(names, covariates.T):
        if 0 < observed.size - np.unique(values, return_counts=True)[1].max() < carriers:
            return f"the effect of the covariate {name} comes from fewer than {carriers:,} people. Put small groups together in the table of people, and fit again"
    return None


def _without_rare(model: FittedModel, enough: Sequence[I64Array], records: int) -> tuple[FittedModel, list[float]]:
    """The model with only the store's rows that each trait has ``enough`` carriers for, still by their numbers in the store, and the part of each score's variance that they hold."""
    none, kept = np.zeros(records), []
    for scoring, rows in zip(model.scoring, enough, strict=True):
        row = np.full(records, -1, dtype=np.int64)
        row[rows] = rows
        own, lost = moved(scoring, Found(row, none.astype(bool), none.astype(np.int8), none.astype(bool), np.ones(records)), none, Neighbours.none(), None)
        kept.append((replace(own, constant=None), 1.0 - float(lost.sum())))
    scorings, parts = zip(*kept, strict=True)
    return replace(model, scoring=scorings), list(parts)


def _write_sites(whole: Path, output: Path, kept: BoolArray) -> None:
    """The lines of the ``kept`` records of a list of sites."""
    records = iter(kept.tolist())
    with gzip.open(whole, "rt", encoding="utf-8") as lines, write_packed(output) as handle:
        handle.writelines(line for line in lines if line.startswith("#") or next(records))


def _may_be_told(line: Sequence[object], carriers: int) -> bool:
    """Whether a line of ACCURACY_COLUMNS counts no fewer than ``carriers`` people, cases or others."""
    people, cases = line[2], line[3]
    return isinstance(people, int) and people >= carriers and (not isinstance(cases, int) or min(cases, people - cases) >= carriers)


def _said(trait: str, kept: int, records: int, part: float, own: Sequence[object] | None, full: Sequence[object] | None, carriers: int) -> list[str]:
    """What is left of a trait's model, and what that costs in the people held out from the first model: the line of ACCURACY_COLUMNS on the genetic score that this one has without the same variants,
    and that of the ``full`` first model."""
    lines = [f"{trait}: {kept:,} of its {records:,} variants, which carry {'all' if kept == records else f'at least {math.floor(100.0 * part)}%'} of the score's variance"]
    if own is None or full is None:
        return [*lines, f"  fewer than {carriers:,} people, cases or others were held out from a first model, so what that costs isn't said"]
    measure = "an AUC of" if own[5] == "auc" else "an r2 of"
    return [*lines, f"  in {own[2]:,} people held out from the first model, that one's genetic score has {measure} {own[6]:.3f} without the same variants, and {full[6]:.3f} with them"]


def _price(
    result: Path, store: DosageStore, people: People, covariates: F64Array, observed: dict[str, F64Array], used_as: dict[str, list[str]], enough: dict[str, I64Array], carriers: int, budget: ComputeBudget,
) -> tuple[list[tuple[object, ...]], list[tuple[object, ...]]]:
    """The lines of ACCURACY_COLUMNS that may be told of the fit's first model in the people held out from it, with all its variants and with only the store's rows that each trait has ``enough``
    carriers for."""
    if not (result / FIRST_MODEL).exists():
        return [], []
    first = load_model(result / FIRST_MODEL)
    traits = [trait for trait in first.model_names if trait in enough and trait not in first.failed]
    if not traits:
        return [], []
    first = model_subset(first, traits)
    kept, _parts = _without_rare(first, [np.intersect1d(enough[trait], scoring.store_rows) for trait, scoring in zip(traits, first.scoring)], store.n_variants)
    roles = {trait: [HELD_OUT if role == HELD_OUT_FIRST else role for role in used_as[trait]] for trait in traits}
    held = np.flatnonzero(np.any([np.array(own) == HELD_OUT for own in roles.values()], axis=0))
    learned_from = {trait: own.count(TRAINING) for trait, own in roles.items()}
    full, less = ([line for line in scored(one, store, people, held, covariates, observed, roles, learned_from, budget)[1] if _may_be_told(line, carriers)] for one in (first, kept))
    return full, less


def share_model(result: Path, store_path: Path, table: Path, output: Path, carriers: int, budget: ComputeBudget) -> dict[str, str]:
    """``sv-pgs share``: write the version of the model in ``result`` that keeps what at least ``carriers`` people carry into the new folder ``output``. ``store_path`` and ``table`` are those of
    the fit. Returns the traits that it leaves out, each with the reason."""
    if output.exists():
        raise FileExistsError(f"{output} exists already. Choose another name, or delete it")
    if carriers < 1:
        raise InputError("--carriers is a number of people, at least 1")
    if not all((result / name).exists() for name in (SUMMARY, PEOPLE, COLUMNS, SITES_FILE)):
        raise InputError(f"{result} is not a finished result of `sv-pgs fit`")
    (model,), left_out = with_fit([load_model(result / MODEL)])
    with DosageStore.open(store_path) as store:
        if sites_digest(store.root) != model.provenance.sites_digest:
            raise InputError(f"{store_path} is not the store that {result} was fitted on")
        people = People.read(table, people_of(store), store_path)
        used_as, missing, _learned_from = used_by(result, people, model.model_names)
        if missing:
            raise InputError(f"{table} lacks {len(missing):,} people of the fit, such as {missing[0]}. Give the table that the fit was given")
        reading = Reading.read(result / COLUMNS)
        covariates = people.as_fitted(model.covariate_names, reading.groups)
        observed = {trait: people.trait_as_fitted(trait, kind, trait in reading.one_is_no) for trait, kind in zip(model.model_names, model.trait_types)}
        training = np.column_stack([np.isin(used_as[trait], (TRAINING, HELD_OUT_FIRST)) for trait in model.model_names])
        rows = np.unique(np.concatenate([scoring.store_rows for scoring in model.scoring]))
        tell(f"counting who carries each of {rows.size:,} variants")
        counted, enough = carriers_of(store, people.store_columns, training, rows), {}
        for index, (trait, scoring) in enumerate(zip(model.model_names, model.scoring)):
            own, used = training[:, index], np.asarray(model.covariate_columns)[index]
            enough[trait] = np.intersect1d(rows[counted[:, index] >= carriers], scoring.store_rows)
            reason = _rests_on_few(scoring.trait_type, observed[trait][own], covariates[own][:, used], np.array(model.covariate_names)[used].tolist(), carriers)
            if reason or not enough[trait].size:
                left_out[trait] = reason or f"none of its variants has {carriers:,} carriers"
        traits = [trait for trait in model.model_names if trait not in left_out]
        if not traits:
            raise InputError(f"nothing can be given away with --carriers {carriers}: " + "; ".join(f"{trait}: {reason}" for trait, reason in left_out.items()))
        model = model_subset(model, traits)
        shared, parts = _without_rare(model, [enough[trait] for trait in traits], store.n_variants)
        full_lines, own_lines = _price(result, store, people, covariates, observed, used_as, {trait: enough[trait] for trait in traits}, carriers, budget)
        kept = np.zeros(store.n_variants, dtype=bool)
        kept[np.concatenate([scoring.store_rows for scoring in shared.scoring])] = True
    number = np.cumsum(kept) - 1
    work = work_folder(output)
    if work.exists():
        remove_tree(work)
    work.mkdir(parents=True)
    # Its records have numbers of their own, also for the draws' weights, so that no gap says where one was left out, and the digests of the people's data stay behind: a score needs none of them.
    provenance = replace(shared.provenance, store_digest="", sites_digest="", cohort_digest="", offset_digest="", problem_digest="")
    save_model(work / MODEL, replace(shared, provenance=provenance, scoring=tuple(
        replace(scoring, store_rows=number[scoring.store_rows], posterior_draws=replace(scoring.posterior_draws, row_ids=None)) for scoring in shared.scoring
    )))
    _write_sites(result / SITES_FILE, work / SITES_FILE, kept)
    # What two rare variants have to do with each other can rest on a few people, so none of it is given away.
    Neighbours.none().write(work / NEIGHBOURS)
    columns = read_table(result / COLUMNS)
    write_table(work / COLUMNS, list(columns), [[value or "NA" for value in line] for line in zip(*columns.values()) if line[1] != "trait" or line[0] in traits])
    if own_lines:
        write_table(work / ACCURACY, ACCURACY_COLUMNS, own_lines)
    of_score = [{line[0]: line for line in lines if line[4] == "score"} for lines in (own_lines, full_lines)]
    said = [f"A model without the variants that fewer than {carriers:,} of the people who trained a trait carry: {np.count_nonzero(~kept[rows]):,} of {rows.size:,} are left out.", ""]
    for trait, scoring, whole, part in zip(traits, shared.scoring, model.scoring, parts, strict=True):
        said += _said(trait, scoring.store_rows.size, whole.store_rows.size, part, *(lines.get(trait) for lines in of_score), carriers)
    said += [f"{trait}: left out, because {reason}" for trait, reason in left_out.items()]
    (work / SUMMARY).write_text("\n".join(said) + "\n", encoding="utf-8")
    os.rename(work, output)
    print("\n".join([*said, "", f"{output} can be given away. `sv-pgs score {output} STORE PEOPLE SCORES` takes it like the result of a fit; {result} is as it was."]))
    return left_out
