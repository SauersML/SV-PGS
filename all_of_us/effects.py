"""Step ``effects``: each record's effect, what the types of variants and a panel's loci carry, and the structural records' share of the score's variance."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import functools
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from all_of_us.config import ARMS
from all_of_us.direct_sv import ROW_SOURCE, ROW_SOURCES
from all_of_us.fit import checked_trait_model, saved_model, structural_records
from all_of_us.held_out import held_out_rows
from all_of_us.output_tables import (
    EFFECTS_BY_CLASS,
    EFFECTS_BY_TYPE,
    GENETIC_VARIANCE,
    LOCUS_VARIANCE,
    SV_CARRIERS,
    Rows,
    hidden_nodes,
    hidden_records,
    values_shown,
    write_tables,
)
from all_of_us.people import Cohort, read_cohort
from all_of_us.small_counts import MINIMUM_REPORTED_PARTICIPANTS, is_small, suppressed_levels
from all_of_us.run import ARM_DONE, BATCHES, Run, write_json
from all_of_us.score import Scores, batch_unit, opened_store, read_scores, reported_traits, score_batches
from all_of_us.sv_carriers import carrier_rows, own_fold_carriers
from sv_pgs._typing import BoolArray, F64Array, I64Array, NDArray
from sv_pgs.artifact import FittedModel, model_subset
from sv_pgs.code_arrays import MAXIMUM_CODE
from sv_pgs.config import TraitType, VariantClass
from sv_pgs.dosage_store import CODES_PER_DOSAGE, DosageStore, StoreRowReader, VARIANT_CLASSES, VARIANT_CLASS_LEGEND, VariantTable, record_lengths
from sv_pgs.effects_by_type import ALL, ALL_SMALL, ALL_STRUCTURAL, REPEAT, REPORT, REPORT_PEOPLE, SMALL, effect_report, variant_types
from sv_pgs.fast_scoring import SIGNED_CODE_OFFSET
from sv_pgs.finished import Unit, facts
from sv_pgs.gene_records import changed_genes
from sv_pgs.known_genes import add_gene_columns
from sv_pgs.model_acceptance import require_scorable
from sv_pgs.variant_typing import COMMUNITY_SV_MINIMUM_LENGTH

LENGTH_DECADE = 10
"""The effects summary bins a structural record's length by decades from COMMUNITY_SV_MINIMUM_LENGTH (50-499 bp,
500-4,999 bp, ...): a display grouping, never an input to any fit."""
SHORT_RECORDS = "<50"
"""The length bin of every record shorter than a structural variant."""
UNKNOWN_LENGTH = "unknown"
"""The length bin of a record whose length the call set does not state."""
CARRIERS_FILE = "carriers.npz"
"""Beside a ``with_sv`` model's tables: who carries one of its chosen structural records (``own_fold_carriers``). It tells of single people and stays
in the workspace."""


@dataclass(frozen=True, slots=True)
class VariantEffects:
    """One fitted model's effects per fitted store record, in the record's own units (one ALT allele, or one copy), on the fitted
    likelihood's scale: ``unit`` x beta, for beta the effect of the standardized signed code. The moments are those of the law the
    model's draws come from."""

    store_rows: I64Array
    mean: F64Array
    standard_deviation: F64Array
    probability_positive: F64Array
    probability_negative: F64Array
    unit: F64Array
    through_genes: F64Array
    """What of the mean a record shares with all that change the same genes (``sv_pgs.gene_records``); the rest is its own."""

    @property
    def second_moment(self) -> F64Array:
        """E[effect^2 | data], per unit."""
        return self.mean * self.mean + self.standard_deviation * self.standard_deviation

    @property
    def standardized_second_moment(self) -> F64Array:
        """E[beta^2 | data], a record's own share of the genetic variance."""
        return self.second_moment / (self.unit * self.unit)


def variant_effects(scoring: Any, codes_per_unit: NDArray) -> VariantEffects:
    """The effects of ``scoring`` (a ``fast_scoring.ScoringModel``) at its store rows: what the trait's own data say, without what related traits add to its score (``sv_pgs.related_traits``)."""
    rows, law = np.asarray(scoring.store_rows, dtype=np.int64), scoring.posterior_draws
    unit = np.asarray(codes_per_unit, dtype=np.float64)[rows] / np.asarray(scoring.signed_scales, dtype=np.float64)
    positive, through = np.asarray(law.positive, dtype=np.float64), np.zeros(rows.size) if law.genes is None else law.through_genes * unit
    return VariantEffects(rows, np.asarray(law.mean, dtype=np.float64) * unit, np.sqrt(law.variance) * unit, positive, 1.0 - positive, unit, through)


def length_bins(lengths: F64Array) -> NDArray:
    """Each record's length bin: SHORT_RECORDS below COMMUNITY_SV_MINIMUM_LENGTH, else its decade from it, and UNKNOWN_LENGTH
    where NaN, which sorts after every edge."""
    edges = [COMMUNITY_SV_MINIMUM_LENGTH]
    while edges[-1] <= np.nanmax(lengths, initial=0):
        edges.append(edges[-1] * LENGTH_DECADE)
    labels = [SHORT_RECORDS, *(f"{low}-{high - 1}" for low, high in zip(edges, edges[1:])), UNKNOWN_LENGTH]
    return np.array(labels, dtype=object)[np.searchsorted(edges, lengths, side="right")]


RecordPath = tuple[bool, str, str, tuple[str, str]]
"""Where a record stands among those counted with it: whether it is structural, and so not in the other arm; whether its type is one of the
small ones, a repeat or neither; its type (``effects_by_type.variant_types``); and its class and length bin."""


def record_paths(structural: BoolArray, types: NDArray, classes: NDArray, bins: NDArray) -> tuple[list[RecordPath], I64Array]:
    """The paths of some records, and which of them is each record's."""
    alike = pd.DataFrame({"structural": structural, "type": types, "class": classes, "bin": bins}).groupby(["structural", "type", "class", "bin"])
    paths = [
        (bool(side), ALL_SMALL if kind in SMALL else REPEAT if kind == REPEAT else ALL_STRUCTURAL, kind, (name, level)) for side, kind, name, level in alike.size().index
    ]
    return paths, alike.ngroup().to_numpy(dtype=np.int64)


@dataclass(frozen=True, slots=True)
class _Sizes:
    """How many of one model's records each row counts, and whether the number stays hidden: by the types and their sums, and by class and
    length bin. A row with structural records and others is hidden where either number is, since the arm without structural records
    shows the other one alone."""

    types: dict[str, tuple[int, bool]]
    bins: dict[tuple[str, str], tuple[int, bool]]

    @classmethod
    def of(cls, paths: Sequence[RecordPath], place: I64Array) -> _Sizes:
        leaves = {path: int(count) for path, count in zip(paths, np.bincount(place, minlength=len(paths))) if count}
        hidden, sizes = hidden_nodes(leaves), cls({}, {})
        for path, count in leaves.items():
            _structural, part, kind, cell = path
            # Repeats are a part and a type at once, and counted once.
            depths = dict(zip((ALL, part, kind), range(1, len(path))))
            for found, name, depth in (*((sizes.types, name, depth) for name, depth in depths.items()), (sizes.bins, cell, len(path))):
                before, was = found.get(name, (0, False))
                found[name] = before + count, was or path[:depth] in hidden
        return sizes


def class_rows(trait: str, arm: str, paths: Sequence[RecordPath], place: I64Array, effects: VariantEffects) -> Rows:
    """One model's rows of EFFECTS_BY_CLASS, from its records' ``place`` among ``paths``."""
    rows: Rows = []
    for (name, level), (count, hidden) in sorted(_Sizes.of(paths, place).bins.items()):
        if hidden:
            rows.append(EFFECTS_BY_CLASS.row(trait, arm, name, level, hidden_records(count)))
            continue
        member = np.isin(place, [number for number, path in enumerate(paths) if path[-1] == (name, level)])
        mean, absolute = effects.mean[member], np.abs(effects.mean[member])
        signs = {"positive": int(np.sum(mean > 0.0)), "negative": int(np.sum(mean < 0.0))}
        few = suppressed_levels({"zero": (count - sum(signs.values()),), **{sign: (number,) for sign, number in signs.items()}})
        rows.append(EFFECTS_BY_CLASS.row(
            trait, arm, name, level, count, *("suppressed" if sign in few else number for sign, number in signs.items()),
            effects.probability_positive[member].sum(), effects.probability_negative[member].sum(), absolute.mean(), np.median(absolute),
            np.sqrt(effects.second_moment[member].mean()),
        ))
    return rows


def type_rows(trait: str, arm: str, paths: Sequence[RecordPath], place: I64Array, report: Sequence[tuple[object, ...]]) -> Rows:
    """One model's rows of EFFECTS_BY_TYPE, from its lines of the package's ``report``. A hidden type shows no value, because some give its number
    of records back. Where the number of all records is hidden, no type shows its share of them or of what they carry."""
    sizes = _Sizes.of(paths, place).types
    rows: Rows = []
    for line in report:
        said = dict(zip(REPORT, line, strict=True))
        kind, quantity = str(said["type"]), str(said["quantity"])
        count, hidden = sizes[kind]
        shown = not hidden and not (sizes[ALL][1] and quantity.startswith("share"))
        values = [float(said[name]) if shown else "" for name in EFFECTS_BY_TYPE.values.split()]
        rows.append(EFFECTS_BY_TYPE.row(trait, arm, kind, hidden_records(count) if hidden else count, quantity, *values, notes=(said["status"], said["note"])))
    return rows


def read_locus_panel(path: str | Path) -> list[dict[str, Any]]:
    """The panel's windows (``WorkspaceConfig.locus_panel``), each with its name, kind, store chromosome, first and last
    position (both included) and traits."""
    loci = json.loads(Path(path).read_text(encoding="utf-8"))["loci"]
    for locus in loci:
        if not {"name", "kind", "chromosome", "start", "end", "traits"} <= set(locus) or not int(locus["start"]) <= int(locus["end"]):
            raise ValueError(f"{path}: a locus needs its name, kind, chromosome, start <= end and traits: {locus.get('name')!r}.")
    return loci


def fewest_carriers(table: VariantTable, rows: I64Array, sample_count: int) -> F64Array:
    """The smallest share of the samples that can carry the minor allele of each of ``rows``, from its code sums: its minor allele
    frequency, every copy in a homozygote. A copy number has none: its carriers are the samples off its modal copy number, and the
    fewest are its mean squared distance from it over the largest its codes hold."""
    sums = np.asarray(table.sum_code)[rows].astype(np.int64)
    frequency = sums / (2.0 * CODES_PER_DOSAGE * sample_count)
    fewest = np.minimum(frequency, 1.0 - frequency)
    copies = np.asarray(table.variant_class)[rows] == VARIANT_CLASSES.index(VariantClass.COPY_NUMBER)
    # In codes: the modal copy number's code, and each record's squared distance from it summed over the samples.
    modal = -np.asarray(table.value_origin)[rows][copies].astype(np.int64) * np.asarray(table.codes_per_unit)[rows][copies].astype(np.int64)
    squares = np.asarray(table.sum_code2)[rows][copies].astype(np.int64) - 2 * modal * sums[copies] + sample_count * modal * modal
    furthest = np.maximum(modal, MAXIMUM_CODE - modal)
    fewest[copies] = squares / (sample_count * furthest * furthest)
    return fewest


def locus_variance(
    trait: str, arm: str, loci: Sequence[Mapping[str, Any]], chromosomes: I64Array, positions: I64Array, types: NDArray, second: F64Array,
    carriers: F64Array,
) -> Rows:
    """One model's ``locus_variance.tsv`` lines over its fitted records (their store ``chromosomes``, ``positions``,
    ``types``, posterior second moments on standardized genotypes ``second``, and expected minor-allele ``carriers``)
    at the panel windows that list ``trait``: a record is in a window when its first base is. Carriers are read as the
    training rows times the fewest its code sums allow (``fewest_carriers``), so a record kept here has at least
    MINIMUM_REPORTED_PARTICIPANTS of them in expectation."""
    total = float(second.sum())
    rare = carriers < MINIMUM_REPORTED_PARTICIPANTS
    lines: Rows = []
    for locus in loci:
        if trait not in locus["traits"]:
            continue
        chromosome, first, last = (int(locus[key]) for key in ("chromosome", "start", "end"))
        window = (chromosomes == chromosome) & (positions >= first) & (positions <= last)
        window_total = float(second[window & ~rare].sum())
        for name in [*sorted(set(types[window].tolist())), "all"]:
            member = window if name == "all" else window & (types == name)
            kept = member & ~rare
            variance = float(second[kept].sum()) if kept.any() else np.nan
            lines.append(LOCUS_VARIANCE.row(
                trait, arm, locus["name"], locus["kind"], chromosome, first, last, name, int(kept.sum()), int((member & rare).sum()), variance,
                variance / total if total > 0.0 else "", variance / window_total if window_total > 0.0 else "",
            ))
    return lines


def genetic_variance_decomposition(total: F64Array, structural: F64Array) -> dict[str, float]:
    """The variance of the genetic score g over its rows, split between its ``structural`` part s and the rest r = g - s: Var(g) =
    Var(s) + Var(r) + 2 Cov(s, r), the cross term being the LD between them. The structural share is Cov(s, g) / Var(g); the two
    parts' shares sum to one, and either leaves [0, 1] when the parts are negatively correlated. NaN without variance."""
    small = total - structural
    covariance = np.cov(np.vstack([structural, small]), bias=True)
    total_variance = float(np.var(total))
    return {
        "total_variance": total_variance,
        "structural_variance": float(covariance[0, 0]),
        "small_variance": float(covariance[1, 1]),
        "covariance_term": 2.0 * float(covariance[0, 1]),
        "structural_share": float(covariance[0, 0] + covariance[0, 1]) / total_variance if total_variance > 0.0 else float("nan"),
    }


def genetic_variance_lines(trait: str, folds: I64Array, decomposition: Mapping[str, float]) -> Rows:
    """One trait's rows of GENETIC_VARIANCE from its observed rows' ``folds``. Where a fold has 1 to 20 of them nothing is shown:
    accuracy.tsv leaves out a fold it can read no metric on, so the two counts' difference could be that fold's."""
    count = folds.shape[0]
    shown = values_shown(count, None) and not any(map(is_small, np.bincount(folds)))
    text = str(count) if shown else hidden_records(count)
    return [(trait, text, quantity, f"{value:.6g}" if shown else "") for quantity, value in decomposition.items()]


@dataclass(frozen=True, slots=True)
class _StoreRecords:
    """What the effects step reads of every record of the store: its variant table, and each record's class name, type, length, place among
    the ``paths`` (``record_paths``) and row source (ROW_SOURCES)."""

    table: VariantTable
    classes: NDArray
    types: NDArray
    lengths: F64Array
    paths: list[RecordPath]
    place: I64Array
    row_sources: NDArray
    genes: dict[int, str]
    sample_count: int

    @classmethod
    def read(cls, store: DosageStore) -> _StoreRecords:
        add_gene_columns(store)  # as the fit does
        table = store.variant_table
        lengths = record_lengths(table)
        classes = np.asarray(VARIANT_CLASS_LEGEND, dtype=object)[np.asarray(table.variant_class)]
        types = variant_types(classes, lengths)
        # A store without direct rows holds imputed records only.
        row_sources = np.asarray(ROW_SOURCES, dtype=object)[
            np.asarray(table.annotations[ROW_SOURCE], dtype=np.int64) if ROW_SOURCE in table.annotations else np.zeros(lengths.shape[0], dtype=np.int64)
        ]
        return cls(table, classes, types, lengths, *record_paths(structural_records(table), types, classes, length_bins(lengths)), row_sources, changed_genes(store), store.n_samples)


def arm_done(directory: Path, step_key: str, arm: str) -> Unit:
    """The unit, without files, in the effects step's ``directory`` that says that ``arm``'s models, scores and effects are all made."""
    return Unit(directory / BATCHES / arm / ARM_DONE, facts({"step": step_key, "arm": arm}))


def _record_effects(records: _StoreRecords, scoring: Any, effects: VariantEffects, binary: bool) -> pd.DataFrame:
    """The per-record table of one model: each fitted record's identity in the store, and its effect with the sign's
    probabilities, what of it is the record's own and what comes through the genes that it changes, and which. ``binary``: the trait is a disease, whose effects are log odds or, from a Gaussian fit, on its status."""
    table, rows = records.table, effects.store_rows
    logistic = scoring.trait_type == TraitType.BINARY
    codes_per_unit = np.asarray(table.codes_per_unit, dtype=np.float64)[rows]
    return pd.DataFrame({
        "chromosome": np.asarray(table.chromosome)[rows].astype(np.int64),
        "position": np.asarray(table.position)[rows],
        "id": table.variant_ids(rows),
        "variant_class": records.classes[rows],
        "length": records.lengths[rows],
        "row_source": records.row_sources[rows],
        "mean_value": (np.asarray(scoring.signed_means) + SIGNED_CODE_OFFSET) / codes_per_unit + np.asarray(table.value_origin)[rows],
        "effect": effects.mean,
        "effect_own": effects.mean - effects.through_genes,
        "effect_through_genes": effects.through_genes,
        "genes": [records.genes.get(row, "") for row in rows.tolist()],
        "posterior_sd": effects.standard_deviation,
        "likelihood": "bernoulli" if logistic else "gaussian",
        "effect_scale": "log_odds" if logistic else "observed_status" if binary else "trait_units",
        "probability_positive": effects.probability_positive,
        "probability_negative": effects.probability_negative,
    })


def _whole_model(run: Run, cohort: Cohort, arm: str, trait: int) -> FittedModel:
    """The saved all-rows model of one arm and trait, without its fold models."""
    fitted = checked_trait_model(run, cohort, arm, trait, saved_model(run, arm, cohort.trait_names[trait]).place)
    require_scorable(fitted)
    return model_subset(fitted, (cohort.model_names[cohort.all_rows_model(trait)],))


def _write_effects(
    folder: Path, records: _StoreRecords, cohort: Cohort, loci: Sequence[Mapping[str, Any]], arm: str, trait: int, model: FittedModel,
    report: Sequence[tuple[object, ...]],
) -> None:
    """One arm and trait's per-record table and its formatted rows of every summary, into ``folder``."""
    (scoring,), table, name = model.scoring, records.table, cohort.trait_names[trait]
    effects = variant_effects(scoring, table.codes_per_unit)
    rows = effects.store_rows
    _record_effects(records, scoring, effects, cohort.trait_types[trait] == TraitType.BINARY).to_csv(
        folder / f"{name}.{arm}.tsv.gz", sep="\t", index=False, float_format="%.6g",
        # gzip's fastest level: a genome's records are tens of millions of rows per table.
        compression={"method": "gzip", "compresslevel": 1},
    )
    tables = {
        EFFECTS_BY_CLASS.name: class_rows(name, arm, records.paths, records.place[rows], effects),
        EFFECTS_BY_TYPE.name: type_rows(name, arm, records.paths, records.place[rows], report),
    }
    if loci:
        trained = int(cohort.training[:, cohort.all_rows_model(trait)].sum())
        tables[LOCUS_VARIANCE.name] = locus_variance(
            name, arm, loci, np.asarray(table.chromosome)[rows].astype(np.int64), np.asarray(table.position)[rows].astype(np.int64),
            records.types[rows], effects.standardized_second_moment, trained * fewest_carriers(table, rows, records.sample_count),
        )
    write_json(folder / "summary.json", tables)


def _write_carriers(folder: Path, run: Run, cohort: Cohort, trait: int, store: DosageStore) -> None:
    """The people who carry one of the structural records with the largest effects in the trait's ``with_sv`` models, into ``folder``."""
    table, order = store.variant_table, np.argsort(cohort.store_columns)
    reader, place = StoreRowReader(store, cohort.store_columns[order]), np.argsort(order)
    fitted = checked_trait_model(run, cohort, "with_sv", trait, saved_model(run, "with_sv", cohort.trait_names[trait]).place)
    models = (
        (effects.store_rows, effects.mean, cohort.training[:, model], cohort.held_out[:, model])
        for model, scoring in zip(cohort.trait_models(trait), fitted.scoring, strict=True) if cohort.held_out[:, model].any()
        for effects in (variant_effects(scoring, table.codes_per_unit),)
    )
    carriers, numbers = own_fold_carriers(
        models, order.size, structural_records(table), np.asarray(table.codes_per_unit), lambda rows: reader.read(rows)[:, place]
    )
    np.savez(folder / CARRIERS_FILE, carriers=carriers, numbers=numbers)


def _rows_of_carriers(run: Run, cohort: Cohort, scores: Scores, trait: int, unit: Unit) -> Rows:
    """The trait's rows of SV_CARRIERS, from the arms' held-out predictions and what its ``with_sv`` ``unit`` keeps."""
    binary = cohort.trait_types[trait] == TraitType.BINARY
    predicted = scores.held_out_calibrated_logits if binary else scores.held_out_linear_predictor
    with np.load(unit.place / CARRIERS_FILE) as kept:
        return carrier_rows(
            cohort.trait_names[trait], np.where(held_out_rows(cohort, trait), cohort.targets[:, trait], np.nan),
            cohort.covariates[:, cohort.covariate_columns[trait]], cohort.families, cohort.folds, cohort.evaluated_folds(trait, run.config.fold_count),
            predicted[:, :, trait], binary, kept["carriers"], kept["numbers"].tolist(),
        )


def _make_arm(
    run: Run, cohort: Cohort, loci: Sequence[Mapping[str, Any]], read_records: Callable[[], _StoreRecords], arm: str, units: Mapping[int, Unit],
) -> None:
    """The ``units`` of one arm, by trait, that are not whole yet (``_write_effects``). The report by type reads the genotypes of the same REPORT_PEOPLE of
    the cohort, drawn at random, for every trait and both arms, once for as many models as a quarter of the memory holds (``score_batches``)."""
    missing = [trait for trait, unit in units.items() if unit.record() is None]
    if not missing:
        return
    records, store = read_records(), opened_store(run)
    people = np.random.default_rng(run.config.seed).choice(cohort.store_columns, min(REPORT_PEOPLE, cohort.store_columns.size), replace=False)
    sizes = [sum(path.stat().st_size for path in saved_model(run, arm, cohort.trait_names[trait]).place.iterdir()) for trait in missing]
    for batch in score_batches(sizes, run.budget.host_bytes):
        models = {missing[position]: _whole_model(run, cohort, arm, missing[position]) for position in batch}
        # No trait's share of cases in the population is known here, and the cohort's is not that.
        reports = effect_report(list(models.values()), store, np.sort(people), {}, run.budget.host_bytes // 2, run.budget.cpu_threads)
        for (trait, model), report in zip(models.items(), reports, strict=True):
            with units[trait].make() as folder:
                _write_effects(folder, records, cohort, loci, arm, trait, model, report)
                if arm == "with_sv":
                    _write_carriers(folder, run, cohort, trait, store)


def effects_step(run: Run, directory: Path) -> dict[str, Any] | None:
    """Both arms' all-rows model of each reported trait: a table of every record's effect, which stays in the workspace, summaries by class and
    length, by type and by locus, the structural records' share of the score's variance, and what those with the largest effects do for their carriers. A run of some arms makes their tables, and then says
    that all of the arm's parts are made (``arm_done``)."""
    step_key = run.keys["effects"]
    cohort = read_cohort(run)
    loci = [] if run.config.locus_panel is None else read_locus_panel(run.config.locus_panel)
    read_records = functools.cache(lambda: _StoreRecords.read(opened_store(run)))

    def made(arm: str, traits: Sequence[int]) -> dict[int, Unit]:
        units = {trait: batch_unit(directory, step_key, arm, trait=cohort.trait_names[trait]) for trait in traits}
        _make_arm(run, cohort, loci, read_records, arm, units)
        return units

    if run.arms != ARMS:
        for arm in run.arms:
            made(arm, reported_traits(run, cohort, arm))
            with arm_done(directory, step_key, arm).make():
                pass
        return None
    scores = read_scores(run)
    quarantined = run.summary("score")["quarantined"]
    reported = [trait for trait, name in enumerate(cohort.trait_names) if name not in quarantined]
    summaries: dict[str, Rows] = {
        table.name: []
        for table in (EFFECTS_BY_CLASS, EFFECTS_BY_TYPE, *(() if run.config.locus_panel is None else (LOCUS_VARIANCE,)), GENETIC_VARIANCE, SV_CARRIERS)
    }
    for trait in reported:
        observed = np.flatnonzero(np.isfinite(cohort.targets[:, trait]))
        decomposition = genetic_variance_decomposition(
            scores.genetic_mean[ARMS.index("with_sv"), observed, cohort.all_rows_model(trait)], scores.structural_genetic[observed, trait]
        )
        summaries[GENETIC_VARIANCE.name].extend(genetic_variance_lines(cohort.trait_names[trait], cohort.folds[observed], decomposition))
    for arm in ARMS:
        for trait, unit in made(arm, reported).items():
            for name, lines in json.loads((unit.place / "summary.json").read_text(encoding="utf-8")).items():
                summaries[name].extend(lines)
            if arm == "with_sv":
                summaries[SV_CARRIERS.name].extend(_rows_of_carriers(run, cohort, scores, trait, unit))
            output = directory / f"{cohort.trait_names[trait]}.{arm}.tsv.gz"
            output.unlink(missing_ok=True)
            os.link(unit.place / output.name, output)
    return {
        **write_tables(directory, summaries),
        "variant_tables": f"{len(ARMS) * len(reported)} per-record effect tables, kept in the workspace",
    }
