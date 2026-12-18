"""Store -> fitted models: Stage 0, the prior and the fit, once per group of models.

A measured trait's law of effects is learned from samples of them (``learned_fit``), a yes/no trait's prior by a search (``full_data_fit``).

Models of one trait type are one group (``model_groups``), each with its own people and its own covariates, if none holds out a row that another
trains on. A person counts for a model with weight 1 or 0, and the model's covariates are taken out of the genotypes at its own people. Stage 0's sums and the
prior's schema depend on rows, covariates and records, never on a target: they are made for each different set of rows and covariates, and are those the model
has alone. The genotypes are those of everybody whom the group doesn't hold out, also of people who count for none of its models, and of every record that varies
among them. So the sums of a model run over the same people and records whichever models are beside it, and it is the same to the bit alone. Each model has a
fit of its own, with its lattice, hyperparameters, noise and certificate. They run side by side (``side_by_side``) and share every pass over the genotypes, and one that fails costs no other.

A group's genotypes are read from the store once and stay in memory for its whole fit (``TrainingCodes``). A copy of them is written beside
it, from which a stopped fit goes on without the store. A group for
which the host has no room has no fit, and says how much it needs. A binary model is fitted on its quadratic sites
(``binary_likelihood``), and its reported noise variance is that problem's known unit noise, which its predictive never reads.

Every fit sweeps the genotypes and is made once: one that misses its criterion returns its own state and says why. Where the records are
cut into blocks comes from the data and ``store_block_source.BLOCK_RECORDS``. Free memory decides how many blocks are held or worked on at
once, and nothing that is fitted.
"""

from __future__ import annotations

import contextlib
import dataclasses
import gc
import threading
import time
import uuid
from collections import Counter
from collections.abc import Callable, Hashable
from dataclasses import dataclass
from functools import cache, partial
from pathlib import Path
from typing import Mapping, NamedTuple, Sequence

import numpy as np
from numpy.typing import NDArray
from threadpoolctl import threadpool_limits

from sv_pgs import THREADS_STARTED_TOO_EARLY, law_learning, posterior_chains
from sv_pgs._typing import BoolArray, F64Array, I64Array
from sv_pgs.finished import UNDER_WAY, Unit, clean, discard, empty, facts, named_digest, read_record
from sv_pgs.first_fit import Ended
from sv_pgs.fit_journal import OtherCourse, keeping, once
from sv_pgs.null_fit import covariate_least_squares, failed_model, null_binary_model, null_genetic_model
from sv_pgs.saved_fit import FittedPeople, ModelFit, prior_schema_digest
from sv_pgs.saved_values import read, write
from sv_pgs.side_by_side import DualTileSource, StreamedDualSource, side_by_side
from sv_pgs.binary_likelihood import LARGEST_LOG_ODDS, BernoulliSites, OneLabel
from sv_pgs.card_sampler import drawn_at_once
from sv_pgs.compute_budget import LIBRARIES_BYTES, ComputeBudget
from sv_pgs.config import TraitType
from sv_pgs.device_plan import ShardedDualSource
from sv_pgs.dosage_store import VARIANT_CLASSES, DosageStore, VariantTable, record_lengths
from sv_pgs.fast_scoring import ScoringModel
from sv_pgs.fit_memory import (
    OWN_PROCESS_BYTES, FitSize, Learning, curvature_bytes, design_bytes, kept_bytes, learned_bytes, learned_on_card_bytes, learned_within, modes_bytes, once_bytes, peak_bytes, placed,
    places_within, require, require_learned,
    search_bytes, set_bytes, table_size, unasked_bytes,
)
from sv_pgs.host_kernels import one_processor_free
from sv_pgs.learned_fit import GivenLaw, fit_from_samples
from sv_pgs.memory_broker import DEVICE_PIECE_BYTES, HOST, HOST_PIECE_BYTES, TooLittleMemory, current_broker, grantable, memory_scope
from sv_pgs.annotation_design import (
    FREQUENCY, LOG_SCALE_ANNOTATIONS, RARE_VARIANCE, LawColumns, annotation_design, checked_log_reliability, frequency_annotation, most_columns,
    most_law_columns, small_kinds, smooth_shift_record, standardized_terms, structural_records,
)
from sv_pgs.covariates import CovariateBasis, covariate_basis, shared_covariates
from sv_pgs.effect_law import FREQUENCY_SLOPE, STRUCTURAL_SPREAD, OwnColumns, SavedLaw
from sv_pgs.full_data_fit import (
    MODE_ORDERS, EmpiricalBayesFit, card_bytes, fit_bytes, fit_empirical_bayes, learned_shift, order_bytes, solve_bytes, stage0_lattice,
)
from sv_pgs.piece_sweeps import PIECE
from sv_pgs.progress import GB, about, log, spelled, timing, tell
from sv_pgs.scale_mixture import (
    AnnotationGroup, MixtureHyperparameters, OwnPlaces, PriorRecords, ScaleMixturePrior, extended_lattice, halved_lattice, over_more_records, prior_over, prior_records,
)
from sv_pgs.tilted_laws import Cavity, lattice_check
from sv_pgs.shared_arrays import in_shared, shared
from sv_pgs.store_block_source import (
    GenotypeSufficientStatistics, StoreGenotypeBlockSource, TrainingSet, compute_product_statistics, load_statistics, save_statistics,
)
from sv_pgs.shared_codes import Held, TrainingCodes, free_bytes, held_bytes, on_memory, reading_bytes
from sv_pgs.trait_data import DualGaussian
from sv_pgs.trait_fit import FitCertificate, scoring_models
from sv_pgs.variant_typing import REPLACED_BASE
from sv_pgs.wide_sweeps import codes_bytes

@dataclass(frozen=True)
class FittedModels:
    scoring: list[ScoringModel]
    noise_variance: F64Array
    hyperparameters: tuple[MixtureHyperparameters | SavedLaw, ...]
    certificate: FitCertificate
    # Each model's prior schema (``prior_schema_digest``), which its fitted hyperparameters alone do not identify.
    prior_digests: tuple[str, ...]
    # What each yes/no trait's fit says about the people of its group, and the groups: their models and their rows of the cohort, in that order (``related_traits``).
    people: tuple[FittedPeople | None, ...]
    groups: tuple[tuple[I64Array, I64Array], ...]


def _seed(seed: int, *keys: int) -> int:
    return int(np.random.SeedSequence([seed, *keys]).generate_state(1, dtype=np.uint64)[0])


_STAGE0_KEY = 1 + len(("fit", "scoring"))
"""The seed key of Stage 0's random columns: after the fit's (1) and the scoring's (2)."""


RELIABILITY_COLUMNS = ("quality", "r2_truth")
"""Sidecar columns that are a measurement's reliability (``store_log_reliability``), never annotations."""

IDENTIFIER_COLUMNS = ("tr_locus", REPLACED_BASE)
"""Sidecar columns that name a record's locus (the workspace pipeline's TR locus id) or its bases: a label, never a quantity, so
never a smooth's argument."""


def store_log_reliability(store: DosageStore, log_variance_offset: F64Array | None = None) -> F64Array:
    """Each record's log r^2: the caller's ``log_variance_offset`` (the measurement model's), or else the log of the
    store's ``quality`` column, its reported imputation r^2 (``annotation_design.checked_log_reliability``). A store
    without the column is fitted as measured perfectly, r^2 = 1, which the log says.
    """
    if log_variance_offset is not None:
        return checked_log_reliability(log_variance_offset, "the caller's log_variance_offset")
    quality = store.variant_table.annotations.get("quality")
    if quality is None:
        log(f"stage2 wiring: no quality column, so all {store.n_variants:,} records are taken as measured exactly (r^2 = 1)")
        return np.zeros(store.n_variants)
    with np.errstate(divide="ignore", invalid="ignore"):
        offsets = np.log(np.asarray(quality, dtype=np.float64))
    return checked_log_reliability(offsets, "the store's quality column")


def stage0_candidates(store: DosageStore, training_columns: I64Array, log_reliability: F64Array) -> I64Array:
    """The store rows Stage 0 reads: every record with signal, less those Stage 0 would find inactive.

    When the training samples are all of the store's, the sidecar's code sums are their sums, so a monomorphic record is
    known before the pass and dropped here rather than after its Grams are formed. Otherwise every record is a candidate.
    No record is left out for being rare.
    """
    rows = np.flatnonzero(np.isfinite(log_reliability)).astype(np.int64)
    count = training_columns.shape[0]
    if count != store.n_samples:
        return rows
    table = store.variant_table
    sums = np.asarray(table.sum_code, dtype=np.float64)[rows]
    return rows[count * np.asarray(table.sum_code2, dtype=np.float64)[rows] - sums * sums > 0.0]


def _merged_certificate(certificates: Sequence[FitCertificate]) -> FitCertificate:
    """One certificate over the request's models from each one's, in model order: per-model terms stacked, whole-fit counts summed,
    refusals joined with their model's index."""
    values = {}
    for field in dataclasses.fields(FitCertificate):
        parts = [getattr(certificate, field.name) for certificate in certificates]
        if field.name == "refusals":
            values[field.name] = tuple(f"model {model}: {reason}" for model, part in enumerate(parts) for reason in part)
        elif isinstance(parts[0], tuple):
            values[field.name] = tuple(entry for part in parts for entry in part)
        elif np.ndim(parts[0]) == 0:
            values[field.name] = sum(map(int, parts))
        else:
            values[field.name] = np.concatenate([np.asarray(part) for part in parts])
    return FitCertificate(**values)


def _for_covariates(coefficients: F64Array, scoring: ScoringModel) -> ScoringModel:
    """``scoring``, whose coefficients are for a basis of the covariates with these ``coefficients`` in them, with those for the covariates."""
    alpha, draws, spread = (coefficients @ values for values in (scoring.alpha, scoring.covariate_draws, scoring.covariate_spread))
    return dataclasses.replace(scoring, alpha=alpha, covariate_draws=draws, covariate_spread=spread)


_NO_FIT = (ArithmeticError, np.linalg.LinAlgError, MemoryError)
"""What a model's fit raises where it has no solution or no room: it costs that model alone."""


def _with_refusal(certificate: FitCertificate, reason: str) -> FitCertificate:
    """One model's ``certificate`` with ``reason`` appended to its refusals, its outer criterion unmet and one more
    unresolved trial."""
    return dataclasses.replace(
        certificate, refusals=(*certificate.refusals, reason),
        prior_settled=np.zeros_like(certificate.prior_settled, dtype=bool),
        outer_criterion_met=np.zeros_like(certificate.outer_criterion_met, dtype=bool),
        unresolved=np.asarray(certificate.unresolved) + 1,
    )


def _target_view(statistics: GenotypeSufficientStatistics, target: int) -> GenotypeSufficientStatistics:
    """Stage 0's statistics of a group (``_fit_group``) as those of its ``target`` alone: the target's own parts selected, every other part, which
    no target enters, shared."""
    return dataclasses.replace(statistics, score=statistics.score[:, [target]], target_square=statistics.target_square[[target]])


class Memory(NamedTuple):
    """One that models fitted side by side share: the ``share`` that is theirs, a ``piece`` of their sums there, what a ``model`` holds of it and each
    further ``order`` of its mode search, and what a curvature takes of it in its ``turn`` on a card."""

    share: int
    piece: int
    model: int
    order: int
    turn: int = 0


def host_memory(share: int, members: int, samples: int, covariates: int, orders: int) -> Memory:
    """The host without a card. A piece of the sums is counted beside the ``share`` (``unasked_bytes``), so a fit has room for one however small that is."""
    model = max(fit_bytes(members, samples, covariates, components) for components in (0, 2 + orders))
    return Memory(max(share, HOST_PIECE_BYTES), HOST_PIECE_BYTES, model, order_bytes(members, samples, covariates))


def host_beside_card(size: FitSize, orders: int, free: int) -> Memory:
    """The host's ``free`` bytes for fits on a card, less what nobody asks the ledger for. Where there are several sets of people and covariates, each fit can be of
    another one and holds that set's records."""
    several = size.sets > 1
    left = free - unasked_bytes(size) - design_bytes(size) - (0 if several else set_bytes(size))
    further = order_bytes(size.records, size.people, size.covariates, on_card=True)
    model = max(search_bytes(size, on_card=True), modes_bytes(size, orders, on_card=True)) + (set_bytes(size) if several else 0)
    return Memory(left, HOST_PIECE_BYTES, model, further, curvature_bytes(size, on_card=True))


def _on_card(size: FitSize, pieces: int | None = None) -> tuple[int, int, int]:
    """The card's bytes that all models share beside the genotypes, that a curvature's solve takes, and that a model holds. The records are in so many
    ``pieces``, which is known once the genotypes were read, and until then in as few as they can be."""
    pieces = -(-size.records // PIECE) if pieces is None else pieces
    return (
        codes_bytes(size.people, size.records, pieces), solve_bytes(size.people, size.columns + size.strong, size.products, on_card=True),
        card_bytes(size.records, size.people, size.covariates) + LIBRARIES_BYTES,
    )


def card_memory(size: FitSize, free: int, pieces: int | None = None) -> Memory:
    """A card with ``free`` bytes, less what the models share there (``_on_card``). The genotypes give way: what has no room is sent again for every read.
    TooLittleMemory where one model has none."""
    shared, turn, model = _on_card(size, pieces)
    _require_card(size, shared + turn + model, free)
    return Memory(free - shared, DEVICE_PIECE_BYTES, model, model, turn)


def _require_card(size: FitSize, needed: int, free: int, cards: int = 1) -> None:
    if needed > free:
        raise TooLittleMemory(
            f"{size.people:,} people and {size.records:,} records need {needed / GB:.1f} GB of {'the' if cards == 1 else 'each'} graphics card's memory, and {free / GB:.1f} GB "
            "are free. With CUDA_VISIBLE_DEVICES= the work runs on the processors"
        )


def fit_places(memories: Sequence[Memory], fits: int, orders: int) -> tuple[int, int, int, int]:
    """(the models fitted side by side, the bytes each works in, the orders of its mode search at a time, the curvatures that share their products on
    a card) of ``fits`` models, as many as every one of ``memories`` has room for. The curvatures have a quarter of each, or what one takes. Of the rest a model
    has its equal part for what it holds, its further orders and its work: the first two take no more than half of it, and the work gets the rest, never less
    than a piece of its sums where the share has one."""
    # A quarter of each memory is for the curvatures and decides how many of them share a product: it changes the time and the last digits alone.
    turns = max(1, min(fits, min((memory.share // (4 * memory.turn) for memory in memories if memory.turn), default=1)))
    needs = [
        memory._replace(share=max(memory.share - turns * memory.turn, memory.piece) if memory.turn else memory.share, model=max(memory.piece, memory.model), order=max(memory.piece, memory.order))
        for memory in memories
    ]
    seats = max(1, min(fits, *(need.share // (2 * need.model) for need in needs)))
    beside = max(1, min(orders, *(1 + (need.share // seats // 2 - need.model) // need.order for need in needs)))
    return seats, min(max(min(need.share, need.piece), need.share // seats - need.model - (beside - 1) * need.order) for need in needs), beside, min(turns, seats)


def stage2_source(
    codes: TrainingCodes, statistics: GenotypeSufficientStatistics, budget: ComputeBudget, workspace_bytes: int,
) -> StreamedDualSource | ShardedDualSource:
    """The blocks of Stage 0's ``statistics`` on the fit's ``codes``: sharded by LD block over every CUDA device of the budget where it
    has several (``device_plan.ShardedDualSource``: each block's products on its own device, a read's images summed on the first), else
    on the one device or the host."""
    if budget.device_kind == "cuda" and len(budget.device_ids) > 1:
        return ShardedDualSource.from_statistics(codes, statistics, budget, workspace_bytes)
    return StreamedDualSource(StoreGenotypeBlockSource.from_statistics(codes, statistics, budget, workspace_bytes))


def _fill_resident(source: StreamedDualSource | ShardedDualSource) -> None:
    """The read that brings the genotypes to the devices, made before the fit's first pass and on every device at
    once where Stage 2 is sharded (``ShardedDualSource.fill``; ``StoreGenotypeBlockSource.fill``). Nothing is read on
    the host, which holds none."""
    started = time.perf_counter()
    if source.fill() if isinstance(source, ShardedDualSource) else source.source.fill():
        log(f"stage2 wiring: the resident genotype codes are held on every device, filled in {time.perf_counter() - started:.0f} s")


UNIT_VERSIONS = {"stage0": 11, "genotypes": 1, "covariates": 1}
"""The version of what makes each of a group's units. Raise it in the commit that makes the unit come out otherwise for the same inputs,
and in no other: the facts hold no source code, so a restarted fit would go on from what the old code made. A finished
model's facts hold the package's source instead (``fit_model.fit_identity``)."""


def _units(restart: Path, group: I64Array) -> Path:
    """The folder of what a ``group`` of models is taken up from again."""
    return restart / f"model{int(group[0])}"


def _room(restart: Path) -> int:
    """The bytes that the disk of ``restart`` has for the genotypes of a group, with those that a fit wrote there before it was stopped."""
    written = (sum(file.stat().st_size for file in place.glob("*.npy")) for place in restart.glob("model*/genotypes"))
    return free_bytes(restart) + max(written, default=0)


def filed_draws(draw_count: int, *folders: Path) -> int:
    """``FitSize.filed`` of a run whose files lie in these ``folders``."""
    return draw_count if any(on_memory(folder) for folder in folders) else 0


def _genotypes(units: Path, store_key: str, candidates: I64Array, columns: I64Array) -> Unit:
    """The unit of a group's genotypes (``TrainingCodes``) among its ``units``."""
    return Unit(units / "genotypes", facts({"store": store_key, "candidates": candidates, "columns": columns, "version": UNIT_VERSIONS["genotypes"]}))


def _basis(bases: Path, covariates: F64Array) -> CovariateBasis:
    """``covariate_basis`` from its unit among a group's ``bases``, made where there is none of these ``covariates``. On another type of processor its columns come out with other signs, and as
    others altogether where two directions vary alike. Stage 0's products and what a fit has saved are for those it began with."""
    unit = Unit.named(bases, facts({"covariates": covariates, "version": UNIT_VERSIONS["covariates"]}))
    if unit.record() is None:
        with unit.make() as folder:
            np.savez(folder / "basis.npz", **covariate_basis(covariates)._asdict())
    with np.load(unit.place / "basis.npz", allow_pickle=False) as basis:
        return CovariateBasis(**basis)


@cache
def _arithmetic() -> str:
    """How this processor calculates: the digest of a few results whose last digits go by its type, and not by how many threads there are."""
    drawn = np.random.default_rng(0).standard_normal((PIECE, PIECE))
    with threadpool_limits(1):
        values, vectors = np.linalg.eigh(drawn @ drawn.T)
    return named_digest({"values": values, "vectors": vectors, "exp": np.exp(drawn), "log": np.log(np.abs(drawn))})


def _refuse_another_processor(journals: Path, models: I64Array) -> None:
    """Ends a fit that the search for a yes/no trait's penalty weights would go on in after another type of processor began it. The search calculates its annotations' columns anew, and there they can
    have other signs than the coefficients that are saved for them; nothing later would notice."""
    here = _arithmetic()
    for model in models.tolist():
        for place in (journals / str(model)).glob("course*"):
            record = read_record(place)
            if record is not None and record["facts"].get("arithmetic", here) != here:
                raise RuntimeError(
                    f"The fit of model {model} was begun on another type of processor and can't go on on this one. Keep the same type of machine (MACHINE_TYPE) until a fit of yes/no traits "
                    f"has finished. Start it again on the earlier type, or remove {journals / str(model)} there and in the run's mirror, and the model begins again."
                )


def _sets(training: BoolArray, covariate_columns: BoolArray) -> list[tuple[bytes, bytes]]:
    """Each model's people and covariates, by which models have a Stage 0 in common."""
    return [(people.tobytes(), columns.tobytes()) for people, columns in zip(np.asarray(training, dtype=bool).T, np.asarray(covariate_columns, dtype=bool))]


def _fit_size(store: DosageStore, candidates: I64Array, people: int, covariates: int, sets: Counter, genotypes: Held, in_memory: bool, budget: ComputeBudget) -> FitSize:
    """What decides the memory of fits on ``candidates``, whose packed codes for so many ``people`` are the ``genotypes``; ``sets`` says how many models each has (``_sets``)."""
    table = store.variant_table
    return FitSize(
        people=people, covariates=covariates, genotypes=genotypes.codes, places=genotypes.places, on_memory=in_memory, table=table_size(table),
        annotations=most_columns(table.annotations, table.annotation_legends, RELIABILITY_COLUMNS + IDENTIFIER_COLUMNS),
        chromosomes=tuple(np.unique(np.asarray(table.chromosome)[candidates], return_counts=True)[1].tolist()), threads=budget.cpu_threads, sets=len(sets),
        traits=max(sets.values()), tables=not budget.device_ids,
    )


def request_size(
    store: DosageStore, store_columns: I64Array, covariate_columns: BoolArray, training: BoolArray, held: BoolArray, groups: Sequence[I64Array], log_reliability: F64Array,
    budget: ComputeBudget, restart: Path, store_key: str | None = None, *, keep: bool = False,
) -> FitSize | None:
    """``_fit_size`` of the one of ``groups`` (``model_groups``) with the most people, all but those ``held`` out (``held_out``), with the most covariates that any model has and the
    sets of the group that has the most. Nothing is read but a sample of the genotypes, and not that where ``restart`` knows their size, which ``keep`` writes there. None where no
    record can be fitted, and TooLittleMemory where not even the sample has room."""
    widest = max(groups, key=lambda group: np.count_nonzero(~held[:, group].any(axis=1)))
    sets = max((Counter(_sets(training[:, group], np.asarray(covariate_columns)[group])) for group in groups), key=len)
    columns = np.sort(np.asarray(store_columns, dtype=np.int64)[~held[:, widest].any(axis=1)])
    candidates = stage0_candidates(store, columns, log_reliability)
    if not candidates.shape[0]:
        return None
    # Some records at a time are read as bytes, also those that say how small all become.
    reading = reading_bytes(store, candidates.shape[0])
    if reading > budget.host_bytes:
        raise TooLittleMemory(f"reading {store.n_samples:,} people's genotypes takes {reading / GB:.1f} GB of memory at a time, and {budget.host_bytes / GB:.1f} GB are free")
    unit = None if store_key is None else _genotypes(_units(restart, widest), store_key, candidates, columns)
    genotypes = held_bytes(store, candidates, columns, unit, keep=keep)
    return _fit_size(store, candidates, columns.shape[0], int(np.sum(covariate_columns, axis=1).max()), sets, genotypes, True, budget)


class Needed(NamedTuple):
    """What decides the memory of ``models`` fits of one type: their ``size`` (``request_size``), the ``budget`` that they are fitted on, and the ``orders`` whose
    solutions a search keeps (``kept_orders``), or what ``learning`` their laws from samples takes; and ``why`` it is the cards or the processors that do that (``measured_on``)."""

    size: FitSize
    models: int
    orders: int
    budget: ComputeBudget
    learning: Learning | None
    why: str = ""


def request_needs(
    store: DosageStore, store_columns: I64Array, covariate_columns: BoolArray, training: BoolArray, held: BoolArray, groups: Sequence[I64Array], asked: BoolArray,
    trait_types: Sequence[TraitType], log_reliability: F64Array, orders: int, budget: ComputeBudget, restart: Path, store_key: str | None = None, *, keep: bool = False,
    filed: int = 0,
) -> dict[TraitType, Needed]:
    """What the ``asked`` models of each type take, the measured ones first; nothing for a type of which no record can be fitted. Where their genotypes lie is settled here for the packing too, anew each time
    that a fit begins or goes on: in memory, or in a file in ``restart`` (``placed``). The fits are taken up again from there, where only one that has begun may ``keep`` something."""
    def learning_of(people: Sequence[BoolArray]) -> Learning:
        """With the traits of the group that has the most, and the sets of people of the one that has the most beside everybody. ``people``: of each group whom each trait has [trait][person]."""
        return _learning(store, max(map(len, people)), max(len({own.tobytes() for own in traits if not own.all()}) for traits in people))

    found = {}
    for kind in (TraitType.QUANTITATIVE, TraitType.BINARY):
        of_kind = [group for group in groups if trait_types[int(group[0])] == kind]
        left = [group for group in of_kind if np.any(asked[group])]
        size = request_size(store, store_columns, covariate_columns, training, held, left, log_reliability, budget, restart, store_key, keep=keep) if left else None
        if size is not None:
            size, learning, on, why = size._replace(filed=filed, models=len(trait_types)), None, budget, ""
            if kind == TraitType.QUANTITATIVE:
                whole = [training[np.ix_(~held[:, group].any(axis=1), group)].T for group in of_kind]
                most, records = max(traits.shape[1] for traits in whole), int(np.count_nonzero(np.isfinite(log_reliability)))
                largest = size._replace(people=most, chromosomes=(records,), genotypes=most * records // 4, sets=max(map(len, whole)))
                on, why = measured_on(budget, largest, learning_of(whole), min(map(len, whole)), min(traits.shape[1] for traits in whole))
                size = size._replace(tables=not on.device_ids)
                learning = learning_of([training[np.ix_(~held[:, group].any(axis=1), group[asked[group]])].T for group in left])

            def needed(size: FitSize, on: ComputeBudget = on, learning: Learning | None = learning) -> int:
                return least_bytes(size, orders, on, learning) + (0 if learning is None else kept_bytes(size, learning.of(1), on.device_kind == "cuda"))

            if not on_memory(restart):  # else a file would take the same memory
                size = placed(size, needed, budget.host_bytes, _room(restart))
            found[kind] = Needed(size, int(sum(np.count_nonzero(asked[group]) for group in left)), orders, on, learning, why)
    return found


class Amount(NamedTuple):
    """How much there is to fit, and how many ``processors`` would do it."""

    traits: int
    people: int
    records: int
    processors: int


# Measured once so far: 252 s on an NVIDIA A40, and 188 and 378 s on 16 processors of an EPYC 7763. That a card gains where there is more of each is calculated and not measured: another trait costs
# a read there hardly anything. benchmarks.many_traits measures it at other sizes.
CARD_PAYS = Amount(traits=15, people=30_000, records=100_000, processors=16)
"""A graphics card was at least as fast at fitting measured traits with so many of each, against so many processors."""


def measured_on(budget: ComputeBudget, size: FitSize, learning: Learning, traits: int, people: int) -> tuple[ComputeBudget, str]:
    """The part of the ``budget`` that all measured traits of a request are fitted on, and why, by their sizes alone: the cards from ``CARD_PAYS`` on, where every card is large enough for its share of
    the genotypes beside as many traits at once, and the processors else. A trait's chains are others on a card, so a request goes the same way whenever it is begun on this kind of machine: its sizes are
    those of all its measured traits, whatever is done already or left to another fit, and a card's is its whole memory and not what is free. ``size`` and ``learning`` are those of the largest groups,
    ``traits`` and ``people`` the fewest that a group has. TooLittleMemory where it is the cards and one of them is too full."""
    if not budget.device_sizes:
        return budget, ""
    pays, cards = CARD_PAYS, len(budget.device_sizes)
    needed = size.genotypes // cards + learned_on_card_bytes(size, learning.of(pays.traits), cards)
    compared = f"{pays.traits} measured trait{'' if pays.traits == 1 else 's'} of {pays.people:,} people and {pays.records:,} variants"
    if traits < pays.traits or people < pays.people or size.records < pays.records or budget.cpu_threads > pays.processors:
        why = f"None of it runs on a graphics card: one was measured to be as fast only from {compared} on, and against no more than {pays.processors} processors"
    elif needed > min(budget.device_sizes):
        why = f"None of it runs on a graphics card: the genotypes and {pays.traits} traits at once take {needed / GB:.1f} GB of its memory, and it has {min(budget.device_sizes) / GB:.1f} GB"
    elif budget.full:
        raise TooLittleMemory(
            f"a fit of this size belongs on the graphics cards: {budget.full}. Once there is room, the same command goes on. With CUDA_VISIBLE_DEVICES= the work runs on the processors, "
            "where measured traits come out with other random numbers"
        )
    else:
        return budget, f"From {compared} on a graphics card was at least as fast as {pays.processors} processors"
    return _processors_of(budget), why


def _processors_of(budget: ComputeBudget) -> ComputeBudget:
    return dataclasses.replace(budget, device_kind="cpu", device_ids=(), device_names=(), device_bytes=(), device_sizes=())


def least_bytes(size: FitSize, orders: int, budget: ComputeBudget, learning: Learning | None) -> int:
    """The host's bytes for one fit at a time."""
    on_card = budget.device_kind == "cuda"
    return peak_bytes(size, orders, on_card=on_card) if learning is None else learned_bytes(size, learning.of(1), on_card)


def require_memory(size: FitSize, orders: int, budget: ComputeBudget, learning: Learning | None = None) -> None:
    """TooLittleMemory where the machine or one of its cards doesn't hold one fit at a time (``Needed``). What a search takes on each of several cards isn't counted."""
    cards = len(budget.device_ids)
    if learning is not None:
        require_learned(size, learning, budget.host_bytes, on_card=cards > 0)
        if cards:
            _require_card(size, learned_on_card_bytes(size, learning.of(1), cards), budget.working_bytes, cards)
        return
    require(size, orders, budget.host_bytes, on_card=budget.device_kind == "cuda")
    if cards == 1:
        card_memory(size, budget.working_bytes)


def require_room(size: FitSize, restart: Path) -> None:
    """TooLittleMemory where memory doesn't hold the genotypes beside a trait and the disk of ``restart``, where a fit writes them before anything else, hasn't room for them either."""
    room = _room(restart)
    if size.genotypes > room and not size.on_memory:
        raise TooLittleMemory(f"memory has no room for the genotypes beside a trait. They take {size.genotypes / GB:.1f} GB on the disk of {restart}, and {room / GB:.1f} GB are free there")


def forecast(size: FitSize, models: int, orders: int, budget: ComputeBudget, learning: Learning | None = None, why: str = "") -> list[str]:
    """What the person who runs ``models`` fits of ``size`` can know before they begin: how large they are, which part runs where and ``why``, and the memory they take
    and find, by the counts that ``require_memory`` asks."""
    cards, processors = len(budget.device_ids), f"{budget.cpu_threads} processor{'' if budget.cpu_threads == 1 else 's'}"
    needed, free = f"{least_bytes(size, orders, budget, learning) / GB:.1f} GB", f"{budget.host_bytes / GB:.1f} GB"
    if size.filed:
        on_a_disk = least_bytes(size._replace(filed=0), orders, budget, learning)
        needed = f"{needed}; {on_a_disk / GB:.1f} GB with the result's folder on a disk, for here that lies in memory"
    where, more = f"all of it runs on {processors}", "What is free beyond that goes to more traits side by side, which is faster."
    if cards:
        there, here = "the products with the genotypes and the effects' updates", "learning how large effects tend to be"
        on_each = sum(_on_card(size)) if learning is None else learned_on_card_bytes(size, learning.of(1), cards)
        if cards == 1:
            place = "on the graphics card"
            needed, free = f"{needed}, and {on_each / GB:.1f} GB of the graphics card's memory", f"{free}, and {budget.working_bytes / GB:.1f} GB on the card"
        else:
            place, free = f"on {cards} graphics cards, a part of the people on each", f"{free}, and at least {budget.working_bytes / GB:.1f} GB on each card"
            if learning is None:
                place, there, here = f"on {cards} graphics cards, a part of the genotypes on each", "the products with them", f"the effects' updates and {here}"
                more = "On several cards nothing runs side by side."
            else:
                needed = f"{needed}, and {on_each / GB:.1f} GB of each graphics card's memory"
        where = f"{place}: {there}. On {processors}: the rest, such as {here}"
    if learning is not None:
        at_once = learned_within(size, budget.host_bytes, learning, cards, budget.working_bytes).traits
        more = f"That is room for all {models} at once." if at_once == models > 1 else f"That is room for up to {at_once} at once. {more}" if models > 1 else ""
    return [
        f"{size.people:,} people, {size.records:,} records, {models} {'yes/no' if learning is None else 'measured'} trait{'' if models == 1 else 's'}; genotypes {size.genotypes / GB:.1f} GB in {'memory' if size.on_memory else "a file, for memory has no room for them beside a trait; that takes about a tenth longer"}",
        f"{where}. {why}" if why else where,
        f"one trait after the other, however many: {needed}",
        f"free here: {free}. {more}".rstrip(),
    ]


def kept_orders(orders: int) -> int:
    """The orders whose solutions a model weighs together, and so has their moves over the people at once: it has them at its fitted prior and again over the variances of each of the two
    priors it is averaged over."""
    # A trait holds its solutions at the fitted prior and again over the variances of each of the two priors it is averaged over.
    return 3 * (2 + orders) - 2


def _learning(store: DosageStore, traits: int = 1, own: int = 0) -> Learning:
    """What a group's ``traits`` hold, all in the same reads, while their laws are learned; so many different sets of people of their ``own`` have they."""
    columns = most_law_columns(_annotations(store.variant_table), store.variant_table.annotation_legends)
    return Learning(len(law_learning.STARTS), law_learning.CHAINS, columns, posterior_chains.CHAINS, traits, own)


def _annotations(table: VariantTable) -> dict[str, NDArray]:
    return {name: np.asarray(values) for name, values in table.annotations.items() if name not in RELIABILITY_COLUMNS + IDENTIFIER_COLUMNS}


def _share(budget: ComputeBudget, size: FitSize) -> int:
    """The bytes for the block source's workspace, and for the fit's dense per-block jobs, which are live together: half each of what is left beside
    what all fits share (``once_bytes``). That is in the host's memory; a card's own copies give way to what a fit needs there."""
    return (budget.working_bytes - (once_bytes(size) if budget.device_kind == "cpu" else 0)) // 2


def _stage0(
    store: DosageStore, codes: TrainingCodes, sets: Mapping[Path, TrainingSet], store_key: str, budget: ComputeBudget, workspace_bytes: int,
) -> list[Unit]:
    """The Stage 0 unit of each of the group's ``sets`` of people (``_fit_group``) at its place, those made together (``compute_product_statistics``) for which there is none of these
    inputs. A unit's facts are the store's content, the candidate records, the group's rows and who of them counts, their covariates and targets in their order, the
    random columns' ``seed`` and Stage 0's version. The products' last digits go by the machine that made them, which is no fact: a fit that goes on elsewhere
    keeps those it began with."""
    units, missing = [], {}
    for place, own in sets.items():
        unit = Unit(place, facts({
            "store": store_key, "candidates": codes.candidates, "training": codes.columns, "counted": own.counted, "covariates": own.covariates[own.counted],
            "targets": own.targets[own.counted], "seed": str(own.seed), "version": UNIT_VERSIONS["stage0"],
        }))
        units.append(unit)
        if unit.record() is not None:
            log(f"stage2 wiring: Stage 0 reused from its restart unit {place.name}")
            continue
        log(f"stage2 wiring: making Stage 0 of {int(np.count_nonzero(own.counted)):,} people in {place.name}: {unit.changed()}")
        missing[place] = unit
    if missing:
        made = compute_product_statistics(store, codes, [sets[place] for place in missing], budget, workspace_bytes)
        for unit, statistics in zip(missing.values(), made, strict=True):
            with unit.make() as folder:
                save_statistics(folder, statistics)
    return units


@dataclass(frozen=True)
class _OwnRecords:
    """The records that say something about the models of one Stage 0, its ``statistics``, and what their prior is built on: the store ``rows``, their
    ``places`` among the group's records, twice the log ratio of the group's scales to theirs, per record the offset and the class, the annotations, which are held once,
    among the group's (``grouped``), and by their own records' digest (``annotated``), the ``values`` of those on a log scale, log Var(genotype), 1 for a structural variant,
    and the scale and reliability these come from."""

    statistics: GenotypeSufficientStatistics
    rows: I64Array
    places: I64Array
    log_ratio: F64Array
    offsets: F64Array
    class_index: I64Array
    grouped: PriorRecords
    annotated: str
    class_labels: list[str]
    values: dict[str, NDArray]
    annotation_groups: tuple[AnnotationGroup, ...]
    annotation_names: tuple[str, ...]
    log_genotype_variance: F64Array
    structural: F64Array
    codes_per_unit: NDArray
    log_reliability: F64Array

    @classmethod
    def of(
        cls, store: DosageStore, statistics: GenotypeSufficientStatistics, group: GenotypeSufficientStatistics, kinds: I64Array, log_reliability: F64Array,
        annotated_prior: bool,
    ) -> _OwnRecords:
        """Those of ``statistics`` among the ``group``'s, whose classes there are ``kinds``. The prior is over every active row: tie members keep their own class and offset
        (tie_members). The simpler prior (``annotated_prior`` False, the 2 x 2 comparison's) keeps the frequency function and drops the store's annotations."""
        table, rows = store.variant_table, np.asarray(statistics.active_rows, dtype=np.int64)
        codes_per_unit, reliability = table.codes_per_unit[rows], log_reliability[rows]
        offsets, log_genotype_variance = standardized_terms(np.asarray(statistics.scales), codes_per_unit, reliability)
        classes, class_index = np.unique(table.variant_class[rows], return_inverse=True)
        # The store's annotations per member and the frequency function; ``fit_empirical_bayes`` nests them on the prior without
        # annotations, so each enters where the evidence rises.
        values = {name: np.asarray(column)[rows] for name, column in table.annotations.items()} if annotated_prior else {}
        values.update(frequency_annotation(log_genotype_variance))
        annotations = annotation_design(
            values, table.annotation_legends, class_index=class_index.astype(np.int64), exclude=RELIABILITY_COLUMNS + IDENTIFIER_COLUMNS,
        )
        log(f"stage2 wiring: {annotations.design.shape[1]} annotation columns in {len(annotations.groups)} groups: {', '.join(annotations.names) or 'none'}")
        groups, names, design = annotations.groups, annotations.names, annotations.design
        del annotations
        records = prior_records(class_index, design)
        del design
        places = np.searchsorted(np.asarray(group.active_rows, dtype=np.int64), rows)
        class_labels = [VARIANT_CLASSES[int(code)].value for code in classes]
        return cls(
            statistics=statistics, rows=rows, places=places, log_ratio=2.0 * np.log(np.asarray(group.scales, dtype=np.float64)[places] / np.asarray(statistics.scales, dtype=np.float64)),
            offsets=offsets, class_index=records.class_index, grouped=over_more_records(records, places, kinds), annotated=named_digest({"annotations": records.design}),
            class_labels=class_labels, annotation_groups=groups, annotation_names=names, log_genotype_variance=log_genotype_variance,
            structural=structural_records(class_labels, class_index, record_lengths(table)[rows]).astype(np.float64), codes_per_unit=codes_per_unit,
            values={name: column for name, column in values.items() if name in LOG_SCALE_ANNOTATIONS}, log_reliability=reliability,
        )

    def scaled(self, offsets: F64Array) -> F64Array:
        """The ``offsets`` over the group's records and in their scale. A record's effect there is its effect in the model's own scale times the ratio of the two,
        and so is its prior deviation."""
        grouped = shared((self.grouped.class_index.shape[0],))
        grouped[self.places] = offsets + self.log_ratio
        return grouped

    def in_group(self, records: PriorRecords, offsets: F64Array) -> tuple[PriorRecords, F64Array]:
        """Other ``records`` of the same rows, and their ``offsets``, over the group's records and in their scale."""
        return over_more_records(records, self.places, self.grouped.kinds), self.scaled(offsets)


@dataclass(frozen=True)
class _LawRecords:
    """The records that say something about the measured traits of one Stage 0, its ``statistics``: their ``places`` among the group's, and what a law is learned over, over all of the group's:
    the ``columns`` and each one's own log ``scale``, 0 for a record that isn't among theirs. The ``digest`` names all of it.

    ``LawColumns.at`` has the scale per standard deviation, a law's is per standard deviation that the covariates leave (``trait_data.Trait.left``). So their share goes into it: an effect per allele
    then has the variance that its record's frequency and annotations say, however much of the record the covariates explain."""

    statistics: GenotypeSufficientStatistics
    places: I64Array
    columns: OwnColumns
    scale: F64Array
    digest: str

    @classmethod
    def of(cls, statistics: GenotypeSufficientStatistics, members: I64Array, codes_per_unit: NDArray, law: LawColumns) -> _LawRecords:
        """``members``: the store rows of the group's records."""
        rows = np.asarray(statistics.active_rows, dtype=np.int64)
        places = np.searchsorted(members, rows)
        columns, scale = law.at(places, _dosage_variance(statistics, codes_per_unit), statistics.sample_count)
        scale[places] += np.log(statistics.diagonal)[statistics.ties.group]
        return cls(statistics, places, columns, scale, named_digest({"rows": rows, "law": law.digest, "frequency": columns.frequency, "scale": scale}))


def _dosage_variance(statistics: GenotypeSufficientStatistics, codes_per_unit: NDArray) -> F64Array:
    """Var(D) of each of its records, in units of an allele or a copy."""
    return np.square(np.asarray(statistics.scales, dtype=np.float64) / codes_per_unit[np.asarray(statistics.active_rows, dtype=np.int64)])


def _law_columns(store: DosageStore, group: GenotypeSufficientStatistics, log_reliability: F64Array, annotated_prior: bool) -> LawColumns:
    """What the laws of the group's traits are learned over; without an ``annotated_prior`` the frequency and the kinds of variants alone."""
    table, rows = store.variant_table, np.asarray(group.active_rows, dtype=np.int64)
    annotations = {name: values[rows] for name, values in _annotations(table).items()}
    lengths = record_lengths(table)[rows]
    classes, class_index = np.unique(table.variant_class[rows], return_inverse=True)
    labels = [VARIANT_CLASSES[int(code)].value for code in classes]
    law = LawColumns.of(
        _dosage_variance(group, table.codes_per_unit), group.sample_count, log_reliability[rows], structural_records(labels, class_index, lengths), lengths, small_kinds(labels, class_index, lengths),
        annotations if annotated_prior else {}, table.annotation_legends,
    )
    log(f"stage2 wiring: the law of a trait's effects has {len(law.names)} columns: {', '.join(law.names)}")
    return law


def _fit_group(
    store: DosageStore,
    training_columns: I64Array,
    covariates: F64Array,
    covariate_columns: BoolArray,
    targets: F64Array,
    log_reliability: F64Array,
    budget: ComputeBudget,
    work_dir: Path,
    seed: int,
    draw_count: int,
    models: I64Array,
    training: BoolArray,
    trait_type: TraitType = TraitType.QUANTITATIVE,
    annotated_prior: bool = True,
    units: Path | None = None,
    store_key: str | None = None,
    kept: Sequence[Unit] = (),
    now: BoolArray | None = None,
    in_memory: bool = True,
    names: Sequence[str] | None = None,
    mode_orders: int | None = None,
    laws: Sequence[GivenLaw | None] | None = None,
    begun: Sequence[Ended | None] | None = None,
    known: F64Array | None = None,
) -> list[ModelFit | None]:
    """One group (``model_groups``) of the request's ``models``, on the sorted store columns ``training_columns``, everybody it doesn't hold out, which its
    covariates, targets and ``training`` [n, models] follow: who counts for which model. ``covariate_columns`` [models, k]: the covariates of each,
    the intercept first. A model with no genetic column to fit is the null genetic model.

    Each model has the fit it has alone. They share the codes and, as many as the memory holds (``fit_bytes``), the passes
    over them. A model whose fit has no certified start or no room has none, and its refusal says why; the others keep theirs. Each is
    saved in its unit of ``kept`` (one per model, or none) as soon as it is done, and one that is there already is not fitted again.

    A binary model without both cases and controls has no fit. Stage 0 runs on the sites at the training prevalence p (every
    weight the same).

    The records of the group are those that vary among its people, with their means, scales and copies there, and every product with the genotypes is in
    these. One that says nothing about a model, since it doesn't vary among the model's own people or only as its covariates do, has no part in the model's
    fit and none in its scores. A model's start, lattice and prior come from the Stage 0 of its own people and covariates (``_OwnRecords``).

    - ``in_memory``: whether the genotypes lie there or in a file among the ``units`` (``request_needs``).
    - ``now``: the models to fit, by default all; one left out that needs a genetic fit and has none in ``kept`` comes back as None.
    - ``mode_orders``: how many orders a yes/no model's mode search tries after the ridge start (``full_data_fit._mode_mixture``).
    - ``units``: the folder, by default one in ``work_dir``, of Stage 0 and the packed genotypes
      (``sv_pgs.finished``), read again where their facts are the same. A ``store_key`` of None makes them this call's alone. A fit
      that was stopped goes on from its journal there (``fit_journal``), so it is the fit it would have been.

    Everything up to the finished models takes each model's covariates in the basis that its own people give (``shared_covariates``): their products are then
    right to the last digits, whatever the covariates' units and however little one varies."""
    units, again = units if units is not None else work_dir / "units", store_key is not None
    store_key = store_key if again else uuid.uuid4().hex
    binary = trait_type == TraitType.BINARY
    if binary:
        _refuse_another_processor(units / UNDER_WAY, models)
    labels = targets
    adjusted, coefficients = zip(*shared_covariates(covariates, covariate_columns, training, partial(_basis, units / "covariates")), strict=True)
    widths = np.count_nonzero(covariate_columns, axis=1).tolist()
    sites: list[BernoulliSites | None] = [None] * models.shape[0]
    results: list[ModelFit | None] = [None] * models.shape[0]
    if binary:
        targets = np.zeros(labels.shape)
        for model in range(models.shape[0]):
            try:
                sites[model] = BernoulliSites.start(labels[:, model], training[:, model])
            except OneLabel as error:
                results[model] = failed_model(trait_type, widths[model], draw_count, error)
            else:
                targets[:, model] = sites[model].response
    # Before the store is read: what the covariates alone leave, which decides whether there is anything to fit.
    covariate_fits = [covariate_least_squares(own.own[counted], targets[counted, model]) for model, (own, counted) in enumerate(zip(adjusted, training.T))]
    for model, covariate_fit in enumerate(covariate_fits):
        if results[model] is None and covariate_fit.degrees <= 0:
            people = int(np.count_nonzero(training[:, model]))
            results[model] = failed_model(
                trait_type, widths[model], draw_count,
                f"{people} training rows against covariates of rank {people - covariate_fit.degrees} leave no residual degrees of freedom, so the noise "
                "variance is not identified",
            )

    def null_model(model: int, reason: str) -> ModelFit:
        if binary:
            null = null_binary_model(adjusted[model].own[training[:, model]], labels[training[:, model], model], draw_count, reason)
        else:
            log(f"stage2 wiring: null genetic model ({reason}); the covariates alone, noise {covariate_fits[model].noise:.6g}")
            null = null_genetic_model(covariate_fits[model], draw_count, reason)
        return dataclasses.replace(null, scoring=_for_covariates(coefficients[model], null.scoring))

    for model, covariate_fit in enumerate(covariate_fits):
        if results[model] is None and covariate_fit.explained:
            values = targets[training[:, model], model]
            alike = f"all {values.size:,} people it learns from have the same value, {values[0]:g}"
            results[model] = null_model(model, alike if np.ptp(values) == 0.0 else "the covariates explain every training target to working precision")
    # The models with a residual to fit, the columns of Stage 0's targets and of the likelihood.
    genetic = [model for model, result in enumerate(results) if result is None]

    def without_genetic_column(reason: str) -> list[ModelFit]:
        return [null_model(model, reason) if result is None else result for model, result in enumerate(results)]

    if not genetic:
        return [result for result in results if result is not None]
    candidates = stage0_candidates(store, training_columns, log_reliability)
    if candidates.shape[0] == 0:
        return without_genetic_column("no store record carries signal on these training rows")
    count = len(genetic)
    store_targets = targets[:, genetic]
    model_sites = [sites[model] for model in genetic]
    codes = TrainingCodes(store, candidates, training_columns, _genotypes(units, store_key, candidates, training_columns) if again or not in_memory else None, in_memory)
    # A Stage 0 for each different set of people and covariates, with the targets of all its models.
    kinds: dict[tuple[bytes, bytes], list[int]] = {}
    for column, own_set in enumerate(_sets(training[:, genetic], covariate_columns[genetic])):
        kinds.setdefault(own_set, []).append(column)
    kind_of = {column: (kind, columns.index(column)) for kind, columns in enumerate(kinds.values()) for column in columns}
    size = _fit_size(store, candidates, training_columns.shape[0], max(widths), Counter({own_set: len(columns) for own_set, columns in kinds.items()}), codes.held, in_memory, budget)
    size = size._replace(filed=filed_draws(draw_count, work_dir, units), models=len(models))
    broker = current_broker()
    if broker is not None and budget.device_kind == "cpu":
        broker.reserve(HOST, unasked_bytes(size), "the process, the store's table and the records' columns").release_with(codes)
    if broker is not None:
        broker.count_process()
    share = _share(budget, size)
    lacking = [column for column in range(count) if not kept or kept[genetic[column]].record() is None]
    # Those of a set one after another, so that no more sets are held than fits run side by side.
    missing = sorted((column for column in lacking if now is None or now[genetic[column]]), key=lambda column: kind_of[column])
    # Which records the group has, with their means, scales and copies: a matter of its people alone.
    everybody = TrainingSet(np.ones(training.shape[0], dtype=bool), np.ones((training.shape[0], 1)), np.zeros((training.shape[0], 0)), _seed(seed, _STAGE0_KEY))
    own_sets = {kind: columns for kind, columns in enumerate(kinds.values()) if not set(columns).isdisjoint(missing)}
    group_stage0, *made = _stage0(store, codes, {units / "stage0": everybody} | {
        units / f"stage0-{int(models[genetic[columns[0]]])}": TrainingSet(
            training[:, genetic[columns[0]]], adjusted[genetic[columns[0]]].own, store_targets[:, columns], _seed(seed, _STAGE0_KEY),
        ) for columns in own_sets.values()
    }, store_key, budget, share)
    own_stage0 = dict(zip(own_sets, made, strict=True))
    statistics = load_statistics(group_stage0.place)
    if np.asarray(statistics.active_rows).shape[0] == 0:
        return without_genetic_column("no candidate record varies on these training rows other than as the covariates do")
    member_rows = np.asarray(statistics.active_rows, dtype=np.int64)
    group_kinds = in_shared(np.unique(store.variant_table.variant_class[member_rows], return_inverse=True)[1].astype(np.int64))
    law_columns = None if binary else _law_columns(store, statistics, log_reliability, annotated_prior)
    # One set's records are read when its first model is fitted and go with its last.
    records: dict[int, _OwnRecords | _LawRecords] = {}
    reading, awaited = threading.Lock(), dict.fromkeys(own_stage0, 0)
    for column in missing:
        awaited[kind_of[column][0]] += 1

    def own_records(kind: int) -> _OwnRecords | _LawRecords:
        with reading:
            if kind not in records:
                own = load_statistics(own_stage0[kind].place)
                records[kind] = (
                    _OwnRecords.of(store, own, statistics, group_kinds, log_reliability, annotated_prior) if law_columns is None
                    else _LawRecords.of(own, member_rows, store.variant_table.codes_per_unit, law_columns)
                )
            return records[kind]

    # Only the group's rows are in the iterative genotype products and the sample-space buffers, and one that doesn't count for a
    # model has likelihood weight zero in it. Scoring still reads the original full store.
    mask = training[:, genetic].astype(np.float64)
    source = stage2_source(codes, statistics, budget, share)
    seats, room, orders_beside, turns, cards = 1, share, 1, 1, len(budget.device_ids)
    if binary or cards <= 1:  # several cards share the people of a learned law, and the source shares its blocks: they would only be sent for nothing
        # The devices' resident codes filled now: the fit's first pass is then a device pass.
        _fill_resident(source)
    orders = MODE_ORDERS if mode_orders is None else mode_orders
    kept_solutions = kept_orders(orders)
    free = budget.host_bytes if broker is None else broker.countable()
    learning = None
    if not binary:
        of_people = {people for (people, _covariates), columns in kinds.items() if not set(columns).isdisjoint(missing)}
        learning = _learning(store, len(missing), len(of_people - {np.ones(training.shape[0], dtype=bool).tobytes()}))
        learning = learned_within(size, free, learning, cards, budget.working_bytes)
        seats = learning.traits
        least = learned_bytes(size, learning, cards > 0)
        if cards:
            more = f"on each card up to {learned_on_card_bytes(size, learning, cards) / GB:.1f} GB of {budget.working_bytes / GB:.1f}, beside the genotypes"
        else:
            more = f"with {(least + kept_bytes(size, learning)) / GB:.1f} GB no tables are made twice"
        log(f"stage2 wiring: these fits take up to {least / GB:.1f} GB of the {budget.host_bytes / GB:.1f} GB that are free, {seats} at a time; {more}")
    elif budget.device_kind == "cpu":
        memories = [host_memory(share, member_rows.shape[0], statistics.sample_count, 0, kept_solutions)]
        seats, room, orders_beside, _turns = fit_places(memories, len(missing), orders)
        seats, orders_beside = places_within(size, free, kept_solutions, seats, orders_beside)
        log(f"stage2 wiring: these fits take up to {peak_bytes(size, kept_solutions, seats, orders_beside) / GB:.1f} GB of the {budget.host_bytes / GB:.1f} GB that are free")
    elif not isinstance(source, ShardedDualSource):  # on several cards one at a time: what a model holds there isn't counted
        of_block = np.bincount(np.searchsorted(statistics.block_boundaries, statistics.ties.group, side="right") - 1)
        card = card_memory(size, grantable(source.array_module, budget.working_bytes), int(np.sum(-(-of_block // PIECE))))
        memories = [host_beside_card(size, kept_solutions, current_broker().reclaimable(HOST)), card]
        seats, room, orders_beside, turns = fit_places(memories, len(missing), orders)

    def have_room(models: int) -> bool:
        """Whether so many models still have room side by side: by what each may come to hold, beside what the process holds now that no lease names."""
        if broker is None:
            return True
        if learning is None:
            return peak_bytes(size, kept_solutions, models, orders_beside, on_card=cards > 0) <= broker.countable()
        return learned_bytes(size, learning.of(models), cards > 0) + kept_bytes(size, learning.of(models), cards > 0) <= broker.countable()

    def fitted(column: int, source: DualTileSource) -> ModelFit:
        """Model ``column`` (its position in ``genetic``) fitted on ``source``; raises one of ``_NO_FIT`` where it has no certified start or
        no room."""
        kind, target = kind_of[column]
        own_sites, label = model_sites[column], f"model {int(models[genetic[column]])}"
        if np.asarray(load_statistics(own_stage0[kind].place).active_rows).shape[0] == 0:
            return null_model(genetic[column], "no candidate record varies on its training rows other than as its covariates do")
        with source.apart():
            own = own_records(kind)
        view = _target_view(own.statistics, target)
        gaussian = DualGaussian(
            source=source,
            training=mask[:, [column]],
            targets=store_targets[:, [column]],
            covariates=adjusted[genetic[column]],
            # A binary model's metric at its start sites: equal weights on the training rows, at unit noise.
            sample_weights=own_sites.weights[:, None] if binary else None,
        )
        if isinstance(own, _LawRecords):
            learned = fit_from_samples(
                gaussian, statistics, view, own.places, law_columns, own.columns, own.scale, draw_count=draw_count, working_bytes=room, seed=_seed(seed, 1), folder=work_dir,
                given=None if laws is None else laws[genetic[column]], begun=None if begun is None else begun[genetic[column]],
                known=0.0 if known is None else float(known[genetic[column]]),
            )
            scoring, = scoring_models(learned, statistics, [trait_type], seed=_seed(seed, 2), records=own.places, folder=work_dir)
            return ModelFit(
                scoring=_for_covariates(coefficients[genetic[column]], scoring), noise=float(learned.noise_variance[0]), hyperparameters=learned.hyperparameters[0], certificate=learned.certificate,
                prior_digest=own.digest,
            )

        def finish(fit: EmpiricalBayesFit, prior: ScaleMixturePrior, unresolved: str | None = None) -> ModelFit:
            """The model from ``fit`` on ``prior``'s lattice, its modes searched there, with what its lattice check left ``unresolved``."""
            searched = fit.search([0])
            started = time.perf_counter()
            scoring, = scoring_models(searched, statistics, [trait_type], seed=_seed(seed, 2), records=own.places, folder=work_dir)
            digest = prior_schema_digest(
                nodes=prior.log_variance_grid, floor=np.array([prior.kernel_floor]), top=np.array([prior.kernel_top]),
                class_index=own.class_index, offsets=measure, rows=own.rows, annotations=own.annotated,
                annotation_names=own.annotation_names, codes_per_unit=own.codes_per_unit, log_reliability=own.log_reliability,
            )
            certificate = searched.certificate
            if unresolved is not None:
                certificate = _with_refusal(certificate, unresolved)
                log(f"stage2 wiring: {label}: {unresolved}")
            hyperparameters, = searched.hyperparameters
            people, binary_fit = None, searched.binary_components[0]
            if binary_fit is not None:
                counted, (predictor, variance) = mask[:, column] > 0.0, np.zeros((2, mask.shape[0]))
                predictor[counted], variance[counted] = binary_fit.predictor_mean, binary_fit.predictor_variance
                people = FittedPeople(binary_fit.genetic, predictor, variance, binary_fit.weights)
            # The learned length curve, the prior's answer to how a structural variant's effect variance grows with its length.
            for name in LOG_SCALE_ANNOTATIONS:
                record = smooth_shift_record(
                    prior.scale_design, prior.annotation_groups, np.asarray(hyperparameters.coefficients)[prior.coefficient_size - prior.scale_size :],
                    name, own.class_index, own.values[name], own.class_labels, own.places,
                ) if name in own.values else ""
                if record:
                    log(f"stage2 wiring: {label}: {name}'s shift of the log prior variance by decade, per class (mean zero within a class): {record}")
            timing("closing", time.perf_counter() - started, models=1, products=gaussian.count.passes)
            return ModelFit(
                scoring=_for_covariates(coefficients[genetic[column]], scoring), noise=float(np.asarray(searched.noise_variance)[0]), hyperparameters=hyperparameters, certificate=certificate,
                prior_digest=digest, people=people,
            )

        def solve(prior: ScaleMixturePrior, **start) -> EmpiricalBayesFit:
            return fit_empirical_bayes(
                gaussian=gaussian, statistics=statistics, prior=prior, draw_count=draw_count, working_bytes=room, seed=_seed(seed, 1),
                sites=[own_sites], mode_orders=mode_orders, orders_beside=orders_beside, own=(view, OwnPlaces(own.places, measure)), folder=work_dir, **start,
            )

        # The start is an equal-weight problem (``BernoulliSites.start``), and no effect on the log odds is past ``LARGEST_LOG_ODDS``.
        start_noise, highest = 1.0 / float(own_sites.weights.max()), 2.0 * float(np.log(LARGEST_LOG_ODDS))
        # The two numbers a fit starts from. A prior without a frequency function (one record, or a study's arm) has no slope over it either.
        measure, numbers = own.offsets, [("being a structural variant", own.structural, (0.0, STRUCTURAL_SPREAD))]
        if any(group.name == FREQUENCY for group in own.annotation_groups):
            numbers.insert(0, (f"log(Var(genotype) + {RARE_VARIANCE})", np.logaddexp(own.log_genotype_variance, np.log(RARE_VARIANCE)), FREQUENCY_SLOPE))
        for name, values, (centre, spread) in numbers:
            if np.ptp(values) == 0.0:
                continue
            measure = measure + centre * values
            shift = once("learned shift", lambda: learned_shift(
                gaussian=gaussian, statistics=view, offsets=measure, column=values, spread=spread, start_noise=start_noise, highest=highest,
                draw_count=draw_count, working_bytes=room, seed=_seed(seed, 1), sites=own_sites,
                group=(statistics, own.in_group),
            ))
            measure = measure + shift * values
            log(f"stage2 wiring: {label}: an effect's log prior variance starts with {centre + shift:.3f} times {name}")
        measure = measure - measure.max()
        with source.apart():
            nodes, floor, top = stage0_lattice(own.statistics, target, start_noise, measure, 0.5 / draw_count, highest)
            prior = prior_over(own.grouped, log_variance_offset=own.scaled(measure), annotation_groups=own.annotation_groups, nodes=nodes, floor=floor, top=top)
        fit = solve(prior)
        # The quadrature at the fitted state (``tilted_laws.lattice_check``): the start lattice is derived from the start's
        # single-variant likelihoods only. Where the fitted normalizers or moments move on the refined or the extended lattice, the
        # model is fitted again on the lattice moved for it and checked there. Its modes are searched on the last one.
        while True:
            # Completed solver closures can form cycles holding large NumPy buffers. Their byte size does not
            # trigger Python's allocation-count GC threshold; release unreachable states before a larger lattice.
            gc.collect()
            with source.apart():
                check = lattice_check(
                    prior, fit.hyperparameters[0], Cavity(precision=fit.cavity_precision[:, 0], shift=fit.cavity_shift[:, 0]), room, draw_count, highest,
                )
            log(f"stage2 wiring: lattice check of {label} on {prior.grid_size} nodes: {check.record()}")
            if not check.refine and not check.extend:
                return finish(fit, prior)
            moved, start = prior, fit.hyperparameters[0]
            if check.extend:
                moved, start = extended_lattice(moved, start)
            if check.refine:
                moved, start = halved_lattice(moved, start)
            try:
                # Continued from the fit on the checked lattice, its hyperparameters carried to the moved one, where a
                # penalty weight is another weight: nothing has tried it yet.
                courses = [dataclasses.replace(course, tried=set(), refused=set()) for course in fit.courses]
                refit = solve(moved, **(fit.continuation() | {"starts": [start], "courses": courses}))
            except (ArithmeticError, np.linalg.LinAlgError) as error:
                # No fit on the moved lattice: the model keeps the fit it has, and its certificate says the quadrature check
                # that fit failed was never resolved, so the artifact never reads as a passed check. A refit without room
                # fails the model instead: the memory that is free never chooses between two results.
                return finish(fit, prior, f"lattice check unresolved ({check.record()}): the fit on {prior.grid_size} nodes stands; the refit on {moved.grid_size} nodes failed: {error}")
            # An uncertified refit keeps the fit it continued, whether or not that fit certified. Rechecking
            # both uncertified walks doubled the lattice repeatedly [real: 138 -> 275 -> 549 nodes].
            if not refit.certified[0]:
                return finish(
                    fit, prior, f"lattice check unresolved ({check.record()}): the refit on {moved.grid_size} nodes did not meet its outer criterion; the fit on {prior.grid_size} nodes stands"
                    + ("" if fit.certified[0] else ", uncertified as well, and the lattice is not moved again"),
                )
            prior, fit = moved, refit

    for column in set(range(count)) - set(lacking):
        results[genetic[column]] = read(kept[genetic[column]].place)

    def reads_with(column: int) -> tuple[bytes, int]:
        """The same for all whose laws one sampler on the cards can learn (``card_fits``)."""
        return covariate_columns[genetic[column]].tobytes(), drawn_at_once(member_rows.shape[0], int(np.count_nonzero(training[:, genetic[column]])))

    took: list[float] = []

    def fit_one(column: int, seat: DualTileSource) -> None:
        model, started = genetic[column], time.perf_counter()
        journal = units / UNDER_WAY / str(int(models[model]))

        def journaled() -> ModelFit:
            # What a fit that ran out of memory held can be in cycles.
            gc.collect()
            # What a fit has saved is for these columns of its covariates and no others.
            # On the cards a measured trait has other chains than on the processors, so one that was stopped begins again when it changes from one to the other.
            made_for = facts({"basis": adjusted[model].own}) | ({"arithmetic": _arithmetic()} if binary else {"on": budget.device_kind} if cards else {})
            named = contextlib.nullcontext() if names is None else about(names[model])
            with named, keeping(journal, {**kept[model].facts, **made_for}) if kept else contextlib.nullcontext():
                return fitted(column, seat)

        try:
            try:
                results[model] = journaled()
            except OtherCourse as error:
                log(f"stage2 wiring: model {int(models[model])} begins again: {error}")
                empty(journal)
                results[model] = journaled()
        except TooLittleMemory:
            raise
        except _NO_FIT as error:
            if isinstance(error, MemoryError) and not seat.alone:
                raise  # it goes on from its journal, with fewer beside it (``side_by_side``)
            reason = f"its fit {'ran out of memory' if isinstance(error, MemoryError) else 'had no certified start'}: {error}"
            log(f"stage2 wiring: model {int(models[model])}: {reason}")
            results[model] = failed_model(trait_type, widths[model], draw_count, reason)
        kind = kind_of[column][0]
        with reading:
            awaited[kind] -= 1
            if not awaited[kind]:
                records.pop(kind, None)
        if kept:
            results[model] = _keep(kept[model], results[model])
            empty(journal)
        took.append(time.perf_counter() - started)
        if left := len(missing) - len(took):
            tell(f"fit: {len(took)} of {len(missing)} traits done; at this pace the rest takes about {spelled(sum(took) / len(took) * left / seats)} more")

    log(f"stage2 wiring: {len(missing)} models to fit, {seats} side by side, {orders_beside} orders of a mode search and {turns} curvatures at a time")
    for batch in [missing] if learning is None or not cards else _batches(missing, seats, reads_with):
        side_by_side(source, batch, seats, fit_one, turns, have_room, OWN_PROCESS_BYTES)
    log(f"stage2 wiring: {statistics.ties.group_count:,} reduced columns in {len(statistics.blocks())} blocks, {training_columns.shape[0]:,} training samples, "
        f"{count} models on {len(kinds)} sets of people and covariates")
    return results


def _batches(columns: Sequence[int], seats: int, reads_with: Callable[[int], Hashable]) -> list[list[int]]:
    """``columns`` in batches of at most ``seats`` that share their reads on the cards. A batch begins once the one before has ended: what a sampler lays out there is large, and who came later would
    need it a second time."""
    alike: dict[Hashable, list[int]] = {}
    for column in columns:
        alike.setdefault(reads_with(column), []).append(column)
    return [own[first : first + seats] for own in alike.values() for first in range(0, len(own), seats)]


def _keep(unit: Unit, fit: ModelFit) -> ModelFit:
    """``fit``, kept in ``unit``: from then on its arrays are those of the file."""
    with unit.make() as folder:
        write(folder, fit)
    return read(unit.place)


def held_out(targets: F64Array, training: BoolArray) -> BoolArray:
    """Who is held out from each model: whoever has a target that the model doesn't train on."""
    return np.isfinite(targets) & ~training


def model_groups(targets: F64Array, training: BoolArray, trait_types: Sequence[TraitType]) -> list[I64Array]:
    """The request's models as the groups that read the genotypes together (``_fit_group``), each in model order and the groups in the
    order of their first models: the models of one trait type, whatever their people and covariates.
    A model's likelihood has a weight for every row, zero for one that doesn't count for it. A row without a target
    (NaN) only doesn't count: the model's group may train on it. One with a target that the model doesn't train on is held out:
    nothing of it is read for the model, so no model of its group trains on it.
    The people of a group are the rows that none of its models holds out. So a model has the same bits alone and beside others where the request holds out the
    same rows from all models of a fold, also from those for which such a row has no target."""
    kinds: dict[TraitType, list[tuple[list[int], BoolArray, BoolArray]]] = {}
    for model, trait_type in enumerate(trait_types):
        trained = np.array(training[:, model], dtype=bool)
        held = held_out(targets[:, model], trained)
        kind = kinds.setdefault(trait_type, [])
        for models, group_trained, group_held_out in kind:
            if not (np.any(trained & group_held_out) or np.any(held & group_trained)):
                models.append(model)
                group_trained |= trained
                group_held_out |= held
                break
        else:
            kind.append(([model], trained, held))
    return sorted((np.array(models, dtype=np.int64) for kind in kinds.values() for models, _trained, _held_out in kind), key=lambda group: int(group[0]))


# OpenBLAS's threads stay awake after a call and take the processors from Numba's kernels, so BLAS has one thread for
# the whole fit.
@threadpool_limits.wrap(limits=1, user_api="blas")
@one_processor_free()
def fit_models(
    *,
    store: DosageStore,
    store_columns: I64Array,
    covariates: F64Array,
    covariate_columns: BoolArray,
    targets: F64Array,
    training: BoolArray,
    trait_types: Sequence[TraitType],
    log_variance_offset: F64Array | None,
    budget: ComputeBudget,
    work_dir: Path,
    seed: int,
    draw_count: int,
    annotated_prior: bool = True,
    restart: Path | None = None,
    identity: Mapping[str, str] | None = None,
    mode_orders: int | None = None,
    first: Sequence[int] | None = None,
    laws: Sequence[GivenLaw | None] | None = None,
    begun: Sequence[Ended | None] | None = None,
    known: F64Array | None = None,
    names: Sequence[str] | None = None,
) -> FittedModels | None:
    """Every model of ``fit_model.fit``, a group at a time (``_fit_group``, which says what the options do). With ``first``, only those
    models are fitted now, and it returns None unless every other one was there already. ``laws``: for each model the law of its effects, or None where it is learned; only a measured trait's can be
    given, and an ``identity`` has to name it. ``begun``: for each model how an earlier fit of it on some of these people ended, or None; an ``identity`` has to name that fit, too. ``known``: for
    each model the variance that published scores among its covariates explain (``published_parts.explained``); only a measured trait's fit asks for it. ``names``: what the log calls each model.

    Each finished model is a unit (``sv_pgs.finished``) of its own, models/<model>/ in the folder ``restart`` (by default one in
    ``work_dir``), whose facts are ``identity`` (``fit_model.fit_identity``: the store's digest among them); without
    an ``identity`` they are this call's alone. A group is taken up again unless every one of its models is there, with the request's ``seed``
    as every group is, so a rerun fits it the same way and a model's start and search orders are those it has alone. Only the missing
    ones are fitted. A group's Stage 0 is in
    ``restart``/model<first> and goes once its models are kept."""
    if any(trait_type not in (TraitType.QUANTITATIVE, TraitType.BINARY) for trait_type in trait_types):
        raise ValueError(f"unknown trait types in {list(trait_types)}")
    if laws is not None and any(law is not None and trait_type == TraitType.BINARY for law, trait_type in zip(laws, trait_types, strict=True)):
        raise ValueError("the law of a yes/no trait's effects can't be given: its prior is searched for")
    if THREADS_STARTED_TOO_EARLY and (budget.device_kind != "cuda" or TraitType.QUANTITATIVE in trait_types):
        log("this fit may be many times slower beside other programs: Numba's threads were running before sv_pgs was imported, and compute "
            "while they wait for each other. Restart the session and import sv_pgs before anything runs on Numba's threads")
    if first is not None and identity is None:
        raise ValueError("without an identity no model is kept for the later fit that first leaves the others to.")
    store_key = None if identity is None else identity["store"]
    identity = identity if identity is not None else {"this call": uuid.uuid4().hex}
    now = np.ones(training.shape[1], dtype=bool) if first is None else np.isin(np.arange(training.shape[1]), first)
    restart = restart if restart is not None else Path(work_dir) / "restart"
    clean(restart)
    log_reliability = store_log_reliability(store, log_variance_offset)
    groups, held = model_groups(targets, training, trait_types), held_out(targets, training)
    log(f"stage2 wiring: {training.shape[1]} models in {len(groups)} groups")
    # Before anything is made that takes long: whether the machine holds the fits that are left, those with the most people first.
    there = np.array([Unit(restart / "models" / str(model), identity).record() is not None for model in range(training.shape[1])])
    orders = kept_orders(MODE_ORDERS if mode_orders is None else mode_orders)
    needed = request_needs(store, store_columns, covariate_columns, training, held, groups, now & ~there, trait_types, log_reliability, orders, budget, restart, store_key, keep=True, filed=filed_draws(draw_count, Path(work_dir), restart))
    for own in needed.values():
        for line in forecast(*own):
            log(f"fit: {line}")
    for own in needed.values():
        require_memory(own.size, own.orders, own.budget, own.learning)
        require_room(own.size, restart)
    fits: list[ModelFit | None] = [None] * training.shape[1]
    fitted_groups: list[tuple[I64Array, I64Array]] = []
    for index, group in enumerate(groups):
        lead = int(group[0])
        rows = np.flatnonzero(~held[:, group].any(axis=1))
        order = np.argsort(store_columns[rows], kind="stable")
        rows = rows[order]
        fitted_groups.append((group, rows))
        group_columns = np.asarray(covariate_columns, dtype=bool)[group]
        label = ", ".join(str(int(model)) for model in group)
        group_dir = Path(work_dir) / f"model{lead}"
        units = _units(restart, group)
        kept = [Unit(restart / "models" / str(int(model)), identity) for model in group]
        missing = [unit for unit in kept if unit.record() is None]
        if not missing:
            group_fits = [read(unit.place) for unit in kept]
            log(f"stage2 wiring: resumed completed models {label}")
        elif all(unit.record() is not None for unit, wanted in zip(kept, now[group]) if wanted):
            log(f"stage2 wiring: the missing ones of models {label} are left to a later fit")
            continue
        else:
            # Incomplete scratch is disposable; completed models live outside this directory.
            if group_dir.exists():
                discard(group_dir)
            group_dir.mkdir(parents=True)
            log(f"stage2 wiring: group {index + 1} of {len(groups)}: models {label} on the genotypes of {rows.shape[0]:,} people")
            log(f"stage2 wiring: fitting model {missing[0].place.name}: {missing[0].changed()}")
            started = time.perf_counter()
            group_covariates = np.asarray(covariates[rows], dtype=np.float64)
            group_targets = np.where(training[np.ix_(rows, group)], targets[np.ix_(rows, group)], 0.0)
            # One ledger per group's fit: its host leases and every device allocation.
            try:
                with memory_scope(own_budget := needed[trait_types[lead]].budget if trait_types[lead] in needed else _processors_of(budget)):
                    group_fits = _fit_group(
                        store,
                        np.asarray(store_columns[rows], dtype=np.int64),
                        group_covariates,
                        group_columns,
                        group_targets,
                        log_reliability,
                        own_budget,
                        group_dir,
                        # The same for every group: no model's random numbers depend on who is fitted beside it.
                        seed,
                        draw_count,
                        group,
                        np.asarray(training[np.ix_(rows, group)], dtype=bool),
                        trait_types[lead],
                        annotated_prior,
                        units,
                        store_key,
                        kept,
                        now[group],
                        trait_types[lead] not in needed or needed[trait_types[lead]].size.on_memory,
                        None if names is None else [names[int(model)] for model in group],
                        **({} if mode_orders is None else {"mode_orders": mode_orders}),
                        **({} if laws is None else {"laws": [laws[int(model)] for model in group]}),
                        **({} if begun is None else {"begun": [begun[int(model)] for model in group]}),
                        **({} if known is None else {"known": known[group]}),
                    )
            except TooLittleMemory:
                raise
            except _NO_FIT as error:
                # It costs its models, not the request: each is kept as failed like any finished one, and every other group is fitted.
                group_fits = [
                    failed_model(trait_types[lead], int(np.count_nonzero(own)), draw_count, error) if wanted else None for own, wanted in zip(group_columns, now[group])
                ]
            elapsed = time.perf_counter() - started
            group_fits = [_keep(unit, fit) if fit is not None and unit.record() is None else fit for unit, fit in zip(kept, group_fits)]
            done = ", ".join(str(int(model)) for model, fit in zip(group, group_fits) if fit is not None)
            log(f"stage2 wiring: completed models {done} in {elapsed:.3f} seconds")
        gc.collect()  # the group's genotypes go before the next group's are read
        # The group's genotypes and Stage 0 are read by no restart now that its models are kept, by no later group and not by scoring, which
        # the fit already ran: they are removed as the group ends, so the disk never holds more than one group's. One whose other
        # models are left to a later fit stays for that.
        for folder in (*(() if None in group_fits else (units,)), group_dir):
            if folder.exists():
                discard(folder)
        for model, adjusted, fit in zip(group.tolist(), group_columns, group_fits):
            if fit is None:
                continue
            alpha = np.zeros(adjusted.shape[0])
            alpha[adjusted] = fit.scoring.alpha
            covariate_draws = np.zeros((adjusted.size, fit.scoring.draw_count))
            covariate_draws[adjusted] = fit.scoring.covariate_draws
            covariate_spread = np.zeros((adjusted.size, fit.scoring.covariate_spread.shape[1]))
            covariate_spread[adjusted] = fit.scoring.covariate_spread
            fits[model] = dataclasses.replace(
                fit, scoring=dataclasses.replace(fit.scoring, alpha=alpha, covariate_draws=covariate_draws, covariate_spread=covariate_spread),
            )
    finished = [fit for fit in fits if fit is not None]
    if len(finished) < len(fits):
        return None
    return FittedModels(
        scoring=[fit.scoring for fit in finished],
        noise_variance=np.array([fit.noise for fit in finished]),
        hyperparameters=tuple(fit.hyperparameters for fit in finished),
        certificate=_merged_certificate([fit.certificate for fit in finished]),
        prior_digests=tuple(fit.prior_digest for fit in finished),
        people=tuple(fit.people for fit in finished),
        groups=tuple(fitted_groups),
    )
