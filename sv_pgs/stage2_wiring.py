"""Store -> fitted models: Stage 0, the prior and the fit, once per group of models.

Models of one trait type are one group (``model_groups``), each with its own people and its own covariates, if none holds out a row that another
trains on. A person counts for a model with weight 1 or 0, and the model's covariates are taken out of the genotypes at its own people. Stage 0's sums and the
prior's schema depend on rows, covariates and records, never on a target: they are made for each different set of rows and covariates, and are those the model
has alone. The genotypes are those of everybody whom the group doesn't hold out, also of people who count for none of its models, and of every record that varies
among them. So the sums of a model run over the same people and records whichever models are beside it, and it is the same to the bit alone. Each model has a
fit of its own, with its lattice, hyperparameters, noise and certificate. They run side by side (``side_by_side``) and share every pass over the genotypes, and one that fails costs no other.

A group's genotypes are read from the store once and stay in memory for its whole fit (``training_codes``). A group for
which the host has no room has no fit, and says how much it needs. A binary model is fitted on its quadratic sites
(``binary_likelihood``), and its reported noise variance is that problem's known unit noise, which its predictive never reads.

Every fit sweeps the genotypes and is made once: one that misses its criterion returns its own state and says why. Where the records are
cut into blocks comes from the data and ``product_statistics.BLOCK_RECORDS``. Free memory decides how many blocks are held or worked on at
once, and nothing that is fitted.
"""

from __future__ import annotations

import dataclasses
import gc
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, NamedTuple, Sequence

import numba
import numpy as np
from threadpoolctl import threadpool_limits

from sv_pgs import THREADS_STARTED_TOO_EARLY
from sv_pgs._typing import BoolArray, F64Array, I64Array, NDArray
from sv_pgs.content_identity import named_digest
from sv_pgs.saved_fit import load_fit, save_fit
from sv_pgs.side_by_side import side_by_side
from sv_pgs.band_solve import RANK
from sv_pgs.binary_likelihood import LARGEST_LOG_ODDS, BernoulliSites, OneLabel, fit_binary_covariates, predictive_intercept_shift
from sv_pgs.card_solves import solves_bytes
from sv_pgs.column_space import column_space, covariance_root
from sv_pgs.compute_budget import LIBRARIES_BYTES, ComputeBudget
from sv_pgs.config import TraitType
from sv_pgs.device_plan import ShardedDualSource
from sv_pgs.dosage_store import VARIANT_CLASSES, DosageStore
from sv_pgs.draw_laws import ProductMixtureDraws
from sv_pgs.dual_solve import DualGaussian, DualTileSource, StreamedDualSource
from sv_pgs.fast_scoring import ScoringModel
from sv_pgs.fit_memory import FitSize, once_bytes, peak_bytes, places_within, require, table_size, unasked_bytes
from sv_pgs.host_kernels import one_processor_free
from sv_pgs.full_data_fit import MODE_ORDERS, EmpiricalBayesFit, FitCertificate, MixtureStart, card_bytes, covariate_residual_variance, fit_bytes, fit_empirical_bayes, fitted_directions, learned_shift, order_bytes, scoring_models, stage0_lattice, state_bytes, state_digest, turn_bytes
from sv_pgs.memory_broker import DEVICE_PIECE_BYTES, HOST, HOST_PIECE_BYTES, TooLittleMemory, current_broker, grantable, memory_scope
from sv_pgs.model_acceptance import FIT_FAILED
from sv_pgs.genotype_statistics import GenotypeSufficientStatistics, load_statistics, save_statistics
from sv_pgs.imputation_reliability import checked_log_reliability, standardized_terms
from sv_pgs.annotation_design import (
    FREQUENCY, LOG_SCALE_ANNOTATIONS, annotation_design, frequency_annotation, most_columns, smooth_shift_record, structural_records,
)
from sv_pgs.phase_timer import GB, timing
from sv_pgs.piece_sweeps import PIECE
from sv_pgs.product_statistics import compute_product_statistics
from sv_pgs.progress import log
from sv_pgs.scale_mixture_ep import (
    FREQUENCY_SLOPE, STRUCTURAL_SPREAD, Cavity, MixtureHyperparameters, ScaleMixturePrior, extended_lattice, halved_lattice, lattice_check, over_more_records,
    scale_mixture_prior,
)
from sv_pgs.shared_covariates import shared_covariates
from sv_pgs.store_block_source import StoreGenotypeBlockSource
from sv_pgs.thin_factors import CohortDirections
from sv_pgs.training_codes import TrainingCodes, held_bytes, read_together
from sv_pgs.units import Unit, clean, discard, facts
from sv_pgs.warm_seeds import Seed, start_components
from sv_pgs.wide_sweeps import codes_bytes

_EPSILON = float(np.finfo(np.float64).eps)


@dataclass(frozen=True)
class FittedModels:
    scoring: list[ScoringModel]
    noise_variance: F64Array
    hyperparameters: tuple[MixtureHyperparameters, ...]
    certificate: FitCertificate
    # Each model's prior schema (``_prior_schema_digest``), which its fitted hyperparameters alone do not identify.
    prior_digests: tuple[str, ...]


def _seed(seed: int, *keys: int) -> int:
    return int(np.random.SeedSequence([seed, *keys]).generate_state(1, dtype=np.uint64)[0])


_STAGE0_KEY = len(("directions", "fit", "scoring"))
"""The seed key of Stage 0's random columns: after the cohort's directions' (0), the fit's (1) and the scoring's (2)."""


RELIABILITY_COLUMNS = ("quality", "r2_truth")
"""Sidecar columns that are a measurement's reliability (``store_log_reliability``), never annotations."""

IDENTIFIER_COLUMNS = ("tr_locus",)
"""Sidecar columns that name a record's locus (the workspace pipeline's TR locus id): a label, never a quantity, so
never a smooth's argument."""


def store_log_reliability(store: DosageStore, log_variance_offset: F64Array | None = None) -> F64Array:
    """Each record's log r^2: the caller's ``log_variance_offset`` (the measurement model's), or else the log of the
    store's ``quality`` column, its reported imputation r^2 (``imputation_reliability.checked_log_reliability``). A store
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


@dataclass(frozen=True)
class _ModelFit:
    """One model's fit: what ``fit_models`` collects per model."""

    scoring: ScoringModel
    noise: float
    hyperparameters: MixtureHyperparameters
    certificate: FitCertificate
    prior_digest: str


def _prior_schema_digest(
    *, nodes: F64Array, floor: F64Array, top: F64Array, class_index: I64Array, offsets: F64Array, rows: I64Array,
    annotations: F64Array | None = None, annotation_names: Sequence[str] = (), codes_per_unit: NDArray | None = None, log_reliability: F64Array | None = None,
) -> str:
    """The prior's schema, which its fitted coefficients do not carry: the lattice its density is written on, the
    variant class of each row the prior covers, those rows in the store, the offset each one was given, and the
    annotation design theta multiplies (its columns by name), and the covered rows' encoding scales and log
    reliabilities. Without it the saved hyperparameters name no density
    (``artifact.Provenance.prior_digest``). Empty arrays for a model with no prior at all (the null genetic model)."""
    return named_digest({
        "nodes": nodes, "floor": floor, "top": top, "class_index": class_index, "offsets": offsets, "rows": rows,
        "annotations": np.zeros((0, 0)) if annotations is None else annotations,
        "annotation_names": np.array(list(annotation_names), dtype=str),
        **({} if codes_per_unit is None else {"codes_per_unit": codes_per_unit}),
        **({} if log_reliability is None else {"log_reliability": log_reliability}),
    })


@dataclass(frozen=True)
class _CovariateFit:
    """The covariates' own least squares on one model's training rows.

    ``degrees`` is n - rank(C), by the rank of the covariates themselves rather than their column count, and
    ``noise`` the residual sum of squares over it. ``explained`` is whether the residual is zero to the covariates'
    own numerical rank tolerance, max(n, k) eps ||y||, the rule Stage 0 uses for the covariate span: the targets then lie in the covariates' span to working precision, so the data
    say nothing about a residual for a genetic model to explain. ``spread`` S has S S' = (C'C)^+, the coefficients' covariance at unit noise.
    """

    alpha: F64Array
    noise: float
    degrees: int
    explained: bool
    spread: F64Array


def _covariate_least_squares(covariates: F64Array, targets: F64Array) -> _CovariateFit:
    left, singular, right = column_space(covariates)
    inverse = right / singular
    alpha = inverse @ (left.T @ targets)
    residual = targets - covariates @ alpha
    residual_sum = float(residual @ residual)
    degrees = int(targets.shape[0]) - singular.size
    resolution = max(covariates.shape) * _EPSILON * float(np.linalg.norm(targets))
    return _CovariateFit(
        spread=inverse,
        alpha=alpha,
        noise=residual_sum / degrees if degrees > 0 else np.inf,
        degrees=degrees,
        explained=residual_sum <= resolution * resolution,
    )


def _for_covariates(coefficients: F64Array, scoring: ScoringModel) -> ScoringModel:
    """``scoring``, whose coefficients are for a basis of the covariates with these ``coefficients`` in them, with those for the covariates."""
    alpha, draws, spread = (coefficients @ values for values in (scoring.alpha, scoring.covariate_draws, scoring.covariate_spread))
    return dataclasses.replace(scoring, alpha=alpha, covariate_draws=draws, covariate_spread=spread)


def _null_genetic_model(covariate_fit: _CovariateFit, draw_count: int, reason: str) -> _ModelFit:
    """The model of a training set with no genetic column to fit: the covariates alone, and no variant.

    It is the fit's answer, not a failure: every record's reliability can be zero, every candidate monomorphic on these
    rows, or the targets explained by the covariates to working precision. Nothing is searched, so every certificate term is
    0, and ``reason`` says which case it was. The noise variance is the covariates' residual variance as computed, 0 where
    they span the targets.
    """
    scoring = ScoringModel(
        store_rows=np.zeros(0, dtype=np.int64),
        signed_means=np.zeros(0),
        signed_scales=np.zeros(0),
        coefficients=np.zeros(0),
        posterior_draws=ProductMixtureDraws(
            class_index=np.zeros(0, dtype=np.int64), log_scale=np.zeros(0), log_density=np.zeros((0, 1)), log_variance_grid=np.zeros(1),
            shift=np.zeros((1, 0)), omega=np.zeros((1, 0)), weights=np.ones((1, 1)), place=np.zeros(0, dtype=np.int64), key=(0, 0), draw_count=draw_count,
        ),
        alpha=covariate_fit.alpha,
        trait_type=TraitType.QUANTITATIVE,
        predictive_intercept_shift=0.0,
        # No genetic draw moves the covariates: every draw's conditional mean is alpha, and their covariance is the
        # least squares' own, sigma^2 (C'C)^+.
        covariate_draws=np.repeat(covariate_fit.alpha[:, None], draw_count, axis=1),
        covariate_spread=np.sqrt(covariate_fit.noise) * covariate_fit.spread if np.isfinite(covariate_fit.noise) else np.zeros((covariate_fit.alpha.size, 0)),
    )
    certificate = FitCertificate(
        remaining_gain=np.zeros(1),
        newton_decrement=np.zeros(1),
        smoothing_gradient=np.zeros(1),
        stationarity_steps=(np.zeros(0),),
        stationarity_errors=(np.zeros(0),),
        mean_move=np.zeros(1),
        draw_tolerance=np.full(1, 1.0 / draw_count),
        noise_gain=np.zeros(1),
        # p_eff = 0: there are no effects, so the prediction tolerance p_eff / K is 0 and the move is 0 with it.
        effective_effects=np.zeros(1),
        outer_iterations=np.zeros(1, dtype=np.int64),
        halvings=np.zeros(1, dtype=np.int64),
        prediction_move=np.zeros(1),
        prediction_tolerance=np.zeros(1),
        unresolved=np.zeros(1, dtype=np.int64),
        refusals=(reason,),
        outer_history=((),),
        refreshes=0,
        passes=0,
        # There is no outer loop to stop and no fixed point to perturb: the covariate least squares is exact.
        prior_settled=np.ones(1, dtype=bool),
        outer_criterion_met=np.ones(1, dtype=bool),
        restored_best=np.zeros(1, dtype=bool),
        budget_unresolved=np.zeros(1, dtype=np.int64),
        mixture_components=np.zeros(1, dtype=np.int64),
        state_digest=state_digest([covariate_fit.alpha, np.array([covariate_fit.noise])])[None, :],
        open_stages=np.zeros(1, dtype=np.int64),
        penalty_weights=np.zeros(1, dtype=np.int64),
        never_tried=np.zeros(1, dtype=np.int64),
        untried_weights=np.array([""]),
        refused_releases=np.zeros(1, dtype=np.int64),
        fell=np.zeros(1),
    )
    return _ModelFit(
        scoring=scoring,
        noise=covariate_fit.noise,
        hyperparameters=MixtureHyperparameters(coefficients=np.zeros(0), log_smoothing=np.zeros(0)),
        certificate=certificate,
        prior_digest=_prior_schema_digest(
            nodes=np.zeros(0), floor=np.zeros(0), top=np.zeros(0), class_index=np.zeros(0, np.int64),
            offsets=np.zeros(0), rows=np.zeros(0, np.int64),
        ),
    )


def _null_binary_model(covariates: F64Array, labels: F64Array, draw_count: int, reason: str) -> _ModelFit:
    """A binary training set with no genetic column to fit: the covariates alone
    (``binary_likelihood.fit_binary_covariates``: q(alpha) Gaussian at its fixed point), its predictive's
    intercept shift calibrated to the training prevalence. The certificate is the null genetic model's, with the sites'
    remaining gain as the likelihood's pending one."""
    state, ascent = fit_binary_covariates(covariates, labels, 0.5 / draw_count)
    alpha, covariance = state.detail
    spread = covariance_root(covariance)
    log(f"stage2 wiring: null binary genetic model ({reason}); the covariates alone, objective {ascent.bound:.6g}")
    base = _null_genetic_model(
        _CovariateFit(alpha=alpha, noise=1.0, degrees=labels.shape[0] - covariates.shape[1], explained=False, spread=spread),
        draw_count, reason,
    )
    scoring = dataclasses.replace(
        base.scoring, trait_type=TraitType.BINARY, covariate_spread=spread,
        predictive_intercept_shift=predictive_intercept_shift(state.mean, state.variance, labels),
    )
    certificate = dataclasses.replace(base.certificate, noise_gain=np.array([ascent.pending]))
    return dataclasses.replace(base, scoring=scoring, noise=1.0, certificate=certificate)


_NO_FIT = (ArithmeticError, np.linalg.LinAlgError, MemoryError)
"""What a model's fit raises where it has no solution or no room: it costs that model alone."""


def _failed_model(trait_type: TraitType, covariate_count: int, draw_count: int, cause: Exception | str) -> _ModelFit:
    """The place of a model whose fit failed, so that the request still returns one fit per model: no effect, not even the
    covariates', its outer criterion unmet and ``cause`` as its refusal, by which ``model_acceptance`` knows it. It is saved
    and never scored."""
    reason = str(cause) or type(cause).__name__  # Python's own MemoryError says nothing
    log(f"stage2 wiring: {FIT_FAILED}{reason}")
    nothing = _CovariateFit(alpha=np.zeros(covariate_count), noise=0.0, degrees=0, explained=False, spread=np.zeros((covariate_count, 0)))
    empty = _null_genetic_model(nothing, draw_count, f"{FIT_FAILED}{reason}")
    return dataclasses.replace(
        empty, scoring=dataclasses.replace(empty.scoring, trait_type=trait_type),
        certificate=dataclasses.replace(empty.certificate, prior_settled=np.zeros(1, dtype=bool), outer_criterion_met=np.zeros(1, dtype=bool)),
    )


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
    """One that models fitted side by side share: the ``share`` that is theirs, a ``piece`` of their sums there, and what a ``model`` holds of
    it and each further ``order`` of its mode search."""

    share: int
    piece: int
    model: int
    order: int


def host_memory(share: int, members: int, samples: int, covariates: int, orders: int, on_card: bool = False) -> Memory:
    return Memory(share, HOST_PIECE_BYTES, fit_bytes(members, samples, covariates, 2 + orders, on_card), order_bytes(members, samples, covariates, on_card))


def host_beside_card(size: FitSize, orders: int, columns: int, free: int) -> Memory:
    """The host's ``free`` bytes for fits on a card, less what nobody asks the ledger for and one
    curvature with so many ``columns``: it has the room for its turn whatever the fits beside it hold."""
    taken = unasked_bytes(size) + turn_bytes(size.records, size.nodes, columns)
    return host_memory(max(free - taken, HOST_PIECE_BYTES), size.records, size.people, size.covariates, orders, on_card=True)


def card_memory(source: StreamedDualSource, statistics: GenotypeSufficientStatistics, directions: CohortDirections, columns: int, budget: ComputeBudget) -> Memory:
    """The card that ``source`` is on, less what the models share there and one curvature with so many ``columns``, the usual number. The genotypes give
    way: what has no room is sent again for every read. TooLittleMemory where one model has none even with a single column."""
    ties, people = statistics.ties, statistics.sample_count
    of_block = np.bincount(np.searchsorted(statistics.block_boundaries, ties.group, side="right") - 1)
    codes = codes_bytes(people, ties.member_count, int(np.sum(-(-of_block // PIECE))))
    shared, least = (codes + solves_bytes(directions, people, count) for count in (columns, 1))
    model, free = card_bytes(ties.member_count, people) + LIBRARIES_BYTES, grantable(source.array_module, budget.working_bytes)
    if free < least + model:
        raise TooLittleMemory(
            f"{people:,} people and {ties.member_count:,} records need {(least + model) / 1e9:.1f} GB of the graphics card's memory, and {free / 1e9:.1f} GB "
            "are free. With CUDA_VISIBLE_DEVICES= the work runs on the processors"
        )
    return Memory(max(free - shared, DEVICE_PIECE_BYTES), DEVICE_PIECE_BYTES, model, model)


def fit_places(memories: Sequence[Memory], fits: int, orders: int) -> tuple[int, int, int]:
    """(the models fitted side by side, the bytes each works in, the orders of its mode search at a time) of ``fits`` models, as many as every one
    of ``memories`` has room for. A model has its equal part of each for what it holds, its further orders and its work: the first two take
    no more than half of it, and the work gets the rest, never less than a piece of its sums where the share has one."""
    needs = [memory._replace(model=max(memory.piece, memory.model), order=max(memory.piece, memory.order)) for memory in memories]
    seats = max(1, min(fits, *(need.share // (2 * need.model) for need in needs)))
    beside = max(1, min(orders, *(1 + (need.share // seats // 2 - need.model) // need.order for need in needs)))
    return seats, min(max(min(need.share, need.piece), need.share // seats - need.model - (beside - 1) * need.order) for need in needs), beside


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


UNIT_VERSIONS = {"stage0": 11}
"""The version of what makes each of a group's units. Raise it in the commit that makes the unit come out otherwise for the same inputs,
and in no other: the facts hold no source code, so a restarted fit would go on from what the old code made. A finished
model's facts hold the package's source instead (``fit_model.fit_identity``)."""


def _fit_size(store: DosageStore, candidates: I64Array, people: int, covariates: int, genotypes: int, threads: int) -> FitSize:
    """What decides the memory of fits on ``candidates``, whose packed codes for so many ``people`` take ``genotypes`` bytes."""
    table = store.variant_table
    return FitSize(
        people=people, covariates=covariates, genotypes=genotypes, table=table_size(table),
        annotations=most_columns(table.annotations, table.annotation_legends, RELIABILITY_COLUMNS + IDENTIFIER_COLUMNS),
        chromosomes=tuple(np.unique(np.asarray(table.chromosome)[candidates], return_counts=True)[1].tolist()), threads=threads,
    )


def fit_size(store: DosageStore, columns: I64Array, covariates: int, log_reliability: F64Array, budget: ComputeBudget) -> FitSize | None:
    """``_fit_size`` of a group's fits that train on the people in the ascending store ``columns``, before anything is read but a sample of their genotypes: None
    where no record can be fitted, and TooLittleMemory where not even the sample has room."""
    candidates = stage0_candidates(store, columns, log_reliability)
    if not candidates.shape[0]:
        return None
    # Some records at a time are read as bytes, also those that say how small all become.
    reading = read_together(store, candidates.shape[0]) * store.n_samples
    if reading > budget.host_bytes:
        raise TooLittleMemory(f"reading {store.n_samples:,} people's genotypes takes {reading / GB:.1f} GB of memory at a time, and {budget.host_bytes / GB:.1f} GB are free")
    return _fit_size(store, candidates, columns.shape[0], covariates, held_bytes(store, candidates, columns), budget.cpu_threads)


def request_size(
    store: DosageStore, store_columns: I64Array, covariate_columns: BoolArray, held: BoolArray, groups: Sequence[I64Array], log_reliability: F64Array, budget: ComputeBudget,
) -> FitSize | None:
    """``fit_size`` of the one of ``groups`` (``model_groups``) with the most people, all but those ``held`` out (``held_out``), and the most covariates that
    any model has."""
    widest = max((~held[:, group].any(axis=1) for group in groups), key=np.count_nonzero)
    return fit_size(store, np.sort(np.asarray(store_columns, dtype=np.int64)[widest]), int(np.sum(covariate_columns, axis=1).max()), log_reliability, budget)


def require_memory(size: FitSize | None, orders: int, budget: ComputeBudget) -> None:
    """TooLittleMemory where the machine doesn't hold a fit of ``size`` (``fit_size``). On a card the host has to hold the genotypes, one model's
    state and two pieces on their way to the card."""
    if size is None:
        return
    if budget.device_kind == "cpu":
        require(size, orders, budget.host_bytes)
        return
    free = budget.host_bytes
    needed = size.genotypes + state_bytes(size.people, size.records, size.covariates) + 2 * 2 * size.people * min(size.records, PIECE)  # a person of a piece takes less than 2 bytes
    if needed > free:
        raise TooLittleMemory(f"{size.people:,} people and {size.records:,} records need {needed / GB:.1f} GB of the host's memory beside the card, and {free / GB:.1f} GB are free")


def _share(budget: ComputeBudget, size: FitSize) -> int:
    """The bytes for the block source's workspace, and for the fit's dense per-block jobs, which are live together: half each of what is left beside
    what all fits share (``once_bytes``). That is in the host's memory; a card's own copies give way to what a fit needs there."""
    return (budget.working_bytes - (once_bytes(size) if budget.device_kind == "cpu" else 0)) // 2


def _stage0(
    store: DosageStore, codes: TrainingCodes, covariates: F64Array, targets: F64Array, counted: BoolArray, place: Path, store_key: str, seed: int,
    budget: ComputeBudget, workspace_bytes: int,
) -> Unit:
    """The Stage 0 unit at ``place`` of the group's people who are ``counted`` (``_fit_group``), made (``product_statistics``) where there is none of these
    inputs. Its facts are the store's content, the candidate records, the group's rows and who of them counts, their covariates and targets in their order, the
    host's threads, since the products' last digits go by them, or 0 for a card's products, the random columns' ``seed`` and Stage 0's version."""
    unit = Unit(place, facts({
        "store": store_key, "candidates": codes.candidates, "training": codes.columns, "counted": counted, "covariates": covariates[counted], "targets": targets[counted],
        "threads": numba.get_num_threads() if budget.device_kind == "cpu" else 0, "seed": str(seed), "version": UNIT_VERSIONS["stage0"],
    }))
    if unit.record() is not None:
        log(f"stage2 wiring: Stage 0 reused from its restart unit {place.name}")
        return unit
    log(f"stage2 wiring: making Stage 0 of {int(np.count_nonzero(counted)):,} people in {place.name}: {unit.changed()}")
    with unit.make() as folder:
        save_statistics(folder, compute_product_statistics(store, codes, covariates, targets, seed, budget, workspace_bytes, counted))
    return unit


@dataclass(frozen=True)
class _OwnRecords:
    """The records that say something about the models of one Stage 0, its ``statistics``, and what their prior is built on: the store ``rows``, their
    ``places`` among the group's records, and per record the offset, the class, the annotations, the ``values`` of those on a log scale, log Var(genotype),
    1 for a structural variant, and the scale and reliability these come from."""

    statistics: GenotypeSufficientStatistics
    rows: I64Array
    places: I64Array
    offsets: F64Array
    class_index: I64Array
    class_labels: list[str]
    values: dict[str, NDArray]
    annotations: Any
    log_genotype_variance: F64Array
    structural: F64Array
    codes_per_unit: NDArray
    log_reliability: F64Array

    @classmethod
    def of(cls, store: DosageStore, statistics: GenotypeSufficientStatistics, group_rows: I64Array, log_reliability: F64Array, annotated_prior: bool) -> _OwnRecords:
        """Those of ``statistics`` among the group's records ``group_rows``. The prior is over every active row: tie members keep their own class and offset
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
        class_labels = [VARIANT_CLASSES[int(code)].value for code in classes]
        lengths = np.asarray(table.annotations["sv_length"])[rows] if "sv_length" in table.annotations else None
        return cls(
            statistics=statistics, rows=rows, places=np.searchsorted(group_rows, rows), offsets=offsets, class_index=class_index.astype(np.int64),
            class_labels=class_labels, annotations=annotations, log_genotype_variance=log_genotype_variance,
            structural=structural_records(class_labels, class_index, lengths).astype(np.float64), codes_per_unit=codes_per_unit,
            values={name: column for name, column in values.items() if name in LOG_SCALE_ANNOTATIONS}, log_reliability=reliability,
        )

    def prior(self, offsets: F64Array, nodes: F64Array, floor: float, top: float) -> ScaleMixturePrior:
        return scale_mixture_prior(
            class_index=self.class_index, log_variance_offset=offsets, annotation_design=self.annotations.design, annotation_groups=self.annotations.groups,
            nodes=nodes, floor=floor, top=top,
        )

    def in_group(self, prior: ScaleMixturePrior, store: DosageStore, group: GenotypeSufficientStatistics) -> ScaleMixturePrior:
        """``prior`` over the ``group``'s records and in their scale. A record's effect there is its effect in the model's own scale times the ratio of the
        two, and so is its prior deviation."""
        ratio = np.asarray(group.scales, dtype=np.float64)[self.places] / np.asarray(self.statistics.scales, dtype=np.float64)
        kinds = np.asarray(store.variant_table.variant_class[np.asarray(group.active_rows, dtype=np.int64)], dtype=np.int64)
        return over_more_records(prior, self.places, kinds, prior.log_variance_offset + 2.0 * np.log(ratio))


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
    mode_seeds: Sequence[Sequence[Seed]] | None = None,
    mode_orders: int | None = None,
) -> list[_ModelFit | None]:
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

    - ``now``: the models to fit, by default all; one left out that needs a genetic fit and has none in ``kept`` comes back as None.
    - ``mode_orders``: every mode search is the seeded one, from the modes of ``mode_seeds`` (a sequence per model: saved fits of
      the trait, the same for both arms of a comparison), then the ridge start and that many orders (``full_data_fit._mode_mixture``).
    - ``units``: the folder, by default one in ``work_dir``, of Stage 0
      (``sv_pgs.units``), read again where its facts are the same. A ``store_key`` of None makes it this call's alone. A fit
      stopped while it learns its prior or searches its modes starts both again, so it is the fit it would have been.

    Everything up to the finished models takes each model's covariates in the basis that its own people give (``shared_covariates``): their products are then
    right to the last digits, whatever the covariates' units and however little one varies."""
    units = units if units is not None else work_dir / "units"
    store_key = store_key if store_key is not None else uuid.uuid4().hex
    binary = trait_type == TraitType.BINARY
    labels = targets
    adjusted, coefficients = zip(*shared_covariates(covariates, covariate_columns, training), strict=True)
    widths = np.count_nonzero(covariate_columns, axis=1).tolist()
    sites: list[BernoulliSites | None] = [None] * models.shape[0]
    results: list[_ModelFit | None] = [None] * models.shape[0]
    if binary:
        targets = np.zeros(labels.shape)
        for model in range(models.shape[0]):
            try:
                sites[model] = BernoulliSites.start(labels[:, model], training[:, model])
            except OneLabel as error:
                results[model] = _failed_model(trait_type, widths[model], draw_count, error)
            else:
                targets[:, model] = sites[model].response
    # Before the store is read: what the covariates alone leave, which decides whether there is anything to fit.
    covariate_fits = [_covariate_least_squares(own.own[counted], targets[counted, model]) for model, (own, counted) in enumerate(zip(adjusted, training.T))]
    for model, covariate_fit in enumerate(covariate_fits):
        if results[model] is None and covariate_fit.degrees <= 0:
            people = int(np.count_nonzero(training[:, model]))
            results[model] = _failed_model(
                trait_type, widths[model], draw_count,
                f"{people} training rows against covariates of rank {people - covariate_fit.degrees} leave no residual degrees of freedom, so the noise "
                "variance is not identified",
            )

    def null_model(model: int, reason: str) -> _ModelFit:
        if binary:
            null = _null_binary_model(adjusted[model].own[training[:, model]], labels[training[:, model], model], draw_count, reason)
        else:
            log(f"stage2 wiring: null genetic model ({reason}); the covariates alone, noise {covariate_fits[model].noise:.6g}")
            null = _null_genetic_model(covariate_fits[model], draw_count, reason)
        return dataclasses.replace(null, scoring=_for_covariates(coefficients[model], null.scoring))

    for model, covariate_fit in enumerate(covariate_fits):
        if results[model] is None and covariate_fit.explained:
            results[model] = null_model(model, "the covariates explain every training target to working precision")
    # The models with a residual to fit, the columns of Stage 0's targets and of the likelihood.
    genetic = [model for model, result in enumerate(results) if result is None]

    def without_genetic_column(reason: str) -> list[_ModelFit]:
        return [null_model(model, reason) if result is None else result for model, result in enumerate(results)]

    if not genetic:
        return [result for result in results if result is not None]
    candidates = stage0_candidates(store, training_columns, log_reliability)
    if candidates.shape[0] == 0:
        return without_genetic_column("no store record carries signal on these training rows")
    count = len(genetic)
    store_targets = targets[:, genetic]
    model_sites = [sites[model] for model in genetic]
    codes = TrainingCodes(store, candidates, training_columns)
    size = _fit_size(store, candidates, training_columns.shape[0], max(widths), codes.nbytes, budget.cpu_threads)
    broker = current_broker()
    if broker is not None and budget.device_kind == "cpu":
        broker.reserve(HOST, unasked_bytes(size), "the process, the store's table and the records' columns").release_with(codes)
    share = _share(budget, size)
    lacking = [column for column in range(count) if not kept or kept[genetic[column]].record() is None]
    missing = [column for column in lacking if now is None or now[genetic[column]]]
    # A Stage 0 for each different set of people and covariates that a missing model has, with the targets of all its models.
    kinds: dict[tuple[bytes, bytes], list[int]] = {}
    for column, model in enumerate(genetic):
        kinds.setdefault((training[:, model].tobytes(), covariate_columns[model].tobytes()), []).append(column)
    # Which records the group has, with their means, scales and copies: a matter of its people alone.
    group_stage0 = _stage0(
        store, codes, np.ones((training.shape[0], 1)), np.zeros((training.shape[0], 0)), np.ones(training.shape[0], dtype=bool), units / "stage0", store_key,
        _seed(seed, _STAGE0_KEY), budget, share,
    )
    kind_of = {column: (kind, columns.index(column)) for kind, columns in enumerate(kinds.values()) for column in columns}
    own_stage0 = {
        kind: _stage0(
            store, codes, adjusted[genetic[columns[0]]].own, store_targets[:, columns], training[:, genetic[columns[0]]],
            units / f"stage0-{int(models[genetic[columns[0]]])}", store_key, _seed(seed, _STAGE0_KEY), budget, share,
        )
        for kind, columns in enumerate(kinds.values()) if not set(columns).isdisjoint(missing)
    }
    statistics = load_statistics(group_stage0.place)
    if np.asarray(statistics.active_rows).shape[0] == 0:
        return without_genetic_column("no candidate record varies on these training rows other than as the covariates do")
    member_rows = np.asarray(statistics.active_rows, dtype=np.int64)
    # One kind's records are read when its first model is fitted and go with its last.
    records: dict[int, _OwnRecords] = {}
    reading, awaited = threading.Lock(), dict.fromkeys(own_stage0, 0)
    for column in missing:
        awaited[kind_of[column][0]] += 1

    def own_records(kind: int) -> _OwnRecords:
        with reading:
            if kind not in records:
                records[kind] = _OwnRecords.of(store, load_statistics(own_stage0[kind].place), member_rows, log_reliability, annotated_prior)
            return records[kind]

    # Only the group's rows are in the iterative genotype products and the sample-space buffers, and one that doesn't count for a
    # model has likelihood weight zero in it. Scoring still reads the original full store.
    mask = training[:, genetic].astype(np.float64)
    # A binary model's start is an equal-weight problem (``BernoulliSites.start``), and no effect on the log odds is past ``LARGEST_LOG_ODDS``.
    start_noise = np.array([
        1.0 / entry.weights.max() if entry is not None else covariate_residual_variance(store_targets[:, [column]], mask[:, [column]], adjusted[genetic[column]].own)[0]
        for column, entry in enumerate(model_sites)
    ])
    tolerance = 0.5 / draw_count
    highest = 2.0 * float(np.log(LARGEST_LOG_ODDS)) if binary else np.inf
    source = stage2_source(codes, statistics, budget, share)
    # The devices' resident codes filled now: the fit's first pass is then a device pass.
    _fill_resident(source)
    # One for all fits on these genotypes, whatever their models, covariates and lattices: only the intercept's part, which everybody has, is out of it.
    directions = fitted_directions(source, np.ones((training.shape[0], 1)), statistics, _seed(seed, 0))
    seats, room, orders_beside = 1, share, 1
    orders = MODE_ORDERS if mode_orders is None else mode_orders
    # What the search's solutions take. A yes/no trait has them at its fitted prior and again over the variances of each of the two priors it is averaged over.
    kept_orders = 3 * (2 + orders) - 2 if binary else orders
    if budget.device_kind == "cpu":
        memories = [host_memory(share, member_rows.shape[0], statistics.sample_count, 0, kept_orders)]
        seats, room, orders_beside = fit_places(memories, len(missing), orders)
        seats, orders_beside = places_within(size, budget.host_bytes, kept_orders, seats, orders_beside)
        log(f"stage2 wiring: these fits take up to {peak_bytes(size, kept_orders, seats, orders_beside) / GB:.1f} GB of the {budget.host_bytes / GB:.1f} GB that are free")
    elif not isinstance(source, ShardedDualSource):  # on several cards one at a time: what a model holds there isn't counted
        columns = RANK + size.annotations + 1
        memories = [host_beside_card(size, kept_orders, columns, current_broker().reclaimable(HOST)), card_memory(source, statistics, directions, columns, budget)]
        seats, room, orders_beside = fit_places(memories, len(missing), orders)

    def fitted(column: int, source: DualTileSource) -> _ModelFit:
        """Model ``column`` (its position in ``genetic``) fitted on ``source``; raises one of ``_NO_FIT`` where it has no certified start or
        no room."""
        kind, target = kind_of[column]
        own_sites, label = model_sites[column], f"model {int(models[genetic[column]])}"
        with source.apart():
            own = own_records(kind)
        if own.rows.shape[0] == 0:
            return null_model(genetic[column], "no candidate record varies on its training rows other than as its covariates do")
        view = _target_view(own.statistics, target)
        gaussian = DualGaussian(
            source=source,
            training=mask[:, [column]],
            targets=store_targets[:, [column]],
            covariates=adjusted[genetic[column]],
            # A binary model's metric at its start sites: equal weights on the training rows, at unit noise.
            sample_weights=own_sites.weights[:, None] if binary else None,
        )
        modes = {}
        if mode_orders is not None and not binary:
            means, noises = start_components(
                () if mode_seeds is None else mode_seeds[genetic[column]], member_rows, np.asarray(statistics.scales, dtype=np.float64),
                store.n_variants, draw_count,
            )
            if noises.size:
                modes["mixture_start"] = MixtureStart(means=tuple(means[:, :, None]), noises=tuple(noises[:, None]), counts=np.array([noises.size]))
            else:
                log(f"stage2 wiring: {label} has no mode start: the seeded search runs from the ridge start and its orders alone")

        def finish(fit: EmpiricalBayesFit, prior: ScaleMixturePrior, unresolved: str | None = None) -> _ModelFit:
            """The model from ``fit`` on ``prior``'s lattice, its modes searched there, with what its lattice check left ``unresolved``."""
            searched = fit.search([0])
            started = time.perf_counter()
            scoring, = scoring_models(searched, prior, statistics, [trait_type], draw_count, seed=_seed(seed, 2), records=own.places)
            digest = _prior_schema_digest(
                nodes=prior.log_variance_grid, floor=np.array([prior.kernel_floor]), top=np.array([prior.kernel_top]),
                class_index=own.class_index, offsets=own_prior.log_variance_offset, rows=own.rows, annotations=own.annotations.design,
                annotation_names=own.annotations.names, codes_per_unit=own.codes_per_unit, log_reliability=own.log_reliability,
            )
            certificate = searched.certificate
            if unresolved is not None:
                certificate = _with_refusal(certificate, unresolved)
                log(f"stage2 wiring: {label}: {unresolved}")
            hyperparameters, = searched.hyperparameters
            # The learned length curve, the prior's answer to how a structural variant's effect variance grows with its length.
            for name in LOG_SCALE_ANNOTATIONS:
                record = smooth_shift_record(
                    prior.scale_design[own.places], prior.annotation_groups, np.asarray(hyperparameters.coefficients)[prior.coefficient_size - prior.scale_size :],
                    name, own.class_index, own.values[name], own.class_labels,
                ) if name in own.values else ""
                if record:
                    log(f"stage2 wiring: {label}: {name}'s shift of the log prior variance by decade, per class (mean zero within a class): {record}")
            timing("closing", time.perf_counter() - started, models=1, products=gaussian.count.passes)
            return _ModelFit(
                scoring=_for_covariates(coefficients[genetic[column]], scoring), noise=float(np.asarray(searched.noise_variance)[0]), hyperparameters=hyperparameters, certificate=certificate, prior_digest=digest,
            )

        def solve(prior: ScaleMixturePrior, **start) -> EmpiricalBayesFit:
            return fit_empirical_bayes(
                gaussian=gaussian, statistics=statistics, prior=prior, draw_count=draw_count, working_bytes=room, seed=_seed(seed, 1),
                sites=[own_sites], directions=directions, mode_orders=mode_orders, orders_beside=orders_beside, own=(view, own_prior), **start,
            )

        # The two numbers a fit starts from. A prior without a frequency function (one record, or a study's arm) has no slope over it either.
        measure = own.offsets
        for name, values, (centre, spread) in (
            ("log Var(genotype)", own.log_genotype_variance, FREQUENCY_SLOPE), ("being a structural variant", own.structural, (0.0, STRUCTURAL_SPREAD)),
        ):
            if np.ptp(values) == 0.0 or values is own.log_genotype_variance and all(group.name != FREQUENCY for group in own.annotations.groups):
                continue
            measure = measure + centre * values
            shift = learned_shift(
                gaussian=gaussian, statistics=view, offsets=measure, column=values, spread=spread, start_noise=float(start_noise[column]), highest=highest,
                draw_count=draw_count, working_bytes=room, seed=_seed(seed, 1), sites=own_sites,
                group=(statistics, lambda learned: own.in_group(learned, store, statistics)),
            )
            measure = measure + shift * values
            log(f"stage2 wiring: {label}: an effect's log prior variance starts with {centre + shift:.3f} times {name}")
        measure = measure - measure.max()
        with source.apart():
            own_prior = own.prior(measure, *stage0_lattice(own.statistics, target, float(start_noise[column]), measure, tolerance, highest))
            prior = own.in_group(own_prior, store, statistics)
        fit = solve(prior, **modes)
        # The quadrature at the fitted state (``scale_mixture_ep.lattice_check``): the start lattice is derived from the start's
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
                refit = solve(moved, **(modes | fit.continuation() | {"starts": [start], "courses": courses}))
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
        results[genetic[column]] = load_fit(kept[genetic[column]].place)

    def fit_one(column: int, seat: DualTileSource) -> None:
        model = genetic[column]
        # What a fit that ran out of memory held can be in cycles.
        gc.collect()
        try:
            results[model] = fitted(column, seat)
        except TooLittleMemory:
            raise
        except _NO_FIT as error:
            reason = f"its fit {'ran out of memory' if isinstance(error, MemoryError) else 'had no certified start'}: {error}"
            log(f"stage2 wiring: model {int(models[model])}: {reason}")
            results[model] = _failed_model(trait_type, widths[model], draw_count, reason)
        kind = kind_of[column][0]
        with reading:
            awaited[kind] -= 1
            if not awaited[kind]:
                records.pop(kind, None)
        if kept:
            results[model] = _keep(kept[model], results[model])

    log(f"stage2 wiring: {len(missing)} models to fit, {seats} side by side, {orders_beside} orders of a mode search at a time")
    side_by_side(source, missing, seats, fit_one)
    log(f"stage2 wiring: {statistics.ties.group_count:,} reduced columns in {len(statistics.blocks())} blocks, {training_columns.shape[0]:,} training samples, "
        f"{count} models on {len(kinds)} sets of people and covariates")
    return results


def _keep(unit: Unit, fit: _ModelFit) -> _ModelFit:
    """``fit``, kept in ``unit``: from then on its arrays are those of the file."""
    with unit.make() as folder:
        save_fit(folder, fit)
    return load_fit(unit.place)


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
    mode_seeds: Sequence[Sequence[Seed]] | None = None,
    mode_orders: int | None = None,
    first: Sequence[int] | None = None,
) -> FittedModels | None:
    """Every model of ``fit_model.fit``, a group at a time (``_fit_group``, which says what the options do). With ``first``, only those
    models are fitted now, and it returns None unless every other one was there already.

    Each finished model is a unit (``sv_pgs.units``) of its own, models/<model>/ in the folder ``restart`` (by default one in
    ``work_dir``), whose facts are ``identity`` (``fit_model.fit_identity``: the store's digest among them); without
    an ``identity`` they are this call's alone. A group is taken up again unless every one of its models is there, with the request's ``seed``
    as every group is, so a rerun fits it the same way and a model's start and search orders are those it has alone. Only the missing
    ones are fitted. A group's Stage 0 is in
    ``restart``/model<first> and goes once its models are kept."""
    if any(trait_type not in (TraitType.QUANTITATIVE, TraitType.BINARY) for trait_type in trait_types):
        raise ValueError(f"unknown trait types in {list(trait_types)}")
    # Stage 0 runs on the first device; Stage 2's reads are sharded over all of them by LD block (``stage2_source``).
    stage2_devices = f"CUDA devices {', '.join(str(device) for device in budget.device_ids)}" if budget.device_kind == "cuda" else "the CPU"
    log(f"stage2 wiring: Stage 0 runs on {'the first of ' if len(budget.device_ids) > 1 else ''}{stage2_devices}, Stage 2's reads run on {stage2_devices}")
    if THREADS_STARTED_TOO_EARLY and budget.device_kind != "cuda":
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
    log(f"stage2 wiring: {training.shape[1]} models in {len(groups)} groups (``model_groups``)")
    # Before anything is made that takes long: whether the machine holds the fits that are left, those with the most people first.
    there = np.array([Unit(restart / "models" / str(model), identity).record() is not None for model in range(training.shape[1])])
    left = [group for group in groups if np.any(now[group] & ~there[group])]
    size = request_size(store, store_columns, covariate_columns, held, left, log_reliability, budget) if left else None
    require_memory(size, MODE_ORDERS if mode_orders is None else mode_orders, budget)
    fits: list[_ModelFit | None] = [None] * training.shape[1]
    for index, group in enumerate(groups):
        lead = int(group[0])
        rows = np.flatnonzero(~held[:, group].any(axis=1))
        order = np.argsort(store_columns[rows], kind="stable")
        rows = rows[order]
        group_columns = np.asarray(covariate_columns, dtype=bool)[group]
        label = ", ".join(str(int(model)) for model in group)
        group_dir = Path(work_dir) / f"model{lead}"
        units = restart / group_dir.name
        kept = [Unit(restart / "models" / str(int(model)), identity) for model in group]
        missing = [unit for unit in kept if unit.record() is None]
        if not missing:
            group_fits = [load_fit(unit.place) for unit in kept]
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
                with memory_scope(budget):
                    group_fits = _fit_group(
                        store,
                        np.asarray(store_columns[rows], dtype=np.int64),
                        group_covariates,
                        group_columns,
                        group_targets,
                        log_reliability,
                        budget,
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
                        **({} if mode_orders is None else {
                            "mode_seeds": None if mode_seeds is None else [mode_seeds[int(model)] for model in group], "mode_orders": mode_orders,
                        }),
                    )
            except TooLittleMemory:
                raise
            except _NO_FIT as error:
                # It costs its models, not the request: each is kept as failed like any finished one, and every other group is fitted.
                group_fits = [
                    _failed_model(trait_types[lead], int(np.count_nonzero(own)), draw_count, error) if wanted else None for own, wanted in zip(group_columns, now[group])
                ]
            elapsed = time.perf_counter() - started
            group_fits = [_keep(unit, fit) if fit is not None and unit.record() is None else fit for unit, fit in zip(kept, group_fits)]
            done = ", ".join(str(int(model)) for model, fit in zip(group, group_fits) if fit is not None)
            log(f"stage2 wiring: completed models {done} in {elapsed:.3f} seconds")
        gc.collect()  # the group's genotypes go before the next group's are read
        # The group's Stage 0 is read by no restart now that its models are kept, by no later group and not by scoring, which
        # the fit already ran: it is removed as its group ends, so the disk never holds more than one group's. One whose other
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
    )
