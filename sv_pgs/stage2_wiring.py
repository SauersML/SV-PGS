"""Store -> fitted models: Stage 0, the prior and the fit, once per group of models.

Quantitative models that train on the same rows with the same covariates are one group (``model_groups``), and so are binary
ones with the same covariates, each on its own of the group's rows, if none holds out a row that another trains on. Stage 0's
Grams, the LD blocks and the prior's schema depend on rows, covariates and records, never on a target, so a group shares them;
each model keeps its own hyperparameters, noise, lattice check and certificate. Quantitative models also share every pass over
the genotypes and the start lattice, which covers them all.

Stage 0's pass keeps the training codes it reads (``training_codes``), so no later step reads the store while they are
held. A group's binary models are fitted side by side (``side_by_side``), each on its quadratic sites (``binary_likelihood``),
and one that fails costs no other; a binary model's reported noise variance is that problem's known unit noise, which its
predictive never reads.

A timed pass chooses between the band and the samples (``pass_costs``); a fit begun on the band ends on the samples.
"""

from __future__ import annotations

import dataclasses
import gc
import json
import shutil
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping, Sequence

import numpy as np
from threadpoolctl import threadpool_limits

from sv_pgs import THREADS_STARTED_TOO_EARLY
from sv_pgs._typing import BoolArray, F64Array, I64Array, NDArray
from sv_pgs.content_identity import named_digest
from sv_pgs.saved_fit import load_fit, save_fit
from sv_pgs.side_by_side import side_by_side
from sv_pgs.binary_likelihood import LARGEST_LOG_ODDS, BernoulliSites, SeparatedLabels, assert_no_separation, fit_binary_covariates, predictive_intercept_shift
from sv_pgs.column_space import column_space
from sv_pgs.compute_budget import ComputeBudget
from sv_pgs.config import TraitType
from sv_pgs.device_plan import ShardedDualSource
from sv_pgs.dosage_store import VARIANT_CLASSES, DosageStore
from sv_pgs.draw_laws import ProductMixtureDraws
from sv_pgs.dual_solve import DualGaussian, DualTileSource, StreamedDualSource
from sv_pgs.fast_scoring import ScoringModel
from sv_pgs.host_kernels import one_processor_free
from sv_pgs.gram_space import BandStore, GramBand, far_field_scale, pass_costs, summary_band
from sv_pgs.full_data_fit import EmpiricalBayesFit, FitCertificate, FullDataFit, MixtureStart, binary_fit_bytes, covariate_residual_variance, fit_empirical_bayes, fitted_directions, scoring_models, stage0_lattice, state_digest
from sv_pgs.lag_profiles import certificate_level
from sv_pgs.memory_broker import memory_scope
from sv_pgs.model_acceptance import FIT_FAILED, acceptance
from sv_pgs.genotype_buffers import build_sample_layout
from sv_pgs.genotype_statistics import (
    BLOCK_CAP_STEP, DosageStoreTileSource, GenotypeSufficientStatistics, LdGramStore, ProjectedLdBlock, compute_genotype_statistics,
    largest_block_cap, load_statistics, save_statistics, stage0_block_cap,
)
from sv_pgs.imputation_reliability import checked_log_reliability, standardized_terms
from sv_pgs.annotation_design import (
    LOG_SCALE_ANNOTATIONS, annotation_design, frequency_annotation, smooth_shift_record,
)
from sv_pgs.phase_timer import timing
from sv_pgs.progress import log
from sv_pgs.scale_mixture_ep import Cavity, MixtureHyperparameters, ScaleMixturePrior, density_past_top, extended_lattice, halved_lattice, lattice_check, scale_mixture_prior, transfer_hyperparameters
from sv_pgs.store_block_source import CodeCache, StoreGenotypeBlockSource
from sv_pgs.training_codes import CodeTee, TrainingCodes
from sv_pgs.units import Unit, clean, discard, facts
from sv_pgs.warm_seeds import Seed, start_components

_EPSILON = float(np.finfo(np.float64).eps)


def _move_lattice(
    prior: ScaleMixturePrior, hyperparameters: Sequence[MixtureHyperparameters],
    move: Callable[[ScaleMixturePrior, MixtureHyperparameters], tuple[ScaleMixturePrior, MixtureHyperparameters]],
    transfer: Callable[[ScaleMixturePrior, ScaleMixturePrior, MixtureHyperparameters], MixtureHyperparameters],
) -> tuple[ScaleMixturePrior, list[MixtureHyperparameters]]:
    """Move a group's shared prior once, each other model's own coefficients by ``transfer``, ``move``'s own."""
    moved, first = move(prior, hyperparameters[0])
    return moved, [first, *(transfer(prior, moved, item) for item in hyperparameters[1:])]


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


_FAR_FIELD_KEY = len(("directions", "fit", "scoring"))
"""The far-field scale's draws' seed key: after the cohort's directions' (0), the fit's (1) and the scoring's (2)."""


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


LD_STORE_BYTES_PER_VARIANT_AND_CAP = 2 * np.dtype(np.float32).itemsize
"""Stage 0's LD store per candidate and unit of block cap: each variant's float32 row of its block's Gram and of its
coupling to the block before, each at most the cap wide."""


def _cap_limits(store: DosageStore, candidates: I64Array, training_columns: I64Array, covariate_count: int, budget: ComputeBudget) -> tuple[int, int]:
    """The largest cap the memory allows, and the largest chromosome's candidate count in cap steps (``_block_cap``)."""
    memory_cap = stage0_block_cap(budget, build_sample_layout(training_columns, store.n_samples), covariate_count + 1)
    chromosome_of_row = np.searchsorted(np.asarray(store.chromosome_starts), candidates, side="right") - 1
    largest = int(np.bincount(chromosome_of_row).max())
    return memory_cap, -(-largest // BLOCK_CAP_STEP) * BLOCK_CAP_STEP


def _block_cap(
    store: DosageStore, candidates: I64Array, training_columns: I64Array, covariate_count: int, budget: ComputeBudget, work_dir: Path,
) -> int:
    """The largest cap the memory and the disk allow, no larger than a chromosome's candidate count (in cap steps). Stage
    0's buffers grow with the cap, and the LD store under ``work_dir`` is about candidates x cap x
    LD_STORE_BYTES_PER_VARIANT_AND_CAP bytes. The band is cut from that store and never larger, so the store may take half
    the disk's free space."""
    memory_cap, chromosome_cap = _cap_limits(store, candidates, training_columns, covariate_count, budget)
    free_bytes = shutil.disk_usage(work_dir).free
    try:
        disk_cap = largest_block_cap(free_bytes // 2, lambda cap: int(candidates.shape[0]) * cap * LD_STORE_BYTES_PER_VARIANT_AND_CAP)
    except MemoryError as error:
        raise OSError(f"{work_dir}'s {free_bytes / 1e9:.1f} GB free cannot hold Stage 0's LD store and band for {candidates.shape[0]:,} candidates: {error}") from error
    cap = min(memory_cap, disk_cap, chromosome_cap)
    log(f"stage2 wiring: block cap {cap:,} (memory {memory_cap:,}, disk {disk_cap:,} of {free_bytes / 1e9:.0f} GB free, largest chromosome {chromosome_cap:,} candidates in cap steps)")
    return cap


def _merged_certificate(certificates: Sequence[FitCertificate], groups: Sequence[I64Array]) -> FitCertificate:
    """One certificate over the request's models (one certificate each, in model order), fitted a group at a time:
    per-model terms stacked, whole-fit counts summed over the groups (each model of a group carries its group's, which
    are counted once), refusals joined with their model's index."""
    values = {}
    for field in dataclasses.fields(FitCertificate):
        parts = [getattr(certificate, field.name) for certificate in certificates]
        if field.name == "refusals":
            values[field.name] = tuple(f"model {model}: {reason}" for model, part in enumerate(parts) for reason in part)
        elif isinstance(parts[0], tuple):
            values[field.name] = tuple(entry for part in parts for entry in part)
        elif np.ndim(parts[0]) == 0:
            values[field.name] = sum(int(parts[int(group[0])]) for group in groups)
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
    say nothing about a residual for a genetic model to explain.
    """

    alpha: F64Array
    noise: float
    degrees: int
    explained: bool
    gram_pseudo_inverse: F64Array


def _covariate_least_squares(covariates: F64Array, targets: F64Array) -> _CovariateFit:
    left, singular, right = column_space(covariates)
    inverse = right / singular
    alpha = inverse @ (left.T @ targets)
    residual = targets - covariates @ alpha
    residual_sum = float(residual @ residual)
    degrees = int(targets.shape[0]) - singular.size
    resolution = max(covariates.shape) * _EPSILON * float(np.linalg.norm(targets))
    return _CovariateFit(
        gram_pseudo_inverse=inverse @ inverse.T,
        alpha=alpha,
        noise=residual_sum / degrees if degrees > 0 else np.inf,
        degrees=degrees,
        explained=residual_sum <= resolution * resolution,
    )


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
            shift=np.zeros((1, 0)), omega=np.zeros((1, 0)), weights=np.ones(1), key=(0, 0), draw_count=draw_count,
        ),
        alpha=covariate_fit.alpha,
        trait_type=TraitType.QUANTITATIVE,
        predictive_intercept_shift=0.0,
        # No genetic draw moves the covariates: every draw's conditional mean is alpha, and their covariance is the
        # least squares' own, sigma^2 (C'C)^+.
        covariate_draws=np.repeat(covariate_fit.alpha[:, None], draw_count, axis=1),
        covariate_covariance=covariate_fit.noise * covariate_fit.gram_pseudo_inverse if np.isfinite(covariate_fit.noise) else np.zeros((covariate_fit.alpha.size,) * 2),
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
        outer_criterion_met=np.ones(1, dtype=bool),
        restored_best=np.zeros(1, dtype=bool),
        budget_unresolved=np.zeros(1, dtype=np.int64),
        mixture_components=np.zeros(1, dtype=np.int64),
        mixture_settled=np.zeros(1, dtype=bool),
        state_digest=state_digest([covariate_fit.alpha, np.array([covariate_fit.noise])])[None, :],
        open_stages=np.zeros(1, dtype=np.int64),
        penalty_weights=np.zeros(1, dtype=np.int64),
        never_tried=np.zeros(1, dtype=np.int64),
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
    log(f"stage2 wiring: null binary genetic model ({reason}); the covariates alone, objective {ascent.bound:.6g}")
    base = _null_genetic_model(
        _CovariateFit(alpha=alpha, noise=1.0, degrees=labels.shape[0] - covariates.shape[1], explained=False, gram_pseudo_inverse=covariance),
        draw_count, reason,
    )
    scoring = dataclasses.replace(
        base.scoring, trait_type=TraitType.BINARY, covariate_covariance=covariance,
        predictive_intercept_shift=predictive_intercept_shift(state.mean, state.variance, labels),
    )
    certificate = dataclasses.replace(base.certificate, noise_gain=np.array([ascent.pending]))
    return dataclasses.replace(base, scoring=scoring, noise=1.0, certificate=certificate)


_NO_FIT = (ArithmeticError, np.linalg.LinAlgError, MemoryError)
"""What a model's fit raises where it has no solution or no room: it costs that model alone."""


def _failed_model(trait_type: TraitType, covariate_count: int, draw_count: int, reason: str) -> _ModelFit:
    """The place of a model whose fit failed, so that the request still returns one fit per model: no effect, not even the
    covariates', its outer criterion unmet and ``reason`` as its refusal, by which ``model_acceptance`` knows it. It is saved
    and never scored."""
    log(f"stage2 wiring: {FIT_FAILED}{reason}")
    nothing = np.zeros((covariate_count, covariate_count))
    empty = _null_genetic_model(_CovariateFit(alpha=nothing[0], noise=0.0, degrees=0, explained=False, gram_pseudo_inverse=nothing), draw_count, f"{FIT_FAILED}{reason}")
    return dataclasses.replace(
        empty, scoring=dataclasses.replace(empty.scoring, trait_type=trait_type),
        certificate=dataclasses.replace(empty.certificate, outer_criterion_met=np.zeros(1, dtype=bool)),
    )


def _with_refusal(certificate: FitCertificate, reason: str) -> FitCertificate:
    """One model's ``certificate`` with ``reason`` appended to its refusals, its outer criterion unmet and one more
    unresolved trial."""
    return dataclasses.replace(
        certificate, refusals=(*certificate.refusals, reason),
        outer_criterion_met=np.zeros_like(certificate.outer_criterion_met, dtype=bool),
        unresolved=np.asarray(certificate.unresolved) + 1,
    )


def _model_certificate(certificate: FitCertificate, model: int, joint: str) -> FitCertificate:
    """Model ``model``'s certificate from its group's fit: its own entry of every per-model term, the fit's whole-fit
    counts, and the fit's refusals, each after ``joint``, which names the models fitted together (a refusal's "model k"
    is the k-th of them)."""
    values = {}
    for field in dataclasses.fields(FitCertificate):
        value = getattr(certificate, field.name)
        if field.name == "refusals":
            values[field.name] = tuple(f"{joint}{reason}" for reason in value)
        elif isinstance(value, tuple):
            values[field.name] = (value[model],)
        elif np.ndim(value) == 0:
            values[field.name] = value
        else:
            values[field.name] = np.asarray(value)[model : model + 1]
    return FitCertificate(**values)


def _covering_lattice(lattices: Sequence[tuple[F64Array, float, float]]) -> tuple[F64Array, float, float]:
    """One start lattice for a group's models from each one's (``stage0_lattice``): every one has the spacing
    ``derived_lattice`` sets from the member count and the tolerance, which the group's models share, so the
    lowest-starting one continued at that spacing past the highest end covers each one's nodes. Its floor is the lowest
    (below a model's floor every kernel is flat, so below a lower one too) and its top the highest; the lattice check
    then tests it at each model's fitted state. A single model's lattice is its own."""
    nodes = min((entry[0] for entry in lattices), key=lambda values: float(values[0]))
    spacing = float(nodes[1] - nodes[0])
    beyond = int(np.ceil((max(float(entry[0][-1]) for entry in lattices) - float(nodes[-1])) / spacing))
    return (
        np.concatenate([nodes, nodes[-1] + spacing * np.arange(1, beyond + 1)]),
        min(float(entry[1]) for entry in lattices),
        max(float(entry[2]) for entry in lattices),
    )


class _TargetLd:
    """Stage 0's LD store (``genotype_statistics.LdGramStore``) seen with only some of its targets: each block's
    projected scores are those targets' columns, and everything else is the store's own."""

    def __init__(self, ld: LdGramStore, targets: I64Array) -> None:
        self._ld = ld
        self._targets = targets
        self.target_count = int(targets.shape[0])

    def __getattr__(self, name: str) -> object:
        return getattr(self._ld, name)

    def block(self, block_index: int) -> ProjectedLdBlock:
        block = self._ld.block(block_index)
        return dataclasses.replace(block, projected_score=block.projected_score[:, self._targets])


def _target_view(statistics: GenotypeSufficientStatistics, targets: Sequence[int]) -> GenotypeSufficientStatistics:
    """Stage 0's statistics of a group (``_fit_group``) as those of its targets ``targets`` alone: the targets' own parts
    (C'y, Y'Y and each block's projected scores) selected, every other part, which no target enters, shared."""
    index = np.asarray(targets, dtype=np.int64)
    return dataclasses.replace(
        statistics, covariate_target=statistics.covariate_target[:, index], target_gram=statistics.target_gram[np.ix_(index, index)],
        ld=_TargetLd(statistics.ld, index),
    )


def _quarantine_codes(fit: _ModelFit) -> list[str]:
    """The fatal issues ``model_acceptance.acceptance`` finds in one model's fit: empty where it would be accepted."""
    certificate = fit.certificate
    terms = {
        field.name: np.asarray(getattr(certificate, field.name)) for field in dataclasses.fields(FitCertificate)
        if not isinstance(getattr(certificate, field.name), tuple) and np.ndim(getattr(certificate, field.name)) > 0
    }
    return [issue["code"] for issue in acceptance(terms, certificate.refusals)["issues"] if issue["severity"] == "fatal"]


def stage2_source(
    store: DosageStore, statistics: GenotypeSufficientStatistics, budget: ComputeBudget, workspace_bytes: int, training_columns: I64Array,
    code_cache: CodeCache | None = None, codes: TrainingCodes | None = None,
) -> StreamedDualSource | ShardedDualSource:
    """Stage 2's reads of the store on a model's training samples: sharded by LD block over every CUDA device of the
    budget where it has several (``device_plan.ShardedDualSource``: each block's products on its own device, a read's
    images summed on the first), else streamed on the one device or the host; on a device each block's codes are kept
    as a restart unit where ``code_cache`` names the store (``StoreGenotypeBlockSource._iter_prepared``). A read takes
    its blocks from their restart units where every block has one, else from ``codes``, the training codes Stage 0's
    pass kept (``training_codes``), while they are held, else from the store."""
    if budget.device_kind == "cuda" and len(budget.device_ids) > 1:
        return ShardedDualSource.from_statistics(
            store, statistics, budget, workspace_bytes, sample_indices=training_columns, code_cache=code_cache, codes=codes,
        )
    return StreamedDualSource(StoreGenotypeBlockSource.from_statistics(
        store, statistics, budget, workspace_bytes, sample_indices=training_columns, code_cache=code_cache, codes=codes,
    ))


def _fill_resident(source: StreamedDualSource | ShardedDualSource) -> None:
    """The read that fills the devices' resident genotype codes, made before the fit's first pass and on every device at
    once where Stage 2 is sharded (``ShardedDualSource.fill``; ``StoreGenotypeBlockSource.fill``). Nothing is read on
    the host, which holds none."""
    started = time.perf_counter()
    if source.fill() if isinstance(source, ShardedDualSource) else source.source.fill():
        log(f"stage2 wiring: the resident genotype codes are held on every device, filled in {time.perf_counter() - started:.0f} s")


UNIT_VERSIONS = {"stage0": 1, "farfield": 1, "band": 1}
"""The version of what makes each of a group's units. Raise it in the commit that makes the unit come out otherwise for the same inputs,
and in no other: the facts hold no source code, so a restarted fit would go on from what the old code made. A finished
model's facts hold the package's source instead (``fit_model.fit_identity``)."""


def _stage0(
    store: DosageStore, candidates: I64Array, training_columns: I64Array, covariates: F64Array, targets: F64Array,
    budget: ComputeBudget, work_dir: Path, units: Path, store_key: str,
    tiles: Callable[[], DosageStoreTileSource] | None = None,
) -> Unit:
    """The group's Stage 0 unit in ``units`` (``_fit_group``), made where there is none of these inputs that this machine can
    use. Its facts are the store's content, the candidate records, the training rows, covariates and targets in their order,
    the devices it ran on (their kind, count and compute capabilities; the host's threads on the CPU) and Stage 0's version.
    The block cap it was cut at is recorded and is no fact: a resource choice (``_block_cap``: the memory's, the disk's and the
    largest chromosome's), which a disk that already holds the unit would make smaller at every restart. The unit serves
    wherever this machine's memory and chromosomes allow its cap. ``tiles`` gives the pass's tile source (``_fit_group``'s,
    which keeps their codes), which reads the same tiles."""
    unit = Unit(units / "stage0", facts({
        "store": store_key, "candidates": candidates, "training": training_columns, "covariates": covariates, "targets": targets,
        "devices": repr((budget.device_kind, len(budget.device_ids), budget.device_compute_capabilities,
                         budget.cpu_threads if budget.device_kind == "cpu" else None)),
        "version": UNIT_VERSIONS["stage0"],
    }))
    usable = min(_cap_limits(store, candidates, training_columns, covariates.shape[1], budget))
    record = unit.record()
    if record is None:
        why = unit.changed()
    elif record["values"]["block_cap"] <= usable:
        log(f"stage2 wiring: Stage 0 reused from its restart unit (block cap {record['values']['block_cap']:,})")
        return unit
    else:
        why = f"its unit's block cap {record['values']['block_cap']:,} is above {usable:,}, the most this machine can hold"
    log(f"stage2 wiring: making Stage 0: {why}")
    block_cap = _block_cap(store, candidates, training_columns, covariates.shape[1], budget, work_dir)
    with unit.make(block_cap=int(block_cap)) as folder:
        statistics = compute_genotype_statistics(
            DosageStoreTileSource(store, candidates) if tiles is None else tiles(), training_columns, covariates, targets,
            budget, block_cap, folder / "ld",
        )
        save_statistics(folder, statistics)
        del statistics
    return unit


def _band(ld: LdGramStore, sample_count: int, level: float, kappa: float, units: Path, stage0: str, make: bool) -> BandStore | None:
    """The summary band's unit in ``units`` (``gram_space.summary_band``, written whole), made where there is none and
    ``make`` asks (else None): its facts are the build of the Stage 0 unit it is cut from (whose lag profiles set its extents),
    the samples, the test's level, kappa and the band's version. Only the band route makes one (``_fit_group``). The sample route
    prices a pass over the band laid out in the group's scratch, with only what ``pass_costs`` reads written, and releases it,
    so it neither writes nor mirrors a whole band; a restart lays it out again in seconds from
    the Stage 0 unit."""
    unit = Unit(units / "band", facts({
        "stage0": stage0, "samples": int(sample_count), "level": float(level), "kappa": float(kappa), "version": UNIT_VERSIONS["band"],
    }))
    if unit.record() is not None:
        log("stage2 wiring: summary band reused from its restart unit")
    elif not make:
        return None
    else:
        log(f"stage2 wiring: making the summary band: {unit.changed()}")
        with unit.make() as folder:
            summary_band(ld, sample_count, folder, level, kappa).complete()
    return BandStore(unit.place)


def _mixture_start(starts: Sequence[tuple[F64Array, F64Array]]) -> MixtureStart:
    """Each model's start components (components x members) and their noises, one per model, as a ``MixtureStart``: a
    model with fewer is padded with its last."""
    counts = np.array([components.shape[0] for components, _noises in starts], dtype=np.int64)
    padded = []
    for index in range(int(counts.max())):
        padded.append([(components[min(index, count - 1)], noises[min(index, count - 1)]) for (components, noises), count in zip(starts, counts)])
    return MixtureStart(
        means=tuple(np.column_stack([mean for mean, _noise in models]) for models in padded),
        noises=tuple(np.array([noise for _mean, noise in models]) for models in padded), counts=counts,
    )


def _fit_group(
    store: DosageStore,
    training_columns: I64Array,
    covariates: F64Array,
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
    mode_seeds: Sequence[Sequence[Seed]] | None = None,
    mode_orders: int | None = None,
) -> list[_ModelFit]:
    """One group (``model_groups``) of the request's ``models``, on the sorted store columns ``training_columns``, which its
    covariates (intercept first), targets and ``training`` [n, models] follow: who counts for which model, everybody for a
    quantitative one. A model with no genetic column to fit is the null genetic model.

    On the band route, taken where a pass over the band is the cheaper (``pass_costs``), the band's fit is where the
    samples' starts. A group whose joint fit has no certified start is fitted model by model, and a model whose band
    fit has none, or would be quarantined (``model_acceptance``), again alone from the prior on the samples. A model with
    no fit on any route is quarantined alone. Its refusals say why.

    A binary model's metric moves with its own sites, so each has a fit of its own, as it has alone; they share Stage 0, the codes
    and, as many as the memory holds (``binary_fit_bytes``), the passes over them. Each is saved in its unit of ``kept`` (one per
    model, or none) as soon as it is done, and one that is there already is not fitted again. One whose labels the covariates
    separate has no fit. Stage 0 runs on the sites at the training prevalence p (every weight the same). Its target for a row
    that doesn't count for a model is what the covariates predict there, so that row's residual is zero and the model's scores
    X'(I - H) y are those of its own rows; the records' means, scales and LD are the group's.

    - ``mode_orders``: every mode search is the seeded one, from the modes of ``mode_seeds`` (a sequence per model: saved fits of
      the trait, the same for both arms of a comparison), then the ridge start and that many orders (``full_data_fit._mode_mixture``).
    - ``units``: the folder, by default one in ``work_dir``, of Stage 0, the far-field scale, the band and the codes
      (``sv_pgs.units``), each read again where its facts are the same. A ``store_key`` of None makes them this call's alone. A fit
      stopped while it learns its prior or searches its modes starts both again, so it is the fit it would have been."""
    units = units if units is not None else work_dir / "units"
    store_key = store_key if store_key is not None else uuid.uuid4().hex
    binary = trait_type == TraitType.BINARY
    labels = targets
    sites: list[BernoulliSites | None] = [None] * models.shape[0]
    results: list[_ModelFit | None] = [None] * models.shape[0]
    if binary:
        targets = np.zeros(labels.shape)
        for model in range(models.shape[0]):
            try:
                assert_no_separation(covariates[training[:, model]], labels[training[:, model], model])
            except (SeparatedLabels, ArithmeticError) as error:
                results[model] = _failed_model(trait_type, covariates.shape[1], draw_count, str(error))
            else:
                sites[model] = BernoulliSites.start(labels[:, model], training[:, model])
                targets[:, model] = sites[model].response
    # Before the store is read: what the covariates alone leave, which decides whether there is anything to fit.
    covariate_fits = [_covariate_least_squares(covariates[own], targets[own, model]) for model, own in enumerate(training.T)]
    targets = np.where(training, targets, covariates @ np.column_stack([fit.alpha for fit in covariate_fits]))
    for model, covariate_fit in enumerate(covariate_fits):
        if results[model] is None and covariate_fit.degrees <= 0:
            people = int(np.count_nonzero(training[:, model]))
            results[model] = _failed_model(
                trait_type, covariates.shape[1], draw_count,
                f"{people} training rows against covariates of rank {people - covariate_fit.degrees} leave no residual degrees of freedom, so the noise "
                "variance is not identified",
            )

    def null_model(model: int, reason: str) -> _ModelFit:
        if binary:
            return _null_binary_model(covariates[training[:, model]], labels[training[:, model], model], draw_count, reason)
        log(f"stage2 wiring: null genetic model ({reason}); the covariates alone, noise {covariate_fits[model].noise:.6g}")
        return _null_genetic_model(covariate_fits[model], draw_count, reason)

    # (Never for a binary model: labels the covariates span exactly would separate, which the check refused, as it did where
    # the rows are no more than the covariates.)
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
    # Stage 2's codes, kept from Stage 0's own tiles (``training_codes``) where this job makes Stage 0 (``_stage0`` asks
    # for its tiles): the resident codes and the far field then read nothing from the store.
    training_codes = None

    def tiles() -> DosageStoreTileSource:
        nonlocal training_codes
        try:
            training_codes = TrainingCodes(candidates, training_columns)
        except MemoryError as error:
            log(f"training codes: not kept: {error}")
            return DosageStoreTileSource(store, candidates)
        return CodeTee(store, candidates, training_codes)

    stage0 = _stage0(store, candidates, training_columns, covariates, store_targets, budget, work_dir, units, store_key, tiles)
    statistics = load_statistics(stage0.place)
    block_cap = statistics.boundaries.block_cap
    if np.asarray(statistics.active_rows).shape[0] == 0:
        if training_codes is not None:
            training_codes.release()
        return without_genetic_column("every candidate record is monomorphic on these training rows")
    kept_rows = np.asarray(statistics.active_rows, dtype=np.int64)[np.asarray(statistics.tie_map.kept_indices, dtype=np.int64)]
    # The prior is over every active row: tie members keep their own class and offset (tie_members).
    member_rows = np.asarray(statistics.active_rows, dtype=np.int64)
    codes_per_unit, member_reliability = store.variant_table.codes_per_unit[member_rows], log_reliability[member_rows]
    offsets, log_genotype_variance = standardized_terms(np.asarray(statistics.scales), codes_per_unit, member_reliability)
    classes, class_index = np.unique(store.variant_table.variant_class[member_rows], return_inverse=True)
    class_labels = [VARIANT_CLASSES[int(code)].value for code in classes]
    table = store.variant_table
    # The store's annotations per member and the frequency function; ``fit_empirical_bayes`` nests them on the prior without
    # annotations, so each enters where the evidence rises.
    # The simpler prior (``annotated_prior`` False, the 2 x 2 comparison's) keeps the frequency function and drops the
    # store's annotations.
    member_annotations = {name: np.asarray(values)[member_rows] for name, values in table.annotations.items()} if annotated_prior else {}
    member_annotations.update(frequency_annotation(log_genotype_variance))
    annotations = annotation_design(
        member_annotations,
        table.annotation_legends,
        class_index=class_index.astype(np.int64),
        exclude=RELIABILITY_COLUMNS + IDENTIFIER_COLUMNS,
    )
    log(f"stage2 wiring: {annotations.design.shape[1]} annotation columns in {len(annotations.groups)} groups: {', '.join(annotations.names) or 'none'}")
    # Only the group's rows are in the iterative genotype products and the sample-space buffers, and one that doesn't count for a
    # model has likelihood weight zero in it. Scoring still reads the original full store.
    mask = training[:, genetic].astype(np.float64)
    # A binary model's start is an equal-weight problem (``BernoulliSites.start``), and no effect on the log odds is past ``LARGEST_LOG_ODDS``.
    start_noise = np.array([1.0 / entry.weights.max() for entry in model_sites]) if binary else covariate_residual_variance(store_targets, mask, covariates)
    tolerance = 0.5 / draw_count
    highest = 2.0 * float(np.log(LARGEST_LOG_ODDS)) if binary else np.inf
    lattices = [stage0_lattice(statistics, target, float(start_noise[target]), offsets, tolerance, highest, int(mask[:, target].sum())) for target in range(count)]

    def start_prior(columns: Sequence[int]) -> ScaleMixturePrior:
        """The prior on one start lattice for the models ``columns`` (positions in ``genetic``)."""
        nodes, floor, top = _covering_lattice([lattices[column] for column in columns])
        return scale_mixture_prior(
            class_index=class_index.astype(np.int64),
            log_variance_offset=offsets,
            annotation_design=annotations.design,
            annotation_groups=annotations.groups,
            nodes=nodes,
            floor=floor,
            top=top,
        )

    # A binary model's is its own: no other model's data move its lattice.
    prior = None if binary else start_prior(range(count))
    # The block source's read workspace and the fit's dense per-block jobs are live together: each gets half.
    share = budget.working_bytes // 2
    source = stage2_source(store, statistics, budget, share, training_columns, CodeCache(units / "codes", store_key), training_codes)
    # The devices' resident codes filled now, from their restart units or Stage 0's kept codes where there are: the
    # fit's first pass, the band's pass costs among them, is then a device pass.
    _fill_resident(source)
    # Timing may select a band accelerator, never a different likelihood. Every route
    # retains DualGaussian and recomputes the omitted fields from the full sample operator.
    band = None
    kappa = 1.0
    if not binary:
        started = time.perf_counter()
        # kappa first, on Stage 0's blocks (pairs beyond a block's neighbours): the extent test reads each block's LD
        # against kappa / n, and the band's far field is scaled by it.
        ld = statistics.ld
        stage0_starts = np.asarray(ld.block_boundaries, dtype=np.int64)
        stage0_linked = np.array([ld.has_adjacent(block + 1) for block in range(ld.block_count - 1)], dtype=bool)
        far_field = Unit(units / "farfield", facts({
            "stage0": stage0.build, "store": store_key, "training": training_columns, "covariates": covariates, "draws": int(draw_count),
            "seed": str(_seed(seed, _FAR_FIELD_KEY)), "version": UNIT_VERSIONS["farfield"],
        }))
        if far_field.record() is None:
            log(f"stage2 wiring: measuring the far field: {far_field.changed()}")
            measured = far_field_scale(
                store, training_columns, covariates, statistics, stage0_starts, stage0_linked, draw_count, _seed(seed, _FAR_FIELD_KEY),
                codes=training_codes,
            )
            with far_field.make() as folder:
                (folder / "scale.json").write_text(json.dumps(list(measured)), encoding="utf-8")
        else:
            log("stage2 wiring: far field: reused its restart unit")
        kappa, kappa_error, pairs = json.loads((far_field.place / "scale.json").read_text(encoding="utf-8"))
        log(f"stage2 wiring: far field: mean r^2 n' = {kappa:.4g} +- {kappa_error:.2g} over {pairs:,} pairs beyond Stage 0's neighbouring blocks (chance alone: 1)")
    if not binary:
        # The band route's band is read from its restart unit where an earlier run made one; otherwise it is laid out from Stage 0's lag profiles in the group's scratch with only what
        # pass_costs reads written, and made whole, as its restart unit, only where the band route wins.
        band_store = _band(ld, statistics.sample_count, certificate_level(draw_count), kappa, units, stage0.build, make=False)
        laid_out = band_store is None
        if band_store is None:
            band_store = summary_band(ld, statistics.sample_count, work_dir / "band", certificate_level(draw_count), kappa)
        band = GramBand(statistics, share, store=band_store)
        band.far_scale = kappa
        sample_seconds, gram_seconds = pass_costs(band, source, source.array_module)
        log(
            f"stage2 wiring: a pass costs {sample_seconds:.3g} s over the samples and {gram_seconds:.3g} s over the summary band "
            f"({band.group_count:,} columns, {band.block_count:,} parts, band {band.band_width:,}; built in {time.perf_counter() - started:.0f} s): "
            f"{'band-accelerated full-data' if gram_seconds < sample_seconds else 'full-data'} route"
        )
        if not gram_seconds < sample_seconds:
            band.release()
            band = None
        elif laid_out:
            band.release()
            band_store = _band(ld, statistics.sample_count, certificate_level(draw_count), kappa, units, stage0.build, make=True)
            discard(work_dir / "band")
            band = GramBand(statistics, share, store=band_store)
            band.far_scale = kappa
    # One for all fits of these training rows, whatever their models and lattices.
    directions = fitted_directions(source, covariates, statistics, _seed(seed, 0))
    everyone = list(range(count))
    missing = [column for column in everyone if not kept or kept[genetic[column]].record() is None]
    # The binary models fitted side by side, and the bytes each fit works in: half of its part of the memory. On a device one
    # at a time: its memory isn't in ``binary_fit_bytes``.
    seats, room = 1, share
    if binary and source.array_module is np:
        components = 2 + (draw_count if mode_orders is None else mode_orders)
        held = binary_fit_bytes(member_rows.shape[0], statistics.sample_count, covariates.shape[1], components)
        seats = max(1, min(len(missing), share // (2 * held)))
        room = share if seats == 1 else share // (2 * seats)
    # The columns of Stage 0 (positions in ``genetic``) whose fits ran on the band route, and the notes each column's
    # fit was given.
    banded: set[int] = set()
    noted: dict[int, tuple[str, ...]] = {}

    def fitted(columns: list[int], on_band: bool, notes: tuple[str, ...], source: DualTileSource = source) -> None:
        """The models ``columns`` (positions in ``genetic``) fitted together on one dual Gaussian of ``source`` with a column each, on
        the band route where ``on_band``, each with ``notes`` (why it is fitted apart from its group, or on the samples)
        among its refusals; raises ``FloatingPointError`` where the fit has no certified start."""
        view = statistics if len(columns) == count else _target_view(statistics, columns)
        fit_band = None
        if on_band:
            fit_band = band if len(columns) == count else GramBand(view, share, store=band_store)
            fit_band.far_scale = kappa
        fit_sites = [model_sites[column] for column in columns]
        gaussian = DualGaussian(
            source=source,
            training=mask[:, columns],
            targets=store_targets[:, columns],
            covariates=covariates,
            # A binary model's metric at its start sites: equal weights on the training rows, at unit noise.
            sample_weights=np.column_stack([entry.weights for entry in fit_sites]) if binary else None,
        )
        modes = {}
        if mode_orders is not None and not binary:
            records, scales = int(np.asarray(table.variant_class).shape[0]), np.asarray(statistics.scales, dtype=np.float64)
            mapped = [
                start_components(() if mode_seeds is None else mode_seeds[genetic[column]], member_rows, scales, records, draw_count) for column in columns
            ]
            if all(components.shape[0] > 0 for components, _noises in mapped):
                modes["mixture_start"] = _mixture_start(mapped)
            else:
                log(f"stage2 wiring: {sum(components.shape[0] == 0 for components, _noises in mapped)} of the group's models have no mode start: the seeded search runs from the ridge start and its orders alone")
        # The seconds of each ``finish``.
        closing: list[float] = []
        # A refusal of the joint fit names the models fitted together; its "model k" is the k-th of them.
        joint = f"joint fit of models {', '.join(str(int(models[genetic[column]])) for column in columns)}: " if len(columns) > 1 else ""

        def finish(fit: FullDataFit, fitted_prior: ScaleMixturePrior, finished: Sequence[int], open_checks: dict[int, str]) -> None:
            """The models ``finished`` from ``fit`` on ``fitted_prior``'s lattice: their scoring models, noise,
            hyperparameters, certificates (with the lattice check each one's fit left open) and prior digest."""
            started = time.perf_counter()
            scoring = scoring_models(fit, fitted_prior, view, [trait_type] * len(columns), draw_count, seed=_seed(seed, 2))
            digest = _prior_schema_digest(
                nodes=fitted_prior.log_variance_grid, floor=np.array([fitted_prior.kernel_floor]), top=np.array([fitted_prior.kernel_top]),
                class_index=class_index.astype(np.int64), offsets=offsets, rows=member_rows, annotations=annotations.design,
                annotation_names=annotations.names, codes_per_unit=codes_per_unit, log_reliability=member_reliability,
            )
            for model in finished:
                certificate = _model_certificate(fit.certificate, model, joint)
                certificate = dataclasses.replace(certificate, refusals=(*certificate.refusals, *notes))
                if model in open_checks:
                    certificate = _with_refusal(certificate, open_checks[model])
                    log(f"stage2 wiring: model {int(models[genetic[columns[model]]])}: {open_checks[model]}")
                results[genetic[columns[model]]] = _ModelFit(
                    scoring=scoring[model], noise=float(np.asarray(fit.noise_variance)[model]), hyperparameters=fit.hyperparameters[model],
                    certificate=certificate, prior_digest=digest,
                )
                # The learned length curve, the prior's answer to how a structural variant's effect variance grows
                # with its length.
                for name in LOG_SCALE_ANNOTATIONS:
                    record = smooth_shift_record(
                        fitted_prior.scale_design, fitted_prior.annotation_groups,
                        np.asarray(fit.hyperparameters[model].coefficients)[fitted_prior.coefficient_size - fitted_prior.scale_size :], name,
                        class_index, member_annotations[name], class_labels,
                    ) if name in member_annotations else ""
                    if record:
                        log(f"stage2 wiring: model {int(models[genetic[columns[model]]])}: {name}'s shift of the log prior variance by decade, per class (mean zero within a class): {record}")
            closing.append(time.perf_counter() - started)

        def solve(fit_prior: ScaleMixturePrior, on_band: bool, **start) -> EmpiricalBayesFit:
            problem = dict(
                gaussian=gaussian, statistics=view, prior=fit_prior, draw_count=draw_count, working_bytes=room, seed=_seed(seed, 1),
                sites=fit_sites, band=None, directions=directions, mode_orders=mode_orders,
            )
            if on_band:
                # The band's far-field stopping estimate can miss a slowly converging direction (a grouped fixture's band
                # fit reported convergence with held-out scores that correlated 0.951 with the sample route's), so its fit
                # is only where the sample route's starts.
                fit = fit_empirical_bayes(**(problem | {"band": fit_band} | start))
                if not np.any(fit.certified):
                    # Nothing to go on from: the gate has each model fitted again alone, from the prior on the samples.
                    return fit
                start = start | fit.continuation()
                del fit
                fit_band.release()
                gc.collect()
            return fit_empirical_bayes(**(problem | start))

        # The quadrature at the fitted state (``scale_mixture_ep.lattice_check``): the start lattice is
        # derived from the start's single-variant likelihoods only. Each model whose check passes has its modes searched
        # there and is finished; where any model's fitted normalizers or moments move on the refined or the extended lattice, the
        # models are fitted again on the lattice moved for them, and those are checked there.
        fit_prior = start_prior(columns) if binary else prior
        try:
            fit = solve(fit_prior, on_band, **modes)
            pending = list(range(len(columns)))
            while pending:
                # Completed solver closures can form cycles holding large NumPy buffers. Their byte size does not
                # trigger Python's allocation-count GC threshold; release unreachable states before a larger lattice.
                gc.collect()
                checks = {model: lattice_check(
                    fit_prior, fit.hyperparameters[model], Cavity(precision=fit.cavity_precision[:, model], shift=fit.cavity_shift[:, model]), room, draw_count, highest,
                ) for model in pending}
                for model, check in checks.items():
                    log(f"stage2 wiring: lattice check of model {int(models[genetic[columns[model]]])} on {fit_prior.grid_size} nodes: {check.record()}")
                moving = [model for model in pending if checks[model].refine or checks[model].extend]
                passed = [model for model in pending if model not in moving]
                if passed:
                    finish(fit.search(passed), fit_prior, passed, {})
                if not moving:
                    break
                moved, moved_hyperparameters = fit_prior, list(fit.hyperparameters)
                if any(checks[model].extend for model in moving):
                    moved, moved_hyperparameters = _move_lattice(moved, moved_hyperparameters, extended_lattice, density_past_top)
                if any(checks[model].refine for model in moving):
                    moved, moved_hyperparameters = _move_lattice(moved, moved_hyperparameters, halved_lattice, transfer_hyperparameters)
                try:
                    # Continued from the fit on the checked lattice, its hyperparameters carried to the moved one, where a
                    # penalty weight is another weight: nothing has tried it yet.
                    courses = [dataclasses.replace(course, tried=set(), refused=set()) for course in fit.courses]
                    refit = solve(moved, False, **(modes | fit.continuation() | {"starts": moved_hyperparameters, "courses": courses}))
                except (FloatingPointError, np.linalg.LinAlgError, MemoryError) as error:
                    # No fit on the moved lattice, or no room for one beside the fit it continues: these models keep the
                    # fit they have, and each certificate says the quadrature check that fit failed was never resolved, so
                    # the artifact never reads as a passed check.
                    finish(fit.search(moving), fit_prior, moving, {
                        model: f"lattice check unresolved ({checks[model].record()}): the fit on {fit_prior.grid_size} nodes stands; the refit on {moved.grid_size} nodes failed: {error}"
                        for model in moving
                    })
                    break
                # An uncertified refit keeps the fit it continued, whether or not that fit certified. Rechecking
                # both uncertified walks doubled the lattice repeatedly [real: 138 -> 275 -> 549 nodes].
                kept = [model for model in moving if not refit.certified[model]]
                if kept:
                    finish(fit.search(kept), fit_prior, kept, {
                        model: f"lattice check unresolved ({checks[model].record()}): the refit on {moved.grid_size} nodes did not meet its outer criterion; the fit on {fit_prior.grid_size} nodes stands"
                        + ("" if fit.certified[model] else ", uncertified as well, and the lattice is not moved again")
                        for model in kept
                    })
                pending = [model for model in moving if model not in kept]
                fit_prior, fit = moved, refit
        finally:
            if fit_band is not None and fit_band is not band:
                fit_band.release()
        timing("closing", sum(closing), models=len(columns), products=gaussian.count.passes)
        if on_band:
            banded.update(columns)
        noted.update({column: notes for column in columns})

    def alone(column: int, routes: Sequence[bool], notes: tuple[str, ...], source: DualTileSource = source) -> None:
        """Model ``column`` fitted by itself, on the band's route (True) or the samples', whichever of ``routes`` first has a
        certified start. With none, or no room for it, its fit failed, and the group's other models keep theirs."""
        model = genetic[column]
        for on_band in routes:
            # What an attempt that ran out of memory held can be in cycles.
            gc.collect()
            try:
                return fitted([column], on_band, notes, source)
            except _NO_FIT as error:
                log(f"stage2 wiring: model {int(models[model])}: its fit alone on the {'band' if on_band else 'sample'} route has no certified start ({error})")
                notes = (*notes, (
                    f"alone on the band route it had no certified start either, so it was fitted on the sample route: {error}" if on_band
                    else f"alone on the sample route it had no certified start: {error}"
                ))
        results[model] = _failed_model(trait_type, covariates.shape[1], draw_count, "; ".join(notes))

    routes = [False] if band is None else [True, False]
    if binary:
        for column in set(everyone) - set(missing):
            results[genetic[column]] = load_fit(kept[genetic[column]].place)

        def fit_one(column: int, seat: DualTileSource) -> None:
            alone(column, routes, (), seat)
            if kept:
                _keep(kept[genetic[column]], results[genetic[column]])

        log(f"stage2 wiring: {len(missing)} binary models to fit, {seats} side by side")
        side_by_side(source, missing, seats, fit_one)
    else:
        try:
            fitted(everyone, routes[0], ())
        except _NO_FIT as error:
            if band is not None:
                # Nothing after this reads the group's band (a model's own band-route fit has its own band, and the gate's
                # refits run on the samples): its cache goes before the models' fits build theirs.
                band.release()
            if count == 1:
                note = f"the {'sample' if band is None else 'band'} route's fit had no certified start{'' if band is None else ', so it was fitted on the sample route'}: {error}"
                routes = routes[1:]
            else:
                note = f"the joint fit of models {', '.join(str(int(models[model])) for model in genetic)} had no certified start, so each was fitted on its own: {error}"
            log(f"stage2 wiring: {note}")
            for column in everyone:
                alone(column, routes, (note,))
    if band is not None:
        # The band route answers for a fit only where the release gate would accept it: a model it would quarantine is
        # fitted again alone on the sample route, the reference route both compute.
        band.release()
        for column in sorted(banded):
            codes = _quarantine_codes(results[genetic[column]])
            if codes:
                log(f"stage2 wiring: model {int(models[genetic[column]])}: its band-route fit would be quarantined ({', '.join(codes)}); fitted again alone on the sample route")
                try:
                    fitted([column], False, (*noted[column], f"the band route's fit would be quarantined ({', '.join(codes)}), so it was fitted again alone on the sample route"))
                except _NO_FIT as error:
                    # No sample-route fit either: the band-route fit stands, its fatal terms still quarantine this model
                    # alone, its refusals say the refit failed, and the group's other models keep their fits.
                    kept = results[genetic[column]]
                    log(f"stage2 wiring: model {int(models[genetic[column]])}: its sample-route refit has no certified start either ({error}); its band-route fit stands")
                    results[genetic[column]] = dataclasses.replace(kept, certificate=dataclasses.replace(kept.certificate, refusals=(
                        *kept.certificate.refusals,
                        f"the band route's fit would be quarantined ({', '.join(codes)}) and its sample-route refit had no certified start, so it stands: {error}",
                    )))
    if training_codes is not None:
        # Held to here: a device's resident set that a later peak evicts is filled again from its restart units or
        # from them, not from the store.
        training_codes.release()
    log(f"stage2 wiring: {kept_rows.shape[0]:,} reduced columns in {statistics.ld.block_count} blocks (cap {block_cap}), {training_columns.shape[0]:,} training samples, {count} models")
    return [result for result in results if result is not None]


def _keep(unit: Unit, fit: _ModelFit) -> None:
    with unit.make() as folder:
        save_fit(folder, fit)


def model_groups(covariate_columns: BoolArray, targets: F64Array, training: BoolArray, trait_types: Sequence[TraitType]) -> list[I64Array]:
    """The request's models as the groups with one Stage 0 (``_fit_group``), each in model order and the groups in the
    order of their first models: the models whose adjusted covariates and trait type are the same and, for quantitative ones, whose
    training rows are. Stage 0's Grams and band, the candidates and the prior's schema read the rows, the covariates and the
    records, never a target, so these models share them.
    A binary model's likelihood has a weight for every row, zero for one that doesn't count for it. A row without a target
    (NaN) only doesn't count: the model's group may train on it. One with a target that the model doesn't train on is held out:
    nothing of it is read for the model, so no model of its group trains on it."""
    kinds: dict[tuple, list[tuple[list[int], BoolArray, BoolArray]]] = {}
    for model, trait_type in enumerate(trait_types):
        trained = np.array(training[:, model], dtype=bool)
        held_out = np.isfinite(targets[:, model]) & ~trained
        kind = kinds.setdefault((
            np.asarray(covariate_columns[model], dtype=bool).tobytes(), trait_type, trained.tobytes() if trait_type == TraitType.QUANTITATIVE else b"",
        ), [])
        for models, group_trained, group_held_out in kind:
            if not (np.any(trained & group_held_out) or np.any(held_out & group_trained)):
                models.append(model)
                group_trained |= trained
                group_held_out |= held_out
                break
        else:
            kind.append(([model], trained, held_out))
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
) -> FittedModels:
    """Every model of ``fit_model.fit``, a group at a time (``_fit_group``, which says what the options do).

    Each finished model is a unit (``sv_pgs.units``) of its own, models/<model>/ in the folder ``restart`` (by default one in
    ``work_dir``), whose facts are ``identity`` (``fit_model.fit_identity``: the store's digest among them); without
    an ``identity`` none is kept. A group is taken up again unless every one of its models is there, with the request's ``seed``
    as every group is, so a rerun fits it the same way and a model's start and search orders are those it has alone: quantitative
    models, fitted together, all again, and of binary ones those that are missing. A group's other units (Stage 0, the band and its
    codes) are in ``restart``/model<first> and go once its models are kept."""
    if any(trait_type not in (TraitType.QUANTITATIVE, TraitType.BINARY) for trait_type in trait_types):
        raise ValueError(f"unknown trait types in {list(trait_types)}")
    # Stage 0 runs a buffer on every device, and Stage 2's reads are sharded over them by LD block (``stage2_source``).
    stage2_devices = f"CUDA devices {', '.join(str(device) for device in budget.device_ids)}" if budget.device_kind == "cuda" else "the CPU"
    log(f"stage2 wiring: Stage 0 and Stage 2's reads run on {stage2_devices}")
    if THREADS_STARTED_TOO_EARLY and budget.device_kind != "cuda":
        log("this fit may be many times slower beside other programs: Numba's threads were running before sv_pgs was imported, and compute "
            "while they wait for each other. Restart the session and import sv_pgs before anything runs on Numba's threads")
    restart = restart if restart is not None else Path(work_dir) / "restart"
    clean(restart)
    log_reliability = store_log_reliability(store, log_variance_offset)
    groups = model_groups(covariate_columns, targets, training, trait_types)
    log(f"stage2 wiring: {training.shape[1]} models in {len(groups)} groups (``model_groups``)")
    fits: list[_ModelFit | None] = [None] * training.shape[1]
    for index, group in enumerate(groups):
        first = int(group[0])
        rows = np.flatnonzero(training[:, group].any(axis=1))
        order = np.argsort(store_columns[rows], kind="stable")
        rows = rows[order]
        adjusted = np.asarray(covariate_columns[first], dtype=bool)
        label = ", ".join(str(int(model)) for model in group)
        group_dir = Path(work_dir) / f"model{first}"
        units = restart / group_dir.name
        kept = [Unit(restart / "models" / str(int(model)), identity) for model in group] if identity is not None else []
        missing = [unit for unit in kept if unit.record() is None]
        if kept and not missing:
            group_fits = [load_fit(unit.place) for unit in kept]
            log(f"stage2 wiring: resumed completed models {label}")
        else:
            # Incomplete scratch is disposable; completed models live outside this directory.
            if group_dir.exists():
                discard(group_dir)
            group_dir.mkdir(parents=True)
            log(f"stage2 wiring: group {index + 1} of {len(groups)}: models {label} on {rows.shape[0]:,} training rows")
            if missing:
                log(f"stage2 wiring: fitting model {missing[0].place.name}: {missing[0].changed()}")
            started = time.perf_counter()
            group_covariates = np.asarray(covariates[rows][:, adjusted], dtype=np.float64)
            group_targets = np.where(training[np.ix_(rows, group)], targets[np.ix_(rows, group)], 0.0)
            # One ledger per group's fit: its host leases and every device allocation.
            try:
                with memory_scope(budget):
                    group_fits = _fit_group(
                        store,
                        np.asarray(store_columns[rows], dtype=np.int64),
                        group_covariates,
                        group_targets,
                        log_reliability,
                        budget,
                        group_dir,
                        # The same for every group: no model's random numbers depend on who is fitted beside it.
                        seed,
                        draw_count,
                        group,
                        np.asarray(training[np.ix_(rows, group)], dtype=bool),
                        trait_types[first],
                        annotated_prior,
                        units,
                        None if identity is None else identity["store"],
                        kept,
                        **({} if mode_orders is None else {
                            "mode_seeds": None if mode_seeds is None else [mode_seeds[int(model)] for model in group], "mode_orders": mode_orders,
                        }),
                    )
            except _NO_FIT as error:
                # It costs its models, not the request: each is kept as failed like any finished one, and every other group is fitted.
                group_fits = [_failed_model(trait_types[first], group_covariates.shape[1], draw_count, str(error)) for _model in group]
            elapsed = time.perf_counter() - started
            for unit, fit in zip(kept, group_fits):
                if trait_types[first] == TraitType.QUANTITATIVE or unit.record() is None:
                    _keep(unit, fit)
            log(f"stage2 wiring: completed models {label} in {elapsed:.3f} seconds")
        # The group's Stage 0 LD blocks and band (its projected Grams, O(p x block cap) bytes on disk) are read by no
        # restart now that its models are kept, by no later group and not by scoring, which the fit already ran: each is
        # removed as its group ends, so the disk never holds more than one group's.
        for folder in (units, group_dir):
            if folder.exists():
                discard(folder)
        for model, fit in zip(group.tolist(), group_fits):
            alpha = np.zeros(adjusted.shape[0])
            alpha[adjusted] = fit.scoring.alpha
            covariate_draws = np.zeros((adjusted.size, fit.scoring.draw_count))
            covariate_draws[adjusted] = fit.scoring.covariate_draws
            covariate_covariance = np.zeros((adjusted.size, adjusted.size))
            covariate_covariance[np.ix_(adjusted, adjusted)] = fit.scoring.covariate_covariance
            fits[model] = dataclasses.replace(
                fit, scoring=dataclasses.replace(fit.scoring, alpha=alpha, covariate_draws=covariate_draws, covariate_covariance=covariate_covariance),
            )
    finished = [fit for fit in fits if fit is not None]
    return FittedModels(
        scoring=[fit.scoring for fit in finished],
        noise_variance=np.array([fit.noise for fit in finished]),
        hyperparameters=tuple(fit.hyperparameters for fit in finished),
        certificate=_merged_certificate(
            [fit.certificate for fit in finished],
            # Each binary model's fit is its own, and so are its counts.
            [part for group in groups for part in (np.split(group, group.size) if trait_types[int(group[0])] == TraitType.BINARY else [group])],
        ),
        prior_digests=tuple(fit.prior_digest for fit in finished),
    )
