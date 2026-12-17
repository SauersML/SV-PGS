"""Store -> fitted models: Stage 0, the prior and the fit, once per group of models.

Models that train on the same rows with the same covariates and likelihood are one group (``model_groups``): they share Stage
0's Grams, the LD blocks, the prior's schema, the start lattice and every pass over the genotypes. Each keeps its own
hyperparameters, noise, lattice check and certificate. A binary model is a group of its own, whose reported noise is its
sites' known unit noise.

A timed pass chooses between the band and the samples (``pass_costs``); a fit begun on the band ends on the samples."""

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

from sv_pgs._typing import BoolArray, F64Array, I64Array, NDArray
from sv_pgs.content_identity import named_digest
from sv_pgs.saved_fit import load_fit, save_fit
from sv_pgs.binary_likelihood import BernoulliSites, assert_no_separation, fit_binary_covariates, predictive_intercept_shift
from sv_pgs.column_space import column_space
from sv_pgs.compute_budget import ComputeBudget
from sv_pgs.config import TraitType
from sv_pgs.device_plan import ShardedDualSource
from sv_pgs.dosage_store import VARIANT_CLASSES, DosageStore
from sv_pgs.draw_laws import ProductMixtureDraws
from sv_pgs.dual_solve import DualGaussian, StreamedDualSource
from sv_pgs.fast_scoring import ScoringModel
from sv_pgs.host_kernels import one_processor_free
from sv_pgs.gram_space import BandStore, GramBand, far_field_scale, pass_costs, summary_band
from sv_pgs.full_data_fit import EmpiricalBayesFit, FitCertificate, FullDataFit, MixtureStart, covariate_residual_variance, fit_empirical_bayes, scoring_models, stage0_lattice, state_digest
from sv_pgs.lag_profiles import certificate_level
from sv_pgs.memory_broker import memory_scope
from sv_pgs.model_acceptance import acceptance
from sv_pgs.genotype_buffers import build_sample_layout
from sv_pgs.genotype_statistics import (
    BLOCK_CAP_STEP, DosageStoreTileSource, GenotypeSufficientStatistics, LdGramStore, ProjectedLdBlock, compute_genotype_statistics,
    largest_block_cap, load_statistics, save_statistics, stage0_block_cap,
)
from sv_pgs.imputation_reliability import checked_log_reliability, standardized_terms
from sv_pgs.annotation_design import (
    LOG_SCALE_ANNOTATIONS, AnnotationDesign, annotation_design, frequency_annotation, smooth_shift_record,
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


_FAR_FIELD_KEY = len(("dual solver", "fit", "scoring"))
"""The far-field scale's draws' seed key: after the dual solver's (0), the fit's (1) and the scoring's (2)."""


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
    """The store rows Stage 0 reads: every record with signal, none left out for being rare. Where the training samples are all
    of the store's, its own code sums already tell which records are monomorphic."""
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
    """The largest block cap the memory and the disk allow, at most a chromosome's candidate count: Stage 0's buffers grow with
    it, and the LD store takes about candidates x cap x LD_STORE_BYTES_PER_VARIANT_AND_CAP bytes, at most half the free disk,
    as the band is cut from it."""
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
    """The prior's schema, without which saved coefficients name no density (``artifact.Provenance``): its lattice, its rows in
    the store with their classes, offsets, encoding scales and log reliabilities, and the annotation design. Empty arrays for
    a model without a prior."""
    return named_digest({
        "nodes": nodes, "floor": floor, "top": top, "class_index": class_index, "offsets": offsets, "rows": rows,
        "annotations": np.zeros((0, 0)) if annotations is None else annotations,
        "annotation_names": np.array(list(annotation_names), dtype=str),
        **({} if codes_per_unit is None else {"codes_per_unit": codes_per_unit}),
        **({} if log_reliability is None else {"log_reliability": log_reliability}),
    })


@dataclass(frozen=True)
class _CovariateFit:
    """The covariates' own least squares on one model's training rows: ``degrees`` is n - rank(C), ``noise`` the residual sum of
    squares over it, and ``explained`` whether the residual is zero to max(n, k) eps ||y||, which leaves nothing for a
    genetic model."""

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
    """The covariates alone, for a training set without a genetic column to fit: every reliability zero, every candidate
    monomorphic, or the targets explained by the covariates (``reason``). Nothing is searched, so every certificate term is
    0."""
    log(f"stage2 wiring: null genetic model ({reason}); the covariates alone, noise {covariate_fit.noise:.6g}")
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
    """The covariates alone for a binary training set (``binary_likelihood.fit_binary_covariates``), its intercept shift
    calibrated to the training prevalence. The certificate is the null genetic model's, with the sites' remaining gain."""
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


def _failed_group(covariates: F64Array, targets: F64Array, trait_type: TraitType, draw_count: int, reason: str) -> list[_ModelFit]:
    """A group whose fit raised (no certified fixed point on any route): each model as its covariates alone (the null
    genetic model's form, so the request still returns one fit per model), with ``reason`` among its refusals and its
    outer criterion unmet, which ``model_acceptance`` quarantines: it is saved, never scored or reported."""
    log(f"stage2 wiring: {reason}; each model is quarantined")
    fits = []
    for model in range(targets.shape[1]):
        if trait_type == TraitType.BINARY:
            null = _null_binary_model(covariates, targets[:, model], draw_count, reason)
        else:
            null = _null_genetic_model(_covariate_least_squares(covariates, targets[:, model]), draw_count, reason)
        fits.append(dataclasses.replace(null, certificate=_with_refusal(null.certificate, reason)))
    return fits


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
    """One start lattice that covers each of a group's models' (``stage0_lattice``): they share the spacing, so it runs from the
    lowest start past the highest end, with the lowest floor and the highest top."""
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
    """Stage 2's reads of the store on a group's training samples: sharded by LD block over the budget's CUDA devices where it
    has several (``device_plan.ShardedDualSource``), else streamed on one device or the host. A block comes from its restart
    unit where all have one (``code_cache``), else from Stage 0's kept training codes (``codes``), else from the store."""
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
    """The group's Stage 0 unit in ``units``, made where this machine can use none of these inputs. Its facts are the store's
    content, the candidates, the training rows, covariates and targets, the devices and Stage 0's version. The block cap is
    recorded but no fact: it is a resource choice, which a disk that already holds the unit would make smaller at every
    restart."""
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
    """The summary band's unit in ``units`` (``gram_space.summary_band``), made where there is none and ``make`` asks, else
    None. Only the band route writes one; the sample route prices a pass over a band that is only laid out, in seconds."""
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


@dataclass(frozen=True)
class _PriorRecords:
    """The records a group's prior is over, every active store row, and what it reads of them: tie members keep their own class and
    offset (``tie_members``)."""

    rows: I64Array
    codes_per_unit: NDArray
    log_reliability: F64Array
    offsets: F64Array
    class_index: I64Array
    class_labels: list[str]
    annotations: Mapping[str, NDArray]
    design: AnnotationDesign

    def prior(self, nodes: F64Array, floor: float, top: float) -> ScaleMixturePrior:
        return scale_mixture_prior(
            class_index=self.class_index, log_variance_offset=self.offsets, annotation_design=self.design.design,
            annotation_groups=self.design.groups, nodes=nodes, floor=floor, top=top,
        )

    def digest(self, prior: ScaleMixturePrior) -> str:
        return _prior_schema_digest(
            nodes=prior.log_variance_grid, floor=np.array([prior.kernel_floor]), top=np.array([prior.kernel_top]), class_index=self.class_index,
            offsets=self.offsets, rows=self.rows, annotations=self.design.design, annotation_names=self.design.names,
            codes_per_unit=self.codes_per_unit, log_reliability=self.log_reliability,
        )

    def log_length_curves(self, number: int, prior: ScaleMixturePrior, coefficients: F64Array) -> None:
        """Log model ``number``'s learned curves: how a structural variant's effect variance changes with its length."""
        shifts = np.asarray(coefficients)[prior.coefficient_size - prior.scale_size :]
        for name in LOG_SCALE_ANNOTATIONS:
            record = smooth_shift_record(
                prior.scale_design, prior.annotation_groups, shifts, name, self.class_index, self.annotations[name], self.class_labels,
            ) if name in self.annotations else ""
            if record:
                log(f"stage2 wiring: model {number}: {name}'s shift of the log prior variance by decade, per class (mean zero within a class): {record}")


def _prior_records(store: DosageStore, statistics: GenotypeSufficientStatistics, log_reliability: F64Array, annotated_prior: bool) -> _PriorRecords:
    """The store's annotations per member and the frequency function, nested on the prior without annotations. ``annotated_prior``
    False keeps the frequency function alone."""
    table = store.variant_table
    rows = np.asarray(statistics.active_rows, dtype=np.int64)
    codes_per_unit, reliability = table.codes_per_unit[rows], log_reliability[rows]
    offsets, log_genotype_variance = standardized_terms(np.asarray(statistics.scales), codes_per_unit, reliability)
    classes, class_index = np.unique(table.variant_class[rows], return_inverse=True)
    class_index = class_index.astype(np.int64)
    annotations = {name: np.asarray(values)[rows] for name, values in table.annotations.items()} if annotated_prior else {}
    annotations.update(frequency_annotation(log_genotype_variance))
    design = annotation_design(annotations, table.annotation_legends, class_index=class_index, exclude=RELIABILITY_COLUMNS + IDENTIFIER_COLUMNS)
    log(f"stage2 wiring: {design.design.shape[1]} annotation columns in {len(design.groups)} groups: {', '.join(design.names) or 'none'}")
    return _PriorRecords(
        rows=rows, codes_per_unit=codes_per_unit, log_reliability=reliability, offsets=offsets, class_index=class_index,
        class_labels=[VARIANT_CLASSES[int(code)].value for code in classes], annotations=annotations, design=design,
    )


def _far_field(
    store: DosageStore, training_columns: I64Array, covariates: F64Array, statistics: GenotypeSufficientStatistics, draw_count: int, seed: int,
    units: Path, store_key: str, stage0: str, codes: TrainingCodes | None,
) -> float:
    """kappa, the mean r^2 n' of the pairs beyond a Stage 0 block's neighbours (``gram_space.far_field_scale``), by its unit in ``units``."""
    ld, seed = statistics.ld, _seed(seed, _FAR_FIELD_KEY)
    unit = Unit(units / "farfield", facts({
        "stage0": stage0, "store": store_key, "training": training_columns, "covariates": covariates, "draws": int(draw_count),
        "seed": str(seed), "version": UNIT_VERSIONS["farfield"],
    }))
    if unit.record() is None:
        log(f"stage2 wiring: measuring the far field: {unit.changed()}")
        linked = np.array([ld.has_adjacent(block + 1) for block in range(ld.block_count - 1)], dtype=bool)
        measured = far_field_scale(
            store, training_columns, covariates, statistics, np.asarray(ld.block_boundaries, dtype=np.int64), linked, draw_count, seed, codes=codes,
        )
        with unit.make() as folder:
            (folder / "scale.json").write_text(json.dumps(list(measured)), encoding="utf-8")
    else:
        log("stage2 wiring: far field: reused its restart unit")
    kappa, error, pairs = json.loads((unit.place / "scale.json").read_text(encoding="utf-8"))
    log(f"stage2 wiring: far field: mean r^2 n' = {kappa:.4g} +- {error:.2g} over {pairs:,} pairs beyond Stage 0's neighbouring blocks (chance alone: 1)")
    return kappa


def _cheaper_band(
    statistics: GenotypeSufficientStatistics, source: StreamedDualSource | ShardedDualSource, kappa: float, draw_count: int, share: int,
    work_dir: Path, units: Path, stage0: str, started: float,
) -> GramBand | None:
    """The summary band where a timed pass over it is the cheaper (``pass_costs``), else None: the clock picks the route, never the
    likelihood. A band without a restart unit is only laid out for the clock, and made whole where it wins."""
    level = certificate_level(draw_count)

    def of(band_store: BandStore) -> GramBand:
        band = GramBand(statistics, share, store=band_store)
        band.far_scale = kappa
        return band

    made = _band(statistics.ld, statistics.sample_count, level, kappa, units, stage0, make=False)
    band = of(made if made is not None else summary_band(statistics.ld, statistics.sample_count, work_dir / "band", level, kappa))
    sample_seconds, gram_seconds = pass_costs(band, source, source.array_module)
    wins = gram_seconds < sample_seconds
    log(
        f"stage2 wiring: a pass costs {sample_seconds:.3g} s over the samples and {gram_seconds:.3g} s over the summary band "
        f"({band.group_count:,} columns, {band.block_count:,} parts, band {band.band_width:,}; built in {time.perf_counter() - started:.0f} s): "
        f"{'band-accelerated full-data' if wins else 'full-data'} route"
    )
    if wins and made is not None:
        return band
    band.release()
    if not wins:
        return None
    made = _band(statistics.ld, statistics.sample_count, level, kappa, units, stage0, make=True)
    discard(work_dir / "band")
    return of(made)


@dataclass
class _Group:
    """A group's models with a residual to fit, a column each, and what their fits share. ``fits`` holds each column's fit so far, whether it
    came from the band, and its notes: why it was fitted apart from the group, or on the samples."""

    numbers: list[int]
    trait_type: TraitType
    covariates: F64Array
    targets: F64Array
    mask: F64Array
    sites: list[BernoulliSites | None]
    statistics: GenotypeSufficientStatistics
    records: _PriorRecords
    prior: ScaleMixturePrior
    source: StreamedDualSource | ShardedDualSource
    band: GramBand | None
    share: int
    draw_count: int
    seed: int
    mode_starts: list[tuple[F64Array, F64Array]] | None
    mode_orders: int | None
    null_model: Callable[[int, str], _ModelFit]
    fits: dict[int, tuple[_ModelFit, bool, tuple[str, ...]]] = dataclasses.field(default_factory=dict)

    def fit(self, columns: list[int], on_band: bool, notes: tuple[str, ...]) -> None:
        """The models ``columns`` fitted together (``_JointFit``); raises ``FloatingPointError`` where they have no certified start."""
        self.fits.update({column: (fit, on_band, notes) for column, fit in _JointFit(self, columns, on_band, notes).run().items()})

    def alone(self, column: int, routes: Sequence[bool], notes: tuple[str, ...]) -> None:
        """Model ``column`` fitted by itself, on the band's route (True) or the samples', whichever of ``routes`` first has a
        certified start. With none it is its covariates alone, quarantined, and the group's other models keep their fits."""
        for on_band in routes:
            try:
                return self.fit([column], on_band, notes)
            except FloatingPointError as error:
                log(f"stage2 wiring: model {self.numbers[column]}: its fit alone on the {'band' if on_band else 'sample'} route has no certified start ({error})")
                notes = (*notes, (
                    f"alone on the band route it had no certified start either, so it was fitted on the sample route: {error}" if on_band
                    else f"alone on the sample route it had no certified start: {error}"
                ))
        null = self.null_model(column, notes[-1])
        self.fits[column] = dataclasses.replace(null, certificate=_with_refusal(null.certificate, "; ".join(notes))), False, notes

    def together(self) -> None:
        """Every model in one fit, or, where that has no certified start, each on its own."""
        routes = [False] if self.band is None else [True, False]
        everyone = list(range(len(self.numbers)))
        try:
            return self.fit(everyone, routes[0], ())
        except FloatingPointError as error:
            if len(everyone) == 1:
                note = f"the {'sample' if self.band is None else 'band'} route's fit had no certified start{'' if self.band is None else ', so it was fitted on the sample route'}: {error}"
                routes = routes[1:]
            else:
                note = f"the joint fit of models {', '.join(map(str, self.numbers))} had no certified start, so each was fitted on its own: {error}"
        if self.band is not None:
            # A model's own band-route fit has its own band: the group's cache goes before those are built.
            self.band.release()
        log(f"stage2 wiring: {note}")
        for column in everyone:
            self.alone(column, routes, (note,))

    def refit_quarantined(self) -> None:
        """The band answers for a fit only where the release gate would accept it: any other is fitted again alone on the samples."""
        for column, (kept, on_band, notes) in sorted(self.fits.items()):
            codes = ", ".join(_quarantine_codes(kept)) if on_band else ""
            if not codes:
                continue
            log(f"stage2 wiring: model {self.numbers[column]}: its band-route fit would be quarantined ({codes}); fitted again alone on the sample route")
            try:
                self.fit([column], False, (*notes, f"the band route's fit would be quarantined ({codes}), so it was fitted again alone on the sample route"))
            except FloatingPointError as error:
                # The band's fit stands: its fatal terms still quarantine this model, and the others keep theirs.
                log(f"stage2 wiring: model {self.numbers[column]}: its sample-route refit has no certified start either ({error}); its band-route fit stands")
                self.fits[column] = dataclasses.replace(kept, certificate=dataclasses.replace(kept.certificate, refusals=(
                    *kept.certificate.refusals,
                    f"the band route's fit would be quarantined ({codes}) and its sample-route refit had no certified start, so it stands: {error}",
                ))), on_band, notes


class _JointFit:
    """The models ``columns`` of ``group`` fitted together on one dual Gaussian, each with ``notes`` among its refusals."""

    def __init__(self, group: _Group, columns: list[int], on_band: bool, notes: tuple[str, ...]) -> None:
        whole = len(columns) == len(group.numbers)
        self.group, self.columns, self.notes = group, columns, notes
        self.numbers = [group.numbers[column] for column in columns]
        self.view = group.statistics if whole else _target_view(group.statistics, columns)
        self.band = None
        if on_band:
            self.band = group.band if whole else GramBand(self.view, group.share, store=group.band.ld)
            self.band.far_scale = group.band.far_scale
        self.sites = [group.sites[column] for column in columns]
        self.gaussian = DualGaussian(
            source=group.source, training=group.mask[:, columns], targets=group.targets[:, columns], covariates=group.covariates,
            # A binary model's metric at its start sites: equal weights on the training rows, at unit noise.
            sample_weights=np.column_stack([entry.weights for entry in self.sites]) if group.trait_type == TraitType.BINARY else None,
        )
        self.finished: dict[int, _ModelFit] = {}
        self.closing = 0.0

    def mode_start(self) -> dict[str, MixtureStart]:
        """The seeded mode search's start, where every model has one."""
        if self.group.mode_starts is None:
            return {}
        mapped = [self.group.mode_starts[column] for column in self.columns]
        without = sum(components.shape[0] == 0 for components, _noises in mapped)
        if without:
            log(f"stage2 wiring: {without} of the group's models have no mode start: the seeded search runs from the ridge start and its orders alone")
            return {}
        return {"mixture_start": _mixture_start(mapped)}

    def solve(self, prior: ScaleMixturePrior, on_band: bool, **start) -> EmpiricalBayesFit:
        group = self.group
        problem = dict(
            gaussian=self.gaussian, statistics=self.view, prior=prior, draw_count=group.draw_count, working_bytes=group.share, seed=_seed(group.seed, 1),
            sites=self.sites, band=None, solver_band=self.band, mode_orders=group.mode_orders,
        )
        if on_band:
            # The band's far-field stopping estimate can miss a slowly converging direction, so its fit is only where the
            # samples' starts.
            fit = fit_empirical_bayes(**(problem | {"band": self.band} | start))
            if not np.any(fit.certified):
                # Nothing to go on from: the gate has each model fitted again alone, from the prior on the samples.
                return fit
            start = start | fit.continuation()
            del fit
            self.band.release()
            gc.collect()
        return fit_empirical_bayes(**(problem | start))

    def finish(self, fit: FullDataFit, prior: ScaleMixturePrior, models: Sequence[int], open_checks: Mapping[int, str]) -> None:
        """The models ``models`` from ``fit`` on ``prior``'s lattice, with the lattice check each one's fit left open."""
        started, group = time.perf_counter(), self.group
        scoring = scoring_models(fit, prior, self.view, [group.trait_type] * len(self.columns), group.draw_count, seed=_seed(group.seed, 2))
        digest = group.records.digest(prior)
        # A refusal of the joint fit names the models fitted together; its "model k" is the k-th of them.
        joint = f"joint fit of models {', '.join(map(str, self.numbers))}: " if len(self.columns) > 1 else ""
        for model in models:
            certificate = _model_certificate(fit.certificate, model, joint)
            certificate = dataclasses.replace(certificate, refusals=(*certificate.refusals, *self.notes))
            if model in open_checks:
                certificate = _with_refusal(certificate, open_checks[model])
                log(f"stage2 wiring: model {self.numbers[model]}: {open_checks[model]}")
            self.finished[self.columns[model]] = _ModelFit(
                scoring=scoring[model], noise=float(np.asarray(fit.noise_variance)[model]), hyperparameters=fit.hyperparameters[model],
                certificate=certificate, prior_digest=digest,
            )
            group.records.log_length_curves(self.numbers[model], prior, fit.hyperparameters[model].coefficients)
        self.closing += time.perf_counter() - started

    def run(self) -> dict[int, _ModelFit]:
        """The fit of each column, on the first lattice that its own check passes. The first lattice comes from the start's likelihoods, so it
        is checked at the fitted state; the models it is too coarse or too short for are fitted again on the lattice moved for them."""
        group, prior = self.group, self.group.prior
        modes = self.mode_start()
        try:
            fit = self.solve(prior, self.band is not None, **modes)
            pending = list(range(len(self.columns)))
            while pending:
                # Completed solver closures can form cycles holding large NumPy buffers. Their byte size does not
                # trigger Python's allocation-count GC threshold; release unreachable states before a larger lattice.
                gc.collect()
                checks = {model: lattice_check(
                    prior, fit.hyperparameters[model], Cavity(precision=fit.cavity_precision[:, model], shift=fit.cavity_shift[:, model]),
                    group.share, group.draw_count,
                ) for model in pending}
                for model, check in checks.items():
                    log(f"stage2 wiring: lattice check of model {self.numbers[model]} on {prior.grid_size} nodes: {check.record()}")
                moving = [model for model in pending if checks[model].refine or checks[model].extend]
                passed = [model for model in pending if model not in moving]
                if passed:
                    self.finish(fit.search(passed), prior, passed, {})
                if not moving:
                    break
                moved, hyperparameters = prior, list(fit.hyperparameters)
                if any(checks[model].extend for model in moving):
                    moved, hyperparameters = _move_lattice(moved, hyperparameters, extended_lattice, density_past_top)
                if any(checks[model].refine for model in moving):
                    moved, hyperparameters = _move_lattice(moved, hyperparameters, halved_lattice, transfer_hyperparameters)
                stands = {model: f"lattice check unresolved ({checks[model].record()}): " for model in moving}
                try:
                    # A penalty weight is another weight on the moved lattice: nothing has tried it yet.
                    courses = [dataclasses.replace(course, tried=set(), refused=set()) for course in fit.courses]
                    refit = self.solve(moved, False, **(modes | fit.continuation() | {"starts": hyperparameters, "courses": courses}))
                except (FloatingPointError, np.linalg.LinAlgError, MemoryError) as error:
                    self.finish(fit.search(moving), prior, moving, {
                        model: f"{why}the fit on {prior.grid_size} nodes stands; the refit on {moved.grid_size} nodes failed: {error}" for model, why in stands.items()
                    })
                    break
                # An uncertified refit keeps the fit it continued, certified or not: to check both again would halve the
                # lattice without end.
                kept = [model for model in moving if not refit.certified[model]]
                if kept:
                    self.finish(fit.search(kept), prior, kept, {
                        model: f"{stands[model]}the refit on {moved.grid_size} nodes did not meet its outer criterion; the fit on {prior.grid_size} nodes stands"
                        + ("" if fit.certified[model] else ", uncertified as well, and the lattice is not moved again")
                        for model in kept
                    })
                pending = [model for model in moving if model not in kept]
                prior, fit = moved, refit
        finally:
            if self.band is not None and self.band is not group.band:
                self.band.release()
        timing("closing", self.closing, models=len(self.columns), products=self.gaussian.count.passes)
        return self.finished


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
    trait_type: TraitType = TraitType.QUANTITATIVE,
    annotated_prior: bool = True,
    units: Path | None = None,
    store_key: str | None = None,
    mode_seeds: Sequence[Sequence[Seed]] | None = None,
    mode_orders: int | None = None,
) -> list[_ModelFit]:
    """One group (``model_groups``) of the request's ``models`` on the store columns ``training_columns``, which its covariates
    (intercept first) and targets [n, models] follow.

    Where a pass over the band is the cheaper (``_cheaper_band``), the band's fit is where the samples' starts. A group whose
    joint fit has no certified start is fitted model by model, and a model whose band fit has none, or would be quarantined
    (``model_acceptance``), again from the prior on the samples. Without a fit on any route it is quarantined alone. A binary
    model's Stage 0 runs on the sites at the training prevalence.

    ``mode_orders`` and ``mode_seeds`` make every mode search the seeded one (``full_data_fit._mode_mixture``). ``units`` is
    the folder of Stage 0, the far-field scale, the band and the codes, each read again where its facts are the same; without
    a ``store_key`` they are this call's alone."""
    units = units if units is not None else work_dir / "units"
    store_key = store_key if store_key is not None else uuid.uuid4().hex
    binary = trait_type == TraitType.BINARY
    numbers = [int(model) for model in models]
    labels = targets
    sites: list[BernoulliSites | None] = [None] * len(numbers)
    if binary:
        for column in range(len(numbers)):
            assert_no_separation(covariates, labels[:, column])
        sites = [BernoulliSites.start(labels[:, column]) for column in range(len(numbers))]
        targets = np.column_stack([entry.response for entry in sites])
    # Before the store is read: what the covariates alone leave, which decides whether there is anything to fit.
    covariate_fits = [_covariate_least_squares(covariates, targets[:, column]) for column in range(len(numbers))]
    if covariate_fits[0].degrees <= 0:
        raise ValueError(
            f"{targets.shape[0]} training rows against covariates of rank {targets.shape[0] - covariate_fits[0].degrees} leave no "
            "residual degrees of freedom, so the noise variance is not identified."
        )

    def null_model(column: int, reason: str) -> _ModelFit:
        if binary:
            return _null_binary_model(covariates, labels[:, column], draw_count, reason)
        return _null_genetic_model(covariate_fits[column], draw_count, reason)

    # (Never for a binary model: labels the covariates span exactly would separate, which the check refused.)
    fits = {
        column: null_model(column, "the covariates explain every training target to working precision")
        for column, covariate_fit in enumerate(covariate_fits) if covariate_fit.explained
    }
    # The models with a residual to fit, the columns of Stage 0's targets and of the dual solver.
    genetic = [column for column in range(len(numbers)) if column not in fits]

    def without_genetic_column(reason: str) -> list[_ModelFit]:
        return [fits[column] if column in fits else null_model(column, reason) for column in range(len(numbers))]

    if not genetic:
        return [fits[column] for column in range(len(numbers))]
    candidates = stage0_candidates(store, training_columns, log_reliability)
    if candidates.shape[0] == 0:
        return without_genetic_column("no store record carries signal on these training rows")
    targets, sites = targets[:, genetic], [sites[column] for column in genetic]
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

    stage0 = _stage0(store, candidates, training_columns, covariates, targets, budget, work_dir, units, store_key, tiles)
    statistics = load_statistics(stage0.place)
    if np.asarray(statistics.active_rows).shape[0] == 0:
        if training_codes is not None:
            training_codes.release()
        return without_genetic_column("every candidate record is monomorphic on these training rows")
    records = _prior_records(store, statistics, log_reliability, annotated_prior)
    # Only training rows are in the iterative products and sample buffers; scoring reads the whole store.
    mask = np.ones(targets.shape)
    # A binary model's start is the equal-weight problem, whose noise is 1 / (p (1 - p)) at training prevalence p.
    start_noise = np.array([1.0 / entry.weights[0] for entry in sites]) if binary else covariate_residual_variance(targets, mask, covariates)
    prior = records.prior(*_covering_lattice([
        stage0_lattice(statistics, column, float(start_noise[column]), records.offsets, 0.5 / draw_count) for column in range(len(genetic))
    ]))
    # The block source's read workspace and the fit's dense per-block jobs are live together: each gets half.
    share = budget.working_bytes // 2
    source = stage2_source(store, statistics, budget, share, training_columns, CodeCache(units / "codes", store_key), training_codes)
    # Filled now, so that the fit's first pass, the band's pass costs among them, is a device pass.
    _fill_resident(source)
    band = None
    if not binary:
        started = time.perf_counter()
        kappa = _far_field(store, training_columns, covariates, statistics, draw_count, seed, units, store_key, stage0.build, training_codes)
        band = _cheaper_band(statistics, source, kappa, draw_count, share, work_dir, units, stage0.build, started)
    mode_starts = None
    if mode_orders is not None and not binary:
        store_records, scales = int(np.asarray(store.variant_table.variant_class).shape[0]), np.asarray(statistics.scales, dtype=np.float64)
        mode_starts = [
            start_components(() if mode_seeds is None else mode_seeds[column], records.rows, scales, store_records, draw_count) for column in genetic
        ]
    group = _Group(
        numbers=[numbers[column] for column in genetic], trait_type=trait_type, covariates=covariates, targets=targets, mask=mask, sites=sites,
        statistics=statistics, records=records, prior=prior, source=source, band=band, share=share, draw_count=draw_count, seed=seed,
        mode_starts=mode_starts, mode_orders=mode_orders, null_model=lambda column, reason: null_model(genetic[column], reason),
    )
    group.together()
    if band is not None:
        band.release()
        group.refit_quarantined()
    if training_codes is not None:
        # Held to here: a device's resident set that a later peak evicts is filled again from its restart units or
        # from them, not from the store.
        training_codes.release()
    log(
        f"stage2 wiring: {np.asarray(statistics.tie_map.kept_indices).shape[0]:,} reduced columns in {statistics.ld.block_count} blocks "
        f"(cap {statistics.boundaries.block_cap}), {training_columns.shape[0]:,} training samples, {len(genetic)} models fitted together"
    )
    fits.update({genetic[column]: fit for column, (fit, _on_band, _notes) in group.fits.items()})
    return [fits[column] for column in range(len(numbers))]


def model_groups(store_columns: I64Array, covariate_columns: BoolArray, training: BoolArray, trait_types: Sequence[TraitType]) -> list[I64Array]:
    """The request's models as the groups fitted together (``_fit_group``), each in model order and the groups in the
    order of their first models: the models whose training rows (as store columns), adjusted covariates and trait type
    are the same. Stage 0's Grams and band, the candidates and the prior's schema read the rows, the covariates and the
    records, never a target, so these models share them and the dual solver's passes. A binary model is a group of its
    own: its metric moves with its own sites."""
    columns = np.asarray(store_columns, dtype=np.int64)
    groups: dict[tuple, list[int]] = {}
    for model, trait_type in enumerate(trait_types):
        key = (
            np.sort(columns[np.asarray(training[:, model], dtype=bool)]).tobytes(),
            np.asarray(covariate_columns[model], dtype=bool).tobytes(),
            trait_type,
            model if trait_type == TraitType.BINARY else None,
        )
        groups.setdefault(key, []).append(model)
    return [np.array(models, dtype=np.int64) for models in groups.values()]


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
    """Every model of ``fit_model.fit``, a group at a time (``_fit_group``, which says what the options do). Each finished model
    is a unit in ``restart`` whose facts are ``identity`` (``fit_model.fit_identity``); without one none is kept. A group is
    fitted again unless every one of its models is there, so a rerun fits it the same way. Its other units go once its models
    are kept."""
    if any(trait_type not in (TraitType.QUANTITATIVE, TraitType.BINARY) for trait_type in trait_types):
        raise ValueError(f"unknown trait types in {list(trait_types)}")
    # Stage 0 runs a buffer on every device, and Stage 2's reads are sharded over them by LD block (``stage2_source``).
    stage2_devices = f"CUDA devices {', '.join(str(device) for device in budget.device_ids)}" if budget.device_kind == "cuda" else "the CPU"
    log(f"stage2 wiring: Stage 0 and Stage 2's reads run on {stage2_devices}")
    restart = restart if restart is not None else Path(work_dir) / "restart"
    clean(restart)
    log_reliability = store_log_reliability(store, log_variance_offset)
    groups = model_groups(store_columns, covariate_columns, training, trait_types)
    log(f"stage2 wiring: {training.shape[1]} models in {len(groups)} groups fitted together (models sharing training rows, covariates and likelihood)")
    fits: list[_ModelFit | None] = [None] * training.shape[1]
    for index, group in enumerate(groups):
        first = int(group[0])
        rows = np.flatnonzero(training[:, first])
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
            group_targets = np.asarray(targets[np.ix_(rows, group)], dtype=np.float64)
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
                        # The same for every group: a model's fit depends on its own data, not on who is fitted beside it.
                        seed,
                        draw_count,
                        group,
                        trait_types[first],
                        annotated_prior,
                        units,
                        None if identity is None else identity["store"],
                        **({} if mode_orders is None else {
                            "mode_seeds": None if mode_seeds is None else [mode_seeds[int(model)] for model in group], "mode_orders": mode_orders,
                        }),
                    )
            except FloatingPointError as error:
                # Such a failure is the same on every rerun, so it costs its models, not the request.
                group_fits = _failed_group(group_covariates, group_targets, trait_types[first], draw_count, f"models {label}: the fit failed: {error}")
            elapsed = time.perf_counter() - started
            for unit, fit in zip(kept, group_fits):
                with unit.make() as folder:
                    save_fit(folder, fit)
            log(f"stage2 wiring: completed models {label} in {elapsed:.3f} seconds")
        # Nothing reads the group's Stage 0 blocks and band again, so the disk never holds more than one group's.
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
        certificate=_merged_certificate([fit.certificate for fit in finished], groups),
        prior_digests=tuple(fit.prior_digest for fit in finished),
    )
