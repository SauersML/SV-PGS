"""Stage 2: each model fitted on the full data, and its scoring models.

The fixed points of ``scale_mixture_ep.fit_hyperparameters`` are the mean-field product of ``mean_field`` on the
streamed design (``_FullDataMeanField``; ``_GramMeanField`` sweeps the Gram band and refines the far field from the samples). The variant side, from the
tilted moments to the prior's empirical Bayes, is ``scale_mixture_ep``; the curvature's posterior solves are
``dual_solve.DualGaussian``'s, on the full-data operator.

The fit starts from the prior at a start that splits each trait's residual variance into genetic and noise parts by
Haseman-Elston moments of Stage 0's statistics (``moment_starts``), so the start's genetic variance never exceeds the
phenotypic. ``fit_hyperparameters`` then alternates two steps: the fixed point at the current hyperparameters, and the
outer step there, the weights by the evidence (``hyper_step``) and x by Newton on the total curvature B + S, with a
trust region where B + S is indefinite. The fit ends when every model's Newton decrement plus its weights' remaining
gain is at most 1/(2K).

A binary model (``binary_likelihood``) has a likelihood that is a quadratic per sample, the weighted Gaussian problem
with W = diag(omega), working response z = b / omega and unit noise, known. The dual solver
carries its weights as sample weights (``DualGaussian.reweight``), the oracle holds its sites and rebuilds every
metric-bound array from them (the projector, the column squares, the projected targets and the device panels' Grams, all
keyed by the sites), a fixed point's ELBO is the Bernoulli objective, and the sites' update stands where the noise's
does, the gain it could still bring the certificate's ``noise_gain``. Each mixture component keeps its own sites, and
the scoring model's covariate terms and predictive intercept shift come from each component's own metric
(``BinaryComponent``).
"""

from __future__ import annotations

import contextlib
import functools
import gc
import hashlib
import weakref
from copy import deepcopy
from dataclasses import dataclass, replace
from typing import Any, Callable, Generator, Iterator, Sequence

import time

import numpy as np

from sv_pgs._typing import BoolArray, F64Array, I64Array
from sv_pgs.config import TraitType
from sv_pgs.band_solve import BandFactor, inverse_form, mean_field_curvature
from sv_pgs.evidence import EvidenceCorrection, correction_curvature, correction_slope, evidence_correction, narrowed
from sv_pgs.device_plan import block_devices, native_blocks
from sv_pgs.device_sweep import PANEL, CudaPanelKernels, PanelGrams, PanelSweeps, SweepLayout
from sv_pgs.binary_likelihood import BernoulliSites, Beyond, BinaryComponent, SiteAscent, covariate_evidence, mixture_covariates
from sv_pgs.draw_laws import ProductMixtureDraws, seed_key, tile_rows
from sv_pgs.dual_solve import DualGaussian, DualModels, _host, certified_block_cg, column_squares, mean_right_hand_side
from sv_pgs.fast_scoring import ScoringModel
from sv_pgs.memory_broker import HOST, Lease, current_broker, device_pool
from sv_pgs.genotype_statistics import GenotypeSufficientStatistics
from sv_pgs.gram_space import GramBand
from sv_pgs.phase_timer import TimedOracle, timing
from sv_pgs.progress import log
from sv_pgs.tie_members import MemberSplit, TieGroups, group_sites, member_moments
from sv_pgs.marginal_variances import (
    BlockGrams,
    ld_extent,
    refined_grams,
    window_width,
)
from sv_pgs.mean_field import sweep as host_sweep
from sv_pgs.scale_mixture_ep import (
    solve_key,
    Cavity,
    Course,
    _data_value,
    _through_z,
    _through_z_transposed,
    _variant_derivatives,
    class_log_density,
    device_scope,
    EvidenceTerm,
    FixedPoint,
    GaussianPosterior,
    HyperStep,
    MixtureHyperparameters,
    MomentStart,
    NoCertifiedProgress,
    NoResponse,
    OuterFit,
    ScaleMixturePrior,
    derived_lattice,
    fit_hyperparameters,
    embed_hyperparameters,
    initial_hyperparameters,
    without_annotations,
    log_scale,
    moment_start,
    noise_gain,
)

_EPSILON = float(np.finfo(np.float64).eps)
_HALF_PRECISION = _EPSILON ** 0.5
_FLOAT_BYTES = np.dtype(np.float64).itemsize
EB_PASSES = 3_000
"""The sweeps a model's empirical Bayes may spend over the stages of one ``fit_full_data`` (the nested search's base and
annotated stages, or a continuation's one) before it ends where it is (``_FullDataMeanField.pass_allowance``): the
outer loop's own stopping rule has no bound on its work, and a fit that walks outside every basin walks on (chr22 T2D's
fit of three models spent 10,252 sweeps [real], where the chr22 fits that certified spent 85-400). A model that has
spent it is refused every new trial, so the loop ends uncertified by its own rules, and the fit returns its best-ELBO
state with its certificate's outer criterion unmet. The round's empirical Bayes has 75 minutes on its slowest arm at
about 1 s a sweep (under ~4,000 sweeps a cold fit, the mode mixture included), and the mixture's ridge
start and at most K = 64 orders from zero take the rest at 7-16 sweeps a cold solve [real]."""


def stage0_lattice(
    statistics: GenotypeSufficientStatistics, target_index: int, noise: float, log_variance_offset: F64Array, tolerance: float
) -> tuple[F64Array, float, float]:
    """The start lattice for one trait from Stage 0's single-variant likelihoods: precision n R_jj / sigma^2 and shift
    X~_j' y / sigma^2, which bound every cavity's; one per tie member (its group's column, signed), with
    ``log_variance_offset`` over the members (Stage 0's active rows)."""
    ld = statistics.ld
    ties = TieGroups.from_tie_map(statistics.tie_map)
    single_precision = statistics.sample_count * ld.ld_diagonal() / noise
    single_shift = np.concatenate([ld.block(block_index).projected_score[:, target_index] for block_index in range(ld.block_count)]) / noise
    return derived_lattice(single_precision[ties.group], ties.sign * single_shift[ties.group], log_variance_offset, tolerance)


def block_grams(
    statistics: GenotypeSufficientStatistics, noise: float = 1.0, working_bytes: int | None = None, array_module: Any = np,
    level: float | None = None, null_scale: float = 1.0,
) -> BlockGrams:
    """Stage 0's projected Grams, R_b within each block and R_{b,b+1} between neighbours (zero across a chromosome's
    end), as the stored float32 arrays themselves: memory-mapped views, no copy. A model's metric W = training /
    sigma^2 enters as ``scale = 1 / noise``; every model of a fit shares the arrays through
    ``dataclasses.replace(grams, scale=...)``.
    (Building float64 copies per model and refresh held about 12 GB of each kind per model at p = 466k and ran
    e2e-scale's chr22 fit out of host memory at 45 GB.)

    With ``working_bytes`` the blocks are cut into parts no wider than the data's LD reaches (``ld_extent``) and
    whose leave-block-out windows fit the budget (``window_width`` on ``array_module``): a window of three whole Stage 0
    blocks is sized only by Stage 0's budget (256 GB of float64 working set at bench-sim's 28k-column blocks), not by
    the fit's, and its cost, |W|^3 per window, is set by its width."""
    ld = statistics.ld
    blocks = tuple(np.asarray(ld.block(block_index).reduced_columns, dtype=np.int64) for block_index in range(ld.block_count))
    within = tuple(ld.block(block_index).projected_gram for block_index in range(ld.block_count))
    next_cross = []
    for block_index in range(1, ld.block_count):
        cross = ld.adjacent_block(block_index)
        shape = (blocks[block_index - 1].shape[0], blocks[block_index].shape[0])
        next_cross.append(np.zeros(shape, dtype=np.float32) if cross is None else cross)
    grams = BlockGrams(blocks=blocks, within=within, next_cross=tuple(next_cross), scale=1.0 / noise)
    if working_bytes is None:
        return grams
    widest = max(block.shape[0] for block in blocks)
    if level is None:
        raise ValueError("cutting the blocks to the LD extent needs its test's level")
    # The blocks' lag profiles as Stage 0 summed them from these Grams (``LdGramStore.lag_profiles``): no Gram is read.
    extent = ld_extent(grams, statistics.sample_count, working_bytes, level, array_module, null_scale, profiles=ld.lag_profiles())
    width = window_width(working_bytes, widest)
    log(f"leave-block-out windows: LD extent {extent} variants, memory width {width}, widest Stage 0 block {widest}")
    return refined_grams(grams, min(width, extent))


def moment_starts(statistics: GenotypeSufficientStatistics, prior: ScaleMixturePrior) -> list[MomentStart]:
    """Each target's EB start (``scale_mixture_ep.moment_start``) from Stage 0's statistics, with u_j = e^(o_j) the
    start's relative prior variances. y'y after the covariates comes from the target and covariate Grams; ||X'y||^2
    from the projected scores; tr G, sum_j u_j G_jj, sum_j u_j ||G e_j||^2 and ||G||_F^2 from the projected Grams,
    within each block and with its neighbours (the LD Stage 0 keeps; farther pairs enter as zero, which only moves
    the start). The Gram sums are Stage 0's (``LdGramStore.square_columns`` and its kin): each block's float32 Gram
    squared in float64 on Stage 0's device and summed by column, by row and in all while Stage 0 held it, so no Gram
    is read here (reading them all again took about 4 minutes of a whole-genome arm's disk at every fit: 150-169 GB of
    LD store [real] at 700 MiB/s), and G_jj is the stored float32 diagonal, which n R_jj rounds back to exactly
    (``GramBand``). Each sum is taken as and in the order the start took it when it read the Grams (that version is
    ``tests/stage0_support.py``'s, and ``tests/test_stage0_sums.py`` checks the two agree)."""
    ld = statistics.ld
    # A group's prior variance is its members' sum (tie_members): u_g = sum_j u_j.
    ties = TieGroups.from_tie_map(statistics.tie_map)
    weights = np.zeros(ties.group_count)
    np.add.at(weights, ties.group, np.exp(prior.log_variance_offset))
    covariate_count = statistics.covariate_rank
    fitted = statistics.covariate_target.T @ statistics.covariate_gram_pseudo_inverse @ statistics.covariate_target
    target_square = np.diag(statistics.target_gram) - np.diag(fitted)
    score_square = np.zeros(target_square.shape[0])
    # Over the reduced columns (the groups), which the Grams index and the weights are summed to.
    column_square = np.zeros(ties.group_count)
    gram_trace = 0.0
    gram_square = 0.0
    weighted_diagonal = 0.0
    stored_diagonal = (np.asarray(ld.ld_diagonal(), dtype=np.float64) * statistics.sample_count).astype(np.float32).astype(np.float64)
    previous_columns = None
    for block_index in range(ld.block_count):
        block = ld.block(block_index)
        columns = np.asarray(block.reduced_columns, dtype=np.int64)
        score_square += np.sum(np.square(np.asarray(block.projected_score, dtype=np.float64)), axis=0)
        diagonal = stored_diagonal[columns]
        gram_trace += float(diagonal.sum())
        weighted_diagonal += float(weights[columns] @ diagonal)
        column_square[columns] += ld.square_columns(block_index)
        gram_square += ld.square_sum(block_index)
        if ld.has_adjacent(block_index):
            column_square[previous_columns] += ld.adjacent_square_rows(block_index)
            column_square[columns] += ld.adjacent_square_columns(block_index)
            gram_square += 2.0 * ld.adjacent_square_sum(block_index)
        previous_columns = columns
    return [
        moment_start(
            target_square=float(target_square[target]), residual_dimension=float(statistics.sample_count - covariate_count),
            score_square=float(score_square[target]), gram_trace=gram_trace, weighted_diagonal=weighted_diagonal,
            weighted_square=float(weights @ column_square), gram_square=gram_square,
        )
        for target in range(target_square.shape[0])
    ]


def covariate_residual_variance(targets: F64Array, training: F64Array, covariates: F64Array) -> F64Array:
    """(M,): covariate-only residual variance, over n - rank(C) training directions."""
    noise = np.empty(int(targets.shape[1]))
    for model in range(noise.shape[0]):
        weights = training[:, model]
        selected = weights != 0.0
        design = covariates[selected]
        outcome = targets[selected, model]
        coefficients, _, rank, _ = np.linalg.lstsq(design, outcome, rcond=None)
        residual = outcome - design @ coefficients
        degrees = int(selected.sum()) - rank
        if degrees <= 0:
            raise ValueError("residual variance requires training directions outside the covariate span.")
        noise[model] = float(residual @ residual) / degrees
    return noise


@dataclass(frozen=True)
class FitCertificate:
    """Why a fit is accepted, per model; recorded in the artifact.

    - ``remaining_gain``: the last outer check's Newton-B decrement plus its weights' B-evidence gain and remaining
      gain, in nats (at most 1/(2K)); ``newton_decrement`` is its first part, 1/2 g'|B + S|^-1 g;
    - ``smoothing_gradient``: the B-evidence's largest |dV/drho| over interior weights, from its analytic gradient,
      with the curvature's difference steps in ``stationarity_steps`` and the gradient's error bounds in
      ``stationarity_errors``;
    - ``mean_move``: twice the ELBO gain still to come at the fixed point, extrapolated from the last two sweeps' gains
      (their ratio taken as the sweeps' contraction), against ``draw_tolerance`` = 1 / K, i.e. at most 1 / (2K) nats;
      ``noise_gain``: the noise update's evidence gain there, or for a binary model an estimate of the gain its site updates
      have left, which can be several times too low (``SiteAscent``);
    - ``effective_effects``: p_eff = sum_j omega_j v_j;
    - ``outer_iterations``, ``halvings`` and ``unresolved``: accepted outer steps, refused trials, and those refused for
      having no fixed point, whose reasons ``refusals`` keeps; ``outer_history``: each model's decrement plus remaining
      gain at every outer evaluation (the outer rate);
    - ``prediction_move``: the certifying Newton step's move of q's mean in q's posterior metric, against
      ``prediction_tolerance`` = p_eff / K (the certificate includes the prediction change);
      ``refreshes`` and ``passes``: the oracle's calls that found fixed points, and the passes over the
      genotypes or their Gram band.
    """

    remaining_gain: F64Array
    newton_decrement: F64Array
    smoothing_gradient: F64Array
    stationarity_steps: tuple[F64Array, ...]
    stationarity_errors: tuple[F64Array, ...]
    mean_move: F64Array
    draw_tolerance: F64Array
    noise_gain: F64Array
    effective_effects: F64Array
    outer_iterations: I64Array
    halvings: I64Array
    prediction_move: F64Array
    prediction_tolerance: F64Array
    unresolved: I64Array
    refusals: tuple[str, ...]
    outer_history: tuple[tuple[float, ...], ...]
    refreshes: int
    passes: int
    # Per model, the outer loop's own stopping criterion (``OuterFit.certified``) in the last stage of the fit: its
    # remaining gain is within the tolerance and its certifying step's prediction move within its own.
    #
    # This is NOT certification of the fit, and nothing may report it as such. ``OuterFit.fixed_point_term_measured``
    # is False for every fit this package can produce, so the outer steps' decisions charge the fixed points' own
    # error along them as zero (the oracles' perturbation probes are not wired yet); its docstring says a
    # caller must then treat the result as uncertified. The name says what the outer loop did establish, so no reader
    # has to know that rule to avoid overclaiming.
    outer_criterion_met: BoolArray
    # The certificate's binding to the state the fit returns (``fit_full_data``). ``restored_best``: the model's
    # returned state is its best-ELBO one, not where the outer loop ended, so the outer loop's remaining gain, Newton
    # decrement and prediction move are withheld (NaN) and its criterion is unmet; ``budget_unresolved``: the mode
    # search's solves that ended at their derived work budgets, and one where the empirical Bayes spent its allowance
    # of sweeps (a nonzero count also leaves the criterion unmet; a refused trial's solve is in ``unresolved`` only,
    # since the state returned is one whose own solve converged);
    # ``mixture_components``: the components of the returned mixture, whose largest mean move and noise gain the
    # fixed-point terms report; ``mixture_settled``: whether the model's mode search settled under the whole-budget
    # rule (``_mode_mixture``: its K orders tried, the last admitted one moving nothing, or a continuation of such a
    # search that stood), what a later fit seeded from this one may keep (``warm_seeds.seeds_from_model``);
    # ``state_digest``: models x 32 uint8, the SHA-256 of the returned state (``state_digest``).
    restored_best: BoolArray
    budget_unresolved: I64Array
    mixture_components: I64Array
    mixture_settled: BoolArray
    state_digest: np.ndarray
    # What a met criterion does not say, per model (``scale_mixture_ep.Course``): how many stages of the fit ended without
    # meeting theirs (``refusals`` name them, with the reason); the number of its prior's penalty weights;
    # of those, how many stand at infinity (their part of the prior is off) and no plan of the fit was free to move, so
    # that nothing says what they would gain; how many stand there after their release was taken back; and how far, in
    # nats, a stage ended below an earlier place of its own, 0 where none did.
    open_stages: I64Array
    penalty_weights: I64Array
    never_tried: I64Array
    refused_releases: I64Array
    fell: F64Array
    # Per model, the far field the fit left out of its likelihood: 0 on every route, since each reads the samples' own
    # fields (the band route corrects the far field from them; its size is logged, ``_GramMeanField.far_field``).
    far_field: F64Array


@dataclass(frozen=True)
class FullDataFit:
    gaussian: DualGaussian
    hyperparameters: tuple[MixtureHyperparameters, ...]
    noise_variance: F64Array
    certificate: FitCertificate
    # Each member's q_j by its pseudo-likelihood (omega, shift) and its mean, and the covariate coefficients at the
    # fixed point.
    member_mean: F64Array
    member_shift: F64Array
    member_omega: F64Array
    covariate_coefficients: F64Array
    working_bytes: int = 0
    # The mean-field mixture's components (``fit_full_data``): each fixed point's (shift, omega), members x models, omega
    # in the component's own metric; each scorer's draw picks a component from the weights
    # (``draw_laws.ProductMixtureDraws``), and ``member_mean`` is their weighted average.
    member_components: tuple[tuple[F64Array, F64Array], ...] = ()
    # Each component's weight per model (components x models), exp(ELBO) normalized.
    component_weights: F64Array | None = None
    # Per component, per model: a binary model's ``BinaryComponent`` (its covariate terms and training-row predictor
    # moments in its own metric), None for a quantitative model.
    binary_components: tuple = ()
    # Each component's members' means (members x models, padded as ``member_components``) and, per model, whether its
    # mode search settled with no solve or search ended at its budget (``_mode_mixture``: its K orders tried, the last
    # admitted one moving its average by at most the draws' resolution, or a continuation's of such a search whose main
    # fixed point came back).
    component_means: tuple[F64Array, ...] = ()
    component_noises: tuple[F64Array, ...] = ()
    mixture_settled: BoolArray | None = None


@dataclass(frozen=True)
class EmpiricalBayesFit:
    """Each model's fitted hyperparameters and the fixed point they were certified at, before its modes are searched:
    the noise variances, the members' means and cavities (precision and shift; members x models), and whether its last
    stage's outer criterion is met. ``courses`` say what each model has been through, in the fits this one continues too: a
    later stage starts where an earlier one gave up, and its own certificate cannot tell. ``search`` makes the fit: the mode
    mixture of the models it is given, every other model at this fixed point alone."""

    hyperparameters: tuple[MixtureHyperparameters, ...]
    noise: F64Array
    mean: F64Array
    cavity_precision: F64Array
    cavity_shift: F64Array
    certified: BoolArray
    courses: tuple[Course, ...]
    search: Callable[[Sequence[int]], FullDataFit]

    def continuation(self) -> dict[str, Any]:
        """``fit_empirical_bayes``'s keywords for a fit that goes on from this fixed point."""
        return {"starts": self.hyperparameters, "start_noise": self.noise, "start_mean": self.mean, "courses": self.courses}


@dataclass(frozen=True)
class MixtureStart:
    """An earlier fit's mode mixture as the start of a continuation's (``_mode_mixture``): each component's members'
    means (``means``, members x models per component, a model's first ``counts`` of them its own) and noise variances
    (``noises``, one per model per component: each fixed point's solve moves its own noise, so a component's mean is a
    fixed point only at its own), and, per model, whether the earlier search settled (``settled``: its K orders from zero
    tried, the last admitted one moved its average by at most the draws' resolution, and no solve or search there ended
    at its budget)."""

    means: tuple[F64Array, ...]
    noises: tuple[F64Array, ...]
    counts: I64Array
    settled: BoolArray

    def __post_init__(self) -> None:
        counts = np.asarray(self.counts)
        if counts.ndim != 1 or np.asarray(self.settled).shape != counts.shape or counts.min(initial=1) < 1 or counts.max(initial=0) > len(self.means):
            raise ValueError("a mixture start needs, per model, a settled flag and a count of at least one of its components")
        if any(np.asarray(means).shape != np.asarray(self.means[0]).shape or np.asarray(means).shape[1:] != counts.shape for means in self.means):
            raise ValueError("a mixture start's components are each members x models")
        if len(self.noises) != len(self.means) or any(
            np.asarray(noise).shape != counts.shape or not np.all(np.asarray(noise) > 0.0) for noise in self.noises
        ):
            raise ValueError("a mixture start's components each need a positive noise variance per model")


def _norm_bounds(products: F64Array, bound: F64Array) -> tuple[F64Array, F64Array]:
    """Bounds on ||x||_A from r'x_hat when ||x_hat - x||_A <= b, where A x = r.

    r'x_hat = ||x||_A^2 + x'A(x_hat - x), and the last term is at most ||x||_A b in size, so ||x||_A lies between
    the positive roots of t^2 - b t = r'x_hat and t^2 + b t = r'x_hat.
    """
    lower = 0.5 * (np.sqrt(np.maximum(bound * bound + 4.0 * products, 0.0)) - bound)
    upper = 0.5 * (np.sqrt(np.maximum(bound * bound + 4.0 * products, 0.0)) + bound)
    return lower, upper


class _SolveStarts(dict):
    """An oracle's warm starts (``_hold_start``: (model, directions' digest, columns) -> (duals, cache lease)), each
    stamped with the oracle call it was last stored after; ``age``, at each call, releases every start not stored
    again over the last two calls, and ``close``, when the oracle's outer loop ends (``_timed_hyperparameters``), every
    start, keeping none until the oracle is called again. A key digests the directions solved for, which move with the
    state, so a start is asked for again only at the next fixed point, or at its anchor's after one refused trial,
    never later, and never by another oracle (each stage of a fit has its own). The ledger drops a cache only when a
    mandatory lease needs its bytes, and the cache's evict callback kept the dict alive in the ledger after its oracle
    was gone: on the whole-genome canary's two-arm fixture every solve's start held a lease of its own to the end of
    the fit (none of the first 33 asked for again), which kept the next caches from being admitted."""

    def __init__(self) -> None:
        super().__init__()
        self.calls = 0
        self.stored: dict = {}
        self.closed = False

    def age(self) -> None:
        self.calls += 1
        self.closed = False
        for key in [key for key, call in self.stored.items() if key not in self or self.calls - call > 2]:
            self._drop(key)

    def close(self) -> None:
        self.closed = True
        for key in list(self.stored) + list(self):
            self._drop(key)

    def _drop(self, key: tuple) -> None:
        held = self.pop(key, None)
        self.stored.pop(key, None)
        if held is not None and held[1] is not None:
            held[1].release()


def _hold_start(starts: dict, key: tuple, duals: Any) -> None:
    """Keep ``duals`` as the warm start for ``key``: a cache lease of the current ledger (its device's pool, or the
    host's), dropped when a mandatory lease needs the bytes or, in an oracle's ``_SolveStarts``, when no later solve
    asks for it; outside a ledger's scope only the latest per model."""
    previous = starts.pop(key, None)
    if previous is not None and previous[1] is not None:
        previous[1].release()
    if isinstance(starts, _SolveStarts):
        if starts.closed:
            return
        starts.stored[key] = starts.calls
    broker = current_broker()
    if broker is None:
        for held in [held for held in starts if held[0] == key[0]]:
            del starts[held]
        starts[key] = (duals, None)
        return
    pool = device_pool(int(duals.device.id)) if hasattr(duals, "device") and hasattr(duals.device, "id") else HOST
    if pool not in broker.capacities:
        pool = HOST

    def evict() -> None:
        starts.pop(key, None)

    lease = broker.admit(pool, int(duals.nbytes), "curvature solve warm start", evict, allocated=pool != HOST)
    if lease is not None:
        starts[key] = (duals, lease)


def _collect_cycles() -> None:
    """Free the outer loop's unreachable reference cycles before the next fixed point, and log each device's ledger.

    A hyper step's ``tighten`` and ``resolve`` close over the step itself and its correction, so a replaced step is
    a cycle only the cyclic collector frees, and with it every correction, posterior and response it reached; the
    collector's own schedule runs on object counts, not bytes. Uncollected, they held device arrays that the ledger
    counts as live, the curvature's derivative chunks are sized from what it has left, and on the All of Us
    whole-genome fits [real] the derivatives took 1.2 s, then 161, 440 and 772 s over successive outer iterations (a
    few 1-3 s calls between them, where a collection happened to run). One collection per oracle call costs well
    under a second against a fixed point of minutes."""
    found = gc.collect()
    broker = current_broker()
    if broker is None:
        return
    pools = [pool for pool in sorted(broker.capacities) if pool.startswith("device")]
    if pools:
        log(
            f"mean-field oracle: {found} unreachable objects collected; "
            + ", ".join(f"{pool} {broker.held(pool) / 1e9:.1f} GB held, {broker.reclaimable(pool) / 1e9:.1f} GB reclaimable of {broker.capacities[pool] / 1e9:.1f} GB" for pool in pools)
        )


def _relative_solve(
    gaussian: Any, model: int, variances: F64Array, starts: dict | None = None, reached: list[float] | None = None,
) -> Callable[[F64Array, float], F64Array]:
    """Sigma R, each column to relative error e in the posterior metric, from any solver with the dual solver's
    ``posterior_solve`` contract (``dual_solve.DualGaussian``), warm-started from
    ``starts`` (``_posterior``). ``reached`` receives each solve's largest relative error over its columns
    (``GaussianPosterior.reached``): e, or above it where a column stopped at float64's floor."""

    def relative_solve(right: F64Array, relative_tolerance: float) -> F64Array:
        # A column is done when its certified error b is at most e times the lower bound on ||x||_A. The first b
        # takes ||x||_A^2 ~ sum_j r_j^2 z_j, which is exact for independent effects.
        #
        # The norm is the certificate's own, M = L |D| L' for A = L D L' with D the bulk block and the resolved sites'
        # Schur complement (``dual_solve.split_columns``: |core| in place of the core), which is A itself where A is
        # positive definite. The mean-field route's R = diag(1/v - omega) + Xp'Xp / sigma^2 is a linear response's,
        # indefinite wherever a member's variance passes 1 / omega, and there r'x = x'Rx can be negative. Every
        # |x'Ay| <= ||x||_M ||y||_M, so with ||x_hat - x||_M <= b, |r'x_hat| <= ||x||_M^2 + ||x||_M b and ||x||_M is at
        # least the positive root of t^2 + b t = |r'x_hat|: ``_norm_bounds`` of |r'x_hat|, the same root as before
        # wherever r'x_hat >= 0. Read without the magnitude, a negative r'x_hat gave a negative bound, which no
        # certificate meets, so the column's bound halved round after round, each round a whole posterior solve (its
        # image, its exact residuals, its CG and its solution, each a read of the store), down to float64's floor: on
        # the repository's tied mean-field fixture 7 curvature responses took 1, 14, 28, 1, 30, 29 and 28 rounds.
        values = np.asarray(right, dtype=np.float64)
        solution = np.zeros_like(values)
        live = np.flatnonzero(np.any(values != 0.0, axis=0))
        estimate = np.sqrt(np.square(values[:, live]).T @ variances)
        bound = relative_tolerance * estimate
        worst = 0.0
        started, solves = time.perf_counter(), 0
        key = solve_key.get()
        memory = None if starts is None or key is None else (model, key, values.shape[1])
        held = None if memory is None or memory not in starts else starts[memory][0]
        duals = None
        start = None if held is None else held[:, live]
        while live.size:
            solved, certified = gaussian.posterior_solve(values[:, live], model, bound, start)
            solves += 1
            if memory is not None:
                last = gaussian.last_posterior_duals
                if duals is None:
                    duals = gaussian.array_module.zeros((last.shape[0], values.shape[1]))
                duals[:, live] = last
            solved, certified = np.asarray(_host(solved), dtype=np.float64), np.asarray(_host(certified), dtype=np.float64)
            if not np.all(np.isfinite(certified)):
                raise ValueError("a posterior solve has no certificate at float64's accuracy")
            lower, _upper = _norm_bounds(np.abs(np.sum(values[:, live] * solved, axis=0)), certified)
            # A certificate above the bound asked for is float64's floor: no solve certifies the column better. Such a
            # column is solved to certified / ||x||_A, which the caller is told (``reached``), not e: relative to the
            # lower bound on ||x||_A, or to the first estimate of it where the bound is not positive (a response
            # that vanishes against its floor errs by nothing B can see).
            done = (certified <= relative_tolerance * lower) | (certified > bound)
            if np.any(done):
                worst = max(worst, float(np.max(certified[done] / np.where(lower[done] > 0.0, lower[done], estimate[done]))))
            solution[:, live[done]] = solved[:, done]
            bound = np.where(lower > 0.0, relative_tolerance * lower, 0.5 * bound)[~done]
            estimate = estimate[~done]
            live = live[~done]
            # A tighter certificate continues the solve just made, including where no cross-call cache is open.
            # ``held`` belongs to the preceding fixed point; retrying it discarded this call's Krylov progress.
            start = gaussian.last_posterior_duals[:, np.flatnonzero(~done)] if live.size else None
        if memory is not None and duals is not None:
            _hold_start(starts, memory, duals)
        # Each posterior solve logs its CG; this line is the response's whole, with each solve's image and solution reads and,
        # at new sites, the factor.
        timing("response_solve", time.perf_counter() - started, columns=values.shape[1], solves=solves, warm=int(held is not None))
        if reached is not None:
            reached.append(worst)
        return solution

    return relative_solve


def _member_solve(
    group_solve: Callable[[F64Array, float], F64Array], ties: TieGroups, member_precision: F64Array
) -> Callable[[F64Array, float], F64Array]:
    """Sigma R over the tie members from the solver's over the groups (``tie_members``): Sigma_members = C + W Sigma_groups W',
    with W the members' signed shares and C their covariance given their groups' sums."""
    split = MemberSplit(ties, member_precision)
    weight = split.weight[:, None]

    def solve(right: F64Array, relative_tolerance: float) -> F64Array:
        values = np.asarray(right, dtype=np.float64)
        grouped = np.zeros((ties.group_count,) + values.shape[1:])
        np.add.at(grouped, ties.group, weight * values)
        return split.conditional(values) + weight * group_solve(grouped, relative_tolerance)[ties.group]

    return solve


def _times(source: Any, values: F64Array) -> Any:
    """X v (n x r), on the caller's device, for v (groups x r): one read of the store by all its devices (``map_reduce``)."""

    def add(start: int, stop: int, tile: Any, _shared: dict, _rows: dict, image: Any) -> None:
        image += tile.matmat(source.array_module.asarray(values[start:stop]))

    return source.map_reduce(add, {}, {}, (source.sample_count, values.shape[1]))


def _transposed_times(source: Any, samples: Any) -> F64Array:
    """X' u (groups x r) for u (n x r): one read of the store, u prepared once on each device, to float64's rounding."""
    back = np.empty((source.variant_count, samples.shape[1]))

    def write(start: int, stop: int, tile: Any, shared: dict, _rows: dict, _image: Any) -> None:
        if "operand" not in shared:
            shared["operand"] = tile.sample_operand(shared["samples"], 0.5 * _EPSILON)
        back[start:stop] = _host(tile.rmatmat(shared["operand"]))

    source.map_reduce(write, {"samples": source.array_module.asarray(samples)}, {}, (1,))  # the products are rows: no sum
    return back


class _PassBudget(Exception):
    """A second-start solve used the first start's count of passes without converging: abandoned, not refused."""


def noise_floor(squares: F64Array, smallest_variance: F64Array, residual_dimension: float, entry_noise: float) -> float:
    """A lower bound on every noise variance a mean-field ascent reaches from ``entry_noise``, or 0 where none follows.

    The noise update is sigma^2 = (RSS + sum_j a_j v_j) / n' (a_j = ||x_j||^2, n' the residual dimension), and each
    member's variance under its q_j is at least its smallest conditional variance, v_j >= 1 / (1/V_j + a_j / s) with V_j
    its prior's smallest lattice variance and s the noise its sweep used. So the next noise is at least h(s) =
    (1/n') sum_j a_j V_j s / (s + a_j V_j): increasing in s, with h(s)/s decreasing from p_+ / n' (p_+ the members with
    a_j V_j > 0) to 0. Where p_+ > n', h has one positive fixed point s*, and s >= s* gives h(s) >= s*, s < s* gives
    h(s) > s: every noise the ascent reaches is at least min(entry_noise, s*). Where p_+ <= n' the bound is 0 (the
    likelihood alone keeps the noise from zero there, through the least-squares residual, which this bound does not
    form). s* is found by bisection on log s to float64 resolution."""
    weights = np.asarray(squares, dtype=np.float64) * np.asarray(smallest_variance, dtype=np.float64)
    weights = weights[weights > 0.0]
    dimension = float(residual_dimension)
    if weights.shape[0] <= dimension:
        return 0.0

    def excess(log_noise: float) -> float:
        return float(np.sum(weights / (np.exp(log_noise) + weights))) - dimension

    # sum_j w_j / (s + w_j) falls from p_+ > n' to 0, and each term is at most W / (s + W) (W the largest w): at
    # s = W (p_+ - n') / n' the sum is at most p_+ W / (s + W) = n', so the root lies at or below it.
    high = float(np.log(float(np.max(weights)) * (weights.shape[0] - dimension) / dimension))
    low = high
    while excess(low) <= 0.0:
        low -= 1.0
    while high - low > _EPSILON * max(abs(high), 1.0):
        middle = 0.5 * (low + high)
        if excess(middle) > 0.0:
            low = middle
        else:
            high = middle
    return min(float(entry_noise), float(np.exp(low)))


def elbo_ceiling(residual_dimension: float, floor: float) -> float:
    """An upper bound on the ELBO at every noise >= ``floor``: ELBO <= log p(y | sigma^2) <= -(n'/2) log(2 pi sigma^2),
    the Gaussian density of the projected residual at zero residual (the prior integrates to one); inf at floor 0."""
    return -0.5 * float(residual_dimension) * float(np.log(2.0 * np.pi * floor)) if floor > 0.0 else np.inf


@dataclass
class SweepBudget:
    """The work budget of a coordinate-ascent solve, derived from its problem: every iteration that does not end the
    loop raises the ELBO by more than min(rho_k, tolerance) (a sweep's gain above its rounding rho_k, else the noise
    update's gain above the tolerance, which the next ELBO includes), and every ELBO the loop reaches is at most the
    ceiling C (``noise_floor``, ``elbo_ceiling``). So after the first sweep's ELBO E_1 the loop can take at most
    (C - E_1) / min_k min(rho_k, tolerance) more iterations; one past that contradicts the bound, and the loop ends
    unresolved there rather than run on. Where no ceiling is derived (C = inf) there is no finite budget, and the count
    of iterations is what the solve reports."""

    ceiling: float
    tolerance: float
    first: float | None = None
    step: float = np.inf
    iterations: int = 0

    def exhausted(self, elbo: float, rounding: float) -> bool:
        """Counts one iteration at ELBO ``elbo`` with rounding ``rounding``; True once the count passes the budget."""
        self.iterations += 1
        if self.first is None:
            self.first = float(elbo)
            return False
        self.step = min(self.step, float(rounding), self.tolerance)
        if not np.isfinite(self.ceiling) or not self.step > 0.0:
            return False
        return self.iterations - 1 > (self.ceiling - self.first) / self.step


@dataclass(eq=False)
class _ModelState:
    """One model's q and its scalars: the snapshot the oracle keeps of a model (a candidate fixed point, the best state,
    a fixed point's restore point), and nothing of any other model. ``sites`` are a binary model's sites
    (immutable, held by reference; None for a quantitative model), which name the metric its residual and moments
    belong to. Its arrays are charged to the shared ledger for as long as it lives (``_FullDataMeanField._charged``)."""

    mean: F64Array
    variance: F64Array
    shift: F64Array
    third: F64Array
    fourth: F64Array
    residual: F64Array
    noise: float
    effective: float
    mean_move: float
    noise_gain: float
    elbo: float
    version: int
    dimension: float
    sites: BernoulliSites | None = None
    correction: EvidenceCorrection | None = None

    @property
    def nbytes(self) -> int:
        return sum(int(getattr(self, name).nbytes) for name in _MODEL_STATE_ARRAYS)


@dataclass
class DivisorSearch:
    """The search for the noise divisor h at which ELBO + C is stationary in sigma^2: h = g, g = ``wanted`` being n' less twice C's
    slope in log sigma^2 at h's own fixed point.

    There the slope of ELBO + C in log sigma^2 is (h - g) / 2, and a larger h means a smaller sigma^2, so a step from h to g climbs. The gap
    g - h may grow on the way, where the sum is convex. Once a step has passed the maximum, a divisor on each side of it is known, and a
    step that would leave them goes to where the line through their gaps is 0."""

    below: tuple[float, float] | None = None
    above: tuple[float, float] | None = None

    def following(self, held: float, wanted: float) -> tuple[float, float]:
        """The next divisor, and what the step there gains in nats where the slope falls evenly to 0 over it."""
        gap = wanted - held
        if gap > 0.0:
            self.below = held, gap
        else:
            self.above = held, gap
        if self.below is not None and self.above is not None and not self.below[0] < wanted < self.above[0]:
            (low, up), (high, down) = self.below, self.above
            wanted = low + (high - low) * up / (up - down)
        return wanted, 0.25 * abs(gap * (wanted - held)) / held


_MODEL_STATE_ARRAYS = ("mean", "variance", "shift", "third", "fourth", "residual")
# The oracle's own live arrays per model beyond a model state's: over the members, the sites' precision
# and the metric's column squares (per member, per group, and the training mask's); over the samples, the metric's
# weights, root weights and targets, the training targets, the projected target and the cold start's residual.
_ORACLE_MEMBER_ARRAYS = ("site_precision", "member_squares", "group_squares", "training_squares")
_ORACLE_SAMPLE_ARRAYS = ("weights", "root", "targets", "training_targets", "projected_target", "cold_residual")


class _FullDataMeanField:
    # The keyword arguments a sibling oracle (the mode mixture's components, ``_mode_mixture``) is built with beside the
    # common ones: a subclass's own (``_GramMeanField``'s band).
    _siblings: dict = {}
    # The band whose factor preconditions the curvature's solves (``band_solve``); None: the dual solver answers them.
    solver_band: GramBand | None = None
    _factored: tuple[F64Array, F64Array, BandFactor] | None = None
    # Per model, the passes this oracle's empirical Bayes may spend (``fit_full_data``: what is left of ``EB_PASSES``
    # after the fit's earlier stages); None, a sibling oracle's, is unbounded (``__call__``).
    pass_allowance: I64Array | None = None

    """``scale_mixture_ep.FixedPoints`` on the full data by the mean-field route: each model's product
    q = prod_j q_j by coordinate ascent on the ELBO, one pass over the streamed LD blocks per sweep, with the noise
    stationary between sweeps (the ELBO and its maximizer over one q_j: ``mean_field``).

    Per block the tile's standardized columns are projected on the model's training rows and covariates,
    Xp_b = (I - H_m) X_b (``DualModels.complement``: H_m the projector of the training rows' covariates), and the
    sweep kernel runs over them with the residual r = y_P - Xp m carried across blocks; the pieces of a block
    are as wide as ``working_bytes`` allows two dense (n x width) arrays. ||xp_j||^2 are the dual solver's
    ``unit_squares``. The fixed point's linear responses (``_fixed_point``) take
    R^-1 = (diag(tau) + Xp'Xp / sigma^2)^-1 from the dual solver at the sites
    tau_j = 1/v_j - omega_j and the shifts m_j / v_j - h_j, at which its Gaussian is q's mean and precision
    (``DualGaussian.iterate``, ``posterior_solve``), and Xp'Xp c by two tile passes. No leave-block-out variance,
    no cavity information certificate: q's variances are its own.

    Tie members (several members on one column, ``tie_members``) are coordinates of their own: each has its own q_j,
    class prior and offset, and its column is its group's, signed. The dual solver sees each group's sites
    (``group_sites``), and the members' responses follow from the groups' by conditioning on the sum
    (``_member_solve``).

    Memory (p members, n samples, M models; float64). Live for the oracle's life, charged to the shared ledger
    (``memory_broker``) when the oracle is built: the state, five p x M arrays (mean, variance, shift, third and fourth
    central moments) and the n x M residuals; the sites and the metric's member arrays (``_ORACLE_MEMBER_ARRAYS``); and
    the metric's sample arrays (``_ORACLE_SAMPLE_ARRAYS``: a binary model's weights and working response go through
    the ledger with them). The cold start is a recipe, not a copy: zero moments or the caller's start means (held by
    reference), the start's sites, and the residual they leave. A snapshot is one model's state (``_ModelState``: five
    p-vectors, its residual and its sites), never every model's arrays: the entry state of a call (M of them, dropped
    when the call returns), each start's solved state per model (at most two per model, dropped with the call), the
    best state per model (kept), and each returned fixed point's restore point, whose arrays are the ones its
    responses read (the outer loop keeps a model's current and trial fixed points). Every snapshot is charged to the
    ledger for as long as it lives. On a CUDA device a sweep charges its per-model device arrays, the predictor-moment
    read sizes its pieces from what the ledger can grant, and the panel Grams are the ledger's cache
    (``device_sweep.PanelGrams``)."""

    def __init__(
        self, gaussian: DualGaussian, statistics: GenotypeSufficientStatistics, prior: ScaleMixturePrior, draw_count: int, working_bytes: int, seed: int,
        noise: F64Array, order_seed: int | None = None, start_mean: F64Array | None = None,
        sites: Sequence[BernoulliSites | None] | None = None, windows: BlockGrams | None = None,
    ) -> None:
        self.gaussian = gaussian
        self.prior = prior
        self.draw_count = int(draw_count)
        self.working_bytes = int(working_bytes)
        self.ties = TieGroups.from_tie_map(statistics.tie_map)
        if prior.variant_count != self.ties.member_count:
            raise ValueError("the prior must be over Stage 0's active rows (the tie members), in their order")
        self.grams = block_grams(statistics)
        # The Grams ``evidence`` takes C from, over blocks as narrow as the LD allows: its work is cubic in their width.
        self.windows = self.grams if windows is None else windows
        self._siblings = {**self._siblings, "windows": self.windows}
        # Each block's members in their order, and each member's group column within its block.
        self.member_blocks = tuple(np.flatnonzero(np.isin(self.ties.group, block)) for block in self.grams.blocks)
        if order_seed is not None:
            # A mixture component's sweep order (``fit_full_data``): each block's members in a random order, so coordinate
            # ascent can end in another mode between near-duplicate columns.
            order = np.random.default_rng([seed, order_seed])
            self.member_blocks = tuple(order.permutation(members) for members in self.member_blocks)
        self.sign = np.asarray(self.ties.sign, dtype=np.float64)
        model_count = gaussian.model_count
        self.model_count = model_count
        self.training = np.asarray(_host(gaussian.training), dtype=np.float64)
        self.sample_count = int(self.training.shape[0])
        self.training_counts = np.asarray(gaussian.training_counts, dtype=np.int64)
        self._broker = current_broker()
        if self._broker is not None:
            state_bytes = _FLOAT_BYTES * model_count * (
                (len(_MODEL_STATE_ARRAYS) - 1 + len(_ORACLE_MEMBER_ARRAYS)) * prior.variant_count
                + (1 + len(_ORACLE_SAMPLE_ARRAYS)) * self.sample_count
            )
            lease = self._broker.reserve(HOST, state_bytes, "the mean-field oracle's state")
            lease.release_with(self)
        # A binary model's sites (``binary_likelihood``): its metric is W = diag(omega) at unit noise, known,
        # rebuilt whenever its sites move; a quantitative model's is its training mask, fixed, over the noise the sweeps
        # update. Every metric-bound array (the projector, the column squares, the projected targets, the panel Grams)
        # is keyed by the sites.
        self.sites: list[BernoulliSites | None] = list(sites) if sites is not None else [None] * model_count
        if len(self.sites) != model_count:
            raise ValueError("sites needs one entry (None for a quantitative model) per model")
        self._training_targets = np.asarray(_host(gaussian.targets), dtype=np.float64).copy()
        self._training_squares = np.asarray(_host(gaussian.unit_squares), dtype=np.float64).copy()
        # A binary model's column squares per sites key: (its sites, weakly, the squares, their cache lease or None outside
        # a ledger's scope); ``_group_squares``. Their leases go with the oracle.
        self._square_cache: dict[bytes, tuple] = {}
        if gaussian.metric_key is not None:
            # The dual solver is in another oracle's binary metric: a quantitative model's squares are the mask's, which a
            # reweight never moves, and every binary model's come from its own sites below.
            binary_columns = [model for model, model_sites in enumerate(self.sites) if model_sites is not None]
            if len(binary_columns) != sum(1 for key in gaussian.metric_key if key is not None):
                raise ValueError("the dual solver's binary models must be this oracle's")
        self._install_metric()
        factor = np.asarray(_host(self.models.covariate_factor), dtype=np.float64)
        self.covariate_rank = np.array([int(np.count_nonzero(np.any(factor[model] != 0.0, axis=0))) for model in range(model_count)], dtype=np.int64)
        self.residual_dimension = self.training_counts - self.covariate_rank
        if np.any(self.residual_dimension <= 0):
            raise ValueError("a model's training rows do not outnumber its covariates' rank")
        # n' - 2 dC/dlog sigma^2, the divisor of the noise that maximizes ELBO + C (``evidence``), as last measured at a
        # fixed point; the sweeps hold it, so they ascend the ELBO tilted by a multiple of log sigma^2.
        self.noise_dimension = self.residual_dimension.astype(np.float64)
        self.corrections: list[EvidenceCorrection | None] = [None] * model_count
        self.wanted_dimension = self.noise_dimension.copy()
        # C's slopes at a binary model's last fixed point: per effect in h_j and in P_j, per training row in its weight at fixed P.
        self.site_slopes: list[tuple[F64Array, F64Array, F64Array] | None] = [None] * model_count
        self.class_index = np.asarray(prior.class_index, dtype=np.int64)
        self.noise = np.array(noise, dtype=np.float64, copy=True)
        self.noise[[model for model, model_sites in enumerate(self.sites) if model_sites is not None]] = 1.0
        count = prior.variant_count
        # These five and the residuals are out of date for the models in ``_swept``: ``_fetch_moments`` before reading or moving them.
        self.mean = np.zeros((count, model_count))
        self.variance = np.zeros((count, model_count))
        self.shift = np.zeros((count, model_count))
        self.third = np.zeros((count, model_count))
        self.fourth = np.zeros((count, model_count))
        self.residual = [self._start_residual(model) for model in range(model_count)]
        self.site_precision = np.zeros((count, model_count))
        self.effective = np.full(model_count, float(count))
        self.mean_move = np.full(model_count, np.inf)
        self.noise_gain = np.full(model_count, np.inf)
        self.elbo = np.full(model_count, -np.inf)
        self.refusals: list[str] = []
        self.refreshes = 0
        self.reweights = 0
        self.passes = 0
        # Each model's own passes over the store (its sweeps and its predictor-variance reads): a solve's work budget
        # counts its model's, whichever other models' sweeps share its launches (``_solve_models``).
        self.model_passes = np.zeros(model_count, dtype=np.int64)
        # Where the device sweep's members live, built at the first one, and the models being swept there with their
        # hyperparameters: their moments and residuals are on the devices until ``_fetch_moments``.
        self._layout: SweepLayout | None = None
        self._swept: tuple[dict[int, MixtureHyperparameters], PanelSweeps] | None = None
        self.version = 0
        # The curvature's posterior solves' last duals per (model, directions), their warm starts (``_posterior``).
        self._solve_starts = _SolveStarts()
        # Which state each model's column of the dual solver was last factored at (``_ensure``).
        self._solver_version = np.full(model_count, -1, dtype=np.int64)
        # Solves that ended at their derived work budget (``SweepBudget``), per model, with their reasons in refusals.
        self.unresolved = np.zeros(model_count, dtype=np.int64)
        # Whether a model's empirical Bayes has spent its ``pass_allowance`` (``__call__``).
        self.allowance_spent = np.zeros(model_count, dtype=bool)
        device = self._device_pool()
        self._panel_grams = PanelGrams(self._broker, device) if device is not None else PanelGrams()
        # The cold start (a recipe: zero moments or the start means, the start's sites, and the residual they leave) and
        # the entry noise.
        self._cold_mean = None if start_mean is None else np.asarray(start_mean, dtype=np.float64)
        self._cold_noise = self.noise.copy()
        self._cold_sites = list(self.sites)
        if start_mean is not None:
            # A data start (``_mode_mixture``'s ridge component): q's means there and the residual they leave.
            self.mean[...] = self._cold_mean
            for model in range(model_count):
                self.residual[model] = self._residual_of(model)
        self._cold_residual = [values.copy() for values in self.residual]
        # Each model's passes a solve from the cold start needs, as last measured (``_solved``): the first call's solve,
        # which starts there, then each cold solve's own (its passes where it converged, one more than it used where it
        # was abandoned); and the calls at which its budgeted cold solve was due, run or not.
        self._cold_need = np.zeros(model_count, dtype=np.int64)
        self._cold_calls = np.zeros(model_count, dtype=np.int64)
        # Each model's highest-ELBO refreshed state and its hyperparameters:
        # the outer loop's objective is not the ELBO and can end below a state it visited.
        self.best_elbo = np.full(model_count, -np.inf)
        self.best_state: list[_ModelState | None] = [None] * model_count
        self.best_hyperparameters: list[MixtureHyperparameters | None] = [None] * model_count
        # The last of each model's best states whose response had a factor, which stands again where a later one has none
        # (``_unanswered``).
        self._best_factored: list[tuple[float, _ModelState | None, MixtureHyperparameters | None]] = [(-np.inf, None, None)] * model_count
        # Each model's held fixed point (``_fixed_point``: its hyperparameters, its state and the point), and the held
        # state the model is at now (a fixed point's, or one ``_restore_state`` put back; None once a solve moves it):
        # where the two are one at the same hyperparameters, a call keeps the point (``__call__``). A fixed point's
        # restore puts back both records: a refused trial must not hide the accepted point it displaced.
        self._held: list[tuple[MixtureHyperparameters, _ModelState, FixedPoint] | None] = [None] * model_count
        self._at: list[_ModelState | None] = [None] * model_count

    # the metric: each model's likelihood weights

    @property
    def metric_key(self) -> tuple | None:
        """The binary models' sites keys (None for a quantitative model), or None where every model is quantitative."""
        if all(model_sites is None for model_sites in self.sites):
            return None
        return tuple(None if model_sites is None else model_sites.key for model_sites in self.sites)

    def _group_squares(self, model: int, model_sites: BernoulliSites | None) -> F64Array:
        """||xt_g||^2 per group in the model's metric: the mask's from the dual solver's construction, or a binary model's
        at its sites by one read (``dual_solve.column_squares``), held per sites for as long as anything holds those
        sites: the oracle's current and cold-start sites, and every snapshot's (``_ModelState.sites``, by reference),
        each such entry a cache lease of the host's ledger (dropped when a mandatory lease needs its bytes).

        A binary model's metric moves back to sites it has held before at every cold solve (the cold start's sites),
        every restore of an entry state, a candidate or the best state, and every ``_ensure`` of a fixed point a later
        trial moved: held only for the current sites, each move back read the store again for squares already formed,
        three products of the codes each (the weighted codes, their squares and the covariates' cross-products). The
        repository's public binary fit read them 68 times, 48 with them held."""
        if model_sites is None:
            return self._training_squares[:, model]
        key = model_sites.key
        entry = self._square_cache.get(key)
        if entry is not None:
            return entry[1]
        xp = self.gaussian.array_module
        single = DualModels(xp.asarray(model_sites.weights[:, None]), xp.zeros((self.gaussian.source.variant_count, 1)), self.gaussian.covariates, xp)
        held = np.asarray(_host(column_squares(self.gaussian.source, single, self.gaussian.count)), dtype=np.float64)[:, 0]
        # A copy of the entries: the ledger may evict one (``evict``, under its own lock) while they are read.
        for stale, (sites, _values, lease) in list(self._square_cache.items()):
            if sites() is None:
                self._square_cache.pop(stale, None)
                if lease is not None:
                    lease.release()
        lease = None
        if self._broker is not None:
            # The eviction holds the cache, not the oracle: a lease the ledger holds must not keep the oracle alive.
            cache = self._square_cache

            def evict() -> None:
                cache.pop(key, None)

            lease = self._broker.admit(HOST, int(held.nbytes), "a binary model's column squares at sites held", evict)
            if lease is None:
                return held
            lease.release_with(self)
        self._square_cache[key] = (weakref.ref(model_sites), held, lease)
        return held

    def _metric_arrays(self, sites: Sequence[BernoulliSites | None]) -> tuple[F64Array, F64Array, F64Array]:
        """(weights (n, M), targets (n, M), group squares (groups, M)) of the metric the ``sites`` define."""
        weights = self.training.copy()
        targets = self._training_targets.copy()
        squares = np.empty((self.ties.group_count, self.model_count))
        for model, model_sites in enumerate(sites):
            if model_sites is not None:
                weights[:, model] = model_sites.weights
                targets[:, model] = model_sites.response
            squares[:, model] = self._group_squares(model, model_sites)
        return weights, targets, squares

    def _install_metric(self) -> None:
        """Every metric-bound array at the current sites: the projector W's (``DualModels``, its covariate factor per
        model), the root weights, the targets, the members' squares, the projected targets, and a binary model's terms of
        L beside its Gaussian value (the sites' constant and the covariates' evidence)."""
        xp = self.gaussian.array_module
        self.weights, self.targets, self.group_squares = self._metric_arrays(self.sites)
        self.root = np.sqrt(self.weights)
        # The projector alone (unit noise): Xp and y_P do not move with the noise, which the sweeps update.
        self.models = DualModels(xp.asarray(self.weights), xp.zeros((self.gaussian.source.variant_count, self.model_count)), self.gaussian.covariates, xp)
        self.member_squares = self.group_squares[self.ties.group]
        projected = np.asarray(_host(self.models.complement(xp.asarray(self.root * self.targets), xp.arange(self.model_count))), dtype=np.float64)
        self.projected_targets = [np.ascontiguousarray(projected[:, model]) for model in range(self.model_count)]
        covariates = np.asarray(_host(self.gaussian.covariates), dtype=np.float64)
        self._bernoulli_offset = np.zeros(self.model_count)
        self._bernoulli_size = np.zeros(self.model_count)
        for model, model_sites in enumerate(self.sites):
            if model_sites is not None:
                evidence = covariate_evidence(model_sites.weights, covariates)
                self._bernoulli_offset[model] = model_sites.constant() + evidence
                self._bernoulli_size[model] = model_sites.constant_size() + abs(evidence)

    def _sync(self) -> None:
        """The dual solver in this oracle's metric (it is shared with the mixture's other oracles)."""
        key = self.metric_key
        if self.gaussian.metric_key != key:
            xp = self.gaussian.array_module
            self.gaussian.reweight(
                sample_weights=xp.asarray(self.weights), targets=xp.asarray(self.targets), unit_squares=xp.asarray(self.group_squares), key=key,
            )
            self.version += 1

    def _reweight(self, model: int, sites: BernoulliSites) -> None:
        """A binary model's new sites with q held (``binary_likelihood``): the metric moves and the residual is q's in it."""
        self._move_sites(model, sites)
        self.residual[model], = self._sample_residuals([model])
        self.reweights += 1

    def _dense_columns(self) -> int:
        """How many dense float64 columns of the design a read may form at once, three (n x width) arrays of them alive: the
        predictor variance's columns, their weighted copy and their projection, or a panel Gram build's members, one
        model's masked ones and the product's copy of these. They fit the host working set, and on a device what the shared
        ledger can grant there (``memory_broker``: the capacity less every live allocation, with the idle caches, the
        resident codes and the panel Grams, counted as reclaimable, since the ledger's allocator evicts them before it
        refuses); the device also holds what the host budget does not see (bench-sim scenario_014 [sim]: a 4.3 GB piece
        against 43 GB already held on a 48 GB A40). Outside a ledger's scope the device's free bytes and its pool's cached
        blocks, read at each call, stand in for the ledger."""
        column_bytes = 3 * self.sample_count * np.dtype(np.float64).itemsize
        available = self.working_bytes
        xp = self.gaussian.array_module
        if xp is not np:
            pool = self._device_pool()
            if pool is not None:
                available = min(available, self._broker.reclaimable(pool))
            else:
                free, _total = xp.cuda.runtime.memGetInfo()
                available = min(available, int(free) + int(xp.get_default_memory_pool().free_bytes()))
        return max(1, int(available // column_bytes))

    def _predictor_moments(self, model: int) -> tuple[F64Array, F64Array]:
        """A binary model's E eta_i and Var eta_i under q on its training rows (0 elsewhere; ``binary_likelihood``):
        z_i - r_i / sqrt(omega_i) and sum_g x_ig^2 V_g + ||F'c_i||^2, x_g the columns less their fit on the covariates in the
        metric, V_g the group's column's effect variance (its members' sum: each member is its own independent factor) and
        F F' = (C'WC)^+."""
        rows = self.training[:, model] > 0.0
        mean = np.where(rows, self.targets[:, model] - self.residual[model] / np.where(rows, self.root[:, model], 1.0), 0.0)
        explained, _image = self._predictor_products(model, self.variance[:, model], None)
        covariates = np.asarray(_host(self.gaussian.covariates), dtype=np.float64)
        factor = np.asarray(_host(self.models.covariate_factor[model]), dtype=np.float64)
        return mean, np.where(rows, explained + np.sum(np.square(covariates @ factor), axis=1), 0.0)

    def _beyond(self, model: int, mean: F64Array, variance: F64Array) -> Beyond:
        """Where C puts a binary model's sites beside q's predictor moments (``binary_likelihood``), from its slopes at the last fixed
        point (``site_slopes``): a = x xi and e = -a^2 - 2 x^2 p - 2 dC / d omega at fixed P. One read. A row's variance stays
        above 0, which the sum over the effects, right on average, doesn't promise for every row."""
        by_shift, by_precision, by_weight = self.site_slopes[model]
        rows = self.training[:, model] > 0.0
        squares, ahead = self._predictor_products(model, by_precision, by_shift)
        wider = np.where(rows, -np.square(ahead) - 2.0 * squares, 0.0)
        wider[rows] -= 2.0 * by_weight
        return Beyond(mean=ahead, variance=np.maximum(wider, _HALF_PRECISION * variance - variance), pull=self.weights[:, model] * ahead)

    def _predictor_products(self, model: int, by_square: F64Array, by_value: F64Array | None) -> tuple[F64Array, F64Array]:
        """sum_j x_ij^2 ``by_square``_j and sum_j x_ij ``by_value``_j on the training rows of a binary model (0 elsewhere), the columns
        less their fit on the covariates in its metric. One read of the store, the projected columns formed piece by piece."""
        rows = self.training[:, model] > 0.0
        safe = np.where(rows, self.root[:, model], 1.0)
        xp = self.gaussian.array_module
        by_square = xp.asarray(np.bincount(self.ties.group, weights=by_square, minlength=self.ties.group_count))
        if by_value is not None:
            by_value = xp.asarray(self._group_values(by_value[:, None])[:, 0])
        models = self.models
        root = xp.asarray(self.root[:, model])
        explained, image = xp.zeros(self.sample_count), xp.zeros(self.sample_count)
        for start, stop, tile in self.gaussian.source.blocks():
            width = self._dense_columns()
            for first in range(0, stop - start, width):
                last = min(first + width, stop - start)
                local = xp.arange(first, last, dtype=xp.int64)
                masked = xp.asarray(tile.columns(local), dtype=xp.float64) * root[:, None]
                projected = models.complement(masked, xp.full(last - first, model, dtype=xp.int64))
                del masked
                if by_value is not None:
                    image += projected @ by_value[start + first:start + last]
                explained += xp.square(projected) @ by_square[start + first:start + last]
                del projected
        self.passes += 1
        self.model_passes[model] += 1
        explained, image = (np.asarray(_host(values), dtype=np.float64) for values in (explained, image))
        return np.where(rows, explained / (safe * safe), 0.0), np.where(rows, image / safe, 0.0)

    # state

    def _device_pool(self) -> str | None:
        """The ledger's pool of the device the fit runs on, None on the host or outside a ledger's scope."""
        if self._broker is None or self.gaussian.array_module is np:
            return None
        pool = device_pool(int(self.gaussian.array_module.cuda.runtime.getDevice()))
        return pool if pool in self._broker.meters else None

    def _charged(self, state: _ModelState) -> _ModelState:
        """``state``'s arrays charged to the ledger for as long as the state lives."""
        if self._broker is not None:
            lease = self._broker.reserve(HOST, state.nbytes, "a mean-field model snapshot")
            lease.release_with(state)
        return state

    def _state(self, model: int) -> _ModelState:
        """Model ``model``'s state: copies of its columns and residual, its scalars, and its sites (by reference), under a
        number of its own: what the dual solver is factored at (``_ensure``)."""
        self.version += 1
        return self._charged(_ModelState(
            mean=self.mean[:, model].copy(), variance=self.variance[:, model].copy(), shift=self.shift[:, model].copy(),
            third=self.third[:, model].copy(), fourth=self.fourth[:, model].copy(), residual=self.residual[model].copy(),
            noise=float(self.noise[model]), effective=float(self.effective[model]), mean_move=float(self.mean_move[model]),
            noise_gain=float(self.noise_gain[model]), elbo=float(self.elbo[model]), version=self.version, sites=self.sites[model],
            dimension=float(self.noise_dimension[model]), correction=self.corrections[model],
        ))

    def _move_sites(self, model: int, sites: BernoulliSites | None) -> None:
        """Model ``model``'s metric at ``sites``: every metric-bound array rebuilt and the old metric's panels released."""
        if sites is not self.sites[model]:
            self.sites[model] = sites
            self._install_metric()
            self._panel_grams.drop(model)

    def _cold_state(self, model: int) -> None:
        """Model ``model`` back at the cold start (the recipe: zero moments or the start means, the start's sites, and
        their residual)."""
        self._move_sites(model, self._cold_sites[model])
        for name in ("variance", "shift", "third", "fourth"):
            getattr(self, name)[:, model] = 0.0
        self.mean[:, model] = 0.0 if self._cold_mean is None else self._cold_mean[:, model]
        self.residual[model] = self._cold_residual[model].copy()
        self.noise[model] = self._cold_noise[model]
        self.effective[model] = float(self.prior.variant_count)
        self.mean_move[model], self.noise_gain[model], self.elbo[model] = np.inf, np.inf, -np.inf
        self.site_precision[:, model] = 0.0

    def _restore_state(self, state: _ModelState, model: int) -> None:
        """Model ``model`` back at ``state``: its metric, columns and residual, its scalars, and its sites from them."""
        self._move_sites(model, state.sites)
        for name in _MODEL_STATE_ARRAYS[:-1]:
            getattr(self, name)[:, model] = getattr(state, name)
        self.residual[model] = state.residual.copy()
        self.noise[model], self.effective[model] = state.noise, state.effective
        self.mean_move[model], self.noise_gain[model], self.elbo[model] = state.mean_move, state.noise_gain, state.elbo
        self.noise_dimension[model], self.corrections[model] = state.dimension, state.correction
        self.site_precision[:, model] = self._sites(model)[1]
        self._at[model] = state

    def _rewind(self, state: _ModelState, model: int) -> None:
        """Model ``model`` back at an earlier state of the solve it is in, which goes on from there."""
        self._restore_state(state, model)
        self._at[model] = None

    def _ensure(self, state: _ModelState, model: int, alone: bool = False) -> None:
        """The dual solver's column of ``model`` at this fixed point's sites and metric before it answers for it (a later trial
        may have moved either). The other models' columns stand at the oracle's current sites and metrics or, ``alone``, have
        no variance, and no model's solves read another's. The oracle's own state stays where it was."""
        if self._solver_version[model] == state.version and state.sites is self.sites[model] and self.gaussian.metric_key == self.metric_key:
            return
        current = self.sites[model]
        moved = state.sites is not current
        if moved:
            self.sites[model] = state.sites
            self._install_metric()
        precision, noise = self.site_precision.copy(), self.noise.copy()
        omega = self.member_squares[:, model] / state.noise
        live = state.variance > 0.0
        with np.errstate(divide="ignore"):
            precision[:, model] = np.where(live, 1.0 / np.where(live, state.variance, 1.0), np.inf) - omega
        noise[model] = state.noise
        try:
            self._iterate(precision, noise, only=model if alone else None)
        finally:
            if moved:
                self.sites[model] = current
                self._install_metric()
        # The other models' columns are where the oracle stands, each at the state it was last put at.
        self._solver_version[:] = [-1 if at is None or alone else at.version for at in self._at]
        self._solver_version[model] = state.version

    def _responds(self, model: int, version: int) -> None:
        """A response of ``model``'s state ``version`` can be solved: where it is the model's best state, it may stay that."""
        best = self.best_state[model]
        if best is not None and best.version == version:
            self._best_factored[model] = self.best_elbo[model], best, self.best_hyperparameters[model]

    def _unanswered(self, state: _ModelState, model: int, reason: str) -> NoResponse:
        """The refusal of a state without responses. Nobody can judge it, so it isn't the best state."""
        if self.best_state[model] is state:
            self.best_elbo[model], self.best_state[model], self.best_hyperparameters[model] = self._best_factored[model]
        self.refusals.append(reason)
        return NoResponse(reason)

    def _answered(self, state: _ModelState, model: int, solve: Callable[[F64Array, float], F64Array]) -> Callable[[F64Array, float], F64Array]:
        """``solve`` (``_relative_solve``) with the dual solver at this fixed point's sites (``_ensure``). The first solve there
        makes the factor, so a factor that does not exist, or has no room, fails in either; NoResponse then, and this state is
        not the best one."""

        def answered(right: F64Array, relative_tolerance: float) -> F64Array:
            try:
                try:
                    self._ensure(state, model)
                    solution = solve(right, relative_tolerance)
                except (np.linalg.LinAlgError, MemoryError):
                    if self.model_count == 1:
                        raise
                    # What has no factor, or leaves no room for this one, may be another model's trial: once more with this model alone.
                    self._solver_version[:] = -1
                    self._ensure(state, model, alone=True)
                    solution = solve(right, relative_tolerance)
            except (np.linalg.LinAlgError, MemoryError) as error:
                # What the solver holds now is no state's factor.
                self._solver_version[:] = -1
                # The resolved sites are the dual solve's columns (``DualGaussian``): a trial far from the held point can resolve
                # more of them than the device holds, and is refused as one with no factor, so the outer loop halves. The
                # oracle's first points have nothing to fall back to.
                if isinstance(error, MemoryError):
                    if self.refreshes == 1:
                        raise
                    log(f"mean-field oracle: the trial's dual solve does not fit ({str(error).split(' | ')[0]}); the trial is refused")
                raise self._unanswered(state, model, f"the dual solver has no {'room' if isinstance(error, MemoryError) else 'factor'} at q's sites: {error}") from error
            self._responds(model, state.version)
            return solution

        return answered

    # the design, streamed

    def _member_pieces(self) -> Iterator[tuple[object, I64Array, I64Array]]:
        """(tile, members, their columns in the tile) per piece, the blocks and their members in order."""
        for (start, stop, tile), members in zip(self.gaussian.source.blocks(), self.member_blocks):
            for piece_start, piece_stop in self._pieces(members.shape[0]):
                piece = members[piece_start:piece_stop]
                yield tile, piece, self.ties.group[piece] - start

    def _group_values(self, values: F64Array) -> F64Array:
        """sum_j s_j v_j per group, for member values (p_members x r)."""
        grouped = np.zeros((self.ties.group_count,) + values.shape[1:])
        np.add.at(grouped, self.ties.group, self.sign.reshape((-1,) + (1,) * (values.ndim - 1)) * values)
        return grouped

    def _pieces(self, count: int) -> Iterator[tuple[int, int]]:
        """Column ranges of a block whose two dense (n x width) float64 arrays (the tile's columns and their
        projection) fit the working set."""
        width = max(1, self.working_bytes // (2 * self.sample_count * np.dtype(np.float64).itemsize))
        for start in range(0, count, width):
            yield start, min(start + width, count)

    def _metric(self, metric: tuple | None) -> tuple[DualModels, F64Array]:
        """(the projector, the root weights (n, M)): the current metric's, or a fixed point's own held one."""
        return (self.models, self.root) if metric is None else metric

    def _projected(self, tile, local: I64Array, model: int) -> F64Array:
        """Xt_b = (I - H) W^1/2 X_b on the tile's ``local`` columns (n x |local|, F-ordered). The columns are weighted where they
        lie, so beside the projection no other array of its size is held (``_pieces``)."""
        xp = self.gaussian.array_module
        columns = xp.asarray(tile.columns(xp.asarray(local)), dtype=xp.float64)
        columns *= xp.asarray(self.root[:, model])[:, None]
        projected = self.models.complement(columns, xp.full(local.shape[0], model, dtype=xp.int64))
        return np.asfortranarray(np.asarray(_host(projected), dtype=np.float64))

    def _image(self, coefficients: F64Array, model: int | Sequence[int], metric: tuple | None = None) -> F64Array:
        """Xp c (n x r) for c (p x r): the tiles' X_b c_b, weighted (the training mask, or W^1/2) and projected, in one
        ``model``'s metric or each column in its own of r models."""
        models, root = self._metric(metric)
        xp = self.gaussian.array_module
        image = _times(self.gaussian.source, self._group_values(np.asarray(coefficients, dtype=np.float64)))
        masked = image * xp.asarray(root[:, model].reshape(self.sample_count, -1))
        columns = np.array(np.broadcast_to(model, image.shape[1]), dtype=np.int64)
        return np.asarray(_host(models.complement(masked, xp.asarray(columns))), dtype=np.float64)

    def _group_back(self, samples: F64Array, model: int, metric: tuple | None = None) -> F64Array:
        """Xp' u over the groups for u (n x r): (I - H) and the weights (the training mask, or W^1/2), then X' u."""
        models, root = self._metric(metric)
        xp = self.gaussian.array_module
        projected = models.complement(xp.asarray(samples, dtype=xp.float64), xp.full(samples.shape[1], model, dtype=xp.int64))
        return _transposed_times(self.gaussian.source, projected * xp.asarray(root[:, model:model + 1]))

    def _back(self, samples: F64Array, model: int, metric: tuple | None = None) -> F64Array:
        """Xp' u over the members (p x r), each its group's, signed."""
        return self.sign[:, None] * self._group_back(samples, model, metric)[self.ties.group]

    # what the fixed point reads of the design: the sample-space route's by tile passes (``_GramMeanField``: the band's)

    def _start_residual(self, model: int) -> F64Array:
        """The residual at zero means: y_P."""
        return self.projected_targets[model].copy()

    def _sample_residuals(self, models: Sequence[int]) -> list[F64Array]:
        """y_P - Xp m at the current means of each of ``models``: one read of the store."""
        images = self._image(self.mean[:, models], models)
        return [self.projected_targets[model] - image for model, image in zip(models, images.T, strict=True)]

    def _residual_of(self, model: int) -> F64Array:
        """The residual at the model's current means."""
        return self._sample_residuals([model])[0]

    def factor_band(self, band: GramBand) -> Lease | None:
        """Precondition the curvature's solves by ``band``'s factor where host memory holds one; the charge for it, which the
        caller ends with the outer loop: what is held of the fit after that asks for no curvature."""
        size, lease = BandFactor.nbytes(band), None
        if self._broker is not None:
            if size > self._broker.reclaimable(HOST):
                log(f"mean-field oracle: the band's factor needs {size / 1e9:.1f} GB, over what the host has left: the dual solver answers the curvature")
                return None
            lease = self._broker.reserve(HOST, size, "the band's factor")
        self.solver_band = band
        return lease

    def _inverse_form(
        self, right: F64Array, split: MemberSplit, omega: F64Array, noise: float, model: int, metric: tuple, tolerance: float, columns_too: bool,
    ) -> tuple[F64Array, F64Array | None]:
        """T'R^-1 T for member columns T, R = diag(1/v - omega) + Xp'Xp / sigma^2 (``band_solve.inverse_form``), and R^-1 T if
        asked: the members given their groups' sums, and the groups' form over the samples."""
        started = time.perf_counter()
        grouped = np.zeros((self.ties.group_count, right.shape[1]))
        np.add.at(grouped, self.ties.group, split.weight[:, None] * right)
        group_omega = np.zeros(self.ties.group_count)
        group_omega[self.ties.group] = omega
        precision = np.where(np.isfinite(split.group_precision), split.group_precision, 0.0)
        diagonal = np.abs(split.group_precision) + group_omega
        if self._factored is None or not np.array_equal(self._factored[0], diagonal) or not np.array_equal(self._factored[1], group_omega):
            # C's slope and the curvature of one fixed point read one factor. The last one's goes first: two may not fit.
            self._factored = None
            self._factored = diagonal, group_omega, BandFactor(self.solver_band, diagonal, group_omega)
        factor = self._factored[2]
        factored = time.perf_counter()
        models, root = metric
        source, xp = self.gaussian.source, self.gaussian.array_module
        weight = xp.asarray(root[:, model])[:, None]
        leases: list[Lease] = []

        def product(values: F64Array) -> F64Array:
            if self._broker is not None:
                leases.append(self._broker.reserve(HOST, 2 * values.nbytes, "the band solve's blocks"))  # (Q, M^-1 Q) of this step
            image = _times(source, values)
            projected = weight * models.complement(image * weight, xp.full(values.shape[1], model, dtype=xp.int64))
            return precision[:, None] * values + _transposed_times(source, projected) / noise

        try:
            form, rank, products, solved = inverse_form(product, factor.solve, grouped, tolerance, columns_too)
        finally:
            for lease in leases:
                lease.release()
        timing(
            "curvature_form", time.perf_counter() - started, factor=factored - started, columns=right.shape[1], rank=rank,
            products=products, coupling=factor.coupling, wider=int(np.count_nonzero(split.group_precision < 0.0)),
        )
        own = split.conditional(right)
        return right.T @ own + form, None if solved is None else own + split.weight[:, None] * solved[self.ties.group]

    def _gram_product(self, columns: F64Array, model: int, metric: tuple | None = None) -> F64Array:
        """Xp'Xp c over the members (members x r), each group's column once, signed."""
        return self._back(self._image(columns, model, metric), model, metric)

    def _fitted_square(self, values: F64Array, model: int) -> float:
        """||Xp d||^2 for a member vector d."""
        return float(np.sum(np.square(self._image(np.asarray(values, dtype=np.float64)[:, None], model))))

    def _response_products(self, residual: F64Array, columns: F64Array, model: int, metric: tuple | None = None) -> tuple[F64Array, F64Array]:
        """(Xp'Xp c over the members, r'Xp c) for member columns c, from one image X c (one genotype pass fewer than
        the two separately). Its line with the response solve's (``_relative_solve``) splits a curvature's response
        (``scale_mixture_ep``'s ``eb curvature:`` line): the rest is the outer loop's own algebra over the variants."""
        started = time.perf_counter()
        image = self._image(columns, model, metric)
        products = self._back(image, model, metric), residual @ image
        timing("response_products", time.perf_counter() - started, columns=np.shape(columns)[1])
        return products

    # the sweeps

    def _sweep(self, model: int, hyperparameters: MixtureHyperparameters) -> tuple[float, float, float, float]:
        """One sweep of ``model`` on the host: (divergence, weighted variance, residual square, sizes)."""
        prior = self.prior
        log_density = np.ascontiguousarray(class_log_density(prior, hyperparameters.coefficients))
        scales = log_scale(prior, hyperparameters.coefficients)
        divergence = weighted_variance = sizes = 0.0
        residual = self.residual[model]
        noise = float(self.noise[model])
        for tile, rows, local in self._member_pieces():
                projected = self._projected(tile, local, model)
                projected *= self.sign[rows]
                log_node_variance = scales[rows][:, None] + prior.log_variance_grid[None, :]
                with np.errstate(over="ignore"):
                    node_variance = np.exp(log_node_variance)
                mean, variance, shift, third, fourth = (np.ascontiguousarray(values[rows, model]) for values in (self.mean, self.variance, self.shift, self.third, self.fourth))
                part = host_sweep(
                    projected, np.ascontiguousarray(self.member_squares[rows, model]), np.arange(rows.shape[0], dtype=np.int64), self.class_index[rows],
                    log_density, node_variance, log_node_variance, noise, mean, residual, variance, shift, third, fourth,
                    np.arange(rows.shape[0], dtype=np.int64),
                )
                for values, piece in ((self.mean, mean), (self.variance, variance), (self.shift, shift), (self.third, third), (self.fourth, fourth)):
                    values[rows, model] = piece
                divergence += part[0]
                weighted_variance += part[1]
                sizes += part[3]
        self.passes += 1
        self.model_passes[model] += 1
        return divergence, weighted_variance, float(residual @ residual), sizes

    def _panel_sweeps(self, requests: dict[int, MixtureHyperparameters], kernels: Any = None) -> dict[int, tuple[float, float, float, float]]:
        """One sweep of each requested model (model -> its hyperparameters) on the store's codes, all of them in one
        pass over the blocks, on the device that holds each block's codes (``device_sweep.PanelSweeps``, which keeps the
        moments there from one request to the next of the same models: ``_fetch_moments``); each model's (divergence,
        weighted variance, residual square, sizes) as ``_sweep``'s. ``kernels`` are the CUDA kernels unless given.

        A model's sweep reads and moves only its own columns, residual, mask, sites and noise, and its arithmetic is the
        same whichever models share its launches. The batched pass is one read of the store (``passes``) and one pass
        of each of its models (``model_passes``)."""
        xp, source, prior = self.gaussian.array_module, self.gaussian.source, self.prior
        models = sorted(requests)
        if self._swept is None or sorted(self._swept[0]) != models or any(self._swept[0][model] is not requests[model] for model in models):
            self._fetch_moments()
            if self._layout is None:
                self._layout = SweepLayout(
                    xp, block_devices(source, xp), self.member_blocks, source.block_bounds, self.ties.group, self.sign, self.class_index, self._pieces,
                    self.gaussian.covariates,
                )
            self._swept = dict(requests), PanelSweeps(
                xp, CudaPanelKernels(xp, prior.grid_size) if kernels is None else kernels, self._layout, grams=self._panel_grams,
                keys=[(model, b"" if self.sites[model] is None else self.sites[model].key) for model in models], masks=self.root[:, models].T,
                residuals=np.stack([self.residual[model] for model in models]),
                log_density=np.stack([class_log_density(prior, requests[model].coefficients) for model in models]),
                grid=np.asarray(prior.log_variance_grid, dtype=np.float64),
                log_scale=np.column_stack([log_scale(prior, requests[model].coefficients) for model in models]),
                squares=self.member_squares[:, models], mean=self.mean[:, models],
                # The host sweep's own whiteners (``dual_solve.covariate_whitener``), so its rank cutoff and its rounding.
                covariate_factors=[self.models.covariate_factor[model] for model in models], gram_columns=lambda: max(PANEL, self._dense_columns() // PANEL * PANEL),
                every_panel=not self.gaussian.panels_checked[models].all(),
            )
        # A sweep that fails leaves the oracle's moments and residuals where they were, never the devices' half-swept ones.
        swept, self._swept = self._swept, None
        with contextlib.closing(native_blocks(source, xp)) as tiles:
            residuals, totals = swept[1].sweep(tiles, self.noise[models])
        self._swept = swept
        # A model whose sweep is not finite is refused, and its check says nothing.
        self.gaussian.panels_checked[models] |= np.isfinite(totals).all(axis=1) & np.isfinite(residuals).all(axis=1)
        self.passes += 1
        self.model_passes[models] += 1
        return {
            model: (float(divergence), float(weighted_variance), float(residual @ residual), float(sizes))
            for model, residual, (divergence, weighted_variance, sizes) in zip(models, residuals, totals)
        }

    def _fetch_moments(self) -> None:
        """The moments and residuals of the models swept on the devices, on the host: before anything there reads or moves
        them (a solve's end, a binary model's site update)."""
        if self._swept is not None:
            requests, sweeps = self._swept
            self._swept = None
            for name, values in sweeps.moments().items():
                getattr(self, name)[:, sorted(requests)] = values
            for model, values in zip(sorted(requests), sweeps.residuals()):
                self.residual[model] = values

    def _check_residuals(self, models: Sequence[int]) -> None:
        """After a device route's solves of ``models``, solved or refused: each residual its sweeps carried is y_P - Xp m at
        the means they left, by one pass of products no sweep kernel has a part in. Sweeps after an error in the carried
        residual solve for targets off by it, and their ELBO still rises, so no later sweep would tell. Rounding is far
        below half the digits of y_P, the bound here; a residual off by more, or not finite where the means are, is a
        kernel's or the card's fault, which no smaller step mends, so it ends the fit instead of refusing the trial.
        Means that are not finite are the sweeps' own refusal. A round whose every cold solve is skipped has no models."""
        if self._layout is None or not models:
            return
        started = time.perf_counter()
        residuals = self._sample_residuals(models)
        seconds = time.perf_counter() - started
        timing("residual_check", seconds, models=len(models), per_model=seconds / len(models))
        for model, residual in zip(models, residuals, strict=True):
            size, off = float(np.linalg.norm(self.projected_targets[model])), float(np.linalg.norm(self.residual[model] - residual))
            if np.all(np.isfinite(residual)) and not off <= np.sqrt(_EPSILON) * size:
                raise RuntimeError(f"model {model}: the device sweeps' residual is not that of their means (off by {off / size:.3g} of the targets)")

    def _sweeps(self, requests: dict[int, MixtureHyperparameters]) -> dict[int, tuple[float, float, float, float] | BaseException]:
        """One sweep of each requested model: on a device, every one in one batched pass (``_panel_sweeps``); else each
        model's own (``_sweep``), a model's refusal (FloatingPointError, ZeroDivisionError) its outcome, the others
        swept."""
        if self.gaussian.array_module is not np:
            return self._panel_sweeps(requests)
        outcomes: dict[int, tuple[float, float, float, float] | BaseException] = {}
        for model, hyperparameters in requests.items():
            try:
                outcomes[model] = self._sweep(model, hyperparameters)
            except (FloatingPointError, ZeroDivisionError) as error:
                outcomes[model] = error
        return outcomes

    def _elbo(self, model: int, divergence: float, weighted_variance: float, residual_square: float, sizes: float) -> tuple[float, float]:
        """This model's ELBO after a sweep and its rounding bound: a binary model's quadratic objective at unit
        noise, its sites' constant and covariate evidence added."""
        if self.sites[model] is not None:
            fit_term = 0.5 * (residual_square + weighted_variance)
            value = -fit_term - divergence + float(self._bernoulli_offset[model])
            summands = 2 * self.prior.variant_count + 2 * int(self.training_counts[model]) + 1
            return value, (self.prior.grid_size + 1 + summands) * _EPSILON * (fit_term + sizes + float(self._bernoulli_size[model]))
        noise = float(self.noise[model])
        residual_term = 0.5 * float(self.noise_dimension[model]) * float(np.log(2.0 * np.pi * noise))
        fit_term = (residual_square + weighted_variance) / (2.0 * noise)
        value = -residual_term - fit_term - divergence
        summands = 2 * self.prior.variant_count + int(self.training_counts[model])
        return value, (self.prior.grid_size + 1 + summands) * _EPSILON * (abs(residual_term) + fit_term + sizes)

    @property
    def _first_order_tolerance(self) -> float:
        """The nats the ELBO may still gain where C and the evidence's gradient are read: both are of first order in what is left
        of q, the noise and the sites, where the ELBO is of second, so tau nats left move them by about sqrt(tau)."""
        return min(0.5 / self.draw_count, max((0.5 / self.draw_count) ** 2, _HALF_PRECISION))

    def _correct(self, model: int) -> None:
        """C at the sweeps' end, and the ELBO with it: the true ELBO, without the sweeps' tilt, plus C."""
        noise, started, model_sites = float(self.noise[model]), time.perf_counter(), self.sites[model]
        correction = evidence_correction(
            self.windows, self.ties, self.member_squares[:, model] / noise, self.mean[:, model], self.variance[:, model], self.shift[:, model],
            float(self.residual_dimension[model]), max((0.5 / self.draw_count) ** 2, _EPSILON), self.working_bytes, start=self.corrections[model],
            weights=self._relative_weights(model),
        )
        timing("evidence_correction", time.perf_counter() - started, model=model, nats=correction.value, windows=len(correction.levels))
        tilt = 0.5 * (self.noise_dimension[model] - self.residual_dimension[model]) * float(np.log(2.0 * np.pi * noise))
        if model_sites is not None:
            tilt = model_sites.outside
        self.corrections[model] = correction
        self.elbo[model] += tilt + correction.value

    def _relative_weights(self, model: int) -> F64Array | None:
        """A binary model's weights on its training rows over their mean, for C; None where every row weighs the same."""
        model_sites = self.sites[model]
        if model_sites is None:
            return None
        weights = model_sites.weights[model_sites.training]
        return weights / float(np.mean(weights))

    def _sweep_budget(self, model: int, hyperparameters: MixtureHyperparameters) -> SweepBudget:
        """This solve's work budget (``SweepBudget``): the ELBO ceiling at the noise floor from the prior's smallest
        lattice variance per member at these hyperparameters; a binary model's has no ceiling, since its
        covariates' flat prior has no total mass."""
        if self.sites[model] is not None:
            return SweepBudget(ceiling=np.inf, tolerance=0.5 / self.draw_count)
        smallest = np.exp(log_scale(self.prior, hyperparameters.coefficients) + float(np.min(self.prior.log_variance_grid)))
        floor = noise_floor(self.member_squares[:, model], smallest, float(self.noise_dimension[model]), float(self.noise[model]))
        return SweepBudget(ceiling=elbo_ceiling(float(self.noise_dimension[model]), floor), tolerance=0.5 / self.draw_count)

    def _solve_models(
        self, models: Sequence[int], hyperparameters: Sequence[MixtureHyperparameters], budgets: Sequence[int | None],
    ) -> list[BaseException | None]:
        """The solve (``_solve_steps``) of each of ``models`` (their pass budgets in ``budgets``, in the same order;
        ``hyperparameters`` every model's), side by side: at each round every solve still running asks for its next sweep,
        and the round's sweeps run as one (``_sweeps``). A solve reads and moves only its model's columns, residual, sites
        and noise, and its pass budget counts its model's passes, so each model reaches the state it reaches alone, in as
        many sweeps. Returns each model's outcome: None where it ended solved, else what it raised (``_PassBudget``, or a
        refusal's FloatingPointError or ZeroDivisionError). A device's residuals are checked (``_check_residuals``)."""
        outcomes: dict[int, BaseException | None] = {}
        solves = {model: self._solve_steps(model, hyperparameters[model], budget) for model, budget in zip(models, budgets)}
        swept: dict[int, Any] = {model: None for model in models}
        try:
            while solves:
                for model in list(solves):
                    try:
                        solves[model].send(swept.pop(model))
                    except StopIteration:
                        outcomes[model] = None
                        del solves[model]
                    except (_PassBudget, FloatingPointError, ZeroDivisionError) as error:
                        outcomes[model] = error
                        del solves[model]
                if solves:
                    for model, outcome in self._sweeps({model: hyperparameters[model] for model in solves}).items():
                        if isinstance(outcome, BaseException):
                            outcomes[model] = outcome
                            solves.pop(model).close()
                        else:
                            swept[model] = outcome
        finally:
            self._fetch_moments()
        self._check_residuals(models)
        return [outcomes[model] for model in models]

    def _solve_steps(
        self, model: int, hyperparameters: MixtureHyperparameters, pass_budget: int | None,
    ) -> Generator[None, tuple[float, float, float, float], None]:
        """One model's solve: sweeps at the current noise, the noise moving to its stationary value between them, until the
        sweeps' measured remainder (the geometric extrapolation of the last two gains) plus the noise's pending gain is
        within the tolerance, or the solve's derived work budget (``SweepBudget``) is spent, which raises
        ``FloatingPointError`` (the trial is refused, counted in ``unresolved``, and never reported solved).
        ``pass_budget`` caps the model's own passes (``model_passes``): ``_PassBudget`` where they are spent.

        A generator: it yields where it needs its model's next sweep and is sent the sweep's (divergence, weighted
        variance, residual square, sizes), so that one round's sweeps of several models can run as one."""
        tolerance = self._first_order_tolerance
        elbo: float | None = None
        gain: float | None = None
        previous_gain: float | None = None
        pending_noise: float | None = None
        passes_at_entry = int(self.model_passes[model])
        budget = self._sweep_budget(model, hyperparameters)
        started = time.perf_counter()
        sweeps = 0
        ascent = SiteAscent(tolerance)

        def done(outcome: str) -> None:
            seconds = time.perf_counter() - started
            passes = int(self.model_passes[model]) - passes_at_entry
            log(f"mean-field solve: model {model} {outcome} after {sweeps} sweeps in {seconds:.1f} s, {passes} passes")
            timing("mean_field_solve", seconds, model=model, outcome=outcome, sweeps=sweeps, **({"per_sweep": seconds / sweeps} if sweeps else {}))

        while True:
            if pass_budget is not None and int(self.model_passes[model]) - passes_at_entry >= pass_budget:
                raise _PassBudget()
            if pending_noise is not None:
                elbo = elbo + float(self.noise_gain[model]) if elbo is not None else None
                self.noise[model] = pending_noise
            divergence, weighted_variance, residual_square, sizes = yield
            sweeps += 1
            if not (np.isfinite(divergence) and np.isfinite(weighted_variance) and np.isfinite(residual_square)):
                raise FloatingPointError(f"model {model}: a mean-field sweep is not finite")
            value, rounding = self._elbo(model, divergence, weighted_variance, residual_square, sizes)
            if self.sites[model] is None:
                pending_noise = (residual_square + weighted_variance) / float(self.noise_dimension[model])
                self.noise_gain[model] = noise_gain(pending_noise, float(self.noise[model]), self.noise_dimension[model], 0)
            else:
                # A binary model's noise is known (1); its sites' update is taken at the fixed point below.
                self.noise_gain[model] = 0.0
            gain = (value - elbo) if elbo is not None else None
            elbo = value
            if gain is not None and gain < -rounding:
                raise FloatingPointError(f"model {model}: a mean-field sweep lowered the ELBO by {-gain:.3g} nats: the bound's ascent is broken")
            self.elbo[model] = value
            if gain is None:
                remaining = np.inf
            elif gain <= rounding:
                remaining = 0.0
            elif previous_gain is not None and previous_gain > 0.0:
                rate = gain / previous_gain
                remaining = gain * rate / (1.0 - rate) if rate < 1.0 else np.inf
            else:
                remaining = np.inf
            if gain is not None:
                previous_gain = max(float(gain), 0.0)
            self.mean_move[model] = 2.0 * remaining
            if remaining + float(self.noise_gain[model]) <= tolerance:
                model_sites = self.sites[model]
                if model_sites is None:
                    self._correct(model)
                    done("solved")
                    return
                # A binary model at its fixed point for these sites: the joint fixed point, or the next sites, at one
                # read for the predictor variances.
                self._fetch_moments()
                following = ascent.advance(
                    model_sites, value, rounding, self._predictor_moments(model), remaining,
                    lambda: self._state(model), lambda state: self._rewind(state, model),
                )
                if following is None:
                    self.noise_gain[model] = ascent.pending
                    self.elbo[model] = ascent.bound
                    self._correct(model)
                    done("solved")
                    return
                self._reweight(model, following)
                elbo = ascent.bound
                gain = previous_gain = None
            if budget.exhausted(value, rounding):
                self.unresolved[model] += 1
                done("unresolved")
                raise FloatingPointError(
                    f"model {model}: the mean-field solve spent its derived work budget ({budget.iterations} iterations against the ELBO "
                    f"ceiling {budget.ceiling:.6g} from {budget.first:.6g} in steps of at least {budget.step:.3g}) with {remaining:.3g} nats "
                    "extrapolated to go: unresolved"
                )

    def _iterate(self, site_precision: F64Array, noise: F64Array, only: int | None = None) -> None:
        """The dual solver at q's precision: sites tau = 1/v - omega per member (identity ties), whose Gaussian has precision
        diag(tau) + Xp'Xp / sigma^2 = R. q's mean is the oracle's, so the solver is given no shift, solves for none and reads
        nothing here: a model's first response solves its factor (``DualGaussian.posterior_solve``). ``only`` gives one model
        its sites: the others' columns then have no variance."""
        columns = np.arange(self.model_count) if only is None else np.array([only])
        group_precision = np.full((self.ties.group_count, self.model_count), np.inf)
        sites = site_precision[:, columns]
        group_precision[:, columns] = group_sites(self.ties, sites, np.zeros_like(sites))[0]
        self._sync()
        self.gaussian.iterate(
            site_precision=group_precision, noise_variance=noise, probe_residual_ratio=_HALF_PRECISION,
            # q's sites: a scale-mixture member's variance can exceed 1 / omega (its tau is then negative), so R is a
            # linear response's precision, symmetric and nonsingular, and not always a Gaussian's.
            indefinite_core=True,
        )

    def _sites(self, model: int) -> tuple[F64Array, F64Array, np.ndarray]:
        omega = self.member_squares[:, model] / float(self.noise[model])
        variance = self.variance[:, model]
        live = variance > 0.0
        with np.errstate(divide="ignore"):
            tau = np.where(live, 1.0 / np.where(live, variance, 1.0), np.inf) - omega
        return omega, tau, live

    def __call__(self, hyperparameters: Sequence[MixtureHyperparameters]) -> list[FixedPoint | None]:
        """Each model's fixed point of the higher ELBO between the solve from the carried state and the solve from the
        start (coordinate ascent has several fixed points at one x; the latter is not
        run where it is known to need more passes than its budget, ``_solved``). The dual solver is factored at q's
        sites when a fixed point's response first asks for it (``_ensure``): a trial refused before that never does.

        A model at a fixed point this oracle returned for it, asked at the same hyperparameters, keeps that point
        unsolved while other models are solved: the outer loop of a joint fit asks every model at each call, a model
        whose fit has ended or that waits included (``scale_mixture_ep.fit_hyperparameters``). Restoring an accepted
        point after a refused trial restores its held record too; the trial's record cannot make that accepted point
        look unsolved. Both the state identity and the hyperparameters must match: another state's basin at the same
        hyperparameters is not interchangeable. A call where every model is so solves them all, as before: the outer
        loop's last call, which leaves the oracle at the returned points by solving there once more (without it the
        returned point can sit below a best-ELBO state and its certificate is withheld).

        A model whose passes have reached its ``pass_allowance`` (``EB_PASSES``) is refused every trial after this
        oracle's first call (None, as a trial with no fixed point), and is solved again only at the point it holds: the
        outer loop halves, polishes and plans once more against refusals that cost no sweep, then returns the model
        uncertified (``scale_mixture_ep.fit_hyperparameters``), and the fit returns its best-ELBO state
        (``restore_best``). Its first refusal is logged, counted in ``unresolved`` and marked in ``allowance_spent``
        (``fit_full_data`` gives the certificate its reason)."""
        _collect_cycles()
        self._solve_starts.age()
        at_held = [
            model for model, (point, state) in enumerate(zip(self._held, self._at))
            if point is not None and state is point[1]
            and np.array_equal(point[0].coefficients, hyperparameters[model].coefficients)
            and np.array_equal(point[0].log_smoothing, hyperparameters[model].log_smoothing)
        ]
        held = at_held if len(at_held) < self.model_count else []
        ended = [] if self.pass_allowance is None or self.refreshes == 0 else [
            model for model in range(self.model_count)
            if model not in at_held and int(self.model_passes[model]) >= int(self.pass_allowance[model])
        ]
        for model in ended:
            if not self.allowance_spent[model]:
                self.allowance_spent[model] = True
                self.unresolved[model] += 1
                log(
                    f"mean-field oracle: model {model} has spent its empirical Bayes allowance ({int(self.model_passes[model])} sweeps in this stage, "
                    f"{EB_PASSES} over the fit's stages) without certifying: its trials are refused from here"
                )
        solving = [model for model in range(self.model_count) if model not in held and model not in ended]
        if held:
            log(f"mean-field oracle: models {', '.join(str(model) for model in held)} keep their fixed points; solving {', '.join(str(model) for model in solving)}")
        if not solving:
            return [self._held[model][2] if model in held else None for model in range(self.model_count)]
        entry = self._solved(hyperparameters, solving)
        if entry is None:
            return [None] * self.model_count
        self.refreshes += 1
        records = list(self._held)
        refused = self._settle_noise(hyperparameters, solving)
        for model, state in zip(solving, entry):
            if model in refused:
                self._restore_state(state, model)
                self._held[model] = records[model]
        del entry
        for model in solving:
            if model not in refused and self.elbo[model] > self.best_elbo[model]:
                self.best_elbo[model], self.best_state[model], self.best_hyperparameters[model] = self.elbo[model], self._at[model], hyperparameters[model]
                # The slope may have factored this state before it was the best one.
                self._responds(model, int(self._solver_version[model]))
        return [None if model in ended or model in refused else self._held[model][2] for model in range(self.model_count)]

    def _settle_noise(self, hyperparameters: Sequence[MixtureHyperparameters], solving: Sequence[int]) -> set[int]:
        """The noise's divisor (``DivisorSearch``), or where a binary model's sites are built, and the fixed point solved in turn, until
        what the next change can gain is within ``_first_order_tolerance`` (for the sites their own bound, ``BernoulliSites.updated``).
        The sites have no end where a change gains more than the last one did and the objective has not risen. Returns the models refused,
        for that or because C's slope, a response, has no solution there (``_unanswered``); the others settle without them."""
        searches = {model: DivisorSearch() for model in solving}
        last = {model: (np.inf, -np.inf) for model in solving}
        asked, refused = list(solving), set()

        def refuse(model: int, error: BaseException) -> None:
            refused.add(model)
            if not isinstance(error, NoResponse):
                self.refusals.append(str(error))

        def settles(model: int) -> bool:
            self._fixed_point(model, hyperparameters[model])
            held, wanted = float(self.noise_dimension[model]), float(self.wanted_dimension[model])
            model_sites = self.sites[model]
            if model_sites is not None:
                moments = self._predictor_moments(model)
                following, _correction, gain = replace(model_sites, beyond=self._beyond(model, *moments)).updated(*moments)
                if gain <= self._first_order_tolerance:
                    return True
                if not (gain < last[model][0] or float(self.elbo[model]) > last[model][1]):
                    raise FloatingPointError(f"model {model}: the sites do not settle on the objective with C")
                last[model] = gain, float(self.elbo[model])
                self._reweight(model, following)
                return False
            following, gain = searches[model].following(held, wanted)
            if gain <= self._first_order_tolerance:
                return True
            if not following > 0.0:
                raise FloatingPointError(f"model {model}: ELBO + C has no maximum in the noise here")
            self.noise_dimension[model] = following
            return False

        while asked:
            stale = []
            for model in asked:
                try:
                    if not settles(model):
                        stale.append(model)
                except (np.linalg.LinAlgError, FloatingPointError) as error:
                    refuse(model, error)
            for model in stale:
                self._at[model] = None
            for model, outcome in zip(stale, self._solve_models(stale, hyperparameters, [None] * len(stale)) if stale else ()):
                if outcome is not None:
                    refuse(model, outcome)
            asked = [model for model in stale if model not in refused]
            for model in asked:
                # The dual solver's sites and the effective number of effects are the solved q's.
                omega, self.site_precision[:, model], _live = self._sites(model)
                self.effective[model] = max(float(np.sum(omega * self.variance[:, model])), _EPSILON * self.prior.variant_count)
                self._at[model] = self._state(model)
        return refused

    def _solved(self, hyperparameters: Sequence[MixtureHyperparameters], solving: Sequence[int]) -> list[_ModelState] | None:
        """The models ``solving`` each at the fixed point of the higher ELBO between the solve from the carried state and,
        after this oracle's first call, the solve from the start, every other model left as it is; the solved models'
        entry states (which a refusal of the call puts back), or None where some model reaches no fixed point (the trial
        is refused whole, and every one is put back). No dual-solver factor: the mode mixture's
        orders take only this, since nothing of the mixture reads one (``_mode_mixture``). The models' carried solves
        run side by side, then their cold solves (``_solve_models``: on a device each round's sweeps are one pass over
        the store), each reaching what it reaches alone, in as many of its own passes (``model_passes``).

        The cold solve gets the carried solve's own count of passes, and no more, so where the cold
        start is known to need more it can only be abandoned at that count: it is then not run, and the carried solve's
        fixed point is the one the call would have chosen. The need is measured, never assumed: the first call's solve
        starts at the cold start, and every cold solve that runs measures it again (its passes where it converged, one
        more than it used where it was abandoned). A need measured at earlier hyperparameters can fall below a later
        budget unseen (a cold solve converged in 7 passes at a budget of 8 where the first call's had taken 14, on
        test_stage2_by_mean_field_carries_tie_members), so the cold solve also runs at the model's 1st, 2nd, 4th, 8th,
        ... budgeted call whatever its need: a skipped cold solve that has become quick is found within a doubling of
        the calls so far, and an oracle asked R times runs about log2 R of them it would have skipped. The whole-genome
        fit's base phase is where this pays: its cold start is zero, from which the first solve took 7-16 sweeps
        [real], while its carried solves take 2-3, each followed by a cold solve abandoned at 2-3 sweeps of 35-70 s.
        Where a cold solve the need ruled out would have converged within its budget and above the carried solve's
        ELBO, the call keeps the carried fixed point instead (on three of the repository's CPU test fits no cold solve
        won: of 17 cold solves 15 were abandoned and 2 converged below the carried solve's ELBO, by 2.92 and 0.02
        nats)."""
        entry = [self._state(model) for model in solving]
        first = self.refreshes == 0
        candidates: list[list[_ModelState]] = [[] for _ in range(self.model_count)]
        # The cold solve gets the carried solve's own count of passes per model, and no more.
        budgets: list[int | None] = [None] * self.model_count
        skipped: list[int] = []
        for model in solving:
            self._at[model] = None
        for cold in ((False,) if first else (False, True)):
            running: list[int] = []
            for model in solving:
                budget = budgets[model]
                if cold and budget is not None:
                    # Known to need more than its budget, it could only be abandoned there: not run, except at the
                    # model's 1st, 2nd, 4th, ... budgeted call (a power of two), which runs it to measure the need again.
                    self._cold_calls[model] += 1
                    calls = int(self._cold_calls[model])
                    if budget < self._cold_need[model] and calls & (calls - 1):
                        skipped.append(model)
                        continue
                if cold:
                    self._cold_state(model)
                running.append(model)
            before = self.model_passes.copy()
            # The models' solves side by side (``_solve_models``), each the solve it is alone.
            for model, outcome in zip(running, self._solve_models(running, hyperparameters, [budgets[model] for model in running])):
                used = int(self.model_passes[model] - before[model])
                if isinstance(outcome, _PassBudget):
                    self._cold_need[model] = used + 1
                    log(f"mean-field solve: model {model}'s cold start abandoned at its budget of {budgets[model]} passes (the carried solve's)")
                    continue
                if outcome is not None:
                    self.refusals.append(f"{type(outcome).__name__}: {outcome}")
                    continue
                if first or cold:
                    self._cold_need[model] = used
                if budgets[model] is None:
                    budgets[model] = used
                candidates[model].append(self._state(model))
        if skipped:
            log(
                "mean-field oracle: no cold solve for "
                + ", ".join(f"model {model} (budget {budgets[model]} passes, measured need {int(self._cold_need[model])})" for model in skipped)
                + ": it could only be abandoned at its budget"
            )
        if any(not candidates[model] for model in solving):
            for model, state in zip(solving, entry):
                self._restore_state(state, model)
            return None
        for model in solving:
            self._restore_state(max(candidates[model], key=lambda state: state.elbo), model)
        del candidates
        for model in range(self.model_count):
            omega = self._sites(model)[0]
            self.effective[model] = max(float(np.sum(omega * self.variance[:, model])), _EPSILON * self.prior.variant_count)
        for model in solving:
            self._at[model] = self._state(model)
        return entry

    def restore_best(self, hyperparameters: Sequence[MixtureHyperparameters], tolerance: float) -> tuple[tuple[MixtureHyperparameters, ...], BoolArray]:
        """Each model back at its highest-ELBO refreshed state where that is above where the outer loop ended by more than
        ``tolerance``; returns each model's hyperparameters and which models were restored (their outer-loop diagnostics
        describe another state: ``fit_full_data``)."""
        chosen = list(hyperparameters)
        restored = np.array([
            self.best_state[model] is not None and self.best_elbo[model] > self.elbo[model] + tolerance for model in range(self.model_count)
        ], dtype=bool)
        for model in np.flatnonzero(restored):
            self._restore_state(self.best_state[model], int(model))  # type: ignore[arg-type]
            chosen[model] = self.best_hyperparameters[model]  # type: ignore[assignment]
        # The outer loop is over: nothing goes back to a trial's state, and the mode search runs beside what is held.
        self.best_state = [None] * self.model_count
        self._held = [None] * self.model_count
        self._at = [None] * self.model_count
        self._best_factored = [(-np.inf, None, None)] * self.model_count
        return tuple(chosen), restored

    def _fixed_point(self, model: int, hyperparameters: MixtureHyperparameters) -> FixedPoint:
        """Model ``model``'s state as the outer loop's fixed point, with its response to the hyperparameters x.

        By the envelope theorem d ELBO/dx = sum_j d log Z_j(x; omega_j, h_j)/dx at fixed (omega, h). Its curvature needs
        their response to x, with sigma^2 = (||r||^2 + sum_j ||x_j||^2 v_j) / n' solved again. Write S = Xp'Xp, D = diag
        ||x_j||^2, ds = dsigma^2 / sigma^2 and mu_3, mu_4 for q_j's central moments. Then domega = -omega ds, dh = -(S - D)
        dm / sigma^2 - h ds, and dm = v dh + f domega + m_x with f = -(mu_3 + 2 m v) / 2 and m_x the mean's change at fixed
        (omega, h), so with R = diag(1 / v - omega) + S / sigma^2 (symmetric, not always positive definite)

            R dm = m_x / v - ds c,    c = h + f omega / v:

        dm = dm_0 - ds dm_1, one solve for dm_1 per fixed point. With dv = v_x + mu_3 dh + kappa domega,
        kappa = -(mu_4 - v^2) / 2 - m mu_3, dh_0 = -(S - D) dm_0 / sigma^2 and dh_1 = (S - D) dm_1 / sigma^2 - h, the
        noise's own equation gives the scalar

            dsigma^2 [n' - (2 r'Xp dm_1 + sum_j ||x_j||^2 (mu_3j dh_1j - kappa_j omega_j)) / sigma^2]
                = -2 r'Xp dm_0 + sum_j ||x_j||^2 (v_xj + mu_3j dh_0j)."""
        omega, tau, live = self._sites(model)
        noise = float(self.noise[model])
        squares = self.member_squares[:, model].copy()
        # The fixed point's restore point is its model's state, and its responses read those same arrays. The solve's own snapshot
        # where it is still there: C's slope then finds every model's state in the one factor (``_ensure``).
        held = self._at[model]
        state = self._state(model) if held is None else held
        mean, variance, shift, third, fourth, residual = (getattr(state, name) for name in _MODEL_STATE_ARRAYS)
        mean_by_omega = np.where(live, -0.5 * (third + 2.0 * mean * variance), 0.0)
        variance_by_shift = np.where(live, third, 0.0)
        variance_by_omega = np.where(live, -0.5 * (fourth - variance * variance) - mean * third, 0.0)
        residual_dimension = float(self.noise_dimension[model])
        # The metric this fixed point was solved in, held: a later trial may move a binary model's sites.
        metric = (self.models, self.root)
        binary = self.sites[model] is not None
        group_variance = np.bincount(self.ties.group, weights=variance, minlength=self.ties.group_count)
        # R^-1 right: the dual solver's A = Xp'Xp / sigma^2 + diag(tau) at these sites is R itself. The solves are
        # warm-started across fixed points and hold the oracle and this host snapshot only: ``_ensure`` refactors the
        # shared solver when they are asked, so no old device factor belongs to a point an outer state keeps.
        reached: list[float] = []
        dual_solve = _member_solve(
            self._answered(state, model, _relative_solve(self.gaussian, model, group_variance, self._solve_starts, reached)), self.ties, tau,
        )
        noise_solve: tuple[F64Array, float] | None = None

        split = None if self.solver_band is None else MemberSplit(self.ties, tau)

        def banded(right: F64Array, relative_tolerance: float, columns_too: bool) -> tuple[F64Array, F64Array | None]:
            assert split is not None
            try:
                found = self._inverse_form(right, split, omega, noise, model, metric, relative_tolerance, columns_too)
            except np.linalg.LinAlgError as error:
                raise self._unanswered(state, model, f"the curvature has no solution at q's sites: {error}") from error
            self._responds(model, state.version)
            return found

        def solve(right: F64Array, relative_tolerance: float) -> F64Array:
            if split is None:
                return dual_solve(right, relative_tolerance)
            solved = banded(right, relative_tolerance**2, True)[1]
            assert solved is not None
            return solved

        def cavity_response(mean_by_z: F64Array, variance_by_z: F64Array, relative_tolerance: float) -> tuple[F64Array, F64Array]:
            scaled = np.where(live[:, None], mean_by_z / np.where(live, variance, 1.0)[:, None], 0.0)
            if not binary and noise_solve is None:
                # The noise response's own R^-1 solve and products share this one's passes: one block
                # solve of both, each column to its own relative tolerance, and one image of all their columns.
                scaled = np.hstack([scaled, np.where(live, shift + mean_by_omega * omega / np.where(live, variance, 1.0), 0.0)[:, None]])
            return responded(solve(scaled, relative_tolerance), variance_by_z)

        def responded(solved: F64Array, variance_by_z: F64Array) -> tuple[F64Array, F64Array]:
            # The docstring's formulas, from R^-1 on the directions and, last, on the noise's own column where it is there yet to
            # be solved, and Xp'Xp by tile passes.
            nonlocal noise_solve
            if solved.shape[1] == variance_by_z.shape[1]:
                mean_step = solved
                # Xp'Xp dm and r'Xp dm (``_response_products``: on the samples from one image X dm, which both read).
                products, residual_terms = self._response_products(residual, mean_step, model, metric)
            else:
                gram_both, residual_both = self._response_products(residual, solved, model, metric)
                mean_step, products, residual_terms = solved[:, :-1], gram_both[:, :-1], residual_both[:-1]
                mean_one, gram_one, residual_one = solved[:, -1:], gram_both[:, -1:], float(residual_both[-1])
                shift_one = (gram_one - squares[:, None] * mean_one) / noise - shift[:, None]
                scalar = residual_dimension - (
                    2.0 * residual_one + float(squares @ (variance_by_shift * shift_one[:, 0] - variance_by_omega * omega))
                ) / noise
                noise_solve = shift_one, scalar
            shift_step = -(products - squares[:, None] * mean_step) / noise
            if binary:
                # Known noise: no noise response. The sites' own response is left out of the
                # curvature (the outer loop accepts its steps on the objective itself), so B is that of fixed
                # sites, not of the sites profiled out, and the certificate's log-determinant and decrement read it.
                # Against central differences of the profiled gradient on the binary CPU fixtures B differs by
                # 0.05-0.2% and 1/2 log|B + S| by at most 0.02 nats at genetic scale 0.5, below the 1% by which a
                # quantitative fixture's B, whose response is exact, differs from its own differences [sim].
                return shift_step, np.zeros_like(shift_step)
            assert noise_solve is not None
            shift_one, scalar = noise_solve
            right = -2.0 * residual_terms + squares @ (
                np.where(live[:, None], variance_by_z, 0.0) + variance_by_shift[:, None] * shift_step
            )
            noise_step = right / scalar
            relative = (noise_step / noise)[None, :]
            return shift_step + shift_one * relative, -omega[:, None] * relative

        def norm(direction: F64Array) -> float:
            values = np.asarray(direction, dtype=np.float64)
            if np.any((values != 0.0) & ~live):
                return np.inf
            return float(np.sum(np.square(values[live]) / variance[live]))

        cavity = Cavity(precision=omega, shift=shift)
        evidence_term = None
        if state.correction is not None:
            correction, relative_weights = state.correction, self._relative_weights(model)
            slope = correction_slope(
                correction, mean, variance, shift, third, lambda right: solve(right[:, None], max((0.5 / self.draw_count) ** 2, _HALF_PRECISION))[:, 0]
            )
            by_log_noise = slope.by_log_noise - float(slope.by_variance @ (omega * variance_by_omega + shift * variance_by_shift))
            by_log_noise -= float(slope.by_mean @ (omega * mean_by_omega + shift * variance))
            self.wanted_dimension[model] = float(self.residual_dimension[model]) - 2.0 * by_log_noise
            if binary:
                by_precision = slope.adjoint * mean + slope.by_mean * mean_by_omega + slope.by_variance * variance_by_omega
                by_precision += correction.by_log_precision / np.where(omega > 0.0, omega, 1.0)
                weights = self.sites[model].weights[self.sites[model].training]
                self.site_slopes[model] = slope.adjoint, by_precision, correction.by_weight / float(np.mean(weights))

            def weighted(coefficients: F64Array, held: Cavity) -> tuple[F64Array, F64Array, F64Array]:
                """The gradient of sum_j (by_mean_j m_j + by_variance_j v_j), those weights held, in the prior's values, h and P."""
                formed = _variant_derivatives(self.prior, coefficients, held, self.working_bytes)
                by_first = (slope.by_mean - 2.0 * formed.mean * slope.by_variance)[:, None]
                by_prior = _through_z_transposed(self.prior, formed.density_blocks("mean_by_density", self.prior), formed.mean_by_log_scale, by_first)
                by_prior += _through_z_transposed(
                    self.prior, formed.density_blocks("second_by_density", self.prior), formed.second_by_log_scale, slope.by_variance[:, None]
                )
                return (
                    by_prior[:, 0], slope.by_mean * formed.variance + slope.by_variance * formed.variance_by_shift,
                    slope.by_mean * formed.mean_by_precision + slope.by_variance * formed.variance_by_precision,
                )

            def evidence_curvature(moves: F64Array, shift_step: F64Array, precision_step: F64Array) -> F64Array:
                """C's second derivative along the moves of x and log sigma^2, its last direction, at fixed points; then log sigma^2 is
                eliminated from it and the ELBO together.

                With xi the shifts' multiplier, kappa the slope in the mean and d2 the second differential of q_j's own moments in
                (x, h_j, P_j), it is C's own in (w, b, log sigma^2) plus

                    sum_j [by_mean d2 m + by_variance d2 v - kappa (dw dh' + dh dw') - xi (dh ds' + ds dh' + h ds ds')],

                and P_j ds ds' in the place of d2 P_j. The d2 are central differences of ``weighted`` along each direction."""
                if binary:
                    # Known noise, the sites held as in ``cavity_response``.
                    shift_moves, log_noise = shift_step, np.zeros(moves.shape[1])
                else:
                    assert noise_solve is not None
                    shift_one, scalar = noise_solve
                    largest = int(np.argmax(omega))
                    relative = -precision_step[largest] / omega[largest]
                    log_noise = np.append(np.zeros_like(relative), 1.0)
                    moves = np.column_stack([moves, np.zeros(moves.shape[0])])
                    shift_moves = np.column_stack([shift_step - shift_one * relative, shift_one])
                precision_moves = -omega[:, None] * log_noise
                directions = self.prior.coefficient_map @ moves
                formed = _variant_derivatives(self.prior, hyperparameters.coefficients, cavity, self.working_bytes)
                mean_by_z = _through_z(self.prior, formed.density_blocks("mean_by_density", self.prior), formed.mean_by_log_scale, directions)
                second_by_z = _through_z(self.prior, formed.density_blocks("second_by_density", self.prior), formed.second_by_log_scale, directions)
                mean_moves = mean_by_z + variance[:, None] * shift_moves + mean_by_omega[:, None] * precision_moves
                variance_moves = second_by_z - 2.0 * mean[:, None] * mean_by_z
                variance_moves += variance_by_shift[:, None] * shift_moves + variance_by_omega[:, None] * precision_moves
                moved = shift != 0.0
                ratio = np.where(moved, mean / np.where(moved, shift, 1.0), 0.0)[:, None]
                within_moves = np.where(moved[:, None], (mean_moves - ratio * shift_moves) / np.where(moved, shift, 1.0)[:, None], variance_moves)
                result = correction_curvature(
                    correction, self.windows, self.ties, omega, mean, variance, shift, float(self.residual_dimension[model]), within_moves,
                    variance_moves - within_moves, log_noise, self.working_bytes, weights=relative_weights,
                )
                second = np.empty_like(result)
                for column in range(result.shape[0]):
                    parts = moves[:, column], shift_moves[:, column], precision_moves[:, column]
                    size = max(float(np.max(np.abs(part))) for part in (directions[:, column], parts[1] * np.sqrt(variance), parts[2] * variance))
                    step = float(np.cbrt(_EPSILON)) / max(size, _EPSILON)
                    up, down = (
                        weighted(hyperparameters.coefficients + move * parts[0], Cavity(precision=omega + move * parts[2], shift=shift + move * parts[1]))
                        for move in (step, -step)
                    )
                    second[:, column] = sum(
                        against.T @ (above - below) for against, above, below in zip((directions, shift_moves, precision_moves), up, down)
                    ) / (2.0 * step)
                crossed = within_moves.T @ (slope.by_ratio[:, None] * shift_moves) + np.outer(shift_moves.T @ slope.adjoint, log_noise)
                result += 0.5 * (second + second.T) - crossed - crossed.T
                if binary:
                    return result
                result[-1, -1] += float(omega @ (slope.by_mean * mean_by_omega + slope.by_variance * variance_by_omega)) - float(slope.adjoint @ shift)
                bend, by_noise = 0.5 * scalar - result[-1, -1], 0.5 * scalar * relative
                if not bend > 0.0:
                    raise np.linalg.LinAlgError("ELBO + C has no maximum in the noise here")
                mixed = by_noise + result[:-1, -1]
                return result[:-1, :-1] + np.outer(mixed, mixed) / bend - 2.0 * np.outer(by_noise, by_noise) / scalar

            # ``EvidenceTerm.cavity``. An effect for which this leaves no proper cavity keeps q's own.
            wide = variance + 2.0 * np.square(variance) * slope.by_variance
            proper = live & (wide > 0.0)
            change = np.where(proper, 1.0 / np.where(proper, wide, 1.0) - 1.0 / np.where(live, variance, 1.0), 0.0)
            change = np.where(omega + change > 0.0, change, 0.0)
            followed = Cavity(precision=omega + change, shift=shift + slope.by_mean + mean * change)

            evidence_term = EvidenceTerm(
                cavity=followed, slope=functools.cache(lambda: weighted(hyperparameters.coefficients, cavity)[0]), curvature=evidence_curvature,
            )

        def curvature(
            mean_by_x: F64Array, variance_by_x: F64Array, relative_tolerance: float, asked: bool,
        ) -> tuple[F64Array, tuple[F64Array, F64Array] | None]:
            columns: list[F64Array | None] = []

            def form(right: F64Array) -> F64Array:
                found, solved = banded(right, relative_tolerance, asked)
                columns.append(solved)
                return found

            part = mean_field_curvature(
                mean_by_x, variance_by_x, omega, (mean, variance, shift, third, fourth), None if binary else residual_dimension, form,
            )
            return part, None if columns[0] is None else responded(columns[0], variance_by_x)

        posterior = (
            GaussianPosterior(cavity_response=cavity_response, reached=lambda: max(reached, default=0.0)) if split is None
            else GaussianPosterior(curvature=curvature)
        )
        local = cavity if evidence_term is None else evidence_term.cavity
        offset = float(self.elbo[model]) - _data_value(self.prior, hyperparameters.coefficients, local, self.working_bytes)

        def restore() -> None:
            # The outer loop restores its accepted point before every trial, including after a trial which returned
            # a fixed point but lost the evidence test. Its arrays and its held record belong together: retaining
            # the later trial's record made the accepted point pay another carried and cold solve when asked again
            # unchanged, or while another model moved. Only this point's restore installs the record; restoring a
            # raw candidate or the best-ELBO snapshot does not claim a fixed point was returned for it.
            self._restore_state(state, model)
            self._held[model] = (hyperparameters, state, point)

        point = FixedPoint(
            cavity=cavity, posterior=posterior, mean=mean, precision_norm=norm, effective_effects=float(self.effective[model]),
            restore=restore, evidence_offset=offset, evidence_term=evidence_term,
        )
        self._held[model], self._at[model] = (hyperparameters, state, point), state
        return point

    def binary_component(self, model: int) -> BinaryComponent:
        """A binary model's ``BinaryComponent`` at this oracle's state and metric: two reads of the store (the
        covariates' cross-products C'W X and the predictor variances)."""
        model_sites = self.sites[model]
        assert model_sites is not None
        covariates = np.asarray(_host(self.gaussian.covariates), dtype=np.float64)
        cross = _transposed_times(self.gaussian.source, self.weights[:, model:model + 1] * covariates)
        factor = np.asarray(_host(self.models.covariate_factor[model]), dtype=np.float64)
        covariance = factor @ factor.T
        mean, variance = self._predictor_moments(model)
        rows = self.training[:, model] > 0.0
        anchor, loading = covariance @ (covariates.T @ model_sites.pull), covariance @ cross.T
        return BinaryComponent(
            alpha=anchor - loading @ self._group_values(self.mean[:, model]), anchor=anchor, loading=loading, covariance=covariance,
            predictor_mean=mean[rows], predictor_variance=variance[rows], labels=model_sites.labels[rows],
        )

    def covariate_coefficients(self, model: int, mean: F64Array | None = None) -> F64Array:
        """alpha = (C'WC)^+ C'W (y - X m) on the training rows, for the scoring model (m this fixed point's mean, or
        ``mean``: the mixture's); a binary model's in its metric, W = diag(omega) and y its working response z."""
        xp = self.gaussian.array_module
        grouped = self._group_values((self.mean[:, model] if mean is None else np.asarray(mean, dtype=np.float64))[:, None])
        residual = self.weights[:, model] * (self.targets[:, model] - _host(_times(self.gaussian.source, grouped))[:, 0])
        covariates = np.asarray(_host(self.gaussian.covariates), dtype=np.float64)
        right = xp.asarray((covariates.T @ residual)[:, None])
        return np.asarray(_host(self.models.covariate_solve(right, xp.asarray([model]))), dtype=np.float64)[:, 0]


class _GramMeanField(_FullDataMeanField):
    """``_FullDataMeanField`` with its sweeps on Stage 0's banded Gram (``gram_space``): the same fixed points, ELBO, noise
    updates, responses and certificate. A model's residual is carried as its fields c = Xp'r over the groups (the
    sample-space oracle's r, seen through Xp'). Quantitative models only, each Stage 0's target of its own index (the
    band's scores, y'Py and C'y are per target; its Grams are every model's).

    Exact route (the dual solver ``dual_solve.DualGaussian`` and the ``band``): the posterior solves are the dual
    solver's own, over the samples (on bench-sim-like stores a band-preconditioned flexible CG on the exact operator took
    as many exact products as the dual's CG takes iterations, 5 to 15 per solve against about 8, and its resolved sites'
    elimination holds groups x |L| arrays where the dual's holds samples x |L|), and the sweeps, the many passes of a
    fit, are the band's, by iterative refinement of the mean-field fixed point. At the start of a solve one read of the store gives the exact fields c = Xp'(y_P - Xp
    mbar) at the current means, and the far field f = c - (s - G_band mbar), what the band leaves out there; the sweeps
    then run on the band with f held (fields s + f - G_band mbar: coordinate ascent on the ELBO whose quadratic term's
    far part is linearized at the round's means, exact there), to the band solve's own tolerance; the exact fields
    are read again at the new means, and another round follows while the change of f could still move the fixed
    point by more than the tolerance (its pending gain, sum_j v_j df_j^2 / (2 sigma^4): each q_j's gain from the shift of
    its field alone, as the sweeps' own remainder is each coordinate's). Where f stops changing, the band's fields plus
    f are the exact fields, so the fixed point is the sample-space oracle's; the final state's residual and ELBO are
    the exact ones. Every other read of the design (the responses' Gram products, the mixture's move test) is the
    sample-space oracle's own. A round holds the far field at its start m0, a stale field rather than a minorizer, so it
    can lower the exact ELBO, by d'F d / 2 sigma^2 for its step d on the group sums (F = G - G_band); such a round is
    redone from m0 under the minorizer that subtracts (lambda / 2 sigma^2) ||mbar - m0||^2 on the sums (tight at m0,
    below the exact ELBO wherever lambda >= d'F d / d'd), lambda starting at the failed step's Rayleigh quotient and
    doubling until the round is accepted, so the accepted rounds never lower the exact ELBO; rounds otherwise run at
    lambda = 0, at no cost. A round whose pending gain does not shrink refuses the solve (the refinement does not
    contract there), counted in ``unresolved``. The pending gain is a local coordinate estimate, not a bound on coupled
    slow modes; ``stage2_wiring`` therefore continues a converged band fit on the sample route before accepting it."""

    def __init__(
        self, gaussian: DualGaussian, statistics: GenotypeSufficientStatistics, prior: ScaleMixturePrior, draw_count: int, working_bytes: int, seed: int,
        noise: F64Array, order_seed: int | None = None, start_mean: F64Array | None = None,
        sites: Sequence[BernoulliSites | None] | None = None, band: GramBand | None = None, windows: BlockGrams | None = None,
    ) -> None:
        if sites is not None and any(entry is not None for entry in sites):
            raise ValueError("the Gram-space route fits quantitative models only: a binary model's metric moves with its sites")
        if band is None:
            raise ValueError("the Gram-space route needs Stage 0's band beside the dual solver")
        self.band = band
        self._siblings = {"band": band}
        # Each model's far field f held through a round, and the grouped means it was read at.
        self._far = np.zeros((self.band.group_count, gaussian.model_count))
        self._far_reference = np.zeros((self.band.group_count, gaussian.model_count))
        # Each model's proximal weight lambda and anchor (the round's start's group sums) where a refinement round is redone
        # under its minorizer (``_solve_model``); lambda 0 elsewhere.
        self._proximal: list[tuple[float, F64Array | None]] = [(0.0, None)] * gaussian.model_count
        self._last_residual_square = 0.0
        self._last_rounding = 0.0
        self.refinements = 0
        super().__init__(gaussian, statistics, prior, draw_count, working_bytes, seed, noise, order_seed=order_seed, start_mean=start_mean, sites=sites, windows=windows)
        # The sweep's blocks are the band's (its parts: the summary band re-cuts Stage 0's blocks), each part's members in
        # their order, or in a mixture component's random order within the part.
        part = np.searchsorted(self.band.starts, self.ties.group, side="right") - 1
        order = np.argsort(part, kind="stable")
        bounds = np.searchsorted(part[order], np.arange(self.band.block_count + 1))
        blocks = [order[bounds[index]:bounds[index + 1]] for index in range(self.band.block_count)]
        if order_seed is not None:
            generator = np.random.default_rng([seed, order_seed])
            blocks = [generator.permutation(members) for members in blocks]
        self.member_blocks = tuple(blocks)

    def _grouped(self, values: F64Array) -> F64Array:
        return self._group_values(np.asarray(values, dtype=np.float64))

    def _band_product(self, grouped: F64Array) -> F64Array:
        values = np.asarray(grouped, dtype=np.float64)
        column = values.ndim == 1
        image = np.asarray(_host(self.band.product(values[:, None] if column else values, self.gaussian.array_module)), dtype=np.float64)
        return image[:, 0] if column else image

    def _exact_fields(self, model: int) -> tuple[F64Array, float]:
        """(c = Xp'r over the groups, ||r||^2) at the model's current means, r = y_P - Xp m: two reads of the store."""
        residual, = self._sample_residuals([model])
        return self._group_back(residual[:, None], model)[:, 0], float(residual @ residual)

    def _start_residual(self, model: int) -> F64Array:
        return self.band.scores[:, model].copy()

    def _residual_of(self, model: int) -> F64Array:
        return self._exact_fields(model)[0]

    def _residual_products(self, residual: F64Array, columns: F64Array, model: int, metric: tuple | None = None) -> F64Array:
        return np.asarray(residual, dtype=np.float64) @ self._grouped(columns)

    def _response_products(self, residual: F64Array, columns: F64Array, model: int, metric: tuple | None = None) -> tuple[F64Array, F64Array]:
        # The residual is carried as its fields c = Xp'r, so r'Xp c is c'(the columns' group sums).
        return self._gram_product(columns, model, metric), self._residual_products(residual, columns, model, metric)

    def _sweep(self, model: int, hyperparameters: MixtureHyperparameters) -> tuple[float, float, float, float]:
        prior = self.prior
        names = ("mean", "variance", "shift", "third", "fourth")
        arrays = {name: np.ascontiguousarray(getattr(self, name)[:, model]) for name in names}
        noise = float(self.noise[model])
        started, read_before = time.perf_counter(), self.band.read_bytes
        far = self._far[:, model]
        proximal, anchor = self._proximal[model]
        result = self.band.sweep(
            self.gaussian.array_module, member_blocks=self.member_blocks, group=self.ties.group, sign=self.sign, class_index=self.class_index,
            log_density=np.ascontiguousarray(class_log_density(prior, hyperparameters.coefficients)), scales=log_scale(prior, hyperparameters.coefficients),
            grid=np.asarray(prior.log_variance_grid, dtype=np.float64), noise=noise, field_shift=far, target=model, proximal=proximal, anchor=anchor,
            **arrays,
        )
        for name in names:
            getattr(self, name)[:, model] = arrays[name]
        self.passes += 1
        self.model_passes[model] += 1
        log(f"gram sweep {self.passes}: {time.perf_counter() - started:.1f} s, {(self.band.read_bytes - read_before) / 1e9:.1f} GB read from Stage 0's files")
        residual_square, size = result.residual_square, result.residual_size
        if far.any():
            # The far part of mbar'G mbar linearized at the round's means m0 (f = -F m0): mbar'F mbar ~ -2 mbar'f + m0'f,
            # exact at mbar = m0; the band's residual square already carries -2 mbar'f.
            reference = self._far_reference[:, model]
            residual_square += float(reference @ far)
            size += float(np.abs(reference) @ np.abs(far))
        if proximal > 0.0:
            # The round's minorizer: its proximal term enters as lambda ||mbar - anchor||^2 more residual square, so the
            # sweeps' ELBO and the noise's stationary update are the minorizer's (``_solve_model``).
            moved = self._grouped(self.mean[:, model]) - anchor
            residual_square += proximal * float(moved @ moved)
            size += proximal * float(moved @ moved)
        # The residual square is y'Py - 2 mbar's + mbar'G mbar, formed from terms of the size ``residual_size``: its
        # rounding enters the ELBO's bound with the KL pieces' (``_elbo``'s count of summands covers its sums).
        return result.divergence, result.weighted_variance, residual_square, result.sizes + size / (2.0 * noise)

    def _sweeps(self, requests: dict[int, MixtureHyperparameters]) -> dict[int, tuple[float, float, float, float] | BaseException]:
        """The band's own sweep (``_sweep``), on a device too."""
        return {model: self._sweep(model, hyperparameters) for model, hyperparameters in requests.items()}

    def _solve_models(
        self, models: Sequence[int], hyperparameters: Sequence[MixtureHyperparameters], budgets: Sequence[int | None],
    ) -> list[BaseException | None]:
        """One model at a time: a band sweep is one model's (``GramBand.sweep``), and a refinement round reads the
        oracle's last residual square and rounding (``_elbo``), its own model's."""
        outcomes: list[BaseException | None] = []
        for model, pass_budget in zip(models, budgets):
            try:
                self._solve_model(model, hyperparameters, pass_budget)
            except (_PassBudget, FloatingPointError, ZeroDivisionError) as error:
                outcomes.append(error)
                continue
            outcomes.append(None)
        return outcomes

    def _solve_round(self, model: int, hyperparameters: Sequence[MixtureHyperparameters], pass_budget: int | None) -> None:
        """One round's sweeps to their fixed point at the far field held; what stopped them short of it is raised."""
        (outcome,) = super()._solve_models([model], hyperparameters, [pass_budget])
        if outcome is not None:
            raise outcome

    def _solve_model(self, model: int, hyperparameters: Sequence[MixtureHyperparameters], pass_budget: int | None) -> None:
        tolerance = 0.5 / self.draw_count
        fields, residual_square = self._exact_fields(model)
        pending: float | None = None
        exact_elbo: float | None = None
        rounds = 0
        # Each round's start, which a round that lowers the exact ELBO is redone from.
        start, start_fields, start_grouped = self._state(model), fields, self._grouped(self.mean[:, model])
        while True:
            grouped = self._grouped(self.mean[:, model])
            far = fields - (self.band.scores[:, model] - self._band_product(grouped))
            if rounds:
                # The state's ELBO with the exact residual in place of the round's linearized one.
                noise = float(self.noise[model])
                self.elbo[model] += (self._last_residual_square - residual_square) / (2.0 * noise)
                proximal = 0.0
                while exact_elbo is not None and self.elbo[model] < exact_elbo - self._last_rounding:
                    # The round's linearization (the far field held at its start m0) is a stale field, not a minorizer:
                    # the exact ELBO is the round's less d'F d / 2 sigma^2 for its step d on the group sums, which lowered
                    # it. It is redone from m0 under the minorizer that subtracts (lambda / 2 sigma^2) ||mbar - m0||^2:
                    # equal to the exact ELBO at m0 (d = 0), below it wherever lambda >= d'F d / d'd, so a round it
                    # accepts never lowers the exact ELBO. lambda starts at the failed step's Rayleigh quotient, F d being
                    # (G m1 - G m0) - G_band d from the fields both checks read, and doubles until the round is accepted,
                    # which it is by lambda_max(F) at the latest; each redo costs its sweeps and one read of the fields.
                    step = grouped - start_grouped
                    if proximal > 0.0:
                        proximal *= 2.0
                    elif np.any(step):
                        proximal = float(step @ ((start_fields - fields) - self._band_product(step))) / float(step @ step)
                    if not proximal > 0.0:
                        # No step along which F rises: the far field did not lower the ELBO, so no minorizer redoes it.
                        self.unresolved[model] += 1
                        raise FloatingPointError(
                            f"model {model}: a refinement round lowered the exact ELBO by {exact_elbo - self.elbo[model]:.3g} nats along no rise of the far "
                            "field: unresolved"
                        )
                    log(
                        f"gram refinement {rounds}: the round lowered the exact ELBO by {exact_elbo - self.elbo[model]:.3g} nats; redone from its start "
                        f"under the proximal term lambda = {proximal:.4g} ({proximal / float(np.median(self.band.squares)):.3g} of the median ||x_g||^2)"
                    )
                    self._restore_state(start, model)
                    self._proximal[model] = (proximal, start_grouped)
                    try:
                        self._solve_round(model, hyperparameters, pass_budget)
                    finally:
                        self._proximal[model] = (0.0, None)
                    fields, residual_square = self._exact_fields(model)
                    noise = float(self.noise[model])
                    self.elbo[model] += (self._last_residual_square - residual_square) / (2.0 * noise)
                    grouped = self._grouped(self.mean[:, model])
                    far = fields - (self.band.scores[:, model] - self._band_product(grouped))
                change = (far - self._far[:, model])[self.ties.group]
                round_pending = float(np.sum(self.variance[:, model] * change * change)) / (2.0 * noise * noise)
                if pending is not None and round_pending >= pending and round_pending > tolerance:
                    self.unresolved[model] += 1
                    raise FloatingPointError(
                        f"model {model}: the far field's refinement does not contract (pending gain {round_pending:.3g} after {pending:.3g} nats): unresolved"
                    )
                exact_elbo = float(self.elbo[model])
                pending = round_pending
                log(f"gram refinement {rounds}: pending gain {round_pending:.3g} nats of the far field's change (tolerance {tolerance:.3g})")
                if round_pending <= tolerance:
                    break
                start, start_fields, start_grouped = self._state(model), fields, grouped
            self._far[:, model], self._far_reference[:, model] = far, grouped
            self._solve_round(model, hyperparameters, pass_budget)
            self.refinements += 1
            fields, residual_square = self._exact_fields(model)
            rounds += 1
        self._far[:, model], self._far_reference[:, model] = far, grouped
        self.residual[model] = fields

    def _elbo(self, model: int, divergence: float, weighted_variance: float, residual_square: float, sizes: float) -> tuple[float, float]:
        value, rounding = super()._elbo(model, divergence, weighted_variance, residual_square, sizes)
        self._last_residual_square, self._last_rounding = residual_square, rounding
        return value, rounding

    def covariate_coefficients(self, model: int, mean: F64Array | None = None) -> F64Array:
        """alpha = (C'C)^+ (C'y - C'X mbar) from Stage 0's cross-products X'C and C'y (the training rows'), as the
        sample-space oracle forms it by a read of the store."""
        band = self.band
        grouped = self._grouped(self.mean[:, model] if mean is None else mean)
        return band.covariate_pseudo_inverse @ (band.covariate_target[:, model] - band.covariate_cross.T @ grouped)

    def far_field(self, model: int, mean: F64Array | None = None) -> float:
        """The far field the fit left out: none, since the refinement corrects it from the samples. ``GramBand.far_field_ratio``
        at this state (E beta_g^2 = mbar_g^2 + its members' variances), what the band alone would leave out, is logged."""
        grouped = self._grouped(self.mean[:, model] if mean is None else mean)
        spread = np.bincount(self.ties.group, weights=self.variance[:, model], minlength=self.ties.group_count)
        ratio = self.band.far_field_ratio(grouped * grouped + spread, float(self.noise[model]))
        log(f"gram space: the band alone would leave out a far field of ratio {ratio:.3g}; corrected by {self.refinements} refinement rounds")
        return 0.0


def state_digest(parts: Sequence[F64Array]) -> np.ndarray:
    """SHA-256 over the returned state's arrays, in order (each one's dtype, shape and bytes), as 32 uint8: what the
    certificate is bound to, so a reader can check that the diagnostics it holds are the ones of the model it scores."""
    digest = hashlib.sha256()
    for part in parts:
        array = np.ascontiguousarray(np.asarray(part, dtype=np.float64))
        digest.update(f"{array.dtype.str}{array.shape}".encode())
        digest.update(array.tobytes())
    return np.frombuffer(digest.digest(), dtype=np.uint8).copy()


def _timed_hyperparameters(
    prior: ScaleMixturePrior, starts: Sequence[MixtureHyperparameters], oracle: Callable, working_bytes: int, tolerance: float, courses: Sequence[Course],
) -> list:
    """``fit_hyperparameters`` on ``oracle``, its rounds and its whole timed in the progress log (``phase_timer.TimedOracle``:
    each round's solve and the rest, written as the loop runs); the fits are the unwrapped oracle's. The oracle's
    curvature warm starts are released when the loop ends (``_SolveStarts``)."""
    timed = TimedOracle(oracle)
    try:
        return fit_hyperparameters(prior, starts, timed, working_bytes, tolerance, courses)
    finally:
        timed.close()
        if isinstance(getattr(oracle, "_solve_starts", None), _SolveStarts):
            oracle._solve_starts.close()


def _ended_fits(oracle: "_FullDataMeanField", tolerance: float, reason: str = "") -> list[OuterFit]:
    """Each model's empirical Bayes where the outer loop raised after an allowance ended it (``EB_PASSES``), or raised
    ``NoCertifiedProgress`` in a fit from the prior: a model can be left at a state where the loop has no certified
    step and raises (``scale_mixture_ep.NoCertifiedProgress``: B + S indefinite after a walk outside every basin), which
    would lose the fit. Instead every model returns uncertified at its highest-ELBO refreshed state's hyperparameters
    (the fit then restores that state, ``restore_best``), its remaining gain, decrement and prediction move unmeasured
    (infinite) and its step's stationarity unchecked; the loop's counts of steps and halvings went with it (zero here),
    its unresolved trials are the oracle's, and ``reason`` is why. The caller has put the oracle back at those states."""
    fits: list[OuterFit] = []
    for model, hyperparameters in enumerate(oracle.best_hyperparameters):
        step = HyperStep(
            hyperparameters=hyperparameters, evidence=np.nan, smoothing_gradient=np.inf, stationarity_steps=np.zeros(0),
            stationarity_errors=np.zeros(0), stationarity_gain=np.inf,
        )
        fits.append(OuterFit(
            hyperparameters=hyperparameters, step=step, newton_decrement=np.inf, remaining_gain=np.inf, prediction_move=np.inf,
            prediction_tolerance=2.0 * tolerance, iterations=0, halvings=0, unresolved=int(oracle.unresolved[model]), history=(), certified=False,
            refusal=reason,
        ))
    return fits


def fit_full_data(**problem: Any) -> FullDataFit:
    """``fit_empirical_bayes`` and every model's mode search."""
    return fit_empirical_bayes(**problem).search(range(problem["gaussian"].model_count))


def fit_empirical_bayes(
    *, gaussian: DualGaussian, statistics: GenotypeSufficientStatistics, prior: ScaleMixturePrior, draw_count: int, working_bytes: int, seed: int,
    sites: Sequence[BernoulliSites | None] | None = None,
    starts: Sequence[MixtureHyperparameters] | None = None,
    start_noise: F64Array | None = None,
    start_mean: F64Array | None = None,
    band: GramBand | None = None,
    solver_band: GramBand | None = None,
    mixture_start: MixtureStart | None = None,
    mode_orders: int | None = None,
    courses: Sequence[Course] = (),
) -> EmpiricalBayesFit:
    """Stage 2 from the prior (see the module docstring); ``seed`` draws the orders of the mode search.
    ``starts`` (with ``start_noise`` and ``start_mean``, the members' means per model) continue an earlier fit of this
    model on another lattice (``stage2_wiring``'s lattice check): the empirical Bayes starts from its hyperparameters
    carried to this prior, with the annotation groups already entered, in place of the nested search from the prior.

    ``sites`` gives each binary model's starting sites (None for a quantitative model;
    ``binary_likelihood``), with the dual solver already in their metric (its sample weights the sites' weights, its
    targets their working responses): such a model is fitted on its Bernoulli objective at unit noise, known, and
    its fixed points move their own sites. Stage 0's statistics for it are those of its
    start's equal-weight problem (``BernoulliSites.start``).

    The certificate is bound to the returned state. On the mean-field route a model whose best-ELBO state is returned
    in place of where the outer loop ended (``restore_best``) has its outer-loop terms (remaining gain, Newton
    decrement, prediction move) withheld as NaN and its outer criterion unmet, since they describe the state the loop
    ended at, and ``restored_best`` says so; the fixed-point terms (mean move, noise gain) are the returned mixture's,
    the largest over its components (each measured at its own fixed point); ``mixture_components`` counts them,
    ``budget_unresolved`` counts the mode search's solves that ended at their derived work budgets and a spent allowance, and
    ``state_digest`` is the SHA-256 of the returned mean, hyperparameters, noise, components, weights and covariate
    coefficients (``state_digest``).

    ``mixture_start`` (saved fits' modes, ``stage2_wiring``) starts the mode mixture's search from those components
    (``_mode_mixture``) on the mean-field route of quantitative models; it is ignored elsewhere. ``mode_orders`` (None:
    the whole-budget search of K orders) makes the search a seeded one: every start component solved, then the ridge
    start and ``mode_orders`` random orders (``_mode_mixture``).

    A fit from the prior on the mean-field route whose outer loop raises ``NoCertifiedProgress`` returns every model's
    best-ELBO state, uncertified, with the loop's error among its refusals (``_ended_fits``), so the arm is scored and
    flagged rather than lost; a continuation (``starts``: a seed's start, or a lattice check's refit) raises instead,
    for its caller to fit from the prior or keep the fit it continued (``stage2_wiring``)."""
    continued = starts is not None
    # The empirical Bayes' per-variant passes (the data objective, its derivatives and line integrals, the tilted
    # moments) run on the Gaussian's device (``scale_mixture_ep.device_scope``), as the small-n
    # route's do: on the host each was a numba pass over every variant on the VM's cores while its GPUs waited, the
    # fit's silent bulk (AoU chr22 disease fits: twenty-minute stretches inside hyper_step's evidence maximizations).
    device = gaussian.array_module
    # EB starts where each trait's genetic variance fits inside its phenotypic variance: the first mean
    # solve's iterations grow with the prior signal per sample, which a start at the lattice centre puts far past it.
    moments = moment_starts(statistics, prior)
    if len(moments) != gaussian.model_count:
        raise ValueError("Stage 0's targets must be the models, in order")
    model_sites = list(sites) if sites is not None else [None] * gaussian.model_count
    binary = np.array([entry is not None for entry in model_sites])
    # ``band``: the Gram-space route (``_GramMeanField``: the band's sweeps, the far field refined from the samples, the
    # dual solver's solves).
    gram_route = band is not None
    if gram_route and binary.any():
        raise ValueError("the Gram-space route (``gram_space``) fits quantitative models")
    oracle_class = _GramMeanField if gram_route else _FullDataMeanField
    extra_oracle: dict[str, Any] = {} if band is None else {"band": band}
    extra_oracle["windows"] = narrowed(
        block_grams(statistics), statistics.ld.lag_profiles()[0], statistics.sample_count, draw_count, working_bytes
    )
    # Each model's sweeps left for its empirical Bayes over this fit's stages (``EB_PASSES``), and whether a stage spent
    # them.
    allowance = np.full(gaussian.model_count, EB_PASSES, dtype=np.int64)
    allowance_spent = np.zeros(gaussian.model_count, dtype=bool)
    # Each model's course, the continued fit's first; that fit may be the one kept, so its own stays as it is.
    courses = deepcopy(list(courses)) or [Course() for _model in range(gaussian.model_count)]

    def stage(model_prior: ScaleMixturePrior) -> str:
        return f"the stage {'with' if model_prior.annotation_groups else 'without'} annotations on {model_prior.grid_size} nodes"

    def ended(model_prior: ScaleMixturePrior, fits: list[OuterFit]) -> list[OuterFit]:
        for model, fit in enumerate(fits):
            if not fit.certified:
                courses[model].open.append(f"{stage(model_prior)} ended uncertified" + (f": {fit.refusal.removeprefix(f'model {model}: ')}" if fit.refusal else ""))
        return fits

    def solve(
        model_prior: ScaleMixturePrior, starts: list[MixtureHyperparameters], noise: F64Array, start_mean: F64Array | None,
        start_sites: Sequence[BernoulliSites | None],
    ):
        extra = {} if start_mean is None else {"start_mean": start_mean}
        extra["sites"] = list(start_sites)
        oracle = oracle_class(gaussian, statistics, model_prior, draw_count, working_bytes, seed, noise, **extra, **extra_oracle)
        factor = None if solver_band is None else oracle.factor_band(solver_band)
        oracle.pass_allowance = allowance.copy()
        try:
            with device_scope(device):
                return oracle, ended(model_prior, _timed_hyperparameters(model_prior, starts, oracle, working_bytes, 0.5 / draw_count, courses))
        except (FloatingPointError, np.linalg.LinAlgError) as error:
            spent = bool(oracle.allowance_spent.any())
            stuck = isinstance(error, (NoCertifiedProgress, np.linalg.LinAlgError)) and not continued
            if (spent or stuck) and all(state is not None for state in oracle.best_state):
                # Ended by its allowance where the loop then had no certified step, or a fit from the prior with no
                # certified progress or a failed quadratic (a continuation's caller has the prior's fit to fall
                # back on): the best-ELBO states, uncertified.
                log(
                    f"mean-field oracle: the outer loop raised{' after an allowance ended it' if spent else ''} ({error}): every model returns its "
                    "best-ELBO state, uncertified"
                )
                reason = (
                    f"the outer loop raised after an empirical Bayes allowance ended it: {error}" if spent
                    else f"the outer loop made no certified progress, and every model returns its best-ELBO state, uncertified: {error}"
                )
                # Put back here, not by ``restore_best``, which compares ELBOs and the state the loop left can have none.
                for model, state in enumerate(oracle.best_state):
                    oracle._restore_state(state, model)
                return oracle, ended(model_prior, _ended_fits(oracle, 0.5 / draw_count, reason))
            # The oracle's refusals say why it had no fixed point; they belong with the failure.
            raise FloatingPointError(f"{error}; mean_field refusals: {oracle.refusals}") from error
        finally:
            if factor is not None:
                oracle._factored = None
                factor.release()
            allowance[:] = np.maximum(allowance - np.asarray(getattr(oracle, "model_passes", 0), dtype=np.int64), 0)
            allowance_spent[:] |= np.asarray(getattr(oracle, "allowance_spent", False), dtype=bool)

    # A binary model's noise is known: 1 in its whitened coordinates.
    noise = np.where(binary, 1.0, [moment.noise for moment in moments])
    if starts is not None:
        continued_noise = noise if start_noise is None else np.where(binary, 1.0, np.asarray(start_noise, dtype=np.float64))
        fixed_points, fits = solve(prior, list(starts), continued_noise, None if start_mean is None else np.asarray(start_mean, dtype=np.float64).copy(),
                                   model_sites)
    elif prior.annotation_groups:
        # Nested empirical Bayes: the prior without annotation groups first, then the annotated
        # one continued from its fit, every annotation effect zero at its lambda = infinity edge
        # (``embed_hyperparameters``), so an annotation group enters only where the evidence rises.
        base = without_annotations(prior)
        base_points, base_fits = solve(base, [initial_hyperparameters(base, moment.mean_variance) for moment in moments], noise, None, model_sites)
        for course, fit in zip(courses, base_fits):
            course.fell = max(course.fell, fit.fell)
        starts = [embed_hyperparameters(base, prior, fit.hyperparameters) for fit in base_fits]
        fixed_points, fits = solve(
            prior, starts, np.asarray(base_points.noise, dtype=np.float64).copy(), base_points.mean.copy(), base_points.sites,
        )
    else:
        fixed_points, fits = solve(prior, [initial_hyperparameters(prior, moment.mean_variance) for moment in moments], noise, None, model_sites)
    hyperparameters = tuple(fit.hyperparameters for fit in fits)
    refusals = list(fixed_points.refusals)
    for model in np.flatnonzero(allowance_spent):
        refusals.append(
            f"model {int(model)}: its empirical Bayes spent its allowance of {EB_PASSES} sweeps without certifying, and every later trial was "
            "refused (``full_data_fit.EB_PASSES``): the fit returns its best-ELBO state, uncertified"
        )
    hyperparameters, restored = fixed_points.restore_best(hyperparameters, 0.5 / draw_count)
    for model in np.flatnonzero(restored):
        refusals.append(
            f"model {int(model)}: the fit returns its best-ELBO state, not the one the outer loop ended at; the outer loop's "
            "remaining gain, Newton decrement and prediction move describe that other state and are withheld"
        )
    # The search's oracles sweep in other orders, over other panels.
    fixed_points._panel_grams.clear()
    for model, (course, fit) in enumerate(zip(courses, fits)):
        # A model put back at its best state is not where its last stage ended.
        course.fell = max(course.fell, 0.0 if restored[model] else fit.fell)
        refusals.extend(f"model {model}: {note}" for note in course.open)
    unresolved = allowance_spent.astype(np.int64)
    certified = np.array([fit.certified for fit in fits], dtype=bool) & ~restored & (unresolved == 0)

    def search(models: Sequence[int]) -> FullDataFit:
        mixture = _mode_mixture(
            fixed_points, gaussian, statistics, prior, draw_count, working_bytes, seed, hyperparameters, moments, None if binary.any() else mixture_start,
            orders=mode_orders, models=models,
        )
        return _searched_fit(
            gaussian, fixed_points, fits, hyperparameters, restored, courses, unresolved, tuple(refusals),
            mixture, draw_count, working_bytes, gram_route,
        )

    return EmpiricalBayesFit(
        hyperparameters=hyperparameters, noise=np.asarray(fixed_points.noise, dtype=np.float64).copy(), mean=fixed_points.mean.copy(),
        cavity_precision=fixed_points.member_squares / fixed_points.noise[None, :], cavity_shift=fixed_points.shift.copy(),
        certified=certified, courses=tuple(courses), search=search,
    )


def _searched_fit(
    gaussian: DualGaussian, fixed_points: Any, fits: Sequence[OuterFit], hyperparameters: tuple[MixtureHyperparameters, ...], restored: BoolArray,
    courses: Sequence[Course], unresolved: I64Array, refusals: tuple[str, ...], mixture: "_Mixture", draw_count: int, working_bytes: int, gram_route: bool,
) -> FullDataFit:
    """The fit of the empirical Bayes ``fits`` at ``fixed_points`` with its mode ``mixture``."""
    blocks = fixed_points.prior.smoothing_blocks
    infinite = [{block.name for block, weight in zip(blocks, fitted.log_smoothing) if weight == np.inf} for fitted in hyperparameters]
    model_count = gaussian.model_count
    unresolved = unresolved + mixture.unresolved
    # The residual variance of the mixture: each component's own at its weight, as its mean and draws are.
    noise = np.sum(mixture.weights * np.array(mixture.component_noises), axis=0)
    covariate_coefficients = np.column_stack([fixed_points.covariate_coefficients(model, mixture.mean[:, model]) for model in range(model_count)])
    far_field = np.zeros(model_count)
    if gram_route:
        far_field = np.array([fixed_points.far_field(model, mixture.mean[:, model]) for model in range(model_count)])
        log(f"gram space: far-field variance ratio {', '.join(f'{value:.3g}' for value in far_field)} (chance LD beyond the band, per unit noise)")
    withheld = np.where(restored, np.nan, 1.0)
    digests = np.stack([
        state_digest(
            [mixture.mean[:, model], hyperparameters[model].coefficients, np.atleast_1d(hyperparameters[model].log_smoothing),
             np.array([float(noise[model])])]
            + [part[:, model] for shift, omega in mixture.components for part in (shift, omega)]
            + [mixture.weights[:, model], covariate_coefficients[:, model]]
        )
        for model in range(model_count)
    ])
    return FullDataFit(
        gaussian=gaussian,
        member_mean=mixture.mean,
        member_components=mixture.components,
        binary_components=mixture.binaries,
        component_weights=mixture.weights,
        component_means=mixture.component_means,
        component_noises=mixture.component_noises,
        mixture_settled=mixture.settled,
        member_shift=fixed_points.shift.copy(),
        member_omega=fixed_points.member_squares / fixed_points.noise[None, :],
        covariate_coefficients=covariate_coefficients,
        working_bytes=int(working_bytes),
        hyperparameters=hyperparameters,
        noise_variance=noise,
        certificate=FitCertificate(
            remaining_gain=np.array([fit.remaining_gain for fit in fits]) * withheld,
            newton_decrement=np.array([fit.newton_decrement for fit in fits]) * withheld,
            smoothing_gradient=np.array([fit.step.smoothing_gradient for fit in fits]),
            stationarity_steps=tuple(fit.step.stationarity_steps for fit in fits),
            stationarity_errors=tuple(fit.step.stationarity_errors for fit in fits),
            mean_move=mixture.mean_move,
            draw_tolerance=np.full(gaussian.model_count, 1.0 / draw_count),
            noise_gain=mixture.noise_gain,
            effective_effects=fixed_points.effective,
            outer_iterations=np.array([fit.iterations for fit in fits], dtype=np.int64),
            halvings=np.array([fit.halvings for fit in fits], dtype=np.int64),
            prediction_move=np.array([fit.prediction_move for fit in fits]) * withheld,
            prediction_tolerance=np.array([fit.prediction_tolerance for fit in fits]),
            unresolved=np.array([fit.unresolved for fit in fits], dtype=np.int64),
            refusals=(*refusals, *mixture.refusals),
            outer_history=tuple(fit.history for fit in fits),
            refreshes=fixed_points.refreshes,
            passes=fixed_points.passes,
            outer_criterion_met=np.array([fit.certified for fit in fits], dtype=bool) & ~restored & (unresolved == 0),
            restored_best=restored,
            budget_unresolved=unresolved,
            mixture_components=mixture.counts,
            mixture_settled=np.asarray(mixture.settled, dtype=bool),
            state_digest=digests,
            open_stages=np.array([len(course.open) for course in courses], dtype=np.int64),
            penalty_weights=np.full(model_count, len(blocks), dtype=np.int64),
            never_tried=np.array([len(names - course.tried) for names, course in zip(infinite, courses)], dtype=np.int64),
            refused_releases=np.array([len(names & course.refused) for names, course in zip(infinite, courses)], dtype=np.int64),
            fell=np.array([course.fell for course in courses], dtype=np.float64),
            far_field=far_field,
        ),
    )


def _ridge_mean(
    gaussian: DualGaussian, statistics: GenotypeSufficientStatistics, prior: ScaleMixturePrior, moments: Sequence[MomentStart], draw_count: int,
    noise: F64Array | None = None,
) -> F64Array:
    """The members' posterior means under the prior's Gaussian member, beta_j ~ N(0, v u_j) with v ``moment_starts``' mean variance: one column of conjugate
    gradients per model, D Xt' (I + Xt D Xt')^-1 y, off by at most 1 / sqrt(``draw_count``) in the posterior precision's norm. Tied members split their
    group's mean by their prior variances. ``noise`` replaces the moment start's (a binary model's known 1)."""
    ties = TieGroups.from_tie_map(statistics.tie_map)
    offsets = np.exp(np.asarray(prior.log_variance_offset, dtype=np.float64))
    variances = np.array([float(moment.mean_variance) for moment in moments])
    precision = 1.0 / (offsets[:, None] * variances[None, :])
    shift = np.zeros_like(precision)
    xp, columns = gaussian.array_module, len(moments)
    group_variance = xp.asarray(1.0 / group_sites(ties, precision, shift)[0])
    noises = xp.asarray([float(moment.noise) for moment in moments] if noise is None else noise, dtype=xp.float64)
    models = DualModels(gaussian.sample_weights / noises[None, :], group_variance, gaussian.covariates, xp)
    right = mean_right_hand_side(models, gaussian.targets - gaussian.offsets, 0.0)
    dual = certified_block_cg(
        gaussian.source, models, right, xp.zeros_like(right), xp.arange(columns), xp.full(columns, np.sqrt(1.0 / draw_count)), gaussian.count, label="ridge",
    ).solution
    left = models.sample_to_design(dual, xp.arange(columns))
    group_mean = np.zeros((ties.group_count, columns))
    for start, stop, tile in gaussian.source.blocks():
        group_mean[start:stop] = _host(group_variance[start:stop] * tile.rmatmat(left))
    gaussian.count.note(columns, 0.0, "ridge-mean")
    mean, _variance = member_moments(ties, precision, shift, group_mean, np.zeros_like(group_mean))
    return mean


@dataclass(frozen=True)
class _Mixture:
    """``_mode_mixture``'s result: the weighted mean (members x models), each component's (shift h, omega), members x
    models, the weights (components x models; a model with fewer components than the most has the rest at weight zero),
    each component's ``BinaryComponent`` per binary model (None per quantitative one), each model's count of components,
    the largest mean move and noise gain over its components (each at its own fixed point), per model, and whether its
    search ended at its budget unsettled (1) with why; each component's members' means (members x models, padded as
    the components) and noise variances (per model), and whether each model's search settled with nothing ended at its
    budget (``MixtureStart``)."""

    mean: F64Array
    components: tuple[tuple[F64Array, F64Array], ...]
    weights: F64Array
    binaries: tuple
    counts: I64Array
    mean_move: F64Array
    noise_gain: F64Array
    unresolved: I64Array
    refusals: tuple[str, ...]
    component_means: tuple[F64Array, ...]
    component_noises: tuple[F64Array, ...]
    settled: BoolArray


def _mode_mixture(
    main: "_FullDataMeanField", gaussian: DualGaussian, statistics: GenotypeSufficientStatistics, prior: ScaleMixturePrior, draw_count: int,
    working_bytes: int, seed: int, hyperparameters: tuple[MixtureHyperparameters, ...], moments: Sequence[MomentStart] = (),
    start: MixtureStart | None = None, orders: int | None = None, models: Sequence[int] | None = None,
) -> _Mixture:
    """The mean-field fit's mixture over coordinate ascent's modes: between near-duplicate
    columns the posterior is multimodal and the product family holds one mode, the column visited first taking the
    effect, while the posterior mean averages them. Fixed points are solved at the fitted hyperparameters from zero in
    random within-block member orders, each weighted per model by its evidence, exp(ELBO) (a poor
    fixed point carries no weight; a repeat of a held mode is merged into it). Every searching model tries all K
    orders, with order seeds 1..K in sequence, before reading its settling test: its last admitted order moved its
    weighted fitted genetic values by at most the draws' resolution, ||Xp d||^2 / sigma^2 <= 1/K. A refused order leaves
    the last admitted move standing; with no admitted order the search is unresolved. The main fixed point is the
    first component and the fixed point from the Gaussian member's posterior mean (``_ridge_mean``, when ``moments`` are
    given) the second. A model outside ``models`` (None: every model) is its main fixed point alone, unsearched and
    unsettled.

    On whole-genome All of Us LDL cholesterol, the SNV-only and SNV+SV main fixed points agreed on their shared SNVs
    (correlation 1.000), but the SNV-only first order was 9.3 nats below its main point, carried no weight and ended the
    search. The SNV+SV orders reached a mode 47 nats above its main point, with five times the sum of beta squared and
    correlation 0.25 with it, and scored that mode: held-out partial r2 0.056 against 0.037 [real]. Stopping at the
    first order that moved nothing made which mode a fit scores a draw of its first orders, not of the data, so every
    search tries all K.

    A binary model's components each start from the main fixed point's sites and move their own (their Bernoulli
    bounds are the evidence that weighs them); a move of the fitted genetic values is measured in the main fixed point's
    metric at its known unit noise.

    Work budget: K random orders are tried before the settling test is read. The mixture reaches the scorer through
    its K draws, each from one component (``draw_laws.ProductMixtureDraws``), so no more than K components are ever
    represented; a refused order consumes its attempt. After K orders a search whose last admitted move exceeds the
    resolution ends unresolved and says so rather than run on. One order costs one mean-field solve from zero
    (40-140 s at whole genome [real]).

    Each model's mixture is its own, as when it is fitted alone: its components, their weights, the repeat test, the
    settling test and the budget are its own. Only models settled by the continuation's start skip the orders. A model
    with fewer components than its group's most has the rest at weight zero.

    A continuation (``start``: a fit from an earlier one's saved model, ``warm_seeds``) searched its modes again from
    zero at hyperparameters that moved little (the whole genome's
    first solve from zero took 7-16 sweeps, a solve from a nearby state 2-3 [real]): on the repository's CPU fixtures a
    lattice check's refit repeated its fit's mixture solve for solve and pass for pass, from the ridge start to the last
    order, and a refit from its own saved model that searched again repeated each of its 64 orders' ELBOs exactly [sim].
    So the earlier fit's components are solved first, each from its own means and noise at these hyperparameters (each
    solve moves its own noise, so a component is a fixed point only at its own), and admitted like any mode (the earlier
    main fixed point is not solved again where this fit's main fixed point is within the draws' resolution of it). A
    model whose earlier search settled (``MixtureStart.settled``: its K orders tried, the last admitted one moving its
    average by at most the draws' resolution), none of whose components' solves is refused, and whose main fixed point
    came back (the earlier main fixed point, or an earlier component solved again to within ||Xp d||^2 / sigma^2 <= 1/K
    of where it started, is within the resolution of this fit's main fixed point: the hyperparameters left the main mode
    where the earlier search found it) keeps that search, on the modes its components reached here at weights from their
    evidence here: neither the ridge start nor any order runs for it. A model where a solve is refused solves no more of
    its components and, like one whose main fixed point did not come back, searches as without a start (the ridge start,
    then the K orders), those it solved already held.

    The other components need not come back. A component's solve from its earlier state ends at that mode's fixed point
    here, admitted where it ends (into a held mode it reaches within the resolution, as any repeat), and the earlier
    state need not be that point: a solve stops when its extrapolated ELBO gain is within the tolerance, so it can stop
    a few sweeps short of where coordinate ascent ends, or on a slow plateau far from it (on a CPU fixture the earlier
    ridge component, solved again at the same hyperparameters and noise, moved 139 resolutions into the main mode,
    another order's 60). The refit from its own saved model (its 19 components, at the saved hyperparameters and each at
    its own noise) shows both: 4 of its 18 solves ended 1.1-3.9 resolutions from where they started, as new modes, in 3
    sweeps each and within 0.02 nats of their earlier ELBOs, and 4 more moved 4.9-216 resolutions in 5-11 sweeps, into
    held modes [sim]. Requiring them to come back read that as a changed posterior and ran the search again: its orders
    repeated the earlier ones and admitted their earlier states again beside the modes they had reached, among them the
    four that had moved into held modes [sim].

    A seeded search (``orders``: ``WorkspaceConfig.mode_orders``) is the comparison's short search in place of the K
    orders. Every model solves every start component (``start``: an arm's own saved modes and the other arm's, mapped
    onto its members, ``stage2_wiring``), whatever its earlier search settled, the first one too where this fit's main
    fixed point is within the resolution of it, and a refused solve ends no other start's; then the ridge start, then
    ``orders`` random orders with order seeds 1..``orders``, and keeps every mode it reached at its evidence weight.
    Two arms given the same starts and orders search alike, so the mode each scores is the best its own evidence finds
    among the same starts. No settling test is read and nothing is counted unresolved for the shortened budget; the search is not
    settled (``mixture_settled``: a fit seeded from this one searches again) and a note among the refusals says so.

    The ridge start and the orders are solved and never factored by the dual solver (``_FullDataMeanField._solved``):
    nothing here reads a factor, neither a component's state nor the repeat and settling tests (sample-space images),
    nor a binary component (its reads of the store)."""
    count = main.model_count
    chosen = np.ones(count, dtype=bool)
    if models is not None:
        chosen[:] = False
        chosen[list(models)] = True
    # Per model, per component: its mean, (shift, omega), ELBO, ``BinaryComponent`` (None for a quantitative model),
    # mean move, noise gain and noise variance.
    means: list[list[F64Array]] = [[] for _model in range(count)]
    parts: list[list[tuple[F64Array, F64Array]]] = [[] for _model in range(count)]
    elbos: list[list[F64Array]] = [[] for _model in range(count)]
    binaries: list[list] = [[] for _model in range(count)]
    moves: list[list[float]] = [[] for _model in range(count)]
    gains: list[list[float]] = [[] for _model in range(count)]
    noises: list[list[float]] = [[] for _model in range(count)]
    columns = (means, parts, elbos, binaries, moves, gains, noises)
    def pieces(oracle: "_FullDataMeanField", model: int) -> tuple:
        return (
            oracle.mean[:, model].copy(), (oracle.shift[:, model].copy(), oracle.member_squares[:, model] / oracle.noise[model]),
            np.array(oracle.elbo[model:model + 1], dtype=np.float64), None if oracle.sites[model] is None else oracle.binary_component(model),
            float(oracle.mean_move[model]), float(oracle.noise_gain[model]), float(oracle.noise[model]),
        )

    def held(oracle: "_FullDataMeanField", model: int) -> None:
        for values, piece in zip(columns, pieces(oracle, model)):
            values[model].append(piece)

    for model in range(count):
        held(main, model)

    def weighted(model: int) -> tuple[F64Array, F64Array]:
        values = np.array(elbos[model])
        weights = np.exp(values - values.max(axis=0))
        weights /= weights.sum(axis=0)
        return np.einsum("cm,cjm->jm", weights, np.array(means[model])[:, :, None])[:, 0], weights[:, 0]

    def admit(oracle: "_FullDataMeanField", models: Sequence[int]) -> None:
        """For each of ``models``, a new mode, or a repeat of a held one merged into it (the mixture is over distinct modes, each weighted by its own mass once); the repeat of the higher evidence is kept. The
        component's panel Grams are released: its order's panels are no other component's."""
        oracle._panel_grams.clear()
        for model in models:
            for index, kept in enumerate(means[model]):
                if main._fitted_square(oracle.mean[:, model] - kept, model) / float(main.noise[model]) <= 1.0 / draw_count:
                    if float(oracle.elbo[model]) > float(elbos[model][index][0]):
                        for values, piece in zip(columns, pieces(oracle, model)):
                            values[model][index] = piece
                    break
            else:
                held(oracle, model)

    settled = np.zeros(count, dtype=bool)
    unresolved = np.zeros(count, dtype=np.int64)
    refusals: list[str] = []
    seeded = orders is not None
    last_move = np.full(count, np.inf)

    if start is not None:
        if np.asarray(start.means[0]).shape != main.mean.shape:
            raise ValueError("a mixture start's components must be this fit's members x models")
        # Per model: its earlier search settled (a seeded search solves every model's components) and no solve of its
        # components has been refused (a model where one is solves no more of them and searches as without a start), and
        # whether its main fixed point came back.
        found = chosen.copy() if seeded else chosen & np.asarray(start.settled, dtype=bool)
        main_found = np.zeros(count, dtype=bool)
        solved_count = np.zeros(count, dtype=np.int64)
        for index, start_means in enumerate(start.means):
            solving = [model for model in range(count) if found[model] and index < int(start.counts[model])]
            if index == 0 and not seeded:
                # The earlier fit's main fixed point, where this fit's main one is within the draws' resolution of it, is
                # that fixed point here already: it is not solved a second time (a seeded search solves every start).
                for model in list(solving):
                    if main._fitted_square(start_means[:, model] - main.mean[:, model], model) <= float(main.noise[model]) / draw_count:
                        main_found[model] = True
                        solving.remove(model)
            if not solving:
                continue
            # Each component from its own means and noise, the pair at which it was a fixed point.
            oracle = type(main)(
                gaussian, statistics, prior, draw_count, working_bytes, seed,
                np.where(index < np.asarray(start.counts), np.asarray(start.noises[index], dtype=np.float64), main.noise), **main._siblings,
                start_mean=np.asarray(start_means, dtype=np.float64).copy(), sites=list(main.sites),
            )
            oracle.noise_dimension[:] = main.noise_dimension
            solved = oracle._solved(list(hyperparameters), solving)
            unresolved += oracle.unresolved
            if solved is None:
                log(f"mode mixture: start component {index} is refused: {oracle.refusals[-1]}")
                # A seeded search goes on to its next start: each start is tried, whatever an earlier one did.
                if not seeded:
                    found[solving] = False
                continue
            for model in solving:
                resolution = float(main.noise[model]) / draw_count
                solved_count[model] += 1
                log(
                    f"mode mixture: model {model}: start component {index}: ELBO {float(oracle.elbo[model]):.6f}, "
                    f"{float(oracle.elbo[model]) - float(elbos[model][0][0]):+.4f} nats from the main fixed point; it moved "
                    f"{main._fitted_square(oracle.mean[:, model] - start_means[:, model], model) / resolution:.3g} resolutions from its start"
                )
                # Only until the main fixed point has come back: where the other components end is not read.
                if not main_found[model] and main._fitted_square(oracle.mean[:, model] - start_means[:, model], model) <= resolution:
                    main_found[model] = main._fitted_square(oracle.mean[:, model] - main.mean[:, model], model) <= resolution
            admit(oracle, solving)
            del oracle, solved
        settled = np.zeros(count, dtype=bool) if seeded else found & main_found
        for model in np.flatnonzero(chosen):
            log(
                f"mode mixture: model {model}: {int(solved_count[model])} of the earlier fit's {int(start.counts[model])} components solved "
                "again here: " + (
                    f"a seeded search, {len(means[model])} modes held, ELBO best {max(float(value[0]) for value in elbos[model]):.6f}, main "
                    f"{float(elbos[model][0][0]):.6f}; then the ridge start and {orders} orders" if seeded
                    else f"its main fixed point came back, so its settled search stands on their {len(means[model])} modes" if settled[model]
                    else "searching from the ridge start and the orders as without them"
                )
            )
    average = [weighted(model)[0] for model in range(count)]
    searching = [model for model in range(count) if chosen[model] and not settled[model]]
    if moments and searching:
        # The dense end (``_ridge_mean``): with many small effects the zero-started fixed point keeps a sparse basin and
        # over-shrinks (bench-sim scenario_001 [sim]: calibration slope 2.33, r2 below the infinitesimal ridge's), and
        # the evidence weights decide between the basins.
        main._sync()
        ridge = type(main)(
            gaussian, statistics, prior, draw_count, working_bytes, seed, main.noise.copy(), **main._siblings,
            start_mean=_ridge_mean(
                gaussian, statistics, prior, moments, draw_count,
                np.where([model_sites is not None for model_sites in main.sites], 1.0, [float(moment.noise) for moment in moments]),
            ),
            sites=list(main.sites),
        )
        ridge.noise_dimension[:] = main.noise_dimension
        if ridge._solved(list(hyperparameters), searching) is not None:
            admit(ridge, searching)
            average = [weighted(model)[0] for model in range(count)]
        else:
            log(f"mode mixture: the ridge start is refused: {ridge.refusals[-1]}")
        del ridge
    for component in range(1, (draw_count if orders is None else orders) + 1):
        if not searching:
            break
        oracle = type(main)(
            gaussian, statistics, prior, draw_count, working_bytes, seed, main.noise.copy(), order_seed=component, **main._siblings,
            sites=list(main.sites),
        )
        oracle.noise_dimension[:] = main.noise_dimension
        solved = oracle._solved(list(hyperparameters), searching)
        unresolved += oracle.unresolved
        if solved is not None:
            admit(oracle, searching)
            for model in searching:
                updated = weighted(model)[0]
                last_move[model] = main._fitted_square(updated - average[model], model) / float(main.noise[model])
                average[model] = updated
        else:
            log(f"mode mixture: order {component} is refused: {oracle.refusals[-1]}")
        del oracle, solved
    if seeded:
        for model in np.flatnonzero(chosen):
            note = (
                f"model {model}: the mode mixture's search was seeded: {0 if start is None else int(start.counts[model])} start components, "
                f"the ridge start and {orders} orders in place of the whole-budget search of {draw_count}: {len(means[model])} modes, not settled"
            )
            log(f"mode mixture: {note}")
            refusals.append(note)
    else:
        settled[searching] = last_move[searching] <= 1.0 / draw_count
        for model in np.flatnonzero(chosen & ~settled):
            unresolved[model] += 1
            refusals.append(
                f"model {int(model)}: the mode mixture tried its budget of {draw_count} orders (one per draw that can represent a component) "
                f"without settling: {len(means[model])} components, unresolved"
            )
    counts = np.array([len(means[model]) for model in range(count)], dtype=np.int64)
    weights = np.zeros((int(counts.max()), count))
    for model in range(count):
        average[model], weights[: counts[model], model] = weighted(model)

    def padded(model: int, index: int) -> int:
        """A component of ``model``'s, or its first where it has fewer than ``index + 1``, at weight zero there."""
        return min(index, int(counts[model]) - 1)

    return _Mixture(
        mean=np.column_stack(average),
        components=tuple(
            tuple(np.column_stack([parts[model][padded(model, index)][part] for model in range(count)]) for part in range(2))
            for index in range(int(counts.max()))
        ),
        weights=weights,
        binaries=tuple(tuple(binaries[model][padded(model, index)] for model in range(count)) for index in range(int(counts.max()))),
        counts=counts,
        mean_move=np.array([np.max(moves[model]) for model in range(count)]),
        noise_gain=np.array([np.max(gains[model]) for model in range(count)]),
        unresolved=unresolved,
        refusals=tuple(refusals),
        component_means=tuple(np.column_stack([means[model][padded(model, index)] for model in range(count)]) for index in range(int(counts.max()))),
        component_noises=tuple(np.array([noises[model][padded(model, index)] for model in range(count)]) for index in range(int(counts.max()))),
        settled=settled & (unresolved == 0),
    )


def scoring_models(
    fit: FullDataFit, prior: ScaleMixturePrior, statistics: GenotypeSufficientStatistics, trait_types: Sequence[TraitType], draw_count: int, seed: int
) -> list[ScoringModel]:
    """One ``fast_scoring.ScoringModel`` per model over every active store row: each tie member's own posterior mean
    and the law of its K posterior draws, and the covariate coefficients. Tied members are equal on the training samples
    only, so each keeps its effect.

    The draws are a law (``draw_laws.ProductMixtureDraws``: the mixture's components, weights and
    lattice, O(components x members), each draw's component drawn from the weights), drawn a tile of rows at a time
    when scored or exported; nothing of the size members x draws is formed here. The covariate coefficients'
    conditional means per draw are summed over tiles of members: a quantitative model's alpha - (C'C)^+ L d_k with d_k
    the draw's move of the reduced columns' effects, as (C'C)^+ L S (tile - mean) (S the members' signed group map); a
    binary model's anchor_c - loading_c b_k in the metric of the draw's own component c (``BinaryComponent``), as
    loading_c S tile."""
    ties = TieGroups.from_tie_map(statistics.tie_map)
    mean, alpha = fit.member_mean, fit.covariate_coefficients
    class_index = np.asarray(prior.class_index, dtype=np.int64)
    models = []
    loading = np.concatenate([statistics.ld.block(index).covariate_cross for index in range(statistics.ld.block_count)], axis=0).T
    conditional_loading = statistics.covariate_gram_pseudo_inverse @ loading
    # A tile of draws is as many members as the widest LD block holds (the fit's own scheduling unit).
    block_of_group = np.searchsorted(np.asarray(statistics.ld.block_boundaries), np.arange(ties.group_count), side="right") - 1
    widest = int(np.max(np.bincount(block_of_group[ties.group])))
    broker = current_broker()
    for model, trait_type in enumerate(trait_types):
        model_alpha = alpha[:, model]
        covariate_covariance = fit.noise_variance[model] * statistics.covariate_gram_pseudo_inverse
        shift_value = 0.0
        parts = fit.member_components or ((fit.member_shift, fit.member_omega),)
        weights = np.ones(len(parts)) / len(parts) if fit.component_weights is None else fit.component_weights[:, model]
        coefficients = fit.hyperparameters[model].coefficients
        law = ProductMixtureDraws(
            class_index=class_index, log_scale=log_scale(prior, coefficients), log_density=class_log_density(prior, coefficients),
            log_variance_grid=np.asarray(prior.log_variance_grid, dtype=np.float64),
            shift=np.stack([np.asarray(shift, dtype=np.float64)[:, model] for shift, _omega in parts]),
            omega=np.stack([np.asarray(omega, dtype=np.float64)[:, model] for _shift, omega in parts]),
            weights=np.asarray(weights, dtype=np.float64) / float(np.sum(weights)), key=seed_key(seed, model), draw_count=draw_count,
        )
        binary = [part[model] for part in fit.binary_components] if fit.binary_components else []
        binary = binary if binary and binary[0] is not None else []
        chosen = law.components_of_draws()
        # Each (quantitative) or each component's (binary) loading over the members, signed: k x members.
        loadings = [component.loading[:, ties.group] * ties.sign[None, :] for component in binary] or [conditional_loading[:, ties.group] * ties.sign[None, :]]
        loaded = np.zeros((alpha.shape[0], draw_count))
        step = max(1, min(widest, tile_rows(law, fit.working_bytes) if fit.working_bytes > 0 else widest))
        row_bytes = law.tile_row_bytes() + _FLOAT_BYTES * draw_count
        with (broker.reserve(HOST, min(step, ties.member_count) * row_bytes, "a tile of posterior draws") if broker is not None else contextlib.nullcontext()):
            for first in range(0, ties.member_count, step):
                last = min(first + step, ties.member_count)
                tile = law.tile(first, last)
                if binary:
                    for index, member_loading in enumerate(loadings):
                        columns = np.flatnonzero(chosen == index)
                        if columns.size:
                            loaded[:, columns] += member_loading[:, first:last] @ tile[:, columns]
                else:
                    loaded += loadings[0][:, first:last] @ (tile - mean[first:last, model, None])
        if binary:
            model_alpha, covariate_draws, covariate_covariance, shift_value = mixture_covariates(binary, weights, chosen, loaded)
        else:
            covariate_draws = alpha[:, model, None] - loaded
        models.append(ScoringModel(
            store_rows=np.asarray(statistics.active_rows, dtype=np.int64),
            signed_means=np.asarray(statistics.means, dtype=np.float64),
            signed_scales=np.asarray(statistics.scales, dtype=np.float64),
            coefficients=mean[:, model].copy(),
            posterior_draws=law,
            alpha=model_alpha,
            trait_type=trait_type,
            predictive_intercept_shift=shift_value,
            covariate_draws=covariate_draws,
            covariate_covariance=covariate_covariance,
        ))
    return models
