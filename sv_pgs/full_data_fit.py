"""Each group of models fitted on the full data, and their scoring models.

``fit_empirical_bayes`` learns each model's prior (``scale_mixture_ep.fit_hyperparameters``: its evidence, gradient and
curvature, and the outer steps) from the mean-field fixed points of ``_FullDataMeanField``: the product
q = prod_j q_j of ``mean_field`` by coordinate ascent on the ELBO, one pass over the genotypes per sweep, with the
noise variance at its stationary value. ``_GramMeanField`` reaches the same fixed points with its sweeps on Stage 0's
banded Gram. The prior without annotation groups is fitted first, then the annotated one from there. The start splits
each trait's residual variance into a genetic and a noise part by Haseman-Elston moments (``moment_starts``), so the
genetic variance never starts above the phenotypic. Its ``search`` then averages over the fixed points that coordinate
ascent has at the fitted prior (``_mode_mixture``). With K draws at scoring, everything is solved to 1 / (2K) nats, the
draws' own resolution.

A binary model (``binary_likelihood``) has a quadratic per sample as its likelihood: at fixed sites the weighted Gaussian
problem with W = diag(omega), working response z = b / omega and known unit noise. The dual solver carries W as sample
weights (``DualGaussian.reweight``), and the oracle rebuilds every array bound to that metric when the sites move. A
fixed point's ELBO is the Bernoulli objective, and the sites' update stands where the noise's does. Each mixture
component keeps its own sites, and so its own covariate terms and predictive intercept shift (``BinaryComponent``).
"""

from __future__ import annotations

import contextlib
import gc
import hashlib
import weakref
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Callable, Generator, Iterator, NamedTuple, Sequence

import time

import numpy as np

from sv_pgs._typing import BoolArray, F64Array, I64Array
from sv_pgs.config import TraitType
from sv_pgs.band_solve import BandFactor, inverse_form, mean_field_curvature
from sv_pgs.device_plan import ShardedDualSource, block_devices, native_blocks
from sv_pgs.device_sweep import MOMENTS, PANEL, PIECE_COLUMNS, CodePanels, CudaPanelKernels, NoCodes, PanelGrams, SweepLayout, sweep_models, sweep_piece
from sv_pgs.binary_likelihood import BernoulliSites, BinaryComponent, SiteAscent, covariate_evidence, mixture_covariates
from sv_pgs.draw_laws import ProductMixtureDraws, seed_key, tile_rows
from sv_pgs.dual_solve import DualGaussian, DualModels, StreamedDualSource, _host, column_squares
from sv_pgs.fast_scoring import ScoringModel
from sv_pgs.memory_broker import HOST, Lease, current_broker, device_pool
from sv_pgs.genotype_statistics import GenotypeSufficientStatistics
from sv_pgs.gram_space import GramBand, order_sweeps
from sv_pgs.phase_timer import TimedOracle, timed_sweep, timing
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
    Cavity,
    Course,
    _data_value,
    class_log_density,
    device_scope,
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
"""The most sweeps one model's empirical Bayes may use over a fit's stages. The outer loop's own stopping rule bounds no
work; past this the model is refused every new trial and returns its best state, uncertified."""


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


def _members_by_block(ties: TieGroups, blocks: Sequence[I64Array]) -> tuple[I64Array, ...]:
    """Each block's members in their order, for ``blocks`` that partition the groups."""
    block_of_group = np.full(ties.group_count, -1)  # a group in no block, which bincount refuses
    block_of_group[np.concatenate(blocks)] = np.repeat(np.arange(len(blocks)), [block.shape[0] for block in blocks])
    block = block_of_group[ties.group]
    return tuple(np.split(np.argsort(block, kind="stable"), np.cumsum(np.bincount(block, minlength=len(blocks)))[:-1]))


def block_grams(
    statistics: GenotypeSufficientStatistics, noise: float = 1.0, working_bytes: int | None = None, array_module: Any = np,
    level: float | None = None, null_scale: float = 1.0,
) -> BlockGrams:
    """Stage 0's projected Grams, R_b within each block and R_{b,b+1} between neighbours (zero across a chromosome's
    end), as the stored float32 arrays themselves: memory-mapped views, no copy. A model's metric W = training /
    sigma^2 enters as ``scale = 1 / noise``; every model of a fit shares the arrays through
    ``dataclasses.replace(grams, scale=...)``, and ``marginal_variances`` promotes one window at a time to float64.
    (Building float64 copies per model and refresh held about 12 GB of each kind per model at p = 466k and ran
    e2e-scale's chr22 fit out of host memory at 45 GB.)

    With ``working_bytes`` the blocks are cut into parts no wider than the data's LD reaches (``ld_extent``) and
    whose leave-block-out windows fit the budget (``window_width`` on ``array_module``): a window of three whole Stage 0
    blocks is sized only by Stage 0's budget (256 GB of float64 working set at bench-sim's 28k-column blocks), not by
    the fit's, and its cost, |W|^3 per window, is set by its width. The dual solver and the
    marginal variances must be given the same partition."""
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
    - ``mean_error``: always 0, since the sweeps solve no linear system whose error it would hold;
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
    mean_error: F64Array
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
    # has to know that rule to avoid overclaiming. None where a route does not record it.
    outer_criterion_met: BoolArray | None = None
    # The certificate's binding to the state the fit returns (``fit_empirical_bayes``). ``restored_best``: the model's
    # returned state is its best-ELBO one, not where the outer loop ended, so the outer loop's remaining gain, Newton
    # decrement and prediction move are withheld (NaN) and its criterion is unmet; ``budget_unresolved``: the mode
    # search's solves that ended unresolved, one where it tried all its orders without settling, and one where the
    # empirical Bayes spent its allowance of sweeps (a nonzero count also leaves the criterion unmet; a refused trial's
    # solve is in ``unresolved`` only, since the state returned is one whose own solve converged);
    # ``mixture_components``: the components of the returned mixture, whose largest mean move and noise gain the
    # fixed-point terms report; ``mixture_settled``: whether the model's mode search settled under the whole-budget
    # rule (``_mode_mixture``: its K orders tried, the last admitted one moving nothing, or a continuation of such a
    # search that stood), what a later fit seeded from this one may keep (``warm_seeds.seeds_from_model``: a model
    # saved without this term settled under the earlier first-quiet-order rule, which is no settled search now);
    # ``state_digest``: models x 32 uint8, the SHA-256 of the returned state (``state_digest``). None where a route
    # does not record them, which an artifact refuses.
    restored_best: BoolArray | None = None
    budget_unresolved: I64Array | None = None
    mixture_components: I64Array | None = None
    mixture_settled: BoolArray | None = None
    state_digest: np.ndarray | None = None
    # What a met criterion does not say, per model (``scale_mixture_ep.Course``): how many stages of the fit ended without
    # meeting theirs (``refusals`` name them, with the reason); the number of its prior's penalty weights;
    # of those, how many stand at infinity (their part of the prior is off) and no plan of the fit was free to move, so
    # that nothing says what they would gain; how many stand there after their release was taken back; and how far, in
    # nats, a stage ended below an earlier place of its own, 0 where none did.
    open_stages: I64Array | None = None
    penalty_weights: I64Array | None = None
    never_tried: I64Array | None = None
    refused_releases: I64Array | None = None
    fell: F64Array | None = None


@dataclass(frozen=True)
class FullDataFit:
    gaussian: DualGaussian
    site_precision: F64Array
    site_shift: F64Array
    hyperparameters: tuple[MixtureHyperparameters, ...]
    noise_variance: F64Array
    certificate: FitCertificate
    # Each member's q_j by its pseudo-likelihood (omega, shift) and its mean, and the covariate coefficients at the
    # fixed point.
    member_mean: F64Array | None = None
    member_shift: F64Array | None = None
    member_omega: F64Array | None = None
    covariate_coefficients: F64Array | None = None
    working_bytes: int = 0
    # The mean-field mixture's components (``_mode_mixture``): each fixed point's (shift, omega), members x models, omega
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


def _release_held_squares(cache: dict) -> None:
    """Release the cache leases of an oracle's held column squares (``_FullDataMeanField._group_squares``): its
    finalizer, the oracle being gone."""
    for _sites, _values, lease in list(cache.values()):
        if lease is not None:
            lease.release()
    cache.clear()


def _collect_cycles() -> None:
    """Free the outer loop's unreachable reference cycles before the next fixed point, and log each device's ledger.

    A hyper step's ``tighten`` and ``resolve`` close over the step, so a replaced step and the device arrays it reached are
    freed only by the cyclic collector, which runs on object counts, not bytes; the curvature's chunks are sized from the
    memory that is left."""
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
    gaussian: Any, model: int, variances: F64Array, ensure: Callable[[], None], reached: list[float] | None = None,
) -> Callable[[F64Array, float], F64Array]:
    """Sigma R, each column to relative error e in the posterior metric, from any solver with the dual solver's
    ``posterior_solve`` contract (``dual_solve.DualGaussian``). ``reached`` receives each solve's largest
    relative error over its columns (``GaussianPosterior.reached``): e, or above it where a column stopped at float64's floor."""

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
        ensure()
        started, solves = time.perf_counter(), 0
        start = None
        while live.size:
            solved, certified = gaussian.posterior_solve(values[:, live], model, bound, start)
            solves += 1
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
            # A tighter certificate continues the solve just made.
            start = gaussian.last_posterior_duals[:, np.flatnonzero(~done)] if live.size else None
        # Each posterior solve logs its CG; this line is the response's whole (with each solve's image and solution
        # reads), after ``ensure``, whose refactoring, if any, is the dual iterate's own line.
        timing("response_solve", time.perf_counter() - started, columns=values.shape[1], solves=solves)
        if reached is not None:
            reached.append(worst)
        return solution

    return relative_solve


def _member_solve(
    group_solve: Callable[[F64Array, float], F64Array], ties: TieGroups, member_precision: F64Array, algebraic: bool = False
) -> Callable[[F64Array, float], F64Array]:
    """Sigma R over the tie members from the solver's over the groups (``tie_members``): Sigma_members = C + W Sigma_groups W',
    with W the members' signed shares and C their covariance given their groups' sums."""
    split = MemberSplit(ties, member_precision, algebraic)
    weight = split.weight[:, None]

    def solve(right: F64Array, relative_tolerance: float) -> F64Array:
        values = np.asarray(right, dtype=np.float64)
        grouped = np.zeros((ties.group_count,) + values.shape[1:])
        np.add.at(grouped, ties.group, weight * values)
        return split.conditional(values) + weight * group_solve(grouped, relative_tolerance)[ties.group]

    return solve


class _PassBudget(Exception):
    """A second-start solve used the first start's count of passes without converging: abandoned, not refused."""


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
    sites: BernoulliSites | None = None

    @property
    def nbytes(self) -> int:
        return sum(int(getattr(self, name).nbytes) for name in _MODEL_STATE_ARRAYS)


_MODEL_STATE_ARRAYS = ("mean", "variance", "shift", "third", "fourth", "residual")
# The oracle's own live arrays per model beyond a model state's: over the members, the sites (precision and shift)
# and the metric's column squares (per member, per group, and the training mask's); over the samples, the metric's
# weights, root weights and targets, the training targets, the projected target and the cold start's residual.
_ORACLE_MEMBER_ARRAYS = ("site_precision", "site_shift", "member_squares", "group_squares", "training_squares")
_ORACLE_SAMPLE_ARRAYS = ("weights", "root", "targets", "training_targets", "projected_target", "cold_residual")


class _FullDataMeanField:
    # The keyword arguments a sibling oracle (the mode mixture's components, ``_mode_mixture``) is built with beside the
    # common ones: a subclass's own (``_GramMeanField``'s band).
    _siblings: dict = {}
    # The band whose factor preconditions the curvature's solves (``band_solve``); None: the dual solver answers them.
    solver_band: GramBand | None = None
    # Per model, the passes this oracle's empirical Bayes may spend (``fit_empirical_bayes``: what is left of
    # ``EB_PASSES`` after the fit's earlier stages); None, a sibling oracle's, is unbounded (``__call__``).
    pass_allowance: I64Array | None = None
    # Whether the mode mixture's random orders of a quantitative model can share a read of the genotypes (``_OrderSearch``), and
    # whether each solve has its own line in the log.
    _orders_share_reads = True
    _logs_solves = True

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
        sites: Sequence[BernoulliSites | None] | None = None,
    ) -> None:
        self.gaussian = gaussian
        self.prior = prior
        self.draw_count = int(draw_count)
        self.working_bytes = int(working_bytes)
        self.ties = TieGroups.from_tie_map(statistics.tie_map)
        if prior.variant_count != self.ties.member_count:
            raise ValueError("the prior must be over Stage 0's active rows (the tie members), in their order")
        self._ld = statistics.ld
        self.grams = block_grams(statistics)
        self.member_blocks = _members_by_block(self.ties, self._sweep_blocks())
        if order_seed is not None:
            # A mixture component's sweep order (``_mode_mixture``): each block's members in a random order, so coordinate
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
            weakref.finalize(self, lease.release)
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
        weakref.finalize(self, _release_held_squares, self._square_cache)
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
        self.class_index = np.asarray(prior.class_index, dtype=np.int64)
        self.noise = np.array(noise, dtype=np.float64, copy=True)
        self.noise[[model for model, model_sites in enumerate(self.sites) if model_sites is not None]] = 1.0
        count = prior.variant_count
        self.mean = np.zeros((count, model_count))
        self.variance = np.zeros((count, model_count))
        self.shift = np.zeros((count, model_count))
        self.third = np.zeros((count, model_count))
        self.fourth = np.zeros((count, model_count))
        self.residual = [self._start_residual(model) for model in range(model_count)]
        self.site_precision = np.zeros((count, model_count))
        self.site_shift = np.zeros((count, model_count))
        self.effective = np.full(model_count, float(count))
        self.mean_move = np.full(model_count, np.inf)
        self.noise_gain = np.full(model_count, np.inf)
        self.mean_error = np.zeros(model_count)
        self.elbo = np.full(model_count, -np.inf)
        self.refusals: list[str] = []
        self.refreshes = 0
        self.reweights = 0
        self.passes = 0
        # Each model's own passes over the store (its sweeps and its predictor-variance reads): a solve's pass budget
        # counts its model's, whichever other models' sweeps share its launches (``_solve_models``).
        self.model_passes = np.zeros(model_count, dtype=np.int64)
        # Where the panel route's members live (``device_sweep.SweepLayout``), built at the first device sweep; False
        # where the source's tiles hold no codes (the decoded route).
        self._layout: SweepLayout | bool | None = None
        self.version = 0
        # Which state each model's column of the dual solver was last factored at (``_ensure``).
        self._solver_version = np.full(model_count, -1, dtype=np.int64)
        # Per model, 1 once its allowance is spent, and the band route's solves whose far field did not settle (reasons in refusals).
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
        # Each model's highest-ELBO refreshed state with its hyperparameters: the outer loop's objective is not the ELBO and
        # can end below a state it visited. ``_best_factored`` is the last of them whose response had a factor: it is the best
        # again where a later one turns out to have none (``_unanswered``).
        self.best: list[tuple[_ModelState, MixtureHyperparameters] | None] = [None] * model_count
        self._best_factored = list(self.best)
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
        self.residual[model] = self.projected_targets[model] - self._image(self.mean[:, model:model + 1], model)[:, 0]
        self.reweights += 1

    def _moment_pieces(self, count: int) -> Iterator[tuple[int, int]]:
        """Column ranges of a block for the predictor-variance read: its three dense (n x width) float64 arrays (the
        columns, their weighted copy, their projection) fit the host working set, and on a device what the shared ledger
        can grant there (``memory_broker``: the capacity less every live allocation, with the idle caches, the resident
        codes and the panel Grams, counted as reclaimable, since the ledger's allocator evicts them before it refuses);
        the device also holds what the host budget does not see (bench-sim scenario_014 [sim]: a 4.3 GB piece against
        43 GB already held on a 48 GB A40). Outside a ledger's scope the device's free bytes and its pool's cached
        blocks, read at each call, stand in for the ledger."""
        column_bytes = 3 * self.sample_count * np.dtype(np.float64).itemsize
        width = max(1, self.working_bytes // column_bytes)
        xp = self.gaussian.array_module
        if xp is not np:
            pool = self._device_pool()
            if pool is not None:
                available = self._broker.reclaimable(pool)
            else:
                free, _total = xp.cuda.runtime.memGetInfo()
                available = int(free) + int(xp.get_default_memory_pool().free_bytes())
            width = max(1, min(width, available // column_bytes))
        for start in range(0, count, width):
            yield start, min(start + width, count)

    def _predictor_moments(self, model: int) -> tuple[F64Array, F64Array]:
        """A binary model's E eta_i and Var eta_i under q on its training rows (0 elsewhere; ``binary_likelihood``):
        z_i - r_i / sqrt(omega_i) and (sum_g Xp_ig^2 V_g + H_ii) / omega_i, V_g the group's column's effect variance (its
        members' sum: each member is its own independent factor) and H_ii = omega_i ||F'c_i||^2 the weighted covariate
        leverage (F F' = (C'WC)^+). One read of the store, the projected columns formed piece by piece."""
        rows = self.training[:, model] > 0.0
        root = self.root[:, model]
        safe = np.where(rows, root, 1.0)
        mean = np.where(rows, self.targets[:, model] - self.residual[model] / safe, 0.0)
        group_variance = np.bincount(self.ties.group, weights=self.variance[:, model], minlength=self.ties.group_count)
        xp = self.gaussian.array_module
        models = self.models
        root = xp.asarray(self.root[:, model])
        explained = xp.zeros(self.sample_count)
        for start, stop, tile in self.gaussian.source.blocks():
            for first, last in self._moment_pieces(stop - start):
                local = xp.arange(first, last, dtype=xp.int64)
                masked = xp.asarray(tile.columns(local), dtype=xp.float64) * root[:, None]
                projected = models.complement(masked, xp.full(last - first, model, dtype=xp.int64))
                del masked
                explained += xp.square(projected) @ xp.asarray(group_variance[start + first:start + last])
                del projected
        explained = np.asarray(_host(explained), dtype=np.float64)
        self.passes += 1
        self.model_passes[model] += 1
        covariates = np.asarray(_host(self.gaussian.covariates), dtype=np.float64)
        factor = np.asarray(_host(self.models.covariate_factor[model]), dtype=np.float64)
        whitened = covariates @ factor
        leverage = self.weights[:, model] * np.sum(whitened * whitened, axis=1)
        variance = np.where(rows, (explained + leverage) / (safe * safe), 0.0)
        return mean, variance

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
            weakref.finalize(state, lease.release)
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
        self.site_shift[:, model] = 0.0

    def _restore_state(self, state: _ModelState, model: int) -> None:
        """Model ``model`` back at ``state``: its metric, columns and residual, its scalars, and its sites from them."""
        self._move_sites(model, state.sites)
        for name in _MODEL_STATE_ARRAYS[:-1]:
            getattr(self, name)[:, model] = getattr(state, name)
        self.residual[model] = state.residual.copy()
        self.noise[model], self.effective[model] = state.noise, state.effective
        self.mean_move[model], self.noise_gain[model], self.elbo[model] = state.mean_move, state.noise_gain, state.elbo
        _omega, tau, nu, _live = self._sites(model)
        self.site_precision[:, model], self.site_shift[:, model] = tau, nu
        self._at[model] = state

    def _rewind(self, state: _ModelState, model: int) -> None:
        """Model ``model`` back at an earlier state of the solve it is in, which goes on from there."""
        self._restore_state(state, model)
        self._at[model] = None

    def _ensure(self, state: _ModelState, model: int) -> None:
        """The dual solver's column of ``model`` back at this fixed point's sites and metric before it answers for it (a
        later trial may have moved either); the other models' columns are factored at the oracle's current sites and
        metrics, and no model's solves read another's. The oracle's own state stays where it was."""
        if self._solver_version[model] == state.version and state.sites is self.sites[model] and self.gaussian.metric_key == self.metric_key:
            return
        current = self.sites[model]
        moved = state.sites is not current
        if moved:
            self.sites[model] = state.sites
            self._install_metric()
        precision, shift, noise = self.site_precision.copy(), self.site_shift.copy(), self.noise.copy()
        omega = self.member_squares[:, model] / state.noise
        live = state.variance > 0.0
        with np.errstate(divide="ignore"):
            precision[:, model] = np.where(live, 1.0 / np.where(live, state.variance, 1.0), np.inf) - omega
            shift[:, model] = np.where(live, state.mean / np.where(live, state.variance, 1.0) - state.shift, 0.0)
        noise[model] = state.noise
        # The other models' columns are factored where the oracle stands, each at the state it was last put at.
        beside = list(self._at)
        try:
            try:
                self._iterate(precision, shift, noise)
            except (np.linalg.LinAlgError, MemoryError):
                if self.model_count == 1:
                    raise
                # What has no factor may be another model's trial: once more with this model alone.
                beside = [None] * self.model_count
                self._iterate(precision, shift, noise, only=model)
        except (np.linalg.LinAlgError, MemoryError) as error:
            # The resolved sites are the dual solve's columns (``DualGaussian.iterate``): a trial far from the held point
            # can resolve more of them than the device holds, and is refused as one with no factor, so the outer loop
            # halves. The oracle's first points have nothing to fall back to.
            if isinstance(error, MemoryError):
                if self.refreshes == 1:
                    raise
                log(f"mean-field oracle: the trial's dual solve does not fit ({str(error).split(' | ')[0]}); the trial is refused")
            # What the solver holds now is no state's factor.
            self._solver_version[:] = -1
            raise self._unanswered(state, model, f"the dual solver has no {'room' if isinstance(error, MemoryError) else 'factor'} at q's sites: {error}") from error
        finally:
            if moved:
                self.sites[model] = current
                self._install_metric()
        self._solver_version[:] = [-1 if at is None else at.version for at in beside]
        self._solver_version[model] = state.version
        for other, version in enumerate(self._solver_version):
            self._responds(other, version)

    def _responds(self, model: int, version: int) -> None:
        """A response of ``model``'s state ``version`` can be solved: where it is the model's best state, it may stay that."""
        best = self.best[model]
        if best is not None and best[0].version == version:
            self._best_factored[model] = best

    def _unanswered(self, state: _ModelState, model: int, reason: str) -> NoResponse:
        """The refusal of a state without responses. Nobody can judge it, so it isn't the best state."""
        best = self.best[model]
        if best is not None and best[0] is state:
            self.best[model] = self._best_factored[model]
        self.refusals.append(reason)
        return NoResponse(reason)

    # the design, streamed

    def _member_pieces(self, width: int | None = None) -> Iterator[tuple[object, I64Array, I64Array]]:
        """(tile, members, their columns in the tile) per piece, the blocks and their members in order; ``width`` caps
        a piece's members (the device sweep's, from its free memory), else the host working set sets it."""
        for (start, stop, tile), members in zip(self.gaussian.source.blocks(), self.member_blocks):
            pieces = self._pieces(members.shape[0]) if width is None else ((first, min(first + width, members.shape[0])) for first in range(0, members.shape[0], width))
            for piece_start, piece_stop in pieces:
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

    def _projected(self, tile, local: I64Array, model: int, metric: tuple | None = None) -> F64Array:
        """Xt_b = (I - H) W^1/2 X_b on the tile's ``local`` columns (n x |local|, F-ordered)."""
        models, root = self._metric(metric)
        xp = self.gaussian.array_module
        dense = xp.asarray(tile.columns(xp.asarray(local)), dtype=xp.float64)
        masked = dense * xp.asarray(root[:, model])[:, None]
        projected = models.complement(masked, xp.full(local.shape[0], model, dtype=xp.int64))
        return np.asfortranarray(np.asarray(_host(projected), dtype=np.float64))

    def _image(self, coefficients: F64Array, model: int, metric: tuple | None = None) -> F64Array:
        """Xp c (n x r) for c (p x r): the tiles' X_b c_b, weighted (the training mask, or W^1/2) and projected."""
        models, root = self._metric(metric)
        xp = self.gaussian.array_module
        values = self._group_values(np.asarray(coefficients, dtype=np.float64))
        image = np.zeros((self.sample_count, values.shape[1]))
        for start, stop, tile in self.gaussian.source.blocks():
            image += np.asarray(_host(tile.matmat(xp.asarray(values[start:stop]))), dtype=np.float64)
        masked = xp.asarray(image * root[:, model][:, None])
        return np.asarray(_host(models.complement(masked, xp.full(values.shape[1], model, dtype=xp.int64))), dtype=np.float64)

    def _back(self, samples: F64Array, model: int, metric: tuple | None = None) -> F64Array:
        """Xp' u (p x r) for u (n x r): (I - H) and the weights (the training mask, or W^1/2), then the tiles' X_b' u."""
        models, root = self._metric(metric)
        xp = self.gaussian.array_module
        values = np.asarray(samples, dtype=np.float64)
        projected = np.asarray(_host(models.complement(xp.asarray(values), xp.full(values.shape[1], model, dtype=xp.int64))), dtype=np.float64)
        masked = xp.asarray(projected * root[:, model][:, None])
        back = np.zeros((self.ties.group_count, values.shape[1]))
        for start, stop, tile in self.gaussian.source.blocks():
            back[start:stop] = np.asarray(_host(tile.rmatmat(masked)), dtype=np.float64)
        return self.sign[:, None] * back[self.ties.group]

    # what the fixed point reads of the design: the sample-space route's by tile passes (``_GramMeanField``: the band's)

    def _sweep_blocks(self) -> Sequence[I64Array]:
        """The groups of each block a sweep visits in turn."""
        return self.grams.blocks

    def _start_residual(self, model: int) -> F64Array:
        """The residual at zero means: y_P."""
        return self.projected_targets[model].copy()

    def _residual_of(self, model: int) -> F64Array:
        """The residual at the model's current means: y_P - Xp m."""
        return self.projected_targets[model] - self._image(self.mean[:, model:model + 1], model)[:, 0]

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

    def _inverse_form(self, right: F64Array, split: MemberSplit, omega: F64Array, noise: float, model: int, metric: tuple, tolerance: float) -> F64Array:
        """T'R^-1 T for member columns T, R = diag(1/v - omega) + Xp'Xp / sigma^2 (``band_solve.inverse_form``): the members given
        their groups' sums, and the groups' form over the samples."""
        started = time.perf_counter()
        grouped = np.zeros((self.ties.group_count, right.shape[1]))
        np.add.at(grouped, self.ties.group, split.weight[:, None] * right)
        group_omega = np.zeros(self.ties.group_count)
        group_omega[self.ties.group] = omega
        precision = np.where(np.isfinite(split.group_precision), split.group_precision, 0.0)
        factor = BandFactor(self.solver_band, np.abs(split.group_precision) + group_omega, group_omega)
        factored = time.perf_counter()
        models, root = metric
        xp, weight = self.gaussian.array_module, root[:, model][:, None]

        def product(values: F64Array) -> F64Array:
            image = np.zeros((self.sample_count, values.shape[1]))
            for start, stop, tile in self.gaussian.source.blocks():
                image += np.asarray(_host(tile.matmat(xp.asarray(values[start:stop]))), dtype=np.float64)
            projected = weight * np.asarray(_host(models.complement(xp.asarray(image * weight), xp.full(values.shape[1], model, dtype=xp.int64))), dtype=np.float64)
            result = precision[:, None] * values
            for start, stop, tile in self.gaussian.source.blocks():
                result[start:stop] += np.asarray(_host(tile.rmatmat(xp.asarray(projected))), dtype=np.float64) / noise
            return result

        form, rank, products = inverse_form(product, factor.solve, grouped, tolerance)
        timing(
            "curvature_form", time.perf_counter() - started, factor=factored - started, columns=right.shape[1], rank=rank,
            products=products, coupling=factor.coupling, wider=int(np.count_nonzero(split.group_precision < 0.0)),
        )
        return right.T @ split.conditional(right) + form

    def _gram_product(self, columns: F64Array, model: int, metric: tuple | None = None) -> F64Array:
        """Xp'Xp c over the members (members x r), each group's column once, signed."""
        return self._back(self._image(columns, model, metric), model, metric)

    def _fitted_square(self, values: F64Array, model: int) -> float:
        """||Xp d||^2 for a member vector d."""
        return float(np.sum(np.square(self._image(np.asarray(values, dtype=np.float64)[:, None], model))))

    def _move_square(self, move: F64Array, residual_move: F64Array, model: int) -> float:
        """||Xp d||^2 for a move d of the model's means whose residual moved by ``residual_move`` = -Xp d: no read of the
        store. Two states of a binary model carry their residuals in two metrics, so its move is read, in this oracle's."""
        return float(residual_move @ residual_move) if self.sites[model] is None else self._fitted_square(move, model)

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
        if self.gaussian.array_module is not np:
            with timed_sweep(self.gaussian.array_module):
                return self._device_sweep(model, hyperparameters)
        prior = self.prior
        log_density = np.ascontiguousarray(class_log_density(prior, hyperparameters.coefficients))
        scales = log_scale(prior, hyperparameters.coefficients)
        divergence = weighted_variance = sizes = 0.0
        residual = self.residual[model]
        noise = float(self.noise[model])
        for tile, rows, local in self._member_pieces():
                projected = np.asfortranarray(self._projected(tile, local, model) * self.sign[rows][None, :])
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

    def _device_sweep(self, model: int, hyperparameters: MixtureHyperparameters) -> tuple[float, float, float, float]:
        """The same sweep on the device (``device_sweep``): the members in the same order, the residual and the panel
        Grams held there, and only each piece's moments copied back. On a store's held codes the batched route's
        (``_panel_sweeps``); elsewhere each panel's columns decoded (``sweep_piece``)."""
        swept = self._panel_sweeps({model: hyperparameters})
        if swept is not None:
            return swept[model]
        cupy = self.gaussian.array_module
        prior = self.prior
        log_density = cupy.asarray(np.ascontiguousarray(class_log_density(prior, hyperparameters.coefficients)))
        scales = cupy.asarray(log_scale(prior, hyperparameters.coefficients))
        grid = cupy.asarray(prior.log_variance_grid)
        mask = cupy.asarray(self.root[:, model])
        residual = cupy.asarray(self.residual[model])
        squares = cupy.asarray(np.ascontiguousarray(self.member_squares[:, model]))
        classes = cupy.asarray(self.class_index)
        state = {name: cupy.asarray(np.ascontiguousarray(getattr(self, name)[:, model])) for name in ("mean", "variance", "shift", "third", "fourth")}
        pieces = cupy.zeros((prior.variant_count, PIECE_COLUMNS))
        noise = float(self.noise[model])

        masked_covariates = self.gaussian.covariates * mask[:, None]
        # (C'WC)^+ from the model's whitener, as the host sweep's projector (``dual_solve.covariate_whitener``: F F' on
        # the numerical column space of W^1/2 C, from its own SVD), not a pseudo-inverse of the Gram, whose squared
        # condition number and other rank cutoff gave the device another projector on near-collinear covariates.
        factor = cupy.asarray(self.models.covariate_factor[model])
        covariate_pinv = factor @ factor.T
        signs = cupy.asarray(self.sign)
        for tile, members, local in self._member_pieces(None):
            rows = cupy.asarray(members)
            local_device, member_signs = cupy.asarray(local), signs[rows]

            def decode(first, last, tile=tile, local_device=local_device, member_signs=member_signs):
                return cupy.asarray(tile.columns(local_device[first:last]), dtype=cupy.float64) * member_signs[first:last][None, :]
            log_node_variance = cupy.ascontiguousarray(scales[rows][:, None] + grid[None, :])
            node_variance = cupy.exp(log_node_variance)
            piece_state = {name: cupy.ascontiguousarray(values[rows]) for name, values in state.items()}
            piece_parts = cupy.zeros((members.shape[0], PIECE_COLUMNS))
            sweep_piece(
                cupy, decode=decode, width=int(members.shape[0]), mask=mask, covariates=masked_covariates, covariate_pinv=covariate_pinv,
                residual=residual, grams=self._panel_grams,
                model=model, members=np.asarray(members), metric=b"" if self.sites[model] is None else self.sites[model].key,
                squares=cupy.ascontiguousarray(squares[rows]), class_index=cupy.ascontiguousarray(classes[rows]),
                log_density=log_density, node_variance=node_variance, log_node_variance=log_node_variance, noise=noise,
                pieces=piece_parts, **piece_state,
                panels=CodePanels(cupy, tile, local_device, member_signs) if CodePanels.supports(tile) else None,
            )
            for name, values in piece_state.items():
                state[name][rows] = values
            pieces[rows] = piece_parts
        for name, values in state.items():
            getattr(self, name)[:, model] = cupy.asnumpy(values)
        self.residual[model] = cupy.asnumpy(residual)
        totals = cupy.asnumpy(pieces.sum(axis=0))
        self.passes += 1
        self.model_passes[model] += 1
        residual_square = float(cupy.asnumpy(residual @ residual))
        return float(totals[0]), float(totals[1]), residual_square, float(totals[2])

    def _panel_layout(self) -> SweepLayout | None:
        """Where the batched sweep's members live (``device_sweep.SweepLayout``: each block's device, and each device's
        members in the order it visits them), built at its first use; None for a source whose tiles are not the store's
        codes (neither ``StreamedDualSource`` nor ``ShardedDualSource``), or whose tiles held none (``NoCodes``)."""
        if self._layout is None:
            source = self.gaussian.source
            if isinstance(source, (StreamedDualSource, ShardedDualSource)):
                xp = self.gaussian.array_module
                self._layout = SweepLayout(
                    xp, block_devices(source, xp), self.member_blocks, source.block_bounds, self.ties.group, self.sign, self.class_index, self._pieces,
                )
            else:
                self._layout = False
        return self._layout or None

    def _gram_columns(self, width: int) -> int:
        """Columns of a piece decoded at once to form its panel Grams (``device_sweep._piece_grams``): their three
        dense (n x width) float64 arrays (the decode's, the projection, its panels' stack) within the host working set
        and, on a device, what the ledger can grant on the current one (``_moment_pieces``); whole panels, at least one."""
        column_bytes = 3 * self.sample_count * np.dtype(np.float64).itemsize
        columns = max(1, self.working_bytes // column_bytes)
        xp = self.gaussian.array_module
        if xp is not np:
            pool = self._device_pool()
            if pool is not None:
                available = self._broker.reclaimable(pool)
            else:
                free, _total = xp.cuda.runtime.memGetInfo()
                available = int(free) + int(xp.get_default_memory_pool().free_bytes())
            columns = min(columns, available // column_bytes)
        return max(PANEL, min(int(width), int(columns)) // PANEL * PANEL)

    def _panel_sweeps(
        self, requests: dict[int, MixtureHyperparameters], kernels: Any = None,
    ) -> dict[int, tuple[float, float, float, float]] | None:
        """One sweep of each requested model (model -> its hyperparameters) on the store's held codes, all of them in one
        pass over the blocks (``device_sweep.sweep_models``: one kernel launch per panel for every model, on the device
        that holds the panel's codes); each model's (divergence, weighted variance, residual square, sizes) as
        ``_sweep``'s, or None where the source holds no codes (the decoded route). ``kernels`` are the CUDA kernels on a
        device, or ``device_sweep.HostPanelKernels``, the numpy reference, on the host.

        A model's sweep reads and moves only its own columns, residual, mask, sites and noise, and its arithmetic is the
        same whichever models share its launches. The batched pass is one read of the store (``passes``) and one pass
        of each of its models (``model_passes``)."""
        layout = self._panel_layout()
        if layout is None:
            return None
        xp = self.gaussian.array_module
        prior = self.prior
        models = sorted(requests)
        columns = np.asarray(models, dtype=np.int64)
        state = {name: np.ascontiguousarray(getattr(self, name)[:, columns]) for name in MOMENTS}
        factors = [self.models.covariate_factor[model] for model in models]
        try:
            residuals, totals, residual_squares = sweep_models(
                xp, CudaPanelKernels(xp, prior.grid_size) if kernels is None else kernels, layout, native_blocks(self.gaussian.source, xp),
                grams=self._panel_grams, keys=[(model, b"" if self.sites[model] is None else self.sites[model].key) for model in models],
                masks=np.ascontiguousarray(self.root[:, columns].T), residuals=np.stack([self.residual[model] for model in models]),
                noise=np.ascontiguousarray(self.noise[columns]),
                log_density=np.stack([class_log_density(prior, requests[model].coefficients) for model in models]),
                grid=np.asarray(prior.log_variance_grid, dtype=np.float64),
                log_scale=np.column_stack([log_scale(prior, requests[model].coefficients) for model in models]),
                squares=np.ascontiguousarray(self.member_squares[:, columns]), state=state, covariates=self.gaussian.covariates,
                # (C'WC)^+ from each model's whitener, as ``_device_sweep``'s.
                covariate_pinvs=[factor @ factor.T for factor in factors], gram_columns=self._gram_columns,
            )
        except NoCodes:
            self._layout = False
            return None
        for name in MOMENTS:
            getattr(self, name)[:, columns] = state[name]
        for index, model in enumerate(models):
            self.residual[model] = np.ascontiguousarray(residuals[index])
        self.passes += 1
        self.model_passes[columns] += 1
        return {
            model: (float(totals[index, 0]), float(totals[index, 1]), float(residual_squares[index]), float(totals[index, 2]))
            for index, model in enumerate(models)
        }

    def _sweeps(self, requests: dict[int, MixtureHyperparameters]) -> dict[int, tuple[float, float, float, float] | BaseException]:
        """One sweep of each requested model: on a device, every one in one batched pass (``_panel_sweeps``); else each
        model's own (``_sweep``), a model's refusal (FloatingPointError, ZeroDivisionError) its outcome, the others
        swept."""
        if self.gaussian.array_module is not np:
            swept = self._panel_sweeps(requests)
            if swept is not None:
                return dict(swept)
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
        residual_term = 0.5 * float(self.residual_dimension[model]) * float(np.log(2.0 * np.pi * noise))
        fit_term = (residual_square + weighted_variance) / (2.0 * noise)
        value = -residual_term - fit_term - divergence
        summands = 2 * self.prior.variant_count + int(self.training_counts[model])
        return value, (self.prior.grid_size + 1 + summands) * _EPSILON * (abs(residual_term) + fit_term + sizes)

    def _solve_model(self, model: int, hyperparameters: MixtureHyperparameters, pass_budget: int | None = None) -> None:
        """Sweeps at the current noise, the noise moving to its stationary value between them, until the sweeps'
        measured remainder (the geometric extrapolation of the last two gains) plus the noise's pending gain is within the
        tolerance. A sweep after which the solve goes on gained more than its rounding or leaves a noise step worth more
        than the tolerance, and the ELBO is bounded (a binary model's where the covariates do not separate its labels:
        ``assert_no_separation``), so the sweeps end.
        ``pass_budget`` caps the model's own passes (``model_passes``): ``_PassBudget`` where they are spent."""
        solve = self._solve_steps(model, hyperparameters, pass_budget)
        swept = None
        while True:
            try:
                solve.send(swept)
            except StopIteration:
                return
            swept = self._sweep(model, hyperparameters)

    def _solve_models(
        self, models: Sequence[int], hyperparameters: Sequence[MixtureHyperparameters], budgets: Sequence[int | None],
    ) -> list[BaseException | None]:
        """``_solve_model`` for each of ``models`` (their pass budgets in ``budgets``, in the same order; ``hyperparameters``
        every model's), side by side: at each round every solve still running asks for its next sweep, and the round's
        sweeps run as one (``_sweeps``: on a device, one pass over the store for all of them, the AoU groups' three
        models in each launch). A solve reads and moves only its model's columns, residual, sites and noise, and its pass
        budget counts its model's passes, so each model reaches the state it reaches alone, in as many sweeps; one model's
        solve is ``_solve_model`` itself. Returns each model's outcome: None where it ended solved, else what it raised
        (``_PassBudget``, or a refusal's FloatingPointError or ZeroDivisionError)."""
        if len(models) == 1:
            try:
                self._solve_model(models[0], hyperparameters[models[0]], pass_budget=budgets[0])
            except (_PassBudget, FloatingPointError, ZeroDivisionError) as error:
                return [error]
            return [None]
        outcomes: dict[int, BaseException | None] = {}
        solves = {model: self._solve_steps(model, hyperparameters[model], budget) for model, budget in zip(models, budgets)}
        swept: dict[int, Any] = {model: None for model in models}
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
        return [outcomes[model] for model in models]

    def _solve_steps(
        self, model: int, hyperparameters: MixtureHyperparameters, pass_budget: int | None,
    ) -> Generator[None, tuple[float, float, float, float], None]:
        """``_solve_model``'s solve as a generator: it yields where it needs its model's next sweep at the current noise
        and is sent the sweep's (divergence, weighted variance, residual square, sizes), so that one round's sweeps of
        several models can run as one (``_solve_models``)."""
        tolerance = 0.5 / self.draw_count
        elbo: float | None = None
        gain: float | None = None
        previous_gain: float | None = None
        pending_noise: float | None = None
        passes_at_entry = int(self.model_passes[model])
        started = time.perf_counter()
        sweeps = 0
        ascent = SiteAscent(tolerance)

        def done(outcome: str) -> None:
            if not self._logs_solves:
                return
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
                pending_noise = (residual_square + weighted_variance) / float(self.residual_dimension[model])
                self.noise_gain[model] = noise_gain(pending_noise, float(self.noise[model]), int(self.training_counts[model]), int(self.covariate_rank[model]))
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
                    done("solved")
                    return
                # A binary model at its fixed point for these sites: the joint fixed point, or the next sites, at one
                # read for the predictor variances.
                following = ascent.advance(
                    model_sites, value, rounding, self._predictor_moments(model), remaining,
                    lambda: self._state(model), lambda state: self._rewind(state, model),
                )
                if following is None:
                    self.noise_gain[model] = ascent.pending
                    self.elbo[model] = ascent.bound
                    done("solved")
                    return
                self._reweight(model, following)
                elbo = ascent.bound
                gain = previous_gain = None

    def _iterate(self, site_precision: F64Array, site_shift: F64Array, noise: F64Array, only: int | None = None) -> None:
        """The dual solver at q's precision and mean: sites tau = 1/v - omega and nu = m/v - h per member (identity
        ties), whose Gaussian has precision diag(tau) + Xp'Xp / sigma^2 = R and mean m. Only its factor is read (the
        fixed points' responses, ``posterior_solve``), so the solve stops there (``DualGaussian.iterate``'s ``finish``):
        the dual solver's own mean, its image and its refresh's variance pieces were two more reads at every call,
        one of them as wide as the resolved sites, that nothing of the route reads (q's mean is the oracle's). ``only`` factors one
        model: the others' columns then have no variance."""
        columns = np.arange(self.model_count) if only is None else np.array([only])
        group_precision = np.full((self.ties.group_count, self.model_count), np.inf)
        group_shift = np.zeros_like(group_precision)
        # A linear response's sites, not a Gaussian's: the members' elimination needs no sign (``MemberSplit``).
        group_precision[:, columns], group_shift[:, columns] = group_sites(
            self.ties, site_precision[:, columns], site_shift[:, columns], algebraic=True,
        )
        self._sync()
        started, passes = time.perf_counter(), self.gaussian.count.passes
        certificate = self.gaussian.iterate(
            site_precision=group_precision, site_shift=group_shift, noise_variance=noise,
            error_bound=np.full(self.model_count, np.sqrt(1.0 / self.draw_count)), probe_residual_ratio=_HALF_PRECISION,
            # q's sites: a scale-mixture member's variance can exceed 1 / omega (its tau is then negative), so R is a
            # linear response's precision, symmetric and nonsingular, and not always a Gaussian's.
            indefinite_core=True, finish=False,
        )
        # The factor's own line (no other names it): its reads, and the solve's width, the models' mean columns and the
        # resolved sites', which sets each read's cost.
        timing(
            "dual_iterate", time.perf_counter() - started, iterations=certificate.iterations, restarts=certificate.restarts,
            passes=self.gaussian.count.passes - passes, columns=self.model_count + self.gaussian.resolved_count,
        )

    def _sites(self, model: int) -> tuple[F64Array, F64Array, F64Array, np.ndarray]:
        omega = self.member_squares[:, model] / float(self.noise[model])
        variance = self.variance[:, model]
        live = variance > 0.0
        with np.errstate(divide="ignore"):
            tau = np.where(live, 1.0 / np.where(live, variance, 1.0), np.inf) - omega
            nu = np.where(live, self.mean[:, model] / np.where(live, variance, 1.0) - self.shift[:, model], 0.0)
        return omega, tau, nu, live

    def __call__(self, hyperparameters: Sequence[MixtureHyperparameters]) -> list[FixedPoint | None]:
        """Each model's fixed point (``_solved``). The dual solver is factored at q's sites when a fixed point's response
        first asks for it (``_ensure``): a trial refused before that never does.

        A model asked at the hyperparameters and state of the fixed point it holds keeps it unsolved while others are solved: a
        joint fit's outer loop asks every model at each call. A call where every model is so solves them all, which leaves the
        oracle at the points the outer loop returns.

        A model that has spent its ``pass_allowance`` is refused every new trial after the first call, at no sweep: the outer
        loop ends it uncertified by its own rules, and the fit returns its best-ELBO state (``restore_best``). The first
        refusal counts in ``unresolved`` and is marked in ``allowance_spent``."""
        _collect_cycles()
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
        solved = self._solved(hyperparameters, solving) if solving else []
        self.refreshes += bool(solved)
        for model in solved:
            self._fixed_point(model, hyperparameters[model])
            state, best = self._at[model], self.best[model]
            if state.elbo > (-np.inf if best is None else best[0].elbo):
                self.best[model] = state, hyperparameters[model]
        return [self._held[model][2] if model in held or model in solved else None for model in range(self.model_count)]

    def _solved(self, hyperparameters: Sequence[MixtureHyperparameters], solving: Sequence[int]) -> list[int]:
        """The models ``solving`` each at the fixed point of the higher ELBO between the solve from the carried state and,
        after this oracle's first call, the solve from the start, the other models left as they are. A model that reaches
        no fixed point is put back alone. Returns the solved models. The carried solves run side by side, then the cold ones
        (``_solve_models``).

        A cold solve gets as many passes as the model's carried solve took, so one known to need more is not run. Its need is
        measured by the first call, which starts there, and by every cold solve that runs. An old need can exceed today's, so
        the cold solve also runs at the model's 1st, 2nd, 4th, 8th, ... budgeted call: one that has become quick is found within
        a doubling of the calls so far, at about log2 R extra solves in R calls."""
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
        for model, state in zip(solving, entry):
            self._restore_state(max(candidates[model], key=lambda candidate: candidate.elbo, default=state), model)
        solved = [model for model in solving if candidates[model]]
        del candidates
        for model in range(self.model_count):
            omega, _tau, _nu, _live = self._sites(model)
            self.effective[model] = max(float(np.sum(omega * self.variance[:, model])), _EPSILON * self.prior.variant_count)
        return solved

    def restore_best(self, hyperparameters: Sequence[MixtureHyperparameters], tolerance: float) -> tuple[tuple[MixtureHyperparameters, ...], BoolArray]:
        """Each model back at its highest-ELBO refreshed state where that is above where the outer loop ended by more than
        ``tolerance``; returns each model's hyperparameters and which models were restored (their outer-loop diagnostics
        describe another state: ``fit_empirical_bayes``)."""
        chosen, restored = list(hyperparameters), np.zeros(self.model_count, dtype=bool)
        for model, best in enumerate(self.best):
            if best is not None and best[0].elbo > self.elbo[model] + tolerance:
                self._restore_state(best[0], model)
                chosen[model], restored[model] = best[1], True
        # The outer loop is over: nothing goes back to a trial's state, and the mode search runs beside what is held.
        self.best, self._best_factored, self._held, self._at = ([None] * self.model_count for _record in range(4))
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
        omega, tau, _nu, live = self._sites(model)
        noise = float(self.noise[model])
        squares = self.member_squares[:, model].copy()
        # The fixed point's restore point is its model's state, and its responses read those same arrays.
        state = self._state(model)
        mean, variance, shift, third, fourth, residual = (getattr(state, name) for name in _MODEL_STATE_ARRAYS)
        mean_by_omega = np.where(live, -0.5 * (third + 2.0 * mean * variance), 0.0)
        variance_by_shift = np.where(live, third, 0.0)
        variance_by_omega = np.where(live, -0.5 * (fourth - variance * variance) - mean * third, 0.0)
        residual_dimension = float(self.residual_dimension[model])
        # The metric this fixed point was solved in, held: a later trial may move a binary model's sites.
        metric = (self.models, self.root)
        binary = self.sites[model] is not None
        group_variance = np.bincount(self.ties.group, weights=variance, minlength=self.ties.group_count)
        # R^-1 right: the dual solver's A = Xp'Xp / sigma^2 + diag(tau) at these sites is R itself. The solves hold the
        # oracle and this host snapshot only: ``_ensure`` refactors the shared solver when they are asked, so no old
        # device factor belongs to a point an outer state keeps.
        reached: list[float] = []
        solve = _member_solve(
            _relative_solve(self.gaussian, model, group_variance, lambda: self._ensure(state, model), reached), self.ties, tau, algebraic=True,
        )
        noise_solve: tuple[F64Array, float] | None = None

        def cavity_response(mean_by_z: F64Array, variance_by_z: F64Array, relative_tolerance: float) -> tuple[F64Array, F64Array]:
            # The docstring's formulas, R^-1 by the dual solver to the relative tolerance asked and Xp'Xp by tile passes.
            nonlocal noise_solve
            scaled = np.where(live[:, None], mean_by_z / np.where(live, variance, 1.0)[:, None], 0.0)
            if binary or noise_solve is not None:
                mean_step = solve(scaled, relative_tolerance)
                # Xp'Xp dm and r'Xp dm (``_response_products``: on the samples from one image X dm, which both read).
                products, residual_terms = self._response_products(residual, mean_step, model, metric)
            else:
                # The noise response's own R^-1 solve and products share this one's passes: one block
                # solve of both, each column to its own relative tolerance, and one image of all their columns.
                coupling = np.where(live, shift + mean_by_omega * omega / np.where(live, variance, 1.0), 0.0)[:, None]
                both = solve(np.hstack([scaled, coupling]), relative_tolerance)
                gram_both, residual_both = self._response_products(residual, both, model, metric)
                mean_step, products, residual_terms = both[:, :-1], gram_both[:, :-1], residual_both[:-1]
                mean_one, gram_one, residual_one = both[:, -1:], gram_both[:, -1:], float(residual_both[-1])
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

        posterior = GaussianPosterior(cavity_response=cavity_response, reached=lambda: max(reached, default=0.0))
        if self.solver_band is not None:
            split = MemberSplit(self.ties, tau, algebraic=True)

            def curvature(mean_by_x: F64Array, variance_by_x: F64Array, relative_tolerance: float) -> F64Array:
                try:
                    part = mean_field_curvature(
                        mean_by_x, variance_by_x, omega, (mean, variance, shift, third, fourth), None if binary else residual_dimension,
                        lambda right: self._inverse_form(right, split, omega, noise, model, metric, relative_tolerance),
                    )
                except np.linalg.LinAlgError as error:
                    raise self._unanswered(state, model, f"the curvature has no solution at q's sites: {error}") from error
                self._responds(model, state.version)
                return part

            posterior = GaussianPosterior(curvature=curvature)
        cavity = Cavity(precision=omega, shift=shift)
        offset = float(self.elbo[model]) - _data_value(self.prior, hyperparameters.coefficients, cavity, self.working_bytes)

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
            restore=restore, evidence_offset=offset,
        )
        self._held[model], self._at[model] = (hyperparameters, state, point), state
        return point

    def binary_component(self, model: int) -> BinaryComponent:
        """A binary model's ``BinaryComponent`` at this oracle's state and metric: two reads of the store (the
        covariates' cross-products C'W X and the predictor variances)."""
        model_sites = self.sites[model]
        assert model_sites is not None
        xp = self.gaussian.array_module
        covariates = np.asarray(_host(self.gaussian.covariates), dtype=np.float64)
        weighted = xp.asarray(self.weights[:, model:model + 1] * covariates)
        cross = np.zeros((self.ties.group_count, covariates.shape[1]))
        for start, stop, tile in self.gaussian.source.blocks():
            cross[start:stop] = np.asarray(_host(tile.rmatmat(weighted)), dtype=np.float64)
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
        ``mean``: the mixture's), with C'X from Stage 0; a binary model's, in its metric (W = diag(omega) and y its
        working response z), takes a read of the store."""
        xp = self.gaussian.array_module
        covariates = self.weights[:, model:model + 1] * np.asarray(_host(self.gaussian.covariates), dtype=np.float64)
        grouped = self._group_values(self.mean[:, model] if mean is None else np.asarray(mean, dtype=np.float64))
        right = covariates.T @ self.targets[:, model]
        if self.sites[model] is None:
            for index in range(self._ld.block_count):
                block = self._ld.block(index)
                right -= block.covariate_cross.T @ grouped[block.reduced_columns]
        else:
            for start, stop, tile in self.gaussian.source.blocks():
                right -= covariates.T @ np.asarray(_host(tile.matmat(xp.asarray(grouped[start:stop, None]))), dtype=np.float64)[:, 0]
        return np.asarray(_host(self.models.covariate_solve(xp.asarray(right[:, None]), xp.asarray([model]))), dtype=np.float64)[:, 0]


class _GramMeanField(_FullDataMeanField):
    """``_FullDataMeanField`` with its sweeps on Stage 0's banded Gram (``gram_space``): the same fixed points, ELBO, noise
    updates, responses and certificate, for quantitative models. A model's residual is carried as its fields c = Xp'r over
    the groups.

    A solve refines the far field, what the band leaves out. One read of the store gives the exact fields c at the current
    sums m0 and the far field f = c - (s - G_band m0); the sweeps run on the band with f held, to their own tolerance; the
    exact fields are read again, and another round follows while the change of f could still move the fixed point by more
    than the tolerance (its pending gain sum_j v_j df_j^2 / (2 sigma^4)). Where f stops changing, the band's fields plus f
    are the exact ones. A round can lower the exact ELBO, by d'F d / (2 sigma^2) for its step d and F = G - G_band. It is
    then redone from m0 with (lambda / 2 sigma^2) ||m - m0||^2 subtracted, lambda starting at the failed step's Rayleigh
    quotient and doubling until the round is accepted. A round whose pending gain does not shrink refuses the solve,
    counted in ``unresolved``. The pending gain is each coordinate's own, no bound on a slow direction of many, so
    ``stage2_wiring`` continues a band fit on the samples before accepting it."""

    _orders_share_reads = False

    def __init__(
        self, gaussian: DualGaussian, statistics: GenotypeSufficientStatistics, prior: ScaleMixturePrior, draw_count: int, working_bytes: int, seed: int,
        noise: F64Array, order_seed: int | None = None, start_mean: F64Array | None = None,
        sites: Sequence[BernoulliSites | None] | None = None, band: GramBand | None = None,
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
        super().__init__(gaussian, statistics, prior, draw_count, working_bytes, seed, noise, order_seed=order_seed, start_mean=start_mean, sites=sites)

    def _sweep_blocks(self) -> Sequence[I64Array]:
        # The band's parts: the summary band re-cuts Stage 0's blocks.
        return np.split(np.arange(self.band.group_count), np.asarray(self.band.starts)[1:self.band.block_count])

    def _grouped(self, values: F64Array) -> F64Array:
        return self._group_values(np.asarray(values, dtype=np.float64))

    def _band_product(self, grouped: F64Array) -> F64Array:
        values = np.asarray(grouped, dtype=np.float64)
        column = values.ndim == 1
        image = np.asarray(_host(self.band.product(values[:, None] if column else values, self.gaussian.array_module)), dtype=np.float64)
        return image[:, 0] if column else image

    def _exact_fields(self, model: int) -> tuple[F64Array, float]:
        """(c = Xp'r over the groups, ||r||^2) at the model's current means, r = y_P - Xp m: two reads of the store."""
        residual = self.projected_targets[model] - self._image(self.mean[:, model:model + 1], model)[:, 0]
        xp = self.gaussian.array_module
        projected = np.asarray(_host(self.models.complement(xp.asarray(residual[:, None]), xp.full(1, model, dtype=xp.int64))), dtype=np.float64)
        masked = xp.asarray(projected * self.root[:, model][:, None])
        fields = np.zeros(self.ties.group_count)
        for start, stop, tile in self.gaussian.source.blocks():
            fields[start:stop] = np.asarray(_host(tile.rmatmat(masked)), dtype=np.float64)[:, 0]
        return fields, float(residual @ residual)

    def _start_residual(self, model: int) -> F64Array:
        return self.band.scores[:, model].copy()

    def _residual_of(self, model: int) -> F64Array:
        return self._exact_fields(model)[0]

    def _residual_products(self, residual: F64Array, columns: F64Array, model: int, metric: tuple | None = None) -> F64Array:
        return np.asarray(residual, dtype=np.float64) @ self._grouped(columns)

    def _move_square(self, move: F64Array, residual_move: F64Array, model: int) -> float:
        # The fields c = Xp'r moved by -G d, so ||Xp d||^2 = d'G d is less their product with the move's group sums.
        return -float(self._grouped(move) @ residual_move)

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

    def _solve_models(
        self, models: Sequence[int], hyperparameters: Sequence[MixtureHyperparameters], budgets: Sequence[int | None],
    ) -> list[BaseException | None]:
        """One model at a time: a band sweep is one model's (``GramBand.sweep``), and a refinement round reads the
        oracle's last residual square and rounding (``_elbo``), its own model's."""
        outcomes: list[BaseException | None] = []
        for model, pass_budget in zip(models, budgets):
            try:
                self._solve_model(model, hyperparameters[model], pass_budget)
            except (_PassBudget, FloatingPointError, ZeroDivisionError) as error:
                outcomes.append(error)
                continue
            outcomes.append(None)
        return outcomes

    def _solve_model(self, model: int, hyperparameters: MixtureHyperparameters, pass_budget: int | None = None) -> None:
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
                        super()._solve_model(model, hyperparameters, pass_budget)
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
            super()._solve_model(model, hyperparameters, pass_budget)
            self.refinements += 1
            fields, residual_square = self._exact_fields(model)
            rounds += 1
        self._far[:, model], self._far_reference[:, model] = far, grouped
        self.residual[model] = fields

    def _elbo(self, model: int, divergence: float, weighted_variance: float, residual_square: float, sizes: float) -> tuple[float, float]:
        value, rounding = super()._elbo(model, divergence, weighted_variance, residual_square, sizes)
        self._last_residual_square, self._last_rounding = residual_square, rounding
        return value, rounding

    def log_far_field(self, model: int, mean: F64Array) -> None:
        """Logs what the band alone would leave out (``GramBand.far_field_ratio`` at E beta_g^2 = mbar_g^2 + its members'
        variances). The fit leaves nothing out: the refinement corrects the far field from the samples."""
        grouped = self._grouped(mean)
        spread = np.bincount(self.ties.group, weights=self.variance[:, model], minlength=self.ties.group_count)
        ratio = self.band.far_field_ratio(grouped * grouped + spread, float(self.noise[model]))
        log(f"gram space: the band alone would leave out a far field of ratio {ratio:.3g}; corrected by {self.refinements} refinement rounds")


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
    each round's solve and the rest, written as the loop runs); the fits are the unwrapped oracle's."""
    timed = TimedOracle(oracle)
    try:
        return fit_hyperparameters(prior, starts, timed, working_bytes, tolerance, courses)
    finally:
        timed.close()


def _ended_fits(oracle: "_FullDataMeanField", tolerance: float, reason: str = "") -> list[OuterFit]:
    """Each model's empirical Bayes where the outer loop raised after an allowance ended it (``EB_PASSES``), or raised
    ``NoCertifiedProgress`` in a fit from the prior: a model can be left at a state where the loop has no certified
    step and raises (``scale_mixture_ep.NoCertifiedProgress``: B + S indefinite after a walk outside every basin), which
    would lose the fit. Instead every model returns uncertified at its highest-ELBO refreshed state's hyperparameters
    (the fit then restores that state, ``restore_best``), its remaining gain, decrement and prediction move unmeasured
    (infinite) and its step's stationarity unchecked; the loop's counts of steps and halvings went with it (zero here),
    its unresolved trials are the oracle's, and ``reason`` is why. The caller has put the oracle back at those states."""
    fits: list[OuterFit] = []
    for model, (_state, hyperparameters) in enumerate(oracle.best):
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
    """The prior of each model of ``gaussian``, learned from ``prior`` on (see the module docstring). ``seed`` draws the
    certificate's probes.

    - ``sites``: each binary model's starting sites (``binary_likelihood``), None for a quantitative model. The dual solver is
      already in their metric, and ``statistics`` are those of the start's equal-weight problem (``BernoulliSites.start``).
    - ``starts``, ``start_noise``, ``start_mean``: continue an earlier fit (``EmpiricalBayesFit.continuation``) from its
      hyperparameters carried to this prior, in place of the nested search.
    - ``band``: sweep on the banded Gram (``_GramMeanField``).
    - ``mixture_start``, ``mode_orders``: where the mode search starts and how many orders it tries (``_mode_mixture``).

    The certificate describes the returned state. A model returned at its best-ELBO state, not where the outer loop ended
    (``restore_best``), has that loop's terms withheld (NaN) and its outer criterion unmet. A fit from the prior whose outer
    loop makes no certified progress returns its best states too, uncertified (``_ended_fits``); a continuation raises, for
    its caller to fit from the prior or keep the fit it continued."""
    continued = starts is not None
    # The empirical Bayes' passes over the variants run on the Gaussian's device (``scale_mixture_ep.device_scope``).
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
    extra_oracle = {} if band is None else {"band": band}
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
            if (spent or stuck) and all(best is not None for best in oracle.best):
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
                for model, (state, _hyperparameters) in enumerate(oracle.best):
                    oracle._restore_state(state, model)
                return oracle, ended(model_prior, _ended_fits(oracle, 0.5 / draw_count, reason))
            # The oracle's refusals say why it had no fixed point; they belong with the failure.
            raise FloatingPointError(f"{error}; mean_field refusals: {oracle.refusals}") from error
        finally:
            if factor is not None:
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
    if gram_route:
        for model in range(model_count):
            fixed_points.log_far_field(model, mixture.mean[:, model])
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
        site_precision=fixed_points.site_precision,
        site_shift=fixed_points.site_shift,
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
            mean_error=fixed_points.mean_error,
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
        ),
    )


def _ridge_mean(
    gaussian: DualGaussian, statistics: GenotypeSufficientStatistics, prior: ScaleMixturePrior, moments: Sequence[MomentStart], draw_count: int,
    noise: F64Array | None = None,
) -> F64Array:
    """Each model's members' posterior means under the prior family's Gaussian member, beta_j ~ N(0, v u_j) with v the
    moment start's mean variance (``moment_starts``, the heritability's moment estimate) and u_j = e^(o_j): the dense
    end of the architectures, solved by the dual solver at uniform Gaussian sites, in the dual solver's current metric
    at ``noise`` (the moment start's, or a binary model's known 1). Tied members split their group's mean by their prior
    variances (the Gaussian posterior's split between identical columns)."""
    ties = TieGroups.from_tie_map(statistics.tie_map)
    offsets = np.exp(np.asarray(prior.log_variance_offset, dtype=np.float64))
    variances = np.array([float(moment.mean_variance) for moment in moments])
    precision = 1.0 / (offsets[:, None] * variances[None, :])
    shift = np.zeros_like(precision)
    group_precision, group_shift = group_sites(ties, precision, shift)
    gaussian.iterate(
        site_precision=group_precision, site_shift=group_shift,
        noise_variance=np.array([float(moment.noise) for moment in moments]) if noise is None else np.asarray(noise, dtype=np.float64),
        error_bound=np.full(len(moments), np.sqrt(1.0 / draw_count)), probe_residual_ratio=_HALF_PRECISION,
    )
    group_mean = np.asarray(_host(gaussian.mean), dtype=np.float64)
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


class _Component(NamedTuple):
    """One fixed point of one model, as the mode mixture holds it: ``binary`` is None for a quantitative model."""

    mean: F64Array
    residual: F64Array
    shift: F64Array
    omega: F64Array
    elbo: float
    binary: BinaryComponent | None
    mean_move: float
    noise_gain: float
    noise: float


class _OrderSearch(_FullDataMeanField):
    """Coordinate ascents of ``main``'s quantitative models from zero, side by side: each column is one model in one random member
    order, and a round sweeps every running column with one read of the genotypes.

    An order shuffles the members inside each LD block, so a column enters a block knowing the others only through its residual.
    One product gives all columns' fields X_b'r there, each column sweeps on Stage 0's Gram of the block (``order_sweeps``: the
    models of a group share its training rows and covariates), and one more product takes the moves out of the residuals. In exact
    arithmetic a column visits the states of ``_sweep`` in its order. The residuals move by the genotypes themselves, so the
    float32 rounding of the stored Gram stays within one block's sweep. A column holds its mean, shift and residual; its other
    moments live as long as the block's sweep."""

    _logs_solves = False

    def __init__(self, main: _FullDataMeanField, models: Sequence[int], orders: Sequence[int], seed: int) -> None:
        self.main, self.prior, self.draw_count = main, main.prior, main.draw_count
        self.models_of = np.tile(np.asarray(models, dtype=np.int64), len(orders))
        self.order_of = np.repeat(np.arange(len(orders)), len(models))
        self.model_count = columns = self.models_of.shape[0]
        self.sites = [None] * columns
        self.noise = main.noise[self.models_of]
        self.residual_dimension, self.training_counts, self.covariate_rank = (
            values[self.models_of] for values in (main.residual_dimension, main.training_counts, main.covariate_rank)
        )
        self.elbo = np.full(columns, -np.inf)
        self.mean_move, self.noise_gain = np.full(columns, np.inf), np.full(columns, np.inf)
        self.passes, self.model_passes = 0, np.zeros(columns, dtype=np.int64)
        self.mean, self.shift = np.zeros((columns, main.prior.variant_count)), np.zeros((columns, main.prior.variant_count))
        self.residual = np.stack([main._start_residual(model) for model in self.models_of], axis=1)
        generators = [np.random.default_rng([seed, order]) for order in orders]
        self.places = [
            np.stack([generator.permutation(np.arange(members.shape[0])) for generator in generators]).astype(np.int32) for members in main.member_blocks
        ]

    @staticmethod
    def order_bytes(main: _FullDataMeanField, models: Sequence[int]) -> int:
        """What one order holds for ``models``: a mean, a shift, a residual and a round's copy of it each, and its places."""
        return 2 * _FLOAT_BYTES * len(models) * (main.prior.variant_count + main.sample_count) + 4 * main.prior.variant_count

    def _sweep(self, column: int, hyperparameters: MixtureHyperparameters) -> tuple[float, float, float, float]:
        return self._sweeps({column: hyperparameters})[column]

    def _sweeps(self, requests: dict[int, MixtureHyperparameters]) -> dict[int, tuple[float, float, float, float]]:
        main, prior = self.main, self.prior
        xp = main.gaussian.array_module
        columns = np.array(sorted(requests), dtype=np.int64)
        models, first, laws = np.unique(self.models_of[columns], return_index=True, return_inverse=True)
        coefficients = [requests[int(column)].coefficients for column in columns[first]]
        log_density = np.stack([class_log_density(prior, values) for values in coefficients])
        scales = np.stack([log_scale(prior, values) for values in coefficients])
        column_models = xp.asarray(self.models_of[columns])
        residuals, noise, totals = np.asfortranarray(self.residual[:, columns]), self.noise[columns], np.zeros((columns.shape[0], 3))
        group_squares = np.zeros((models.shape[0], main.ties.group_count))
        group_squares[:, main.ties.group] = main.member_squares[:, models].T
        blocks = zip(main.gaussian.source.blocks(), main.grams.within, main.member_blocks, self.places, strict=True)
        for (start, stop, tile), gram, members, places in blocks:
            fields = np.ascontiguousarray(np.asarray(_host(tile.rmatmat(xp.asarray(residuals))), dtype=np.float64).T)
            log_node_variance = np.ascontiguousarray(scales[:, members, None] + prior.log_variance_grid)
            with np.errstate(over="ignore"):
                node_variance = np.exp(log_node_variance)
            block, moved = np.ix_(columns, members), np.zeros_like(fields)
            mean, shift = self.mean[block], self.shift[block]
            order_sweeps(
                np.asarray(gram), fields, places[self.order_of[columns]], laws, main.ties.group[members] - start, main.sign[members],
                np.ascontiguousarray(group_squares[:, start:stop]), main.class_index[members], log_density, node_variance, log_node_variance, noise,
                mean, shift, moved, totals,
            )
            self.mean[block], self.shift[block] = mean, shift
            image = tile.matmat(xp.asarray(np.ascontiguousarray(moved.T)))
            residuals -= np.asarray(_host(main.models.design_to_sample(image, column_models)), dtype=np.float64)
        self.residual[:, columns] = residuals
        self.passes += 1
        self.model_passes[columns] += 1
        squares = np.einsum("ij,ij->j", residuals, residuals)
        return {
            int(column): (float(totals[index, 0]), float(totals[index, 1]), float(squares[index]), float(totals[index, 2]))
            for index, column in enumerate(columns)
        }

    def solved(self, hyperparameters: Sequence[MixtureHyperparameters]) -> list[int]:
        """Every column at its fixed point; the columns that reached one."""
        started = time.perf_counter()
        outcomes = self._solve_models(range(self.model_count), [hyperparameters[model] for model in self.models_of], [None] * self.model_count)
        solved = [column for column, outcome in enumerate(outcomes) if outcome is None]
        log(
            f"mode search: {self.model_count} solves from zero side by side, {self.model_count - len(solved)} refused, {self.passes} reads of the genotypes, "
            f"{float(np.mean(self.model_passes)):.1f} sweeps a solve, {time.perf_counter() - started:.1f} s"
        )
        return solved

    def component(self, column: int) -> _Component:
        noise = float(self.noise[column])
        return _Component(
            self.mean[column].copy(), self.residual[:, column].copy(), self.shift[column].copy(), self.main.member_squares[:, self.models_of[column]] / noise,
            float(self.elbo[column]), None, float(self.mean_move[column]), float(self.noise_gain[column]), noise,
        )


def _component(oracle: "_FullDataMeanField", model: int) -> _Component:
    """A copy of the fixed point that ``oracle`` holds of ``model``."""
    return _Component(
        oracle.mean[:, model].copy(), oracle.residual[model].copy(), oracle.shift[:, model].copy(), oracle.member_squares[:, model] / oracle.noise[model],
        float(oracle.elbo[model]), None if oracle.sites[model] is None else oracle.binary_component(model),
        float(oracle.mean_move[model]), float(oracle.noise_gain[model]), float(oracle.noise[model]),
    )


def _mode_mixture(
    main: "_FullDataMeanField", gaussian: DualGaussian, statistics: GenotypeSufficientStatistics, prior: ScaleMixturePrior, draw_count: int,
    working_bytes: int, seed: int, hyperparameters: tuple[MixtureHyperparameters, ...], moments: Sequence[MomentStart] = (),
    start: MixtureStart | None = None, orders: int | None = None, models: Sequence[int] | None = None,
) -> _Mixture:
    """The mean-field fit's mixture over coordinate ascent's modes: between near-duplicate
    columns the posterior is multimodal and the product family holds one mode, the column visited first taking the
    effect, while the posterior mean averages them. Each model's mixture is its own, as when it is fitted alone; one
    outside ``models`` (None: every model) is its main fixed point alone, unsearched and unsettled.

    The components are fixed points at the fitted hyperparameters: the main one, the one from the Gaussian member's
    posterior mean (``_ridge_mean``, when ``moments`` are given), and one from zero in each of K random within-block
    member orders. Each is weighted by its evidence, exp(ELBO), and a repeat of a held mode, one within the draws'
    resolution ||Xp d||^2 / sigma^2 <= 1/K of it, is merged into it. No more than K orders are tried, since the scorer's K
    draws (``draw_laws.ProductMixtureDraws``) represent no more components, and no fewer: a search that ended at the first
    order that moved nothing left which mode a fit scores to the chance of its first orders. After them the search is
    settled where its last admitted order moved the model's weighted fitted values within the resolution, and else ends
    unresolved, as it does with no admitted order. A refused order spends its attempt.

    A binary model's components each start from the main fixed point's sites and move their own; a move of the fitted
    values is measured in the main fixed point's metric at its known unit noise.

    A continuation (``start``: a fit from a saved model) solves the earlier fit's components first, each from its own
    means and noise, the pair at which it was a fixed point, and admits them where they end. A model keeps its earlier
    settled search, with neither the ridge start nor an order, where no such solve is refused and its main fixed point
    came back: this fit's is within the resolution of the earlier one, or of an earlier component that is still where it
    was. The other components need not come back: an earlier solve can have stopped short of its fixed point, or on a
    plateau. Any other model searches as without a start, the components it solved held.

    A seeded search (``orders``: ``WorkspaceConfig.mode_orders``) is the comparison's short one: every start component of
    every model, whatever its earlier search settled and whichever solve is refused, the ridge start, then ``orders``
    orders. Two arms given the same starts and orders search alike. It is never settled, and a note among the refusals
    says so; nothing is counted unresolved for its shorter budget.

    A quantitative model's orders are solved side by side (``_OrderSearch``). The ridge start and the orders are never factored by the dual solver:
    nothing here or after it reads a factor. The repeat and settling tests of a quantitative model read no store either:
    each component carries its residual, and a move's fitted values are the residuals' difference (``_move_square``)."""
    count = main.model_count
    chosen = np.ones(count, dtype=bool)
    if models is not None:
        chosen[:] = False
        chosen[list(models)] = True
    # Each model's components, its main fixed point first.
    held = [[_component(main, model)] for model in range(count)]

    def weighted(model: int) -> tuple[F64Array, F64Array, F64Array]:
        """The model's average over its components: the mean, its residual (affine in the mean), and the weights."""
        values = np.array([component.elbo for component in held[model]])
        weights = np.exp(values - values.max())
        weights /= weights.sum()
        return weights @ np.array([component.mean for component in held[model]]), weights @ np.array([component.residual for component in held[model]]), weights

    def moved(model: int, component: _Component, mean: F64Array, residual: F64Array) -> float:
        """How far a fixed point is from a state, ||Xp d||^2 / sigma^2 at the main fixed point's noise."""
        return main._move_square(component.mean - mean, component.residual - residual, model) / float(main.noise[model])

    def admit(components: dict[int, _Component]) -> None:
        """Per model a new mode, or a repeat of a held one, of which the one with the higher evidence stays: the mixture is over
        distinct modes, each weighted by its own mass once."""
        for model, component in components.items():
            for index, kept in enumerate(held[model]):
                if moved(model, component, kept.mean, kept.residual) <= 1.0 / draw_count:
                    if component.elbo > kept.elbo:
                        held[model][index] = component
                    break
            else:
                held[model].append(component)

    def solved_by(oracle: "_FullDataMeanField", models: Sequence[int]) -> dict[int, _Component]:
        """The fixed points that ``oracle`` reaches of ``models``; its panel Grams, no other component's, are released."""
        solved = oracle._solved(list(hyperparameters), models)
        unresolved[:] += oracle.unresolved
        oracle._panel_grams.clear()
        return {model: _component(oracle, model) for model in solved}

    def from_orders(models: Sequence[int], budget: int) -> Iterator[dict[int, _Component]]:
        """Per random order 1 to ``budget``, the fixed points it leads ``models`` to from zero, without those whose solve is refused."""
        if not main._orders_share_reads or any(main.sites[model] is not None for model in models):
            for order in range(1, budget + 1):
                yield solved_by(type(main)(
                    gaussian, statistics, prior, draw_count, working_bytes, seed, main.noise.copy(), order_seed=order, **main._siblings, sites=list(main.sites),
                ), models)
            return
        broker, each = current_broker(), _OrderSearch.order_bytes(main, models)
        # As many orders side by side as the memory holds next to the working set of the products.
        width = max(1, budget if broker is None else min(budget, (broker.reclaimable(HOST) - working_bytes) // each))
        for first in range(1, budget + 1, width):
            batch = range(first, min(first + width, budget + 1))
            with contextlib.nullcontext() if broker is None else broker.reserve(HOST, len(batch) * each, "the mode search's orders"):
                search = _OrderSearch(main, models, batch, seed)
                solved = set(search.solved(hyperparameters))
                for column in range(0, search.model_count, len(models)):
                    yield {model: search.component(column + index) for index, model in enumerate(models) if column + index in solved}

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
            solved = solved_by(oracle, solving)
            if not seeded:
                # A seeded search goes on to its next start: each start is tried, whatever an earlier one did.
                found[[model for model in solving if model not in solved]] = False
            for model, component in solved.items():
                travelled = moved(model, component, start_means[:, model], oracle._cold_residual[model])
                solved_count[model] += 1
                log(
                    f"mode mixture: model {model}: start component {index}: ELBO {component.elbo:.6f}, "
                    f"{component.elbo - held[model][0].elbo:+.4f} nats from the main fixed point; it moved "
                    f"{travelled * draw_count:.3g} resolutions from its start"
                )
                # Only until the main fixed point has come back: where the other components end is not read.
                if not main_found[model] and travelled <= 1.0 / draw_count:
                    main_found[model] = moved(model, component, main.mean[:, model], main.residual[model]) <= 1.0 / draw_count
            admit(solved)
            del oracle, solved
        settled = np.zeros(count, dtype=bool) if seeded else found & main_found
        for model in np.flatnonzero(chosen):
            log(
                f"mode mixture: model {model}: {int(solved_count[model])} of the earlier fit's {int(start.counts[model])} components solved "
                "again here: " + (
                    f"a seeded search, {len(held[model])} modes held, ELBO best {max(component.elbo for component in held[model]):.6f}, main "
                    f"{held[model][0].elbo:.6f}; then the ridge start and {orders} orders" if seeded
                    else f"its main fixed point came back, so its settled search stands on their {len(held[model])} modes" if settled[model]
                    else "searching from the ridge start and the orders as without them"
                )
            )
    average = [weighted(model) for model in range(count)]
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
        # The ridge's solve took the shared solver from the main fixed point, whose next response factors again.
        main._solver_version[:] = -1
        admit(solved_by(ridge, searching))
        average = [weighted(model) for model in range(count)]
        del ridge
    for solved in from_orders(searching, draw_count if orders is None else orders) if searching else ():
        admit(solved)
        for model in solved:
            updated = weighted(model)
            last_move[model] = main._move_square(updated[0] - average[model][0], updated[1] - average[model][1], model) / float(main.noise[model])
            average[model] = updated
    if seeded:
        for model in np.flatnonzero(chosen):
            note = (
                f"model {model}: the mode mixture's search was seeded: {0 if start is None else int(start.counts[model])} start components, "
                f"the ridge start and {orders} orders in place of the whole-budget search of {draw_count}: {len(held[model])} modes, not settled"
            )
            log(f"mode mixture: {note}")
            refusals.append(note)
    else:
        settled[searching] = last_move[searching] <= 1.0 / draw_count
        for model in np.flatnonzero(chosen & ~settled):
            unresolved[model] += 1
            refusals.append(
                f"model {int(model)}: the mode mixture tried its budget of {draw_count} orders (one per draw that can represent a component) "
                f"without settling: {len(held[model])} components, unresolved"
            )
    counts = np.array([len(components) for components in held], dtype=np.int64)
    weights = np.zeros((int(counts.max()), count))
    for model in range(count):
        average[model] = weighted(model)
        weights[: counts[model], model] = average[model][2]

    # The components in rows of one per model; a model with fewer has its last again, at weight zero.
    rows = [[components[min(index, len(components) - 1)] for components in held] for index in range(int(counts.max()))]

    return _Mixture(
        mean=np.column_stack([mean for mean, _residual, _weights in average]),
        components=tuple((np.column_stack([component.shift for component in row]), np.column_stack([component.omega for component in row])) for row in rows),
        weights=weights,
        binaries=tuple(tuple(component.binary for component in row) for row in rows),
        counts=counts,
        mean_move=np.array([max(component.mean_move for component in components) for components in held]),
        noise_gain=np.array([max(component.noise_gain for component in components) for components in held]),
        unresolved=unresolved,
        refusals=tuple(refusals),
        component_means=tuple(np.column_stack([component.mean for component in row]) for row in rows),
        component_noises=tuple(np.array([component.noise for component in row]) for row in rows),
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
    assert fit.member_mean is not None and fit.member_shift is not None and fit.member_omega is not None and fit.covariate_coefficients is not None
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
            weights=np.asarray(weights, dtype=np.float64) / float(np.sum(weights)), key=seed_key(seed), draw_count=draw_count,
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
