"""Each group of models fitted on the full data, and their scoring models.

``fit_empirical_bayes`` learns each model's prior (``scale_mixture_ep.fit_hyperparameters``: its evidence, gradient and
curvature, and the outer steps) from the mean-field fixed points of ``_FullDataMeanField``: the product
q = prod_j q_j of ``mean_field`` by coordinate ascent on the ELBO, one pass over the genotypes per sweep, with the
noise variance at its stationary value. ``_GramMeanField`` reaches the same fixed points with its sweeps on Stage 0's
banded Gram. The priors are nested: one variance for every effect first (``fit_place``; not for yes/no traits), then the class
densities from there, then the annotation groups. The first starts from each trait's residual variance split into a genetic and a noise part by
Haseman-Elston moments (``moment_starts``), so the genetic variance never starts above the phenotypic. A stage that ends with
less evidence than a start without penalty is taken back to that start (``keep_start``): between no effect and a weak signal the evidence has
a valley, which a richer prior's steps can cross downwards but not back. Its ``search`` then averages over the fixed points that coordinate
ascent has at the fitted prior (``_mode_mixture``). A yes/no trait's evidence often can't tell the learned prior from one variance for every
effect, so its average goes over both and over each one's overall variance (``_average_priors``). With K draws at scoring, everything is solved
to 1 / (2K) nats, the draws' own resolution.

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
from dataclasses import dataclass, replace
from functools import cached_property, partial
from typing import Any, Callable, Generator, Iterator, NamedTuple, Sequence

import time

import numpy as np
from scipy.linalg import hadamard

from sv_pgs._typing import BoolArray, F64Array, I64Array
from sv_pgs.config import TraitType
from sv_pgs.band_solve import BandFactor, inverse_form, mean_field_curvature
from sv_pgs.device_plan import block_devices, native_blocks
from sv_pgs.device_sweep import PANEL, CudaPanelKernels, PanelGrams, PanelSweeps, SweepLayout
from sv_pgs.binary_likelihood import BernoulliSites, BinaryComponent, SiteAscent, covariate_evidence, mixture_covariates, training_prevalence
from sv_pgs.draw_laws import ProductMixtureDraws, seed_key, tile_rows
from sv_pgs.dual_solve import DualGaussian, DualModels, certified_block_cg, column_squares, mean_right_hand_side
from sv_pgs.fast_scoring import ScoringModel
from sv_pgs.host_kernels import row_sums
from sv_pgs.host_sweep import CpuPanelKernels
from sv_pgs.memory_broker import HOST, Lease, current_broker, device_pool, grantable, to_host
from sv_pgs.genotype_statistics import GenotypeSufficientStatistics
from sv_pgs.gram_space import GramBand
from sv_pgs.model_acceptance import SIZE_OPEN
from sv_pgs.phase_timer import GB, TimedOracle, timing
from sv_pgs.prior_average import LOGISTIC_VARIANCE, VALUE_SPACINGS, expected_heritability, heritability_prior, variance_walk
from sv_pgs.progress import log
from sv_pgs.tie_members import MemberSplit, TieGroups, group_sites, member_moments
from sv_pgs.scale_mixture_ep import (
    _log_sum_exp,
    solve_key,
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
    _penalty_value,
    derived_lattice,
    fit_hyperparameters,
    fit_place,
    initial_hyperparameters,
    embed_hyperparameters,
    without_annotations,
    log_scale,
    moment_start,
    noise_gain,
)

_EPSILON = float(np.finfo(np.float64).eps)
_FLOAT_BYTES = np.dtype(np.float64).itemsize
EB_PASSES = 3_000
"""The most sweeps one model's empirical Bayes may use over a fit's stages. The outer loop's own stopping rule bounds no
work; past this the model is refused every new trial and returns its best state, uncertified. A solve gets what is left of them."""

SOLVE_PASSES = EB_PASSES
# The probes of a solution's determinant (``_FullDataMeanField.joint_gain``): sets with signs of their own, whose spread is the noise, and each set's probes.
JOINT_SETS = 4
JOINT_PROBES = 16
"""The most sweeps of a solve that no allowance ends: a stage's first one, and the one that puts the oracle back at the state a fit returns."""


def stage0_lattice(
    statistics: GenotypeSufficientStatistics, target_index: int, noise: float, log_variance_offset: F64Array, tolerance: float, highest: float = np.inf,
) -> tuple[F64Array, float, float]:
    """The start lattice for one trait from Stage 0's single-variant likelihoods: precision n R_jj / sigma^2 and shift
    X~_j' y / sigma^2, which bound every cavity's; one per tie member (its group's column, signed), with
    ``log_variance_offset`` over the members (Stage 0's active rows). ``highest``: the log variance past which one effect is as good as another."""
    ld = statistics.ld
    ties = TieGroups.from_tie_map(statistics.tie_map)
    single_precision = statistics.sample_count * ld.ld_diagonal() / noise
    single_shift = np.concatenate([ld.block(block_index).projected_score[:, target_index] for block_index in range(ld.block_count)]) / noise
    return derived_lattice(single_precision[ties.group], ties.sign * single_shift[ties.group], log_variance_offset, tolerance, highest)


def _tridiagonal(diagonal: F64Array, beside: F64Array) -> F64Array:
    """The symmetric tridiagonal matrix (r x k x k) of each of r columns, from its k diagonal entries (k x r) and the k - 1 beside them."""
    steps, columns = diagonal.shape
    matrix, at = np.zeros((columns, steps, steps)), np.arange(steps)
    matrix[:, at, at] = diagonal.T
    matrix[:, at[:-1], at[1:]] = matrix[:, at[1:], at[:-1]] = beside.T
    return matrix


def _error(sets: F64Array) -> float:
    """The standard error of the mean of independent estimates."""
    return float(np.std(sets, ddof=1) / np.sqrt(sets.size))


def _members_by_block(ties: TieGroups, blocks: Sequence[I64Array]) -> tuple[I64Array, ...]:
    """Each block's members in their order, for ``blocks`` that partition the groups."""
    block_of_group = np.full(ties.group_count, -1)  # a group in no block, which bincount refuses
    block_of_group[np.concatenate(blocks)] = np.repeat(np.arange(len(blocks)), [block.shape[0] for block in blocks])
    block = block_of_group[ties.group]
    return tuple(np.split(np.argsort(block, kind="stable"), np.cumsum(np.bincount(block, minlength=len(blocks)))[:-1]))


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


def moments_on_log_odds(moment: MomentStart, sites: BernoulliSites) -> MomentStart:
    """A yes/no trait's start from the ``moment`` of its sites' response: a share h^2 of the variance of zeros and ones is, to first
    order in the effects, a genetic variance of h^2 / (p (1 - p)) on the log odds, p the training prevalence.

    It starts at pi^2 / 3 at most, the logistic law's own variance, which makes the heritability of the liability one half. With few cases
    the moments can't tell h^2 and give one half of it, which would be a genetic variance of 1 / (2 p)."""
    prevalence = training_prevalence(sites.labels[sites.training])
    genetic = min(moment.heritability / (prevalence * (1.0 - prevalence)), LOGISTIC_VARIANCE)
    return replace(moment, genetic_variance=genetic, noise=1.0, mean_variance=moment.mean_variance * genetic / moment.genetic_variance)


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
    # The certificate's binding to the state the fit returns (``fit_empirical_bayes``). ``restored_best``: the model's
    # returned state is its best-ELBO one, not where the outer loop ended, so the outer loop's remaining gain, Newton
    # decrement and prediction move are withheld (NaN) and its criterion is unmet; ``budget_unresolved``: the mode
    # search's solves that ended unresolved, one where it tried all its orders without settling, and one where the
    # empirical Bayes spent its allowance of sweeps (a nonzero count also leaves the criterion unmet; a refused trial's
    # solve is in ``unresolved`` only, since the state returned is one whose own solve converged);
    # ``mixture_components``: the components of the returned mixture, whose largest mean move and noise gain the
    # fixed-point terms report; ``mixture_settled``: whether the model's mode search settled under the whole-budget
    # rule (``_mode_mixture``: its K orders tried, the last admitted one moving nothing);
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
    # The mean-field mixture's components (``_mode_mixture``): each fixed point's (shift, omega), members x models, omega
    # in the component's own metric; each scorer's draw picks a component from the weights
    # (``draw_laws.ProductMixtureDraws``), and ``member_mean`` is their weighted average.
    member_components: tuple[tuple[F64Array, F64Array], ...] = ()
    # Each component's weight per model (components x models), exp(ELBO) normalized.
    component_weights: F64Array | None = None
    # Per component, per model: a binary model's ``BinaryComponent`` (its covariate terms and training-row predictor
    # moments in its own metric), None for a quantitative model.
    binary_components: tuple = ()
    # Each component's noise variance per model.
    component_noises: tuple[F64Array, ...] = ()
    # Per component, per model: the coefficients of its prior and the log factor on that prior's variances (``_average_priors``), None for the fitted prior.
    component_priors: tuple = ()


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
    """Where a mode search starts (``_mode_mixture``): saved fits' fixed points on this fit's members (``warm_seeds.start_components``),
    each its members' means (members x models) at its own noise variance (one per model). A model's first ``counts`` are its own."""

    means: tuple[F64Array, ...]
    noises: tuple[F64Array, ...]
    counts: I64Array

    def __post_init__(self) -> None:
        counts = np.asarray(self.counts)
        if counts.ndim != 1 or counts.min(initial=1) < 1 or counts.max(initial=0) > len(self.means):
            raise ValueError("a mixture start needs, per model, a count of at least one of its components")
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


def _largest_error(solves: list[tuple[float, float]], asked: float) -> float:
    """``GaussianPosterior.reached`` from each solve's (request, largest relative error over its columns)."""
    return max((error for request, error in solves if request <= asked), default=0.0)


def _relative_solve(
    gaussian: Any, model: int, variances: F64Array, starts: dict | None = None, reached: list[tuple[float, float]] | None = None,
) -> Callable[[F64Array, float], F64Array]:
    """Sigma R, each column to relative error e in the posterior metric, from any solver with the dual solver's
    ``posterior_solve`` contract (``dual_solve.DualGaussian``), warm-started from
    ``starts`` (``_posterior``). ``reached`` receives each solve's request e and the largest relative error its
    certificates give over its columns: at most e, or above it where a column stopped at float64's floor."""

    def relative_solve(right: F64Array, relative_tolerance: float) -> F64Array:
        # A column is done when its certified error b is at most e times the lower bound on ||x||_A. The first b
        # takes ||x||_A^2 ~ sum_j r_j^2 z_j, which is exact for independent effects.
        #
        # The norm is the certificate's own, M = L |D| L' for A = L D L' with D the bulk block and the resolved sites'
        # Schur complement (``dual_solve.split_certificate``: |core| in place of the core), which is A itself where A is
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
            solved, certified, last = gaussian.posterior_solve(values[:, live], model, bound, start)
            solves += 1
            if memory is not None:
                if duals is None:
                    duals = gaussian.array_module.zeros((last.shape[0], values.shape[1]))
                duals[:, live] = last
            solved, certified = np.asarray(to_host(solved), dtype=np.float64), np.asarray(to_host(certified), dtype=np.float64)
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
            start = last[:, np.flatnonzero(~done)] if live.size else None
        if memory is not None and duals is not None:
            _hold_start(starts, memory, duals)
        # Each posterior solve logs its CG; this line is the response's whole, with each solve's image and solution reads and,
        # at new sites, the factor.
        timing("response_solve", time.perf_counter() - started, columns=values.shape[1], solves=solves, warm=int(held is not None))
        if reached is not None:
            reached.append((relative_tolerance, worst))
        return solution

    return relative_solve


def _member_solve(
    group_solve: Callable[[F64Array, float], F64Array], ties: TieGroups, member_precision: F64Array
) -> Callable[[F64Array, float], F64Array]:
    """Sigma R over the tie members from the solver's over the groups (``tie_members``): Sigma_members = C + W Sigma_groups W',
    with W the members' signed shares and C their covariance given their groups' sums."""
    split = MemberSplit(ties, member_precision)

    def solve(right: F64Array, relative_tolerance: float) -> F64Array:
        values = np.asarray(right, dtype=np.float64)
        return split.conditional(values) + split.weight[:, None] * group_solve(ties.sums(split.weight, values), relative_tolerance)[ties.group]

    return solve


def _times(source: Any, values: F64Array) -> Any:
    """X v (n x r), on the caller's device, for v (groups x r): one read of the store by all its devices (``map_reduce``)."""

    def add(start: int, stop: int, tile: Any, _shared: dict, _rows: dict, image: Any) -> None:
        tile.accumulate_matmat(source.array_module.asarray(values[start:stop]), image, 0.5 * _EPSILON)

    return source.map_reduce(add, {}, {}, (source.sample_count, values.shape[1]))


def _transposed_times(source: Any, samples: Any) -> F64Array:
    """X' u (groups x r) for u (n x r): one read of the store, u prepared once on each device, to float64's rounding."""
    back = np.empty((source.variant_count, samples.shape[1]))

    def write(start: int, stop: int, tile: Any, shared: dict, _rows: dict, _image: Any) -> None:
        if "operand" not in shared:
            shared["operand"] = tile.sample_operand(shared["samples"], 0.5 * _EPSILON)
        back[start:stop] = to_host(tile.rmatmat(shared["operand"]))

    source.map_reduce(write, {"samples": source.array_module.asarray(samples)}, {}, (1,))  # the products are rows: no sum
    return back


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
    # Per model, the passes this oracle's empirical Bayes may spend (``fit_empirical_bayes``: what is left of
    # ``EB_PASSES`` after the fit's earlier stages); None, a sibling oracle's, is unbounded (``__call__``).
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
    tau_j = 1/v_j - omega_j (``DualGaussian.set_sites``, ``posterior_solve``), and Xp'Xp c by two tile passes. No leave-block-out variance,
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
        self.seed = int(seed)
        self.ties = TieGroups.from_tie_map(statistics.tie_map)
        if prior.variant_count != self.ties.member_count:
            raise ValueError("the prior must be over Stage 0's active rows (the tie members), in their order")
        self._ld = statistics.ld
        self.member_blocks = _members_by_block(self.ties, self._sweep_blocks())
        if order_seed is not None:
            # A mixture component's sweep order (``_mode_mixture``): each block's members in a random order, so coordinate
            # ascent can end in another mode between near-duplicate columns.
            order = np.random.default_rng([seed, order_seed])
            self.member_blocks = tuple(order.permutation(members) for members in self.member_blocks)
        self.sign = np.asarray(self.ties.sign, dtype=np.float64)
        model_count = gaussian.model_count
        self.model_count = model_count
        self.training = np.asarray(to_host(gaussian.training), dtype=np.float64)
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
        self._training_targets = np.asarray(to_host(gaussian.targets), dtype=np.float64).copy()
        self._training_squares = np.asarray(to_host(gaussian.unit_squares), dtype=np.float64).copy()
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
        self.residual_dimension = self.training_counts - self.covariate_rank
        if np.any(self.residual_dimension <= 0):
            raise ValueError("a model's training rows do not outnumber its covariates' rank")
        self.class_index = np.asarray(prior.class_index, dtype=np.int64)
        self.noise = np.array(noise, dtype=np.float64, copy=True)
        self.noise[[model for model, model_sites in enumerate(self.sites) if model_sites is not None]] = 1.0
        # Each model's log factor on every prior variance (``_average_priors``).
        self.log_shift = np.zeros(model_count)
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
        # Each model's own passes over the store (its sweeps and its predictor-variance reads): a solve's pass budget
        # counts its model's, whichever other models' sweeps share its launches (``_solve_models``).
        self.model_passes = np.zeros(model_count, dtype=np.int64)
        # Where the sweeps' members live, built at the first one, and the models being swept with their hyperparameters:
        # their moments and residuals are with the sweeps' kernels until ``_fetch_moments``.
        self._layout: SweepLayout | None = None
        self._swept: tuple[dict[int, MixtureHyperparameters], PanelSweeps] | None = None
        self.version = 0
        # The curvature's posterior solves' last duals per (model, directions), their warm starts (``_posterior``).
        self._solve_starts = _SolveStarts()
        # Which state each model's column of the dual solver was last factored at (``_ensure``).
        self._solver_version = np.full(model_count, -1, dtype=np.int64)
        # Per model, 1 once its allowance is spent, and the band route's solves whose far field did not settle (reasons in refusals).
        self.unresolved = np.zeros(model_count, dtype=np.int64)
        # The count of passes at which a model's running solve is refused (``_solved``).
        self._last_pass = np.full(model_count, SOLVE_PASSES, dtype=np.int64)
        # Whether a model's empirical Bayes has spent its ``pass_allowance`` (``__call__``).
        self.allowance_spent = np.zeros(model_count, dtype=bool)
        metered = gaussian.array_module is np or self._device_pool() is not None
        self._panel_grams = PanelGrams(self._broker if metered else None)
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
        # Each model's first fixed point, where its hyperparameters have every penalty weight at infinity, and whether the
        # model was taken back to it (``keep_start``).
        self.start: list[tuple[_ModelState, MixtureHyperparameters] | None] = [None] * model_count
        self.kept_start = np.zeros(model_count, dtype=bool)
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
        repository's public binary fit read them 68 times, 48 with them held.

        The read's whitened regressions of the groups' columns on the covariates, and their whitener F, are held with the
        squares: ``_predictor_moments`` takes them from here."""
        if model_sites is None:
            return self._training_squares[:, model]
        key = model_sites.key
        entry = self._square_cache.get(key)
        if entry is not None:
            return entry[1][0]
        xp = self.gaussian.array_module
        single = DualModels(xp.asarray(model_sites.weights[:, None]), xp.zeros((self.gaussian.source.variant_count, 1)), self.gaussian.covariates, xp)
        regressions = np.empty((self.gaussian.source.variant_count, 1, int(single.covariates.shape[1])))
        squares = np.asarray(to_host(column_squares(self.gaussian.source, single, self.gaussian.count, regressions)), dtype=np.float64)[:, 0]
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

            lease = self._broker.admit(HOST, int(squares.nbytes + regressions.nbytes), "a binary model's column squares at sites held", evict)
            if lease is None:
                return squares
            lease.release_with(self)
        self._square_cache[key] = (weakref.ref(model_sites), (squares, regressions[:, 0], single.covariate_factor[0]), lease)
        return squares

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
        factor = np.asarray(to_host(self.models.covariate_factor), dtype=np.float64)
        self.covariate_rank = np.array([int(np.count_nonzero(np.any(factor[model] != 0.0, axis=0))) for model in range(self.model_count)], dtype=np.int64)
        self.member_squares = self.group_squares[self.ties.group]
        projected = np.asarray(to_host(self.models.complement(xp.asarray(self.root * self.targets), xp.arange(self.model_count))), dtype=np.float64)
        self.projected_targets = [np.ascontiguousarray(projected[:, model]) for model in range(self.model_count)]
        covariates = np.asarray(to_host(self.gaussian.covariates), dtype=np.float64)
        self._bernoulli_offset = np.zeros(self.model_count)
        self._bernoulli_size = np.zeros(self.model_count)
        # A binary model's expected log likelihood and minus its effects' divergence are at most zero, so no ELBO is above the entropy of its covariates.
        self._bernoulli_ceiling = np.zeros(self.model_count)
        for model, model_sites in enumerate(self.sites):
            if model_sites is not None:
                evidence = covariate_evidence(model_sites.weights, covariates)
                self._bernoulli_ceiling[model] = evidence + 0.5 * int(self.covariate_rank[model])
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
        """How many dense float64 columns of the design a panel Gram build may form at once, three (n x width) arrays of them alive:
        the members, one model's masked ones and the product's copy of these."""
        column_bytes = 3 * self.sample_count * np.dtype(np.float64).itemsize
        return max(1, grantable(self.gaussian.array_module, self.working_bytes) // column_bytes)

    def _predictor_moments(self, model: int) -> tuple[F64Array, F64Array]:
        """A binary model's E eta_i and Var eta_i under q on its training rows (0 elsewhere; ``binary_likelihood``).

        E eta_i = z_i - r_i / sqrt(omega_i). With U = C F (F F' = (C'WC)^+), a group's column less its weighted regression on
        the covariates is x_g - U b_g, b_g = U'W x_g. Its effect has variance V_g (its members' sum: each member is its own
        independent factor) and the covariates' coefficients have (C'WC)^+, so

            Var eta_i = sum_g V_g (x_ig - U_i b_g)^2 + |U_i|^2
                      = sum_g V_g x_ig^2 - 2 U_i (sum_g x_ig V_g b_g) + U_i (I + sum_g V_g b_g b_g') U_i'.

        One read of the store, whose products are as narrow as the covariates; the b_g are the column squares' read's
        (``_group_squares``), or this read's where the ledger holds them no more."""
        rows, root = self.training[:, model] > 0.0, self.root[:, model]
        mean = np.where(rows, self.targets[:, model] - self.residual[model] / np.where(rows, root, 1.0), 0.0)
        xp = self.gaussian.array_module
        entry = self._square_cache.get(self.sites[model].key)
        held, factor = (None, self.models.covariate_factor[model]) if entry is None else entry[1][1:]
        basis = xp.ascontiguousarray(self.models.covariates @ factor)
        weighted = xp.asarray(self.weights[:, model])[:, None] * basis if held is None else None
        variances = xp.asarray(np.bincount(self.ties.group, weights=self.variance[:, model], minlength=self.ties.group_count))
        squares, image, moment = xp.zeros(self.sample_count), xp.zeros(basis.shape), xp.eye(basis.shape[1])
        for start, stop, tile in self.gaussian.source.blocks():
            regressions = tile.rmatmat(weighted) if held is None else xp.asarray(held[start:stop])
            scaled = variances[start:stop, None] * regressions
            squares += tile.weighted_row_squares(variances[start:stop])
            image += tile.matmat(scaled)
            moment += regressions.T @ scaled
        self.gaussian.count.note(1, 0.0, "predictor-variances")
        self.passes += 1
        self.model_passes[model] += 1
        variance = squares + xp.sum((basis @ moment - 2.0 * image) * basis, axis=1)
        return mean, np.where(rows, np.asarray(to_host(variance), dtype=np.float64), 0.0)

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

    def _group_values(self, values: F64Array) -> F64Array:
        """sum_j s_j v_j per group, for member values (p_members x r)."""
        return self.ties.sums(self.sign, values)

    def _pieces(self, count: int) -> Iterator[tuple[int, int]]:
        """The members of a block whose node terms a sweep forms at once (``device_sweep``): no more than have two dense
        (n x width) float64 arrays in the working set."""
        width = max(1, self.working_bytes // (2 * self.sample_count * np.dtype(np.float64).itemsize))
        for start in range(0, count, width):
            yield start, min(start + width, count)

    def _metric(self, metric: tuple | None) -> tuple[DualModels, F64Array]:
        """(the projector, the root weights (n, M)): the current metric's, or a fixed point's own held one."""
        return (self.models, self.root) if metric is None else metric

    def _image(self, coefficients: F64Array, model: int | Sequence[int], metric: tuple | None = None) -> F64Array:
        """Xp c (n x r) for c (p x r): the tiles' X_b c_b, weighted (the training mask, or W^1/2) and projected, in one
        ``model``'s metric or each column in its own of r models."""
        models, root = self._metric(metric)
        xp = self.gaussian.array_module
        image = _times(self.gaussian.source, self._group_values(np.asarray(coefficients, dtype=np.float64)))
        masked = image * xp.asarray(root[:, model].reshape(self.sample_count, -1))
        columns = np.array(np.broadcast_to(model, image.shape[1]), dtype=np.int64)
        return np.asarray(to_host(models.complement(masked, xp.asarray(columns))), dtype=np.float64)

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

    def _sweep_blocks(self) -> Sequence[I64Array]:
        """The groups of each block a sweep visits in turn."""
        return [self._ld.block(index).reduced_columns for index in range(self._ld.block_count)]

    def _start_residual(self, model: int) -> F64Array:
        """The residual at zero means: y_P."""
        return self.projected_targets[model].copy()

    def _sample_residuals(self, models: Sequence[int]) -> list[F64Array]:
        """y_P - Xp m at the current means of each of ``models``: one read of the store."""
        images = self._image(self.mean[:, models], models)
        self.gaussian.count.note(len(models), 0.0, "residual")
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

    def _inverse_form(self, right: F64Array, split: MemberSplit, omega: F64Array, noise: float, model: int, metric: tuple, tolerance: float) -> F64Array:
        """T'R^-1 T for member columns T, R = diag(1/v - omega) + Xp'Xp / sigma^2 (``band_solve.inverse_form``): the members given
        their groups' sums, and the groups' form over the samples."""
        started, read_before = time.perf_counter(), self.solver_band.read_bytes
        grouped = self.ties.sums(split.weight, right)
        group_omega = np.zeros(self.ties.group_count)
        group_omega[self.ties.group] = omega
        precision = np.where(np.isfinite(split.group_precision), split.group_precision, 0.0)
        factor = BandFactor(self.solver_band, np.abs(split.group_precision) + group_omega, group_omega)
        factored = time.perf_counter()
        models, root = metric
        source, xp = self.gaussian.source, self.gaussian.array_module
        leases: list[Lease] = []
        weight, spent = xp.asarray(root[:, model])[:, None], [0.0, 0.0]

        def timed(entry: int, work: Callable[[F64Array], F64Array]) -> Callable[[F64Array], F64Array]:
            def call(values: F64Array) -> F64Array:
                began = time.perf_counter()
                result = work(values)
                spent[entry] += time.perf_counter() - began
                return result

            return call

        def product(values: F64Array) -> F64Array:
            if self._broker is not None:
                leases.append(self._broker.reserve(HOST, 2 * values.nbytes, "the band solve's blocks"))  # (Q, M^-1 Q) of this step
            image = _times(source, values)
            projected = weight * models.complement(image * weight, xp.full(values.shape[1], model, dtype=xp.int64))
            return precision[:, None] * values + _transposed_times(source, projected) / noise

        try:
            form, rank, products = inverse_form(timed(0, product), timed(1, factor.solve), grouped, tolerance)
        finally:
            for lease in leases:
                lease.release()
        timing(
            "curvature_form", time.perf_counter() - started, factor=factored - started, read_gb=(self.solver_band.read_bytes - read_before) / GB,
            columns=right.shape[1], rank=rank, products=products, products_s=spent[0], solves_s=spent[1], coupling=factor.coupling, wider=int(np.count_nonzero(split.group_precision < 0.0)),
        )
        return split.conditional_form(right) + form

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

    @cached_property
    def _kernels(self) -> CpuPanelKernels | CudaPanelKernels:
        """The sweeps' kernels where the fit runs."""
        xp = self.gaussian.array_module
        return CpuPanelKernels() if xp is np else CudaPanelKernels(xp, self.prior.grid_size)

    def _sweeps(self, requests: dict[int, MixtureHyperparameters]) -> dict[int, tuple[float, float, float, float]]:
        """One sweep of each requested model (model -> its hyperparameters) on the store's codes, all of them in one
        pass over the blocks, on the device that holds each block's codes (``device_sweep.PanelSweeps``, which keeps the
        moments there from one request to the next of the same models: ``_fetch_moments``); each model's divergence sum_j
        KL(q_j || p_j), weighted variance sum_j ||x_j||^2 v_j, residual square and the sizes of the divergence's pieces.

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
                xp, self._kernels, self._layout, grams=self._panel_grams,
                keys=[(model, b"" if self.sites[model] is None else self.sites[model].key) for model in models], masks=self.root[:, models].T,
                residuals=np.stack([self.residual[model] for model in models]),
                log_density=np.stack([class_log_density(prior, requests[model].coefficients) for model in models]),
                grid=np.asarray(prior.log_variance_grid, dtype=np.float64),
                log_scale=np.column_stack([log_scale(prior, requests[model].coefficients) + self.log_shift[model] for model in models]),
                squares=self.member_squares[:, models], mean=self.mean[:, models],
                covariate_factors=[self.models.covariate_factor[model] for model in models], gram_columns=lambda: max(PANEL, self._dense_columns() // PANEL * PANEL),
                every_panel=self._kernels.checking > 0 and not self.gaussian.panels_checked[models].all(),
            )
        # A sweep that fails leaves the oracle's moments and residuals where they were, never the devices' half-swept ones.
        swept, self._swept = self._swept, None
        with contextlib.closing(native_blocks(source, xp)) as tiles:
            residuals, totals = swept[1].sweep(tiles, self.noise[models])
        self._swept = swept
        # A model whose sweep is not finite is refused, and its check says nothing.
        if self._kernels.checking:
            self.gaussian.panels_checked[models] |= np.isfinite(totals).all(axis=1) & np.isfinite(residuals).all(axis=1)
        self.gaussian.count.note(len(models), 0.0, "sweep")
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

    def joint_gain(self, model: int) -> F64Array:
        """What the model's ELBO gains where its effects have a joint law: -1/2 log|I + M|, M_ij = a_i a_j (r_ij - [i = j]), with a_j^2 = omega_j v_j and
        r the columns' correlations in the model's metric.

        A Gaussian posterior of precision R has the product law v_j = 1 / R_jj, whose ELBO is -1/2 log|R diag(v)| below the evidence: nothing where
        no columns are correlated, and more the larger the prior's variances are, so the ELBO alone prefers variances that are too small. R is the
        fixed point's linear response, diag(1 / v_j - omega_j) + Xp'Xp / sigma^2, scaled here to a diagonal of ones. An effect between two modes can
        have a variance above the 1 / omega_j the data alone leave it: it counts at a_j = 1, since beyond that the matrix can lose its determinant.

        No table of pairs is formed. tr M = 0, so the gain is -1/2 tr f(M) with f(x) = log(1 + x) - x, and each probe z estimates it as -1/2 z'f(M) z,
        by the Gauss rule of its Lanczos steps, one read of the store each for all probes. Every even derivative of f is negative, so a step only
        raises the estimate, and a probe's steps end where one raises its own by less than half of 1 / K nats.

        The probes are ``JOINT_SETS`` sets of the ``JOINT_PROBES`` columns of a Hadamard matrix, repeated along the members, each set with its own
        random sign per member: in a set two members less than ``JOINT_PROBES`` apart add no error, two at a multiple of it do, with mean zero. The
        result is each set's mean, whose spread is the noise. The signs come from the fit's seed alone, so every solution and every model has the
        same ones, and how many probes go at once, which ``working_bytes`` decides, changes nothing."""
        started, xp, group = time.perf_counter(), self.gaussian.array_module, self.ties.group
        squares, count = self.member_squares[:, model], self.prior.variant_count
        determined = np.minimum(self.variance[:, model] * squares / self.noise[model], 1.0)
        scale = np.sqrt(np.divide(determined, squares, out=np.zeros(count), where=squares > 0.0))
        signed, members = self.sign * scale, np.argsort(group, kind="stable")
        firsts = np.searchsorted(group[members], np.arange(self.ties.group_count + 1))
        signs = 2 * np.random.default_rng([self.seed, 0]).integers(0, 2, size=(JOINT_SETS, count), dtype=np.int8) - 1
        table, probes = hadamard(JOINT_PROBES, dtype=np.float64) / np.sqrt(count), JOINT_SETS * JOINT_PROBES
        precise, rows = float(np.finfo(np.float32).eps), np.arange(count) % JOINT_PROBES
        width = max(1, self.working_bytes // (4 * _FLOAT_BYTES * (count + self.sample_count)))

        def read(image: F64Array, vectors: F64Array) -> tuple[F64Array, F64Array]:
            """(M q, its scaled image Xp D M q) for the vectors q and their scaled images Xp D q."""
            moved, columns = np.empty_like(vectors), xp.full(vectors.shape[1], model, dtype=xp.int64)

            def work(start: int, stop: int, tile: Any, shared: dict, _rows: dict, total: Any) -> None:
                if "operand" not in shared:
                    shared["operand"] = tile.sample_operand(shared["samples"], precise)
                mine = members[firsts[start]:firsts[stop]]
                place = group[mine] - start
                moved[mine] = signed[mine, None] * to_host(tile.rmatmat(shared["operand"]))[place] - determined[mine, None] * vectors[mine]
                tile.accumulate_matmat(xp.asarray(row_sums(place, signed[mine], moved[mine], stop - start)), total, precise)

            samples = self.models.sample_to_design(xp.asarray(image), columns)
            image = self.gaussian.source.map_reduce(work, {"samples": samples}, {}, image.shape)
            self.gaussian.count.note(vectors.shape[1], precise, "joint-gain")
            return moved, np.asarray(to_host(self.models.design_to_sample(image, columns)), dtype=np.float64)

        gains, reads = np.full(probes, -np.inf), self.gaussian.count.passes
        for first in range(0, probes, width):
            going = np.arange(first, min(first + width, probes))
            vectors = signs[going // JOINT_PROBES].T * table[np.ix_(rows, going % JOINT_PROBES)]
            image, before, off = self._image(scale[:, None] * vectors, model), (np.zeros((1, going.size)), np.zeros((1, going.size))), np.zeros(going.size)
            self.gaussian.count.note(going.size, 0.0, "joint-gain")
            diagonal, beside = np.zeros((0, going.size)), np.zeros((0, going.size))
            while going.size:
                moved, moved_image = read(image, vectors)
                diagonal = np.vstack([diagonal, np.sum(vectors * moved, axis=0)])
                nodes, axes = np.linalg.eigh(_tridiagonal(diagonal, beside))
                values = -0.5 * count * np.sum(np.square(axes[:, 0]) * (np.log(np.maximum(1.0 + nodes, _EPSILON)) - nodes), axis=1)
                # The steps of a probe have seen all of M once there are as many as members.
                more = (values - gains[going] > 0.5 / self.draw_count) & (len(diagonal) < count)
                gains[going] = np.fmax(values, gains[going])
                moved -= diagonal[-1] * vectors + off * before[0]
                moved_image -= diagonal[-1] * image + off * before[1]
                off = np.sqrt(np.sum(np.square(moved), axis=0))
                inverse = np.divide(1.0, off, out=np.zeros_like(off), where=off > 0.0)
                before, vectors, image = (vectors, image), moved * inverse, moved_image * inverse
                if not more.all():
                    going, off, before = going[more], off[more], (before[0][:, more], before[1][:, more])
                    vectors, image = np.ascontiguousarray(vectors[:, more]), np.ascontiguousarray(image[:, more])
                    diagonal, beside = diagonal[:, more], beside[:, more]
                beside = np.vstack([beside, off])
        gains = gains.reshape(JOINT_SETS, JOINT_PROBES).mean(axis=1)
        timing(
            "joint_gain", time.perf_counter() - started, reads=self.gaussian.count.passes - reads, probes=probes, gain=float(gains.mean()), error=_error(gains),
        )
        return gains

    def _check_residuals(self, models: Sequence[int], returned: bool = False) -> None:
        """After a device route's solves of ``models``, solved or refused, and on any route at the state a fit returns (``returned``):
        each residual the sweeps carried is y_P - Xp m at
        the means they left, by one pass of products no sweep kernel has a part in. Sweeps after an error in the carried
        residual solve for targets off by it, and their ELBO still rises, so no later sweep would tell. Rounding is far
        below half the digits of y_P, the bound here; a residual off by more, or not finite where the means are, is a
        kernel's or the card's fault, which no smaller step mends, so it ends the fit instead of refusing the trial.
        Means that are not finite are the sweeps' own refusal. A round whose every cold solve is skipped has no models."""
        if not models or not (returned or self._layout is not None and self._kernels.checking):
            return
        started = time.perf_counter()
        residuals = self._sample_residuals(models)
        seconds = time.perf_counter() - started
        off = [float(np.linalg.norm(self.residual[model] - residual) / np.linalg.norm(self.projected_targets[model])) for model, residual in zip(models, residuals, strict=True)]
        timing("residual_check", seconds, models=len(models), per_model=seconds / len(models), off=max(off))
        for model, residual, apart in zip(models, residuals, off):
            if np.all(np.isfinite(residual)) and not apart <= np.sqrt(_EPSILON):
                raise RuntimeError(f"model {model}: the sweeps' residual is not that of their means (off by {apart:.3g} of the targets)")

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
                    swept = self._sweeps({model: hyperparameters[model] for model in solves})
        finally:
            self._fetch_moments()
        self._check_residuals(models)
        return [outcomes[model] for model in models]

    def _solve_steps(
        self, model: int, hyperparameters: MixtureHyperparameters, pass_budget: int | None,
    ) -> Generator[None, tuple[float, float, float, float], None]:
        """One model's solve: sweeps at the current noise, the noise moving to its stationary value between them, until the
        sweeps' measured remainder (the geometric extrapolation of the last two gains) plus the noise's pending gain is
        within the tolerance. A sweep after which the solve goes on gained more than its rounding or leaves a noise step worth
        more than the tolerance, and the ELBO is bounded (a binary model's where the covariates do not separate its labels:
        ``assert_no_separation``), so the sweeps end. That says nothing about when: a solve is refused at its call's
        last sweep (``_solved``).
        ``pass_budget`` caps the model's own passes (``model_passes``): ``_PassBudget`` where they are spent.

        A generator: it yields where it needs its model's next sweep and is sent the sweep's (divergence, weighted
        variance, residual square, sizes), so that one round's sweeps of several models can run as one."""
        lowest = float(np.max(log_scale(self.prior, hyperparameters.coefficients)) + self.log_shift[model] + self.prior.log_variance_grid[0])
        if not lowest <= np.log(np.finfo(np.float64).max):
            # Every node of some variant's prior overflows: the sweeps would go on for hours toward no fixed point.
            raise FloatingPointError(f"model {model}: no prior in double precision: a variant's smallest variance is exp({lowest:.4g})")
        tolerance = 0.5 / self.draw_count
        elbo: float | None = None
        gain: float | None = None
        previous_gain: float | None = None
        pending_noise: float | None = None
        passes_at_entry = int(self.model_passes[model])
        started = time.perf_counter()
        sweeps = 0
        ascent = SiteAscent(tolerance)
        # Where a binary model's solve began, until its first step has ended.
        entry = None if self.sites[model] is None else self._state(model)

        def done(outcome: str) -> None:
            seconds = time.perf_counter() - started
            passes = int(self.model_passes[model]) - passes_at_entry
            log(f"mean-field solve: model {model} {outcome} after {sweeps} sweeps in {seconds:.1f} s, {passes} passes")
            timing("mean_field_solve", seconds, model=model, outcome=outcome, sweeps=sweeps, **({"per_sweep": seconds / sweeps} if sweeps else {}))

        def back(state: _ModelState) -> None:
            # What a device's sweeps hold belongs to the state that is given up.
            self._fetch_moments()
            self._rewind(state, model)

        while True:
            if pass_budget is not None and int(self.model_passes[model]) - passes_at_entry >= pass_budget:
                raise _PassBudget()
            if int(self.model_passes[model]) >= int(self._last_pass[model]):
                raise FloatingPointError(f"model {model}: no fixed point in {int(self.model_passes[model]) - passes_at_entry} sweeps, all that this solve had")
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
            if self.sites[model] is not None:
                ceiling = float(self._bernoulli_ceiling[model])
                if entry is not None and value - rounding > ceiling:
                    # The sites of another prior's solution bound nothing under this one, and no earlier step tells how far to go. The start's do.
                    back(entry)
                    entry, held = None, self.sites[model]
                    log(f"mean-field solve: model {model} begins again from its start's sites: its first objective {value:.6g} is above any likelihood's {ceiling:.6g}")
                    self._reweight(model, BernoulliSites.start(held.labels, held.training))
                    elbo, gain, previous_gain = None, None, None
                    continue
                shorter = ascent.overshot(value, ceiling, back)
                if shorter is not None:
                    self._reweight(model, shorter)
                    elbo, gain, previous_gain = ascent.bound, None, None
                    continue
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
                self._fetch_moments()
                following = ascent.advance(
                    model_sites, value, rounding, self._predictor_moments(model), remaining,
                    lambda: self._state(model), back,
                )
                entry = None
                if following is None:
                    self.noise_gain[model] = ascent.pending
                    self.elbo[model] = ascent.bound
                    done("solved")
                    return
                self._reweight(model, following)
                elbo = ascent.bound
                gain = previous_gain = None

    def _iterate(self, site_precision: F64Array, noise: F64Array, only: int | None = None) -> None:
        """The dual solver at q's precision: sites tau = 1/v - omega per member (identity ties), whose Gaussian has precision
        diag(tau) + Xp'Xp / sigma^2 = R. It reads nothing here: a model's first response solves its factor
        (``DualGaussian.posterior_solve``). ``only`` gives one model
        its sites: the others' columns then have no variance."""
        columns = np.arange(self.model_count) if only is None else np.array([only])
        group_precision = np.full((self.ties.group_count, self.model_count), np.inf)
        sites = site_precision[:, columns]
        group_precision[:, columns] = group_sites(self.ties, sites, np.zeros_like(sites))[0]
        self._sync()
        self.gaussian.set_sites(site_precision=group_precision, noise_variance=noise)

    def _sites(self, model: int) -> tuple[F64Array, F64Array, np.ndarray]:
        omega = self.member_squares[:, model] / float(self.noise[model])
        variance = self.variance[:, model]
        live = variance > 0.0
        with np.errstate(divide="ignore"):
            tau = np.where(live, 1.0 / np.where(live, variance, 1.0), np.inf) - omega
        return omega, tau, live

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
        first = self.refreshes == 0
        solved = self._solved(hyperparameters, solving) if solving else []
        self.refreshes += bool(solved)
        for model in solved:
            self._fixed_point(model, hyperparameters[model])
            state, best = self._at[model], self.best[model]
            if first and np.all(hyperparameters[model].log_smoothing == np.inf):
                self.start[model] = state, hyperparameters[model]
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
            left = 0 if first or self.pass_allowance is None else int(self.pass_allowance[model]) - int(self.model_passes[model])
            self._last_pass[model] = int(self.model_passes[model]) + (left if left > 0 else SOLVE_PASSES)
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
            omega = self._sites(model)[0]
            self.effective[model] = max(float(np.sum(omega * self.variance[:, model])), _EPSILON * self.prior.variant_count)
        return solved

    def _less_penalty(self, elbo: float, weights: F64Array, coefficients: F64Array) -> float:
        # Where a weight is infinite its penalized directions are zero, and so is its part of the penalty.
        return elbo - _penalty_value(self.prior, np.where(weights == np.inf, -np.inf, weights), coefficients)[0]

    def ended_at(self, model: int, fit: OuterFit, tolerance: float) -> float:
        """The most the model's evidence can be where its search ended: its ELBO less the penalty, which a V over an almost flat direction can
        exceed, and its V where the loop certified it: short of its weights' maximum V can be far below what the prior reaches."""
        ended = self._less_penalty(float(self.elbo[model]), fit.hyperparameters.log_smoothing, fit.hyperparameters.coefficients)
        return min(ended, fit.evidence + fit.evidence_error) if fit.certified and fit.evidence_error <= tolerance else ended

    def take_better(self, other: "_FullDataMeanField", fits: Sequence[OuterFit], others: Sequence[OuterFit], tolerance: float) -> tuple[list[OuterFit], BoolArray]:
        """Each model whose own search missed its criterion with sweeps left where ``other``'s ended, if that met the criterion and has as much evidence
        (``ended_at``), or missed it too and has a nat more: less is "not worth more than a bare mention" (Kass and Raftery 1995). Returns the fits and which models
        came from ``other``."""
        kept, taken = list(fits), np.zeros(self.model_count, dtype=bool)

        def own(state: _ModelState) -> _ModelState:
            # Under a number of this oracle's: the other's say what its own dual solver is factored at.
            self.version += 1
            return self._charged(replace(state, version=self.version))

        for model, (fit, another) in enumerate(zip(fits, others)):
            if fit.certified or self.allowance_spent[model]:
                continue
            there, here = other.ended_at(model, another, tolerance), self.ended_at(model, fit, tolerance)
            taken[model] = there - here > (-tolerance if another.certified else 1.0)
            log(
                f"eb starts: model {model}: evidence {there:.6f} from the densities' own start, {here:.6f} from one variance ({there - here:+.4g} nats), certified "
                f"{another.certified} against False: {'taken' if taken[model] else 'left'}"
            )
            if not taken[model]:
                continue
            self._restore_state(own(other._state(model)), model)
            best = other.best[model]
            self.best[model] = None if best is None else (own(best[0]), best[1])
            self.start[model], self.kept_start[model] = None, other.kept_start[model]
            self.refusals.extend(refusal for refusal in other.refusals if refusal.startswith(f"model {model}:"))
            kept[model] = another
        return kept, taken

    def keep_start(self, fits: Sequence[OuterFit], tolerance: float) -> list[OuterFit]:
        """``fits`` with each model that ended with less evidence than it started put back at its start, uncertified.

        With every penalty weight at infinity nothing is penalized, and V is the ELBO: such a start needs no certificate to be
        compared with ``ended_at``. The start is then the model's best state (``restore_best``): a richer prior's higher ELBO alone doesn't take it from there."""
        kept = list(fits)
        for model, (fit, start) in enumerate(zip(fits, self.start)):
            if start is None:
                continue
            lost = start[0].elbo - self.ended_at(model, fit, tolerance)
            if lost > tolerance:
                self._restore_state(start[0], model)
                self.best[model], self.kept_start[model] = start, True
                kept[model] = replace(
                    fit, hyperparameters=start[1], certified=False, fell=0.0,
                    refusal=f"model {model}: its empirical Bayes ended {lost:.4g} nats below its start, and it is back there",
                )
                log(f"mean-field oracle: {kept[model].refusal}")
        return kept

    def restore_best(self, hyperparameters: Sequence[MixtureHyperparameters], tolerance: float) -> tuple[tuple[MixtureHyperparameters, ...], BoolArray]:
        """Each model back at its highest-ELBO refreshed state where that is above where the outer loop ended by more than
        ``tolerance``, both less the penalty at the weights it ended at: a freer prior always reaches a higher ELBO, and the loop
        may have refused it for that. Returns each model's hyperparameters and which models are not where the loop ended, those back at their start
        (``keep_start``) among them (their outer-loop diagnostics describe another state: ``fit_empirical_bayes``)."""
        chosen, restored = list(hyperparameters), self.kept_start.copy()
        for model, best in enumerate(self.best):
            if best is None:
                continue
            ended, (state, visited) = hyperparameters[model], best
            weights = ended.log_smoothing
            if np.any((weights == np.inf) & (visited.log_smoothing < np.inf)):
                continue
            if self._less_penalty(state.elbo, weights, visited.coefficients) > self._less_penalty(float(self.elbo[model]), weights, ended.coefficients) + tolerance:
                self._restore_state(state, model)
                chosen[model], restored[model] = visited, True
        # The outer loop is over: nothing goes back to a trial's state, and the mode search runs beside what is held.
        nothing: list = [None] * self.model_count
        self.best, self._best_factored, self.start = list(nothing), list(nothing), list(nothing)
        self._held, self._at = list(nothing), list(nothing)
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
        # R^-1 right: the dual solver's A = Xp'Xp / sigma^2 + diag(tau) at these sites is R itself. The solves are
        # warm-started across fixed points and hold the oracle and this host snapshot only: ``_ensure`` refactors the
        # shared solver when they are asked, so no old device factor belongs to a point an outer state keeps.
        reached: list[tuple[float, float]] = []
        solve = _member_solve(
            self._answered(state, model, _relative_solve(self.gaussian, model, group_variance, self._solve_starts, reached)), self.ties, tau,
        )
        # (dh_1, the noise equation's coefficient, the relative tolerance both were solved to).
        noise_solve: tuple[F64Array, float, float] | None = None

        def cavity_response(mean_by_z: F64Array, variance_by_z: F64Array, relative_tolerance: float) -> tuple[F64Array, F64Array]:
            # The docstring's formulas, R^-1 by the dual solver to the relative tolerance asked and Xp'Xp by tile passes.
            nonlocal noise_solve
            scaled = np.where(live[:, None], mean_by_z / np.where(live, variance, 1.0)[:, None], 0.0)
            if binary or (noise_solve is not None and noise_solve[2] <= relative_tolerance):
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
                noise_solve = shift_one, scalar, relative_tolerance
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
            shift_one, scalar, _asked = noise_solve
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

        posterior = GaussianPosterior(cavity_response=cavity_response, reached=partial(_largest_error, reached))
        if self.solver_band is not None:
            split = MemberSplit(self.ties, tau)

            def curvature(mean_by_x: F64Array, variance_by_x: F64Array, relative_tolerance: float) -> F64Array:
                try:
                    part = mean_field_curvature(
                        mean_by_x, variance_by_x, omega, (mean, variance, shift, third, fourth), None if binary else residual_dimension,
                        lambda right: self._inverse_form(right, split, omega, noise, model, metric, relative_tolerance),
                    )
                except (np.linalg.LinAlgError, MemoryError) as error:
                    # As in ``_answered``: what has no room is a trial refused, but for the first points, which have nothing to fall back to.
                    if isinstance(error, MemoryError) and self.refreshes == 1:
                        raise
                    raise self._unanswered(state, model, f"the curvature has no {'room' if isinstance(error, MemoryError) else 'solution'} at q's sites: {error}") from error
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
        covariates = np.asarray(to_host(self.gaussian.covariates), dtype=np.float64)
        cross = _transposed_times(self.gaussian.source, self.weights[:, model:model + 1] * covariates)
        factor = np.asarray(to_host(self.models.covariate_factor[model]), dtype=np.float64)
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
        covariates = self.weights[:, model:model + 1] * np.asarray(to_host(self.gaussian.covariates), dtype=np.float64)
        grouped = self._group_values(self.mean[:, model] if mean is None else np.asarray(mean, dtype=np.float64))
        right = covariates.T @ self.targets[:, model]
        if self.sites[model] is None:
            for index in range(self._ld.block_count):
                block = self._ld.block(index)
                right -= block.covariate_cross.T @ grouped[block.reduced_columns]
        else:
            right -= covariates.T @ np.asarray(to_host(_times(self.gaussian.source, grouped[:, None])), dtype=np.float64)[:, 0]
        return np.asarray(to_host(self.models.covariate_solve(xp.asarray(right[:, None]), xp.asarray([model]))), dtype=np.float64)[:, 0]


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
        image = np.asarray(to_host(self.band.product(values[:, None] if column else values, self.gaussian.array_module)), dtype=np.float64)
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
            log_density=np.ascontiguousarray(class_log_density(prior, hyperparameters.coefficients)),
            scales=log_scale(prior, hyperparameters.coefficients) + self.log_shift[model],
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

    def _sweeps(self, requests: dict[int, MixtureHyperparameters]) -> dict[int, tuple[float, float, float, float]]:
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
    orders of the mode search.

    - ``sites``: each binary model's starting sites (``binary_likelihood``), None for a quantitative model. The dual solver is
      already in their metric, and ``statistics`` are those of the start's equal-weight problem (``BernoulliSites.start``).
    - ``starts``, ``start_noise``, ``start_mean``: continue an earlier fit (``EmpiricalBayesFit.continuation``) from its
      hyperparameters carried to this prior, in place of the nested search.
    - ``band``: sweep on the banded Gram (``_GramMeanField``).
    - ``mixture_start``, ``mode_orders``: where the mode search starts and how many orders it tries (``_mode_mixture``).

    The certificate describes the returned state. A model returned at its best-ELBO state, not where the outer loop ended
    (``restore_best``), has that loop's terms withheld (NaN) and its outer criterion unmet. A fit from the prior whose outer
    loop makes no certified progress returns its best states too, uncertified (``_ended_fits``); a continuation raises, for
    its caller to decide (``stage2_wiring``)."""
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
    moments = [moment if entry is None else moments_on_log_odds(moment, entry) for moment, entry in zip(moments, model_sites)]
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

    def oracle_on(model_prior: ScaleMixturePrior, noise: F64Array, start_mean: F64Array | None, start_sites: Sequence[BernoulliSites | None]):
        extra = {} if start_mean is None else {"start_mean": start_mean}
        extra["sites"] = list(start_sites)
        oracle = oracle_class(gaussian, statistics, model_prior, draw_count, working_bytes, seed, noise, **extra, **extra_oracle)
        oracle.pass_allowance = allowance.copy()
        return oracle

    def charge(oracle: Any) -> None:
        allowance[:] = np.maximum(allowance - np.asarray(getattr(oracle, "model_passes", 0), dtype=np.int64), 0)
        allowance_spent[:] |= np.asarray(getattr(oracle, "allowance_spent", False), dtype=bool)

    def one_variance(model_prior: ScaleMixturePrior) -> tuple[Any, list[MixtureHyperparameters]]:
        """The first stage: the oracle at each model's one log-normal, and that (``fit_place``). It asks for no response, so nothing is factored."""
        oracle = oracle_on(model_prior, noise, None, model_sites)
        timed = TimedOracle(oracle)
        try:
            with device_scope(device):
                return oracle, fit_place(model_prior, [moment.mean_variance for moment in moments], timed, working_bytes, 0.5 / draw_count)
        finally:
            timed.close()
            charge(oracle)
            # The next stage's oracle forms its own.
            oracle._panel_grams.clear()

    def solve(
        model_prior: ScaleMixturePrior, starts: list[MixtureHyperparameters], noise: F64Array, start_mean: F64Array | None,
        start_sites: Sequence[BernoulliSites | None],
    ):
        oracle = oracle_on(model_prior, noise, start_mean, start_sites)
        factor = None if solver_band is None else oracle.factor_band(solver_band)
        try:
            with device_scope(device):
                fits = _timed_hyperparameters(model_prior, starts, oracle, working_bytes, 0.5 / draw_count, courses)
                return oracle, ended(model_prior, oracle.keep_start(fits, 0.5 / draw_count))
        except (FloatingPointError, np.linalg.LinAlgError) as error:
            spent = bool(oracle.allowance_spent.any())
            stuck = isinstance(error, (NoCertifiedProgress, np.linalg.LinAlgError)) and not continued
            if (spent or stuck) and all(best is not None for best in oracle.best):
                # Ended by its allowance where the loop then had no certified step, or a fit from the prior with no
                # certified progress or a failed quadratic (a continuation's caller has the fit it
                # continued): the best-ELBO states, uncertified.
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
                return oracle, ended(model_prior, oracle.keep_start(_ended_fits(oracle, 0.5 / draw_count, reason), 0.5 / draw_count))
            # The oracle's refusals say why it had no fixed point; they belong with the failure.
            raise FloatingPointError(f"{error}; mean_field refusals: {oracle.refusals}") from error
        finally:
            if factor is not None:
                factor.release()
            charge(oracle)

    # A binary model's noise is known: 1 in its whitened coordinates.
    noise = np.where(binary, 1.0, [moment.noise for moment in moments])
    if starts is not None:
        continued_noise = noise if start_noise is None else np.where(binary, 1.0, np.asarray(start_noise, dtype=np.float64))
        fixed_points, fits = solve(prior, list(starts), continued_noise, None if start_mean is None else np.asarray(start_mean, dtype=np.float64).copy(),
                                   model_sites)
    else:
        # Nested empirical Bayes: one variance first, then the class densities from there. The solves from the start stay from
        # zero: one variance has a dense posterior mean, and a sparser prior can have a better fixed point elsewhere.
        base = without_annotations(prior) if prior.annotation_groups else prior
        own = [initial_hyperparameters(base, moment.mean_variance) for moment in moments]
        if binary.any():
            # From one variance a yes/no trait's fit can take many times as long and end uncertified: it starts at the densities.
            fixed_points, fits = solve(base, own, noise, None, model_sites)
        else:
            fixed_points, starts = one_variance(base)
            before = deepcopy(courses), allowance.copy(), allowance_spent.copy()
            fixed_points, fits = solve(base, starts, np.asarray(fixed_points.noise, dtype=np.float64).copy(), None, fixed_points.sites)
            if any(not fit.certified and not spent for fit, spent in zip(fits, allowance_spent)):
                # One variance is an edge of the densities, and their search can be refused its first step there. They are then learned from a start of
                # their own as well, and a model whose first search missed its criterion keeps the end with more evidence.
                fixed_points._panel_grams.clear()
                from_edge = list(courses), allowance.copy(), allowance_spent.copy()
                # Each search has the sweeps and the notes of its own.
                courses[:], allowance[:], allowance_spent[:] = before
                failed = ""
                try:
                    others, other_fits = solve(base, own, noise, None, model_sites)
                except (FloatingPointError, np.linalg.LinAlgError, MemoryError) as error:
                    taken, failed = np.zeros(gaussian.model_count, dtype=bool), f"; the densities' search from a start of their own failed: {error}"
                    log(f"eb starts: the one from one variance stands alone{failed}")
                    # What it held can be in cycles, and the annotated stage needs the room.
                    gc.collect()
                else:
                    fits, taken = fixed_points.take_better(others, fits, other_fits, 0.5 / draw_count)
                    others._panel_grams.clear()
                courses[:] = [second if one else edge for second, edge, one in zip(courses, from_edge[0], taken)]
                allowance[:], allowance_spent[:] = np.where(taken, allowance, from_edge[1]), np.where(taken, allowance_spent, from_edge[2])
                for course, fit in zip(courses, fits):
                    if failed and not fit.certified:
                        course.open[-1] += failed
        if prior.annotation_groups:
            # Then the annotated prior continued from that fit, every annotation effect zero at its lambda = infinity edge
            # (``embed_hyperparameters``), so an annotation group enters only where the evidence rises.
            for course, fit in zip(courses, fits):
                course.fell = max(course.fell, fit.fell)
            starts = [embed_hyperparameters(base, prior, fit.hyperparameters) for fit in fits]
            fixed_points, fits = solve(
                prior, starts, np.asarray(fixed_points.noise, dtype=np.float64).copy(), fixed_points.mean.copy(), fixed_points.sites,
            )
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
            f"model {int(model)}: the fit returns its {'start' if fixed_points.kept_start[model] else 'best-ELBO state'}, not the one the outer loop ended at; the outer loop's "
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

    if not gram_route:
        fixed_points._check_residuals(range(gaussian.model_count), returned=True)

    def search(models: Sequence[int]) -> FullDataFit:
        started, read = time.perf_counter(), gaussian.count.passes
        mixture = _mode_mixture(
            fixed_points, gaussian, statistics, prior, draw_count, working_bytes, seed, hyperparameters, moments, None if binary.any() else mixture_start,
            orders=mode_orders, models=models,
        )
        searched, before, read = time.perf_counter(), read, gaussian.count.passes
        timing("mode_search", searched - started, models=len(models), reads=read - before, reads_before=before)
        averaged = [model for model in models if binary[model]]
        if averaged:
            # The place of one variance has the sweeps of a fit of its own.
            allowance[:], allowance_spent[:] = EB_PASSES, False
            peaks = [_Peak("fitted", hyperparameters, mixture.points, fixed_points.sites)]
            try:
                place, places = one_variance(prior)
            except FloatingPointError as error:
                for model in averaged:
                    refusals.append(f"model {model}: the average over its priors is without one variance for every effect: {error}")
            else:
                peaks.append(_Peak("one variance", places, [[_component(place, model)] for model in range(gaussian.model_count)], place.sites))
            mixture = _average_priors(fixed_points, statistics, seed, mixture, averaged, peaks)
            timing("prior_average", time.perf_counter() - searched, models=len(averaged), reads=gaussian.count.passes - read)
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
            + [np.append(given[model][0], given[model][1]) for given in mixture.priors if given[model] is not None]
        )
        for model in range(model_count)
    ])
    return FullDataFit(
        gaussian=gaussian,
        member_mean=mixture.mean,
        member_components=mixture.components,
        binary_components=mixture.binaries,
        component_weights=mixture.weights,
        component_noises=mixture.component_noises,
        component_priors=mixture.priors,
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
            effective_effects=mixture.effective,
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
    right = mean_right_hand_side(models, gaussian.targets, 0.0)
    dual = certified_block_cg(
        gaussian.source, models, right, xp.zeros_like(right), xp.arange(columns), xp.full(columns, np.sqrt(1.0 / draw_count)), gaussian.count, label="ridge",
    ).solution
    left = models.sample_to_design(dual, xp.arange(columns))
    group_mean = np.zeros((ties.group_count, columns))
    for start, stop, tile in gaussian.source.blocks():
        group_mean[start:stop] = to_host(group_variance[start:stop] * tile.rmatmat(left))
    gaussian.count.note(columns, 0.0, "ridge-mean")
    mean, _variance = member_moments(ties, precision, shift, group_mean, np.zeros_like(group_mean))
    return mean


@dataclass(frozen=True)
class _Mixture:
    """``_mode_mixture``'s result: the weighted mean (members x models), each component's (shift h, omega), members x
    models, the weights (components x models; a model with fewer components than the most has the rest at weight zero),
    each component's ``BinaryComponent`` per binary model (None per quantitative one), each model's count of components,
    the largest mean move and noise gain over its components (each at its own fixed point), per model, and whether its
    search ended at its budget unsettled (1) with why; each component's noise variances (per model), and whether each model's
    search settled with nothing ended at its budget; ``points``, each model's components as they were solved, the padding left out;
    ``FullDataFit.component_priors``; and each model's number of effects its data determine."""

    mean: F64Array
    components: tuple[tuple[F64Array, F64Array], ...]
    weights: F64Array
    binaries: tuple
    counts: I64Array
    mean_move: F64Array
    noise_gain: F64Array
    unresolved: I64Array
    refusals: tuple[str, ...]
    component_noises: tuple[F64Array, ...]
    settled: BoolArray
    points: tuple[list["_Component"], ...]
    priors: tuple[tuple[tuple[F64Array, float] | None, ...], ...]
    effective: F64Array


class _Component(NamedTuple):
    """One model's fixed point as a mixture's component: its means and residual, (shift h, omega), its ELBO as an array of one, its ``BinaryComponent``
    (None for a quantitative model), its mean move, noise gain and noise variance, the number of effects its data determine there, and its
    ``_FullDataMeanField.joint_gain`` by each set of probes. Components are weighed by their ``evidence``, the ELBO with those gains' mean."""

    mean: F64Array
    residual: F64Array
    parts: tuple[F64Array, F64Array]
    elbo: F64Array
    binary: BinaryComponent | None
    mean_move: float
    noise_gain: float
    noise: float
    effective: float
    gains: F64Array

    @property
    def evidence(self) -> float:
        return float(self.elbo[0]) + float(np.mean(self.gains))


def _component(oracle: "_FullDataMeanField", model: int) -> _Component:
    """The model's fixed point where the oracle stands."""
    return _Component(
        oracle.mean[:, model].copy(), oracle.residual[model].copy(), (oracle.shift[:, model].copy(), oracle.member_squares[:, model] / oracle.noise[model]),
        np.array(oracle.elbo[model:model + 1], dtype=np.float64), None if oracle.sites[model] is None else oracle.binary_component(model),
        float(oracle.mean_move[model]), float(oracle.noise_gain[model]), float(oracle.noise[model]), float(oracle.effective[model]), oracle.joint_gain(model),
    )


def _mixed(
    points: Sequence[list[_Component]], shares: Sequence[F64Array], priors: Sequence[Sequence[tuple[F64Array, float] | None]], effective: F64Array,
    unresolved: I64Array, refusals: Sequence[str], settled: BoolArray,
) -> _Mixture:
    """The mixture of each model's components at their ``shares``; a model with fewer than the most has its first again, at weight zero."""
    count, counts = len(points), np.array([len(held) for held in points], dtype=np.int64)
    deepest = int(counts.max())
    weights = np.zeros((deepest, count))
    for model, share in enumerate(shares):
        weights[: counts[model], model] = share
    table = [[points[model][index if index < counts[model] else 0] for model in range(count)] for index in range(deepest)]
    return _Mixture(
        mean=np.column_stack([share @ np.array([point.mean for point in held]) for share, held in zip(shares, points)]),
        components=tuple(tuple(np.column_stack([point.parts[part] for point in row]) for part in range(2)) for row in table),
        weights=weights,
        binaries=tuple(tuple(point.binary for point in row) for row in table),
        counts=counts,
        mean_move=np.array([np.max([point.mean_move for point in held]) for held in points]),
        noise_gain=np.array([np.max([point.noise_gain for point in held]) for held in points]),
        unresolved=unresolved,
        refusals=tuple(refusals),
        component_noises=tuple(np.array([point.noise for point in row]) for row in table),
        settled=settled,
        points=tuple(points),
        priors=tuple(tuple(priors[model][index if index < counts[model] else 0] for model in range(count)) for index in range(deepest)),
        effective=effective,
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
    member orders. Each is weighted by its evidence (``_Component``), and a repeat of a held mode, one with
    ||Xp d||^2 / sigma^2 <= 4/K to it, is merged into it: the one that stays has at least half their weight, so their average
    moves by at most the draws' resolution, 1/K, and two solves that each stop 1/(2K) nats short of one mode can be that far
    apart. No more than K orders are tried, since the scorer's K draws (``draw_laws.ProductMixtureDraws``) represent no more components, and no fewer: a search that ended at the first
    order that moved nothing left which mode a fit scores to the chance of its first orders. After them the search is
    settled where its last admitted order moved the model's weighted fitted values within the resolution, and else ends
    unresolved, as it does with no admitted order. A refused order spends its attempt.

    A binary model's components each start from the main fixed point's sites and move their own; a move of the fitted
    values is measured in the main fixed point's metric at its known unit noise.

    A seeded search (``orders``: ``WorkspaceConfig.mode_orders``) is the comparison's short one: every component of ``start`` (saved
    modes, the same for both arms, mapped onto the members: ``stage2_wiring``), whichever solve is refused, the ridge start, then
    ``orders`` orders. Two arms given the same starts and orders search alike. It is never settled, and a note among the refusals
    says so; nothing is counted unresolved for its shorter budget.

    The ridge start and the orders are solved and never factored by the dual solver (``_FullDataMeanField._solved``):
    nothing here or after it reads a factor. The repeat and settling tests of a quantitative model read no store either:
    each component carries its residual, and a move's fitted values are the residuals' difference (``_move_square``)."""
    count = main.model_count
    chosen = np.ones(count, dtype=bool)
    if models is not None:
        chosen[:] = False
        chosen[list(models)] = True
    points = [[_component(main, model)] for model in range(count)]

    def weighted(model: int) -> tuple[F64Array, F64Array, F64Array]:
        """The model's average over its components: the mean, its residual (affine in the mean), and the weights."""
        values = np.array([point.evidence for point in points[model]])
        weights = np.exp(values - values.max())
        weights /= weights.sum()
        return weights @ np.array([point.mean for point in points[model]]), weights @ np.array([point.residual for point in points[model]]), weights

    def moved(oracle: "_FullDataMeanField", model: int, mean: F64Array, residual: F64Array) -> float:
        """How far the oracle's fixed point is from a state, ||Xp d||^2 / sigma^2 at the main fixed point's noise."""
        return main._move_square(oracle.mean[:, model] - mean, oracle.residual[model] - residual, model) / float(main.noise[model])

    def admit(oracle: "_FullDataMeanField", models: Sequence[int]) -> None:
        """For each of ``models``, a new mode, or a repeat of a held one merged into it (the mixture is over distinct modes, each weighted by its own mass once); the repeat of the higher evidence is kept. The
        component's panel Grams are released: its order's panels are no other component's."""
        oracle._panel_grams.clear()
        for model in models:
            for index, kept in enumerate(points[model]):
                if moved(oracle, model, kept.mean, kept.residual) <= 4.0 / draw_count:
                    if float(oracle.elbo[model]) > float(kept.elbo[0]):
                        points[model][index] = _component(oracle, model)
                    break
            else:
                points[model].append(_component(oracle, model))

    settled = np.zeros(count, dtype=bool)
    unresolved = np.zeros(count, dtype=np.int64)
    refusals: list[str] = []
    seeded = orders is not None
    last_move = np.full(count, np.inf)

    if start is not None:
        if np.asarray(start.means[0]).shape != main.mean.shape:
            raise ValueError("a mixture start's components must be this fit's members x models")
        for index, (start_means, start_noises) in enumerate(zip(start.means, start.noises)):
            solving = [model for model in range(count) if chosen[model] and index < int(start.counts[model])]
            if not solving:
                continue
            # Each component from its own means and noise, the pair at which it was a fixed point.
            oracle = type(main)(
                gaussian, statistics, prior, draw_count, working_bytes, seed,
                np.where(index < np.asarray(start.counts), np.asarray(start_noises, dtype=np.float64), main.noise), **main._siblings,
                start_mean=np.asarray(start_means, dtype=np.float64).copy(), sites=list(main.sites),
            )
            solved = oracle._solved(list(hyperparameters), solving)
            unresolved += oracle.unresolved
            for model in solved:
                log(
                    f"mode mixture: model {model}: start component {index}: ELBO {float(oracle.elbo[model]):.6f}, "
                    f"{float(oracle.elbo[model]) - float(points[model][0].elbo[0]):+.4f} nats from the main fixed point; it moved "
                    f"{moved(oracle, model, start_means[:, model], oracle._cold_residual[model]) * draw_count:.3g} resolutions from its start"
                )
            admit(oracle, solved)
            del oracle, solved
    average = [weighted(model) for model in range(count)]
    searching = np.flatnonzero(chosen).tolist()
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
        admit(ridge, ridge._solved(list(hyperparameters), searching))
        average = [weighted(model) for model in range(count)]
        del ridge
    for component in range(1, (draw_count if orders is None else orders) + 1):
        if not searching:
            break
        oracle = type(main)(
            gaussian, statistics, prior, draw_count, working_bytes, seed, main.noise.copy(), order_seed=component, **main._siblings,
            sites=list(main.sites),
        )
        solved = oracle._solved(list(hyperparameters), searching)
        unresolved += oracle.unresolved
        admit(oracle, solved)
        for model in solved:
            updated = weighted(model)
            last_move[model] = main._move_square(updated[0] - average[model][0], updated[1] - average[model][1], model) / float(main.noise[model])
            average[model] = updated
        del oracle, solved
    if seeded:
        for model in np.flatnonzero(chosen):
            note = (
                f"model {model}: the mode mixture's search was seeded: {0 if start is None else int(start.counts[model])} start components, "
                f"the ridge start and {orders} orders in place of the whole-budget search of {draw_count}: {len(points[model])} modes, not settled"
            )
            log(f"mode mixture: {note}")
            refusals.append(note)
    else:
        settled[searching] = last_move[searching] <= 1.0 / draw_count
        for model in np.flatnonzero(chosen & ~settled):
            unresolved[model] += 1
            refusals.append(
                f"model {int(model)}: the mode mixture tried its budget of {draw_count} orders (one per draw that can represent a component) "
                f"without settling: {len(points[model])} components, unresolved"
            )
    return _mixed(
        points, [weighted(model)[2] for model in range(count)], [[None] * len(held) for held in points], main.effective.copy(), unresolved, refusals,
        settled & (unresolved == 0),
    )


def _over_variances(
    main: "_FullDataMeanField", statistics: GenotypeSufficientStatistics, seed: int, model: int, given: MixtureHyperparameters, held: Sequence[_Component],
    sites: Sequence[BernoulliSites | None],
) -> tuple[list[tuple[float, float, _Component]], list[str]]:
    """One prior averaged over a factor on all its variances: its (log mass, log factor, component)s, and what had no fixed point.

    ``held`` are its modes at the fitted variance. ``variance_walk`` chooses the factors and weighs them by the evidence of the highest mode and by
    ``heritability_prior`` at the heritability the prior expects there. At each that holds more than 1 / (2K) of the average every mode is solved
    again from where it stands at the fitted variance, and weighs its own evidence."""
    prior, tolerance = main.prior, 0.5 / main.draw_count
    lattice = np.asarray(prior.log_variance_grid, dtype=np.float64)
    step = VALUE_SPACINGS * float(lattice[1] - lattice[0])
    refused: list[str] = []
    held = sorted(held, key=lambda point: -point.evidence)
    expected = expected_heritability(prior, given.coefficients)

    def odds(at: float) -> float:
        return expected(at - float(np.log(LOGISTIC_VARIANCE)))

    def judged(point: _Component, at: float) -> tuple[float, float]:
        return main._less_penalty(point.evidence, given.log_smoothing, given.coefficients), odds(at)

    def oracle_at(point: _Component) -> "_FullDataMeanField":
        start = np.zeros((prior.variant_count, main.model_count))
        start[:, model] = point.mean
        return type(main)(main.gaussian, statistics, prior, main.draw_count, main.working_bytes, seed, main.noise.copy(), **main._siblings, start_mean=start, sites=list(sites))

    def solved_at(oracle: "_FullDataMeanField", at: float) -> _Component | None:
        # From the last factor's solution where that lies on the way from the fitted one, else from there.
        if not 0.0 < float(oracle.log_shift[model]) / at < 1.0:
            oracle._cold_state(model)
        oracle.log_shift[model] = at
        if oracle._solved([given] * main.model_count, [model]):
            return _component(oracle, model)
        refused.append(f"model {model}: no fixed point with its prior variances times {np.exp(at):.3g}, and the average over them is without it")
        return None

    first = step
    # Above a fit near no effect, the first variance with any of the prior below it.
    while heritability_prior(odds(first)) <= tolerance:
        first += step
    highest = float(np.max(_log_sum_exp(class_log_density(prior, given.coefficients) + lattice, axis=1)))
    walk = variance_walk(judged(held[0], 0.0), min(float(lattice[0]) - highest, -step), first, step, tolerance)
    solved: dict[float, list[_Component]] = {0.0: list(held)}
    oracle, at = oracle_at(held[0]), next(walk)
    while True:
        point = solved_at(oracle, at)
        if point is not None:
            solved[at] = [point]
        try:
            at = walk.send(None if point is None else judged(point, at))
        except StopIteration as ended:
            masses = ended.value
            break
    oracle._panel_grams.clear()
    total = np.logaddexp.reduce(list(masses.values()))
    kept = sorted((at for at in masses if at != 0.0 and masses[at] - total > np.log(tolerance)), key=lambda at: (at > 0.0, abs(at)))
    best = {at: solved[at][0].evidence for at in (0.0, *kept)}
    # The other modes at the same variances: an average with one mode there would lean on it.
    for other in held[1:]:
        if other.evidence - best[0.0] <= np.log(tolerance) or not kept:
            continue
        oracle = oracle_at(other)
        for at in kept:
            point = solved_at(oracle, at)
            if point is not None and all(main._move_square(point.mean - one.mean, point.residual - one.residual, model) > 4.0 / main.draw_count for one in solved[at]):
                solved[at].append(point)
        oracle._panel_grams.clear()
    return [(masses[at] + point.evidence - best[at], at, point) for at in (0.0, *kept) for point in solved[at]], refused


class _Peak(NamedTuple):
    """A place where the evidence for the prior is highest among those near it: per model the hyperparameters, the modes held there, and the sites they start from."""

    name: str
    given: Sequence[MixtureHyperparameters]
    held: Sequence[Sequence[_Component]]
    sites: Sequence[BernoulliSites | None]


def _average_priors(
    main: "_FullDataMeanField", statistics: GenotypeSufficientStatistics, seed: int, mixture: _Mixture, models: Sequence[int], peaks: Sequence[_Peak],
) -> _Mixture:
    """``mixture`` with each of ``models`` averaged over the ``peaks`` of its evidence and, at each, over a factor on all its variances.

    The prior on the class densities can have several such peaks. One is where their search ended, ``peaks[0]``, whose modes ``mixture`` holds. Another
    is its edge with one variance for every effect (``fit_place``: a log-normal one lattice step wide, every penalty weight at infinity). With few cases
    they are often within a nat of each other while their scores differ several times in size or one of them is nothing, and neither is the better one
    in general. Each has the same share beforehand, and its evidence is its components' less its smoothness penalty, averaged over the factor
    (``_over_variances``). A model whose components' scores lie further from their average than that is from nothing says so
    (``model_acceptance.SIZE_OPEN``)."""
    tolerance = 0.5 / main.draw_count
    points, priors = [list(held) for held in mixture.points], [[None] * len(held) for held in mixture.points]
    shares = [mixture.weights[: len(held), model].copy() for model, held in enumerate(points)]
    effective, unresolved, refusals = mixture.effective.copy(), mixture.unresolved.copy(), list(mixture.refusals)
    for model in models:
        parts: list[tuple[float, tuple[F64Array, float] | None, _Component]] = []
        owner: list[int] = []
        for index, peak in enumerate(peaks):
            # A peak's average can't be above its highest value: one far below what is there already isn't asked for.
            best = max(point.evidence for point in peak.held[model])
            if parts and best - np.logaddexp.reduce([mass for mass, _given, _point in parts]) <= np.log(tolerance):
                continue
            averaged, refused = _over_variances(main, statistics, seed, model, peak.given[model], peak.held[model], peak.sites)
            unresolved[model] += len(refused)
            refusals.extend(refused)
            parts += [(mass, None if index == 0 and at == 0.0 else (peak.given[model].coefficients, at), point) for mass, at, point in averaged]
            owner += [index] * len(averaged)
        masses = np.array([mass for mass, _given, _point in parts])
        weights = np.exp(masses - np.logaddexp.reduce(masses))
        # The least components are left out while they hold at most the tolerance together.
        order = np.argsort(weights, kind="stable")
        chosen = np.sort(order[np.cumsum(weights[order]) > tolerance])
        shares[model], points[model] = weights[chosen] / weights[chosen].sum(), [parts[index][2] for index in chosen]
        priors[model] = [parts[index][1] for index in chosen]
        effective[model] = float(shares[model] @ np.array([point.effective for point in points[model]]))
        # The components' scores on the training rows, in the metric of the fit's own sites, by one pass.
        scores = main._image(np.column_stack([point.mean for point in points[model]]), model)
        centre = scores @ shares[model]
        scale = 1.0 / float(np.sum(main.weights[:, model]))
        spreads, whole = np.sqrt(scale * np.sum(np.square(scores), axis=0)), float(np.sqrt(scale * (centre @ centre)))
        apart = float(np.sqrt(scale * (shares[model] @ np.sum(np.square(scores - centre[:, None]), axis=0))))
        # The shares by each set of probes alone: their spread is what the determinants' noise leaves open.
        noise = np.array([point.gains - np.mean(point.gains) for _mass, _given, point in parts])
        drawn = np.exp(masses[:, None] + noise - np.logaddexp.reduce(masses[:, None] + noise, axis=0))
        held = [(weights[np.equal(owner, index)].sum(), _error(drawn[np.equal(owner, index)].sum(axis=0))) for index in range(len(peaks))]
        log(
            f"prior average: model {model}: "
            + " and ".join(f"{share:.3g} (standard error {error:.2g}) of the posterior on {peak.name}" for (share, error), peak in zip(held, peaks))
            + f"; the average score has spread {whole:.3g} and its components lie {apart:.3g} from it; "
            + ", ".join(
                f"{peaks[owner[index]].name} times {np.exp(0.0 if parts[index][1] is None else parts[index][1][1]):.3g}: {share:.3g}, spread {spread:.3g}"
                for index, share, spread in zip(chosen, shares[model], spreads)
            )
        )
        if apart > whole:
            refusals.append(
                f"model {model}: {SIZE_OPEN}the priors its fit averages over give scores of spread {spreads.min():.3g} to {spreads.max():.3g}, which lie "
                f"{apart:.3g} from their average of spread {whole:.3g}"
            )
    return _mixed(points, shares, priors, effective, unresolved, refusals, mixture.settled)


def _law_priors(prior: ScaleMixturePrior, fitted: F64Array, given: Sequence[tuple[F64Array, float] | None]) -> dict[str, Any]:
    """A draw law's ``log_scale``, ``log_density`` and ``prior`` (``draw_laws.ProductMixtureDraws``) for components with the priors ``given``."""
    if all(one is None for one in given):
        return {"log_scale": log_scale(prior, fitted), "log_density": class_log_density(prior, fitted)}
    held: dict[tuple[int, float], int] = {}
    kinds = [(fitted, 0.0) if one is None else one for one in given]
    rows = [held.setdefault((id(coefficients), factor), len(held)) for coefficients, factor in kinds]
    distinct = [kinds[rows.index(row)] for row in range(len(held))]
    return {
        "log_scale": np.stack([log_scale(prior, coefficients) + factor for coefficients, factor in distinct]),
        "log_density": np.stack([class_log_density(prior, coefficients) for coefficients, _factor in distinct]),
        "prior": np.array(rows, dtype=np.int64),
    }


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
        law = ProductMixtureDraws(
            class_index=class_index, **_law_priors(prior, fit.hyperparameters[model].coefficients, [row[model] for row in fit.component_priors] or [None]),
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
