"""Each group of models fitted on the full data, and their scoring models.

A measured trait's law of effects is learned from samples of them (``learned_fit``). What follows is a yes/no trait's fit.

``fit_empirical_bayes`` learns each model's prior (``prior_search.fit_hyperparameters``: its evidence, gradient and
curvature, and the outer steps) from the mean-field fixed points of ``_FullDataMeanField``: the product
q = prod_j q_j of ``mean_field`` by coordinate ascent on the ELBO, one pass over the genotypes per sweep, with the
noise variance at its stationary value. The priors are nested: the class densities first, then the annotation
groups from there. The first start from each trait's residual variance split into a genetic and a noise part by
Haseman-Elston moments (``moment_starts``), so the genetic variance never starts above the phenotypic. A stage that ends with
less evidence than a start without penalty is taken back to that start (``restore_best``): between no effect and a weak signal the evidence has
a valley, which a richer prior's steps can cross downwards but not back.

Its ``search`` then finds the posterior at the learned prior. On processors a measured trait's is sampled (``posterior_chains``). A yes/no trait's, and on cards every trait's,
is an average over the fixed points that coordinate ascent has there (``_mode_mixture``), each place of the genome with weights of its own (``place_weights``). The evidence often can't tell the learned prior
from one variance for every effect, nor one overall variance from another, so the average goes over both and over each one's overall variance
(``_average_priors``). With K draws at scoring, everything is solved to 1 / (2K) nats, the draws' own resolution.

A binary model (``binary_likelihood``) has a quadratic per sample as its likelihood: at fixed sites the weighted Gaussian
problem with W = diag(omega), working response z = b / omega and known unit noise. ``DualGaussian`` carries W as sample
weights (``reweight``), and the oracle rebuilds every array bound to that metric when the sites move. A
fixed point's ELBO is the Bernoulli objective, and the sites' update stands where the noise's does. Each solution
of the average moves its own sites; their weights, and the average's covariate terms and predictive intercept shift (``BinaryComponent``), are in the main one's metric.
"""

from __future__ import annotations

import contextlib
import gc
import hashlib
import operator
import tempfile
import threading
import weakref
from copy import deepcopy
from dataclasses import dataclass, replace
from functools import cache, cached_property
from pathlib import Path
from typing import Any, Callable, Generator, Iterable, Iterator, NamedTuple, Sequence

import time

import numpy as np

from sv_pgs._typing import BoolArray, F32Array, F64Array, I64Array
from sv_pgs.column_space import covariance_root
from sv_pgs.config import TraitType
from sv_pgs.band_solve import RANK, InverseForm, inverse_form, mean_field_curvature, strong_records
from sv_pgs.device_plan import block_devices
from sv_pgs.device_sweep import PANEL, CudaPanelKernels, PanelGrams, PanelSweeps, SweepLayout
from sv_pgs.binary_likelihood import LOGISTIC_VARIANCE, BernoulliSites, BinaryComponent, SiteAscent, covariate_evidence, predictive_intercept_shift, shared_genetic_variance, training_prevalence
from sv_pgs.draw_laws import ProductMixtureDraws, SampledDraws, seed_key
from sv_pgs.dual_solve import BlockWork, DualGaussian, DualModels, certified_block_cg, column_squares, joined, likelihood_bytes, mean_right_hand_side, shares, whitened_regressions
from sv_pgs.effect_law import SavedLaw
from sv_pgs.fast_scoring import ScoringModel
from sv_pgs.fit_journal import Apart, Gone, OtherCourse, arrived, branch, kept, named, once, pause, recorded, tell
from sv_pgs.host_kernels import launch, product as host_product, row_sums
from sv_pgs.linked_effects import DETERMINED, linked_effects, spanned_parts
from sv_pgs.mean_field import tilted_laws
from sv_pgs.memory_broker import HOST, TooLittleMemory, current_broker, device_pool, piece_rows, to_host
from sv_pgs.genotype_statistics import GenotypeSufficientStatistics
from sv_pgs.phase_timer import TimedOracle, part, timing
from sv_pgs.piece_sweeps import PIECE, Part, Pieces, PieceSweeps, entering, held_tables, resumed, swept_bytes
from sv_pgs.model_acceptance import SIZE_OPEN
from sv_pgs.place_weights import PlaceWeights, Solutions, weigh_places
from sv_pgs.posterior_chains import Posterior, sample_posterior
from sv_pgs.prior_average import VALUE_SPACINGS, expected_heritability, heritability_prior, variance_walk
from sv_pgs.progress import log
from sv_pgs.settled import Verdict
from sv_pgs.shared_arrays import in_shared, shared
from sv_pgs.side_by_side import side_by_side
from sv_pgs.tie_members import MemberSplit, TieGroups, group_sites, member_moments
from sv_pgs.wide_sweeps import SINGLE, WHOLE, WideSweeps, card_back_and_there, card_codes, card_columns, card_spreads, card_squares, card_tables, entering as entering_card, model_bytes, passing_bytes
from sv_pgs.line_integrals import _data_value
from sv_pgs.prior_curvature import CavityMoves, NoCertifiedProgress, NoResponse
from sv_pgs.prior_search import Course, FixedPoint, HyperStep, OuterFit, fit_hyperparameters, fit_place, fit_shift
from sv_pgs.scale_mixture import (
    AnnotationGroup, MixtureHyperparameters, MomentStart, OwnPlaces, PriorRecords, ScaleMixturePrior, _log_sum_exp, _penalty_value,
    class_log_density, derived_lattice, embed_hyperparameters, initial_hyperparameters, kind_log_density, log_scale, moment_start,
    prior_over, prior_records, prior_second_moment, without_annotations,
)
from sv_pgs.tilted_laws import Cavity, device_scope, noise_gain, tilted_moments

_EPSILON = float(np.finfo(np.float64).eps)
_FLOAT_BYTES = np.dtype(np.float64).itemsize
EB_PASSES = 3_000
"""The most sweeps one model's empirical Bayes may use over a fit's stages. The outer loop's own stopping rule bounds no
work; past this the model is refused every new trial and returns its best state, uncertified. A solve gets what is left of them."""

SAMPLED_PASSES = 3_000
"""The most passes over the records that one search for the prior of a trait whose posterior is sampled may take, all its plans together. The trials
of the penalty weights can go round at a place where nothing is left to gain; past this the search ends there, uncertified, and the
posterior is sampled at that prior."""

SOLVE_PASSES = EB_PASSES
"""The most sweeps of a solve that no allowance ends: a stage's first one, and the one that puts the oracle back at the state a fit returns."""


def stage0_lattice(
    statistics: GenotypeSufficientStatistics, target_index: int, noise: float, log_variance_offset: F64Array, tolerance: float,
    highest: float = np.inf, rows: int | None = None,
) -> tuple[F64Array, float, float]:
    """The start lattice for one trait from Stage 0's single-variant likelihoods: precision n R_jj / sigma^2 and shift
    X~_j' y / sigma^2, which bound every cavity's; one per tie member (its group's column, signed), with
    ``log_variance_offset`` over the members (Stage 0's active rows). ``highest``: the log variance past which one effect is as good as another.
    ``rows``: how many of Stage 0's count for the trait, all where None."""
    ties = statistics.ties
    single_precision = (statistics.sample_count if rows is None else rows) * statistics.diagonal / noise
    single_shift = statistics.score[:, target_index] / noise
    return derived_lattice(single_precision[ties.group], ties.sign * single_shift[ties.group], log_variance_offset, tolerance, highest)


def _members_by_block(ties: TieGroups, blocks: Sequence[I64Array]) -> tuple[I64Array, ...]:
    """Each block's members in their order, for ``blocks`` that partition the groups."""
    block_of_group = np.full(ties.group_count, -1)  # a group in no block, which bincount refuses
    block_of_group[np.concatenate(blocks)] = np.repeat(np.arange(len(blocks)), [block.shape[0] for block in blocks])
    block = block_of_group[ties.group]
    return tuple(np.split(np.argsort(block, kind="stable"), np.cumsum(np.bincount(block, minlength=len(blocks)))[:-1]))


def moment_starts(statistics: GenotypeSufficientStatistics, offsets: F64Array, rows: I64Array | None = None) -> list[MomentStart]:
    """Each target's EB start (``scale_mixture.moment_start``) from Stage 0's statistics, with u_j = e^(o_j), o the ``offsets``, the
    start's relative prior variances. With G = X'PX: y'Py, ||X'Py||^2, tr G and sum_j u_j G_jj are exact, sum_j u_j ||G e_j||^2 and
    ||G||_F^2 come from Stage 0's estimates of the columns' sizes.

    ``rows``: how many of Stage 0's rows count for each target, all where None. Of a share s of the rows, taken at random, a Gram
    entry G_jk is s G_jk on average, and its square s^2 G_jk^2 + s (1 - s) G_jj G_kk / n."""
    # A group's prior variance is its members' sum (tie_members): u_g = sum_j u_j.
    ties = statistics.ties
    weights = np.zeros(ties.group_count)
    np.add.at(weights, ties.group, np.exp(offsets))
    score_square = np.sum(np.square(statistics.score), axis=0)
    diagonal = statistics.diagonal * statistics.sample_count
    gram_trace, weighted_diagonal = float(diagonal.sum()), float(weights @ diagonal)
    gram_square, weighted_square = float(statistics.square_columns.sum()), float(weights @ statistics.square_columns)
    spread = diagonal * gram_trace / statistics.sample_count

    def start(target: int, count: int) -> MomentStart:
        share = count / statistics.sample_count
        return moment_start(
            target_square=float(statistics.target_square[target]), residual_dimension=float(count - statistics.covariate_rank), score_square=float(score_square[target]),
            gram_trace=share * gram_trace, weighted_diagonal=share * weighted_diagonal,
            weighted_square=share * share * weighted_square + share * (1.0 - share) * float(weights @ spread),
            gram_square=share * share * gram_square + share * (1.0 - share) * float(spread.sum()),
        )

    counts = np.full(statistics.score.shape[1], statistics.sample_count) if rows is None else rows
    return [start(target, int(count)) for target, count in enumerate(counts)]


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
    - ``mean_move``: twice the ELBO gain still to come at the fixed point (of a mixture's components, the largest), extrapolated
      from the last two sweeps' gains (their ratio taken as the sweeps' contraction), against ``draw_tolerance`` = 1 / K, i.e.
      at most 1 / (2K) nats. An estimate, no bound: near a saddle the gains shrink and later grow again, and a component that
      stopped there can have many times this left;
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
    # Per model: ``prior_settled``, whether the search of the prior met the outer loop's own stopping criterion
    # (``OuterFit.certified``) in the last stage of the fit: its remaining gain is within the tolerance and its certifying
    # step's prediction move within its own; and ``outer_criterion_met``, whether it did and left no penalty weight untried
    # (``never_tried``), of whose gain that criterion knows nothing.
    #
    # This is NOT certification of the fit, and nothing may report it as such. ``OuterFit.fixed_point_term_measured``
    # is False for every fit this package can produce, so the outer steps' decisions charge the fixed points' own
    # error along them as zero (the oracles' perturbation probes are not wired yet); its docstring says a
    # caller must then treat the result as uncertified. The name says what the outer loop did establish, so no reader
    # has to know that rule to avoid overclaiming.
    # ``sampled``: the model's posterior is sampled at the prior it returns (``posterior_chains``), so its draws spread as that posterior does wherever
    # the search of the prior ended. ``chains_error``: how far its chains' halves lie apart, as a share of the score's variance; NaN for one not sampled. The other
    # terms don't know of it.
    prior_settled: BoolArray
    outer_criterion_met: BoolArray
    sampled: BoolArray
    chains_error: F64Array
    # The certificate's binding to the state the fit returns (``fit_empirical_bayes``). ``restored_best``: the model's
    # returned state is its best-ELBO one, not where the outer loop ended, so the outer loop's remaining gain, Newton
    # decrement and prediction move are withheld (NaN) and its criterion is unmet; ``budget_unresolved``: the mode
    # search's solves that ended unresolved, and one where the empirical Bayes spent its allowance of sweeps (a nonzero count also leaves the criterion unmet; a refused trial's
    # solve is in ``unresolved`` only, since the state returned is one whose own solve converged);
    # ``mixture_components``: the components of the returned mixture, whose largest mean move and noise gain the
    # fixed-point terms report; ``best_other``: how far the best of its other solutions lies above the fit's own, in nats (``_Average.best_other``), NaN where there is none;
    # ``state_digest``: models x 32 uint8, the SHA-256 of the returned state (``state_digest``).
    restored_best: BoolArray
    budget_unresolved: I64Array
    mixture_components: I64Array
    best_other: F64Array
    state_digest: np.ndarray
    # What stands beside the criterion, per model (``prior_search.Course``): how many stages of the fit ended without
    # meeting theirs (``refusals`` name them, with the reason); the number of its prior's penalty weights;
    # of those, how many stand at infinity (their part of the prior is off) and no plan of the fit was free to move, so
    # that nothing says what they would gain, and their names; how many stand there after their release was taken back;
    # and how far, in nats, a stage ended below an earlier place of its own, 0 where none did.
    open_stages: I64Array
    penalty_weights: I64Array
    never_tried: I64Array
    untried_weights: np.ndarray
    refused_releases: I64Array
    fell: F64Array
    # What ``settled.Verdict`` says of a law that was learned from samples (``LAW_TERMS``), NaN for a model without one. ``prior_settled`` and ``outer_criterion_met`` are then its verdict.
    law_apart: F64Array
    law_apart_error: F64Array
    law_evidence: F64Array
    law_chance: F64Array
    law_drift: F64Array

    @classmethod
    def without_search(
        cls, draw_count: int, settled: bool, notes: tuple[str, ...], state: np.ndarray, verdict: Verdict | None = None, chains_error: float = np.nan, effective: float = np.nan,
    ) -> FitCertificate:
        """That of one model without a search for its prior, which leaves nothing of a search to report. ``verdict``: on the law it learned from samples. ``effective``: how many effects its data
        determine, where that is known."""
        zero, none, met = np.zeros(1), np.zeros(1, dtype=np.int64), np.array([settled])
        return cls(
            remaining_gain=zero, newton_decrement=zero, smoothing_gradient=zero, stationarity_steps=(np.zeros(0),), stationarity_errors=(np.zeros(0),), mean_move=zero,
            draw_tolerance=np.full(1, 1.0 / draw_count), noise_gain=zero, effective_effects=np.array([effective]), prediction_move=zero, prediction_tolerance=zero, fell=zero,
            outer_iterations=none, halvings=none, unresolved=none, budget_unresolved=none, mixture_components=none, best_other=np.full(1, np.nan), open_stages=none, penalty_weights=none, never_tried=none,
            refused_releases=none, untried_weights=np.array([""]), refusals=notes, outer_history=((),), refreshes=0, passes=0, prior_settled=met, outer_criterion_met=met,
            sampled=np.array([not np.isnan(chains_error)]), chains_error=np.array([chains_error]), restored_best=np.zeros(1, dtype=bool), state_digest=state[None, :],
            **law_terms([verdict]),
        )


LAW_TERMS = {"law_apart": "apart", "law_apart_error": "error", "law_evidence": "evidence", "law_chance": "chance", "law_drift": "drift"}
"""The certificate's terms of a learned law, and which numbers of its ``Verdict`` they are."""


def law_terms(verdicts: Sequence[Verdict | None]) -> dict[str, F64Array]:
    return {term: np.array([np.nan if verdict is None else getattr(verdict, name) for verdict in verdicts], dtype=np.float64) for term, name in LAW_TERMS.items()}


@dataclass(frozen=True)
class FullDataFit:
    gaussian: DualGaussian
    # None where the law was learned from samples, and then ``hyperparameters`` are that law's.
    prior: ScaleMixturePrior | None
    hyperparameters: tuple[MixtureHyperparameters | SavedLaw, ...]
    noise_variance: F64Array
    certificate: FitCertificate
    # Each member's mean, and the covariate coefficients there.
    member_mean: F64Array
    covariate_coefficients: F64Array
    working_bytes: int
    # Per model: a binary one's covariate terms and training-row predictor moments, None for a quantitative one.
    binary_components: tuple[BinaryComponent | None, ...]
    # Per model: its posterior with K draws of it, what a sampled trait's chains left (``posterior_chains``) or draws of the average that the others have
    # (``_drawn_posterior``). ``member_mean`` and ``noise_variance`` are its own.
    posteriors: tuple[Posterior, ...]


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


def _times(source: Any, values: F64Array) -> Any:
    """X v (n x r), on the caller's device, for v (groups x r): one read of the store by all its devices."""
    return source.together(_products, values)


def _products(source: Any, wanted: list[F64Array]) -> BlockWork:
    values = joined(np, wanted)

    def block(_start: int, _stop: int, tile: Any, _shared: dict, rows: dict, image: Any) -> None:
        tile.accumulate_matmat(rows["values"], image, 0.5 * _EPSILON)

    return BlockWork(block=block, rows={"values": values}, images=(values.shape[1],), answers=lambda image: shares(image, wanted))


def _weighed_columns(source: Any, wanted: list[tuple[F64Array, F64Array, F64Array, I64Array, F64Array]]) -> BlockWork:
    """For each (T, weights d of the groups, U, strong groups S, sizes e): X [diag(d) T U, E_S diag(e)], E_S the unit columns of S."""
    xp, times = source.array_module, host_product if source.array_module is np else operator.matmul
    rows = {(name, number): values for number, entry in enumerate(wanted) for name, values in zip(("right", "weights"), entry)}

    def block(start: int, stop: int, tile: Any, shared: dict, rows: dict, *images: Any) -> None:
        for number, (image, (_right, _weights, turn, strong, sizes)) in enumerate(zip(images, wanted, strict=True)):
            values, own = xp.zeros((stop - start, image.shape[1])), np.flatnonzero((strong >= start) & (strong < stop))
            values[:, : turn.shape[1]] = times(rows["weights", number][:, None] * rows["right", number], shared["turn", number])
            values[xp.asarray(strong[own] - start), xp.asarray(turn.shape[1] + own)] = xp.asarray(sizes[own])
            tile.accumulate_matmat(values, image, 0.5 * _EPSILON)

    return BlockWork(
        block=block, shared={("turn", number): entry[2] for number, entry in enumerate(wanted)}, rows=rows,
        images=tuple(entry[2].shape[1] + entry[3].shape[0] for entry in wanted), answers=lambda *images: images,
    )


def _back_and_there(source: Any, wanted: list[tuple[F64Array, Any]]) -> BlockWork:
    """X diag(d) X'u (n x r) for each (weights d of the groups, u): one read, back and there again in each block."""
    of_people = [samples for _weights, samples in wanted]
    samples, owner = joined(source.array_module, of_people), np.repeat(np.arange(len(wanted)), [own.shape[1] for own in of_people])

    def block(_start: int, _stop: int, tile: Any, shared: dict, rows: dict, image: Any) -> None:
        if "operand" not in shared:
            shared["operand"] = tile.sample_operand(shared["samples"], 0.5 * _EPSILON)
        tile.accumulate_matmat(tile.rmatmat(shared["operand"]) * rows["weights"][:, shared["owner"][0]], image, 0.5 * _EPSILON)

    return BlockWork(
        block=block, shared={"samples": samples, "owner": owner[None]}, rows={"weights": np.column_stack([weights for weights, _samples in wanted])},
        images=(samples.shape[1],), answers=lambda image: shares(image, of_people),
    )


def _transposed_times(source: Any, samples: Any) -> F64Array:
    """X' u (groups x r) for u (n x r): one read of the store, u prepared once on each device, to float64's rounding."""
    return source.together(_transposed_products, samples)


def _transposed_products(source: Any, wanted: list[Any]) -> BlockWork:
    samples = joined(source.array_module, wanted)
    back = np.empty((source.variant_count, samples.shape[1]))

    def block(start: int, stop: int, tile: Any, shared: dict, _rows: dict) -> None:
        if "operand" not in shared:
            shared["operand"] = tile.sample_operand(shared["samples"], 0.5 * _EPSILON)
        back[start:stop] = to_host(tile.rmatmat(shared["operand"]))

    return BlockWork(block=block, shared={"samples": samples}, answers=lambda: shares(back, wanted))


def _variance_sums(source: Any, wanted: list[tuple[F64Array, Any, Any, F64Array]]) -> BlockWork:
    """For each (group variances V, weighted covariates W C, their whitener F, group means m), b_g = F'C'W x_g being a group's regression: sum_g V_g x_g^2 (n),
    sum_g x_g V_g b_g' (n x k), I + sum_g V_g b_g b_g' (k x k) and X m (n). The b_g are formed a block at a time: over all records they would be
    a fit's largest array."""
    xp, weighted = source.array_module, [own for _variances, own, _factor, _means in wanted]
    width, number_at = sum(own.shape[1] for own in weighted), {start: number for number, (start, _stop) in enumerate(source.block_bounds)}
    products = [np.empty((len(number_at), own.shape[1], own.shape[1])) for own in weighted]

    def block(start: int, _stop: int, tile: Any, shared: dict, rows: dict, image: Any, squares: Any) -> None:
        regressions, scaled = whitened_regressions(xp, tile, shared["weighted"], [shared["factor", number] for number in range(len(wanted))]), []
        for number, own in enumerate(regressions):
            variances = rows["variances", number]
            squares[:, number] += tile.weighted_row_squares(variances)
            products[number][number_at[start]] = to_host((own.T * variances) @ own)
            scaled.append(variances[:, None] * own)
        means = [rows["means", number][:, None] for number in range(len(wanted))]
        tile.accumulate_matmat(joined(xp, [*scaled, *means]), image, 0.5 * _EPSILON)

    return BlockWork(
        block=block, images=(width + len(wanted), len(wanted)),
        shared={"weighted": joined(xp, weighted), **{("factor", number): factor for number, (_variances, _weighted, factor, _means) in enumerate(wanted)}},
        rows={(name, number): own for number, (variances, _weighted, _factor, means) in enumerate(wanted) for name, own in (("variances", variances), ("means", means))},
        answers=lambda image, squares: list(zip(
            squares.T, shares(image, weighted), [sum(own, np.eye(own.shape[1])) for own in products], image[:, width:].T, strict=True,
        )),
    )


def _draw_tiles(law: SampledDraws | ProductMixtureDraws, first: int, last: int, working_bytes: int, beside: int = 0) -> Iterator[tuple[slice, F64Array]]:
    """The members from ``first`` to ``last`` a piece at a time, each with its effects in every draw (members x draws). ``beside``: a member's working bytes besides its draws."""
    broker, row_bytes = current_broker(), beside + _FLOAT_BYTES * law.draw_count
    step = piece_rows(np, row_bytes, last - first, working_bytes)
    with (broker.reserve(HOST, min(step, last - first) * row_bytes, "a tile of posterior draws") if broker is not None else contextlib.nullcontext()):
        for start in range(first, last, step):
            stop = min(start + step, last)
            yield slice(start, stop), law.tile(start, stop)


def _block_runs(ties: TieGroups, starts: Sequence[int]) -> list[int]:
    """Where the members of each block begin, whose groups begin at ``starts``, and after them their count. A block's members are one run, since ties lie within
    blocks: from its groups' first member to the next block's."""
    return [*np.searchsorted(np.maximum.accumulate(ties.group), starts).tolist(), ties.member_count]


def _draw_predictors(source: Any, wanted: list[tuple[SampledDraws, TieGroups, int]]) -> BlockWork:
    """X b (n x draws) for the draws b of each (law, tie groups, working bytes)."""
    ends = np.cumsum([law.draw_count for law, _ties, _working_bytes in wanted]).tolist()
    starts = np.array([start for start, _stop in source.block_bounds])
    runs = [_block_runs(ties, starts) for _law, ties, _working_bytes in wanted]

    def block(start: int, stop: int, tile: Any, _shared: dict, _rows: dict, image: Any) -> None:
        effects, index = np.zeros((stop - start, ends[-1])), int(np.searchsorted(starts, start))
        for (law, ties, working_bytes), run, end in zip(wanted, runs, ends):
            for piece, drawn in _draw_tiles(law, run[index], run[index + 1], working_bytes):
                effects[:, end - law.draw_count : end] += row_sums(ties.group[piece] - start, ties.sign[piece], drawn, stop - start)
        tile.accumulate_matmat(effects, image, 0.5 * _EPSILON)

    return BlockWork(
        block=block, images=(ends[-1],),
        answers=lambda image: [image[:, end - law.draw_count : end] for (law, _ties, _working_bytes), end in zip(wanted, ends)],
    )


def _draw_covariates(source: Any, wanted: list[tuple[SampledDraws, TieGroups, F64Array, Any, int]]) -> BlockWork:
    """C'W X (b - m) (covariates x draws) for the draws b of each (law, tie groups, the members' means m, weighted covariates W C, working bytes). A block's draws and
    its records' products with the covariates are formed together and dropped again: over all records they would be a fit's largest arrays."""
    weighted, starts = [own for _law, _ties, _means, own, _working_bytes in wanted], [start for start, _stop in source.block_bounds]
    number_at, runs = {start: number for number, start in enumerate(starts)}, [_block_runs(ties, starts) for _law, ties, *_rest in wanted]
    parts = [np.empty((len(starts), own.shape[1], law.draw_count)) for own, (law, *_rest) in zip(weighted, wanted)]

    def block(start: int, stop: int, tile: Any, shared: dict, _rows: dict) -> None:
        if "operand" not in shared:
            shared["operand"] = tile.sample_operand(shared["weighted"], 0.5 * _EPSILON)
        number = number_at[start]
        for cross, run, part, (law, ties, means, _weighted, working_bytes) in zip(shares(to_host(tile.rmatmat(shared["operand"])), weighted), runs, parts, wanted):
            moves = np.zeros((stop - start, law.draw_count))
            for piece, drawn in _draw_tiles(law, run[number], run[number + 1], working_bytes):
                moves += row_sums(ties.group[piece] - start, ties.sign[piece], drawn - means[piece, None], stop - start)
            part[number] = cross.T @ moves

    return BlockWork(block=block, shared={"weighted": joined(source.array_module, weighted)}, answers=lambda: [part.sum(axis=0) for part in parts])


class _PassBudget(Exception):
    """A second-start solve used the first start's count of passes without converging: abandoned, not refused."""


@dataclass(eq=False)
class _Moments(Apart):
    """The arrays of one model's q and its residual. They are charged to the shared ledger for as long as they live."""

    mean: F64Array
    variance: F64Array
    shift: F64Array
    residual: F64Array

    @property
    def nbytes(self) -> int:
        return sum(int(getattr(self, name).nbytes) for name in _MODEL_STATE_ARRAYS)


@dataclass(eq=False)
class _ModelState:
    """One model's q and its scalars: the snapshot the oracle keeps of a model (a candidate fixed point, the best state,
    a fixed point's restore point), and nothing of any other model. ``sites`` are a binary model's sites
    (immutable, held by reference; None for a quantitative model), which name the metric its residual and moments
    belong to. States at one place share their ``moments``, which nothing changes."""

    moments: _Moments
    noise: float
    effective: float
    mean_move: float
    noise_gain: float
    site_rate: float
    elbo: float
    version: int
    sites: BernoulliSites | None = None


_MODEL_STATE_ARRAYS = ("mean", "variance", "shift", "residual")
# What a stopped fit's oracle is given back beside its states (``fit_journal``).
_ORACLE_VALUES = (
    "noise", "effective", "mean_move", "noise_gain", "site_rate", "elbo", "refusals", "refreshes", "reweights", "passes", "model_passes", "version", "unresolved",
    "allowance_spent", "restored", "single_rounding", "single_offset", "_last_pass", "_cold_need", "_cold_calls",
)
# The oracle's own live arrays per model beyond a model state's: over the members, the metric's column squares (per
# member and per group); over the samples, the metric's weights, root weights (its projector's own too) and targets, the
# training targets, the projected target and the cold start's residual.
_METRIC_ARRAYS = (
    "weights", "root", "targets", "models", "covariate_rank", "group_squares", "member_squares", "regressions", "projected_targets", "_bernoulli_offset", "_bernoulli_size",
    "_bernoulli_ceiling",
)
"""What ``_install_metric`` makes of an oracle's sites, each new every time."""
_ORACLE_MEMBER_ARRAYS = ("member_squares", "group_squares")
_ORACLE_SAMPLE_ARRAYS = ("weights", "root", "the projector's root", "targets", "training_targets", "projected_target", "cold_residual")
_MOVING_MEMBER_ARRAYS, _MOVING_SAMPLE_ARRAYS = ("group_squares",), ("weights", "targets")
"""What ``_install_metric`` makes while an oracle still has the ones before."""
_METRICS = ("the main fixed point's oracle", "a mode's", "the accepted fixed point's", "the trial's")
_METRIC_SAMPLE_ARRAYS = ("weights", "root", "the projector's root")
"""What a fixed point holds of the metric it was solved in, which its oracle may have left."""
_LAW_MOMENTS = ("log normalizer", "mean", "variance", "third", "fourth")  # what ``tilted_laws`` says of a law
_KEPT_STATES = ("the best", "the best with a curvature", "the first", "the accepted fixed point's", "the trial's")
_COMPONENT_MEMBER_ARRAYS = ("shift", "precision")
"""Of the one solution that is on its way into its file (``_Held``), in single precision."""
_COMPONENT_SAMPLE_ARRAYS = ("its move", "the place's moves", "the next stretch's moves")


def fit_bytes(members: int, samples: int, covariates: int, components: int, on_card: bool = False) -> int:
    """The host's bytes that a model's fit holds beside its ``working_bytes``: the main fixed point's oracle and a mode's,
    each with its column squares, present and where a yes/no trait's step began, and regressions on ``covariates`` (0 on the processors, which keep none), and one of
    them on its way to other sites; while the prior is searched (no ``components``) the main one's kept states and fixed points' metrics; the sweeps of one of them; and
    ``components`` modes with what weighing them takes (``place_weights``: their moves over the samples, whole and at two
    places). ``on_card`` its sweeps are there, and here only what passes to them and back."""
    state = len(_MODEL_STATE_ARRAYS) - 1
    kept = 0 if components else len(_KEPT_STATES)
    laws = len(_COMPONENT_MEMBER_ARRAYS) * min(components, 1) * np.dtype(np.float32).itemsize
    metrics = 0 if components else len(_METRIC_SAMPLE_ARRAYS) * len(_METRICS[2:])
    per_member = 2 * (state + len(_ORACLE_MEMBER_ARRAYS) + 2 + covariates) + len(_MOVING_MEMBER_ARRAYS) + kept * state + covariates
    per_sample = 2 * (1 + len(_ORACLE_SAMPLE_ARRAYS)) + len(_MOVING_SAMPLE_ARRAYS) + kept + metrics + len(_COMPONENT_SAMPLE_ARRAYS) * components
    sweeps = passing_bytes(members) if on_card else swept_bytes(members, samples)
    return sweeps + _FLOAT_BYTES * (per_member * members + per_sample * samples) + laws * members


def _beside(omega: F64Array, variance: F64Array) -> F64Array:
    """1 / v - omega, what each effect's precision has beside its own records': infinite where it has no variance."""
    live = variance > 0.0
    with np.errstate(divide="ignore"):
        return np.where(live, 1.0 / np.where(live, variance, 1.0), np.inf) - omega


def _present(name: str) -> Any:
    """The oracle's array ``name``, once every model stands where it was last put (``_restore_state``)."""

    def array(oracle: "_FullDataMeanField") -> Any:
        oracle._arrive()
        return oracle._arrays[name]

    return property(array)


def turn_bytes(members: int, columns: int) -> int:
    """The host's bytes that a curvature on a card holds in its turn: the ``columns`` of its solve."""
    return _FLOAT_BYTES * members * columns


def card_bytes(members: int, samples: int, covariates: int) -> int:
    """A card's bytes that a model's fit holds beside its ``working_bytes``, and at the most a further order of its mode search: its likelihood, the
    ``_METRICS``, each with its weights and their roots (``DualModels``), and its sweeps."""
    return likelihood_bytes(samples, members) + _FLOAT_BYTES * len(_METRICS) * 2 * samples + model_bytes(samples, members, covariates)


@dataclass(frozen=True)
class _Swept:
    """An oracle's models in sweeps other oracles' may share: what it asked for (model -> hyperparameters) and its rows there."""

    requests: dict[int, MixtureHyperparameters]
    sweeps: PanelSweeps | PieceSweeps | WideSweeps
    rows: slice

    def goes_on(self, requests: dict[int, MixtureHyperparameters]) -> bool:
        return self.requests.keys() == requests.keys() and all(self.requests[model] is requests[model] for model in requests)


def _sweep_each(source: Any, asked: list[tuple["_FullDataMeanField", dict[int, MixtureHyperparameters]]]) -> BlockWork:
    """One sweep of the models each oracle asks for: their residuals' squares, the ELBO pieces' totals, and how far rounding beyond float64's can
    have moved their objective. Oracles with the same pieces go together, however they visit them, on the host (``piece_sweeps``) and on a card that holds
    the genotypes (``wide_sweeps``), there without a read. On several cards those that visit the members in one order do (``device_sweep``)."""
    wide = all([oracle.card_codes(source) is not None for oracle, _requests in asked])  # each holds them for as long as it lives
    kernels = asked[0][0]._kernels
    begin, ways = _begun_together if kernels else _begun_in_pieces, dict[bytes, list[int]]()
    for position, (oracle, _requests) in enumerate(asked):
        ways.setdefault(oracle.visits if kernels and not wide else oracle.pieces.key, []).append(position)
    begun = {} if wide else {way: begin(source, [asked[position] for position in positions]) for way, positions in ways.items()}

    def block(start: int, _stop: int, tile: Any, _shared: dict, _rows: dict) -> None:
        for held in begun.values():
            held[0].sweeps.step(start, tile)

    def answers() -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        found: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for way, positions in ways.items():
            own = [asked[position] for position in positions]
            found |= zip(positions, _sweep_wide(source, own) if wide else _ended_together(begun[way], own), strict=True)
        return [found[position] for position in range(len(asked))]

    return BlockWork(block=None if wide else block, answers=answers, in_order=True)


def _sweep_wide(source: Any, asked: list[tuple["_FullDataMeanField", dict[int, MixtureHyperparameters]]]) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """A sweep on a card that holds the genotypes: models that join or leave are laid beside the others there."""
    oracles = [oracle for oracle, _requests in asked]
    held = [oracle._swept for oracle in oracles]
    ends = np.cumsum([len(requests) for _oracle, requests in asked]).tolist()
    if any(swept is None or swept.sweeps is not held[0].sweeps for swept in held) or held[0].sweeps.model_count != ends[-1]:
        codes = oracles[0].card_codes(source)
        parts = [oracle.card_part(codes, requests) if swept is None else swept.sweeps.part(swept.rows) for (oracle, requests), swept in zip(asked, held)]
        sweeps = WideSweeps(codes, oracles[0].prior.kinds, parts)
        held = [_Swept(dict(requests), sweeps, slice(end - len(requests), end)) for (_oracle, requests), end in zip(asked, ends)]
    for oracle in oracles:
        oracle._swept = None
    squares, totals, rounding = held[0].sweeps.sweep(source, np.concatenate([oracle.noise[sorted(requests)] for oracle, requests in asked]))
    for oracle, swept in zip(oracles, held):
        oracle._swept = swept
    return [(squares[swept.rows], totals[swept.rows], rounding[swept.rows]) for swept in held]


def _ended_together(held: list[_Swept], asked: list[tuple["_FullDataMeanField", dict[int, MixtureHyperparameters]]]) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """What the sweeps begun together leave, after their last block."""
    residuals, totals = held[0].sweeps.end()
    squares = np.array([float(residual @ residual) for residual in residuals])
    for (oracle, _requests), swept in zip(asked, held, strict=True):
        oracle._swept = swept
    return [(squares[swept.rows], totals[swept.rows], np.zeros(len(swept.requests))) for swept in held]


def _standing(source: Any, asked: list[tuple["_FullDataMeanField", dict[int, MixtureHyperparameters], dict[str, Any]]]) -> BlockWork:
    """The sweeps over pieces of the models each oracle asks for, as they stood when the fit was stopped. It reads nothing."""

    def swept(oracle: "_FullDataMeanField", requests: dict[int, MixtureHyperparameters], standing: dict[str, Any]) -> _Swept:
        part = resumed(oracle._entering(requests), **standing)
        sweeps = PieceSweeps(source, oracle.ties.group, oracle.sign, oracle.gaussian.adjusted.values, [part])
        return _Swept(dict(requests), sweeps, slice(0, len(requests)))

    return BlockWork(answers=lambda: [swept(*one) for one in asked])


def _begun_together(source: Any, asked: list[tuple["_FullDataMeanField", dict[int, MixtureHyperparameters]]]) -> list[_Swept]:
    """The sweeps of these oracles' models on their devices, begun: the ones the oracles hold, where they go on, or else new ones."""
    oracles, xp = [oracle for oracle, _requests in asked], source.array_module
    held = [oracle._swept for oracle in oracles]
    rows = [(oracle, model, requests[model]) for oracle, requests in asked for model in sorted(requests)]
    ends = np.cumsum([len(requests) for _oracle, requests in asked]).tolist()
    goes_on = all(swept is not None and swept.sweeps is held[0].sweeps and swept.goes_on(requests) for swept, (_oracle, requests) in zip(held, asked))
    if not goes_on or held[0].sweeps.model_count != len(rows):
        for oracle in oracles:
            oracle._fetch_moments()
        kernels, nodes = oracles[0]._kernels, max(oracle.prior.grid_size for oracle in oracles)

        def on_nodes(values: F64Array, past: float) -> F64Array:
            """(classes x nodes), a shorter lattice's with ``past`` at the nodes it lacks."""
            return np.pad(values, ((0, 0), (0, nodes - values.shape[1])), constant_values=past)

        densities = [class_log_density(oracle.prior, hyperparameters.coefficients) for oracle, _model, hyperparameters in rows]
        sweeps = PanelSweeps(
            xp, kernels, oracles[0]._sweep_layout(source), grams=[oracle._panel_grams for oracle, _model, _hyperparameters in rows],
            names=[model for _oracle, model, _hyperparameters in rows],
            masks=np.stack([oracle.root[:, model] for oracle, model, _hyperparameters in rows]),
            residuals=np.stack([oracle.residual[model] for oracle, model, _hyperparameters in rows]),
            log_density=np.stack([on_nodes(density, -np.inf) for density in densities]),
            grid=np.stack([
                on_nodes(np.broadcast_to(oracle.prior.log_variance_grid, density.shape), float(oracle.prior.log_variance_grid[-1]))
                for (oracle, _model, _hyperparameters), density in zip(rows, densities)
            ]),
            log_scale=np.column_stack([log_scale(oracle.prior, hyperparameters.coefficients) for oracle, _model, hyperparameters in rows]),
            squares=np.column_stack([oracle.member_squares[:, model] for oracle, model, _hyperparameters in rows]),
            mean=np.column_stack([oracle.mean[:, model] for oracle, model, _hyperparameters in rows]),
            covariate_factors=[oracle.regressions[model][1] for oracle, model, _hyperparameters in rows],
            regressions=[oracle.regressions[model][0] for oracle, model, _hyperparameters in rows],
            node_counts=[oracle.prior.grid_size for oracle, _model, _hyperparameters in rows],
            every_panel=kernels.checking > 0 and not all(oracle.gaussian.panels_checked[model] for oracle, model, _hyperparameters in rows),
        )
        held = [_Swept(dict(requests), sweeps, slice(end - len(requests), end)) for (_oracle, requests), end in zip(asked, ends)]
    # A sweep that fails leaves the oracles' moments and residuals where they were, never the devices' half-swept ones.
    for oracle in oracles:
        oracle._swept = None
    held[0].sweeps.begin(np.array([oracle.noise[model] for oracle, model, _hyperparameters in rows]))
    return held


def _begun_in_pieces(source: Any, asked: list[tuple["_FullDataMeanField", dict[int, MixtureHyperparameters]]]) -> list[_Swept]:
    """``_begun_together`` for the host's sweeps over pieces: models that go on are laid beside the others as they stand."""
    oracles = [oracle for oracle, _requests in asked]
    held = [oracle._swept for oracle in oracles]
    ends = np.cumsum([len(requests) for _oracle, requests in asked]).tolist()
    goes_on = all(swept is not None and swept.sweeps is held[0].sweeps and swept.goes_on(requests) for swept, (_oracle, requests) in zip(held, asked))
    if not goes_on or held[0].sweeps.model_count != ends[-1]:
        parts = [oracle._part(requests) for oracle, requests in asked]
        # The covariates of every fit on these genotypes, of which each part names its own.
        sweeps = PieceSweeps(source, oracles[0].ties.group, oracles[0].sign, oracles[0].gaussian.adjusted.values, parts)
        held = [_Swept(dict(requests), sweeps, slice(end - len(requests), end)) for (_oracle, requests), end in zip(asked, ends)]
    # As in ``_begun_together``: a sweep that fails leaves the oracles as they were.
    for oracle in oracles:
        oracle._swept = None
    held[0].sweeps.begin(np.concatenate([oracle.noise[sorted(requests)] for oracle, requests in asked]))
    return held


_SOLVING_BLOCKS = ("the operand", "its projection", "the image", "its own projection", "of length one")
"""What a curvature's solve holds at once in blocks of its columns over the people, beside those it keeps (``band_solve.inverse_form``)."""

_CARD_BLOCKS = ("the residuals that a product reads and moves", "the pieces of the first", "a product's own pieces and sums")
"""What it holds more on a card, in 8 bytes or less for each person and column."""


def solve_bytes(samples: int, columns: int, products: int, on_card: bool = False) -> int:
    """The bytes of a curvature's solve for ``columns`` over the people, its strong records' among them, all of it there where the genotypes are multiplied.
    The blocks that the ``products`` leave are orthonormal, so together they have no more columns than there are people; the first one's room is asked
    for at the width it came with."""
    working = len(_SOLVING_BLOCKS) + (len(_CARD_BLOCKS) if on_card else 0)
    return _FLOAT_BYTES * samples * (columns * working + min(columns * products, columns + samples))


_ORDER_STATES = ("where it began", "where it ended")


def order_bytes(members: int, samples: int, covariates: int, on_card: bool = False) -> int:
    """The host's bytes that each further order of a mode search takes, beside its ``working_bytes``, while it is solved beside others: its oracle, the
    column squares where its step began and at the sites it moves to, a card's regressions there, what it has twice on the way, its model's state as often as ``_ORDER_STATES`` says, and its sweeps, or
    ``on_card`` what passes to them."""
    state = len(_MODEL_STATE_ARRAYS) - 1
    sweeps = passing_bytes(members) if on_card else swept_bytes(members, samples)
    of_members = 2 + covariates + len(_MOVING_MEMBER_ARRAYS) + len(_ORDER_STATES) * state
    of_samples = len(_MOVING_SAMPLE_ARRAYS) + len(_ORDER_STATES)
    return state_bytes(samples, members, covariates) + sweeps + _FLOAT_BYTES * (of_members * members + of_samples * samples)


def state_bytes(sample_count: int, member_count: int, covariate_count: int, own_metric: bool = True) -> int:
    """What one model's state takes on the host for as long as its fit runs, with the records regressed on ``covariate_count`` covariates (0 on the processors), or
    without all that is its metric's."""
    of_members, of_samples = (len(_ORACLE_MEMBER_ARRAYS) + covariate_count, len(_ORACLE_SAMPLE_ARRAYS)) if own_metric else (0, 0)
    return _FLOAT_BYTES * ((len(_MODEL_STATE_ARRAYS) - 1 + of_members) * member_count + (1 + of_samples) * sample_count)


class _FullDataMeanField:
    stays_here = True  # a search in another process asks for its fixed points here (``own_process``)
    mean, variance, shift, residual = (_present(name) for name in _MODEL_STATE_ARRAYS)

    # Per model, the passes this oracle's empirical Bayes may spend (``fit_empirical_bayes``: what is left of
    # ``EB_PASSES`` after the fit's earlier stages); None, a sibling oracle's, is unbounded (``__call__``).
    pass_allowance: I64Array | None = None

    """``prior_search.FixedPoints`` on the full data by the mean-field route: each model's product
    q = prod_j q_j by coordinate ascent on the ELBO, one pass over the streamed LD blocks per sweep, with the noise
    stationary between sweeps (the ELBO and its maximizer over one q_j: ``mean_field``).

    Per block the tile's standardized columns are projected on the model's training rows and covariates,
    Xp_b = (I - H_m) X_b (``DualModels.complement``: H_m the projector of the training rows' covariates), and the
    sweep kernel runs over them with the residual r = y_P - Xp m carried across blocks; the pieces of a block
    are as wide as ``working_bytes`` allows two dense (n x width) arrays. ||xp_j||^2 are ``DualGaussian``'s
    ``unit_squares``. The fixed point's linear responses (``_fixed_point``) take R^-1 = (diag(tau) + Xp'Xp / sigma^2)^-1,
    tau_j = 1/v_j - omega_j, from ``band_solve``, and Xp'Xp c by two tile passes. No leave-block-out variance,
    no cavity information certificate: q's variances are its own.

    Tie members (several members on one column, ``tie_members``) are coordinates of their own: each has its own q_j,
    class prior and offset, and its column is its group's, signed. The solves go over the groups, and the members' responses
    follow by conditioning on the sum (``MemberSplit``).

    Memory (p members, n samples, M models; float64). Live for the oracle's life, charged to the shared ledger
    (``memory_broker``) when the oracle is built: the state, three p x M arrays (mean, variance and
    shift) and the n x M residuals; the metric's member arrays (``_ORACLE_MEMBER_ARRAYS``); and
    the metric's sample arrays (``_ORACLE_SAMPLE_ARRAYS``: a binary model's weights and working response go through
    the ledger with them). A further oracle of a mode search has the metric of the fit's own (``metric_of``), a binary
    model's until its sites move. The cold start is a recipe, not a copy: zero moments or the caller's start means (held by
    reference), the start's sites, and the residual they leave. A snapshot is one model's state (``_ModelState``: three
    p-vectors, its residual and its sites), never every model's arrays: the entry state of a call (M of them, dropped
    when the call returns), each start's solved state per model (at most two per model, dropped with the call), the
    best state per model (kept), and each returned fixed point's restore point, whose arrays are the ones its
    responses read (the outer loop keeps a model's current and trial fixed points). Every snapshot is charged to the
    ledger for as long as it lives. On a CUDA device a sweep charges its per-model device arrays, the predictor-moment
    read sizes its pieces from what the ledger can grant, and the panel Grams are the ledger's cache
    (``device_sweep.PanelGrams``)."""

    def __init__(
        self, gaussian: DualGaussian, statistics: GenotypeSufficientStatistics, prior: ScaleMixturePrior | None, draw_count: int, working_bytes: int, seed: int,
        noise: F64Array, order_seed: int | None = None, start_mean: F64Array | None = None,
        sites: Sequence[BernoulliSites | None] | None = None, metric_of: "_FullDataMeanField | None" = None,
    ) -> None:
        """``prior``: None for models whose effects are only sampled, which then have nothing solved here. ``metric_of``: the fit's oracle whose sites these are. What it made of them, which nobody
        changes, is this one's too until its sites move."""
        self.gaussian = gaussian
        self.prior = prior
        self.draw_count = int(draw_count)
        self.working_bytes = int(working_bytes)
        self.ties = statistics.ties
        count = self.ties.member_count
        if prior is not None and prior.variant_count != count:
            raise ValueError("the prior must be over Stage 0's active rows (the tie members), in their order")
        self.statistics = statistics
        self.member_blocks = (
            _members_by_block(self.ties, [np.arange(block.start, block.stop) for block in statistics.blocks()]) if metric_of is None else metric_of.member_blocks
        )
        if order_seed is not None:
            # A mixture component's sweep order (``_mode_mixture``): the members of each piece of neighbours in a random order, so coordinate
            # ascent can end in another mode between near-duplicate columns. All orders have the same pieces and so share their sweeps' products.
            order = np.random.default_rng([seed, order_seed])
            self.member_blocks = tuple(
                np.concatenate([order.permutation(piece) for piece in np.split(members, range(PIECE, members.shape[0], PIECE))]) for members in self.member_blocks
            )
        # The order's name: only oracles that visit the members alike can sweep together (``_sweep_each``).
        self.visits = hashlib.blake2b(b"".join(members.tobytes() for members in self.member_blocks)).digest()
        self.sign = np.asarray(self.ties.sign, dtype=np.float64)
        model_count = gaussian.model_count
        self.model_count = model_count
        self.training = np.asarray(to_host(gaussian.training), dtype=np.float64)
        self.sample_count = int(self.training.shape[0])
        self.training_counts = np.asarray(gaussian.training_counts, dtype=np.int64)
        # A binary model's sites (``binary_likelihood``): its metric is W = diag(omega) at unit noise, known,
        # rebuilt whenever its sites move; a quantitative model's is its training mask, fixed, over the noise the sweeps
        # update. Every metric-bound array (the projector, the column squares and regressions, the projected targets) is
        # keyed by the sites.
        self.sites: list[BernoulliSites | None] = list(sites) if sites is not None else [None] * model_count
        if len(self.sites) != model_count:
            raise ValueError("sites needs one entry (None for a quantitative model) per model")
        if metric_of is not None and any(mine is not theirs for mine, theirs in zip(self.sites, metric_of.sites, strict=True)):
            raise ValueError("metric_of is at other sites")
        self._broker = current_broker()
        if self._broker is not None:
            regressed = 0 if gaussian.array_module is np else int(gaussian.covariates.shape[1])
            own = metric_of is None or self.metric_key is not None  # where sites move, a metric of its own follows
            lease = self._broker.reserve(HOST, model_count * state_bytes(self.sample_count, count, regressed, own), "the mean-field oracle's state")
            lease.release_with(self)
        self._training_targets = np.asarray(to_host(gaussian.targets), dtype=np.float64).copy() if metric_of is None else metric_of._training_targets
        # A binary model's column squares and regressions per sites key: (its sites, weakly, those, their cache lease or None
        # outside a ledger's scope); ``_group_columns``. Their leases go with the oracle. Those of ``metric_of`` are charged there.
        self._square_cache: dict[bytes, tuple] = {}
        if gaussian.metric_key is not None:
            # ``gaussian`` is in another oracle's binary metric: a quantitative model's squares are the mask's, which a
            # reweight never moves, and every binary model's come from its own sites below.
            binary_columns = [model for model, model_sites in enumerate(self.sites) if model_sites is not None]
            if len(binary_columns) != sum(1 for key in gaussian.metric_key if key is not None):
                raise ValueError("the likelihood's binary models must be this oracle's")
        self._codes: Any = None  # the visiting order's genotypes on a card (``card_codes``) and the covariates beside them
        self._card_covariates: Any = None
        if metric_of is None:
            self._install_metric()
        else:
            for name in _METRIC_ARRAYS:
                setattr(self, name, getattr(metric_of, name))
            own_keys = self.metric_key or ()
            self._square_cache.update({key: (held, columns, None) for key, (held, columns, _lease) in list(metric_of._square_cache.items()) if key in own_keys})
        self.residual_dimension = self.training_counts - self.covariate_rank
        if np.any(self.residual_dimension <= 0):
            raise ValueError("a model's training rows do not outnumber its covariates' rank")
        self.class_index = None if prior is None else np.asarray(prior.class_index, dtype=np.int64)
        self.noise = np.array(noise, dtype=np.float64, copy=True)
        self.noise[[model for model, model_sites in enumerate(self.sites) if model_sites is not None]] = 1.0
        # These three and the residuals are out of date for the models in ``_swept``: ``_fetch_moments`` before reading or moving them.
        self._arrays: dict[str, Any] = {name: np.zeros((count, model_count)) for name in _MODEL_STATE_ARRAYS[:-1]}
        self._arrays["residual"] = [self.projected_targets[model].copy() for model in range(model_count)]
        # The models that were put at a state whose arrays nobody has asked for here yet.
        self._behind: dict[int, _ModelState] = {}
        self.effective = np.full(model_count, float(count))
        self.mean_move = np.full(model_count, np.inf)
        self.noise_gain = np.full(model_count, np.inf)
        self.elbo = np.full(model_count, -np.inf)
        self.refusals: list[str] = []
        self.refreshes = 0
        self.reweights = 0
        self.site_rate = np.zeros(model_count)  # what a step of a binary model's sites leaves of the rest (``SiteAscent.rate``)
        self.passes = 0
        # Each model's own passes over the store (its sweeps and its predictor-variance reads): a solve's pass budget
        # counts its model's, whichever other models' sweeps share its launches (``_solve_models``).
        self.model_passes = np.zeros(model_count, dtype=np.int64)
        # Where the sweeps' members live, built at the first one, and the models being swept with their hyperparameters:
        # their moments and residuals are with the sweeps' kernels until ``_fetch_moments``.
        self._layout: SweepLayout | None = None
        self._swept: _Swept | None = None
        self._ended: _Swept | None = None  # the last sweeps, their state on the host already: until the next one its models can look beyond them (``_onward``)
        # What rounding beyond float64's moves the models' objectives by from sweep to sweep (``wide_sweeps``), and by how much they were off where a solve last ended.
        self.single_rounding, self.single_offset = np.zeros(model_count), np.zeros(model_count)
        # Each model's last sweep on a card, with its laws in double and its exact residual.
        self._exact: dict[int, tuple[float, float, float, float]] = {}
        self.version = 0
        # Per model, 1 once its allowance is spent (the reason is in refusals).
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
                self.residual[model], = self._sample_residuals([model])
        self._cold_residual = self.projected_targets if start_mean is None else [values.copy() for values in self.residual]
        # Each model's passes a solve from the cold start needs, as last measured (``_solved``): the first call's solve,
        # which starts there, then each cold solve's own (its passes where it converged, one more than it used where it
        # was abandoned); and the calls at which its budgeted cold solve was due, run or not.
        self._cold_need = np.zeros(model_count, dtype=np.int64)
        self._cold_calls = np.zeros(model_count, dtype=np.int64)
        # Each model's highest-ELBO refreshed state with its hyperparameters: the outer loop's objective is not the ELBO and
        # can end below a state it visited. ``_best_answered`` is the last of them whose curvature had a solution: it is the best
        # again where a later one turns out to have none (``_unanswered``).
        self.best: list[tuple[_ModelState, MixtureHyperparameters] | None] = [None] * model_count
        self._best_answered = list(self.best)
        # Each model's first fixed point, where its hyperparameters have every penalty weight at infinity, and whether the
        # model was taken back to it or to its best state (``restore_best``).
        self.start: list[tuple[_ModelState, MixtureHyperparameters] | None] = [None] * model_count
        self.restored = np.zeros(model_count, dtype=bool)
        # Each model's held fixed point (``_fixed_point``: its hyperparameters, its state and the point), and the held
        # state the model is at now (a fixed point's, or one ``_restore_state`` put back; None once a solve moves it):
        # where the two are one at the same hyperparameters, a call keeps the point (``__call__``). A fixed point's
        # restore puts back both records: a refused trial must not hide the accepted point it displaced.
        self._held: list[tuple[MixtureHyperparameters, _ModelState, FixedPoint] | None] = [None] * model_count
        self._at: list[_ModelState | None] = [None] * model_count
        named(self)

    # the metric: each model's likelihood weights

    @property
    def metric_key(self) -> tuple | None:
        """The binary models' sites keys (None for a quantitative model), or None where every model is quantitative."""
        if all(model_sites is None for model_sites in self.sites):
            return None
        return tuple(None if model_sites is None else model_sites.key for model_sites in self.sites)

    def _group_columns(self, model: int, model_sites: BernoulliSites | None) -> tuple[F64Array, F64Array, Any]:
        """||xt_g||^2 per group in the model's metric, the groups' regressions on the covariates X'W C F where a card's sweeps read them (else None), and F,
        F F' = (C'WC)^+: the mask's from ``gaussian``'s construction, or a binary model's at its sites by one read (``dual_solve.column_squares``), held per sites for as long as anything holds those
        sites: the oracle's current and cold-start sites, and every snapshot's (``_ModelState.sites``, by reference),
        each such entry a cache lease of the host's ledger (dropped when a mandatory lease needs its bytes).

        A binary model's metric moves back to sites it has held before at every cold solve (the cold start's sites),
        and every restore of an entry state, a candidate or the best state: held only for the current sites, each move back read the store again for squares already formed,
        three products of the codes each (the weighted codes, their squares and the covariates' cross-products). The
        repository's public binary fit read them 68 times, 48 with them held."""
        if model_sites is None:
            held = self.gaussian.unit_regressions
            return np.asarray(to_host(self.gaussian.unit_squares[:, model]), dtype=np.float64), None if held is None else held[:, model], self.gaussian.unit_factor[model]
        key = model_sites.key
        entry = self._square_cache.get(key)
        if entry is not None:
            return entry[1]
        xp = self.gaussian.array_module
        single = DualModels.projectors(xp.asarray(model_sites.weights[:, None]), self.gaussian.source.variant_count, self.gaussian.covariates, xp)
        factor, codes = single.covariate_factor[0], self.card_codes(self.gaussian.source)
        if codes is None:
            across = None if xp is np else np.empty((self.gaussian.source.variant_count, 1, int(single.covariates.shape[1])))
            squares = np.asarray(to_host(column_squares(self.gaussian.source, single, self.gaussian.count, across)), dtype=np.float64)[:, 0]
            regressions = None if across is None else across[:, 0]
        else:
            wanted = codes, self.card_covariates(codes), model_sites.weights, np.asarray(to_host(factor), dtype=np.float64)
            squares, regressions = self.gaussian.source.together(card_squares, wanted)
            self.gaussian.count.note(1 + regressions.shape[1], "column-squares")
        columns = squares, regressions, factor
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

            lease = self._broker.admit(HOST, squares.nbytes + (0 if regressions is None else regressions.nbytes), "a binary model's column squares at sites held", evict)
            if lease is None:
                return columns
            lease.release_with(self)
        self._square_cache[key] = (weakref.ref(model_sites), columns, lease)
        return columns

    def _metric_arrays(self, sites: Sequence[BernoulliSites | None]) -> tuple[F64Array, F64Array, F64Array, list[tuple[F64Array, Any]]]:
        """(weights (n, M), targets (n, M), group squares (groups, M), each model's (group regressions, F)) of the metric the ``sites`` define."""
        weights = self.training.copy()
        targets = self._training_targets.copy()
        squares, regressions = np.empty((self.ties.group_count, self.model_count)), []
        for model, model_sites in enumerate(sites):
            if model_sites is not None:
                weights[:, model] = model_sites.weights
                targets[:, model] = model_sites.response
            squares[:, model], *regressed = self._group_columns(model, model_sites)
            regressions.append(tuple(regressed))
        return weights, targets, squares, regressions

    def _install_metric(self) -> None:
        """Every metric-bound array at the current sites: the projector W's (``DualModels``, its covariate factor per
        model), the root weights, the targets, the members' squares, the groups' regressions, the projected targets, and a binary model's terms of
        L beside its Gaussian value (the sites' constant and the covariates' evidence)."""
        xp = self.gaussian.array_module
        self.weights, self.targets, self.group_squares, self.regressions = self._metric_arrays(self.sites)
        self.root = np.sqrt(self.weights)
        # The projector alone (unit noise): Xp and y_P do not move with the noise, which the sweeps update.
        self.models = DualModels.projectors(xp.asarray(self.weights), self.gaussian.source.variant_count, self.gaussian.covariates, xp)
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
        """``gaussian`` in this oracle's metric (it is shared with the mixture's other oracles)."""
        key = self.metric_key
        if self.gaussian.metric_key != key:
            xp = self.gaussian.array_module
            self.gaussian.reweight(
                sample_weights=xp.asarray(self.weights), targets=xp.asarray(self.targets), unit_squares=xp.asarray(self.group_squares), key=key,
            )
            self.version += 1

    def _reweight(self, model: int, sites: BernoulliSites, fitted: Any) -> None:
        """A binary model's new sites with q held (``binary_likelihood``): the metric moves and the residual is q's in it, from its X m."""
        self._move_sites(model, sites)
        if self._is_there(model):
            self.residual[model] = self.projected_targets[model] - self._in_metric(fitted[:, None], [model])[:, 0]
        self.reweights += 1

    def _is_there(self, model: int) -> bool:
        """Whether ``model``'s arrays can be read. Where a stopped fit goes on, a state may be gone: then the sweeps after it are there, with the residual."""
        return model not in self._behind or not isinstance(self._behind[model].moments, Gone)

    def _predictor_moments(self, model: int, means: F64Array, variances: F64Array) -> tuple[F64Array, F64Array, Any]:
        """A binary model's E eta_i and Var eta_i on its training rows (0 elsewhere; ``binary_likelihood``) at these ``means`` and ``variances`` of its
        members, and X m.

        With U = C F (F F' = (C'WC)^+), E eta = X m + U U'W (z - X m), and a group's column less its weighted regression on
        the covariates is x_g - U b_g, b_g = U'W x_g. Its effect has variance V_g (its members' sum: each member is its own
        independent factor) and the covariates' coefficients have (C'WC)^+, so

            Var eta_i = sum_g V_g (x_ig - U_i b_g)^2 + |U_i|^2
                      = sum_g V_g x_ig^2 - 2 U_i (sum_g x_ig V_g b_g) + U_i (I + sum_g V_g b_g b_g') U_i'.

        One read of the store, whose products are as narrow as the covariates (``_variance_sums``)."""
        rows, sites = self.training[:, model] > 0.0, self.sites[model]
        assert sites is not None
        xp = self.gaussian.array_module

        def moments() -> tuple[F64Array, F64Array, F64Array]:
            (held, factor), weighted = self.regressions[model], self.models.weights[:, model : model + 1] * self.models.covariates
            basis = xp.ascontiguousarray(self.models.covariates @ factor)
            grouped = np.bincount(self.ties.group, weights=variances, minlength=self.ties.group_count)
            source, of_groups = self.gaussian.source, self._group_values(means)
            codes = self.card_codes(source)
            if codes is None:
                squares, image, moment, fitted = source.together(_variance_sums, (grouped, weighted, factor, of_groups))
                variance = squares + xp.sum((basis @ xp.asarray(moment) - 2.0 * image) * basis, axis=1)
            else:
                variance = source.together(
                    card_spreads, (codes, self.card_covariates(codes), sites.weights, np.asarray(to_host(factor), dtype=np.float64), grouped, held),
                )
                fitted = _times(source, of_groups[:, None])[:, 0]
            self.gaussian.count.note(1, "predictor-variances")
            mean = fitted + basis @ (basis.T @ (xp.asarray(sites.pull) - xp.asarray(sites.weights) * fitted))
            return *(np.where(rows, np.asarray(to_host(values), dtype=np.float64), 0.0) for values in (mean, variance)), np.asarray(to_host(fitted))

        mean, variance, fitted = once("predictor moments", moments)
        self.passes += 1
        self.model_passes[model] += 1
        return mean, variance, xp.asarray(fitted)

    # state

    def _device_pool(self) -> str | None:
        """The ledger's pool of the device the fit runs on, None on the host or outside a ledger's scope."""
        if self._broker is None or self.gaussian.array_module is np:
            return None
        pool = device_pool(int(self.gaussian.array_module.cuda.runtime.getDevice()))
        return pool if pool in self._broker.meters else None

    def _copied(self, model: int) -> _Moments:
        """Copies of model ``model``'s columns and residual, charged to the ledger for as long as they live."""
        # A search in another process reads the mean and the shift for as long as it goes back to this state.
        mean, shift = both = shared((2, self.mean.shape[0]))
        both[:] = self.mean[:, model], self.shift[:, model]
        moments = _Moments(mean, self.variance[:, model].copy(), shift, self.residual[model].copy())
        if self._broker is not None:
            self._broker.reserve(HOST, moments.nbytes, "a mean-field model snapshot").release_with(moments)
        return moments

    def _state(self, model: int) -> _ModelState:
        """Model ``model``'s state under a number of its own: its moments (copied where it is at no state), its scalars and its sites."""
        self.version += 1
        at = self._at[model]
        return _ModelState(
            moments=kept(lambda: self._copied(model)) if at is None else at.moments,
            noise=float(self.noise[model]), effective=float(self.effective[model]), mean_move=float(self.mean_move[model]),
            noise_gain=float(self.noise_gain[model]), site_rate=float(self.site_rate[model]), elbo=float(self.elbo[model]),
            version=self.version, sites=self.sites[model],
        )

    def _move_sites(self, model: int, sites: BernoulliSites | None) -> None:
        """Model ``model``'s metric at ``sites``: every metric-bound array rebuilt and the old metric's panels released."""
        if sites is not self.sites[model]:
            self.sites[model] = sites
            self._install_metric()
            self._panel_grams.drop(model)

    def _cold_state(self, model: int) -> None:
        """Model ``model`` back at the cold start (the recipe: zero moments or the start means, the start's sites, and
        their residual)."""
        self._behind.pop(model, None)
        self._at[model] = None
        self._move_sites(model, self._cold_sites[model])
        for name in ("variance", "shift"):
            getattr(self, name)[:, model] = 0.0
        self.mean[:, model] = 0.0 if self._cold_mean is None else self._cold_mean[:, model]
        self.residual[model] = self._cold_residual[model].copy()
        self.noise[model] = self._cold_noise[model]
        self.effective[model] = float(self.prior.variant_count)
        self.mean_move[model], self.noise_gain[model], self.site_rate[model], self.elbo[model] = np.inf, np.inf, 0.0, -np.inf

    def _restore_state(self, state: _ModelState, model: int) -> None:
        """Model ``model`` back at ``state``: its metric, its scalars and its sites at once, its columns and residual when they are asked for."""
        if not isinstance(state.sites, Gone):
            self._move_sites(model, state.sites)
        self._behind[model] = state
        self.noise[model], self.effective[model] = state.noise, state.effective
        self.mean_move[model], self.noise_gain[model], self.site_rate[model], self.elbo[model] = state.mean_move, state.noise_gain, state.site_rate, state.elbo
        self._at[model] = state

    def _arrive(self) -> None:
        """Every model's arrays where it was last put."""
        while self._behind:
            model, state = self._behind.popitem()
            if isinstance(state.moments, Gone):
                raise OtherCourse(f"model {model}'s moments are asked for where no state had them when the fit was stopped")
            for name in _MODEL_STATE_ARRAYS[:-1]:
                self._arrays[name][:, model] = getattr(state.moments, name)
            self._arrays["residual"][model] = state.moments.residual.copy()

    # what a stopped fit goes on from (``fit_journal``)

    def journal_state(self) -> tuple[dict[str, Any], list[_ModelState]]:
        """The values of ``_ORACLE_VALUES`` and the state each model is at."""
        self._at = [self._state(model) if at is None else at for model, at in enumerate(self._at)]
        return {name: getattr(self, name) for name in _ORACLE_VALUES}, [at for at in self._at if at is not None]

    def journal_take(self, state: tuple[dict[str, Any], list[_ModelState]]) -> None:
        values, states = state
        for model, (there, at) in enumerate(zip(states, self._at)):
            self._restore_state(at if at is not None and at.version == there.version else there, model)
        for name, value in values.items():
            setattr(self, name, value)

    def journal_running(self) -> dict[str, Any] | None:
        """What the running solves' sweeps over pieces have made."""
        return None if self._swept is None or self._kernels is not None else self._swept.sweeps.standing(self._swept.rows)

    def _rewind(self, state: _ModelState, model: int) -> None:
        """Model ``model`` back at an earlier state of the solve it is in, which goes on from there."""
        self._restore_state(state, model)
        self._at[model] = None

    def _passed(self, model: int) -> None:
        self.passes += 1
        self.model_passes[model] += 1

    def _responds(self, model: int, version: int) -> None:
        """The curvature at ``model``'s state ``version`` has a solution: where it is the model's best state, it may stay that."""
        best = self.best[model]
        if best is not None and best[0].version == version:
            self._best_answered[model] = best

    def _unanswered(self, model: int, version: int, reason: str) -> None:
        """``model``'s state ``version`` is refused, without a curvature. Nobody can judge it, so it isn't the best state."""
        best = self.best[model]
        if best is not None and best[0].version == version:
            self.best[model] = self._best_answered[model]
        self.refusals.append(reason)

    # the design, streamed

    def _higher_moments(self, coefficients: F64Array, omega: F64Array, shift: F64Array) -> tuple[F64Array, F64Array]:
        """The third and fourth central moments of the members' laws at the precisions ``omega`` and these shifts. Nothing but the curvature of a model whose
        noise is fitted reads them, so they are made there."""
        third, fourth = self._law_moments(coefficients, omega, shift, ("third", "fourth"))
        return third, fourth

    def _law_moments(self, coefficients: F64Array, omega: F32Array | F64Array, shift: F32Array | F64Array, wanted: Sequence[str], prior: ScaleMixturePrior | None = None) -> F64Array:
        """Those ``wanted`` of ``_LAW_MOMENTS`` of the members' laws at the precisions ``omega`` and these shifts (wanted x members), under the oracle's
        prior or another."""
        prior = self.prior if prior is None else prior
        omega, shift = np.asarray(omega, dtype=np.float64), np.asarray(shift, dtype=np.float64)
        density, scales, grid = class_log_density(prior, coefficients), log_scale(prior, coefficients), prior.log_variance_grid
        moments = np.empty((len(wanted), shift.shape[0]))
        row_bytes = _FLOAT_BYTES * (2 * grid.shape[0] + len(_LAW_MOMENTS))
        step = piece_rows(np, row_bytes, shift.shape[0], self.working_bytes)
        for start in range(0, shift.shape[0], step):
            rows = slice(start, start + step)
            log_variance = scales[rows, None] + grid
            with np.errstate(over="ignore"):
                laws = launch(tilted_laws, shift[rows], omega[rows], self.class_index[rows], density, np.exp(log_variance), log_variance)
            moments[:, rows] = laws.T[[_LAW_MOMENTS.index(name) for name in wanted]]
        return moments

    def _group_values(self, values: F64Array) -> F64Array:
        """sum_j s_j v_j per group, for member values (p_members x r)."""
        return self.ties.sums(self.sign, values)

    def _pieces(self, count: int) -> Iterator[tuple[int, int]]:
        """The members of a block whose node terms a sweep forms at once (``device_sweep``): no more than have two dense
        (n x width) float64 arrays in the working set. Whole panels, so that every panel has the same members whatever the working set."""
        width = max(1, self.working_bytes // (2 * self.sample_count * np.dtype(np.float64).itemsize) // PANEL) * PANEL
        for start in range(0, count, width):
            yield start, min(start + width, count)

    def _metric(self, metric: tuple | None) -> tuple[DualModels, F64Array]:
        """(the projector, the root weights (n, M)): the current metric's, or a fixed point's own held one."""
        return (self.models, self.root) if metric is None else metric

    def _image(self, coefficients: F64Array, model: int | Sequence[int], metric: tuple | None = None) -> F64Array:
        """Xp c (n x r) for c (p x r): the tiles' X_b c_b, weighted (the training mask, or W^1/2) and projected, in one
        ``model``'s metric or each column in its own of r models."""
        return self._in_metric(_times(self.gaussian.source, self._group_values(np.asarray(coefficients, dtype=np.float64))), model, metric)

    def _in_metric(self, image: Any, model: int | Sequence[int], metric: tuple | None = None) -> F64Array:
        """``_image`` from the plain X c."""
        models, root = self._metric(metric)
        xp = self.gaussian.array_module
        masked = xp.asarray(image) * xp.asarray(root[:, model].reshape(self.sample_count, -1))
        columns = np.array(np.broadcast_to(model, image.shape[1]), dtype=np.int64)
        return np.asarray(to_host(models.complement(masked, xp.asarray(columns))), dtype=np.float64)

    # what the fixed point reads of the design, by passes over the tiles

    def _sample_residuals(self, models: Sequence[int]) -> list[F64Array]:
        """y_P - Xp m at the current means of each of ``models``: one read of the store."""
        images = self._image(self.mean[:, models], models)
        self.gaussian.count.note(len(models), "residual")
        return [self.projected_targets[model] - image for model, image in zip(models, images.T, strict=True)]

    @part("curvature")
    def _inverse_form(self, right: F64Array, split: MemberSplit, omega: F64Array, noise: float, model: int, metric: tuple, tolerance: float) -> tuple[F64Array, float]:
        """T'R^-1 T and its relative error for member columns T, R = diag(1/v - omega) + Xp'Xp / sigma^2 (``band_solve.inverse_form``): the members given
        their groups' sums, and the groups' form over the samples. ``right`` = T is written over."""
        started = time.perf_counter()
        conditional = split.conditional_form(right)
        grouped = self.ties.gathered(split.weight, right)
        group_omega = np.zeros(self.ties.group_count)
        group_omega[self.ties.group] = omega
        models, root = metric
        source, xp = self.gaussian.source, self.gaussian.array_module
        strong, leases, spent = strong_records(split.group_precision, group_omega).size, [], [0.0]

        def asked(work: Any, *request: Any) -> Any:
            began = time.perf_counter()
            image = source.together(work, request)
            spent[0] += time.perf_counter() - began
            return image

        def said(solved: InverseForm) -> tuple[F64Array, float]:
            timing(
                "curvature_form", time.perf_counter() - started, strong=strong, columns=right.shape[1], rank=solved.rank, products=solved.products,
                error=solved.error, products_s=spent[0], wider=int(np.count_nonzero(split.group_precision < 0.0)), negative=solved.negative,
            )
            return conditional + solved.form, solved.error

        codes = self.card_codes(source)
        if codes is not None:
            # The solve's blocks stay on the card, beside the genotypes that the sweeps have there. Opening these is most of a product's time, so the solves that
            # have their turn go in step from their first products on.
            own = codes, self.card_covariates(codes), np.square(root[:, model]), noise
            with source.turn(on_card=True), contextlib.ExitStack() as solving:
                def onto(*parts: Any) -> Any:
                    columns = asked(card_columns, *own, grouped, *parts)
                    solving.enter_context(source.in_step())
                    return columns

                return said(inverse_form(
                    onto, lambda weights, people: asked(card_back_and_there, *own, weights, people), grouped, split.group_precision, group_omega, tolerance, xp, WHOLE,
                ))
        weight, scale = xp.asarray(root[:, model])[:, None], 1.0 / np.sqrt(noise)
        block_bytes = _FLOAT_BYTES * self.sample_count * (right.shape[1] + strong)
        if self._broker is not None:
            leases.append(self._broker.reserve(HOST, right.nbytes + len(_SOLVING_BLOCKS) * block_bytes, "the curvature solve's right side and working blocks"))

        def projected(values: Any) -> Any:
            return models.complement(values, xp.full(values.shape[1], model, dtype=xp.int64))

        def read(work: Any, request: tuple, columns: int) -> F64Array:
            """A times what ``work`` makes of ``request``: (I - H) W^1/2 of its image over sigma, on the host."""
            if self._broker is not None:
                leases.append(self._broker.reserve(HOST, _FLOAT_BYTES * self.sample_count * columns, "the curvature solve's blocks"))  # the one that this step keeps
            image = asked(work, *request)
            image *= weight
            return scale * np.asarray(to_host(projected(image)), dtype=np.float64)

        try:
            return said(inverse_form(
                lambda *parts: read(_weighed_columns, (grouped, *parts), right.shape[1] + strong),
                lambda weights, people: read(_back_and_there, (weights, scale * weight * projected(xp.asarray(people))), people.shape[1]),
                grouped, split.group_precision, group_omega, tolerance,
            ))
        finally:
            for lease in leases:
                lease.release()

    def _predictor(self, residual: F64Array, model: int) -> F64Array:
        """X m, but for a combination of the covariates, on the model's people from its state's ``residual`` y_P - Xp m: no read of
        the store, and free of the metric the state is in."""
        root = self.root[:, model]
        return np.divide(self.projected_targets[model] - residual, root, out=np.zeros_like(root), where=root > 0.0)

    # the sweeps

    @cached_property
    def _kernels(self) -> CudaPanelKernels | None:
        """The kernels of the sweeps on devices; None on the host, whose sweeps go by pieces."""
        xp = self.gaussian.array_module
        return None if xp is np else CudaPanelKernels(xp, self.prior.grid_size)

    @property
    def _checks_sweeps(self) -> bool:
        """Whether sweeps are held against dense columns: that is for a card's compiler and memory."""
        return self._kernels is not None and self._kernels.checking > 0

    @cached_property
    def pieces(self) -> Pieces:
        """The visiting order as pieces (``piece_sweeps``)."""
        return Pieces(self.member_blocks)

    @cached_property
    def _correlations(self) -> Callable[[int], np.ndarray]:
        """What gives each piece's correlations on the host. One card has them all, and they come from there one at a time."""
        source = self.gaussian.source
        codes = self.card_codes(source)
        return held_tables(source, self.pieces, self.ties.group).__getitem__ if codes is None else source.together(card_tables, codes)

    @cached_property
    def _spanned(self) -> F32Array:
        """Each member's part in the covariates (``linked_effects``), with its sign where the correlations have it. They come when the prior's search is over and take less
        than the states that it kept (``_KEPT_STATES``)."""
        source = self.gaussian.source
        parts = spanned_parts(source, self.gaussian.adjusted.directions)[self.ties.group]
        return parts if self.card_codes(source) is None else self.sign[:, None].astype(np.float32) * parts

    def weigh(self, component: "_Component", model: int, coefficients: F64Array, log_factor: float) -> "_Component":
        """``component``, a solution of ``model`` under the prior of these ``coefficients`` with all variances times exp(``log_factor``), with what its ELBO leaves out for its
        linked effects (``linked_effects``). Without it an average over variances leans on those that are too small: 90 percent intervals held 80 percent of the people.
        A yes/no trait's solutions go by their ELBO alone; what the term does there isn't measured yet."""
        def term() -> float:
            prior = replace(self.prior, log_variance_offset=self.prior.log_variance_offset + log_factor)
            variance, = self._law_moments(coefficients, component.omega, component.shift, ("variance",), prior)
            shares, table_of, spanned = np.minimum(variance * component.omega, DETERMINED), self._correlations, self._spanned
            with self.gaussian.source.apart():
                return float(linked_effects(table_of, self.pieces, shares, spanned, int(self.residual_dimension[model]), None, 0.5 / self.draw_count).term)

        if self.sites[model] is None:
            component.linked = once("linked effects", term, whole=True)
        return component

    def _part(self, requests: dict[int, MixtureHyperparameters]) -> Part:
        """The models of ``requests`` for their next sweep over pieces: as the last one left them, whichever models were beside them there, or as they stand here
        where it had another prior."""
        swept = self._swept
        goes_on = swept is not None and all(swept.requests.get(model) is own for model, own in requests.items())
        if not goes_on or requests.keys() != swept.requests.keys():
            self._fetch_moments()
        self._ended = None  # nobody looks beyond a sweep any more once the next begins, and its laws would stand beside the new ones
        if goes_on:
            return swept.sweeps.part(swept.rows.start + np.searchsorted(sorted(swept.requests), sorted(requests)))
        swept = None  # its laws go before the next ones are made
        return self._entering(requests)

    def _entering(self, requests: dict[int, MixtureHyperparameters]) -> Part:
        models, coefficients = sorted(requests), [requests[model].coefficients for model in sorted(requests)]
        densities = np.stack([class_log_density(self.prior, own) for own in coefficients])
        # A copy of nothing where they stand side by side, as a yes/no trait's only one does.
        place = slice(models[0], models[-1] + 1) if len(models) == models[-1] + 1 - models[0] else models
        return entering(
            self.pieces, masks=self.root[:, models].T, residuals=np.stack([self.residual[model] for model in models]),
            columns=self.gaussian.adjusted.columns, factors=[self.regressions[model][1] for model in models], classes=self.class_index, log_density=densities,
            grid=np.broadcast_to(self.prior.log_variance_grid, densities.shape), log_scale=np.column_stack([log_scale(self.prior, own) for own in coefficients]),
            squares=self.member_squares[:, place], mean=self.mean[:, place], shift=self.shift[:, place],
        )

    def card_codes(self, source: Any) -> Any:
        """The members' genotypes in pieces for the one card that ``source`` is on (``wide_sweeps.card_codes``), or None."""
        if self._codes is None:
            self._codes = card_codes(source, self.pieces, self.ties.group, self.sign)
        return self._codes

    def card_covariates(self, codes: Any) -> Any:
        """The models' covariates on the card of ``codes``."""
        if self._card_covariates is None:
            self._card_covariates = codes.covariates(self.gaussian.covariates)
        return self._card_covariates

    def card_part(self, codes: Any, requests: dict[int, MixtureHyperparameters]) -> Any:
        """The models of ``requests`` as they stand on the host, for their first sweep there."""
        models = sorted(requests)
        return entering_card(
            codes, self.pieces.turns, self.card_covariates(codes), weights=self.weights[:, models].T,
            residuals=np.stack([self.residual[model] for model in models]), squares=self.member_squares[:, models], log_scale=np.column_stack([log_scale(self.prior, requests[model].coefficients) for model in models]), mean=self.mean[:, models], noise=self.noise[models],
            log_density=np.stack([kind_log_density(self.prior, requests[model].coefficients) for model in models]),
            grid=np.tile(self.prior.log_variance_grid, (len(models), 1)),
        )

    def _sweeps(self, requests: dict[int, MixtureHyperparameters]) -> dict[int, tuple[float, float, float, float]]:
        """One sweep of each requested model (model -> its hyperparameters) on the store's codes, all of them in one
        pass over the blocks, on the device that holds each block's codes (``device_sweep.PanelSweeps``, which keeps the
        moments there from one request to the next of the same models: ``_fetch_moments``); each model's divergence sum_j
        KL(q_j || p_j), weighted variance sum_j ||x_j||^2 v_j, residual square and the sizes of the divergence's pieces.

        A model's sweep reads and moves only its own columns, residual, mask, sites and noise, whichever models share its launches,
        those of other fits among them (``_sweep_each``). The batched pass is one read of the store (``passes``) and one pass
        of each of its models (``model_passes``)."""
        models = sorted(requests)
        if (standing := arrived()) is not None:
            self._swept = self.gaussian.source.together(_standing, (self, requests, standing))
        # Models that are neither in the sweeps nor at a state are nowhere but here, and so are a device's moments before a solve's end.
        elif self._kernels is None and self._swept is not None and self._swept.goes_on(requests) and all(
            model in requests or at is not None for model, at in enumerate(self._at)
        ):
            pause()
        if self._swept is not None and isinstance(self._swept.sweeps, WideSweeps) and not self._swept.goes_on(requests):
            self._fetch_moments()  # here, not beside the others: it can ask for a read
        for model in models:
            self._exact.pop(model, None)
        squares, totals, self.single_rounding[models] = once("sweep", lambda: self.gaussian.source.together(_sweep_each, (self, requests)))
        self._ended = None
        # From here on the moments are the sweeps', wherever a stopped fit had put these models before.
        for model in models:
            self._behind.pop(model, None)
        # A model whose sweep is not finite is refused, and its check says nothing.
        if self._checks_sweeps and not isinstance(self._swept.sweeps, WideSweeps):
            self.gaussian.panels_checked[models] |= np.isfinite(totals).all(axis=1) & np.isfinite(squares)
        self.gaussian.count.note(len(models), "sweep")
        self.passes += 1
        self.model_passes[models] += 1
        return {
            model: (float(divergence), float(weighted_variance), float(square), float(sizes))
            for model, square, (divergence, weighted_variance, sizes) in zip(models, squares, totals)
        }

    def _sweep_layout(self, source: Any) -> SweepLayout:
        if self._layout is None:
            xp = self.gaussian.array_module
            self._layout = SweepLayout(
                xp, block_devices(source, xp), self.member_blocks, source.block_bounds, self.ties.group, self.sign, self.class_index, self._pieces,
                self.gaussian.covariates,
            )
        return self._layout

    def _fetch_moments(self) -> None:
        """The moments and residuals of the models swept on the devices, on the host: before anything there reads or moves
        them (a solve's end, a binary model's site update)."""
        if self._swept is not None:
            self._ended, self._swept = self._swept, None
            self._fetch(self._ended, sorted(self._ended.requests))

    def _fetch(self, swept: _Swept, models: list[int]) -> None:
        """Of ``models``, which stand side by side in ``swept``."""
        first = swept.rows.start + sorted(swept.requests).index(models[0])
        rows, wide = slice(first, first + len(models)), isinstance(swept.sweeps, WideSweeps)
        moments, totals = swept.sweeps.moments(self._kernels, rows) if wide else (swept.sweeps.moments(rows), None)
        for name, values in moments.items():
            getattr(self, name)[:, models] = values
        for model, values in zip(models, swept.sweeps.residuals(rows)):
            self.residual[model] = values
        if wide:
            self._renew({model: total for model, total in zip(models, totals) if all(np.isfinite(values).all() for values in (self.mean[:, model], self.residual[model]))})

    def _renew(self, totals: dict[int, F64Array]) -> None:
        """The exact residuals at the means that sweeps in single precision left, in place of those they carried, and each model's ``_exact`` sweep with
        its ELBO pieces' ``totals``. The two may differ by half single precision's digits, five times what the roundings of 300,000 moves add up to: a
        residual off by more is a kernel's or the card's fault (``_check_residuals``). One that isn't finite refuses its own model's sweep."""
        models = list(totals)
        if not models:
            return
        started = time.perf_counter()
        exact = self._sample_residuals(models)
        off = [
            float(np.linalg.norm(self.residual[model] - own) / max(np.linalg.norm(self.projected_targets[model]), np.linalg.norm(own)))
            for model, own in zip(models, exact, strict=True)
        ]
        timing("residual_check", time.perf_counter() - started, models=len(models), off=max(off))
        for model, own, apart in zip(models, exact, off, strict=True):
            if not apart <= np.sqrt(SINGLE):
                raise RuntimeError(
                    f"model {model}: the card's sweeps left a residual that is not that of their means (off by {apart:.3g} of the targets or of it). "
                    "Its kernels or the card are at fault: run tests/test_wide_sweeps_cuda.py there"
                )
            self.single_rounding[model] = 0.0
            divergence, weighted_variance, sizes = totals[model]
            self.residual[model], self._exact[model] = own, (float(divergence), float(weighted_variance), float(own @ own), float(sizes))

    def _in_single(self, model: int) -> bool:
        """Whether ``model``'s last sweep was in single precision. Another model's end may have brought its state to the host already."""
        return model in self._exact or self._swept is not None and isinstance(self._swept.sweeps, WideSweeps)

    def _exact_sweep(self, model: int) -> tuple[float, float, float, float]:
        """What ``model``'s last sweep, one in single precision, left: as ``_sweeps`` gives it, but in double."""
        if model not in self._exact:
            self._fetch_moments()
        return self._exact[model]

    def _check_residuals(self, models: Sequence[int], returned: bool = False) -> None:
        """After a device route's solves of ``models``, solved or refused, and on any route at the state a fit returns (``returned``):
        each residual the sweeps carried is y_P - Xp m at
        the means they left, by one pass of products no sweep kernel has a part in. Sweeps after an error in the carried
        residual solve for targets off by it, and their ELBO still rises, so no later sweep would tell. Rounding is far
        below half the digits of y_P, the bound here; a residual off by more, or not finite where the means are, is a
        kernel's or the card's fault, which no smaller step mends, so it ends the fit instead of refusing the trial.
        Means that are not finite are the sweeps' own refusal. A round whose every cold solve is skipped has no models."""
        if not models or not (returned or self._layout is not None and self._checks_sweeps):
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
            return value, (self.prior.grid_size + 1 + summands) * _EPSILON * (fit_term + sizes + float(self._bernoulli_size[model])) + float(self.single_rounding[model])
        noise = float(self.noise[model])
        residual_term = 0.5 * float(self.residual_dimension[model]) * float(np.log(2.0 * np.pi * noise))
        fit_term = (residual_square + weighted_variance) / (2.0 * noise)
        value = -residual_term - fit_term - divergence
        summands = 2 * self.prior.variant_count + int(self.training_counts[model])
        return value, (self.prior.grid_size + 1 + summands) * _EPSILON * (abs(residual_term) + fit_term + sizes) + float(self.single_rounding[model])

    @part("means")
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
        started, before, sweeps = time.perf_counter(), self.model_passes.copy(), dict.fromkeys(models, 0)

        def ended(model: int, outcome: str) -> None:
            del solves[model]
            seconds, passes, count = time.perf_counter() - started, int(self.model_passes[model] - before[model]), sweeps[model]
            log(f"mean-field solve: model {model} {outcome} after {count} sweeps in {seconds:.1f} s, {passes} passes")
            timing("mean_field_solve", seconds, model=model, outcome=outcome, sweeps=count, **({"per_sweep": seconds / count} if count else {}))

        solves = {model: self._solve_steps(model, hyperparameters[model], budget) for model, budget in zip(models, budgets)}
        swept: dict[int, Any] = {model: None for model in models}
        try:
            while solves:
                for model in list(solves):
                    try:
                        solves[model].send(swept.pop(model))
                    except StopIteration:
                        outcomes[model] = None
                        ended(model, "solved")
                    except (_PassBudget, FloatingPointError, ZeroDivisionError) as error:
                        outcomes[model] = error
                        ended(model, "stopped" if isinstance(error, _PassBudget) else "refused")
                if solves:
                    swept = self._sweeps({model: hyperparameters[model] for model in solves})
                    for model in swept:
                        sweeps[model] += 1
        finally:
            self._fetch_moments()
            self._ended = None
        self._check_residuals(models)
        return [outcomes[model] for model in models]

    @recorded
    @part("onward")
    def _onward(self, model: int, tolerance: float) -> float:
        """How much further the ELBO rises from where ``model``'s last sweep left it, its state moved there if that may be more than the ``tolerance``
        (``PieceSweeps.onward``). Panels, on several cards, don't look."""
        swept = self._swept or self._ended
        if swept is None:
            raise RuntimeError("a look beyond a sweep needs the sweep")
        if not isinstance(swept.sweeps, (PieceSweeps, WideSweeps)):
            return 0.0
        onward = swept.sweeps.onward(swept.rows.start + sorted(swept.requests).index(model), tolerance)
        if onward > 0.0 and swept is self._ended:
            self._fetch(swept, [model])
        return onward

    def _solve_steps(
        self, model: int, hyperparameters: MixtureHyperparameters, pass_budget: int | None,
    ) -> Generator[None, tuple[float, float, float, float], None]:
        """One model's solve: sweeps at the current noise, the noise moving to its stationary value between them, until the
        sweeps' measured remainder (the geometric extrapolation of the last two gains) plus the noise's pending gain is
        within the tolerance. A sweep after which the solve goes on gained more than its rounding or leaves a noise step worth
        more than the tolerance, and the ELBO is bounded, so the sweeps end. That says nothing about when: a solve is refused at its call's
        last sweep (``_solved``). The remainder is an estimate, no bound: on the way past a saddle the gains shrink before they
        grow again. So a solve ends only where a look beyond (``_onward``) finds no more than the tolerance either, and else goes on from there.

        Sweeps in single precision carry an ELBO that is off by a part of its own, which stays, and by a part that drifts. Where they settle, or
        seem to lose, the state is valued in double. If what they are off by has moved by more than a solve may leave since the last time, in this solve
        or the one before, they go on from the exact state, as long as its value has risen by more than the tolerance in this solve. So that ends
        too, whatever rounding does, and ``mean_move`` then counts what the sweeps could no longer tell, or lost.
        ``pass_budget`` caps the model's own passes (``model_passes``): ``_PassBudget`` where they are spent.

        A generator: it yields where it needs its model's next sweep and is sent the sweep's (divergence, weighted
        variance, residual square, sizes), so that one round's sweeps of several models can run as one."""
        lowest = float(np.max(log_scale(self.prior, hyperparameters.coefficients)) + self.prior.log_variance_grid[0])
        if not lowest <= np.log(np.finfo(np.float64).max):
            # Every node of some variant's prior overflows: the sweeps would go on for hours toward no fixed point.
            raise FloatingPointError(f"model {model}: no prior in double precision: a variant's smallest variance is exp({lowest:.4g})")
        tolerance = 0.5 / self.draw_count
        elbo: float | None = None
        gain: float | None = None
        previous_gain: float | None = None
        pending_noise: float | None = None
        settled: float | None = None  # the exact ELBO where sweeps in single precision last settled
        passes_at_entry = int(self.model_passes[model])
        ascent = SiteAscent(tolerance, rate=float(self.site_rate[model]))
        fitted: Any = None  # X m at the state whose sites move next
        # Where a binary model's solve began, until its first step has ended.
        entry = None if self.sites[model] is None else self._state(model)

        def base() -> tuple[_ModelState, Any, F64Array]:
            squares = self.member_squares[:, model].copy()
            if self._broker is not None:
                self._broker.reserve(HOST, squares.nbytes, "the column squares at a yes/no trait's step").release_with(squares)
            return self._state(model), fitted, squares

        def measured(swept: tuple[float, float, float, float]) -> tuple[float, float, float | None]:
            """The ELBO after a sweep, its rounding, and the noise that would be best now, whose gain is the model's ``noise_gain``."""
            _divergence, weighted_variance, residual_square, _sizes = swept
            if self.sites[model] is not None:
                # A binary model's noise is known (1); its sites' update is taken at the fixed point below.
                self.noise_gain[model] = 0.0
                return *self._elbo(model, *swept), None
            best = (residual_square + weighted_variance) / float(self.residual_dimension[model])
            self.noise_gain[model] = noise_gain(best, float(self.noise[model]), int(self.training_counts[model]), int(self.covariate_rank[model]))
            return *self._elbo(model, *swept), best

        def enough(value: float, remaining: float, rounding: float) -> bool:
            """Whether a solve may end, its exact ELBO at ``value`` with ``remaining`` still to gain."""
            if self.sites[model] is None:
                return remaining + float(self.noise_gain[model]) <= tolerance
            return ascent.enough(value, remaining, rounding, float(self._bernoulli_ceiling[model]))

        def resistance(earlier: tuple[_ModelState, Any, F64Array]) -> float:
            state, _fitted, squares = earlier

            def measured() -> float:
                before = state.moments
                moved = self.mean[:, model] - before.mean
                return float((before.shift - squares * (before.mean + 0.5 * moved)) @ moved)

            return once("resistance", measured)

        def back(earlier: tuple[_ModelState, Any, F64Array]) -> None:
            # What a device's sweeps hold belongs to the state that is given up.
            nonlocal fitted
            self._fetch_moments()
            state, fitted, _squares = earlier
            self._rewind(state, model)

        while True:
            if pass_budget is not None and int(self.model_passes[model]) - passes_at_entry >= pass_budget:
                raise _PassBudget()
            if int(self.model_passes[model]) >= int(self._last_pass[model]):
                raise FloatingPointError(f"model {model}: no fixed point in {int(self.model_passes[model]) - passes_at_entry} sweeps, all that this solve had")
            if pending_noise is not None:
                elbo = elbo + float(self.noise_gain[model]) if elbo is not None else None
                self.noise[model] = pending_noise
            swept = yield
            if not np.isfinite(swept[:3]).all():
                raise FloatingPointError(f"model {model}: a mean-field sweep is not finite")
            value, rounding, pending_noise = measured(swept)
            elbo_before, elbo = elbo, value
            gain = (value - elbo_before) if elbo_before is not None else None
            lost, single = max(-gain, 0.0) if gain is not None else 0.0, self._in_single(model)
            if lost > rounding and not single:
                raise FloatingPointError(f"model {model}: a mean-field sweep lowered the ELBO by {lost:.3g} nats: the bound's ascent is broken")
            if entry is not None and value - rounding > (ceiling := float(self._bernoulli_ceiling[model])):
                # The sites of another prior's solution bound nothing under this one, and no earlier step tells how far to go. The start's do.
                held = self.sites[model]
                assert held is not None
                log(f"mean-field solve: model {model} begins again from its start's sites: its first objective {value:.6g} is above any likelihood's {ceiling:.6g}")
                self._fetch_moments()
                self._rewind(entry, model)
                entry = elbo = gain = previous_gain = settled = None
                self._move_sites(model, BernoulliSites.start(held.labels, held.training))
                if self._is_there(model):
                    self.residual[model], = self._sample_residuals([model])
                self.reweights += 1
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
            apart = float(self.single_offset[model]) if single else 0.0  # what the sweeps' own ELBO is off by, as last measured
            if not (lost > rounding or enough(value - apart, remaining, rounding)):
                continue
            if single:
                told, (value, rounding, pending_noise) = value, measured(self._exact_sweep(model))
                elbo = self.elbo[model] = value
                unlike = max(abs(told - value - apart), lost, 0.0 if settled is None else settled - value)
                self.single_offset[model] = told - value
                if not enough(value, unlike, rounding) and (settled is None or value - settled > tolerance):
                    # The next sweep's sums begin anew at this state, so they aren't compared with its exact value.
                    settled, elbo, gain, previous_gain = value, None, None, None
                    continue
                self.mean_move[model] += 2.0 * unlike
                rounding += unlike
            onward = self._onward(model, tolerance)
            elbo = self.elbo[model] = value = value + onward
            if onward > tolerance:
                # The noise that waits is the best one of the state before.
                previous_gain, pending_noise = None, None
                if single:  # nor is the next sweep's ELBO compared with this one, which is exact
                    settled, elbo = value, None
                continue
            model_sites = self.sites[model]
            if model_sites is None:
                return
            # A binary model at its fixed point for these sites: the joint fixed point, or the next sites, at one read for the predictor variances.
            self._fetch_moments()
            center, spread, fitted = self._predictor_moments(model, self.mean[:, model], self.variance[:, model])
            following = ascent.advance(model_sites, value, rounding, (center, spread), remaining, base, back, resistance)
            entry = None
            if following is None:
                self.site_rate[model] = ascent.rate
                self.noise_gain[model] = ascent.pending - remaining
                self.elbo[model] = ascent.bound
                return
            self._reweight(model, following, fitted)
            elbo = ascent.start + (float(self.single_offset[model]) if single else 0.0)  # as the next sweep will tell it
            gain = previous_gain = settled = None

    def _sites(self, model: int) -> tuple[F64Array, F64Array, np.ndarray]:
        omega = self.member_squares[:, model] / float(self.noise[model])
        variance = self.variance[:, model]
        return omega, _beside(omega, variance), variance > 0.0

    def __call__(self, hyperparameters: Sequence[MixtureHyperparameters]) -> list[FixedPoint | None]:
        """Each model's fixed point (``_solved``).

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
        first = self.refreshes == 0
        with self.gaussian.source.in_step():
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
        solved = once("fixed points", lambda: self._solved_anew(hyperparameters, solving), owner=self)
        pause()
        return solved

    def _solved_anew(self, hyperparameters: Sequence[MixtureHyperparameters], solving: Sequence[int]) -> list[int]:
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

    def restore_best(self, fits: Sequence[OuterFit], tolerance: float) -> list[OuterFit]:
        """``fits`` with each model at the best place its search knows: one whose search ended more than ``tolerance`` nats below it is put
        back there, uncertified, and its refusal says so.

        - Its start, where the search ended with less evidence (``ended_at``). With every penalty weight at infinity nothing is penalized,
          and V is the ELBO: such a start needs no certificate to be compared.
        - Else its highest-ELBO refreshed state, where that is higher less the penalty at the weights the search ended at: a freer prior
          always reaches a higher ELBO, and the search may have refused it for that.

        The search is over with this: nothing goes back to a trial's state, and what follows runs beside what is held."""
        kept = list(fits)
        for model, (fit, start, best) in enumerate(zip(fits, self.start, self.best)):
            ended, weights = fit.hyperparameters, fit.hyperparameters.log_smoothing
            place, name = start, "its start"
            below = -np.inf if start is None else start[0].elbo - self.ended_at(model, fit, tolerance)
            if not below > tolerance and best is not None and not np.any((weights == np.inf) & (best[1].log_smoothing < np.inf)):
                place, name = best, "a state it had visited"
                below = self._less_penalty(best[0].elbo, weights, best[1].coefficients) - self._less_penalty(float(self.elbo[model]), weights, ended.coefficients)
            if not below > tolerance:
                continue
            self._restore_state(place[0], model)
            self.restored[model] = True
            kept[model] = replace(
                fit, hyperparameters=place[1], certified=False, fell=0.0,
                refusal=f"{fit.refusal + '; ' if fit.refusal else f'model {model}: '}its empirical Bayes ended {below:.4g} nats below {name}, and it is back there",
            )
            log(f"mean-field oracle: {kept[model].refusal}")
        nothing: list = [None] * self.model_count
        self.best, self._best_answered, self.start = list(nothing), list(nothing), list(nothing)
        self._held, self._at = list(nothing), list(nothing)
        return kept

    @part("fixed_point")
    def _fixed_point(self, model: int, hyperparameters: MixtureHyperparameters) -> FixedPoint:
        """Model ``model``'s state as the outer loop's fixed point, with its curvature in the hyperparameters x.

        By the envelope theorem d ELBO/dx = sum_j d log Z_j(x; omega_j, h_j)/dx at fixed (omega, h). Its curvature needs
        their response to x, with sigma^2 = (||r||^2 + sum_j ||x_j||^2 v_j) / n' solved again (``mean_field_curvature``)."""
        # The fixed point's restore point is its model's state, and its curvature reads those same arrays.
        state = self._state(model)
        noise = float(self.noise[model])
        omega = in_shared(self.member_squares[:, model] / noise)
        # The metric this fixed point was solved in, held: a later trial may move a binary model's sites.
        metric = (self.models, self.root)
        # A binary model's noise is known. Its sites' own response is left out of the curvature (the outer loop accepts its
        # steps on the objective itself), so B is that of fixed sites, not of the sites profiled out, and the certificate's
        # log-determinant and decrement read it. Against central differences of the profiled gradient on the binary CPU
        # fixtures B differs by 0.05-0.2% and 1/2 log|B + S| by at most 0.02 nats at genetic scale 0.5, below the 1% by which a
        # quantitative fixture's B, whose response is exact, differs from its own differences [sim].
        known_noise = self.sites[model] is not None
        split = cache(lambda: MemberSplit(self.ties, _beside(omega, state.moments.variance)))

        def norm(direction: F64Array) -> float:
            values, variance = np.asarray(direction, dtype=np.float64), state.moments.variance
            live = variance > 0.0
            if np.any((values != 0.0) & ~live):
                return np.inf
            return float(np.sum(np.square(values[live]) / variance[live]))

        def curvature(moves: CavityMoves, count: int, relative_tolerance: float) -> tuple[F64Array, float]:
            def solved() -> tuple[F64Array, float]:
                moments = state.moments
                # On the host its solve holds its columns for every record, more than anything else in the fit, so one fit at a time has one and
                # asks for the room where it takes it. Beside a card as many fits as have room prepare theirs, and as many as have room there solve.
                source, columns = self.gaussian.source, min(count, RANK + self.prior.scale_size) + 1
                on_card = self.card_codes(source) is not None

                def room(nbytes: int) -> contextlib.AbstractContextManager[Any]:
                    held = on_card or self._broker is None  # beside a card its turn has them
                    return contextlib.nullcontext() if held else self._broker.reserve(HOST, nbytes, "a curvature's columns while they are formed")

                with source.turn(turn_bytes(self.prior.variant_count, columns) if on_card else 0):
                    noise_response = None if known_noise else (
                        float(self.residual_dimension[model]), *self._higher_moments(hyperparameters.coefficients, omega, moments.shift),
                    )
                    return mean_field_curvature(
                        moves, count, omega, (moments.mean, moments.variance, moments.shift), noise_response,
                        lambda right: self._inverse_form(right, split(), omega, noise, model, metric, relative_tolerance), room,
                    )

            try:
                answer = once("curvature", solved)
            except MemoryError as error:
                # The memory that is free never chooses between two results, so this refuses no trial.
                raise TooLittleMemory(f"{error}. What would fit: a machine with more memory; finished traits are kept") from error
            except np.linalg.LinAlgError as error:
                reason = f"the curvature has no solution at q's sites: {error}"
                tell(self, "_unanswered", model, state.version, reason)
                raise NoResponse(reason) from error
            tell(self, "_responds", model, state.version)
            return answer

        home = (self.prior.coefficient_map @ hyperparameters.coefficients)[self.prior.density_size :]
        cavity = Cavity(precision=omega, shift=state.moments.shift, home=home)
        offset = float(self.elbo[model]) - _data_value(self.prior, hyperparameters.coefficients, cavity, self.working_bytes)

        @recorded
        def ratio(moves: F64Array, image: Callable[[], F64Array]) -> float:
            alone = float(omega @ np.square(moves))
            return float(np.sum(np.square(image()))) / noise / alone - 1.0 if alone > 0.0 else 0.0

        own = ratio(state.moments.mean, lambda: self.projected_targets[model] - state.moments.residual)

        asked: tuple[F64Array, float] | None = None

        def coupling(means: F64Array | None) -> float:
            """One product, and none where ``means`` are those asked about last, to half of double precision of their move."""
            nonlocal asked
            if means is None:
                return own
            move = means - state.moments.mean
            if asked is None or not np.linalg.norm(means - asked[0]) <= np.sqrt(_EPSILON) * np.linalg.norm(move):
                self.gaussian.count.note(1, "coupling")
                tell(self, "_passed", model)
                asked = means, ratio(move, lambda: self._image(move[:, None], model, metric))
            return asked[1]

        def restore() -> None:
            # The outer loop restores its accepted point before every trial, including after a trial which returned
            # a fixed point but lost the evidence test. Its arrays and its held record belong together: retaining
            # the later trial's record made the accepted point pay another carried and cold solve when asked again
            # unchanged, or while another model moved. Only this point's restore installs the record; restoring a
            # raw candidate or the best-ELBO snapshot does not claim a fixed point was returned for it.
            nonlocal asked
            asked = None  # a fit that goes on after a stop doesn't have it
            self._restore_state(state, model)
            self._held[model] = (hyperparameters, state, point)

        held_value = float(self.elbo[model]) - offset

        def rise(other: MixtureHyperparameters) -> float:
            """How far E is expected to stand at ``other`` above this fixed point, its noise and a binary model's sites held: ``coupling``'s product, no solve.

            With the cavities held every effect moves alone, its mean by D_j, and sum_j log Z_j by F. The data see the moves together: with O the part
            of Xp'Xp / sigma^2 off its diagonal and o = D'OD, E at the moved laws stands F - o / 2 higher, solved there no lower. Where o > 0 the effects give way: of
            quadratics of precision 1 / v_j the best share of the moves loses o a / 2 (a + o), a = sum_j D_j^2 / v_j."""

            @recorded
            def expected() -> float:
                with np.errstate(over="ignore", invalid="ignore"):
                    moved = tilted_moments(self.prior, other, cavity, self.working_bytes)
                    move = moved.mean - state.moments.mean
                    together = coupling(moved.mean) * float(omega @ np.square(move))
                    alone = float(np.sum(np.divide(np.square(move), moved.variance, out=np.zeros_like(move), where=moved.variance > 0.0)))
                    gives = alone / (alone + together) if together > 0.0 else 1.0
                    return float(np.sum(moved.log_normalizer)) - held_value - 0.5 * together * gives

            return expected()

        point = FixedPoint(
            cavity=cavity, curvature=curvature, mean=state.moments.mean, precision_norm=norm, effective_effects=float(self.effective[model]),
            restore=restore, evidence_offset=offset, rise=rise, coupling=coupling,
        )
        self._held[model], self._at[model] = (hyperparameters, state, point), state
        return point

    def binary_component(self, model: int, means: F64Array, variances: F64Array, spread: F64Array) -> BinaryComponent:
        """A binary model's ``BinaryComponent`` in this oracle's metric at these ``means`` and ``variances`` of its members and, beside them, a variance
        ``spread`` of the weighted predictor: one read of the store, the predictor variances'."""
        model_sites = self.sites[model]
        assert model_sites is not None
        covariates, weights = np.asarray(to_host(self.gaussian.covariates), dtype=np.float64), self.weights[:, model].copy()
        factor = np.asarray(to_host(self.models.covariate_factor[model]), dtype=np.float64)
        covariance = factor @ factor.T
        mean, variance, fitted = self._predictor_moments(model, means, variances)
        rows, genetic = self.training[:, model] > 0.0, np.asarray(to_host(fitted), dtype=np.float64)
        anchor = covariance @ (covariates.T @ model_sites.pull)
        return BinaryComponent(
            alpha=anchor - covariance @ (covariates.T @ (weights * genetic)), anchor=anchor, weights=weights, covariance=covariance,
            predictor_mean=mean[rows], predictor_variance=variance[rows] + spread[rows] / weights[rows],
            covariate_variance=np.square(covariates[rows] @ factor).sum(axis=1), labels=model_sites.labels[rows],
            genetic=genetic,
        )

    def covariate_coefficients(self, model: int, mean: F64Array | None = None) -> F64Array:
        """alpha = (C'WC)^+ C'W (y - X m) for the scoring model, m this fixed point's mean, or ``mean``: the mixture's. W counts the
        trait's own training rows; a binary model's is its metric diag(omega), and y its working response z. It takes a read of the store."""
        xp = self.gaussian.array_module
        covariates = self.weights[:, model:model + 1] * np.asarray(to_host(self.gaussian.covariates), dtype=np.float64)
        grouped = self._group_values(self.mean[:, model] if mean is None else np.asarray(mean, dtype=np.float64))
        fitted = np.asarray(to_host(_times(self.gaussian.source, grouped[:, None])), dtype=np.float64)[:, 0]
        right = covariates.T @ self.targets[:, model] - covariates.T @ fitted
        return np.asarray(to_host(self.models.covariate_solve(xp.asarray(right[:, None]), xp.asarray([model]))), dtype=np.float64)[:, 0]


def state_digest(parts: Sequence[F64Array]) -> np.ndarray:
    """SHA-256 over the returned state's arrays, in order (each one's dtype, shape and bytes), as 32 uint8: what the
    certificate is bound to, so a reader can check that the diagnostics it holds are the ones of the model it scores."""
    digest = hashlib.sha256()
    for part in parts:
        array = np.atleast_1d(np.asarray(part))
        digest.update(f"{np.dtype(np.float64).str}{array.shape}".encode())
        # A row at a time: the solutions' laws are as long as the records, and there can be many.
        for row in array if array.ndim > 1 else (array,):
            digest.update(np.ascontiguousarray(row, dtype=np.float64))
    return np.frombuffer(digest.digest(), dtype=np.uint8).copy()


def _timed(search: Callable[..., Any], prior: ScaleMixturePrior, starts: Sequence[Any], oracle: Callable, *given: Any) -> Any:
    """``search`` from ``starts`` on ``oracle``, its rounds and its whole timed in the progress log (``phase_timer.TimedOracle``:
    each round's solve and the rest, written as the search runs); what it finds is the unwrapped oracle's."""
    timed = TimedOracle(oracle)
    try:
        return search(prior, starts, timed, *given)
    finally:
        timed.close()


def _timed_hyperparameters(
    prior: ScaleMixturePrior, starts: Sequence[MixtureHyperparameters], oracle: Callable, working_bytes: int, tolerance: float, passes: Sequence[int | None],
    courses: Sequence[Course],
) -> list:
    """``fit_hyperparameters``, timed."""
    return _timed(fit_hyperparameters, prior, starts, oracle, working_bytes, tolerance, courses, passes)


def _with_courses(search: Callable[..., Any], courses: Sequence[Course], tell: Callable[[Sequence[Course]], None], *given: Any) -> Any:
    """``search(*given, courses)``, which writes into ``courses`` as it goes. ``tell`` hears what they hold at its end, also where it raises: in another
    process they are copies."""
    try:
        return search(*given, courses)
    finally:
        tell(courses)


def _ended_fits(oracle: "_FullDataMeanField", tolerance: float, reason: str = "") -> list[OuterFit]:
    """Each model's empirical Bayes where the outer loop raised after an allowance ended it (``EB_PASSES``), or raised
    ``NoCertifiedProgress`` in a fit from the prior: a model can be left at a state where the loop has no certified
    step and raises (``prior_curvature.NoCertifiedProgress``: B + S indefinite after a walk outside every basin), which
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


def learned_shift(
    *, gaussian: DualGaussian, statistics: GenotypeSufficientStatistics, offsets: F64Array, column: F64Array, spread: float, start_noise: float,
    highest: float, draw_count: int, working_bytes: int, seed: int, sites: BernoulliSites | None,
    group: tuple[GenotypeSufficientStatistics, Callable[[PriorRecords, F64Array], tuple[PriorRecords, F64Array]]] | None = None,
) -> float:
    """One trait's coefficient of an effect's log prior variance on ``column``, over what ``offsets`` say of it: the most probable one with one
    variance for every effect and the coefficient's own prior N(0, ``spread``^2) (``prior_search.fit_shift``).

    The full search can give effects another variance by ``column`` only by releasing a penalty weight, a step it often has no certified evidence
    for, and in strong LD the densities learned first then hold effects of the wrong records. A number of the start needs no weight released: the
    empirical Bayes starts from it, and what the annotations and classes learn is over it. With one variance for every effect the classes are one.

    ``statistics``, ``offsets`` and ``column`` are of the trait's own people and records. ``group``: the statistics of the group whose reads it shares, and
    what carries the trait's records and offsets over to that group's records and scale; without it the trait's are the group's."""
    tolerance = 0.5 / draw_count
    offsets = offsets - offsets.max()
    with gaussian.source.apart():
        nodes, floor, top = stage0_lattice(statistics, 0, start_noise, offsets, tolerance, highest, int(gaussian.training_counts[0]))
    moment, = moment_starts(statistics, offsets, gaussian.training_counts)
    if sites is not None:
        moment = moments_on_log_odds(moment, sites)
    records = prior_records(np.zeros(offsets.shape[0], dtype=np.int64), column[:, None])
    if group is not None:
        statistics, (records, offsets) = group[0], group[1](records, offsets)
    prior = prior_over(
        records, log_variance_offset=offsets, annotation_groups=(AnnotationGroup(columns=np.zeros(1, dtype=np.int64), penalty=np.zeros((1, 1))),),
        nodes=nodes, floor=floor, top=top,
    )
    oracle = _FullDataMeanField(gaussian, statistics, prior, draw_count, working_bytes, seed, np.array([moment.noise]), sites=[sites])
    oracle.pass_allowance = np.array([EB_PASSES])
    try:
        with device_scope(gaussian.array_module), gaussian.source.apart():
            shift, = gaussian.source.elsewhere(_timed, fit_shift, prior, [moment.mean_variance], oracle, working_bytes, tolerance, spread)
        return shift
    finally:
        # The fit's oracle forms its own.
        oracle._panel_grams.clear()


def fit_full_data(**problem: Any) -> FullDataFit:
    """``fit_empirical_bayes`` and every model's mode search."""
    return fit_empirical_bayes(**problem).search(range(problem["gaussian"].model_count))


def fit_empirical_bayes(
    *, gaussian: DualGaussian, statistics: GenotypeSufficientStatistics, prior: ScaleMixturePrior, draw_count: int, working_bytes: int, seed: int,
    sites: Sequence[BernoulliSites | None] | None = None,
    starts: Sequence[MixtureHyperparameters] | None = None,
    start_noise: F64Array | None = None,
    start_mean: F64Array | None = None,
    mode_orders: int | None = None,
    orders_beside: int = 1,
    courses: Sequence[Course] = (),
    own: tuple[GenotypeSufficientStatistics, OwnPlaces] | None = None,
    folder: Path | None = None,
) -> EmpiricalBayesFit:
    """The prior of each model of ``gaussian``, learned from ``prior`` on (see the module docstring). ``seed`` draws the
    orders of the mode search.

    - ``sites``: each binary model's starting sites (``binary_likelihood``), None for a quantitative model. ``gaussian`` is
      already in their metric, and ``statistics`` are those of the start's equal-weight problem (``BernoulliSites.start``).
    - ``starts``, ``start_noise``, ``start_mean``: continue an earlier fit (``EmpiricalBayesFit.continuation``) from its
      hyperparameters carried to this prior, in place of the nested search.
    - ``mode_orders``, ``orders_beside``: how many orders a yes/no model's mode search tries and how many of them at a time (``_mode_mixture``).
    - ``own``: the statistics of the models' own people and covariates, and their records' places and offsets, where ``statistics`` and ``prior`` are over the
      records of a group they share their reads with. The moments (``moment_starts``) come from these.
    - ``folder``: where the solutions' laws lie (``_filed``).

    Every search ends at the best place it knows (``restore_best``), and what follows starts there. The certificate describes the returned
    state: where that isn't the one the outer loop ended at, the loop's terms are withheld (NaN) and its outer criterion is unmet. A fit from the prior whose outer
    loop makes no certified progress returns its best states too, uncertified (``_ended_fits``); a continuation raises, for
    its caller to decide (``stage2_wiring``)."""
    continued = starts is not None
    # The empirical Bayes' passes over the variants run on the Gaussian's device (``tilted_laws.device_scope``).
    device = gaussian.array_module
    # EB starts where each trait's genetic variance fits inside its phenotypic variance: the first mean
    # solve's iterations grow with the prior signal per sample, which a start at the lattice centre puts far past it.
    own_statistics, places = (statistics, None) if own is None else own
    if own_statistics.score.shape[1] != gaussian.model_count:
        raise ValueError("Stage 0's targets must be the models, in order")
    moments = moment_starts(own_statistics, prior.log_variance_offset if places is None else places.offsets, gaussian.training_counts)
    model_sites = list(sites) if sites is not None else [None] * gaussian.model_count
    binary = np.array([entry is not None for entry in model_sites])
    # The models whose posterior is sampled at their prior (``posterior_chains``); the others' solutions are averaged.
    sampling = ~binary & (device is np)
    moments = [moment if entry is None else moments_on_log_odds(moment, entry) for moment, entry in zip(moments, model_sites)]
    # Each model's sweeps left for its empirical Bayes over this fit's stages (``EB_PASSES``), and whether a stage spent
    # them.
    allowance = np.full(gaussian.model_count, EB_PASSES, dtype=np.int64)
    allowance_spent = np.zeros(gaussian.model_count, dtype=bool)
    # Each model's course, the continued fit's first; that fit may be the one kept, so its own stays as it is.
    courses = deepcopy(list(courses)) or [Course() for _model in range(gaussian.model_count)]

    def heard(told: Sequence[Course]) -> None:
        for own, course in zip(courses, told, strict=True):
            vars(own).update(vars(course))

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
        oracle = _FullDataMeanField(gaussian, statistics, model_prior, draw_count, working_bytes, seed, noise, **extra)
        oracle.pass_allowance = allowance.copy()
        return oracle

    def charge(oracle: Any) -> None:
        allowance[:] = np.maximum(allowance - np.asarray(getattr(oracle, "model_passes", 0), dtype=np.int64), 0)
        allowance_spent[:] |= np.asarray(getattr(oracle, "allowance_spent", False), dtype=bool)

    def one_variance(model_prior: ScaleMixturePrior) -> tuple[Any, list[MixtureHyperparameters]]:
        """The oracle at each model's one log-normal, and that (``fit_place``): what a trait's fitted prior is averaged
        with. It asks for no response, so nothing is factored."""
        oracle = oracle_on(model_prior, noise, None, model_sites)
        try:
            with device_scope(device), gaussian.source.apart():
                variances = [moment.mean_variance for moment in moments]
                return oracle, once(
                    "one variance",
                    lambda: gaussian.source.elsewhere(_timed, fit_place, model_prior, variances, oracle, working_bytes, 0.5 / draw_count), owner=oracle,
                )
        finally:
            charge(oracle)
            # The next stage's oracle forms its own.
            oracle._panel_grams.clear()

    def solve(
        model_prior: ScaleMixturePrior, starts: list[MixtureHyperparameters], noise: F64Array, start_mean: F64Array | None,
        start_sites: Sequence[BernoulliSites | None],
    ):
        oracle = oracle_on(model_prior, noise, start_mean, start_sites)
        try:
            # What follows starts from the oracle's arrays, and a course is written as the loop goes.
            fits, courses[:] = once("stage", lambda: (searched(oracle, model_prior, starts), courses), owner=oracle, keeps=True)
            return oracle, fits
        finally:
            charge(oracle)

    def searched(oracle: Any, model_prior: ScaleMixturePrior, starts: list[MixtureHyperparameters]) -> list[OuterFit]:
        try:
            with device_scope(device), gaussian.source.apart():
                fits = gaussian.source.elsewhere(
                    _with_courses, _timed_hyperparameters, courses, heard, model_prior, starts, oracle, working_bytes, 0.5 / draw_count,
                    [SAMPLED_PASSES if sampled else None for sampled in sampling],
                )
                return ended(model_prior, oracle.restore_best(fits, 0.5 / draw_count))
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
                return ended(model_prior, oracle.restore_best(_ended_fits(oracle, 0.5 / draw_count, reason), 0.5 / draw_count))
            # The oracle's refusals say why it had no fixed point; they belong with the failure.
            raise FloatingPointError(f"{error}; mean_field refusals: {oracle.refusals}") from error

    # A binary model's noise is known: 1 in its whitened coordinates.
    noise = np.where(binary, 1.0, [moment.noise for moment in moments])
    if starts is not None:
        continued_noise = noise if start_noise is None else np.where(binary, 1.0, np.asarray(start_noise, dtype=np.float64))
        fixed_points, fits = solve(prior, list(starts), continued_noise, None if start_mean is None else np.asarray(start_mean, dtype=np.float64).copy(),
                                   model_sites)
    else:
        # Nested empirical Bayes: the class densities first, from a start of their own. From the best one variance for every effect they can
        # be refused their first step, or stop at once where that one is none.
        base = without_annotations(prior) if prior.annotation_groups else prior
        own = [initial_hyperparameters(base, moment.mean_variance) for moment in moments]
        fixed_points, fits = solve(base, own, noise, None, model_sites)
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
    # The search's oracles sweep in other orders, over other panels.
    fixed_points._panel_grams.clear()
    for model, (course, fit) in enumerate(zip(courses, fits)):
        course.fell = max(course.fell, fit.fell)
        refusals.extend(f"model {model}: {note}" for note in course.open)
    unresolved = allowance_spent.astype(np.int64)
    certified = np.array([fit.certified for fit in fits], dtype=bool) & (unresolved == 0)

    fixed_points._check_residuals(range(gaussian.model_count), returned=True)

    def search(models: Sequence[int]) -> FullDataFit:
        started, read = time.perf_counter(), gaussian.count.passes
        posteriors: list[Posterior | None] = [None] * gaussian.model_count
        averaged, measured, without = [model for model in models if not sampling[model]], [model for model in models if sampling[model]], []
        for model in measured:
            draws = _filed((prior.variant_count, draw_count), np.float32, folder)
            posteriors[model] = once("posterior", lambda: sample_posterior(fixed_points, model, hyperparameters[model], draws, seed, places), keeps=True)
        sampled, before, read = time.perf_counter(), read, gaussian.count.passes
        timing("posterior_chains", sampled - started, models=len(measured), reads=read - before, reads_before=before)
        mixture = _mode_mixture(
            fixed_points, gaussian, statistics, prior, draw_count, working_bytes, seed, hyperparameters, moments,
            orders=MODE_ORDERS if mode_orders is None else mode_orders, models=averaged, beside=orders_beside, folder=folder,
        )
        searched, before, read = time.perf_counter(), read, gaussian.count.passes
        timing("mode_search", searched - sampled, models=len(averaged), reads=read - before, reads_before=before)
        if averaged:
            # The place of one variance has the sweeps of a fit of its own.
            allowance[:], allowance_spent[:] = EB_PASSES, False
            peaks = [_Peak("fitted", hyperparameters, [average.priors[0].held for average in mixture.averages], fixed_points.sites)]
            try:
                place, laws = one_variance(prior)
            except FloatingPointError as error:
                without = [f"model {model}: the average over its priors is without one variance for every effect: {error}" for model in averaged]
            else:
                def alone(model: int) -> _Held:
                    return _Held(once("component", lambda: _Component.of(place, fixed_points, model), whole=True), 1, folder)

                peaks.append(_Peak("one variance", laws, [alone(model) for model in range(gaussian.model_count)], place.sites))
                del place
            mixture = _average_priors(fixed_points, statistics, seed, mixture, averaged, peaks, places)
            timing("prior_average", time.perf_counter() - searched, models=len(averaged), reads=gaussian.count.passes - read)
        for model in range(gaussian.model_count):
            if model not in posteriors:
                posteriors[model] = _drawn_posterior(
                    prior, hyperparameters[model], mixture.averages[model], mixture.mean[:, model], float(mixture.noise[model]), draw_count, seed, places, working_bytes, folder,
                )
        return _searched_fit(
            gaussian, fixed_points, fits, hyperparameters, courses, unresolved, (*refusals, *without, *mixture.refusals),
            mixture, [posteriors[model] for model in range(gaussian.model_count)], draw_count, working_bytes,
        )

    return EmpiricalBayesFit(
        hyperparameters=hyperparameters, noise=np.asarray(fixed_points.noise, dtype=np.float64).copy(), mean=fixed_points.mean.copy(),
        cavity_precision=fixed_points.member_squares / fixed_points.noise[None, :], cavity_shift=fixed_points.shift.copy(),
        certified=certified, courses=tuple(courses), search=search,
    )


def _searched_fit(
    gaussian: DualGaussian, fixed_points: Any, fits: Sequence[OuterFit], hyperparameters: tuple[MixtureHyperparameters, ...],
    courses: Sequence[Course], unresolved: I64Array, refusals: tuple[str, ...], mixture: "_Mixture", posteriors: Sequence[Posterior], draw_count: int, working_bytes: int,
) -> FullDataFit:
    """The fit of the empirical Bayes ``fits`` at ``fixed_points`` with its models' ``posteriors``; ``mixture`` is the average of those that no chains sampled."""
    mean, noise = np.column_stack([posterior.mean for posterior in posteriors]), np.array([posterior.noise for posterior in posteriors])
    chains_error = np.array([posterior.error for posterior in posteriors])
    blocks = fixed_points.prior.smoothing_blocks
    infinite = [{block.name for block, weight in zip(blocks, fitted.log_smoothing) if weight == np.inf} for fitted in hyperparameters]
    untried = [sorted(names - course.tried) for names, course in zip(infinite, courses)]
    model_count = gaussian.model_count
    unresolved = unresolved + mixture.unresolved
    settled = np.array([fit.certified for fit in fits], dtype=bool) & (unresolved == 0)
    covariate_coefficients = np.column_stack([fixed_points.covariate_coefficients(model, mean[:, model]) for model in range(model_count)])
    withheld = np.where(fixed_points.restored, np.nan, 1.0)
    digests = np.stack([
        state_digest(
            [mean[:, model], hyperparameters[model].coefficients, np.atleast_1d(hyperparameters[model].log_smoothing),
             np.array([float(noise[model])]), covariate_coefficients[:, model], posteriors[model].variance, posteriors[model].draws]
        )
        for model in range(model_count)
    ])
    return FullDataFit(
        gaussian=gaussian,
        prior=fixed_points.prior,
        member_mean=mean,
        binary_components=mixture.binaries,
        posteriors=tuple(posteriors),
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
            refusals=refusals,
            outer_history=tuple(fit.history for fit in fits),
            refreshes=fixed_points.refreshes,
            passes=fixed_points.passes,
            prior_settled=settled,
            outer_criterion_met=settled & np.array([not names for names in untried]),
            sampled=~np.isnan(chains_error),
            chains_error=chains_error,
            restored_best=fixed_points.restored,
            budget_unresolved=unresolved,
            mixture_components=mixture.counts,
            best_other=np.array([average.best_other for average in mixture.averages]),
            state_digest=digests,
            open_stages=np.array([len(course.open) for course in courses], dtype=np.int64),
            penalty_weights=np.full(model_count, len(blocks), dtype=np.int64),
            never_tried=np.array([len(names) for names in untried], dtype=np.int64),
            untried_weights=np.array([", ".join(names) for names in untried]),
            refused_releases=np.array([len(names & course.refused) for names, course in zip(infinite, courses)], dtype=np.int64),
            fell=np.array([course.fell for course in courses], dtype=np.float64),
            **law_terms([None] * model_count),
        ),
    )


def _ridge_mean(
    gaussian: DualGaussian, statistics: GenotypeSufficientStatistics, prior: ScaleMixturePrior, moments: Sequence[MomentStart], noise: F64Array, draw_count: int,
) -> F64Array:
    """The members' posterior means under the prior's Gaussian member, beta_j ~ N(0, v u_j) with v ``moment_starts``' mean variance: one column of conjugate
    gradients per model, D Xt' (I + Xt D Xt')^-1 y, off by at most 1 / sqrt(``draw_count``) in the posterior precision's norm. Tied members split their
    group's mean by their prior variances. ``noise``: each model's noise variance."""
    ties = statistics.ties
    offsets = np.exp(np.asarray(prior.log_variance_offset, dtype=np.float64))
    variances = np.array([float(moment.mean_variance) for moment in moments])
    precision = 1.0 / (offsets[:, None] * variances[None, :])
    shift = np.zeros_like(precision)
    xp, columns = gaussian.array_module, len(moments)
    group_variance = xp.asarray(1.0 / group_sites(ties, precision, shift)[0])
    models = DualModels(gaussian.sample_weights / xp.asarray(noise, dtype=xp.float64)[None, :], group_variance, gaussian.covariates, xp)
    right = mean_right_hand_side(models, gaussian.targets, 0.0)
    dual, _norms = certified_block_cg(gaussian.source, models, right, xp.arange(columns), xp.full(columns, np.sqrt(1.0 / draw_count)), gaussian.count, "ridge")
    left = models.sample_to_design(dual, xp.arange(columns))
    group_mean = to_host(group_variance) * _transposed_times(gaussian.source, left)
    gaussian.count.note(columns, "ridge-mean")
    mean, _variance = member_moments(ties, precision, shift, group_mean, np.zeros_like(group_mean))
    return mean


MODE_ORDERS = 16
"""The random member orders a mode search tries beside the main fixed point and the ridge start. With weights per place, the r2 of 240 small simulated
problems was .0010 (standard error .0003) below that of 64 orders with 8, and .0004 (.0002) with 16; on the solutions of one trait of 100,000 people and
100,000 records it was .442 with 8, .447 with 16 and .450 with 64, and .425 with 64 and one weight for a whole solution."""


@dataclass(frozen=True)
class _Mixture:
    """``_mode_mixture``'s result: the weighted mean (members x models), per model its noise variance, its ``BinaryComponent`` (None for a quantitative one), its count of
    components, the largest mean move and noise gain over its components (each at
    its own fixed point), how many of its solves ended at their budget and what they leave to be said, its number of effects the data determine,
    and its ``_Average``."""

    mean: F64Array
    noise: F64Array
    binaries: tuple[BinaryComponent | None, ...]
    counts: I64Array
    mean_move: F64Array
    noise_gain: F64Array
    unresolved: I64Array
    refusals: tuple[str, ...]
    effective: F64Array
    averages: tuple[_Average, ...]


@dataclass
class _Component(Apart):
    """One solution of a mode search, a model's column of an oracle at its fixed point: each member's law by its shift and omega, its ``image`` Xp m in the main fixed point's
    metric, its ELBO and the number of effects its data determine there; and what its ELBO leaves out for its ``linked`` effects, once it is weighed against solutions under
    other priors (``_FullDataMeanField.weigh``).

    A law is held in single precision, which rounds a shift h and an omega by at most 6e-8 of themselves. With z = h sqrt(v), v the variance at the widest node, that moves
    a mean by about 6e-8 z (1 + z^2) of its standard deviation, 6e-5 at z = 10; far above, the widest node has all the weight and 6e-8 z remains."""

    shift: F32Array
    omega: F32Array
    image: F64Array
    elbo: float
    mean_move: float
    noise_gain: float
    noise: float
    effective: float
    linked: float = 0.0

    @property
    def evidence(self) -> float:
        return self.elbo + self.linked

    def apart(self, other: "_Component | F64Array") -> float:
        """How far it is from ``other`` or a state with that image, ||Xp d||^2 / sigma^2 at the main fixed point's noise."""
        return float(np.sum(np.square(self.image - (other.image if isinstance(other, _Component) else other)))) / self.noise

    @classmethod
    def of(cls, oracle: "_FullDataMeanField", main: "_FullDataMeanField", model: int) -> "_Component":
        noise = float(oracle.noise[model])
        return cls(
            shift=oracle.shift[:, model].astype(np.float32), omega=(oracle.member_squares[:, model] / noise).astype(np.float32),
            image=main._in_metric(oracle._predictor(oracle.residual[model], model)[:, None], [model])[:, 0], elbo=float(oracle.elbo[model]), mean_move=float(oracle.mean_move[model]),
            noise_gain=float(oracle.noise_gain[model]), noise=float(main.noise[model]), effective=float(oracle.effective[model]),
        )

    def aside(self, folder: Path | None) -> None:
        """Its arrays in files of their own (``_filed``), for as long as it waits."""
        self.shift, self.omega, self.image = (
            _stacked((1, values.shape[0]), [values], values.dtype, folder)[0] for values in (self.shift, self.omega, self.image)
        )


def _filed(shape: tuple[int, ...], dtype: Any, folder: Path | None) -> np.ndarray:
    """An array in a nameless file in ``folder`` (None: the system's for such files): its rows take room there from when they are written, and memory only while there is
    some to spare. The file goes with the array."""
    with tempfile.TemporaryFile(dir=folder) as file:
        return np.asarray(np.memmap(file, dtype=dtype, mode="w+", shape=shape))


def _stacked(shape: tuple[int, ...], rows: Iterable[np.ndarray], dtype: Any, folder: Path | None) -> np.ndarray:
    """The ``rows``, one after another, as one ``_filed`` array of that ``shape``."""
    stacked = _filed(shape, dtype, folder)
    for index, row in enumerate(rows):
        stacked[index] = row
    return stacked


class _Held:
    """One model's distinct solutions, the main fixed point first. Their laws lie once, in one ``shift`` and one ``omega`` (solutions x members) with room for the
    ``most`` solutions that its search can find, and beside them their images; all in ``folder`` (``_filed``), since an average over many priors has as many of them each."""

    def __init__(self, main: _Component, most: int, folder: Path | None = None) -> None:
        self.components: list[_Component] = []
        self.folder = folder
        self.shift, self.omega = (_filed((most, main.shift.shape[0]), np.float32, folder) for _law in range(2))
        self.image = _filed((most, main.image.shape[0]), np.float64, folder)
        self.put(0, main)

    @classmethod
    def of(cls, components: Sequence[_Component], folder: Path | None) -> _Held:
        held = cls(components[0], len(components), folder)
        for index, component in enumerate(components[1:], start=1):
            held.put(index, component)
        return held

    def put(self, index: int, component: _Component) -> None:
        """``component`` as solution ``index``: a new one, or in the place of the one there."""
        self.shift[index], self.omega[index], self.image[index] = component.shift, component.omega, component.image
        component.shift, component.omega, component.image = self.shift[index], self.omega[index], self.image[index]
        self.components[index : index + 1] = [component]

    @property
    def laws(self) -> tuple[F32Array, F32Array]:
        count = len(self.components)
        return self.shift[:count], self.omega[:count]


def _mode_mixture(
    main: "_FullDataMeanField", gaussian: DualGaussian, statistics: GenotypeSufficientStatistics, prior: ScaleMixturePrior, draw_count: int,
    working_bytes: int, seed: int, hyperparameters: tuple[MixtureHyperparameters, ...], moments: Sequence[MomentStart] = (),
    orders: int = MODE_ORDERS, models: Sequence[int] | None = None, beside: int = 1, folder: Path | None = None,
) -> _Mixture:
    """The mean-field fit's mixture over coordinate ascent's modes: between near-duplicate
    columns the posterior is multimodal and the product family holds one mode, the column visited first taking the
    effect, while the posterior mean averages them. Each model's mixture is its own, as when it is fitted alone; one
    outside ``models`` (None: every model) is its main fixed point alone, unsearched.

    The components are fixed points at the fitted hyperparameters: the main one, the one from the Gaussian member's
    posterior mean (``_ridge_mean``, when ``moments`` are given), and one from zero in each of ``orders`` random within-block
    member orders. A repeat of a held mode, one with ||Xp d||^2 / sigma^2 <= 4/K to it, is merged into it: the one that stays has at least
    half their weight, so their average moves by at most the draws' resolution, 1/K, and two solves that each stop 1/(2K) nats short of
    one mode can be that far apart. A refused order spends its attempt.

    The orders are solved ``beside`` each other, as many at a time, and admitted in their sequence: none starts from another's result, so
    the mixture is the same for any number, and that many share a read of the genotypes. One that ends before an earlier one waits in files.

    Every place of the genome then has weights of its own (``place_weights``), from one read of the store in the main fixed point's metric. With
    other orders the average would be another one; that is no fault of the fit, and no fit is refused for it. A binary model's components each start from the main fixed point's sites and move their own.

    Nothing here or after it asks for a curvature. The test for a repeat reads no store: each component carries its image in the main fixed point's
    metric, which its residual gives (``_FullDataMeanField._predictor``) and one projection."""
    count = main.model_count
    chosen = np.ones(count, dtype=bool)
    if models is not None:
        chosen[:] = False
        chosen[list(models)] = True
    searching = np.flatnonzero(chosen).tolist()
    most = 1 + bool(moments) + orders
    held, resolution = [_Held(_Component.of(main, main, model), most if chosen[model] else 1, folder) for model in range(count)], 4.0 / draw_count
    unresolved = np.zeros(count, dtype=np.int64)
    settings = statistics, prior, draw_count

    def solved(name: str, begun: Callable[[], "_FullDataMeanField"], models: Sequence[int]) -> tuple[dict[int, _Component], I64Array]:
        """What stays of the oracle that is ``begun`` once it has solved ``models``: the components of those with a fixed point, and each model's unresolved solves."""

        def solutions() -> tuple[dict[int, _Component], I64Array]:
            oracle = begun()
            found = {model: _Component.of(oracle, main, model) for model in oracle._solved(list(hyperparameters), models)}
            oracle._panel_grams.clear()
            return found, oracle.unresolved

        with branch(name):
            return once("solutions", solutions, keeps=True)

    def admit(found: dict[int, _Component], missed: I64Array) -> None:
        """Each model's component as a new mode, or merged into the one it repeats, of which the higher evidence is kept, and always the main one: the
        places are weighed against it."""
        nonlocal unresolved
        unresolved = unresolved + missed
        for model, component in found.items():
            for index, kept in enumerate(held[model].components):
                if component.apart(kept) <= resolution:
                    if index and component.elbo > kept.elbo:
                        held[model].put(index, component)
                    break
            else:
                held[model].put(len(held[model].components), component)

    if moments and searching:
        noise = np.where([model_sites is not None for model_sites in main.sites], 1.0, [float(moment.noise) for moment in moments])
        # The dense end (``_ridge_mean``): with many small effects the zero-started fixed point keeps a sparse basin and
        # over-shrinks (bench-sim scenario_001 [sim]: calibration slope 2.33, r2 below the infinitesimal ridge's), and
        # the evidence weights decide between the basins.
        main._sync()
        admit(*solved("ridge", lambda: type(main)(
            gaussian, *settings, working_bytes, seed, main.noise.copy(), start_mean=_ridge_mean(gaussian, statistics, prior, moments, noise, draw_count),
            sites=list(main.sites), metric_of=main,
        ), searching))
    tried = range(1, orders + 1) if searching else range(0)
    ended: dict[int, tuple[dict[int, _Component], I64Array]] = {}
    sequence, admitting = iter(tried), threading.Lock()
    following = next(sequence, None)

    def in_order(order: int, source: Any) -> None:
        nonlocal following
        outcome = solved(f"order{order}", lambda: type(main)(
            gaussian.on(source), *settings, working_bytes // beside, seed, main.noise.copy(), order_seed=order, sites=list(main.sites), metric_of=main,
        ), searching)
        with admitting:
            if order != following:
                for component in outcome[0].values():
                    component.aside(folder)
            ended[order] = outcome
            del outcome
            while following in ended:
                admit(*ended.pop(following))
                following = next(sequence, None)

    side_by_side(gaussian.source, tried, beside, in_order)

    main._sync()
    averages = []
    for model, (given, one) in enumerate(zip(hyperparameters, held)):
        alone = [_Prior(given.coefficients, 0.0, 1.0, one)]
        if not chosen[model] and main.sites[model] is None:  # its chains start from the fixed point, and nothing is weighed
            averages.append(_Average(alone, main.mean[:, model], one.laws, np.ones((1, 1)), np.zeros(main.mean.shape[0], dtype=np.int64), float(main.noise[model]), None, float(main.effective[model]), None))
            continue
        averages.append(_average(main, model, given.coefficients, alone, resolution)[0])
        log(
            f"mode mixture: model {model}: {len(one.components)} solutions, weighed at {averages[model].weights.shape[1]} places of the genome; "
            f"ELBO {one.components[0].elbo:.6f} at the main one, {max(component.elbo for component in one.components):.6f} at the highest, "
            f"penalty {-main._less_penalty(0.0, hyperparameters[model].log_smoothing, hyperparameters[model].coefficients):.6f}"
        )
    return _mixed(averages, unresolved)


@dataclass(frozen=True)
class AveragedPriors:
    """The priors a model's posterior is averaged over: each one's coefficients and the log factor on its variances, their ``shares``, and the
    number of the prior each component has."""

    laws: tuple[tuple[F64Array, float], ...]
    shares: F64Array
    owner: I64Array


class _Prior(NamedTuple):
    """One of the priors that a model's posterior is averaged over: its coefficients, the log factor on its variances, its share, and the solutions under it."""

    coefficients: F64Array
    log_factor: float
    share: float
    held: _Held


class _Average(NamedTuple):
    """One model's solutions averaged over its ``priors``: the mean, their laws (shift and omega, components x members), the weights (components x places) and
    each member's place, the noise variance, ``BinaryComponent``, the number of effects the data determine, and what its draws need to know of
    several priors."""

    priors: Sequence[_Prior]
    mean: F64Array
    laws: tuple[F32Array, F32Array]
    weights: F64Array
    place: I64Array
    noise: float
    binary: BinaryComponent | None
    effective: float
    several: AveragedPriors | None

    @property
    def components(self) -> list[_Component]:
        return [component for one in self.priors for component in one.held.components]

    @property
    def best_other(self) -> float:
        """How far the best other solution lies above the first, the fit's own, in nats, by their weights: averaged over the members, and over several priors by their shares. NaN where there is no other."""
        shares, places = np.ones(1) if self.several is None else self.several.shares, np.atleast_2d(self.place)
        weights = self.weights @ sum(share * np.bincount(own, minlength=self.weights.shape[1]) for share, own in zip(shares, places, strict=True))
        with np.errstate(divide="ignore"):  # a weight too small to be held is infinitely far below
            return float(np.log(np.max(weights[1:])) - np.log(weights[0])) if weights.size > 1 else np.nan


def _mixed(averages: Sequence[_Average], unresolved: I64Array, refusals: Sequence[str] = ()) -> _Mixture:
    """The models' ``averages`` side by side."""
    components = [average.components for average in averages]
    return _Mixture(
        mean=np.column_stack([average.mean for average in averages]),
        noise=np.array([average.noise for average in averages]),
        binaries=tuple(average.binary for average in averages),
        counts=np.array([len(own) for own in components], dtype=np.int64),
        mean_move=np.array([max(component.mean_move for component in own) for own in components]),
        noise_gain=np.array([max(component.noise_gain for component in own) for own in components]),
        unresolved=unresolved,
        refusals=tuple(refusals),
        effective=np.array([average.effective for average in averages]),
        averages=tuple(averages),
    )


def _average(main: "_FullDataMeanField", model: int, fitted: F64Array, priors: Sequence[_Prior], resolution: float) -> tuple[_Average, F64Array]:
    """``model``'s posterior averaged over ``priors``, the solutions under each weighed at every place, all in ``main``'s metric; and each prior's average
    image there (samples x priors). The prior of the ``fitted`` coefficients at no factor is ``main``'s own: its first solution is that fixed point, to
    which its residual belongs, and its mean is the fixed point's and the average's step from it. Alone, nothing is said of it."""
    prior, root, residual, shares = main.prior, main.root[:, model], main.residual[model], np.array([one.share for one in priors])
    factor, covariates = (np.asarray(to_host(values), dtype=np.float64) for values in (main.models.covariate_factor[model], main.gaussian.covariates))
    basis = root[:, None] * covariates @ factor
    present = main._in_metric(main._predictor(residual, model)[:, None], [model])[:, 0]
    leads, asked = np.zeros((residual.shape[0], len(priors))), []
    for number, one in enumerate(priors):
        components, (shift, omega) = one.held.components, one.held.laws
        if one.log_factor or one.coefficients is not fitted:
            leads[:, number] = components[0].image - present
        asked.append(Solutions(
            ties=main.ties, class_index=main.class_index, log_scale=log_scale(prior, one.coefficients) + one.log_factor,
            log_density=class_log_density(prior, one.coefficients), grid=np.asarray(prior.log_variance_grid, dtype=np.float64), shift=shift, omega=omega,
            bounds=np.array([component.elbo for component in components]), moves=np.column_stack([component.image - components[0].image for component in components]),
            root=root, basis=basis, residual=residual - leads[:, number], squares=main.member_squares[:, model], noise=float(main.noise[model]), resolution=resolution,
        ))
    found: list[PlaceWeights] = main.gaussian.source.together(weigh_places, asked)
    main.gaussian.count.note(sum(own.bounds.shape[0] for own in asked), "place-weights")
    mean, variance, spread = np.zeros(main.mean.shape[0]), np.zeros(main.mean.shape[0]), np.zeros(residual.shape[0])
    moves = leads + np.column_stack([places.move for places in found])
    move = moves @ shares
    for number, (one, places) in enumerate(zip(priors, found)):
        first = main.mean[:, model]
        if one.log_factor or one.coefficients is not fitted:
            shifted = replace(prior, log_variance_offset=prior.log_variance_offset + one.log_factor)
            first, = main._law_moments(one.coefficients, asked[number].omega[0], asked[number].shift[0], ("mean",), shifted)
        mean += one.share * (first + places.step)
        variance += one.share * places.variance
        spread += one.share * (places.spread + np.square(moves[:, number] - move))
    noise, binary = float(main.noise[model]), None
    if main.sites[model] is not None:
        binary = main.binary_component(model, mean, variance, spread)
    else:
        # The noise's stationary value under the whole mixture: E ||y_P - Xp beta||^2 over the residual dimension.
        within = float(np.sum((residual - move) ** 2) + variance @ main.member_squares[:, model] + np.sum(spread))
        noise = within / float(main.residual_dimension[model])
    if len(priors) == 1 and priors[0].coefficients is fitted and not priors[0].log_factor:
        return _Average(priors, mean, priors[0].held.laws, found[0].weights, found[0].place, noise, binary, float(main.effective[model]), None), present[:, None] + moves
    # Every prior has places of its own, numbered on from the last one's.
    components, places = (np.cumsum([0, *(own.weights.shape[axis] for own in found)]) for axis in range(2))
    weights = np.zeros((components[-1], places[-1]))
    for own, row, column in zip(found, components, places):
        weights[row : row + own.weights.shape[0], column : column + own.weights.shape[1]] = own.weights
    folder = priors[0].held.folder
    place = _stacked((len(found), mean.shape[0]), (own.place + column for own, column in zip(found, places)), np.int64, folder)
    several = AveragedPriors(tuple((one.coefficients, one.log_factor) for one in priors), shares, np.repeat(np.arange(len(priors)), np.diff(components)))
    laws = tuple(_stacked((components[-1], mean.shape[0]), (row for own in asked for row in getattr(own, name)), np.float32, folder) for name in ("shift", "omega"))
    # Each solution's number of effects by its weight, averaged over the members.
    held = sum(share * np.bincount(own, minlength=weights.shape[1]) for share, own in zip(shares, place)) / mean.shape[0]
    effective = float(np.array([component.effective for one in priors for component in one.held.components]) @ weights @ held)
    return _Average(priors, mean, laws, weights, place, noise, binary, effective, several), present[:, None] + moves


def _over_variances(
    main: "_FullDataMeanField", statistics: GenotypeSufficientStatistics, seed: int, model: int, given: MixtureHyperparameters, held: _Held,
    sites: Sequence[BernoulliSites | None], own: OwnPlaces | None = None,
) -> tuple[list[tuple[float, float, list[_Component]]], list[str]]:
    """One prior averaged over a factor on all its variances: each log factor with its log mass and the solutions there, and what had no fixed point.

    ``held`` are its solutions at the fitted variance, weighed (``_FullDataMeanField.weigh``). ``variance_walk`` chooses the factors and weighs them by the evidence of the highest mode and by
    ``heritability_prior`` at the heritability the prior expects there, of the model's own records where ``main``'s are a group's (``own``). At each that holds more than 1 / (2K) of the average every solution is solved
    again from where it stands at the fitted variance. All of these solves together have the sweeps of a fit's empirical
    Bayes (``EB_PASSES``): once they are used no other variance is tried, and the average is over those solved."""
    prior, tolerance, left = main.prior, 0.5 / main.draw_count, EB_PASSES
    lattice = np.asarray(prior.log_variance_grid, dtype=np.float64)
    step = VALUE_SPACINGS * float(lattice[1] - lattice[0])
    refused: list[str] = []
    ranked = sorted(held.components, key=lambda point: -point.evidence)
    penalty = -main._less_penalty(0.0, given.log_smoothing, given.coefficients)
    expected = expected_heritability(prior, given.coefficients, own)
    beside = float(np.log(main.noise[model] if main.sites[model] is None else LOGISTIC_VARIANCE))

    def odds(at: float) -> float:
        return expected(at - beside)

    def oracle_at(point: _Component) -> "_FullDataMeanField":
        start = np.zeros((prior.variant_count, main.model_count))
        start[:, model], = main._law_moments(given.coefficients, point.omega, point.shift, ("mean",))
        return type(main)(main.gaussian, statistics, prior, main.draw_count, main.working_bytes, seed, main.noise.copy(), start_mean=start, sites=list(sites))

    def solved_at(oracle: "_FullDataMeanField", at: float) -> _Component | None:
        nonlocal left
        last = float(oracle.prior.log_variance_offset[0] - prior.log_variance_offset[0])
        if left <= 0:
            refused.append(f"model {model}: its prior variances times {np.exp(at):.3g} are not in the average over them: the others had used its {EB_PASSES} sweeps")
            return None
        # From the last factor's solution where that lies on the way from the fitted one, else from there.
        if not 0.0 < last / at < 1.0:
            oracle._cold_state(model)
        oracle.prior = replace(prior, log_variance_offset=prior.log_variance_offset + at)
        before = int(oracle.model_passes[model])
        oracle.pass_allowance = oracle.model_passes + left
        point = once(
            "variance", lambda: _Component.of(oracle, main, model) if oracle._solved([replace(given)] * main.model_count, [model]) else None, owner=oracle,
        )
        left -= int(oracle.model_passes[model]) - before
        if point is None:
            refused.append(f"model {model}: no fixed point with its prior variances times {np.exp(at):.3g}, and the average over them is without it")
            return None
        return main.weigh(point, model, given.coefficients, at)

    first = step
    # Above a fit near no effect, the first variance with any of the prior below it.
    while heritability_prior(odds(first)) <= tolerance:
        first += step
    highest = float(np.max(_log_sum_exp(class_log_density(prior, given.coefficients) + lattice, axis=1)))
    walk = variance_walk((ranked[0].evidence - penalty, odds(0.0)), min(float(lattice[0]) - highest, -step), first, step, tolerance)
    solved: dict[float, _Held] = {0.0: held}
    oracle, at = oracle_at(ranked[0]), next(walk)
    while True:
        point = solved_at(oracle, at)
        if point is not None:
            solved[at] = _Held(point, len(ranked), held.folder)
        try:
            at = walk.send(None if point is None else (point.evidence - penalty, odds(at)))
        except StopIteration as ended:
            masses = ended.value
            break
    oracle._panel_grams.clear()
    # One oracle at a time beside the main one.
    del oracle
    total = np.logaddexp.reduce(list(masses.values()))
    kept = sorted((at for at in masses if at != 0.0 and masses[at] - total > np.log(tolerance)), key=lambda at: (at > 0.0, abs(at)))
    best = {0.0: ranked[0].evidence} | {at: solved[at].components[0].evidence for at in kept}
    # The other modes at the same variances: an average with one mode there would lean on it.
    for other in ranked[1:]:
        if other.evidence - best[0.0] <= np.log(tolerance) or not kept:
            continue
        oracle = oracle_at(other)
        for at in kept:
            point = solved_at(oracle, at)
            if point is not None and once("another", lambda: all(point.apart(one) > 4.0 / main.draw_count for one in solved[at].components), whole=True):
                solved[at].put(len(solved[at].components), point)
        oracle._panel_grams.clear()
        del oracle
    return [
        (at, masses[at] + float(np.logaddexp.reduce([point.evidence - best[at] for point in solved[at].components])), solved[at].components)
        for at in (0.0, *kept)
    ], refused


class _Peak(NamedTuple):
    """A place where the evidence for the prior is highest among those near it: per model the hyperparameters, the solutions held there, and the sites they start from."""

    name: str
    given: Sequence[MixtureHyperparameters]
    held: Sequence[_Held]
    sites: Sequence[BernoulliSites | None]


def _average_priors(
    main: "_FullDataMeanField", statistics: GenotypeSufficientStatistics, seed: int, mixture: _Mixture, models: Sequence[int], peaks: Sequence[_Peak],
    own: OwnPlaces | None = None,
) -> _Mixture:
    """``mixture`` with each of ``models`` averaged over the ``peaks`` of its evidence and, at each, over a factor on all its variances.

    The prior on the class densities can have several such peaks. One is where their search ended, ``peaks[0]``, whose solutions ``mixture`` holds. Another
    is its edge with one variance for every effect (``fit_place``: a log-normal one lattice step wide, every penalty weight at infinity). With few cases
    they are often within a nat of each other while their scores differ several times in size or one of them is nothing, and neither is the better one
    in general. Each has the same share beforehand, and its evidence is its solutions' (``_Component.evidence``) less its smoothness penalty, averaged over the factor
    (``_over_variances``). Under each prior the solutions have their weights by place. A measured trait keeps its score at the fitted prior, and the average gives the
    uncertainty around it. A model whose priors' scores lie further from their average than
    that is from nothing says so (``model_acceptance.SIZE_OPEN``)."""
    tolerance = 0.5 / main.draw_count
    averages, unresolved, refusals = list(mixture.averages), mixture.unresolved.copy(), list(mixture.refusals)
    for model in models:
        parts: list[_Prior] = []
        owner: list[int] = []
        for index, peak in enumerate(peaks):
            # A peak's average can't be above its highest value: one far below what is there already isn't asked for.
            best = max(main.weigh(point, model, peak.given[model].coefficients, 0.0).evidence for point in peak.held[model].components)
            if parts and best - np.logaddexp.reduce([part.share for part in parts]) <= np.log(tolerance):
                continue
            given, held = peak.given[model], peak.held[model]
            factors, refused = once("variances", lambda: _over_variances(main, statistics, seed, model, given, held, peak.sites, own))
            unresolved[model] += len(refused)
            refusals.extend(refused)
            for factor, mass, solutions in factors:
                parts.append(_Prior(given.coefficients, factor, mass, _Held.of(solutions, held.folder) if factor else held))
                owner.append(index)
        masses = np.array([part.share for part in parts])
        shares = np.exp(masses - np.logaddexp.reduce(masses))
        # The least are left out while they hold at most the tolerance together.
        order = np.argsort(shares, kind="stable")
        chosen = np.sort(order[np.cumsum(shares[order]) > tolerance])
        by_peak = np.bincount(owner, weights=shares, minlength=len(peaks))
        shares = shares[chosen] / shares[chosen].sum()
        averages[model], scores = _average(
            main, model, peaks[0].given[model].coefficients, [parts[index]._replace(share=float(share)) for index, share in zip(chosen, shares)], 4.0 / main.draw_count,
        )
        # The priors' scores on the training rows, in the metric of the fit's own sites.
        centre, scale = scores @ shares, 1.0 / float(np.sum(main.weights[:, model]))
        spreads, whole = np.sqrt(scale * np.sum(np.square(scores), axis=0)), float(np.sqrt(scale * (centre @ centre)))
        apart = float(np.sqrt(scale * (shares @ np.sum(np.square(scores - centre[:, None]), axis=0))))
        log(
            f"prior average: model {model}: " + " and ".join(f"{share:.3g} of the posterior on {peak.name}" for share, peak in zip(by_peak, peaks))
            + f"; the average score has spread {whole:.3g} and its priors' lie {apart:.3g} from it; "
            + ", ".join(
                f"{peaks[owner[index]].name} times {np.exp(parts[index].log_factor):.3g}: {share:.3g}, {len(parts[index].held.components)} solutions, spread {spread:.3g}"
                for index, share, spread in zip(chosen, shares, spreads)
            )
        )
        if apart > whole:
            refusals.append(
                f"model {model}: {SIZE_OPEN}the priors its fit averages over give scores of spread {spreads.min():.3g} to {spreads.max():.3g}, which lie "
                f"{apart:.3g} from their average of spread {whole:.3g}"
            )
    mixed = _mixed(averages, unresolved, refusals)
    for model in models:
        if main.sites[model] is None:
            mixed.mean[:, model] = mixture.mean[:, model]
    return mixed


def _rows_of(values: np.ndarray, rows: I64Array, working_bytes: int, folder: Path | None) -> np.ndarray:
    """``values[rows]`` in a file of its own (``_filed``)."""
    own, step = _filed((rows.size, values.shape[1]), values.dtype, folder), max(1, working_bytes // (values.itemsize * values.shape[1]))
    for start in range(0, rows.size, step):
        own[start : start + step] = values[rows[start : start + step]]
    return own


def _drawn_posterior(
    prior: ScaleMixturePrior, fitted: MixtureHyperparameters, average: _Average, mean: F64Array, noise: float, draw_count: int, seed: int, places: OwnPlaces | None,
    working_bytes: int, folder: Path | None,
) -> Posterior:
    """A model's ``average`` over its solutions, and over its priors where there are several beside the ``fitted`` one, with K draws of it (``draw_laws.ProductMixtureDraws``) and
    its variance about the ``mean`` that is scored. The draws are made at the model's own records (``places``; None: all) and by their number among these, so a trait has the same
    ones in a group as alone; the other records have none."""
    count, whole = prior.variant_count, places is None
    records = np.arange(count) if whole else places.places
    laws, shares = ([(fitted.coefficients, 0.0)], np.ones(1)) if average.several is None else (average.several.laws, average.several.shares)

    def at_records(rows: Sequence[np.ndarray], dtype: Any) -> np.ndarray:
        return _stacked((len(rows), records.size), (row[records] for row in rows), dtype, folder)

    scales = at_records([log_scale(prior, coefficients) + factor for coefficients, factor in laws], np.float64)
    densities = np.stack([class_log_density(prior, coefficients) for coefficients, _factor in laws])
    shift, omega = average.laws if whole else (at_records(own, np.float32) for own in average.laws)
    place = average.place if whole else at_records(np.atleast_2d(average.place), np.int64)
    learned = {"log_scale": scales[0], "log_density": densities[0], "place": place.reshape(-1)} if average.several is None else {
        "log_scale": scales, "log_density": densities, "place": place, "prior": average.several.owner, "shares": shares,
    }
    law = ProductMixtureDraws(
        **learned, class_index=np.asarray(prior.class_index, dtype=np.int64)[records], log_variance_grid=np.asarray(prior.log_variance_grid, dtype=np.float64),
        shift=shift, omega=omega, weights=average.weights, key=seed_key(seed), draw_count=draw_count,
    )
    draws, variance, positive = _filed((count, draw_count), np.float32, folder), np.zeros(count), np.zeros(count)
    for piece, drawn in _draw_tiles(law, 0, records.size, working_bytes, law.tile_row_bytes()):
        here = piece if whole else records[piece]
        draws[here] = drawn
        variance[here], positive[here] = law.marginals(piece.start, piece.stop, mean[here])
    expected = sum(share * np.exp(factor) * prior_second_moment(prior, replace(fitted, coefficients=coefficients)) for share, (coefficients, factor) in zip(shares.tolist(), laws))
    return Posterior(mean=mean, variance=variance, positive=positive, prior_variance=expected, draws=draws, noise=noise, error=float("nan"))


def scoring_models(
    fit: FullDataFit, statistics: GenotypeSufficientStatistics, trait_types: Sequence[TraitType], seed: int, records: I64Array | None = None, folder: Path | None = None,
) -> list[ScoringModel]:
    """One ``fast_scoring.ScoringModel`` per model over every active store row, or those at ``records`` among them, the ones that say something about it: each tie member's own posterior mean
    and K posterior draws, and the covariate coefficients. Tied members are equal on the training samples
    only, so each keeps its effect.

    The covariate coefficients'
    conditional means per draw take one read of the store: a quantitative model's alpha - (C'WC)^+ C'W X (b_k - m), W its training mask and m its means; a
    binary model's anchor - (C'WC)^+ C'W X b_k in the metric W of its ``BinaryComponent``."""
    ties = statistics.ties
    every = np.arange(ties.member_count)
    records = every if records is None else records
    whole = np.array_equal(records, every)
    ties = replace(ties, group=ties.group[records], sign=ties.sign[records])
    mean, alpha = np.asarray(fit.member_mean)[records], fit.covariate_coefficients
    models = []
    covariates = np.asarray(to_host(fit.gaussian.covariates), dtype=np.float64)

    for model, trait_type in enumerate(trait_types):
        model_alpha = alpha[:, model]
        shift_value = genetic_variance = 0.0
        posterior = fit.posteriors[model]
        effects = posterior.draws if whole else _rows_of(posterior.draws, records, fit.working_bytes, folder)
        law = SampledDraws(effects=effects, key=seed_key(seed), **{name: getattr(posterior, name)[records] for name in ("mean", "variance", "positive", "prior_variance")})
        binary = fit.binary_components[model]
        if binary is not None:
            predictors = to_host(fit.gaussian.source.together(_draw_predictors, (law, ties, fit.working_bytes)))
            fit.gaussian.count.note(law.draw_count, "draws")
            model_alpha, covariate_spread = binary.alpha, covariance_root(binary.covariance)
            covariate_draws = binary.anchor[:, None] - binary.covariance @ ((binary.weights[:, None] * covariates).T @ predictors)
            genetic_variance = shared_genetic_variance(binary.predictor_variance, binary.covariate_variance)
            shift_value = predictive_intercept_shift(binary.predictor_mean, binary.covariate_variance + genetic_variance, binary.labels)
        else:
            factor = np.asarray(to_host(fit.gaussian.unit_factor[model]), dtype=np.float64)
            weighted = fit.gaussian.training[:, model : model + 1] * fit.gaussian.covariates
            moved = fit.gaussian.source.together(_draw_covariates, (law, ties, mean[:, model], weighted, fit.working_bytes))
            fit.gaussian.count.note(weighted.shape[1], "draws")
            covariate_draws, covariate_spread = model_alpha[:, None] - factor @ (factor.T @ moved), np.sqrt(fit.noise_variance[model]) * factor
        models.append(ScoringModel(
            store_rows=np.asarray(statistics.active_rows, dtype=np.int64)[records],
            signed_means=np.asarray(statistics.means, dtype=np.float64)[records],
            signed_scales=np.asarray(statistics.scales, dtype=np.float64)[records],
            coefficients=mean[:, model].copy(),
            posterior_draws=law,
            alpha=model_alpha,
            trait_type=trait_type,
            predictive_intercept_shift=shift_value,
            genetic_variance=genetic_variance,
            covariate_draws=covariate_draws,
            covariate_spread=covariate_spread,
        ))
    return models
