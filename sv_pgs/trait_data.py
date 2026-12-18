"""One trait as its samplers read it: who counts for it, what the covariates leave of it and of every record, which records are its own, and the pieces in which its chains go over the genome.

It is made once, from the trait's likelihood on the store and Stage 0's statistics, and nothing in it changes while a law is learned (``law_learning``) and the posterior sampled (``posterior_chains``), on
the processors or on cards (``card_fits``)."""
from __future__ import annotations

import copy
from collections.abc import Sequence
from dataclasses import dataclass, replace
from functools import cached_property
from typing import Any

import numpy as np

from sv_pgs._typing import BoolArray, F64Array, I64Array
from sv_pgs.binary_likelihood import LOGISTIC_VARIANCE, BernoulliSites, training_prevalence
from sv_pgs.covariates import Adjusted, DualModels, column_squares
from sv_pgs.memory_broker import HOST, current_broker, to_host
from sv_pgs.piece_sweeps import Pieces
from sv_pgs.side_by_side import BlockWork, DualTileSource, PassCount, joined, shares
from sv_pgs.store_block_source import GenotypeSufficientStatistics, TieGroups

_SAMPLE_ARRAYS = ("training", "targets", "sample weights")
"""``DualGaussian``'s samples x models arrays for its lifetime."""


def likelihood_bytes(sample_count: int, variant_count: int) -> int:
    """What ``DualGaussian`` keeps for one model on the host."""
    return np.dtype(np.float64).itemsize * (len(_SAMPLE_ARRAYS) * sample_count + variant_count)


class DualGaussian:
    """Every model's Gaussian likelihood on the store: its rows, targets, weights and covariates, and the squares of its columns.

    A model is a quantitative trait on a training set: `training` (n, M) is 1 on its training rows, `targets` is
    (n, M) (a target off its model's rows is never read, so it may be missing: NaN, as in cohort.Cohort.targets), and
    the covariates are profiled out in its metric W = training / sigma^2. They are (n, k), or a model's own among those of others that
    are fitted beside it (``covariates.Adjusted``).

    ``sample_weights`` (n, M), zero off the training rows, are the likelihood's weights per unit noise, so that
    W = sample_weights / sigma^2: the training mask itself (the default) for a quantitative model, and a binary model's
    site weights omega with its working response z = b / omega as its targets and sigma^2 = 1
    (``binary_likelihood``), moved by ``reweight``.
    """

    def __init__(self, *, source: DualTileSource, training: Any, targets: Any, covariates: Any, sample_weights: Any = None) -> None:
        array_module = source.array_module
        self.adjusted = covariates if isinstance(covariates, Adjusted) else Adjusted.alone(covariates)
        broker = current_broker()
        if broker is not None and array_module is np:
            # Its own host arrays for its lifetime, charged to the shared ledger before they are formed (on a device the
            # ledger's allocator meters them): over the samples (``_SAMPLE_ARRAYS``), and the column squares.
            sample_count, model_count = np.shape(training)
            broker.reserve(HOST, model_count * likelihood_bytes(sample_count, source.variant_count), "the likelihood's arrays").release_with(self)
        self.source = source
        self.array_module = array_module
        self.training = array_module.asarray(training, dtype=array_module.float64)
        targets = array_module.asarray(targets, dtype=array_module.float64)
        if not bool(array_module.all(array_module.isfinite(targets) | (self.training == 0.0))):
            raise ValueError("every target on a model's training rows must be finite.")
        # Zero weight times a missing target is NaN, not zero: the rows off the mask take target 0.
        self.targets = array_module.where(self.training == 0.0, 0.0, targets)
        self.covariates = array_module.asarray(self.adjusted.own, dtype=array_module.float64)
        self.model_count = int(self.training.shape[1])
        self.training_counts = to_host(self.training.sum(axis=0))
        self.count = PassCount()
        self.sample_weights = self.training if sample_weights is None else array_module.asarray(sample_weights, dtype=array_module.float64)
        if bool(array_module.any((self.sample_weights != 0.0) & (self.training == 0.0))) or bool(array_module.any(self.sample_weights < 0.0)):
            raise ValueError("sample weights must be non-negative and zero off a model's training rows.")
        unweighted = DualModels.projectors(self.sample_weights, source.variant_count, self.covariates, array_module)
        # A quantitative model's metric is this one for good, so its columns' regressions, which a card's sweeps read, are held with it (variants x
        # models x covariates, on the host), and their whitener.
        held = sample_weights is None and array_module is not np
        self.unit_regressions = np.empty((source.variant_count, self.model_count, int(self.covariates.shape[1]))) if held else None
        self.unit_factor = unweighted.covariate_factor
        self.unit_squares = column_squares(source, unweighted, self.count, self.unit_regressions)
        self.metric_key: Any = None
        # Whether a device sweep of each model has had its products checked in every panel (``device_sweep.PanelSweeps``).
        self.panels_checked = np.zeros(self.model_count, dtype=bool)

    def on(self, source: DualTileSource) -> DualGaussian:
        """This likelihood read from ``source``; the arrays are the same ones."""
        own = copy.copy(self)
        own.source = source
        return own

    def reweight(self, *, sample_weights: Any, targets: Any, unit_squares: Any, key: Any) -> None:
        """A binary model's metric moved (``binary_likelihood``): its weights and working response, and the column
        squares ||xt_k||^2 in the new metric (the caller's, formed once per metric and keyed by ``key``)."""
        array_module = self.array_module
        self.sample_weights = array_module.asarray(sample_weights, dtype=array_module.float64)
        self.targets = array_module.where(self.training == 0.0, 0.0, array_module.asarray(targets, dtype=array_module.float64))
        self.unit_squares = array_module.asarray(unit_squares, dtype=array_module.float64)
        self.metric_key = key


_RECORD_ARRAYS = ("squares", "left", "own", "the pieces' members", "their turns")
_PEOPLE_ARRAYS = ("weights", "their roots", "the projector's roots", "the target")


def trait_bytes(records: int, people: int) -> int:
    """The host's bytes that a ``Trait`` has beside its likelihood."""
    return np.dtype(np.float64).itemsize * (len(_RECORD_ARRAYS) * records + len(_PEOPLE_ARRAYS) * people)


@dataclass(frozen=True, eq=False)
class Trait:
    """One trait on a fit's genotypes, before anything is learned. All arrays over records are in the fit's own order of its members, those over people in that of its people."""

    gaussian: DualGaussian
    """The likelihood of this trait alone: where its genotypes are read, its covariates and its values. A yes/no trait's is that of its zeros and ones as a measured trait."""
    ties: TieGroups
    pieces: Pieces
    weights: F64Array
    """1 for each person who counts and 0 for the others."""
    projector: DualModels
    """What takes the covariates out among the people who count."""
    target: F64Array
    """What the covariates leave of the trait's values, 0 for people who don't count."""
    degrees: int
    """In how many directions the people who count can differ beyond the covariates."""
    squares: F64Array
    """What the covariates leave of each record's sum of squares."""
    own: BoolArray
    """Which records are the trait's own. Another one has no effect."""
    left: F64Array
    """The share of an own record's variance that the covariates leave among the trait's people, in variances of the genotypes' scale, and 1 for another. A law's variances are per standard deviation
    of that, the chains' per standard deviation of the scale."""
    noise: float
    """The noise's variance at first, as Stage 0's moments have it; 1 for a yes/no trait."""
    expected: float
    """The variance of an own record's effect on average, as these moments have it; for a yes/no trait on the log odds."""
    labels: F64Array | None
    """The zeros and ones of a yes/no trait; only those of people who count are read."""
    outside: F64Array | None
    """What is known of a yes/no trait's log odds before the fit, by person: published scores by their weights. Its effects are those beside it. A measured trait's comes off its values before Stage 0."""
    known: float
    """The variance of the trait, in the noise's unit, that published scores among the covariates explain beyond the others, whose part is out of it as it is out of the effects' own. It counts as
    heritability (``prior_average.size_prior``). A yes/no trait's is on the log odds."""

    @classmethod
    def of(
        cls, gaussian: DualGaussian, statistics: GenotypeSufficientStatistics, moment: MomentStart, places: I64Array | None = None, labels: F64Array | None = None, outside: F64Array | None = None,
        known: float = 0.0,
    ) -> Trait:
        """``gaussian``'s only trait on the records of ``statistics``. ``moment``: what Stage 0 says of its noise and its effects, for a yes/no trait on the log odds. ``places``: the trait's own records,
        all where None. One of which the covariates leave no more than rounding isn't one."""
        if gaussian.model_count != 1:
            raise ValueError(f"a trait has a likelihood of its own, and this one is of {gaussian.model_count}")
        if labels is None and outside is not None:
            raise ValueError("what is known of a measured trait before its fit comes off its values, not into its chains")
        xp, ties, people, broker = gaussian.array_module, statistics.ties, int(gaussian.training_counts[0]), current_broker()
        lease = None if broker is None else broker.reserve(HOST, trait_bytes(ties.member_count, gaussian.training.shape[0]), "what the samplers read of a trait")
        weights, values = (np.asarray(to_host(own), dtype=np.float64)[:, 0] for own in (gaussian.training, gaussian.targets))
        projector = DualModels.projectors(xp.asarray(weights[:, None]), gaussian.source.variant_count, gaussian.covariates, xp)
        degrees = people - int(np.count_nonzero(np.any(to_host(projector.covariate_factor[0]) != 0.0, axis=0)))
        if degrees <= 0:
            raise ValueError("a trait's people do not outnumber its covariates' rank")
        squares = np.asarray(to_host(gaussian.unit_squares[:, 0]), dtype=np.float64)[ties.group]
        left = squares / people
        own = left > np.finfo(np.float64).eps * people
        if places is not None:
            own &= np.isin(np.arange(own.size), places)
        trait = cls(
            gaussian=gaussian, ties=ties, pieces=Pieces(members_by_block(ties, [np.arange(block.start, block.stop) for block in statistics.blocks()])), weights=weights, projector=projector,
            target=_beyond(projector, (np.sqrt(weights) * values)[:, None])[0], degrees=degrees, squares=squares, own=own, left=np.where(own, left, 1.0), noise=moment.noise, expected=moment.mean_variance,
            labels=labels, outside=np.zeros(labels.size) if labels is not None and outside is None else outside, known=known,
        )
        if lease is not None:
            lease.release_with(trait)
        return trait

    @cached_property
    def root(self) -> F64Array:
        """The weights' roots."""
        return np.sqrt(self.weights)

    @property
    def people(self) -> int:
        """How many count."""
        return int(self.gaussian.training_counts[0])

    @property
    def counted(self) -> BoolArray:
        """Who counts."""
        return self.weights > 0.0

    @property
    def stretches(self) -> dict[int, I64Array]:
        """The trait's own records in each piece of the genome that has any, by the piece's number."""
        found = [rows[self.own[rows]] for rows in np.split(self.pieces.members, self.pieces.bounds[1:-1])]
        return {piece: rows for piece, rows in enumerate(found) if rows.size}

    def explained(self, effects: F64Array) -> F64Array:
        """What the ``effects`` in each column [records, columns] explain of the ``target`` [columns, people]: one read of the genotypes."""
        xp = self.gaussian.array_module
        return _beyond(self.projector, xp.asarray(self._scores(effects)) * xp.asarray(self.root[:, None]))

    def covariate_coefficients(self, effects: F64Array) -> F64Array:
        """The covariates' own beside these ``effects`` [records]: one read of the genotypes."""
        xp, values = self.gaussian.array_module, np.asarray(to_host(self.gaussian.targets), dtype=np.float64)[:, 0]
        covariates = self.weights[:, None] * np.asarray(to_host(self.gaussian.covariates), dtype=np.float64)
        right = covariates.T @ values - covariates.T @ np.asarray(to_host(self._scores(effects[:, None])), dtype=np.float64)[:, 0]
        return np.asarray(to_host(self.projector.covariate_solve(xp.asarray(right[:, None]), xp.asarray([0]))), dtype=np.float64)[:, 0]

    def _scores(self, effects: F64Array) -> Any:
        """Everybody's [people, columns], where the genotypes are."""
        return genotypes_times(self.gaussian.source, self.ties.sums(self.ties.sign, np.asarray(effects, dtype=np.float64)))


@dataclass(frozen=True)
class MomentStart:
    """Where EB starts on a trait: its phenotypic variance split into genetic and noise parts.

    ``heritability`` is the share of y's residual variance (after the covariates) the start gives the genotypes,
    ``genetic_variance`` and ``noise`` its two parts per sample, and ``mean_variance`` the start's mean of e^t, so
    that every E[beta_j^2] starts at mean_variance u_j (``scale_mixture.initial_hyperparameters``); ``resolution`` is the moment
    estimate's standard error under no signal.
    """

    heritability: float
    genetic_variance: float
    noise: float
    mean_variance: float
    resolution: float


def moment_start(
    *, target_square: float, residual_dimension: float, score_square: float, gram_trace: float, weighted_diagonal: float, weighted_square: float, gram_square: float
) -> MomentStart:
    """The EB start from Haseman-Elston moments: the genetic variance can never exceed the phenotypic.

    With y (after the covariates, in r = n - k dimensions) = X beta + e, beta_j independent with variance c u_j and
    e ~ N(0, sigma^2 I), and G = X'X, the two moments are exact for a fixed design:
        E[y'y]       = sigma^2 r      + c sum_j u_j G_jj           (``target_square``, ``weighted_diagonal``)
        E[||X'y||^2] = sigma^2 tr G   + c sum_j u_j ||G e_j||^2    (``score_square``, ``gram_trace``, ``weighted_square``).
    The first is held exactly, V_y = y'y / r = sigma^2 + c sum_j u_j G_jj / r, so the split always satisfies the
    variance bound; the second then gives the heritability h^2 = c sum_j u_j G_jj / y'y. Under no signal ||X'y||^2
    has variance 2 sigma^4 ||G||_F^2 (``gram_square``), which makes h^2's standard error the resolution s: the start
    stays inside [s, 1 - s], at one resolution from either end the data cannot tell apart from it. Where the moments
    cannot place h^2 at all (s >= 1/2, or no curvature between the two moments), it is 1/2: the minimax point of the
    feasible interval [0, 1], the start whose largest distance to any heritability the data allow is least.
    """
    total = target_square / residual_dimension
    denominator = target_square * weighted_square / weighted_diagonal - total * gram_trace
    if denominator > 0.0:
        resolution = float(np.sqrt(2.0 * gram_square) * total / denominator)
        estimate = (score_square - total * gram_trace) / denominator
    else:
        resolution, estimate = np.inf, 0.5
    heritability = 0.5 if resolution >= 0.5 else float(np.clip(estimate, resolution, 1.0 - resolution))
    return MomentStart(
        heritability=heritability,
        genetic_variance=heritability * total,
        noise=(1.0 - heritability) * total,
        mean_variance=heritability * target_square / weighted_diagonal,
        resolution=resolution,
    )


def moment_starts(statistics: GenotypeSufficientStatistics, offsets: F64Array, rows: I64Array | None = None) -> list[MomentStart]:
    """Each target's EB start (``moment_start``) from Stage 0's statistics, with u_j = e^(o_j), o the ``offsets``, the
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


def _beyond(projector: DualModels, values: Any) -> F64Array:
    """What the covariates of ``projector``'s only trait leave of its people's ``values`` [people, columns], a row for each column."""
    xp = projector.array_module
    return np.ascontiguousarray(np.asarray(to_host(projector.complement(xp.asarray(values), xp.zeros(values.shape[1], dtype=np.int64))), dtype=np.float64).T)


def members_by_block(ties: TieGroups, blocks: Sequence[I64Array]) -> tuple[I64Array, ...]:
    """Each block's members in their order, for ``blocks`` that partition the groups."""
    block_of_group = np.full(ties.group_count, -1)  # a group in no block, which bincount refuses
    block_of_group[np.concatenate(blocks)] = np.repeat(np.arange(len(blocks)), [block.shape[0] for block in blocks])
    block = block_of_group[ties.group]
    return tuple(np.split(np.argsort(block, kind="stable"), np.cumsum(np.bincount(block, minlength=len(blocks)))[:-1]))


def genotypes_times(source: Any, values: F64Array) -> Any:
    """X v (n x r), on the caller's device, for v (groups x r): one read of the store by all its devices."""
    return source.together(genotype_products, values)


def genotype_products(source: Any, wanted: list[F64Array]) -> BlockWork:
    """The work of ``genotypes_times`` for all that are ``wanted`` in one read."""
    values = joined(np, wanted)

    def block(_start: int, _stop: int, tile: Any, _shared: dict, rows: dict, image: Any) -> None:
        tile.accumulate_matmat(rows["values"], image, 0.5 * np.finfo(np.float64).eps)

    return BlockWork(block=block, rows={"values": values}, images=(values.shape[1],), answers=lambda image: shares(image, wanted))
