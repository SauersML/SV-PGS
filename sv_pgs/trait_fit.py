"""One trait's fit, from the law of its effects to its finished model.

The law is learned from samples of the effects, or given. Nothing is solved or searched. Stage 0's moments say how large the noise and the effects are at first. The chains of two
starts that lie far from each other read the genotypes together and learn a law each (``law_learning``), and ``settled`` says whether they agree. The same chains go on under
these laws for the means, the draws and the intervals (``posterior_chains``). ``scoring_models`` makes of them what a score needs.

A trait without a genetic column has the covariates alone (``null_genetic_model``, ``null_binary_model``), and one whose fit failed a model without any effect (``failed_model``)."""
from __future__ import annotations

import contextlib
import dataclasses
import tempfile
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from sv_pgs import law_learning
from sv_pgs._typing import F64Array, I64Array
from sv_pgs.annotation_design import LawColumns
from sv_pgs.binary_likelihood import BinaryComponent, fit_binary_covariates, predictive_intercept_shift, shared_genetic_variance
from sv_pgs.config import TraitType
from sv_pgs.covariates import column_space, covariance_root
from sv_pgs.draw_laws import SampledDraws, seed_key
from sv_pgs.effect_law import TRAIT, Nodes, OwnColumns, SavedLaw, factors
from sv_pgs.fast_scoring import ScoringModel
from sv_pgs.first_fit import Ended
from sv_pgs.host_kernels import row_sums
from sv_pgs.memory_broker import HOST, current_broker, piece_rows, to_host
from sv_pgs.model_acceptance import FIT_FAILED, FitCertificate
from sv_pgs.posterior_chains import Posterior, sample_further
from sv_pgs.progress import log, timing
from sv_pgs.side_by_side import BlockWork, joined, shares
from sv_pgs.store_block_source import GenotypeSufficientStatistics, TieGroups
from sv_pgs.trait_data import DualGaussian, Trait, moment_starts

_EPSILON = float(np.finfo(np.float64).eps)
_FLOAT_BYTES = np.dtype(np.float64).itemsize


@dataclass(frozen=True)
class FullDataFit:
    gaussian: DualGaussian
    hyperparameters: tuple[SavedLaw, ...]
    noise_variance: F64Array
    certificate: FitCertificate
    # Each member's mean, and the covariate coefficients there.
    member_mean: F64Array
    covariate_coefficients: F64Array
    working_bytes: int
    # Per model: a binary one's covariate terms and training-row predictor moments, None for a quantitative one.
    binary_components: tuple[BinaryComponent | None, ...]
    # Per model: its posterior with K draws of it, what its chains left (``posterior_chains``). ``member_mean`` and ``noise_variance`` are its own.
    posteriors: tuple[Posterior, ...]


@dataclass(frozen=True)
class FittedPeople:
    """What a yes/no trait's fit says about the people of its group, for ``related_traits``: the mean of each one's ``genetic`` score, and for those who count for the trait that of
    the whole ``predictor``, its ``variance`` and the likelihood's ``weights``, the last two 0 for the others."""

    genetic: F64Array
    predictor: F64Array
    variance: F64Array
    weights: F64Array


@dataclass(frozen=True)
class ModelFit:
    """One model's finished fit, as ``stage2_wiring.fit_models`` collects them. ``people``: of a yes/no trait with a genetic column."""

    scoring: ScoringModel
    noise: float
    hyperparameters: SavedLaw
    certificate: FitCertificate
    people: FittedPeople | None = None


GivenLaw = Callable[[I64Array, F64Array, F64Array], Nodes]
"""A law from outside for the records of a fit, given their rows in the store, their standard deviations in codes and the shares of their variances that the covariates leave among the trait's people."""


def fit_from_samples(
    gaussian: DualGaussian, statistics: GenotypeSufficientStatistics, own: GenotypeSufficientStatistics, places: I64Array, law: LawColumns, columns: OwnColumns, scale: F64Array, *,
    draw_count: int, working_bytes: int, seed: int, folder: Path, given: GivenLaw | None = None, begun: Ended | None = None,
) -> FullDataFit:
    """The fit of ``gaussian``'s only trait on the records of ``statistics``, those of its group. ``own``: Stage 0's statistics of the trait's own people, whose records have these ``places`` among the
    group's. ``columns`` and the log ``scale``, of every record of the group, are what the law is learned over (``law.at``). With a ``given`` law nothing is learned, and there is no verdict on it.
    ``begun``: how an earlier fit of the trait on some of these people ended."""
    moment, = moment_starts(own, np.zeros(own.ties.member_count), gaussian.training_counts)
    trait = Trait.of(gaussian, statistics, moment, places)
    began, before = time.perf_counter(), gaussian.count.passes
    known, stood = None if begun is None else begun.law_over(law), {}
    if known is not None:
        log(f"the effects' law is the one that {begun.model.model_names[begun.index]} had in the first fit, and its chains go on from where they stood")
        seed ^= 1  # with the first fit's own random numbers they would take the same steps again
        chains = law_learning.holding(trait, columns, scale, known.numbers, seed=seed)
        stood["stood"] = begun.stood(np.asarray(statistics.active_rows, dtype=np.int64), np.asarray(statistics.scales, dtype=np.float64))
        saved, verdict, settled, notes = known, None, True, ()
    elif given is None:
        learned = law_learning.learn(trait, columns, scale, seed=seed, known=law.known)
        saved, verdict, chains = _saved(law, learned), learned.verdict, learned.chains
        chains.hold_at(saved.numbers)
        settled, notes = verdict.settled, (*verdict.reasons, *([f"the data leave its scores open: {verdict.remark}"] if verdict.remark else []))
        timing("law_learning", time.perf_counter() - began, models=1, reads=gaussian.count.passes - before)
    else:
        held = given(np.asarray(statistics.active_rows, dtype=np.int64), np.asarray(statistics.scales, dtype=np.float64), trait.squares / trait.people)
        chains = law_learning.under(trait, held, seed=seed)
        saved, verdict, settled, notes = SavedLaw.none(), None, True, ("its law of effects was given, not learned",)
    began, before = time.perf_counter(), gaussian.count.passes
    draws = _filed((statistics.ties.member_count, draw_count), np.float32, folder)
    posterior = sample_further(chains, draws, seed, **stood)
    timing("posterior_chains", time.perf_counter() - began, models=1, reads=gaussian.count.passes - before)
    alpha = trait.covariate_coefficients(posterior.mean)
    if posterior.error > 1.0 / draw_count:
        notes += (f"its chains leave an error of {posterior.error:.2g} of its score's variance, more than the {1.0 / draw_count:.2g} that its draws have",)
    return FullDataFit(
        gaussian=gaussian, hyperparameters=(saved,), noise_variance=np.array([posterior.noise]), member_mean=posterior.mean[:, None], covariate_coefficients=alpha[:, None],
        working_bytes=working_bytes, binary_components=(None,), posteriors=(posterior,),
        certificate=FitCertificate.of(verdict, settled=settled, notes=notes, chains_error=posterior.error),
    )


def _saved(law: LawColumns, learned: law_learning.Learned) -> SavedLaw:
    # A column with a published prior always counts as one that matters, whatever the trait says of it.
    published = ~np.isnan(law.known[0, len(TRAIT) : len(TRAIT) + len(law.names)])
    if published.any():
        log(f"the effects' law has a published prior for {', '.join(np.array(law.names)[published])}")
    for start, own in zip(law_learning.STARTS, learned.laws, strict=True):
        log(f"the effects' law from the start {start}: {', '.join(f'{name} {number:.3g}' for name, number in zip(TRAIT, own['numbers']))}; "
            f"columns that matter: {', '.join(f'{name} ({chance:.0%})' for name, chance in zip(law.names, np.where(published, 0.0, own['matters'])) if chance > 0.5) or 'none'}")
    told = learned.verdict
    log(f"the effects' law {'has settled' if told.settled else 'has not settled: ' + '; '.join(told.reasons)}; from the first to the second half of the counted reads the score changed by {told.change:.2g} "
        f"of r2 ({told.change_error:.1g} either way; correlation {told.alike:.3f}) and that of one start by {told.moved:.2g} at most; the starts are {told.apart:.2g} of r2 apart, a law lies {told.away:.2g} "
        f"steps from its last round at most, and in the last quarter of the rounds a number went {told.drift:.2g} standard errors")
    return SavedLaw(
        starts=np.array(law_learning.STARTS), columns=np.array(law.names), means=law.means, spreads=law.spreads, level=np.array([law.level]),
        numbers=np.stack([own["numbers"] for own in learned.laws]), matters=np.stack([own["matters"] for own in learned.laws]), factors=np.stack([factors(own).T for own in learned.laws]),
        prior=learned.laws[0]["prior"].T, by_round=np.stack([own["by_round"] for own in learned.laws]),
    )


def _draw_tiles(law: SampledDraws, first: int, last: int, working_bytes: int, beside: int = 0) -> Iterator[tuple[slice, F64Array]]:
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


def _filed(shape: tuple[int, ...], dtype: Any, folder: Path | None) -> np.ndarray:
    """An array in a nameless file in ``folder`` (None: the system's for such files): its rows take room there from when they are written, and memory only while there is
    some to spare. The file goes with the array."""
    with tempfile.TemporaryFile(dir=folder) as file:
        return np.asarray(np.memmap(file, dtype=dtype, mode="w+", shape=shape))


def _rows_of(values: np.ndarray, rows: I64Array, working_bytes: int, folder: Path | None) -> np.ndarray:
    """``values[rows]`` in a file of its own (``_filed``)."""
    own, step = _filed((rows.size, values.shape[1]), values.dtype, folder), piece_rows(np, values.itemsize * values.shape[1], rows.size, working_bytes)
    for start in range(0, rows.size, step):
        own[start : start + step] = values[rows[start : start + step]]
    return own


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


@dataclass(frozen=True)
class CovariateFit:
    """The covariates' own least squares on one model's training rows.

    ``degrees`` is n - rank(C), by the rank of the covariates themselves rather than their column count, and
    ``noise`` the residual sum of squares over it. ``explained`` is whether the residual is zero to the covariates'
    own numerical rank tolerance, max(n, k) eps ||y||: nothing is then left for a genetic model to explain. ``spread`` S has
    S S' = (C'C)^+, the coefficients' covariance at unit noise."""

    alpha: F64Array
    noise: float
    degrees: int
    explained: bool
    spread: F64Array


def covariate_least_squares(covariates: F64Array, targets: F64Array) -> CovariateFit:
    left, singular, right = column_space(covariates)
    inverse = right / singular
    alpha = inverse @ (left.T @ targets)
    residual = targets - covariates @ alpha
    residual_sum = float(residual @ residual)
    degrees = int(targets.shape[0]) - singular.size
    resolution = max(covariates.shape) * _EPSILON * float(np.linalg.norm(targets))
    return CovariateFit(
        spread=inverse,
        alpha=alpha,
        noise=residual_sum / degrees if degrees > 0 else np.inf,
        degrees=degrees,
        explained=residual_sum <= resolution * resolution,
    )


def null_genetic_model(covariate_fit: CovariateFit, draw_count: int, reason: str) -> ModelFit:
    """The model of a training set with no genetic column to fit: the covariates alone, and no variant.

    It is the fit's answer, not a failure: every record's reliability can be zero, every candidate monomorphic on these
    rows, or the targets explained by the covariates to working precision; ``reason`` says which case it was. The noise
    variance is the covariates' residual variance as computed, 0 where they span the targets."""
    scoring = ScoringModel(
        store_rows=np.zeros(0, dtype=np.int64),
        signed_means=np.zeros(0),
        signed_scales=np.zeros(0),
        coefficients=np.zeros(0),
        posterior_draws=SampledDraws(
            effects=np.zeros((0, draw_count), dtype=np.float32), mean=np.zeros(0), variance=np.zeros(0), positive=np.zeros(0), prior_variance=np.zeros(0), key=(0, 0),
        ),
        alpha=covariate_fit.alpha,
        trait_type=TraitType.QUANTITATIVE,
        predictive_intercept_shift=0.0,
        genetic_variance=0.0,
        # No genetic draw moves the covariates: every draw's conditional mean is alpha, and their covariance is the
        # least squares' own, sigma^2 (C'C)^+.
        covariate_draws=np.repeat(covariate_fit.alpha[:, None], draw_count, axis=1),
        covariate_spread=np.sqrt(covariate_fit.noise) * covariate_fit.spread if np.isfinite(covariate_fit.noise) else np.zeros((covariate_fit.alpha.size, 0)),
    )
    return ModelFit(
        scoring=scoring, noise=covariate_fit.noise, hyperparameters=SavedLaw.none(), certificate=FitCertificate(settled=True, notes=(reason,), found_nothing=True),
    )


def null_binary_model(covariates: F64Array, labels: F64Array, draw_count: int, reason: str) -> ModelFit:
    """A binary training set with no genetic column to fit: the covariates alone
    (``binary_likelihood.fit_binary_covariates``: q(alpha) Gaussian at its fixed point), its predictive's
    intercept shift calibrated to the training prevalence."""
    state, ascent = fit_binary_covariates(covariates, labels, 0.5 / draw_count)
    alpha, covariance = state.detail
    spread = covariance_root(covariance)
    log(f"stage2 wiring: null binary genetic model ({reason}); the covariates alone, objective {ascent.bound:.6g}")
    base = null_genetic_model(
        CovariateFit(alpha=alpha, noise=1.0, degrees=labels.shape[0] - covariates.shape[1], explained=False, spread=spread),
        draw_count, reason,
    )
    scoring = dataclasses.replace(
        base.scoring, trait_type=TraitType.BINARY, covariate_spread=spread,
        predictive_intercept_shift=predictive_intercept_shift(state.mean, state.variance, labels),
    )
    return dataclasses.replace(base, scoring=scoring, noise=1.0)


def failed_model(trait_type: TraitType, covariate_count: int, draw_count: int, cause: Exception | str) -> ModelFit:
    """The place of a model whose fit failed, so that the request still returns one fit per model: no effect, not even the
    covariates', not settled, and ``cause`` as its note, by which ``model_acceptance`` knows it. It is saved
    and never scored."""
    reason = str(cause) or type(cause).__name__  # Python's own MemoryError says nothing
    log(f"stage2 wiring: {FIT_FAILED}{reason}")
    nothing = CovariateFit(alpha=np.zeros(covariate_count), noise=0.0, degrees=0, explained=False, spread=np.zeros((covariate_count, 0)))
    empty = null_genetic_model(nothing, draw_count, f"{FIT_FAILED}{reason}")
    return dataclasses.replace(
        empty, scoring=dataclasses.replace(empty.scoring, trait_type=trait_type), certificate=dataclasses.replace(empty.certificate, settled=False),
    )
