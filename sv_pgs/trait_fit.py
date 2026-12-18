"""One trait's fit, from the law of its effects to its finished model.

The law is learned from samples of the effects, or given. Nothing is solved or searched. Stage 0's moments say how large the noise and the effects are at first. The chains of two
starts that lie far from each other read the genotypes together and learn a law each (``law_learning``), and ``settled`` says whether they agree. The same chains go on under
these laws for the means, the draws and the intervals (``posterior_chains``). ``scoring_models`` makes of them what a score needs.

A trait without a genetic column has the covariates alone (``null_genetic_model``, ``null_binary_model``), and one whose fit failed a model without any effect (``failed_model``)."""
from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import tempfile
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from sv_pgs import law_learning
from sv_pgs._typing import BoolArray, F64Array, I64Array, NDArray
from sv_pgs.annotation_design import LawColumns
from sv_pgs.binary_likelihood import BinaryComponent, fit_binary_covariates, predictive_intercept_shift, shared_genetic_variance
from sv_pgs.config import TraitType
from sv_pgs.covariates import column_space, covariance_root
from sv_pgs.draw_laws import SampledDraws, seed_key
from sv_pgs.effect_law import TRAIT, Nodes, OwnColumns, SavedLaw, factors
from sv_pgs.fast_scoring import ScoringModel
from sv_pgs.finished import named_digest
from sv_pgs.first_fit import Ended
from sv_pgs.host_kernels import row_sums
from sv_pgs.memory_broker import HOST, current_broker, piece_rows, to_host
from sv_pgs.model_acceptance import FIT_FAILED, SIZE_OPEN
from sv_pgs.posterior_chains import Posterior, sample_further
from sv_pgs.progress import log, timing
from sv_pgs.settled import Verdict
from sv_pgs.side_by_side import BlockWork, joined, shares
from sv_pgs.store_block_source import GenotypeSufficientStatistics, TieGroups
from sv_pgs.trait_data import DualGaussian, Trait, moment_starts

_EPSILON = float(np.finfo(np.float64).eps)
_FLOAT_BYTES = np.dtype(np.float64).itemsize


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
    law_change: F64Array
    law_change_error: F64Array
    law_alike: F64Array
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


LAW_TERMS = {
    "law_apart": "apart", "law_apart_error": "error", "law_evidence": "evidence", "law_chance": "chance", "law_change": "change", "law_change_error": "change_error", "law_alike": "alike",
    "law_drift": "drift",
}
"""The certificate's terms of a learned law, and which numbers of its ``Verdict`` they are."""


def law_terms(verdicts: Sequence[Verdict | None]) -> dict[str, F64Array]:
    return {term: np.array([np.nan if verdict is None else getattr(verdict, name) for verdict in verdicts], dtype=np.float64) for term, name in LAW_TERMS.items()}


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
    prior_digest: str
    people: FittedPeople | None = None


def prior_schema_digest(
    *, nodes: F64Array, floor: F64Array, top: F64Array, class_index: I64Array, offsets: F64Array, rows: I64Array,
    annotations: str = "", annotation_names: Sequence[str] = (), codes_per_unit: NDArray | None = None, log_reliability: F64Array | None = None,
) -> str:
    """The prior's schema, which its fitted coefficients do not carry: the lattice its density is written on, the
    variant class of each row the prior covers, those rows in the store, the offset each one was given, and the
    digest of the annotation design theta multiplies (its columns by name), and the covered rows' encoding scales and log
    reliabilities. Without it the saved hyperparameters name no density
    (``artifact.Provenance.prior_digest``). Empty arrays for a model with no prior at all (the null genetic model)."""
    return named_digest({
        "nodes": nodes, "floor": floor, "top": top, "class_index": class_index, "offsets": offsets, "rows": rows,
        "annotations": annotations,
        "annotation_names": np.array(list(annotation_names), dtype=str),
        **({} if codes_per_unit is None else {"codes_per_unit": codes_per_unit}),
        **({} if log_reliability is None else {"log_reliability": log_reliability}),
    })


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
        settled, notes = verdict.settled, (*verdict.reasons, *([SIZE_OPEN + verdict.remark] if verdict.remark else []))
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
    return FullDataFit(
        gaussian=gaussian, hyperparameters=(saved,), noise_variance=np.array([posterior.noise]), member_mean=posterior.mean[:, None], covariate_coefficients=alpha[:, None],
        working_bytes=working_bytes, binary_components=(None,), posteriors=(posterior,),
        certificate=FitCertificate.without_search(
            draw_count, settled, notes, state_digest([posterior.mean, saved.numbers, np.array([posterior.noise]), alpha, posterior.variance, posterior.draws]), verdict, posterior.error,
        ),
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


_HASHED = 1 << 20
"""The bytes that ``state_digest`` takes at once where rows are shorter. They take about a millisecond, a call one or two thousandths of that; and Python runs on in other threads meanwhile."""


def state_digest(parts: Sequence[F64Array]) -> np.ndarray:
    """SHA-256 over the returned state's arrays, in order (each one's dtype, shape and bytes), as 32 uint8: what the
    certificate is bound to, so a reader can check that the diagnostics it holds are the ones of the model it scores."""
    digest = hashlib.sha256()
    for part in parts:
        array = np.atleast_1d(np.asarray(part))
        digest.update(f"{np.dtype(np.float64).str}{array.shape}".encode())
        # Never all of it a second time: some have a row as long as the records, others as many rows as there are records.
        rows = array if array.ndim > 1 else array[None]
        step = max(1, _HASHED // (_FLOAT_BYTES * max(1, rows[0].size))) if len(rows) else 1
        for start in range(0, len(rows), step):
            digest.update(np.ascontiguousarray(rows[start : start + step], dtype=np.float64))
    return np.frombuffer(digest.digest(), dtype=np.uint8).copy()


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
    # The covariates' least squares is exact, and there is no effect.
    certificate = FitCertificate.without_search(draw_count, True, (reason,), state_digest([covariate_fit.alpha, np.array([covariate_fit.noise])]), effective=0.0)
    return ModelFit(
        scoring=scoring,
        noise=covariate_fit.noise,
        hyperparameters=SavedLaw.none(),
        certificate=certificate,
        prior_digest=prior_schema_digest(
            nodes=np.zeros(0), floor=np.zeros(0), top=np.zeros(0), class_index=np.zeros(0, np.int64),
            offsets=np.zeros(0), rows=np.zeros(0, np.int64),
        ),
    )


def null_binary_model(covariates: F64Array, labels: F64Array, draw_count: int, reason: str) -> ModelFit:
    """A binary training set with no genetic column to fit: the covariates alone
    (``binary_likelihood.fit_binary_covariates``: q(alpha) Gaussian at its fixed point), its predictive's
    intercept shift calibrated to the training prevalence. The certificate is the null genetic model's, with the sites'
    remaining gain as the likelihood's pending one."""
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
    certificate = dataclasses.replace(base.certificate, noise_gain=np.array([ascent.pending]))
    return dataclasses.replace(base, scoring=scoring, noise=1.0, certificate=certificate)


def failed_model(trait_type: TraitType, covariate_count: int, draw_count: int, cause: Exception | str) -> ModelFit:
    """The place of a model whose fit failed, so that the request still returns one fit per model: no effect, not even the
    covariates', its outer criterion unmet and ``cause`` as its refusal, by which ``model_acceptance`` knows it. It is saved
    and never scored."""
    reason = str(cause) or type(cause).__name__  # Python's own MemoryError says nothing
    log(f"stage2 wiring: {FIT_FAILED}{reason}")
    nothing = CovariateFit(alpha=np.zeros(covariate_count), noise=0.0, degrees=0, explained=False, spread=np.zeros((covariate_count, 0)))
    empty = null_genetic_model(nothing, draw_count, f"{FIT_FAILED}{reason}")
    return dataclasses.replace(
        empty, scoring=dataclasses.replace(empty.scoring, trait_type=trait_type),
        certificate=dataclasses.replace(empty.certificate, prior_settled=np.zeros(1, dtype=bool), outer_criterion_met=np.zeros(1, dtype=bool)),
    )
