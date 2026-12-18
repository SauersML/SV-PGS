"""A trait's fit from samples of its effects: the law they follow, learned or given, and the posterior under it.

Nothing is solved or searched. Stage 0's moments say how large the noise and the effects are at first. The chains of two starts that lie far from each other read the genotypes together and learn a law
each (``law_learning``), and ``settled`` says whether they agree. The same chains go on under these laws for the means, the draws and the intervals (``posterior_chains``). After a fit on most of the
same people nothing is learned again: that one's law holds, and its chains go on (``first_fit``)."""
from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

from sv_pgs import law_learning
from sv_pgs._typing import F64Array, I64Array
from sv_pgs.annotation_design import LawColumns
from sv_pgs.binary_likelihood import BernoulliSites, BinaryComponent
from sv_pgs.dual_solve import DualGaussian
from sv_pgs.effect_law import TRAIT, Nodes, OwnColumns, SavedLaw, factors
from sv_pgs.first_fit import Ended
from sv_pgs.full_data_fit import FitCertificate, FullDataFit, _filed, state_digest
from sv_pgs.memory_broker import to_host
from sv_pgs.model_acceptance import SIZE_OPEN
from sv_pgs.posterior_chains import Posterior, sample_further
from sv_pgs.progress import log, timing
from sv_pgs.store_block_source import GenotypeSufficientStatistics
from sv_pgs.trait_data import Trait, moment_starts, moments_on_log_odds

GivenLaw = Callable[[I64Array, F64Array, F64Array], Nodes]
"""A law from outside for the records of a fit, given their rows in the store, their standard deviations in codes and the shares of their variances that the covariates leave among the trait's people."""


def fit_from_samples(
    gaussian: DualGaussian, statistics: GenotypeSufficientStatistics, own: GenotypeSufficientStatistics, places: I64Array, law: LawColumns, columns: OwnColumns, scale: F64Array, *,
    draw_count: int, working_bytes: int, seed: int, folder: Path, given: GivenLaw | None = None, begun: Ended | None = None, labels: F64Array | None = None,
) -> FullDataFit:
    """The fit of ``gaussian``'s only trait on the records of ``statistics``, those of its group. ``own``: Stage 0's statistics of the trait's own people, whose records have these ``places`` among the
    group's. ``columns`` and the log ``scale``, of every record of the group, are what the law is learned over (``law.at``). With a ``given`` law nothing is learned, and there is no verdict on it.
    ``begun``: how an earlier fit of a measured trait on some of these people ended. ``labels``: a yes/no trait's zeros and ones, which are also the values that ``gaussian`` and ``own`` have of it. Its
    effects are on the log odds."""
    moment, = moment_starts(own, np.zeros(own.ties.member_count), gaussian.training_counts)
    if labels is not None:
        moment = moments_on_log_odds(moment, BernoulliSites.start(labels, np.asarray(to_host(gaussian.training))[:, 0] > 0.0))
    trait = Trait.of(gaussian, statistics, moment, places, labels)
    began, before = time.perf_counter(), gaussian.count.passes
    known, stood = None if begun is None else begun.law_over(law), {}
    if known is not None:
        log(f"the effects' law is the one that {begun.model.model_names[begun.index]} had in the first fit, and its chains go on from where they stood")
        seed ^= 1  # with the first fit's own random numbers they would take the same steps again
        chains = law_learning.holding(trait, columns, scale, known.numbers, seed=seed)
        stood["stood"] = begun.stood(np.asarray(statistics.active_rows, dtype=np.int64), np.asarray(statistics.scales, dtype=np.float64))
        saved, verdict, settled, notes = known, None, True, ()
    elif given is None:
        learned = law_learning.learn(trait, columns, scale, seed=seed)
        saved, verdict, chains = _saved(law, learned), learned.verdict, learned.chains
        del learned  # with the effects' means, which nobody here asks for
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
    people = None if posterior.log_odds is None else _people(trait, posterior)
    alpha = trait.covariate_coefficients(posterior.mean) if people is None else people.alpha
    return FullDataFit(
        gaussian=gaussian, prior=None, hyperparameters=(saved,), noise_variance=np.array([posterior.noise]), member_mean=posterior.mean[:, None], covariate_coefficients=alpha[:, None],
        working_bytes=working_bytes, binary_components=(people,), posteriors=(posterior,),
        certificate=FitCertificate.without_search(
            draw_count, settled, notes, state_digest([posterior.mean, saved.numbers, np.array([posterior.noise]), alpha, posterior.variance, posterior.draws]), verdict, posterior.error,
        ),
    )


def _people(trait: Trait, posterior: Posterior) -> BinaryComponent:
    """The covariates and the people of a yes/no trait under its ``posterior``: one read of the genotypes."""
    odds, covariates, counted = posterior.log_odds, np.asarray(trait.gaussian.adjusted.own, dtype=np.float64), trait.counted
    genetic = np.asarray(to_host(trait.scores(posterior.mean[:, None])), dtype=np.float64)[:, 0]
    covariance = odds.factor @ odds.factor.T
    alpha, own = odds.anchor - covariance @ (covariates.T @ (odds.weights * genetic)), np.square(covariates[counted] @ odds.factor).sum(axis=1)
    return BinaryComponent(
        alpha=alpha, anchor=odds.anchor, weights=odds.weights, covariance=covariance, predictor_mean=(trait.outside + covariates @ alpha + genetic)[counted],
        predictor_variance=odds.variance[counted] + own, covariate_variance=own, labels=trait.labels[counted], genetic=genetic,
    )


def _saved(law: LawColumns, learned: law_learning.Learned) -> SavedLaw:
    for start, own in zip(law_learning.STARTS, learned.laws, strict=True):
        log(f"the effects' law from the start {start}: {', '.join(f'{name} {number:.3g}' for name, number in zip(TRAIT, own['numbers']))}; "
            f"columns that matter: {', '.join(f'{name} ({chance:.0%})' for name, chance in zip(law.names, own['matters']) if chance > 0.5) or 'none'}")
    told = learned.verdict
    log(f"the effects' law {'has settled' if told.settled else 'has not settled: ' + '; '.join(told.reasons)}; from the first to the second half of the counted reads the score changed by {told.change:.2g} "
        f"of r2 ({told.change_error:.1g} either way; correlation {told.alike:.3f}) and that of one start by {told.moved:.2g} at most; the starts are {told.apart:.2g} of r2 apart, a law lies {told.away:.2g} "
        f"steps from its last round at most, and in the last quarter of the rounds a number went {told.drift:.2g} standard errors")
    return SavedLaw(
        starts=np.array(law_learning.STARTS), columns=np.array(law.names), means=law.means, spreads=law.spreads, level=np.array([law.level]),
        numbers=np.stack([own["numbers"] for own in learned.laws]), matters=np.stack([own["matters"] for own in learned.laws]), factors=np.stack([factors(own).T for own in learned.laws]),
        prior=learned.laws[0]["prior"].T, by_round=np.stack([own["by_round"] for own in learned.laws]),
    )
