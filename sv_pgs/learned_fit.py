"""A measured trait's fit from samples of its effects: the law they follow, learned or given, and the posterior under it.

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
from sv_pgs.effect_law import TRAIT, Nodes, OwnColumns, SavedLaw, factors
from sv_pgs.first_fit import Ended
from sv_pgs.model_acceptance import SIZE_OPEN
from sv_pgs.posterior_chains import sample_further
from sv_pgs.progress import log, timing
from sv_pgs.store_block_source import GenotypeSufficientStatistics
from sv_pgs.trait_data import DualGaussian, Trait, moment_starts
from sv_pgs.trait_fit import FitCertificate, FullDataFit, _filed, state_digest

GivenLaw = Callable[[I64Array, F64Array, F64Array], Nodes]
"""A law from outside for the records of a fit, given their rows in the store, their standard deviations in codes and the shares of their variances that the covariates leave among the trait's people."""


def fit_from_samples(
    gaussian: DualGaussian, statistics: GenotypeSufficientStatistics, own: GenotypeSufficientStatistics, places: I64Array, law: LawColumns, columns: OwnColumns, scale: F64Array, *,
    draw_count: int, working_bytes: int, seed: int, folder: Path, given: GivenLaw | None = None, begun: Ended | None = None, known: float = 0.0,
) -> FullDataFit:
    """The fit of ``gaussian``'s only trait on the records of ``statistics``, those of its group. ``own``: Stage 0's statistics of the trait's own people, whose records have these ``places`` among the
    group's. ``columns`` and the log ``scale``, of every record of the group, are what the law is learned over (``law.at``). With a ``given`` law nothing is learned, and there is no verdict on it.
    ``begun``: how an earlier fit of the trait on some of these people ended. ``known``: the variance that published scores explain (``Trait.known``)."""
    moment, = moment_starts(own, np.zeros(own.ties.member_count), gaussian.training_counts)
    trait = Trait.of(gaussian, statistics, moment, places, known=known)
    began, before = time.perf_counter(), gaussian.count.passes
    earlier, stood = None if begun is None else begun.law_over(law), {}
    if earlier is not None:
        log(f"the effects' law is the one that {begun.model.model_names[begun.index]} had in the first fit, and its chains go on from where they stood")
        seed ^= 1  # with the first fit's own random numbers they would take the same steps again
        chains = law_learning.holding(trait, columns, scale, earlier.numbers, seed=seed)
        stood["stood"] = begun.stood(np.asarray(statistics.active_rows, dtype=np.int64), np.asarray(statistics.scales, dtype=np.float64))
        saved, verdict, settled, notes = earlier, None, True, ()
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
        gaussian=gaussian, prior=None, hyperparameters=(saved,), noise_variance=np.array([posterior.noise]), member_mean=posterior.mean[:, None], covariate_coefficients=alpha[:, None],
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
