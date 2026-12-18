"""Published scores in a fit: each one's sum for everybody is a covariate, and its weight then goes into the effects of the model that is handed out.

A score h = sum over its records j of p_j s_j, p_j its effect for each code and s_j a person's signed code, comes less its mean and over its standard deviation among the people of the fit. The trait's own
effects are learned beside it, and the weight w with them, as any covariate's coefficient. A model with the effects b_j for each code and the weight w predicts what one with the effects b_j + w p_j and no
such covariate does. So that is what is saved (``folded``): the genetic score has the published part, people are scored without the file, and each draw of the effects has a draw of the weight in it.

The weight can't be 0, so a score that says nothing about a trait costs as much as one more covariate does."""
from __future__ import annotations

import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from sv_pgs._typing import BoolArray, F64Array, I64Array
from sv_pgs.compute_budget import ComputeBudget
from sv_pgs.config import InputError, TraitType
from sv_pgs.covariates import covariate_basis
from sv_pgs.dosage_store import CODES_PER_DOSAGE, DosageStore
from sv_pgs.draw_laws import SampledDraws
from sv_pgs.fast_scoring import SIGNED_CODE_OFFSET, ScoringModel, ScoringPlan, score_genetic
from sv_pgs.model_acceptance import PUBLISHED_ERROR, PUBLISHED_WEIGHT
from sv_pgs.score_files import PublishedScore

_AT_ONCE = 65_536
"""By hand: the records whose draws are moved at once. Nothing depends on it but the memory that this takes, half a megabyte for each draw."""


@dataclass(frozen=True)
class PublishedPart:
    """A published score as the covariate that a fit sees: per signed code of the store's ``rows`` it goes up by ``effects``, and it is 0 where the codes are the ``means`` and ``above`` is taken off."""

    name: str
    rows: I64Array
    effects: F64Array
    means: F64Array
    scales: F64Array
    """The codes' standard deviations among all of the store's people."""
    above: float
    values: F64Array
    """The covariate, by person of the fit."""


def parts_of(scores: Sequence[PublishedScore], store: DosageStore, people: I64Array, budget: ComputeBudget) -> list[PublishedPart]:
    """The ``scores`` for the store's samples ``people``, in the order given, from one read of the store."""
    table, count = store.variant_table, store.n_samples
    kept, models = [], []
    for score in scores:
        codes, squares = (np.asarray(own)[score.rows].astype(np.float64) / count for own in (table.sum_code, table.sum_code2))
        spread = np.sqrt(np.maximum(squares - codes**2, 0.0))
        # A record that is the same for everybody here has no column in a model, and adds the same to everybody.
        varies = spread > np.sqrt(np.finfo(np.float64).eps) * np.maximum(codes, 1.0)
        rows, means, scales, effects = score.rows[varies], codes[varies] - SIGNED_CODE_OFFSET, spread[varies], score.effects[varies] / CODES_PER_DOSAGE
        kept.append((score.name, rows, effects, means, scales))
        models.append(ScoringModel(
            store_rows=rows, signed_means=means, signed_scales=scales, coefficients=effects * scales,
            posterior_draws=SampledDraws(effects=np.zeros((rows.size, 0), dtype=np.float32), mean=np.zeros(rows.size), variance=np.zeros(rows.size), positive=np.zeros(rows.size), prior_variance=np.zeros(rows.size), key=(0, 0)),
            alpha=np.zeros(1), trait_type=TraitType.QUANTITATIVE, predictive_intercept_shift=0.0, genetic_variance=0.0, covariate_draws=np.zeros((1, 0)), covariate_spread=np.zeros((1, 0)),
        ))
    order = np.argsort(people)
    sums = np.empty((people.size, len(scores)))
    sums[order] = score_genetic(store, ScoringPlan.from_models(tuple(models)), budget, people[order], variances=False, reduce=None).means
    parts = []
    for (name, rows, effects, means, scales), own in zip(kept, sums.T, strict=True):
        above, unit = float(own.mean()), float(own.std())
        if not unit > 0.0:
            raise InputError(f"the published score {name} is the same for everybody here, so it says nothing about anybody")
        parts.append(PublishedPart(name=name, rows=rows, effects=effects / unit, means=means, scales=scales, above=above / unit, values=(own - above) / unit))
    return parts


def explained(count: int, covariates: F64Array, columns: BoolArray, targets: F64Array, training: BoolArray) -> F64Array:
    """The variance of each trait [models] that ``count`` scores explain beyond its other covariates among the people it is fitted on. They are the last of the ``covariates`` [people, 1 + k], the
    intercept first, of which each model has its ``columns`` [models, k]. A measured trait's heritability counts it (``Trait.known``). A yes/no trait's is that of its zeros and ones, not the one on the
    log odds that its heritability would count."""
    found = np.empty(len(columns))
    for model, own in enumerate(columns):
        people = training[:, model]
        values, beside = targets[people, model].astype(np.float64), covariates[people][:, np.concatenate([[True], own])]
        values -= values.mean()
        whole, others = (float(np.sum(np.square(covariate_basis(some).columns.T @ values / values.size))) for some in (beside, beside[:, :-count]))
        found[model] = max(whole - others, 0.0)
    return found


def with_published(scoring: Sequence[ScoringModel], parts: Sequence[PublishedPart], terms: Mapping[str, np.ndarray], folder: Path) -> tuple[tuple[ScoringModel, ...], Mapping[str, np.ndarray]]:
    """The models ``scoring``, whose last covariates are the ``parts``, with these in their effects (``folded``), and the certificate's ``terms`` with each weight and its error [models, parts], for
    each standard deviation of the score."""
    if not parts:
        return tuple(scoring), terms
    weight = np.stack([own.alpha[-len(parts):] for own in scoring])
    drawn = np.stack([np.square(own.covariate_draws[-len(parts):] - own.alpha[-len(parts):, None]).mean(axis=1) for own in scoring])
    error = np.sqrt(drawn + np.stack([np.square(own.covariate_spread[-len(parts):]).sum(axis=1) for own in scoring]))
    return tuple(folded(own, parts, folder) for own in scoring), {**terms, PUBLISHED_WEIGHT: weight, PUBLISHED_ERROR: error}


def folded(scoring: ScoringModel, parts: Sequence[PublishedPart], folder: Path) -> ScoringModel:
    """``scoring``, whose last covariates are the ``parts``, without them: what it predicts is the same, but their part is in the effects, and in the draws of these, which are a file in ``folder``."""
    count, draws, stretch = len(parts), scoring.posterior_draws, scoring.draw_spread
    first = scoring.alpha.size - count
    if not (scoring.alpha[first:].any() or scoring.covariate_draws[first:].any() or scoring.covariate_spread[first:].any()):
        return replace(scoring, alpha=scoring.alpha[:first], covariate_draws=scoring.covariate_draws[:first], covariate_spread=scoring.covariate_spread[:first])
    # What is unknown of the weights given the trait's own effects is drawn once for each draw, together with what goes along with it in the other covariates. These keep the rest.
    along = np.linalg.qr(scoring.covariate_spread[first:].T)[0]
    random = np.random.default_rng(np.array(draws.key, dtype=np.uint64)).standard_normal((along.shape[1], draws.draw_count))
    if stretch is not None:  # such draws are taken around their own mean (``related_traits``)
        random = (random - random.mean(axis=1, keepdims=True)) * np.sqrt(draws.draw_count / (draws.draw_count - 1))
    by_direction = scoring.covariate_spread @ along
    covariate_draws, spread = scoring.covariate_draws + by_direction @ random, scoring.covariate_spread - by_direction @ along.T
    weight, weights = scoring.alpha[first:], covariate_draws[first:]
    away = weights - weight[:, None]
    # ``draw_spread`` times a draw's distance from the draws' mean is its distance from the effects, so the weights' own goes in as much larger.
    stretched = away if stretch is None else away / stretch if stretch > 0.0 else np.zeros_like(away)
    rows = np.unique(np.concatenate([scoring.store_rows, *(part.rows for part in parts)]))
    own, places = np.searchsorted(rows, scoring.store_rows), [np.searchsorted(rows, part.rows) for part in parts]
    means, scales, moved = np.empty(rows.size), np.empty(rows.size), np.zeros((rows.size, count))
    for part, place in zip(parts, places, strict=True):
        means[place], scales[place] = part.means, part.scales
    means[own], scales[own] = scoring.signed_means, scoring.signed_scales
    for number, (part, place) in enumerate(zip(parts, places, strict=True)):
        moved[place, number] = part.effects * scales[place]
    # The covariate is 0 at its own means and ``above``; the effects are 0 at the model's.
    apart = np.array([part.effects @ (means[place] - part.means) - part.above for part, place in zip(parts, places, strict=True)])

    def laid(values: np.ndarray) -> F64Array:
        whole = np.zeros(rows.size)
        whole[own] = values
        return whole

    shift, unsure = moved @ weight, np.empty(rows.size)
    coefficients, positive = laid(scoring.coefficients) + shift, laid(draws.positive)
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryFile(dir=folder) as file:
        effects = np.memmap(file, dtype=np.float32, mode="w+", shape=(rows.size, draws.draw_count))
    for start in range(0, rows.size, _AT_ONCE):
        here = slice(start, min(start + _AT_ONCE, rows.size))
        mine = slice(*np.searchsorted(own, (here.start, here.stop)).tolist())
        by_part = moved[here] @ stretched
        values = by_part + shift[here, None]
        values[own[mine] - here.start] += draws.tile(mine.start, mine.stop)
        effects[here], unsure[here] = values, np.square(by_part).mean(axis=1)
        if stretch is not None:
            values = coefficients[here, None] + stretch * (values - values.mean(axis=1, keepdims=True))
        positive[here] = np.where(moved[here].any(axis=1), np.mean(values > 0.0, axis=1), positive[here])
    # A row's number for its random weights stays; those that only a published score has come after all others.
    numbers = np.arange(scoring.store_rows.size, dtype=np.int64) if draws.row_ids is None else np.asarray(draws.row_ids, dtype=np.int64)
    row_ids = np.full(rows.size, -1, dtype=np.int64)
    row_ids[own] = numbers
    row_ids[row_ids < 0] = int(numbers.max(initial=-1)) + 1 + np.arange(rows.size - numbers.size)
    law = replace(
        draws, effects=np.asarray(effects), mean=laid(draws.mean) + shift, variance=laid(draws.variance) + unsure, positive=positive, prior_variance=laid(draws.prior_variance) + shift**2 + unsure, row_ids=row_ids,
        genes=None if draws.genes is None else replace(draws.genes, member=own[draws.genes.member]),
    )
    alpha, covariate_draws = scoring.alpha[:first].copy(), covariate_draws[:first].copy()
    alpha[0] += weight @ apart
    covariate_draws[0] += apart @ weights
    more = 0.0
    if scoring.trait_type == TraitType.BINARY:  # what was unknown of the covariates' part is now of the genetic one, everybody's mean of it
        values = np.stack([part.values for part in parts])
        more = float(np.square(by_direction[first:].T @ values).sum(axis=0).mean())
    return replace(
        scoring, store_rows=rows, signed_means=means, signed_scales=scales, coefficients=coefficients, posterior_draws=law, alpha=alpha, covariate_draws=covariate_draws,
        covariate_spread=spread[:first], genetic_variance=scoring.genetic_variance + more,
    )
