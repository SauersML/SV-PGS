"""How much published scores count for each trait of a fit, learned from the trait's own people before its effects are.

A published score is a number of each person that effects found in other people give. With the scores h_s of S studies a trait's value, a yes/no one's log odds, is

    covariates + sum over s of w_s h_s + the genotypes times what the trait's own effects are beyond that.

A hundred cases among 100,000 people say next to nothing about a hundred thousand effects, but they do say how large one number is. The other effects are learned as those of any trait, from what the scores
leave: a measured trait's values less them, a yes/no trait's likelihood about them (``law_learning.Trait.outside``).

A weight, per standard deviation of its score, is 0 or from a normal distribution around 0. How often it is 0 and how wide the others are is learned over all traits and scores together, so among many
studies of something else each costs little. ``sv-pgs fit --published-score`` takes each score as one more covariate instead (``sv_pgs.published_parts``), whose weight can't be 0. The people of a study must not be among the fit's: their own noise is in its effects, and the weight would be too large."""
from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import numpy as np
from scipy.special import expit

from sv_pgs._typing import BoolArray, F64Array
from sv_pgs.binary_likelihood import LOGISTIC_VARIANCE, training_prevalence
from sv_pgs.yes_no_terms import Reference, about

# A study with 10,000 cases explains .13 of a log odds variance of .65, .29 squared, where 5,300 variants act (benchmarks/few_cases_sources.py).
WIDE = 0.3
"""The standard deviation of a weight that isn't 0, before any is seen: a score that explains .09 of a measured trait, or of a variance of 1 on the log odds."""

# The fewest whole degrees of freedom with which the widths have a mean and a weight, by Student's law, a variance well inside them.
WORTH = 4.0
"""How many weights that belief counts for."""

# How long the sampler of the weights runs, chosen by hand: end it by its own error, once that is small against the weights' spread.
SWEEPS, BETWEEN = 1_000, 10
"""The sweeps over all weights before those that count, and from one draw to the next."""


class Said(NamedTuple):
    """What a trait's people say about its weights w: their log likelihood is ``pull`` w - w ``square`` w / 2, each weight per standard deviation of its score among all people of the fit. ``unit`` is what
    a weight of 1 is on the trait's own values."""

    pull: F64Array
    square: F64Array
    unit: float


class Weights(NamedTuple):
    """Of each trait and score: the ``mean`` weight, ``draws`` of it [traits, scores, draws] and the ``chance`` that it isn't 0, on the trait's own values or log odds and per unit of the score as given."""

    mean: F64Array
    draws: F64Array
    chance: F64Array


def spread_of(scores: F64Array) -> F64Array:
    """The scores' standard deviations, 1 for one that is the same for everybody."""
    spread = scores.std(axis=0)
    return np.where(spread > np.finfo(np.float64).eps * np.abs(scores).max(axis=0, initial=0.0), spread, 1.0)


def said(values: F64Array, covariates: F64Array, scores: F64Array, counted: BoolArray, yes_no: bool) -> Said:
    """``values`` of a trait by person of the fit, zeros and ones for a ``yes_no`` one, ``covariates`` with the intercept in their span, and published ``scores`` [people, scores]. Only the people who
    are ``counted`` say anything."""
    columns = scores / spread_of(scores)
    return _of_labels(values, covariates, columns, counted) if yes_no else _of_values(values[counted], covariates[counted], columns[counted])


def _of_values(values: F64Array, covariates: F64Array, columns: F64Array) -> Said:
    """With the noise that the best weights leave."""
    root = np.linalg.qr(covariates)[0]
    left, columns = values - root @ (root.T @ values), columns - root @ (root.T @ columns)
    people = values.size - np.linalg.matrix_rank(covariates)
    unit = float(np.sqrt(left @ left / people))
    if unit == 0.0:
        return Said(np.zeros(columns.shape[1]), np.zeros((columns.shape[1], columns.shape[1])), 1.0)
    pull, square = columns.T @ left / unit, columns.T @ columns
    best = np.linalg.solve(square + np.eye(pull.size) / WIDE**2, pull)
    noise = float(np.square(left / unit - columns @ best).sum()) / people
    return Said(pull / noise, square / noise, unit)


def _of_labels(labels: F64Array, covariates: F64Array, columns: F64Array, counted: BoolArray) -> Said:
    """The parabola at the best weights beside a normal prior of the width ``WIDE``, which is there however few the cases are."""
    signs, prevalence = 2.0 * labels[counted] - 1.0, training_prevalence(labels[counted])
    level, weak = np.log(prevalence) - np.log1p(-prevalence), 1.0 / (np.count_nonzero(counted) * LOGISTIC_VARIANCE)

    def at(weights: F64Array) -> tuple[Reference, float]:
        reference = about(labels, covariates, columns @ weights, counted)
        predictor = reference.predictor[counted]
        likelihood = -np.logaddexp(0.0, -signs * predictor).sum() - 0.5 * weak * np.square(predictor - level).sum()
        return reference, float(likelihood) - 0.5 * float(weights @ weights) / WIDE**2

    weights = np.zeros(columns.shape[1])
    reference, height = at(weights)
    while True:
        weighed = reference.weights[:, None] * columns
        shared = reference.factor.T @ (covariates.T @ weighed)
        square, pull = columns.T @ weighed - shared.T @ shared, columns.T @ reference.pull
        slope = pull - weights / WIDE**2
        step = np.linalg.solve(square + np.eye(weights.size) / WIDE**2, slope)
        if step @ slope <= np.sqrt(np.finfo(np.float64).eps):  # twice what a whole step gains, in nats
            return Said(pull + square @ weights, square, 1.0)
        while (there := at(weights + step))[1] < height * (1.0 + np.finfo(np.float64).eps * signs.size):
            step = 0.5 * step
        weights, (reference, height) = weights + step, there


def weights_of(asked: Sequence[Said], scores: F64Array, draws: int, seed: int) -> Weights:
    """The weights of all traits together, given what each one's people ``said`` about the same ``scores``. Sampled: each weight given the others, then how often one isn't 0 and how wide those are."""
    pull, square = np.stack([one.pull for one in asked]), np.stack([one.square for one in asked])
    (traits, studies), rng = pull.shape, np.random.default_rng(seed)
    own = np.einsum("tss->ts", square)
    weights, often, width = np.zeros((traits, studies)), 0.5, WIDE**2
    mean, chance, kept = np.zeros((traits, studies)), np.zeros((traits, studies)), np.empty((traits, studies, draws))
    for sweep in range(SWEEPS + BETWEEN * draws):
        counts = sweep >= SWEEPS
        for study in range(studies):
            left = pull[:, study] - np.einsum("ts,ts->t", square[:, study], weights) + own[:, study] * weights[:, study]
            variance = 1.0 / (own[:, study] + 1.0 / width)
            acts = expit(np.log(often) - np.log1p(-often) + 0.5 * (np.log(variance / width) + variance * left**2))
            drawn = variance * left + np.sqrt(variance) * rng.standard_normal(traits)
            weights[:, study] = np.where(rng.random(traits) < acts, drawn, 0.0)
            if counts:
                mean[:, study] += acts * variance * left
                chance[:, study] += acts
        acting = np.count_nonzero(weights)
        # Away from 0 and 1 by rounding: their logarithms are taken.
        often = float(np.clip(rng.beta(1.0 + acting, 1.0 + weights.size - acting), np.finfo(np.float64).tiny, 1.0 - np.finfo(np.float64).eps))
        width = (WORTH * WIDE**2 + float(np.square(weights).sum())) / rng.chisquare(WORTH + acting)
        if counts and (sweep - SWEEPS) % BETWEEN == BETWEEN - 1:
            kept[:, :, (sweep - SWEEPS) // BETWEEN] = weights
    count, units = BETWEEN * draws, np.array([one.unit for one in asked])[:, None] / spread_of(scores)
    return Weights(mean / count * units, kept * units[:, :, None], chance / count)
