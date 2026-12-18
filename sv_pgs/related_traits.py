"""Yes/no traits of the same people learn from each other, once each has its fit.

A trait with few cases says little about its own effects, and a relative with many cases says more. Every trait e has a fit of its own, with effects b_e and genetic scores g_e
of the group's people. Then trait d's effects become a sum over all traits,

    b_d  ->  a_dd b_d + sum_e a_de b_e,

and what goes with them, the covariates' coefficients, the spread of the draws and the predictive's shift, follows (``with_relatives``). The weights a are learned from the
training people's labels and scores (``seen``, ``combined``). Nobody is held out for it, and nothing is read from the store.

**Who is related.** Residuals of d that go with e's score say that d's true effects lie along b_e. The residuals of two traits also go together because the same people have both, and
b_e was fitted on them: that part follows from the residuals' own correlation and is taken off. So every pair has a measured relation with a known error. A few pairs are relatives, with
weights N(centre, square); how many they are, the centre and the square are learned from all pairs together. Where nothing is shared the weights are next to nothing, and no trait loses.

It is not the best that all data together could give: a fit shrinks away what a trait's own data can't show, also where a relative would have confirmed it. How much is gained, and how
much more there would be, is measured in benchmarks/results/shared_effects and benchmarks/results/related_traits.
"""
from __future__ import annotations

import dataclasses
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numba
import numpy as np
from scipy.stats import norm
from threadpoolctl import threadpool_limits

from sv_pgs._typing import BoolArray, F64Array
from sv_pgs.binary_likelihood import logistic_expectations, predictive_intercept_shift, shared_genetic_variance
from sv_pgs.compiled import compiled, launch
from sv_pgs.covariates import covariate_basis
from sv_pgs.fast_scoring import ScoringModel
from sv_pgs.progress import log
from sv_pgs.trait_fit import FittedPeople

if TYPE_CHECKING:
    from sv_pgs.stage2_wiring import FittedModels

# How long the sampler runs, chosen by hand: end it by its own Monte Carlo error, once that is small against the weights' posterior spread (the seed only names
# its random numbers).
SWEEPS, LEARNING_SWEEPS, BURN, ROUNDS, SEED = 4000, 200, 100, 30, 20261217
"""The sampler's sweeps for the weights, those of each of the ``ROUNDS`` before it that learn how related the traits are, and those that don't count."""
NORMAL_MEDIAN = 0.4549
"""The median of a standard normal value's square."""
# 2^16 effects are added up at once; it changes the memory, the time and the last digits alone.
_ROWS = 1 << 16
"""The effects that are added up at once."""


def odds_per_liability(share: F64Array) -> F64Array:
    """An effect on the liability, of which the ``share`` of cases is the upper end, becomes this many on the log odds, to first order."""
    return norm.pdf(norm.ppf(share)) / (share * (1.0 - share))


@dataclass(frozen=True)
class Pairs:
    """What the finished effects say about every two traits, all [traits, traits] and on the liability scale. ``covariance`` is that of the genetic scores, b_d'G b_e.
    ``met`` [e, d] is b_e'G(true effects of d), measured with the precision ``information`` [d] / b_e'G b_e."""

    covariance: F64Array
    met: F64Array
    information: F64Array


def pairs(covariance: F64Array, cross: F64Array, chance: float, errors: F64Array, slope: F64Array) -> Pairs:
    """From the sums over the people: ``cross`` [e, d] is b_e's_d with d's score s_d, and ``errors`` the covariance of the traits' chance errors, its diagonal the curvature k of each
    likelihood.

    Effects are posterior means, so b_e'G(true effects of e) is b_e'G b_e on average. Then b_e's_e says how much chance error of e went into b_e, and ``errors`` how much of
    that is in d's score. Without it b_e's_d is k_d b_e'G(true effects of d) plus noise: the chance error of d's score, and ``chance``, what the scores of two traits that share nothing
    have in common, per b_e'G b_e."""
    curvature, own = np.diag(errors), np.diag(covariance)
    fitted = np.diag(cross) - curvature * own
    shared = errors / curvature[:, None] * slope[:, None] / slope[None, :]
    return Pairs(covariance, (cross - shared * fitted[:, None]) / curvature[None, :], 1.0 / (1.0 / (curvature * slope**2) + chance))


def beyond_covariates(genetic: F64Array, residual: F64Array, covariates: F64Array, adjusted: BoolArray, counts: BoolArray) -> tuple[F64Array, F64Array]:
    """What the covariates leave of the ``genetic`` scores and of the ``residual`` [people, traits], each trait with those it has ``adjusted`` for [traits, 1 + k], the intercept among them, on the
    people who ``counts`` for it [people, traits]: the scores' sums of products [traits, traits], and the residuals.

    Every trait's likelihood sees the scores beyond its own covariates, on its own people. The sums are those of all traits together, for as many people as there are. To take the covariates of all
    traits out of every score would cost as much of it as they have columns: with copies of their own for a thousand traits, a large part."""
    genetic = genetic - genetic.mean(axis=0)
    covariance, left = genetic.T @ (genetic * counts.sum(axis=1)[:, None]), np.zeros(residual.shape)
    alike: dict[tuple[bytes, bytes], list[int]] = {}
    for trait in range(counts.shape[1]):
        alike.setdefault((adjusted[trait].tobytes(), counts[:, trait].tobytes()), []).append(trait)
    for traits in alike.values():
        rows = np.flatnonzero(counts[:, traits[0]])
        basis = covariate_basis(covariates[np.ix_(rows, np.flatnonzero(adjusted[traits[0]]))]).columns / np.sqrt(rows.size)
        explained, own = basis.T @ genetic[rows], residual[np.ix_(rows, traits)]
        covariance -= len(traits) * (explained.T @ explained)
        left[np.ix_(rows, traits)] = own - basis @ (basis.T @ own)
    return covariance * (len(genetic) / counts.sum()), left


def seen(genetic: F64Array, residual: F64Array, covariance: F64Array, curvature: F64Array, slope: F64Array) -> Pairs:
    """What the people say about every two traits: from the ``genetic`` scores [people, traits], the ``residual`` of the labels, 0 for a person who doesn't count for a trait, and the scores'
    ``covariance``, both beyond the covariates (``beyond_covariates``), and the likelihoods' ``curvature`` per person.

    How much two scores have in common by chance depends on how many independent records there are. The pairs themselves say it: what is measured has the median that noise would give
    it, whatever a minority of relatives does."""
    errors, covariance = residual.T @ residual / len(residual), covariance / np.outer(slope, slope)
    # A trait's own square is the model's, not its residuals': that is what the curvature is.
    np.fill_diagonal(errors, curvature)
    cross = (genetic / slope).T @ residual / slope + covariance * curvature
    alone, apart = pairs(covariance, cross, 0.0, errors, slope), ~np.eye(len(curvature), dtype=bool)
    square = (np.square(alone.met) / np.diag(covariance)[:, None])[apart]
    noise = np.broadcast_to(1.0 / alone.information, alone.met.shape)[apart]
    low, high = 0.0, float(np.max(square)) / NORMAL_MEDIAN
    # Halvings of a bracket that begins at 0: they leave 2^-60 of its upper end, less than a double's rounding there (2^-53).
    for _halving in range(60):
        middle = 0.5 * (low + high)
        low, high = (middle, high) if np.median(square / (noise + middle)) > NORMAL_MEDIAN else (low, middle)
    return pairs(covariance, cross, high, errors, slope)


@compiled(parallel=True)
def _sampled(unit, field, information, often, centre, square, sweeps, burn, seed):
    """Every trait's weights on the others by Gibbs sampling: their means and mean squares [traits, traits] and the probabilities of not being 0. Each trait has random numbers of its own.

    A weight on scores of variance 1, whose correlations are ``unit``, is 0 or, with probability ``often``, N(``centre``, ``square``) [traits]; ``field`` [traits, traits] is the slope of the
    likelihood at 0, and ``information`` [traits] its curvature."""
    count = field.shape[0]
    mean, squares, chances = np.zeros((count, count)), np.zeros((count, count)), np.zeros((count, count))
    for d in numba.prange(count):
        np.random.seed(seed + d)
        left, weight = field[d].copy(), np.zeros(count)
        shrunk = square / (1.0 + square * information[d])
        prior = np.log(often / (1.0 - often)) + 0.5 * np.log(shrunk / square) - 0.5 * centre**2 / square
        for sweep in range(sweeps + burn):
            for e in range(count):
                if e == d:
                    continue
                slope = left[e] + information[d] * weight[e] + centre[e] / square[e]
                value = slope * shrunk[e]
                # The largest double is e^709.8: past e^700 the chance is under 1e-304, nothing in any sum it enters, and the exponential stays finite.
                chance = 1.0 / (1.0 + np.exp(min(-(prior[e] + 0.5 * slope * value), 700.0)))
                if sweep >= burn:
                    chances[d, e] += chance
                    mean[d, e] += chance * value
                    squares[d, e] += chance * (value * value + shrunk[e])
                drawn = value + np.sqrt(shrunk[e]) * np.random.standard_normal() if np.random.random() < chance else 0.0
                if drawn != weight[e]:
                    step = information[d] * (drawn - weight[e])
                    for f in range(count):
                        left[f] -= step * unit[e, f]
                    weight[e] = drawn
    return mean / sweeps, squares / sweeps, chances / sweeps


def combined(relations: Pairs) -> tuple[F64Array, F64Array]:
    """The weights [traits, traits] that turn the finished effects, on the liability scale, into better ones, and how likely each trait is a relative of each.

    The regression of d's true effects on all other b_e gives m, what the others say about d. b_d and m overlap, because the relatives' effects lie where d's own do. The two are added
    with the weights that solve their normal equations; both are posterior means, so the right side is b_d'G b_d and m'G m."""
    own, count = np.diag(relations.covariance), len(relations.covariance)
    size = np.sqrt(own)
    unit = relations.covariance / np.outer(size, size)
    field = ((relations.met / size[:, None]) * relations.information).T
    # The start counts as one relative with a weight of .5 for every trait. The centre is learned too: many relatives that all say the same would each be shrunk to 0, and their sum with them.
    # 0.25, 1e-9: the start, one relative with a weight of .5 that also counts in every later round, and the share by which two scores of the same trait are
    # divided evenly are chosen by hand: take the first from the pairs' own measured correlations, and solve the two equations by their rank.
    often, centre, square = 1.0 / count, 0.0, 0.25
    for step in range(ROUNDS):
        mean, squares, chances = launch(_sampled, unit, field, relations.information, often, centre * size, square * own, LEARNING_SWEEPS if step < ROUNDS - 1 else SWEEPS, BURN, SEED + step * count)
        found, total = chances.sum(), np.sum(mean / size)
        often = (found + 1.0) / (count * (count - 1) + count)
        centre = total / (found + 1.0)
        square = (np.sum(squares / own) - 2.0 * centre * total + centre**2 * found + 0.25) / (found + 1.0)
    strength, both = np.einsum("de,ef,df->d", mean, unit, mean), size * np.einsum("de,de->d", unit, mean)
    said = np.einsum("de,ed->d", mean / size, relations.met)
    # b_d has already answered to all that its own data say along the others' scores, chance included, and m is the shrunken part of the same: their overlap is too large by as much as m
    # was shrunk. Otherwise a hundred unrelated traits would take from b_d what it knows in their directions. Of two posterior means that err independently it is own x strength / (the true
    # effects' own square), so never beyond either; ``even`` is for the same trait twice, where any division between the two is right.
    strength = np.maximum(strength, np.finfo(np.float64).tiny)
    both = np.clip(both * strength / np.maximum(said, strength), 0.0, np.minimum(own, strength))
    even = 1e-9
    apart = 1.0 - (both / own) * (both / strength) + 2.0 * even
    weights = ((1.0 - both / strength + even) / apart)[:, None] * mean / size
    np.fill_diagonal(weights, (1.0 - both / own + even) / apart)
    return weights, chances


def with_relatives(fitted: FittedModels, covariates: F64Array, covariate_columns: BoolArray, targets: F64Array, folder: Path) -> list[ScoringModel]:
    """The scoring models of ``fitted``, those of yes/no traits that share a group (``stage2_wiring.model_groups``) with what their relatives say. ``covariates`` [rows, 1 + k] and
    ``targets`` [rows, models] are the cohort's. No group trains on a person whom one of its models holds out, so a score of held-out people stays one.

    The new effects are as long as the records for every trait, so they are a file in ``folder`` that has no name any more and goes with the models.

    A trait keeps the records that it has. Another is the same for all of its people, or follows from their covariates, and so would be what a relative's effect there adds to
    their scores: it is left out, and the intercept keeps that much, which is small, for such a record is rare."""
    scoring = list(fitted.scoring)
    for models, rows in fitted.groups:
        members = [int(model) for model in models if fitted.people[model] is not None]
        if len(members) > 1:
            folder.mkdir(parents=True, exist_ok=True)
            with threadpool_limits(1, user_api="blas"):  # the same sums with any number of threads
                group = _Group.of(
                    [scoring[model] for model in members], [fitted.people[model] for model in members], covariates[rows], np.insert(np.asarray(covariate_columns, dtype=bool)[members], 0, True, axis=1),
                    targets[np.ix_(rows, members)],
                )
                for model, better in zip(members, group.better(folder)):
                    scoring[model] = better
    return scoring


@dataclass(frozen=True)
class _Group:
    """Traits of one group: their models, what each fit says about the people, the people's ``covariates`` with the intercept, which of them each trait has ``adjusted`` for [traits, 1 + k], who
    ``counts`` for which trait and the ``labels``, 0 for the others, the ``genetic`` scores and the ``slope`` from the liability to the log odds."""

    scoring: Sequence[ScoringModel]
    people: Sequence[FittedPeople]
    covariates: F64Array
    adjusted: BoolArray
    counts: BoolArray
    labels: F64Array
    genetic: F64Array
    slope: F64Array

    @classmethod
    def of(cls, scoring: Sequence[ScoringModel], people: Sequence[FittedPeople], covariates: F64Array, adjusted: BoolArray, targets: F64Array) -> _Group:
        counts = np.column_stack([one.weights > 0.0 for one in people])
        labels = np.where(counts, targets, 0.0)
        genetic = np.column_stack([one.genetic for one in people])
        return cls(scoring, people, covariates, adjusted, counts, labels, genetic, odds_per_liability(labels.sum(axis=0) / counts.sum(axis=0)))

    def weights(self) -> F64Array:
        """[traits, traits]: what every trait's effects on the log odds get from each one's."""
        chance = np.column_stack([logistic_expectations(one.predictor, one.variance)[0] for one in self.people])
        residual = np.where(self.counts, self.labels - chance, 0.0)
        covariance, residual = beyond_covariates(self.genetic, residual, self.covariates, self.adjusted, self.counts)
        # A trait whose score is the same for everybody, or follows from the covariates, says nothing about another, and the pairs have no scale for it. What is left of it is rounding.
        some = np.flatnonzero(np.diag(covariance) > len(residual) * np.finfo(np.float64).eps * np.square(self.genetic).sum(axis=0))
        result = np.eye(len(self.people))
        if some.size > 1:
            curvature = np.array([self.people[trait].weights.sum() for trait in some]) / len(residual)
            weights, chances = combined(seen(self.genetic[:, some], residual[:, some], covariance[np.ix_(some, some)], curvature, self.slope[some]))
            result[np.ix_(some, some)] = weights * self.slope[some][:, None] / self.slope[some][None, :]
            log(f"related traits: {some.size} yes/no traits of the same people, {chances.sum() / 2:.1f} pairs of relatives expected among {some.size * (some.size - 1) // 2}")
        return result

    def better(self, folder: Path) -> list[ScoringModel]:
        weights = self.weights()
        genetic, effects = self.genetic @ weights.T, self._effects(weights, folder)
        return [self._moved(trait, effects[trait], genetic[:, trait]) for trait in range(len(self.scoring))]

    def _effects(self, weights: F64Array, folder: Path) -> list[np.ndarray]:
        """Each trait's effects of standardized genotypes at its own records. The means and scales are the group's, so all traits share them; each has the records that say something
        about it."""
        rows = np.asarray(self.scoring[0].store_rows)
        for model in self.scoring[1:]:
            if not np.array_equal(rows, model.store_rows):
                rows = np.union1d(rows, model.store_rows)
        ends = np.cumsum([0, *(model.store_rows.size for model in self.scoring)])
        with tempfile.TemporaryFile(dir=folder) as file:
            effects = np.memmap(file, dtype=np.float64, mode="w+", shape=(int(ends[-1]),))
        found = [np.asarray(effects[first:last]) for first, last in zip(ends, ends[1:])]
        for start in range(0, rows.size, _ROWS):
            part = rows[start : start + _ROWS]
            own = [slice(*np.searchsorted(model.store_rows, (part[0], part[-1] + 1))) for model in self.scoring]
            places = [np.searchsorted(part, model.store_rows[held]) for model, held in zip(self.scoring, own)]
            values = np.zeros((len(self.scoring), part.size))
            for value, model, held, at in zip(values, self.scoring, own, places):
                value[at] = model.coefficients[held]
            for effect, value, held, at in zip(found, weights @ values, own, places):
                effect[held] = value[at]
        return found

    def _moved(self, trait: int, effects: F64Array, genetic: F64Array) -> ScoringModel:
        """The trait's model with these ``effects`` and ``genetic`` scores.

        The covariates' coefficients follow as in the fit, at its weights W: by -(C'WC)^+ C'W(change of the scores). What the relatives explain is no longer uncertain: the genetic
        variance, that of the scores and their mean posterior variance together, stays what it was. So every draw's distance from the mean shrinks by ``draw_spread``."""
        model, one, counts = self.scoring[trait], self.people[trait], self.counts[:, trait]
        spread, count = np.asarray(model.covariate_spread), model.draw_count
        alpha = model.alpha - spread @ (spread.T @ (self.covariates.T @ (one.weights * (genetic - self.genetic[:, trait]))))
        of_covariates = np.square(self.covariates[counts] @ spread).sum(axis=1)
        variance = shared_genetic_variance(one.variance[counts], of_covariates)
        explained = np.var(genetic[counts]) - np.var(self.genetic[counts, trait])
        left = float(np.clip(1.0 - explained / variance, 0.0, 1.0)) if variance else 1.0
        # The draws are taken around their own mean, for they were drawn around the effects of the fit alone; that costs one of the K.
        draw_spread = float(np.sqrt(left * count / (count - 1)))
        draws = np.asarray(model.covariate_draws)
        return dataclasses.replace(
            model, coefficients=effects, alpha=alpha, covariate_draws=alpha[:, None] + draw_spread * (draws - draws.mean(axis=1, keepdims=True)), draw_spread=draw_spread,
            predictive_intercept_shift=predictive_intercept_shift(self.covariates[counts] @ alpha + genetic[counts], of_covariates + left * variance, self.labels[counts, trait]),
            genetic_variance=left * variance,
        )
