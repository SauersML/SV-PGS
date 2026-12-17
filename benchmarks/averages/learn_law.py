"""A law of the effects learned from samples of them, with no bound: steps along the exact log evidence's slope.

    python -m benchmarks.averages.learn_law COHORT OUT TRAIT... [--starts few many wide] [--take 1] [--rounds 60 64/8] [--sweeps 40]

    python -m benchmarks.averages.learn_law COHORT OUT TRAIT... --walk true,-17.1@3,-21.4@4.2

COHORT is one of ``law_test``, with its products; OUT/TRAIT.START.npz is a law for ``law_test test``. Beside each law stands the r2 of its own effects' means
outside the fit, from ``--last`` more rounds with the law held, and that of the true law from the same chain.

A record acts with chance p and its effect then has a variance per standard deviation that is log-normal; otherwise its variance is one small number. Four numbers say this for the trait: p,
the middle and the width of the log-normal, and the small variance. Every column of the records (frequency, structural variants, annotations) has two more: what it adds to the log odds of
acting and to the log variance.

A round goes on with a Gibbs chain of all effects with the law held, a stretch of ``REGION`` neighbouring records at a time and a quarter of the stretches side by side, each with what the others explain
taken off. It gives the slope of the exact log evidence in all numbers: each record's own part is its conditional mean, given the effects of the others. The slopes of pieces of the stretches
scatter, and the sum of their products is the information about the numbers. For the errors and intervals one half of a chain's sweeps is multiplied with the other, which leaves the sampling
error out of it. Slope and information make a quadratic, and a step goes towards the numbers' mean under it and the prior. A column either hardly matters or it does, and then its two numbers
have a normal prior around 0 of some width. That mean is over every column's width and over the share of columns that matter, so none is switched off, and none is held at a width that one round
happened to like. The numbers at the end, their intervals and each column's chance to matter come from one such posterior, whose quadratic is the average over the second half of the rounds.
The prior is the same for every start. The noise is what the effects leave of the trait. A yes/no trait has each record's own likelihood and each person's own chance (``yes_no``). With ``--take`` the law is learned on every so many-th stretch alone, and the others stay in the noise.

``--rounds 64/8``: after the first round, which moves every stretch, a round moves one in eight, others each time. The rest stay at their draws and are taken off, so with the law held it is still a chain
of all effects, in another order; and their last slopes count until they move again. Several schedules are learned one after another and judged with the same chains."""
from __future__ import annotations

import argparse
import json
import os
import resource
import time
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import cache
from itertools import product
from pathlib import Path

import numpy as np
from scipy.special import log_ndtr

from benchmarks.averages.law_slopes import placed
from benchmarks.law_test import STRUCTURAL, Trait, commit, write_law
from benchmarks.simulate import CODES_PER_ALLELE
from sv_pgs.compiled import compiled
from sv_pgs.prior_search import FREQUENCY_SLOPE, RARE_VARIANCE

REGION = 1500
SIDE_BY_SIDE = 4
"""One in so many stretches moves at a time."""
LINK = 0.3
SPREAD = np.arange(-4.5, 4.51, 0.5)
"""The nodes of the log-normal, in its widths: fewer than one record in 100,000 lies beyond the last, though at a width of 4.2 it would have a quarter of the expected variance."""
SHARES = np.exp(-0.5 * SPREAD**2) / np.exp(-0.5 * SPREAD**2).sum()
PIECES, FEWEST = 6, 25
"""How many pieces of a stretch give a slope of their own for the information, and the fewest records in one. A small cohort has more pieces a stretch, so that there are ``ENOUGH`` in all."""
ENOUGH = 400
TRAIT = ("log odds of acting", "log variance", "log width", "log small variance")
ALL = 16.0
"""The log odds of acting where every record does."""
STEPS = (1.0, 0.5, 0.15, 5.0)
"""The largest of a walk between two laws, in each of ``TRAIT``. The small variance moves only where it is too small to be seen."""
STILL = -30.0
"""The offset of a record that doesn't vary: it says nothing and explains nothing."""
PRIOR_SPREAD = np.array([2.5, 3.0, 0.7, 3.0])
ACTING = 0.0013
"""The prior's middle for the share of records that act: the geometric mean of the numbers found for real traits from which ``law_test`` makes its realistic ones, at 100,000 records in 35 megabases."""
WIDTHS = np.concatenate([[0.01], np.exp(np.linspace(np.log(0.05), np.log(4.0), 22))])
"""Of a column's prior: the first for a column that hardly matters, the others for one that does."""
MATTERS = WIDTHS[1:] * np.exp(-0.5 * np.square(WIDTHS[1:]))
MATTERS /= MATTERS.sum()
"""Half-normal beforehand, on the even steps of the logarithm."""


@compiled(nogil=True, error_model="numpy")
def sampled(gram, products, omega, noise, chance, middle, width, small, pairs, effect, sweeps, burn, seed):
    """Gibbs sweeps over a stretch's effects, with exchanges between linked records after each; ``products`` and ``omega`` are over the noise. Moves ``effect`` and gives
    for every record in each half of the sweeps the mean of: acting or not, less the chance; the slopes in the log variance, in the width and in the small variance. And the products left over, and
    the effects' means given the others."""
    np.random.seed(seed)
    count, size = omega.shape[0], SPREAD.shape[0] + 1
    variance, within, height, log_weight = np.empty((count, size)), np.empty((count, size)), np.empty((count, size)), np.empty((count, size))
    for j in range(count):
        for m in range(size):
            variance[j, m] = np.exp(small[j] if m == 0 else middle[j] + width * SPREAD[m - 1])
            log = np.log(1.0 - chance[j]) if m == 0 else np.log(chance[j] * SHARES[m - 1])
            within[j, m] = variance[j, m] / (1.0 + variance[j, m] * omega[j])
            height[j, m], log_weight[j, m] = log - 0.5 * np.log1p(variance[j, m] * omega[j]), log - 0.5 * np.log(variance[j, m])
    field, score, mean, slopes, kept = np.empty(count, np.float32), np.empty(size), np.zeros(count), np.zeros((2, 4, count)), sweeps - burn
    for turn in range(sweeps):
        if turn % 100 == 0:
            exact = products.copy()
            for j in range(count):
                for i in range(count):
                    exact[i] -= gram[j, i] * (effect[j] / noise)
            for i in range(count):
                field[i] = exact[i]
        half = 2 * max(turn - burn, 0) // kept
        for j in range(count):
            shift = field[j] + omega[j] * effect[j]
            square, top, total = 0.5 * shift * shift, -1e300, 0.0
            for m in range(size):
                score[m] = height[j, m] + within[j, m] * square
                top = max(top, score[m])
            for m in range(size):
                score[m] = np.exp(score[m] - top)
                total += score[m]
            if turn >= burn:
                centre = 0.0
                for m in range(size):
                    part = score[m] / total
                    centre += part * within[j, m]
                    slope = 0.5 * part * ((within[j, m] + (within[j, m] * shift) ** 2) / variance[j, m] - 1.0)
                    if m == 0:
                        slopes[half, 0, j] += 1.0 - part - chance[j]
                        slopes[half, 3, j] += slope
                    else:
                        slopes[half, 1, j] += slope
                        slopes[half, 2, j] += slope * SPREAD[m - 1] * width
                mean[j] += centre * shift
            reach, m = np.random.random() * total, 0
            while m < size - 1 and reach > score[m]:
                reach -= score[m]
                m += 1
            new = within[j, m] * shift + np.sqrt(within[j, m]) * np.random.standard_normal()
            step, row = np.float32((new - effect[j]) / noise), gram[j]
            effect[j] = new
            for i in range(count):
                field[i] -= row[i] * step
        for _proposal in range(count // 4 if pairs.shape[0] else 0):
            at = np.random.randint(pairs.shape[0])
            j, k = pairs[at, 0], pairs[at, 1]
            scale, sign = np.sqrt(omega[k] / omega[j]), 1.0 if gram[j, k] > 0 else -1.0
            new_j, new_k = sign * effect[k] * scale, sign * effect[j] / scale
            step_j, step_k = new_j - effect[j], new_k - effect[k]
            change = field[j] * step_j + field[k] * step_k - 0.5 * (omega[j] * step_j**2 + 2.0 * gram[j, k] / noise * step_j * step_k + omega[k] * step_k**2)
            for r, value, way in ((j, new_j, 1.0), (k, new_k, 1.0), (j, effect[j], -1.0), (k, effect[k], -1.0)):
                top, total = -1e300, 0.0
                for m in range(size):
                    score[m] = log_weight[r, m] - 0.5 * value * value / variance[r, m]
                    top = max(top, score[m])
                for m in range(size):
                    total += np.exp(score[m] - top)
                change += way * (top + np.log(total))
            if np.log(np.random.random()) < change:
                effect[j], effect[k] = new_j, new_k
                for i in range(count):
                    field[i] -= gram[j, i] * np.float32(step_j / noise) + gram[k, i] * np.float32(step_k / noise)
    return 2.0 * slopes / kept, field, mean / kept


Law = tuple[np.ndarray, np.ndarray, float, np.ndarray]
"""Every record's chance to act, middle of the log variance per standard deviation if it does, its width, and every record's small one."""


@dataclass(frozen=True)
class Mixture:
    """A given law of any parts: their weights and their variances per standard deviation, for every record."""

    weight: np.ndarray
    variance: np.ndarray
    """[records, parts] both"""


@dataclass(frozen=True)
class Nodes:
    """The law as a loop over nodes takes it, and what its four numbers do to a node. A record's weight of a node is the node's times the record's chance to act where the node belongs to acting,
    and times 1 less the chance elsewhere; its variance per standard deviation is the node's times its own scale.

    The slope of a record's log evidence in number r is the mean over its nodes, by their weight once the record is seen, of rate + stretch x 1/2 share ((1 - share) h^2 / omega - 1), with
    ``share`` = variance omega / (1 + variance omega). For the first number, the log odds of acting, the record's own chance still comes off."""

    acting: np.ndarray
    log_scale: np.ndarray
    """[records] both"""
    acts: np.ndarray
    log_weight: np.ndarray
    log_variance: np.ndarray
    """[nodes] all three"""
    rates: np.ndarray
    stretches: np.ndarray
    """[4, nodes]: how a node's log weight and log variance change with each number of ``TRAIT``."""


def nodes_of(numbers: np.ndarray, columns: np.ndarray, base: np.ndarray) -> Nodes:
    """``base``: what of a record's log scale is not learned (``columns_of``)."""
    own, acts, along = columns.shape[1], np.arange(1 + SPREAD.size) > 0, np.concatenate([[0.0], np.exp(numbers[2]) * SPREAD])
    odds, none = numbers[0] + columns @ numbers[4 : 4 + own], np.zeros(acts.size)
    return Nodes(np.clip(1.0 / (1.0 + np.exp(-odds)), 1e-12, 1.0 - 1e-12), base + columns @ numbers[4 + own :], acts, np.log(np.concatenate([[1.0], SHARES])), np.where(acts, numbers[1], numbers[3]) + along,
                 np.stack([acts, none, none, none]), np.stack([none, acts, along, ~acts]))


def each(numbers: np.ndarray, columns: np.ndarray, base: np.ndarray) -> Law:
    nodes = nodes_of(numbers, columns, base)
    return nodes.acting, numbers[1] + nodes.log_scale, float(np.exp(numbers[2])), numbers[3] + nodes.log_scale


def pieces_of(stretches: int) -> int:
    """How many pieces each of so many stretches gives slopes of its own."""
    return max(PIECES, int(np.ceil(ENOUGH / stretches)))


def borders_of(records: int, pieces: int) -> np.ndarray:
    """Where each of the ``pieces`` of a region's ``records`` begins, or of fewer where they are few, and the last one's end."""
    return np.linspace(0, records, max(1, min(pieces, records // FEWEST)) + 1).astype(int)


def slopes_of(parts: np.ndarray, columns: np.ndarray, pieces: int) -> np.ndarray:
    """[halves, pieces, numbers] from ``sampled``'s slopes of one region's records."""
    whole = np.concatenate([parts.transpose(0, 2, 1), parts[:, 0, :, None] * columns, (parts[:, 1] + parts[:, 3])[:, :, None] * columns], axis=2)
    return np.add.reduceat(whole, borders_of(len(columns), pieces)[:-1], axis=1)


def information(slopes: list[np.ndarray]) -> np.ndarray:
    """From the pieces' slopes, neighbours in a region counted together; one half of the sweeps against the other, which leaves the sampling error out. Not always positive: ``positive``."""
    size = slopes[0].shape[2]
    found, pieces = np.zeros((size, size)), sum(own.shape[1] for own in slopes)
    middle = sum(own.sum(axis=1) for own in slopes) / pieces
    for own in slopes:
        first, second = own - middle[:, None]
        found += first.T @ second + first[1:].T @ second[:-1] + first[:-1].T @ second[1:]
    return 0.5 * (found + found.T)


def chance_error(slopes: list[np.ndarray]) -> np.ndarray:
    """The covariance of the whole slope's sampling error, from what the two halves of the sweeps differ by in each region."""
    apart = np.stack([(own[0] - own[1]).sum(axis=0) for own in slopes])
    return 0.25 * apart.T @ apart


def positive(matrix: np.ndarray) -> np.ndarray:
    values, vectors = np.linalg.eigh(matrix)
    return (vectors * np.maximum(values, 0.0)) @ vectors.T


@dataclass(frozen=True)
class Posterior:
    mean: np.ndarray
    draws: np.ndarray
    """[draws, numbers]"""
    matters: np.ndarray
    """Each column's chance to matter."""


@compiled(nogil=True, error_model="numpy")
def _over_widths(matrix, pull, precision, learned, widths, matters, rng, burn, total, chosen_often, draws):
    """``burn`` sweeps and one more for each of the ``draws`` [draws, numbers] over the widths of the ``learned`` columns, each drawn with all numbers integrated out. ``precision`` [numbers]:
    1 / variance of each number's prior, in place; ``total`` gets the sum of the numbers' means and ``chosen_often`` [columns] how often a column mattered."""
    size, columns, choices = pull.size, chosen_often.size, widths.size
    share, at, log = 0.5, np.full(columns, choices // 2), np.empty(choices)
    square = widths**2
    for turn in range(-burn, draws.shape[0]):
        within = matrix.copy()
        for number in range(size):
            within[number, number] += precision[number]
        covariance = np.linalg.inv(within)
        mean = covariance @ pull
        for column in learned:
            i, j = 4 + column, 4 + (size - 4) // 2 + column
            a, b, c = covariance[i, i], 0.5 * (covariance[i, j] + covariance[j, i]), covariance[j, j]
            det = a * c - b * b
            own = 1.0 / square[at[column]]
            # The pair's evidence without its prior: E = inside - own, as eigenvalues and the pull along each eigenvector.
            p, q, r = c / det, -b / det, a / det
            first, second = p * mean[i] + q * mean[j], q * mean[i] + r * mean[j]
            half, apart = 0.5 * (p + r), np.hypot(0.5 * (p - r), q)
            angle = 0.5 * np.arctan2(q, 0.5 * (p - r))
            cos, sin = np.cos(angle), np.sin(angle)
            high, low = max(half + apart - own, 0.0), max(half - apart - own, 0.0)
            along_high, along_low = (cos * first + sin * second) ** 2, (cos * second - sin * first) ** 2
            for choice in range(choices):
                of_high, of_low = 1.0 + square[choice] * high, 1.0 + square[choice] * low
                log[choice] = 0.5 * (along_high * square[choice] / of_high - np.log(of_high) + along_low * square[choice] / of_low - np.log(of_low))
                log[choice] += np.log(1.0 - share) if choice == 0 else np.log(share * matters[choice - 1])
            chances = np.cumsum(np.exp(log - log.max()))
            chosen = min(int(np.searchsorted(chances, rng.random() * chances[-1])), choices - 1)
            if chosen != at[column]:
                # The change of the pair's own precision as a step of rank two.
                change = 1.0 / square[chosen] - own
                e, f, g = 1.0 / change + a, b, 1.0 / change + c
                det = e * g - f * f
                left_i, left_j = covariance[:, i].copy(), covariance[:, j].copy()
                to_i, to_j = (g * mean[i] - f * mean[j]) / det, (e * mean[j] - f * mean[i]) / det
                for row in range(size):
                    by_i, by_j = (g * left_i[row] - f * left_j[row]) / det, (e * left_j[row] - f * left_i[row]) / det
                    for other in range(size):
                        covariance[row, other] -= by_i * left_i[other] + by_j * left_j[other]
                    mean[row] -= left_i[row] * to_i + left_j[row] * to_j
                precision[i] = precision[j] = 1.0 / square[chosen]
                at[column] = chosen
        mattering = 0
        for column in learned:
            mattering += at[column] > 0
        share = min(max(rng.beta(1.0 + mattering, 1.0 + learned.size - mattering), 1e-9), 1.0 - 1e-9)
        if turn >= 0:
            total += mean
            for column in range(columns):
                chosen_often[column] += at[column] > 0
            draws[turn] = mean + np.linalg.cholesky(0.5 * (covariance + covariance.T)) @ rng.standard_normal(size)


def posterior(matrix: np.ndarray, linear: np.ndarray, centre: np.ndarray, count: int, seed: int, spread: np.ndarray | None = None) -> Posterior:
    """The numbers where the log evidence is -1/2 x'Mx + b'x, averaged over each column's width and over the share of columns that matter, uniform beforehand. ``count`` Gibbs sweeps over the
    widths, each drawn with all numbers integrated out. ``spread``, by number: the standard deviation of its prior around ``centre`` where that is known, NaN for ``PRIOR_SPREAD``
    or, in a column, a width that is learned. A column whose spread is known counts as one that matters, and not in the share."""
    rng, columns = np.random.default_rng(seed), (centre.size - 4) // 2
    known = np.full(centre.size, np.nan) if spread is None else spread
    learned = np.flatnonzero(np.isnan(known[4 : 4 + columns]))
    precision = np.where(np.isnan(known), np.concatenate([PRIOR_SPREAD, np.full(2 * columns, WIDTHS[WIDTHS.size // 2])]), known) ** -2.0
    total, matters, draws = np.zeros(centre.size), np.zeros(columns), np.empty((count, centre.size))
    _over_widths(np.ascontiguousarray(matrix), linear - matrix @ centre, precision, learned, WIDTHS, MATTERS, rng, max(count // 10, 10), total, matters, draws)
    return Posterior(centre + total / count, centre + draws, matters / count)


def level_of(above: float, squares: float, per_variance: float) -> float:
    """An effect's expected variance per standard deviation, from what the squares of the standardized products are ``above`` 1 in all, the sum of all ``squares`` of correlations and what that sum adds
    to ``above`` for each unit of variance. By chance ``above`` errs by sqrt(2 ``squares``), so it is often below zero for a trait with little signal, or with all of it in a few records. This is the
    mean of what it allows, given that no variance is negative: ``above`` itself where the signal is clear, and about the error where it isn't."""
    error = np.sqrt(2.0 * squares)
    return float((above + error * np.exp(-0.5 * (above / error) ** 2 - log_ndtr(above / error)) / np.sqrt(2.0 * np.pi)) / (squares * per_variance))


def start(name: str, mean: float, columns: int) -> np.ndarray:
    """``mean``: an effect's expected variance per standard deviation."""
    chance, width = {"few": (0.003, 1.0), "many": (0.2, 1.0), "wide": (0.95, 4.2)}[name]
    first = np.array([np.log(chance / (1.0 - chance)), np.log(mean / chance) - 0.5 * width**2, np.log(width), np.log(0.05 * mean)])
    return np.concatenate([first, np.zeros(2 * columns)])


@dataclass(frozen=True)
class Products:
    """A trait's products with the records and theirs with each other, beyond the covariates, in the store's codes."""

    gram: np.ndarray
    scores: np.ndarray
    square: float
    """The trait's own."""
    people: int
    stretches: list[np.ndarray]
    pairs: list[np.ndarray]

    @classmethod
    def of(cls, gram: np.ndarray, scores: np.ndarray, square: float, people: int, take: int) -> Products:
        diagonal, starts = np.diag(gram).astype(np.float64), range(0, len(gram), REGION)
        stretches = [np.arange(first, min(first + REGION, len(gram))) for first in starts][take // 2 :: take]
        pairs = []
        for rows in stretches:
            own = np.abs(gram[rows[0] : rows[-1] + 1, rows[0] : rows[-1] + 1])
            pairs.append(np.argwhere(np.triu(own > LINK * np.sqrt(np.maximum(diagonal[rows, None] * diagonal[rows], 1.0)), 1)))
        return cls(gram, scores.astype(np.float64), square, people, stretches, pairs)

    def level(self) -> float:
        """An effect's mean variance per standard deviation, from the products' squares alone."""
        diagonal, above, squares, noise = np.diag(self.gram).astype(np.float64), 0.0, 0.0, self.square / self.people
        for rows in self.stretches:
            there = diagonal[rows] > 0.0
            own = np.square(self.gram[rows[0] : rows[-1] + 1, rows[0] : rows[-1] + 1], dtype=np.float64)
            above += float((np.square(self.scores[rows][there]) / (diagonal[rows][there] * noise) - 1.0).sum())
            squares += float((own[np.ix_(there, there)] / diagonal[rows][there]).sum(axis=1) @ (1.0 / diagonal[rows][there]))
        return level_of(above, squares, self.people / noise)

    def per_deviation(self) -> np.ndarray:
        """What turns the log variance of an effect per standard deviation into that of one in the products' unit."""
        plain = np.diag(self.gram).astype(np.float64)
        return np.where(plain > 0.0, -np.log(np.maximum(plain, 1.0) / self.people), 0.0)

    def prior(self, at: int, chance: np.ndarray, middle: np.ndarray, width: float, small: np.ndarray) -> tuple:
        """The law of a stretch's records, its variances in the products' unit, as ``step`` takes it."""
        return chance, middle, width, small

    def priors(self, law: Law) -> Callable[[int], tuple]:
        """``prior`` by stretch. Whoever holds the law for several rounds caches it."""
        (chance, middle, width, small), to_code, rows = law, self.per_deviation(), self.stretches
        return lambda at: self.prior(at, chance[rows[at]], middle[rows[at]] + to_code[rows[at]], width, small[rows[at]] + to_code[rows[at]])

    def step(self, at: int, gram: np.ndarray, products: np.ndarray, noise: float, prior: tuple, effect: np.ndarray, sweeps: int, burn: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``sampled`` in one stretch."""
        omega = np.maximum(np.diag(gram).astype(np.float64), 1e-9) / noise  # a record that is the same in everybody keeps its law and says nothing
        return sampled(gram, products, omega, noise, *prior, self.pairs[at], effect, sweeps, burn, seed)

    def per_code(self, effect: np.ndarray) -> np.ndarray:
        return effect

    def about(self, means: np.ndarray, effect: np.ndarray) -> tuple[Products, np.ndarray]:
        """The products for a likelihood written about the effects ``means``, given per code, and ``effect`` in their unit. A measured trait's is the same parabola about every place."""
        return self, effect

    def noise(self, explained: np.ndarray) -> float:
        """What the effects leave of the trait's variance, from what each stretch's explain of its square."""
        variance = self.square / self.people
        return float(np.clip(variance - explained.sum() / self.people, 0.05 * variance, variance))


def swept(products: Products, prior: Callable[[int], tuple], effect: np.ndarray, explained: np.ndarray, burn: int, sweeps: int, seed: int, pool: ThreadPoolExecutor, share: int = 1, first: int = 0) -> tuple[list[np.ndarray], np.ndarray]:
    """One round of the stretches ``first``, ``first`` + ``share`` and so on: moves ``effect`` and what they ``explained``, and gives their slopes by record and their effects' means."""
    gram, noise, means = products.gram, products.noise(explained), np.zeros(len(products.gram))

    def one(at: int, held: np.ndarray) -> np.ndarray:
        rows = products.stretches[at]
        here = slice(rows[0], rows[-1] + 1)
        own, mine = np.ascontiguousarray(gram[here, here]), effect[here].copy()
        pull = (products.scores[here] - gram[here] @ held + own @ mine.astype(np.float32)) / noise
        slopes, field, means[here] = products.step(at, own, pull, noise, prior(at), mine, burn + sweeps, burn, seed + at)
        effect[here] = mine
        explained[at] = mine @ (products.scores[here] + noise * field)
        return slopes

    moving, turns = range(first, len(products.stretches), share), -(-SIDE_BY_SIDE // share)
    found: dict[int, np.ndarray] = {}
    for turn in range(turns):
        group = moving[turn::turns]
        found.update(zip(group, pool.map(one, group, [effect.astype(np.float32)] * len(group))))
    return [found[at] for at in moving], means


def means_of(products: Products, laws: Sequence[Law | Mixture], rounds: int, seed: int, pool: ThreadPoolExecutor, start: np.ndarray | None = None) -> np.ndarray:
    """The effects' means, averaged over the laws, per code. The ``rounds`` are shared out evenly, and a fifth of each law's is for settling. ``start`` holds the first effects, none if not given.
    A tenth as many rounds come before with the first law. They count for nothing but the effects that the likelihood is then written about."""
    effect, explained, total = np.zeros(len(products.gram)) if start is None else start.astype(np.float64), np.zeros(len(products.stretches)), np.zeros(len(products.gram))
    own, before, early, prior = rounds // len(laws), rounds // 10, np.zeros(len(products.gram)), cache(products.priors(laws[0]))
    for turn in range(before):
        early += swept(products, prior, effect, explained, 0, 10, seed + 1000 * (rounds + turn), pool)[1] / before
    products, effect = products.about(products.per_code(early), effect) if before else (products, effect)
    for place, law in enumerate(laws):
        prior = cache(products.priors(law))
        for turn in range(own):
            _slopes, means = swept(products, prior, effect, explained, 0, 10, seed + 1000 * (place * own + turn), pool)
            if turn >= own // 5:
                total += products.per_code(means)
    return total / (len(laws) * (own - own // 5))


class Update:
    """The law's numbers from round to round, from slopes alone: it sees neither a genotype nor a product, so every way to sample the effects can use it.

    A round runs with the law of ``numbers``. ``take`` gets the slopes of the stretches that moved in it, for each [2, pieces, numbers] (``slopes_of``, with ``pieces``), the two sets free of each
    other's sampling error, and sets the next numbers. Between two visits a stretch counts with its last slopes, as the quadratic carries them to today's numbers, but only while none of these is
    further than one step from where they were taken. After ``rounds`` of them ``found`` is the posterior."""

    def __init__(self, name: str, level: float, columns: int, stretches: int, rounds: int, seed: int, acting: float = ACTING, known: np.ndarray | None = None) -> None:
        """``name``: a start (``start``). ``level``: an effect's expected variance per standard deviation. ``acting``: the prior's middle for the share of records that act. ``known``
        [2, numbers]: the middle and the standard deviation of each number's prior, NaN for one that isn't given. Then a column's width is learned around 0, and the acting records' log variance has
        its middle where they have all of the expected variance, at the middles of their share and width."""
        self.numbers, self.rounds, self.seed, self.turn = start(name, level, columns), rounds, seed, 0
        # Acting records with a log-normal of width 1 and all of the expected variance: the same for every start.
        given, self.spread = (np.full(self.numbers.size, np.nan), None) if known is None else known
        share, width = acting if np.isnan(given[0]) else 1.0 / (1.0 + np.exp(-given[0])), np.nan_to_num(given[2])
        middles = np.concatenate([[np.log(share / (1.0 - share)), np.log(level / share) - 0.5 * np.exp(2.0 * width), width, np.log(0.05 * level)], np.zeros(2 * columns)])
        self.centre = np.where(np.isnan(given), middles, given)
        self.pieces = pieces_of(stretches)
        self.last, self.stood = [np.zeros(0)] * stretches, np.zeros((stretches, self.numbers.size))
        self.matrix: np.ndarray | None = None
        self.late: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]] = []
        """Of each round in the second half: where it was, its slope, its information, the slope's sampling error and how many stretches moved."""
        self.before: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None
        self.drops: list[list[float]] = []
        """Of each step: by how much the slope along it fell, by how much the information said it would, and the standard error of the first by sampling. Where the first stays far below the second the
        information is too large there, and the steps too short."""

    def take(self, moved: Iterable[int], slopes: Iterable[np.ndarray]) -> float:
        """Sets the next numbers and gives the log evidence that the whole step there promises. The first round has to move every stretch."""
        count = 0
        for at, own in zip(moved, slopes, strict=True):
            self.last[at], self.stood[at] = own, self.numbers
            count += 1
        near = np.flatnonzero(np.abs(self.stood - self.numbers).max(axis=1) <= 1.0)
        counted, place, scale = [self.last[at] for at in near], self.stood[near].mean(axis=0), len(self.last) / near.size
        fresh, slope = scale * information(counted), scale * sum(part.sum(axis=1).mean(axis=0) for part in counted)
        self.matrix = fresh if self.matrix is None else 0.7 * self.matrix + 0.3 * fresh
        whole = positive(self.matrix)
        step = posterior(whole, slope + whole @ place, self.centre, 60, self.seed + self.turn, self.spread).mean - self.numbers
        here, error = slope + whole @ (place - self.numbers), scale**2 * chance_error(counted)
        gain = float(here @ step - 0.5 * step @ whole @ step)
        if self.before is not None:
            stood, there, matrix, its_error = self.before
            went = self.numbers - stood
            self.drops.append([round(float(value), 2) for value in ((there - here) @ went, went @ matrix @ went, np.sqrt(went @ (its_error + error) @ went))])
        self.before = self.numbers, here, whole, error
        if self.turn >= self.rounds // 2:
            self.late.append((place, slope, fresh, error, count))
            step *= 0.5
        self.numbers = self.numbers + step * min(1.0, 1.0 / np.abs(step).max())
        self.turn += 1
        return gain

    def found(self) -> dict:
        """The numbers' mean, draws of them and each column's chance to matter, from the quadratic averaged over rounds of the second half: the trait's log evidence without any prior is
        -1/2 x'Mx + b'x at the numbers x, with M the ``matrix`` and b ``linear``. A quadratic holds only near the place where its slopes were taken, so a round counts only if the evidence at the
        end wouldn't tell its place from the last one; ``near`` is how many do. ``linear_error`` is the covariance of b's sampling error, and ``chance`` what it does to each number, over the
        number's standard deviation, which leaves it out. ``moved``: how far the numbers' mean over the last
        quarter of the rounds is from that over the quarter before, in standard errors."""
        where, slopes, matrices, errors, counts = (np.stack(values) for values in zip(*self.late))
        away, size = where - where[-1], where.shape[1]
        near = np.einsum("ri,ij,rj->r", away, positive(self.matrix), away) <= size + 2.0 * np.sqrt(2.0 * size)
        whole = positive(matrices[near].mean(axis=0))
        linear = slopes[near].mean(axis=0) + whole @ where[near].mean(axis=0)
        found = posterior(whole, linear, self.centre, 2000, self.seed, self.spread)
        half = len(where) // 2
        moved = (where[half:].mean(axis=0) - where[:half].mean(axis=0)) / found.draws.std(axis=0)
        error, around = errors[near].mean(axis=0) * len(self.last) / counts[near].sum(), np.cov(found.draws.T)
        chance = np.sqrt(np.maximum(np.diag(around @ error @ around), 0.0) / np.diag(around))
        return {"numbers": found.mean, "draws": found.draws, "matters": found.matters, "matrix": whole, "linear": linear, "linear_error": error, "chance": chance, "moved": np.round(moved[:4], 2).tolist(),
                "near": int(near.sum()), "drops": self.drops}


def learn(products: Products, columns: np.ndarray, base: np.ndarray, name: str, rounds: int, sweeps: int, pool: ThreadPoolExecutor, seed: int, share: int = 1,
          acting: float = ACTING, known: np.ndarray | None = None, first_numbers: np.ndarray | None = None) -> dict:
    """What ``Update`` has found with the slopes from the table of products, and the way there. After the first round one stretch in ``share`` moves a round. ``first_numbers`` stand in for the start's.
    After a twentieth and after half of the rounds the likelihood is written about the effects' means since it was last: the first read finds the strong ones, whose likelihood is only then as wide
    as their standard error says."""
    began, stretches = time.perf_counter(), len(products.stretches)
    update = Update(name, products.level(), columns.shape[1], stretches, rounds, seed, acting, known)
    update.numbers = update.numbers if first_numbers is None else first_numbers
    effect, explained, way, promised = np.zeros(len(products.gram)), np.zeros(stretches), [], []
    middle, total, times = np.zeros((3, len(products.gram)))
    for turn in range(rounds):
        if turn in (rounds // 20, rounds // 2) and times.any():
            middle = np.where(times > 0.0, products.per_code(total / np.maximum(times, 1.0)), middle)
            products, effect = products.about(middle, effect)
            total, times = np.zeros((2, len(products.gram)))
        by, first = (1, 0) if turn == 0 else (share, turn % share)
        parts, means = swept(products, products.priors(each(update.numbers, columns, base)), effect, explained, sweeps if turn == 0 else sweeps // 8, sweeps, seed + 1000 * turn, pool, by, first)
        moved = range(first, stretches, by)
        for at in moved:
            total[products.stretches[at]] += means[products.stretches[at]]
            times[products.stretches[at]] += 1.0
        gain = update.take(moved, [slopes_of(own, columns[products.stretches[at]], update.pieces) for own, at in zip(parts, moved, strict=True)])
        promised.append(round(gain, 1))
        if turn % max(rounds // 6, 1) == 0 or turn == rounds - 1:
            way.append({"round": turn, "promised": round(gain, 2), "noise": round(products.noise(explained), 5), "numbers": np.round(update.numbers[:4], 2).tolist()})
    return {**update.found(), "way": way, "promised": promised, "seconds": round(time.perf_counter() - began, 1)}


def offsets(gram: np.ndarray, spread: np.ndarray, left: np.ndarray) -> np.ndarray:
    """What the package adds to every record's log variance per standard deviation, where a standard deviation is what the covariates leave of it."""
    offset = placed(np.sqrt(spread)) + np.log(np.maximum(left, 1e-12) / np.maximum(spread, 1e-12))
    offset[np.diag(gram) <= 0.0] = STILL
    return offset


def log_normal(place: float, width: float, offset: np.ndarray) -> Law:
    """Every record acts, with one log-normal for the effect per allele, placed as the package's prior."""
    return np.full(offset.size, 1.0 / (1.0 + np.exp(-ALL))), place + offset, width, np.full(offset.size, -60.0)


def numbers_of(law: Law) -> np.ndarray:
    """[4, records], in the order of ``sampled``'s slopes."""
    chance, middle, width, small = law
    return np.stack([np.log(chance / (1.0 - chance)), middle, np.full(chance.size, np.log(width)), small])


def walk(stops: list[Law]) -> tuple[list[Law], list[int]]:
    """The laws from each stop to the next in small even steps of their numbers, and where among them the stops are."""
    laws, places = [stops[0]], [0]
    for first, second in zip(stops[:-1], stops[1:]):
        begin, change = numbers_of(first), numbers_of(second) - numbers_of(first)
        count = int(np.ceil(max(float(np.abs(change[row]).max()) / size for row, size in enumerate(STEPS))))
        for at in range(1, count + 1):
            odds, middle, width, small = begin + change * at / count
            laws.append((1.0 / (1.0 + np.exp(-odds)), middle, float(np.exp(width[0])), small))
        places.append(len(laws) - 1)
    return laws, places


def heights(products: Products, laws: list[Law], rounds: int, sweeps: int, pool: ThreadPoolExecutor, seed: int) -> tuple[np.ndarray, list[np.ndarray], list[float]]:
    """The exact log evidence of all records together at each law less that at the first, as [laws, halves of the rounds, stretches]: from one to the next it changes by the numbers' change times the slopes'
    average over both. And the effects' means at each law, and the noise. A fifth of the rounds at a law comes before what counts."""
    effect, explained, borders = np.zeros(len(products.gram)), np.zeros(len(products.stretches)), [rows[0] for rows in products.stretches]
    found, before, means, noises = [np.zeros((2, len(borders)))], None, [], []
    for at, law in enumerate(laws):
        slopes, total, kept, prior = np.zeros((2, 4, effect.size)), np.zeros(effect.size), rounds - rounds // 5, cache(products.priors(law))
        for turn in range(rounds):
            parts, mean = swept(products, prior, effect, explained, 0, sweeps, seed + 1000 * (at * rounds + turn), pool)
            if turn >= rounds // 5:
                slopes[2 * (turn - rounds // 5) // kept] += np.concatenate([own.mean(axis=0) for own in parts], axis=1) * 2.0 / kept
                total += mean / kept
        if before is not None:
            gains = 0.5 * ((numbers_of(law) - numbers_of(laws[at - 1])) * (slopes + before)).sum(axis=1)
            found.append(found[-1] + np.add.reduceat(gains, borders, axis=1))
        before = slopes
        means.append(total)
        noises.append(products.noise(explained))
    return np.stack(found), means, noises


def summed(height: np.ndarray) -> list[float]:
    """The log evidence, its error from how much the stretches differ, and that of the sampling, from the halves."""
    each_one = height.mean(axis=0)
    return [round(float(value), 1) for value in (each_one.sum(), each_one.std(ddof=1) * np.sqrt(each_one.size), np.sqrt(np.square((height[0] - height[1]) / 2.0).sum()))]


def true_law(file: Path, trait: Trait, products: Products) -> Law | Mixture | None:
    """``law_test``'s true law of a trait, per standard deviation in the trait's own unit. The law may lie on a grid: a record's variance between two of its places counts as the one between them.
    Where a record's effects, if it acts, are of clearly different sizes, a yes/no trait has a ``Mixture`` and a measured one None: ``law_test test`` gives the r2 of such a law."""
    kept = np.load(file)
    share, variance = kept["share"][kept["kind"]], kept["variance"]
    size = kept["scale"] * (trait.slope**2 if str(kept["unit"]) == "liability" else 1.0) / CODES_PER_ALLELE**2 * np.diag(products.gram) / products.people
    if variance[0] == 0.0 and variance[1:].min() > 0.0:
        places, chance = np.log(variance[1:]), share[:, 1:].sum(axis=1)
        place = share[:, 1:] @ places / np.maximum(chance, 1e-300)
        if (share[:, 1:] @ np.square(places) / np.maximum(chance, 1e-300) - np.square(place)).max() <= 0.01:
            middle = np.log(np.maximum(np.exp(place) * size, 1e-30))
            return np.clip(chance, 1e-12, 1.0 - 1e-12), middle, 1e-3, middle - 16.0
    if trait.cases is None:
        return None
    each_part = variance * size[:, None]
    return Mixture(share, np.maximum(each_part, np.maximum(np.exp(-16.0) * each_part.max(axis=1, keepdims=True), 1e-30)))


def in_form(law: Law, columns: np.ndarray, base: np.ndarray, varies: np.ndarray, small: float) -> np.ndarray:
    """The numbers of the learner's own form that come closest to a law in which a record acts or doesn't: least squares over the records that vary, weighed by their chance to act. Whatever the
    columns can't say, a step in frequency for one, is left out. The width is a half, which the data hardly tell from none, and ``small`` the log small variance."""
    chance, middle = law[:2]
    weight, width = np.sqrt(chance * varies), 0.5
    table = np.column_stack([np.ones(chance.size), columns]) * weight[:, None]
    odds, sizes = (np.linalg.lstsq(table, weight * values, rcond=1e-8)[0] for values in (np.log(chance / (1.0 - chance)), middle - base))
    return np.concatenate([[odds[0], sizes[0] - 0.5 * width**2, np.log(width), small], odds[1:], sizes[1:]])


def log_prior(numbers: np.ndarray, centre: np.ndarray) -> float:
    """The log density of the learner's prior at some numbers, up to a constant. Every column counts as one that matters: the narrow prior of the others is high, but holds no more than half."""
    own = (numbers.size - 4) // 2
    squares = np.square(numbers[4 : 4 + own]) + np.square(numbers[4 + own :])
    columns = np.log((MATTERS / np.square(WIDTHS[1:]) * np.exp(-0.5 * squares[:, None] / np.square(WIDTHS[1:]))).sum(axis=1))
    return float(columns.sum() - 0.5 * np.square((numbers[:4] - centre[:4]) / PRIOR_SPREAD).sum())


def factors(found: dict) -> np.ndarray:
    """What each column does to the log of the expected variance per unit: [mean, low, high] with the 95 % interval, by column."""
    draws, count = found["draws"], found["matters"].size
    logs = draws[:, 4 : 4 + count] / (1.0 + np.exp(draws[:, :1])) + draws[:, 4 + count :]
    return np.stack([logs.mean(axis=0), *np.quantile(logs, [0.025, 0.975], axis=0)])


def told(found: dict, names: list[str]) -> dict:
    """The numbers with their standard errors, and what each column does to the expected variance: the factor per unit, or for frequency the power per allele, with its 95 % interval, and the chance that the column matters."""
    numbers, errors, count = found["numbers"], found["draws"].std(axis=0), len(names)
    row = {name: [round(float(numbers[at]), 2), round(float(errors[at]), 2)] for at, name in enumerate(TRAIT)} | {"moved": found["moved"], "chance": np.round(found["chance"], 2).tolist()}
    for name, interval, odds, variance, matters in zip(names, factors(found).T, numbers[4:], numbers[4 + count :], found["matters"]):
        said = {"power": np.round(interval + FREQUENCY_SLOPE[0], 3).tolist()} if name == "frequency" else {"factor": [float(f"{value:.3g}") for value in np.exp(interval)]}
        row[name] = {**said, "odds": round(float(odds), 2), "variance": round(float(variance), 2), "matters": round(float(matters), 2)}
    return row


def columns_of(records: dict[str, np.ndarray], spread: np.ndarray, bend: float) -> tuple[list[str], np.ndarray, np.ndarray]:
    """The names, ``law_test``'s; the columns, centred: log(the genotype's variance + ``bend``), structural or not, the log of a structural variant's length less their mean and 0 for all others, so that
    the step to structural variants keeps its own number, and the annotations that the cohort names; and every record's log scale where all their numbers are 0. There an effect's variance per allele goes with (the genotype's variance + ``bend``) to the published power, so the frequency's number is how far a trait is from it."""
    names, bent = [str(name) for name in records["annotation_names"]], np.log(np.maximum(spread + bend, 1e-12))
    base = np.log(np.maximum(spread, 1e-12)) + FREQUENCY_SLOPE[0] * bent
    structural, length = records["kind"] >= STRUCTURAL, np.log(np.maximum(records["sv_length"], 1).astype(np.float64))
    length = np.where(structural, length - length[structural].sum() / max(np.count_nonzero(structural), 1), 0.0)
    found = [bent, structural, length, *(records[name] for name in names)]
    return ["frequency", "SV", "SV length", *names], np.stack([values.astype(np.float64) - values.mean() for values in found], axis=1), base - np.log(np.exp(base).mean())


def known_of(file: Path | None, trait: str, names: list[str]) -> np.ndarray | None:
    """``Update``'s ``known`` from a JSON file, {trait: {name: prior}}, where every trait has to stand. The prior of one of ``TRAIT`` is [middle, spread]; that of a column is
    {"odds": [middle, spread], "variance": [middle, spread]}, as logarithms of a factor per unit of the column. What isn't named has the prior of a trait on its own."""
    if file is None:
        return None
    known = np.full((2, len(TRAIT) + 2 * len(names)), np.nan)
    for name, given in json.loads(file.read_text())[trait].items():
        if name in TRAIT:
            known[:, TRAIT.index(name)] = given
        else:
            known[:, len(TRAIT) + names.index(name)], known[:, len(TRAIT) + len(names) + names.index(name)] = given["odds"], given["variance"]
    return known


def write(path: Path, found: dict, names: list[str], columns: np.ndarray, base: np.ndarray, people: int, diagonal: np.ndarray, label: str, r2: float) -> None:
    """The law as ``law_test`` reads it, in the trait's own unit per allele."""
    chance, middle, width, small = each(found["numbers"], columns, base)
    _mean, *ends = factors(found) + np.where(np.arange(columns.shape[1]) == 0, FREQUENCY_SLOPE[0], 0.0)
    ends = [np.where(np.arange(end.size) == 0, end, np.exp(end)) for end in ends]
    variance = np.exp(np.concatenate([[found["numbers"][3]], found["numbers"][1] + width * SPREAD]))
    scale = np.exp(small - found["numbers"][3]) * CODES_PER_ALLELE**2 * people / np.maximum(diagonal, 1.0) * (diagonal > 0.0)
    write_law(path, np.column_stack([1.0 - chance, chance[:, None] * SHARES]), np.arange(chance.size), variance, scale, "trait", label=label, commit=commit(), seconds=found["seconds"], converged=True, r2_fit=round(r2, 5),
              names=np.array(names), low=ends[0], high=ends[1], numbers=found["numbers"], matrix=found["matrix"], linear=found["linear"], linear_error=found["linear_error"])


def schedule(asked: str) -> tuple[int, int]:
    rounds, _slash, share = asked.partition("/")
    return int(rounds), int(share or 1)


def main() -> None:
    from benchmarks.averages.yes_no import YesNo
    from benchmarks.contest import processor

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cohort", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("traits", nargs="+")
    parser.add_argument("--take", type=int, default=1)
    parser.add_argument("--rounds", type=schedule, nargs="+", default=[(60, 1)], help="ROUNDS, or ROUNDS/SHARE")
    parser.add_argument("--sweeps", type=int, default=40)
    parser.add_argument("--last", type=int, default=100)
    parser.add_argument("--laws", type=int, default=20, help="drawn from the numbers' posterior for the averaged means, for each of two chains")
    parser.add_argument("--starts", nargs="*", default=["few", "many", "wide"], help="none: only the effects' means under the true law, a yes/no trait's of any parts")
    parser.add_argument("--bend", type=float, default=RARE_VARIANCE, help="the genotype's variance below which an effect's size hardly depends on frequency; 0: a straight line in the logarithms")
    parser.add_argument("--acting", type=float, default=ACTING, help="the prior's middle for the share of records that act")
    parser.add_argument("--known", type=Path, help="priors from other traits, for each trait (``known_of``)")
    parser.add_argument("--first", type=Path, help="a folder of laws that this program wrote for the same traits and starts: go on from their numbers")
    parser.add_argument("--walk", nargs="+", help="learn nothing: the exact log evidence of all records together along each walk, there and back, less that of its first law. A walk is laws with commas: PLACE@WIDTH, a log-normal "
                        "placed as the package's prior; @WIDTH, one with the true law's expected variance; true; form, the true law as far as the learner's columns can say it; or a start, for the law that was learned from it and lies in OUT. The last two come with the log density of the learner's prior")
    given = parser.parse_args()
    began = time.perf_counter()
    records, scores, spread = dict(np.load(given.cohort / "records.npz")), np.load(given.cohort / "scores.npz"), np.load(given.cohort / "spreads.npz")["spread"]
    gram, (names, columns, base) = np.load(given.cohort / "gram.npy"), columns_of(records, spread, given.bend)
    offset = offsets(gram, spread, np.load(given.cohort / "spreads.npz")["left"])
    diagonal = np.diag(gram).astype(np.float64)
    held = np.take(np.load(given.cohort / "codes.npy", mmap_mode="r"), np.flatnonzero(~np.load(given.cohort / "people.npz")["training"]), axis=1).astype(np.float32)
    print("READ", gram.shape[0], "records", f"{time.perf_counter() - began:.0f} s", flush=True)
    with ThreadPoolExecutor(len(os.sched_getaffinity(0))) as pool:
        for name in given.traits:
            trait = Trait(given.cohort, name)
            people = int(trait.training.sum())

            def products_of(take: int) -> Products:
                return Products.of(gram, scores[name], trait.variance * people, people, take) if trait.cases is None else YesNo.read(given.cohort, trait, gram, take, pool)

            products = products_of(1)
            if given.walk:
                truth = true_law(given.cohort / "laws" / f"{name}.true.npz", trait, products)
                if not isinstance(truth, tuple):
                    raise ValueError(f"{name}: a walk needs a true law in which a record acts or doesn't")
                middle = np.where(offset == STILL, STILL - 20.0, truth[1])
                truth = truth[0], middle, 0.05, middle - 16.0
                expected = float((truth[0] * np.exp(truth[1])).sum())
                centre = Update("few", products.level(), columns.shape[1], 1, 1, 0, given.acting).centre
                for number, path in enumerate(given.walk):
                    words, stops = path.split(","), []
                    for word in words:
                        place, _at, width = word.partition("@")
                        if word == "true":
                            stops.append(truth)
                        elif not _at:
                            numbers = in_form(truth, columns, base, offset != STILL, centre[3] - PRIOR_SPREAD[3]) if word == "form" else np.load(given.out / f"{name}.{word}.npz")["numbers"]
                            print("PRIOR", name, word, round(log_prior(numbers, centre), 1), "numbers", np.round(numbers[:4], 2).tolist(), "columns", dict(zip(names, np.round(numbers[4:].reshape(2, -1).T, 2).tolist())), flush=True)
                            stops.append(each(numbers, columns, base))
                        else:
                            stops.append(log_normal(float(place) if place else np.log(expected / np.exp(offset).sum()) - 0.5 * float(width) ** 2, float(width), offset))
                        print("STOP", name, word, "expected variance in all", round(float((stops[-1][0] * np.exp(stops[-1][1] + 0.5 * stops[-1][2] ** 2)).sum()), 5), "middle", round(float(np.mean(stops[-1][1] - offset)), 2), flush=True)
                    for way in ("there", "back"):
                        laws, places = walk(stops if way == "there" else stops[::-1])
                        found, means, noises = heights(products, laws, given.rounds[0][0], given.sweeps, pool, 11 + 1_000_000 * number + (0 if way == "there" else 500_000))
                        found = found - (found[0] if way == "there" else found[-1])
                        for word, at in zip(words if way == "there" else words[::-1], places):
                            print("WALK", name, way, word, json.dumps({"evidence, error, sampling": summed(found[at]), "r2": round(trait.judged(products.per_code(means[at]).astype(np.float32) @ held)[0], 5), "noise": round(noises[at], 5)}),
                                  f"[{time.perf_counter() - began:.0f} s]", flush=True)
                continue
            learned_on = products if given.take == 1 else products_of(given.take)

            def judged(*chains: Sequence[Law | Mixture]) -> tuple[list[float], np.ndarray]:
                """r2 and ``lost`` of two chains together, and the r2 of each, from the laws of each; and the genetic score of both together for everybody held out, in the trait's own unit."""
                means = [means_of(products, laws, given.last, 7_000_000 * copy, pool) for copy, laws in enumerate(chains, 1)]
                scores = [mean.astype(np.float32) @ held for mean in (0.5 * (means[0] + means[1]), *means)]
                together, *alone = map(trait.judged, scores)
                return [round(value, 5) for value in (*together, *(one[0] for one in alone))], scores[0]

            law = true_law(given.cohort / "laws" / f"{name}.true.npz", trait, products)
            truth, score = (None, None) if law is None else judged([law], [law])
            (given.out / "scores").mkdir(parents=True, exist_ok=True)
            if score is not None:
                np.savez(given.out / "scores" / f"{name}.true.npz", genetic_mean=score, commit=commit())
            print("TRUE", name, json.dumps({"r2, lost, chains": truth, "noise": round(trait.noise, 5)}), f"[{time.perf_counter() - began:.0f} s]", flush=True)
            for begin, (rounds, share) in product(given.starts, given.rounds):
                kept = given.out / (f"{name}.{begin}.npz" if len(given.rounds) == 1 else f"{name}.{begin}.{rounds}of{share}.npz")
                found = learn(learned_on, columns, base, begin, rounds, given.sweeps, pool, 11, share, given.acting, known_of(given.known, name, names), np.load(given.first / kept.name)["numbers"] if given.first else None)
                one, passes = [each(found["numbers"], columns, base)], round(1 + (rounds - 1) / share, 1)
                drawn = [each(numbers, columns, base) for numbers in found["draws"][np.linspace(0, len(found["draws"]) - 1, 2 * given.laws).astype(int)]]
                (own, alone), middle = judged(one, one), time.perf_counter()
                averaged, score = judged(drawn[::2], drawn[1::2])
                lasted = round(time.perf_counter() - middle, 1)
                np.savez(given.out / "scores" / kept.name, genetic_mean=score, genetic_mean_of_one_law=alone, commit=commit(), seconds=found["seconds"] + lasted,
                         peak_gb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 / 1e9, 1), cores=len(os.sched_getaffinity(0)), processor=processor())
                write(kept, found, names, columns, base, people, diagonal, f"samples, start {begin}" + (f", one in {given.take}" if given.take > 1 else "") + (f", bend {given.bend:g}" if given.bend != RARE_VARIANCE else "") + (f", acting {given.acting:g}" if given.acting != ACTING else "") + (", priors from other traits" if given.known else ""), own[0])
                print("LEARNED", name, begin, json.dumps({"rounds": rounds, "share": share, "passes": passes, "r2, lost, chains": own, "less the truth": None if truth is None else round(own[0] - truth[0], 5), "averaged": averaged, "averaged less one": round(averaged[0] - own[0], 5), "seconds": found["seconds"], "seconds of the averaged means": lasted,
                                                          **told(found, names), "way": found["way"], "promised": found["promised"], "near": found["near"], "drops": found["drops"]}), f"[{time.perf_counter() - began:.0f} s]", flush=True)


if __name__ == "__main__":
    main()
