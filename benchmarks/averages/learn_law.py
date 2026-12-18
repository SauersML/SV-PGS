"""A law of the effects learned from samples of them, with no bound: steps along the exact log evidence's slope.

    python -m benchmarks.averages.learn_law COHORT OUT TRAIT... [--starts few many wide] [--take 1] [--rounds 60 64/8] [--sweeps 40]

    python -m benchmarks.averages.learn_law COHORT OUT TRAIT... --walk true,-17.1@3,-21.4@4.2

COHORT is one of ``law_test``, with its products; OUT/TRAIT.START.npz is a law for ``law_test test``. Beside each law stands the r2 of its own effects' means
outside the fit, from ``--last`` more rounds with the law held, and that of the true law from the same chain.

The law, its numbers and their learning are ``sv_pgs.effect_law``'s; here are its samples from the table of products, and its judges.

A round goes on with a Gibbs chain of all effects with the law held, a stretch of ``REGION`` neighbouring records at a time and a quarter of the stretches side by side, each with what the others explain
taken off. The noise is what the effects leave of the trait. A yes/no trait has each record's own likelihood and each person's own chance (``yes_no``). With ``--take`` the law is learned on every so many-th stretch alone, and the others stay in the noise.

``--rounds 64/8``: after the first round, which moves every stretch, a round moves one in eight, others each time. The rest stay at their draws and are taken off, so with the law held it is still a chain
of all effects, in another order; and their last slopes count until they move again. Several schedules are learned one after another and judged with the same chains."""
from __future__ import annotations

import argparse
import json
import os
import resource
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import cache
from itertools import product
from pathlib import Path

import numpy as np

from benchmarks import law_test
from benchmarks.averages.law_slopes import placed
from benchmarks.compare_commits import said
from benchmarks.law_test import STRUCTURAL, Trait, commit, write_law
from benchmarks.simulate import CLASSES, CODES_PER_ALLELE
from sv_pgs.annotation_design import LawColumns
from sv_pgs.compiled import compiled
from sv_pgs.effect_law import ACTING, FREQUENCY_SLOPE, MATTERS, PRIOR_SPREAD, SHARES, SPREAD, TRAIT, WIDTHS, OwnColumns, Update, factors, level_of, nodes_of, slopes_of

REGION = 1500
SIDE_BY_SIDE = 4
"""One in so many stretches moves at a time."""
LINK = 0.3
ALL = 16.0
"""The log odds of acting where every record does."""
STEPS = (1.0, 0.5, 0.15, 5.0)
"""The largest of a walk between two laws, in each of ``TRAIT``. The small variance moves only where it is too small to be seen."""
STILL = -30.0
"""The offset of a record that doesn't vary: it says nothing and explains nothing."""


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


def each(numbers: np.ndarray, columns: np.ndarray, base: np.ndarray) -> Law:
    nodes = nodes_of(numbers, columns, base)
    return nodes.acting, numbers[1] + nodes.log_scale, float(np.exp(numbers[2])), numbers[3] + nodes.log_scale


def cut(gram: np.ndarray, length: int, take: int = 1) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """One in ``take`` of the stretches of so many neighbouring records, and the linked pairs in each."""
    diagonal, pairs = np.diag(gram).astype(np.float64), []
    stretches = [np.arange(first, min(first + length, len(gram))) for first in range(0, len(gram), length)][take // 2 :: take]
    for rows in stretches:
        own = np.abs(gram[rows[0] : rows[-1] + 1, rows[0] : rows[-1] + 1])
        pairs.append(np.argwhere(np.triu(own > LINK * np.sqrt(np.maximum(diagonal[rows, None] * diagonal[rows], 1.0)), 1)))
    return stretches, pairs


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
        return cls(gram, scores.astype(np.float64), square, people, *cut(gram, REGION, take))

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

    def about(self, means: np.ndarray, effect: np.ndarray, square: float) -> tuple[Products, np.ndarray]:
        """The products for a likelihood written about the effects ``means``, given per code, and ``effect`` in their unit. ``square``: the sum of the mean ``apart`` over the draws that have these means, which
        tells how far they lie from them. A measured trait's likelihood is the same parabola about every place."""
        return self, effect

    def apart(self, effect: np.ndarray, explained: np.ndarray) -> np.ndarray:
        """Each stretch's part of the sum of squares of what the effects give people, from what it explains of the trait's. True for stretches that have moved since these products were made."""
        return np.array([2.0 * effect[rows] @ self.scores[rows] for rows in self.stretches]) - explained

    def of_code(self, effect: np.ndarray) -> np.ndarray:
        """The products' unit from ``per_code``'s."""
        return effect

    def farthest(self) -> np.ndarray:
        """How far from zero an effect counts at most, in the products' unit [records]."""
        return np.full(len(self.gram), np.inf)

    def rise(self, noise: float, before: np.ndarray, after: np.ndarray, image_before: np.ndarray, image_after: np.ndarray) -> float:
        """How far the log likelihood of all effects rises from ``before`` to ``after``. ``image_before``, ``image_after``: the products of all records with them."""
        return float((after - before) @ (self.scores - 0.5 * (image_before + image_after))) / noise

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
    if not np.isfinite(means).all():
        raise ValueError(f"the effects' means aren't numbers in {np.count_nonzero(~np.isfinite(means))} records, the first of them {np.flatnonzero(~np.isfinite(means))[:10].tolist()}")
    return [found[at] for at in moving], means


def means_of(products: Products, laws: Sequence[Law | Mixture], rounds: int, seed: int, pool: ThreadPoolExecutor, start: np.ndarray | None = None) -> np.ndarray:
    """The effects' means, averaged over the laws, per code. The ``rounds`` are shared out evenly, and a fifth of each law's is for settling. ``start`` holds the first effects, none if not given.
    A tenth as many rounds come before with the first law. They count for nothing but the effects that the likelihood is then written about."""
    effect, explained, total = np.zeros(len(products.gram)) if start is None else start.astype(np.float64), np.zeros(len(products.stretches)), np.zeros(len(products.gram))
    own, before, early, square, prior = rounds // len(laws), rounds // 10, np.zeros(len(products.gram)), 0.0, cache(products.priors(laws[0]))
    for turn in range(before):
        early += swept(products, prior, effect, explained, 0, 10, seed + 1000 * (rounds + turn), pool)[1] / before
        square += products.apart(effect, explained).sum() / before
    products, effect = products.about(products.per_code(early), effect, square) if before else (products, effect)
    for place, law in enumerate(laws):
        prior = cache(products.priors(law))
        with said(f"law {place + 1} of {len(laws)}"):
            for turn in range(own):
                _slopes, means = swept(products, prior, effect, explained, 0, 10, seed + 1000 * (place * own + turn), pool)
                if turn >= own // 5:
                    total += products.per_code(means)
    return total / (len(laws) * (own - own // 5))


def learn(products: Products, columns: np.ndarray, base: np.ndarray, name: str, rounds: int, sweeps: int, pool: ThreadPoolExecutor, seed: int, share: int = 1,
          acting: float = ACTING, known: np.ndarray | None = None, first_numbers: np.ndarray | None = None) -> dict:
    """What ``Update`` has found with the slopes from the table of products, and the way there. After the first round one stretch in ``share`` moves a round. ``first_numbers`` stand in for the start's.
    After a twentieth and after half of the rounds the likelihood is written about the effects' means since it was last: the first read finds the strong ones, whose likelihood is only then as wide
    as their standard error says."""
    began, stretches = time.perf_counter(), len(products.stretches)
    update = Update(name, products.level(), columns.shape[1], stretches, rounds, seed, acting, known)
    update.numbers = update.numbers if first_numbers is None else first_numbers
    effect, explained, way, promised = np.zeros(len(products.gram)), np.zeros(stretches), [], []
    (middle, total, times), (square, often) = np.zeros((3, len(products.gram))), np.zeros((2, stretches))
    for turn in range(rounds):
        if turn in (rounds // 20, rounds // 2) and times.any():
            middle = np.where(times > 0.0, products.per_code(total / np.maximum(times, 1.0)), middle)
            products, effect = products.about(middle, effect, float((square / np.maximum(often, 1.0)).sum()))
            (total, times), (square, often) = np.zeros((2, len(products.gram))), np.zeros((2, stretches))
        by, first = (1, 0) if turn == 0 else (share, turn % share)
        parts, means = swept(products, products.priors(each(update.numbers, columns, base)), effect, explained, sweeps if turn == 0 else sweeps // 8, sweeps, seed + 1000 * turn, pool, by, first)
        moved = range(first, stretches, by)
        square[moved] += products.apart(effect, explained)[moved]
        often[moved] += 1.0
        for at in moved:
            total[products.stretches[at]] += means[products.stretches[at]]
            times[products.stretches[at]] += 1.0
        gain = update.take(moved, [slopes_of(own, columns[products.stretches[at]], update.pieces) for own, at in zip(parts, moved, strict=True)])
        promised.append(round(gain, 1))
        if turn % max(rounds // 6, 1) == 0 or turn == rounds - 1:
            way.append({"round": turn, "promised": round(gain, 2), "noise": round(products.noise(explained), 5), "numbers": np.round(update.numbers[:4], 2).tolist()})
    return {**update.found(), "way": way, "promised": promised, "seconds": round(time.perf_counter() - began, 1)}


def spread_of(gram: np.ndarray, people: int) -> np.ndarray:
    """Every stored genotype's variance per allele among the ``people`` in training, whose products ``gram`` holds, beyond the covariates: the square of the standard deviation that ``Products`` goes by.
    ``law_test.spreads`` counts the people outside the fit as well. In a small study a record can vary almost only among these, and with their variance the law would let its effect per allele be
    thousands of times larger than that of others, on what one carrier or none says."""
    return np.diag(gram).astype(np.float64) / (people * CODES_PER_ALLELE**2)


def offsets(gram: np.ndarray, spread: np.ndarray, left: np.ndarray) -> np.ndarray:
    """What the package adds to every record's log variance per standard deviation, where a standard deviation is what the covariates leave of it, ``left`` (``spread_of``)."""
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
    law = law_test.Law(file, trait.cases, trait.slope)
    share, variance, size = law.share[law.kind], law.variance, law.scale / CODES_PER_ALLELE**2 * np.diag(products.gram) / products.people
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
    table = np.column_stack([np.ones(chance.size), columns[:]]) * weight[:, None]
    odds, sizes = (np.linalg.lstsq(table, weight * values, rcond=1e-8)[0] for values in (np.log(chance / (1.0 - chance)), middle - base))
    return np.concatenate([[odds[0], sizes[0] - 0.5 * width**2, np.log(width), small], odds[1:], sizes[1:]])


def log_prior(numbers: np.ndarray, centre: np.ndarray) -> float:
    """The log density of the learner's prior at some numbers, up to a constant. Every column counts as one that matters: the narrow prior of the others is high, but holds no more than half."""
    own = (numbers.size - 4) // 2
    squares = np.square(numbers[4 : 4 + own]) + np.square(numbers[4 + own :])
    columns = np.log((MATTERS / np.square(WIDTHS[1:]) * np.exp(-0.5 * squares[:, None] / np.square(WIDTHS[1:]))).sum(axis=1))
    return float(columns.sum() - 0.5 * np.square((numbers[:4] - centre[:4]) / PRIOR_SPREAD).sum())


def told(found: dict, names: Sequence[str]) -> dict:
    """The numbers with their standard errors, and what each column does to the expected variance: the factor per unit, or for frequency the power per allele, with its 95 % interval, and the chance that the column matters."""
    numbers, errors, count = found["numbers"], found["draws"].std(axis=0), len(names)
    row = {name: [round(float(numbers[at]), 2), round(float(errors[at]), 2)] for at, name in enumerate(TRAIT)} | {"moved": found["moved"], "chance": np.round(found["chance"], 2).tolist()}
    for name, interval, odds, variance, matters in zip(names, factors(found).T, numbers[4:], numbers[4 + count :], found["matters"]):
        said = {"power": np.round(interval + FREQUENCY_SLOPE[0], 3).tolist()} if name == "frequency" else {"factor": [float(f"{value:.3g}") for value in np.exp(interval)]}
        row[name] = {**said, "odds": round(float(odds), 2), "variance": round(float(variance), 2), "matters": round(float(matters), 2)}
    return row


def columns_of(records: dict[str, np.ndarray], spread: np.ndarray, people: int) -> tuple[LawColumns, OwnColumns, np.ndarray]:
    """``LawColumns``, its columns and the log scale for a cohort's records and the annotations that it names, ``law_test``'s. ``spread``: ``spread_of`` the ``people``. None counts
    as rarer than with one allele among them, for they don't say how much rarer it is. On the straight line in the logarithms a genotype that hardly varies in the fit would lie so far outside
    that a law drawn a little steeper than the true one gives it any effect at all. A cohort says nothing about its records' reliability, so each counts as the true genotype."""
    annotations = {str(name): records[name] for name in records["annotation_names"]}
    variance = np.maximum(spread, 1.0 / people)
    kinds = {name: np.isin(records["kind"], [CLASSES.index(own) for own in classes]) for name, classes in (("repeat", ("str_vntr_repeat",)), ("indel", ("deletion", "insertion")))}
    design = LawColumns.of(variance, np.zeros(spread.size), records["kind"] >= STRUCTURAL, records["sv_length"], kinds, annotations, {})
    columns, scale = design.at(slice(None), variance)
    return design, columns, scale + np.log(np.maximum(spread, 1e-12) / variance)


def known_of(file: Path | None, trait: str, names: Sequence[str]) -> np.ndarray | None:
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


def write(path: Path, found: dict, design: LawColumns, columns: np.ndarray, base: np.ndarray, people: int, diagonal: np.ndarray, label: str, r2: float) -> None:
    """The law as ``law_test`` reads it, in the trait's own unit per allele, and its numbers with all that they go with (``LawColumns``)."""
    chance, middle, width, small = each(found["numbers"], columns, base)
    _mean, *ends = factors(found) + np.where(np.arange(columns.shape[1]) == 0, FREQUENCY_SLOPE[0], 0.0)
    ends = [np.where(np.arange(end.size) == 0, end, np.exp(end)) for end in ends]
    variance = np.exp(np.concatenate([[found["numbers"][3]], found["numbers"][1] + width * SPREAD]))
    scale = np.exp(small - found["numbers"][3]) * CODES_PER_ALLELE**2 * people / np.maximum(diagonal, 1.0) * (diagonal > 0.0)
    write_law(path, np.column_stack([1.0 - chance, chance[:, None] * SHARES]), np.arange(chance.size), variance, scale, "trait", label=label, commit=commit(), seconds=found["seconds"], converged=True, r2_fit=round(r2, 5),
              names=np.array(design.names), means=design.means, spreads=design.spreads, level=design.level, low=ends[0], high=ends[1], numbers=found["numbers"], matrix=found["matrix"], linear=found["linear"], linear_error=found["linear_error"], by_round=found["by_round"])


def schedule(asked: str) -> tuple[int, int]:
    rounds, _slash, share = asked.partition("/")
    return int(rounds), int(share or 1)


def main() -> None:
    from benchmarks.averages.yes_no import YesNo
    from benchmarks.machine import processor

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cohort", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("traits", nargs="+")
    parser.add_argument("--take", type=int, default=1)
    parser.add_argument("--rounds", type=schedule, nargs="+", default=[(60, 1)], help="ROUNDS, or ROUNDS/SHARE")
    parser.add_argument("--sweeps", type=int, default=40)
    parser.add_argument("--last", type=int, default=100)
    parser.add_argument("--laws", type=int, default=20, help="drawn from the numbers' posterior for the averaged means, for each of two chains; 0: no such means")
    parser.add_argument("--starts", nargs="*", default=["few", "many", "wide"], help="none: only the effects' means under the laws of --held")
    parser.add_argument("--held", nargs="+", default=["true"], help="laws of the cohort, laws/TRAIT.LABEL.npz, each held while the effects are sampled, before any is learned; a yes/no trait's may have any parts")
    parser.add_argument("--acting", type=float, default=ACTING, help="the prior's middle for the share of records that act")
    parser.add_argument("--known", type=Path, help="priors from other traits, for each trait (``known_of``)")
    parser.add_argument("--first", type=Path, help="a folder of laws that this program wrote for the same traits and starts: go on from their numbers")
    parser.add_argument("--walk", nargs="+", help="learn nothing: the exact log evidence of all records together along each walk, there and back, less that of its first law. A walk is laws with commas: PLACE@WIDTH, a log-normal "
                        "placed as the package's prior; @WIDTH, one with the true law's expected variance; true; form, the true law as far as the learner's columns can say it; or a start, for the law that was learned from it and lies in OUT. The last two come with the log density of the learner's prior")
    given = parser.parse_args()
    began = time.perf_counter()
    records, scores, training = dict(np.load(given.cohort / "records.npz")), np.load(given.cohort / "scores.npz"), np.load(given.cohort / "people.npz")["training"]
    gram = np.load(given.cohort / "gram.npy")
    spread = spread_of(gram, int(training.sum()))
    (design, columns, base), offset = columns_of(records, spread, int(training.sum())), offsets(gram, np.load(given.cohort / "spreads.npz")["spread"], spread)
    diagonal = np.diag(gram).astype(np.float64)
    held = np.take(np.load(given.cohort / "codes.npy", mmap_mode="r"), np.flatnonzero(~training), axis=1).astype(np.float32)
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
                            print("PRIOR", name, word, round(log_prior(numbers, centre), 1), "numbers", np.round(numbers[:4], 2).tolist(), "columns", dict(zip(design.names, np.round(numbers[4:].reshape(2, -1).T, 2).tolist())), flush=True)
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
                with said(f"trait {name}"):
                    means = [means_of(products, laws, given.last, 7_000_000 * copy, pool) for copy, laws in enumerate(chains, 1)]
                scores = [mean.astype(np.float32) @ held for mean in (0.5 * (means[0] + means[1]), *means)]
                together, *alone = map(trait.judged, scores)
                return [round(value, 5) for value in (*together, *(one[0] for one in alone))], scores[0]

            truth = None
            (given.out / "scores").mkdir(parents=True, exist_ok=True)
            for label in given.held:
                law = true_law(given.cohort / "laws" / f"{name}.{label}.npz", trait, products)
                under, score = (None, None) if law is None else judged([law], [law])
                if score is not None:
                    np.savez(given.out / "scores" / f"{name}.{label}.npz", genetic_mean=score, commit=commit())
                truth = under if label == "true" else truth
                less = {} if label == "true" or under is None or truth is None else {"less the truth": round(under[0] - truth[0], 5)}
                print(*(("TRUE", name) if label == "true" else ("HELD", name, label)), json.dumps({"r2, lost, chains": under, **less, "noise": round(trait.noise, 5)}), f"[{time.perf_counter() - began:.0f} s]", flush=True)
            for begin, (rounds, share) in product(given.starts, given.rounds):
                kept = given.out / (f"{name}.{begin}.npz" if len(given.rounds) == 1 else f"{name}.{begin}.{rounds}of{share}.npz")
                with said(f"trait {name}, start {begin}"):
                    found = learn(learned_on, columns, base, begin, rounds, given.sweeps, pool, 11, share, given.acting, known_of(given.known, name, design.names), np.load(given.first / kept.name)["numbers"] if given.first else None)
                one, passes = [each(found["numbers"], columns, base)], round(1 + (rounds - 1) / share, 1)
                drawn = [each(numbers, columns, base) for numbers in found["draws"][np.linspace(0, len(found["draws"]) - 1, 2 * given.laws).astype(int)]]
                (own, alone), middle = judged(one, one), time.perf_counter()
                averaged, score = judged(drawn[::2], drawn[1::2]) if drawn else (None, alone)
                lasted = round(time.perf_counter() - middle, 1)
                np.savez(given.out / "scores" / kept.name, genetic_mean=score, genetic_mean_of_one_law=alone, commit=commit(), seconds=found["seconds"] + lasted,
                         peak_gb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 / 1e9, 1), cores=len(os.sched_getaffinity(0)), processor=processor())
                write(kept, found, design, columns, base, people, diagonal, f"samples, start {begin}" + (f", one in {given.take}" if given.take > 1 else "") + (f", acting {given.acting:g}" if given.acting != ACTING else "") + (", priors from other traits" if given.known else ""), own[0])
                print("LEARNED", name, begin, json.dumps({"rounds": rounds, "share": share, "passes": passes, "r2, lost, chains": own, "less the truth": None if truth is None else round(own[0] - truth[0], 5), "averaged": averaged, "averaged less one": round(averaged[0] - own[0], 5) if averaged else None, "seconds": found["seconds"], "seconds of the averaged means": lasted,
                                                          **told(found, design.names), "way": found["way"], "promised": found["promised"], "near": found["near"], "away": found["away"], "drops": found["drops"]}), f"[{time.perf_counter() - began:.0f} s]", flush=True)


if __name__ == "__main__":
    main()
