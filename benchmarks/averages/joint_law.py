"""A trait's effects and the numbers of their law drawn in turn in one chain, so that the effects' means are over all laws that the data allow, each as often as they allow it.

    python -m benchmarks.averages.joint_law COHORT OUT TRAIT... [--rounds 300] [--chains 16] [--limit] [--one LAWS]

``learn_law`` finds one law, and takes how far others are allowed from a quadratic of the log evidence. In a small study that is no quadratic: more variance than the data have is soon ruled out, and less
of it hardly ever. Here nothing is taken from it. The law and its prior are ``sv_pgs.effect_law``'s, the draws of the effects ``learn_law.sampled``'s, and the target is the exact posterior of both
together but for a measured trait's noise, which is what the effects leave of it.

A round draws all effects a few times with the law held, and then the law with the effects held:

- all numbers at once, along their slope and scattered as the effects and the columns' prior widths let them (what the effects say is measured on the way and fixed before anything is kept),
- each column's prior width given its two numbers, and one column's together with them, which takes it in one step to where it doesn't matter,
- the share of the columns that matter,
- the overall size of all effects together with both of the law's variances,
- and a few changes of the law that take every effect along at its own rank (``LawChain.carry``). With the effects held a law moves by no more than its own error given all of them,
  which with little signal is far less than what the data allow: chains then stay near their starts.

The first third of the rounds counts for nothing. Every second chain starts from ``wide``, the others from ``few``. With few acting records those from ``wide`` stay where nearly all records act, at very
different sizes, though the evidence there is tens of log units lower. So each start counts by the weight of its place (``joint``), and the r2 of each start stands beside that of both.

What is known of the law before the data is a ``Prior``: a normal density for each number, and any further log densities of all of them. ``--limit`` adds one that rules out laws which expect more variance
than a trait can have.

``inside``: the share of the people outside the fit whose genetic value lies in the 95 % interval of their score, from whole states of the chains. ``--one`` holds each trait's law at the one that
``learn_law`` left in the folder LAWS from ``few``: what one law gives with the same draws of the effects."""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.special import expit, logsumexp
from scipy.stats import t as student

from benchmarks.averages.learn_law import Products, columns_of, each, spread_of
from benchmarks.averages.same_people import noiseless
from benchmarks.averages.yes_no import YesNo, constant_for
from benchmarks.judge import score_beyond
from benchmarks.law_test import Trait, commit
from sv_pgs.binary_likelihood import LOGISTIC_VARIANCE
from sv_pgs.compiled import compiled
from sv_pgs.effect_law import FREQUENCY_SLOPE, MATTERS, PRIOR_SPREAD, SHARES, SPREAD, TRAIT, WIDTHS, OwnColumns, Update, factors, nodes_of, second_moment, slopes_of
from sv_pgs.prior_average import HERITABILITY_MEDIAN_ODDS, law_heritability

SWEEPS = 5
STEPS = (1.2, 0.4)
"""The scatter of a step of all numbers, over what the effects and the prior leave them: about the best where that is all there is to know, and a small one for where it isn't."""
STATES = 8
"""How many whole states each chain leaves for the intervals, evenly over the rounds that count."""
FADES = 0.95
"""What a round's information counts of what it did one round later: the first rounds of a far start say nothing about where the chain ends."""
SIZES = (0.02, 0.1, 0.5)
"""The scatter of the steps in the log of the effects' overall size, small and large in turn."""
CARRIES, CARRIED, WIDEST = 3, (0.3, 1.0, 3.0), 2.5
"""How many steps of a round take the effects along, each at the cost of one product with all records; their scatter, one of these each time; and the largest log width that they go to: there the nodes lie
6 apart in the log variance."""


class Alone:
    """A pool of the thread that asks: every chain has one."""

    map = staticmethod(map)


@compiled(nogil=True, error_model="numpy")
def said_of(square, odds, scale, middle, width, small, slopes):
    """The log density of the effects under a law, and in ``slopes`` [4, records] each record's slope of it in the numbers of ``TRAIT``. ``square``: each effect's square per standard deviation."""
    count, size, total = square.shape[0], SPREAD.shape[0], 0.0
    inverse, constant, part = np.empty(size), np.empty(size), np.empty(size)
    for m in range(size):
        place = middle + width * SPREAD[m]
        inverse[m], constant[m] = np.exp(-place), np.log(SHARES[m]) - 0.5 * place
    inverse_small = np.exp(-small)
    for j in range(count):
        own = square[j] * np.exp(-scale[j])
        act, rest = -np.log1p(np.exp(-odds[j])), -np.log1p(np.exp(odds[j]))
        other, top = rest - 0.5 * (small + own * inverse_small), -1e300
        for m in range(size):
            part[m] = act + constant[m] - 0.5 * own * inverse[m]
            top = max(top, part[m])
        top, whole = max(top, other), 0.0
        for m in range(size):
            part[m] = np.exp(part[m] - top)
            whole += part[m]
        acting, other = whole, np.exp(other - top)
        whole += other
        total += top + np.log(whole) - 0.5 * scale[j]
        slopes[0, j], slopes[1, j], slopes[2, j] = acting / whole - 1.0 / (1.0 + np.exp(-odds[j])), 0.0, 0.0
        for m in range(size):
            slope = 0.5 * part[m] / whole * (own * inverse[m] - 1.0)
            slopes[1, j] += slope
            slopes[2, j] += slope * SPREAD[m] * width
        slopes[3, j] = 0.5 * other / whole * (own * inverse_small - 1.0)
    return total


@compiled(nogil=True, error_model="numpy")
def ranked(size, act, sds, small):
    """The chance that an effect is no larger than ``size``, that it is larger, and the density of its size. ``sds``: the acting records' standard deviations at the nodes; ``small``: the others'."""
    below, above, density = 0.0, 0.0, 0.0
    for m in range(sds.shape[0] + 1):
        weight, sd = (1.0 - act, small) if m == sds.shape[0] else (act * SHARES[m], sds[m])
        z = size / sd
        if z < 0.5:
            inside = math.erf(z * math.sqrt(0.5))
            outside = 1.0 - inside
        else:
            outside = math.erfc(z * math.sqrt(0.5))
            inside = 1.0 - outside
        below += weight * inside
        above += weight * outside
        density += weight * math.sqrt(2.0 / math.pi) * math.exp(-0.5 * z * z) / sd
    return below, above, density


@compiled(nogil=True, error_model="numpy")
def carried(effect, odds, scale, sds, small, odds_to, scale_to, sds_to, small_to, out):
    """In ``out`` every effect per standard deviation at the rank under the second law that it has under the first, by Newton's steps in the logs of its size and of its rank. ``scale``: each record's own
    factor on the standard deviations. False where a rank is too far out to be a number; then the law can't be changed so."""
    for j in range(effect.shape[0]):
        size = abs(effect[j]) / scale[j]
        if size == 0.0:
            out[j] = 0.0
            continue
        below, above, density = ranked(size, 1.0 / (1.0 + math.exp(-odds[j])), sds, small)
        act = 1.0 / (1.0 + math.exp(-odds_to[j]))
        # The nearer end gives the rank its digits.
        lower = below < 0.5
        aim = below if lower else above
        if not aim > 1e-280:
            return False
        aim, place, left, right, found = math.log(aim), math.log(size), -np.inf, np.inf, False
        for _step in range(200):
            below, above, density = ranked(math.exp(place), act, sds_to, small_to)
            rank = below if lower else above
            if rank < 1e-300:
                gap, slope = -np.inf if lower else np.inf, 0.0
            else:
                gap, slope = (math.log(rank) - aim) * (1.0 if lower else -1.0), math.exp(place) * density / rank
            if abs(gap) < 1e-11:
                found = True
                break
            if gap > 0.0:
                right = place
            else:
                left = place
            there = place + (min(max(-gap / slope, -4.0), 4.0) if slope > 0.0 else -2.0 if gap > 0.0 else 2.0)
            if not left < there < right:
                there = 0.5 * (left + right) if left > -np.inf and right < np.inf else place + (-2.0 if gap > 0.0 else 2.0)
            if there == place:
                found = True
                break
            place = there
        if not found:
            return False
        out[j] = math.copysign(math.exp(place) * scale_to[j], effect[j])
    return True


@dataclass(frozen=True)
class Prior:
    """What is known of a law's numbers before the data, but for the columns' widths, which are learned."""

    centre: np.ndarray
    """[numbers]"""
    spread: np.ndarray = field(default_factory=PRIOR_SPREAD.copy)
    """The normal density's standard deviations of the four numbers of ``TRAIT``."""
    others: Sequence[Callable[[np.ndarray], float]] = ()
    """Log densities of all the numbers beside the normal ones, up to a constant; -inf is allowed. A step only has to weigh them, so none needs a slope."""

    def of(self, numbers: np.ndarray) -> float:
        return float(-0.5 * np.square((numbers[:4] - self.centre[:4]) / self.spread).sum()) + sum(other(numbers) for other in self.others)


def limit(columns: np.ndarray, base: np.ndarray, unexplained: float) -> Callable[[np.ndarray], float]:
    """No law expects much more variance than a trait can have: the upper half of the package's prior of the heritability (``prior_average.heritability_prior``) for the one that a law expects, and even
    below its median, for a trait may well have none. ``unexplained``: the variance that nothing explains, in the unit of the law's variances."""
    own, middle = np.ones(len(base), dtype=bool), np.log(HERITABILITY_MEDIAN_ODDS)

    def log_density(numbers: np.ndarray) -> float:
        with np.errstate(all="ignore"):  # a law whose variances are too large to be numbers has no chance
            law = nodes_of(numbers, columns, base)
            # The mean of W / (W + s) is never above that at the mean of W, so mostly nothing more has to be known.
            if second_moment(law).sum() <= HERITABILITY_MEDIAN_ODDS * unexplained:
                return 0.0
            try:
                odds = law_heritability(law, own)(-np.log(unexplained))
            except (FloatingPointError, ValueError, OverflowError, MemoryError):
                return -np.inf
        return -0.5 * (0.5 * max(odds - middle, 0.0)) ** 2 if np.isfinite(odds) else -np.inf

    return log_density


def learners(products: Products, columns: np.ndarray | OwnColumns) -> Prior:
    """``effect_law``'s prior for the trait of these ``products``."""
    return Prior(Update("few", products.level(), columns.shape[1], len(products.stretches), 1, 11).centre)


def limited(products: Products, columns: np.ndarray | OwnColumns, base: np.ndarray) -> Prior:
    """``effect_law``'s prior with the ``limit`` for the trait of these ``products``."""
    there, whole = np.diag(products.gram) > 0.0, products.noise(np.zeros(1))
    # A yes/no trait's effects are counted on 0 and 1: those on the log odds times the mean weight, which is its noise.
    unexplained = whole if type(products) is Products else LOGISTIC_VARIANCE * whole**2
    return Prior(learners(products, columns).centre, others=(limit(columns[there], base[there], unexplained),))


class Parabola:
    """A measured trait's log likelihood when all effects change at once. ``whole``: what the genotypes make of the effects, in proportion to them."""

    def __init__(self, products: Products, effect: np.ndarray, _explained: np.ndarray) -> None:
        self.products, self.whole = products, products.gram @ effect.astype(np.float32)
        self.noise = products.noise(np.array([effect @ (2.0 * products.scores - self.whole)]))

    def of(self, effect: np.ndarray) -> np.ndarray:
        return self.products.gram @ effect.astype(np.float32)

    def height(self, effect: np.ndarray, whole: np.ndarray) -> float:
        return float(effect @ (self.products.scores - 0.5 * whole)) / self.noise

    def explained(self, effect: np.ndarray, whole: np.ndarray) -> np.ndarray:
        """What ``swept`` keeps beside the effects."""
        return np.add.reduceat(effect * (2.0 * self.products.scores - whole), [rows[0] for rows in self.products.stretches])


class Answers:
    """The same of a yes/no trait. The constant goes along: it stays as far as it is from the one with which the effects and the covariates' slopes without records expect as many cases as there are. That
    shifts it by what the effects alone decide, which changes no volume, so that the likelihood decides by itself."""

    def __init__(self, products: YesNo, effect: np.ndarray, odds: np.ndarray) -> None:
        self.products, self.whole = products, products.given(effect)
        self.beyond = odds - self.centred(self.whole)

    def centred(self, whole: np.ndarray) -> np.ndarray:
        there = self.products.odds + whole
        return there + constant_for(there, self.products.values.sum())

    def of(self, effect: np.ndarray) -> np.ndarray:
        return self.products.given(effect)

    def height(self, effect: np.ndarray, whole: np.ndarray) -> float:
        odds = self.explained(effect, whole)
        return float(self.products.values @ odds - np.logaddexp(0.0, odds).sum())

    def explained(self, _effect: np.ndarray, whole: np.ndarray) -> np.ndarray:
        return self.centred(whole) + self.beyond


class LawChain:
    """The law's side of a chain."""

    def __init__(self, first: np.ndarray, before: Prior, columns: np.ndarray, base: np.ndarray, rng: np.random.Generator) -> None:
        self.numbers, self.before, self.columns, self.base, self.rng = first.copy(), before, columns, base, rng
        self.count = columns.shape[1]
        self.width, self.share = np.full(self.count, WIDTHS.size // 2), 0.5
        """Each column's place in ``WIDTHS``, and the share of the columns that matter."""
        self.seen, self.times = np.zeros((first.size, first.size)), 0.0
        """The sum of the information that the effects had about the numbers, and of how many rounds, older ones for less."""
        self.taken, self.tried, self.carried, self.carries = 0, 0, 0, 0
        self.weighed: dict[bytes, float] = {}
        """The prior of the last few numbers, for it may take long."""

    def density(self, numbers: np.ndarray, square: np.ndarray) -> tuple[float, np.ndarray]:
        """The log density of the effects, and each record's slope of it [4, records]."""
        slopes = np.empty((4, square.size))
        return said_of(square, numbers[0] + self.columns @ numbers[4 : 4 + self.count], self.base + self.columns @ numbers[4 + self.count :], numbers[1], np.exp(numbers[2]), numbers[3], slopes), slopes

    def prior(self, numbers: np.ndarray, width: np.ndarray) -> float:
        """Of the numbers at the columns' ``width``, up to what changes with neither."""
        pairs = np.square(numbers[4:].reshape(2, -1)).sum(axis=0)
        return self.known(numbers) - float((0.5 * pairs / np.square(WIDTHS[width]) + 2.0 * np.log(WIDTHS[width])).sum())

    def known(self, numbers: np.ndarray) -> float:
        """``before`` of the numbers, asked once."""
        key = numbers.tobytes()
        if key not in self.weighed:
            if len(self.weighed) > 3:
                self.weighed.pop(next(iter(self.weighed)))
            self.weighed[key] = self.before.of(numbers)
        return self.weighed[key]

    def precision(self) -> np.ndarray:
        """Of the numbers' prior at the columns' widths."""
        return np.concatenate([self.before.spread, np.tile(WIDTHS[self.width], 2)]) ** -2.0

    def pull(self, numbers: np.ndarray, slopes: np.ndarray) -> np.ndarray:
        """The slope of the log posterior given the effects, but for the prior's ``others``."""
        data = np.concatenate([slopes.sum(axis=1), slopes[0] @ self.columns, (slopes[1] + slopes[3]) @ self.columns])
        return data - self.precision() * (numbers - self.before.centre)

    def chances(self) -> np.ndarray:
        """The log prior chance of each width."""
        return np.log(np.concatenate([[1.0 - self.share], self.share * MATTERS]))

    def look(self, square: np.ndarray) -> None:
        """Takes the effects' information about the numbers from the records' slopes at this law. Not called any more once something is kept."""
        _density, slopes = self.density(self.numbers, square)
        every = np.column_stack([slopes.T, slopes[0][:, None] * self.columns, (slopes[1] + slopes[3])[:, None] * self.columns])
        self.seen, self.times = FADES * self.seen + every.T @ every, FADES * self.times + 1.0

    def move(self, square: np.ndarray) -> None:
        rng, whole = self.rng, self.seen / self.times + np.diag(self.precision())
        root = np.linalg.cholesky(whole)
        here, slopes = self.density(self.numbers, square)
        pull = self.pull(self.numbers, slopes)
        for scatter in STEPS:
            along = 0.5 * scatter**2 * np.linalg.solve(whole, pull)
            step = along + scatter * np.linalg.solve(root.T, rng.standard_normal(pull.size))
            there = self.numbers + step
            found, slopes = self.density(there, square)
            its_pull = self.pull(there, slopes)
            back = -step - 0.5 * scatter**2 * np.linalg.solve(whole, its_pull)
            gain = found - here + self.prior(there, self.width) - self.prior(self.numbers, self.width)
            gain += 0.5 * float((step - along) @ whole @ (step - along) - back @ whole @ back) / scatter**2
            self.tried += 1
            if np.log(rng.random()) < gain:
                self.numbers, here, pull, self.taken = there, found, its_pull, self.taken + 1
        chances = self.chances()
        for column in range(self.count):
            log = chances - 0.5 * np.square(self.numbers[[4 + column, 4 + self.count + column]]).sum() / np.square(WIDTHS) - 2.0 * np.log(WIDTHS)
            reach = np.cumsum(np.exp(log - log.max()))
            self.width[column] = min(int(np.searchsorted(reach, rng.random() * reach[-1])), WIDTHS.size - 1)
        # The pair in units of its width stays, so that its own prior does: what counts are the effects and the width's chance.
        column, to, there = int(rng.integers(self.count)), int(rng.integers(WIDTHS.size)), self.numbers.copy()
        there[[4 + column, 4 + self.count + column]] *= WIDTHS[to] / WIDTHS[self.width[column]]
        others = self.known(there) - self.known(self.numbers)
        if np.log(rng.random()) < self.density(there, square)[0] - here + others + chances[to] - chances[self.width[column]]:
            self.numbers, self.width[column] = there, to
        mattering = int((self.width > 0).sum())
        self.share = float(np.clip(rng.beta(1.0 + mattering, 1.0 + self.count - mattering), 1e-9, 1.0 - 1e-9))

    def size(self, height: Callable[[float], float]) -> float:
        """The factor of all effects, for their log likelihood ``height`` at one. With both variances times its square the effects' own density stays, and only the numbers' prior changes."""
        whole, here = 1.0, height(1.0)
        for scatter in SIZES:
            step = scatter * self.rng.standard_normal()
            there, found = self.numbers.copy(), height(whole * np.exp(step))
            there[[1, 3]] += 2.0 * step
            if np.log(self.rng.random()) < found - here + self.prior(there, self.width) - self.prior(self.numbers, self.width):
                self.numbers, here, whole = there, found, whole * float(np.exp(step))
        return float(whole)

    def laid(self, numbers: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """Each record's log odds of acting and its factor on the standard deviations, and these at the nodes."""
        return (numbers[0] + self.columns @ numbers[4 : 4 + self.count], np.exp(0.5 * (self.base + self.columns @ numbers[4 + self.count :])), np.exp(0.5 * (numbers[1] + np.exp(numbers[2]) * SPREAD)),
                float(np.exp(0.5 * numbers[3])))

    def turned(self, products: Products, effect: np.ndarray, explained: np.ndarray, varies: np.ndarray, unit: np.ndarray, looking: bool) -> tuple[np.ndarray, np.ndarray]:
        """All steps of a round that change the law, after its sweeps: the effects, and what ``swept`` keeps beside them. ``varies``: the records of the law; ``unit``: a standard deviation's effect in the
        products' unit."""
        trait = (Parabola if type(products) is Products else Answers)(products, effect, explained)
        effect = effect * self.size(lambda factor: trait.height(factor * effect, factor * trait.whole))
        square = np.square(effect[varies] / unit[varies])
        if looking:
            self.look(square)
        self.move(square)

        def everywhere(own: np.ndarray) -> np.ndarray:
            there = effect.copy()
            there[varies] = own * unit[varies]
            return there

        effect = everywhere(self.carry(effect[varies] / unit[varies], lambda own: trait.height(there := everywhere(own), trait.of(there))))
        return effect, trait.explained(effect, trait.of(effect))

    def carry(self, effect: np.ndarray, height: Callable[[np.ndarray], float]) -> np.ndarray:
        """Changes the law and takes every effect, per standard deviation, along at its own rank. The ranks have the same distribution under every law, so what decides is the likelihood, whose log is
        ``height`` of the effects, and the prior of the numbers. The share that acts moves with what all acting records are expected to have, and so does the width; a column comes from its own prior,
        width and both numbers, where only the likelihood is left to decide."""
        rng, here, laid = self.rng, height(effect), self.laid(self.numbers)
        for what in rng.integers(5, size=CARRIES):  # a number of ``TRAIT``, or a column
            there, widths, step = self.numbers.copy(), self.width.copy(), rng.choice(CARRIED) * rng.standard_normal()
            if what == 4:
                column, chances = int(rng.integers(self.count)), np.exp(self.chances())
                widths[column] = rng.choice(WIDTHS.size, p=chances / chances.sum())
                pair = [4 + column, 4 + self.count + column]
                there[pair] = WIDTHS[widths[column]] * rng.standard_normal(2)
                gain = self.known(there) - self.known(self.numbers)
            else:
                there[what] += 0.5 * step if what == 2 else step
                if what == 2 and max(there[2], self.numbers[2]) > WIDEST:
                    continue
                if what == 0:
                    there[1] += np.logaddexp(0.0, -there[0]) - np.logaddexp(0.0, -self.numbers[0])
                elif what == 2:
                    there[1] -= 0.5 * (np.exp(2.0 * there[2]) - np.exp(2.0 * self.numbers[2]))
                gain = self.prior(there, widths) - self.prior(self.numbers, self.width)
            to, moved = self.laid(there), np.empty(effect.size)
            self.carries += 1
            if carried(effect, *laid, *to, moved) and np.log(rng.random()) < (found := height(moved)) - here + gain:
                self.numbers, self.width, effect, here, laid, self.carried = there, widths, moved, found, to, self.carried + 1
        return effect


def chain(products: Products, columns: np.ndarray, base: np.ndarray, name: str, rounds: int, seed: int, one: np.ndarray | None = None, before: Prior | None = None) -> dict:
    """The effects' means per code over the last two thirds of the rounds, ``STATES`` of their draws, and the laws there: ``draws`` [rounds, numbers] and ``matters`` [columns]. With the numbers of ``one``
    law that one is held. ``before``: in place of the learner's prior."""
    count = len(products.gram)
    update = Update(name, products.level(), columns.shape[1], len(products.stretches), 1, seed)
    varies = np.flatnonzero(np.diag(products.gram) > 0.0)
    law = LawChain(update.numbers if one is None else one, Prior(update.centre) if before is None else before, np.ascontiguousarray(columns[varies]), np.ascontiguousarray(base[varies]), np.random.default_rng(seed))
    (effect, explained), unit, burn = products.start(), np.exp(0.5 * products.per_deviation()), rounds // 3
    total, draws, matters, states = np.zeros(count), [], np.zeros(columns.shape[1]), []
    chosen = set(np.linspace(rounds - 1, burn, STATES).astype(int).tolist())
    for turn in range(rounds):
        try:
            _slopes, means = products.swept(products.priors(each(law.numbers, columns, base)), effect, explained, 0, SWEEPS, seed + 1000 * turn, Alone())
        except ValueError as error:
            raise ValueError(f"round {turn} from {name}, under the law {np.round(law.numbers, 2).tolist()}, the largest effect {np.abs(effect).max():.3g}: {error}") from error
        if one is None:
            effect, explained = law.turned(products, effect, explained, varies, unit, turn < burn)
        if turn in chosen:
            states.append(effect.astype(np.float32))
        if turn >= burn:
            total += means
            draws.append(law.numbers.copy())
            matters += law.width > 0
    kept = rounds - burn
    return {"mean": total / kept, "states": np.array(states), "draws": np.array(draws), "matters": matters / kept, "taken": law.taken / max(law.tried, 1), "carried": law.carried / max(law.carries, 1), "noise": products.noise(explained),
            "state": (effect, explained)}


def apart(draws: np.ndarray) -> np.ndarray:
    """Of each number [chains, rounds, numbers]: how much wider all chains together are than each of them alone. 1 where they have been everywhere."""
    within = draws.var(axis=1).mean(axis=0)
    return np.sqrt(1.0 + draws.mean(axis=1).var(axis=0, ddof=1) / np.maximum(within, 1e-300))


def inside(scores: np.ndarray, truth: np.ndarray) -> float:
    """The share of the people whose ``truth`` lies in the 95 % interval of their score, from draws of it [draws, people]: Student's, for the scatter comes from as many draws."""
    count = len(scores)
    reach = student.ppf(0.975, count - 1) * np.sqrt(1.0 + 1.0 / count) * scores.std(axis=0, ddof=1)
    return float((np.abs(truth - scores.mean(axis=0)) <= reach).mean())


def log_prior(numbers: np.ndarray, before: Prior) -> float:
    """Of a law's numbers, with the columns' widths and the share of them that matter averaged out."""
    logs = -0.5 * np.square(numbers[4:].reshape(2, -1)).sum(axis=0)[:, None] / np.square(WIDTHS) - 2.0 * np.log(WIDTHS)
    places, weights = np.polynomial.legendre.leggauss(32)
    share = 0.5 * (1.0 + places[:, None])
    each_column = np.logaddexp(np.log1p(-share) + logs[:, 0], np.log(share) + logsumexp(logs[:, 1:] + np.log(MATTERS), axis=1))
    return before.of(numbers) + float(logsumexp(each_column.sum(axis=1) + np.log(0.5 * weights)))


def walked(products: Products, columns: np.ndarray, base: np.ndarray, state: tuple[np.ndarray, np.ndarray], here: np.ndarray, there: np.ndarray, rounds: int, seed: int) -> float:
    """The log evidence of the law ``there`` less that of the one ``here``, whose effects ``state`` holds: the law goes over in ``rounds`` small steps, and the effects follow it and give the slope. They
    follow late, so this comes out too small, and as much too small on the way back."""
    whole = 0.0
    for turn in range(rounds):
        law = here + (turn + 0.5) / rounds * (there - here)
        parts, _means = products.swept(products.priors(each(law, columns, base)), *state, 0, SWEEPS, seed + 1000 * turn, Alone())
        whole += sum(float(slopes_of(part, columns[rows], 1).sum(axis=1).mean(axis=0) @ (there - here)) for part, rows in zip(parts, products.stretches)) / rounds
    return whole


def by_weight(chains: int, first: float) -> list[int]:
    """Which chain counts at each place, so that those of the first start (the even ones) have the share ``first``. The even places and the odd ones never hold the same chain."""
    pairs, own = chains // 2, chains // 4
    return [2 * (place % 2 * own + place // 2 % own) + int((place // 2 + 0.5) / pairs >= first) for place in range(chains)]


def joint(products: Products, columns: np.ndarray | OwnColumns, base: np.ndarray, rounds: int, chains: int, pool: ThreadPoolExecutor, seed: int = 11, one: np.ndarray | None = None, before: Prior | None = None) -> dict:
    """All ``chains``, four or a multiple. Where the two starts end in different places, chains rarely cross between them, so each start counts by the weight of its place: the evidence between their mean
    laws, for which every chain walks from its own place to the other, and the prior there. How wide the two places are is left out: with many columns the draws don't tell it well enough (in three traits
    with eight numbers it was 3 to 5 log units for ``wide``, which was 36 to 47 behind). Where both are in the same place any weight is right."""
    if chains % 4:
        raise ValueError(f"{chains} chains can't be shared between two starts and two halves")
    whole, before = np.ascontiguousarray(columns[:]), learners(products, columns) if before is None else before
    found = list(pool.map(lambda at: chain(products, whole, base, ("few", "wide")[at % 2], rounds, seed + 1_000_000 * (at + 1), one, before), range(chains)))
    draws, few, ways = np.stack([own["draws"] for own in found]), 0.5, [0.0, 0.0]
    if one is None:
        ends = [draws[start::2].mean(axis=(0, 1)) for start in range(2)]
        gone = list(pool.map(lambda at: walked(products, whole, base, found[at]["state"], ends[at % 2], ends[1 - at % 2], max(rounds // 3, 1), seed + 1_000_000 * (at + 1) + 500_000), range(chains)))
        ways = [float(np.mean(gone[0::2])), -float(np.mean(gone[1::2]))]
        few = float(expit(log_prior(ends[0], before) - log_prior(ends[1], before) - np.mean(ways)))
    chosen = [found[at] for at in by_weight(chains, few)]
    return {
        "means": np.stack([own["mean"] for own in chosen]), "states": np.concatenate([own["states"] for own in chosen]), "draws": np.concatenate([own["draws"] for own in chosen]), "matters": np.mean([own["matters"] for own in chosen], axis=0),
        "noise": float(np.mean([own["noise"] for own in chosen])), "apart": apart(draws), "by_start": np.stack([np.mean([own["mean"] for own in found[start::2]], axis=0) for start in range(2)]), "few": few, "ways": ways,
        "taken": float(np.mean([own["taken"] for own in found])), "carried": float(np.mean([own["carried"] for own in found])),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cohort", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("traits", nargs="+")
    parser.add_argument("--rounds", type=int, default=300)
    parser.add_argument("--chains", type=int, default=16)
    parser.add_argument("--limit", action="store_true", help="no law expects more variance than a trait can have")
    parser.add_argument("--one", type=Path, help="a folder of learned laws, TRAIT.few.npz, each held")
    given = parser.parse_args()
    given.out.mkdir(parents=True, exist_ok=True)
    records, scores, training = dict(np.load(given.cohort / "records.npz")), np.load(given.cohort / "scores.npz"), np.load(given.cohort / "people.npz")["training"]
    gram = np.load(given.cohort / "gram.npy")
    design, columns, base = columns_of(records, spread_of(gram, int(training.sum())), int(training.sum()))
    held = np.take(np.load(given.cohort / "codes.npy", mmap_mode="r"), np.flatnonzero(~training), axis=1).astype(np.float32)
    with ThreadPoolExecutor(len(os.sched_getaffinity(0))) as pool:
        for name in given.traits:
            began, trait = time.perf_counter(), Trait(given.cohort, name)
            people = int(trait.training.sum())
            products = Products.of(gram, scores[name], trait.variance * people, people, 1) if trait.cases is None else YesNo.read(given.cohort, trait, gram, chains=1)
            before = limited(products, columns, base) if given.limit else None
            found = joint(products, columns, base, given.rounds, given.chains, pool, before=before, one=np.load(given.one / f"{name}.few.npz")["numbers"] if given.one else None)
            each_one = np.stack([score_beyond(trait.covariates, one) for one in found["means"].astype(np.float32) @ held])
            drawn = np.stack([score_beyond(trait.covariates, one) for one in found["states"] @ held])
            shares = np.exp(-np.logaddexp(0.0, -found["draws"][:, 0]))
            numbers = {word: [round(float(value), 2) for value in (own.mean(), *np.quantile(own, [0.025, 0.975]))] for word, own in zip(TRAIT, found["draws"].T)}
            of_columns = {word: {"factor": np.round(interval + FREQUENCY_SLOPE[0], 3).tolist() if word == "frequency" else [float(f"{value:.3g}") for value in np.exp(interval)], "matters": round(float(chance), 2)}
                          for word, interval, chance in zip(design.names, factors(found).T, found["matters"])}
            np.savez(given.out / f"{name}.npz", mean=found["means"].mean(axis=0), means=found["means"].astype(np.float32), draws=found["draws"], matters=found["matters"], names=np.array(design.names), commit=commit())
            print("ONE" if given.one else "JOINT", name, json.dumps({
                "commit": commit(), "rounds": given.rounds, "chains": given.chains, "r2": round(trait.judged(found["means"].mean(axis=0).astype(np.float32) @ held)[0], 5),
                "from few, from wide": [round(trait.judged(own.astype(np.float32) @ held)[0], 5) for own in found["by_start"]], "weight of few": round(found["few"], 4), "evidence of wide less few, there, back": np.round(found["ways"], 1).tolist(),
                "endless": round(noiseless(each_one, trait.truth), 5) if trait.truth.any() else None, "inside": round(inside(drawn, trait.truth), 4), "varies": round(float(each_one.mean(axis=0).var()) / trait.variance, 6),
                "acting": [float(f"{value * len(gram):.3g}") for value in (shares.mean(), *np.quantile(shares, [0.025, 0.975]))], **numbers, **of_columns,
                "apart": np.round(found["apart"], 2).tolist(), "taken": round(found["taken"], 2), "carried": round(found["carried"], 2), "noise": round(found["noise"], 5), "seconds": round(time.perf_counter() - began, 1),
            }), flush=True)


if __name__ == "__main__":
    main()
