"""A trait's effects and the numbers of their law drawn in turn in one chain, so that the effects' means are over all laws that the data allow, each as often as they allow it.

    python -m benchmarks.averages.joint_law COHORT OUT TRAIT... [--rounds 300] [--chains 16] [--acting 0.0013] [--share [MIDDLE WIDTH]] [--one LAWS]

``learn_law`` finds one law, and takes how far others are allowed from a quadratic of the log evidence. In a small study that is no quadratic: more variance than the data have is soon ruled out, and less
of it hardly ever. Here nothing is taken from it. The law and its prior are ``sv_pgs.effect_law``'s, the draws of the effects ``learn_law.sampled``'s, and the target is the exact posterior of both
together but for the noise, which is what the effects leave of the trait.

A round draws all effects a few times with the law held, and then the law with the effects held:

- all numbers at once, along their slope and scattered as the effects and the columns' prior widths let them (what the effects say is measured on the way and fixed before anything is kept),
- each column's prior width given its two numbers, and one column's together with them, which takes it in one step to where it doesn't matter,
- the share of the columns that matter,
- in a measured trait the overall size of all effects together with both of the law's variances,
- and a few changes of the law that take every effect along at its own rank (``LawChain.carry``). With the effects held a law moves by no more than its own error given all of them,
  which with little signal is far less than what the data allow: chains then stay near their starts.

A yes/no trait's likelihood is written about given effects (``yes_no``), the means so far of the chains from ``few``, renewed ``RENEWED`` times before anything counts. It is right to a nat or two near these
effects, but where many effects together give people log odds of 5 and more it is wrong by thousands of nats, and no prior holds a chain back from a place that promises so much. So there it only proposes:
after every sweep, and after every step of the law that takes the effects along, the people's own likelihood decides whether the chain goes there (``yes_no.Judge``). What is drawn from is then the exact
posterior, however far from the given effects, and the price is one pass over the genotypes for each question.

The first third of the rounds counts for nothing. Every second chain starts from ``many``, the others from ``few``, and the r2 of each half stands beside that of both.

What is known of the law before the data is a ``Prior``: a normal density for each number, and any further log densities of all of them. ``--share`` has the package's prior of the share of the variance that
the law expects its effects to make (``of_share``) in place of one for the size of the acting effects: with as few people as records the data hardly tell a wide law from a much wider one.

``inside``: the share of the people outside the fit whose genetic value lies in the 95 % interval of their score, from whole states of the chains. ``--one`` holds each trait's law at the one that
``learn_law`` left in the folder LAWS from ``few``: what one law gives with the same draws of the effects."""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from collections.abc import Callable, Generator, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path

import numpy as np
from scipy.special import expit, log_ndtr, ndtri_exp
from scipy.stats import t as student

from benchmarks.averages.learn_law import Products, columns_of, cut, each, spread_of, swept
from benchmarks.averages.same_people import noiseless
from benchmarks.averages.yes_no import Judge, YesNo
from benchmarks.judge import score_beyond
from benchmarks.law_test import Trait, commit
from sv_pgs.binary_likelihood import LOGISTIC_VARIANCE
from sv_pgs.compiled import compiled
from sv_pgs.effect_law import ACTING, FREQUENCY_SLOPE, MATTERS, PRIOR_SPREAD, SHARES, SPREAD, TRAIT, WIDTHS, OwnColumns, Update, factors, nodes_of
from sv_pgs.prior_average import HERITABILITY_MEDIAN_ODDS, law_heritability

SWEEPS = 5
STEPS = (1.2, 0.4)
"""The scatter of a step of all numbers, over what the effects and the prior leave them: about the best where that is all there is to know, and a small one for where it isn't."""
RENEWED = (0.1, 0.2, 0.4, 0.7, 1.0)
"""When a yes/no trait's likelihood is written about new effects, as parts of the rounds that don't count: often at first, while the chains are on their way."""
STATES = 8
QUESTION = 256
"""How many neighbouring records a yes/no trait's people are asked about at once, chosen by hand: the more, the further their likelihood and the chain's own are apart, and a chain that they never allow
to move stands still."""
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


def of_share(products: Products, columns: np.ndarray | OwnColumns, base: np.ndarray, acting: float = ACTING, middle: float = float(np.log(HERITABILITY_MEDIAN_ODDS)), width: float = 2.0) -> Prior:
    """The prior of the share h of the variance that a law expects its effects to make, beyond the covariates: log h / (1 - h) is normal, by default as ``prior_average.heritability_prior`` has it. It is the
    density of the size that all effects have in common, whatever the law's other numbers are, and stands in place of the one for the acting records' variance. The other records' variance has its middle at a
    twentieth of what the acting ones add to a record. So nothing here is taken from the trait."""
    there, whole = np.diag(products.gram) > 0.0, products.noise(np.zeros(1))
    # A yes/no trait's effects are counted on 0 and 1: those on the log odds times the mean weight, which is its noise.
    unexplained = whole if type(products) is Products else LOGISTIC_VARIANCE * whole**2
    centre = Update("few", products.level(), columns.shape[1], len(products.stretches), 1, 11, acting).centre
    own, mine, its_base = np.ones(int(there.sum()), dtype=bool), columns[there], base[there]

    def log_density(numbers: np.ndarray) -> float:
        with np.errstate(all="ignore"):  # a law whose variances are too large to be numbers has no chance
            try:
                odds, slope = law_heritability(nodes_of(numbers, mine, its_base), own).with_slope(-float(np.log(unexplained)))
            except (FloatingPointError, ValueError, OverflowError, MemoryError):
                return -np.inf
            small = numbers[3] - (numbers[1] + 0.5 * np.exp(2.0 * numbers[2]) - np.logaddexp(0.0, -numbers[0]))
            found = slope - 0.5 * ((odds - middle) / width) ** 2 - 0.5 * ((small - np.log(0.05)) / PRIOR_SPREAD[3]) ** 2
            # The steps go by a normal density for every number, so those of these two are taken back here.
            found += 0.5 * np.square((numbers[[1, 3]] - centre[[1, 3]]) / PRIOR_SPREAD[[1, 3]]).sum()
        return float(found) if np.isfinite(found) else -np.inf

    return Prior(centre, others=(log_density,))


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

    def size(self, product: float, square: float) -> float:
        """The factor of all effects, for the log likelihood ``product`` c - 1/2 ``square`` c^2. With both variances times c^2 the effects' own density stays, and only the numbers' prior changes."""
        whole = 1.0
        for scatter in SIZES:
            step = scatter * self.rng.standard_normal()
            factor, there = np.exp(step), self.numbers.copy()
            there[[1, 3]] += 2.0 * step
            gain = product * (factor - 1.0) - 0.5 * square * (factor**2 - 1.0) + self.prior(there, self.width) - self.prior(self.numbers, self.width)
            if np.log(self.rng.random()) < gain:
                self.numbers, product, square, whole = there, product * factor, square * factor**2, whole * factor
        return float(whole)

    def laid(self, numbers: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """Each record's log odds of acting and its factor on the standard deviations, and these at the nodes."""
        return (numbers[0] + self.columns @ numbers[4 : 4 + self.count], np.exp(0.5 * (self.base + self.columns @ numbers[4 + self.count :])), np.exp(0.5 * (numbers[1] + np.exp(numbers[2]) * SPREAD)),
                float(np.exp(0.5 * numbers[3])))

    def outward(self, effect: np.ndarray, least: np.ndarray) -> np.ndarray:
        """The ``effect`` per standard deviation of every record, those that stand at ``least`` or beyond at a new place from there on. The likelihood is the same all the way, so the law alone says where."""
        found, at = effect.copy(), np.flatnonzero(np.abs(effect) >= (1.0 - 1e-9) * least)
        if at.size:
            odds, scale, sds, small = self.laid(self.numbers)
            every, act, records = np.append(small, sds) * scale[at, None], expit(odds[at])[:, None], np.arange(at.size)
            with np.errstate(divide="ignore"):
                log = np.log(np.concatenate([1.0 - act, act * SHARES], axis=1)) + log_ndtr(-least[at, None] / every)
            own = every[records, (log + self.rng.gumbel(size=log.shape)).argmax(axis=1)]
            place = -own * ndtri_exp(log_ndtr(-least[at] / own) + np.log1p(-self.rng.random(at.size)))
            found[at] = np.copysign(np.maximum(place, least[at]), effect[at])
        return found

    def carry(self, effect: np.ndarray, rise: Callable[[np.ndarray, np.ndarray], float], allowed: Callable[[np.ndarray, np.ndarray, float], bool] | None = None) -> np.ndarray:
        """Changes the law and takes every effect, per standard deviation, along at its own rank. The ranks have the same distribution under every law, so what decides is the likelihood, whose log goes
        up by ``rise`` from some effects to others, and the prior of the numbers. The share that acts moves with what all acting records are expected to have, and so does the width; a column comes from its own prior,
        width and both numbers, where only the likelihood is left to decide. ``allowed``, of the effects before and after and that rise, has the last word where the rise is only nearly right."""
        rng, laid = self.rng, self.laid(self.numbers)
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
                if what == 2 and there[2] > WIDEST:
                    continue
                if what == 0:
                    there[1] += np.logaddexp(0.0, -there[0]) - np.logaddexp(0.0, -self.numbers[0])
                elif what == 2:
                    there[1] -= 0.5 * (np.exp(2.0 * there[2]) - np.exp(2.0 * self.numbers[2]))
                gain = self.prior(there, widths) - self.prior(self.numbers, self.width)
            to, moved = self.laid(there), np.empty(effect.size)
            self.carries += 1
            if not carried(effect, *laid, *to, moved):
                continue
            higher = rise(effect, moved)
            if np.log(rng.random()) < higher + gain and (allowed is None or allowed(effect, moved, higher)):
                self.numbers, self.width, effect, laid, self.carried = there, widths, moved, to, self.carried + 1
        return effect


class AllAtOnce:
    """What a trait's ``products`` say of other effects for all records at once, each at the cost of one product with all of them. ``varies``: the records that effects are given for, per standard deviation."""

    def __init__(self, products: Products, noise: float, varies: np.ndarray) -> None:
        self.products, self.noise, self.varies, self.unit = products, noise, varies, np.exp(0.5 * products.per_deviation()[varies])
        self.least = products.farthest()[varies] / self.unit
        """From where on an effect counts as being there."""
        self.kept: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []

    def of(self, own: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The effects as they were given, those of all records in the products' unit, and the products of all records with these."""
        for known in self.kept:
            if known[0] is own:
                return known
        whole = np.zeros(len(self.products.gram))
        whole[self.varies] = np.clip(own, -self.least, self.least) * self.unit
        return own, whole, self.products.gram @ whole.astype(np.float32)

    def step(self, before: np.ndarray, after: np.ndarray) -> np.ndarray:
        """From some effects to others, per code; a yes/no trait's on the log odds."""
        return self.products.per_code(self.of(after)[1] - self.of(before)[1]) / self.noise

    def rise(self, before: np.ndarray, after: np.ndarray) -> float:
        self.kept = [self.of(before), self.of(after)]
        (_before, here, image), (_after, there, its_image) = self.kept
        return self.products.rise(self.noise, here, there, image, its_image)


def judged(products: YesNo, priors: Callable[[int], tuple], effect: np.ndarray, judge: Judge, rng: np.random.Generator, seed: int) -> np.ndarray:
    """``SWEEPS`` sweeps of every stretch, forwards or backwards, each made only if the ``judge`` allows it: how many were, by stretch. Moves ``effect``."""
    noise, made = products.noise(np.zeros(1)), np.zeros(len(products.stretches))
    for at, rows in enumerate(products.stretches):
        here, prior = slice(rows[0], rows[-1] + 1), priors(at)
        gram = np.ascontiguousarray(products.gram[here, here])
        pull = (products.scores[here] - products.gram[here] @ effect.astype(np.float32) + gram @ effect[here].astype(np.float32)) / noise
        for turn in range(SWEEPS):
            moved = effect[here].copy()
            _slopes, _field, means, believed = products.proposed(at, gram, pull, noise, prior, moved, 1, 0, seed + SWEEPS * at + turn, 1 if rng.random() < 0.5 else -1)
            if not np.isfinite(moved + means).all():
                raise ValueError(f"the effects aren't numbers in {np.count_nonzero(~np.isfinite(moved + means))} records, the first of them {(rows[0] + np.flatnonzero(~np.isfinite(moved + means))[:10]).tolist()}")
            if judge.allows((moved - effect[here]) / (products.weight[here] * noise), int(rows[0]), believed, rng):
                effect[here] = moved
                made[at] += 1
    return made


def finer(products: Products, length: int) -> Products:
    """The same in stretches of so many records."""
    stretches, pairs = cut(products.gram, length)
    return replace(products, stretches=stretches, pairs=pairs)


def chain(products: Products, columns: np.ndarray, base: np.ndarray, name: str, rounds: int, seed: int, acting: float = ACTING, one: np.ndarray | None = None, before: Prior | None = None, judge: Judge | None = None, question: int = QUESTION) -> Generator[tuple[np.ndarray, float], Products, dict]:
    """The effects' means per code over the last two thirds of the rounds, ``STATES`` of their draws, and the laws there: ``draws`` [rounds, numbers] and ``matters`` [columns]. With the numbers of ``one``
    law that one is held. ``before``: in place of the learner's prior with its middle at the share ``acting``. For a yes/no trait, which has a ``judge``, it gives its means so far on the way (``RENEWED``), with the mean
    sum of squares of what its effects gave people, and wants the products about the effects that all chains go on with. ``heights``: the people's log likelihood at the end of each round.
    ``allowed`` [2, stretches]: the share of the sweeps that the people allowed, in the rounds before those that count and in these. ``missed``: the ends and the middle of nine tenths of what the judge missed in the latter."""
    count = len(products.gram)
    update = Update(name, products.level(), columns.shape[1], len(products.stretches), 1, seed, acting)
    varies = np.flatnonzero(np.diag(products.gram) > 0.0)
    law = LawChain(update.numbers if one is None else one, Prior(update.centre) if before is None else before, np.ascontiguousarray(columns[varies]), np.ascontiguousarray(base[varies]), np.random.default_rng(seed))
    if judge is not None:
        products = finer(products, question)
    effect, explained, borders, burn = np.zeros(count), np.zeros(len(products.stretches)), [rows[0] for rows in products.stretches], rounds // 3
    total, early, squares, draws, matters, states = np.zeros(count), np.zeros(count), [], [], np.zeros(columns.shape[1]), []
    chosen, renewed = set(np.linspace(rounds - 1, burn, STATES).astype(int).tolist()), set() if judge is None else {round(part * burn) for part in RENEWED}
    made, heights, missed = np.zeros((2, len(products.stretches))), [], list[float]()
    for turn in range(rounds):
        if turn in renewed:
            assert judge is not None
            effect = products.per_code(effect)
            products = finer((yield early / max(len(squares), 1), float(np.mean(squares or [0.0]))), question)
            effect, early, squares = np.clip(products.of_code(effect), -products.farthest(), products.farthest()), np.zeros(count), []
            judge.stand(products.per_code(effect) / products.noise(explained))
        try:
            if judge is None:
                _slopes, means = swept(products, products.priors(each(law.numbers, columns, base)), effect, explained, 0, SWEEPS, seed + 1000 * turn, Alone())
            else:
                judge.missed.clear()
                made[int(turn >= burn)] += judged(products, products.priors(each(law.numbers, columns, base)), effect, judge, law.rng, seed + 1000 * turn)
                if turn >= burn:
                    missed += judge.missed
        except ValueError as error:
            raise ValueError(f"round {turn} from {name}, under the law {np.round(law.numbers, 2).tolist()}, the largest effect {np.abs(effect).max():.3g}: {error}") from error
        noise = products.noise(explained)
        if judge is None:
            shared = products.gram @ effect.astype(np.float32)
            noise = products.noise(np.array([effect @ (2.0 * products.scores - shared)]))
            factor = law.size(float(effect @ products.scores) / noise, float(effect @ shared) / noise) if one is None else 1.0
            effect *= factor
            explained = np.add.reduceat(effect * (2.0 * products.scores - factor * shared), borders)
        if one is None:
            likelihood = AllAtOnce(products, noise, varies)
            own = law.outward(effect[varies] / likelihood.unit, likelihood.least)
            square = np.square(own)
            if turn < burn:
                law.look(square)
            law.move(square)
            allowed = None if judge is None else lambda before, after, higher: judge.allows(likelihood.step(before, after), 0, higher, law.rng)
            _own, effect, image = likelihood.of(law.carry(own, likelihood.rise, allowed))
            if judge is None:
                explained = np.add.reduceat(effect * (2.0 * products.scores - image), borders)
        if judge is not None:
            # The mean of an effect given all others is one under its own likelihood, which is only nearly the people's.
            means = effect
            heights.append(judge.height)
            if turn < burn:
                squares.append(float(products.apart(effect, explained).sum()))
        if turn in chosen:
            states.append(products.per_code(effect).astype(np.float32))
        if turn >= burn:
            total += products.per_code(means)
            draws.append(law.numbers.copy())
            matters += law.width > 0
        else:
            early += products.per_code(means)
    kept = rounds - burn
    return {"mean": total / kept, "states": np.array(states), "draws": np.array(draws), "matters": matters / kept, "taken": law.taken / max(law.tried, 1), "carried": law.carried / max(law.carries, 1), "noise": products.noise(explained),
            "allowed": made / (SWEEPS * np.array([[max(burn, 1)], [kept]])), "missed": np.quantile(missed or [0.0], [0.05, 0.5, 0.95]), "asking": 0.0 if judge is None else judge.seconds, "heights": np.array(heights)}


def onwards(own: Generator[tuple[np.ndarray, float], Products, dict], about: Products | None = None) -> tuple[np.ndarray, float] | dict:
    """What a chain asks with, or in the end gives."""
    try:
        return next(own) if about is None else own.send(about)
    except StopIteration as ended:
        return ended.value


def apart(draws: np.ndarray) -> np.ndarray:
    """Of each number [chains, rounds, numbers]: how much wider all chains together are than each of them alone. 1 where they have been everywhere."""
    within = draws.var(axis=1).mean(axis=0)
    return np.sqrt(1.0 + draws.mean(axis=1).var(axis=0, ddof=1) / np.maximum(within, 1e-300))


def inside(scores: np.ndarray, truth: np.ndarray) -> float:
    """The share of the people whose ``truth`` lies in the 95 % interval of their score, from draws of it [draws, people]: Student's, for the scatter comes from as many draws."""
    count = len(scores)
    reach = student.ppf(0.975, count - 1) * np.sqrt(1.0 + 1.0 / count) * scores.std(axis=0, ddof=1)
    return float((np.abs(truth - scores.mean(axis=0)) <= reach).mean())


def together(found: Iterable[dict]) -> dict:
    found = list(found)
    draws = np.stack([own["draws"] for own in found])
    return {"means": np.stack([own["mean"] for own in found]), "states": np.concatenate([own["states"] for own in found]), "apart": apart(draws), "draws": draws.reshape(-1, draws.shape[2]), "matters": np.mean([own["matters"] for own in found], axis=0),
            "taken": float(np.mean([own["taken"] for own in found])), "carried": float(np.mean([own["carried"] for own in found])), "noise": float(np.mean([own["noise"] for own in found])), "allowed": np.stack([own["allowed"] for own in found]), "missed": np.stack([own["missed"] for own in found]), "asking": float(np.mean([own["asking"] for own in found])), "heights": np.stack([own["heights"] for own in found])}


def joint(products: Products, columns: np.ndarray | OwnColumns, base: np.ndarray, rounds: int, chains: int, pool: ThreadPoolExecutor, acting: float = ACTING, seed: int = 11, one: np.ndarray | None = None, before: Prior | None = None, question: int = QUESTION) -> dict:
    """``odds``: the standard deviation of the log odds that each chain's means gave people beyond the covariates, each time a yes/no trait's likelihood was written anew [times, chains];
    ``scattered``: how far the draws of the chains it is written about lie from their mean, and the part between these chains [times, 2]. ``allowed`` [chains, 2, stretches]: the share of each chain's sweeps that the people
    allowed, before the counted rounds and in them; ``missed`` [chains, 3]: how far their likelihood rose beyond the chain's own by a sweep; ``heights`` [chains, rounds]: their log likelihood."""
    whole, odds, scattered = np.ascontiguousarray(columns[:]), [], []
    people = products.asked() if isinstance(products, YesNo) else None
    every = [chain(products, whole, base, ("few", "many")[at % 2], rounds, seed + 1_000_000 * (at + 1), acting, one, before, None if people is None else Judge(people), question) for at in range(chains)]
    found = list(pool.map(onwards, every))
    while not isinstance(found[0], dict):
        means, squares = (np.array(each_one) for each_one in zip(*found, strict=True))
        per_odd = (means / products.noise(np.zeros(1))).astype(np.float32)
        odds.append(np.sqrt(np.maximum((per_odd * (per_odd @ products.gram)).sum(axis=1) / products.people, 0.0)))
        scattered.append(products.scattered(means[::2], squares[::2]))
        # The next squares are in the unit of the products that the chains go on with.
        products = products.about(means[::2].mean(axis=0), np.zeros(len(products.gram)), float(squares[::2].mean()))[0]
        found = list(pool.map(partial(onwards, about=products), every))
    return {**together(found), "odds": np.array(odds), "scattered": np.array(scattered)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("cohort", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("traits", nargs="+")
    parser.add_argument("--rounds", type=int, default=300)
    parser.add_argument("--chains", type=int, default=16)
    parser.add_argument("--acting", type=float, default=ACTING, help="the prior's middle for the share of records that act")
    parser.add_argument("--share", type=float, nargs="*", help="a prior on the share h of the variance that a law expects: the middle and the width of log h / (1 - h), or nothing for the package's")
    parser.add_argument("--one", type=Path, help="a folder of learned laws, TRAIT.few.npz, each held")
    parser.add_argument("--question", type=int, default=QUESTION, help="how many neighbouring records a yes/no trait's people are asked about at once")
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
            products = Products.of(gram, scores[name], trait.variance * people, people, 1) if trait.cases is None else YesNo.read(given.cohort, trait, gram, 1, pool)
            before = None if given.share is None else of_share(products, columns, base, given.acting, *given.share)
            found = joint(products, columns, base, given.rounds, given.chains, pool, given.acting, before=before, one=np.load(given.one / f"{name}.few.npz")["numbers"] if given.one else None, question=given.question)
            each_one = np.stack([score_beyond(trait.covariates, one) for one in found["means"].astype(np.float32) @ held])
            drawn = np.stack([score_beyond(trait.covariates, one) for one in found["states"] @ held])
            shares = np.exp(-np.logaddexp(0.0, -found["draws"][:, 0]))
            numbers = {word: [round(float(value), 2) for value in (own.mean(), *np.quantile(own, [0.025, 0.975]))] for word, own in zip(TRAIT, found["draws"].T)}
            of_columns = {word: {"factor": np.round(interval + FREQUENCY_SLOPE[0], 3).tolist() if word == "frequency" else [float(f"{value:.3g}") for value in np.exp(interval)], "matters": round(float(chance), 2)}
                          for word, interval, chance in zip(design.names, factors(found).T, found["matters"])}
            np.savez(given.out / f"{name}.npz", mean=found["means"].mean(axis=0), means=found["means"].astype(np.float32), draws=found["draws"], matters=found["matters"], names=np.array(design.names), commit=commit())
            print("ONE" if given.one else "JOINT", name, json.dumps({
                "commit": commit(), "records a question": given.question, "seconds a chain asked": round(found["asking"], 1), "rounds": given.rounds, "chains": given.chains, "r2": round(trait.judged(found["means"].mean(axis=0).astype(np.float32) @ held)[0], 5),
                "from few, from many": [round(trait.judged(found["means"][first::2].mean(axis=0).astype(np.float32) @ held)[0], 5) for first in range(2)],
                "endless": round(noiseless(each_one, trait.truth), 5) if trait.truth.any() else None, "inside": round(inside(drawn, trait.truth), 4), "varies": round(float(each_one.mean(axis=0).var()) / trait.variance, 6),
                "acting": [float(f"{value * len(gram):.3g}") for value in (shares.mean(), *np.quantile(shares, [0.025, 0.975]))], **numbers, **of_columns,
                "apart": np.round(found["apart"], 2).tolist(), "taken": round(found["taken"], 2), "carried": round(found["carried"], 2), "noise": round(found["noise"], 5),
                "spread of the means' log odds, by chain": np.round(found["odds"], 2).tolist(),
                "variance of the log odds about the shared mean, and between its chains": np.round(found["scattered"], 4).tolist(), "sweeps that the people allowed, by chain": np.round(found["allowed"][:, 1].mean(axis=1), 2).tolist(),
                "the same in the stretch where they allowed fewest": np.round(found["allowed"][:, 1].min(axis=1), 2).tolist(), "and before the counted rounds": np.round(found["allowed"][:, 0].min(axis=1), 2).tolist(),
                "nats by which the chain misses the people's rise in a sweep, by chain": np.round(found["missed"], 1).tolist(),
                "the people's log likelihood, by chain": np.round(found["heights"][:, given.rounds // 3 :].mean(axis=1), 1).tolist(), "r2 by chain": [round(trait.judged(one @ held)[0], 4) for one in found["means"].astype(np.float32)], "seconds": round(time.perf_counter() - began, 1),
            }), flush=True)


if __name__ == "__main__":
    main()
