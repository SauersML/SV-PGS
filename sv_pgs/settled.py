"""Whether a trait's learned law of effects and its score have settled, told by the chains of starts that begin far from each other.

After each read a chain holds what its effects explain of every person, so no other read is needed. What is handed out is the average over all chains of all starts. A measured trait has settled where
that average no longer changes by more than ``CHANGE`` from the first half of the counted reads to the second, and doesn't lose more than that by a start that is stuck: the halves of such a start agree,
and only another start shows it. Where the trait tells two laws apart and one start is right, the average over two loses a quarter of what lies between them. Of 30 fits of measured traits whose true law is known, 23 had a start that still moved, two
starts that differed or a law that no round had seen. They lost .0039 of r2 to the true law and the other seven .0018, which chance alone can do: none of the three says that a score is bad.

A yes/no trait is asked about each start, as nobody has made that comparison for one. Three things keep it from being settled: two starts whose scores differ by more than chance though the trait tells
their laws apart, a start whose scores still move, and a law that none of its rounds has seen. Anything that isn't a finite number keeps every trait from it.

**The score of someone the fit hasn't seen.** A person of the fit has their own value in their score f. Two laws that a weak trait can't tell apart differ in how much of it, and so in these scores,
though they would give new people the same. Without that value the score would be c, known up to a variance G. Where this is a normal law, Stein's identity says what the value does to it, whatever its
likelihood is: with s the slope of the person's own log likelihood along the score, and all means over the posterior,

    c = f - G mean(s),        and the variance of f is V = G (1 + cov(f, s)).

G is taken to be the same for everybody, so it is the ratio of the two means over people. A measured trait has s = (y - f) / noise, so 1 + cov(f, s) = 1 - V / noise; a yes/no trait has s = y - p on the
log odds.

**How far two starts are apart** is |c_A - c_B|^2, from products of different chains alone, whose errors are free of each other: so the chains' error isn't in it, and it can be below zero. Over the
genetic variance that the starts expect in new people, |c|^2 + G for each, it is the r2 with the genetic value that is lost where one start is right and the other is used. Its standard error comes from
how far the chains of a start are from each other (Chen and Qin 2010, Annals of Statistics 38:808). A weak trait has small scores and much chance in them: that makes the error large and the
difference small, and neither is a reason against it.

**Whether the trait tells the two laws apart** is asked of its log evidence without any prior, as each start has it around its own end: -1/2 x'Mx + b'x at the law's numbers x. Where that hardly changes
from one end to the other, both laws are answers that the trait allows, neither start is stuck, and the average over them is the remedy: the trait has settled, with a remark on how much its score
depends on the law. A quadratic holds only near its place, so for ends that are far apart it can be wrong either way.

**Whether a start still moves** is asked of its scores too: how far they went from the first half of the counted reads to the second, |c_2 - c_1|^2 of each chain, again from products of different chains
alone and as r2. So two starts that move the same way are seen, though they agree. The average over the starts is asked in the same way, with the mean of one chain from each start in a chain's place;
where two starts go towards each other, it stays. The numbers of the law are no measure of it: the more people, the smaller their standard errors, and the less a move of
one of them is worth in the score. ``drift`` says how many of them they went.

A round goes one step at most, so after few rounds a weak trait's law can be on its way at full pace while its scores hardly change. Then the slopes of its rounds lead more than one step beyond the last of
them (``away``, over all numbers), and the mean of the rounds, which is handed out, is a law from the middle of the way.

Two starts that are stuck in the same wrong place agree, and nothing here sees that. Nor is it seen where a trait allows several laws and both starts came to the same one: the trait has settled without a
remark, and the same fit with other random numbers can come to another of them and give another score."""
from __future__ import annotations

from collections.abc import Sequence
from itertools import combinations
from typing import NamedTuple

import numpy as np
from scipy.special import expit

from sv_pgs._typing import BoolArray, F64Array
from sv_pgs.covariates import covariate_whitener
from sv_pgs.effect_law import TRAIT

LOSS = 0.002
"""The r2 that may be lost between two starts, and between the two halves of a start's counted reads."""

# How much the score of a measured trait may still change, chosen by hand: less than another seed changes it, measured at the size of the fit.
CHANGE = 0.01
"""The r2 that a measured trait's score may lose from one half of the counted reads to the other, or by a start that is stuck. Two fits of the same data with other random numbers had r2 that differed by .013 (root mean square, 15
measured traits of 10,000 people and 10,000 records)."""

ERRORS = 3.0
"""Scores differ where they do so by more than ``LOSS`` and this many standard errors. A standard error from two times four chains has nine degrees of freedom, so by Student's law chance alone takes one
comparison in 130 that far. For two starts that makes at most one verdict in 45, which costs the trait a warning and nothing of its accuracy."""

NATS = 3.0
"""The log evidence from which on a trait tells two laws apart: odds of twenty to one."""

# Products between the errors of two starts with C chains have (C - 1)^2 degrees of freedom: nine tell their mean square within half of itself, four or one do
# not.
CHAINS = 4
"""The fewest chains of a start that say how far chance takes it."""


class Verdict(NamedTuple):
    """``reasons`` are sentences, none where the trait ``settled``; ``remark`` is one where its score depends on which of the laws that it allows is taken, else empty. ``apart``: the r2 lost between the
    two starts that are furthest from each other, with its standard ``error``, and ``evidence`` the nats by which the trait tells their laws apart; ``chance``: the r2 that the average over all chains
    loses to their own error; ``change``: the r2 that this average loses between the halves of the counted reads, with its standard error ``change_error``, and ``alike`` the correlation of the scores from
    the two halves, no number where one of them is no more than chance; ``moved``: the r2 lost between these halves by the start whose scores moved most, with its standard error ``moved_error``;
    ``drift``: how far the law's numbers still moved, the furthest of them, in standard errors; ``away``: how many steps beyond its last round a start's slopes lead, the furthest of them."""

    settled: bool
    reasons: tuple[str, ...]
    remark: str
    apart: float = np.nan
    error: float = np.nan
    evidence: float = np.nan
    chance: float = np.nan
    change: float = np.nan
    change_error: float = np.nan
    alike: float = np.nan
    moved: float = np.nan
    moved_error: float = np.nan
    drift: float = np.nan
    away: float = np.nan


class Explained:
    """What every chain explains of each person's value, summed over the reads that ``add`` is told of, those of the first half and those of the second. ``target`` [people]: what a measured trait's
    residuals are without any effect."""

    by_start = False
    """Whether each start has to settle, or only the average over all of them."""

    def __init__(self, target: np.ndarray, starts: int, chains: int) -> None:
        if starts < 2 or chains < CHAINS:
            raise ValueError(f"{starts} starts of {chains} chains can't say whether they agree: that needs 2 of {CHAINS}")
        self._target = np.asarray(target, dtype=np.float64)
        self._sum, self._square, self.reads = np.zeros((2, starts, chains, self._target.size)), np.zeros((2, starts, chains)), np.zeros(2, dtype=np.int64)

    def add(self, residuals: np.ndarray, half: int) -> None:
        """The ``residuals`` [chains of all starts, people] of a read in this ``half``, 0 or 1, one start's after the other's."""
        self._count(self._target - np.asarray(residuals, dtype=np.float64).reshape(self._sum.shape[1:]), half)

    def restart(self) -> None:
        """The reads so far no longer count."""
        self._sum[:], self._square[:], self.reads[:] = 0.0, 0.0, 0

    def _count(self, explained: F64Array, half: int) -> None:
        self._sum[half] += explained
        self._square[half] += np.einsum("scp,scp->sc", explained, explained)
        self.reads[half] += 1

    def _mean(self, summed: F64Array, halves: slice) -> F64Array:
        return summed[halves].sum(axis=0) / self.reads[halves].sum()

    def _slopes(self, halves: slice, fitted: F64Array, square: F64Array, unknown: F64Array) -> tuple[F64Array, F64Array]:
        """The mean slope of each person's own log likelihood [starts, chains, people], and its covariance with the score [starts], the mean over people. ``fitted``: the chains' mean scores, ``square``:
        their mean squares, summed over people, and ``unknown``: the scores' variance."""
        noise = np.mean(np.square(self._target - fitted), axis=(1, 2)) + np.mean(square - np.sum(np.square(fitted), axis=2), axis=1) / self._target.size
        return (self._target - fitted) / noise[:, None, None], -unknown / noise

    def unseen(self, halves: slice = slice(None)) -> tuple[F64Array, F64Array]:
        """The people's scores by the reads of these ``halves`` as if the fit hadn't seen them [starts, chains, people], and the genetic variance that each start expects of such people, summed over them.
        No numbers where there was no read."""
        fitted, square, people = self._mean(self._sum, halves), self._mean(self._square, halves), self._target.size
        unknown = np.maximum(square.mean(axis=1) - np.array([_between(own @ own.T) for own in fitted]), 0.0) / people
        slopes, along = self._slopes(halves, fitted, square, unknown)
        spread = unknown / (1.0 + along)
        scores = fitted - spread[:, None, None] * slopes
        return scores, np.array([_between(own @ own.T) for own in scores]) + people * spread


class OnLogOdds(Explained):
    """A yes/no trait's. ``labels``, its zeros and ones, ``covariates``, the intercept among them, and ``counted``, who counts for it, are by person of the fit. What the covariates explain of the log odds
    is no part of a score, neither by the odds themselves nor by the slope that takes a person's own label out of them."""

    by_start = True

    def __init__(self, labels: np.ndarray, covariates: np.ndarray, counted: BoolArray, starts: int, chains: int) -> None:
        super().__init__(labels[counted], starts, chains)
        self._counted, own = counted, np.asarray(covariates[counted], dtype=np.float64)
        self._whole = own @ np.asarray(covariate_whitener(np, own), dtype=np.float64)
        self._slope, self._along = np.zeros_like(self._sum), np.zeros_like(self._square)

    def add(self, predictors: np.ndarray, half: int) -> None:
        """Everybody's log odds after a read in this ``half``, ``predictors`` [chains of all starts, people of the fit], one start's after the other's."""
        odds = np.asarray(predictors, dtype=np.float64)[:, self._counted]
        explained, slope = (odds - odds @ self._whole @ self._whole.T).reshape(self._sum.shape[1:]), self._target - expit(odds).reshape(self._sum.shape[1:])
        self._count(explained, half)
        self._slope[half] += slope
        self._along[half] += np.einsum("scp,scp->sc", explained, slope)

    def restart(self) -> None:
        super().restart()
        self._slope[:], self._along[:] = 0.0, 0.0

    def _slopes(self, halves: slice, fitted: F64Array, square: F64Array, unknown: F64Array) -> tuple[F64Array, F64Array]:
        slopes = self._mean(self._slope, halves)
        slopes -= slopes @ self._whole @ self._whole.T
        apart = np.array([_between(own @ slope.T) for own, slope in zip(fitted, slopes, strict=True)])
        return slopes, (self._mean(self._along, halves).mean(axis=1) - apart) / self._target.size


def _between(products: F64Array) -> float:
    """The mean product of two different chains."""
    count = len(products)
    return float((products.sum() - np.trace(products)) / (count * (count - 1)))


def _apart(first: F64Array, second: F64Array) -> tuple[float, float]:
    """|the difference of two starts' scores|^2 without the chains' error, and its standard error. ``first``, ``second``: [chains, people]."""
    apart = _between(first @ first.T) + _between(second @ second.T) - 2.0 * float(first.mean(axis=0) @ second.mean(axis=0))
    return apart, _error(apart, first, second)


def _went(own: F64Array, other: F64Array) -> tuple[float, float]:
    """|how far the scores of a start went|^2 without the chains' error, and its standard error. ``own``: the way of each of its chains [chains, people], ``other``: those of another start's."""
    went = _between(own @ own.T)
    return went, _error(went, own, other, alone=True)


def _alike(first: F64Array, second: F64Array) -> float:
    """The correlation of two sets of scores [chains, people] without the chains' error. The same row of both is the same chain. No number where one of them is no more than that error."""
    first, second = (own - own.mean(axis=1, keepdims=True) for own in (first, second))
    sizes = _between(first @ first.T), _between(second @ second.T)
    return min(_between(first @ second.T) / float(np.sqrt(sizes[0] * sizes[1])), 1.0) if min(sizes) > 0.0 else np.nan


def _error(apart: float, first: F64Array, second: F64Array, alone: bool = False) -> float:
    """The standard error of the squared length ``apart`` of a difference between two sets of chains, or of the mean of the ``first`` ``alone``."""
    count, ways = len(first), [own - own.mean(axis=0) for own in (first, second)]
    chance = [float(np.sum(np.square(own))) / (count - 1) for own in ways]
    # 1 / the number of directions that the chains' error has: the mean square of two errors' product over that of their sizes.
    alike = float(np.sum(np.square(ways[0] @ ways[1].T))) / (count - 1) ** 2 / (chance[0] * chance[1]) if min(chance) > 0.0 else 1.0
    whole = (chance[0] if alone else sum(chance)) / count
    # The variance of |d + e|^2 for a normal e of covariance S is 2 tr S^2 + 4 d'Sd.
    return float(np.sqrt(alike * (2.0 * count / (count - 1) * whole**2 + 4.0 * max(apart, 0.0) * whole)))


def _told(first: dict, second: dict) -> float:
    """The log evidence between two laws' numbers, by the quadratic of the one that tells them further apart."""
    went, middle = first["numbers"] - second["numbers"], 0.5 * (first["numbers"] + second["numbers"])
    return float(np.max([abs((law["linear"] - law["matrix"] @ middle) @ went) for law in (first, second)]))


def verdict(starts: Sequence[str], explained: Explained, laws: Sequence[dict]) -> Verdict:
    """Whether the trait has settled. ``starts``: their names. ``laws``: what ``effect_law.Update.found`` gives for each."""
    with np.errstate(all="ignore"):
        scores, genetic = explained.unseen()
        sooner, later = (explained.unseen(slice(half, half + 1))[0] for half in range(2))
        ways = later - sooner
        pairs = [(one, other, _told(laws[one], laws[other])) for one, other in combinations(range(len(starts)), 2)]
    moved, away = np.abs(np.array([law["moved"] for law in laws], dtype=np.float64)), [float(law["away"]) for law in laws]
    reasons = [f"the start {name} has scores that are no finite numbers" for name, own, way, size in zip(starts, scores, ways, genetic, strict=True)
               if not (np.isfinite(own).all() and np.isfinite(way).all() and np.isfinite(size))]
    reasons += [f"the start {name} has a law whose {TRAIT[int(np.argmin(np.isfinite(own)))]} is no finite number" for name, own in zip(starts, moved, strict=True) if not np.isfinite(own).all()]
    reasons += [f"the start {name} has rounds that lead to a law which is no finite number" for name, far in zip(starts, away, strict=True) if not np.isfinite(far)]
    reasons += [f"the evidence between the laws of {starts[one]} and {starts[other]} is no finite number" for one, other, told in pairs if not np.isfinite(told)]
    if reasons:
        return Verdict(False, tuple(reasons), "")
    size, remark = float(genetic.mean()), ""
    found = [(*(value / size if size > 0.0 else 0.0 for value in _apart(scores[one], scores[other])), told, f"{starts[one]} and {starts[other]}") for one, other, told in pairs]
    # The pair that is furthest apart, and first among those that the trait tells apart.
    apart, error, told, names = max(found, key=lambda pair: (pair[0] - ERRORS * pair[1] > LOSS and pair[2] >= NATS, pair[0] - ERRORS * pair[1]))
    if apart - ERRORS * error > LOSS:
        differ = f"where one is right the other loses {apart:.2g} of r2, {error:.1g} either way"
        if told < NATS:
            remark = f"the trait allows the laws of {names} alike, {told:.2g} nats apart, and its score depends on which is taken: {differ}"
        elif explained.by_start:
            reasons.append(f"the starts {names} give different scores: {differ}, and the trait tells their laws apart, by {told:.2g} nats")
        elif (loses := (1.0 - 1.0 / len(starts)) ** 2) * (apart - ERRORS * error) > CHANGE:
            reasons.append(f"one of the starts {names} is stuck, as the trait tells their laws apart, by {told:.2g} nats: where the other is right, the score loses {loses * apart:.2g} of r2, "
                           f"{loses * error:.1g} either way")
    went = [tuple(value / size if size > 0.0 else 0.0 for value in _went(way, ways[at - 1])) for at, way in enumerate(ways)]
    # One chain of each start together: such means share no chain, so they are as free of each other's error as chains are.
    change, change_error = (value / size if size > 0.0 else 0.0 for value in _went(ways.mean(axis=0), ways[0] - ways[1]))
    alike = _alike(sooner.mean(axis=0), later.mean(axis=0))
    if not explained.by_start and change - ERRORS * change_error > CHANGE:
        reasons.append(f"the score was still changing: where the second half of the reads is right, the first loses {change:.2g} of r2, {change_error:.1g} either way, and their correlation is {alike:.3f}")
    if explained.by_start:
        for name, (lost, chance), far in zip(starts, went, away):
            if lost - ERRORS * chance > LOSS:
                reasons.append(f"the start {name} was still moving: where its scores from the second half of its reads are right, those from the first lose {lost:.2g} of r2, {chance:.1g} either way")
            if far > 1.0:
                reasons.append(f"the law of the start {name} was still on its way: its rounds lead {far:.3g} steps beyond the last one, and slopes hold for one")
    chance = float(np.sum(np.square(scores - scores.mean(axis=1, keepdims=True)))) / (scores.shape[1] - 1) / (scores.shape[1] * len(starts) ** 2)
    return Verdict(
        not reasons, tuple(reasons), remark, apart, error, told, chance / size if size > 0.0 else 0.0, change, change_error, alike, *max(went, key=lambda own: own[0] - ERRORS * own[1]), float(moved.max()),
        max(away),
    )
