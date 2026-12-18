"""Whether a trait's learned law of effects and its score have settled, told by the chains of starts that begin far from each other.

After each read a chain holds what its effects explain of every person, so no other read is needed. Four things keep a trait from being settled:
two starts whose scores differ by more than chance though the trait tells their laws apart, a law whose numbers still move, a law that none of its rounds has seen, and anything that isn't a finite
number.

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

**What moves** is judged by the numbers that all traits have (``effect_law.TRAIT``), not by those of the columns. A round goes one step at most, so after few rounds a weak trait's numbers can be on their
way at full pace and yet have moved by less than their standard errors. Such a law, though, lies more than one step beyond its last round (``away``, over all numbers), where no slope was ever taken.

Two starts that are stuck in the same wrong place agree, and nothing here sees that."""
from __future__ import annotations

from collections.abc import Sequence
from itertools import combinations
from typing import NamedTuple

import numpy as np
from scipy.special import expit

from sv_pgs._typing import BoolArray, F64Array
from sv_pgs.dual_solve import covariate_whitener
from sv_pgs.effect_law import TRAIT

LOSS, DRIFT = 0.002, 1.0
"""The r2 that may be lost between two starts, and how many of its standard errors a number of the law may still move from one quarter of the rounds to the next."""

ERRORS = 3.0
"""Two starts are apart where they are so by more than ``LOSS`` and this many standard errors."""

NATS = 3.0
"""The log evidence from which on a trait tells two laws apart: odds of twenty to one."""

CHAINS = 4
"""The fewest chains of a start that say how far chance takes it."""


class Verdict(NamedTuple):
    """``reasons`` are sentences, none where the trait ``settled``; ``remark`` is one where it did though its score depends on which of the laws it allows is taken, else empty. ``apart``: the r2 lost
    between the two starts that are furthest from each other, with its standard ``error``, and ``evidence`` the nats by which the trait tells their laws apart; ``chance``: the r2 that the average over
    all chains loses to their own error; ``drift``: how far the law's numbers still moved, the furthest of them, in standard errors."""

    settled: bool
    reasons: tuple[str, ...]
    remark: str
    apart: float
    error: float
    evidence: float
    chance: float
    drift: float


class Explained:
    """What every chain explains of each person's value, summed over the reads that ``add`` is told of. ``target`` [people]: what a measured trait's residuals are without any effect."""

    def __init__(self, target: np.ndarray, starts: int, chains: int) -> None:
        if starts < 2 or chains < CHAINS:
            raise ValueError(f"{starts} starts of {chains} chains can't say whether they agree: that needs 2 of {CHAINS}")
        self._target = np.asarray(target, dtype=np.float64)
        self._sum, self._square, self.reads = np.zeros((starts, chains, self._target.size)), np.zeros((starts, chains)), 0

    def add(self, residuals: np.ndarray) -> None:
        """A read's ``residuals`` [chains of all starts, people], one start's after the other's."""
        self._count(self._target - np.asarray(residuals, dtype=np.float64).reshape(self._sum.shape))

    def restart(self) -> None:
        """The reads so far no longer count."""
        self._sum[:], self._square[:], self.reads = 0.0, 0.0, 0

    def _count(self, explained: F64Array) -> None:
        self._sum += explained
        self._square += np.einsum("scp,scp->sc", explained, explained)
        self.reads += 1

    def _slopes(self, fitted: F64Array, unknown: F64Array) -> tuple[F64Array, F64Array]:
        """The mean slope of each person's own log likelihood [starts, chains, people], and its covariance with the score [starts], the mean over people. ``fitted``: the chains' mean scores, and
        ``unknown``: the scores' variance."""
        noise = np.mean(np.square(self._target - fitted), axis=(1, 2)) + np.mean(self._square / self.reads - np.sum(np.square(fitted), axis=2), axis=1) / self._target.size
        return (self._target - fitted) / noise[:, None, None], -unknown / noise

    def unseen(self) -> tuple[F64Array, F64Array]:
        """The people's scores as if the fit hadn't seen them [starts, chains, people], and the genetic variance that each start expects of such people, summed over them."""
        fitted, people = self._sum / self.reads, self._target.size
        unknown = np.maximum(self._square.mean(axis=1) / self.reads - np.array([_between(own @ own.T) for own in fitted]), 0.0) / people
        slopes, along = self._slopes(fitted, unknown)
        spread = unknown / (1.0 + along)
        scores = fitted - spread[:, None, None] * slopes
        return scores, np.array([_between(own @ own.T) for own in scores]) + people * spread


class OnLogOdds(Explained):
    """A yes/no trait's. ``labels``, its zeros and ones, ``covariates``, the intercept among them, and ``counted``, who counts for it, are by person of the fit. What the covariates explain of the log odds
    is no part of a score, neither by the odds themselves nor by the slope that takes a person's own label out of them."""

    def __init__(self, labels: np.ndarray, covariates: np.ndarray, counted: BoolArray, starts: int, chains: int) -> None:
        super().__init__(labels[counted], starts, chains)
        self._counted, own = counted, np.asarray(covariates[counted], dtype=np.float64)
        self._whole = own @ np.asarray(covariate_whitener(np, own), dtype=np.float64)
        self._slope, self._along = np.zeros_like(self._sum), np.zeros_like(self._square)

    def add(self, predictors: np.ndarray) -> None:
        """Everybody's log odds after a read, ``predictors`` [chains of all starts, people of the fit], one start's after the other's."""
        odds = np.asarray(predictors, dtype=np.float64)[:, self._counted]
        explained, slope = (odds - odds @ self._whole @ self._whole.T).reshape(self._sum.shape), self._target - expit(odds).reshape(self._sum.shape)
        self._count(explained)
        self._slope += slope
        self._along += np.einsum("scp,scp->sc", explained, slope)

    def restart(self) -> None:
        super().restart()
        self._slope[:], self._along[:] = 0.0, 0.0

    def _slopes(self, fitted: F64Array, unknown: F64Array) -> tuple[F64Array, F64Array]:
        slopes = self._slope / self.reads
        slopes -= slopes @ self._whole @ self._whole.T
        apart = np.array([_between(own @ slope.T) for own, slope in zip(fitted, slopes, strict=True)])
        return slopes, (self._along.mean(axis=1) / self.reads - apart) / self._target.size


def _between(products: F64Array) -> float:
    """The mean product of two different chains."""
    count = len(products)
    return float((products.sum() - np.trace(products)) / (count * (count - 1)))


def _apart(first: F64Array, second: F64Array) -> tuple[float, float]:
    """|the difference of two starts' scores|^2 without the chains' error, and its standard error. ``first``, ``second``: [chains, people]."""
    count = len(first)
    apart = _between(first @ first.T) + _between(second @ second.T) - 2.0 * float(first.mean(axis=0) @ second.mean(axis=0))
    ways = [own - own.mean(axis=0) for own in (first, second)]
    chance = [float(np.sum(np.square(own))) / (count - 1) for own in ways]
    # 1 / the number of directions that the chains' error has: the mean square of two errors' product over that of their sizes.
    alike = float(np.sum(np.square(ways[0] @ ways[1].T))) / (count - 1) ** 2 / (chance[0] * chance[1]) if min(chance) > 0.0 else 1.0
    whole = sum(chance) / count
    return apart, float(np.sqrt(alike * (2.0 * count / (count - 1) * whole**2 + 4.0 * max(apart, 0.0) * whole)))


def _told(first: dict, second: dict) -> float:
    """The log evidence between two laws' numbers, by the quadratic of the one that tells them further apart."""
    went, middle = first["numbers"] - second["numbers"], 0.5 * (first["numbers"] + second["numbers"])
    return float(np.max([abs((law["linear"] - law["matrix"] @ middle) @ went) for law in (first, second)]))


def verdict(starts: Sequence[str], explained: Explained, laws: Sequence[dict]) -> Verdict:
    """Whether the trait has settled. ``starts``: their names. ``laws``: what ``effect_law.Update.found`` gives for each."""
    with np.errstate(all="ignore"):
        scores, genetic = explained.unseen()
        pairs = [(one, other, _told(laws[one], laws[other])) for one, other in combinations(range(len(starts)), 2)]
    moved, away = np.abs(np.array([law["moved"] for law in laws], dtype=np.float64)), [float(law["away"]) for law in laws]
    reasons = [f"the start {name} has scores that are no finite numbers" for name, own, size in zip(starts, scores, genetic, strict=True) if not (np.isfinite(own).all() and np.isfinite(size))]
    reasons += [f"the start {name} has a law whose {TRAIT[int(np.argmin(np.isfinite(own)))]} is no finite number" for name, own in zip(starts, moved, strict=True) if not np.isfinite(own).all()]
    reasons += [f"the start {name} hands out a law whose distance from its last round is no finite number" for name, far in zip(starts, away, strict=True) if not np.isfinite(far)]
    reasons += [f"the evidence between the laws of {starts[one]} and {starts[other]} is no finite number" for one, other, told in pairs if not np.isfinite(told)]
    if reasons:
        return Verdict(False, tuple(reasons), "", np.nan, np.nan, np.nan, np.nan, np.nan)
    size, remark = float(genetic.mean()), ""
    found = [(*(value / size if size > 0.0 else 0.0 for value in _apart(scores[one], scores[other])), told, f"{starts[one]} and {starts[other]}") for one, other, told in pairs]
    # The pair that is furthest apart, and first among those that the trait tells apart.
    apart, error, told, names = max(found, key=lambda pair: (pair[0] - ERRORS * pair[1] > LOSS and pair[2] >= NATS, pair[0] - ERRORS * pair[1]))
    if apart - ERRORS * error > LOSS:
        differ = f"where one is right the other loses {apart:.2g} of r2, {error:.1g} either way"
        if told >= NATS:
            reasons.append(f"the starts {names} give different scores: {differ}, and the trait tells their laws apart, by {told:.2g} nats")
        else:
            remark = f"the trait allows the laws of {names} alike, {told:.2g} nats apart, and its score depends on which is taken: {differ}"
    for name, own, far in zip(starts, moved, away):
        if (most := float(own.max())) > DRIFT:
            reasons.append(f"the law of the start {name} was still moving: its {TRAIT[int(np.argmax(own))]} went {most:.2g} standard errors in the last quarter of the rounds, and {DRIFT:g} is little enough")
        if far > 1.0:
            reasons.append(f"no round has seen the law that the start {name} hands out: it lies {far:.3g} steps from the last round, and slopes hold for one")
    chance = float(np.sum(np.square(scores - scores.mean(axis=1, keepdims=True)))) / (scores.shape[1] - 1) / (scores.shape[1] * len(starts) ** 2)
    return Verdict(not reasons, tuple(reasons), remark, apart, error, told, chance / size if size > 0.0 else 0.0, float(moved.max()))
