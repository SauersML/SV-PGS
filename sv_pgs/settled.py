"""Whether a trait's learned law of effects and its score have settled, told by the chains of starts that begin far from each other.

A chain's residuals are the trait less what its effects explain, so each read tells every person's score as well, and no other read is needed. Three things keep a trait from being settled:
two starts whose scores differ by more than chance though the trait tells their laws apart, a law whose numbers still move, and anything that isn't a finite number.

**The score of someone the fit hasn't seen.** A person of the fit has their own value in their score, by the share h that the fitted values' posterior variance is of what the residuals hold. Two laws
that a weak trait can't tell apart differ in h, and so in these scores, though they would give new people the same. With the person left out the score is, as for a normal law with every h the mean one,

    c = (f - h y) / (1 - h),        and what isn't known of it has the variance V / (1 - h), V that of the fitted value f.

**How far two starts are apart** is |c_A - c_B|^2, from products of different chains alone, whose errors are free of each other: so the chains' error isn't in it, and it can be below zero. Over the
genetic variance that the starts expect in new people, |c|^2 + V / (1 - h), it is the r2 with the genetic value that is lost where one start is right and the other is used. Its standard error comes from
how far the chains of a start are from each other (Chen and Qin 2010, Annals of Statistics 38:808). A weak trait has small scores and much chance in them: that makes the error large and the
difference small, and neither is a reason against it.

**Whether the trait tells the two laws apart** is asked of its log evidence without any prior, as each start has it around its own end: -1/2 x'Mx + b'x at the law's numbers x. Where that hardly changes
from one end to the other, both laws are answers that the trait allows, neither start is stuck, and the average over them is the remedy: the trait has settled, with a remark on how much its score
depends on the law. A quadratic holds only near its place, so for ends that are far apart it can be wrong either way.

**What moves** is judged by the numbers that all traits have (``effect_law.TRAIT``), not by those of the columns.

Two starts that are stuck in the same wrong place agree, and nothing here sees that."""
from __future__ import annotations

from collections.abc import Sequence
from itertools import combinations
from typing import NamedTuple

import numpy as np

from sv_pgs._typing import F64Array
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
    """What every chain explains of each person's value, summed over the reads that ``add`` is told of. ``target`` [people]: what the residuals are without any effect."""

    def __init__(self, target: np.ndarray, starts: int, chains: int) -> None:
        if starts < 2 or chains < CHAINS:
            raise ValueError(f"{starts} starts of {chains} chains can't say whether they agree: that needs 2 of {CHAINS}")
        self._target = np.asarray(target, dtype=np.float64)
        self._sum, self._square, self._left, self.reads = np.zeros((starts, chains, self._target.size)), np.zeros((starts, chains)), np.zeros((starts, chains)), 0

    def add(self, residuals: np.ndarray) -> None:
        """A read's ``residuals`` [chains of all starts, people], one start's after the other's."""
        left = np.asarray(residuals, dtype=np.float64).reshape(self._sum.shape)
        explained = self._target - left
        self._sum += explained
        self._square += np.einsum("scp,scp->sc", explained, explained)
        self._left += np.einsum("scp,scp->sc", left, left)
        self.reads += 1

    def unseen(self) -> tuple[F64Array, F64Array]:
        """The people's scores as if the fit hadn't seen them [starts, chains, people], and the genetic variance that each start expects of such people, summed over them."""
        fitted = self._sum / self.reads
        shared = np.array([_between(own @ own.T) for own in fitted])
        unknown = np.maximum(self._square.mean(axis=1) / self.reads - shared, 0.0)
        share = unknown / (self._left.mean(axis=1) / self.reads)
        scores = (fitted - share[:, None, None] * self._target) / (1.0 - share)[:, None, None]
        return scores, np.array([_between(own @ own.T) for own in scores]) + unknown / (1.0 - share)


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
    moved = np.abs(np.array([law["moved"] for law in laws], dtype=np.float64))
    reasons = [f"the start {name} has scores that are no finite numbers" for name, own, size in zip(starts, scores, genetic, strict=True) if not (np.isfinite(own).all() and np.isfinite(size))]
    reasons += [f"the start {name} has a law whose {TRAIT[int(np.argmin(np.isfinite(own)))]} is no finite number" for name, own in zip(starts, moved, strict=True) if not np.isfinite(own).all()]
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
    for name, own in zip(starts, moved):
        if (most := float(own.max())) > DRIFT:
            reasons.append(f"the law of the start {name} was still moving: its {TRAIT[int(np.argmax(own))]} went {most:.2g} standard errors in the last quarter of the rounds, and {DRIFT:g} is little enough")
    chance = float(np.sum(np.square(scores - scores.mean(axis=1, keepdims=True)))) / (scores.shape[1] - 1) / (scores.shape[1] * len(starts) ** 2)
    return Verdict(not reasons, tuple(reasons), remark, apart, error, told, chance / size if size > 0.0 else 0.0, float(moved.max()))
