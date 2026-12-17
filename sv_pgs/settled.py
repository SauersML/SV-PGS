"""Whether a trait's learned law of effects and its score have settled, told by the chains of starts that begin far from each other.

A chain's residuals are the trait less what its effects explain, so each read tells every person's score as well, and no other read is needed. Three things keep a trait from being settled:
two starts whose scores differ by more than chance, a law whose numbers still move, and anything that isn't a finite number.

**The score of someone the fit hasn't seen.** A person of the fit has their own value in their score, by the share h that the fitted values' posterior variance is of what the residuals hold. Two laws
that a weak trait can't tell apart differ in h, and so in these scores, though they would give new people the same. With the person left out the score is, as for a normal law with every h the mean one,

    c = (f - h y) / (1 - h),        and what isn't known of it has the variance V / (1 - h), V that of the fitted value f.

**How far two starts are apart** is |c_A - c_B|^2, from products of different chains alone, whose errors are free of each other: so the chains' error isn't in it, and it can be below zero. Over the
genetic variance that the starts expect in new people, |c|^2 + V / (1 - h), it is the r2 with the genetic value that is lost where one start is right and the other is used. Its standard error comes from
how far the chains of a start are from each other (Chen and Qin 2010, Annals of Statistics 38:808). A weak trait has small scores and much chance in them: that makes the error large and the
difference small, and neither is a reason against it.

Two starts that are stuck in the same wrong place agree, and nothing here sees that."""
from __future__ import annotations

from collections.abc import Sequence
from itertools import combinations
from typing import NamedTuple

import numpy as np

from sv_pgs._typing import F64Array

LOSS, DRIFT = 0.002, 1.0
"""The r2 that may be lost between two starts, and how many of its standard errors a number of the law may still move from one quarter of the rounds to the next."""

ERRORS = 3.0
"""Two starts are apart where they are so by more than ``LOSS`` and this many standard errors."""

CHAINS = 4
"""The fewest chains of a start that say how far chance takes it."""


class Verdict(NamedTuple):
    """``reasons`` are sentences, none where the trait ``settled``. ``apart``: the r2 lost between the two starts that are furthest from each other, with its standard ``error``; ``chance``: the r2 that
    the average over all chains loses to their own error; ``drift``: how far the law's numbers still moved, the furthest of them, in standard errors."""

    settled: bool
    reasons: tuple[str, ...]
    apart: float
    error: float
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


def verdict(starts: Sequence[str], explained: Explained, numbers: Sequence[str], moved: np.ndarray) -> Verdict:
    """Whether the trait has settled. ``starts``: their names. ``moved`` [starts, numbers]: how far each of the law's ``numbers``, by name, went from the last quarter but one of the rounds to the last, in
    its standard errors."""
    with np.errstate(all="ignore"):
        scores, genetic = explained.unseen()
    moved = np.abs(np.asarray(moved, dtype=np.float64))
    reasons = [f"the start {name} has scores that are no finite numbers" for name, own, size in zip(starts, scores, genetic, strict=True) if not (np.isfinite(own).all() and np.isfinite(size))]
    reasons += [f"the start {name} has a law whose {numbers[int(np.argmin(np.isfinite(own)))]} is no finite number" for name, own in zip(starts, moved, strict=True) if not np.isfinite(own).all()]
    if reasons:
        return Verdict(False, tuple(reasons), np.nan, np.nan, np.nan, np.nan)
    size, pairs = float(genetic.mean()), list(combinations(range(len(starts)), 2))
    lost = [tuple(value / size if size > 0.0 else 0.0 for value in _apart(scores[one], scores[other])) for one, other in pairs]
    beyond = [apart - ERRORS * error for apart, error in lost]
    furthest = int(np.argmax(beyond))
    apart, error = lost[furthest]
    if beyond[furthest] > LOSS:
        one, other = (starts[start] for start in pairs[furthest])
        reasons.append(f"the starts {one} and {other} give different scores: where one is right the other loses {apart:.2g} of r2, {error:.1g} either way, and {LOSS:g} is close enough")
    for name, own in zip(starts, moved):
        if (most := float(own.max())) > DRIFT:
            reasons.append(f"the law of the start {name} was still moving: its {numbers[int(np.argmax(own))]} went {most:.2g} standard errors in the last quarter of the rounds, and {DRIFT:g} is little enough")
    chance = float(np.sum(np.square(scores - scores.mean(axis=1, keepdims=True)))) / (scores.shape[1] - 1) / (scores.shape[1] * len(starts) ** 2)
    return Verdict(not reasons, tuple(reasons), apart, error, chance / size if size > 0.0 else 0.0, float(moved.max()))
