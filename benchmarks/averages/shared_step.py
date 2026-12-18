"""One step of the laws of a crowd of traits: what a column does in a trait is what it does in all of them, plus the trait's own distance from that.

A trait's numbers are centre + u + d. u is common to the crowd and has the prior that a column has in one trait, its width learned (``effect_law.posterior``). d is each trait's own, normal around 0
with a ``spread`` that is told. The numbers of ``TRAIT`` are each trait's own. In goes what every trait's log evidence does around the law that it runs with; how its effects were sampled doesn't
matter. As d is normal, every trait's own numbers are integrated out exactly, and what is left is one quadratic of u, which ``posterior`` takes as it takes that of one trait.

The slopes and the information have to be new in every round. Joined once, at the end, they mislead: where a trait's information comes out large by chance so does its slope, and the crowd believes it."""
from __future__ import annotations

from typing import NamedTuple

import numpy as np

from sv_pgs.effect_law import PRIOR_SPREAD, TRAIT, posterior

SPREAD = (0.4, 0.3)
"""How far a column's two numbers lie apart between traits: that for the chance to act, and that for the variance. Chosen by hand: learn them from the traits."""


class Shared(NamedTuple):
    mean: np.ndarray
    """[traits, numbers]: where each trait's law should go; ``moved`` goes there."""
    common: np.ndarray
    """[2 columns]: u, the chances' numbers and then the variances'."""
    matters: np.ndarray
    """[columns]: u's chance to matter."""
    held: np.ndarray
    """[traits, 2 columns]: d / spread^2. Where the rounds rest, this is each trait's slope in its columns, and its sum over the traits is what u's prior holds against them."""


def gathered(matrix: np.ndarray, pull: np.ndarray, own: np.ndarray, tied: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Every trait's covariance given u [traits, numbers, numbers], and the matrix and the pull of the crowd's quadratic of u. ``own``, ``tied`` [numbers]: the precision of a trait's prior, and how much of it
    holds the trait to u."""
    covariance = np.linalg.inv(matrix + np.diag(own))
    covariance = 0.5 * (covariance + covariance.transpose(0, 2, 1))
    return covariance, len(matrix) * np.diag(tied) - tied[:, None] * covariance.sum(axis=0) * tied, tied * np.einsum("tij,tj->i", covariance, pull)


def shared(matrix: np.ndarray, slope: np.ndarray, numbers: np.ndarray, centre: np.ndarray, count: int, seed: int, spread: tuple[float, float] = SPREAD) -> Shared:
    """``matrix`` [traits, numbers, numbers] and ``slope`` [traits, numbers]: the information and the slope of each trait's log evidence at its ``numbers``. ``centre`` [traits, numbers]: the middle of its
    prior. ``count``, ``seed``: ``posterior``'s."""
    size, first = slope.shape[1], len(TRAIT)
    tied = np.concatenate([np.zeros(first), np.repeat(spread, (size - first) // 2) ** -2.0])
    own = np.concatenate([PRIOR_SPREAD**-2.0, tied[first:]])
    pull = slope + np.einsum("tij,tj->ti", matrix, numbers - centre)
    covariance, whole, linear = gathered(matrix, pull, own, tied)
    found = posterior(whole, linear, np.zeros(size), count, seed)
    common = np.concatenate([np.zeros(first), found.mean[first:]])
    mean = np.einsum("tij,tj->ti", covariance, pull + tied * common)
    return Shared(centre + mean, common[first:], found.matters, (tied * (mean - common))[:, first:])


def moved(numbers: np.ndarray, mean: np.ndarray, late: bool) -> np.ndarray:
    """The laws of the next round, as ``effect_law.Update`` goes: towards the mean, half of the way in the ``late`` half of the rounds, and in no number of a trait by more than 1."""
    step = (mean - numbers) * (0.5 if late else 1.0)
    return numbers + step / np.maximum(np.abs(step).max(axis=1, keepdims=True), 1.0)
