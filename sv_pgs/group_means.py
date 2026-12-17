"""What to expect of a person nobody measured, from the people measured in their ancestry group and in the others."""

from __future__ import annotations

import numpy as np

from sv_pgs._typing import F64Array, NDArray


def drawn_means(sums: NDArray, counts: NDArray, variance: F64Array) -> F64Array:
    """Each group's mean [records, groups] from its ``sums`` over ``counts`` people, drawn towards the groups' common mean.

    The mean of n people keeps the weight n r / (n r + 1). ``variance`` [records] is that of a person's value about the common mean,
    and r the groups' own beside it, such that the means depart from the common one as much as both say (Paule and Mandel 1982)."""
    counts = np.asarray(counts, dtype=np.float64)
    means = sums / np.maximum(counts, 1.0)
    due = (np.count_nonzero(counts, axis=1, keepdims=True) - 1) * variance[:, None]
    ratio, weight = np.zeros_like(due), np.zeros_like(means)
    while True:
        known = counts / (counts * ratio + 1.0)
        common = (known * means).sum(axis=1, keepdims=True) / known.sum(axis=1, keepdims=True)
        squares = known * (means - common) ** 2
        excess, slope = np.maximum(squares.sum(axis=1, keepdims=True) - due, 0.0), (known * squares).sum(axis=1, keepdims=True)
        # Newton's steps on a convex falling function come up to its root from below, and square the error once they are near.
        ratio += np.divide(excess, slope, out=np.zeros_like(slope), where=slope > 0.0)
        before, weight = weight, counts * ratio / (counts * ratio + 1.0)
        if np.all(weight - before <= np.sqrt(np.finfo(np.float64).eps)):
            return common + weight * (means - common)
