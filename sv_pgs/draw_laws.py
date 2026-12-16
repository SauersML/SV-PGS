"""A scoring model's K posterior draws (``SweepDraws``) and the numbers they are drawn with.

A fitted model carries K draws beta^(k) of its effects (``fast_scoring``: each is one more weight column of the score):
its effects after evenly spaced Gibbs sweeps (``full_data_fit._FullDataMeanField.gibbs``), with the learned prior.

Reproducibility. The sweeps' uniforms come from Philox4x32-10 (Salmon, Moraes, Dror and Shaw 2011, "Parallel random
numbers: as easy as 1, 2, 3"), a counter-based generator: the 128-bit output is a fixed function of the key (the model's
seed) and the counter (member mod 2^32, member div 2^32, sweep, 0), so a member's numbers in a sweep are the same
whatever tile, block order or device asked for them. The first two output words give the node's uniform and the last two
the normal's (by the inverse normal CDF).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace

import numpy as np
import numba

from sv_pgs._typing import F64Array, I64Array

_FLOAT64_BYTES = np.dtype(np.float64).itemsize

# Philox4x32-10 (Salmon et al. 2011, Random123's philox.h): the round multipliers, the Weyl key increments and the
# round count; outputs are 32-bit words.
_PHILOX_MULTIPLIERS = (0xD2511F53, 0xCD9E8D57)
_PHILOX_WEYL = (0x9E3779B9, 0xBB67AE85)
_PHILOX_ROUNDS = 10
_WORD_BITS = 32
_WORD_MASK = np.uint64(0xFFFFFFFF)
# A 53-bit uniform from two 32-bit words (genrand_res53, Matsumoto and Nishimura's MT19937 reference): the top 27 bits
# of the first word and the top 26 of the second, (a 2^26 + b) / 2^53, the full float64 mantissa.
_HIGH_SHIFT = 5
_LOW_SHIFT = 6
_LOW_BITS = 26
_MANTISSA_BITS = 53
_OPEN_UNIFORM_UPPER = float(np.nextafter(1.0, 0.0))

@numba.njit(cache=True, nogil=True)
def sweep_uniforms(ids: np.ndarray, sweep: int, key: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Two uniforms per id in a sweep, from Philox4x32-10's output words 0 and 1, on [0, 1), and 2 and 3, on
    (0, 1): shifted by half their spacing, and below 1 where the largest midpoint rounds up to it (ndtri(1) is infinite)."""
    node, normal = np.empty(ids.size), np.empty(ids.size)
    first, second = np.uint64(_PHILOX_MULTIPLIERS[0]), np.uint64(_PHILOX_MULTIPLIERS[1])
    for row in range(ids.size):
        c0, c1 = ids[row] & _WORD_MASK, ids[row] >> np.uint64(_WORD_BITS)
        c2, c3 = np.uint64(sweep) & _WORD_MASK, np.uint64(0)
        k0, k1 = np.uint64(key[0]) & _WORD_MASK, np.uint64(key[1]) & _WORD_MASK
        for round_index in range(_PHILOX_ROUNDS):
            if round_index:
                k0 = (k0 + np.uint64(_PHILOX_WEYL[0])) & _WORD_MASK
                k1 = (k1 + np.uint64(_PHILOX_WEYL[1])) & _WORD_MASK
            product0, product1 = first * c0, second * c2
            c0, c1, c2, c3 = (
                (product1 >> np.uint64(_WORD_BITS)) ^ c1 ^ k0,
                product1 & _WORD_MASK,
                (product0 >> np.uint64(_WORD_BITS)) ^ c3 ^ k1,
                product0 & _WORD_MASK,
            )
        node_mantissa = (c0 >> np.uint64(_HIGH_SHIFT)) * np.uint64(1 << _LOW_BITS) + (c1 >> np.uint64(_LOW_SHIFT))
        normal_mantissa = (c2 >> np.uint64(_HIGH_SHIFT)) * np.uint64(1 << _LOW_BITS) + (c3 >> np.uint64(_LOW_SHIFT))
        node[row] = np.float64(node_mantissa) / float(1 << _MANTISSA_BITS)
        normal[row] = min((np.float64(normal_mantissa) + 0.5) / float(1 << _MANTISSA_BITS), _OPEN_UNIFORM_UPPER)
    return node, normal


def seed_key(*keys: int) -> tuple[int, int]:
    """A Philox key (two 32-bit words) from integers, by ``SeedSequence``."""
    words = np.random.SeedSequence([int(key) for key in keys]).generate_state(2, dtype=np.uint32)
    return int(words[0]), int(words[1])


@dataclass(frozen=True)
class SweepDraws:
    """A model's draws: its effects after evenly spaced Gibbs sweeps (``values``, members x K, float32: its
    rounding is far below the draws' own scatter), with the learned prior: per member ``class_index`` and ``log_scale``
    log u_j, and per class the lattice's ``log_density`` (classes x nodes) on ``log_variance_grid``."""

    class_index: I64Array
    log_scale: F64Array
    log_density: F64Array
    log_variance_grid: F64Array
    values: np.ndarray

    def __post_init__(self) -> None:
        values, density = np.asarray(self.values), np.asarray(self.log_density)
        members = np.shape(self.class_index)
        if values.ndim != 2 or values.dtype != np.float32 or values.shape[:1] != members or not np.all(np.isfinite(values)):
            raise ValueError("the sweeps' draws must be a finite float32 [members, draws] matrix.")
        if np.shape(self.log_scale) != members:
            raise ValueError("log_scale needs one entry per member.")
        if density.ndim != 2 or density.shape[1] != np.shape(self.log_variance_grid)[0] or int(np.max(self.class_index, initial=-1)) >= density.shape[0]:
            raise ValueError("log_density must be classes x nodes on log_variance_grid, with a row for every member's class.")

    @property
    def shape(self) -> tuple[int, int]:
        return (int(self.values.shape[0]), int(self.values.shape[1]))

    def tile(self, start: int, stop: int) -> F64Array:
        return np.asarray(self.values[start:stop], dtype=np.float64)

    def subset(self, rows: np.ndarray) -> "SweepDraws":
        """The draws of ``rows`` (indices or a mask)."""
        members = {name: np.asarray(getattr(self, name))[rows] for name in ("class_index", "log_scale", "values")}
        return replace(self, **members)

    def arrays(self) -> dict[str, np.ndarray]:
        """The draws and their prior, by name (``artifact``)."""
        return {name: np.asarray(getattr(self, name)) for name in ("class_index", "log_scale", "log_density", "log_variance_grid", "values")}

    @classmethod
    def from_arrays(cls, arrays: Mapping[str, np.ndarray]) -> "SweepDraws":
        """The draws whose ``arrays`` these are."""
        return cls(**arrays)


def tile_rows(law: SweepDraws, working_bytes: int) -> int:
    """Rows per tile whose draws fit ``working_bytes`` (at least one)."""
    return max(1, int(working_bytes) // max(_FLOAT64_BYTES * law.shape[1], 1))
