"""A block's genotype codes as a card keeps them between two reads (``cuda/codes.cu``): 2 bits a person, and a byte more for each code
that is no whole genotype. A million records of 100,000 people, one person in 200 with such a code, take 26.4 GB instead of 100 GB."""
from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from sv_pgs.cuda import kernel

_WARP = 32
_PEOPLE_A_WORD = 16
_THREADS = 256


def _groups(people: int) -> int:
    return -(-people // (_WARP * _PEOPLE_A_WORD))


def resident_bytes(people: int, others: NDArray[np.int64]) -> int:
    """What ``ResidentCodes`` holds of a block, whose record j has ``others[j]`` codes that are no whole genotype."""
    row = _groups(people) * (_WARP + 1) * np.dtype(np.uint32).itemsize + np.dtype(np.int64).itemsize
    return others.shape[0] * row + int(others.sum())


class ResidentCodes:
    """The signed codes [record][person] of a block on the current card, in rows of whole 32-bit words, packed."""

    def __init__(self, cupy: Any, codes: Any) -> None:
        records, groups = codes.shape[0], _groups(codes.shape[1])
        self._words = cupy.empty((records, groups, _WARP), dtype=cupy.uint32)
        counts = cupy.empty((records, groups), dtype=cupy.uint32)
        self._start("pack", codes.view(cupy.uint32), self._words, counts, people=codes.shape[1])
        self._ahead = cupy.cumsum(counts, axis=1, dtype=cupy.uint32) - counts
        totals = counts.sum(axis=1, dtype=cupy.int64)
        self._first = cupy.cumsum(totals) - totals
        self._others = cupy.empty(int(totals.sum()), dtype=cupy.int8)
        self._start("pack_others", codes, self._words, self._ahead, self._first, self._others, people=codes.shape[1])

    def _start(self, name: str, *arrays: Any, people: int) -> None:
        words = self._words
        kernel("codes", name)((-(-words.size // _THREADS),), (_THREADS,), (
            *arrays, np.int64(words.size), np.int32(words.shape[1] * _WARP), np.int32(people // np.dtype(np.uint32).itemsize),
        ))

    @property
    def nbytes(self) -> int:
        return sum(int(values.nbytes) for values in (self._words, self._ahead, self._first, self._others))

    def unpack(self, codes: Any) -> None:
        """The codes, into an array of the shape they came in."""
        self._start("unpack", self._words, self._ahead, self._first, self._others, codes.view(self._words.dtype), people=codes.shape[1])
