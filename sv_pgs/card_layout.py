"""What a fit keeps on a graphics card, and how many blocks of records are there at a time: decided once, from the free memory before
the work starts. It says how the work travels, never what is calculated."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CardArray:
    """One array on the card, by the names of its axes: "block", "record", "person", "disease", "column", "covariate", "class", "node". One
    with a block or a record among them travels with its block, every other one stays."""

    name: str
    axes: tuple[str, ...]
    dtype: type

    @property
    def travels(self) -> bool:
        return "block" in self.axes or "record" in self.axes

    def nbytes(self, lengths: Mapping[str, int]) -> int:
        return math.prod(lengths[axis] for axis in self.axes) * np.dtype(self.dtype).itemsize


def blocks_on_card(arrays: Iterable[CardArray], lengths: Mapping[str, int], code_bytes: int, blocks: int, free_bytes: int) -> int:
    """How many of the fit's ``blocks`` the card holds at a time: all, or as many as fit, and never fewer than two, one that is worked on
    while the next arrives. ``lengths`` are the axes' within one block, ``code_bytes`` the largest block's genotypes."""
    staying, travelling = 0, code_bytes
    for array in arrays:
        if array.travels:
            travelling += array.nbytes(lengths)
        else:
            staying += array.nbytes(lengths)
    least = staying + min(blocks, 2) * travelling
    if least > free_bytes:
        raise MemoryError(f"the fit needs at least {least / 1e9:.2f} GB of the graphics card's memory, and {free_bytes / 1e9:.2f} GB are free")
    return min(blocks, (free_bytes - staying) // travelling)
