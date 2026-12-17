"""One symmetric positive definite matrix for each disease, factored, solved and inverted together on a card (``cuda/small.cu``)."""
from __future__ import annotations

import functools
from pathlib import Path
from typing import Any

import numpy as np

TILE = 64
_THREADS = 256


@functools.cache
def _module(cupy: Any) -> Any:
    return cupy.RawModule(code=(Path(__file__).parent / "cuda" / "small.cu").read_text(), options=("--std=c++14",))


class SmallMatrices:
    """The arrays of ``count`` matrices of up to ``size`` rows, laid out once.

    The caller writes the lower triangles into ``matrices`` [matrix][row][column] and right-hand sides into ``sides`` [matrix][row], both on the
    card. ``width`` is ``size`` in whole tiles: a smaller matrix has the identity in its last rows. Every call works on all matrices, and one whose
    ``failed`` [matrix] is not 0 (its first pivot that is not positive, counted from 1) is left as it is."""

    def __init__(self, cupy: Any, count: int, size: int) -> None:
        self.cupy, self.count, self.width = cupy, count, -(-size // TILE) * TILE
        self.matrices = cupy.zeros((count, self.width, self.width))
        self.corners = cupy.zeros((count, self.width // TILE, TILE, TILE))
        self.sides = cupy.zeros((count, self.width))
        self.log_determinant = cupy.zeros(count)
        self.failed = cupy.zeros(count, dtype=np.int32)

    def _launch(self, name: str, tiles: int, *arguments: Any) -> None:
        _module(self.cupy).get_function(name)((self.count, tiles), (_THREADS,), arguments)

    def _tiles(self, count: int, out: tuple[Any, int, int], left: tuple[Any, int, int], right: tuple[Any, int], first: int, first_step: int, last: int, keep: float, sign: float) -> None:
        """``tiles`` in ``small.cu``: an array is (it, the row and column in tiles where it starts); ``out`` and ``left`` move down a row of tiles
        at each tile, ``right`` stays. ``right`` as (``corners``, tile) is that corner."""
        width, places = self.width, []
        for array, row, column in (out, left):
            places += [np.uintp(array.data.ptr + 8 * TILE * (row * width + column)), np.int64(width * width), np.int64(TILE * width), np.int32(width)]
        array, row = right
        lead = array.shape[-1]
        places += [np.uintp(array.data.ptr + 8 * TILE * row * lead), np.int64(array[0].size), np.int32(lead)]
        self._launch("tiles", count, *places, np.int32(first), np.int32(first_step), np.int32(last), np.float64(keep), np.float64(sign), self.failed)

    def factor(self) -> None:
        """``matrices`` become their factors L, with ``log_determinant`` and ``failed``."""
        self.log_determinant.fill(0.0)
        self.failed.fill(0)
        matrices, count = self.matrices, self.width // TILE
        for tile in range(count):
            if tile:
                self._tiles(count - tile, (matrices, tile, tile), (matrices, tile, 0), (matrices, tile), 0, 0, TILE * tile, 1.0, -1.0)
            self._launch("corner", 1, matrices, np.int32(self.width), np.int32(tile), self.corners, self.log_determinant, self.failed)
            if tile + 1 < count:
                below = (matrices, tile + 1, tile)
                self._tiles(count - tile - 1, below, below, (self.corners, tile), 0, 0, TILE, 0.0, 1.0)

    def solve(self) -> None:
        """``sides`` become the solutions, after ``factor``."""
        self._launch("solve", 1, self.matrices, self.corners, self.sides, np.int32(self.width), self.failed)

    def invert(self, inverse: Any) -> None:
        """The lower triangles of ``inverse``, shaped as ``matrices``, become the inverses', after ``factor``."""
        count = self.width // TILE
        self._launch("turn_corners", count, self.corners, inverse, np.int32(self.width))
        for tile in range(1, count):
            above = (inverse, 0, tile)
            self._tiles(tile, above, (inverse, 0, 0), (self.matrices, tile), 0, TILE, TILE * tile, 0.0, -1.0)
            self._tiles(tile, above, above, (self.corners, tile), 0, 0, TILE, 0.0, 1.0)
        for tile in range(count):
            self._tiles(count - tile, (inverse, tile, tile), (inverse, tile, 0), (inverse, tile), TILE * tile, TILE, self.width, 0.0, 1.0)
