"""Genotypes that stay on one card, multiplied there and back with many columns at once (``cuda/genotypes.cu``)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from sv_pgs.cuda import kernel

GROUP = 512
"""The people who share a row of words: every array of people is padded to whole groups."""
_CHUNK = 8_192
_THREADS = 256
_HALF, _SINGLE = 2, 0
"""``cudaDataType``."""
_SINGLE_SUMS = 74
"""``cublasComputeType_t`` of float32 sums: of float16 factors, on the tensor cores."""


@dataclass(frozen=True)
class CardBlock:
    """Records ``first`` to ``last``: the whole genotypes' ``words`` at 2 bits and the others' ``codes`` at 8, each with its rows in the tile, and
    every record's mean and scale in the tile's units."""

    first: int
    last: int
    words: Any
    word_rows: Any
    codes: Any
    code_rows: Any
    means: Any
    scales: Any


class People:
    """``count`` diseases' weights and the residual r of each of ``columns`` columns, all [.][person] in float32, with r free of the covariates.

    A column belongs to the disease ``owner`` names. ``curvatures`` [column] is d'X'WXd, less the covariates' part, of the last step d taken from r."""

    def __init__(self, cupy: Any, covariates: Any, weights: Any, residuals: Any, owner: np.ndarray) -> None:
        columns, (own, people) = residuals.shape[0], covariates.shape
        self.covariates, self.weights, self.residuals, self.owner = covariates, weights, residuals, cupy.asarray(owner, dtype=np.int32)
        self.chunks = -(-people // _CHUNK)
        self.parts = cupy.empty((columns, self.chunks, 3 + own))
        self.steps = cupy.empty((columns, own), dtype=np.float32)
        self.peaks, self.totals, self.curvatures = cupy.zeros(columns, dtype=np.float32), cupy.empty(columns), cupy.empty(columns)
        design = covariates.astype(np.float64)
        self.weighted = weights.astype(np.float64) @ design.T
        self.inverses = cupy.linalg.inv(cupy.stack([(design * weight) @ design.T for weight in weights]))


class CardGenotypes:
    """The blocks of one card and the arrays every product shares, laid out once: ``tile`` holds the block that is open."""

    def __init__(self, cupy: Any, people: int, width: int, columns: int) -> None:
        if people % GROUP:
            raise ValueError("the people have to be padded to whole groups")
        self.cupy, self.people, self.blocks = cupy, people, []
        self.tile = cupy.empty((width, people), dtype=np.float16)
        longest = max(people, width)
        self.pieces = cupy.empty(2 * columns * longest, dtype=np.float16)
        self.sums = cupy.zeros(max(2 * columns * longest, width * width), dtype=np.float32)
        self.moved_peaks, self.centres = cupy.empty(columns, dtype=np.float32), cupy.empty(columns)

    def load(self, first: int, codes: Any, means: Any, scales: Any) -> None:
        """The next block: its int8 codes [record][person] on the card, 0 for the people past the last, and their means and scales on the host."""
        cupy, records, row_words = self.cupy, codes.shape[0], self.people // 16
        words, dosage = cupy.empty((records, row_words), dtype=np.uint32), cupy.zeros(records, dtype=np.int32)
        kernel("genotypes", "pack", COVARIATES=1)((-(-words.size // _THREADS),), (_THREADS,), (codes, words, dosage, np.int64(words.size), np.int32(row_words)))
        kept = dosage.get() != 0
        whole, others = (cupy.asarray(np.flatnonzero(rows), dtype=np.int32) for rows in (~kept, kept))
        unit = np.where(kept, 128.0, 127.0)
        self.blocks.append(CardBlock(
            first, first + records, words[whole], whole, codes[others], others, cupy.asarray(means / unit, dtype=np.float32), cupy.asarray(scales / unit, dtype=np.float32),
        ))

    def open(self, block: CardBlock) -> None:
        for name, codes, rows, wide in (("decode_whole", block.words, block.word_rows, 16), ("decode_bytes", block.codes, block.code_rows, 4)):
            count, row = rows.size * (self.people // wide), self.people // wide
            if count:
                kernel("genotypes", name, COVARIATES=1)((-(-count // _THREADS),), (_THREADS,), (codes, rows, self.tile, np.int64(count), np.int32(row)))

    def _product(self, right: Any, columns: int, records: int, back: bool) -> None:
        """sums [column][.] = right [column][.] times the open block, over the people (``back``) or over the records, both in float16."""
        cublas, handle = self.cupy.cuda.cublas, self.cupy.cuda.device.get_cublas_handle()
        cublas.setStream(handle, self.cupy.cuda.get_current_stream().ptr)
        one, zero = np.ones(1, dtype=np.float32), np.zeros(1, dtype=np.float32)
        given, made = (self.people, records) if back else (records, self.people)
        cublas.gemmEx(
            handle, cublas.CUBLAS_OP_T if back else cublas.CUBLAS_OP_N, cublas.CUBLAS_OP_N, made, columns, given, one.ctypes.data, self.tile.data.ptr, _HALF,
            self.people, right.data.ptr, _HALF, given, zero.ctypes.data, self.sums.data.ptr, _SINGLE, made, _SINGLE_SUMS, -1,
        )

    def squares(self, block: CardBlock) -> Any:
        """The open block's codes times each other, summed over the people, [record][record]: the next product overwrites them."""
        records = block.last - block.first
        self._product(self.tile, records, records, True)
        return self.sums[: records * records]

    def begin(self, state: People) -> None:
        """The covariates' step that is due before the first product with ``state``'s residuals."""
        columns = state.residuals.shape[0]
        self.sums[: 2 * columns * self.people] = 0.0
        self.moved_peaks[:columns], self.centres[:columns] = 0.0, 0.0
        self._move(state)

    def back(self, block: CardBlock, state: People, products: Any) -> None:
        """products [column][record] = X'r of the open block, in float64."""
        columns, records = state.residuals.shape[0], block.last - block.first
        own = state.covariates.shape[0]
        kernel("genotypes", "cut_people", COVARIATES=own)((-(-self.people // _THREADS), columns), (_THREADS,), (
            state.residuals, state.weights, state.owner, state.covariates, state.steps, state.peaks, self.pieces, np.int32(self.people),
        ))
        state.steps[...] = 0.0
        self._product(self.pieces, 2 * columns, records, True)
        kernel("genotypes", "join_records", COVARIATES=own)((-(-records * columns // _THREADS),), (_THREADS,), (
            self.sums, state.peaks, state.totals, block.means, block.scales, np.int32(records), np.int32(columns), products,
        ))

    def there(self, block: CardBlock, steps: Any, state: People) -> None:
        """r = r - W X d for the open block's steps d [column][record], in float64."""
        columns, records = state.residuals.shape[0], block.last - block.first
        kernel("genotypes", "cut_records", COVARIATES=1)((columns,), (_THREADS,), (
            steps, block.means, block.scales, np.int32(records), self.pieces, self.moved_peaks, self.centres,
        ))
        self._product(self.pieces, 2 * columns, records, False)
        self._move(state)

    def _move(self, state: People) -> None:
        columns, own = state.residuals.shape[0], state.covariates.shape[0]
        kernel("genotypes", "move", COVARIATES=own)((columns, state.chunks), (_THREADS,), (
            self.sums, self.moved_peaks, self.centres, state.weights, state.owner, state.covariates, state.residuals, state.parts, np.int32(self.people),
            np.int32(state.chunks),
        ))
        kernel("genotypes", "covariate_steps", COVARIATES=own)((-(-columns // 32),), (32,), (
            state.parts, state.inverses, state.weighted, state.owner, np.int32(columns), np.int32(state.chunks), state.steps, state.peaks, state.totals,
            state.curvatures,
        ))
