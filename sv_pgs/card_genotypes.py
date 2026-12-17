"""Genotypes that stay on one card, multiplied there and back with many columns at once (``cuda/genotypes.cu``)."""
from __future__ import annotations

import weakref
from copy import copy
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from sv_pgs.compute_budget import _try_import_cupy
from sv_pgs.cuda import kernel
from sv_pgs.device_plan import _current_device
from sv_pgs.memory_broker import HOST, current_broker, device_pool, to_host

GROUP = 512
"""The people who share a row of words: every array of people is padded to whole groups."""
_CHUNK = 8_192
_THREADS = 256
_HALF, _SINGLE = 2, 0
"""``cudaDataType``."""
_SINGLE_SUMS = 74
"""``cublasComputeType_t`` of float32 sums: of float16 factors, on the tensor cores."""
_VALUES, _SQUARES, _SQUARES_LOW = 0, 1, 2
"""What a decoder writes into the tile (``genotypes.cu``)."""


@dataclass(eq=False)
class CardBlock:
    """Records ``first`` to ``last``, block ``number``. ``packed`` holds the whole genotypes' words at 2 bits and then the others' codes at 8, as
    bytes: on the card, or ``away`` in the host's page-locked memory. Beside them the rows of either in the tile and their shifts, and every
    record's mean and scale in the tile's units."""

    number: int
    first: int
    last: int
    packed: Any
    word_rows: Any
    word_shifts: Any
    code_rows: Any
    code_shifts: Any
    means: Any
    scales: Any
    lease: Any = None

    @property
    def away(self) -> bool:
        return isinstance(self.packed, np.ndarray)

    def stay(self) -> None:
        """The ledger may send the block to the host's memory from now on, and does so at once if it finds no room."""
        broker, pool = current_broker(), device_pool(self.packed.device.id)
        if broker is None or pool not in broker.capacities:
            return
        # The ledger must not keep a block that nobody else holds.
        held = weakref.ref(self)
        self.lease = broker.admit(pool, self.packed.nbytes, "a block of genotypes", lambda: held().leave(), allocated=True)
        if self.lease is None:
            self.leave()
        else:
            self.lease.release_with(self)

    def leave(self) -> None:
        broker, size = current_broker(), int(self.packed.nbytes)
        lease = None if broker is None else broker.reserve(HOST, size, "a block of genotypes that waits for the card")
        packed = np.frombuffer(_try_import_cupy().cuda.alloc_pinned_memory(size), dtype=np.uint8, count=size)
        self.packed.get(out=packed)
        self.packed, self.lease = packed, lease
        if lease is not None:
            lease.release_with(self)

    def come_back(self) -> None:
        self.packed, lease = _try_import_cupy().asarray(self.packed), self.lease
        if lease is not None:
            lease.release()
        self.stay()


class Group:
    """Blocks that follow each other and are multiplied as one: each begins in the tile at its place of ``starts``, on the card ``places``."""

    def __init__(self, cupy: Any, blocks: Sequence[CardBlock]) -> None:
        self.blocks, self.first, self.last = blocks, blocks[0].first, blocks[-1].last
        self.starts = [block.first - self.first for block in blocks] + [self.last - self.first]
        self.places = cupy.asarray(self.starts, dtype=np.int32)
        self.means, self.scales = (cupy.concatenate([getattr(block, name) for block in blocks]) for name in ("means", "scales"))


def far_apart(blocks: int, beside: int) -> list[range]:
    """The blocks of each group, at most ``beside``, as far from each other as they can be."""
    apart = -(-blocks // beside)
    return [range(group, blocks, apart) for group in range(apart)]


@dataclass(eq=False)
class _Berth:
    """Room on the card for one block that is away: which one is in it, or on its way, and the event of its arrival."""

    room: Any
    block: CardBlock | None = None
    arrived: Any = None


class People:
    """The diseases' weights and the residual r of each column, all [.][person] in float32, with r free of the covariates.

    A column belongs to the disease ``owner`` names. ``curvatures`` [column] is d'X'WXd, less the covariates' part, of the last step d taken from r."""

    def __init__(self, cupy: Any, covariates: Any, weights: Any, residuals: Any, owner: np.ndarray) -> None:
        people = covariates.shape[1]
        self.covariates, self.weights, self.chunks = covariates, weights, -(-people // _CHUNK)
        self._seat(cupy, residuals, owner)
        design = covariates.astype(np.float64)
        self.weighted = weights.astype(np.float64) @ design.T
        # Of (C'WC)^+: among the people of one disease a covariate can be constant.
        grams = to_host(cupy.stack([(design * weight) @ design.T for weight in weights]))
        self.inverses = cupy.asarray(np.linalg.pinv(grams, rcond=people * np.finfo(np.float64).eps, hermitian=True))

    def _seat(self, cupy: Any, residuals: Any, owner: np.ndarray) -> None:
        columns, own = residuals.shape[0], self.covariates.shape[0]
        self.residuals, self.owner = residuals, cupy.asarray(owner, dtype=np.int32)
        self.parts = cupy.empty((columns, self.chunks, 3 + own))
        self.steps = cupy.empty((columns, own), dtype=np.float32)
        self.peaks, self.totals, self.curvatures = cupy.zeros(columns, dtype=np.float32), cupy.empty(columns), cupy.empty(columns)

    def beside(self, cupy: Any, owner: np.ndarray) -> People:
        """The same diseases with other columns, whose residuals are 0."""
        other = copy(self)
        other._seat(cupy, cupy.zeros((len(owner), self.weights.shape[1]), dtype=np.float32), owner)
        return other


class CardGenotypes:
    """The blocks of one card and the arrays every product shares, laid out once: ``tile``, of ``width`` records, holds the block or group that is open.

    Of ``people``, the ``counted`` in whole groups, those past the last weigh nothing: every array of people has 0 for them."""

    def __init__(self, cupy: Any, counted: int, width: int, columns: int) -> None:
        self.cupy, self.counted, self.people, self.blocks = cupy, counted, -(-counted // GROUP) * GROUP, []
        self.tile, self.centres = cupy.empty((width, self.people), dtype=np.float16), cupy.empty(0)
        self._berths: list[_Berth] = []
        self.widen(columns)

    def widen(self, columns: int) -> None:
        """Room for products with ``columns`` columns at once."""
        if columns <= self.centres.size:
            return
        cupy, width = self.cupy, self.tile.shape[0]
        longest = max(self.people, width)
        self.pieces = cupy.empty(2 * columns * longest, dtype=np.float16)
        self.sums = cupy.zeros(max(2 * columns * longest, width * width), dtype=np.float32)
        self.moved_peaks, self.centres = cupy.empty(columns, dtype=np.float32), cupy.empty(columns)

    def load(self, first: int, codes: Any, means: Any, scales: Any) -> None:
        """The next block: the counted people's int8 codes [record][person], and the records' means and scales in codes, on the host."""
        cupy, records, row_words = self.cupy, codes.shape[0], self.people // 16
        # The usual genotype is 0: of three equally spaced ones, the one nearest to the mean. The people past the last have it, too.
        shifts = -np.rint(means / 127.0).astype(np.int32)
        placed = cupy.asarray(shifts)
        padded = cupy.empty((records, self.people), dtype=np.int8)
        padded[:, : self.counted] = cupy.asarray(codes)
        padded[:, self.counted :] = -127 * placed[:, None]
        words, dosage = cupy.empty((records, row_words), dtype=np.uint32), cupy.zeros(records, dtype=np.int32)
        kernel("genotypes", "pack", COVARIATES=1)((-(-words.size // _THREADS),), (_THREADS,), (padded, words, dosage, np.int64(words.size), np.int32(row_words)))
        kept = dosage.get() != 0
        whole, others = (cupy.asarray(np.flatnonzero(rows), dtype=np.int32) for rows in (~kept, kept))
        unit = np.where(kept, 128.0, 127.0)
        packed = cupy.concatenate([words[whole].ravel().view(np.uint8), padded[others].ravel().view(np.uint8)])
        self.blocks.append(CardBlock(
            len(self.blocks), first, first + records, packed, whole, placed[whole], others, placed[others], cupy.asarray((means + 127.0 * shifts) / unit, dtype=np.float32),
            cupy.asarray(scales / unit, dtype=np.float32),
        ))
        self.blocks[-1].stay()

    def arrange(self) -> None:
        """The blocks in the order of their records, in whichever they were loaded."""
        self.blocks.sort(key=lambda block: block.first)
        for number, block in enumerate(self.blocks):
            block.number = number

    def recall(self) -> None:
        """The blocks that are away come back where the card has room again without sending another one off."""
        broker, pool = current_broker(), device_pool(_current_device(self.cupy))
        for block in self.blocks:
            if block.away and broker is not None and pool in broker.capacities:
                if not broker.admits(pool, block.packed.nbytes):
                    return
                if self._berths:
                    self._sender.synchronize()
                block.come_back()

    def _brought(self, block: CardBlock) -> Any:
        """The packed genotypes of a block that is away, on the card. They were sent while the block before was worked on, and the next one's set off."""
        cupy = self.cupy
        if not self._berths:
            self._sender = cupy.cuda.Stream(non_blocking=True)
            self._berths = [_Berth(cupy.empty(max(other.packed.nbytes for other in self.blocks), dtype=np.uint8)) for _berth in range(2)]
        berth = next((berth for berth in self._berths if berth.block is block), None) or self._send(block, self._berths[0])
        cupy.cuda.get_current_stream().wait_event(berth.arrived)
        following = self.blocks[(block.number + 1) % len(self.blocks)]
        if following.away and all(other.block is not following for other in self._berths):
            self._send(following, next(other for other in self._berths if other is not berth))
        return berth.room[: block.packed.nbytes]

    def _send(self, block: CardBlock, berth: _Berth) -> _Berth:
        # What still reads the block that was there goes first.
        self._sender.wait_event(self.cupy.cuda.get_current_stream().record())
        berth.room.data.copy_from_host_async(block.packed.ctypes.data, block.packed.nbytes, self._sender)
        berth.block, berth.arrived = block, self._sender.record()
        return berth

    def open_group(self, group: Group) -> None:
        for block, start in zip(group.blocks, group.starts):
            self.open(block, start=start)

    def open(self, block: CardBlock, what: int = _VALUES, start: int = 0) -> None:
        """``block`` into the tile from row ``start`` on: its values, or a part of their squares."""
        packed, whole = self._brought(block) if block.away else block.packed, block.word_rows.size * (self.people // 4)
        for name, codes, rows, shifts, wide in (
            ("decode_whole", packed[:whole], block.word_rows, block.word_shifts, 16), ("decode_bytes", packed[whole:], block.code_rows, block.code_shifts, 4),
        ):
            count, row = rows.size * (self.people // wide), self.people // wide
            if count:
                kernel("genotypes", name, COVARIATES=1)((-(-count // _THREADS),), (_THREADS,), (codes, rows, shifts, self.tile[start:], np.int64(count), np.int32(row), np.int32(what)))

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

    def products_of_records(self, block: CardBlock) -> Any:
        """The open block's codes times each other, summed over the people, [record][record]: the next product overwrites them."""
        records = block.last - block.first
        self._product(self.tile, records, records, True)
        return self.sums[: records * records]

    def begin(self, state: People) -> None:
        """The covariates' step that is due before the first product with ``state``'s residuals."""
        columns = state.residuals.shape[0]
        self.sums[: 2 * columns * self.people] = 0.0
        self.moved_peaks[:columns], self.centres[:columns] = 0.0, 0.0
        self.move(state)

    def back(self, block: CardBlock | Group, state: People, products: Any) -> None:
        """products [column][record] = X'r of the open block or group, in float64, a strided view's columns too."""
        columns, records = state.residuals.shape[0], block.last - block.first
        self._settle(state)
        self._product(self.pieces, 2 * columns, records, True)
        kernel("genotypes", "join_records", COVARIATES=state.covariates.shape[0])((-(-records * columns // _THREADS),), (_THREADS,), (
            self.sums, state.peaks, state.totals, block.means, block.scales, np.int32(records), np.int32(columns), products,
            np.int64(products.strides[0] // 8 if products.ndim == 2 else records),
        ))

    def _settle(self, state: People) -> None:
        """The covariates' step that is due, and the residuals as the factor of the next product."""
        columns, own = state.residuals.shape[0], state.covariates.shape[0]
        kernel("genotypes", "cut_people", COVARIATES=own)((-(-self.people // _THREADS), columns), (_THREADS,), (
            state.residuals, state.weights, state.owner, state.covariates, state.steps, state.peaks, self.pieces, np.int32(self.people),
        ))
        state.steps[...] = 0.0

    def there(self, block: CardBlock | Group, steps: Any, state: People) -> None:
        """r = r - W X d for the open block's or group's steps d [column][record], in float64."""
        self._sums_there(block, steps, state.residuals.shape[0])
        self.move(state)

    def _sums_there(self, block: CardBlock | Group, steps: Any, columns: int, finely: bool = False) -> None:
        records = block.last - block.first
        kernel("genotypes", "cut_records", COVARIATES=1)((columns,), (_THREADS,), (
            steps, np.int64(steps.strides[0] // 8 if steps.ndim == 2 else records), block.means, block.scales, np.int32(records), np.int32(finely), self.pieces,
            self.moved_peaks, self.centres,
        ))
        self._product(self.pieces, 2 * columns, records, False)

    def images(self, state: People, owner: np.ndarray, steps: Any, products: Any) -> None:
        """products [column][record] = -X'WX d for columns d of the diseases ``owner``, over all records, in float64. Each block is opened twice."""
        held = self.centres.size
        for start in range(0, len(owner), held):
            part = slice(start, start + held)
            columns = state.beside(self.cupy, owner[part])
            self.begin(columns)
            for block in self.blocks:
                self.open(block)
                self.there(block, steps[part, block.first : block.last], columns)
            # The covariates' part was never taken off on the way: one person can have more of it than any residual, so the peaks are taken anew.
            self._settle(columns)
            self.begin(columns)
            for block in self.blocks:
                self.open(block)
                self.back(block, columns, products[part, block.first : block.last])

    def move(self, state: People, again: bool = False) -> None:
        """r = r - W X d for the products X d that ``sums`` holds, in the units of ``moved_peaks`` and ``centres``; ``again``, right after a move, only
        for the columns whose peak is not 0."""
        columns, own = state.residuals.shape[0], state.covariates.shape[0]
        kernel("genotypes", "move", COVARIATES=own)((columns, state.chunks), (_THREADS,), (
            self.sums, self.moved_peaks, self.centres, state.weights, state.owner, state.covariates, state.residuals, state.parts, np.int32(self.people),
            np.int32(state.chunks), np.int32(again),
        ))
        kernel("genotypes", "covariate_steps", COVARIATES=own)((-(-columns // 32),), (32,), (
            state.parts, state.inverses, state.weighted, state.owner, np.int32(columns), np.int32(state.chunks), state.steps, state.peaks, state.totals,
            state.curvatures,
        ))

    def squares(self, state: People, out: Any, regressions: Any) -> None:
        """out [record][disease] = x'Wx without the covariates' part, for every block, 0 where the covariates span a record, and ``regressions``
        [record][disease][covariate] (float32) of the records' columns on the covariates, both at the weights."""
        cupy, diseases, wide = self.cupy, state.weights.shape[0], 1 + state.covariates.shape[0]
        width = self.tile.shape[0]
        design_peaks = cupy.concatenate([cupy.ones(1, dtype=np.float32), cupy.abs(state.covariates).max(axis=1)])
        peaks, totals = (state.weights.max(axis=1)[:, None] * design_peaks).ravel(), state.weights.astype(np.float64).sum(axis=1)
        first, second = cupy.empty(diseases * wide * width), cupy.empty(diseases * width)
        for block in self.blocks:
            records = np.int32(block.last - block.first)
            first[...], second[...] = 0.0, 0.0
            for what, stride, found in ((_VALUES, 1, first), (_SQUARES, wide, second), (_SQUARES_LOW, wide, second)):
                if what != _SQUARES_LOW or block.code_rows.size:
                    self.open(block, what)
                    self._weights_back(state, peaks, stride, records, found)
            kernel("genotypes", "square_up", COVARIATES=wide - 1)((-(-records // _THREADS), diseases), (_THREADS,), (
                first, second, state.weighted, state.inverses, totals, block.means, block.scales, records, np.int32(diseases), out[block.first : block.last],
                regressions[block.first : block.last],
            ))

    def _weights_back(self, state: People, peaks: Any, stride: int, records: np.int32, found: Any) -> None:
        """found += the open tile times every ``stride``-th of the weights' columns [disease][1 + covariate]."""
        own, held = state.covariates.shape[0], self.pieces.size // (2 * self.people)
        for start in range(0, peaks.size // stride, held):
            columns = min(held, peaks.size // stride - start)
            kernel("genotypes", "cut_weights", COVARIATES=own)((-(-self.people // _THREADS), columns), (_THREADS,), (
                state.weights, state.covariates, peaks, np.int32(start), np.int32(stride), np.int32(self.people), self.pieces,
            ))
            self._product(self.pieces, 2 * columns, int(records), True)
            kernel("genotypes", "join_sums", COVARIATES=own)((-(-int(records) * columns // _THREADS),), (_THREADS,), (
                self.sums, peaks, np.int32(start), np.int32(stride), records, np.int32(columns), found,
            ))

    def spread(self, state: People, variance: Any, regressions: Any, out: Any) -> None:
        """out [disease][person] = the variance of each person's linear predictor, in float64: from the effects' ``variance`` [record][disease] and
        the covariates' coefficients, with ``regressions`` from ``squares`` at the same weights."""
        cupy, diseases, own = self.cupy, state.weights.shape[0], state.covariates.shape[0]
        columns, people = self.centres.size, np.int32(self.people)
        steps = cupy.empty(columns * self.tile.shape[0])
        out[...] = 0.0
        launches = -(-self.people // _THREADS)
        for block in self.blocks:
            records, here = block.last - block.first, slice(block.first, block.last)
            for what in (_VALUES, _SQUARES, _SQUARES_LOW) if block.code_rows.size else (_VALUES, _SQUARES):
                self.open(block, what)
                wide, squares = 1 if what else 1 + own, np.int32(what != _VALUES)
                for first in range(0, diseases, columns // wide):
                    count = min(columns // wide, diseases - first)
                    kernel("spread", "spread_steps", COVARIATES=own)((-(-records // _THREADS), count), (_THREADS,), (
                        variance[here], regressions[here], block.means, block.scales, np.int32(first), np.int32(records), np.int32(diseases), squares, steps,
                    ))
                    self._sums_there(block, steps, count * wide, True)
                    kernel("spread", "gather", COVARIATES=own)((launches, count), (_THREADS,), (
                        self.sums, self.moved_peaks, self.centres, state.covariates, np.int32(first), people, squares, out,
                    ))
        moments = cupy.empty((diseases, own, own))
        kernel("spread", "moments", COVARIATES=own)((diseases,), (_THREADS,), (
            variance, regressions, state.inverses, np.int32(variance.shape[0]), np.int32(diseases), moments,
        ))
        kernel("spread", "spread_end", COVARIATES=own)((launches, diseases), (_THREADS,), (moments, state.covariates, state.weights, people, out))
