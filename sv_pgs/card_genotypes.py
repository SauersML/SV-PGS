"""Genotypes that stay on one card, multiplied there and back with many columns at once (``cuda/genotypes.cu``)."""
from __future__ import annotations

import functools
import math
from copy import copy
from dataclasses import dataclass
from itertools import pairwise
from typing import Any, Callable, Iterator, Sequence

import numpy as np

from sv_pgs.card_shares import CHUNK, Share, alone, by_chunk
from sv_pgs.cuda import kernel
from sv_pgs.memory_broker import to_host
from sv_pgs.packed_genotypes import GROUP
from sv_pgs.packed_genotypes import PackedGenotypes

# A launch's threads: eight warps of 32, a power of two as the kernels' sums over a block need; no result depends on it.
_THREADS = 256
# Eight columns: the values of a thread's 16 people in eight columns take 128 of its 255 registers; no result depends on it.
_MOST_DIRECTLY = 3
"""The most columns that a block of threads takes from the packed words, as a power of two: 16 people's values of eight fill half of a thread's registers."""
_HALF, _SINGLE = 2, 0
"""``cudaDataType``."""
# cublasComputeType_t values (cublas_api.h).
_SINGLE_SUMS = 74
"""``cublasComputeType_t`` of float32 sums: of float16 factors, on the tensor cores."""
_VALUES, _SQUARES, _SQUARES_LOW, _CUBES, _FOURTHS = 0, 1, 2, 3, 4
"""What ``decode`` writes into the tile (``genotypes.cu``)."""
_PEAK = 1_024.0
"""A column's peak in the units of its higher piece (``genotypes.cu``)."""
_COARSELY, _FINELY, _BRIEFLY = 0, 1, 2
"""How a product's other factor is cut there: in two pieces of 11 bits, whole numbers or each value's own digits, or in one piece."""
_STRIP = 128
"""The records that are multiplied at once with themselves and those after them (``products_among``). An eighth of a piece leaves .56 of its square; a sixteenth would leave .53, for twice as
many launches. No sum of whole numbers depends on it."""
_OF_SQUARES, _OF_MEANS, _OF_COVARIATES = 0, 1, 2
"""The parts of a predictor's variance (``spread.cu``)."""


@dataclass(frozen=True, eq=False)
class CardBlock:
    """Records ``first`` to ``last``, block ``number``, in the ``parts`` of ``CardGenotypes``' list that lie in one packed piece each. ``dosages``: one of them has a
    code that is no whole genotype. ``means`` and ``scales`` are the records', in the tile's units."""

    number: int
    first: int
    last: int
    parts: range
    dosages: bool
    means: Any
    scales: Any


class Group:
    """Blocks that follow each other and are multiplied as one: each begins in the tile at its place of ``starts``, on the card ``places``. Its records
    ``own`` stand for the ``variants``, as they are or negated (``signs``); the rest repeat a variant that another record stands for."""

    def __init__(self, cupy: Any, blocks: Sequence[CardBlock], means: Any, scales: Any, own: np.ndarray, variants: np.ndarray, signs: np.ndarray) -> None:
        self.blocks, self.first, self.last = blocks, blocks[0].first, blocks[-1].last
        self.starts = [block.first - self.first for block in blocks] + [self.last - self.first]
        self.places = cupy.asarray(self.starts, dtype=np.int32)
        self.means, self.scales = means, scales
        self.own, self.variants, self.signs = cupy.asarray(own), cupy.asarray(variants), cupy.asarray(signs, dtype=np.float64)
        self.dosages = any(block.dosages for block in blocks)


# The 20,000 people of that measurement over its four blocks: what unrelated records correlate by chance goes with records over people.
PEOPLE_A_BLOCK = 5_000
"""The fewest people for each block that moves at once: what unrelated records have in common by chance goes with records over people."""


def _lead(values: Any, records: int) -> np.int64:
    """How many places lie between a column of ``values`` [column][record] and the next. A flat array has the columns' ``records`` one after the other."""
    return np.int64(values.strides[0] // values.itemsize if values.ndim == 2 else records)


def far_apart(blocks: int, beside: int) -> list[range]:
    """The blocks of each group, at most ``beside``, as far from each other as they can be."""
    apart = -(-blocks // beside)
    return [range(group, blocks, apart) for group in range(apart)]


class Covariates:
    """Some diseases' covariates [covariate][person] on the card, in float32, 0 for the people past the last."""

    def __init__(self, cupy: Any, values: Any) -> None:
        self._cupy, self._values, self.count = cupy, values, values.shape[0]

    def among(self, count: int) -> Any:
        """The same beside diseases with ``count`` covariates: rows past the last are 0."""
        missing = count - self._values.shape[0]
        if missing > 0:
            self._values = self._cupy.concatenate([self._values, self._cupy.zeros((missing, self._values.shape[1]), dtype=np.float32)])
        return self._values


class People:
    """The diseases' weights and the residual r of each column, all [.][person] in float32, with r free of the disease's own ``covariates``.

    A column belongs to the disease ``owner`` names. ``wide`` is the most covariates of any, and the kernels take 0 for those that another one doesn't have: a
    step along them is 0, as they have no part in (C'WC)^+. ``grams`` are the diseases' C'WC, on the host. ``curvatures`` [column] is d'X'WXd, less the
    covariates' part, of the last step d taken from r.

    With a ``share`` these are the people of one card. What is summed over people here (``weighted``, ``grams``, ``totals``, ``curvatures`` and the covariates' steps) is
    everybody's all the same."""

    def __init__(self, cupy: Any, covariates: Sequence[Covariates], weights: Any, residuals: Any, owner: np.ndarray, share: Share | None = None) -> None:
        self.share = share or alone(weights.shape[1])
        self.wide = max(own.count for own in covariates)
        # Held here too: the kernels go by the ``places``.
        self.covariates = [own.among(self.wide) for own in covariates]
        self.places = cupy.asarray([own.data.ptr for own in self.covariates], dtype=np.uint64)
        self.weights = weights
        self._seat(cupy, residuals, owner)
        shape = len(weights), self.wide
        self.weighted, self.grams, self.inverses = cupy.empty(shape), np.empty((*shape, self.wide)), cupy.empty((*shape, self.wide))
        self.weigh(cupy, slice(0, len(weights)))

    def weigh(self, cupy: Any, diseases: slice) -> None:
        """What the weights of these diseases give with their covariates, once they have changed: for those ``beside``, too."""
        sums = [
            by_chunk(cupy, own[: self.wide], cupy.concatenate([weight[None], own[: self.wide].astype(np.float64) * weight]))
            for own, weight in zip(self.covariates[diseases], self.weights[diseases], strict=True)
        ]
        found = self.share.sum_of_chunks(cupy, cupy.stack(sums, axis=1))  # [disease][covariate][the weights and then the covariates times them]
        self.weighted[diseases], self.grams[diseases] = found[:, :, 0], to_host(found[:, :, 1:])
        # Of (C'WC)^+: among the people of one disease a covariate can be constant.
        self.inverses[diseases] = cupy.asarray(np.linalg.pinv(self.grams[diseases], rcond=self.share.everybody * np.finfo(np.float64).eps, hermitian=True))

    def _seat(self, cupy: Any, residuals: Any, owner: np.ndarray) -> None:
        columns, own = residuals.shape[0], self.wide
        self.residuals, self.owner = residuals, cupy.asarray(owner, dtype=np.int32)
        # A chunk's sums before those of the covariates: the residual's largest value and sum, and the curvature.
        self.parts = cupy.empty((columns, max(residuals.shape[1] // GROUP, self.share.chunks[-1].stop), 3 + own))
        self.steps = cupy.empty((columns, own), dtype=np.float32)
        self.peaks, self.totals, self.curvatures = cupy.zeros(columns, dtype=np.float32), cupy.empty(columns), cupy.empty(columns)

    def beside(self, cupy: Any, owner: np.ndarray) -> People:
        """The same diseases with other columns, whose residuals are 0."""
        other = copy(self)
        other._seat(cupy, cupy.zeros((len(owner), self.weights.shape[1]), dtype=np.float32), owner)
        return other

    def only(self, cupy: Any, diseases: Sequence[int]) -> People:
        """Some of the diseases by themselves, for what is made of their weights and covariates. The columns are still those of all."""
        other, which = copy(self), cupy.asarray(diseases, dtype=np.int64)
        other.covariates, other.grams = [self.covariates[own] for own in diseases], self.grams[list(diseases)]
        for name in ("weights", "places", "weighted", "inverses"):
            setattr(other, name, getattr(self, name)[which])
        return other


class CardGenotypes:
    """The blocks of one card and the arrays every product shares, laid out once: ``tile``, of ``width`` records, holds the block or group that is open.

    The genotypes are the ``packed`` ones, whose records have the ``means`` and ``scales``, in codes. Of ``people``, the ``counted`` in whole groups, those past
    the last weigh nothing: every array of people has 0 for them."""

    def __init__(self, cupy: Any, counted: int, packed: PackedGenotypes, means: Any, scales: Any, width: int, columns: int) -> None:
        self.cupy, self.counted, self.people = cupy, counted, -(-counted // GROUP) * GROUP
        self.packed, self._means, self._scales = packed, to_host(means), to_host(scales)
        self.tile, self.columns = cupy.empty((width, self.people), dtype=np.float16), 0
        self.blocks: list[CardBlock] = []
        self.groups: list[Group] = []
        self.widen(columns)

    def widen(self, columns: int) -> None:
        """Room for products with ``columns`` columns in two pieces at once, or twice as many in one."""
        if columns <= self.columns:
            return
        self.columns = columns
        cupy, width = self.cupy, self.tile.shape[0]
        longest = max(self.people, width)
        self.pieces = cupy.empty(2 * columns * longest, dtype=np.float16)
        self.sums = cupy.zeros(max(2 * columns * longest, width * width), dtype=np.float32)
        self.moved_peaks, self.centres = cupy.empty(2 * columns, dtype=np.float32), cupy.empty(2 * columns)

    def arrange(self, groups: Sequence[Sequence[int]], variants: np.ndarray, signs: np.ndarray) -> None:
        """Lay out the records in blocks of so many each, by the ``groups`` that are multiplied as one. Record i is number ``variants`` [i] of the packed ones,
        or its negation where ``signs`` [i] is -1."""
        cupy, packed = self.cupy, self.packed
        ends = np.cumsum([0, *(count for group in groups for count in group)])
        block, piece = np.repeat(np.arange(ends.size - 1), np.diff(ends)), np.searchsorted(packed.starts, variants, side="right") - 1
        means, dosage = signs * self._means[variants], packed.fractions[variants] > 0
        # The usual genotype is 0 in the tile: of three equally spaced ones, the one nearest to the mean.
        # 127, 128, 4: the signed code of a homozygote, whose dosages 0, 1, 2 are -127, 0, 127; the power of two next to it, by which other codes are divided
        # exactly; and the shift's place in a record's way (cuda/genotypes.cu).
        shifts, unit = -np.rint(means / 127.0), np.where(dosage, 128.0, 127.0)
        order = np.lexsort((variants, piece, block))
        self._records, self._rows, self._ways = (
            cupy.asarray(values[order], dtype=np.int32)
            for values in (variants - packed.starts[piece], np.arange(variants.size) - ends[block], 4 * (shifts + 1) + 2 * (signs < 0) + dosage)
        )
        begins = np.flatnonzero((np.diff(block, prepend=-1) != 0) | (np.diff(piece[order], prepend=-1) != 0))
        self._parts = [(int(piece[order[start]]), slice(start, stop)) for start, stop in zip(begins.tolist(), [*begins[1:].tolist(), variants.size])]
        parts = np.searchsorted(begins, ends).tolist()
        in_tile = [cupy.asarray(values, dtype=np.float32) for values in ((means + 127.0 * shifts) / unit, self._scales[variants] / unit)]
        self.blocks = [
            CardBlock(number, first, last, range(*parts[number : number + 2]), bool(dosage[first:last].any()), *(values[first:last] for values in in_tile))
            for number, (first, last) in enumerate(zip(ends[:-1].tolist(), ends[1:].tolist()))
        ]
        stands = np.zeros(variants.size, dtype=bool)
        stands[np.unique(variants, return_index=True)[1]] = True
        self.groups, count = [], 0
        for group in groups:
            blocks, count = self.blocks[count : count + len(group)], count + len(group)
            here = slice(blocks[0].first, blocks[-1].last)
            own = np.flatnonzero(stands[here])
            self.groups.append(Group(cupy, blocks, *(values[here] for values in in_tile), own, variants[here][own], signs[here][own]))

    def open_group(self, group: Group, what: int = _VALUES) -> None:
        for block, start in zip(group.blocks, group.starts):
            self.open(block, what, start)

    def open(self, block: CardBlock, what: int = _VALUES, start: int = 0) -> None:
        """``block`` into the tile from row ``start`` on: its values, a part of their squares, or a higher power."""
        for part in block.parts:
            records, words, given = self._brought(part, part + 1)
            kernel("genotypes", "decode", COVARIATES=1)((-(-records * words // _THREADS),), (_THREADS,), (
                *given, self.tile[start:], np.int64(records * words), np.int32(words), np.int32(self.counted), np.int32(what),
            ))

    def _brought(self, part: int, following: int) -> tuple[int, int, tuple[Any, ...]]:
        """A part's records and the words of each, and what a kernel reads of it, on the card until the next call: ``following`` is the part needed then."""
        piece, here = self._parts[part]
        places = self.packed.brought(piece, self._parts[following % len(self._parts)][0])
        arrays = places.words, places.ahead, places.first, places.others, self._records[here], self._rows[here], self._ways[here]
        return here.stop - here.start, math.prod(places.words.shape[1:]), arrays

    def _product(self, right: Any, columns: int, records: int, back: bool, first: int, last: int, left: Any = None) -> None:
        """sums [column][.] = right [column][.] times the open block, or what is ``left`` of it, both in float16: over the people from ``first`` to ``last`` (``back``), or over the records
        for each of these."""
        left = self.tile if left is None else left
        cublas, handle = self.cupy.cuda.cublas, self.cupy.cuda.device.get_cublas_handle()
        cublas.setStream(handle, self.cupy.cuda.get_current_stream().ptr)
        one, zero = np.ones(1, dtype=np.float32), np.zeros(1, dtype=np.float32)
        here, people = first * self.tile.itemsize, last - first
        given, made = (people, records) if back else (records, people)
        cublas.gemmEx(
            handle, cublas.CUBLAS_OP_T if back else cublas.CUBLAS_OP_N, cublas.CUBLAS_OP_N, made, columns, given, one.ctypes.data, left.data.ptr + here, _HALF, self.people,
            right.data.ptr + (here if back else 0), _HALF, self.people if back else records, zero.ctypes.data, self.sums.data.ptr + (0 if back else first * self.sums.itemsize),
            _SINGLE, records if back else self.people, _SINGLE_SUMS, -1,
        )

    def _stretches(self, apart: bool) -> list[tuple[int, int]]:
        """The people that a product takes at once: all, or each ``CHUNK`` where its sums must be ``apart``. They must where they are no whole numbers that single precision adds
        exactly: the sums of a chunk are the same whichever card has it."""
        step = CHUNK if apart else self.people
        return [(first, min(first + step, self.people)) for first in range(0, self.people, step)]

    def _add_back(self, right: Any, columns: int, parts: int, records: int, apart: bool, found: Any) -> None:
        """``found`` [column][record] gains right [column][.] times the open tile over this card's people, in float64 and in units of the first of a column's ``parts``."""
        for first, last in self._stretches(apart):
            self._product(right, parts * columns, records, True, first, last)
            self._join(columns, parts, records, found)

    def _join(self, columns: int, parts: int, records: int, found: Any) -> None:
        kernel("genotypes", "join_sums", COVARIATES=1)((-(-records * columns // _THREADS),), (_THREADS,), (
            self.sums, np.int32(parts), np.int32(records), np.int32(columns), found, _lead(found, records),
        ))

    def products_of_records(self, block: CardBlock) -> tuple[Any, Any]:
        """The open block's codes times each other, summed over the people, [record][record], and their own sums, in float64."""
        records = block.last - block.first
        products, sums = self.cupy.zeros((records, records)), self.cupy.zeros((1, records))
        self.pieces[: self.people] = 1.0
        self._add_back(self.pieces, 1, 1, records, block.dosages, sums)
        self._add_back(self.tile, records, 1, records, block.dosages, products)
        return products, sums[0]

    def products_among(self, rows: slice, places: Any, borders: Sequence[int], apart: bool, roots: Any = None) -> Any:
        """The products of the tile's open ``rows`` with each other [record][record], for each record with itself and those after it, summed over this card's people at these ``places``, or over
        all, in float64. ``borders``: where each ``CHUNK`` begins and ends among them, whose sums are ``apart`` where they are no whole numbers. With ``roots`` [place], in float16, each
        person's values are multiplied by their own before."""
        records, tile = rows.stop - rows.start, self.tile[rows]
        found, values = self.cupy.zeros((records, records)), tile if places is None else self.cupy.empty((records, self.people), dtype=np.float16)
        for chunk, (first, last) in enumerate(pairwise(borders if apart or roots is not None else (borders[0], borders[-1]))):
            if places is not None and first < last:
                # They stand where their chunk does, on whichever card: a rounded product's last digits may depend on where its factors begin.
                chosen, begin = last - first, chunk * CHUNK
                kernel("tables", "choose", WIDTH=_THREADS, COVARIATES=1)((-(-chosen // _THREADS), records), (_THREADS,), (
                    tile, places[first:last], np.int32(chosen), np.int64(self.people), values[:, begin:],
                ))
                if roots is not None:
                    values[:, begin : begin + chosen] *= roots[first:last]
                first, last = begin, begin + chosen
            for start in range(0, records if first < last else 0, _STRIP):
                strip, left = values[start : start + _STRIP], records - start
                self._product(strip, len(strip), left, True, first, last, values[start:])
                self._join(len(strip), 1, left, found[start:, start:])
        return found

    def begin(self, state: People) -> None:
        """The covariates' step that is due before the first product with ``state``'s residuals."""
        columns = state.residuals.shape[0]
        self.sums[: 2 * columns * self.people] = 0.0
        self.moved_peaks[:columns], self.centres[:columns] = 0.0, 0.0
        self.move(state)

    def back(self, block: CardBlock | Group, state: People, products: Any, parts: int = 2, spans: Sequence[slice] | None = None) -> None:
        """products [column][record] = X'r of the open block or group, in float64, a strided view's columns too. With ``spans`` [card] of its records these are the sums over
        all cards' people at this card's own span, and nothing elsewhere."""
        self.settle(state, parts)
        self._back(block, state, self.pieces, products, parts, spans)

    def _back(self, block: CardBlock | Group, state: People, pieces: Any, products: Any, parts: int, spans: Sequence[slice] | None = None) -> None:
        """``back`` for residuals that are cut into ``pieces``."""
        columns, records = state.residuals.shape[0], block.last - block.first
        if products.ndim == 1:
            products = products[: columns * records].reshape(columns, records)
        products[...] = 0.0
        self._add_back(pieces, columns, parts, records, block.dosages, products)
        if spans is not None:
            state.share.add_up(products, spans)
        kernel("genotypes", "join_records", COVARIATES=state.wide)((-(-records * columns // _THREADS),), (_THREADS,), (
            state.peaks, state.totals, block.means, block.scales, np.int32(records), np.int32(columns), products, _lead(products, records),
        ))

    def _directly(self, name: str, columns: int, own: int) -> Any:
        """A kernel that works from the packed words, started for all people and columns, a power of two of them side by side."""
        wide = 1 << min(_MOST_DIRECTLY, (columns - 1).bit_length())
        return functools.partial(kernel("direct", name, COLUMNS=wide, COVARIATES=own), (-(-columns // wide), self.people // GROUP), (_THREADS,))

    def back_directly(self, group: Group, state: People, products: Any) -> None:
        """``back`` for a few columns, in float32 from the packed words: the group needs no opening."""
        columns, own, groups = state.residuals.shape[0], state.wide, np.int32(self.people // GROUP)
        self.settle(state, 0)
        for block, start in zip(group.blocks, group.starts):
            size = block.last - block.first
            for part in block.parts:
                # The first part of the group comes again after its last one, for the move.
                records, _words, given = self._brought(part, part + 1 if part + 1 < group.blocks[-1].parts.stop else group.blocks[0].parts.start)
                self._directly("back", columns, own)((*given, state.residuals, self.sums, np.int32(records), groups, np.int32(columns), np.int32(size)))
            kernel("direct", "join_groups", COLUMNS=1, COVARIATES=own)((-(-size * columns // _THREADS),), (_THREADS,), (
                self.sums, state.totals, block.means, block.scales, np.int32(size), np.int32(columns), groups, products[..., start:], _lead(products, group.last - group.first),
            ))

    def there_directly(self, group: Group, steps: Any, state: People, again: bool = False) -> None:
        """``there`` for a few columns, in float32 from the packed words. ``again``, right after it, takes the same steps' products off at the ``moved_peaks`` and
        ``centres`` as they are now, only for the columns whose peak is not 0."""
        columns, own, records, groups = state.residuals.shape[0], state.wide, np.int32(group.last - group.first), self.people // GROUP
        pulls, image = self.pieces.view(np.float32), self.sums.view(np.int64)
        if not again:
            kernel("direct", "pull", COLUMNS=1, COVARIATES=own)((columns,), (_THREADS,), (
                steps, _lead(steps, int(records)), group.means, group.scales, records, pulls, self.moved_peaks, self.centres,
            ))
        parts = [(part, start) for block, start in zip(group.blocks, group.starts) for part in block.parts]
        for number, (part, start) in enumerate(parts):
            count, _words, given = self._brought(part, part + 1)
            self._directly("there", columns, own)((
                *given, pulls[start:], self.moved_peaks, self.centres, image, state.weights, state.owner, state.places, state.residuals, state.parts,
                np.int32(count), np.int32(groups), np.int32(columns), records, np.int32(number == 0), np.int32(number == len(parts) - 1), np.int32(again),
            ))
        self._covariates_due(state, groups)

    def settle(self, state: People, parts: int) -> None:
        """The covariates' step that is due, and the residuals as the factor of the next product in so many ``parts``, if any."""
        kernel("genotypes", "cut_people", COVARIATES=state.wide)((-(-self.people // _THREADS), state.residuals.shape[0]), (_THREADS,), (
            state.residuals, state.weights, state.owner, state.places, state.steps, state.peaks, self.pieces, np.int32(self.people), np.int32(parts),
        ))
        state.steps[...] = 0.0

    def there(self, block: CardBlock | Group, steps: Any, state: People) -> None:
        """r = r - W X d for the open block's or group's steps d [column][record], in float64."""
        self._sums_there(block, steps, state.residuals.shape[0])
        self.move(state)

    def _sums_there(self, block: CardBlock | Group, steps: Any, columns: int, cutting: int = _COARSELY) -> None:
        records = block.last - block.first
        kernel("genotypes", "cut_records", COVARIATES=1)((columns,), (_THREADS,), (
            steps, _lead(steps, records), block.means, block.scales, np.int32(records), np.int32(cutting), self.pieces,
            self.moved_peaks, self.centres,
        ))
        for first, last in self._stretches(block.dosages):
            self._product(self.pieces, columns if cutting == _BRIEFLY else 2 * columns, records, False, first, last)

    def reading(self, state: People) -> Callable[[Group], Any]:
        """X'r [column][record] of a group that is open, for residuals r that stay as they are now: they are cut once for all groups."""
        self.begin(state)
        self.settle(state, 2)
        columns = state.residuals.shape[0]
        pieces = self.pieces[: 2 * columns * self.people].copy()

        def back(group: Group) -> Any:
            products = self.cupy.empty((columns, group.last - group.first))
            self._back(group, state, pieces, products, 2)
            return products

        return back

    def move_all(self, states: Sequence[People], steps: Sequence[Callable[[Group], Any]]) -> None:
        """r = r - W (X d) without the covariates' part, for the steps d [column][record] that a state's own ``steps`` make of every open group: each
        group is opened once, however many read and move."""
        for state in states:
            self.begin(state)
        for group in self.groups:
            self.open_group(group)
            for state, own in zip(states, steps, strict=True):
                self.there(group, own(group), state)
        for state in states:
            self.settle(state, 0)

    def move(self, state: People, again: bool = False, parts: int = 2) -> None:
        """r = r - W X d for the products X d that ``sums`` holds, in the units of ``moved_peaks`` and ``centres``; ``again``, right after a move, only
        for the columns whose peak is not 0."""
        columns, (own, chunks), wide = state.residuals.shape[0], (state.share.chunks[state.share.number], state.share.chunks[-1].stop), state.parts.shape[2]
        by_people = state.parts.ravel()[: columns * chunks * wide].reshape(columns, chunks * wide)
        kernel("genotypes", "move", COVARIATES=state.wide)((columns, own.stop - own.start), (_THREADS,), (
            self.sums, self.moved_peaks, self.centres, state.weights, state.owner, state.places, state.residuals, by_people[:, own.start * wide :], np.int32(self.people),
            np.int32(chunks), np.int32(again), np.int32(parts),
        ))
        state.share.hand_round(by_people, [slice(runs.start * wide, runs.stop * wide) for runs in state.share.chunks])
        self._covariates_due(state, chunks)

    def _covariates_due(self, state: People, runs: int) -> None:
        """The covariates' step that the last move leaves due, from its sums over so many ``runs`` of people."""
        columns = state.residuals.shape[0]
        # The CUDA warp width (CUDA C++ Programming Guide, warpSize = 32).
        kernel("genotypes", "covariate_steps", COVARIATES=state.wide)((-(-columns // 32),), (32,), (
            state.parts, state.inverses, state.weighted, state.owner, np.int32(columns), np.int32(runs), state.steps, state.peaks, state.totals,
            state.curvatures,
        ))

    def peaks_of(self, state: People) -> tuple[tuple[Any, Any], Any]:
        """The largest of all people's weights [disease], and of these times each covariate's largest value [disease and covariate], and the weights' sums [disease]."""
        cupy, share, own = self.cupy, state.share, state.wide
        weights, largest = (
            share.total(values, cupy.maximum) for values in (state.weights.max(axis=1), cupy.stack([cupy.abs(covariates[:own]).max(axis=1) for covariates in state.covariates]))
        )
        return (weights, (weights[:, None] * largest).ravel()), share.sum_of_chunks(cupy, by_chunk(cupy, state.weights, cupy.ones_like(state.weights[:1])))[:, 0]

    def weights_back(self, state: People, peaks: tuple[Any, Any], records: np.int32) -> tuple[Any, Any]:
        """The open tile times each disease's weights [disease][record], and times these with each covariate [disease][covariate][record], summed over all people, in float64."""
        self.widen(state.wide)
        first, across = (self._weights_back(state, own, by_covariate, records) for by_covariate, own in enumerate(peaks))
        return first, across.reshape(len(first), state.wide, int(records))

    def squares(self, state: People) -> Iterator[tuple[slice, Any, Any]]:
        """Each group's records, their x'Wx without the covariates' part [record][disease], 0 where the covariates span a record, and the regressions
        [record][disease][covariate] (float32) of their columns on the covariates, both at the weights. The next group writes over them."""
        cupy, diseases, own, width = self.cupy, state.weights.shape[0], state.wide, self.tile.shape[0]
        peaks, totals = self.peaks_of(state)
        out, regressions = cupy.empty((width, diseases)), cupy.empty((width, diseases, own), dtype=np.float32)
        for group in self.groups:
            records = np.int32(group.last - group.first)
            self.open_group(group)
            (first, across), second = self.weights_back(state, peaks, records), 0.0
            for what in (_SQUARES, _SQUARES_LOW) if group.dosages else (_SQUARES,):
                self.open_group(group, what)
                second = second + self._weights_back(state, peaks[0], False, records)
            kernel("genotypes", "square_up", COVARIATES=own)((-(-records // _THREADS), diseases), (_THREADS,), (
                first, second, across, state.weighted, state.inverses, totals, group.means, group.scales, records, np.int32(diseases), out, regressions,
            ))
            yield slice(group.first, group.last), out[: int(records)], regressions[: int(records)]

    def powers(self, state: People, columns: Any) -> Iterator[Any]:
        """Each group's sums over all people of its records' values in the tile, to the power 1 to 4, times each of the ``columns`` [.][person] in float32: [power][column][record] in float64. The higher
        powers of dosages are rounded to float16."""
        peaks = state.share.total(self.cupy.abs(columns).max(axis=1), self.cupy.maximum)
        for group in self.groups:
            records, found = np.int32(group.last - group.first), []
            for parts in ((_VALUES,), (_SQUARES, _SQUARES_LOW) if group.dosages else (_SQUARES,), (_CUBES,), (_FOURTHS,)):
                sums = 0.0
                for what in parts:
                    self.open_group(group, what)
                    sums = sums + self._weights_back(state, peaks, False, records, columns)
                found.append(sums)
            yield self.cupy.stack(found)

    def _weights_back(self, state: People, peaks: Any, by_covariate: bool, records: np.int32, columns_of: Any = None) -> Any:
        """The open tile times the weights' columns [disease], or [disease][covariate] in one part, or times ``columns_of`` [column][person] in place of the weights, summed over all people
        [column][record], in float64."""
        parts, found = 1 if by_covariate else 2, self.cupy.zeros((peaks.size, int(records)))
        held = 2 * self.columns // parts
        for start in range(0, peaks.size, held):
            columns = min(held, peaks.size - start)
            kernel("genotypes", "cut_weights", COVARIATES=state.wide)((-(-self.people // _THREADS), columns), (_THREADS,), (
                state.weights if columns_of is None else columns_of, state.places, peaks, np.int32(start), np.int32(by_covariate), np.int32(self.people), self.pieces,
            ))
            self._add_back(self.pieces, columns, parts, int(records), True, found[start : start + columns])
        return state.share.total(found) * (peaks.astype(np.float64)[:, None] / _PEAK)

    def spread(self, state: People, laws: Callable[[slice], tuple[Any, Any]]) -> Any:
        """The variance of each person's linear predictor [disease][person], in float64, from the effects and the covariates' coefficients: ``laws`` gives
        some records' variances [record][disease] and their regressions as ``squares`` found them at the same weights."""
        cupy, diseases, own = self.cupy, state.weights.shape[0], state.wide
        self.widen(own)
        steps, people, launches = cupy.empty(2 * self.columns * self.tile.shape[0]), np.int32(self.people), -(-self.people // _THREADS)
        out, moments = cupy.zeros((diseases, self.people)), state.inverses.copy()
        for group in self.groups:
            records = group.last - group.first
            variance, regressions = laws(slice(group.first, group.last))
            kernel("spread", "moments", COVARIATES=own)((diseases,), (_THREADS,), (variance, regressions, np.int32(records), np.int32(diseases), moments))
            of_squares = ((_OF_SQUARES, 1, _FINELY),)
            for what, parts in ((_VALUES, ((_OF_MEANS, 1, _FINELY), (_OF_COVARIATES, own, _BRIEFLY))), (_SQUARES, of_squares), *(((_SQUARES_LOW, of_squares),) if group.dosages else ())):
                self.open_group(group, what)
                for part, wide, cutting in parts:
                    held = max(1, (2 * self.columns if cutting == _BRIEFLY else self.columns) // wide)
                    for first in range(0, diseases, held):
                        count = min(held, diseases - first)
                        kernel("spread", "spread_steps", COVARIATES=own)((-(-records // _THREADS), count), (_THREADS,), (
                            variance, regressions, group.means, group.scales, np.int32(first), np.int32(records), np.int32(diseases), np.int32(part), steps,
                        ))
                        self._sums_there(group, steps, count * wide, cutting)
                        kernel("spread", "gather", COVARIATES=own)((launches, count), (_THREADS,), (
                            self.sums, self.moved_peaks, self.centres, state.places, np.int32(first), people, np.int32(part), out,
                        ))
        kernel("spread", "spread_end", COVARIATES=own)((launches, diseases), (_THREADS,), (moments, state.places, state.weights, people, out))
        return out
