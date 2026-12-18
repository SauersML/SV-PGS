"""The correlations by which a card's chains pass a step on inside a piece (``cuda/tables.cu``): among a trait's own people, without what its covariates explain there.

Traits for which everybody counts alike go by one table, which stays on the card. One that some people lack, or whose people have weights as a yes/no trait's do, has a table of its own: in
everybody's, a record that varies most among people who hardly count would stand for another one. Such tables can take gigabytes a trait, so they are made when a piece is first drawn, and stay
in what room the card has left, or else the host, until the weights change or something else needs it: a table is sent in a fraction of the time that making it takes. Of people who all weigh the same, whichever are fewer, those who count or those who don't, are gone over, and in the second case everybody's sums less theirs are the trait's."""
from __future__ import annotations

import weakref
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, NamedTuple

import numpy as np

from sv_pgs.card_genotypes import CardGenotypes, Group, People
from sv_pgs.card_shares import CHUNK
from sv_pgs.cuda import kernel
from sv_pgs.memory_broker import HOST, current_broker, device_pool, to_host
from sv_pgs.piece_sweeps import _UNIT
from sv_pgs.visits import LINKED

# A launch's threads: eight warps of 32, as everywhere; no result depends on it.
_THREADS = 256
WORD = np.iinfo(np.uint32).bits
"""A record's partners for a trade are bits, so many to a word."""


class _Few(NamedTuple):
    """The people of this card that a trait's sums are made of, by their places, where each ``CHUNK`` of all people begins and ends among them, and the roots of their weights if these differ."""

    lacking: bool
    """They are those who don't count."""
    places: Any
    borders: list[int]
    roots: Any


@dataclass(eq=False)
class Table:
    """Of the pieces of a group that this card draws: a trait's ``correlations`` [piece][width][width], in units of 1 / 32767, and ``links`` [piece][width][width / ``WORD``]. On the card, or kept on the host."""

    correlations: Any
    links: Any


class Tables:
    """The tables of some ``traits`` of a ``state``, whose weights are 1 at most, on ``genotypes`` in pieces of at most ``width`` records. The roots of the weights are
    float16 numbers, as ``LogOdds`` makes them and as those of 1 and 0 are: so a product of two records' values, each times the root, is one by the weights that the reads take."""

    def __init__(self, genotypes: CardGenotypes, state: People, traits: Sequence[int], width: int) -> None:
        cupy, share, state = genotypes.cupy, state.share, state.only(genotypes.cupy, traits)
        roots = cupy.sqrt(state.weights).astype(cupy.float16)
        uneven = to_host(share.total(cupy.count_nonzero(roots * (1.0 - roots), axis=1))) > 0
        self._genotypes, self._state, self._width = genotypes, state, width
        self._peaks, totals = genotypes.peaks_of(state)
        self._totals = to_host(totals)
        counted, chunks = to_host(state.weights[:, : len(share.people)]) > 0.0, np.arange(0, len(share.people) + CHUNK, CHUNK)
        self._few = []
        for own, count, differ, root in zip(counted, self._totals, uneven, roots, strict=True):
            lacking = bool(not differ and 2 * count > share.everybody)
            places = np.flatnonzero(own != lacking)
            on_card = cupy.asarray(places, dtype=np.int32)
            self._few.append(_Few(lacking, on_card, np.searchsorted(places, chunks).tolist(), root[on_card] if differ else None))
        values, vectors = np.linalg.eigh(state.grams)
        kept = values > share.everybody * np.finfo(np.float64).eps * values[:, -1:]
        self._roots = cupy.asarray(np.ascontiguousarray(vectors * (kept / np.sqrt(np.where(kept, values, 1.0)))[:, None]))
        self._chunks = np.minimum(chunks, genotypes.people).tolist()
        self._kept = dict[tuple[Group, int], Table]()

    def of(self, group: Group, own: slice, homes: Sequence[int], traits: Sequence[int]) -> dict[int, Table]:
        """Each of the ``traits``' ``Table`` for a ``group`` that is open, as ``make`` takes it, made now where it isn't kept any more. All cards make one together, so one that is lost
        on any of them is made again on all."""
        cupy, share = self._genotypes.cupy, self._state.share
        kept = {trait: self._kept.get((group, trait)) for trait in traits}
        lost = np.array([table is None for table in kept.values()], dtype=np.int32)
        if share.count > 1:
            lost = to_host(share.total(cupy.asarray(lost)))
        missing = [trait for trait, cards in zip(traits, lost, strict=True) if cards]
        found = {trait: Table(cupy.asarray(table.correlations), cupy.asarray(table.links)) for trait, table in kept.items() if trait not in missing}
        if missing:
            shape = own.stop - own.start, self._width
            found |= {trait: Table(cupy.empty((*shape, self._width), dtype=np.int16), cupy.empty((*shape, self._width // WORD), dtype=np.uint32)) for trait in missing}
            self.make(group, own, homes, missing, [found[trait].correlations for trait in missing], [found[trait].links for trait in missing])
            for trait in missing:
                self._keep((group, trait), found[trait])
        return found

    def _keep(self, place: tuple[Group, int], table: Table) -> None:
        """``table`` stays on the card if the ledger has room for it beside everything there, or else on the host, until the ledger wants the room back."""
        broker, itself = current_broker(), weakref.ref(self)  # the ledger must not hold tables that nobody else does

        def leave() -> None:
            if (tables := itself()) is not None:
                tables._kept.pop(place, None)

        self._kept.pop(place, None)
        if broker is None:
            return
        size, card = table.correlations.nbytes + table.links.nbytes, device_pool(int(self._genotypes.cupy.cuda.runtime.getDevice()))
        for pool in (card, HOST):
            lease = broker.admit(pool, size, "the correlations among a trait's own people", leave, allocated=pool == card)
            if lease is not None:
                self._kept[place] = kept = table if pool == card else Table(to_host(table.correlations), to_host(table.links))
                lease.release_with(kept)
                if not lease.live:  # another card's thread took the room before the table was in it
                    leave()
                return

    def make(self, group: Group, own: slice, homes: Sequence[int], traits: Sequence[int], tables: Sequence[Any], links: Sequence[Any]) -> None:
        """The ``traits``' ``tables`` [trait][piece][width][width], in units of 1 / 32767, and ``links`` [trait][piece][width][width / ``WORD``], of the pieces ``own``
        of a ``group`` that is open. The card ``homes`` [piece] draws each piece, and has the sums over all people."""
        genotypes, state, share, wide = self._genotypes, self._state, self._state.share, self._state.wide
        size, launch = np.int32(group.last - group.first), lambda name: kernel("tables", name, WIDTH=self._width, COVARIATES=wide)
        first, across = genotypes.weights_back(state, self._peaks, size)
        loads, per_root, linked = genotypes.cupy.empty((self._width, wide)), genotypes.cupy.empty(self._width), np.int32(int(LINKED / _UNIT))
        for number, (start, stop, home) in enumerate(zip(group.starts[:-1], group.starts[1:], homes, strict=True)):
            here, records, everybody = slice(start, stop), np.int32(stop - start), None
            if any(self._few[trait].lacking for trait in traits):
                everybody = share.total_on(home, genotypes.products_among(here, None, self._chunks, group.dosages))
            for place, trait in enumerate(traits):
                few = self._few[trait]
                products = share.total_on(home, genotypes.products_among(here, few.places, few.borders, group.dosages, few.roots))
                if share.number != home:
                    continue
                sums = products, everybody if few.lacking else np.uint64(0), first[trait, start:]
                launch("load")((-(-int(records) // _THREADS),), (_THREADS,), (
                    *sums, across[trait, :, start:], state.weighted[trait], self._roots[trait], group.means[start:], self._totals[trait], records, size, loads, per_root,
                ))
                launch("correlate")((self._width,), (_THREADS,), (
                    *sums, group.means[start:], self._totals[trait], loads, per_root, records, linked, tables[place][number - own.start], links[place][number - own.start],
                ))


def tables_bytes(people: int, records: int, pieces: int, width: int, covariates: int, traits: int) -> int:
    """The bytes of ``Tables``, of what they make and of the traits' own covariates, for so many ``traits`` that have tables of their own, with this card's ``people``, a group of ``records``,
    and so many ``pieces`` that it draws."""
    half, single, double = (np.dtype(kind).itemsize for kind in (np.float16, np.float32, np.float64))
    each = people * (half + single * (len(("weights", "places")) + covariates)) + double * records * (1 + covariates) + pieces * width**2 * (np.dtype(np.int16).itemsize + np.dtype(np.uint32).itemsize / WORD)
    return int(traits * each) + half * width * people + len(("everybody's", "the trait's")) * double * width**2 if traits else 0
