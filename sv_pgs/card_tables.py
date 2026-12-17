"""The correlations by which a card's chains pass a step on inside a piece (``cuda/tables.cu``): among a trait's own people, without what its covariates explain there.

Traits that everybody has go by one table, which stays on the card. A trait that some people lack has one of its own: in everybody's, a record that varies most among the people it lacks would
stand for another one. Such tables would take gigabytes a trait, so they are made when a piece is drawn and are gone after it. Whichever are fewer, those who count or those who don't, are gone
over, and in the second case everybody's sums less theirs are the trait's."""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any, NamedTuple

import numpy as np

from sv_pgs.card_genotypes import CardGenotypes, Group, People
from sv_pgs.card_shares import CHUNK
from sv_pgs.cuda import kernel
from sv_pgs.memory_broker import to_host
from sv_pgs.piece_chains import LINKED
from sv_pgs.piece_sweeps import _UNIT

_THREADS = 256
WORD = np.iinfo(np.uint32).bits
"""A record's partners for a trade are bits, so many to a word."""


class _Few(NamedTuple):
    """The people of this card that a trait's sums are made of, by their places, and where each ``CHUNK`` of all people begins and ends among them."""

    lacking: bool
    """They are those who don't count."""
    places: Any
    borders: list[int]


class Tables:
    """The tables of the traits of a ``state``, whose weights are all 1 or 0, on ``genotypes`` in pieces of at most ``width`` records."""

    def __init__(self, genotypes: CardGenotypes, state: People, width: int) -> None:
        cupy, share = genotypes.cupy, state.share
        self._genotypes, self._state, self._width = genotypes, state, width
        self._peaks, totals = genotypes.peaks_of(state)
        self._totals = to_host(totals)
        counted, chunks = to_host(state.weights[:, : len(share.people)]) > 0.0, np.arange(0, len(share.people) + CHUNK, CHUNK)
        self._few = []
        for own, count in zip(counted, self._totals, strict=True):
            lacking = bool(2 * count > share.everybody)
            places = np.flatnonzero(own != lacking)
            self._few.append(_Few(lacking, cupy.asarray(places, dtype=np.int32), np.searchsorted(places, chunks).tolist()))
        values, vectors = np.linalg.eigh(state.grams)
        kept = values > share.everybody * np.finfo(np.float64).eps * values[:, -1:]
        self._roots = cupy.asarray(np.ascontiguousarray(vectors * (kept / np.sqrt(np.where(kept, values, 1.0)))[:, None]))
        self._chunks = np.minimum(chunks, genotypes.people).tolist()

    def make(self, group: Group, own: slice, homes: Sequence[int], traits: Sequence[int], tables: Any, links: Any) -> None:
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
                products = share.total_on(home, genotypes.products_among(here, few.places, few.borders, group.dosages))
                if share.number != home:
                    continue
                sums = products, everybody if few.lacking else np.uint64(0), first[trait, start:]
                launch("load")((-(-int(records) // _THREADS),), (_THREADS,), (
                    *sums, across[trait, :, start:], state.weighted[trait], self._roots[trait], group.means[start:], self._totals[trait], records, size, loads, per_root,
                ))
                launch("correlate")((self._width,), (_THREADS,), (
                    *sums, group.means[start:], self._totals[trait], loads, per_root, records, linked, tables[place, number - own.start], links[place, number - own.start],
                ))


def tables_bytes(people: int, records: int, pieces: int, width: int, covariates: int, traits: int) -> int:
    """The bytes of ``Tables.make``, of what it makes and of the traits' own covariates, for so many ``traits`` that some people lack, with this card's ``people``, a group of ``records``,
    and so many ``pieces`` that it draws."""
    half, single, double = (np.dtype(kind).itemsize for kind in (np.float16, np.float32, np.float64))
    each = single * people * (1 + covariates) + double * records * (1 + covariates) + pieces * width**2 * (np.dtype(np.int16).itemsize + np.dtype(np.uint32).itemsize / WORD)
    return int(traits * each) + half * width * people + len(("everybody's", "the trait's")) * double * width**2 if traits else 0
