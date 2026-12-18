"""What the people say of many yes/no traits' records on a card (``cuda/curve.cu``): each record's ``CURVE`` in its unit, as ``yes_no_terms`` has it, from sums over the carriers alone."""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any, NamedTuple

import numpy as np

from sv_pgs.card_genotypes import CardGenotypes, Group, People
from sv_pgs.card_log_odds import LogOdds
from sv_pgs.cuda import kernel

# A launch's threads: eight warps of 32, as everywhere; no result depends on it.
_THREADS = 256
_LANES = 32
"""The traits that go through a record's carriers together, a thread of a warp each (LANES in ``cuda/curve.cu``)."""
_OF_CARRIERS = 12
"""A record's sums over its carriers, besides one for each covariate (ALONG there)."""


def _sides(covariates: int) -> tuple[int, int, int]:
    """What a person has beside the genotype, how many pairs of these there are, and the sums over the people for each pair (SIDES, PAIRS and ENTRIES in ``cuda/curve.cu``)."""
    sides = 1 + covariates
    pairs = sides * (sides + 1) // 2
    return sides, pairs, 7 + sides + pairs  # the slope and six powers of the chance come first


class _Together(NamedTuple):
    """Traits with the same covariates, at most ``_LANES``: their ``places`` among all, and on the card what ``cuda/curve.cu`` has by person and by trait."""

    places: Any
    rows: Any
    chances: Any
    pulls: Any
    forms: Any


class Curves:
    """What the ``people`` say who have the weights of the log odds that the likelihoods are written ``about``: made once for all records, when a likelihood is written anew."""

    def __init__(self, genotypes: CardGenotypes, people: People, about: LogOdds) -> None:
        cupy, count = genotypes.cupy, genotypes.people
        self._genotypes, self._people, self._together, rows = genotypes, people, [], {}
        sides, pairs, entries = _sides(people.wide)
        self._chunks = people.share.chunks[people.share.number]
        for traits in _alike(people.covariates):
            places, own = cupy.asarray(traits, dtype=np.int32), people.covariates[traits[0]]
            if id(own) not in rows:
                rows[id(own)] = cupy.empty((count, sides), dtype=np.float32)
                self._launch("stand")((-(-count // _THREADS),), (_THREADS,), (own, np.int32(count), rows[id(own)]))
            chances, pulls = cupy.empty((2, count, _LANES), dtype=np.float32)
            for values, out in ((about.chance, chances), (about.pull, pulls)):
                self._launch("turn_over")((-(-count * _LANES // _THREADS),), (_THREADS,), (values, places, np.int32(len(traits)), np.int32(count), out))
            forms, by_chunk = cupy.empty((len(traits), pairs, entries)), cupy.empty((self._chunks.stop - self._chunks.start, pairs, entries))
            for lane in range(len(traits)):
                self._launch("forms")((-(-pairs * entries // _THREADS), len(by_chunk)), (_THREADS,), (rows[id(own)], chances, pulls, np.int32(lane), np.int32(count), by_chunk))
                forms[lane] = people.share.sum_of_chunks(cupy, by_chunk)
            self._together.append(_Together(places, rows[id(own)], chances, pulls, forms))

    def tell(self, group: Group, members: Any, squares: Any, regressions: Any, effects: Any, terms: Any, first: int) -> Any:
        """Writes the curves of a ``group`` whose values are in the tile to ``terms`` [record][trait][``CURVE``], for the traits from the ``first`` on. ``squares`` [record][trait] are all records' at
        these weights, ``regressions`` the group's, and ``effects`` [record][column] those in the log odds: the mean of each trait's columns. Returns [2][trait] the farthest that any record's best
        effect is from none, in units, and the most that it wins, in nats."""
        cupy, share, traits, wide = self._genotypes.cupy, self._people.share, squares.shape[1], self._people.wide
        chains, found = np.int32(effects.shape[1] // traits), cupy.zeros((2, traits), dtype=np.float32)
        for start, stop in zip(group.starts[:-1], group.starts[1:], strict=True):
            here, records = slice(start, stop), np.int32(stop - start)
            for own in self._together:
                count = own.places.size
                carried = cupy.empty((self._chunks.stop - self._chunks.start, stop - start, _OF_CARRIERS + wide, _LANES), dtype=np.float32)
                self._launch("carriers")((-(-(stop - start) * _LANES // _THREADS), len(carried)), (_THREADS,), (
                    self._genotypes.tile[here], own.rows, own.chances, own.pulls, group.means[here], group.scales[here], regressions[here], own.places, np.int32(count), np.int32(traits), records,
                    np.int32(self._genotypes.people), carried,
                ))
                far = cupy.empty((2, stop - start, count), dtype=np.float32)
                self._launch("terms")((-(-(stop - start) // _THREADS), count), (_THREADS,), (
                    share.sum_of_chunks(cupy, carried), own.forms, self._people.inverses, squares, members[here], group.means[here], group.scales[here], group.absent[here], regressions[here], own.places,
                    effects, np.int64(effects.strides[0] // effects.itemsize), chains, terms, np.int32(first), np.int32(terms.shape[1]), far, records, np.int32(count), np.int32(traits),
                ))
                found[:, own.places] = cupy.maximum(found[:, own.places], far.max(axis=1))
        return found

    def _launch(self, name: str) -> Any:
        return kernel("curve", name, COVARIATES=self._people.wide)


def _alike(covariates: Sequence[Any]) -> list[list[int]]:
    """The traits that have the same ``covariates`` [trait], in their order and at most ``_LANES`` at a time."""
    by_set: dict[int, list[int]] = {}
    for trait, own in enumerate(covariates):
        by_set.setdefault(id(own), []).append(trait)
    return [traits[start : start + _LANES] for traits in by_set.values() for start in range(0, len(traits), _LANES)]


def curves_bytes(people: int, covariates: int, traits: int, sets: int, records: int, chunks: int) -> int:
    """The bytes of ``Curves`` for this card's ``people`` in so many ``chunks`` and ``traits`` with so many ``sets`` of covariates, and of what it makes of up to so many ``records`` at once."""
    single, double = np.dtype(np.float32).itemsize, np.dtype(np.float64).itemsize
    sides, pairs, entries = _sides(covariates)
    groups = min(traits, sets + traits // _LANES)
    by_person = single * people * (sets * sides + 2 * groups * _LANES)
    return by_person + double * pairs * entries * (traits + chunks) + 2 * single * chunks * records * (_OF_CARRIERS + covariates) * _LANES
