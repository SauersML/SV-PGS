"""``effect_law``'s laws on a card, those of many traits and starts at once (``cuda/law.cu``): from their numbers to what ``CardSampler`` draws from, and from its draws to
the slopes that ``effect_law.Update`` takes. What has an entry for each record stays on the card; numbers go there and slopes by stretch come back."""
from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np

from sv_pgs import effect_law
from sv_pgs.card_sampler import Layout, Likelihoods, Prior
from sv_pgs.cuda import kernel
from sv_pgs.memory_broker import to_host
from sv_pgs.visits import SUMS

NUMBERS = len(effect_law.TRAIT)
# A launch's threads: eight warps of 32, as everywhere; no result depends on it.
_THREADS = 256


def _different(values: Sequence[np.ndarray]) -> tuple[list[np.ndarray], np.ndarray]:
    """The arrays without those that are the very same one again, and which of them each was."""
    kept = {id(one): one for one in values}
    places = {number: place for place, number in enumerate(kept)}
    return list(kept.values()), np.array([places[id(one)] for one in values])


class CardLaws:
    """Laws side by side. All have the same columns but the first (``effect_law.OwnColumns``), the ``others`` [record][column]. Each has its trait's ``frequencies`` [record], its ``bases`` [record], what of a
    record's log variance is not learned, per standard deviation of what the covariates leave, and the trait's ``own`` records [record]: another one has a base of ``NO_EFFECT``, and what its columns are
    changes nothing. An array that several laws share is on the card once.

    The slopes are those of the pieces of ``layout`` that this card draws, with whose groups the sampler has to read, by parts of a trait's own records there. ``owner`` [chain] is each chain's law
    and ``sets`` [chain] its half of that law's chains, 2 law or 2 law + 1. ``passes`` count in a read."""

    def __init__(
        self, cupy: Any, others: np.ndarray, frequencies: Sequence[np.ndarray], bases: Sequence[np.ndarray], own: Sequence[np.ndarray], layout: Layout, owner: np.ndarray, sets: np.ndarray,
        passes: int,
    ) -> None:
        self._cupy, self._layout, self._passes, records, self._width = cupy, layout, passes, len(others), 1 + others.shape[1]
        self._others, self._held, self._places = cupy.asarray(np.ascontiguousarray(others), dtype=np.float32), [], []
        for values in (frequencies, bases):
            arrays, which = _different(values)
            self._held.append([cupy.asarray(np.ascontiguousarray(one), dtype=np.float32) for one in arrays])  # held here, for the kernels go by the places
            self._places.append(cupy.asarray(np.array([one.data.ptr for one in self._held[-1]], dtype=np.uint64)[which]))
        self._acting, self._log_scale = (cupy.empty((records, len(own)), dtype=np.float32) for _what in range(2))
        self._classes = cupy.zeros(records, dtype=np.int32)
        self._owner, self._chains = cupy.asarray(owner, dtype=np.int32), owner.size
        self._first = cupy.asarray(np.searchsorted(sets, np.arange(sets[-1] + 2)), dtype=np.int32)
        arrays, self._which = _different(own)
        cuts, self._counts = zip(*map(self._cut, arrays))
        parts = max(borders[0].shape[1] for borders in cuts) - 1
        self._cuts = [
            (cupy.asarray(np.stack([np.pad(one, ((0, 0), (0, parts + 1 - one.shape[1])), mode="edge") for one in of_group]), dtype=np.int32), cupy.asarray(numbers[drawn], dtype=np.int32))
            for of_group, numbers, drawn in zip(zip(*cuts), map(np.array, layout.pieces), layout.own, strict=True)
        ]
        self._sums = cupy.zeros((2 * len(own), sum(map(len, layout.pieces)), parts, NUMBERS + 2 * self._width), dtype=np.float32)
        self._constants = {"LAWS": len(SUMS), "NUMBERS": NUMBERS, "COLUMNS": self._width, "PARTS": parts}

    def _cut(self, own: np.ndarray) -> tuple[list[np.ndarray], dict[int, int]]:
        """Where in each group the parts of a trait's ``own`` records begin and end [piece that this card draws][part + 1], and how many parts each piece has, by its number."""
        layout = self._layout
        within = [
            [start + np.flatnonzero(own[members[start:stop]]) for start, stop in zip(group.starts[:-1], group.starts[1:], strict=True)]
            for members, group in zip(layout.numbers, layout.genotypes.groups, strict=True)
        ]
        parts, borders, counts = effect_law.pieces_of(sum(rows.size > 0 for of_group in within for rows in of_group)), [], {}
        for numbers, drawn, of_group in zip(layout.pieces, layout.own, within, strict=True):
            found = np.zeros((len(numbers), parts + 1), dtype=np.int64)
            for number, rows, borders_here in zip(numbers, of_group, found, strict=True):
                if rows.size:
                    cuts = effect_law.borders_of(rows.size, parts)
                    counts[number] = cuts.size - 1
                    borders_here[:] = np.pad(np.append(rows, rows[-1] + 1)[cuts], (0, parts + 1 - cuts.size), mode="edge")
            borders.append(found[drawn])
        return borders, counts

    def at(self, numbers: np.ndarray, squares: Any, likelihoods: Likelihoods | None = None) -> Prior:
        """What the sampler draws from under the laws of these ``numbers`` [law][number], until the next call, and what the people say of the records: ``squares`` [record][law] and ``likelihoods``."""
        cupy, (records, laws) = self._cupy, self._acting.shape
        frequencies, bases = self._places
        kernel("law", "laws", **self._constants)((-(-records * laws // _THREADS),), (_THREADS,), (
            frequencies, self._others, cupy.asarray(numbers, dtype=np.float64), bases, self._acting, self._log_scale, np.int64(records), np.int32(laws),
        ))
        nobody = np.zeros((0, self._width)), np.zeros(0)
        nodes = [effect_law.nodes_of(own, *nobody) for own in numbers]
        weights, variances, acts, rates, stretches = (
            cupy.asarray(np.stack(values), dtype=np.float32)
            for values in zip(*((np.exp(own.log_weight)[None], np.exp(own.log_variance), own.acts, own.rates, own.stretches) for own in nodes))
        )
        return Prior(squares, self._log_scale, self._classes, weights, variances, self._acting, acts, rates, stretches, likelihoods)

    def gather(self, layout: Layout, group: int, laws: Any) -> None:
        """For ``CardSampler.read``: adds up the slopes of a ``group`` from what its draws have left in ``laws``, under the laws of the last call of ``at``."""
        if layout is not self._layout:
            raise ValueError("the slopes are laid out for the pieces of another layout")
        (borders, pieces), members, (sets, whole, parts, terms) = self._cuts[group], layout.members[group], self._sums.shape
        if not pieces.size:
            return
        kernel("law", "slopes", **self._constants)((sets, pieces.size * parts), (terms,), (
            laws, members, borders, pieces, self._first, self._owner, self._cupy.asarray(self._which, dtype=np.int32), self._acting, self._places[0], self._others, self._sums,
            np.int32(members.size), np.int32(self._chains), np.int32(self._acting.shape[1]), np.int32(pieces.size), np.int32(whole), np.int32(self._passes),
        ))

    def slopes(self, moved: Iterable[int]) -> list[list[np.ndarray]]:
        """Of each law, [halves, parts, numbers] from each piece that ``moved``, as they were last gathered: no parts from a piece without any own record of its trait, and 0 from one that another
        card draws."""
        here = list(moved)
        found = to_host(self._sums[:, self._cupy.asarray(here)]).astype(np.float64)
        return [
            [own[:, place, : self._counts[which].get(piece, 0)] for place, piece in enumerate(here)] for which, own in zip(self._which, found.reshape(-1, 2, *found.shape[1:]), strict=True)
        ]
