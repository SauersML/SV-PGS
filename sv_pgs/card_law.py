"""``effect_law``'s laws on a card, those of many traits and starts at once (``cuda/law.cu``): from their numbers to what ``CardSampler`` draws from, and from its draws to
the slopes that ``effect_law.Update`` takes. What has an entry for each record stays on the card; numbers go there and slopes by stretch come back."""
from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np

from sv_pgs import effect_law
from sv_pgs.card_sampler import Layout, Likelihoods, Prior
from sv_pgs.cuda import kernel
from sv_pgs.memory_broker import to_host
from sv_pgs.piece_chains import SUMS

NUMBERS, _THREADS = len(effect_law.TRAIT), 256


class CardLaws:
    """Laws side by side. ``columns`` [record][column] are the annotations and ``base`` [record] what of a record's log variance is not learned, per standard deviation of what the covariates leave.

    The slopes are those of the pieces of ``layout``, with whose groups the sampler has to read. ``owner`` [chain] is each chain's law and ``sets`` [chain] its half of that law's chains,
    2 law or 2 law + 1. ``passes`` count in a read, and ``parts`` is as ``effect_law.slopes_of`` takes it."""

    def __init__(
        self, cupy: Any, columns: np.ndarray, base: np.ndarray, layout: Layout, owner: np.ndarray, sets: np.ndarray, passes: int, parts: int,
    ) -> None:
        self._cupy, self._layout, self._passes = cupy, layout, passes
        self._values, self._base = cupy.asarray(np.ascontiguousarray(columns), dtype=np.float32), cupy.asarray(base, dtype=np.float32)
        self._acting, self._log_scale = (cupy.empty((base.size, owner[-1] + 1), dtype=np.float32) for _what in range(2))
        self._classes = cupy.zeros(base.size, dtype=np.int32)
        self._owner, self._chains = cupy.asarray(owner, dtype=np.int32), owner.size
        self._first = cupy.asarray(np.searchsorted(sets, np.arange(sets[-1] + 2)), dtype=np.int32)
        self._counts: dict[int, int] = {}
        self._borders = []
        for numbers, group in zip(layout.pieces, layout.genotypes.groups, strict=True):
            within = []
            for number, start, stop in zip(numbers, group.starts[:-1], group.starts[1:], strict=True):
                own = start + effect_law.borders_of(stop - start, parts)
                self._counts[number] = own.size - 1
                within.append(np.pad(own, (0, parts + 1 - own.size), mode="edge"))
            self._borders.append((cupy.asarray(np.stack(within), dtype=np.int32), cupy.asarray(list(numbers), dtype=np.int32)))
        self._sums = cupy.zeros((2 * (owner[-1] + 1), len(self._counts), parts, NUMBERS + 2 * columns.shape[1]), dtype=np.float32)
        self._constants = {"LAWS": len(SUMS), "NUMBERS": NUMBERS, "COLUMNS": columns.shape[1], "PARTS": parts}

    def at(self, numbers: np.ndarray, squares: Any, likelihoods: Likelihoods | None = None) -> Prior:
        """What the sampler draws from under the laws of these ``numbers`` [law][number], until the next call, and what the people say of the records: ``squares`` [record][law] and ``likelihoods``."""
        cupy, (records, laws) = self._cupy, self._acting.shape
        kernel("law", "laws", **self._constants)((-(-records * laws // _THREADS),), (_THREADS,), (
            self._values, cupy.asarray(numbers, dtype=np.float64), self._base, self._acting, self._log_scale, np.int64(records), np.int32(laws),
        ))
        nobody = np.zeros((0, self._values.shape[1])), np.zeros(0)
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
        (borders, stretches), members, (sets, whole, parts, terms) = self._borders[group], layout.members[group], self._sums.shape
        kernel("law", "slopes", **self._constants)((sets, stretches.size * parts), (terms,), (
            laws, members, borders, stretches, self._first, self._owner, self._acting, self._values, self._sums,
            np.int32(members.size), np.int32(self._chains), np.int32(self._acting.shape[1]), np.int32(whole), np.int32(self._passes),
        ))

    def slopes(self, moved: Iterable[int]) -> list[list[np.ndarray]]:
        """Of each law, [halves, parts, numbers] from each piece that ``moved``, as they were last gathered."""
        here = list(moved)
        found = to_host(self._sums[:, self._cupy.asarray(here)]).astype(np.float64)
        return [[own[:, place, : self._counts[piece]] for place, piece in enumerate(here)] for own in found.reshape(-1, 2, *found.shape[1:])]
