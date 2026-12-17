"""``learn_law``'s laws on a card, those of many traits and starts at once (``cuda/law.cu``): from their numbers to what ``CardSampler`` draws from, and from its draws to
the slopes that ``learn_law.Update`` takes. What has an entry for each record stays on the card; numbers go there and slopes by stretch come back."""
from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np

from benchmarks.averages import learn_law
from sv_pgs.card_sampler import Prior
from sv_pgs.cuda import kernel
from sv_pgs.memory_broker import to_host
from sv_pgs.piece_chains import SUMS

NUMBERS, _THREADS = len(learn_law.TRAIT), 256


class CardLaws:
    """The laws of ``base`` and ``squares`` [record][law], both on the card in float32: what of each record's log variance is not learned, per standard deviation of what the covariates
    leave, and its x'Wx. ``columns`` [record][column] are the annotations, on the host.

    ``groups``: the pieces that the sampler draws at once, by their numbers along the genome, ``members`` their records on the card, one piece after the other, and ``lengths`` how many
    each piece has. ``owner`` [chain] is each chain's law and ``sets`` [chain] its half of that law's chains, 2 law or 2 law + 1. ``parts`` as ``learn_law.slopes_of`` takes it."""

    def __init__(
        self, cupy: Any, columns: np.ndarray, base: Any, squares: Any, groups: Sequence[Sequence[int]], members: Sequence[Any], lengths: np.ndarray, owner: np.ndarray, sets: np.ndarray,
        passes: int, parts: int,
    ) -> None:
        self._cupy, self._base, self._squares, self._members, self._passes = cupy, base, squares, members, passes
        self._values = cupy.asarray(np.ascontiguousarray(columns), dtype=np.float32)
        self._acting, self._log_scale = cupy.empty_like(base), cupy.empty_like(base)
        self._classes = cupy.zeros(base.shape[0], dtype=np.int32)
        self._owner, self._chains = cupy.asarray(owner, dtype=np.int32), owner.size
        self._first = cupy.asarray(np.searchsorted(sets, np.arange(sets[-1] + 2)), dtype=np.int32)
        borders = [learn_law.borders_of(int(length), parts) for length in lengths]
        self._counts = [own.size - 1 for own in borders]
        self._groups = []
        for numbers in groups:
            starts = np.cumsum([0, *lengths[list(numbers)]])
            within = [start + np.pad(borders[number], (0, parts + 1 - borders[number].size), mode="edge") for start, number in zip(starts, numbers)]
            self._groups.append((len(numbers), cupy.asarray(np.stack(within), dtype=np.int32), cupy.asarray(list(numbers), dtype=np.int32)))
        self._sums = cupy.zeros((2 * base.shape[1], lengths.size, parts, NUMBERS + 2 * columns.shape[1]), dtype=np.float32)
        self._constants = {"LAWS": len(SUMS), "NUMBERS": NUMBERS, "COLUMNS": columns.shape[1], "PARTS": parts}

    def at(self, numbers: np.ndarray) -> Prior:
        """What the sampler draws from under the laws of these ``numbers`` [law][number], until the next call."""
        cupy, (records, laws) = self._cupy, self._base.shape
        kernel("law", "laws", **self._constants)((-(-records * laws // _THREADS),), (_THREADS,), (
            self._values, cupy.asarray(numbers, dtype=np.float64), self._base, self._acting, self._log_scale, np.int64(records), np.int32(laws),
        ))
        nobody = np.zeros((0, self._values.shape[1])), np.zeros(0)
        nodes = [learn_law.nodes_of(own, *nobody) for own in numbers]
        weights, variances, acts, rates, stretches = (
            cupy.asarray(np.stack(values), dtype=np.float32)
            for values in zip(*((np.exp(own.log_weight)[None], np.exp(own.log_variance), own.acts, own.rates, own.stretches) for own in nodes))
        )
        return Prior(self._squares, self._log_scale, self._classes, weights, variances, self._acting, acts, rates, stretches)

    def gather(self, group: int, laws: Any) -> None:
        """Adds up the slopes of a ``group`` from what a read's draws have left in ``laws``, under the laws of the last call of ``at``."""
        pieces, borders, stretches = self._groups[group]
        parts, terms = self._sums.shape[2:]
        kernel("law", "slopes", **self._constants)((self._sums.shape[0], pieces * parts), (terms,), (
            laws, self._members[group], borders, stretches, self._first, self._owner, self._acting, self._squares, self._values, self._sums,
            np.int32(self._members[group].size), np.int32(self._chains), np.int32(self._base.shape[1]), np.int32(self._sums.shape[1]), np.int32(self._passes),
        ))

    def slopes(self, moved: Iterable[int]) -> list[list[np.ndarray]]:
        """Of each law, [halves, parts, numbers] from each piece that ``moved``, as they were last gathered."""
        here = list(moved)
        found = to_host(self._sums[:, self._cupy.asarray(here)]).astype(np.float64)
        return [[own[:, place, : self._counts[piece]] for place, piece in enumerate(here)] for own in found.reshape(-1, 2, *found.shape[1:])]
