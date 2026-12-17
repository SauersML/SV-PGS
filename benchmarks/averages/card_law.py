"""``effect_law``'s laws on a card, those of many traits and starts at once (``cuda/law.cu``): from their numbers to what ``CardSampler`` draws from, and from its draws to
the slopes that ``effect_law.Update`` takes. What has an entry for each record stays on the card; numbers go there and slopes by stretch come back.

``CardStarts`` is ``law_learning.Starts`` on a card."""
from __future__ import annotations

import time
from collections.abc import Iterable
from typing import Any

import numpy as np

from benchmarks.averages.learn_on_genotypes import Engine
from benchmarks.averages.on_card import OnCard
from sv_pgs import effect_law
from sv_pgs.card_sampler import Layout, Likelihoods, Prior
from sv_pgs.cuda import kernel
from sv_pgs.memory_broker import to_host
from sv_pgs.piece_chains import SUMS
from sv_pgs.piece_sweeps import PIECE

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


class CardStarts:
    """The chains of many laws side by side, each with the ``values`` [law][person of the fit] of its trait and the ``noise`` [law] that it begins with, with the calls of
    ``law_learning.Starts``. Its stretches are the pieces of the card's first layout, and only that one is read."""

    def __init__(
        self, engine: Engine, values: np.ndarray, noise: np.ndarray, columns: np.ndarray, base: np.ndarray, chains: int, inner: int, seed: int, beside: int,
    ) -> None:
        # As in ``learn_law.learn``, an eighth of the passes goes before those that count.
        self._on = OnCard(engine, values, chains=chains, passes=inner, beside=beside, seed=seed, before=inner // 8, numbers=NUMBERS)
        self._on.noise = noise
        self._layout, (law, chain) = self._on.layouts[0], np.divmod(np.arange(len(values) * chains), chains)
        self.count, self.seconds, self._each, self._sets = len(values), 0.0, chains, 2 * law + 2 * chain // chains
        self._group = {piece: group for group, pieces in enumerate(self._layout.pieces) for piece in pieces}
        within = {
            piece: members[start:stop]
            for pieces, members, group in zip(self._layout.pieces, self._layout.numbers, self._layout.genotypes.groups, strict=True)
            for piece, start, stop in zip(pieces, group.starts[:-1], group.starts[1:], strict=True)
        }
        self.stretches = [within[piece] for piece in range(len(within))]
        self._parts = effect_law.pieces_of(len(within))
        self._laws = CardLaws(self._on.cupy, columns, base - np.log(engine.left), self._layout, law, self._sets, inner, self._parts)
        self._passes, self._total, self._visits = inner, None, np.zeros(base.size)

    @property
    def noise(self) -> np.ndarray:
        return self._on.noise

    def turn(self) -> None:
        """The likelihoods of yes/no traits are written anew about where their chains stand."""
        began = time.perf_counter()
        self._on.turn()
        self.seconds += time.perf_counter() - began

    def rounds(self, share: int) -> list[list[int]]:
        """The pieces in ``share`` sets, or as many as there are groups that are drawn at once."""
        return [[piece for group in groups for piece in self._layout.pieces[group]] for groups in self._on.sampler.rounds(share)]

    def hold_at(self, numbers: list[np.ndarray]) -> None:
        """Each law's chains draw from the law of its ``numbers`` from now on."""
        self._on.sampler.prior = self._laws.at(np.stack(numbers), self._on.squares, self._on.likelihoods)

    def read(self, pieces: Iterable[int] | None = None, keep: bool = False) -> None:
        """The ``pieces`` move, whole groups of them, or all; then a measured trait's noise is what its chains leave. ``keep``: the effects' means in this read count for ``means``."""
        began, whole = time.perf_counter(), range(len(self.stretches)) if pieces is None else pieces
        self._on.read(sorted({self._group[piece] for piece in whole}), self._gather_and_keep if keep else self._laws.gather)
        self.seconds += time.perf_counter() - began
        if keep:
            self._visits[np.concatenate([self.stretches[piece] for piece in whole])] += 1.0

    def _gather_and_keep(self, layout: Layout, group: int, laws: Any) -> None:
        self._laws.gather(layout, group, laws)
        cupy, members = self._on.cupy, layout.members[group]
        if self._total is None:
            self._total = cupy.zeros((self._visits.size, 2 * self.count), dtype=np.float32)
        # The first of the ``SUMS`` alone, the means.
        kernel("draw", "add_up", WIDTH=PIECE, NODES=self._on.sampler.prior.density.shape[2], ACTING=1, NUMBERS=NUMBERS)((-(-members.size // _THREADS), 1), (_THREADS,), (
            laws, members, cupy.asarray(self._sets, dtype=np.int32), self._total, np.int64(self._visits.size), np.int32(members.size), np.int32(self._sets.size), np.int32(2 * self.count),
        ))

    def slopes(self, moved: Iterable[int], parts: int) -> list[list[np.ndarray]]:
        """Of each law, what ``effect_law.Update.take`` wants of the pieces that ``moved`` in the last read: [halves, ``parts``, numbers] from each."""
        if parts != self._parts:
            raise ValueError(f"the slopes were added up in {self._parts} parts a piece, not {parts}")
        return self._laws.slopes(moved)

    def means(self) -> np.ndarray:
        """The effects' means over the reads that were kept since the last call, per standard deviation [laws, halves, records]. Every record needs one."""
        found = to_host(self._total).T.reshape(self.count, 2, -1) / (self._visits * self._passes * self._each / 2).astype(np.float32)
        self._total, self._visits[:] = None, 0.0
        return found
