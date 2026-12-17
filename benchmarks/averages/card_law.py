"""``law_learning.Starts`` on a card, for the studies' traits, yes/no ones too."""
from __future__ import annotations

import time
from collections.abc import Iterable
from typing import Any

import numpy as np

from benchmarks.averages.learn_on_genotypes import Engine
from benchmarks.averages.on_card import OnCard
from sv_pgs import effect_law
from sv_pgs.card_law import NUMBERS, CardLaws
from sv_pgs.card_sampler import Layout
from sv_pgs.cuda import kernel
from sv_pgs.memory_broker import to_host
from sv_pgs.piece_sweeps import PIECE

_THREADS = 256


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
        of_laws = ([values] * self.count for values in (columns, base - np.log(engine.left), np.ones(base.size, dtype=bool)))
        self._laws = CardLaws(self._on.cupy, *of_laws, self._layout, law, self._sets, inner)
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
