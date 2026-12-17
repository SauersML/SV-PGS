"""The posterior of many traits' effects by sampling, several chains of each side by side on one card (``cuda/draw.cu``).

A sweep reads the genotypes once and draws every effect of every chain given all others. The genotypes, the tables of correlations, the effects, the residuals
and the random numbers stay on the card. A column is one chain of one trait: chains share their trait's people, covariates, squares and prior."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from sv_pgs.card_genotypes import CardGenotypes, People, far_apart
from sv_pgs.card_sweep import CardSweeps
from sv_pgs.cuda import kernel
from sv_pgs.packed_genotypes import PackedGenotypes
from sv_pgs.piece_sweeps import PIECE

_THREADS = 256
_LAW = ("mean", "shift", "variance")
"""What is averaged of an effect's law given all others, whose shift is x'r / noise + P effect."""


class Layout:
    """The records in pieces of ``PIECE``, the first one of ``first`` records, and the pieces' correlations. ``beside`` pieces, as far apart as they can be, are drawn at
    once from the same residuals: what they have in common isn't foreseen, so linked records must not be among them. Two records that are nearly the same mix
    well only inside one piece, so sweeps should take turns between layouts whose pieces end at other records."""

    def __init__(
        self, cupy: Any, people: int, packed: PackedGenotypes, means: np.ndarray, scales: np.ndarray, columns: int, first: int, beside: int,
    ) -> None:
        records = int(packed.starts[-1])
        bounds = np.array([0, *range(first, records, PIECE), records])
        groups = far_apart(bounds.size - 1, beside)
        order = np.concatenate([np.arange(*bounds[number : number + 2]) for numbers in groups for number in numbers])
        self.genotypes = CardGenotypes(cupy, people, packed, means, scales, PIECE * max(map(len, groups)), columns)
        self.genotypes.arrange([np.diff(bounds)[list(numbers)] for numbers in groups], order, np.ones(records))
        self.correlations = CardSweeps(cupy, self.genotypes, PIECE, 1).correlations
        self.members = [cupy.asarray(order[group.first : group.last], dtype=np.int32) for group in self.genotypes.groups]


def squares(cupy: Any, layout: Layout, people: People) -> Any:
    """Every record's x'Wx without the covariates' part [record][trait]."""
    out = cupy.empty((sum(members.size for members in layout.members), people.weights.shape[0]))
    for members, (_here, found, _regressions) in zip(layout.members, layout.genotypes.squares(people), strict=True):
        out[members] = found
    return out


@dataclass(frozen=True)
class Prior:
    """Each trait's law of the effects and what its data weigh, on the card: ``squares`` and ``log_scale`` [record][trait] in float64, ``classes`` [record] in int32,
    ``density`` [trait][class][node] and ``node_exp`` [trait][node], a node's weight and its variance over ``exp(log_scale)``, in float32, ``noise`` [trait] in float64."""

    squares: Any
    log_scale: Any
    classes: Any
    density: Any
    node_exp: Any
    noise: Any


class CardSampler:
    """Chains over ``layouts``, which take turns, from the effects [record][column] whose residuals ``state`` holds. ``names`` [column][2] are each column's
    trait and chain: with the ``seed`` they alone decide its random numbers."""

    def __init__(self, cupy: Any, layouts: Sequence[Layout], state: People, prior: Prior, effect: Any, names: np.ndarray, seed: int) -> None:
        self.layouts, self.state, self.prior, self.effect, self.seed = layouts, state, prior, effect, seed
        self.sums, self.kept, self.turn = cupy.zeros((len(_LAW), *effect.shape), dtype=np.float32), 0, 0
        self._names = cupy.asarray(names, dtype=np.int32)
        longest = effect.shape[1] * max(members.size for layout in layouts for members in layout.members)
        self._products, self._steps = cupy.empty(longest), cupy.empty(longest)

    def sweep(self, number: int, keep: bool, rounds: int = 1) -> None:
        """One read of the genotypes, sweep ``number``, with ``rounds`` rounds inside each piece. ``keep``: its laws count for the averages."""
        layout, state, prior = self.layouts[number % len(self.layouts)], self.state, self.prior
        genotypes, (records, columns), constants = layout.genotypes, self.effect.shape, {"WIDTH": PIECE, "NODES": prior.density.shape[2]}
        genotypes.begin(state)
        for group, members, correlation in zip(genotypes.groups, layout.members, layout.correlations, strict=True):
            count = np.int32(members.size)
            genotypes.open_group(group)
            genotypes.back(group, state, self._products)
            kernel("draw", "draw", **constants)((columns, len(group.blocks)), (_THREADS,), (
                self._products, correlation, group.places, members, prior.squares, prior.log_scale, prior.classes, prior.density, prior.node_exp, prior.noise,
                state.owner, self._names, self.effect, self._steps, self.sums, np.int64(records), count, np.int32(columns), np.int32(prior.noise.size),
                np.int32(prior.density.shape[1]), np.int32(rounds), np.int32(self.turn), np.int32(keep), np.uint64(self.seed),
            ))
            kernel("draw", "take", **constants)((columns,), (_THREADS,), (members, group.scales, self.effect, self._steps, count, np.int32(columns)))
            genotypes.there(group, self._steps, state)
        genotypes.settle(state, 0)
        self.turn += rounds
        self.kept += rounds if keep else 0

    def averages(self) -> Any:
        """The kept laws' ``_LAW`` [.][record][column], averaged over the sweeps."""
        return self.sums / self.kept
