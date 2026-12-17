"""The posterior of many traits' effects by sampling, several chains of each side by side on one card (``cuda/draw.cu``).

A read of the genotypes draws every effect of every chain given all others, as often as wanted inside each piece. The genotypes, the tables of correlations, the effects, the residuals
and the random numbers stay on the card. A column is one chain of one trait: chains share their trait's people, covariates, squares and prior."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from sv_pgs.card_genotypes import CardGenotypes, Covariates, People, far_apart
from sv_pgs.card_sweep import CardSweeps
from sv_pgs.cuda import kernel
from sv_pgs.packed_genotypes import PackedGenotypes
from sv_pgs.piece_chains import LINKED, SUMS
from sv_pgs.piece_sweeps import _UNIT, PIECE

_THREADS = 256


class Layout:
    """The records in pieces of ``PIECE``, the first one of ``first`` records, and the pieces' correlations without what the ``covariates`` explain: traits with other
    covariates need a layout of their own. ``beside`` pieces, as far apart as they can be, are drawn at once from the same residuals: what they have in common isn't
    foreseen, so linked records must not be among them. Two records that are nearly the same mix
    well only inside one piece, so reads should take turns between layouts whose pieces end at other records."""

    def __init__(
        self, cupy: Any, people: int, packed: PackedGenotypes, means: np.ndarray, scales: np.ndarray, covariates: Covariates, columns: int,
        first: int, beside: int,
    ) -> None:
        records = int(packed.starts[-1])
        bounds = np.array([0, *range(first, records, PIECE), records])
        groups = far_apart(bounds.size - 1, beside)
        order = np.concatenate([np.arange(*bounds[number : number + 2]) for numbers in groups for number in numbers])
        self.genotypes = CardGenotypes(cupy, people, packed, means, scales, PIECE * max(map(len, groups)), columns)
        self.genotypes.arrange([np.diff(bounds)[list(numbers)] for numbers in groups], order, np.ones(records))
        self.correlations = CardSweeps(cupy, self.genotypes, PIECE, 1).correlations
        padded = covariates.among(covariates.count).shape[1]
        everyone = cupy.zeros((1, padded), dtype=np.float32)
        everyone[:, :people] = 1.0
        alike = People(cupy, [covariates], everyone, cupy.zeros((1, padded), dtype=np.float32), np.zeros(1, dtype=np.int64))
        for group, tables, (_here, found, regressions) in zip(self.genotypes.groups, self.correlations, self.genotypes.squares(alike), strict=True):
            _take_covariates_out(cupy, group.starts, tables, found[:, 0], regressions[:, 0], alike.grams[0])
        self.members = [cupy.asarray(order[group.first : group.last], dtype=np.int32) for group in self.genotypes.groups]
        self.partners = [_partners(cupy, group.starts, tables) for group, tables in zip(self.genotypes.groups, self.correlations, strict=True)]


def _take_covariates_out(cupy: Any, starts: Sequence[int], tables: Any, squares: Any, regressions: Any, gram: np.ndarray) -> None:
    """The raw correlations in ``tables`` become those of what the covariates leave of the records: their ``squares``, their ``regressions`` on the covariates and
    the covariates' own products ``gram`` say what goes. A record of which nothing is left has none."""
    values, vectors = np.linalg.eigh(gram)
    explained = regressions.astype(np.float64) @ cupy.asarray(vectors * np.sqrt(np.maximum(values, 0.0)))
    whole = cupy.sqrt(squares + cupy.sum(explained**2, axis=1))
    per_left = cupy.where(squares > 0.0, 1.0 / cupy.sqrt(cupy.where(squares > 0.0, squares, 1.0)), 0.0)
    for table, start, stop in zip(tables, starts[:-1], starts[1:], strict=True):
        here, own = slice(start, stop), table[: stop - start, : stop - start]
        left = own * whole[here, None] * whole[here] * _UNIT - explained[here] @ explained[here].T
        own[...] = cupy.rint(cupy.clip(left * per_left[here, None] * per_left[here], -1.0, 1.0) / _UNIT).astype(np.int16)


def _partners(cupy: Any, starts: Sequence[int], tables: Any) -> tuple[Any, Any]:
    """Where each record's partners for a trade begin [record of the group + 1], and all of them, as places in their piece."""
    counts, partners = [cupy.zeros(1, dtype=np.int64)], []
    for table, count in zip(tables, np.diff(starts).tolist(), strict=True):
        near = cupy.abs(table[:count, :count].astype(np.int32)) > int(LINKED / _UNIT)
        cupy.fill_diagonal(near, False)
        counts.append(near.sum(axis=1))
        partners.append(cupy.nonzero(near)[1].astype(np.int16))
    return cupy.cumsum(cupy.concatenate(counts)).astype(np.int32), cupy.concatenate(partners)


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
    """Chains over ``layouts``, which take turns, from the effects [record][column] whose residuals ``state`` holds: ``piece_chains.PieceChains`` on a card, each ``read``
    of the genotypes with ``passes`` through every piece. ``names`` [column][2] are each column's trait and chain: with the ``seed`` they alone decide its random
    numbers. ``sets`` [column]: the set of ``sums`` [``SUMS``][record][set] that it adds to. The ``prior`` may be another one between two reads."""

    def __init__(
        self, cupy: Any, layouts: Sequence[Layout], state: People, prior: Prior, effect: Any, *, names: np.ndarray, sets: np.ndarray, passes: int, seed: int,
    ) -> None:
        self.layouts, self.state, self.prior, self.effect = layouts, state, prior, effect
        self.sums = cupy.zeros((len(SUMS), effect.shape[0], int(np.max(sets)) + 1), dtype=np.float32)
        self.visits, self._reads, self._passes, self._seed = np.zeros(self.sums.shape[2], dtype=np.int64), 0, passes, seed
        self._names, self._sets, self._columns = cupy.asarray(names, dtype=np.int32), cupy.asarray(sets, dtype=np.int32), np.bincount(sets)
        longest = effect.shape[1] * max(members.size for layout in layouts for members in layout.members)
        self._products, self._steps = cupy.empty(longest), cupy.empty(longest)

    def restart(self) -> None:
        """The sums begin again: what came before was the way there."""
        self.sums[:], self.visits[:] = 0.0, 0

    def read(self) -> None:
        """Every chain's effects drawn anew, ``passes`` times, and the residuals that they leave."""
        layout, state, prior = self.layouts[self._reads % len(self.layouts)], self.state, self.prior
        genotypes, (records, columns), constants = layout.genotypes, self.effect.shape, {"WIDTH": PIECE, "NODES": prior.density.shape[2]}
        genotypes.begin(state)
        for group, members, correlation, partners in zip(genotypes.groups, layout.members, layout.correlations, layout.partners, strict=True):
            count = np.int32(members.size)
            genotypes.open_group(group)
            genotypes.back(group, state, self._products)
            kernel("draw", "draw", **constants)((columns, len(group.blocks)), (_THREADS,), (
                self._products, correlation, group.places, members, prior.squares, prior.log_scale, prior.classes, prior.density, prior.node_exp, prior.noise,
                state.owner, self._names, self._sets, *partners, self.effect, self._steps, self.sums, np.int64(records), count, np.int32(columns),
                np.int32(prior.noise.size), np.int32(prior.density.shape[1]), np.int32(self.visits.size), np.int32(self._passes),
                np.int32(self._reads * self._passes), np.uint64(self._seed),
            ))
            kernel("draw", "take", **constants)((columns,), (_THREADS,), (members, group.scales, self.effect, self._steps, count, np.int32(columns)))
            genotypes.there(group, self._steps, state)
        genotypes.settle(state, 0)
        self._reads += 1
        self.visits += self._passes * self._columns
