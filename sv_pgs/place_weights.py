"""One weight for each solution at each place of the genome.

A mean-field ascent ends in one of many solutions (``full_data_fit._mode_mixture``), and along the genome each of them can be the better
one somewhere. One weight for a whole solution puts nearly everything on the one or two with the most evidence in total. So the
posterior is averaged place by place: q = prod_b sum_c w_cb prod_(j in b) q_cj.

The places are weighed in turn along the genome, each beside the average of those before it, and the ones behind it still have the
first solution: one round of the ascent of the evidence over all weights. With d_c a solution's means less the first solution's, r the
residual y - Xp m of that average and everything in the first solution's metric and at its noise sigma^2, solution c raises the evidence at
place b by

    E_cb = r'Xp_b d_c / sigma^2 - |Xp_b d_c|^2 / (2 sigma^2) - sum_(j in b) [|xp_j|^2 (v_cj - v_0j) / (2 sigma^2) + KL_cj - KL_0j],

and w_cb is exp(E_cb) over the solutions that differ there. The places come from the data as well. The genome is read in stretches of
``STRETCH`` records, and a stretch joins the place before it where one set of weights for both reaches a higher bound on the evidence
than a set for each, whose bound loses what their moves share, sum_cc' w_cb w_c'b' (Xp_b d_c)'(Xp_b' d_c') / sigma^2.

A yes/no trait goes the same way in its first solution's metric, with its working response as y and sigma^2 = 1."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, NamedTuple

import numpy as np

from sv_pgs._typing import BoolArray, F64Array, I64Array
from sv_pgs.compiled import compiled
from sv_pgs.dual_solve import BlockWork
from sv_pgs.memory_broker import to_host
from sv_pgs.scale_mixture_ep import _components
from sv_pgs.tie_members import TieGroups

STRETCH = 512
"""The records of one stretch. On 66 solutions of one trait of 100,000 people and 100,000 records, r2 was .450 at 256, .451 at 512,
.450 at 1,024 and .450 at 2,048."""


@dataclass(frozen=True)
class Solutions:
    """One model's solutions, the first of them the reference. ``means``, ``shift`` and ``omega`` are solutions x members, and ``only``
    (solutions x orders) says which solution was found by that order of the search and by nothing else.
    ``root``, ``basis`` (Xp = X W^1/2 less its part along the basis), ``residual``, ``squares`` and ``noise`` are the reference's metric."""

    ties: TieGroups
    class_index: I64Array
    log_scale: F64Array
    log_density: F64Array
    grid: F64Array
    means: Any
    shift: Any
    omega: Any
    only: BoolArray
    root: F64Array
    basis: F64Array
    residual: F64Array
    squares: F64Array
    noise: float
    resolution: float


class PlaceWeights(NamedTuple):
    """``weights`` (solutions x places) and each member's ``place``; the average's ``variance`` within a solution (members); its ``move``
    Xp (m - m_0) and the variance ``spread`` of Xp beta between the solutions (samples); and ``error``, the squared length of
    Xp times the error of the average that comes from which orders were tried: their jackknife, NaN for fewer than two."""

    weights: F64Array
    place: I64Array
    variance: F64Array
    move: F64Array
    spread: F64Array
    error: float


@compiled(nogil=True)
def _weigh(evidence, squares, held, resolution, weights):
    """``weights`` of the ``held`` solutions at one place, and the log of the sum they share: exp(evidence), one of each set within
    ``resolution`` of each other (``squares``: the moves' products) taking the place of all, the one with the most evidence."""
    weights[:] = 0.0
    kept = np.empty(evidence.shape[0], dtype=np.int64)
    count = 0
    for one in np.argsort(-evidence, kind="mergesort"):
        apart = bool(held[one])
        for index in range(count):
            other = kept[index]
            apart = apart and squares[one, one] + squares[other, other] - 2.0 * squares[one, other] > resolution
        if apart:
            kept[count] = one
            count += 1
    top, total = evidence[kept[0]], 0.0
    for index in range(count):
        weights[kept[index]] = np.exp(evidence[kept[index]] - top)
        total += weights[kept[index]]
    weights /= total
    return top + np.log(total)


@compiled(nogil=True)
def _apart(evidence, squares, held, shared, resolution):
    """The bound of two neighbouring places with weights of their own: the highest that turns of one side after the other reach,
    to the square of ``resolution``.
    ``evidence`` and ``squares`` hold the two sides in turn, and ``shared`` the products of the first's moves with the second's."""
    first, second = np.empty(shared.shape[0]), np.empty(shared.shape[0])
    _weigh(evidence[0], squares[0], held, resolution, first)
    best = -np.inf
    while True:
        facing = first @ shared
        reached = _weigh(evidence[1] - facing, squares[1], held, resolution, second)
        for weight, value in zip(first, evidence[0]):
            if weight > 0.0:
                reached += weight * (value - np.log(weight))
        if not reached > best + resolution**2:
            return max(best, reached)
        best = reached
        _weigh(evidence[0] - shared @ second, squares[0], held, resolution, first)


@dataclass
class _Place:
    """The place that is being read: its members, their variances (solutions x members), each solution's evidence, the moves Xp d
    (samples x solutions) and their products."""

    members: list[I64Array]
    variances: list[F64Array]
    evidence: F64Array
    moves: F64Array
    squares: F64Array


@dataclass
class _Reading:
    """One model's places, up to where the genotypes have been read."""

    asked: Solutions
    array_module: Any
    current: _Place | None = None
    weights: list[F64Array] = field(default_factory=list)

    def __post_init__(self) -> None:
        asked, samples, members = self.asked, self.asked.residual.shape[0], self.asked.ties.member_count
        self.order = np.argsort(asked.ties.group, kind="stable")
        self.groups = asked.ties.group[self.order]
        self.place, self.variance = np.zeros(members, dtype=np.int64), np.zeros(members)
        self.move, self.spread, self.without = np.zeros(samples), np.zeros(samples), np.zeros((samples, asked.only.shape[1]))
        self.every = np.ones(asked.only.shape[0], dtype=np.bool_)

    def read(self, start: int, stop: int, tile: Any) -> None:
        """The records ``start`` to ``stop`` of the genome, whose standardized columns are ``tile``."""
        asked = self.asked
        members = self.order[slice(*np.searchsorted(self.groups, [start, stop]))]
        moves = asked.means[:, members] - asked.means[0, members]
        grouped = np.zeros((stop - start, moves.shape[0]))
        np.add.at(grouped, asked.ties.group[members] - start, (asked.ties.sign[members] * moves).T)
        images = asked.root[:, None] * np.asarray(to_host(tile.matmat(self.array_module.asarray(grouped))), dtype=np.float64)
        images -= asked.basis @ (asked.basis.T @ images)
        variances, divergences = self._laws(members)
        squares = images.T @ images / asked.noise
        own = divergences + variances @ asked.squares[members] / (2.0 * asked.noise)
        evidence = images.T @ asked.residual / asked.noise - 0.5 * np.diagonal(squares) - (own - own[0])
        self._add(_Place([members], [variances], evidence, images, squares))

    def _laws(self, members: I64Array) -> tuple[F64Array, F64Array]:
        """Each solution's variance of each member (solutions x members), and its divergence from the prior, summed over them."""
        asked = self.asked
        variances, divergences = np.empty((asked.only.shape[0], members.shape[0])), np.zeros(asked.only.shape[0])
        classes = asked.class_index[members]
        for solution in range(divergences.shape[0]):
            for cls in np.unique(classes):
                own = np.flatnonzero(classes == cls)
                shift, omega, mean = (np.asarray(values[solution, members[own]], dtype=np.float64) for values in (asked.shift, asked.omega, asked.means))
                terms = _components(asked.log_density[cls], asked.log_scale[members[own]], asked.grid, omega, shift)
                share, conditional = (np.asarray(to_host(values)) for values in (terms.responsibility, terms.conditional_variance))
                second = np.sum(share * (conditional + (shift[:, None] * conditional) ** 2), axis=1)
                variances[solution, own] = second - np.sum(share * shift[:, None] * conditional, axis=1) ** 2
                divergences[solution] += np.sum(shift * mean - 0.5 * omega * (mean**2 + variances[solution, own]) - np.asarray(to_host(terms.log_normalizer)))
        return variances, divergences

    def _add(self, new: _Place) -> None:
        """The next stretch joins the current place, or closes it and begins one."""
        held, resolution, weights = self.every, self.asked.resolution, np.empty(self.every.shape[0])
        new.evidence -= new.moves.T @ self.move / self.asked.noise
        if self.current is not None:
            old = self.current
            shared = old.moves.T @ new.moves / self.asked.noise
            evidence, squares = old.evidence + new.evidence - np.diagonal(shared), old.squares + new.squares + shared + shared.T
            if _weigh(evidence, squares, held, resolution, weights) > _apart(
                np.stack([old.evidence, new.evidence]), np.stack([old.squares, new.squares]), held, shared, resolution
            ):
                old.moves += new.moves
                self.current = _Place(old.members + new.members, old.variances + new.variances, evidence, old.moves, squares)
                return
            new.evidence -= self._close() @ shared
        self.current = new

    def _close(self) -> F64Array:
        """The current place's weights, now that its last stretch is read; without an order, they follow its own average of the places before."""
        place, only = self.current, self.asked.only
        assert place is not None
        weights, members = np.empty(self.every.shape[0]), np.concatenate(place.members)
        _weigh(place.evidence, place.squares, self.every, self.asked.resolution, weights)
        self.place[members] = len(self.weights)
        self.variance[members] = weights @ np.concatenate(place.variances, axis=1)
        self.weights.append(weights)
        fewer, beside = np.empty(only.shape[::-1]), place.evidence + (self.move[:, None] - self.without).T @ place.moves / self.asked.noise
        for order, own in enumerate(fewer):
            _weigh(beside[order], place.squares, ~only[:, order], self.asked.resolution, own)
        self.without += place.moves @ fewer.T
        average = place.moves @ weights
        self.move += average
        self.spread += np.maximum(place.moves**2 @ weights - average**2, 0.0)
        return weights

    def ended(self) -> PlaceWeights:
        self._close()
        orders = self.without.shape[1]
        apart = self.without - self.without.mean(axis=1, keepdims=True) if orders else self.without
        error = float(np.sum(apart**2)) * (orders - 1) / orders if orders > 1 else np.nan
        return PlaceWeights(np.stack(self.weights, axis=1), self.place, self.variance, self.move, self.spread, error)


def weigh_places(source: Any, wanted: list[Solutions]) -> BlockWork:
    """``PlaceWeights`` of each model of ``wanted``, in one read of the genotypes, a block after the other."""
    readings = [_Reading(asked, source.array_module) for asked in wanted]

    def block(start: int, stop: int, tile: Any, _shared: dict, _rows: dict) -> None:
        for first in range(start, stop, STRETCH):
            last = min(first + STRETCH, stop)
            part = tile.part(first - start, last - start)
            for reading in readings:
                reading.read(first, last, part)

    return BlockWork(block=block, answers=lambda: [reading.ended() for reading in readings], in_order=True)
