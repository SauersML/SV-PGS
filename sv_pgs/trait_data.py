"""One trait as its samplers read it: who counts for it, what the covariates leave of it and of every record, which records are its own, and the pieces in which its chains go over the genome.

It is made once, from the trait's likelihood on the store and Stage 0's statistics, and nothing in it changes while a law is learned (``law_learning``) and the posterior sampled (``posterior_chains``), on
the processors or on cards (``card_fits``)."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import Any

import numpy as np

from sv_pgs._typing import BoolArray, F64Array, I64Array
from sv_pgs.dual_solve import BlockWork, DualGaussian, DualModels, joined, shares
from sv_pgs.genotype_statistics import GenotypeSufficientStatistics
from sv_pgs.memory_broker import HOST, current_broker, to_host
from sv_pgs.piece_sweeps import Pieces
from sv_pgs.scale_mixture import MomentStart
from sv_pgs.tie_members import TieGroups

_RECORD_ARRAYS = ("squares", "left", "own", "the pieces' members", "their turns")
_PEOPLE_ARRAYS = ("weights", "their roots", "the projector's roots", "the target")


def trait_bytes(records: int, people: int) -> int:
    """The host's bytes that a ``Trait`` has beside its likelihood."""
    return np.dtype(np.float64).itemsize * (len(_RECORD_ARRAYS) * records + len(_PEOPLE_ARRAYS) * people)


@dataclass(frozen=True, eq=False)
class Trait:
    """One trait on a fit's genotypes, before anything is learned. All arrays over records are in the fit's own order of its members, those over people in that of its people."""

    gaussian: DualGaussian
    """The likelihood of this trait alone: where its genotypes are read, its covariates and its values. A yes/no trait's is that of its zeros and ones as a measured trait."""
    ties: TieGroups
    pieces: Pieces
    weights: F64Array
    """1 for each person who counts and 0 for the others."""
    projector: DualModels
    """What takes the covariates out among the people who count."""
    target: F64Array
    """What the covariates leave of the trait's values, 0 for people who don't count."""
    degrees: int
    """In how many directions the people who count can differ beyond the covariates."""
    squares: F64Array
    """What the covariates leave of each record's sum of squares."""
    own: BoolArray
    """Which records are the trait's own. Another one has no effect."""
    left: F64Array
    """The share of an own record's variance that the covariates leave among the trait's people, in variances of the genotypes' scale, and 1 for another. A law's variances are per standard deviation
    of that, the chains' per standard deviation of the scale."""
    noise: float
    """The noise's variance at first, as Stage 0's moments have it; 1 for a yes/no trait."""
    expected: float
    """The variance of an own record's effect on average, as these moments have it; for a yes/no trait on the log odds."""
    labels: F64Array | None
    """The zeros and ones of a yes/no trait; only those of people who count are read."""
    outside: F64Array | None
    """What is known of a yes/no trait's log odds before the fit, by person: the sum of ``published_scores``. Its effects are those beside it. A measured trait's comes off its values before Stage 0."""

    @classmethod
    def of(
        cls, gaussian: DualGaussian, statistics: GenotypeSufficientStatistics, moment: MomentStart, places: I64Array | None = None, labels: F64Array | None = None, outside: F64Array | None = None,
    ) -> Trait:
        """``gaussian``'s only trait on the records of ``statistics``. ``moment``: what Stage 0 says of its noise and its effects, for a yes/no trait on the log odds. ``places``: the trait's own records,
        all where None. One of which the covariates leave no more than rounding isn't one."""
        if gaussian.model_count != 1:
            raise ValueError(f"a trait has a likelihood of its own, and this one is of {gaussian.model_count}")
        if labels is None and outside is not None:
            raise ValueError("what is known of a measured trait before its fit comes off its values, not into its chains")
        xp, ties, people, broker = gaussian.array_module, statistics.ties, int(gaussian.training_counts[0]), current_broker()
        lease = None if broker is None else broker.reserve(HOST, trait_bytes(ties.member_count, gaussian.training.shape[0]), "what the samplers read of a trait")
        weights, values = (np.asarray(to_host(own), dtype=np.float64)[:, 0] for own in (gaussian.training, gaussian.targets))
        projector = DualModels.projectors(xp.asarray(weights[:, None]), gaussian.source.variant_count, gaussian.covariates, xp)
        degrees = people - int(np.count_nonzero(np.any(to_host(projector.covariate_factor[0]) != 0.0, axis=0)))
        if degrees <= 0:
            raise ValueError("a trait's people do not outnumber its covariates' rank")
        squares = np.asarray(to_host(gaussian.unit_squares[:, 0]), dtype=np.float64)[ties.group]
        left = squares / people
        own = left > np.finfo(np.float64).eps * people
        if places is not None:
            own &= np.isin(np.arange(own.size), places)
        trait = cls(
            gaussian=gaussian, ties=ties, pieces=Pieces(members_by_block(ties, [np.arange(block.start, block.stop) for block in statistics.blocks()])), weights=weights, projector=projector,
            target=_beyond(projector, (np.sqrt(weights) * values)[:, None]), degrees=degrees, squares=squares, own=own, left=np.where(own, left, 1.0), noise=moment.noise, expected=moment.mean_variance,
            labels=labels, outside=np.zeros(labels.size) if labels is not None and outside is None else outside,
        )
        if lease is not None:
            lease.release_with(trait)
        return trait

    @cached_property
    def root(self) -> F64Array:
        """The weights' roots."""
        return np.sqrt(self.weights)

    @property
    def people(self) -> int:
        """How many count."""
        return int(self.gaussian.training_counts[0])

    @property
    def counted(self) -> BoolArray:
        """Who counts."""
        return self.weights > 0.0

    @property
    def stretches(self) -> dict[int, I64Array]:
        """The trait's own records in each piece of the genome that has any, by the piece's number."""
        found = [rows[self.own[rows]] for rows in np.split(self.pieces.members, self.pieces.bounds[1:-1])]
        return {piece: rows for piece, rows in enumerate(found) if rows.size}

    def explained(self, effects: F64Array) -> F64Array:
        """What these ``effects`` [records] explain of the ``target`` [people]: one read of the genotypes."""
        xp = self.gaussian.array_module
        return _beyond(self.projector, xp.asarray(self._scores(effects)) * xp.asarray(self.root[:, None]))

    def covariate_coefficients(self, effects: F64Array) -> F64Array:
        """The covariates' own beside these ``effects`` [records]: one read of the genotypes."""
        xp, values = self.gaussian.array_module, np.asarray(to_host(self.gaussian.targets), dtype=np.float64)[:, 0]
        covariates = self.weights[:, None] * np.asarray(to_host(self.gaussian.covariates), dtype=np.float64)
        right = covariates.T @ values - covariates.T @ np.asarray(to_host(self._scores(effects)), dtype=np.float64)[:, 0]
        return np.asarray(to_host(self.projector.covariate_solve(xp.asarray(right[:, None]), xp.asarray([0]))), dtype=np.float64)[:, 0]

    def _scores(self, effects: F64Array) -> Any:
        """Everybody's [people, 1], where the genotypes are."""
        return genotypes_times(self.gaussian.source, self.ties.sums(self.ties.sign, np.asarray(effects, dtype=np.float64)[:, None]))


def _beyond(projector: DualModels, values: Any) -> F64Array:
    """What the covariates of ``projector``'s only trait leave of its people's ``values`` [people, 1]."""
    xp = projector.array_module
    return np.ascontiguousarray(np.asarray(to_host(projector.complement(xp.asarray(values), xp.arange(1))), dtype=np.float64)[:, 0])


def members_by_block(ties: TieGroups, blocks: Sequence[I64Array]) -> tuple[I64Array, ...]:
    """Each block's members in their order, for ``blocks`` that partition the groups."""
    block_of_group = np.full(ties.group_count, -1)  # a group in no block, which bincount refuses
    block_of_group[np.concatenate(blocks)] = np.repeat(np.arange(len(blocks)), [block.shape[0] for block in blocks])
    block = block_of_group[ties.group]
    return tuple(np.split(np.argsort(block, kind="stable"), np.cumsum(np.bincount(block, minlength=len(blocks)))[:-1]))


def genotypes_times(source: Any, values: F64Array) -> Any:
    """X v (n x r), on the caller's device, for v (groups x r): one read of the store by all its devices."""
    return source.together(genotype_products, values)


def genotype_products(source: Any, wanted: list[F64Array]) -> BlockWork:
    """The work of ``genotypes_times`` for all that are ``wanted`` in one read."""
    values = joined(np, wanted)

    def block(_start: int, _stop: int, tile: Any, _shared: dict, rows: dict, image: Any) -> None:
        tile.accumulate_matmat(rows["values"], image, 0.5 * np.finfo(np.float64).eps)

    return BlockWork(block=block, rows={"values": values}, images=(values.shape[1],), answers=lambda image: shares(image, wanted))
