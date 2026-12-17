"""Mean-field sweeps of many diseases together over the genotypes on one card (``cuda/chain.cu``)."""
from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any, Sequence

import numpy as np

from sv_pgs.card_genotypes import CardGenotypes, People
from sv_pgs.cuda import kernel

_THREADS = 256
_DIRECTLY = 12
"""The most diseases whose products are made from the packed words, without a tile (``cuda/direct.cu``): with more of them the tile's writing and reading are shared
by enough columns to be repaid."""


@dataclass
class Laws:
    """Every record's law in every disease, [record][disease] in float64, and what it depends on.

    ``turns`` (uint16) says at each place of a block which of its records the disease visits then; ``squares`` is x'Wx without the covariates' part; ``classes`` [record]; ``density`` [disease][class][node] and ``node_exp`` [disease][node], a
    node's prior weight and its variance over the record's ``exp(log_scale)``, in float32; ``divergence`` (float32) is the law's part of the
    objective, KL + x'Wx variance / (2 noise), and NaN before the record's first step;
    ``settled`` [disease] is the noise of the last sweep."""

    turns: Any
    squares: Any
    log_scale: Any
    classes: Any
    density: Any
    node_exp: Any
    noise: Any
    settled: Any
    mean: Any
    variance: Any
    shift: Any
    divergence: Any

    def __post_init__(self) -> None:
        # The kernels go by addresses: in another order they would read another prior and end at another solution without a word.
        for field in fields(self):
            if not getattr(self, field.name).flags.c_contiguous:
                raise ValueError(f"the laws' {field.name} isn't in C order without gaps")


class CardSweeps:
    """The blocks' common correlations, laid out once, and the arrays of a sweep of so many diseases (``seat``).

    The blocks of a group step from the same residuals, which then move once for all of them. They should lie far apart in the genome (``far_apart``): in
    20,000 people four of 1,024 records needed a tenth more passes than one, and ended in better solutions more often than in worse."""

    def __init__(self, cupy: Any, genotypes: CardGenotypes, covariates: Any, width: int, stretches: int, expected: Sequence[Any] = ()) -> None:
        """``covariates`` [covariate][person], 0 for the people past the last, each row's square summing to the number of people. ``expected`` [block]
        are the covariates' products [covariate][record] with some of a block's first records, from their codes in double: a block whose own are
        off by more than half single precision's digits ends the work, since then the kernels or the card are at fault."""
        self.cupy, self.genotypes, self.covariates, self.width, self.stretches = cupy, genotypes, covariates, width, stretches
        own = covariates.shape[0]
        plain = People(cupy, covariates, cupy.ones((1, genotypes.people), dtype=np.float32), covariates.copy(), np.zeros(own))
        plain.steps[...] = 0.0
        plain.peaks[...], plain.totals[...] = cupy.abs(covariates).max(axis=1), covariates.astype(np.float64).sum(axis=1)
        whiten = cupy.linalg.inv(cupy.linalg.cholesky(cupy.linalg.inv(plain.inverses[0])))
        self.correlations = [cupy.empty((len(group.blocks), width, width), dtype=np.float32) for group in genotypes.groups]
        every = [correlation for of_group in self.correlations for correlation in of_group]
        for number, block in enumerate(genotypes.blocks):
            records = block.last - block.first
            genotypes.open(block)
            cross = cupy.empty((own, records))
            genotypes.back(block, plain, cross)
            if expected:
                own_first = expected[number]
                # A record without variation has no products in units of its scale.
                off = float(cupy.where(cupy.isfinite(own_first), cupy.abs(cross[:, : own_first.shape[1]] - own_first), 0.0).max()) / genotypes.counted
                if not off <= np.sqrt(np.finfo(np.float32).eps):
                    raise RuntimeError(
                        f"the card's products with the genotypes of block {number} are off by {off:.3g} of their size. "
                        "Its kernels or the card are at fault: run tests/test_card_genotypes_cuda.py there"
                    )
            found = every[number]
            kernel("chain", "correlate", WIDTH=width, STRETCHES=stretches, NODES=1)((-(-width // _THREADS), width), (_THREADS,), (
                genotypes.products_of_records(block), block.means, block.scales, whiten @ cross, np.int32(own), np.float64(genotypes.counted), np.int32(records), found,
            ))
        self.seat(1)

    def seat(self, diseases: int) -> None:
        """Room for ``diseases`` in one sweep, their objectives from 0."""
        cupy, width = self.cupy, max(group.last - group.first for group in self.genotypes.groups)
        self.genotypes.widen(diseases)
        self.directly = diseases <= _DIRECTLY
        self.products, self.steps = cupy.empty(diseases * width), cupy.empty(diseases * width)
        self.sums, self.lengths, self.objective = cupy.empty(4 * diseases), cupy.empty(diseases), cupy.zeros(diseases)
        self.outcomes, self.shortened, self.rises = (cupy.zeros(diseases, dtype=np.int32) for _ in range(3))
        self.largest = cupy.zeros((len(self.genotypes.groups), diseases), dtype=np.float32)
        self.proposed, self.divergences = cupy.empty(2 * width * diseases), cupy.empty(width * diseases, dtype=np.float32)
        self.walked = cupy.empty(5 * width * diseases, dtype=np.float32)
        self.together = np.full(self.largest.shape, width, dtype=np.int32)
        """How many records of a group step together before r moves, [group][disease]: halved where no length of a disease's step was sure to help."""

    def sweep(self, state: People, laws: Laws, rounds: int, least: float) -> None:
        """One pass over every group, ``rounds`` rounds in each block. A step below ``least`` of its effect's own standard deviation is not passed on
        inside its block. ``objective`` moves by the pass's exact change, and ``largest`` [group][disease] is each group's largest step in such units."""
        for number, group in enumerate(self.genotypes.groups):
            if not self.directly:
                self.genotypes.open_group(group)
            first = np.zeros(state.residuals.shape[0], dtype=np.int32)
            while first.min() < group.last - group.first:
                last = np.minimum(first + self.together[number], group.last - group.first).astype(np.int32)
                refused = self._step(number, state, laws, first, last, rounds, least)
                self.together[number, refused] = (last - first)[refused] // 2
                first = np.where(refused, first, last)
        laws.settled[...] = laws.noise

    def _step(self, number: int, state: People, laws: Laws, first: np.ndarray, last: np.ndarray, rounds: int, least: float) -> np.ndarray:
        """The records ``first`` to ``last`` [disease] of the open group, and which diseases took no step."""
        genotypes, group, count = self.genotypes, self.genotypes.groups[number], first.size
        here, records, diseases, classes = slice(group.first, group.last), np.int32(group.last - group.first), np.int32(count), np.int32(laws.density.shape[1])
        starts, stops, constants = self.cupy.asarray(first), self.cupy.asarray(last), {"WIDTH": self.width, "STRETCHES": self.stretches, "NODES": laws.density.shape[2]}
        prior = laws.squares[here], laws.log_scale[here], laws.classes[here], laws.density, laws.node_exp, laws.noise
        held = laws.mean[here], laws.variance[here], laws.shift[here], laws.divergence[here]
        (genotypes.back_directly if self.directly else genotypes.back)(group, state, self.products)
        kernel("chain", "chain", **constants)((count, len(group.blocks)), (_THREADS,), (
            self.products, self.correlations[number], group.places, laws.turns[here], *prior, laws.mean[here], starts, stops, self.walked,
            records, diseases, classes, np.int32(rounds), np.float32(least),
        ))
        kernel("chain", "propose", **constants)((count,), (_THREADS,), (
            self.products, self.walked, group.scales, laws.squares[here], laws.noise, *held, laws.settled, starts, stops, self.proposed, self.divergences,
            self.steps, self.sums, self.largest[number], records, diseases,
        ))
        (genotypes.there_directly if self.directly else genotypes.there)(group, self.steps, state)
        warps = -(-count // 32)
        kernel("chain", "judge", **constants)((warps,), (32,), (
            self.sums, state.curvatures, laws.noise, starts, stops, self.objective, self.lengths, self.outcomes, self.shortened, self.rises, genotypes.moved_peaks,
            genotypes.centres, diseases,
        ))
        outcomes = self.outcomes.get()
        if outcomes.any():
            # Before r moves back: the move writes over the curvature of the whole step.
            kernel("chain", "shorten", **constants)((count,), (_THREADS,), (
                self.products, *prior, *held, laws.settled, starts, stops, state.curvatures, self.lengths, self.outcomes, self.steps, self.proposed,
                self.divergences, self.objective, records, diseases, classes,
            ))
            if self.directly:
                genotypes.there_directly(group, self.steps, state, again=True)
            else:
                genotypes.move(state, again=True)
        kernel("chain", "settle", **constants)((int(records), warps), (32,), (
            self.outcomes, self.lengths, self.steps, starts, stops, laws.squares[here], self.proposed, self.divergences, *held, records, diseases,
        ))
        return outcomes == 2
