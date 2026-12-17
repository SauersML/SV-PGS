"""Mean-field sweeps of many diseases together over the genotypes on one card (``cuda/chain.cu``)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from sv_pgs.card_genotypes import CardGenotypes, People
from sv_pgs.cuda import kernel

_THREADS = 256


@dataclass
class Laws:
    """Every record's law in every disease, [record][disease] in float64, and what it depends on.

    ``squares`` is x'Wx without the covariates' part; ``classes`` [record]; ``density`` [disease][class][node] and ``node_exp`` [disease][node], a
    node's prior weight and its variance over the record's ``exp(log_scale)``, in float32; ``divergence`` (float32) is the law's part of the
    objective, KL + x'Wx variance / (2 noise)."""

    squares: Any
    log_scale: Any
    classes: Any
    density: Any
    node_exp: Any
    noise: Any
    mean: Any
    variance: Any
    shift: Any
    divergence: Any


class CardSweeps:
    """The blocks' common correlations, laid out once, and the arrays of a sweep of so many diseases (``seat``)."""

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
        self.correlations = []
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
            found = cupy.empty((width, width), dtype=np.float32)
            kernel("chain", "correlate", WIDTH=width, STRETCHES=stretches, NODES=1)((-(-width // _THREADS), width), (_THREADS,), (
                genotypes.products_of_records(block), block.means, block.scales, whiten @ cross, np.int32(own), np.float64(genotypes.counted), np.int32(records), found,
            ))
            self.correlations.append(found)
        self.seat(1)

    def seat(self, diseases: int) -> None:
        """Room for ``diseases`` in one sweep, their objectives from 0."""
        cupy, width = self.cupy, self.width
        self.genotypes.widen(diseases)
        self.products, self.steps = cupy.empty(diseases * width), cupy.empty(diseases * width)
        self.changes, self.objective, self.rises = cupy.empty(diseases), cupy.zeros(diseases), cupy.zeros(diseases, dtype=np.int32)
        self.largest = cupy.zeros((len(self.genotypes.blocks), diseases), dtype=np.float32)

    def sweep(self, state: People, laws: Laws, rounds: int, least: float) -> None:
        """One pass over every block, ``rounds`` rounds in each. A step below ``least`` of its effect's own standard deviation is not passed on
        inside its block. ``objective`` moves by the pass's exact change, and ``largest`` [block][disease] is each block's largest first step."""
        diseases, genotypes = state.residuals.shape[0], self.genotypes
        nodes, constants = laws.density.shape[2], {"WIDTH": self.width, "STRETCHES": self.stretches}
        chain, tally = kernel("chain", "chain", NODES=nodes, **constants), kernel("chain", "tally", NODES=nodes, **constants)
        for number, (block, correlation) in enumerate(zip(genotypes.blocks, self.correlations)):
            here = slice(block.first, block.last)
            genotypes.open(block)
            genotypes.back(block, state, self.products)
            chain((diseases,), (_THREADS,), (
                self.products, correlation, laws.squares[here], laws.log_scale[here], laws.classes[here], laws.density, laws.node_exp, laws.noise, laws.mean[here],
                laws.variance[here], laws.shift[here], laws.divergence[here], self.steps, self.changes, self.largest[number], np.int32(block.last - block.first),
                np.int32(diseases), np.int32(laws.density.shape[1]), np.int32(rounds), np.float32(least),
            ))
            genotypes.there(block, self.steps, state)
            tally((-(-diseases // 32),), (32,), (self.changes, state.curvatures, laws.noise, self.objective, self.rises, np.int32(diseases)))
