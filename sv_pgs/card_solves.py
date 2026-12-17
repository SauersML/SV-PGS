"""The precision of a mean field in every direction asked for, of many diseases together on a card (``cuda/solves.cu``)."""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from sv_pgs._typing import F64Array
from sv_pgs.card_genotypes import CardGenotypes, People
from sv_pgs.cuda import kernel
from sv_pgs.small_matrices import TILE, SmallMatrices

_THREADS = 256
_TOGETHER = 8
_NUMBERS, _LEFT, _START, _LEAST, _MOST = 11, 5, 8, 9, 10
"""A column's numbers in ``solves.cu``."""
_LONGEST = 1_000
"""Products after which a column that hasn't settled has no solution: its matrix is singular to the products' rounding."""


class CardSolves:
    """Forms T'R^-1 T with R = diag(t) + X'WX / noise, X less the covariates' part, for the genotypes of one card.

    ``loadings`` and ``middles`` as ``band_solve.ThinPreparation`` takes them, with Z'Z as the middles: what prepares every disease's solves is
    laid out once, with the middles' roots in the loadings."""

    def __init__(self, cupy: Any, genotypes: CardGenotypes, loadings: Sequence[np.ndarray], middles: Sequence[tuple[Sequence[int], F64Array]]) -> None:
        self.cupy, self.genotypes = cupy, genotypes
        turned = []
        for members, middle in middles:
            lengths, axes = np.linalg.eigh(middle)
            kept = lengths > lengths[-1] * lengths.size * np.finfo(np.float64).eps
            root, edges = axes[:, kept] * np.sqrt(lengths[kept]), np.cumsum([0, *(loadings[block].shape[1] for block in members)])
            turned.append(np.vstack([loadings[block] @ root[start:stop] for block, start, stop in zip(members, edges[:-1], edges[1:])]))
        self.wide = -(-max(part.shape[1] for part in turned) // TILE) * TILE
        self.starts = np.cumsum([0, *(part.shape[0] for part in turned)])
        joined = np.zeros((int(self.starts[-1]), self.wide), dtype=np.float32)
        for start, part in zip(self.starts, turned):
            joined[start : start + part.shape[0], : part.shape[1]] = part
        self.loadings, self.held, self.edges = cupy.asarray(joined), cupy.asarray((joined**2).sum(axis=1)), cupy.asarray(self.starts, dtype=np.int32)

    def _launch(self, name: str, grid: tuple[int, ...], *arguments: Any) -> None:
        kernel("solves", name, WIDE=self.wide)(grid, (_THREADS,), arguments)

    def prepare(self, state: People, precision: Any, squares: Any, noise: Any) -> None:
        """For the diseases of ``state``: ``precision`` t and ``squares`` x'Wx [record][disease] and ``noise`` [disease], float64 on the card."""
        cupy, (records, diseases) = self.cupy, precision.shape
        self.state, self.precision, self.noise = state, precision, noise
        level = state.weights.astype(np.float64).sum(axis=1) / self.genotypes.counted / noise
        self.root, self.inverse = (cupy.empty((diseases, records), dtype=np.float32) for _ in range(2))
        self._launch("diagonals", (-(-records // _THREADS), diseases), precision, squares / noise, self.held, level, np.int32(records), np.int32(diseases), self.root, self.inverse)
        self.small = cupy.empty((self.starts.size - 1, diseases, self.wide, self.wide), dtype=np.float32)
        batch, tiles, first = SmallMatrices(cupy, diseases, self.wide), self.wide // TILE, np.int32(0)
        inverses = cupy.empty_like(batch.matrices)
        for chromosome, small in enumerate(self.small):
            start, stop = (np.int32(edge) for edge in self.starts[chromosome : chromosome + 2])
            self._launch("weigh", (diseases, tiles * (tiles + 1) // 2), self.loadings, self.root, self.inverse, level, first, start, stop, np.int32(records), batch.matrices)
            batch.factor()
            batch.invert(inverses)
            self._launch("keep", (diseases, self.wide, -(-self.wide // _THREADS)), inverses, level, first, small)

    def _apply(self, owner: Any, places: Any, given: Any, out: Any) -> None:
        self._launch(
            "apply", (-(-places.size // _TOGETHER), self.starts.size - 1), self.loadings, self.small, self.root, self.inverse, owner, places, self.edges, given, out,
            np.int32(given.shape[1]), np.int32(self.root.shape[0]), np.int32(places.size),
        )

    def forms(self, right: Any, owner: np.ndarray, tolerance: float) -> tuple[list[F64Array], int]:
        """T'R^-1 T of every disease of ``prepare`` whose columns T ``right`` [column][record] holds one after the other, by ``owner`` [column], and
        the products it took. The form is T'Y + Y'(T - R Y), whose error is E'R E for solutions Y with error E: a column stops where that is
        estimated below ``tolerance`` of its own entry."""
        cupy, (columns, records) = self.cupy, right.shape
        count, diseases = np.int32(records), np.int32(self.root.shape[0])
        owners, everyone = cupy.asarray(owner, dtype=np.int32), cupy.arange(columns, dtype=np.int32)
        newer, residual = right.copy(), right.copy()
        older, last, oldest, solution = (cupy.zeros(right.shape) for _ in range(4))
        z, directions, images = (cupy.empty(right.shape) for _ in range(3))
        numbers, products = cupy.empty((columns, _NUMBERS)), 0
        self._apply(owners, everyone, newer, z)
        self._launch("begin", (columns,), newer, z, numbers, count)
        working = np.flatnonzero(numbers[:, _START].get() > 0.0)
        while working.size:
            if products == _LONGEST:
                raise np.linalg.LinAlgError("the mean-field posterior's precision is singular: its linear response has no solution")
            places, grid = cupy.asarray(working, dtype=np.int32), (int(working.size),)
            self._launch("direct", grid, z, numbers, places, directions, count)
            self.genotypes.images(self.state, owner[working], directions[: working.size], images[: working.size])
            self._launch("lanczos", grid, images, directions, self.precision, self.noise, owners, places, newer, older, numbers, count, diseases)
            newer, older = older, newer
            self._apply(owners, places, newer, z)
            self._launch("advance", grid, directions, newer, z, places, last, oldest, solution, residual, numbers, count)
            last, oldest, products = oldest, last, products + 1
            found = numbers.get()[working]
            working = working[found[:, _LEFT] ** 2 * found[:, _MOST] > tolerance * found[:, _LEAST] * found[:, _START] ** 2]
        forms = []
        for disease in range(int(diseases)):
            own = np.flatnonzero(owner == disease)
            part = slice(int(own[0]), int(own[-1]) + 1) if own.size else slice(0, 0)
            form = (right[part] @ solution[part].T + solution[part] @ residual[part].T).get()
            forms.append(0.5 * (form + form.T))
        return forms, products
