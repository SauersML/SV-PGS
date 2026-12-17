"""The precision of a mean field in every direction asked for, of many diseases together on a card (``cuda/solves.cu``)."""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from sv_pgs._typing import F64Array
from sv_pgs.card_genotypes import CardGenotypes, People
from sv_pgs.cuda import kernel
from sv_pgs.memory_broker import grantable
from sv_pgs.small_matrices import TILE, SmallMatrices

_THREADS = 256
_TOGETHER = 8
_NUMBERS = 11
"""A column's numbers in ``solves.cu``, and the places of those read here."""
_VECTORS = 7
"""The vectors that a column needs only while it is solved."""
_LEFT = 5
_START = 8
_LEAST = 9
_MOST = 10


class CardSolves:
    """Forms T'R^-1 T with R = diag(t) + X'WX / noise, X less the covariates' part, for the genotypes of one card.

    ``loadings`` and ``middles`` as ``band_solve.ThinPreparation`` takes them, with Z'Z as the middles: what prepares every disease's solves is
    laid out once."""

    def __init__(self, cupy: Any, genotypes: CardGenotypes, loadings: Sequence[np.ndarray], middles: Sequence[tuple[Sequence[int], F64Array]]) -> None:
        self.cupy, self.genotypes = cupy, genotypes
        order = [block for members, _middle in middles for block in members]
        if order != list(range(len(loadings))):
            raise ValueError("the chromosomes' blocks have to follow each other")
        widths = [part.shape[1] for part in loadings]
        self.starts, self.offsets = np.cumsum([0, *(part.shape[0] for part in loadings)]), np.cumsum([0, *widths])
        self.members = [range(members[0], members[-1] + 1) for members, _middle in middles]
        self.wide = -(-max(middle.shape[0] for _members, middle in middles) // _THREADS) * _THREADS
        held, self.middles = np.empty(int(self.starts[-1])), cupy.zeros((len(middles), self.wide, self.wide))
        for place, (members, middle) in enumerate(middles):
            # Neighbouring blocks can share directions, and a preparation needs only the leading digits of what they have in common.
            raised = middle + np.sqrt(np.finfo(np.float32).eps) * np.eye(middle.shape[0])
            self.middles[place, : middle.shape[0], : middle.shape[0]] = cupy.asarray(np.linalg.inv(raised))
            for block in members:
                own = slice(*(self.offsets[block : block + 2] - self.offsets[members[0]]))
                held[self.starts[block] : self.starts[block + 1]] = np.einsum("ij,ij->i", loadings[block] @ raised[own, own], loadings[block])
        self.held, self.loadings = cupy.asarray(held, dtype=np.float32), cupy.asarray(np.concatenate([part.ravel() for part in loadings]), dtype=np.float32)
        self.entries = np.cumsum([0, *(part.size for part in loadings)])
        self.places = (
            cupy.asarray(self.entries, dtype=np.int64), cupy.asarray(self.starts, dtype=np.int32), cupy.asarray(self.offsets, dtype=np.int32),
            cupy.asarray(np.repeat(np.arange(len(middles)), [len(members) for members in self.members]), dtype=np.int32),
            cupy.asarray([self.offsets[members[0]] for members in self.members], dtype=np.int32),
        )

    def _launch(self, name: str, grid: tuple[int, ...], *arguments: Any) -> None:
        kernel("solves", name, WIDE=self.wide)(grid, (_THREADS,), arguments)

    def prepare(self, state: People, precision: Any, squares: Any, noise: Any) -> None:
        """For the diseases of ``state``: ``precision`` t and ``squares`` x'Wx [record][disease] and ``noise`` [disease], float64 on the card."""
        cupy, (records, diseases) = self.cupy, precision.shape
        self.state, self.precision, self.noise = state, precision, noise
        level = state.weights.astype(np.float64).sum(axis=1) / self.genotypes.counted / noise
        self.root, self.inverse = (cupy.empty((diseases, records), dtype=np.float32) for _ in range(2))
        self._launch("diagonals", (-(-records // _THREADS), diseases), precision, squares / noise, self.held, level, np.int32(records), np.int32(diseases), self.root, self.inverse)
        self.small = cupy.empty((len(self.members), diseases, self.wide, self.wide), dtype=np.float32)
        batch = SmallMatrices(cupy, diseases, self.wide)
        inverses = cupy.empty_like(batch.matrices)
        for members, middle, small in zip(self.members, self.middles, self.small):
            first, last = self.offsets[members[0]], self.offsets[members[-1] + 1]
            self._launch("lay", (diseases, self.wide), middle, level, np.int32(last - first), batch.matrices)
            for block in members:
                width, start, stop = int(self.offsets[block + 1] - self.offsets[block]), np.int32(self.starts[block]), np.int32(self.starts[block + 1])
                tiles = -(-width // TILE)
                self._launch(
                    "weigh", (diseases, tiles * (tiles + 1) // 2), self.loadings[self.entries[block] :], np.int32(width), self.root, self.inverse, start, stop,
                    np.int32(records), np.int32(self.offsets[block] - first), batch.matrices,
                )
            batch.factor()
            batch.invert(inverses)
            self._launch("keep", (diseases, self.wide), inverses, small)

    def _apply(self, owner: Any, places: Any, given: Any, out: Any) -> None:
        chromosomes, columns, records, diseases = np.int32(len(self.members)), np.int32(places.size), np.int32(given.shape[1]), np.int32(self.root.shape[0])
        sums, turned = (self.cupy.zeros((places.size, len(self.members), self.wide), dtype=np.float32) for _ in range(2))
        grid = -(-places.size // _TOGETHER), self.starts.size - 1
        self._launch("gather", grid, self.loadings, *self.places, self.root, owner, places, given, sums, records, columns, chromosomes)
        self._launch("turn", (places.size, len(self.members)), self.small, sums, owner, places, turned, diseases, chromosomes)
        self._launch("scatter", grid, self.loadings, *self.places, self.root, self.inverse, owner, places, turned, given, out, records, columns, chromosomes)

    def forms(self, right: Any, owner: np.ndarray, tolerance: float) -> tuple[list[F64Array], int, F64Array]:
        """T'R^-1 T of every disease of ``prepare`` whose columns T ``right`` [column][record] holds one after the other, by ``owner`` [column], and
        the products it took, and each column's estimated error. The form is T'Y + Y'(T - R Y), whose error is E'R E for solutions Y with error
        E: a column stops where that is below ``tolerance`` of its own entry, or where products bring it no closer.

        As many columns are solved at a time as the ledger has room for beside the genotypes: no column's result depends on it."""
        cupy, columns = self.cupy, right.shape[0]
        solution, residual, errors, products = cupy.zeros(right.shape), right.copy(), np.zeros(columns), 0
        each = _VECTORS * right.shape[1] * right.itemsize
        held = max(1, grantable(cupy, columns * each, evicting=False) // each)
        for start in range(0, columns, held):
            here = slice(start, start + held)
            errors[here], taken = self._solve(right[here], owner[here], tolerance, solution[here], residual[here])
            products += taken
        forms = []
        for disease in range(int(self.root.shape[0])):
            own = np.flatnonzero(owner == disease)
            part = slice(int(own[0]), int(own[-1]) + 1) if own.size else slice(0, 0)
            form = (right[part] @ solution[part].T + solution[part] @ residual[part].T).get()
            forms.append(0.5 * (form + form.T))
        return forms, products, errors

    def _solve(self, right: Any, owner: np.ndarray, tolerance: float, solution: Any, residual: Any) -> tuple[F64Array, int]:
        """Y and T - R Y for the columns T ``right``, into ``solution`` from 0 and ``residual`` from T: the estimated errors and the products."""
        cupy, (columns, records) = self.cupy, right.shape
        count, diseases = np.int32(records), np.int32(self.root.shape[0])
        owners, everyone = cupy.asarray(owner, dtype=np.int32), cupy.arange(columns, dtype=np.int32)
        newer = right.copy()
        older, last, oldest = (cupy.zeros(right.shape) for _ in range(3))
        z, directions, images = (cupy.empty(right.shape) for _ in range(3))
        numbers, products = cupy.empty((columns, _NUMBERS)), 0
        self._apply(owners, everyone, newer, z)
        self._launch("begin", (columns,), newer, z, numbers, count)
        working, errors = np.flatnonzero(numbers[:, _START].get() > 0.0), np.zeros(columns)
        lefts: list[F64Array] = []
        while working.size:
            places, grid = cupy.asarray(working, dtype=np.int32), (int(working.size),)
            self._launch("direct", grid, z, numbers, places, directions, count)
            self.genotypes.images(self.state, owner[working], directions[: working.size], images[: working.size])
            self._launch("lanczos", grid, images, directions, self.precision, self.noise, owners, places, newer, older, numbers, count, diseases)
            newer, older = older, newer
            self._apply(owners, places, newer, z)
            self._launch("advance", grid, directions, newer, z, places, last, oldest, solution, residual, numbers, count)
            last, oldest, products = oldest, last, products + 1
            found = numbers.get()
            lefts.append(found[:, _LEFT])
            own = found[working]
            errors[working] = own[:, _LEFT] ** 2 * own[:, _MOST] / (own[:, _LEAST] * own[:, _START] ** 2)
            # One product can leave a residual as it is where R has negative directions, two only where nothing more is to be had.
            closer = products <= 2 or lefts[-1][working] < (1.0 - np.finfo(np.float32).eps) * lefts[-3][working]
            working = working[(errors[working] > tolerance) & closer]
        return errors, products
