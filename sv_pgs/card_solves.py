"""The precision of a mean field in every direction asked for, of many diseases together on a card (``cuda/solves.cu``)."""
from __future__ import annotations

from typing import Any, NamedTuple, Sequence

import numpy as np

from sv_pgs._typing import F64Array
from sv_pgs.band_solve import InverseForm
from sv_pgs.card_genotypes import CardGenotypes, People
from sv_pgs.cuda import kernel
from sv_pgs.memory_broker import grantable
from sv_pgs.small_matrices import TILE, SmallMatrices
from sv_pgs.thin_factors import CohortDirections

_THREADS = 256
_TOGETHER = 8
_NUMBERS = 11
"""A column's numbers in ``solves.cu``, and the places of those read here."""
_VECTORS = 7
"""The vectors that a column needs only while it is solved."""
_FOUND = 4
"""What a solve tells of each column (``CardSolves._solve``)."""
_HELD = 3
"""The arrays that last from a request's first solve to its form: T, Y and T - R Y; t, x'Wx and their quotient; the weights, a residual and its pieces."""
_ROUND = 2.0**-10
"""How far a round brings a residual down: its products, in one part, are good to eleven binary digits."""
_ROUNDED = 2.0**-21
"""What a product in two parts rounds, of its size."""
_CLOSER = 0.25
"""The share of its error that a round may leave at most for another one to follow: half the residual."""
_LEFT = 5
_START = 8
_LEAST = 9
_MOST = 10


class Precision(NamedTuple):
    """A disease's R = diag(t) + X'WX / noise over the variants, X less the covariates' part, and the columns T [variant][column] of which T'R^-1 T is
    wanted, to a share ``tolerance`` of itself. ``diagonal`` is X'WX / noise's own; where t is infinite the variant takes no part."""

    weights: F64Array
    noise: float
    t: F64Array
    diagonal: F64Array
    columns: F64Array
    tolerance: float


def _wide(middles: Sequence[tuple[Sequence[int], F64Array]]) -> int:
    """The rows of a chromosome's small matrix, whole launches of threads."""
    return -(-max(middle.shape[0] for _members, middle in middles) // _THREADS) * _THREADS


def _request_bytes(chromosomes: int, wide: int, records: int, people: int, columns: int, beside: int) -> int:
    """A request's columns with what is held of them all and of the ``beside`` that are solved at a time, its precision in double and single, H of
    every chromosome in single, one of them and its inverse in double, and its people."""
    double, single = np.dtype(np.float64).itemsize, np.dtype(np.float32).itemsize
    fixed = (chromosomes * single + 2 * double) * wide**2 + records * _HELD * (double + single) + _HELD * people * single
    return fixed + (_HELD * columns + _VECTORS * beside) * records * double


def solves_bytes(directions: CohortDirections, people: int, columns: int) -> int:
    """The card's bytes of ``CardSolves`` over ``directions``, and the least that a request with so many ``columns`` takes beside it."""
    double, single = np.dtype(np.float64).itemsize, np.dtype(np.float32).itemsize
    chromosomes, wide, records = len(directions.middles), _wide(directions.middles), sum(part.shape[0] for part in directions.loadings)
    shared = chromosomes * wide**2 * double + (sum(part.size for part in directions.loadings) + records) * single
    return shared + _request_bytes(chromosomes, wide, records, people, columns, 1)


class CardSolves:
    """Forms T'R^-1 T of many diseases for the genotypes of one card (``each``).

    ``loadings`` and ``middles`` are ``thin_factors.CohortDirections``': what prepares every disease's solves is laid out once."""

    def __init__(
        self, cupy: Any, genotypes: CardGenotypes, covariates: Any, loadings: Sequence[np.ndarray], middles: Sequence[tuple[Sequence[int], F64Array]],
    ) -> None:
        self.cupy, self.genotypes, self.covariates = cupy, genotypes, covariates
        order = [block for members, _middle in middles for block in members]
        if order != list(range(len(loadings))):
            raise ValueError("the chromosomes' blocks have to follow each other")
        widths = [part.shape[1] for part in loadings]
        self.starts, self.offsets = np.cumsum([0, *(part.shape[0] for part in loadings)]), np.cumsum([0, *widths])
        self.members = [range(members[0], members[-1] + 1) for members, _middle in middles]
        self.wide = _wide(middles)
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
        # A variant of infinite t is 0 in every solution.
        self.state, self.precision, self.noise = state, cupy.where(cupy.isfinite(precision), precision, 0.0), noise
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

    def each(self, wanted: Sequence[Precision]) -> list[InverseForm | np.linalg.LinAlgError]:
        """The form of each request, or why it has none, as many side by side as the ledger has room for beside the genotypes."""
        cupy, people, found = self.cupy, self.genotypes.people, []
        able = [bool(np.all(np.abs(own.t) + own.diagonal > 0.0)) for own in wanted]
        if not all(able):
            others = iter(self.each([own for own, good in zip(wanted, able) if good]))
            return [next(others) if good else np.linalg.LinAlgError("the precision's diagonal is not positive: it has no preparation") for good in able]
        widths = [own.columns.shape[1] for own in wanted]
        ends = np.cumsum([_request_bytes(len(self.members), self.wide, int(self.starts[-1]), people, width, width) for width in widths])
        while len(found) < len(wanted):
            before = int(ends[len(found) - 1]) if found else 0
            room = grantable(cupy, int(ends[-1]) - before, evicting=False)
            found += self._side_by_side(wanted[len(found) : max(len(found) + 1, int(np.searchsorted(ends, before + room, side="right")))])
        return found

    def _side_by_side(self, wanted: Sequence[Precision]) -> list[InverseForm | np.linalg.LinAlgError]:
        cupy = self.cupy
        weights = cupy.zeros((len(wanted), self.genotypes.people), dtype=np.float32)
        for own, mine in zip(wanted, weights):
            mine[: own.weights.size] = cupy.asarray(own.weights, dtype=np.float32)
        noise, owner = np.array([own.noise for own in wanted]), np.repeat(np.arange(len(wanted)), [own.columns.shape[1] for own in wanted])
        t, diagonal = (cupy.asarray(np.column_stack(values)) for values in ([own.t for own in wanted], [own.diagonal * own.noise for own in wanted]))
        self.prepare(People(cupy, self.covariates, weights, cupy.zeros_like(weights), np.arange(len(wanted))), t, diagonal, cupy.asarray(noise))
        right, start = cupy.empty((owner.size, int(self.starts[-1]))), 0
        for own in wanted:
            start, first = start + own.columns.shape[1], start
            right[first:start] = cupy.asarray(own.columns).T
        return self.forms(right, owner, np.array([own.tolerance for own in wanted]))

    def forms(self, right: Any, owner: np.ndarray, tolerance: F64Array) -> list[InverseForm | np.linalg.LinAlgError]:
        """T'R^-1 T of every disease of ``prepare``, whose columns T ``right`` [column][record] holds one after the other, by ``owner`` [column]. The form is
        T'Y + Y'(T - R Y), whose error is E'R E for solutions Y with error E and, since T - R Y comes from a product of its own in two parts, what that one
        rounds of Y'X'WX Y: r and d are whole numbers of 2^-21 of their largest there. A column
        ends where that is below its disease's ``tolerance`` of the column's own entry, or where another round brings it no closer.

        As many columns are solved at a time as the ledger has room for beside the genotypes. That moves a column's result by rounding alone, within its error."""
        cupy, columns = self.cupy, right.shape[0]
        solution, residual, numbers = cupy.zeros(right.shape), right.copy(), np.empty((columns, _FOUND))
        each = _VECTORS * right.shape[1] * right.itemsize
        held = max(1, grantable(cupy, columns * each, evicting=False) // each)
        for start in range(0, columns, held):
            here = slice(start, start + held)
            numbers[here] = self._solve(right[here], owner[here], tolerance[owner[here]], solution[here], residual[here])
        found: list[InverseForm | np.linalg.LinAlgError] = []
        for disease in range(int(self.root.shape[0])):
            part = slice(*np.searchsorted(owner, (disease, disease + 1)).tolist())
            count, (starts, least, most, products) = part.stop - part.start, numbers[part].T
            if not np.all(np.isfinite(starts)):
                found.append(np.linalg.LinAlgError("the curvature's columns or their preparation are not finite"))
                continue
            if not np.any(starts > 0.0):
                found.append(InverseForm(np.zeros((count, count)), 0.0, 0, 0, 0))
                continue
            left = cupy.empty(residual[part].shape)
            self._apply(cupy.full(count, disease, dtype=np.int32), cupy.arange(count, dtype=np.int32), residual[part], left)
            form, remains = ((one @ other.T).get() for one, other in ((right[part], solution[part]), (residual[part], left)))
            form += (solution[part] @ residual[part].T).get()
            form = 0.5 * (form + form.T)
            # In units of T'M^-1 T's diagonal. |M^-1 R| is at most ``most``, so T'|R|^-1 T is at least 1 / most there: the least that an error is a share of.
            scale = np.divide(1.0, starts, out=np.zeros(count), where=starts > 0.0)
            values, axes = np.linalg.eigh(scale[:, None] * form * scale)
            turned = (scale[:, None] * axes) / np.sqrt(np.maximum(np.abs(values), 1.0 / most.max()))
            left[...] = right[part] - residual[part] - self.precision[:, disease] * solution[part]
            rounded = _ROUNDED * (solution[part] @ left.T).get()
            error = float(np.linalg.norm(turned.T @ remains @ turned, 2) / least[starts > 0.0].min() + np.linalg.norm(turned.T @ rounded @ turned, 2))
            seen = np.abs(values) > np.finfo(np.float32).eps * np.abs(values).max()
            found.append(InverseForm(form, error, int(np.count_nonzero(seen)), int(products.max()), int(np.count_nonzero(values[seen] < 0.0))))
        return found

    def _solve(self, right: Any, owner: np.ndarray, tolerance: F64Array, solution: Any, residual: Any) -> F64Array:
        """Y and T - R Y for the columns T ``right``, into ``solution`` from 0 and ``residual`` from T, in rounds of minimal residuals, each for what the one
        before left. Of each column |T| in M^-1's metric, the least and the largest eigenvalue of M^-1 R that it met, and its products."""
        cupy, (columns, records) = self.cupy, right.shape
        count, diseases = np.int32(records), np.int32(self.root.shape[0])
        owners = cupy.asarray(owner, dtype=np.int32)
        newer, older, last, oldest, z, directions, images = (cupy.empty(right.shape) for _ in range(_VECTORS))
        numbers, products = cupy.empty((columns, _NUMBERS)), np.zeros(columns)
        begun, errors, least, most = np.zeros(columns), np.full(columns, np.inf), np.full(columns, np.inf), np.zeros(columns)
        working = np.arange(columns)
        while working.size:
            places = cupy.asarray(working, dtype=np.int32)
            newer[...] = residual
            for vectors in (older, last, oldest):
                vectors[...] = 0.0
            self._apply(owners, places, newer, z)
            self._launch("begin", (int(working.size),), newer, z, places, numbers, count)
            starts = numbers.get()[:, _START]
            if not products.any():
                begun = starts.copy()
                working = working[starts > 0.0]  # false, too, where a column is not finite
            else:
                reached = starts[working] ** 2 * most[working] / (least[working] * begun[working] ** 2)
                closer = reached < _CLOSER * errors[working]
                errors[working] = reached
                working = working[closer & (reached > tolerance[working])]
            at_work, lefts = working, []
            while at_work.size:
                places, grid = cupy.asarray(at_work, dtype=np.int32), (int(at_work.size),)
                self._launch("direct", grid, z, numbers, places, directions, count)
                self.genotypes.images(self.state, owner[at_work], directions[: at_work.size], images[: at_work.size], 1)
                self._launch("lanczos", grid, images, directions, self.precision, self.noise, owners, places, newer, older, numbers, count, diseases)
                newer, older = older, newer
                self._apply(owners, places, newer, z)
                self._launch("advance", grid, directions, newer, z, places, last, oldest, solution, numbers, count)
                last, oldest = oldest, last
                products[at_work] += 1
                own = numbers.get()
                lefts.append(own[:, _LEFT])
                left = own[at_work, _LEFT]
                least[at_work], most[at_work] = np.minimum(least[at_work], own[at_work, _LEAST]), np.maximum(most[at_work], own[at_work, _MOST])
                goes_on = (left > _ROUND * starts[at_work]) & (left**2 * most[at_work] > 0.5 * tolerance[at_work] * least[at_work] * begun[at_work] ** 2)
                # One product can leave a residual as it is where R has negative directions, two only where nothing more is to be had.
                if len(lefts) > 2:
                    goes_on &= left < (1.0 - np.finfo(np.float32).eps) * lefts[-3][at_work]
                at_work = at_work[goes_on]
            if working.size:
                places = cupy.asarray(working, dtype=np.int32)
                directions[: working.size] = solution[places]
                self.genotypes.images(self.state, owner[working], directions[: working.size], images[: working.size])
                self._launch("remain", (int(working.size),), right, solution, images, self.precision, self.noise, owners, places, residual, count, diseases)
                products[working] += 1
        return np.column_stack([begun, least, most, products])
