"""The fit's sweeps on one card, over wide blocks of genotypes that stay there (``card_sweep``), in place of ``device_sweep.PanelSweeps``.

Only the laws' moments are in double. The residuals are carried in single precision, in units of r = W (z - X m - C g), so whoever takes a
solve's end from here forms the exact ones once and goes on from them where that matters (``full_data_fit._FullDataMeanField._exact_sweep``). The objective is not
summed anew after each sweep but moved by each block's exact change, which is known far better than the difference of two sums.
"""
from __future__ import annotations

import contextlib
import functools
import weakref
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from sv_pgs.card_genotypes import GROUP, CardGenotypes, People, far_apart
from sv_pgs.card_solves import CardSolves, Precision
from sv_pgs.card_sweep import CardSweeps, Laws
from sv_pgs.column_space import column_space
from sv_pgs.device_plan import block_devices
from sv_pgs.device_sweep import MOMENTS, PANEL, PIECE_COLUMNS
from sv_pgs.dual_solve import BlockWork
from sv_pgs.memory_broker import to_host
from sv_pgs.thin_factors import CohortDirections

WIDTH = 1024
"""The records of a block that share one correlation. With 20,000 people, 20,000 records and eight yes/no traits, one round over such blocks took
as many passes as panels of 32 with every trait's own Grams, and ended in the same solutions."""

_BESIDE = 4
_PEOPLE_A_BLOCK = 5_000
"""The most blocks, far apart in the genome, that step from the same residuals, and how many people there have to be for each: unrelated records correlate by
chance the more, the fewer people there are. Four blocks in 20,000 people needed a tenth more passes than one."""

SINGLE = float(np.finfo(np.float32).eps)


class CardCodes:
    """The members' genotypes in one visiting order, and their blocks' correlations, for the current card. Blocks that the ledger finds no room for
    wait in the host's memory and pass over the card in every sweep."""

    def __init__(self, cupy: Any, member_blocks: Sequence[np.ndarray], group: np.ndarray, sign: np.ndarray, covariates: Any) -> None:
        """``member_blocks``, ``group`` and ``sign`` as ``device_sweep.SweepLayout`` takes them; ``covariates`` [person][covariate]."""
        self.cupy, self.member_blocks, self._group, self._sign = cupy, member_blocks, group, sign
        self._covariates = np.asarray(to_host(covariates), dtype=np.float64)
        self.people = self._covariates.shape[0]
        # Blocks that step together lie side by side: the positions follow the groups, not the genome.
        blocks = [members[first : first + WIDTH] for members in member_blocks for first in range(0, members.shape[0], WIDTH)]
        self._groups = far_apart(len(blocks), min(_BESIDE, max(1, self.people // _PEOPLE_A_BLOCK)))
        self._order = [number for group_blocks in self._groups for number in group_blocks]
        self.members = np.concatenate([blocks[number] for number in self._order])
        self._sweeps: CardSweeps | None = None
        self._solves: tuple[CohortDirections, CardSolves] | None = None

    def seated(self, source: Any, diseases: int) -> CardSweeps:
        """The sweeps over these codes, with room for ``diseases``."""
        sweeps = self._held(source)
        sweeps.seat(diseases)
        return sweeps

    def solves(self, source: Any, directions: CohortDirections) -> CardSolves:
        """The solves over these codes, prepared by ``directions``."""
        sweeps = self._held(source)
        if self._solves is None or self._solves[0] is not directions:
            self._solves = directions, CardSolves(self.cupy, sweeps.genotypes, sweeps.covariates, directions.loadings, directions.middles)
        return self._solves[1]

    def _held(self, source: Any) -> CardSweeps:
        if self._sweeps is None:
            self._sweeps = self._loaded(source)
        self._sweeps.genotypes.recall()
        return self._sweeps

    def _loaded(self, source: Any) -> CardSweeps:
        cupy, people = self.cupy, self.people
        basis = column_space(self._covariates)[0].T * np.sqrt(people)
        genotypes = CardGenotypes(cupy, people, WIDTH * max(map(len, self._groups)), 1 + basis.shape[0])
        covariates = cupy.zeros((basis.shape[0], genotypes.people), dtype=np.float32)
        exact = cupy.asarray(basis)
        covariates[:, :people] = exact
        lengths = [min(WIDTH, members.shape[0] - first) for members in self.member_blocks for first in range(0, members.shape[0], WIDTH)]
        firsts = np.empty(len(lengths), dtype=np.int64)
        firsts[self._order] = np.cumsum([0, *(lengths[number] for number in self._order)])[:-1]
        expected: list[Any] = []
        with contextlib.closing(source.blocks()) as tiles:
            for members, (start, _stop, tile) in zip(self.member_blocks, tiles, strict=True):
                for first in range(0, members.shape[0], WIDTH):
                    own = members[first : first + WIDTH]
                    rows, sign = cupy.asarray(self._group[own] - start), self._sign[own]
                    codes = tile.codes_of(rows) * cupy.asarray(sign, dtype=np.int8)[:, None]
                    means, scales = sign * to_host(tile.means[rows]), to_host(tile.scales[rows])
                    genotypes.load(int(firsts[len(expected)]), codes, means, scales)
                    few = (codes[:PANEL].astype(np.float64) - cupy.asarray(means[:PANEL])[:, None]) / cupy.asarray(scales[:PANEL])[:, None]
                    expected.append(exact @ few.T)
        genotypes.arrange([len(blocks) for blocks in self._groups], self._group[self.members], self._sign[self.members])
        return CardSweeps(cupy, genotypes, covariates, WIDTH, 1, [expected[number] for number in self._order])


_ORDERS: weakref.WeakKeyDictionary[Any, weakref.WeakValueDictionary[bytes, CardCodes]] = weakref.WeakKeyDictionary()
"""Each source's codes by visiting order, for as long as an oracle that visits in it holds them."""


def card_codes(
    source: Any, visits: bytes, member_blocks: Sequence[np.ndarray], group: np.ndarray, sign: np.ndarray, covariates: Any,
) -> CardCodes | None:
    """The codes in the order ``visits`` for the card that ``source`` is on, or None on the host and for a source on several cards."""
    cupy = source.array_module
    if cupy is np or len(set(block_devices(source, cupy))) != 1:
        return None
    orders = _ORDERS.setdefault(source, weakref.WeakValueDictionary())
    codes = orders.get(visits)
    if codes is None:
        codes = orders[visits] = CardCodes(cupy, member_blocks, group, sign, covariates)
    return codes


def card_forms(source: Any, wanted: Sequence[tuple[CardCodes, CohortDirections, Precision]]) -> BlockWork:
    """Each request's T'R^-1 T, with products over its codes: all of them are the same genotypes, in one order or another, and share the first one's."""
    codes, directions, _own = wanted[0]
    return BlockWork(answers=lambda: codes.solves(source, directions).each([own for _codes, _directions, own in wanted]))


@dataclass(frozen=True)
class Part:
    """Some models of a sweep, on the card: people [model][person] in float32, records [position][model] in the codes' order, and on the host
    their log prior weights [model][class][node] and nodes [model][node]."""

    weights: Any
    residuals: Any
    squares: Any
    log_scale: Any
    mean: Any
    variance: Any
    shift: Any
    divergence: Any
    objective: Any
    noise: np.ndarray
    log_density: np.ndarray
    grid: np.ndarray


_RECORDS = ("squares", "log_scale", "mean", "variance", "shift", "divergence")


@functools.cache
def _sums(cupy: Any) -> tuple[Any, Any, Any]:
    """The sums over an axis of r^2 / w where w is positive, of |v w| and of 1 + (v w)^2, in double without an array between."""
    over = "a + b", "y = a", "0.0"
    return (
        cupy.ReductionKernel("float32 r, float32 w", "float64 y", "w > 0 ? (double)r * r / w : 0.0", *over, "sv_pgs_weighted_square"),
        cupy.ReductionKernel("float64 v, float64 w", "float64 y", "fabs(v * w)", *over, "sv_pgs_product_sum"),
        cupy.ReductionKernel("float64 v, float64 w", "float64 y", "1.0 + v * w * v * w", *over, "sv_pgs_size_square"),
    )


def entering(
    codes: CardCodes, *, weights: np.ndarray, residuals: np.ndarray, squares: np.ndarray, log_scale: np.ndarray, mean: np.ndarray, noise: np.ndarray,
    log_density: np.ndarray, grid: np.ndarray,
) -> Part:
    """Models as they enter their first sweep: ``weights`` W and ``residuals`` W^1/2 (z - X m - C g) [model][person], the others [member][model].
    Their laws have no divergence yet, so after one sweep the objective is that of all of them."""
    cupy, people = codes.cupy, codes.people
    padded = -(-people // GROUP) * GROUP

    def of_people(values: np.ndarray) -> Any:
        placed = cupy.zeros((values.shape[0], padded), dtype=np.float32)
        placed[:, :people] = cupy.asarray(values)
        return placed

    shape = codes.members.shape[0], weights.shape[0]
    return Part(
        weights=of_people(weights), residuals=of_people(residuals * np.sqrt(weights)), variance=cupy.zeros(shape), shift=cupy.zeros(shape),
        divergence=cupy.full(shape, np.nan, dtype=np.float32), objective=cupy.asarray(0.5 * np.einsum("ij,ij->i", residuals, residuals) / noise), noise=np.array(noise),
        log_density=log_density, grid=grid, **{name: cupy.asarray(np.ascontiguousarray(values[codes.members])) for name, values in (("squares", squares), ("log_scale", log_scale), ("mean", mean))},
    )


def _on_nodes(values: np.ndarray, nodes: int, past: float | None = None) -> np.ndarray:
    """A shorter lattice's nodes at the end filled with ``past``, or with its last node."""
    widths = [(0, 0)] * (values.ndim - 1) + [(0, nodes - values.shape[-1])]
    return np.pad(values, widths, mode="edge") if past is None else np.pad(values, widths, constant_values=past)


class WideSweeps:
    """Sweeps of many models side by side, all their arrays on the card from one sweep to the next, as ``PanelSweeps`` keeps them."""

    def __init__(self, codes: CardCodes, class_index: np.ndarray, parts: Sequence[Part]) -> None:
        cupy, self.codes = codes.cupy, codes
        nodes = max(given.grid.shape[-1] for given in parts)
        self._log_density = np.concatenate([_on_nodes(given.log_density, nodes, -np.inf) for given in parts])
        self._grid = np.concatenate([_on_nodes(given.grid, nodes) for given in parts])
        self._noise = np.concatenate([given.noise for given in parts])
        self._classes = cupy.asarray(np.asarray(class_index, dtype=np.int32)[codes.members])
        records = {name: cupy.ascontiguousarray(cupy.concatenate([getattr(given, name) for given in parts], axis=1)) for name in _RECORDS}
        self._laws = Laws(
            classes=self._classes, density=cupy.asarray(np.exp(self._log_density), dtype=np.float32), node_exp=cupy.asarray(np.exp(self._grid), dtype=np.float32),
            noise=cupy.asarray(self._noise), settled=cupy.asarray(self._noise), **records,
        )
        self._objective = cupy.concatenate([given.objective for given in parts])
        self._weights, self._residuals = (cupy.concatenate([getattr(given, name) for given in parts]) for name in ("weights", "residuals"))
        self._people: People | None = None
        self._weighted_square, self._product_sum, self._size_square = _sums(cupy)

    @property
    def model_count(self) -> int:
        return self._noise.shape[0]

    def part(self, models: slice) -> Part:
        """``models`` as they stand, to go on beside others."""
        laws = {name: getattr(self._laws, name)[:, models] for name in _RECORDS}
        return Part(
            weights=self._weights[models], residuals=self._residuals[models], objective=self._objective[models], noise=self._noise[models],
            log_density=self._log_density[models], grid=self._grid[models], **laws,
        )

    def sweep(self, source: Any, noise: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """One sweep of each model at its ``noise``: the residuals' squares (M), the ELBO pieces' totals (M, PIECE_COLUMNS), whose first makes the
        ELBO the objective carried here, and what rounding in single precision moves that objective by from one sweep to the next (M)."""
        cupy, laws = self.codes.cupy, self._laws
        sweeps = self.codes.seated(source, self.model_count)
        if self._people is None:
            self._people = People(cupy, sweeps.covariates, self._weights, self._residuals, np.arange(self.model_count))
            sweeps.genotypes.begin(self._people)
        if not np.array_equal(noise, self._noise):
            # At other noise the same means and laws have another objective: the squares' part of it moves.
            moved = cupy.asarray(0.5 / noise - 0.5 / self._noise)
            self._objective += moved * (self._weighted_square(self._residuals, self._weights, axis=1) + self._product_sum(laws.squares, laws.variance, axis=0))
            laws.divergence += (moved * laws.squares * laws.variance).astype(np.float32)
            self._noise, laws.noise = np.array(noise), cupy.asarray(noise)
        sweeps.objective = self._objective
        sweeps.sweep(self._people, laws, 1, SINGLE)
        # The covariates' step of the last block's move, which the next product would take first.
        self._residuals -= self._weights * (self._people.steps @ sweeps.covariates)
        self._people.steps[...] = 0.0
        squares, variances = self._weighted_square(self._residuals, self._weights, axis=1), self._product_sum(laws.squares, laws.variance, axis=0)
        totals = np.empty((self.model_count, PIECE_COLUMNS))
        totals[:, 0] = to_host(self._objective - 0.5 * (squares + variances) / laws.noise)
        totals[:, 1] = to_host(variances)
        totals[:, 2] = np.abs(totals[:, 0])
        # Each law's part is rounded by itself: as the log of a sum near 1 and as its shift times its mean.
        return to_host(squares), totals, 2.0 * SINGLE * np.sqrt(to_host(self._size_square(laws.shift, laws.mean, axis=0)))

    def residuals(self, models: slice = slice(None)) -> np.ndarray:
        """Each of ``models``' residual W^1/2 (z - X m - C g) as carried, (M, n) on the host."""
        weights, carried = (to_host(values[models])[:, : self.codes.people].astype(np.float64) for values in (self._weights, self._residuals))
        return np.divide(carried, np.sqrt(weights), out=np.zeros_like(carried), where=weights > 0.0)

    def moments(self, kernels: Any, models: slice = slice(None)) -> tuple[dict[str, np.ndarray], np.ndarray]:
        """Each of ``MOMENTS`` of ``models`` after the last sweep, (members, M) on the host, and their ELBO pieces' totals (M, PIECE_COLUMNS), from one
        evaluation of each law in double (``kernels``, a ``CudaPanelKernels``) at the shift and mean it ended with. The variances found so and those
        the sweep left agree to half single precision's digits, in their relative differences' root mean square over the records: most laws are
        exact to rounding, and one whose shift moved far since its walk is not. If not, a kernel or the card is at fault."""
        cupy, laws = self.codes.cupy, self._laws
        own = {name: cupy.ascontiguousarray(getattr(laws, name)[:, models]) for name in ("squares", "log_scale", "mean", "shift")}
        count, wide = own["mean"].shape
        found = {name: cupy.empty((count, wide)) for name in ("variance", "third", "fourth")}
        log_density, noise, classes = cupy.asarray(self._log_density[models]), cupy.asarray(self._noise[models]), self._classes.astype(np.int64)
        grid = cupy.asarray(np.ascontiguousarray(np.broadcast_to(self._grid[models][:, None], log_density.shape)))
        base, conditional = (cupy.empty((WIDTH, wide, grid.shape[-1])) for _array in range(2))
        pieces, totals, apart = cupy.empty((WIDTH, wide, PIECE_COLUMNS)), cupy.zeros((wide, PIECE_COLUMNS)), cupy.zeros(wide)
        for first in range(0, count, WIDTH):
            here = slice(first, min(first + WIDTH, count))
            shared = {"first": 0, "width": here.stop - first, "conditional": conditional, "base": base, "squares": own["squares"][here], "noise": noise}
            kernels.node_terms(log_scale=own["log_scale"][here], classes=classes[here], log_density=log_density, grid=grid, **shared)
            kernels.node_moments(mean=own["mean"][here], shift=own["shift"][here], pieces=pieces, **{name: values[here] for name, values in found.items()}, **shared)
            totals += pieces[: here.stop - first].sum(axis=0)
            varies = own["squares"][here] > 0.0
            apart += cupy.sum(cupy.where(varies, laws.variance[here, models] / cupy.where(varies, found["variance"][here], 1.0) - 1.0, 0.0) ** 2, axis=0)
        off = np.sqrt(to_host(apart) / count)
        if np.any(off > np.sqrt(SINGLE)):  # false where they are not finite: the solve refuses those itself
            raise RuntimeError(
                f"the card's sweeps left variances that are not those of their laws (off by {np.nanmax(off):.3g} of their size). "
                "Its kernels or the card are at fault: run tests/test_wide_sweeps_cuda.py there"
            )
        moments = {}
        for name in MOMENTS:
            moments[name] = np.empty((count, wide))
            moments[name][self.codes.members] = to_host({**own, **found}[name])
        return moments, to_host(totals)
