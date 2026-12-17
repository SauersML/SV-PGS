"""The fit's sweeps on one card, over wide blocks of genotypes that stay there (``card_sweep``), in place of ``device_sweep.PanelSweeps``.

Only the laws' moments are in double. The residuals are carried in single precision, in units of r = W (z - X m - C g), so whoever takes a
solve's end from here forms the exact ones once and compares (``full_data_fit._FullDataMeanField._fetch_moments``). The objective is not
summed anew after each sweep but moved by each block's exact change, which is known far better than the difference of two sums.
"""
from __future__ import annotations

import contextlib
import functools
import weakref
from dataclasses import dataclass
from typing import Any, Iterator, Sequence

import numpy as np

from sv_pgs.card_genotypes import GROUP, CardGenotypes, People
from sv_pgs.card_sweep import CardSweeps, Laws
from sv_pgs.column_space import column_space
from sv_pgs.device_plan import _current_device, block_devices, native_blocks
from sv_pgs.device_sweep import MOMENTS, PIECE_COLUMNS
from sv_pgs.memory_broker import current_broker, device_pool, to_host
from sv_pgs.progress import log

WIDTH = 1024
"""The records of a block that share one correlation. With 20,000 people, 20,000 records and eight yes/no traits, one round over such blocks took
as many passes as panels of 32 with every trait's own Grams, and ended in the same solutions."""

SINGLE = float(np.finfo(np.float32).eps)


class CardCodes:
    """The members' genotypes in one visiting order, and their blocks' correlations, on the current card: a cache of its memory, loaded again
    from the source where the ledger took it."""

    def __init__(self, cupy: Any, member_blocks: Sequence[np.ndarray], group: np.ndarray, sign: np.ndarray, covariates: Any) -> None:
        """``member_blocks``, ``group`` and ``sign`` as ``device_sweep.SweepLayout`` takes them; ``covariates`` [person][covariate]."""
        self.cupy, self.member_blocks, self.members, self._group, self._sign = cupy, member_blocks, np.concatenate(member_blocks), group, sign
        self._covariates = np.asarray(to_host(covariates), dtype=np.float64)
        self.people = self._covariates.shape[0]
        self._sweeps: CardSweeps | None = None
        self._lease: Any = None

    @contextlib.contextmanager
    def loaded(self, source: Any, diseases: int) -> Iterator[CardSweeps]:
        """The sweeps over these codes with room for ``diseases``, not evicted meanwhile."""
        if self._sweeps is None:
            self._load(source, diseases)
        assert self._sweeps is not None
        with contextlib.nullcontext() if self._lease is None else self._lease.in_use():
            self._sweeps.seat(diseases)
            yield self._sweeps

    def _load(self, source: Any, diseases: int) -> None:
        cupy, people = self.cupy, self.people
        basis = column_space(self._covariates)[0].T * np.sqrt(people)
        genotypes = CardGenotypes(cupy, people, WIDTH, max(diseases, 1 + basis.shape[0]))
        covariates = cupy.zeros((basis.shape[0], genotypes.people), dtype=np.float32)
        covariates[:, :people] = cupy.asarray(basis)
        position = 0
        with contextlib.closing(native_blocks(source, cupy)) as tiles:
            for members, (start, _stop, tile, _device) in zip(self.member_blocks, tiles, strict=True):
                for first in range(0, members.shape[0], WIDTH):
                    own = members[first : first + WIDTH]
                    rows, sign = cupy.asarray(self._group[own] - start), self._sign[own]
                    codes = tile.codes_of(rows) * cupy.asarray(sign, dtype=np.int8)[:, None]
                    genotypes.load(position, codes, sign * to_host(tile.means[rows]), to_host(tile.scales[rows]))
                    position += own.shape[0]
        self._sweeps = CardSweeps(cupy, genotypes, covariates, WIDTH, 1)
        broker, pool = current_broker(), device_pool(_current_device(cupy))
        if broker is not None and pool in broker.capacities:
            self._lease = broker.admit(pool, self._sweeps.nbytes, "the sweeps' genotypes", self._drop, allocated=True)
            if self._lease is None:
                self._drop()
                raise MemoryError("the card has no room for the sweeps' genotypes")

    def _drop(self) -> None:
        self._sweeps = self._lease = None

    @property
    def nbytes(self) -> int:
        return 0 if self._sweeps is None else self._sweeps.nbytes


_ORDERS: weakref.WeakKeyDictionary[Any, dict[bytes, CardCodes | None]] = weakref.WeakKeyDictionary()
"""Each source's orders met so far, None for one that found no room."""


def card_codes(
    source: Any, visits: bytes, member_blocks: Sequence[np.ndarray], group: np.ndarray, sign: np.ndarray, covariates: Any,
) -> CardCodes | None:
    """The codes in the order ``visits`` on the card that holds ``source``, or None on the host, for a source on several cards and where the card has
    no room: those sweeps go in panels. A fit's first order takes the room of caches; another one, of a search, takes only what is free."""
    cupy = source.array_module
    if cupy is np or len(set(block_devices(source, cupy))) != 1:
        return None
    orders = _ORDERS.setdefault(source, {})
    if visits not in orders:
        broker, pool = current_broker(), device_pool(_current_device(cupy))
        needed = max((codes.nbytes for codes in orders.values() if codes is not None), default=0)
        orders[visits] = None
        if not needed or broker is None or pool not in broker.capacities or broker.admits(pool, needed):
            codes = CardCodes(cupy, member_blocks, group, sign, covariates)
            try:
                with codes.loaded(source, 1):
                    orders[visits] = codes
            except MemoryError as error:
                log(f"the card has no room for the genotypes of wide sweeps, so these go in panels: {error}")
    return orders[visits]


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
def _sums(cupy: Any) -> tuple[Any, Any]:
    """The sums over an axis of r^2 / w where w is positive, and of |v w|, in double without an array between."""
    over = "a + b", "y = a", "0.0"
    return (
        cupy.ReductionKernel("float32 r, float32 w", "float64 y", "w > 0 ? (double)r * r / w : 0.0", *over, "sv_pgs_weighted_square"),
        cupy.ReductionKernel("float64 v, float64 w", "float64 y", "fabs(v * w)", *over, "sv_pgs_product_sum"),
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
            noise=cupy.asarray(self._noise), **records,
        )
        self._objective = cupy.concatenate([given.objective for given in parts])
        self._weights, self._residuals = (cupy.concatenate([getattr(given, name) for given in parts]) for name in ("weights", "residuals"))
        self._people: People | None = None
        self._weighted_square, self._product_sum = _sums(cupy)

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
        ELBO the objective carried here, and how far rounding in single precision can have moved that objective (M)."""
        cupy, laws = self.codes.cupy, self._laws
        with self.codes.loaded(source, self.model_count) as sweeps:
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
        # A law's log Z is of the size of its shift times its mean, and so is its rounding.
        return to_host(squares), totals, 2.0 * SINGLE * to_host(self._product_sum(laws.shift, laws.mean, axis=0))

    def residuals(self, models: slice = slice(None)) -> np.ndarray:
        """Each of ``models``' residual W^1/2 (z - X m - C g) as carried, (M, n) on the host."""
        weights, carried = (to_host(values[models])[:, : self.codes.people].astype(np.float64) for values in (self._weights, self._residuals))
        return np.divide(carried, np.sqrt(weights), out=np.zeros_like(carried), where=weights > 0.0)

    def moments(self, kernels: Any, models: slice = slice(None)) -> dict[str, np.ndarray]:
        """Each of ``MOMENTS`` of ``models`` after the last sweep, (members, M) on the host: the variances and the higher moments from one evaluation
        of each law in double (``kernels``, a ``CudaPanelKernels``) at the shift and mean it ended with."""
        cupy, laws = self.codes.cupy, self._laws
        own = {name: cupy.ascontiguousarray(getattr(laws, name)[:, models]) for name in ("squares", "log_scale", "mean", "shift")}
        count, wide = own["mean"].shape
        found = {name: cupy.empty((count, wide)) for name in ("variance", "third", "fourth")}
        pieces, noise = cupy.empty((count, wide, PIECE_COLUMNS)), cupy.asarray(self._noise[models])
        log_density = cupy.asarray(self._log_density[models])
        grid = cupy.asarray(np.ascontiguousarray(np.broadcast_to(self._grid[models][:, None], log_density.shape)))
        base, conditional = (cupy.empty((WIDTH, wide, grid.shape[-1])) for _array in range(2))
        classes = self._classes.astype(np.int64)
        for first in range(0, count, WIDTH):
            place = {"first": first, "width": min(WIDTH, count - first), "conditional": conditional, "base": base, "squares": own["squares"], "noise": noise}
            kernels.node_terms(log_scale=own["log_scale"], classes=classes, log_density=log_density, grid=grid, **place)
            kernels.node_moments(mean=own["mean"], shift=own["shift"], pieces=pieces, **found, **place)
        moments = {}
        for name in MOMENTS:
            moments[name] = np.empty((count, wide))
            moments[name][self.codes.members] = to_host({**own, **found}[name])
        # A record without variation keeps its prior's law, which the sweeps leave alone.
        size = cupy.where(own["squares"] > 0.0, own["mean"] ** 2 + found["variance"], np.inf)
        apart = float(cupy.max(cupy.abs(laws.variance[:, models] - found["variance"]) / size))
        if apart > np.sqrt(SINGLE):
            raise RuntimeError(f"the card's laws are not those of their shifts (a variance off by {apart:.3g} of its law's size): run tests/test_card_sweep_cuda.py there")
        return moments
