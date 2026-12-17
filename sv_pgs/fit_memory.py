"""How much of the host's memory the fits of a group take, before the first of them starts.

What grows with the people or the records is counted from the names of the arrays, which stand beside the code that makes them. The rest is measured:
what a process takes for itself, and the most that a curvature's solve has held. The peak comes in the search for the priors, where one model at a time
has a curvature, or in the mode search, where every model has all its solutions and its orders side by side. ``benchmarks.held_memory`` measures it."""

from __future__ import annotations

import dataclasses
import math
from typing import NamedTuple

import numpy as np

from sv_pgs.dosage_store import VariantTable
from sv_pgs.full_data_fit import fit_bytes, order_bytes
from sv_pgs.memory_broker import HOST_PIECE_BYTES, TooLittleMemory
from sv_pgs.phase_timer import GB
from sv_pgs.piece_sweeps import table_bytes
from sv_pgs.product_statistics import BLOCK_RECORDS
from sv_pgs.thin_factors import direction_bytes

_FLOAT_BYTES = np.dtype(np.float64).itemsize

PROCESS_BYTES = 1 << 30
"""What a process takes whatever its data: Python, the libraries, the compiled kernels and the threads' stacks."""

CURVATURE_NUMBERS = 3032
"""The numbers a record that a curvature's solve holds at its largest: the most of 2,449 solves, 189 columns over 4 products, each product with two blocks that
stay, and eight blocks to work in. How many products a solve takes isn't known before it ends, so this is the most that was seen and no bound."""

NODES = 300
"""The most nodes that a prior's lattice is taken to have, before Stage 0 says how many it begins with: fits began with up to 138, and a check can halve
their spacing once."""

_NODES_BESIDE = 2
"""The curvature holds the derivatives of each record's mean and variance at every node of the lattice."""

_STAGE0_ARRAYS = (
    "active rows", "scales", "means", "member of its group", "its sign", "first of its group", "what the covariates leave of it", "the size of its Gram column",
)
_RECORD_ARRAYS = (
    *_STAGE0_ARRAYS, "candidates", "reliability", "the packed row", "its base", "its exceptions", "its sum", "its square sum",
)
"""What a group's fit holds once a record, in 8 bytes or less each, beside the store's own table and a score for each trait."""

_PRIOR_ARRAYS = ("offset", "class", "order of the classes")
_OWN_ARRAYS = (
    *_STAGE0_ARRAYS, "the target's product", "place among the group's", "class", "offset", "genotype variance", "whether structural", "length", "reliability",
    "codes per unit",
)
"""What a model holds a record of its own people's Stage 0 and of what its prior is built on, and each of its ``_PRIORS`` beside the annotations."""
_PRIORS = ("over its own records", "over the group's")

class FitSize(NamedTuple):
    """What decides the memory of a group's fits: ``genotypes`` are the bytes of the packed codes, ``table`` those of the store's table of records,
    ``annotations`` the most columns that the prior's annotations can have, and ``chromosomes`` the records of each. ``nodes`` and ``curvature``
    (``CURVATURE_NUMBERS``) are known only once a fit has run."""

    people: int
    covariates: int
    genotypes: int
    table: int
    annotations: int
    chromosomes: tuple[int, ...]
    threads: int
    nodes: int = NODES
    curvature: int = CURVATURE_NUMBERS

    @property
    def records(self) -> int:
        return sum(self.chromosomes)


def table_size(table: VariantTable) -> int:
    """The bytes of a store's table of records, with its annotations."""
    values = [getattr(table, field.name) for field in dataclasses.fields(table)]
    return sum(int(array.nbytes) for array in (*values, *table.annotations.values()) if isinstance(array, np.ndarray))


def unasked_bytes(size: FitSize) -> int:
    """What all fits of the group share and no part of the package asks the ledger for."""
    return PROCESS_BYTES + size.threads * HOST_PIECE_BYTES + size.table + _FLOAT_BYTES * len(_RECORD_ARRAYS) * size.records


def own_bytes(size: FitSize) -> int:
    """What a model holds of its own people's Stage 0 and of its priors, the annotations once beside those in each prior."""
    return _FLOAT_BYTES * (len(_OWN_ARRAYS) + size.annotations + len(_PRIORS) * (len(_PRIOR_ARRAYS) + size.annotations)) * size.records


def once_bytes(size: FitSize) -> int:
    """What all fits of the group share."""
    return unasked_bytes(size) + size.genotypes + table_bytes(size.records) + direction_bytes(size.people, size.chromosomes, BLOCK_RECORDS)


def search_bytes(size: FitSize) -> int:
    """What a model holds while its prior is searched."""
    return fit_bytes(size.records, size.people, 0, 0) + own_bytes(size)


def curvature_bytes(size: FitSize) -> int:
    """What the one curvature takes that is under way at a time."""
    return _FLOAT_BYTES * size.records * (size.curvature + _NODES_BESIDE * size.nodes)


def modes_bytes(size: FitSize, orders: int, beside: int) -> int:
    """What a model holds while its modes are searched by ``orders``, ``beside`` at a time."""
    return (
        fit_bytes(size.records, size.people, 0, 2 + orders) + own_bytes(size)
        + (beside - 1) * order_bytes(size.records, size.people, 0)
    )


def peak_bytes(size: FitSize, orders: int, seats: int = 1, beside: int = 1) -> int:
    """The most that fits hold at once, ``seats`` of them side by side with ``beside`` orders each at a time. How many come after each other doesn't
    matter: a finished one stays in its file (``saved_fit``)."""
    return once_bytes(size) + max(seats * search_bytes(size) + curvature_bytes(size), seats * modes_bytes(size, orders, beside))


def places_within(size: FitSize, limit: int, orders: int, seats: int, beside: int) -> tuple[int, int]:
    """``seats`` and ``beside``, or as many fewer as it takes for the peak to stay below ``limit``."""
    while (seats, beside) != (1, 1) and peak_bytes(size, orders, seats, beside) > limit:
        seats, beside = (seats, beside - 1) if beside > 1 else (seats - 1, beside)
    return seats, beside


def require(size: FitSize, orders: int, free: int) -> None:
    """TooLittleMemory where fits one after the other don't fit into ``free`` bytes."""
    needed = peak_bytes(size, orders)
    if needed > free:
        raise TooLittleMemory(
            f"{size.people:,} people and {size.records:,} records need {needed / GB:.1f} GB of memory for a trait, and {free / GB:.1f} GB are free. "
            f"What would fit: a machine with {math.ceil(needed / GB)} GB free"
        )
