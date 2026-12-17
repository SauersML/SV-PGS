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

_RECORD_ARRAYS = (
    "candidates", "active rows", "scales", "means", "member of its group", "its sign", "class", "offset", "genotype variance", "reliability", "codes per unit",
    "the packed row", "its base", "its exceptions", "its sum", "its square sum", "order of the classes", "product with the covariates",
    "first of its group", "what the covariates leave of it", "the size of its Gram column",
)
"""What a group's fit holds once a record, in 8 bytes or less each, beside the store's own table."""

_LAW_ARRAYS = ("coefficient", "mean", "scale", "row", "class", "log scale", "place")
"""What a finished model holds a record beside its solutions' shifts and precisions, which are in single precision."""


class FitSize(NamedTuple):
    """What decides the memory of a group's fits: ``genotypes`` are the bytes of the packed codes, ``table`` those of the store's table of records,
    ``annotations`` the most columns that the prior's annotations can have, ``chromosomes`` the records of each, and ``traits`` those of the group. ``nodes`` and ``curvature``
    (``CURVATURE_NUMBERS``) are known only once a fit has run."""

    people: int
    covariates: int
    genotypes: int
    table: int
    annotations: int
    chromosomes: tuple[int, ...]
    threads: int
    traits: int = 1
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
    products = size.covariates + size.traits  # Stage 0's with every record
    return PROCESS_BYTES + size.threads * HOST_PIECE_BYTES + size.table + _FLOAT_BYTES * (len(_RECORD_ARRAYS) + size.annotations + products) * size.records


def once_bytes(size: FitSize) -> int:
    """What all fits of the group share."""
    return unasked_bytes(size) + size.genotypes + table_bytes(size.records) + direction_bytes(size.people, size.chromosomes, BLOCK_RECORDS)


def search_bytes(size: FitSize) -> int:
    """What a model holds while its prior is searched."""
    return fit_bytes(size.records, size.people, size.covariates, 0) + _FLOAT_BYTES * size.annotations * size.records


def curvature_bytes(size: FitSize) -> int:
    """What the one curvature takes that is under way at a time."""
    return _FLOAT_BYTES * size.records * (size.curvature + _NODES_BESIDE * size.nodes)


def modes_bytes(size: FitSize, orders: int, beside: int) -> int:
    """What a model holds while its modes are searched by ``orders``, ``beside`` at a time."""
    return (
        fit_bytes(size.records, size.people, size.covariates, 2 + orders) + _FLOAT_BYTES * size.annotations * size.records
        + (beside - 1) * order_bytes(size.records, size.people, size.covariates)
    )


def finished_bytes(size: FitSize, orders: int) -> int:
    """What a finished model holds until the last one of its request ends."""
    return size.records * (_FLOAT_BYTES * len(_LAW_ARRAYS) + 2 * np.dtype(np.float32).itemsize * (2 + orders))


def peak_bytes(size: FitSize, models: int, orders: int, seats: int = 1, beside: int = 1) -> int:
    """The most that ``models`` fits hold at once, ``seats`` of them side by side with ``beside`` orders each at a time."""
    at_work = max(seats * search_bytes(size) + curvature_bytes(size), seats * modes_bytes(size, orders, beside))
    return once_bytes(size) + at_work + (models - seats) * finished_bytes(size, orders)


def places_within(size: FitSize, limit: int, models: int, orders: int, seats: int, beside: int) -> tuple[int, int]:
    """``seats`` and ``beside``, or as many fewer as it takes for the peak to stay below ``limit``."""
    while (seats, beside) != (1, 1) and peak_bytes(size, models, orders, seats, beside) > limit:
        seats, beside = (seats, beside - 1) if beside > 1 else (seats - 1, beside)
    return seats, beside


def require(size: FitSize, models: int, orders: int, free: int) -> None:
    """TooLittleMemory where ``models`` fits, one after the other, don't fit into ``free`` bytes."""
    needed, one = (peak_bytes(size, count, orders) for count in (models, 1))
    if needed <= free:
        return
    asked = f"{size.people:,} people and {size.records:,} records need {needed / GB:.1f} GB of memory for {models} traits, one after the other," if models > 1 else (
        f"{size.people:,} people and {size.records:,} records need {needed / GB:.1f} GB of memory for a trait,")
    fewer = f"up to {1 + (free - one) // finished_bytes(size, orders)} traits in one run, or " if one <= free else ""
    raise TooLittleMemory(f"{asked} and {free / GB:.1f} GB are free. What would fit: {fewer}a machine with {math.ceil(needed / GB)} GB free")
