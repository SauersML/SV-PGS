"""How much of the host's memory the fits of a group take, before the first of them starts.

What grows with the people or the records is counted from the names of the arrays, which stand beside the code that makes them. The rest is measured:
what a process takes for itself, and the most that a curvature's solve has held. The peak comes in the search for the priors, where one model at a time
has a curvature, or in the mode search, where every model has all its solutions and its orders side by side. ``benchmarks.held_memory`` measures it.

``on_card`` it is what the host holds beside one card: its sweeps and solves are there, and a curvature waits with its derivatives and columns
(``full_data_fit.turn_bytes``)."""

from __future__ import annotations

import dataclasses
import math
from typing import NamedTuple

import numpy as np

from sv_pgs.band_solve import RANK
from sv_pgs.dosage_store import VariantTable
from sv_pgs.full_data_fit import _SOLVING_BLOCKS, fit_bytes, order_bytes, turn_bytes
from sv_pgs.memory_broker import HOST_PIECE_BYTES, TooLittleMemory
from sv_pgs.phase_timer import GB
from sv_pgs.piece_sweeps import table_bytes
from sv_pgs.product_statistics import BLOCK_RECORDS
from sv_pgs.thin_factors import direction_bytes

_FLOAT_BYTES = np.dtype(np.float64).itemsize

PROCESS_BYTES = 1 << 30
"""What a process takes whatever its data: Python, the libraries, the compiled kernels and the threads' stacks."""

CURVATURE_COLUMNS = 189
"""The most columns that one of 2,449 curvatures was solved for."""

CURVATURE_PRODUCTS = 12
"""The products of a curvature's solve, each of which leaves a block of its columns over the people. How many it takes isn't known before it ends. No long fit has been
counted with the solve over the people yet, so this is three times what the most needed over the records, which had a preparation."""

_RIGHT_SIDES = ("the members'", "their groups'")
"""What a curvature holds in blocks of its columns over the records."""

NODES = 300
"""The most nodes that a prior's lattice is taken to have, before Stage 0 says how many it begins with: fits began with up to 138, and a check can halve
their spacing once."""

_NODES_BESIDE = 2
"""The curvature holds the derivatives of each record's mean and variance at every node of the lattice."""

_RECORD_ARRAYS = (
    "candidates", "active rows", "scales", "means", "member of its group", "its sign", "class", "offset", "genotype variance", "reliability", "codes per unit",
    "the packed row", "its base", "its exceptions", "its sum", "its square sum", "order of the classes",
    "first of its group", "what the covariates leave of it", "the size of its Gram column",
)
"""What a group's fit holds once a record, in 8 bytes or less each, beside the store's own table and a score for each trait."""

class FitSize(NamedTuple):
    """What decides the memory of a group's fits: ``genotypes`` are the bytes of the packed codes, ``table`` those of the store's table of records,
    ``annotations`` the most columns that the prior's annotations can have, ``chromosomes`` the records of each, and ``traits`` those of the group. ``nodes``,
    ``columns`` and ``products`` are known only once a fit has run."""

    people: int
    covariates: int
    genotypes: int
    table: int
    annotations: int
    chromosomes: tuple[int, ...]
    threads: int
    traits: int = 1
    nodes: int = NODES
    columns: int = CURVATURE_COLUMNS
    products: int = CURVATURE_PRODUCTS

    @property
    def records(self) -> int:
        return sum(self.chromosomes)


def table_size(table: VariantTable) -> int:
    """The bytes of a store's table of records, with its annotations."""
    values = [getattr(table, field.name) for field in dataclasses.fields(table)]
    return sum(int(array.nbytes) for array in (*values, *table.annotations.values()) if isinstance(array, np.ndarray))


def unasked_bytes(size: FitSize) -> int:
    """What all fits of the group share and no part of the package asks the ledger for."""
    return PROCESS_BYTES + size.threads * HOST_PIECE_BYTES + size.table + _FLOAT_BYTES * (len(_RECORD_ARRAYS) + size.annotations + size.traits) * size.records


def once_bytes(size: FitSize, on_card: bool = False) -> int:
    """What all fits of the group share."""
    own = direction_bytes(size.people, size.chromosomes, BLOCK_RECORDS) if on_card else table_bytes(size.records)
    return unasked_bytes(size) + size.genotypes + own


def _covariates(size: FitSize, on_card: bool) -> int:
    """Those that a model keeps regressions on: the processors keep none."""
    return size.covariates if on_card else 0


def search_bytes(size: FitSize, on_card: bool = False) -> int:
    """What a model holds while its prior is searched."""
    return fit_bytes(size.records, size.people, _covariates(size, on_card), 0, on_card) + _FLOAT_BYTES * size.annotations * size.records


def curvature_bytes(size: FitSize, on_card: bool = False) -> int:
    """What the one curvature takes that is under way at a time."""
    if on_card:
        return turn_bytes(size.records, size.nodes, RANK + size.annotations + 1)
    return _FLOAT_BYTES * (
        size.records * (len(_RIGHT_SIDES) * size.columns + _NODES_BESIDE * size.nodes) + size.people * size.columns * (len(_SOLVING_BLOCKS) + size.products)
    )


def modes_bytes(size: FitSize, orders: int, beside: int = 1, on_card: bool = False) -> int:
    """What a model holds while its modes are searched by ``orders``, ``beside`` at a time."""
    return (
        fit_bytes(size.records, size.people, _covariates(size, on_card), 2 + orders, on_card) + _FLOAT_BYTES * size.annotations * size.records
        + (beside - 1) * order_bytes(size.records, size.people, _covariates(size, on_card), on_card)
    )


def peak_bytes(size: FitSize, orders: int, seats: int = 1, beside: int = 1, on_card: bool = False) -> int:
    """The most that fits hold at once, ``seats`` of them side by side with ``beside`` orders each at a time. How many come after each other doesn't
    matter: a finished one stays in its file (``saved_fit``)."""
    searching = seats * search_bytes(size, on_card) + curvature_bytes(size, on_card)
    return once_bytes(size, on_card) + max(searching, seats * modes_bytes(size, orders, beside, on_card))


def places_within(size: FitSize, limit: int, orders: int, seats: int, beside: int) -> tuple[int, int]:
    """``seats`` and ``beside``, or as many fewer as it takes for the peak to stay below ``limit``."""
    while (seats, beside) != (1, 1) and peak_bytes(size, orders, seats, beside) > limit:
        seats, beside = (seats, beside - 1) if beside > 1 else (seats - 1, beside)
    return seats, beside


def require(size: FitSize, orders: int, free: int, on_card: bool = False) -> None:
    """TooLittleMemory where fits one after the other don't fit into ``free`` bytes of the host."""
    needed, whose = peak_bytes(size, orders, on_card=on_card), "the host's memory beside the card" if on_card else "memory"
    if needed > free:
        raise TooLittleMemory(
            f"{size.people:,} people and {size.records:,} records need {needed / GB:.1f} GB of {whose} for a trait, and {free / GB:.1f} GB are free. "
            f"What would fit: a machine with {math.ceil(needed / GB)} GB free"
        )
