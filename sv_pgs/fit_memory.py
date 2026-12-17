"""How much of the host's memory the fits of a group take, before the first of them starts.

What grows with the people or the records is counted from the names of the arrays, which stand beside the code that makes them. The rest is measured:
what a process takes for itself, and the most that a curvature's solve has held. The peak comes in the search for the priors, where one model at a time
has a curvature, or in the mode search of a yes/no trait, where every model has all its solutions and its orders side by side. ``benchmarks.held_memory`` measures it.

``on_card`` it is what the host holds beside one card: its sweeps and solves are there, and a curvature waits with its columns
(``full_data_fit.turn_bytes``).

A trait whose law is learned from samples has no such search. Its peak is where the chains that learned the law stand beside those that sample its posterior (``learned_bytes``)."""

from __future__ import annotations

import dataclasses
import math
from typing import NamedTuple

import numpy as np

from sv_pgs.band_solve import RANK
from sv_pgs.dosage_store import VariantTable
from sv_pgs.effect_law import SPREAD
from sv_pgs.full_data_fit import fit_bytes, order_bytes, solve_bytes, turn_bytes
from sv_pgs.law_learning import laws_bytes
from sv_pgs.memory_broker import HOST_PIECE_BYTES, TooLittleMemory
from sv_pgs.phase_timer import GB
from sv_pgs.piece_chains import averaging_bytes, chains_bytes, explained_bytes
from sv_pgs.piece_sweeps import PIECE, look_bytes, table_bytes
from sv_pgs.posterior_chains import sampling_bytes
from sv_pgs.shared_rows import sums_bytes

_FLOAT_BYTES = np.dtype(np.float64).itemsize

PROCESS_BYTES = 1 << 30
"""What a process takes whatever its data: Python, the libraries, the compiled kernels and the threads' stacks."""

OWN_PROCESS_BYTES = 1 << 28
"""What the process of a search for a prior takes whatever its data (``own_process``): Python, the libraries and the kernels it uses."""

NODES = 1 << 8
"""The nodes of a prior's lattice that the sampler is counted with, as many as a byte can name: a trait's has fewer."""

CURVATURE_COLUMNS = 189
"""The most columns that one of 2,449 curvatures was solved for."""

CURVATURE_STRONG = 242
"""The most records that one of 1,336 curvatures solved for by themselves, each with a column over the people beside the others. They were solved over the records; how many a long
fit has where the solve is over the people isn't known yet."""

CURVATURE_PRODUCTS = 12
"""The products of a curvature's solve, each of which leaves a block of its columns over the people. How many it takes isn't known before it ends. No long fit has been
counted with the solve over the people yet, so this is three times what the most needed over the records, which had a preparation."""

_STAGE0_ARRAYS = (
    "active rows", "scales", "means", "member of its group", "its sign", "first of its group", "what the covariates leave of it", "the size of its Gram column",
)
_RECORD_ARRAYS = (
    *_STAGE0_ARRAYS, "candidates", "reliability", "the packed row", "its base", "its exceptions", "its sum", "its square sum",
    "its class",
)
"""What a group's fit holds once a record, in 8 bytes or less each, beside the store's own table."""

_OWN_ARRAYS = (
    *_STAGE0_ARRAYS, "place among the group's", "class", "offset", "genotype variance", "whether structural", "length", "reliability",
    "codes per unit", "its scale beside the group's", "class among the group's", "order of the group's classes",
)
"""What the models of one set of people and covariates hold a record of its Stage 0 and of what their priors are built on, beside a score for each of
its traits and the annotations."""
_DESIGN_ARRAYS = ("each annotation's columns", "the columns side by side", "their classes' means", "what those leave")
"""What a set's annotations take while they are made, one set at a time (``annotation_design``): each is as large as the design."""
_PRIOR_ARRAYS = ("offset over its own records", "offset over the group's")
"""What a trait's priors hold once a record; the classes and annotations are those of its set."""
_POINTS = ("where it stands", "where a weight was released", "where a polish left", "the trial's")
"""The fixed points that a search goes back to: each has its cavities' precision once a record beside its state (``fit_bytes``)."""
_COLUMN_STEPS = ("the frequency", "the scale", "the variance over the reliability", "a column on its way to its place")
"""What a set's columns of its laws take while they are filled, beside themselves (``annotation_design.LawColumns.at``)."""



class FitSize(NamedTuple):
    """What decides the memory of a group's fits: ``genotypes`` are the bytes of the packed codes, ``table`` those of the store's table of records,
    ``annotations`` the most columns that the prior's annotations can have, ``chromosomes`` the records of each, ``sets`` how many different sets of people and covariates
    the models have, ``traits`` the most models of one set, and ``tables`` whether the host holds the pieces' correlations, as it does unless one card has them, and
    ``partly`` whether a model has only some of the people, so that its chains go by a table of its own. A curvature's ``columns``, its ``strong`` records and its ``products`` are known only once a fit has run."""

    people: int
    covariates: int
    genotypes: int
    table: int
    annotations: int
    chromosomes: tuple[int, ...]
    threads: int
    sets: int = 1
    traits: int = 1
    tables: bool = True
    partly: bool = False
    columns: int = CURVATURE_COLUMNS
    strong: int = CURVATURE_STRONG
    products: int = CURVATURE_PRODUCTS

    @property
    def records(self) -> int:
        return sum(self.chromosomes)


class Learning(NamedTuple):
    """What decides, beside a ``FitSize``, the memory of measured traits whose laws are learned from samples: ``starts`` laws a trait of ``chains`` each, the most ``columns`` of a law
    (``annotation_design.most_law_columns``), the chains that ``sampling`` a posterior takes, how many ``traits`` are in the same reads, and how many of them have tables of products
    of their ``own``, made with their own people. Where all have, nobody holds the shared ones."""

    starts: int
    chains: int
    columns: int
    sampling: int
    traits: int = 1
    own: int = 0

    def of(self, traits: int) -> Learning:
        """With so many ``traits`` in the same reads, those with tables of their own among them."""
        return self._replace(traits=traits, own=min(self.own, traits))


def table_size(table: VariantTable) -> int:
    """The bytes of a store's table of records, with its annotations."""
    values = [getattr(table, field.name) for field in dataclasses.fields(table)]
    return sum(int(array.nbytes) for array in (*values, *table.annotations.values()) if isinstance(array, np.ndarray))


def unasked_bytes(size: FitSize) -> int:
    """What all fits of the group share and no part of the package asks the ledger for."""
    return PROCESS_BYTES + size.threads * HOST_PIECE_BYTES + size.table + _FLOAT_BYTES * len(_RECORD_ARRAYS) * size.records


def set_bytes(size: FitSize) -> int:
    """What the models of one set of people and covariates share (``_OWN_ARRAYS``)."""
    return _FLOAT_BYTES * (len(_OWN_ARRAYS) + size.traits + size.annotations) * size.records


def design_bytes(size: FitSize) -> int:
    """What a set's annotations take while they are made. A group's only set is made before its first fit."""
    return _FLOAT_BYTES * len(_DESIGN_ARRAYS) * size.annotations * size.records if size.sets > 1 else 0


def once_bytes(size: FitSize) -> int:
    """What all fits of the group share: the sums of a product and the look at the end of a solve are one fit's at a time."""
    shared = sums_bytes(size.people, 1) + look_bytes(min(PIECE, size.records))
    return unasked_bytes(size) + size.genotypes + shared + (table_bytes(size.records) if size.tables else 0)


def _covariates(size: FitSize, on_card: bool) -> int:
    """Those that a model keeps regressions on: the processors keep none."""
    return size.covariates if on_card else 0


def search_bytes(size: FitSize, on_card: bool = False) -> int:
    """What a model holds while its prior is searched."""
    return fit_bytes(size.records, size.people, _covariates(size, on_card), 0, on_card) + _FLOAT_BYTES * (len(_PRIOR_ARRAYS) + len(_POINTS)) * size.records


def curvature_bytes(size: FitSize, on_card: bool = False) -> int:
    """What the one curvature takes that is under way at a time."""
    if on_card:
        return turn_bytes(size.records, RANK + size.annotations + 1)
    columns, strong = min(size.columns, size.records), min(size.strong, size.records)
    return _FLOAT_BYTES * columns * size.records + solve_bytes(size.people, columns + strong, size.products) + sums_bytes(size.people, columns + strong)


def modes_bytes(size: FitSize, orders: int, beside: int = 1, on_card: bool = False) -> int:
    """What a model holds while its posterior is sampled, or a yes/no trait's modes are searched by ``orders``, ``beside`` at a time, whichever is more."""
    searched = fit_bytes(size.records, size.people, _covariates(size, on_card), 2 + orders, on_card) + (beside - 1) * order_bytes(size.records, size.people, _covariates(size, on_card), on_card)
    sampled = fit_bytes(size.records, size.people, _covariates(size, on_card), 1, on_card) + sampling_bytes(size.records, size.people, NODES) + explained_bytes(size.records, size.covariates)
    if size.partly and not on_card:
        sampled += table_bytes(size.records)
    return max(searched, sampled) + _FLOAT_BYTES * len(_PRIOR_ARRAYS) * size.records


def peak_bytes(size: FitSize, orders: int, seats: int = 1, beside: int = 1, on_card: bool = False) -> int:
    """The most that fits hold at once, ``seats`` of them side by side with ``beside`` orders each at a time. How many come after each other doesn't
    matter: a finished one stays in its file (``saved_fit``)."""
    # Beside others on the processors each has a process, for as long as the group runs.
    processes = seats if seats > 1 and not on_card else 0
    searching = seats * search_bytes(size, on_card) + curvature_bytes(size, on_card)
    # A set's models come after each other, so no more sets are held than there are fits side by side.
    return once_bytes(size) + processes * OWN_PROCESS_BYTES + min(seats, size.sets) * set_bytes(size) + design_bytes(size) + max(searching, seats * modes_bytes(size, orders, beside, on_card))


def learned_bytes(size: FitSize, learning: Learning) -> int:
    """The most that fits hold at once whose laws are learned, ``learning.traits`` of them in the same reads."""
    records, people = size.records, size.people
    shared = size._replace(tables=size.tables and learning.own < learning.traits, annotations=learning.columns + 1)  # the columns, and each record's own scale
    laws = laws_bytes(learning.starts, learning.chains, records, people)
    sampled = chains_bytes(learning.sampling, records, people, 1 + SPREAD.size) + averaging_bytes(2, records) + _FLOAT_BYTES * records  # two halves, and how often an effect is positive
    traits = learning.traits * (fit_bytes(records, people, 0, 1) + laws + sampled) + (learning.own * table_bytes(records) if size.tables else 0)
    known = (_FLOAT_BYTES + learning.columns) * records  # once for all traits (``LawColumns``): the length, and no more than a byte for each column of an annotation
    made = _FLOAT_BYTES * len(_COLUMN_STEPS) * records
    sets = min(size.sets, learning.traits) * (set_bytes(shared) + explained_bytes(records, size.covariates))
    # A group's only set has its columns before the first law is learned.
    return once_bytes(shared) + known + sets + (made + traits if size.sets > 1 else max(made, traits))


def learned_within(size: FitSize, limit: int, learning: Learning) -> Learning:
    """``learning`` with as many traits in the same reads, or as many fewer as it takes for the peak to stay below ``limit``."""
    while learning.traits > 1 and learned_bytes(size, learning) > limit:
        learning = learning.of(learning.traits - 1)
    return learning


def places_within(size: FitSize, limit: int, orders: int, seats: int, beside: int) -> tuple[int, int]:
    """``seats`` and ``beside``, or as many fewer as it takes for the peak to stay below ``limit``."""
    while (seats, beside) != (1, 1) and peak_bytes(size, orders, seats, beside) > limit:
        seats, beside = (seats, beside - 1) if beside > 1 else (seats - 1, beside)
    return seats, beside


def require(size: FitSize, orders: int, free: int, on_card: bool = False) -> None:
    """TooLittleMemory where fits one after the other don't fit into ``free`` bytes of the host."""
    _within(size, peak_bytes(size, orders, on_card=on_card), free, "the host's memory beside the card" if on_card else "memory")


def require_learned(size: FitSize, learning: Learning, free: int) -> None:
    """TooLittleMemory where not even one trait at a time fits into ``free`` bytes of the host while its law is learned and its posterior sampled."""
    _within(size, learned_bytes(size, learning.of(1)), free, "memory")


def _within(size: FitSize, needed: int, free: int, whose: str) -> None:
    if needed > free:
        raise TooLittleMemory(
            f"{size.people:,} people and {size.records:,} records need {needed / GB:.1f} GB of {whose} for a trait, and {free / GB:.1f} GB are free. "
            f"What would fit: a machine with {math.ceil(needed / GB)} GB free"
        )
