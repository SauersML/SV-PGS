"""How much of the host's memory the fits of a group take, before the first of them starts.

What grows with the people or the records is counted from the names of the arrays, which stand beside the code that makes them. The rest is measured:
what a process takes for itself, and the most that a curvature's solve has held. The peak comes in the search for the priors, where one model at a time
has a curvature, or in the mode search of a yes/no trait, where every model has all its solutions and its orders side by side. ``benchmarks.held_memory`` measures it.

``on_card`` it is what the host holds beside one card: its sweeps and solves are there, and a curvature waits with its columns
(``full_data_fit.turn_bytes``).

A trait whose law is learned from samples has no such search. Its peak is where its posterior's chains have their sums, or where few of these go on from many that learned the law (``learned_bytes``).
On cards these chains are there, and the host has where they stand, their laws and their sums (``learned_on_card_bytes``)."""

from __future__ import annotations

import dataclasses
import math
from typing import NamedTuple

import numpy as np

from sv_pgs.band_solve import RANK
from sv_pgs.card_sampler import laid_out_bytes, sampler_bytes
from sv_pgs.compute_budget import LIBRARIES_BYTES
from sv_pgs.dosage_store import VariantTable
from sv_pgs.effect_law import SPREAD
from sv_pgs.full_data_fit import fit_bytes, order_bytes, solve_bytes, turn_bytes
from sv_pgs.law_learning import NUMBERS, laws_bytes, standing_bytes
from sv_pgs.memory_broker import HOST_PIECE_BYTES, TooLittleMemory
from sv_pgs.phase_timer import GB
from sv_pgs.piece_chains import chains_bytes, explained_bytes
from sv_pgs.piece_sweeps import PIECE, look_bytes, table_bytes
from sv_pgs.posterior_chains import summing_bytes
from sv_pgs.shared_rows import sums_bytes

_FLOAT_BYTES, _SINGLE_BYTES = (np.dtype(kind).itemsize for kind in (np.float64, np.float32))

PROCESS_BYTES = 1 << 30
"""What a process takes whatever its data: Python, the libraries, the compiled kernels and the threads' stacks."""

OWN_PROCESS_BYTES = 1 << 28
"""What the process of a search for a prior takes whatever its data (``own_process``): Python, the libraries and the kernels it uses."""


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
    the models have, ``traits`` the most models of one set, and ``tables`` whether the host holds the pieces' correlations, as it does unless one card has them.
    A curvature's ``columns``, its ``strong`` records and its ``products`` are known only once a fit has run."""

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
    columns: int = CURVATURE_COLUMNS
    strong: int = CURVATURE_STRONG
    products: int = CURVATURE_PRODUCTS

    @property
    def records(self) -> int:
        return sum(self.chromosomes)


class Learning(NamedTuple):
    """What decides, beside a ``FitSize``, the memory of measured traits whose laws are learned from samples: ``starts`` laws a trait of ``chains`` each, the most ``columns`` of a law
    (``annotation_design.most_law_columns``), the chains that ``sampling`` a posterior takes, and how many ``traits`` are in the same reads. Only cards ask how many of them are ``lacked`` by some
    of the group's people: these have tables and covariates of their own there, one for all laws of a trait."""

    starts: int
    chains: int
    columns: int
    sampling: int
    traits: int = 1
    lacked: int = 0

    def of(self, traits: int) -> Learning:
        """With so many ``traits`` in the same reads, those that some people lack among them."""
        return self._replace(traits=traits, lacked=min(self.lacked, traits))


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


def once_bytes(size: FitSize, columns: int = 1) -> int:
    """What all fits of the group share: the sums of a product, which has at most so many ``columns``, and the look at the end of a solve are one fit's at a time."""
    shared = sums_bytes(size.people, columns) + look_bytes(min(PIECE, size.records))
    return unasked_bytes(size) + size.genotypes + shared + (table_bytes(size.records, size.people) if size.tables else 0)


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
    """What a model holds while its modes are searched by ``orders``, ``beside`` at a time."""
    covariates = _covariates(size, on_card)
    searched = fit_bytes(size.records, size.people, covariates, 2 + orders, on_card) + (beside - 1) * order_bytes(size.records, size.people, covariates, on_card)
    return searched + _FLOAT_BYTES * len(_PRIOR_ARRAYS) * size.records


def peak_bytes(size: FitSize, orders: int, seats: int = 1, beside: int = 1, on_card: bool = False) -> int:
    """The most that fits hold at once, ``seats`` of them side by side with ``beside`` orders each at a time. How many come after each other doesn't
    matter: a finished one stays in its file (``saved_fit``)."""
    # Beside others on the processors each has a process, for as long as the group runs.
    processes = seats if seats > 1 and not on_card else 0
    searching = seats * search_bytes(size, on_card) + curvature_bytes(size, on_card)
    # A set's models come after each other, so no more sets are held than there are fits side by side.
    return once_bytes(size) + processes * OWN_PROCESS_BYTES + min(seats, size.sets) * set_bytes(size) + design_bytes(size) + max(searching, seats * modes_bytes(size, orders, beside, on_card))


def learned_bytes(size: FitSize, learning: Learning, on_card: bool = False) -> int:
    """The most that fits hold at once whose laws are learned, ``learning.traits`` of them in the same reads. ``on_card`` the host has no chains and no tables, only
    what those on the cards tell it: all their effects as they stand, the sums of their halves, and their laws."""
    records, people = size.records, size.people
    shared = size._replace(tables=size.tables and not on_card, annotations=learning.columns + 1)  # the columns, and each record's own scale
    starts, chains, nodes = learning.starts, learning.starts * learning.chains, 1 + SPREAD.size
    learned, sampled = (laws_bytes(starts, records, learning=still) for still in (True, False))
    summing = summing_bytes(starts, records)
    if on_card:
        sampled += summing + _SINGLE_BYTES * learning.sampling * records
    else:
        learned += chains_bytes(chains, records, people, nodes, NUMBERS)
        # The chains that learned are gone when the others are made. Where they stood is held until these have it, and their sums come later.
        sampled += chains_bytes(learning.sampling, records, people, nodes) + max(standing_bytes(chains, records, people), summing)
    # While a piece is drawn each trait can have a table of its own people's correlations.
    drawn = np.dtype(np.int16).itemsize * min(PIECE, records) ** 2 if shared.tables else 0
    traits = learning.traits * (fit_bytes(records, people, _covariates(size, on_card), 1, on_card) + max(learned, sampled) + drawn)
    known = (_FLOAT_BYTES + learning.columns) * records  # once for all traits (``LawColumns``): the length, and no more than a byte for each column of an annotation
    made = _FLOAT_BYTES * len(_COLUMN_STEPS) * records
    sets = min(size.sets, learning.traits) * (set_bytes(shared) + explained_bytes(records, size.covariates))
    together = learning.traits * max(chains, learning.sampling)  # the chains in one product
    # A group's only set has its columns before the first law is learned.
    return once_bytes(shared, together) + known + sets + (made + traits if size.sets > 1 else max(made, traits))


def learned_on_card_bytes(size: FitSize, learning: Learning, cards: int) -> int:
    """The bytes on each of so many ``cards`` of fits whose laws are learned there, ``learning.traits`` of them in the same reads (``card_fits``), beside genotypes that give way. The most is held
    while the chains that sample are copied from those that learned, or later, when they have their sums."""
    people, records, laws = size.people, size.records, learning.starts * learning.traits

    def chains(each: int, summed: int, numbers: int = 0) -> int:
        return sampler_bytes(people, records, size.covariates, laws, each, summed, numbers=numbers, lacked=learning.lacked, cards=cards)

    sampling, means = learning.sampling // learning.starts, 2 * _SINGLE_BYTES * laws * records
    copying = chains(learning.chains, 0, NUMBERS) + means + chains(sampling, 0)
    # A law goes by the frequencies among its trait's own people, so each set of people has columns of its own, and each record's scale.
    columns = _SINGLE_BYTES * min(size.sets, learning.traits) * (learning.columns + 1) * records
    on_their_way = 2 * PIECE * people // 4  # two pieces of the genotypes, a quarter of a byte each
    laid_out = laid_out_bytes(people, records, size.covariates, learning.traits * max(learning.starts * learning.chains, learning.sampling), cards)
    return laid_out + columns + on_their_way + 2 * LIBRARIES_BYTES + max(copying, chains(sampling, 1))


def learned_within(size: FitSize, limit: int, learning: Learning, cards: int = 0, on_each: int = 0) -> Learning:
    """``learning`` with as many traits in the same reads, or as many fewer as it takes for the peak to stay below ``limit`` on the host and below ``on_each`` of so many ``cards``."""
    while learning.traits > 1 and (learned_bytes(size, learning, cards > 0) > limit or cards and learned_on_card_bytes(size, learning, cards) > on_each):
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


def require_learned(size: FitSize, learning: Learning, free: int, on_card: bool = False) -> None:
    """TooLittleMemory where not even one trait at a time fits into ``free`` bytes of the host while its law is learned and its posterior sampled."""
    _within(size, learned_bytes(size, learning.of(1), on_card), free, "the host's memory beside the card" if on_card else "memory")


def _within(size: FitSize, needed: int, free: int, whose: str) -> None:
    if needed > free:
        raise TooLittleMemory(
            f"{size.people:,} people and {size.records:,} records need {needed / GB:.1f} GB of {whose} for a trait, and {free / GB:.1f} GB are free. "
            f"What would fit: a machine with {math.ceil(needed / GB)} GB free"
        )
