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
from collections.abc import Callable
from typing import NamedTuple

import numpy as np

from sv_pgs.band_solve import RANK
from sv_pgs.card_sampler import laid_out_bytes, sampler_bytes
from sv_pgs.compute_budget import LIBRARIES_BYTES
from sv_pgs.dosage_store import VariantTable
from sv_pgs.effect_law import SPREAD
from sv_pgs.full_data_fit import fit_bytes, order_bytes, solve_bytes, turn_bytes
from sv_pgs.law_learning import NUMBERS, laws_bytes, learning_save_bytes, standing_bytes
from sv_pgs.memory_broker import HOST_PIECE_BYTES, TooLittleMemory
from sv_pgs.piece_chains import chains_bytes, explained_bytes, widest_set
from sv_pgs.piece_sweeps import PIECE, drawing_bytes, table_bytes
from sv_pgs.posterior_chains import sampling_save_bytes, summing_bytes
from sv_pgs.progress import GB
from sv_pgs.shared_rows import sums_bytes
from sv_pgs.store_block_source import BLOCK_RECORDS
from sv_pgs.trait_data import trait_bytes

_FLOAT_BYTES, _SINGLE_BYTES = (np.dtype(kind).itemsize for kind in (np.float64, np.float32))

# Chosen by hand: 1 GB: measured (benchmarks.held_memory --plain); replaced once the process's own memory is read before a fit and its compiled kernels' is
# counted.
PROCESS_BYTES = 1 << 30
"""What a process takes whatever its data: Python, the libraries, the compiled kernels and the threads' stacks."""

# Chosen by hand: 256 MB: a guess until the first groups have said what theirs hold (their progress lines).
OWN_PROCESS_BYTES = 1 << 28
"""What the process of a search for a prior takes whatever its data (``own_process``): Python, the libraries and the kernels it uses."""


# Chosen by hand: the most of 2,449 measured solves; replaced once a curvature's columns are made in pieces and no longer held for every record.
CURVATURE_COLUMNS = 189
"""The most columns that one of 2,449 curvatures was solved for."""

# Chosen by hand: the most of 1,336 solves over the records; to be replaced by what fits with the solve over the people have.
CURVATURE_STRONG = 242
"""The most records that one of 1,336 curvatures solved for by themselves, each with a column over the people beside the others. They were solved over the records; how many a long
fit has where the solve is over the people isn't known yet."""

# Chosen by hand: three times the most of 2,449 solves over the records; to be replaced by what fits with the solve over the people take.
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
_SWEPT_ARRAYS = ("its divergence", "its mean", "its variance", "its shift")
"""What a save of a search copies once a record (``piece_sweeps.PieceSweeps.standing``)."""

_MODEL_ARRAYS = ("its row in the store", "its mean", "its scale", "its coefficient", "its posterior mean", "its variance", "how often it is above 0", "its prior variance")
"""What a finished model has in its file once a record, beside its draws (``fast_scoring.ScoringModel``)."""

# Chosen by hand: 400. With a million records each further trait took .29 to .39 GB more than all its arrays that are counted here; to be replaced by the arrays or the allocator's share that it is.
_NOT_FOUND_YET = 400
"""The bytes a record that a trait whose law is learned holds beside what is counted by name. Whether they grow with the records isn't known yet, so they are taken to."""


class FitSize(NamedTuple):
    """What decides the memory of a group's fits: ``genotypes`` are the bytes of the packed codes, ``on_memory`` or in the run's folder (``placed``), and ``places`` those that say where each
    record's are (``shared_codes.Held``), ``table`` those of the store's table of records,
    ``annotations`` the most columns that the prior's annotations can have, ``chromosomes`` the records of each, ``sets`` how many different sets of people and covariates
    the models have, ``traits`` the most models of one set, and ``tables`` whether the host holds the pieces' correlations, as it does without a card. ``filed``: how many draws a model has in the
    run's folder where that lies in memory itself, and 0 where it is on a disk; and ``models`` how many the folder has in the end.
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
    places: int = 0
    on_memory: bool = False
    filed: int = 0
    models: int = 0
    columns: int = CURVATURE_COLUMNS
    strong: int = CURVATURE_STRONG
    products: int = CURVATURE_PRODUCTS

    @property
    def records(self) -> int:
        return sum(self.chromosomes)


class Learning(NamedTuple):
    """What decides, beside a ``FitSize``, the memory of measured traits whose laws are learned from samples: ``starts`` laws a trait of ``chains`` each, the most ``columns`` of a law
    (``annotation_design.most_law_columns``), the chains that ``sampling`` a posterior takes, and how many ``traits`` are in the same reads. They have so many different sets of people of their ``own``
    beside that of everybody."""

    starts: int
    chains: int
    columns: int
    sampling: int
    traits: int = 1
    own: int = 0

    def of(self, traits: int) -> Learning:
        """With so many ``traits`` in the same reads."""
        return self._replace(traits=traits)


def table_size(table: VariantTable) -> int:
    """The bytes of a store's table of records, with its annotations."""
    values = [getattr(table, field.name) for field in dataclasses.fields(table)]
    return sum(int(array.nbytes) for array in (*values, *table.annotations.values()) if isinstance(array, np.ndarray))


# Chosen by hand: .1. In five large fits the count was 3 to 26 % above the most that they held, and other programs may take some of what is free now. It can go once the system gives a fit its memory for good.
SPARE = 0.1
"""How much more than a fit's count has to be free for its genotypes to lie in memory."""


def placed(size: FitSize, needed: Callable[[FitSize], int], free: int, room: int) -> FitSize:
    """``size`` with the genotypes in memory where a trait has room beside them, all its tables among what it has ``needed``, and else in a file, for which the disk has ``room``. A read of four traits
    took a tenth longer from there. Whether many traits, for more of which there is room side by side then, end sooner that way isn't measured yet. A disk without room leaves them in memory if that holds them at all."""
    inside = size._replace(on_memory=True)
    spare = SPARE if size.genotypes <= room else 0.0
    return inside if (1.0 + spare) * needed(inside) <= free else size._replace(on_memory=False)


def coming_bytes(size: FitSize) -> int:
    """The codes of the block that is at work and of those that come next, less than two of the widest (``StoreGenotypeBlockSource``): the system has them in memory, and without that room a fit would
    wait for the disk."""
    return 0 if size.on_memory else min(size.genotypes, (1 + 2) * BLOCK_RECORDS * -(-size.genotypes // size.records))


def held_genotypes_bytes(size: FitSize) -> int:
    """What a fit asks the ledger for to have its genotypes (``TrainingCodes``)."""
    return size.places + (size.genotypes if size.on_memory else 0)


def unasked_bytes(size: FitSize) -> int:
    """What all fits of the group share and no part of the package asks the ledger for."""
    return PROCESS_BYTES + size.threads * HOST_PIECE_BYTES + size.table + _FLOAT_BYTES * len(_RECORD_ARRAYS) * size.records + coming_bytes(size)


def set_bytes(size: FitSize) -> int:
    """What the models of one set of people and covariates share (``_OWN_ARRAYS``)."""
    return _FLOAT_BYTES * (len(_OWN_ARRAYS) + size.traits + size.annotations) * size.records


def design_bytes(size: FitSize) -> int:
    """What a set's annotations take while they are made. A group's only set is made before its first fit."""
    return _FLOAT_BYTES * len(_DESIGN_ARRAYS) * size.annotations * size.records if size.sets > 1 else 0


def once_bytes(size: FitSize, columns: int = 1) -> int:
    """What all fits of the group share: the sums of a product, which has at most so many ``columns``, are one fit's at a time."""
    return unasked_bytes(size) + held_genotypes_bytes(size) + sums_bytes(size.people, columns) + (table_bytes(size.records) if size.tables else 0)


def folder_bytes(size: FitSize, seats: int, saved: int) -> int:
    """What the files of the run's folder take of the memory where they lie in it: the genotypes once more and Stage 0 of the group and of each set, for a fit that is taken up again; every model once it is
    finished; and of each of ``seats`` fits its draws, twice where some records are none of its own, and two saves of so many bytes with the draws in them, for one is whole before the last one goes."""
    if not size.filed:
        return 0
    draws, stage0 = np.dtype(np.float32).itemsize * size.filed * size.records, _FLOAT_BYTES * len(_STAGE0_ARRAYS) * size.records
    return size.genotypes + size.places + (1 + size.sets) * stage0 + size.models * (draws + _FLOAT_BYTES * len(_MODEL_ARRAYS) * size.records) + 2 * seats * (draws + saved + draws)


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
    saved = _FLOAT_BYTES * (len(_SWEPT_ARRAYS) * size.records + size.people)
    copied = 0 if on_card else saved  # one fit's at a time (``fit_journal``)
    # A set's models come after each other, so no more sets are held than there are fits side by side.
    return once_bytes(size) + folder_bytes(size, seats, saved) + copied + processes * OWN_PROCESS_BYTES + min(seats, size.sets) * set_bytes(size) + design_bytes(size) + max(searching, seats * modes_bytes(size, orders, beside, on_card))


def learned_bytes(size: FitSize, learning: Learning, on_card: bool = False) -> int:
    """The most that fits hold at once whose laws are learned, ``learning.traits`` of them in the same reads. ``on_card`` the host has no chains, no tables and nothing of what covariates explain, only
    what those on the cards tell it: all their effects as they stand, the sums of their halves, and their laws."""
    records, people = size.records, size.people
    own = size._replace(annotations=2)  # each record's frequency and scale among the set's people
    tables = size.tables and not on_card
    starts, chains, nodes = learning.starts, learning.starts * learning.chains, 1 + SPREAD.size
    learned, summing = laws_bytes(starts, records), summing_bytes(starts, records)
    if on_card:
        sampled = laws_bytes(starts, records) + summing + _SINGLE_BYTES * learning.sampling * records
    else:
        learned += chains_bytes(chains, records, people, nodes, NUMBERS)
        # The chains that learned are gone when the others are made. Where they stood is held until these have it, and their sums come later.
        sampled = chains_bytes(learning.sampling, records, people, nodes) + max(standing_bytes(chains, records, people), summing)
    # While a piece is drawn each trait can have a table of its own people's correlations.
    drawn = drawing_bytes(records) if tables else 0
    # Each fit has a thread of its own, which works by pieces as the others do.
    traits = learning.traits * (trait_bytes(records, people) + HOST_PIECE_BYTES + max(learned, sampled) + drawn + _NOT_FOUND_YET * records)
    known = _FLOAT_BYTES * (learning.columns - 1) * records  # once for all traits (``LawColumns.others``)
    made = _FLOAT_BYTES * len(_COLUMN_STEPS) * records
    sets = min(size.sets, learning.traits) * (set_bytes(own) + (0 if on_card else explained_bytes(records, size.covariates, people)))
    saved = max(learning_save_bytes(chains, records, people), sampling_save_bytes(records, people))  # one trait's at a time (``fit_journal``)
    together = widest_set(max(chains, learning.sampling), learning.traits)  # the chains in one product
    # A group's only set has its columns before the first law is learned.
    return once_bytes(size._replace(tables=tables), together) + folder_bytes(size, learning.traits, saved) + saved + known + sets + (made + traits if size.sets > 1 else max(made, traits))


def kept_bytes(size: FitSize, learning: Learning, on_card: bool = False) -> int:
    """What the tables among the traits' own people take beside ``learned_bytes`` where all of them stay. No fit needs that: without it they are made again at every read (``piece_sweeps._Tables``)."""
    return min(learning.own, learning.traits) * table_bytes(size.records) if size.tables and not on_card else 0


def learned_on_card_bytes(size: FitSize, learning: Learning, cards: int) -> int:
    """The bytes on each of so many ``cards`` of fits whose laws are learned there, ``learning.traits`` of them in the same reads (``card_fits``), beside genotypes that give way. The most is held
    while the chains that sample are copied from those that learned."""
    people, records, laws = size.people, size.records, learning.starts * learning.traits

    def chains(each: int, numbers: int = 0) -> int:
        return sampler_bytes(people, records, size.covariates, laws, each, 0, numbers=numbers, lacked=min(learning.own, learning.traits), cards=cards)

    copying = chains(learning.chains, NUMBERS) + chains(learning.sampling // learning.starts)
    # Each set of people has each record's frequency and scale among them, and all have the other columns.
    columns = _SINGLE_BYTES * (learning.columns - 1 + 2 * min(size.sets, learning.traits)) * records
    on_their_way = PIECE * people // 2  # two pieces of the genotypes, at a quarter of a byte for each
    laid_out = laid_out_bytes(people, records, size.covariates, learning.traits * max(learning.starts * learning.chains, learning.sampling), cards)
    return laid_out + columns + on_their_way + 2 * LIBRARIES_BYTES + copying


def learned_within(size: FitSize, limit: int, learning: Learning, cards: int = 0, on_each: int = 0) -> Learning:
    """``learning`` with as many traits in the same reads, or as many fewer as it takes for the peak to stay below ``limit`` with all tables kept, and below ``on_each`` of so many ``cards``. To make a
    trait's again at every read takes far longer than a read of its own for another one, so only a trait by itself does that."""
    def fits() -> bool:
        host = learned_bytes(size, learning, cards > 0) + kept_bytes(size, learning, cards > 0)
        return host <= limit and (not cards or learned_on_card_bytes(size, learning, cards) <= on_each)

    while learning.traits > 1 and not fits():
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
