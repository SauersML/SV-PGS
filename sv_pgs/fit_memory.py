"""How much of the host's memory the fits of a group take, before the first of them starts.

What grows with the people or the records is counted from the names of the arrays, which stand beside the code that makes them. What a process takes for itself is measured.
The peak is where a posterior's chains have their sums, or where few of these go on from many that learned the law (``learned_bytes``)."""

from __future__ import annotations

import dataclasses
import math
from typing import NamedTuple

import numpy as np

from sv_pgs.dosage_store import VariantTable
from sv_pgs.effect_law import SPREAD
from sv_pgs.law_learning import NUMBERS, laws_bytes, learning_save_bytes, standing_bytes
from sv_pgs.memory_broker import HOST_PIECE_BYTES, TooLittleMemory
from sv_pgs.piece_chains import chains_bytes, explained_bytes, widest_set
from sv_pgs.piece_sweeps import PIECE, own_table_bytes, table_bytes
from sv_pgs.posterior_chains import sampling_save_bytes, summing_bytes
from sv_pgs.progress import GB
from sv_pgs.shared_rows import sums_bytes
from sv_pgs.store_block_source import BLOCK_RECORDS
from sv_pgs.trait_data import trait_bytes

_FLOAT_BYTES = np.dtype(np.float64).itemsize

# Chosen by hand: 1 GB: measured (benchmarks.held_memory --plain); replaced once the process's own memory is read before a fit and its compiled kernels' is
# counted.
PROCESS_BYTES = 1 << 30
"""What a process takes whatever its data: Python, the libraries, the compiled kernels and the threads' stacks."""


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
    "codes per unit", "its scale beside the group's", "class among the group's", "order of the group's classes", "its frequency", "its scale among the set's people",
)
"""What the models of one set of people and covariates hold a record of its Stage 0 and of what their laws are learned over, beside a score for each of
its traits."""
_COLUMN_STEPS = ("the frequency", "the scale", "the variance over the reliability", "a column on its way to its place")
"""What a set's columns of its laws take while they are filled, beside themselves (``annotation_design.LawColumns.at``)."""


class FitSize(NamedTuple):
    """What decides the memory of a group's fits: ``genotypes`` are the bytes of the packed codes in the run's folder, which is ``on_memory`` where that has no disk, and ``places`` those that say
    where each record's are (``shared_codes.Held``), ``table`` those of the store's table of records,
    ``chromosomes`` the records of each, ``sets`` how many different sets of people and covariates
    the models have, ``traits`` the most models of one set, and ``tables`` whether the host holds the pieces' correlations, as it does without a card."""

    people: int
    covariates: int
    genotypes: int
    table: int
    chromosomes: tuple[int, ...]
    threads: int
    sets: int = 1
    traits: int = 1
    tables: bool = True
    places: int = 0
    on_memory: bool = False

    @property
    def records(self) -> int:
        return sum(self.chromosomes)


class Learning(NamedTuple):
    """What decides, beside a ``FitSize``, the memory of traits whose laws are learned from samples: ``starts`` laws a trait of ``chains`` each, the most ``columns`` of a law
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
    return _FLOAT_BYTES * (len(_OWN_ARRAYS) + size.traits) * size.records


def once_bytes(size: FitSize, columns: int = 1) -> int:
    """What all fits of the group share: the sums of a product, which has at most so many ``columns``, are one fit's at a time."""
    return unasked_bytes(size) + held_genotypes_bytes(size) + sums_bytes(size.people, columns) + (table_bytes(size.records, size.people) if size.tables else 0)


def learned_bytes(size: FitSize, learning: Learning) -> int:
    """The most that fits hold at once whose laws are learned, ``learning.traits`` of them in the same reads."""
    records, people = size.records, size.people
    starts, chains, nodes = learning.starts, learning.starts * learning.chains, 1 + SPREAD.size
    learned = chains_bytes(chains, records, people, nodes, NUMBERS) + laws_bytes(starts, records, learning=True)
    # The chains that learned are gone when the others are made. Where they stood is held until these have it, and their sums come later.
    beside = max(standing_bytes(chains, records, people), summing_bytes(starts, records))
    sampled = chains_bytes(learning.sampling, records, people, nodes) + laws_bytes(starts, records, learning=False) + beside
    # While a piece is drawn each trait can have a table of its own people's correlations.
    drawn = np.dtype(np.int16).itemsize * min(PIECE, records) ** 2 if size.tables else 0
    # Each fit has a thread of its own, which works by pieces as the others do.
    traits = learning.traits * (trait_bytes(records, people) + HOST_PIECE_BYTES + max(learned, sampled) + drawn)
    known = _FLOAT_BYTES * (learning.columns - 1) * records  # once for all traits (``LawColumns.others``)
    made = _FLOAT_BYTES * len(_COLUMN_STEPS) * records
    sets = min(size.sets, learning.traits) * (set_bytes(size) + explained_bytes(records, size.covariates))
    saved = max(learning_save_bytes(starts, chains, records, people), sampling_save_bytes(records, people))  # one trait's at a time (``fit_journal``)
    together = widest_set(max(chains, learning.sampling), learning.traits)  # the chains in one product
    # A group's only set has its columns before the first law is learned.
    return once_bytes(size, together) + saved + known + sets + (made + traits if size.sets > 1 else max(made, traits))


def kept_bytes(size: FitSize, learning: Learning) -> int:
    """What the tables among the traits' own people take beside ``learned_bytes`` where all of them stay. No fit needs that: without it they are made again at every read (``piece_sweeps._Tables``)."""
    return min(learning.own, learning.traits) * own_table_bytes(size.records) if size.tables else 0


def learned_within(size: FitSize, limit: int, learning: Learning) -> Learning:
    """``learning`` with as many traits in the same reads, or as many fewer as it takes for the peak to stay below ``limit`` with all tables kept. To make a trait's again at every read takes far longer than
    a read of its own for another one, so only a trait by itself does that."""
    while learning.traits > 1 and learned_bytes(size, learning) + kept_bytes(size, learning) > limit:
        learning = learning.of(learning.traits - 1)
    return learning


def require_learned(size: FitSize, learning: Learning, free: int) -> None:
    """TooLittleMemory where not even one trait at a time fits into ``free`` bytes of the host while its law is learned and its posterior sampled."""
    _within(size, learned_bytes(size, learning.of(1)), free, "memory")


def _within(size: FitSize, needed: int, free: int, whose: str) -> None:
    if needed > free:
        raise TooLittleMemory(
            f"{size.people:,} people and {size.records:,} records need {needed / GB:.1f} GB of {whose} for a trait, and {free / GB:.1f} GB are free. "
            f"What would fit: a machine with {math.ceil(needed / GB)} GB free"
        )
