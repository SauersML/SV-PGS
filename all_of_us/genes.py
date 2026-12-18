"""What the records of a run's store do to genes, as its fit, its effects tables and the comparison with other tools read it."""

from __future__ import annotations

import dataclasses
from itertools import product

import numpy as np

from all_of_us.direct_sv import ROW_SOURCE, ROW_SOURCES
from all_of_us.run import Run
from all_of_us.sites import strata_replaced_bases
from sv_pgs._typing import I64Array, U8Array
from sv_pgs.dosage_store import DosageStore, VariantTable
from sv_pgs.known_genes import add_gene_columns
from sv_pgs.variant_typing import REPLACED_BASE, replaced_bases

_CODES = np.zeros((256, 256), dtype=np.uint8)
"""``replaced_bases`` of a REF and an ALT of one letter each, by the letters' bytes."""
for _ref, _alt in product("ACGTacgt", repeat=2):
    _CODES[ord(_ref), ord(_alt)] = replaced_bases([_ref], [_alt])[0]


_ENDING = ":A:C"
"""How an ID ends that names two alleles of one base each."""


def named_replaced_bases(table: VariantTable, rows: I64Array) -> U8Array:
    """``replaced_bases`` of the records at ``rows`` whose IDs end in :REF:ALT, as the store names a plain file's record that has no ID, and 0 of the others."""
    codes = np.zeros(rows.size, dtype=np.uint8)
    ends = np.asarray(table.id_offsets)[rows + 1]
    single = np.flatnonzero((np.asarray(table.ref_length)[rows] == 1) & (np.asarray(table.alt_length)[rows] == 1) & (ends - np.asarray(table.id_offsets)[rows] >= len(_ENDING)))
    before_ref, ref, before_alt, alt = (table.id_bytes[ends[single] - back] for back in range(len(_ENDING), 0, -1))
    codes[single] = np.where((before_ref == ord(":")) & (before_alt == ord(":")), _CODES[ref, alt], 0)
    return codes


def with_genes(run: Run, store: DosageStore) -> DosageStore:
    """``run``'s opened final ``store``, its table with the columns that say what each record does to genes (``add_gene_columns``; GRCh38, as every public
    file that the store is made from). What one replaced base does to a protein takes both bases. The store step keeps only their lengths, so they come from the
    popped batches' strata sidecars, or from a plain file's IDs. A direct row replaces none. The store on the disk stays as it is."""
    table, popped = store.variant_table, run.config.popped
    imputed = np.ones(table.variant_count, dtype=bool) if ROW_SOURCE not in table.annotations else np.asarray(table.annotations[ROW_SOURCE]) == ROW_SOURCES.index("imputed")
    codes = np.zeros(table.variant_count, dtype=np.uint8)
    for chromosome, start, stop in zip(store.chromosomes, store.chromosome_starts[:-1].tolist(), store.chromosome_starts[1:].tolist()):
        rows = start + np.flatnonzero(imputed[start:stop])
        codes[rows] = named_replaced_bases(table, rows) if popped is None else strata_replaced_bases(popped.strata_directory, chromosome, np.asarray(table.position)[rows])
    store.variant_table = dataclasses.replace(table, annotations=table.annotations | {REPLACED_BASE: codes})
    add_gene_columns(store)
    return store
