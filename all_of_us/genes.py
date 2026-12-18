"""What the records of a run's store do to genes, as its fit, its effects tables and the comparison with other tools read it."""

from __future__ import annotations

import dataclasses
from itertools import product
import logging

import numpy as np

from all_of_us.direct_sv import ROW_SOURCE, ROW_SOURCES
from all_of_us.run import Run
from all_of_us.sites import strata_replaced_bases
from sv_pgs._typing import I64Array, U8Array
from sv_pgs.dosage_store import DosageStore, VariantTable
from sv_pgs.function_annotations import GENE_CHANGES
from sv_pgs.gene_changes import CODING_BASE, OTHER_PROTEIN, SAME_PROTEIN
from sv_pgs.known_genes import add_gene_columns
from sv_pgs.variant_typing import REPLACED_BASE, replaced_bases

LOGGER = logging.getLogger(__name__)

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


def _require_the_genome(store: DosageStore, codes: U8Array, from_strata: bool) -> None:
    """Say how many records' bases are known (``codes``), and in how many coding places REF is the genome's base. A known base stays a ``CODING_BASE`` only where it isn't;
    a stop counts in neither, since what costs a copy can lie beside the coding sequence. Where a chromosome's sidecar disagrees more often than not, its positions
    are of another genome build, and nothing said of genes would be true. An ID is only a name, which can have its alleles the other way round: that is no reason to stop."""
    table = store.variant_table
    changes, right = np.asarray(table.annotations["gene_change"]), [GENE_CHANGES.index(change) for change in (SAME_PROTEIN, OTHER_PROTEIN)]
    agree, differ = (codes > 0) & np.isin(changes, right), (codes > 0) & (changes == GENE_CHANGES.index(CODING_BASE))
    LOGGER.info(
        "workspace pipeline: the bases of %d of %d records with one letter for one are known; in coding sequences %d of %d have the genome's as REF",
        np.count_nonzero(codes), np.count_nonzero((np.asarray(table.ref_length) == 1) & (np.asarray(table.alt_length) == 1)), agree.sum(), agree.sum() + differ.sum(),
    )
    for chromosome, start, stop in zip(store.chromosomes, store.chromosome_starts[:-1].tolist(), store.chromosome_starts[1:].tolist()):
        same, other = int(agree[start:stop].sum()), int(differ[start:stop].sum())
        if from_strata and other > same:
            raise ValueError(
                f"{chromosome}: {other} of {same + other} records that change one letter of a coding sequence have another REF than GRCh38 has there. "
                "The imputed files are of another genome build; lift them over to GRCh38 before the store is made."
            )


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
    _require_the_genome(store, codes, popped is not None)
    return store
