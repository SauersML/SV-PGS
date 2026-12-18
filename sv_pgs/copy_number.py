"""Integer copy number as a store column: its code scale, its origin and its values.

A multi-copy CNV (PDXDC1, KANSL1, WASH3P) has more than three integer states, so it is no ALT count. Such a record
(``VariantClass.COPY_NUMBER``) is stored as value = CN - modal CN, through the store's per-record decode

    value = code / codes_per_unit + value_origin,

with codes_per_unit = floor(MAXIMUM_CODE / max CN), the largest scale at which its highest copy number fits a code, so that every
integer copy number is exact, and value_origin = -modal CN. An ALT count has CODES_PER_DOSAGE and 0.

Code on standardized columns (Stage 0, the fit, scoring) needs neither number; only code that reads values in their own units does."""

from __future__ import annotations

import numpy as np

from sv_pgs._typing import I64Array, NDArray, U8Array
from sv_pgs.code_arrays import MAXIMUM_CODE
from sv_pgs.dosage_store import CODES_PER_DOSAGE


def modal_copy_numbers(copy_numbers: NDArray, called: NDArray) -> I64Array:
    """Each record's most frequent called copy number, the smallest among ties.

    ``copy_numbers`` and ``called`` are [records, samples]; a record with no call
    has no mode and is refused.
    """
    values = np.asarray(copy_numbers)
    observed = np.asarray(called, dtype=bool)
    if values.dtype.kind not in "iu" or values.ndim != 2 or observed.shape != values.shape:
        raise ValueError("modal_copy_numbers needs integer copy numbers [records, samples] and a call mask of that shape.")
    if not np.all(observed.any(axis=1)):
        raise ValueError("every copy-number record needs at least one called sample.")
    if values.size and (int(values[observed].min()) < 0 or int(values[observed].max()) > MAXIMUM_CODE):
        raise ValueError(f"copy numbers must lie in [0, {MAXIMUM_CODE}].")
    counts = np.zeros((values.shape[0], MAXIMUM_CODE + 1), dtype=np.int64)
    rows = np.broadcast_to(np.arange(values.shape[0])[:, None], values.shape)
    np.add.at(counts, (rows[observed], values[observed].astype(np.int64)), 1)
    return np.argmax(counts, axis=1).astype(np.int64)


def copy_number_codes_per_unit(maximum_copy_numbers: NDArray) -> U8Array:
    """floor(MAXIMUM_CODE / max CN) codes per copy: every integer copy number up to the maximum is exact."""
    maximum = np.asarray(maximum_copy_numbers, dtype=np.int64)
    if np.any(maximum < 0) or np.any(maximum > MAXIMUM_CODE):
        raise ValueError(f"a copy-number record's maximum copy number must lie in [0, {MAXIMUM_CODE}].")
    return (MAXIMUM_CODE // np.maximum(maximum, 1)).astype(np.uint8)


def allele_count_decode(record_count: int) -> tuple[U8Array, I64Array]:
    """The (codes_per_unit, value_origin) of ALT-count records: DS = code / 127."""
    return np.full(record_count, CODES_PER_DOSAGE, dtype=np.uint8), np.zeros(record_count, dtype=np.int64)
