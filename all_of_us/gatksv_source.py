"""A GATK-SV VCF as a genotype source for the dosage store: per kept record one small integer per sample and a no-call mask.

- A **copy-number record** (SVTYPE CNV or FILTER MULTIALLELIC) carries the copy number from FORMAT/CN, else RD_CN, with that
  field's phred quality (CNQ, RD_GQ). Its GT is a placeholder.
- **Every other record** carries its ALT allele count from GT. A call with any missing allele is a no-call.

No-calls stay a mask, which the store rows fill (``gatksv_store_rows``): the All of Us release turns uncertain carriers into
no-calls, so missingness depends on the genotype. Samples keep the call set's own IDs. The crosswalk joins them to the
store's samples, never a match of names.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Any, Iterator

import numpy as np
from cyvcf2 import VCF

from sv_pgs._typing import BoolArray, F64Array, I64Array, U8Array, U16Array
from sv_pgs.config import VariantClass
from sv_pgs.dosage_store import MAXIMUM_CODE
from sv_pgs.variant_typing import variant_class_and_length

PASSING_FILTER = "PASS"
COPY_NUMBER_FILTER = "MULTIALLELIC"
# Each copy-number field with the FORMAT field holding its phred quality, in the order a sample's copy number is taken.
COPY_NUMBER_FIELDS = (("CN", "CNQ"), ("RD_CN", "RD_GQ"))
MISSING_QUALITY = int(np.iinfo(np.uint16).max)
"""``GatksvBlock.quality`` where a sample's copy number has no quality, and on every ALT-count record."""


@dataclass(frozen=True, slots=True)
class GatksvBlock:
    """Kept records of one read, columnar, in file order.

    ``values`` [records, samples] are ALT allele counts (0..2), or copy numbers (0..254) where ``is_copy_number``, and 0 at a
    ``no_call``; ``quality`` is a copy number's phred quality or MISSING_QUALITY. ``alts`` joins a record's ALT alleles by
    commas. ``svtypes`` is the token a record was typed with, CNV for every copy-number record."""

    chromosomes: tuple[str, ...]
    positions: I64Array
    ends: I64Array
    lengths: F64Array
    variant_ids: tuple[str, ...]
    refs: tuple[str, ...]
    alts: tuple[str, ...]
    svtypes: tuple[str, ...]
    variant_classes: tuple[VariantClass, ...]
    is_copy_number: BoolArray
    values: U8Array
    no_call: BoolArray
    quality: U16Array

    @property
    def record_count(self) -> int:
        return int(self.positions.shape[0])

    def aligned_to_store_samples(self, source_columns: I64Array) -> GatksvBlock:
        """This block with one column per store sample, in store order. A sample the call set does not carry is a no-call:
        column -1 of ``sample_crosswalk.source_columns_for_store_samples``."""
        present = source_columns >= 0

        def aligned(values: Any, absent: int) -> Any:
            columns = np.full((self.record_count, source_columns.shape[0]), absent, dtype=values.dtype)
            columns[:, present] = values[:, source_columns[present]]
            return columns

        return replace(
            self, values=aligned(self.values, 0), no_call=aligned(self.no_call, 1), quality=aligned(self.quality, MISSING_QUALITY)
        )


_COLUMN_TYPES = {
    "positions": np.int64, "ends": np.int64, "lengths": np.float64, "is_copy_number": np.bool_, "values": np.uint8, "no_call": np.bool_,
    "quality": np.uint16,
}
"""The dtypes of ``GatksvBlock``'s array columns; its other columns are tuples of strings and classes."""


def _block(records: list[tuple[Any, ...]]) -> GatksvBlock:
    """The block of ``records``, each one's values in ``GatksvBlock``'s field order."""
    return GatksvBlock(*(
        np.asarray(column, dtype=_COLUMN_TYPES[field.name]) if field.name in _COLUMN_TYPES else column
        for field, column in zip(fields(GatksvBlock), zip(*records))
    ))


def _filter_values(record: Any) -> tuple[str, ...]:
    # cyvcf2 reports both PASS and "." as None.
    raw_filter = record.FILTER
    return (PASSING_FILTER,) if raw_filter is None else tuple(str(raw_filter).split(";"))


def _info_integer(record: Any, key: str) -> int | None:
    value = record.INFO.get(key)
    if isinstance(value, tuple):
        value = value[0]
    return None if value is None else int(value)


def _format_integers(record: Any, field: str) -> tuple[I64Array, BoolArray] | None:
    """One integer per sample of a FORMAT field (its first where it lists several) and where it is missing; None where the
    record lacks the field."""
    values = record.format(field)
    if values is None:
        return None
    flat = np.asarray(values).reshape(values.shape[0], -1)[:, 0]
    if flat.dtype.kind in "US":
        text = flat.astype(str)
        missing = (text == ".") | (text == "")
        numbers = np.where(missing, "0", text).astype(np.int64)
    else:
        numbers = flat.astype(np.int64)
        missing = numbers < 0
    return numbers, missing


class GatksvSource:
    """One GATK-SV VCF read as store records. ``skipped_records`` counts every dropped record by reason and
    ``kept_record_count`` the kept ones; both are complete once ``blocks()`` is exhausted."""

    def __init__(self, vcf_path: str | Path) -> None:
        self.vcf_path = Path(vcf_path)
        reader = VCF(str(self.vcf_path))
        self.sample_ids: tuple[str, ...] = tuple(str(sample) for sample in reader.samples)
        self._format_fields = tuple(
            (field, quality if reader.contains(quality) else None) for field, quality in COPY_NUMBER_FIELDS if reader.contains(field)
        )
        reader.close()
        self.skipped_records: Counter[str] = Counter()
        self.kept_record_count = 0

    @staticmethod
    def _skip_reason(record: Any, svtype: str | None, filter_values: tuple[str, ...], copy_number: bool) -> str | None:
        """Why the record is dropped, or None. A symbolic record that states neither SVLEN nor END has no known extent; an
        insertion needs none and stays, its length NaN."""
        allowed = {PASSING_FILTER, COPY_NUMBER_FILTER} if copy_number else {PASSING_FILTER}
        if not set(filter_values) <= allowed:
            return "FILTER " + ";".join(filter_values)
        if svtype == "BND" or any("[" in alt or "]" in alt for alt in record.ALT):
            return "breakend"
        if not copy_number and len(record.ALT) != 1:
            return "multi-allelic " + (svtype if svtype is not None else "untyped")
        if svtype != "INS" and record.INFO.get("SVLEN") is None and record.INFO.get("END") is None and any(alt.startswith("<") for alt in record.ALT):
            return "symbolic without SVLEN or END"
        return None

    def _copy_numbers(self, record: Any) -> tuple[I64Array, BoolArray, U16Array]:
        """Each sample's copy number from CN, else RD_CN, whether it has none, and the phred quality of the field taken."""
        if not self._format_fields:
            raise ValueError(f"{self.vcf_path} has copy-number record {record.ID} but no FORMAT/CN or FORMAT/RD_CN.")
        numbers = np.zeros(len(self.sample_ids), dtype=np.int64)
        missing = np.ones(len(self.sample_ids), dtype=bool)
        quality = np.full(len(self.sample_ids), MISSING_QUALITY, dtype=np.uint16)
        for field, quality_field in self._format_fields:
            parsed = _format_integers(record, field)
            if parsed is None:
                continue
            field_numbers, field_missing = parsed
            take = missing & ~field_missing
            numbers[take] = field_numbers[take]
            qualities = None if quality_field is None else _format_integers(record, quality_field)
            if qualities is not None:
                field_quality, quality_missing = qualities
                known = take & ~quality_missing
                # A phred quality past the uint16 range is a miscall probability of 0 in float64 either way.
                quality[known] = np.minimum(field_quality[known], MISSING_QUALITY - 1)
            missing &= field_missing
        return numbers, missing, quality

    def _allele_counts(self, record: Any) -> tuple[U8Array, BoolArray]:
        alleles = record.genotype.array()[:, :-1]
        # cyvcf2 writes a missing allele as -1 and pads a call of fewer alleles than the record's longest with -2.
        missing = np.any(alleles == -1, axis=1)
        counts = np.where(missing, 0, np.sum(alleles > 0, axis=1))
        return counts.astype(np.uint8), missing

    def blocks(self, block_records: int) -> Iterator[GatksvBlock]:
        """Yield the kept records in blocks of at most ``block_records``."""
        if block_records < 1:
            raise ValueError("block_records must be positive.")
        reader = VCF(str(self.vcf_path))
        pending: list[tuple[Any, ...]] = []
        try:
            for record in reader:
                svtype_value = record.INFO.get("SVTYPE")
                svtype = None if svtype_value is None else str(svtype_value)
                filter_values = _filter_values(record)
                copy_number = svtype == "CNV" or COPY_NUMBER_FILTER in filter_values
                reason = self._skip_reason(record, svtype, filter_values, copy_number)
                if reason is not None:
                    self.skipped_records[reason] += 1
                    continue
                position = int(record.POS)
                svlen = _info_integer(record, "SVLEN")
                end = _info_integer(record, "END")
                # A copy-number record is typed as a CNV whatever its SVTYPE.
                typed_svtype = "CNV" if copy_number else svtype
                variant_class, length = variant_class_and_length(
                    pos=position,
                    ref=str(record.REF),
                    alt=str(record.ALT[0]),
                    svtype=typed_svtype,
                    svlen=None if svlen is None else float(svlen),
                    info_end=end,
                )
                if copy_number:
                    copy_numbers, no_call, quality = self._copy_numbers(record)
                    # A satellite array can have hundreds of copies, more than a code holds.
                    if int(copy_numbers.max(initial=0)) > MAXIMUM_CODE:
                        self.skipped_records[f"copy number above {MAXIMUM_CODE}"] += 1
                        continue
                    values = copy_numbers.astype(np.uint8)
                else:
                    values, no_call = self._allele_counts(record)
                    quality = np.full(len(self.sample_ids), MISSING_QUALITY, dtype=np.uint16)
                pending.append((
                    str(record.CHROM), position, int(record.end) if end is None else end, length, str(record.ID), str(record.REF),
                    ",".join(str(alt) for alt in record.ALT), typed_svtype or "", variant_class, copy_number, values, no_call, quality,
                ))
                self.kept_record_count += 1
                if len(pending) == block_records:
                    yield _block(pending)
                    pending = []
            if pending:
                yield _block(pending)
        finally:
            reader.close()
