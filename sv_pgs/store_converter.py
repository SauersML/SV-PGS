"""Per-record transforms and sidecar fields of the popped-BCF -> dosage-store converter.

The converter turns every popped record of the imputed panel into one store row. This module
holds its exact per-record pieces; each is a pure function of sites-only inputs or of one record
block:

- ``core_spans``: the reference bases a record changes, on 0-based half-open coordinates
  (a pure insertion spans the two bases around its insertion point).
- ``value_matched_background``: the imputation's error-rate background is removed
  where the dosage equals a background value the site's paths predict, and nowhere else.
- ``_recalibrate``: the stored column D* = mu_g + kappa (DS - mu_g), per ancestry group
  g, with the stratum's truth-calibrated kappa, so that Cov(G, D*) = Var(D*).
- ``tr_loci``: each record's tandem-repeat locus, the repeat interval that contains its core.
- ``unbreakable_group_first``: the store's ``group_first``, merging bubbles, same-POS sets and
  TR loci into contiguous row spans a Stage 0 block may never cut.
- ``decode_batch`` / ``decode_plain_batch`` / ``decode_called_batch`` / ``no_call_fill`` /
  ``assemble_half``: one batch file, checked in lockstep against the site list (gate G2), read as
  popped imputed DS (FORMAT gate G4, background removed), as a plain imputation tool's DS (G4
  where the file writes GP), or as hard calls (the long-read panel members' half), and encoded;
  then a half's batches side by side in batch order, no-calls filled with the ancestry group's
  measured mean over the whole store, optionally recalibrated, written as the half's shards.
- ``write_store_manifest``: the MANIFEST with each half's measurement and the gate results.

Everything here is AoU panel-derived site structure or genotype-derived data once applied
to the panel, so its outputs are workspace-only.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import functools
import hashlib
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Sequence

from cyvcf2 import VCF
import numba
import numpy as np

from sv_pgs._typing import BoolArray, F64Array, I64Array, NDArray, U8Array
from sv_pgs.compute_budget import ComputeBudget
from sv_pgs.dosage_store import (
    CODES_PER_DOSAGE,
    DEFAULT_INNER_CHUNK_ROWS,
    MAXIMUM_CODE,
    MAXIMUM_DOSAGE_MILLI,
    MISSING_CODE,
    Codec,
    HalfSamples,
    encode_dosage_milli,
    statistic_column_directory,
    write_column,
    write_half_codes,
    write_half_samples,
    write_manifest,
)
from sv_pgs.variant_typing import trimmed_allele_cores

# GLIMPSE2 --err-imp of the aou2 imputation.
IMPUTATION_ERROR_RATE = 1e-3
# pop keeps at most this many of a bubble's paths per haplotype (max_alleles).
MAXIMUM_KEPT_PATHS = 10
NO_LOCUS = np.uint32(0xFFFFFFFF)
# GP is written to 3 decimals, so its thousandths sum to 1000 within one unit of rounding.
GENOTYPE_PROBABILITY_SUM_SLACK_MILLI = 1
# Were DS and GP rounded from one unrounded GP, the two would agree within one thousandth: with a, b in [0, 1) the
# fractional thousandths of GP1 and GP2, DS rounds a + 2b while GP1 + 2 GP2 rounds a and b separately. The popped
# batches' chr19 file has records further apart than that, so the gate allows any gap under one stored code step
# (2000/254 thousandths): the store keeps DS, and a gap that small changes no stored code by more than one step.
DOSAGE_FROM_PROBABILITY_SLACK_MILLI = MAXIMUM_DOSAGE_MILLI // MAXIMUM_CODE
# The INFO fields in which the plain imputation tools report their own r^2: GLIMPSE2 and IMPUTE5
# write INFO, Beagle 5 DR2, Minimac4 R2. A plain batch's header declares exactly one of them.
REPORTED_R2_FIELDS = ("INFO", "DR2", "R2")
# One unit of a dosage written to 2 decimals, in thousandths. Beagle 5 writes DS and GP to 2
# decimals; GLIMPSE2, Minimac4 and IMPUTE5 write 3.
TWO_DECIMAL_UNIT_MILLI = 10


def core_spans(positions: NDArray, refs: Sequence[str], alts: Sequence[str]) -> tuple[I64Array, I64Array]:
    """0-based half-open spans of the reference bases each record changes.

    ``positions`` are VCF POS (1-based). The core starts after the shared prefix and covers the
    REF core; a pure insertion (empty REF core) covers the two bases around its insertion point.
    """
    count = len(refs)
    if len(alts) != count or np.asarray(positions).shape[0] != count:
        raise ValueError("core_spans needs one position, REF and ALT per record.")
    starts = np.empty(count, dtype=np.int64)
    ends = np.empty(count, dtype=np.int64)
    for row, (position, ref, alt) in enumerate(zip(np.asarray(positions, dtype=np.int64).tolist(), refs, alts)):
        prefix, ref_core, _ = trimmed_allele_cores(ref, alt)
        start = position - 1 + prefix
        if ref_core == 0:
            starts[row], ends[row] = start - 1, start + 1
        else:
            starts[row], ends[row] = start, start + ref_core
    return starts, ends


@dataclass(frozen=True, slots=True)
class BackgroundCorrection:
    """A block's corrected dosages and the floor-QC counts of the correction."""

    dosage_milli: NDArray
    zeroed: I64Array
    unmatched_low: I64Array


def value_matched_background(
    dosage_milli: NDArray,
    kept_paths: NDArray,
    carrying_paths: NDArray,
    error_rate: float = IMPUTATION_ERROR_RATE,
) -> BackgroundCorrection:
    """Zero each dosage that equals a background value its site predicts; leave every other value.

    Per record, with K = ``kept_paths`` = min(10, N_PATHS_TOTAL) and m = ``carrying_paths`` = the
    record's paths among the bubble's first K path records, a haplotype on the floor carries
    q = m w / (1 + K w), w = eps / (1 - eps), which is pop's odds normalization of GLIMPSE2's
    floor posterior. The backgrounds are {0, q, 2q} per sample; a dosage (3 decimals) equal to
    round_half_up(1000 q) or round_half_up(2000 q) is background and set to 0. This covers a
    single-path record (1 and 2 milli), a PL-bearing record (per-sample floors 0 and 2 eps) and
    a record none of whose paths was kept (m = 0, nothing changes). ``dosage_milli`` is
    [records, samples] integer; ``zeroed`` counts the changed entries per record and
    ``unmatched_low`` the entries left nonzero below one stored code step (few, and on carriers).
    """
    corrected = np.array(dosage_milli)
    if corrected.dtype.kind not in "iu" or corrected.ndim != 2:
        raise ValueError("value_matched_background needs integer dosage thousandths [records, samples].")
    background = background_milli(kept_paths, carrying_paths, error_rate)
    if background.shape[0] != corrected.shape[0]:
        raise ValueError("value_matched_background needs one kept-path and one carrying-path count per record.")
    counts = np.array([_remove_background(row, *values) for row, values in zip(corrected, background)], dtype=np.int64).reshape(-1, 2)
    return BackgroundCorrection(dosage_milli=corrected, zeroed=counts[:, 0], unmatched_low=counts[:, 1])


def background_milli(kept_paths: NDArray, carrying_paths: NDArray, error_rate: float = IMPUTATION_ERROR_RATE) -> I64Array:
    """Each record's backgrounds q and 2q in thousandths [records, 2] (``value_matched_background``)."""
    kept = np.asarray(kept_paths, dtype=np.float64)
    carrying = np.asarray(carrying_paths, dtype=np.float64)
    if np.any(carrying > kept) or np.any(kept > MAXIMUM_KEPT_PATHS) or np.any(carrying < 0):
        raise ValueError(f"carrying paths must lie in [0, kept paths] and kept paths in [0, {MAXIMUM_KEPT_PATHS}].")
    odds = error_rate / (1.0 - error_rate)
    background = carrying * odds / (1.0 + kept * odds)
    return np.floor(np.column_stack([1000.0 * background, 2000.0 * background]) + 0.5).astype(np.int64)


@numba.njit(cache=True, nogil=True)
def _remove_background(milli, single, double):
    """Zero one record's dosages at its backgrounds, in place; how many, and how many stay nonzero below one stored code
    step (1/127 of a dosage, the least the store resolves)."""
    zeroed = low = 0
    for sample in range(milli.shape[0]):
        value = np.int64(milli[sample])
        if value and (value == single or value == double):
            milli[sample] = 0
            zeroed += 1
        elif value and value * CODES_PER_DOSAGE < MAXIMUM_DOSAGE_MILLI // 2:
            low += 1
    return zeroed, low


@numba.njit(cache=True, nogil=True)
def _recalibrate(codes, sample_groups, scales, milli_of_code, code_of_milli):
    """Replace ``codes`` by those of D* = mu_g + kappa (DS - mu_g), per record and ancestry group.

    DS is ``milli_of_code`` of the code, mu_g the record's mean over the group's samples, so the group means are
    unchanged, and kappa ``scales[record, group]``. D* is rounded half up to a thousandth and clipped to [0, 2000]. It
    depends on the code and the group alone, so each record takes it from a table.

    kappa = 0 is a calibration, not a missing one: ``measurement_model`` projects a negative
    Cov(G, D) to 0 (the column carries no signal in that group, and its log reliability there is
    -inf), and E[G | D] is then the group mean, which D* = mu_g writes.
    """
    group_count = scales.shape[1]
    sizes = np.zeros(group_count, dtype=np.int64)
    for group in sample_groups:
        sizes[group] += 1
    recalibrated = np.zeros((group_count, milli_of_code.shape[0]), dtype=np.uint8)
    for row in range(codes.shape[0]):
        sums = np.zeros(group_count, dtype=np.int64)
        for sample in range(codes.shape[1]):
            sums[sample_groups[sample]] += milli_of_code[codes[row, sample]]
        for group in np.flatnonzero(sizes):
            mean = sums[group] / sizes[group]
            for code in range(milli_of_code.shape[0]):
                milli = np.floor(mean + scales[row, group] * (milli_of_code[code] - mean) + 0.5)
                recalibrated[group, code] = code_of_milli[int(min(max(milli, 0.0), float(MAXIMUM_DOSAGE_MILLI)))]
        for sample in range(codes.shape[1]):
            codes[row, sample] = recalibrated[sample_groups[sample], codes[row, sample]]


@dataclass(frozen=True, slots=True)
class TrLoci:
    """One chromosome's tandem-repeat loci and each record's locus.

    ``record_locus[r]`` indexes the loci table (in coordinate order), ``NO_LOCUS`` for a record
    whose core no repeat interval contains. A locus is one repeat interval (``tr_loci``);
    ``starts``/``ends`` are its interval.
    """

    record_locus: NDArray
    starts: I64Array
    ends: I64Array
    interval_counts: I64Array
    record_counts: I64Array
    length_changing_record_counts: I64Array


def tr_loci(
    interval_starts: NDArray,
    interval_ends: NDArray,
    core_starts: NDArray,
    core_ends: NDArray,
    length_changes: NDArray,
) -> TrLoci:
    """Assign records to tandem-repeat loci on one chromosome.

    ``interval_starts``/``interval_ends`` are the repeat BED (0-based half-open, sorted and
    non-overlapping, as the GIAB AllTandemRepeatsandHomopolymers_slop5 file is), and each interval
    is one locus. A record belongs to the locus whose interval contains its core: a change inside
    the repeat and its slop. A record whose core reaches past an interval (a deletion of a repeat
    and its flank, or one spanning several repeats) changes more than a repeat's length and belongs
    to none, so no record bridges loci: on chr22's public 1kGP/HGSVC panel sites, loci merged
    through bridging records made an unsplittable group of 34,180 records over 1.35 Mb, past any LD
    block cap, where containment's largest is 2,897 over 119 kb.
    """
    interval_starts = np.asarray(interval_starts, dtype=np.int64)
    interval_ends = np.asarray(interval_ends, dtype=np.int64)
    core_starts = np.asarray(core_starts, dtype=np.int64)
    core_ends = np.asarray(core_ends, dtype=np.int64)
    if np.any(interval_ends <= interval_starts) or np.any(interval_starts[1:] < interval_ends[:-1]):
        raise ValueError("repeat intervals must be non-empty, sorted and non-overlapping.")
    if np.any(core_ends <= core_starts):
        raise ValueError("record cores must be non-empty.")
    interval_count = interval_starts.shape[0]
    # The one interval that can contain a core is the last starting at or before it.
    candidate = np.searchsorted(interval_starts, core_starts, side="right") - 1
    inside = np.zeros(core_starts.shape[0], dtype=bool)
    if interval_count:
        inside = (candidate >= 0) & (core_ends <= interval_ends[np.clip(candidate, 0, None)])
    record_locus = np.full(core_starts.shape[0], NO_LOCUS, dtype=np.uint32)
    record_locus[inside] = candidate[inside]
    loci_of_records = candidate[inside]
    changing = np.asarray(length_changes)[inside] != 0
    return TrLoci(
        record_locus=record_locus,
        starts=interval_starts.copy(),
        ends=interval_ends.copy(),
        interval_counts=np.ones(interval_count, dtype=np.int64),
        record_counts=np.bincount(loci_of_records, minlength=interval_count).astype(np.int64),
        length_changing_record_counts=np.bincount(loci_of_records[changing], minlength=interval_count).astype(np.int64),
    )


def _covered(starts: NDArray, ends: NDArray, core_starts: I64Array, core_ends: I64Array) -> BoolArray:
    """Whether each core [start, end) overlaps any of the intervals [starts, ends) (0-based half-open, overlapping
    allowed): the intervals' union, sorted, with each union interval's end the running maximum."""
    order = np.argsort(np.asarray(starts, dtype=np.int64), kind="stable")
    if order.shape[0] == 0:
        return np.zeros(core_starts.shape[0], dtype=bool)
    starts = np.asarray(starts, dtype=np.int64)[order]
    reach = np.maximum.accumulate(np.asarray(ends, dtype=np.int64)[order])
    # The last interval starting before the core's end reaches furthest among them (the running maximum).
    last = np.searchsorted(starts, core_ends, side="left") - 1
    return (last >= 0) & (reach[np.clip(last, 0, None)] > core_starts)


def gene_overlap(
    gene_starts: NDArray, gene_ends: NDArray, exon_starts: NDArray, exon_ends: NDArray, tss: NDArray, core_starts: NDArray, core_ends: NDArray,
) -> dict[str, F64Array]:
    """Each record's gene annotations on one chromosome, from its core span: ``in_gene`` and ``in_exon`` (1 where the
    core overlaps any gene body or exon, else 0) and ``log_tss_distance``, log1p of the distance in bases from the core to
    the nearest transcription start (0 where the core covers one; missing on a chromosome without any). The
    intervals are 0-based half-open and may overlap; ``tss`` are 0-based positions."""
    core_starts = np.asarray(core_starts, dtype=np.int64)
    core_ends = np.asarray(core_ends, dtype=np.int64)
    starts = np.sort(np.asarray(tss, dtype=np.int64))
    distance = np.full(core_starts.shape[0], np.nan)
    if starts.shape[0]:
        # The first start at or past the core's start, and the last before it.
        after = np.searchsorted(starts, core_starts, side="left")
        right = np.where(after < starts.shape[0], starts[np.clip(after, None, starts.shape[0] - 1)] - (core_ends - 1), np.iinfo(np.int64).max)
        left = np.where(after > 0, core_starts - starts[np.clip(after - 1, 0, None)], np.iinfo(np.int64).max)
        distance = np.log1p(np.minimum(np.maximum(right, 0), left).astype(np.float64))
    return {
        "in_gene": _covered(gene_starts, gene_ends, core_starts, core_ends).astype(np.float64),
        "in_exon": _covered(exon_starts, exon_ends, core_starts, core_ends).astype(np.float64),
        "log_tss_distance": distance,
    }


def overlap_group_first(starts: NDArray, ends: NDArray, *group_ids: NDArray) -> I64Array:
    """Each record's ``group_first`` where no converted store gives one (bench-sim, bench-real), for one chromosome's
    records in position order: the unbreakable groups (``unbreakable_group_first``) of the records whose reference
    spans [start, max(end, start + 1)) overlap, a same-POS set among them, and of each grouping in ``group_ids`` (a TR
    locus id per record, negative for none). A record's ``group_first`` is its site key, the one definition the site
    annotations and the power screen read."""
    starts = np.asarray(starts, dtype=np.int64)
    ends = np.maximum(np.asarray(ends, dtype=np.int64), starts + 1)
    if np.any(starts[1:] < starts[:-1]):
        raise ValueError("overlap_group_first needs records in position order.")
    if starts.shape[0] == 0:
        return np.zeros(0, dtype=np.int64)
    # A record joins the span before it when it starts before the furthest end reached so far.
    reach = np.maximum.accumulate(ends)
    opens = np.concatenate([[True], starts[1:] >= reach[:-1]])
    return unbreakable_group_first(np.cumsum(opens) - 1, *group_ids)


def unbreakable_group_first(*group_ids: NDArray) -> I64Array:
    """Each row's ``group_first``: the first row of the contiguous span it must share a block with.

    Each argument gives every row a group id (negative for no group) of one grouping (bubble,
    same-POS set, TR locus) over rows in store order. A group spans its first to its last row;
    overlapping spans merge, so a row between two members of a group is in the group's span.
    """
    row_count = np.asarray(group_ids[0]).shape[0]
    span_starts: list[I64Array] = []
    span_stops: list[I64Array] = []
    rows = np.arange(row_count, dtype=np.int64)
    for ids in group_ids:
        ids = np.asarray(ids, dtype=np.int64)
        if ids.shape != (row_count,):
            raise ValueError("unbreakable_group_first needs one group id per row in every grouping.")
        member = ids >= 0
        labels, inverse = np.unique(ids[member], return_inverse=True)
        first = np.full(labels.shape[0], row_count, dtype=np.int64)
        last = np.full(labels.shape[0], -1, dtype=np.int64)
        np.minimum.at(first, inverse, rows[member])
        np.maximum.at(last, inverse, rows[member])
        span_starts.append(first)
        span_stops.append(last + 1)
    starts = np.concatenate(span_starts)
    stops = np.concatenate(span_stops)
    group_first = rows.copy()
    if starts.size == 0:
        return group_first
    # Merge overlapping spans: a span continues while the running stop passes the next start.
    order = np.argsort(starts, kind="stable")
    starts, stops = starts[order], stops[order]
    running_stop = np.maximum.accumulate(stops)
    opens = np.concatenate([[True], starts[1:] >= running_stop[:-1]])
    merged_starts = starts[opens]
    merged_stops = np.maximum.reduceat(stops, np.flatnonzero(opens))
    covering = np.searchsorted(merged_starts, rows, side="right") - 1
    inside = covering >= 0
    inside[inside] = rows[inside] < merged_stops[covering[inside]]
    group_first[inside] = merged_starts[covering[inside]]
    return group_first


def refalt_digest(ref: str, alt: str) -> int:
    """The sidecar's refalt_md5: the first 16 hex digits of md5("REF\tALT"), as strata writes it."""
    return int(hashlib.md5(f"{ref}\t{alt}".encode()).hexdigest()[:16], 16)


def info_sv_length(record: Any) -> float:
    """A record's |INFO/SVLEN| (the largest of its values), NaN where it has none."""
    sv_length = record.INFO.get("SVLEN")
    return np.nan if sv_length is None else float(np.abs(np.atleast_1d(sv_length)).max())


def plain_record_identifier(record: Any) -> str:
    """A plain record's identifier: its VCF ID, or CHROM:POS:REF:ALT where the ID column is '.'."""
    return str(record.ID) if record.ID is not None else f"{record.CHROM}:{record.POS}:{record.REF}:{','.join(record.ALT)}"


def plain_record_site(record: Any) -> tuple[str, int, str, str, str, str | None, float, int | None]:
    """A plain record's site as the store reads it: CHROM, POS, identifier (``plain_record_identifier``), REF, ALT,
    INFO/SVTYPE (None where absent), |INFO/SVLEN| (NaN where absent) and INFO/END (None where absent)."""
    sv_type = record.INFO.get("SVTYPE")
    end = record.INFO.get("END")
    return (
        str(record.CHROM), int(record.POS), plain_record_identifier(record), str(record.REF), ",".join(record.ALT),
        None if sv_type is None else str(sv_type), info_sv_length(record), None if end is None else int(end),
    )


@dataclass(frozen=True, slots=True)
class ExpectedSites:
    """One chromosome's sidecar keys, which every batch's records must match in order (gate G2).

    A popped record names itself by its atomic ID, INFO/ID. Its site line is the sidecar's
    "CHROM\\tPOS\\tREF\\tALT\\n", whose md5 over a batch file is the sidecar's sites md5.
    """

    positions: I64Array
    refalt_digests: NDArray
    identifiers: tuple[str, ...]
    kept_paths: NDArray
    carrying_paths: NDArray

    def __post_init__(self) -> None:
        count = self.positions.shape[0]
        if not (self.refalt_digests.shape == self.kept_paths.shape == self.carrying_paths.shape == (count,)) or len(self.identifiers) != count:
            raise ValueError("ExpectedSites needs one digest, id, kept-path and carrying-path count per position.")

    @staticmethod
    def record_identifier(record: Any) -> str:
        return str(record.INFO.get("ID"))

    @staticmethod
    def site_line(record: Any) -> str:
        return f"{record.CHROM}\t{record.POS}\t{record.REF}\t{','.join(record.ALT)}\n"


@dataclass(frozen=True, slots=True)
class PlainExpectedSites(ExpectedSites):
    """A plain imputed site list (one imputation tool's output: GLIMPSE2, Beagle 5, Minimac4 or IMPUTE5), which every
    batch's records must match in order (gate G2).

    A plain record names itself by ``plain_record_identifier``, and its site line holds every field of
    ``plain_record_site``, so a batch file's md5 over them covers all the store reads from the site list. Each record
    is its own single path (K = 1), and no path of it carries an imputation floor (m = 0): a plain tool's DS is its
    posterior, with no popped background to remove, so ``value_matched_background`` changes nothing (q = 0).
    """

    @classmethod
    def from_records(cls, positions: NDArray, refs: Sequence[str], alts: Sequence[str], identifiers: Sequence[str]) -> PlainExpectedSites:
        count = len(identifiers)
        return cls(
            positions=np.asarray(positions, dtype=np.int64),
            refalt_digests=np.array([refalt_digest(ref, alt) for ref, alt in zip(refs, alts, strict=True)], dtype=np.uint64),
            identifiers=tuple(identifiers),
            kept_paths=np.ones(count, dtype=np.int64),
            carrying_paths=np.zeros(count, dtype=np.int64),
        )

    @staticmethod
    def record_identifier(record: Any) -> str:
        return plain_record_identifier(record)

    @staticmethod
    def site_line(record: Any) -> str:
        return "\t".join(str(field) for field in plain_record_site(record)) + "\n"


@dataclass(frozen=True, slots=True)
class PlainBatchFields:
    """What a plain imputed batch's header declares that the decode reads: the INFO field of the imputation's own r^2
    (exactly one of REPORTED_R2_FIELDS), and whether its records carry FORMAT/GP for gate G4."""

    reported_r2: str
    probabilities: bool


def declared_header_fields(path: str | Path) -> set[tuple[str, str]]:
    """The (kind, ID) pairs a VCF/BCF header declares, e.g. ("FORMAT", "GP") or ("INFO", "DR2")."""
    reader = VCF(str(path))
    try:
        return {(str(header.type), str(header.info().get("ID"))) for header in reader.header_iter()}
    finally:
        reader.close()


POPPED_BATCH_FIELDS = (("FORMAT", "DS"), ("FORMAT", "GP"), ("INFO", "ID"), ("INFO", "INFO"))
"""The header fields every popped batch declares (GT:DS:GP, its atomic ID and its reported r^2): a record's missing
value is a gate failure, a field the header never declares is the wrong input format."""


def plain_batch_fields(path: str | Path) -> PlainBatchFields:
    """The fields a plain batch's header declares (``PlainBatchFields``); it must declare FORMAT/DS and one r^2 field."""
    declared = declared_header_fields(path)
    reported = [field for field in REPORTED_R2_FIELDS if ("INFO", field) in declared]
    if len(reported) != 1:
        raise ValueError(
            f"{path}: the header declares the r^2 fields {reported} of {list(REPORTED_R2_FIELDS)} (GLIMPSE2 and IMPUTE5 write "
            "INFO, Beagle 5 DR2, Minimac4 R2); a plain batch needs exactly one, the imputation's own r^2."
        )
    if ("FORMAT", "DS") not in declared:
        raise ValueError(f"{path}: the header declares no FORMAT/DS; the store reads each sample's imputed ALT dosage.")
    return PlainBatchFields(reported_r2=reported[0], probabilities=("FORMAT", "GP") in declared)


@dataclass(frozen=True, slots=True)
class DecodedBatch:
    """One batch's codes [records, batch samples] and its exact per-record, per-group sums and
    counts of measured dosages [records, groups]. A hard-call half's no-call is MISSING_CODE here
    until ``assemble_half`` fills it; ``no_calls`` counts them per record. ``reported_info`` is an
    imputed batch's reported r^2 per record (INFO/INFO, or the field a plain batch declares: the
    imputation's own r^2 over the batch's samples), and empty for a hard-call batch.
    ``sites_md5`` is the md5 of the file's site lines (``expected.site_line``). ``dosage_range`` and ``code_range``
    [records, 2] are each record's lowest and highest measured dosage (thousandths, after background removal) and
    stored code over the batch's called samples (an empty range, lowest above highest, where none is called): the
    store step reads from them which records the 8-bit codes made monomorphic (``encoding_flattened``)."""

    codes: U8Array
    group_sums: I64Array
    group_counts: I64Array
    zeroed: I64Array
    unmatched_low: I64Array
    no_calls: I64Array
    sample_ids: tuple[str, ...]
    reported_info: F64Array
    sites_md5: str
    dosage_range: NDArray
    code_range: NDArray


def encoding_flattened(dosage_ranges: Sequence[NDArray], code_ranges: Sequence[NDArray]) -> I64Array:
    """The records whose measured dosages vary over the store's samples but whose stored codes do not, from every
    batch's ranges: the 8-bit code (1/127 of a dosage) holds DS 0.000 to 0.003 as 0, so a record whose only non-zero
    dosages are that small is stored monomorphic and no model sees it. Counted, never hidden."""
    lowest_dosage = np.min([ranges[:, 0] for ranges in dosage_ranges], axis=0).astype(np.int64)
    highest_dosage = np.max([ranges[:, 1] for ranges in dosage_ranges], axis=0).astype(np.int64)
    lowest_code = np.min([ranges[:, 0] for ranges in code_ranges], axis=0).astype(np.int64)
    highest_code = np.max([ranges[:, 1] for ranges in code_ranges], axis=0).astype(np.int64)
    return np.flatnonzero((highest_dosage > lowest_dosage) & (highest_code == lowest_code)).astype(np.int64)


def _gate(condition: bool, path: Path, record: int, detail: str) -> None:
    if not condition:
        raise ValueError(f"{path} record {record}: {detail}")


@numba.njit(cache=True, nogil=True)
def _round_dosages(dosage, milli):
    """DS [samples, 1] in thousandths into ``milli``; how many samples have none, and how many one outside [0, 2]."""
    missing = outside = 0
    for sample in range(milli.shape[0]):
        value = np.rint(np.float64(dosage[sample, 0]) * 1000.0)
        if not np.isfinite(value):
            missing += 1
        elif value < 0 or value > MAXIMUM_DOSAGE_MILLI:
            outside += 1
        else:
            milli[sample] = np.uint16(value)
    return missing, outside


@numba.njit(cache=True, nogil=True)
def _probability_gaps(milli, probabilities):
    """The largest |GP0 + GP1 + GP2 - 1| and |DS - GP1 - 2 GP2| over the samples, in thousandths (nan where a GP is
    missing), and whether every DS and GP is written to 2 decimals."""
    sum_gap = dosage_gap = 0.0
    two_decimals = True
    for sample in range(milli.shape[0]):
        reference = np.rint(np.float64(probabilities[sample, 0]) * 1000.0)
        single = np.rint(np.float64(probabilities[sample, 1]) * 1000.0)
        double = np.rint(np.float64(probabilities[sample, 2]) * 1000.0)
        total = reference + single + double
        if not np.isfinite(total):
            return np.nan, np.nan, False
        sum_gap = max(sum_gap, abs(total - 1000.0))
        dosage_gap = max(dosage_gap, abs(milli[sample] - single - 2.0 * double))
        two_decimals &= (
            milli[sample] % TWO_DECIMAL_UNIT_MILLI == 0 and single % TWO_DECIMAL_UNIT_MILLI == 0
            and double % TWO_DECIMAL_UNIT_MILLI == 0 and reference % TWO_DECIMAL_UNIT_MILLI == 0
        )
    return sum_gap, dosage_gap, two_decimals


def _dosage_milli(record: Any, path: Path, row: int) -> NDArray:
    """DS in thousandths: none missing, and in [0, 2]. A plain batch without GP is read this way."""
    dosage = record.format("DS")
    _gate(dosage is not None, path, row, "DS missing")
    milli = np.empty(dosage.shape[0], dtype=np.uint16)
    missing, outside = _round_dosages(dosage, milli)
    _gate(missing == 0, path, row, "a DS is missing")
    _gate(outside == 0, path, row, "DS outside [0, 2]")
    return milli


def _gated_dosage_milli(record: Any, path: Path, row: int, slacks: Callable[[bool], tuple[int, int]]) -> NDArray:
    """DS in thousandths, gated on GP (gate G4): none missing, GP summing to 1 and DS = GP1 + 2 GP2, each to within its
    slack in thousandths, which ``slacks`` gives from whether the record is written to 2 decimals."""
    milli = _dosage_milli(record, path, row)
    probabilities = record.format("GP")
    _gate(probabilities is not None, path, row, "GP missing")
    _gate(probabilities.shape[1] == 3, path, row, "GP needs 3 values a sample")
    sum_gap, dosage_gap, two_decimals = _probability_gaps(milli, probabilities)
    _gate(not np.isnan(sum_gap), path, row, "a GP is missing")
    sum_slack, dosage_slack = slacks(two_decimals)
    _gate(sum_gap <= sum_slack, path, row, "GP does not sum to 1")
    _gate(dosage_gap <= dosage_slack, path, row, "DS differs from GP1 + 2 GP2")
    return milli


def _popped_slacks(two_decimals: bool) -> tuple[int, int]:
    return GENOTYPE_PROBABILITY_SUM_SLACK_MILLI, DOSAGE_FROM_PROBABILITY_SLACK_MILLI


def _plain_slacks(two_decimals: bool) -> tuple[int, int]:
    """One unit of the grid the record is written on: 0.01 for Beagle 5's 2 decimals, else 0.001 (3 decimals, or finer,
    read to the thousandth). DS and GP rounded from one unrounded GP differ by at most one unit, and three rounded GP
    sum to 1 within one."""
    unit_milli = TWO_DECIMAL_UNIT_MILLI if two_decimals else 1
    return unit_milli, unit_milli


def _reported_r2(record: Any, path: Path, row: int, field: str, ceiling: float) -> float:
    """The record's INFO/<field>, the imputation's own r^2: present, and in [0, ceiling]."""
    value = record.INFO.get(field)
    if value is None or not 0.0 <= float(value) <= ceiling:
        raise ValueError(f"{path} record {row}: INFO/{field} missing or outside [0, {ceiling:g}]")
    return float(value)


# A hard-call half's no-call among its uint16 dosages.
NO_CALL_MILLI = np.iinfo(np.uint16).max
# cyvcf2 gt_types codes: HOM_REF, HET, UNKNOWN, HOM_ALT.
_MILLI_OF_GT_TYPE = np.array([0, MAXIMUM_DOSAGE_MILLI // 2, NO_CALL_MILLI, MAXIMUM_DOSAGE_MILLI], dtype=np.uint16)


def _called_dosage_milli(record: Any, path: Path, row: int) -> NDArray:
    """The ALT count of a hard genotype call in thousandths, NO_CALL_MILLI where it is a no-call."""
    _gate(len(record.ALT) == 1, path, row, "a called record must be biallelic")
    return _MILLI_OF_GT_TYPE[record.gt_types]


@numba.njit(cache=True, nogil=True)
def _encode_record(milli, code_of_milli, groups, codes, sums, counts):
    """Write one record's codes, add its called dosages to its groups' ``sums`` and ``counts``, and return the lowest and
    highest of them (lowest above highest where none is called)."""
    lowest, highest = MAXIMUM_DOSAGE_MILLI + 1, 0
    for sample in range(milli.shape[0]):
        value = np.int64(milli[sample])
        if value == NO_CALL_MILLI:
            codes[sample] = MISSING_CODE
            continue
        codes[sample] = code_of_milli[value]
        sums[groups[sample]] += value
        counts[groups[sample]] += 1
        lowest, highest = min(lowest, value), max(highest, value)
    return lowest, highest


def _decode_records(
    vcf_path: str | Path,
    expected: ExpectedSites,
    sample_groups: NDArray,
    group_count: int,
    codes_path: str | Path,
    record_dosage_milli: Callable[[Any, Path, int], NDArray],
    record_reported_r2: Callable[[Any, Path, int], float] | None,
) -> DecodedBatch:
    """Decode one batch file against ``expected``. ``record_reported_r2`` reads an imputed record's own r^2, and is
    None for a hard-call batch, which reports none and has no background to remove."""
    path = Path(vcf_path)
    groups = np.asarray(sample_groups, dtype=np.int64)
    # Strict: a call missing either allele is a no-call; otherwise the missing allele counts as the reference allele.
    reader = VCF(str(path), strict_gt=True)
    try:
        sample_ids = tuple(str(sample) for sample in reader.samples)
        sample_count = len(sample_ids)
        if groups.shape != (sample_count,) or (groups.size and (int(groups.min()) < 0 or int(groups.max()) >= group_count)):
            raise ValueError(f"{path}: need a group in 0..{group_count - 1} for each of its {sample_count} samples.")
        record_count = expected.positions.shape[0]
        codes = np.lib.format.open_memmap(Path(codes_path), mode="w+", dtype=np.uint8, shape=(record_count, sample_count))
        group_sums = np.zeros((record_count, group_count), dtype=np.int64)
        group_counts = np.zeros((record_count, group_count), dtype=np.int64)
        zeroed = np.zeros(record_count, dtype=np.int64)
        unmatched_low = np.zeros(record_count, dtype=np.int64)
        dosage_range = np.empty((record_count, 2), dtype=np.int64)
        code_range = np.empty((record_count, 2), dtype=np.int64)
        code_of_milli = encode_dosage_milli(np.arange(MAXIMUM_DOSAGE_MILLI + 1))
        # Only an imputed batch, the one with a background to remove, carries the imputation's own r^2.
        imputed = record_reported_r2 is not None
        reported_info = np.empty(record_count if imputed else 0, dtype=np.float64)
        sites = hashlib.md5()
        background = background_milli(expected.kept_paths, expected.carrying_paths)
        code_rows = np.asarray(codes)

        row = 0
        for record in reader:
            _gate(row < record_count, path, row, "more records than the site list")
            _gate(record.POS == int(expected.positions[row]), path, row, "POS differs from the site list")
            _gate(refalt_digest(record.REF, ",".join(record.ALT)) == int(expected.refalt_digests[row]), path, row, "REF/ALT differ")
            _gate(expected.record_identifier(record) == expected.identifiers[row], path, row, "its identifier differs from the site list's")
            sites.update(expected.site_line(record).encode())
            if record_reported_r2 is not None:
                reported_info[row] = record_reported_r2(record, path, row)
            milli = record_dosage_milli(record, path, row)
            if imputed:
                zeroed[row], unmatched_low[row] = _remove_background(milli, *background[row])
            lowest, highest = _encode_record(milli, code_of_milli, groups, code_rows[row], group_sums[row], group_counts[row])
            dosage_range[row] = lowest, highest
            # The codes rise with the dosages; a record no sample is called at keeps an empty range.
            code_range[row] = (code_of_milli[lowest], code_of_milli[highest]) if lowest <= highest else (MISSING_CODE, 0)
            row += 1
        _gate(row == record_count, path, row, f"fewer records than the site list's {record_count}")
        codes.flush()
    finally:
        reader.close()
    return DecodedBatch(
        codes=np.load(Path(codes_path), mmap_mode="r"),
        group_sums=group_sums,
        group_counts=group_counts,
        zeroed=zeroed,
        unmatched_low=unmatched_low,
        no_calls=sample_count - group_counts.sum(axis=1),
        sample_ids=sample_ids,
        reported_info=reported_info,
        sites_md5=sites.hexdigest(),
        dosage_range=dosage_range,
        code_range=code_range,
    )


def decode_batch(
    vcf_path: str | Path,
    expected: ExpectedSites,
    sample_groups: NDArray,
    group_count: int,
    codes_path: str | Path,
) -> DecodedBatch:
    """Decode one popped imputed batch file of one chromosome into corrected store codes.

    Records must match ``expected`` one for one (POS, md5 of REF/ALT, INFO/ID; gate G2), and
    every sample needs DS and GP with GP summing to 1 and DS = GP1 + 2 GP2 to within a
    thousandth (G4). Every record needs INFO/INFO in [0, 1], which the same read returns. The
    value-matched background is removed before encoding. ``codes_path``
    receives the codes as an .npy; ``sample_groups`` gives each of the file's samples, in header
    order, its ancestry group in 0..group_count-1. A header that does not declare every POPPED_BATCH_FIELDS
    field is refused before any record is read.
    """
    declared = declared_header_fields(vcf_path)
    undeclared = [f"{kind}/{field}" for kind, field in POPPED_BATCH_FIELDS if (kind, field) not in declared]
    if undeclared:
        raise ValueError(
            f"{vcf_path}: the header declares no {undeclared}; a popped batch is GT:DS:GP with INFO/ID and INFO/INFO "
            "(plain imputation output takes strata_directory and bubble_split null)."
        )
    return _decode_records(
        vcf_path, expected, sample_groups, group_count, codes_path, functools.partial(_gated_dosage_milli, slacks=_popped_slacks),
        functools.partial(_reported_r2, field="INFO", ceiling=1.0),
    )


def decode_plain_batch(
    vcf_path: str | Path,
    expected: ExpectedSites,
    sample_groups: NDArray,
    group_count: int,
    codes_path: str | Path,
) -> DecodedBatch:
    """Decode one plain imputed batch file (GLIMPSE2, Beagle 5, Minimac4 or IMPUTE5 output) of one chromosome into
    store codes.

    Records must match ``expected``, a ``PlainExpectedSites``, one for one (POS, md5 of REF/ALT,
    identifier; gate G2). Every sample needs DS in [0, 2]. Where the header declares FORMAT/GP,
    every record carries it, and G4 checks it against DS to one unit of the written precision
    (``_plain_slacks``); without GP, G4 has nothing to check. Every record needs
    the r^2 field the header declares (``plain_batch_fields``), nonnegative. A value above 1 is
    returned as written, for the store step to set to 1 and count: Minimac4's R2 is a ratio of
    dosage variances whose estimate exceeds 1. ``expected`` gives no path a background (m = 0), so
    nothing is removed.
    """
    fields = plain_batch_fields(vcf_path)
    return _decode_records(
        vcf_path, expected, sample_groups, group_count, codes_path,
        functools.partial(_gated_dosage_milli, slacks=_plain_slacks) if fields.probabilities else _dosage_milli,
        functools.partial(_reported_r2, field=fields.reported_r2, ceiling=np.inf),
    )


def decode_called_batch(
    vcf_path: str | Path,
    expected: ExpectedSites,
    sample_groups: NDArray,
    group_count: int,
    codes_path: str | Path,
) -> DecodedBatch:
    """Decode hard genotype calls (the long-read panel members' half) on the same site list.

    The same lockstep gate as ``decode_batch``, each record named as ``expected`` names its records;
    each sample's dosage is its called ALT count, with no imputation background to remove. A no-call
    stays MISSING_CODE until ``assemble_half``.
    """
    return _decode_records(vcf_path, expected, sample_groups, group_count, codes_path, _called_dosage_milli, None)


def no_call_fill(group_sums: I64Array, group_counts: I64Array) -> NDArray:
    """Each record's fill for a no-call [records, groups], in thousandths rounded half up.

    ``group_sums``/``group_counts`` total the measured dosages of every batch of every half of the
    chromosome. The fill is the ancestry group's measured mean, the best linear predictor of a
    genotype with no measurement, or the record's pooled mean where the group has none. A record
    measured in no sample fails.
    """
    sums = np.asarray(group_sums, dtype=np.int64)
    counts = np.asarray(group_counts, dtype=np.int64)
    measured = counts.sum(axis=1)
    if np.any(measured == 0):
        raise ValueError(f"record {int(np.argmin(measured))}: no sample has a measurement.")
    pooled = sums.sum(axis=1) / measured
    means = np.where(counts > 0, sums / np.maximum(counts, 1), pooled[:, None])
    return np.floor(means + 0.5).astype(np.uint16)


def _half_code_blocks(
    batch_codes: Sequence[U8Array], sample_groups: I64Array, scales: F64Array | None, fill: U8Array, no_calls: NDArray, threads: int
) -> Iterator[U8Array]:
    """The half's stored codes in blocks of one inner chunk a thread, the next block prepared while one is written.

    The batches are copied side by side on a thread each: a memory-mapped batch's copy faults its pages in from disk,
    so the batches' reads overlap, and each reads a stretch of its file as long as the block.
    """
    record_count = batch_codes[0].shape[0]
    edges = np.concatenate([[0], np.cumsum([codes.shape[1] for codes in batch_codes])]).tolist()
    # A code's dosage to the nearest thousandth, rounded half up.
    milli_of_code = (np.arange(MAXIMUM_CODE + 1) * MAXIMUM_DOSAGE_MILLI + CODES_PER_DOSAGE) // MAXIMUM_CODE
    code_of_milli = encode_dosage_milli(np.arange(MAXIMUM_DOSAGE_MILLI + 1))

    def prepared(start: int) -> U8Array:
        stop = min(start + DEFAULT_INNER_CHUNK_ROWS * threads, record_count)
        block = np.empty((stop - start, edges[-1]), dtype=np.uint8)

        def copy(batch: int) -> None:
            block[:, edges[batch] : edges[batch + 1]] = batch_codes[batch][start:stop]

        def finish(first: int) -> None:
            rows = slice(first, min(first + DEFAULT_INNER_CHUNK_ROWS, stop))
            codes = block[rows.start - start : rows.stop - start]
            for row in np.flatnonzero(codes.max(axis=1) == MISSING_CODE).tolist():
                missing = np.flatnonzero(codes[row] == MISSING_CODE)
                codes[row, missing] = fill[first + row, sample_groups[missing]]
                no_calls[first + row] = missing.size
            if scales is not None:
                _recalibrate(codes, sample_groups, scales[rows], milli_of_code, code_of_milli)

        list(pool.map(copy, range(len(batch_codes))))
        list(pool.map(finish, range(start, stop, DEFAULT_INNER_CHUNK_ROWS)))
        return block

    with ThreadPoolExecutor(threads) as pool, ThreadPoolExecutor(1) as ahead:
        following = ahead.submit(prepared, 0)
        for start in range(DEFAULT_INNER_CHUNK_ROWS * threads, record_count, DEFAULT_INNER_CHUNK_ROWS * threads):
            block = following.result()
            following = ahead.submit(prepared, start)
            yield block
        yield following.result()


def assemble_half(
    root: str | Path,
    half_index: int,
    chromosome: str,
    batch_codes: Sequence[U8Array],
    sample_groups: NDArray,
    scales: NDArray | None,
    no_call_milli: NDArray,
    *,
    codec: Codec,
    budget: ComputeBudget,
) -> tuple[I64Array, I64Array]:
    """Write one half of one chromosome from its batches' codes, columns in batch order.

    ``sample_groups`` covers the half's samples in that order. A no-call (MISSING_CODE) takes
    ``no_call_milli[record, group]`` (``no_call_fill`` of the chromosome's measurement totals).
    ``scales`` is the per-record, per-group kappa of the D* recalibration, or None (the stored
    codes are then the background-corrected DS, and the MANIFEST says so). Writes the half's per-record ``no_calls``
    statistic beside its code sums and returns the sums.

    Three blocks of one inner chunk a thread are held at once (one being prepared, one written, one encoded):
    3 x 64 x threads x samples bytes, 9 GB at 96 threads and 500,000 people.
    """
    if not batch_codes:
        raise ValueError("assemble_half needs at least one batch.")
    record_count = batch_codes[0].shape[0]
    if any(codes.shape[0] != record_count for codes in batch_codes):
        raise ValueError("every batch of a chromosome needs the same records.")
    sample_count = sum(codes.shape[1] for codes in batch_codes)
    groups = np.asarray(sample_groups, dtype=np.int64)
    fill = np.asarray(no_call_milli)
    if fill.ndim != 2 or fill.shape[0] != record_count:
        raise ValueError("no_call_milli needs a row per record.")
    if groups.shape != (sample_count,) or (groups.size and (int(groups.min()) < 0 or int(groups.max()) >= fill.shape[1])):
        raise ValueError("sample_groups must cover the half's samples in batch order, one of no_call_milli's groups each.")
    if scales is not None and (
        scales.shape != (record_count, int(groups.max()) + 1) or not np.all(np.isfinite(scales)) or np.any(scales < 0.0)
    ):
        raise ValueError("assemble_half needs a finite nonnegative kappa per record and ancestry group.")
    no_calls = np.zeros(record_count, dtype=np.uint32)
    sums = write_half_codes(
        Path(root),
        half_index,
        chromosome,
        record_count,
        sample_count,
        _half_code_blocks(batch_codes, groups, scales, encode_dosage_milli(fill), no_calls, budget.cpu_threads),
        codec=codec,
    )
    write_column(statistic_column_directory(Path(root), half_index, chromosome, "no_calls"), no_calls)
    return sums


HALF_MEASUREMENTS = ("imputed_dosage", "long_read_calls")


def write_store_manifest(
    root: str | Path,
    *,
    chromosomes: Sequence[str],
    record_counts: Sequence[int],
    chromosome_sites_md5: Sequence[str],
    half_sample_counts: Sequence[int],
    half_samples: Sequence[HalfSamples],
    half_measurements: Sequence[str],
    gates: dict[str, str],
    recalibrated: bool,
    direct_calls: Mapping[str, Any] | None = None,
) -> None:
    """The store MANIFEST: halves with their measurement kind, gate results, whether D* was applied,
    and each half's sample manifest (its batches' sample names in batch order, each once, with
    the namespace they are written in).

    A long-read half shares the imputed halves' verified site list; the fit gives every half its
    own covariate. ``direct_calls`` records the call set whose direct read-based rows the store
    holds beside the imputed ones (its files and FILTER policy), where it holds any.
    """
    if len(half_measurements) != len(half_sample_counts) or any(kind not in HALF_MEASUREMENTS for kind in half_measurements):
        raise ValueError(f"every half needs a measurement in {HALF_MEASUREMENTS}.")
    if [len(samples.names) for samples in half_samples] != [int(count) for count in half_sample_counts]:
        raise ValueError("every half needs one sample name per sample.")
    for half_index, samples in enumerate(half_samples):
        write_half_samples(Path(root), half_index, samples)
    write_manifest(
        Path(root),
        chromosomes=chromosomes,
        record_counts=record_counts,
        half_sample_counts=half_sample_counts,
        chromosome_sites_md5=chromosome_sites_md5,
        attributes={
            "half_measurements": list(half_measurements),
            "gates": dict(gates),
            "recalibrated": recalibrated,
            **({} if direct_calls is None else {"direct_calls": dict(direct_calls)}),
        },
    )
