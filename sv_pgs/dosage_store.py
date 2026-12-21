"""The dosage store: every record's genotypes as codes of one byte, with what is known of the records and the samples.

Layout ("svpgs-store v1"), each line ending in a slash an array or a column of its own::

    MANIFEST.json                        format, chromosomes, records per chromosome, samples per
                                         half, md5 of each chromosome's (pos, ref_len, alt_len)
    dosage/half{h}/{chrom}/              the codes [records, samples of the half]
    variants/{chrom}/{column}/           what is known of each record
    stats/half{h}/{chrom}/{column}/      exact integer sums over the half's samples, for each record

``code = (DS_milli * 127 + 500) // 1000`` in [0, 254], so 0, 1 and 2 are exact, the error is at most 1/254, and DS up to
0.003 is stored as 0 (``all_of_us.store_converter.encoding_flattened`` counts records that lose all of it). No record has a missing value.
A record's value is ``code / codes_per_unit + value_origin``: 127 and 0 for an ALT count; for a copy number
floor(254 / its maximum) and minus its modal copy number, so every integer copy number is exact (``copy_number``).

Readers get codes and columns from here; how their bytes lie in the files is ``code_arrays``' alone."""

from __future__ import annotations

import hashlib
import itertools
import json
import os
import resource
import sys
import threading
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Mapping, Sequence, cast

import numpy as np

from sv_pgs._typing import F64Array, I64Array, NDArray, U8Array
from sv_pgs.code_arrays import (
    _ZARR_METADATA_FILE,
    DEFAULT_INNER_CHUNK_ROWS,
    STORE_FORMAT,
    CodeArray,
    CodeShardWriter,
    Codec,
    create_code_array,
    open_column,
    scratch,
    write_column,
)
from sv_pgs.compute_budget import ComputeBudget, available_processors
from sv_pgs.config import VariantClass
from sv_pgs.finished import IDENTITY_FILE, chromosome_identity, tree_digest
from sv_pgs.memory_broker import HOST, begin, broker_for, current_broker

MANIFEST_FILE = "MANIFEST.json"
# 127 codes for one copy of the ALT allele, so that the 2,000 thousandths of two copies are code 254.
CODES_PER_DOSAGE = 127
MAXIMUM_DOSAGE_MILLI = 2000
VARIANT_CLASSES = tuple(VariantClass)
# Stored with every variant_class column; a store whose legend differs is refused, never decoded.
VARIANT_CLASS_LEGEND = [variant_class.value for variant_class in VARIANT_CLASSES]
# On-disk variant columns every store carries; any other column is a prior annotation.
REQUIRED_VARIANT_COLUMNS = ("pos", "ref_len", "alt_len", "cm", "variant_class", "group_first", "codes_per_unit", "value_origin")
_COPY_NUMBER_CODE = VARIANT_CLASSES.index(VariantClass.COPY_NUMBER)
_ID_BYTES_COLUMN = "id_bytes"
_ID_OFFSETS_COLUMN = "id_offsets"


def encode_dosage_milli(dosage_milli: NDArray) -> U8Array:
    """Map integer thousandths of ALT dosage (0..2000) to stored codes (0..254), rounding half up."""
    milli = np.asarray(dosage_milli)
    if milli.dtype.kind not in "iu":
        raise TypeError(f"dosage_milli must be an integer array; got dtype {milli.dtype}.")
    if milli.size and (int(milli.min()) < 0 or int(milli.max()) > MAXIMUM_DOSAGE_MILLI):
        raise ValueError(f"dosage_milli must lie in [0, {MAXIMUM_DOSAGE_MILLI}].")
    # round-half-up integer division in milli units.
    return ((milli.astype(np.uint32) * CODES_PER_DOSAGE + 500) // 1000).astype(np.uint8)


# ---- Manifest, variant table and statistics sidecar


def dosage_array_directory(root: Path, half_index: int, chromosome: str) -> Path:
    return root / "dosage" / f"half{half_index}" / chromosome


def variant_column_directory(root: Path, chromosome: str, column: str) -> Path:
    return root / "variants" / chromosome / column


def sample_directory(root: Path, half_index: int) -> Path:
    return root / "samples" / f"half{half_index}"


def statistic_column_directory(root: Path, half_index: int, chromosome: str, column: str) -> Path:
    return root / "stats" / f"half{half_index}" / chromosome / column


CHROMOSOMES = {**{f"chr{number}": number for number in range(1, 23)}, "chrX": 23}
"""The chromosomes that a store can have, and their numbers: people have 22 pairs of autosomes, and X comes after them, as PLINK counts."""
CHROMOSOME_NAMES = {number: name for name, number in CHROMOSOMES.items()}


def _stored_number(chromosome: str) -> int:
    if chromosome not in CHROMOSOMES:
        raise ValueError(f"store chromosomes are chr1..chr22 and chrX; got {chromosome!r}.")
    return CHROMOSOMES[chromosome]


def chromosome_number(chromosome: str) -> int:
    """Autosome number of a 'chrK' store chromosome."""
    # Human autosomes chr1-chr22.
    if not chromosome.startswith("chr") or not chromosome[3:].isdigit() or not 1 <= int(chromosome[3:]) <= 22:
        raise ValueError(f"store chromosomes are chr1..chr22; got {chromosome!r}.")
    return int(chromosome[3:])


def sites_md5(positions: NDArray, reference_lengths: NDArray, alternate_lengths: NDArray) -> str:
    """md5 of the little-endian int64 (pos, ref_len, alt_len) triples of one chromosome."""
    triples = np.stack([np.asarray(values, dtype="<i8") for values in (positions, reference_lengths, alternate_lengths)], axis=1)
    return hashlib.md5(triples.tobytes()).hexdigest()


def write_manifest(
    root: Path,
    *,
    chromosomes: Sequence[str],
    record_counts: Sequence[int],
    half_sample_counts: Sequence[int],
    chromosome_sites_md5: Sequence[str],
    attributes: Mapping[str, Any] | None = None,
) -> None:
    if not chromosomes or not half_sample_counts or not len(chromosomes) == len(record_counts) == len(chromosome_sites_md5):
        raise ValueError("a store needs matching chromosome, record-count and md5 lists and at least one half.")
    if min(record_counts) < 1 or min(half_sample_counts) < 1:
        raise ValueError("every chromosome needs records and every half needs samples.")
    for chromosome in chromosomes:
        _stored_number(chromosome)
    manifest = {
        "format": STORE_FORMAT,
        "chromosomes": list(chromosomes),
        "record_counts": [int(count) for count in record_counts],
        "half_sample_counts": [int(count) for count in half_sample_counts],
        "sites_md5": dict(zip(chromosomes, chromosome_sites_md5)),
        "attributes": dict(attributes or {}),
    }
    root.mkdir(parents=True, exist_ok=True)
    (root / MANIFEST_FILE).write_text(json.dumps(manifest, indent=1))


def read_manifest(root: Path) -> dict[str, Any]:
    manifest = json.loads((root / MANIFEST_FILE).read_text())
    if manifest.get("format") != STORE_FORMAT:
        raise ValueError(f"{root} is not an {STORE_FORMAT} store (format={manifest.get('format')!r}).")
    return manifest


def write_identifier_columns(
    bytes_directory: Path, offsets_directory: Path, identifiers: Sequence[str], attributes: Mapping[str, Any] | None = None
) -> None:
    """Identifiers as one uint8 byte column plus uint64 offsets (len + 1), with no per-id object."""
    encoded = [identifier.encode() for identifier in identifiers]
    offsets = np.zeros(len(encoded) + 1, dtype=np.uint64)
    offsets[1:] = np.cumsum([len(identifier) for identifier in encoded], dtype=np.uint64)
    write_column(bytes_directory, np.frombuffer(b"".join(encoded), dtype=np.uint8), attributes)
    write_column(offsets_directory, offsets)


def read_identifier_columns(bytes_directory: Path, offsets_directory: Path) -> tuple[str, ...]:
    buffer = np.asarray(open_column(bytes_directory)[0]).tobytes()
    offsets = np.asarray(open_column(offsets_directory)[0], dtype=np.int64)
    return tuple(buffer[int(offsets[row]) : int(offsets[row + 1])].decode() for row in range(offsets.shape[0] - 1))


# ---- The names of a store's people
#
# The long-read truth half names its samples by All of Us research ID, the imputed half by DRAGEN sequencing name. The two share strings by
# chance (distinct people whose research ID and sequencing name are spelled the same), so a person is matched across them only through the
# crosswalk (``all_of_us.sample_crosswalk``) or by genotype (KING), never by name. Comparing an ID of one namespace with an ID of the other,
# or with a bare string, is a programming error and raises TypeError; that includes a set or dict holding both kinds whose strings collide.


@dataclass(frozen=True, slots=True, eq=False)
class _NamespacedId:
    value: str

    def __post_init__(self) -> None:
        if not isinstance(self.value, str) or not self.value:
            raise ValueError(f"a {type(self).__name__} must be a non-empty string.")

    def _same_namespace_value(self, other: object) -> str:
        if type(other) is not type(self):
            raise TypeError(
                f"compared a {type(self).__name__} with a {type(other).__name__}; "
                "sample IDs of different namespaces are matched only through the crosswalk."
            )
        return cast(_NamespacedId, other).value

    def __eq__(self, other: object) -> bool:
        return self.value == self._same_namespace_value(other)

    def __lt__(self, other: object) -> bool:
        return self.value < self._same_namespace_value(other)

    def __hash__(self) -> int:
        return hash(self.value)


class ResearchId(_NamespacedId):
    """An All of Us research ID (OMOP person_id): phenotypes, covariates, the long-read half."""

    __slots__ = ()


class SequencingId(_NamespacedId):
    """A DRAGEN sequencing sample name: the imputed half's VCF columns."""

    __slots__ = ()


class SampleName(_NamespacedId):
    """A person's name in the files of any other cohort."""

    __slots__ = ()


# The ID systems of a half's sample names: imputed halves have DRAGEN names, the long-read half AoU research IDs. Equal strings
# of the two are different people, so names are only mapped through the crosswalk (sample_crosswalk) or matched by genotype.
SAMPLE_NAMESPACES = {"dragen_sample": SequencingId, "research_id": ResearchId, "sample_name": SampleName}


@dataclass(frozen=True, slots=True)
class HalfSamples:
    """One half's sample names in store column order, with the namespace they are written in."""

    namespace: str
    names: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.namespace not in SAMPLE_NAMESPACES:
            raise ValueError(f"sample namespace must be one of {tuple(SAMPLE_NAMESPACES)}; got {self.namespace!r}.")
        if len(set(self.names)) != len(self.names) or not all(self.names):
            raise ValueError("a half lists a sample more than once or a blank sample name.")

    def sample_ids(self) -> tuple[SequencingId, ...] | tuple[ResearchId, ...] | tuple[SampleName, ...]:
        """The names typed by their namespace, so they can never be compared across namespaces."""
        return tuple(map(SAMPLE_NAMESPACES[self.namespace], self.names))


def write_half_samples(root: Path, half_index: int, samples: HalfSamples) -> None:
    """A half's sample manifest: its names in store column order and their namespace.

    The names are those of the source files, so the manifest stays in the workspace with the
    store.
    """
    directory = sample_directory(root, half_index)
    write_identifier_columns(
        directory / _ID_BYTES_COLUMN, directory / _ID_OFFSETS_COLUMN, samples.names, {"namespace": samples.namespace}
    )


def write_variant_ids(root: Path, chromosome: str, variant_ids: Sequence[str]) -> None:
    write_identifier_columns(
        variant_column_directory(root, chromosome, _ID_BYTES_COLUMN),
        variant_column_directory(root, chromosome, _ID_OFFSETS_COLUMN),
        variant_ids,
    )


@dataclass(frozen=True, slots=True)
class VariantTable:
    """One row per store record, in store order over all chromosomes. ``variant_class`` indexes ``VARIANT_CLASSES``;
    ``group_first`` is the first row of the record's unbreakable group (bubble, same position, duplicates or TR locus);
    ``sum_code`` and ``sum_code2`` are all samples' code sums, for pre-filtering only. ``annotations`` holds the other sidecar
    columns: categorical ones as int32 codes named by ``annotation_legends``, the rest as float64."""

    chromosome: NDArray
    position: I64Array
    genetic_position_cm: F64Array
    ref_length: NDArray
    alt_length: NDArray
    variant_class: U8Array
    codes_per_unit: U8Array
    value_origin: I64Array
    group_first: I64Array
    sum_code: NDArray
    sum_code2: NDArray
    annotations: dict[str, NDArray]
    annotation_legends: dict[str, tuple[str, ...]]
    id_bytes: U8Array
    id_offsets: I64Array

    @property
    def variant_count(self) -> int:
        return int(self.position.shape[0])

    def variant_ids(self, rows: NDArray) -> list[str]:
        """The IDs of ``rows``: each row's bytes are a slice (a view) of ``id_bytes``, so asking for a few IDs copies
        those IDs' bytes and never the whole buffer (a genome's IDs are gigabytes)."""
        return [
            self.id_bytes[int(self.id_offsets[row]) : int(self.id_offsets[row + 1])].tobytes().decode()
            for row in np.asarray(rows, dtype=np.int64)
        ]


def record_lengths(table: VariantTable) -> F64Array:
    """Each record's length in bases, NaN where it isn't known: the store's ``sv_length``, or how much the alleles differ in length where it has no
    such column. Where the column doesn't know, the alleles don't either: a symbolic one has the length of its name."""
    if "sv_length" in table.annotations:
        return np.asarray(table.annotations["sv_length"], dtype=np.float64)
    lengths = np.abs(np.asarray(table.ref_length, dtype=np.float64) - np.asarray(table.alt_length, dtype=np.float64))
    lengths[(lengths == 0) & (np.asarray(table.variant_class) != VARIANT_CLASSES.index(VariantClass.SNV))] = np.nan
    return lengths


def _read_variant_table(root: Path, manifest: Mapping[str, Any], half_indices: Sequence[int]) -> VariantTable:
    chromosomes = manifest["chromosomes"]
    record_counts = manifest["record_counts"]
    reserved = set(REQUIRED_VARIANT_COLUMNS) | {_ID_BYTES_COLUMN, _ID_OFFSETS_COLUMN}
    annotation_names: list[str] | None = None
    parts: dict[str, list[NDArray]] = {}
    annotation_parts: dict[str, list[NDArray]] = {}
    legends: dict[str, tuple[str, ...]] = {}
    chromosome_start = 0
    byte_start = 0
    for chromosome, record_count in zip(chromosomes, record_counts):
        present = sorted(path.name for path in (root / "variants" / chromosome).iterdir())
        missing = sorted(reserved - set(present))
        if missing:
            raise ValueError(f"variant table of {chromosome} lacks the columns {missing}; convert the store again.")
        names = [name for name in present if name not in reserved]
        if annotation_names is None:
            annotation_names = names
        elif names != annotation_names:
            raise ValueError(f"annotation columns of {chromosome} differ from those of {chromosomes[0]}.")
        columns: dict[str, NDArray] = {}
        for name in [*REQUIRED_VARIANT_COLUMNS, *names]:
            values, attributes = open_column(variant_column_directory(root, chromosome, name))
            if values.shape[0] != record_count:
                raise ValueError(f"variant column {chromosome}/{name} has {values.shape[0]} rows, not {record_count}.")
            columns[name] = values
            if name == "variant_class" and attributes.get("legend") != VARIANT_CLASS_LEGEND:
                raise ValueError(
                    f"{chromosome} was written with variant classes {attributes.get('legend')}, not "
                    f"{VARIANT_CLASS_LEGEND}; convert the store again."
                )
            if name in names and (values.dtype == np.bool_ or "legend" in attributes):
                legend = tuple(attributes["legend"]) if "legend" in attributes else ("false", "true")
                if legends.setdefault(name, legend) != legend:
                    raise ValueError(f"annotation {name} changes its legend at {chromosome}.")
        if sites_md5(columns["pos"], columns["ref_len"], columns["alt_len"]) != manifest["sites_md5"][chromosome]:
            raise ValueError(f"{chromosome} sites (pos, ref_len, alt_len) do not match the manifest md5.")
        if int(columns["variant_class"].max()) >= len(VARIANT_CLASSES):
            raise ValueError(f"{chromosome} has variant_class codes outside tuple(VariantClass).")
        copy_number = columns["variant_class"] == _COPY_NUMBER_CODE
        codes_per_unit = columns["codes_per_unit"].astype(np.uint8)
        value_origin = columns["value_origin"].astype(np.int64)
        if np.any(codes_per_unit == 0):
            raise ValueError(f"{chromosome} has a record with codes_per_unit 0.")
        if np.any(~copy_number & ((codes_per_unit != CODES_PER_DOSAGE) | (value_origin != 0))):
            raise ValueError(f"{chromosome} has an ALT-count record not decoded as code / {CODES_PER_DOSAGE}.")
        group_first = columns["group_first"].astype(np.int64)
        if np.any(group_first > np.arange(record_count)) or np.any(group_first < 0):
            raise ValueError(f"{chromosome} group_first must point at or before each row.")
        ids, _ = open_column(variant_column_directory(root, chromosome, _ID_BYTES_COLUMN))
        offsets, _ = open_column(variant_column_directory(root, chromosome, _ID_OFFSETS_COLUMN))
        if offsets.shape[0] != record_count + 1 or int(offsets[-1]) != ids.shape[0]:
            raise ValueError(f"variant ids of {chromosome} do not match its {record_count} records.")
        half_totals = {}
        for statistic in ("sum_code", "sum_code2"):
            total = np.zeros(record_count, dtype=np.uint64)
            for half in half_indices:
                values, _ = open_column(statistic_column_directory(root, half, chromosome, statistic))
                if values.shape[0] != record_count:
                    raise ValueError(f"statistic {statistic} of half{half}/{chromosome} has {values.shape[0]} rows.")
                total += values.astype(np.uint64)
            half_totals[statistic] = total
        for name, values in {
            "chromosome": np.full(record_count, _stored_number(chromosome), dtype=np.int8),
            "position": columns["pos"].astype(np.int64),
            "genetic_position_cm": columns["cm"].astype(np.float64),
            "ref_length": columns["ref_len"].astype(np.int32),
            "alt_length": columns["alt_len"].astype(np.int32),
            "variant_class": columns["variant_class"].astype(np.uint8),
            "codes_per_unit": codes_per_unit,
            "value_origin": value_origin,
            "group_first": group_first + chromosome_start,
            **half_totals,
            "id_bytes": np.asarray(ids),
            "id_offsets": offsets[:-1].astype(np.int64) + byte_start,
        }.items():
            parts.setdefault(name, []).append(values)
        for name in names:
            annotation_parts.setdefault(name, []).append(columns[name].astype(np.int32 if name in legends else np.float64))
        chromosome_start += record_count
        byte_start += int(ids.shape[0])
    parts["id_offsets"].append(np.array([byte_start], dtype=np.int64))
    return VariantTable(
        **{name: np.concatenate(values) for name, values in parts.items()},
        annotations={name: np.concatenate(values) for name, values in annotation_parts.items()},
        annotation_legends=legends,
    )


# ---- The store


def _read_tables_ahead(root: Path) -> None:
    """All files of a store but its codes are in the system's memory afterwards. They are some hundred small ones, and a network disk that is
    asked for one after the other takes its time for each."""
    codes = root / "dosage"
    tables = [path for path in root.rglob("*") if (path.name == _ZARR_METADATA_FILE or codes not in path.parents) and path.is_file()]
    with ThreadPoolExecutor(thread_name_prefix="dosage-store-tables") as pool:
        for _content in pool.map(Path.read_bytes, tables):
            pass


def _allow_open_files(required: int) -> None:
    """Raise the soft open-file limit to the hard one, which has to reach the store's ``required``. It is always raised, because more files are opened
    later: every finished model of a fit keeps its own open (``saved_values.read``), and a usual soft limit is 1,024."""
    hard = resource.getrlimit(resource.RLIMIT_NOFILE)[1]
    if hard != resource.RLIM_INFINITY and hard < required:
        raise RuntimeError(f"the store needs {required} open files but the hard limit is {hard}.")
    resource.setrlimit(resource.RLIMIT_NOFILE, (hard, hard))


@dataclass(frozen=True, slots=True)
class _SampleSelection:
    """Store columns a read returns, ascending, and whether they are all of them."""

    indices: I64Array
    complete: bool

    @classmethod
    def build(cls, sample_indices: NDArray | None, sample_count: int) -> _SampleSelection:
        if sample_indices is None:
            return cls(indices=np.arange(sample_count, dtype=np.int64), complete=True)
        indices = np.asarray(sample_indices, dtype=np.int64)
        if indices.ndim != 1 or indices.size == 0 or np.any(np.diff(indices) <= 0) or indices[0] < 0 or indices[-1] >= sample_count:
            raise ValueError("sample_indices must be sorted, distinct store columns.")
        return cls(indices=indices, complete=indices.size == sample_count)


class DosageStore:
    """An svpgs-store v1 opened for reading.

    The variant axis concatenates the chromosomes in manifest order and the sample axis the
    selected halves (all halves unless ``half_indices`` names a subset). The files of codes, nearly all of a store, may come
    later: one that isn't there when it is first read is asked for with ``bring`` (``CodeArray``).
    """

    def __init__(self, root: Path, half_indices: Sequence[int] | None = None, bring: Callable[[Path], None] | None = None) -> None:
        self.root = Path(root)
        manifest = read_manifest(self.root)
        _read_tables_ahead(self.root)
        self.chromosomes: tuple[str, ...] = tuple(manifest["chromosomes"])
        self.record_counts: tuple[int, ...] = tuple(manifest["record_counts"])
        all_half_counts = tuple(manifest["half_sample_counts"])
        selected = tuple(range(len(all_half_counts))) if half_indices is None else tuple(half_indices)
        if not selected or len(set(selected)) != len(selected) or not all(0 <= half < len(all_half_counts) for half in selected):
            raise ValueError(f"half_indices {half_indices} must be distinct indices below {len(all_half_counts)}.")
        self.half_indices = selected
        self.manifest_attributes: dict[str, Any] = manifest["attributes"]
        self.chromosome_starts = np.concatenate([[0], np.cumsum(self.record_counts)]).astype(np.int64)
        half_counts = [all_half_counts[half] for half in selected]
        self.half_sample_starts = np.concatenate([[0], np.cumsum(half_counts)]).astype(np.int64)
        self._arrays: list[list[CodeArray]] = []
        for half, sample_count in zip(selected, half_counts):
            arrays = [CodeArray(dosage_array_directory(self.root, half, chromosome), bring) for chromosome in self.chromosomes]
            for array, record_count in zip(arrays, self.record_counts):
                if (array.layout.row_count, array.layout.sample_count) != (record_count, sample_count):
                    raise ValueError(f"{array.directory} does not match the manifest's {record_count} x {sample_count}.")
            self._arrays.append(arrays)
        # One descriptor and one mapping per shard, on top of the descriptors already open.
        _allow_open_files(
            2 * sum(array.shard_count for arrays in self._arrays for array in arrays) + len(os.listdir("/dev/fd" if sys.platform == "darwin" else "/proc/self/fd"))
        )
        self.variant_table = _read_variant_table(self.root, manifest, selected)
        self.gene_copies: list[tuple[int, str, int]] | None = None
        """Which record takes away (-1) or adds (1) a working copy of which gene, where that is known (``known_genes.add_gene_columns``)."""
        self.reader_threads = available_processors()
        self._pool = ThreadPoolExecutor(max_workers=self.reader_threads, thread_name_prefix="dosage-store")

    @classmethod
    def open(cls, path: str | Path, half_indices: Sequence[int] | None = None, bring: Callable[[Path], None] | None = None) -> DosageStore:
        return cls(Path(path), half_indices, bring)

    @property
    def n_variants(self) -> int:
        return int(self.chromosome_starts[-1])

    @cached_property
    def digest(self) -> str:
        """The SHA-256 of the whole store (``tree_digest``), whose files stay as they are while it is open, so every byte is read once."""
        return tree_digest(self.root)

    def half_samples(self) -> tuple[HalfSamples, ...]:
        """Each selected half's sample manifest, in store column order.

        Halves stay separate: their names can be in different namespaces, so there is no
        concatenated list of names across halves.
        """
        manifests = []
        for position, half in enumerate(self.half_indices):
            directory = sample_directory(self.root, half)
            if not (directory / _ID_BYTES_COLUMN).exists():
                raise ValueError(f"{self.root} has no sample manifest for half{half}; convert the store again.")
            names = read_identifier_columns(directory / _ID_BYTES_COLUMN, directory / _ID_OFFSETS_COLUMN)
            expected = int(self.half_sample_starts[position + 1] - self.half_sample_starts[position])
            if len(names) != expected:
                raise ValueError(f"half{half}'s sample manifest lists {len(names)} samples, not {expected}.")
            namespace = open_column(directory / _ID_BYTES_COLUMN)[1]["namespace"]
            manifests.append(HalfSamples(namespace=namespace, names=names))
        return tuple(manifests)

    @property
    def n_samples(self) -> int:
        return int(self.half_sample_starts[-1])

    def _chromosome_pieces(self, start: int, stop: int) -> Iterator[tuple[int, int, int, int]]:
        """Yield (chromosome_index, local_start, local_stop, out_row) covering a global row range."""
        if not 0 <= start <= stop <= self.n_variants:
            raise IndexError(f"rows [{start}, {stop}) fall outside [0, {self.n_variants}).")
        cursor = start
        while cursor < stop:
            chromosome = int(np.searchsorted(self.chromosome_starts, cursor, side="right")) - 1
            chromosome_start = int(self.chromosome_starts[chromosome])
            piece_stop = min(stop, int(self.chromosome_starts[chromosome + 1]))
            yield chromosome, cursor - chromosome_start, piece_stop - chromosome_start, cursor - start
            cursor = piece_stop

    def _viewable(self, start: int, stop: int, selection: _SampleSelection) -> bool:
        if not selection.complete or len(self._arrays) != 1:
            return False
        pieces = list(self._chromosome_pieces(start, stop))
        return len(pieces) == 1 and self._arrays[0][pieces[0][0]].viewable(pieces[0][1], pieces[0][2])

    def _fill_piece(
        self,
        array: CodeArray,
        local_start: int,
        local_stop: int,
        half_columns: I64Array,
        destination: U8Array,
    ) -> None:
        """Read rows of one half into ``destination``, taking ``half_columns`` of that half."""
        if half_columns.size == array.layout.sample_count:
            array.read_rows_into(local_start, local_stop, destination)
            return
        if array.viewable(local_start, local_stop):
            full = array.view_rows(local_start, local_stop)
        else:
            full = scratch("gather_rows", (local_stop - local_start) * array.layout.sample_count).reshape(
                local_stop - local_start, array.layout.sample_count
            )
            array.read_rows_into(local_start, local_stop, full)
        if half_columns[-1] - half_columns[0] + 1 == half_columns.size:
            destination[...] = full[:, half_columns[0] : half_columns[-1] + 1]
        else:
            # _SampleSelection validated the columns, so "clip" never clips; "raise" would buffer the output twice.
            np.take(full, half_columns, axis=1, out=destination, mode="clip")

    def _read_into(self, start: int, stop: int, selection: _SampleSelection, out: U8Array) -> None:
        pieces = []
        output_column = 0
        for half_position, arrays in enumerate(self._arrays):
            half_start = int(self.half_sample_starts[half_position])
            half_stop = int(self.half_sample_starts[half_position + 1])
            lower, upper = np.searchsorted(selection.indices, [half_start, half_stop])
            if lower == upper:
                continue
            half_columns = selection.indices[lower:upper] - half_start
            output_columns = slice(output_column, output_column + int(upper - lower))
            output_column += int(upper - lower)
            for chromosome, local_start, local_stop, out_row in self._chromosome_pieces(start, stop):
                array = arrays[chromosome]
                inner_rows = array.layout.inner_rows
                step = -(-max(inner_rows, -(-(local_stop - local_start) // self.reader_threads)) // inner_rows) * inner_rows
                cuts = [local_start, *range((local_start // step + 1) * step, local_stop, step), local_stop]
                for piece_start, piece_stop in zip(cuts[:-1], cuts[1:]):
                    rows = slice(out_row + piece_start - local_start, out_row + piece_stop - local_start)
                    pieces.append((array, piece_start, piece_stop, half_columns, out[rows, output_columns]))
        # This thread reads the last piece itself: it would only wait for the others.
        tasks = [begin(self._pool, self._fill_piece, *piece) for piece in pieces[:-1]]
        try:
            for piece in pieces[-1:]:
                self._fill_piece(*piece)
        finally:
            wait(tasks)  # every piece is done with ``out`` before a failure is raised
        for task in tasks:
            task.result()

    def read_codes(
        self,
        start: int,
        stop: int,
        sample_indices: NDArray | None = None,
        out: U8Array | None = None,
    ) -> U8Array:
        """Codes [stop - start, selected samples], C-contiguous: a view of the page cache for every sample of a one-half raw store
        inside one shard, without ``out``; otherwise read in parallel into ``out`` or a new array."""
        selection = _SampleSelection.build(sample_indices, self.n_samples)
        rows = stop - start
        if out is None:
            if self._viewable(start, stop, selection):
                pieces = next(self._chromosome_pieces(start, stop))
                return self._arrays[0][pieces[0]].view_rows(pieces[1], pieces[2])
            out = np.empty((rows, selection.indices.size), dtype=np.uint8)
        if out.dtype != np.uint8 or out.shape != (rows, selection.indices.size) or not out.flags.c_contiguous:
            raise ValueError(f"out must be C-contiguous uint8 [{rows}, {selection.indices.size}].")
        self._read_into(start, stop, selection, out)
        return out

    def iter_codes(
        self,
        row_ranges: Sequence[tuple[int, int]],
        sample_indices: NDArray | None,
        budget: ComputeBudget,
    ) -> Iterator[tuple[int, int, U8Array]]:
        """Yield (start, stop, codes) for each range in order, reading ahead into a ring of buffers charged to the ledger
        (``_ring_depth``). A yielded block stays valid until the next one is asked for."""
        selection = _SampleSelection.build(sample_indices, self.n_samples)
        ranges = [(int(start), int(stop)) for start, stop in row_ranges]
        if not ranges:
            return
        widest = max(stop - start for start, stop in ranges)
        buffer_bytes = widest * selection.indices.size
        broker = broker_for(budget)
        depth = min(self._ring_depth(widest), broker.reclaimable(HOST) // max(buffer_bytes, 1))
        if depth < 2:
            raise MemoryError(f"double-buffering {widest}-row blocks needs {2 * buffer_bytes} host bytes: {broker.describe()}")
        in_flight: deque[Future[None]] = deque()

        def block(position: int) -> U8Array:
            start, stop = ranges[position]
            return ring[position % depth][: (stop - start) * selection.indices.size].reshape(stop - start, -1)

        def submit(position: int) -> None:
            in_flight.append(begin(prefetch, self._read_into, *ranges[position], selection, block(position)))

        # Every slot but the consumer's is read concurrently: one block has only as many independent pieces as inner
        # chunks, so a lone reader leaves most of the pool idle while it decodes or waits.
        with (
            broker.reserve(HOST, depth * buffer_bytes, "the dosage store's read-ahead ring"),
            ThreadPoolExecutor(max_workers=depth - 1, thread_name_prefix="dosage-store-prefetch") as prefetch,
        ):
            ring = [np.empty(buffer_bytes, dtype=np.uint8) for _ in range(depth)]
            try:
                for position in range(min(depth - 1, len(ranges))):
                    submit(position)
                for position, (start, stop) in enumerate(ranges):
                    in_flight.popleft().result()
                    if position + depth - 1 < len(ranges):
                        submit(position + depth - 1)
                    yield start, stop, block(position)
            finally:
                for pending in in_flight:
                    pending.cancel()

    def _ring_depth(self, rows: int) -> int:
        """Ring slots for blocks of ``rows``: the consumer's, two in flight so that readers start the next block while the last pieces
        of one finish, and more where a block has fewer pieces (one per inner chunk) than there are readers."""
        pieces = sum(min(self.reader_threads, -(-rows // arrays[0].layout.inner_rows)) for arrays in self._arrays)
        return 1 + max(2, -(-self.reader_threads // max(pieces, 1)))

    def close(self) -> None:
        self._pool.shutdown(wait=True)
        for arrays in self._arrays:
            for array in arrays:
                array.close()

    def __enter__(self) -> DosageStore:
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        self.close()


def write_variant_columns(root: Path, chromosome: str, table: VariantTable, rows: slice) -> None:
    """Write one chromosome's sidecar columns and ids from ``table[rows]`` (its rows, in store order)."""
    chromosome_start = rows.start
    for name, values, attributes in (
        ("pos", table.position[rows], {}),
        ("ref_len", table.ref_length[rows].astype(np.int32), {}),
        ("alt_len", table.alt_length[rows].astype(np.int32), {}),
        ("cm", table.genetic_position_cm[rows], {}),
        ("variant_class", table.variant_class[rows], {"legend": VARIANT_CLASS_LEGEND}),
        ("codes_per_unit", table.codes_per_unit[rows].astype(np.uint8), {}),
        ("value_origin", table.value_origin[rows].astype(np.int16), {}),
        ("group_first", table.group_first[rows] - chromosome_start, {}),
    ):
        write_column(variant_column_directory(root, chromosome, name), values, attributes)
    for name, values in table.annotations.items():
        legend = table.annotation_legends.get(name)
        write_column(variant_column_directory(root, chromosome, name), values[rows], {} if legend is None else {"legend": list(legend)})
    write_variant_ids(root, chromosome, table.variant_ids(np.arange(rows.start, rows.stop)))


def write_half_codes(
    root: Path,
    half_index: int,
    chromosome: str,
    record_count: int,
    sample_count: int,
    code_blocks: Iterable[U8Array],
    *,
    codec: Codec,
    shard_rows: int | None = None,
    inner_rows: int = DEFAULT_INNER_CHUNK_ROWS,
) -> tuple[I64Array, I64Array]:
    """Write one half's codes [records, samples] of one chromosome, and their statistics, from blocks of exactly
    ``record_count`` rows in store order; returns the per-record sums of code and code**2. Each block must be a new array: it is
    still read after the next one is asked for, so a reused buffer would store wrong codes without an error."""
    directory = dosage_array_directory(root, half_index, chromosome)
    layout = create_code_array(directory, record_count, sample_count, codec=codec, shard_rows=shard_rows, inner_rows=inner_rows)
    feed = _RowFeed(code_blocks)
    sums = np.zeros(record_count, dtype=np.int64)
    squares = np.zeros(record_count, dtype=np.int64)
    for shard_index in range(layout.shard_count):
        rows = slice(shard_index * layout.shard_rows, shard_index * layout.shard_rows + layout.shard_row_count(shard_index))
        with CodeShardWriter(directory, layout, shard_index) as writer:
            for piece in feed.take(rows.stop - rows.start):
                writer.write_rows(piece)
        sums[rows], squares[rows] = writer.sums, writer.squares
    if not feed.exhausted():
        raise ValueError("code_blocks hold more rows than the variant table.")
    write_column(statistic_column_directory(root, half_index, chromosome, "sum_code"), sums.astype(np.uint64))
    write_column(statistic_column_directory(root, half_index, chromosome, "sum_code2"), squares.astype(np.uint64))
    return sums, squares


class _RowFeed:
    """Re-cuts a stream of code blocks into pieces that never cross a requested row count."""

    def __init__(self, code_blocks: Iterable[U8Array]) -> None:
        self._blocks = iter(code_blocks)
        self._pending: U8Array | None = None

    def take(self, row_count: int) -> Iterator[U8Array]:
        remaining = row_count
        while remaining:
            if self._pending is None or self._pending.shape[0] == 0:
                self._pending = next(self._blocks, None)
                if self._pending is None:
                    return
            piece = self._pending[:remaining]
            self._pending = self._pending[piece.shape[0] :]
            remaining -= piece.shape[0]
            yield piece

    def exhausted(self) -> bool:
        return (self._pending is None or self._pending.shape[0] == 0) and next(self._blocks, None) is None


def chromosome_row_ranges(table: VariantTable) -> list[tuple[str, int, int]]:
    """(chromosome name, first row, stop row) of each chromosome, which must ascend in the table."""
    boundaries = np.flatnonzero(np.diff(table.chromosome.astype(np.int64))) + 1
    starts = np.concatenate([[0], boundaries]).astype(np.int64)
    stops = np.concatenate([boundaries, [table.variant_count]]).astype(np.int64)
    if np.any(np.diff(table.chromosome[starts].astype(np.int64)) <= 0):
        raise ValueError("variant_table rows must be grouped by ascending chromosome.")
    return [(CHROMOSOME_NAMES[int(table.chromosome[start])], int(start), int(stop)) for start, stop in zip(starts, stops)]


def write_dosage_store(
    path: str | Path,
    n_samples: int,
    variant_table: VariantTable,
    alleles: Iterable[tuple[str, str]],
    code_blocks: Iterable[U8Array],
    *,
    genome_build: str,
    codec: Codec,
    shard_rows: int | None = None,
    inner_rows: int = DEFAULT_INNER_CHUNK_ROWS,
) -> None:
    """Write a one-half store from code blocks [rows, n_samples] in store order, each a new array (``write_half_codes``). Their
    code sums must equal the table's ``sum_code`` and ``sum_code2``. The records' ``alleles``, REF and ALT, tell with the
    ``genome_build`` which of them another store shares; their lengths are the table's."""
    root = Path(path)
    table = variant_table
    ranges = chromosome_row_ranges(table)
    feed, named, identities = _RowFeed(code_blocks), iter(alleles), {}
    written_sums = np.zeros(table.variant_count, dtype=np.uint64)
    written_squares = np.zeros(table.variant_count, dtype=np.uint64)
    for chromosome, chromosome_start, chromosome_stop in ranges:
        rows = slice(chromosome_start, chromosome_stop)
        own = list(itertools.islice(named, chromosome_stop - chromosome_start))
        if [(len(ref), len(alt)) for ref, alt in own] != list(zip(table.ref_length[rows].tolist(), table.alt_length[rows].tolist())):
            raise ValueError(f"the alleles of {chromosome} do not have the variant table's lengths.")
        identities[chromosome] = chromosome_identity(
            genome_build=genome_build, chromosome=chromosome, positions=table.position[rows], refs=[ref for ref, _alt in own], alts=[alt for _ref, alt in own],
            identifiers=table.variant_ids(np.arange(chromosome_start, chromosome_stop)), ends=table.position[rows] + table.ref_length[rows] - 1, sv_types=[None] * len(own),
            sv_lengths=table.annotations["sv_length"][rows] if "sv_length" in table.annotations else np.full(len(own), np.nan),
            codes_per_unit=table.codes_per_unit[rows], value_origin=table.value_origin[rows],
        )
        write_variant_columns(root, chromosome, table, rows)
        sums, squares = write_half_codes(
            root,
            0,
            chromosome,
            chromosome_stop - chromosome_start,
            n_samples,
            feed.take(chromosome_stop - chromosome_start),
            codec=codec,
            shard_rows=shard_rows,
            inner_rows=inner_rows,
        )
        written_sums[rows], written_squares[rows] = sums.astype(np.uint64), squares.astype(np.uint64)
    if not feed.exhausted() or next(named, None) is not None:
        raise ValueError("code_blocks or alleles hold more rows than the variant table.")
    if not (np.array_equal(written_sums, table.sum_code) and np.array_equal(written_squares, table.sum_code2)):
        raise ValueError("the variant table's sum_code/sum_code2 disagree with the code blocks.")
    (root / IDENTITY_FILE).write_text(json.dumps(identities))
    write_manifest(
        root,
        chromosomes=[chromosome for chromosome, _, _ in ranges],
        record_counts=[stop - start for _, start, stop in ranges],
        half_sample_counts=[n_samples],
        chromosome_sites_md5=[
            sites_md5(table.position[start:stop], table.ref_length[start:stop], table.alt_length[start:stop]) for _, start, stop in ranges
        ],
    )


# ---- Scattered rows: Stage 0's candidates, an LD block's columns, a score's records
#
# A whole genome's fitted records are about 1 in 127 of the store's, so nearly every one lies alone among records no one reads. A zstd store
# decodes an inner chunk whole, so the wanted rows of one chunk are one read, from the first to the last, and a chunk is decoded once however
# many of its rows are wanted. The chunks are read on the store's reader threads at once, which keeps the decoders and the disk's queue busy;
# one chunk-wide buffer a thread is all the memory that adds, charged to the current ledger for the reader's lifetime.


def row_chunks(chromosome_starts: I64Array, rows: I64Array) -> I64Array:
    """The inner chunk of each store row, numbered through the store: each chromosome's arrays start a chunk."""
    first_chunks = np.concatenate(([0], np.cumsum(-(-np.diff(chromosome_starts) // DEFAULT_INNER_CHUNK_ROWS))))
    chromosome = np.searchsorted(chromosome_starts, rows, side="right") - 1
    return first_chunks[chromosome] + (rows - chromosome_starts[chromosome]) // DEFAULT_INNER_CHUNK_ROWS


def finish(reads: list[Future[None]]) -> None:
    """Wait for every read, so that none writes afterwards, then raise what any of them raised."""
    wait(reads)
    for read in reads:
        read.result()


class StoreRowReader:
    """Reads ascending rows of ``store`` over every sample, or over its ascending ``columns``."""

    def __init__(self, store: Any, columns: I64Array | None = None) -> None:
        self._store = store
        self._columns = columns
        self._width = int(store.n_samples if columns is None else columns.shape[0])
        threads = int(store.reader_threads)
        self._pool = ThreadPoolExecutor(max_workers=threads, thread_name_prefix="store-rows")
        self._buffers = threading.local()
        broker = current_broker()
        if broker is not None:
            lease = broker.reserve(HOST, threads * DEFAULT_INNER_CHUNK_ROWS * self._width, "the store row reader's chunk buffers")
            lease.release_with(self)

    def start(self, rows: I64Array, out: U8Array, shift: int = 0) -> list[Future[None]]:
        """Begin filling ``out[k]`` with the codes of row ``rows[k]`` less ``shift``, modulo 256; ``finish`` the reads
        before using ``out``."""
        return [begin(self._pool, self._read, rows[part], out[part], shift) for part in self._chunks(rows)]

    def fill(self, rows: I64Array, out: U8Array) -> None:
        """``out[k]`` has the codes of row ``rows[k]`` afterwards. This thread reads them, and others read beside it for themselves."""
        for part in self._chunks(rows):
            self._read(rows[part], out[part], 0)

    def _chunks(self, rows: I64Array) -> list[slice]:
        """The parts of ``rows`` that lie in one chunk of the store each."""
        cuts = np.flatnonzero(np.diff(row_chunks(self._store.chromosome_starts, rows))) + 1
        bounds = np.unique([0, *cuts.tolist(), rows.shape[0]]).tolist()
        return [slice(first, last) for first, last in zip(bounds[:-1], bounds[1:])]

    def read(self, rows: I64Array, out: U8Array | None = None) -> U8Array:
        """The codes of ``rows`` in a new array, or in the first rows of ``out``, whose memory needn't be found and cleared again."""
        codes = np.empty((rows.shape[0], self._width), dtype=np.uint8) if out is None else out[: rows.shape[0]]
        finish(self.start(rows, codes))
        return codes

    def _read(self, rows: I64Array, out: U8Array, shift: int) -> None:
        low, high = int(rows[0]), int(rows[-1]) + 1
        if high - low == rows.shape[0] and out.flags.c_contiguous:
            self._store.read_codes(low, high, self._columns, out=out)
            if shift:
                np.subtract(out, np.uint8(shift), out=out)
            return
        if not hasattr(self._buffers, "codes"):
            self._buffers.codes = np.empty(DEFAULT_INNER_CHUNK_ROWS * self._width, dtype=np.uint8)
        span = self._buffers.codes[: (high - low) * self._width].reshape(high - low, self._width)
        self._store.read_codes(low, high, self._columns, out=span)
        np.subtract(span[rows - low], np.uint8(shift), out=out)
