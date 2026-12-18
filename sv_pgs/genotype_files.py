"""``sv-pgs import``: genotypes from the files people have, VCF, BCF, PLINK 1 and BGEN, into the store that a fit reads.

Each file is read in pieces, by as many processes as there are processors: a VCF or BCF with an index by stretches of its chromosomes, PLINK and
BGEN by runs of records, a VCF without an index as one piece. A piece leaves its records' codes and sites in a folder beside the store (``finished``),
so an import that was stopped goes on after its last finished piece. Then each chromosome's records are put in order and written."""
from __future__ import annotations

import contextlib
import json
import multiprocessing
import os
import re
import sqlite3
import struct
import time
import zlib
from collections import Counter, deque
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, ThreadPoolExecutor, wait
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import zstandard

from sv_pgs._typing import BoolArray, F64Array, I64Array, NDArray, U8Array
from sv_pgs.code_arrays import DEFAULT_INNER_CHUNK_ROWS, MAXIMUM_CODE, MISSING_CODE, ZSTD_LEVEL
from sv_pgs.config import InputError, VariantClass
from sv_pgs.copy_number import copy_number_codes_per_unit, modal_copy_numbers
from sv_pgs.dosage_store import (
    CHROMOSOME_NAMES, CHROMOSOMES, CODES_PER_DOSAGE, MAXIMUM_DOSAGE_MILLI, VARIANT_CLASSES, DosageStore, HalfSamples, VariantTable, encode_dosage_milli,
    sites_md5, write_half_codes, write_half_samples, write_manifest, write_variant_columns,
)
from sv_pgs.finished import IDENTITY_FILE, NOT_STATED, Unit, chromosome_identity, digest, file_digest, remove_tree
from sv_pgs.genome_build import BUILDS as _TOLD_BY_PLACES, FILE, build_of, known_places, not_of
from sv_pgs.progress import kept_in, spelled, tell
from sv_pgs.tables import read_table, write_packed, write_table
from sv_pgs.variant_typing import COMMUNITY_SV_MINIMUM_LENGTH, REPLACED_BASE, alt_is_symbolic_or_breakend, replaced_bases, structural_variant_class_from_token, variant_class_and_length
from sv_pgs.x_copies import HAPLOID, MOST_WRONG, OneCopy, X, counted, outside_the_ends, told, who_has_one

# The INFO fields in which the plain imputation tools report their own r^2: GLIMPSE2 and IMPUTE5
# write INFO, Beagle 5 DR2, Minimac4 R2. A plain batch's header declares exactly one of them.
REPORTED_R2_FIELDS = ("INFO", "DR2", "R2")
SITES_FILE, CODES = "sites.vcf.gz", "CODES"
"""The store's records with their alleles, one ALT each, in its order and without genotypes; and the fact in it that says how many codes a copy number has for each copy."""
X_FILE = "x_copies.tsv"
"""How many copies of X each person has, in a store that has X."""
STRETCH_BASES = 10_000_000
"""By hand: the bases of a chromosome that one piece of a VCF or BCF takes. The store is the same for any number: a stop costs each processor the piece it is at, and each piece opens the file anew. What
opening it costs, measured as the import begins, replaces the number."""
PIECE_RECORDS = 20_000
"""By hand: the records that one piece of a PLINK or BGEN file takes. The same holds for it, and the same replaces it."""
_TOLD_EVERY = 60.0
"""Seconds between two lines about how far the import is: a minute. Nothing that is written depends on it."""
_NOT_A_VARIANT = ("*", "<*>", "<NON_REF>")
_NAMES_OF_X = frozenset({"x", "23", "xy", "25", "par1", "par2"})
"""PLINK gives the ends that X shares with Y a number or names of their own; their places are X's."""
_OTHER_SEQUENCE = "not on chromosomes 1 to 22 or X"
_MEN = {"1": True, "m": True, "male": True, "2": False, "f": False, "female": False}
"""Whether somebody is a man, by PLINK's numbers and in words."""
_GRCH38 = (
    248_956_422, 242_193_529, 198_295_559, 190_214_555, 181_538_259, 170_805_979, 159_345_973, 145_138_636, 138_394_717, 133_797_422, 135_086_622, 133_275_309,
    114_364_328, 107_043_718, 101_991_189, 90_338_345, 83_257_441, 80_373_285, 58_617_616, 64_444_167, 46_709_983, 50_818_468, 156_040_895,
)
"""The bases of chromosomes 1 to 22 and X in GRCh38, from UCSC's hg38.chrom.sizes."""
_GRCH37 = (
    249_250_621, 243_199_373, 198_022_430, 191_154_276, 180_915_260, 171_115_067, 159_138_663, 146_364_022, 141_213_431, 135_534_747, 135_006_516, 133_851_895,
    115_169_878, 107_349_540, 102_531_392, 90_354_753, 81_195_210, 78_077_248, 59_128_983, 63_025_520, 48_129_895, 51_304_566, 155_270_560,
)
"""The bases of chromosomes 1 to 22 and X in GRCh37, from UCSC's hg19.chrom.sizes."""
_CHM13 = (
    248_387_328, 242_696_752, 201_105_948, 193_574_945, 182_045_439, 172_126_628, 160_567_428, 146_259_331, 150_617_247, 134_758_134, 135_127_769, 133_324_548,
    113_566_686, 101_161_492, 99_753_195, 96_330_374, 84_276_897, 80_542_538, 61_707_364, 66_210_255, 45_090_682, 51_324_926, 154_259_566,
)
"""The bases of chromosomes 1 to 22 and X in T2T-CHM13, from UCSC's hs1.chrom.sizes."""
_LENGTHS = {"GRCh38": _GRCH38, "GRCh37": _GRCH37, "T2T-CHM13": _CHM13}
"""No two of these numbers are the same, so each chromosome's length tells the build."""
BUILDS = tuple(_LENGTHS)
_BUILD_OF = {(chromosome, length): build for build, lengths in _LENGTHS.items() for chromosome, length in enumerate(lengths, start=1)}


def declared_header_fields(path: str | Path) -> set[tuple[str, str]]:
    """The (kind, ID) pairs a VCF/BCF header declares, e.g. ("FORMAT", "GP") or ("INFO", "DR2")."""
    from cyvcf2 import VCF

    reader = VCF(str(path))
    try:
        return {(str(header.type), str(header.info().get("ID"))) for header in reader.header_iter()}
    finally:
        reader.close()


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


@dataclass(frozen=True, slots=True)
class Site:
    """One record of the store: an ALT allele, or a copy number."""

    position: int
    identifier: str
    ref: str
    alt: str
    sv_type: str | None
    end: int | None
    kind: VariantClass
    length: float
    quality: float
    """The squared correlation of the record's values with the true genotypes, as far as the file tells it."""
    imputed: bool = False
    codes_per_unit: int = CODES_PER_DOSAGE
    value_origin: int = 0

    def line(self) -> str:
        return "\t".join((
            str(self.position), self.identifier, self.ref, self.alt, self.sv_type or "", "" if self.end is None else str(self.end), self.kind.value, repr(self.length), repr(self.quality),
            str(int(self.imputed)), str(self.codes_per_unit), str(self.value_origin),
        )) + "\n"

    @classmethod
    def of(cls, line: str) -> Site:
        position, identifier, ref, alt, sv_type, end, kind, length, quality, imputed, units, origin = line.rstrip("\n").split("\t")
        return cls(int(position), identifier, ref, alt, sv_type or None, int(end) if end else None, VariantClass(kind), float(length), float(quality), imputed == "1", int(units), int(origin))


StatedSvs = Mapping[str, tuple[str, float]]
"""The type and the length that the table of ``--svs`` gives, by the record's ID."""
Records = Iterator[tuple[int | None, Site | str, U8Array | None]]
"""A chromosome's number, the site and everybody's codes; or None and why a record is left out. On X the codes are as the file has them, ``x_copies`` settles them."""


def chromosome_of(name: str) -> int | None:
    """The number of an autosome or of X, however the file writes it; None for every other sequence."""
    plain = name.lower().removeprefix("chr")
    return X if plain in _NAMES_OF_X else CHROMOSOMES.get(f"chr{plain.lstrip('0')}")


def _coded(values: NDArray, where: str, chromosome: int) -> tuple[U8Array, float]:
    """ALT dosages, NaN where there is none, as codes, and the share of people who have one. Whoever has none gets the others' mean (``_filled``)."""
    called = ~np.isnan(values)
    milli = np.rint(values[called].astype(np.float64) * 1000.0)  # the store counts in thousandths of an allele
    if milli.size and not 0 <= milli.min() <= milli.max() <= MAXIMUM_DOSAGE_MILLI:
        raise InputError(f"{where}: a dosage is {values[called][np.argmax(np.abs(milli - 1000))]:g}; a dosage of an ALT allele lies between 0 and 2")
    codes = np.empty(values.shape[0], dtype=np.uint8)
    codes[called] = encode_dosage_milli(milli.astype(np.int64))
    return _filled(codes, called, chromosome), milli.size / values.shape[0]


def _filled(codes: U8Array, called: BoolArray, chromosome: int) -> U8Array:
    """The mean of the others' codes for whoever has no value; on X a mark, because the others' aren't on one scale yet."""
    if not called.all():
        codes[~called] = MISSING_CODE if chromosome == X or not called.any() else np.rint(codes[called].mean())
    return codes


def _dosage_quality(codes: U8Array, spread: float = 1.0) -> float:
    """How well a record is imputed, where the file doesn't say: the variance of its dosages over that of genotypes at its frequency, which is ``spread`` times that of two copies."""
    dosage = codes / CODES_PER_DOSAGE
    frequency = dosage.mean() / 2.0
    expected = 2.0 * frequency * (1.0 - frequency) * spread
    return float(min(1.0, dosage.var() / expected)) if expected > 0 else 0.0


def _estimated(codes: U8Array, chromosome: int) -> float:
    """``_dosage_quality``; on X there is none before the codes are settled."""
    return float("nan") if chromosome == X else _dosage_quality(codes)


def _typed(position: int, ref: str, alt: str, sv_type: str | None, sv_length: float | None, end: int | None, stated: tuple[str, float] | None) -> tuple[str | None, VariantClass, float]:
    """A record's SVTYPE, class and length, from the table of SVs where it has the record."""
    if stated is not None:
        return stated[0], structural_variant_class_from_token(stated[0]), stated[1]
    if copies := re.fullmatch(r"<CN(\d+)>", alt):  # the number of copies that the allele has, as 1000 Genomes writes it
        sv_type = "DEL" if int(copies[1]) == 0 else "DUP"
    kind, length = variant_class_and_length(pos=position, ref=ref, alt=alt, svtype=sv_type, svlen=sv_length, info_end=end)
    # Its values are counts of the allele: it was given no copy numbers.
    return sv_type, VariantClass.OTHER_COMPLEX_SV if kind == VariantClass.COPY_NUMBER else kind, length


def _turned(ref: str, alt: str, values: NDArray, copies: NDArray | float = 2.0) -> tuple[str, str, NDArray]:
    """The alleles of a record of a PLINK or BGEN file and the dosages of the second. An allele without a sequence, such as <DEL>, is what has changed, and the other one the reference, whichever the
    file names first: PLINK orders the two by how common they are. ``copies``: how many each person's value counts, one where a BGEN file gives a man's X so."""
    return (alt, ref, copies - values) if alt_is_symbolic_or_breakend(ref) and not alt_is_symbolic_or_breakend(alt) else (ref, alt, values)


def _named(identifier: str | None, chromosome: int, position: int, ref: str, alt: str, kind: VariantClass, length: float) -> str:
    """A record's own ID, or one made from its place and its alleles; a structural variant's from its kind and length, because its alleles can have thousands of bases."""
    if identifier and identifier != ".":
        return identifier
    if max(len(ref), len(alt)) <= COMMUNITY_SV_MINIMUM_LENGTH and not alt_is_symbolic_or_breakend(alt):
        return f"{CHROMOSOME_NAMES[chromosome]}:{position}:{ref}:{alt}"
    return f"{CHROMOSOME_NAMES[chromosome]}:{position}:{kind.value}:{length:g}"


# ---- VCF and BCF


def _vcf_people(path: Path) -> list[str]:
    from cyvcf2 import VCF

    try:
        reader = VCF(str(path))
    except OSError as error:
        raise InputError(f"{path} can't be read as a VCF or BCF: {error}") from error
    names = [str(name) for name in reader.samples]
    reader.close()
    declared = declared_header_fields(path)
    if not names or not {("FORMAT", "GT"), ("FORMAT", "DS")} & declared:
        raise InputError(f"{path} holds no genotypes: a record needs FORMAT/DS (imputed dosages) or FORMAT/GT (calls)")
    return names


@contextlib.contextmanager
def _without_stderr() -> Iterator[None]:
    """cyvcf2 writes a line for each chromosome that an index doesn't have."""
    kept, nothing = os.dup(2), os.open(os.devnull, os.O_WRONLY)
    os.dup2(nothing, 2)
    try:
        yield
    finally:
        os.dup2(kept, 2)
        os.close(kept)
        os.close(nothing)


def _vcf_pieces(path: Path) -> tuple[list[tuple[Any, ...]], str | None]:
    """The file's stretches (region, first and last position), or one of everything where it has no index; and its genome build, where its header tells it."""
    from cyvcf2 import VCF

    reader = VCF(str(path))
    try:
        lengths = dict(zip(reader.seqnames, reader.seqlens))
    except AttributeError:  # the header gives none
        lengths = {}
    builds = {_BUILD_OF[own] for name, length in lengths.items() if (own := (chromosome_of(name), length)) in _BUILD_OF}
    build = builds.pop() if len(builds) == 1 else None  # a header put together from files of two builds tells none
    if not any(Path(f"{path}{ending}").exists() for ending in (".tbi", ".csi")):
        tell(f"{path.name} has no index, so one processor reads it alone; after `bcftools index {path}` all of them do")
        return [()], build
    pieces: list[tuple[Any, ...]] = []
    for name in reader.seqnames:
        if chromosome_of(name) is None:
            continue
        with _without_stderr():
            there = next(iter(reader(name)), None) is not None
        if there and lengths.get(name, 0) > 0:
            starts = range(1, lengths[name] + 1, STRETCH_BASES)
            pieces += [(f"{name}:{first}-{first + STRETCH_BASES - 1}", first, first + STRETCH_BASES - 1) for first in starts[:-1]]
            # The last one has no end: a header can have the lengths of another build, and the records beyond them would be lost without a word.
            pieces.append((f"{name}:{starts[-1]}-", starts[-1], 2**31))
        elif there:
            pieces.append((name, 1, 2**31))  # VCF's and BCF's positions are 32-bit integers with a sign, so all lie below 2**31
    reader.close()
    return pieces, build


def _vcf_records(path: Path, piece: tuple[Any, ...], columns: Any, svs: StatedSvs, haploid: I64Array) -> Records:
    from cyvcf2 import VCF

    declared = declared_header_fields(path)
    reported = next((field for field in REPORTED_R2_FIELDS if ("INFO", field) in declared), None)
    has_dosage, has_copies = ("FORMAT", "DS") in declared, ("FORMAT", "CN") in declared
    reader = VCF(str(path), gts012=True, strict_gt=True)
    for record in reader(piece[0]) if piece else reader:
        # A stretch also gives the records that begin before it and reach into it.
        if piece and not piece[1] <= record.POS <= piece[2]:
            continue
        chromosome, position, ref = chromosome_of(record.CHROM), int(record.POS), str(record.REF)
        if chromosome is None:
            yield None, _OTHER_SEQUENCE, None
            continue
        alts = [str(alt) for alt in record.ALT]
        if not alts:
            yield None, "without an ALT allele", None
            continue
        where, info = f"{path}, {record.CHROM}:{position}", record.INFO
        sv_type, end, sv_lengths = info.get("SVTYPE"), info.get("END"), info.get("SVLEN")
        sv_lengths = [] if sv_lengths is None else np.abs(np.atleast_1d(sv_lengths)).astype(float).tolist()
        fields = record.FORMAT
        alleles = record.genotype.array()[columns, :-1] if "GT" in fields and (chromosome == X or len(alts) > 1) else None  # -1 where one is missing, -2 where somebody has fewer
        if chromosome == X and alleles is not None:
            haploid += (alleles[:, 0] >= 0) & (alleles[:, 1:] == -2).all(axis=1)
        if has_copies and "CN" in fields and (sv_type == "CNV" or alts[0].startswith("<CN")):
            copies = record.format("CN")[columns, 0]
            called = copies >= 0
            if not called.any():
                yield None, "without a genotype", None
                continue
            most = int(copies[called].max()) * (2 if chromosome == X else 1)  # a man's one copy counts as two
            if most > MAXIMUM_CODE:
                raise InputError(f"{where}: a copy number of {copies.max()}; {MAXIMUM_CODE} is the largest that can be stored" + ", and on chromosome X half of it" * (chromosome == X))
            units, origin = int(copy_number_codes_per_unit(most)), -int(modal_copy_numbers(copies[None], called[None])[0])
            codes = _filled((np.where(called, copies, 0).astype(np.int64) * units).astype(np.uint8), called, chromosome)
            length = sv_lengths[0] if sv_lengths else float((end or position) - position)
            identifier = _named(record.ID, chromosome, position, ref, "<CNV>", VariantClass.COPY_NUMBER, length)
            yield chromosome, Site(position, identifier, ref, "<CNV>", "CNV", end, VariantClass.COPY_NUMBER, length, float(called.mean()), False, units, origin), codes
            continue
        dosages = record.format("DS") if has_dosage and "DS" in fields else None
        r2 = None if reported is None else info.get(reported)
        names = (record.ID or "").split(";")
        for place, alt in enumerate(alts):
            if alt in _NOT_A_VARIANT:
                continue
            values = dosages[columns, place] if dosages is not None and dosages.shape[1] == len(alts) else None
            imputed = values is not None and not np.isnan(values).all()
            if not imputed:
                if "GT" not in fields:
                    yield None, "without a genotype", None
                    continue
                if alleles is None:
                    calls = record.gt_types[columns]
                    values = np.where(calls == 3, np.nan, calls)  # cyvcf2 writes 3 where somebody has no call
                else:
                    values = np.where((alleles == -1).any(axis=1), np.nan, (alleles == place + 1).sum(axis=1))
            codes, share = _coded(values, where, chromosome)
            if not share:
                yield None, "without a genotype", None
                continue
            own = r2[place] if isinstance(r2, tuple) and len(r2) == len(alts) else r2
            # Minimac's R2 is a ratio of variances and can pass 1.
            quality = share if not imputed else min(max(float(own), 0.0), 1.0) if isinstance(own, (int, float)) and np.isfinite(own) else _estimated(codes, chromosome)
            identifier = record.ID if len(alts) == 1 else names[place] if len(names) == len(alts) else f"{record.ID}:{place + 1}" if record.ID else None
            own_length = None if not sv_lengths else sv_lengths[place] if len(sv_lengths) == len(alts) else sv_lengths[0]
            kind_of, kind, length = _typed(position, ref, alt, sv_type, own_length, end, svs.get(identifier or ""))
            yield chromosome, Site(position, _named(identifier, chromosome, position, ref, alt, kind, length), ref, alt, kind_of, end, kind, length, quality, imputed), codes


# ---- PLINK 1

_PLINK_HEAD = b"\x6c\x1b\x01"
"""What a .bed begins with; the last byte says that one record comes after the other."""
_PLINK_VALUES = np.array([2.0, np.nan, 1.0, 0.0], dtype=np.float32)[(np.arange(256)[:, None] >> np.array([0, 2, 4, 6])) & 3]
"""The copies of the first allele of the .bim that four people have, by the byte that holds them."""


def _plink_width(people: int) -> int:
    """The bytes of a record: 4 people share one."""
    return -(-people // 4)


def _plink_men(path: Path) -> list[bool | None]:
    """Whether each of the people is a man; None where the file doesn't say."""
    rows = (line.split() for line in path.with_suffix(".fam").read_text().splitlines() if line.strip())
    return [_MEN.get(sex.lower()) for _family, _name, _father, _mother, sex, *_trait in rows]


def _plink_people(path: Path) -> list[str]:
    for ending in (".bim", ".fam"):
        if not path.with_suffix(ending).exists():
            raise InputError(f"{path} needs {path.with_suffix(ending).name} beside it")
    with open(path, "rb") as handle:
        if handle.read(len(_PLINK_HEAD)) != _PLINK_HEAD:
            raise InputError(f"{path} is not a PLINK 1 .bed file with one record after the other")
    rows = [line.split() for line in path.with_suffix(".fam").read_text().splitlines() if line.strip()]
    names = [row[1] for row in rows]
    return names if len(set(names)) == len(names) else [f"{row[0]}_{row[1]}" for row in rows]


def _plink_pieces(path: Path) -> list[tuple[Any, ...]]:
    """Runs of records: the first, how many, and where their lines lie in the .bim."""
    text = np.fromfile(path.with_suffix(".bim"), dtype=np.uint8)
    ends = np.flatnonzero(text == ord("\n")) + 1
    if text.size and (not ends.size or ends[-1] != text.size):
        ends = np.append(ends, text.size)
    records = ends.size
    if path.stat().st_size != (needed := len(_PLINK_HEAD) + records * _plink_width(len(_plink_people(path)))):
        raise InputError(f"{path} has {path.stat().st_size:,} bytes, but {records:,} records of {path.with_suffix('.bim').name} and the people of {path.with_suffix('.fam').name} need {needed:,}")
    edges = np.concatenate([[0], ends]).tolist()
    return [(first, min(PIECE_RECORDS, records - first), edges[first], edges[min(first + PIECE_RECORDS, records)]) for first in range(0, records, PIECE_RECORDS)]


def _plink_records(path: Path, piece: tuple[Any, ...], columns: Any, svs: StatedSvs, _haploid: I64Array) -> Records:
    first, count, start, stop = piece
    with open(path.with_suffix(".bim"), "rb") as handle:
        handle.seek(start)
        lines = handle.read(stop - start).decode().splitlines()
    people = len(_plink_people(path))
    width = _plink_width(people)
    packed = np.memmap(path, dtype=np.uint8, mode="r", offset=len(_PLINK_HEAD) + first * width, shape=(count, width))
    for line, row in zip(lines, packed, strict=True):
        name, identifier, _morgans, at, alt, ref = line.split()
        chromosome, position = chromosome_of(name), int(at)
        if chromosome is None:
            yield None, _OTHER_SEQUENCE, None
            continue
        if alt == "0":
            yield None, "without an ALT allele", None
            continue
        ref, alt, values = _turned(ref, alt, _PLINK_VALUES[row].reshape(-1)[:people][columns])
        codes, share = _coded(values, f"{path}, {name}:{at}", chromosome)
        if not share:
            yield None, "without a genotype", None
            continue
        sv_type, kind, length = _typed(position, ref, alt, None, None, None, svs.get(identifier))
        yield chromosome, Site(position, _named(identifier, chromosome, position, ref, alt, kind, length), ref, alt, sv_type, None, kind, length, share), codes


# ---- BGEN


class _Bgen(NamedTuple):
    first: int
    """The byte at which the first record begins."""
    records: int
    people: int
    compression: int
    names: list[str]


def _next(handle: Any, form: str) -> tuple[Any, ...]:
    """The next values of a file, in ``struct``'s way to write their form."""
    return struct.unpack(form, handle.read(struct.calcsize(form)))


def _bgen_header(path: Path) -> _Bgen:
    """The header as BGEN 1.2 lays it out. Its first number says where the first record begins, counted from byte 4. The flags hold the compression in their lowest two bits (mask 3), the layout in
    the next four (mask 15), and in bit 31 whether the people's names follow."""
    with open(path, "rb") as handle:
        offset, header, records, people, magic = _next(handle, "<IIII4s")
        handle.seek(header)
        flags, = _next(handle, "<I")
        if magic not in (b"bgen", b"\0\0\0\0"):
            raise InputError(f"{path} is not a BGEN file")
        if (flags >> 2) & 15 != 2:
            raise InputError(f"{path} is in BGEN's old layout; `plink2 --bgen {path} ref-first --export bgen-1.2 bits=8` writes the present one")
        names: list[str] = []
        if flags >> 31:
            _length, count = _next(handle, "<II")
            names = [handle.read(_next(handle, "<H")[0]).decode() for _person in range(count)]
    return _Bgen(offset + 4, records, people, flags & 3, names)


def _bgen_people(path: Path) -> list[str]:
    header, beside = _bgen_header(path), path.with_suffix(".sample")
    if header.names:
        return header.names
    if not beside.exists():
        raise InputError(f"{path} doesn't name its people, and there is no {beside.name} beside it")
    # Two lines of headings; the second column is the person's own ID.
    names = [line.split()[1] for line in beside.read_text().splitlines()[2:] if line.strip()]
    if len(names) != header.people:
        raise InputError(f"{beside} has {len(names):,} people, and {path.name} {header.people:,}")
    return names


def _bgen_men(path: Path) -> list[bool | None]:
    """Whether each of the people is a man, by the column ``sex`` of the .sample file; None where it doesn't say."""
    beside = path.with_suffix(".sample")
    head, _types, *rows = [line.split() for line in beside.read_text().splitlines() if line.strip()] if beside.exists() else ([], [])
    at = next((place for place, name in enumerate(head) if name.lower() == "sex"), None)
    return [None] * _bgen_header(path).people if at is None else [_MEN.get(row[at].lower()) for row in rows]


def _bgen_site(handle: Any) -> tuple[str, str, int, list[str], int]:
    """A record's chromosome, ID, position and alleles, and how many bytes its genotypes take, which come next."""
    def text(size: str) -> str:
        length, = _next(handle, size)
        return handle.read(length).decode()

    first, second, chromosome = text("<H"), text("<H"), text("<H")
    position, count = _next(handle, "<IH")
    alleles = [text("<I") for _allele in range(count)]
    return chromosome, second or first, position, alleles, _next(handle, "<I")[0]


def _bgen_pieces(path: Path) -> list[tuple[Any, ...]]:
    """Runs of records: the byte at which each begins, and how many it has."""
    header, index = _bgen_header(path), Path(f"{path}.bgi")
    if index.exists():
        with contextlib.closing(sqlite3.connect(f"file:{index}?mode=ro", uri=True)) as table:
            starts = [start for start, in table.execute("SELECT file_start_position FROM Variant ORDER BY file_start_position")]
        if len(starts) != header.records:
            raise InputError(f"{index} lists {len(starts):,} records, and {path.name} has {header.records:,}: make the index again")
    else:
        starts = []
        with open(path, "rb") as handle:
            handle.seek(header.first)
            for _record in range(header.records):
                starts.append(handle.tell())
                handle.seek(_bgen_site(handle)[-1], os.SEEK_CUR)
    return [(starts[first], min(PIECE_RECORDS, header.records - first)) for first in range(0, header.records, PIECE_RECORDS)]


def _bgen_dosages(block: bytes, where: str, chromosome: int) -> tuple[F64Array, BoolArray]:
    """The dosages of the second allele from the probabilities of a record with two alleles, NaN where a person has none; and who has one copy of the chromosome. A probability takes 1 to 32 bits: with
    8, 16 or 32 it is a whole number of bytes and read as such, else bit by bit."""
    form = "<IHBB"
    count, _alleles, fewest, most = struct.unpack_from(form, block)
    if most != 2 or fewest != 2 and (fewest != 1 or chromosome != X):
        raise InputError(f"{where}: somebody has {fewest if fewest != 2 else most} copies of {CHROMOSOME_NAMES[chromosome]}; everybody needs two" + ", or one" * (chromosome == X))
    head = struct.calcsize(form)
    states, (phased, bits), data = np.frombuffer(block, np.uint8, count, head), block[head + count : head + count + 2], block[head + count + 2 :]
    single = (states & 63) == 1  # the lowest six bits are the copies, and there is a probability for each
    total = 2 * count - int(np.count_nonzero(single))
    if bits in (8, 16, 32):
        whole = np.frombuffer(data, f"<u{bits // 8}", total).astype(np.float64)
    else:
        whole = np.unpackbits(np.frombuffer(data, np.uint8), bitorder="little")[: total * bits].reshape(-1, bits) @ (2.0 ** np.arange(bits))
    whole /= 2.0**bits - 1.0
    if total == 2 * count:
        first, second = whole.reshape(count, 2).T
    else:
        last = np.cumsum(2 - single.astype(np.int64)) - 1
        first, second = whole[np.where(single, last, last - 1)], whole[last]
    # Phased: the chance of the first allele on each of the two chromosomes. Otherwise: of two copies of it, and of one. The highest bit of a state, 0x80, says that the person has none.
    return np.where(states & 0x80, np.nan, np.where(single, 1.0 - first, 2.0 - first - second if phased else 2.0 - 2.0 * first - second)), single


def _bgen_records(path: Path, piece: tuple[Any, ...], columns: Any, svs: StatedSvs, haploid: I64Array) -> Records:
    start, count = piece
    compression = _bgen_header(path).compression
    with open(path, "rb") as handle:
        handle.seek(start)
        for _record in range(count):
            name, identifier, position, alleles, size = _bgen_site(handle)
            block, where, chromosome = handle.read(size), f"{path}, {name}:{position}", chromosome_of(name)
            if chromosome is None or len(alleles) != 2:
                yield None, _OTHER_SEQUENCE if chromosome is None else "with more than two alleles, which a BGEN file can't give here", None
                continue
            if compression:
                block = zlib.decompress(block[4:]) if compression == 1 else zstandard.ZstdDecompressor().decompress(block[4:], struct.unpack_from("<I", block)[0])
            dosages, single = _bgen_dosages(block, where, chromosome)
            haploid += single[columns]
            ref, alt, values = _turned(*alleles, dosages[columns], np.where(single[columns], 1.0, 2.0))
            codes, share = _coded(values, where, chromosome)
            if not share:
                yield None, "without a genotype", None
                continue
            sv_type, kind, length = _typed(position, ref, alt, None, None, None, svs.get(identifier))
            yield chromosome, Site(position, _named(identifier, chromosome, position, ref, alt, kind, length), ref, alt, sv_type, None, kind, length, _estimated(codes, chromosome), True), codes


# ---- One file, and one piece of it


@dataclass(frozen=True)
class Source:
    """A file of genotypes: whose they are, the pieces it is read in, what reads one, and what it says of its genome build and of who is a man."""

    path: Path
    people: list[str]
    pieces: list[tuple[Any, ...]]
    records: Callable[[Path, tuple[Any, ...], Any, StatedSvs, I64Array], Records]
    build: str | None
    men: list[bool | None]

    @classmethod
    def of(cls, path: Path) -> Source:
        name = path.name.lower()
        if name.endswith((".vcf", ".vcf.gz", ".vcf.bgz", ".bcf")):
            people = _vcf_people(path)
            pieces, build = _vcf_pieces(path)
            return cls(path, people, pieces, _vcf_records, build, [None] * len(people))
        if name.endswith(".bed"):
            return cls(path, _plink_people(path), _plink_pieces(path), _plink_records, None, _plink_men(path))
        if name.endswith(".bgen"):
            return cls(path, _bgen_people(path), _bgen_pieces(path), _bgen_records, None, _bgen_men(path))
        raise InputError(f"{path}: the name should end in .vcf, .vcf.gz, .bcf, .bed (PLINK 1) or .bgen. For PLINK 2's .pgen, `plink2 --pfile NAME --export bgen-1.2 bits=8` writes a .bgen")

    def fingerprint(self) -> str:
        """What tells whether the file is still the one that a finished piece was read from."""
        beside = [self.path, *(self.path.with_suffix(ending) for ending in (".bim", ".fam", ".sample"))]
        return digest([(str(path.resolve()), path.stat().st_size, path.stat().st_mtime_ns) for path in beside if path.exists()])


class _Work(NamedTuple):
    """A piece of the file with this number among the sources, and the unit it is read into."""

    file: int
    piece: tuple[Any, ...]
    unit: Unit


@dataclass(frozen=True)
class _Reading:
    """What all pieces have in common; each process gets it once."""

    files: list[tuple[Path, Callable[[Path, tuple[Any, ...], Any, StatedSvs, I64Array], Records], Any]]
    """Of each source its path, what reads a piece, and the places in it of the people who are kept."""
    people: int
    svs: StatedSvs
    at_once: int
    """The records whose codes a process holds before it writes them."""


_READING: list[_Reading] = []


def _begin(reading: _Reading) -> None:
    _READING[:] = [reading]


_ON_X = "x.npy"
"""A piece's ``x_copies.counted``, where it has records on X."""


def _write_part(folder: Path, number: int, codes: U8Array, sites: Sequence[Site]) -> None:
    """A run of records of one chromosome: the frames of its codes, as many records each as a chunk of the store has, where each ends, and the sites."""
    with open(folder / f"{number}.codes", "wb") as handle:
        sizes = [
            handle.write(zstandard.ZstdCompressor(level=ZSTD_LEVEL).compress(codes[first : first + DEFAULT_INNER_CHUNK_ROWS].tobytes())) for first in range(0, len(sites), DEFAULT_INNER_CHUNK_ROWS)
        ]
    np.save(folder / f"{number}.ends.npy", np.cumsum(sizes))
    (folder / f"{number}.tsv").write_text("".join(site.line() for site in sites))


def _end_part(folder: Path, parts: list[tuple[int, int]], known: I64Array, on_x: list[I64Array], chromosome: int, codes: U8Array, sites: Sequence[Site]) -> None:
    """Write a run of records, and count what tells the genome build and who has one copy of X."""
    _write_part(folder, len(parts), codes, sites)
    parts.append((chromosome, len(sites)))
    positions = np.array([site.position for site in sites], dtype=np.int64)
    found = known_places(chromosome, positions, [(site.ref, site.alt) for site in sites])
    known += found.sum(axis=2)
    if chromosome == X:
        units = np.array([site.codes_per_unit for site in sites])
        on_x.append(counted(codes, positions, units, np.array([site.kind == VariantClass.COPY_NUMBER for site in sites]), found[:, 1]))


def _read_piece(work: _Work) -> None:
    """Read one piece of a file into its unit: a part for each run of records of one chromosome that fits in memory."""
    reading, = _READING
    path, records, columns = reading.files[work.file]
    parts: list[tuple[int, int]] = []
    left_out: Counter[str] = Counter()
    known, on_x, haploid = np.zeros((len(_TOLD_BY_PLACES), 2), dtype=np.int64), list[I64Array](), np.zeros(reading.people, dtype=np.int64)
    codes, sites, current, said = np.empty((reading.at_once, reading.people), dtype=np.uint8), list[Site](), 0, time.monotonic()
    counts: list[list[int]] = []
    with work.unit.make(parts=parts, left_out=left_out, known=counts) as folder:
        for chromosome, site, own in records(path, work.piece, columns, reading.svs, haploid):
            if chromosome is None or isinstance(site, str) or own is None:
                left_out[str(site)] += 1
                continue
            if sites and (chromosome != current or len(sites) == reading.at_once):
                _end_part(folder, parts, known, on_x, current, codes[: len(sites)], sites)
                sites = []
                if not work.piece and time.monotonic() - said > _TOLD_EVERY:
                    tell(f"{path.name}: {sum(count for _chromosome, count in parts):,} records read, now at {CHROMOSOME_NAMES[chromosome]}:{site.position:,}")
                    said = time.monotonic()
            current = chromosome
            codes[len(sites)] = own
            sites.append(site)
        if sites:
            _end_part(folder, parts, known, on_x, current, codes[: len(sites)], sites)
        counts += known.tolist()
        if on_x:
            tells = np.sum(on_x, axis=0)
            tells[HAPLOID] = haploid
            np.save(folder / _ON_X, tells)


def _read_all(works: Sequence[_Work], reading: _Reading, workers: int) -> None:
    """Read every piece that isn't there yet, and say from time to time how far it is."""
    missing = [work for work in works if work.unit.record() is None]
    if len(missing) < len(works):
        tell(f"going on after {len(works) - len(missing)} of {len(works)} pieces that an earlier run has read")
    if len(missing) <= 1 or workers == 1:
        _begin(reading)
        for work in missing:
            _read_piece(work)
        return
    began = said = time.monotonic()
    with ProcessPoolExecutor(min(workers, len(missing)), multiprocessing.get_context("spawn"), _begin, (reading,)) as pool:
        waiting = {pool.submit(_read_piece, work) for work in missing}
        while waiting:
            ended, waiting = wait(waiting, timeout=_TOLD_EVERY, return_when=FIRST_COMPLETED)
            for one in ended:
                if (error := one.exception()) is not None:
                    pool.shutdown(cancel_futures=True)
                    raise error
            done, now = len(missing) - len(waiting), time.monotonic()
            if waiting and done and now - said >= _TOLD_EVERY:
                tell(f"{done / len(missing):.0%} read, about {spelled((now - began) / done * len(waiting))} left for this step")
                said = now


# ---- The store


class _Parts:
    """A chromosome's records as the pieces left them, one after the other."""

    def __init__(self, people: int) -> None:
        self.people, self.sites, self.file = people, list[Site](), list[int]()
        self._files: list[tuple[Path, NDArray, int]] = []
        self._starts = [0]

    def add(self, folder: Path, number: int, file: int) -> None:
        with open(folder / f"{number}.tsv", encoding="utf-8") as lines:
            own = [Site.of(line) for line in lines]
        self.sites += own
        self.file += [file] * len(own)
        self._files.append((folder / f"{number}.codes", np.concatenate([[0], np.load(folder / f"{number}.ends.npy")]), len(own)))
        self._starts.append(len(self.sites))

    def _frames(self, part: int, first: int, last: int) -> tuple[U8Array, int]:
        """The records from ``first`` to ``last`` of a part and those that share their frames, and the first of them."""
        path, edges, _records = self._files[part]
        low, high = first // DEFAULT_INNER_CHUNK_ROWS, last // DEFAULT_INNER_CHUNK_ROWS + 1
        with open(path, "rb") as handle:
            handle.seek(int(edges[low]))
            packed = handle.read(int(edges[high] - edges[low]))
        rows = [
            np.frombuffer(
                zstandard.ZstdDecompressor().decompress(packed[int(edges[frame] - edges[low]) : int(edges[frame + 1] - edges[low])]), dtype=np.uint8,
            ).reshape(-1, self.people)
            for frame in range(low, high)
        ]
        return np.concatenate(rows), low * DEFAULT_INNER_CHUNK_ROWS

    def rows(self, wanted: I64Array) -> U8Array:
        """The codes of the records ``wanted``, by their numbers among all."""
        codes = np.empty((wanted.size, self.people), dtype=np.uint8)
        part_of = np.searchsorted(self._starts, wanted, side="right") - 1
        for part in np.unique(part_of).tolist():
            places = np.flatnonzero(part_of == part)
            inside = wanted[places] - self._starts[part]
            held, first = self._frames(part, int(inside.min()), int(inside.max()))
            codes[places] = held[inside - first]
        return codes


def _blocks(parts: _Parts, order: I64Array, threads: int) -> Iterator[U8Array]:
    """The store's rows: the record ``order[row]`` of ``parts``, a chunk after the other, made by ``threads``."""
    ahead: deque[Any] = deque()
    with ThreadPoolExecutor(threads) as pool:
        for first in range(0, order.size, DEFAULT_INNER_CHUNK_ROWS):
            ahead.append(pool.submit(parts.rows, order[first : first + DEFAULT_INNER_CHUNK_ROWS]))
            if len(ahead) > 2 * threads:
                yield ahead.popleft().result()
        while ahead:
            yield ahead.popleft().result()


def _settled(blocks: Iterator[U8Array], sites: list[Site], file: I64Array, alone: OneCopy) -> Iterator[U8Array]:
    """X's rows with everybody's values on one scale; and in ``sites``, as each row passes, what follows from them."""
    first = 0
    for raw in blocks:
        own = sites[first : first + len(raw)]
        numbers, imputed = np.array([site.kind == VariantClass.COPY_NUMBER for site in own]), np.array([site.imputed for site in own])
        codes, share, spread = alone.settled(raw, np.array([site.position for site in own], dtype=np.int64), file[first : first + len(raw)], numbers, imputed)
        for row, site in enumerate(own):
            quality = float(share[row]) if not site.imputed else site.quality if np.isfinite(site.quality) else _dosage_quality(codes[row], float(spread[row]))
            origin = -int(modal_copy_numbers(codes[row : row + 1] // site.codes_per_unit, np.ones((1, codes.shape[1]), dtype=bool))[0]) if numbers[row] else site.value_origin
            sites[first + row] = replace(site, quality=quality, value_origin=origin)
        yield codes
        first += len(raw)


def _one_copy(works: Sequence[_Work], sources: Sequence[Source], people: Sequence[str], build: str, stated: Mapping[str, bool], positions: I64Array) -> OneCopy:
    """Who has one copy of X (``x_copies``), whose records are at these ``positions``. ``stated``: whether somebody is a man, by the table of ``--sex``."""
    if build == NOT_STATED:
        raise InputError("a man has one copy of chromosome X outside the ends that it shares with Y. Where these lie depends on the genome build, which the files have too few common SNVs to tell: say it with --build")
    said = {name: man for source in sources for name, man in zip(source.people, source.men) if man is not None} | dict(stated)
    men = {place: said[name] for place, name in enumerate(people) if name in said}
    by_file = []
    for number in range(len(sources)):
        counts = [np.load(work.unit.place / _ON_X) for work in works if work.file == number and (work.unit.place / _ON_X).exists()]
        by_file.append(np.sum(counts, axis=0) if counts else None)
    none = np.zeros_like(next(counts for counts in by_file if counts is not None))
    by_file = [none if counts is None else counts for counts in by_file]
    one, wrong = who_has_one(np.sum(by_file, axis=0), build, men)
    unsure = wrong > 0
    if wrong.mean() > MOST_WRONG and outside_the_ends(positions, build).any():
        raise InputError(
            f"whether {np.count_nonzero(unsure):,} of the {len(people):,} people, such as {people[int(np.argmax(unsure))]}, have one copy of chromosome X or two can't be told: the files have too few common SNVs "
            "there and don't say who is a man. Give a table with the columns id and sex with --sex"
        )
    for line in told(one, unsure, men, people):
        tell(line)
    return OneCopy.of(build, one, by_file)


def _vcf_line(chromosome: str, site: Site) -> str:
    facts = [f"SVTYPE={site.sv_type}"] * (site.sv_type is not None) + [f"END={site.end}"] * (site.end is not None)
    if (site.sv_type is not None or site.alt.startswith("<")) and np.isfinite(site.length):
        facts.append(f"SVLEN={site.length:.0f}")
    if site.kind == VariantClass.COPY_NUMBER:
        facts.append(f"{CODES}={site.codes_per_unit}")
    return f"{chromosome}\t{site.position}\t{site.identifier}\t{site.ref}\t{site.alt}\t.\t.\t{';'.join(facts) or '.'}\n"


_VCF_HEAD = f"""##fileformat=VCFv4.2
##INFO=<ID=SVTYPE,Number=1,Type=String,Description="Type of the structural variant">
##INFO=<ID=SVLEN,Number=1,Type=Integer,Description="Its length">
##INFO=<ID=END,Number=1,Type=Integer,Description="Its last base">
##INFO=<ID={CODES},Number=1,Type=Integer,Description="The codes of the store for each copy">
"""


def _write_chromosome(root: Path, chromosome: str, sites: Sequence[Site], blocks: Iterator[U8Array], people: int, build: str, with_x: bool) -> tuple[dict[str, Any], str]:
    """Write a chromosome's codes and variant table; its identity and the md5 of its sites. ``with_x``: the store has X, so each record says whether it is there, and a fit learns what that changes."""
    count = len(sites)
    sums, squares = write_half_codes(root, 0, chromosome, count, people, blocks, codec="zstd")
    position = np.array([site.position for site in sites], dtype=np.int64)
    identifiers = [site.identifier.encode() for site in sites]
    lengths = np.array([site.length for site in sites], dtype=np.float64)
    table = VariantTable(
        chromosome=np.full(count, CHROMOSOMES[chromosome], dtype=np.int8),
        position=position,
        genetic_position_cm=position / 1e6,  # 1e6: a centimorgan for a million bases, about the genome's mean; nothing in a fit reads it
        ref_length=np.array([len(site.ref) for site in sites], dtype=np.int32),
        alt_length=np.array([len(site.alt) for site in sites], dtype=np.int32),
        variant_class=np.array([VARIANT_CLASSES.index(site.kind) for site in sites], dtype=np.uint8),
        codes_per_unit=np.array([site.codes_per_unit for site in sites], dtype=np.uint8),
        value_origin=np.array([site.value_origin for site in sites], dtype=np.int64),
        group_first=unbreakable_group_first(position),
        sum_code=sums.astype(np.uint64),
        sum_code2=squares.astype(np.uint64),
        annotations={
            "quality": np.array([site.quality for site in sites], dtype=np.float64), "sv_length": lengths,
            **({"chromosome_X": np.full(count, float(chromosome == CHROMOSOME_NAMES[X]))} if with_x else {}),
            REPLACED_BASE: replaced_bases((site.ref for site in sites), (site.alt for site in sites)),
        },
        annotation_legends={},
        id_bytes=np.frombuffer(b"".join(identifiers), dtype=np.uint8),
        id_offsets=np.cumsum([0, *map(len, identifiers)]),
    )
    write_variant_columns(root, chromosome, table, slice(0, count))
    identity = chromosome_identity(
        genome_build=build, chromosome=chromosome, positions=position, refs=[site.ref for site in sites], alts=[site.alt for site in sites], identifiers=[site.identifier for site in sites],
        ends=[site.position if site.end is None else site.end for site in sites], sv_types=[site.sv_type for site in sites], sv_lengths=lengths,
        codes_per_unit=table.codes_per_unit, value_origin=table.value_origin,
    )
    return identity, sites_md5(table.position, table.ref_length, table.alt_length)


def _people(sources: Sequence[Source]) -> list[str]:
    """Whoever is in every file, in the order of the first."""
    for source in sources:
        if len(set(source.people)) != len(source.people):
            raise InputError(f"{source.path} names somebody twice: {next(name for name, times in Counter(source.people).items() if times > 1)}")
    shared = set.intersection(*(set(source.people) for source in sources))
    people = [name for name in sources[0].people if name in shared]
    if not people:
        first, other = sources[0], next((source for source in sources[1:] if not set(source.people) & set(sources[0].people)), sources[-1])
        raise InputError(
            f"nobody is in all of the files: {first.path.name} has people such as {', '.join(first.people[:3])}, and {other.path.name} such as {', '.join(other.people[:3])}. "
            "Several files are put together by their variants, for the same people. To put different people together, use `bcftools merge` first"
        )
    for source in sources:
        if len(source.people) > len(people):
            tell(f"{source.path.name}: {len(source.people) - len(people):,} of its {len(source.people):,} people aren't in every file and are left out")
    return people


def stated_svs(path: Path | None) -> dict[str, tuple[str, float]]:
    """The table of ``--svs``: the ``id``, the ``type`` and the ``length`` of each structural variant."""
    if path is None:
        return {}
    table = read_table(path)
    if missing := {"id", "type", "length"} - set(table):
        raise InputError(f"{path} needs the columns id, type (such as DEL, DUP, INS, INV) and length (in bases); {', '.join(sorted(missing))} isn't there")
    try:
        lengths = [abs(float(length)) if length else float("nan") for length in table["length"]]
    except ValueError as error:
        raise InputError(f"{path}: a length is not a number: {error}") from error
    return {name: (kind.upper(), length) for name, kind, length in zip(table["id"], table["type"], lengths)}


def stated_men(path: Path | None) -> dict[str, bool]:
    """The table of ``--sex``: whether somebody is a man, by the ``id``, for everybody whose ``sex`` it gives."""
    if path is None:
        return {}
    table = read_table(path)
    if missing := {"id", "sex"} - set(table):
        raise InputError(f"{path} needs the columns id and sex (male or female, or 1 or 2 as in PLINK's files); {', '.join(sorted(missing))} isn't there")
    return {name: _MEN[sex.lower()] for name, sex in zip(table["id"], table["sex"]) if sex.lower() in _MEN}


def import_genotypes(files: Sequence[Path], store: Path, svs: Path | None, threads: int, memory_bytes: int, build: str | None = None, sex: Path | None = None) -> None:
    """``sv-pgs import``: write the genotypes of ``files`` as the store ``store``, for the people whom all of them have. ``svs`` is a table of the types and lengths of
    structural variants, for files that can't say them, ``build`` (BUILDS) the genome build of files that don't tell it, and ``sex`` a table of who is a man, for files
    with chromosome X that don't."""
    if store.exists():
        raise FileExistsError(f"{store} exists already. Choose another name, or delete it")
    for path in files:
        if not path.exists():
            raise InputError(f"there is no file {path}")
    folder = store.with_name(f".{store.name}.work")
    folder.mkdir(parents=True, exist_ok=True)
    with kept_in(folder / "log.txt"):
        tell(f"import: working in {folder}. You can stop it at any time; the same command goes on from there")
        _import(files, folder, svs, threads, memory_bytes, build, stated_men(sex))
    os.rename(folder / "store", store)
    remove_tree(folder)
    tell(f"import: done, {store} is ready for `sv-pgs fit` and `sv-pgs score`")


def _import(files: Sequence[Path], folder: Path, svs: Path | None, threads: int, memory_bytes: int, build: str | None, men: Mapping[str, bool]) -> None:
    """Write the store into ``folder``, where the pieces are kept too."""
    sources = [Source.of(path) for path in files]
    said = {source.build: str(source.path) for source in sources if source.build} | ({build: "--build"} if build else {})
    if len(said) > 1:
        raise InputError(
            "the genotypes are of different genome builds, and a store can only be of one: " + ", ".join(f"{name} says {one}" for one, name in said.items())
            + (". Leave --build out where the files say it themselves" if build else ". Bring them to the same build first"))
    people, stated = _people(sources), stated_svs(svs)
    # Half of the memory for the codes that the processes hold, a byte for each person and record.
    at_once = max(DEFAULT_INNER_CHUNK_ROWS, min(PIECE_RECORDS, memory_bytes // (2 * threads * len(people))))
    works, read_from = list[_Work](), []
    for number, source in enumerate(sources):
        places = {name: place for place, name in enumerate(source.people)}
        read_from.append((source.path, source.records, slice(None) if source.people == people else np.array([places[name] for name in people], dtype=np.int64)))
        facts = {"file": source.fingerprint(), "places": file_digest(FILE), "people": digest(people), "svs": digest(sorted((name, kind, repr(length)) for name, (kind, length) in stated.items()))}
        works += [_Work(number, piece, Unit(folder / f"{number}.{index}", {**facts, "piece": repr(piece)})) for index, piece in enumerate(source.pieces)]
    if not works:
        raise InputError(f"{', '.join(str(path) for path in files)}: no records on chromosomes 1 to 22 or X")
    tell(f"reading {len(people):,} people from {', '.join(path.name for path in files)} on {threads} processors")
    _read_all(works, _Reading(read_from, len(people), stated, at_once), threads)
    _write_store(works, sources, people, folder / "store", _build(sources, works, build), men, stated, threads)


def _seen(counts: I64Array) -> str:
    return "; ".join(f"of {there:,} SNVs at places known on {build}, {right:,} have the known alleles" for build, (there, right) in zip(_TOLD_BY_PLACES, counts.tolist()))


def _build(sources: Sequence[Source], works: Sequence[_Work], stated: str | None) -> str:
    """The genome build of the files: for each the one that its SNVs' positions tell (``genome_build``), or else the one that its header or ``--build`` says. Files that neither tells
    are taken together, for their SNVs may be enough then; and one file that tells it speaks for those that don't."""
    builds, untold = dict[str, str](), np.zeros((len(_TOLD_BY_PLACES), 2), dtype=np.int64)
    for number, source in enumerate(sources):
        said, counts = source.build or stated, np.zeros_like(untold)
        for work in works:
            if work.file == number:
                counts += np.array((work.unit.record() or {})["values"]["known"], dtype=np.int64)
        found = build_of(counts)
        if said and (found not in (None, said) or said in not_of(counts)):
            raise InputError(f"{source.path}: its positions are not of the genome build {said}, which {'its header' if source.build else '--build'} says: {_seen(counts)}")
        if found:
            tell(f"{source.path.name}: genome build {found} ({_seen(counts)})")
        if found or said:
            builds.setdefault(found or str(said), str(source.path))
        else:
            untold += counts
    if found := build_of(untold):
        tell(f"the files that don't say it are of genome build {found} ({_seen(untold)})")
        builds.setdefault(found, "the rest together")
    if len(builds) > 1:
        raise InputError("the files are of different genome builds: " + ", ".join(f"{name} is {build}" for build, name in builds.items()) + ". Bring them to one of them first, for example with CrossMap")
    if not builds:
        tell(
            f"the genome build can't be told: no file says it, and the positions don't show it ({_seen(untold)}). The scores work without it, but a fit won't know what the variants do to genes. If it is GRCh38 (hg38), "
            "stop and give the same command with --build GRCh38, which goes on from here, or import into a new store with it later"
        )
    return next(iter(builds), NOT_STATED)


def _write_store(works: Sequence[_Work], sources: Sequence[Source], people: list[str], root: Path, build: str, men: Mapping[str, bool], stated: StatedSvs, threads: int) -> None:
    if root.exists():
        remove_tree(root)
    names = [source.path.name for source in sources]
    found: dict[int, list[tuple[Path, int, int]]] = {}
    left_out: Counter[str] = Counter()
    for work in works:
        values = (work.unit.record() or {})["values"]
        left_out.update(values["left_out"])
        for number, (chromosome, _records) in enumerate(values["parts"]):
            found.setdefault(chromosome, []).append((work.unit.place, number, work.file))
    for reason, count in left_out.items():
        tell(f"left out: {count:,} records {reason}")
    if not found:
        raise InputError(f"{', '.join(names)}: not one record could be used")

    def parts_of(chromosome: int) -> _Parts:
        parts = _Parts(len(people))
        for place, number, file in found.get(chromosome, ()):
            parts.add(place, number, file)
        return parts

    alone = _one_copy(works, sources, people, build, men, np.array([site.position for site in parts_of(X).sites], dtype=np.int64)) if X in found else None

    kinds: Counter[str] = Counter()
    imputed: list[float] = []
    unmeasured: list[str] = []
    identities, md5s, counts, matched = {}, [], [], 0
    chromosomes = [CHROMOSOME_NAMES[number] for number in sorted(found)]
    root.mkdir()
    with write_packed(root / SITES_FILE) as sites_file:
        sites_file.write(_VCF_HEAD + f"##reference={build}\n" + "".join(f"##contig=<ID={name}>\n" for name in chromosomes) + "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n")
        for chromosome in chromosomes:
            parts = parts_of(CHROMOSOMES[chromosome])
            order = np.argsort([site.position for site in parts.sites], kind="stable")
            sites = [parts.sites[place] for place in order.tolist()]
            blocks = _blocks(parts, order, threads)
            if alone is not None and CHROMOSOMES[chromosome] == X:
                blocks = _settled(blocks, sites, np.array(parts.file, dtype=np.int64)[order], alone)
            identities[chromosome], md5 = _write_chromosome(root, chromosome, sites, blocks, len(people), build, alone is not None)
            sites_file.writelines(_vcf_line(chromosome, site) for site in sites)
            kinds.update(site.kind.value for site in sites)
            imputed += [site.quality for site in sites if site.imputed]
            unmeasured += [site.identifier for site in sites if site.alt.startswith("<") and not np.isfinite(site.length)]
            matched += sum(site.identifier in stated for site in sites)
            md5s.append(md5)
            counts.append(len(sites))
            tell(f"{chromosome}: {len(sites):,} records written")
    if unmeasured:
        tell(f"{len(unmeasured):,} structural variants, such as {unmeasured[0]}, are stored without a length, which the files don't say. A fit takes them to be of average length; a table with the columns id, "
             "type and length gives the length, and the type where the allele's name doesn't (--svs)")
    if stated and not matched:
        raise InputError(f"none of the {len(stated):,} IDs in the table of structural variants is in {', '.join(names)}; the table has {', '.join(list(stated)[:3])}")
    if stated:
        tell(f"{matched:,} of the {len(stated):,} structural variants in the table are in the files")
    if alone is not None:
        write_table(root / X_FILE, ("id", "copies"), zip(people, np.where(alone.one, 1, 2).tolist()))
    _finish(root, chromosomes, counts, md5s, identities, people)
    tell(f"{len(people):,} people, {sum(counts):,} records: " + ", ".join(f"{count:,} {kind}" for kind, count in kinds.most_common()))
    if imputed:
        low, middle, high = np.quantile(imputed, [0.25, 0.5, 0.75])  # the middle half lies between the quartiles
        tell(f"{len(imputed):,} of them are imputed, with an r2 of {middle:.2f} in the middle and {low:.2f} to {high:.2f} for the middle half; the fit counts on each as far as its r2 says")


def _finish(root: Path, chromosomes: Sequence[str], counts: Sequence[int], md5s: Sequence[str], identities: Mapping[str, Any], people: Sequence[str]) -> None:
    (root / IDENTITY_FILE).write_text(json.dumps(identities))
    write_half_samples(root, 0, HalfSamples("sample_name", tuple(people)))
    write_manifest(root, chromosomes=chromosomes, record_counts=counts, half_sample_counts=[len(people)], chromosome_sites_md5=md5s)
    DosageStore.open(root).close()
