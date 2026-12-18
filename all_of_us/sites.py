"""The imputed files' record sites and their annotations: strata sidecars, plain VCFs, genetic maps, repeats, genes."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
import gzip
import hashlib
from itertools import product
import json
from pathlib import Path
from typing import Any, Callable, Sequence

from cyvcf2 import VCF
import numpy as np
import pandas as pd

from all_of_us.config import PoppedSidecars, WorkspaceConfig
from all_of_us.store_converter import (
    ExpectedSites,
    MAXIMUM_KEPT_PATHS,
    NO_LOCUS,
    PlainExpectedSites,
    core_spans,
    decode_batch,
    decode_called_batch,
    decode_plain_batch,
    info_sv_length,
    plain_batch_fields,
    plain_record_site,
    refalt_digest,
)
from sv_pgs._typing import F64Array, I64Array, NDArray, U8Array
from sv_pgs.config import VariantClass
from sv_pgs.dosage_store import VARIANT_CLASSES, chromosome_number
from sv_pgs.genotype_files import unbreakable_group_first
from sv_pgs.variant_typing import alt_is_symbolic_or_breakend, replaced_bases, variant_class_and_length

STRATA_COLUMNS = ("idx", "pos", "id", "refalt_md5", "ref_len", "alt_len", "n_paths", "n_paths_total", "cx")
"""The strata sidecar v2 columns the store needs (the imputation's chrK.strata.tsv.gz, header after '#')."""


@dataclass(frozen=True, slots=True)
class StrataSites:
    """One chromosome's strata sidecar (v2) rows, in popped-record order, and its md5s of the popped records."""

    positions: I64Array
    identifiers: tuple[str, ...]
    refalt_digests: NDArray
    ref_lengths: I64Array
    alt_lengths: I64Array
    n_paths: I64Array
    n_paths_total: I64Array
    complexity: NDArray
    complexity_legend: tuple[str, ...] | None
    sites_md5: str
    ids_md5: str


def strata_complexity_legend(directory: Path, chromosomes: Sequence[str]) -> tuple[str, ...] | None:
    """The store's one legend for the sidecar's ``cx``: None where every chromosome's ``cx`` is numeric, else the sorted
    levels of every chromosome's together."""
    columns = [
        pd.read_csv(directory / f"{chromosome}.strata.tsv.gz", sep="\t", comment=None, skiprows=1, header=None,
                    names=_strata_names(directory / f"{chromosome}.strata.tsv.gz"), usecols=["cx"], keep_default_na=False)["cx"]
        for chromosome in chromosomes
    ]
    if all(pd.api.types.is_numeric_dtype(column) for column in columns):
        return None
    return tuple(sorted({str(value) for column in columns for value in column.astype(str)}))


def _strata_names(path: Path) -> list[str]:
    """A strata sidecar's column names, from its '#' header line, which must hold every STRATA_COLUMNS name."""
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        header = handle.readline().rstrip("\n")
    if not header.startswith("#"):
        raise ValueError(f"{path}: the header line must start with '#'.")
    names = header[1:].split("\t")
    missing = [column for column in STRATA_COLUMNS if column not in names]
    if missing:
        raise ValueError(f"{path} lacks the columns {missing}.")
    return names


def strata_manifest(directory: Path, chromosome: str) -> Path:
    """A contig's strata manifest, ``chrK.json``: its sites and ids md5s, and the md5 of every sidecar file."""
    return directory / f"{chromosome}.json"


def read_strata_sites(directory: Path, chromosome: str, complexity_legend: tuple[str, ...] | None) -> StrataSites:
    """The STRATA_COLUMNS of ``chrK.strata.tsv.gz``, once ``_done/chrK.json`` marks the contig complete, with the popped records'
    sites and ids md5s from the contig's manifest ``chrK.json``. ``cx`` is numeric where ``complexity_legend`` is None, and
    otherwise coded by that legend, the store's one over every chromosome (``strata_complexity_legend``)."""
    done = directory / "_done" / f"{chromosome}.json"
    if not done.is_file():
        raise ValueError(f"the strata sidecar of {chromosome} is not complete: {done} does not exist.")
    manifest = json.loads(strata_manifest(directory, chromosome).read_text(encoding="utf-8"))
    path = directory / f"{chromosome}.strata.tsv.gz"
    names = _strata_names(path)
    table = pd.read_csv(
        path, sep="\t", skiprows=1, header=None, names=names, usecols=list(STRATA_COLUMNS), dtype={"id": str, "refalt_md5": str}, keep_default_na=False
    )
    index = table["idx"].to_numpy(dtype=np.int64)
    if index.size and np.any(np.diff(index) != 1):
        raise ValueError(f"{path}: idx must count the popped records in file order.")
    complexity = table["cx"]
    if complexity_legend is None and not pd.api.types.is_numeric_dtype(complexity):
        raise ValueError(f"{path}: cx is not numeric although every chromosome's was when the store's legend was read.")
    return StrataSites(
        positions=table["pos"].to_numpy(dtype=np.int64),
        identifiers=tuple(table["id"]),
        refalt_digests=np.array([int.from_bytes(bytes.fromhex(value), "big") for value in table["refalt_md5"]], dtype=np.uint64),
        ref_lengths=table["ref_len"].to_numpy(dtype=np.int64),
        alt_lengths=table["alt_len"].to_numpy(dtype=np.int64),
        n_paths=table["n_paths"].to_numpy(dtype=np.int64),
        n_paths_total=table["n_paths_total"].to_numpy(dtype=np.int64),
        complexity=(
            complexity.to_numpy(dtype=np.float64) if complexity_legend is None
            else np.array([complexity_legend.index(value) for value in complexity.astype(str)], dtype=np.int32)
        ),
        complexity_legend=complexity_legend,
        sites_md5=str(manifest["sites_md5"]),
        ids_md5=str(manifest["ids_md5"]),
    )


_REPLACED = {f"{refalt_digest(ref, alt):016x}": int(replaced_bases([ref], [alt])[0]) for ref, alt in product("ACGTacgt", repeat=2)}
"""``replaced_bases`` of a REF and an ALT of one letter each, by the sidecar's digest of the two."""


def strata_replaced_bases(directory: Path, chromosome: str, positions: I64Array) -> U8Array:
    """``replaced_bases`` of a chromosome's popped records, whose ``positions`` the store has in the sidecar's order. The sidecar holds no bases, but a digest
    of each record's REF and ALT, and one base in place of another has only a few."""
    path = directory / f"{chromosome}.strata.tsv.gz"
    table = pd.read_csv(path, sep="\t", skiprows=1, header=None, names=_strata_names(path), usecols=["pos", "refalt_md5"], dtype={"refalt_md5": str}, keep_default_na=False)
    if not np.array_equal(table["pos"].to_numpy(dtype=np.int64), positions):
        raise ValueError(f"{path}: its records are not those that the store was made from.")
    return table["refalt_md5"].map(_REPLACED).fillna(0).to_numpy(dtype=np.uint8)


def site_reader(path: Path) -> VCF:
    """``path``'s records without their people: with no sample kept, the parser skips every genotype."""
    return VCF(str(path), samples=[])


@dataclass(frozen=True, slots=True)
class RecordSites:
    """Every record's REF, ALT, INFO/SVTYPE (None where absent), |INFO/SVLEN| (NaN where absent), INFO/END (None where
    absent) and genetic position (cM), in batch-file order: what the store's classes, cores and variant table read."""

    refs: tuple[str, ...]
    alts: tuple[str, ...]
    sv_types: tuple[str | None, ...]
    sv_lengths: F64Array
    ends: tuple[int | None, ...]
    genetic_position_cm: F64Array


def read_popped_sites(path: Path, strata: StrataSites) -> RecordSites:
    """One popped batch file's site fields, INFO/CM NaN where a record has none. Each record is checked against its row of
    ``strata`` (position, INFO/ID, md5 of REF/ALT, allele lengths), then the file against the sidecar's md5 of the
    "CHROM\\tPOS\\tREF\\tALT\\n" lines and of the "INFO/ID\\n" lines. Popped records are atomic alleles, typed from their alleles
    and |SVLEN|: no SVTYPE or END is read."""
    sites = hashlib.md5()
    ids = hashlib.md5()
    refs: list[str] = []
    alts: list[str] = []
    genetic: list[float] = []
    lengths: list[float] = []
    count = strata.positions.shape[0]
    reader = site_reader(path)
    try:
        for row, record in enumerate(reader):
            if row >= count:
                raise ValueError(f"{path}: more records than the strata sidecar's {count}.")
            alt = ",".join(record.ALT)
            identifier = ExpectedSites.record_identifier(record)
            sites.update(ExpectedSites.site_line(record).encode())
            ids.update(f"{identifier}\n".encode())
            if (
                record.POS != int(strata.positions[row])
                or identifier != strata.identifiers[row]
                or refalt_digest(record.REF, alt) != int(strata.refalt_digests[row])
                or (len(record.REF), len(alt)) != (int(strata.ref_lengths[row]), int(strata.alt_lengths[row]))
            ):
                raise ValueError(f"{path} record {row}: POS, INFO/ID, REF/ALT or allele lengths differ from the strata sidecar.")
            centimorgans = record.INFO.get("CM")
            refs.append(record.REF)
            alts.append(alt)
            genetic.append(np.nan if centimorgans is None else float(centimorgans))
            lengths.append(info_sv_length(record))
    finally:
        reader.close()
    if len(refs) != count:
        raise ValueError(f"{path}: {len(refs)} records, not the strata sidecar's {count}.")
    if sites.hexdigest() != strata.sites_md5 or ids.hexdigest() != strata.ids_md5:
        raise ValueError(f"{path}: the popped records' sites or ids md5 differs from the strata sidecar's.")
    return RecordSites(
        refs=tuple(refs),
        alts=tuple(alts),
        sv_types=(None,) * count,
        sv_lengths=np.array(lengths, dtype=np.float64),
        ends=(None,) * count,
        genetic_position_cm=np.array(genetic, dtype=np.float64),
    )


def read_bubble_paths(path: Path) -> list[list[frozenset[str]]]:
    """Each bubble's paths, in file order, as the sets of atomic IDs they carry.

    bubble.split holds one biallelic record per path, with a bubble's paths as consecutive
    records at its POS. INFO/ID lists the path's atomic IDs separated by ':', with ',' read as ':'.
    """
    bubbles: list[list[frozenset[str]]] = []
    previous: int | None = None
    reader = site_reader(path)
    try:
        for record in reader:
            carried = frozenset(part for part in str(record.INFO.get("ID")).replace(",", ":").split(":") if part)
            if not carried:
                raise ValueError(f"{path}: a path record at {record.POS} carries no atomic ID.")
            if record.POS != previous:
                bubbles.append([])
            bubbles[-1].append(carried)
            previous = record.POS
    finally:
        reader.close()
    return bubbles


@dataclass(frozen=True, slots=True)
class PathCounts:
    """Each record's bubble (its index in bubble.split, -1 for a single-path record), K and m."""

    bubble: I64Array
    kept: I64Array
    carrying: I64Array


def path_counts(strata: StrataSites, bubbles: Sequence[Sequence[frozenset[str]]]) -> PathCounts:
    """K = min(MAXIMUM_KEPT_PATHS, N_PATHS_TOTAL) and m = the record's paths among its bubble's first K, per record.

    bubble.split must agree with the sidecar on every multi-path record: one bubble carries it, and
    that bubble has the sidecar's N_PATHS_TOTAL paths, the sidecar's N_PATHS of which carry the
    record's ID. A single-path record no bubble lists has K = m = 1.
    """
    carriers: dict[str, list[tuple[int, int]]] = {}
    for bubble_index, paths in enumerate(bubbles):
        for path_index, carried in enumerate(paths):
            for identifier in carried:
                carriers.setdefault(identifier, []).append((bubble_index, path_index))
    count = len(strata.identifiers)
    bubble = np.full(count, -1, dtype=np.int64)
    kept = np.ones(count, dtype=np.int64)
    carrying = np.ones(count, dtype=np.int64)
    for row, identifier in enumerate(strata.identifiers):
        total, carried_by = int(strata.n_paths_total[row]), int(strata.n_paths[row])
        hits = carriers.get(identifier, [])
        if not hits:
            if (total, carried_by) != (1, 1):
                raise ValueError(f"{identifier}: the sidecar gives {carried_by} of {total} paths, but no bubble.split path carries it.")
            continue
        owners = {owner for owner, _path in hits}
        if len(owners) != 1:
            raise ValueError(f"{identifier}: paths of {len(owners)} bubbles carry it.")
        owner = owners.pop()
        if (len(bubbles[owner]), len(hits)) != (total, carried_by):
            raise ValueError(
                f"{identifier}: bubble.split has {len(hits)} of {len(bubbles[owner])} paths carrying it; the sidecar says {carried_by} of {total}."
            )
        kept[row] = min(MAXIMUM_KEPT_PATHS, total)
        carrying[row] = sum(1 for _owner, path in hits if path < kept[row])
        bubble[row] = owner
    return PathCounts(bubble=bubble, kept=kept, carrying=carrying)


def chromosome_spellings(chromosome: str) -> tuple[str, str]:
    """The two names a plain batch's CHROM or a genetic map's chromosome field may give a store chromosome: as the store
    writes it ('chr21') and by its number ('21')."""
    return chromosome, str(chromosome_number(chromosome))


@dataclass(frozen=True, slots=True)
class PlainSites:
    """One plain batch file's site list: the keys every batch is decoded against, each record's site fields with its
    INFO/CM (NaN where absent), and the md5 of its site lines (``PlainExpectedSites.site_line``)."""

    expected: PlainExpectedSites
    records: RecordSites
    sites_md5: str


def read_plain_sites(path: Path, chromosome: str) -> PlainSites:
    """The site list of a plain imputed batch file: every record's POS, identifier (``plain_record_identifier``: its ID,
    or CHROM:POS:REF:ALT where that is '.'), REF, ALT, INFO/SVTYPE, |INFO/SVLEN|, INFO/END and INFO/CM where present.

    Every record must have one ALT allele, lie on ``chromosome`` (CHROM as ``chromosome_spellings`` names it) in POS
    order, and carry an identifier no other record of the chromosome has.
    """
    spellings = chromosome_spellings(chromosome)
    positions: list[int] = []
    identifiers: list[str] = []
    refs: list[str] = []
    alts: list[str] = []
    sv_types: list[str | None] = []
    sv_lengths: list[float] = []
    ends: list[int | None] = []
    genetic: list[float] = []
    sites = hashlib.md5()
    reader = site_reader(path)
    try:
        for record in reader:
            if len(record.ALT) != 1:
                raise ValueError(
                    f"{path}: the record at {record.CHROM}:{record.POS} has {len(record.ALT)} ALT alleles; the store reads biallelic "
                    "records, so split multiallelic ones first with `bcftools norm -m-any`."
                )
            if record.CHROM not in spellings:
                raise ValueError(f"{path}: a record lies on {record.CHROM}, not on {chromosome} (named {' or '.join(spellings)}).")
            _chromosome, position, identifier, ref, alt, sv_type, sv_length, end = plain_record_site(record)
            sites.update(PlainExpectedSites.site_line(record).encode())
            centimorgans = record.INFO.get("CM")
            positions.append(position)
            identifiers.append(identifier)
            refs.append(ref)
            alts.append(alt)
            sv_types.append(sv_type)
            sv_lengths.append(sv_length)
            ends.append(end)
            genetic.append(np.nan if centimorgans is None else float(centimorgans))
    finally:
        reader.close()
    position_array = np.array(positions, dtype=np.int64)
    if np.any(np.diff(position_array) < 0):
        raise ValueError(f"{path}: the records must be in POS order.")
    repeated = sorted(identifier for identifier, count in Counter(identifiers).items() if count > 1)
    if repeated:
        raise ValueError(
            f"{path}: {len(repeated)} identifiers name more than one record, the first {repeated[0]!r}. Give every record its own ID "
            "(e.g. `bcftools annotate --set-id '%CHROM:%POS:%REF:%FIRST_ALT'`), or '.' to name it CHROM:POS:REF:ALT."
        )
    return PlainSites(
        expected=PlainExpectedSites.from_records(position_array, refs, alts, identifiers),
        records=RecordSites(
            refs=tuple(refs),
            alts=tuple(alts),
            sv_types=tuple(sv_types),
            sv_lengths=np.array(sv_lengths, dtype=np.float64),
            ends=tuple(ends),
            genetic_position_cm=np.array(genetic, dtype=np.float64),
        ),
        sites_md5=sites.hexdigest(),
    )


GENETIC_MAP_COLUMNS = ("chromosome", "identifier", "centimorgans", "position")
"""A PLINK-format genetic map's four whitespace-separated fields in order (the Beagle maps': chromosome, variant ID, cM,
bp)."""


def read_genetic_map(path: Path, chromosome: str) -> tuple[I64Array, F64Array]:
    """One store chromosome's PLINK-format genetic map as positions (bp, strictly increasing) and genetic positions (cM, finite
    and non-decreasing), at least two rows. The chromosome field may be spelled in any of ``chromosome_spellings``; a row naming
    another chromosome is an error."""
    table = pd.read_csv(
        path, sep=r"\s+", header=None, names=GENETIC_MAP_COLUMNS,
        dtype={"chromosome": str, "identifier": str, "centimorgans": np.float64, "position": np.int64}, comment="#",
    )
    spellings = chromosome_spellings(chromosome)
    foreign = sorted(set(table["chromosome"]) - set(spellings))
    if foreign:
        raise ValueError(f"{path}: rows name the chromosomes {foreign}; a map of {chromosome} names it {' or '.join(spellings)}.")
    positions = table["position"].to_numpy(dtype=np.int64)
    centimorgans = table["centimorgans"].to_numpy(dtype=np.float64)
    if positions.shape[0] < 2 or np.any(np.diff(positions) <= 0) or not np.all(np.isfinite(centimorgans)) or np.any(np.diff(centimorgans) < 0):
        raise ValueError(f"{path}: a genetic map needs at least two rows, bp strictly increasing and cM finite and non-decreasing.")
    return positions, centimorgans


def interpolated_genetic_positions(map_positions: I64Array, map_centimorgans: F64Array, positions: NDArray) -> F64Array:
    """Each position's genetic position (cM): linear in bp between the map's positions, and before its first or after
    its last position along its first or last segment's rate."""
    positions = np.asarray(positions, dtype=np.int64)
    rates = np.diff(map_centimorgans) / np.diff(map_positions)
    before = map_centimorgans[0] + rates[0] * (positions - map_positions[0])
    after = map_centimorgans[-1] + rates[-1] * (positions - map_positions[-1])
    inside = np.interp(positions, map_positions, map_centimorgans)
    return np.where(positions < map_positions[0], before, np.where(positions > map_positions[-1], after, inside))


def read_tandem_repeats(path: Path) -> dict[str, tuple[I64Array, I64Array]]:
    """The repeat BED (GIAB AllTandemRepeatsandHomopolymers_slop5; 0-based half-open) as (starts, ends) per chromosome."""
    table = pd.read_csv(path, sep="\t", header=None, usecols=[0, 1, 2], names=["chromosome", "start", "end"], dtype={"chromosome": str}, comment="#")
    intervals = {}
    for chromosome, rows in table.groupby("chromosome", sort=False):
        ordered = rows.sort_values("start", kind="stable")
        starts, ends = ordered["start"].to_numpy(dtype=np.int64), ordered["end"].to_numpy(dtype=np.int64)
        if np.any(ends <= starts) or np.any(starts[1:] < ends[:-1]):  # said here, before hours of converting the chromosomes ahead of it
            raise ValueError(f"{path}: intervals on {chromosome} are empty or overlap. Merge them first (`bedtools merge`): each interval is one locus.")
        intervals[str(chromosome)] = (starts, ends)
    return intervals


GTF_COLUMNS = ("chromosome", "source", "feature", "start", "end", "score", "strand", "frame", "attributes")
"""The GTF's nine tab-separated fields in order (GENCODE and Ensembl GTF 2.2: seqname, source, feature, start, end, score,
strand, frame, attributes); the reader keeps the chromosome, feature, span and strand."""


@dataclass(frozen=True, slots=True)
class GeneIntervals:
    """One chromosome's genes from the public GENCODE GTF, 0-based half-open: gene bodies, exons (of every
    transcript) and transcription starts (a transcript's 5' end on its strand)."""

    gene_starts: I64Array
    gene_ends: I64Array
    exon_starts: I64Array
    exon_ends: I64Array
    tss: I64Array


def _feature_spans(rows: pd.DataFrame, feature: str) -> tuple[I64Array, I64Array]:
    """A GTF feature's spans, 0-based half-open."""
    chosen = rows[rows["feature"] == feature]
    return chosen["start"].to_numpy(dtype=np.int64) - 1, chosen["end"].to_numpy(dtype=np.int64)


def read_gene_annotation(path: Path) -> dict[str, GeneIntervals]:
    """The public GENCODE GTF (1-based closed; e.g. gencode.v38.basic.annotation.gtf.gz from EBI) as each
    chromosome's ``GeneIntervals``: the store's in_gene, in_exon and log_tss_distance (``store_converter.gene_overlap``)."""
    table = pd.read_csv(
        path, sep="\t", header=None, names=GTF_COLUMNS, usecols=["chromosome", "feature", "start", "end", "strand"],
        dtype={"chromosome": str, "feature": str, "start": np.int64, "end": np.int64, "strand": str}, comment="#",
    )
    genes = {}
    for chromosome, rows in table.groupby("chromosome", sort=False):
        gene_starts, gene_ends = _feature_spans(rows, "gene")
        exon_starts, exon_ends = _feature_spans(rows, "exon")
        transcripts = rows[rows["feature"] == "transcript"]
        forward = transcripts["strand"].to_numpy() == "+"
        tss = np.where(forward, transcripts["start"].to_numpy(dtype=np.int64) - 1, transcripts["end"].to_numpy(dtype=np.int64) - 1)
        genes[str(chromosome)] = GeneIntervals(gene_starts, gene_ends, exon_starts, exon_ends, tss)
    return genes


_SPANS_REFERENCE = frozenset({VariantClass.DELETION, VariantClass.DUPLICATION, VariantClass.INVERSION, VariantClass.COPY_NUMBER})


def store_core_spans(positions: NDArray, sites: RecordSites) -> tuple[I64Array, I64Array]:
    """Each record's core, the reference bases it changes (``core_spans``, 0-based half-open).

    A symbolic or breakend ALT (a plain record's; a popped record is sequence-resolved) carries no
    bases to trim: its core is the bases after its padding base through INFO/END, [POS, END), where
    END passes POS. VCF 4.5 lets a record leave END out: a deletion, duplication, inversion or copy
    number then spans its |SVLEN|. Any other, and one that states neither, has the two bases around
    its padding base, as an insertion. In a record that states both differently, END counts here and
    SVLEN for the length (``variant_class_and_length``).
    """
    positions = np.asarray(positions, dtype=np.int64)
    starts, ends = core_spans(positions, sites.refs, sites.alts)
    for row, alt in enumerate(sites.alts):
        if not alt_is_symbolic_or_breakend(alt):
            continue
        position, end, sv_length = int(positions[row]), sites.ends[row], float(sites.sv_lengths[row])
        if end is None or end <= position:
            variant_class, _length = variant_class_and_length(pos=position, ref=sites.refs[row], alt=alt, svtype=sites.sv_types[row], svlen=None, info_end=None)
            end = position + int(sv_length) if variant_class in _SPANS_REFERENCE and sv_length > 1 else None
        starts[row], ends[row] = (position - 1, position + 1) if end is None else (position, end)
    return starts, ends


def store_variant_classes(sites: RecordSites, positions: NDArray, record_locus: NDArray) -> tuple[U8Array, F64Array]:
    """Each record's store class code (an index of VARIANT_CLASSES) and length. A record that is not an SNV and whose core
    overlaps a tandem-repeat locus is str_vntr_repeat; every other is typed from its alleles, INFO/SVTYPE, |SVLEN| and INFO/END
    (``variant_typing``). One typed copy_number is refused: the store holds every record's DS as an ALT count."""
    code = {variant_class: index for index, variant_class in enumerate(VARIANT_CLASSES)}
    classes = np.empty(len(sites.refs), dtype=np.uint8)
    lengths = np.empty(len(sites.refs), dtype=np.float64)
    for row, (ref, alt) in enumerate(zip(sites.refs, sites.alts, strict=True)):
        sv_length = float(sites.sv_lengths[row])
        variant_class, length = variant_class_and_length(
            pos=int(positions[row]), ref=ref, alt=alt, svtype=sites.sv_types[row], svlen=None if np.isnan(sv_length) else sv_length,
            info_end=sites.ends[row],
        )
        if variant_class == VariantClass.COPY_NUMBER:
            raise ValueError(
                f"the record at {int(positions[row])} ({ref}>{alt}) types as copy_number, a copy number's class; its DS is an ALT "
                "count, so give it the SVTYPE or ALT of a deletion or duplication."
            )
        if variant_class != VariantClass.SNV and record_locus[row] != NO_LOCUS:
            variant_class = VariantClass.STR_VNTR_REPEAT
        classes[row] = code[variant_class]
        lengths[row] = length
    return classes, lengths


def store_group_first(bubble: NDArray, positions: NDArray, classes: NDArray, record_locus: NDArray) -> I64Array:
    """Each record's ``group_first``, the store's site key: its bubble, its same-POS set and its TR locus are one
    unsplittable group (``unbreakable_group_first``), a TR locus grouping only its TR-class records, as
    ``overlap_group_first`` of benchmarks/run_commit.py groups made-up records': a locus's SNVs join a group only through a bubble or a
    shared position, so a locus spans no more records than its repeat holds."""
    tr_class = np.asarray(classes) == VARIANT_CLASSES.index(VariantClass.STR_VNTR_REPEAT)
    # A TR-class record outside every repeat interval (typed by its SVTYPE or ALT token) stands in no locus group; NO_LOCUS, a
    # valid id, would make all of a chromosome's one span.
    locus_groups = np.where(tr_class & (np.asarray(record_locus) != NO_LOCUS), np.asarray(record_locus).astype(np.int64), -1)
    return unbreakable_group_first(bubble, positions, locus_groups)


@dataclass(frozen=True, slots=True)
class ChromosomeSites:
    """One chromosome's store records as either input gives them, in batch-file order: the keys every batch is decoded against
    (``expected``, by ``decoder``), the md5 every imputed batch's site lines must give, each record's site fields and its bubble
    (-1 outside one), the variant-table columns only this input carries (``annotations``), and what the store step reports of it
    (``facts``)."""

    expected: ExpectedSites
    sites_md5: str
    decoder: Callable[..., Any]
    records: RecordSites
    bubble: I64Array
    annotations: dict[str, NDArray]
    annotation_legends: dict[str, tuple[str, ...]]
    facts: dict[str, Any]


def _genetic_positions(config: WorkspaceConfig, chromosome: str, path: Path, positions: I64Array, carried: F64Array) -> tuple[F64Array, str]:
    """The genetic positions (cM) of the records of ``path`` and where they come from: INFO/CM where every record has it (``carried``,
    NaN where one has none), and otherwise the config's genetic map, interpolated."""
    source, count = "INFO/CM", int(np.isfinite(carried).sum())
    if count < positions.shape[0]:
        map_path = config.genetic_map_path(chromosome)
        carried = interpolated_genetic_positions(*read_genetic_map(map_path, chromosome), positions)
        source = f"genetic_map {map_path.name}, as INFO/CM is on {count} of {positions.shape[0]} records"
    if not np.all(np.isfinite(carried)) or np.any(np.diff(carried) < 0):
        raise ValueError(f"{path}: {source} must be finite and non-decreasing along the chromosome.")
    return carried, source


def popped_chromosome_sites(popped: PoppedSidecars, config: WorkspaceConfig, chromosome: str, complexity_legend: tuple[str, ...] | None) -> ChromosomeSites:
    """The popped site list: the strata sidecar's rows, the first batch's records checked against them, and each
    record's bubble, K and m from bubble.split; the sidecar's n_paths, n_paths_total and cx are its annotations."""
    strata = read_strata_sites(popped.strata_directory, chromosome, complexity_legend)
    first_half = config.imputed_halves[0]
    path = first_half.path(chromosome, first_half.batches[0])
    records = read_popped_sites(path, strata)
    # AoU's popped batches declare INFO/CM but carry it on no record, so these too can come from the map.
    centimorgans, source = _genetic_positions(config, chromosome, path, strata.positions, records.genetic_position_cm)
    counts = path_counts(strata, read_bubble_paths(popped.bubble_split_path(chromosome)))
    batch_count = sum(len(half.batches) for half in config.imputed_halves)
    return ChromosomeSites(
        expected=ExpectedSites(
            positions=strata.positions,
            refalt_digests=strata.refalt_digests,
            identifiers=strata.identifiers,
            kept_paths=counts.kept,
            carrying_paths=counts.carrying,
        ),
        sites_md5=strata.sites_md5,
        decoder=decode_batch,
        records=replace(records, genetic_position_cm=centimorgans),
        bubble=counts.bubble,
        annotations={
            "n_paths": strata.n_paths.astype(np.float64),
            "n_paths_total": strata.n_paths_total.astype(np.float64),
            "cx": strata.complexity,
        },
        annotation_legends={} if strata.complexity_legend is None else {"cx": strata.complexity_legend},
        facts={"genetic_position": source, "reported_r2_fields": ["INFO"], "probability_checked_batches": batch_count, "imputed_batches": batch_count},
    )


def plain_chromosome_sites(config: WorkspaceConfig, chromosome: str) -> ChromosomeSites:
    """The plain site list: the first half's first batch's records (``read_plain_sites``), each its own single path. The header of
    every imputed batch declares DS and one r^2 field (``plain_batch_fields``); called genotypes have neither."""
    first_half = config.batched_halves()[0]
    path = first_half.path(chromosome, first_half.batches[0])
    listed = read_plain_sites(path, chromosome)
    if config.called_genotypes is not None and "*" in listed.records.alts:
        raise ValueError(f"{path}: a record's ALT is '*', a base that another record deletes: leave such records out (bcftools view -e 'ALT=\"*\"').")
    fields = [plain_batch_fields(half.path(chromosome, batch)) for half in config.imputed_halves for batch in half.batches]
    centimorgans, source = _genetic_positions(config, chromosome, path, listed.expected.positions, listed.records.genetic_position_cm)
    return ChromosomeSites(
        expected=listed.expected,
        sites_md5=listed.sites_md5,
        decoder=decode_plain_batch if config.called_genotypes is None else decode_called_batch,
        records=replace(listed.records, genetic_position_cm=centimorgans),
        bubble=np.full(centimorgans.shape[0], -1, dtype=np.int64),
        annotations={},
        annotation_legends={},
        facts={
            "genetic_position": source,
            "reported_r2_aggregation": "sample_weighted_batch_quality_not_pooled_INFO" if config.called_genotypes is None else "share_of_the_people_called",
            "reported_r2_fields": sorted({batch.reported_r2 for batch in fields}),
            "probability_checked_batches": sum(batch.probabilities for batch in fields),
            "imputed_batches": len(fields),
        },
    )
