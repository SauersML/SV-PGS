"""What each variant does to the genome, as annotations that the prior variance is learned from.

Small variants and SVs share the same columns: an SV is described by all the bases that it takes away or doubles, a small variant by
the one or few that it changes, an insertion by the two bases it comes between, and an inversion by those at its two ends.

Every table is made from sequence, evolution or cells. Nothing here comes from a study of traits: an annotation that has seen
associations would hand the fit part of its answer. That is why gene scores for lost and added copies that were learned from patients
(pHaplo, pTriplo) aren't used, nor expression QTLs.
"""

from __future__ import annotations

import csv
import gzip
from collections.abc import Container, Iterator, Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property
from itertools import groupby
from pathlib import Path
from typing import NamedTuple, Protocol

import numpy as np

from sv_pgs._typing import BoolArray, F64Array, I64Array, NDArray
from sv_pgs.code_arrays import write_column
from sv_pgs.config import InputError, VariantClass
from sv_pgs.dosage_store import DosageStore, variant_column_directory
from sv_pgs.gene_changes import CODING_BASE, OTHER_PROTEIN, SAME_PROTEIN, GeneChange, Transcript, Variant, gene_table, transcripts
from sv_pgs.tables import write_packed
from sv_pgs.variant_typing import (
    COMMUNITY_SV_MINIMUM_LENGTH,
    alt_is_symbolic_or_breakend,
    trimmed_allele_cores,
    variant_class_and_length,
)


class Table(NamedTuple):
    """A public table of the human genome, build hg38 (GRCh38)."""

    address: str
    """``{chrom}`` stands for chr1 and so on: a file for each chromosome."""
    version: str
    terms: str

    @property
    def file(self) -> str:
        return self.address.rpartition("/")[2]


_UCSC = "https://hgdownload.soe.ucsc.edu/goldenPath/hg38"
TABLES = {
    "genes": Table("https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/release_49/gencode.v49.basic.annotation.gtf.gz", "GENCODE 49, September 2025", "open access"),
    "tolerance": Table("https://storage.googleapis.com/gcp-public-data--gnomad/release/4.1/constraint/gnomad.v4.1.constraint_metrics.tsv", "gnomAD 4.1, April 2024", "gnomAD's primary data are CC0; its terms don't name this table"),
    "conservation": Table(f"{_UCSC}/cactus241way/cactus241way.phyloP.bw", "Zoonomia phyloP of 241 mammalian genomes, May 2021", "free for any purpose"),
    "elements": Table("https://downloads.wenglab.org/V3/GRCh38-cCREs.bed", "ENCODE candidate regulatory elements, registry 3", "free to use and publish without restrictions"),
    "duplications": Table(f"{_UCSC}/database/genomicSuperDups.txt.gz", "UCSC segmental duplications", "free for any use"),
    "sequence": Table(f"{_UCSC}/chromosomes/{{chrom}}.fa.gz", "UCSC hg38", "free for any use"),
}

CONSTRAINED = 2.27
"""The phyloP score from which a base counts as conserved among mammals: a false discovery rate of 5% (Sullivan et al. 2023)."""
PROMOTER, ENHANCERS = "PLS", ("pELS", "dELS")
"""ENCODE's names for promoter-like elements and for enhancer-like ones near a gene's start and far from any."""
GENE_CHANGES = ("outside exons", "untranslated", SAME_PROTEIN, CODING_BASE, OTHER_PROTEIN, "part doubled", "copy added", "copy lost")
"""The levels of ``gene_change``. A variant that does several things has the last of them."""
SV_KINDS = {
    VariantClass.DELETION: "DEL", VariantClass.DUPLICATION: "DUP", VariantClass.COPY_NUMBER: "DUP", VariantClass.INSERTION: "INS",
    VariantClass.INSERTION_MEI: "INS", VariantClass.INVERSION: "INV",
}
ENDS_ONLY = "ends"
"""The kind of an SV of which only the place is known, such as a breakend."""


def variant_of(position: int, ref: str, alt: str, svtype: str | None = None, svlen: float | None = None, end: int | None = None) -> Variant:
    """The reference bases that a record of a VCF changes, from its POS, REF, ALT, SVTYPE, SVLEN and END. Alleles whose lengths
    differ by less than the 50 bases of an SV stay a small variant, read base by base."""
    if alt_is_symbolic_or_breakend(alt):
        kind = SV_KINDS.get(variant_class_and_length(pos=position, ref=ref, alt=alt, svtype=svtype, svlen=svlen, info_end=end)[0], ENDS_ONLY)
        if kind in ("INS", ENDS_ONLY):
            return Variant(position, position, kind)
        stated = end if end is not None and end > position else position + int(abs(svlen or 0.0))
        return Variant(position, stated, kind if stated > position else ENDS_ONLY)
    before, lost, gained = trimmed_allele_cores(ref, alt)
    first = position - 1 + before
    if svtype == "INV" and lost >= COMMUNITY_SV_MINIMUM_LENGTH:
        return Variant(first, first + lost, "INV")
    if abs(gained - lost) < COMMUNITY_SV_MINIMUM_LENGTH:
        return Variant(first, first + lost, "", ref[before : before + lost].upper(), alt[before : before + gained].upper())
    return Variant(first, first + lost, "DEL") if gained < lost else Variant(first, first, "INS")


@dataclass(frozen=True)
class Reference:
    """The public tables in one folder, for one chromosome."""

    folder: Path
    chrom: str

    def path(self, name: str) -> Path:
        table = TABLES[name]
        path = self.folder / table.file.format(chrom=self.chrom)
        if not path.exists():
            raise InputError(f"{path} is missing. It is {table.version} ({table.terms}): {table.address.format(chrom=self.chrom)}")
        return path

    def rows(self, name: str, column: int, columns: Sequence[int]) -> list[list[str]]:
        """These ``columns`` of the lines whose ``column`` is the chromosome."""
        path = self.path(name)
        with gzip.open(path, "rt") if path.suffix == ".gz" else open(path) as handle:
            split = (line.rstrip("\n").split("\t") for line in handle)
            return [[fields[place] for place in columns] for fields in split if fields[column] == self.chrom]

    @cached_property
    def genes(self) -> list[Transcript]:
        return sorted(transcripts(self.path("genes"), self.chrom).values(), key=lambda gene: gene.start)

    @cached_property
    def tolerance(self) -> dict[str, float]:
        """LOEUF by gene, named without its version: the upper end of the 90% interval of observed over expected loss-of-function
        variants. The lower, the less a gene tolerates losing a copy."""
        with open(self.path("tolerance"), newline="") as handle:
            chosen = (row for row in csv.DictReader(handle, delimiter="\t") if row["mane_select"] == "true" and row["gene_id"].startswith("ENSG"))
            return {row["gene_id"]: float(row["lof.oe_ci.upper"]) for row in chosen if row["lof.oe_ci.upper"] not in ("", "NA")}

    @cached_property
    def sequence(self) -> str:
        with gzip.open(self.path("sequence"), "rt") as handle:
            return "".join(line.strip() for line in handle if not line.startswith(">")).upper()

    def conservation(self) -> NDArray:
        """The phyloP score of each base, NaN where no other mammal has one, and one NaN behind the last."""
        import pyBigWig

        with pyBigWig.open(str(self.path("conservation"))) as scores:
            length = scores.chroms(self.chrom)
            values = np.full(length + 1, np.nan, dtype=np.float32)
            values[:length] = scores.values(self.chrom, 0, length, numpy=True)
        return values

    @cached_property
    def elements(self) -> dict[str, tuple[I64Array, I64Array]]:
        """The bounds of the promoter-like and of the enhancer-like elements."""
        # The BED column with the class of an element.
        rows = self.rows("elements", 0, (1, 2, 5))
        kinds = np.array([row[2].partition(",")[0] for row in rows], dtype=str)
        bounds = np.array([row[:2] for row in rows], dtype=np.int64).reshape(-1, 2)
        return {name: tuple(bounds[np.isin(kinds, chosen)].T) for name, chosen in (("promoters", (PROMOTER,)), ("enhancers", ENHANCERS))}

    @cached_property
    def duplications(self) -> tuple[I64Array, I64Array]:
        # The UCSC column with the end of a duplication.
        return tuple(np.array(self.rows("duplications", 1, (2, 3)), dtype=np.int64).reshape(-1, 2).T)


def covered(starts: I64Array, ends: I64Array, first: I64Array, stop: I64Array) -> I64Array:
    """How many bases of each [first, stop) lie in any of the intervals, which may overlap."""
    order = np.argsort(starts, kind="stable")
    starts = starts[order]
    reach = np.concatenate([[0], np.maximum.accumulate(ends[order])])
    total = np.concatenate([[0], np.cumsum(np.maximum(reach[1:] - np.maximum(starts, reach[:-1]), 0))])

    def up_to(place: I64Array) -> I64Array:
        """The covered bases before ``place``: those of the intervals that start by then, less what reaches beyond it."""
        index = np.searchsorted(starts, place, side="right")
        return total[index] - np.maximum(reach[index] - place, 0)

    return up_to(stop) - up_to(first)


def touched(starts: I64Array, ends: I64Array, first: I64Array, stop: I64Array) -> I64Array:
    """How many of the intervals each [first, stop) meets."""
    return np.searchsorted(np.sort(starts), stop, side="left") - np.searchsorted(np.sort(ends), first, side="right")


def changed_spans(first: I64Array, stop: I64Array, turned: BoolArray) -> tuple[I64Array, I64Array, I64Array]:
    """(variant, first, stop) of the reference bases that describe each variant, in its order: those that it changes, the two beside it where it only puts new ones
    in, and for an inversion (``turned``) a line for the two bases at each of its ends."""
    beside = turned | (stop == first)
    lines = np.concatenate([np.arange(first.size), np.flatnonzero(turned)])
    left = np.concatenate([np.where(beside, np.maximum(first - 1, 0), first), stop[turned] - 1])
    right = np.concatenate([np.where(beside, first + 1, stop), stop[turned] + 1])
    order = np.argsort(lines, kind="stable")
    return lines[order], left[order], right[order]


def _level(change: GeneChange) -> int:
    if change.copies is not None:
        return GENE_CHANGES.index("copy added" if change.copies > 0 else "copy lost")
    return GENE_CHANGES.index(change.change if change.change in GENE_CHANGES else "part doubled" if change.change.startswith("duplication") else OTHER_PROTEIN)


class Surroundings(Protocol):
    """The genes and regulatory elements of a chromosome: a ``Reference``'s, or those that come with the package (``known_genes``)."""

    @property
    def genes(self) -> list[Transcript]: ...
    @property
    def tolerance(self) -> Mapping[str, float]: ...
    @property
    def elements(self) -> Mapping[str, tuple[I64Array, I64Array]]: ...


def around(count: int, spans: tuple[I64Array, I64Array, I64Array], changes: Sequence[GeneChange], near: Surroundings) -> dict[str, NDArray]:
    """What ``count`` variants, described by the bases of ``changed_spans``, do to genes and regulatory elements; ``changes`` is their ``gene_table``."""
    (number, first, stop), genes = spans, near.genes

    def summed(values: NDArray) -> F64Array:
        return np.bincount(number, weights=values, minlength=count)

    changed, share, tolerance = np.zeros(count, dtype=np.int32), np.zeros(count), np.full(count, np.nan)
    exons = np.concatenate([gene.exons for gene in genes]) if genes else np.zeros((0, 2), dtype=np.int64)
    changed[summed(covered(*exons.T, first, stop)) > 0] = GENE_CHANGES.index("untranslated")
    coded = np.zeros(count, dtype=bool)
    for line in changes:
        changed[line.variant] = max(changed[line.variant], _level(line))
        share[line.variant] += line.share
        tolerance[line.variant] = np.fmin(tolerance[line.variant], near.tolerance.get(line.gene.partition(".")[0], np.nan))
        coded[line.variant] = True

    distance = np.full(count, np.nan)
    if genes:
        starts = np.array([gene.start for gene in genes], dtype=np.int64)
        after = np.searchsorted(starts, first, side="left")
        left, right = np.maximum(after - 1, 0), np.minimum(after, starts.size - 1)
        gaps = np.stack([np.where(after > 0, first - starts[left], np.iinfo(np.int64).max), np.where(after < starts.size, np.maximum(starts[right] - stop + 1, 0), np.iinfo(np.int64).max)])
        nearest, gap = np.where(gaps[0] < gaps[1], left, right), gaps.min(axis=0)
        order = np.lexsort((gap, number))
        chosen = order[np.unique(number[order], return_index=True)[1]]  # the nearer end of an inversion
        distance[number[chosen]] = np.log1p(gap[chosen])
        nearby = np.array([near.tolerance.get(gene.gene.partition(".")[0], np.nan) for gene in genes])[nearest[chosen]]
        tolerance = np.where(coded, tolerance, nearby)
    return {
        "gene_change": changed, "coding_share": np.log1p(share), "gene_tolerance": tolerance, "log_tss_distance": distance,
        **{name: np.log1p(summed(touched(*bounds, first, stop))) for name, bounds in near.elements.items()},
    }


def annotate(variants: Sequence[Variant], reference: Reference) -> tuple[dict[str, NDArray], list[GeneChange]]:
    """The annotations of one chromosome's ``variants`` and the lines of its gene table. Variants called on another build of the
    genome are refused: their reference bases aren't those of hg38."""
    count, bases = len(variants), set("ACGT")
    for variant in variants:
        if variant.stop > len(reference.sequence):
            raise InputError(f"the variant at {reference.chrom}:{variant.first + 1} ends behind hg38's {reference.chrom}")
        there = "" if variant.kind else reference.sequence[variant.first : variant.stop]
        if any(one != other and {one, other} <= bases for one, other in zip(variant.ref, there)):
            raise InputError(f"{reference.chrom}:{variant.first + 1} has the reference bases {variant.ref}, but hg38 has {there} there")
    ends = (np.array([getattr(variant, name) for variant in variants], dtype=np.int64) for name in ("first", "stop"))
    number, first, stop = spans = changed_spans(*ends, np.array([variant.kind == "INV" for variant in variants], dtype=bool))

    def summed(values: NDArray) -> F64Array:
        return np.bincount(number, weights=values, minlength=count)

    table = gene_table(reference.genes, variants, reference.sequence)
    scores = reference.conservation()
    edges = np.column_stack([first, stop]).ravel()
    highest = np.full(count, np.nan, dtype=np.float64)
    np.fmax.at(highest, number, np.fmax.reduceat(scores, edges)[::2])
    conserved = summed(np.add.reduceat(scores >= CONSTRAINED, edges, dtype=np.int64)[::2])
    return around(count, spans, table, reference) | {
        "conservation": highest, "conserved_bases": np.log1p(conserved), "duplicated_share": summed(covered(*reference.duplications, first, stop)) / summed(stop - first),
    }, table


LEGENDS = {"gene_change": GENE_CHANGES}


def read_sites(path: Path, chromosomes: Container[str]) -> Iterator[tuple[str, NDArray, list[Variant], F64Array]]:
    """For each of the ``chromosomes`` in a VCF, in its order: the POS and the lengths of REF and ALT [records, 3], -1 for an ALT
    that isn't a sequence; what the records change; and their lengths, as ``variant_class_and_length`` counts them."""
    from cyvcf2 import VCF

    for chrom, records in groupby((record for record in VCF(str(path), lazy=True) if record.CHROM in chromosomes), key=lambda record: record.CHROM):
        sites, variants, lengths = [], [], []
        for record in records:
            if len(record.ALT) != 1:
                raise InputError(f"{path}: the record at {chrom}:{record.POS} has {len(record.ALT)} ALT alleles; split it into one record for each")
            ref, alt = record.REF, record.ALT[0]
            svtype, svlen, end = (record.INFO.get(name) for name in ("SVTYPE", "SVLEN", "END"))
            svlen = None if svlen is None else float(np.max(np.abs(svlen)))
            sites.append((record.POS, len(ref), -1 if alt_is_symbolic_or_breakend(alt) else len(alt)))
            variants.append(variant_of(record.POS, ref, alt, svtype, svlen, end))
            lengths.append(variant_class_and_length(pos=record.POS, ref=ref, alt=alt, svtype=svtype, svlen=svlen, info_end=end)[1])
        yield chrom, np.array(sites, dtype=np.int64), variants, np.array(lengths, dtype=np.float64)


def annotate_store(root: Path, sites: Path, folder: Path, genes: Path) -> None:
    """Add the annotations to the store at ``root``, whose records are those of the VCF ``sites`` in the same order, and write
    the gene table to ``genes``. A ``sv_length`` that the store has already stays."""
    columns, lines = [], []
    with DosageStore.open(root) as store:
        table, bounds, labels = store.variant_table, store.chromosome_starts, store.chromosomes
        given = read_sites(sites, labels)
        for chrom, start, stop in zip(labels, bounds[:-1], bounds[1:]):
            there, places, variants, lengths = next(given, ("", np.zeros(0), [], np.zeros(0)))
            stored = np.column_stack([table.position[start:stop], table.ref_length[start:stop], table.alt_length[start:stop]])
            if there != chrom or places.shape != stored.shape or np.any((places != stored) & (places >= 0)):
                raise InputError(f"{sites} doesn't hold the store's records of {chrom}, in the store's order")
            found, changes = annotate(variants, Reference(folder, chrom))
            columns.append(found if "sv_length" in table.annotations else found | {"sv_length": lengths})
            lines += [(int(start) + line.variant, chrom, int(places[line.variant, 0]), line.gene, line.change, "" if line.copies is None else line.copies, f"{line.share:.4g}") for line in changes]
    with write_packed(genes) as handle:
        handle.write("record\tchromosome\tposition\tgene\tchange\tworking_copies\tcoding_share\n")
        handle.writelines("\t".join(map(str, line)) + "\n" for line in lines)
    for chrom, found in zip(labels, columns):
        for name, values in found.items():
            write_column(variant_column_directory(root, chrom, name), values, {"legend": list(LEGENDS[name])} if name in LEGENDS else {})
