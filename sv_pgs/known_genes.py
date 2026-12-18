"""What each record of a store does to genes and regulatory elements, from a table that comes with the package.

A fit adds these columns by itself to a store of the human genome, build GRCh38 (``add_gene_columns``). Nobody has to fetch a file or know a command, and a machine
without a way to the internet does it too. They are the part of ``function_annotations`` that needs no conservation: the coding sequence of each protein-coding gene's MANE
Select transcript with its bases, how well the gene tolerates losing a copy, and ENCODE's promoter-like and enhancer-like elements. ``sv-pgs annotate`` writes more, and what
a store has already stays.

Of its alleles a store's table has only the lengths, and the record's class and length. For an SV that is enough: what it takes away, doubles, turns or puts in is a
stretch of the genome. So it is for a small variant that shifts the reading. What one replaced base does to the protein takes the base, which ``sv-pgs import`` writes into a column of
its own (``variant_typing.REPLACED_BASE``). In a store without it, it stays open (``gene_changes.CODING_BASE``).

``python -m sv_pgs.known_genes TABLES OUT`` makes the table from the public files that ``sv-pgs annotate --help`` names.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import sys
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from sv_pgs._typing import F64Array, I64Array, NDArray, U8Array
from sv_pgs.config import VariantClass
from sv_pgs.dosage_store import VARIANT_CLASSES, DosageStore, VariantTable, record_lengths
from sv_pgs.finished import NOT_STATED, stated_build
from sv_pgs.function_annotations import ENDS_ONLY, LEGENDS, SV_KINDS, TABLES, Reference, around, changed_spans, touched
from sv_pgs.gene_changes import CODING_BASE, GeneChange, Transcript, Variant, gene_table
from sv_pgs.progress import log, tell
from sv_pgs.variant_typing import BASES, COMMUNITY_SV_MINIMUM_LENGTH, REPLACED_BASE

FILE = Path(__file__).with_name("known_genes.npz")
BUILD = "GRCh38"
SOURCES = ("genes", "tolerance", "elements", "sequence")
"""The public tables (``function_annotations.TABLES``) that the package's is made from."""
# Human autosomes, chr1 to chr22, and chrX: a store has no others.
CHROMOSOMES = (*(f"chr{number}" for number in range(1, 23)), "chrX")
_IN_A_BYTE = 4
"""The bases that stand in one byte of the table: it has 8 bits, and 2 of them tell the 4 letters apart."""
_COPY_NUMBER, _SNV = (VARIANT_CLASSES.index(kind) for kind in (VariantClass.COPY_NUMBER, VariantClass.SNV))



# ---- The table


def coding_parts(genes: Sequence[Transcript]) -> I64Array:
    """The stretches of a chromosome that any of the ``genes`` codes with, [parts, 2] in ascending order; none meets another."""
    parts = np.concatenate([np.zeros((0, 2), dtype=np.int64), *(gene.coding for gene in genes)])
    parts = parts[np.argsort(parts[:, 0], kind="stable")]
    reach = np.maximum.accumulate(parts[:, 1])
    begins = np.flatnonzero(np.append(True, parts[1:, 0] > reach[:-1])[: len(parts)])
    return np.column_stack([parts[begins, 0], np.maximum.reduceat(parts[:, 1], begins)]) if begins.size else parts


class CodingBases:
    """The forward strand's bases in ``parts`` of a chromosome, by their places from 0, as ``gene_changes`` asks for them. ``_IN_A_BYTE`` of them stand in each byte, the first in its lowest bits."""

    def __init__(self, parts: I64Array, packed: U8Array) -> None:
        self.parts, self.packed = parts, packed
        self._before = np.cumsum(np.append(0, parts[:, 1] - parts[:, 0]))

    @classmethod
    def of(cls, parts: I64Array, sequence: str) -> CodingBases:
        letters = np.frombuffer("".join(sequence[start:stop] for start, stop in parts.tolist()).encode(), dtype=np.uint8)
        # 256: every value that a byte can have, so every letter has a place.
        number = np.full(256, len(BASES), dtype=np.uint8)
        number[list(BASES.encode())] = np.arange(len(BASES))
        codes = np.append(number[letters], np.zeros(-letters.size % _IN_A_BYTE, dtype=np.uint8))
        if codes.max(initial=0) >= len(BASES):
            raise ValueError(f"the coding sequence has other letters than {BASES}: {sorted({chr(letter) for letter in letters[codes[:letters.size] >= len(BASES)]})}")
        return cls(parts, (codes.reshape(-1, _IN_A_BYTE) << 2 * np.arange(_IN_A_BYTE, dtype=np.uint8)).sum(axis=1, dtype=np.uint8))

    def __getitem__(self, place: int) -> str:
        part = int(np.searchsorted(self.parts[:, 0], place, side="right")) - 1
        if part < 0 or place >= self.parts[part, 1]:
            raise IndexError(f"no gene codes with the base {place}")
        byte, within = divmod(int(self._before[part]) + place - int(self.parts[part, 0]), _IN_A_BYTE)
        return BASES[(int(self.packed[byte]) >> 2 * within) % len(BASES)]


@dataclasses.dataclass(frozen=True)
class KnownGenes:
    """A chromosome's (``function_annotations.Surroundings``)."""

    genes: list[Transcript]
    tolerance: Mapping[str, float]
    elements: Mapping[str, tuple[I64Array, I64Array]]
    bases: CodingBases


def _packed(bounds: NDArray) -> NDArray:
    """The [parts, 2] as the gap before each part and its length, [gap or length, byte, part]. Bytes of one kind stand together, since they compress best like that."""
    steps = np.diff(np.asarray(bounds, dtype=np.int64).ravel(), prepend=0).astype("<i4")
    return np.ascontiguousarray(steps.view(np.uint8).reshape(-1, 2, steps.itemsize).transpose(1, 2, 0))


def _unpacked(steps: NDArray) -> I64Array:
    return np.cumsum(np.ascontiguousarray(steps.transpose(2, 0, 1)).view("<i4").ravel(), dtype=np.int64).reshape(-1, 2)


def _arrays(reference: Reference) -> dict[str, NDArray]:
    genes = reference.genes
    names = [gene.gene.partition(".")[0] for gene in genes]
    none = np.zeros((0, 2), dtype=np.int64)
    exons, coding = (np.concatenate([none, *(getattr(gene, parts) for gene in genes)]) for parts in ("exons", "coding"))
    # Nearly every coding part is a whole exon: each is kept as the exon that it begins in and what it lacks of that one at either end.
    before = np.cumsum([0, *(len(gene.exons) for gene in genes)])
    of_exon = np.concatenate([none[:, 0], *(start + np.searchsorted(gene.exons[:, 0], gene.coding[:, 0], side="right") - 1 for start, gene in zip(before.tolist(), genes))])
    return {
        "gene": np.array(names, dtype=np.bytes_), "forward": np.array([gene.forward for gene in genes], dtype=bool),
        "tolerance": np.array([reference.tolerance.get(name, np.nan) for name in names], dtype=np.float32),
        "exon_count": np.array([len(gene.exons) for gene in genes], dtype=np.int16), "coding_count": np.array([len(gene.coding) for gene in genes], dtype=np.int16),
        "exons": _packed(exons), "coding_exon": np.diff(of_exon, prepend=0).astype(np.int16), "coding_lacks": (coding - exons[of_exon]).T.astype(np.int32),
        **{name: _packed(np.column_stack(bounds)) for name, bounds in reference.elements.items()},
        "bases": CodingBases.of(coding_parts(genes), reference.sequence).packed,
    }


def write_known_genes(folder: Path, out: Path, chromosomes: Sequence[str] = CHROMOSOMES, processes: int = 1) -> None:
    """Make the table ``out`` from the public files in ``folder``, with their addresses, versions, terms and digests in it. The same files give the same bytes."""
    references = [Reference(folder, chrom) for chrom in chromosomes]
    with ProcessPoolExecutor(processes) as pool:
        found = list(pool.map(_arrays, references))
    sources = {}
    for name in SOURCES:
        digests = []
        for path in dict.fromkeys(reference.path(name) for reference in references):  # the sequence has a file for each chromosome
            with path.open("rb") as handle:
                digests.append(hashlib.file_digest(handle, "sha256").hexdigest())
        sources[name] = TABLES[name]._asdict() | {"sha256": digests if len(digests) > 1 else digests[0]}
    with out.open("wb") as handle:
        np.savez_compressed(handle, build=np.array(BUILD), sources=np.array(json.dumps(sources)), **{f"{chrom}.{name}": values for chrom, arrays in zip(chromosomes, found) for name, values in arrays.items()})


def read_known_genes(path: Path, chrom: str) -> KnownGenes:
    with np.load(path) as table:
        own = {name.partition(".")[2]: table[name] for name in table.files if name.startswith(f"{chrom}.")}
    names = [name.decode() for name in own["gene"].tolist()]
    exons = _unpacked(own["exons"])
    coding = exons[np.cumsum(own["coding_exon"], dtype=np.int64)] + own["coding_lacks"].T
    exons, coding = (np.split(parts, np.cumsum(own[count], dtype=np.int64)[:-1]) for parts, count in ((exons, "exon_count"), (coding, "coding_count")))
    genes = [Transcript(name, bool(ahead), *parts) for name, ahead, *parts in zip(names, own["forward"], exons, coding)]
    return KnownGenes(
        genes, {name: float(value) for name, value in zip(names, own["tolerance"]) if np.isfinite(value)},
        {name: tuple(_unpacked(own[name]).T) for name in ("promoters", "enhancers")}, CodingBases(coding_parts(genes), own["bases"]),
    )


# ---- A store's records


def changed_bases(table: VariantTable, rows: slice, lengths: F64Array) -> tuple[I64Array, I64Array, NDArray, I64Array]:
    """(first, stop, kind, gained) of a chromosome's records, as ``function_annotations.variant_of`` has them from a VCF: the reference bases that each changes, what kind
    of SV it is, "" for a small variant, and how many bases that one puts in their place. The alleles are taken to share the bases at their start, as in a normalized VCF, and
    how many follows from the length: where other bases stand in place of those taken away, it is that of the longer stretch (``variant_typing``).
    Where it is only the difference of the two, as for a nearly pure deletion or insertion or by a file's own SVLEN, the shorter stretch counts as shared."""
    position, ref, alt = (np.asarray(values[rows], dtype=np.int64) for values in (table.position, table.ref_length, table.alt_length))
    classes, length = np.asarray(table.variant_class[rows]), lengths[rows]
    known, stated, longer = np.isfinite(length), np.array([SV_KINDS.get(kind, "") for kind in VARIANT_CLASSES])[classes], alt - ref
    size = np.where(known, length, 0.0).astype(np.int64)
    # A symbolic allele stands beside one reference base, and its name is as long as the SV only by chance.
    written = ((ref > 1) | (np.abs(longer) == size) | (classes == _SNV)) & (classes != _COPY_NUMBER)
    changed = np.where(longer <= 0, np.maximum(size, -longer), np.maximum(size - longer, 0))
    shared = np.where((longer == 0) & (size == 0), 0, np.maximum(ref - changed, 0))
    first, stop, kind = position - 1 + shared, position - 1 + ref, np.full(position.size, "", dtype=f"<U{len(ENDS_ONLY)}")
    kind[written & (longer <= -COMMUNITY_SV_MINIMUM_LENGTH)] = "DEL"
    added = written & (longer >= COMMUNITY_SV_MINIMUM_LENGTH)
    kind[added] = "INS"
    doubled = added & (stated == "DUP")
    kind[doubled] = "DUP"
    stop[doubled] = first[doubled] + longer[doubled]
    turned = written & (kind == "") & (stated == "INV") & (ref >= COMMUNITY_SV_MINIMUM_LENGTH)
    kind[turned] = "INV"
    first[turned] = position[turned] - 1
    named = ~written
    spans = named & known & np.isin(stated, ("DEL", "DUP", "INV"))
    first[named] = position[named]
    stop[named] = position[named] + np.where(spans, size, 0)[named]
    kind[named] = np.where(spans | (stated == "INS"), stated, ENDS_ONLY)[named]
    return first, stop, kind, alt - shared


def gene_columns(table: VariantTable, rows: slice, lengths: F64Array, known: KnownGenes) -> tuple[dict[str, NDArray], list[GeneChange]]:
    """The columns of one chromosome's records, at ``rows`` of the table, and which genes they change."""
    first, stop, kind, gained = changed_bases(table, rows, lengths)
    coding = known.bases.parts
    # A small variant counts where it meets a coding exon or one of the two bases of a splice site beside it.
    chosen = np.flatnonzero((kind != "") | (touched(coding[:, 0] - 2, coding[:, 1] + 2, first, stop) > 0))
    # Two letters that no base has stand for bases that aren't known, so that nothing looks unchanged.
    variants = [
        Variant(left, right, what) if what else Variant(left, right, "", "N" * (right - left), "M" * new)
        for left, right, what, new in zip(first[chosen].tolist(), stop[chosen].tolist(), kind[chosen].tolist(), gained[chosen].tolist())
    ]
    pairs = np.asarray(table.annotations.get(REPLACED_BASE, np.zeros(table.variant_count, dtype=np.uint8))[rows][chosen], dtype=np.int64) - 1
    for at in np.flatnonzero((pairs >= 0) & (touched(*coding.T, first[chosen], stop[chosen]) > 0)).tolist():
        ref, alt = (BASES[number] for number in divmod(int(pairs[at]), len(BASES)))
        if ref == known.bases[variants[at].first]:  # else the file's reference is another
            variants[at] = dataclasses.replace(variants[at], ref=ref, alt=alt)
    changes = [dataclasses.replace(line, variant=int(chosen[line.variant])) for line in gene_table(known.genes, variants, known.bases)]
    return around(first.size, changed_spans(first, stop, kind == "INV"), changes, known), changes


def add_gene_columns(store: DosageStore, file: Path | None = None) -> None:
    """Give the opened ``store``'s table of records the columns that say what each does to genes and regulatory elements. The store on the disk stays as it is. A column
    that it has already stays, and one that ``sv-pgs annotate`` made has all of them. The store also gets the genes whose working copies each record changes (``gene_copies``): where its own columns say
    that a replaced base costs a copy, which takes the sequence, that counts. ``file`` is the package's table unless it is given."""
    table, file = store.variant_table, file or FILE
    stated = np.asarray(table.annotations["gene_change"]) if "gene_change" in table.annotations else None
    store.gene_copies = []
    lengths, parts, counts = record_lengths(table), [], np.zeros(len(LEGENDS["gene_change"]), dtype=np.int64)
    for chrom, start, stop in zip(store.chromosomes, store.chromosome_starts[:-1].tolist(), store.chromosome_starts[1:].tolist()):
        found, changes = gene_columns(table, slice(start, stop), lengths, read_known_genes(file, chrom))
        lost = (found["gene_change"] if stated is None else stated[start:stop]) == LEGENDS["gene_change"].index("copy lost")
        copies = (-1 if line.change == CODING_BASE and lost[line.variant] else line.copies for line in changes)
        store.gene_copies += [(start + line.variant, line.gene, own) for line, own in zip(changes, copies) if own]
        parts.append(found)
        counts += np.bincount(found["gene_change"], minlength=counts.size)
    if stated is not None:
        return
    columns = {name: np.concatenate([part[name] for part in parts]) for name in parts[0] if name not in table.annotations}
    store.variant_table = dataclasses.replace(table, annotations=table.annotations | columns, annotation_legends=table.annotation_legends | LEGENDS)
    log(f"what the records do to genes, by the package's table for {BUILD}: " + ", ".join(f"{count:,} {name}" for name, count in zip(LEGENDS["gene_change"], counts.tolist()) if count))


_HOW_TO_STATE = f". If it is {BUILD} (hg38), import them into a new store with --build {BUILD}"


def add_where_known(store: DosageStore) -> None:
    """``add_gene_columns`` where the store's files said that their positions are of build GRCh38, and else a line that says why not."""
    build = stated_build(store.root)
    if build == BUILD:
        add_gene_columns(store)
    else:
        said = f"the files of the genotypes don't say their genome build{_HOW_TO_STATE}" if build == NOT_STATED else f"the genotypes are on {build}, and the genes are known on {BUILD}"
        tell(f"the fit isn't told which genes each variant changes, and works without it: {said}")


if __name__ == "__main__":
    write_known_genes(Path(sys.argv[1]), Path(sys.argv[2]), processes=len(os.sched_getaffinity(0)))
