"""What a variant does to a gene: the bases of its transcript that it changes, and the working copies one allele adds.

Everything refers to a gene's MANE Select transcript, one for each protein-coding gene. A variant can spare it and break
another transcript of the gene. A change without working copies is one whose effect on the gene isn't known, not a
harmless one: a stop or a shifted frame near the end, where the RNA stays, and a doubled part of a gene.
"""

from __future__ import annotations

import gzip
import os
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from functools import cached_property
from itertools import pairwise
from pathlib import Path
from typing import Protocol

import numpy as np

SV_CHANGES = {"whole deletion": -1, "deletion": -1, "insertion": -1, "inversion": -1, "whole duplication": 1}
SMALL_CHANGES = {"stop": -1, "frameshift": -1, "splice": -1}
WORKING_COPIES = SV_CHANGES | SMALL_CHANGES
"""What one allele adds to the working copies of its gene."""
SAME_PROTEIN, OTHER_PROTEIN = "synonymous", "amino acids"
CODING_BASE = "coding base"
"""One replaced base of the coding sequence, where the bases aren't known: whether it changes the protein stays open."""
IN_INTRON = "in an intron"
STOPS = {"TAA", "TAG", "TGA"}
CODE = dict(zip(
    (first + second + third for first in "TCAG" for second in "TCAG" for third in "TCAG"),
    "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG",
))
"""The standard genetic code: the amino acid of each codon."""
LETTERS, COMPLEMENT = frozenset("ACGT"), str.maketrans("ACGT", "TGCA")
# The 50-nucleotide rule of nonsense-mediated decay: an RNA whose reading ends more than about 50 bases before its last exon junction is destroyed (Nagy and
# Maquat 1998, Trends Biochem Sci 23:198).
NEAR_LAST_JUNCTION = 50
"""The cell destroys an RNA whose reading ends more than about this many bases before its last exon junction."""


class Bases(Protocol):
    """A chromosome's forward strand in capitals, or the parts of it that genes code with, by the bases' places from 0."""

    def __getitem__(self, place: int, /) -> str: ...


@dataclass(frozen=True)
class Transcript:
    """Its exons and their coding parts, [parts, 2] in ascending order, counted from 0 with the end left out."""

    gene: str
    forward: bool
    exons: np.ndarray
    coding: np.ndarray

    def in_reading_order(self, parts: np.ndarray) -> np.ndarray:
        bases = np.concatenate([np.arange(*part) for part in parts])
        return bases if self.forward else bases[::-1]

    @cached_property
    def read(self) -> np.ndarray:
        return self.in_reading_order(self.coding)

    @cached_property
    def splice_sites(self) -> np.ndarray:
        return np.array([site for (_, left), (right, _) in pairwise(self.coding) for site in (left, left + 1, right - 2, right - 1)], dtype=np.int64)

    @property
    def start(self) -> int:
        """The base where its transcription starts."""
        return int(self.exons[0, 0] if self.forward else self.exons[-1, 1] - 1)

    def destroyed(self, base: int) -> bool:
        """Whether the cell should destroy the RNA if its reading ends near this base of an exon."""
        lengths = self.exons[:, 1] - self.exons[:, 0]
        last_junction = lengths.sum() - lengths[-1 if self.forward else 0]
        return bool(np.flatnonzero(self.in_reading_order(self.exons) == base)[0] < last_junction - NEAR_LAST_JUNCTION)

    def left_after(self, base: int) -> float:
        """The share of the coding sequence that is read from this coding base on."""
        return 1.0 - float(np.flatnonzero(self.read == base)[0]) / self.read.size


def _joined(parts: list[list[int]]) -> np.ndarray:
    """The parts in ascending order, those that touch as one."""
    found: list[list[int]] = []
    for start, end in sorted(parts):
        if found and start == found[-1][1]:
            found[-1][1] = end
        else:
            found.append([start, end])
    return np.array(found)


def transcripts(gencode: Path, chrom: str) -> dict[str, Transcript]:
    """The MANE Select transcript of each protein-coding gene of a chromosome, from a GENCODE GTF. Its CDS lines leave out the
    stop codon, which has lines of its own, two where a junction divides it. Here it is part of the coding sequence."""
    parts: dict[tuple[str, str], list[list[int]]] = {}
    forward = {}
    with gzip.open(gencode, "rt") as handle:
        for line in handle:
            if not line.startswith(f"{chrom}\t") or 'tag "MANE_Select"' not in line:
                continue
            fields = line.rstrip("\n").split("\t")
            if fields[2] in ("exon", "CDS", "stop_codon"):
                gene = re.search(r'gene_id "([^"]+)"', fields[8])[1]
                parts.setdefault((gene, "exon" if fields[2] == "exon" else "coding"), []).append([int(fields[3]) - 1, int(fields[4])])
                forward[gene] = fields[6] == "+"
    return {gene: Transcript(gene, ahead, np.array(sorted(parts[gene, "exon"])), _joined(parts[gene, "coding"])) for gene, ahead in forward.items() if (gene, "coding") in parts}


def _small_change(transcript: Transcript, position: int, ref: str, alt: str, sequence: Bases | None) -> tuple[str, float] | None:
    """``small_change`` and the share of the coding sequence that is changed, or no longer read."""
    same = len(os.path.commonprefix([ref, alt]))
    ref, alt, first = ref[same:], alt[same:], position + same
    same = len(os.path.commonprefix([ref[::-1], alt[::-1]]))
    ref, alt = ref[: len(ref) - same], alt[: len(alt) - same]
    removed = np.arange(first, first + len(ref))
    sites, coding = removed[np.isin(removed, transcript.splice_sites)], removed[np.isin(removed, transcript.read)]
    if sites.size:
        change, base = "splice", int(transcript.read[np.argmin(np.abs(transcript.read - sites[0]))])
    elif len(ref) == len(alt) == 1:
        if not coding.size:
            return None
        index = np.flatnonzero(transcript.read == first)[0]
        codon = transcript.read[index // 3 * 3 :][:3]
        if sequence is None or alt not in LETTERS:
            return CODING_BASE, codon.size / transcript.read.size
        before = "".join(sequence[place] for place in codon)
        after = "".join(alt if place == first else letter for place, letter in zip(codon, before))
        if not transcript.forward:
            before, after = before.translate(COMPLEMENT), after.translate(COMPLEMENT)
        if after not in STOPS or before in STOPS:
            return (SAME_PROTEIN if CODE.get(before) == CODE.get(after) else OTHER_PROTEIN), codon.size / transcript.read.size
        change, base = "stop", first
    else:
        # As many bases as before shift nothing. Bases put in alone are read if both neighbours are; in place of others, where those were.
        inserted = coding.size if len(ref) == len(alt) else len(alt) if any(start < first + bool(ref) and first < end for start, end in transcript.coding) else 0
        if not (inserted or coding.size):
            return None
        # Bases of a codon.
        if (inserted - coding.size) % 3 == 0:
            return OTHER_PROTEIN, max(inserted, coding.size) / transcript.read.size
        change, base = "frameshift", int(coding[0]) if coding.size else first
    return (change, 1.0) if transcript.destroyed(base) else (f"late {change}", transcript.left_after(base))


def small_change(transcript: Transcript, position: int, ref: str, alt: str, sequence: str) -> str | None:
    """What a small variant does whose first reference base is ``position``; ``sequence`` is the chromosome's. None where it
    touches neither the coding sequence nor one of the two bases beside a coding exon. Codons are only read for a single
    replaced base, so several replaced bases that make a stop are "amino acids"."""
    found = _small_change(transcript, position, ref, alt, sequence)
    return None if found is None else found[0]


def sv_change(transcript: Transcript, kind: str, first: int, stop: int) -> str | None:
    """What an SV does that takes away, doubles or turns the bases from ``first`` to ``stop``, or puts new ones in their place, or before ``first`` where there are none."""
    exons, coding = transcript.exons, transcript.coding
    if any(left < first and stop < right for (_, left), (right, _) in pairwise(exons)):
        return IN_INTRON
    whole = first <= exons[0, 0] and stop >= exons[-1, 1]
    touches = bool(np.any((coding[:, 0] < stop) & (coding[:, 1] > first)))
    if kind == "INS":
        return "insertion" if touches else None
    if kind == "DEL":
        return "whole deletion" if whole else "deletion" if touches else None
    if kind == "DUP":
        ends = sum(exons[0, 0] < end < exons[-1, 1] for end in (first, stop))
        return "whole duplication" if whole else f"duplication, ends inside: {ends}" if touches else None
    if kind == "INV":
        ends = sum(coding[0, 0] < end < coding[-1, 1] for end in (first, stop))
        return "inversion" if ends == 1 or ends == 2 and touches else None
    return None


@dataclass(frozen=True, slots=True)
class Variant:
    """A variant of one chromosome. A small one has its alleles and the place of the first reference base, from 0; an SV has
    its ``kind`` (DEL, DUP, INS or INV) and the reference bases that it takes away, doubles or turns. An SV's insertion stands
    in place of these bases, or before ``first`` where it takes none away."""

    first: int
    stop: int
    kind: str = ""
    ref: str = ""
    alt: str = ""


@dataclass(frozen=True, slots=True)
class GeneChange:
    """A line of the gene table: which variant changes which gene, how, and by how many working copies for each allele, None
    where that isn't known. ``share`` is the part of the coding sequence that is taken away, doubled, changed or no longer read."""

    variant: int
    gene: str
    change: str
    copies: int | None
    share: float


def _changes_of(transcript: Transcript, number: int, variant: Variant, sequence: Bases | None) -> GeneChange | None:
    if not variant.kind:
        small = _small_change(transcript, variant.first, variant.ref, variant.alt, sequence)
        if small is None:
            return None
        change, share = small
    else:
        named = sv_change(transcript, variant.kind, variant.first, variant.stop)
        if named is None or named == IN_INTRON:
            return None
        coding = transcript.coding
        covered = np.clip(np.minimum(coding[:, 1], variant.stop) - np.maximum(coding[:, 0], variant.first), 0, None).sum()
        change, share = named, float(covered / transcript.read.size) if variant.kind in ("DEL", "DUP") else 1.0
    return GeneChange(number, transcript.gene, change, WORKING_COPIES.get(change), share)


def gene_table(genes: Iterable[Transcript], variants: Sequence[Variant], sequence: Bases | None) -> list[GeneChange]:
    """A line for each of the ``variants`` and each of the ``genes`` whose coding sequence or splice sites it changes.
    ``sequence`` is the chromosome's, or None: a small variant's alleles then count by their lengths alone, and one replaced base is a ``CODING_BASE``, as it is where the new base isn't known."""
    first, stop = (np.array([getattr(variant, name) for variant in variants], dtype=np.int64) for name in ("first", "stop"))
    structural = np.array([bool(variant.kind) for variant in variants], dtype=bool)
    small, large = np.flatnonzero(~structural), np.flatnonzero(structural)
    small = small[np.argsort(first[small], kind="stable")]
    longest = int((stop - first)[small].max(initial=0))
    lines = []
    for gene in genes:
        # Small variants that meet a coding exon or the two bases beside it, and SVs that meet the transcript.
        low, high = np.searchsorted(first[small], [gene.coding[0, 0] - 2 - longest, gene.coding[-1, 1] + 2])
        near = small[low:high]
        exon = np.searchsorted(gene.coding[:, 1] + 2, first[near], side="right")
        near, exon = near[exon < len(gene.coding)], exon[exon < len(gene.coding)]
        near = near[gene.coding[exon, 0] - 2 < stop[near]]
        over = large[(first[large] <= gene.exons[-1, 1]) & (stop[large] >= gene.exons[0, 0])]
        found = (_changes_of(gene, int(number), variants[number], sequence) for number in np.concatenate([near, over]))
        lines += [line for line in found if line is not None]
    return sorted(lines, key=lambda line: (line.variant, line.gene))
