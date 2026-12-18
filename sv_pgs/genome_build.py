"""Which build of the human genome a file's positions are of, told by common SNVs whose places on GRCh37 and on GRCh38 are known.

An SNV of the file at such a place should have the known alleles, in either order and on either strand. Half of the known SNVs change A to G, which is T to C on the other
strand, and half A to C, which is T to G. An SNV of the file is at most one of the two, so one that stands there by chance has the right alleles at most every second time,
whatever the file holds. On the file's own build nearly all of them have.

A build is the file's if most of its SNVs at the known places belong there. If just half of them did and the others stood there by chance, three quarters would have the
right alleles; so more than that have to, by more than chance. A file of a third build has neither, and one with a few variants can't tell.

``python -m sv_pgs.genome_build SITES CHAIN X_SITES X_CHAIN OUT`` makes the table OUT from two of the 1000 Genomes' lists of SNVs and Ensembl's chains between the builds (``SOURCES``). The list on GRCh38
has only the ends of X, so X is from the older one on GRCh37.
"""
from __future__ import annotations

import functools
import gzip
import itertools
import json
import re
import sys
from collections.abc import Iterable, Sequence
from operator import itemgetter
from pathlib import Path

import numpy as np
from scipy import stats

from sv_pgs._typing import BoolArray, I64Array, NDArray
from sv_pgs.dosage_store import CHROMOSOMES
from sv_pgs.finished import file_digest

BUILDS = ("GRCh37", "GRCh38")
FILE = Path(__file__).with_name("known_places.npz")
_ENSEMBL_TERMS = "Ensembl imposes no restrictions on access to, or use of, the data provided (https://www.ensembl.org/info/about/legal/disclaimer.html)"
SOURCES = {
    "sites": {
        "address": "https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/data_collections/1000_genomes_project/release/20181203_biallelic_SNV/"
        "ALL.wgs.shapeit2_integrated_v1a.GRCh38.20181129.sites.vcf.gz",
        "terms": "public data of the 1000 Genomes Project; Lowy-Gallego et al., Wellcome Open Research 2019, https://wellcomeopenresearch.org/articles/4-50/",
    },
    "chain": {
        "address": "https://ftp.ensembl.org/pub/assembly_mapping/homo_sapiens/GRCh38_to_GRCh37.chain.gz",
        "terms": _ENSEMBL_TERMS,
    },
    "x_sites": {
        "address": "https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/release/20130502/ALL.wgs.phase3_shapeit2_mvncall_integrated_v5c.20130502.sites.vcf.gz",
        "bytes": "1399098510-1457341497",
        "terms": "public data of the 1000 Genomes Project; The 1000 Genomes Project Consortium, Nature 2015, https://doi.org/10.1038/nature15393",
    },
    "x_chain": {"address": "https://ftp.ensembl.org/pub/assembly_mapping/homo_sapiens/GRCh37_to_GRCh38.chain.gz", "terms": _ENSEMBL_TERMS},
}
"""SNVs in some 2,500 people from five parts of the world with their frequencies, on GRCh38 and for X on GRCh37, and what each stretch of either build is on the other. ``bytes``: the part of the file that has X."""
_CHANGES = {frozenset("AG"): 0, frozenset("CT"): 0, frozenset("AC"): 1, frozenset("GT"): 1}
"""The two kinds of SNV, each on both strands. A to T and C to G are the same on both and tell less."""
_BASES = frozenset("ACGT")
"""Other letters, such as A and B for the two alleles of an array's marker, say nothing about the place."""
_HALF_BELONG = 0.75
"""The share with the right alleles where half of the SNVs belong to the build and the others, by chance, are right every second time: 1/2 + 1/2 * 1/2."""
_WRONG = 0.001
"""One file in a thousand of which only half belongs to a build is taken for that build all the same. With it 25 SNVs at known places are the fewest that can tell: 0.75^25 = 0.0008."""


# ---- The file's build


@functools.cache
def _places(chromosome: int) -> tuple[tuple[I64Array, NDArray], ...]:
    """A chromosome's known places on each build, in ascending order, and which change is there."""
    with np.load(FILE) as table:
        if f"chr{chromosome}.steps" not in table:
            return ((np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.uint8)),) * len(BUILDS)
        newer, change = np.cumsum(table[f"chr{chromosome}.steps"], dtype=np.int64), table[f"chr{chromosome}.change"]
        older = newer - table[f"chr{chromosome}.moved"]
    order = np.argsort(older)
    return (older[order], change[order]), (newer, change)


def known_places(chromosome: int, positions: I64Array, alleles: Sequence[tuple[str, str]]) -> BoolArray:
    """[builds, 2, records]: which of a chromosome's records are SNVs at a known place of each build, and which of these have the alleles that are known there."""
    found = np.zeros((len(BUILDS), 2, len(positions)), dtype=bool)
    for own, (places, change) in zip(found, _places(chromosome)):
        known = dict(zip(places.tolist(), change.tolist()))
        for record in np.flatnonzero(np.isin(positions, places)).tolist():
            pair = frozenset(allele.upper() for allele in alleles[record])
            if pair <= _BASES:
                own[:, record] = True, _CHANGES.get(pair) == known[int(positions[record])]
    return found


def build_of(counts: I64Array) -> str | None:
    """The build of a file with so many ``known_places`` [builds, 2]; None where they don't tell, or tell that it is neither."""
    there, right = counts.T
    fits = stats.binom.sf(right - 1, there, _HALF_BELONG) < _WRONG
    return BUILDS[int(np.argmax(fits))] if np.count_nonzero(fits) == 1 else None


def not_of(counts: I64Array) -> list[str]:
    """The builds that a file with so many ``known_places`` [builds, 2] isn't of: fewer of its SNVs have the right alleles than if half of them belonged there, by more than chance."""
    there, right = counts.T
    return [build for build, less in zip(BUILDS, stats.binom.cdf(right, there, _HALF_BELONG) < _WRONG) if less]


# ---- The table


_WINDOW = 100_000
"""Bases of GRCh38 with one SNV of each kind: some 50,000 in all, of which an array with one in twenty still has some 30 on the smallest chromosome, in a table of about 200 kB."""
_SHARES = re.compile(r"_AF=([^;]+)")
"""An allele's frequency in one part of the world, such as EAS_AF=0.3."""


def _moved(chain: Path, chromosome: str, places: I64Array) -> tuple[I64Array, BoolArray]:
    """How far to the left each of a chromosome's ``places`` on the ``chain``'s first build lies on its second, and whether it is known: whether just one stretch leads from it to the same strand of the
    same chromosome. A chain's first line says where it begins, and each line below how long a stretch without gaps is and how many bases follow on either build before the next."""
    first, last, shift = list[int](), list[int](), list[int]()
    here = there = 0
    ours = False
    with gzip.open(chain, "rt") as lines:
        for fields in map(str.split, lines):
            if fields[:1] == ["chain"]:
                _word, _score, name, _size, strand, start, _end, was_name, _was_size, was_strand, was_start, *_rest = fields
                ours = (name, was_name) == (chromosome, chromosome.removeprefix("chr")) and strand == was_strand  # each chain is there twice, from chr1 to 1 and from 1 to 1
                here, there = int(start), int(was_start)
            elif ours and fields:
                length, *gaps = map(int, fields)
                first.append(here + 1)  # a chain counts from 0
                last.append(here + length)
                shift.append(here - there)
                here, there = (at + length + gap for at, gap in zip((here, there), gaps or (0, 0)))
    begun, ended = np.argsort(first), np.argsort(last)
    before, after = np.searchsorted(np.array(first)[begun], places, side="right"), np.searchsorted(np.array(last)[ended], places)
    begun_shifts, ended_shifts = (np.concatenate(([0], np.cumsum(np.array(shift, dtype=np.int64)[order]))) for order in (begun, ended))
    return begun_shifts[before] - ended_shifts[after], before - after == 1  # where one stretch has begun and not ended, the difference is its own


def _chromosome_s_places(chromosome: str, lines: Iterable[list[str]], chain: Path, build: str) -> I64Array:
    """[SNVs, (place, how far it has moved, kind of change)] of a chromosome with these ``lines`` of a list of sites on this ``build``: in each window that has both kinds the SNV of each whose rarer allele is the most
    frequent in the part of the world where it is rarest, among those that have moved. So people from anywhere have both alleles."""
    at, changes, shares = list[int](), list[int](), list[float]()
    for _chromosome, place, _name, ref, alt, _quality, _filter, info in lines:
        change = _CHANGES.get(frozenset((ref, alt)))
        if change is not None and (rarest := min(min(share, 1.0 - share) for share in map(float, _SHARES.findall(info)))) > 0.0:
            at.append(int(place))
            changes.append(change)
            shares.append(rarest)
    places, change = np.array(at, dtype=np.int64), np.array(changes, dtype=np.int64)
    moved, known = _moved(chain, chromosome, places)
    if build == "GRCh37":  # the chain leads from there to GRCh38
        places, moved = places - moved, -moved
    slot = 2 * (places // _WINDOW) + change
    order = np.lexsort((places, -np.array(shares), slot))
    order = order[(known & (moved != 0))[order]]
    slots, first = np.unique(slot[order], return_index=True)
    best = order[first][np.isin(slots ^ 1, slots)]
    return np.stack([places, moved, change], axis=1)[best[np.argsort(places[best])]]


def write_known_places(sites: Path, chain: Path, x_sites: Path, x_chain: Path, out: Path) -> None:
    """Make the table ``out`` from the two lists, a chromosome after the other, each with the chain that leads from its build to the other."""
    files = {"sites": sites, "chain": chain, "x_sites": x_sites, "x_chain": x_chain}
    arrays = {"sources": np.array(json.dumps({name: {**source, "sha256": file_digest(files[name])} for name, source in SOURCES.items()}))}
    for listed, leads, build in ((sites, chain, "GRCh38"), (x_sites, x_chain, "GRCh37")):
        with gzip.open(listed, "rt") as lines:
            records = (line.rstrip("\n").split("\t") for line in lines if not line.startswith("#"))
            for name, own in itertools.groupby(records, itemgetter(0)):
                chromosome = f"chr{name.removeprefix('chr')}"
                if chromosome in CHROMOSOMES and (chromosome == "chrX") == (listed == x_sites):
                    found, number = _chromosome_s_places(name, own, leads, build), CHROMOSOMES[chromosome]
                    arrays |= {
                        f"chr{number}.steps": np.diff(found[:, 0], prepend=0).astype(np.int32), f"chr{number}.moved": found[:, 1].astype(np.int32), f"chr{number}.change": found[:, 2].astype(np.uint8),
                    }
    with out.open("wb") as handle:
        np.savez_compressed(handle, **arrays)


if __name__ == "__main__":
    write_known_places(*map(Path, sys.argv[1:]))
