"""Which build of the human genome a file's positions are of, told by common SNVs whose places on GRCh37 and on GRCh38 are known.

An SNV of the file at such a place should have the known alleles, in either order and on either strand. Half of the known SNVs change A to G, which is T to C on the other
strand, and half A to C, which is T to G. An SNV of the file is at most one of the two, so one that stands there by chance has the right alleles at most every second time,
whatever the file holds. On the file's own build nearly all of them have.

A build is the file's if most of its SNVs at the known places belong there. If just half of them did and the others stood there by chance, three quarters would have the
right alleles; so more than that have to, by more than chance. A file of a third build has neither, and one with a few variants can't tell.

``python -m sv_pgs.genome_build FOLDER OUT`` makes the table from dbSNP's common variants as UCSC gives them (``SOURCES``), saved in FOLDER as GRCh37.txt.gz and GRCh38.txt.gz.
"""
from __future__ import annotations

import functools
import gzip
import json
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from scipy import stats

from sv_pgs._typing import BoolArray, I64Array, NDArray
from sv_pgs.dosage_store import CHROMOSOMES
from sv_pgs.finished import file_digest

BUILDS = ("GRCh37", "GRCh38")
FILE = Path(__file__).with_name("known_places.npz")
SOURCES = {
    "GRCh37": "https://hgdownload.soe.ucsc.edu/goldenPath/hg19/database/snp151Common.txt.gz",
    "GRCh38": "https://hgdownload.soe.ucsc.edu/goldenPath/hg38/database/snp151Common.txt.gz",
}
"""dbSNP's build 151, of April 2018, the same variants on both builds."""
TERMS = "NCBI places no restrictions on the use or distribution of the data in dbSNP (https://www.ncbi.nlm.nih.gov/home/about/policies/), and UCSC's tables need no license (https://genome.ucsc.edu/license/)"
_CHANGES = {frozenset("AG"): 0, frozenset("CT"): 0, frozenset("AC"): 1, frozenset("GT"): 1}
"""The two kinds of SNV, each on both strands. A to T and C to G are the same on both and tell less."""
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
            ref, alt = alleles[record]
            if len(ref) == len(alt) == 1:
                own[:, record] = True, _CHANGES.get(frozenset((ref.upper(), alt.upper()))) == known[int(positions[record])]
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


_COLUMNS = (
    "bin", "chrom", "chromStart", "chromEnd", "name", "score", "strand", "refNCBI", "refUCSC", "observed", "molType", "class", "valid", "avHet", "avHetSE", "func", "locType", "weight", "exceptions",
    "submitterCount", "submitters", "alleleFreqCount", "alleles", "alleleNs", "alleleFreqs", "bitfields",
)
"""UCSC's, as snp151Common.sql beside each table names them. chromEnd is an SNV's place, counted from 1."""
_ARRAYS = "ILLUMINA"
"""Who submitted the markers of the most common genotyping arrays: a file from an array has more of these than of other SNVs."""
_WINDOW = 100_000
"""Bases of GRCh38 with one SNV of each kind: some 50,000 in all, of which an array with a tenth of them still has dozens on the smallest chromosome, in a table of about 200 kB."""


def _common(path: Path) -> dict[int, tuple[int, int, int, float]]:
    """The chromosome, place, kind of change and minor allele's frequency of each array marker among the SNVs of UCSC's table ``path``, by its number in dbSNP. One with an
    exception, such as several places in the genome or a third allele, is left out."""
    found = {}
    with gzip.open(path, "rt", encoding="utf-8") as lines:
        for line in lines:
            if _ARRAYS not in line:  # most are left out by this alone, which takes no time
                continue
            fields = dict(zip(_COLUMNS, line.rstrip("\n").split("\t"), strict=True))
            number, change = CHROMOSOMES.get(fields["chrom"]), _CHANGES.get(frozenset(fields["alleles"].rstrip(",").split(",")))
            if number is None or change is None or fields["class"] != "single" or fields["exceptions"] or _ARRAYS not in fields["submitters"].split(","):
                continue
            frequencies = [float(value) for value in fields["alleleFreqs"].rstrip(",").split(",")]
            found[int(fields["name"].removeprefix("rs"))] = number, int(fields["chromEnd"]), change, min(frequencies)
    return found


def write_known_places(folder: Path, out: Path) -> None:
    """Make the table ``out`` from the two tables in ``folder``: in each window that has both kinds the most even SNV of each, among those whose place
    differs between the builds."""
    paths = {build: folder / f"{build}.txt.gz" for build in BUILDS}
    older, newer = map(_common, paths.values())
    best: dict[tuple[int, int, int], tuple[float, int, int]] = {}
    for name in sorted(newer.keys() & older.keys()):
        (chromosome, place, change, frequency), (was_on, was, was_change, _frequency) = newer[name], older[name]
        if (chromosome, change) == (was_on, was_change) and place != was:
            window = chromosome, place // _WINDOW, change
            best[window] = max(best.get(window, (0.0, 0, 0)), (frequency, place, was))
    both = {window: found for window, found in best.items() if (*window[:2], 1 - window[2]) in best}
    sources = {build: {"address": SOURCES[build], "sha256": file_digest(path), "terms": TERMS} for build, path in paths.items()}
    arrays = {"sources": np.array(json.dumps(sources))}
    for chromosome in sorted({chromosome for chromosome, _window, _change in both}):
        own = np.array(sorted((place, place - was, change) for (on, _window, change), (_frequency, place, was) in both.items() if on == chromosome), dtype=np.int64)
        arrays |= {
            f"chr{chromosome}.steps": np.diff(own[:, 0], prepend=0).astype(np.int32), f"chr{chromosome}.moved": own[:, 1].astype(np.int32), f"chr{chromosome}.change": own[:, 2].astype(np.uint8),
        }
    with out.open("wb") as handle:
        np.savez_compressed(handle, **arrays)


if __name__ == "__main__":
    write_known_places(Path(sys.argv[1]), Path(sys.argv[2]))
