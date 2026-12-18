"""Which build of the human genome a file's positions are of, told by common SNVs whose places on GRCh37 and on GRCh38 are known.

An SNV of the file at such a place should have the known alleles, in either order and on either strand. Half of the known SNVs change A to G, which is T to C on the other
strand, and half A to C, which is T to G. An SNV of the file is at most one of the two, so one that stands there by chance has the right alleles at most every second time,
whatever the file holds. On the file's own build nearly all of them have.

A build is the file's if most of its SNVs at the known places belong there. If just half of them did and the others stood there by chance, three quarters would have the
right alleles; so more than that have to, by more than chance. A file of a third build has neither, and one with a few variants can't tell.

``python -m sv_pgs.genome_build OUT PROCESSES CHAIN PANEL...`` makes the table OUT from the 1000 Genomes' panel, a file for each chromosome, and Ensembl's chain from GRCh38 to GRCh37 (``SOURCES``).
"""
from __future__ import annotations

import functools
import gzip
import json
import multiprocessing
import sys
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from pathlib import Path

import numpy as np
from scipy import stats

from sv_pgs._typing import BoolArray, I64Array, NDArray
from sv_pgs.dosage_store import CHROMOSOMES
from sv_pgs.finished import file_digest

BUILDS = ("GRCh37", "GRCh38")
FILE = Path(__file__).with_name("known_places.npz")
SOURCES = {
    "panel": {
        "address": "https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/data_collections/1000G_2504_high_coverage/working/20220422_3202_phased_SNV_INDEL_SV/",
        "terms": "These data were generated at the New York Genome Center with funds provided by NHGRI Grants 3UM1HG008901-03S1 and 3UM1HG008901-04S2. Byrska-Bishop et al., Cell 2022, "
        "https://doi.org/10.1016/j.cell.2022.08.004",
    },
    "chain": {
        "address": "https://ftp.ensembl.org/pub/assembly_mapping/homo_sapiens/GRCh38_to_GRCh37.chain.gz",
        "terms": "Ensembl imposes no restrictions on access to, or use of, the data provided (https://www.ensembl.org/info/about/legal/disclaimer.html)",
    },
}
"""The frequencies of SNVs in 3,202 people from all over the world with their places on GRCh38, and what each stretch of GRCh38 is on GRCh37."""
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


def _moved(chain: Path, chromosome: str, places: I64Array) -> tuple[I64Array, BoolArray]:
    """How far to the left each of a chromosome's ``places`` on GRCh38 lies on GRCh37, and whether it is known: whether just one stretch of the ``chain`` leads from it to the same strand of the same
    chromosome. A chain's first line says where it begins, and each line below how long a stretch without gaps is and how many bases follow on either build before the next."""
    first, last, shift = list[int](), list[int](), list[int]()
    newer = older = 0
    ours = False
    with gzip.open(chain, "rt") as lines:
        for fields in map(str.split, lines):
            if fields[:1] == ["chain"]:
                _word, _score, name, _size, strand, start, _end, was_name, _was_size, was_strand, was_start, *_rest = fields
                ours = name.removeprefix("chr") == was_name.removeprefix("chr") == chromosome.removeprefix("chr") and strand == was_strand
                newer, older = int(start), int(was_start)
            elif ours and fields:
                length, *gaps = map(int, fields)
                first.append(newer + 1)  # a chain counts from 0
                last.append(newer + length)
                shift.append(newer - older)
                newer, older = (at + length + gap for at, gap in zip((newer, older), gaps or (0, 0)))
    begun, ended = np.argsort(first), np.argsort(last)
    before, after = np.searchsorted(np.array(first)[begun], places, side="right"), np.searchsorted(np.array(last)[ended], places)
    begun_shifts, ended_shifts = (np.concatenate(([0], np.cumsum(np.array(shift, dtype=np.int64)[order]))) for order in (begun, ended))
    return begun_shifts[before] - ended_shifts[after], before - after == 1  # where one stretch has begun and not ended, the difference is its own


def _chromosome_s_places(panel: Path, chain: Path) -> tuple[str, I64Array]:
    """The chromosome of a file of the ``panel``, and [SNVs, (place, how far it has moved, kind of change)]: in each window that has both kinds the most even SNV of each, among those that have moved."""
    from cyvcf2 import VCF

    rows, name = [], ""
    for record in VCF(str(panel), samples=[]):
        change = _CHANGES.get(frozenset((record.REF, *record.ALT)))
        if change is not None:
            name = record.CHROM
            rows.append((record.POS, change, record.INFO["AF"]))
    table = np.array(rows, dtype=np.float64).reshape(-1, 3)
    places, change, rarer = table[:, 0].astype(np.int64), table[:, 1].astype(np.int64), np.minimum(table[:, 2], 1.0 - table[:, 2])
    moved, known = _moved(chain, name, places)
    slot = 2 * (places // _WINDOW) + change
    order = np.lexsort((places, -rarer, slot))
    order = order[(known & (moved != 0))[order]]
    slots, at = np.unique(slot[order], return_index=True)
    best = order[at][np.isin(slots ^ 1, slots)]
    return name, np.stack([places, moved, change], axis=1)[best[np.argsort(places[best])]]


def write_known_places(panels: Sequence[Path], chain: Path, out: Path, processes: int) -> None:
    """Make the table ``out`` from the ``panels``, one for each chromosome, and the ``chain``."""
    with ProcessPoolExecutor(processes, multiprocessing.get_context("spawn")) as pool:
        found, sums = pool.map(_chromosome_s_places, panels, repeat(chain)), pool.map(file_digest, (*panels, chain))
        places, (*panel_sums, chain_sum) = dict(found), sums
    files = {"panel": dict(zip((panel.name for panel in panels), panel_sums)), "chain": {chain.name: chain_sum}}
    arrays = {"sources": np.array(json.dumps({name: {**source, "sha256": files[name]} for name, source in SOURCES.items()}))}
    for name, own in sorted(places.items(), key=lambda item: CHROMOSOMES[item[0]]):
        number = CHROMOSOMES[name]
        arrays |= {f"chr{number}.steps": np.diff(own[:, 0], prepend=0).astype(np.int32), f"chr{number}.moved": own[:, 1].astype(np.int32), f"chr{number}.change": own[:, 2].astype(np.uint8)}
    with out.open("wb") as handle:
        np.savez_compressed(handle, **arrays)


if __name__ == "__main__":
    write_known_places([Path(name) for name in sys.argv[4:]], Path(sys.argv[3]), Path(sys.argv[1]), int(sys.argv[2]))
