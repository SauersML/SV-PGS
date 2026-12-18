"""How many small variants that take a working copy of a gene would reach a fit if they had the limit of SVs, a frequency of .0001, and not that of small variants, .01.

    python -m benchmarks.gene_breaking chr21 chr22 --out gene_breaking.tsv

It counts them on the chromosomes it is given among gnomAD's 730,000 exomes (v4.1), as UCSC gives them, and takes only those that pass gnomAD's filters. What takes a copy is what the annotation ``gene_change`` calls so.
The other chromosomes get the counted ones' number for each coding base times their own coding bases. A chromosome is up to 1 GB to load, and its source is slow, so two small ones were counted.
"""
from __future__ import annotations

import argparse
import csv
import struct
import subprocess
import time
import zlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import NamedTuple

from sv_pgs.gene_changes import Variant, gene_table
from sv_pgs.known_genes import CHROMOSOMES, FILE, read_known_genes

# Without TLS, as in benchmarks/fetch.py: the blocks are packed, so a wrong byte ends the run.
EXOMES = "http://hgdownload.soe.ucsc.edu/gbdb/hg38/gnomAD/v4.1/exomes/exomes.bb"
LEAST, MOST = 0.0001, 0.01
"""The limits on frequency for SVs and for small variants."""
LONGEST, SMALL, AT_ONCE, WORKERS = 1_000, 50, 24_000_000, 4
WAYS = "by the frequency in everybody", "by that in the group with the highest"
STOPS = "of them one letter that makes a stop, "
COLUMNS = ("chromosome", "genes", "coding bases", "how", *(f"{kind}{way}" for way in WAYS for kind in ("", STOPS)))


class Found(NamedTuple):
    chromosome: int
    start: int
    ref: str
    alt: str
    frequencies: tuple[float, float]


def load(first: int, count: int) -> bytes:
    """``count`` bytes of the file from ``first`` on."""
    for again in range(12):
        found = subprocess.run(["curl", "-sS", "--fail", "-m", "600", "--speed-limit", "2000", "--speed-time", "60", "-r", f"{first}-{first + count - 1}", EXOMES], capture_output=True)
        if found.returncode == 0 and len(found.stdout) == count:
            return found.stdout
        time.sleep(15 * (again + 1))
    raise SystemExit(f"{EXOMES}, byte {first}: {len(found.stdout)} of {count} bytes. {found.stderr.decode()[-300:]}")


def contents() -> tuple[dict[int, str], list[tuple[int, int, int, int]]]:
    """The chromosomes' names, and (first chromosome, last, offset, size) of every packed block, in the file's order."""
    head = struct.unpack("<IHHQQQHHQQIQ", load(0, 64))
    names_at, index = head[3], head[5]
    names = load(names_at, 4096)
    key = struct.unpack("<IIIIQQ", names[:32])[2]
    chromosomes = {}
    for item in range(struct.unpack("<BBH", names[32:36])[2]):
        at = 36 + item * (key + 8)
        chromosomes[struct.unpack("<I", names[at + key : at + key + 4])[0]] = names[at : at + key].rstrip(b"\0").decode()
    zoomed = struct.unpack("<IIQQ", load(64, 24))[2]
    tree, blocks = load(index, zoomed - index if zoomed > index else 40_000_000), []

    def node(at: int) -> None:
        leaf, _, count = struct.unpack_from("<BBH", tree, at)
        for item in range(count):
            if leaf:
                first, _start, last, _end, offset, size = struct.unpack_from("<IIIIQQ", tree, at + 4 + 32 * item)
                blocks.append((first, last, offset, size))
            else:
                node(struct.unpack_from("<Q", tree, at + 4 + 24 * item + 16)[0] - index)

    node(48)
    return chromosomes, sorted(blocks, key=lambda block: block[2])


def number(field: bytes) -> float:
    try:
        return float(field)
    except ValueError:
        return 0.0


def between(frequency: float) -> bool:
    return LEAST <= frequency < MOST


def read(blocks: list[tuple[int, int]]) -> list[Found]:
    """The small variants of neighbouring blocks (offset, size) that pass the filters and lie between the limits by one of the two frequencies."""
    first, found = blocks[0][0], []
    raw = load(first, sum(blocks[-1]) - first)
    for offset, size in blocks:
        text, at = zlib.decompress(raw[offset - first : offset - first + size]), 0
        while at < len(text):
            chromosome = struct.unpack_from("<I", text, at)[0]
            stop = text.index(b"\0", at + 12)
            fields, at = text[at + 12 : stop].split(b"\t"), stop + 1
            ref, alt, everybody, highest = fields[6].decode(), fields[7].decode(), number(fields[11]), number(fields[23])
            frequencies = min(everybody, 1.0 - everybody), highest
            if fields[8] in (b"PASS", b"") and any(map(between, frequencies)) and abs(len(ref) - len(alt)) < SMALL and len(ref) < LONGEST:
                found.append(Found(chromosome, int(fields[18]) - 1, ref, alt, frequencies))
    return found


def breaking(chromosome: str, found: list[Found]) -> Counter[str]:
    """How many of a chromosome's variants take a working copy of a gene, by each frequency, and how many of those are one letter that makes a stop."""
    near = read_known_genes(FILE, chromosome)
    parts = [(int(start), int(end)) for start, end in near.bases.parts]
    for one in found[:: max(len(found) // 1_000, 1)]:
        if len(one.ref) == 1 and any(start <= one.start < end for start, end in parts) and near.bases[one.start] != one.ref:
            raise SystemExit(f"{chromosome}:{one.start + 1} isn't {one.ref} in the genome")
    lost: dict[int, bool] = {}
    for line in gene_table(near.genes, [Variant(one.start, one.start + len(one.ref), "", one.ref, one.alt) for one in found], near.bases):
        if line.copies == -1:
            lost[line.variant] = lost.get(line.variant, False) or line.change == "stop"
    counts: Counter[str] = Counter()
    for variant, stop in lost.items():
        for way, frequency in zip(WAYS, found[variant].frequencies, strict=True):
            counts[way] += between(frequency)
            counts[STOPS + way] += between(frequency) and stop
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("chromosomes", nargs="+", choices=CHROMOSOMES)
    parser.add_argument("--out", type=Path, required=True)
    given = parser.parse_args()
    names, blocks = contents()
    pieces: list[list[tuple[int, int]]] = []
    for first, last, offset, size in blocks:
        if {names[first], names[last]} & set(given.chromosomes):
            if not pieces or offset != sum(pieces[-1][-1]) or offset - pieces[-1][0][0] > AT_ONCE:
                pieces.append([])
            pieces[-1].append((offset, size))
    with ProcessPoolExecutor(WORKERS) as pool:
        found = [one for part in pool.map(read, pieces) for one in part]
        lists = [[one for one in found if names[one.chromosome] == chromosome] for chromosome in given.chromosomes]
        counted = dict(zip(given.chromosomes, pool.map(breaking, given.chromosomes, lists), strict=True))
    size = {}
    for chromosome in CHROMOSOMES:
        near = read_known_genes(FILE, chromosome)
        size[chromosome] = len(near.genes), sum(int(end) - int(start) for start, end in near.bases.parts)
    bases = sum(size[chromosome][1] for chromosome in counted)
    each = {column: sum(counts[column] for counts in counted.values()) / bases for column in COLUMNS[4:]}
    rows = [
        [chromosome, *size[chromosome], *(("counted", *(counted[chromosome][column] for column in each)) if chromosome in counted else ("worked out", *(round(rate * size[chromosome][1]) for rate in each.values())))]
        for chromosome in CHROMOSOMES
    ]
    genes, coding = (sum(size[chromosome][part] for chromosome in CHROMOSOMES if chromosome != "chrX") for part in (0, 1))
    rows.append(["1 to 22", genes, coding, "worked out", *(round(rate * coding) for rate in each.values())])
    with open(given.out, "w", encoding="utf-8", newline="") as sink:
        csv.writer(sink, delimiter="\t", lineterminator="\n").writerows([COLUMNS, *rows])


if __name__ == "__main__":
    main()
