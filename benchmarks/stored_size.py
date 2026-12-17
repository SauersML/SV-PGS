"""How small a record's codes become without looking at other records and without losing anything.

    python -m benchmarks.stored_size COHORT [--table sizes.tsv]     COHORT is from benchmarks.imputed_people

A record's row is the smallest of these: a list of the people who don't have its most frequent code; 2 bits a person for
the whole genotypes beside a list of the people whose code is none; or a byte a person. A list names a person and a code in
LIST_BYTES. Compared with a byte for everybody and with the entropy of the codes, by frequency, for people imputed from
"dense" and "sparse" typing and for the "called" people of the panel.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numba
import numpy as np

from benchmarks.imputed_people import haplotypes

CODES = 255
WHOLE = (0, 127, 254)
LIST_BYTES = 4
KINDS = np.array([0, 2, 8])
"""Bits a person beside the list."""
SHORT = 0.015
"""Up to this share of the people, multiplying a list is also the quickest on a card."""
FREQUENCIES = (0.0, 1e-3, 5e-3, 1e-2, 5e-2, 0.51)
BLOCK = 2_048
COLUMNS = ("data", "people", "from", "to", "records", "per_megabase", "not_whole", "not_most_frequent", "short", "people_in_a_short_list", "r2_with_truth",
           "bytes_gb", "form_gb", "lists_alone", "bits2", "bits8", "entropy_gb")


@numba.njit(parallel=True, cache=True)
def histograms(codes: np.ndarray) -> np.ndarray:
    counts = np.zeros((codes.shape[0], CODES), np.int64)
    for row in numba.prange(codes.shape[0]):
        for code in codes[row]:
            counts[row, code] += 1
    return counts


@numba.njit(parallel=True, cache=True)
def agreement(codes: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """Each record's squared correlation of codes and true genotypes, NaN where either is constant."""
    out, people = np.full(codes.shape[0], np.nan), codes.shape[1]
    for row in numba.prange(codes.shape[0]):
        x = y = xx = yy = xy = 0
        for person in range(people):
            a, b = np.int64(codes[row, person]), np.int64(truth[row, person])
            x, y, xx, yy, xy = x + a, y + b, xx + a * a, yy + b * b, xy + a * b
        own, spread = float(people * xx - x * x), float(people * yy - y * y)
        if own > 0 and spread > 0:
            out[row] = float(people * xy - x * y) ** 2 / (own * spread)
    return out


def plan(counts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Each record's bytes, its kind, and the people its list names, from how many people have each code."""
    people = counts[0].sum()
    named = np.stack([people - counts.max(axis=1), people - counts[:, WHOLE].sum(axis=1), np.zeros(counts.shape[0], np.int64)])
    sizes = KINDS[:, None] * people / 8 + LIST_BYTES * named
    best = sizes.argmin(axis=0)
    each = np.arange(best.size)
    return sizes[best, each], KINDS[best], named[best, each]


def genotypes(packed: np.ndarray) -> np.ndarray:
    """Alternate alleles [records, people] from haplotypes as packed bits."""
    return haplotypes(packed, 0, 4 * packed.shape[1]).sum(axis=1, dtype=np.uint8)


def case(cohort: Path, name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The codes [records, people] of "dense", "sparse" or "called", the true haplotypes as packed bits and the minor allele
    frequencies. Records that were typed are left out: they hold calls."""
    records = np.load(cohort / "records.npz")
    if name == "called":
        packed, frequency = np.load(cohort / "panel.npy"), records["panel_frequency"]
        codes = genotypes(packed) * np.uint8(127)
    else:
        rows = np.flatnonzero(~records[name])
        packed, frequency = np.load(cohort / "truth.npy", mmap_mode="r")[rows], records["frequency"][rows]
        codes = np.load(cohort / f"codes_{name}.npy", mmap_mode="r")[rows]
    return codes, packed, np.minimum(frequency, 1 - frequency)


def measure(name: str, codes: np.ndarray, packed: np.ndarray, minor: np.ndarray, megabases: float) -> list[str]:
    """One line for all records and one for each class of frequency."""
    rows, people = codes.shape
    found = np.empty((rows, 6))
    for first in range(0, rows, BLOCK):
        block = slice(first, first + BLOCK)
        counts = histograms(codes[block])
        size, kind, _named = plan(counts)
        share = counts / people
        entropy = -(share * np.log2(share, out=np.zeros(share.shape), where=share > 0)).sum(axis=1)
        found[block] = np.column_stack([size, kind, 1 - share[:, WHOLE].sum(axis=1), 1 - share.max(axis=1), entropy, agreement(codes[block], genotypes(packed[block]))])
    size, kind, broken, away, entropy, r2 = found.T
    lines = []
    for low, high in ((FREQUENCIES[0], FREQUENCIES[-1]), *zip(FREQUENCIES, FREQUENCIES[1:])):
        chosen = (away > 0) & (minor >= low) & (minor < high)
        if not chosen.any():
            continue
        short = chosen & (away <= SHORT)
        kinds = "\t".join(f"{np.mean(kind[chosen] == bits):.3f}" for bits in KINDS)
        lines.append(f"{name}\t{people}\t{low}\t{high}\t{chosen.sum()}\t{chosen.sum() / megabases:.0f}\t{broken[chosen].mean():.4f}\t{away[chosen].mean():.4f}\t"
                     f"{short.sum() / chosen.sum():.3f}\t{people * away[short].mean() if short.any() else 0:.0f}\t{np.nanmean(r2[chosen]):.4f}\t"
                     f"{people / 1e3:.1f}\t{size[chosen].mean() / 1e3:.2f}\t{kinds}\t{people / 8e3 * entropy[chosen].mean():.2f}")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("cohort", type=Path)
    parser.add_argument("--table", type=Path, default=Path("sizes.tsv"))
    args = parser.parse_args()
    megabases = np.ptp(np.load(args.cohort / "records.npz")["position"]) / 1e6
    lines = ["\t".join(COLUMNS)]
    for name in ("dense", "sparse", "called"):
        lines += measure(name, *case(args.cohort, name), megabases)
    args.table.write_text("\n".join(lines) + "\n")
    print(*lines, sep="\n")


if __name__ == "__main__":
    main()
