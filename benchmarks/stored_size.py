"""How small a record's dosages become without looking at other records, and what that loses.

    python -m benchmarks.stored_size COHORT [--table sizes.tsv]     COHORT is from benchmarks.imputed_people

Each record gets a table of values, and each person the place of theirs in it. A value is the mean of the dosages it
stands for, so the record's mean stays exact and what is lost is the variance within the values. For a stated share of
the record's variance, the smallest of these is taken: 2, 4 or 8 bits for everybody, or a list of
the people who don't have the most frequent value, LIST_BYTES each. Compared with a byte for everybody, with the entropy of
the values, and with their entropy given the best of the NEIGHBOURS records before.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numba
import numpy as np

from benchmarks.imputed_people import haplotypes

CODES = 255
LOSSES = np.array([0.0, 1e-4, 1e-3, 1e-2])
SHOWN = 2
"""The loss at which neighbours are compared."""
LISTED_LEVELS = 15
LIST_BYTES = 4.0
"""A person's number and value in a list, in 32 bits."""
NEIGHBOURS = 32
FREQUENCIES = (0.0, 1e-3, 5e-3, 1e-2, 5e-2, 0.51)
BLOCK = 2_048


@numba.njit(parallel=True, cache=True)
def histograms(codes: np.ndarray) -> np.ndarray:
    counts = np.zeros((codes.shape[0], CODES), np.int64)
    for row in numba.prange(codes.shape[0]):
        for code in codes[row]:
            counts[row, code] += 1
    return counts


@numba.njit(cache=True)
def _within(sums: np.ndarray, first: int, last: int) -> float:
    """The squares around their mean of the codes first to last - 1, from running sums of 1, code and code squared."""
    people = sums[0, last] - sums[0, first]
    if people == 0:
        return 0.0
    total = sums[1, last] - sums[1, first]
    return max(0.0, sums[2, last] - sums[2, first] - total * total / people)


@numba.njit(cache=True)
def _fewest_squares(sums: np.ndarray, most: int) -> tuple[np.ndarray, np.ndarray]:
    """[k, i]: the least squares within k values that cover the codes from i on, and where the first of them ends."""
    left, ends = np.full((most + 1, CODES + 1), np.inf), np.full((most + 1, CODES + 1), CODES)
    left[:, CODES] = 0.0
    spans = np.empty((CODES, 4), np.int64)
    for k in range(1, most + 1):
        # the first value of the codes from i on ends no earlier than that of the codes from i - 1 on: solved from the middle outwards
        spans[0, 0], spans[0, 1], spans[0, 2], spans[0, 3], waiting = 0, CODES - 1, 1, CODES, 1
        while waiting:
            waiting -= 1
            low, high, soonest, latest = spans[waiting, 0], spans[waiting, 1], spans[waiting, 2], spans[waiting, 3]
            i = (low + high) // 2
            for j in range(max(i + 1, soonest), latest + 1):
                value = _within(sums, i, j) + left[k - 1, j]
                if value < left[k, i]:
                    left[k, i], ends[k, i] = value, j
            if i > low:
                spans[waiting, 0], spans[waiting, 1], spans[waiting, 2], spans[waiting, 3] = low, i - 1, soonest, ends[k, i]
                waiting += 1
            if i < high:
                spans[waiting, 0], spans[waiting, 1], spans[waiting, 2], spans[waiting, 3] = i + 1, high, ends[k, i], latest
                waiting += 1
    return left, ends


@numba.njit(cache=True)
def _plan(count: np.ndarray, loss: float, levels: np.ndarray) -> tuple[float, int, float, float, float]:
    """Bytes, kind (0 a list, else bits), share of variance lost, entropy in bits and people a list names; ``levels`` gets each code's value's place."""
    people, turned = count.sum(), count[CODES - 1] > count[0]
    if turned:
        count = count[::-1].copy()
    sums = np.zeros((3, CODES + 1))
    for code in range(CODES):
        for power in range(3):
            sums[power, code + 1] = sums[power, code] + count[code] * float(code) ** power
    whole = _within(sums, 0, CODES)
    distinct = np.count_nonzero(count)
    edges = np.empty(CODES + 1, np.int64)
    if loss == 0.0 or distinct <= 4:
        found, listed = distinct, people - count[0]
        filled = np.flatnonzero(count)
        edges[0] = 0
        edges[1:found] = filled[1:]
        edges[found] = CODES
        bits = 2 if found <= 4 else (4 if found <= 16 else 8)
        dense, lists = people * bits / 8 + 4 * 2**bits, LIST_BYTES * listed + 4 * found
        kind = 0 if lists < dense else bits
    else:
        left, ends = _fewest_squares(sums, 16)
        budget = loss * whole
        bits = 2 if left[4, 0] <= budget else (4 if left[16, 0] <= budget else 8)
        background = 0
        for end in range(1, CODES + 1):
            if _within(sums, 0, end) + left[LISTED_LEVELS, end] <= budget:
                background = end
        listed = people - sums[0, background]
        dense, lists = people * bits / 8 + 4 * 2**bits, LIST_BYTES * listed + 4 * (LISTED_LEVELS + 1) if background else np.inf
        kind = 0 if lists < dense else bits
        if kind == 8:
            found = CODES
            edges[:] = np.arange(CODES + 1)
        else:
            at, k, found = (background, LISTED_LEVELS, 1) if kind == 0 else (0, 2**bits, 0)
            edges[0], edges[1] = 0, background
            while at < CODES:
                at, k, found = ends[k, at], k - 1, found + 1
                edges[found] = at
    lost, entropy = 0.0, 0.0
    for level in range(found):
        lost += _within(sums, edges[level], edges[level + 1])
        share = (sums[0, edges[level + 1]] - sums[0, edges[level]]) / people
        if share > 0:
            entropy -= share * np.log2(share)
        for code in range(edges[level], edges[level + 1]):
            levels[CODES - 1 - code if turned else code] = level
    return min(dense, lists), kind, lost / whole if whole > 0 else 0.0, entropy, float(listed)


@numba.njit(parallel=True, cache=True)
def plans(counts: np.ndarray, levels: np.ndarray, losses: np.ndarray) -> np.ndarray:
    """For every record and loss: bytes, kind, share lost, entropy, people listed."""
    out = np.empty((counts.shape[0], losses.size, 5))
    for row in numba.prange(counts.shape[0]):
        for at in range(losses.size):
            size, kind, lost, entropy, listed = _plan(counts[row], losses[at], levels[row, at])
            out[row, at, 0], out[row, at, 1], out[row, at, 2], out[row, at, 3], out[row, at, 4] = size, kind, lost, entropy, listed
    return out


@numba.njit(parallel=True, cache=True)
def agreement(codes: np.ndarray, truth: np.ndarray, counts: np.ndarray, levels: np.ndarray) -> np.ndarray:
    """[records, 1 + losses]: the squared correlation with the true genotypes, of the codes and of the values that stand for them."""
    out = np.zeros((codes.shape[0], 1 + LOSSES.size))
    for row in numba.prange(codes.shape[0]):
        true, people = np.zeros(CODES), codes.shape[1]
        total = squares = 0.0
        for person in range(people):
            genotype = truth[row, person]
            true[codes[row, person]] += genotype
            total += genotype
            squares += genotype * genotype
        spread = squares - total * total / people
        for at in range(1 + LOSSES.size):
            level = np.arange(CODES) if at == 0 else levels[row, at - 1].astype(np.int64)
            many, sums, trues = np.zeros(CODES), np.zeros(CODES), np.zeros(CODES)
            for code in range(CODES):
                many[level[code]] += counts[row, code]
                sums[level[code]] += counts[row, code] * float(code)
                trues[level[code]] += true[code]
            mean, own, both = sums.sum() / people, 0.0, 0.0
            for value in range(CODES):
                if many[value] > 0:
                    own += many[value] * (sums[value] / many[value] - mean) ** 2
                    both += (sums[value] / many[value] - mean) * trues[value]
            out[row, at] = both * both / (own * spread) if own > 0 and spread > 0 else np.nan
    return out


@numba.njit(parallel=True, cache=True)
def given_neighbours(places: np.ndarray, entropy: np.ndarray) -> np.ndarray:
    """The least entropy of each record's values given one of the NEIGHBOURS records before it; ``places`` holds at most 16 values."""
    out, people = entropy.copy(), places.shape[1]
    for row in numba.prange(places.shape[0]):
        for other in range(max(0, row - NEIGHBOURS), row):
            pairs, apart = np.zeros((16, 16)), 0.0
            for person in range(people):
                pairs[places[other, person], places[row, person]] += 1
            for before in range(16):
                together = pairs[before].sum()
                for value in range(16):
                    if pairs[before, value] > 0:
                        apart -= pairs[before, value] / people * np.log2(pairs[before, value] / together)
            out[row] = min(out[row], apart)
    return out


@numba.njit(parallel=True, cache=True)
def _placed(codes: np.ndarray, levels: np.ndarray) -> np.ndarray:
    out = np.empty(codes.shape, np.uint8)
    for row in numba.prange(codes.shape[0]):
        for person in range(codes.shape[1]):
            out[row, person] = min(15, levels[row, codes[row, person]])
    return out


def measure(name: str, codes: np.ndarray, truth: np.ndarray, minor: np.ndarray, megabases: float, sink) -> None:
    """Print one line per frequency class. ``truth`` gives a block of true genotypes for rows."""
    rows, people = codes.shape
    found, close, near, kept = np.empty((rows, LOSSES.size, 5)), np.empty((rows, 1 + LOSSES.size)), np.empty(rows), np.empty(rows, bool)
    exact = np.empty(rows)
    for first in range(0, rows, BLOCK):
        part = np.ascontiguousarray(codes[first : first + BLOCK])
        counts, levels = histograms(part), np.zeros((part.shape[0], LOSSES.size, 256), np.uint8)
        block = slice(first, first + part.shape[0])
        found[block] = plans(counts, levels, LOSSES)
        close[block] = agreement(part, truth(first, first + part.shape[0]), counts, levels)
        near[block] = given_neighbours(_placed(part, levels[:, SHOWN]), found[block, SHOWN, 3])
        kept[block] = counts.max(axis=1) < people
        exact[block] = 1 - counts[:, [0, 127, 254]].sum(axis=1) / people
    gigabytes = people / 8e3  # per million records, of one bit for everybody
    for low, high in zip(FREQUENCIES, FREQUENCIES[1:]):
        chosen = kept & (minor >= low) & (minor < high)
        if not chosen.any():
            continue
        head = f"{name}\t{people}\t{low}\t{high}\t{chosen.sum()}\t{chosen.sum() / megabases:.0f}\t{exact[chosen].mean():.4f}\t{np.nanmean(close[chosen, 0]):.4f}\t{8 * gigabytes:.1f}"
        for at, loss in enumerate(LOSSES):
            size, kind, lost, entropy, listed = found[chosen, at].T
            kinds = "\t".join(f"{np.mean(kind == bits):.3f}" for bits in (0, 2, 4, 8))
            neighbours = f"{gigabytes * near[chosen].mean():.2f}" if at == SHOWN else ""
            line = f"{head}\t{loss}\t{size.mean() / 1e3:.2f}\t{kinds}\t{gigabytes * entropy.mean():.2f}\t{neighbours}\t{listed[kind == 0].mean() / people if np.any(kind == 0) else 0:.4f}\t{lost.mean():.1e}\t{np.nanmean(close[chosen, 1 + at] - close[chosen, 0]):.1e}"
            print(line, file=sink, flush=True)
            print(line, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("cohort", type=Path)
    parser.add_argument("--table", type=Path, default=Path("sizes.tsv"))
    args = parser.parse_args()
    records = np.load(args.cohort / "records.npz")
    megabases, truth, panel = np.ptp(records["position"]) / 1e6, np.load(args.cohort / "truth.npy", mmap_mode="r"), np.load(args.cohort / "panel.npy", mmap_mode="r")
    columns = ("data", "people", "from", "to", "records", "per_megabase", "not_whole", "r2_with_truth", "bytes_gb", "loss_allowed", "form_gb", "lists", "bits2", "bits4", "bits8",
               "entropy_gb", "entropy_given_neighbour_gb", "people_in_a_list", "variance_lost", "r2_change")
    with open(args.table, "w") as sink:
        print("\t".join(columns), file=sink)
        print("\t".join(columns), flush=True)
        for density in ("dense", "sparse"):
            untyped = np.flatnonzero(~records[density])
            codes = np.load(args.cohort / f"codes_{density}.npy", mmap_mode="r")
            minor = np.minimum(records["frequency"], 1 - records["frequency"])[untyped]
            measure(f"imputed, {density}", _Rows(codes, untyped), lambda first, last: haplotypes(truth[untyped[first:last]], 0, codes.shape[1]).sum(axis=1, dtype=np.uint8),
                    minor, megabases, sink)
        genotypes = haplotypes(panel, 0, 4 * panel.shape[1]).sum(axis=1, dtype=np.uint8)
        minor = np.minimum(records["panel_frequency"], 1 - records["panel_frequency"])
        measure("called", genotypes * np.uint8(127), lambda first, last: genotypes[first:last], minor, megabases, sink)


class _Rows:
    """Some rows of a memory map, read when a slice of them is asked for."""

    def __init__(self, codes: np.ndarray, rows: np.ndarray) -> None:
        self.codes, self.rows, self.shape = codes, rows, (rows.size, codes.shape[1])

    def __getitem__(self, block: slice) -> np.ndarray:
        return self.codes[self.rows[block]]


if __name__ == "__main__":
    main()
