"""Which structural variants (SVs) of a call set never reach a fit, and which does a model find again in another call set? From public call sets.

    curl -sSL ADDRESS | gzip -dc | python -m benchmarks.sv_sites slim LIST.tsv      a VCF of SVs, its first eight columns and only the INFO that is used here
    python -m benchmarks.sv_sites dropped LIST.tsv                                  what the biobank pipeline's reader does with every record
    python -m benchmarks.sv_sites matched OWN.tsv OTHER.tsv                         a model of the people of OWN, scored in the people of OTHER
    python -m benchmarks.sv_sites real LONG.vcf.gz LIST.tsv                         what LIST has where long reads found an SV: a record that is kept, one that fails its filters, or none; and which of its records they found

The rules are the package's own: ``gatksv_source`` says which records are kept, ``other_records`` which are the same, and ``sv_pairs`` which may be one event called with other ends.

``worth`` is a record's part of the expected genetic variance if every SV acts alike: Var(G)^(1 + s) with the power s = -.5 per allele that the package starts from
(``effect_law.FREQUENCY_SLOPE``), G being the number of ALT alleles or of copies. A record that fails its call set's filters counts here as if its calls were right, so its part is an upper bound."""
from __future__ import annotations

import argparse
import gzip
import sys
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any, NamedTuple

import numpy as np

from all_of_us.gatksv_source import COPY_NUMBER_FILTER, GatksvSource
from all_of_us.sv_pairs import MAXIMUM_BREAKPOINT_DISTANCE, MINIMUM_RECIPROCAL_OVERLAP, MINIMUM_SIZE_RATIO
from sv_pgs import other_records
from sv_pgs.code_arrays import MAXIMUM_CODE
from sv_pgs.effect_law import FREQUENCY_SLOPE

USED = ("END", "SVLEN", "SVTYPE", "AF", "CN_STATUS", "CN_NUMBER", "CN_FREQ")
BORDERS, BINS = (0.001, 0.01, 0.05), ("under 0.1%", "0.1 to 1%", "1 to 5%", "over 5%")


class Site(NamedTuple):
    fields: list[str]
    """The eight columns of a VCF."""
    info: dict[str, str]
    kind: str
    copy_number: bool
    variance: float
    """Of its genotype: 2 p (1 - p), or that of the number of copies."""
    most_copies: int

    @property
    def frequency_bin(self) -> str:
        """By the frequency of the rarer allele that has this variance."""
        rarer = 0.5 * (1.0 - np.sqrt(max(1.0 - 2.0 * self.variance, 0.0)))
        return BINS[int(np.searchsorted(BORDERS, rarer, side="right"))]

    @property
    def worth(self) -> float:
        return self.variance ** (1.0 + FREQUENCY_SLOPE[0]) if self.variance > 0.0 else 0.0


def slim(out: Path) -> None:
    with open(out, "w", encoding="utf-8") as sink:
        for line in sys.stdin:
            if line.startswith("#"):
                continue
            *place, info = line.split("\t", 8)[:8]
            kept = [entry for entry in info.rstrip("\n").split(";") if entry.partition("=")[0] in USED]
            print(*place, ";".join(kept) or ".", sep="\t", file=sink)


def sites(path: Path) -> Iterator[Site]:
    with open(path, encoding="utf-8") as lines:
        for line in lines:
            fields = line.rstrip("\n").split("\t")
            info = dict(entry.partition("=")[::2] for entry in fields[7].split(";"))
            kind = info.get("SVTYPE", "")
            copy_number, most = kind == "CNV" or COPY_NUMBER_FILTER in fields[6].split(";"), 2
            shares = info.get("CN_FREQ")
            if copy_number and shares not in (None, "."):
                share = np.array([float(value) for value in shares.split(",")])
                status = info.get("CN_STATUS")
                copies = np.arange(share.size) if status in (None, ".") else np.array([float(value) for value in status.split(",")])
                share, most = share / max(share.sum(), 1e-300), int(copies[share > 0.0].max(initial=0))
                variance = float(share @ np.square(copies) - np.square(share @ copies))
            else:
                frequency = min(sum(float(value) for value in info.get("AF", "0").split(",") if value not in ("", ".")), 1.0)
                variance = 2.0 * frequency * (1.0 - frequency)
            yield Site(fields, info, kind, copy_number, variance, most)


def fate(site: Site) -> str:
    """Why the record isn't in a fit, or "kept"."""
    if not site.fields[0].removeprefix("chr").isdigit():
        return "on X or Y"
    record: Any = SimpleNamespace(ALT=site.fields[4].split(","), INFO=site.info)
    reason = GatksvSource._skip_reason(record, site.kind, tuple(site.fields[6].split(";")), site.copy_number)
    if reason is None:
        return "kept" if site.most_copies <= MAXIMUM_CODE else f"more than {MAXIMUM_CODE} copies"
    return "fails a filter" if reason.startswith("FILTER") else reason.replace("multi-allelic", "several alleles:")


def dropped(path: Path) -> None:
    found: dict[tuple[str, str, str], list[float]] = defaultdict(lambda: [0, 0.0])
    filters: dict[str, list[float]] = defaultdict(lambda: [0, 0.0])
    for site in sites(path):
        why = fate(site)
        for sums in (found[why, site.kind, site.frequency_bin], *([filters[site.fields[6]]] if why == "fails a filter" else [])):
            sums[0] += 1
            sums[1] += site.worth
    total = sum(worth for _count, worth in found.values())
    print("DROPPED", "fate", "type", "frequency", "records", "worth", sep="\t")
    for (why, kind, frequency), (count, worth) in sorted(found.items()):
        print("DROPPED", why, kind, frequency, count, f"{worth / total:.6f}", sep="\t")
    for name, (count, worth) in sorted(filters.items(), key=lambda entry: -entry[1][1])[:20]:
        print("FILTER", name, count, f"{worth / total:.6f}", sep="\t")


def beside(own: list[Site], other: list[Site]) -> np.ndarray:
    """How many of the ``other`` may be the same event as each of ``own``, by the rules of ``sv_pairs``: the same kind, sizes within a factor of two, and half of the longer one shared or, for an
    insertion, a place within 100 bases. Two that share half of the longer one start no further apart than either's length, so nothing beyond that is looked at."""
    (starts, ends, sizes, kinds), (their_starts, their_ends, their_sizes, their_kinds) = events(own), events(other)
    order, found = np.argsort(their_starts, kind="stable"), np.zeros(len(own), dtype=np.int64)
    their_starts, their_ends, their_sizes, their_kinds = (values[order] for values in (their_starts, their_ends, their_sizes, their_kinds))
    points = kinds == "INS"
    reach = np.where(points, MAXIMUM_BREAKPOINT_DISTANCE, sizes)
    first, last = np.searchsorted(their_starts, starts - reach, side="left"), np.searchsorted(their_starts, starts + reach, side="right")
    for row in range(len(own)):
        near = slice(first[row], last[row])
        size, length = their_sizes[near], their_ends[near] - their_starts[near]
        fits = (their_kinds[near] == kinds[row]) & (np.minimum(size, sizes[row]) >= MINIMUM_SIZE_RATIO * np.maximum(size, sizes[row]))
        if not points[row]:
            shared = np.minimum(their_ends[near], ends[row]) - np.maximum(their_starts[near], starts[row])
            fits &= shared >= MINIMUM_RECIPROCAL_OVERLAP * np.maximum(length, ends[row] - starts[row])
        found[row] = np.count_nonzero(fits)
    return found


def events(own: list[Site]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Where each record starts and ends, its size and its kind; an insertion is a point."""
    starts = np.array([int(site.fields[1]) for site in own], dtype=np.int64)
    ends = np.array([int(site.info.get("END", site.fields[1])) for site in own], dtype=np.int64)
    kinds = np.array([site.kind for site in own], dtype="U8")
    said = [site.info.get("SVLEN", "").split(",")[0].lstrip("-") for site in own]
    lengths = np.array([int(length) if length.isdigit() else 0 for length in said], dtype=np.int64)
    ends = np.where(kinds == "INS", starts + 1, np.maximum(ends, starts + 1))
    return starts, ends, np.maximum(np.where(kinds == "INS", lengths, ends - starts), 1), kinds


def matched(own: Path, other: Path) -> None:
    held: list[dict[str, list[Site]]] = [defaultdict(list), defaultdict(list)]
    for chosen, path in zip(held, (own, other), strict=True):
        for site in sites(path):
            if fate(site) == "kept" and not site.copy_number and site.variance > 0.0:
                chosen[site.fields[0]].append(site)
    print("MATCHED", "type", "frequency", "records", "worth", "same", "near", "one near", sep="\t")
    sums: dict[tuple[str, str], np.ndarray] = defaultdict(lambda: np.zeros(5))
    for chromosome, mine in held[0].items():
        theirs = held[1].get(chromosome, [])
        alleles = [[other_records._allele(site.fields) for site in part] for part in (mine, theirs)]
        same = other_records._find(*alleles)[0] >= 0
        for site, exact, near in zip(mine, same, beside(mine, theirs), strict=True):
            for kind in (site.kind, "all"):
                for frequency in (site.frequency_bin, "all"):
                    sums[kind, frequency] += np.array([1.0, site.worth, site.worth * exact, site.worth * (exact or near > 0), site.worth * (exact or near == 1)])
    for (kind, frequency), (count, worth, *parts) in sorted(sums.items()):
        print("MATCHED", kind, frequency, int(count), f"{worth:.4f}", *(f"{part / worth:.4f}" for part in parts), sep="\t")


CHILDREN = ("HG00514", "HG00733", "NA19240")
"""Their parents are among the 35 people of HGSVC2 as well."""
SHIFTS = (-200_000, -20_000, 20_000, 200_000)
"""Moved by so many bases, an SV that long reads found meets a record only by chance."""
HELD = ("kept", "fails a filter", "only a breakend", "none")
SIZES, SIZE_BINS = (100, 1_000, 10_000), ("under 100 bases", "100 to 999", "1,000 to 9,999", "10,000 and more")


def of_long_reads(path: Path) -> Iterator[Site]:
    """The deletions and insertions on the autosomes that assemblies of long reads have, with their frequency in the parents and the unrelated among them, half of whose haplotypes have to be known."""
    with gzip.open(path, "rt", encoding="utf-8") as lines:
        for line in lines:
            if line.startswith("##"):
                continue
            fields = line.rstrip("\n").split("\t")
            if line.startswith("#"):
                chosen = [place for place in range(9, len(fields)) if fields[place] not in CHILDREN]
                continue
            haplotypes = "".join(fields[place].split(":")[0] for place in chosen)
            carrying, known = haplotypes.count("1"), haplotypes.count("1") + haplotypes.count("0")
            info = dict(entry.partition("=")[::2] for entry in fields[7].split(";"))
            if info["SVTYPE"] not in ("DEL", "INS") or not fields[0].removeprefix("chr").isdigit() or carrying in (0, known) or known < len(chosen):
                continue
            size, frequency = abs(int(info["SVLEN"])), carrying / known
            info |= {"END": str(int(fields[1]) + (size if info["SVTYPE"] == "DEL" else 0)), "AF": str(frequency)}
            yield Site(fields[:8], info, info["SVTYPE"], False, 2.0 * frequency * (1.0 - frequency), 2)


def carried(own: list[Site]) -> np.ndarray:
    return np.array([min(sum(float(value) for value in site.info.get("AF", "0").split(",") if value not in ("", ".")), 1.0) for site in own])


def meets(own: list[Site], other: list[Site], shift: int) -> tuple[np.ndarray, np.ndarray]:
    """For each of ``own``, all of one kind and moved by ``shift``: which of ``other`` is the same event, -1 for none, and the ratio of the smaller of their two frequencies to the larger. Of several
    it is the one with the nearest frequency. A deletion has to share half of the longer one. An insertion has to lie within 100 bases of another or of an end of a copied piece, and their sizes within
    a factor of two where both are known."""
    starts, ends, sizes, _kinds = events(own)
    starts, ends, frequency = starts + shift, ends + shift, carried(own)
    their_starts, their_ends, their_sizes, their_kinds = events(other)
    theirs = carried(other)
    points = own[0].kind == "INS"
    if points:
        copied = np.flatnonzero(their_kinds == "DUP")
        number = np.concatenate([np.flatnonzero(their_kinds == "INS"), copied, copied])
        at = np.concatenate([their_starts[their_kinds == "INS"], their_starts[copied], their_ends[copied]])
    else:
        number = np.flatnonzero(np.isin(their_kinds, ("DEL", "CNV")))
        at = their_starts[number]
    order = np.argsort(at, kind="stable")
    number, at = number[order], at[order]
    reach = np.full(len(own), MAXIMUM_BREAKPOINT_DISTANCE) if points else sizes
    first, last = np.searchsorted(at, starts - reach, side="left"), np.searchsorted(at, starts + reach, side="right")
    found, alike = np.full(len(own), -1), np.zeros(len(own))
    for row in np.flatnonzero(last > first):
        near = number[first[row] : last[row]]
        size = their_sizes[near]
        fits = np.minimum(size, sizes[row]) >= MINIMUM_SIZE_RATIO * np.maximum(size, sizes[row])
        if points:
            fits |= (size <= 1) | (sizes[row] <= 1)
        else:
            shared = np.minimum(their_ends[near], ends[row]) - np.maximum(their_starts[near], starts[row])
            fits &= shared >= MINIMUM_RECIPROCAL_OVERLAP * np.maximum(size, sizes[row])
        near = near[fits]
        if near.size:
            ratio = np.minimum(theirs[near], frequency[row]) / np.maximum(np.maximum(theirs[near], frequency[row]), 1e-12)
            found[row], alike[row] = near[np.argmax(ratio)], ratio.max()
    return found, alike


def real(long: Path, calls: Path) -> None:
    truth: dict[tuple[str, str], list[Site]] = defaultdict(list)
    for site in of_long_reads(long):
        truth[site.fields[0], site.kind].append(site)
    held: dict[tuple[str, str], list[Site]] = defaultdict(list)
    for site in sites(calls):
        why = fate(site)
        if why in ("kept", "fails a filter"):
            held[site.fields[0], "breakend" if site.kind == "BND" else why].append(site)
    sums: dict[tuple[str, str, str], np.ndarray] = defaultdict(lambda: np.zeros((2, 1 + len(HELD) + 2)))
    counts: dict[tuple[str, str, str], int] = defaultdict(int)
    for (chromosome, kind), own in truth.items():
        starts, ends, sizes, _kinds = events(own)
        breakends = np.sort(np.array([int(site.fields[1]) for site in held[chromosome, "breakend"]], dtype=np.int64))
        for shift in (0, *SHIFTS):
            kept, kept_alike = meets(own, held[chromosome, "kept"], shift)
            failing, failing_alike = meets(own, held[chromosome, "fails a filter"], shift)
            loose = np.zeros(len(own), dtype=bool)
            for ends_of in (starts, ends):
                loose |= np.searchsorted(breakends, ends_of + shift + MAXIMUM_BREAKPOINT_DISTANCE, side="right") > np.searchsorted(breakends, ends_of + shift - MAXIMUM_BREAKPOINT_DISTANCE, side="left")
            how = np.where(kept >= 0, 0, np.where(failing >= 0, 1, np.where(loose, 2, 3)))
            alike = (how == 0) & (kept_alike >= 0.5), (how == 1) & (failing_alike >= 0.5)
            for row, site in enumerate(own):
                parts = site.worth * np.array([1.0, *(how[row] == place for place in range(len(HELD))), *(one[row] for one in alike)])
                for one_kind in (kind, "all"):
                    for where in ("in a tandem repeat" if "REF_TRF" in site.info else "elsewhere", SIZE_BINS[int(np.searchsorted(SIZES, sizes[row], side="right"))], "all"):
                        for frequency in (site.frequency_bin, "all"):
                            sums[one_kind, where, frequency][0 if shift == 0 else 1] += parts
                            counts[one_kind, where, frequency] += shift == 0
    whole = sums["all", "all", "all"][0, 0]
    print("REAL", "type", "where or size", "frequency", "records", "worth", *HELD, "kept, frequency alike", "fails, frequency alike", *(f"{name} by chance" for name in (*HELD, "kept, frequency alike", "fails, frequency alike")), sep="\t")
    for name, (seen, chance) in sorted(sums.items()):
        print("REAL", *name, counts[name], f"{seen[0] / whole:.4f}", *(f"{part / seen[0]:.4f}" for part in seen[1:]), *(f"{part / chance[0]:.4f}" for part in chance[1:]), sep="\t")
    print("CALLS", "filters", "type", "frequency", "records", "worth", "in long reads", "by chance", "frequency alike", "by chance", sep="\t")
    listed: dict[tuple[str, str, str], np.ndarray] = defaultdict(lambda: np.zeros(6))
    for (chromosome, why), records in held.items():
        for kind in ("DEL", "INS") if why != "breakend" else ():
            # The long reads of so few people don't have the rare ones.
            own = [site for site in records if site.kind == kind and site.frequency_bin in BINS[2:]]
            if not own or not truth[chromosome, kind]:
                continue
            ways = [meets(own, truth[chromosome, kind], shift) for shift in (0, *SHIFTS)]
            real_ones = np.array([(found >= 0, alike >= 0.5) for found, alike in ways], dtype=np.float64)
            for row, site in enumerate(own):
                listed[site.fields[6] if why != "kept" else "kept", kind, site.frequency_bin] += [1.0, site.worth, *(site.worth * np.array([
                    real_ones[0, 0, row], real_ones[1:, 0, row].mean(), real_ones[0, 1, row], real_ones[1:, 1, row].mean()]))]
    for name, (count, worth, *parts) in sorted(listed.items(), key=lambda entry: -entry[1][1])[:40]:
        print("CALLS", *name, int(count), f"{worth / whole:.4f}", *(f"{part / worth:.4f}" for part in parts), sep="\t")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=("slim", "dropped", "matched", "real"))
    parser.add_argument("paths", type=Path, nargs="+")
    given = parser.parse_args()
    {"slim": slim, "dropped": dropped, "matched": matched, "real": real}[given.what](*given.paths)


if __name__ == "__main__":
    main()
