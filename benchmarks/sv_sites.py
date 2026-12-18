"""Which structural variants (SVs) of a call set never reach a fit, and which does a model find again in another call set? From two public lists of sites, no genotypes.

    curl -sSL ADDRESS | gzip -dc | python -m benchmarks.sv_sites slim LIST.tsv      a VCF of SVs, its first eight columns and only the INFO that is used here
    python -m benchmarks.sv_sites dropped LIST.tsv                                  what the biobank pipeline's reader does with every record
    python -m benchmarks.sv_sites matched OWN.tsv OTHER.tsv                         a model of the people of OWN, scored in the people of OTHER

The rules are the package's own: ``gatksv_source`` says which records are kept, ``other_records`` which are the same, and ``sv_pairs`` which may be one event called with other ends.

``worth`` is a record's part of the expected genetic variance if every SV acts alike: Var(G)^(1 + s) with the power s = -.5 per allele that the package starts from
(``effect_law.FREQUENCY_SLOPE``), G being the number of ALT alleles or of copies. A record that fails its call set's filters counts here as if its calls were right, so its part is an upper bound."""
from __future__ import annotations

import argparse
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
    lengths = np.array([abs(int(site.info.get("SVLEN", "0").split(",")[0] or 0)) for site in own], dtype=np.int64)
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=("slim", "dropped", "matched"))
    parser.add_argument("paths", type=Path, nargs="+")
    given = parser.parse_args()
    {"slim": slim, "dropped": dropped, "matched": matched}[given.what](*given.paths)


if __name__ == "__main__":
    main()
