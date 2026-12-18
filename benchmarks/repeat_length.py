"""What a score can gain at most from the length of a repeat as one number, where today each of its alleles is a record with an effect of its own: a row of ``results/sv_losses``.

    python -m benchmarks.repeat_length PANEL

PANEL is the folder of ``panel_people``, the public phased 1000 Genomes haplotypes of chromosome 22. A place is a chain of repeat records that touch each other, with the insertions, deletions and
duplications of 50 bases or more that touch them, and counts if at least two alleles change its length. The trait is taken to follow the length in a straight line. That is the most that can be lost:
where each allele has an effect of its own, one number says nothing. No people are drawn and no fit is made: for ``people x explained variance / noise`` = s

    one number     holds s / (1 + s) of it
    each allele    holds what ridge regression on the place's records does, with the penalty that is best at this s

and nothing beside the place is used, though neighbours would help both. ``s left`` is the s at which one number would hold as much as the alleles do. ``held`` is by the rule of ``results/sv_grid``,
1 / (1 + (15 / s)^1.5), at s and at ``s left``. Each place counts by the standard deviation of its length in alleles' units, as in ``sv_sites``.

``BOTH`` is for a comparison with and without SVs, where a repeat's alleles under 50 bases are on both sides: how much of the SVs in such places the shorter alleles of the same place tell, by a regression
on them, and what part of all SVs that is. Other neighbours tell part of the same, so it is the most that the comparison can miss."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from benchmarks.panel_people import CLASSES, SVS

STRENGTHS = 4.0, 12.0, 40.0, 120.0
PENALTIES = np.geomspace(1e-3, 1e3, 61)
TOUCHING = 5
"""Bases between two records that still belong to the same place."""
LONG = tuple(CLASSES.index(name) for name in ("sv_deletion", "sv_insertion", "sv_duplication"))
RARE = 0.001


def rule(strength: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + (15.0 / np.maximum(strength, 1e-9)) ** 1.5)


def places(records: dict[str, np.ndarray], used: np.ndarray) -> list[np.ndarray]:
    """The records of each place, of those ``used``."""
    kind, start = records["kind"], records["position"].astype(np.int64)
    taken = np.flatnonzero(used & ((kind == CLASSES.index("str_vntr_repeat")) | np.isin(kind, LONG)))
    taken = taken[np.argsort(start[taken], kind="stable")]
    stop = start + np.where(np.isin(kind, LONG) & (kind != CLASSES.index("sv_insertion")), np.maximum(records["sv_length"], records["ref_length"]), records["ref_length"]).astype(np.int64)
    reached = np.maximum.accumulate(stop[taken])
    chains = np.split(taken, np.flatnonzero(start[taken][1:] > reached[:-1] + TOUCHING) + 1)
    return [chain for chain in chains if np.any(kind[chain] == CLASSES.index("str_vntr_repeat"))]


def changes(records: dict[str, np.ndarray], rows: np.ndarray) -> np.ndarray:
    """The bases that each allele adds or takes away."""
    written = (records["alt_length"][rows] - records["ref_length"][rows]).astype(np.float64)
    kind, length = records["kind"][rows], np.abs(records["sv_length"][rows]).astype(np.float64)
    return np.where(np.isin(kind, LONG), np.where(kind == CLASSES.index("sv_deletion"), -length, length), written)


def by_alleles(correlation: np.ndarray, effect: np.ndarray, strength: float) -> float:
    """r2 with the length that ridge regression on the alleles reaches: ``effect`` per standard deviation, with a variance of 1 for all together."""
    values, vectors = np.linalg.eigh(correlation)
    values, turned = np.clip(values, 0.0, None), vectors.T @ effect
    best = 0.0
    for penalty in PENALTIES * strength:
        shrink = strength * values / (strength * values + penalty)
        along = float((shrink * values * turned**2).sum())
        noise = float((strength * values**2 / (strength * values + penalty) ** 2).sum())
        best = max(best, along**2 / (float((shrink**2 * values * turned**2).sum()) + noise))
    return best


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("panel", type=Path)
    given = parser.parse_args()
    records = {name: values for name, values in np.load(given.panel / "records.npz").items() if name not in ("ancestry", "frequency")}
    packed = np.load(given.panel / "haplotypes.npy", mmap_mode="r")
    count = np.load(given.panel / "records.npz")["ancestry"].size
    frequency = np.concatenate([np.unpackbits(packed[first : first + 4096], axis=1, count=count).mean(axis=1) for first in range(0, packed.shape[0], 4096)])
    varies = np.minimum(frequency, 1.0 - frequency) >= RARE
    structural, found, inside, told = (records["kind"] >= SVS) & varies, [], np.zeros(varies.size, dtype=bool), np.zeros(varies.size)
    for rows in places(records, varies):
        moved = changes(records, rows)
        rows, moved = rows[moved != 0.0], moved[moved != 0.0]
        if rows.size < 2:
            continue
        alleles = np.unpackbits(packed[rows], axis=1, count=count).astype(np.float64)
        spread, length = alleles.std(axis=1), moved @ alleles
        if not length.std() > 0.0:
            continue
        inside[rows] = True
        unit = moved * spread / length.std()
        correlation = np.corrcoef(alleles)
        large = np.abs(moved) >= 50
        if large.any() and not large.all():
            centred = alleles - alleles.mean(axis=1, keepdims=True)
            short = np.linalg.lstsq(centred[~large].T, centred[large].T, rcond=1e-6)[0]
            told[rows[large]] = 1.0 - np.square(centred[large].T - centred[~large].T @ short).mean(axis=0) / centred[large].var(axis=1)
        sizes = np.abs(np.subtract.outer(np.unique(length), np.unique(length))).max()
        left = []
        for strength in STRENGTHS:
            held = min(by_alleles(correlation, unit, strength), strength / (1.0 + strength))
            left.append(held / (1.0 - held))
        found.append([rows.size, sizes, np.abs(moved).max() >= 50, np.sqrt(2.0) * np.sqrt((spread**2).max()), *left])
    table = np.array(found, dtype=np.float64)
    worth = np.sqrt(2.0 * frequency * (1.0 - frequency))
    print("PLACES", f"{len(table):,}", "with", f"{int(table[:, 0].sum()):,}", "records;", f"{int(table[:, 2].sum()):,}", "have an allele of 50 bases or more", flush=True)
    print("SVS", f"{int(structural.sum()):,}", "in such a place", f"{int((structural & inside).sum()):,}", "share by worth", round(float(worth[structural & inside].sum() / worth[structural].sum()), 4), flush=True)
    shared = told > 0.0
    print("BOTH", f"{int((structural & shared).sum()):,}", "SVs beside shorter alleles, which tell", round(float(np.average(told[structural & shared], weights=worth[structural & shared])), 4) if (structural & shared).any() else 0.0,
          "of them, and of all SVs", round(float((worth * told)[structural].sum() / worth[structural].sum()), 4), flush=True)
    print("LENGTH", "places", "number", "alleles", "s", "s left", "held by one number", "held by alleles", "lost", sep="\t")
    for label, who in (("all", np.ones(len(table), dtype=bool)), ("with an SV", table[:, 2] == 1), ("2 alleles", table[:, 0] == 2), ("3 to 5", (table[:, 0] > 2) & (table[:, 0] < 6)), ("6 or more", table[:, 0] > 5)):
        if not who.any():
            continue
        weight = table[who, 3]
        for index, strength in enumerate(STRENGTHS):
            left = table[who, 4 + index]
            one, each = float(rule(strength)), float(np.average(rule(left), weights=weight))
            print("LENGTH", label, int(who.sum()), round(float(np.average(table[who, 0], weights=weight)), 2), f"{strength:g}", round(float(np.average(left, weights=weight)), 2), round(one, 4), round(each, 4), round(one - each, 4), sep="\t", flush=True)


if __name__ == "__main__":
    main()
