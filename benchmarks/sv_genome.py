"""What do SVs add to a score over a whole genome? A range for plausible inputs, all of them printed with the answer.

The trait's heritability is spread over ``count`` causal small variants and over SVs, which hold the share ``share`` of
it. A causal SV explains ``ratio`` times what a causal small variant does. SVs come in groups that differ in how well
SNPs predict them and in how well they are genotyped. Every causal variant is learned as in ``sv_abroad.explained``, with
an unexplained variance that solves the equation for the whole trait; causal variants are unlinked with one another.

The answer is in shares of the genetic variance: what the score without SVs explains, and what the SVs' genotypes add.

    python -m benchmarks.sv_genome
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np

from benchmarks.sv_abroad import explained, worth


class Group(NamedTuple):
    """A kind of SV: its share of the variance that SVs explain, how well SNPs predict it (R2), and the squared
    correlation of its measured with its true genotype."""

    name: str
    part: float
    tagging: float
    quality: float


VARIANTS = 10_000_000
"""Variants of at least 0.1% frequency that could be causal; ``count`` over this is the prior's causal share."""
SHARES = {"as common as SVs are": 0.006, "gene expression": 0.027, "common SVs, at least": 0.047, "common SVs, extrapolated": 0.08, "the highest of 105 traits": 0.32}
"""The share of heritability in SVs, when SVs and small variants are fitted together. It is not what SVs add to small
variants, as SNPs predict a part of them. 0.6%: SVs' share of the analyzed variants (Nguyen et al. 2026), no enrichment
at all. 2.7%: expression signals led by a common SV (Scott et al. 2021). 4.7% and 8%: 636 traits of UK Biobank (Bai et
al. 2026): SVs 1.0% of the traits' variance beside 20.2% for small variants, and the authors' extrapolation. Alone, the
same SVs explain 6.7%, small variants alone 20.9%. 32%: the largest of 105 traits (Nguyen et al.)."""
GROUPS = (("predicted well", 0.67, 0.90), ("in part", 0.20, 0.60), ("badly", 0.13, 0.20))
"""Common SVs by how well SNPs predict them: the part of SVs and their R2, rounded from the SVs of chromosome 22 in the
1000 Genomes panel, where two thirds of the SVs above 5% lie above 0.8."""
PEOPLE = (10_000, 100_000, 1_000_000)


def own_part(tagging: float, quality: float) -> float:
    """The share of what a true genotype adds beyond the SNPs that a measured one of ``quality`` still adds."""
    return (1.0 - tagging) * quality / (1.0 - quality * tagging)


def genome(share: float, groups: tuple[Group, ...], people: float, count: float, ratio: float, heritability: float = 0.5) -> tuple[float, float]:
    """The share of the genetic variance that a score explains without SVs, and what the SVs' genotypes add to it."""
    if not np.isclose(sum(group.part for group in groups), 1.0):
        raise ValueError("the groups' parts must add up to 1")
    each, causal = heritability * (1.0 - share) / count, count / VARIANTS
    known, level = 0.0, 1.0
    for _step in range(60):
        before, level = level, 1.0 - heritability * known
        signal = people * each / level
        known = (1.0 - share) * explained(signal, 0.0, 1.0, causal, True)
        known += share * sum(group.part * explained(ratio * signal, group.tagging, 1.0, causal, False) for group in groups if group.tagging > 0)
        if abs(level - before) < 1e-5:
            break
    added = share * sum(group.part * worth(ratio * signal, group.tagging, 1.0, causal) * own_part(group.tagging, group.quality) for group in groups)
    return known, added


def limit(share: float, groups: tuple[Group, ...]) -> float:
    """What the SVs' genotypes add with ever more people."""
    return share * sum(group.part * (1.0 - group.tagging) * own_part(group.tagging, group.quality) for group in groups)


def main() -> None:
    heritability, count = 0.5, 10_000
    print(f"Heritability {heritability}, {count:,} causal small variants of {VARIANTS:,}. SVs by how well SNPs predict them (part of SVs, R2): "
          + ", ".join(f"{name} {part:g}, {tagging:g}" for name, part, tagging in GROUPS) + ".")
    print("What the SVs' genotypes add, in % of the genetic variance. In brackets: what the score explains without them.\n")
    print("| SVs' share of the heritability | a causal SV explains | genotypes' r2 | " + " | ".join(f"{people:,} people" for people in PEOPLE) + " | ever more |")
    print("|---|---|---|" + "---|" * (len(PEOPLE) + 1))
    for label, share in SHARES.items():
        for ratio, quality in ((1.0, 1.0), (10.0, 1.0), (10.0, 0.8)):
            groups = tuple(Group(name, part, tagging, quality) for name, part, tagging in GROUPS)
            cells = []
            for people in PEOPLE:
                known, added = genome(share, groups, people, count, ratio, heritability)
                cells.append(f"{100 * added:.2f} ({100 * known:.0f})")
            print(f"| {label}: {100 * share:g}% | {ratio:g} times a small variant | {quality:g} | " + " | ".join(cells) + f" | {100 * limit(share, groups):.2f} |")


if __name__ == "__main__":
    main()
