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
SHARES = {"as common as SVs are": 0.006, "expression, 2021": 0.027, "common SVs, 2026": 0.047, "a tenth": 0.10, "the highest of 105 traits": 0.32}
"""The share of heritability in SVs. 0.6%: SVs' share of the analyzed variants (Nguyen et al. 2026, 105 traits), which is
no enrichment at all. 2.7%: the share of expression signals led by a common SV (Scott et al. 2021, 48 tissues). 4.7%: a
lower bound for common SVs in UK Biobank traits (Bai et al. 2026). 32%: the largest estimate of any trait in Nguyen et al."""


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
