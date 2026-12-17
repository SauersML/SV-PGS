"""The cohort's structural variants (SVs) with one thing changed on purpose; people, traits, noise and all other records stay.

``arms fit --measurement`` takes these names, each with a number after an underscore, as in ``misread_0.8``:

- ``misread``: the squared correlation of an SV's calls with its true genotype. Each allele is read correctly with the square
  root of it as probability, and is otherwise drawn from the allele's frequency in the person's group. Carriers are lost and
  false ones appear.
- ``missed``: the same number, but the only error is that an allele isn't seen. Nobody carries an SV falsely.
- ``tagged``: the SVs keep their true genotypes. The nearest other record of each becomes a tag: a copy with ``misread``'s errors
  at this squared correlation in the people of the training group, and without any correlation in every other group.

A record's errors come from the same random numbers at every value of the number, so a person misread at 0.8 is misread at 0.5.
"""
from __future__ import annotations

import numpy as np

from sv_pgs.dosage_store import CODES_PER_DOSAGE

KINDS = ("misread", "missed", "tagged")
SEED = 20261216


def parsed(name: str) -> tuple[str, float]:
    kind, _, number = name.partition("_")
    if kind not in KINDS or not 0.0 <= float(number or "nan") <= 1.0:
        raise ValueError(f"{name}: expected one of {', '.join(KINDS)} with a squared correlation from 0 to 1, as in misread_0.8")
    return kind, float(number)


def described(name: str) -> str:
    """The change in words, for the column ``variants``."""
    kind, r2 = parsed(name)
    return {"misread": f"SVs misread to r2 {r2:g}", "missed": f"SV alleles missed to r2 {r2:g}", "tagged": f"each SV with a tag of r2 {r2:g}"}[kind]


def tag_rows(is_sv: np.ndarray, position: np.ndarray) -> dict[int, int]:
    """SV -> the nearest other record, each used once."""
    free = np.flatnonzero(~is_sv)
    found = {}
    for row in np.flatnonzero(is_sv):
        nearest = int(np.abs(position[free] - position[row]).argmin())
        found[int(row)] = int(free[nearest])
        free = np.delete(free, nearest)
    return found


def read_alleles(alleles: np.ndarray, frequency: np.ndarray, kind: str, r2: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """[2, people] what is read of each person's two alleles, at the squared correlation ``r2`` [people]."""
    luck, drawn = rng.random((2, *alleles.shape))
    if kind == "missed":
        return alleles & (luck < r2 / np.maximum(1.0 - frequency * (1.0 - r2), 1e-12))
    return np.where(luck < np.sqrt(r2), alleles, drawn < frequency)


def alter(codes: np.ndarray, name: str, is_sv: np.ndarray, position: np.ndarray, group: np.ndarray, home: np.ndarray) -> None:
    """Changes ``codes`` [records, people] in place. ``home`` says who belongs to the training group."""
    kind, r2 = parsed(name)
    target = tag_rows(is_sv, position) if kind == "tagged" else {}
    people = np.bincount(group)
    for row in np.flatnonzero(is_sv):
        own = np.asarray(codes[row])
        alleles = np.stack([own >= CODES_PER_DOSAGE, own == 2 * CODES_PER_DOSAGE])
        frequency = (np.bincount(group, weights=alleles.sum(axis=0)) / (2 * np.maximum(people, 1)))[group]
        there = np.where(home, r2, 0.0) if kind == "tagged" else np.full(group.size, r2)
        read = read_alleles(alleles, frequency, kind, there, np.random.default_rng([SEED, int(row)]))
        codes[target.get(int(row), row)] = CODES_PER_DOSAGE * read.sum(axis=0).astype(np.uint8)
