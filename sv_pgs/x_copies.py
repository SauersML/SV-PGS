"""Chromosome X in an import: who has one copy of it, how the files write that copy, and everybody's values on one scale.

A man has one X, but for its two ends, which Y has as well. In a woman one of the two is silent in most cells, so his one copy counts as two of hers: outside the ends his values are 0 and 2. Some files write
his copy as 0 or 1 and others as 0 or 2. Both give the same store.

The genotypes tell who has one copy. At the known places of common SNVs (``genome_build``) both alleles are about as frequent. Of the records there in which somebody with two copies has the ALT allele, two
thirds have it once and one third twice. Somebody with one copy has it always once or always twice, as the file writes it. Where there are too few such records, the people's sex tells it.

While the pieces of a file are read nobody knows yet, so a value stays as the file has it, a missing one is ``MISSING_CODE``, and ``counted`` keeps for each person what tells it later."""
from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from sv_pgs._typing import BoolArray, F64Array, I64Array, NDArray, U8Array
from sv_pgs.code_arrays import DEFAULT_INNER_CHUNK_ROWS, MAXIMUM_CODE, MISSING_CODE
from sv_pgs.dosage_store import CHROMOSOMES, CODES_PER_DOSAGE
from sv_pgs.genome_build import BUILDS

_SHARED_ENDS = {
    "GRCh37": ((60_001, 2_699_520), (154_931_044, 155_260_560)),
    "GRCh38": ((10_001, 2_781_479), (155_701_383, 156_030_895)),
    "T2T-CHM13": ((1, 2_394_410), (153_925_835, 154_259_566)),
}
"""The first and last base of X's two ends that Y has too, the pseudo-autosomal regions, on each build: for the GRC's builds from its own pages (https://www.ncbi.nlm.nih.gov/grc/human), for the other
from the list that comes with it (chm13v2.0_PAR.bed)."""
_INNER = max(first[1] for first, _last in _SHARED_ENDS.values()), min(last[0] for _first, last in _SHARED_ENDS.values())
"""What lies between these two is outside the ends on every build."""
X = CHROMOSOMES["chrX"]
_ONCE = CODES_PER_DOSAGE / 2, CODES_PER_DOSAGE * 1.5
"""A value between these two is nearest to one ALT allele, and one above them to two."""
_ONCE_OF_TWO = 2 / 3
"""Among people with two copies and alleles that are equally frequent: a half has ALT once and a quarter twice."""
_ASTRAY = 0.01
"""By hand: the share of somebody's values that lie on the wrong side though they have one copy, by errors and doubtful imputation. Arrays and sequencing have fewer. Measured in files whose people's sex is known
it replaces the number."""
_SURE = np.log(1000.0)
"""The genotypes decide where one answer makes them a thousand times as likely as the other. Elsewhere the people's sex does, and where nobody says it the likelier answer."""
MOST_WRONG = 0.01
"""By hand: the share of all people for whom the likelier answer may be expected to be wrong. Of 3,202 sequenced people whose sex is known, 1,813 were unsure by 20 SNVs and it was wrong for 22 of them, and by 40
SNVs 597 were and it was wrong for 4. So how many are unsure says little, and what the genotypes leave open for each says how many are wrong."""
_ONES, _TWOS, _ONE_COPY, _TWO_COPIES, HAPLOID = range(5)  # 5: one row for each of these names
_AT_PLACES = HAPLOID + 1
"""The rows of ``counted``: how often a person's value is one ALT allele and how often two; how often a copy number is 1 and how often 2; how many of the genotypes are written with a single allele, which only
the reader of a file sees and adds; and from ``_AT_PLACES`` on the first two again, at each build's known places alone."""


def outside_the_ends(positions: I64Array, build: str) -> BoolArray:
    """Whether a man has one copy of what is at these places of X."""
    return ~np.logical_or.reduce([(first <= positions) & (positions <= last) for first, last in _SHARED_ENDS[build]])


def counted(codes: U8Array, positions: I64Array, units: NDArray, copy_number: BoolArray, at_place: BoolArray) -> I64Array:
    """What a run of X's records tells of each person [rows, people], over the records that lie outside the ends on every build. ``at_place`` [builds, records] says which are SNVs at a known place."""
    found = np.zeros((_AT_PLACES + 2 * len(BUILDS), codes.shape[1]), dtype=np.int64)
    inner = (_INNER[0] < positions) & (positions < _INNER[1])
    for start in range(0, len(codes), DEFAULT_INNER_CHUNK_ROWS):
        rows = start + np.flatnonzero(inner[start : start + DEFAULT_INNER_CHUNK_ROWS])
        dosages, numbers = rows[~copy_number[rows]], rows[copy_number[rows]]
        own = codes[dosages]
        once, twice = (own > _ONCE[0]) & (own < _ONCE[1]), (own > _ONCE[1]) & (own != MISSING_CODE)
        for build in range(len(BUILDS)):
            there = at_place[build, dosages]
            found[_AT_PLACES + 2 * build] += once[there].sum(axis=0)
            found[_AT_PLACES + 2 * build + 1] += twice[there].sum(axis=0)
        found[_ONES] += once.sum(axis=0)
        found[_TWOS] += twice.sum(axis=0)
        own, unit = codes[numbers], units[numbers].astype(np.int64)[:, None]
        found[_ONE_COPY] += (own == unit).sum(axis=0)
        found[_TWO_COPIES] += (own == 2 * unit).sum(axis=0)
    return found


def _with_one_copy(once: I64Array, twice: I64Array, two: F64Array) -> F64Array:
    """[people]: the log of how likely somebody's values are with one copy, by how often [files, people] they are one ALT allele and how often two. ``two``: the same log with two copies.

    A file writes the one copy as 1 or as 2, and mostly in the same way for everybody. So the share of its people for whom it is 1 is learned from all of them together, as if there were one more person of each way.
    Chosen anew for each person, the better of the two ways would make women with few such records look like men."""
    as_1 = np.log(1.0 - _ASTRAY) * once + np.log(_ASTRAY) * twice
    as_2 = np.log(1.0 - _ASTRAY) * twice + np.log(_ASTRAY) * once
    share, before = np.full((len(once), 1), 1 / 2), np.zeros((len(once), 1))
    while not np.allclose(share, before):
        by_file = np.logaddexp(np.log(share) + as_1, np.log(1.0 - share) + as_2)
        single = by_file.sum(axis=0)
        one = np.exp(single - np.logaddexp(single, two))
        before, share = share, (1.0 + (one * np.exp(np.log(share) + as_1 - by_file)).sum(axis=1, keepdims=True)) / (2.0 + one.sum())
    return single


def who_has_one(files: Sequence[I64Array], build: str, men: Mapping[int, bool]) -> tuple[BoolArray, F64Array]:
    """Who has one copy of X, by each file's ``counted``, and the chance that this is wrong for those for whom it is only the likelier answer, 0 for the others. ``men``: of some people, by their places, whether
    they are men."""
    counts = np.stack(files)
    better = np.zeros(counts.shape[2])
    if build in BUILDS:
        first = _AT_PLACES + 2 * BUILDS.index(build)
        once, twice = counts[:, first], counts[:, first + 1]
        two = np.log(_ONCE_OF_TWO) * once.sum(axis=0) + np.log(1.0 - _ONCE_OF_TWO) * twice.sum(axis=0)
        better = _with_one_copy(once, twice, two) - two
    one, unsure = better > 0, np.abs(better) <= _SURE
    alone = unsure & (counts[:, HAPLOID] > 0).any(axis=0)
    one[alone], unsure[alone] = True, False
    for person, man in men.items():
        if unsure[person]:
            one[person], unsure[person] = man, False
    other = np.exp(-np.abs(better))
    return one, np.where(unsure, other / (1.0 + other), 0.0)


def _written_as_1(ones: I64Array, twos: I64Array) -> BoolArray:
    """[people]: whether a file writes what people with one copy have as 1, by how often each has a 1 and a 2 in it. Where somebody's own don't make it sure, it is as in most of the others."""
    sure = np.abs(ones - twos) * np.log((1.0 - _ASTRAY) / _ASTRAY) > _SURE
    return np.where(sure, ones > twos, ones.sum() > twos.sum())


@dataclass(frozen=True)
class OneCopy:
    """Whoever has one copy of X outside the ``ends`` of ``build``, and [files, these people] whether a file writes the ALT allele of that copy as 1, and the copy itself in a copy number."""

    build: str
    one: BoolArray
    allele_is_1: BoolArray
    copy_is_1: BoolArray

    @classmethod
    def of(cls, build: str, one: BoolArray, by_file: Sequence[I64Array]) -> OneCopy:
        """From each file's ``counted``."""
        return cls(build, one, *(np.stack([_written_as_1(counts[first, one], counts[second, one]) for counts in by_file]) for first, second in ((_ONES, _TWOS), (_ONE_COPY, _TWO_COPIES))))

    def on_one_scale(self, codes: U8Array, positions: I64Array, file: I64Array, copy_number: BoolArray, imputed: BoolArray) -> U8Array:
        """The codes of some records, each from its ``file``, with one copy counted as two. Whoever has no value keeps ``MISSING_CODE``, and so does a man who is called to have both alleles: a wrong call."""
        single, codes = outside_the_ends(positions, self.build), codes.copy()
        own = codes[:, self.one]
        doubled = single[:, None] & np.where(copy_number[:, None], self.copy_is_1[file], self.allele_is_1[file]) & (own <= MAXIMUM_CODE // 2)
        wrong = (single & ~copy_number & ~imputed)[:, None] & ~self.allele_is_1[file] & (own > _ONCE[0]) & (own < _ONCE[1])
        codes[:, self.one] = np.where(wrong, np.uint8(MISSING_CODE), np.where(doubled, own << 1, own))
        return codes

    def settled(self, codes: U8Array, positions: I64Array, file: I64Array, copy_number: BoolArray, imputed: BoolArray) -> tuple[U8Array, F64Array, F64Array]:
        """The codes ``on_one_scale`` with a missing value as the others' mean; the share of people who have a value; and the variance that genotypes have there, over that where everybody has two copies."""
        single, codes = outside_the_ends(positions, self.build), self.on_one_scale(codes, positions, file, copy_number, imputed)
        there = codes != MISSING_CODE
        people = there.sum(axis=1)
        mean = np.where(there, codes, np.uint8(0)).sum(axis=1, dtype=np.int64) / np.maximum(people, 1)
        codes = np.where(there, codes, np.rint(mean).astype(np.uint8)[:, None])
        return codes, people / codes.shape[1], np.where(single, 1.0 + self.one.mean(), 1.0)  # 0 and 2 vary twice as much as the sum of two copies, about the same mean


def untold(copies: F64Array, covariates: F64Array) -> bool:
    """Whether the covariates [people, covariates] leave more than half of what tells people with one copy from those with two."""
    design = np.column_stack([np.ones(copies.size), covariates])
    left = copies - design @ np.linalg.lstsq(design, copies, rcond=None)[0]
    return bool(left @ left > 0.5 * np.square(copies - copies.mean()).sum())


def told(one: BoolArray, unsure: BoolArray, men: Mapping[int, bool], people: Sequence[str]) -> Iterator[str]:
    """What an import says about it."""
    yield f"chromosome X: {np.count_nonzero(one):,} of the {one.size:,} people have one copy of it, which counts as two"
    if unsure.any():
        yield f"{np.count_nonzero(unsure):,} of them have too few calls there to be sure, and have the likelier number of copies"
    if other := [person for person, man in men.items() if man != one[person]]:
        yield f"{len(other):,} people have another number of X chromosomes than the sex that is given for them says, such as {people[other[0]]}; their genotypes decide"
