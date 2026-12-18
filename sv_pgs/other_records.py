"""A fitted model on another store's records, so that it scores people whose genotypes come from other files than the ones it was fitted on.

A record is the same one if its position and alleles are, both without the bases that the two alleles share (``shortest``), so one ALT allele of several has the form of a record
of its own. An allele without a sequence, such as <DEL>, also needs the same end or length, or the same ID, and none that contradicts; a structural variant that is only near is another.
PLINK files often have two letters for a structural variant, such as A and B. Then its place and the same facts say which record it is, and ``bare_letters`` which letter is the variant.

Which allele a file counts can differ: PLINK puts the rarer one first, and an array may name the other strand. Whether a file does so shows in its SNVs whose alleles aren't
each other's complement, where the four cases look different. The model's A>G is there as

    A>G  as it is        G>A  turned round        T>C  on the other strand        C>T  both.

An A>T or C>G looks turned round on the other strand, so it counts only if no such SNV came from there, and turned round only if such SNVs are. An insertion and the deletion of the
same bases, A>AT and AT>A, are two variants: turned round is one of them only if such SNVs are, and if the model's store doesn't have both.

A score is linear in the codes, so the model moves and no genotype is written again. With x = (s - mean) / scale of the model's signed code s = code - 127, a record turned round has
the code 254 - code, and so -s: its effect and its mean change sign. A copy number has other codes per copy in another store, which its mean and scale take up.

A record that isn't there gets what is expected of it. That is the mean of the people the model was fitted on, x = 0, unless the file leaves out what nobody in it has (``_unlisted``), as
the usual list of one person's variants does: then it is likely that nobody has the ALT allele. What stays unknown makes the score's range wider.
What its neighbours tell of it (``neighbours``) isn't unknown, and how far they are off in the new people is measured for each of them (``further_off``)."""
from __future__ import annotations

import gzip
import itertools
import math
import re
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, replace
from operator import itemgetter
from pathlib import Path
from typing import NamedTuple

import numpy as np

from sv_pgs._typing import BoolArray, F64Array, I64Array, NDArray
from sv_pgs.artifact import FittedModel, sites_digest
from sv_pgs.bare_letters import apart, chance_turned
from sv_pgs.code_arrays import MAXIMUM_CODE
from sv_pgs.config import InputError, TraitType, VariantClass
from sv_pgs.dosage_store import CHROMOSOMES, CODES_PER_DOSAGE, DosageStore, StoreRowReader
from sv_pgs.fast_scoring import SIGNED_CODE_OFFSET, ScoringModel
from sv_pgs.genotype_files import CODES, NOT_STATED, X_FILE
from sv_pgs.neighbours import _APART, GAUGES, Neighbours
from sv_pgs.tables import read_table
from sv_pgs.variant_typing import COMMUNITY_SV_MINIMUM_LENGTH, structural_variant_class_from_token
from sv_pgs.x_copies import X, outside_the_ends

ABSENT, SAME, TURNED, OTHER_STRAND, OTHER_STRAND_TURNED = range(5)
"""How the other file has a record."""
SNV, MIRRORED, INDEL, LONG, SYMBOLIC, COPY_NUMBER = range(6)
"""An SNV; one whose alleles are each other's complement; other alleles with a sequence, whose lengths differ by less than an SV's, or by as much; those without a sequence; and how many
copies of a piece somebody has."""
COMPLEMENT = str.maketrans("ACGT", "TGCA")
_AT_ONCE = 65_536
"""Records whose draws are summed at once."""
_MEASURED_AT_ONCE = 64
"""Variants that are read at once with their neighbours to see how far these are off: 32 MB for 100,000 people."""
_LEVELS = 200
"""Steps from the lowest to the highest of the people's numbers in which their law is learned. Were the highest twenty times chance's size above the lowest, a step would be a tenth of that size."""
_ROUNDS = 100
"""Rounds in which that law is learned. After n of them people who differ by chance alone still keep about one part in n of it."""
_WRONG = 0.01
"""The largest chance to take a structural variant the wrong way round. One that is brings an error of four times its variance, and one that is left out loses its variance once: at this chance it
still brings 96% of what it would if nothing were open."""


class Facts(NamedTuple):
    """What a file says of a structural variant beside its alleles."""

    place: int
    """Its position there, before ``shortest``."""
    change: VariantClass | None
    end: int | None
    length: int | None
    codes: int | None
    """A copy number's codes per copy in its store."""


class Allele(NamedTuple):
    """A record as it is looked for: where it is, its two alleles, "" for the sequence beside one without a sequence, the ``facts`` of a structural variant, and its ID."""

    position: int
    ref: str
    alt: str
    facts: Facts | None
    identifier: str = ""

    @property
    def lettered(self) -> bool:
        """Whether each allele is a single letter, which can stand for anything."""
        return len(self.ref) == len(self.alt) == 1

    @property
    def spelled(self) -> bool:
        """Whether its alleles say what it is: they are its sequences, or a breakend's, which names both of its ends."""
        return self.facts is None or not self.lettered and (self.ref + self.alt).isalpha()


def shortest(position: int, ref: str, alt: str) -> tuple[int, str, str]:
    """The same change without the bases that both alleles have at their end, and then at their start; each keeps one."""
    most, last = min(len(ref), len(alt)) - 1, 0
    while last < most and ref[-1 - last] == alt[-1 - last]:
        last += 1
    most, first = most - last, 0
    while first < most and ref[first] == alt[first]:
        first += 1
    return position + first, ref[first : len(ref) - last], alt[first : len(alt) - last]


def _change(token: str) -> VariantClass | None:
    """The type of a structural variant as far as two files agree on it: one calls the piece inserted that the other finds to be a copy of what is beside it."""
    kind = structural_variant_class_from_token(token.upper())
    if kind in (VariantClass.DUPLICATION, VariantClass.INSERTION_MEI):
        return VariantClass.INSERTION
    return None if kind == VariantClass.OTHER_COMPLEX_SV else kind


def _allele(fields: list[str]) -> Allele:
    _chromosome, position, identifier, ref, alt, _quality, _filter, info = fields
    place, sequences, longer = int(position), (ref + alt).isalpha(), len(ref) - len(alt)
    if not sequences and re.search(r"[\[\]]", ref + alt):  # a breakend, such as N[chr2:321682[
        return Allele(place, *("" if allele.isalpha() else allele for allele in (ref, alt)), None, identifier)
    alleles = shortest(place, ref.upper(), alt.upper()) if sequences else (place, *("" if allele.isalpha() else allele for allele in (ref, alt)))
    if sequences and info == "." and abs(longer) < COMMUNITY_SV_MINIMUM_LENGTH:
        return Allele(*alleles, None, identifier)
    end, length, codes = (int(found[1]) if (found := re.search(rf"(?:^|;){name}=(\d+)", info)) else None for name in ("END", "SVLEN", CODES))
    stated = re.search(r"(?:^|;)SVTYPE=([^;]+)", info)
    change = _change(stated[1] if stated else alt + ref if not sequences else "DEL" if longer > 0 else "INS" if longer < 0 else "")
    if sequences and longer == 0 and change is None and (length or 0) <= 1:  # a file can also give an SVTYPE to an SNV
        return Allele(*alleles, None, identifier)
    # An insertion ends where it begins, which says no more than its position.
    return Allele(*alleles, Facts(place, change, None if end == place else end, length if length is not None else abs(longer) or None if sequences else None, codes), identifier)


def chromosomes(sites: Path) -> Iterator[tuple[str, list[Allele]]]:
    """A store's records with their alleles (``genotype_files.SITES_FILE``), a chromosome after the other."""
    with gzip.open(sites, "rt", encoding="utf-8") as lines:
        records = (line.rstrip("\n").split("\t") for line in lines if not line.startswith("#"))
        for chromosome, own in itertools.groupby(records, itemgetter(0)):
            yield chromosome, [_allele(fields) for fields in own]


def _build(sites: Path) -> str | None:
    """The genome build that a store's list of records names; None where it has none."""
    with gzip.open(sites, "rt", encoding="utf-8") as lines:
        head = itertools.takewhile(lambda line: line.startswith("#"), lines)
        return next((build for line in head if line.startswith("##reference=") and (build := line.strip().partition("=")[2]) != NOT_STATED), None)


def _agree(own: Allele, other: Allele) -> bool:
    """Whether what two files say beside the alleles makes two records at one place the same: the ID, the end or the length says so, and neither the type, the end nor the length says no."""
    # The import makes an ID from the place, the kind and the length where a file has none: without a length it says no more than the place.
    named = own.identifier != "" and own.identifier == other.identifier and not own.identifier.endswith(":nan")
    if own.facts is None or other.facts is None:
        return named
    pairs = [(one, two) for one, two in zip(own.facts[1:4], other.facts[1:4]) if one is not None and two is not None]
    measured = any(isinstance(one, int) for one, _two in pairs)
    return (own.facts.codes is None) == (other.facts.codes is None) and all(one == two for one, two in pairs) and (measured or named)


@dataclass(frozen=True)
class Found:
    """For each record of the model's store: its ``row`` in the other one, -1 where it isn't there, whether it is ``turned`` round there, its ``kind``, whether it is there but its
    order is ``uncertain``, so that it counts as missing, and how many codes the model's store has for ``each`` of the other's, 1 but for copy numbers."""

    row: I64Array
    turned: BoolArray
    kind: NDArray
    uncertain: BoolArray
    each: F64Array


class Ways(NamedTuple):
    """How each of some records is there among others: its ``row`` there, -1 for none, ``how``, its ``kind``, whether the records also have it turned round, whether it is an SNV where the others have
    one, ``Found.each``, and the ``letters`` (REF, then ALT) that one of the two files has for it while the other says what it is, "" where the alleles tell all, with whether they are the
    records' ``own_letters``."""

    row: I64Array
    how: NDArray
    kind: NDArray
    both: BoolArray
    met: BoolArray
    each: F64Array
    letters: NDArray
    own_letters: BoolArray

    @property
    def turned(self) -> BoolArray:
        return np.isin(self.how, (TURNED, OTHER_STRAND_TURNED))

    @property
    def in_order(self) -> bool:
        """Whether no SNV that would show it is turned round."""
        return not self.turned[self.kind == SNV].any()

    @property
    def other_strand(self) -> float:
        """The share that names the other strand of the SNVs that are there and would show it."""
        shown = self.how[(self.kind == SNV) & (self.row >= 0)]
        return float(np.isin(shown, (OTHER_STRAND, OTHER_STRAND_TURNED)).mean()) if shown.size else 0.0

    @property
    def one_build(self) -> bool:
        """Whether both can be on the same genome build: where they aren't, most SNVs of the one meet other alleles in the other."""
        return bool((self.row >= 0).any() and 2 * np.count_nonzero(self.met & (self.row >= 0)) >= np.count_nonzero(self.met))

    def found(self, chance: F64Array | None = None) -> Found:
        """``chance`` is that of each record with ``letters`` to be turned round, NaN where nobody knows; without it none of them can be used."""
        there, lettered, turned = self.row >= 0, self.letters != "", self.turned
        uncertain = there & (((self.kind == MIRRORED) & (self.other_strand > 0.0)) | (np.isin(self.kind, (MIRRORED, INDEL, LONG)) & (turned if self.in_order else self.both)))
        turns = np.full(self.row.size, np.nan) if chance is None else chance
        turned, uncertain = np.where(lettered, turns > 0.5, turned), np.where(lettered, ~(np.minimum(turns, 1.0 - turns) <= _WRONG), uncertain)
        return Found(np.where(uncertain, -1, self.row), turned & ~uncertain, self.kind, uncertain, self.each)


def _find(own: list[Allele], other: list[Allele]) -> Ways:
    """How a chromosome's records are there in the ``other`` file, with their places among its own as ``row``."""
    places: dict[tuple[int, str, str], list[int]] = {}
    for place, allele in enumerate(other):
        places.setdefault(allele[:3], []).append(place)
    changed = {allele.position for allele in other if allele.lettered}
    there, wanted = Counter(allele.position for allele in other), {allele[:3] for allele in own}
    row, how, kind = np.full(len(own), -1, dtype=np.int64), np.zeros(len(own), dtype=np.int8), np.empty(len(own), dtype=np.int8)
    both, met, each = np.zeros(len(own), dtype=bool), np.zeros(len(own), dtype=bool), np.ones(len(own))
    letters, own_letters = np.zeros(len(own), dtype="<U2"), np.zeros(len(own), dtype=bool)
    for number, allele in enumerate(own):
        position, ref, alt, facts = allele[:4]
        ways = [(SAME, ref, alt), (TURNED, alt, ref)]
        if not allele.spelled or not (ref + alt).isalpha():
            kind[number] = COPY_NUMBER if facts is not None and facts.codes else SYMBOLIC
        elif allele.lettered:
            met[number] = position in changed
            strand, strand_alt = ref.translate(COMPLEMENT), alt.translate(COMPLEMENT)
            kind[number] = MIRRORED if strand == alt else SNV
            if strand != alt:
                ways += [(OTHER_STRAND, strand, strand_alt), (OTHER_STRAND_TURNED, strand_alt, strand)]
        else:
            kind[number], both[number] = LONG if abs(len(ref) - len(alt)) >= COMMUNITY_SV_MINIMUM_LENGTH else INDEL, (position, alt, ref) in wanted
        for way, first, second in ways:
            held = places.get((position, first, second), [])
            place = next((place for place in held if allele.spelled and other[place].spelled or _agree(allele, other[place])), None)
            # Where the other file has a third allele, whoever doesn't have the one it counts may have that, and not the model's.
            if place is None or (way in (TURNED, OTHER_STRAND_TURNED) and there[position] > 1):
                continue
            held.remove(place)
            row[number], how[number] = place, way
            if facts is not None and facts.codes:
                each[number] = facts.codes / other[place].facts.codes
            break

    # What is left may be there with letters in place of its alleles, in the one file or in the other.
    left = [number for number in np.flatnonzero((row < 0) & (kind != COPY_NUMBER)).tolist() if own[number].facts is not None or own[number].lettered]
    asked, taken = {_place(own[number]) for number in left}, set(row.tolist())
    beside: dict[int, list[int]] = {}
    for place, allele in enumerate(other):
        if _place(allele) in asked and place not in taken:
            beside.setdefault(_place(allele), []).append(place)
    for number in left:
        held = beside.get(_place(own[number]), [])
        place = next((place for place in held if _lettered(own[number], other[place]) and _agree(own[number], other[place])), None)
        if place is None:
            continue
        held.remove(place)
        own_letters[number] = own[number].lettered
        two = own[number] if own[number].lettered else other[place]
        row[number], how[number], letters[number] = place, SAME, two.ref + two.alt
        kind[number], met[number] = SYMBOLIC if own[number].lettered else kind[number], False
    return Ways(row, how, kind, both, met, each, letters, own_letters)


def _place(allele: Allele) -> int:
    """Where its own file has it."""
    return allele.position if allele.facts is None else allele.facts.place


def _lettered(own: Allele, other: Allele) -> bool:
    """Whether the one can be a structural variant for which the other has only letters."""
    facts = other.facts if own.lettered else own.facts
    return own.lettered != other.lettered and facts is not None and facts.codes is None


def ways(records: Iterable[tuple[str, list[Allele]]], others: Iterator[tuple[str, list[Allele]]]) -> Ways:
    """How the ``records`` are among the ``others``, both a chromosome after the other in ascending order."""
    start, alleles, there = 0, list[Allele](), 0
    parts = [_find([], [])]
    for chromosome, own in records:
        while there < CHROMOSOMES[chromosome]:
            start += len(alleles)
            name, alleles = next(others, (chromosome, []))
            there = CHROMOSOMES[name]
        row, *rest = _find(own, alleles if there == CHROMOSOMES[chromosome] else [])
        parts.append((np.where(row >= 0, row + start, -1), *rest))
    return Ways(*(np.concatenate(part) for part in zip(*parts, strict=True)))


def _carried_by(sites: Path, store: DosageStore, build: str | None) -> I64Array:
    """How many chromosomes the people of ``store`` have at each record of ``sites``: two each, but on X outside its shared ends a man has one."""
    own = [(CHROMOSOMES[name], np.array([allele.position for allele in alleles], dtype=np.int64)) for name, alleles in chromosomes(sites)]
    carried = [np.full(places.size, 2 * store.n_samples) for _chromosome, places in own]
    if build and (store.root / X_FILE).exists():
        copies = sum(map(int, read_table(store.root / X_FILE)["copies"]))
        for (chromosome, places), count in zip(own, carried, strict=True):
            if chromosome == X:
                count[outside_the_ends(places, build)] = copies
    return np.concatenate([np.zeros(0, dtype=np.int64), *carried])


def _unlisted(found: Found, frequency: F64Array, nobody: BoolArray, carried: I64Array) -> F64Array:
    """For each record that the other file lacks, the chance that it was looked for there and left out because none of the chromosomes ``carried`` there has the ALT allele, whose ``frequency`` is known where the
    model was fitted, NaN for a record that no model reads. Of each kind of records some part is looked for in a file at all, and some part of what ``nobody`` has is listed all the same. Both
    follow from the records that are there, those with the allele and those without, beside how many of each are to be expected among so many chromosomes."""
    chance, without = np.zeros(found.row.size), (1.0 - frequency) ** carried
    for kinds in ((SNV, MIRRORED), (INDEL,), (LONG, SYMBOLIC)):
        own = np.isin(found.kind, kinds) & np.isfinite(frequency) & ~found.uncertain
        there = own & (found.row >= 0)
        with_allele, none = (1.0 - without[own]).sum(), without[own].sum()
        looked_for = min(1.0, np.count_nonzero(there & ~nobody) / with_allele) if with_allele > 0 else 0.0
        listed = min(1.0, np.count_nonzero(there & nobody) / (looked_for * none)) if looked_for * none > 0 else 1.0
        silent = looked_for * (1.0 - listed) * without[own & ~there]
        chance[own & ~there] = np.divide(silent, silent + 1.0 - looked_for, out=np.zeros_like(silent), where=silent > 0)
    return chance


class Further(NamedTuple):
    """How a variant differs in each of the other store's people from how it does in the fit's, [2, people], in the fit's variances of it: first for one of which its neighbours tell nothing, then for one that they tell fully. By how much
    more its distance from what they tell varies, ``untold``, and by how much more its distance from the fit's mean does, ``whole``. ``measured``: on how many variants with neighbours that was seen."""

    untold: F64Array
    whole: F64Array
    measured: int


def _drawn_together(kinds: F64Array, pull: F64Array) -> F64Array:
    """Each person's two numbers [2, people], from the least squares of what is measured on 1 - t and t, the ``kinds`` [halves, 2, 2], as sums of their products over each half of the variants, and ``pull`` [halves, 2, people] those with
    what is measured. One variant of either kind that is as in the fit counts with them, so that a few variants don't say much.

    So few variants leave much to chance in one person. How much, the two halves of the genome say, for what is a person's own is the same in both. How the people's own numbers are spread, one group or several, is then what explains the
    numbers found best (the most likely law of any shape, by expectation and maximization), and a person's number is what is to be expected under it. So people who differ by chance alone get one number, and a group of its own keeps its own."""
    first, second, both = (np.linalg.solve(table + np.eye(2), right) for table, right in ((kinds[0], pull[0]), (kinds[1], pull[1]), (kinds.sum(axis=0), pull.sum(axis=0))))
    own = both.copy()
    for number, (found, chance) in enumerate(zip(both, 0.5 * np.std(first - second, axis=1))):
        if chance > 0.0 and np.ptp(found) > 0.0:
            levels = np.linspace(found.min(), found.max(), _LEVELS)
            people = np.bincount(np.rint((found - levels[0]) / (levels[1] - levels[0])).astype(np.int64), minlength=_LEVELS) / found.size
            taken = np.flatnonzero(people)
            likely, share = np.exp(-0.5 * np.square((levels[taken, None] - levels) / chance)), np.full(_LEVELS, 1.0 / _LEVELS)
            for _round in range(_ROUNDS):
                share *= (people[taken] / (likely @ share)) @ likely
            own[number] = np.interp(found, levels[taken], (likely @ (share * levels)) / (likely @ share))
    return own


def further_off(neighbours: Neighbours, found: Found, means: F64Array, scales: F64Array, store: DosageStore) -> Further:
    """How far the ``neighbours`` are off in each person of the other ``store``. It is measured on variants that are there, with those of their neighbours that are, in the units of the ``means`` and ``scales`` of the model's records, NaN for one that it
    doesn't read.

    If z is the variant and w x what the neighbours tell, with the share t told in the fit's people, z - w x has the variance 1 - t there. In people in whom z varies by a more, and goes with w x only r times as closely, it has
    1 + a - 2 r t + t = (1 - t) + a + 2 (1 - r) t, which is more by something linear in t. So two numbers are enough for a person. A range never gets narrower by them.

    Each variant counts by how surely it says it. Where one copy makes g standard deviations, z^2 has the variance g^2 - 1 in the fit's people (Hardy-Weinberg), and one over that is its weight. A copy of a record that hardly varied
    among them is a hundred deviations or more, and one new carrier would otherwise outweigh everything else."""
    there = (found.row >= 0) & np.isfinite(means)
    # Where nothing is missing nobody stands in for anything.
    asked = neighbours.rows[there[neighbours.rows] & np.any((found.row < 0) & np.isfinite(means))]
    if asked.size > GAUGES:
        asked = asked[np.linspace(0, asked.size - 1, GAUGES).astype(np.int64)]
    beside, weights, told = neighbours.tell(asked, there)
    kinds, tables, pull = np.stack([1.0 - told, told]), np.zeros((2, 2, 2)), np.zeros((2, 2, 2, store.n_samples))
    copy = np.asarray(store.variant_table.codes_per_unit)[found.row[asked]] * found.each[asked] / scales[asked]
    # A variant at one half has 1. None has more, not even one that everybody has twice or not at all, of which z^2 would be sure.
    counts = 1.0 / np.maximum(copy**2 - 1.0, 1.0)
    reader = StoreRowReader(store)
    for first in range(0, asked.size, _MEASURED_AT_ONCE):
        own = np.arange(first, min(first + _MEASURED_AT_ONCE, asked.size))
        rows = np.unique(np.concatenate([found.row[asked[own]], found.row[beside[own][weights[own] != 0.0]]]))
        codes = reader.read(rows)

        def standard(record: int) -> NDArray:
            signed = codes[np.searchsorted(rows, found.row[record])] * np.float32(found.each[record]) - np.float32(SIGNED_CODE_OFFSET)
            return ((-signed if found.turned[record] else signed) - np.float32(means[record])) / np.float32(scales[record])

        for number in own.tolist():
            half, kind, counted = int(2 * number >= asked.size), kinds[:, number], counts[number] * kinds[:, number]
            off = standard(int(asked[number]))
            tables[half] += np.outer(counted, kind)
            pull[1, half] += counted[:, None] * (np.square(off, dtype=np.float64) - 1.0)
            for near, weight in zip(beside[number].tolist(), weights[number].tolist()):
                if weight:
                    off -= np.float32(weight) * standard(near)
            pull[0, half] += counted[:, None] * (np.square(off, dtype=np.float64) - kind[0])
    return Further(np.maximum(_drawn_together(tables, pull[0]), 0.0), _drawn_together(tables, pull[1]), np.count_nonzero(told))


def moved(scoring: ScoringModel, found: Found, unlisted: F64Array, neighbours: Neighbours, untold: F64Array | None) -> tuple[ScoringModel, F64Array]:
    """A trait's model on the other store's records, and the part of its score's variance that each of its own records takes away at most, 0 for one that is there. The ``neighbours`` of a missing record
    that are there take over its effect as far as they tell it (``neighbours``); of the rest it counts as if no other said anything about it. ``untold``: how much further off they are in each of the other
    store's people (``Further``), None where the records are for nobody in particular."""
    rows, means, scales = scoring.store_rows, scoring.signed_means, scoring.signed_scales
    row = found.row[rows]
    there, lacking = np.flatnonzero(row >= 0), np.flatnonzero(row < 0)
    there = there[np.argsort(row[there])]
    turned, each = found.turned[rows[there]], found.each[rows[there]]
    sign, law = np.where(turned, -1.0, 1.0), scoring.posterior_draws.subset(there)
    own = sign * means[there]
    chance, at_none = unlisted[rows[lacking]], (-SIGNED_CODE_OFFSET - means[lacking]) / scales[lacking]
    present = np.zeros(found.row.size, dtype=bool)
    present[rows[there]] = True
    beside, weights, told = neighbours.tell(rows[lacking], present)
    kinds = (1.0 - chance) * np.stack([1.0 - told, told])
    # Where nobody has the variant its genotype is known, and the neighbours have nothing to add.
    weights, told = weights * (1.0 - chance)[:, None], told * (1.0 - chance)
    place = np.zeros(found.row.size, dtype=np.int64)
    place[rows[there]] = np.arange(there.size)
    onto, (told_by, which) = place[beside], np.nonzero(weights)
    coefficients, effects = scoring.coefficients[there], np.array(law.effects, dtype=np.float32)
    np.add.at(coefficients, onto[told_by, which], weights[told_by, which] * scoring.coefficients[lacking[told_by]])
    for part in np.array_split(np.arange(told_by.size), -(-told_by.size // _AT_ONCE)) if told_by.size else ():
        own_part, its = told_by[part], which[part]
        np.add.at(effects, onto[own_part, its], (weights[own_part, its, None] * scoring.posterior_draws.effects[lacking[own_part]]).astype(np.float32))
    expected = chance * at_none
    constant = np.zeros(1 + scoring.draw_count)
    constant[0] = scoring.coefficients[lacking] @ expected
    for part in np.array_split(np.arange(lacking.size), -(-lacking.size // _AT_ONCE)) if lacking.size else ():
        constant[1:] += np.asarray(scoring.posterior_draws.effects[lacking[part]], dtype=np.float64).T @ expected[part]
    unknown = np.zeros(rows.size)
    unknown[lacking] = (1.0 - chance) * (1.0 - told + chance * at_none**2)
    square = scoring.coefficients**2
    lost, whole = square * unknown, float(square.sum())
    between_people, strays = float(lost.sum()), None
    if untold is not None:
        strays = (kinds @ (square + scoring.posterior_draws.variance)[lacking]) @ untold
        lost[lacking] += square[lacking] * (untold.mean(axis=1) @ kinds)
    return replace(
        scoring, store_rows=row[there], signed_means=np.where(each == 1.0, own, (own + SIGNED_CODE_OFFSET) / each - SIGNED_CODE_OFFSET), signed_scales=scales[there] / each,
        coefficients=sign * coefficients, constant=constant, missing_variance=scoring.missing_variance + between_people + float(scoring.posterior_draws.variance @ unknown), strays=strays,
        # For a yes/no trait it already holds how uncertain all effects are, and lacks how much the missing records differ between people.
        genetic_variance=scoring.genetic_variance + (between_people if scoring.trait_type == TraitType.BINARY else 0.0),
        posterior_draws=replace(
            law, effects=effects * sign[:, None].astype(np.float32), mean=law.mean * sign, positive=np.where(turned, 1.0 - law.positive, law.positive),
            genes=None if law.genes is None else replace(law.genes, weight=law.genes.weight * sign[law.genes.member]),
        ),
    ), lost / whole if whole else lost


def _turns(there: Ways, frequency: F64Array, store: DosageStore) -> F64Array:
    """For ``Ways.found``: how likely each record that has only letters in one of the files is turned round, by how common each allele is where the model was fitted, the ``frequency``, and in the store."""
    chance, used = np.full(there.row.size, np.nan), (there.row >= 0) & (frequency > 0.0) & (frequency < 1.0)
    asked, known = np.flatnonzero(used & (there.letters != "")), np.flatnonzero(used & (there.kind == SNV))
    if asked.size:
        shares = np.asarray(store.variant_table.sum_code) / (MAXIMUM_CODE * store.n_samples)
        own, theirs, seen = frequency[asked], shares[there.row[asked]], shares[there.row[known]]
        far = apart(frequency[known], np.where(there.turned[known], 1.0 - seen, seen), store.n_samples)
        chance[asked] = chance_turned(there.letters[asked], there.own_letters[asked], own, theirs, store.n_samples, far)
    return chance


def carried_over(model: FittedModel, sites: Path, store: DosageStore, other: Path, neighbours: Neighbours | None) -> tuple[FittedModel, list[str]]:
    """``model``, fitted on the store with these ``sites``, on the records of ``store``, whose own are ``other``; and what a person should know about it. The model's ``neighbours`` stand in for records that are missing, None where its fit kept none. The model as it is where both
    stores have the same records; ``artifact.predict`` then says whether they are the same alleles."""
    layout = sites_digest(store.root)
    if layout == model.provenance.sites_digest:
        return model, []
    for listed in (sites, other):
        if not listed.exists():
            raise InputError(
                f"{listed.parent} has no {listed.name}, the list of its variants with their alleles, so nobody can tell which variants {store.root} shares with the store of the fit. "
                "`sv-pgs import` writes it: import both stores' files with it, and fit again if the fit's store has none."
            )
    own, theirs = _build(sites), _build(other)
    if own and theirs and own != theirs:
        raise InputError(
            f"{store.root} is of the genome build {theirs} and the model of {own}, where the same variants have other positions. Bring the new people's files to {own}, for example with "
            "CrossMap, and import them again."
        )
    there = ways(chromosomes(sites), chromosomes(other))
    if not there.one_build:
        raise InputError(f"{other.parent} has {np.count_nonzero(there.row >= 0):,} of the model's {there.row.size:,} records. Records are found by chromosome, position and alleles: are both on the same genome build?")
    means, scales = np.full((2, there.row.size), np.nan)
    for scoring in model.scoring:
        means[scoring.store_rows], scales[scoring.store_rows] = scoring.signed_means, scoring.signed_scales
    frequency = (means + SIGNED_CODE_OFFSET) / (2.0 * CODES_PER_DOSAGE)
    found = there.found(_turns(there, frequency, store))
    sums, used = np.asarray(store.variant_table.sum_code), found.row >= 0
    nobody = np.zeros(found.row.size, dtype=bool)
    nobody[used] = sums[found.row[used]] == np.where(found.turned[used], MAXIMUM_CODE * store.n_samples, 0)
    unlisted = _unlisted(found, frequency, nobody, _carried_by(sites, store, theirs))
    kept = neighbours or Neighbours.none()
    further = further_off(kept, found, means, scales, store)
    scorings, lost = zip(*(moved(scoring, found, unlisted, kept, further.untold) for scoring in model.scoring), strict=True)
    provenance = replace(model.provenance, sites_digest=layout)
    return replace(model, scoring=scorings, provenance=provenance), _said(model, there, found, unlisted, lost, neighbours, further)


def _said(model: FittedModel, there: Ways, found: Found, unlisted: F64Array, lost: tuple[F64Array, ...], neighbours: Neighbours | None, further: Further) -> list[str]:
    """How many of the records that a model reads are there, turned round and missing, and what that costs."""
    read = np.zeros(found.row.size, dtype=bool)
    for scoring in model.scoring:
        read[scoring.store_rows] = True
    used, structural = read & (found.row >= 0), np.isin(found.kind, (LONG, SYMBOLIC, COPY_NUMBER))
    lines = [f"{used.sum():,} of the {read.sum():,} records that the model reads are in these files, {(used & structural).sum():,} of its {(read & structural).sum():,} structural variants among them"]
    if turned := np.count_nonzero(found.turned & read):
        lines.append(f"{turned:,} of them count the other allele there, and were turned round")
    if lettered := np.count_nonzero(used & (there.letters != "")):
        two = there.letters[np.flatnonzero(used & (there.letters != ""))[0]]
        lines.append(f"{lettered:,} structural variants have letters such as {two[0]} and {two[1]} for their alleles. They were found by position and by ID or length, and which letter is the variant by how common it is")
    if uncertain := np.count_nonzero(found.uncertain & read):
        lines.append(f"{uncertain:,} more are there, {np.count_nonzero(found.uncertain & read & structural):,} of them structural variants, but not which of their two alleles is counted, so they are taken as missing")
    if silent := round(float(unlisted.sum())):
        lines.append(f"about {silent:,} of the missing ones were probably left out because nobody here has them, and are counted like that")
    if any(parts.any() for parts in lost):
        if neighbours is None:
            lines.append("This model was fitted before a fit kept which records tell a missing one. Fit again, and those beside it will carry most of what is missing")
        elif (told := neighbours.tell(np.flatnonzero(read & (found.row < 0)), used)[2]).any():
            share = float(told[told > 0.0].mean())
            kinds = np.array([1.0 - share, share])
            here = np.clip(1.0 - (kinds[0] + kinds @ further.untold) / np.maximum(1.0 + kinds @ further.whole, _APART), 0.0, 1.0)
            # One in ten as well as half: a few people of another ancestry than the others then show, and a single odd one doesn't.
            tenth, half = np.quantile(here, (0.1, 0.5))
            carried = f"for {np.count_nonzero(told):,} of the missing ones the records beside them carry part of the effect, {100.0 * share:.0f}% of its variance in the people of the fit"
            lines.append(carried + (
                f". Here it is {100.0 * half:.0f}% for half of the people, and {100.0 * tenth:.0f}% or less for one in ten, measured on {further.measured:,} variants that these files have. Everybody's range is as wide as that makes it"
                if further.measured else ". How much it is in these people can't be measured, because no variant is there together with those beside it"
            ))
            # Half as much is between the .69 to .76 that a fit on Europeans brings back in people from four parts of the world and the .30 in Africans (1000 Genomes, chromosome 22).
            if tenth < 0.5 * share:
                lines.append("That is less than half, as for people of another ancestry than those of the fit. If they are, a fit that has people of theirs too brings back about as much for them as for the others")
    for name, scoring, parts in zip(model.model_names, model.scoring, lost, strict=True):
        without = structural[scoring.store_rows] & (found.row[scoring.store_rows] < 0)
        carried = f"at least {max(0, math.floor(100.0 * (1.0 - parts.sum())))}%" if parts.any() else "all"
        missing = f". The {np.count_nonzero(without):,} structural variants that are missing carry at most {min(100, math.ceil(100.0 * parts[without].sum()))}%" if without.any() else ""
        lines.append(f"{name}: the records that are there carry {carried} of the score's variance{missing}")
    if any(parts.any() for parts in lost):
        lines.append("For the rest everybody gets what is expected, and the range is wider by it")
        absent = read & (found.row < 0) & ~found.uncertain
        if (absent & ~structural).any():
            lines.append("Imputing the genotypes first, on a public panel, brings most small variants back")
        if (absent & structural).any():
            lines.append("Missing structural variants have to come from a file that has them. `sv-pgs import` reads several files of the same people together, and `--svs` tells it the type and the length of those for which a file has none")
    return lines
