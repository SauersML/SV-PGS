"""A fitted model on another store's records, so that it scores people whose genotypes come from other files than the ones it was fitted on.

A record is the same one if its position and alleles are, both without the bases that the two alleles share (``shortest``), so one ALT allele of several has the form of a record
of its own. An allele without a sequence, such as <DEL>, also needs the same end or length, or the same ID, and none that contradicts; a structural variant that is only near is another.

Which allele a file counts can differ: PLINK puts the rarer one first, and an array may name the other strand. Whether a file does so shows in its SNVs whose alleles aren't
each other's complement, where the four cases look different. The model's A>G is there as

    A>G  as it is        G>A  turned round        T>C  on the other strand        C>T  both.

An A>T or C>G looks turned round on the other strand, so it counts only if no such SNV came from there, and turned round only if such SNVs are. An insertion and the deletion of the
same bases, A>AT and AT>A, are two variants: turned round is one of them only if such SNVs are, and if the model's store doesn't have both.

A score is linear in the codes, so the model moves and no genotype is written again. With x = (s - mean) / scale of the model's signed code s = code - 127, a record turned round has
the code 254 - code, and so -s: its effect and its mean change sign. A copy number has other codes per copy in another store, which its mean and scale take up.

A record that isn't there gets what is expected of it. That is the mean of the people the model was fitted on, x = 0, unless the file leaves out what nobody in it has (``_unlisted``), as
the usual list of one person's variants does: then it is likely that nobody has the ALT allele. What stays unknown makes the score's range wider.
Each missing record counts there as if it were alone. Linked ones that are there carry much of what it does, so the range is rather too wide than too narrow."""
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
from sv_pgs.code_arrays import MAXIMUM_CODE
from sv_pgs.config import InputError, TraitType
from sv_pgs.dosage_store import CODES_PER_DOSAGE, DosageStore
from sv_pgs.fast_scoring import SIGNED_CODE_OFFSET, ScoringModel
from sv_pgs.genotype_files import CODES, NOT_STATED
from sv_pgs.variant_typing import COMMUNITY_SV_MINIMUM_LENGTH

ABSENT, SAME, TURNED, OTHER_STRAND, OTHER_STRAND_TURNED = range(5)
"""How the other file has a record."""
SNV, MIRRORED, INDEL, LONG, SYMBOLIC, COPY_NUMBER = range(6)
"""An SNV; one whose alleles are each other's complement; other alleles with a sequence, whose lengths differ by less than an SV's, or by as much; those without a sequence; and how many
copies of a piece somebody has."""
COMPLEMENT = str.maketrans("ACGT", "TGCA")
_AT_ONCE = 65_536
"""Records whose draws are summed at once."""


class Facts(NamedTuple):
    """What else tells an allele without a sequence."""

    end: int | None
    length: int | None
    identifier: str
    codes: int | None
    """A copy number's codes per copy in its store."""


class Allele(NamedTuple):
    """A record as it is looked for: where it is and its two alleles, "" for the sequence beside one without a sequence, which has ``facts``."""

    position: int
    ref: str
    alt: str
    facts: Facts | None


def shortest(position: int, ref: str, alt: str) -> tuple[int, str, str]:
    """The same change without the bases that both alleles have at their end, and then at their start; each keeps one."""
    most, last = min(len(ref), len(alt)) - 1, 0
    while last < most and ref[-1 - last] == alt[-1 - last]:
        last += 1
    most, first = most - last, 0
    while first < most and ref[first] == alt[first]:
        first += 1
    return position + first, ref[first : len(ref) - last], alt[first : len(alt) - last]


def _allele(fields: list[str]) -> Allele:
    _chromosome, position, identifier, ref, alt, _quality, _filter, info = fields
    if not (ref + alt).isalpha():  # <DEL>, or a breakend such as N[chr2:321682[
        end, length, codes = (int(found[1]) if (found := re.search(rf"(?:^|;){name}=(\d+)", info)) else None for name in ("END", "SVLEN", CODES))
        # A breakend's allele names both of its ends. An insertion ends where it begins, which says no more than its position.
        facts = Facts(None, None, "", None) if re.search(r"[\[\]]", ref + alt) else Facts(None if end == int(position) else end, length, identifier, codes)
        return Allele(int(position), *("" if allele.isalpha() else allele for allele in (ref, alt)), facts)
    return Allele(*shortest(int(position), ref.upper(), alt.upper()), None)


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


def _number(chromosome: str) -> int:
    return int(chromosome.removeprefix("chr"))


def _agree(facts: Facts, other: Facts | None) -> bool:
    """Whether two records at the same place with the same allele without a sequence are one: something says so, and neither the end nor the length says no."""
    if other is None or (facts.codes is None) != (other.codes is None):
        return False
    known = [one == two for one, two in zip(facts[:2], other[:2]) if one is not None and two is not None]
    # The import makes an ID from the place, the kind and the length where a file has none: without a length it says no more than the place.
    return all(known) and (bool(known) or facts.identifier == other.identifier and not facts.identifier.endswith(":nan"))


@dataclass(frozen=True)
class Found:
    """For each record of the model's store: its ``row`` in the other one, -1 where it isn't there, whether it is ``turned`` round there, its ``kind``, whether it is there but its
    order is ``uncertain``, so that it counts as missing, and how many codes the model's store has for ``each`` of the other's, 1 but for copy numbers."""

    row: I64Array
    turned: BoolArray
    kind: NDArray
    uncertain: BoolArray
    each: F64Array


def _find(own: list[Allele], other: list[Allele]) -> tuple[I64Array, NDArray, NDArray, BoolArray, BoolArray, F64Array]:
    """For each of a chromosome's records its place among the ``other`` file's, how it is there, its kind, whether the model's store also has it turned round, whether it is an SNV
    where the other file has one, and ``Found.each``."""
    places: dict[tuple[int, str, str], list[int]] = {}
    for place, allele in enumerate(other):
        places.setdefault(allele[:3], []).append(place)
    changed = {allele.position for allele in other if len(allele.ref) == len(allele.alt) == 1}
    there, wanted = Counter(allele.position for allele in other), {allele[:3] for allele in own}
    row, how, kind = np.full(len(own), -1, dtype=np.int64), np.zeros(len(own), dtype=np.int8), np.empty(len(own), dtype=np.int8)
    both, met, each = np.zeros(len(own), dtype=bool), np.zeros(len(own), dtype=bool), np.ones(len(own))
    for number, (position, ref, alt, facts) in enumerate(own):
        ways = [(SAME, ref, alt), (TURNED, alt, ref)]
        if facts is not None:
            kind[number] = COPY_NUMBER if facts.codes else SYMBOLIC
        elif len(ref) == len(alt) == 1:
            met[number] = position in changed
            strand, strand_alt = ref.translate(COMPLEMENT), alt.translate(COMPLEMENT)
            kind[number] = MIRRORED if strand == alt else SNV
            if strand != alt:
                ways += [(OTHER_STRAND, strand, strand_alt), (OTHER_STRAND_TURNED, strand_alt, strand)]
        else:
            kind[number], both[number] = LONG if abs(len(ref) - len(alt)) >= COMMUNITY_SV_MINIMUM_LENGTH else INDEL, (position, alt, ref) in wanted
        for way, first, second in ways:
            held = places.get((position, first, second), [])
            place = next((place for place in held if facts is None or _agree(facts, other[place].facts)), None)
            # Where the other file has a third allele, whoever doesn't have the one it counts may have that, and not the model's.
            if place is None or (way in (TURNED, OTHER_STRAND_TURNED) and there[position] > 1):
                continue
            held.remove(place)
            row[number], how[number] = place, way
            if facts is not None and facts.codes:
                each[number] = facts.codes / other[place].facts.codes
            break
    return row, how, kind, both, met, each


class Ways(NamedTuple):
    """How each of some records is there among others: its ``row`` there, -1 for none, ``how``, its ``kind``, whether the records also have it turned round, whether it is an SNV where the others have
    one, and ``Found.each``."""

    row: I64Array
    how: NDArray
    kind: NDArray
    both: BoolArray
    met: BoolArray
    each: F64Array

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

    def found(self) -> Found:
        turned = self.turned
        uncertain = (self.row >= 0) & (((self.kind == MIRRORED) & (self.other_strand > 0.0)) | (np.isin(self.kind, (MIRRORED, INDEL, LONG)) & (turned if self.in_order else self.both)))
        return Found(np.where(uncertain, -1, self.row), turned & ~uncertain, self.kind, uncertain, self.each)


def ways(records: Iterable[tuple[str, list[Allele]]], others: Iterator[tuple[str, list[Allele]]]) -> Ways:
    """How the ``records`` are among the ``others``, both a chromosome after the other in ascending order."""
    start, alleles, there = 0, list[Allele](), 0
    parts = [_find([], [])]
    for chromosome, own in records:
        while there < _number(chromosome):
            start += len(alleles)
            name, alleles = next(others, (chromosome, []))
            there = _number(name)
        row, *rest = _find(own, alleles if there == _number(chromosome) else [])
        parts.append((np.where(row >= 0, row + start, -1), *rest))
    return Ways(*(np.concatenate(part) for part in zip(*parts, strict=True)))


def find(sites: Path, other: Path) -> Found:
    """The records of the store with these ``sites`` in the one with the ``other``."""
    there = ways(chromosomes(sites), chromosomes(other))
    if not there.one_build:
        raise InputError(f"{other.parent} has {np.count_nonzero(there.row >= 0):,} of the model's {there.row.size:,} records. Records are found by chromosome, position and alleles: are both on the same genome build?")
    return there.found()


def _unlisted(found: Found, frequency: F64Array, nobody: BoolArray, people: int) -> F64Array:
    """For each record that the other file lacks, the chance that it was looked for there and left out because none of its ``people`` has the ALT allele, whose ``frequency`` is known where the
    model was fitted, NaN for a record that no model reads. Of each kind of records some part is looked for in a file at all, and some part of what ``nobody`` has is listed all the same. Both
    follow from the records that are there, those with the allele and those without, beside how many of each are to be expected among so many people."""
    chance, without = np.zeros(found.row.size), (1.0 - frequency) ** (2 * people)
    for kinds in ((SNV, MIRRORED), (INDEL,), (LONG, SYMBOLIC)):
        own = np.isin(found.kind, kinds) & np.isfinite(frequency) & ~found.uncertain
        there = own & (found.row >= 0)
        with_allele, none = (1.0 - without[own]).sum(), without[own].sum()
        looked_for = min(1.0, np.count_nonzero(there & ~nobody) / with_allele) if with_allele > 0 else 0.0
        listed = min(1.0, np.count_nonzero(there & nobody) / (looked_for * none)) if looked_for * none > 0 else 1.0
        silent = looked_for * (1.0 - listed) * without[own & ~there]
        chance[own & ~there] = np.divide(silent, silent + 1.0 - looked_for, out=np.zeros_like(silent), where=silent > 0)
    return chance


def moved(scoring: ScoringModel, found: Found, unlisted: F64Array) -> tuple[ScoringModel, float]:
    """A trait's model on the other store's records, and the part of its score's variance that they carry at least: a missing record counts as if no other said anything about it, but
    linked ones that are there carry much of it."""
    rows, means, scales = scoring.store_rows, scoring.signed_means, scoring.signed_scales
    row = found.row[rows]
    there, lacking = np.flatnonzero(row >= 0), np.flatnonzero(row < 0)
    there = there[np.argsort(row[there])]
    turned, each = found.turned[rows[there]], found.each[rows[there]]
    sign, law = np.where(turned, -1.0, 1.0), scoring.posterior_draws.subset(there)
    own = sign * means[there]
    chance, at_none = unlisted[rows[lacking]], (-SIGNED_CODE_OFFSET - means[lacking]) / scales[lacking]
    expected = chance * at_none
    constant = np.zeros(1 + scoring.draw_count)
    constant[0] = scoring.coefficients[lacking] @ expected
    for part in np.array_split(np.arange(lacking.size), -(-lacking.size // _AT_ONCE)) if lacking.size else ():
        constant[1:] += np.asarray(scoring.posterior_draws.effects[lacking[part]], dtype=np.float64).T @ expected[part]
    unknown = np.zeros(rows.size)
    unknown[lacking] = (1.0 - chance) * (1.0 + chance * at_none**2)
    square = scoring.coefficients**2
    lost, whole = float(square @ unknown), float(square.sum())
    return replace(
        scoring, store_rows=row[there], signed_means=np.where(each == 1.0, own, (own + SIGNED_CODE_OFFSET) / each - SIGNED_CODE_OFFSET), signed_scales=scales[there] / each,
        coefficients=sign * scoring.coefficients[there], constant=constant, missing_variance=scoring.missing_variance + lost + float(scoring.posterior_draws.variance @ unknown),
        # For a yes/no trait it already holds how uncertain all effects are, and lacks how much the missing records differ between people.
        genetic_variance=scoring.genetic_variance + (lost if scoring.trait_type == TraitType.BINARY else 0.0),
        posterior_draws=replace(law, effects=law.effects * sign[:, None].astype(np.float32), mean=law.mean * sign, positive=np.where(turned, 1.0 - law.positive, law.positive)),
    ), 1.0 - lost / whole if whole else 1.0


def carried_over(model: FittedModel, sites: Path, store: DosageStore, other: Path) -> tuple[FittedModel, list[str]]:
    """``model``, fitted on the store with these ``sites``, on the records of ``store``, whose own are ``other``; and what a person should know about it. The model as it is where both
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
    found = find(sites, other)
    frequency = np.full(found.row.size, np.nan)
    for scoring in model.scoring:
        frequency[scoring.store_rows] = (scoring.signed_means + SIGNED_CODE_OFFSET) / (2.0 * CODES_PER_DOSAGE)
    sums, there = np.asarray(store.variant_table.sum_code), found.row >= 0
    nobody = np.zeros(found.row.size, dtype=bool)
    nobody[there] = sums[found.row[there]] == np.where(found.turned[there], MAXIMUM_CODE * store.n_samples, 0)
    unlisted = _unlisted(found, frequency, nobody, store.n_samples)
    scorings, carried = zip(*(moved(scoring, found, unlisted) for scoring in model.scoring), strict=True)
    provenance = replace(model.provenance, sites_digest=layout)
    return replace(model, scoring=scorings, provenance=provenance), _said(model.model_names, found, np.isfinite(frequency), unlisted, carried)


def _said(names: tuple[str, ...], found: Found, read: BoolArray, unlisted: F64Array, carried: tuple[float, ...]) -> list[str]:
    """How many of the records that a model reads are there, turned round and missing, and what that costs."""
    there, structural = read & (found.row >= 0), np.isin(found.kind, (LONG, SYMBOLIC, COPY_NUMBER))
    lines = [f"{there.sum():,} of the {read.sum():,} records that the model reads are in these files, {(there & structural).sum():,} of its {(read & structural).sum():,} structural variants among them"]
    if turned := np.count_nonzero(found.turned & read):
        lines.append(f"{turned:,} of them count the other allele there, and were turned round")
    if uncertain := np.count_nonzero(found.uncertain & read):
        lines.append(f"{uncertain:,} more are there, but not which of their two alleles is counted, so they are taken as missing")
    if silent := round(float(unlisted.sum())):
        lines.append(f"about {silent:,} of the missing ones were probably left out because nobody here has them, and are counted like that")
    lines += [f"{name}: the records that are there carry {'all' if part == 1.0 else f'at least {math.floor(100.0 * part)}%'} of the score's variance" for name, part in zip(names, carried)]
    if min(carried) < 1.0:
        lines.append("For the rest everybody gets what is expected, and the range is wider by it. Imputing the genotypes first, on a public panel, brings most small variants back")
    return lines
