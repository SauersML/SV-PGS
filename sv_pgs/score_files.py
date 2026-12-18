"""A published score's file, and what it says of a store's records.

The file is one of the PGS Catalog, as it is downloaded, or a table with the same columns: chr_name, chr_position, effect_allele, other_allele and effect_weight, above them lines such as #genome_build=GRCh38.
The Catalog has each score twice, on the build of its study and with harmonized places, hm_chr and hm_pos, on the build that #HmPOS_build names. Those are taken that are on the store's build. Places are
never moved from one build to another here.

A variant is found by its place and both alleles, as a model's records are in another store (``other_records``): the effect of one that the store counts by its other allele changes its sign. Many files
name the effect allele alone. Then the store tells the other one of an SNV, if it has only one there that has the effect allele, on either strand. What the Catalog itself infers is a list of all known
alleles, or nothing where a study named the other strand.

Whether an SNV with the alleles A and T or C and G is named by the other strand doesn't show. The others tell how likely that is: the chance p is their share that is, with one more
counted as the file writes it, so that a single one doesn't turn all the rest. The effect of such a variant is what the file says with the chance 1 - p, and its opposite with p. So it counts for what is to
be expected of it, 1 - 2p of its weight.

What isn't there, has no place, or isn't an effect of each copy adds nothing, and ``PublishedScore.said`` tells how many these are."""
from __future__ import annotations

import csv
import gzip
import hashlib
import itertools
import math
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO

import numpy as np

from sv_pgs._typing import F64Array, I64Array
from sv_pgs.config import InputError
from sv_pgs.finished import NOT_STATED
from sv_pgs.dosage_store import CHROMOSOME_NAMES
from sv_pgs.genotype_files import chromosome_of
from sv_pgs.other_records import COMPLEMENT, MIRRORED, SNV, Allele, chromosomes, shortest, ways
from sv_pgs.tables import MISSING
from sv_pgs.x_copies import X, outside_the_ends

_BUILDS = {"grch38": "GRCh38", "hg38": "GRCh38", "grch37": "GRCh37", "hg19": "GRCh37"}
"""The builds of the Catalog's harmonized files, by the names that files give them."""
_PLACES = (("hmpos_build", "hm_chr", "hm_pos"), ("genome_build", "chr_name", "chr_position"), ("original_genome_build", "chr_name", "chr_position"))
"""Where a file says on which build two of its columns are, the last as the Catalog's first format has it."""
_NOT_STATED = frozenset({"", "nr", "na"})
"""What stands in place of a build where the Catalog has none."""
_NEEDED = ("effect_allele", "effect_weight")
_OTHER, _INFERRED = ("other_allele", "reference_allele"), "hm_inferotherallele"
"""The columns with the other allele, today's and the first format's, and the one with the alleles that the Catalog infers where the study didn't say, with a / between them."""
_NOT_PER_COPY = ("is_interaction", "is_haplotype", "is_diplotype", "is_dominant", "is_recessive")
"""Columns that say of a line that its weight isn't that of each copy of an allele."""
_RESULTS = frozenset({"beta", "odds_ratio", "or", "standard_error", "se", "p_value", "p", "pval"})
"""Columns that association results have, and a score doesn't."""
_RATIOS = frozenset({"or", "hr", "or/hr", "odds ratio", "hazard ratio"})
_YES = frozenset({"true", "1", "yes"})
_HALF = 0.5
"""By hand: a score of which less than this is found is told with a warning. Nothing else depends on it."""


@dataclass(frozen=True)
class PublishedScore:
    """What the file of a score says of a store."""

    name: str
    digest: str
    """That of the file's bytes."""
    rows: I64Array
    """The store's records that it has, in ascending order."""
    effects: F64Array
    """Theirs, for each copy of the allele that the store counts."""
    listed: int
    """How many lines the file has."""
    not_per_copy: int
    without_other: int
    carried: float
    """The part of all lines' squared weights that these records have."""
    absent: float = 0.0
    """The part in variants that the store lacks."""
    left_out: float = 0.0
    """The part in lines that are left out, whatever the store has."""
    without_place: int = 0
    other_strand: float = 0.0
    """The share of its SNVs that names the other strand, of those that show it."""
    either_strand: int = 0
    """How many that are in the store don't show it while others name the other strand, so that they count for less, or for nothing."""
    either_counts: float = 1.0
    """The part of their weight that these count for, below zero if they are turned round."""
    on_x: int = 0
    """How many of ``rows`` are where a man has one copy of X."""
    x_carried: float = 0.0
    """The part of all lines' squared weights that these have."""

    def said(self) -> list[str]:
        """What a person should know about it."""
        lines = [f"{self.name}: in the store are {self.rows.size:,} of its {self.listed:,} variants, with {math.floor(100.0 * self.carried)}% of the sum of its squared weights"]
        for count, why in (
            (self.not_per_copy, "their weight isn't that of each copy of an allele"),
            (self.without_place, "they have no place on chromosomes 1 to 22 or X, or no sequence for their effect allele"),
            (self.without_other, "they don't name the variant's other allele, and more than one could be meant"),
        ):
            if count:
                lines.append(f"{self.name}: lines left out because {why}: {count:,}")
        if self.either_strand:
            lines.append(
                f"{self.name}: {100.0 * self.other_strand:.1f}% of its variants name the other strand. Where that doesn't show, with A and T or C and G ({self.either_strand:,} of them), a variant counts for "
                f"{100.0 * abs(self.either_counts):.0f}% of its weight" + (", turned round" if self.either_counts < 0.0 else "")
            )
        if self.on_x:
            lines.append(
                f"{self.name}: {self.on_x:,} of these variants, with {math.floor(100.0 * self.x_carried)}% of the sum of its squared weights, are on chromosome X, where a man's one copy counts as two. "
                "If the score was made with one, they count for twice as much in men as they should"
            )
        if self.carried < _HALF:
            lines.append(
                f"{self.name}: it says less here than it could. Of the sum of its squared weights {math.floor(100.0 * self.absent)}% is in variants that the store lacks, and "
                f"{math.floor(100.0 * self.left_out)}% in lines left out"
                + (". Imputing the genotypes first, on a public panel, brings most small variants back" if self.absent > self.left_out else "")
            )
        return lines


def _opened(path: Path) -> TextIO:
    with open(path, "rb") as handle:
        packed = handle.read(2) == b"\x1f\x8b"  # how every gzipped file begins (RFC 1952)
    return gzip.open(path, "rt", encoding="utf-8-sig", newline="") if packed else open(path, encoding="utf-8-sig", newline="")


def _lines(path: Path) -> tuple[dict[str, str], dict[str, int], Iterator[tuple[int, list[str]]]]:
    """What the lines with # say, the columns' places by their names, both in small letters, and the lines below with their numbers."""
    facts = dict[str, str]()

    def rows() -> Iterator[tuple[int, list[str]]]:
        with _opened(path) as lines:
            numbered = enumerate(lines, 1)
            for number, line in numbered:
                if not line.startswith("#"):
                    break
                key, is_one, value = line.lstrip("#").partition("=")
                if is_one:
                    facts[key.strip().lower().replace(" ", "_")] = value.strip()
            else:
                return
            apart = "\t" if "\t" in line else ","
            yield number, [name.strip().lower() for name in line.rstrip("\r\n").split(apart)]
            for number, line in numbered:
                if line.strip():
                    yield number, next(csv.reader([line.rstrip("\r\n")], delimiter=apart))

    found = rows()
    _number, names = next(found, (0, []))
    return facts, {name: place for place, name in enumerate(names)}, found


def _where(path: Path, facts: dict[str, str], columns: dict[str, int], build: str) -> tuple[int, int]:
    """The columns with each variant's chromosome and position on the store's ``build``."""
    if build == NOT_STATED:
        raise InputError(f"the variants of {path} are found by their places, and the store doesn't say on which genome build its own are. Import the genotypes into a new store with --build")
    placed = [one for one in _PLACES if set(one[1:]) <= set(columns)]
    stated = {(chromosome, position): _BUILDS.get(facts[key].lower(), facts[key]) for key, chromosome, position in placed if facts.get(key, "").lower() not in _NOT_STATED}
    for (chromosome, position), own in stated.items():
        if own == build:
            return columns[chromosome], columns[position]
    if stated:
        says = f"has places on {' and '.join(sorted(set(stated.values())))}"
    elif placed:
        says = "doesn't say on which genome build its places are"
    else:
        says = "doesn't have both columns chr_name and chr_position, and variants aren't found by their rs numbers"
    where = f"the PGS Catalog has the same score with places on {build}, in the file that ends with _hmPOS_{build}.txt.gz" if build in _BUILDS.values() else "give a file on that build"
    # Only a table of one's own is to be changed: who writes a build above the Catalog's places may write the wrong one.
    own = "" if stated or "pgs_id" in facts else f". A table of your own needs the columns chr_name and chr_position, and if these are on {build}, the line #genome_build={build} at the top"
    raise InputError(f"{path} {says}, and the genotypes are on {build}: {where}{own}")


def _beside(effect: str, there: list[tuple[str, str]]) -> list[str]:
    """The other allele, named by the same strand as this, of each SNV ``there`` that has the ``effect`` allele on either strand."""
    opposite, others = effect.translate(COMPLEMENT), list[str]()
    for ref, alt in dict.fromkeys(there):
        if effect in (ref, alt):
            others.append(alt if effect == ref else ref)
        elif opposite in (ref, alt):
            others.append((alt if opposite == ref else ref).translate(COMPLEMENT))
    return others


def _snvs(sites: Path, wanted: set[tuple[int, int]]) -> dict[tuple[int, int], list[tuple[str, str]]]:
    """The alleles of the store's SNVs at the ``wanted`` places, each a chromosome and a position."""
    found = dict[tuple[int, int], list[tuple[str, str]]]()
    for name, alleles in chromosomes(sites):
        chromosome = chromosome_of(name)
        for position, ref, alt, facts, _identifier in alleles:
            if facts is None and len(ref) == len(alt) == 1 and chromosome is not None and (chromosome, position) in wanted:
                found.setdefault((chromosome, position), []).append((ref, alt))
    return found


def read_score(path: Path, sites: Path, build: str) -> PublishedScore:
    """The score in the file at ``path`` for the store with these ``sites`` (``genotype_files.SITES_FILE``), whose positions are on this ``build``."""
    try:
        facts, columns, lines = _lines(path)
        if lacking := [name for name in _NEEDED if name not in columns]:
            if _RESULTS & set(columns):
                raise InputError(f"{path} has association results, not a score. Give a score that was made from them, such as one from the PGS Catalog")
            raise InputError(f"{path} has no column {lacking[0]}. A score's file has the columns chr_name, chr_position, effect_allele, other_allele and effect_weight, as those of the PGS Catalog have")
        chromosome_at, position_at = _where(path, facts, columns, build)
        others, flags = [columns[name] for name in _OTHER if name in columns], [columns[name] for name in _NOT_PER_COPY if name in columns]
        placed: list[tuple[int, Allele, float]] = []
        alone: list[tuple[int, int, str, float]] = []
        weights, left_out, absent = list[float](), list[float](), list[float]()
        not_per_copy = without_place = without_other = 0
        for number, line in lines:
            if len(line) != len(columns):
                raise InputError(f"{path}, line {number}: {len(line)} values, but there are {len(columns)} columns")
            try:
                weight = float(line[columns["effect_weight"]])
            except ValueError:
                weight = math.nan
            if not math.isfinite(weight):
                raise InputError(f"{path}, line {number}: the effect_weight {line[columns['effect_weight']]!r} isn't a number")
            weights.append(weight)
            if any(line[at].strip().lower() in _YES for at in flags):
                not_per_copy += 1
                left_out.append(weight)
                continue
            effect = line[columns["effect_allele"]].strip().upper()
            chromosome, position = chromosome_of(line[chromosome_at].strip()), line[position_at].strip()
            if chromosome is None or not position.isdecimal() or not effect.isalpha():
                without_place += 1
                left_out.append(weight)
                continue
            stated = next((own for at in others if (own := line[at].strip().upper()).lower() not in MISSING), "")
            inferred = [one for one in line[columns[_INFERRED]].strip().upper().split("/") if one.lower() not in MISSING] if _INFERRED in columns and not stated else []
            if not stated and all(len(one) == 1 for one in (effect, *inferred)):
                alone.append((chromosome, int(position), effect, weight))
                continue
            other = stated or (inferred[0] if len(inferred) == 1 else "")
            if other.isalpha():
                placed.append((chromosome, Allele(*shortest(int(position), other, effect), None), weight))
            else:
                without_other += 1
                left_out.append(weight)
    except (OSError, EOFError, UnicodeDecodeError, csv.Error) as error:
        raise InputError(f"{path} can't be read as the file of a score: {error}") from error
    if not weights:
        raise InputError(f"{path} has no variants")
    if facts.get("weight_type", "").lower() in _RATIOS and min(weights) > 0.0:
        raise InputError(f"{path} says that its weights are ratios ({facts['weight_type']}). A score adds up their logarithms: give a file that has those")
    snvs = _snvs(sites, {(chromosome, position) for chromosome, position, _effect, _weight in alone}) if alone else {}
    for chromosome, position, effect, weight in alone:
        possible = _beside(effect, snvs.get((chromosome, position), []))
        if len(possible) == 1:
            placed.append((chromosome, Allele(position, possible[0], effect, None), weight))
        elif possible:
            without_other += 1
            left_out.append(weight)
        else:
            absent.append(weight)
    placed.sort(key=lambda one: one[0])
    found = ways(((CHROMOSOME_NAMES[chromosome], [allele for _chromosome, allele, _weight in own]) for chromosome, own in itertools.groupby(placed, lambda one: one[0])), chromosomes(sites))
    certain = found.found().row >= 0
    # Where no SNV is turned round, one with A and T or C and G that is may be named by the other strand, and nothing says how likely that is.
    either = (found.row >= 0) & (found.kind == MIRRORED) & ~certain & ~(found.turned & found.in_order)
    shown = np.count_nonzero((found.row >= 0) & (found.kind == SNV))
    either_counts = 1.0 - 2.0 * found.other_strand * shown / (shown + 1)
    counts = np.where(certain, 1.0, np.where(either, either_counts, 0.0))
    there = np.flatnonzero(counts)
    if not there.size or not found.one_build:
        raise InputError(f"{path} has {len(weights):,} variants, and {there.size:,} of them are in {sites.parent}. They are found by chromosome, position and both alleles: are its places really on {build}?")
    there = there[np.argsort(found.row[there])]
    given = np.array([weight for _chromosome, _allele, weight in placed])
    effects = (counts * given)[there]
    single = np.array([placed[at][0] == X for at in there.tolist()])
    single[single] = outside_the_ends(np.array([placed[at][1].position for at in there[single].tolist()], dtype=np.int64), build)
    # fsum rounds once, whatever the order, so that all of them are exactly the whole.
    squares = [math.fsum(np.square(part)) for part in (weights, effects, [*absent, *given[found.row < 0]], left_out)]
    carried, lacking, unread = (part / squares[0] if squares[0] else 0.0 for part in squares[1:])
    with open(path, "rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    return PublishedScore(
        name=facts.get("pgs_id") or path.name.split(".")[0], digest=digest, rows=found.row[there], effects=np.where(found.turned[there], -effects, effects), listed=len(weights),
        not_per_copy=not_per_copy, without_other=without_other, carried=carried, absent=lacking, left_out=unread,
        without_place=without_place, other_strand=found.other_strand, either_strand=int(np.count_nonzero(either)), either_counts=either_counts,
        on_x=int(np.count_nonzero(single)), x_carried=math.fsum(np.square(effects[single])) / squares[0] if squares[0] else 0.0,
    )
