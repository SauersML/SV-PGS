"""What a fit says about types of variants: each type's share of the genetic variance, how large its effects are beside those
of small variants, how few variants hold most of it, and how effects change with frequency and length.

Every quantity is a function of the effects, worked out in each draw of all effects from the fit's posterior law
(``draw_laws``); ``Finding`` holds its median over the draws and their 5% and 95% points. The learned prior is not read: its
variance is no estimate of heritability (docs/model.md). ``benchmarks/results/variant_effects`` has the definitions and says
how far the intervals can be trusted; until they can, all of this is experimental.

A share, Cov(g_c, g) / Var(g) for g_c the part of the genetic value g from type c, gives half of what two types share through
LD to each, so that the shares add up to 1. Shares and counts are about the variants in these people. The ratio and the
slopes are about where effects come from, so in each draw every variant also has a random weight (a Bayesian bootstrap), which
adds the luck of which variants were hit."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy import sparse, stats

from sv_pgs._typing import BoolArray, F64Array, I64Array
from sv_pgs.config import TraitType, VariantClass
from sv_pgs.dosage_store import CODES_PER_DOSAGE, VARIANT_CLASS_LEGEND, DosageStore, VariantTable
from sv_pgs.draw_laws import ProductMixtureDraws, tile_rows
from sv_pgs.fast_scoring import ScoringModel
from sv_pgs.store_rows import StoreRowReader
from sv_pgs.variant_typing import COMMUNITY_SV_MINIMUM_LENGTH

SNV, SHORT_INDEL, REPEAT, COPY_NUMBER = VariantClass.SNV.value, "short_indel", VariantClass.STR_VNTR_REPEAT.value, VariantClass.COPY_NUMBER.value
SMALL = (SNV, SHORT_INDEL)
"""The types every other one is compared with."""
ALL, ALL_STRUCTURAL = "all", "all_structural"
"""Every record; and every one of 50 bp or more outside repeats with every copy number."""
LEVEL = 0.9
"""The level of every interval."""
PARTNERS = 20
"""The small variants each other one is compared with: the nearest in its bin of frequency."""
FREQUENCY_EDGES = (0.0, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5)
"""The bins of minor allele frequency: (low, high], the first from 0 inclusive."""
LENGTH_EDGES = tuple(COMMUNITY_SV_MINIMUM_LENGTH * 10 ** (half / 2) for half in range(12))
"""The bins of an SV's length: half decades from 50 bp."""
SIZES = (0.01, 0.03, 0.1)
"""The effects per allele, in standard deviations of the trait, above which variants are counted."""
HELD = (0.5, 0.8, 0.95)
"""The parts of a type's variance whose fewest variants are counted."""
LOG_SQUARES = np.linspace(-80.0, 20.0, 5_001)
"""The bins in which squared effects are counted, on the natural logarithm: 2% wide."""


def variant_types(classes: NDArray, lengths: F64Array) -> NDArray:
    """Each record's type: SNVs, short indels, repeats of any length, each class of SVs, and copy numbers. A record of unknown length
    (NaN) keeps its class."""
    short = ~np.isin(classes, (SNV, REPEAT, COPY_NUMBER)) & (lengths < COMMUNITY_SV_MINIMUM_LENGTH)
    return np.where(short, SHORT_INDEL, classes)


def partners(chromosome: I64Array, position: I64Array, level: I64Array, small: BoolArray, asked: BoolArray) -> list[tuple[int, I64Array]]:
    """Each ``asked`` record with the PARTNERS nearest ``small`` ones on its chromosome and in its bin of frequency ``level``, or as
    many as there are; one that has none is left out."""
    found = []
    place = chromosome * len(FREQUENCY_EDGES) + level
    for here in np.unique(place[asked]):
        candidates = np.flatnonzero(small & (place == here))
        candidates = candidates[np.argsort(position[candidates], kind="stable")]
        for record in np.flatnonzero(asked & (place == here)):
            middle = int(np.searchsorted(position[candidates], position[record]))
            near = candidates[max(middle - PARTNERS, 0) : middle + PARTNERS]
            if near.size:
                found.append((int(record), near[np.argsort(np.abs(position[near] - position[record]), kind="stable")[:PARTNERS]]))
    return found


@dataclass(frozen=True)
class Layout:
    """What the quantities need to know of the records, in the law's order: their ``types`` by name and each record's ``index`` in
    them; ``parts``, the sums over records that the ratio and the slopes are made of, one row each, named by ``keys`` as (what,
    type, bin); and each record's ``heterozygosity`` 2p(1 - p) and log10 ``length``."""

    types: tuple[str, ...]
    index: I64Array
    keys: tuple[tuple[str, int, int], ...]
    parts: sparse.csr_matrix
    heterozygosity: F64Array
    log_length: F64Array

    @classmethod
    def of(cls, types: NDArray, chromosome: I64Array, position: I64Array, frequency: F64Array, length: F64Array) -> Layout:
        names, index = np.unique(types.astype(str), return_inverse=True)
        allele, small = types != COPY_NUMBER, np.isin(types, SMALL)
        level = np.searchsorted(FREQUENCY_EDGES[1:-1], np.minimum(frequency, 1.0 - frequency), side="left").astype(np.int64)
        decade = np.searchsorted(LENGTH_EDGES, length, side="right").astype(np.int64)
        entries: dict[tuple[str, int, int], list[tuple[I64Array, F64Array]]] = {}

        def add(what: str, kind: int, level: int, records: I64Array, weights: F64Array) -> None:
            entries.setdefault((what, kind, level), []).append((records, weights))

        for record, near in partners(chromosome, position, level, small, allele & ~small):
            add("own", int(index[record]), 0, np.array([record]), np.ones(1))
            add("partners", int(index[record]), 0, near, np.full(near.size, 1.0 / near.size))
        structural = allele & ~small & (types != REPEAT) & (length >= COMMUNITY_SV_MINIMUM_LENGTH)
        for what, level_of, members in (("frequency", level, allele), ("length", decade, structural)):
            for kind, here in np.unique(np.column_stack([index, level_of])[members], axis=0):
                records = np.flatnonzero(members & (index == kind) & (level_of == here))
                add(what, int(kind), int(here), records, np.ones(records.size))
        keys = tuple(sorted(entries))
        rows = np.concatenate([np.full(records.size, row) for row, key in enumerate(keys) for records, _ in entries[key]])
        columns, weights = (np.concatenate([entry[part] for key in keys for entry in entries[key]]) for part in (0, 1))
        return cls(
            tuple(names.tolist()), index.astype(np.int64), keys, sparse.csr_matrix((weights, (rows, columns)), shape=(len(keys), types.size)),
            2.0 * frequency * (1.0 - frequency), np.log10(np.maximum(length, 1.0)),
        )

    def groups(self) -> dict[str, list[int]]:
        """Each type, and the structural ones together, as places in ``types``."""
        structural = [place for place, name in enumerate(self.types) if name not in (*SMALL, REPEAT)]
        return {name: [place] for place, name in enumerate(self.types)} | ({ALL_STRUCTURAL: structural} if structural else {})


class Tally:
    """The sums over records from which every quantity follows, for some draws of all effects."""

    def __init__(self, layout: Layout, draws: int) -> None:
        kinds, bins = len(layout.types), LOG_SQUARES.size + 1
        self.layout, self.draws = layout, draws
        self.sums, self.weights, self.places = (np.zeros((len(layout.keys), draws)) for _ in range(3))
        self.counts, self.held = np.zeros((kinds, draws, bins)), np.zeros((kinds, draws, bins))
        self.above = np.zeros((kinds, len(SIZES), draws))
        self.hidden = np.zeros((kinds, draws))

    def add(self, start: int, variance: F64Array, square: F64Array, weights: F64Array, reliability: F64Array | None) -> None:
        """The records from ``start`` on: each draw's own ``variance`` of a record, b^2 Var(x), its ``square``d effect per allele in
        standard deviations of the trait, the records' random ``weights``, and the reliability of their genotypes."""
        records = slice(start, start + variance.shape[0])
        index, parts = self.layout.index[records], self.layout.parts[:, records]
        self.sums += parts @ (weights * square)
        self.weights += parts @ weights
        along = np.array([key[0] == "length" for key in self.layout.keys])
        for chosen, values in ((along, self.layout.log_length), (~along, self.layout.heterozygosity)):
            self.places[chosen] += parts[chosen] @ (weights * values[records, None])
        if reliability is not None:
            missing = variance * (1.0 / reliability - 1.0)[:, None]
            np.add.at(self.hidden, index, missing)
            variance = variance + missing
        with np.errstate(divide="ignore"):
            place = np.searchsorted(LOG_SQUARES, np.log(variance))
        flat = (np.ravel_multi_index((np.broadcast_to(index[:, None], place.shape), np.arange(self.draws)[None, :], place), self.counts.shape)).ravel()
        self.counts += np.bincount(flat, minlength=self.counts.size).reshape(self.counts.shape)
        self.held += np.bincount(flat, weights=variance.ravel(), minlength=self.held.size).reshape(self.held.shape)
        for number, size in enumerate(SIZES):
            np.add.at(self.above[:, number], index, (square > size * size).astype(np.float64))

    def fewest(self, group: list[int], part: float) -> F64Array:
        """In each draw, the fewest records of the types ``group`` whose variances add up to ``part`` of theirs; those of one bin of
        LOG_SQUARES count as equal."""
        counts, held = (table[group].sum(axis=0)[:, ::-1] for table in (self.counts, self.held))
        reached, passed = np.cumsum(held, axis=1), np.cumsum(counts, axis=1)
        needed = part * reached[:, -1]
        draw, last = np.arange(self.draws), np.argmax(reached >= needed[:, None], axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            inside = counts[draw, last] * (1.0 - (reached[draw, last] - needed) / held[draw, last])
            whole = np.ceil((passed[draw, last] - counts[draw, last] + inside) * (1.0 - LOG_SQUARES.size * np.finfo(np.float64).eps))
        return np.where(reached[:, -1] > 0, whole, np.nan)

    def slope(self, what: str, group: list[int]) -> F64Array:
        """In each draw, the slope of the log mean squared effect over the bins of ``what``, each weighted by its records: on the log of
        the mean 2p(1 - p), or on the mean log10 length. NaN with fewer than two bins."""
        levels = sorted({level for name, kind, level in self.layout.keys if name == what and kind in group})
        rows = [[row for row, (name, kind, here) in enumerate(self.layout.keys) if (name, here) == (what, level) and kind in group] for level in levels]
        if len(levels) < 2:
            return np.full(self.draws, np.nan)
        square, weight, place = (np.array([table[row].sum(axis=0) for row in rows]) for table in (self.sums, self.weights, self.places))
        with np.errstate(divide="ignore", invalid="ignore"):
            y = np.log(square / weight)
            x = place / weight if what == "length" else np.log(place / weight)
            share = weight / weight.sum(axis=0)
            x = x - (share * x).sum(axis=0)
            return (share * x * y).sum(axis=0) / (share * x * x).sum(axis=0)

    def ratio(self, group: list[int]) -> F64Array:
        """In each draw, the mean squared effect per allele of the types ``group`` over that of their partners."""
        means = []
        for what in ("own", "partners"):
            rows = [row for row, (name, kind, _level) in enumerate(self.layout.keys) if name == what and kind in group]
            if not rows:
                return np.full(self.draws, np.nan)
            means.append(self.sums[rows].sum(axis=0) / self.weights[rows].sum(axis=0))
        return means[0] / means[1]


def quantities(tally: Tally, values: F64Array, size: float = 1.0) -> dict[tuple[str, str], F64Array]:
    """Each group's quantities in every draw, by group and name, from the sums and the genetic ``values`` [types, people, draws] that each
    type gives the people; one unit of these is ``size`` standard deviations of the trait."""
    centred = values - values.mean(axis=1, keepdims=True)
    whole = centred.sum(axis=0)
    total = np.mean(whole * whole, axis=0) + tally.hidden.sum(axis=0)
    records = np.bincount(tally.layout.index, minlength=len(tally.layout.types))
    found = {(ALL, "genetic_variance"): total * size**2}
    for name, group in tally.layout.groups().items():
        part, hidden, count = centred[group].sum(axis=0), tally.hidden[group].sum(axis=0), int(records[group].sum())
        share = (np.mean(part * whole, axis=0) + hidden) / total
        found[name, "share"] = share
        found[name, "share_with_others"] = np.mean(part * (whole - part), axis=0) / total
        found[name, "share_per_variant"] = share / (count / records.sum())
        for part_held in HELD:
            found[name, f"variants_with_{part_held:.0%}"] = tally.fewest(group, part_held)
        if name != COPY_NUMBER:
            for number, size in enumerate(SIZES):
                found[name, f"above_{size:g}"] = tally.above[group, number].sum(axis=0) / count
            found[name, "slope_with_frequency"] = tally.slope("frequency", group)
        if name not in (*SMALL, COPY_NUMBER):
            found[name, "ratio_to_small"] = tally.ratio(group)
        if name not in (*SMALL, REPEAT, COPY_NUMBER):
            found[name, "slope_with_length"] = tally.slope("length", group)
    return found


@dataclass(frozen=True)
class Finding:
    """One quantity of one group: its median over the draws, the ends of its interval at LEVEL, and what that says."""

    estimate: float
    low: float
    high: float
    verdict: str


NEUTRAL = {"share_per_variant": 1.0, "ratio_to_small": 1.0}
"""The value of each quantity that says a type is like the others."""
UNKNOWN = "the data can't tell"


def verdict(quantity: str, low: float, high: float) -> str:
    """What the interval says: for a quantity with a NEUTRAL value, whether the type is above or below it, and UNKNOWN where the interval
    holds both half and twice of it; for a slope the same about 0, and UNKNOWN where it holds both -.5 and .5; for a count, UNKNOWN where
    its ends are more than four times apart. Empty where there is nothing to say."""
    if not (np.isfinite(low) and np.isfinite(high)):
        return ""
    if quantity.startswith("variants_with_"):
        return UNKNOWN if high > 4.0 * low else ""
    if quantity.startswith("slope_"):
        neutral, below, above = 0.0, -0.5, 0.5
    elif quantity in NEUTRAL:
        neutral = NEUTRAL[quantity]
        below, above = neutral / 2.0, neutral * 2.0
    else:
        return ""
    if low > neutral:
        return "above"
    if high < neutral:
        return "below"
    return UNKNOWN if low <= below and high >= above else "about the same" if low > below and high < above else "not clear"


def finding(quantity: str, draws: F64Array) -> Finding:
    """The quantity's median and interval over its ``draws``; NaN where a draw has no value."""
    if not np.all(np.isfinite(draws)):
        return Finding(np.nan, np.nan, np.nan, "")
    low, middle, high = np.quantile(draws, [(1.0 - LEVEL) / 2.0, 0.5, (1.0 + LEVEL) / 2.0], method="weibull")
    return Finding(float(middle), float(low), float(high), verdict(quantity, float(low), float(high)))


def drawn_values(law: ProductMixtureDraws, layout: Layout, genotypes: Callable[[int, int], NDArray], people: int, working_bytes: int) -> F64Array:
    """The genetic values [types, people, draws] that each type gives the people in every draw of ``law``; ``genotypes(start, stop)`` gives the
    standardized genotypes [records, people] of some of the law's records."""
    values, step = np.zeros((len(layout.types), people, law.shape[1])), tile_rows(law, working_bytes)
    for start in range(0, law.shape[0], step):
        stop = min(start + step, law.shape[0])
        effects, codes = law.tile(start, stop), genotypes(start, stop)
        for kind in np.unique(layout.index[start:stop]):
            members = np.flatnonzero(layout.index[start:stop] == kind)
            values[kind] += codes[members].T @ effects[members]
    return values


def drawn_tally(law: ProductMixtureDraws, unit: F64Array, layout: Layout, reliability: F64Array | None, working_bytes: int) -> Tally:
    """The sums over records in every draw of ``law``. ``unit`` turns an effect of a standardized genotype into one per allele in standard
    deviations of the trait."""
    tally, step = Tally(layout, law.shape[1]), tile_rows(law, working_bytes)
    for start in range(0, law.shape[0], step):
        stop = min(start + step, law.shape[0])
        variance = law.tile(start, stop) ** 2
        tally.add(start, variance, variance * (unit[start:stop] ** 2)[:, None], law.random_weights(start, stop), None if reliability is None else reliability[start:stop])
    return tally


def record_lengths(table: VariantTable) -> F64Array:
    """Each record's length in bases: its ``sv_length`` where the store has one, else by how much its alleles differ in length; NaN for a
    record other than an SNV where neither says anything."""
    lengths = np.abs(np.asarray(table.ref_length, dtype=np.float64) - np.asarray(table.alt_length, dtype=np.float64))
    lengths[(lengths == 0) & (np.asarray(table.variant_class) != VARIANT_CLASS_LEGEND.index(SNV))] = np.nan
    stated = np.asarray(table.annotations.get("sv_length", lengths), dtype=np.float64)
    return np.where(np.isfinite(stated), stated, lengths)


REPORT = ("model", "status", "type", "variants", "quantity", "estimate", "low", "high", "note")
STATUS = "experimental, interval not calibrated"
"""What every row says of itself until the intervals are shown to hold (``benchmarks/results/variant_effects``). Until then the report gives no
``verdict`` either."""


def effect_report(
    model_names: Sequence[str], scoring: Sequence[ScoringModel], noise_variance: F64Array, converged: BoolArray, store: DosageStore, people: I64Array,
    prevalence: F64Array | None, working_bytes: int,
) -> list[tuple[object, ...]]:
    """The rows of REPORT for each model, over the ``people`` (ascending columns of the store). An effect is in standard deviations of what the
    covariates leave of the trait. A yes/no trait's is on the liability scale, from its ``prevalence`` in the population; without one, neither
    the whole variance is given nor are effects above a size counted. A model that did not converge has no intervals, as its scores have no variances."""
    table, reader = store.variant_table, StoreRowReader(store, people)
    classes = np.asarray(VARIANT_CLASS_LEGEND, dtype=object)[np.asarray(table.variant_class)]
    lengths = record_lengths(table)
    frequency = np.asarray(table.sum_code, dtype=np.float64) / (2.0 * CODES_PER_DOSAGE * store.n_samples)
    quality = table.annotations.get("quality")
    lines: list[tuple[object, ...]] = []
    for place, (name, model) in enumerate(zip(model_names, scoring)):
        rows, law = model.store_rows, model.posterior_draws
        layout = Layout.of(
            variant_types(classes[rows], lengths[rows]), np.asarray(table.chromosome)[rows].astype(np.int64), np.asarray(table.position)[rows].astype(np.int64),
            frequency[rows], lengths[rows],
        )

        def genotypes(start: int, stop: int) -> NDArray:
            codes = reader.read(rows[start:stop]).astype(np.float32)
            return (codes - codes.mean(axis=1, keepdims=True)) / model.signed_scales[start:stop, None].astype(np.float32)

        values = drawn_values(law, layout, genotypes, people.size, working_bytes)
        if model.trait_type == TraitType.BINARY:
            cases = np.nan if prevalence is None else float(prevalence[place])
            size = 1.0 if np.isnan(cases) else cases * (1.0 - cases) / stats.norm.pdf(stats.norm.isf(cases))
        else:
            cases, size = np.nan, 1.0 / np.sqrt(np.median(values.sum(axis=0).var(axis=0)) + noise_variance[place])
        unit = size * np.asarray(table.codes_per_unit, dtype=np.float64)[rows] / model.signed_scales
        tally = drawn_tally(law, unit, layout, None if quality is None else np.asarray(quality, dtype=np.float64)[rows], working_bytes)
        counts = {ALL: rows.size} | {group: int(np.isin(layout.index, places).sum()) for group, places in layout.groups().items()}
        for (group, quantity), draws in quantities(tally, values, size).items():
            if quantity.startswith(("above_", "genetic_")) and model.trait_type == TraitType.BINARY and np.isnan(cases):
                continue
            found = finding(quantity, draws)
            shown = (found.low, found.high, "") if converged[place] else (np.nan, np.nan, "the fit did not converge")
            lines.append((name, STATUS, group, counts[group], quantity, found.estimate, *shown))
    return lines
