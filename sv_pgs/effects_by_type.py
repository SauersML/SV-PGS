"""What a fit says about types of variants: each type's share of the genetic variance, how large its effects are beside those
of small variants, how few variants hold most of it, and how effects change with frequency and length.

Every quantity is a function of the effects, worked out in each draw of all effects from the fit's posterior law
(``draw_laws``); ``Finding`` holds its estimate and its range (``draw_laws.range_of``). No estimate comes from the learned prior: its
variance is no estimate of heritability (docs/model.md). It only says what it expected before the trait was seen, and how much that taught it (``taught``). ``benchmarks/results/variant_effects`` has the definitions and says
how far the intervals can be trusted; until they can, all of this is experimental.

A share, Cov(g_c, g) / Var(g) for g_c the part of the genetic value g from type c, gives half of what two types share through
LD to each, so that the shares add up to 1. Shares and counts are about the variants in these people. The ratio and the
slopes are about where effects come from, so in each draw every variant also has a random weight (a Bayesian bootstrap), which
adds the luck of which variants were hit."""
from __future__ import annotations

import threading
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
from numpy.typing import NDArray
from scipy import sparse, stats
from scipy.optimize import brentq
from threadpoolctl import threadpool_limits

from sv_pgs._typing import BoolArray, F64Array, I64Array
from sv_pgs.config import TraitType, VariantClass
from sv_pgs.dosage_store import CODES_PER_DOSAGE, VARIANT_CLASS_LEGEND, DosageStore, StoreRowReader, record_lengths
from sv_pgs.draw_laws import _FLOAT64_BYTES, SampledDraws, range_of, tile_rows
from sv_pgs.effect_law import FREQUENCY_SLOPE, SavedLaw
from sv_pgs.memory_broker import each
from sv_pgs.model_acceptance import found_nothing
from sv_pgs.variant_typing import COMMUNITY_SV_MINIMUM_LENGTH

if TYPE_CHECKING:
    from sv_pgs.artifact import FittedModel  # which imports this module

SNV, SHORT_INDEL, REPEAT, COPY_NUMBER = VariantClass.SNV.value, "short_indel", VariantClass.STR_VNTR_REPEAT.value, VariantClass.COPY_NUMBER.value
SMALL = (SNV, SHORT_INDEL)
"""The types every other one is compared with."""
ALL, ALL_STRUCTURAL, ALL_SMALL = "all", "all_structural", "small"
"""Every record; and every one of 50 bp or more outside repeats with every copy number."""
# 20, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 10, 12, 0.03, 0.8, 0.95: what the report on effects by type counts and compares
# (benchmarks/results/variant_effects); no fit reads it.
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
# Squared effects from e^-80 to e^20, 100 / 5,000 = 2% apart: variants within 2% count as equal.
LOG_SQUARES = np.linspace(-80.0, 20.0, 5_001)
"""The bins in which squared effects are counted, on the natural logarithm: 2% wide."""


def _place(squares: F64Array) -> F64Array:
    """Where ``squares`` lie among LOG_SQUARES, in bins from the first edge; -inf for 0."""
    with np.errstate(divide="ignore"):
        return (np.log(squares) - LOG_SQUARES[0]) / (LOG_SQUARES[1] - LOG_SQUARES[0])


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
        """Each type, the structural ones together, and the SMALL ones together where there are both, because the data often can't tell them
        apart; as places in ``types``."""
        structural, small = ([place for place, name in enumerate(self.types) if chosen(name)] for chosen in (lambda name: name not in (*SMALL, REPEAT), SMALL.__contains__))
        return {name: [place] for place, name in enumerate(self.types)} | ({ALL_STRUCTURAL: structural} if structural else {}) | ({ALL_SMALL: small} if len(small) > 1 else {})


class Tally:
    """The sums over records from which every quantity follows, for some draws of all effects."""

    def __init__(self, layout: Layout, draws: int) -> None:
        kinds, bins = len(layout.types), LOG_SQUARES.size + 1
        self.layout, self.draws = layout, draws
        self.sums, self.weights, self.places = np.zeros((len(layout.keys), draws)), np.zeros((len(layout.keys), draws)), np.zeros((len(layout.keys), draws))
        self.variances = np.zeros((len(layout.keys), draws))
        self.counts, self.held, self.sized = np.zeros((kinds, draws, bins)), np.zeros((kinds, draws, bins)), np.zeros((kinds, draws, bins))
        self.through_genes: F64Array | None = None
        """[types, draws]: the covariance of what each type gives the people through genes (``draw_laws.ThroughGenes``) with all that they get; None for a law without that part."""
        self.lock = threading.Lock()

    @property
    def nbytes(self) -> int:
        return sum(table.nbytes for table in vars(self).values() if isinstance(table, np.ndarray))

    def add(self, start: int, variance: F64Array, square: F64Array, weights: F64Array) -> None:
        """The records from ``start`` on: each draw's own ``variance`` of a record, b^2 Var(x), its ``square``d effect per allele, and the
        records' random ``weights``. Threads may add at the same time."""
        records = slice(start, start + variance.shape[0])
        index, parts = self.layout.index[records], self.layout.parts[:, records]
        along = np.array([key[0] == "length" for key in self.layout.keys])
        places = np.empty_like(self.places)
        for chosen, values in ((along, self.layout.log_length), (~along, self.layout.heterozygosity)):
            places[chosen] = parts[chosen] @ (weights * values[records, None])
        found = [(self.sums, parts @ (weights * square)), (self.variances, parts @ (weights * variance)), (self.weights, parts @ weights), (self.places, places)]
        corner = (index[:, None] * self.draws + np.arange(self.draws)) * self.counts.shape[2]
        place = (corner + np.clip(np.ceil(_place(variance)), 0, LOG_SQUARES.size).astype(np.int64)).ravel()
        found += [(self.counts, np.bincount(place, minlength=self.counts.size)), (self.held, np.bincount(place, weights=variance.ravel(), minlength=self.held.size))]
        place = (corner + np.clip(np.ceil(_place(square)), 0, LOG_SQUARES.size).astype(np.int64)).ravel()
        found.append((self.sized, np.bincount(place, minlength=self.sized.size)))
        with self.lock:
            for total, part in found:
                total += part.reshape(total.shape)

    def above(self, group: list[int], effect: float) -> F64Array:
        """In each draw, how many records of the types ``group`` have an effect per allele above ``effect`` in size, those of its bin of
        LOG_SQUARES in proportion."""
        counts, at = self.sized[group].sum(axis=0), float(np.clip(_place(np.float64(effect * effect)), 0, LOG_SQUARES.size))
        here = int(np.ceil(at))
        return counts[:, here + 1 :].sum(axis=1) + (here - at) * counts[:, here]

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

    def effective(self, group: list[int]) -> F64Array:
        """In each draw, 3 (sum v)^2 / sum v^2 over the variances v of the records of the types ``group``: as many normal effects are as
        concentrated (O'Connor et al. 2019, AJHG 105:456)."""
        counts, held = (table[group].sum(axis=0) for table in (self.counts, self.held))
        squares = np.sum(np.divide(held * held, counts, out=np.zeros_like(held), where=counts > 0), axis=1)
        # A normal variable's fourth moment over its squared second.
        return 3.0 * np.divide(held.sum(axis=1) ** 2, squares, out=np.full(self.draws, np.nan), where=squares > 0)

    def slope(self, what: str, group: list[int]) -> F64Array:
        """In each draw, how fast the log of the squared effect changes (``without_trend``) along the bins of ``what``: along the log of the
        mean 2p(1 - p), or along the mean log10 length. NaN with fewer than two bins."""
        levels = sorted({level for name, kind, level in self.layout.keys if name == what and kind in group})
        rows = [[row for row, (name, kind, here) in enumerate(self.layout.keys) if (name, here) == (what, level) and kind in group] for level in levels]
        if len(levels) < 2:
            return np.full(self.draws, np.nan)
        square, weight, place = (np.array([table[row].sum(axis=0) for row in rows]) for table in (self.sums, self.weights, self.places))
        with np.errstate(divide="ignore", invalid="ignore"):
            x = place / weight if what == "length" else np.log(place / weight)
        x = x - (weight * x).sum(axis=0) / weight.sum(axis=0)
        return np.array([without_trend(square[:, draw], x[:, draw]) for draw in range(self.draws)])

    def beside_partners(self, table: F64Array, group: list[int]) -> tuple[F64Array, F64Array]:
        """In each draw, the mean of what ``table`` sums over the records of the types ``group`` that have partners, and over the partners. NaN
        where none has any."""
        rows = ([row for row, (name, kind, _level) in enumerate(self.layout.keys) if name == what and kind in group] for what in ("own", "partners"))
        own, partners_mean = (table[here].sum(axis=0) / self.weights[here].sum(axis=0) if here else np.full(self.draws, np.nan) for here in rows)
        return own, partners_mean

    def ratio(self, group: list[int]) -> F64Array:
        """In each draw, the mean squared effect per allele of the types ``group`` over that of their partners."""
        own, beside = self.beside_partners(self.sums, group)
        with np.errstate(divide="ignore", invalid="ignore"):
            return own / beside

    def beyond(self, group: list[int]) -> F64Array:
        """In each draw, how much more variance a record of the types ``group`` has than one of their partners. Finite where nothing acts."""
        own, beside = self.beside_partners(self.variances, group)
        return own - beside


def covariances(values: F64Array) -> F64Array:
    """The covariances [types, types, draws] over the people of the genetic ``values`` [types, people, draws] that each type gives them."""
    centred = values - values.mean(axis=1, keepdims=True)
    return np.einsum("ipd,jpd->ijd", centred, centred, optimize=True) / values.shape[1]


def without_trend(square: F64Array, x: F64Array) -> float:
    """The slope s at which the sums of squares ``square`` e^(-s x), spread along ``x`` as the records are, have no trend left: their mean x is the
    records' own, which is 0. For squares of the form a e^(s x) times the luck of each record this is the maximum of a gamma likelihood in log a and
    s. A bin in which nothing acts adds nothing, where the logarithm of its mean would be without bound. Infinite if everything lies on one side."""
    above, below = (np.flatnonzero((square > 0) & side) for side in (x > 0, x < 0))
    if not above.size or not below.size:
        return float(np.inf * (int(above.size > 0) - int(below.size > 0)))

    sides = [(np.log(square[side]) + np.log(np.abs(x[side])), x[side]) for side in (above, below)]

    def lead(slope: float) -> float:
        """The log of the side above over the side below. It falls in ``slope``, at least as fast as the two sides are apart."""
        tilted = [logs - slope * place for logs, place in sides]
        up, down = (side.max() + np.log(np.exp(side - side.max()).sum()) for side in tilted)
        return float(up - down)

    far = 2.0 * lead(0.0) / (x[above].min() - x[below].max())
    return float(brentq(lead, min(far, 0.0), max(far, 0.0)))


def quantities(tally: Tally, covariance: F64Array, size: float = 1.0) -> dict[tuple[str, str], F64Array]:
    """Each group's quantities in every draw, by group and name, from the sums and the ``covariance`` [types, types, draws] between what
    the types give the people; one unit of an effect is ``size`` standard deviations of the trait."""
    with_all = covariance.sum(axis=1)
    total = with_all.sum(axis=0)
    records = np.bincount(tally.layout.index, minlength=len(tally.layout.types))
    found = {(ALL, "genetic_variance"): total * size**2}
    if tally.through_genes is not None:
        found[ALL, "share_through_genes"] = tally.through_genes.sum(axis=0) / total
    for name, group in tally.layout.groups().items():
        carried, count = with_all[group].sum(axis=0), int(records[group].sum())
        share = carried / total
        found[name, "share"] = share
        found[name, "share_with_others"] = (carried - covariance[np.ix_(group, group)].sum(axis=(0, 1))) / total
        if tally.through_genes is not None:
            found[name, "share_through_genes"] = tally.through_genes[group].sum(axis=0) / total
        found[name, "share_per_variant"] = share / (count / records.sum())
        found[name, "effective_variants"] = tally.effective(group)
        for part_held in HELD:
            found[name, f"variants_with_{part_held:.0%}"] = tally.fewest(group, part_held)
        if name != COPY_NUMBER:
            for effect in SIZES:
                found[name, f"above_{effect:g}"] = tally.above(group, effect / size) / count
            found[name, "slope_with_frequency"] = tally.slope("frequency", group)
        if name not in (*SMALL, ALL_SMALL, COPY_NUMBER):
            found[name, "ratio_to_small"] = tally.ratio(group)
            found[name, "variance_beyond_small"] = tally.beyond(group) * count * size**2
        if name not in (*SMALL, ALL_SMALL, REPEAT, COPY_NUMBER):
            found[name, "slope_with_length"] = tally.slope("length", group)
    return found


@dataclass(frozen=True)
class Finding:
    """One quantity of one group: its estimate from the draws, the ends of its range (``draw_laws.range_of``), and what that says."""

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
    if quantity.startswith(("variants_with_", "effective_")):
        # What the report on effects by type counts and compares (benchmarks/results/variant_effects); no fit reads it.
        return UNKNOWN if high > 4.0 * low else ""
    if quantity == "variance_beyond_small":
        return "above" if low > 0 else "below" if high < 0 else "not clear"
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


ADDED_UP = ("genetic_variance", "share", "share_with_others", "share_through_genes", "share_per_variant", "variance_beyond_small")
"""The quantities whose estimate is the mean over the draws. The means of the shares still add up to 1, and none is low only because its draws are
lopsided. A ratio, a slope or a count keeps the median, because a few extreme draws would decide its mean."""


def finding(quantity: str, draws: F64Array) -> Finding:
    """The quantity's estimate (``ADDED_UP``) and interval over its ``draws``; NaN where a draw has no value."""
    if not np.all(np.isfinite(draws)):
        return Finding(np.nan, np.nan, np.nan, "")
    low, high = range_of(draws).tolist()
    return Finding(float(draws.mean() if quantity in ADDED_UP else np.median(draws)), low, high, verdict(quantity, low, high))


class Fitted(NamedTuple):
    """What ``drawn`` reads of a model: its ``law``, where its records are among all (``rows``, ascending), how many codes a standard deviation of each has (``scales``), and their ``layout``."""

    law: SampledDraws
    rows: I64Array
    scales: F64Array
    layout: Layout


def drawn(
    models: Sequence[Fitted], centred: Callable[[I64Array], NDArray], per_unit: F64Array, people: int, working_bytes: int, workers: int,
) -> Iterator[tuple[Tally, F64Array]]:
    """What ``quantities`` and ``covariances`` read of each of the ``models``, in every draw of its law: the sums over its records, and the genetic values [types, people, draws] that each type
    gives the people. ``centred(rows)`` gives the codes [rows, people] of some of all records, less about their mean, and is asked once for all models that are read together: as many as half of
    ``working_bytes`` holds, and one at least. The workers share the other half, each for a run of records. ``per_unit``: how many codes of each of all records are an allele or a copy."""
    waiting, room = list(models), working_bytes // 2
    while waiting:
        together: list[tuple[Fitted, Tally, F64Array, F64Array | None]] = []
        held = 0
        while waiting:
            tally = Tally(waiting[0].layout, waiting[0].law.draw_count)
            values = np.zeros((len(tally.layout.types), people, tally.draws))
            through = None if waiting[0].law.genes is None else np.zeros_like(values)
            held += tally.nbytes + values.nbytes * (1 if through is None else 2)
            if together and held > room:
                break
            together.append((waiting.pop(0), tally, values, through))
        _read_through(together, centred, per_unit, people, room // workers, workers)
        while together:
            _model, tally, values, through = together.pop(0)
            if through is not None:
                whole = values.sum(axis=0)
                tally.through_genes = np.einsum("ipd,pd->id", through, whole - whole.mean(axis=0), optimize=True) / people
            yield tally, values


def _read_through(
    together: Sequence[tuple[Fitted, Tally, F64Array, F64Array | None]], centred: Callable[[I64Array], NDArray], per_unit: F64Array, people: int, share: int, workers: int,
) -> None:
    """One pass over the genotypes for ``drawn``. Each worker has ``share`` bytes, half of them for genotypes."""
    asked = np.zeros(per_unit.size, dtype=bool)
    for model, *_found in together:
        asked[model.rows] = True
    every = np.flatnonzero(asked)
    step = min(max(1, share // (2 * _FLOAT64_BYTES * people)), *(tile_rows(model.law, share // 2) for model, *_found in together))

    def add(start: int) -> None:
        rows = every[start : start + step]
        codes = centred(rows)
        for model, tally, values, through in together:
            first, last = np.searchsorted(model.rows, (rows[0], rows[-1] + 1)).tolist()
            if first == last:
                continue
            own, index, effects = model.rows[first:last], model.layout.index[first:last], model.law.tile(first, last)
            places, per_code = np.searchsorted(rows, own), effects / model.scales[first:last, None]
            sums = [(values, np.arange(own.size), per_code)]
            if through is not None:
                among, shared = model.law.genes.tile(first, last)
                sums.append((through, among, shared / model.scales[first:last][among, None]))
            for total, among, each_code in sums:
                for kind in np.unique(index[among]):
                    members = np.flatnonzero(index[among] == kind)
                    part = codes[places[among[members]]].T @ each_code[members].astype(codes.dtype)
                    with tally.lock:
                        total[kind] += part
            tally.add(first, effects * effects, np.square(per_code * per_unit[own, None]), model.law.random_weights(first, last))

    with ThreadPoolExecutor(workers) as pool, threadpool_limits(1, user_api="blas"):
        each(pool, add, range(0, every.size, step))


OF_THE_LAW = ("assumed_low", "assumed_high", "left_of_prior", "chance_it_matters")
"""The columns that only the rows of the law's own numbers (``SHARED``) fill."""
REPORT = ("model", "status", "type", "variants", "quantity", "estimate", *OF_THE_LAW, "note")
REPORT_PEOPLE = 5_000
"""The most people over whom the report takes its variances. The variance of a score over so many has a standard error of about 2%, sqrt(2 / 5,000)."""
STATUS = "experimental, no interval"
"""What every row says of itself until intervals are shown to hold (``benchmarks/results/variant_effects``). Until then the report gives neither
an interval nor a ``verdict``."""
LOW = "usually too small in simulated traits, and the part of SVs the most (docs/files.md)"
# What the report on effects by type counts and compares (benchmarks/results/variant_effects); no fit reads it.
FARTHEST = 100.0
"""A ratio whose interval's ends are more than this many times apart is given no number."""
UNDETERMINED = "not determined by these data (variance_beyond_small says by how much the variance differs)"
STARTS = {
    "slope_with_frequency": f"every fit starts from a published slope of {FREQUENCY_SLOPE[0]:g}: a value near it may not come from this trait",
    "slope_with_length": "every fit starts from 0: a value near it can mean that this trait didn't show a slope",
    "ratio_to_small": "every fit starts from 1: a value near it can mean that this trait didn't show a difference, not that there is none",
}
"""What is said beside a quantity that the prior shapes where the data are weak, for a law that wasn't learned from samples. The draws of the effects come from that prior."""
LEARNED = {"slope_with_frequency": "frequency", "slope_with_length": "SV length", "ratio_to_small": "SV"}
"""The column of a learned law (``annotation_design.LawColumns``) that stands for each of these quantities. All types of SVs share theirs. A ratio's column compares with single bases alone, the ratio itself
with short indels too."""
OF_REPEATS = LEARNED | {"ratio_to_small": "repeat"}


class Shared(NamedTuple):
    """A number that a learned law has once for many variants: the ``quantity`` and the ``group`` of its own row, ``whom`` it holds for, ``what`` it is, and its value ``in_unit`` of the report."""

    quantity: str
    group: str
    whom: str
    what: str
    in_unit: Callable[[F64Array], F64Array]

    def expected(self, low: float, high: float) -> str:
        said = f"{self.whom} to have {low:.2g} to {high:.2g} times the effect variance of SNVs of the same frequency" if self.what == "factor" else f"a slope of {low:.2g} to {high:.2g}"
        return f"before this trait was seen, the model expected {said} (95%). This is one {self.what} for all {self.whom}"

    def followed(self) -> str:
        said = f"where this trait says little, this number follows the model's one {self.what} for all {self.whom}: see the row {self.quantity}"
        # docs/files.md has the numbers. It ends when a column has a number for each of the law's two classes.
        return f"{said}. That factor is too large where only the weak effects of {self.whom} are special and the few strong ones are not" if self.what == "factor" else said


SHARED = {
    "SV": Shared("model_ratio", ALL_STRUCTURAL, "SVs", "factor", np.exp),
    "repeat": Shared("model_ratio", REPEAT, "repeats", "factor", np.exp),
    "frequency": Shared("model_slope_with_frequency", ALL, "variants", "slope", lambda ends: FREQUENCY_SLOPE[0] + ends),
    "SV length": Shared("model_slope_with_length", ALL_STRUCTURAL, "SVs", "slope", lambda ends: np.log(10.0) * ends),  # the law's is per factor of e
}
"""By the law's column. A type's own quantity is worked out from its effects; these come from the law, so they aren't given an estimate."""
NOTHING = "the fit found no genetic variance it can measure"
TOGETHER = f"linked SNVs and short indels are hard to tell apart: rely on the row {ALL_SMALL}"


def undetermined(ratio: Finding) -> bool:
    """Whether the interval of a ``ratio`` spans more than FARTHEST, or has no ends."""
    return not ratio.high <= FARTHEST * ratio.low


class Taught(NamedTuple):
    """Of one column's factor, in the law's own unit: the 95% interval that the prior alone gives it, how wide it is after the data in units of that, and the column's chance to matter."""

    low: float
    high: float
    left: float
    matters: float


def taught(law: object) -> dict[str, Taught]:
    """What a trait taught the ``law`` about each of its columns: how wide the 95% interval of the column's factor still is, over all starts together, in units of its width under the prior alone; and
    the column's chance to matter, the mean over the starts. Nothing for a law that wasn't learned from samples."""
    if not isinstance(law, SavedLaw) or not law.starts.size:
        return {}
    after, before = law.factors[:, :, 2].max(axis=0) - law.factors[:, :, 1].min(axis=0), law.prior[:, 2] - law.prior[:, 1]
    told = map(Taught, *law.prior[:, 1:].T.tolist(), (after / before).tolist(), law.matters.mean(axis=0).tolist())
    return dict(reversed(list(zip(law.columns.tolist(), told))))  # an annotation can have the name of a column before it, which then counts


def effect_report(
    models: Sequence[FittedModel], store: DosageStore, people: I64Array, prevalence: Mapping[str, float], working_bytes: int, workers: int,
) -> list[list[tuple[object, ...]]]:
    """The rows of REPORT for each of ``models``, over the ``people`` (ascending columns of the store), whose genotypes are read once for as many models as ``working_bytes`` holds (``drawn``). An
    effect is in standard deviations of what the covariates leave of the trait. A yes/no trait's is on the liability scale, from its ``prevalence`` in the population, by the model's name; without
    one, neither a variance is given nor are effects above a size counted. A ratio that these data don't determine gets no number. A model whose fit did not settle says so in each line, and one that
    found nothing (``model_acceptance.found_nothing``) gets one line that says so: its shares would be those of its prior."""
    table, reader = store.variant_table, StoreRowReader(store, people)
    classes = np.asarray(VARIANT_CLASS_LEGEND, dtype=object)[np.asarray(table.variant_class)]
    lengths = record_lengths(table)
    frequency = np.asarray(table.sum_code, dtype=np.float64) / (2.0 * CODES_PER_DOSAGE * store.n_samples)
    laid: list[tuple[I64Array, Layout]] = []

    def layout_of(rows: I64Array) -> Layout:
        for known, layout in laid:
            if np.array_equal(known, rows):
                return layout
        chromosome, position = (np.asarray(column)[rows].astype(np.int64) for column in (table.chromosome, table.position))
        laid.append((rows, Layout.of(variant_types(classes[rows], lengths[rows]), chromosome, position, frequency[rows], lengths[rows])))
        return laid[-1][1]

    def centred(rows: I64Array) -> NDArray:
        codes = reader.read(rows).astype(np.float32)
        return codes - codes.mean(axis=1, keepdims=True)

    asked = {
        (place, index): Fitted(own.posterior_draws, own.store_rows, own.signed_scales, layout_of(own.store_rows))
        for place, model in enumerate(models) for index, (own, nothing) in enumerate(zip(model.scoring, found_nothing(model.certificate), strict=True)) if not nothing
    }
    read = drawn(list(asked.values()), centred, np.asarray(table.codes_per_unit, dtype=np.float64), people.size, working_bytes, workers)
    lines = {
        (place, index): _lines(models[place], index, tally, covariances(values), prevalence.get(models[place].model_names[index], np.nan))
        for (place, index), (tally, values) in zip(asked, read, strict=True)
    }
    return [
        [line for index, name in enumerate(model.model_names) for line in lines.get((place, index), [(name, STATUS, ALL, model.scoring[index].store_rows.size, "genetic_variance", np.nan, *np.full(len(OF_THE_LAW), np.nan), NOTHING)])]
        for place, model in enumerate(models)
    ]


def _lines(model: FittedModel, index: int, tally: Tally, covariance: F64Array, prevalence: float) -> list[tuple[object, ...]]:
    """The rows of REPORT for one model of ``model``, from what ``drawn`` read of it."""
    layout, binary, settled = tally.layout, model.scoring[index].trait_type == TraitType.BINARY, bool(model.certificate["prior_settled"][index])
    if not binary:
        size = 1.0 / np.sqrt(np.mean(covariance.sum(axis=(0, 1))) + model.noise_variance[index])
    elif np.isnan(prevalence):
        size = 1.0
    else:
        size = prevalence * (1.0 - prevalence) / stats.norm.pdf(stats.norm.isf(prevalence))
    counts = {ALL: layout.index.size} | {group: int(np.isin(layout.index, places).sum()) for group, places in layout.groups().items()}
    told, lines = taught(model.hyperparameters[index]), []
    for (group, quantity), draws in quantities(tally, covariance, size).items():
        if quantity.startswith(("above_", "genetic_", "variance_")) and binary and np.isnan(prevalence):
            continue
        found = finding(quantity, draws)
        open_ratio = quantity == "ratio_to_small" and undetermined(found)
        column = (OF_REPEATS if group == REPEAT else LEARNED).get(quantity)
        notes = [UNDETERMINED] if open_ratio else [SHARED[column].followed() if column in told else STARTS[quantity]] if column else []
        notes += [LOW] * (quantity in ("genetic_variance", "variance_beyond_small")) + [TOGETHER] * (group in SMALL and ALL_SMALL in counts) + ["the fit did not settle"] * (not settled)
        lines.append((model.model_names[index], STATUS, group, counts[group], quantity, np.nan if open_ratio else found.estimate, *np.full(len(OF_THE_LAW), np.nan), "; ".join(notes)))
    for column, shared in SHARED.items():
        if column in told and shared.group in counts:
            low, high = shared.in_unit(np.array(told[column][:2])).tolist()
            said = (f"{number:.2g}" for number in (low, high, told[column].left, told[column].matters))
            lines.append((model.model_names[index], STATUS, shared.group, counts[shared.group], shared.quantity, np.nan, *said, "; ".join([shared.expected(low, high)] + ["the fit did not settle"] * (not settled))))
    return lines
