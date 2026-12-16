"""Step ``effects``: each record's effect and its summaries by class, length and frequency."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import json
import os
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy import special, stats

from all_of_us.config import ARMS
from all_of_us.direct_sv import ROW_SOURCE, ROW_SOURCES
from all_of_us.fit import checked_trait_model, fitted_model_directory, structural_lengths
from all_of_us.people import Cohort, read_cohort
from all_of_us.run import KEY_FILE, Run, StepPart, write_json
from all_of_us.score import ARM_SCORES, arm_scores, batch_unit, opened_store, read_scores, score_batch, scored_traits
from sv_pgs._typing import BoolArray, F64Array, I64Array, NDArray
from sv_pgs.all_of_us import MINIMUM_REPORTED_PARTICIPANTS
from sv_pgs.config import TraitType, VariantClass
from sv_pgs.dosage_store import CODES_PER_DOSAGE, DosageStore, MAXIMUM_CODE, VARIANT_CLASSES, VARIANT_CLASS_LEGEND, VariantTable
from sv_pgs.draw_laws import ProductMixtureDraws, tile_rows
from sv_pgs.fast_scoring import SIGNED_CODE_OFFSET
from sv_pgs.model_acceptance import require_scorable
from sv_pgs.output_tables import (
    EFFECTS_BY_CLASS,
    EFFECT_BY_FREQUENCY,
    FREQUENCY_ALPHA,
    GENETIC_VARIANCE,
    LOCUS_VARIANCE,
    PRIOR_BY_LENGTH,
    PRIOR_ENRICHMENT,
    Rows,
    hidden_records,
    suppressed_levels,
    values_shown,
    write_tables,
)
from sv_pgs.units import Unit
from sv_pgs.variant_typing import COMMUNITY_SV_MINIMUM_LENGTH

LENGTH_DECADE = 10
"""The effects summary bins a structural record's length by decades from COMMUNITY_SV_MINIMUM_LENGTH (50-499 bp,
500-4,999 bp, ...): a display grouping, never an input to any fit."""
SHORT_RECORDS = "<50"
"""The length bin of every record shorter than a structural variant."""
UNKNOWN_LENGTH = "unknown"
"""The length bin of a record whose length the call set does not state."""


@dataclass(frozen=True, slots=True)
class VariantEffects:
    """One fitted model's effects per fitted store record, in the record's own units (one ALT allele, or one copy), on the fitted
    likelihood's scale: ``unit`` x beta, for beta the effect of the standardized signed code. The moments are those of the law the
    model's draws come from."""

    store_rows: I64Array
    mean: F64Array
    standard_deviation: F64Array
    probability_positive: F64Array
    probability_negative: F64Array
    unit: F64Array

    @property
    def second_moment(self) -> F64Array:
        """E[effect^2 | data], per unit."""
        return self.mean * self.mean + self.standard_deviation * self.standard_deviation

    @property
    def standardized_second_moment(self) -> F64Array:
        """E[beta^2 | data], a record's own share of the genetic variance."""
        return self.second_moment / (self.unit * self.unit)


def variant_effects(scoring: Any, codes_per_unit: NDArray, working_bytes: int) -> VariantEffects:
    """The effects of ``scoring`` (a ``fast_scoring.ScoringModel``) at its store rows, reading its draws a tile of rows
    at a time within ``working_bytes``."""
    rows, coefficients = np.asarray(scoring.store_rows, dtype=np.int64), np.asarray(scoring.coefficients, dtype=np.float64)
    unit = np.asarray(codes_per_unit, dtype=np.float64)[rows] / np.asarray(scoring.signed_scales, dtype=np.float64)
    law, count = scoring.posterior_draws, rows.shape[0]
    variance, positive, negative = np.empty(count), np.empty(count), np.empty(count)
    step = tile_rows(law, working_bytes)
    for start in range(0, count, step):
        stop = min(start + step, count)
        tile, mean = slice(start, stop), coefficients[start:stop]
        if isinstance(law, ProductMixtureDraws):
            variance[tile], positive[tile], negative[tile] = law.marginal_summary(start, stop, mean, include_negative=True)
        else:
            draws = law.tile(start, stop)
            variance[tile] = np.mean((draws - mean[:, None]) ** 2, axis=1)
            positive[tile], negative[tile] = np.mean(draws > 0.0, axis=1), np.mean(draws < 0.0, axis=1)
    return VariantEffects(rows, coefficients * unit, np.sqrt(variance) * unit, positive, negative, unit)


def length_bins(lengths: F64Array) -> NDArray:
    """Each record's length bin: SHORT_RECORDS below COMMUNITY_SV_MINIMUM_LENGTH, else its decade from it, and UNKNOWN_LENGTH
    where NaN, which sorts after every edge."""
    edges = [COMMUNITY_SV_MINIMUM_LENGTH]
    while edges[-1] <= np.nanmax(lengths, initial=0):
        edges.append(edges[-1] * LENGTH_DECADE)
    labels = [SHORT_RECORDS, *(f"{low}-{high - 1}" for low, high in zip(edges, edges[1:])), UNKNOWN_LENGTH]
    return np.array(labels, dtype=object)[np.searchsorted(edges, lengths, side="right")]


@dataclass(frozen=True, slots=True)
class PriorMoments:
    """The learned prior at each fitted record of one model (``prior_moments``): the prior variance of its effect on its
    standardized genotype, and its prior expected |effect| per unit."""

    variance: F64Array
    absolute_effect: F64Array


def prior_moments(scoring: Any, unit: F64Array) -> PriorMoments | None:
    """The prior at each of ``scoring``'s records from its mean-field draw law, ``unit`` its units per standardized genotype. The
    law holds log u_j = o_j + d_j' theta and its class's masses pi_ck on the nodes t_k, so beta_j ~ sum_k pi_ck N(0, u_j e^t_k)
    has the variance u_j sum_k pi_ck e^t_k and the mean absolute value sqrt(2 / pi) sqrt(u_j) sum_k pi_ck e^(t_k / 2), both
    given per unit. None for dense draws, which hold no prior."""
    law = scoring.posterior_draws
    if not isinstance(law, ProductMixtureDraws):
        return None
    grid = np.asarray(law.log_variance_grid, dtype=np.float64)
    density = np.asarray(law.log_density, dtype=np.float64)
    classes = np.asarray(law.class_index, dtype=np.int64)
    log_scale = np.asarray(law.log_scale, dtype=np.float64)
    return PriorMoments(
        variance=np.exp(log_scale + special.logsumexp(density + grid, axis=1)[classes]),
        absolute_effect=np.sqrt(2.0 / np.pi) * np.exp(0.5 * log_scale + special.logsumexp(density + 0.5 * grid, axis=1)[classes]) * unit,
    )


JACKKNIFE_BLOCKS = 200
"""The delete-one-block jackknife's blocks: contiguous runs of the fitted records in store (genome) order, as LD score regression's
200 (Bulik-Sullivan et al. 2015, Nat Genet 47:291), each long against LD."""


def jackknife_blocks(count: int, blocks: int) -> I64Array:
    """Each of ``count`` rows' block: ``blocks`` contiguous runs, or one a row where there are fewer rows."""
    blocks = min(blocks, count)
    return np.repeat(np.arange(blocks), np.diff(np.linspace(0, count, blocks + 1).astype(np.int64)))


def _jackknife_error(deleted: F64Array) -> float:
    """The jackknife standard error of a value from what it is without each block; NaN for fewer than two blocks, or where it is
    nothing without one."""
    blocks = deleted.shape[0]
    if blocks < 2 or not np.all(np.isfinite(deleted)):
        return float("nan")
    return float(np.sqrt((blocks - 1) / blocks * np.sum((deleted - deleted.mean()) ** 2)))


def jackknife_ratio(values: F64Array, member: BoolArray, reference: BoolArray, blocks: int, means: bool = True) -> tuple[float, float]:
    """The mean of ``values`` over ``member`` relative to their mean over ``reference`` (with ``means`` false, their sum
    relative to their sum), and its jackknife standard error over ``blocks`` blocks (``jackknife_blocks``)."""
    block = jackknife_blocks(values.shape[0], blocks)
    blocks = min(blocks, values.shape[0])

    def sums(mask: BoolArray) -> tuple[F64Array, F64Array]:
        counts = np.bincount(block[mask], minlength=blocks).astype(np.float64) if means else np.ones(blocks)
        return np.bincount(block[mask], weights=values[mask], minlength=blocks), counts

    (member_sum, member_count), (reference_sum, reference_count) = sums(member), sums(reference)
    with np.errstate(divide="ignore", invalid="ignore"):
        estimate = (member_sum.sum() / member_count.sum()) / (reference_sum.sum() / reference_count.sum())
        deleted = ((member_sum.sum() - member_sum) / (member_count.sum() - member_count)) / (
            (reference_sum.sum() - reference_sum) / (reference_count.sum() - reference_count)
        )
    return float(estimate), _jackknife_error(deleted)


def with_interval(estimate: float, standard_error: float) -> tuple[float, float, float, float]:
    """An estimate, its standard error, and the two ends of its normal interval at CONFIDENCE_LEVEL."""
    half = stats.norm.ppf((1.0 + CONFIDENCE_LEVEL) / 2.0) * standard_error
    return estimate, standard_error, estimate - half, estimate + half


PRIOR_REFERENCE_CLASS = VariantClass.SNV.value
"""The class every prior and posterior enrichment is relative to: SNVs, the class every arm fits."""
ALL_STRUCTURAL = "all_structural"
"""The class name of the rows over every structural record together."""


@dataclass(frozen=True, slots=True)
class _RecordParts:
    """Which counts of one model's records its tables show. The records form one tree, so no difference of shown counts gives 1 to
    20 of them: they are the structural parts (``structural_lengths``) and the shorter parts of the classes, two partitions each
    hidden as one (``suppressed_levels``), and a structural part is its length bins, hidden with it or as a partition too."""

    classes: NDArray
    structural: BoolArray
    hidden_structural: set[str]
    hidden_short: set[str]

    @classmethod
    def of(cls, classes: NDArray, lengths: F64Array) -> _RecordParts:
        structural = structural_lengths(lengths)
        hidden = [
            suppressed_levels({name: (members,) for name, members in Counter(classes[part].tolist()).items()}) for part in (structural, ~structural)
        ]
        return cls(classes, structural, *hidden)

    def length_rows(self, bins: NDArray) -> Iterator[tuple[str, str, BoolArray, bool]]:
        """Each class's length bins, by name: the class, the bin, its records and whether they are hidden."""
        cells = Counter(zip(self.classes.tolist(), bins.tolist()))
        hidden = {(name, SHORT_RECORDS) for name in self.hidden_short}
        for name in {name for name, level in cells if level != SHORT_RECORDS}:
            sizes = {level: (members,) for (owner, level), members in cells.items() if owner == name and level != SHORT_RECORDS}
            hidden |= {(name, level) for level in (sizes if name in self.hidden_structural else suppressed_levels(sizes))}
        for name, level in sorted(cells):
            yield name, level, (self.classes == name) & (bins == level), (name, level) in hidden

    def class_rows(self) -> Iterator[tuple[str, BoolArray, bool]]:
        """Each class by name, its structural records or, where it has none, its shorter ones, then ALL_STRUCTURAL: the class, its
        records and whether they are hidden."""
        structural = set(self.classes[self.structural].tolist())
        for name in sorted(set(self.classes.tolist())):
            part, hidden = (self.structural, self.hidden_structural) if name in structural else (~self.structural, self.hidden_short)
            yield name, (self.classes == name) & part, name in hidden
        if structural:
            yield ALL_STRUCTURAL, self.structural, int(self.structural.sum()) < MINIMUM_REPORTED_PARTICIPANTS


def _counted(member: BoolArray, hidden: bool, values: Callable[[BoolArray], Sequence[Any]]) -> Sequence[Any]:
    """A row's record count and its ``values`` over ``member``, or, ``hidden``, the count's text alone."""
    members = int(member.sum())
    return (hidden_records(members),) if hidden else (members, *values(member))


def _prior_values(parts: _RecordParts, prior: PriorMoments, second: F64Array) -> tuple[Callable[[BoolArray], Sequence[Any]], ...]:
    """What PRIOR_BY_LENGTH and what PRIOR_ENRICHMENT say of a row's records, for ``second`` their E[beta^2 | data]. Hidden SNVs show
    nothing relative to them: their mean would follow from a shown mean and its enrichment. Where the structural records or the
    shorter ones are 1 to 20 in all, a value relative to every record would give that count back."""
    snvs, every = parts.classes == PRIOR_REFERENCE_CLASS, np.ones(parts.classes.shape[0], dtype=bool)
    compared = bool(snvs.any()) and PRIOR_REFERENCE_CLASS not in parts.hidden_short
    totalled = all(not 0 < int(part.sum()) < MINIMUM_REPORTED_PARTICIPANTS for part in (parts.structural, ~parts.structural))
    snv_variance = prior.variance[snvs].mean() if compared else np.nan

    def relative(member: BoolArray, reference: BoolArray, shown: bool, means: bool = True) -> tuple[float, float, float, float]:
        return with_interval(*jackknife_ratio(second, member, reference, JACKKNIFE_BLOCKS, means) if shown else (np.nan, np.nan))

    def of_bin(member: BoolArray) -> Sequence[Any]:
        variance = prior.variance[member]
        return (
            variance.mean(), np.exp(np.mean(np.log(variance))), prior.absolute_effect[member].mean(), variance.mean() / snv_variance,
            second[member].mean(), *relative(member, snvs, compared),
        )

    def of_class(member: BoolArray) -> Sequence[Any]:
        variance = prior.variance[member]
        share, _error, *share_ends = relative(member, every, totalled, means=False)
        heritability, _error, *heritability_ends = relative(member, every, totalled)
        return (
            variance.mean(), variance.mean() / snv_variance, variance.sum() / prior.variance.sum() if totalled else "", second[member].mean(),
            *relative(member, snvs, compared), share, *share_ends, int(member.sum()) / member.shape[0] if totalled else "",
            heritability, *heritability_ends,
        )

    return of_bin, of_class


def effect_summaries(
    trait: str, arm: str, classes: NDArray, bins: NDArray, lengths: F64Array, effects: VariantEffects, prior: PriorMoments | None, frequency: F64Array,
) -> dict[str, Rows]:
    """One model's rows of EFFECTS_BY_CLASS, PRIOR_BY_LENGTH, PRIOR_ENRICHMENT and ``frequency_dependence``'s tables, by file name,
    from its records in store order; without a learned ``prior``, no prior rows and blank prior columns."""
    parts, second = _RecordParts.of(classes, lengths), effects.second_moment

    def signs_and_sizes(member: BoolArray) -> Sequence[Any]:
        mean, absolute = effects.mean[member], np.abs(effects.mean[member])
        signs = {"positive": int(np.sum(mean > 0.0)), "negative": int(np.sum(mean < 0.0))}
        hidden = suppressed_levels({"zero": (mean.shape[0] - sum(signs.values()),), **{sign: (count,) for sign, count in signs.items()}})
        return (
            *("suppressed" if sign in hidden else count for sign, count in signs.items()), effects.probability_positive[member].sum(),
            effects.probability_negative[member].sum(), absolute.mean(), np.median(absolute), np.sqrt(second[member].mean()),
        )

    lines: dict[str, Rows] = {table.name: [] for table in (EFFECTS_BY_CLASS, PRIOR_BY_LENGTH, PRIOR_ENRICHMENT)}
    by_length, per_allele = {EFFECTS_BY_CLASS: signs_and_sizes}, None
    if prior is not None:
        by_length[PRIOR_BY_LENGTH], of_class = _prior_values(parts, prior, effects.standardized_second_moment)
        per_allele = prior.variance * effects.unit * effects.unit
        lines[PRIOR_ENRICHMENT.name] = [PRIOR_ENRICHMENT.row(trait, arm, name, *_counted(member, hidden, of_class)) for name, member, hidden in parts.class_rows()]
    for name, level, member, hidden in parts.length_rows(bins):
        for table, values in by_length.items():
            lines[table.name].append(table.row(trait, arm, name, level, *_counted(member, hidden, values)))
    return {**lines, **frequency_dependence(trait, arm, classes, lengths, frequency, second, per_allele)}


FREQUENCY_EDGES = (0.0, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5)
"""The minor allele frequency bins of EFFECT_BY_FREQUENCY: (low, high], the first from 0 inclusive. A display grouping, never an
input to any fit; an empty bin has no row."""
FREQUENCY_BINS = tuple(f"{low:g}-{high:g}" for low, high in zip(FREQUENCY_EDGES, FREQUENCY_EDGES[1:]))


def frequency_alpha(heterozygosity: F64Array, variance: F64Array, counts: F64Array) -> F64Array:
    """alpha along the last axis: the slope of log(``variance`` / ``counts``) on log(``heterozygosity`` / ``counts``)
    (bin sums over the bins' record ``counts``), each bin weighted by its records; NaN where fewer than two bins hold
    records or their mean heterozygosities do not differ."""
    with np.errstate(divide="ignore", invalid="ignore"):
        held = counts > 0
        weights = np.where(held, counts, 0.0)
        x = np.where(held, np.log(heterozygosity / counts), 0.0)
        y = np.where(held, np.log(variance / counts), 0.0)
        total = weights.sum(axis=-1, keepdims=True)
        x_centred = x - (weights * x).sum(axis=-1, keepdims=True) / total
        y_centred = y - (weights * y).sum(axis=-1, keepdims=True) / total
        spread = (weights * x_centred * x_centred).sum(axis=-1)
        slope = (weights * x_centred * y_centred).sum(axis=-1) / spread
    return np.where((held.sum(axis=-1) >= 2) & (spread > 0), slope, np.nan)


def frequency_dependence(
    trait: str, arm: str, classes: NDArray, lengths: F64Array, frequency: F64Array, second: F64Array, prior: F64Array | None,
) -> dict[str, Rows]:
    """One model's rows of EFFECT_BY_FREQUENCY and FREQUENCY_ALPHA from its records in store order: ``frequency`` is the counted
    allele's, ``second`` and ``prior`` one allele's posterior second moment and prior variance. The rows are PRIOR_ENRICHMENT's
    without the copy numbers, whose unit is no allele; a class's bins are hidden as a partition, and every alpha reads only
    shown bins. ALL_STRUCTURAL's is hidden too where 1 to 20 copy numbers are left out, or 1 to 20 records kept."""
    copies = classes == VariantClass.COPY_NUMBER.value
    rows: list[tuple[str, BoolArray, bool]] = []
    for name, member, hidden in _RecordParts.of(classes, lengths).class_rows():
        if name != VariantClass.COPY_NUMBER.value:
            few = any(0 < int(part.sum()) < MINIMUM_REPORTED_PARTICIPANTS for part in (member & ~copies, member & copies))
            rows.append((name, member & ~copies, hidden or few))
    heterozygosity = 2.0 * frequency * (1.0 - frequency)
    level = np.searchsorted(FREQUENCY_EDGES[1:-1], np.minimum(frequency, 1.0 - frequency), side="left")

    def moments(member: BoolArray) -> Sequence[Any]:
        return heterozygosity[member].mean(), "" if prior is None else prior[member].mean(), second[member].mean()

    by_frequency: Rows = []
    readable = np.zeros(classes.shape[0], dtype=bool)
    for name, member, hidden in rows:
        if name == ALL_STRUCTURAL:
            continue
        sizes = {label: (int(count),) for label, count in zip(FREQUENCY_BINS, np.bincount(level[member], minlength=len(FREQUENCY_BINS))) if count}
        hidden_bins = set(sizes) if hidden else suppressed_levels(sizes)
        for number, label in enumerate(FREQUENCY_BINS):
            if label not in sizes:
                continue
            chosen = member & (level == number)
            if label not in hidden_bins:
                readable |= chosen
            by_frequency.append(EFFECT_BY_FREQUENCY.row(trait, arm, name, label, *_counted(chosen, label in hidden_bins, moments)))

    shape = min(JACKKNIFE_BLOCKS, classes.shape[0]), len(FREQUENCY_BINS)
    cell = jackknife_blocks(classes.shape[0], JACKKNIFE_BLOCKS) * shape[1] + level

    def alphas(member: BoolArray) -> tuple[float, float, F64Array]:
        """Over ``member``'s records: the prior's alpha, the posterior's, and the posterior's without each jackknife block."""
        def sums(values: F64Array) -> F64Array:
            return np.bincount(cell[member], weights=values[member], minlength=shape[0] * shape[1]).reshape(shape)

        counts, mixed, moment = sums(np.ones(classes.shape[0])), sums(heterozygosity), sums(second)
        whole = float(frequency_alpha(mixed.sum(axis=0), moment.sum(axis=0), counts.sum(axis=0)))
        deleted = frequency_alpha(mixed.sum(axis=0) - mixed, moment.sum(axis=0) - moment, counts.sum(axis=0) - counts)
        return np.nan if prior is None else float(frequency_alpha(mixed.sum(axis=0), sums(prior).sum(axis=0), counts.sum(axis=0))), whole, deleted

    snvs = next((member for name, member, hidden in rows if name == PRIOR_REFERENCE_CLASS and not hidden), None)
    _prior, snv_alpha, snv_deleted = (np.nan, np.nan, np.nan) if snvs is None else alphas(snvs & readable)

    def slopes(member: BoolArray) -> Sequence[Any]:
        learned, whole, deleted = alphas(member & readable)
        # the SNVs' own row is not compared with itself
        difference = (np.nan, np.nan) if member is snvs else (whole - snv_alpha, _jackknife_error(deleted - snv_deleted))
        return np.unique(level[member & readable]).shape[0], learned, *with_interval(whole, _jackknife_error(deleted)), *with_interval(*difference)

    return {
        EFFECT_BY_FREQUENCY.name: by_frequency,
        FREQUENCY_ALPHA.name: [
            FREQUENCY_ALPHA.row(trait, arm, name, *_counted(member, hidden, slopes), notes=("descriptive_prior_and_LD_dependent",)) for name, member, hidden in rows
        ],
    }


def read_locus_panel(path: str | Path) -> list[dict[str, Any]]:
    """The panel's windows (``WorkspaceConfig.locus_panel``), each with its name, kind, store chromosome, first and last
    position (both included) and traits."""
    loci = json.loads(Path(path).read_text(encoding="utf-8"))["loci"]
    for locus in loci:
        if not {"name", "kind", "chromosome", "start", "end", "traits"} <= set(locus) or not int(locus["start"]) <= int(locus["end"]):
            raise ValueError(f"{path}: a locus needs its name, kind, chromosome, start <= end and traits: {locus.get('name')!r}.")
    return loci


SHORT_INDEL_CLASS = "short_indel"
"""The locus table's class of every record but an SNV shorter than a structural variant (SHORT_RECORDS)."""


def locus_classes(classes: NDArray, bins: NDArray) -> NDArray:
    """Each record's class as the locus table splits a window: SNVs, short indels (SHORT_INDEL_CLASS) and each structural
    class, whose records are COMMUNITY_SV_MINIMUM_LENGTH and longer (``length_bins``), so no short deletion is counted
    as a structural one."""
    short = (bins == SHORT_RECORDS) & (classes != PRIOR_REFERENCE_CLASS)
    return np.where(short, SHORT_INDEL_CLASS, classes)


def fewest_carriers(table: VariantTable, rows: I64Array, sample_count: int) -> F64Array:
    """The smallest share of the samples that can carry the minor allele of each of ``rows``, from its code sums: its minor allele
    frequency, every copy in a homozygote. A copy number has none: its carriers are the samples off its modal copy number, and the
    fewest are its mean squared distance from it over the largest its codes hold."""
    sums = np.asarray(table.sum_code)[rows].astype(np.int64)
    frequency = sums / (2.0 * CODES_PER_DOSAGE * sample_count)
    fewest = np.minimum(frequency, 1.0 - frequency)
    copies = np.asarray(table.variant_class)[rows] == VARIANT_CLASSES.index(VariantClass.COPY_NUMBER)
    # In codes: the modal copy number's code, and each record's squared distance from it summed over the samples.
    modal = -np.asarray(table.value_origin)[rows][copies].astype(np.int64) * np.asarray(table.codes_per_unit)[rows][copies].astype(np.int64)
    squares = np.asarray(table.sum_code2)[rows][copies].astype(np.int64) - 2 * modal * sums[copies] + sample_count * modal * modal
    furthest = np.maximum(modal, MAXIMUM_CODE - modal)
    fewest[copies] = squares / (sample_count * furthest * furthest)
    return fewest


def locus_variance(
    trait: str, arm: str, loci: Sequence[Mapping[str, Any]], chromosomes: I64Array, positions: I64Array, classes: NDArray, second: F64Array,
    carriers: F64Array,
) -> Rows:
    """One model's ``locus_variance.tsv`` lines over its fitted records (their store ``chromosomes``, ``positions``,
    ``classes``, posterior second moments on standardized genotypes ``second``, and expected minor-allele ``carriers``)
    at the panel windows that list ``trait``: a record is in a window when its first base is. Carriers are read as the
    training rows times the fewest its code sums allow (``fewest_carriers``), so a record kept here has at least
    MINIMUM_REPORTED_PARTICIPANTS of them in expectation."""
    total = float(second.sum())
    rare = carriers < MINIMUM_REPORTED_PARTICIPANTS
    lines: Rows = []
    for locus in loci:
        if trait not in locus["traits"]:
            continue
        chromosome, first, last = (int(locus[key]) for key in ("chromosome", "start", "end"))
        window = (chromosomes == chromosome) & (positions >= first) & (positions <= last)
        window_total = float(second[window & ~rare].sum())
        for name in [*sorted(set(classes[window].tolist())), "all"]:
            member = window if name == "all" else window & (classes == name)
            kept = member & ~rare
            variance = float(second[kept].sum()) if kept.any() else np.nan
            lines.append(LOCUS_VARIANCE.row(
                trait, arm, locus["name"], locus["kind"], chromosome, first, last, name, int(kept.sum()), int((member & rare).sum()), variance,
                variance / total if total > 0.0 else "", variance / window_total if window_total > 0.0 else "",
            ))
    return lines


def genetic_variance_decomposition(total: F64Array, structural: F64Array) -> dict[str, float]:
    """The variance of the genetic score g over its rows, split between its ``structural`` part s and the rest r = g - s: Var(g) =
    Var(s) + Var(r) + 2 Cov(s, r), the cross term being the LD between them. The structural share is Cov(s, g) / Var(g); the two
    parts' shares sum to one, and either leaves [0, 1] when the parts are negatively correlated. NaN without variance."""
    small = total - structural
    covariance = np.cov(np.vstack([structural, small]), bias=True)
    total_variance = float(np.var(total))
    return {
        "total_variance": total_variance,
        "structural_variance": float(covariance[0, 0]),
        "small_variance": float(covariance[1, 1]),
        "covariance_term": 2.0 * float(covariance[0, 1]),
        "structural_share": float(covariance[0, 0] + covariance[0, 1]) / total_variance if total_variance > 0.0 else float("nan"),
    }


def genetic_variance_lines(trait: str, folds: I64Array, decomposition: Mapping[str, float]) -> Rows:
    """One trait's rows of GENETIC_VARIANCE from its observed rows' ``folds``. Where a fold has 1 to 20 of them nothing is shown:
    accuracy.tsv leaves out a fold it can read no metric on, so the two counts' difference could be that fold's."""
    count, per_fold = folds.shape[0], np.bincount(folds)
    shown = values_shown(count, None) and not np.any((per_fold > 0) & (per_fold < MINIMUM_REPORTED_PARTICIPANTS))
    text = str(count) if shown else hidden_records(count)
    return [(trait, text, quantity, f"{value:.6g}" if shown else "") for quantity, value in decomposition.items()]


@dataclass(frozen=True, slots=True)
class _StoreRecords:
    """The store's columns the effects step reads for every record: its variant table, each record's class name, length
    and length bin (``length_bins``), row source (ROW_SOURCES) and codes per unit, and the store's sample count."""

    table: VariantTable
    classes: NDArray
    lengths: F64Array
    bins: NDArray
    row_sources: NDArray
    codes_per_unit: F64Array
    sample_count: int

    @classmethod
    def read(cls, store: DosageStore) -> _StoreRecords:
        table = store.variant_table
        lengths = np.asarray(table.annotations["sv_length"], dtype=np.float64)
        # A store without direct rows holds imputed records only.
        row_sources = np.asarray(ROW_SOURCES, dtype=object)[
            np.asarray(table.annotations[ROW_SOURCE], dtype=np.int64) if ROW_SOURCE in table.annotations else np.zeros(lengths.shape[0], dtype=np.int64)
        ]
        return cls(
            table, np.asarray(VARIANT_CLASS_LEGEND, dtype=object)[np.asarray(table.variant_class)], lengths, length_bins(lengths), row_sources,
            np.asarray(table.codes_per_unit, dtype=np.float64), store.n_samples,
        )


HANDOFF = "handoff.json"
"""An arm's handoff in the effects step's partial (``arm_handoff``)."""


def arm_handoff(directory: Path, step_key: str, arm: str) -> Unit:
    """The handoff of one arm's parts (ARM_PARTS) in the effects step's ``directory``, keyed by the
    step and the arm. The arm's run writes it last, once the arm's models, scores and effects are all in their partials, and it
    names them for a run holding the other arm to adopt (``all_of_us.mirror.adopt``): the traits whose models and records are the
    arm's in the fit's partial, and the arm's batch directories in the score step's partial and in this step's."""
    return batch_unit(directory, step_key, handoff=arm)


def _record_effects(records: _StoreRecords, scoring: Any, effects: VariantEffects, binary: bool) -> pd.DataFrame:
    """The per-record table of one model: each fitted record's identity in the store, and its effect with the sign's
    probabilities. ``binary``: the trait is a disease, whose effects are log odds or, from a Gaussian fit, on its status."""
    table, rows = records.table, effects.store_rows
    logistic = scoring.trait_type == TraitType.BINARY
    analytic = isinstance(scoring.posterior_draws, ProductMixtureDraws)
    codes_per_unit = records.codes_per_unit[rows]
    return pd.DataFrame({
        "chromosome": np.asarray(table.chromosome)[rows].astype(np.int64),
        "position": np.asarray(table.position)[rows],
        "id": table.variant_ids(rows),
        "variant_class": records.classes[rows],
        "length": records.lengths[rows],
        "row_source": records.row_sources[rows],
        "mean_value": (np.asarray(scoring.signed_means) + SIGNED_CODE_OFFSET) / codes_per_unit + np.asarray(table.value_origin)[rows],
        "effect": effects.mean,
        "posterior_sd": effects.standard_deviation,
        "likelihood": "bernoulli" if logistic else "gaussian",
        "effect_scale": "log_odds" if logistic else "observed_status" if binary else "trait_units",
        "sign_method": "analytic_represented_mixture" if analytic else "monte_carlo",
        "sign_draw_count": 0 if analytic else scoring.draw_count,
        "sign_probability_resolution": 0.0 if analytic else 1.0 / scoring.draw_count,
        "probability_positive": effects.probability_positive,
        "probability_negative": effects.probability_negative,
    })


def _effects_batch(
    run: Run, directory: Path, step_key: str, cohort: Cohort, loci: Sequence[Mapping[str, Any]], read_records: Callable[[str], _StoreRecords],
    arm: str, trait: int,
) -> Path:
    """The effects step's batch of one arm and trait, made where the partial in ``directory`` does not hold it whole: its
    per-record table and its already formatted summary rows, committed together."""
    trait_name = cohort.trait_names[trait]
    table_name = f"{trait_name}.{arm}.tsv.gz"
    unit = batch_unit(directory, step_key, arm=arm, trait=trait_name)
    if unit.record() is not None:
        return unit.place
    records = read_records(f"the {arm} effects of {trait_name}")
    table = records.table
    with unit.make() as folder:
        fitted = checked_trait_model(run, cohort, arm, trait, fitted_model_directory(run, arm, trait_name))
        require_scorable(fitted)
        scoring = fitted.scoring[list(fitted.model_names).index(cohort.model_names[cohort.all_rows_model(trait)])]
        effects = variant_effects(scoring, records.codes_per_unit, run.budget.host_bytes // 2)
        rows = effects.store_rows
        _record_effects(records, scoring, effects, cohort.trait_types[trait] == TraitType.BINARY).to_csv(
            folder / table_name, sep="\t", index=False, float_format="%.6g",
            # gzip's fastest level: a genome's records are tens of millions of rows per table.
            compression={"method": "gzip", "compresslevel": 1},
        )
        classes, bins = records.classes[rows], records.bins[rows]
        prior = prior_moments(scoring, effects.unit)
        frequency = np.asarray(table.sum_code, dtype=np.float64)[rows] / (2.0 * CODES_PER_DOSAGE * records.sample_count)
        tables = effect_summaries(trait_name, arm, classes, bins, records.lengths[rows], effects, prior, frequency)
        if loci:
            trained = int(cohort.training[:, cohort.all_rows_model(trait)].sum())
            tables[LOCUS_VARIANCE.name] = locus_variance(
                trait_name, arm, loci, np.asarray(table.chromosome)[rows].astype(np.int64), np.asarray(table.position)[rows].astype(np.int64),
                locus_classes(classes, bins), effects.standardized_second_moment, trained * fewest_carriers(table, rows, records.sample_count),
            )
        write_json(folder / "summary.json", {"tables": tables, "prior": prior is not None})
    return unit.place


def _hand_off_effects(run: Run, directory: Path, step_key: str, cohort: Cohort, arm: str, batch: Callable[[str, int], Path]) -> None:
    """Make ``arm``'s effects (``batch``) for the traits its scores hold, and write its handoff (``arm_handoff``)."""
    handoff = arm_handoff(directory, step_key, arm)
    if handoff.record() is not None:
        return
    score_directory, score_key = run.output("score.partial"), run.keys["score"]
    traits = scored_traits(run, cohort, arm)
    shape = (cohort.store_columns.shape[0], len(cohort.model_names))
    recorded = arm_scores(score_directory, score_key, arm, [cohort.trait_names[trait] for trait in traits], shape)
    if recorded.record() is None:
        raise ValueError(f"the score step's partial holds no record of the {arm} scores.")
    plan = json.loads((recorded.place / ARM_SCORES).read_text(encoding="utf-8"))
    made = [batch(arm, trait) for trait in traits if cohort.trait_names[trait] not in plan["invalid_predictions"]]
    scored = [score_batch(score_directory, score_key, cohort, arm, [cohort.trait_names.index(name) for name in names]).place for names in plan["batches"]]
    with handoff.make() as folder:
        write_json(folder / HANDOFF, {
            "arm": arm, "models": list(cohort.trait_names), "score": [recorded.place.name, *(path.name for path in scored)],
            "effects": [path.name for path in made],
        })


def effects_step(run: Run, directory: Path) -> dict[str, Any]:
    """Both arms' all-rows model of each reported trait: a table of every record's effect (``_effects_batch``), which stays in the
    workspace, summaries by class, length and frequency, and the structural records' share of the score's variance. A run with the
    parts of some arms makes theirs, hands them off and stops there (StepPart)."""
    step_key = (directory / KEY_FILE).read_text(encoding="utf-8")
    cohort = read_cohort(run)
    loci = [] if run.config.locus_panel is None else read_locus_panel(run.config.locus_panel)
    stored: list[_StoreRecords] = []

    def read_records(needed: str) -> _StoreRecords:
        store = opened_store(run, needed)
        if not stored:
            stored.append(_StoreRecords.read(store))
        return stored[0]

    def batch(arm: str, trait: int) -> Path:
        return _effects_batch(run, directory, step_key, cohort, loci, read_records, arm, trait)

    if "score" in run.parts:
        arms = tuple(run.fit_arms or ARMS)
        for arm in arms:
            _hand_off_effects(run, directory, step_key, cohort, arm, batch)
        raise StepPart(f"the effects step holds the effects of {list(arms)}; the run that holds every arm joins them.")
    scores = read_scores(run)
    quarantined = run.summary("score")["quarantined"]
    reported = [(trait, trait_name) for trait, trait_name in enumerate(cohort.trait_names) if trait_name not in quarantined]
    summaries: dict[str, Rows] = {
        table.name: [] for table in (
            EFFECTS_BY_CLASS, PRIOR_BY_LENGTH, PRIOR_ENRICHMENT, EFFECT_BY_FREQUENCY, FREQUENCY_ALPHA,
            *(() if run.config.locus_panel is None else (LOCUS_VARIANCE,)), GENETIC_VARIANCE,
        )
    }
    for trait, trait_name in reported:
        observed = np.flatnonzero(np.isfinite(cohort.targets[:, trait]))
        decomposition = genetic_variance_decomposition(
            scores.genetic_mean[ARMS.index("with_sv"), observed, cohort.all_rows_model(trait)], scores.structural_genetic[observed, trait]
        )
        summaries[GENETIC_VARIANCE.name].extend(genetic_variance_lines(trait_name, cohort.folds[observed], decomposition))
    priors = 0
    for arm in ARMS:
        for trait, trait_name in reported:
            table_name = f"{trait_name}.{arm}.tsv.gz"
            saved = batch(arm, trait)
            record = json.loads((saved / "summary.json").read_text(encoding="utf-8"))
            for name, lines in record["tables"].items():
                summaries[name].extend(lines)
            priors += bool(record["prior"])
            output = directory / table_name
            output.unlink(missing_ok=True)
            os.link(saved / table_name, output)
    return {
        **write_tables(directory, summaries),
        "variant_tables": f"{len(ARMS) * len(reported)} per-record effect tables, kept in the workspace",
        "prior": f"the learned prior read from {priors} of {len(ARMS) * len(reported)} models' draw laws (the full-data fit's mean-field law holds it; a dense law has none)",
    }


CONFIDENCE_LEVEL = 0.95
"""The two-sided level of every interval the partial r^2 tables and the prior summaries give."""
