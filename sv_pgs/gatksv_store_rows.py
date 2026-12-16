"""The rows a GATK-SV call set adds to the dosage store next to the imputed source.

Every record that some store sample is called at becomes a row of its own; the others are listed and dropped. Its no-calls
are filled with what is best predicted from the person's ancestry group and, where an imputed record may be the same SV
(``pairing_evidence``), from that record's DS (``_filled_row``). The two records stay columns of their own. No phenotype is
used.

Codes follow the store encoding: an ALT count x is round(127 x), and a copy number c is round(c k) with
k = floor(254 / the row's largest called copy number), its value c less the modal called copy number (``copy_number``).
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from sv_pgs._typing import BoolArray, F64Array, I64Array, U8Array
from sv_pgs.copy_number import copy_number_codes_per_unit, modal_copy_numbers
from sv_pgs.dosage_store import CODES_PER_DOSAGE
from sv_pgs.gatksv_source import MISSING_QUALITY, GatksvBlock
from sv_pgs.sv_fusion import MINIMUM_CALIBRATION_SAMPLES, MINIMUM_PAIRING_Z, SvSites, _fisher_z, candidate_pairs

MAXIMUM_ALLELE_COUNT = 2
PHRED_SCALE = 10.0
"""A phred quality is Q = -10 log10 P(miscall)."""
RELIABILITY_SOURCES = ("hard_call", "copy_number_quality", "no_called_variation", "errors_exceed_variation", "no_quality")
"""Which rule gave a row's reported r^2 (``GatksvRows.reliability_sources`` indexes it). The last three give 0, which the
model turns into a -inf offset."""


@dataclass(frozen=True, slots=True)
class ImputedSvRecords:
    """The imputed source's SV records of one chromosome with their store codes [records, samples] (DS = code / 127)."""

    sites: SvSites
    codes: U8Array

    def __post_init__(self) -> None:
        if not self.sites.duplications_are_insertions:
            raise ValueError("the imputed source is sequence-resolved: its DUP records are inserted copies.")
        record_count = self.sites.starts.shape[0]
        if self.codes.dtype != np.uint8 or self.codes.ndim != 2 or self.codes.shape[0] != record_count:
            raise ValueError("ImputedSvRecords.codes must be uint8 [records, samples], one row per site.")


@dataclass(frozen=True, slots=True)
class PairEvidence:
    """Every candidate pair of an imputed record and a GATK-SV record (an index into its block). Over the called samples and
    within ancestry groups: the Fisher z of the DS's correlation with the call (0 where undefined) and the call's
    least-squares slope on the DS (NaN where undefined). ``conflicts`` is each pair's ``conflict_z``, 0 without a slope."""

    imputed_records: I64Array
    gatksv_records: I64Array
    pairing_z: F64Array
    slopes: F64Array
    conflicts: F64Array


@dataclass(frozen=True, slots=True)
class GatksvRows:
    """The rows, every no-call filled; a row's value is ``codes / codes_per_unit + value_origin``.

    ``lengths`` are the SV lengths (|SVLEN| or END span, NaN where unknown), ``filled_from_imputed`` says which rows' fills used
    a paired imputed DS, ``clipped_counts`` how many entries' codes the stored range changed, and ``unobserved_records`` which
    of the block's records no store sample has a call for."""

    gatksv_records: I64Array
    lengths: F64Array
    codes: U8Array
    codes_per_unit: U8Array
    value_origin: I64Array
    filled_from_imputed: BoolArray
    clipped_counts: I64Array
    unobserved_records: I64Array
    reported_reliability: F64Array
    reliability_sources: U8Array


def gatksv_sites(block: GatksvBlock) -> SvSites:
    """The block's records on ``sv_fusion``'s coordinates. VCF POS is the base before a symbolic SV and END its last affected
    base, so the first affected base is POS + 1 and the exclusive end END + 1. An insertion is the point after its anchor."""
    kinds = np.asarray(block.svtypes)
    starts = block.positions + 1
    ends = np.where(kinds == "INS", starts + 1, np.maximum(block.ends + 1, starts + 1))
    return SvSites(
        chromosomes=np.asarray(block.chromosomes),
        starts=starts,
        ends=ends,
        # No size agrees with an unknown one, so such a record pairs with none.
        sizes=np.maximum(np.rint(np.nan_to_num(block.lengths, nan=np.inf)), 1.0),
        kinds=kinds,
        duplications_are_insertions=False,
    )


def _clipped_codes(values: F64Array, maximum_value: float, codes_per_unit: int) -> tuple[U8Array, int]:
    """Codes of ``values`` clipped to [0, maximum_value], and how many entries the clip changed."""
    codes = np.floor(np.clip(values, 0.0, maximum_value) * codes_per_unit + 0.5).astype(np.uint8)
    # Only a value past half a code outside the range stores a different code.
    half_code = 0.5 / codes_per_unit
    return codes, int(np.count_nonzero((values < -half_code) | (values >= maximum_value + half_code)))


def _copy_number_codes(values: F64Array, calls: U8Array, observed: BoolArray) -> tuple[U8Array, int, int, int]:
    """A copy-number row's codes, clip count, codes per copy and value origin (minus its modal copy number)."""
    maximum = int(calls[observed].max())
    codes_per_unit = int(copy_number_codes_per_unit(np.array([maximum]))[0])
    codes, clipped = _clipped_codes(values, float(maximum), codes_per_unit)
    return codes, clipped, codes_per_unit, -int(modal_copy_numbers(calls[None], observed[None])[0])


def _group_means(values: F64Array, groups: I64Array, group_count: int) -> F64Array:
    """Each group's mean of ``values``, the mean of all of them for a group without any."""
    counts = np.bincount(groups, minlength=group_count)
    sums = np.bincount(groups, weights=values, minlength=group_count)
    return np.where(counts > 0, sums / np.maximum(counts, 1), values.mean())


def _within_groups(dosage: F64Array, values: F64Array, groups: I64Array, group_count: int) -> tuple[float, float]:
    """(Correlation of ``values`` and ``dosage`` within groups, their least-squares slope on it there); (0, NaN) where
    either is constant within every group, exactly so in integer codes and calls."""
    dosage = dosage - _group_means(dosage, groups, group_count)[groups]
    values = values - _group_means(values, groups, group_count)[groups]
    dosage_energy, value_energy = float(dosage @ dosage), float(values @ values)
    if dosage_energy == 0.0 or value_energy == 0.0:
        return 0.0, float("nan")
    cross = float(dosage @ values)
    return cross / np.sqrt(dosage_energy * value_energy), cross / dosage_energy


def conflict_z(filled: float, called: float, reliability: float, called_count: int) -> float:
    """How far a paired record's correlation with the ``filled`` row lies outside what the row's reported r^2 allows, in units
    of 1 / sqrt(``called_count``), the most its standard error can be.

    With b the record's correlation with the calls, taken as the genotype, and a the row's r^2, the three correlations form a
    correlation matrix only where the filled one is within sqrt((1 - a)(1 - b^2)) of b sqrt(a). A row without a no-call is
    its own calls, so an r^2 that overstates the calls themselves passes unseen."""
    centre, spread = called * np.sqrt(reliability), np.sqrt((1.0 - reliability) * max(1.0 - called * called, 0.0))
    return float(max(abs(filled - centre) - spread, 0.0) * np.sqrt(called_count))


def pairing_evidence(gatksv: GatksvBlock, imputed: ImputedSvRecords, sample_groups: I64Array) -> PairEvidence:
    """The candidate pairs (``sv_fusion.candidate_pairs``) of the block's records with the imputed records, each with
    its evidence over the GATK-SV record's called samples. Only bi-allelic DEL, DUP, INS and CPX records pair, never a
    copy-number record."""
    if imputed.codes.shape[1] != gatksv.values.shape[1] or sample_groups.shape != gatksv.values.shape[1:]:
        raise ValueError("the GATK-SV block, the imputed codes and the ancestry groups need the store's samples.")
    pairs = candidate_pairs(imputed.sites, gatksv_sites(gatksv))
    group_count = int(sample_groups.max(initial=0)) + 1
    evidence = []
    for first, second in zip(pairs.first_rows.tolist(), pairs.second_rows.tolist()):
        called = ~gatksv.no_call[second]
        correlation, slope = _within_groups(
            imputed.codes[first, called].astype(np.float64), gatksv.values[second, called].astype(np.float64), sample_groups[called], group_count
        )
        # Each group's mean but the first costs the correlation one degree of freedom.
        count = np.count_nonzero(called) - np.unique(sample_groups[called]).shape[0] + 1
        evidence.append((_fisher_z(correlation, count), slope) if count >= MINIMUM_CALIBRATION_SAMPLES else (0.0, float("nan")))
    return PairEvidence(
        imputed_records=pairs.first_rows.astype(np.int64),
        gatksv_records=pairs.second_rows.astype(np.int64),
        pairing_z=np.array([z for z, _slope in evidence], dtype=np.float64),
        slopes=np.array([slope for _z, slope in evidence], dtype=np.float64),
        conflicts=np.zeros(len(evidence), dtype=np.float64),
    )


def _filled_row(
    calls: F64Array, called: BoolArray, errors: F64Array, groups: I64Array, group_count: int, codes: U8Array | None, slope: float
) -> tuple[F64Array, float]:
    """One record's values with every no-call filled, and the row's reported r^2.

    **The fill** is the best linear prediction of the call, m_g + slope (DS - a_g), with m_g and a_g the means of the call and
    of the paired imputed record's DS (``codes``, or None) over the called samples of the person's ancestry group g. Fills can
    be most of a row. With the whole store's mean instead, a record whose frequency differs between groups would tell the
    called people from the others within each group.

    **r^2** is the squared correlation of the row D with the genotype G within groups. A call's own error, of variance e_i
    (``errors``), is part of Var(D) and not of Cov(D, G). A fill is a conditional mean, so its error is part of Var(G) and not
    of D. With S the row's sum of squares about its group means, E the sum of the e_i and F that of the fills' error
    variances, n Cov(D, G) = S - E and n Var(G) = S - E + F:

        r^2 = (S - E)^2 / (S (S - E + F)), and 0 where S <= E.

    For a copy number that is too low where the depth is noisy: e_i, the next state's tail against the called one's, exceeds
    the chance of a miscall.

    A fill's error variance is that of the calls about their group's prediction less the mean e_i. The calls' is
    s^2 + t^2 / (t^2 + V_g) (u_g - s^2): the variance u_g of the group's n_g called samples counts beside the pooled one s^2
    by how well it is known, V_g = (m_4 - s^4) / n_g being its sampling variance (m_4 the departures' pooled fourth moment)
    and t^2 the variance between the groups' true ones. So a few called people who agree do not make the rest of their group
    known. The error of m_g moves a group's fills alike and is no part of the variance within it."""
    called_groups = groups[called]
    counts = np.bincount(called_groups, minlength=group_count)
    prediction = _group_means(calls[called], called_groups, group_count)[groups]
    if codes is not None:
        prediction += slope * (codes - _group_means(codes[called].astype(np.float64), called_groups, group_count)[groups])
    values = np.where(called, calls, prediction)
    departures = (calls[called] - prediction[called]) ** 2
    squares = np.bincount(called_groups, weights=departures, minlength=group_count)
    # The mean of equal calls is exact, so squares of 0 without a paired record are calls constant in every group.
    if codes is None and not squares.any():
        return values, 0.0
    centred = values - _group_means(values, groups, group_count)[groups]
    signal = float(centred @ centred)
    # Each group's mean costs one degree of freedom, and so does the slope.
    pooled = squares.sum() / (counts.sum() - np.count_nonzero(counts) - (codes is not None))
    known = counts > 1
    own = squares[known] / (counts[known] - 1)
    noise = max(float(np.mean(departures**2)) - pooled**2, 0.0) / counts[known]
    between = max(float(np.var(own, ddof=1) - noise.mean()), 0.0) if own.shape[0] > 1 else 0.0
    variances = np.full(group_count, pooled)
    variances[known] += np.divide(between, between + noise, out=np.zeros_like(noise), where=between + noise > 0.0) * (own - pooled)
    unexplained = float(np.maximum(variances[groups[~called]] - errors.mean(), 0.0).sum())
    shared = signal - float(errors.sum())
    return values, shared**2 / (signal * (shared + unexplained)) if shared > 0.0 else 0.0


def gatksv_block_rows(gatksv: GatksvBlock, imputed: ImputedSvRecords, sample_groups: I64Array) -> tuple[GatksvRows, PairEvidence]:
    """The rows of one block of records, aligned to the store's samples, and every candidate pair's evidence.

    ``imputed`` holds the imputed SV records of the chromosome that the block may pair with, and ``sample_groups`` each store
    sample's ancestry group. ``one_to_one`` resolves the pairs of all blocks together, so no imputed record pairs twice."""
    sample_count = gatksv.values.shape[1]
    group_count = int(sample_groups.max(initial=0)) + 1
    evidence = pairing_evidence(gatksv, imputed, sample_groups)
    observed = ~gatksv.no_call
    observed_counts = observed.sum(axis=1)
    kept_records = np.flatnonzero(observed_counts > 0)

    # The candidate with a defined slope and the largest Fisher z of each GATK-SV record fills its no-calls.
    strongest_pair: dict[int, int] = {}
    for pair in np.flatnonzero(np.isfinite(evidence.slopes)).tolist():
        record = int(evidence.gatksv_records[pair])
        if record not in strongest_pair or evidence.pairing_z[pair] > evidence.pairing_z[strongest_pair[record]]:
            strongest_pair[record] = pair
    row_count = kept_records.shape[0]
    row_codes = np.empty((row_count, sample_count), dtype=np.uint8)
    row_clipped = np.zeros(row_count, dtype=np.int64)
    row_codes_per_unit = np.full(row_count, CODES_PER_DOSAGE, dtype=np.uint8)
    row_origins = np.zeros(row_count, dtype=np.int64)
    reliability = np.zeros(row_count, dtype=np.float64)
    sources = np.zeros(row_count, dtype=np.uint8)
    for row, record in enumerate(kept_records.tolist()):
        called = observed[record]
        calls = gatksv.values[record].astype(np.float64)
        copy_number = bool(gatksv.is_copy_number[record])
        quality = gatksv.quality[record, called]
        # A miscall moves a copy number by about one copy. GATK-SV calls it from the depth at fixed cutoffs, whatever its
        # frequency, so the error does not depend on G. An ALT count is taken as exact, which is the call set's own claim.
        errors = np.power(PHRED_SCALE, -quality.astype(np.float64) / PHRED_SCALE) if copy_number else np.zeros(quality.shape[0])
        pair = strongest_pair.get(record)
        values, reliability[row] = _filled_row(
            calls, called, errors, sample_groups, group_count,
            None if pair is None else imputed.codes[evidence.imputed_records[pair]], 0.0 if pair is None else float(evidence.slopes[pair]),
        )
        for candidate in np.flatnonzero((evidence.gatksv_records == record) & np.isfinite(evidence.slopes)).tolist():
            dosage = imputed.codes[evidence.imputed_records[candidate]].astype(np.float64)
            filled_correlation, _slope = _within_groups(dosage, values, sample_groups, group_count)
            called_correlation, _slope = _within_groups(dosage[called], calls[called], sample_groups[called], group_count)
            evidence.conflicts[candidate] = conflict_z(filled_correlation, called_correlation, reliability[row], int(observed_counts[record]))
        source = "copy_number_quality" if copy_number else "hard_call"
        if reliability[row] == 0.0:
            constant = np.array_equal(calls[called], _group_means(calls[called], sample_groups[called], group_count)[sample_groups[called]])
            source = "no_called_variation" if constant or not copy_number else "errors_exceed_variation"
        elif copy_number and np.any(quality == MISSING_QUALITY):
            source, reliability[row] = "no_quality", 0.0
        sources[row] = RELIABILITY_SOURCES.index(source)
        if copy_number:
            row_codes[row], row_clipped[row], row_codes_per_unit[row], row_origins[row] = _copy_number_codes(
                values, gatksv.values[record], called
            )
        else:
            row_codes[row], row_clipped[row] = _clipped_codes(values, float(MAXIMUM_ALLELE_COUNT), CODES_PER_DOSAGE)
    rows = GatksvRows(
        gatksv_records=kept_records.astype(np.int64),
        lengths=gatksv.lengths[kept_records],
        codes=row_codes,
        codes_per_unit=row_codes_per_unit,
        value_origin=row_origins,
        filled_from_imputed=np.array([record in strongest_pair for record in kept_records.tolist()], dtype=bool),
        clipped_counts=row_clipped,
        unobserved_records=np.flatnonzero(observed_counts == 0).astype(np.int64),
        reported_reliability=reliability,
        reliability_sources=sources,
    )
    return rows, evidence


def one_to_one(evidence: PairEvidence) -> I64Array:
    """The pairs with z >= MINIMUM_PAIRING_Z, resolved one to one in order of decreasing z (a weaker candidate of a
    record already paired stays a separate column), as positions into ``evidence`` in ascending order."""
    accepted = sorted(np.flatnonzero(evidence.pairing_z >= MINIMUM_PAIRING_Z).tolist(), key=lambda pair: -evidence.pairing_z[pair])
    taken_first: set[int] = set()
    taken_second: set[int] = set()
    chosen: list[int] = []
    for pair in accepted:
        first, second = int(evidence.imputed_records[pair]), int(evidence.gatksv_records[pair])
        if first in taken_first or second in taken_second:
            continue
        taken_first.add(first)
        taken_second.add(second)
        chosen.append(pair)
    return np.array(sorted(chosen), dtype=np.int64)
