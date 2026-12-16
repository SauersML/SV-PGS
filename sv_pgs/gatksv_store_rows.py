"""The rows a GATK-SV call set adds to the dosage store next to the imputed source.

Per chromosome, from the kept GATK-SV records aligned to the store's samples
(``GatksvBlock.aligned_to_store_samples``) and the imputed source's SV records
with their store codes:

1. Every GATK-SV record that some store sample is called at becomes a row of its
   own. A record no store sample has a call for carries nothing and is dropped
   (listed).
2. Candidate pairs with the imputed records come from ``sv_fusion.candidate_pairs``
   on the records' SVTYPEs, so only bi-allelic DEL, DUP, INS and CPX records pair;
   a copy-number record never does. A pair's evidence is the Fisher z of the
   correlation of the imputed DS with the call over the called samples, given
   their ancestry groups. Pairs with z >= ``sv_fusion.MINIMUM_PAIRING_Z`` are
   resolved one to one in order of decreasing z (``one_to_one``); the two stay
   columns of their own.
3. Each no-call is filled with E[B | what is known of the person], the best linear prediction of the call from their
   ancestry group and, where the record has a candidate imputed record that varies with it, that record's DS (the
   candidate with the largest Fisher z): m_g + s (DS - a_g), with m_g and a_g the means of the call and the DS over
   the group's called samples and s the pooled within-group slope. A call set may cover a small part of the store, so
   the fills are most of a row. Filled with the whole store's mean instead, a record whose frequency differs between
   groups tells its called people from the others within each group: the column then measures call-set membership.
4. Each row's reported r^2, the measurement model's no-truth reliability for a direct call: the squared correlation
   within groups of the row D with the genotype G. Two kinds of error lower it.
   - A call's own: 0 for a hard-call ALT count, the call set's own claim of exactness, and e_i = 10^(-Q_i / 10) for a
     copy number of phred quality Q_i (CNQ, or RD_GQ where RD_CN gave it), a miscall moving it by about one copy.
     GATK-SV calls a copy number from the read depth at fixed cutoffs, whatever its frequency, so the error does not
     depend on G: it is part of Var(D) and not of Cov(D, G).
   - A fill's: a fill is a conditional mean, so its error is part of Var(G) and not of D. Its variance is that of the
     calls about their group's prediction less the mean e_i. The calls' variance is
     s^2 + t^2 / (t^2 + V_g) (u_g - s^2): the variance u_g of the group's n_g called samples counts beside the one pooled
     over the groups, s^2, by how well it is known, with V_g = (m_4 - s^4) / n_g its sampling variance (m_4 the pooled
     fourth moment of the departures) and t^2 the variance between the groups' true ones, the u_g's less the mean V_g.
     So a few called people who agree do not make the others of their group known. The error of m_g itself moves all of
     a group's fills alike, so it is no part of the variance within the group.
   With S the row's sum of squares about its group means, E the sum of the calls' e_i and F that of the fills' error
   variances, n Cov(D, G) = S - E and n Var(G) = S - E + F, so r^2 = (S - E)^2 / (S (S - E + F)): S / (S + F) for hard
   calls, and 1 - E / S for a copy number without a no-call. That is too low where the depth is noisy, as e_i, the tail
   of the next state against the called one's, exceeds the chance of a miscall.
   A row takes 0, which the model turns into a -inf offset, where each group's called samples share one value, where
   copy numbers vary by no more than their errors, or where a called copy number has no quality.
   ``reliability_sources`` names the rule (RELIABILITY_SOURCES).
5. The check on item 4, for a row with a paired imputed record. The called samples show that record's squared
   correlation b with the call, which item 4 takes as the genotype. A filled row of r^2 a then correlates with it within
   sqrt(a b) +- sqrt((1 - a)(1 - b)): the three correlations of the row, the record and the genotype must form a
   correlation matrix. A row that reports more than its fills leave it lies outside (``conflict_z``). A row without a
   no-call is its own calls and cannot, so an r^2 that overstates the calls themselves passes unseen.

Fill statistics run over every store sample. They use genotypes and ancestry only, never a phenotype.
Codes follow the store encoding: an ALT count x is round(127 x), and a copy-number row's copy
number c is round(c k) with k = floor(254 / its maximum called copy number), its
value c - its modal called copy number (``copy_number``); each row carries its
``codes_per_unit`` and ``value_origin``. A predicted call outside the stored range
is clipped to it, and every entry whose code the clip changed is counted.

A chromosome's records can be read in blocks (``gatksv_block_rows``): each block's
rows and its candidate pairs' evidence need only the imputed records it pairs
with, and the pairs of every block are resolved one to one together
(``one_to_one``), so no imputed record pairs twice across blocks.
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
"""Which rule gave a row's reported r^2 (``GatksvRows.reliability_sources`` indexes it; module docstring, item 4)."""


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
    """Every candidate pair of an imputed record and a GATK-SV record (an index into its block), with the Fisher z of
    the within-group correlation of the imputed DS with the call over the record's called samples (0 where undefined),
    the within-group least-squares slope of the call on the DS there (NaN where undefined), and the ``conflict_z`` of the
    filled row's reported r^2 (0 where the pair has no slope)."""

    imputed_records: I64Array
    gatksv_records: I64Array
    pairing_z: F64Array
    slopes: F64Array
    conflicts: F64Array


@dataclass(frozen=True, slots=True)
class GatksvRows:
    """The GATK-SV records that stay rows of their own, every no-call filled.

    ``filled_from_imputed[r]`` says the no-calls of row ``r`` were predicted
    from a paired imputed DS. ``lengths`` are the records' SV lengths (|SVLEN|
    or END span, NaN where unknown), which a symbolic record's REF/ALT do not carry, for the
    store's length annotation. A row's value is ``codes / codes_per_unit +
    value_origin``. ``reported_reliability`` is each row's no-truth r^2 and
    ``reliability_sources`` the rule that gave it (RELIABILITY_SOURCES).
    ``unobserved_records`` are the block records no store sample has a call
    for, dropped.
    """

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
    """The block's records on ``sv_fusion``'s coordinates.

    VCF POS is the padding base before a symbolic SV, so the first affected
    base is POS + 1; END is the last affected base, so the exclusive end is
    END + 1. An insertion is the point after its anchor.
    """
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
    """How far a paired record's correlation with the ``filled`` row lies outside what the row's reported r^2 allows,
    given its correlation with the calls (module docstring, item 5), in standard errors: at most 1 / sqrt(n) for a
    correlation over n samples."""
    centre, spread = called * np.sqrt(reliability), np.sqrt((1.0 - reliability) * max(1.0 - called * called, 0.0))
    return float(max(abs(filled - centre) - spread, 0.0) * np.sqrt(called_count))


def pairing_evidence(gatksv: GatksvBlock, imputed: ImputedSvRecords, sample_groups: I64Array) -> PairEvidence:
    """The candidate pairs (``sv_fusion.candidate_pairs``) of the block's records with the imputed records, each with
    its evidence over the GATK-SV record's called samples."""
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
    """One record's values with every no-call filled, and the row's r^2 (module docstring, items 3 and 4).

    ``errors`` are the called samples' miscall variances, and ``codes`` and ``slope`` the paired imputed record's
    codes with the slope of the call on them, or None."""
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
    """Every called record of one block of GATK-SV records as a row, each no-call filled, and every candidate pair's
    evidence, unresolved (``one_to_one`` resolves a chromosome's pairs together).

    ``gatksv`` holds the block's records aligned to the store's samples, ``imputed`` the imputed SV records of
    the same chromosome it may pair with, and ``sample_groups`` each store sample's ancestry group.
    """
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
