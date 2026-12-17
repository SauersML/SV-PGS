"""GATK-SV store rows: every called record a row, no-call fills, copy-number codes, pairs, dropped records."""
from __future__ import annotations

import dataclasses

import numpy as np
import pytest
from scipy.stats import norm

from sv_pgs._typing import F64Array, I64Array
from sv_pgs.config import VariantClass
from sv_pgs.dosage_store import CODES_PER_DOSAGE
from sv_pgs.gatksv_source import GatksvBlock, MISSING_QUALITY
from sv_pgs.gatksv_store_rows import (
    GatksvRows,
    ImputedSvRecords,
    PairEvidence,
    RELIABILITY_SOURCES,
    _filled_row,
    conflict_z,
    gatksv_block_rows,
    gatksv_sites,
    one_to_one,
)
from sv_pgs.sv_pairs import MINIMUM_PAIRING_Z, SvSites, candidate_pairs

_SAMPLE_COUNT = 20_000
_ONE_GROUP = np.zeros(_SAMPLE_COUNT, dtype=np.int64)


@dataclasses.dataclass(frozen=True, slots=True)
class Pairs:
    """One-to-one pairs of an imputed record and a GATK-SV row (an index into ``GatksvRows``) of one event."""

    imputed_records: I64Array
    gatksv_rows: I64Array
    pairing_z: F64Array


def gatksv_store_rows(gatksv: GatksvBlock, imputed: ImputedSvRecords, groups: I64Array = _ONE_GROUP) -> tuple[GatksvRows, Pairs]:
    """A whole chromosome as one block: its rows and its pairs resolved one to one, each pair's GATK-SV record as its
    row. The direct_sv step reads blocks and resolves their pairs together (``all_of_us.direct_sv``); this is the
    one-block reference its blocks are checked against."""
    rows, evidence = gatksv_block_rows(gatksv, imputed, groups)
    row_of_record = np.full(gatksv.record_count, -1, dtype=np.int64)
    row_of_record[rows.gatksv_records] = np.arange(rows.gatksv_records.shape[0])
    chosen = one_to_one(evidence)
    pairs = Pairs(
        imputed_records=evidence.imputed_records[chosen],
        gatksv_rows=row_of_record[evidence.gatksv_records[chosen]],
        pairing_z=evidence.pairing_z[chosen],
    )
    return rows, pairs


def _draw_and_calls(
    generator: np.random.Generator, frequency: float, accuracy: float, miss_rate: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Genotype, a draw-like imputed DS (each haplotype right with probability ``accuracy``,
    else a fresh draw from the frequency) and hard calls that miss alleles."""
    haplotypes = generator.random((_SAMPLE_COUNT, 2)) < frequency
    informed = generator.random(haplotypes.shape) < accuracy
    dosage = np.where(informed, haplotypes, generator.random(haplotypes.shape) < frequency).sum(axis=1)
    calls = (haplotypes & (generator.random(haplotypes.shape) > miss_rate)).sum(axis=1)
    return haplotypes.sum(axis=1), dosage.astype(np.float64), calls


def _codes(values: np.ndarray, codes_per_unit: int) -> np.ndarray:
    return np.floor(values * codes_per_unit + 0.5).astype(np.uint8)


def _scenario() -> tuple[GatksvBlock, ImputedSvRecords, dict[str, np.ndarray]]:
    generator = np.random.default_rng(17)
    no_call = generator.random((5, _SAMPLE_COUNT)) < 0.1
    no_call[4] = True
    # Record 0: a DEL both sources carry.
    genotype, dosage, calls = _draw_and_calls(generator, 0.15, 0.8, 0.15)
    # Record 1: an INS at the same place in both sources, but unrelated genotypes.
    _, unrelated_dosage, _ = _draw_and_calls(generator, 0.2, 0.8, 0.1)
    _, _, unrelated_calls = _draw_and_calls(generator, 0.2, 0.8, 0.1)
    # Record 2: a DEL that pairs strongly, but whose predicted reliability is
    # far below what the pair's correlation needs, so the calibration rejects it.
    _, sharp_dosage, accurate_calls = _draw_and_calls(generator, 0.2, 0.9, 0.05)
    copy_numbers = generator.choice([1, 2, 3], size=_SAMPLE_COUNT, p=[0.1, 0.7, 0.2])
    values = np.stack([calls, unrelated_calls, accurate_calls, copy_numbers, np.zeros(_SAMPLE_COUNT)])
    values = np.where(no_call, 0, values).astype(np.uint8)
    gatksv = GatksvBlock(
        chromosomes=("chr1",) * 5,
        positions=np.array([10_000, 30_000, 50_000, 10_000, 70_000], dtype=np.int64),
        ends=np.array([12_000, 30_001, 51_000, 12_000, 72_000], dtype=np.int64),
        lengths=np.array([2_000.0, 800.0, 1_000.0, 2_000.0, 2_000.0]),
        variant_ids=("gatksv_del", "gatksv_ins", "gatksv_del_contradicted", "gatksv_cnv", "gatksv_dup_uncalled"),
        refs=("N",) * 5,
        alts=("<DEL>", "<INS>", "<DEL>", "<CN=1>,<CN=3>", "<DUP>"),
        svtypes=("DEL", "INS", "DEL", "CNV", "DUP"),
        variant_classes=(
            VariantClass.DELETION,
            VariantClass.INSERTION_MEI,
            VariantClass.DELETION,
            VariantClass.COPY_NUMBER,
            VariantClass.DUPLICATION,
        ),
        is_copy_number=np.array([False, False, False, True, False]),
        values=values,
        no_call=no_call,
        # Phred 20 on every copy number: a miscall probability of 1% per called sample.
        quality=np.where(np.arange(5)[:, None] == 3, 20, MISSING_QUALITY).repeat(_SAMPLE_COUNT, axis=1).astype(np.uint16),
    )
    imputed = ImputedSvRecords(
        sites=SvSites(
            chromosomes=np.array(["chr1", "chr1", "chr1"]),
            starts=np.array([10_001, 30_001, 50_001], dtype=np.int64),
            ends=np.array([12_001, 30_002, 51_001], dtype=np.int64),
            sizes=np.array([2_000, 800, 1_000], dtype=np.int64),
            kinds=np.array(["DEL", "INS", "DEL"]),
            duplications_are_insertions=True,
        ),
        codes=_codes(np.stack([dosage, unrelated_dosage, sharp_dosage]), CODES_PER_DOSAGE),
    )
    return gatksv, imputed, {"genotype": genotype}



@pytest.mark.parametrize("imputed_size", [1, 800])
def test_an_insertion_of_unknown_length_pairs_with_no_record(imputed_size: int) -> None:
    gatksv, imputed, _truth = _scenario()
    sites = dataclasses.replace(imputed.sites, sizes=np.array([2_000, imputed_size, 1_000], dtype=np.int64))
    for length, pairs in ((float(imputed_size), True), (np.nan, False)):
        block = dataclasses.replace(gatksv, lengths=np.array([2_000.0, length, 1_000.0, 2_000.0, 2_000.0]))
        assert (1 in candidate_pairs(sites, gatksv_sites(block)).second_rows) == pairs


def test_gatksv_sites_use_the_first_affected_base_and_an_exclusive_end() -> None:
    gatksv, _, _ = _scenario()

    sites = gatksv_sites(gatksv)

    assert sites.starts.tolist() == [10_001, 30_001, 50_001, 10_001, 70_001]
    assert sites.ends.tolist() == [12_001, 30_002, 51_001, 12_001, 72_001]
    assert sites.sizes.tolist() == [2_000, 800, 1_000, 2_000, 2_000]
    assert not sites.duplications_are_insertions


def _best_linear_prediction(gatksv: GatksvBlock, imputed: ImputedSvRecords, record: int, imputed_record: int) -> np.ndarray:
    dosage = imputed.codes[imputed_record] / CODES_PER_DOSAGE
    called = ~gatksv.no_call[record]
    covariance = np.cov(dosage[called], gatksv.values[record][called].astype(np.float64), bias=True)
    slope = covariance[0, 1] / covariance[0, 0]
    return gatksv.values[record][called].mean() + slope * (dosage - dosage[called].mean())


def test_every_called_record_is_a_row_with_its_no_calls_filled() -> None:
    gatksv, imputed, truth = _scenario()
    observed = ~gatksv.no_call

    rows, pairs = gatksv_store_rows(gatksv, imputed)

    # The two DELs pair strongly with their imputed records; the unrelated INS does not.
    assert pairs.imputed_records.tolist() == [0, 2] and pairs.gatksv_rows.tolist() == [0, 2]
    assert np.all(pairs.pairing_z >= MINIMUM_PAIRING_Z)
    # Every called record stays a row, the all-no-call DUP is dropped.
    assert rows.gatksv_records.tolist() == [0, 1, 2, 3]
    assert rows.unobserved_records.tolist() == [4]
    np.testing.assert_array_equal(rows.lengths, gatksv.lengths[[0, 1, 2, 3]])
    assert rows.filled_from_imputed.tolist() == [True, True, True, False]
    # Observed calls are stored exactly: 127 per allele, and floor(254 / 3) = 84 per copy for
    # the copy-number record, whose calls reach 3 copies and whose modal call is 2.
    for record in (0, 1, 2):
        np.testing.assert_array_equal(rows.codes[record][observed[record]], gatksv.values[record][observed[record]] * 127)
    assert gatksv.values[3][observed[3]].max() == 3
    assert rows.codes_per_unit.tolist() == [127, 127, 127, 84]
    assert rows.value_origin.tolist() == [0, 0, 0, -2]
    np.testing.assert_array_equal(rows.codes[3][observed[3]], gatksv.values[3][observed[3]].astype(np.int64) * 84)
    # No-calls take E[B | DS] from the paired imputed DS, or the observed mean for a copy number.
    for record in (0, 1, 2):
        expected = np.floor(np.clip(_best_linear_prediction(gatksv, imputed, record, record), 0.0, 2.0) * 127 + 0.5).astype(np.uint8)
        np.testing.assert_array_equal(rows.codes[record][gatksv.no_call[record]], expected[gatksv.no_call[record]])
    copy_number_mean = gatksv.values[3][observed[3]].mean()
    assert set(rows.codes[3][gatksv.no_call[3]].tolist()) == {int(np.floor(copy_number_mean * 84 + 0.5))}
    half_code = 0.5 / 127
    for record in (0, 1, 2):
        predicted = _best_linear_prediction(gatksv, imputed, record, record)[gatksv.no_call[record]]
        assert rows.clipped_counts[record] == int(np.count_nonzero((predicted < -half_code) | (predicted >= 2 + half_code)))
    assert rows.clipped_counts[3] == 0
    assert truth["genotype"].shape == (gatksv.values.shape[1],)


def test_store_rows_need_the_store_samples() -> None:
    gatksv, imputed, _ = _scenario()
    narrow = ImputedSvRecords(sites=imputed.sites, codes=imputed.codes[:, :-1])
    with pytest.raises(ValueError, match="store's samples"):
        gatksv_store_rows(gatksv, narrow)


def test_a_row_without_a_reliability_reports_zero() -> None:
    gatksv, imputed, _ = _scenario()
    rows, _ = gatksv_store_rows(gatksv, imputed)
    assert [RELIABILITY_SOURCES[source] for source in rows.reliability_sources] == ["hard_call"] * 3 + ["copy_number_quality"]
    called = ~gatksv.no_call[3]
    # A copy number whose called samples share one value has nothing but its fills.
    flat = gatksv.values.copy()
    flat[3] = np.where(called, 2, 0)
    rows, _ = gatksv_store_rows(dataclasses.replace(gatksv, values=flat), imputed)
    assert rows.reported_reliability[3] == 0.0 and RELIABILITY_SOURCES[rows.reliability_sources[3]] == "no_called_variation"
    missing = gatksv.quality.copy()
    missing[3, np.flatnonzero(called)[0]] = MISSING_QUALITY
    rows, _ = gatksv_store_rows(dataclasses.replace(gatksv, quality=missing), imputed)
    assert rows.reported_reliability[3] == 0.0 and RELIABILITY_SOURCES[rows.reliability_sources[3]] == "no_quality"


def _within(values: np.ndarray, groups: np.ndarray) -> np.ndarray:
    return values - (np.bincount(groups, values) / np.bincount(groups))[groups]


def _slope_and_r2(genotype: np.ndarray, column: np.ndarray, groups: np.ndarray) -> tuple[float, float]:
    """The within-group slope of the true genotype on a column, and their squared correlation."""
    g, d = _within(genotype.astype(np.float64), groups), _within(column, groups)
    return float(g @ d / (d @ d)), float((g @ d) ** 2 / ((d @ d) * (g @ g)))


def _single(gatksv: GatksvBlock, record: int, values: np.ndarray, no_call: np.ndarray, quality: np.ndarray) -> GatksvBlock:
    block = _block(gatksv, slice(record, record + 1))
    return dataclasses.replace(block, values=np.where(no_call, 0, values).astype(np.uint8)[None], no_call=no_call[None], quality=quality.astype(np.uint16)[None])


@pytest.mark.parametrize("paired", [True, False])
def test_a_call_set_of_a_quarter_of_the_store_gives_calibrated_columns_and_their_reliability(paired: bool) -> None:
    """Three quarters of the people have no call, and the deletion is common in one ancestry group only. The filled row
    must be a conditional mean within groups (slope of the true genotype on it 1), must not tell the called people from
    the others, and must report the r^2 it has with the true genotype."""
    generator = np.random.default_rng(5)
    template, imputed, _ = _scenario()
    groups = (generator.random(_SAMPLE_COUNT) < 0.3).astype(np.int64)
    frequency = np.array([0.03, 0.4])[groups]
    haplotypes = generator.random((2, _SAMPLE_COUNT)) < frequency
    genotype = haplotypes.sum(axis=0)
    dosage = np.where(generator.random((2, _SAMPLE_COUNT)) < 0.7, haplotypes, frequency).sum(axis=0)
    no_call = generator.random(_SAMPLE_COUNT) >= 0.25
    imputed = dataclasses.replace(imputed, codes=_codes(np.stack([dosage, imputed.codes[1] / 127, imputed.codes[2] / 127]), CODES_PER_DOSAGE))
    if not paired:
        imputed = dataclasses.replace(imputed, sites=dataclasses.replace(imputed.sites, starts=imputed.sites.starts + 10**6, ends=imputed.sites.ends + 10**6))
    gatksv = _single(template, 0, genotype, no_call, np.full(_SAMPLE_COUNT, MISSING_QUALITY))
    rows, _ = gatksv_store_rows(gatksv, imputed, groups)
    assert rows.filled_from_imputed.tolist() == [paired]
    column = rows.codes[0] / 127.0
    slope, r2 = _slope_and_r2(genotype, column, groups)
    # The slope's sampling error is about sqrt((1 - r^2) / (r^2 n)) and that of r^2 about 2 sqrt(r^2 (1 - r^2) / n): below 0.02.
    assert abs(slope - 1.0) < 0.05
    assert abs(rows.reported_reliability[0] - r2) < 0.05
    for group in (0, 1):
        assert abs(np.corrcoef(column[groups == group], no_call[groups == group])[0, 1]) < 0.05


@pytest.mark.parametrize("frequency", [0.01, 0.3])
@pytest.mark.parametrize("called_in_second", [1, 2, 5, 20])
def test_a_group_with_few_called_people_does_not_pass_for_well_measured(called_in_second: int, frequency: float) -> None:
    """Everyone in one ancestry group is called and nearly no one in the other, so a row's r^2 is the called share. It is
    stated so in the mean and in the median over records, though a few called people often agree, and at 1% frequency
    mostly have no carrier among them."""
    generator = np.random.default_rng(13)
    groups = np.repeat([0, 1], [200, 800])
    called = np.arange(1000) < 200 + called_in_second
    reported = np.array([
        _filled_row(generator.binomial(2, frequency, 1000).astype(np.float64), called, np.zeros(called.sum()), groups, 2, None, 0.0)[1]
        for _record in range(400)
    ])
    assert abs(np.mean(reported) - called.mean()) < 0.03 and abs(np.median(reported) - called.mean()) < 0.03
    assert np.max(reported) < 0.5


def test_two_called_people_do_not_speak_for_their_group_alone() -> None:
    """Both carry two copies where the other group has half a copy each: the fill lies between, and one of a third group,
    where nobody is called, at the common mean between theirs."""
    groups = np.repeat([0, 1, 2], [200, 700, 100])
    called = np.arange(1000) < 202
    values, _reliability = _filled_row(np.where(groups == 0, np.arange(1000) % 2, 2).astype(np.float64), called, np.zeros(202), groups, 3, None, 0.0)
    assert 0.5 < values[-1] < values[202] < 2.0


def _called_from_depth(copies: np.ndarray, noise: float, generator: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Copy numbers and qualities as GATK-SV's depth genotyping gives them: cutoffs halfway between the states, and the
    phred difference between the normal tails of the nearest other state and of the called one, 0 to 999."""
    depth = copies + generator.normal(0.0, noise, copies.shape[0])
    calls = np.maximum(np.rint(depth), 0.0)
    own, below, above = (-10.0 / np.log(10.0) * norm.logsf(np.abs(depth - state) / noise) for state in (calls, np.where(calls > 0, calls - 1, 1), calls + 1))
    return calls.astype(np.int64), np.clip(np.rint(np.minimum(below, above) - own), 0, 999)


@pytest.mark.parametrize("no_call_rate", [0.0, 0.5])
@pytest.mark.parametrize(("rate", "noise"), [(0.01, 0.15), (0.01, 0.2), (0.01, 0.3), (0.1, 0.25), (0.4, 0.3)])
def test_a_copy_number_s_reliability_is_near_its_true_r2_and_not_above_it(rate: float, noise: float, no_call_rate: float) -> None:
    """Between a clear and a hopeless read depth, for a rare and a common copy number, with and without people who have no
    call. The reported r^2 may be a tenth too low. Counting a call's error as a fill's gives no less than a half of the
    called share, for a true r^2 of 0.14 at 1% and noise 0.3."""
    generator = np.random.default_rng(11)
    template, imputed, _ = _scenario()
    copies = generator.choice(np.arange(5), size=_SAMPLE_COUNT, p=[0.1 * rate, 0.4 * rate, 1.0 - rate, 0.4 * rate, 0.1 * rate])
    calls, quality = _called_from_depth(copies, noise, generator)
    rows, _ = gatksv_store_rows(_single(template, 3, calls, generator.random(_SAMPLE_COUNT) < no_call_rate, quality), imputed)
    assert RELIABILITY_SOURCES[rows.reliability_sources[0]] == "copy_number_quality"
    _slope, r2 = _slope_and_r2(copies, rows.codes[0].astype(np.float64), _ONE_GROUP)
    # A rare record's sampling error is about 0.02.
    assert r2 - 0.13 < rows.reported_reliability[0] < r2 + 0.04


def test_copy_numbers_that_vary_less_than_their_errors_say_nothing() -> None:
    template, imputed, _ = _scenario()
    calls = np.where(np.arange(_SAMPLE_COUNT) < 200, 3, 2)
    rows, _ = gatksv_store_rows(_single(template, 3, calls, np.zeros(_SAMPLE_COUNT, dtype=bool), np.full(_SAMPLE_COUNT, 10)), imputed)
    assert rows.reported_reliability[0] == 0.0 and RELIABILITY_SOURCES[rows.reliability_sources[0]] == "errors_exceed_variation"


@pytest.mark.parametrize("no_call_rate", [0.75, 0.0])
def test_a_paired_row_contradicts_an_r2_that_ignores_its_fills(no_call_rate: float) -> None:
    """Where most people have no call, a row's correlation with its imputed record fits the r^2 it reports, but not the 1
    of a hard call that says nothing of its fills. A row without a no-call is exact and contradicts nothing, however
    well the record is imputed."""
    generator = np.random.default_rng(23)
    genotype = generator.binomial(2, 0.2, (12, _SAMPLE_COUNT))
    informed = generator.random(genotype.shape) < np.linspace(0.3, 0.95, 12)[:, None]
    dosage = np.where(informed, genotype, 0.4)
    no_call = generator.random(genotype.shape) < no_call_rate
    positions = 10_000 * np.arange(1, 13)
    gatksv = GatksvBlock(
        chromosomes=("chr1",) * 12, positions=positions, ends=positions + 500, lengths=np.full(12, 500.0), variant_ids=tuple(map(str, range(12))),
        refs=("N",) * 12, alts=("<DEL>",) * 12, svtypes=("DEL",) * 12, variant_classes=(VariantClass.DELETION,) * 12,
        is_copy_number=np.zeros(12, dtype=bool), values=np.where(no_call, 0, genotype).astype(np.uint8), no_call=no_call,
        quality=np.full(genotype.shape, MISSING_QUALITY, dtype=np.uint16),
    )
    sites = dataclasses.replace(gatksv_sites(gatksv), duplications_are_insertions=True)
    codes = _codes(dosage, 127)
    rows, evidence = gatksv_block_rows(gatksv, ImputedSvRecords(sites, codes), _ONE_GROUP)
    assert evidence.gatksv_records.tolist() == evidence.imputed_records.tolist() == list(range(12))
    np.testing.assert_allclose(evidence.conflicts, 0.0, atol=1e-9)
    exact = np.array([
        conflict_z(np.corrcoef(row, code)[0, 1], np.corrcoef(own[~missing], code[~missing])[0, 1], 1.0, np.count_nonzero(~missing))
        for row, code, own, missing in zip(rows.codes, codes, genotype, no_call)
    ])
    if no_call_rate:
        assert np.all(rows.reported_reliability[:8] < 0.9) and np.all(exact[:8] > MINIMUM_PAIRING_Z)
    else:
        np.testing.assert_array_equal(rows.reported_reliability, 1.0)
        np.testing.assert_allclose(exact, 0.0, atol=1e-6)


def test_the_range_an_r2_allows() -> None:
    """An exact row fixes the correlation, and a row of r^2 0.5 may correlate with a record of r^2 0.5 anywhere from 0 to 1."""
    assert conflict_z(0.6, 0.6, 1.0, 100) == conflict_z(-0.6, -0.6, 1.0, 100) == 0.0
    assert conflict_z(0.7, 0.6, 1.0, 100) == pytest.approx(1.0)
    half = np.sqrt(0.5)
    assert conflict_z(0.01, half, 0.5, 100) == conflict_z(0.99, half, 0.5, 100) == 0.0
    assert conflict_z(-0.1, half, 0.5, 100) == pytest.approx(1.0)


@pytest.mark.parametrize("calls_of_zero", [500, 7, 1])
def test_calls_constant_in_every_called_group_say_nothing_of_a_group_without_calls(calls_of_zero: int) -> None:
    """The third group's fill is the mean of all calls, which no called person's group varies about: r^2 is 0."""
    groups = np.repeat([0, 1, 2], [calls_of_zero, 1, 300])
    calls = np.where(groups == 1, 1.0, 0.0)
    called = groups < 2
    _values, reliability = _filled_row(calls, called, np.zeros(called.sum()), groups, 3, None, 0.0)
    assert reliability == 0.0


def _block(gatksv: GatksvBlock, records: slice) -> GatksvBlock:
    return GatksvBlock(**{field.name: getattr(gatksv, field.name)[records] for field in dataclasses.fields(GatksvBlock)})


def test_blocks_of_records_give_the_rows_and_pairs_of_the_whole_chromosome() -> None:
    """Rows built block by block and the blocks' pairs resolved together are the chromosome's own."""
    gatksv, imputed, _ = _scenario()
    whole_rows, whole_pairs = gatksv_store_rows(gatksv, imputed)
    parts = [(0, gatksv_block_rows(_block(gatksv, slice(0, 2)), imputed, _ONE_GROUP)), (2, gatksv_block_rows(_block(gatksv, slice(2, 5)), imputed, _ONE_GROUP))]
    np.testing.assert_array_equal(np.vstack([rows.codes for _start, (rows, _evidence) in parts]), whole_rows.codes)
    np.testing.assert_array_equal(np.concatenate([start + rows.gatksv_records for start, (rows, _evidence) in parts]), whole_rows.gatksv_records)
    evidence = PairEvidence(*(
        np.concatenate([getattr(part, name) + (start if name == "gatksv_records" else 0) for start, (_rows, part) in parts])
        for name in (field.name for field in dataclasses.fields(PairEvidence))
    ))
    chosen = one_to_one(evidence)
    assert evidence.imputed_records[chosen].tolist() == whole_pairs.imputed_records.tolist()
    np.testing.assert_array_equal(evidence.pairing_z[chosen], whole_pairs.pairing_z)


def test_one_imputed_record_pairs_once_across_blocks() -> None:
    """Two GATK-SV records in different blocks that both pair with one imputed record: only the stronger pairs."""
    evidence = PairEvidence(
        imputed_records=np.array([0, 0, 1]), gatksv_records=np.array([0, 5, 5]),
        pairing_z=np.array([MINIMUM_PAIRING_Z + 1.0, MINIMUM_PAIRING_Z + 2.0, MINIMUM_PAIRING_Z]), slopes=np.ones(3), conflicts=np.zeros(3),
    )
    assert one_to_one(evidence).tolist() == [1]
