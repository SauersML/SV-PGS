"""The measurement model: recalibration scales, their pooling, residual variances and reliabilities, against simulated
genotypes of known error."""
from __future__ import annotations

import numpy as np
import pytest

from sv_pgs.measurement_model import (
    CalibrationMoments,
    CalibrationPairs,
    MeasurementModel,
    calibration_moments,
    concatenate_calibration_moments,
    fit_measurement_model,
    pooled_calibration,
    pooled_measurement_model,
    pooled_ratio,
)
from sv_pgs.sample_ids import ResearchId
from tests.phenotype_bounds import rounding_gamma, sampling_bound


def calibration_pairs(dosage: np.ndarray, truth: np.ndarray) -> CalibrationPairs:
    """Calibration pairs from dense [records, samples] arrays, NaN where missing."""
    return CalibrationPairs(tuple(ResearchId(str(sample)) for sample in range(dosage.shape[1])), calibration_moments(dosage, truth))


def _intercept(records: int) -> np.ndarray:
    return np.ones((records, 1))


def _draw_type_column(genotype: np.ndarray, frequency: np.ndarray, keep: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """D = G with probability ``keep``, else an independent draw from the record's genotype law.

    Cov(G, D) = keep Var(G) and Var(D) = Var(G), so kappa = keep and r^2 = keep^2: a confident draw.
    """
    redraw = rng.binomial(2, frequency[:, None], size=genotype.shape).astype(float)
    return np.where(rng.random(genotype.shape) < np.asarray(keep).reshape(-1, 1), genotype, redraw)


def _records(count: int, pairs: int, keep: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    frequency = rng.uniform(0.05, 0.5, size=count)
    genotype = rng.binomial(2, frequency[:, None], size=(count, pairs)).astype(float)
    return genotype, _draw_type_column(genotype, frequency, np.full(count, keep), rng)


def test_a_draw_type_column_has_its_keep_probability_as_scale_and_its_square_as_reliability() -> None:
    rng = np.random.default_rng(20260919)
    records, pairs, keep = 300, 3000, 0.8
    genotype, dosage = _records(records, pairs, keep, rng)
    moments = calibration_moments(dosage, genotype)
    scales, _between = pooled_calibration(moments, _intercept(records))
    counts = moments.pair_counts
    ratios = 1.0 / pooled_ratio(counts * moments.dosage_variance, counts * moments.truth_variance, _intercept(records))
    # Each record's slope has sampling variance Var(G - keep D) / S_DD = (1 - keep^2) / pairs.
    assert abs(float(np.mean(scales)) - keep) <= sampling_bound(float(np.sqrt((1 - keep**2) / (pairs * records))))
    # A draw keeps the genotype's variance, so lambda = 1 and r^2 = kappa^2.
    excess = moments.pair_counts * (moments.truth_variance - moments.dosage_variance)
    energy = np.sum(moments.pair_counts * moments.dosage_variance)
    assert abs(ratios[0] - 1.0) <= sampling_bound(float(np.std(excess) * np.sqrt(records) / energy))


def test_a_rare_record_whose_few_pairs_fit_exactly_is_pooled_to_its_stratum() -> None:
    rng = np.random.default_rng(37)
    genotype, dosage = _records(200, 200, 0.7, rng)
    rare_dosage, rare_truth = np.zeros((1, 200)), np.zeros((1, 200))
    rare_dosage[0, 0], rare_truth[0, 0] = 1 / 127, 1.0
    # The rare record's own least-squares slope is 127 with no residual.
    scales, _between = pooled_calibration(calibration_moments(np.vstack([dosage, rare_dosage]), np.vstack([genotype, rare_truth])), _intercept(201))
    assert scales[-1] < 1.0


def test_the_pooled_ratio_is_of_the_sums_over_every_record() -> None:
    """The second record's denominator is 0: a dosage that varies where no truth among the pairs does."""
    numerator, denominator = np.array([2.0, 1.0, 3.0]), np.array([4.0, 0.0, 6.0])
    np.testing.assert_allclose(pooled_ratio(numerator, denominator, _intercept(3)), np.full(3, 6.0 / 10.0), rtol=rounding_gamma(10))
    # Two columns that say the same leave the fitted values as they are.
    np.testing.assert_allclose(pooled_ratio(numerator, denominator, np.ones((3, 2))), np.full(3, 6.0 / 10.0), rtol=rounding_gamma(20))


def test_records_that_agree_within_their_error_are_pooled_with_no_between_variance() -> None:
    rng = np.random.default_rng(43)
    keep = 0.7
    moments = calibration_moments(*reversed(_records(100, 500, keep, rng)))
    _scales, between = pooled_calibration(moments, _intercept(100))
    # One kappa for every record: the moment estimate of tau^2 is at most its own sampling error, from each record's
    # robust S_DD s_j at the common kappa.
    residual = (
        moments.dosage_squared_truth_squared - 2 * keep * moments.dosage_cubed_truth + keep**2 * moments.dosage_fourth
    ) / moments.dosage_variance
    assert between <= sampling_bound(float(np.sqrt(2 * np.sum(residual**2)) / np.sum(moments.pair_counts * moments.dosage_variance)))


@pytest.mark.parametrize("frequency", [0.3, 0.002])
def test_the_between_record_variance_is_recovered_for_common_and_rare_records(frequency: float) -> None:
    """At frequency 0.002 a record has about 4 carriers among 1,000 pairs, and its residual at the pooled slope holds a
    quarter of its own departure's energy: divided by all of the dosage energy, tau^2 came out about a quarter low."""
    rng = np.random.default_rng(7)
    records, pairs, spread = 4000, 1000, 0.2
    keeps = np.where(rng.random(records) < 0.5, 0.6 - spread, 0.6 + spread)
    frequencies = np.full(records, frequency)
    genotype = rng.binomial(2, frequency, size=(records, pairs)).astype(float)
    moments = calibration_moments(_draw_type_column(genotype, frequencies, keeps, rng), genotype)
    _scales, between = pooled_calibration(moments, _intercept(records))
    # The estimate's standard error, from resampling the records.
    estimates = [pooled_calibration(moments.subset(rng.integers(0, records, records)), _intercept(records))[1] for _ in range(50)]
    assert abs(between - spread**2) <= sampling_bound(float(np.std(estimates)))


def test_record_chunks_join_into_the_moments_of_all_records() -> None:
    rng = np.random.default_rng(23)
    genotype, dosage = _records(40, 900, 0.6, rng)
    dosage[rng.random(dosage.shape) < 0.1] = np.nan
    dosage[3] = np.nan
    whole = calibration_moments(dosage, genotype)
    assert whole.pair_counts[3] == 0 and whole.dosage_variance[3] == 0.0
    joined = concatenate_calibration_moments([calibration_moments(dosage[:17], genotype[:17]), calibration_moments(dosage[17:], genotype[17:])])
    for field in ("pair_counts", "covariance", "dosage_fourth", "dosage_cubed_truth", "dosage_squared_truth_squared"):
        np.testing.assert_array_equal(getattr(joined, field), getattr(whole, field))
    observed = np.isfinite(dosage[0])
    w = dosage[0, observed] - dosage[0, observed].mean()
    u = genotype[0, observed] - genotype[0, observed].mean()
    assert abs(whole.dosage_cubed_truth[0] - np.mean(w**3 * u)) <= rounding_gamma(4 * observed.sum()) * np.mean(np.abs(w**3 * u))


def test_a_copy_number_column_is_calibrated_in_copies() -> None:
    rng = np.random.default_rng(47)
    records, pairs, error = 300, 2000, 0.2
    copy_numbers = rng.binomial(5, 0.4, size=(records, pairs)).astype(float)
    # A miscall moves the measured copy number by one copy either way, independent of it.
    measured = copy_numbers + rng.choice([-1.0, 0.0, 1.0], size=copy_numbers.shape, p=[error / 2, 1 - error, error / 2])
    modal = 2.0
    moments = calibration_moments(measured - modal, copy_numbers - modal)
    scales, _between = pooled_calibration(moments, _intercept(records))
    counts = moments.pair_counts
    ratios = 1.0 / pooled_ratio(counts * moments.dosage_variance, counts * moments.truth_variance, _intercept(records))
    # Classical error: kappa = lambda = Var(CN) / (Var(CN) + error), so r^2 = kappa^2 / lambda = kappa.
    genotype_variance = 5 * 0.4 * 0.6
    kappa = genotype_variance / (genotype_variance + error)
    residual = genotype_variance - kappa**2 * (genotype_variance + error)
    assert abs(float(np.mean(scales)) - kappa) <= sampling_bound(float(np.sqrt(residual / ((genotype_variance + error) * pairs * records))))
    assert abs(float(ratios[0]) - kappa) <= sampling_bound(float(np.std(moments.truth_variance / moments.dosage_variance) / np.sqrt(records)))


@pytest.mark.parametrize("draws", [True, False])
def test_effects_on_recalibrated_columns_are_unbiased_down_to_rare_records(draws: bool) -> None:
    """Truth pairs for 1,000 people, then an independent cohort: the slope of the true genotype on D* is 1 in every
    frequency range, records under 0.2% (a carrier or two among the pairs, often none) included, so an allele's effect
    is read off D* unbiased; the reported r^2 matches the truth; and a posterior-mean dosage is left as it is."""
    rng = np.random.default_rng(3)
    records, pairs, cohort = 1200, 1000, 8000
    frequency = np.exp(rng.uniform(np.log(5e-4), np.log(0.5), records))
    accuracy = np.clip(rng.beta(5, 2, records), 0.05, 1.0)

    def sample(count: int) -> tuple[np.ndarray, np.ndarray]:
        shape = (2, records, count)
        carried = rng.random(shape) < frequency[:, None]
        other = rng.random(shape) < frequency[:, None] if draws else np.broadcast_to(frequency[:, None], shape)
        return np.where(rng.random(shape) < accuracy[:, None], carried, other).sum(axis=0), carried.sum(axis=0).astype(float)

    pairs_dosage, pairs_truth = sample(pairs)
    dosage, genotype = sample(cohort)
    variance = dosage.var(axis=1)
    model = fit_measurement_model(calibration_pairs(pairs_dosage, pairs_truth), dosage.mean(axis=1), variance, np.zeros(records, dtype=int), accuracy)
    # The known slope and r^2 of each kind of column, whose cohort estimates at rare records are noise.
    slope, reliability = (accuracy, accuracy**2) if draws else (np.ones(records), accuracy)
    for low, high in ((0.0, 0.002), (0.002, 0.01), (0.01, 0.05), (0.05, 0.5)):
        members = (frequency > low) & (frequency <= high) & (variance > 0.0)
        energy = variance[members]
        recalibrated = np.sum(model.scales[members] * slope[members] * energy) / np.sum(model.scales[members] ** 2 * energy)
        assert abs(recalibrated - 1.0) < 0.05
        assert abs(np.mean(model.log_reliability[members] - np.log(reliability[members]))) < 0.1
        if draws:
            assert np.sum(slope[members] * energy) / np.sum(energy) < 0.8
    # Var(G) = Var(D*) + v, the genotype's own variance, at every r^2.
    common = frequency > 0.05
    np.testing.assert_allclose((model.scales**2 * variance + model.residual_variance)[common], genotype.var(axis=1)[common], rtol=0.2)


@pytest.mark.parametrize("unseen", [0, 6, 45])
def test_records_of_tiny_reliability_leave_the_others_theirs(unseen: int) -> None:
    """Posterior means that are the genotype or its mean, some with a true r^2 near 0 that is reported as 0.00."""
    rng = np.random.default_rng(37)
    accuracy = np.concatenate([rng.uniform(0.02, 0.95, 300), np.full(unseen, 0.003)])
    frequency = rng.uniform(0.02, 0.5, accuracy.shape[0])[:, None]

    def sample(people: int) -> tuple[np.ndarray, np.ndarray]:
        genotype = rng.binomial(2, frequency, (accuracy.shape[0], people)).astype(np.float64)
        return np.where(rng.random(genotype.shape) < accuracy[:, None], genotype, 2.0 * frequency), genotype

    cohort = sample(8000)[0]
    model = fit_measurement_model(
        calibration_pairs(*sample(1000)), cohort.mean(axis=1), cohort.var(axis=1), np.zeros(accuracy.shape[0], dtype=int), np.round(accuracy, 2)
    )
    fitted = np.exp(model.log_reliability)
    assert np.sqrt(np.mean((fitted - accuracy)[:300] ** 2)) < 0.08
    assert np.all(fitted[accuracy < 0.8] < 1.0) and np.all(fitted[300:] < 0.1)


def test_records_whose_pairs_hold_no_carrier_take_their_stratums_fit_and_strata_without_pairs_the_reported_r2() -> None:
    rng = np.random.default_rng(29)
    genotype, dosage = _records(6, 2000, 0.7, rng)
    dosage[3] = np.nan
    dosage[4:] = np.nan
    variance = np.full(6, 0.3)
    variance[:3] = dosage[:3].var(axis=1)
    reported = np.full(6, 0.8)
    model = fit_measurement_model(calibration_pairs(dosage, genotype), np.ones(6), variance, np.array([0, 0, 0, 0, 1, 1]), reported)
    assert model.certificate["calibrated_records"] == 4 and model.certificate["uncalibrated_records"] == 2
    assert np.all(model.scales[:4] < 0.8)
    np.testing.assert_array_equal(model.scales[4:], np.ones(2))
    np.testing.assert_allclose(model.log_reliability[4:], np.log(reported[4:]), rtol=1e-14)


def test_without_truth_a_column_is_the_calibrated_mean_it_claims_to_be() -> None:
    variance = np.array([0.4, 0.3, 0.2, 0.0])
    strata = np.zeros(4, dtype=int)
    for corrupt in (1.5, np.nan):
        with pytest.raises(ValueError, match="outside it or undefined"):
            fit_measurement_model(None, np.ones(4), variance, strata, np.array([0.9, corrupt, 0.5, 0.5]))
    reported = np.array([0.9, 0.5, 0.0, 0.5])
    model = fit_measurement_model(None, np.ones(4), variance, strata, reported)
    np.testing.assert_array_equal(model.scales, np.ones(4))
    assert model.certificate["calibrated_records"] == 0 and model.certificate["uncalibrated_records"] == 3
    assert model.certificate["records_without_cohort_variation"] == 1 and "not applied to 3 records" in str(model.certificate["recalibration"])
    np.testing.assert_allclose(model.log_reliability, [np.log(0.9), np.log(0.5), -np.inf, -np.inf], rtol=1e-14)
    np.testing.assert_allclose(model.residual_variance[:2], variance[:2] * (1 - reported[:2]) / reported[:2], rtol=rounding_gamma(3))


def test_calibration_pairs_need_typed_research_ids() -> None:
    moments = calibration_moments(np.zeros((1, 2)), np.zeros((1, 2)))
    with pytest.raises(TypeError):
        CalibrationPairs(("1", "2"), moments)
    with pytest.raises(ValueError):
        CalibrationPairs((ResearchId("1"), ResearchId("1")), moments)


def test_the_pooled_model_is_the_stacked_cohorts() -> None:
    """The groups' models pooled by their moments, against the recalibrated columns of every fitted person stacked."""
    rng = np.random.default_rng(41)
    sizes = np.array([700, 300, 0])
    scales, residuals = np.array([[0.8, 0.6, 1.0], [0.0, 0.0, 1.0]]), np.array([[0.05, 0.2, np.inf], [0.05, 0.2, np.inf]])
    models = [MeasurementModel(scales[:, group], residuals[:, group], np.zeros(2), {}) for group in range(3)]
    columns = [mean + rng.normal(0.0, 0.5, (2, size)) for mean, size in zip((0.4, 1.1), sizes)]
    columns = [np.vstack([column[0], np.full(column.shape[1], 1.0)]) for column in columns]
    means = np.column_stack([*(column.mean(axis=1) for column in columns), np.zeros(2)])
    variances = np.column_stack([*(column.var(axis=1) for column in columns), np.zeros(2)])
    pooled = pooled_measurement_model(models, means, variances, sizes)
    # The recalibration keeps each group's mean: D*_g = mu_g + kappa_g (D - mu_g).
    stacked = np.concatenate([means[0, group] + scales[0, group] * (columns[group][0] - means[0, group]) for group in range(2)])
    residual = (700 * 0.05 + 300 * 0.2) / 1000
    np.testing.assert_allclose(pooled.log_reliability, [np.log(stacked.var() / (stacked.var() + residual)), -np.inf], rtol=1e-12)
    np.testing.assert_allclose(pooled.residual_variance, [residual, residual], rtol=1e-14)
    np.testing.assert_array_equal(pooled.scales, np.ones(2))


@pytest.mark.parametrize("third_share", [0.9, 0.7])
def test_a_group_in_which_a_record_hardly_varies_does_not_cost_the_others_it(third_share: float) -> None:
    """A record of r^2 0.8 in one group varies by 1e-4 in a second one with calibration pairs, none of them a carrier.
    That group's share falls with log V where the third record's is 0.7, to -0.3 at this record."""
    reported, variance = np.array([0.9, 0.5, 0.9, 0.9]), np.array([0.4, 0.2, 0.1, 1e-4])
    seen = variance * [1.0, 1.0, 1.0, 0.0]
    truth = seen / [0.9, 0.5, third_share, 1.0]
    fourth = 3.0 * seen**2
    moments = CalibrationMoments(np.full(4, 100), seen, truth, seen, fourth, fourth, fourth + seen * (truth - seen))
    means = np.array([[1.0, 1.0], [1.0, 1.0], [1.0, 1.0], [0.5, 2e-4]])
    variances = np.column_stack([[0.4, 0.2, 0.1, 0.4], variance])
    strata = np.zeros(4, dtype=int)
    models = [
        fit_measurement_model(None, means[:, 0], variances[:, 0], strata, np.full(4, 0.8)),
        fit_measurement_model(CalibrationPairs(tuple(ResearchId(str(person)) for person in range(100)), moments), means[:, 1], variances[:, 1], strata, reported),
    ]
    pooled = pooled_measurement_model(models, means, variances, np.array([1000, 1000]))
    signal, residual = 0.4 / 2 + (0.5 / 2) ** 2, 0.1 / 2
    assert np.exp(pooled.log_reliability[3]) == pytest.approx(signal / (signal + residual), abs=1e-3)


def test_the_model_saves_and_loads(tmp_path) -> None:
    model = fit_measurement_model(None, np.ones(2), np.array([0.4, 0.3]), np.zeros(2, dtype=int), np.array([0.9, 0.5]))
    model.save(tmp_path / "measurement.npz")
    loaded = MeasurementModel.load(tmp_path / "measurement.npz")
    for name in ("scales", "residual_variance", "log_reliability"):
        np.testing.assert_array_equal(getattr(loaded, name), getattr(model, name))
    assert loaded.certificate == model.certificate


def test_the_pooled_calibration_does_not_square_the_design_s_condition_number() -> None:
    dosage = np.tile(np.array([0.0, 1.0, 2.0]), (4, 1))
    design = np.column_stack([np.ones(4), 1e-9 * np.array([-1.0, 0.0, 1.0, 2.0])])
    slope = np.array([1.0, 2.0, 3.0, 4.0])
    fitted, between = pooled_calibration(calibration_moments(dosage, slope[:, None] * dosage), design)
    np.testing.assert_allclose(fitted, slope, atol=1e-12)
    assert between < 1e-20
