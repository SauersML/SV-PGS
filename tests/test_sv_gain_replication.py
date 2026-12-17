import numpy as np
import pytest

from benchmarks.bench_real import sv_gain_replication
from benchmarks.bench_real.sv_gain_replication import (
    ALPHA,
    SCREENING_LEVEL,
    batch_drift,
    drift_lines,
    promising,
    replicate,
    report,
)


def test_drift_is_summarized_per_kind_and_asymmetric_sv_drift_is_called_a_lower_bound():
    rng = np.random.default_rng(3)
    records = 400
    structural = np.zeros(records, dtype=bool)
    structural[:100] = True
    frequency = rng.uniform(0.05, 0.5, size=records)
    quality = rng.uniform(0.8, 1.0, size=records)
    # The SV records drift ten times as much and lose quality; the short ones barely move.
    other_frequency = frequency + np.where(structural, rng.normal(0, 0.02, records), rng.normal(0, 0.002, records))
    other_quality = quality - np.where(structural, 0.05, 0.001)
    drift = batch_drift(frequency, other_frequency, quality, other_quality, structural)
    assert drift["structural"]["records"] == 100 and drift["short"]["records"] == 300
    assert (drift["structural"]["median_absolute_frequency_difference"]
            > 3.0 * drift["short"]["median_absolute_frequency_difference"])
    assert drift["structural"]["median_quality_change"] < drift["short"]["median_quality_change"] < 0.0
    text = "\n".join(drift_lines(drift))
    assert "lower bound on the gain" in text

    same = batch_drift(frequency, frequency, quality, quality, structural)
    assert "no asymmetric drift" in "\n".join(drift_lines(same))
    assert batch_drift(frequency, other_frequency, quality, other_quality, np.zeros(records, dtype=bool))["structural"] == {"records": 0}


def test_promising_screens_on_one_sided_p_and_a_valid_matched_pair():
    assert promising(0.043, matched_arms=True, identical_code=True)
    assert not promising(0.20, matched_arms=True, identical_code=True)
    assert not promising(0.001, matched_arms=True, identical_code=False)
    assert not promising(0.001, matched_arms=False, identical_code=True)
    assert not promising(SCREENING_LEVEL, matched_arms=True, identical_code=True)


def paired(rng, people, effect):
    """A binary trait whose with_sv arm carries ``effect`` of the liability the snv_indel arm misses."""
    covariates = np.column_stack([np.ones(people), rng.normal(size=people)])
    extra = rng.normal(size=people)
    baseline = rng.normal(size=people)
    candidate = baseline + effect * extra
    liability = baseline + effect * extra + 0.5 * covariates[:, 1] + rng.normal(size=people)
    return np.asarray(liability > 1.0, dtype=float), covariates, baseline, candidate


def test_a_real_gain_is_one_sided_significant_and_a_null_pair_is_not():
    rng = np.random.default_rng(0)
    people = 4000
    families = np.arange(people) // 2
    target, covariates, baseline, candidate = paired(rng, people, effect=0.5)
    found = replicate(target, covariates, families, baseline, candidate, seed=1, resamples=200, permutations=20)
    assert found["estimate"] > 0.0
    assert found["p_one_sided"] < ALPHA
    assert found["upper_95"] > found["estimate"]
    assert found["ci_low"] < found["estimate"] < found["ci_high"]
    assert 0.5 < found["null_z_sd"] < 2.0
    assert found["primary_p"] in (found["p_one_sided"], found["p_permutation_one_sided"])
    assert any("replicated" in line for line in report(found, "trait"))

    same = replicate(target, covariates, families, baseline, baseline.copy(), seed=1, resamples=200, permutations=0)
    assert same["estimate"] == pytest.approx(0.0, abs=1e-12)
    assert same["p_one_sided"] != same["p_one_sided"] or same["p_one_sided"] >= ALPHA


def test_the_observed_z_is_compared_with_swaps_over_the_same_resamples(monkeypatch):
    """The permutation p with more resamples than a swap uses is that of a test with the swap's resamples alone: the first
    draws, and so the observed z it ranks, are the same, while the bootstrap's own z reads every resample."""
    monkeypatch.setattr(sv_gain_replication, "SWAP_RESAMPLES", 10)
    rng = np.random.default_rng(4)
    people = 400
    target, covariates, baseline, candidate = paired(rng, people, effect=0.2)
    families = np.arange(people) // 2
    clusters = people // 2
    counts = sv_gain_replication.cluster_bootstrap_counts(np.zeros(clusters, dtype=np.int64), 300, np.random.default_rng(5))
    monkeypatch.setattr(sv_gain_replication, "cluster_bootstrap_counts", lambda strata, resamples, generator: counts[:resamples])
    many, few = (replicate(target, covariates, families, baseline, candidate, seed=6, resamples=n, permutations=200) for n in (300, 10))
    assert many["z"] != pytest.approx(few["z"], rel=1e-3)
    assert many["p_permutation_one_sided"] == few["p_permutation_one_sided"]


def test_people_and_family_counts_come_from_the_rows_and_small_cells_are_masked():
    rng = np.random.default_rng(1)
    people = 300
    target, covariates, baseline, candidate = paired(rng, people, effect=0.0)
    found = replicate(target, covariates, np.arange(people) // 3, baseline, candidate, seed=2, resamples=50, permutations=0)
    assert found["people"] == people
    assert found["families"] == people // 3
    text = "\n".join(report({**found, "cases": 7}, "trait"))
    assert "<40" in text and " 7" not in text
