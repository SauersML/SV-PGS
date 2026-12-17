"""benchmarks/sv_study_by_trait.py on a small made-up cohort and against its limits."""
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.stats import norm

from benchmarks.prior_study.traits import information
from benchmarks.sv_study_by_trait import Study, accuracies, by_trait, few_large, learned, one_of_many, posterior, report, study_noise


def test_the_posterior_mean_equals_a_sum_over_a_grid_of_effects():
    gram, estimate, causal = np.array([[9.0, 6.0], [6.0, 9.0]]), np.array([[2.5, 3.5]]), (0.2, 0.1)
    grid = np.linspace(-7.0, 7.0, 1401)
    step = grid[1] - grid[0]
    prior = np.exp(-0.5 * grid**2) / np.sqrt(2.0 * np.pi) * step
    masses = [chance * prior + (1.0 - chance) * (np.abs(grid) < step / 2) for chance in causal]
    a, b = np.meshgrid(grid, grid, indexing="ij")
    fit = np.exp(estimate[0, 0] * a + estimate[0, 1] * b - 0.5 * (gram[0, 0] * a**2 + 2.0 * gram[0, 1] * a * b + gram[1, 1] * b**2))
    weight = fit * masses[0][:, None] * masses[1][None, :]
    brute = np.array([(weight * a).sum(), (weight * b).sum()]) / weight.sum()
    np.testing.assert_allclose(posterior(estimate, gram, [((chance, 1.0),) for chance in causal])[0], brute, rtol=1e-6)


def test_with_a_strong_signal_the_tag_holds_its_part_and_the_genotype_everything():
    where = {"home": (1.0, 0.8, 1.0), "away": (2.0, 0.5, 1.5)}
    priors = [((0.1, 2500.0),), ((0.1, 2500.0),)]
    tagged, typed = (learned(200.0, 0.8, priors, kind, where) for kind in (False, True))
    np.testing.assert_allclose(tagged["home"] / 200.0**2, [0.64, 0.64], atol=0.01)
    np.testing.assert_allclose(tagged["away"] / 200.0**2, [0.8 * 0.5, 0.64 * 1.5], atol=0.01)
    np.testing.assert_allclose(typed["home"] / 200.0**2, [1.0, 1.0], atol=0.02)
    np.testing.assert_allclose(typed["away"] / 200.0**2, [2.0, 2.0], atol=0.04)


def test_one_of_many_is_the_exact_posterior_of_one_record_and_shares_the_effect_between_two_copies():
    estimates, chances, variances = np.array([[2.5, -4.0]]), np.array([[0.1, 0.02]]), np.array([[4.0, 40.0]])
    alone = one_of_many(estimates, chances, variances)
    np.testing.assert_allclose(alone[0], posterior(estimates.T, np.eye(1), [((0.1, 4.0), (0.02, 40.0))])[:, 0], rtol=1e-12)
    several = one_of_many(np.array([[9.0], [9.0], [0.1]]), np.array([[0.1], [0.01], [0.01]]), np.full((3, 1), 25.0))
    assert several[0] / several[1] == pytest.approx((0.1 / 0.9) / (0.01 / 0.99)) and abs(several[2, 0]) < 1e-9


def test_sampling_two_linked_effects_gives_their_exact_posterior_means():
    gram, data, priors = np.array([[1.0, 0.6], [0.6, 1.0]]), np.array([[2.5, -4.0], [3.0, 0.5]]), [((0.1, 4.0), (0.02, 40.0)), ((0.3, 9.0), (0.05, 1.0))]
    chances, variances = np.array(priors).transpose(2, 0, 1)
    np.testing.assert_allclose(few_large(gram, data, chances, variances).T, posterior(data.T, gram, priors), atol=0.1)


def test_a_small_cohort_from_genotypes_to_the_table(tmp_path):
    rng = np.random.default_rng(3)
    count, people, sv = 40, 9_000, 7
    dosages = (rng.random((count, people)) < 0.3).astype(np.float32) + (rng.random((count, people)) < 0.3)
    dosages[8] = np.where(rng.random(people) < 0.9, dosages[sv], dosages[8])
    group = np.repeat([0, 1, 2], 3_000)
    dosages[8, group == 1] = rng.permutation(dosages[8, group == 1])
    np.savez(tmp_path / "samples.npz", group=group, group_names=np.array(["EUR", "EAS", "AFR_admixed"]))
    test = np.flatnonzero(np.arange(people) % 3_000 >= 2_000)
    cohort = SimpleNamespace(root=tmp_path, codes=(127 * dosages).astype(np.uint8), table={"is_sv": np.arange(count) == sv}, training=np.arange(2_000), test=test,
                             covariates=np.ones((people, 1)), variants={"pos": np.arange(count) * 1_000})
    tagging = {"row": np.array([sv]), "predicted_european": 0.9 * dosages[8:9][:, test]}
    study = Study(cohort, "sv_10_often", 0.05, "EUR", tagging)
    truth = {"nodes": np.array([-40.0, 0.0]), "log_scale": np.where(np.arange(count) == sv, np.log(10.0), 0.0), "causal": np.array([2, sv]), "per_allele": np.array([1.0, 3.0])}
    found, shares = accuracies(study, [truth, truth])
    assert shares["EUR"][0] == pytest.approx(0.9, abs=0.02)
    for version in (("sum", False), ("single", True), ("all", True), ("background", True)):
        assert found[version, "classes", "EUR"][0] == pytest.approx(1.0, abs=0.03)
        assert found[version, "classes", "EAS"][0] == pytest.approx(1.0, abs=0.03)
        assert found[version, "without", "EUR"][0] == pytest.approx(0.1 + 0.9 * 0.81, abs=0.06)
        assert found[version, "without", "EAS"][0] < 0.1
    assert study.tag(sv, "single", study.links(sv))[1] == 8
    assert "| closest record | AFR_admixed |" in report(study, found, shares, [4, 5], None)
    assert len(by_trait(found, shares, [4, 5])) == 6 * 3 * 4 * 2
    noise = study_noise(cohort, "sv_10_often", 0)
    assert noise.shape == (2_000,) and abs(noise.mean()) < 1e-5 and noise.std() == pytest.approx(1.0, abs=0.05)
    assert study.background([{**truth, "noise": noise}])["classes", "EUR"][0] == pytest.approx(1.0, abs=0.03)
    shared, _shares = accuracies(study, [truth, truth], workers=2)
    for key, values in found.items():
        np.testing.assert_allclose(shared[key], values, rtol=1e-5)


@pytest.mark.parametrize("cases", [0.5, 0.1, 0.02])
def test_a_yes_or_no_tells_as_much_as_fewer_measured_people(cases):
    # One variant with a small effect on a liability: what regression on the yes or no says of it, against the formula.
    rng = np.random.default_rng(5)
    people, effect = 4_000_000, 0.05
    variant = rng.standard_normal(people)
    liability = effect * variant + np.sqrt(1.0 - effect**2) * rng.standard_normal(people)
    case = (liability > norm.ppf(1.0 - cases)).astype(np.float64)
    slope = float(variant @ (case - case.mean())) / people
    assert slope / norm.pdf(norm.ppf(cases)) == pytest.approx(effect, rel=0.1)
    assert people * slope**2 / case.var() == pytest.approx(people * effect**2 * information(cases), rel=0.2)
