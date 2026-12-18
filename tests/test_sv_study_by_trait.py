"""benchmarks/sv_study_by_trait.py on a small made-up cohort and against its limits."""
from types import SimpleNamespace

import numpy as np
import pytest

from benchmarks.sv_study_by_trait import Study, accuracies, by_trait, posterior, report, study_noise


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
