"""benchmarks/sv_study_by_trait.py on a small made-up cohort and against its limits."""
from types import SimpleNamespace

import numpy as np
import pytest

from benchmarks.sv_study_by_trait import Study, accuracies, by_trait, learned, report


def test_with_a_strong_signal_the_tag_holds_its_part_and_the_genotype_everything():
    where = {"home": (1.0, 0.8, 1.0), "away": (2.0, 0.5, 1.5)}
    priors = [((0.1, 2500.0),), ((0.1, 2500.0),)]
    tagged, typed = (learned(200.0, 0.8, priors, kind, where) for kind in (False, True))
    np.testing.assert_allclose(tagged["home"] / 200.0**2, [0.64, 0.64], atol=0.01)
    np.testing.assert_allclose(tagged["away"] / 200.0**2, [0.8 * 0.5, 0.64 * 1.5], atol=0.01)
    np.testing.assert_allclose(typed["home"] / 200.0**2, [1.0, 1.0], atol=0.02)
    np.testing.assert_allclose(typed["away"] / 200.0**2, [2.0, 2.0], atol=0.04)


def test_a_small_cohort_from_genotypes_to_the_table(tmp_path):
    rng = np.random.default_rng(3)
    count, people, sv = 40, 9_000, 7
    dosages = (rng.random((count, people)) < 0.3).astype(np.float32) + (rng.random((count, people)) < 0.3)
    dosages[8] = np.where(rng.random(people) < 0.9, dosages[sv], dosages[8])
    group = np.repeat([0, 1, 2], 3_000)
    dosages[8, group == 1] = rng.permutation(dosages[8, group == 1])
    np.savez(tmp_path / "samples.npz", group=group, group_names=np.array(["EUR", "EAS", "AFR_admixed"]))
    test = np.flatnonzero(np.arange(people) % 3_000 >= 2_000)
    cohort = SimpleNamespace(root=tmp_path, codes=np.zeros((count, 1)), table={"is_sv": np.arange(count) == sv}, training=np.arange(2_000), test=test,
                             covariates=np.ones((people, 1)), dosages=lambda rows, chosen: dosages[np.ix_(rows, chosen)])
    tagging = {"row": np.array([sv]), "predicted_european": 0.9 * dosages[8:9][:, test]}
    study = Study(cohort, tagging, "sv_10_often", 0.05)
    truth = {"nodes": np.array([-40.0, 0.0]), "log_scale": np.where(np.arange(count) == sv, np.log(10.0), 0.0), "causal": np.array([2, sv]), "per_allele": np.array([1.0, 3.0])}
    found, shares = accuracies(study, [truth, truth])
    assert shares["EUR"][0] == pytest.approx(0.9, abs=0.02)
    for version in (("sum", False), ("single", True)):
        assert found[version, "classes", "EUR"][0] == pytest.approx(1.0, abs=0.03)
        assert found[version, "classes", "EAS"][0] == pytest.approx(1.0, abs=0.03)
        assert found[version, "without", "EUR"][0] == pytest.approx(0.1 + 0.9 * 0.81, abs=0.06)
        assert found[version, "without", "EAS"][0] < 0.1
    assert study.tag(sv, "single")[1] == 8
    assert "| single | counted | AFR_admixed |" in report(study, found, shares, None)
    assert len(by_trait(found, shares)) == 4 * 3 * 4 * 2
