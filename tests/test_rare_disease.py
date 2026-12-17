"""``benchmarks/rare_disease.py``: a disease of a small cohort as the prior study sees it."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from benchmarks import rare_disease, simulate
from benchmarks.simulate import CLASSES


def _cohort(folder: Path, people: int = 200, records: int = 30) -> None:
    rng = np.random.default_rng(5)
    frequency = rng.uniform(0.1, 0.5, records)
    dosages = rng.binomial(2, frequency[:, None], (records, people))
    genetic = 0.2 * (dosages[3] - 2 * frequency[3])
    np.save(folder / "codes.npy", (dosages * simulate.CODES_PER_ALLELE).astype(np.uint8))
    np.savez(
        folder / "records.npz", chromosome=np.repeat([21, 22], records // 2), position=np.tile(np.arange(1, records // 2 + 1) * 1000, 2), centimorgans=np.tile(np.arange(records // 2) / 1000, 2),
        kind=rng.integers(0, len(CLASSES), records), class_names=np.array(CLASSES), ref_length=np.ones(records, dtype=np.int64), alt_length=np.ones(records, dtype=np.int64),
        frequency=frequency, in_exon=np.zeros(records),
    )
    np.savez(folder / "people.npz", covariates=np.column_stack([rng.standard_normal(people), rng.integers(0, 2, people)]), covariate_names=np.array(["age", "sex"]), training=np.arange(people) < 150)
    np.savez(folder / "traits.npz", **{"rare_h0.05_s0": rng.random(people) < 0.1, "genetic_rare_h0.05_s0": genetic})
    (folder / "summary.json").write_text(json.dumps({"causal": 3, "heritability": 0.05}))


def test_the_true_prior_is_handed_over_whole_and_chromosomes_do_not_overlap(tmp_path: Path) -> None:
    (tmp_path / "cohort").mkdir()
    (tmp_path / "root").mkdir()
    _cohort(tmp_path / "cohort")
    study = rare_disease.study_cohort(tmp_path / "cohort", "rare_h0.05_s0", tmp_path / "root")
    position = study.variants["pos"]
    assert np.all(np.diff(position) > 0) and position[15] - position[14] > 1_000_000 and np.all(np.diff(study.variants["cm"]) > 0)
    assert study.training.size == 150 and study.test.size == 50 and np.all(study.covariates[:, 0] == 1)

    causal, variance, _ = rare_disease.true_prior(tmp_path / "cohort")
    with np.load(tmp_path / "root" / "rare_h0_s0" / "truth.npz") as truth:
        weights = truth["weights"][truth["class_index"]]
        np.testing.assert_allclose(weights.sum(axis=1), 1)
        np.testing.assert_allclose(weights[:, -1], causal)
        # One factor from the liability to the log odds, the same for every record.
        np.testing.assert_allclose(np.ptp(truth["log_scale"] - np.log(variance)), 0, atol=1e-12)


def test_the_true_risks_add_up_to_the_cases_and_rise_with_the_liability() -> None:
    known = np.random.default_rng(1).normal(0.0, 0.4, 5000)
    risk = rare_disease.risk(known, 0.9, 0.02)
    np.testing.assert_allclose(risk.mean(), 0.02, rtol=1e-6)
    assert np.all(np.diff(risk[np.argsort(known)]) >= 0) and 0 < risk.min() < 0.02 < risk.max() < 1
