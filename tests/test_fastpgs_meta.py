"""The fast baselines' paired tests read each run's held-out scores and compare the arms on the same people."""
from pathlib import Path

import numpy as np
import pytest

from benchmarks.bench_real import fastpgs_meta


def _write(root: Path, run: str, trait: str, binary: bool, ids: np.ndarray, generator: np.random.Generator, failed: bool = False) -> None:
    people = ids.shape[0]
    covariates = np.column_stack([np.ones(people), generator.normal(size=(people, 2))])  # the cohort's covariates hold the intercept
    genetic = generator.normal(size=people)
    target = (genetic + covariates[:, 0] + generator.normal(size=people) > 1.0).astype(float) if binary else genetic + generator.normal(size=people)
    scores = np.stack([np.stack([genetic + generator.normal(0, noise, people) for noise in (1.0, 0.8)]) for _ in fastpgs_meta.METHODS])
    if failed:
        scores[1, 0] = np.nan
    folder = root / run / "fastpgs"
    folder.mkdir(parents=True)
    with open(folder / f"{trait}.npz", "wb") as handle:
        np.savez(handle, trait=np.array(trait), binary=np.array(binary), methods=np.array(fastpgs_meta.METHODS), arms=np.array(fastpgs_meta.ARMS),
                 research_ids=ids, families=np.arange(people) // 2, ancestry=np.where(np.arange(people) % 3 == 0, "AFR", "EUR"),
                 target=target, covariates=covariates, scores=scores, seed=np.array(1))


def test_every_method_is_tested_on_both_traits_and_a_failed_arm_is_named(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    generator = np.random.default_rng(1)
    _write(tmp_path, "run-a", "ldl", False, np.array([f"p{index}" for index in range(600)]), generator)
    _write(tmp_path, "run-b", "gout", True, np.array([f"p{index}" for index in range(300, 900)]), generator, failed=True)
    assert fastpgs_meta.main(["run-a", "run-b", "--root", str(tmp_path), "--resamples", "60", "--permutations", "3", "--preliminary"]) == 0
    printed = capsys.readouterr().out
    assert "union of held-out people ~900" in printed
    # Without the long-read panel's exclusion every reported line is marked preliminary.
    reported = printed[printed.index(fastpgs_meta.PRELIMINARY):].splitlines()
    assert all(line.startswith("PRELIMINARY") for line in reported)
    for method in fastpgs_meta.METHODS:
        assert f"=== {method}" in printed
    assert "=== lassosum2: 1 traits; no score in an arm for gout" in printed
    assert "AUC" in printed and "PRIMARY common relative gain" in printed
    assert "\tAFR\t" in printed and "\tEUR\t" in printed


def test_the_screen_tests_each_admitted_trait_one_sided_and_names_the_rest(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    generator = np.random.default_rng(4)
    ids = np.array([f"p{index}" for index in range(1200)])
    _write(tmp_path, "run-a", "ldl", False, ids, generator)
    _write(tmp_path, "run-b", "gout", True, ids, generator)
    _write(tmp_path, "run-c", "hdl", False, ids[:500], generator)
    (tmp_path / "lr.tsv").write_text("research_id\tother\np0\tx\np1\tx\n")
    assert fastpgs_meta.main(["run-a", "run-b", "run-c", "--root", str(tmp_path), "--resamples", "60", "--screen", "ldpred2_auto",
                              "--exclude", str(tmp_path / "lr.tsv")]) == 0
    printed = capsys.readouterr().out
    assert "ldl: <40 held-out people in" in printed
    assert "below the power threshold: hdl" in printed
    lines = [line for line in printed.splitlines() if line.startswith("  ") and "one-sided p=" in line]
    assert sorted(line.split("\t")[0].strip() for line in lines) == ["gout", "ldl"]
    # 1,198 people are left of the run's 1,200: the exact count would give the 2 dropped.
    assert "n=~1200" in printed and "1198" not in printed and "traits with a with_sv gain at BH q < 0.05" in printed
    pooled_line = next(line for line in printed.splitlines() if "pooled by GLS" in line)
    assert "the 2 traits' gains" in pooled_line and pooled_line.count("one-sided p (gain > 0) = ") == 2


def test_a_pooled_gain_carries_its_own_gls_inference_one_sided() -> None:
    from scipy import stats

    from benchmarks.bench_real import sv_gain_meta

    text = sv_gain_meta.normal(sv_gain_meta.PairedComparison(0.002, 0.001, 2.0), 1e4, "")
    assert "20.000 (SE 10.000)" in text and f"one-sided p (gain > 0) = {stats.norm.sf(2.0):.4g}" in text
    assert f"{stats.norm.sf(-2.0):.4g}" in sv_gain_meta.normal(sv_gain_meta.PairedComparison(-0.002, 0.001, -2.0), 1e4, "")
