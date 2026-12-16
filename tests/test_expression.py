"""Who is held out in the contest's expression cohorts, and how well SVs are predicted there."""
from pathlib import Path

import numpy as np
import pytest

pd = pytest.importorskip("pandas")
from benchmarks import expression, expression_tagging


def test_the_fifths_keep_families_together_and_balance_the_superpopulations():
    family, superpopulation = np.array([f"family{person // 3}" for person in range(60)]), np.where(np.arange(60) < 30, "AFR", "EUR")
    held_out = expression.fifths(family, superpopulation)
    assert all(np.unique(held_out[family == name]).size == 1 for name in np.unique(family))
    for population in ("AFR", "EUR"):
        assert np.ptp(np.bincount(held_out[superpopulation == population], minlength=expression.FIFTHS)) <= 3


def test_an_sv_is_predicted_as_far_as_the_other_records_carry_it():
    """A copy of a record is predicted fully, one with 40% noise by 60%, and one without a partner not at all, in people it wasn't learned from."""
    rng = np.random.default_rng(1)
    tags = expression_tagging.to_unit_length(rng.standard_normal((400, 600)))
    copy, noise = tags[rng.integers(0, 400, 300)] * np.sqrt(600), rng.standard_normal((600, 600))
    targets = expression_tagging.to_unit_length(np.concatenate([copy, np.sqrt(0.6) * copy + np.sqrt(0.4) * noise[:300], noise[300:]]))
    family = np.repeat(np.arange(300), 2)
    fold = expression_tagging.whole_family_folds(family)
    assert np.array_equal(fold[::2], fold[1::2]) and np.ptp(np.bincount(fold)) <= 2
    full, partly, alone = expression_tagging.predicted_r2(targets, tags, fold).reshape(3, 300).mean(axis=1)
    assert full > 0.99 and abs(partly - 0.6) < 0.03 and alone < 0.01


def test_covariates_are_taken_out_of_a_record():
    rng = np.random.default_rng(2)
    design = rng.standard_normal((50, 3))
    left = expression_tagging.to_unit_length(expression_tagging.beyond_covariates(np.stack([design @ [1.0, 2.0, 3.0] + 4.0, rng.standard_normal(50)]), design))
    assert not left[0].any() and np.isclose(np.linalg.norm(left[1]), 1.0)
    np.testing.assert_allclose(left[1] @ np.column_stack([np.ones(50), design]), 0.0, atol=1e-12)


def test_the_error_of_a_mean_over_equal_stretches_is_that_of_their_means():
    values, stretch = np.random.default_rng(3).random(400), np.repeat(np.arange(20), 20)
    mean, error = expression_tagging.mean_and_error(values, stretch * expression_tagging.STRETCH)
    np.testing.assert_allclose((mean, error), (values.mean(), values.reshape(20, 20).mean(axis=1).std(ddof=1) / np.sqrt(20)))


def test_the_page_shows_the_counts_of_the_results():
    root = Path(__file__).resolve().parents[1]
    svs, page = pd.read_csv(root / "benchmarks/results/expression/svs.tsv", sep="\t"), (root / "docs/when_svs_help.md").read_text().splitlines()
    counts = np.histogram2d(svs["r2"], svs["frequency"], [expression_tagging.R2S, expression_tagging.FREQUENCIES])[0].astype(int)
    for label, row in zip(("below 0.2", "0.2 to 0.5", "0.5 to 0.8", "above 0.8"), counts, strict=True):
        assert any(line.startswith(f"| {label} |") and line.endswith(f"| {' / '.join(map(str, row))} |") for line in page), (label, row)
