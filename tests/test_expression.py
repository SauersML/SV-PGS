"""Who is held out in the contest's expression cohorts, and how well SVs are predicted there."""

import numpy as np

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
