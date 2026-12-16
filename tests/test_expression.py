"""Who is held out in the contest's expression cohorts."""
import numpy as np
import pytest

pytest.importorskip("pandas")
from benchmarks import expression


def test_the_fifths_keep_families_together_and_balance_the_superpopulations():
    family, superpopulation = np.array([f"family{person // 3}" for person in range(60)]), np.where(np.arange(60) < 30, "AFR", "EUR")
    held_out = expression.fifths(family, superpopulation)
    assert all(np.unique(held_out[family == name]).size == 1 for name in np.unique(family))
    for population in ("AFR", "EUR"):
        assert np.ptp(np.bincount(held_out[superpopulation == population], minlength=expression.FIFTHS)) <= 3
