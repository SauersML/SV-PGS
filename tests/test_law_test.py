"""The rule by which one way of learning the prior may replace another (``benchmarks.law_test.verdict``)."""
from __future__ import annotations

import numpy as np
import pytest

from benchmarks.law_test import DRAWS, verdict

SPREAD = np.linspace(-1.0, 1.0, DRAWS)
"""Draws' differences about their mean; their standard deviation is .70."""


@pytest.mark.parametrize(
    ("differences", "cases", "expected"),
    [
        (0.020 + 0.01 * SPREAD, 0.05, "passed"),
        (-0.001 + 0.01 * SPREAD, 0.05, "passed"),  # below zero by less than two errors
        (-0.004 + 0.001 * SPREAD, 0.05, "NOT PASSED"),  # within the limit, but surely below zero
        (-0.006 + 0.01 * SPREAD, 0.05, "NOT PASSED"),
        (-0.003 + 0.01 * SPREAD, 0.01, "NOT PASSED"),  # with 1 % cases the limit is .002
        (0.020 + 0.01 * SPREAD[:-1], 0.05, "UNDECIDED, more draws"),
        (0.000 + 0.10 * SPREAD, 0.05, "UNDECIDED, more draws"),  # the error is too large to tell
        (0.100 + 0.10 * SPREAD, 0.05, "passed"),  # large too, but a third of the gain at most
        (np.array([-0.004, 0.001]), None, "passed"),  # steady: every draw decides
        (np.array([-0.006, -0.004]), None, "NOT PASSED"),
        (np.array([-0.02, 0.02]), None, "UNDECIDED, more draws"),  # not steady after all
        (np.array([0.01]), None, "UNDECIDED, more draws"),
    ],
)
def test_a_new_law_replaces_the_old_one_only_on_enough_draws(differences: np.ndarray, cases: float | None, expected: str) -> None:
    assert verdict(differences, cases) == expected
