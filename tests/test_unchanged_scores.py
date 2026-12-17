"""New people's scores stay the same when the data are written down differently, and whatever else is fitted beside the trait. The study with every
change by itself, twelve settings and ten draws is ``benchmarks/harmless.py``."""
from __future__ import annotations

import numpy as np
import pytest

from benchmarks import correctness, harmless


@pytest.fixture(scope="module", params=[("strong_ld_0.05_causal_h0.05", 1), ("strong_ld_0.05_causal_h0.2_cases_0.05", 3)], ids=["quantitative", "yes_no"])
def fitted(request: pytest.FixtureRequest) -> tuple[harmless.Given, np.ndarray, np.ndarray]:
    setting, seed = request.param
    draw = correctness.drawn(correctness.SETTINGS[setting], seed)
    given = harmless.as_drawn(draw)
    score, deviation, said = harmless.scored(given)
    # Where a fit finds nothing, rounding is all there is to its scores.
    assert said["converged"] and np.corrcoef(score, draw.effects @ draw.dosage[:, correctness.TRAINED :])[0, 1] ** 2 > 0.2
    return given, score, deviation


def _changed(given: harmless.Given, names: list[str]) -> np.ndarray:
    """The scores after all these changes at once."""
    rng = np.random.default_rng(3)
    for name in names:
        given = harmless.CHANGES[name][1](given, rng)
    return harmless.scored(given)[0]


def test_a_score_does_not_depend_on_how_the_data_are_written_down(fitted: tuple[harmless.Given, np.ndarray, np.ndarray]) -> None:
    """Order of the people, counted alleles, units, covariates given twice, records that don't vary, threads, and the model saved and loaded."""
    given, score, _deviation = fitted
    moved = np.abs(_changed(given, [name for name, (kind, _change) in harmless.CHANGES.items() if kind == "rounding"]) - score)
    assert moved.max() <= harmless.LIMITS["rounding"] * score.std()


def test_a_score_does_not_depend_on_the_traits_fitted_beside_it(fitted: tuple[harmless.Given, np.ndarray, np.ndarray]) -> None:
    given, score, deviation = fitted
    moved = np.abs(_changed(given, ["beside a trait of noise", "twice in a group"]) - score)
    assert (moved / deviation).max() <= harmless.LIMITS["bounded"]
