"""New people's scores stay the same when the data are written down differently, and whatever else is fitted beside the trait. The study with every
change by itself, twelve settings and ten draws is ``benchmarks/harmless.py``."""
from __future__ import annotations

import numpy as np
import pytest

from benchmarks import correctness, harmless


@pytest.mark.parametrize(("setting", "seed"), [("strong_ld_0.05_causal_h0.05", 1), ("strong_ld_0.05_causal_h0.2_cases_0.05", 3)], ids=["quantitative", "yes_no"])
def test_a_score_does_not_depend_on_how_the_data_are_written_down_or_what_is_fitted_beside(setting: str, seed: int) -> None:
    """The order of people and records, counted alleles, units, covariates given twice, records that don't vary, threads, the seed, the model saved and loaded, the trait
    twice and noise beside it: every change of a kind at once, by that kind's rule."""
    draw = correctness.drawn(correctness.SETTINGS[setting], seed)
    given = harmless.as_drawn(draw)
    score, deviation, said = harmless.scored(given)
    # Where a fit finds nothing, rounding is all there is to its scores.
    assert said["converged"] and np.corrcoef(score, draw.effects @ draw.dosage[:, correctness.TRAINED :])[0, 1] ** 2 > 0.2
    asked = 0
    for kind in harmless.LIMITS:
        changed, rng = given, np.random.default_rng(3)
        names = [name for name in harmless.CHANGES if harmless.kind_of(name, given) == kind and name != "exact copies of records"]
        for name in names:
            changed = harmless.CHANGES[name][1](changed, rng)
        if names:
            asked += len(names)
            apart = np.abs(harmless.scored(changed)[0] - score)
            assert harmless.holds(kind, apart, score.std(), deviation), (kind, (apart / score.std()).max(), (apart / deviation).max())
    assert asked == 13
