"""A solve that no longer gets anywhere ends. It doesn't repeat the same sweep until its passes or its time are spent."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from sv_pgs.full_data_fit import _FullDataMeanField
from sv_pgs.scale_mixture import initial_hyperparameters
from sv_pgs.trait_data import moment_starts
from tests.stores import DRAWS
from tests.test_binary_streamed import _problem
from tests.test_full_data_fit import _two_trait_oracle


@pytest.mark.parametrize("kind", ["quantitative", "yes_no"])
def test_a_solve_whose_sweeps_change_nothing_ends(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str) -> None:
    """From the fourth sweep on the effects stay as they are, far from where a solve this strict would end. An earlier solve at 100,000 people
    made 1,700 such sweeps, all with the same bound, until its time was up."""
    if kind == "quantitative":
        oracle_of, (start, _other), _statistics, _prior = _two_trait_oracle(tmp_path)
        oracle = oracle_of([0])
    else:
        _store, _covariate, _labels, sites, statistics, prior, gaussian, _standardized, _covariates = _problem(tmp_path, 5)
        oracle = _FullDataMeanField(gaussian, statistics, prior, DRAWS, 1 << 22, 13, np.ones(1), sites=[sites])
        start = initial_hyperparameters(prior, moment_starts(statistics, prior.log_variance_offset)[0].mean_variance)
    oracle.draw_count = 100_000
    sweep, answers = oracle._sweeps, []

    def standing_still(requests):
        assert len(answers) < 30, "the solve goes on though nothing changes any more"
        if len(answers) < 3:
            answers.append(sweep(requests)[0])
        else:
            oracle._fetch_moments()
            divergence, _weighted, _square, sizes = answers[-1]
            residual = oracle.residual[0]
            answers.append((divergence, float(oracle.member_squares[:, 0] @ oracle.variance[:, 0]), float(residual @ residual), sizes))
        return {0: answers[-1]}

    monkeypatch.setattr(oracle, "_sweeps", standing_still)
    oracle([start])
    assert len(answers) > 3, "the solve ended before anything stood still"
