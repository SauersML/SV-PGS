"""A fit is a function of its request: how long the machine takes for anything leaves no trace in the model."""
from __future__ import annotations

import itertools
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from tests.test_stage2_wiring import _fit, _one_trait


def test_the_same_request_gives_the_same_model_whatever_the_clock_says(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """One trait fitted twice, to the last bit the same: with a clock by which every measurement takes longer than the one before,
    and with one by which it takes less. A choice between two routes by their measured passes goes one way under the first and the
    other way under the second."""
    store, covariate, targets, training = _one_trait(tmp_path / "store")
    models = []
    for clock, growth in (("longer", 4.0), ("shorter", 0.25)):
        ticks = itertools.accumulate(growth**tick for tick in itertools.count())
        monkeypatch.setattr("sv_pgs.gram_space.time", SimpleNamespace(perf_counter=lambda: next(ticks)))
        (scoring,) = _fit(store, covariate, targets, training, tmp_path / clock, seed=1).scoring
        models.append(scoring)
    apart = np.abs(models[0].coefficients - models[1].coefficients).max() / np.abs(models[0].coefficients).max()
    assert np.array_equal(models[0].coefficients, models[1].coefficients), f"the largest change is {apart:.2g} of the largest effect"
