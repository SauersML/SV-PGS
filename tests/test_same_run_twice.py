"""A fit is a function of its request: how long the machine takes for anything leaves no trace in the model."""
from __future__ import annotations

import threading
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from tests.test_stage2_wiring import _fit, _one_trait


def _clock(seed: int) -> Callable[[], float]:
    """A clock by which every measurement takes a time that has nothing to do with the work, from thousandths of a second to minutes."""
    steps, lock, now = np.random.default_rng(seed), threading.Lock(), [0.0]

    def read() -> float:
        with lock:
            now[0] += float(np.exp(3.0 * steps.standard_normal()))
            return now[0]

    return read


def test_the_same_request_gives_the_same_model_whatever_the_clock_says(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """One trait fitted by three such clocks, to the last bit the same. A choice between two routes by their measured passes goes one way under
    one of them and the other way under another."""
    store, covariate, targets, training = _one_trait(tmp_path / "store")
    models = []
    for seed in range(3):
        with monkeypatch.context() as patched:
            patched.setattr(time, "perf_counter", _clock(seed))
            (scoring,) = _fit(store, covariate, targets, training, tmp_path / str(seed), seed=1).scoring
        models.append(scoring.coefficients)
    for other in models[1:]:
        apart = np.abs(models[0] - other).max() / np.abs(models[0]).max()
        assert np.array_equal(models[0], other), f"the largest change is {apart:.2g} of the largest effect"
