"""The README's example, as a newcomer runs it."""

from pathlib import Path
import runpy

import numpy as np
import pytest

from sv_pgs.cli import main


@pytest.mark.slow
def test_the_example_fits_and_predicts_people_it_did_not_train_on(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    simulated = runpy.run_path(str(Path(__file__).parents[1] / "examples" / "simulate.py"))
    assert main(["fit", "store", "cohort.npz", "model"]) == 0
    assert main(["score", "model", "store", "people.npz", "scores.npz"]) == 0
    held_out = ~simulated["training"]
    with np.load("scores.npz") as scores:
        assert scores["sample_indices"].tolist() == np.flatnonzero(held_out).tolist()
        assert np.corrcoef(scores["genetic_mean"][:, 0], simulated["genetic"][held_out])[0, 1] ** 2 > 0.5
