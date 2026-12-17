from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from benchmarks import sv_grid, sv_grid_theory
from benchmarks.sv_pays import learned
from benchmarks.sv_study_by_trait import few_large


def test_both_rules_add_up_the_acting_svs():
    traits = pd.DataFrame({"study": 3, "trait": [0, 1], "noise": 0.95, "genetic_held_out": [0.05, 0.1]})
    explained = 12 * 0.95 / sv_grid.TRAINING
    acting = pd.DataFrame({"study": 3, "trait": [0, 1, 1], "kind": ["small", "SV", "SV"], "explains_training": explained, "explains_held_out": [9.0, 0.02, 0.03], "best_r2": [np.nan, 0.8, 0.0]})
    gains = sv_grid_theory.by_rule(traits, acting).set_index(["trait", "score", "rule"])["gain"]
    assert (gains[0] == 0).all() and len(gains) == 8
    for score in ("package", "best"):
        assert gains[1, score, "simple"] == pytest.approx((0.2 * 0.2 + 0.3) * learned(12.0))
        assert gains[1, score, "neighbour"] == pytest.approx(0.5 * learned(12.0) - 0.2 * 0.8 * learned(9.6))


def test_each_trait_can_have_its_own_prior():
    gram, data = np.array([[1.0, 0.6], [0.6, 1.0]]), np.array([[3.0, 3.0], [1.0, 1.0]])
    chances, variances = np.array([[0.5, 0.01], [0.1, 0.1]])[:, None], np.array([[9.0, 1.0], [4.0, 4.0]])[:, None]
    together = few_large(gram, data, chances, variances)
    for trait in range(2):
        alone = few_large(gram, data[:, [trait]], chances[:, :, trait], variances[:, :, trait])
        np.testing.assert_allclose(together[:, [trait]], alone, atol=0.1)


@pytest.mark.parametrize(("copied", "expected"), [(False, 1.0), (True, 0.0)])
def test_a_strong_sv_gains_its_share_unless_a_neighbour_is_its_copy(monkeypatch, copied, expected):
    monkeypatch.setattr(sv_grid, "TRAINING", 2_000)
    monkeypatch.setattr(sv_grid_theory.panel_people, "Panel", lambda folder: folder)
    rng = np.random.default_rng(1)
    genotypes = rng.binomial(2, 0.3, (12, 5_000)).astype(np.uint8)
    if copied:
        genotypes[1] = genotypes[0]
    spread, structural = genotypes.var(axis=1), np.arange(12) == 0
    effects = np.where(structural, np.sqrt(0.2 / spread), 0.0)

    def study(size: float) -> SimpleNamespace:
        return SimpleNamespace(records={"position": np.arange(12) * 100}, noise=0.8, genotypes=genotypes, effects=size * effects[None], genetic=(size * effects @ genotypes if size else rng.normal(size=5_000))[:, None],
                               causal=np.where(structural, 0.5, 0.1), variance=0.2 / spread)

    monkeypatch.setattr(sv_grid, "simulate", lambda panel, places, number: ([study(0.0), study(1.0)], structural))
    found = sv_grid_theory.calculated(0, None, None)
    assert found["gain"][0] == 0 and found["gain"][1] == pytest.approx(expected, abs=0.02)
