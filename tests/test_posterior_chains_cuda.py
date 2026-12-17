"""A trait's sampled posterior where a card holds the genotypes: the processors' own, within the chains' error."""
from __future__ import annotations

from copy import copy
from pathlib import Path

import numpy as np
import pytest

from sv_pgs import posterior_chains
from sv_pgs.card_sampler import CardSampler
from sv_pgs.memory_broker import memory_scope
from sv_pgs.side_by_side import side_by_side
from tests.test_sweep_models_cuda import _cuda_budget, _store_oracles

pytestmark = pytest.mark.cuda


@pytest.mark.parametrize("cards", [1, pytest.param(2, marks=pytest.mark.cuda(2))])
def test_a_fit_s_chains_on_cards_have_the_processors_posterior(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cards: int) -> None:
    """Two traits at seats side by side are sampled at once there, and one by itself has the same posterior to the bit. With two cards the source has some blocks on each."""
    monkeypatch.setattr(posterior_chains, "CHAINS", 64)
    monkeypatch.setattr(posterior_chains, "READS", 64)
    budget, found, reads = _cuda_budget(cards), {}, []
    once = CardSampler.read
    monkeypatch.setattr(CardSampler, "read", lambda sampler, *asked: (reads.append(sampler), once(sampler, *asked))[1])
    with memory_scope(budget):
        oracle_of, starts = _store_oracles(tmp_path, budget)
        for kind in ("host", "cuda"):
            oracle = oracle_of(kind)
            assert None not in oracle(list(starts))

            def sample(model: int, seat: object) -> None:
                own, own.gaussian = copy(oracle), copy(oracle.gaussian)
                own.gaussian.source = seat
                draws = np.full((len(oracle.mean), 128), np.nan, dtype=np.float32)
                found[kind, model] = posterior_chains.sample_posterior(own, model, starts[model], draws, 3)
                assert np.isfinite(draws).all()

            side_by_side(oracle.gaussian.source, range(len(starts)), len(starts) if kind == "cuda" else 1, sample)
            assert len(reads) == (0 if kind == "host" else posterior_chains.BURN + posterior_chains.READS)
        beside = found["cuda", 1]
        sample(1, oracle.gaussian.source)
        for name in ("mean", "variance", "positive", "noise", "error"):
            np.testing.assert_array_equal(getattr(found["cuda", 1], name), getattr(beside, name), err_msg=name)
    for model in range(len(starts)):
        host, card = found["host", model], found["cuda", model]
        apart = (card.mean - host.mean) / np.sqrt(host.variance)
        print("model", model, "means apart", np.abs(apart).max(), "variances", np.abs(card.variance / host.variance - 1.0).max(), "noise", card.noise / host.noise)
        assert np.abs(apart).max() <= 0.15
        np.testing.assert_allclose(card.variance, host.variance, rtol=0.2)
        np.testing.assert_allclose(card.positive, host.positive, atol=0.08)
        np.testing.assert_allclose(card.noise, host.noise, rtol=0.015)


@pytest.mark.cuda(2)
def test_a_source_on_two_cards_names_the_records_of_one_on_one(tmp_path: Path) -> None:
    budget = _cuda_budget(2)
    with memory_scope(budget):
        oracle_of, _starts = _store_oracles(tmp_path, budget)
        two = oracle_of("cuda").gaussian.source.held_records()
    (tmp_path / "one").mkdir()
    with memory_scope(_cuda_budget(1)):
        oracle_of, _starts = _store_oracles(tmp_path / "one", _cuda_budget(1))
        one = oracle_of("cuda").gaussian.source.held_records()
    assert len(two.devices) == 2 and two.packed is None and one.packed is not None
    for values, expected in zip(two[1:5], one[1:5], strict=True):
        np.testing.assert_array_equal(values, expected)
