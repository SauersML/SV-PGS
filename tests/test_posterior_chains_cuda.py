"""A trait's sampled posterior where a card holds the genotypes: the processors' own, within the chains' error."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from sv_pgs import posterior_chains
from sv_pgs.card_sampler import CardSampler
from sv_pgs.memory_broker import memory_scope
from tests.test_sweep_models_cuda import _cuda_budget, _store_oracles

pytestmark = pytest.mark.cuda


def test_a_fit_s_chains_on_a_card_have_the_processors_posterior(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(posterior_chains, "CHAINS", 64)
    monkeypatch.setattr(posterior_chains, "READS", 64)
    budget, found, reads = _cuda_budget(1), {}, []
    once = CardSampler.read
    monkeypatch.setattr(CardSampler, "read", lambda sampler, *asked: (reads.append(sampler), once(sampler, *asked))[1])
    with memory_scope(budget):
        oracle_of, starts = _store_oracles(tmp_path, budget)
        for kind in ("host", "cuda"):
            oracle = oracle_of(kind)
            assert None not in oracle(list(starts))
            for model, start in enumerate(starts):
                draws = np.full((len(oracle.mean), 128), np.nan, dtype=np.float32)
                found[kind, model] = posterior_chains.sample_posterior(oracle, model, start, draws, 3)
                assert np.isfinite(draws).all()
            assert len(reads) == (0 if kind == "host" else len(starts) * (posterior_chains.BURN + posterior_chains.READS))
    for model in range(len(starts)):
        host, card = found["host", model], found["cuda", model]
        apart = (card.mean - host.mean) / np.sqrt(host.variance)
        print("model", model, "means apart", np.abs(apart).max(), "variances", np.abs(card.variance / host.variance - 1.0).max(), "noise", card.noise / host.noise)
        assert np.abs(apart).max() <= 0.15
        np.testing.assert_allclose(card.variance, host.variance, rtol=0.2)
        np.testing.assert_allclose(card.positive, host.positive, atol=0.08)
        np.testing.assert_allclose(card.noise, host.noise, rtol=0.015)
