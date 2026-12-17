"""A whole fit on a card is the same to the bit however many of its blocks of genotypes the card holds."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from sv_pgs import wide_sweeps
from sv_pgs.card_genotypes import CardBlock, CardGenotypes
from sv_pgs.config import TraitType
from tests.budgets import pin_route
from tests.stores import trait_store
from tests.test_stage2_wiring import _fit
from tests.test_sweep_models_cuda import DEVICE_COUNT, _cuda_budget

pytestmark = pytest.mark.skipif(DEVICE_COUNT == 0, reason="needs a CUDA device")
EVERY = 1_000


@pytest.mark.parametrize("kind", [TraitType.QUANTITATIVE, TraitType.BINARY])
def test_a_fit_is_the_same_however_many_blocks_the_card_holds(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: TraitType) -> None:
    pin_route(monkeypatch, "samples")
    monkeypatch.setattr(wide_sweeps, "WIDTH", 256)
    store, covariate, trait, _genetic = trait_store(tmp_path / "store", 7, counts=(600, 500))
    target = trait if kind == TraitType.QUANTITATIVE else (trait > np.quantile(trait, 0.7)).astype(float)
    training = np.arange(store.n_samples) < store.n_samples * 4 // 5
    stay, send, sent, fits = CardBlock.stay, CardGenotypes._send, [], []
    monkeypatch.setattr(CardGenotypes, "recall", lambda _genotypes: None)
    monkeypatch.setattr(CardGenotypes, "_send", lambda genotypes, block, berth: sent.append(block.number) or send(genotypes, block, berth))
    for held in (EVERY, 1, 0):  # the blocks that stay on the card, beside the room for one at work and the next
        monkeypatch.setattr(CardBlock, "stay", lambda block, held=held: stay(block) if block.number < held else block.leave())
        sent.clear()
        fits.append(_fit(store, covariate, target[:, None], training[:, None], tmp_path / f"held{held}", 3, trait_types=(kind,), budget=_cuda_budget(1)))
        assert min(sent, default=EVERY) == held
    for fit in fits[1:]:
        np.testing.assert_array_equal(fit.scoring[0].coefficients, fits[0].scoring[0].coefficients)
        np.testing.assert_array_equal(fit.scoring[0].posterior_draws.shift, fits[0].scoring[0].posterior_draws.shift)
        np.testing.assert_array_equal(fit.scoring[0].alpha, fits[0].scoring[0].alpha)
        np.testing.assert_array_equal(fit.noise_variance, fits[0].noise_variance)
