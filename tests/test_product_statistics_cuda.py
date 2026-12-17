"""Stage 0 with its products on a card (``sv_pgs.product_statistics``) against the processors'."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from sv_pgs import product_statistics
from sv_pgs.memory_broker import memory_scope
from sv_pgs.product_statistics import compute_product_statistics
from sv_pgs.training_codes import TrainingCodes
from tests.budgets import cpu_budget, cuda_budget
from tests.test_product_statistics import WORKSPACE, _problem


@pytest.mark.cuda
@pytest.mark.parametrize(("width", "share"), [(32, 1.0), (8192, 1.0), (32, 0.6)])
def test_a_card_finds_the_processors_records_scores_and_sizes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, width: int, share: float) -> None:
    """One chromosome's only record is constant, so one block has no tile. The card gives back every place it held codes in. With a
    ``share`` below 1 the statistics are those of some of the people whom the codes hold."""
    store, training, covariates, targets = _problem(tmp_path / "store", 5)
    monkeypatch.setattr(product_statistics, "BLOCK_RECORDS", width)
    codes, counted = TrainingCodes(store, np.arange(store.n_variants), training), np.random.default_rng(8).random(training.size) < share
    host = compute_product_statistics(store, codes, covariates, targets, tmp_path / "host", 1, cpu_budget(), WORKSPACE, counted)
    budget = cuda_budget(1 << 33, host_bytes=1 << 31)
    with memory_scope(budget) as broker:
        card = compute_product_statistics(store, codes, covariates, targets, tmp_path / "card", 1, budget, WORKSPACE, counted)
        assert not [lease for lease in broker.leases if lease.cache]
    for name in ("active_rows", "means", "scales", "block_of_reduced"):
        np.testing.assert_array_equal(getattr(card, name), getattr(host, name))
    for name in ("kept_indices", "original_to_reduced", "signs"):
        np.testing.assert_array_equal(getattr(card.tie_map, name), getattr(host.tie_map, name))
    assert card.tie_map.kept_indices.shape[0] < card.active_rows.shape[0] < store.n_variants
    assert card.ld.block_count == host.ld.block_count
    for index in range(host.ld.block_count):
        mine, theirs = card.ld.block(index), host.ld.block(index)
        np.testing.assert_allclose(mine.projected_score, theirs.projected_score, rtol=0.0, atol=1e-10)
        np.testing.assert_allclose(mine.covariate_cross, theirs.covariate_cross, rtol=0.0, atol=1e-10)
        np.testing.assert_allclose(card.ld.square_columns(index), host.ld.square_columns(index), rtol=1e-5)
    np.testing.assert_allclose(card.ld.ld_diagonal(), host.ld.ld_diagonal(), rtol=1e-12)
    store.close()
