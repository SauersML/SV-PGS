"""Stage 0 with its products on a card (``store_block_source.compute_product_statistics``) against the processors'."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from sv_pgs import store_block_source
from sv_pgs.memory_broker import memory_scope
from sv_pgs.shared_codes import TrainingCodes
from sv_pgs.packed_genotypes import PackedGenotypes
from sv_pgs.store_block_source import TrainingSet, compute_product_statistics
from tests.budgets import cpu_budget, cuda_budget
from tests.stores import statistics_of
from tests.test_product_statistics import WORKSPACE, _problem


@pytest.mark.cuda
@pytest.mark.parametrize(("width", "share"), [(32, 1.0), (8192, 1.0), (32, 0.6)])
def test_a_card_finds_the_processors_records_scores_and_sizes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, width: int, share: float) -> None:
    """One chromosome's only record is constant, so one block has no tile. The card gives back every place it held codes in. With a
    ``share`` below 1 the statistics are those of some of the people whom the codes hold."""
    store, training, covariates, targets = _problem(tmp_path / "store", 5)
    monkeypatch.setattr(store_block_source, "BLOCK_RECORDS", width)
    codes, counted = TrainingCodes(store, np.arange(store.n_variants), training), np.random.default_rng(8).random(training.size) < share
    host = statistics_of(store, codes, covariates, targets, 1, cpu_budget(), WORKSPACE, counted)
    budget = cuda_budget(1 << 33, host_bytes=1 << 31)
    with memory_scope(budget) as broker:
        card = statistics_of(store, codes, covariates, targets, 1, budget, WORKSPACE, counted)
        assert not [lease for lease in broker.leases if lease.cache]
    for name in ("active_rows", "means", "scales", "block_boundaries", "chromosome_starts"):
        np.testing.assert_array_equal(getattr(card, name), getattr(host, name))
    for name in ("kept", "group", "sign"):
        np.testing.assert_array_equal(getattr(card.ties, name), getattr(host.ties, name))
    assert card.ties.kept.shape[0] < card.active_rows.shape[0] < store.n_variants
    np.testing.assert_allclose(card.score, host.score, rtol=0.0, atol=1e-10)
    np.testing.assert_allclose(card.square_columns, host.square_columns, rtol=1e-5)
    np.testing.assert_allclose(card.diagonal, host.diagonal, rtol=1e-12)
    store.close()


@pytest.mark.cuda
def test_all_sets_of_people_go_by_genotypes_that_are_sent_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """And each has to the bit what it has by itself, though the records that vary are others."""
    store, training, covariates, targets = _problem(tmp_path / "store", 5)
    monkeypatch.setattr(store_block_source, "BLOCK_RECORDS", 32)
    codes, rng, send, sent = TrainingCodes(store, np.arange(store.n_variants), training), np.random.default_rng(8), PackedGenotypes._send, []
    sets = [TrainingSet(rng.random(training.size) < share, covariates, targets, seed) for seed, share in enumerate((2.0, 0.6, 0.02))]
    budget = cuda_budget(1 << 33, host_bytes=1 << 31)
    with memory_scope(budget):
        alone = [statistics_of(store, codes, own.covariates, own.targets, own.seed, budget, WORKSPACE, own.counted) for own in sets]
        monkeypatch.setattr(PackedGenotypes, "_send", lambda packed, piece, beside: (sent.append(piece.start), send(packed, piece, beside)))
        together = list(compute_product_statistics(store, codes, sets, budget, WORKSPACE))
    assert len(sent) == len(set(sent)) > 1 and len({own.active_rows.size for own in alone}) > 1
    for one, beside in zip(alone, together, strict=True):
        for name in ("active_rows", "means", "scales", "score", "diagonal", "square_columns"):
            np.testing.assert_array_equal(getattr(beside, name), getattr(one, name), err_msg=name)
    store.close()
