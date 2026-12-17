"""A fit that no longer gets anywhere ends and says so. It doesn't repeat the same round until its passes or its time are spent."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from sv_pgs import full_data_fit
from sv_pgs.dosage_store import DosageStore
from sv_pgs.dual_solve import DualGaussian, StreamedDualSource
from sv_pgs.genotype_statistics import DosageStoreTileSource, compute_genotype_statistics
from sv_pgs.scale_mixture_ep import MixtureHyperparameters, scale_mixture_prior
from sv_pgs.store_block_source import StoreGenotypeBlockSource
from tests.budgets import cpu_budget
from tests.stores import WORKSPACE_BYTES, all_codes, write_store
from tests.test_full_data_fit import _two_trait_oracle


def test_a_solve_whose_rounds_change_nothing_ends(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """From the fourth round on every round leaves all values as they were, with a little more still open than a solve may leave. The next round
    would be the same again: seen at 100,000 people, 1,700 rounds with the same bound and the same open value, until the time was up."""
    monkeypatch.setattr(full_data_fit, "SOLVE_PASSES", 200)
    oracle_of, starts, _statistics, _prior = _two_trait_oracle(tmp_path)
    oracle, rounds, last = oracle_of([0]), [], {}
    round_of = oracle._sweeps

    def standing_still(requests):
        rounds.append(1)
        if len(rounds) <= 3:
            last.update(round_of(requests))
        elif hasattr(oracle, "_open"):  # what a round itself measures as open
            oracle._open[:] = 1.2 * 0.5 / oracle.draw_count
        return dict(last)

    monkeypatch.setattr(oracle, "_sweeps", standing_still)
    oracle(starts[:1])
    assert len(rounds) < 30, f"{len(rounds)} rounds; refusals: {oracle.refusals}"


def near_copies(root: Path, seed: int, group: int = 3, close: float = 0.98, wide: float = 0.003):
    """2,000 people and 240 records in groups of near copies, two effects in every fourth group, and a prior with a share ``wide`` on large
    effects. The oracle begins with each effect on a wrong copy, as where the prior or the noise has just changed. Returns it and the prior's values."""
    generator = np.random.default_rng(seed)
    people, count = 2000, 240
    base = generator.standard_normal((people, count // group))
    for column in range(1, base.shape[1]):
        base[:, column] = 0.4 * base[:, column - 1] + np.sqrt(1.0 - 0.16) * base[:, column]
    records = np.sqrt(close) * np.repeat(base, group, axis=1) + np.sqrt(1.0 - close) * generator.standard_normal((people, count))
    truth, begin = np.zeros(count), np.zeros(count)
    for first in range(0, count, 4 * group):
        right, wrong = generator.choice(group, 2, replace=False)
        truth[first + right] = begin[first + wrong] = generator.choice([-1.0, 1.0]) * generator.uniform(0.08, 0.3)
    target = (records - records.mean(axis=0)) @ truth + generator.standard_normal(people)
    write_store(root / "store", [{"chr21": np.rint(1000.0 + 250.0 * records.T).clip(0, 2000).astype(np.int64)}])
    store, everybody = DosageStore.open(root / "store"), np.ones((people, 1))
    statistics = compute_genotype_statistics(
        DosageStoreTileSource(store, np.arange(count)), np.arange(people), everybody, target[:, None], cpu_budget(), count, root / "ld",
    )
    nodes = np.linspace(-14.0, -1.0, 14)
    prior = scale_mixture_prior(
        class_index=np.zeros(count, dtype=np.int64), log_variance_offset=np.zeros(count), annotation_design=np.zeros((count, 0)), annotation_groups=(),
        nodes=nodes, floor=nodes[0], top=nodes[-1],
    )
    density = np.full(14, 1e-10)
    density[:3], density[9:12] = (1.0 - wide) / 3, wide / 3
    coefficients = np.zeros(prior.coefficient_size)
    coefficients[: prior.pooled_size] = prior.coefficient_map[:14, : prior.pooled_size].T @ (np.log(density) - np.log(density).mean())
    source = StreamedDualSource(StoreGenotypeBlockSource.from_statistics(all_codes(store), statistics, cpu_budget(), WORKSPACE_BYTES))
    gaussian = DualGaussian(source=source, training=everybody, targets=target[:, None], covariates=everybody)
    oracle = full_data_fit._FullDataMeanField(gaussian, statistics, prior, 64, 1 << 22, 13, np.ones(1), start_mean=begin[:, None])
    return oracle, MixtureHyperparameters(coefficients, np.full(len(prior.smoothing_blocks), np.inf))


def unchanged_rounds(oracle, hyperparameters) -> tuple[int, int]:
    """The oracle's solve: its rounds, and how many in a row left the state as it was."""
    round_of, answers = oracle._sweeps, []

    def noted(requests):
        answered = round_of(requests)
        answers.append(np.full(4, np.nan) if isinstance(answered[0], FloatingPointError) else np.array(answered[0]))
        return answered

    oracle._sweeps = noted
    oracle([hyperparameters])
    row = most = 0
    for before, after in zip(answers, answers[1:]):
        row = row + 1 if np.allclose(after, before, rtol=1e-12, atol=0.0) else 0
        most = max(most, row)
    return len(answers), most
