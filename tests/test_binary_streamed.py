"""The streamed full-data route's binary trait (``full_data_fit`` with ``binary_likelihood``'s sites): the
weighted dual solve against dense algebra, the streamed fixed point's predictor moments and joint fixed point, and the public fit end to end (calibrated probabilities, the deployment prevalence's offset, held-out ranking).
Synthetic data only: machinery checks, never accuracy."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from scipy import optimize, stats
from scipy.special import expit

from all_of_us.held_out_comparison import auc_components
from sv_pgs import fit_model
from sv_pgs.artifact import predict
from sv_pgs.config import TraitType
from sv_pgs.dosage_store import DosageStore
from tests.budgets import cpu_budget
from tests.stores import TRAINING, trait_request, trait_store, write_store


def _labels(genetic: np.ndarray, covariate: np.ndarray, seed: int) -> np.ndarray:
    generator = np.random.default_rng(seed)
    eta = -0.8 + 2.0 * genetic / np.std(genetic) + 0.3 * covariate
    return (generator.random(genetic.shape[0]) < expit(eta)).astype(float)


def test_the_public_binary_fit_calibrates_and_ranks(tmp_path: Path) -> None:
    store, covariate, _targets, genetic = trait_store(tmp_path / "store", 7)
    labels = _labels(genetic, covariate, 7)
    samples = store.n_samples
    training = np.arange(samples) < TRAINING

    model = fit_model.fit(trait_request(store, covariate, labels, training, tmp_path / "work", trait_types=(TraitType.BINARY,)))
    assert model.scoring[0].trait_type == TraitType.BINARY
    assert model.certificate["noise_gain"][0] <= 0.5 / fit_model.DRAW_COUNT
    prediction = predict(model, store, np.arange(samples), covariate[:, None], cpu_budget())
    chance = prediction.predictive_mean[:, 0]
    assert np.all((chance > 0.0) & (chance < 1.0))
    # Calibration in the large on the training rows: no draw enters a risk.
    assert float(chance[training].mean()) == pytest.approx(float(labels[training].mean()), abs=1e-4)
    held_out = ~training
    assert auc_components(labels[held_out], chance[held_out]).auc > 0.5 + 0.5 * (auc_components(labels[held_out], genetic[held_out]).auc - 0.5)


def _rare_disease(people: int, variants: int, share: float, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(allele counts [people, variants], covariates, genetic value, outcome) of a disease that a share ``share`` of people have: variants in
    linkage disequilibrium in runs of 20, frequencies from 0.002 to 0.5, and a genetic variance of pi^2 / 3 on the log odds."""
    generator = np.random.default_rng(seed)
    cut = stats.norm.isf(np.exp(generator.uniform(np.log(0.002), np.log(0.5), variants)))
    counts = np.zeros((people, variants), dtype=np.int8)
    for _copy in range(2):
        value = generator.normal(size=people)
        for column in range(variants):
            fresh = generator.normal(size=people)
            value = fresh if column % 20 == 0 else 0.9 * value + np.sqrt(1.0 - 0.81) * fresh
            counts[:, column] += value > cut[column]
    causal = generator.choice(variants, max(20, variants // 100), replace=False)
    spread = counts.std(axis=0)
    spread[spread == 0.0] = 1.0
    genetic = ((counts[:, causal] - counts[:, causal].mean(axis=0)) / spread[causal]) @ generator.normal(size=causal.size)
    genetic *= np.sqrt(np.pi**2 / 3.0) / genetic.std()
    covariates = generator.normal(size=(people, 3))
    odds = genetic + 0.3 * covariates[:, 0]
    level = optimize.brentq(lambda c: expit(c + odds).mean() - share, -40.0, 20.0)
    return counts, covariates, genetic, (generator.random(people) < expit(level + odds)).astype(float)


def test_a_disease_with_one_case_in_a_hundred_ends_with_a_fit(tmp_path: Path) -> None:
    """Eight cases among 1,000 people and 1,000 variants. From the likelihood's own curvature at the prevalence, the start until December
    2026, a solve put someone at log odds of 1e10, and the trait had no fit."""
    counts, covariates, _genetic, outcome = _rare_disease(1500, 1000, 0.01, 2)
    training = np.arange(1500) < 1000
    assert outcome[training].sum() == 8
    write_store(tmp_path / "store", [{"chr22": 1000 * counts.T.astype(np.int64)}])
    store = DosageStore.open(tmp_path / "store")
    model = fit_model.fit(trait_request(
        store, covariates[:, 0], outcome, training, tmp_path / "work", trait_types=(TraitType.BINARY,), covariates=covariates,
        covariate_names=("a", "b", "c"), covariate_columns=np.ones((1, 3), dtype=bool),
    ))
    assert not model.failed
    prediction = predict(model, store, np.arange(1500), covariates, cpu_budget())
    chance = prediction.predictive_mean[:, 0]
    assert np.all((chance > 0.0) & (chance < 1.0)) and np.ptp(prediction.genetic.means[:, 0]) > 0.0
    assert float(chance[training].mean()) == pytest.approx(float(outcome[training].mean()), abs=0.005)
