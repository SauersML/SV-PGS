"""The posterior draws (``sv_pgs.posterior_sweeps``) against the exact posterior of a few records."""
from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pytest

from sv_pgs.artifact import load_model
from sv_pgs.cli import main
from sv_pgs.data import InputError
from sv_pgs.draw_laws import SweptDraws
from sv_pgs.posterior_sweeps import (
    CHAINS,
    TOTAL_RATIO,
    TOTAL_SPREAD,
    TYPE_SPREAD,
    Drawn,
    Sweeps,
    Trait,
    _traits_at_once,
)
from tests.stores import TRAINING, trait_store

PEOPLE, RECORDS = 400, 7
KIND = np.array([0, 0, 1, 0, 1, 0, 0])


def genotypes(rng: np.random.Generator) -> np.ndarray:
    """Signed codes of RECORDS variants: the second and the third are near copies of the first, the third with its alleles exchanged."""
    dosage = rng.binomial(2, rng.uniform(0.15, 0.5, RECORDS)[:, None], (RECORDS, PEOPLE)).astype(float)
    for copy, turned in ((1, False), (2, True)):
        dosage[copy] = np.where(rng.random(PEOPLE) < 0.99, dosage[0], rng.binomial(2, 0.3, PEOPLE))
        dosage[copy] = 2.0 - dosage[copy] if turned else dosage[copy]
    return np.rint(127.0 * dosage - 127.0).astype(np.int8)


def exact(columns: np.ndarray, trait: Trait, points: int) -> dict[str, np.ndarray]:
    """The posterior moments: every choice of the records' nodes, on a grid of both types' levels and the logarithm of the noise."""
    held = columns.T * trait.weights
    cross = held @ trait.covariates
    gram = held @ columns - cross @ trait.inverse @ cross.T
    along = trait.covariates.T @ (trait.weights * trait.response)
    score = held @ trait.response - cross @ trait.inverse @ along
    whole = float(trait.weights @ trait.response**2 - along @ trait.inverse @ along)
    centre = np.log(TOTAL_RATIO * (trait.noise if trait.degrees else np.pi**2 / 3.0) / np.sum(np.exp(trait.log_density) * trait.variance))
    prior = np.linalg.inv(TOTAL_SPREAD**2 * np.ones((2, 2)) + TYPE_SPREAD**2 * np.eye(2))
    levels = np.linspace(centre - 9.0, centre + 9.0, points)
    noises = np.log(trait.noise) + np.linspace(-0.5, 0.5, points) if trait.degrees else np.zeros(1)
    states = np.array(list(itertools.product(range(trait.variance.shape[1]), repeat=RECORDS)))
    chances = trait.log_density[np.arange(RECORDS), states].sum(axis=1)
    fitted = trait.variance[np.arange(RECORDS), states]
    weights, moments = [], []
    for first, second in itertools.product(levels, levels):
        level = np.array([first, second])
        spread = fitted * np.exp(level[KIND])
        for log_noise in noises:
            noise = np.exp(log_noise)
            core = gram / noise + np.array([np.diag(1.0 / row) for row in spread])
            covariance = np.linalg.inv(core)
            mean = covariance @ score / noise
            height = chances - 0.5 * np.log(spread).sum(axis=1) + 0.5 * np.linalg.slogdet(covariance)[1] + 0.5 * mean @ score / noise
            height += -0.5 * trait.degrees * log_noise - (0.5 * whole / noise if trait.degrees else 0.0) - 0.5 * (level - centre) @ prior @ (level - centre)
            weights.append(height)
            square = np.einsum("sii->si", covariance) + mean**2
            product = covariance[:, 0, 1] + mean[:, 0] * mean[:, 1]
            moments.append(np.column_stack([mean, square, product, np.tile(np.r_[level, level**2, log_noise], (states.shape[0], 1))]))
    weights, moments = np.concatenate(weights), np.concatenate(moments)
    weights = np.exp(weights - weights.max())
    return {"moments": weights @ moments / weights.sum()}


def moments_of(drawn: Drawn) -> tuple[np.ndarray, np.ndarray]:
    """The same moments over all draws, and their standard errors from the chains, which are independent."""
    effects = drawn.effects.astype(np.float64)
    levels, noise = drawn.levels[drawn.settled :], np.log(drawn.noise[drawn.settled :])
    chains = []
    for chain in range(CHAINS):
        own, level = effects[:, chain::CHAINS], levels[:, chain]
        chains.append(np.concatenate([own.mean(axis=1), (own**2).mean(axis=1), [(own[0] * own[1]).mean()], level.mean(axis=0), (level**2).mean(axis=0), [noise[:, chain].mean()]]))
    return np.mean(chains, axis=0), np.std(chains, axis=0, ddof=1) / np.sqrt(CHAINS)


@pytest.fixture(scope="module")
def problem() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[Trait]]:
    """One quantitative trait whose noise is learned and one with weights and a noise that is known, on the same people."""
    rng = np.random.default_rng(3)
    codes = genotypes(rng)
    means, scales = codes.mean(axis=1), codes.std(axis=1)
    columns = ((codes - means[:, None]) / scales[:, None]).T
    covariates = np.column_stack([np.ones(PEOPLE), rng.standard_normal(PEOPLE)])
    variance = np.tile(np.array([2e-4, 2e-2]), (RECORDS, 1)) * np.exp(rng.normal(0.0, 0.3, RECORDS))[:, None]
    log_density = np.log(np.tile(np.array([0.7, 0.3]), (RECORDS, 1)))
    signal = columns @ np.array([0.22, 0.0, 0.0, 0.1, -0.12, 0.0, 0.0])
    training = rng.random(PEOPLE) < 0.9
    response = np.where(training, signal + covariates @ [0.3, 0.2] + rng.standard_normal(PEOPLE), 0.0)
    weights = np.where(training, rng.uniform(0.05, 0.25, PEOPLE), 0.0)
    weighted = np.where(training, 2.0 * signal + 0.5 + rng.standard_normal(PEOPLE) / np.sqrt(np.where(training, weights, 1.0)), 0.0)
    start = np.zeros(RECORDS)
    traits = [
        Trait(training.astype(float), response, covariates, 1.0, float(training.sum() - 2), log_density, variance, start),
        Trait(weights, weighted, covariates, 1.0, 0.0, log_density, 20.0 * variance, start),
    ]
    return codes, means, scales, columns, traits


def test_the_draws_have_the_exact_posterior_s_moments(problem: tuple) -> None:
    codes, means, scales, columns, traits = problem
    drawn = Sweeps(codes, means, scales, KIND, traits, seed=5).draw(settling=50, apart=1, draws=600 * CHAINS)
    for trait, own in zip(traits, drawn):
        wanted, (found, error) = exact(columns, trait, 25)["moments"], moments_of(own)
        assert np.all(np.abs(found - wanted) <= 6.0 * error + 0.002 * np.abs(wanted)), np.column_stack([wanted, found, error]).round(5).tolist()
        assert own.mixing < 1.05


def test_the_same_seed_gives_the_same_draws(problem: tuple) -> None:
    codes, means, scales, _columns, traits = problem
    first, again, other = (Sweeps(codes, means, scales, KIND, traits, seed=seed).draw(settling=2, apart=1, draws=CHAINS) for seed in (5, 5, 6))
    np.testing.assert_array_equal(first[0].effects, again[0].effects)
    assert not np.array_equal(first[0].effects, other[0].effects)


def test_chains_that_all_still_drift_are_not_mixed() -> None:
    """All start at one place, so a drift they share leaves their means alike; it shows between each chain's halves."""
    noise = np.random.default_rng(1).normal(0.0, 0.05, (40, CHAINS))
    empty = np.empty((0, 0))
    settled, drifting = (Drawn(empty, empty, empty, empty, np.exp(noise + course), 0) for course in (0.0, np.linspace(0.0, 1.0, 40)[:, None]))
    assert settled.mixing < 1.05 and drifting.mixing > 1.5


def test_a_host_without_room_is_told_so() -> None:
    assert _traits_at_once(1000, 2000, 2, 40, 1 << 30) > 1
    with pytest.raises(InputError, match=r"the draws need 103\.1 GB"):
        _traits_at_once(1_000_000, 100_000, 6, 40, 64_000_000_000)


def test_a_saved_model_gets_draws_and_keeps_its_scores(tmp_path: Path) -> None:
    """``fit``, ``draws`` and ``score`` on one quantitative and one yes/no trait. The draws' variance of a person's score is the exact
    one, with the fitted prior's level and the noise free, only in distribution; here it is held to the draws' own effects. A fit
    that did not converge has no variance and gets no draws."""
    store, covariate, target, _genetic = trait_store(tmp_path / "store", 7)
    people, training = store.n_samples, np.arange(store.n_samples) < TRAINING
    np.savez(
        tmp_path / "cohort.npz", research_ids=np.array([f"person{index}" for index in range(people)]), store_columns=np.arange(people),
        covariates=covariate[:, None], covariate_names=np.array(["covariate"]), covariate_columns=np.ones((2, 1), dtype=bool),
        targets=np.column_stack([target, target > np.median(target)]).astype(float), training=np.column_stack([training, training]),
        model_names=np.array(["amount", "yes"]), trait_types=np.array(["quantitative", "binary"]),
    )
    np.savez(tmp_path / "people.npz", sample_indices=np.arange(people), covariates=covariate[:, None], covariate_names=np.array(["covariate"]))
    places = {name: str(tmp_path / name) for name in ("store", "cohort.npz", "model", "drawn", "people.npz", "before.npz", "after.npz")}
    assert main(["fit", places["store"], places["cohort.npz"], places["model"]]) == 0
    assert main(["draws", places["store"], places["cohort.npz"], places["model"], places["drawn"]]) == 0
    assert main(["draws", places["store"], places["cohort.npz"], places["model"], places["drawn"]]) == 1
    for model, scores in (("model", "before.npz"), ("drawn", "after.npz")):
        assert main(["score", places[model], places["store"], places["people.npz"], places[scores]]) == 0
    with np.load(places["before.npz"]) as before, np.load(places["after.npz"]) as after:
        np.testing.assert_array_equal(before["genetic_mean"], after["genetic_mean"])
        variances = before["genetic_variance"], after["genetic_variance"]
    signed = store.read_codes(0, store.n_variants).astype(float) - 127.0
    fitted, drawn = load_model(places["model"]), load_model(places["drawn"])
    np.testing.assert_array_equal(fitted.converged, drawn.converged)
    assert fitted.converged[0]
    for index, scoring in enumerate(drawn.scoring):
        law = scoring.posterior_draws
        assert isinstance(law, SweptDraws) == drawn.converged[index]
        if not drawn.converged[index]:
            assert np.isnan(variances[1][:, index]).all()
            continue
        columns = ((signed[scoring.store_rows] - scoring.signed_means[:, None]) / scoring.signed_scales[:, None]).T
        wanted = np.mean((columns @ (law.effects - scoring.coefficients[:, None])) ** 2, axis=1)
        np.testing.assert_allclose(variances[1][:, index], wanted, rtol=1e-5)
        half = np.arange(scoring.store_rows.size) % 2 == 0
        np.testing.assert_array_equal(law.subset(half).tile(0, int(half.sum())), law.tile(0, half.size)[half])
        # The records' random weights (``effects_by_type``) are the fit's own, whatever the effects.
        np.testing.assert_array_equal(law.random_weights(0, half.size), fitted.scoring[index].posterior_draws.random_weights(0, half.size))
        print("mean variance of a person's score, the fit's own law and the draws", [float(np.mean(own[:, index])) for own in variances])
