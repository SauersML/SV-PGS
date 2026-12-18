"""Measured traits of the same people whose effects are sums over common sources (``PieceChains.relate``): each source is drawn as one ordinary trait, and together they have the posterior of all traits at once."""
from __future__ import annotations

import numpy as np
import pytest

from sv_pgs.piece_chains import PieceChains
from sv_pgs.visits import NO_EFFECT
from tests.test_piece_chains import assert_same, chains_over, linked_problem, model_of, read

TRAITS = 3


def related(seed: int, joint: int, ancestry: bool = True) -> dict:
    """``linked_problem`` with three traits in place of one, their chance errors correlated. A trait's effects are what the traits before it pass on, what it passes on itself and what is its own: six sources, normal effects of
    different sizes. ``joint``: so many times all six."""
    problem, rng = linked_problem(seed, ancestry), np.random.default_rng(seed + 100)
    weight = np.array([[0.0, 0.0, 0.0], [0.8, 0.0, 0.0], [-0.5, 0.6, 0.0]])
    column = np.hstack([np.linalg.inv(np.eye(TRAITS) - weight), np.eye(TRAITS)])  # [traits, sources]
    root = np.array([[1.0, 0.0, 0.0], [0.6, 0.7, 0.0], [-0.3, 0.5, 0.9]])
    errors, covariates, factor, design = root @ root.T, problem["covariates"], problem["factors"][0], problem["projected"][0]
    sources, members = column.shape[1], design.shape[1]
    variance = np.exp(rng.normal(-3.0, 0.5, (sources, members)))
    truth = rng.standard_normal((sources, members)) * np.sqrt(variance)
    noise = rng.standard_normal((len(design), TRAITS)) @ root.T
    outcomes = design @ truth.T @ column.T + noise - covariates @ (factor @ (factor.T @ (covariates.T @ noise)))
    precise = np.linalg.inv(errors)
    said = np.einsum("te,tu,ue->e", column, precise, column)
    # One node for each class, the size of an effect in the record's own scale: so the posterior is normal and has a closed form.
    models = {
        source: (model_of(problem | {"grid": np.zeros((1, 2, 1)), "log_density": np.zeros((1, 2, 1)), "log_scale": np.log(variance[source])[:, None], "residuals": np.zeros((1, len(design)))}), joint)
        for source in range(sources)
    }
    owner, copy = np.divmod(np.arange(sources * joint), joint)
    return problem | dict(
        models=models, column=column, precise=precise, said=said, outcomes=outcomes, variance=variance, owner=owner, noise=1.0 / said[owner],
        relatives=(np.arange(sources) * joint)[None] + copy[:, None], passed=((column.T @ precise @ column) / said[None])[owner],
        partner=np.where(owner < TRAITS, owner + TRAITS, -1),  # what a trait passes on, and what is its own
    )


def turned(problem: dict, effect: np.ndarray) -> np.ndarray:
    """The residuals of all chains with the effects as they are held [chains, n]."""
    joint, sources = len(effect) // problem["said"].size, problem["said"].size
    held = effect.reshape(sources, joint, -1).astype(np.float64)
    left = problem["outcomes"][None] - np.einsum("pj,ecj,te->cpt", problem["projected"][0], held, problem["column"], optimize=True)
    return (np.einsum("cpt,tu,ue->ecp", left, problem["precise"], problem["column"], optimize=True) / problem["said"][:, None, None]).reshape(sources * joint, -1)


def begun(problem: dict, exchanged: bool = True) -> PieceChains:
    chains = chains_over(problem, problem["models"], sets=problem["owner"], passes=2, seed=5)
    chains.relate(problem["relatives"], problem["passed"], problem["partner"] if exchanged else np.full(len(problem["partner"]), -1), turned(problem, chains.effect))
    return chains


@pytest.mark.parametrize("ancestry", [False, True])
def test_the_residuals_are_those_of_all_sources_as_they_are_held(ancestry: bool) -> None:
    """Every step of one source has reached the others' residuals, inside a piece and among the people."""
    problem = related(1, 4, ancestry)
    chains = begun(problem)
    for _read in range(3):
        residuals = read(chains, problem, problem["noise"])
        np.testing.assert_allclose(residuals, turned(problem, chains.effect), atol=2e-5)
        assert np.all(np.abs(chains.effect).max(axis=1) > 0.0)


@pytest.mark.parametrize("exchanged", [False, True])
@pytest.mark.parametrize("ancestry", [False, True])
def test_the_sources_have_the_posterior_of_all_traits_at_once(ancestry: bool, exchanged: bool) -> None:
    problem = related(2, 64, ancestry)
    chains, design, column, precise = begun(problem, exchanged), problem["projected"][0], problem["column"], problem["precise"]
    sources, members = problem["variance"].shape
    information = np.kron(column.T @ precise @ column, design.T @ design) + np.diag(1.0 / problem["variance"].ravel())
    covariance = np.linalg.inv(information)
    mean = covariance @ (column.T @ precise @ problem["outcomes"].T @ design).ravel()
    for _read in range(30):
        read(chains, problem, problem["noise"])
    kept = []
    for _read in range(150):
        read(chains, problem, problem["noise"])
        kept.append(chains.effect.reshape(sources, -1, members).transpose(1, 0, 2).reshape(-1, sources * members).astype(np.float64))
    of_chain = np.mean(kept, axis=0)  # [joint chains, sources x members]
    error = of_chain.std(axis=0, ddof=1) / np.sqrt(len(of_chain))
    assert np.abs((of_chain.mean(axis=0) - mean) / error).max() < 4.5
    drawn = np.concatenate(kept)
    away = np.square(drawn - mean).reshape(len(kept), len(of_chain), -1).mean(axis=0) / np.diag(covariance)
    assert np.abs((away.mean(axis=0) - 1.0) / (away.std(axis=0, ddof=1) / np.sqrt(len(away)))).max() < 4.5
    # What two sources know of each other at the same record: the more one has, the less is left for the other.
    first, second = np.arange(members), np.arange(members) + TRAITS * members
    both = ((drawn[:, first] - mean[first]) * (drawn[:, second] - mean[second])).reshape(len(kept), len(of_chain), -1).mean(axis=0)
    assert np.abs((both.mean(axis=0) - covariance[first, second]) / (both.std(axis=0, ddof=1) / np.sqrt(len(both)))).max() < 4.5


def test_relatives_that_pass_nothing_on_have_the_bits_that_each_has_alone() -> None:
    problem = related(3, 3)
    together, alone = (chains_over(problem, problem["models"], sets=problem["owner"], passes=2, seed=9) for _which in range(2))
    begin = turned(problem, together.effect)
    itself = (problem["relatives"] == np.arange(len(problem["owner"]))[:, None]).astype(np.float64)
    together.relate(problem["relatives"], itself, np.full(len(begin), -1), begin)
    alone.relate(np.arange(len(begin))[:, None], np.ones((len(begin), 1)), np.full(len(begin), -1), begin)
    for _read in range(3):
        for chains in (together, alone):
            read(chains, problem, problem["noise"])
    assert_same(together, alone)


def test_only_chains_that_name_each_other_are_related() -> None:
    problem = related(4, 2)
    chains = chains_over(problem, problem["models"], sets=problem["owner"], passes=1, seed=1)
    residuals = turned(problem, chains.effect)
    with pytest.raises(ValueError, match="one of its own relatives"):
        chains.relate(np.roll(problem["relatives"], 1, axis=0), problem["passed"], problem["partner"], residuals)
    with pytest.raises(ValueError, match="takes its own steps once"):
        chains.relate(problem["relatives"], 2.0 * problem["passed"], problem["partner"], residuals)
    with pytest.raises(ValueError, match="with another one of its relatives"):
        chains.relate(problem["relatives"], problem["passed"], problem["owner"], residuals)
    chains.relate(problem["relatives"], problem["passed"], problem["partner"], residuals)
    with pytest.raises(ValueError, match="also changes the residuals of the others"):
        chains.resize(np.ones(len(residuals)), residuals)


CHANCES = 0.02, 0.06
"""How often a record has an effect in the first and in the second of two sources."""


def two_sources(strength: float, joint: int, reads: int, exchanged: bool) -> np.ndarray:
    """One trait with two sources, of which either gives it a record's effect, in full. One record's effect is ``strength`` standard errors from 0. Which sources have an effect there [2, joint chains, reads]."""
    problem, rng = linked_problem(6), np.random.default_rng(7)
    design, noise = problem["projected"][0], rng.standard_normal(len(problem["covariates"]))
    noise -= noise.mean()
    clear = design[:, 5]
    outcome = noise + clear * (strength / np.sqrt(clear @ clear) - clear @ noise / (clear @ clear))
    owner, copy = np.divmod(np.arange(2 * joint), joint)
    models = {
        source: (model_of(problem | {
            "grid": np.tile([NO_EFFECT, np.log(0.05)], (1, 2, 1)), "log_density": np.tile(np.log([1.0 - chance, chance]), (1, 2, 1)), "log_scale": np.zeros((8, 1)), "residuals": outcome[None],
        }), joint) for source, chance in enumerate(CHANCES)
    }
    chains = chains_over(problem, models, sets=owner, passes=1, seed=8)
    chains.relate(np.array([0, joint])[None] + copy[:, None], np.ones((2 * joint, 2)), np.where((owner == 0) & exchanged, 1, -1), np.tile(outcome, (2 * joint, 1)))
    found = np.empty((2, joint, reads), dtype=bool)
    for turn in range(reads):
        read(chains, problem, np.ones(2 * joint))
        found[:, :, turn] = chains.effect[:, 5].reshape(2, joint) != 0.0
    return found


def test_a_clear_effect_changes_its_source_as_often_as_the_chances_say() -> None:
    """Which of the two sources has it the labels can't say, only how often each has one. Without an exchange it stays where it was found first."""
    first, second = two_sources(6.0, 64, 200, True)[:, :, 20:]
    alone = first != second
    odds = CHANCES[0] * (1.0 - CHANCES[1]) / (CHANCES[1] * (1.0 - CHANCES[0]))
    share = np.sum(first & alone, axis=1) / np.sum(alone, axis=1)
    assert np.all(first | second)
    assert abs(share.mean() - odds / (1.0 + odds)) < 4.5 * share.std(ddof=1) / np.sqrt(share.size)
    first, second = two_sources(6.0, 64, 200, False)[:, :, 20:]
    alone = (first != second)[:, 1:] & (first != second)[:, :-1]
    assert not np.any(alone & (first[:, 1:] != first[:, :-1]))
