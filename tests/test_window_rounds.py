"""Rounds in windows end where passes over the genotypes end, whatever the directions leave out."""
from pathlib import Path

import numpy as np
import pytest

from sv_pgs import window_rounds
from sv_pgs.full_data_fit import _sweep_each
from sv_pgs.window_rounds import Laws, Problem, _laws_of_means, shortened
from tests.test_full_data_fit import _two_trait_oracle


def _by_panels(oracle):
    """The oracle's sweeps as they are without windows: every record's product from the genotypes, one panel after the other."""

    def sweeps(requests):
        models = sorted(requests)
        residuals, totals = oracle.gaussian.source.together(_sweep_each, (oracle, requests))
        oracle.passes += 1
        oracle.model_passes[models] += 1
        return {model: (float(kl), float(weighted), float(residual @ residual), float(sizes)) for model, residual, (kl, weighted, sizes) in zip(models, residuals, totals)}

    return sweeps


@pytest.mark.parametrize(("shared", "window"), [(1.0, 2048), (1.0, 40), (1e9, 2048)], ids=["windows", "short windows", "no directions"])
def test_rounds_end_where_the_sweeps_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, shared: float, window: int) -> None:
    monkeypatch.setattr(window_rounds, "_SHARED", shared)
    monkeypatch.setattr(window_rounds, "WINDOW", window)
    build, starts, _statistics, _prior = _two_trait_oracle(tmp_path)
    ends = []
    for panels in (True, False):
        oracle = build([0, 1])
        oracle.directions = None
        oracle.draw_count = 100_000  # a solve then ends within 5e-6 nats
        if panels:
            oracle._round = _by_panels(oracle)
        oracle(starts)
        ends.append((oracle.elbo.copy(), oracle.mean.copy(), oracle.variance.copy(), oracle.noise.copy(), oracle.model_passes.copy()))
        for model in range(2):
            residual, = oracle._sample_residuals([model])
            assert np.linalg.norm(residual - oracle.residual[model]) <= 1e-10 * np.linalg.norm(oracle.projected_targets[model])
    (elbo, mean, variance, noise, passes), (own_elbo, own_mean, own_variance, own_noise, rounds) = ends
    print("ROUNDS", shared, window, "passes", passes, "rounds", rounds, "elbo", own_elbo - elbo, "means", np.abs(own_mean - mean).max(axis=0) / np.abs(mean).max(axis=0))
    np.testing.assert_allclose(own_elbo, elbo, rtol=0, atol=2e-5)
    np.testing.assert_allclose(own_noise, noise, rtol=5e-4)  # the bound changes with its square
    np.testing.assert_allclose(own_mean, mean, rtol=0, atol=2e-3 * np.abs(mean).max())
    np.testing.assert_allclose(own_variance, variance, rtol=0, atol=2e-3 * variance.max())


def _problem(count: int, rare: bool = False) -> Problem:
    """A prior over 25 variances; a ``rare`` one leaves nearly every effect at none, and the widest nodes e^-60 of its weight."""
    generator = np.random.default_rng(5)
    grid = np.linspace(-90.0 if rare else -14.0, -2.0, 25)[None]
    density = np.log(generator.dirichlet(np.ones(25)))[None] - (np.linspace(0.0, 60.0, 25) if rare else 0.0)
    return Problem(density, grid, generator.normal(size=count) * 0.2, np.zeros(count, dtype=np.int64), generator.uniform(200.0, 900.0, count), 0.7)


@pytest.mark.parametrize("rare", [False, True])
def test_a_law_is_found_from_its_mean(rare: bool) -> None:
    count = 400
    problem, generator = _problem(count, rare), np.random.default_rng(6)
    wanted = generator.normal(size=count) * 10.0 ** generator.uniform(-9, 0, count)
    wanted[:3] = 0.0
    found = np.empty((6, count))
    _laws_of_means(wanted, np.zeros(count), np.arange(count), problem.squares, problem.noise, problem.log_density, problem.grid, problem.log_scale, problem.classes, found)
    np.testing.assert_allclose(found[1], wanted, rtol=1e-11, atol=1e-300)
    assert np.all(found[2] > 0.0)
    assert np.array_equal(np.sign(found[0]), np.sign(wanted))


def test_a_move_that_goes_too_far_is_shortened_to_the_top_of_its_line() -> None:
    from sv_pgs.window_rounds import Members, divergence

    count, people = 60, 300
    problem, generator = _problem(count), np.random.default_rng(7)
    records = generator.standard_normal((people, count)) + 1.5 * generator.standard_normal((people, 1))
    problem = problem._replace(squares=np.sum(records**2, axis=0))
    outcome = records @ (generator.normal(size=count) * 0.05) + generator.standard_normal(people)
    members = Members(np.arange(count), np.array([0, count]), np.arange(count), np.ones(count))

    def laws(mean):
        found = np.empty((6, count))
        _laws_of_means(mean, np.zeros(count), members.record, problem.squares, problem.noise, problem.log_density, problem.grid, problem.log_scale, problem.classes, found)
        return Laws(*found)

    def bound(law):
        residual = outcome - records @ law.mean
        apart, weighted, _sizes = divergence(problem, law, members.record)
        return -0.5 * (residual @ residual + weighted) / problem.noise - apart

    begin = laws(np.zeros(count))
    # Every record takes the whole of what the data say, as if it were alone: far too much where they go together.
    alone = laws(records.T @ outcome / problem.squares)
    before, after = records.T @ outcome, records.T @ (outcome - records @ alone.mean)
    share, law = shortened(problem, members, begin, alone, before, after, outcome, records @ alone.mean, 1e-6)
    assert 0.0 < share < 1.0
    around = [bound(laws(alone.mean * other)) for other in (share - 0.02, share, share + 0.02)]
    assert around[1] > max(around[0], around[2]) and around[1] > bound(begin)
    np.testing.assert_allclose(law.mean, share * alone.mean, rtol=1e-10, atol=1e-300)
