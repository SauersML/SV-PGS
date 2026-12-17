"""Rounds in windows end where passes over the genotypes end, whatever the directions leave out."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from sv_pgs import window_rounds
from sv_pgs.full_data_fit import _sweep_each
from sv_pgs.host_sweep import CpuPanelKernels
from sv_pgs.window_rounds import Laws, Members, Problem, _crowding, _laws_of_means, _messages, climbed, cohort_windows, divergence, laws_at, open_gains, swept, wide_records, wide_rows
from tests.test_full_data_fit import _two_trait_oracle
from tests.test_linked_effects import _tile


def _by_panels(oracle):
    """The oracle's sweeps as they are without windows: every record's product from the genotypes, one panel after the other."""
    oracle._kernels = CpuPanelKernels()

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
    if shared > 1.0:  # then no record is exact either: every record stands for itself in the windows' form
        monkeypatch.setattr(window_rounds, "_WIDE", np.inf)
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
    climb = climbed(problem, members, begin, alone, before, after, outcome, records @ alone.mean, 1e-6)
    share, law = climb.share, climb.laws
    assert 0.0 < share < 1.0
    around = [bound(laws(alone.mean * other)) for other in (share - 0.02, share, share + 0.02)]
    assert around[1] > max(around[0], around[2]) and around[1] > bound(begin)
    np.testing.assert_allclose(law.mean, share * alone.mean, rtol=1e-10, atol=1e-300)


PEOPLE = 400


def _far_reaching(count: int, reach: int, seed: int) -> np.ndarray:
    """Records in stretches of ``reach`` that share most of what they are, beside LD between neighbours."""
    generator = np.random.default_rng(seed)
    shared = np.repeat(generator.standard_normal((PEOPLE, -(-count // reach))), reach, axis=1)[:, :count]
    values = generator.standard_normal((PEOPLE, count))
    for record in range(1, count):
        values[:, record] = 0.6 * values[:, record - 1] + 0.8 * values[:, record]
    values = 0.95 * shared + 0.31 * values
    return values - values.mean(axis=0)


def _windows_of(records: np.ndarray):
    tile, covariates = _tile(records), np.ones((PEOPLE, 1))
    windows = cohort_windows(SimpleNamespace(blocks=lambda: iter([(0, records.shape[1], tile)])), covariates, [0])
    return windows, tile, covariates


@pytest.mark.parametrize("reach", [20, 100, 300])
def test_windows_that_move_together_are_held_back_by_their_links(monkeypatch: pytest.MonkeyPatch, reach: int) -> None:
    monkeypatch.setattr(window_rounds, "WINDOW", 20)
    windows, generator = _windows_of(_far_reaching(300, reach, 11))[0], np.random.default_rng(13)
    starts, count = windows.starts, windows.ranks.size
    own = [slice(starts[1][window], starts[1][window + 1]) for window in range(count)]
    beside = [windows.beside[starts[2][window]:starts[2][window + 1]].reshape(windows.joined[window], windows.ranks[window]).astype(np.float64) for window in range(count)]
    joint = np.eye(int(windows.ranks.sum()))
    for first in range(count):
        between = np.eye(windows.ranks[first])
        for last in range(first + 1, count):
            between = between @ beside[last]
            joint[own[first], own[last]], joint[own[last], own[first]] = between, between.T
    assert np.linalg.eigvalsh(joint)[0] > -1e-6
    directions, around = generator.standard_normal(joint.shape[0]), np.empty(joint.shape[0])
    _messages(np.array([0, count]), windows.ranks, windows.joined, starts[1], starts[2], windows.beside, directions, around)
    others = joint.copy()
    for part in own:
        others[part, part] = 0.0
    np.testing.assert_allclose(around, others @ directions, atol=1e-5)
    every, along = _crowding([overlap.astype(np.float32) for overlap in beside])
    for colour in range(2):
        together = np.concatenate([np.arange(own[window].start, own[window].stop) for window in range(colour, count, 2)])
        held = -joint[np.ix_(together, together)]
        begin = 0
        for window in range(colour, count, 2):
            place = slice(begin, begin := begin + windows.ranks[window])
            held[place, place] += (1.0 + every[window]) * np.eye(windows.ranks[window]) + along[window] @ along[window].T
        assert np.linalg.eigvalsh(held)[0] > -count * window_rounds._LINKED
    np.testing.assert_array_equal(windows.crowding, every)
    # Stretches longer than two windows are held back where they are shared, and hardly elsewhere.
    print("HELD", reach, "in all directions", every.max(), "along the shared", max(np.square(shared).sum(axis=0).max(initial=0.0) for shared in along), "kept", windows.shares, "of", windows.ranks)
    assert (max(np.square(shared).sum(axis=0).max(initial=0.0) for shared in along) > 1.0) == (reach > 20)


@pytest.mark.parametrize("prior", [1e-5, 1e-3, 1e-1])
@pytest.mark.parametrize("reach", [20, 100, 300])
def test_rounds_reach_the_one_top_where_ld_goes_past_the_neighbours(monkeypatch: pytest.MonkeyPatch, reach: int, prior: float) -> None:
    """With one variance for all effects the bound has one top, the ridge solution, from weak effects to a thousand times what the data say."""
    monkeypatch.setattr(window_rounds, "WINDOW", 20)
    _reach_the_top(_far_reaching(300, reach, 11), prior)


@pytest.mark.parametrize("prior", [1e-5, 1e-3, 1e-1])
def test_rounds_reach_the_one_top_beside_windows_without_directions(monkeypatch: pytest.MonkeyPatch, prior: float) -> None:
    monkeypatch.setattr(window_rounds, "WINDOW", 20)
    records = _far_reaching(300, 100, 11)
    bare = [0, 3, 4, 9, 14]
    for window in bare:
        records[:, 20 * window:20 * (window + 1)] = 0.0
    windows = _windows_of(records)[0]
    assert np.flatnonzero(windows.ranks == 0).tolist() == bare and not (windows.crowding + windows.shares)[bare].any() and (windows.crowding + windows.shares).any()
    _reach_the_top(records, prior)


@pytest.mark.parametrize("prior", [1e-3, 1e-1])
def test_records_that_the_chosen_people_do_not_carry_are_not_linked(monkeypatch: pytest.MonkeyPatch, prior: float) -> None:
    """The directions come from every other person here; a third of the records varies among the others alone."""
    monkeypatch.setattr(window_rounds, "WINDOW", 20)
    monkeypatch.setattr(window_rounds, "_PEOPLE", PEOPLE // 2)
    chosen = np.linspace(0, PEOPLE - 1, PEOPLE // 2).astype(np.int64)
    records, unseen = np.random.default_rng(17).standard_normal((PEOPLE, 300)), np.arange(0, 300, 3)
    records[np.ix_(chosen, unseen)] = 0.7  # any one value: the covariates take it out but for rounding
    records -= records.mean(axis=0)
    windows = _windows_of(records)[0]
    np.testing.assert_allclose(windows.left[unseen], 1.0)
    links = [windows.beside[low:high] for low, high in zip(windows.starts[2][:-1], windows.starts[2][1:])]
    assert max(np.abs(link).max(initial=0.0) for link in links) < 0.9
    _reach_the_top(records, prior)


def test_a_round_that_keeps_the_last_direction_needs_fewer(monkeypatch: pytest.MonkeyPatch) -> None:
    """One stretch over fifteen windows and a wide prior: how the windows share what all their records have in common is known a thousand times less well than its sum."""
    monkeypatch.setattr(window_rounds, "WINDOW", 12)
    records = _far_reaching(180, 180, 11)
    alone, together = (_reach_the_top(records, 1e-1, together) for together in (False, True))
    assert together < 0.6 * alone


def _reach_the_top(records: np.ndarray, prior: float, together: bool = True) -> int:
    """Rounds from no effects to the ridge solution, each with the last one's direction where ``together``: how many it takes."""
    count, noise, generator, tolerance = records.shape[1], 0.8, np.random.default_rng(12), 1e-4
    outcome = records @ (np.sqrt(min(prior, 1e-3)) * generator.standard_normal(count)) + np.sqrt(noise) * generator.standard_normal(PEOPLE)
    outcome -= outcome.mean()
    windows, tile, covariates = _windows_of(records)
    members = Members(np.arange(count), np.asarray(windows.edges), np.arange(count), np.ones(count))
    problem = Problem(np.zeros((1, 1)), np.array([[np.log(prior)]]), np.zeros(count), np.zeros(count, dtype=np.int64), np.sum(records**2, axis=0), noise)
    found = np.empty((6, count))
    _laws_of_means(np.zeros(count), np.zeros(count), members.record, problem.squares, noise, problem.log_density, problem.grid, problem.log_scale, problem.classes, found)
    laws, residual, bounds, gain, climb = Laws(*found), outcome, [], np.inf, None
    for _round in range(400):
        products = records.T @ residual
        missing = np.array([record for record in wide_records(windows, members, problem, laws).tolist() if record not in windows.remainders], dtype=np.int64)
        work = wide_rows(None, [(windows, covariates, missing)])
        work.block(0, count, tile, {}, {})
        windows.remainders.update(work.answers()[0])
        end, moved, _visits = swept(windows, members, problem, laws, products, tolerance, climb)
        image = records @ moved
        climb = climbed(problem, members, laws, end, products, records.T @ (residual - image), residual, image, tolerance, climb if together else None)
        laws, residual = climb.laws, climb.residual
        apart, weighted, _sizes = divergence(problem, laws, members.record)
        bounds.append(-0.5 * (residual @ residual + weighted) / noise - apart)
        gain = bounds[-1] - bounds[-2] if len(bounds) > 1 else np.inf
        if gain <= tolerance and open_gains(problem, members, laws, records.T @ residual).sum() <= tolerance:
            break
    top = np.linalg.solve(records.T @ records / noise + np.eye(count) / prior, records.T @ outcome / noise)
    rest = outcome - records @ top
    best = -0.5 * (rest @ rest + weighted) / noise - 0.5 * float(top @ top) / prior - (apart - 0.5 * float(laws.mean @ laws.mean) / prior)
    print(f"ROUNDS prior {prior}: {len(bounds)} rounds, {best - bounds[-1]:.3g} nats below the top")
    assert np.all(np.diff(bounds) > -1e-8)
    assert best - bounds[-1] < 0.05
    return len(bounds)


def test_a_move_through_a_valley_to_a_higher_end_is_taken() -> None:
    """One record whose data say .3: from the narrow mode of a sparse prior to the wide one the bound falls before it rises."""
    count, people, noise = 1, 1200, 1.0
    grid = np.array([[-16.0, -2.0]])
    density = np.log(np.array([[0.9999, 0.0001]]))
    record = np.random.default_rng(3).standard_normal((people, count))
    record -= record.mean(axis=0)
    problem = Problem(density, grid, np.zeros(count), np.zeros(count, dtype=np.int64), np.sum(record**2, axis=0), noise)
    members = Members(np.zeros(1, dtype=np.int64), np.array([0, 1]), np.zeros(1, dtype=np.int64), np.ones(1))
    outcome = 0.3 * record[:, 0]

    def laws(mean):
        found = np.empty((6, count))
        _laws_of_means(np.array([mean]), np.zeros(count), members.record, problem.squares, noise, problem.log_density, problem.grid, problem.log_scale, problem.classes, found)
        return Laws(*found)

    begin, end = laws(1e-6), laws(0.31)
    before, after = record.T @ (outcome - record @ begin.mean), record.T @ (outcome - record @ end.mean)
    climb = climbed(problem, members, begin, end, before, after, outcome - record @ begin.mean, record @ (end.mean - begin.mean), 1e-6)
    share, law = climb.share, climb.laws
    assert 0.9 < share <= 1.0 and abs(law.mean[0] - 0.3) < 0.01


def test_a_round_without_a_rise_stays_and_anchors_the_next() -> None:
    """From the best mean of a record alone, a move away from it: nothing on the line is higher."""
    record = np.random.default_rng(3).standard_normal((PEOPLE, 1))
    problem = Problem(np.zeros((1, 1)), np.array([[-2.0]]), np.zeros(1), np.zeros(1, dtype=np.int64), np.sum(record**2, axis=0), 1.0)
    members = Members(np.zeros(1, dtype=np.int64), np.array([0, 1]), np.zeros(1, dtype=np.int64), np.ones(1))
    outcome = 0.3 * record[:, 0]
    begin, away, back = (laws_at(problem, members, np.array([mean]), np.zeros(1)) for mean in (0.25, 0.1, 0.28))
    residual, climb = outcome - record @ begin.mean, None
    for end, share, anchor in ((away, 0.0, 1.0), (away, 0.0, 2.0), (away, 0.0, 4.0), (back, None, 0.0)):
        climb = climbed(problem, members, begin, end, record.T @ residual, record.T @ (outcome - record @ end.mean), residual, record @ (end.mean - begin.mean), 1e-6, climb)
        assert climb.anchor == anchor
        assert climb.share == share if share is not None else climb.share > 0.0
        if share == 0.0:
            np.testing.assert_array_equal(climb.laws.mean, begin.mean)
            np.testing.assert_array_equal(climb.residual, residual)


def test_anchored_visits_lead_up_from_any_state(monkeypatch: pytest.MonkeyPatch) -> None:
    """Near copies under a sparse prior, with the effect on a wrong one: visits can end behind a valley, on a line that starts downhill; anchored ones can't."""
    monkeypatch.setattr(window_rounds, "WINDOW", 4)
    monkeypatch.setattr(window_rounds, "_WIDE", np.inf)
    count, down = 12, 0
    for seed in range(60):
        generator = np.random.default_rng(seed)
        records = np.sqrt(0.99) * generator.standard_normal((PEOPLE, 1)) + 0.1 * generator.standard_normal((PEOPLE, count))
        records -= records.mean(axis=0)
        outcome = 0.3 * records[:, generator.integers(count)] + generator.standard_normal(PEOPLE)
        outcome -= outcome.mean()
        windows = _windows_of(records)[0]
        problem = Problem(np.log([[0.9999, 0.0001]]), np.array([[-16.0, -2.0]]), np.zeros(count), np.zeros(count, dtype=np.int64), np.sum(records**2, axis=0), 1.0)
        members = Members(np.arange(count), np.asarray(windows.edges), np.arange(count), np.ones(count))
        start = np.zeros(count)
        start[generator.integers(count)] = generator.choice([-1.0, 1.0]) * 0.25
        laws = laws_at(problem, members, start, np.zeros(count))
        products = records.T @ (outcome - records @ laws.mean)
        slope = products + problem.squares * laws.mean - laws.shift
        assert open_gains(problem, members, laws, products).sum() > 1e-4
        for anchor in (0.0, 1.0):
            end = swept(windows, members, problem, laws, products, 1e-4, SimpleNamespace(anchor=anchor))[0]
            rise = float((end.mean - laws.mean) @ slope)
            down += anchor == 0.0 and rise < 0.0
            assert anchor == 0.0 or rise > 0.0, f"seed {seed}: {rise}"
    print("LED DOWN without an anchor", down, "of 60")
