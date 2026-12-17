"""The host's sweeps over pieces (``piece_sweeps``) against the dense sweep on each model's own projected design."""
from __future__ import annotations

import copy
import dataclasses
import gc
import tracemalloc
from typing import Any

import numba
import numpy as np
import pytest

from sv_pgs import piece_sweeps
from sv_pgs.code_products import CodeBlockTile
from sv_pgs.device_sweep import MOMENTS
from sv_pgs.dual_solve import DualTileSource
from sv_pgs.mean_field import _node_term, law_moments
from sv_pgs.memory_broker import HOST, MemoryBroker
from sv_pgs.piece_sweeps import Pieces, PieceSweeps, _Tables, _TablesOfSome, entering, swept_bytes
from sv_pgs.shared_crosses import WHOLE, cross_bytes, crosses
from tests.test_sweep_models import host_reference, sweep_problem

_PIECE = 50  # blocks of 84, 54 and 108 members: pieces of 50 and shorter ones


@pytest.fixture(autouse=True)
def pieces_of_50_members(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(piece_sweeps, "PIECE", _PIECE)


class Source(DualTileSource):
    """What the tables of correlations are kept for."""


def made(seed: int, **options):
    return sweep_problem(np, seed, **options)


def part_of(problem, model: int, pieces: Pieces, mean=None, residual=None, nodes=None):
    members = problem["group"].shape[0]
    return entering(
        pieces, masks=problem["masks"][[model]], residuals=(problem["residuals"][model] if residual is None else residual)[None].copy(), factors=[problem["factors"][model]],
        columns=np.arange(problem["covariates"].shape[1]), classes=problem["classes"],
        log_density=problem["log_density"][[model], :, :nodes], grid=problem["grid"][[model], :, :nodes], log_scale=problem["log_scale"][:, [model]],
        squares=problem["squares"][:, [model]], mean=(np.zeros(members) if mean is None else mean)[:, None],
        shift=np.zeros((members, 1)),
    )


def sweeps_of(problem, parts, source=None) -> PieceSweeps:
    return PieceSweeps(source or Source(), problem["group"], problem["sign"], problem["covariates"], parts)


def swept(sweeps, problem, models):
    sweeps.begin(problem["noise"][list(models)])
    for (start, _stop), tile in zip(problem["bounds"], problem["tiles"], strict=True):
        sweeps.step(start, tile)
    return sweeps.end()


def objective(problem, model, residual, totals) -> float:
    return float((residual @ residual + totals[1]) / (2.0 * problem["noise"][model]) + totals[0])


def dense(problem, model, order, state, residual):
    """One dense sweep of ``state`` and ``residual``, copies: what it leaves."""
    state, residual = {name: values.copy() for name, values in state.items()}, residual.copy()
    host_reference(problem, model, order, state, residual)
    return state, residual


def dense_visits(problem, model, pieces, order, state, residual):
    """A dense sweep that goes over each piece as often as it pays, in ``state`` and ``residual``: (its totals, each visit's passes)."""
    totals, passes = np.zeros(3), []
    for first, last in zip(pieces.bounds, pieces.bounds[1:]):
        own, gains = {name: values[first:last] for name, values in state.items()}, [np.inf]
        while True:
            before = own["mean"].copy()
            divergence, weighted_variance, _residual_square, sizes = host_reference(problem, model, order[first:last], own, residual)
            gains.append(float(np.sum((own["mean"] - before) ** 2 / own["variance"])) / 2.0)
            if gains[-1] <= sum(gains[1:]) / (piece_sweeps._PRODUCTS + len(gains) - 1) or gains[-1] >= gains[-2]:
                break
        totals += divergence, weighted_variance, sizes
        passes.append(len(gains) - 1)
    return totals, passes


def assert_nothing_left_to_gain(problem, model, moments, residual, within: float) -> None:
    """A dense sweep from here moves no mean by more than ``within`` of its law's standard deviation."""
    order = np.concatenate(problem["member_blocks"])
    state, _residual = dense(problem, model, order, {name: moments[name][order, 0] for name in MOMENTS}, residual)
    assert np.max(np.abs(state["mean"] - moments["mean"][order, 0]) / np.sqrt(state["variance"])) < within


def test_pieces_hold_their_members_in_one_order_whatever_the_visits() -> None:
    rng = np.random.default_rng(2)
    blocks = [np.arange(120), np.arange(120, 150), np.arange(150, 150)]
    visits = [np.concatenate([rng.permutation(run) for run in np.split(members, range(_PIECE, members.size, _PIECE))]) for members in blocks]
    own, other = Pieces(blocks), Pieces(visits)
    assert own.key == other.key and own.of_block == [3, 1, 0] and own.bounds.tolist() == [0, 50, 100, 120, 150]
    np.testing.assert_array_equal(own.members, np.arange(150))
    for first, last in zip(other.bounds, other.bounds[1:]):
        np.testing.assert_array_equal(other.members[first:last][other.turns[first:last]], np.concatenate(visits)[first:last])
    assert Pieces([rng.permutation(120), *blocks[1:]]).key != own.key


@pytest.mark.parametrize("samples", [300, 2_500])
def test_with_everybody_and_no_covariate_in_the_model_a_sweep_is_the_dense_one(samples: int) -> None:
    """There the table is the model's own, but for the 16 bits of its entries. Each model ends its passes over a piece by its own gains."""
    problem = made(3, samples=samples, everybody=True)
    order, pieces = np.concatenate(problem["member_blocks"]), Pieces(problem["member_blocks"])
    sweeps = sweeps_of(problem, [part_of(problem, model, pieces) for model in (0, 1)])
    states = [{name: np.zeros(order.size) for name in MOMENTS} for _model in range(2)]
    dense_residuals = [problem["residuals"][model].copy() for model in range(2)]
    passes: list[list[int]] = [[], []]
    for _sweep in range(3):
        residuals, totals = swept(sweeps, problem, (0, 1))
        for model in range(2):
            expected_totals, made_here = dense_visits(problem, model, pieces, order, states[model], dense_residuals[model])
            passes[model] += made_here
            moments = sweeps.moments(slice(model, model + 1))
            for name in MOMENTS:
                expected = states[model][name]
                np.testing.assert_allclose(moments[name][order, 0], expected, rtol=1e-3, atol=1e-4 * np.max(np.abs(expected)), err_msg=name)
            np.testing.assert_allclose(residuals[model], dense_residuals[model], atol=1e-4 * np.linalg.norm(dense_residuals[model]))
            assert totals[model] == pytest.approx(expected_totals, rel=1e-4)
    assert passes[0] != passes[1] and max(passes[0]) > 1


TABLES = {
    "own": lambda table: table,
    "none": lambda table: np.diag(np.diagonal(table)),
    "opposite": lambda table: np.where(np.eye(table.shape[0], dtype=bool), table, -table),
    "too much": lambda table: np.clip(3.0 * table, -(2**15 - 1), 2**15 - 1).astype(np.int16),
}


@pytest.mark.parametrize(("table", "collinear"), [*((table, 0.0) for table in sorted(TABLES)), ("own", 1e-6)])
@pytest.mark.parametrize("model", [0, 2])
def test_no_sweep_makes_a_model_worse_and_the_end_is_a_fixed_point_whatever_the_table(monkeypatch: pytest.MonkeyPatch, table: str, collinear: float, model: int) -> None:
    """``collinear``: a covariate is nearly one of the records, whose correlations in the table are then far from those beside the covariates."""
    made_of, shortened = piece_sweeps.correlations, []
    monkeypatch.setattr(piece_sweeps, "correlations", lambda *arguments: TABLES[table](made_of(*arguments)))
    launched = piece_sweeps.launch
    monkeypatch.setattr(piece_sweeps, "launch", lambda kernel, *arguments: (shortened.append(kernel is piece_sweeps._shorten), launched(kernel, *arguments))[1])
    problem = made(5, collinear=collinear)
    sweeps = sweeps_of(problem, [part_of(problem, model, Pieces(problem["member_blocks"]))])
    before = np.inf
    for _sweep in range(1_500):
        (residual,), (totals,) = swept(sweeps, problem, (model,))
        now = objective(problem, model, residual, totals)
        assert now <= before + 1e-11 * (abs(now) + totals[2])
        if before - now < 1e-13 * abs(now):
            break
        before = now
    assert_nothing_left_to_gain(problem, model, sweeps.moments(), residual, 1e-4)  # it stops at a gain of 1e-13 of the objective, which goes by a move's square
    # The residual carried is that of the means.
    fitted = problem["projected"][model] @ sweeps.moments()["mean"][:, 0]
    np.testing.assert_allclose(residual, problem["residuals"][model] - fitted, atol=1e-10 * np.linalg.norm(problem["residuals"][model]))
    assert any(shortened) or table not in ("none", "opposite")


def test_a_first_sweep_makes_no_model_worse_than_its_start(monkeypatch: pytest.MonkeyPatch) -> None:
    problem, made_of, lengths = made(5), piece_sweeps.correlations, []
    pieces = Pieces(problem["member_blocks"])
    for model in range(3):
        sweeps = sweeps_of(problem, [part_of(problem, model, pieces)])
        for _sweep in range(2):
            (residual,), (totals,) = swept(sweeps, problem, (model,))
        before = objective(problem, model, residual, totals)
        with monkeypatch.context() as patched:
            patched.setattr(piece_sweeps, "correlations", lambda *arguments: TABLES["opposite"](made_of(*arguments)))
            advance = PieceSweeps._advance
            patched.setattr(PieceSweeps, "_advance", lambda *arguments: (lengths.append(advance(*arguments)), lengths[-1])[1])
            again = sweeps_of(problem, [part_of(problem, model, pieces, mean=sweeps.moments()["mean"][:, 0], residual=residual)])
            (residual,), (totals,) = swept(again, problem, (model,))
        assert objective(problem, model, residual, totals) <= before + 1e-11 * (abs(before) + totals[2])
    assert min(length.min() for length in lengths) < 1.0  # going all the way would have made one worse


def one_pass(products, record, signs, table, turns, begins, ends, models, classes, squares, log_scale, log_density, grid, node_counts, noise, held, steps, laws, sums):
    """``_walk`` for steps that end anywhere: here after one pass, whatever another would gain."""
    kl, size, mean_at, variance_at, shift_at = (getattr(piece_sweeps, name) for name in ("_KL", "_SIZE", "_MEAN", "_VARIANCE", "_SHIFT"))
    for k, model in enumerate(models):
        s, moved, scratch = noise[model], np.zeros(table.shape[0]), np.empty((5, node_counts[model]))
        order = turns[k, begins[k] : ends[k]]
        for j in order:
            own, before = squares[model, j], held[model, mean_at, j]
            omega, product = own / s, signs[j] * products[record[j], k]
            h = (product - signs[j] * np.sqrt(own) * moved[j] + own * before) / s
            piece_sweeps._nodes(omega, log_scale[model, j], log_density[model, classes[model, j]], grid[model, classes[model, j]], scratch)
            normalizer, m, v = piece_sweeps._law(h, omega, scratch)
            steps[k, j] = m - before
            moved += signs[j] * np.sqrt(own) * steps[k, j] * piece_sweeps._UNIT * table[j]
            pull, shrink = h * m, 0.5 * omega * (m * m + v)
            laws[k, :, j] = 0.0
            laws[k, kl, j], laws[k, size, j] = pull - shrink - normalizer, abs(pull) + shrink + abs(normalizer)
            laws[k, mean_at, j], laws[k, variance_at, j], laws[k, shift_at, j] = m, v, h
            sums[k, 0] = (0.0 if j == order[0] else sums[k, 0]) + laws[k, kl, j] - held[model, kl, j] + 0.5 * omega * (v - held[model, variance_at, j]) - steps[k, j] * product / s
        d, omegas = steps[k, order], squares[model, order] / s
        sums[k, 1], sums[k, 2] = omegas @ d**2, (signs[order] * np.sqrt(squares[model, order]) * d) @ moved[order] / s
        sums[k, 3] = np.sum(laws[k, size, order]) + np.sum(np.abs(d * signs[order] * products[record[order], k] / s))


@pytest.mark.parametrize("correlation", [0.5, -0.5])
def test_two_members_never_raise_the_objective_be_it_within_the_table_s_rounding(monkeypatch: pytest.MonkeyPatch, correlation: float) -> None:
    """Two records at the edge between a narrow node and a wide one of hardly any weight, in models that start with both in the narrow one. The table foresees
    that both cross, and is off from the models' own correlation by nearly as much as the rounding of 1,024 entries may come to. More passes would find that by
    this table only one of them stays or both go far; the bound holds for the steps of one pass as for any others."""
    monkeypatch.setattr(piece_sweeps, "_walk", one_pass)
    monkeypatch.setattr(piece_sweeps, "PIECE", 1_024)
    rng, samples, rare, wide = np.random.default_rng(21), 2_000, -400.0, 1_000.0  # the wide node's log weight and variance
    codes = rng.integers(-60, 61, (2, samples))
    codes[1] = np.where(rng.random(samples) < abs(correlation), np.sign(correlation) * codes[0], codes[1])
    means, scales = codes.mean(axis=1), codes.std(axis=1)
    design = ((codes - means[:, None]) / scales[:, None]).T
    own = float(design[:, 0] @ design[:, 1]) / samples
    foreseen = own - 0.015
    monkeypatch.setattr(piece_sweeps, "correlations", lambda *_arguments: np.rint(np.array([[1.0, foreseen], [foreseen, 1.0]]) / piece_sweeps._UNIT).astype(np.int16))
    odds, share = np.linspace(0.0, 4.0, 9), wide / (1.0 + wide)  # a model each: the log odds of the wide node when the table's turn comes to a member
    shift = np.sqrt(2.0 * (odds - rare + 0.5 * np.log1p(wide)) / share)
    products = np.stack([shift, shift + foreseen * shift * share / (1.0 + np.exp(-odds))])
    residuals, models, noise = (design @ np.linalg.solve([[1.0, own], [own, 1.0]], products)).T, odds.size, np.full(odds.size, float(samples))
    part = entering(
        Pieces([np.arange(2)]), masks=np.ones((models, samples)), residuals=residuals.copy(), factors=[np.full((1, 1), samples**-0.5)] * models,
        columns=np.arange(1), classes=np.zeros(2, dtype=np.int64),
        log_density=np.tile([0.0, rare], (models, 1, 1)), grid=np.tile([-20.0, np.log(wide)], (models, 1, 1)), log_scale=np.zeros((2, models)),
        squares=np.full((2, models), float(samples)), mean=np.zeros((2, models)), shift=np.zeros((2, models)),
    )
    sweeps, lengths, advance = PieceSweeps(Source(), np.arange(2), np.ones(2), np.ones((samples, 1)), [part]), [], PieceSweeps._advance
    monkeypatch.setattr(PieceSweeps, "_advance", lambda *arguments: (lengths.append(advance(*arguments)), lengths[-1])[1])
    sweeps.begin(noise)
    held = np.stack(sweeps._models.held)
    before = np.sum(residuals**2, axis=1) / (2.0 * noise) + np.sum(held[:, piece_sweeps._KL] + 0.5 * held[:, piece_sweeps._VARIANCE], axis=1)
    sweeps.step(0, CodeBlockTile(codes.astype(np.int8), means, scales, np, 1 << 24))
    left, totals = sweeps.end()
    now = (np.sum(left**2, axis=1) + totals[:, 1]) / (2.0 * noise) + totals[:, 0]
    assert np.all(now <= before + 1e-11 * (np.abs(before) + totals[:, 2]))
    assert np.all(lengths[0] < 1.0) and np.all((lengths[0] == 0.0) == (correlation < 0.0))  # the whole way would have raised it in each model


EFFECT = 8.0


def two_copies(wide: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, np.ndarray, np.ndarray]:
    """Two copies of a record, each with half of its effect: no sweep moves them. Returned are their codes, means and scales, the residual, each one's mean, and the
    prior: next to nothing, or rarely a variance of ``wide``."""
    samples, effect, rare = 2_000, EFFECT, -8.0
    codes = np.repeat(np.random.default_rng(4).integers(-60, 61, (1, samples)), 2, axis=0)
    means, scales, share = codes.mean(axis=1), codes.std(axis=1), wide / (1.0 + wide)
    record = (codes[0] - means[0]) / scales[0]
    half, high = 0.0, effect
    for _halving in range(60):  # the mean at which each copy's law, given the other's, has just that mean
        middle = 0.5 * (half + high)
        shift = effect - middle
        found = shift * share / (1.0 + np.exp(-(rare - 0.5 * np.log1p(wide) + 0.5 * share * shift**2)))
        half, high = (middle, high) if found > middle else (half, middle)
    return codes.astype(np.int8), means, scales, record * (effect - 2.0 * half), half, np.array([[[0.0, rare]]]), np.array([[-40.0, np.log(wide)]])


def standing(codes, residual, mean, classes, log_density, grid):
    """One model with these means, its noise and squares as large as its people are many, and what sweeps it once and returns F."""
    members, samples = codes.shape
    part = entering(
        Pieces([np.arange(members)]), masks=np.ones((1, samples)), residuals=residual[None].copy(), columns=np.arange(1), factors=[np.full((1, 1), samples**-0.5)],
        classes=classes, log_density=log_density, grid=grid[None], log_scale=np.zeros((members, 1)), squares=np.full((members, 1), float(samples)),
        mean=mean[:, None].copy(), shift=np.zeros((members, 1)),
    )
    sweeps = PieceSweeps(Source(), np.arange(members), np.ones(members), np.ones((samples, 1)), [part])

    def sweep() -> float:
        sweeps.begin(np.array([float(samples)]))
        sweeps.step(0, CodeBlockTile(codes, codes.mean(axis=1), codes.std(axis=1), np, 1 << 24))
        (residual,), (totals,) = sweeps.end()
        return float(residual @ residual + totals[1]) / (2.0 * samples) + float(totals[0])

    return sweeps, sweep


@pytest.mark.parametrize("wide", [1_000.0, 0.1])
def test_a_look_leaves_the_place_where_two_copies_share_an_effect(wide: float) -> None:
    """Where a law has two far modes the objective is much lower with one of the copies having all of the effect; with one narrow mode there is nothing to look for."""
    codes, _means, _scales, left, half, log_density, grid = two_copies(wide)
    samples, tolerance = codes.shape[1], 1.0 / 128.0
    sweeps, sweep = standing(codes, left, np.full(2, half), np.zeros(2, dtype=np.int64), log_density, grid)
    first, second = sweep(), sweep()
    assert abs(first - second) < 1e-9  # by its gains a solve would end here
    held, residual = sweeps._models.held[0].copy(), sweeps._models.residuals[0].copy()
    fell = sweeps.onward(0, tolerance)
    if wide < 1.0:
        assert fell == 0.0 and sweeps.onward(0, 0.0) == 0.0 and np.array_equal(sweeps._models.held[0], held) and np.array_equal(sweeps._models.residuals[0], residual)
        return
    held, residual = sweeps._models.held[0], sweeps._models.residuals[0]
    now = float(residual @ residual) / (2.0 * samples) + float(np.sum(held[piece_sweeps._KL] + 0.5 * held[piece_sweeps._VARIANCE]))
    assert fell > tolerance and now == pytest.approx(second - fell, abs=1e-9)
    assert sweep() <= now + 1e-9
    for _sweep in range(20):
        last = sweep()
    assert last < second - 1.0 and np.ptp(sweeps.moments()["mean"][:, 0]) > 0.9 * EFFECT


@pytest.mark.parametrize("pull", [0.7, 0.0])
def test_a_look_goes_on_where_only_a_follower_s_follower_opens_the_way(pull: float) -> None:
    """A is between its narrow and its wide law and correlates with B alone. F curves upward there with B at its best, but downward, and falls by 2.2 further on,
    where C pulls at B; it falls nowhere where C doesn't."""
    samples, wide, shift = 2_000, 1_000.0, 2.4
    draws = np.random.default_rng(4).normal(size=(samples, 3))
    columns = np.linalg.qr(draws - draws.mean(axis=0))[0] @ np.linalg.cholesky(np.array([[1.0, 0.7, 0.0], [0.7, 1.0, pull], [0.0, pull, 1.0]])).T
    codes = np.rint(25.0 * samples**0.5 * columns).astype(np.int8).T
    records = (codes - codes.mean(axis=1, keepdims=True)) / codes.std(axis=1, keepdims=True)
    share = wide / (1.0 + wide)
    mean = np.array([shift * share / (1.0 + np.exp(0.5 * np.log1p(wide) - 0.5 * share * shift**2)), 0.0, 0.0])
    left = records.T @ np.linalg.solve(records @ records.T / samples, np.array([shift, 0.0, 0.0]) - mean)
    sweeps, sweep = standing(codes, left, mean, np.array([0, 1, 1]), np.zeros((1, 2, 2)), np.array([[-40.0, np.log(wide)], [np.log(9.25)] * 2]))
    first, second = sweep(), sweep()
    assert abs(first - second) < 1e-9  # by its gains a solve would end here
    held = sweeps._models.held[0].copy()
    fell = sweeps.onward(0, 1.0 / 128.0)
    if pull == 0.0:
        assert fell == 0.0 and np.array_equal(sweeps._models.held[0], held)
    else:
        assert fell > 2.0 and sweep() < second - 2.0


def test_models_that_go_on_beside_others_take_no_more_than_was_asked_for(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(piece_sweeps, "PIECE", 1_024)
    members, samples, models, source = 20_000, 2_000, 6, Source()
    zeros = np.zeros((members, models))

    def entered() -> piece_sweeps.Part:
        return entering(
            Pieces([np.arange(members)]), masks=np.ones((models, samples)), residuals=np.ones((models, samples)), factors=[np.ones((1, 1))] * models,
            columns=np.arange(1), classes=np.zeros(members, dtype=np.int64),
            log_density=np.zeros((models, 1, 2)), grid=np.zeros((models, 1, 2)), log_scale=zeros.copy(), squares=zeros, mean=zeros, shift=zeros,
        )

    def sweeps(parts) -> PieceSweeps:
        return PieceSweeps(source, np.arange(members), np.ones(members), np.ones((samples, 1)), parts)

    sweeps([entered()])  # the tables are the source's from here on
    tracemalloc.start()
    try:
        first = sweeps([entered()])
        second = sweeps([first.part([model]) for model in range(models)])
        assert all(np.shares_memory(own, other) for own, other in zip(first._models.held, second._models.held, strict=True))
        taken = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    of_all = 2 * 8 * (4 * members + 4 * samples)  # each member's column, sign and class, and the covariates
    assert 0.75 * models * swept_bytes(members, samples) < taken < models * swept_bytes(members, samples) + of_all


@pytest.mark.parametrize("size", [1e-3, 1.0, 30.0])
def test_a_law_is_found_by_its_mean(size: float) -> None:
    problem, members = made(13), 246
    mean = size * np.random.default_rng(3).standard_normal(members)
    sweeps = sweeps_of(problem, [part_of(problem, 1, Pieces(problem["member_blocks"]), mean=mean)])
    sweeps.begin(problem["noise"][[1]])
    found, scratch = sweeps.moments(), np.empty((5, problem["grid"].shape[-1]))
    np.testing.assert_array_equal(found["mean"][:, 0], mean)
    for j, kind in enumerate(problem["classes"]):
        omega = problem["squares"][j, 1] / problem["noise"][1]
        piece_sweeps._nodes(omega, problem["log_scale"][j, 1], problem["log_density"][1, kind], problem["grid"][1, kind], scratch)
        _normalizer, own, variance = piece_sweeps._law(found["shift"][j, 0], omega, scratch)
        assert abs(own - mean[j]) <= 1e-10 * (abs(mean[j]) + np.sqrt(variance)) and variance == pytest.approx(found["variance"][j, 0])


def test_members_that_go_their_whole_way_are_twice_as_many_the_next_time() -> None:
    problem = made(3, everybody=True)
    part = part_of(problem, 0, Pieces(problem["member_blocks"]))
    sweeps = sweeps_of(problem, [dataclasses.replace(part, together=np.full_like(part.together, 7))])
    for expected in (14, 28, 50, 50):
        swept(sweeps, problem, (0,))
        assert set(sweeps.part().together.ravel()) == {expected}


def test_a_source_has_one_set_of_tables_in_one_lease(monkeypatch: pytest.MonkeyPatch) -> None:
    problem, source, made_of, calls = made(14), Source(), piece_sweeps.crosses, []
    monkeypatch.setattr(piece_sweeps, "crosses", lambda *arguments: (calls.append(1), made_of(*arguments))[1])
    people = problem["tiles"][0].host_codes.samples
    needed, broker = sum(cross_bytes(width, people) for width in (50, 34, 50, 4, 50, 50, 8)), MemoryBroker({HOST: 10**6})
    assert needed <= piece_sweeps.table_bytes(246, people)
    monkeypatch.setattr(piece_sweeps, "current_broker", lambda: broker)
    for _again in range(3):
        swept(sweeps_of(problem, [part_of(problem, 0, shuffled(problem, 1))], source), problem, (0,))
        assert broker.held(HOST) == needed and len(calls) == 7
    del source
    gc.collect()
    assert broker.held(HOST) == 0
    broker.capacities[HOST] = needed - 1
    with pytest.raises(MemoryError, match="correlations within pieces"):
        sweeps_of(problem, [part_of(problem, 0, Pieces(problem["member_blocks"]))])


def test_a_fixed_point_of_the_dense_sweep_is_one_here() -> None:
    problem = made(5)
    order = np.concatenate(problem["member_blocks"])
    for model in range(3):
        state, residual = {name: np.zeros(order.size) for name in MOMENTS}, problem["residuals"][model].copy()
        for _sweep in range(1_500):
            before = state["mean"].copy()
            host_reference(problem, model, order, state, residual)
            if np.max(np.abs(state["mean"] - before)) < 1e-13:
                break
        mean = np.empty(order.size)
        mean[order] = state["mean"]
        sweeps = sweeps_of(problem, [part_of(problem, model, Pieces(problem["member_blocks"]), mean=mean, residual=residual)])
        swept(sweeps, problem, (model,))
        moments = sweeps.moments()
        for name in MOMENTS:
            np.testing.assert_allclose(moments[name][order, 0], state[name], atol=1e-9 * np.max(np.abs(state[name])), err_msg=name)


def test_models_with_their_own_covariates_and_classes_sweep_side_by_side_as_they_do_alone() -> None:
    """The first model has no use for the last covariate, the second none for the first but one of its own, and the third has all and other classes."""
    problem = made(11)
    generator, (samples, count) = np.random.default_rng(5), problem["covariates"].shape
    covariates = np.column_stack([problem["covariates"], generator.standard_normal(samples)])
    columns = [np.arange(count - 1), np.arange(1, count + 1), np.arange(count + 1)]
    pieces, classes = Pieces(problem["member_blocks"]), [problem["classes"], problem["classes"], problem["classes"].max() - problem["classes"]]
    parts = []
    for model, own in enumerate(columns):
        design = problem["masks"][model][:, None] * covariates[:, own]
        values, vectors = np.linalg.eigh(np.linalg.pinv(design.T @ design))
        factor = vectors * np.sqrt(np.maximum(values, 0.0))
        residual = problem["residuals"][model] - design @ (factor @ (factor.T @ (design.T @ problem["residuals"][model])))
        parts.append(dataclasses.replace(
            part_of(problem, model, pieces, residual=residual), columns=(own,), factors=(factor,), classes=(classes[model][pieces.members].astype(np.uint8),),
        ))
    source = Source()

    def swept_twice(chosen):
        sweeps = PieceSweeps(source, problem["group"], problem["sign"], covariates, [copy.deepcopy(parts[model]) for model in chosen])  # they take over what they get
        for _sweep in range(2):
            residuals, totals = swept(sweeps, problem, chosen)
        return [(residuals[row], totals[row], sweeps.moments(slice(row, row + 1))) for row in range(len(chosen))]

    beside = [0, 1, 2, 2, 0, 1, 1, 0, 2]  # more than the lanes of one instruction, and some that are left over
    for model, found in zip(beside, swept_twice(beside), strict=True):
        assert_same(found, swept_twice([model])[0])
        design = problem["masks"][model][:, None] * covariates[:, columns[model]]
        assert np.max(np.abs(design.T @ found[0])) < 1e-8 * np.linalg.norm(design)


def test_a_model_s_step_has_the_same_bits_whichever_models_and_covariates_are_moved_with_it() -> None:
    """So also where only some models of a sweep take back a part of their steps, and where all that are moved happen to have the same covariates."""
    generator, samples, models = np.random.default_rng(12), 2_500, 11
    covariates = np.column_stack([np.ones(samples), generator.standard_normal((samples, 5))])
    chosen = [np.arange(4)] * 3 + [np.sort(generator.choice(6, size, replace=False)) for size in (1, 2, 3, 4, 5, 6, 4, 2)]
    image, carried = generator.standard_normal((2, samples, models))
    weights = generator.random((samples, models)) * (generator.random((samples, models)) < 0.8)
    owns, counts, factors = np.full((models, 6), -1), np.array([own.size for own in chosen]), np.zeros((models, 6, 6))
    for model, own in enumerate(chosen):
        owns[model, : own.size] = own
        factors[model, : own.size, : own.size] = np.linalg.cholesky(np.linalg.inv(covariates[:, own].T @ (weights[:, [model]] * covariates[:, own])))

    def moved(which):
        own, tasks = owns[which], -(-samples // piece_sweeps._SAMPLES)
        shared, left = np.where((own == own[0]).all(axis=0), own[0], -1), np.ascontiguousarray(carried[:, which])
        curvature, sums = np.empty((2, len(which)))
        piece_sweeps._move(
            np.ascontiguousarray(image[:, which]), left, np.ascontiguousarray(weights[:, which]), covariates, shared, own, counts[which], factors[which],
            np.empty((tasks, 6, len(which))), np.empty((tasks, 2, len(which))), curvature, sums,
        )
        return left, curvature, sums

    together = moved(list(range(models)))
    for which in ([0, 1, 2], [1, 4, 9], [8, 3, 10, 0, 5], *([model] for model in range(models))):
        for found, expected in zip(moved(which), together, strict=True):
            np.testing.assert_array_equal(found, expected[..., which])
    for model, own in enumerate(chosen):
        weight, design = weights[:, model], covariates[:, own]
        line = image[:, model] - design @ np.linalg.solve(design.T @ (weight[:, None] * design), design.T @ (weight * image[:, model]))
        np.testing.assert_allclose(together[0][:, model], carried[:, model] - weight * line, atol=1e-10)
        assert together[1][model] == pytest.approx(weight @ line**2) and together[2][model] == pytest.approx(together[0][:, model].sum(), abs=1e-9)


def assert_same(found, expected) -> None:
    for own, other in zip(found, expected, strict=True):
        if isinstance(own, dict):
            assert_same([own[name] for name in MOMENTS], [other[name] for name in MOMENTS])
        else:
            np.testing.assert_array_equal(own, other)


def runs(problem, chosen, count, source=None):
    """``count`` sweeps of (model, pieces, nodes) side by side: each one's residual, totals and moments after each."""
    sweeps = sweeps_of(problem, [part_of(problem, model, pieces, nodes=nodes) for model, pieces, nodes in chosen], source)
    found = []
    for _sweep in range(count):
        residuals, totals = swept(sweeps, problem, [model for model, _pieces, _nodes in chosen])
        found.append([(residuals[row], totals[row], sweeps.moments(slice(row, row + 1))) for row in range(len(chosen))])
    return sweeps, found


def shuffled(problem, seed: int) -> Pieces:
    rng = np.random.default_rng(seed)
    return Pieces([np.concatenate([rng.permutation(run) for run in np.split(np.sort(members), range(_PIECE, members.size, _PIECE))]) for members in problem["member_blocks"]])


def test_a_model_is_the_same_to_the_bit_whichever_stand_beside_it_in_whatever_order_and_lattice() -> None:
    problem = made(7)
    chosen = [(model, shuffled(problem, seed), nodes) for model, seed, nodes in ((0, 1, None), (2, 2, 31), (1, 3, 24), (2, 4, None), (0, 5, 31), (2, 1, 24), (1, 1, None), (0, 2, None), (2, 9, None))]
    _sweeps, together = runs(problem, chosen, 3)
    for row, one in enumerate(chosen):
        _own, alone = runs(problem, [one], 3)
        for beside, own in zip(together, alone):
            assert_same(beside[row], own[0])


def test_a_model_goes_on_to_the_bit_beside_others() -> None:
    problem, source = made(8), Source()
    chosen = [(model, shuffled(problem, seed), None) for model, seed in ((2, 1), (0, 2), (1, 3))]
    _whole, expected = runs(problem, chosen, 4, source)
    first, _found = runs(problem, chosen, 2, source)
    beside, _found = runs(problem, [(2, shuffled(problem, 6), 24)], 1, source)
    sweeps = sweeps_of(problem, [beside.part(), first.part([2]), first.part(slice(0, 2))], source)
    for number in (2, 3):
        residuals, totals = swept(sweeps, problem, (2, 1, 2, 0))
        for row, at in ((1, 2), (2, 0), (3, 1)):
            assert_same((residuals[row], totals[row], sweeps.moments(slice(row, row + 1))), expected[number][at])


def test_a_sweep_has_the_same_bits_on_any_number_of_threads() -> None:
    problem, workers = made(9, samples=2_500), numba.get_num_threads()
    if workers == 1:
        pytest.skip("needs more than one Numba worker")
    chosen = [(model, shuffled(problem, model), None) for model in range(3)]
    _sweeps, several = runs(problem, chosen, 2)
    numba.set_num_threads(1)
    try:
        _sweeps, one = runs(problem, chosen, 2)
    finally:
        numba.set_num_threads(workers)
    for left, right in zip(several, one):
        for found, expected in zip(left, right):
            assert_same(found, expected)


def test_a_model_that_is_not_finite_leaves_the_others_alone() -> None:
    problem = made(10)
    chosen = [(0, shuffled(problem, 1), None), (1, shuffled(problem, 2), None)]
    _sweeps, expected = runs(problem, chosen, 1)
    problem["residuals"][1, 3] = np.inf
    _sweeps, found = runs(problem, chosen, 1)
    assert_same(found[0][0], expected[0][0])
    assert not np.isfinite(found[0][1][0]).all()


def test_a_trait_s_own_people_have_one_table_however_it_is_made(monkeypatch: pytest.MonkeyPatch) -> None:
    """From their products, kept or made again where there is no room for them, and from everybody's less the missing people's."""
    problem, rng = made(14), np.random.default_rng(3)
    codes, pieces = problem["tiles"][0].host_codes, Pieces([np.arange(40), np.arange(40, 70)])
    rows, size = [np.array([*range(39), 4]), np.arange(40, 70)], cross_bytes(39, codes.samples)  # two members are one record

    def tables_of(own: Any) -> list[np.ndarray]:
        for piece, of_piece in enumerate(rows):
            own.of(piece, codes, of_piece)
        return [own.table(piece) for piece in (0, 1, 0, 1)]

    for having in (0.95, 0.5, 0.05):
        some = np.where(rng.random(codes.samples) < having, WHOLE, 0).astype(np.int32)
        for found, kept in zip(tables_of(_TablesOfSome(_Tables(pieces), some)), tables_of(_Tables(pieces, some)), strict=True):
            np.testing.assert_array_equal(found, kept)
    shares = np.rint(WHOLE * rng.uniform(0.1, 1.0, codes.samples)).astype(np.int32)
    expected, broker = tables_of(_Tables(pieces, shares)), MemoryBroker({HOST: size})
    monkeypatch.setattr(piece_sweeps, "current_broker", lambda: broker)
    own = _Tables(pieces, shares)
    for _again in range(2):  # room for the first piece, and then somebody takes that too
        for found, table in zip(tables_of(own), expected, strict=True):
            np.testing.assert_array_equal(found, table)
        assert broker.held(HOST) == size and broker.reclaimable(HOST) == size
        with broker.reserve(HOST, size, "something that a fit can't do without"):
            np.testing.assert_array_equal(own.table(0), expected[0])
            assert broker.reclaimable(HOST) == 0
    del own
    assert broker.held(HOST) == 0


def test_the_table_has_every_record_s_correlation() -> None:
    tile = made(11, samples=2_500)["tiles"][0]
    expected = np.corrcoef(tile.host_codes.columns(np.arange(70)), rowvar=False)
    table = piece_sweeps.correlations(crosses(tile.host_codes))
    np.testing.assert_allclose(table * piece_sweeps._UNIT, expected, atol=0.5 * piece_sweeps._UNIT + 1e-7)
    workers = numba.get_num_threads()
    try:
        numba.set_num_threads(1)
        np.testing.assert_array_equal(piece_sweeps.correlations(crosses(tile.host_codes)), table)
    finally:
        numba.set_num_threads(workers)


def test_people_count_in_a_table_by_their_weights() -> None:
    """Some not at all, also for a record that doesn't vary among the others: it has no correlation, whatever it has over everybody."""
    generator, samples = np.random.default_rng(15), 2_500
    codes, some = generator.integers(-127, 128, (6, samples)).astype(np.int8), generator.random(samples) < 0.3
    codes[2, some], codes[4, some] = codes[1, some], 90
    rows = CodeBlockTile(codes, codes.mean(axis=1), codes.std(axis=1), np, 1 << 24).host_codes
    table, varies = piece_sweeps.correlations(crosses(rows, piece_sweeps.shares_of(some.astype(np.float64)))), np.array([0, 1, 2, 3, 5])
    expected = np.corrcoef(codes[varies][:, some].astype(np.float64))
    np.testing.assert_allclose(table[np.ix_(varies, varies)] * piece_sweeps._UNIT, expected, atol=0.5 * piece_sweeps._UNIT + 1e-7)
    assert table[1, 2] == round(1.0 / piece_sweeps._UNIT) and not table[4, varies].any() and not table[varies, 4].any()
    assert piece_sweeps.shares_of(np.full(samples, 0.3)) is None
    weights = np.where(some, 0.2, 0.002) * generator.uniform(0.5, 1.0, samples)
    covariance = np.cov(codes, aweights=weights)
    expected = covariance / np.sqrt(np.outer(np.diagonal(covariance), np.diagonal(covariance)))
    table = piece_sweeps.correlations(crosses(rows, piece_sweeps.shares_of(weights))) * piece_sweeps._UNIT
    np.testing.assert_allclose(table, expected, atol=0.01)
    np.testing.assert_array_equal(table, table.T)


def test_a_record_that_does_not_vary_has_no_correlation_whatever_its_value() -> None:
    """Its sums are exact, so what is left of its variance is rounding, and that is no correlation of one unit."""
    generator, samples = np.random.default_rng(14), 2_500
    codes = generator.integers(-127, 128, (6, samples)).astype(np.int8)
    codes[1], codes[3], codes[4] = 37, 0, -127
    codes[5] = codes[0]
    table = piece_sweeps.correlations(crosses(CodeBlockTile(codes, codes.mean(axis=1), np.ones(6), np, 1 << 24).host_codes))
    assert table[0, 5] == table[0, 0] == round(1.0 / piece_sweeps._UNIT)
    np.fill_diagonal(table, 0)
    constant = np.array([1, 3, 4])
    assert not table[constant].any() and not table[:, constant].any()


def test_exponentials_are_right_to_the_last_digits() -> None:
    values = np.concatenate([-np.geomspace(1e-300, 700.0, 5_001), [0.0, 0.3, -5_000.0, -np.inf, np.nan]])
    found = values.copy()
    piece_sweeps._exponentials(found, np.empty(values.size))
    np.testing.assert_allclose(found[:-3], np.exp(values[:-3]), rtol=1e-15)
    assert np.all((0.0 <= found[-3:-1]) & (found[-3:-1] < 1e-300)) and np.isnan(found[-1])


@pytest.mark.parametrize("omega", [0.0, 1e-9, 1.0, 1e5, 1e12])
@pytest.mark.parametrize("h", [0.0, 1.0, -300.0, 1e6])
@pytest.mark.parametrize("log_scale", [-300.0, 0.0, 9.0])
def test_a_law_is_that_of_its_nodes_one_by_one(omega: float, h: float, log_scale: float) -> None:
    grid, density = np.linspace(-24.0, 2.0, 67), np.log(np.random.default_rng(6).dirichlet(np.ones(67)))
    density[5] = -np.inf
    variance, scratch, terms = np.exp(log_scale + grid), np.empty((5, 67)), np.empty((2, 67))
    h *= min(1.0, np.sqrt(omega + 1.0 / variance[-1]))
    for node in range(67):
        terms[:, node] = _node_term(variance[node], log_scale + grid[node], omega, density[node])
    expected = law_moments(h, terms[0], terms[1], np.empty(67))
    piece_sweeps._nodes(omega, log_scale, density, grid, scratch)
    # The moments go by the nodes' distances from the mean, which are no more exact than the mean is.
    _normalizer, mean, variance, _third, _fourth = expected
    spread = np.sqrt(variance)
    rounding = 1e-13 + 16.0 * np.finfo(np.float64).eps * abs(mean) / spread
    sizes = np.array([1.0, spread, variance])
    # A sweep needs no moment beyond the variance.
    error = np.abs(np.subtract(piece_sweeps._law(h, omega, scratch), expected[:3]))
    assert np.all(error <= 1e-9 * np.abs(expected[:3]) + rounding * sizes), (error, expected)


def test_blocks_out_of_place_are_refused() -> None:
    problem = made(12)
    sweeps = sweeps_of(problem, [part_of(problem, 0, Pieces(problem["member_blocks"]))])
    sweeps.begin(problem["noise"][:1])
    with pytest.raises(ValueError, match="where the sweep's pieces place it"):
        sweeps.step(5, problem["tiles"][0])
    sweeps.begin(problem["noise"][:1])
    sweeps.step(0, problem["tiles"][0])
    with pytest.raises(ValueError, match="before its last block"):
        sweeps.end()
    with pytest.raises(ValueError, match="the same pieces"):
        sweeps_of(problem, [part_of(problem, 0, pieces) for pieces in (Pieces(problem["member_blocks"]), Pieces([np.arange(246)]))])


def test_members_that_a_look_leaves_out_hide_no_way_down() -> None:
    """They change how the objective curves by no more than the tolerance, in any direction of the wide laws. The first problem is one by hand: A alone is wide and
    correlates with B only, and there is a way down only because C pulls at B."""
    rng, tolerance, left_out = np.random.default_rng(3), 0.5 / 64, 0
    problems = [(np.array([[1.0, 0.7, 0.0], [0.7, 1.0, 0.7], [0.0, 0.7, 1.0]]), np.array([1.3, 0.95, 0.95]))]
    for _problem in range(50):
        columns = rng.normal(size=(400, 40))
        for column in range(1, columns.shape[1]):
            columns[:, column] = 0.9 * columns[:, column - 1] + np.sqrt(1.0 - 0.9**2) * columns[:, column]
        amplitudes = rng.uniform(0.0, 0.97, columns.shape[1])
        amplitudes[rng.choice(columns.shape[1], 2, replace=False)] = rng.uniform(1.05, 1.4, 2)
        problems.append((np.corrcoef(columns, rowvar=False), amplitudes * rng.choice([-1.0, 1.0], columns.shape[1])))
    for number, (correlations, amplitudes) in enumerate(problems):
        table = np.rint(correlations / piece_sweeps._UNIT).astype(np.int16)
        form = piece_sweeps._UNIT * table * np.outer(amplitudes, amplitudes)
        np.fill_diagonal(form, 1.0)
        wide = np.abs(amplitudes) > 1.0
        chosen, rest = np.flatnonzero(wide), np.flatnonzero(~wide)
        led, _follow, own, _left = piece_sweeps._led(table, amplitudes, chosen, rest, np.zeros(amplitudes.shape[0]), tolerance)
        true = form[np.ix_(chosen, chosen)] - form[np.ix_(chosen, rest)] @ np.linalg.solve(form[np.ix_(rest, rest)], form[np.ix_(rest, chosen)])
        hidden = np.linalg.eigvalsh(own - true)
        assert -1e-10 <= hidden[0] and hidden[-1] <= 2.0 * tolerance + 1e-10
        left_out += rest.size - led.size
        if number == 0:
            assert true[0, 0] < -0.2 and own[0, 0] < -0.2
    assert left_out > 0
