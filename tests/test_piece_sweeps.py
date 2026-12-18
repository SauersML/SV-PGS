"""The host's sweeps over pieces (``piece_sweeps``) against the dense sweep on each model's own projected design."""
from __future__ import annotations

import copy
import dataclasses
import gc
from typing import Any

import numba
import numpy as np
import pytest

from sv_pgs import piece_sweeps
from sv_pgs.code_products import CodeBlockTile
from sv_pgs.device_sweep import MOMENTS
from sv_pgs.mean_field import _node_term, law_moments
from sv_pgs.memory_broker import HOST, MemoryBroker
from sv_pgs.piece_sweeps import (
    Pieces,
    PieceSweeps,
    _MovedTables,
    _Tables,
    entering,
    genotypes_among,
    genotypes_at,
    half_bytes,
)
from sv_pgs.shared_crosses import WHOLE, crosses
from sv_pgs.side_by_side import DualTileSource
from tests.sweep_problem import sweep_problem
from tests.test_sweep_models import host_reference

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


def test_a_source_has_one_set_of_tables_in_one_lease(monkeypatch: pytest.MonkeyPatch) -> None:
    problem, source, made_of, calls = made(14), Source(), piece_sweeps.crosses, []
    monkeypatch.setattr(piece_sweeps, "crosses", lambda *arguments: (calls.append(1), made_of(*arguments))[1])
    needed, broker = sum(half_bytes(width) for width in (50, 34, 50, 4, 50, 50, 8)), MemoryBroker({HOST: 10**6})
    assert needed <= piece_sweeps.table_bytes(246)
    monkeypatch.setattr(piece_sweeps, "current_broker", lambda: broker)
    for _again in range(3):
        swept(sweeps_of(problem, [part_of(problem, 0, shuffled(problem, 1))], source), problem, (0,))
        assert broker.held(HOST) == needed and len(calls) == 7
    del source
    gc.collect()
    assert broker.held(HOST) == 0
    broker.capacities[HOST] = needed - 1
    calls.clear()
    with pytest.raises(MemoryError, match="everybody's tables"):
        swept(sweeps_of(problem, [part_of(problem, 0, Pieces(problem["member_blocks"]))]), problem, (0,))
    assert not calls  # the room for all pieces is asked for before the first is made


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
    """Kept, or made again where there is no room for it, and from everybody's products less the missing people's."""
    problem, rng = made(14), np.random.default_rng(3)
    codes, pieces = problem["tiles"][0].host_codes, Pieces([np.arange(40), np.arange(40, 70)])
    rows, size = [np.array([*range(39), 4]), np.arange(40, 70)], half_bytes(39)  # two members are one record

    seen = {piece: genotypes_among(codes, of_piece) for piece, of_piece in enumerate(rows)}

    def tables_of(own: Any) -> list[np.ndarray]:
        return [own.table(piece) for piece in (0, 1, 0, 1)]

    for having in (0.95, 0.5, 0.05):
        some = np.where(rng.random(codes.samples) < having, WHOLE, 0).astype(np.int32)
        for found, kept in zip(tables_of(_Tables(seen, pieces, some, _Tables(seen, pieces))), tables_of(_Tables(seen, pieces, some)), strict=True):
            np.testing.assert_array_equal(found, kept)
    shares = np.rint(WHOLE * rng.uniform(0.1, 1.0, codes.samples)).astype(np.int32)
    expected, broker = tables_of(_Tables(seen, pieces, shares)), MemoryBroker({HOST: size})
    monkeypatch.setattr(piece_sweeps, "current_broker", lambda: broker)
    own = _Tables(seen, pieces, shares)
    for _again in range(2):  # room for the first piece, and then somebody takes that too
        for found, table in zip(tables_of(own), expected, strict=True):
            np.testing.assert_array_equal(found, table)
        assert broker.held(HOST) == size and broker.reclaimable(HOST) == size
        with broker.reserve(HOST, size, "something that a fit can't do without"):
            np.testing.assert_array_equal(own.table(0), expected[0])
            assert broker.reclaimable(HOST) == 0
    del own
    assert broker.held(HOST) == 0


def test_the_traits_of_a_read_share_everybody_s_products_and_those_of_one_piece_stay(monkeypatch: pytest.MonkeyPatch) -> None:
    problem, rng, whole = made(14), np.random.default_rng(3), list[int]()
    codes, pieces = problem["tiles"][0].host_codes, Pieces([np.arange(40), np.arange(40, 70)])
    seen, crosses = {piece: genotypes_among(codes, rows) for piece, rows in enumerate((np.arange(40), np.arange(40, 70)))}, piece_sweeps.crosses

    def counted(rows: Any, shares: np.ndarray | None) -> Any:
        whole.extend([rows.place.size] if shares is None else [])
        return crosses(rows, shares)

    monkeypatch.setattr(piece_sweeps, "crosses", counted)
    everybody = _Tables(seen, pieces)
    lacking = [_Tables(seen, pieces, np.where(rng.random(codes.samples) < having, WHOLE, 0).astype(np.int32), everybody) for having in (0.95, 0.9, 0.8)]
    for _read in range(2):
        for piece in (0, 1):
            for tables in (lacking[0], everybody, *lacking[1:]):
                tables.table(piece)
    assert whole == [40, 30]


def test_moved_pieces_have_their_tables_from_those_they_lie_in(monkeypatch: pytest.MonkeyPatch) -> None:
    """They are to the bit what they would be by themselves, but where people count by any shares: then the lines' rounding is another. Only what lies across a border is kept, and what isn't is
    made again as it was."""
    rng = np.random.default_rng(4)
    drawn = rng.standard_normal((120, 1_200))
    for record in range(1, 120):
        drawn[record] = 0.8 * drawn[record - 1] + 0.6 * drawn[record]
    signed = np.clip(np.rint(40.0 * drawn), -127, 127).astype(np.int8)
    codes = CodeBlockTile(signed, signed.mean(axis=1), signed.std(axis=1), np, 1 << 24).host_codes
    rows, pieces = np.arange(120), Pieces([np.arange(120)])
    rows[[30, 55]] = 28, 45  # two members are one record: in one piece, and across a border
    moved = pieces.moved(25)
    assert moved.bounds.tolist() == [0, 25, 75, 120] and [moved.lying(piece) for piece in range(3)] == [[(0, slice(0, 25))], [(0, slice(25, 50)), (1, slice(0, 25))], [(1, slice(25, 50)), (2, slice(0, 20))]]

    def tables_of(shares: np.ndarray | None) -> tuple[_Tables, Source]:
        source = Source()
        for own in (moved, pieces):  # as where a stopped fit goes on with a moved read
            for piece in range(len(own.bounds) - 1):
                genotypes_at(source, own, rows, piece, codes, 0)
        return piece_sweeps._tables(source, moved, shares), source

    some = rng.random(codes.samples)
    for shares in (None, *(np.where(some < having, WHOLE, 0).astype(np.int32) for having in (1.0, 0.95, 0.5, 0.05)), np.rint(WHOLE * rng.uniform(0.1, 1.0, codes.samples)).astype(np.int32)):
        found, source = tables_of(shares)
        assert isinstance(found, _MovedTables) and piece_sweeps._tables(source, moved, shares) is found
        whole = _Tables(piece_sweeps._seen(source, moved), moved, shares)
        first = [found.table(piece) for piece in range(3)]
        for piece, table in enumerate(first):
            apart = np.abs(table.astype(np.int64) - whole.table(piece))
            assert apart.max() <= (0 if shares is None or piece_sweeps.all_or_nothing(shares) else 0.01 / piece_sweeps._UNIT), (piece, apart.max())
            np.testing.assert_array_equal(table, table.T)
        if shares is None:
            everybody = first
        elif (shares == WHOLE).all():
            np.testing.assert_array_equal(np.concatenate(first, axis=None), np.concatenate(everybody, axis=None))
        for piece in (0, 1, 2, 1):
            np.testing.assert_array_equal(found.table(piece), first[piece])
        if shares is None:
            continue
        # With no room at all every table is made anew each time, those of the pieces that it lies in too.
        monkeypatch.setattr(piece_sweeps, "current_broker", lambda: broker)
        broker = MemoryBroker({HOST: 0})
        again, _source = tables_of(shares)
        for piece in (0, 1, 2, 0, 1, 2):
            np.testing.assert_array_equal(again.table(piece), first[piece])
        assert again.made_again()[0] == 2 + 3 and broker.held(HOST) == 0
        broker = MemoryBroker({HOST: 10**8})
        roomy, _source = tables_of(shares)
        for piece in range(3):
            np.testing.assert_array_equal(roomy.table(piece), first[piece])
        assert broker.held(HOST) <= piece_sweeps.table_bytes(150, 2)
        monkeypatch.undo()
        monkeypatch.setattr(piece_sweeps, "PIECE", _PIECE)


def test_the_table_has_every_record_s_correlation() -> None:
    tile = made(11, samples=2_500)["tiles"][0]
    expected = np.corrcoef(tile.host_codes.columns(np.arange(70)), rowvar=False)
    table = piece_sweeps.correlations(crosses(tile.host_codes))
    np.testing.assert_allclose(table * piece_sweeps._UNIT, expected, atol=0.5 * piece_sweeps._UNIT + 1e-7)
    half, whole = piece_sweeps._folded(table), np.empty_like(table)
    piece_sweeps._lay(half, np.arange(70), whole, 0)
    np.testing.assert_array_equal(whole, table)
    assert half.nbytes + sum(own.nbytes for own in piece_sweeps.alone(crosses(tile.host_codes))) == half_bytes(70)
    workers = numba.get_num_threads()
    try:
        numba.set_num_threads(1)
        np.testing.assert_array_equal(piece_sweeps.correlations(crosses(tile.host_codes)), table)
    finally:
        numba.set_num_threads(workers)


@pytest.mark.parametrize("in_order", [False, True])
def test_copies_have_the_table_of_the_record_they_are_copies_of(in_order: bool) -> None:
    """Also where most records follow each other, before and after some that come later in the table."""
    table = np.random.default_rng(3).integers(-32767, 32768, (90, 90)).astype(np.int16)
    record = np.random.default_rng(4).integers(0, 90, 150)
    if in_order:
        record[:45], record[60:] = np.arange(5, 50), np.arange(90)
    table = np.tril(table) + np.tril(table, -1).T
    found = np.zeros((200, 200), dtype=np.int16)
    piece_sweeps._lay(piece_sweeps._folded(table), record, found, 50)
    np.testing.assert_array_equal(found[50:, 50:], table[np.ix_(record, record)])
    assert not found[:50].any() and not found[:, :50].any()
    piece_sweeps._lay_between(table[:, :60], record[:130], record[:70] % 60, found)
    np.testing.assert_array_equal(found[:130, 130:], table[np.ix_(record[:130], record[:70] % 60)])
    np.testing.assert_array_equal(found[130:, :130], found[:130, 130:].T)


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
